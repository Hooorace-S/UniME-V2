from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import blosc2
import numpy as np
import yaml

from source.data import schema, splits


def load_config(path: Path, dataset: str) -> dict:
    """Resolve YAML paths relative to the project root, keeping output symlinks visible to the writer."""
    path = Path(path).expanduser().resolve(strict=True)
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or settings.get("dataset") != dataset:
        raise ValueError(f"Expected a {dataset} configuration in {path}")
    base = path.parent / Path(settings.get("project_root", "../..")).expanduser()
    for key in ("raw_root", "output_root", "split_root"):
        if not settings.get(key):
            raise ValueError(f"Missing {key} in {path}")
        settings[key] = Path(os.path.abspath(base / Path(settings[key]).expanduser()))
    for key, default in (("workers", 1), ("minimum_size", 128)):
        value = settings.setdefault(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    return settings


def write_pretraining_lists(root: Path, dataset: str) -> None:
    """Freeze both optimization orders once, after conversion assigns processed case IDs."""
    dataset = schema.get_dataset_spec(dataset).name
    train = splits.read_split(root / "train.txt", sort=True)
    heldout = {
        role: splits.read_split(root / f"{role}.txt") for role in ("val", "test")
    }
    labeled = set(splits.read_split(root / "labeled.txt"))
    pool = splits.read_split(root / "unlabeled.txt", allow_empty=True, sort=True)
    if dataset == "BraTS-2025-MET":
        additional = splits.validate_met_patient_splits(
            root, {"train": train, **heldout}, unlabeled=pool
        )
        if not set(train).issubset(labeled):
            raise ValueError(
                "MET base training membership must contain only labeled cases"
            )
        standard = train
    else:
        splits.ensure_disjoint_splits(**heldout)
        excluded = set().union(*heldout.values())
        train = [name for name in train if name not in excluded]
        additional = tuple(name for name in pool if name not in excluded)
        labeled.difference_update(pool)
        standard = [name for name in train if name in labeled]
    if not standard:
        raise ValueError(
            "No labeled training cases remain after excluding held-out cases"
        )

    # Mixed GLI splits keep each MRI-only scan in its original sorted training position.
    extended = tuple(dict.fromkeys(itertools.chain(train, additional)))
    if dataset == "BraTS-2025-GLI":
        splits.validate_patient_splits(root, train=extended, **heldout)
    for filename, names in (("pretrain.txt", standard), ("pretrain_ext.txt", extended)):
        (root / filename).write_text(
            "".join(f"{name}\n" for name in names), encoding="utf-8"
        )


def select_names(
    requested: list[str] | None, aliases: dict[str, str]
) -> set[str] | None:
    """Resolve a trial selection to unique output IDs from the validated inventory."""
    if requested is None:
        return None
    unknown = set(requested).difference(aliases)
    if unknown:
        raise ValueError(f"Unknown case IDs: {sorted(unknown)}")
    selected = {aliases[name] for name in requested}
    if not selected or len(selected) != len(requested):
        raise ValueError("Select one or more distinct cases")
    return selected


def subset_memberships(
    lists: dict[str, list[str]], selected: set[str] | None
) -> dict[str, list[str]]:
    """Keep each split in its original file order, including empty trial splits."""
    if selected is None:
        return lists
    return {
        key: [name for name in names if name in selected]
        for key, names in lists.items()
    }


def trial_output(output: Path, selected: set[str] | None) -> Path:
    """Keep trial arrays outside the directory used for the complete dataset."""
    return output if selected is None else output.with_name(output.name + ".partial")


def write_array(
    path: Path,
    array: np.ndarray,
    *,
    codec: blosc2.Codec = blosc2.Codec.LZ4HC,
    clevel: int = 8,
) -> dict:
    """Write a new array in private staging and verify its complete decoded C-order byte stream."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    array = np.ascontiguousarray(array)
    layout = {}
    if path.suffix == ".b2nd":
        chunks = tuple(min(64, n) for n in array.shape[:3]) + array.shape[3:]
        blocks = tuple(min(16, n) for n in chunks[:3]) + chunks[3:]
        layout = {"chunks": list(chunks), "blocks": list(blocks)}
        store = blosc2.empty(
            array.shape,
            dtype=array.dtype,
            urlpath=str(path),
            mode="w",
            chunks=chunks,
            blocks=blocks,
            cparams={"codec": codec, "clevel": clevel, "nthreads": 1},
        )
        # Slice assignment preserves the B2ND block order on chunk-aligned grids in Blosc2 4.1.2.
        pieces = [
            slice(start, start + chunks[0]) for start in range(0, len(array), chunks[0])
        ]
        for piece in pieces:
            store[piece] = array[piece]
        del store
        saved = cast(
            blosc2.NDArray, blosc2.open(str(path), mode="r", dparams={"nthreads": 1})
        )
        backend = "B2ND"
    else:
        with path.open("xb") as handle:
            np.save(handle, array, allow_pickle=False)
        saved = np.load(path, allow_pickle=False)
        pieces = [slice(None)]
        backend = "NumPy"
    if saved.shape != array.shape or saved.dtype != array.dtype:
        raise ValueError(f"{backend} header changed for {path}")
    for piece in pieces:
        block = np.ascontiguousarray(saved[piece])
        if not np.array_equal(block.view(np.uint8), array[piece].view(np.uint8)):
            raise ValueError(f"Storage roundtrip changed decoded bytes for {path}")
    del saved
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "dtype_str": array.dtype.str,
        "size_bytes": path.stat().st_size,
        "verified_bytewise": True,
        **layout,
    }


def write_case(
    output: Path,
    case_id: str,
    image: np.ndarray,
    label: np.ndarray | None,
    support: np.ndarray,
) -> dict:
    """
    Persist a canonical scan and its sampling sidecars in a private staging directory.

    Args:
        output (Path): Dataset staging root.
        case_id (str): Validated processed identifier.
        image (np.ndarray): Float32 XYZC image in FLAIR, T1ce, T1, T2 order.
        label (np.ndarray | None): Validated integer XYZ labels or no annotation.
        support (np.ndarray): Aligned XYZ mask of the original MRI foreground.

    Returns:
        dict: Relative paths, label counts and verified storage records.
    """
    if Path(case_id).name != case_id or case_id in {"", ".", ".."}:
        raise ValueError("Expected a single case identifier")
    if (
        image.shape != (*support.shape, 4)
        or support.ndim != 3
        or image.dtype != np.float32
    ):
        raise ValueError(
            f"Expected a float32 XYZC image and matching XYZ support for {case_id}"
        )
    packed = np.packbits(support.ravel(), bitorder="little")
    arrays = {"vol": image, "support": packed}
    result = {
        "volume": f"vol/{case_id}_vol.b2nd",
        "volume_dtype": "float32",
        "volume_shape": list(image.shape),
        "segmentation": None,
        "segmentation_dtype": None,
        "foreground": None,
        "foreground_count": 0,
        "support": f"support/{case_id}_support.npy",
        "support_dtype": "uint8",
        "support_encoding": "numpy packbits, C-order, little bit order",
        "support_voxels": int(support.sum()),
    }
    if label is not None:
        if (
            label.shape != support.shape
            or not np.issubdtype(label.dtype, np.integer)
            or label.min() < 0
            or label.max() > 255
        ):
            raise ValueError(
                f"Expected aligned byte-range integer labels for {case_id}"
            )
        seg = label.astype(np.uint8, copy=False)
        if seg.size > 2**32:
            raise ValueError(f"Foreground offsets exceed uint32 for {case_id}")
        foreground = np.flatnonzero(seg).astype(np.uint32)
        arrays.update(seg=seg, foreground=foreground)
        counts = np.bincount(seg.ravel())
        values = np.flatnonzero(counts).tolist()
        result.update(
            segmentation=f"seg/{case_id}_seg.b2nd",
            segmentation_dtype="uint8",
            foreground=f"sampling/{case_id}_foreground.npy",
            foreground_count=int(foreground.size),
            output_label_values=values,
            output_label_counts={str(k): int(counts[k]) for k in values},
        )
    storage = {}
    for kind, array in arrays.items():
        key = {"vol": "volume", "seg": "segmentation"}.get(kind, kind)
        relative = result[key]
        storage[kind] = {"path": relative, **write_array(output / relative, array)}
    return {**result, "storage": storage}


def convert_cases[Scan](
    dataset: str,
    cases: Sequence[Scan],
    convert: Callable[[Scan], dict],
    workers: int,
    *,
    partial: bool,
    fixed: bool = True,
) -> tuple[list[dict], dict]:
    """Convert scans in inventory order and collect the verified storage records."""
    records = []
    stored = {}
    executor = nullcontext() if workers == 1 else ProcessPoolExecutor(workers)
    with executor as pool:
        results = map(convert, cases) if pool is None else pool.map(convert, cases)
        for index, record in enumerate(results, 1):
            if fixed:
                stored[record["case_id"]] = record["output"].pop("storage")
            records.append(record)
            if index == 1 or index % 25 == 0 or index == len(cases):
                print(f"{dataset}: {index}/{len(cases)} cases", flush=True)
    if not fixed:
        records.sort(key=lambda record: record["case_id"])
        return records, {}
    return records, {
        "dataset_name": dataset,
        "backend": "b2nd",
        "complete": not partial,
        "partial": partial,
        "case_count": len(cases),
        "encoding": {
            "codec": "LZ4HC",
            "clevel": 8,
            "chunk_spatial": 64,
            "block_spatial": 16,
        },
        "cases": stored,
    }
