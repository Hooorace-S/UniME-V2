from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys

import blosc2
import numpy as np
from scipy.ndimage import affine_transform

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_process import canonical, release


DATASET = "BraTS-2025-MET"
BASELINE_SPACING = (0.8593999743461609, 0.8984000086784363, 1.0)
SOURCES = {
    "challenge_training": "MICCAI-LH-BraTS2025-MET-Challenge-Training",
    "challenge_validation": "Validation",
}
QUARANTINE = {"BraTS-MET-01094-002": {6: 129}, "BraTS-MET-01184-002": {8: 28}}


def build_mapping(raw_data: Path) -> dict:
    """Record session identities and actual source paths in scan ID order."""
    roots = {
        role: (raw_data / name).resolve(strict=True) for role, name in SOURCES.items()
    }
    discovered, _ = canonical.discover_cases(
        [(role, path, role == "challenge_training") for role, path in roots.items()],
        set(),
    )
    samples = []
    for case in discovered:
        name = case.original_name
        patient, timepoint = name.rsplit("-", 1)
        relative = case.files["t2f"].parent.relative_to(roots[case.role])
        files: dict[str, str | None] = {"seg": None}
        files.update({key: path.name for key, path in case.files.items()})
        status = "unlabeled"
        if case.labeled:
            status = "quarantined" if name in QUARANTINE else "labeled"
        samples.append(
            {
                "label_status": status,
                "original_case_directory": relative.as_posix(),
                "original_directory": SOURCES[case.role],
                "original_files": files,
                "original_name": name,
                "patient_id": patient,
                "processed_name": name,
                "scan_timepoint": timepoint,
                "source_role": case.role,
            }
        )
    quarantined = {
        row["original_name"] for row in samples if row["label_status"] == "quarantined"
    }
    if quarantined != QUARANTINE.keys():
        raise ValueError("The MET training archive must include both quarantined scans")
    return {
        "dataset_key": "brats2025_met",
        "dataset_name": "BraTS2025MET",
        "samples": samples,
        "schema_version": 1,
    }


def memberships(cases: dict[str, dict], splits_dir: Path) -> dict[str, bytes]:
    """Preserve supervised split bytes and derive status and original-name inventories from the mapping."""
    files = {}
    assigned = set()
    patient_splits = {}
    for split in ("train", "val", "test"):
        payload = (splits_dir / f"{split}.txt").read_bytes()
        members = payload.decode("utf-8").splitlines()
        if not members:
            raise ValueError(f"Empty supervised split: {split}.txt")
        for name in members:
            if (
                name not in cases
                or cases[name]["label_status"] != "labeled"
                or name in assigned
            ):
                raise ValueError(
                    f"{split}.txt contains an unknown, MRI-only, or repeated case: {name!r}"
                )
            patient = cases[name]["patient_id"].strip()
            if patient_splits.setdefault(patient, split) != split:
                raise ValueError(
                    f"MET patient appears in multiple supervised splits: {patient}"
                )
            assigned.add(name)
        files[split] = payload
    labeled = {
        name for name, sample in cases.items() if sample["label_status"] == "labeled"
    }
    if assigned != labeled:
        raise ValueError(
            "The three supervised MET splits must partition all labeled cases"
        )
    for key, status in (
        ("labeled", "labeled"),
        ("unlabeled", "unlabeled"),
        ("quarantine", "quarantined"),
    ):
        names = sorted(
            name for name, sample in cases.items() if sample["label_status"] == status
        )
        files[key] = "".join(f"{name}\n" for name in names).encode()
    if files["unlabeled"] != (splits_dir / "unlabeled.txt").read_bytes():
        raise ValueError(
            "unlabeled.txt must match the complete MET challenge validation inventory"
        )
    files["original_name/all"] = "".join(f"{name}\n" for name in sorted(cases)).encode()
    files["original_name/labeled"] = files["labeled"]
    files["original_name/challenge_validation"] = files["unlabeled"]
    training = sorted(
        name
        for name, row in cases.items()
        if row["source_role"] == "challenge_training"
    )
    files["original_name/challenge_training"] = "".join(
        f"{name}\n" for name in training
    ).encode()
    return files


def build_grid(
    shape: tuple[int, ...],
    affine: np.ndarray,
    padding: Sequence[Sequence[int]],
    minimum_size: int = 128,
    target_spacing_xyz: tuple[float, ...] = BASELINE_SPACING,
) -> dict:
    """Define a center-preserving physical grid covering the unpadded voxel boundaries.

    Artificial source padding is removed before nonidentity resampling. Direction
    cosines are retained, including oblique acquisitions. New symmetric zero
    padding is applied only after interpolation. Arrays already matching the
    requested spacing are exact no-ops, including their original padding.
    """
    source_shape = np.asarray(shape[:3], dtype=np.int64)
    affine = np.asarray(affine, dtype=np.float64)
    source_padding = np.asarray(padding, dtype=np.int64)
    if (
        source_shape.shape != (3,)
        or affine.shape != (4, 4)
        or source_padding.shape != (3, 2)
    ):
        raise ValueError("Expected a 3D shape, 4x4 affine and 3x2 source padding")
    padded_extent = source_padding.sum(axis=1)
    if (
        np.any(source_padding < 0)
        or np.any(source_shape <= padded_extent)
        or minimum_size < 1
    ):
        raise ValueError("Invalid source padding or minimum output size")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    direction = affine[:3, :3] / spacing
    if not np.isfinite(affine).all() or not np.allclose(
        direction.T @ direction, np.eye(3), atol=1e-6
    ):
        raise ValueError("Source affine must have finite orthogonal voxel axes")
    requested_spacing = np.asarray(target_spacing_xyz, dtype=np.float64)
    if (
        requested_spacing.shape != (3,)
        or not np.isfinite(requested_spacing).all()
        or np.any(requested_spacing <= 0)
    ):
        raise ValueError(
            "Physical XYZ target spacing must contain three positive finite values"
        )
    physical_axes = np.argmax(np.abs(direction), axis=0)
    if len(set(physical_axes)) != 3:
        raise ValueError(
            "Source voxel directions cannot be mapped unambiguously to physical XYZ axes"
        )
    target_spacing = requested_spacing[physical_axes]
    unpadded_shape = source_shape - padded_extent
    unpadded_affine = affine.copy()
    unpadded_affine[:3, 3] += affine[:3, :3] @ source_padding[:, 0]
    identity = bool(np.allclose(spacing, target_spacing, rtol=0, atol=1e-6))
    if identity:
        resampled_shape = unpadded_shape.copy()
        resampled_affine = unpadded_affine.copy()
        target_padding = source_padding.copy()
        target_shape = source_shape.copy()
        target_affine = affine.copy()
    else:
        resampled_shape = np.maximum(
            1,
            np.ceil(unpadded_shape * spacing / target_spacing - 1e-6).astype(np.int64),
        )
        center = unpadded_affine[:3, 3] + affine[:3, :3] @ ((unpadded_shape - 1) / 2)
        resampled_affine = np.eye(4)
        resampled_affine[:3, :3] = direction * target_spacing
        resampled_affine[:3, 3] = center - resampled_affine[:3, :3] @ (
            (resampled_shape - 1) / 2
        )
        total_padding = np.maximum(minimum_size - resampled_shape, 0)
        target_padding = np.column_stack(
            (total_padding // 2, total_padding - total_padding // 2)
        )
        target_shape = resampled_shape + total_padding
        target_affine = resampled_affine.copy()
        target_affine[:3, 3] -= resampled_affine[:3, :3] @ target_padding[:, 0]
    return {
        "source_shape": source_shape.tolist(),
        "source_affine": affine.tolist(),
        "source_padding": source_padding.tolist(),
        "source_spacing": spacing.tolist(),
        "target_spacing": target_spacing.tolist(),
        "target_spacing_xyz": requested_spacing.tolist(),
        "unpadded_shape": unpadded_shape.tolist(),
        "unpadded_affine": unpadded_affine.tolist(),
        "resampled_shape": resampled_shape.tolist(),
        "resampled_affine": resampled_affine.tolist(),
        "target_shape": target_shape.tolist(),
        "target_affine": target_affine.tolist(),
        "target_padding": target_padding.tolist(),
        "mapping": (np.linalg.inv(unpadded_affine) @ resampled_affine).tolist(),
        "identity": identity,
    }


def resample_array(array: np.ndarray, grid: dict, order: int) -> np.ndarray:
    """Interpolate XYZ or XYZC arrays on the shared grid, then add zero padding.

    Orders 0 and 1 select nearest-neighbor labels/masks and linear MRI. The
    nearest boundary mode extends edge centers across their half-voxel support;
    all resampled centers remain inside the original voxel-boundary field.
    """
    if order not in (0, 1) or array.ndim not in (3, 4):
        raise ValueError(
            "Only XYZ/XYZC arrays with interpolation order 0 or 1 are supported"
        )
    if list(array.shape[:3]) != grid["source_shape"]:
        raise ValueError("Array shape differs from the shared source geometry")
    if grid["identity"]:
        return np.ascontiguousarray(array)
    source_padding = np.asarray(grid["source_padding"])
    crop = tuple(
        slice(int(p[0]), int(n - p[1]))
        for n, p in zip(array.shape[:3], source_padding, strict=True)
    )
    cropped = array[crop]
    mapping = np.asarray(grid["mapping"])
    # Preserving directions makes this diagonal; remove inverse-matrix roundoff
    # to avoid nearest-neighbor tie decisions depending on affine inversion.
    matrix = np.diag(mapping[:3, :3])
    diagonal = np.diag(matrix)
    if not np.allclose(mapping[:3, :3], diagonal, atol=1e-10, rtol=0):
        raise ValueError("Unexpected axis mixing on a direction-preserving target grid")
    output_shape = tuple(grid["resampled_shape"]) + array.shape[3:]
    result = np.empty(output_shape, dtype=array.dtype)
    source_channels = cropped.reshape(*cropped.shape[:3], -1)
    target_channels = result.reshape(*result.shape[:3], -1)
    offset = mapping[:3, 3].tolist()
    for channel in range(source_channels.shape[-1]):
        affine_transform(
            source_channels[..., channel],
            matrix,
            offset=offset,
            output=target_channels[..., channel],
            order=order,
            mode="nearest",
            prefilter=False,
        )
    target_padding = [tuple(p) for p in grid["target_padding"]] + [(0, 0)] * (
        array.ndim - 3
    )
    if any(a or b for a, b in target_padding):
        result = np.pad(result, target_padding, mode="constant", constant_values=0)
    return np.ascontiguousarray(result)


def write_outputs(
    output: Path,
    record: dict,
    image: np.ndarray,
    support: np.ndarray,
    label: np.ndarray | None,
) -> dict:
    """Resample one canonical MET crop, verify every payload and attach its final label evidence."""
    case_id = record["case_id"]
    grid = record["resampling"]
    target = resample_array(image, grid, order=1)
    if not np.isfinite(target).all():
        raise ValueError(f"Nonfinite interpolated MRI: {case_id}")
    mask = resample_array(support, grid, order=0)
    arrays = {
        "vol": (f"vol/{case_id}_vol.b2nd", target),
        "support": (
            f"support/{case_id}_support.npy",
            np.packbits(mask.ravel(), bitorder="little"),
        ),
    }
    details = {
        "support_voxels": int(mask.sum()),
        "support_encoding": "numpy uint8 packbits, C-order, little bit order",
        "output_label_counts": None,
        "output_label_values": None,
        "verified_all_background": False,
    }
    if label is not None:
        segmentation = resample_array(label, grid, order=0)
        arrays["seg"] = (f"seg/{case_id}_seg.b2nd", segmentation)
        arrays["foreground"] = (
            f"sampling/{case_id}_foreground.npy",
            np.flatnonzero(segmentation).astype(np.int64, copy=False),
        )
        counts = np.bincount(segmentation.ravel(), minlength=5)
        details["output_label_counts"] = {str(i): int(n) for i, n in enumerate(counts)}
        details["output_label_values"] = np.flatnonzero(counts).tolist()

    stored = {}
    for kind, (relative, array) in arrays.items():
        data = release.write_array(
            output / relative, array, codec=blosc2.Codec.ZSTD, clevel=3
        )
        stored[kind] = {"path": relative, **data}
    for kind, field in (("vol", "volume"), ("seg", "label"), ("support", "support")):
        item = stored.get(kind, {})
        details[field] = item.get("path")
        details[f"{field}_dtype"] = item.get("dtype")
        details[f"{field}_shape"] = item.get("shape")
        details[f"{field}_bytes"] = item.get("size_bytes")
    if label is not None:
        details["foreground"] = {
            **stored["foreground"],
            "encoding": "int64 C-order flat indices with segmentation > 0",
        }
        # An empty index can also result from a lesion lost to cropping or interpolation.
        details["verified_all_background"] = (
            record["source"]["source_label_values"] == [0]
            and not np.any(label)
            and details["output_label_values"] == [0]
            and stored["foreground"]["shape"] == [0]
            and stored["foreground"]["verified_bytewise"]
        )
    record["output"] = details
    return stored


def convert_case(sample: dict, raw_data: Path, output: Path) -> tuple[dict, dict]:
    """
    Build one training case from the canonical NIfTI samples and write its baseline-spacing arrays.

    Args:
        sample (dict): Canonical naming row with source paths and validated label status.
        raw_data (Path): Parent of the two official extracted directories.
        output (Path): Private staging directory for the dataset.

    Returns:
        tuple[dict, dict]: Manifest case record and storage records for the verified arrays.
    """
    case_id = sample["processed_name"]
    relative = Path(sample["original_directory"]) / sample["original_case_directory"]
    source = {}
    channels = {}
    for token, filename in sample["original_files"].items():
        if filename is None:
            continue
        path = relative / filename
        array, _, header = canonical.load_nifti(raw_data / path, label=token == "seg")
        header["path"] = path.as_posix()
        source[token] = header
        channels[token] = array
    reference = source["t2f"]
    affine = np.asarray(reference["canonical_affine"])
    for token, header in source.items():
        if header["canonical_shape"] != reference["canonical_shape"] or not np.allclose(
            header["canonical_affine"], affine, rtol=1e-5, atol=1e-4
        ):
            raise ValueError(
                f"Canonical shape or affine mismatch for {case_id}, modality {token}"
            )
    volume = np.stack(
        [channels.pop(token) for token in canonical.CHANNEL_ORDER], axis=-1
    )
    crop, padding, geometry = canonical.crop_bounds(volume, 128)
    normalized, support, statistics = canonical.normalize(volume)
    del volume
    image = np.pad(normalized[crop], [*padding, (0, 0)])
    del normalized
    segmentation = None
    source_counts = None
    source_values = None
    label_support = {}
    if "seg" in channels:
        label = channels.pop("seg")
        values, counts = np.unique(label, return_counts=True)
        if not np.equal(values, np.rint(values)).all():
            raise ValueError(f"Nonintegral MET segmentation: {case_id}")
        label_counts = {
            int(value): int(count) for value, count in zip(values, counts, strict=True)
        }
        source_counts = {str(value): count for value, count in label_counts.items()}
        source_values = list(label_counts)
        invalid = {
            value: count
            for value, count in label_counts.items()
            if value not in range(5)
        }
        if invalid != QUARANTINE.get(sample["original_name"], {}):
            raise ValueError(
                f"Unexpected undefined-label counts for {case_id}: {invalid}"
            )
        if sample["label_status"] == "labeled":
            segmentation = label.astype(np.uint8)
            cropped = segmentation[crop]
            cropped_counts = np.bincount(cropped.ravel(), minlength=5)
            label_support = {
                "outside_shared_mri_foreground_voxels": int(
                    np.count_nonzero((segmentation != 0) & ~support)
                ),
                "dropped_by_crop": {
                    str(i): int(label_counts.get(i, 0) - cropped_counts[i])
                    for i in range(1, 5)
                },
            }
            segmentation = np.pad(cropped, padding)
    offset = [axis.start - pad[0] for axis, pad in zip(crop, padding, strict=True)]
    native_affine = affine.copy()
    native_affine[:3, 3] += affine[:3, :3] @ offset
    grid = build_grid(image.shape[:3], native_affine, padding)
    geometry.update(
        canonical_shape=reference["canonical_shape"],
        canonical_orientation=reference["canonical_orientation"],
        canonical_affine=reference["canonical_affine"],
        output_shape=grid["source_shape"],
        output_affine=grid["source_affine"],
    )
    historical = {
        "geometry": geometry,
        "normalization": statistics,
        "label_support": label_support,
    }
    if segmentation is not None:
        native_counts = np.bincount(segmentation.ravel(), minlength=5)
        historical["output"] = {
            "output_label_counts": {str(i): int(n) for i, n in enumerate(native_counts)}
        }
    record = {
        **{key: value for key, value in sample.items() if key != "original_files"},
        "case_id": case_id,
        "source": {
            "modalities": {
                name: source[token]
                for name, token in zip(
                    canonical.MODALITY_NAMES, canonical.CHANNEL_ORDER
                )
            },
            "label": source.get("seg"),
            "source_label_counts": source_counts,
            "source_label_values": source_values,
        },
        "source_pre_resampling": historical,
        "resampling": grid,
        "geometry": {
            "output_shape": grid["target_shape"],
            "output_affine": grid["target_affine"],
            "padding": grid["target_padding"],
            "spacing": grid["target_spacing"],
            "requested_spacing_xyz": grid["target_spacing_xyz"],
        },
        "normalization": {
            "operation": "spatial interpolation of previously normalized MRI; no renormalization",
            "source_statistics_path": "source_pre_resampling.normalization",
            "source_statistics_scope": "statistics of the source processed view before spatial resampling",
            "output_statistics_recomputed": False,
        },
    }
    mask = np.pad(support[crop], padding).astype(np.uint8)
    stored = write_outputs(output, record, image, mask, segmentation)
    return record, stored


def json_bytes(value: dict) -> bytes:
    """Write each manifest with sorted fields and a final newline."""
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def main(argv: Sequence[str] | None = None) -> None:
    """Check the complete raw inventory before publishing a full release or a separate trial."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Build canonical BraTS-2025-MET training B2ND from official NIfTI.",
    )
    parser.add_argument(
        "--config", type=Path, help="YAML settings for the fixed MET release"
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        help="Extraction parent, optionally containing raw_data/",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        help="Directory containing train.txt, val.txt, test.txt and unlabeled.txt",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="A new or empty real output directory"
    )
    parser.add_argument("--workers", type=int, help="Number of simultaneous cases")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check inventory and lists without writing files",
    )
    parser.add_argument(
        "--case",
        action="append",
        help="Build a trial from an official MET scan ID",
    )
    args = parser.parse_args(argv)
    default_workers = 1
    if not args.config and not all((args.raw_root, args.splits_dir, args.output_dir)):
        parser.error("Supply --config or --raw-root, --splits-dir and --output-dir")
    if args.config:
        settings = release.load_config(args.config, DATASET)
        if (
            settings["minimum_size"] != 128
            or tuple(settings.get("target_spacing_xyz_mm", BASELINE_SPACING))
            != BASELINE_SPACING
        ):
            parser.error(
                "The MET release requires a 128-voxel minimum and its fixed physical XYZ spacing"
            )
        args.raw_root = args.raw_root or settings["raw_root"]
        args.output_dir = args.output_dir or settings["output_root"]
        args.splits_dir = args.splits_dir or settings["split_root"]
        default_workers = settings["workers"]
    if args.workers is None:
        args.workers = default_workers
    if args.workers < 1:
        parser.error("--workers must be positive")
    raw_root = args.raw_root.expanduser().resolve(strict=True)
    raw_data = raw_root / "raw_data" if (raw_root / "raw_data").is_dir() else raw_root
    output = Path(os.path.abspath(args.output_dir.expanduser()))
    inputs = [raw_root, args.splits_dir]
    mapping = build_mapping(raw_data)
    cases = {row["processed_name"]: row for row in mapping["samples"]}
    lists = memberships(cases, args.splits_dir)
    selected = release.select_names(args.case, {name: name for name in cases})
    if selected is not None:
        output = release.trial_output(output, selected)
        cases = {name: case for name, case in cases.items() if name in selected}
        mapping["samples"] = list(cases.values())
        for key, contents in lists.items():
            lists[key] = b"".join(
                line
                for line in contents.splitlines(keepends=True)
                if line.decode().strip() in selected
            )
    canonical.validate_destination(output, inputs)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dataset": DATASET,
                    "cases": len(cases),
                    "partial": selected is not None,
                    "splits": {
                        key: len(data.splitlines()) for key, data in lists.items()
                    },
                }
            )
        )
        return
    with canonical.staging_directory(output, inputs) as staging:
        (staging / "name_mapping.json").write_bytes(json_bytes(mapping))
        (staging / "original_name").mkdir()
        for name, payload in lists.items():
            (staging / f"{name}.txt").write_bytes(payload)
        records, stored_cases = [], {}
        work = partial(convert_case, raw_data=raw_data, output=staging)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, (record, arrays) in enumerate(
                pool.map(work, cases.values()), start=1
            ):
                records.append(record)
                stored_cases[record["case_id"]] = {
                    "case_id": record["case_id"],
                    **arrays,
                }
                if index == 1 or index % 25 == 0 or index == len(cases):
                    print(f"{DATASET}: {index}/{len(cases)}", flush=True)
        manifest = {
            "schema_version": 2,
            "partial": selected is not None,
            "dataset": {"key": "brats2025_met", "name": DATASET},
            "channel_order": list(canonical.MODALITY_NAMES),
            "target_spacing_xyz_mm": list(BASELINE_SPACING),
            "label_mapping": {str(i): i for i in range(5)},
            "output_contract": {
                "volume": "vol/<case_id>_vol.b2nd; float32 XYZC",
                "segmentation": "seg/<case_id>_seg.b2nd; uint8 XYZ for labeled cases",
                "normalization_support": "support/<case_id>_support.npy; uint8 packbits in C order, little bit first",
                "foreground_sampling": "sampling/<case_id>_foreground.npy; int64 C-order indices where label > 0",
            },
            "memberships": {key: f"{key}.txt" for key in lists if "/" not in key},
            "mapping": {"path": "name_mapping.json"},
            "cases": records,
        }
        (staging / "manifest.json").write_bytes(json_bytes(manifest))
        storage = {
            "schema_version": 1,
            "dataset_name": DATASET,
            "backend": "b2nd",
            "complete": selected is None,
            "partial": selected is not None,
            "encoding": {
                "codec": "ZSTD",
                "clevel": 3,
                "nthreads": 1,
                "chunk_spatial": 64,
                "block_spatial": 16,
            },
            "case_count": len(records),
            "cases": stored_cases,
        }
        (staging / "storage_manifest.json").write_bytes(json_bytes(storage))
        if selected is None:
            release.write_pretraining_lists(staging, DATASET)


if __name__ == "__main__":
    main()
