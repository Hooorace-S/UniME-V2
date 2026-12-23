from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_process import canonical, release


DATASET = "UCSF-PDGM"
DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "configs/preprocessing/ucsf_pdgm.yaml"
)
CHANNELS = {
    "t2f": "FLAIR",
    "t1c": "T1c",
    "t1n": "T1",
    "t2w": "T2",
    "seg": "tumor_segmentation",
}
LABEL_MAPPING = {0: 0, 1: 1, 2: 2, 4: 3}


@dataclass(frozen=True)
class Case:
    name: str
    files: dict[str, Path]


def read_inventory(split_root: Path) -> list[str]:
    """Check the full list before selecting trial scans, preserving its order."""
    names = (split_root / "zero_shot_test.txt").read_text(encoding="utf-8").splitlines()
    if len(names) != 199 or len(set(names)) != 199:
        raise ValueError("UCSF-PDGM requires exactly 199 unique case IDs")
    if any(not re.fullmatch(r"UCSF-PDGM-[0-9]{4}", name) for name in names):
        raise ValueError("Expected official UCSF-PDGM IDs with four digits")
    return names


def source_cases(raw: Path, names: list[str]) -> list[Case]:
    """Resolve each official ID to exactly one TCIA NIfTI directory."""
    directories: dict[str, list[Path]] = {}
    for path in raw.rglob("UCSF-PDGM-*"):
        if path.is_dir():
            directories.setdefault(path.name, []).append(path)
    cases = []
    for name in names:
        matches = [
            folder
            for key in (name, f"{name}_nifti")
            for folder in directories.get(key, ())
        ]
        if not matches:
            raise FileNotFoundError(f"Missing UCSF-PDGM scan {name} under {raw}")
        if len(matches) != 1:
            raise ValueError(f"Multiple source directories for {name}")
        folder = matches[0]
        files = {
            key: folder / f"{name}_{suffix}.nii.gz" for key, suffix in CHANNELS.items()
        }
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(path)
            if not path.resolve().is_relative_to(raw):
                raise ValueError(f"Raw NIfTI escapes the UCSF-PDGM source root: {path}")
        cases.append(Case(name, files))
    return cases


def convert_case(case: Case, *, output: Path, minimum_size: int) -> dict:
    """Align the four MRI channels and mask in RAS, then apply the audited MRI-only crop."""
    name = case.name
    before = {path: path.stat() for path in case.files.values()}
    first, *rest = canonical.CHANNEL_ORDER
    image, reference, metadata = canonical.load_nifti(case.files[first])
    spacing = metadata["canonical_spacing"]
    if not np.allclose(spacing, 1.0, rtol=0, atol=1e-6):
        raise ValueError(f"Expected 1 mm spacing for {name}/{first}")
    arrays = {first: image}
    for token in (*rest, "seg"):
        arrays[token], affine, metadata = canonical.load_nifti(
            case.files[token], label=token == "seg"
        )
        if not np.allclose(metadata["canonical_spacing"], 1.0, rtol=0, atol=1e-6):
            raise ValueError(f"Expected 1 mm spacing for {name}/{token}")
        if arrays[token].shape != image.shape or not np.allclose(
            affine, reference, rtol=1e-5, atol=1e-4
        ):
            raise ValueError(f"Canonical geometry mismatch for {name}/{token}")
    raw = arrays.pop("seg")
    if not np.isin(raw, tuple(LABEL_MAPPING)).all():
        raise ValueError(f"Expected only UCSF-PDGM labels 0, 1, 2, 4 for {name}")
    label = raw.astype(np.uint8)
    volume = np.stack([arrays[token] for token in canonical.CHANNEL_ORDER], axis=-1)
    del arrays, image, raw
    crop, padding, geometry = canonical.crop_bounds(volume, minimum_size)
    normalized, brain, statistics = canonical.normalize(volume)
    del volume
    image = np.ascontiguousarray(np.pad(normalized[crop], (*padding, (0, 0))))
    del normalized
    support = np.pad(brain[crop], padding)

    outside = int(np.count_nonzero((label != 0) & ~brain))
    counts = np.bincount(label.ravel(), minlength=5)
    target = np.pad(label[crop], padding)
    retained = np.bincount(target.ravel(), minlength=5)
    dropped = {str(value): int(counts[value] - retained[value]) for value in (1, 2, 4)}
    target[target == 4] = 3
    saved = release.write_case(output, name, image, target, support)
    offset = np.array(
        [bound.start - pair[0] for bound, pair in zip(crop, padding, strict=True)]
    )
    output_affine = reference.copy()
    output_affine[:3, 3] += reference[:3, :3] @ offset
    geometry.update(
        canonical_shape=list(brain.shape),
        canonical_orientation=["R", "A", "S"],
        canonical_spacing=spacing,
        canonical_affine=reference.tolist(),
        output_shape=list(target.shape),
        output_affine=output_affine.tolist(),
    )
    for path, initial in before.items():
        current = path.stat()
        if (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns) != (
            current.st_size,
            current.st_mtime_ns,
            current.st_ctime_ns,
        ):
            raise ValueError(f"Source changed during conversion: {path}")
    return {
        "case_id": name,
        "original_name": name,
        "label_status": "labeled",
        "source": {
            "modalities": {
                key: case.files[key].name for key in canonical.CHANNEL_ORDER
            },
            "segmentation": case.files["seg"].name,
            "source_label_counts": {
                str(value): int(counts[value]) for value in LABEL_MAPPING
            },
        },
        "geometry": geometry,
        "normalization": statistics,
        "label_support": {
            "outside_shared_mri_foreground_voxels": outside,
            "dropped_by_crop": dropped,
            "dropped_nonzero_label_voxels": sum(dropped.values()),
        },
        "output": saved,
    }


def run(
    config: dict,
    requested: list[str] | None = None,
    dry_run: bool = False,
) -> dict:
    """Validate fixed memberships and publish the complete build or a separate trial directory."""
    raw = config["raw_root"].resolve(strict=True)
    splits = config["split_root"]
    names = read_inventory(splits)
    protected = [raw, splits]
    selected = release.select_names(requested, {name: name for name in names})
    if selected is not None:
        names = [name for name in names if name in selected]
    cases = source_cases(raw, names)
    output = release.trial_output(config["output_root"], selected)
    summary = {
        "dataset": DATASET,
        "cases": len(cases),
        "partial": selected is not None,
        "splits": dict.fromkeys(("test", "zero_shot_test", "labeled"), len(cases)),
    }
    canonical.validate_destination(output, protected)
    if dry_run:
        return summary

    with canonical.staging_directory(output, protected) as staging:
        convert = partial(
            convert_case, output=staging, minimum_size=config["minimum_size"]
        )
        records, storage = release.convert_cases(
            DATASET, cases, convert, config["workers"], partial=selected is not None
        )
        membership = "".join(f"{name}\n" for name in names)
        for key in summary["splits"]:
            (staging / f"{key}.txt").write_text(membership, encoding="utf-8")
        manifest = {
            "dataset": DATASET,
            "case_count": len(cases),
            "partial": selected is not None,
            "split": {"mode": "fixed", "counts": summary["splits"]},
            "status": "partial" if selected is not None else "complete",
            "purpose": "external_evaluation_only",
            "channel_order": list(canonical.MODALITY_NAMES),
            "label_mapping": LABEL_MAPPING,
            "regions": {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]},
            "minimum_size": config["minimum_size"],
            "storage": {
                "image": "float32 XYZC",
                "label": "uint8 XYZ",
                "foreground": "uint32",
                "codec": "LZ4HC",
                "clevel": 8,
            },
            "cases": records,
        }
        name_mapping = {
            "samples": [
                {"original_name": case.name, "processed_name": case.name}
                for case in cases
            ]
        }
        for key, payload in (
            ("manifest", manifest),
            ("storage_manifest", storage),
            ("name_mapping", name_mapping),
        ):
            (staging / f"{key}.json").write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert the audited UCSF-PDGM external evaluation cohort.",
        allow_abbrev=False,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the selected inventory without writing files",
    )
    parser.add_argument(
        "--case",
        action="append",
        help="Select an official ID for a .partial build. Repeat for multiple cases.",
    )
    args = parser.parse_args(argv)
    config = release.load_config(args.config, DATASET)
    if args.raw_root is not None:
        config["raw_root"] = args.raw_root.expanduser().resolve(strict=True)
    if args.output_dir is not None:
        config["output_root"] = Path(os.path.abspath(args.output_dir.expanduser()))
    if args.workers is not None:
        if args.workers < 1:
            parser.error("--workers must be positive")
        config["workers"] = args.workers
    summary = run(config, args.case, args.dry_run)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
