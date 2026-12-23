from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import blosc2
import numpy as np

from source.data import splits
from scripts.data_process import canonical, partitions, release


def fixed_memberships(
    dataset: str,
    root: Path,
    cases: list[canonical.Case],
    sources: Sequence[tuple[str, str, bool]],
) -> dict[str, list[str]]:
    """Validate official IDs and source roles before numbering a full release or a trial."""
    by_role: dict[str, list[str]] = {role: [] for role, _, _ in sources}
    for case in sorted(cases, key=lambda case: case.original_name):
        by_role[case.role].append(case.original_name)
    for role, group in by_role.items():
        if not group:
            raise ValueError(f"Missing required {dataset} source: {role}")

    if dataset == "BraTS-2023-SSA":
        test = splits.read_split(root / "zero_shot_test.txt")
        if set(test) != set(by_role["challenge_training"]):
            raise ValueError("SSA evaluation must include every labeled case")
        lists = {"zero_shot_test": test}
    else:
        lists = {
            key: splits.read_split(root / f"{key}.txt") for key in ("train", "val")
        }
        unlabeled = splits.read_split(root / "unlabeled.txt")
        if unlabeled != sorted(
            case.original_name for case in cases if not case.labeled
        ):
            raise ValueError(
                "unlabeled.txt must match the MRI-only sources in release order"
            )
        tumors = {}
        if dataset == "BraTS-2024-GoAT":
            training = by_role["challenge_training_unlabeled"]
            validation = by_role["challenge_validation"]
            if len(validation) != 451 or training + validation != unlabeled:
                raise ValueError("GoAT MRI-only cases differ from their source roles")
            for key in ("test_gli", "test_men", "test_met"):
                tumors[key] = splits.read_split(root / f"{key}.txt")
            test = sorted(name for group in tumors.values() for name in group)
        else:
            test = splits.read_split(root / "test.txt")
        lists["test"] = test
        assignment = {}
        for split, members in lists.items():
            for name in members:
                if name in assignment:
                    raise ValueError(f"Overlapping release splits for {name}")
                assignment[name] = split

        lists["unlabeled"] = unlabeled
        lists.update(tumors)
        eligible = {case.original_name for case in cases if case.labeled}
        if dataset == "BraTS-2024-GLI":
            # Only the 2025 lists cover every postoperative scan, including the 271 unsplit scans.
            gli = Path(__file__).resolve().parents[2] / "splits" / "BraTS-2025-GLI"
            postoperative = {
                name
                for split in ("train", "val", "test")
                for name in splits.read_split(gli / f"{split}.txt")
                if name.rsplit("-", 1)[-1].startswith("1")
            }
            additional = by_role["postoperative_additional_training"]
            if len(additional) != 271 or eligible.union(unlabeled) != postoperative:
                raise ValueError(
                    "Incomplete or unexpected 2024 GLI postoperative inventory"
                )
            lists["labeled_unsplit"] = additional
            eligible.difference_update(additional)
        elif dataset == "BraTS-2025-GLI":
            if len(by_role["postoperative_additional_training"]) != 271:
                raise ValueError("Expected 271 additional postoperative GLI scans")
            eligible.update(unlabeled)
        if assignment.keys() != eligible:
            raise ValueError(
                "The frozen splits must partition the eligible cases exactly once"
            )
        if dataset == "BraTS-2025-GLI":
            for group in canonical.case_groups(
                cases, group_by_patient=True, dataset=dataset
            ):
                if len({assignment[c.original_name] for c in group}) != 1:
                    raise ValueError(
                        "Patient or known duplicate group crosses frozen splits"
                    )
            phases = {
                case.original_name: case.metadata["treatment_status"] for case in cases
            }
            for phase in ("preoperative", "postoperative"):
                lists[f"test_{phase}"] = [
                    name for name in test if phases[name] == phase
                ]
        for case in cases:
            case.metadata["subset"] = assignment.get(case.original_name, "unsplit")

    if dataset in {"BraTS-2023-GLI", "BraTS-2024-GLI", "BraTS-2023-SSA"}:
        # Source order puts the additional 2024 training scans before the main cohort.
        counts = {"Training": 0, "Validation": 0}
        names = {}
        for role, _, labeled in sources:
            cohort = "Training" if labeled else "Validation"
            for name in by_role[role]:
                counts[cohort] += 1
                names[name] = f"{dataset}-{cohort}-{counts[cohort]:04d}"
        for case in cases:
            case.name = names[case.original_name]
        for key, members in lists.items():
            lists[key] = [names[name] for name in members]
    cases.sort(key=lambda case: case.name)
    lists["labeled"] = [case.name for case in cases if case.labeled]
    return lists


def original_memberships(
    dataset: str, cases: Sequence[canonical.Case]
) -> dict[str, list[str]]:
    """Reproduce the release's raw-ID inventories in processed-name order."""
    if dataset == "BraTS-2023-GLI":
        return {}
    # The 2024 GLI release numbers additional scans before the main cohort.
    groups: dict[str, list[str]] = {"all": [], "labeled": []}
    for case in sorted(cases, key=lambda case: case.name):
        groups["all"].append(case.original_name)
        groups.setdefault(case.role, []).append(case.original_name)
        if case.labeled:
            groups["labeled"].append(case.original_name)
    if dataset == "BraTS-2023-SSA":
        groups["zero_shot_test"] = groups["labeled"].copy()
    return groups


def write_case(
    case: canonical.Case,
    output: Path,
    minimum_size: int,
    max_label: int,
    *,
    fixed: bool,
) -> dict:
    """Transform one MRI once, then use the requested release or custom storage format."""
    image, label, support, record = canonical.prepare_case(
        case, minimum_size, max_label
    )
    if fixed:
        support = np.pad(support, record["geometry"]["padding"])
        record["output"] = release.write_case(output, case.name, image, label, support)
        return record

    # Custom experiments use the original int64 labels and offsets.
    volume = f"vol/{case.name}_vol.b2nd"
    release.write_array(output / volume, image, codec=blosc2.Codec.ZSTD, clevel=5)
    info = {
        "volume": volume,
        "volume_shape": list(image.shape),
        "volume_dtype": "float32",
        "segmentation": None,
        "segmentation_dtype": None,
        "foreground": None,
        "foreground_count": 0,
    }
    if label is not None:
        segmentation = f"seg/{case.name}_seg.b2nd"
        indices = f"sampling/{case.name}_foreground.npy"
        foreground = np.flatnonzero(label).astype(np.int64, copy=False)
        release.write_array(
            output / segmentation, label, codec=blosc2.Codec.ZSTD, clevel=5
        )
        release.write_array(output / indices, foreground)
        values, counts = np.unique(label, return_counts=True)
        info.update(
            segmentation=segmentation,
            segmentation_dtype="int64",
            foreground=indices,
            foreground_count=int(foreground.size),
            output_label_values=values.tolist(),
            output_label_counts={str(v): int(n) for v, n in zip(values, counts)},
        )
    record["output"] = info
    return record


def parse_args(
    argv: Sequence[str] | None,
    dataset: str,
    sources: Sequence[tuple[str, str, bool]],
) -> argparse.Namespace:
    """Apply explicit overrides to YAML settings or use the custom split defaults."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=f"Convert extracted {dataset} NIfTI scans to B2ND.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Use the fixed release memberships and storage settings",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the inventory without writing data",
    )
    parser.add_argument(
        "--case",
        action="append",
        help="Build a separate partial release for this ID (repeatable)",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        help="Parent of the named extractions",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="Override one extraction path. Roles include "
        + ", ".join(role for role, _, _ in sources),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Absent or empty output directory",
    )
    parser.add_argument(
        "--minimum-size", type=int, help="Minimum output size on each spatial axis"
    )
    parser.add_argument(
        "--workers", type=int, help="Number of parallel case conversions"
    )
    custom = parser.add_argument_group("custom memberships without --config")
    custom.add_argument(
        "--name-mapping",
        type=Path,
        help="JSON raw-to-output names or reference mapping samples",
    )
    custom.add_argument(
        "--splits-dir", type=Path, help="Directory of explicit split lists"
    )
    parser.set_defaults(
        exclude_case=[], split_manifest=None, seed=None, group_by_patient=False
    )
    if dataset != "BraTS-2023-SSA":
        custom.add_argument("--seed", type=int, help="Seed for fresh 7:1:2 splits")
        custom.add_argument(
            "--split-manifest",
            type=Path,
            help="JSON case metadata or sample assignments",
        )
        custom.add_argument(
            "--group-by-patient",
            action="store_true",
            help="Group patient scans, mandatory for BraTS-2025-GLI",
        )
        custom.add_argument(
            "--exclude-case",
            action="append",
            help="Raw scan ID to exclude (repeatable)",
        )
    args = parser.parse_args(argv)
    settings = {
        "raw_root": args.raw_root,
        "output_root": Path("data_processed") / dataset,
        "minimum_size": 128,
        "workers": 1,
        "exclude_cases": args.exclude_case,
    }
    if args.config is not None:
        if (
            args.name_mapping
            or args.splits_dir
            or args.split_manifest
            or args.seed is not None
            or args.exclude_case
            or (args.group_by_patient and dataset != "BraTS-2025-GLI")
        ):
            raise ValueError(
                "Use the converter without --config for custom memberships"
            )
        settings = release.load_config(args.config, dataset)
    elif args.dry_run or args.case:
        parser.error("--dry-run and --case require --config")
    elif args.raw_root is None:
        parser.error("--raw-root is required without --config")

    if args.workers is None:
        args.workers = settings["workers"]
    if args.minimum_size is None:
        args.minimum_size = settings["minimum_size"]
    if args.workers < 1 or args.minimum_size < 1:
        raise ValueError("--workers and --minimum-size must be positive")
    args.raw_root = (
        (args.raw_root or settings["raw_root"]).expanduser().resolve(strict=True)
    )
    args.output_dir = Path(
        os.path.abspath((args.output_dir or settings["output_root"]).expanduser())
    )
    args.exclude_case = set(settings.get("exclude_cases", []))
    if args.config is not None:
        args.splits_dir = settings["split_root"].resolve(strict=True)
    return args


def run(
    argv: Sequence[str] | None,
    dataset: str,
    sources: Sequence[tuple[str, str, bool]],
    max_label: int,
) -> int:
    """Convert a fixed release or a custom cohort using the same MRI transform and atomic publication."""
    external = dataset == "BraTS-2023-SSA"
    args = parse_args(argv, dataset, sources)
    fixed = args.config is not None
    raw = args.raw_root
    minimum = args.minimum_size
    discovered = canonical.discover_sources(raw, args.source, source_specs=sources)
    inputs = [raw, *(path for _, path, _ in discovered)]
    cases, exclusions = canonical.discover_cases(
        discovered,
        args.exclude_case,
        allow_missing_exclusions=fixed,
    )
    selected = None
    if fixed:
        root = args.splits_dir
        inputs.append(root)
        lists = fixed_memberships(dataset, root, cases, sources)
        aliases = {
            alias: case.name
            for case in cases
            for alias in (case.original_name, case.name)
        }
        selected = release.select_names(args.case, aliases)
        if selected is not None:
            cases = [case for case in cases if case.name in selected]
            lists = release.subset_memberships(lists, selected)
        details = {
            "mode": "fixed",
            "counts": {key: len(names) for key, names in lists.items()},
        }
    else:
        partitions.apply_metadata(
            cases, args.name_mapping, rename=True, names_only=external
        )
        if external:
            lists, details = partitions.make_evaluation_lists(cases, args.splits_dir)
        else:
            partitions.apply_metadata(cases, args.split_manifest)
            lists, details = partitions.make_splits(
                dataset,
                cases,
                42 if args.seed is None else args.seed,
                args.splits_dir,
                args.group_by_patient or dataset == "BraTS-2025-GLI",
            )
    output = release.trial_output(args.output_dir, selected)
    key = "evaluation" if external and not fixed else "split"
    summary = {"output": str(output), "cases": len(cases)}
    if fixed:
        summary.update(
            dataset=dataset, partial=selected is not None, splits=details["counts"]
        )
    else:
        summary[key] = details
    canonical.validate_destination(output, inputs)
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0
    with canonical.staging_directory(output, inputs) as staging:
        if not fixed:
            for folder in ("vol", "seg", "sampling"):
                (staging / folder).mkdir()
        convert = partial(
            write_case,
            output=staging,
            minimum_size=minimum,
            max_label=max_label,
            fixed=fixed,
        )
        records, storage = release.convert_cases(
            dataset,
            cases,
            convert,
            args.workers,
            partial=selected is not None,
            fixed=fixed,
        )
        originals = original_memberships(dataset, cases) if fixed else {}
        raw_lists = staging / "original_name"
        if originals:
            raw_lists.mkdir()
        for folder, memberships in ((staging, lists), (raw_lists, originals)):
            for name, members in memberships.items():
                (folder / f"{name}.txt").write_text(
                    "".join(f"{member}\n" for member in members), encoding="utf-8"
                )
        samples = [
            {"original_name": c.original_name, "processed_name": c.name} for c in cases
        ]
        manifest = {
            "dataset": dataset,
            "status": "complete" if selected is None else "partial",
            "minimum_size": minimum,
            "channel_order": list(canonical.MODALITY_NAMES),
            key: details,
            "cases": records,
        }
        files = {"name_mapping": {"samples": samples}, "manifest": manifest}
        if fixed:
            manifest.update(
                case_count=len(cases),
                partial=selected is not None,
                exclusions=exclusions,
            )
            files["storage_manifest"] = storage
        else:
            for sample, case in zip(samples, cases):
                sample["original_directory"] = case.source_directory
            if external:
                manifest["purpose"] = "external_evaluation_only"
            else:
                manifest["exclusions"] = exclusions
            roles = {role for role, _, _ in discovered}
            manifest.update(
                raw_channel_order=list(canonical.CHANNEL_ORDER),
                label_mapping={str(i): i for i in range(max_label + 1)},
                sources=[
                    {"role": role, "directory": str(path), "labeled": labeled}
                    for role, path, labeled in discovered
                ],
                missing_source_roles=[
                    role for role, _, _ in sources if role not in roles
                ],
                storage={
                    "image": "float32 XYZC",
                    "label": "int64 XYZ",
                    "foreground": "int64 C-order flat indices where label > 0",
                    "codec": "ZSTD",
                    "clevel": 5,
                    "spatial_chunks": 64,
                    "spatial_blocks": 16,
                },
            )
        for name, payload in files.items():
            (staging / f"{name}.json").write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        # A custom cohort may contain only a held-out set. Fixed builds require all three lists.
        if (
            not external
            and selected is None
            and (fixed or all(lists[role] for role in ("train", "val", "test")))
        ):
            release.write_pretraining_lists(staging, dataset)
    print(json.dumps(summary, indent=2))
    return 0
