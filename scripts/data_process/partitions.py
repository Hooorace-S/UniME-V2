"""Custom cohorts for experiments outside the fixed release splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.data_process.canonical import Case, case_groups, read_membership, safe_name

SPLIT_RATIOS = (("train", 0.7), ("val", 0.1), ("test", 0.2))


def apply_metadata(
    cases: list[Case],
    path: Path | None,
    *,
    rename: bool = False,
    names_only: bool = False,
) -> None:
    """
    Apply optional output names, split assignments, and experiment grouping metadata in place.

    Args:
        cases (list[Case]): Discovered scans whose names or metadata may be updated.
        path (Path | None): Optional mapping, cases/samples records, or released sample_assignments JSON.
        names_only (bool): Require one processed name per record for an external cohort.
        rename (bool): Apply processed_name fields in addition to split and grouping metadata.

    Raises:
        ValueError: Records contain unknown or duplicate cases, colliding names, or conflicting official GLI identity.
    """
    if path is None:
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    match payload:
        case {"sample_assignments": assignments} if not names_only:
            if not isinstance(assignments, dict):
                raise ValueError(f"Expected a sample_assignments object in {path}")
            rows = [
                {"case_id": key, "subset": value} for key, value in assignments.items()
            ]
        case {"samples": samples} | {"cases": samples}:
            rows = samples
        case dict() if rename:
            rows = [
                {"original_name": key, "processed_name": value}
                for key, value in payload.items()
            ]
        case _:
            rows = payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of case records in {path}")
    by_name = {key: case for case in cases for key in {case.name, case.original_name}}
    fields = (
        "patient_id",
        "scan_timepoint",
        "treatment_status",
        "duplicate_component",
        "group_id",
        "site_id",
        "tumor_type",
        "subset",
    )
    visited: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Expected a case record in {path}: {row!r}")
        key = safe_name(
            row.get("original_name", row.get("case_id", row.get("processed_name")))
        )
        if key not in by_name:
            raise ValueError(f"Unknown case in {path}: {key!r}")
        case = by_name[key]
        if case.original_name in visited:
            raise ValueError(f"Duplicate case metadata in {path}: {key}")
        visited.add(case.original_name)
        processed = row.get("processed_name")
        if names_only:
            case.name = safe_name(processed)
            continue
        if rename and processed is not None:
            case.name = safe_name(processed)
        for field_name in fields:
            raw_value = row.get(field_name)
            if raw_value is None:
                continue
            value = str(raw_value)
            if not value.strip():
                raise ValueError(f"Empty {field_name} for {key} in {path}")
            if field_name == "subset" and value == "validation":
                value = "val"
            existing = case.metadata.get(field_name)
            if existing is not None and value != existing:
                raise ValueError(
                    f"Metadata {field_name} conflicts with the established identity or assignment for {key}"
                )
            case.metadata[field_name] = value
    # Reserve raw IDs too, since a swap would make the split lists ambiguous.
    for case in cases:
        if by_name.setdefault(case.name, case) is not case:
            raise ValueError(
                f"Name mapping collides with another case identifier: {case.name}"
            )


def split_counts(total: int) -> list[int]:
    """
    Allocate 7:1:2 targets using Hamilton rounding, retaining nonempty subsets when possible.

    Args:
        total (int): Number of cases or patient units to distribute.

    Returns:
        list[int]: Train, validation, and test counts that sum to total.
    """
    expected = [total * ratio for _, ratio in SPLIT_RATIOS]
    counts = [int(value) for value in expected]
    order = sorted(range(3), key=lambda i: counts[i] - expected[i])
    remainder = total - sum(counts)
    for index in order[:remainder]:
        counts[index] += 1
    if total >= 3:
        for index, count in enumerate(counts):
            if not count:
                donor = counts.index(max(counts))
                counts[donor] -= 1
                counts[index] += 1
    return counts


def make_splits(
    dataset: str,
    cases: Sequence[Case],
    seed: int,
    splits_dir: Path | None,
    group_by_patient: bool,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """
    Generate deterministic memberships or preserve explicit lists while checking group boundaries.

    Args:
        dataset (str): Source challenge and its default grouping policy.
        cases (Sequence[Case]): Selected scans whose metadata receives the final subset assignment in place.
        seed (int): Seed for generated memberships; explicit lists or subset metadata take precedence.
        splits_dir (Path | None): Optional directory containing train.txt, val.txt, and test.txt.
        group_by_patient (bool): Keep scans from one patient in the same subset.

    Returns:
        tuple[dict[str, list[str]], dict[str, Any]]: Split and label-availability lists followed by assignment metadata.
            Generated lists are sorted; explicit lists retain their supplied order.

    Raises:
        ValueError: Eligible cases are missing, subsets overlap, metadata conflicts, or a held-out group is divided.
    """
    aliases = {
        key: case.name for case in cases for key in {case.name, case.original_name}
    }
    groups = case_groups(cases, group_by_patient, dataset)
    eligible = {case.name for case in cases if case.labeled}
    policy, stratification = "labeled", "none"
    if dataset == "BraTS-2025-GLI":
        eligible = {case.name for case in cases}
        policy, stratification = "patient", "treatment phase"
    elif dataset == "BraTS-2024-GLI":
        eligible = {
            case.name for case in cases if case.role == "postoperative_training"
        }
        policy = "main_training"
    elif dataset == "BraTS-2024-GoAT":
        policy, stratification = "tumor", "tumor_type when supplied"
    generated_seed = None
    split_names = tuple(name for name, _ in SPLIT_RATIOS)
    lists: dict[str, list[str]] = {key: [] for key in split_names}
    if splits_dir is not None:
        for key in split_names:
            lists[key] = read_membership(splits_dir / f"{key}.txt", aliases)
        mode = "explicit_lists"
    elif any(case.metadata.get("subset") for case in cases):
        for case in cases:
            subset = case.metadata.get("subset")
            if subset is None:
                continue
            if subset not in split_names:
                raise ValueError(f"Unknown subset for {case.name}: {subset!r}")
            lists[subset].append(case.name)
        mode = "explicit_manifest"
    else:
        strata: dict[str, list[tuple[list[Case], int]]] = defaultdict(list)
        for group in groups:
            eligible_count = sum(case.name in eligible for case in group)
            if not eligible_count:
                continue
            weight = (
                len({case.metadata["patient_id"] for case in group})
                if group_by_patient
                else eligible_count
            )
            stratum = "all"
            if policy == "patient":
                phases = {case.metadata.get("treatment_status") for case in group}
                stratum = "both" if len(phases) > 1 else str(next(iter(phases)))
            elif policy == "tumor":
                tumors = {
                    str(case.metadata.get("tumor_type", "unknown")).upper()
                    for case in group
                    if case.labeled
                }
                stratum = "+".join(sorted(tumors))
            strata[stratum].append((group, weight))
        rng = random.Random(seed)
        for stratum in sorted(strata):
            units = strata[stratum]
            rng.shuffle(units)
            units.sort(key=lambda item: item[1], reverse=True)
            targets = split_counts(sum(weight for _, weight in units))
            assigned = [0, 0, 0]
            for group, weight in units:
                index = max(range(3), key=lambda i: targets[i] - assigned[i])
                lists[split_names[index]].extend(case.name for case in group)
                assigned[index] += weight
        for names in lists.values():
            names.sort()
        mode = "generated"
        generated_seed = seed
    assignment: dict[str, str] = {}
    for subset in split_names:
        for name in lists[subset]:
            if name in assignment:
                raise ValueError(f"Case occurs in multiple splits: {name}")
            assignment[name] = subset
    missing = eligible - assignment.keys()
    if missing:
        raise ValueError(f"Split manifests omit eligible cases: {sorted(missing)[:10]}")
    if splits_dir is not None:
        for case in cases:
            declared = case.metadata.get("subset")
            if declared is not None and declared != assignment.get(case.name):
                raise ValueError(f"Split lists disagree with metadata for {case.name}")
    for group in groups:
        subsets = {assignment[case.name] for case in group if case.name in assignment}
        if len(subsets) > 1:
            raise ValueError(
                f"Patient/group/site leakage across splits: {[case.name for case in group]}"
            )
        if subsets & {"val", "test"} and any(
            case.name not in assignment for case in group
        ):
            raise ValueError(
                f"Held-out group has unassigned scans; include the whole group in its split: {[c.name for c in group]}"
            )
    for case in cases:
        case.metadata["subset"] = assignment.get(case.name, "unsplit")
    lists["labeled"] = sorted(case.name for case in cases if case.labeled)
    lists["unlabeled"] = sorted(case.name for case in cases if not case.labeled)
    lists["labeled_unsplit"] = sorted(set(lists["labeled"]) - assignment.keys())
    if policy == "patient":
        for phase in ("preoperative", "postoperative"):
            lists[f"test_{phase}"] = sorted(
                case.name
                for case in cases
                if assignment[case.name] == "test"
                and case.metadata.get("treatment_status") == phase
            )
    elif policy == "tumor":
        test = set(lists["test"])
        known_tumors = {
            case.name: str(case.metadata["tumor_type"]).lower()
            for case in cases
            if case.name in test and case.metadata.get("tumor_type")
        }
        seen_tumors: set[str] = set()
        for tumor in ("gli", "men", "met"):
            key = f"test_{tumor}"
            if splits_dir is not None and (path := splits_dir / f"{key}.txt").is_file():
                names = read_membership(path, aliases)
                if not set(names) <= test:
                    raise ValueError(f"{key}.txt contains cases outside test.txt")
                if any(known_tumors.get(name, tumor) != tumor for name in names):
                    raise ValueError(f"{key}.txt disagrees with declared tumor types")
            else:
                names = sorted(
                    name for name, kind in known_tumors.items() if kind == tumor
                )
            if not seen_tumors.isdisjoint(names):
                raise ValueError("Tumor-specific test lists overlap")
            if names:
                seen_tumors.update(names)
                lists[key] = names
    return lists, {
        "mode": mode,
        "seed": generated_seed,
        "ratios": dict(SPLIT_RATIOS),
        "policy": policy,
        "group_by_patient": group_by_patient,
        "grouping": "patient when enabled; explicit group_id/site_id/duplicate_component; known duplicate links",
        "stratification": stratification,
        "counts": {key: len(names) for key, names in lists.items()},
    }


def make_evaluation_lists(
    cases: Sequence[Case], splits_dir: Path | None
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """
    Inventory all scans and select labeled external-evaluation cases without creating training partitions.

    Args:
        cases (Sequence[Case]): Discovered scans with their resolved output names.
        splits_dir (Path | None): Optional directory containing zero_shot_test.txt and optional complete label inventories.

    Returns:
        tuple[dict[str, list[str]], dict[str, Any]]: Labeled, unlabeled, and zero_shot_test memberships, followed by their
            selection mode and counts. Explicit lists retain order and accept either raw or output identifiers.
    """
    aliases = {
        key: case.name for case in cases for key in {case.name, case.original_name}
    }
    lists = {
        "labeled": sorted(case.name for case in cases if case.labeled),
        "unlabeled": sorted(case.name for case in cases if not case.labeled),
    }
    if not lists["labeled"]:
        raise ValueError("External evaluation requires at least one labeled case")
    if splits_dir is None:
        lists["zero_shot_test"] = lists["labeled"].copy()
        mode = "all_labeled"
    else:
        for key in ("labeled", "unlabeled"):
            path = splits_dir / f"{key}.txt"
            if path.is_file():
                names = read_membership(path, aliases)
                if set(names) != set(lists[key]):
                    raise ValueError(
                        f"{path} must match every discovered {key} case exactly"
                    )
                lists[key] = names
        lists["zero_shot_test"] = read_membership(
            splits_dir / "zero_shot_test.txt", aliases
        )
        mode = "explicit_lists"
        if not lists["zero_shot_test"]:
            raise ValueError(
                "zero_shot_test.txt must contain at least one labeled case"
            )
        unlabeled = set(lists["zero_shot_test"]) - set(lists["labeled"])
        if unlabeled:
            raise ValueError(
                f"zero_shot_test.txt contains unlabeled cases: {sorted(unlabeled)}"
            )
    return lists, {
        "mode": mode,
        "policy": "external_evaluation_only",
        "counts": {key: len(names) for key, names in lists.items()},
    }
