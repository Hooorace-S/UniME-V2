from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib
import re
import typing
from collections import abc


if typing.TYPE_CHECKING:
    from source.config import common, pretrain


@dataclasses.dataclass(frozen=True, slots=True)
class CaseSelection:
    """Separate the scoring cohort from exclusions and declared MRI-only cases."""

    requested: tuple[str, ...]
    included: tuple[str, ...]
    excluded: tuple[str, ...]
    declared_unlabeled: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class PretrainingSelection:
    """Keep the selected optimization order and the held-out validation snapshot."""

    selected: tuple[str, ...]
    validation_cases: tuple[str, ...] | None
    use_unlabeled_data: bool


def resolve_dataset_root(data_root: str | pathlib.Path, dataset: str) -> pathlib.Path:
    """Resolve a canonical dataset name under a parent directory or use a physical dataset root."""

    root = pathlib.Path(data_root).expanduser()
    if (root / "vol").is_dir():
        return root
    return root / dataset


def case_list_path(
    dataset_root: str | pathlib.Path, list_path_or_key: str | pathlib.Path
) -> pathlib.Path:
    """Resolve an explicit filename or dataset list key without requiring the file yet."""

    candidate = pathlib.Path(list_path_or_key).expanduser()
    if not candidate.suffix:
        candidate = candidate.with_suffix(".txt")
    if candidate.is_absolute() or candidate.is_file():
        return candidate
    return pathlib.Path(dataset_root) / candidate


def validate_names(
    names: abc.Iterable[str], *, source: object, allow_empty: bool = False
) -> list[str]:
    """Validate unique case identifiers without changing declared membership order."""

    if isinstance(names, (str, bytes)):
        raise TypeError("Case identifiers must be a sequence of names")
    result = list(names)
    if not result and not allow_empty:
        raise ValueError(f"Case selection is empty: {source}")
    if not all(_valid_case_name(name) for name in result):
        raise ValueError(
            f"Case selection contains an invalid case identifier: {source}"
        )
    if len(result) != len(set(result)):
        raise ValueError(
            f"Case selection contains duplicate case identifiers: {source}"
        )
    return result


def _valid_case_name(name: object) -> typing.TypeGuard[str]:
    return (
        isinstance(name, str)
        and bool(name)
        and name == name.strip()
        and pathlib.Path(name).name == name
        and name not in {".", ".."}
    )


def read_split(
    root: str | pathlib.Path,
    list_path: str | pathlib.Path | None = None,
    *,
    allow_empty: bool = False,
    sort: bool = False,
) -> list[str]:
    """
    Read validated case identifiers in file order, or sorted order when requested.

    Args:
        root (str | pathlib.Path): Dataset directory, or the complete membership filename when list_path is omitted.
        list_path (str | pathlib.Path | None): Split key, relative filename, or explicit path.
        allow_empty (bool): Whether an empty membership list is valid.
        sort (bool): Whether to sort membership for pretraining and direct file-based training datasets.

    Returns:
        list[str]: Unique case identifiers; blank lines are ignored.
    """

    path = pathlib.Path(root) if list_path is None else case_list_path(root, list_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    names = validate_names(
        filter(None, map(str.strip, lines)), source=path, allow_empty=allow_empty
    )
    if sort:
        names.sort()
    return names


def dataset_names(
    root: str | pathlib.Path,
    names: abc.Sequence[str] | str | pathlib.Path,
    *,
    sort_file: bool,
) -> list[str]:
    """Sort training files on request while keeping explicit memberships in caller order."""
    if isinstance(names, (str, pathlib.Path)):
        return read_split(root, names, sort=sort_file)
    return validate_names(names, source=names)


def ensure_disjoint_splits(**splits: abc.Iterable[str]) -> None:
    """Reject shared case identifiers between every pair of named splits."""

    memberships = ((role, set(names)) for role, names in splits.items())
    for (left_name, left), (right_name, right) in itertools.combinations(
        memberships, 2
    ):
        if overlap := left.intersection(right):
            raise ValueError(
                f"Dataset splits {left_name!r} and {right_name!r} overlap: {sorted(overlap)[:5]}"
            )


def validate_met_patient_splits(
    root: pathlib.Path,
    memberships: abc.Mapping[str, abc.Sequence[str]],
    *,
    unlabeled: abc.Sequence[str] = (),
) -> tuple[str, ...]:
    """Check MET patient separation and return eligible additional MRI sessions in their input order."""

    path = root / "name_mapping.json"
    mapping = json.loads(path.read_bytes())
    records = mapping.get("samples") if isinstance(mapping, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"MET requires a samples list in {path}")
    patients: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"MET requires case records in {path}")
        name = record.get("processed_name")
        patient = record.get("patient_id")
        if (
            not _valid_case_name(name)
            or name in patients
            or not isinstance(patient, str)
            or not patient.strip()
        ):
            raise ValueError(
                f"MET requires unique processed names and nonempty patient IDs in {path}"
            )
        patients[name] = patient.strip()

    quarantined = set(read_split(root / "quarantine.txt", allow_empty=True))
    split_cases = set().union(*memberships.values())
    missing = split_cases.union(unlabeled, quarantined).difference(patients)
    if missing:
        raise ValueError(
            f"MET cases missing from the patient mapping: {sorted(missing)[:5]}"
        )
    selected_quarantined = quarantined.intersection(split_cases)
    if selected_quarantined:
        raise ValueError(
            f"MET split contains quarantined cases: {sorted(selected_quarantined)[:5]}"
        )

    # A labeled training scan stays eligible when a different session from its patient was quarantined.
    excluded_patients = {patients[name] for name in quarantined}
    patient_splits = {}
    for role, names in memberships.items():
        group = {patients[name] for name in names}
        patient_splits[f"{role} patients"] = group
        if role != "train":
            excluded_patients.update(group)
    ensure_disjoint_splits(**patient_splits)
    return tuple(name for name in unlabeled if patients[name] not in excluded_patients)


def _gli_case_records(
    path: pathlib.Path,
) -> abc.Iterator[tuple[list[str], dict[str, str]]]:
    """Read GLI aliases and group identities from a manifest or a raw-to-processed name mapping."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected an object in {path}")
    if "cases" in payload or "samples" in payload:
        records = payload.get("cases", payload.get("samples"))
        if not isinstance(records, list):
            raise ValueError(f"Expected a cases or samples list in {path}")
    elif path.name == "name_mapping.json":
        records = [
            {"original_name": raw, "processed_name": processed}
            for raw, processed in payload.items()
        ]
    else:
        raise ValueError(f"Missing cases or samples in {path}")

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid GLI record {index} in {path}")
        names = []
        for field in ("case_id", "processed_name", "original_name"):
            if field in record:
                name = record[field]
                if not _valid_case_name(name):
                    raise ValueError(f"Invalid {field} in record {index} of {path}")
                names.append(name)
        if not names:
            raise ValueError(f"Missing GLI case identifier in record {index} of {path}")
        groups = {}
        for field in ("patient_id", "duplicate_component", "group_id", "site_id"):
            value = record.get(field)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {field} in record {index} of {path}")
            groups[field] = value.strip()
        yield names, groups


def validate_patient_splits(root: pathlib.Path, **splits: abc.Sequence[str]) -> None:
    """Reject cross-split patient or duplicate groups discoverable from raw IDs and optional case metadata."""

    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(key: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(keys: list[tuple[str, str]]) -> None:
        representative = find(keys[0])
        for key in keys[1:]:
            parent[find(key)] = representative

    # A raw scan can occur in the split, the manifest and the name mapping.
    # Recover its patient once, after joining all aliases and explicit groups.
    identifiers = set(itertools.chain.from_iterable(splits.values()))
    for filename in ("manifest.json", "name_mapping.json"):
        path = root / filename
        if not path.is_file():
            continue
        for names, groups in _gli_case_records(path):
            identifiers.update(names)
            keys = [("case", name) for name in names]
            keys.extend(groups.items())
            join(keys)

    for name in identifiers:
        match = re.fullmatch(r"(BraTS-GLI-\d+)-\d{3}", name)
        if match:
            join([("case", name), ("patient_id", match[1])])

    for first, second in (
        ("02486", "02488"),
        ("02570", "02639"),
        ("02524", "02630"),
        ("02597", "02632"),
    ):
        join(
            [
                ("patient_id", f"BraTS-GLI-{first}"),
                ("patient_id", f"BraTS-GLI-{second}"),
            ]
        )

    owners: dict[tuple[str, str], tuple[str, str]] = {}
    for split, names in splits.items():
        for name in names:
            group = find(("case", name))
            if group in owners and owners[group][0] != split:
                previous_split, previous_name = owners[group]
                raise ValueError(
                    f"BraTS-2025-GLI patient/group leakage between {previous_split} case {previous_name} "
                    f"and {split} case {name}"
                )
            owners[group] = split, name


def training_memberships(
    root: pathlib.Path, args: common.RunConfig, *, pretraining_list: str | None = None
) -> dict[str, list[str]]:
    """Read the stage's ordered training list and its held-out groups."""
    met = args.dataset_name == "BraTS-2025-MET"
    memberships = {}
    for role, filename, override, required in (
        ("train", pretraining_list or "train.txt", args.train_list, True),
        ("val", "val.txt", args.val_list, met or pretraining_list is None),
        ("test", "test.txt", args.test_list, met),
    ):
        default = root / filename
        if override is None and not required and not default.is_file():
            continue
        path = default if override is None else case_list_path(root, override)
        names = read_split(path)
        if path.absolute() != default.absolute():
            if role == "train" and pretraining_list is not None:
                if not set(names).issubset(read_split(default)):
                    raise ValueError(
                        f"Custom pretraining cases must be a subset of {default}"
                    )
            # A reporting subset must still protect every case in the benchmark test set.
            if role == "test" and default.is_file():
                benchmark = read_split(default)
                if set(names).issubset(benchmark):
                    names = benchmark
        memberships[role] = names
    return memberships


def select_pretraining_cases(
    root: pathlib.Path, args: pretrain.PretrainConfig
) -> PretrainingSelection:
    """Use the selected file in its declared order and reject held-out or ineligible cases."""
    if not isinstance(args.use_unlabeled_data, bool):
        raise TypeError("use_unlabeled_data must be a bool")
    filename = "pretrain_ext.txt" if args.use_unlabeled_data else "pretrain.txt"
    memberships = training_memberships(root, args, pretraining_list=filename)
    selected = tuple(memberships["train"])
    pool = root / "unlabeled.txt"
    declared = set(read_split(pool, allow_empty=True)) if pool.is_file() else set()
    additional = tuple(name for name in selected if name in declared)
    if args.dataset_name == "BraTS-2025-MET":
        eligible = validate_met_patient_splits(root, memberships, unlabeled=additional)
        if eligible != additional:
            raise ValueError(
                "MET pretraining includes an MRI-only scan from a quarantined patient"
            )
    else:
        ensure_disjoint_splits(**memberships)
        if args.dataset_name == "BraTS-2025-GLI":
            validate_patient_splits(root, **memberships)
    # Inventories limit what a file may contain. They never supply cases or change their order.
    if additional and not args.use_unlabeled_data:
        raise ValueError(
            "pretrain.txt must not include scans declared in unlabeled.txt"
        )
    supervised = set(selected).difference(additional)
    for inventory in ("train.txt", "labeled.txt"):
        path = root / inventory
        if path.is_file() and not supervised.issubset(read_split(path)):
            raise ValueError(
                f"{filename} contains ineligible cases outside {inventory}"
            )
    validation = tuple(sorted(memberships["val"])) if "val" in memberships else None
    return PretrainingSelection(selected, validation, args.use_unlabeled_data)


def select_labeled_cases[Key](
    root: pathlib.Path,
    memberships: abc.Mapping[Key, abc.Sequence[str]],
) -> dict[Key, CaseSelection]:
    """Filter parsed split memberships against one snapshot of the dataset's labeled and unlabeled lists."""

    labeled = set(read_split(root / "labeled.txt", allow_empty=True))
    pool_path = root / "unlabeled.txt"
    unlabeled = (
        set(read_split(pool_path, allow_empty=True)) if pool_path.is_file() else set()
    )
    labeled.difference_update(unlabeled)
    selections = {}
    for key, requested in memberships.items():
        included, excluded = [], []
        for name in requested:
            (included if name in labeled else excluded).append(name)
        selections[key] = CaseSelection(
            requested=tuple(requested),
            included=tuple(included),
            excluded=tuple(excluded),
            declared_unlabeled=tuple(name for name in excluded if name in unlabeled),
        )
    return selections
