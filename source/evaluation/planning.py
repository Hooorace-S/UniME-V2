from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import pathlib
from collections import abc

from source.data import datasets, schema, splits, storage


@dataclasses.dataclass(frozen=True)
class EvaluationTask:
    """
    Select one labeled cohort and its output directory.

    Args:
        dataset (str): Canonical physical dataset name, including its label schema.
        data_root (pathlib.Path): Physical directory containing vol/, seg/, and labeled.txt.
        split_list (pathlib.Path): Absolute membership-file path, preserving its declared case order.
        output_subdir (pathlib.Path): Directory relative to the evaluation output root.
        reuse_test_scores (bool): Select this subset from the first task's unrounded scores.
        cohort (str | None): Published GoAT cohort name, including ALL for the five-group summary.
    """

    dataset: str
    data_root: pathlib.Path
    split_list: pathlib.Path
    output_subdir: pathlib.Path
    reuse_test_scores: bool = False
    cohort: str | None = None


def is_full_goat(plan: abc.Sequence[EvaluationTask]) -> bool:
    """Distinguish the six-cohort protocol from single-list GoAT and GLI phase reports."""
    return len(plan) > 1 and plan[0].dataset == "BraTS-2024-GoAT"


def add_evaluation_plan_arguments(parser: argparse.ArgumentParser) -> None:
    """Share final-test cohort and external-root options between evaluation and fine-tuning."""
    parser.add_argument(
        "--evaluation-plan",
        choices=("auto", "single", "goat"),
        default="auto",
        help="auto expands GoAT testing to all six cohorts; single evaluates only the requested list",
    )
    parser.add_argument(
        "--evaluation-data-root",
        help="Parent of BraTS-2023-SSA and UCSF-PDGM roots, defaulting to the GoAT directory's parent",
    )
    parser.add_argument(
        "--ssa-data-root", help="Override the processed BraTS-2023-SSA directory"
    )
    parser.add_argument(
        "--ucsf-data-root", help="Override the processed UCSF-PDGM directory"
    )


def build_evaluation_plan(
    dataset: str,
    data_root: str | pathlib.Path,
    *,
    split: str = "test",
    split_list: str | pathlib.Path | None = None,
    evaluation_plan: str = "auto",
    evaluation_data_root: str | pathlib.Path | None = None,
    ssa_data_root: str | pathlib.Path | None = None,
    ucsf_data_root: str | pathlib.Path | None = None,
) -> tuple[EvaluationTask, ...]:
    """
    Resolve single, GLI phase or GoAT test cohorts without reading arrays or membership files.

    GoAT evaluates its test membership once for GLI/MEN/MET, followed by SSA and UCSF-PDGM.
    The first report pools all five cohorts, weighting each labeled case equally.
    BraTS-2025-GLI reports both treatment phases if phase lists are available. Validation and an explicit
    split_list each select a single cohort. Every task uses the same checkpoint.

    Args:
        dataset (str): Training/evaluation dataset name or alias.
        data_root (str | pathlib.Path): Processed dataset directory or its parent.
        split (str): val or test; controls the default membership and report filenames.
        split_list (str | pathlib.Path | None): Explicit single-cohort override, resolved with the loader's normal path rules.
        evaluation_plan (str): auto, single, or goat. The explicit goat plan requires GoAT testing.
        evaluation_data_root (str | pathlib.Path | None): Parent containing external SSA and UCSF-PDGM datasets.
        ssa_data_root (str | pathlib.Path | None): Explicit SSA dataset directory or its parent.
        ucsf_data_root (str | pathlib.Path | None): Explicit UCSF-PDGM directory or its parent.

    Returns:
        tuple[EvaluationTask, ...]: Ordered tasks sharing one checkpoint and inference configuration.
    """
    spec = schema.get_dataset_spec(dataset)
    if split not in {"val", "test"} or evaluation_plan not in {
        "auto",
        "single",
        "goat",
    }:
        raise ValueError("Use val/test split and auto/single/goat evaluation plan")
    goat_test = spec.name == "BraTS-2024-GoAT" and split == "test"
    if evaluation_plan == "goat" and not goat_test:
        raise ValueError(
            "The goat evaluation plan requires --dataset BraTS-2024-GoAT --split test"
        )
    if not spec.trainable and split != "test":
        raise ValueError(f"Dataset {spec.name} is only available for external testing")
    root = splits.resolve_dataset_root(data_root, spec.name).absolute()
    if split_list is not None:
        membership = splits.case_list_path(root, split_list).absolute()
        return (EvaluationTask(spec.name, root, membership, pathlib.Path()),)
    if spec.name == "BraTS-2025-GLI" and split == "test" and evaluation_plan == "auto":
        phases = ("test_preoperative", "test_postoperative")
        # Finding either list commits the plan to validating both halves of the partition.
        if any((root / f"{key}.txt").exists() for key in phases):
            return tuple(
                EvaluationTask(
                    spec.name,
                    root,
                    root / f"{key}.txt",
                    pathlib.Path(key),
                    reuse_test_scores=key != "test",
                )
                for key in ("test", *phases)
            )
    if not goat_test or evaluation_plan == "single":
        membership = root / (spec.test_list if split == "test" else "val.txt")
        return (EvaluationTask(spec.name, root, membership, pathlib.Path()),)

    tasks = [
        EvaluationTask(
            spec.name,
            root,
            root / f"{key}.txt",
            pathlib.Path("GoAT") / key,
            reuse_test_scores=key != "test",
            cohort=cohort,
        )
        for key, cohort in (
            ("test", "ALL"),
            ("test_gli", "GLI"),
            ("test_men", "MEN"),
            ("test_met", "MET"),
        )
    ]
    external_root = (
        pathlib.Path(evaluation_data_root).expanduser().absolute()
        if evaluation_data_root
        else root.parent
    )
    for name, canonical, override in (
        ("SSA", "BraTS-2023-SSA", ssa_data_root),
        ("UCSF", "UCSF-PDGM", ucsf_data_root),
    ):
        external = (
            splits.resolve_dataset_root(override, canonical).absolute()
            if override
            else external_root / canonical
        )
        tasks.append(
            EvaluationTask(
                canonical,
                external,
                external / "zero_shot_test.txt",
                pathlib.Path(name) / "zero_shot_test",
                cohort=name,
            )
        )
    return tuple(tasks)


def _check_heldout_cases(
    task: EvaluationTask,
    names: abc.Sequence[str],
    training_config: abc.Mapping[str, object],
) -> None:
    """Prefer the checkpoint's actual selections over local split defaults when testing a matching dataset."""
    root = task.data_root
    groups: dict[str, abc.Sequence[str]] = {"test": names}
    for role, key in (("train", "training_cases"), ("val", "validation_cases")):
        saved = training_config.get(key)
        path = root / f"{role}.txt"
        if saved is not None:
            if not isinstance(saved, (tuple, list)):
                raise TypeError(f"Checkpoint {key} must be a sequence of case names")
            groups[role] = splits.validate_names(saved, source=key)
        elif path.is_file():
            groups[role] = splits.read_split(path)
    splits.ensure_disjoint_splits(**groups)
    if task.dataset == "BraTS-2025-GLI":
        splits.validate_patient_splits(root, **groups)
    elif task.dataset == "BraTS-2025-MET" and (
        (root / "name_mapping.json").is_file() or (root / "quarantine.txt").is_file()
    ):
        splits.validate_met_patient_splits(root, groups)


@dataclasses.dataclass(frozen=True)
class EvaluationCohort:
    """Keep the requested and scored members together, with a dataset only for cohorts requiring inference."""

    task: EvaluationTask
    selection: splits.CaseSelection
    dataset: datasets.FullVolumeDataset | None


def _check_external_release(
    root: pathlib.Path, spec: schema.DatasetSpec, *, full_goat: bool
) -> None:
    """Check declared cohort identities while allowing local datasets without release manifests."""
    for filename, field in (
        ("manifest.json", "dataset"),
        ("storage_manifest.json", "dataset_name"),
    ):
        path = root / filename
        if not path.exists():
            continue
        metadata = json.loads(path.read_bytes())
        if not isinstance(metadata, dict):
            raise ValueError(f"Expected a JSON object in {path}")
        declared = metadata.get(field, spec.name)
        if isinstance(declared, dict):
            declared = declared.get("name", declared.get("key"))
        if not isinstance(declared, str) or schema.find_dataset_spec(declared) != spec:
            raise ValueError(f"Expected {spec.name} in {path}, found {declared!r}")
        partial = metadata.get("partial", False)
        if not isinstance(partial, bool):
            raise ValueError(f"Expected a boolean partial flag in {path}")
        if full_goat and (
            partial
            or metadata.get("status") == "partial"
            or metadata.get("complete") is False
        ):
            raise ValueError(
                f"Full GoAT evaluation cannot use a partial {spec.name} release: {path}"
            )


def _select_memberships(
    plan: abc.Sequence[EvaluationTask], split: str
) -> dict[EvaluationTask, splits.CaseSelection]:
    """Read each physical dataset's split and label lists once, preserving the requested order."""
    groups: dict[tuple[pathlib.Path, str], list[EvaluationTask]] = {}
    for task in plan:
        groups.setdefault((task.data_root, task.dataset), []).append(task)

    full_goat = is_full_goat(plan)
    external_roots: dict[pathlib.Path, str] = {}
    selections = {}
    for (root, name), tasks in groups.items():
        spec = schema.get_dataset_spec(name)
        if not spec.trainable:
            other = external_roots.setdefault(root.resolve(), name)
            if other != name:
                raise ValueError(f"{other} and {name} require distinct external roots")
            _check_external_release(root, spec, full_goat=full_goat)
        requested = {
            task.split_list: splits.read_split(task.split_list) for task in tasks
        }
        canonical = root / spec.test_list
        if split == "test" and requested.keys() != {canonical}:
            allowed = set(
                requested[canonical]
                if canonical in requested
                else splits.read_split(canonical)
            )
            for path, names in requested.items():
                if path != canonical and not allowed.issuperset(names):
                    raise ValueError(
                        f"Evaluation membership contains cases outside the canonical held-out list: {path}"
                    )
        by_path = splits.select_labeled_cases(root, requested)
        for task in tasks:
            selection = by_path[task.split_list]
            if not selection.included:
                raise ValueError(f"No labeled cases to evaluate in {task.split_list}")
            if not spec.trainable and selection.excluded:
                raise ValueError(
                    f"Every external evaluation case must be labeled: {task.split_list}"
                )
            if (
                name == "BraTS-2024-GoAT"
                and selection.excluded != selection.declared_unlabeled
            ):
                raise ValueError(
                    f"GoAT cases missing from labeled.txt and unlabeled.txt: {task.split_list}"
                )
            selections[task] = selection
    return selections


def _validate_partition(
    first: EvaluationTask, selections: abc.Mapping[EvaluationTask, splits.CaseSelection]
) -> None:
    """GLI phases cover all scans. GoAT tumor types cover labeled scans because MRI-only siblings may lack a type."""
    subsets = [task for task in selections if task.reuse_test_scores]
    if not subsets:
        return
    goat = first.dataset == "BraTS-2024-GoAT"
    covered: set[str] = set()
    for task in subsets:
        if task == first or (task.dataset, task.data_root) != (
            first.dataset,
            first.data_root,
        ):
            raise ValueError(
                "Only subsets of the first test cohort may reuse its scores"
            )
        selection = selections[task]
        subset = selection.included if goat else selection.requested
        if not covered.isdisjoint(subset):
            raise ValueError(f"Test subsets overlap: {task.split_list}")
        covered.update(subset)
    overall = selections[first]
    if covered != set(overall.included if goat else overall.requested):
        raise ValueError(
            f"Subsets must partition the test cohort in {first.split_list}"
        )


@contextlib.contextmanager
def open_datasets(
    plan: abc.Sequence[EvaluationTask],
    split: str,
    *,
    checkpoint_dataset: str | None = None,
    training_config: abc.Mapping[str, object] | None = None,
) -> abc.Iterator[list[EvaluationCohort]]:
    """Validate all memberships and array headers before inference. Close even partially opened plans on failure."""
    if not plan:
        raise ValueError("The evaluation plan is empty")
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    if training_config is not None and not isinstance(training_config, abc.Mapping):
        raise TypeError("Checkpoint training_config must be a mapping")
    source = (
        schema.find_dataset_spec(checkpoint_dataset)
        if checkpoint_dataset is not None
        else None
    )
    selections = _select_memberships(plan, split)
    _validate_partition(plan[0], selections)
    with contextlib.ExitStack() as stack:
        cohorts = []
        for task in plan:
            selection = selections[task]
            if task.reuse_test_scores:
                cohorts.append(EvaluationCohort(task, selection, None))
                continue
            spec = schema.get_dataset_spec(task.dataset)
            if split == "test" and spec.trainable:
                saved = (
                    training_config
                    if spec == source and training_config is not None
                    else {}
                )
                _check_heldout_cases(task, selection.requested, saved)
            if task.dataset == "BraTS-2024-GoAT" and selection.excluded:
                storage.validate_processed_cases(
                    task.data_root,
                    selection.excluded,
                    require_labels=False,
                    require_foreground=False,
                    strict_b2nd_dtype=False,
                )
            dataset = datasets.FullVolumeDataset(
                task.data_root, selection.included, num_classes=spec.num_classes
            )
            stack.callback(dataset.close)
            cohorts.append(EvaluationCohort(task, selection, dataset))
        yield cohorts


def validate_evaluation_plan(
    plan: abc.Sequence[EvaluationTask], *, split: str = "test"
) -> None:
    """Fail early on missing lists, invalid cohort partitions, unlabeled members, or missing/malformed arrays."""
    with open_datasets(plan, split):
        pass
