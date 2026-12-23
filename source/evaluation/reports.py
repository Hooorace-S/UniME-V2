from __future__ import annotations

import csv
import dataclasses
import os
import pathlib
import tempfile
from collections import abc

import numpy as np

from source.data import schema


def evaluation_paths(
    output_dir: str | pathlib.Path, split: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """Return the aggregate and per-case CSV destinations."""
    output = pathlib.Path(output_dir)
    return (
        output / f"{split}_results.csv",
        output / f"{split}_results_per_case_per_mask.csv",
    )


@dataclasses.dataclass(frozen=True)
class EvaluationSummary:
    """Keep unrounded mask-major records for cohort selection and case-macro reporting."""

    average: np.ndarray
    per_mask: np.ndarray
    aggregate_path: pathlib.Path
    long_form_path: pathlib.Path | None
    case_count: int
    mask_names: tuple[str, ...]
    schema: schema.DatasetSpec
    records: tuple[abc.Mapping[str, object], ...]

    @property
    def metrics(self) -> dict[str, float]:
        return dict(zip(self.schema.metric_names, self.average.tolist(), strict=True))

    @property
    def mean_dice(self) -> float:
        """Average the checkpoint selection regions across all modality masks."""
        # Checkpoint selection historically reduces all masks of one region before the next.
        return float(self.per_mask.ravel(order="F").mean())

    def write(self, epoch: int, *, directory: pathlib.Path | None = None) -> None:
        """Serialize all requested reports before replacing any prior scores."""
        parent = self.aggregate_path.parent if directory is None else directory
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            staging = pathlib.Path(temporary)
            aggregate = staging / self.aggregate_path.name
            with aggregate.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Metric", *self.mask_names, "Average"])
                writer.writerow(
                    [f"Epoch {int(epoch)}", *([""] * (len(self.mask_names) + 1))]
                )
                for name, scores, average in zip(
                    self.schema.metric_names, self.per_mask.T, self.average, strict=True
                ):
                    writer.writerow(
                        [
                            name,
                            *(f"{float(score):.6f}" for score in scores),
                            f"{float(average):.6f}",
                        ]
                    )
                writer.writerow([])
            paths = [aggregate]
            if self.long_form_path is not None:
                details = staging / self.long_form_path.name
                columns = ("epoch", "case", "mask", *self.schema.metric_names)
                with details.open("w", newline="", encoding="utf-8") as handle:
                    records = csv.DictWriter(handle, columns)
                    records.writeheader()
                    records.writerows(
                        {column: row[column] for column in columns}
                        for row in self.records
                    )
                paths.append(details)
            for path in paths:
                path.replace(parent / path.name)


def write_validation_history(
    path: pathlib.Path, epoch: int, summary: EvaluationSummary, composite: float
) -> None:
    """Update one epoch after its reports succeed, including when resuming after an interrupted validation."""
    header = [
        "Epoch",
        *(f"Dice_{name}" for name in summary.schema.metric_names),
        "Composite_Score",
    ]
    history: dict[int, list[str]] = {}
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            columns = next(reader, [])
            if columns != header:
                raise ValueError(
                    f"Incompatible validation history header in {path}. "
                    f"Expected {header}, found {columns}."
                )
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"Incomplete validation history row in {path}")
                history[int(row[0])] = row
    history[epoch] = [
        str(epoch),
        *(f"{score:.6f}" for score in summary.average),
        f"{composite:.6f}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = pathlib.Path(directory) / path.name
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(history[key] for key in sorted(history))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)


def write_evaluation_csv(
    output_dir: str | pathlib.Path,
    records: abc.Sequence[abc.Mapping[str, object]],
    *,
    spec: schema.DatasetSpec,
    mask_names: abc.Sequence[str],
    case_names: abc.Sequence[str],
    epoch: int,
    split: str,
    write_files: bool = True,
    write_details: bool = True,
) -> EvaluationSummary:
    """Select cases in mask-major order and average unrounded case scores in FP64."""
    names, cases = tuple(mask_names), tuple(case_names)
    for members in (cases, names):
        if not members or len(set(members)) != len(members):
            raise ValueError(
                "Evaluation requires nonempty case and mask lists without duplicates"
            )
    by_key = {(str(row["case"]), str(row["mask"])): row for row in records}
    if len(by_key) != len(records):
        raise ValueError("Evaluation records contain duplicate case/mask keys")
    try:
        rows = tuple(by_key[case, mask] for mask in names for case in cases)
    except KeyError as error:
        raise ValueError(
            f"Missing evaluation record for case/mask {error.args[0]}"
        ) from error

    values = np.asarray(
        [[row[name] for name in spec.metric_names] for row in rows], dtype=np.float64
    )
    per_mask = values.reshape(len(names), len(cases), len(spec.metric_names)).mean(
        axis=1
    )
    aggregate, details = evaluation_paths(output_dir, split)
    summary = EvaluationSummary(
        per_mask.mean(axis=0),
        per_mask,
        aggregate,
        details if write_details else None,
        len(cases),
        names,
        spec,
        rows,
    )
    if write_files:
        summary.write(epoch)
    return summary
