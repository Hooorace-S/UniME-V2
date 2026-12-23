from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import re
import sys
import types
import typing
from uuid import uuid4

import yaml

if typing.TYPE_CHECKING:
    from source.config.finetune import TrainingConfig
    from source.config.pretrain import PretrainConfig


@dataclasses.dataclass(frozen=True)
class RunArtifacts:
    """Paths owned by a training run. Building the paths does not touch the filesystem."""

    root: pathlib.Path
    text_log: pathlib.Path
    metrics_jsonl: pathlib.Path
    validation_csv: pathlib.Path
    config_yaml: pathlib.Path
    state_dir: pathlib.Path
    weights_dir: pathlib.Path

    @classmethod
    def build(cls, config: PretrainConfig | TrainingConfig) -> RunArtifacts:
        """Honor an explicit destination, otherwise use the dataset, seed, model and run identifier."""
        if config.output_dir is not None:
            root = pathlib.Path(config.output_dir).expanduser()
        else:
            components = (
                config.dataset_name,
                config.model_name,
                config.uni_encoder_size,
                config.run_id,
            )
            for component in components:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", component):
                    raise ValueError(f"Invalid run path component: {component!r}")
            root = (
                pathlib.Path(config.log_root)
                / f"{config.dataset_name}-{config.seed}"
                / config.model_name
                / config.uni_encoder_size
                / config.run_id
            )
        return cls(
            root=root,
            text_log=root / "run.log",
            metrics_jsonl=root / "metrics.jsonl",
            validation_csv=root / "validation.csv",
            config_yaml=root / "config.yaml",
            state_dir=root / "state",
            weights_dir=root / "weights",
        )

    def prepare(self, *, resume: bool) -> None:
        """
        Create the run directory while protecting existing artifacts from a fresh invocation.

        Args:
            resume (bool): Continue a training state in this directory, creating the directory when needed.
        """
        if (
            not resume
            and self.root.exists()
            and (not self.root.is_dir() or any(self.root.iterdir()))
        ):
            raise FileExistsError(
                f"Refusing to mix a fresh run with existing artifacts: {self.root}"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(exist_ok=True)
        self.weights_dir.mkdir(exist_ok=True)

    def check_resume_destination(self, snapshot: pathlib.Path) -> None:
        """Allow relocation into an empty directory or continuation from this run's current snapshot."""
        if not self.root.exists() or not any(self.root.iterdir()):
            return
        latest = self.state_dir / "last"
        if (
            self.state_dir.is_symlink()
            or self.weights_dir.is_symlink()
            or (self.state_dir / "snapshots").is_symlink()
        ):
            raise ValueError("A resumed run must own its state and weights directories")
        if snapshot.parent != (self.state_dir / "snapshots").resolve():
            raise FileExistsError(
                f"Refusing to resume into a different nonempty run: {self.root}"
            )
        if latest.exists() and snapshot != latest.resolve():
            raise ValueError(
                f"Resume from the current snapshot {latest} or choose a new empty directory"
            )


class Logger:
    """Write text and JSONL records without replacing stdout."""

    def __init__(
        self,
        logfile: str | pathlib.Path | None = None,
        metrics_file: str | pathlib.Path | None = None,
        *,
        artifacts: RunArtifacts | None = None,
        clear_metrics: bool = True,
        console: typing.TextIO | None = None,
    ) -> None:
        """
        Args:
            logfile (str | pathlib.Path | None): Optional append-only text-log path.
            metrics_file (str | pathlib.Path | None): Optional JSONL metrics path.
            artifacts (RunArtifacts | None): Training paths opened only after resume checks pass.
            clear_metrics (bool): Whether to truncate ``metrics_file`` at startup.
            console (typing.TextIO | None): Console stream; ``None`` selects ``sys.stdout``.
        """
        self._console = sys.stdout if console is None else console
        self.closed = False
        self.artifacts = artifacts
        self._log: typing.TextIO | None = None
        self.metrics_file: pathlib.Path | None = None
        self._open_files(logfile, metrics_file, clear_metrics=clear_metrics)

    def _open_files(
        self,
        logfile: str | pathlib.Path | None,
        metrics_file: str | pathlib.Path | None,
        *,
        clear_metrics: bool,
    ) -> None:
        if metrics_file is not None:
            self.metrics_file = pathlib.Path(metrics_file)
            self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
            if clear_metrics:
                self.metrics_file.write_text("", encoding="utf-8")
        if logfile is not None:
            path = pathlib.Path(logfile)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log = path.open("a", encoding="utf-8")

    def open_run(self, *, resume: bool) -> None:
        """Open managed files after resume validation, leaving caller-owned streams alone."""
        if self.artifacts is None or self._log is not None:
            return
        self.artifacts.prepare(resume=resume)
        self._open_files(
            self.artifacts.text_log,
            self.artifacts.metrics_jsonl,
            clear_metrics=not resume,
        )
        self.write(
            f"=== Run started at {datetime.datetime.now(datetime.timezone.utc).isoformat()} ===\n"
        )
        self.write(f"Run directory: {self.artifacts.root}\n")
        self.flush()

    def log_metrics(self, metrics: dict[str, typing.Any]) -> None:
        """Append a timestamped JSON record, rejecting nonfinite values."""
        if self.metrics_file is None:
            return
        # Encode before appending so a rejected value cannot leave a partial line.
        record = {
            **metrics,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self.metrics_file.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def flush(self) -> None:
        """Flush enabled text-file and console streams."""

        if self._log is not None:
            self._log.flush()
        self._console.flush()

    def write(self, message: str) -> int:
        """Write to both streams without taking ownership of the console."""
        if self.closed:
            return 0
        if self._log is not None:
            self._log.write(message)
        return self._console.write(message)

    def __enter__(self) -> "Logger":
        """Return this logger for use in a context manager."""

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        """Close the text stream on exit, leaving any active exception to propagate."""

        self.close()

    def close(self) -> None:
        """Idempotently close the run's text log without closing stdout."""

        if self._log is not None:
            self._log.close()
            self._log = None
        self.closed = True


def write_config(config: dict[str, typing.Any], file_path: str | pathlib.Path) -> None:
    """
    Write the materialized run configuration as atomic, human-readable YAML.

    Args:
        config (dict[str, typing.Any]): Serialized dataclass values. Paths become strings and tuples become lists.
        file_path (str | pathlib.Path): Destination YAML file.
    """
    destination = pathlib.Path(file_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{uuid4().hex}")
    values = json.loads(json.dumps(config, default=str))
    try:
        temporary.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
