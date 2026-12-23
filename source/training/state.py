from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from models import checkpoints
from source.training import runtime


def snapshot_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Capture independent CPU tensors before a validation weight swap restores live values."""
    return {
        name: value.detach().to(device="cpu", copy=True)
        for name, value in state.items()
    }


def _swap_tensor_values(live: torch.Tensor, shadow: torch.Tensor) -> None:
    backup = live.detach().clone()
    live.copy_(shadow)
    shadow.copy_(backup)


class StatefulEMA:
    """Average parameters after successful updates and copy buffers without averaging."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        decay = float(decay)
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.num_updates = 0
        model = checkpoints.unwrap_model(model)
        self.shadow_params = {
            name: value.detach().clone() for name, value in model.named_parameters()
        }
        self.shadow_buffers = {
            name: value.detach().clone() for name, value in model.named_buffers()
        }

    @staticmethod
    def _validate(
        kind: str,
        expected: Mapping[str, torch.Tensor],
        actual: Mapping[str, torch.Tensor],
    ) -> None:
        if expected.keys() != actual.keys():
            raise ValueError(
                f"EMA {kind} inventory changed; missing={sorted(expected.keys() - actual.keys())}, "
                f"extra={sorted(actual.keys() - expected.keys())}"
            )
        for name, value in actual.items():
            if value.shape != expected[name].shape:
                raise ValueError(f"EMA {kind} tensor shape differs for {name}")

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model = checkpoints.unwrap_model(model)
        parameters, buffers = (
            dict(model.named_parameters()),
            dict(model.named_buffers()),
        )
        self._validate("parameter", self.shadow_params, parameters)
        self._validate("buffer", self.shadow_buffers, buffers)
        for name, value in parameters.items():
            target = self.shadow_params[name]
            target.mul_(self.decay).add_(value.to(target), alpha=1.0 - self.decay)
        for name, value in buffers.items():
            self.shadow_buffers[name].copy_(value)
        self.num_updates += 1

    @contextmanager
    def use_ema_weights(self, model: nn.Module) -> Iterator[None]:
        """Swap values without replacing parameter storage and restore them after exceptions."""
        model = checkpoints.unwrap_model(model)
        inventories = (
            ("parameter", self.shadow_params, dict(model.named_parameters())),
            ("buffer", self.shadow_buffers, dict(model.named_buffers())),
        )
        for kind, shadow, current in inventories:
            self._validate(kind, shadow, current)

        applied = []
        try:
            with torch.no_grad():
                for _, shadow, current in inventories:
                    for name, value in current.items():
                        _swap_tensor_values(value, shadow[name])
                        applied.append((value, shadow[name]))
            yield
        finally:
            with torch.no_grad():
                for live, shadow in reversed(applied):
                    _swap_tensor_values(live, shadow)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow_params": snapshot_state(self.shadow_params),
            "shadow_buffers": snapshot_state(self.shadow_buffers),
        }

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Check the entire external EMA inventory before copying any tensors."""
        decay, updates = state["decay"], state["num_updates"]
        if not 0.0 < decay < 1.0 or type(updates) is not int or updates < 0:
            raise ValueError(
                "EMA state requires decay in (0, 1) and a nonnegative update count"
            )
        for name, destination in (
            ("shadow_params", self.shadow_params),
            ("shadow_buffers", self.shadow_buffers),
        ):
            source = state[name]
            if not isinstance(source, Mapping) or not all(
                isinstance(value, torch.Tensor) for value in source.values()
            ):
                raise ValueError(f"EMA {name} must map names to tensors")
            self._validate(name, destination, source)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.validate_state_dict(state)
        self._copy_averages(state)

    def _copy_averages(self, state: Mapping[str, Any]) -> None:
        """Commit the already checked tensors without replacing the shadow storage."""
        for name, destination in (
            ("shadow_params", self.shadow_params),
            ("shadow_buffers", self.shadow_buffers),
        ):
            for key, value in state[name].items():
                destination[key].copy_(value)
        self.decay, self.num_updates = float(state["decay"]), state["num_updates"]


@dataclass
class TrainingProgress:
    """Completed epochs, accepted/rejected update clocks and best metric selection."""

    completed_epochs: int = 0
    attempted_updates: int = 0
    successful_updates: int = 0
    nonfinite_skips: int = 0
    overflow_skips: int = 0
    best_metrics: dict[str, float] = field(default_factory=dict)
    best_epochs: dict[str, int] = field(default_factory=dict)

    def update_best(
        self, name: str, value: float, epoch: int, *, maximize: bool
    ) -> bool:
        if not math.isfinite(value):
            raise FloatingPointError(
                f"Nonfinite training or validation metric {name} at epoch {epoch}"
            )
        previous = self.best_metrics.get(name)
        improved = previous is None or (
            value > previous if maximize else value < previous
        )
        if improved:
            self.best_metrics[name] = float(value)
            self.best_epochs[name] = int(epoch)
        return improved

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> TrainingProgress:
        """Validate the saved clocks without changing progress in the live run."""
        counters = (
            "completed_epochs",
            "attempted_updates",
            "successful_updates",
            "nonfinite_skips",
            "overflow_skips",
        )
        values = {name: state[name] for name in counters}
        if any(type(value) is not int or value < 0 for value in values.values()):
            raise ValueError("Training progress counters must be nonnegative integers")
        outcomes = (
            values["successful_updates"]
            + values["nonfinite_skips"]
            + values["overflow_skips"]
        )
        if outcomes != values["attempted_updates"]:
            raise ValueError("Training progress skip/update counts are inconsistent")
        metrics, epochs = state["best_metrics"], state["best_epochs"]
        if metrics.keys() != epochs.keys():
            raise ValueError("Training progress best metric and epoch keys differ")
        if any(not math.isfinite(value) for value in metrics.values()):
            raise ValueError("Saved best metrics must be finite")
        if any(
            type(epoch) is not int or not 1 <= epoch <= values["completed_epochs"]
            for epoch in epochs.values()
        ):
            raise ValueError("Best metric epochs must refer to completed epochs")
        return cls(
            **values,
            best_metrics={str(name): float(value) for name, value in metrics.items()},
            best_epochs={str(name): value for name, value in epochs.items()},
        )


def _safe_metadata(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (torch.Tensor, np.ndarray, np.generic)):
        return _safe_metadata(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _safe_metadata(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe_metadata(item) for item in value]
    raise TypeError(
        f"Checkpoint metadata must contain primitive containers, got {type(value).__name__}"
    )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def atomic_file(destination: Path) -> Iterator[Path]:
    """Replace a file or symlink only after its writer has completed successfully."""
    temporary = destination.with_name(f".{destination.name}.tmp-{uuid4().hex}")
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_inference_weights_atomic(
    path: str | Path,
    state_dict: Mapping[str, torch.Tensor],
    *,
    metadata: Mapping[str, Any],
) -> None:
    """Publish a synchronous tensor export only after its complete file has been written."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    weights = {name: tensor.detach().cpu() for name, tensor in state_dict.items()}
    payload = {"model_state_dict": weights, "metadata": _safe_metadata(metadata)}
    with atomic_file(destination) as temporary, temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(destination.parent)


def _loader_randomness(
    loader: Any,
) -> tuple[dict[str, Any], dict[str, torch.Generator]]:
    """Track worker configuration and unique random streams, including independently seeded PyTorch samplers."""
    workers = {
        "num_workers": getattr(loader, "num_workers", 0),
        "persistent_workers": getattr(loader, "persistent_workers", False),
    }
    sampler = getattr(loader, "sampler", None)
    owners = {"loader": loader}
    # The project samplers serialize their own generators. Standard PyTorch samplers need explicit capture.
    if not callable(getattr(sampler, "state_dict", None)):
        owners["loader.sampler"] = sampler
        owners["loader.batch_sampler.sampler"] = getattr(
            getattr(loader, "batch_sampler", None), "sampler", None
        )
    generators: dict[str, torch.Generator] = {}
    for name, owner in owners.items():
        generator = getattr(owner, "generator", None)
        if isinstance(generator, torch.Generator) and all(
            generator is not other for other in generators.values()
        ):
            generators[f"{name}.generator"] = generator
    return workers, generators


def snapshot_path(state_root: Path, epoch: int) -> Path:
    """Leave a completed but unpublished snapshot intact when replaying an interrupted epoch."""
    directory = state_root / "snapshots"
    if directory.is_symlink():
        raise ValueError("The snapshot directory must belong to the run")
    path = directory / f"epoch_{epoch:04d}"
    if path.exists() or path.is_symlink():
        path = path.with_name(f"{path.name}-{uuid4().hex}")
    return path


def install_weight(source: Path, destination: Path, *, local: bool = False) -> None:
    """Publish a file independently of external runs, reusing storage only inside this run."""
    if not destination.is_symlink() and (
        source.resolve() == destination.resolve()
        or (local and destination.is_file() and source.samefile(destination))
    ):
        return
    with atomic_file(destination) as temporary:
        if local:
            try:
                os.link(source, temporary)
            except OSError:
                local = False
        if not local:
            shutil.copyfile(source, temporary)
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())


@contextmanager
def _snapshot_directory(target: Path, encoders: Mapping[str, Path]) -> Iterator[Path]:
    """Commit a new or relocated snapshot only when its state and encoder files are durable."""
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Training state destination exists: {target}")
    temporary = target.with_name(f".{target.name}.tmp-{uuid4().hex}")
    temporary.mkdir(parents=True)
    try:
        yield temporary
        for name, source in encoders.items():
            if name not in {"best.pth", "last.pth", "ema_best.pth", "ema_last.pth"}:
                raise ValueError(f"Unknown encoder export {name!r}")
            install_weight(source, temporary / name, local=True)
        _fsync_directory(temporary)
        temporary.replace(target)
        _fsync_directory(target.parent)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def save_training_state(
    destination: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    ema: StatefulEMA | None,
    progress: TrainingProgress,
    loader: Any,
    metadata: Mapping[str, Any],
    encoder_exports: Mapping[str, Path] | None = None,
) -> Path:
    """Atomically publish complete epoch-boundary model, optimizer, RNG and sampling state."""
    target = Path(destination)
    with _snapshot_directory(target, encoder_exports or {}) as temporary:
        sampler_state = getattr(getattr(loader, "sampler", None), "state_dict", None)
        workers, generators = _loader_randomness(loader)
        marker = _safe_metadata(metadata)
        marker.update(
            epoch=progress.completed_epochs,
            attempted_updates=progress.attempted_updates,
            successful_updates=progress.successful_updates,
        )
        payload = {
            "model": checkpoints.unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "progress": asdict(progress),
            "rng": runtime.rng_state(),
            "sampler": sampler_state() if callable(sampler_state) else None,
            "workers": workers,
            "marker": marker,
            "generators": {
                name: generator.get_state() for name, generator in generators.items()
            },
        }
        with (temporary / "state.pt").open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        with (temporary / "training_state.json").open("w", encoding="utf-8") as stream:
            json.dump(marker, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    return target


def load_training_state(
    directory: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    ema: StatefulEMA | None,
    progress: TrainingProgress,
    loader: Any,
    current_config: Mapping[str, Any],
    expected_metadata: Mapping[str, Any] | None = None,
    validate_exports: Callable[[Path, dict[str, Any], TrainingProgress], None]
    | None = None,
) -> dict[str, Any]:
    """Validate computational settings before restoring strict tensors and all continuation clocks."""
    # Resolve the movable "last" link once so both files always come from the same epoch.
    path = Path(directory).expanduser().resolve(strict=True)
    marker = json.loads((path / "training_state.json").read_text(encoding="utf-8"))
    if not isinstance(marker, dict) or not isinstance(
        marker.get("training_config"), dict
    ):
        raise ValueError("training_state.json must include training_config")
    saved_config = marker["training_config"]
    if saved_config.get("region_supervision") != current_config.get(
        "region_supervision"
    ):
        raise ValueError("Resume must use the saved region_supervision setting")
    mismatched = {}
    for key, value in (expected_metadata or {}).items():
        expected, saved = _safe_metadata(value), marker.get(key)
        if key not in marker or saved != expected:
            mismatched[key] = (expected, saved)
    if mismatched:
        raise ValueError(
            f"Training-state metadata does not match this run: {mismatched}"
        )
    checkpoints.validate_resume_config(saved_config, current_config)
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    required = {
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "ema",
        "progress",
        "rng",
        "sampler",
        "workers",
        "marker",
        "generators",
    }
    if missing := required.difference(state):
        raise ValueError(f"Missing state.pt fields: {sorted(missing)}")
    if state["marker"] != marker:
        raise ValueError("training_state.json does not match state.pt")
    workers, generators = _loader_randomness(loader)
    saved_workers = state["workers"]
    if (
        not isinstance(saved_workers, dict)
        or type(saved_workers.get("num_workers")) is not int
        or type(saved_workers.get("persistent_workers")) is not bool
    ):
        raise ValueError("Saved workers require num_workers and persistent_workers")
    if workers["persistent_workers"] or saved_workers["persistent_workers"]:
        raise ValueError(
            "Exact resume requires persistent_workers=False from the beginning of training"
        )
    if saved_workers["num_workers"] != workers["num_workers"]:
        raise ValueError(
            "Cannot restore augmentation RNG after changing the training worker count"
        )
    saved_progress = TrainingProgress.from_state_dict(state["progress"])
    for name, value in (
        ("epoch", saved_progress.completed_epochs),
        ("attempted_updates", saved_progress.attempted_updates),
        ("successful_updates", saved_progress.successful_updates),
    ):
        if type(marker.get(name)) is not int or marker[name] != value:
            raise ValueError(
                f"Saved training progress disagrees with {name} in the resume marker"
            )
    if (
        "num_epochs" in saved_config
        and saved_progress.completed_epochs > saved_config["num_epochs"]
    ):
        raise ValueError(
            "Saved training progress exceeds the requested training budget"
        )
    if (
        "iter_per_epoch" in saved_config
        and saved_progress.attempted_updates
        != saved_progress.completed_epochs * saved_config["iter_per_epoch"]
    ):
        raise ValueError(
            "Saved training progress differs from the configured epoch length"
        )
    saved_ema = state["ema"]
    if (ema is None) != (saved_ema is None):
        raise ValueError("Resume must use the saved EMA setting")
    if ema is not None:
        ema.validate_state_dict(saved_ema)
        if (
            saved_ema["num_updates"] != saved_progress.successful_updates
            or saved_ema["decay"] != ema.decay
        ):
            raise ValueError(
                "Saved EMA update count or decay differs from the requested training state"
            )
    saved_groups = state["optimizer"]["param_groups"]
    if len(saved_groups) != len(optimizer.param_groups) or any(
        len(saved["params"]) != len(current["params"])
        for saved, current in zip(saved_groups, optimizer.param_groups)
    ):
        raise ValueError(
            "Saved optimizer parameter groups do not match this run's uniform AdamW parameters"
        )
    if generators.keys() != state["generators"].keys():
        raise ValueError("Saved loader generators do not match this run")
    if missing := {"python", "numpy", "torch", "cuda"}.difference(state["rng"]):
        raise ValueError(f"Missing random streams in state.pt: {sorted(missing)}")
    if len(state["rng"]["cuda"]) != torch.cuda.device_count():
        raise ValueError(
            "The number of visible CUDA random streams changed since the snapshot"
        )
    if validate_exports is not None:
        validate_exports(path, marker, saved_progress)
    if state["sampler"] is not None:
        loader.sampler.load_state_dict(state["sampler"])
    checkpoints.unwrap_model(model).load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    # Install the counters and metric dictionaries that passed the checks above.
    for name, value in vars(saved_progress).items():
        setattr(progress, name, value)
    if ema is not None:
        ema._copy_averages(saved_ema)
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])
    runtime.restore_rng_state(state["rng"])
    return marker


def recover_snapshot(
    state_root: Path,
    source: Path,
    progress: TrainingProgress,
    *,
    encoder_exports: tuple[str, ...] = (),
) -> None:
    """Repair interrupted pointer publication or materialize a self-contained snapshot for a relocated run."""
    root = state_root.resolve()
    if source.parent == root / "snapshots":
        snapshot = source
    else:
        snapshot = snapshot_path(root, progress.completed_epochs)
        encoders = {name: root.parent / "weights" / name for name in encoder_exports}
        with _snapshot_directory(snapshot, encoders) as temporary:
            for name in ("state.pt", "training_state.json"):
                install_weight(source / name, temporary / name)
    publish_latest_state(root, snapshot, progress)


def publish_latest_state(
    state_root: str | Path, snapshot: str | Path, progress: TrainingProgress
) -> list[str]:
    """Publish the latest snapshot and remove older snapshots after both pointers are durable."""
    root, snapshot = Path(state_root), Path(snapshot)
    relative = snapshot.relative_to(root)
    link = root / "last"
    previous = link.readlink() if link.is_symlink() else None
    if previous is None and link.exists():
        raise FileExistsError(
            f"Cannot replace a non-symlink training-state path: {link}"
        )
    with atomic_file(link) as temporary:
        temporary.symlink_to(relative, target_is_directory=True)
    latest = {
        "state_directory": str(relative),
        "epoch": progress.completed_epochs,
        "successful_updates": progress.successful_updates,
    }
    with (
        atomic_file(root / "latest.json") as temporary,
        temporary.open("w", encoding="utf-8") as stream,
    ):
        json.dump(latest, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(root)
    failures = []
    # Only the former committed target is ours to prune. Leave untracked files and interrupted runs alone.
    if (
        previous is None
        or previous == relative
        or not re.fullmatch(
            r"snapshots/epoch_[0-9]{4,}(?:-[0-9a-f]{32})?", previous.as_posix()
        )
    ):
        return failures
    candidate = root / previous
    owned = {
        "state.pt",
        "training_state.json",
        "best.pth",
        "last.pth",
        "ema_best.pth",
        "ema_last.pth",
    }
    try:
        if (
            candidate.is_dir()
            and not candidate.is_symlink()
            and not candidate.parent.is_symlink()
        ):
            entries = tuple(candidate.iterdir())
            names = {entry.name for entry in entries}
            if {"state.pt", "training_state.json"} <= names <= owned and all(
                entry.is_file() and not entry.is_symlink() for entry in entries
            ):
                shutil.rmtree(candidate)
    except OSError as exc:
        failures.append(f"{candidate}: {exc}")
    return failures
