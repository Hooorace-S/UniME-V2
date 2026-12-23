from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from models import checkpoints
from source.training import state


def stage_encoder(
    directory: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, Any],
    progress: state.TrainingProgress,
    epoch: int,
    loss: float,
    *,
    ema: bool,
) -> dict[str, Path]:
    """Stage current encoder tensors and retain the best file until a newer snapshot commits."""
    if ema:
        metric, variant = "ema_reconstruction_loss", "ema"
        last_name, best_name = "ema_last.pth", "ema_best.pth"
    else:
        metric, variant = "train_reconstruction_loss", "live"
        last_name, best_name = "last.pth", "best.pth"
    improved = progress.update_best(metric, loss, epoch, maximize=False)
    last = directory / last_name
    state.save_inference_weights_atomic(
        last,
        tensors,
        metadata={
            **metadata,
            "epoch": epoch,
            "successful_updates": progress.successful_updates,
            "weights_variant": variant,
            "artifact_kind": "dense_encoder_transfer",
            metric: loss,
        },
    )
    return {
        last_name: last,
        best_name: last if improved else directory.parent / best_name,
    }


def retained_encoders(
    snapshot: Path,
    marker: dict[str, Any],
    progress: state.TrainingProgress,
    *,
    files: dict[str, Path],
) -> None:
    """Validate the live and EMA encoder files committed with this snapshot."""
    train_metric = "train_reconstruction_loss"
    ema_metric = "ema_reconstruction_loss"
    # Only the selected files must equal the best score. Last snapshots may be worse.
    expected = {
        "last.pth": (progress.completed_epochs, "live", None),
        "best.pth": (progress.best_epochs[train_metric], "live", train_metric),
    }
    if ema_metric in progress.best_epochs:
        settings = marker["training_config"]
        elapsed = progress.completed_epochs - settings["ema_validate_start_epoch"]
        last_validation = (
            progress.completed_epochs - elapsed % settings["ema_validate_interval"]
        )
        expected["ema_last.pth"] = (last_validation, "ema", None)
        expected["ema_best.pth"] = (progress.best_epochs[ema_metric], "ema", ema_metric)
    inventory = marker.get("encoder_exports")
    if not isinstance(inventory, list) or set(inventory) != expected.keys():
        raise ValueError(
            "Snapshot encoder_exports must match the selected validation history"
        )
    for name, (epoch, variant, metric) in expected.items():
        source = snapshot / name
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError(
                f"Restore the selected encoder {source} before resuming"
            )
        checkpoint = torch.load(source, map_location="meta", weights_only=True)
        metadata = checkpoints.checkpoint_metadata(checkpoint, stage="pretrain")
        if (
            metadata["epoch"] != epoch
            or metadata["weights_variant"] != variant
            or metadata["model_name"] != marker["model_name"]
            or metadata["model_config"] != marker["model_config"]
            or metadata["dataset_name"] != marker["dataset_name"]
            or (
                metric is not None and metadata[metric] != progress.best_metrics[metric]
            )
        ):
            raise ValueError(f"Encoder {source} differs from the selected resume state")
        files[name] = source


def publish_encoders(output: Path, encoders: dict[str, Path]) -> None:
    """Expose only committed encoder files. A failed alias update can be replayed from the snapshot."""
    weights = output / "weights"
    for name, source in encoders.items():
        local = source.parent.parent.resolve() == (output / "state/snapshots").resolve()
        state.install_weight(source, weights / name, local=local)
    best = "ema_best.pth" if "ema_best.pth" in encoders else "best.pth"
    for alias, name in (("encoder_best.pt", best), ("encoder_final.pt", "last.pth")):
        with state.atomic_file(output / alias) as temporary:
            temporary.symlink_to(Path("weights") / name)
