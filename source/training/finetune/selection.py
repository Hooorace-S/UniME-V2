from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn

from models import checkpoints
from source.config import finetune as config
from source.data import schema
from source.training import state


class CheckpointRecord(NamedTuple):
    epoch: int
    filename: str
    score: float


def checkpoint_filename(epoch: int, score: float) -> str:
    """The filename is rounded for display. Only the saved full score participates in ranking."""
    return f"epoch_{epoch:04d}_composite_{score:.6f}.pth"


def validation_due(args: config.TrainingConfig, epoch: int) -> bool:
    return epoch >= args.num_epochs - 3 or (
        epoch >= args.val_start and (epoch - args.val_start) % args.val_every == 0
    )


def stage_candidate(
    selected: list[CheckpointRecord],
    weights_dir: Path,
    model: nn.Module,
    *,
    epoch: int,
    score: float,
    class_dice: np.ndarray,
    region_dice: np.ndarray,
    args: config.TrainingConfig,
    spec: schema.DatasetSpec,
    progress: state.TrainingProgress,
    metadata: dict[str, Any],
) -> Path | None:
    """Save eligible inference weights and return a file to evict only after the full state commits."""
    improved = len(selected) < args.top_k or score > selected[-1].score
    if not improved and epoch != args.num_epochs:
        return None
    checkpoint_path = weights_dir / checkpoint_filename(epoch, score)
    # Serialization completes while validation weights are installed. The EMA swap can then safely restore live tensors.
    state.save_inference_weights_atomic(
        checkpoint_path,
        model.state_dict(),
        metadata={
            **metadata,
            "epoch": epoch,
            "successful_updates": progress.successful_updates,
            "attempted_updates": progress.attempted_updates,
            "composite_score": score,
            "dice_evaluation": region_dice,
            "dice_separate": class_dice,
            "evaluation_dice_names": spec.metric_names,
            "class_dice_names": spec.class_names,
            "validation_masks": schema.MASKS,
            "validation_mask_names": schema.MASK_NAMES,
            "weights_variant": "ema" if args.use_ema else "live",
        },
    )
    selected.append(CheckpointRecord(epoch, str(checkpoint_path), score))
    if improved:
        selected.sort(key=lambda item: (-item.score, item.epoch))
        if len(selected) > args.top_k:
            return Path(selected.pop().filename)
    return None


def retained_weights(
    snapshot: Path,
    marker: dict[str, Any],
    progress: state.TrainingProgress,
    *,
    args: config.TrainingConfig,
    weights_dir: Path,
    sources: list[CheckpointRecord],
) -> None:
    """Collect the committed ranking and final checkpoint after the state loader verifies the epoch and budget."""
    directory = (
        snapshot.parents[2] / "weights"
        if snapshot.match("state/snapshots/*")
        else weights_dir
    )
    completed = marker["epoch"]
    if completed == 0:
        raise ValueError("Resume epoch is outside the training schedule")
    eligible = {
        epoch for epoch in range(1, completed + 1) if validation_due(args, epoch)
    }
    scores = marker.get("top_checkpoint_scores")
    if not isinstance(scores, list) or len(scores) != min(args.top_k, len(eligible)):
        raise ValueError("Saved checkpoint count differs from the validation schedule")

    # JSON preserves the full scores and the original tie order. A filename never supplies a score.
    ranked: dict[int, float] = {}
    for epoch, score in scores:
        if type(epoch) is not int or epoch not in eligible or epoch in ranked:
            raise ValueError(
                f"Invalid or duplicate retained validation epoch {epoch!r}"
            )
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("Retained validation scores must be finite")
        ranked[epoch] = score
    if list(ranked) != sorted(ranked, key=lambda epoch: (-ranked[epoch], epoch)):
        raise ValueError(
            "Retained checkpoints must be ordered by descending score and ascending epoch"
        )

    if "final_checkpoint_score" not in marker:
        raise ValueError("Snapshot is missing final_checkpoint_score")
    final_score = marker["final_checkpoint_score"]
    if completed == args.num_epochs:
        if type(final_score) not in (float, int) or not math.isfinite(final_score):
            raise ValueError(
                "Completed training requires a finite final_checkpoint_score"
            )
        if completed in ranked:
            if final_score != ranked[completed]:
                raise ValueError(
                    "The final validation score differs from the ranked score"
                )
        elif final_score > min(ranked.values()):
            raise ValueError("The final validation score conflicts with the ranking")
        ranked[completed] = final_score
    elif final_score is not None:
        raise ValueError("A partial run cannot have a final checkpoint")

    variant = "ema" if args.use_ema else "live"
    for epoch, score in ranked.items():
        path = directory / checkpoint_filename(epoch, score)
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(
                f"Restore the retained validation weight {path} before resuming"
            )
        checkpoint = torch.load(path, map_location="meta", weights_only=True)
        metadata = checkpoints.checkpoint_metadata(checkpoint)
        training_config = metadata.get("training_config")
        if (
            metadata["epoch"] != epoch
            or metadata["composite_score"] != score
            or metadata["dataset_name"] != marker["dataset_name"]
            or metadata["model_name"] != marker["model_name"]
            or metadata["model_config"] != marker["model_config"]
            or metadata["weights_variant"] != variant
            or metadata["region_supervision"] != args.region_supervision
            or not isinstance(training_config, dict)
            or training_config.get("augmentation") != args.augmentation
        ):
            raise ValueError(
                f"Retained checkpoint metadata does not match the resume state: {path}"
            )
        sources.append(CheckpointRecord(epoch, str(path), score))
    if sources and (
        sources[0].score != progress.best_metrics.get("validation_composite")
        or sources[0].epoch != progress.best_epochs.get("validation_composite")
    ):
        raise ValueError("Retained checkpoints disagree with the best validation score")


def install_weights(
    records: list[CheckpointRecord], weights_dir: Path
) -> list[CheckpointRecord]:
    """Carry all selected checkpoints into a relocated run after the full state passes validation."""
    selected = []
    for record in records:
        source = Path(record.filename)
        target = weights_dir / source.name
        state.install_weight(source, target)
        selected.append(CheckpointRecord(record.epoch, str(target), record.score))
    return selected


def publish_selection(
    output: Path, selected: list[CheckpointRecord], top_k: int
) -> None:
    """Recreate the pipeline index from the committed final epoch without repeating an optimizer step."""
    records = [
        {
            "epoch": epoch,
            "path": str(Path(filename).relative_to(output)),
            "score": score,
        }
        for epoch, filename, score in selected
    ]
    selection = {
        "final": max(records, key=lambda item: item["epoch"]),
        "top": records[:top_k],
    }
    with (
        state.atomic_file(output / "checkpoint_selection.json") as temporary,
        temporary.open("w", encoding="utf-8") as stream,
    ):
        json.dump(selection, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
