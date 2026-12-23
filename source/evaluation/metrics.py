from __future__ import annotations

import torch

from source.data import schema


def compute_dice(
    prediction_mask: torch.Tensor,
    target_mask: torch.Tensor,
    dims: tuple[int, ...] = (1, 2, 3),
    eps: float = 1e-8,
) -> torch.Tensor:
    """Preserve the reference FP32 reduction and epsilon arithmetic for same-shaped boolean masks."""
    prediction = prediction_mask.to(torch.float32)
    target = target_mask.to(torch.float32)
    intersection = 2.0 * torch.sum(prediction * target, dim=dims) + eps
    denominator = torch.sum(prediction, dim=dims) + torch.sum(target, dim=dims) + eps
    return intersection / denominator


def evaluate_regions(
    prediction: torch.Tensor, target: torch.Tensor, spec: schema.DatasetSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 foreground and region Dice in dataset order for [B, X, Y, Z] label maps."""
    labels = range(1, spec.num_classes)
    predicted = [prediction == label for label in labels]
    targets = [target == label for label in labels]
    class_scores = [
        compute_dice(pred, truth)
        for pred, truth in zip(predicted, targets, strict=True)
    ]
    pred_core, pred_edema, pred_et = predicted[:3]
    target_core, target_edema, target_et = targets[:3]
    dice_wt = compute_dice(
        pred_core | pred_edema | pred_et, target_core | target_edema | target_et
    )
    dice_tc = compute_dice(pred_core | pred_et, target_core | target_et)
    # All regions after WT and TC are individual foreground labels.
    region_scores = [dice_wt, dice_tc]
    region_scores.extend(
        class_scores[spec.regions[name][0] - 1] for name in spec.metric_names[2:]
    )
    return torch.stack(class_scores, dim=1), torch.stack(region_scores, dim=1)
