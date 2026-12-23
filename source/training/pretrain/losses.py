from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from source.config import common


class ReconstructionLoss(nn.Module):
    """Weighted MSE/L1 reconstruction loss for zero-masked pretraining.

    Args:
        mse_weight (float): Nonnegative multiplier for mean-squared error.
        l1_weight (float): Nonnegative multiplier for absolute error.
        reduction (str): PyTorch loss reduction passed to both component losses.
    """

    def __init__(
        self,
        mse_weight: float = 1.0,
        l1_weight: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        common.validate_loss_weights(mse_weight=mse_weight, l1_weight=l1_weight)
        self.mse_weight = float(mse_weight)
        self.l1_weight = float(l1_weight)
        self.reduction = reduction

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute weighted full-volume reconstruction loss.

        Args:
            recon (torch.Tensor): Floating reconstruction with shape
                ``[B, 4, X, Y, Z]`` on any device.
            target (torch.Tensor): Floating target of the same shape and device. Both inputs are promoted to FP32.

        Returns:
            torch.Tensor: FP32 scalar for mean or sum reduction, or an elementwise loss for reduction="none".
        """
        recon, target = recon.float(), target.float()
        loss = recon.new_zeros(())
        if self.mse_weight > 0:
            loss = loss + self.mse_weight * F.mse_loss(
                recon, target, reduction=self.reduction
            )
        if self.l1_weight > 0:
            loss = loss + self.l1_weight * F.l1_loss(
                recon, target, reduction=self.reduction
            )
        return loss
