from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from source.config import common


class MaskedModalityReconstructionLoss(nn.Module):
    """Reconstruct only modalities hidden by a sample visibility mask.

    The visibility mask follows the segmentation-model contract: ``True`` means
    that an input modality was visible and therefore contributes no
    reconstruction loss. Missing modality rows are selected before target
    subtraction so nonfinite values in visible rows cannot contaminate the
    objective. Arithmetic and reduction are always performed in FP32.

    Args:
        mse_weight (float): Nonnegative coefficient for mean-squared error.
        l1_weight (float): Nonnegative coefficient for mean absolute error.
    """

    def __init__(
        self,
        mse_weight: float = 1.0,
        l1_weight: float = 0.0,
    ) -> None:
        super().__init__()
        common.validate_loss_weights(mse_weight=mse_weight, l1_weight=l1_weight)
        self.mse_weight = float(mse_weight)
        self.l1_weight = float(l1_weight)

    def forward(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        visibility_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return weighted FP32 error over all missing-modality elements.

        Args:
            reconstruction (torch.Tensor): Floating reconstruction shaped
                ``[B, 4, X, Y, Z]``.
            target (torch.Tensor): Complete floating MRI input immediately
                before model masking, with exactly the same shape as
                ``reconstruction``.
            visibility_mask (torch.Tensor): Boolean or numeric-binary modality
                visibility shaped ``[B, 4]``. ``True``/``1`` rows are excluded
                and ``False``/``0`` rows are reconstructed.

        Returns:
            loss (torch.Tensor): Scalar FP32 weighted mean shaped ``[]`` over
                every selected element.
                When every modality is visible, summing the empty selected FP32
                reconstruction slice returns a finite differentiable zero.

        Raises:
            TypeError: If reconstruction or target is not floating point.
            ValueError: If tensor shapes or visibility values violate the
                four-modality contract.
        """

        for name, tensor in (("reconstruction", reconstruction), ("target", target)):
            if not tensor.is_floating_point():
                raise TypeError(f"{name} must be floating point, got {tensor.dtype}")
        if reconstruction.ndim != 5 or reconstruction.shape[1] != 4:
            raise ValueError(
                f"reconstruction must have shape [B, 4, X, Y, Z], got {tuple(reconstruction.shape)}"
            )
        if target.shape != reconstruction.shape:
            raise ValueError(
                "reconstruction and target shapes must match exactly; "
                f"got {tuple(reconstruction.shape)} and {tuple(target.shape)}"
            )

        visibility = torch.as_tensor(visibility_mask, device=reconstruction.device)
        mask_shape = reconstruction.shape[:2]
        if visibility.shape != mask_shape:
            raise ValueError(
                "visibility_mask must match reconstruction batch and modality "
                f"dimensions {tuple(mask_shape)}, got {tuple(visibility.shape)}"
            )
        if visibility.dtype != torch.bool and not torch.all(
            (visibility == 0) | (visibility == 1)
        ):
            raise ValueError("visibility_mask may contain only boolean/0/1 values")

        missing = ~visibility.bool()
        prediction = reconstruction[missing].float()
        difference = prediction - target.to(reconstruction.device)[missing].float()
        loss_sum = difference.new_zeros(())
        if self.mse_weight > 0:
            loss_sum = loss_sum + self.mse_weight * difference.square().sum()
        if self.l1_weight > 0:
            loss_sum = loss_sum + self.l1_weight * difference.abs().sum()
        # The sum over zero missing rows is differentiable. Avoid a zero denominator.
        selected_count = torch.tensor(
            max(difference.numel(), 1), device=difference.device, dtype=torch.int64
        )
        return loss_sum / selected_count


def _validate_unit_interval_tensor(tensor: torch.Tensor, *, name: str) -> None:
    """Check the bounds of a nonempty floating tensor in one reduction."""

    minimum, maximum = torch.aminmax(tensor.detach())
    if not bool((minimum >= 0.0) & (maximum <= 1.0)):
        finite = bool(torch.isfinite(minimum) & torch.isfinite(maximum))
        reason = (
            "values must lie in [0, 1]" if finite else "must contain only finite values"
        )
        raise ValueError(f"{name} {reason}")


@dataclass(frozen=True)
class LossWeights:
    """Coefficients for main, deep, auxiliary, MRI and class-presence supervision."""

    fusion: float = 1.0
    deep: float = 1.0
    auxiliary: float = 1.0
    reconstruction: float = 1.0
    classification: float = 1.0
    mse: float = 1.0
    l1: float = 0.0


class SegmentationLoss(nn.Module):
    """Compute the weighted objectives for a UniME-V2 model's training outputs."""

    def __init__(
        self,
        weights: LossWeights = LossWeights(),
        *,
        regions: tuple[tuple[int, ...], ...] = (),
    ) -> None:
        """
        Args:
            weights (LossWeights): Coefficients for the training objectives.
            regions (tuple[tuple[int, ...], ...]): Original class IDs belonging to each overlapping output region,
                in output channel order. The empty tuple selects categorical segmentation.
        """
        super().__init__()
        common.validate_loss_weights(
            fusion=weights.fusion,
            deep=weights.deep,
            auxiliary=weights.auxiliary,
            reconstruction=weights.reconstruction,
            classification=weights.classification,
        )
        self.weights = weights
        self.regions = regions
        self.region_label_count = 1 + max(
            (label for region in regions for label in region), default=-1
        )
        self.reconstruction = MaskedModalityReconstructionLoss(weights.mse, weights.l1)

    def _segmentation(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        target_sum: torch.Tensor,
        entropy_factor: torch.Tensor,
    ) -> torch.Tensor:
        """Combine Dice and frequency-weighted cross entropy for one prediction head."""
        # Share the FP32 cast across both terms so their gradients add before conversion.
        logits = logits.float()
        if self.regions:
            probabilities = logits.sigmoid()
            entropy = F.binary_cross_entropy_with_logits(
                logits, target, weight=entropy_factor, reduction="none"
            )
        else:
            probabilities = logits.softmax(dim=1)
            entropy = entropy_factor * logits.log_softmax(dim=1)
        entropy = entropy.sum(dim=1).mean()

        dims = (0, 2, 3, 4)
        intersection = (probabilities * target).sum(dim=dims)
        dice = (2.0 * intersection + 1e-4) / (
            probabilities.sum(dim=dims) + target_sum + 1e-4
        )
        if not self.regions and logits.shape[1] > 1:
            dice = dice[1:]  # Only categorical outputs have a background channel.
        return (1.0 - dice).mean() + entropy

    def forward(
        self,
        outputs: tuple[
            torch.Tensor,
            tuple[torch.Tensor, ...],
            tuple[torch.Tensor, ...],
            torch.Tensor,
            torch.Tensor,
        ],
        labels: torch.Tensor,
        images: torch.Tensor,
        visible: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute the training loss components, skipping zero-weight objectives.

        Args:
            outputs (tuple): Main logits, auxiliary segmentation logits, decoder supervision logits, MRI reconstruction,
                and class-presence probabilities.
            labels (torch.Tensor): Original class IDs [B, X, Y, Z] or one-hot class targets [B, K, X, Y, Z].
            images (torch.Tensor): Unmasked MRI images [B, 4, X, Y, Z].
            visible (torch.Tensor): Modality visibility [B, 4], with True for visible modalities.

        Returns:
            dict[str, torch.Tensor]: Weighted scalar losses and their sum. Decoder and auxiliary losses sum all branches.
        """
        main, auxiliary, deep, reconstruction, probabilities = outputs

        label_count = self.region_label_count if self.regions else main.shape[1]
        target = (
            F.one_hot(labels.long(), label_count).movedim(-1, 1).float()
            if labels.ndim == 4
            else labels
        )
        if self.regions:
            if target.ndim != 5 or target.shape[1] != label_count:
                raise ValueError(
                    "Region supervision requires targets in the original class space"
                )
            target = target.float()
            target = torch.stack(
                [target[:, region].sum(dim=1) for region in self.regions], dim=1
            )
        if target.shape != main.shape:
            raise ValueError("Segmentation targets must match the main logits shape")
        zero = main.new_zeros((), dtype=torch.float32)

        # Every segmentation head uses the same class frequencies and Dice denominator contribution.
        target_sum = target.sum(dim=(0, 2, 3, 4))
        spatial = (2, 3, 4)
        if self.regions:
            # Overlapping regions have independent positive fractions.
            entropy_factor = 1.0 - target.mean(dim=spatial, keepdim=True)
        else:
            counts = target.sum(dim=spatial, keepdim=True)
            weights = 1.0 - counts / counts.sum(dim=1, keepdim=True).clamp_min(1e-4)
            # Share the signed target multiplying each head's log probabilities.
            entropy_factor = -weights * target

        branch_losses = []
        for weight, branches in (
            (self.weights.fusion, (main,)),
            (self.weights.deep, deep),
            (self.weights.auxiliary, auxiliary),
        ):
            loss = zero
            if weight > 0:
                loss = weight * sum(
                    (
                        self._segmentation(output, target, target_sum, entropy_factor)
                        for output in branches
                    ),
                    start=zero,
                )
            branch_losses.append(loss)
        fusion, deep_loss, auxiliary_loss = branch_losses

        reconstruction_loss = zero
        if self.weights.reconstruction > 0:
            reconstruction_loss = self.weights.reconstruction * self.reconstruction(
                reconstruction, images, visible
            )
        classification_loss = zero
        total = fusion + deep_loss + auxiliary_loss + reconstruction_loss
        if self.weights.classification > 0:
            _validate_unit_interval_tensor(
                probabilities, name="classification_probabilities"
            )
            if not target.is_floating_point():
                raise TypeError("segmentation_labels must be a floating-point tensor")
            _validate_unit_interval_tensor(target, name="segmentation_labels")
            # BCE consumes presence probabilities in FP32 outside autocast.
            presence = target.amax(dim=(2, 3, 4))
            with torch.autocast(device_type=main.device.type, enabled=False):
                classification_loss = F.binary_cross_entropy(
                    probabilities.float(), presence.float()
                )
            classification_loss = self.weights.classification * classification_loss
        return {
            "fusion": fusion,
            "deep": deep_loss,
            "auxiliary": auxiliary_loss,
            "reconstruction": reconstruction_loss,
            "classification": classification_loss,
            "total": total + classification_loss,
        }
