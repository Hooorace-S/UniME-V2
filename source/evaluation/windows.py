from __future__ import annotations

import functools
import itertools
from collections import abc

import torch

from models.segmentation import apply_classification_gate

FLIP_AXES = tuple(
    axes for count in range(4) for axes in itertools.combinations((2, 3, 4), count)
)


def spatial_tuple(value: int | abc.Sequence[int]) -> tuple[int, int, int]:
    """Normalize a crop width or three positive XYZ extents."""
    sizes = (value,) * 3 if isinstance(value, int) else tuple(value)
    if len(sizes) != 3 or any(
        isinstance(size, bool) or not isinstance(size, int) or size < 1
        for size in sizes
    ):
        raise ValueError("crop_size must contain three positive integers")
    return sizes


def window_positions(
    shape: abc.Sequence[int],
    crop_size: int | abc.Sequence[int] = 96,
    overlap: float = 0.5,
) -> tuple[tuple[int, int, int], ...]:
    """Cover XYZ dimensions in itertools.product order, anchoring the last window at each boundary."""
    return _window_positions(shape, spatial_tuple(crop_size), overlap)


def _window_positions(
    shape: abc.Sequence[int], crop: tuple[int, int, int], overlap: float
) -> tuple[tuple[int, int, int], ...]:
    if len(shape) != 3 or any(
        size < window for size, window in zip(shape, crop, strict=True)
    ):
        raise ValueError("Each spatial dimension must be at least its crop extent")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must lie in [0, 1)")
    strides = tuple(int(size * (1 - overlap)) for size in crop)
    if min(strides) < 1:
        raise ValueError("Window stride must be at least one voxel")
    starts = []
    for size, window, stride in zip(shape, crop, strides, strict=True):
        last = size - window
        starts.append([*range(0, last, stride), last])
    return tuple(itertools.product(*starts))


def _view_probabilities(
    forward: abc.Callable,
    image: torch.Tensor,
    positions: abc.Sequence[tuple[int, int, int]],
    mask: torch.Tensor,
    *,
    num_classes: int,
    crop: tuple[int, int, int],
    window_batch_size: int,
    pad_window_batch: bool = True,
    region_supervision: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate gated FP32 probabilities, discarding padded outputs before every reduction."""
    totals = torch.zeros(
        (1, num_classes, *image.shape[2:]), dtype=torch.float32, device=image.device
    )
    coverage = torch.zeros(
        (1, 1, *image.shape[2:]), dtype=torch.float32, device=image.device
    )
    valid = torch.ones((), dtype=torch.bool, device=image.device)
    for start in range(0, len(positions), window_batch_size):
        end = start + window_batch_size
        slices = [
            tuple(
                slice(origin, origin + extent)
                for origin, extent in zip(position, crop, strict=True)
            )
            for position in positions[start:end]
        ]
        crops = [image[(..., *region)] for region in slices]
        count = len(crops)
        if pad_window_batch:
            crops.extend([crops[-1]] * (window_batch_size - count))
        images = crops[0] if len(crops) == 1 else torch.cat(crops, dim=0)
        batch_size = len(images)
        logits, presence = forward(images, mask[:batch_size])
        if logits.shape != (batch_size, num_classes, *crop):
            raise ValueError(
                "Model logits do not match the executed window batch geometry"
            )
        if presence.shape != (batch_size, num_classes):
            raise ValueError(
                "Model class-presence probabilities must match the executed batch and class counts"
            )
        logits, presence = logits[:count].float(), presence[:count].float()
        valid &= torch.isfinite(logits).all()
        valid &= (presence >= 0).all() & (presence <= 1).all()
        if region_supervision:
            # Every region is gated, including the first channel (whole tumor).
            gates = (presence >= 0.5)[:, :, None, None, None]
            probabilities = logits.masked_fill(
                ~gates, torch.finfo(logits.dtype).min
            ).sigmoid()
        else:
            probabilities = apply_classification_gate(logits, presence).softmax(dim=1)
        for slot, region in enumerate(slices):
            totals[(..., *region)] += probabilities.narrow(0, slot, 1)
            coverage[(..., *region)] += 1.0
        # CUDA Graph outputs must be fully consumed before the next model forward.
        del images, logits, presence, probabilities
    valid &= (coverage > 0).all()
    return totals.div_(coverage), valid


def _decode_regions(probabilities: torch.Tensor) -> torch.Tensor:
    """Write WT, TC, ET and optional RC into one label map in increasing overwrite priority."""
    labels = torch.zeros_like(probabilities[:, 0], dtype=torch.int64)
    for channel, label in zip(
        probabilities.unbind(dim=1), (2, 1, 3, 4)[: probabilities.shape[1]], strict=True
    ):
        labels.masked_fill_(channel > 0.5, label)
    return labels


@torch.inference_mode()
def predict_case(
    forward: abc.Callable,
    image: torch.Tensor,
    mask: torch.Tensor,
    *,
    num_classes: int,
    crop_size: int | abc.Sequence[int] = 96,
    overlap: float = 0.5,
    window_batch_size: int = 4,
    tta: bool = False,
    pad_window_batch: bool = True,
    region_supervision: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Predict one case and modality mask from CLS-gated window probabilities.

    TTA flips the full volume before extracting windows, normalizes overlap within each view, inverse-aligns those
    probabilities, then averages eight views in FP32 before decoding.

    Args:
        forward (abc.Callable): Model taking fixed-size crops and an explicit boolean modality mask, returning logits/presence.
        image (torch.Tensor): Floating input shaped [1, 4, X, Y, Z] on the model device.
        mask (torch.Tensor): Boolean availability shaped [window_batch_size, 4]; every row describes the same case/mask.
        num_classes (int): Number of output channels. Class mode includes background.
        crop_size (int | abc.Sequence[int]): Positive scalar or three XYZ crop extents.
        overlap (float): Fractional overlap in [0, 1).
        window_batch_size (int): Fixed model batch size, default four for optimized execution.
        tta (bool): Average all eight combinations of the three spatial flips.
        pad_window_batch (bool): Repeat the final crop for fixed-batch kernels. Native inference uses real windows only.
        region_supervision (bool): Use independent sigmoid heads in WT, TC, ET and optional RC order.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A gated int64 label map [1, X, Y, Z]
            and a scalar boolean tensor on the image device indicating valid probabilities and full spatial
            coverage. Padded slots do not affect the predictions or validity.
    """
    crop = spatial_tuple(crop_size)
    if image.ndim != 5 or image.shape[:2] != (1, 4) or not image.is_floating_point():
        raise ValueError("image must be a floating tensor shaped [1, 4, X, Y, Z]")
    if (
        isinstance(window_batch_size, bool)
        or not isinstance(window_batch_size, int)
        or window_batch_size < 1
    ):
        raise ValueError("window_batch_size must be a positive integer")
    if region_supervision and num_classes not in (3, 4):
        raise ValueError("Region supervision requires three or four output channels")
    if not region_supervision and num_classes < 2:
        raise ValueError(
            "num_classes must include background and at least one foreground class"
        )
    if (
        mask.dtype != torch.bool
        or mask.shape != (window_batch_size, 4)
        or mask.device != image.device
    ):
        raise ValueError(
            "mask must be boolean [window_batch_size, 4] on the image device"
        )
    positions = _window_positions(image.shape[2:], crop, overlap)
    predict_view = functools.partial(
        _view_probabilities,
        forward,
        positions=positions,
        mask=mask,
        num_classes=num_classes,
        crop=crop,
        window_batch_size=window_batch_size,
        pad_window_batch=pad_window_batch,
        region_supervision=region_supervision,
    )
    totals, valid = predict_view(image)
    views = 8 if tta else 1
    for axes in FLIP_AXES[1:views]:
        probabilities, view_valid = predict_view(image.flip(axes))
        valid &= view_valid
        totals.add_(probabilities.flip(axes))
        del probabilities
    totals.div_(views)
    # A nonfinite probability in any view remains nonfinite in the aligned average.
    valid &= torch.isfinite(totals).all()
    prediction = _decode_regions(totals) if region_supervision else totals.argmax(dim=1)
    return prediction, valid
