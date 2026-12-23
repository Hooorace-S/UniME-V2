"""CUDA transforms for UniME-V2 reconstruction and segmentation.

Derived from nnU-Net and batchgeneratorsv2, with CUDA execution informed by nnunet-gpu-aug.
See the README acknowledgements for upstream revisions and the Apache-2.0 license.
Copyright [2019] [Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany]
"""

import random
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from source.data.augmentation import PADDING_LABEL
from source.data.datasets import ExtensiveCrop


if TYPE_CHECKING:
    from builtins import range as static_range

    constexpr = int
else:
    from triton.language import constexpr, static_range


@triton.jit
def _label_vote(
    seg,
    grid,
    out,
    low_ptr,
    high_ptr,
    binary_ptr,
    padding_ptr,
    n,
    X,
    Y,
    Z,
    K: constexpr,
    B: constexpr,
):
    """Combine eight trilinear votes per output voxel without materializing one volume per class."""
    sample = tl.program_id(1)
    low = tl.load(low_ptr + sample).to(tl.int32)
    high = tl.load(high_ptr + sample).to(tl.int32)
    binary = tl.load(binary_ptr + sample)
    reaches_padding = tl.load(padding_ptr + sample)
    pos = tl.program_id(0) * B + tl.arange(0, B)
    valid = pos < n
    idx = sample * n + pos
    seg = seg + sample * X * Y * Z
    # Undo grid_sample normalization. The grid is ZYX and the volume is XYZ.
    x = ((tl.load(grid + idx * 3 + 2, valid, 0.0) + 1.0) * X - 1.0) * 0.5
    y = ((tl.load(grid + idx * 3 + 1, valid, 0.0) + 1.0) * Y - 1.0) * 0.5
    z = ((tl.load(grid + idx * 3, valid, 0.0) + 1.0) * Z - 1.0) * 0.5
    i, j, k = (
        tl.floor(x).to(tl.int32),
        tl.floor(y).to(tl.int32),
        tl.floor(z).to(tl.int32),
    )
    nx, ny, nz = libdevice.rint(x), libdevice.rint(y), libdevice.rint(z)
    labels, weights = (), ()
    nearest = tl.full((B,), -1, tl.int32)
    for c in static_range(8):
        a, b, d = i + c // 4, j + c // 2 % 2, k + c % 2
        inside = (a >= 0) & (a < X) & (b >= 0) & (b < Y) & (d >= 0) & (d < Z)
        value = tl.load(seg + (a * Y + b) * Z + d, valid & inside, -1.0).to(tl.int32)
        nearest = tl.where((a == nx) & (b == ny) & (d == nz), value, nearest)
        wz = (z - k) if c % 2 else (k + 1 - z)
        wy = (y - j) if c // 2 % 2 else (j + 1 - y)
        wx = (x - i) if c // 4 else (i + 1 - x)
        labels = labels + (value,)
        weights = weights + (wz * wy * wx * 1000.0,)
    # When interpolation reaches outside the crop, the padding score is the complement
    # of the valid-label score. Inside, sum explicit -1 votes directly to match FP16 rounding.
    total = tl.full((B,), 0.0, tl.float32)
    for c in static_range(8):
        include = tl.where(reaches_padding, labels[c] >= 0, labels[c] < 0)
        total += tl.where(include, weights[c], 0.0)
    best = tl.where(reaches_padding, 1000.0 - total, total).to(tl.float16)
    winner = tl.full((B,), -1, tl.int32)
    high_score = best
    for cls in static_range(K):
        score = tl.full((B,), 0.0, tl.float32)
        for c in static_range(8):
            score += tl.where(labels[c] == cls, weights[c], 0.0)
        half = score.to(tl.float16)
        high_score = tl.where(high == cls, half, high_score)
        better = (half > best) | ((half == best) & (nearest == cls))
        winner = tl.where(better, cls, winner)
        best = tl.maximum(best, half)
    # Binary decisions depend only on the rounded high-label score.
    higher = (high_score > 500.0) | ((high_score == 500.0) & (nearest == high))
    winner = tl.where(binary, tl.where(higher, high, low), winner)
    tl.store(out + idx, tl.maximum(winner, 0), valid)


def _resample_labels(
    label: torch.Tensor, grid: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Vote on the MRI grid, including padding, with batchgeneratorsv2's FP16 tie rules."""
    # A patch with only two distinct labels uses the higher label's score alone.
    # Include the padding class when interpolation can reach beyond the source.
    values = label.flatten(1)
    low, high = torch.aminmax(values, dim=1, keepdim=True)
    bound = 1 - 1 / min(label.shape[-3:])
    # Compare in double precision as in the reference, without reading a CUDA scalar on the host.
    reaches_padding = grid.flatten(1).abs().amax(dim=1, keepdim=True).double() > bound
    low = low.masked_fill(reaches_padding, -1)
    binary = ((values == low) | (values == high)).all(dim=1)

    batch = label.shape[0]
    output = torch.empty(
        (batch, 1, *grid.shape[1:-1]), device=grid.device, dtype=torch.long
    )
    count = output.numel() // batch
    block = 256
    _label_vote.run(
        label.contiguous(),
        grid.contiguous(),
        output,
        low,
        high,
        binary,
        reaches_padding,
        count,
        *label.shape[-3:],
        num_classes,
        block,
        grid=(triton.cdiv(count, block), batch),
        warmup=False,
        # Fusing products with additions can flip a near-tie when scores round to FP16.
        enable_fp_fusion=False,
    )
    return output


def _spatial(
    image: torch.Tensor,
    label: torch.Tensor,
    affine: np.ndarray,
    crop: tuple[int, int, int],
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample a CXYZ image and aligned XYZ map about the common center of the padded context."""
    # Elementwise FP32 operations prevent TF32 matmul rounding from moving label boundaries.
    axes = [
        torch.arange(n, device=image.device, dtype=torch.float32) - (n - 1) / 2
        for n in crop
    ]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    transformed = []
    for row in affine:
        # Round the first two products separately before accumulating the final axis.
        position = x * float(row[0]) + y * float(row[1])
        position.add_(z, alpha=float(row[2]))
        transformed.append(position)

    # grid_sample takes ZYX coordinates. Tensor division avoids rounding a scalar reciprocal.
    grid = torch.stack(transformed[::-1], dim=-1).unsqueeze(0)
    half_size = torch.from_numpy(np.array(label.shape[::-1], dtype=np.float32) / 2)
    grid.div_(half_size.to(image.device, non_blocking=True))
    image = F.grid_sample(image[None], grid, align_corners=False)
    classes = _resample_labels(label[None, None], grid, num_classes)
    return image[0], classes[0, 0]


def _blur(channel: torch.Tensor, rng: random.Random) -> None:
    """Apply separable FP32 Gaussian filters with one sigma per spatial axis."""
    for axis, length in enumerate(channel.shape):
        sigma = rng.uniform(0.5, 1.0)
        # The kernel length is the nearest odd integer to 6 * sigma + 0.5.
        radius = int((6 * sigma + 0.5) / 2)
        coords = torch.arange(
            -radius, radius + 1, device=channel.device, dtype=torch.float32
        )
        kernel = torch.exp(-0.5 * (coords / sigma).square())
        kernel.div_(kernel.sum())
        padding = [0] * 6
        offset = 2 * (2 - axis)
        padding[offset] = padding[offset + 1] = radius
        padded = F.pad(channel[None], padding, mode="reflect")[0]
        # Use the direct filter in kernel order, independent of the model's TF32 settings.
        channel.copy_(padded.narrow(axis, 0, length) * kernel[0])
        for i in range(1, len(kernel)):
            channel.add_(padded.narrow(axis, i, length) * kernel[i])


def _factor(rng: random.Random, low: float, high: float) -> float:
    """Give each side of one equal probability, including for the asymmetric gamma range."""
    return rng.uniform(low, 1.0) if rng.random() < 0.5 else rng.uniform(1.0, high)


def _gamma(image: torch.Tensor, rng: random.Random, *, invert: bool) -> None:
    """Apply independent exponents while retaining each channel's mean and sample standard deviation."""
    if invert:
        image.neg_()
    for channel in image:
        gamma = _factor(rng, 0.7, 1.5)
        mean, std = channel.mean(), channel.std()
        low, high = torch.aminmax(channel)
        span = high - low
        channel.sub_(low).div_(span.clamp_min(1e-7)).pow_(gamma).mul_(span).add_(low)
        new_mean, new_std = channel.mean(), channel.std()
        channel.sub_(new_mean).mul_(std / new_std.clamp_min(1e-7)).add_(mean)
    if invert:
        image.neg_()


def _intensity(image: torch.Tensor, rng: random.Random) -> None:
    """Apply nnU-Net v2.8.1 intensity transforms to a complete CXYZ crop before modality masking."""
    background = (image == 0).all(dim=0)
    if rng.random() < 0.1:
        # Share only the noise scale and leave the model's CUDA generator untouched.
        generator = torch.Generator(device=image.device).manual_seed(
            rng.getrandbits(63)
        )
        noise = torch.empty(image.shape, device=image.device, dtype=image.dtype)
        image.add_(noise.normal_(std=rng.uniform(0, 0.1), generator=generator))
    if rng.random() < 0.2:
        for channel in image:
            if rng.random() < 0.5:
                _blur(channel, rng)
    if rng.random() < 0.15:
        for channel in image:
            channel.mul_(_factor(rng, 0.75, 1.25))
    if rng.random() < 0.15:
        for channel in image:
            low, high = torch.aminmax(channel)
            mean = channel.mean()
            channel.sub_(mean).mul_(_factor(rng, 0.75, 1.25)).add_(mean).clamp_(
                low, high
            )
    if rng.random() < 0.25:
        for channel in image:
            if rng.random() < 0.5:
                # batchgeneratorsv2 rounds the spatial lengths after casting the scale to FP32.
                scale = float(np.float32(rng.uniform(0.5, 1.0)))
                size = [round(n * scale) for n in channel.shape]
                small = F.interpolate(channel[None, None], size, mode="nearest-exact")
                restored = F.interpolate(
                    small, channel.shape, mode="trilinear", align_corners=False
                )
                channel.copy_(restored[0, 0])
    if rng.random() < 0.1:
        _gamma(image, rng, invert=True)
    if rng.random() < 0.3:
        _gamma(image, rng, invert=False)
    # Keep interpolated MRI edges and restore only voxels empty in all four modalities.
    image.masked_fill_(background, 0)


def augment_extensive(
    batch: list[ExtensiveCrop],
    device: torch.device,
    crop: tuple[int, int, int],
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[str, ...]]:
    """Prepare complete FP32 BCXYZ images, raw one-hot targets, visibility masks and ordered names on CUDA."""
    if device.type != "cuda":
        raise ValueError("Extensive augmentation requires CUDA")
    images = torch.empty((len(batch), 4, *crop), device=device, dtype=torch.float32)
    labels = torch.empty((len(batch), *crop), device=device, dtype=torch.long)
    for index, sample in enumerate(batch):
        image = sample.image.to(device, non_blocking=True).movedim(-1, 0)
        label = sample.label.to(device, non_blocking=True)
        if sample.affine is not None:
            label = label.float().masked_fill_(label == PADDING_LABEL, -1)
            image, label = _spatial(image, label, sample.affine, crop, num_classes)

        rng = random.Random(sample.seed)
        _intensity(image, rng)
        axes = [axis for axis in range(3) if rng.random() < 0.5]
        if axes:
            image = image.flip([axis + 1 for axis in axes])
            label = label.flip(axes)
        images[index] = image
        labels[index] = label

    targets = images.new_zeros((len(batch), num_classes, *crop))
    targets.scatter_(1, labels.unsqueeze(1), 1.0)
    masks = torch.stack([sample.mask for sample in batch]).to(device, non_blocking=True)
    return images, targets, masks, tuple(sample.name for sample in batch)
