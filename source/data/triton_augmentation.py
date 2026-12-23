from collections.abc import Generator, Iterator
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage, special
import torch
from torch.utils import data as torch_data
import triton
import triton.language as tl

from source.data import datasets, extensive_augmentation, loaders

if TYPE_CHECKING:
    # These are compile-time integers and unrolled Python loops in the Triton DSL.
    from builtins import range as static_range

    constexpr = int
else:
    from triton.language import constexpr, static_range


def _rotation_table(size: int, degrees: int) -> np.ndarray:
    """Share a 2D inverse map across all slices, channels and rotation planes of a cubic crop."""
    if size < 2:
        raise ValueError("Bilinear interpolation requires at least two voxels per axis")
    rows, cols = np.indices((size, size), dtype=np.float64)
    center = np.full(2, (size - 1) / 2)
    indices = np.arange(size * size, dtype=np.int32).reshape(size, size)
    # SciPy interpolates in double precision, then rounds to the image dtype before the intensity transform.
    table = np.empty((2 * degrees + 1, 6, size, size), dtype=np.float64)
    for index, angle in enumerate(range(-degrees, degrees + 1)):
        cosine, sine = special.cosdg(angle), special.sindg(angle)
        offset = center - np.array([[cosine, sine], [-sine, cosine]]) @ center
        row = cosine * rows + sine * cols + offset[0]
        col = -sine * rows + cosine * cols + offset[1]
        # At the last pixel, use the previous cell with interpolation weight one.
        top = np.clip(np.floor(row), 0, size - 2)
        left = np.clip(np.floor(col), 0, size - 2)
        dy, dx = row - top, col - left
        table[index, 0] = top * size + left
        # SciPy defines both the nearest-label tie break and the exact constant-padding boundary.
        table[index, 1] = ndimage.rotate(
            indices, angle, reshape=False, order=0, cval=-1, prefilter=False
        )
        table[index, 2] = (1 - dy) * (1 - dx)
        table[index, 3] = (1 - dy) * dx
        table[index, 4] = dy * (1 - dx)
        table[index, 5] = dy * dx
    return table


@triton.jit
def _augment(
    images,
    labels,
    spatial,
    intensity,
    table,
    output,
    targets,
    SIZE: constexpr,
    CLASSES: constexpr,
    FACTORS: constexpr,
    BLOCK: constexpr,
):
    """Rotate and flip XYZC crops, apply foreground intensities, and write BCXYZ images and one-hot targets."""
    plane_size: constexpr = SIZE * SIZE
    voxels: constexpr = SIZE * SIZE * SIZE
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    sample = tl.program_id(1)
    valid = position < voxels
    fixed = tl.load(spatial + sample * 3)
    angle_index = tl.load(spatial + sample * 3 + 1)
    flips = tl.load(spatial + sample * 3 + 2)

    # Undo the flip before looking up the rotation. The fixed axis indexes a slice.
    x = position // plane_size
    y = position // SIZE % SIZE
    z = position % SIZE
    x = tl.where((flips & 1) != 0, SIZE - 1 - x, x)
    y = tl.where((flips & 2) != 0, SIZE - 1 - y, y)
    z = tl.where((flips & 4) != 0, SIZE - 1 - z, z)
    row = tl.where(fixed == 0, y, x)
    col = tl.where(fixed == 2, y, z)
    row_stride = tl.where(fixed == 0, SIZE, plane_size)
    col_stride = tl.where(fixed == 2, SIZE, 1)
    offset = tl.where(fixed == 0, x * plane_size, tl.where(fixed == 1, y * SIZE, z))

    entry = table + angle_index * 6 * plane_size + row * SIZE + col
    cell = tl.load(entry, valid, 0.0).to(tl.int32)
    nearest = tl.load(entry + plane_size, valid, -1.0).to(tl.int32)
    inside = valid & (nearest >= 0)
    label_index = (
        offset + (nearest // SIZE) * row_stride + (nearest % SIZE) * col_stride
    )
    label = tl.load(labels + sample * voxels + label_index, inside, 0)
    for cls in static_range(CLASSES):
        tl.store(
            targets + (sample * CLASSES + cls) * voxels + position,
            (label == cls).to(tl.float32),
            valid,
        )

    base = offset + (cell // SIZE) * row_stride + (cell % SIZE) * col_stride
    w00 = tl.load(entry + 2 * plane_size, valid, 0.0)
    w01 = tl.load(entry + 3 * plane_size, valid, 0.0)
    w10 = tl.load(entry + 4 * plane_size, valid, 0.0)
    w11 = tl.load(entry + 5 * plane_size, valid, 0.0)
    values = ()
    foreground = tl.full((BLOCK,), False, tl.int1)
    for channel in static_range(4):
        src = images + (sample * voxels + base) * 4 + channel
        value = (
            tl.load(src, inside, 0.0) * w00
            + tl.load(src + col_stride * 4, inside, 0.0) * w01
            + tl.load(src + row_stride * 4, inside, 0.0) * w10
            + tl.load(src + (row_stride + col_stride) * 4, inside, 0.0) * w11
        )
        value = value.to(tl.float32)
        values = values + (value,)
        foreground = foreground | (value != 0.0)

    # Intensity shifts apply to the union of the four rotated foregrounds.
    for channel in static_range(4):
        factor = intensity + sample * 2 * FACTORS + channel % FACTORS
        shift = tl.load(factor)
        scale = tl.load(factor + FACTORS)
        result = tl.where(
            foreground, values[channel].to(tl.float64) * scale + shift, 0.0
        )
        tl.store(output + (sample * 4 + channel) * voxels + position, result, valid)


@triton.jit
def _pack_channels(crops, images, VOXELS: constexpr, BLOCK: constexpr):
    """Transpose pretraining crops from BXYZC to BCXYZ without changing the reconstruction targets."""
    sample = tl.program_id(1)
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < VOXELS
    for channel in static_range(4):
        value = tl.load(crops + (sample * VOXELS + position) * 4 + channel, valid, 0.0)
        tl.store(images + (sample * 4 + channel) * VOXELS + position, value, valid)


Batch = torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[str, ...]]


class Prefetcher:
    """Transfer and prepare one training batch ahead on a dedicated CUDA stream."""

    def __init__(self, loader: torch_data.DataLoader, device: torch.device) -> None:
        self.loader = loader
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        dataset = loader.dataset
        if isinstance(dataset, datasets.FinetuneCrops):
            self.num_classes = dataset.num_classes
            self.crop_size = dataset.crop_size
            if dataset.extensive:
                return
            with torch.cuda.stream(self.stream):
                table = _rotation_table(
                    dataset.crop_size, dataset.rotation.angle_spectrum
                )
                self.table = torch.as_tensor(table, device=device)

    def _enqueue(
        self,
        iterator: Iterator[
            torch.Tensor | datasets.TrainingCrop | list[datasets.ExtensiveCrop]
        ],
    ) -> Batch | None:
        batch = next(iterator, None)
        if batch is None:
            return None
        with torch.cuda.stream(self.stream):
            if isinstance(batch, list):
                size = self.crop_size
                return extensive_augmentation.augment_extensive(
                    batch, self.device, (size, size, size), self.num_classes
                )
            pretraining = isinstance(batch, torch.Tensor)
            crops = (batch if pretraining else batch.image).to(
                self.device, non_blocking=True
            )
            count, x, y, z, channels = crops.shape
            if channels != 4:
                raise ValueError("CUDA data preparation requires four MRI modalities")
            if not pretraining and (
                (x, y, z) != (self.crop_size,) * 3
                or batch.label.shape != (count, x, y, z)
            ):
                raise ValueError(
                    "Training crops and labels must match the cubic rotation table"
                )
            images = crops.new_empty((count, channels, x, y, z))
            block = 256
            grid = (triton.cdiv(x * y * z, block), count)
            if pretraining:
                _pack_channels.run(
                    crops,
                    images,
                    x * y * z,
                    block,
                    grid=grid,
                    warmup=False,
                    enable_fp_fusion=True,
                )
                return images

            labels, masks, spatial, intensity = (
                tensor.to(self.device, non_blocking=True)
                for tensor in (batch.label, batch.mask, batch.spatial, batch.intensity)
            )
            targets = images.new_empty((count, self.num_classes, x, y, z))
            _augment.run(
                crops,
                labels,
                spatial,
                intensity,
                self.table,
                images,
                targets,
                SIZE=x,
                CLASSES=self.num_classes,
                FACTORS=intensity.shape[-1],
                BLOCK=block,
                grid=grid,
                warmup=False,
                enable_fp_fusion=True,
            )
            return images, targets, masks, tuple(batch.name)

    def batches(self) -> Generator[Batch, None, None]:
        """Preserve one-batch lookahead, including the worker RNG order when num_workers is zero."""
        iterator = iter(self.loader)
        consumer = torch.cuda.current_stream(self.device)
        try:
            pending = self._enqueue(iterator)
            while pending is not None:
                # Wait for the current batch only. The next transfer can overlap the model.
                consumer.wait_stream(self.stream)
                current = pending
                tensors = (
                    (current,) if isinstance(current, torch.Tensor) else current[:3]
                )
                for tensor in tensors:
                    tensor.record_stream(consumer)
                pending = self._enqueue(iterator)
                yield current
        finally:
            loaders.close_dataloader_iterator(
                self.loader, iterator, release_workers=False
            )
