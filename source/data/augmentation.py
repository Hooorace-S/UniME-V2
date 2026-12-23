from __future__ import annotations

import math
import random
import typing
import warnings
from collections import abc

import numpy as np
from scipy import ndimage


TransformInput = np.ndarray | list[np.ndarray]
CropMode = typing.Literal["rand", "rand-pos"]
PADDING_LABEL = 255


def sample_affine(
    crop_size: int, rng: np.random.RandomState | None = None
) -> tuple[np.ndarray | None, tuple[int, int, int]]:
    """Sample a 3D output-to-input transform and symmetric XYZ margins for a cubic crop."""
    draw = np.random if rng is None else rng
    rotate = draw.random() < 0.2
    scale = draw.random() < 0.2
    if not (rotate or scale):
        return None, (0, 0, 0)

    matrix = np.eye(3)
    if rotate:
        angles = draw.uniform(-math.pi / 6, math.pi / 6, 3)
        cx, cy, cz = np.cos(angles)
        sx, sy, sz = np.sin(angles)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        matrix = rz @ ry @ rx
    if scale:
        matrix *= draw.uniform(0.7, 1.4)

    # Bound the transformed corners without shifting the center chosen for the final crop.
    radius = np.full(3, (crop_size - 1) / 2)
    x, y, z = np.maximum(0, np.ceil(np.abs(matrix) @ radius - radius))
    return matrix, (int(x), int(y), int(z))


class Transform:
    """Sample one set of spatial parameters for an image or an aligned image/label pair."""

    def sample(self, *shape: int, rng: random.Random | None = None) -> list[int]:
        return list(shape)

    def tf(
        self,
        image: np.ndarray,
        k: int = 0,
        *,
        intensity_rng: np.random.RandomState | None = None,
    ) -> np.ndarray:
        return image

    def __call__(
        self,
        image: TransformInput,
        dim: int = 3,
        reuse: bool = False,
        *,
        rng: random.Random | None = None,
        intensity_rng: np.random.RandomState | None = None,
    ) -> TransformInput:
        """Transform XYZC images and aligned XYZ labels, optionally using local random generators."""

        single_image = isinstance(image, np.ndarray)
        if not reuse:
            reference = image if single_image else image[0]
            self.sample(*reference.shape[:dim], rng=rng)
        if single_image:
            return self.tf(image, intensity_rng=intensity_rng)
        return [
            self.tf(array, k, intensity_rng=intensity_rng)
            for k, array in enumerate(image)
        ]


class Compose:
    """Apply spatial and intensity transforms in their declared order."""

    def __init__(self, ops: Transform | abc.Sequence[Transform]) -> None:
        self.ops: tuple[Transform, ...] = (
            (ops,) if isinstance(ops, Transform) else tuple(ops)
        )

    @property
    def leading_crop(self) -> RandCrop3D | None:
        """Only an initial crop can be sampled before the volume is decoded."""
        if self.ops and isinstance(self.ops[0], RandCrop3D):
            return self.ops[0]
        return None

    def __call__(
        self,
        image: TransformInput,
        dim: int = 3,
        reuse: bool = False,
        *,
        rng: random.Random | None = None,
        intensity_rng: np.random.RandomState | None = None,
    ) -> TransformInput:
        for operation in self.ops:
            image = operation(
                image, dim=dim, reuse=reuse, rng=rng, intensity_rng=intensity_rng
            )
        return image


class RandCrop3D(Transform):
    """Uniformly crop a channel-last volume or aligned image/label pair."""

    def __init__(self, size: int | abc.Sequence[int]) -> None:
        """
        Args:
            size (int | abc.Sequence[int]): Cubic extent or three positive XYZ extents in voxels.
        """

        self.size = (
            [size] * 3 if isinstance(size, int) else [int(value) for value in size]
        )
        if len(self.size) != 3 or any(value <= 0 for value in self.size):
            raise ValueError(
                f"Crop size must contain three positive values, got {self.size}"
            )
        self.start: list[int] | None = None

    def _maximum_start(self, shape: tuple[int, ...]) -> list[int]:
        maximum = [actual - requested for actual, requested in zip(shape, self.size)]
        if len(shape) != 3 or any(extent < 0 for extent in maximum):
            raise ValueError(
                f"Crop size {tuple(self.size)} exceeds spatial shape {tuple(shape)}"
            )
        return maximum

    def sample(self, *shape: int, rng: random.Random | None = None) -> list[int]:
        draw = random if rng is None else rng
        self.start = [draw.randint(0, extent) for extent in self._maximum_start(shape)]
        return self.size.copy()

    @property
    def roi(self) -> tuple[slice, ...]:
        """The sampled XYZ region, shared by decoded arrays and storage slices."""

        assert self.start is not None
        return tuple(
            slice(start, start + size) for start, size in zip(self.start, self.size)
        )

    def tf(
        self,
        image: np.ndarray,
        k: int = 0,
        *,
        intensity_rng: np.random.RandomState | None = None,
    ) -> np.ndarray:
        return image[self.roi]


class CenterCrop3D(RandCrop3D):
    """Select the deterministic center crop used by held-out pretraining."""

    def sample(self, *shape: int, rng: random.Random | None = None) -> list[int]:
        self.start = [extent // 2 for extent in self._maximum_start(shape)]
        return self.size.copy()


class RandCrop3DByPosNegLabel(RandCrop3D):
    """Sample a whole-tumor or background center, retaining exact weighted and thresholded fallback sampling."""

    def __init__(
        self,
        size: int | abc.Sequence[int],
        pos: float = 1.0,
        neg: float = 1.0,
        image_threshold: float | None = None,
        allow_smaller: bool = False,
        bg_sample_attempts: int = 512,
        bg_fallback_chunk_voxels: int = 1_000_000,
    ) -> None:
        """
        Args:
            size (int | abc.Sequence[int]): Cubic extent or explicit XYZ crop extents.
            pos (float): Nonnegative foreground-center sampling weight.
            neg (float): Nonnegative background-center sampling weight.
            image_threshold (float | None): Minimum image intensity in any modality at a background center.
            allow_smaller (bool): Whether to shrink crop axes that exceed the case.
            bg_sample_attempts (int): Rejection attempts before exact background enumeration.
            bg_fallback_chunk_voxels (int): Flat voxel count per exact-search chunk.
        """

        super().__init__(size)
        if pos < 0 or neg < 0 or pos + neg == 0:
            raise ValueError(
                f"pos and neg must be nonnegative with positive total weight, got {pos}, {neg}"
            )
        self.requested_size = self.size.copy()
        self.pos_ratio = pos / (pos + neg)
        self.image_threshold = image_threshold
        self.allow_smaller = bool(allow_smaller)
        self.bg_sample_attempts = max(1, int(bg_sample_attempts))
        self.bg_fallback_chunk_voxels = max(1, int(bg_fallback_chunk_voxels))
        self._warned: set[str] = set()
        self.sampled_foreground_index: int | None = None

    def _resolve_crop_size(self, shape: abc.Sequence[int]) -> list[int]:
        size = self.requested_size.copy()
        for axis, (requested, actual) in enumerate(zip(size, shape)):
            size[axis] = min(requested, actual)
        if not self.allow_smaller and size != self.requested_size:
            raise ValueError(
                f"Crop size {tuple(self.requested_size)} exceeds spatial shape {tuple(shape)}"
            )
        return size

    def _sample_background_center(
        self,
        image: typing.Any,
        foreground: np.ndarray,
        shape: abc.Sequence[int],
        bounds: tuple[tuple[int, int], ...],
        randrange: abc.Callable[..., int],
    ) -> tuple[int, ...] | None:
        """Run the original rejection and chunked reservoir draws against exact foreground membership."""

        depth = int(shape[2])
        plane = int(shape[1]) * depth
        threshold = self.image_threshold
        for _ in range(self.bg_sample_attempts):
            center = tuple(randrange(start, stop) for start, stop in bounds)
            flat = center[0] * plane + center[1] * depth + center[2]
            position = int(np.searchsorted(foreground, flat))
            if position < foreground.size and int(foreground[position]) == flat:
                continue
            if threshold is not None and not np.any(image[center] > threshold):
                continue
            return center

        selected: int | None = None
        seen = 0
        count_voxels = int(np.prod(shape))
        if threshold is not None and image.ndim != 4:
            raise ValueError(
                f"image_threshold requires an XYZC image, got {image.shape}"
            )
        for start in range(0, count_voxels, self.bg_fallback_chunk_voxels):
            stop = min(start + self.bg_fallback_chunk_voxels, count_voxels)
            mask = np.ones(stop - start, dtype=np.bool_)
            left, right = np.searchsorted(foreground, (start, stop))
            mask[np.asarray(foreground[left:right], dtype=np.int64) - start] = False
            if threshold is not None:
                first, last = start // plane, (stop + plane - 1) // plane
                slab = np.asarray(image[first:last, :, :, :]).reshape(
                    -1, image.shape[-1]
                )
                block = slice(start - first * plane, stop - first * plane)
                mask &= np.any(slab[block] > threshold, axis=-1)
            count = int(mask.sum())
            if count == 0:
                continue
            if randrange(seen + count) < count:
                selected = start + int(np.flatnonzero(mask)[randrange(count)])
            seen += count
        if selected is None:
            return None
        return tuple(int(value) for value in np.unravel_index(selected, shape))

    def sample_start(
        self,
        shape: abc.Sequence[int],
        foreground: np.ndarray,
        image: typing.Any,
        *,
        verified_all_background: bool = False,
        rng: random.Random | None = None,
    ) -> None:
        """Choose one crop origin from an exact flat foreground index without decoding the complete volume."""

        self.size = self._resolve_crop_size(shape)
        self.sampled_foreground_index = None
        draw = random if rng is None else rng
        bounds = tuple(
            (size // 2, size // 2 + int(actual) - size + 1)
            for actual, size in zip(shape, self.size)
        )
        # Even a known negative consumes the original positive/background draw to preserve exact continuation.
        want_positive = draw.random() < self.pos_ratio
        center = None
        if not want_positive or foreground.size == 0:
            if (
                want_positive
                and not verified_all_background
                and "no_foreground" not in self._warned
            ):
                warnings.warn(
                    "No foreground voxels found; falling back to background sampling.",
                    stacklevel=3,
                )
                self._warned.add("no_foreground")
            center = self._sample_background_center(
                image, foreground, shape, bounds, draw.randrange
            )
            if (
                center is None
                and foreground.size
                and "no_background" not in self._warned
            ):
                warnings.warn(
                    "No valid background voxels found; falling back to foreground sampling.",
                    stacklevel=3,
                )
                self._warned.add("no_background")
        if center is None:
            if not foreground.size:
                raise ValueError("No sampling location available.")
            self.sampled_foreground_index = int(
                foreground[draw.randrange(foreground.size)]
            )
            center = tuple(
                int(value)
                for value in np.unravel_index(self.sampled_foreground_index, shape)
            )
        self.start = [
            min(max(coordinate, lower), upper - 1) - lower
            for coordinate, (lower, upper) in zip(center, bounds)
        ]

    def sample(self, *shape: int, rng: random.Random | None = None) -> list[int]:
        self.size = self._resolve_crop_size(shape)
        return super().sample(*shape, rng=rng)

    def __call__(
        self,
        image: TransformInput,
        dim: int = 3,
        reuse: bool = False,
        *,
        rng: random.Random | None = None,
        intensity_rng: np.random.RandomState | None = None,
    ) -> TransformInput:
        if reuse or isinstance(image, np.ndarray):
            return super().__call__(
                image, dim=dim, reuse=reuse, rng=rng, intensity_rng=intensity_rng
            )
        volume, label = image
        if label.ndim != 3 or volume.shape[:3] != label.shape:
            raise ValueError(
                f"Expected aligned XYZC image and XYZ label, got {volume.shape} and {label.shape}"
            )
        self.sample_start(label.shape, np.flatnonzero(label), volume, rng=rng)
        return [self.tf(array, k) for k, array in enumerate(image)]


class RandomRotation(Transform):
    """Rotate an aligned pair with linear image and nearest-neighbor label interpolation."""

    def __init__(self, angle_spectrum: int = 10) -> None:
        self.angle_spectrum = angle_spectrum
        self.axes = ((0, 1), (1, 2), (0, 2))
        self.axes_buffer: tuple[int, int] | None = None
        self.angle_buffer: int | None = None

    def sample(self, *shape: int, rng: random.Random | None = None) -> list[int]:
        draw = random if rng is None else rng
        self.axes_buffer = self.axes[draw.randint(0, len(self.axes) - 1)]
        self.angle_buffer = draw.randint(-self.angle_spectrum, self.angle_spectrum)
        return list(shape)

    def tf(
        self,
        image: np.ndarray,
        k: int = 0,
        *,
        intensity_rng: np.random.RandomState | None = None,
    ) -> np.ndarray:
        assert self.axes_buffer is not None and self.angle_buffer is not None
        if image.ndim == 4 and k == 0:
            result = np.empty_like(image)
            for channel in range(image.shape[-1]):
                result[..., channel] = ndimage.rotate(
                    image[..., channel],
                    self.angle_buffer,
                    axes=self.axes_buffer,
                    reshape=False,
                    order=1,
                    mode="constant",
                    cval=0,
                    prefilter=False,
                )
            return result
        return ndimage.rotate(
            image,
            self.angle_buffer,
            axes=self.axes_buffer,
            reshape=False,
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        )


class RandomFlip(Transform):
    """Apply any of the eight XYZ flip combinations."""

    def __init__(self) -> None:
        self.flip_state = 0

    def sample(self, *shape: int, rng: random.Random | None = None) -> list[int]:
        draw = random if rng is None else rng
        self.flip_state = draw.randint(0, 7)
        return list(shape)

    def tf(
        self,
        image: np.ndarray,
        k: int = 0,
        *,
        intensity_rng: np.random.RandomState | None = None,
    ) -> np.ndarray:
        axes = tuple(axis for axis in range(3) if self.flip_state & (1 << axis))
        return np.flip(image, axis=axes) if axes else image


class RandomIntensityChange(Transform):
    """Apply foreground-only affine intensities while retaining all four modalities' random draws."""

    def __init__(
        self, factor: tuple[float, float], *, shared_across_modalities: bool = False
    ) -> None:
        shift, scale = factor
        if shift <= 0 or scale <= 0:
            raise ValueError("Shift and scale must be positive")
        self.shift_range = (-shift, shift)
        self.scale_range = (1.0 - scale, 1.0 + scale)
        self.shared_across_modalities = bool(shared_across_modalities)

    def draw_factors(
        self, channels: int, intensity_rng: np.random.RandomState | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep all channel draws even when one intensity transform is shared."""
        draw = np.random if intensity_rng is None else intensity_rng
        shifts = draw.uniform(*self.shift_range, size=channels)
        scales = draw.uniform(*self.scale_range, size=channels)
        if self.shared_across_modalities:
            shifts, scales = shifts[:1], scales[:1]
        return shifts, scales

    def tf(
        self,
        image: np.ndarray,
        k: int = 0,
        *,
        intensity_rng: np.random.RandomState | None = None,
    ) -> np.ndarray:
        if k == 1:
            return image
        if image.ndim != 4:
            raise ValueError(f"Expected image in XYZC order, got shape {image.shape}")
        brain_mask = np.any(image != 0, axis=-1, keepdims=True)
        shifts, scales = self.draw_factors(image.shape[-1], intensity_rng)
        return np.where(brain_mask, image * scales + shifts, 0).astype(
            image.dtype, copy=False
        )


class NumpyType(Transform):
    """Convert each paired array to its configured dtype without copying matching buffers."""

    def __init__(self, types: tuple[np.dtype, ...], num: int = -1) -> None:
        self.types = tuple(np.dtype(dtype) for dtype in types)
        self.num = num

    def tf(
        self,
        image: np.ndarray,
        k: int = 0,
        *,
        intensity_rng: np.random.RandomState | None = None,
    ) -> np.ndarray:
        if self.num > 0 and k >= self.num:
            return image
        return image.astype(self.types[min(k, len(self.types) - 1)], copy=False)


def training_crop(size: int, mode: CropMode) -> RandCrop3D:
    """Select the center using the same rule for both fine-tuning recipes."""
    if mode == "rand":
        return RandCrop3D(size)
    if mode == "rand-pos":
        return RandCrop3DByPosNegLabel(size)
    raise ValueError(
        f"crop_mode must be one of {typing.get_args(CropMode)}, got {mode!r}"
    )


def get_train_transforms(
    crop_size: int = 80,
    *,
    shared_intensity_across_modalities: bool = False,
    crop_mode: CropMode = "rand-pos",
) -> Compose:
    """Build the original crop, rotation, flip, intensity, and dtype pipeline in that exact sampling order."""

    return Compose(
        [
            training_crop(crop_size, crop_mode),
            RandomRotation(10),
            RandomFlip(),
            RandomIntensityChange(
                (0.1, 0.1), shared_across_modalities=shared_intensity_across_modalities
            ),
            NumpyType((np.dtype(np.float32), np.dtype(np.int64))),
        ]
    )


def read_stored_crop(
    volume: typing.Any,
    label: typing.Any,
    foreground: np.ndarray | None,
    crop: RandCrop3D,
    *,
    verified_all_background: bool,
    rng: random.Random | None,
    margin: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Read the in-bounds XYZC/XYZ region and report padding to apply after checking the raw labels."""
    selected_index = None
    if isinstance(crop, RandCrop3DByPosNegLabel):
        if foreground is None:
            raise ValueError(
                "Positive/background B2ND cropping requires an exact foreground sidecar"
            )
        crop.sample_start(
            label.shape,
            foreground,
            volume,
            verified_all_background=verified_all_background,
            rng=rng,
        )
        selected_index = crop.sampled_foreground_index
    else:
        crop.sample(*volume.shape[:3], rng=rng)

    roi = crop.roi
    padding = []
    if any(margin):
        context = []
        for axis, size, extra in zip(roi, label.shape, margin):
            start, stop = axis.start - extra, axis.stop + extra
            context.append(slice(max(0, start), min(size, stop)))
            padding.append((max(0, -start), max(0, stop - size)))
        roi = tuple(context)

    image_crop = np.asarray(volume[(*roi, slice(None))])
    label_crop = np.asarray(label[roi])
    if selected_index is not None:
        selected = np.unravel_index(selected_index, label.shape)
        local = tuple(
            int(coordinate) - axis.start for coordinate, axis in zip(selected, roi)
        )
        if label_crop[local] == 0:
            raise ValueError("Foreground index points to a background voxel")
    return image_crop, label_crop, padding


def transform_stored_pair(
    volume: typing.Any,
    label: typing.Any,
    foreground: np.ndarray | None,
    transform: Compose,
    *,
    verified_all_background: bool = False,
    rng: random.Random | None = None,
    intensity_rng: np.random.RandomState | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the selected B2ND crop before applying the paired spatial and intensity transforms."""

    first = transform.leading_crop
    if first is not None:
        image_crop, label_crop, _ = read_stored_crop(
            volume,
            label,
            foreground,
            first,
            verified_all_background=verified_all_background,
            rng=rng,
        )
        transform = Compose(transform.ops[1:])
    else:
        image_crop, label_crop = np.asarray(volume[:]), np.asarray(label[:])
    result = transform([image_crop, label_crop], rng=rng, intensity_rng=intensity_rng)
    return typing.cast(tuple[np.ndarray, np.ndarray], tuple(result))
