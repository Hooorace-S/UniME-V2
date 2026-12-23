from __future__ import annotations

import itertools
import pathlib
import random
import typing
from collections import abc

import numpy as np
import torch
from torch.utils import data as torch_data

from source.data import augmentation, schema, splits, storage


SupervisedSample = tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]


class CaseSample(typing.TypedDict):
    """One owned CPU float32 CXYZ image and optional int64 XYZ target."""

    image: torch.Tensor
    name: str
    label: typing.NotRequired[torch.Tensor]


class _VolumeDataset[Sample](torch_data.Dataset[Sample]):
    """Own the volume mappings for an ordered collection of cases."""

    names: list[str]
    _cache: storage.CaseArrayCache

    def __len__(self) -> int:
        return len(self.names)

    def close(self) -> None:
        self._cache.close()


class _PairedDataset[Sample](_VolumeDataset[Sample]):
    """Load aligned MRI crops with common storage, sampling and label validation."""

    def __init__(
        self,
        root: str | pathlib.Path,
        names: abc.Sequence[str] | str | pathlib.Path,
        num_classes: int = 4,
        transform: augmentation.Compose | None = None,
        max_cached_handles: int = 32,
        minimum_spatial_size: int | tuple[int, int, int] | None = None,
        random_mask: bool = True,
    ) -> None:
        """
        Args:
            root (str | pathlib.Path): Processed dataset directory.
            names (abc.Sequence[str] | str | pathlib.Path): Explicit ordered membership, or a split file sorted on read.
            num_classes (int): Number of one-hot output classes, including background.
            transform (augmentation.Compose | None): Paired XYZC/XYZ transforms; None performs dtype conversion only.
            max_cached_handles (int): Maximum open mappings per array kind and process.
            minimum_spatial_size (int | tuple[int, int, int] | None): Optional required XYZ spatial extent.
            random_mask (bool): Draw a modality mask after all image transformations, or return all modalities.
        """

        if num_classes <= 1:
            raise ValueError(f"num_classes must be greater than one, got {num_classes}")
        self.num_classes = num_classes
        self.names = splits.dataset_names(root, names, sort_file=True)
        self.transform = augmentation.Compose(()) if transform is None else transform
        self.random_mask = bool(random_mask)
        self._cache = storage.CaseArrayCache(max_cached_handles)
        self._storage_specs = storage.validate_processed_cases(
            root,
            self.names,
            require_labels=True,
            minimum_spatial_size=minimum_spatial_size,
            require_foreground=isinstance(
                self.transform.leading_crop, augmentation.RandCrop3DByPosNegLabel
            ),
        )

    def _case(
        self, index: int | tuple[int, int]
    ) -> tuple[
        storage.CaseStorageSpec,
        storage.CaseArrays,
        random.Random | None,
        np.random.RandomState | None,
    ]:
        """Use the worker's random streams unless the caller supplies a per-draw seed."""
        rng = intensity_rng = None
        if isinstance(index, tuple):
            index, seed = index
            rng = random.Random(seed)
            intensity_rng = np.random.RandomState(seed % (2**32))
        spec = self._storage_specs[index]
        return spec, self._cache.get(spec), rng, intensity_rng

    def _validate_pair(self, volume: np.ndarray, label: np.ndarray) -> np.ndarray:
        """Check the aligned labels before narrowing or padding and return the FP32 image."""
        volume = storage.validate_xyzc(volume.astype(np.float32, copy=False))
        if label.shape != volume.shape[:3]:
            raise ValueError(
                f"Volume/label shape mismatch: {volume.shape} vs {label.shape}"
            )
        if not np.issubdtype(label.dtype, np.integer):
            raise ValueError("Transformed labels must have an integer dtype")
        invalid = (label < 0) | (label >= self.num_classes)
        if np.any(invalid):
            values = np.unique(label[invalid]).tolist()
            raise ValueError(
                f"Invalid label values {values}; expected [0, {self.num_classes - 1}]"
            )
        return volume

    def _sample_mask(self, intensity_rng: np.random.RandomState | None) -> torch.Tensor:
        if self.random_mask:
            draw = np.random if intensity_rng is None else intensity_rng
            index = draw.choice(len(schema.MASKS), 1).item()
            mask = np.array(schema.MASKS[index], dtype=np.bool_)
        else:
            mask = np.ones(schema.NUM_MODALITIES, dtype=np.bool_)
        return torch.from_numpy(mask)


class SupervisedDataset(_PairedDataset[SupervisedSample]):
    """Read paired BraTS arrays and return one-hot fine-tuning samples."""

    def __getitem__(self, index: int | tuple[int, int]) -> SupervisedSample:
        """
        Load one paired sample without exposing mapped input buffers.

        Args:
            index (int | tuple[int, int]): Case index, or an explicit (index, draw_seed) for deterministic standalone
                sampling. Ordinary integer indexing preserves the worker's Python and NumPy RNG streams.

        Returns:
            SupervisedSample: CPU float32 CXYZ image, float32 KXYZ one-hot target, bool modality mask [4], and case name.
        """

        spec, arrays, rng, intensity_rng = self._case(index)
        assert arrays.label is not None
        volume, label = augmentation.transform_stored_pair(
            arrays.volume,
            arrays.label,
            arrays.foreground,
            self.transform,
            verified_all_background=spec.verified_all_background,
            rng=rng,
            intensity_rng=intensity_rng,
        )
        volume = self._validate_pair(volume, label)
        volume = np.moveaxis(volume, -1, 0).copy(order="C")
        label = label.astype(np.int64, copy=False)
        target = np.zeros((self.num_classes,) + label.shape, dtype=np.float32)
        np.put_along_axis(target, label[None, ...], 1.0, axis=0)
        return (
            torch.from_numpy(volume),
            torch.from_numpy(target),
            self._sample_mask(intensity_rng),
            spec.name,
        )


class TrainingCrop(typing.NamedTuple):
    """Unaugmented XYZC crop, compact labels and the worker's random draws."""

    image: torch.Tensor
    label: torch.Tensor
    mask: torch.Tensor
    name: str
    spatial: torch.Tensor
    intensity: torch.Tensor


class ExtensiveCrop(typing.NamedTuple):
    """XYZC context, compact XYZ labels and per-case parameters for the CUDA stream."""

    image: torch.Tensor
    label: torch.Tensor
    mask: torch.Tensor
    name: str
    affine: np.ndarray | None
    seed: int


class FinetuneCrops(_PairedDataset[TrainingCrop | ExtensiveCrop]):
    """Read crops on CPU and send sampled transform parameters to the CUDA training process."""

    def __init__(
        self, *args, transform: augmentation.Compose, extensive: bool = False, **kwargs
    ) -> None:
        crop = transform.leading_crop
        if crop is None or len(set(crop.size)) != 1:
            raise ValueError("GPU augmentation requires a cubic training crop")
        super().__init__(*args, transform=augmentation.Compose(crop), **kwargs)
        self.crop = crop
        self.crop_size = crop.size[0]
        self.extensive = extensive
        if extensive:
            return
        _, rotation, flip, intensity, _ = transform.ops
        if not (
            isinstance(rotation, augmentation.RandomRotation)
            and isinstance(flip, augmentation.RandomFlip)
            and isinstance(intensity, augmentation.RandomIntensityChange)
        ):
            raise ValueError(
                "Expected rotation, flip and intensity augmentation after cropping"
            )
        self.rotation = rotation
        self.flip = flip
        self.intensity = intensity

    def __getitem__(self, index: int | tuple[int, int]) -> TrainingCrop | ExtensiveCrop:
        spec, arrays, rng, intensity_rng = self._case(index)
        assert arrays.label is not None
        affine, margin = (
            augmentation.sample_affine(self.crop_size, intensity_rng)
            if self.extensive
            else (None, (0, 0, 0))
        )
        volume, label, padding = augmentation.read_stored_crop(
            arrays.volume,
            arrays.label,
            arrays.foreground,
            self.crop,
            verified_all_background=spec.verified_all_background,
            rng=rng,
            margin=margin,
        )
        volume = self._validate_pair(volume, label)
        label = label.astype(np.uint8, copy=False)
        if self.extensive:
            if any(left or right for left, right in padding):
                volume = np.pad(volume, [*padding, (0, 0)])
                label = np.pad(
                    label, padding, constant_values=augmentation.PADDING_LABEL
                )
            draw = np.random if intensity_rng is None else intensity_rng
            seed = int(draw.randint(2**32))
            return ExtensiveCrop(
                torch.from_numpy(volume),
                torch.from_numpy(label),
                self._sample_mask(intensity_rng),
                spec.name,
                affine,
                seed,
            )

        if label.shape != (self.crop_size,) * 3:
            raise ValueError("Training crops must match the cubic rotation table")
        self.rotation.sample(*label.shape, rng=rng)
        self.flip.sample(*label.shape, rng=rng)
        axes, angle = self.rotation.axes_buffer, self.rotation.angle_buffer
        assert axes is not None and angle is not None
        # The three XYZ axis indices sum to three. The remaining axis selects the rotation slice.
        fixed_axis = 3 - sum(axes)
        spatial = torch.tensor(
            (fixed_axis, angle + self.rotation.angle_spectrum, self.flip.flip_state),
            dtype=torch.int32,
        )
        shifts, scales = self.intensity.draw_factors(volume.shape[-1], intensity_rng)
        factors = np.stack((shifts, scales))
        return TrainingCrop(
            torch.from_numpy(volume),
            torch.from_numpy(label),
            self._sample_mask(intensity_rng),
            spec.name,
            spatial,
            torch.from_numpy(factors),
        )


class PretrainDataset(_VolumeDataset[torch.Tensor]):
    """Read MRI crops into contiguous batches without requiring a segmentation."""

    def __init__(
        self,
        root: str | pathlib.Path,
        names: abc.Sequence[str] | str | pathlib.Path | None = None,
        crop_size: int = 128,
        transform: augmentation.Compose | None = None,
        max_cached_handles: int = 32,
        *,
        selection: splits.PretrainingSelection | None = None,
    ) -> None:
        """
        Args:
            root (str | pathlib.Path): Processed dataset directory.
            names (abc.Sequence[str] | str | pathlib.Path | None): Explicit ordered membership or a split file sorted
                on read. Supply either names or selection.
            crop_size (int): Cubic crop extent and minimum required spatial extent.
            transform (augmentation.Compose | None): Optional image crop/type pipeline.
            max_cached_handles (int): Maximum open volume mappings per process.
            selection (splits.PretrainingSelection | None): Checked training pool and validation membership.
        """

        if (names is None) == (selection is None):
            raise ValueError("Exactly one of names or selection is required")
        self.selection = selection
        if selection is not None:
            if not isinstance(selection, splits.PretrainingSelection):
                raise TypeError("selection must be a PretrainingSelection")
            self.names = list(selection.selected)
        else:
            assert names is not None
            self.names = splits.dataset_names(root, names, sort_file=True)
        self.transform = (
            transform
            if transform is not None
            else augmentation.Compose(
                [
                    augmentation.RandCrop3D(crop_size),
                    augmentation.NumpyType((np.dtype(np.float32), np.dtype(np.int64))),
                ]
            )
        )
        self._cache = storage.CaseArrayCache(max_cached_handles)
        self._storage_specs = storage.validate_processed_cases(
            root,
            self.names,
            require_labels=False,
            minimum_spatial_size=crop_size,
            require_foreground=False,
        )

    def _read_crop(self, index: int | tuple[int, int]) -> np.ndarray:
        rng = None
        if isinstance(index, tuple):
            index, seed = index
            rng = random.Random(seed)
        volume = self._cache.get(self._storage_specs[index]).volume
        transform = self.transform
        crop = transform.leading_crop
        if crop is None:
            decoded = np.asarray(volume[:])
        else:
            crop.sample(*volume.shape[:3], rng=rng)
            decoded = np.asarray(volume[(*crop.roi, slice(None))])
            transform = augmentation.Compose(transform.ops[1:])
        return typing.cast(np.ndarray, transform(decoded, rng=rng))

    def __getitem__(self, index: int | tuple[int, int]) -> torch.Tensor:
        return torch.from_numpy(storage.xyzc_to_cxyz(self._read_crop(index)))

    def __getitems__(self, indices: list[int]) -> torch.Tensor:
        """Preallocate one BCXYZ batch without sampling the first crop twice."""
        if not indices:
            raise ValueError("PretrainDataset cannot build an empty batch")
        samples = map(self.__getitem__, indices)
        first = next(samples)
        images = torch.empty((len(indices), *first.shape), dtype=first.dtype)
        for position, sample in enumerate(itertools.chain((first,), samples)):
            images[position].copy_(sample)
        return images


class PretrainCrops(PretrainDataset):
    """Pack four modalities directly in BXYZC order for CUDA training."""

    def __getitems__(self, indices: list[int]) -> torch.Tensor:
        if not indices:
            raise ValueError("PretrainDataset cannot build an empty batch")
        crops = map(self._read_crop, indices)
        first = next(crops)
        batch = torch.empty((len(indices), *first.shape), dtype=torch.float32)
        packed = batch.numpy()
        for index, crop in enumerate(itertools.chain((first,), crops)):
            np.copyto(packed[index], storage.validate_xyzc(crop))
        return batch


class FullVolumeDataset(_VolumeDataset[CaseSample]):
    """Read complete native volumes as owned tensors for case-wise evaluation."""

    def __init__(
        self,
        root: str | pathlib.Path,
        names: abc.Sequence[str] | str | pathlib.Path,
        *,
        require_labels: bool = True,
        num_classes: int | None = None,
        max_cached_handles: int = 32,
    ) -> None:
        """
        Args:
            root (str | pathlib.Path): Processed dataset directory.
            names (abc.Sequence[str] | str | pathlib.Path): Ordered case identifiers or a membership key/path.
            require_labels (bool): Read integer targets; False never opens or fabricates labels.
            num_classes (int | None): Exclusive label bound, inferred from the dataset or five for local fixtures.
            max_cached_handles (int): Maximum open volume and label mappings per process.
        """

        self.names = splits.dataset_names(root, names, sort_file=False)
        if num_classes is None:
            spec = schema.find_dataset_spec(pathlib.Path(root).name)
            num_classes = 5 if spec is None else spec.num_classes
        if num_classes < 2:
            raise ValueError(
                "num_classes must include background and at least one foreground class"
            )
        self.num_classes = num_classes
        self._cache = storage.CaseArrayCache(max_cached_handles)
        self._storage_specs = storage.validate_processed_cases(
            root,
            self.names,
            require_labels=require_labels,
            require_foreground=False,
            strict_b2nd_dtype=False,
        )

    def __getitem__(self, index: int) -> CaseSample:
        spec = self._storage_specs[index]
        arrays = self._cache.get(spec)
        image = np.asarray(arrays.volume[:])
        sample: CaseSample = {
            "image": torch.from_numpy(storage.xyzc_to_cxyz(image)),
            "name": spec.name,
        }
        if arrays.label is not None:
            label = np.asarray(arrays.label[:])
            if np.any(label < 0) or np.any(label >= self.num_classes):
                raise ValueError(
                    f"Invalid label values for {spec.name}; expected [0, {self.num_classes})"
                )
            sample["label"] = torch.from_numpy(label.astype(np.int64, copy=False))
        return sample
