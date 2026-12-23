from __future__ import annotations

import contextlib
import random
import types
import typing
from collections import abc

import numpy as np
import torch
from torch.utils import data as torch_data
from torch.utils.data import dataloader as torch_dataloader

from source.data import augmentation, datasets, splits

if typing.TYPE_CHECKING:
    from source.config import finetune as finetune_config
    from source.config import pretrain as pretrain_config


def _restore_sampler_generator(generator: torch.Generator, state: object) -> None:
    if not torch.is_tensor(state) or state.dtype != torch.uint8:
        raise ValueError("torch_data.Sampler generator_state must be a uint8 tensor")
    generator.set_state(state.cpu())


class CaseRandomSampler(torch_data.RandomSampler):
    """Retain PyTorch's shuffled order while checkpointing the exact ordered case membership."""

    def state_dict(self) -> dict[str, typing.Any]:
        if self.generator is None:
            raise RuntimeError(
                "torch_data.Sampler checkpointing requires an explicit generator"
            )
        return {
            "generator_state": self.generator.get_state().clone(),
            "case_names": tuple(getattr(self.data_source, "names", ())),
            "num_samples": self.num_samples,
            "replacement": self.replacement,
        }

    def load_state_dict(self, state: dict[str, typing.Any]) -> None:
        if self.generator is None:
            raise RuntimeError(
                "torch_data.Sampler checkpointing requires an explicit generator"
            )
        if (
            state["num_samples"] != self.num_samples
            or state["replacement"] != self.replacement
        ):
            raise ValueError(
                "torch_data.Sampler configuration differs from the saved run"
            )
        if state["case_names"] != tuple(getattr(self.data_source, "names", ())):
            raise ValueError(
                "torch_data.Sampler ordered case membership differs from the saved run"
            )
        _restore_sampler_generator(self.generator, state["generator_state"])


class RepeatedPermutationSampler(torch_data.Sampler[int]):
    """Concatenate shuffled dataset passes until a fixed budget is reached."""

    def __init__(
        self,
        data_source: abc.Sized,
        num_samples: int,
        generator: torch.Generator,
    ) -> None:
        """
        Args:
            data_source (abc.Sized): Nonempty indexable dataset.
            num_samples (int): Positive number of indices yielded per sampler pass.
            generator (torch.Generator): CPU generator controlling every random permutation.
        """

        if len(data_source) <= 0:
            raise ValueError("RepeatedPermutationSampler requires a non-empty dataset.")
        self.num_samples = int(num_samples)
        if self.num_samples <= 0:
            raise ValueError(f"num_samples must be > 0, got {num_samples}.")
        self.data_source = data_source
        self.generator = generator

    def __iter__(self) -> abc.Iterator[int]:
        """
        Yield shuffled sample indices until the configured budget is met.

        Yields:
            int: torch_data.Dataset index in ``[0, len(data_source))``.
        """

        dataset_len = len(self.data_source)
        remaining = self.num_samples
        while remaining > 0:
            permutation = torch.randperm(dataset_len, generator=self.generator).tolist()
            take = min(remaining, dataset_len)
            yield from permutation[:take]
            remaining -= take

    def __len__(self) -> int:
        """Return the fixed sample budget."""

        return self.num_samples

    def state_dict(self) -> dict[str, object]:
        """
        Return epoch-boundary RNG state for exact resume.

        Returns:
            dict[str, object]: Generator state, sample budget, and dataset length and ordered case membership.
                ``generator_state`` is a CPU uint8 tensor shaped ``[R]``.
        """
        return {
            "generator_state": self.generator.get_state().clone(),
            "num_samples": self.num_samples,
            "dataset_length": len(self.data_source),
            "case_names": tuple(getattr(self.data_source, "names", ())),
        }

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        """
        Restore and validate an epoch-boundary sampler state.

        Args:
            state_dict (dict[str, object]): Mapping returned by :meth:`state_dict`, including a CPU uint8
                generator-state tensor shaped ``[R]``.
        """

        if state_dict["num_samples"] != self.num_samples or state_dict[
            "dataset_length"
        ] != len(self.data_source):
            raise ValueError(
                "torch_data.Sampler num_samples or dataset length differs from the resumed run"
            )
        if state_dict["case_names"] != tuple(getattr(self.data_source, "names", ())):
            raise ValueError(
                "torch_data.Sampler ordered case membership does not match the resumed run"
            )
        _restore_sampler_generator(self.generator, state_dict["generator_state"])


def _seed_worker(_worker_id: int) -> None:
    """Seed NumPy and Python from PyTorch's worker seed and use one CPU thread."""

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.set_num_threads(1)


def make_loader[Sample](
    dataset: torch_data.Dataset[Sample],
    *,
    batch_size: int = 1,
    workers: int = 0,
    seed: int = 42,
    persistent_workers: bool = False,
    prefetch_factor: int = 1,
    pin_memory: bool | None = None,
    collate_fn: abc.Callable[[list[Sample]], typing.Any] | None = None,
    sampler: torch_data.Sampler[int] | None = None,
    generator: torch.Generator | None = None,
    drop_last: bool = False,
) -> torch_data.DataLoader[Sample]:
    """Create a worker pool using a fresh seeded generator or one shared with the sampler."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if workers < 0 or prefetch_factor <= 0:
        raise ValueError(
            "num_workers must be nonnegative and prefetch_factor must be positive"
        )
    if generator is None:
        generator = torch.Generator().manual_seed(int(seed))
    return torch_data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        generator=generator,
        collate_fn=collate_fn,
        drop_last=drop_last,
        num_workers=workers,
        worker_init_fn=_seed_worker,
        persistent_workers=workers > 0 and persistent_workers,
        prefetch_factor=prefetch_factor if workers else None,
        pin_memory=torch.cuda.is_available()
        if pin_memory is None
        else bool(pin_memory),
    )


def setup_train_val_dataloaders(
    args: finetune_config.TrainingConfig,
    *,
    shared_intensity_across_modalities: bool = False,
) -> tuple[torch_data.DataLoader, torch_data.DataLoader]:
    """Shuffle training crops and leave native validation volumes unaugmented."""

    cuda = torch.device(args.device).type == "cuda"
    if args.augmentation is None:
        args.resolve_resume_augmentation()
    extensive = args.augmentation == "extensive"
    if extensive and not cuda:
        raise ValueError("Extensive augmentation requires CUDA")
    root = splits.resolve_dataset_root(args.data_path, args.dataset_name)
    memberships = splits.training_memberships(root, args)
    if args.dataset_name == "BraTS-2025-MET":
        splits.validate_met_patient_splits(root, memberships)
    else:
        splits.ensure_disjoint_splits(**memberships)
        if args.dataset_name == "BraTS-2025-GLI":
            splits.validate_patient_splits(root, **memberships)
    memberships.pop("test", None)
    selections = splits.select_labeled_cases(root, memberships)
    crop_mode = typing.cast(augmentation.CropMode, args.crop_mode)
    names = selections["train"].included
    if extensive:
        crop = augmentation.training_crop(args.crop_size, crop_mode)
        training = datasets.FinetuneCrops(
            root,
            names,
            args.num_classes,
            transform=augmentation.Compose(crop),
            minimum_spatial_size=args.crop_size,
            extensive=True,
        )
    else:
        training_dataset = (
            datasets.FinetuneCrops if cuda else datasets.SupervisedDataset
        )
        training = training_dataset(
            root,
            names,
            args.num_classes,
            transform=augmentation.get_train_transforms(
                args.crop_size,
                crop_mode=crop_mode,
                shared_intensity_across_modalities=shared_intensity_across_modalities,
            ),
            minimum_spatial_size=args.crop_size,
        )
    validation = datasets.SupervisedDataset(
        root,
        selections["val"].included,
        args.num_classes,
        minimum_spatial_size=args.crop_size,
        random_mask=False,
    )
    training_generator = torch.Generator().manual_seed(args.seed)
    return (
        make_loader(
            training,
            batch_size=args.batch_size,
            collate_fn=list if extensive else None,
            sampler=CaseRandomSampler(training, generator=training_generator),
            generator=training_generator,
            workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            pin_memory=args.train_pin_memory,
            persistent_workers=args.persistent_workers,
        ),
        make_loader(
            validation,
            seed=args.seed + 1,
            workers=args.val_num_workers,
            prefetch_factor=args.val_prefetch_factor,
            pin_memory=args.val_pin_memory,
        ),
    )


def setup_pretrain_dataloader(
    args: pretrain_config.PretrainConfig,
    *,
    validation_cases: abc.Sequence[str] | None = None,
) -> torch_data.DataLoader:
    """Build pretraining batches or a center-crop pass over the checked validation snapshot."""

    root = splits.resolve_dataset_root(args.data_path, args.dataset_name)
    if validation_cases is not None:
        dataset = datasets.PretrainDataset(
            root,
            validation_cases,
            crop_size=args.crop_size,
            transform=augmentation.Compose(
                [
                    augmentation.CenterCrop3D(args.crop_size),
                    augmentation.NumpyType((np.dtype(np.float32), np.dtype(np.int64))),
                ]
            ),
        )
        return make_loader(
            dataset,
            batch_size=args.ema_batch_size,
            seed=args.seed + 2,
            collate_fn=torch_data.default_convert,
            workers=args.val_num_workers,
            prefetch_factor=args.val_prefetch_factor,
            pin_memory=args.val_pin_memory,
        )

    selection = splits.select_pretraining_cases(root, args)
    cuda = torch.device(args.device).type == "cuda"
    training_dataset = datasets.PretrainCrops if cuda else datasets.PretrainDataset
    dataset = training_dataset(root, crop_size=args.crop_size, selection=selection)
    batches = args.iter_per_epoch * args.gradient_accumulation_steps
    sampler = RepeatedPermutationSampler(
        dataset,
        num_samples=batches * args.batch_size,
        generator=torch.Generator().manual_seed(args.seed + 1),
    )
    return make_loader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        drop_last=True,
        collate_fn=torch_data.default_convert,
        seed=args.seed,
        workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=args.train_pin_memory,
        persistent_workers=args.persistent_workers,
    )


def _shutdown_workers(
    iterator: torch_dataloader._MultiProcessingDataLoaderIter,
) -> None:
    iterator._shutdown_workers()
    if not iterator._shutdown:
        raise RuntimeError("PyTorch did not complete dataloader worker shutdown")


def release_dataloader_workers(loader: torch_data.DataLoader) -> bool:
    """Stop a cached persistent pool while retaining its loader and generator for the next epoch."""

    iterator = loader._iterator
    if iterator is None:
        return False
    if not isinstance(iterator, torch_dataloader._MultiProcessingDataLoaderIter):
        raise RuntimeError(
            f"Cannot release an unknown worker iterator safely: {type(iterator).__name__}"
        )
    _shutdown_workers(iterator)
    loader._iterator = None
    return True


def close_dataloader_iterator(
    loader: torch_data.DataLoader,
    iterator: abc.Iterator[typing.Any] | None,
    *,
    release_workers: bool,
) -> None:
    """Close an epoch iterator and optionally release persistent workers, including partially consumed epochs."""

    try:
        if isinstance(iterator, types.GeneratorType):
            iterator.close()
        elif (
            isinstance(iterator, torch_dataloader._MultiProcessingDataLoaderIter)
            and iterator is not loader._iterator
            and (release_workers or not loader.persistent_workers)
        ):
            _shutdown_workers(iterator)
    finally:
        if release_workers:
            release_dataloader_workers(loader)


@contextlib.contextmanager
def release_loader_on_exit(loader: torch_data.DataLoader) -> abc.Iterator[None]:
    """Release the worker pool after completion or failure."""

    try:
        yield
    finally:
        release_dataloader_workers(loader)
