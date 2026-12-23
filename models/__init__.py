from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, TypeAlias, overload

import torch
from torch import nn

from models import checkpoints, model_contracts
from models.model_contracts import MODEL_NAMES

if TYPE_CHECKING:
    from .UniMEV2Base import Model as BaseModel
    from .UniMEV2Base.optimized import Model as OptimizedBaseModel
    from .UniMEV2Base.pretraining import PretrainModel as BasePretrainModel
    from .UniMEV2Large import Model as LargeModel
    from .UniMEV2Large.optimized import Model as OptimizedLargeModel
    from .UniMEV2Large.pretraining import PretrainModel as LargePretrainModel
    from .UniMEV2Medium import Model as MediumModel
    from .UniMEV2Medium.optimized import Model as OptimizedMediumModel
    from .UniMEV2Medium.pretraining import PretrainModel as MediumPretrainModel
    from .UniMEV2Small import Model as SmallModel
    from .UniMEV2Small.optimized import Model as OptimizedSmallModel
    from .UniMEV2Small.pretraining import PretrainModel as SmallPretrainModel

    NativeModel: TypeAlias = SmallModel | BaseModel | MediumModel | LargeModel
    OptimizedModel: TypeAlias = (
        OptimizedSmallModel
        | OptimizedBaseModel
        | OptimizedMediumModel
        | OptimizedLargeModel
    )
    PretrainingModel: TypeAlias = (
        SmallPretrainModel
        | BasePretrainModel
        | MediumPretrainModel
        | LargePretrainModel
    )


def get_model(name: str) -> type[NativeModel]:
    """Return a native model constructor without allocating its parameters."""
    return model_contracts.model_package(name).Model


@overload
def create_model(
    name: str, *, optimized: Literal[False] = False, **kwargs
) -> NativeModel: ...


@overload
def create_model(
    name: str, *, optimized: Literal[True], **kwargs
) -> OptimizedModel: ...


@overload
def create_model(
    name: str, *, optimized: bool, **kwargs
) -> NativeModel | OptimizedModel: ...


def create_model(
    name: str, *, optimized: bool = False, **kwargs
) -> NativeModel | OptimizedModel:
    """
    Construct one of the four independent model packages.

    Args:
        name (str): a name from MODEL_NAMES
        optimized (bool): select the inference implementation with optional fused kernels
        **kwargs: arguments passed to the package's Model constructor

    Returns:
        NativeModel | OptimizedModel: initialized segmentation model ready for load_checkpoint().
    """
    return model_contracts.model_package(name, optimized=optimized).Model(**kwargs)


def create_pretrain_model(name: str, **kwargs) -> PretrainingModel:
    """Construct the selected package's encoder/GSM reconstruction model without segmentation decoders."""
    return model_contracts.model_package(name).PretrainModel(**kwargs)


def load_checkpoint(
    model: nn.Module,
    checkpoint: str | pathlib.Path | Mapping,
    *,
    map_location: str | torch.device = "cpu",
) -> None:
    """
    Load a complete state dictionary, rejecting missing, extra, or differently shaped tensors.

    Args:
        model (nn.Module): destination model with the desired architecture and class count
        checkpoint (str | Path | Mapping): UniMEV2 fine-tuning weight export with its model metadata
        map_location (str | torch.device): device used when loading a file
    """
    payload = (
        torch.load(checkpoint, map_location=map_location, weights_only=True)
        if isinstance(checkpoint, (str, pathlib.Path))
        else checkpoint
    )
    checkpoints.validate_checkpoint_model_config(model, payload)
    checkpoints.unwrap_model(model).load_state_dict(
        payload["model_state_dict"], strict=True
    )


__all__ = [
    "MODEL_NAMES",
    "create_model",
    "create_pretrain_model",
    "get_model",
    "load_checkpoint",
]
