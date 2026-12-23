from __future__ import annotations

import importlib
from types import ModuleType

import torch

from models.config import ModelConfig


MODEL_NAMES = ("UniMEV2Small", "UniMEV2Base", "UniMEV2Medium", "UniMEV2Large")


def validate_segmentation_mask(mask: torch.Tensor, batch_size: int) -> None:
    """Check modality availability before a segmentation forward pass."""
    if tuple(mask.shape) != (batch_size, 4):
        raise ValueError(
            "mask must have shape (B, 4), with True identifying visible modalities"
        )
    # Accelerated paths use validated schema masks and avoid host synchronization on each window.
    if mask.device.type == "cpu" and not torch.compiler.is_compiling():
        if mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("mask must contain only boolean or binary values")
        if not mask.bool().any(dim=1).all():
            raise ValueError("mask must include at least one visible modality per crop")


def validate_keep_mask(keep_mask: torch.Tensor, shape: torch.Size) -> None:
    """Check an externally supplied reconstruction mask without inspecting data on the meta device."""
    if keep_mask.shape != shape:
        raise ValueError(
            "keep_mask must have the input crop's full (B, 4, D0, D1, D2) shape"
        )
    if (
        keep_mask.dtype != torch.bool
        and keep_mask.device.type != "meta"
        and not torch.all((keep_mask == 0) | (keep_mask == 1))
    ):
        raise ValueError("keep_mask must contain finite binary values")


def resolve_encoder_size(model_name: str) -> str:
    """Return the encoder size for a registered model."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; choose from {MODEL_NAMES}")
    return model_name.removeprefix("UniMEV2")


def model_package(name: str, *, optimized: bool = False) -> ModuleType:
    """Import only the requested model package, including its local configuration and constructors."""
    resolve_encoder_size(name)
    suffix = ".optimized" if optimized else ""
    return importlib.import_module(f"models.{name}{suffix}")


def resolve_model_config(
    model_name: str,
    *,
    cnn_basic_dims: int | None = None,
    decoder_basic_dims: int | None = None,
) -> tuple[str, ModelConfig]:
    """Resolve stage configuration using the same width defaults and validation as the native model."""
    size = resolve_encoder_size(model_name)
    package = importlib.import_module(f"models.{model_name}.config")
    config = package.Config.resolve_config(
        None, cnn_basic_dims=cnn_basic_dims, decoder_basic_dims=decoder_basic_dims
    )
    return size, config
