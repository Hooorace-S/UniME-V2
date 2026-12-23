from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

from models import model_contracts

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def unwrap_model(model: nn.Module) -> nn.Module:
    """Reach the underlying module through compile wrappers, stopping safely on cycles."""
    visited: set[int] = set()
    while id(model) not in visited:
        visited.add(id(model))
        wrapped = getattr(model, "_orig_mod", None)
        if not isinstance(wrapped, nn.Module):
            break
        model = wrapped
    return model


def checkpoint_metadata(
    checkpoint: Mapping[str, Any],
    *,
    stage: Literal["pretrain", "finetune"] = "finetune",
) -> Mapping[str, Any]:
    """Validate the tensor export written by training before consuming its metadata or loading weights."""
    if not isinstance(checkpoint, Mapping) or checkpoint.keys() != {
        "model_state_dict",
        "metadata",
    }:
        raise TypeError(
            "Weight export must contain exactly model_state_dict and metadata"
        )
    state = checkpoint["model_state_dict"]
    if (
        not isinstance(state, Mapping)
        or not state
        or any(
            not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
            for name, tensor in state.items()
        )
    ):
        raise TypeError(
            "model_state_dict must be a nonempty mapping of string keys to tensors"
        )
    metadata = checkpoint["metadata"]
    if not isinstance(metadata, Mapping):
        raise TypeError("Weight export metadata must be a mapping")
    if metadata.get("stage") != stage:
        raise ValueError(f"Expected weight export with stage={stage!r}")
    if metadata.get("model_name") not in model_contracts.MODEL_NAMES:
        raise ValueError("Weight export must specify a registered model_name")
    dataset = metadata.get("dataset_name")
    if not isinstance(dataset, str) or not dataset.strip():
        raise TypeError("Weight export requires a nonempty dataset_name")
    epoch = metadata.get("epoch")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Checkpoint epoch must be a nonnegative integer")
    config = metadata.get("model_config")
    if not isinstance(config, Mapping) or not config:
        raise TypeError("Weight export requires a nonempty model_config mapping")
    if stage == "finetune":
        if not isinstance(metadata.get("region_supervision"), bool):
            raise TypeError("Checkpoint region_supervision must be a boolean")
        channels = metadata.get("num_classes")
        if (
            type(channels) is not int
            or channels < 2
            or type(config.get("num_classes")) is not int
            or channels != config["num_classes"]
        ):
            raise ValueError(
                "Checkpoint num_classes must match model_config.num_classes"
            )
    return metadata


def split_encoder_state(
    state: Mapping[str, torch.Tensor], expected: Mapping[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Verify the complete encoder transfer before copying weights into either the backbone or its GSM."""
    if state.keys() != expected.keys():
        missing = sorted(expected.keys() - state.keys())
        unexpected = sorted(state.keys() - expected.keys())
        raise RuntimeError(
            f"Encoder and gated_fusion keys differ. Missing keys {missing}, unexpected keys {unexpected}"
        )
    encoder_state = {}
    fusion_state = {}
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Encoder state entry {name!r} must be a tensor")
        if tensor.shape != expected[name].shape:
            raise RuntimeError(
                f"size mismatch for {name}: expected {expected[name].shape}, got {tensor.shape}"
            )
        if name.startswith("gated_fusion."):
            fusion_state[name.removeprefix("gated_fusion.")] = tensor
        else:
            encoder_state[name] = tensor
    return encoder_state, fusion_state


def checkpoint_model_config[Config: DataclassInstance](
    metadata: Mapping[str, Any],
    default_config: Config,
    *,
    crop_size: int | None = None,
    cnn_basic_dims: int | None = None,
    decoder_basic_dims: int | None = None,
) -> Config:
    """
    Build the selected package's configuration from any recorded architecture fields.

    Args:
        metadata (Mapping[str, Any]): Validated fine-tuning metadata with the recorded model geometry.
        default_config (Config): Package-local dataclass for the selected model.
        crop_size (int | None): Explicit crop override.
        cnn_basic_dims (int | None): Explicit CNN width override.
        decoder_basic_dims (int | None): Independent decoder width override.

    Returns:
        Config: The same dataclass type with recorded architecture fields restored.
    """
    overrides = dict(metadata["model_config"])
    if crop_size is not None:
        overrides["crop_size"] = crop_size
    if cnn_basic_dims is not None:
        overrides["cnn_width"] = cnn_basic_dims
    if decoder_basic_dims is not None:
        overrides["decoder_width"] = decoder_basic_dims
    return dataclasses.replace(default_config, **overrides)


def validate_checkpoint_model_config(
    model: nn.Module, checkpoint: Mapping[str, Any], *, encoder_only: bool = False
) -> None:
    """Reject incompatible model settings even when tensor shapes match."""
    stage = "pretrain" if encoder_only else "finetune"
    metadata = checkpoint_metadata(checkpoint, stage=stage)
    stored_config = metadata["model_config"]
    config = unwrap_model(model).config
    names = (
        "crop_size",
        "patch_size",
        "dim",
        "depth",
        "heads",
        "norm",
        "registers",
        "connection",
        "streams",
    )
    if not encoder_only:
        names += ("cnn_width", "decoder_width", "injection_layers", "num_classes")
    mismatches = {}
    for name in names:
        actual = getattr(config, name, None)
        value = stored_config.get(name)
        if name == "injection_layers" and isinstance(value, list):
            value = tuple(value)
        if actual != value:
            mismatches[name] = {"checkpoint": value, "model": actual}
    if mismatches:
        raise ValueError(
            f"Checkpoint architecture differs from the destination model: {mismatches}. "
            "Construct the model with checkpoint_model_config() before loading."
        )


def validate_checkpoint_dataset(
    metadata: Mapping[str, Any],
    dataset: str,
    *,
    allow_dataset_transfer: bool = False,
    require_goat_source: bool = False,
) -> None:
    """Require compatible output channels and an explicit opt-in for same-width dataset transfers."""
    from source.data import schema

    target = schema.get_dataset_spec(dataset)
    output_channels = target.num_classes - int(metadata["region_supervision"])
    stored_classes = metadata["num_classes"]
    if stored_classes != output_channels:
        raise ValueError(
            f"Checkpoint has {stored_classes} output classes but {target.name} requires {output_channels}"
        )
    source_name = metadata["dataset_name"]
    goat_protocol = require_goat_source or not target.trainable
    try:
        source = schema.get_dataset_spec(source_name)
    except ValueError:
        if allow_dataset_transfer and not goat_protocol:
            return
        raise
    if source.num_classes != target.num_classes:
        raise ValueError(
            f"Checkpoint dataset {source.name} and evaluation dataset {target.name} have different class counts"
        )
    if goat_protocol:
        if source.name != "BraTS-2024-GoAT":
            raise ValueError(
                "The GoAT/SSA/UCSF-PDGM evaluation protocol requires a checkpoint trained on BraTS-2024-GoAT"
            )
    elif source.name != target.name and not allow_dataset_transfer:
        raise ValueError(
            f"Checkpoint was trained on {source.name}, not {target.name}; "
            "use --allow-dataset-transfer for an intentional same-width research evaluation"
        )


def validate_resume_config(
    saved_config: Mapping[str, Any],
    current_config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Compare the scientific settings recorded by the native training configuration.

    Args:
        saved_config (Mapping[str, Any]): Training configuration from the resume marker.
        current_config (Mapping[str, Any]): Current training configuration with optional ordered validation_cases.

    Returns:
        dict[str, dict[str, Any]]: Empty on success. The state loader independently verifies tensors and sampler state.
    """
    differences: dict[str, dict[str, Any]] = {}
    for name in (
        "stage",
        "dataset_name",
        "model_name",
        "uni_encoder_size",
        "crop_size",
        "crop_mode",
        "augmentation",
        "seed",
        "num_workers",
        "persistent_workers",
        "compile",
        "compile_mode",
        "num_mask_modalities",
        "mask_ratio",
        "use_unlabeled_data",
        "mixed_precision",
        "gradient_accumulation_steps",
        "batch_size",
        "fusion_loss_weight",
        "deep_supervision_weight",
        "auxiliary_loss_weight",
        "reconstruction_loss_weight",
        "lambda_cls",
        "mse_weight",
        "l1_weight",
        "reconstruction_mse_weight",
        "reconstruction_l1_weight",
        "adam_beta1",
        "adam_beta2",
        "base_lr",
        "weight_decay",
        "grad_clip_norm",
        "warmup_lr",
        "min_lr",
        "warmup_ratio",
        "ema_decay",
        "ema_validate_interval",
        "ema_validate_start_epoch",
        "ema_batch_size",
        "iter_per_epoch",
        "num_epochs",
        "deterministic",
        "top_k",
        "val_start",
        "val_every",
        "val_window_batch_size",
        "overlap",
        "validation_cases",
    ):
        saved, current = saved_config.get(name), current_config.get(name)
        if name == "validation_cases" and saved is not None and current is not None:
            saved, current = tuple(saved), tuple(current)
        if saved != current:
            differences[name] = {"saved": saved, "current": current}
    if "val_mixed_precision" in saved_config or "val_mixed_precision" in current_config:
        saved_precision = saved_config.get("val_mixed_precision") or saved_config.get(
            "mixed_precision"
        )
        current_precision = current_config.get(
            "val_mixed_precision"
        ) or current_config.get("mixed_precision")
        if saved_precision != current_precision:
            differences["validation_precision"] = {
                "saved": saved_precision,
                "current": current_precision,
            }
    if "validation_cases" in differences:
        raise ValueError(
            "Resume validation membership or case order differs from the saved run"
        )
    if differences:
        raise ValueError(f"Resume changes scientific training settings: {differences}")
    return differences
