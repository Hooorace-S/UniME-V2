from collections.abc import Mapping, Sequence

import torch
from torch import nn


def fixed_modalities(
    mask: Sequence[bool] | None,
) -> tuple[bool, bool, bool, bool] | None:
    if mask is None:
        return None
    values = tuple(mask)
    if (
        len(values) != 4
        or not all(isinstance(value, bool) for value in values)
        or not any(values)
    ):
        raise ValueError(
            "inference mask must contain four Python booleans with at least one visible modality"
        )
    return values


def validate_fixed_mask(
    mask: torch.Tensor, batch_size: int, expected: tuple[bool, ...] | None = None
) -> None:
    """For a prevalidated compiled batch, inspect only its metadata."""
    if tuple(mask.shape) != (batch_size, 4):
        raise ValueError(
            "mask must have shape (B, 4), with True identifying visible modalities"
        )
    if (
        expected is not None
        and mask.device.type != "meta"
        and not (mask == mask.new_tensor(expected)).all()
    ):
        raise ValueError(
            "runtime mask differs from the selected independent inference mask"
        )


def check_inference_parameters(model: nn.Module) -> None:
    if model.training:
        raise ValueError("tensor-mask inference requires evaluation mode")
    for name, parameter in model.named_parameters():
        if parameter.dtype != torch.float32 or torch.is_inference(parameter):
            raise ValueError(
                "tensor-mask inference requires ordinary FP32 master parameters: "
                + name
            )


def validate_window_batch(
    images: torch.Tensor, masks: torch.Tensor, crop_size: int
) -> None:
    """Validate the compiled input without reading device values."""
    if tuple(images.shape) != (4, 4, crop_size, crop_size, crop_size):
        raise ValueError(
            "images must contain four four-modality crops with the configured spatial shape"
        )
    if (
        tuple(masks.shape) != (4, 4)
        or masks.dtype != torch.bool
        or masks.device != images.device
    ):
        raise ValueError(
            "masks must be a boolean tensor with shape (4, 4) on the image device"
        )


def split_encoder_state(
    state: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Validate the complete export before replacing any encoder or stream mixer parameter."""
    if state.keys() != expected.keys():
        missing = sorted(expected.keys() - state.keys())
        unexpected = sorted(state.keys() - expected.keys())
        raise ValueError(
            f"Encoder keys differ: missing={missing}, unexpected={unexpected}"
        )
    encoder_state = {}
    fusion_state = {}
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            raise TypeError(f"Encoder state entry {name!r} must be a tensor")
        if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
            raise ValueError(f"Encoder tensor shape or dtype differs for {name!r}")
        if name.startswith("gated_fusion."):
            fusion_state[name.removeprefix("gated_fusion.")] = tensor
        else:
            encoder_state[name] = tensor
    return encoder_state, fusion_state
