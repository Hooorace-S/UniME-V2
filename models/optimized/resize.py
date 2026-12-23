import math
from importlib.util import find_spec

import torch
from torch import nn
from torch.nn import functional as F

from . import convolution

TRITON_AVAILABLE = find_spec("triton") is not None
# The installed 2.13.0 autocast_mode.h explicitly puts upsample_trilinear3d in AT_FORALL_FP32 for CUDA.
# CPU autocast does not share that policy. Unknown versions keep their native BF16-producer path.
CUDA_RESIZE_FP32_AUTOCAST_VERIFIED = torch.__version__.split("+")[0] == "2.13.0"


def resize_fallback_reason(
    x: torch.Tensor,
    size: tuple[int, ...],
    consumer: nn.Conv3d,
) -> str | None:
    """Choose a kernel after the decoder verifies the original 2× upsampler and its Conv3d consumer."""
    if torch.is_grad_enabled() and x.requires_grad:
        return "requires_backward"
    if x.dtype not in (torch.float32, torch.bfloat16):
        return "producer_dtype"
    if any(dimension <= 0 for dimension in x.shape) or any(
        stride <= 0 for stride in x.stride()
    ):
        return "nonpositive_shape_or_stride"
    if (
        x.shape[0] > 65535
        or x.shape[1] > 16 * 65535
        or any(dimension > 2**20 for dimension in x.shape[2:])
        or math.prod(size) >= 2**31
    ):
        return "indexing_limits"
    if torch.are_deterministic_algorithms_enabled():
        return "native_deterministic_decomposition"
    if consumer.padding_mode != "reflect":
        return "consumer_type"
    if consumer.training or consumer.in_channels != x.shape[1]:
        return "consumer_state"
    if consumer.weight.dtype != torch.float32 or consumer.weight.device != x.device:
        return "consumer_parameters"
    if x.device.type != "cuda":
        return "device"
    if not torch.is_autocast_enabled("cuda"):
        return "cuda_autocast_disabled"
    if torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return "cuda_autocast_dtype"
    if x.dtype == torch.bfloat16 and not CUDA_RESIZE_FP32_AUTOCAST_VERIFIED:
        return "unverified_cuda_resize_autocast_policy"
    if not TRITON_AVAILABLE:
        return "triton_unavailable"
    return None


def empty_bf16_output(
    x: torch.Tensor, channels_last: bool, identifier: int, stage: int
) -> torch.Tensor:
    batch, channels, depth, height, width = x.shape
    depth, height, width = 2 * depth, 2 * height, 2 * width
    spatial = depth * height * width
    strides = (
        (channels * spatial, 1, height * width * channels, width * channels, channels)
        if channels_last
        else (channels * spatial, spatial, height * width, width, 1)
    )
    return torch.empty_strided(
        (batch, channels, depth, height, width),
        strides,
        device=x.device,
        dtype=torch.bfloat16,
    )


def empty_reflected_output(
    x: torch.Tensor, identifier: int, stage: int
) -> torch.Tensor:
    batch, channels, depth, height, width = x.shape
    depth, height, width = 2 * depth + 2, 2 * height + 2, 2 * width + 2
    return torch.empty_strided(
        (batch, channels, depth, height, width),
        (
            channels * depth * height * width,
            1,
            height * width * channels,
            width * channels,
            channels,
        ),
        dtype=torch.bfloat16,
        device=x.device,
    )


def fake_native_resize(x, size, reason, identifier, stage):
    return F.interpolate(x, size=size, mode="trilinear", align_corners=True)


def supports_reflection(
    x: torch.Tensor, consumer: nn.Conv3d, stage: int, width: int
) -> bool:
    # The three decoder stages double the spatial extent and halve the channel count.
    if stage not in (0, 1, 2) or torch.is_grad_enabled() or x.dtype != torch.bfloat16:
        return False
    channels = width * (8 >> stage)
    edge = 12 << stage
    shape = (4, channels, edge, edge, edge)
    strides = (channels * edge**3, edge**3, edge**2, edge, 1)
    return (
        tuple(x.shape) == shape
        and tuple(x.stride()) == strides
        and convolution.reflected_geometry(consumer, channels, channels // 2)
        and consumer.weight.is_contiguous(memory_format=torch.channels_last_3d)
    )


def validate_halo(output: torch.Tensor, channels: int) -> None:
    # Only the opaque CUDA boundary can inspect the storage offset of the actual allocation.
    if (
        output.device.type != "cuda"
        or tuple(output.shape) != (4, channels, 98, 98, 98)
        or output.dtype != torch.bfloat16
        or tuple(output.stride())
        != (98**3 * channels, 1, 98**2 * channels, 98 * channels, channels)
        or output.storage_offset() != 0
    ):
        raise ValueError(
            "The reflected-resize writer requires its complete zero-offset BF16 CL3D output"
        )
