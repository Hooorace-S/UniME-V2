from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

INPUT_SHAPE = (4, 1, 98, 98, 98)
INPUT_STRIDE = (941192, 941192, 9604, 98, 1)
WEIGHT_STRIDE = (27, 1, 9, 3, 1)
FIRST_CONV_OPTIONS = {
    "debug": True,
    "launch_cooperative_grid": False,
    "launch_pdl": False,
    "sanitize_overflow": False,
    "num_warps": 4,
    "num_stages": 2,
}


def matches_physical_layout(
    value: torch.Tensor, shape: tuple[int, ...], stride: tuple[int, ...]
) -> bool:
    """Check the addressed strides; the opaque kernel boundary separately validates storage offsets."""
    return tuple(value.shape) == shape and all(
        size == 1 or actual == expected
        for size, actual, expected in zip(shape, value.stride(), stride, strict=True)
    )


def first_input_view(
    value: torch.Tensor, shape: tuple[int, ...], stride: tuple[int, ...]
) -> torch.Tensor | None:
    """Normalize only unaddressed singleton strides. A different physical layout needs the PyTorch fallback."""
    if not matches_physical_layout(value, shape, stride):
        return None
    return value.as_strided(shape, stride)


def convolution_layers(
    layers: nn.Sequential,
) -> tuple[nn.Conv3d, nn.InstanceNorm3d, nn.GELU] | None:
    """Identify the original three operations after the caller verifies the block length."""
    conv, norm, activation = layers
    if (
        type(conv) is not nn.Conv3d
        or type(norm) is not nn.InstanceNorm3d
        or type(activation) is not nn.GELU
    ):
        return None
    return conv, norm, activation


def original_resize_geometry(value: nn.Module) -> bool:
    """Require the original exact-2x trilinear Upsample before replacing its computation."""
    return (
        type(value) is nn.Upsample
        and value.size is None
        and value.scale_factor == 2.0
        and value.mode == "trilinear"
        and value.align_corners is True
        and value.recompute_scale_factor is None
    )


def reflect_pad3d_gather(x: torch.Tensor) -> torch.Tensor:
    """
    Reflect one voxel on every spatial face through a single three-axis index operation.

    Args:
        x (torch.Tensor): floating (B, C, D, H, W) features with each spatial length greater than one

    Returns:
        torch.Tensor: (B, C, D+2, H+2, W+2) reflected values on the input device with the input dtype
    """
    depth, height, width = x.shape[2:]
    depth_index = torch.arange(-1, depth + 1, device=x.device)
    height_index = torch.arange(-1, height + 1, device=x.device)
    width_index = torch.arange(-1, width + 1, device=x.device)
    depth_index = depth - 1 - (depth - 1 - depth_index.abs()).abs()
    height_index = height - 1 - (height - 1 - height_index.abs()).abs()
    width_index = width - 1 - (width - 1 - width_index.abs()).abs()
    return x[
        :,
        :,
        depth_index[:, None, None],
        height_index[None, :, None],
        width_index[None, None, :],
    ]


def reflected_convolution(x: torch.Tensor, conv: nn.Conv3d) -> torch.Tensor:
    """Use the original Conv3d parameters and ambient autocast after the complete one-voxel gather."""
    return F.conv3d(
        reflect_pad3d_gather(x),
        conv.weight,
        conv.bias,
        stride=conv.stride,
        padding=0,
        dilation=conv.dilation,
        groups=conv.groups,
    )


def reflected_geometry(conv: nn.Conv3d, in_channels: int, out_channels: int) -> bool:
    """Describe the convolution whose native one-voxel reflection can be replaced by a gather or a halo."""
    return (
        conv.in_channels == in_channels
        and conv.out_channels == out_channels
        and conv.kernel_size == (3, 3, 3)
        and conv.stride == (1, 1, 1)
        and conv.padding == (1, 1, 1)
        and conv.dilation == (1, 1, 1)
        and conv.groups == 1
        and conv.bias is None
        and conv.padding_mode == "reflect"
        and conv._reversed_padding_repeated_twice == (1, 1, 1, 1, 1, 1)
    )


def input_fallback_reason(
    x: torch.Tensor, block: nn.Module, channels: int, plain_calls: Callable[..., bool]
) -> str | None:
    """Check the first modality convolution on an eligible evaluation stage."""
    if x.device.type != "cuda":
        return "device"
    if x.dtype != torch.float32 or tuple(x.shape) != (4, 1, 96, 96, 96):
        return "input_geometry_or_dtype"
    if (
        not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        return "autocast_policy"
    if torch.are_deterministic_algorithms_enabled():
        return "deterministic_policy"
    if type(block.block) is not nn.Sequential or len(block.block) != 3:
        return "block_structure"
    layers = convolution_layers(block.block)
    if layers is None:
        return "module_types"
    conv, norm, activation = layers
    if not plain_calls(block, block.block, conv):
        return "custom_module_call"
    if conv.training or not reflected_geometry(conv, 1, channels):
        return "convolution_contract"
    if (
        norm.training
        or norm.num_features != channels
        or norm.affine
        or norm.track_running_stats
        or norm.running_mean is not None
        or norm.running_var is not None
        or norm.eps != 1e-5
        or activation.approximate != "none"
    ):
        return "normalization_contract"
    if conv.weight.dtype != torch.float32 or conv.weight.device != x.device:
        return "master_parameters"
    if not matches_physical_layout(conv.weight, (channels, 1, 3, 3, 3), WEIGHT_STRIDE):
        return "weight_layout"
    return None


def first_input_layout(
    padded: torch.Tensor, weight: torch.Tensor, weight_shape: tuple[int, ...]
) -> bool:
    """Verify the concrete BF16 operands of the first opaque convolution before launching the kernel."""
    if (
        padded.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.device != padded.device
        or tuple(padded.shape) != INPUT_SHAPE
        or tuple(weight.shape) != weight_shape
    ):
        raise ValueError(
            "The first-input boundary requires its declared BF16 operand shapes and device"
        )
    return (
        tuple(padded.stride()) == INPUT_STRIDE
        and tuple(weight.stride()) == WEIGHT_STRIDE
        and (padded.storage_offset(), weight.storage_offset()) == (0, 0)
    )


def pointwise_fallback_reason(
    x: torch.Tensor,
    producer: nn.Sequential,
    consumer: nn.Sequential,
    input_channels: int,
    channels: int,
    *,
    channels_last: bool,
) -> str | None:
    """Check both original convolutions and the intervening norm/GELU after excluding hooks."""
    source, norm, activation = producer
    conv = consumer[0]
    if type(source) is not nn.Conv3d or type(conv) is not nn.Conv3d:
        return "convolution_type"
    if (
        type(norm) is not nn.InstanceNorm3d
        or norm.training
        or norm.num_features != channels
        or norm.affine
        or norm.track_running_stats
        or norm.running_mean is not None
        or norm.running_var is not None
        or norm.eps != 1e-5
        or type(activation) is not nn.GELU
        or activation.approximate != "none"
    ):
        return "normalization_contract"
    if (
        source.training
        or conv.training
        or not reflected_geometry(source, input_channels, channels)
        or (conv.in_channels, conv.out_channels) != (channels, channels)
        or conv.kernel_size != (1, 1, 1)
        or conv.padding != (0, 0, 0)
        or conv.padding_mode != "zeros"
        or conv.stride != (1, 1, 1)
        or conv.dilation != (1, 1, 1)
        or conv.groups != 1
        or conv.bias is not None
    ):
        return "convolution_contract"
    if x.device.type != "cuda":
        return "device"
    if x.dtype != torch.bfloat16 or tuple(x.shape) != (4, input_channels, 96, 96, 96):
        return "input_geometry_or_dtype"
    if (
        not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        return "autocast_policy"
    if torch.are_deterministic_algorithms_enabled():
        return "deterministic_policy"
    if any(
        value.weight.dtype != torch.float32 or value.weight.device != x.device
        for value in (source, conv)
    ):
        return "master_parameters"
    if channels_last and any(
        not value.weight.is_contiguous(memory_format=torch.channels_last_3d)
        for value in (source, conv)
    ):
        return "weight_layout"
    return None


def empty_pointwise_output(x, mean, inverse_std, weight):
    return torch.empty(
        x.shape,
        device=x.device,
        dtype=torch.bfloat16,
        memory_format=torch.channels_last_3d,
    )


def pointwise_statistics(
    x: torch.Tensor,
    norm: nn.InstanceNorm3d,
    activation: nn.GELU,
    conv: nn.Conv3d,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the actual raw convolution result and compute per-case FP32 statistics."""
    if norm.training or conv.training or torch.is_grad_enabled():
        raise RuntimeError("The selected norm/pointwise consumer is inference only")
    if (
        x.device.type != "cuda"
        or x.dtype != torch.bfloat16
        or tuple(x.shape) != (4, channels, 96, 96, 96)
    ):
        raise ValueError(
            "The selected consumer requires its exact B4 BF16 CUDA geometry"
        )
    if (
        activation.approximate != "none"
        or norm.eps != 1e-5
        or norm.affine
        or norm.track_running_stats
    ):
        raise ValueError(
            "The selected original nonaffine exact-GELU normalization contract changed"
        )
    if conv.weight.dtype != torch.float32 or tuple(conv.weight.shape) != (
        channels,
        channels,
        1,
        1,
        1,
    ):
        raise ValueError("Keep the original FP32 pointwise master")
    eps = norm.eps
    batch, channels, depth, height, width = x.shape
    flattened = x.contiguous().view(1, batch * channels, depth, height, width)
    _, mean, inverse_std = torch.ops.aten._native_batch_norm_legit.no_stats(
        flattened, None, None, True, 0.1, eps
    )
    return mean, inverse_std


def pointwise_output(
    x: torch.Tensor,
    mean: torch.Tensor,
    inverse_std: torch.Tensor,
    weight: torch.Tensor,
    channels: int,
) -> torch.Tensor:
    """Validate the packed kernel operands and allocate an output with the same layout as the fake operation."""
    if (
        x.device.type != "cuda"
        or tuple(x.shape) != (4, channels, 96, 96, 96)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or weight.device != x.device
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (channels, channels, 1, 1, 1)
        or weight.stride()[:2] != (channels, 1)
        or mean.device != x.device
        or inverse_std.device != x.device
        or mean.dtype != torch.float32
        or inverse_std.dtype != torch.float32
        or mean.numel() != 4 * channels
        or inverse_std.numel() != 4 * channels
        or not mean.is_contiguous()
        or not inverse_std.is_contiguous()
    ):
        raise ValueError(
            "Norm/pointwise operands differ from this size's exact BF16 and FP32-statistics contract"
        )
    return empty_pointwise_output(x, mean, inverse_std, weight)


def classification_projection(
    projection: nn.Module, pool: nn.Module, sigmoid: nn.Module, x: torch.Tensor
) -> nn.Conv3d | None:
    """Allow the pooled affine head only for the original channel projection and scalar average pool."""
    if (
        type(projection) is not nn.Conv3d
        or type(pool) is not nn.AdaptiveAvgPool3d
        or type(sigmoid) is not nn.Sigmoid
        or projection.kernel_size != (1, 1, 1)
        or projection.stride != (1, 1, 1)
        or projection.padding != (0, 0, 0)
        or projection.dilation != (1, 1, 1)
        or projection.groups != 1
        or projection.in_channels != x.shape[1]
        or pool.output_size != 1
        or projection.weight.dtype != torch.float32
        or projection.weight.device != x.device
        or projection.bias is None
        or projection.bias.dtype != torch.float32
        or projection.bias.device != x.device
    ):
        return None
    return projection
