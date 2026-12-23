from typing import cast

import torch
from torch import nn

from models.optimized import convolution
from . import blocks, execution_contract
from .attention import OP_NAMESPACE

CHANNELS = 16


def pointwise_fallback_reason(
    x: torch.Tensor,
    producer: nn.Module,
    consumer: nn.Module,
    *,
    selected: bool,
    training: bool,
    input_channels: int,
    reflected: bool,
) -> str | None:
    """Validate both complete original blocks before the selected raw convolution executes."""
    if not selected:
        return "not_selected_edge"
    if training or producer.training or consumer.training:
        return "training"
    if torch.is_grad_enabled():
        return "grad_enabled"
    if type(producer) is not blocks.ConvBlock or type(consumer) is not blocks.ConvBlock:
        return "block_structure"
    if not execution_contract.plain_calls(producer, consumer):
        return "custom_module_call"
    if (
        producer.use_main_reflect_gather != reflected
        or consumer.use_main_reflect_gather
    ):
        return "alternative_block_path"
    if (
        type(producer.block) is not nn.Sequential
        or type(consumer.block) is not nn.Sequential
    ):
        return "block_structure"
    if len(producer.block) != 3 or len(consumer.block) != 3:
        return "block_structure"
    if not execution_contract.plain_calls(
        producer.block, consumer.block, *producer.block, *consumer.block
    ):
        return "custom_module_call"
    return convolution.pointwise_fallback_reason(
        x,
        producer.block,
        consumer.block,
        input_channels,
        CHANNELS,
        channels_last=not reflected,
    )


def classification_pointwise_fallback_reason(
    padded: torch.Tensor,
    producer: nn.Module,
    consumer: nn.Module,
    *,
    selected: bool,
    training: bool,
    stage: int,
) -> str | None:
    """Admit the final classifier edge only after the original E writer produced its complete BF16 CL3D halo."""
    if not selected or stage != 2:
        return "not_selected_edge"
    if tuple(padded.shape) != (4, 32, 98, 98, 98):
        return "input_geometry_or_dtype"
    if tuple(padded.stride()) != (30118144, 1, 307328, 3136, 32):
        return "input_layout"
    # The sole opaque reflected-resize producer validates its concrete output offset before writing this operand.
    # Tensor.storage_offset() is intentionally absent from this Dynamo-traced metadata guard.
    # This metadata-only view identifies the original logical input; it copies no values and never feeds convolution.
    logical_input = padded[:, :, 1:-1, 1:-1, 1:-1]
    return pointwise_fallback_reason(
        logical_input,
        producer,
        consumer,
        selected=True,
        training=training,
        input_channels=32,
        reflected=False,
    )


@torch.library.custom_op(
    f"{OP_NAMESPACE}::norm_pointwise_conv", mutates_args=(), device_types="cuda"
)
def _norm_pointwise_conv(
    x: torch.Tensor, mean: torch.Tensor, inverse_std: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from .pointwise_kernel import launch

    return launch(x, mean, inverse_std, weight)


_norm_pointwise_conv.register_fake(convolution.empty_pointwise_output)


@torch.library.custom_op(
    f"{OP_NAMESPACE}::classification_norm_pointwise_conv",
    mutates_args=(),
    device_types="cuda",
)
def _classification_norm_pointwise_conv(
    x: torch.Tensor,
    mean: torch.Tensor,
    inverse_std: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    from .pointwise_kernel import launch

    return launch(x, mean, inverse_std, weight)


_classification_norm_pointwise_conv.register_fake(convolution.empty_pointwise_output)


def norm_pointwise_convolution(
    x: torch.Tensor,
    norm: nn.InstanceNorm3d,
    activation: nn.GELU,
    conv: nn.Conv3d,
    *,
    classification: bool = False,
) -> torch.Tensor:
    """Preserve native FP32 statistics and original masters while removing one BF16 normalized-volume store/read."""
    mean, inverse_std = convolution.pointwise_statistics(
        x, norm, activation, conv, CHANNELS
    )
    operation = (
        _classification_norm_pointwise_conv if classification else _norm_pointwise_conv
    )
    return operation(
        x.contiguous(memory_format=torch.channels_last_3d),
        mean.contiguous(),
        inverse_std.contiguous(),
        conv.weight.to(torch.bfloat16),
    )


def fused_block_output(
    convolved: torch.Tensor,
    producer: blocks.ConvBlock,
    consumer: blocks.ConvBlock,
    *,
    classification: bool = False,
) -> torch.Tensor:
    """Fuse the producer's norm and GELU with the next projection, then keep the consumer's own norm and GELU."""
    projected = norm_pointwise_convolution(
        convolved,
        cast(nn.InstanceNorm3d, producer.block[1]),
        cast(nn.GELU, producer.block[2]),
        cast(nn.Conv3d, consumer.block[0]),
        classification=classification,
    )
    return consumer.block[2](consumer.block[1](projected))
