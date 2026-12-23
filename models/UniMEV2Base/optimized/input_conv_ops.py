from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from models.optimized import convolution
from . import execution_contract
from .attention import OP_NAMESPACE
from .pointwise_ops import CHANNELS

WEIGHT_SHAPE = (CHANNELS, 1, 3, 3, 3)


def first_input_fallback_reason(
    x: torch.Tensor, block: nn.Module, *, trusted: bool, training: bool
) -> str | None:
    if not trusted:
        return "not_trusted_paired_inference"
    if training or block.training:
        return "training"
    if torch.is_grad_enabled():
        return "grad_enabled"
    if block.use_main_reflect_gather:
        return "alternative_block_path"
    return convolution.input_fallback_reason(
        x, block, CHANNELS, execution_contract.plain_calls
    )


def _empty_output(padded: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(
        (4, CHANNELS, 96, 96, 96),
        (96**3 * CHANNELS, 1, 96**2 * CHANNELS, 96 * CHANNELS, CHANNELS),
        dtype=torch.bfloat16,
        device=padded.device,
    )


@torch.library.custom_op(
    f"{OP_NAMESPACE}::first_input_conv", mutates_args=(), device_types="cuda"
)
def _first_input_conv(padded: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not convolution.first_input_layout(padded, weight, WEIGHT_SHAPE):
        return F.conv3d(padded, weight).contiguous(memory_format=torch.channels_last_3d)
    from .input_conv_kernel import flatten27

    output = _empty_output(padded, weight)
    flatten27[(13824, 1, 1)](padded, weight, output, **convolution.FIRST_CONV_OPTIONS)
    return output


_first_input_conv.register_fake(_empty_output)


def try_first_input_convolution(
    x: torch.Tensor, block: nn.Module, *, trusted: bool, training: bool
) -> torch.Tensor | None:
    """
    Return the raw C1 convolution for the trusted path, or None for the complete original block.

    The native reflection expression and BF16 rounding remain upstream. Singleton stride views only describe the same storage
    and preserve offsets. Fresh reflection and FP32-to-BF16 conversions provide zero-offset operands; the opaque CUDA boundary
    checks that requirement before launch. Unsupported operand metadata uses native convolution without repadding. Only that
    fallback may canonicalize its output to the declared BF16 channels-last layout.
    """
    if (
        first_input_fallback_reason(x, block, trusted=trusted, training=training)
        is not None
    ):
        return None
    layers = cast(nn.Sequential, block.block)
    conv = cast(nn.Conv3d, layers[0])
    padded = F.pad(x, conv._reversed_padding_repeated_twice, mode=conv.padding_mode).to(
        torch.bfloat16
    )
    weight = conv.weight.to(torch.bfloat16)
    kernel_input = convolution.first_input_view(
        padded, convolution.INPUT_SHAPE, convolution.INPUT_STRIDE
    )
    kernel_weight = convolution.first_input_view(
        weight, WEIGHT_SHAPE, convolution.WEIGHT_STRIDE
    )
    if kernel_input is None or kernel_weight is None:
        return F.conv3d(
            padded,
            conv.weight,
            conv.bias,
            conv.stride,
            (0, 0, 0),
            conv.dilation,
            conv.groups,
        )
    return _first_input_conv(kernel_input, kernel_weight)
