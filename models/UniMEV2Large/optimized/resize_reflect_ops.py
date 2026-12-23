import torch
from torch import nn
from torch.nn import functional as F

from models.optimized import convolution, resize
from . import blocks, execution_contract, resize_ops
from .pointwise_ops import CHANNELS


@torch.library.custom_op(
    f"{resize_ops.OP_NAMESPACE}::resize2x_reflect_bf16",
    mutates_args=(),
    device_types="cuda",
)
def _resize2x_reflect_bf16_op(
    x: torch.Tensor, identifier: int, stage: int
) -> torch.Tensor:
    from .resize_reflect_kernels import run_resize2x_reflect_bf16

    output = resize.empty_reflected_output(x, identifier, stage)
    resize.validate_halo(output, 2 * CHANNELS)
    output = run_resize2x_reflect_bf16(x, output)
    resize_ops._record(x, output, "triton_resize2x_reflect_bf16", "", identifier, stage)
    return output


_resize2x_reflect_bf16_op.register_fake(resize.empty_reflected_output)


@torch.library.custom_op(
    f"{resize_ops.OP_NAMESPACE}::resize2x_reflect_early_bf16",
    mutates_args=(),
    device_types="cuda",
)
def _resize2x_reflect_early_bf16_op(
    x: torch.Tensor, identifier: int, stage: int
) -> torch.Tensor:
    from .resize_reflect_kernels import run_resize2x_reflect_bf16

    output = run_resize2x_reflect_bf16(
        x, resize.empty_reflected_output(x, identifier, stage)
    )
    resize_ops._record(x, output, "triton_resize2x_reflect_bf16", "", identifier, stage)
    return output


_resize2x_reflect_early_bf16_op.register_fake(resize.empty_reflected_output)


def resize_for_convolution(
    x: torch.Tensor,
    upsample: nn.Module,
    up_block: blocks.ConvBlock,
    diagnostics: resize_ops.ResizeDiagnostics,
    *,
    selected: bool,
    fuse_reflection: bool,
    training: bool,
    stage: int,
) -> tuple[torch.Tensor, nn.Conv3d | None]:
    """Return the resized input and, only for a complete reflection halo, the convolution to run without padding."""
    if (
        training
        or not selected
        or not convolution.original_resize_geometry(upsample)
        or not execution_contract.plain_call_contract(upsample)
        or type(up_block) is not blocks.ConvBlock
        or up_block.use_main_reflect_gather
        or type(up_block.block) is not nn.Sequential
        or len(up_block.block) != 3
    ):
        return upsample(x), None

    layers = convolution.convolution_layers(up_block.block)
    if layers is None or not execution_contract.plain_calls(
        up_block, up_block.block, *layers
    ):
        return upsample(x), None
    conv = layers[0]
    depth, height, width = x.shape[2:]
    size = (2 * depth, 2 * height, 2 * width)
    reason = resize.resize_fallback_reason(x, size, conv)
    if reason is None:
        # The halo kernel reflects coordinates into the 2x grid before interpolation.
        # Both fused paths round once to BF16 at the input of the following Conv3d.
        if fuse_reflection and resize.supports_reflection(x, conv, stage, CHANNELS):
            operation = (
                _resize2x_reflect_bf16_op
                if stage == 2
                else _resize2x_reflect_early_bf16_op
            )
            return operation(x, diagnostics.identifier, stage), conv
        channels_last = conv.weight.is_contiguous(memory_format=torch.channels_last_3d)
        return resize_ops._resize2x_bf16_op(
            x, channels_last, diagnostics.identifier, stage
        ), None
    if (
        reason == "requires_backward"
        or x.dtype == torch.float16
        or (
            x.device.type == "cuda"
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16
        )
    ):
        return F.interpolate(x, size=size, mode="trilinear", align_corners=True), None
    return resize_ops._native_resize_op(
        x, list(size), reason, diagnostics.identifier, stage
    ), None
