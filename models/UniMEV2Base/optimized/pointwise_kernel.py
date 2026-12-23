from typing import cast

import torch
import triton
import triton.language as tl

from models.optimized import convolution
from models.optimized.kernel_typing import Kernel
from .pointwise_ops import CHANNELS
from triton.language.extra.cuda import libdevice


@triton.jit
def _norm_gelu_pointwise(
    X,
    Mean,
    InverseStd,
    Weight,
    Output,
    SPATIAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    batch = tl.program_id(1)
    channel = tl.arange(0, 16)
    input_offset = batch * SPATIAL * 16 + position[:, None] * 16 + channel[None, :]
    values = tl.load(X + input_offset, position[:, None] < SPATIAL, other=0).to(
        tl.float32
    )
    mean = tl.load(Mean + batch * 16 + channel).to(tl.float32)
    inverse_std = tl.load(InverseStd + batch * 16 + channel).to(tl.float32)
    normalized = (values - mean[None, :]) * inverse_std[None, :]
    activated = (normalized * 0.5) * (
        libdevice.erf(normalized * 0.7071067811865476) + 1.0
    )
    # Round the activated operand to BF16 before the pointwise dot.
    operand = activated.to(tl.bfloat16)
    weights = tl.load(Weight + channel[:, None] + channel[None, :] * 16)
    accumulator = tl.zeros((BLOCK_M, 16), tl.float32)
    accumulator += tl.dot(operand, weights, allow_tf32=False)
    output_offset = batch * SPATIAL * 16 + position[:, None] * 16 + channel[None, :]
    tl.store(
        Output + output_offset, accumulator.to(tl.bfloat16), position[:, None] < SPATIAL
    )


def launch(
    x: torch.Tensor, mean: torch.Tensor, inverse_std: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Launch only the fixed real B4/96-cube site on the current stream; no statistics or parameters are cached."""
    output = convolution.pointwise_output(x, mean, inverse_std, weight, CHANNELS)
    cast(Kernel, _norm_gelu_pointwise)[(3456, 4)](
        x,
        mean,
        inverse_std,
        weight,
        output,
        884736,
        256,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=True,
    )
    return output
