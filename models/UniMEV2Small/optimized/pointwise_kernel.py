from typing import cast

import torch
import triton
import triton.language as tl

from models.optimized import convolution
from models.optimized.kernel_typing import Kernel
from .pointwise_ops import CHANNELS
from triton.language.extra.cuda import libdevice

BLOCK_K = 16
BLOCK_N = 16


@triton.jit
def _norm_gelu_pointwise(
    X,
    Mean,
    InverseStd,
    Weight,
    Output,
    SPATIAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    batch = tl.program_id(1)
    input_channel = tl.arange(0, K)
    output_channel = tl.program_id(2) * N + tl.arange(0, N)
    input_offset = batch * SPATIAL * C + position[:, None] * C + input_channel[None, :]
    input_valid = (position[:, None] < SPATIAL) & (input_channel[None, :] < C)
    values = tl.load(X + input_offset, input_valid, other=0).to(tl.float32)
    mean = tl.load(Mean + batch * C + input_channel, input_channel < C, other=0).to(
        tl.float32
    )
    inverse_std = tl.load(
        InverseStd + batch * C + input_channel, input_channel < C, other=0
    ).to(tl.float32)
    normalized = (values - mean[None, :]) * inverse_std[None, :]
    activated = (normalized * 0.5) * (
        libdevice.erf(normalized * 0.7071067811865476) + 1.0
    )
    operand = tl.where(input_valid, activated, 0.0).to(tl.bfloat16)
    weight_offset = output_channel[None, :] * C + input_channel[:, None]
    weights = tl.load(
        Weight + weight_offset,
        (input_channel[:, None] < C) & (output_channel[None, :] < C),
        other=0,
    )
    accumulator = tl.zeros((BLOCK_M, N), tl.float32)
    accumulator += tl.dot(operand, weights, allow_tf32=False)
    output_offset = (
        batch * SPATIAL * C + position[:, None] * C + output_channel[None, :]
    )
    tl.store(
        Output + output_offset,
        accumulator.to(tl.bfloat16),
        (position[:, None] < SPATIAL) & (output_channel[None, :] < C),
    )


def launch(
    x: torch.Tensor, mean: torch.Tensor, inverse_std: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    output = convolution.pointwise_output(x, mean, inverse_std, weight, CHANNELS)
    cast(Kernel, _norm_gelu_pointwise)[(3456, 4, triton.cdiv(CHANNELS, BLOCK_N))](
        x,
        mean,
        inverse_std,
        weight,
        output,
        884736,
        256,
        CHANNELS,
        BLOCK_K,
        BLOCK_N,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=True,
    )
    return output
