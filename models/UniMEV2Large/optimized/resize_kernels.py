from typing import cast

import torch
import triton
import triton.language as tl

from models.optimized.kernel_typing import Kernel


@triton.jit
def _coordinates(position, input_size: tl.constexpr):
    # CUDA UpSample.cuh computes the scale in FP32 before multiplying the output index.
    scale = tl.div_rn(
        tl.full((), input_size - 1, tl.float32),
        tl.full((), 2 * input_size - 1, tl.float32),
    )
    source = scale * position.to(tl.float32)
    lower = source.to(tl.int32)
    upper = tl.minimum(lower + 1, input_size - 1)
    high_weight = source - lower.to(tl.float32)
    return lower, upper, 1.0 - high_weight, high_weight


@triton.jit
def _resize2x_bf16_kernel(
    X,
    Y,
    C: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    CHANNELS_LAST: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    channels = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    positions = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    batch = tl.program_id(2)
    spatial: tl.constexpr = 8 * D * H * W
    valid = (channels[:, None] < C) & (positions[None, :] < spatial)
    out_z = positions // (4 * H * W)
    out_y = positions // (2 * W) % (2 * H)
    out_x = positions % (2 * W)
    z0, z1, wz0, wz1 = _coordinates(out_z, D)
    y0, y1, wy0, wy1 = _coordinates(out_y, H)
    x0, x1, wx0, wx1 = _coordinates(out_x, W)
    base = batch.to(tl.int64) * S0 + channels[:, None].to(tl.int64) * S1
    z0, z1 = z0.to(tl.int64) * S2, z1.to(tl.int64) * S2
    y0, y1 = y0.to(tl.int64) * S3, y1.to(tl.int64) * S3
    x0, x1 = x0.to(tl.int64) * S4, x1.to(tl.int64) * S4
    v000 = tl.load(X + base + (z0 + y0 + x0)[None, :], valid, 0).to(tl.float32)
    v001 = tl.load(X + base + (z0 + y0 + x1)[None, :], valid, 0).to(tl.float32)
    v010 = tl.load(X + base + (z0 + y1 + x0)[None, :], valid, 0).to(tl.float32)
    v011 = tl.load(X + base + (z0 + y1 + x1)[None, :], valid, 0).to(tl.float32)
    v100 = tl.load(X + base + (z1 + y0 + x0)[None, :], valid, 0).to(tl.float32)
    v101 = tl.load(X + base + (z1 + y0 + x1)[None, :], valid, 0).to(tl.float32)
    v110 = tl.load(X + base + (z1 + y1 + x0)[None, :], valid, 0).to(tl.float32)
    v111 = tl.load(X + base + (z1 + y1 + x1)[None, :], valid, 0).to(tl.float32)

    # Preserve CUDA's nested weighted sums in W, H, D order. A lerp rewrite changes FP32 rounding and overflow.
    a00 = wx0[None, :] * v000 + wx1[None, :] * v001
    a01 = wx0[None, :] * v010 + wx1[None, :] * v011
    a10 = wx0[None, :] * v100 + wx1[None, :] * v101
    a11 = wx0[None, :] * v110 + wx1[None, :] * v111
    a0 = wy0[None, :] * a00 + wy1[None, :] * a01
    a1 = wy0[None, :] * a10 + wy1[None, :] * a11
    value = wz0[None, :] * a0 + wz1[None, :] * a1
    # Reflection padding only copies values; this is the immediate Conv3d's original BF16 rounding boundary.
    rounded = value.to(tl.bfloat16)
    if CHANNELS_LAST:
        offset = (
            batch.to(tl.int64) * C * spatial
            + positions[None, :].to(tl.int64) * C
            + channels[:, None]
        )
    else:
        offset = (batch.to(tl.int64) * C + channels[:, None]) * spatial + positions[
            None, :
        ]
    tl.store(Y + offset, rounded, valid)


def run_resize2x_bf16(
    x: torch.Tensor, output: torch.Tensor, *, channels_last: bool
) -> torch.Tensor:
    """
    Submit the FP32 arithmetic kernel into a fully written BF16 output allocation.

    Args:
        x (torch.Tensor): supported BF16/FP32 CUDA producer tensor shaped (B, C, D, H, W)
        output (torch.Tensor): fresh BF16 output with the selected contiguous or channels-last strides
        channels_last (bool): use contiguous NDHWC storage when the immediate Conv3d weight uses that format

    Returns:
        torch.Tensor: the provided output after asynchronous kernel submission; no correctness check or synchronization
    """
    batch, channels, depth, height, width = x.shape
    spatial = 8 * depth * height * width
    block_c, block_p = 16, 128
    cast(Kernel, _resize2x_bf16_kernel)[
        (triton.cdiv(spatial, block_p), triton.cdiv(channels, block_c), batch)
    ](
        x,
        output,
        channels,
        depth,
        height,
        width,
        *x.stride(),
        channels_last,
        block_c,
        block_p,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return output
