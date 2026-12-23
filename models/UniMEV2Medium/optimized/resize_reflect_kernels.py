from typing import cast

import torch
import triton
import triton.language as tl

from models.optimized.kernel_typing import Kernel

from .resize_kernels import _coordinates


@triton.jit
def _resize2x_reflect_bf16_kernel(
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
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    channels = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    positions = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    batch = tl.program_id(2)
    out_d: tl.constexpr = 2 * D + 2
    out_h: tl.constexpr = 2 * H + 2
    out_w: tl.constexpr = 2 * W + 2
    spatial: tl.constexpr = out_d * out_h * out_w
    valid = (channels[:, None] < C) & (positions[None, :] < spatial)
    out_z = positions // (out_h * out_w)
    out_y = positions // out_w % out_h
    out_x = positions % out_w
    # Reflect padded positions into the original 2x grid; interpolation never uses the larger padded size.
    out_z = 2 * D - 1 - tl.abs(2 * D - 1 - tl.abs(out_z - 1))
    out_y = 2 * H - 1 - tl.abs(2 * H - 1 - tl.abs(out_y - 1))
    out_x = 2 * W - 1 - tl.abs(2 * W - 1 - tl.abs(out_x - 1))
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

    # Accumulate interpolation in W/H/D order and round once at the BF16 store.
    a00 = wx0[None, :] * v000 + wx1[None, :] * v001
    a01 = wx0[None, :] * v010 + wx1[None, :] * v011
    a10 = wx0[None, :] * v100 + wx1[None, :] * v101
    a11 = wx0[None, :] * v110 + wx1[None, :] * v111
    a0 = wy0[None, :] * a00 + wy1[None, :] * a01
    a1 = wy0[None, :] * a10 + wy1[None, :] * a11
    value = wz0[None, :] * a0 + wz1[None, :] * a1
    rounded = value.to(tl.bfloat16)
    offset = (
        batch.to(tl.int64) * C * spatial
        + positions[None, :].to(tl.int64) * C
        + channels[:, None]
    )
    tl.store(Y + offset, rounded, valid)


def run_resize2x_reflect_bf16(x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Write a complete BF16 channels-last halo using a 16×128 tile and four warps."""
    batch, channels, depth, height, width = x.shape
    spatial = (2 * depth + 2) * (2 * height + 2) * (2 * width + 2)
    block_c, block_p = 16, 128
    cast(Kernel, _resize2x_reflect_bf16_kernel)[
        (triton.cdiv(spatial, block_p), triton.cdiv(channels, block_c), batch)
    ](
        x,
        output,
        channels,
        depth,
        height,
        width,
        *x.stride(),
        block_c,
        block_p,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return output
