# Copyright (c) 2024 by SageAttention team. Licensed under Apache-2.0; see ../../LICENSE.
# Modified by UniME-V2 for local quantization, validated launch dimensions and zero-filled masked lanes.

from collections.abc import Callable
from typing import Protocol, cast

import torch
import triton
import triton.language as tl


# A reduction without return_indices produces one tensor.
_tensor_max = cast(Callable[[tl.tensor], tl.tensor], tl.max)


class _Int8QuantizationLaunch(Protocol):
    """Describe the Python launch arguments before Triton specializes constexpr parameters."""

    def __call__(
        self,
        Input: torch.Tensor,
        Output: torch.Tensor,
        Scale: torch.Tensor,
        L: int,
        stride_iz: int,
        stride_ih: int,
        stride_in: int,
        stride_oz: int,
        stride_oh: int,
        stride_on: int,
        stride_sz: int,
        stride_sh: int,
        *,
        C: int,
        BLK: int,
    ) -> object: ...


@triton.jit
def quant_query_per_thread_int8_kernel(
    Input,
    Output,
    Scale,
    L,
    stride_iz,
    stride_ih,
    stride_in,
    stride_oz,
    stride_oh,
    stride_on,
    stride_sz,
    stride_sh,
    C: tl.constexpr,
    BLK: tl.constexpr,
):
    off_blk = tl.program_id(0) // 8
    off_tld = tl.program_id(0) % 8
    off_h = tl.program_id(1)
    off_b = tl.program_id(2)

    offs_n = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld
    offs_k = tl.arange(0, C)

    input_ptrs = (
        Input
        + off_b * stride_iz
        + off_h * stride_ih
        + offs_n[:, None] * stride_in
        + offs_k[None, :]
    )
    output_ptrs = (
        Output
        + off_b * stride_oz
        + off_h * stride_oh
        + offs_n[:, None] * stride_on
        + offs_k[None, :]
    )
    scale_ptrs = Scale + off_b * stride_sz + off_h * stride_sh + off_blk * 8 + off_tld

    x = tl.load(input_ptrs, mask=offs_n[:, None] < L, other=0.0)
    x = x.to(tl.float32)
    scale = _tensor_max(tl.abs(x)) / 127.0 + 0.0000001
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    x_int8 = x_int8.to(tl.int8)
    tl.store(output_ptrs, x_int8, mask=offs_n[:, None] < L)
    tl.store(scale_ptrs, scale)


@triton.jit
def quant_key_per_thread_int8_kernel(
    Input,
    Output,
    Scale,
    L,
    stride_iz,
    stride_ih,
    stride_in,
    stride_oz,
    stride_oh,
    stride_on,
    stride_sz,
    stride_sh,
    C: tl.constexpr,
    BLK: tl.constexpr,
):
    off_blk = tl.program_id(0) // 4
    off_tld = tl.program_id(0) % 4
    off_h = tl.program_id(1)
    off_b = tl.program_id(2)

    offs_n0 = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2
    offs_n1 = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2 + 1
    offs_k = tl.arange(0, C)

    input_ptrs0 = (
        Input
        + off_b * stride_iz
        + off_h * stride_ih
        + offs_n0[:, None] * stride_in
        + offs_k[None, :]
    )
    input_ptrs1 = (
        Input
        + off_b * stride_iz
        + off_h * stride_ih
        + offs_n1[:, None] * stride_in
        + offs_k[None, :]
    )
    output_ptrs0 = (
        Output
        + off_b * stride_oz
        + off_h * stride_oh
        + offs_n0[:, None] * stride_on
        + offs_k[None, :]
    )
    output_ptrs1 = (
        Output
        + off_b * stride_oz
        + off_h * stride_oh
        + offs_n1[:, None] * stride_on
        + offs_k[None, :]
    )
    scale_ptrs = Scale + off_b * stride_sz + off_h * stride_sh + off_blk * 4 + off_tld

    x0 = tl.load(input_ptrs0, mask=offs_n0[:, None] < L, other=0.0)
    x1 = tl.load(input_ptrs1, mask=offs_n1[:, None] < L, other=0.0)
    x0 = x0.to(tl.float32)
    x1 = x1.to(tl.float32)
    scale = max(_tensor_max(tl.abs(x0)), _tensor_max(tl.abs(x1))) / 127.0 + 0.0000001
    x0_int8 = x0 / scale
    x1_int8 = x1 / scale
    x0_int8 += 0.5 * tl.where(x0_int8 >= 0, 1, -1)
    x1_int8 += 0.5 * tl.where(x1_int8 >= 0, 1, -1)
    x0_int8 = x0_int8.to(tl.int8)
    x1_int8 = x1_int8.to(tl.int8)
    tl.store(output_ptrs0, x0_int8, mask=offs_n0[:, None] < L)
    tl.store(output_ptrs1, x1_int8, mask=offs_n1[:, None] < L)
    tl.store(scale_ptrs, scale)


@triton.jit
def quant_query_per_thread_int4_kernel(
    Input,
    Output,
    Scale,
    L,
    stride_iz,
    stride_ih,
    stride_in,
    stride_oz,
    stride_oh,
    stride_on,
    stride_sz,
    stride_sh,
    C: tl.constexpr,
    BLK: tl.constexpr,
):
    off_blk = tl.program_id(0) // 8
    off_tld = tl.program_id(0) % 8
    off_h = tl.program_id(1)
    off_b = tl.program_id(2)

    offs_n = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld
    offs_k = tl.arange(0, C)

    input_ptrs = (
        Input
        + off_b * stride_iz
        + off_h * stride_ih
        + offs_n[:, None] * stride_in
        + offs_k[None, :]
    )
    output_ptrs = (
        Output
        + off_b * stride_oz
        + off_h * stride_oh
        + offs_n[:, None] * stride_on
        + offs_k[None, :]
    )
    scale_ptrs = Scale + off_b * stride_sz + off_h * stride_sh + off_blk * 8 + off_tld

    x = tl.load(input_ptrs, mask=offs_n[:, None] < L, other=0.0)
    x = x.to(tl.float32)
    scale = _tensor_max(tl.abs(x)) / 7.0 + 0.0000001
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    x_int8 = x_int8.to(tl.int8)
    tl.store(output_ptrs, x_int8, mask=offs_n[:, None] < L)
    tl.store(scale_ptrs, scale)


@triton.jit
def quant_key_per_thread_int4_kernel(
    Input,
    Output,
    Scale,
    L,
    stride_iz,
    stride_ih,
    stride_in,
    stride_oz,
    stride_oh,
    stride_on,
    stride_sz,
    stride_sh,
    C: tl.constexpr,
    BLK: tl.constexpr,
):
    off_blk = tl.program_id(0) // 4
    off_tld = tl.program_id(0) % 4
    off_h = tl.program_id(1)
    off_b = tl.program_id(2)

    offs_n = (
        off_blk * BLK
        + tl.cat(tl.arange(0, BLK // 8) * 8, tl.arange(0, BLK // 8) * 8 + 1, True)
        + off_tld * 2
    )
    offs_k = tl.arange(0, C)

    input_ptrs = (
        Input
        + off_b * stride_iz
        + off_h * stride_ih
        + offs_n[:, None] * stride_in
        + offs_k[None, :]
    )
    output_ptrs = (
        Output
        + off_b * stride_oz
        + off_h * stride_oh
        + offs_n[:, None] * stride_on
        + offs_k[None, :]
    )
    scale_ptrs = Scale + off_b * stride_sz + off_h * stride_sh + off_blk * 4 + off_tld

    x = tl.load(input_ptrs, mask=offs_n[:, None] < L, other=0.0)
    x = x.to(tl.float32)
    scale = _tensor_max(tl.abs(x)) / 7.0 + 0.0000001
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    x_int8 = x_int8.to(tl.int8)
    tl.store(output_ptrs, x_int8, mask=offs_n[:, None] < L)
    tl.store(scale_ptrs, scale)


def per_thread_int8(
    q: torch.Tensor,
    k: torch.Tensor,
    km: torch.Tensor | None = None,
    BLKQ: int = 128,
    WARPQ: int = 32,
    BLKK: int = 64,
    WARPK: int = 64,
    tensor_layout: str = "HND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize query and key thread groups to INT8 with Triton.

    Args:
        q (torch.Tensor): FP16/BF16 queries shaped (B, Hq, Nq, D) for HND or (B, Nq, Hq, D) for NHD
        k (torch.Tensor): matching keys, with Hkv heads and Nk sequence positions
        km (torch.Tensor | None): broadcastable key mean to subtract before quantization
        BLKQ (int): query block length
        WARPQ (int): query warp length
        BLKK (int): key block length
        WARPK (int): key warp length
        tensor_layout (str): HND or NHD axis order

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: INT8 queries, FP32 query scales, INT8 keys,
            and FP32 key scales. Scale shapes are (B, Hq, ceil(Nq/BLKQ)*(BLKQ/WARPQ)*8) and
            (B, Hkv, ceil(Nk/BLKK)*(BLKK/WARPK)*4).
    """
    if km is not None:
        k = k - km
    # Direct quantizer calls also share batch and channel launch dimensions across both grids.
    if q.ndim != 4 or k.ndim != 4 or q.size(0) != k.size(0) or q.size(-1) != k.size(-1):
        raise ValueError(
            "Expected four-dimensional Q and K with the same batch size and head width"
        )
    if q.device != k.device or q.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("Q and K need the same device and contiguous head channels")

    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)

    if tensor_layout == "HND":
        head_axis, sequence_axis = 1, 2
    elif tensor_layout == "NHD":
        head_axis, sequence_axis = 2, 1
    else:
        raise ValueError(f"Unknown tensor layout: {tensor_layout}")

    b, head_dim = q.size(0), q.size(-1)
    h_qo, qo_len = q.size(head_axis), q.size(sequence_axis)
    h_kv, kv_len = k.size(head_axis), k.size(sequence_axis)
    q_scale = torch.empty(
        (b, h_qo, (qo_len + BLKQ - 1) // BLKQ * (BLKQ // WARPQ) * 8),
        device=q.device,
        dtype=torch.float32,
    )
    k_scale = torch.empty(
        (b, h_kv, (kv_len + BLKK - 1) // BLKK * (BLKK // WARPK) * 4),
        device=q.device,
        dtype=torch.float32,
    )

    grid = (q_scale.size(2), h_qo, b)
    query_launch = cast(
        _Int8QuantizationLaunch, quant_query_per_thread_int8_kernel[grid]
    )
    query_launch(
        q,
        q_int8,
        q_scale,
        qo_len,
        q.stride(0),
        q.stride(head_axis),
        q.stride(sequence_axis),
        q_int8.stride(0),
        q_int8.stride(head_axis),
        q_int8.stride(sequence_axis),
        q_scale.stride(0),
        q_scale.stride(1),
        C=head_dim,
        BLK=WARPQ,
    )

    grid = (k_scale.size(2), h_kv, b)
    key_launch = cast(_Int8QuantizationLaunch, quant_key_per_thread_int8_kernel[grid])
    key_launch(
        k,
        k_int8,
        k_scale,
        kv_len,
        k.stride(0),
        k.stride(head_axis),
        k.stride(sequence_axis),
        k_int8.stride(0),
        k_int8.stride(head_axis),
        k_int8.stride(sequence_axis),
        k_scale.stride(0),
        k_scale.stride(1),
        C=head_dim,
        BLK=WARPK,
    )

    return q_int8, q_scale, k_int8, k_scale
