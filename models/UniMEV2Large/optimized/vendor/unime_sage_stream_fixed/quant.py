# Copyright (c) 2024 by SageAttention team. Licensed under Apache-2.0; see ../LICENSE.
# Modified by UniME-V2 to retain the FP8 quantizers and allocate value means only when requested.

from importlib import import_module
from typing import Optional, cast

import torch

from ._extension_types import FusedExtension

_fused = cast(FusedExtension, import_module(f"{__package__}._fused"))


def layout_axes(tensor_layout: str) -> tuple[int, int, int]:
    """Return the CUDA layout code, head axis and token axis for batched inputs."""
    if tensor_layout == "HND":
        return 1, 1, 2
    if tensor_layout == "NHD":
        return 0, 2, 1
    raise ValueError(f"Unknown tensor layout: {tensor_layout}")


def per_warp_int8(
    q: torch.Tensor,
    k: torch.Tensor,
    km: Optional[torch.Tensor] = None,
    BLKQ: int = 128,
    WARPQ: int = 32,
    BLKK: int = 64,
    tensor_layout: str = "HND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize queries per warp and keys per block using current-stream CUDA kernels.

    Args:
        q (torch.Tensor): FP16/BF16 queries, (B, Hq, Nq, D) for HND or (B, Nq, Hq, D) for NHD
        k (torch.Tensor): matching keys, with Hkv heads and Nk sequence positions
        km (torch.Tensor | None): key mean with a singleton sequence axis; None skips mean subtraction
        BLKQ (int): query block length, 64 or 128
        WARPQ (int): query quantization group length, 16 or 32
        BLKK (int): key quantization group length, 64 or 128
        tensor_layout (str): HND or NHD axis order

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: INT8 queries, FP32 query scales shaped (B, Hq,
            ceil(Nq/BLKQ)*(BLKQ/WARPQ)), INT8 keys, and FP32 key scales shaped (B, Hkv, ceil(Nk/BLKK)).
    """

    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)

    layout_id, _, sequence_axis = layout_axes(tensor_layout)
    if tensor_layout == "HND":
        b, h_qo, qo_len, _ = q.shape
        _, h_kv, kv_len, _ = k.shape
    else:
        b, qo_len, h_qo, _ = q.shape
        _, kv_len, h_kv, _ = k.shape

    q_scale = torch.empty(
        (b, h_qo, ((qo_len + BLKQ - 1) // BLKQ) * (BLKQ // WARPQ)),
        device=q.device,
        dtype=torch.float32,
    )
    k_scale = torch.empty(
        (b, h_kv, (kv_len + BLKK - 1) // BLKK), device=q.device, dtype=torch.float32
    )

    _fused.quant_per_warp_int8_cuda(q, q_int8, q_scale, BLKQ, WARPQ, layout_id)

    if km is not None:
        km = km.squeeze(sequence_axis)
        _fused.quant_per_block_int8_fuse_sub_mean_cuda(
            k, km, k_int8, k_scale, BLKK, layout_id
        )
    else:
        _fused.quant_per_block_int8_cuda(k, k_int8, k_scale, BLKK, layout_id)

    return q_int8, q_scale, k_int8, k_scale


def per_channel_fp8(
    v: torch.Tensor,
    tensor_layout: str = "HND",
    scale_max: float = 448.0,
    smooth_v: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Transpose and pad values for per-channel FP8 quantization.

    Args:
        v (torch.Tensor): FP16/BF16 values, (B, Hkv, Nk, D) for HND or (B, Nk, Hkv, D) for NHD
        tensor_layout (str): HND or NHD axis order
        scale_max (float): quantization range, normally 448.0; buffered FP16 accumulation uses 2.25
        smooth_v (bool): subtract the sequence mean before quantization

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: E4M3 values shaped (B, Hkv, D, ceil(Nk/64)*64) for HND or (B, D,
            Hkv, ceil(Nk/64)*64) for NHD, FP32 scales (B, Hkv, D), and optional FP32 means (B, Hkv, D).
    """

    layout_id, head_axis, sequence_axis = layout_axes(tensor_layout)
    b, _, _, head_dim = v.shape
    h_kv = v.size(head_axis)
    kv_len = v.size(sequence_axis)
    # The kernel swaps tokens with head channels and pads the new last axis.
    transposed_shape = list(v.shape)
    transposed_shape[sequence_axis] = head_dim
    transposed_shape[-1] = (kv_len + 63) // 64 * 64
    v_transposed_permuted = torch.empty(
        transposed_shape, dtype=v.dtype, device=v.device
    )
    _fused.transpose_pad_permute_cuda(v, v_transposed_permuted, layout_id)

    v_fp8 = torch.empty(
        v_transposed_permuted.shape, dtype=torch.float8_e4m3fn, device=v.device
    )

    v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
    if smooth_v:
        vm = torch.empty_like(v_scale)
        _fused.mean_scale_fuse_quant_cuda(
            v_transposed_permuted, v_fp8, vm, v_scale, kv_len, scale_max, layout_id
        )
        return v_fp8, v_scale, vm
    _fused.scale_fuse_quant_cuda(
        v_transposed_permuted, v_fp8, v_scale, kv_len, scale_max, layout_id
    )
    return v_fp8, v_scale, None
