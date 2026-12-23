# Copyright (c) 2024 by SageAttention team. Licensed under Apache-2.0; see ../LICENSE.
# Modified by UniME-V2 for local FP8 kernels, input validation and scoped CUDA device selection.

from typing import Literal, Optional, cast, overload
import warnings

import torch

from . import sm89_compile, quant
from .triton import quant_per_thread


@overload
def sageattn_qk_int8_pv_fp8_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp16",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def sageattn_qk_int8_pv_fp8_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp16",
    smooth_k: bool = True,
    smooth_v: bool = False,
    *,
    return_lse: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def sageattn_qk_int8_pv_fp8_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str,
    is_causal: bool,
    qk_quant_gran: str,
    sm_scale: Optional[float],
    pv_accum_dtype: str,
    smooth_k: bool,
    smooth_v: bool,
    return_lse: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def sageattn_qk_int8_pv_fp8_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp16",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def sageattn_qk_int8_pv_fp8_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp16",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluate INT8 query/key and FP8 probability/value attention on the current CUDA stream.

    Args:
        q (torch.Tensor): FP16/BF16 CUDA queries, (B, Hq, Nq, D) for HND or (B, Nq, Hq, D) for NHD
        k (torch.Tensor): matching keys, (B, Hkv, Nk, D) for HND or (B, Nk, Hkv, D) for NHD
        v (torch.Tensor): values with the key shape, dtype, and device
        tensor_layout (str): HND or NHD axis order
        is_causal (bool): apply a causal attention mask when query and key lengths match
        qk_quant_gran (str): per_warp CUDA quantization or per_thread Triton quantization
        sm_scale (float | None): softmax scale; None uses the unpadded head width to compute D**-0.5
        pv_accum_dtype (str): fp32, fp32+fp32, or fp32+fp16 accumulation
        smooth_k (bool): subtract the mean key before quantization
        smooth_v (bool): subtract the value mean with fp32 accumulation; ignored by the buffered modes
        return_lse (bool): also return FP32 log-sum-exp values shaped (B, Hq, Nq)

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]: output with the query shape and dtype, optionally followed by FP32
            log-sum-exp values. Head channels are padded to 64 or 128 for the kernel and trimmed on return.

    Raises:
        RuntimeError: if inputs are on different devices or outside CUDA.
        TypeError: if the input dtypes differ or are outside FP16/BF16.
        ValueError: if the layout, dimensions, head strides or quantization options are unsupported.
    """

    if not q.is_cuda or q.device != k.device or q.device != v.device:
        raise RuntimeError("Q, K and V must be on the same CUDA device")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
    ):
        raise TypeError("Q, K and V must have matching FP16 or BF16 dtypes")
    layout_id, head_axis, sequence_axis = quant.layout_axes(tensor_layout)
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError(
            "Expected four-dimensional Q, K and V with matching K and V shapes"
        )
    if q.numel() == 0 or k.numel() == 0:
        raise ValueError("Attention dimensions must be positive")
    if q.size(0) != k.size(0) or q.size(-1) != k.size(-1):
        raise ValueError("Q and K must have the same batch size and head width")
    if q.size(head_axis) % k.size(head_axis):
        raise ValueError("The query head count must be divisible by the key head count")
    head_dim = q.size(-1)
    if head_dim > 128:
        raise ValueError(f"Unsupported head_dim: {head_dim}")
    padded_dim = 64 if head_dim <= 64 else 128
    if head_dim == padded_dim and any(x.stride(-1) != 1 for x in (q, k, v)):
        raise ValueError("The last dimension of Q, K and V must be contiguous")

    if qk_quant_gran == "per_warp":
        granularity, quantize = 2, quant.per_warp_int8
    elif qk_quant_gran == "per_thread":
        granularity, quantize = 3, quant_per_thread.per_thread_int8
    else:
        raise ValueError(
            f"Unsupported query/key quantization granularity: {qk_quant_gran}"
        )

    quant_v_scale_max = 448.0
    if pv_accum_dtype == "fp32+fp16":
        quant_v_scale_max = 2.25
        attention = sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf
    elif pv_accum_dtype == "fp32+fp32":
        attention = sm89_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf
    elif pv_accum_dtype == "fp32":
        attention = sm89_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn
    else:
        raise ValueError(
            f"Unsupported probability/value accumulation dtype: {pv_accum_dtype}"
        )
    if sm_scale is None:
        sm_scale = cast(float, head_dim**-0.5)

    with torch.cuda.device(q.device):
        if head_dim != padded_dim:
            padding = (0, padded_dim - head_dim)
            q = torch.nn.functional.pad(q, padding)
            k = torch.nn.functional.pad(k, padding)
            v = torch.nn.functional.pad(v, padding)

        km = k.mean(dim=sequence_axis, keepdim=True) if smooth_k else None
        q_int8, q_scale, k_int8, k_scale = quantize(
            q, k, km, tensor_layout=tensor_layout
        )

        o = torch.empty(q.size(), dtype=q.dtype, device=q.device)
        if smooth_v and pv_accum_dtype != "fp32":
            warnings.warn(
                f"pv_accum_dtype is '{pv_accum_dtype}', smooth_v will be ignored."
            )
            smooth_v = False

        v_fp8, v_scale, vm = quant.per_channel_fp8(
            v,
            tensor_layout=tensor_layout,
            scale_max=quant_v_scale_max,
            smooth_v=smooth_v,
        )

        # Only the unbuffered kernel with value smoothing takes an extra tensor before the scalar options.
        tensors = (q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale)
        options = (layout_id, int(is_causal), granularity, sm_scale, int(return_lse))
        lse: torch.Tensor
        if vm is not None:
            lse = sm89_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn(
                *tensors, vm, *options
            )
        else:
            lse = attention(*tensors, *options)

        o = o[..., :head_dim]
        if not return_lse:
            return o

        # The CUDA softmax uses base two. Restore the contribution of the subtracted key mean.
        lse = lse / 1.44269504
        if km is not None:
            queries_per_key = q.size(head_axis) // k.size(head_axis)
            if queries_per_key > 1:
                km = torch.repeat_interleave(km, queries_per_key, dim=head_axis)
            query = q.transpose(1, head_axis)
            mean = km.transpose(1, head_axis)
            correction = torch.matmul(query, mean.transpose(2, 3)).squeeze(-1).float()
            lse = lse + correction * sm_scale
        return o, lse
