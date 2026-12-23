# Copyright (c) 2024 by SageAttention team. Licensed under Apache-2.0; see ../LICENSE.
# Modified by UniME-V2 to register each model's local operators in a separate namespace.

from importlib import import_module
from typing import cast

import torch

from ._extension_types import SM89Extension

_qattn_sm89 = cast(SM89Extension, import_module(f"{__package__}._qattn_sm89"))

_OP_NAMESPACE = cast(str, __package__).replace(".", "_") + "_sm89"


@torch.library.custom_op(
    f"{_OP_NAMESPACE}::qk_int8_sv_f8_accum_f32_fuse_v_scale_attn",
    mutates_args=("output",),
    device_types="cuda",
)
def qk_int8_sv_f8_accum_f32_fuse_v_scale_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    tensor_layout: int,
    is_causal: int,
    qk_quant_gran: int,
    sm_scale: float,
    return_lse: int,
) -> torch.Tensor:
    return _qattn_sm89.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn(
        query,
        key,
        value,
        output,
        query_scale,
        key_scale,
        value_scale,
        tensor_layout,
        is_causal,
        qk_quant_gran,
        sm_scale,
        return_lse,
    )


@torch.library.custom_op(
    f"{_OP_NAMESPACE}::qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf",
    mutates_args=("output",),
    device_types="cuda",
)
def qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    tensor_layout: int,
    is_causal: int,
    qk_quant_gran: int,
    sm_scale: float,
    return_lse: int,
) -> torch.Tensor:
    return _qattn_sm89.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(
        query,
        key,
        value,
        output,
        query_scale,
        key_scale,
        value_scale,
        tensor_layout,
        is_causal,
        qk_quant_gran,
        sm_scale,
        return_lse,
    )


@torch.library.custom_op(
    f"{_OP_NAMESPACE}::qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf",
    mutates_args=("output",),
    device_types="cuda",
)
def qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    tensor_layout: int,
    is_causal: int,
    qk_quant_gran: int,
    sm_scale: float,
    return_lse: int,
) -> torch.Tensor:
    return _qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        query,
        key,
        value,
        output,
        query_scale,
        key_scale,
        value_scale,
        tensor_layout,
        is_causal,
        qk_quant_gran,
        sm_scale,
        return_lse,
    )


@qk_int8_sv_f8_accum_f32_fuse_v_scale_attn.register_fake
@qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.register_fake
@qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf.register_fake
def sm89_qk_with_key_value(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    tensor_layout: int,
    is_causal: int,
    qk_quant_gran: int,
    sm_scale: float,
    return_lse: int,
) -> torch.Tensor:
    batch = query.size(0)
    if tensor_layout == 0:
        heads, length = query.size(2), query.size(1)
    else:
        heads, length = query.size(1), query.size(2)
    if not return_lse:
        return torch.empty(0)
    return torch.empty((batch, heads, length), dtype=torch.float32, device=query.device)


@torch.library.custom_op(
    f"{_OP_NAMESPACE}::qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn",
    mutates_args=("output",),
    device_types="cuda",
)
def qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    value_mean: torch.Tensor,
    tensor_layout: int,
    is_causal: int,
    qk_quant_gran: int,
    sm_scale: float,
    return_lse: int,
) -> torch.Tensor:
    return _qattn_sm89.qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn(
        query,
        key,
        value,
        output,
        query_scale,
        key_scale,
        value_scale,
        value_mean,
        tensor_layout,
        is_causal,
        qk_quant_gran,
        sm_scale,
        return_lse,
    )


@qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn.register_fake
def sm89_qk_with_key_value_mean(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    value_mean: torch.Tensor,
    tensor_layout: int,
    is_causal: int,
    qk_quant_gran: int,
    sm_scale: float,
    return_lse: int,
) -> torch.Tensor:
    return sm89_qk_with_key_value(
        query,
        key,
        value,
        output,
        query_scale,
        key_scale,
        value_scale,
        tensor_layout,
        is_causal,
        qk_quant_gran,
        sm_scale,
        return_lse,
    )
