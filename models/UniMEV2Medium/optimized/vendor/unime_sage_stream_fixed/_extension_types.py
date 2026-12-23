# Copyright (c) 2024 by SageAttention team. Licensed under Apache-2.0; see ../LICENSE.

from typing import Protocol

import torch


class FusedExtension(Protocol):
    """Consumed functions declared in ../csrc/fused/fused.h."""

    def quant_per_block_int8_cuda(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        tensor_layout: int,
        /,
    ) -> None: ...

    def quant_per_block_int8_fuse_sub_mean_cuda(
        self,
        input: torch.Tensor,
        mean: torch.Tensor,
        output: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        tensor_layout: int,
        /,
    ) -> None: ...

    def quant_per_warp_int8_cuda(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        warp_block_size: int,
        tensor_layout: int,
        /,
    ) -> None: ...

    def transpose_pad_permute_cuda(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        tensor_layout: int,
        /,
    ) -> None: ...

    def scale_fuse_quant_cuda(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        scale: torch.Tensor,
        num_tokens: int,
        scale_max: float,
        tensor_layout: int,
        /,
    ) -> None: ...

    def mean_scale_fuse_quant_cuda(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        mean: torch.Tensor,
        scale: torch.Tensor,
        num_tokens: int,
        scale_max: float,
        tensor_layout: int,
        /,
    ) -> None: ...


class SM89Extension(Protocol):
    """Consumed functions declared in ../csrc/qattn/attn_cuda_sm89.h."""

    def qk_int8_sv_f8_accum_f32_fuse_v_scale_attn(
        self,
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
        /,
    ) -> torch.Tensor: ...

    def qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn(
        self,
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
        /,
    ) -> torch.Tensor: ...

    def qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(
        self,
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
        /,
    ) -> torch.Tensor: ...

    def qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        self,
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
        /,
    ) -> torch.Tensor: ...
