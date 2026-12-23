# Copyright (c) 2024 by SageAttention team. Licensed under Apache-2.0; see ../LICENSE.
# Modified by UniME-V2 to expose the vendored FP8 attention entry point.

from .core import sageattn_qk_int8_pv_fp8_cuda

__all__ = ["sageattn_qk_int8_pv_fp8_cuda"]
