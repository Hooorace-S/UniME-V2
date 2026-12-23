from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from types import ModuleType
from typing import Any

import torch
from torch.nn import functional as F

DEFAULT_ATTENTION_BACKEND = "sdpa"
ATTENTION_BACKENDS = ("sdpa", "flash_attention4", "sage_attention", "sage_attention3")


def validate_backend(name: str) -> None:
    """Require a concrete kernel name before configuring a model or checking its device."""
    if name not in ATTENTION_BACKENDS:
        raise ValueError(
            f"Unknown attention backend {name!r}; expected {ATTENTION_BACKENDS}"
        )


@lru_cache(maxsize=1)
def load_fa4() -> Callable[..., Any]:
    try:
        return import_module("flash_attn.cute").flash_attn_func
    except (ImportError, AttributeError, OSError) as error:
        raise RuntimeError(
            "FA4 requires flash-attn-4 and its CuTe DSL dependencies; no SDPA fallback is used"
        ) from error


@lru_cache(maxsize=1)
def load_sage3() -> ModuleType:
    try:
        api = import_module("sageattn3.api")
        for name in (
            "preprocess_qkv",
            "scale_and_quant_fp4",
            "scale_and_quant_fp4_permute",
            "scale_and_quant_fp4_transpose",
        ):
            getattr(api, name)
        _ = api.fp4attn_cuda.fwd
        return api
    except (ImportError, AttributeError, OSError) as error:
        raise RuntimeError(
            "Sage3 requires its Blackwell FP4 CUDA extensions; no SDPA fallback is used"
        ) from error


def device_capability(backend: str, device: str) -> tuple[int, int]:
    requested = torch.device(device)
    if requested.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"{backend} requires an available CUDA device")
    capability = torch.cuda.get_device_capability(requested)
    if backend == "flash_attention4" and capability[0] not in (9, 10, 11, 12):
        raise RuntimeError(
            f"The FA4 CuTe path requires supported Hopper/Blackwell hardware, got SM{capability}"
        )
    if backend == "sage_attention3" and capability not in ((12, 0), (12, 1)):
        raise RuntimeError(
            f"The explicit Sage3 FP4 path supports SM120/SM121, got SM{capability}"
        )
    return capability


def validate_optional_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            "Optional self-attention requires equal Q/K/V shapes (B,H,N,D)"
        )
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise TypeError(
            "Optional attention requires matching FP16/BF16 Q/K/V from autocast; no dtype conversion is used"
        )
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise RuntimeError("Optional attention requires Q/K/V on the same CUDA device")
    if any(size <= 0 for size in q.shape) or q.shape[-1] > 128:
        raise ValueError(
            "The local optional adapters support positive shapes with native head dimensions at most 128"
        )
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (q, k, v)):
        raise RuntimeError(
            "The optional attention adapters are inference only; use inference_mode or no_grad"
        )


def _validate_output(output: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    if (
        output.shape != query.shape
        or output.dtype != query.dtype
        or output.device != query.device
    ):
        raise RuntimeError("Attention kernel changed output shape, dtype, or device")
    return output


def run_fa4(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    native_dim = q.shape[-1]
    padding = ((native_dim + 7) // 8) * 8 - native_dim
    prepared = (tensor.transpose(1, 2) for tensor in (q, k, v))
    query, key, value = (
        F.pad(tensor, (0, padding)) if padding else tensor for tensor in prepared
    )
    result = load_fa4()(
        query,
        key,
        value,
        softmax_scale=scale,
        causal=False,
        num_splits=1,
        return_lse=False,
    )
    # FA4 versions return either the result tensor or a pair with the log-sum-exp tensor.
    output = result[0] if isinstance(result, tuple) else result
    return _validate_output(output[..., :native_dim].transpose(1, 2), q)


def run_sage2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    kernel: Callable[..., torch.Tensor],
) -> torch.Tensor:
    # Upstream pads/trims head channels. Contiguous head channels are its explicit requirement.
    query, key, value = (
        tensor if tensor.stride(-1) == 1 else tensor.contiguous()
        for tensor in (q, k, v)
    )
    output = kernel(
        query,
        key,
        value,
        tensor_layout="HND",
        is_causal=False,
        qk_quant_gran="per_warp",
        sm_scale=scale,
        pv_accum_dtype="fp32+fp16",
        smooth_k=True,
        smooth_v=False,
        return_lse=False,
    )
    return _validate_output(output, q)


def run_sage3(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    api = load_sage3()
    padded_dim = 64 if q.shape[-1] <= 64 else 128
    padding = padded_dim - q.shape[-1]
    if padding:
        query, key, value = (F.pad(tensor, (0, padding)) for tensor in (q, k, v))
    else:
        # preprocess_qkv subtracts K's mean in place; it must never see the caller's K storage.
        query, key, value = q, k.clone(memory_format=torch.contiguous_format), v
    query, key, value, delta_s = api.preprocess_qkv(
        query, key, value, per_block_mean=True
    )
    query_fp4, query_scale = api.scale_and_quant_fp4(query)
    key_fp4, key_scale = api.scale_and_quant_fp4_permute(key)
    value_fp4, value_scale = api.scale_and_quant_fp4_transpose(value)
    # Calling the native API preserves native scale even if head padding is required.
    result = api.fp4attn_cuda.fwd(
        query_fp4,
        key_fp4,
        value_fp4,
        query_scale,
        key_scale,
        value_scale,
        delta_s,
        k.shape[2],
        None,
        scale,
        False,
        True,
        q.dtype == torch.bfloat16,
    )
    return _validate_output(result[0][:, :, : q.shape[2], : q.shape[-1]], q)


def fake_fa4(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, heads, length, dim = q.shape
    output = torch.empty(
        (batch, length, heads, ((dim + 7) // 8) * 8), device=q.device, dtype=q.dtype
    )
    return output[..., :dim].transpose(1, 2)


def fake_sage2(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    dim = q.shape[-1]
    output = torch.empty(
        (*q.shape[:-1], 64 if dim <= 64 else 128), device=q.device, dtype=q.dtype
    )
    return output[..., :dim]


def fake_sage3(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, heads, length, dim = q.shape
    output = torch.empty(
        (batch, heads, ((length + 127) // 128) * 128, 64 if dim <= 64 else 128),
        device=q.device,
        dtype=q.dtype,
    )
    return output[:, :, :length, :dim]
