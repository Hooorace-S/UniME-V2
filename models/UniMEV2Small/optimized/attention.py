from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.nn import functional as F

from models.optimized import attention as adapters

if TYPE_CHECKING:
    from . import blocks, uniencoder

OP_NAMESPACE = "unimev2_small_optimized"


@lru_cache(maxsize=1)
def _load_sage2() -> Callable[..., torch.Tensor]:
    try:
        core = import_module("sageattention.core")
        if not core.SM89_ENABLED:
            raise ImportError(
                "The explicit SM89/SM120 Sage2++ extension is unavailable"
            )
        return core.sageattn_qk_int8_pv_fp8_cuda
    except (ImportError, AttributeError, OSError) as error:
        raise RuntimeError(
            "Sage2++ requires its matching CUDA extensions; no SDPA fallback is used"
        ) from error


@lru_cache(maxsize=16)
def _require_capability(backend: str, device: str) -> tuple[int, int]:
    capability = adapters.device_capability(backend, device)
    if backend == "sage_attention" and capability not in ((8, 9), (12, 0), (12, 1)):
        raise RuntimeError(
            f"The explicit Sage2++ FP8 PV path supports SM89/SM120/SM121, got SM{capability}"
        )
    return capability


@torch.library.custom_op(
    f"{OP_NAMESPACE}::flash_attention4", mutates_args=(), device_types="cuda"
)
def _fa4_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    _require_capability("flash_attention4", str(q.device))
    return adapters.run_fa4(q, k, v, scale)


_fa4_op.register_fake(adapters.fake_fa4)


@torch.library.custom_op(
    f"{OP_NAMESPACE}::sage_attention", mutates_args=(), device_types="cuda"
)
def _sage2_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    _require_capability("sage_attention", str(q.device))
    return adapters.run_sage2(q, k, v, scale, _load_sage2())


_sage2_op.register_fake(adapters.fake_sage2)


@torch.library.custom_op(
    f"{OP_NAMESPACE}::sage_attention3", mutates_args=(), device_types="cuda"
)
def _sage3_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    _require_capability("sage_attention3", str(q.device))
    return adapters.run_sage3(q, k, v, scale)


_sage3_op.register_fake(adapters.fake_sage3)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: str,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """
    Run noncausal attention after the original RoPE, preserving native softmax scale and output channels.

    Args:
        q (torch.Tensor): original rotated queries shaped (B,H,N,D), including unchanged register prefixes
        k (torch.Tensor): same-shaped rotated keys
        v (torch.Tensor): same-shaped values
        backend (str): configured local backend, fixed before compilation
        dropout_p (float): inference dropout, required to be zero
        is_causal (bool): inference causality, required to be False

    Returns:
        torch.Tensor: attention output with the input shape, device, and dtype
    """
    if dropout_p != 0.0 or is_causal:
        raise ValueError(
            "UniMEV2 inference attention requires dropout_p=0 and is_causal=False"
        )
    if backend == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    adapters.validate_optional_inputs(q, k, v)
    scale = q.shape[-1] ** -0.5
    match backend:
        case "flash_attention4":
            return _fa4_op(q, k, v, scale)
        case "sage_attention":
            return _sage2_op(q, k, v, scale)
        case "sage_attention3":
            return _sage3_op(q, k, v, scale)
        case _:
            raise ValueError(f"Unknown configured attention backend {backend!r}")


def configure_attention(model: torch.nn.Module, name: str) -> torch.nn.Module:
    """
    Set this snapshot's attention backend before creating a compiled model.

    Args:
        model (torch.nn.Module): local model with encoder.blocks attention modules
        name (str): explicit native SDPA, FA4, Sage2++, or Sage3 choice

    Returns:
        torch.nn.Module: the same model with static execution flags; checkpoint tensors are unchanged
    """
    adapters.validate_backend(name)
    for block in cast("uniencoder.UniEncoder", model.encoder).blocks:
        cast("blocks.EVABlock", block).attn.attention_backend = name
    setattr(model, "attention_backend", name)
    return model


def backend_metadata(name: str) -> dict[str, Any]:
    """Describe the configured attention arithmetic without importing optional CUDA extensions."""
    adapters.validate_backend(name)
    return {
        "backend": name,
        "softmax_scale": "head_dim**-0.5",
        "causal": False,
        "dropout_p": 0.0,
        "custom_op_namespace": OP_NAMESPACE,
    }


def preflight_backend(
    name: str, device: str | torch.device = "cuda:0"
) -> dict[str, Any]:
    """Check dependencies and hardware without allocating GPU tensors or claiming kernel execution."""
    result = backend_metadata(name)
    requested = torch.device(device)
    if name == "sdpa" and requested.type == "cpu":
        return result | {
            "device": str(requested),
            "preflight_scope": "native CPU SDPA available",
        }
    # The unindexed CUDA device can change between calls. Cache capabilities by physical selection.
    selected = requested
    if (
        requested.type == "cuda"
        and requested.index is None
        and torch.cuda.is_available()
    ):
        selected = torch.device("cuda", torch.cuda.current_device())
    capability = _require_capability(name, str(selected))
    match name:
        case "flash_attention4":
            adapters.load_fa4()
        case "sage_attention":
            _load_sage2()
        case "sage_attention3":
            adapters.load_sage3()
    return result | {
        "device": str(requested),
        "compute_capability": list(capability),
        "preflight_scope": "dependency imports and hardware only; no kernel execution",
    }
