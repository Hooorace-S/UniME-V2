from collections import Counter
from typing import Any
from weakref import WeakValueDictionary

import torch
from torch.nn import functional as F

from models.optimized import resize
from .attention import OP_NAMESPACE

_DIAGNOSTICS: WeakValueDictionary = WeakValueDictionary()


class ResizeDiagnostics:
    """Collect host dispatch metadata without reading tensor data or counting fake/trace calls."""

    def __init__(self, consumer_prefix: str = "decoder_fuse") -> None:
        self.identifier = id(self)
        self.consumer_prefix = consumer_prefix
        self.backends: Counter = Counter()
        self.reasons: Counter = Counter()
        self.observations: dict[tuple, dict[str, Any]] = {}
        _DIAGNOSTICS[self.identifier] = self

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A copied or restored model must register its own host counters for the opaque operators.
        self.__dict__.update(state)
        self.identifier = id(self)
        _DIAGNOSTICS[self.identifier] = self

    def record(self, x, output, backend: str, reason: str, stage: int) -> None:
        self.backends[backend] += 1
        if reason:
            self.reasons[reason] += 1
        key = (
            stage,
            backend,
            reason,
            tuple(x.shape),
            tuple(x.stride()),
            str(x.dtype),
            tuple(output.stride()),
        )
        if key not in self.observations:
            self.observations[key] = {
                "stage": stage,
                "consumer": f"{self.consumer_prefix}.stages.{stage}.up_reduction.block.0",
                "backend": backend,
                "fallback_reason": reason or None,
                "producer_shape": list(x.shape),
                "producer_stride": list(x.stride()),
                "producer_dtype": str(x.dtype),
                "output_shape": list(output.shape),
                "output_stride": list(output.stride()),
                "output_dtype": str(output.dtype),
                "calls": 0,
            }
        self.observations[key]["calls"] += 1

    def describe(self) -> dict[str, Any]:
        fused_calls = (
            self.backends["triton_resize2x_bf16"]
            + self.backends["triton_resize2x_reflect_bf16"]
        )
        return {
            "actual_calls": sum(self.backends.values()),
            "eligible_calls": fused_calls,
            "executed_fused_calls": fused_calls,
            "executed_reflected_resize_calls": self.backends[
                "triton_resize2x_reflect_bf16"
            ],
            "native_fallback_calls": self.backends["native_interpolate"],
            "fallback_reasons": dict(self.reasons),
            "observations": [
                dict(observation) for observation in self.observations.values()
            ],
            "counter_scope": (
                "Real inference host dispatches, including warmup/capture; fake calls and traces are excluded. "
                "CUDA Graph replay does not increment Python counters. Training/gradient paths are native and uncounted. "
                "Successful asynchronous kernel submission does not establish numerical correctness or speed."
            ),
        }


def _record(x, output, backend: str, reason: str, identifier: int, stage: int) -> None:
    diagnostics = _DIAGNOSTICS.get(identifier)
    if diagnostics is not None:
        diagnostics.record(x, output, backend, reason, stage)


@torch.library.custom_op(
    f"{OP_NAMESPACE}::resize2x_bf16", mutates_args=(), device_types="cuda"
)
def _resize2x_bf16_op(
    x: torch.Tensor, channels_last: bool, identifier: int, stage: int
) -> torch.Tensor:
    from .resize_kernels import run_resize2x_bf16

    output = run_resize2x_bf16(
        x,
        resize.empty_bf16_output(x, channels_last, identifier, stage),
        channels_last=channels_last,
    )
    _record(x, output, "triton_resize2x_bf16", "", identifier, stage)
    return output


_resize2x_bf16_op.register_fake(resize.empty_bf16_output)


@torch.library.custom_op(f"{OP_NAMESPACE}::native_resize", mutates_args=())
def _native_resize_op(
    x: torch.Tensor, size: list[int], reason: str, identifier: int, stage: int
) -> torch.Tensor:
    # Keep native autocast behavior inside this inference-only boundary.
    output = F.interpolate(x, size=size, mode="trilinear", align_corners=True)
    _record(x, output, "native_interpolate", reason, identifier, stage)
    return output


_native_resize_op.register_fake(resize.fake_native_resize)
