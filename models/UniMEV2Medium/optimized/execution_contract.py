from collections.abc import Callable

from torch import nn
from torch.nn.modules import module as module_hooks

_ORIGINAL_FORWARDS: dict[type[nn.Module], Callable] = {
    kind: kind.forward
    for kind in (
        nn.Sequential,
        nn.Conv3d,
        nn.InstanceNorm3d,
        nn.GELU,
        nn.Upsample,
        nn.AdaptiveAvgPool3d,
        nn.Sigmoid,
    )
}


def register_plain_module_type(kind: type[nn.Module]) -> None:
    """Remember the local wrapper implementation once while its package is imported."""
    _ORIGINAL_FORWARDS[kind] = kind.forward


def plain_call_contract(value: nn.Module) -> bool:
    """Reject custom forwards and local/global hooks before bypassing any original module call."""
    kind = type(value)
    expected = _ORIGINAL_FORWARDS.get(kind)
    return (
        expected is not None
        and kind.forward is expected
        and not (
            value._forward_hooks
            or value._forward_pre_hooks
            or value._backward_hooks
            or value._backward_pre_hooks
            or any(
                name in value.__dict__
                for name in ("forward", "_call_impl", "_wrapped_call_impl")
            )
            or value._compiled_call_impl is not None
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks
        )
    )


def plain_calls(*values: nn.Module) -> bool:
    return all(plain_call_contract(value) for value in values)
