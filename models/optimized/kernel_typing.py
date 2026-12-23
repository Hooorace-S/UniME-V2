from typing import TYPE_CHECKING, Protocol

import torch
import triton.language as tl

if TYPE_CHECKING:
    ConstexprInt = int
else:
    # Triton resolves this annotation to the same constexpr class when compiling the local constant.
    ConstexprInt = tl.constexpr


class KernelLaunch(Protocol):
    """Accept tensor/scalar kernel operands and the compiler options used by these local launch sites."""

    def __call__(
        self,
        *arguments: torch.Tensor | int | float,
        num_warps: int,
        num_stages: int = ...,
        enable_fp_fusion: bool = ...,
    ) -> object: ...


class Kernel(Protocol):
    """Bind a concrete launch grid while retaining the JIT function's separate device signature."""

    def __getitem__(self, grid: tuple[int, ...]) -> KernelLaunch: ...
