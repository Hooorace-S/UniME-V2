import itertools
import random
from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from models.UniMEV2Medium.optimized import mix_ops


class RMSNorm(nn.Module):
    """Normalize the flattened streams with MHC-Lite's original affine offset."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) * self.scale * (self.gamma + 1)


class MHCLiteConnection(nn.Module):
    """Read a branch input and carry streams through a learned mixture of stream permutations."""

    permutation_matrices: torch.Tensor

    def __init__(self, dim: int, streams: int, layer_index: int) -> None:
        super().__init__()
        permutations = list(itertools.permutations(range(streams)))
        self.streams = streams
        self.norm = RMSNorm(dim * streams)

        # The released implementation advances Python's RNG once per connection.
        random.randrange(streams)
        initial_stream = layer_index % streams
        initial_pre = torch.ones((streams, 1)) * -1
        initial_pre[initial_stream, :] = 1.0
        initial_residual = torch.ones(len(permutations)) * -8
        initial_residual[0] = 0.0
        self.static_alpha = nn.Parameter(
            torch.cat((initial_pre.view(-1), initial_residual), dim=-1)
        )
        self.dynamic_alpha_fn = nn.Parameter(
            torch.zeros(dim * streams, streams + len(permutations))
        )
        self.pre_branch_scale = nn.Parameter(torch.ones(1) * 1e-2)
        self.residual_scale = nn.Parameter(torch.ones(1) * 1e-2)

        initial_post = torch.ones(streams) * -1.0
        initial_post[initial_stream] = 1.0
        self.static_beta = nn.Parameter(initial_post)
        self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim * streams, streams))
        self.h_post_scale = nn.Parameter(torch.ones(()) * 1e-2)

        index = torch.tensor(permutations, dtype=torch.long)
        self.register_buffer(
            "permutation_matrices",
            torch.eye(streams, dtype=torch.float32)[index],
            persistent=False,
        )
        self.use_mhc_mix_all = False

    def _mappings(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the read, write, and source-to-target residual weights in ambient autocast."""
        normalized = self.norm(x.flatten(start_dim=-2).unsqueeze(-2))
        alpha_weight = normalized @ self.dynamic_alpha_fn
        streams = self.streams
        dynamic_residual = alpha_weight[..., streams:]
        static_residual = self.static_alpha[streams:]
        coefficients = self.residual_scale * dynamic_residual + static_residual
        coefficients = torch.softmax(coefficients, dim=-1)
        matrix = torch.einsum(
            "...r,rij->...ij", coefficients, self.permutation_matrices
        )

        dynamic_pre = alpha_weight[..., :streams]
        static_pre = self.static_alpha[:streams]
        pre = self.pre_branch_scale * dynamic_pre + static_pre
        pre = pre.unflatten(-1, (streams, 1)).sigmoid()

        post_weight = normalized @ self.dynamic_beta_fn
        post_weight = post_weight.unflatten(-1, (streams, 1))
        dynamic_post = post_weight * self.h_post_scale
        static_post = self.static_beta.unflatten(-1, (streams, 1))
        post = (dynamic_post + static_post).sigmoid() * 2
        return (
            pre.squeeze(-1).squeeze(-2),
            post.squeeze(-1).squeeze(-2),
            matrix.squeeze(-3),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """
        Args:
            x (torch.Tensor): floating stream tokens shaped (..., streams, dim)

        Returns:
            tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]: shared branch input shaped (..., dim)
                followed by the writeback that updates the residual streams in the ambient autocast dtype
        """
        pre, post, residual_map = self._mappings(x)
        if (
            self.use_mhc_mix_all
            and not self.training
            and not torch.is_grad_enabled()
            and self.streams == 4
            and x.device.type in ("cpu", "cuda")
            and x.dtype in (torch.float32, torch.bfloat16)
            and torch.is_autocast_enabled(x.device.type)
            and torch.get_autocast_dtype(x.device.type) == torch.bfloat16
        ):
            branch_input, residual = mix_ops.mix_four_streams_bf16(x, pre, residual_map)
        else:
            alpha = torch.cat((pre.unsqueeze(-1), residual_map), dim=-1)
            # Keep both singleton fraction axes in V2's joint read and residual contraction.
            alpha = alpha.unsqueeze(-2).unsqueeze(-4)
            mixed = torch.einsum("...fsht,...fsd->...htd", alpha, x.unsqueeze(-3))
            branch_input = mixed[..., 0, :].flatten(start_dim=-2)
            residual = mixed[..., 1:, :].squeeze(-3)

        def add_residual(branch_output: torch.Tensor) -> torch.Tensor:
            branch_fractions = branch_output.unsqueeze(-2)
            beta = post.unsqueeze(-2).unsqueeze(-1)
            update = torch.einsum(
                "b...fd,b...fsh->b...hsd", branch_fractions, beta
            ).squeeze(-3)
            return update + residual

        return branch_input, add_residual
