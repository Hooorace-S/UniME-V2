from typing import cast

import torch
from torch import nn

from models.UniMEV2Medium.optimized import blocks


class GatedStreamMixer(nn.Module):
    """Mix gated residual streams for segmentation."""

    def __init__(
        self,
        *,
        embed_dims: int,
        num_streams: int = 4,
        norm_eps: float = 1e-5,
    ) -> None:
        """
        Args:
            embed_dims (int): per-stream and output channel width
            num_streams (int): number of residual streams
            norm_eps (float): positive RMSNorm stability constant
        """
        super().__init__()
        if embed_dims <= 0 or num_streams <= 0 or norm_eps <= 0:
            raise ValueError(
                "Channel width, stream count, and normalization epsilon must be positive"
            )
        embed_dims = int(embed_dims)
        expanded_dims = embed_dims * int(num_streams)
        self.gate_projection = nn.Conv3d(
            embed_dims, expanded_dims, kernel_size=1, bias=True
        )
        self.activation = nn.SiLU()
        self.fusion_norm = blocks.RMSNormNd(expanded_dims, eps=norm_eps)
        self.output_projection = nn.Conv3d(
            expanded_dims, embed_dims, kernel_size=1, bias=True
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize gates near open and initialize the fusion projection."""
        nn.init.normal_(self.gate_projection.weight, std=1e-5)
        nn.init.ones_(cast(torch.Tensor, self.gate_projection.bias))
        nn.init.ones_(self.fusion_norm.norm.weight)
        self.reset_output_projection_parameters()

    def reset_output_projection_parameters(self) -> None:
        """Initialize the segmentation projection to preserve signal variance."""
        nn.init.kaiming_normal_(
            self.output_projection.weight, mode="fan_in", nonlinearity="linear"
        )
        nn.init.zeros_(cast(torch.Tensor, self.output_projection.bias))

    def forward(
        self, residual_streams: torch.Tensor, reduced_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            residual_streams (torch.Tensor): final streams shaped (B, S, C, D, H, W)
            reduced_tokens (torch.Tensor): gate conditioning features shaped (B, C, D, H, W), with matching dtype and device

        Returns:
            torch.Tensor: mixed features shaped (B, C, D, H, W), following convolution/autocast dtype semantics
        """
        gates = self.activation(self.gate_projection(reduced_tokens))
        concatenated = residual_streams.flatten(start_dim=1, end_dim=2)
        return self.output_projection(self.fusion_norm(concatenated * gates))


class ResidualGatedStreamMixer(GatedStreamMixer):
    """Add the normalized encoder sum to the gated stream mixture during pretraining."""

    def reset_output_projection_parameters(self) -> None:
        """Fold the encoder's initial 0.1 LayerScale into its 0.02 projection standard deviation."""
        nn.init.trunc_normal_(self.output_projection.weight, std=2e-3)
        nn.init.zeros_(cast(torch.Tensor, self.output_projection.bias))

    def forward(
        self, residual_streams: torch.Tensor, reduced_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            residual_streams (torch.Tensor): final streams shaped (B, S, C, D, H, W)
            reduced_tokens (torch.Tensor): normalized stream sum shaped (B, C, D, H, W), with matching dtype and device

        Returns:
            torch.Tensor: fused features shaped (B, C, D, H, W), including the reduced-token residual
        """
        return reduced_tokens + super().forward(residual_streams, reduced_tokens)


__all__ = ["ResidualGatedStreamMixer", "GatedStreamMixer"]
