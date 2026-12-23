from collections.abc import Sequence
from typing import cast

import torch
from torch import nn


class PSDAdapter(nn.Module):
    """Pool and project detached CNN pyramid features for their assigned transformer blocks."""

    def __init__(
        self,
        *,
        basic_dims: int,
        embed_dim: int,
        tokens_spatial_shape: tuple[int, int, int],
        injection_layers: tuple[int, ...],
    ) -> None:
        """
        Args:
            basic_dims (int): CNN stage-zero width, independent of the main decoder width
            embed_dim (int): transformer token width
            tokens_spatial_shape (tuple[int, int, int]): common target patch grid
            injection_layers (tuple[int, ...]): four distinct block indices, receiving fine-to-coarse CNN scales
        """
        super().__init__()
        self.injection_layers = injection_layers
        self.pool = nn.AdaptiveMaxPool3d(tokens_spatial_shape)
        self.projectors = nn.ModuleList()
        for index in range(4):
            projection = nn.Linear(basic_dims * (2**index), embed_dim)
            nn.init.trunc_normal_(projection.weight, std=0.02)
            nn.init.zeros_(projection.bias)
            # Keep the published projectors.<index>.proj parameter names.
            self.projectors.append(nn.ModuleDict({"proj": projection}))
        self.gates = nn.Parameter(torch.full((4,), 1e-3))

    def forward(
        self, scale_features: Sequence[torch.Tensor], mask: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        """
        Args:
            scale_features (Sequence[torch.Tensor]): four floating tensors (B, 4, basic_dims*2**i, D_i, H_i, W_i)
            mask (torch.Tensor): binary availability mask (B, 4), with one for each visible modality

        Returns:
            dict[int, torch.Tensor]: block-indexed additions shaped (B, L, 4, embed_dim) in the projection dtype.
                Gradients reach the projections and gates while the input CNN features are detached.
        """
        injections: dict[int, torch.Tensor] = {}
        for index, (projector, feature, block_index) in enumerate(
            zip(self.projectors, scale_features, self.injection_layers, strict=True)
        ):
            projection = cast(nn.Linear, projector.proj)
            batch, streams, channels = feature.shape[:3]
            pooled = self.pool(
                feature.detach().reshape(batch * streams, channels, *feature.shape[3:])
            )
            projected = projection(pooled.movedim(1, -1)).reshape(
                batch, streams, -1, projection.out_features
            )
            visible = mask.to(device=projected.device, dtype=projected.dtype).reshape(
                mask.shape[0], 4, 1, 1
            )
            projected = projected * visible
            projected = projected * self.gates[index].to(dtype=projected.dtype)
            injections[block_index] = projected.permute(0, 2, 1, 3)
        return injections
