import math
from collections.abc import Mapping
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint

from models import config as model_settings

from models.UniMEV2Medium.optimized import blocks
from models.UniMEV2Medium.optimized import config as model_config


class UniEncoder(nn.Module):
    """Encode FLAIR, T1ce, T1, and T2 independently before their four-stream transformer connections."""

    def __init__(
        self,
        config: model_config.Config,
        use_checkpoint: bool = False,
        use_tokenizer_checkpoint: bool = False,
        *,
        checkpoint_blocks: tuple[int, ...] = (),
    ) -> None:
        """
        Args:
            config (Config): model dimensions and residual stream configuration
            use_checkpoint (bool): recompute complete transformer blocks during training
            use_tokenizer_checkpoint (bool): recompute each use of the shared patch projection during training
            checkpoint_blocks (tuple[int, ...]): zero-based transformer block indices for activation recomputation
        """
        super().__init__()
        model_settings.validate_layer_indices(
            checkpoint_blocks,
            config.depth,
            message="checkpoint_transformer_blocks must contain unique existing transformer block indices",
        )
        self.config = config
        self.use_checkpoint = use_checkpoint
        self.checkpoint_blocks = tuple(checkpoint_blocks)
        self.tokenizer = blocks.Tokenizer3D(
            config, use_checkpoint=use_tokenizer_checkpoint
        )
        self.num_register_tokens = config.registers
        self.pos_embed = nn.Parameter(torch.zeros(1, config.grid_size**3, config.dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.register_tokens = None
        if config.registers:
            self.register_tokens = nn.Parameter(
                torch.zeros(1, config.registers, config.dim)
            )
            nn.init.normal_(self.register_tokens, std=1e-5)
        self.rope = blocks.RoPE3D(config.dim // config.heads, config.grid_size)
        probabilities = [
            config.drop_path * index / (config.depth - 1) if config.depth > 1 else 0.0
            for index in range(config.depth)
        ]
        self.blocks = nn.ModuleList(
            [
                blocks.EVABlock(config, index, probability)
                for index, probability in enumerate(probabilities)
            ]
        )
        self.after_trans_norm = nn.RMSNorm(config.dim, eps=1e-5)
        self.initialize()

    def initialize(self) -> None:
        """Initialize the shared tokenizer and transformer weights."""
        nn.init.kaiming_normal_(self.tokenizer.proj.weight, a=1e-2)
        nn.init.zeros_(cast(torch.Tensor, self.tokenizer.proj.bias))
        for layer_id, block in enumerate(self.blocks, start=1):
            block = cast(blocks.EVABlock, block)
            for module in (
                block.ln1,
                block.ln2,
                block.attn.post_attn_norm,
                block.mlp.norm,
            ):
                nn.init.ones_(module.weight)
            for module in (
                block.attn.qkv,
                block.attn.proj,
                block.mlp.fc1_x,
                block.mlp.fc2,
            ):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(cast(torch.Tensor, module.bias))
            with torch.no_grad():
                block.attn.proj.weight.div_(math.sqrt(2.0 * layer_id))
                block.mlp.fc2.weight.div_(math.sqrt(2.0 * layer_id))
        nn.init.ones_(self.after_trans_norm.weight)

    def _tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the same tokenizer separately to the four ordered MRI modalities.

        Args:
            x (torch.Tensor): floating crops shaped (B, 4, crop_size, crop_size, crop_size), ordered FLAIR, T1ce, T1, T2

        Returns:
            torch.Tensor: patch tokens shaped (B, grid_size**3, 4, dim), before positions, registers, or stream mixing

        Raises:
            ValueError: if the input dimensions differ from the configured MRI crop
        """
        self.config.validate_input_shape(x.shape)
        stream_tokens: list[torch.Tensor] = []
        for modality in x.split(1, dim=1):
            token_grid = self.tokenizer(modality)
            stream_tokens.append(token_grid.flatten(2).transpose(1, 2))
        return torch.stack(stream_tokens, dim=2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_streams: bool = False,
        layer_injections: Mapping[int, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x (torch.Tensor): MRI crops with shape (B, 4, crop_size, crop_size, crop_size)
            return_streams (bool): expose the raw final residual streams together with their normalized sum
            layer_injections (Mapping[int, torch.Tensor] | None): PSD patch additions by block, shaped (B, L, 4, dim).
                The encoder adds a zero prefix for its register positions.

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]: normalized sum (B, dim, grid, grid, grid), or a pair
                with raw streams (B, streams, dim, grid, grid, grid) followed by that sum. Both tensors exclude
                register tokens and share dtype and device.
        """
        tokens = self._tokenize(x)
        tokens = tokens + self.pos_embed.unsqueeze(2)
        if self.register_tokens is not None:
            registers = self.register_tokens.unsqueeze(2).expand(
                tokens.shape[0], -1, self.config.streams, -1
            )
            tokens = torch.cat((registers, tokens), dim=1)
        batch = tokens.shape[0]
        injections = {} if layer_injections is None else layer_injections
        recompute = self.training and torch.is_grad_enabled()
        for index, block in enumerate(self.blocks):
            injection = injections.get(index)
            if injection is not None:
                # Left-pad the token axis with zeros at the register positions.
                tokens = tokens + F.pad(
                    injection.to(dtype=tokens.dtype),
                    (0, 0, 0, 0, self.num_register_tokens, 0),
                )
            if recompute and (self.use_checkpoint or index in self.checkpoint_blocks):
                tokens = checkpoint.checkpoint(
                    block, tokens, self.rope, use_reentrant=False
                )
            else:
                tokens = block(tokens, self.rope)
        stream_tokens = tokens
        tokens = self.after_trans_norm(stream_tokens.sum(dim=2))
        if return_streams:
            # Match V2 after stable RMSNorm computation so the four-stream GSM state retains the stream dtype.
            tokens = tokens.to(dtype=stream_tokens.dtype)
        prefix_length = self.num_register_tokens
        tokens = tokens[:, prefix_length:, :]
        grid_shape = (self.config.grid_size,) * 3
        reduced_grid = tokens.transpose(1, 2).reshape(
            batch, self.config.dim, *grid_shape
        )
        if not return_streams:
            return reduced_grid
        stream_tokens = stream_tokens[:, prefix_length:, :, :]
        streams = stream_tokens.permute(0, 2, 3, 1).reshape(
            batch, self.config.streams, self.config.dim, *grid_shape
        )
        return streams, reduced_grid
