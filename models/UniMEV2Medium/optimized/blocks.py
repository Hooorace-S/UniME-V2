from typing import cast

import torch
from torch import nn
from torch.utils import checkpoint

from models.optimized import convolution
from models.optimized.attention import DEFAULT_ATTENTION_BACKEND
from models.UniMEV2Medium.optimized import attention as attention_ops
from models.UniMEV2Medium.optimized import config as model_config
from models.UniMEV2Medium.optimized import (
    execution_contract,
    reflect_gather,
    res_mapping,
)


class ConvBlock(nn.Module):
    """Apply reflection-padded convolution, instance normalization, and GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm_affine: bool = False,
    ) -> None:
        super().__init__()
        self.use_main_reflect_gather = False
        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                padding_mode="reflect",
                bias=False,
            ),
            nn.InstanceNorm3d(num_features=out_channels, affine=norm_affine),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor with shape (B, C, D, H, W)

        Returns:
            torch.Tensor: transformed features shaped (B, out_channels, D', H', W'), where the configured convolution geometry
                determines spatial size and autocast determines floating dtype
        """
        if (
            self.use_main_reflect_gather
            and reflect_gather.gather_fallback_reason(x, self) is None
        ):
            convolved = convolution.reflected_convolution(
                x, cast(nn.Conv3d, self.block[0])
            )
            return self.block[2](self.block[1](convolved))
        return self.block(x)


execution_contract.register_plain_module_type(ConvBlock)


class RMSNormNd(nn.Module):
    """Normalize channels of a channel-first spatial tensor."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        """
        Args:
            num_channels (int): number of input channels
            eps (float): RMSNorm stability constant
        """
        super().__init__()
        self.norm = nn.RMSNorm(num_channels, eps=eps, elementwise_affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating features shaped (B, C, *spatial)

        Returns:
            torch.Tensor: channel-normalized features with the input shape and device
        """
        channels_last = x.movedim(1, -1)
        return self.norm(channels_last).movedim(-1, 1)


class Tokenizer3D(nn.Module):
    """Project one MRI modality into 3D patch tokens using the shared convolution."""

    def __init__(
        self, config: model_config.Config, use_checkpoint: bool = False
    ) -> None:
        """
        Args:
            config (Config): patch size and output token width
            use_checkpoint (bool): recompute patch projection activations during training
        """
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.proj = nn.Conv3d(
            1,
            config.dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating single-modality MRI crops with shape (B, 1, D0, D1, D2)

        Returns:
            torch.Tensor: floating patch-grid features with shape (B, dim, D0/patch, D1/patch, D2/patch)
        """
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint.checkpoint(
                self.proj, x, use_reentrant=False, preserve_rng_state=False
            )
        return self.proj(x)


class DropPath(nn.Module):
    """Apply the original per-sample stochastic depth mask to a residual branch."""

    def __init__(self, probability: float = 0.0) -> None:
        """
        Args:
            probability (float): probability of dropping each complete per-sample branch
        """
        super().__init__()
        self.drop_prob = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating branch values with shape (B, ...), with batch as the leading dimension

        Returns:
            torch.Tensor: branch values with the input's shape and dtype, rescaled when stochastic depth is active
        """
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_probability = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_probability).div_(keep_probability)
        return x * mask


class SwiGLU(nn.Module):
    """Preserve the gated MLP and its normalization between gating and the output projection."""

    def __init__(self, dim: int) -> None:
        """
        Args:
            dim (int): token input and output width
        """
        super().__init__()
        hidden = round((8.0 / 3.0) * dim)
        self.fc1_g = nn.Linear(dim, hidden, bias=True)
        self.fc1_x = nn.Linear(dim, hidden, bias=True)
        self.act = nn.SiLU()
        self.norm = nn.RMSNorm(hidden, eps=1e-5)
        self.fc2 = nn.Linear(hidden, dim, bias=True)
        nn.init.ones_(self.fc1_g.bias)
        nn.init.normal_(self.fc1_g.weight, std=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating branch-input tokens with shape (B, L, dim)

        Returns:
            torch.Tensor: projected floating branch values with shape (B, L, dim)
        """
        x = self.act(self.fc1_g(x)) * self.fc1_x(x)
        x = self.norm(x)
        return self.fc2(x)


class RoPE3D(nn.Module):
    """Retain the official interleaved 3D RoPE, with a nonrotary tail when the head width requires it."""

    sin: torch.Tensor
    cos: torch.Tensor

    def __init__(self, head_dim: int, grid_size: int, base: float = 10000.0) -> None:
        """
        Args:
            head_dim (int): attention head width; its largest multiple-of-six prefix rotates along three spatial axes
            grid_size (int): number of patch tokens along each spatial axis
            base (float): inverse-frequency temperature retained from the original implementation
        """
        super().__init__()
        self.rotary_dim = (head_dim // 6) * 6
        bands = self.rotary_dim // 6
        frequencies = 1.0 / (base ** (torch.arange(bands, dtype=torch.float32) / bands))
        axis = torch.arange(grid_size, dtype=torch.float32)
        coordinates = torch.stack(
            torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
        )
        angles = coordinates.unsqueeze(-1) * frequencies
        sin = angles.sin().reshape(grid_size**3, -1).repeat_interleave(2, dim=-1)
        cos = angles.cos().reshape(grid_size**3, -1).repeat_interleave(2, dim=-1)
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("cos", cos, persistent=False)

    def forward(self, x: torch.Tensor, registers: int) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating queries or keys with shape (B, heads, registers+grid_size**3, head_dim)
            registers (int): prefix token count, excluded from rotation

        Returns:
            torch.Tensor: queries or keys with the input's shape and dtype; prefixes and nonrotary tails are unchanged
        """
        prefix = x[:, :, :registers, :]
        patches = x[:, :, registers:, :]
        rotary_dim = self.rotary_dim
        rotary, tail = patches[..., :rotary_dim], patches[..., rotary_dim:]
        rotated = torch.stack((-rotary[..., 1::2], rotary[..., ::2]), dim=-1).flatten(
            -2
        )
        sin = self.sin.to(device=x.device, dtype=x.dtype)
        cos = self.cos.to(device=x.device, dtype=x.dtype)
        patches = torch.cat((rotary * cos + rotated * sin, tail), dim=-1)
        return torch.cat((prefix, patches), dim=2)


class MHSA3D(nn.Module):
    """Preserve self-attention, 3D RoPE, and the normalization before the attention output projection."""

    def __init__(self, config: model_config.Config) -> None:
        """
        Args:
            config (Config): token width, head count, and register count
        """
        super().__init__()
        self.num_heads = config.heads
        self.head_dim = config.dim // config.heads
        self.num_register_tokens = config.registers
        self.attention_backend = DEFAULT_ATTENTION_BACKEND
        self.qkv = nn.Linear(config.dim, 3 * config.dim, bias=True)
        self.proj = nn.Linear(config.dim, config.dim, bias=True)
        self.post_attn_norm = nn.RMSNorm(config.dim, eps=1e-5)

    def forward(self, x: torch.Tensor, rope: RoPE3D) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating normalized branch-input tokens with shape (B, L, dim)
            rope (RoPE3D): retained rotary embedding for the crop's patch grid

        Returns:
            torch.Tensor: floating projected attention branch values with shape (B, L, dim)
        """
        batch, length, dim = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch, length, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q = rope(q, self.num_register_tokens)
        k = rope(k, self.num_register_tokens)
        output = attention_ops.attention(
            q, k, v, backend=self.attention_backend, dropout_p=0.0, is_causal=False
        )
        output = output.transpose(1, 2).reshape(batch, length, dim).contiguous()
        output = self.post_attn_norm(output)
        return self.proj(output)


class EVABlock(nn.Module):
    """Route normalized attention and MLP branches through four residual streams."""

    def __init__(
        self, config: model_config.Config, block_index: int, drop_path: float
    ) -> None:
        """
        Args:
            config (Config): token branch and stream configuration
            block_index (int): zero-based transformer-block index for deterministic routing initialization
            drop_path (float): stochastic-depth probability at this block
        """
        super().__init__()
        self.ln1 = nn.RMSNorm(config.dim, eps=1e-5)
        self.attn = MHSA3D(config)
        self.drop_path1 = DropPath(drop_path)
        self.ln2 = nn.RMSNorm(config.dim, eps=1e-5)
        self.mlp = SwiGLU(config.dim)
        self.gamma1 = nn.Parameter(config.layer_scale * torch.ones(config.dim))
        self.gamma2 = nn.Parameter(config.layer_scale * torch.ones(config.dim))
        self.drop_path2 = DropPath(drop_path)
        self.attn_connection = res_mapping.MHCLiteConnection(
            config.dim, config.streams, 2 * block_index
        )
        self.mlp_connection = res_mapping.MHCLiteConnection(
            config.dim, config.streams, 2 * block_index + 1
        )

    def forward(self, x: torch.Tensor, rope: RoPE3D) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating tokens shaped (B, L, streams, dim)
            rope (RoPE3D): rotary position embedding shared across both branches

        Returns:
            torch.Tensor: updated tokens with the input shape/device and the connection's autocast dtype
        """
        branch_input, add_attention_residual = self.attn_connection(x)
        attention = self.drop_path1(
            self.gamma1 * self.attn(self.ln1(branch_input), rope)
        )
        x = add_attention_residual(attention)
        branch_input, add_mlp_residual = self.mlp_connection(x)
        mlp = self.drop_path2(self.gamma2 * self.mlp(self.ln2(branch_input)))
        return add_mlp_residual(mlp)
