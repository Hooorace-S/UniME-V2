from typing import cast

import torch
from torch import nn
from torch.utils import checkpoint

from models import config as shared_config
from models import model_contracts
from models.UniMEV2Medium import blocks, gsm, uniencoder
from models.UniMEV2Medium import config as model_config


class ModalityPatchMasker(nn.Module):
    """Sample the official uniform modality count followed by pooled, fixed-count visible patch sampling."""

    def __init__(
        self,
        crop_size: int,
        patch_size: int,
        max_masked_modalities: int = 3,
        patch_mask_ratio: float = 0.75,
    ) -> None:
        """
        Args:
            crop_size (int): cubic spatial crop size
            patch_size (int): edge length of each masked cubic input patch
            max_masked_modalities (int): inclusive maximum of the uniform whole-modality mask-count distribution
            patch_mask_ratio (float): fraction hidden among patches in the remaining modalities
        """
        super().__init__()
        shared_config.validate_masking(
            crop_size, patch_size, max_masked_modalities, patch_mask_ratio
        )
        self.patch_size = patch_size
        self.grid_size = crop_size // patch_size
        self.max_masked_modalities = max_masked_modalities
        self.patch_mask_ratio = patch_mask_ratio

    def sample_modality_mask(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Args:
            batch_size (int): independently sampled crop count
            device (torch.device | str | None): destination device, defaulting to the torch default device
            generator (torch.Generator | None): optional torch RNG on the destination device

        Returns:
            torch.Tensor: (B, 4) booleans, where True means the entire modality is hidden
        """
        masked = torch.zeros(batch_size, 4, device=device, dtype=torch.bool)
        if self.max_masked_modalities == 0:
            return masked
        count = torch.randint(
            self.max_masked_modalities + 1,
            (batch_size,),
            device=device,
            generator=generator,
        )
        order = torch.rand(batch_size, 4, device=device, generator=generator).argsort(
            dim=1
        )
        selected = torch.arange(4, device=device).unsqueeze(0) < count.unsqueeze(1)
        masked.scatter_(1, order, selected)
        return masked

    def forward(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Args:
            batch_size (int): independently sampled crop count
            device (torch.device | str | None): destination device
            dtype (torch.dtype): output dtype, normally the input volume's floating dtype
            generator (torch.Generator | None): optional torch RNG on the destination device

        Returns:
            torch.Tensor: dense (B, 4, crop_size, crop_size, crop_size) keep-mask, where one means visible
        """
        patches_per_modality = self.grid_size**3
        total_patches = 4 * patches_per_modality
        hidden_modalities = self.sample_modality_mask(
            batch_size, device=device, generator=generator
        )
        visible = (~hidden_modalities).repeat_interleave(patches_per_modality, dim=1)
        keep_counts = torch.floor(
            visible.sum(dim=1).float() * (1.0 - self.patch_mask_ratio)
        ).long()
        scores = torch.rand(
            batch_size, total_patches, device=device, generator=generator
        )
        order = scores.masked_fill(~visible, float("inf")).argsort(dim=1)
        ranks = torch.empty_like(order)
        rank_values = (
            torch.arange(total_patches, device=device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        ranks.scatter_(1, order, rank_values)
        keep = visible & (ranks < keep_counts.unsqueeze(1))
        keep = keep.reshape(
            batch_size, 4, self.grid_size, self.grid_size, self.grid_size
        )
        for dimension in (2, 3, 4):
            keep = keep.repeat_interleave(self.patch_size, dim=dimension)
        return keep.to(dtype=dtype)


class ReconstructionDecoder(nn.Module):
    """Reconstruct four MRI channels with a geometrically reduced transposed-convolution decoder."""

    def __init__(self, dim: int, patch_size: int, use_checkpoint: bool = False) -> None:
        """
        Args:
            dim (int): encoder feature width
            patch_size (int): spatial expansion factor from the patch grid to the original crop
            use_checkpoint (bool): recompute reconstruction-decoder activations during training
        """
        super().__init__()
        self.use_checkpoint = use_checkpoint
        stages = patch_size.bit_length() - 1
        modules: list[nn.Module] = []
        if stages == 0:
            modules.append(nn.Conv3d(dim, 4, kernel_size=1))
        else:
            reduction = (dim / 8) ** (1 / stages)
            hidden = [
                max(8, round((dim / reduction**stage) / 8) * 8)
                for stage in range(1, stages)
            ]
            channels = [dim, *hidden, 4]
            for stage in range(stages):
                modules.append(
                    nn.ConvTranspose3d(
                        channels[stage], channels[stage + 1], kernel_size=2, stride=2
                    )
                )
                if stage < stages - 1:
                    modules.extend((blocks.RMSNormNd(channels[stage + 1]), nn.GELU()))
        self.decoder = nn.Sequential(*modules)
        for module in self.decoder.modules():
            if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(module.weight, a=1e-2)
                nn.init.zeros_(cast(torch.Tensor, module.bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): floating encoder features with shape (B, dim, D0/patch, D1/patch, D2/patch)

        Returns:
            torch.Tensor: unconstrained four-modality reconstruction with shape (B, 4, D0, D1, D2)
        """
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint.checkpoint(self.decoder, x, use_reentrant=False)
        return self.decoder(x)


class PretrainModel(nn.Module):
    """Zero hidden input patches and reconstruct all four modalities."""

    def __init__(
        self,
        config: model_config.Config | None = None,
        max_masked_modalities: int = 1,
        patch_mask_ratio: float = 0.75,
        *,
        crop_size: int = 96,
        checkpoint_transformer_blocks: tuple[int, ...] = (),
        checkpoint_decoder: bool = False,
        checkpoint_tokenizer: bool = False,
    ) -> None:
        """
        Args:
            config (Config | None): explicit encoder geometry, or None to use the package defaults and crop_size
            max_masked_modalities (int): inclusive maximum for uniform modality-count sampling, defaulting to one
            patch_mask_ratio (float): fraction hidden among patches of modalities still visible
            crop_size (int): cubic input size when config is omitted
            checkpoint_transformer_blocks (tuple[int, ...]): transformer blocks to recompute during training
            checkpoint_decoder (bool): recompute gated fusion and reconstruction decoder activations
            checkpoint_tokenizer (bool): recompute the shared patch projection
        """
        super().__init__()
        if config is None:
            config = model_config.Config(crop_size=crop_size)
        self.config = config
        self.encoder = uniencoder.UniEncoder(
            config,
            checkpoint_blocks=checkpoint_transformer_blocks,
            use_tokenizer_checkpoint=checkpoint_tokenizer,
        )
        self.decoder = ReconstructionDecoder(
            config.dim, config.patch_size, use_checkpoint=checkpoint_decoder
        )
        self.gated_fusion = gsm.ResidualGatedStreamMixer(
            embed_dims=config.dim, num_streams=config.streams
        )
        self.masker = ModalityPatchMasker(
            config.crop_size,
            config.patch_size,
            max_masked_modalities=max_masked_modalities,
            patch_mask_ratio=patch_mask_ratio,
        )
        self.use_fusion_checkpoint = checkpoint_decoder

    def sample_mask(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Args:
            batch_size (int): independently sampled crop count
            device (torch.device | str | None): output device, defaulting to the encoder tokenizer's device
            dtype (torch.dtype): output mask dtype
            generator (torch.Generator | None): optional torch RNG on the destination device

        Returns:
            torch.Tensor: dense keep-mask with shape (B, 4, crop_size, crop_size, crop_size)
        """
        if device is None:
            device = self.encoder.tokenizer.proj.weight.device
        return self.masker(batch_size, device=device, dtype=dtype, generator=generator)

    def sample_keep_mask(self, x: torch.Tensor) -> torch.Tensor:
        """
        Sample boolean patch-constant masks using the reconstruction input's batch size and device.

        Args:
            x (torch.Tensor): floating crops shaped (B, 4, crop_size, crop_size, crop_size)

        Returns:
            torch.Tensor: boolean input-shaped tensor; True retains a voxel and False fills a voxel with zero
        """
        return self.sample_mask(x.shape[0], device=x.device, dtype=torch.bool)

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Return the pure backbone state and all five transferable GSM tensors under ``gated_fusion.``."""
        state = dict(self.encoder.state_dict())
        state.update(
            {
                f"gated_fusion.{name}": tensor
                for name, tensor in self.gated_fusion.state_dict().items()
            }
        )
        return state

    def forward(
        self, x: torch.Tensor, *, keep_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): crops with shape (B, 4, crop_size, crop_size, crop_size)
            keep_mask (torch.Tensor | None): optional dense mask with x's shape, where True or one means visible

        Returns:
            torch.Tensor: four-modality prediction shaped (B, 4, crop_size, crop_size, crop_size)
        """
        if keep_mask is None:
            self.config.validate_input_shape(x.shape)
            keep_mask = self.sample_mask(x.shape[0], device=x.device, dtype=x.dtype)
        else:
            model_contracts.validate_keep_mask(keep_mask, x.shape)
        keep_mask = keep_mask.to(device=x.device, dtype=x.dtype)
        masked_input = x * keep_mask
        streams, reduced_tokens = self.encoder(masked_input, return_streams=True)
        if self.use_fusion_checkpoint and self.training and torch.is_grad_enabled():
            fusion = checkpoint.checkpoint(
                self.gated_fusion,
                streams,
                reduced_tokens,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            fusion = self.gated_fusion(streams, reduced_tokens)
        return self.decoder(fusion)
