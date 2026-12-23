from typing import cast

import torch
from torch import nn
from torch.utils import checkpoint

from models.UniMEV2Medium import blocks


class Regularizer(nn.Module):
    """Share one V2 decoder trunk across fusion segmentation, MRI reconstruction, and presence classification."""

    def __init__(
        self,
        embed_dims: int,
        basic_dims: int,
        num_classes: int,
        use_checkpoint: bool = False,
    ) -> None:
        """
        Args:
            embed_dims (int): final GSM readout width, before the main CNN decoder's compression
            basic_dims (int): finest shared auxiliary width, following the modality CNN width
            num_classes (int): segmentation and presence channels, including background only for categorical targets
            use_checkpoint (bool): recompute the shared projection and upsampling stages during training
        """
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.input_projection = blocks.ConvBlock(
            embed_dims, basic_dims * 8, kernel_size=1, padding=0, norm_affine=True
        )
        self.stages = nn.ModuleList(
            [
                self._create_up_stage(basic_dims * 8, basic_dims * 4),
                self._create_up_stage(basic_dims * 4, basic_dims * 2),
                self._create_up_stage(basic_dims * 2, basic_dims),
            ]
        )
        self.cls_head = nn.Sequential(
            blocks.ConvBlock(basic_dims, basic_dims),
            nn.Conv3d(basic_dims, num_classes, kernel_size=1, bias=True),
            nn.AdaptiveAvgPool3d(1),
            nn.Sigmoid(),
        )
        self.segmentation_head = nn.Conv3d(
            basic_dims, num_classes, kernel_size=1, bias=True
        )
        self.reconstruction_head = nn.Conv3d(basic_dims, 4, kernel_size=1, bias=True)

    def _create_up_stage(self, in_channels: int, out_channels: int) -> nn.ModuleDict:
        return nn.ModuleDict(
            {
                "upsample": nn.Upsample(
                    scale_factor=2, mode="trilinear", align_corners=True
                ),
                "up_reduction": blocks.ConvBlock(in_channels, out_channels),
                "conv": blocks.ConvBlock(
                    out_channels, out_channels, kernel_size=1, padding=0
                ),
            }
        )

    def _forward_stage(self, stage: nn.ModuleDict, x: torch.Tensor) -> torch.Tensor:
        return stage["conv"](stage["up_reduction"](stage["upsample"](x)))

    def _decode_features(self, fusion: torch.Tensor) -> torch.Tensor:
        recompute = self.use_checkpoint and self.training and torch.is_grad_enabled()
        if recompute:
            x: torch.Tensor = checkpoint.checkpoint(
                self.input_projection, fusion, use_reentrant=False
            )
        else:
            x = self.input_projection(fusion)
        for stage in self.stages:
            stage = cast(nn.ModuleDict, stage)
            if recompute:
                x = checkpoint.checkpoint(
                    self._forward_stage, stage, x, use_reentrant=False
                )
            else:
                x = self._forward_stage(stage, x)
        return x

    def _classify_features(self, x: torch.Tensor) -> torch.Tensor:
        # V2 BCE consumes probabilities, so the sigmoid and its preceding convolutions execute in FP32.
        device_type = "cpu" if x.device.type == "meta" else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            probabilities = self.cls_head(x.float())
        return probabilities.flatten(start_dim=1)

    def forward_cls_head(self, fusion: torch.Tensor) -> torch.Tensor:
        """
        Decode fusion features for inference-time presence classification.

        Args:
            fusion (torch.Tensor): GSM readout shaped (B, embed_dims, D/8, H/8, W/8), following autocast dtype

        Returns:
            torch.Tensor: FP32 sigmoid class-presence probabilities shaped (B, num_classes)
        """
        return self._classify_features(self._decode_features(fusion))

    def forward(
        self, fusion: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decode fusion features once and evaluate all three heads.

        Args:
            fusion (torch.Tensor): GSM grid shaped (B, embed_dims, D/8, H/8, W/8), following autocast dtype

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: fusion segmentation logits (B, num_classes, D, H, W),
                unconstrained MRI reconstruction (B, 4, D, H, W), and FP32 presence probabilities (B, num_classes).
                The dense predictions follow convolution and autocast dtype semantics.
        """
        decoded = self._decode_features(fusion)
        segmentation = self.segmentation_head(decoded)
        reconstruction = self.reconstruction_head(decoded)
        probabilities = self._classify_features(decoded)
        return segmentation, reconstruction, probabilities
