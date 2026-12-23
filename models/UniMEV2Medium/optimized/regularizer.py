from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint

from models.optimized import convolution
from models.UniMEV2Medium.optimized import (
    blocks,
    execution_contract,
    pointwise_ops,
    reflect_gather,
    resize_ops,
    resize_reflect_ops,
)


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
            num_classes (int): segmentation and presence channels, including background
            use_checkpoint (bool): recompute the shared projection and upsampling stages during training
        """
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.resize_all_selected = False
        self.resize_reflect_selected = False
        self.cls_reflect_gather_selected = False
        self.cls_pool_before_affine_selected = False
        self.final_norm_pointwise_selected = False
        self.resize_diagnostics = resize_ops.ResizeDiagnostics(
            consumer_prefix="fusion_classifier"
        )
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

    def _forward_stage(
        self, stage: nn.ModuleDict, x: torch.Tensor, stage_index: int = 0
    ) -> torch.Tensor:
        up_block = cast(blocks.ConvBlock, stage["up_reduction"])
        resized, conv = resize_reflect_ops.resize_for_convolution(
            x,
            stage["upsample"],
            up_block,
            self.resize_diagnostics,
            selected=self.resize_all_selected,
            fuse_reflection=self.resize_reflect_selected,
            training=self.training,
            stage=stage_index,
        )
        if conv is None:
            up_x = up_block(resized)
        else:
            consumer = cast(blocks.ConvBlock, stage["conv"])
            fused_pointwise = (
                pointwise_ops.classification_pointwise_fallback_reason(
                    resized,
                    up_block,
                    consumer,
                    selected=self.final_norm_pointwise_selected,
                    training=self.training,
                    stage=stage_index,
                )
                is None
            )
            convolved = F.conv3d(
                resized,
                conv.weight,
                conv.bias,
                stride=conv.stride,
                padding=0,
                dilation=conv.dilation,
                groups=conv.groups,
            )
            if fused_pointwise:
                return pointwise_ops.fused_block_output(
                    convolved, up_block, consumer, classification=True
                )
            up_x = up_block.block[2](up_block.block[1](convolved))
        return stage["conv"](up_x)

    def _decode_features(self, fusion: torch.Tensor) -> torch.Tensor:
        recompute = self.use_checkpoint and self.training and torch.is_grad_enabled()
        if recompute:
            x = checkpoint.checkpoint(
                self.input_projection, fusion, use_reentrant=False
            )
        else:
            x = self.input_projection(fusion)
        for stage_index, stage in enumerate(self.stages):
            stage = cast(nn.ModuleDict, stage)
            if recompute:
                x = checkpoint.checkpoint(
                    self._forward_stage, stage, x, use_reentrant=False
                )
            else:
                x = self._forward_stage(stage, x, stage_index)
        return x

    def _classify_features(self, x: torch.Tensor) -> torch.Tensor:
        # Presence uses the original FP32 spatial head, affine parameters and sigmoid.
        device_type = "cpu" if x.device.type == "meta" else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            if (
                self.training
                or torch.is_grad_enabled()
                or not self.cls_pool_before_affine_selected
                or type(self.cls_head) is not nn.Sequential
                or len(self.cls_head) != 4
                or not execution_contract.plain_calls(self.cls_head, *self.cls_head)
            ):
                return self.cls_head(x.float()).flatten(start_dim=1)
            block, projection, pool, sigmoid = self.cls_head
            projection = convolution.classification_projection(
                projection, pool, sigmoid, x
            )
            if type(block) is not blocks.ConvBlock or projection is None:
                return self.cls_head(x.float()).flatten(start_dim=1)
            features = x.float()
            if (
                self.cls_reflect_gather_selected
                and reflect_gather.gather_fallback_reason(features, block, fp32=True)
                is None
            ):
                convolved = convolution.reflected_convolution(
                    features, cast(nn.Conv3d, block.block[0])
                )
                features = block.block[2](block.block[1](convolved))
            else:
                features = block(features)
            pooled = pool(features).flatten(start_dim=1)
            logits = F.linear(
                pooled, projection.weight.flatten(start_dim=1), projection.bias
            )
            return sigmoid(logits).flatten(start_dim=1)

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
