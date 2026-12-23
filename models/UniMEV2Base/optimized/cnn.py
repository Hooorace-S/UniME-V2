from collections.abc import Sequence
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint

from models import config as model_settings
from models.optimized import convolution
from models.segmentation import init_unime_conv_module
from models.UniMEV2Base.optimized import (
    blocks,
    input_conv_ops,
    pointwise_ops,
    resize_ops,
    resize_reflect_ops,
)


class ECABlock(nn.Module):
    """Apply channel attention with an identity initialization."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor with shape (B, C, D, H, W)

        Returns:
            torch.Tensor: Output tensor with shape (B, C, D, H, W)
        """
        # Global average pooling over the three spatial axes -> (B, C, 1, 1, 1).
        y = self.avg_pool(x)

        # Reshape channel descriptors -> (B, 1, C), then apply Conv1d along C.
        y = y.squeeze(-1).squeeze(-1).transpose(1, 2)

        y = self.conv(y).transpose(1, 2)  # (B, 1, C) -> (B, C, 1).

        y = self.sigmoid(y).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1, 1).

        return x * (2.0 * y).expand_as(x)


class FusionBlock(nn.Module):
    """Fuse masked CNN streams into an independently configured decoder width."""

    def __init__(self, in_channels: int, out_channels: int | None = None) -> None:
        """
        Args:
            in_channels (int): channel count of each modality's CNN skip feature
            out_channels (int | None): independent decoder width, or the CNN width when omitted
        """
        super().__init__()
        width = in_channels if out_channels is None else out_channels
        self.block = nn.Sequential(
            blocks.ConvBlock(in_channels=in_channels * 4, out_channels=width),
            blocks.ConvBlock(in_channels=width, out_channels=width),
            ECABlock(kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): masked CNN skips shaped (B, 4 * in_channels, D, H, W)

        Returns:
            torch.Tensor: fused features shaped (B, out_channels, D, H, W); omitted out_channels uses in_channels, and floating
                dtype follows convolution/autocast semantics
        """
        return self.block(x)


class CNNEncoder(nn.Module):
    """Extract four CNN pyramid scales from one modality."""

    def __init__(
        self,
        in_channels: int = 1,
        basic_dims: int = 16,
        use_checkpoint: bool = False,
        checkpoint_stages: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.use_norm_pointwise_conv_fused = False
        self.stages = nn.ModuleList(
            [
                self._create_stage(in_channels, basic_dims, stride=1),
                self._create_stage(basic_dims, basic_dims * 2),
                self._create_stage(basic_dims * 2, basic_dims * 4),
                self._create_stage(basic_dims * 4, basic_dims * 8),
            ]
        )
        model_settings.validate_layer_indices(
            checkpoint_stages,
            len(self.stages),
            message="checkpoint_cnn_stages must contain unique existing CNN stage indices",
        )
        self.checkpoint_stages = tuple(checkpoint_stages)

    def _create_stage(self, in_ch: int, out_ch: int, stride: int = 2) -> nn.ModuleDict:
        return nn.ModuleDict(
            {
                "down": blocks.ConvBlock(in_ch, out_ch, stride=stride),
                "convnext": blocks.ConvBlock(out_ch, out_ch),
                "conv": blocks.ConvBlock(
                    out_ch, out_ch, norm_affine=True, kernel_size=1, padding=0
                ),
            }
        )

    def _forward_stage(
        self, stage: nn.ModuleDict, x: torch.Tensor, trusted_first_conv: bool = False
    ) -> torch.Tensor:
        """
        Evaluate a native CNN stage with the optional trusted first-convolution substitution.

        Args:
            stage (nn.ModuleDict): the encoder stage whose original normalization and residual consumers are retained
            x (torch.Tensor): stage input shaped (B, C, D, H, W)
            trusted_first_conv (bool): permit substitution only for stage zero of trusted fixed-mask inference

        Returns:
            torch.Tensor: the stage's original normalized, activated and residual-added output
        """
        down = cast(blocks.ConvBlock, stage["down"])
        raw = input_conv_ops.try_first_input_convolution(
            x,
            down,
            trusted=trusted_first_conv
            and stage is self.stages[0]
            and type(down) is blocks.ConvBlock,
            training=self.training,
        )
        x_down = down(x) if raw is None else down.block[2](down.block[1](raw))
        producer = cast(blocks.ConvBlock, stage["convnext"])
        consumer = cast(blocks.ConvBlock, stage["conv"])
        if (
            pointwise_ops.pointwise_fallback_reason(
                x_down,
                producer,
                consumer,
                selected=(
                    self.use_norm_pointwise_conv_fused
                    and stage is self.stages[0]
                    and tuple(x.shape) == (4, 1, 96, 96, 96)
                ),
                training=self.training,
                input_channels=pointwise_ops.CHANNELS,
                reflected=True,
            )
            is None
        ):
            conv = cast(nn.Conv3d, producer.block[0])
            convolved = convolution.reflected_convolution(x_down, conv)
            return (
                pointwise_ops.fused_block_output(convolved, producer, consumer) + x_down
            )
        x_next = stage["convnext"](x_down)
        return stage["conv"](x_next) + x_down

    def forward(
        self, x: torch.Tensor, *, trusted_first_conv: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """
        Args:
            x (torch.Tensor): Input tensor shape (B, C, D, H, W)
            trusted_first_conv (bool): permit the tested first convolution only when supplied by the trusted paired model

        Returns:
            tuple[torch.Tensor, ...]: Four floating feature maps with decreasing spatial resolutions and channels basic_dims,
                2*basic_dims, 4*basic_dims, and 8*basic_dims. Their shapes are (B, channels, D/stride, H/stride, W/stride).
        """
        outputs: list[torch.Tensor] = []

        for index, stage in enumerate(self.stages):
            stage = cast(nn.ModuleDict, stage)
            if (
                (self.use_checkpoint or index in self.checkpoint_stages)
                and self.training
                and torch.is_grad_enabled()
            ):
                x = checkpoint.checkpoint(
                    self._forward_stage, stage, x, use_reentrant=False
                )
            else:
                x = self._forward_stage(stage, x, trusted_first_conv)
            outputs.append(x)

        return outputs[0], outputs[1], outputs[2], outputs[3]


class CNNDecoder(nn.Module):
    """Decode fused modality features with three deep supervision heads."""

    def __init__(
        self,
        num_classes: int = 4,
        basic_dims: int = 16,
        embed_dims: int = 1056,
        use_checkpoint: bool = False,
        cnn_basic_dims: int | None = None,
    ) -> None:
        """
        Args:
            num_classes (int): The number of classes
            basic_dims (int): independent stage-zero decoder width
            embed_dims (int): GSM readout channel width
            use_checkpoint (bool): Whether to enable gradient checkpointing on decoder stages.
            cnn_basic_dims (int | None): stage-zero CNN skip width; defaults to the decoder width
        """
        super().__init__()

        self.num_cls = num_classes
        self.use_checkpoint = use_checkpoint
        self.resize_reflect_selected = False
        self.final_norm_pointwise_selected = False
        self.resize_diagnostics = resize_ops.ResizeDiagnostics()

        self.basic_dims = basic_dims
        self.cnn_basic_dims = basic_dims if cnn_basic_dims is None else cnn_basic_dims
        self.stages = nn.ModuleList(
            [
                self._create_decoder_stage(
                    basic_dims * 8, basic_dims * 4, self.cnn_basic_dims * 4
                ),
                self._create_decoder_stage(
                    basic_dims * 4, basic_dims * 2, self.cnn_basic_dims * 2
                ),
                self._create_decoder_stage(
                    basic_dims * 2, basic_dims, self.cnn_basic_dims
                ),
            ]
        )

        # Project the GSM readout to the coarsest decoder width.
        self.stage_fusion = blocks.ConvBlock(
            embed_dims, basic_dims * 8, norm_affine=True
        )
        self.stage_head = nn.Conv3d(
            in_channels=basic_dims * 8, out_channels=num_classes, kernel_size=1
        )

        self.upsamples = nn.ModuleList(
            [
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True),
                nn.Upsample(scale_factor=4, mode="trilinear", align_corners=True),
                nn.Upsample(scale_factor=8, mode="trilinear", align_corners=True),
            ]
        )

    def _create_decoder_stage(
        self, in_channels: int, out_channels: int, skip_channels: int
    ) -> nn.ModuleDict:
        return nn.ModuleDict(
            {
                "fusion": FusionBlock(skip_channels, out_channels=out_channels),
                "up_reduction": blocks.ConvBlock(in_channels, out_channels),
                "cat_reduction": blocks.ConvBlock(out_channels * 2, out_channels),
                "conv": blocks.ConvBlock(
                    out_channels, out_channels, kernel_size=1, padding=0
                ),
                "seg_head": nn.Conv3d(out_channels, self.num_cls, kernel_size=1),
            }
        )

    def _decode_stage(
        self,
        stage: nn.ModuleDict,
        prev_x: torch.Tensor,
        enc_x: torch.Tensor,
        stage_index: int = 0,
    ) -> torch.Tensor:
        up_block = cast(blocks.ConvBlock, stage["up_reduction"])
        resized, conv = resize_reflect_ops.resize_for_convolution(
            prev_x,
            self.upsamples[0],
            up_block,
            self.resize_diagnostics,
            selected=True,
            fuse_reflection=self.resize_reflect_selected,
            training=self.training,
            stage=stage_index,
        )
        if conv is None:
            up_x = up_block(resized)
        else:
            convolved = F.conv3d(
                resized,
                conv.weight,
                conv.bias,
                stride=conv.stride,
                padding=0,
                dilation=conv.dilation,
                groups=conv.groups,
            )
            up_x = up_block.block[2](up_block.block[1](convolved))
        fusion_x = stage["fusion"](enc_x)
        cat_x = torch.cat((fusion_x, up_x), dim=1)
        producer = cast(blocks.ConvBlock, stage["cat_reduction"])
        consumer = cast(blocks.ConvBlock, stage["conv"])
        if (
            pointwise_ops.pointwise_fallback_reason(
                cat_x,
                producer,
                consumer,
                selected=self.final_norm_pointwise_selected and stage_index == 2,
                training=self.training,
                input_channels=2 * pointwise_ops.CHANNELS,
                reflected=False,
            )
            is None
        ):
            raw = producer.block[0](cat_x)
            return pointwise_ops.fused_block_output(raw, producer, consumer)
        return stage["conv"](stage["cat_reduction"](cat_x))

    def _decode_stage_with_logits(
        self, stage: nn.ModuleDict, prev_x: torch.Tensor, enc_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decoder_x = self._decode_stage(stage, prev_x, enc_x)
        pred = stage["seg_head"](decoder_x)
        return decoder_x, pred

    def forward(
        self, x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Args:
            x0 (torch.Tensor): masked skips shaped (B, cnn_basic_dims * 4, D, H, W).
            x1 (torch.Tensor): masked skips shaped (B, cnn_basic_dims*2 * 4, D/2, H/2, W/2).
            x2 (torch.Tensor): masked skips shaped (B, cnn_basic_dims*4 * 4, D/4, H/4, W/4).
            x3 (torch.Tensor): (B, embed_dims, D/8, H/8, W/8).

        Returns:
            tuple: Main logits shaped (B, num_cls, D, H, W). Training also returns three
                same-shaped deep-supervision tensors; evaluation returns an empty tuple.
        """
        stages = cast(Sequence[nn.ModuleDict], self.stages)
        if not self.training:
            prev_x = self.stage_fusion(x3)
            for stage_index, (stage, enc_x) in enumerate(
                zip(stages, (x2, x1, x0), strict=True)
            ):
                prev_x = self._decode_stage(stage, prev_x, enc_x, stage_index)
            return stages[-1]["seg_head"](prev_x), ()
        outputs: list[torch.Tensor] = []
        recompute = self.use_checkpoint and torch.is_grad_enabled()
        if recompute:
            fusion_x = checkpoint.checkpoint(self.stage_fusion, x3, use_reentrant=False)
        else:
            fusion_x = self.stage_fusion(x3)
        pred3 = self.stage_head(fusion_x)
        prev_x = fusion_x
        outputs.append(pred3)

        for stage, enc_x in zip(stages, (x2, x1, x0), strict=True):
            if recompute:
                decoder_x, pred = checkpoint.checkpoint(
                    self._decode_stage_with_logits,
                    stage,
                    prev_x,
                    enc_x,
                    use_reentrant=False,
                )
            else:
                decoder_x, pred = self._decode_stage_with_logits(stage, prev_x, enc_x)

            outputs.append(pred)
            prev_x = decoder_x

        pred0 = outputs[-1]
        low_res_outputs = outputs[:-1]
        deep_supervisions = [
            up(pred)
            for pred, up in zip(reversed(low_res_outputs), self.upsamples, strict=True)
        ]
        return pred0, (deep_supervisions[0], deep_supervisions[1], deep_supervisions[2])


class ModalCNNDecoder(nn.Module):
    """Decode one modality's CNN pyramid for auxiliary segmentation."""

    def __init__(
        self, num_classes: int = 4, basic_dims: int = 16, use_checkpoint: bool = False
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint

        self.stages = nn.ModuleList(
            [
                self._create_up_stage(basic_dims * 8, basic_dims * 4),
                self._create_up_stage(basic_dims * 4, basic_dims * 2),
                self._create_up_stage(basic_dims * 2, basic_dims),
            ]
        )

        self.seg_head = nn.Conv3d(
            in_channels=basic_dims,
            out_channels=num_classes,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

    def _create_up_stage(self, in_ch: int, out_ch: int) -> nn.ModuleDict:
        return nn.ModuleDict(
            {
                "upsample": nn.Upsample(
                    scale_factor=2, mode="trilinear", align_corners=True
                ),
                "up_reduction": blocks.ConvBlock(in_ch, out_ch),
                "cat_reduction": blocks.ConvBlock(out_ch * 2, out_ch),
                "conv": blocks.ConvBlock(out_ch, out_ch, kernel_size=1, padding=0),
            }
        )

    def _forward_stage(
        self, stage: nn.ModuleDict, x: torch.Tensor, enc_feat: torch.Tensor
    ) -> torch.Tensor:
        x_up = stage["upsample"](x)
        x_up = stage["up_reduction"](x_up)
        x_cat = torch.cat((x_up, enc_feat), dim=1)
        return stage["conv"](stage["cat_reduction"](x_cat))

    def forward(
        self, x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x0 (torch.Tensor): single-modality floating features, (B, basic_dims, D, H, W)
            x1 (torch.Tensor): single-modality floating features, (B, basic_dims*2, D/2, H/2, W/2)
            x2 (torch.Tensor): single-modality floating features, (B, basic_dims*4, D/4, H/4, W/4)
            x3 (torch.Tensor): single-modality floating features, (B, basic_dims*8, D/8, H/8, W/8)

        Returns:
            torch.Tensor: floating segmentation logits with shape (B, num_classes, D, H, W).
        """
        x = x3

        recompute = self.use_checkpoint and self.training and torch.is_grad_enabled()
        for stage, enc_feat in zip(self.stages, (x2, x1, x0), strict=True):
            stage = cast(nn.ModuleDict, stage)
            if recompute:
                x = checkpoint.checkpoint(
                    self._forward_stage, stage, x, enc_feat, use_reentrant=False
                )
            else:
                x = self._forward_stage(stage, x, enc_feat)

        return self.seg_head(x)


def initialize_cnn_encoder(encoder: CNNEncoder) -> None:
    encoder.apply(init_unime_conv_module)
    # Every terminal 1x1 block uses affine InstanceNorm. A zero scale starts its residual branch at zero.
    for stage in encoder.stages:
        stage = cast(nn.ModuleDict, stage)
        final_block = cast(blocks.ConvBlock, stage["conv"]).block
        norm = cast(nn.InstanceNorm3d, final_block[1])
        nn.init.zeros_(cast(torch.Tensor, norm.weight))


def initialize_cnn_decoder(decoder: nn.Module) -> None:
    """Reinitialize a decoder, including any trained channel attention gates."""
    decoder.apply(init_unime_conv_module)
    for module in decoder.modules():
        if isinstance(module, ECABlock):
            module.reset_parameters()
