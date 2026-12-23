from collections.abc import Mapping
from functools import partial

import torch
from torch import nn
from torch.utils import checkpoint

from models import config as shared_config
from models import checkpoints, model_contracts, segmentation
from models.UniMEV2Medium import cnn, gsm, psd_adapter, regularizer, uniencoder
from models.UniMEV2Medium import config as model_config


class Model(nn.Module):
    """Build the segmentation model with the Medium package's activation-checkpoint defaults."""

    default_checkpoint_config = {
        "encoder": False,
        "regularizer": False,
        "decoder": False,
        "tokenizer": False,
    }
    default_checkpoint_cnn_stages: tuple[int, ...] = ()
    default_checkpoint_transformer_blocks: tuple[int, ...] = ()

    def __init__(
        self,
        config: model_config.Config | None = None,
        *,
        num_classes: int | None = None,
        checkpoint_config: Mapping[str, bool] | None = None,
        checkpoint_transformer_blocks: tuple[int, ...] | None = None,
        checkpoint_cnn_stages: tuple[int, ...] | None = None,
        cnn_basic_dims: int | None = None,
        decoder_basic_dims: int | None = None,
    ) -> None:
        """
        Args:
            config (Config | None): explicit geometry, or None for this model's canonical defaults
            num_classes (int | None): output classes, defaulting to the local configuration
            checkpoint_config (Mapping[str, bool] | None): boolean CNN encoder, auxiliary, GSM/decoder and tokenizer flags
            checkpoint_transformer_blocks (tuple[int, ...] | None): blocks to recompute, or None for the package default
            checkpoint_cnn_stages (tuple[int, ...] | None): CNN stages to recompute, or None for the package default
            cnn_basic_dims (int | None): positive CNN stage-zero width override
            decoder_basic_dims (int | None): independent positive main decoder stage-zero width override
        """
        super().__init__()
        config = model_config.Config.resolve_config(
            config,
            num_classes=num_classes,
            cnn_basic_dims=cnn_basic_dims,
            decoder_basic_dims=decoder_basic_dims,
        )
        flags = shared_config.resolve_checkpoint_sections(
            self.default_checkpoint_config, checkpoint_config
        )
        shared_config.validate_segmentation_geometry(
            config, patch_error="The V2 CNN pyramid requires patch_size=8"
        )
        if checkpoint_transformer_blocks is None:
            checkpoint_transformer_blocks = self.default_checkpoint_transformer_blocks
        if checkpoint_cnn_stages is None:
            checkpoint_cnn_stages = self.default_checkpoint_cnn_stages
        self.config = config
        cnn_width = config.cnn_width
        modality_encoder = partial(
            cnn.CNNEncoder,
            basic_dims=cnn_width,
            use_checkpoint=flags["encoder"],
            checkpoint_stages=tuple(checkpoint_cnn_stages),
        )
        self.flair_encoder = modality_encoder()
        self.t1ce_encoder = modality_encoder()
        self.t1_encoder = modality_encoder()
        self.t2_encoder = modality_encoder()
        self.encoder = uniencoder.UniEncoder(
            config,
            checkpoint_blocks=tuple(checkpoint_transformer_blocks),
            use_tokenizer_checkpoint=flags["tokenizer"],
        )
        self.decoder_fuse = cnn.CNNDecoder(
            num_classes=config.num_classes,
            basic_dims=config.decoder_width,
            cnn_basic_dims=cnn_width,
            embed_dims=config.dim,
            use_checkpoint=flags["decoder"],
        )
        self.regularizer = cnn.ModalCNNDecoder(
            num_classes=config.num_classes,
            basic_dims=cnn_width,
            use_checkpoint=flags["regularizer"],
        )
        # Initialize one CNN and share its initial weights across the four modalities.
        cnn.initialize_cnn_encoder(self.flair_encoder)
        initial_state = self.flair_encoder.state_dict()
        for encoder in (self.t1ce_encoder, self.t1_encoder, self.t2_encoder):
            encoder.load_state_dict(initial_state, strict=True)
        # Fresh ECA gates already start at identity. Conv3d initialization leaves their Conv1d weights unchanged.
        self.decoder_fuse.apply(cnn.init_unime_conv_module)
        self.regularizer.apply(cnn.init_unime_conv_module)
        self.gated_fusion = gsm.GatedStreamMixer(
            embed_dims=config.dim, num_streams=config.streams
        )
        self.cnn_feature_injector = None
        if config.injection_layers:
            grid = config.grid_size
            self.cnn_feature_injector = psd_adapter.PSDAdapter(
                basic_dims=cnn_width,
                embed_dim=config.dim,
                tokens_spatial_shape=(grid, grid, grid),
                injection_layers=config.injection_layers,
            )
        self.fusion_classifier = regularizer.Regularizer(
            config.dim,
            cnn_width,
            config.num_classes,
            use_checkpoint=flags["regularizer"],
        )
        self.fusion_classifier.apply(cnn.init_unime_conv_module)
        self.use_fusion_checkpoint = flags["decoder"]

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Return the pure backbone and complete GSM state without the CNN segmentation branches."""
        state = dict(self.encoder.state_dict())
        state.update(
            {
                f"gated_fusion.{name}": tensor
                for name, tensor in self.gated_fusion.state_dict().items()
            }
        )
        return state

    def load_encoder_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """
        Strictly load the encoder and GSM weights.

        Args:
            state (Mapping[str, torch.Tensor]): exact local encoder and ``gated_fusion.`` names with matching tensor shapes
        """
        encoder_state, fusion_state = checkpoints.split_encoder_state(
            state, self.encoder_state_dict()
        )
        self.encoder.load_state_dict(encoder_state, strict=True)
        self.gated_fusion.load_state_dict(fusion_state, strict=True)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, *, return_cls_outputs: bool = False
    ) -> torch.Tensor | tuple:
        """
        The default evaluation gate preserves categorical background. For independent region heads, request
        return_cls_outputs=True and apply the region gate to all channels, including WT at index zero.

        Args:
            x (torch.Tensor): four-modality crops with shape (B, 4, crop_size, crop_size, crop_size)
            mask (torch.Tensor): boolean or 0/1 availability with shape (B, 4) and at least one visible modality per crop
            return_cls_outputs (bool): in evaluation, return raw logits and FP32 presence probabilities from one pass

        Returns:
            torch.Tensor | tuple: evaluation returns gated logits or the requested raw logits and probabilities.
                Training returns logits, four modality segmentations followed by the fusion segmentation in an auxiliary
                tuple, three deep supervision segmentations, four-modality reconstruction, and FP32 presence probabilities.
                Segmentation outputs are shaped (B, num_classes, crop_size, crop_size, crop_size). Presence probabilities
                are shaped (B, num_classes).
        """
        if return_cls_outputs and self.training:
            raise ValueError("return_cls_outputs requires evaluation mode")
        model_contracts.validate_segmentation_mask(mask, x.shape[0])
        mask = mask.to(device=x.device, dtype=x.dtype)
        features = [
            self.flair_encoder(x[:, 0:1]),
            self.t1ce_encoder(x[:, 1:2]),
            self.t1_encoder(x[:, 2:3]),
            self.t2_encoder(x[:, 3:4]),
        ]
        scale_features = tuple(
            torch.stack([feature[stage] for feature in features], dim=1)
            for stage in range(4)
        )
        layer_injections = None
        if self.cnn_feature_injector is not None:
            layer_injections = self.cnn_feature_injector(scale_features, mask)
        streams, reduced_tokens = self.encoder(
            segmentation.mask_modalities(x.unsqueeze(2), mask),
            return_streams=True,
            layer_injections=layer_injections,
        )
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
        shallow = [
            segmentation.mask_modalities(feature, mask)
            for feature in scale_features[:3]
        ]
        logits, deep = self.decoder_fuse(*shallow, fusion)
        if self.training:
            auxiliary = tuple(self.regularizer(*feature) for feature in features)
            fusion_segmentation, reconstruction, probabilities = self.fusion_classifier(
                fusion
            )
            return (
                logits,
                (*auxiliary, fusion_segmentation),
                deep,
                reconstruction,
                probabilities,
            )
        probabilities = self.fusion_classifier.forward_cls_head(fusion)
        if return_cls_outputs:
            return logits, probabilities
        return segmentation.apply_classification_gate(logits, probabilities)
