from collections.abc import Mapping, Sequence
from typing import cast

import torch
from torch import nn
from torch.utils import checkpoint

from models import config as model_settings, model_contracts
from models.optimized import segmentation
from models.optimized.attention import DEFAULT_ATTENTION_BACKEND
from models.segmentation import apply_classification_gate, mask_modalities
from models.UniMEV2Medium.optimized import (
    attention,
    blocks,
    cnn,
    gsm,
    psd_adapter,
    regularizer,
    uniencoder,
)
from models.UniMEV2Medium.optimized import config as model_config


class Model(nn.Module):
    """Build UniMEV2Medium segmentation and configure its inference operators."""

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
        attention_backend: str = DEFAULT_ATTENTION_BACKEND,
    ) -> None:
        """
        Args:
            config (Config | None): explicit local configuration, or None for the canonical defaults
            num_classes (int | None): output classes, defaulting to the local configuration
            checkpoint_config (Mapping[str, bool] | None): CNN encoder, auxiliary, GSM/decoder, and tokenizer flags
            checkpoint_transformer_blocks (tuple[int, ...] | None): blocks to recompute; None selects this model's default
            checkpoint_cnn_stages (tuple[int, ...] | None): CNN stages to recompute; None selects this model's default
            cnn_basic_dims (int | None): positive CNN stage-zero width override
            decoder_basic_dims (int | None): independent positive main decoder stage-zero width override
            attention_backend (str): local attention choice fixed before compilation
        """
        super().__init__()
        config = model_config.Config.resolve_config(
            config,
            num_classes=num_classes,
            cnn_basic_dims=cnn_basic_dims,
            decoder_basic_dims=decoder_basic_dims,
        )
        flags = model_settings.resolve_checkpoint_sections(
            {
                "encoder": False,
                "regularizer": False,
                "decoder": False,
                "tokenizer": False,
            },
            checkpoint_config,
        )
        model_settings.validate_segmentation_geometry(
            config,
            patch_error="UniMEV2 segmentation uses the V2 CNN pyramid geometry and requires patch_size=8",
        )
        checkpoint_blocks = (
            ()
            if checkpoint_transformer_blocks is None
            else tuple(checkpoint_transformer_blocks)
        )
        checkpoint_stages = (
            () if checkpoint_cnn_stages is None else tuple(checkpoint_cnn_stages)
        )
        self.config = config
        self.flair_encoder = cnn.CNNEncoder(
            basic_dims=config.cnn_width,
            use_checkpoint=flags["encoder"],
            checkpoint_stages=checkpoint_stages,
        )
        self.t1ce_encoder = cnn.CNNEncoder(
            basic_dims=config.cnn_width,
            use_checkpoint=flags["encoder"],
            checkpoint_stages=checkpoint_stages,
        )
        self.t1_encoder = cnn.CNNEncoder(
            basic_dims=config.cnn_width,
            use_checkpoint=flags["encoder"],
            checkpoint_stages=checkpoint_stages,
        )
        self.t2_encoder = cnn.CNNEncoder(
            basic_dims=config.cnn_width,
            use_checkpoint=flags["encoder"],
            checkpoint_stages=checkpoint_stages,
        )
        self.encoder = uniencoder.UniEncoder(
            config,
            use_tokenizer_checkpoint=flags["tokenizer"],
            checkpoint_blocks=checkpoint_blocks,
        )
        self.decoder_fuse = cnn.CNNDecoder(
            num_classes=config.num_classes,
            basic_dims=config.decoder_width,
            cnn_basic_dims=config.cnn_width,
            embed_dims=config.dim,
            use_checkpoint=flags["decoder"],
        )
        self.regularizer = cnn.ModalCNNDecoder(
            num_classes=config.num_classes,
            basic_dims=config.cnn_width,
            use_checkpoint=flags["regularizer"],
        )
        # Initialize one modality CNN and copy its exact state into the other modalities.
        cnn.initialize_cnn_encoder(self.flair_encoder)
        initial_state = self.flair_encoder.state_dict()
        for encoder in (self.t1ce_encoder, self.t1_encoder, self.t2_encoder):
            encoder.load_state_dict(initial_state, strict=True)
        self.decoder_fuse.apply(cnn.init_unime_conv_module)
        self.regularizer.apply(cnn.init_unime_conv_module)
        self.gated_fusion = gsm.GatedStreamMixer(
            embed_dims=config.dim,
            num_streams=config.streams,
        )
        self.cnn_feature_injector = None
        if config.injection_layers:
            self.cnn_feature_injector = psd_adapter.PSDAdapter(
                basic_dims=config.cnn_width,
                embed_dim=config.dim,
                tokens_spatial_shape=(
                    config.grid_size,
                    config.grid_size,
                    config.grid_size,
                ),
                injection_layers=config.injection_layers,
            )
        self.fusion_classifier = regularizer.Regularizer(
            config.dim,
            config.cnn_width,
            config.num_classes,
            use_checkpoint=flags["regularizer"],
        )
        self.fusion_classifier.apply(cnn.init_unime_conv_module)
        self.use_fusion_checkpoint = flags["decoder"]
        self.inference_mask: tuple[bool, bool, bool, bool] | None = None
        self.tensor_mask_inference_ready = False
        self.input_channels_last_3d = False
        self.set_attention_backend(attention_backend)
        self.fastpath_geometry_supported = (
            config.crop_size,
            config.cnn_width,
            config.decoder_width,
        ) == (
            96,
            24,
            24,
        )
        canonical_encoder = model_config.Config.canonical_geometry(config)
        self.fixed_mask_first_conv_supported = (
            canonical_encoder and self.fastpath_geometry_supported
        )
        self._omit_zero_width_reflections()

    def set_inference_mask(self, mask: Sequence[bool] | None) -> None:
        """
        Select one independent evaluation mask and omit its hidden modality CNNs.

        Args:
            mask (Sequence[bool] | None): four Python booleans ordered FLAIR, T1ce, T1, T2, with at least one visible. None
                restores the general path for batches with different masks. No image features are retained.
        """
        self.inference_mask = segmentation.fixed_modalities(mask)
        self._set_inference_fastpaths(self.inference_mask is not None)
        self.tensor_mask_inference_ready = False

    def setup_tensor_mask_inference(self) -> None:
        """Prepare one evaluation instance for every runtime mask without changing its FP32 parameters."""
        segmentation.check_inference_parameters(self)
        self._set_inference_fastpaths(True)
        self.inference_mask = None
        self.tensor_mask_inference_ready = True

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
        Load matching encoder and GSM tensors after checking every key, shape, and dtype.

        Args:
            state (Mapping[str, torch.Tensor]): exact local encoder and ``gated_fusion.`` names with matching shapes/dtypes
        """
        encoder_state, fusion_state = segmentation.split_encoder_state(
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
            x (torch.Tensor): four-modality crops shaped (B, 4, crop_size, crop_size, crop_size)
            mask (torch.Tensor): boolean or 0/1 availability shaped (B, 4), with at least one visible modality per crop
            return_cls_outputs (bool): return raw evaluation logits and FP32 presence probabilities from one pass

        Returns:
            torch.Tensor | tuple: gated evaluation logits or a pair of raw logits and FP32 presence probabilities.
                Training returns main logits, five auxiliary segmentations, three deep supervisions, MRI reconstruction,
                and FP32 class-presence probabilities. Segmentation logits are shaped (B, K, D, H, W), reconstruction
                is shaped (B, 4, D, H, W), and presence probabilities are shaped (B, K).
        """
        if return_cls_outputs and self.training:
            raise ValueError("return_cls_outputs requires evaluation mode")
        fixed_mask = None if self.training else self.inference_mask
        if fixed_mask is None:
            model_contracts.validate_segmentation_mask(mask, x.shape[0])
        else:
            segmentation.validate_fixed_mask(mask, x.shape[0], fixed_mask)
        return self._forward_masked(
            x, mask, fixed_mask, return_cls_outputs=return_cls_outputs
        )

    def forward_tensor_mask(
        self, images: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate every modality combination through one fixed-B4 compiled callable.

        Call setup_tensor_mask_inference once before compilation. The caller supplies one of the fifteen nonempty boolean masks;
        this boundary checks tensor metadata and flags without reading mask values. All four CNNs run on the original input
        channels on every call. Input, shallow-feature, and post-projection PSD masking use masks as tensor data, including for
        ALL. No image features or outputs are retained between calls.

        Args:
            images (torch.Tensor): floating MRI crops shaped (4, 4, crop_size, crop_size, crop_size)
            masks (torch.Tensor): boolean availability shaped (4, 4), on the image device, ordered FLAIR, T1ce, T1, T2

        Returns:
            tuple[torch.Tensor, torch.Tensor]: raw logits (4, K, D, H, W) and FP32 presence probabilities (4, K)
        """
        if self.training or not self.tensor_mask_inference_ready:
            raise ValueError("prepare tensor-mask inference in evaluation mode")
        segmentation.validate_window_batch(images, masks, self.config.crop_size)
        logits, probabilities = self._forward_masked(
            images,
            masks,
            fixed_mask=None,
            return_cls_outputs=True,
            trusted_first_conv=True,
        )
        return logits.float(), probabilities.float()

    def forward_fixed_mask(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run one fresh paired forward for a homogeneous mask validated by the caller.

        Call ``set_inference_mask`` with the same four booleans before compiling this bound method. The caller must establish
        that every row of ``mask`` equals that tuple before entering its repeated window loop. This trusted entry point checks
        shapes and execution flags without reading tensor values or synchronizing a device. Use ordinary ``forward`` when
        accepting masks whose values have not already been validated.

        Args:
            x (torch.Tensor): MRI crops shaped (B, 4, crop_size, crop_size, crop_size), following the caller's dtype
            mask (torch.Tensor): previously validated availability shaped (B, 4), matching the selected fixed tuple

        Returns:
            tuple[torch.Tensor, torch.Tensor]: raw segmentation logits (B, K, D, H, W) and FP32 presence probabilities (B, K).
                Every call recomputes its visible CNN features and all four transformer streams.
        """
        if self.training:
            raise ValueError("fixed-mask paired inference requires evaluation mode")
        fixed_mask = self.inference_mask
        if fixed_mask is None:
            raise ValueError(
                "select an independent inference mask before fixed-mask inference"
            )
        segmentation.validate_fixed_mask(mask, x.shape[0])
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            self._forward_masked(
                x,
                mask,
                fixed_mask,
                return_cls_outputs=True,
                trusted_first_conv=self.fixed_mask_first_conv_supported,
            ),
        )

    def _forward_masked(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        fixed_mask: tuple[bool, bool, bool, bool] | None,
        *,
        return_cls_outputs: bool,
        trusted_first_conv: bool = False,
    ) -> torch.Tensor | tuple:
        """
        Compute the model after the public or trusted boundary establishes the mask contract.

        Args:
            x (torch.Tensor): four MRI crops shaped (B, 4, D, H, W)
            mask (torch.Tensor): validated availability shaped (B, 4), converted to the input device and dtype
            fixed_mask (tuple[bool, bool, bool, bool] | None): homogeneous evaluation mask, or None for the general path
            return_cls_outputs (bool): return paired raw logits and FP32 presence probabilities in evaluation
            trusted_first_conv (bool): permit the first-convolution fast path for visible CNNs in fixed-mask inference

        Returns:
            torch.Tensor | tuple: the training or evaluation outputs described by forward
        """
        if self.input_channels_last_3d:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        mask = mask.to(device=x.device, dtype=x.dtype)
        encoders = (
            self.flair_encoder,
            self.t1ce_encoder,
            self.t1_encoder,
            self.t2_encoder,
        )
        features = []
        for index, encoder in enumerate(encoders):
            if fixed_mask is not None and not fixed_mask[index]:
                features.append(None)
            else:
                modality = x.narrow(1, index, 1)
                features.append(
                    encoder(modality, trusted_first_conv=trusted_first_conv)
                )
        if fixed_mask is not None and not all(fixed_mask):
            visible_features = next(
                feature for feature in features if feature is not None
            )
            # Hidden modalities share local zero storage; no feature survives this forward call.
            zero_features = tuple(torch.zeros_like(scale) for scale in visible_features)
            features = [
                feature if feature is not None else zero_features
                for feature in features
            ]
        scale_features = tuple(
            torch.stack([feature[stage] for feature in features], dim=1)
            for stage in range(4)
        )
        layer_injections = None
        if self.cnn_feature_injector is not None:
            layer_injections = self.cnn_feature_injector(scale_features, mask)
        streams, reduced_tokens = self.encoder(
            mask_modalities(x.unsqueeze(2), mask),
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
        if fixed_mask is None:
            shallow = [mask_modalities(feature, mask) for feature in scale_features[:3]]
        else:
            # Hidden slots are already zero. Retain multiplication's dtype promotion before flattening the streams.
            shallow = [
                feature.to(
                    dtype=torch.promote_types(feature.dtype, mask.dtype)
                ).flatten(1, 2)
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
        return apply_classification_gate(logits, probabilities)

    def _omit_zero_width_reflections(self) -> None:
        """Omit reflection padding for pointwise convolutions whose padding width is zero."""
        pointwise_blocks = [self.fusion_classifier.input_projection]
        for network in (
            self.flair_encoder,
            self.t1ce_encoder,
            self.t1_encoder,
            self.t2_encoder,
            self.decoder_fuse,
            self.fusion_classifier,
        ):
            for stage in network.stages:
                projection = cast(nn.ModuleDict, stage)["conv"]
                pointwise_blocks.append(cast(blocks.ConvBlock, projection))
        for projection in pointwise_blocks:
            cast(nn.Conv3d, projection.block[0]).padding_mode = "zeros"

    def _set_inference_fastpaths(self, fastpaths_selected: bool) -> None:
        """Configure inference operators independently of the runtime modality mask."""
        enabled = fastpaths_selected and self.fastpath_geometry_supported
        self.decoder_fuse.resize_reflect_selected = enabled
        self.decoder_fuse.final_norm_pointwise_selected = enabled
        last_stage = cast(nn.ModuleDict, self.decoder_fuse.stages[2])
        fusion = cast(cnn.FusionBlock, last_stage["fusion"])
        cast(blocks.ConvBlock, fusion.block[1]).use_main_reflect_gather = enabled
        for encoder in (
            self.flair_encoder,
            self.t1ce_encoder,
            self.t1_encoder,
            self.t2_encoder,
        ):
            first_stage = cast(nn.ModuleDict, encoder.stages[0])
            cast(
                blocks.ConvBlock, first_stage["convnext"]
            ).use_main_reflect_gather = enabled
            encoder.use_norm_pointwise_conv_fused = enabled
        self.fusion_classifier.resize_all_selected = enabled
        self.fusion_classifier.cls_pool_before_affine_selected = enabled
        self.fusion_classifier.final_norm_pointwise_selected = enabled
        self.fusion_classifier.resize_reflect_selected = enabled
        self.fusion_classifier.cls_reflect_gather_selected = enabled
        for block in self.encoder.blocks:
            block = cast(blocks.EVABlock, block)
            block.attn_connection.use_mhc_mix_all = fastpaths_selected
            block.mlp_connection.use_mhc_mix_all = fastpaths_selected

    def prepare_fast_eval(self):
        """
        Enable guarded inference kernels after loading or refreshing FP32 parameters.

        Returns:
            Model: this evaluation model; parameter objects and their storage are preserved
        """
        self.eval()
        self.setup_tensor_mask_inference()
        return self

    def set_attention_backend(self, name: str) -> None:
        """Choose the local inference attention implementation before creating a fresh compiled instance."""
        attention.configure_attention(self, name)
