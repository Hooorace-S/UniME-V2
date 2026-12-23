import dataclasses
import math
from collections.abc import Mapping
from typing import Literal, Self


def validate_patch_grid(crop_size: int, patch_size: int) -> None:
    """Require complete patches in each spatial dimension, including for standalone mask sampling."""
    if type(crop_size) is not int or type(patch_size) is not int:
        raise ValueError("crop_size and patch_size must be integers")
    if crop_size <= 0 or patch_size <= 0 or crop_size % patch_size:
        raise ValueError("crop_size must be positive and divisible by patch_size")


def validate_masking(
    crop_size: int, patch_size: int, max_masked_modalities: int, patch_mask_ratio: float
) -> None:
    """Check the patch grid and the standalone masker's inclusive sampling limits."""
    validate_patch_grid(crop_size, patch_size)
    if type(max_masked_modalities) is not int or not 0 <= max_masked_modalities <= 3:
        raise ValueError("max_masked_modalities must be one of 0, 1, 2, 3")
    if not 0.0 <= patch_mask_ratio <= 1.0:
        raise ValueError("patch_mask_ratio must lie in [0, 1]")


def validate_layer_indices(
    indices: tuple[int, ...] | None,
    count: int,
    *,
    message: str,
    required_count: int | None = None,
) -> None:
    """Validate zero-based layer selections. An empty selection disables the corresponding feature."""
    if indices is None or len(indices) == 0:
        return
    if (
        (required_count is not None and len(indices) != required_count)
        or len(set(indices)) != len(indices)
        or any(type(index) is not int or not 0 <= index < count for index in indices)
    ):
        raise ValueError(message)


def resolve_checkpoint_sections(
    defaults: dict[str, bool], overrides: Mapping[str, bool] | None
) -> dict[str, bool]:
    """Apply per-section activation checkpoint overrides without mutating the package defaults."""
    sections = defaults.copy()
    if overrides is None:
        return sections
    unknown = set(overrides) - sections.keys()
    if unknown:
        raise ValueError(f"Unknown activation-checkpoint sections: {sorted(unknown)}")
    sections.update({name: bool(value) for name, value in overrides.items()})
    return sections


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    """
    Shared geometry and checks for the eight package-local, frozen Config dataclasses.

    Each package declares its encoder, CNN and decoder defaults. Keeping the field order here preserves
    positional construction and the configuration fields recorded in training snapshots.

    Args:
        crop_size (int): cubic volume size for tokenization
        patch_size (int): cubic patch size, restricted to powers of two
        dim (int): shared token width
        depth (int): number of transformer blocks
        heads (int): number of attention heads
        norm (str): RMSNorm architecture identifier recorded in checkpoints
        cnn_width (int): first CNN stage width; later stages use 2, 4, and 8 times this width
        decoder_width (int): independent main decoder stage-zero width
        injection_layers (tuple[int, ...]): optional four block indices for V2 PSD additions, ordered fine-to-coarse
        num_classes (int): segmentation output width, including background only for categorical supervision
        registers (int): prefix register tokens, excluded from rotary position embedding
        drop_path (float): maximum stochastic depth probability
        layer_scale (float): initial scale for both residual branches
        connection (str): mHC-Lite architecture identifier recorded in checkpoints
        streams (int): four initial MRI streams, ordered FLAIR, T1ce, T1, and T2
    """

    crop_size: int = 96
    patch_size: int = 8
    dim: int = 512
    depth: int = 12
    heads: int = 8
    norm: Literal["rmsnorm"] = "rmsnorm"
    cnn_width: int = 16
    decoder_width: int = 16
    injection_layers: tuple[int, ...] = (4, 6, 8, 10)
    num_classes: int = 5
    registers: int = 4
    drop_path: float = 0.2
    layer_scale: float = 0.1
    connection: Literal["mhc_lite"] = "mhc_lite"
    streams: int = 4

    _decoder_follows_cnn = True

    def __post_init__(self) -> None:
        validate_patch_grid(self.crop_size, self.patch_size)
        if self.patch_size & (self.patch_size - 1):
            raise ValueError(
                "patch_size must be a power of two for the reconstruction decoder"
            )
        if (
            any(
                type(size) is not int or size <= 0
                for size in (self.dim, self.depth, self.heads)
            )
            or self.dim % self.heads
        ):
            raise ValueError(
                "dim/depth/heads must be positive and dim must be divisible by heads"
            )
        if self.dim // self.heads < 6:
            raise ValueError(
                "each head needs at least six channels for the retained 3D RoPE"
            )
        if type(self.num_classes) is not int or self.num_classes < 2:
            raise ValueError("num_classes must be an integer of at least two")
        if type(self.registers) is not int or self.registers < 0:
            raise ValueError("registers must be a nonnegative integer")
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError("drop_path must lie in [0, 1)")
        if not math.isfinite(self.layer_scale) or self.layer_scale < 0:
            raise ValueError("layer_scale must be finite and nonnegative")
        if type(self.streams) is not int or (
            self.norm,
            self.connection,
            self.streams,
        ) != ("rmsnorm", "mhc_lite", 4):
            raise ValueError(
                "UniME-V2 requires norm='rmsnorm', connection='mhc_lite' and four MRI streams"
            )
        if any(
            type(width) is not int or width <= 0
            for width in (self.cnn_width, self.decoder_width)
        ):
            raise ValueError("CNN and decoder widths must be positive integers")
        layers = tuple(self.injection_layers)
        validate_layer_indices(
            layers,
            self.depth,
            required_count=4,
            message="injection_layers must contain four unique transformer block indices",
        )
        object.__setattr__(self, "injection_layers", layers)

    def validate_input_shape(self, shape: tuple[int, ...]) -> None:
        """Check the unmasked crop before a broadcast could conceal a missing modality or spatial dimension."""
        expected = (self.streams, self.crop_size, self.crop_size, self.crop_size)
        if shape[1:] != expected:
            raise ValueError(f"expected input (B, {expected}), got {tuple(shape)}")

    @property
    def grid_size(self) -> int:
        return self.crop_size // self.patch_size

    @classmethod
    def resolve_config(
        cls,
        config: Self | None,
        *,
        num_classes: int | None = None,
        cnn_basic_dims: int | None = None,
        decoder_basic_dims: int | None = None,
    ) -> Self:
        """Use the package defaults or override only the requested fields of an explicit configuration.

        An explicit CNN width also sets the decoder width unless the caller supplies both widths or the
        package keeps an independent decoder width. Passing a configuration without overrides preserves its identity.
        """
        resolved = cls() if config is None else config
        if decoder_basic_dims is None and cls._decoder_follows_cnn:
            decoder_basic_dims = cnn_basic_dims
        overrides = {
            name: value
            for name, value in (
                ("num_classes", num_classes),
                ("cnn_width", cnn_basic_dims),
                ("decoder_width", decoder_basic_dims),
            )
            if value is not None
        }
        return dataclasses.replace(resolved, **overrides) if overrides else resolved

    @classmethod
    def canonical_geometry(cls, config: "ModelConfig") -> bool:
        """Check the encoder dimensions required by this package's optimized operators."""
        fields = ("crop_size", "patch_size", "dim", "depth", "heads", "registers")
        return all(getattr(config, name) == getattr(cls, name) for name in fields)


def validate_segmentation_geometry(config: ModelConfig, *, patch_error: str) -> None:
    """Enforce the three CNN downsampling stages only when building segmentation models."""
    if config.patch_size != 8:
        raise ValueError(patch_error)
    if config.grid_size < 2:
        raise ValueError(
            "Segmentation requires crop_size of at least 16 for normalization at the coarsest scale"
        )
