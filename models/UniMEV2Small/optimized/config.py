from dataclasses import dataclass

from models.config import ModelConfig


@dataclass(frozen=True)
class Config(ModelConfig):
    """Small optimized model defaults with the shared UniME-V2 geometry checks."""

    dim: int = 384
    depth: int = 8
    heads: int = 6
    cnn_width: int = 16
    decoder_width: int = 16
    injection_layers: tuple[int, ...] = (1, 3, 5, 7)
