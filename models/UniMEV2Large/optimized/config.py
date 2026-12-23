from dataclasses import dataclass

from models.config import ModelConfig


@dataclass(frozen=True)
class Config(ModelConfig):
    """Large optimized model defaults with the shared UniME-V2 geometry checks."""

    dim: int = 768
    depth: int = 12
    heads: int = 12
    cnn_width: int = 32
    decoder_width: int = 32
    injection_layers: tuple[int, ...] = (4, 6, 8, 10)
