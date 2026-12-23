from dataclasses import dataclass

from models.config import ModelConfig


@dataclass(frozen=True)
class Config(ModelConfig):
    """Medium optimized model defaults with the shared UniME-V2 geometry checks."""

    dim: int = 640
    depth: int = 12
    heads: int = 10
    cnn_width: int = 24
    decoder_width: int = 24
    injection_layers: tuple[int, ...] = (4, 6, 8, 10)
