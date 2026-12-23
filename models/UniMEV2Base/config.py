from dataclasses import dataclass

from models.config import ModelConfig


@dataclass(frozen=True)
class Config(ModelConfig):
    """Base native model defaults with the shared UniME-V2 geometry checks."""

    dim: int = 512
    depth: int = 12
    heads: int = 8
    cnn_width: int = 16
    decoder_width: int = 16
    injection_layers: tuple[int, ...] = (4, 6, 8, 10)
