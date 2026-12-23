from __future__ import annotations

import argparse
import dataclasses
import typing

from models import config as architecture
from models import model_contracts
from source.config import common


CompileMode = typing.Literal["default", "reduce-overhead", "max-autotune"]


@dataclasses.dataclass
class PretrainConfig(common.RunConfig):
    """Configure masked reconstruction, accumulation, and EMA validation for a retained encoder."""

    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    use_unlabeled_data: bool = False
    model_name: str = "UniMEV2Base"
    uni_encoder_size: str = dataclasses.field(init=False)
    mask_ratio: float = 0.75
    num_mask_modalities: int = 1
    log_root: str = "runs/pretrain"
    base_lr: float = 0.0005
    iter_per_epoch: int = 500
    mse_weight: float = 1.0
    l1_weight: float = 0.0
    compile_mode: CompileMode = "default"
    ema_validate_interval: int = 1
    ema_validate_start_epoch: int = 500
    ema_batch_size: int = 2
    checkpoint_transformer_blocks: tuple[int, ...] = ()
    checkpoint_decoder: bool = False
    checkpoint_tokenizer: bool = False
    stage: str = "pretrain"

    def __post_init__(self) -> None:
        common.validate_run_config(self)
        self.uni_encoder_size, model_config = model_contracts.resolve_model_config(
            self.model_name
        )
        if self.crop_size % model_config.patch_size:
            raise ValueError(
                f"crop_size must be divisible by the model patch size ({model_config.patch_size})"
            )
        if (
            not 0 < self.mask_ratio < 1
            or type(self.num_mask_modalities) is not int
            or not 0 <= self.num_mask_modalities < 4
        ):
            raise ValueError(
                "mask_ratio must be in (0, 1), and num_mask_modalities in [0, 3]"
            )
        common.validate_loss_weights(
            mse_weight=self.mse_weight, l1_weight=self.l1_weight
        )
        common.validate_counts(
            1,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            ema_validate_interval=self.ema_validate_interval,
            ema_batch_size=self.ema_batch_size,
        )
        common.validate_counts(
            0, ema_validate_start_epoch=self.ema_validate_start_epoch
        )
        architecture.validate_layer_indices(
            self.checkpoint_transformer_blocks,
            model_config.depth,
            message="checkpoint_transformer_blocks must contain unique valid transformer indices",
        )


def parse_args(argv: typing.Sequence[str] | None = None) -> PretrainConfig:
    """Parse and validate the complete pretrain command configuration."""
    parser = common.training_parser(
        description="Pretrain one of the four UniMEV2 encoders with masked reconstruction."
    )
    parser.add_argument(
        "--use-unlabeled",
        dest="use_unlabeled_data",
        help="Use pretrain_ext.txt with eligible MRI-only scans. The default is pretrain.txt.",
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--accumulation-steps",
        dest="gradient_accumulation_steps",
        type=int,
    )
    parser.add_argument("--patch-mask-ratio", dest="mask_ratio", type=float)
    parser.add_argument(
        "--max-masked-modalities",
        dest="num_mask_modalities",
        type=int,
    )
    parser.add_argument("--compile-mode", choices=typing.get_args(CompileMode))
    parser.add_argument("--mse-weight", type=float)
    parser.add_argument("--l1-weight", type=float)
    parser.add_argument("--val-every", dest="ema_validate_interval", type=int)
    parser.add_argument(
        "--val-start",
        dest="ema_validate_start_epoch",
        type=int,
    )
    parser.add_argument("--val-batch-size", dest="ema_batch_size", type=int)
    parser.add_argument(
        "--checkpoint-transformer-blocks", nargs="*", action=common.CheckpointIndices
    )
    parser.add_argument("--checkpoint-decoder", action=argparse.BooleanOptionalAction)
    parser.add_argument("--checkpoint-tokenizer", action=argparse.BooleanOptionalAction)
    return common.parse_config(
        parser, PretrainConfig, argv, worker_defaults=("val_num_workers",)
    )
