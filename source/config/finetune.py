from __future__ import annotations

import argparse
import dataclasses
from functools import cached_property
import json
from pathlib import Path
import typing

import models
from models import config as architecture
from models import model_contracts
from source.evaluation import planning
from source.config import common


@dataclasses.dataclass
class TrainingConfig(common.RunConfig):
    """Configure the complete segmentation training, validation, and final-test workflow."""

    model_name: str = "UniMEV2Base"
    uni_encoder_size: str = dataclasses.field(init=False)
    cnn_basic_dims: int | None = None
    decoder_basic_dims: int | None = None
    num_classes: int = dataclasses.field(init=False)
    crop_mode: str | None = None
    augmentation: str | None = None
    encoder_checkpoint: str = ""
    from_scratch: bool = dataclasses.field(init=False)
    region_supervision: bool = False
    lambda_cls: float = 1.0
    val_window_batch_size: int | None = None
    eval_window_batch_size: int | None = None
    window_batch_size: int = 4
    val_mixed_precision: common.MixedPrecision | None = None
    eval_mixed_precision: common.MixedPrecision | None = None
    checkpoint_encoder: bool | None = None
    checkpoint_regularizer: bool | None = None
    checkpoint_decoder: bool | None = None
    checkpoint_tokenizer: bool | None = None
    checkpoint_transformer_blocks: tuple[int, ...] | None = None
    checkpoint_cnn_stages: tuple[int, ...] | None = None
    fusion_loss_weight: float = 1.0
    deep_supervision_weight: float = 1.0
    auxiliary_loss_weight: float = 1.0
    reconstruction_loss_weight: float = 1.0
    reconstruction_mse_weight: float = 1.0
    reconstruction_l1_weight: float = 0.0
    eval_num_workers: int = 2
    eval_prefetch_factor: int = 1
    eval_pin_memory: bool = False
    top_k: int = 3
    val_start: int = 460
    val_every: int = 20
    test: bool = True
    tta: bool = True
    overlap: float = 0.5
    attention_backend: str = "sdpa"
    evaluation_plan: str = "auto"
    evaluation_data_root: str | None = None
    ucsf_data_root: str | None = None
    ssa_data_root: str | None = None
    stage: str = "finetune"

    def __post_init__(self) -> None:
        if self.augmentation is None and not self.resume_state:
            self.augmentation = "basic"
        if self.augmentation not in (None, "basic", "extensive"):
            raise ValueError("augmentation must be basic or extensive")
        if self.augmentation == "extensive" and self.device == "cpu":
            raise ValueError("Extensive augmentation requires CUDA")
        dataset = common.validate_run_config(self)
        self.num_classes = dataset.num_classes
        common.validate_counts(
            0, eval_num_workers=self.eval_num_workers, val_start=self.val_start
        )
        common.validate_counts(
            1,
            eval_prefetch_factor=self.eval_prefetch_factor,
            val_every=self.val_every,
            top_k=self.top_k,
        )
        self.uni_encoder_size, model_config = model_contracts.resolve_model_config(
            self.model_name,
            cnn_basic_dims=self.cnn_basic_dims,
            decoder_basic_dims=self.decoder_basic_dims,
        )
        model = models.get_model(self.model_name)
        defaults = {
            **model.default_checkpoint_config,
            "transformer_blocks": model.default_checkpoint_transformer_blocks,
            "cnn_stages": model.default_checkpoint_cnn_stages,
        }
        for section, default in defaults.items():
            field = f"checkpoint_{section}"
            if getattr(self, field) is None:
                setattr(self, field, default)
        architecture.validate_layer_indices(
            self.checkpoint_transformer_blocks,
            model_config.depth,
            message="checkpoint_transformer_blocks must contain unique valid transformer indices",
        )
        architecture.validate_layer_indices(
            self.checkpoint_cnn_stages,
            4,
            message="checkpoint_cnn_stages must contain unique integer indices in [0, 4)",
        )
        if self.crop_mode is None:
            self.crop_mode = "rand-pos"
        if self.crop_mode not in {"rand", "rand-pos"}:
            raise ValueError("crop_mode must be rand or rand-pos")
        self.from_scratch = not (self.encoder_checkpoint or self.resume_state)
        common.validate_loss_weights(
            fusion_loss_weight=self.fusion_loss_weight,
            deep_supervision_weight=self.deep_supervision_weight,
            auxiliary_loss_weight=self.auxiliary_loss_weight,
            reconstruction_loss_weight=self.reconstruction_loss_weight,
            lambda_cls=self.lambda_cls,
        )
        common.validate_loss_weights(
            reconstruction_mse_weight=self.reconstruction_mse_weight,
            reconstruction_l1_weight=self.reconstruction_l1_weight,
        )
        if not 0 <= self.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        if self.val_window_batch_size is None:
            self.val_window_batch_size = self.window_batch_size
        if self.eval_window_batch_size is None:
            self.eval_window_batch_size = self.window_batch_size
        common.validate_counts(
            1,
            val_window_batch_size=self.val_window_batch_size,
            eval_window_batch_size=self.eval_window_batch_size,
        )

    @cached_property
    def resume_snapshot(self) -> tuple[Path, dict[str, typing.Any]] | None:
        """Use the same snapshot for model construction and state restoration."""
        if not self.resume_state:
            return None
        snapshot = Path(self.resume_state).expanduser().resolve(strict=True)
        path = snapshot / "training_state.json"
        marker = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(marker, dict):
            raise ValueError(f"{path} must contain a training state object")
        return snapshot, marker

    def resolve_resume_augmentation(self) -> Path | None:
        """Validate or inherit the saved mode and return the snapshot directory."""
        if self.resume_snapshot is None:
            return None
        snapshot, marker = self.resume_snapshot
        saved = marker.get("training_config")
        mode = saved.get("augmentation") if isinstance(saved, dict) else None
        if mode not in ("basic", "extensive"):
            raise ValueError(
                f"{snapshot}/training_state.json must record "
                "training_config.augmentation as basic or extensive"
            )
        if self.augmentation is not None and self.augmentation != mode:
            raise ValueError(
                f"Cannot resume with augmentation={self.augmentation!r}. "
                f"The saved mode is {mode!r}."
            )
        if mode == "extensive" and self.device == "cpu":
            raise ValueError("Extensive augmentation requires CUDA")
        self.augmentation = mode
        return snapshot


def parse_args(argv: typing.Sequence[str] | None = None) -> TrainingConfig:
    """Parse and validate the complete finetune command configuration."""
    parser = common.training_parser(
        description="Fine-tune one of the four UniMEV2 segmentation models."
    )
    test_loader = parser.add_argument_group("test loader")
    test_loader.add_argument("--eval-num-workers", type=int)
    test_loader.add_argument("--eval-prefetch-factor", type=int)
    test_loader.add_argument("--eval-pin-memory", action=argparse.BooleanOptionalAction)
    planning.add_evaluation_plan_arguments(parser)
    parser.add_argument("--cnn-basic-dims", type=int)
    parser.add_argument("--decoder-basic-dims", type=int)
    parser.add_argument("--crop-mode", choices=("rand", "rand-pos"))
    parser.add_argument(
        "--augmentation",
        choices=("basic", "extensive"),
        help="New runs use basic by default. Extensive requires CUDA. "
        "Resume inherits the saved mode.",
    )
    parser.add_argument("--pretrained", dest="encoder_checkpoint")
    parser.add_argument(
        "--region-supervision",
        action=argparse.BooleanOptionalAction,
        help="Supervise overlapping WT, TC, ET, and RC where available",
    )
    for name in ("encoder", "regularizer", "decoder", "tokenizer"):
        parser.add_argument(
            f"--checkpoint-{name}", action=argparse.BooleanOptionalAction
        )
    parser.add_argument(
        "--checkpoint-transformer-blocks", nargs="*", action=common.CheckpointIndices
    )
    parser.add_argument(
        "--checkpoint-cnn-stages", nargs="*", action=common.CheckpointIndices
    )
    parser.add_argument("--fusion-weight", dest="fusion_loss_weight", type=float)
    parser.add_argument("--deep-weight", dest="deep_supervision_weight", type=float)
    parser.add_argument("--auxiliary-weight", dest="auxiliary_loss_weight", type=float)
    parser.add_argument(
        "--reconstruction-weight", dest="reconstruction_loss_weight", type=float
    )
    parser.add_argument("--mse-weight", dest="reconstruction_mse_weight", type=float)
    parser.add_argument("--l1-weight", dest="reconstruction_l1_weight", type=float)
    parser.add_argument("--classification-weight", dest="lambda_cls", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--val-window-batch-size", type=int)
    parser.add_argument("--eval-window-batch-size", type=int)
    parser.add_argument("--window-batch-size", type=int)
    for stage in ("val", "eval"):
        parser.add_argument(
            f"--{stage}-precision",
            dest=f"{stage}_mixed_precision",
            type=common.parse_precision,
            help="Override the training precision for this stage",
        )
    parser.add_argument("--val-start", type=int)
    parser.add_argument("--val-every", type=int)
    parser.add_argument("--test", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        help="Use eight flip views in final testing",
    )
    parser.add_argument("--overlap", type=float)
    parser.add_argument(
        "--attention-backend", choices=("auto", "sdpa", "sage_attention")
    )
    return common.parse_config(
        parser,
        TrainingConfig,
        argv,
        worker_defaults=("val_num_workers", "eval_num_workers"),
    )
