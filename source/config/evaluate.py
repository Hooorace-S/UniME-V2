from __future__ import annotations

import argparse
import dataclasses
import pathlib
import typing

from models import model_contracts
from source.data import schema
from source.evaluation import planning
from source.config import common


@dataclasses.dataclass
class EvaluationConfig:
    """Configure explicit checkpoint evaluation independently of a training process."""

    checkpoint: str
    output_dir: str
    data_path: str = "./data"
    dataset_name: str = common.RunConfig.dataset_name
    membership_file: str | None = None
    model_name: str = "UniMEV2Base"
    cnn_basic_dims: int | None = None
    decoder_basic_dims: int | None = None
    num_classes: int = dataclasses.field(init=False)
    crop_size: int | None = None
    batch_size: int = 1
    eval_window_batch_size: int | None = None
    mixed_precision: common.MixedPrecision | None = None
    num_workers: int = 2
    persistent_workers: bool = False
    prefetch_factor: int = 1
    eval_pin_memory: bool = False
    device: str = "cuda"
    seed: int = 42
    deterministic: bool = False
    compile: bool = True
    overwrite: bool = False
    allow_dataset_transfer: bool = False
    tta: bool | None = None
    split: str = "test"
    overlap: float = 0.5
    optimized: bool | None = None
    attention_backend: str = "sdpa"
    evaluation_plan: str = "auto"
    evaluation_data_root: str | pathlib.Path | None = None
    ssa_data_root: str | pathlib.Path | None = None
    ucsf_data_root: str | pathlib.Path | None = None
    masks: typing.Sequence[str] | None = None

    def __post_init__(self) -> None:
        if self.mixed_precision is None:
            cuda_precision = "fp16" if self.split == "test" else "bf16"
            self.mixed_precision = "no" if self.device == "cpu" else cuda_precision
        dataset = common.validate_stage_config(self)
        for name, size in (
            ("crop_size", self.crop_size),
            ("eval_window_batch_size", self.eval_window_batch_size),
        ):
            if size is not None and size < 1:
                raise ValueError(f"{name} must be positive")
        if self.split not in {"val", "test"}:
            raise ValueError("Use the val or test split")
        if not 0 <= self.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        if self.membership_file is not None and not self.membership_file.strip():
            raise ValueError("membership_file must not be empty")
        if self.tta is None:
            self.tta = self.split == "test"
        if self.optimized is None:
            self.optimized = self.tta or self.attention_backend == "sage_attention"
        if not self.optimized and self.attention_backend == "sage_attention":
            raise ValueError("The sage_attention backend requires --optimized")
        self.num_classes = dataset.num_classes
        # Reject invalid model or width overrides before loading the checkpoint.
        model_contracts.resolve_model_config(
            self.model_name,
            cnn_basic_dims=self.cnn_basic_dims,
            decoder_basic_dims=self.decoder_basic_dims,
        )


def parse_args(argv: typing.Sequence[str] | None = None) -> EvaluationConfig:
    """Resolve command-line options before loading weights."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Evaluate one explicit UniMEV2 segmentation checkpoint.",
        argument_default=argparse.SUPPRESS,
    )
    planning.add_evaluation_plan_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-root", dest="data_path")
    parser.add_argument("--dataset", dest="dataset_name")
    parser.add_argument("--split-list", dest="membership_file")
    parser.add_argument(
        "--model",
        dest="model_name",
        choices=model_contracts.MODEL_NAMES,
    )
    parser.add_argument("--cnn-basic-dims", type=int)
    parser.add_argument("--decoder-basic-dims", type=int)
    parser.add_argument("--crop-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--window-batch-size",
        dest="eval_window_batch_size",
        type=int,
    )
    parser.add_argument(
        "--precision",
        dest="mixed_precision",
        type=common.parse_precision,
    )
    parser.add_argument("--workers", dest="num_workers", type=int)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction)
    parser.add_argument("--eval-pin-memory", action=argparse.BooleanOptionalAction)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-dataset-transfer", action="store_true")
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        help="Use eight flip views (default for test, single view for val)",
    )
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument("--overlap", type=float)
    parser.add_argument(
        "--optimized",
        action=argparse.BooleanOptionalAction,
        help="Use the optimized model (default for eight views or SageAttention)",
    )
    parser.add_argument(
        "--attention-backend", choices=("auto", "sdpa", "sage_attention")
    )
    parser.add_argument("--masks", nargs="+", choices=schema.MASK_NAMES)
    return common.parse_config(parser, EvaluationConfig, argv)
