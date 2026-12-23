from __future__ import annotations

import argparse
import dataclasses
import math
import os
import pathlib
import re
import typing

from models import model_contracts
from source.data import schema

if typing.TYPE_CHECKING:
    from source.config.evaluate import EvaluationConfig

MixedPrecision = typing.Literal["no", "fp16", "bf16"]


@dataclasses.dataclass
class RunConfig:
    """Common settings for one pretraining or fine-tuning run."""

    batch_size: int = 4
    data_path: str = "./data"
    dataset_name: str = "BraTS-2025-GLI"
    train_list: str | None = None
    val_list: str | None = None
    test_list: str | None = None
    crop_size: int = 96
    log_root: str = "runs/finetune"
    output_dir: str | None = None
    run_id: str = "run"
    resume_state: str | None = None
    device: str = "cuda"
    seed: int = 42
    deterministic: bool = False
    mixed_precision: MixedPrecision = "fp16"
    compile: bool = True
    base_lr: float = 3e-4
    warmup_lr: float = 1e-5
    min_lr: float = 1e-6
    warmup_ratio: float = 0.05
    weight_decay: float = 1e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    grad_clip_norm: float = 1.0
    num_epochs: int = 600
    iter_per_epoch: int = 250
    log_freq: int = 5
    num_workers: int = 4
    persistent_workers: bool = False
    prefetch_factor: int = 2
    val_num_workers: int = 2
    val_prefetch_factor: int = 1
    train_pin_memory: bool | None = None
    val_pin_memory: bool = False
    release_train_workers_for_validation: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999


def parse_config[Stage](
    parser: argparse.ArgumentParser,
    config: type[Stage],
    argv: typing.Sequence[str] | None,
    *,
    worker_defaults: tuple[str, ...] = (),
) -> Stage:
    """Build a stage config, propagating an explicit worker count to unspecified loader options."""
    options = vars(parser.parse_args(argv))
    if "num_workers" in options:
        for name in worker_defaults:
            options.setdefault(name, options["num_workers"])
    try:
        return config(**options)
    except (TypeError, ValueError) as error:
        parser.error(str(error))


def parse_precision(value: str) -> MixedPrecision:
    if value == "fp32":
        return "no"
    if value == "fp16" or value == "bf16":
        return value
    raise argparse.ArgumentTypeError("precision must be fp32, fp16, or bf16")


def inference_precision(mixed_precision: str) -> str:
    """Express training without autocast in the inference API's precision vocabulary."""
    return "fp32" if mixed_precision == "no" else mixed_precision


def training_parser(description: str) -> argparse.ArgumentParser:
    """Leave omitted CLI fields to the stage dataclass, including distinct pretraining defaults."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description=description, argument_default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--model", dest="model_name", choices=model_contracts.MODEL_NAMES
    )
    group = parser.add_argument_group("data")
    group.add_argument("--batch-size", type=int)
    group.add_argument("--data-root", dest="data_path")
    group.add_argument("--dataset", dest="dataset_name")
    group.add_argument("--train-list")
    group.add_argument("--val-list")
    group.add_argument("--test-list")
    group.add_argument("--crop-size", type=int)
    group = parser.add_argument_group("run")
    group.add_argument("--log-root")
    group.add_argument("--output-dir")
    group.add_argument("--run-id")
    group.add_argument(
        "--resume",
        dest="resume_state",
        help=(
            "Resume a complete state directory with the same training settings. "
            "Requires nonpersistent workers from the first epoch."
        ),
    )
    group.add_argument("--device")
    group.add_argument("--seed", type=int)
    group.add_argument("--deterministic", action=argparse.BooleanOptionalAction)
    group.add_argument("--precision", dest="mixed_precision", type=parse_precision)
    group.add_argument("--compile", action=argparse.BooleanOptionalAction)
    group = parser.add_argument_group("loader")
    group.add_argument("--workers", dest="num_workers", type=int)
    group.add_argument("--prefetch-factor", type=int)
    group.add_argument("--val-num-workers", type=int)
    group.add_argument("--val-prefetch-factor", type=int)
    group.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction)
    group.add_argument("--train-pin-memory", action=argparse.BooleanOptionalAction)
    group.add_argument("--val-pin-memory", action=argparse.BooleanOptionalAction)
    group.add_argument(
        "--release-train-workers-for-validation", action=argparse.BooleanOptionalAction
    )
    group = parser.add_argument_group("optimization")
    group.add_argument("--learning-rate", dest="base_lr", type=float)
    group.add_argument("--warmup-lr", type=float)
    group.add_argument("--min-lr", type=float)
    group.add_argument("--warmup-ratio", type=float)
    group.add_argument("--weight-decay", type=float)
    group.add_argument("--adam-beta1", type=float)
    group.add_argument("--adam-beta2", type=float)
    group.add_argument("--grad-clip", dest="grad_clip_norm", type=float)
    group.add_argument("--epochs", dest="num_epochs", type=int)
    group.add_argument("--steps-per-epoch", dest="iter_per_epoch", type=int)
    group.add_argument("--log-every", dest="log_freq", type=int)

    parser.add_argument("--ema", dest="use_ema", action=argparse.BooleanOptionalAction)
    parser.add_argument("--ema-decay", type=float)
    return parser


def validate_stage_config(config: RunConfig | EvaluationConfig) -> schema.DatasetSpec:
    """Resolve the data directory and check settings shared by all three entry points before opening a model."""
    spec = schema.get_dataset_spec(config.dataset_name)
    config.dataset_name = spec.name
    directory = pathlib.Path(config.data_path).expanduser()
    if directory.name == spec.name:
        directory = directory.parent
    config.data_path = str(directory)
    if re.fullmatch(r"cpu|cuda(?::[0-9]+)?", config.device) is None:
        raise ValueError(
            "device must be cpu, cuda, or cuda:N with a nonnegative CUDA index"
        )
    if config.mixed_precision not in typing.get_args(MixedPrecision):
        raise ValueError("mixed_precision must be no, fp16, or bf16")
    validate_counts(
        1,
        batch_size=config.batch_size,
        prefetch_factor=config.prefetch_factor,
    )
    validate_counts(0, num_workers=config.num_workers, seed=config.seed)
    return spec


def validate_counts(minimum: int, **counts: int) -> None:
    """Name the invalid run parameter before starting workers or loading weights."""
    for name, value in counts.items():
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}")


def validate_loss_weights(**weights: float) -> None:
    """A group of loss coefficients must be finite and nonnegative with at least one active term."""
    for name, value in weights.items():
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not any(weights.values()):
        raise ValueError(f"At least one of {', '.join(weights)} must be positive")


def validate_run_config(config: RunConfig) -> schema.DatasetSpec:
    spec = validate_stage_config(config)
    if not spec.trainable:
        raise ValueError(f"{spec.name} is not one of the supported training datasets")
    validate_counts(
        1,
        crop_size=config.crop_size,
        num_epochs=config.num_epochs,
        iter_per_epoch=config.iter_per_epoch,
        log_freq=config.log_freq,
        val_prefetch_factor=config.val_prefetch_factor,
    )
    validate_counts(0, val_num_workers=config.val_num_workers)
    for name in ("base_lr", "grad_clip_norm"):
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("warmup_lr", "min_lr", "weight_decay"):
        value = getattr(config, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if (
        not 0 <= config.warmup_ratio < 1
        or not 0 < config.adam_beta1 < config.adam_beta2 < 1
    ):
        raise ValueError(
            "Require warmup_ratio in [0, 1) and 0 < adam_beta1 < adam_beta2 < 1"
        )
    if not 0 < config.ema_decay < 1:
        raise ValueError("ema_decay must be in (0, 1)")
    if config.device == "cpu" and config.mixed_precision == "fp16":
        raise ValueError("CPU diagnostics require fp32/no or bf16 precision")
    return spec


def configure_visible_devices(config: RunConfig | EvaluationConfig) -> None:
    """
    Select one CUDA device before initialization, respecting the caller's visibility mask.

    Args:
        config (RunConfig | EvaluationConfig): Validated stage configuration. An indexed CUDA selection is
            rewritten to logical cuda:0.
    """
    if not config.device.startswith("cuda:"):
        return
    index = int(config.device[5:])
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = [
            item.strip()
            for item in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            if item.strip()
        ]
        if visible == ["-1"] or index >= len(visible):
            raise ValueError(
                f"--device cuda:{index} is outside the caller's CUDA_VISIBLE_DEVICES selection"
            )
        selected = visible[index]
    else:
        selected = str(index)
    os.environ["CUDA_VISIBLE_DEVICES"] = selected
    config.device = "cuda:0"


class CheckpointIndices(argparse.Action):
    """Accept checkpoint indices separated by spaces, commas, or both."""

    def __call__(self, parser, namespace, values, option_string=None):
        value = ",".join(typing.cast(typing.Sequence[str], values))
        if not values:
            indices = ()
        else:
            try:
                indices = tuple(int(item.strip()) for item in value.split(","))
            except ValueError as error:
                raise argparse.ArgumentError(
                    self, "Checkpoint indices must be integers"
                ) from error
        setattr(namespace, self.dest, indices)
