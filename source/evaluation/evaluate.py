from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import typing
from collections import abc

import numpy as np
import torch
from torch import nn

import models
from models import checkpoints
from source.config import common
from source.data import loaders, schema
from source.evaluation import metrics, planning, reports, runtime, windows
from source.training import runtime as training_runtime

if typing.TYPE_CHECKING:
    from source import logger as run_logging


@dataclasses.dataclass(frozen=True)
class InferenceConfig:
    """
    Configure shared sliding-window validation and testing.

    Args:
        dataset (str): Physical dataset identifier.
        output_dir (str | pathlib.Path): Directory receiving aggregate and per-case metric CSVs only.
        split (str): val or test, used in CSV filenames.
        epoch (int): Checkpoint epoch recorded in the reports.
        crop_size (int | tuple[int, int, int]): XYZ window geometry, default 96 cubed.
        overlap (float): Fractional window overlap, default one half.
        window_batch_size (int): Fixed number of windows per forward, default four.
        masks (abc.Sequence[str] | None): Selected canonical modality combinations; None evaluates all fifteen.
        tta (bool | None): Average eight full-volume flip views when enabled. None selects eight for test and one for val.
        precision (str): fp16, bf16 or fp32; probabilities and metrics always use FP32.
        device (str | torch.device | None): Destination device; None keeps the supplied model's device.
        compile_model (bool): Compile model inference on CUDA, keeping weights mutable across validation epochs.
        attention_backend (str): sdpa by default; explicit sage_attention or auto enables the optional Sage path.
        cuda_graphs (bool): Allow graph capture for standalone CUDA inference; training can disable it before CPU parking.
        deterministic (bool): Disable TF32/cuDNN benchmarking and require deterministic Torch algorithms during evaluation.
        write_outputs (bool): Write the configured CSVs, or retain scores only for validation and diagnostics.
        write_details (bool): Include a case-by-mask CSV. Full GoAT evaluation publishes only aggregate tables.
        region_supervision (bool): Decode independent sigmoid region heads to canonical labels before scoring.
    """

    dataset: str
    output_dir: str | pathlib.Path
    split: str = "val"
    epoch: int = 0
    crop_size: int | tuple[int, int, int] = 96
    overlap: float = 0.5
    window_batch_size: int = 4
    masks: abc.Sequence[str] | None = None
    tta: bool | None = None
    precision: str = "bf16"
    device: str | torch.device | None = None
    compile_model: bool = True
    attention_backend: str = "sdpa"
    cuda_graphs: bool = True
    deterministic: bool = False
    write_outputs: bool = True
    write_details: bool = True
    region_supervision: bool = False

    def __post_init__(self) -> None:
        if self.precision not in {"fp16", "bf16", "fp32"} or self.split not in {
            "val",
            "test",
        }:
            raise ValueError("Use fp16/bf16/fp32 precision and val/test split")
        if self.masks is not None:
            names = tuple(self.masks)
            if not names or len(set(names)) != len(names):
                raise ValueError(
                    "Select at least one modality combination without duplicates"
                )
            if any(name not in schema.MASK_BY_NAME for name in names):
                raise ValueError("Unknown modality combination")
            object.__setattr__(self, "masks", names)
        if self.tta is None:
            object.__setattr__(self, "tta", self.split == "test")


def _cases(
    loader: abc.Iterable, num_classes: int
) -> abc.Generator[tuple[torch.Tensor, torch.Tensor, str], None, None]:
    """Normalize full-volume dictionaries and native tuple/one-hot batches at the evaluation boundary."""
    iterator = iter(loader)
    try:
        for batch in iterator:
            samples = (
                batch
                if isinstance(batch, (tuple, list))
                and batch
                and isinstance(batch[0], (abc.Mapping, tuple, list))
                else (batch,)
            )
            for sample in samples:
                if isinstance(sample, abc.Mapping):
                    images, targets, names = (
                        sample["image"],
                        sample["label"],
                        sample["name"],
                    )
                else:
                    images, targets, _availability, names = sample
                if not isinstance(images, torch.Tensor) or not isinstance(
                    targets, torch.Tensor
                ):
                    raise TypeError("Evaluation images and targets must be tensors")
                if images.ndim == 4:
                    images, targets, names = (
                        images.unsqueeze(0),
                        targets.unsqueeze(0),
                        (names,),
                    )
                elif isinstance(names, str):
                    names = (names,)
                if images.ndim != 5 or images.shape[1] != schema.NUM_MODALITIES:
                    raise ValueError(
                        "Expected evaluation images shaped [B, 4, X, Y, Z]"
                    )
                if len(names) != len(images) or len(names) == 0:
                    raise ValueError("Each evaluation image must have one case name")
                if targets.shape == (len(images), num_classes, *images.shape[2:]):
                    targets = targets.argmax(dim=1)
                elif targets.shape != (len(images), *images.shape[2:]):
                    raise ValueError(
                        "Evaluation targets must match the batch and image shape, with all channels for one-hot labels"
                    )
                for index, name in enumerate(names):
                    yield (
                        images.narrow(0, index, 1),
                        targets.narrow(0, index, 1),
                        str(name),
                    )
    finally:
        if isinstance(loader, torch.utils.data.DataLoader):
            loaders.close_dataloader_iterator(loader, iterator, release_workers=True)


def evaluate_model(
    model: nn.Module,
    loader: abc.Iterable,
    config: InferenceConfig,
    *,
    logger: run_logging.Logger | None = None,
) -> reports.EvaluationSummary:
    """
    Score every selected case/mask, preserving the caller's model mode and saving no prediction volumes.

    The loader supplies full-volume dictionaries or native validation tuples.
    At most one case's image, target and CLS-gated prediction reside on the inference device at a time.

    Args:
        model (nn.Module): Current training/EMA weights or an already loaded evaluation model.
        loader (abc.Iterable): Case dictionaries or collated dictionaries with float32 images and int64 class labels.
        config (InferenceConfig): Geometry, precision, modality combinations, output directory and TTA settings.
        logger (Logger | None): Record the active implementation and compilation path when supplied.

    Returns:
        reports.EvaluationSummary: CLS-gated metrics, macro means and CSV paths.
    """
    spec = schema.get_dataset_spec(config.dataset)
    output_channels = spec.num_classes - int(config.region_supervision)
    mask_names = config.masks or schema.MASK_NAMES
    crop = windows.spatial_tuple(config.crop_size)
    device = config.device
    if device is None:
        device = next(model.parameters()).device
    rows: list[dict[str, object]] = []
    case_names = []
    with (
        training_runtime.preserve_rng_state(),
        runtime.InferenceRuntime(
            model,
            device=device,
            precision=config.precision,
            compile_model=config.compile_model,
            attention_backend=config.attention_backend,
            window_batch_size=config.window_batch_size,
            cuda_graphs=config.cuda_graphs,
            deterministic=config.deterministic,
        ) as inference_runtime,
        contextlib.closing(_cases(loader, spec.num_classes)) as cases,
        torch.inference_mode(),
    ):
        if logger is not None:
            logger.log_metrics(
                {
                    "type": "evaluation_runtime",
                    "dataset": spec.name,
                    "epoch": config.epoch,
                    "device": str(inference_runtime.device),
                    "model_implementation": "optimized"
                    if inference_runtime.optimized
                    else "native",
                    "compiled": inference_runtime.compiled,
                    "attention_backend": inference_runtime.effective_backend,
                }
            )
        mask_tensors = [
            torch.tensor(
                [schema.MASK_BY_NAME[name]] * config.window_batch_size,
                dtype=torch.bool,
                device=device,
            )
            for name in mask_names
        ]
        for cpu_image, cpu_target, name in cases:
            image = cpu_image.to(device=device, dtype=torch.float32, non_blocking=True)
            target = cpu_target.to(device=device, dtype=torch.int64, non_blocking=True)
            shape = image.shape[2:]
            padding = tuple(
                value
                for actual, extent in zip(reversed(shape), reversed(crop), strict=True)
                for value in (0, max(0, extent - actual))
            )
            if any(padding):
                image = torch.nn.functional.pad(image, padding)
            for mask_name, mask in zip(mask_names, mask_tensors, strict=True):
                prediction, valid = windows.predict_case(
                    inference_runtime.forward,
                    image,
                    mask,
                    num_classes=output_channels,
                    crop_size=crop,
                    overlap=config.overlap,
                    window_batch_size=config.window_batch_size,
                    tta=bool(config.tta),
                    pad_window_batch=inference_runtime.optimized,
                    region_supervision=config.region_supervision,
                )
                if not valid:
                    raise FloatingPointError(
                        f"Invalid probabilities or incomplete spatial coverage for {name}/{mask_name}"
                    )
                prediction = prediction[:, : shape[0], : shape[1], : shape[2]]
                classes, regions = metrics.evaluate_regions(prediction, target, spec)
                row: dict[str, object] = {
                    "epoch": config.epoch,
                    "case": name,
                    "mask": mask_name,
                }
                if config.split == "val":
                    # Validation also records foreground Dice in selected checkpoint metadata.
                    row.update(zip(spec.class_names, classes[0].tolist(), strict=True))
                row.update(zip(spec.metric_names, regions[0].tolist(), strict=True))
                rows.append(row)
                del prediction
            case_names.append(name)
            print(
                f"[{config.split}] {len(case_names)} cases: {name} ({len(mask_names)} masks, {8 if config.tta else 1} views)",
                flush=True,
            )
            del image, target
    return reports.write_evaluation_csv(
        config.output_dir,
        rows,
        spec=spec,
        mask_names=mask_names,
        case_names=case_names,
        epoch=config.epoch,
        split=config.split,
        write_files=config.write_outputs,
        write_details=config.write_details,
    )


def get_optimized_model(model: nn.Module) -> nn.Module | None:
    """Build an architecture-matched model for the selected final checkpoints, preserving the training RNG."""
    base = checkpoints.unwrap_model(model)
    if hasattr(base, "forward_tensor_mask"):
        return None
    package, _, module = base.__class__.__module__.partition(".")
    name = module.partition(".")[0]
    if package != "models" or name not in models.MODEL_NAMES:
        return None
    with training_runtime.preserve_rng_state():
        return models.create_model(name, optimized=True, config=base.config)


def validate_model(
    model: nn.Module,
    args: typing.Any,
    val_loader: abc.Iterable,
    epoch: int,
    writer: typing.Any,
    logger: run_logging.Logger,
    validation_results_csv: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Validate the complete split using current training or EMA weights, preserving model mode and random streams.

    Args:
        model (nn.Module): Current native or compiled training model.
        args (typing.Any): Fine-tuning configuration with dataset, precision, geometry, and loader settings.
        val_loader (abc.Iterable): Native image/one-hot/mask/name batches or full-volume image/label/name dictionaries.
        epoch (int): Validation epoch written to reports and TensorBoard.
        writer (typing.Any): TensorBoard writer exposing add_scalar, or None.
        logger (Logger): Run logger exposing write and flush.
        validation_results_csv (str): Epoch history. A nonempty path also enables the per-epoch region CSVs.

    Returns:
        tuple[np.ndarray, np.ndarray, float]: Foreground-class means, region means, and CLS-gated selection score.
    """
    base = checkpoints.unwrap_model(model)
    path = pathlib.Path(validation_results_csv)
    precision = args.val_mixed_precision or args.mixed_precision
    config = InferenceConfig(
        dataset=args.dataset_name,
        output_dir=path.parent / "validation" / f"epoch_{epoch:04d}",
        split="val",
        epoch=epoch,
        crop_size=args.crop_size,
        overlap=args.overlap,
        window_batch_size=args.val_window_batch_size,
        tta=False,
        precision=common.inference_precision(precision),
        device=args.device,
        compile_model=args.compile,
        attention_backend="sdpa",
        cuda_graphs=False,
        deterministic=args.deterministic,
        write_outputs=bool(validation_results_csv),
        region_supervision=args.region_supervision,
    )
    summary = evaluate_model(base, val_loader, config)
    spec = summary.schema
    mask_count = len(summary.mask_names)
    class_values = np.asarray(
        [[row[name] for name in spec.class_names] for row in summary.records],
        dtype=np.float64,
    )
    per_mask_class = class_values.reshape(
        mask_count, summary.case_count, len(spec.class_names)
    ).mean(axis=1)
    average_class = per_mask_class.mean(axis=0)
    composite = summary.mean_dice
    logger.write(
        f"Validation epoch {epoch}: {summary.case_count} cases, {mask_count} modality combinations\n"
    )
    for row in summary.records:
        scores = ", ".join(f"{name}={row[name]:.6f}" for name in spec.metric_names)
        logger.write(f"{row['case']} [{row['mask']}]: {scores}\n")
    regions = summary.metrics
    classes = dict(zip(spec.class_names, average_class, strict=True))
    for name, score in (regions | classes).items():
        logger.write(f"{name}: {score:.6f}\n")
    logger.write(f"Composite mean({', '.join(spec.metric_names)}): {composite:.6f}\n")
    logger.flush()
    if writer is not None:
        for name, score in regions.items():
            writer.add_scalar(f"Validation/Dice_{name}", score, epoch)
        writer.add_scalar("Validation/Composite_Score", composite, epoch)
    if validation_results_csv:
        reports.write_validation_history(path, epoch, summary, composite)
    return average_class, summary.average, composite


def evaluate_plan(
    model: nn.Module,
    plan: abc.Sequence[planning.EvaluationTask],
    config: InferenceConfig,
    *,
    workers: int = 0,
    seed: int = 42,
    optimized_model: nn.Module | None = None,
    batch_size: int = 1,
    prefetch_factor: int = 1,
    pin_memory: bool | None = None,
    persistent_workers: bool = False,
    logger: run_logging.Logger | None = None,
    checkpoint_dataset: str | None = None,
    training_config: abc.Mapping[str, object] | None = None,
) -> tuple[reports.EvaluationSummary, ...]:
    """
    Reuse unrounded scores for GLI phase and GoAT tumor subsets without repeated inference.
    GoAT ALL pools each labeled case from GLI, MEN, MET, SSA and UCSF with equal weight.

    All required memberships and array headers are checked before inference. Each subset uses its declared case order,
    the original FP32 case scores, and the same float64 macro reduction. Only score CSVs are written.

    Args:
        model (nn.Module): One loaded checkpoint shared by every cohort.
        plan (abc.Sequence[planning.EvaluationTask]): Ordered cohorts and memberships.
        config (InferenceConfig): Shared settings; each cohort replaces the dataset and output directory.
        workers (int): Loader worker count.
        seed (int): Loader generator seed.
        optimized_model (nn.Module | None): Reusable accelerated model, strictly synchronized from model.
        batch_size (int): Full-case loader batch size; variable spatial shapes remain independent cases.
        prefetch_factor (int): Batches prefetched per loader worker.
        pin_memory (bool | None): Host pinning option; None follows device availability.
        persistent_workers (bool): Retain loader workers until the cohort finishes.
        logger (Logger | None): Optional run logger exposing log_metrics.
        checkpoint_dataset (str | None): Declared source of the loaded weights, or None when unknown.
        training_config (Mapping | None): Exported case selections used to verify same-dataset holdouts.

    Returns:
        tuple[reports.EvaluationSummary, ...]: One CLS-gated summary per cohort in plan order.
    """
    num_classes = schema.get_dataset_spec(config.dataset).num_classes
    datasets = dict.fromkeys(task.dataset for task in plan)
    if any(
        schema.get_dataset_spec(dataset).num_classes != num_classes
        for dataset in datasets
    ):
        raise ValueError(
            "Every evaluation cohort must use the loaded checkpoint's class count"
        )
    if logger is not None:
        logger.log_metrics(
            {
                "type": "evaluation_precision",
                "epoch": config.epoch,
                "mixed_precision": config.precision,
                "device": str(config.device),
                "probability_dtype": "float32",
                "metric_dtype": "float32",
                "window_batch_size": config.window_batch_size,
                "case_batch_size": batch_size,
                "tta_views": 8 if config.tta else 1,
                "compile_requested": config.compile_model,
                "attention_backend_requested": config.attention_backend,
                "region_supervision": config.region_supervision,
                "split": config.split,
                "model_implementation": "optimized"
                if optimized_model is not None or hasattr(model, "forward_tensor_mask")
                else "native",
                "deterministic": config.deterministic,
            }
        )
    output_dir = pathlib.Path(config.output_dir)
    full_goat = planning.is_full_goat(plan)
    results: list[reports.EvaluationSummary] = []
    with planning.open_datasets(
        plan,
        config.split,
        checkpoint_dataset=checkpoint_dataset,
        training_config=training_config,
    ) as cohorts:
        active_model = model
        if optimized_model is not None:
            if config.device is None:
                config = dataclasses.replace(
                    config, device=next(model.parameters()).device
                )
            optimized_model.load_state_dict(
                model.state_dict(), strict=True, assign=False
            )
            active_model = optimized_model
        for cohort in cohorts:
            task, selection, dataset = cohort.task, cohort.selection, cohort.dataset
            task_config = dataclasses.replace(
                config,
                dataset=task.dataset,
                output_dir=output_dir / task.output_subdir,
                write_outputs=False,
                write_details=not full_goat,
            )
            print(f"Evaluating {task.dataset}/{task.split_list.stem}", flush=True)
            if dataset is None:
                overall = results[0]
                result = reports.write_evaluation_csv(
                    task_config.output_dir,
                    overall.records,
                    spec=overall.schema,
                    mask_names=overall.mask_names,
                    case_names=selection.included,
                    epoch=config.epoch,
                    split=config.split,
                    write_files=False,
                    write_details=not full_goat,
                )
            else:
                loader = loaders.make_loader(
                    dataset,
                    batch_size=batch_size,
                    workers=workers,
                    seed=seed,
                    prefetch_factor=prefetch_factor,
                    pin_memory=pin_memory,
                    persistent_workers=persistent_workers,
                    collate_fn=list,
                )
                result = evaluate_model(
                    active_model, loader, task_config, logger=logger
                )
            results.append(result)

        if full_goat:
            # The local test list was scored once to supply GLI, MEN and MET.
            # Only the five disjoint report cohorts contribute to ALL. Names may repeat across datasets.
            cases = [
                f"{cohort.task.dataset}/{name}"
                for cohort in cohorts[1:]
                for name in cohort.selection.included
            ]
            rows = [
                {**row, "case": f"{summary.schema.name}/{row['case']}"}
                for summary in results[1:]
                for row in summary.records
            ]
            results[0] = reports.write_evaluation_csv(
                output_dir / plan[0].output_subdir,
                rows,
                spec=results[0].schema,
                mask_names=results[0].mask_names,
                case_names=cases,
                epoch=config.epoch,
                split=config.split,
                write_files=False,
                write_details=False,
            )
        for cohort, result in zip(cohorts, results, strict=True):
            if config.write_outputs:
                result.write(config.epoch)
            if logger is not None:
                task = cohort.task
                members = cohorts[1:] if task.cohort == "ALL" else [cohort]
                logger.log_metrics(
                    {
                        "type": "evaluation_dataset",
                        "epoch": config.epoch,
                        "training_dataset": checkpoint_dataset,
                        "evaluated_dataset": task.dataset,
                        "subset": task.split_list.stem,
                        "requested_cases": sum(
                            len(group.selection.requested) for group in members
                        ),
                        "scored_cases": result.case_count,
                        "excluded_cases": sum(
                            len(group.selection.excluded) for group in members
                        ),
                        **report_metadata(plan, task, result),
                    }
                )
    return tuple(results)


def report_metadata(
    plan: abc.Sequence[planning.EvaluationTask],
    task: planning.EvaluationTask,
    summary: reports.EvaluationSummary,
) -> dict[str, object]:
    """Expose only actual source lists and report paths in logs and the CLI summary."""
    metadata: dict[str, object] = {"aggregate_csv": str(summary.aggregate_path)}
    if task.cohort:
        metadata["cohort"] = task.cohort
    if task.cohort == "ALL":
        metadata["membership_files"] = [str(group.split_list) for group in plan[1:]]
    else:
        metadata["membership_file"] = str(task.split_list)
    if summary.long_form_path is not None:
        metadata["long_form_csv"] = str(summary.long_form_path)
    return metadata


def evaluate_planned_checkpoints(
    model: nn.Module,
    plan: abc.Sequence[planning.EvaluationTask],
    config: InferenceConfig,
    selected_checkpoints: abc.Sequence[tuple[int, str, float]],
    *,
    logger: run_logging.Logger | None = None,
    workers: int = 0,
    optimized_model: nn.Module | None = None,
    seed: int = 42,
    batch_size: int = 1,
    prefetch_factor: int = 1,
    pin_memory: bool | None = None,
    persistent_workers: bool = False,
) -> list[tuple[reports.EvaluationSummary, ...]]:
    """Test validation-selected checkpoints in score order with the configured views and separate epoch directories."""
    if not selected_checkpoints:
        raise ValueError("At least one checkpoint is required for planned evaluation")
    records: list[tuple[int, str, float]] = []
    seen_paths: set[pathlib.Path] = set()
    seen_epochs: set[int] = set()
    for record in selected_checkpoints:
        if not isinstance(record, (tuple, list)) or len(record) != 3:
            raise TypeError(
                "Checkpoint records must be (epoch, checkpoint_path, composite_score) tuples"
            )
        epoch, checkpoint_path, score = record
        if type(epoch) is not int or epoch in seen_epochs:
            raise ValueError("Selected checkpoint epochs must be unique integers")
        seen_epochs.add(epoch)
        path = pathlib.Path(checkpoint_path).expanduser().resolve()
        if path in seen_paths:
            raise ValueError(f"Duplicate checkpoint selected for evaluation: {path}")
        composite = float(score)
        if not np.isfinite(composite):
            raise ValueError(f"Checkpoint composite score must be finite: {score}")
        seen_paths.add(path)
        records.append((epoch, str(path), composite))
    model = checkpoints.unwrap_model(model)
    accelerated = optimized_model
    if accelerated is None and (
        config.tta or config.attention_backend == "sage_attention"
    ):
        accelerated = get_optimized_model(model)
    require_goat_source = planning.is_full_goat(plan)
    datasets = dict.fromkeys(task.dataset for task in plan)
    results = []
    for index, (epoch, path, score) in enumerate(
        sorted(records, key=lambda item: item[2], reverse=True)
    ):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = checkpoints.checkpoint_metadata(payload)
        if metadata["region_supervision"] != config.region_supervision:
            raise ValueError(
                "Selected checkpoint region_supervision differs from the evaluation setting"
            )
        for dataset in datasets:
            checkpoints.validate_checkpoint_dataset(
                metadata, dataset, require_goat_source=require_goat_source
            )
        if metadata["epoch"] != epoch:
            raise ValueError("Selected epoch differs from checkpoint metadata")
        models.load_checkpoint(model, payload)
        source = metadata["dataset_name"]
        training_config = metadata.get("training_config")
        del payload
        settings = dataclasses.replace(
            config,
            epoch=epoch,
            output_dir=pathlib.Path(config.output_dir) / f"epoch_{epoch:04d}",
        )
        try:
            checkpoint_results = evaluate_plan(
                model,
                plan,
                settings,
                workers=workers,
                optimized_model=accelerated,
                seed=seed,
                batch_size=batch_size,
                prefetch_factor=prefetch_factor,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                logger=logger,
                checkpoint_dataset=source,
                training_config=training_config,
            )
        finally:
            if accelerated is not None:
                accelerated.to("cpu")
        if logger is not None:
            logger.log_metrics(
                {
                    "type": "evaluation_checkpoint",
                    "epoch": epoch,
                    "validation_composite": score,
                    "top1": index == 0,
                }
            )
            logger.write(
                f"Tested epoch {epoch} across {len(plan)} evaluation cohorts\n"
            )
        results.append(checkpoint_results)
    return results
