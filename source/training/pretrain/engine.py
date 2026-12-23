from __future__ import annotations

import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import models
from models import checkpoints
from source.config import pretrain as config
from source.data import datasets, loaders, splits
from source import logger as run_logging
from source.training import runtime, state
from source.training.pretrain import exports, losses


@torch.no_grad()
def evaluate_reconstruction(
    model: nn.Module,
    loader: Iterable[torch.Tensor],
    criterion: losses.ReconstructionLoss,
    device: torch.device,
    *,
    seed: int,
    mixed_precision: str = "no",
    description: str = "Reconstruction validation",
    log_freq: int = 5,
) -> float:
    """Evaluate a complete held-out pass with deterministic masks and sample-weighted FP32 loss."""
    was_training = model.training
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float32)
    count = 0
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    iterator: Iterator[torch.Tensor] | None = None
    try:
        base_model = cast("models.PretrainingModel", checkpoints.unwrap_model(model))
        with runtime.preserve_rng_state():
            iterator = iter(loader)
            bar = tqdm(iterator, desc=description, leave=False)
            for index, images in enumerate(bar):
                images = images.to(device, non_blocking=True)
                with torch.autocast(
                    device.type, dtype=dtype, enabled=mixed_precision != "no"
                ):
                    # The keep-mask hook uses the default generator on the input device.
                    devices = [images.get_device()] if images.is_cuda else []
                    with torch.random.fork_rng(devices=devices):
                        torch.default_generator.manual_seed(seed + index)
                        if devices:
                            with torch.cuda.device(images.device):
                                torch.cuda.manual_seed(seed + index)
                        keep = base_model.sample_keep_mask(images)
                    loss = criterion(model(images, keep_mask=keep), images)
                total += loss * images.shape[0]
                count += images.shape[0]
                if (index + 1) % log_freq == 0:
                    bar.set_postfix({"Recon": f"{float(loss):.4f}"})
    finally:
        try:
            if isinstance(loader, DataLoader):
                loaders.close_dataloader_iterator(
                    loader, iterator, release_workers=True
                )
        finally:
            model.train(was_training)
    if count == 0:
        raise RuntimeError("Pretraining validation loader produced no samples")
    return float(total / count)


def pretrain_brats(
    args: config.PretrainConfig,
    model: nn.Module,
    train_loader: DataLoader,
    logger: run_logging.Logger,
    device: torch.device,
) -> None:
    """Train the encoder/GSM reconstruction model with exact accumulation and resumable epoch boundaries."""
    dataset = cast(datasets.PretrainDataset, train_loader.dataset)
    selection = dataset.selection
    if (
        selection is None
        or selection.selected != tuple(dataset.names)
        or selection.use_unlabeled_data != args.use_unlabeled_data
    ):
        raise ValueError(
            "Pretraining loader must match its resolved training selection"
        )
    # Use the same immutable selection for training, validation and resume metadata.
    names = list(selection.selected)
    selection_metadata = {
        "use_unlabeled_data": selection.use_unlabeled_data,
        "pretraining_selected_cases": names,
        "pretraining_selected_case_count": len(names),
    }
    validation_cases: list[str] = []
    if args.use_ema:
        if selection.validation_cases is None:
            root = splits.resolve_dataset_root(args.data_path, args.dataset_name)
            raise FileNotFoundError(
                f"EMA validation requires a validation split at {root / 'val.txt'}"
            )
        validation_cases = list(selection.validation_cases)
    model.to(device)
    base_model = cast("models.PretrainingModel", checkpoints.unwrap_model(model))
    model_config = asdict(base_model.config)
    settings = asdict(args)
    training_config = {
        **settings,
        "stage": "pretrain",
        "validation_cases": validation_cases,
        "model_config": model_config,
    }
    artifacts = logger.artifacts or run_logging.RunArtifacts.build(args)
    output = artifacts.root
    weights_dir = artifacts.weights_dir
    accumulation = args.gradient_accumulation_steps
    if len(train_loader) != args.iter_per_epoch * accumulation:
        raise RuntimeError(
            "Pretraining loader length does not match iter_per_epoch * gradient_accumulation_steps"
        )
    optimizer = runtime.setup_optimizer(args, model)
    scheduler = runtime.setup_scheduler(args, optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision == "fp16")
    criterion = losses.ReconstructionLoss(args.mse_weight, args.l1_weight)
    ema = state.StatefulEMA(base_model, args.ema_decay) if args.use_ema else None
    progress = state.TrainingProgress()
    export_metadata = {
        "stage": "pretrain",
        "dataset_name": args.dataset_name,
        "num_mask_modalities": args.num_mask_modalities,
        "patch_mask_ratio": args.mask_ratio,
        "pretraining_mask_fill": "zero",
        "mse_weight": args.mse_weight,
        "l1_weight": args.l1_weight,
        "pretrain_objective": "full-volume-"
        + "+".join(
            name
            for name, weight in (("mse", args.mse_weight), ("l1", args.l1_weight))
            if weight > 0
        ),
        "model_config": model_config,
        "model_name": args.model_name,
        "uni_encoder_size": args.uni_encoder_size,
        "normalization_schema": "rmsnorm-v1",
        "normalization_eps": 1e-5,
        **selection_metadata,
    }
    ema_schedule = {
        "ema_validate_interval": args.ema_validate_interval,
        "ema_validate_start_epoch": args.ema_validate_start_epoch,
    }
    ema_metadata = {**export_metadata, "ema_decay": args.ema_decay, **ema_schedule}
    state_metadata = {
        **export_metadata,
        "run_id": args.run_id,
        "validation_cases": validation_cases,
        "training_config": training_config,
    }
    retained: dict[str, Path] = {}
    snapshot = None
    if args.resume_state:
        snapshot = Path(args.resume_state).expanduser().resolve(strict=True)
        if logger.artifacts is not None:
            artifacts.check_resume_destination(snapshot)
        state.load_training_state(
            snapshot,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            progress=progress,
            loader=train_loader,
            current_config=training_config,
            expected_metadata={
                "stage": "pretrain",
                "model_config": model_config,
                "pretraining_selected_cases": names,
                "validation_cases": validation_cases,
            },
            validate_exports=partial(exports.retained_encoders, files=retained),
        )
    logger.open_run(resume=snapshot is not None)
    weights_dir.mkdir(parents=True, exist_ok=True)
    if snapshot is not None:
        exports.publish_encoders(output, retained)
        state.recover_snapshot(
            artifacts.state_dir,
            snapshot,
            progress,
            encoder_exports=tuple(retained),
        )
    run_logging.write_config(settings, artifacts.config_yaml)
    logger.log_metrics({"type": "config", **settings})
    logger.write(
        f"Pretraining: device={device}, precision={args.mixed_precision}, compile={args.compile}, "
        f"parameters={sum(parameter.numel() for parameter in model.parameters()):,}\n"
    )
    logger.log_metrics(
        {
            "type": "dataset",
            "train_samples": len(names),
            "train_batches": len(train_loader),
            "workers": train_loader.num_workers,
            "pin_memory": train_loader.pin_memory,
        }
    )
    start_epoch = progress.completed_epochs + 1
    if start_epoch > args.num_epochs:
        return
    logger.log_metrics(
        {
            "type": "pretrain_dataset_info",
            "train_micro_batches": len(train_loader),
            "optimizer_updates_per_epoch": args.iter_per_epoch,
            "train_samples": len(names),
            "micro_batch_size": args.batch_size,
            "gradient_accumulation_steps": accumulation,
            "effective_batch_size": args.batch_size * accumulation,
            **selection_metadata,
        }
    )
    logger.write(
        f"Pretraining batch plan: micro batch {args.batch_size}, accumulation {accumulation}, "
        f"effective batch {args.batch_size * accumulation}.\n"
    )

    batches = runtime.training_iterator(train_loader, device)
    validation_epochs = range(
        args.ema_validate_start_epoch, args.num_epochs + 1, args.ema_validate_interval
    )
    validation_loader = None
    with (
        SummaryWriter(str(output / "tensorboard")) as writer,
        loaders.release_loader_on_exit(train_loader),
    ):
        for epoch in range(start_epoch, args.num_epochs + 1):
            validation_ema = ema if epoch in validation_epochs else None
            timings = runtime.PipelineTimings()
            average = runtime.train_one_epoch(
                args,
                model,
                train_loader,
                epoch=epoch,
                batches=batches,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                ema=ema,
                progress=progress,
                device=device,
                writer=writer,
                logger=logger,
                timings=timings,
                release_workers=epoch == args.num_epochs
                or (
                    validation_ema is not None
                    and args.release_train_workers_for_validation
                ),
            )
            with tempfile.TemporaryDirectory(
                prefix=".pending-", dir=weights_dir
            ) as directory:
                staging = Path(directory)
                with timings.measure("checkpoint_host"):
                    candidates = exports.stage_encoder(
                        staging,
                        base_model.encoder_state_dict(),
                        export_metadata,
                        progress,
                        epoch,
                        average,
                        ema=False,
                    )
                if validation_ema is not None:
                    if validation_loader is None:
                        with timings.measure("validation_loader_constructor_host"):
                            validation_loader = loaders.setup_pretrain_dataloader(
                                args,
                                validation_cases=validation_cases,
                            )
                    with validation_ema.use_ema_weights(base_model):
                        with timings.measure("validation_host"):
                            validation_loss = evaluate_reconstruction(
                                base_model,
                                validation_loader,
                                criterion,
                                device,
                                seed=args.seed + 10_000,
                                mixed_precision=args.mixed_precision,
                                description=f"EMA Validation Epoch {epoch}/{args.num_epochs}",
                                log_freq=args.log_freq,
                            )
                        with timings.measure("checkpoint_host"):
                            candidates.update(
                                exports.stage_encoder(
                                    staging,
                                    base_model.encoder_state_dict(),
                                    ema_metadata,
                                    progress,
                                    epoch,
                                    validation_loss,
                                    ema=True,
                                )
                            )
                    best_validation = progress.best_metrics["ema_reconstruction_loss"]
                    logger.log_metrics(
                        {
                            "type": "pretrain_ema",
                            "epoch": epoch,
                            "ema_epoch_avg_recon_loss": validation_loss,
                            "ema_best_recon_loss": best_validation,
                            **ema_schedule,
                        }
                    )
                    writer.add_scalar("Pretrain/EMA_Epoch_Loss", validation_loss, epoch)
                    writer.add_scalar("Pretrain/EMA_Best_Loss", best_validation, epoch)
                elif "ema_reconstruction_loss" in progress.best_epochs:
                    for name in ("ema_last.pth", "ema_best.pth"):
                        candidates[name] = weights_dir / name
                progress.completed_epochs = epoch
                state_path = state.snapshot_path(artifacts.state_dir, epoch)
                with timings.measure("checkpoint_host"):
                    state.save_training_state(
                        state_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        ema=ema,
                        progress=progress,
                        loader=train_loader,
                        encoder_exports=candidates,
                        metadata={
                            **state_metadata,
                            "epoch": epoch,
                            "successful_updates": progress.successful_updates,
                            "attempted_updates": progress.attempted_updates,
                            "encoder_exports": list(candidates),
                        },
                    )
                    for failure in state.publish_latest_state(
                        artifacts.state_dir, state_path, progress
                    ):
                        logger.write(
                            f"WARNING: could not prune old pretraining state: {failure}\n"
                        )
                    exports.publish_encoders(
                        output, {name: state_path / name for name in candidates}
                    )
            logger.log_metrics(
                {
                    "type": "pipeline_timing",
                    "stage": "pretrain",
                    "epoch": epoch,
                    **timings.report(),
                }
            )
            logger.flush()
