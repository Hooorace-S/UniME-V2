from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from typing import cast

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import models
from models import checkpoints
from source.config import finetune as config
from source.data import datasets, loaders, schema
from source.evaluation import evaluate as evaluation
from source import logger as run_logging
from source.training import runtime, state
from source.training.finetune import losses, selection


def train_brats(
    args: config.TrainingConfig,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    validation_results_csv: str,
    logger: run_logging.Logger,
    device: torch.device,
) -> list[selection.CheckpointRecord]:
    """Fine-tune on fixed update budgets, select validation weights, and save exact epoch continuation state."""
    snapshot = args.resolve_resume_augmentation()
    if args.augmentation == "extensive" and device.type != "cuda":
        raise ValueError("Extensive augmentation requires CUDA")
    spec = schema.get_dataset_spec(args.dataset_name)
    model.to(device)
    base_model = cast("models.NativeModel", checkpoints.unwrap_model(model))
    model_config = asdict(base_model.config)
    settings = asdict(args)
    training_config = settings.copy()
    for field, loader in (
        ("training_cases", train_loader),
        ("validation_cases", val_loader),
    ):
        dataset = cast(
            datasets.SupervisedDataset | datasets.FinetuneCrops, loader.dataset
        )
        training_config[field] = list(dataset.names)
    artifacts = logger.artifacts or run_logging.RunArtifacts.build(args)
    output = artifacts.root
    weights_dir = artifacts.weights_dir
    optimizer = runtime.setup_optimizer(args, model)
    scheduler = runtime.setup_scheduler(args, optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision == "fp16")
    criterion = losses.SegmentationLoss(
        losses.LossWeights(
            fusion=args.fusion_loss_weight,
            deep=args.deep_supervision_weight,
            auxiliary=args.auxiliary_loss_weight,
            reconstruction=args.reconstruction_loss_weight,
            classification=args.lambda_cls,
            mse=args.reconstruction_mse_weight,
            l1=args.reconstruction_l1_weight,
        ),
        regions=spec.supervision_regions if args.region_supervision else (),
    )
    ema = state.StatefulEMA(base_model, args.ema_decay) if args.use_ema else None
    progress = state.TrainingProgress()
    metadata = {
        "stage": "finetune",
        "model_name": args.model_name,
        "model_config": model_config,
        "uni_encoder_size": args.uni_encoder_size,
        "num_classes": base_model.config.num_classes,
        "dataset_name": spec.name,
        "region_supervision": args.region_supervision,
        "training_config": training_config,
        "lambda_cls": args.lambda_cls,
        "reconstruction_loss_weight": args.reconstruction_loss_weight,
        "reconstruction_mse_weight": args.reconstruction_mse_weight,
        "reconstruction_l1_weight": args.reconstruction_l1_weight,
    }
    retained: list[selection.CheckpointRecord] = []
    if snapshot is not None:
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
            expected_metadata={"stage": "finetune", "model_config": model_config},
            validate_exports=partial(
                selection.retained_weights,
                args=args,
                weights_dir=weights_dir,
                sources=retained,
            ),
        )
    logger.open_run(resume=snapshot is not None)
    logger.write(f"Fine-tuning augmentation: {args.augmentation}.\n")
    weights_dir.mkdir(parents=True, exist_ok=True)
    selected = selection.install_weights(retained, weights_dir)
    if snapshot is not None:
        state.recover_snapshot(artifacts.state_dir, snapshot, progress)
    run_logging.write_config(settings, artifacts.config_yaml)
    logger.log_metrics({"type": "config", **settings})
    logger.log_metrics(
        {
            "type": "model",
            "model_config": model_config,
            "parameters": sum(p.numel() for p in model.parameters()),
        }
    )
    if snapshot is not None:
        logger.write(
            f"Resumed epoch {progress.completed_epochs}, successful updates {progress.successful_updates}.\n"
        )
        if progress.completed_epochs == args.num_epochs:
            selection.publish_selection(output, selected, args.top_k)
            return selected
    start_epoch = progress.completed_epochs + 1
    logger.log_metrics(
        {
            "type": "validation_protocol",
            "mask_count": len(schema.MASKS),
            "mask_names": schema.MASK_NAMES,
            "best_metric_name": "validation_composite",
            "start_epoch": args.val_start,
            "interval_epochs": args.val_every,
            "final_epochs": 4,
            "window_batch_size": args.val_window_batch_size,
            "mixed_precision": args.val_mixed_precision or args.mixed_precision,
            "tta": False,
        }
    )
    logger.write(f"Training with EMA={ema is not None}.\n")

    batches = runtime.training_iterator(train_loader, device)

    with (
        SummaryWriter(str(output / "tensorboard")) as writer,
        loaders.release_loader_on_exit(train_loader),
    ):
        for epoch in range(start_epoch, args.num_epochs + 1):
            validate = selection.validation_due(args, epoch)
            timings = runtime.PipelineTimings()
            runtime.train_one_epoch(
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
                or (validate and args.release_train_workers_for_validation),
            )
            final_score = None
            evicted = None
            if validate:
                with (
                    runtime.preserve_rng_state(),
                    ema.use_ema_weights(base_model)
                    if ema is not None
                    else nullcontext(),
                ):
                    with timings.measure("validation_host"):
                        class_dice, region_dice, composite = evaluation.validate_model(
                            model=base_model,
                            args=args,
                            val_loader=val_loader,
                            epoch=epoch,
                            writer=writer,
                            logger=logger,
                            validation_results_csv=validation_results_csv,
                        )
                    composite = float(composite)
                    progress.update_best(
                        "validation_composite", composite, epoch, maximize=True
                    )
                    if epoch == args.num_epochs:
                        final_score = composite
                    with timings.measure("checkpoint_host"):
                        evicted = selection.stage_candidate(
                            selected,
                            weights_dir,
                            base_model,
                            epoch=epoch,
                            score=composite,
                            class_dice=class_dice,
                            region_dice=region_dice,
                            args=args,
                            spec=spec,
                            progress=progress,
                            metadata=metadata,
                        )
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
                    metadata={
                        **metadata,
                        "epoch": epoch,
                        "successful_updates": progress.successful_updates,
                        "attempted_updates": progress.attempted_updates,
                        "top_checkpoint_scores": [
                            (item.epoch, item.score) for item in selected[: args.top_k]
                        ],
                        "final_checkpoint_score": final_score,
                    },
                )
                for failure in state.publish_latest_state(
                    artifacts.state_dir, state_path, progress
                ):
                    logger.write(
                        f"WARNING: could not prune old training state: {failure}\n"
                    )
                if final_score is not None:
                    selection.publish_selection(output, selected, args.top_k)
                if evicted is not None:
                    evicted.unlink(missing_ok=True)
            logger.log_metrics(
                {
                    "type": "pipeline_timing",
                    "stage": "finetune",
                    "epoch": epoch,
                    **timings.report(),
                }
            )
            logger.flush()
    logger.write(
        f"Training completed. Selected {len(selected)} checkpoint(s) for test evaluation.\n"
    )
    logger.flush()
    return selected
