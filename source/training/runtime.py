from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, TYPE_CHECKING, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from timm.scheduler.cosine_lr import CosineLRScheduler
from tqdm import tqdm

from source.config import common
from source.config.pretrain import PretrainConfig

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter
    from source.config.finetune import TrainingConfig
    from source.logger import Logger
    from source.training import state as training_state


def setup_seed(random_seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch runtime streams.

    Args:
        random_seed (int): Nonnegative base process seed.
        deterministic (bool): Whether to request deterministic PyTorch
            algorithms and disable cuDNN benchmarking.

    Raises:
        ValueError: If ``random_seed`` is negative.
    """

    seed = int(random_seed)
    common.validate_counts(0, random_seed=seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_float32_matmul_precision("highest" if deterministic else "high")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.allow_tf32 = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = not deterministic


def setup_optimizer(args: Any, model: nn.Module) -> torch.optim.AdamW:
    """Apply configured AdamW betas and decay to every parameter in model order."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.base_lr,
        betas=(float(args.adam_beta1), float(args.adam_beta2)),
        weight_decay=args.weight_decay,
    )


def setup_scheduler(args: Any, optimizer: torch.optim.Optimizer) -> CosineLRScheduler:
    """Advance linear warmup and cosine decay on successful optimizer updates."""
    updates = int(args.num_epochs * args.iter_per_epoch)
    common.validate_counts(
        1, num_epochs=int(args.num_epochs), iter_per_epoch=int(args.iter_per_epoch)
    )
    if not 0.0 <= float(args.warmup_ratio) < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    return CosineLRScheduler(
        optimizer,
        t_initial=updates,
        lr_min=args.min_lr,
        warmup_lr_init=args.warmup_lr,
        warmup_t=int(args.warmup_ratio * updates),
        cycle_limit=1,
        t_in_epochs=False,
    )


def rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, Torch and CUDA streams in weights-only-safe containers."""
    numpy_state = cast(tuple[str, np.ndarray, int, int, float], np.random.get_state())
    return {
        "python": random.getstate(),
        "numpy": (
            numpy_state[0],
            torch.from_numpy(numpy_state[1].copy()),
            *numpy_state[2:],
        ),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore all captured streams without consuming random values."""
    random.setstate(state["python"])
    name, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((name, keys.cpu().numpy(), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


@contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Keep validation and diagnostics out of the training random streams."""
    state = rng_state()
    try:
        yield
    finally:
        restore_rng_state(state)


def training_iterator(
    loader: DataLoader, device: torch.device
) -> Callable[[], Iterator[Any]]:
    """Reuse one CUDA stream and rotation table across epochs and shuffled loader restarts."""
    from source.data import datasets

    if isinstance(loader.dataset, (datasets.FinetuneCrops, datasets.PretrainCrops)):
        from source.data import triton_augmentation

        return triton_augmentation.Prefetcher(loader, device).batches
    return partial(training_batches, loader)


def training_batches(loader: DataLoader) -> Generator[Any, None, None]:
    """Keep one CPU batch ahead to preserve augmentation and model RNG ordering.

    Iteration starts lazily. The original training loader fetched the next batch before yielding the current one;
    preserving that order matters when augmentation and model masking share the process RNG with zero workers.
    """
    from source.data import loaders

    iterator = iter(loader)
    exhausted = object()
    try:
        current = next(iterator, exhausted)
        if current is exhausted:
            return
        for following in iterator:
            yield current
            current = following
        yield current
    finally:
        loaders.close_dataloader_iterator(loader, iterator, release_workers=False)


def optimizer_update(
    model: nn.Module,
    batches: Iterator[Any],
    objective: Callable[[nn.Module, Any], dict[str, torch.Tensor]],
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineLRScheduler,
    scaler: torch.amp.GradScaler,
    ema: training_state.StatefulEMA | None,
    progress: training_state.TrainingProgress,
    device: torch.device,
    mixed_precision: str = "no",
    accumulation_steps: int = 1,
    grad_clip: float = 1.0,
) -> dict[str, torch.Tensor] | None:
    """Consume one accumulation window and advance model, EMA and schedule only after a finite update.

    A rejected microbatch discards the whole window, while remaining batches are consumed to preserve the sampling
    budget. FP16 overflows lower the scale and reset its growth clock without advancing optimizer or EMA state.
    """
    common.validate_counts(1, accumulation_steps=accumulation_steps)
    optimizer.zero_grad(set_to_none=True)
    progress.attempted_updates += 1
    totals: dict[str, torch.Tensor] = {}
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    for index in range(accumulation_steps):
        batch = next(batches)
        with torch.autocast(device.type, dtype=dtype, enabled=mixed_precision != "no"):
            losses = objective(model, batch)
        loss = losses["total"]
        if not bool(torch.isfinite(loss.detach()).all()):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(index + 1, accumulation_steps):
                next(batches)
            progress.nonfinite_skips += 1
            return None
        scaler.scale(loss / accumulation_steps).backward()
        for name, value in losses.items():
            totals[name] = totals.get(name, 0) + value.detach().float()
    scaler.unscale_(optimizer)
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # GradScaler checks individual gradients. Even when each is finite, their combined FP32 norm can overflow.
    if not torch.isfinite(grad_norm):
        if scaler.is_enabled():
            scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
            scale_state = scaler.state_dict()
            scale_state["_growth_tracker"] = 0
            scaler.load_state_dict(scale_state)
            progress.overflow_skips += 1
        else:
            progress.nonfinite_skips += 1
        optimizer.zero_grad(set_to_none=True)
        return None
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < scale:
        progress.overflow_skips += 1
        optimizer.zero_grad(set_to_none=True)
        return None
    progress.successful_updates += 1
    if ema is not None:
        ema.update(model)
    scheduler.step_update(progress.successful_updates)
    result = {name: value / accumulation_steps for name, value in totals.items()}
    result["grad_norm"] = grad_norm.detach().float()
    return result


def scalar_metrics(
    metrics: Mapping[str, torch.Tensor], classification_weight: float
) -> dict[str, float]:
    """Copy scalars to the host together and report unweighted class-presence loss."""
    values = torch.stack([value.reshape(()) for value in metrics.values()])
    result = dict(zip(metrics, values.tolist(), strict=True))
    if classification_weight:
        result["classification"] /= classification_weight
    return result


def train_one_epoch(
    args: TrainingConfig | PretrainConfig,
    model: nn.Module,
    train_loader: DataLoader,
    *,
    epoch: int,
    batches: Callable[[], Iterator[Any]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineLRScheduler,
    scaler: torch.amp.GradScaler,
    ema: training_state.StatefulEMA | None,
    progress: training_state.TrainingProgress,
    device: torch.device,
    writer: SummaryWriter,
    logger: Logger,
    timings: PipelineTimings,
    release_workers: bool,
) -> float:
    """Run the fixed update budget and average only accepted steps.

    Pretraining consumes the configured number of microbatches per update. Fine-tuning
    takes one batch per update and starts a new shuffled pass when a loader runs out.
    """
    from source.data import loaders

    pretraining = isinstance(args, PretrainConfig)
    if pretraining:
        title, label, record_type = "Pretrain Epoch", "Pretraining epoch", "pretrain"
        accumulation = args.gradient_accumulation_steps
        classification_weight = 0.0
        names = ("total", "grad_norm")
    else:
        title, label, record_type = "Epoch", "Epoch", "train"
        classification_weight = args.lambda_cls
        accumulation = 1
        names = (
            "fusion",
            "deep",
            "auxiliary",
            "reconstruction",
            "classification",
            "total",
            "grad_norm",
        )

    def objective(network: nn.Module, batch: Any) -> dict[str, torch.Tensor]:
        if pretraining:
            images = batch.to(device, non_blocking=True)
            return {"total": criterion(network(images), images)}
        images, labels, masks, _ = batch
        images, labels, masks = (
            value.to(device, non_blocking=True) for value in (images, labels, masks)
        )
        return criterion(network(images, masks), labels, images, masks)

    model.train()
    started = time.perf_counter()
    totals = {
        name: torch.zeros((), device=device, dtype=torch.float32) for name in names
    }
    attempted_before = progress.attempted_updates
    successful_before = progress.successful_updates
    nonfinite_before = progress.nonfinite_skips
    overflow_before = progress.overflow_skips
    with timings.measure("loader_iter_host"):
        iterator = batches()
    try:
        with tqdm(
            range(args.iter_per_epoch), desc=f"{title} {epoch}/{args.num_epochs}"
        ) as bar:
            for index in bar:
                window = iterator
                if not pretraining:
                    with timings.measure("loader_next_host", sample=True):
                        try:
                            batch = next(iterator)
                        except StopIteration:
                            iterator = batches()
                            try:
                                batch = next(iterator)
                            except StopIteration as error:
                                raise ValueError(
                                    "Fine-tuning loader produced no batches"
                                ) from error
                    if index == 0:
                        timings.record(
                            "first_batch_host", time.perf_counter() - started
                        )
                    window = iter((batch,))
                    del batch
                with timings.measure("optimizer_step_host", sample=True):
                    update = optimizer_update(
                        model,
                        window,
                        objective,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        ema=ema,
                        progress=progress,
                        device=device,
                        mixed_precision=args.mixed_precision,
                        accumulation_steps=accumulation,
                        grad_clip=args.grad_clip_norm,
                    )
                del window
                if pretraining and index == 0:
                    timings.record("first_update_host", time.perf_counter() - started)
                if update is None:
                    continue
                for name, value in update.items():
                    totals[name] += value
                if (index + 1) % args.log_freq:
                    continue
                metrics = scalar_metrics(update, classification_weight)
                lr = float(optimizer.param_groups[0]["lr"])
                bar.set_postfix({"Loss": f"{metrics['total']:.4f}", "LR": f"{lr:.2e}"})
                if pretraining:
                    scalars = (
                        ("Pretrain/Train_Loss", metrics["total"]),
                        ("Pretrain/LR_Min", lr),
                        ("Pretrain/LR_Max", lr),
                        ("Pretrain/Grad_Norm", metrics["grad_norm"]),
                    )
                else:
                    scalars = (
                        ("Loss/fusion", metrics["fusion"]),
                        ("Loss/deep_supervision", metrics["deep"]),
                        ("Loss/auxiliary", metrics["auxiliary"]),
                        ("Loss/reconstruction", metrics["reconstruction"]),
                        ("Loss/total", metrics["total"]),
                        ("Loss/classification", metrics["classification"]),
                        ("Learning_Rate/min", lr),
                        ("Learning_Rate/max", lr),
                        ("Optimization/grad_norm", metrics["grad_norm"]),
                        (
                            "Optimization/skipped_updates",
                            progress.nonfinite_skips + progress.overflow_skips,
                        ),
                    )
                for tag, value in scalars:
                    writer.add_scalar(tag, value, progress.successful_updates)
    finally:
        with timings.measure("worker_release_host"):
            loaders.close_dataloader_iterator(
                train_loader, iterator, release_workers=release_workers
            )

    accepted = progress.successful_updates - successful_before
    if accepted == 0:
        raise RuntimeError(
            f"{label} {epoch} produced no successful optimizer updates; refusing to save invalid state"
        )
    averages = scalar_metrics(
        {name: value / accepted for name, value in totals.items()},
        classification_weight,
    )
    average = averages["total"]
    lr = float(optimizer.param_groups[0]["lr"])
    elapsed = time.perf_counter() - started
    timings.record("train_host", elapsed)
    epoch_metrics = {
        "type": record_type,
        "epoch": epoch,
        "lr_min": lr,
        "lr_max": lr,
        "grad_norm": averages["grad_norm"],
        "successful_updates": progress.successful_updates,
        "epoch_successful_updates": accepted,
        "nonfinite_skips": progress.nonfinite_skips,
        "epoch_nonfinite_skips": progress.nonfinite_skips - nonfinite_before,
        "overflow_skips": progress.overflow_skips,
        "epoch_overflow_skips": progress.overflow_skips - overflow_before,
    }
    if pretraining:
        logger.log_metrics(
            {
                **epoch_metrics,
                "epoch_attempted_updates": progress.attempted_updates
                - attempted_before,
                "epoch_micro_batches_consumed": args.iter_per_epoch * accumulation,
                "micro_batch_size": args.batch_size,
                "gradient_accumulation_steps": accumulation,
                "effective_batch_size": args.batch_size * accumulation,
                "train_recon_loss": average,
                "time": elapsed,
            }
        )
        logger.write(
            f"[Pretrain] Epoch {epoch} | reconstruction {average:.4f} | grad norm {averages['grad_norm']:.4f} | "
            f"updates {accepted}/{args.iter_per_epoch}.\n"
        )
        writer.add_scalar("Pretrain/Train_Epoch_Loss", average, epoch)
    else:
        logger.log_metrics(
            {
                **epoch_metrics,
                "fusion_loss": averages["fusion"],
                "deep_loss": averages["deep"],
                "aux_loss": averages["auxiliary"],
                "reconstruction_loss": averages["reconstruction"],
                "total_loss": average,
                "time": elapsed,
                "classification_loss": averages["classification"],
            }
        )
        logger.write(
            f"Epoch {epoch} training completed in {elapsed:.2f}s - loss {average:.4f} - updates {accepted}.\n"
        )
    return average


@dataclass
class PipelineTimings:
    """Measure host phase durations without additional CUDA synchronization."""

    started_at: float = field(default_factory=time.perf_counter)
    durations: dict[str, float] = field(default_factory=dict)
    samples: dict[str, list[float]] = field(default_factory=dict)

    def record(self, name: str, duration: float, *, sample: bool = False) -> None:
        elapsed = max(0.0, float(duration))
        self.durations[name] = self.durations.get(name, 0.0) + elapsed
        if sample:
            self.samples.setdefault(name, []).append(elapsed)

    @contextmanager
    def measure(self, name: str, *, sample: bool = False) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, time.perf_counter() - started, sample=sample)

    def report(self) -> dict[str, object]:
        metrics: dict[str, object] = {
            "timing_clock": "perf_counter_host_no_cuda_synchronize",
            "loader_next_scope": "includes_one_batch_lookahead",
            "epoch_wall_s": time.perf_counter() - self.started_at,
            "validation_host_s": 0.0,
            "checkpoint_host_s": 0.0,
            **{f"{name}_s": value for name, value in self.durations.items()},
        }
        for name, samples in self.samples.items():
            p50, p95 = np.percentile(samples, (50, 95))
            metrics[f"{name}_p50_s"] = float(p50)
            metrics[f"{name}_p95_s"] = float(p95)
            metrics[f"{name}_count"] = len(samples)
        return metrics
