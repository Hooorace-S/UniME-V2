from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
import typing
from collections import abc
from pathlib import Path

import torch

import models
from models import checkpoints, model_contracts
from source import logger
from source.config import common, evaluate as config
from source.evaluation import evaluate as evaluation, planning, reports
from source.training import runtime


def _check_destination(
    output: Path,
    plan: abc.Sequence[planning.EvaluationTask],
    split: str,
    overwrite: bool,
) -> None:
    """Restrict replacement to a directory containing only the selected plan's standard reports."""
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise FileExistsError(
            f"Expected an evaluation directory without a symbolic link: {output}"
        )
    if not output.exists() or not any(output.iterdir()):
        return
    if not overwrite:
        raise FileExistsError(
            f"Evaluation output directory is not empty; use --overwrite for prior standard outputs: {output}"
        )
    allowed = {
        output / name for name in ("evaluate.log", "metrics.jsonl", "summary.json")
    }
    full_goat = planning.is_full_goat(plan)
    for task in plan:
        aggregate, details = reports.evaluation_paths(
            output / task.output_subdir, split
        )
        allowed.add(aggregate)
        if not full_goat:
            allowed.add(details)
    directories = {parent for path in allowed for parent in path.parents}
    for path in output.rglob("*"):
        if path.is_symlink() or not (
            (path.is_file() and path in allowed)
            or (path.is_dir() and path in directories)
        ):
            raise FileExistsError(
                f"Refusing to replace unrelated evaluation artifacts: {path}"
            )


@contextlib.contextmanager
def _staged_outputs(
    output: Path,
    plan: abc.Sequence[planning.EvaluationTask],
    split: str,
    overwrite: bool,
) -> abc.Iterator[Path]:
    """Keep the previous complete run until the new reports, logs and summary are ready."""
    _check_destination(output, plan, split, overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=f".{output.name}."
    ) as directory:
        staging = Path(directory)
        yield staging
        # A long evaluation can outlive other writers. Recheck before moving the original directory.
        _check_destination(output, plan, split, overwrite)
        if not output.exists():
            staging.replace(output)
            return
        previous = staging.with_name(f"{staging.name}.previous")
        output.replace(previous)
        try:
            staging.replace(output)
        except BaseException:
            previous.replace(output)
            raise
        shutil.rmtree(previous)


def main(argv: list[str] | None = None) -> None:
    """Load one checkpoint and write accelerated validation or test scores."""
    args = config.parse_args(argv)
    common.configure_visible_devices(args)
    runtime.setup_seed(args.seed, deterministic=args.deterministic)

    optimized = bool(args.optimized)
    plan = planning.build_evaluation_plan(
        args.dataset_name,
        args.data_path,
        split=args.split,
        split_list=args.membership_file,
        evaluation_plan=args.evaluation_plan,
        evaluation_data_root=args.evaluation_data_root,
        ssa_data_root=args.ssa_data_root,
        ucsf_data_root=args.ucsf_data_root,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = checkpoints.checkpoint_metadata(checkpoint)
    if metadata["model_name"] != args.model_name:
        raise ValueError(
            f"Checkpoint model {metadata['model_name']} differs from --model {args.model_name}"
        )
    region_supervision = metadata["region_supervision"]
    for dataset in dict.fromkeys(task.dataset for task in plan):
        checkpoints.validate_checkpoint_dataset(
            metadata,
            dataset,
            allow_dataset_transfer=args.allow_dataset_transfer,
            require_goat_source=planning.is_full_goat(plan),
        )
    package = model_contracts.model_package(args.model_name, optimized=optimized)
    model_config = checkpoints.checkpoint_model_config(
        metadata,
        package.Config(num_classes=args.num_classes - int(region_supervision)),
        crop_size=args.crop_size,
        cnn_basic_dims=args.cnn_basic_dims,
        decoder_basic_dims=args.decoder_basic_dims,
    )
    model = models.create_model(
        args.model_name, optimized=optimized, config=model_config
    )
    models.load_checkpoint(model, checkpoint)
    epoch = metadata["epoch"]
    source = metadata["dataset_name"]
    del checkpoint
    output = Path(args.output_dir).expanduser()
    settings = evaluation.InferenceConfig(
        dataset=args.dataset_name,
        output_dir=output,
        split=args.split,
        epoch=epoch,
        crop_size=model_config.crop_size,
        overlap=args.overlap,
        window_batch_size=4
        if args.eval_window_batch_size is None
        else args.eval_window_batch_size,
        masks=args.masks,
        tta=args.tta,
        precision=common.inference_precision(typing.cast(str, args.mixed_precision)),
        device=args.device,
        compile_model=args.compile,
        attention_backend=args.attention_backend,
        deterministic=args.deterministic,
        region_supervision=region_supervision,
        write_outputs=False,
    )
    with (
        _staged_outputs(output, plan, args.split, args.overwrite) as staging,
        logger.Logger(staging / "evaluate.log", staging / "metrics.jsonl") as log,
    ):
        if metadata.get("lambda_cls") == 0:
            log.write(
                "WARNING: Classification loss was disabled. Evaluation still applies the CLS gate.\n"
            )
        results = evaluation.evaluate_plan(
            model,
            plan,
            settings,
            workers=args.num_workers,
            seed=args.seed,
            batch_size=args.batch_size,
            prefetch_factor=args.prefetch_factor,
            pin_memory=args.eval_pin_memory,
            persistent_workers=args.persistent_workers,
            logger=log,
            checkpoint_dataset=source,
            training_config=metadata.get("training_config"),
        )
        summary_rows = []
        for task, summary in zip(plan, results, strict=True):
            summary.write(epoch, directory=staging / task.output_subdir)
            scores = ", ".join(
                f"{name}={value:.6f}" for name, value in summary.metrics.items()
            )
            cohort = task.cohort or f"{task.dataset}/{task.split_list.stem}"
            log.write(
                f"{cohort} ({summary.case_count} cases) {scores}\nSaved {summary.aggregate_path}\n"
            )
            if summary.long_form_path is not None:
                log.write(f"Saved {summary.long_form_path}\n")
            summary_rows.append(
                {
                    "dataset": task.dataset,
                    "split": args.split,
                    "epoch": epoch,
                    "case_count": summary.case_count,
                    "mask_names": summary.mask_names,
                    "average": summary.metrics,
                    **evaluation.report_metadata(plan, task, summary),
                }
            )
        (staging / "summary.json").write_text(
            json.dumps(
                {
                    "epoch": epoch,
                    "training_dataset": source,
                    "split": args.split,
                    "tta_views": 8 if settings.tta else 1,
                    "precision": settings.precision,
                    "optimized": optimized,
                    "region_supervision": region_supervision,
                    "cohorts": summary_rows,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
