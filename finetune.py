from __future__ import annotations

from typing import cast

import torch

import models
from models import checkpoints, model_contracts
from source import logger
from source.config import common, finetune as config
from source.data import loaders
from source.evaluation import evaluate as evaluation, planning
from source.training import runtime
from source.training.finetune import engine as training


def _build_model(args: config.TrainingConfig) -> models.NativeModel:
    package = model_contracts.model_package(args.model_name)
    snapshot = args.resume_snapshot
    geometry = dict(snapshot[1]["model_config"]) if snapshot else {}
    geometry.update(
        crop_size=args.crop_size,
        num_classes=args.num_classes - int(args.region_supervision),
    )
    model = models.create_model(
        args.model_name,
        config=package.Config(**geometry),
        cnn_basic_dims=args.cnn_basic_dims,
        decoder_basic_dims=args.decoder_basic_dims,
        checkpoint_config={
            "encoder": bool(args.checkpoint_encoder),
            "regularizer": bool(args.checkpoint_regularizer),
            "decoder": bool(args.checkpoint_decoder),
            "tokenizer": bool(args.checkpoint_tokenizer),
        },
        checkpoint_transformer_blocks=args.checkpoint_transformer_blocks,
        checkpoint_cnn_stages=args.checkpoint_cnn_stages,
    )
    if args.encoder_checkpoint and not args.resume_state:
        payload = torch.load(
            args.encoder_checkpoint, map_location="cpu", weights_only=True
        )
        checkpoints.validate_checkpoint_model_config(model, payload, encoder_only=True)
        model.load_encoder_state_dict(payload["model_state_dict"])
    return model


def main(argv: list[str] | None = None) -> None:
    args = config.parse_args(argv)
    args.resolve_resume_augmentation()
    common.configure_visible_devices(args)
    if args.augmentation == "extensive" and not torch.cuda.is_available():
        raise RuntimeError("Extensive augmentation requires an available CUDA device")
    device = torch.device(args.device)
    runtime.setup_seed(args.seed, deterministic=args.deterministic)
    plan = ()
    if args.test:
        plan = planning.build_evaluation_plan(
            args.dataset_name,
            args.data_path,
            split_list=args.test_list,
            evaluation_plan=args.evaluation_plan,
            evaluation_data_root=args.evaluation_data_root,
            ucsf_data_root=args.ucsf_data_root,
            ssa_data_root=args.ssa_data_root,
        )
        planning.validate_evaluation_plan(plan)
    artifacts = logger.RunArtifacts.build(args)
    with logger.Logger(artifacts=artifacts) as log:
        model = _build_model(args)
        if args.compile:
            model.compile(mode="default")
        train_loader, val_loader = loaders.setup_train_val_dataloaders(
            args, shared_intensity_across_modalities=True
        )
        selected = training.train_brats(
            args,
            model,
            train_loader,
            val_loader,
            str(artifacts.validation_csv),
            log,
            device,
        )
        del train_loader, val_loader
        if args.test:
            precision = args.eval_mixed_precision or args.mixed_precision
            evaluation.evaluate_planned_checkpoints(
                model,
                plan,
                evaluation.InferenceConfig(
                    dataset=args.dataset_name,
                    output_dir=artifacts.root / "evaluation",
                    split="test",
                    crop_size=args.crop_size,
                    overlap=args.overlap,
                    window_batch_size=cast(int, args.eval_window_batch_size),
                    tta=args.tta,
                    precision=common.inference_precision(precision),
                    device=device,
                    compile_model=args.compile,
                    attention_backend=args.attention_backend,
                    deterministic=args.deterministic,
                    region_supervision=args.region_supervision,
                ),
                selected,
                logger=log,
                workers=args.eval_num_workers,
                seed=args.seed,
                prefetch_factor=args.eval_prefetch_factor,
                pin_memory=args.eval_pin_memory,
            )
        log.write(
            "Fine-tuning completed. Weights are under weights/; full resume state is under state/.\n"
        )


if __name__ == "__main__":
    main()
