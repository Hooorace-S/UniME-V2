from __future__ import annotations

import torch

import models
from source import logger
from source.config import common, pretrain as config
from source.data import loaders
from source.training import runtime
from source.training.pretrain import engine as training


def main(args: config.PretrainConfig | None = None) -> None:
    args = config.parse_args() if args is None else args
    common.configure_visible_devices(args)
    device = torch.device(args.device)
    runtime.setup_seed(args.seed, deterministic=args.deterministic)
    artifacts = logger.RunArtifacts.build(args)
    with logger.Logger(artifacts=artifacts) as log:
        train_loader = loaders.setup_pretrain_dataloader(args)
        model = models.create_pretrain_model(
            args.model_name,
            crop_size=args.crop_size,
            max_masked_modalities=args.num_mask_modalities,
            patch_mask_ratio=args.mask_ratio,
            checkpoint_transformer_blocks=args.checkpoint_transformer_blocks,
            checkpoint_decoder=args.checkpoint_decoder,
            checkpoint_tokenizer=args.checkpoint_tokenizer,
        )
        if args.compile:
            model.compile(mode=args.compile_mode, dynamic=False)
        training.pretrain_brats(args, model, train_loader, log, device)
        log.write(
            "Pretraining completed. Encoder weights are under weights/; resume state is under state/.\n"
        )


if __name__ == "__main__":
    main()
