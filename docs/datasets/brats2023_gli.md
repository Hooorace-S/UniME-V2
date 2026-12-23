# BraTS 2023 GLI

Extract both adult glioma archives with the following directory names.

```text
raw/BraTS-2023-GLI/
├── ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/
└── ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData/
```

## Preprocessing and training

```bash
python scripts/data_process/process_brats2023_gli.py --config configs/preprocessing/brats2023_gli.yaml
bash scripts/pipeline.sh --dataset BraTS-2023-GLI --model UniMEV2Base
```
