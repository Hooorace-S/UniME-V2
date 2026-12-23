# BraTS 2025 GLI

Combine the three [BraTS 2024 GLI](brats2024_gli.md) archives for postoperative scans
with the two BraTS 2025 GLI-PRE archives for preoperative scans. Extract all five under the same root.

```text
raw/BraTS-2025-GLI/
├── training_data_additional/
├── training_data1_v2/
├── validation_data/
├── BraTS2025-GLI-PRE-Challenge-TrainingData/
└── BraTS2025-GLI-PRE-Challenge-ValidationData/
```

## Preprocessing and training

```bash
python scripts/data_process/process_brats2025_gli.py --config configs/preprocessing/brats2025_gli.yaml
bash scripts/pipeline.sh --dataset BraTS-2025-GLI --model UniMEV2Base
```
