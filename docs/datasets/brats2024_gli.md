# BraTS 2024 GLI

Extract all three post-treatment glioma archives under `raw/BraTS-2024-GLI/`.
The converter expects the folder names in the second column.

| Archive | Extracted folder |
| --- | --- |
| `BraTS2024-BraTS-GLI-AdditionalTrainingData.zip` | `training_data_additional/` |
| `BraTS2024-BraTS-GLI-TrainingData.zip` | `training_data1_v2/` |
| `BraTS2024-BraTS-GLI-ValidationData.zip` | `validation_data/` |

## Preprocessing and training

```bash
python scripts/data_process/process_brats2024_gli.py --config configs/preprocessing/brats2024_gli.yaml
bash scripts/pipeline.sh --dataset BraTS-2024-GLI --model UniMEV2Base
```
