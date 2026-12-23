# BraTS 2025 MET

Download both **batch 1** archives from the [BraTS Lighthouse challenge](https://www.synapse.org/Synapse:syn64153130)
and extract them under `raw/BraTS-2025-MET/`.

| Archive | Extracted folder |
| --- | --- |
| `MICCAI-LH-BraTS2025-MET-Challenge-TrainingData_batch1.zip` | `MICCAI-LH-BraTS2025-MET-Challenge-Training/` |
| `MICCAI-LH-BraTS2025-MET-Challenge-ValidationData_batch1.zip` | `Validation/` |

Keep the `UCSD - Training/` subfolder inside the training directory and leave the original masks unchanged.

## Preprocessing and training

```bash
python scripts/data_process/process_brats2025_met.py --config configs/preprocessing/brats2025_met.yaml
bash scripts/pipeline.sh --dataset BraTS-2025-MET --model UniMEV2Small
```
