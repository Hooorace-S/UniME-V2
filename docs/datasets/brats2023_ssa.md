# BraTS 2023 SSA

Extract `ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData.zip` under `raw/BraTS-2023-SSA/`.
Keep the `_V2` suffix on the extracted folder.

```text
raw/BraTS-2023-SSA/
└── ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2/
```

## Preprocessing

```bash
python scripts/data_process/process_brats2023_ssa.py --config configs/preprocessing/brats2023_ssa.yaml
```

## External evaluation

The [GoAT pipeline](brats2024_goat.md#training) includes SSA. To test SSA separately,
use your GoAT checkpoint and its matching model size.

```bash
python evaluate.py --model UniMEV2Base --dataset BraTS-2023-SSA \
  --data-root prepared/BraTS-2023-SSA --checkpoint path/to/goat.pth --output-dir runs/external/SSA
```
