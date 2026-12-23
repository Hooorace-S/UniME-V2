# BraTS 2024 GoAT

Extract all three archives. The second archive uses `Without` in its filename.
The extracted folder must use `WithOut` with a capital **O**.

```text
raw/BraTS-2024-GoAT/
├── MICCAI2024-BraTS-GoAT-TrainingData-With-GroundTruth/
├── MICCAI2024-BraTS-GoAT-TrainingData-WithOut-GroundTruth/
└── MICCAI2024-BraTS-GoAT-ValidationData/
```

## Preprocessing

```bash
python scripts/data_process/process_brats2024_goat.py --config configs/preprocessing/brats2024_goat.yaml
```

## Training

Prepare [BraTS-2023-SSA](brats2023_ssa.md) and [UCSF-PDGM](ucsf_pdgm.md) before running
the full pipeline. Set `RUN_EVALUATION=0` to skip the test stage.

```bash
bash scripts/pipeline.sh --dataset BraTS-2024-GoAT --model UniMEV2Base
```

## Evaluation

The default test covers 270 GoAT, 60 SSA and 199 UCSF-PDGM scans.
To test only the GoAT scans, use `--evaluation-plan single` with your fine-tuned checkpoint.

```bash
python evaluate.py --model UniMEV2Base --dataset BraTS-2024-GoAT \
  --data-root prepared/BraTS-2024-GoAT --checkpoint path/to/goat.pth \
  --evaluation-plan single --output-dir runs/goat
```
