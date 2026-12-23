# UCSF-PDGM

Download the skull-stripped NIfTI files from [TCIA](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=119705830)
for the [199 selected scans](../../splits/UCSF-PDGM/zero_shot_test.txt).
Keep the four-digit IDs. Case folders may also end in `_nifti`.

```text
raw/UCSF-PDGM/
└── UCSF-PDGM-0005/
    ├── UCSF-PDGM-0005_FLAIR.nii.gz
    ├── UCSF-PDGM-0005_T1c.nii.gz
    ├── UCSF-PDGM-0005_T1.nii.gz
    ├── UCSF-PDGM-0005_T2.nii.gz
    └── UCSF-PDGM-0005_tumor_segmentation.nii.gz
```

## Preprocessing

```bash
python scripts/data_process/process_ucsf_pdgm.py --config configs/preprocessing/ucsf_pdgm.yaml
```

## External evaluation

The [GoAT pipeline](brats2024_goat.md#training) includes UCSF-PDGM. To test it separately,
use your GoAT checkpoint and its matching model size.

```bash
python evaluate.py --model UniMEV2Base --dataset UCSF-PDGM \
  --data-root prepared/UCSF-PDGM --checkpoint path/to/goat.pth --output-dir runs/external/UCSF-PDGM
```
