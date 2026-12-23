# Dataset preparation

Open a dataset guide for the required files and commands. Counts refer to scans with segmentation
masks in the [fixed splits](../../splits/).

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| [BraTS-2023-GLI](brats2023_gli.md) | 876 | 125 | 250 |
| [BraTS-2024-GLI](brats2024_gli.md) | 945 | 135 | 270 |
| [BraTS-2024-GoAT](brats2024_goat.md) | 946 | 135 | 270 |
| [BraTS-2025-GLI](brats2025_gli.md) | 2,014 | 280 | 578 |
| [BraTS-2025-MET](brats2025_met.md) | 906 | 129 | 259 |
| [BraTS-2023-SSA](brats2023_ssa.md) | — | — | 60 |
| [UCSF-PDGM](ucsf_pdgm.md) | — | — | 199 |

BraTS 2023 and 2024 GLI use scan-level splits, so a patient may appear in multiple sets.
BraTS 2025 GLI uses patient-level splits. GoAT also uses SSA and UCSF-PDGM for external testing.

## Run the converters

Run all commands from the repository root. Extract the official archives under `raw/<dataset>/`
and keep the original scan IDs. Use `--raw-root` to specify a different input directory.
The converter writes to `prepared/<dataset>/`, which must be new or empty.

Append `--dry-run` to check the inputs before conversion. For example, this command checks **BraTS-2025-GLI**.

```bash
python scripts/data_process/process_brats2025_gli.py --config configs/preprocessing/brats2025_gli.yaml --dry-run
```
