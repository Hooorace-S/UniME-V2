# UniME-V2 for Brain Tumor Segmentation with Missing Modalities

Official implementation of **UniME-V2: Unlocking the Potential of Two-Stage Heterogeneous Learning for Brain Tumor Segmentation with Missing Modalities**.

---

## Dive into Two-stage Heterogeneous Learning

<div align="center">
  <img src="figs/readme/01-two-stage-learning.png" alt="Three approaches to brain tumor segmentation with missing MRI modalities" width="100%">
</div>

***Fig. 1. (a) Segmentation with missing MRI modalities.** Different colors indicate different tumor regions, and “Missing” denotes the unavailable modalities. **(b) Representation-oriented methods.** Knowledge learned from complete modalities guides representation learning from incomplete inputs. **(c) Fusion-based methods.** Features from available modalities are extracted separately and fused for segmentation. **(d) Two-stage heterogeneous learning framework.** It separates representation learning from task-specific modeling in both architecture design and the training stages. <img src="figs/readme/archive.svg" alt="The archive icon" height="16" align="texttop">&nbsp;marks modules initialized from pretrained weights, whereas <img src="figs/readme/flame.svg" alt="the flame icon" height="16" align="texttop">&nbsp;indicates modules trained from scratch.*

<div align="center">
  <img src="figs/readme/02-spatial-cosine-similarity.png" alt="Spatial similarity maps from a pretrained encoder and an encoder trained from scratch" width="100%">
</div>

***Fig. 2. Spatial cosine similarity across Uni-Encoder-V2 Transformer blocks.** Colored strips match variants (a) and (b) in Fig. 10 of the paper. Rows correspond to the four modality streams under complete (top) and incomplete (bottom) inputs, where “Missing” denotes unavailable modalities. Brighter colors indicate higher similarity to the reference token&nbsp;(★), and red contours outline the tumor region.*

---

## From UniME to UniME-V2

<table>
  <tr>
    <td width="42%" valign="middle">
      <p><strong>Fig. 3. Design roadmap from UniME to UniME-V2.</strong></p>
      <p>On BraTS-2025-GLI, we first average each region’s Dice similarity coefficient (DSC, %)
      over all 15 modality combinations. We then average these scores across regions.</p>
      <p><strong>Colored bars</strong> show the mean DSC for the four directly predicted regions.</p>
      <ul>
        <li>Enhancing tumor (ET)</li>
        <li>Resection cavity (RC)</li>
        <li>Nonenhancing tumor core (NETC)</li>
        <li>Surrounding nonenhancing FLAIR hyperintensity (SNFH)</li>
      </ul>
      <p><strong>Gray bars</strong> extend to the mean DSC for all six evaluation regions,
      including whole tumor (WT) and tumor core (TC).</p>
      <p><strong>Stars</strong> indicate the number of model parameters in millions (M).</p>
    </td>
    <td width="58%" align="center" valign="middle">
      <a href="figs/readme/03-design-roadmap.png">
        <img src="figs/readme/03-design-roadmap.png" alt="Mean DSC and parameter counts for each design change from UniME to the four UniME-V2 variants" width="100%">
      </a>
    </td>
  </tr>
</table>

<div align="center">
  <img src="figs/readme/04-stage-1-pretraining.png" alt="Modality and patch masking followed by four Transformer streams, gated fusion and MRI reconstruction" width="100%">
</div>

***Fig. 4. Overview of Uni-Encoder-V2 and its pretraining.** Uni-Encoder-V2 uses a multi-stream Vision Transformer backbone to model cross-modal relationships through masked image modeling. Each modality is assigned to a separate stream, and the Gated Stream Mixer (GSM) combines these streams into a unified representation. A lightweight decoder reconstructs the multimodal input and is discarded after pretraining.*

<div align="center">
  <img src="figs/readme/05-stage-2-fine-tuning.png" alt="Four Progressive Scale–Depth adapters connect modality-specific CNNs to the pretrained Transformer" width="100%">
</div>

***Fig. 5. Overview of UniME-V2 and its fine-tuning.** UniME-V2 extends the pretrained Uni-Encoder-V2 with modality-specific CNN encoders. The Progressive Scale-Depth (PSD) adapters inject multi-scale CNN features into Uni-Encoder-V2 at different depths. An auxiliary regularizer adds missing-modality reconstruction, tumor-region presence prediction, and region segmentation to help reduce the objective gap between pretraining and fine-tuning. <img src="figs/readme/archive.svg" alt="The archive icon" height="16" align="texttop">&nbsp;marks modules initialized from pretrained weights, whereas <img src="figs/readme/flame.svg" alt="the flame icon" height="16" align="texttop">&nbsp;indicates modules trained from scratch.*

## Model variants

| Model (`--model`) | Embedding width | Blocks | Attention heads | Parameters |
| --- | ---: | ---: | ---: | ---: |
| UniMEV2Small | 384 | 8 | 6 | 24.3M |
| UniMEV2Base | 512 | 12 | 8 | 50.5M |
| UniMEV2Medium | 640 | 12 | 10 | 82.6M |
| UniMEV2Large | 768 | 12 | 12 | 123.1M |

***Note.** If GPU memory is limited, try enabling activation checkpointing for individual modules.*

## Environment

Training requires Linux, CUDA-enabled PyTorch and Triton.

```bash
conda create -n unime-v2 python=3.14 -y
conda activate unime-v2
python -m pip install -r requirements.txt
```

## Preprocessing

Follow the [dataset guides](docs/datasets/README.md) to extract the data under `raw/<dataset>/`,
then run the converter with the matching YAML file.
For example, this command prepares **BraTS-2025-GLI** in `prepared/BraTS-2025-GLI/`.

```bash
python scripts/data_process/process_brats2025_gli.py --config configs/preprocessing/brats2025_gli.yaml
```

## Pipeline

Pass `--model` and `--dataset` to `scripts/pipeline.sh` to run pretraining, fine-tuning and testing.
For example, this command runs all three stages for **UniMEV2Base** on **BraTS-2025-GLI**.

```bash
bash scripts/pipeline.sh --dataset BraTS-2025-GLI --model UniMEV2Base
```

## Evaluation

Use `evaluate.py` to test a checkpoint from your run’s `finetune/weights/` directory.
For example, to evaluate **UniMEV2Base** on **BraTS-2025-GLI**, replace `path/to/model.pth` with your checkpoint.

```bash
python evaluate.py --model UniMEV2Base --dataset BraTS-2025-GLI \
  --data-root prepared/BraTS-2025-GLI --checkpoint path/to/model.pth \
  --window-batch-size 8 --output-dir runs/evaluation
```

## Acknowledgements

We thank the BraTS and UCSF-PDGM organizers and the contributors to the following projects.

- [mmFormer](https://github.com/YaoZhang93/mmFormer)
- [mHC-lite](https://github.com/FFTYYY/mhc-lite)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet/blob/v2.8.1/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
- [batchgeneratorsv2](https://github.com/MIC-DKFZ/batchgeneratorsv2/tree/b1ca02af445956c3f9c35c30d817f5dff2ae01d1/batchgeneratorsv2/transforms)
- [nnunet-gpu-aug](https://github.com/Xiangyu-Research/nnunet-gpu-aug/blob/e2b5dc21fe5f118be263492bd59869c0fffc007b/nnunet_gpu_aug/augment.py)
- [SageAttention](https://github.com/thu-ml/SageAttention)
- [Triton](https://github.com/triton-lang/triton)

## License

UniME-V2 is licensed under the [Apache License 2.0](LICENSE).
Third-party components retain their original licenses and copyright notices.
