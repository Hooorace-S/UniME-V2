# UniMEV2Small optimized inference

Each size owns its model, kernel registrations and CUDA implementations. Keep the shared Python modules in
[`models/optimized/`](../../optimized/) alongside the model. With the same configuration, training and inference
use identical parameter names and shapes. Load or synchronize weights with `strict=True` before calling
`prepare_fast_eval()`; repeated preparation keeps parameter storage intact.

`forward_tensor_mask(images, masks)` returns FP32 logits `(4, K, D, H, W)` and FP32 sigmoid class-presence probabilities
`(4, K)`. Images have shape `(4, 4, crop_size, crop_size, crop_size)` and masks are boolean `(4, 4)` tensors on the same
device. Validate nonempty modality masks before entering compiled inference. Every call runs all four modality CNNs.
Ordinary `forward(images, masks, return_cls_outputs=True)` also accepts other batch sizes.

The CUDA convolution kernels target batches of four 96³ crops with BF16 autocast, FP32 master weights and the original
module geometry and layout. They fall back to PyTorch for unsupported inputs. The fused resize with reflection padding
and its dependent classifier kernel require PyTorch 2.13.0's verified BF16 interpolation policy. The pinned PyTorch
2.15.0 environment uses native interpolation for BF16 features. Other kernels have independent eligibility checks.

The evaluation runtime compiles the optimized model only for CUDA window batches of four. The pipeline uses FP16
and a window batch of eight by default. A request to compile does not guarantee that a fused kernel will run.

With the fast path enabled, the classification head pools before applying its affine projection.
This changes FP32 rounding and can change a gate at the 0.5 threshold. Use the same model implementation and precision
for paired comparisons. For region-supervised weights, use the paired logits and probabilities with the region-aware
evaluation code. Ordinary gated `forward` retains channel zero as categorical background.

SDPA is the constructor default and works without optional attention extensions. Select the attention backend before
compilation. CPU inference uses SDPA; it does not import CUDA extensions.

The standard Small configuration uses SDPA for all eight transformer blocks. Its recommended compile mode is
`max-autotune-no-cudagraphs`; the other sizes use `max-autotune`.

Explicit `sage_attention` on Small requires a separately installed `sageattention` package with its SM89 extension
on SM89, SM120 or SM121. The automatic policy uses SDPA for Small.
