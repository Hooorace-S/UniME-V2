# UniMEV2Medium optimized inference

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

The optional local SageAttention path preserves INT8 queries/keys, FP8 probability/value arithmetic, buffered FP32+FP16
accumulation, and PyTorch's current CUDA stream. Its build targets SM120a. Install CUDA-enabled PyTorch, a matching CUDA
toolkit with `nvcc` supporting `compute_120a`/`sm_120a` (CUDA 12.8 or newer), a C++ compiler, `setuptools`, and `ninja`,
then build from the repository root:

```bash
python -m models.UniMEV2Medium.optimized.vendor.build_sage
```

The build compiles the included source against the active Python and PyTorch ABI and writes extensions into this
package. It also runs directly as `python models/UniMEV2Medium/optimized/vendor/build_sage.py`. Each model's source and
build are independent. No prebuilt extension binaries are included.

The builder uses PyTorch's required C++ standard and adds any existing `cccl` directories beneath its CUDA include
paths. This supports CUDA 13's nested Thrust, CUB, and libcu++ headers, including Conda toolkit layouts and
`CUDA_INC_PATH` overrides. Set `CUDA_HOME` to the toolkit root containing `bin/nvcc` and `include/cuda_runtime.h`.

Set `model.set_attention_backend("sage_attention")` to use the local kernels on SM120. A missing or incompatible build
raises a dependency error; choosing `"sdpa"` explicitly selects native attention. SageAttention uses the included
[Apache-2.0 license](vendor/LICENSE) and [notices](vendor/NOTICE).
