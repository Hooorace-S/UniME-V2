from __future__ import annotations

import contextlib
import functools
import importlib
import typing
from collections import abc

import torch
from torch import nn
from torch._inductor import config as inductor_config

import models

_PairedForward = abc.Callable[
    [torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
]


class InferenceRuntime:
    """
    Prepare an eval callable with explicit tensor masks and the selected AMP/compile policy.

    Args:
        model (nn.Module): Loaded native or optimized model; construction/loading precede this context.
        device (str | torch.device): Inference device.
        precision (str): fp16, bf16 or fp32; FP32 master parameters and public outputs are retained.
        compile_model (bool): Compile on CUDA; CPU diagnostics use the eager path.
        attention_backend (str): sdpa by default; explicit auto selects the reference SDPA/Sage policy.
        window_batch_size (int): Four selects the optimized tensor-mask entry point.
        cuda_graphs (bool): Allow CUDA Graphs for larger models; disable when parking a validation model between epochs.
        deterministic (bool): Use deterministic algorithms and disable TF32/cuDNN benchmarking during evaluation.

    Compilation never freezes weights, so a subsequent strict synchronization cannot retain stale parameter constants.
    Model training mode and CUDA math settings are restored when the context exits, including after an exception.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        device: str | torch.device,
        precision: str = "bf16",
        compile_model: bool = True,
        attention_backend: str = "sdpa",
        window_batch_size: int = 4,
        cuda_graphs: bool = True,
        deterministic: bool = False,
    ) -> None:
        self.model = model
        self.optimized = hasattr(model, "forward_tensor_mask")
        self.device = torch.device(device)
        self.precision = precision
        self.compile_model = compile_model and self.device.type == "cuda"
        self.attention_backend = attention_backend
        self.window_batch_size = window_batch_size
        self.cuda_graphs = cuda_graphs
        self.deterministic = deterministic
        self._stack = contextlib.ExitStack()
        self._paired: _PairedForward | None = None

    def __enter__(self) -> InferenceRuntime:
        if self.precision not in {"fp16", "bf16", "fp32"}:
            raise ValueError("Use fp16/bf16/fp32 inference precision")
        with self._stack as preparation:
            preparation.callback(self.model.train, self.model.training)
            if self.deterministic:
                preparation.callback(
                    torch.use_deterministic_algorithms,
                    torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                )
                torch.use_deterministic_algorithms(True)
            self.model.to(self.device).eval()
            if self.device.type == "cuda":
                self._configure_cuda()
            module = self.model.__class__.__module__
            family = module.partition(".")[2].partition(".")[0]
            setter = getattr(self.model, "set_attention_backend", None)
            self.effective_backend = "sdpa"
            if setter is not None:
                backend = self.attention_backend
                if backend == "auto":
                    use_sage = (
                        self.device.type == "cuda"
                        and self.precision == "bf16"
                        and family != "UniMEV2Small"
                        and not self.deterministic
                    )
                    backend = "sage_attention" if use_sage else "sdpa"
                if self.deterministic and backend != "sdpa":
                    raise ValueError(
                        "Deterministic inference requires the sdpa attention backend"
                    )
                if backend == "sage_attention":
                    attention = importlib.import_module(
                        module.rsplit(".", 1)[0] + ".attention"
                    )
                    attention.preflight_backend(backend, self.device)
                setter(backend)
                self.effective_backend = backend
            fast_forward = None
            if self.optimized:
                optimized_model = typing.cast("models.OptimizedModel", self.model)
                if (
                    self.device.type == "cuda"
                    and not optimized_model.input_channels_last_3d
                ):
                    torch.nn.utils.convert_conv3d_weight_memory_format(
                        self.model, torch.channels_last_3d
                    )
                    optimized_model.input_channels_last_3d = True
                optimized_model.prepare_fast_eval()
                if self.window_batch_size == 4:
                    fast_forward = optimized_model.forward_tensor_mask
            elif self.compile_model and self.model._compiled_call_impl is None:
                preparation.callback(setattr, self.model, "_compiled_call_impl", None)
                self.model.compile(mode="default")
            self._compiled_fast_path = fast_forward is not None and self.compile_model
            paired: _PairedForward
            if fast_forward is None:
                paired = functools.partial(self.model, return_cls_outputs=True)
            elif self.compile_model:
                preparation.enter_context(
                    inductor_config.patch(
                        freezing=False, freezing_discard_parameters=False
                    )
                )
                mode = (
                    "max-autotune"
                    if self.cuda_graphs and family != "UniMEV2Small"
                    else "max-autotune-no-cudagraphs"
                )
                paired = torch.compile(
                    fast_forward, mode=mode, dynamic=False, fullgraph=True
                )
            else:
                paired = fast_forward
            self._paired = paired
            self.compiled = self._compiled_fast_path or (
                fast_forward is None and self.model._compiled_call_impl is not None
            )
            # A failed setup unwinds here. A successful setup retains the callbacks until __exit__.
            self._stack = preparation.pop_all()
        return self

    def _configure_cuda(self) -> None:
        """Apply the reference math policy only for the duration of this evaluation."""
        cudnn = torch.backends.cudnn
        matmul = torch.backends.cuda.matmul
        # ExitStack restores matmul precision first, then the explicit TF32 flags.
        self._stack.callback(setattr, matmul, "allow_tf32", matmul.allow_tf32)
        self._stack.callback(setattr, cudnn, "allow_tf32", cudnn.allow_tf32)
        self._stack.callback(setattr, cudnn, "deterministic", cudnn.deterministic)
        self._stack.callback(setattr, cudnn, "benchmark", cudnn.benchmark)
        self._stack.callback(
            torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
        )
        torch.set_float32_matmul_precision("highest" if self.deterministic else "high")
        cudnn.benchmark = not self.deterministic
        cudnn.deterministic = self.deterministic
        cudnn.allow_tf32 = not self.deterministic
        matmul.allow_tf32 = not self.deterministic

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 logits/presence, consuming graph-backed results before the next call is the caller's responsibility."""
        if self._compiled_fast_path:
            torch.compiler.cudagraph_mark_step_begin()
        with (
            torch.inference_mode(),
            torch.autocast(
                self.device.type,
                dtype=torch.float16 if self.precision == "fp16" else torch.bfloat16,
                enabled=self.precision != "fp32",
            ),
        ):
            logits, presence = typing.cast(_PairedForward, self._paired)(images, masks)
        return logits.float(), presence.float()

    def __exit__(self, exc_type, exc_value, traceback):
        self._paired = None
        self._stack.close()
