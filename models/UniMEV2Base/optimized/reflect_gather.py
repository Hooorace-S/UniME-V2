import torch
from torch import nn

from models.optimized import convolution
from . import execution_contract


def gather_fallback_reason(
    x: torch.Tensor, block: nn.Module, *, fp32: bool = False
) -> str | None:
    """Check the calls omitted by the gather even when the model was prepared before hooks were added."""
    if block.training or torch.is_grad_enabled():
        return "training_or_grad"
    if type(block.block) is not nn.Sequential or len(block.block) != 3:
        return "block_structure"
    if not execution_contract.plain_calls(block, block.block, *block.block):
        return "custom_module_call"
    layers = convolution.convolution_layers(block.block)
    if layers is None:
        return "module_types"
    conv = layers[0]
    if not convolution.reflected_geometry(conv, 16, 16):
        return "convolution_contract"
    if x.device.type not in ("cpu", "cuda") or x.ndim != 5 or min(x.shape[2:]) <= 1:
        return "input_geometry_or_device"
    if conv.weight.dtype != torch.float32 or conv.weight.device != x.device:
        return "master_parameters"
    if fp32:
        if x.dtype != torch.float32 or torch.is_autocast_enabled(x.device.type):
            return "fp32_head_policy"
    elif (
        not torch.is_autocast_enabled(x.device.type)
        or torch.get_autocast_dtype(x.device.type) != torch.bfloat16
    ):
        return "bf16_policy"
    return None
