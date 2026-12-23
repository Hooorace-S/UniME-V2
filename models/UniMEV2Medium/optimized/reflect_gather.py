import torch
from torch import nn

from models.optimized import convolution
from . import execution_contract


def gather_fallback_reason(
    x: torch.Tensor, block: nn.Module, *, fp32: bool = False
) -> str | None:
    """Retain the complete original block when any replaced module call has custom behavior."""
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
    if not convolution.reflected_geometry(conv, 24, 24):
        return "convolution_contract"
    if x.device.type not in ("cpu", "cuda") or tuple(x.shape) != (4, 24, 96, 96, 96):
        return "input_geometry_or_device"
    if conv.weight.dtype != torch.float32 or conv.weight.device != x.device:
        return "master_parameters"
    if not conv.weight.is_contiguous(memory_format=torch.channels_last_3d):
        return "weight_layout"
    if fp32:
        if x.dtype != torch.float32 or torch.is_autocast_enabled(x.device.type):
            return "fp32_head_policy"
    elif (
        x.dtype != torch.bfloat16
        or not torch.is_autocast_enabled(x.device.type)
        or torch.get_autocast_dtype(x.device.type) != torch.bfloat16
    ):
        return "bf16_policy"
    return None
