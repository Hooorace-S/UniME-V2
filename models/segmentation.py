import torch
from torch import nn


def mask_modalities(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mask complete modality features and fold their channels into a single CNN input."""
    batch, modalities, channels, axis0, axis1, axis2 = x.shape
    masked = x * mask.reshape(batch, modalities, 1, 1, 1, 1)
    return masked.reshape(batch, modalities * channels, axis0, axis1, axis2)


def apply_classification_gate(
    logits: torch.Tensor, probabilities: torch.Tensor
) -> torch.Tensor:
    """
    Retain background and suppress absent foreground classes before categorical softmax.

    Args:
        logits (torch.Tensor): floating segmentation scores shaped (B, K, D, H, W)
        probabilities (torch.Tensor): sigmoid presence probabilities shaped (B, K)

    Returns:
        torch.Tensor: scores with foreground channels below 0.5 filled with the dtype's minimum finite value
    """
    gates = (probabilities >= 0.5).to(device=logits.device)
    gates = torch.cat((torch.ones_like(gates[:, :1]), gates[:, 1:]), dim=1)
    return logits.masked_fill(
        ~gates[:, :, None, None, None], torch.finfo(logits.dtype).min
    )


def init_unime_conv_module(module: nn.Module) -> None:
    """Initialize 3D convolution weights and the affine parameters of CNN normalization layers."""
    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(
        module, (nn.InstanceNorm3d, nn.BatchNorm3d, nn.GroupNorm, nn.LayerNorm)
    ):
        if module.weight is not None:
            nn.init.ones_(module.weight)
    else:
        return
    if module.bias is not None:
        nn.init.zeros_(module.bias)
