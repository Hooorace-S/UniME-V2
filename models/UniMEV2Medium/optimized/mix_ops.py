import torch


def mix_four_streams_bf16(
    x: torch.Tensor, pre: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Contract four sources without a padded BMM, retaining BF16 operands and the BF16 result boundary.

    Args:
        x (torch.Tensor): finite FP32/BF16 streams shaped (..., 4, dim), with arbitrary supported strides
        pre (torch.Tensor): original routing read coefficients shaped (..., 4)
        residual (torch.Tensor): original source-to-target permutation mixture shaped (..., 4, 4)

    Returns:
        tuple[torch.Tensor, torch.Tensor]: BF16 branch (..., dim) and residual (..., 4, dim), views of one (..., 5, dim) result;
            no input mutation or retained image state

    Native autocast einsum rounds both operands to BF16 before accumulating. FP32 products avoid an extra BF16 rounding after
    each source product. The explicit four-term sum can differ from a vendor GEMM's accumulation order; CUDA equivalence must be
    measured rather than inferred from this real-arithmetic identity.
    """
    coefficients = torch.cat((pre.unsqueeze(-1), residual), dim=-1).to(torch.bfloat16)
    sources = x.to(torch.bfloat16)
    weights = coefficients.unbind(dim=-2)
    values = sources.unbind(dim=-2)
    mixed = weights[0].float().unsqueeze(-1) * values[0].float().unsqueeze(-2)
    mixed = mixed + weights[1].float().unsqueeze(-1) * values[1].float().unsqueeze(-2)
    mixed = mixed + weights[2].float().unsqueeze(-1) * values[2].float().unsqueeze(-2)
    mixed = mixed + weights[3].float().unsqueeze(-1) * values[3].float().unsqueeze(-2)
    mixed = mixed.to(torch.bfloat16)
    return mixed[..., 0, :], mixed[..., 1:, :]
