
import torch


def masked_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    body_type: torch.Tensor,
    fixed_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE on unconstrained plate degrees of freedom."""

    if body_type.ndim == 3:
        body_type = body_type.squeeze(0)
        fixed_mask = fixed_mask.squeeze(0)

    plate_mask = (body_type < 0.5).float()
    free_mask = 1.0 - fixed_mask

    mask = plate_mask * free_mask

    squared_error = (prediction - target) ** 2

    return (squared_error * mask).sum() / mask.sum().clamp_min(1.0)