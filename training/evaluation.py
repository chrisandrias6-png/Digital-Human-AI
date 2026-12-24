"""Small evaluation helpers."""

import torch
from torch import nn

from training.loss import next_token_loss


@torch.no_grad()
def evaluate_loss(
    model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor
) -> float:
    """Return one batch's cross-entropy in evaluation mode, restoring mode after."""
    was_training = model.training
    model.eval()
    try:
        return float(next_token_loss(model(inputs), targets).item())
    finally:
        model.train(was_training)
