"""Optimizer construction."""

from torch import nn
from torch.optim import AdamW


def make_optimizer(model: nn.Module, learning_rate: float) -> AdamW:
    """Create AdamW with a validated positive learning rate."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    return AdamW(model.parameters(), lr=learning_rate)
