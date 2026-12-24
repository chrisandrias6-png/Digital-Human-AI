"""Language-model loss helpers."""

import torch
from torch.nn import functional as F


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy for logits and target IDs with matching sequences."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError("logit batch/sequence dimensions must match targets")
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
