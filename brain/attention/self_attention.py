"""Scaled dot-product self-attention for educational use."""

import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention.

    The optional mask uses True for allowed query-key pairs and must be
    broadcastable to ``(batch, heads, sequence, sequence)``.
    """

    def __init__(self, embedding_dim: int, num_heads: int = 1) -> None:
        super().__init__()
        if num_heads <= 0 or embedding_dim % num_heads != 0:
            raise ValueError("num_heads must be positive and divide embedding_dim")
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.output = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self, inputs: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attend over sequence positions; ``mask`` uses True for allowed keys."""
        batch_size, sequence_length, embedding_dim = inputs.shape

        def split_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.view(
                batch_size, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        query = split_heads(self.query(inputs))
        key = split_heads(self.key(inputs))
        value = split_heads(self.value(inputs))
        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        attended = weights @ value
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, embedding_dim
        )
        return self.output(attended)
