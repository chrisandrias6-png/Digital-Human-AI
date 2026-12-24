"""A compact pre-normalized Transformer decoder block."""

import torch
from torch import nn

from brain.attention.self_attention import SelfAttention
from brain.transformer.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """Causal multi-head attention and feed-forward residual sublayers."""

    def __init__(
        self, embedding_dim: int, num_heads: int, feed_forward_dim: int, dropout: float
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.attention = SelfAttention(embedding_dim, num_heads)
        self.feed_forward = FeedForward(embedding_dim, feed_forward_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply causal self-attention and a position-wise MLP."""
        sequence_length = inputs.size(1)
        causal_mask = torch.ones(
            sequence_length, sequence_length, dtype=torch.bool, device=inputs.device
        ).tril()
        attended = self.attention(self.norm1(inputs), causal_mask)
        inputs = inputs + self.dropout(attended)
        return inputs + self.dropout(self.feed_forward(self.norm2(inputs)))
