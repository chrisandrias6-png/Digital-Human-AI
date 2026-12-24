"""Learned positional embeddings for short sequences."""

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Add learned position vectors to token representations."""

    def __init__(self, max_sequence_length: int, embedding_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_sequence_length, embedding_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Add positions to a tensor shaped ``(batch, sequence, embedding)``."""
        sequence_length = inputs.size(1)
        if sequence_length > self.embedding.num_embeddings:
            raise ValueError("sequence exceeds configured maximum length")
        positions = torch.arange(sequence_length, device=inputs.device)
        return inputs + self.embedding(positions).unsqueeze(0)
