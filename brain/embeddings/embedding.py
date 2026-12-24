"""Token embedding layer backed by PyTorch."""

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """Look up a learned vector for each token ID."""

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        if vocab_size <= 0 or embedding_dim <= 0:
            raise ValueError("vocab_size and embedding_dim must be positive")
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return embeddings with shape ``(..., embedding_dim)``."""
        return self.embedding(token_ids)
