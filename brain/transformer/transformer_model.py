"""A minimal decoder-only Transformer for tensor-shape experiments."""

import torch
from torch import nn

from brain.embeddings.embedding import TokenEmbedding
from brain.transformer.positional_encoding import PositionalEncoding
from brain.transformer.transformer_block import TransformerBlock


class TransformerModel(nn.Module):
    """Map batches of token IDs to unnormalized vocabulary logits."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        feed_forward_dim: int = 128,
        max_sequence_length: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        self.token_embedding = TokenEmbedding(vocab_size, embedding_dim)
        self.position_embedding = PositionalEncoding(
            max_sequence_length, embedding_dim
        )
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim, num_heads, feed_forward_dim, dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.output = nn.Linear(embedding_dim, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return logits shaped ``(batch, sequence, vocab_size)``."""
        hidden = self.token_embedding(token_ids)
        hidden = self.position_embedding(hidden)
        hidden = self.blocks(hidden)
        return self.output(self.final_norm(hidden))
