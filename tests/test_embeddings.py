"""Tests for the token embedding component."""

import torch

from brain.embeddings.embedding import TokenEmbedding


def test_embedding_preserves_batch_and_sequence_dimensions() -> None:
    layer = TokenEmbedding(vocab_size=12, embedding_dim=8)

    output = layer(torch.tensor([[1, 2, 3], [4, 5, 6]]))

    assert output.shape == (2, 3, 8)
