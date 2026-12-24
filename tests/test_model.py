"""Tests for the minimal Transformer model."""

import torch

from brain.language_model import LanguageModel


def test_model_returns_logits_for_each_input_token() -> None:
    model = LanguageModel(
        vocab_size=20,
        embedding_dim=16,
        num_heads=4,
        num_layers=1,
        feed_forward_dim=32,
        max_sequence_length=10,
        dropout=0.0,
    )

    logits = model(torch.tensor([[1, 2, 3]]))

    assert logits.shape == (1, 3, 20)
