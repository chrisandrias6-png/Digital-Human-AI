"""Convenience wrapper for the initial Transformer language model."""

from brain.transformer.transformer_model import TransformerModel


class LanguageModel(TransformerModel):
    """A randomly initialized model that produces logits, not trained text."""
