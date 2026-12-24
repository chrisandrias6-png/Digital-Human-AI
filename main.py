"""Run a tiny model shape check; this is not language generation or training."""

import torch

from brain.language_model import LanguageModel


def main() -> None:
    """Construct a random model and print its output tensor shape."""
    torch.manual_seed(42)
    model = LanguageModel(
        vocab_size=32,
        embedding_dim=16,
        num_heads=4,
        num_layers=1,
        feed_forward_dim=32,
        max_sequence_length=16,
    )
    sample_token_ids = torch.tensor([[1, 2, 3, 4]])
    logits = model(sample_token_ids)
    print(f"Randomly initialized model logits shape: {tuple(logits.shape)}")
    print("No training or text generation was performed.")


if __name__ == "__main__":
    main()
