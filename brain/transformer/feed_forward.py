"""Position-wise feed-forward sublayer."""

from torch import nn


class FeedForward(nn.Module):
    """Expand, apply GELU, and project each position independently."""

    def __init__(self, embedding_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, inputs):
        """Apply the feed-forward transformation."""
        return self.network(inputs)
