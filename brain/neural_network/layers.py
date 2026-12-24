"""Basic PyTorch layers used by model components."""

from torch import nn


class FeedForwardLayer(nn.Module):
    """Two linear transformations with a ReLU nonlinearity."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs):
        """Transform the final dimension of the input tensor."""
        return self.layers(inputs)
