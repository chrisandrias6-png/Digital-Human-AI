"""Common activation functions for manual learning exercises."""

import numpy as np


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Compute a numerically stable elementwise sigmoid."""
    clipped = np.clip(values, -500, 500)
    return 1.0 / (1.0 + np.exp(-clipped))


def relu(values: np.ndarray) -> np.ndarray:
    """Apply the elementwise rectified linear unit."""
    return np.maximum(values, 0)
