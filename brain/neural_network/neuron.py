"""A tiny NumPy neuron for educational forward-pass experiments."""

import numpy as np


def linear_neuron(inputs: np.ndarray, weights: np.ndarray, bias: float) -> float:
    """Compute a scalar weighted sum plus bias."""
    if inputs.shape != weights.shape:
        raise ValueError("inputs and weights must have the same shape")
    return float(np.dot(inputs, weights) + bias)
