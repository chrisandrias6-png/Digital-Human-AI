"""Helpers for creating batches from token sequences."""

from torch.utils.data import DataLoader

from training.dataset import TokenDataset


def make_dataloader(
    sequences: list[list[int]], batch_size: int, shuffle: bool = True
) -> DataLoader:
    """Create a DataLoader, rejecting invalid batch sizes explicitly."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return DataLoader(
        TokenDataset(sequences), batch_size=batch_size, shuffle=shuffle
    )
