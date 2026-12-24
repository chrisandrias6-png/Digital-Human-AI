"""Dataset wrapper for tokenized examples."""

import torch
from torch.utils.data import Dataset


class TokenDataset(Dataset):
    """Store fixed-length token-ID sequences as a PyTorch dataset."""

    def __init__(self, sequences: list[list[int]]) -> None:
        self.sequences = [torch.tensor(item, dtype=torch.long) for item in sequences]
        if self.sequences and len({item.numel() for item in self.sequences}) != 1:
            raise ValueError("all sequences must have the same length")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.sequences[index]
