"""Container for the output of tokenization."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Encoding:
    """Token IDs produced from one input string."""

    input_ids: list[int]
