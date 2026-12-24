"""Stable fictional identity configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Identity:
    """Describe a fictional character; never represents a real person."""

    name: str
    description: str
    fictional: bool = True
