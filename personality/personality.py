"""High-level fictional personality traits."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Personality:
    """A concise set of descriptive traits, not a behavioral guarantee."""

    traits: tuple[str, ...] = ("curious", "thoughtful")
    style_guidance: str = "Be clear, warm, and honest about limitations."
