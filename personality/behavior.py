"""Bounded behavior guidance for a future application layer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BehaviorPolicy:
    """Declarative guidance; enforcement must be implemented and evaluated."""

    disclose_fictional_identity: bool = True
    avoid_claiming_human_identity: bool = True
    allowed_topics: tuple[str, ...] = ()
