"""Bounded in-process conversational context example."""

from collections import deque


class ShortTermMemory:
    """Keep the most recent text items in a bounded queue."""

    def __init__(self, capacity: int = 10) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._items: deque[str] = deque(maxlen=capacity)

    def add(self, item: str) -> None:
        """Append one item, evicting the oldest item when full."""
        self._items.append(item)

    def get_recent(self) -> list[str]:
        """Return recent items from oldest to newest."""
        return list(self._items)

    def clear(self) -> None:
        """Remove all items."""
        self._items.clear()
