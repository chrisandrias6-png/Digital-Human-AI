"""Non-persistent long-term memory placeholder."""


class LongTermMemory:
    """A simple process-local list; not suitable for sensitive data."""

    def __init__(self) -> None:
        self._items: list[str] = []

    def add(self, item: str) -> None:
        """Add an item for the lifetime of this process."""
        self._items.append(item)

    def get_all(self) -> list[str]:
        """Return a copy of stored items."""
        return list(self._items)

    def clear(self) -> None:
        """Delete all in-process items."""
        self._items.clear()
