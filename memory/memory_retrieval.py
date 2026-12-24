"""Simple exact substring retrieval for memory interface experiments."""


def retrieve_matching(items: list[str], query: str) -> list[str]:
    """Return items containing every non-empty query term, case-insensitively."""
    terms = query.casefold().split()
    if not terms:
        return []
    return [
        item for item in items
        if all(term in item.casefold() for term in terms)
    ]
