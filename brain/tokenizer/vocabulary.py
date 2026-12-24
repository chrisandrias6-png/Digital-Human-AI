"""A small insertion-ordered vocabulary with explicit unknown-token handling."""

from collections.abc import Iterable


class Vocabulary:
    """Map tokens to stable integer IDs, reserving ID 0 for unknown tokens."""

    def __init__(self, tokens: Iterable[str] = ()) -> None:
        self._token_to_id: dict[str, int] = {"<unk>": 0}
        self._id_to_token: list[str] = ["<unk>"]
        for token in tokens:
            self.add(token)

    def add(self, token: str) -> int:
        """Add a token if new and return its ID."""
        if token not in self._token_to_id:
            self._token_to_id[token] = len(self._id_to_token)
            self._id_to_token.append(token)
        return self._token_to_id[token]

    def __len__(self) -> int:
        return len(self._id_to_token)

    def token_to_id(self, token: str) -> int:
        """Return the token ID, or the unknown-token ID for unseen tokens."""
        return self._token_to_id.get(token, 0)

    def id_to_token(self, token_id: int) -> str:
        """Return the token at an ID, raising IndexError for invalid IDs."""
        return self._id_to_token[token_id]

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "Vocabulary":
        """Build a vocabulary from whitespace-separated text, preserving order."""
        vocab = cls()
        for text in texts:
            for token in text.split():
                vocab.add(token)
        return vocab
