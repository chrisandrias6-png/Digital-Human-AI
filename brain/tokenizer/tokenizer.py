"""A deliberately simple whitespace tokenizer for early exercises."""

from .encoding import Encoding
from .vocabulary import Vocabulary


class Tokenizer:
    """Split text on whitespace and encode/decode using a vocabulary."""

    def __init__(self, vocabulary: Vocabulary) -> None:
        self.vocabulary = vocabulary

    def encode(self, text: str) -> Encoding:
        """Convert whitespace-separated tokens to IDs."""
        return Encoding(
            [self.vocabulary.token_to_id(token) for token in text.split()]
        )

    def decode(self, encoding: Encoding) -> str:
        """Convert token IDs back to a space-separated string."""
        return " ".join(
            self.vocabulary.id_to_token(token_id)
            for token_id in encoding.input_ids
        )
