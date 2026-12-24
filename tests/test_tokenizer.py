"""Tests for the initial whitespace tokenizer."""

from brain.tokenizer import Tokenizer, Vocabulary


def test_encode_decode_known_tokens() -> None:
    vocab = Vocabulary.from_texts(["hello world", "hello there"])
    tokenizer = Tokenizer(vocab)

    encoded = tokenizer.encode("hello world")

    assert encoded.input_ids == [vocab.token_to_id("hello"), vocab.token_to_id("world")]
    assert tokenizer.decode(encoded) == "hello world"


def test_unknown_token_maps_to_unknown_and_round_trips_as_unknown() -> None:
    tokenizer = Tokenizer(Vocabulary.from_texts(["known"]))

    encoded = tokenizer.encode("unseen")

    assert encoded.input_ids == [0]
    assert tokenizer.decode(encoded) == "<unk>"


def test_empty_input_encodes_to_empty_list() -> None:
    assert Tokenizer(Vocabulary()).encode("").input_ids == []
