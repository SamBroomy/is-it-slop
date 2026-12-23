"""Smoke tests for the bindings; the cleaner and tokenizer themselves are tested in Rust."""

from __future__ import annotations

import doctest
from typing import TYPE_CHECKING

import is_it_slop_preprocessing
import pytest
from is_it_slop_preprocessing import (
    __version__,
    clean_for_inference,
    clean_for_training,
    count_tokens,
    tokenize,
    trim_edges,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def test_module_docstring_examples() -> None:
    assert doctest.testmod(is_it_slop_preprocessing).failed == 0


def test_tokenize_matches_count_tokens() -> None:
    texts = ["The quick brown fox", ""]
    ids = tokenize(texts)
    assert [len(row) for row in ids] == count_tokens(texts)
    assert all(isinstance(i, int) for i in ids[0])


def test_clean_keeps_order_and_length() -> None:
    texts = ["  Hello   world  ", "", "Second text."]
    cleaned = clean_for_training(texts)
    assert len(cleaned) == len(texts)
    assert not cleaned[1]
    assert "Hello" in cleaned[0]


def test_clean_accepts_any_iterable() -> None:
    assert clean_for_training(iter(["a b c"])) == clean_for_training(["a b c"])


def test_count_tokens_is_positive_for_text_and_zero_for_empty() -> None:
    assert count_tokens(["The quick brown fox", ""]) == [4, 0]


def test_clean_for_inference_normalizes_quotes_and_newlines() -> None:
    cleaned = clean_for_inference(["He said “Hello”\n\n\nworld\u2011test"])
    assert cleaned == ['He said "Hello"\nworld-test']


def test_trimming_quoted_padding() -> None:
    assert clean_for_training(["'\"  hello  \"'"]) == ["hello"]
    assert clean_for_inference(["'\"  hello  \"'"]) == ["hello"]
    assert trim_edges(["'\"  hello  \"'", " it's "]) == ["hello", "it's"]


def test_training_matches_inference_and_handles_markdown_and_hex_entities() -> None:
    sample = "Intro\n**1. Item**\n*Note:* see [Docs](https://example.com)\tnow\n---\nCOVID-19 (USA)&#x200B;&amp;#x200B;"
    expected = "Intro\nItem\nNote: see Docs now\nCOVID-19 (USA)"
    assert clean_for_inference([sample]) == [expected]
    assert clean_for_training([sample]) == [expected]


def test_version_is_exposed() -> None:
    assert __version__


@pytest.mark.parametrize("function", [clean_for_inference, clean_for_training, count_tokens, tokenize, trim_edges])
def test_a_single_str_is_not_a_batch(function: Callable[..., object]) -> None:
    with pytest.raises(TypeError, match="iterable of str"):
        function("some text")
    with pytest.raises(TypeError, match="iterable of str"):
        function(b"some text")
