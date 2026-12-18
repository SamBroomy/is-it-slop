"""Internal interface for the `is_it_slop_preprocessing` package.

Thin Python wrappers around the Rust bindings, so IDEs get real type hints and documentation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from is_it_slop_preprocessing._is_it_slop_preprocessing_rust_bindings import __version__
from is_it_slop_preprocessing._is_it_slop_preprocessing_rust_bindings import clean_for_inference as _clean_for_inference
from is_it_slop_preprocessing._is_it_slop_preprocessing_rust_bindings import clean_for_training as _clean_for_training
from is_it_slop_preprocessing._is_it_slop_preprocessing_rust_bindings import count_tokens as _count_tokens
from is_it_slop_preprocessing._is_it_slop_preprocessing_rust_bindings import tokenize as _tokenize
from is_it_slop_preprocessing._is_it_slop_preprocessing_rust_bindings import trim_edges as _trim_edges

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["__version__", "clean_for_inference", "clean_for_training", "count_tokens", "tokenize", "trim_edges"]


def clean_for_inference(texts: Iterable[str]) -> list[str]:
    """Clean `texts` with the inference-time universal cleaner, in parallel.

    Args:
        texts: Raw texts (any iterable of strings, e.g. a list or a polars Series).

    Returns:
        list[str]: One cleaned text per input, in order. A text that cleans to nothing is "".

    """
    return _clean_for_inference(texts)


def clean_for_training(texts: Iterable[str], *, strip_markdown: bool = True) -> list[str]:
    """Clean `texts` with the training-time cleaner, in parallel.

    Args:
        texts: Raw texts (any iterable of strings, e.g. a list or a polars Series).
        strip_markdown: Remove markdown markers (the words stay), as the shipped cleaner does.
            False exists only for comparison experiments.

    Returns:
        list[str]: One cleaned text per input, in order. A text that cleans to nothing is "".

    """
    return _clean_for_training(texts, strip_markdown=strip_markdown)


def count_tokens(texts: Iterable[str]) -> list[int]:
    """Count `joint-32k` tokens in each text, in parallel.

    Args:
        texts: Texts to count (any iterable of strings).

    Returns:
        list[int]: Token count per input, in order.

    """
    return _count_tokens(texts)


def tokenize(texts: Iterable[str]) -> list[list[int]]:
    """Tokenize `texts` with the `joint-32k` BPE, in parallel.

    Args:
        texts: Texts to tokenize (any iterable of strings).

    Returns:
        list[list[int]]: The token ids of each input, in order: the embedding rows the model reads.

    """
    return _tokenize(texts)


def trim_edges(texts: Iterable[str]) -> list[str]:
    """Strip whitespace and straight quotes from both ends of each text, the last step of every cleaner.

    Curation calls it after editing cleaned text, so training texts end the way inference input does.

    Args:
        texts: Texts to trim (any iterable of strings).

    Returns:
        list[str]: One trimmed text per input, in order.

    """
    return _trim_edges(texts)
