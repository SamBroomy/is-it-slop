"""Internal interface for the `is_it_slop` package.

Thin Python wrappers around the Rust bindings, so IDEs get real type hints and
documentation. All inference runs in Rust (a Burn model embedded in the extension
module, no runtime dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final

from ._is_it_slop_rust_bindings import DOC_AI_THRESHOLD as _DOC_AI_THRESHOLD
from ._is_it_slop_rust_bindings import DOC_HUMAN_THRESHOLD as _DOC_HUMAN_THRESHOLD
from ._is_it_slop_rust_bindings import MODEL_VERSION as _MODEL_VERSION
from ._is_it_slop_rust_bindings import Chunk as _Chunk
from ._is_it_slop_rust_bindings import Hotspot as _Hotspot
from ._is_it_slop_rust_bindings import PredictionResult as _PredictionResult
from ._is_it_slop_rust_bindings import __version__
from ._is_it_slop_rust_bindings import is_this_slop as _is_this_slop
from ._is_it_slop_rust_bindings import is_this_slop_batch as _is_this_slop_batch
from ._is_it_slop_rust_bindings import is_this_slop_each as _is_this_slop_each

if TYPE_CHECKING:
    from collections.abc import Iterable

DOC_AI_THRESHOLD: Final[float] = _DOC_AI_THRESHOLD
"""Calibrated probability at or above which a document reads as AI (fitted at 1% validation FPR)."""

DOC_HUMAN_THRESHOLD: Final[float] = _DOC_HUMAN_THRESHOLD
"""Calibrated probability at or below which a document reads as Human (fitted at 2% validation FNR)."""

MODEL_VERSION: Final[str] = _MODEL_VERSION
"""Version of the underlying ML model used for predictions."""

__all__ = [
    "DOC_AI_THRESHOLD",
    "DOC_HUMAN_THRESHOLD",
    "MODEL_VERSION",
    "Basis",
    "Chunk",
    "Classification",
    "Hotspot",
    "Prediction",
    "Strength",
    "Verdict",
    "__version__",
    "is_this_slop",
    "is_this_slop_batch",
    "is_this_slop_each",
]


class Classification(StrEnum):
    """Four-way authorship verdict for a text.

    A `str` enum: members compare equal to their labels, so
    `result.classification == "AI"` and `== Classification.AI` both work.
    """

    HUMAN = "Human"
    AI = "AI"
    MIXED = "Mixed"
    UNCERTAIN = "Uncertain"

    def __str__(self) -> str:
        """Return the label.

        Returns:
            str: "Human", "AI", "Mixed" or "Uncertain".

        """
        return self.value


class Basis(StrEnum):
    """The rule that produced a `Classification`."""

    SCORE = "score"
    """The calibrated document score against the Human and AI bands: Human, AI or Uncertain."""
    SPANS = "spans"
    """The sentence-level shares: substantial human and AI writing, or substantial AI-assisted
    rewriting. Always Mixed, whatever the document score."""
    CONTRADICTION = "contradiction"
    """The score reached the AI band but the sentences read strongly human. Always Uncertain."""
    THRESHOLD = "threshold"
    """A custom binary threshold. Always Human or AI."""

    def __str__(self) -> str:
        """Return the label.

        Returns:
            str: "score", "spans", "contradiction" or "threshold".

        """
        return self.value


class Strength(StrEnum):
    """How firmly the evidence supports a `Classification`."""

    CLEAR = "clear"
    """Well past the line that decided it, with the structure and word-choice signals agreeing
    and enough text to score reliably."""
    CLOSE = "close"
    """Near the line that decided it, the two signals disagree, or the text is short.
    Uncertain is always close."""

    def __str__(self) -> str:
        """Return the label.

        Returns:
            str: "clear" or "close".

        """
        return self.value


@dataclass(frozen=True, slots=True)
class Chunk:
    """One 256-token chunk the model scored.

    Attributes:
        start: Start of the chunk, as a character offset into the text.
        end: End of the chunk (exclusive), as a character offset, so `text[start:end]` is the chunk.
        ai_probability: Calibrated AI probability for this chunk.

    """

    start: int
    end: int
    ai_probability: float


class Verdict(StrEnum):
    """Three-class token/span provenance verdict from the 3-state CRF decoder."""

    HUMAN = "Human"
    AI_ASSISTED = "AI-assisted"
    AI = "AI"

    def __str__(self) -> str:
        """Return the label.

        Returns:
            str: "Human", "AI-assisted", or "AI".

        """
        return self.value


@dataclass(frozen=True, slots=True)
class Hotspot:
    """A sentence-aligned stretch of the text with a single provenance verdict.

    Attributes:
        start: Start of the stretch, as a character offset into the text.
        end: End of the stretch (exclusive), as a character offset, so `text[start:end]` is the stretch.
        verdict: Whether the stretch reads as AI, AI-assisted, or Human.
        tokens: Number of tokens in the stretch.
        ai_probability: Mean marginal AI probability over the stretch.

    """

    start: int
    end: int
    verdict: Verdict
    tokens: int
    ai_probability: float


@dataclass(frozen=True, slots=True)
class Prediction:
    """Immutable result of a prediction.

    Attributes:
        human_probability: Probability that the text is human-written (0.0 to 1.0).
        ai_probability: Probability that the text is AI-generated (0.0 to 1.0).
        classification: Human, AI, Mixed or Uncertain from the calibrated bands, or Human or AI
            from `ai_probability >= threshold` when a threshold is given.
        basis: The rule that produced `classification`.
        strength: How firmly the evidence supports `classification`.
        num_chunks: Number of 256-token chunks the document produced (1 for short texts).
        chunk_dispersion: Standard deviation of per-chunk AI probabilities. High values
            mean chunks disagree, a possible sign of mixed human/AI content. None for
            single-chunk texts.
        token_count: Number of tokens the model read.
        is_short_text: The text is short enough that `ai_probability` is less reliable.
        is_mixed_content: The chunks or the token shares suggest a mix of human and AI writing.
        is_truncated: The text was longer than the model reads; the result covers its first part.
        ai_share: Fraction of tokens decoded as AI-generated.
        ai_assisted_share: Fraction of tokens decoded as AI-assisted.
        human_share: Fraction of tokens decoded as human-written. The three shares add up to 1.0.
        syntactic_ai_probability: Calibrated AI probability from the syntactic/structural branch.
        lexical_ai_probability: Calibrated AI probability from the lexical/word-choice branch.
        raw_token_ai_mean: Mean pre-CRF per-token AI probability across all tokens.
        hotspots: The stretches of the text that read as AI, AI-assisted, or human, in order. None
            unless requested with `spans=True`.

    Examples:
        >>> result = is_this_slop("Some text")
        >>> result.classification
        <Classification.HUMAN: 'Human'>
        >>> if result.classification is Classification.AI:
        ...     print(f"Detected slop with {result.ai_probability:.1%} probability")

    """

    human_probability: float
    ai_probability: float
    classification: Classification
    basis: Basis
    strength: Strength
    num_chunks: int
    chunk_dispersion: float | None
    token_count: int
    is_short_text: bool
    is_mixed_content: bool
    is_truncated: bool
    ai_share: float
    ai_assisted_share: float
    human_share: float
    syntactic_ai_probability: float = 0.5
    lexical_ai_probability: float = 0.5
    raw_token_ai_mean: float = 0.5
    chunks: tuple[Chunk, ...] = ()
    hotspots: tuple[Hotspot, ...] | None = None

    def __str__(self) -> str:
        """Return a short summary.

        Returns:
            str: For example `AI (AI: 91.3%)`.

        """
        return f"{self.classification} (AI: {self.ai_probability * 100:.1f}%)"


def _to_chunk(inner: _Chunk) -> Chunk:
    return Chunk(start=inner.start, end=inner.end, ai_probability=inner.ai_probability)


def _to_hotspot(inner: _Hotspot) -> Hotspot:
    return Hotspot(
        start=inner.start,
        end=inner.end,
        verdict=Verdict(inner.verdict),
        tokens=inner.tokens,
        ai_probability=inner.ai_probability,
    )


def _to_prediction(inner: _PredictionResult) -> Prediction:
    return Prediction(
        human_probability=inner.human_probability,
        ai_probability=inner.ai_probability,
        classification=Classification(inner.classification),
        basis=Basis(inner.basis),
        strength=Strength(inner.strength),
        num_chunks=inner.num_chunks,
        chunk_dispersion=inner.chunk_dispersion,
        token_count=inner.token_count,
        is_short_text=inner.is_short_text,
        is_mixed_content=inner.is_mixed_content,
        is_truncated=inner.is_truncated,
        ai_share=inner.ai_share,
        ai_assisted_share=inner.ai_assisted_share,
        human_share=inner.human_share,
        syntactic_ai_probability=inner.syntactic_ai_probability,
        lexical_ai_probability=inner.lexical_ai_probability,
        raw_token_ai_mean=inner.raw_token_ai_mean,
        chunks=tuple(_to_chunk(c) for c in inner.chunks),
        hotspots=None if inner.hotspots is None else tuple(_to_hotspot(h) for h in inner.hotspots),
    )


def is_this_slop(text: str, *, threshold: float | None = None, spans: bool = False) -> Prediction:
    """Predict whether text is AI-generated (slop) or human-written.

    Args:
        text: Input text to classify. Must be non-empty.
        threshold: Optional binary override threshold in [0.0, 1.0]. When omitted, returns a
            calibrated four-way verdict (`Human`, `AI`, `Mixed`, or `Uncertain`) using
            `DOC_HUMAN_THRESHOLD` and `DOC_AI_THRESHOLD`. When set, collapses the verdict to
            binary `AI` (if P(AI) >= threshold) or `Human`.
        spans: Also locate the stretches of the text that read as AI or human, in
            `Prediction.hotspots`.

    Returns:
        Prediction: Probabilities, classification, strength and token shares.

    Raises:
        ValueError: If text is empty or whitespace-only, or threshold is not in [0, 1].

    Examples:
        >>> result = is_this_slop("This is some text")
        >>> print(f"{result.classification}: {result.ai_probability:.2%}")
        Human: 15.23%
        >>> is_this_slop("Generated content", threshold=0.7).classification
        <Classification.HUMAN: 'Human'>

    """
    if not text or not text.strip():
        msg = "Input text must be non-empty"
        raise ValueError(msg)
    return _to_prediction(_is_this_slop(text, threshold=threshold, spans=spans))


def is_this_slop_batch(
    texts: Iterable[str], *, threshold: float | None = None, spans: bool = False
) -> list[Prediction]:
    """Predict many texts at once; all or nothing.

    Faster than calling `is_this_slop` in a loop. If any text is blank the whole
    call raises; use `is_this_slop_each` to get a result per text instead.

    Args:
        texts: Input texts to classify. Must contain at least one text.
        threshold: Classification threshold in [0.0, 1.0], applied to every text.
        spans: Also locate the stretches of each text that read as AI or human.

    Returns:
        list[Prediction]: One prediction per input text, in input order.

    Raises:
        ValueError: If texts is empty, any text is blank, or threshold is not in [0, 1].

    Examples:
        >>> texts = ["First text", "Second text"]
        >>> for text, result in zip(texts, is_this_slop_batch(texts)):
        ...     print(f"{text}: {result.classification}")

    """  # ruff: ignore[docstring-extraneous-exception]
    return [_to_prediction(r) for r in _is_this_slop_batch(texts, threshold=threshold, spans=spans)]


def is_this_slop_each(
    texts: Iterable[str], *, threshold: float | None = None, spans: bool = False
) -> list[Prediction | None]:
    """Predict many texts at once, with a result per text.

    Like `is_this_slop_batch`, but a blank text yields `None` at its position
    instead of raising for the whole batch. An out-of-range threshold still raises ValueError.

    Args:
        texts: Input texts to classify (may be empty, giving an empty list).
        threshold: Classification threshold in [0.0, 1.0], applied to every text.
        spans: Also locate the stretches of each text that read as AI or human.

    Returns:
        list[Prediction | None]: One entry per input text, in input order.

    Examples:
        >>> results = is_this_slop_each(["Some text", ""])
        >>> results[1] is None
        True

    """
    return [
        None if r is None else _to_prediction(r) for r in _is_this_slop_each(texts, threshold=threshold, spans=spans)
    ]
