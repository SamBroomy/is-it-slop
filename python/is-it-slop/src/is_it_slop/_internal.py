"""Internal interface for the `is_it_slop` package.

Thin Python wrappers around the Rust bindings, so IDEs get real type hints and
documentation. All inference runs in Rust (a Burn model embedded in the extension
module, no runtime dependencies).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Final

from ._is_it_slop_rust_bindings import BRANCH_SPLIT_GAP as _BRANCH_SPLIT_GAP
from ._is_it_slop_rust_bindings import DOC_AI_THRESHOLD as _DOC_AI_THRESHOLD
from ._is_it_slop_rust_bindings import DOC_HUMAN_THRESHOLD as _DOC_HUMAN_THRESHOLD
from ._is_it_slop_rust_bindings import MIXED_MIN_SHARE as _MIXED_MIN_SHARE
from ._is_it_slop_rust_bindings import MODEL_VERSION as _MODEL_VERSION
from ._is_it_slop_rust_bindings import SHORT_TEXT_WARNING_TOKENS as _SHORT_TEXT_WARNING_TOKENS
from ._is_it_slop_rust_bindings import AnalysisResult as _AnalysisResult
from ._is_it_slop_rust_bindings import Chunk as _Chunk
from ._is_it_slop_rust_bindings import Hotspot as _Hotspot
from ._is_it_slop_rust_bindings import SentenceScore as _SentenceScore
from ._is_it_slop_rust_bindings import __version__
from ._is_it_slop_rust_bindings import analyze as _analyze
from ._is_it_slop_rust_bindings import analyze_batch as _analyze_batch
from ._is_it_slop_rust_bindings import analyze_each as _analyze_each
from ._is_it_slop_rust_bindings import available_backends as _available_backends
from ._is_it_slop_rust_bindings import classify as _classify
from ._is_it_slop_rust_bindings import warm_up as _warm_up

if TYPE_CHECKING:
    from collections.abc import Iterable

DOC_AI_THRESHOLD: Final[float] = _DOC_AI_THRESHOLD
"""Calibrated probability at or above which a document reads as AI (fitted at 1% validation FPR)."""

DOC_HUMAN_THRESHOLD: Final[float] = _DOC_HUMAN_THRESHOLD
"""Calibrated probability at or below which a document reads as Human (fitted at 2% validation FNR)."""

MODEL_VERSION: Final[str] = _MODEL_VERSION
"""Version of the underlying ML model used for predictions."""

SHORT_TEXT_WARNING_TOKENS: Final[int] = _SHORT_TEXT_WARNING_TOKENS
"""Token count below which `is_short_text` is raised."""

MIXED_MIN_SHARE: Final[float] = _MIXED_MIN_SHARE
"""Minimum opposing token share required to classify a document as Mixed."""

BRANCH_SPLIT_GAP: Final[float] = _BRANCH_SPLIT_GAP
"""Minimum gap between syntactic and lexical probabilities that counts as branch disagreement."""

__all__ = [
    "BRANCH_SPLIT_GAP",
    "DOC_AI_THRESHOLD",
    "DOC_HUMAN_THRESHOLD",
    "MIXED_MIN_SHARE",
    "MODEL_VERSION",
    "SHORT_TEXT_WARNING_TOKENS",
    "Analysis",
    "Basis",
    "Chunk",
    "Classification",
    "Hotspot",
    "SentenceScore",
    "Strength",
    "Verdict",
    "__version__",
    "analyze",
    "analyze_batch",
    "analyze_each",
    "classify",
    "warm_up",
]


class Classification(StrEnum):
    """Four-way authorship verdict for a text."""

    HUMAN = "Human"
    AI = "AI"
    MIXED = "Mixed"
    UNCERTAIN = "Uncertain"

    def __str__(self) -> str:
        """Return the verdict label.

        Returns:
            str: Verdict string value.

        """
        return self.value


class Basis(StrEnum):
    """The rule that produced a `Classification`."""

    SCORE = "score"
    SPANS = "spans"
    CONTRADICTION = "contradiction"
    THRESHOLD = "threshold"

    def __str__(self) -> str:
        """Return the basis label.

        Returns:
            str: Basis string value.

        """
        return self.value


class Strength(StrEnum):
    """How firmly the evidence supports a `Classification`."""

    CLEAR = "clear"
    CLOSE = "close"

    def __str__(self) -> str:
        """Return the strength label.

        Returns:
            str: Strength string value.

        """
        return self.value


class Verdict(StrEnum):
    """Three-class token/span provenance verdict from the 3-state CRF decoder."""

    HUMAN = "Human"
    AI_ASSISTED = "AI-assisted"
    AI = "AI"

    def __str__(self) -> str:
        """Return the span verdict label.

        Returns:
            str: Span verdict string value.

        """
        return self.value


@dataclass(frozen=True, slots=True)
class Chunk:
    """One 256-token chunk the model scored (character offsets into the input text)."""

    start: int
    end: int
    ai_probability: float

    @property
    def human_probability(self) -> float:
        """Complement `1.0 - ai_probability`.

        Returns:
            float: Human probability for this chunk.

        """
        return 1.0 - self.ai_probability


@dataclass(frozen=True, slots=True)
class Hotspot:
    """A sentence-aligned stretch of the text with a single provenance verdict."""

    start: int
    end: int
    verdict: Verdict
    tokens: int
    ai_probability: float


@dataclass(frozen=True, slots=True)
class SentenceScore:
    """One sentence scored by the pre-CRF token head (character offsets into the input text)."""

    start: int
    end: int
    tokens: int
    ai_probability: float


@dataclass(frozen=True, slots=True)
class Analysis:
    """Immutable result of analysing one text."""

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
    syntactic_ai_probability: float
    lexical_ai_probability: float
    branch_disagreement: float
    raw_token_ai_mean: float
    chunks: tuple[Chunk, ...] = ()
    hotspots: tuple[Hotspot, ...] | None = None
    top_ai_sentences: tuple[SentenceScore, ...] = ()
    threshold: float | None = None
    """The binary threshold override the analysis was made with, or `None` for the four-way bands."""
    token_probabilities: tuple[float, ...] = field(default=(), repr=False)
    """The CRF marginal AI probability of each token the model read, `token_count` long."""

    def is_ai_at(self, threshold: float) -> bool:
        """Return whether `ai_probability` reaches `threshold`, without running the model again.

        Returns:
            bool: `True` if `ai_probability >= threshold`.

        Raises:
            ValueError: If threshold is not in [0, 1].

        """  # ruff: ignore[docstring-extraneous-exception]
        _validate_options(threshold=threshold)
        # Compare in f32 as Rust does: `ai_probability` is an exact f32, and the threshold rounds
        # to one.
        (threshold_f32,) = struct.unpack("f", struct.pack("f", threshold))
        return self.ai_probability >= threshold_f32

    def classification_at(self, threshold: float) -> Classification:
        """Return the binary verdict at `threshold` (`AI` if `ai_probability >= threshold`, else `Human`).

        Returns:
            Classification: `Classification.AI` or `Classification.HUMAN`.

        Raises:
            ValueError: If threshold is not in [0, 1].

        """  # ruff: ignore[docstring-extraneous-exception]
        return Classification.AI if self.is_ai_at(threshold) else Classification.HUMAN

    def __str__(self) -> str:
        """Return a short summary.

        Returns:
            str: Summary string such as `AI (AI: 91.3%)`.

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


def _to_sentence(inner: _SentenceScore) -> SentenceScore:
    return SentenceScore(start=inner.start, end=inner.end, tokens=inner.tokens, ai_probability=inner.ai_probability)


def _to_analysis(inner: _AnalysisResult) -> Analysis:
    return Analysis(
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
        branch_disagreement=inner.branch_disagreement,
        raw_token_ai_mean=inner.raw_token_ai_mean,
        chunks=tuple(_to_chunk(c) for c in inner.chunks),
        hotspots=None if inner.hotspots is None else tuple(_to_hotspot(h) for h in inner.hotspots),
        top_ai_sentences=tuple(_to_sentence(s) for s in inner.top_ai_sentences),
        threshold=inner.threshold,
        token_probabilities=tuple(inner.token_probabilities),
    )


def _validate_options(*, threshold: float | None, docs_per_forward: int | None = None, top_sentences: int = 0) -> None:
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0):
        msg = f"Invalid threshold: expected finite value in [0.0, 1.0], got {threshold}"
        raise ValueError(msg)
    if docs_per_forward is not None and docs_per_forward < 1:
        msg = f"Invalid docs_per_forward: must be at least 1, got {docs_per_forward}"
        raise ValueError(msg)
    if top_sentences < 0:
        msg = f"top_sentences must be >= 0, got {top_sentences}"
        raise ValueError(msg)


def warm_up() -> None:
    """Load the embedded model eagerly so the first real call is fast."""
    _warm_up()


def available_backends() -> list[str]:
    """List the inference backends this build can run on this machine.

    Returns:
        list[str]: Backend names in preference order (always includes ``"flex"``).

    """
    return list(_available_backends())


def analyze(
    text: str,
    *,
    threshold: float | None = None,
    docs_per_forward: int | None = None,
    concurrent: bool | None = None,
    backend: str | None = None,
    cpu_fallback: bool = True,
    wait_for_device: bool = False,
    spans: bool = False,
    top_sentences: int = 0,
) -> Analysis:
    """Analyse one text and return its calibrated scores, verdict, and diagnostics.

    `docs_per_forward` (at least 1) and `concurrent` tune batch scheduling: they change speed, never results.
    `cpu_fallback=False` disables falling back to Flex after an accelerator failure;
    `wait_for_device=True` blocks until the accelerator is ready instead of scoring on Flex while it
    warms up.

    Returns:
        Analysis: Calibrated probabilities, verdict, branches, shares, chunks, and optional spans.

    Raises:
        ValueError: If text is blank, threshold is not in [0, 1], docs_per_forward is below 1, or top_sentences is
            negative.

    """  # ruff: ignore[docstring-extraneous-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward, top_sentences=top_sentences)
    return _to_analysis(
        _analyze(
            text,
            threshold=threshold,
            docs_per_forward=docs_per_forward,
            concurrent=concurrent,
            backend=backend,
            cpu_fallback=cpu_fallback,
            wait_for_device=wait_for_device,
            spans=spans,
            top_sentences=top_sentences,
        )
    )


def classify(
    text: str,
    *,
    threshold: float | None = None,
    docs_per_forward: int | None = None,
    concurrent: bool | None = None,
    backend: str | None = None,
    cpu_fallback: bool = True,
    wait_for_device: bool = False,
) -> Classification:
    """Classify one text and return its `Classification`.

    Returns:
        Classification: Verdict for the text.

    Raises:
        ValueError: If text is blank, threshold is not in [0, 1], or docs_per_forward is below 1.

    """  # ruff: ignore[docstring-extraneous-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward)
    return Classification(
        _classify(
            text,
            threshold=threshold,
            docs_per_forward=docs_per_forward,
            concurrent=concurrent,
            backend=backend,
            cpu_fallback=cpu_fallback,
            wait_for_device=wait_for_device,
        )
    )


def analyze_batch(
    texts: Iterable[str],
    *,
    threshold: float | None = None,
    docs_per_forward: int | None = None,
    concurrent: bool | None = None,
    backend: str | None = None,
    cpu_fallback: bool = True,
    wait_for_device: bool = False,
    spans: bool = False,
    top_sentences: int = 0,
) -> list[Analysis]:
    """Analyse many texts at once; all or nothing.

    Returns:
        list[Analysis]: One analysis per input text, in input order.

    Raises:
        ValueError: If texts is empty, any text is blank, threshold is not in [0, 1], docs_per_forward is below 1,
            or top_sentences is negative.

    """  # ruff: ignore[docstring-extraneous-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward, top_sentences=top_sentences)
    results = _analyze_batch(
        texts,
        threshold=threshold,
        docs_per_forward=docs_per_forward,
        concurrent=concurrent,
        backend=backend,
        cpu_fallback=cpu_fallback,
        wait_for_device=wait_for_device,
        spans=spans,
        top_sentences=top_sentences,
    )
    return [_to_analysis(r) for r in results]


def analyze_each(
    texts: Iterable[str],
    *,
    threshold: float | None = None,
    docs_per_forward: int | None = None,
    concurrent: bool | None = None,
    backend: str | None = None,
    cpu_fallback: bool = True,
    wait_for_device: bool = False,
    spans: bool = False,
    top_sentences: int = 0,
) -> list[Analysis | None]:
    """Analyse many texts at once; blank texts yield `None` in place instead of raising.

    Returns:
        list[Analysis | None]: One entry per input text, in input order.

    Raises:
        ValueError: If threshold is not in [0, 1], docs_per_forward is below 1, or top_sentences is negative.

    """  # ruff: ignore[docstring-extraneous-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward, top_sentences=top_sentences)
    results = _analyze_each(
        texts,
        threshold=threshold,
        docs_per_forward=docs_per_forward,
        concurrent=concurrent,
        backend=backend,
        cpu_fallback=cpu_fallback,
        wait_for_device=wait_for_device,
        spans=spans,
        top_sentences=top_sentences,
    )
    return [None if r is None else _to_analysis(r) for r in results]
