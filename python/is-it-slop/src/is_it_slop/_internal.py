"""Implementation of the API that `is_it_slop` re-exports.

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

from is_it_slop._is_it_slop_rust_bindings import BRANCH_SPLIT_GAP as _BRANCH_SPLIT_GAP
from is_it_slop._is_it_slop_rust_bindings import DOC_AI_THRESHOLD as _DOC_AI_THRESHOLD
from is_it_slop._is_it_slop_rust_bindings import DOC_HUMAN_THRESHOLD as _DOC_HUMAN_THRESHOLD
from is_it_slop._is_it_slop_rust_bindings import MIN_JUDGED_TOKENS as _MIN_JUDGED_TOKENS
from is_it_slop._is_it_slop_rust_bindings import MIXED_MIN_SHARE as _MIXED_MIN_SHARE
from is_it_slop._is_it_slop_rust_bindings import MODEL_VERSION as _MODEL_VERSION
from is_it_slop._is_it_slop_rust_bindings import SHORT_TEXT_WARNING_TOKENS as _SHORT_TEXT_WARNING_TOKENS
from is_it_slop._is_it_slop_rust_bindings import AnalysisResult as _AnalysisResult
from is_it_slop._is_it_slop_rust_bindings import Chunk as _Chunk
from is_it_slop._is_it_slop_rust_bindings import SentenceScore as _SentenceScore
from is_it_slop._is_it_slop_rust_bindings import Span as _Span
from is_it_slop._is_it_slop_rust_bindings import Truncation as _Truncation
from is_it_slop._is_it_slop_rust_bindings import analyze as _analyze
from is_it_slop._is_it_slop_rust_bindings import analyze_batch as _analyze_batch
from is_it_slop._is_it_slop_rust_bindings import analyze_each as _analyze_each
from is_it_slop._is_it_slop_rust_bindings import available_backends as _available_backends
from is_it_slop._is_it_slop_rust_bindings import backend_info as _backend_info
from is_it_slop._is_it_slop_rust_bindings import classify as _classify
from is_it_slop._is_it_slop_rust_bindings import fallback_report as _fallback_report
from is_it_slop._is_it_slop_rust_bindings import warm_up as _warm_up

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

MIN_JUDGED_TOKENS: Final[int] = _MIN_JUDGED_TOKENS
"""Token count below which the default classification is `Uncertain` with `Basis.TOO_SHORT`."""

MIXED_MIN_SHARE: Final[float] = _MIXED_MIN_SHARE
"""Minimum opposing token share required to classify a document as Mixed."""

BRANCH_SPLIT_GAP: Final[float] = _BRANCH_SPLIT_GAP
"""Minimum gap between `structure_ai_probability` and `word_choice_ai_probability` that counts as a split."""


class Classification(StrEnum):
    """Four-way authorship classification of a text. Values match the CLI's JSON output."""

    HUMAN = "human"
    AI = "ai"
    MIXED = "mixed"
    UNCERTAIN = "uncertain"

    @property
    def label(self) -> str:
        """Display label, such as `AI` or `Human`.

        Returns:
            str: The label the CLI prints for this classification.

        """
        return "AI" if self is Classification.AI else self.value.capitalize()


class Basis(StrEnum):
    """The rule that produced a `Classification`."""

    SCORE = "score"
    SPANS = "spans"
    CONTRADICTION = "contradiction"
    THRESHOLD = "threshold"
    TOO_SHORT = "too_short"


class Strength(StrEnum):
    """How firmly the evidence supports a `Classification`."""

    CLEAR = "clear"
    CLOSE = "close"


class SpanLabel(StrEnum):
    """What a `Span` reads as."""

    HUMAN = "human"
    AI_ASSISTED = "ai_assisted"
    AI = "ai"

    @property
    def label(self) -> str:
        """Display label matching the CLI: `'Human'`, `'AI-assisted'`, or `'AI'`.

        Returns:
            str: The label the CLI prints for this span class.

        """
        if self is SpanLabel.AI:
            return "AI"
        if self is SpanLabel.AI_ASSISTED:
            return "AI-assisted"
        return "Human"


class Backend(StrEnum):
    """An inference backend. Values match the CLI's `--backend` names; any of them is also accepted as a plain string."""

    AUTO = "auto"
    FLEX = "flex"
    CUDA = "cuda"
    ROCM = "rocm"
    METAL = "metal"
    WGPU = "wgpu"
    VULKAN = "vulkan"


@dataclass(frozen=True, slots=True)
class BackendInfo:
    """The backend and device a call with the given options runs on."""

    backend: Backend
    """The concrete backend, such as `Backend.FLEX` or `Backend.CUDA`; never `Backend.AUTO`."""
    device: str
    """Device label, such as `flex` or `cuda:0`."""


@dataclass(frozen=True, slots=True)
class FallbackReport:
    """What the accelerator fallback did after a runtime device failure."""

    backend: Backend
    """The accelerator that failed."""
    failures: int
    """Failed accelerator forward passes since the process started."""
    cpu_groups: int
    """Groups scored on Flex because of a failure or cooldown."""
    consecutive_failures: int
    """Consecutive failures still blocking the accelerator; `0` means it recovered."""
    last_error: str | None
    """First line of the most recent device error."""
    retry_in_ms: float | None
    """Milliseconds until the next accelerator probe while cooling down."""
    summary: str = field(repr=False)

    def __str__(self) -> str:
        """Return the one-line summary the CLI prints.

        Returns:
            str: Summary of failures, Flex groups and the last error.

        """
        return self.summary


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
class Span:
    """A sentence-aligned stretch of the text with a single `SpanLabel` (character offsets into the input text)."""

    start: int
    end: int
    label: SpanLabel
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
class Truncation:
    """How much of a too-long text the model read, always from its start.

    Characters are Unicode code points, as Python string indices count them.
    """

    tokens_read: int
    chars_read: int
    chars_total: int


@dataclass(frozen=True, slots=True)
class Analysis:
    """Immutable result of analysing one text."""

    human_probability: float
    ai_probability: float
    classification: Classification
    basis: Basis
    strength: Strength
    chunk_count: int
    chunk_dispersion: float | None
    token_count: int
    is_short_text: bool
    is_mixed_content: bool
    is_truncated: bool
    truncation: Truncation | None
    """The part of the text the model read, or `None` unless `is_truncated`."""
    ai_share: float
    ai_assisted_share: float
    human_share: float
    structure_ai_probability: float
    word_choice_ai_probability: float
    branch_gap: float
    raw_token_ai_mean: float
    chunks: tuple[Chunk, ...] = ()
    spans: tuple[Span, ...] | None = None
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

        """  # ruff: ignore[extraneous-docstring-exception]
        _validate_options(threshold=threshold)
        # Compare in f32 as Rust does: `ai_probability` is an exact f32, and the threshold rounds
        # to one.
        (threshold_f32,) = struct.unpack("f", struct.pack("f", threshold))
        return self.ai_probability >= threshold_f32

    def classification_at(self, threshold: float) -> Classification:
        """Return the binary classification at `threshold` (`AI` if `ai_probability >= threshold`, else `Human`).

        Returns:
            Classification: `Classification.AI` or `Classification.HUMAN`.

        Raises:
            ValueError: If threshold is not in [0, 1].

        """  # ruff: ignore[extraneous-docstring-exception]
        return Classification.AI if self.is_ai_at(threshold) else Classification.HUMAN

    def __str__(self) -> str:
        """Return a short summary.

        Returns:
            str: Summary string such as `AI (AI: 91.3%)`.

        """
        return f"{self.classification.label} (AI: {self.ai_probability * 100:.1f}%)"


def _to_chunk(inner: _Chunk) -> Chunk:
    return Chunk(start=inner.start, end=inner.end, ai_probability=inner.ai_probability)


def _to_span(inner: _Span) -> Span:
    return Span(
        start=inner.start,
        end=inner.end,
        label=SpanLabel(inner.label),
        tokens=inner.tokens,
        ai_probability=inner.ai_probability,
    )


def _to_truncation(inner: _Truncation) -> Truncation:
    return Truncation(tokens_read=inner.tokens_read, chars_read=inner.chars_read, chars_total=inner.chars_total)


def _to_sentence(inner: _SentenceScore) -> SentenceScore:
    return SentenceScore(start=inner.start, end=inner.end, tokens=inner.tokens, ai_probability=inner.ai_probability)


def _to_analysis(inner: _AnalysisResult) -> Analysis:
    return Analysis(
        human_probability=inner.human_probability,
        ai_probability=inner.ai_probability,
        classification=Classification(inner.classification),
        basis=Basis(inner.basis),
        strength=Strength(inner.strength),
        chunk_count=inner.chunk_count,
        chunk_dispersion=inner.chunk_dispersion,
        token_count=inner.token_count,
        is_short_text=inner.is_short_text,
        is_mixed_content=inner.is_mixed_content,
        is_truncated=inner.is_truncated,
        truncation=None if inner.truncation is None else _to_truncation(inner.truncation),
        ai_share=inner.ai_share,
        ai_assisted_share=inner.ai_assisted_share,
        human_share=inner.human_share,
        structure_ai_probability=inner.structure_ai_probability,
        word_choice_ai_probability=inner.word_choice_ai_probability,
        branch_gap=inner.branch_gap,
        raw_token_ai_mean=inner.raw_token_ai_mean,
        chunks=tuple(_to_chunk(c) for c in inner.chunks),
        spans=None if inner.spans is None else tuple(_to_span(h) for h in inner.spans),
        top_ai_sentences=tuple(_to_sentence(s) for s in inner.top_ai_sentences),
        threshold=inner.threshold,
        token_probabilities=tuple(inner.token_probabilities),
    )


def _validate_options(*, threshold: float | None, docs_per_forward: int | None = None, top_sentences: int = 0) -> None:
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0):
        msg = f"threshold must be in [0.0, 1.0], got {threshold}"
        raise ValueError(msg)
    if docs_per_forward is not None and docs_per_forward < 1:
        msg = f"docs_per_forward must be an integer of at least 1, got {docs_per_forward}"
        raise ValueError(msg)
    if top_sentences < 0:
        msg = f"top_sentences must be >= 0, got {top_sentences}"
        raise ValueError(msg)


def warm_up(*, backend: Backend | str | None = None, cpu_fallback: bool | None = None) -> None:
    """Prepare the model for a backend so the first real call is fast, blocking until an accelerator is ready.

    Raises:
        ValueError: If the backend is unknown or unavailable in this build.
        RuntimeError: If the accelerator fails to initialise.

    """  # ruff: ignore[extraneous-docstring-exception]
    _warm_up(backend=backend, cpu_fallback=cpu_fallback)


def backend_info(*, backend: Backend | str | None = None) -> BackendInfo:
    """Return the backend and device calls with this `backend` run on.

    Returns:
        BackendInfo: The concrete backend and its device label.

    Raises:
        ValueError: If the backend is unknown or unavailable in this build.

    """  # ruff: ignore[extraneous-docstring-exception]
    info = _backend_info(backend=backend)
    return BackendInfo(backend=Backend(info.backend), device=info.device)


def fallback_report(*, backend: Backend | str | None = None) -> FallbackReport | None:
    """Return what the accelerator fallback has done in this process for a backend.

    Returns:
        FallbackReport | None: The report, or `None` if the backend's device has not failed.

    Raises:
        ValueError: If the backend is unknown or unavailable in this build.

    """  # ruff: ignore[extraneous-docstring-exception]
    report = _fallback_report(backend=backend)
    if report is None:
        return None
    return FallbackReport(
        backend=Backend(report.backend),
        failures=report.failures,
        cpu_groups=report.cpu_groups,
        consecutive_failures=report.consecutive_failures,
        last_error=report.last_error,
        retry_in_ms=report.retry_in_ms,
        summary=str(report),
    )


def available_backends() -> list[Backend]:
    """List the inference backends this build can run on this host.

    Returns:
        list[Backend]: Backends in preference order (always includes `Backend.FLEX`).

    """
    return [Backend(name) for name in _available_backends()]


def analyze(
    text: str,
    *,
    threshold: float | None = None,
    docs_per_forward: int | None = None,
    concurrent: bool | None = None,
    backend: Backend | str | None = None,
    cpu_fallback: bool | None = None,
    spans: bool = False,
    top_sentences: int = 0,
) -> Analysis:
    """Analyse one text and return its calibrated scores, classification, and diagnostics.

    `docs_per_forward` (at least 1) and `concurrent` tune batch scheduling: they change speed, never results.
    `cpu_fallback=False` disables falling back to Flex after an accelerator failure. Left as `None`,
    `backend` and `cpu_fallback` read `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK` on every call,
    then fall back to `auto` and `True`. `auto` scores each call on Flex or the device, whichever it
    predicts is faster; naming the device always uses it. There is no detector object: pass the options
    on each call.

    Returns:
        Analysis: Calibrated probabilities, classification, branches, shares, chunks, and optional spans.

    Raises:
        ValueError: If text is blank, threshold is not in [0, 1], docs_per_forward is below 1, top_sentences is
            negative, or the backend is unknown or unavailable.
        RuntimeError: If the accelerator fails and the failure cannot fall back to Flex.

    """  # ruff: ignore[extraneous-docstring-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward, top_sentences=top_sentences)
    return _to_analysis(
        _analyze(
            text,
            threshold=threshold,
            docs_per_forward=docs_per_forward,
            concurrent=concurrent,
            backend=backend,
            cpu_fallback=cpu_fallback,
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
    backend: Backend | str | None = None,
    cpu_fallback: bool | None = None,
) -> Classification:
    """Classify one text and return its `Classification`.

    Returns:
        Classification: Classification of the text.

    Raises:
        ValueError: If text is blank, threshold is not in [0, 1], docs_per_forward is below 1, or the backend is
            unknown or unavailable.
        RuntimeError: If the accelerator fails and the failure cannot fall back to Flex.

    """  # ruff: ignore[extraneous-docstring-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward)
    return Classification(
        _classify(
            text,
            threshold=threshold,
            docs_per_forward=docs_per_forward,
            concurrent=concurrent,
            backend=backend,
            cpu_fallback=cpu_fallback,
        )
    )


def analyze_batch(
    texts: Iterable[str],
    *,
    threshold: float | None = None,
    docs_per_forward: int | None = None,
    concurrent: bool | None = None,
    backend: Backend | str | None = None,
    cpu_fallback: bool | None = None,
    spans: bool = False,
    top_sentences: int = 0,
) -> list[Analysis]:
    """Analyse many texts at once; all or nothing.

    `texts` is any iterable of strings; a single `str` is rejected. One blank text fails the whole call: use
    `analyze_each` to keep blank texts as `None`.

    Returns:
        list[Analysis]: One analysis per input text, in input order.

    Raises:
        TypeError: If texts is a single `str` or `bytes` rather than an iterable of strings.
        ValueError: If texts is empty, any text is blank, threshold is not in [0, 1], docs_per_forward is below 1,
            top_sentences is negative, or the backend is unknown or unavailable.
        RuntimeError: If the accelerator fails and the failure cannot fall back to Flex.

    """  # ruff: ignore[extraneous-docstring-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward, top_sentences=top_sentences)
    results = _analyze_batch(
        texts,
        threshold=threshold,
        docs_per_forward=docs_per_forward,
        concurrent=concurrent,
        backend=backend,
        cpu_fallback=cpu_fallback,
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
    backend: Backend | str | None = None,
    cpu_fallback: bool | None = None,
    spans: bool = False,
    top_sentences: int = 0,
) -> list[Analysis | None]:
    """Analyse many texts at once; blank texts yield `None` in place instead of raising.

    An accelerator failure with `cpu_fallback=False` raises for the whole call; texts already scored are discarded.

    Returns:
        list[Analysis | None]: One entry per input text, in input order.

    Raises:
        TypeError: If texts is a single `str` or `bytes` rather than an iterable of strings.
        ValueError: If threshold is not in [0, 1], docs_per_forward is below 1, top_sentences is negative, or the
            backend is unknown or unavailable.
        RuntimeError: If the accelerator fails and the failure cannot fall back to Flex.

    """  # ruff: ignore[extraneous-docstring-exception]
    _validate_options(threshold=threshold, docs_per_forward=docs_per_forward, top_sentences=top_sentences)
    results = _analyze_each(
        texts,
        threshold=threshold,
        docs_per_forward=docs_per_forward,
        concurrent=concurrent,
        backend=backend,
        cpu_fallback=cpu_fallback,
        spans=spans,
        top_sentences=top_sentences,
    )
    return [None if r is None else _to_analysis(r) for r in results]
