"""is-it-slop: AI-generated text detection.

Rust-backed inference for detecting AI-generated text, with a Python API and a
command-line interface (`is-it-slop` or `python -m is_it_slop`).
"""

from is_it_slop._internal import (
    BRANCH_SPLIT_GAP,
    DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD,
    MIN_JUDGED_TOKENS,
    MIXED_MIN_SHARE,
    MODEL_VERSION,
    SHORT_TEXT_WARNING_TOKENS,
    Analysis,
    Backend,
    BackendInfo,
    Basis,
    Chunk,
    Classification,
    FallbackReport,
    SentenceScore,
    Span,
    SpanLabel,
    Strength,
    Truncation,
    analyze,
    analyze_batch,
    analyze_each,
    available_backends,
    backend_info,
    classify,
    fallback_report,
    warm_up,
)
from is_it_slop._is_it_slop_rust_bindings import __version__

__all__ = [
    "BRANCH_SPLIT_GAP",
    "DOC_AI_THRESHOLD",
    "DOC_HUMAN_THRESHOLD",
    "MIN_JUDGED_TOKENS",
    "MIXED_MIN_SHARE",
    "MODEL_VERSION",
    "SHORT_TEXT_WARNING_TOKENS",
    "Analysis",
    "Backend",
    "BackendInfo",
    "Basis",
    "Chunk",
    "Classification",
    "FallbackReport",
    "SentenceScore",
    "Span",
    "SpanLabel",
    "Strength",
    "Truncation",
    "__version__",
    "analyze",
    "analyze_batch",
    "analyze_each",
    "available_backends",
    "backend_info",
    "classify",
    "fallback_report",
    "warm_up",
]

# The implementation lives in a private module; make the public names report the package.
for _name in __all__:
    _obj = globals()[_name]
    if getattr(_obj, "__module__", None) == "is_it_slop._internal":
        _obj.__module__ = __name__
