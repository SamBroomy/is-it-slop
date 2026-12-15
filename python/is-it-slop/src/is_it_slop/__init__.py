"""is-it-slop: AI-generated text detection.

Fast Rust-backed inference for detecting AI-generated text, with both a Python API
and a command-line interface.
"""

from ._internal import (
    BRANCH_SPLIT_GAP,
    DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD,
    MIXED_MIN_SHARE,
    MODEL_VERSION,
    SHORT_TEXT_WARNING_TOKENS,
    Analysis,
    Basis,
    Chunk,
    Classification,
    Hotspot,
    SentenceScore,
    Strength,
    Verdict,
    __version__,
    analyze,
    analyze_batch,
    analyze_each,
    available_backends,
    classify,
    warm_up,
)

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
    "available_backends",
    "classify",
    "warm_up",
]
