"""Where things live in the repository."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
TOKENIZER_ASSET = REPO / "crates/is-it-slop-preprocessing/assets/joint-32k-v2.tiktoken.gz"
"""The tokenizer the Rust crate embeds: one `base64(bytes) id` line per token."""
