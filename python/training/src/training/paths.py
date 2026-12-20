"""Where things live in the repository."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
TOKENIZER_ASSET = REPO / "crates/is-it-slop-preprocessing/assets/joint-32k.tiktoken.gz"
"""The tokenizer the Rust crate embeds: one `base64(bytes) id` line per token."""
FIXTURES = REPO / "crates/is-it-slop-model/tests/fixtures"
"""The committed fixtures of the Rust parity tests."""
