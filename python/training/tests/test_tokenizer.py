"""The shipped tokenizer is the one the model was trained with."""

from training.paths import TOKENIZER_ASSET
from training.tokenizer import ASSET_SHA256, shipped_sha256


def test_shipped_tokenizer_is_the_pinned_one() -> None:
    """Changing the tokenizer changes every id, so it must be a deliberate, reviewed act."""
    assert TOKENIZER_ASSET.exists()
    assert shipped_sha256() == ASSET_SHA256
