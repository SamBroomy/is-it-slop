"""The shipped tokenizer is the one the model was trained with."""

from pathlib import Path  # ruff: ignore[typing-only-standard-library-import]

import polars as pl
from tokenizers import Tokenizer
from training.paths import TOKENIZER_ASSET
from training.tokenizer import ASSET_SHA256, rebuild, shipped_sha256
lazy import pytest

from training import tokenizer as tok_mod


def test_shipped_tokenizer_is_the_pinned_one() -> None:
    """Changing the tokenizer changes every id, so it must be a deliberate, reviewed act."""
    assert TOKENIZER_ASSET.exists()
    assert shipped_sha256() == ASSET_SHA256


def test_rebuild_pulls_hf_mirrors_and_writes_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train_dir = tmp_path / "data"
    train_dir.mkdir()
    pl.DataFrame({
        "text": [f"human sentence number {i}" for i in range(6)] + [f"synthetic response number {i}" for i in range(6)],
        "label": [0] * 6 + [1] * 6,
    }).write_parquet(train_dir / "train.parquet")

    mirrors = tmp_path / "hard_negative_mirrors.parquet"
    pl.DataFrame({"text": ["mirror passage one", "mirror passage two"]}).write_parquet(mirrors)

    seen_repos: list[str] = []

    def fake_fetch(repo_id: str = tok_mod.SYNTHETIC_REPO, _filename: str = tok_mod.SYNTHETIC_MIRRORS_FILE) -> Path:
        seen_repos.append(repo_id)
        return mirrors

    monkeypatch.setattr(tok_mod, "DOCS_PER_CLASS", 6)
    monkeypatch.setattr(tok_mod, "VOCAB_SIZE", 300)
    monkeypatch.setattr(tok_mod, "fetch_synthetic_mirrors", fake_fetch)

    out_tik = tmp_path / "out/joint-32k.tiktoken"
    out_json = tmp_path / "out/joint-32k.json"
    digest = rebuild(train_dir, out_tik, hn_repo="BobBurgers/is-it-slop-synthetic", json_out=out_json)

    assert seen_repos == ["BobBurgers/is-it-slop-synthetic"]
    assert len(digest) == 64
    assert out_tik.exists()
    assert out_json.exists()
    loaded = Tokenizer.from_file(str(out_json))
    assert loaded.get_vocab_size() <= 300
