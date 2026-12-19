"""Train the `joint-32k` byte-level BPE the model and the Rust crate share.

The tokenizer is trained on 100,000 human and 100,000 AI documents sampled from the training
split plus the synthetic hard-negative mirror pairs (`BobBurgers/is-it-slop-synthetic`), and
committed as `crates/is-it-slop-preprocessing/assets/joint-32k.tiktoken.gz`. Retraining it changes
every token id and so invalidates the model, which is why `ASSET_SHA256` stays pinned to the
currently embedded model's asset until a new model bundle is exported. Rebuild to reproduce or prepare
a fresh model:

    training tokenizer --data-dir data/7.0.0 \
        --hn-repo BobBurgers/is-it-slop-synthetic \
        --out /tmp/joint-32k.tiktoken

The BPE is trained by the Hugging Face `tokenizers` library, whose version is pinned in
`pyproject.toml`; the pre-tokenization regex below is what the Rust crate also applies.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from huggingface_hub import hf_hub_download
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from training.paths import TOKENIZER_ASSET

if TYPE_CHECKING:
    from collections.abc import Sequence

VOCAB_SIZE = 32_768
DOCS_PER_CLASS = 100_000
SAMPLE_SEED = 42
MIN_FREQUENCY = 2
SYNTHETIC_REPO = "BobBurgers/is-it-slop-synthetic"
SYNTHETIC_MIRRORS_FILE = "data/hard_negative_mirrors.parquet"

ASSET_SHA256 = "f463a761c509733e51c6cc5a868aeed615c7b0a90910de6a39859889974c59be"
"""SHA-256 of the decompressed `joint-32k.tiktoken` the crate ships."""

PRETOKENIZER = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _unicode_to_bytes() -> dict[str, int]:
    """Return the inverse of the GPT-2 byte-to-unicode table that `tokenizers` writes its vocabulary in."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars = printable.copy()
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(printable, chars, strict=True)}


def sample_texts(train: pl.DataFrame) -> list[str]:
    """Return the documents the tokenizer is trained on: a fixed random sample of each class."""
    human = train.filter(pl.col("label") == 0).sample(DOCS_PER_CLASS, seed=SAMPLE_SEED)["text"].to_list()
    ai = train.filter(pl.col("label") == 1).sample(DOCS_PER_CLASS, seed=SAMPLE_SEED)["text"].to_list()
    return human + ai


def train_tokenizer(texts: list[str]) -> Tokenizer:
    """Train the byte-level BPE on `texts`."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(PRETOKENIZER), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer, length=len(texts))
    return tokenizer


def to_tiktoken(tokenizer: Tokenizer) -> str:
    """Return the vocabulary as `base64(bytes) id` lines, the format the Rust crate embeds."""
    to_byte = _unicode_to_bytes()
    lines = [
        f"{base64.b64encode(bytes(to_byte[c] for c in piece)).decode('ascii')} {token_id}\n"
        for piece, token_id in sorted(tokenizer.get_vocab().items(), key=itemgetter(1))
    ]
    return "".join(lines)


def shipped_sha256(asset: Path = TOKENIZER_ASSET) -> str:
    """SHA-256 of the decompressed tokenizer the crate ships."""
    with gzip.open(asset, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def fetch_synthetic_mirrors(repo_id: str = SYNTHETIC_REPO, filename: str = SYNTHETIC_MIRRORS_FILE) -> Path:
    """Download the synthetic hard-negative mirrors parquet from Hugging Face."""
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))


def rebuild(
    data_dir: Path,
    out: Path,
    hn_parquets: Sequence[Path] = (),
    *,
    hn_repo: str | None = None,
    json_out: Path | None = None,
) -> str:
    """Train the tokenizer from `data_dir/train.parquet` plus optional local or HF hard-negative parquets."""
    train = pl.read_parquet(data_dir / "train.parquet", columns=["text", "label"])
    parquet_paths = list(hn_parquets)
    if hn_repo:
        parquet_paths.append(fetch_synthetic_mirrors(hn_repo))
    extra = []
    for path in parquet_paths:
        extra.extend(pl.read_parquet(path, columns=["text"])["text"].to_list())
    tokenizer = train_tokenizer(sample_texts(train) + extra)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(json_out))
    text = to_tiktoken(tokenizer)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
