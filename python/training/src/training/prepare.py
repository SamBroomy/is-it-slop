"""Tokenize the curated splits into the ragged caches training reads.

For each split, `prepare` writes to the cache directory:

    <split>.joint32k.ids.npy      every document's token ids, concatenated (uint16)
    <split>.joint32k.offsets.npy  where each document starts in the ids (int64, n + 1 entries)
    <split>.labels.npy            1.0 for AI, 0.0 for human
    <split>.meta.parquet          dataset, generator, domain and label of each document

The ids come from the Rust tokenizer the crate ships (`is_it_slop_preprocessing.tokenize`), so
training sees exactly what inference will.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from is_it_slop_preprocessing import tokenize

if TYPE_CHECKING:
    from pathlib import Path

SPLITS = ("train", "validation", "test", "holdout")
BATCH = 50_000
"""Documents tokenized per call, which bounds the lists held in memory."""


def encode_split(texts: pl.Series, out_prefix: Path) -> int:
    """Tokenize `texts` and write `<out_prefix>.ids.npy` and `.offsets.npy`; returns the token count."""
    arrays: list[np.ndarray] = []
    offsets = np.zeros(len(texts) + 1, dtype=np.int64)
    position = 0
    for start in range(0, len(texts), BATCH):
        for i, ids in enumerate(tokenize(texts[start : start + BATCH]), start=start):
            arrays.append(np.asarray(ids, dtype=np.uint16))
            position += len(ids)
            offsets[i + 1] = position
    flat = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.uint16)
    np.save(f"{out_prefix}.ids.npy", flat)
    np.save(f"{out_prefix}.offsets.npy", offsets)
    return len(flat)


def prepare(data_dir: Path, cache_dir: Path, splits: tuple[str, ...] = SPLITS) -> None:
    """Tokenize every split in `data_dir` into `cache_dir`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    columns = ["text", "label", "dataset", "generator", "domain"]
    for name in splits:
        frame = pl.read_parquet(data_dir / f"{name}.parquet", columns=columns).with_columns(
            pl.col("dataset", "generator", "domain").cast(pl.String)
        )
        np.save(cache_dir / f"{name}.labels.npy", frame["label"].to_numpy().astype(np.float32))
        frame.select(["dataset", "generator", "domain", "label"]).write_parquet(cache_dir / f"{name}.meta.parquet")
        n_tokens = encode_split(frame["text"].str.strip_chars(), cache_dir / f"{name}.joint32k")
        print(f"{name}: {len(frame):,} documents, {n_tokens:,} tokens")
