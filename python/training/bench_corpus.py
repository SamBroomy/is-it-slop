# /// script
# requires-python = ">=3.12"
# dependencies = ["polars==2.2.0"]
# ///
"""Write deterministic JSONL benchmark corpora from a curated split.

The benchmark tool reads one JSON object per line with a `text` field. This script samples the
training split (`data/<version>/train.parquet`) into three fixed corpora so benchmark runs on
different backends compare the same documents:

- `mixed`: a uniform random sample of the split (typical document mix),
- `short`: documents at most `--short-max` characters,
- `long`: documents between `--long-min` and `--long-max` characters.

Every output is written in a fixed shuffled order so counts 1, 2, ... are nested prefixes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

SEED = 42


def sample(frame: pl.DataFrame, rows: int, seed: int) -> pl.DataFrame:
    """Deterministic sample without replacement, in a reproducible order.

    Returns:
        A DataFrame with `rows` rows, ordered by the original row index.

    Raises:
        ValueError: If the frame has fewer than `rows` rows.

    """
    if frame.height < rows:
        message = f"only {frame.height} matching documents, need {rows}"
        raise ValueError(message)
    return frame.with_row_index("row").sample(n=rows, seed=seed, shuffle=True, with_replacement=False).sort("row")


def write_jsonl(path: Path, texts: list[str]) -> None:
    """Write one `{"text": ...}` JSON object per line, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for text in texts:
            out.write(json.dumps({"text": text}, ensure_ascii=False))
            out.write("\n")
    path_info = f"{path}: {len(texts)} documents, {path.stat().st_size / 1e6:.1f} MB"
    print(path_info)


def main() -> None:
    """Parse arguments and write the mixed, short and long benchmark corpora."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/7.0.0/train.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("target/bench-corpus"))
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--short-max", type=int, default=500)
    parser.add_argument("--long-min", type=int, default=3000)
    parser.add_argument("--long-max", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    frame = pl.read_parquet(args.input, columns=["text"]).with_columns(pl.col("text").str.len_chars().alias("chars"))
    mixed = sample(frame, args.rows, args.seed)
    short = sample(frame.filter(pl.col("chars") <= args.short_max), args.rows, args.seed + 1)
    long = sample(
        frame.filter((pl.col("chars") >= args.long_min) & (pl.col("chars") <= args.long_max)), args.rows, args.seed + 2
    )
    for name, part in [("mixed", mixed), ("short", short), ("long", long)]:
        write_jsonl(args.out_dir / f"{name}.jsonl", part["text"].to_list())


if __name__ == "__main__":
    main()
