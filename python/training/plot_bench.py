# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.9", "seaborn>=0.13"]
# ///
"""Render plots from `bench_matrix` CSV rows with matplotlib and seaborn.

Reads one or more CSV files written by `crates/is-it-slop/benches/matrix.rs` and writes:

- `warm_auto_by_count.png`: default-policy throughput against document count per backend/corpus,
- `warm_batch_<backend>_<corpus>_<count>.png`: throughput against docs per forward (batch knee),
- `warm_count_<backend>_<corpus>.png`: throughput against document count for repeated-count series,
- `cold_first_<backend>.png` and `cold_startup_<backend>.png`: first-call and start-up latency.
"""

from __future__ import annotations

import argparse
import csv
import operator
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

if TYPE_CHECKING:
    from collections.abc import Iterable

MIN_BATCHES = 2
MIN_COUNT_POINTS = 2
PALETTE = "husl"


def number(row: dict[str, str], key: str) -> float | None:
    """Parse an optional positive float cell.

    Returns:
        The parsed value, or `None` when the cell is empty or not numeric.

    """
    value = row.get(key, "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_rows(paths: Iterable[Path]) -> list[dict[str, str]]:
    """Load all CSV rows in input order, skipping blank lines.

    Returns:
        A list of row dictionaries.

    """
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def line_chart(
    path: Path,
    title: str,
    x_label: str,
    y_label: str,
    series: dict[str, list[tuple[float, float]]],
    *,
    log_x: bool = False,
) -> None:
    """Save a line chart PNG with a legend outside the plot."""
    clean = {name: sorted(points) for name, points in series.items() if points}
    if not clean:
        return
    sns.set_theme(style="whitegrid", context="notebook")
    colors = sns.color_palette(PALETTE, n_colors=len(clean))
    fig, ax = plt.subplots(figsize=(11, max(5.0, 0.3 * len(clean) + 3.5)))
    for (name, points), color in zip(clean.items(), colors, strict=True):
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.8, color=color, label=name)
    if log_x:
        ax.set_xscale("log")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.margins(y=0.1)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def warm_plots(rows: list[dict[str, str]], out_dir: Path) -> None:
    """Write warm throughput plots for every backend/corpus grouping in the rows."""
    warm = [row for row in rows if row.get("phase") == "warm"]
    auto_series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in warm:
        count = number(row, "count")
        docs_per_s = number(row, "docs_per_s")
        if count is None or docs_per_s is None:
            continue
        backend = row.get("backend", "?")
        corpus = row.get("corpus", "?")
        batch = row.get("docs_per_forward", "?")
        grouped[backend, corpus].append(row)
        if batch == "auto":
            auto_series[f"{backend}/{corpus}"].append((count, docs_per_s))
    if auto_series:
        line_chart(
            out_dir / "warm_auto_by_count.png",
            "Warm throughput, default policy",
            "documents per call",
            "documents/s",
            auto_series,
            log_x=True,
        )
    for (backend, corpus), items in sorted(grouped.items()):
        explicit = [row for row in items if row.get("docs_per_forward") != "auto"]
        by_count: dict[float, list[dict[str, str]]] = defaultdict(list)
        by_series: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for row in explicit:
            count = number(row, "count")
            batch = number(row, "docs_per_forward")
            docs_per_s = number(row, "docs_per_s")
            if count is None or batch is None or docs_per_s is None:
                continue
            by_count[count].append(row)
            key = f"{batch:g}/{row.get('concurrency', '?')}"
            by_series[key].append((count, docs_per_s))
        candidates = [
            (len({number(row, "docs_per_forward") for row in count_rows}), count, count_rows)
            for count, count_rows in by_count.items()
        ]
        if candidates:
            _, count, count_rows = max(candidates, key=operator.itemgetter(0, 1))
            batches = {number(row, "docs_per_forward") for row in count_rows}
            if len(batches) >= MIN_BATCHES:
                series: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for row in count_rows:
                    batch = number(row, "docs_per_forward")
                    docs_per_s = number(row, "docs_per_s")
                    if batch is None or docs_per_s is None:
                        continue
                    series[row.get("concurrency", "?")].append((batch, docs_per_s))
                line_chart(
                    out_dir / f"warm_batch_{backend}_{corpus}_{int(count)}.png",
                    f"Batch knee: {backend}/{corpus}, {int(count)} documents",
                    "documents per forward pass",
                    "documents/s",
                    series,
                    log_x=True,
                )
        for row in items:
            if row.get("docs_per_forward") == "auto":
                count = number(row, "count")
                docs_per_s = number(row, "docs_per_s")
                if count is not None and docs_per_s is not None:
                    by_series["auto"].append((count, docs_per_s))
        repeated = {
            name: points for name, points in by_series.items() if len({x for x, _ in points}) >= MIN_COUNT_POINTS
        }
        if repeated:
            line_chart(
                out_dir / f"warm_count_{backend}_{corpus}.png",
                f"Throughput against document count: {backend}/{corpus}",
                "documents per call",
                "documents/s",
                repeated,
                log_x=True,
            )


def cold_plots(rows: list[dict[str, str]], out_dir: Path) -> None:
    """Write first-call and start-up latency plots for cold-start rows."""
    cold = [row for row in rows if row.get("phase") == "cold"]
    by_backend: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in cold:
        by_backend[row.get("backend", "?")].append(row)
    for backend, items in sorted(by_backend.items()):
        for metric, label in [("first_ms", "first call"), ("startup_ms", "start-up (first - second)")]:
            series: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for row in items:
                count = number(row, "count")
                value = number(row, metric)
                if count is None or value is None:
                    continue
                key = f"{row.get('corpus', '?')}/{row.get('docs_per_forward', '?')}/{row.get('concurrency', '?')}"
                series[key].append((count, value))
            if series:
                suffix = "first" if metric == "first_ms" else "startup"
                line_chart(
                    out_dir / f"cold_{suffix}_{backend}.png",
                    f"Cold start ({label}): {backend}",
                    "documents per call",
                    "milliseconds",
                    series,
                    log_x=True,
                )


def main() -> None:
    """Parse arguments, read CSVs and write the plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/benchmarks/plots"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.input)
    warm_plots(rows, args.out_dir)
    cold_plots(rows, args.out_dir)
    print(f"wrote plots for {len(rows)} rows to {args.out_dir}")


if __name__ == "__main__":
    main()
