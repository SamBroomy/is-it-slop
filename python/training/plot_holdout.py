# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=2.0",
#   "polars>=1.0",
#   "scikit-learn>=1.5",
# ]
# ///
"""Render the 6-panel held-out evaluation summary (`assets/holdout.png`).

Reads either a pre-scored parquet (`--scores`, columns `dataset`, `label`, `ai_prob`,
`classification`) or scores a curated `holdout.parquet` directly with `is_it_slop` (`--holdout`).
`--scores` runs standalone with `uv run --script`; `--holdout` requires `--with is-it-slop`
(or `uv run` in the workspace where `is_it_slop` is installed).
"""

from __future__ import annotations

import argparse
import json
import operator
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score, roc_curve

DEFAULT_CALIBRATION = Path("crates/is-it-slop-model/model/calibration.json")
BLUE = "#4f7df3"
BLUE_STRONG = "#2563eb"
ORANGE = "#e66126"
SLATE = "#64748b"


def score_holdout(holdout_path: Path, save_scores: Path | None) -> tuple[pl.DataFrame, float, float]:
    """Score a curated holdout parquet with the compiled Rust/Burn `is_it_slop` package.

    Returns:
        A tuple of `(scores_df, doc_human_threshold, doc_ai_threshold)`.

    """
    import is_it_slop  # ruff: ignore[import-outside-top-level]

    df = pl.read_parquet(holdout_path)
    results = is_it_slop.analyze_batch(df["text"].to_list())
    scores = pl.DataFrame({
        "dataset": df["dataset"].cast(pl.String),
        "label": df["label"].cast(pl.Int32),
        "ai_prob": [r.ai_probability for r in results],
        "classification": [str(r.classification) for r in results],
    })
    if save_scores is not None:
        save_scores.parent.mkdir(parents=True, exist_ok=True)
        scores.write_parquet(save_scores)
    return scores, float(is_it_slop.DOC_HUMAN_THRESHOLD), float(is_it_slop.DOC_AI_THRESHOLD)


def load_thresholds(calibration_path: Path, human_thr: float | None, ai_thr: float | None) -> tuple[float, float]:
    """Resolve document cut-offs from explicit flags or `calibration.json`.

    Returns:
        A tuple of `(doc_human_threshold, doc_ai_threshold)`.

    """
    if human_thr is not None and ai_thr is not None:
        return human_thr, ai_thr
    cal = json.loads(calibration_path.read_text(encoding="utf-8"))
    return (
        float(cal["doc_human_threshold"]) if human_thr is None else human_thr,
        float(cal["doc_ai_threshold"]) if ai_thr is None else ai_thr,
    )


def render(df: pl.DataFrame, hu_thr: float, ai_thr: float, out_path: Path) -> dict[str, object]:
    """Render the 6-panel held-out figure and return the summary metrics dict.

    Returns:
        Summary dictionary with AUC, decile ECE, TPR at 1% FPR, verdict matrix, and per-source scores.

    """
    y = df["label"].to_numpy()
    p = df["ai_prob"].to_numpy()
    cls = df["classification"].to_numpy()
    datasets = df["dataset"].to_numpy()

    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    idx_1pct = max(0, min(int(np.searchsorted(fpr, 0.01, side="right") - 1), len(tpr) - 1))
    tpr_at_1pct = float(tpr[idx_1pct])
    fpr_at_1pct = float(fpr[idx_1pct])

    order = np.argsort(p)
    bins = np.array_split(order, 10)
    decile_x = np.array([p[b].mean() for b in bins])
    decile_y = np.array([y[b].mean() for b in bins])
    ece = float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins) / len(y))

    mat = np.zeros((2, 4), dtype=float)
    for row_i, lbl in enumerate((0, 1)):
        mask = y == lbl
        c = cls[mask]
        n = float(mask.sum())
        mat[row_i, 0] = 100.0 * np.sum(c == "human") / n
        mat[row_i, 1] = 100.0 * np.sum(c == "uncertain") / n
        mat[row_i, 2] = 100.0 * np.sum(c == "mixed") / n
        mat[row_i, 3] = 100.0 * np.sum(c == "ai") / n

    source_rows: list[tuple[str, int, float, str]] = []
    for ds in sorted(set(datasets)):
        m = datasets == ds
        ys, ps = y[m], p[m]
        n = int(m.sum())
        if len(np.unique(ys)) == 2:
            val = float(roc_auc_score(ys, ps))
            kind = "auc"
        else:
            val = float(np.mean((ps >= 0.5).astype(int) == int(ys[0])))
            kind = "acc"
        source_rows.append((str(ds), n, val, kind))
    source_rows.sort(key=operator.itemgetter(2))

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="white")
    fig.suptitle(
        f"Held-out documents the model never saw ({len(y):,} documents, {int(y.sum()):,} AI)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0, 0]
    bins_h = np.linspace(0.0, 1.0, 51)
    ax.hist(p[y == 0], bins=bins_h, color=BLUE, alpha=0.85, label="human")
    ax.hist(p[y == 1], bins=bins_h, color=ORANGE, alpha=0.8, label="AI")
    ax.axvline(hu_thr, color=SLATE, linestyle="--", linewidth=1.4)
    ax.axvline(ai_thr, color=SLATE, linestyle="--", linewidth=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("calibrated AI probability")
    ax.set_ylabel("documents (log)")
    ax.set_title("Score distribution\n(dashed: Human / Uncertain / AI cut-offs)")
    ax.legend(loc="upper center")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[0, 1]
    ax.plot(fpr, tpr, color=ORANGE, linewidth=2.2)
    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle=":", linewidth=1.5)
    ax.plot(fpr_at_1pct, tpr_at_1pct, "o", color="black", markersize=6.5, zorder=5)
    ax.text(0.25, 0.58, f"1% false positives:\n{tpr_at_1pct:.0%} of AI caught", fontsize=10, va="center")
    ax.set_xlabel("false positive rate (human flagged as AI)")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"ROC, AUC {auc:.3f}")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[0, 2]
    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle=":", linewidth=1.5)
    ax.plot(decile_x, decile_y, "-o", color=ORANGE, linewidth=1.8, markersize=5.5)
    ax.set_xlabel("mean predicted probability (deciles)")
    ax.set_ylabel("fraction actually AI")
    ax.set_title("Calibration")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1, 0]
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Human", "Uncertain", "Mixed", "AI"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["human text", "AI text"])
    ax.set_title("What the verdict says")
    for r in range(2):
        for c_i in range(4):
            v = mat[r, c_i]
            ax.text(c_i, r, f"{v:.1f}%", ha="center", va="center", fontsize=11, color="white" if v > 50 else "black")
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = axes[1, 1]
    thrs = np.linspace(0.02, 0.98, 97)
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    for t in thrs:
        pred = p >= t
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        fn = float(np.sum((~pred) & (y == 1)))
        pr = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
        precs.append(pr)
        recs.append(rc)
        f1s.append(f1)
    ax.plot(thrs, precs, color=BLUE_STRONG, linewidth=1.8, label="precision")
    ax.plot(thrs, recs, color=ORANGE, linewidth=1.8, label="recall")
    ax.plot(thrs, f1s, color="black", linestyle="--", linewidth=1.6, label="F1")
    ax.set_xlabel("decision threshold")
    ax.set_title("Precision and recall against the threshold")
    ax.legend(loc="lower center")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.65, 1.01)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1, 2]
    y_pos = np.arange(len(source_rows))
    vals = [val for _, _, val, _ in source_rows]
    ax.barh(y_pos, vals, color=[ORANGE if kind == "auc" else BLUE_STRONG for _, _, _, kind in source_rows], height=0.76)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{ds} ({n:,})" for ds, n, _, _ in source_rows], fontsize=8.5)
    ax.set_xlim(max(0.75, round(min(vals) - 0.05, 2)), 1.005)
    ax.set_title("Per held-out source (orange: AUC, blue: accuracy)", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=(0.0, 0.0, 0.99, 0.93), w_pad=2.5, h_pad=2.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    return {
        "n_docs": len(y),
        "n_ai": int(y.sum()),
        "auc": round(auc, 5),
        "ece": round(ece, 5),
        "tpr_at_1pct_fpr": round(tpr_at_1pct, 5),
        "verdict_matrix_pct": {
            "human_text": [round(float(x), 2) for x in mat[0]],
            "ai_text": [round(float(x), 2) for x in mat[1]],
        },
        "sources": [
            {"dataset": ds, "n": n, "score": round(val, 5), "metric": kind}
            for ds, n, val, kind in reversed(source_rows)
        ],
    }


def main() -> None:
    """Parse CLI arguments, score or load holdout predictions, and render `assets/holdout.png`."""
    parser = argparse.ArgumentParser(description="Render the 6-panel held-out evaluation figure.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores", type=Path, help="Pre-scored parquet with dataset, label, ai_prob, classification")
    src.add_argument("--holdout", type=Path, help="Curated holdout.parquet to score with is_it_slop.analyze_batch")
    parser.add_argument("--save-scores", type=Path, help="Optional parquet path to save scored rows from --holdout")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION, help="Path to calibration.json")
    parser.add_argument("--human-threshold", type=float, help="Override doc_human_threshold")
    parser.add_argument("--ai-threshold", type=float, help="Override doc_ai_threshold")
    parser.add_argument("--out", type=Path, default=Path("assets/holdout.png"), help="Output PNG path")
    args = parser.parse_args()

    if args.holdout is not None:
        df, hu_thr, ai_thr = score_holdout(args.holdout, args.save_scores)
        if args.human_threshold is not None:
            hu_thr = args.human_threshold
        if args.ai_threshold is not None:
            ai_thr = args.ai_threshold
    else:
        df = pl.read_parquet(args.scores)
        hu_thr, ai_thr = load_thresholds(args.calibration, args.human_threshold, args.ai_threshold)

    summary = render(df, hu_thr, ai_thr, args.out)
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
