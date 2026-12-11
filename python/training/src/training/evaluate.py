"""Evaluation: calibration helpers, 3-state Potts CRF decoding, holdout breakdown and hybrid suite."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .model import N_BUCKETS

if TYPE_CHECKING:
    import polars as pl

    from .model import ConvLex

BUCKET_CENTERS = np.linspace(0.0, 1.0, N_BUCKETS, dtype=np.float32)
"""Centers of the 15 ordered per-chunk AI-fraction buckets."""

PHI_15X3 = np.stack(
    [
        np.maximum(0.0, 1.0 - 2.0 * BUCKET_CENTERS),
        np.maximum(0.0, 1.0 - 2.0 * np.abs(BUCKET_CENTERS - 0.5)),
        np.maximum(0.0, 2.0 * BUCKET_CENTERS - 1.0),
    ],
    axis=-1,
).astype(np.float64)
"""Triangular projection mapping 15 chunk buckets onto `[human, ai_assisted, ai]`."""


def fit_temperature(labels: np.ndarray, logits: np.ndarray) -> float:
    """Return the temperature minimising the binary NLL of `sigmoid(logit / T)`, by golden-section search."""
    lo, hi = math.log(0.05), math.log(20.0)
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    def nll(t: float) -> float:
        z = logits.astype(np.float64) / t
        y = labels.astype(np.float64)
        return float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))

    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = nll(math.exp(a)), nll(math.exp(b))
    for _ in range(50):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = nll(math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = nll(math.exp(b))
    return math.exp(0.5 * (lo + hi))


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Return the logistic function of `x`, clipped to stay finite."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def softmax_last(x: np.ndarray) -> np.ndarray:
    """Return numerically stable softmax along the last axis."""
    shifted = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=-1, keepdims=True)


def build_token_features(pos_logits: np.ndarray, bucket_logits: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Build the 6-feature per-token vector `[pos_3, chunk_prior_3]` matching Rust `crates/is-it-slop/src/tokens.rs`."""
    n = len(pos_logits)
    if n == 0:
        return np.empty((0, 6), dtype=np.float64)
    p_buck = softmax_last(bucket_logits.astype(np.float64))
    chunk_prior = np.log(np.clip(p_buck @ PHI_15X3, 1e-6, 1.0))
    chunk_idx = np.minimum(np.arange(n) // chunk_size, len(chunk_prior) - 1)
    return np.concatenate([pos_logits.astype(np.float64), chunk_prior[chunk_idx]], axis=-1)


def crf_viterbi_and_marginals(
    unary: np.ndarray, mixed_tok: np.ndarray, lam: float, gamma: float, *, need_marginals: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Run 3-state Potts Viterbi and Forward-Backward matching Rust `crates/is-it-slop/src/tokens.rs`."""
    n = len(unary)
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty((0, 3), dtype=np.float64)
    penalties = lam / (1.0 + gamma * sigmoid(mixed_tok.astype(np.float64)))

    # Viterbi MAP path.
    dp = np.empty((n, 3), dtype=np.float64)
    back = np.empty((n, 3), dtype=np.int8)
    dp[0] = unary[0]
    for t in range(1, n):
        pen = penalties[t]
        for s in range(3):
            scores = dp[t - 1].copy()
            for prev in range(3):
                if prev != s:
                    scores[prev] -= pen
            best = int(np.argmax(scores))
            dp[t, s] = unary[t, s] + scores[best]
            back[t, s] = best
    path = np.empty(n, dtype=np.int8)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]

    if not need_marginals:
        return path, np.empty((0, 3), dtype=np.float64)

    # Forward-Backward marginals in log space.
    alpha = np.empty((n, 3), dtype=np.float64)
    alpha[0] = unary[0]
    for t in range(1, n):
        pen = penalties[t]
        for s in range(3):
            vals = alpha[t - 1] - np.where(np.arange(3) == s, 0.0, pen)
            m = vals.max()
            alpha[t, s] = unary[t, s] + m + math.log(float(np.exp(vals - m).sum()))

    beta = np.zeros((n, 3), dtype=np.float64)
    for t in range(n - 2, -1, -1):
        pen = penalties[t + 1]
        for s in range(3):
            vals = unary[t + 1] + beta[t + 1] - np.where(np.arange(3) == s, 0.0, pen)
            m = vals.max()
            beta[t, s] = m + math.log(float(np.exp(vals - m).sum()))

    log_m = alpha + beta
    log_m -= log_m.max(axis=-1, keepdims=True)
    marg = np.exp(log_m)
    marg /= marg.sum(axis=-1, keepdims=True)
    return path, marg


def merge_short_runs(path: np.ndarray, min_run: int = 24) -> np.ndarray:
    """Absorb runs shorter than `min_run` tokens into their longer neighbour, matching Rust."""
    if len(path) == 0 or min_run <= 1:
        return path.copy()
    runs: list[list[int]] = []
    for s in path.tolist():
        if runs and runs[-1][0] == s:
            runs[-1][1] += 1
        else:
            runs.append([s, 1])

    changed = True
    while changed and len(runs) > 1:
        changed = False
        shortest = min(range(len(runs)), key=lambda i: runs[i][1])
        if runs[shortest][1] >= min_run:
            break
        left = runs[shortest - 1][1] if shortest > 0 else -1
        right = runs[shortest + 1][1] if shortest + 1 < len(runs) else -1
        target = shortest - 1 if left >= right else shortest + 1
        runs[shortest][0] = runs[target][0]
        merged: list[list[int]] = []
        for r in runs:
            if merged and merged[-1][0] == r[0]:
                merged[-1][1] += r[1]
            else:
                merged.append(r)
        runs = merged
        changed = True

    out = np.empty(len(path), dtype=np.int8)
    pos = 0
    for state, length in runs:
        out[pos : pos + length] = state
        pos += length
    return out


def holdout_breakdown(logits: np.ndarray, meta: pl.DataFrame, temp: float = 1.0) -> dict[str, float]:
    """Return the AUC on each benchmark of the holdout and the ESL false-positive rate."""
    y = meta["label"].to_numpy()
    ds = meta["dataset"].to_numpy()
    dom = meta["domain"].to_numpy()
    probs = sigmoid(logits / temp)

    def auc_of(mask: np.ndarray) -> float:
        ym = y[mask]
        return float(roc_auc_score(ym, logits[mask])) if len(np.unique(ym)) == 2 else float("nan")

    ws_m = ds == "wasit-benchmark-2026-09"
    aita_m = np.isin(ds, ["aita-human", "aita-modern-models"])
    gb_m = np.isin(ds, ["ghostbuster-essay", "ghostbuster-reuter", "ghostbuster-wp"])
    esl_m = ws_m & (dom == "human/learner")
    ws_ai_m = ws_m & (y == 1)

    return {
        "holdout_auc": float(roc_auc_score(y, logits)),
        "wasit_auc": auc_of(ws_m),
        "aita_auc": auc_of(aita_m),
        "coai_auc": auc_of(ds == "coai-benchmark"),
        "textsight_auc": auc_of(ds == "textsight-2026"),
        "hvai50k_auc": auc_of(ds == "human-vs-ai-50k"),
        "m4gt_auc": auc_of(ds == "m4gt"),
        "raid_auc": auc_of(ds == "raid"),
        "mage_auc": auc_of(ds == "MAGE"),
        "ghostbuster_auc": auc_of(gb_m),
        "wasit_esl_p_ai": float(probs[esl_m].mean()),
        "wasit_ai_p_ai": float(probs[ws_ai_m].mean()),
    }


def eval_docs_span(
    model: ConvLex,
    ids: np.ndarray,
    offsets: np.ndarray,
    chunk_size: int,
    pad_id: int,
    device: torch.device,
    max_eval_chunks: int = 32,
    min_fill: float = 0.10,
    batch_size: int = 256,
    *,
    return_details: bool = False,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None], list[np.ndarray | None], list[np.ndarray | None]
]:
    """Full-doc evaluation returning doc logits, mean token AI frac, chunk std, and optional per-doc head tensors."""
    model.eval()
    n_docs = len(offsets) - 1
    lengths = offsets[1:] - offsets[:-1]
    min_tail = min_fill * chunk_size
    n_chunks = np.clip(
        np.maximum(lengths // chunk_size + ((lengths % chunk_size) >= min_tail).astype(np.int64), 1), 1, max_eval_chunks
    )
    order = np.argsort(n_chunks, kind="stable")
    out_doc = np.empty(n_docs, dtype=np.float32)
    out_pos_mean = np.empty(n_docs, dtype=np.float32)
    out_chunk_std = np.empty(n_docs, dtype=np.float32)
    pos_list: list[np.ndarray | None] = [None] * n_docs if return_details else []
    bucket_list: list[np.ndarray | None] = [None] * n_docs if return_details else []
    mixed_list: list[np.ndarray | None] = [None] * n_docs if return_details else []

    with torch.no_grad():
        b_start = 0
        while b_start < n_docs:
            first_c = int(n_chunks[order[b_start]])
            step = max(8, min(batch_size, 1024 // max(1, first_c)))
            batch_idx = order[b_start : b_start + step]
            max_c = int(n_chunks[batch_idx[-1]])
            while len(batch_idx) > 8 and len(batch_idx) * max_c > 1280:
                step = max(8, len(batch_idx) // 2)
                batch_idx = order[b_start : b_start + step]
                max_c = int(n_chunks[batch_idx[-1]])
            b_start += len(batch_idx)
            bsz = len(batch_idx)
            grid = np.full((bsz, max_c * chunk_size), pad_id, dtype=np.int32)
            copy_ns = np.empty(bsz, dtype=np.int32)
            for row, doc in enumerate(batch_idx):
                s0, s1 = int(offsets[doc]), int(offsets[doc + 1])
                cn = min(s1 - s0, int(n_chunks[doc]) * chunk_size)
                copy_ns[row] = cn
                if cn > 0:
                    grid[row, :cn] = ids[s0 : s0 + cn]
            t_ids = torch.from_numpy(grid.reshape(bsz, max_c, chunk_size)).to(device, non_blocking=True).long()
            with torch.autocast(device.type, dtype=torch.bfloat16):
                doc_l, buck_l, mix_l, _, pos_l, cm = model(t_ids)
            doc_np = doc_l.float().cpu().numpy()
            buck_np = buck_l.float().cpu().numpy()
            mix_np = mix_l.float().cpu().numpy()
            cm_np = cm.cpu().numpy()
            pos_np = pos_l.float().cpu().numpy().reshape(bsz, max_c * chunk_size, 3)
            for row, doc in enumerate(batch_idx):
                cn = int(copy_ns[row])
                out_doc[doc] = doc_np[row]
                if cn > 0:
                    p_slice = pos_np[row, :cn]
                    p_prob = softmax_last(p_slice)
                    out_pos_mean[doc] = float((0.5 * p_prob[:, 1] + p_prob[:, 2]).mean())
                    if return_details:
                        pos_list[doc] = p_slice.copy()
                else:
                    out_pos_mean[doc] = float(sigmoid(np.array([doc_np[row]]))[0])
                    if return_details:
                        pos_list[doc] = np.empty((0, 3), dtype=np.float32)
                real_b = buck_np[row, cm_np[row]]
                real_m = mix_np[row, cm_np[row]]
                ch_probs = softmax_last(real_b) @ BUCKET_CENTERS
                out_chunk_std[doc] = float(ch_probs.std()) if len(ch_probs) > 1 else 0.0
                if return_details:
                    bucket_list[doc] = real_b.copy()
                    mixed_list[doc] = real_m.copy()
    return out_doc, out_pos_mean, out_chunk_std, pos_list, bucket_list, mixed_list


def eval_hybrid_suite(
    model: ConvLex,
    syn_ids: np.ndarray,
    syn_off: np.ndarray,
    lbl_seqs: list[np.ndarray],
    kinds: np.ndarray,
    chunk_size: int,
    pad_id: int,
    device: torch.device,
) -> dict[str, float]:
    """Return token-level, span and fraction metrics of the 3-class token head on the synthetic hybrid suite."""
    _, _, ch_std, pos_list, _, _ = eval_docs_span(
        model, syn_ids, syn_off, chunk_size, pad_id, device, return_details=True
    )
    all_y, all_raw = [], []
    true_fracs, pred_fracs = [], []

    for i in range(len(kinds)):
        p_logits = pos_list[i]
        if p_logits is None or len(p_logits) == 0:
            continue
        y_seq = lbl_seqs[i][: len(p_logits)]
        p_cls = softmax_last(p_logits)
        p_ai = 0.5 * p_cls[:, 1] + p_cls[:, 2]
        true_fracs.append(float(y_seq.mean()))
        pred_fracs.append(float(p_ai.mean()))
        if kinds[i] == "cross":
            all_y.append(y_seq)
            all_raw.append(p_ai)

    y_cat = np.concatenate(all_y)
    raw_cat = np.concatenate(all_raw)
    tok_auc = float(roc_auc_score(y_cat, raw_cat))
    pred_bin = raw_cat >= 0.5
    tp = float((pred_bin & (y_cat >= 0.5)).sum())
    fp = float((pred_bin & (y_cat < 0.5)).sum())
    fn = float(((~pred_bin) & (y_cat >= 0.5)).sum())
    span_f1 = 2 * tp / max(1.0, 2 * tp + fp + fn)
    span_iou = tp / max(1.0, tp + fp + fn)

    tf = np.array(true_fracs)
    pf = np.array(pred_fracs)
    cross_mask = kinds == "cross"
    return {
        "hybrid_tok_auc_raw": round(tok_auc, 4),
        "hybrid_span_f1": round(span_f1, 4),
        "hybrid_span_iou": round(span_iou, 4),
        "hybrid_frac_mae_all": round(float(np.mean(np.abs(pf - tf))), 4),
        "hybrid_frac_mae_cross": round(float(np.mean(np.abs(pf[cross_mask] - tf[cross_mask]))), 4),
        "hybrid_frac_corr": round(float(np.corrcoef(tf, pf)[0, 1]), 4),
        "cross_chunk_std_mean": round(float(ch_std[cross_mask].mean()), 4),
        "pure_chunk_std_mean": round(float(ch_std[np.isin(kinds, ["pure_hu", "pure_ai"])].mean()), 4),
    }
