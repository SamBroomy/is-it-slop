"""Evaluation: calibration helpers, 3-state Potts CRF decoding, holdout breakdown and hybrid suite."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional

from training.config import N_BUCKETS

if TYPE_CHECKING:
    import polars as pl

    from training.model import ConvLex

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

MAX_EVAL_CHUNKS = 256
"""Chunks of one document that are scored: `MAX_CHUNKS_PER_DOCUMENT` in `crates/is-it-slop-preprocessing/src/encoder/mod.rs`."""

MAX_CHUNKS_PER_PASS = 1280
"""Chunks scored in one forward pass, which bounds memory now that one document can be 256 chunks."""


@dataclass(frozen=True)
class EvalOutputs:
    """Outputs of full-document evaluation over a tokenized split."""

    doc_logits: np.ndarray
    branch_logits: np.ndarray
    """Shape `[N, 2]`: column 0 is syntactic branch logits, column 1 is lexical branch logits."""
    pos_mean: np.ndarray
    """Mean expected per-token AI share `(0.5 * p_aa + p_ai)` per document."""
    chunk_std: np.ndarray
    """Standard deviation of expected per-chunk AI fraction across chunks of each document."""
    pos_logits: list[np.ndarray]
    """Per-document `[T, 3]` token logits when `return_details=True`, empty otherwise."""
    bucket_logits: list[np.ndarray]
    """Per-document `[C, 15]` chunk bucket logits when `return_details=True`, empty otherwise."""
    mixed_logits: list[np.ndarray]
    """Per-document `[C]` chunk mixed-authorship logits when `return_details=True`, empty otherwise."""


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


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Return the logistic function of `x`, clipped to stay finite."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def softmax_last(x: np.ndarray) -> np.ndarray:
    """Return numerically stable softmax along the last axis."""
    shifted = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=-1, keepdims=True)


def fpr_threshold(labels: np.ndarray, probs: np.ndarray, target_fpr: float = 0.01) -> tuple[float, float]:
    """Return `(threshold, tpr)` at the given human false positive rate."""
    hu = probs[labels == 0]
    ai = probs[labels == 1]
    thr = float(np.quantile(hu, 1.0 - target_fpr, method="higher"))
    tpr = float((ai >= thr).mean())
    return thr, tpr


def ece_score(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Return Expected Calibration Error across `n_bins` equal-width probability bins."""
    n = len(labels)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx, (a, b) in enumerate(itertools.pairwise(edges)):
        m = (probs >= a) & (probs <= b if idx == n_bins - 1 else probs < b)
        if m.any():
            ece += (m.sum() / n) * abs(float(labels[m].mean()) - float(probs[m].mean()))
    return float(ece)


def _lse3(a: float, b: float, c: float) -> float:
    m = max(a, b, c)
    return m + math.log(math.exp(a - m) + math.exp(b - m) + math.exp(c - m))


def build_token_features(pos_logits: np.ndarray, bucket_logits: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Build the 6-feature per-token vector `[tok_log_probs(3), chunk_log_priors(3)]` matching Rust `tokens.rs`."""
    n = len(pos_logits)
    if n == 0:
        return np.empty((0, 6), dtype=np.float64)
    pl = pos_logits.astype(np.float64)
    m = pl.max(axis=-1, keepdims=True)
    pos_log_probs = pl - (m + np.log(np.exp(pl - m).sum(axis=-1, keepdims=True)))
    p_buck = softmax_last(bucket_logits.astype(np.float64))
    chunk_prior = np.log(np.clip(p_buck @ PHI_15X3, 1e-6, 1.0))
    chunk_idx = np.minimum(np.arange(n) // chunk_size, len(chunk_prior) - 1)
    return np.concatenate([pos_log_probs, chunk_prior[chunk_idx]], axis=-1)


def crf_viterbi_and_marginals(
    unary: np.ndarray, mixed_tok: np.ndarray, lam: float, gamma: float, *, need_marginals: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Run 3-state Potts Viterbi and Forward-Backward matching Rust `crates/is-it-slop/src/tokens.rs`.

    Transition penalty for `a != b` at step `t`: `tau_t = min(0.0, -lam + gamma * mixed_tok[t])`.
    """
    n = len(unary)
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty((0, 3), dtype=np.float64)
    u = unary.astype(np.float64)
    u0 = u[:, 0].tolist()
    u1 = u[:, 1].tolist()
    u2 = u[:, 2].tolist()
    taus = np.minimum(0.0, -lam + gamma * mixed_tok.astype(np.float64)).tolist()

    # Fast scalar 3-state Viterbi MAP path.
    bp = np.zeros((n, 3), dtype=np.int8)
    d0, d1, d2 = u0[0], u1[0], u2[0]
    for t in range(1, n):
        tau = taus[t]
        s0, s1, s2 = d0, d1 + tau, d2 + tau
        if s0 >= s1 and s0 >= s2:
            n0, b0 = s0 + u0[t], 0
        elif s1 >= s2:
            n0, b0 = s1 + u0[t], 1
        else:
            n0, b0 = s2 + u0[t], 2

        s0, s1, s2 = d0 + tau, d1, d2 + tau
        if s0 >= s1 and s0 >= s2:
            n1, b1 = s0 + u1[t], 0
        elif s1 >= s2:
            n1, b1 = s1 + u1[t], 1
        else:
            n1, b1 = s2 + u1[t], 2

        s0, s1, s2 = d0 + tau, d1 + tau, d2
        if s0 >= s1 and s0 >= s2:
            n2, b2 = s0 + u2[t], 0
        elif s1 >= s2:
            n2, b2 = s1 + u2[t], 1
        else:
            n2, b2 = s2 + u2[t], 2

        d0, d1, d2 = n0, n1, n2
        bp[t, 0], bp[t, 1], bp[t, 2] = b0, b1, b2

    path = np.empty(n, dtype=np.int8)
    last = 0 if (d0 >= d1 and d0 >= d2) else (1 if d1 >= d2 else 2)
    path[-1] = last
    for t in range(n - 2, -1, -1):
        last = int(bp[t + 1, last])
        path[t] = last

    if not need_marginals:
        return path, np.empty((0, 3), dtype=np.float64)

    # Forward-Backward marginals in log space (scalar math avoids per-token scipy overhead).
    a0 = [0.0] * n
    a1 = [0.0] * n
    a2 = [0.0] * n
    a0[0], a1[0], a2[0] = u0[0], u1[0], u2[0]
    for t in range(1, n):
        tau = taus[t]
        p0, p1, p2 = a0[t - 1], a1[t - 1], a2[t - 1]
        a0[t] = _lse3(p0, p1 + tau, p2 + tau) + u0[t]
        a1[t] = _lse3(p0 + tau, p1, p2 + tau) + u1[t]
        a2[t] = _lse3(p0 + tau, p1 + tau, p2) + u2[t]

    marg = np.empty((n, 3), dtype=np.float64)
    b0, b1, b2 = 0.0, 0.0, 0.0
    for t in range(n - 1, -1, -1):
        l0, l1, l2 = a0[t] + b0, a1[t] + b1, a2[t] + b2
        norm = _lse3(l0, l1, l2)
        marg[t, 0] = math.exp(l0 - norm)
        marg[t, 1] = math.exp(l1 - norm)
        marg[t, 2] = math.exp(l2 - norm)
        if t > 0:
            tau = taus[t]
            x0, x1, x2 = b0 + u0[t], b1 + u1[t], b2 + u2[t]
            b0 = _lse3(x0, x1 + tau, x2 + tau)
            b1 = _lse3(x0 + tau, x1, x2 + tau)
            b2 = _lse3(x0 + tau, x1 + tau, x2)
    return path, marg


_CLOSING_CHARS = frozenset({'"', "'", ")", "]", "\u201d", "\u2019"})
_CLOSING_STRIP = "".join(_CLOSING_CHARS)


def sentence_ranges_from_offsets(text: str, tok_offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Split token indices into sentence ranges matching Rust `crates/is-it-slop/src/tokens.rs`."""
    n = len(tok_offsets)
    if n == 0:
        return []
    ranges: list[tuple[int, int]] = []
    start = 0
    pending_close = False
    for i, (ts, te) in enumerate(tok_offsets):
        seg = text[ts:te]
        next_ch = text[te : te + 1]
        trimmed = seg.rstrip()

        if "\n" in seg:
            pending_close = False
            is_break = True
        elif pending_close and trimmed and all(c in _CLOSING_CHARS for c in trimmed):
            if not next_ch or next_ch.isspace():
                pending_close = False
                is_break = True
            else:
                pending_close = next_ch in _CLOSING_CHARS
                is_break = False
        else:
            pending_close = False
            core = trimmed.rstrip(_CLOSING_STRIP)
            if core and core[-1] in ".!?":
                if not next_ch or next_ch.isspace():
                    is_break = True
                elif next_ch in _CLOSING_CHARS:
                    pending_close = True
                    is_break = False
                else:
                    is_break = False
            else:
                is_break = False

        if is_break:
            ranges.append((start, i + 1))
            start = i + 1
    if start < n:
        ranges.append((start, n))
    return ranges


def snap_path_to_sentences(path: np.ndarray, marg: np.ndarray, sent_ranges: list[tuple[int, int]]) -> np.ndarray:
    """Majority vote per sentence (tie-broken by summed Forward-Backward marginals), matching Rust."""
    out = path.copy()
    for a, b in sent_ranges:
        if b - a <= 1:
            continue
        sub = path[a:b]
        counts = np.bincount(sub, minlength=3)
        max_c = int(counts.max())
        tied = np.where(counts == max_c)[0]
        if len(tied) == 1:
            winner = int(tied[0])
        else:
            m_sum = marg[a:b].sum(axis=0)
            winner = int(tied[int(np.argmax(m_sum[tied]))])
        out[a:b] = winner
    return out


def merge_short_runs(path: np.ndarray, min_run: int = 24) -> np.ndarray:
    """Absorb runs shorter than `min_run` tokens into their longer neighbour, matching Rust."""
    if len(path) == 0 or min_run <= 1:
        return path.copy()
    if len(path) < min_run * 2:
        counts = np.bincount(np.clip(path, 0, 2), minlength=3)
        winner = 0 if (counts[0] >= counts[1] and counts[0] >= counts[2]) else (1 if counts[1] >= counts[2] else 2)
        return np.full(len(path), winner, dtype=np.int8)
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
    max_eval_chunks: int = MAX_EVAL_CHUNKS,
    min_fill: float = 0.10,
    batch_size: int = 256,
    *,
    return_details: bool = False,
) -> EvalOutputs:
    """Full-doc evaluation returning doc/branch logits, mean token AI share, chunk std and optional head tensors."""
    model.eval()
    n_docs = len(offsets) - 1
    lengths = offsets[1:] - offsets[:-1]
    min_tail = min_fill * chunk_size
    n_chunks = np.clip(
        np.maximum(lengths // chunk_size + ((lengths % chunk_size) >= min_tail).astype(np.int64), 1), 1, max_eval_chunks
    )
    order = np.argsort(n_chunks, kind="stable")
    out_doc = np.empty(n_docs, dtype=np.float32)
    out_branch = np.empty((n_docs, 2), dtype=np.float32)
    out_pos_mean = np.empty(n_docs, dtype=np.float32)
    out_chunk_std = np.empty(n_docs, dtype=np.float32)
    pos_list: list[np.ndarray] = [np.empty((0, 3), dtype=np.float32)] * n_docs if return_details else []
    bucket_list: list[np.ndarray] = [np.empty((0, N_BUCKETS), dtype=np.float32)] * n_docs if return_details else []
    mixed_list: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * n_docs if return_details else []
    bucket_centers_t = torch.from_numpy(BUCKET_CENTERS).to(device)

    with torch.no_grad():
        b_start = 0
        while b_start < n_docs:
            first_c = int(n_chunks[order[b_start]])
            step = max(1, min(batch_size, MAX_CHUNKS_PER_PASS // first_c))
            batch_idx = order[b_start : b_start + step]
            max_c = int(n_chunks[batch_idx[-1]])
            while len(batch_idx) > 1 and len(batch_idx) * max_c > MAX_CHUNKS_PER_PASS:
                step = max(1, len(batch_idx) // 2)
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
                doc_l, buck_l, mix_l, branch_l, pos_l, cm = model(t_ids)
            doc_np = doc_l.float().cpu().numpy()
            branch_np = branch_l.float().cpu().numpy()

            # Vectorized GPU per-doc expected token f_AI and chunk std.
            pr_tok = functional.softmax(pos_l.float(), dim=-1)
            tok_fai = 0.5 * pr_tok[..., 1] + pr_tok[..., 2]
            real_f = t_ids.ne(pad_id).float()
            doc_tok_cnt = real_f.sum(dim=(1, 2))
            doc_fai_gpu = torch.where(
                doc_tok_cnt > 0,
                (tok_fai * real_f).sum(dim=(1, 2)) / doc_tok_cnt.clamp(min=1.0),
                torch.sigmoid(doc_l.float()),
            )
            ch_probs = functional.softmax(buck_l.float(), dim=-1) @ bucket_centers_t
            cmf = cm.float()
            ch_cnt = cmf.sum(dim=1)
            ch_mean = (ch_probs * cmf).sum(dim=1) / ch_cnt.clamp(min=1.0)
            ch_var = (((ch_probs - ch_mean.unsqueeze(1)) ** 2) * cmf).sum(dim=1) / ch_cnt.clamp(min=1.0)
            ch_std_gpu = torch.where(ch_cnt > 1.0, torch.sqrt(ch_var.clamp(min=0.0)), torch.zeros_like(ch_cnt))

            pos_mean_np = doc_fai_gpu.cpu().numpy()
            ch_std_np = ch_std_gpu.cpu().numpy()
            out_doc[batch_idx] = doc_np
            out_branch[batch_idx] = branch_np
            out_pos_mean[batch_idx] = pos_mean_np
            out_chunk_std[batch_idx] = ch_std_np

            if return_details:
                buck_np = buck_l.float().cpu().numpy()
                mix_np = mix_l.float().cpu().numpy()
                cm_np = cm.cpu().numpy()
                pos_np = pos_l.float().cpu().numpy().reshape(bsz, max_c * chunk_size, 3)
                for row, doc in enumerate(batch_idx):
                    cn = int(copy_ns[row])
                    pos_list[doc] = pos_np[row, :cn].copy() if cn > 0 else np.empty((0, 3), dtype=np.float32)
                    bucket_list[doc] = buck_np[row, cm_np[row]].copy()
                    mixed_list[doc] = mix_np[row, cm_np[row]].copy()

    return EvalOutputs(
        doc_logits=out_doc,
        branch_logits=out_branch,
        pos_mean=out_pos_mean,
        chunk_std=out_chunk_std,
        pos_logits=pos_list,
        bucket_logits=bucket_list,
        mixed_logits=mixed_list,
    )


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
    ev = eval_docs_span(model, syn_ids, syn_off, chunk_size, pad_id, device, return_details=True)
    all_y, all_raw = [], []
    true_fracs, pred_fracs = [], []
    scored = np.array([len(p) > 0 for p in ev.pos_logits], dtype=np.bool_)

    for i in np.flatnonzero(scored):
        p_logits = ev.pos_logits[i]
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
    cross_mask = kinds[scored] == "cross"
    return {
        "hybrid_tok_auc_raw": round(tok_auc, 4),
        "hybrid_span_f1": round(span_f1, 4),
        "hybrid_span_iou": round(span_iou, 4),
        "hybrid_frac_mae_all": round(float(np.mean(np.abs(pf - tf))), 4),
        "hybrid_frac_mae_cross": round(float(np.mean(np.abs(pf[cross_mask] - tf[cross_mask]))), 4),
        "hybrid_frac_corr": round(float(np.corrcoef(tf, pf)[0, 1]), 4),
        "cross_chunk_std_mean": round(float(ev.chunk_std[kinds == "cross"].mean()), 4),
        "pure_chunk_std_mean": round(float(ev.chunk_std[np.isin(kinds, ["pure_hu", "pure_ai"])].mean()), 4),
    }
