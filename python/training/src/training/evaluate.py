"""Evaluation: calibration helpers, the nine-benchmark holdout breakdown and the hybrid splice suite."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

if TYPE_CHECKING:
    import polars as pl

    from .model import ConvLex


SMOOTH_WINDOW = 15
"""Tokens each per-token probability is averaged over before it is cut into shares."""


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
    return_pos: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None]]:
    """Full-doc evaluation returning doc_logits, pos_mean_logits, chunk_std, doc_lengths, and optionally per-doc pos logits."""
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
    pos_list: list[np.ndarray | None] = [None] * n_docs if return_pos else []

    with torch.no_grad():
        b_start = 0
        while b_start < n_docs:
            # Cap total chunks per eval batch to <= 1024 so 32-chunk docs never OOM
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
                doc_l, ch_l, _, pos_l, cm = model(t_ids)
            doc_np = doc_l.float().cpu().numpy()
            ch_np = ch_l.float().cpu().numpy()
            cm_np = cm.cpu().numpy()
            pos_np = pos_l.float().cpu().numpy().reshape(bsz, max_c * chunk_size)
            for row, doc in enumerate(batch_idx):
                cn = int(copy_ns[row])
                out_doc[doc] = doc_np[row]
                if cn > 0:
                    p_slice = pos_np[row, :cn]
                    out_pos_mean[doc] = float(p_slice.mean())
                    if return_pos:
                        pos_list[doc] = p_slice.copy()
                else:
                    out_pos_mean[doc] = doc_np[row]
                    if return_pos:
                        pos_list[doc] = np.empty(0, dtype=np.float32)
                real_ch = ch_np[row, cm_np[row]]
                out_chunk_std[doc] = float(real_ch.std()) if len(real_ch) > 1 else 0.0
    return out_doc, out_pos_mean, out_chunk_std, pos_list


def smooth_1d(arr: np.ndarray, win: int = SMOOTH_WINDOW) -> np.ndarray:
    """Return the centered moving average of `arr`, repeating the edge value past the ends."""
    if len(arr) <= 1 or win <= 1:
        return arr
    k = min(win, len(arr))
    if k % 2 == 0:
        k = max(1, k - 1)
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    cs = np.cumsum(np.insert(padded, 0, 0.0))
    return (cs[k:] - cs[:-k]) / k


def eval_hybrid_suite(
    model: ConvLex,
    syn_ids: np.ndarray,
    syn_off: np.ndarray,
    lbl_seqs: list[np.ndarray],
    kinds: np.ndarray,
    chunk_size: int,
    pad_id: int,
    device: torch.device,
    temp_pos: float = 1.0,
) -> dict[str, float]:
    """Return token-level, span and share metrics of the model on the synthetic hybrid suite."""
    _, _, ch_std, pos_list = eval_docs_span(model, syn_ids, syn_off, chunk_size, pad_id, device, return_pos=True)
    # 1) Token-level AUC on cross-spliced documents (raw and 15-token smoothed)
    all_y, all_raw, all_sm = [], [], []
    true_fracs, pred_fracs = [], []
    # Calibrate lo_thr / hi_thr on pure_hu & pure_ai smoothly? Report fixed 0.30/0.70 AND calibrated @5% FP
    pure_hu_sm, pure_ai_sm, same_hu_sm = [], [], []

    for i in range(len(kinds)):
        p_logits = pos_list[i]
        if p_logits is None or len(p_logits) == 0:
            continue
        y_seq = lbl_seqs[i][: len(p_logits)]
        p_prob = sigmoid(p_logits / temp_pos)
        p_sm = smooth_1d(p_prob)
        true_fracs.append(float(y_seq.mean()))
        pred_fracs.append(float(p_prob.mean()))
        if kinds[i] == "cross":
            all_y.append(y_seq)
            all_raw.append(p_logits)
            all_sm.append(p_sm)
        elif kinds[i] == "pure_hu":
            pure_hu_sm.append(p_sm)
        elif kinds[i] == "pure_ai":
            pure_ai_sm.append(p_sm)
        elif kinds[i] == "same_hu":
            same_hu_sm.append(p_sm)

    y_cat = np.concatenate(all_y)
    raw_cat = np.concatenate(all_raw)
    sm_cat = np.concatenate(all_sm)
    tok_auc_raw = float(roc_auc_score(y_cat, raw_cat))
    tok_auc_sm = float(roc_auc_score(y_cat, sm_cat))
    # Span F1 at 0.5 on smoothed probabilities
    pred_bin = sm_cat >= 0.5
    tp = float((pred_bin & (y_cat >= 0.5)).sum())
    fp = float((pred_bin & (y_cat < 0.5)).sum())
    fn = float(((~pred_bin) & (y_cat >= 0.5)).sum())
    span_f1 = 2 * tp / max(1.0, 2 * tp + fp + fn)
    span_iou = tp / max(1.0, tp + fp + fn)

    tf = np.array(true_fracs)
    pf = np.array(pred_fracs)
    frac_mae_all = float(np.mean(np.abs(pf - tf)))
    cross_mask = kinds == "cross"
    frac_mae_cross = float(np.mean(np.abs(pf[cross_mask] - tf[cross_mask])))
    frac_corr = float(np.corrcoef(tf, pf)[0, 1])

    # Three-way share calibration (hi_thr / lo_thr at 0.70 / 0.30)
    hu_cat = np.concatenate(pure_hu_sm)
    ai_cat = np.concatenate(pure_ai_sm)
    sh_cat = np.concatenate(same_hu_sm)
    hi_thr = float(np.quantile(hu_cat, 0.95))  # <=5% false AI hotspot share on pure human
    lo_thr = float(np.quantile(ai_cat, 0.05))  # <=5% false human hotspot share on pure AI
    # Report using standard 0.70 / 0.30 and calibrated thresholds
    return {
        "hybrid_tok_auc_raw": round(tok_auc_raw, 4),
        "hybrid_tok_auc_sm15": round(tok_auc_sm, 4),
        "hybrid_span_f1": round(span_f1, 4),
        "hybrid_span_iou": round(span_iou, 4),
        "hybrid_frac_mae_all": round(frac_mae_all, 4),
        "hybrid_frac_mae_cross": round(frac_mae_cross, 4),
        "hybrid_frac_corr": round(frac_corr, 4),
        "pure_hu_ai_share_0.7": round(float((hu_cat >= 0.70).mean()), 4),
        "same_hu_ai_share_0.7": round(float((sh_cat >= 0.70).mean()), 4),
        "pure_ai_ai_share_0.7": round(float((ai_cat >= 0.70).mean()), 4),
        "pure_hu_hu_share_0.3": round(float((hu_cat <= 0.30).mean()), 4),
        "pure_ai_hu_share_0.3": round(float((ai_cat <= 0.30).mean()), 4),
        "cal_hi_thr_5fp": round(hi_thr, 4),
        "cal_lo_thr_5fp": round(lo_thr, 4),
        "cross_chunk_std_mean": round(float(ch_std[cross_mask].mean()), 4),
        "pure_chunk_std_mean": round(float(ch_std[np.isin(kinds, ["pure_hu", "pure_ai"])].mean()), 4),
    }
