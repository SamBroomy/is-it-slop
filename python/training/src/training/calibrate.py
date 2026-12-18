"""Everything the Rust crate needs besides the weights: the decision contract of a trained model.

Every number is fitted on the validation split and nothing else; the holdout stays a check on the
result. `Calibration` matches the shipped `calibration.json` schema in `crates/is-it-slop-model`:

- `temperature` and `length_temperature_coeff` turn a document logit into a probability:
  `sigmoid(logit / (temperature + length_temperature_coeff / sqrt(max(tokens, 8))))`. They are fitted on
  the validation split plus class-balanced 16-96 token prefixes of its documents, since inputs that short
  at inference are mostly cut-off prose, which the naturally short validation documents do not cover.
- `doc_ai_threshold` is the calibrated probability above which a document reads as `AI`, fitted on
  the validation split at a 1% false positive rate.
- `doc_human_threshold` is the calibrated probability below which a document reads as `Human`,
  fitted on the validation split at a 2% false negative rate.
- `crf_unary_weight` (`3 x 6`) and `crf_unary_bias` (`3`) calibrate the 6-feature per-token vector
  `[pos_3, chunk_prior_3]` into 3-state unary potentials (`human`, `ai_assisted`, `ai`).
- `crf_lambda`, `crf_gamma`, and `crf_min_run` control the pure-Rust 3-state Potts CRF transition
  penalty and minimum run length after sentence-boundary snapping.
- `short_text_warning_tokens` is the length under which calibration is markedly less reliable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from training.data import build_short_crops
from training.evaluate import (
    build_token_features,
    crf_viterbi_and_marginals,
    eval_docs_span,
    fpr_threshold,
    merge_short_runs,
    sigmoid,
    snap_path_to_sentences,
)

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    from training.model import ConvLex

MIN_LENGTH_TOKENS = 8
"""Documents shorter than this are treated as this long when picking their temperature."""

SHORT_TEXT_WARNING_TOKENS = 64
"""Below this many tokens the holdout calibration error is several times higher."""

TARGET_DOC_FPR = 0.01
"""Validation false positive rate used to fit `doc_ai_threshold`."""

TARGET_DOC_FNR = 0.02
"""Validation false negative rate used to fit `doc_human_threshold`."""

SHORT_CROPS_PER_CLASS = 4000
"""Validation prefixes of each class added to the length temperature fit."""

SHORT_CROP_SEED = 16
"""Seed of the validation prefixes; keep it to reproduce a shipped file."""

CRF_MIN_RUN = 24
"""Minimum contiguous token run length kept after CRF decoding and sentence snapping."""

CRF_LAMBDA_GRID = (1.5, 2.5, 4.0, 6.0, 8.0, 12.0)
CRF_GAMMA_GRID = (0.0, 0.5, 1.0, 1.5)


@dataclass(frozen=True)
class Calibration:
    """The shipped `calibration.json`."""

    temperature: float
    length_temperature_coeff: float
    doc_ai_threshold: float
    doc_human_threshold: float
    crf_unary_weight: list[list[float]]
    crf_unary_bias: list[float]
    crf_lambda: float
    crf_gamma: float
    crf_min_run: int = CRF_MIN_RUN
    short_text_warning_tokens: int = SHORT_TEXT_WARNING_TOKENS

    def write(self, path: Path) -> None:
        """Write the calibration as JSON."""
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


def document_temperature(temperature: float, coeff: float, lengths: np.ndarray) -> np.ndarray:
    """Return the temperature of documents of `lengths` tokens; the same formula as the Rust crate."""
    return temperature + coeff / np.sqrt(np.maximum(lengths.astype(np.float64), MIN_LENGTH_TOKENS))


def threshold_at_fpr(labels: np.ndarray, probs: np.ndarray, max_fpr: float = TARGET_DOC_FPR) -> float:
    """Return the calibrated AI probability cutoff whose false positive rate on human docs is `max_fpr`."""
    return fpr_threshold(labels, probs, target_fpr=max_fpr)[0]


def threshold_at_fnr(labels: np.ndarray, probs: np.ndarray, max_fnr: float = TARGET_DOC_FNR) -> float:
    """Return the calibrated Human probability cutoff whose false negative rate on AI docs is `max_fnr`."""
    ai = probs[labels == 1]
    return float(np.quantile(ai, max_fnr, method="lower"))


def fit_length_temperature(labels: np.ndarray, logits: np.ndarray, lengths: np.ndarray) -> tuple[float, float]:
    """Return `(temperature, coeff)` of `T(L) = temperature + coeff / sqrt(max(L, 8))` fitted by NLL."""
    inv_sqrt_len = 1.0 / np.sqrt(np.maximum(lengths.astype(np.float64), MIN_LENGTH_TOKENS))
    z = logits.astype(np.float64)
    y = labels.astype(np.float64)

    def softplus(x: float) -> float:
        return float(np.logaddexp(0.0, x))

    def nll(params: np.ndarray) -> float:
        temp = np.maximum(softplus(params[0]) + softplus(params[1]) * inv_sqrt_len, 0.05)
        scaled = z / temp
        return float(np.mean(np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))))

    fit = minimize(nll, x0=[0.0, 0.0], method="Nelder-Mead")
    return softplus(float(fit.x[0])), softplus(float(fit.x[1]))


def fit_crf_from_outputs(
    pos_list: list[np.ndarray],
    bucket_list: list[np.ndarray],
    mixed_list: list[np.ndarray],
    token_labels: list[np.ndarray],
    kinds: np.ndarray,
    *,
    chunk_size: int = 256,
    sent_ranges: list[list[tuple[int, int]] | None] | None = None,
    lambda_grid: tuple[float, ...] = CRF_LAMBDA_GRID,
    gamma_grid: tuple[float, ...] = CRF_GAMMA_GRID,
) -> tuple[list[list[float]], list[float], float, float]:
    """Fit the 3-state unary linear calibrator and `(lambda, gamma)` from precomputed head outputs."""
    feats, targets = [], []
    docs: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, list[tuple[int, int]] | None]] = []
    for idx, (p, b, m, y_raw, kind) in enumerate(
        zip(pos_list, bucket_list, mixed_list, token_labels, kinds, strict=True)
    ):
        if len(p) == 0:
            continue
        f = build_token_features(p, b, chunk_size=chunk_size)
        # Binary splice labels `{0, 1}` map onto classes `{0=human, 2=ai}`; 3-class labels stay `{0, 1, 2}`.
        y_int = (
            np.where(y_raw[: len(p)] >= 0.5, 2, 0).astype(np.int64)
            if y_raw.dtype.kind == "f"
            else y_raw[: len(p)].astype(np.int64)
        )
        feats.append(f)
        targets.append(y_int)
        m_tok = m[np.minimum(np.arange(len(p)) // chunk_size, len(m) - 1)]
        sr = sent_ranges[idx] if sent_ranges is not None else None
        docs.append((f, m_tok, y_int, str(kind), sr))

    x_all = np.concatenate(feats, axis=0)
    y_all = np.concatenate(targets, axis=0)
    step = max(1, len(x_all) // 250_000)
    clf = LogisticRegression(max_iter=500)
    clf.fit(x_all[::step], y_all[::step])

    # Expand to 3 rows even when the validation splice suite only carries pure classes `{0, 2}`.
    w_full = np.zeros((3, 6), dtype=np.float64)
    b_full = np.full(3, -4.0, dtype=np.float64)
    if len(clf.classes_) == 2:
        c0, c1 = int(clf.classes_[0]), int(clf.classes_[1])
        w_full[c1] = 0.5 * clf.coef_[0]
        w_full[c0] = -0.5 * clf.coef_[0]
        b_full[c1] = 0.5 * float(clf.intercept_[0])
        b_full[c0] = -0.5 * float(clf.intercept_[0])
    else:
        for row, cls in enumerate(clf.classes_):
            w_full[int(cls)] = clf.coef_[row]
            b_full[int(cls)] = float(clf.intercept_[row])

    best_obj = -1e9
    best_lam, best_gam = 4.0, 1.0
    for lam in lambda_grid:
        for gam in gamma_grid:
            tok_ok, tok_n = 0, 0
            pure_sw, pure_n = 0, 0
            for f, m_tok, y_int, kind, sr in docs:
                u = f @ w_full.T + b_full
                path, marg = crf_viterbi_and_marginals(u, m_tok, lam, gam, need_marginals=sr is not None)
                if sr is not None:
                    path = snap_path_to_sentences(path, marg, sr)
                path = merge_short_runs(path, CRF_MIN_RUN)
                tok_ok += int((path == y_int).sum())
                tok_n += len(y_int)
                if kind in {"pure_hu", "pure_ai"}:
                    pure_n += 1
                    if len(np.unique(path)) > 1:
                        pure_sw += 1
            acc = tok_ok / max(1, tok_n)
            sw_rate = pure_sw / max(1, pure_n)
            obj = acc - 0.5 * sw_rate
            if obj > best_obj:
                best_obj = obj
                best_lam, best_gam = lam, gam

    return (
        [[round(float(v), 6) for v in row] for row in w_full],
        [round(float(v), 6) for v in b_full],
        float(best_lam),
        float(best_gam),
    )


def fit_crf_calibration(
    model: ConvLex, hybrid_suite: tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray], device: torch.device
) -> tuple[list[list[float]], list[float], float, float]:
    """Fit the 3-state unary linear calibrator and `(lambda, gamma)` on the validation hybrid splice suite."""
    suite_ids, suite_offsets, token_labels, kinds = hybrid_suite
    ev = eval_docs_span(model, suite_ids, suite_offsets, model.chunk_size, model.pad_id, device, return_details=True)
    return fit_crf_from_outputs(
        ev.pos_logits, ev.bucket_logits, ev.mixed_logits, token_labels, kinds, chunk_size=model.chunk_size
    )


def fit_calibration(
    model: ConvLex,
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    hybrid_suite: tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray],
    device: torch.device,
) -> Calibration:
    """Fit the decision contract of `model` strictly on `validation` and its synthetic splice suite."""
    ids, offsets, labels = validation
    ev = eval_docs_span(model, ids, offsets, model.chunk_size, model.pad_id, device)
    logits = ev.doc_logits

    lengths = offsets[1:] - offsets[:-1]
    crop_ids, crop_offsets, crop_labels = build_short_crops(
        ids, offsets, labels, SHORT_CROPS_PER_CLASS, SHORT_CROP_SEED
    )
    crop_logits = eval_docs_span(model, crop_ids, crop_offsets, model.chunk_size, model.pad_id, device).doc_logits
    temperature, coeff = fit_length_temperature(
        np.concatenate([labels, crop_labels]),
        np.concatenate([logits, crop_logits]),
        np.concatenate([lengths, crop_offsets[1:] - crop_offsets[:-1]]),
    )
    # The thresholds stay fitted on the validation documents as they are.
    probs = sigmoid(logits / document_temperature(temperature, coeff, lengths))
    doc_ai_threshold = threshold_at_fpr(labels, probs)
    doc_human_threshold = threshold_at_fnr(labels, probs)
    unary_w, unary_b, crf_lam, crf_gam = fit_crf_calibration(model, hybrid_suite, device)

    return Calibration(
        temperature=round(temperature, 6),
        length_temperature_coeff=round(coeff, 6),
        doc_ai_threshold=round(doc_ai_threshold, 6),
        doc_human_threshold=round(doc_human_threshold, 6),
        crf_unary_weight=unary_w,
        crf_unary_bias=unary_b,
        crf_lambda=crf_lam,
        crf_gamma=crf_gam,
    )
