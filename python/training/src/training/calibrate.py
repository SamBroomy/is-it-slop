"""Everything the Rust crate needs besides the weights: the decision contract of a trained model.

Every number is fitted on the validation split and nothing else; the holdout stays a check on the
result. `Calibration` holds:

- `temperature` and `length_temperature_coeff` turn a document logit into a probability:
  `sigmoid(logit / (temperature + length_temperature_coeff / sqrt(max(tokens, 8))))`. Short
  documents are noisier, so they get a higher temperature. The pair is fitted by negative
  log-likelihood and then scaled up if needed so that `temperature >= 1`: a distilled student that
  looks under-confident on in-distribution data is over-confident out of distribution, so the
  calibration never sharpens a long document.
- `doc_ai_threshold` is the calibrated probability above which a document reads as `AI`, fitted on
  the validation split at a 1% false positive rate.
- `doc_human_threshold` is the calibrated probability below which a document reads as `Human`,
  fitted on the validation split at a 2% false negative rate. Documents between the two thresholds
  without strong mixed-authorship evidence read as `Uncertain`.
- `temperature_chunk` does the same for the chunk logits, clamped to `>= 1`.
- `temperature_pos` does the same for the per-token logits, fitted on the 15-token smoothed
  logits of the synthetic splice suite against the per-token source labels.
- `token_ai_threshold` and `token_human_threshold` cut the smoothed per-token probabilities into
  the AI, human and neutral shares. They are the 95th percentile of pure-human tokens and the 5th
  percentile of pure-AI tokens on the same suite, so a pure document gets at most about 5% of its
  tokens in the wrong share.
- `short_text_warning_tokens` is the length under which the calibration is markedly worse.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.optimize import minimize

from .evaluate import SMOOTH_WINDOW, eval_docs_span, eval_hybrid_suite, fit_temperature, sigmoid, smooth_1d

if TYPE_CHECKING:
    from pathlib import Path

    from .model import ConvLex

MIN_LENGTH_TOKENS = 8
"""Documents shorter than this are treated as this long when picking their temperature."""

SHORT_TEXT_WARNING_TOKENS = 64
"""Below this many tokens the holdout calibration error is several times higher."""

TARGET_DOC_FPR = 0.01
"""Validation false positive rate used to fit `doc_ai_threshold`."""

TARGET_DOC_FNR = 0.02
"""Validation false negative rate used to fit `doc_human_threshold`."""

MAX_CHUNK_FIT_CHUNKS = 8
"""Chunks per document read when fitting `temperature_chunk`; more would not fit 256 documents on a GPU."""

CHUNK_SAMPLE_DOCS = 30_000
"""Validation documents whose chunks fit `temperature_chunk`."""

TOKEN_SAMPLE = 200_000
"""Smoothed token logits the per-token temperature is fitted on."""


@dataclass(frozen=True)
class Calibration:
    """The shipped `calibration.json`."""

    temperature: float
    length_temperature_coeff: float
    doc_ai_threshold: float
    doc_human_threshold: float
    temperature_chunk: float
    temperature_pos: float
    token_ai_threshold: float
    token_human_threshold: float
    smoothing_window: int = SMOOTH_WINDOW
    short_text_warning_tokens: int = SHORT_TEXT_WARNING_TOKENS

    def write(self, path: Path) -> None:
        """Write the calibration as JSON."""
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


def document_temperature(temperature: float, coeff: float, lengths: np.ndarray) -> np.ndarray:
    """Return the temperature of documents of `lengths` tokens; the same formula as the Rust crate."""
    return temperature + coeff / np.sqrt(np.maximum(lengths.astype(np.float64), MIN_LENGTH_TOKENS))


def threshold_at_fpr(labels: np.ndarray, probs: np.ndarray, max_fpr: float = TARGET_DOC_FPR) -> float:
    """Return the calibrated AI probability cutoff whose false positive rate on human docs is `max_fpr`."""
    human = probs[labels == 0]
    return float(np.quantile(human, 1.0 - max_fpr))


def threshold_at_fnr(labels: np.ndarray, probs: np.ndarray, max_fnr: float = TARGET_DOC_FNR) -> float:
    """Return the calibrated Human probability cutoff whose false negative rate on AI docs is `max_fnr`."""
    ai = probs[labels == 1]
    return float(np.quantile(ai, max_fnr))


def fit_length_temperature(labels: np.ndarray, logits: np.ndarray, lengths: np.ndarray) -> tuple[float, float]:
    """Return `(temperature, coeff)` of `T(L) = temperature + coeff / sqrt(max(L, 8))`, never sharpening.

    Fits both by NLL, then scales them by `max(1, 1 / temperature)` so the long-document
    temperature is at least 1 while the fitted ratio between short and long documents is kept.
    """
    inv_sqrt_len = 1.0 / np.sqrt(np.maximum(lengths.astype(np.float64), MIN_LENGTH_TOKENS))
    z = logits.astype(np.float64)
    y = labels.astype(np.float64)

    def softplus(x: float) -> float:
        return float(np.log1p(np.exp(x)))

    def nll(params: np.ndarray) -> float:
        temp = np.maximum(softplus(params[0]) + softplus(params[1]) * inv_sqrt_len, 0.05)
        scaled = z / temp
        return float(np.mean(np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))))

    fit = minimize(nll, x0=[0.0, -2.0], method="Nelder-Mead")
    temperature, coeff = softplus(fit.x[0]), softplus(fit.x[1])
    scale = max(1.0, 1.0 / temperature)
    return temperature * scale, coeff * scale


def chunk_logits_and_labels(
    model: ConvLex,
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    max_docs: int = CHUNK_SAMPLE_DOCS,
    batch_size: int = 256,
    min_fill: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the logit of every real chunk of a sample of validation documents and its document's label."""
    ids, offsets, labels = validation
    chunk_size, pad_id = model.chunk_size, model.pad_id
    rng = np.random.default_rng(77)
    pick = np.sort(rng.choice(len(labels), size=min(max_docs, len(labels)), replace=False))
    out_logits, out_labels = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(pick), batch_size):
            batch = pick[start : start + batch_size]
            lengths = offsets[batch + 1] - offsets[batch]
            n_chunks = np.clip(
                np.maximum(lengths // chunk_size + ((lengths % chunk_size) >= min_fill * chunk_size), 1),
                1,
                MAX_CHUNK_FIT_CHUNKS,
            )
            grid = np.full((len(batch), int(n_chunks.max()) * chunk_size), pad_id, dtype=np.int32)
            for row, doc in enumerate(batch):
                first = int(offsets[doc])
                take = min(int(lengths[row]), int(n_chunks[row]) * chunk_size)
                grid[row, :take] = ids[first : first + take]
            t_ids = torch.from_numpy(grid.reshape(len(batch), -1, chunk_size)).to(device).long()
            with torch.autocast(device.type, dtype=torch.bfloat16):
                _, chunk_logits, _, _, chunk_mask = model(t_ids)
            chunk_logits, chunk_mask = chunk_logits.float().cpu().numpy(), chunk_mask.cpu().numpy()
            for row, doc in enumerate(batch):
                real = chunk_logits[row, chunk_mask[row]]
                out_logits.append(real)
                out_labels.append(np.full(len(real), float(labels[doc]), dtype=np.float32))
    return np.concatenate(out_logits), np.concatenate(out_labels)


def fit_token_temperature(
    model: ConvLex, hybrid_suite: tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray], device: torch.device
) -> float:
    """Return the temperature of the per-token logits, fitted on their smoothed values over the splice suite."""
    suite_ids, suite_offsets, token_labels, _ = hybrid_suite
    _, _, _, token_logits = eval_docs_span(
        model, suite_ids, suite_offsets, model.chunk_size, model.pad_id, device, return_pos=True
    )
    smoothed, labels = [], []
    for logits, per_token in zip(token_logits, token_labels, strict=True):
        if logits is not None and len(logits) > 0:
            smoothed.append(smooth_1d(logits))
            labels.append(per_token[: len(logits)])
    smoothed, labels = np.concatenate(smoothed), np.concatenate(labels)
    step = max(1, len(smoothed) // TOKEN_SAMPLE)
    return fit_temperature(labels[::step], smoothed[::step])


def fit_calibration(
    model: ConvLex,
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    hybrid_suite: tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray],
    device: torch.device,
) -> Calibration:
    """Fit the decision contract of `model`.

    `validation` is the validation split's ids, offsets and labels; `hybrid_suite` is the output of
    `data.build_synthetic_hybrid_eval` on the validation split, never the holdout.
    """
    ids, offsets, labels = validation
    chunk_size, pad_id = model.chunk_size, model.pad_id
    logits, _, _, _ = eval_docs_span(model, ids, offsets, chunk_size, pad_id, device)

    lengths = offsets[1:] - offsets[:-1]
    temperature, coeff = fit_length_temperature(labels, logits, lengths)
    probs = sigmoid(logits / document_temperature(temperature, coeff, lengths))
    doc_ai_threshold = threshold_at_fpr(labels, probs)
    doc_human_threshold = threshold_at_fnr(labels, probs)

    chunk_logits, chunk_labels = chunk_logits_and_labels(model, validation, device)
    temperature_chunk = max(1.0, fit_temperature(chunk_labels, chunk_logits))

    temperature_pos = fit_token_temperature(model, hybrid_suite, device)
    suite_ids, suite_offsets, suite_labels, suite_kinds = hybrid_suite
    shares = eval_hybrid_suite(
        model, suite_ids, suite_offsets, suite_labels, suite_kinds, chunk_size, pad_id, device, temp_pos=temperature_pos
    )
    return Calibration(
        temperature=temperature,
        length_temperature_coeff=coeff,
        doc_ai_threshold=doc_ai_threshold,
        doc_human_threshold=doc_human_threshold,
        temperature_chunk=temperature_chunk,
        temperature_pos=temperature_pos,
        token_ai_threshold=shares["cal_hi_thr_5fp"],
        token_human_threshold=shares["cal_lo_thr_5fp"],
    )
