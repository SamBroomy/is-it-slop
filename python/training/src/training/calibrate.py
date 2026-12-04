"""Everything the Rust crate needs besides the weights: the decision contract of a trained model.

- `temperature` turns a document logit into a probability: `sigmoid(logit / temperature)`, fitted on
  the validation split by negative log-likelihood.
- `classification_threshold` is the calibrated probability that maximises F1 on the same split.
- `temperature_pos` does the same for the per-token logits, fitted on each document's mean token
  logit against its label.
- `ai_threshold` and `human_threshold` cut the smoothed per-token probabilities into the AI, human
  and neutral shares. They are the 95th percentile of pure-human tokens and the 5th percentile of
  pure-AI tokens on the synthetic hybrid suite, so a pure document gets at most about 5% of its
  tokens in the wrong share.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import precision_recall_curve

from .evaluate import SMOOTH_WINDOW, eval_docs_span, eval_hybrid_suite, fit_temperature, sigmoid

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    from .model import ConvLex


@dataclass(frozen=True)
class Calibration:
    """The shipped `calibration.json`."""

    temperature: float
    classification_threshold: float
    temperature_pos: float
    ai_threshold: float
    human_threshold: float
    smoothing_window: int = SMOOTH_WINDOW

    def write(self, path: Path) -> None:
        """Write the calibration as JSON."""
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


def threshold_at_best_f1(labels: np.ndarray, probs: np.ndarray) -> float:
    """Return the threshold with the highest F1, the first one on ties."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    # The last precision/recall point has no threshold.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def fit_calibration(
    model: ConvLex,
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    hybrid_suite: tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray],
    device: torch.device,
) -> Calibration:
    """Fit the decision contract of `model`.

    `validation` is the validation split's ids, offsets and labels; `hybrid_suite` is the output of
    `data.build_synthetic_hybrid_eval`.
    """
    ids, offsets, labels = validation
    chunk_size, pad_id = model.chunk_size, model.config.pad_id
    logits, pos_mean, _, _ = eval_docs_span(model, ids, offsets, chunk_size, pad_id, device)

    temperature = fit_temperature(labels, logits)
    temperature_pos = fit_temperature(labels, pos_mean)
    threshold = threshold_at_best_f1(labels, sigmoid(logits / temperature))

    suite_ids, suite_offsets, suite_labels, suite_kinds = hybrid_suite
    shares = eval_hybrid_suite(
        model, suite_ids, suite_offsets, suite_labels, suite_kinds, chunk_size, pad_id, device, temp_pos=temperature_pos
    )
    return Calibration(
        temperature=temperature,
        classification_threshold=threshold,
        temperature_pos=temperature_pos,
        ai_threshold=shares["cal_hi_thr_5fp"],
        human_threshold=shares["cal_lo_thr_5fp"],
    )
