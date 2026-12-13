"""Offline checks of the pieces the Rust crate depends on."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # an optional extra, see the package README

from training.calibrate import Calibration, fit_length_temperature, threshold_at_fnr, threshold_at_fpr  # ruff: ignore[module-import-not-at-top-of-file]
from training.evaluate import (  # ruff: ignore[module-import-not-at-top-of-file]
    PHI_15X3,
    build_token_features,
    crf_viterbi_and_marginals,
    fit_temperature,
    merge_short_runs,
)
from training.model import ConvLex, ModelConfig  # ruff: ignore[module-import-not-at-top-of-file]


def test_fpr_and_fnr_thresholds_match_class_quantiles() -> None:
    labels = np.array([0] * 100 + [1] * 100, dtype=np.float32)
    probs = np.concatenate([np.linspace(0.0, 0.5, 100), np.linspace(0.5, 1.0, 100)])
    assert threshold_at_fpr(labels, probs, max_fpr=0.10) == pytest.approx(0.45, abs=0.01)
    assert threshold_at_fnr(labels, probs, max_fnr=0.10) == pytest.approx(0.55, abs=0.01)


def test_temperature_recovers_a_known_scale() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, 50_000)
    labels = (rng.random(50_000) < 1 / (1 + np.exp(-logits / 2))).astype(np.float64)
    assert fit_temperature(labels, logits) == pytest.approx(2.0, abs=0.1)


def test_length_temperature_recovers_a_known_curve() -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(8, 1000, 100_000)
    logits = rng.normal(0, 4, 100_000)
    true_temperature = 0.7 + 1.5 / np.sqrt(lengths)
    labels = (rng.random(100_000) < 1 / (1 + np.exp(-logits / true_temperature))).astype(np.float64)
    temperature, coeff = fit_length_temperature(labels, logits, lengths)
    assert temperature == pytest.approx(0.7, abs=0.1)
    assert coeff == pytest.approx(1.5, abs=0.4)


def test_crf_and_short_run_merge_match_rust_invariants() -> None:
    np.testing.assert_allclose(PHI_15X3.sum(axis=-1), np.ones(15), atol=1e-6)
    pos = np.zeros((40, 3), dtype=np.float32)
    buckets = np.zeros((1, 15), dtype=np.float32)
    feats = build_token_features(pos, buckets, chunk_size=256)
    assert feats.shape == (40, 6)

    unary = np.tile(np.array([[2.0, -1.0, -1.0]]), (40, 1))
    unary[18:22] = [-1.0, -1.0, 2.0]
    path, marg = crf_viterbi_and_marginals(unary, np.zeros(40), lam=10.0, gamma=1.0)
    assert path.shape == (40,)
    np.testing.assert_allclose(marg.sum(axis=-1), np.ones(40), atol=1e-6)
    assert (path == 0).all()

    glitched = np.array([0] * 30 + [2] * 5 + [0] * 30, dtype=np.int8)
    assert (merge_short_runs(glitched, min_run=24) == 0).all()

    # Negative mixed logit keeps full penalty; large positive mixed logit relaxes penalty down to 0.
    path_relax, _ = crf_viterbi_and_marginals(unary, np.full(40, 20.0), lam=10.0, gamma=1.0)
    assert (path_relax[18:22] == 2).all()


def test_the_default_network_has_the_published_size_and_schema(tmp_path: Path) -> None:
    cfg = ModelConfig()
    model = ConvLex(cfg)
    assert sum(p.numel() for p in model.parameters()) == 4_343_831
    ids = torch.randint(0, 100, (2, 2, 256))
    ids[1, 1:] = cfg.pad_id
    doc, buckets, mixed, branch, pos, mask = model.eval()(ids)
    assert doc.shape == (2,)
    assert buckets.shape == (2, 2, 15)
    assert mixed.shape == (2, 2)
    assert branch.shape == (2, 2)
    assert pos.shape == (2, 2, 256, 3)
    assert mask.tolist() == [[True, True], [True, False]]

    cal = Calibration(
        temperature=0.65,
        length_temperature_coeff=1.09,
        doc_ai_threshold=0.86,
        doc_human_threshold=0.16,
        crf_unary_weight=[[0.0] * 6 for _ in range(3)],
        crf_unary_bias=[0.0, 0.0, 0.0],
        crf_lambda=1.5,
        crf_gamma=0.5,
    )
    out = tmp_path / "calibration.json"
    cal.write(out)
    shipped = json.loads(Path("crates/is-it-slop-model/model/calibration.json").read_text(encoding="utf-8"))
    assert set(json.loads(out.read_text(encoding="utf-8")).keys()) == set(shipped.keys())
