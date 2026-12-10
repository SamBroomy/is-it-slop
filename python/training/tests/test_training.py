"""Offline checks of the pieces the Rust crate depends on."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # an optional extra, see the package README

from training.calibrate import fit_length_temperature, threshold_at_fnr, threshold_at_fpr  # ruff: ignore[module-import-not-at-top-of-file]
from training.evaluate import fit_temperature, smooth_1d  # ruff: ignore[module-import-not-at-top-of-file]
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


def test_length_temperature_recovers_a_known_curve_and_never_sharpens() -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(8, 1000, 100_000)
    logits = rng.normal(0, 4, 100_000)
    true_temperature = 1.2 + 2.0 / np.sqrt(lengths)
    labels = (rng.random(100_000) < 1 / (1 + np.exp(-logits / true_temperature))).astype(np.float64)
    temperature, coeff = fit_length_temperature(labels, logits, lengths)
    assert temperature == pytest.approx(1.2, abs=0.1)
    assert coeff == pytest.approx(2.0, abs=0.4)

    # Labels that make the logits under-confident would fit a temperature below 1; it is lifted to 1.
    sharp = (rng.random(100_000) < 1 / (1 + np.exp(-logits / 0.7))).astype(np.float64)
    temperature, coeff = fit_length_temperature(sharp, logits, lengths)
    assert temperature >= 1.0 - 1e-9
    assert coeff >= 0.0


def test_smoothing_matches_the_rust_pipeline() -> None:
    """The cases of `smoothing_averages_with_edge_padding` in `pipeline/tokens.rs`."""
    np.testing.assert_allclose(smooth_1d(np.array([0, 0, 3, 0, 0.0]), 3), [0, 1, 1, 1, 0])
    np.testing.assert_allclose(smooth_1d(np.array([1, 0, 0.0]), 3), [2 / 3, 1 / 3, 0])
    np.testing.assert_allclose(smooth_1d(np.array([0.1, 0.9]), 15), [0.1, 0.9])


def test_the_default_network_has_the_published_size() -> None:
    model = ConvLex(ModelConfig())
    assert sum(p.numel() for p in model.parameters()) == 2_961_926
    ids = torch.randint(0, 100, (2, 2, 256))
    ids[1, 1:] = ModelConfig().pad_id
    doc, chunk, _, pos, mask = model.eval()(ids)
    assert doc.shape == (2,)
    assert chunk.shape == (2, 2)
    assert pos.shape == (2, 2, 256)
    assert mask.tolist() == [[True, True], [True, False]]
