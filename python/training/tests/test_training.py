"""Offline checks of the pieces the Rust crate depends on."""

import json
lazy from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # the cpu or cu135 extra, see the package README

from training.calibrate import (  # ruff: ignore[module-import-not-at-top-of-file]
    Calibration,
    fit_calibration,
    fit_crf_from_outputs,
    fit_length_temperature,
    threshold_at_fnr,
    threshold_at_fpr,
)
from training.config import ModelConfig  # ruff: ignore[module-import-not-at-top-of-file]
from training.data import (  # ruff: ignore[module-import-not-at-top-of-file]
    SHORT_CROP_TOKENS,
    PackedSpanCollate,
    SpanCutMixTrainDataset,
    build_short_crops,
    short_crop_pools,
)
from training.evaluate import (  # ruff: ignore[module-import-not-at-top-of-file]
    PHI_15X3,
    build_token_features,
    crf_viterbi_and_marginals,
    eval_docs_span,
    fit_temperature,
    merge_short_runs,
    sentence_ranges_from_offsets,
    snap_path_to_sentences,
)
from training.model import ConvLex  # ruff: ignore[module-import-not-at-top-of-file]
from training.paths import REPO  # ruff: ignore[module-import-not-at-top-of-file]
from training.train import compute_convlex_losses  # ruff: ignore[module-import-not-at-top-of-file]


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
    # Token features use log_softmax(pos_logits), so constant logit shifts leave features invariant.
    shifted = build_token_features(pos + 7.5, buckets, chunk_size=256)
    np.testing.assert_allclose(feats, shifted, atol=1e-6)

    # 2-token span gives unary gain 2 * 3.0 = 6.0:
    # - mixed = 0 => tau = -10.0 => 2 transitions cost 20.0 > 6.0 => stays state 0.
    # - mixed = 20 => tau = min(0, -10 + 20) = 0.0 => switches to state 2.
    unary = np.tile(np.array([[2.0, -1.0, -1.0]]), (40, 1))
    unary[18:20] = [-1.0, -1.0, 2.0]
    path, marg = crf_viterbi_and_marginals(unary, np.zeros(40), lam=10.0, gamma=1.0)
    assert path.shape == (40,)
    np.testing.assert_allclose(marg.sum(axis=-1), np.ones(40), atol=1e-6)
    assert (path == 0).all()

    path_relax, _ = crf_viterbi_and_marginals(unary, np.full(40, 20.0), lam=10.0, gamma=1.0)
    assert (path_relax[18:20] == 2).all()

    # Negative mixed logit strengthens penalty beyond lam (8-token gain 24.0 > 2*10.0, but < 2*15.0).
    unary_wide = np.tile(np.array([[2.0, -1.0, -1.0]]), (40, 1))
    unary_wide[16:24] = [-1.0, -1.0, 2.0]
    path_zero, _ = crf_viterbi_and_marginals(unary_wide, np.zeros(40), lam=10.0, gamma=1.0)
    assert (path_zero[16:24] == 2).all()
    path_stiff, _ = crf_viterbi_and_marginals(unary_wide, np.full(40, -5.0), lam=10.0, gamma=1.0)
    assert (path_stiff == 0).all()

    glitched = np.array([0] * 30 + [2] * 5 + [0] * 30, dtype=np.int8)
    assert (merge_short_runs(glitched, min_run=24) == 0).all()

    # Documents shorter than 2 * min_run collapse to the majority state (matching Rust tokens.rs).
    short = np.array([0] * 10 + [2] * 25, dtype=np.int8)
    assert (merge_short_runs(short, min_run=24) == 2).all()


def test_sentence_ranges_and_snapping_match_rust() -> None:
    # Mirrors Rust `sentence_ranges_handle_closing_quotes_both_merged_and_split`.
    text = 'He said "Hi." Next.'
    merged_offsets = [(0, 8), (8, 11), (11, 13), (13, 19)]  # 'He said ', '"Hi', '."', ' Next.'
    assert sentence_ranges_from_offsets(text, merged_offsets) == [(0, 3), (3, 4)]

    split_offsets = [(0, 8), (8, 11), (11, 12), (12, 13), (13, 19)]  # 'He said ', '"Hi', '.', '"', ' Next.'
    assert sentence_ranges_from_offsets(text, split_offsets) == [(0, 4), (4, 5)]

    # Multi-character closing sequence + curly quotes + newline breaks.
    curly = "Start (\u201cDone.\u201d) Next.\nLine two."
    curly_offsets = [(0, 8), (8, 12), (12, 13), (13, 14), (14, 15), (15, 21), (21, 22), (22, 31)]
    assert sentence_ranges_from_offsets(curly, curly_offsets) == [(0, 5), (5, 6), (6, 7), (7, 8)]

    # Sentence snapping uses majority vote, tie-broken by summed marginals.
    path = np.array([0, 2, 2, 0, 2], dtype=np.int8)
    marg = np.array(
        [[0.6, 0.2, 0.2], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8], [0.9, 0.05, 0.05], [0.2, 0.2, 0.6]], dtype=np.float64
    )
    snapped = snap_path_to_sentences(path, marg, [(0, 3), (3, 5)])
    assert snapped.tolist() == [2, 2, 2, 0, 0]


def test_compute_convlex_losses_uses_token_weighted_fraction_and_handles_nan_teacher() -> None:
    # 1 doc with 2 chunks: chunk 0 has 16 human tokens, chunk 1 has 4 AI tokens -> true_f_ai = 4/20 = 0.2.
    # An unweighted chunk-mean would compute 0.5 instead of 0.2 and give a large non-zero l_frac.
    flat_cls = torch.full((2, 16), -100, dtype=torch.long)
    flat_cls[0, :] = 0
    flat_cls[1, :4] = 2
    flat_tw = (flat_cls >= 0).float()

    flat_pos = torch.zeros((2, 16, 3), dtype=torch.float32)
    flat_pos[0, :, 0] = 20.0
    flat_pos[1, :4, 2] = 20.0

    loss_only_frac = compute_convlex_losses(
        doc_logits=torch.tensor([0.0]),
        chunk_buckets=torch.zeros((1, 2, 15)),
        chunk_mixed=torch.zeros((1, 2)),
        branch_logits=torch.zeros((1, 2)),
        flat_pos=flat_pos,
        chunk_mask=torch.tensor([[True, True]]),
        flat_cls=flat_cls,
        flat_tw=flat_tw,
        doc_idx=torch.tensor([[0, 1]]),
        chunk_f_ai=torch.tensor([[0.0, 1.0]]),
        chunk_mixed_target=torch.tensor([[0.0, 0.0]]),
        doc_y=torch.tensor([0.2]),
        true_f_ai=torch.tensor([0.2]),
        is_pure=torch.tensor([False]),
        t_logit=torch.tensor([float("nan")]),
        cls_weights=torch.tensor([1.0, 1.15, 1.0]),
        distill_alpha=0.4,
        chunk_loss_weight=0.0,
        mixed_loss_weight=0.0,
        pos_loss_weight=0.0,
        frac_loss_weight=1.0,
    )
    assert torch.isfinite(loss_only_frac)
    assert float(loss_only_frac) == pytest.approx(0.0, abs=1e-5)


def test_dataset_collate_and_crf_fit_end_to_end() -> None:
    cfg = ModelConfig(n_embeddings=65, embed_dim=8, trunk_dim=16, hidden=32, chunk_size=16, max_chunks=4)
    tok_ids = np.arange(1, 321, dtype=np.uint16) % cfg.pad_id
    offs = np.array([0, 40, 80, 120, 160, 200, 240, 280, 320], dtype=np.int64)
    lbls = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    doms = np.array(["news"] * 8)
    lut = np.zeros(cfg.n_embeddings, dtype=np.bool_)

    ds = SpanCutMixTrainDataset(
        tok_ids,
        offs,
        lbls,
        doms,
        lut,
        chunk_size=cfg.chunk_size,
        max_chunks=cfg.max_chunks,
        pad_id=cfg.pad_id,
        p_short_crop=0.0,  # every document is shorter than a crop
    )
    batch = PackedSpanCollate(cfg.max_chunks, cfg.pad_id)([ds[i] for i in range(4)])
    flat_ids, flat_cls, flat_tw, idx, cm, ch_fai, ch_mix, doc_y, true_fai, is_pure, t_logit = batch
    assert flat_ids.shape[1] == cfg.chunk_size
    assert flat_cls.shape == flat_ids.shape
    assert ch_fai.shape == (4, cfg.max_chunks)
    assert ch_mix.shape == (4, cfg.max_chunks)
    assert t_logit.shape == (4,)

    model = ConvLex(cfg)
    dl, cb, cmx, br, fp, cm2 = model(flat_ids.long(), idx.long(), cm)
    loss = compute_convlex_losses(
        dl,
        cb,
        cmx,
        br,
        fp,
        cm2,
        flat_cls=flat_cls,
        flat_tw=flat_tw,
        doc_idx=idx.long(),
        chunk_f_ai=ch_fai,
        chunk_mixed_target=ch_mix,
        doc_y=doc_y,
        true_f_ai=true_fai,
        is_pure=is_pure,
        t_logit=t_logit,
        cls_weights=torch.tensor([1.0, 1.15, 1.0]),
    )
    assert torch.isfinite(loss)

    # Fit CRF from synthetic precomputed outputs with and without sentence ranges.
    rng = np.random.default_rng(7)
    pos_list = [rng.normal(0, 1, (32, 3)).astype(np.float32) for _ in range(4)]
    buck_list = [rng.normal(0, 1, (2, 15)).astype(np.float32) for _ in range(4)]
    mix_list = [np.zeros(2, dtype=np.float32) for _ in range(4)]
    y_list = [
        np.zeros(32, dtype=np.int8),
        np.full(32, 2, dtype=np.int8),
        np.array([0] * 16 + [1] * 16, dtype=np.int8),
        np.array([1] * 16 + [2] * 16, dtype=np.int8),
    ]
    kinds = np.array(["pure_hu", "pure_ai", "cross", "cross"])
    w, b, lam, gam = fit_crf_from_outputs(
        pos_list,
        buck_list,
        mix_list,
        y_list,
        kinds,
        chunk_size=16,
        sent_ranges=[[(0, 16), (16, 32)]] * 4,
        lambda_grid=(2.0, 4.0),
        gamma_grid=(0.0, 1.0),
    )
    assert len(w) == 3
    assert len(w[0]) == 6
    assert len(b) == 3
    assert lam in {2.0, 4.0}
    assert gam in {0.0, 1.0}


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

    # Verify ConvLex.from_checkpoint handles raw state dicts, dict configs, and `config: None`.
    tiny_cfg = ModelConfig(n_embeddings=33, embed_dim=8, trunk_dim=16, hidden=32, chunk_size=16)
    tiny = ConvLex(tiny_cfg)
    p_none = tmp_path / "none_cfg.pt"
    torch.save({"state_dict": tiny.state_dict(), "config": None}, p_none)
    loaded, loaded_cfg = ConvLex.from_checkpoint(p_none, fallback=tiny_cfg)
    assert loaded_cfg == tiny_cfg
    assert sum(p.numel() for p in loaded.parameters()) == sum(p.numel() for p in tiny.parameters())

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
    shipped = json.loads((REPO / "crates/is-it-slop-model/model/calibration.json").read_text(encoding="utf-8"))
    assert set(json.loads(out.read_text(encoding="utf-8")).keys()) == set(shipped.keys())


def test_dataset_draws_repeat_for_a_seed_and_carry_on_across_epochs() -> None:
    tok_ids = np.arange(1, 4001, dtype=np.uint16) % 64
    offs = np.arange(0, 4001, 100, dtype=np.int64)
    lbls = np.arange(40, dtype=np.int64) % 2
    doms = np.array(["news"] * 40)
    lut = np.zeros(65, dtype=np.bool_)

    def draws(seed: int) -> tuple[np.ndarray, np.ndarray]:
        ds = SpanCutMixTrainDataset(
            tok_ids, offs, lbls, doms, lut, chunk_size=16, max_chunks=4, pad_id=64, p_cross=0.5, seed=seed
        )
        epochs = [np.concatenate([ds[i][0].ravel() for i in range(len(ds))]) for _ in range(2)]
        return epochs[0], epochs[1]

    first, second = draws(1)
    np.testing.assert_array_equal(first, draws(1)[0])
    assert not np.array_equal(first, second)
    assert not np.array_equal(first, draws(2)[0])


def _crop_corpus() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """30 long human documents, 6 long AI ones and 10 short ones of each class; each starts with its own id."""
    lengths = np.array([200] * 36 + [30] * 20)
    labels = np.array([0] * 30 + [1] * 6 + [0, 1] * 10)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    ids = np.full(int(offsets[-1]), 7, dtype=np.uint16)
    ids[offsets[:-1]] = np.arange(len(lengths)) + 100
    return ids, offsets, labels


def test_short_crops_are_class_balanced_prefixes_of_long_documents() -> None:
    ids, offsets, labels = _crop_corpus()
    lo, hi = SHORT_CROP_TOKENS
    ds = SpanCutMixTrainDataset(
        ids,
        offsets,
        labels,
        np.array(["news"] * len(labels)),
        np.zeros(400, dtype=np.bool_),
        chunk_size=256,
        max_chunks=2,
        pad_id=399,
        p_short_crop=1.0,
        teacher_doc_logits=np.zeros(len(labels), dtype=np.float32),
    )
    targets = []
    for i in range(400):
        grid, c_grid, w_grid, doc_y, true_fai, is_pure, t_logit = ds[i % len(ds)]
        assert grid.shape == (1, 256)
        real = grid[0] != 399
        n = int(real.sum())
        assert lo <= n <= hi
        doc = int(grid[0, 0]) - 100
        assert doc < 36  # a long document, so the crop truncates it
        np.testing.assert_array_equal(grid[0, :n], ids[offsets[doc] : offsets[doc] + n])
        assert doc_y == true_fai == labels[doc]
        assert (c_grid[0, :n] == 2 * labels[doc]).all()
        assert (c_grid[0, n:] == -100).all()
        np.testing.assert_array_equal(w_grid[0], real.astype(np.float32))
        assert is_pure
        assert np.isnan(t_logit)  # the teacher scored the whole document, not the crop
        targets.append(float(doc_y))
    assert np.mean(targets) == pytest.approx(0.5, abs=0.1)


def test_short_crops_skip_mixed_documents() -> None:
    _, offsets, labels = _crop_corpus()
    pure = np.ones(len(labels), dtype=np.bool_)
    pure[[0, 1, 30]] = False
    human, ai = short_crop_pools(offsets, labels, pure)
    assert human.tolist() == list(range(2, 30))
    assert ai.tolist() == list(range(31, 36))


def test_calibration_short_crops_are_balanced_and_repeatable() -> None:
    ids, offsets, labels = _crop_corpus()
    crop_ids, crop_offsets, crop_labels = build_short_crops(ids, offsets, labels, n_per_class=100, seed=3)
    assert crop_labels.tolist() == [0] * 6 + [1] * 6
    lengths = np.diff(crop_offsets)
    assert ((lengths >= SHORT_CROP_TOKENS[0]) & (lengths <= SHORT_CROP_TOKENS[1])).all()
    for start, n, label in zip(crop_offsets[:-1], lengths, crop_labels, strict=True):
        doc = int(crop_ids[start]) - 100
        assert doc < 36
        assert labels[doc] == label
        np.testing.assert_array_equal(crop_ids[start : start + n], ids[offsets[doc] : offsets[doc] + n])
    again = build_short_crops(ids, offsets, labels, n_per_class=100, seed=3)
    np.testing.assert_array_equal(again[0], crop_ids)


def test_fit_calibration_runs_on_a_tiny_model_and_scores_long_documents_whole() -> None:
    cfg = ModelConfig(n_embeddings=65, embed_dim=8, trunk_dim=16, hidden=32, chunk_size=16, max_chunks=4)
    torch.manual_seed(0)
    model = ConvLex(cfg)
    rng = np.random.default_rng(0)
    lengths = np.array([40, 640] * 20)  # 640 tokens are 40 chunks
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    ids = rng.integers(0, cfg.pad_id, int(offsets[-1])).astype(np.uint16)
    labels = (np.arange(len(lengths)) // 2) % 2
    device = torch.device("cpu")

    ev = eval_docs_span(model, ids, offsets, cfg.chunk_size, cfg.pad_id, device, return_details=True)
    assert [len(p) for p in ev.pos_logits] == lengths.tolist()

    suite_lengths = np.array([64, 64, 64, 64])
    suite_offsets = np.concatenate([[0], np.cumsum(suite_lengths)])
    suite_labels = [np.zeros(64), np.ones(64), np.r_[np.zeros(32), np.ones(32)], np.r_[np.ones(32), np.zeros(32)]]
    suite = (ids[:256], suite_offsets, suite_labels, np.array(["pure_hu", "pure_ai", "cross", "cross"]))
    calibration = fit_calibration(model, (ids, offsets, labels), suite, device)
    assert calibration.temperature > 0.0
    assert 0.0 <= calibration.doc_human_threshold <= 1.0
    assert 0.0 <= calibration.doc_ai_threshold <= 1.0
