"""Training data: token caches, same-domain CutMix and the synthetic hybrid evaluation suite.

The curated splits are tokenized once into ragged caches (`*.joint32k.ids.npy` plus `*.offsets.npy`).
A training example is a window of up to `max_chunks` chunks of one document. With probability
`p_cross` a window is spliced with a document of the *other* class from the same domain, and with
probability `p_same` with one of its own class (a seam control: a splice alone must not look like
AI). Every token carries its own label, which supervises the per-token head.
"""

from __future__ import annotations

import base64
import gzip
import time
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import Dataset

from .paths import TOKENIZER_ASSET

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl


def boundary_lut(n_embeddings: int, tokenizer: Path = TOKENIZER_ASSET) -> np.ndarray:
    """Return a lookup of which token ids hold a newline or end a sentence (`.`, `!`, `?`), where splices cut."""
    lut = np.zeros(n_embeddings, dtype=np.bool_)
    with gzip.open(tokenizer, "rt", encoding="utf-8") as lines:
        for line in lines:
            b64, rank = line.split()
            raw = base64.b64decode(b64)
            if b"\n" in raw or raw in {b".", b"!", b"?"}:
                lut[int(rank)] = True
    return lut


def snap_to_boundary(ids: np.ndarray, pos: int, boundary_lut: np.ndarray, radius: int = 24) -> int:
    """Snaps a split index to the nearest newline/sentence token within +/- radius when present."""
    n = len(ids)
    lo = max(1, pos - radius)
    hi = min(n - 1, pos + radius)
    if lo >= hi:
        return max(1, min(n - 1, pos))
    window = ids[lo:hi]
    hits = np.flatnonzero(boundary_lut[window])
    if len(hits) == 0:
        return max(1, min(n - 1, pos))
    # Prefer hit closest to pos (cut right AFTER the boundary token)
    cands = lo + hits + 1
    best = int(cands[np.argmin(np.abs(cands - pos))])
    return max(1, min(n - 1, best))


def splice_token_seqs(
    a_ids: np.ndarray,
    a_lbl: float,
    b_ids: np.ndarray,
    b_lbl: float,
    boundary_lut: np.ndarray,
    rng: np.random.Generator,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splices 1 contiguous span (15%-70% length) from b into a at boundary tokens.

    Returns (tokens [T], tok_labels [T] float32, seam_weight [T] float32 where +/-2 tokens around seams get 0.25).
    """
    na = min(len(a_ids), max_len)
    nb = min(len(b_ids), max_len)
    a = a_ids[:na]
    b = b_ids[:nb]
    if na < 32 or nb < 32:
        return a.copy(), np.full(len(a), float(a_lbl), dtype=np.float32), np.ones(len(a), dtype=np.float32)

    frac = float(rng.uniform(0.15, 0.70))
    ins_len = max(16, min(nb, int(na * frac)))
    # Choose slice from b
    b_start = 0 if ins_len >= nb - 8 else snap_to_boundary(b, int(rng.integers(0, nb - ins_len)), boundary_lut)
    b_end = min(nb, snap_to_boundary(b, min(nb - 1, b_start + ins_len), boundary_lut))
    if b_end - b_start < 12:
        b_start, b_end = 0, min(nb, ins_len)
    b_seg = b[b_start:b_end]

    # Choose replace/insert region in a (beginning, middle, or end)
    mode = int(rng.integers(0, 3))
    if mode == 0:  # prefix B + suffix A
        cut_a = snap_to_boundary(a, min(na - 12, len(b_seg)), boundary_lut)
        parts = [(b_seg, b_lbl), (a[cut_a:], a_lbl)]
    elif mode == 1:  # prefix A + suffix B
        cut_a = snap_to_boundary(a, max(12, na - len(b_seg)), boundary_lut)
        parts = [(a[:cut_a], a_lbl), (b_seg, b_lbl)]
    else:  # middle insert: A_pre + B + A_post
        rem_a = max(24, na - len(b_seg))
        p1 = snap_to_boundary(a, max(12, int(rng.uniform(0.2, 0.8) * rem_a)), boundary_lut)
        p2 = snap_to_boundary(a, min(na - 12, p1 + len(b_seg)), boundary_lut)
        if p2 <= p1:
            p2 = min(na, p1 + 1)
        parts = [(a[:p1], a_lbl), (b_seg, b_lbl), (a[p2:], a_lbl)]

    toks = np.concatenate([p[0] for p in parts], axis=0)[:max_len]
    lbls = np.concatenate([np.full(len(p[0]), float(p[1]), dtype=np.float32) for p in parts], axis=0)[:max_len]
    sw = np.ones(len(toks), dtype=np.float32)
    # Soften loss weight right at splice seams (+/- 2 tokens) so exact seam token ambiguity is not over-penalized
    cursor = 0
    for seg, _ in parts[:-1]:
        cursor += len(seg)
        lo = max(0, cursor - 2)
        hi = min(len(toks), cursor + 2)
        sw[lo:hi] = 0.25
    return toks, lbls, sw


class SpanCutMixTrainDataset(Dataset):
    """On-the-fly same-domain CutMix + seam-control splicing over CSR joint32k caches."""

    def __init__(
        self,
        ids: np.ndarray,
        offsets: np.ndarray,
        labels: np.ndarray,
        domains: np.ndarray,
        boundary_lut: np.ndarray,
        chunk_size: int = 256,
        max_chunks: int = 8,
        pad_id: int = 32_768,
        p_cross: float = 0.25,
        p_same: float = 0.10,
        min_fill: float = 0.10,
        seed: int = 42,
        soft_labels: np.ndarray | None = None,
        no_cutmix_mask: np.ndarray | None = None,
        pure_doc_mask: np.ndarray | None = None,
    ) -> None:
        """Index the windows of the CSR caches `ids` and `offsets`; `domains` picks same-domain partners."""
        self.ids = ids
        self.offsets = offsets
        self.labels = labels
        self.soft_labels = soft_labels
        self.no_cutmix_mask = no_cutmix_mask
        self.pure_doc_mask = pure_doc_mask
        self.domains = domains
        self.boundary_lut = boundary_lut
        self.chunk_size = chunk_size
        self.max_chunks = max_chunks
        self.pad_id = pad_id
        self.p_cross = p_cross
        self.p_same = p_same
        self.min_tail = min_fill * chunk_size
        self.seed = seed

        # Index ONLY eligible pure CutMix docs by (domain, label) for O(1) same-domain partner lookup
        self.pools: dict[tuple[str, int], np.ndarray] = {}
        tmp: dict[tuple[str, int], list[int]] = {}
        for i, (d, y) in enumerate(zip(domains, labels, strict=True)):
            if no_cutmix_mask is not None and no_cutmix_mask[i]:
                continue
            tmp.setdefault((str(d), int(y)), []).append(i)
        for k, v in tmp.items():
            if len(v) >= 20:
                self.pools[k] = np.array(v, dtype=np.int32)

        # Build window index (same as RaggedSplitTrainDataset)
        span = max_chunks * chunk_size
        lengths = offsets[1:] - offsets[:-1]
        full = lengths // span
        rem = lengths % span
        n_win = np.maximum(full + (rem >= self.min_tail).astype(np.int64), 1)
        total_win = int(n_win.sum())
        self.win_doc = np.repeat(np.arange(len(labels), dtype=np.int32), n_win)
        starts = np.cumsum(n_win) - n_win
        self.win_idx = (np.arange(total_win, dtype=np.int64) - np.repeat(starts, n_win)).astype(np.int16)
        self._rng = None

    def __len__(self) -> int:
        """Return the number of training windows."""
        return len(self.win_doc)

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng(self.seed + 1009 * wid + int(time.time_ns() & 0xFFFF))
        return self._rng

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.float32, np.float32, np.bool_]:
        """Return window `index` as chunk ids, token labels, token weights and the document targets."""
        doc = int(self.win_doc[index])
        w = int(self.win_idx[index])
        s0 = int(self.offsets[doc])
        s1 = int(self.offsets[doc + 1])
        span = self.max_chunks * self.chunk_size
        ws = s0 + w * span
        we = min(ws + span, s1)
        a_ids = np.asarray(self.ids[ws:we], dtype=np.int32)
        y_a = int(self.labels[doc])
        t_a = float(self.soft_labels[doc]) if self.soft_labels is not None else float(y_a)
        dom = str(self.domains[doc])

        rng = self._get_rng()
        u = float(rng.random())
        allow_cm = self.no_cutmix_mask is None or not bool(self.no_cutmix_mask[doc])
        is_pure = self.pure_doc_mask is None or bool(self.pure_doc_mask[doc])

        if allow_cm and w == 0 and u < self.p_cross and (dom, 1 - y_a) in self.pools:
            partner_pool = self.pools[dom, 1 - y_a]
            p_doc = int(partner_pool[int(rng.integers(0, len(partner_pool)))])
            ps0, ps1 = int(self.offsets[p_doc]), int(self.offsets[p_doc + 1])
            b_ids = np.asarray(self.ids[ps0 : min(ps1, ps0 + span)], dtype=np.int32)
            t_b = float(self.soft_labels[p_doc]) if self.soft_labels is not None else float(1 - y_a)
            toks, tok_y, tok_sw = splice_token_seqs(a_ids, t_a, b_ids, t_b, self.boundary_lut, rng, span)
            is_pure = False
        elif allow_cm and w == 0 and u < (self.p_cross + self.p_same) and (dom, y_a) in self.pools:
            partner_pool = self.pools[dom, y_a]
            p_doc = int(partner_pool[int(rng.integers(0, len(partner_pool)))])
            if p_doc != doc:
                ps0, ps1 = int(self.offsets[p_doc]), int(self.offsets[p_doc + 1])
                b_ids = np.asarray(self.ids[ps0 : min(ps1, ps0 + span)], dtype=np.int32)
                t_b = float(self.soft_labels[p_doc]) if self.soft_labels is not None else float(y_a)
                toks, tok_y, tok_sw = splice_token_seqs(a_ids, t_a, b_ids, t_b, self.boundary_lut, rng, span)
            else:
                toks = a_ids
                tok_y = np.full(len(toks), t_a, dtype=np.float32)
                tok_sw = np.ones(len(toks), dtype=np.float32)
            is_pure = True  # still 100% pure class y_a!
        else:
            toks = a_ids
            tok_y = np.full(len(toks), t_a, dtype=np.float32)
            tok_sw = np.ones(len(toks), dtype=np.float32)

        cs = self.chunk_size
        n_tok = len(toks)
        n_full = n_tok // cs
        rem = n_tok % cs
        n_chunks = min(max(n_full + int(rem >= self.min_tail), 1), self.max_chunks)
        copy_n = min(n_tok, n_chunks * cs)

        grid = np.full(n_chunks * cs, self.pad_id, dtype=np.int32)
        y_grid = np.zeros(n_chunks * cs, dtype=np.float32)
        w_grid = np.zeros(n_chunks * cs, dtype=np.float32)
        if copy_n > 0:
            grid[:copy_n] = toks[:copy_n]
            y_grid[:copy_n] = tok_y[:copy_n]
            w_grid[:copy_n] = tok_sw[:copy_n]

        grid = grid.reshape(n_chunks, cs)
        y_grid = y_grid.reshape(n_chunks, cs)
        w_grid = w_grid.reshape(n_chunks, cs)
        true_frac = float(tok_y[:copy_n].mean()) if copy_n > 0 else t_a
        doc_target = true_frac if is_pure else t_a
        return grid, y_grid, w_grid, np.float32(doc_target), np.float32(true_frac), np.bool_(is_pure)


class PackedSpanCollate:
    """Packs only the real chunks of a batch into one `[N, L]` pool, skipping compute on empty slots."""

    def __init__(self, max_chunks: int, pad_id: int) -> None:
        """Build a collate function for windows of at most `max_chunks` chunks."""
        self.max_chunks = max_chunks
        self.pad_id = pad_id

    def __call__(self, batch: list[tuple[np.ndarray, ...]]) -> tuple[torch.Tensor, ...]:
        """Collate windows into the packed tensors the training loop reads."""
        bsz = len(batch)
        n_real = sum(b[0].shape[0] for b in batch)
        n_pad = ((n_real + 63) // 64) * 64
        cs = batch[0][0].shape[1]

        flat_ids = np.full((n_pad, cs), self.pad_id, dtype=np.int32)
        flat_ty = np.zeros((n_pad, cs), dtype=np.float32)
        flat_tw = np.zeros((n_pad, cs), dtype=np.float32)
        doc_chunk_idx = np.zeros((bsz, self.max_chunks), dtype=np.int32)
        chunk_mask = np.zeros((bsz, self.max_chunks), dtype=np.bool_)
        chunk_y = np.zeros((bsz, self.max_chunks), dtype=np.float32)

        pos = 0
        for i, (ch, cy, cw, _, _, _) in enumerate(batch):
            nc = ch.shape[0]
            flat_ids[pos : pos + nc] = ch
            flat_ty[pos : pos + nc] = cy
            flat_tw[pos : pos + nc] = cw
            doc_chunk_idx[i, :nc] = np.arange(pos, pos + nc, dtype=np.int32)
            chunk_mask[i, :nc] = True
            # Continuous chunk label = mean of token labels over real tokens in each chunk
            real_c = (ch != self.pad_id).astype(np.float32)
            denom = np.maximum(real_c.sum(axis=1), 1.0)
            chunk_y[i, :nc] = (cy * real_c).sum(axis=1) / denom
            pos += nc

        doc_y = np.array([b[3] for b in batch], dtype=np.float32)
        true_frac = np.array([b[4] for b in batch], dtype=np.float32)
        is_pure = np.array([b[5] for b in batch], dtype=np.bool_)
        return (
            torch.from_numpy(flat_ids),
            torch.from_numpy(flat_ty),
            torch.from_numpy(flat_tw),
            torch.from_numpy(doc_chunk_idx),
            torch.from_numpy(chunk_mask),
            torch.from_numpy(chunk_y),
            torch.from_numpy(doc_y),
            torch.from_numpy(true_frac),
            torch.from_numpy(is_pure),
        )


def build_synthetic_hybrid_eval(
    ids: np.ndarray,
    offsets: np.ndarray,
    meta: pl.DataFrame,
    boundary_lut: np.ndarray,
    chunk_size: int = 256,
    max_chunks: int = 8,
    n_cross: int = 1000,
    n_same_hu: int = 250,
    n_pure_hu: int = 375,
    n_pure_ai: int = 375,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    """Build a deterministic same-dataset holdout splice suite for span-level and fraction evaluation."""
    rng = np.random.default_rng(seed)
    y = meta["label"].to_numpy()
    ds = meta["dataset"].to_numpy()
    # Group aita-human + aita-modern-models and ghostbuster-* into matched suites
    suite = np.where(
        np.isin(ds, ["aita-human", "aita-modern-models"]),
        "aita",
        np.where(np.isin(ds, ["ghostbuster-essay", "ghostbuster-reuter", "ghostbuster-wp"]), "ghostbuster", ds),
    )
    suites = {}
    for s in sorted(set(suite)):
        hu = np.where((suite == s) & (y == 0))[0]
        ai = np.where((suite == s) & (y == 1))[0]
        if len(hu) >= 50 and len(ai) >= 50:
            suites[s] = (hu, ai)
    suite_names = list(suites.keys())
    span = max_chunks * chunk_size

    tok_seqs: list[np.ndarray] = []
    lbl_seqs: list[np.ndarray] = []
    kinds: list[str] = []  # "cross", "same_hu", "pure_hu", "pure_ai"

    def get_doc(doc_id: int) -> np.ndarray:
        s0, s1 = int(offsets[doc_id]), int(offsets[doc_id + 1])
        return np.asarray(ids[s0 : min(s1, s0 + span)], dtype=np.int32)

    for _ in range(n_cross):
        s = suite_names[int(rng.integers(0, len(suite_names)))]
        hu_p, ai_p = suites[s]
        d_hu = int(hu_p[int(rng.integers(0, len(hu_p)))])
        d_ai = int(ai_p[int(rng.integers(0, len(ai_p)))])
        if rng.random() < 0.5:
            t, labels, _ = splice_token_seqs(get_doc(d_hu), 0, get_doc(d_ai), 1, boundary_lut, rng, span)
        else:
            t, labels, _ = splice_token_seqs(get_doc(d_ai), 1, get_doc(d_hu), 0, boundary_lut, rng, span)
        tok_seqs.append(t)
        lbl_seqs.append(labels)
        kinds.append("cross")

    for _ in range(n_same_hu):
        s = suite_names[int(rng.integers(0, len(suite_names)))]
        hu_p, _ = suites[s]
        d1, d2 = rng.choice(hu_p, size=2, replace=False)
        t, labels, _ = splice_token_seqs(get_doc(int(d1)), 0, get_doc(int(d2)), 0, boundary_lut, rng, span)
        tok_seqs.append(t)
        lbl_seqs.append(labels)
        kinds.append("same_hu")

    for kind, lbl, count in (("pure_hu", 0, n_pure_hu), ("pure_ai", 1, n_pure_ai)):
        for _ in range(count):
            s = suite_names[int(rng.integers(0, len(suite_names)))]
            pool = suites[s][lbl]
            d = int(pool[int(rng.integers(0, len(pool)))])
            t = get_doc(d)
            tok_seqs.append(t)
            lbl_seqs.append(np.full(len(t), float(lbl), dtype=np.float32))
            kinds.append(kind)

    lens = np.array([len(t) for t in tok_seqs], dtype=np.int64)
    syn_off = np.zeros(len(tok_seqs) + 1, dtype=np.int64)
    syn_off[1:] = np.cumsum(lens)
    syn_ids = np.concatenate(tok_seqs, axis=0)
    return syn_ids, syn_off, lbl_seqs, np.array(kinds)
