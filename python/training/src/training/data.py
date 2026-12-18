"""Training data: token caches, same-domain CutMix and the synthetic hybrid evaluation suite.

The curated splits are tokenized once into ragged caches (`*.joint32k.ids.npy` plus `*.offsets.npy`).
A training example is a window of up to `max_chunks` chunks of one document. With probability
`p_cross` a window is spliced with a document of the *other* class from the same domain, and with
probability `p_same` with one of its own class (a seam control: a splice alone must not look like
AI). With probability `p_short_crop` a window is replaced by the first 16-96 tokens of a longer
document, so the model sees truncated prose as well as naturally short text. Every token carries its
own label, which supervises the per-token head.
"""

from __future__ import annotations

import base64
import gzip
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import Dataset

from training.paths import TOKENIZER_ASSET

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl


def boundary_lut(n_embeddings: int, tokenizer: Path = TOKENIZER_ASSET) -> np.ndarray:
    """Return a lookup of which token ids hold a newline or end a sentence (`.`, `!`, `?`), where splices cut."""
    lut = np.zeros(n_embeddings, dtype=np.bool_)
    opener = gzip.open if tokenizer.suffix == ".gz" else open
    with opener(tokenizer, "rt", encoding="utf-8") as lines:
        for line in lines:
            b64, rank_s = line.split()
            raw = base64.b64decode(b64)
            rank = int(rank_s)
            if rank < n_embeddings and (b"\n" in raw or raw in {b".", b"!", b"?"}):
                lut[rank] = True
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
    a_lbl: float | np.ndarray,
    b_ids: np.ndarray,
    b_lbl: float | np.ndarray,
    boundary_lut: np.ndarray,
    rng: np.random.Generator,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splice one contiguous span (15%-70% length) from `b` into `a` at boundary tokens.

    Returns `(tokens [T], tok_labels [T] float32, seam_weight [T] float32)` where +/-2 tokens around seams get 0.25.
    """
    na = min(len(a_ids), max_len)
    nb = min(len(b_ids), max_len)
    a = a_ids[:na]
    b = b_ids[:nb]
    ya = (
        np.asarray(a_lbl[:na], dtype=np.float32)
        if isinstance(a_lbl, np.ndarray)
        else np.full(na, float(a_lbl), dtype=np.float32)
    )
    yb = (
        np.asarray(b_lbl[:nb], dtype=np.float32)
        if isinstance(b_lbl, np.ndarray)
        else np.full(nb, float(b_lbl), dtype=np.float32)
    )
    if na < 32 or nb < 32:
        return a.copy(), ya.copy(), np.ones(len(a), dtype=np.float32)

    frac = float(rng.uniform(0.15, 0.70))
    ins_len = max(16, min(nb, int(na * frac)))
    b_start = 0 if ins_len >= nb - 8 else snap_to_boundary(b, int(rng.integers(0, nb - ins_len)), boundary_lut)
    b_end = min(nb, snap_to_boundary(b, min(nb - 1, b_start + ins_len), boundary_lut))
    if b_end - b_start < 12:
        b_start, b_end = 0, min(nb, ins_len)
    b_seg, yb_seg = b[b_start:b_end], yb[b_start:b_end]

    mode = int(rng.integers(0, 3))
    if mode == 0:
        cut_a = snap_to_boundary(a, min(na - 12, len(b_seg)), boundary_lut)
        parts = [(b_seg, yb_seg), (a[cut_a:], ya[cut_a:])]
    elif mode == 1:
        cut_a = snap_to_boundary(a, max(12, na - len(b_seg)), boundary_lut)
        parts = [(a[:cut_a], ya[:cut_a]), (b_seg, yb_seg)]
    else:
        rem_a = max(24, na - len(b_seg))
        p1 = snap_to_boundary(a, max(12, int(rng.uniform(0.2, 0.8) * rem_a)), boundary_lut)
        p2 = snap_to_boundary(a, min(na - 12, p1 + len(b_seg)), boundary_lut)
        if p2 <= p1:
            p2 = min(na, p1 + 1)
        parts = [(a[:p1], ya[:p1]), (b_seg, yb_seg), (a[p2:], ya[p2:])]

    toks = np.concatenate([p[0] for p in parts], axis=0)[:max_len]
    lbls = np.concatenate([p[1] for p in parts], axis=0)[:max_len]
    sw = np.ones(len(toks), dtype=np.float32)
    cursor = 0
    for seg, _ in parts[:-1]:
        cursor += len(seg)
        sw[max(0, cursor - 2) : min(len(toks), cursor + 2)] = 0.25
    return toks, lbls, sw


def splice_short_spans(
    a_ids: np.ndarray,
    a_lbl: float | np.ndarray,
    b_ids: np.ndarray,
    b_lbl: float | np.ndarray,
    boundary_lut: np.ndarray,
    rng: np.random.Generator,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Insert 1-2 sentence-scale spans (20-64 tokens) from `b` into `a`."""
    na = min(len(a_ids), max_len)
    nb = min(len(b_ids), max_len)
    a = a_ids[:na]
    b = b_ids[:nb]
    ya = (
        np.asarray(a_lbl[:na], dtype=np.float32)
        if isinstance(a_lbl, np.ndarray)
        else np.full(na, float(a_lbl), dtype=np.float32)
    )
    yb = (
        np.asarray(b_lbl[:nb], dtype=np.float32)
        if isinstance(b_lbl, np.ndarray)
        else np.full(nb, float(b_lbl), dtype=np.float32)
    )
    if na < 64 or nb < 32:
        return splice_token_seqs(a, ya, b, yb, boundary_lut, rng, max_len)

    n_ins = int(rng.integers(1, 3))
    cur_t, cur_y = a.copy(), ya.copy()
    seam_positions: list[int] = []
    for _ in range(n_ins):
        ins_len = int(rng.integers(20, 65))
        if ins_len >= nb - 4:
            bs, be = 0, nb
        else:
            bs = snap_to_boundary(b, int(rng.integers(0, nb - ins_len)), boundary_lut)
            be = min(nb, snap_to_boundary(b, min(nb - 1, bs + ins_len), boundary_lut))
            if be - bs < 12:
                bs, be = 0, min(nb, ins_len)
        b_seg, yb_seg = b[bs:be], yb[bs:be]
        nc = len(cur_t)
        if nc < 48:
            break
        p1 = snap_to_boundary(cur_t, int(rng.integers(12, max(13, nc - 16))), boundary_lut)
        rep = min(len(b_seg), max(8, nc - p1 - 8))
        p2 = snap_to_boundary(cur_t, min(nc - 4, p1 + rep), boundary_lut)
        if p2 <= p1:
            p2 = min(nc, p1 + 1)
        cur_t = np.concatenate([cur_t[:p1], b_seg, cur_t[p2:]], axis=0)[:max_len]
        cur_y = np.concatenate([cur_y[:p1], yb_seg, cur_y[p2:]], axis=0)[:max_len]
        seam_positions.extend([p1, min(len(cur_t), p1 + len(b_seg))])

    sw = np.ones(len(cur_t), dtype=np.float32)
    for sp in seam_positions:
        sw[max(0, sp - 2) : min(len(cur_t), sp + 2)] = 0.25
    return cur_t, cur_y, sw


SHORT_CROP_TOKENS = (16, 96)
"""Inclusive token range of the prefix crops that show the model truncated prose, not only naturally short text."""


def short_crop_pools(
    offsets: np.ndarray, labels: np.ndarray, pure_doc_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the human and the AI documents longer than the longest crop, so every crop truncates.

    With `pure_doc_mask`, only pure documents qualify: a mixed document's opening tokens may not match its label.
    """
    long_enough = (offsets[1:] - offsets[:-1]) > SHORT_CROP_TOKENS[1]
    if pure_doc_mask is not None:
        long_enough &= pure_doc_mask.astype(bool)
    return np.flatnonzero(long_enough & (labels == 0)), np.flatnonzero(long_enough & (labels == 1))


def build_short_crops(
    ids: np.ndarray, offsets: np.ndarray, labels: np.ndarray, n_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(ids, offsets, labels)` of prefix crops of up to `n_per_class` human and as many AI documents."""
    rng = np.random.default_rng(seed)
    pools = short_crop_pools(offsets, labels)
    n = min(n_per_class, *(len(p) for p in pools))
    if n == 0:
        msg = f"short crops need human and AI documents longer than {SHORT_CROP_TOKENS[1]} tokens"
        raise ValueError(msg)
    docs = np.concatenate([rng.choice(p, size=n, replace=False) for p in pools])
    lengths = rng.integers(SHORT_CROP_TOKENS[0], SHORT_CROP_TOKENS[1] + 1, size=len(docs))
    crop_ids = np.concatenate([ids[offsets[d] : offsets[d] + n_tok] for d, n_tok in zip(docs, lengths, strict=True)])
    crop_offsets = np.concatenate([[0], np.cumsum(lengths)])
    return crop_ids, crop_offsets, labels[docs]


SpanSample = tuple[np.ndarray, np.ndarray, np.ndarray, np.float32, np.float32, np.bool_, np.float32]


class SpanCutMixTrainDataset(Dataset[SpanSample]):
    """On-the-fly same-domain CutMix + short-span + seam-control dataset over CSR token caches."""

    def __init__(
        self,
        ids: np.ndarray,
        offsets: np.ndarray,
        labels: np.ndarray,
        domains: np.ndarray,
        boundary_lut: np.ndarray,
        *,
        chunk_size: int = 256,
        max_chunks: int = 8,
        pad_id: int = 32_768,
        p_cross: float = 0.22,
        p_short_cross: float = 0.08,
        p_same: float = 0.10,
        p_short_crop: float = 0.05,
        min_fill: float = 0.10,
        seed: int = 42,
        no_cutmix_mask: np.ndarray | None = None,
        pure_doc_mask: np.ndarray | None = None,
        doc_f_ai: np.ndarray | None = None,
        tok_cls_buf: np.ndarray | None = None,
        tok_cls_off: np.ndarray | None = None,
        teacher_doc_logits: np.ndarray | None = None,
    ) -> None:
        """Index the windows of the CSR caches `ids` and `offsets`; `domains` picks same-domain partners."""
        self.ids = ids
        self.offsets = offsets
        self.labels = labels
        self.domains = domains
        self.boundary_lut = boundary_lut
        self.chunk_size = chunk_size
        self.max_chunks = max_chunks
        self.pad_id = pad_id
        self.p_cross = p_cross
        self.p_short_cross = p_short_cross
        self.p_same = p_same
        self.p_short_crop = p_short_crop
        self.crop_pools = short_crop_pools(offsets, labels, pure_doc_mask)
        if p_short_crop > 0.0 and not all(len(p) for p in self.crop_pools):
            msg = f"short crops need human and AI documents longer than {SHORT_CROP_TOKENS[1]} tokens"
            raise ValueError(msg)
        self.min_tail = min_fill * chunk_size
        self.seed = seed
        self.no_cutmix_mask = no_cutmix_mask
        self.pure_doc_mask = pure_doc_mask
        self.doc_f_ai = doc_f_ai
        self.tok_cls_buf = tok_cls_buf
        self.tok_cls_off = tok_cls_off
        self.teacher_doc_logits = teacher_doc_logits

        self.pools: dict[tuple[str, int], np.ndarray] = {}
        tmp: dict[tuple[str, int], list[int]] = {}
        for i, (d, y) in enumerate(zip(domains, labels, strict=True)):
            if no_cutmix_mask is not None and no_cutmix_mask[i]:
                continue
            tmp.setdefault((str(d), int(y)), []).append(i)
        for k, v in tmp.items():
            if len(v) >= 20:
                self.pools[k] = np.array(v, dtype=np.int32)

        span = max_chunks * chunk_size
        lengths = offsets[1:] - offsets[:-1]
        full = lengths // span
        rem = lengths % span
        n_win = np.maximum(full + (rem >= self.min_tail).astype(np.int64), 1)
        total_win = int(n_win.sum())
        self.win_doc = np.repeat(np.arange(len(labels), dtype=np.int32), n_win)
        starts = np.cumsum(n_win) - n_win
        self.win_idx = (np.arange(total_win, dtype=np.int64) - np.repeat(starts, n_win)).astype(np.int16)
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        """Return the number of training windows."""
        return len(self.win_doc)

    def _get_rng(self) -> np.random.Generator:
        # One stream per (seed, worker): repeatable, and it carries on across epochs because the
        # workers are persistent (and the main process keeps its copy when there are none).
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng([self.seed, wid])
        return self._rng

    def _get_tok_cls(self, doc: int, rel_start: int, length: int, bin_label: int) -> np.ndarray:
        if self.tok_cls_off is not None and self.tok_cls_buf is not None:
            mo = int(self.tok_cls_off[doc])
            if mo >= 0:
                return np.asarray(self.tok_cls_buf[mo + rel_start : mo + rel_start + length], dtype=np.int8)
        return np.full(length, 2 if bin_label == 1 else 0, dtype=np.int8)

    def __getitem__(self, index: int) -> SpanSample:
        """Return window `index` as chunk ids, 3-class token labels, seam weights, doc targets and teacher logit.

        With probability `p_short_crop` the window is replaced by a short prefix of a human or an AI document,
        each class half the time.
        """
        rng = self._get_rng()
        if rng.random() < self.p_short_crop:
            pool = self.crop_pools[int(rng.integers(0, 2))]
            doc = int(pool[int(rng.integers(0, len(pool)))])
            n_tok = int(rng.integers(SHORT_CROP_TOKENS[0], SHORT_CROP_TOKENS[1] + 1))
            s0 = int(self.offsets[doc])
            toks = np.asarray(self.ids[s0 : s0 + n_tok], dtype=np.int32)
            tok_cls = self._get_tok_cls(doc, 0, n_tok, int(self.labels[doc])).astype(np.int64)
            is_pure = self.pure_doc_mask is None or bool(self.pure_doc_mask[doc])
            return self._pack(
                doc, toks, tok_cls, np.ones(n_tok, dtype=np.float32), is_pure=is_pure, teacher_applies=False
            )

        doc = int(self.win_doc[index])
        w = int(self.win_idx[index])
        s0 = int(self.offsets[doc])
        s1 = int(self.offsets[doc + 1])
        span = self.max_chunks * self.chunk_size
        rel_start = w * span
        ws = s0 + rel_start
        we = min(ws + span, s1)
        a_ids = np.asarray(self.ids[ws:we], dtype=np.int32)
        y_a = int(self.labels[doc])
        dom = str(self.domains[doc])
        a_cls = self._get_tok_cls(doc, rel_start, len(a_ids), y_a)

        u = float(rng.random())
        allow_cm = self.no_cutmix_mask is None or not bool(self.no_cutmix_mask[doc])
        is_pure = self.pure_doc_mask is None or bool(self.pure_doc_mask[doc])
        spliced = False

        if allow_cm and w == 0 and u < self.p_cross and (dom, 1 - y_a) in self.pools:
            pool = self.pools[dom, 1 - y_a]
            p_doc = int(pool[int(rng.integers(0, len(pool)))])
            ps0, ps1 = int(self.offsets[p_doc]), int(self.offsets[p_doc + 1])
            b_ids = np.asarray(self.ids[ps0 : min(ps1, ps0 + span)], dtype=np.int32)
            b_cls = self._get_tok_cls(p_doc, 0, len(b_ids), 1 - y_a)
            toks, tok_cls_f, tok_sw = splice_token_seqs(
                a_ids, a_cls.astype(np.float32), b_ids, b_cls.astype(np.float32), self.boundary_lut, rng, span
            )
            tok_cls = np.rint(tok_cls_f).astype(np.int64)
            is_pure = False
            spliced = True
        elif allow_cm and w == 0 and u < (self.p_cross + self.p_short_cross) and (dom, 1 - y_a) in self.pools:
            pool = self.pools[dom, 1 - y_a]
            p_doc = int(pool[int(rng.integers(0, len(pool)))])
            ps0, ps1 = int(self.offsets[p_doc]), int(self.offsets[p_doc + 1])
            b_ids = np.asarray(self.ids[ps0 : min(ps1, ps0 + span)], dtype=np.int32)
            b_cls = self._get_tok_cls(p_doc, 0, len(b_ids), 1 - y_a)
            toks, tok_cls_f, tok_sw = splice_short_spans(
                a_ids, a_cls.astype(np.float32), b_ids, b_cls.astype(np.float32), self.boundary_lut, rng, span
            )
            tok_cls = np.rint(tok_cls_f).astype(np.int64)
            is_pure = False
            spliced = True
        elif allow_cm and w == 0 and u < (self.p_cross + self.p_short_cross + self.p_same) and (dom, y_a) in self.pools:
            pool = self.pools[dom, y_a]
            p_doc = int(pool[int(rng.integers(0, len(pool)))])
            if p_doc != doc:
                ps0, ps1 = int(self.offsets[p_doc]), int(self.offsets[p_doc + 1])
                b_ids = np.asarray(self.ids[ps0 : min(ps1, ps0 + span)], dtype=np.int32)
                b_cls = self._get_tok_cls(p_doc, 0, len(b_ids), y_a)
                toks, tok_cls_f, tok_sw = splice_token_seqs(
                    a_ids, a_cls.astype(np.float32), b_ids, b_cls.astype(np.float32), self.boundary_lut, rng, span
                )
                tok_cls = np.rint(tok_cls_f).astype(np.int64)
                spliced = True
            else:
                toks, tok_cls, tok_sw = a_ids, a_cls.astype(np.int64), np.ones(len(a_ids), dtype=np.float32)
            is_pure = True
        else:
            toks, tok_cls, tok_sw = a_ids, a_cls.astype(np.int64), np.ones(len(a_ids), dtype=np.float32)
        return self._pack(doc, toks, tok_cls, tok_sw, is_pure=is_pure, teacher_applies=not spliced)

    def _pack(
        self,
        doc: int,
        toks: np.ndarray,
        tok_cls: np.ndarray,
        tok_sw: np.ndarray,
        *,
        is_pure: bool,
        teacher_applies: bool,
    ) -> SpanSample:
        """Lay `toks` of document `doc` out in chunks; the teacher logit is kept only if `teacher_applies`."""
        y_a = int(self.labels[doc])
        cs = self.chunk_size
        n_tok = len(toks)
        n_full = n_tok // cs
        rem = n_tok % cs
        n_chunks = min(max(n_full + int(rem >= self.min_tail), 1), self.max_chunks)
        copy_n = min(n_tok, n_chunks * cs)

        grid = np.full(n_chunks * cs, self.pad_id, dtype=np.int32)
        c_grid = np.full(n_chunks * cs, -100, dtype=np.int64)
        w_grid = np.zeros(n_chunks * cs, dtype=np.float32)
        if copy_n > 0:
            grid[:copy_n] = toks[:copy_n]
            c_grid[:copy_n] = tok_cls[:copy_n]
            w_grid[:copy_n] = tok_sw[:copy_n]

        grid = grid.reshape(n_chunks, cs)
        c_grid = c_grid.reshape(n_chunks, cs)
        w_grid = w_grid.reshape(n_chunks, cs)

        if copy_n > 0:
            tc = tok_cls[:copy_n]
            true_f_ai = float((0.5 * (tc == 1).sum() + 1.0 * (tc == 2).sum()) / copy_n)
        else:
            true_f_ai = float(self.doc_f_ai[doc]) if self.doc_f_ai is not None else float(y_a)
        doc_target = float(y_a) if is_pure else true_f_ai
        t_logit = (
            float(self.teacher_doc_logits[doc])
            if (is_pure and teacher_applies and self.teacher_doc_logits is not None)
            else float("nan")
        )
        return (
            grid,
            c_grid,
            w_grid,
            np.float32(doc_target),
            np.float32(true_f_ai),
            np.bool_(is_pure),
            np.float32(t_logit),
        )


class PackedSpanCollate:
    """Packs only the real chunks of a batch into one `[N, L]` pool, skipping compute on empty slots."""

    def __init__(self, max_chunks: int, pad_id: int) -> None:
        """Build a collate function for windows of at most `max_chunks` chunks."""
        self.max_chunks = max_chunks
        self.pad_id = pad_id

    def __call__(self, batch: list[SpanSample]) -> tuple[torch.Tensor, ...]:
        """Collate windows into the packed tensors the training loop reads."""
        bsz = len(batch)
        n_real = sum(b[0].shape[0] for b in batch)
        n_pad = ((n_real + 63) // 64) * 64
        cs = batch[0][0].shape[1]

        flat_ids = np.full((n_pad, cs), self.pad_id, dtype=np.int32)
        flat_cls = np.full((n_pad, cs), -100, dtype=np.int64)
        flat_tw = np.zeros((n_pad, cs), dtype=np.float32)
        doc_chunk_idx = np.zeros((bsz, self.max_chunks), dtype=np.int32)
        chunk_mask = np.zeros((bsz, self.max_chunks), dtype=np.bool_)
        chunk_f_ai = np.zeros((bsz, self.max_chunks), dtype=np.float32)
        chunk_mixed = np.zeros((bsz, self.max_chunks), dtype=np.float32)

        pos = 0
        for i, (ch, c_cls, cw, _, _, _, _) in enumerate(batch):
            nc = ch.shape[0]
            flat_ids[pos : pos + nc] = ch
            flat_cls[pos : pos + nc] = c_cls
            flat_tw[pos : pos + nc] = cw
            doc_chunk_idx[i, :nc] = np.arange(pos, pos + nc, dtype=np.int32)
            chunk_mask[i, :nc] = True

            real = (c_cls >= 0).astype(np.float32)
            denom = np.maximum(real.sum(axis=1), 1.0)
            s0 = (c_cls == 0).sum(axis=1) / denom
            s1 = (c_cls == 1).sum(axis=1) / denom
            s2 = (c_cls == 2).sum(axis=1) / denom
            chunk_f_ai[i, :nc] = 0.5 * s1 + s2
            non_dom = 1.0 - np.maximum(np.maximum(s0, s1), s2)
            chunk_mixed[i, :nc] = (non_dom > 0.15).astype(np.float32)
            pos += nc

        doc_y = np.array([b[3] for b in batch], dtype=np.float32)
        true_f_ai = np.array([b[4] for b in batch], dtype=np.float32)
        is_pure = np.array([b[5] for b in batch], dtype=np.bool_)
        t_logit = np.array([b[6] for b in batch], dtype=np.float32)
        return (
            torch.from_numpy(flat_ids),
            torch.from_numpy(flat_cls),
            torch.from_numpy(flat_tw),
            torch.from_numpy(doc_chunk_idx),
            torch.from_numpy(chunk_mask),
            torch.from_numpy(chunk_f_ai),
            torch.from_numpy(chunk_mixed),
            torch.from_numpy(doc_y),
            torch.from_numpy(true_f_ai),
            torch.from_numpy(is_pure),
            torch.from_numpy(t_logit),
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
