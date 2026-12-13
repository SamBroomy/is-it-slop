"""Reference outputs for the Rust parity tests of `crates/is-it-slop-model`.

    training parity tiny
    training parity real --checkpoint run/best_val.pt --cache-dir cache --out-dir /tmp/conv_lex_parity

`tiny` writes a small random-weight model to the Rust crate's `tests/fixtures/` (committed). `real`
writes a trained checkpoint and 32 real holdout documents to `--out-dir` (too large to commit).

Each `<name>.weights.safetensors` is the PyTorch `state_dict` as is; each `<name>.parity.safetensors`
holds `ids` `[docs, chunks, chunk_size]` and the model's float32 `doc_logits`,
`chunk_bucket_logits`, `chunk_mixed_logits`, `chunk_mask` and `pos_logits`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .export import REPO
from .model import ConvLex, ModelConfig

if TYPE_CHECKING:
    import argparse
    from pathlib import Path

FIXTURES = REPO / "crates/is-it-slop-model/tests/fixtures"
SAMPLE_DOCS = 32
MIN_FILL = 0.10
MAX_CHUNKS = 32


def randomise(model: torch.nn.Module) -> None:
    """Make every 1-D parameter (biases, layer norm scales) non-trivial so no step is a no-op."""
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:
                p.add_(0.2 * torch.randn_like(p))


def write(out_dir: Path, name: str, model: ConvLex, ids: torch.Tensor) -> np.ndarray:
    """Write `model`'s weights and its outputs on `ids`; returns the document logits."""
    model.eval()
    with torch.no_grad():
        doc, buckets, mixed, _, pos, chunk_mask = model(ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.detach().contiguous() for k, v in model.state_dict().items()}, out_dir / f"{name}.weights.safetensors"
    )
    save_file(
        {
            "ids": ids.to(torch.int32).contiguous(),
            "doc_logits": doc.float().contiguous(),
            "chunk_bucket_logits": buckets.float().contiguous(),
            "chunk_mixed_logits": mixed.float().contiguous(),
            "chunk_mask": chunk_mask.to(torch.int32).contiguous(),
            "pos_logits": pos.float().contiguous(),
        },
        out_dir / f"{name}.parity.safetensors",
    )
    return doc.float().numpy()


def tiny(args: argparse.Namespace) -> None:
    """Write a small random-weight model and padded documents that exercise every masking path."""
    config = ModelConfig(n_embeddings=41, embed_dim=8, trunk_dim=16, hidden=32, chunk_size=24)
    pad = config.pad_id

    # Documents of 72, 30, 0, 1 and 50 real tokens, plus one with padding scattered inside: full
    # chunks, a partial chunk, all-pad chunks and an empty document.
    gen = torch.Generator().manual_seed(1)
    ids = torch.full((6, 3, config.chunk_size), pad, dtype=torch.long)
    flat = ids.view(6, -1)
    for doc, n_real in enumerate([72, 30, 0, 1, 50]):
        flat[doc, :n_real] = torch.randint(0, pad, (n_real,), generator=gen)
    flat[5, :60] = torch.randint(0, pad, (60,), generator=gen)
    flat[5, torch.randperm(60, generator=gen)[:12]] = pad

    torch.manual_seed(0)
    model = ConvLex(config)
    randomise(model)
    logits = write(args.out_dir, "conv_lex", model, ids)
    print(f"conv_lex: doc_logits {logits[:6].tolist()}")


def real(args: argparse.Namespace) -> None:
    """Write a trained checkpoint and 32 holdout documents, spread over the length distribution."""
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        state = raw["state_dict"]
        config = (
            ModelConfig.from_dict(raw["config"])
            if "config" in raw
            else ModelConfig(trunk_dim=args.trunk_dim, hidden=args.hidden)
        )
    else:
        state = raw
        config = ModelConfig(trunk_dim=args.trunk_dim, hidden=args.hidden)
    model = ConvLex(config)
    model.load_state_dict(state)

    token_ids = np.load(args.cache_dir / "holdout.joint32k.ids.npy", mmap_mode="r")
    offsets = np.load(args.cache_dir / "holdout.joint32k.offsets.npy")
    lengths = offsets[1:] - offsets[:-1]
    picked = np.linspace(0, len(lengths) - 1, SAMPLE_DOCS).astype(int)

    size = config.chunk_size
    n_chunks = np.clip(np.maximum(lengths // size + ((lengths % size) >= MIN_FILL * size), 1), 1, MAX_CHUNKS)
    most = int(n_chunks[picked].max())
    grid = np.full((len(picked), most * size), config.pad_id, dtype=np.int64)
    for row, doc in enumerate(picked):
        n = min(int(lengths[doc]), int(n_chunks[doc]) * size)
        grid[row, :n] = token_ids[offsets[doc] : offsets[doc] + n]
    ids = torch.from_numpy(grid.reshape(len(picked), most, size))

    ours = write(args.out_dir, "conv_lex_real", model, ids)
    (args.out_dir / "conv_lex_real.config.json").write_text(json.dumps(config.to_json_dict()))
    logits_path = args.checkpoint.parent / "holdout_logits_best_val.npy"
    if logits_path.exists():
        saved = np.load(logits_path)[picked]
        print(f"max |fp32 cpu - saved bf16 gpu| = {np.abs(ours - saved).max():.4f}")
    check = load_file(args.out_dir / "conv_lex_real.parity.safetensors")
    print(
        f"chunks per document in the sample: {sorted(set(n_chunks[picked].tolist()))}, ids {tuple(check['ids'].shape)}"
    )
