# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "safetensors", "polars", "scikit-learn", "tensorboard"]
# ///
"""Writes the PyTorch reference outputs the Burn `ConvLex` parity tests compare against.

The reference model is `HierarchicalSlopNet(arch="conv_lex")` in `train_exp.py` and `ConvLexSpan`
in `train_span_exp.py`, both from the experiments checkout given by `--reference-dir`.

    uv run --script generate.py tiny --reference-dir ~/src/scratch/is-it-slop-experiments
    uv run --script generate.py real --reference-dir ~/src/scratch/is-it-slop-experiments \
        --checkpoint runs/16_j32k_c256_conv_lex/best_val.pt --out-dir /tmp/conv_lex_parity

`tiny` writes small random-weight models to `../fixtures/` (committed). `real` writes the trained
checkpoint and 32 real holdout documents to `--out-dir` (too large to commit).

Each `*.weights.safetensors` is the PyTorch `state_dict` as is; each `*.parity.safetensors` holds
`ids` `[docs, chunks, chunk_size]` and the model's float32 `doc_logits`, `chunk_logits`,
`chunk_mask` and, for models with a position head, `pos_logits`.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent


def load_reference(reference_dir: Path):
    sys.path.insert(0, str(reference_dir))
    import train_exp
    import train_span_exp

    return train_exp, train_span_exp


def randomise(model: torch.nn.Module) -> None:
    """Make every 1-D parameter (biases, layer norm scales) non-trivial so no step is a no-op."""
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:
                p.add_(0.2 * torch.randn_like(p))


def run_plain(model, ids):
    doc, chunk, chunk_mask, _ = model(ids)
    return {"doc_logits": doc, "chunk_logits": chunk, "chunk_mask": chunk_mask}


def run_span(model, ids):
    doc, chunk, _, pos, chunk_mask = model(ids)
    return {"doc_logits": doc, "chunk_logits": chunk, "chunk_mask": chunk_mask, "pos_logits": pos}


def write(out_dir: Path, name: str, model, ids: torch.Tensor, run) -> None:
    model.eval()
    with torch.no_grad():
        outputs = run(model, ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    save_file(weights, out_dir / f"{name}.weights.safetensors")
    parity = {"ids": ids.to(torch.int32).contiguous()}
    for key, value in outputs.items():
        parity[key] = (value.to(torch.int32) if value.dtype == torch.bool else value.float()).contiguous()
    save_file(parity, out_dir / f"{name}.parity.safetensors")
    print(f"{name}: doc_logits {outputs['doc_logits'].flatten()[:6].tolist()}")


def tiny(args: argparse.Namespace) -> None:
    train_exp, train_span_exp = load_reference(args.reference_dir)
    n_embeddings, embed_dim, trunk_dim, hidden, chunk_size = 41, 8, 16, 32, 24
    pad = n_embeddings - 1

    # Documents of 72, 30, 0, 1 and 50 real tokens, plus one with padding scattered inside, so
    # every masking path runs: full chunks, a partial chunk, all-pad chunks, an empty document.
    g = torch.Generator().manual_seed(1)
    ids = torch.full((6, 3, chunk_size), pad, dtype=torch.long)
    flat = ids.view(6, -1)
    for doc, n_real in enumerate([72, 30, 0, 1, 50]):
        flat[doc, :n_real] = torch.randint(0, pad, (n_real,), generator=g)
    flat[5, :60] = torch.randint(0, pad, (60,), generator=g)
    flat[5, torch.randperm(60, generator=g)[:12]] = pad

    torch.manual_seed(0)
    plain = train_exp.HierarchicalSlopNet(
        "conv_lex", n_embeddings, embed_dim, pad, chunk_size, hidden=hidden, trunk_dim=trunk_dim
    )
    randomise(plain)
    write(args.out_dir, "conv_lex_plain", plain, ids, run_plain)

    torch.manual_seed(0)
    span = train_span_exp.ConvLexSpan(
        n_embeddings, embed_dim, pad, chunk_size, hidden=hidden, trunk_dim=trunk_dim, multiscale_pos=True
    )
    randomise(span)
    write(args.out_dir, "conv_lex_pos", span, ids, run_span)


def real(args: argparse.Namespace) -> None:
    train_exp, train_span_exp = load_reference(args.reference_dir)
    cache = args.reference_dir / "cache"
    pad, chunk_size, max_chunks, min_fill = 32_768, 256, 32, 0.10

    if args.span:
        model = train_span_exp.ConvLexSpan(
            pad + 1, 64, pad, chunk_size, hidden=256, trunk_dim=args.trunk_dim, multiscale_pos=True
        )
        name, run = "conv_lex_real_pos", run_span
    else:
        model = train_exp.HierarchicalSlopNet("conv_lex", pad + 1, 64, pad, chunk_size, hidden=256, trunk_dim=args.trunk_dim)
        name, run = "conv_lex_real", run_plain
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))

    token_ids = np.load(cache / "holdout.joint32k.ids.npy", mmap_mode="r")
    offsets = np.load(cache / "holdout.joint32k.offsets.npy")
    lengths = offsets[1:] - offsets[:-1]
    # Evenly spaced documents, so the sample spans the length distribution.
    picked = np.linspace(0, len(lengths) - 1, args.n_docs).astype(int)

    # The same chunking as the reference's full-document evaluation.
    n_chunks = np.clip(
        np.maximum(lengths // chunk_size + ((lengths % chunk_size) >= min_fill * chunk_size), 1), 1, max_chunks
    )
    c = int(n_chunks[picked].max())
    grid = np.full((len(picked), c * chunk_size), pad, dtype=np.int64)
    for row, doc in enumerate(picked):
        n = min(int(lengths[doc]), int(n_chunks[doc]) * chunk_size)
        grid[row, :n] = token_ids[offsets[doc] : offsets[doc] + n]
    ids = torch.from_numpy(grid.reshape(len(picked), c, chunk_size))

    write(args.out_dir, name, model, ids, run)

    # Sanity check: the training run's own logits (bf16, GPU) should track the fp32 CPU ones.
    saved = np.load(args.checkpoint.parent / "holdout_logits_best_val.npy")[picked]
    ours = load_file(args.out_dir / f"{name}.parity.safetensors")["doc_logits"].numpy()
    print(f"chunks per document in the sample: {sorted(set(n_chunks[picked].tolist()))}")
    print(f"max |fp32 cpu - saved bf16 gpu| = {np.abs(ours - saved).max():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--reference-dir", type=Path, required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub_tiny = sub.add_parser("tiny", parents=[common])
    sub_tiny.add_argument("--out-dir", type=Path, default=HERE.parent / "fixtures")
    sub_tiny.set_defaults(run=tiny)
    sub_real = sub.add_parser("real", parents=[common])
    sub_real.add_argument("--checkpoint", type=Path, required=True)
    sub_real.add_argument("--out-dir", type=Path, required=True)
    sub_real.add_argument("--n-docs", type=int, default=32)
    sub_real.add_argument("--trunk-dim", type=int, default=128)
    sub_real.add_argument("--span", action="store_true", help="the checkpoint is a ConvLexSpan (has a position head)")
    sub_real.set_defaults(run=real)
    args = parser.parse_args()
    args.reference_dir = args.reference_dir.expanduser().resolve()
    if hasattr(args, "checkpoint"):
        args.checkpoint = args.reference_dir / args.checkpoint if not args.checkpoint.is_absolute() else args.checkpoint
    args.run(args)


if __name__ == "__main__":
    main()
