"""Command line: `training prepare`, `train`, `export`, `parity` and `tokenizer`.

torch is an optional extra: the imports are lazy, so `prepare` and `tokenizer` run without it.
"""

import argparse
from pathlib import Path

lazy import numpy as np
lazy import polars as pl
lazy import torch

from training.config import ModelConfig
from training.paths import FIXTURES, REPO
lazy from training.calibrate import fit_calibration
lazy from training.data import boundary_lut, build_synthetic_hybrid_eval
lazy from training.export import export, half_precision_cost
lazy from training.model import ConvLex
lazy from training.parity import real, tiny
lazy from training.prepare import prepare
lazy from training.tokenizer import rebuild
lazy from training.train import train

CALIBRATION_SUITE_SEED = 999
"""Seed of the validation splice suite the token thresholds are fitted on. Each threshold is a 5% tail of
a few hundred pure documents, so another seed moves them noticeably; keep it to reproduce a shipped file."""


def default_device() -> str:
    """CUDA when torch can see a GPU, else the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_split(cache: Path, split: str) -> tuple[np.ndarray, np.ndarray]:

    return np.load(cache / f"{split}.joint32k.ids.npy", mmap_mode="r"), np.load(cache / f"{split}.joint32k.offsets.npy")


def run_export(args: argparse.Namespace) -> None:
    """Calibrate a checkpoint and write the files the Rust crate embeds."""
    device = torch.device(args.device or default_device())
    fallback = ModelConfig(trunk_dim=args.trunk_dim, hidden=args.hidden, max_chunks=args.max_chunks)
    model, config = ConvLex.from_checkpoint(args.checkpoint, device=device, fallback=fallback)

    cache = args.cache_dir
    val_ids, val_offsets = _load_split(cache, "validation")
    val_labels = np.load(cache / "validation.labels.npy")
    val_meta = pl.read_parquet(cache / "validation.meta.parquet")
    suite = build_synthetic_hybrid_eval(
        val_ids,
        val_offsets,
        val_meta,
        boundary_lut(config.n_embeddings),
        chunk_size=config.chunk_size,
        seed=CALIBRATION_SUITE_SEED,
    )

    calibration = fit_calibration(model, (val_ids, val_offsets, val_labels), suite, device)
    print(calibration)
    half = export(model, config, calibration, args.out, args.reference_dir)

    # Storing f16 must not move the model: check on a stratified slice of validation.
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(val_labels), size=min(args.check_docs, len(val_labels)), replace=False))
    lengths = val_offsets[pick + 1] - val_offsets[pick]
    sub_offsets = np.concatenate([[0], np.cumsum(lengths)])
    sub_ids = np.concatenate([val_ids[val_offsets[i] : val_offsets[i + 1]] for i in pick])
    shift, auc_change = half_precision_cost(model, half, (sub_ids, sub_offsets, val_labels[pick]), device)
    print(f"f16 storage: largest logit shift {shift:.4f}, AUC change {auc_change:+.6f}")


def run_prepare(args: argparse.Namespace) -> None:
    """Tokenize the curated splits into the caches training reads."""
    prepare(args.data_dir, args.cache_dir)


def run_tokenizer(args: argparse.Namespace) -> None:
    """Retrain the joint-32k tokenizer, to reproduce or audit the shipped one."""
    print(rebuild(args.data_dir, args.out, args.hn_parquets, hn_repo=args.hn_repo, json_out=args.json_out))


def run_train(args: argparse.Namespace) -> None:
    """Train one model; see `training.train`."""
    args.device = args.device or default_device()
    train(args)


def run_parity_tiny(args: argparse.Namespace) -> None:
    """Write a small random-weight model and padded documents that exercise every masking path."""
    tiny(args)


def run_parity_real(args: argparse.Namespace) -> None:
    """Write a trained checkpoint and 32 holdout documents, spread over the length distribution."""
    real(args)


def main() -> None:
    """Entry point of the `training` command."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help=run_prepare.__doc__)
    prep.add_argument("--data-dir", type=Path, required=True, help="the curated splits (train.parquet, ...)")
    prep.add_argument("--cache-dir", type=Path, required=True)
    prep.set_defaults(run=run_prepare)

    tok = sub.add_parser("tokenizer", help=run_tokenizer.__doc__)
    tok.add_argument("--data-dir", type=Path, required=True)
    tok.add_argument(
        "--hn-parquet",
        dest="hn_parquets",
        type=Path,
        action="append",
        default=[],
        help="local hard-negative/mirror parquet with a text column; repeat if passing multiple files",
    )
    tok.add_argument(
        "--hn-repo",
        default=None,
        help="Hugging Face dataset repo containing data/hard_negative_mirrors.parquet (e.g. BobBurgers/is-it-slop-synthetic)",
    )
    tok.add_argument("--out", type=Path, required=True)
    tok.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="optional path to also write the Hugging Face tokenizers JSON alongside --out",
    )
    tok.set_defaults(run=run_tokenizer)

    fit = sub.add_parser("train", help=run_train.__doc__)
    fit.add_argument("--name", required=True)
    fit.add_argument("--cache-dir", type=Path, required=True, help="the output of `training prepare`")
    fit.add_argument("--runs-dir", type=Path, required=True, help="checkpoints, metrics and TensorBoard logs go here")
    fit.add_argument("--teacher-logits", type=Path, help="a .npy of teacher logits over the train split, to distil")
    fit.add_argument("--device", help="a torch device (default: cuda if available, else cpu)")
    fit.add_argument("--chunk-size", type=int, default=ModelConfig.chunk_size)
    fit.add_argument("--max-chunks", type=int, default=ModelConfig.max_chunks)
    fit.add_argument("--embed-dim", type=int, default=ModelConfig.embed_dim)
    fit.add_argument("--trunk-dim", type=int, default=ModelConfig.trunk_dim)
    fit.add_argument("--hidden", type=int, default=ModelConfig.hidden)
    fit.add_argument("--p-cross", type=float, default=0.22)
    fit.add_argument("--p-short-cross", type=float, default=0.08)
    fit.add_argument("--p-same", type=float, default=0.10)
    fit.add_argument(
        "--p-short-crop", type=float, default=0.05, help="share of windows replaced by a 16-96 token document prefix"
    )
    fit.add_argument("--pos-loss-weight", type=float, default=0.45)
    fit.add_argument("--frac-loss-weight", type=float, default=0.20)
    fit.add_argument("--chunk-loss-weight", type=float, default=0.30)
    fit.add_argument("--mixed-loss-weight", type=float, default=0.15)
    fit.add_argument("--aa-weight", type=float, default=1.15)
    fit.add_argument("--epochs", type=int, default=16)
    fit.add_argument("--batch-size", type=int, default=256)
    fit.add_argument("--lr", type=float, default=1.4e-3)
    fit.add_argument("--wd", type=float, default=0.01)
    fit.add_argument("--embed-wd", type=float, default=0.0)
    fit.add_argument("--dropout", type=float, default=ModelConfig.dropout)
    fit.add_argument("--spatial-dropout", type=float, default=ModelConfig.spatial_dropout)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--val-every-limit", type=int, default=50_000)
    fit.add_argument("--distill-alpha", type=float, default=0.40)
    fit.add_argument("--distill-temp", type=float, default=2.5)
    fit.add_argument("--ema-decay", type=float, default=0.999, help="weight EMA, averaged from epoch 4; 0 disables")
    fit.add_argument("--compile", action="store_true")
    fit.set_defaults(run=run_train)

    exp = sub.add_parser("export", help=run_export.__doc__)
    exp.add_argument("--checkpoint", type=Path, required=True)
    exp.add_argument("--cache-dir", type=Path, required=True, help="the tokenized splits: validation.*")
    exp.add_argument("--out", type=Path, default=REPO / "crates/is-it-slop-model/model")
    exp.add_argument("--reference-dir", type=Path, help="also write the f32 weights here")
    exp.add_argument("--trunk-dim", type=int, default=ModelConfig.trunk_dim)
    exp.add_argument("--hidden", type=int, default=ModelConfig.hidden)
    exp.add_argument("--max-chunks", type=int, default=ModelConfig.max_chunks, help="the training window")
    exp.add_argument("--check-docs", type=int, default=20_000)
    exp.add_argument("--device", help="a torch device (default: cuda if available, else cpu)")
    exp.set_defaults(run=run_export)

    parity = sub.add_parser("parity", help="write reference outputs for the Rust parity tests")
    parity_sub = parity.add_subparsers(dest="mode", required=True)
    parity_tiny = parity_sub.add_parser("tiny", help=run_parity_tiny.__doc__)
    parity_tiny.add_argument("--out-dir", type=Path, default=FIXTURES)
    parity_tiny.set_defaults(run=run_parity_tiny)
    parity_real = parity_sub.add_parser("real", help=run_parity_real.__doc__)
    parity_real.add_argument("--checkpoint", type=Path, required=True)
    parity_real.add_argument("--cache-dir", type=Path, required=True)
    parity_real.add_argument("--out-dir", type=Path, required=True)
    parity_real.add_argument("--trunk-dim", type=int, default=ModelConfig.trunk_dim)
    parity_real.add_argument("--hidden", type=int, default=ModelConfig.hidden)
    parity_real.set_defaults(run=run_parity_real)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
