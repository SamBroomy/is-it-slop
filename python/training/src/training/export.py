"""Write a trained checkpoint as the files `crates/is-it-slop-model` embeds.

    model.f16.safetensors   the weights, half precision, keyed by the PyTorch module paths
    model_config.json       the network's shape (Rust `ConvLexConfig`)
    encoder_config.json     how text becomes ids (Rust `DocumentEncoder::from_bundle`)
    calibration.json        the decision contract, see `calibrate`

The f32 weights are written to `model.safetensors` next to them if `reference_dir` is given; they
are the canonical copy and are published as a release asset rather than committed.
"""

from __future__ import annotations

import json
import tomllib
from typing import TYPE_CHECKING

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score

from training.evaluate import eval_docs_span
from training.paths import REPO

if TYPE_CHECKING:
    from pathlib import Path

    from training.calibrate import Calibration
    from training.config import ModelConfig
    from training.model import ConvLex

TOKENIZER = "joint-32k"
VOCAB_SIZE = 32_768
MIN_FILL = 0.10


def preprocessing_version() -> str:
    """Return the version of the Rust preprocessing crate, which the shipped encoder config must name."""
    cargo = tomllib.loads((REPO / "Cargo.toml").read_text(encoding="utf-8"))
    return cargo["workspace"]["package"]["version"]


def encoder_config(config: ModelConfig) -> dict[str, object]:
    """Return the `encoder_config.json` of a model trained on `config`'s chunking."""
    return {
        "preprocessing_version": preprocessing_version(),
        "tokenizer": TOKENIZER,
        "chunk_size": config.chunk_size,
        "max_chunks_seen_in_training": config.max_chunks,
        "min_fill": MIN_FILL,
        "overlap": 0,
        "vocab_size": VOCAB_SIZE,
        "pad_id": config.pad_id,
    }


def half_precision_cost(
    model: ConvLex,
    half_state: dict[str, torch.Tensor],
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
) -> tuple[float, float]:
    """How far storing the weights in f16 moves the model: the largest logit shift and the AUC change."""
    ids, offsets, labels = validation
    args = (ids, offsets, model.chunk_size, model.pad_id, device)
    full = eval_docs_span(model, *args).doc_logits
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.float() for k, v in half_state.items()})
    half = eval_docs_span(model, *args).doc_logits
    model.load_state_dict(saved)
    return float(np.abs(full - half).max()), float(roc_auc_score(labels, half) - roc_auc_score(labels, full))


def export(
    model: ConvLex, config: ModelConfig, calibration: Calibration, out_dir: Path, reference_dir: Path | None = None
) -> dict[str, torch.Tensor]:
    """Write the shipped files to `out_dir`; returns the f16 state dict for checking."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    half = {k: v.to(torch.float16) for k, v in state.items()}
    save_file(half, out_dir / "model.f16.safetensors")
    if reference_dir is not None:
        reference_dir.mkdir(parents=True, exist_ok=True)
        save_file(state, reference_dir / "model.safetensors")

    (out_dir / "model_config.json").write_text(json.dumps(config.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    (out_dir / "encoder_config.json").write_text(json.dumps(encoder_config(config), indent=2) + "\n", encoding="utf-8")
    calibration.write(out_dir / "calibration.json")
    return half
