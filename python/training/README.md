# training

Trains the ConvLex detector in PyTorch and exports it for the Rust crates. The model is embedded in `crates/is-it-slop-model/model/`; nothing is downloaded at build time.

```text
curation (data/<v>/*.parquet)
  -> training prepare    tokenize the splits with the Rust tokenizer into ragged caches
  -> training train      ConvLex with same-domain CutMix and per-token supervision
  -> training export     calibrate, then write the files the crate embeds
  -> just eval::evaluate       check the exported model in Burn on the splits
```

torch is not in the default set, so `uv sync --all-packages` installs no torch. Pick the build with an extra: `uv sync --package training --extra cu135` on a CUDA machine (Linux, Windows), `--extra cpu` elsewhere and in CI. The two extras are exclusive and come from the PyTorch indexes configured in `pyproject.toml`.

## Commands

```sh
just pytraining::prepare data/6.0.0 /path/to/cache
just pytraining::train --name run --cache-dir /path/to/cache --runs-dir /path/to/runs
just pytraining::export /path/to/runs/run/best_val.pt /path/to/cache
```

`train` defaults follow the shipped `ConvLex` shape: a 288-wide trunk (`hidden=384`), 16 epochs, an EMA of the weights from epoch 4, 3-class per-token supervision with short-span CutMix, 5% of windows swapped for a 16-96 token document prefix, and distillation from teacher logits if `--teacher-logits` is given.

`export` writes `model.f16.safetensors`, `model_config.json`, `encoder_config.json` and `calibration.json` (see `calibrate.py` for what each number is and how it is fitted, always on the validation split). It also checks that storing f16 does not move the validation AUC. Bump `MODEL_VERSION` in `crates/is-it-slop-model/build.rs` when the weights change, and keep the f32 `model.safetensors` (`--reference-dir`) for the GitHub release.

## Checks against Rust

- `training parity tiny` rewrites the committed fixtures of `crates/is-it-slop-model/tests`; the Rust tests must reproduce them to 1e-4.
- `training parity real` does the same for a trained checkpoint on real holdout documents (the ignored test in the same file).

## The tokenizer

`joint-32k` was trained once and is committed in `crates/is-it-slop-preprocessing/assets/`. `training tokenizer` retrains it: pass the curated splits plus the three original hard-negative/mirror parquet files (`hard_negatives_r1_pairs.parquet`, `r2_api_mirror_pairs.parquet`, `r2_basalt_mirror_pairs.parquet`) with repeated `--hn-parquet`. `tests/test_tokenizer.py` pins the SHA-256 of the shipped file; with those inputs and `tokenizers==0.23.3`, retraining reproduces the same hash.
