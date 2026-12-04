# training

Trains the ConvLex detector in PyTorch and exports it for the Rust crates. The model is embedded in
`crates/is-it-slop-model/model/`; nothing is downloaded at build time.

```text
curation (data/<v>/*.parquet)
  -> training prepare    tokenize the splits with the Rust tokenizer into ragged caches
  -> training train      ConvLex with same-domain CutMix and per-token supervision
  -> training export     calibrate, then write the files the crate embeds
  -> just training::evaluate   check the exported model in Burn on the splits
```

torch is an extra so that `uv sync --all-packages` (CI) does not install a CUDA build. On the
training machine: `uv sync --package training --extra torch`.

## Commands

```sh
just pytraining::prepare data/5.5.0 /path/to/cache
just pytraining::train --name run --cache-dir /path/to/cache --runs-dir /path/to/runs
just pytraining::export /path/to/runs/run/best_val.pt /path/to/cache
```

`train` defaults are the recipe of the shipped model (run 29): a 160-wide trunk, 10 epochs, an EMA
of the weights from epoch 4, and distillation from a teacher's logits if `--teacher-logits` is
given. The teacher (an MLP on character features) is not part of this package, so a retrain
without it will not match the shipped weights exactly.

`export` writes `model.f16.safetensors`, `model_config.json`, `encoder_config.json` and
`calibration.json` (see `calibrate.py` for what each number is and how it is fitted). It also
checks that storing f16 does not move the validation AUC. Bump `MODEL_VERSION` in
`crates/is-it-slop-model/build.rs` when the weights change, and keep the f32 `model.safetensors`
(`--reference-dir`) for the GitHub release.

## Checks against Rust

- `training parity tiny` rewrites the committed fixtures of `crates/is-it-slop-model/tests`; the
  Rust tests must reproduce them to 1e-4.
- `training parity real` does the same for a trained checkpoint on real holdout documents (the
  ignored test in the same file).

## The tokenizer

`joint-32k` was trained once and is committed in `crates/is-it-slop-preprocessing/assets/`.
`training tokenizer` retrains it to reproduce or audit it, and `tests/test_training.py` pins the
SHA-256 of the shipped file. Whether two training runs give byte-identical output has not been
tested.
