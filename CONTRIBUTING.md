# Contributing

## Layout

```text
crates/
├── is-it-slop-preprocessing/  # cleaner, joint-32k tokenizer, chunking (also PyO3 bindings for training)
├── is-it-slop-model/          # ConvLexV2 in Burn, plus the trained weights, config and calibration
├── is-it-slop/                # pipeline, predictions, token shares and spans
├── is-it-slop-cli/            # the command line
└── is-it-slop-eval/           # evaluation and calibration checks of the exported model
python/
├── is-it-slop/                # PyO3 bindings (PyPI package)
├── preprocessing/             # cleaner and tokenizer for the data pipeline
├── curation/                  # builds the datasets
└── training/                  # trains and exports the model
c/                             # C99 ABI bindings (`is-it-slop-c`)
kotlin/                        # Kotlin/JVM `:core` + Android `:android` AAR (`is-it-slop-kotlin`)
js/
├── wasm/                      # WebAssembly JS/TS bindings (`is-it-slop-wasm`)
└── node/                      # Native Node-API addon (`is-it-slop-node`)
```

## Development

Run these from `nix develop` (or direnv). The default shell has every tool except the Android SDK, whose recipes enter `nix develop .#android` when its tools are not on PATH. Each module's tools are declared in its `devshell.nix` (`kotlin/`, `js/`) and composed in `flake.nix`. `just --list` shows every recipe, and `just --list <module>` the ones in a module.

```bash
# Install the pinned nightly rustfmt, the Python dependencies and the git hooks
just bootstrap

# Build the CLI as releases do
just cli::build

# Format every source
just fmt

# Lint every source (the commit-stage hooks)
just lint

# Test Rust and every binding
just test

# Lint, the pre-push hooks, and every binding, curation and training test
just check

# Evaluate the embedded model on a dataset
just eval::evaluate --data-dir data/7.0.0
```

Each binding has its own recipes: `just python::test`, `just js::test`, `just kotlin::test` and `just c::test`.

## Releases

Package registries and release channels are in [`docs/publishing.md`](docs/publishing.md). The workflows and the checklist to run before tagging are in [`.github/workflows/README.md`](.github/workflows/README.md).
