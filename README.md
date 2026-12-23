<!-- markdownlint-disable MD041 -->
<div align=center>
<img src="https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/pink-307853.svg" alt="pigs love slop" width="350"/>

[![Crates.io](https://img.shields.io/crates/v/is-it-slop?style=for-the-badge)](https://crates.io/crates/is-it-slop)
[![Crates.io Downloads](https://img.shields.io/crates/d/is-it-slop?style=for-the-badge&label=crates.io%20downloads)](https://crates.io/crates/is-it-slop)
[![Docs.rs](https://img.shields.io/docsrs/is-it-slop?style=for-the-badge)](https://docs.rs/crate/is-it-slop/latest)

[![PyPI](https://img.shields.io/pypi/v/is-it-slop?style=for-the-badge)](https://pypi.org/project/is-it-slop/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/is-it-slop?style=for-the-badge&label=pypi%20downloads)](https://pypi.org/project/is-it-slop/)
[![License](https://img.shields.io/crates/l/is-it-slop?style=for-the-badge)](./LICENSE)

</div>

---

# is-it-slop

_**Unsure if the article you just read was AI generated slop?**_

`is-it-slop` is a small, fast, and accurate text classifier that detects AI-generated text. A small convolutional network over BPE tokens, run natively in Rust with Burn.

**No transformers, no Python runtime, and no GPU required. Just a single ~18 MB Rust binary with embedded model artifacts; GPU acceleration is optional.**

> Inspired by [Magika](https://github.com/google/magika) for serving a small, fast model in Rust.
>
> **New in 0.7:** replaces the v0.6 TF-IDF + ensemble pipeline with an 8.7 MB convolutional network (`ConvLexV2`) over a custom 32k BPE tokenizer (`joint-32k`), cutting the release binary by 3.6x (~18.6 MB vs 66.5 MB) while raising holdout AUC from 0.86 to 0.984. Adds full-document chunking with 3-state token spans, calibrated four-way verdicts, optional GPU acceleration (CUDA, ROCm, Metal, wgpu), static musl/ARM/RISC-V builds, and native Python, Node.js, WASM, Kotlin/JVM, Android, and C99 bindings.

## Features

- **Fast**: Rust-based multi-threaded preprocessing and inference; Flex scores single documents concurrently, while optional GPU builds batch on CUDA, ROCm, Metal, Vulkan or wgpu
- **Small**: an 8.7 MB model with no transformer stack; GPU acceleration is optional
- **Portable**: Single ~18 MB binary with embedded model and no Python runtime required
- **Accurate**: 0.995 AUC on the unseen validation slice and 0.984 on a holdout of benchmarks the model never saw (nine sources, many generators)
- **Long documents and mixed text**: reads every 256-token chunk, and reports the share of tokens that look AI, human or neither, with the spans behind them
- **Cross-platform**: macOS (ARM64, x86_64), Linux (x86_64, ARM64, ARMv7, RISC-V; glibc or static musl), Windows (x86_64, ARM64)
- **Multiple interfaces**: Command-line tool, Rust, Python, Kotlin/JVM & Android, C ABI, and JavaScript/TypeScript (WASM + native Node.js)

## Installation

### Command Line Tool

Pre-built binaries for every platform above are attached to each [GitHub Release](https://github.com/SamBroomy/is-it-slop/releases), along with a Windows `.msi` and Debian/Ubuntu `.deb` packages.

```shell
# Linux / macOS: installs to ~/.local/bin
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/SamBroomy/is-it-slop/releases/latest/download/is-it-slop-cli-installer.sh | sh
```

```powershell
# Windows: installs to ~/.local/bin
powershell -ExecutionPolicy Bypass -c "irm https://github.com/SamBroomy/is-it-slop/releases/latest/download/is-it-slop-cli-installer.ps1 | iex"
```

| Package manager | Command |
| --- | --- |
| Homebrew (macOS/Linux) | `brew install SamBroomy/is-it-slop/is-it-slop` |
| Scoop (Windows) | `scoop bucket add is-it-slop https://github.com/SamBroomy/scoop-is-it-slop` then `scoop install is-it-slop` |
| WinGet (Windows) | `winget install SamBroomy.IsItSlop` |
| Arch Linux (AUR) | `yay -S is-it-slop-bin` |
| Debian 12+ / Ubuntu 22.04+ | download the `.deb` from the release, then `sudo apt install ./is-it-slop_*.deb` (older releases: the static musl binary from the shell installer) |
| Nix | `nix run github:SamBroomy/is-it-slop -- "Your text here"` or `nix profile install github:SamBroomy/is-it-slop` |
| cargo-binstall | `cargo binstall is-it-slop-cli` |
| From source | `cargo install is-it-slop-cli --locked` |

### **Python** (CLI + library)

```shell
pip install is-it-slop
# or with uv:
uv tool install is-it-slop
# or run directly:
uvx is-it-slop "Your text here"
# or add to project:
uv add is-it-slop
```

### Libraries

```shell
cargo add is-it-slop             # Rust
npm install is-it-slop           # Node.js (native addon)
npm install is-it-slop-wasm      # browsers, Bun, Deno and edge runtimes
```

Kotlin/JVM (`io.github.sambroomy:is-it-slop`), Android (`io.github.sambroomy:is-it-slop-android`) and C (`is-it-slop-c`) are covered under [Kotlin / JVM & Android](#kotlin--jvm--android) and [C](#c). The model (~8.7 MB) is embedded in every binary and package, so nothing is downloaded at build or run time.

## Usage

```bash
$ is-it-slop -f gettysburg.txt

  Human       Clearly reads as human-written.

  Overall      ◆━━━━━━━━━━━━━━━━━━············─────    1% AI
                       27%                  85%
  Sentences    ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  100% human

  Structure    ─●──────────────────────────────────    3% AI
  Word choice  ●───────────────────────────────────    1% AI
               Human                             AI

  • The score (1.3% AI) is at or below the Human cutoff (26.6%).
  • Structure and word choice both read human.
```

Every row shares one axis, Human on the left and AI on the right. `Overall` is the calibrated score; the dotted middle band is too close to call. `Sentences` is how much of the text reads human, AI-assisted or AI. `Structure` and `Word choice` are the two signals behind the score; when their dots are far apart they disagree. The summary says whether the verdict is clear or a close call: near its cutoff, signals split, or short text. `--verbose` explains each row in place, `--quiet` keeps only the verdict, the score and warnings. Texts under 64 tokens calibrate much worse, and the output warns when the input is that short. Under 16 tokens the score barely separates human from AI, so the verdict is `Uncertain` with basis `too_short` and the summary says `Too short to judge`, though the score is still shown. The sentence shares and most AI-like sentences are left out of the pretty and agent views (JSON and JSONL keep the numbers). From 16 to 63 tokens a score between the cutoffs is `Uncertain` with the summary `Short text, inconclusive`; `--threshold` still forces AI or Human.

With several documents, the pretty output gives one row each and a summary (`--verbose` for full blocks). Inside a coding-agent harness the default switches to `-o agent`, ANSI-free `key: value` text for the agent to read; `IS_IT_SLOP_AGENT=1` or `0` forces it on or off for a whole environment, and `--agent`, `--no-agent` or `-o` override both (any other value of the variable is an error).

Output formats for scripts, selected with `-o`:

```bash
# Verdict only: Human, AI, Mixed or Uncertain
$ is-it-slop -f gettysburg.txt -o label
Human

# Bare AI probability for shell scripting
$ is-it-slop -f gettysburg.txt -o score
0.0134

# 1 for AI, 0 for Human, at --threshold (0.5 without it)
$ is-it-slop -f gettysburg.txt -o binary
0

# Tab-separated, with a header row
$ is-it-slop -f gettysburg.txt -o tsv
id	classification	basis	strength	ai_probability
gettysburg.txt	human	score	clear	0.0134

# JSON array of results, or one JSON object per line; rows carry a schema_version and the
# field names of the Python, Node and Kotlin `Analysis` (`ai_share`, `branch_gap`, `spans[].label`, ...)
$ is-it-slop -f gettysburg.txt -o json
$ is-it-slop -f gettysburg.txt -o jsonl

# Exit status instead of reading output: 0 = AI, 1 = Human only, 2 = error, 3 = Mixed, 4 = Uncertain
$ is-it-slop -f gettysburg.txt -e -o label
```

Inputs, with `-i` choosing how each splits into documents:

```bash
# One document per file ("-" reads stdin)
$ is-it-slop -f essay.txt -f draft.txt -o score

# One document per line
$ is-it-slop -f texts.txt -i lines

# JSON array of strings or {"id": ..., "text": ...} objects
$ is-it-slop -f texts.json -i json

# JSON lines in, JSON lines out; record ids pass through unchanged
$ cat texts.jsonl | is-it-slop -i jsonl -o jsonl
```

Documents that cannot be read or are blank are reported with their id: on stderr for the human-readable formats, as `{"status": "error", ...}` rows for `json` and `jsonl`. Other options:

```bash
# Custom classification threshold
$ is-it-slop "Your text" --threshold 0.7

# Pretty and agent output: every 256-token chunk with its AI score and text
$ is-it-slop -f essay.txt --chunks

# Mark the stretches of text that read as AI, AI-assisted or human (also adds spans to json and jsonl)
$ is-it-slop -f essay.txt --spans

# Colour: auto (default, honours NO_COLOR), always, never
$ is-it-slop "Your text" --color never

# Backend selection and accelerator controls
$ is-it-slop --backend-info
$ is-it-slop --backend cuda "Your text"          # auto, flex, cuda, rocm, metal, wgpu, vulkan
$ is-it-slop --no-cpu-fallback "Your text"       # fail instead of falling back with cooldown

# Pipeline tuning for batches (defaults: 256 per pass, up to 8 Flex or 2 accelerator workers, up to 4 readers)
$ is-it-slop -f texts.jsonl -i jsonl -o jsonl --batch-size 256 --threads 2 --readers 4

# Documents, tokens, scoring time and throughput on stderr as one key=value line, for any output format
$ is-it-slop -f texts.jsonl -i jsonl -o jsonl --stats
```

Without the flag, `--backend` reads `IS_IT_SLOP_BACKEND` and `--no-cpu-fallback` reads `IS_IT_SLOP_CPU_FALLBACK=0`. Values ignore case, a blank value counts as unset, and an unknown one is an error. The language bindings read the same variables for options left unset; the Rust library reads none of them (see `Backend::from_env`).

### How the options fit together

A run is four independent stages, and each takes its own options:

1. **Input**: a text argument, `-f` files or stdin (read once), split into documents by `-i`.
2. **Classify**: the calibrated four-way verdict by default, or a binary Human/AI verdict at `-t`.
3. **Render**: one output format, plus the options that format accepts.
4. **Exit**: standard exit codes, or verdict codes with `-e`.

Stages combine freely. Only the formats have rules:

| Format | For | Accepts |
|---|---|---|
| `pretty` | people at a terminal (default) | `-v`, `-q`, `--chunks`, `--spans`, `--color` |
| `agent` | coding agents (default inside one) | `-v`, `-q`, `--chunks`, `--spans` |
| `json`, `jsonl` | other programs | `--spans` |
| `tsv`, `label`, `score`, `binary` | shell scripts and spreadsheets | none |

`-q` excludes `--chunks` and `--spans`, and `--agent`/`--no-agent` cannot be combined with `-o`. Any other combination is rejected with exit code 2, before anything is read. `--color` only affects `pretty`.

Recommended settings:

```bash
# People: the default view, plus the marked text to see which parts read as AI
$ is-it-slop -f essay.txt --spans

# People, many documents: one row each, or -v for a full block each
$ is-it-slop -f a.txt -f b.txt -v

# Agents: nothing to set; -v adds explanations and every chunk's text
$ is-it-slop -f essay.txt

# Programs: JSON lines, with ids passed through
$ is-it-slop -f texts.jsonl -i jsonl -o jsonl

# Shell scripts: branch on the verdict, or a strict yes/no
$ is-it-slop -f essay.txt -o label -e
$ is-it-slop -f essay.txt -o binary -t 0.9
```

Run `is-it-slop --help` for all options.

### Python

```python
from is_it_slop import analyze

result = analyze("Your text here", spans=True, top_sentences=3)
print(result.classification.label)  # Human, AI, Mixed or Uncertain
print(f"AI: {result.ai_probability:.1%} ({result.basis}, {result.strength})")
```

See [`python/is-it-slop/`](python/is-it-slop/README.md) for the full Python API (`analyze`, `analyze_batch`, `analyze_each`, `classify`, `warm_up`).

### Rust

```rust
use is_it_slop::Detector;

let analysis = Detector::new().analyze("Your text here")?;
println!("{}: {:.2}% AI", analysis.classification(), analysis.ai_probability() * 100.0);
for span in analysis.spans() {
    println!("{}: {}", span.label(), span.text());
}
```

Inference runs on Burn's pure-Rust Flex CPU backend by default. The `cuda`, `rocm`, `metal`, `wgpu` and `vulkan` cargo features add an accelerator; a GPU build keeps a Flex copy of the model. `auto` picks the first available accelerator (CUDA, ROCm, Metal, wgpu), else Flex; select one with `Detector::with_backend` (which fails if this build or host cannot run it) or the CLI's `--backend`, and inspect it with `--backend-info`. `auto` scores each call on Flex or the accelerator, whichever it predicts is faster: it times Flex on this machine, and once a call (or the calls so far) would spend longer on Flex than preparing the accelerator costs, it prepares it on the calling thread and uses it for that call and every later one. Naming an accelerator always uses it. `Detector::warm_up()` prepares it eagerly. Preparation never runs on a background thread, so nothing is left inside the driver when the process exits. A GPU build scores on Flex after a runtime device failure and retries the GPU after a cooldown (2 s doubling to 5 min); disable that with `CpuFallback::Disabled`, `--no-cpu-fallback`, or `IS_IT_SLOP_CPU_FALLBACK=0`. The CLI prints a fallback summary at the end of a run, and `Detector::fallback_report()` exposes the same details to Rust callers. `vulkan` is experimental and excluded from `auto`; `wgpu` is included below the native backends. The CLI takes the same features. Release workflows compile each platform's GPU backends into the same language artifact; local builds stay Flex-only. The platform matrix is in [`docs/gpu-wheels.md`](docs/gpu-wheels.md).

### Kotlin / JVM & Android

A multi-module Kotlin/JVM library (`io.github.sambroomy:is-it-slop`) and Android AAR (`io.github.sambroomy:is-it-slop-android`) with the same `analyze`/`analyzeBatch`/`analyzeEach`/`classify` API live in [`kotlin/`](kotlin/README.md). Stable releases publish to Maven Central, and every [GitHub Release](https://github.com/SamBroomy/is-it-slop/releases) (including prereleases) attaches `is-it-slop-<version>.jar` and `is-it-slop-android-<version>.aar` with `.sha256` checksums.

### C

A C99 ABI (`is-it-slop-c`, header [`c/include/is_it_slop.h`](c/include/is_it_slop.h)) lives in [`c/`](c/README.md). Every [GitHub Release](https://github.com/SamBroomy/is-it-slop/releases) attaches per-target archives (`is-it-slop-c-<version>-<target>.tar.gz`, `.zip` on Windows, with `.sha256` checksums) holding the header, shared and static libraries, and `pkg-config` metadata.

### JavaScript / TypeScript

Two packages expose the same TypeScript API (`analyze`, `analyzeBatch`, `analyzeEach`, `classify`, `warmUp`):

- [`js/wasm/`](js/wasm/README.md) — WebAssembly build (`is-it-slop-wasm`) for browsers, Node.js, Bun, Deno, and edge runtimes.
- [`js/node/`](js/node/README.md) — Native Node-API addon (`is-it-slop`) with SIMD and multi-threaded `rayon` batching.

## Upgrading

If you installed with the install script, `is-it-slop self update` runs the latest release's installer (re-running the install command does the same). For a package-manager install it prints that manager's upgrade command instead of replacing itself.

Otherwise use your package manager's upgrade command:

```shell
pip install --upgrade is-it-slop                  # Python
uv tool upgrade is-it-slop                        # uv
brew upgrade is-it-slop                           # Homebrew
scoop update is-it-slop                           # Scoop
winget upgrade SamBroomy.IsItSlop                 # WinGet
nix profile upgrade is-it-slop                    # Nix
cargo install is-it-slop-cli --locked --force     # Cargo (or: cargo binstall is-it-slop-cli)
npm update --global is-it-slop                    # npm
```

## How It Works

```text
Text → Clean → Tokenize (joint-32k BPE) → 256-token chunks → ConvLexV2 → document probability
                                                                          └→ 3-state CRF → shares, spans
```

![How ConvLexV2 reads a document](https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/convlex.svg)

- **Tokenizer.** A byte-level BPE with 32,768 tokens (`joint-32k`), trained on the cleaned training split and embedded in `is-it-slop-preprocessing`. Every byte is representable, so there are no unknown tokens, and token ids are the embedding rows directly. The training code (Python) tokenizes with the same Rust code that inference runs.
- **Chunks.** A document is cut into 256-token chunks and the network reads all of them, with no truncation up to 256 chunks (about 65k tokens). Padding is masked out of every reduction, so a document's result does not depend on what it is batched with.
- **ConvLexV2.** Two branches over the same token embeddings: a structure branch (four dilated depthwise convolutions with dilations 1, 2, 4, 8 — 61 tokens of context) and a word-choice branch (a width-2 convolution over token pairs). Each pools its chunks into a document logit and the document logit is their mean. About 4.3M parameters, 8.7 MB in half precision.
- **Calibration.** Length-aware temperature scaling `sigmoid(logit / (T0 + Tc / sqrt(L)))` fitted on the validation split, with calibrated four-way thresholds (`Human`, `Uncertain`, `Mixed`, `AI`) chosen by FPR/FNR budgets. A verdict is a clear call when the score is at least one logit past its cutoff and the two branches agree, and a close call otherwise. Texts under 16 tokens are `Uncertain` as too short to judge: on holdout documents cut that short, AUC is 0.66 or below.
- **Token scores.** A 3-class token head (`human`, `ai_assisted`, `ai`) combined with a 15-bucket chunk head is decoded with a pure-Rust 3-state Potts CRF, snapped to sentence boundaries, and cleaned by absorbing short glitches into their longest neighbour. Runs of tokens in one class become the spans `--spans` shows.

### Held-out results

Scored on the 23,869-document holdout of `data/7.0.0`: whole sources and generators withheld from training.

![Score distribution, ROC, calibration, verdict matrix, precision and recall, and AUC per held-out source](https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/holdout.png)

### Training

The model is trained in PyTorch ([`python/training`](python/training/README.md)) on the splits built by [`python/curation`](python/curation/README.md). Training mixes in same-domain CutMix: a span of a document is replaced by a span from the other class, and the per-token head learns which tokens came from where. `training export` writes the weights, the configs and the calibration to `crates/is-it-slop-model/model/`, and the Rust tests check that Burn reproduces PyTorch's outputs.

The f32 reference weights and model card are published on Hugging Face at [`BobBurgers/is-it-slop-model`](https://huggingface.co/BobBurgers/is-it-slop-model), and the curated training splits are reproducible directly from [`python/curation/src/curation/sources.toml`](python/curation/src/curation/sources.toml).

## Architecture

```text
crates/
├── is-it-slop-preprocessing/  # cleaner, joint-32k tokenizer, chunking (also PyO3 bindings for training)
├── is-it-slop-model/          # ConvLex in Burn, plus the trained weights, config and calibration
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

```bash
# Build the CLI as releases do
just cli::build

# Format every source
just fmt

# Lint every source (pre-commit stage hooks)
just lint

# Test Rust and every binding (recipes enter the Nix shell they need, see below)
just test

# Full local CI (lint, pre-push hooks, bindings, curation and training tests)
just check

# Evaluate the embedded model on a dataset
just eval::evaluate --data-dir data/7.0.0
```

Run these from `nix develop` (or direnv). The default shell has every tool except the Android SDK, whose recipes enter `nix develop .#android` when its tools are not on PATH. Each module's tools are declared in its `devshell.nix` (`kotlin/`, `js/`) and composed in `flake.nix`.

Package registries and release channels are listed in [`docs/publishing.md`](docs/publishing.md).

## License

[MIT](./LICENSE)
