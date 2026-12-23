<!-- markdownlint-disable MD041 -->
<div align=center>
<img src="https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/pink-307853.svg" alt="pigs love slop" width="350"/>

[![Crates.io](https://img.shields.io/crates/v/is-it-slop?style=for-the-badge)](https://crates.io/crates/is-it-slop)
[![Docs.rs](https://img.shields.io/docsrs/is-it-slop?style=for-the-badge)](https://docs.rs/is-it-slop)
[![PyPI](https://img.shields.io/pypi/v/is-it-slop?style=for-the-badge)](https://pypi.org/project/is-it-slop/)
[![npm](https://img.shields.io/npm/v/is-it-slop?style=for-the-badge)](https://www.npmjs.com/package/is-it-slop)
[![License](https://img.shields.io/crates/l/is-it-slop?style=for-the-badge)](./LICENSE)

</div>

---

# is-it-slop

Detect AI-generated text with a small model embedded in the package.

A small convolutional network over BPE tokens runs natively in Rust with [Burn](https://burn.dev). The model is embedded in the binary or package, so there is no Python runtime and nothing to download. A GPU is optional. Inspired by [Magika](https://github.com/google/magika).

New in 0.7: an 8.7 MB model (half precision) in an 18.6 MB CLI binary (Linux x86_64, CPU only; 0.6.3 was 66.5 MB), with holdout AUC 0.984 and validation AUC 0.995. Scores are not comparable with 0.6, see [From 0.6](#from-06).

## Features

- Four verdicts (Human, AI, Mixed, Uncertain) with the spans of text behind them, see [Verdicts](#verdicts).
- Reads whole documents: every 256-token chunk, up to 256 chunks (about 65k tokens).
- CLI, Rust, Python, Node.js, WASM, Kotlin/Android and C, with optional GPU backends (CUDA, ROCm, Metal, wgpu).
- Linux (x86_64, ARM64, ARMv7, RISC-V; glibc or static musl), macOS (ARM64, x86_64), Windows (x86_64, ARM64).
- Holdout AUC 0.984 on 23,869 documents from sources and generators the model never saw, see [Held-out results](#held-out-results).

## Installation

is-it-slop is two things: a command line tool, and a library for your own code. Install the one you need.

### Command line tool

Prebuilt binaries for every platform above are attached to each [GitHub Release](https://github.com/SamBroomy/is-it-slop/releases), along with a Windows `.msi` and Debian/Ubuntu `.deb` packages.

```shell
# Linux / macOS: installs to $XDG_BIN_HOME, else ~/.local/bin
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/SamBroomy/is-it-slop/releases/latest/download/is-it-slop-cli-installer.sh | sh
```

```powershell
# Windows: installs to $XDG_BIN_HOME, else ~/.local/bin
powershell -ExecutionPolicy Bypass -c "irm https://github.com/SamBroomy/is-it-slop/releases/latest/download/is-it-slop-cli-installer.ps1 | iex"
```

| Package manager | Command |
| --- | --- |
| Homebrew (macOS/Linux) | `brew install SamBroomy/is-it-slop/is-it-slop` |
| Scoop (Windows) | `scoop bucket add is-it-slop https://github.com/SamBroomy/scoop-is-it-slop` then `scoop install is-it-slop` |
| WinGet (Windows) | `winget install SamBroomy.IsItSlop` |
| Arch Linux (AUR) | `yay -S is-it-slop-bin` |
| Debian 12+ / Ubuntu 22.04+ | download the `.deb` from the release and `sudo apt install ./is-it-slop_*.deb`; on older releases use the shell installer (static musl build) |
| Nix | `nix run github:SamBroomy/is-it-slop -- "Your text here"` or `nix profile install github:SamBroomy/is-it-slop` |
| uv (the Python package) | `uv tool install is-it-slop`, or run once with `uvx is-it-slop "Your text here"` |
| cargo-binstall | `cargo binstall is-it-slop-cli` |
| From source | `cargo install is-it-slop-cli --locked` |
| From source (GPU) | `cargo install is-it-slop-cli --locked --features cuda` (or `rocm`, `metal`, `wgpu`) |

The prebuilt binaries run on the CPU only (Burn's Flex backend). A GPU needs a source build with the matching feature.

### Library

```shell
uv add is-it-slop                # Python (also installs the is-it-slop command)
cargo add is-it-slop             # Rust
npm install is-it-slop           # JavaScript / TypeScript on Node.js (native addon)
npm install is-it-slop-wasm      # JavaScript / TypeScript in browsers, Bun, Deno and edge runtimes
```

`pip install is-it-slop` works too. Kotlin/JVM (`io.github.sambroomy:is-it-slop`), Android (`io.github.sambroomy:is-it-slop-android`) and C (`is-it-slop-c`) are covered [below](#other-languages).

## Usage

The sample file is [`assets/gettysburg.txt`](assets/gettysburg.txt), a public-domain speech; use any text file.

```text
$ is-it-slop -f assets/gettysburg.txt

  Human       Clearly reads as human-written.

  Overall      ◆━━━━━━━━━━━━━━━━━━············─────    0% AI
                       27%                  85%
  Sentences    ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  100% human

  Structure    ●───────────────────────────────────    0% AI
  Word choice  ●───────────────────────────────────    0% AI
               Human                             AI

  • The score (0.4% AI) is at or below the Human cutoff (26.6%).
  • Structure and word choice both read human.
```

Every row uses one axis, Human on the left and AI on the right. `Overall` is the calibrated score, and the dotted middle band is too close to call. `Sentences` is how much of the text reads human, AI-assisted or AI. `Structure` and `Word choice` are the two signals behind the score; dots far apart mean they disagree. `--verbose` explains each row, and `--quiet` keeps the verdict, score and warnings. `is-it-slop --help` lists every option, output format and recipe.

### Verdicts

- Human: the score is at or below 26.6% AI.
- AI: the score is at or above 85.2% AI (fitted at 1% false positives).
- Mixed: substantial parts read human and others AI, or much of the text is AI-assisted (human writing rewritten by AI). Decided sentence by sentence, whatever the overall score.
- Uncertain: the score is between the cutoffs, it reads AI while the sentences read human, or the text has under 16 tokens, too few to judge.

Texts under 64 tokens calibrate worse and the output warns. A threshold (`--threshold` in the CLI, `threshold` in the libraries) replaces the four verdicts with a binary Human or AI decision at that score, even for short texts.

### Examples

```shell
is-it-slop -f essay.txt                          # a file ("-" reads stdin)
echo "Your text" | is-it-slop
is-it-slop -f essay.txt --spans                  # mark the stretches that read as AI, AI-assisted or human
is-it-slop -f essay.txt -o label                 # Human, AI, Mixed or Uncertain
is-it-slop -f essay.txt -o score                 # the AI probability, for example 0.0039
is-it-slop -f essay.txt -t 0.7                   # a binary verdict at 70% AI
is-it-slop -f essay.txt -e -o label              # exit status: 0 AI, 1 Human, 3 Mixed, 4 Uncertain, 2 error
is-it-slop -f a.txt -f b.txt                     # one row per document; add -v for full blocks
is-it-slop -f texts.txt -i lines                 # one document per line
cat texts.jsonl | is-it-slop -i jsonl -o jsonl   # JSON lines in and out; record ids pass through
```

`-o` also takes `tsv`, `json` and `binary`. JSON rows carry a `schema_version` and the field names of the `Analysis` type in the Python, Node and Kotlin bindings. Documents that cannot be read or are blank are reported with their id: on stderr for the human-readable formats, as `{"status": "error", ...}` rows for `json` and `jsonl`. Inside a coding-agent harness the default output switches to `-o agent`, plain `key: value` text; `IS_IT_SLOP_AGENT=1` or `0` forces it on or off.

## Other languages

Each package README has install, an example and the API notes: [Python](python/is-it-slop/README.md), [Node.js](js/node/README.md), [WASM](js/wasm/README.md), [Kotlin / Android](kotlin/README.md), [C](c/README.md).

### Python

```python
from is_it_slop import analyze

result = analyze("Your text here")
print(result.classification.label)  # Human, AI, Mixed or Uncertain
print(f"AI: {result.ai_probability:.1%} ({result.basis}, {result.strength})")
```

### Rust

```rust
use is_it_slop::Detector;

let analysis = Detector::new().analyze("Your text here")?;
println!("{}: {:.2}% AI", analysis.classification(), analysis.ai_probability() * 100.0);
for span in analysis.spans() {
    println!("{}: {}", span.label(), span.text());
}
```

Inference runs on Burn's pure-Rust Flex CPU backend. The `cuda`, `rocm`, `metal`, `wgpu` and `vulkan` cargo features add an accelerator (`vulkan` is experimental and never chosen by `auto`). `Backend::Auto`, the default, scores each call on Flex or the accelerator, whichever it predicts is faster. The CLI and the language bindings read `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK` for options left unset; the Rust library reads none (see `Backend::from_env`). The [API docs](https://docs.rs/is-it-slop) cover backend selection and fallback, [`docs/gpu-wheels.md`](docs/gpu-wheels.md) lists the accelerators built into each release artifact (the prebuilt CLI has none), and [`docs/benchmarks.md`](docs/benchmarks.md) has throughput measurements.

### Kotlin / Android

```kotlin
implementation("io.github.sambroomy:is-it-slop:<version>")          // JVM, JDK 17+
implementation("io.github.sambroomy:is-it-slop-android:<version>")  // Android, API 24+
```

```kotlin
import io.github.sambroomy.isitslop.IsItSlop

val result = IsItSlop.analyze(text)
println("${result.classification.label} (${result.aiProbability})")
```

### C

```c
IsItSlopAnalysis *analysis = NULL;
if (is_it_slop_analyze(text, strlen(text), &opts, &analysis) == IS_IT_SLOP_OK) {
    printf("ai=%.3f\n", analysis->ai_probability);
    is_it_slop_analysis_free(analysis);
}
```

Every [GitHub Release](https://github.com/SamBroomy/is-it-slop/releases) attaches per-target C archives with the header, shared and static libraries and a `pkg-config` file. See [`c/README.md`](c/README.md).

### JavaScript / TypeScript

```js
import { analyze } from "is-it-slop"; // or "is-it-slop-wasm"

const result = analyze(text);
console.log(result.classification, result.aiProbability);
```

Both packages ship TypeScript declarations, so the whole API is typed, and they share one API. On Linux, the Node.js addon, the C library and the JVM library need glibc 2.35 or newer (Python wheels need 2.34). Node.js and C also have musl builds.

## Upgrading

If you installed with the install script, `is-it-slop self update` runs the latest release's installer (re-running the install command does the same). For a package-manager install it prints that manager's upgrade command instead of replacing itself. Otherwise use your package manager:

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

### From 0.6

0.7 uses a new model and changes every interface. Scores are not comparable with 0.6, and the default verdict now has four states.

| 0.6 | 0.7 |
| --- | --- |
| `--label`, `--score`, `--json`, `--jsonl` | `-o label`, `-o score`, `-o json`, `-o jsonl` |
| `--classify` | `-e` (exit status: 0 AI, 1 Human, 3 Mixed, 4 Uncertain, 2 error) |
| `-b texts.txt` | `-f texts.txt -i lines` (or `-i json`, `-i jsonl`) |
| Python `is_this_slop(text)` | `analyze(text)`; `result.classification` is `Classification.HUMAN`, `AI`, `MIXED` or `UNCERTAIN` |
| Rust `Predictor::predict` | `Detector::analyze` |
| Kotlin `SlopDetector.predict` | `IsItSlop.analyze` |
| `cargo install is-it-slop --features cli`, `cargo binstall is-it-slop` | `cargo install is-it-slop-cli`, `cargo binstall is-it-slop-cli` |
| JSON output fields | new names shared with the bindings; see `is-it-slop --help` |

## How it works

```text
Text → Clean → Tokenize (joint-32k BPE) → 256-token chunks → ConvLexV2 → document probability
                                                                          └→ 3-state CRF → shares, spans
```

![How ConvLexV2 reads a document](https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/convlex.svg)

- Tokenizer: a byte-level BPE with 32,768 tokens (`joint-32k`), trained on the cleaned training split and embedded in `is-it-slop-preprocessing`. Every byte is representable, so there are no unknown tokens.
- Chunks: a document is cut into 256-token chunks and the network reads all of them, up to 256 chunks (about 65k tokens). A document's result does not depend on what it is batched with.
- ConvLexV2: two branches over the same token embeddings, structure (four dilated depthwise convolutions, 61 tokens of context) and word choice (a width-2 convolution over token pairs). Each pools its chunks into a document logit. About 4.3M parameters, 8.7 MB in half precision.
- Calibration: length-aware temperature scaling fitted on the validation split, with the verdict cutoffs chosen by false-positive and false-negative budgets. Texts under 16 tokens are Uncertain: on holdout documents cut that short, AUC is 0.74 or below.
- Token scores: a 3-class token head (`human`, `ai_assisted`, `ai`) and a 15-bucket chunk head are decoded with a pure-Rust 3-state CRF, snapped to sentence boundaries. Runs of tokens in one class become the spans `--spans` shows.

### Held-out results

Scored on the 23,869-document holdout of `data/7.0.0` (12,720 AI): whole sources and generators withheld from training.

![Held-out results: score distribution, ROC, calibration and per-source AUC](https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/holdout.png)

AUC is 0.984 on the holdout and 0.995 on validation. At 1% false positives the model catches 83% of AI text. As verdicts, 89.6% of human text is called Human and 1.3% AI; 79.9% of AI text is called AI and 3.4% Human; the rest is Uncertain or Mixed.

### Limits

- Formal reference-style text (encyclopedia, abstracts, news) has the highest false-positive rate. Informal human text is not flagged more than formal text (about 1% scores as AI).
- Short texts land in Uncertain more often.

### Training

The model is trained in PyTorch ([`python/training`](python/training/README.md)) on the splits built by [`python/curation`](python/curation/README.md). Training mixes in same-domain CutMix: a span of a document is replaced by a span from the other class, and the per-token head learns which tokens came from where. `training export` writes the weights, configs and calibration to `crates/is-it-slop-model/model/`, and the Rust tests check that Burn reproduces PyTorch's outputs.

The training mix includes a private synthetic dataset, `BobBurgers/is-it-slop-synthetic`, which is not public. Rebuilding the curated splits from [`sources.toml`](python/curation/src/curation/sources.toml) needs credentials for the two gated sources (a Hugging Face token and a Kaggle token). The f32 reference weights and model card are on Hugging Face at [`BobBurgers/is-it-slop-model`](https://huggingface.co/BobBurgers/is-it-slop-model).

## Contributing

Repository layout, development commands and tests are in [`CONTRIBUTING.md`](CONTRIBUTING.md). Package registries and release channels are listed in [`docs/publishing.md`](docs/publishing.md).

## License

[MIT](./LICENSE)
