# is-it-slop

Fast and accurate AI text detection using machine learning.

Python bindings for the is-it-slop AI text detection library, written and served natively in Rust with [Burn](https://burn.dev).

> **This is the main inference library.** For most users, this is all you need.

## Features

- **Fast inference**: Rust-backed, runs natively on the CPU with Flex by default — no runtime downloads or system dependencies
- **Pre-trained model**: Embedded at compile time, no downloads required
- **Simple API**: Single function call for predictions
- **Batch processing**: Efficient multi-text inference
- **Long documents**: The chunked model reads up to 256 chunks of 256 tokens (65,536 tokens) and reports how much of a longer text it read
- **Command-line interface**: CLI included, no separate installation needed
- **Cross-platform**: Linux, macOS (Apple Silicon and Intel), Windows

## Installation

```bash
uv add is-it-slop
```

or using pip:

```bash
pip install is-it-slop
```

or run directly without installing:

```bash
uvx is-it-slop "Your text here"
```

## Quick Start

### Python API

```python
from is_it_slop import analyze, analyze_batch, classify

# Analyse a single text
result = analyze("Your text here")
print(result.classification.label)  # Human, AI, Mixed or Uncertain
print(result.basis)  # the rule behind it: score, spans, contradiction, threshold or too_short
print(result.strength)  # clear, or close to the line that decided it
print(f"AI probability: {result.ai_probability:.2%}")

# Custom binary threshold or verdict-only helper
result = analyze("Your text here", threshold=0.7)
verdict = classify("Your text here")

# Batch processing
texts = ["First text", "Second text", "Third text"]
results = analyze_batch(texts)
for text, result in zip(texts, results):
    print(f"{text}: {result.classification.label} ({result.ai_probability:.1%})")
```

### Command-Line Interface

The package includes a CLI that can be used after installation:

```bash
# Default: verdict, score bars on one Human -> AI axis, and reasons
is-it-slop "Your text here"

# Classification label only
is-it-slop "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal." -o label
# Output: Human

# Bare AI probability for scripting
is-it-slop "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal." -o score
# Output: 0.1219

# 1 for AI, 0 for Human, at --threshold (0.5 without it)
is-it-slop "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal." -o binary
# Output: 0

# Tab-separated, with a header row: id, classification, basis, strength, ai_probability
is-it-slop "Your text here" -o tsv

# Exit status: 0 = AI, 1 = Human only, 2 = error, 3 = Mixed, 4 = Uncertain
is-it-slop "Your text here" -e -o label

# JSON array of results, or one JSON object per line
is-it-slop "Your text here" -o json
is-it-slop "Your text here" -o jsonl

# One document per file
is-it-slop -f essay.txt -f draft.txt -o score

# One document per line; --input also takes json (array) and jsonl
is-it-slop -f texts.txt --input lines

# Custom threshold
is-it-slop "Your text here" --threshold 0.7

# Verbose: explain each row and add diagnostics
is-it-slop "Your text here" --verbose

# Quiet: verdict, overall score and warnings only
is-it-slop "Your text here" --quiet

# Chunks: every 256-token chunk with its own score and text
is-it-slop -f essay.txt --chunks

# Read from stdin
echo "Your text" | is-it-slop

# Get help
is-it-slop --help
```

## API Reference

### Functions

**`analyze(text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, spans=False, top_sentences=0) -> Analysis`**

Analyse a single text. Raises `ValueError` if the text is blank, `threshold` is outside `[0.0, 1.0]`, or `backend` is unknown or unavailable, and `RuntimeError` if the accelerator fails with no Flex fallback.

- `threshold`: Optional binary override threshold in `[0.0, 1.0]`. When omitted, returns a calibrated four-way verdict (`human`, `ai`, `mixed`, or `uncertain`) using `DOC_HUMAN_THRESHOLD` and `DOC_AI_THRESHOLD`; a text under `MIN_JUDGED_TOKENS` tokens is `uncertain`. A `threshold` forces `human` or `ai` even for short texts.
- `spans`: When `True`, populates `hotspots` with sentence-aligned stretches decoded as `ai`, `ai_assisted`, or `human`.
- `top_sentences`: When `> 0`, populates `top_ai_sentences` with up to that many highest AI-scoring sentences from the pre-CRF token head.
- `docs_per_forward`, `concurrent`: Batch scheduling: texts per forward pass (at least `1`) and whether passes run on a thread pool. Unset ones keep the library default. They change speed, never results.
- `backend`: Inference backend, a `Backend` member or its name (`"auto"`, `"flex"`, `"cuda"`, `"rocm"`, `"metal"`, `"wgpu"`, or `"vulkan"`). `None` reads `IS_IT_SLOP_BACKEND`, else uses `"auto"`, which scores each call on Flex or the device, whichever it predicts is faster; naming a device always uses it. `available_backends()` lists the backends this build can run on this host. Default source builds are Flex-only; release wheels compile the platform backend set into the same package and keep the same API (see [`docs/gpu-wheels.md`](https://github.com/SamBroomy/is-it-slop/blob/main/docs/gpu-wheels.md)).
- `cpu_fallback`: When `False`, a runtime accelerator failure raises `RuntimeError` instead of scoring on Flex with cooldown retry. `None` reads `IS_IT_SLOP_CPU_FALLBACK`, else `True`.

**`classify(text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None) -> Classification`**

Return only the `Classification` verdict for one text.

**`analyze_batch(texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, spans=False, top_sentences=0) -> list[Analysis]`**

Analyse multiple texts at once, all or nothing (raises `ValueError` if empty or any text is blank).

**`analyze_each(texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, spans=False, top_sentences=0) -> list[Analysis | None]`**

Analyse multiple texts in input order. Blank texts yield `None` in place instead of failing the batch; an empty iterable returns `[]`. A device error (with `cpu_fallback=False`) fails the whole call.

**`available_backends() -> list[Backend]`**

Return the inference backends this build can run on this host (always includes `"flex"`).

**`warm_up(*, backend=None, cpu_fallback=None) -> None`**

Load the embedded model eagerly and prepare the selected accelerator, blocking until it is ready, so the first real call is fast. Raises `ValueError` if `backend` is unknown or unavailable, and `RuntimeError` if the accelerator fails to initialise.

**`backend_info(*, backend=None) -> BackendInfo`**

Return the concrete backend and device label (`BackendInfo(backend=Backend.CUDA, device="cuda:0")`) a call with these options runs on.

**`fallback_report(*, backend=None) -> FallbackReport | None`**

Return what the accelerator fallback has done in this process (failures, groups scored on Flex, the last device error, time to the next retry), or `None` if the device has not failed. `str(report)` is the summary the CLI prints.

### `Analysis` and `Classification`

`Analysis` is a frozen dataclass with:

- `classification` (`Classification`, a `StrEnum` with `HUMAN == "human"`, `AI == "ai"`, `MIXED == "mixed"`, and `UNCERTAIN == "uncertain"`, matching the CLI's JSON; `.label` gives the display form such as `"AI"`)
- `basis` (`Basis`, a `StrEnum`): the rule that produced `classification` (`SCORE`, `SPANS`, `CONTRADICTION`, `THRESHOLD`, or `TOO_SHORT` for a text under `MIN_JUDGED_TOKENS` tokens, which is `UNCERTAIN` whatever its score)
- `strength` (`Strength`, a `StrEnum`): `CLEAR` or `CLOSE`
- `human_probability`, `ai_probability` (float): Calibrated probabilities summing to `1.0`
- `syntactic_ai_probability`, `lexical_ai_probability`, `branch_disagreement` (float): Separate calibrated AI probabilities from the syntactic (structure) and lexical (word-choice) document branches, and their absolute gap
- `num_chunks` (int) and `chunk_dispersion` (float | None): Per-chunk count and std dev (`None` for single-chunk texts)
- `token_count` (int): Number of tokens the model read
- `is_short_text`, `is_mixed_content`, `is_truncated` (bool): Reliability warnings
- `truncation` (`Truncation` | None): For a text past the model's 256-chunk cap (`is_truncated`), the `tokens_read`, `chars_read` (Unicode code points, as Python slices count them) and `chars_total`; `None` otherwise
- `ai_share`, `ai_assisted_share`, `human_share` (float): CRF-decoded token shares summing to `1.0`, or all `0.0` for a text with no tokens
- `raw_token_ai_mean` (float): Mean pre-CRF per-token AI probability
- `threshold` (float | None): The `threshold` the analysis was made with
- `chunks` (tuple[`Chunk`, ...]): Per-chunk character ranges and calibrated AI and human probabilities (`text[c.start:c.end]` is the chunk)
- `hotspots` (tuple[`Hotspot`, ...] | None): With `spans=True`, stretches decoded as `ai`, `ai_assisted`, or `human`
- `top_ai_sentences` (tuple[`SentenceScore`, ...]): With `top_sentences=N`, up to `N` highest AI-scoring sentences (`text[s.start:s.end]`)
- `token_probabilities` (tuple[float, ...]): Per-token CRF AI probability, `token_count` long

and methods:

- `classification_at(threshold)`, `is_ai_at(threshold)`: Binary verdict at another threshold, without running the model again (raises `ValueError` outside `[0.0, 1.0]`)

```python
>>> result = analyze("Some text")
>>> print(result)
Uncertain (AI: 94.0%)
```

### Constants

- `MODEL_VERSION` (`str`): Version of the embedded model.
- `DOC_AI_THRESHOLD`, `DOC_HUMAN_THRESHOLD` (`float`): Calibrated document cutoffs (`1%` val FPR / `2%` val FNR).
- `SHORT_TEXT_WARNING_TOKENS` (`int`): Token count below which `is_short_text` is raised (`64`).
- `MIN_JUDGED_TOKENS` (`int`): Token count below which the default verdict is `UNCERTAIN` with basis `TOO_SHORT` (`16`).
- `MIXED_MIN_SHARE` (`float`): Minimum opposing token share for `Mixed` (`0.20`).
- `BRANCH_SPLIT_GAP` (`float`): Minimum branch gap that counts as branch disagreement (`0.25`).

```python
from is_it_slop import MODEL_VERSION

print(f"Model version: {MODEL_VERSION}")
```

## How It Works

1. **Text Cleaning**: Normalizes HTML entities, encoding artifacts, and whitespace
2. **Tokenization**: A 32k-token byte-level BPE (`joint-32k`)
3. **Encoding**: Tiles the token ids into 256-token chunks, up to 256 chunks; a longer text is truncated and reported in `truncation`
4. **Inference**: One forward pass of the ConvLexV2 network (Burn; Flex CPU by default, optional accelerator builds); its document head aggregates the chunks itself, and a 3-class per-token head decoded through a Potts CRF with sentence-boundary snapping gives the AI, AI-assisted, and human shares
5. **Calibration**: The document logit is temperature-scaled, with a higher temperature for short texts, so the reported probability is meaningful

The same Rust encoding runs at training and inference time, so the two can never drift.

## Alternative: Standalone Rust CLI

If you need faster startup time or want a standalone binary without Python, you can install the Rust CLI separately:

```bash
cargo binstall is-it-slop-cli
# or build from source:
cargo install is-it-slop-cli --locked
```

The standalone Rust binary has slightly faster startup but requires the Rust toolchain to install. The Python package CLI provides the same functionality and is easier to install.

## Platform Support

Pre-built wheels available for:

- **Linux**: x86_64, aarch64 (manylinux_2_34 and musllinux_1_2)
- **macOS**: Apple Silicon (ARM64), Intel (x86_64)
- **Windows**: x86_64, ARM64

## License

MIT

## Links

- [PyPI Package](https://pypi.org/project/is-it-slop/)
- [GitHub Repository](https://github.com/SamBroomy/is-it-slop)
