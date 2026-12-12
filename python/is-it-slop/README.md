# is-it-slop

Fast and accurate AI text detection using machine learning.

Python bindings for the is-it-slop AI text detection library, written and served natively in Rust with [Burn](https://burn.dev).

> **This is the main inference library.** For most users, this is all you need.

## Features

- **Fast inference**: Rust-backed, runs the model natively on the CPU — no runtime downloads or system dependencies
- **Pre-trained model**: Embedded at compile time, no downloads required
- **Simple API**: Single function call for predictions
- **Batch processing**: Efficient multi-text inference
- **Long documents**: The chunked model takes arbitrarily long inputs without truncation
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
from is_it_slop import is_this_slop

# Predict on single text
result = is_this_slop("Your text here")
print(result.classification)  # Human, AI, Mixed or Uncertain
print(result.basis)  # the rule behind it: score, spans, contradiction or threshold
print(result.strength)  # clear, or close to the line that decided it
print(f"AI probability: {result.ai_probability:.2%}")

# Use custom threshold
result = is_this_slop("Your text here", threshold=0.7)
print(result.classification)

# Batch processing
from is_it_slop import is_this_slop_batch

texts = ["First text", "Second text", "Third text"]
results = is_this_slop_batch(texts)
for text, result in zip(texts, results):
    print(f"{text}: {result.classification} ({result.ai_probability:.1%})")
```

### Command-Line Interface

The package includes a CLI that can be used after installation:

```bash
# Default: verdict, score bars on one Human -> AI axis, and reasons
is-it-slop "Your text here"

# Classification label only
is-it-slop "Text" -o label
# Output: Human

# Bare AI probability for scripting
is-it-slop "Text" -o score
# Output: 0.2340

# 1 for AI, 0 for Human, at --threshold (0.5 without it)
is-it-slop "Text" -o binary
# Output: 0

# Tab-separated, with a header row: id, classification, basis, strength, ai_probability
is-it-slop "Text" -o tsv

# Exit status: 0 = AI, 1 = Human only, 2 = error, 3 = Mixed, 4 = Uncertain
is-it-slop "Text" -e -o label

# JSON array of results, or one JSON object per line
is-it-slop "Text" -o json
is-it-slop "Text" -o jsonl

# One document per file
is-it-slop -f essay.txt -f draft.txt -o score

# One document per line; --input also takes json (array) and jsonl
is-it-slop -f texts.txt --input lines

# Custom threshold
is-it-slop "Text" --threshold 0.7

# Verbose: explain each row and add diagnostics
is-it-slop "Text" --verbose

# Quiet: verdict, overall score and warnings only
is-it-slop "Text" --quiet

# Chunks: every 256-token chunk with its own score and text
is-it-slop -f essay.txt --chunks

# Read from stdin
echo "Your text" | is-it-slop

# Get help
is-it-slop --help
```

## API Reference

### Functions

**`is_this_slop(text, *, threshold=None)`**

Predict whether a single text is AI-generated or human-written.

**Parameters:**

- `text` (str): Input text string (must be non-empty)
- `threshold` (float, optional, keyword-only): Optional binary override threshold in `[0.0, 1.0]`. When omitted, returns a calibrated four-way verdict (`Human`, `AI`, `Mixed`, or `Uncertain`) using `DOC_HUMAN_THRESHOLD` and `DOC_AI_THRESHOLD`. When set, collapses the verdict to binary `AI` or `Human`.

**Returns:** `Prediction`

**Example:**

```python
result = is_this_slop("This text was written by a human.")
print(result.classification)  # Classification.HUMAN (compares equal to "Human")
print(result.ai_probability)  # 0.0 to 1.0
print(result.human_probability)  # 0.0 to 1.0
```

---

**`is_this_slop_batch(texts, *, threshold=None)`**

Predict whether multiple texts are AI-generated or human-written, all or nothing (raises `ValueError` if empty or any text is blank).

**Parameters:**

- `texts` (Iterable[str]): Input texts
- `threshold` (float, optional, keyword-only): Classification threshold in `[0.0, 1.0]`

**Returns:** `list[Prediction]`

**Example:**

```python
results = is_this_slop_batch(["First document to check", "Second document to check", "Third document to check"])

for i, result in enumerate(results):
    print(f"Text {i + 1}: {result.classification}")
```

---

**`is_this_slop_each(texts, *, threshold=None)`**

Predict multiple texts with one entry per input in order. Blank texts yield `None` at their position instead of failing the batch; an empty iterable returns `[]`.

**Parameters:**

- `texts` (Iterable[str]): Input texts
- `threshold` (float, optional, keyword-only): Classification threshold in `[0.0, 1.0]`

**Returns:** `list[Prediction | None]`

### `Prediction` and `Classification`

`Prediction` is a frozen dataclass with:

- `classification` (`Classification`, a `StrEnum` with `HUMAN == "Human"`, `AI == "AI"`, `MIXED == "Mixed"`, and `UNCERTAIN == "Uncertain"`)
- `basis` (`Basis`, a `StrEnum`): the rule that produced `classification`. `SCORE` is the calibrated bands (Human, AI or Uncertain); `SPANS` is the sentence-level shares (always Mixed, whatever the score); `CONTRADICTION` is an AI score the sentences contradict (always Uncertain); `THRESHOLD` is a custom binary threshold (Human or AI)
- `human_probability` (float): Probability of human-written text (`0.0` to `1.0`)
- `ai_probability` (float): Probability of AI-generated text (`0.0` to `1.0`)
- `strength` (`Strength`, a `StrEnum`): how firmly the evidence supports `classification`. `CLEAR` means well past the line that decided it, with the structure and word-choice signals agreeing; `CLOSE` means near that line, the signals disagree, or the text is short. `Uncertain` is always `CLOSE`
- `num_chunks` (int): Number of 256-token chunks processed (1 for short texts, more for long)
- `chunk_dispersion` (float | None): Std dev of per-chunk AI probabilities. `None` for single-chunk texts
- `token_count` (int): Number of tokens the model read
- `is_short_text` (bool): The text is under 64 tokens, where `ai_probability` is noticeably less reliable
- `is_mixed_content` (bool): Both the AI and human token shares are substantial, which suggests a mix of human and AI writing
- `is_truncated` (bool): The text was longer than the model reads (about 65k tokens); the result covers its first part
- `ai_share`, `ai_assisted_share`, `human_share` (float): Fractions of the tokens decoded as AI-written, AI-assisted, or human-written; they add up to `1.0`
- `syntactic_ai_probability`, `lexical_ai_probability` (float): Separate calibrated AI probabilities from the syntactic (structure) and lexical (word-choice) document branches
- `raw_token_ai_mean` (float): Mean pre-CRF per-token AI probability across all tokens
- `chunks` (tuple[`Chunk`, ...]): Per-chunk character ranges and calibrated AI probabilities (`text[c.start:c.end]` is the chunk)
- `hotspots` (tuple[`Hotspot`, ...] | None): With `is_this_slop(text, spans=True)`, the stretches of the text decoded as AI, AI-assisted, or human. `text[h.start:h.end]` is the stretch, `h.verdict` (`Verdict`) says which class, and `h.ai_probability` is its mean CRF AI score

**Note:** `human_probability + ai_probability == 1.0`

**String representation:**

```python
>>> result = is_this_slop("Some text")
>>> print(result)
Human (AI: 12.3%)
```

### Constants

**`DOC_AI_THRESHOLD` and `DOC_HUMAN_THRESHOLD`**

The calibrated document probability cutoffs fitted on the validation split: `DOC_AI_THRESHOLD` at 1% validation FPR and `DOC_HUMAN_THRESHOLD` at 2% validation FNR.

```python
from is_it_slop import DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD

print(f"Human <= {DOC_HUMAN_THRESHOLD}, AI >= {DOC_AI_THRESHOLD}")
```

**`MODEL_VERSION`**

The version of the embedded model.

```python
from is_it_slop import MODEL_VERSION

print(f"Model version: {MODEL_VERSION}")
```

## How It Works

1. **Text Cleaning**: Normalizes HTML entities, encoding artifacts, and whitespace
2. **Tokenization**: A 32k-token byte-level BPE (`joint-32k-v2`)
3. **Encoding**: Tiles the token ids into 256-token chunks — no truncation, however long the document
4. **Inference**: One forward pass of the ConvLexV2 network (Burn, CPU); its document head aggregates the chunks itself, and a 3-class per-token head decoded through a Potts CRF with sentence-boundary snapping gives the AI, AI-assisted, and human shares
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

- **Linux**: x86_64, aarch64 (manylinux_2_28)
- **macOS**: Apple Silicon (ARM64), Intel (x86_64)
- **Windows**: x86_64

## License

MIT

## Links

- [PyPI Package](https://pypi.org/project/is-it-slop/)
- [GitHub Repository](https://github.com/SamBroomy/is-it-slop)
