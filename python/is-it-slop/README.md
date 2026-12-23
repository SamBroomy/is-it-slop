# is-it-slop

Detect AI-generated text with a small model embedded in the package.

Python bindings for the Rust library. The model is embedded in the wheel and runs natively on the CPU (Burn's Flex backend), with no runtime downloads or dependencies. The `is-it-slop` command is installed with the package.

## Install

```shell
uv add is-it-slop                 # as a library in your project (also installs the is-it-slop command)
uv tool install is-it-slop        # only the is-it-slop command
uvx is-it-slop "Your text here"   # run the command once, without installing
pip install is-it-slop            # pip works too
```

Python 3.11 to 3.15 (CPython). Wheels: Linux x86_64 and aarch64 (`manylinux_2_34`, `musllinux_1_2`), macOS arm64 and x86_64, Windows x86_64 and arm64. Release wheels include GPU backends, see [docs/gpu-wheels.md](https://github.com/SamBroomy/is-it-slop/blob/main/docs/gpu-wheels.md). A build from the source distribution is CPU only.

## Example

```python
from is_it_slop import analyze, analyze_batch

result = analyze("Your text here", spans=True, top_sentences=3)
print(result.classification.label)  # Human, AI, Mixed or Uncertain
print(f"AI probability: {result.ai_probability:.2%} ({result.basis}, {result.strength})")
for span in result.spans:
    print(span.label, span.start, span.end)

# Many texts at once
for result in analyze_batch(["First text", "Second text"]):
    print(result.classification.label)
```

The verdicts and their cutoffs are defined in the [main README](https://github.com/SamBroomy/is-it-slop#verdicts). Long documents are read in 256-token chunks, up to 256 chunks (65,536 tokens); `truncation` reports how much of a longer text was read.

## API

`analyze`, `analyze_batch`, `analyze_each`, `classify`, `warm_up`, `available_backends`, `backend_info` and `fallback_report` carry their signatures in `help(is_it_slop.analyze)` and the bundled type stubs.

- `analyze(text)` returns an `Analysis`: `classification`, `basis`, `strength`, `ai_probability`, the `ai_share`, `ai_assisted_share` and `human_share` token shares, `chunks`, and, when asked for, `spans` and `top_ai_sentences`. `classification_at(threshold)` and `is_ai_at(threshold)` reclassify an `Analysis` without running the model again.
- `threshold=0.7` replaces the four verdicts with a binary Human or AI decision at that score, even for short texts.
- `analyze_batch(texts)` is all or nothing. `analyze_each(texts)` returns `None` in place of a blank text instead of failing.
- `docs_per_forward` and `concurrent` tune batch scheduling and never change results.
- `backend` is a `Backend` member or its name (`"auto"`, `"flex"`, `"cuda"`, `"rocm"`, `"metal"`, `"wgpu"`, or the experimental `"vulkan"`). `None` reads `IS_IT_SLOP_BACKEND`, else `auto`, which scores each call on Flex or the accelerator, whichever it predicts is faster. `available_backends()` lists what this build can run on this host.
- `cpu_fallback=False` raises on a runtime accelerator failure instead of scoring on Flex; `None` reads `IS_IT_SLOP_CPU_FALLBACK`. With it off, an accelerator error fails the whole `analyze_each` call, not one text.

Errors: `ValueError` for a blank text, an empty batch, a `threshold` outside `[0.0, 1.0]`, `docs_per_forward` below 1, or an unknown or unavailable backend; `TypeError` for a bare `str` or `bytes` passed as a batch; `RuntimeError` when the accelerator fails with no fallback.

Constants: `MODEL_VERSION`, `DOC_HUMAN_THRESHOLD` and `DOC_AI_THRESHOLD` (the verdict cutoffs), `MIN_JUDGED_TOKENS` (16; below it the verdict is Uncertain), `SHORT_TEXT_WARNING_TOKENS` (64; below it `is_short_text` is set), `MIXED_MIN_SHARE` and `BRANCH_SPLIT_GAP`.

## License

MIT. [Repository](https://github.com/SamBroomy/is-it-slop)
