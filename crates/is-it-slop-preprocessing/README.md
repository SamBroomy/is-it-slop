# is-it-slop-preprocessing

Text preprocessing for AI text detection: cleaning, BPE tokenization, and document encoding.

> **Note:** This is an internal crate used by [`is-it-slop`](https://crates.io/crates/is-it-slop). For AI text detection, use the main [`is-it-slop`](https://crates.io/crates/is-it-slop) crate instead.

## Purpose

This crate provides the text side of the is-it-slop pipeline — the one implementation both training and inference encode through:

- **Text cleaning** (two-stage: universal + dataset artifacts)
- **Tokenization** (embedded `joint-32k` BPE)
- **Document encoding** (fixed-size token-grid chunking, plus byte spans mapping tokens back to the raw text)

## Quick Start

```rust
use is_it_slop_preprocessing::encoder::DocumentEncoder;

// Training: encode documents onto the 256-token chunk grid.
let documents = [("some document", 0.0), ("another document", 1.0)];
let encoder = DocumentEncoder::new();
let encoded = encoder.encode_batch(&documents);

// Inference: reconstruct the exact shipped encoding from the bundle's config.
// let encoder = DocumentEncoder::from_bundle(config_json)?;

// Which raw bytes does each token cover?
// let spans = encoder.encode_with_spans(raw_text);
```

## Architecture

**Two-stage Cleaning:**

- **Universal cleaner** (always): HTML entities and tags, encoding artifacts, typographic punctuation, markdown markers, whitespace normalization
- **Dataset artifact cleaner** (training only): Citations, news datelines, academic headers

> Two cleaners ensure that the model learns actual patterns rather than overfitting to specific dataset quirks (which there are a lot that I could find and still likely missed many).

**Encoding:** Token ids are the embedding rows (`joint-32k` has no out-of-vocabulary tokens). They fill fixed-size chunk grids — padded, never back-filled — that the model consumes directly.

## For AI Text Detection

For end-to-end AI text detection (inference), use the main crate:

```bash
cargo add is-it-slop
```

Or the CLI:

```bash
cargo install is-it-slop-cli --locked
is-it-slop "Your text here"
```

See the [is-it-slop documentation](https://docs.rs/is-it-slop) for the complete detection pipeline.

## Documentation

- [API Documentation](https://docs.rs/is-it-slop-preprocessing)
- [Main Project](https://github.com/SamBroomy/is-it-slop)

## License

MIT
