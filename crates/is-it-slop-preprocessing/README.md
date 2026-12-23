# is-it-slop-preprocessing

Text cleaning, `joint-32k` BPE tokenization and chunking for [`is-it-slop`](https://crates.io/crates/is-it-slop). This is a support crate; for AI text detection use `is-it-slop` (`cargo add is-it-slop`) or the CLI (`cargo install is-it-slop-cli --locked`).

- Cleaner: HTML entities and tags, encoding artifacts, typographic punctuation, markdown markers, whitespace.
- Tokenizer: the embedded `joint-32k` byte-level BPE. Token ids are embedding rows; there are no out-of-vocabulary tokens.
- Encoder: fixed 256-token chunks, only the last padded, plus the raw byte span behind every token.

```rust
use is_it_slop_preprocessing::encoder::DocumentEncoder;

let encoder = DocumentEncoder::new();
let grids = encoder.encode_batch(&[("some document", 0.0)]);
assert_eq!(grids.len(), 1);
```

[API docs](https://docs.rs/is-it-slop-preprocessing) · [Project](https://github.com/SamBroomy/is-it-slop) · MIT
