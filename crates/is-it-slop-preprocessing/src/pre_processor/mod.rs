//! Text preprocessing pipeline for the slop classifier.
//!
//! - Text cleaning (HTML entities, encoding artifacts, markdown, whitespace)
//! - Tokenization (embedded `joint-32k` byte-level BPE)
//!
//! Chunking lives in [`crate::encoder`]: documents become fixed-size token grids there, and the
//! model's dynamic chunk axis takes arbitrarily many chunks per document.
mod bpe;
mod cleaner;
mod rewrite;
mod token_id;
mod tokenizer;
pub use cleaner::{TextCleaner, trim_edges};
pub use token_id::{OutOfVocabulary, PAD_ID, TokenId, VOCAB_SIZE};
pub use tokenizer::{decode, token_bytes, token_len, tokenize, tokenize_one};
