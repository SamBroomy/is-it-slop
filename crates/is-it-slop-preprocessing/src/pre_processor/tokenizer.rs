//! Text tokenization with the embedded `joint-32k` byte-level BPE.
//!
//! The dictionary (32,768 tokens, rank = id) ships gzipped in the crate and is expanded once on
//! first use. Text is split with the `o200k` pre-tokenization pattern, then each piece is encoded
//! by the `bpe` crate; the pattern and ranks match the Hugging Face tokenizer the model trains on.
//! Byte-level BPE has no out-of-vocabulary tokens.
//!
//! Automatically switches between sequential and parallel processing based on workload:
//!
//! - Parallel: >= 1,000 texts OR >= 1MB total bytes
//! - Sequential: smaller workloads (avoids thread overhead)

use std::{io::Read, sync::LazyLock};

use bpe::byte_pair_encoding::{BytePairEncoding, read_tiktoken};
use flate2::read::GzDecoder;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "parallel")]
use rayon::slice::ParallelSlice; // For par_chunks
use regex_automata::{Anchored, Input, meta::Regex};
use tracing::{debug, instrument};

use super::TokenId;

const DICTIONARY_GZ: &[u8] = include_bytes!("../../assets/joint-32k.tiktoken.gz");

/// Number of tokens in the `joint-32k` vocabulary; token ids are `0..VOCAB_SIZE`.
pub const VOCAB_SIZE: usize = 32_768;

/// The id the encoder pads grids with: one past the last token.
pub const PAD_ID: u16 = 32_768;

/// The `o200k` pre-tokenization pattern. The look-ahead `\s+(?!\S)` is rewritten as `\s+\s`
/// (marked by [`LOOKAHEAD_PATTERN`], so [`Pieces`] drops its last character) plus `\s+$` for the
/// end of input, since the automata engines have no look-ahead.
const SPLIT_PATTERNS: [&str; 3] = [
    concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|\p{N}{1,3}",
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"|\s*[\r\n]+",
        r"|\s+$",
    ),
    r"\s+\s",
    r"\s+",
];

/// Index of the look-ahead pattern in [`SPLIT_PATTERNS`].
const LOOKAHEAD_PATTERN: usize = 1;

struct Tokenizer {
    bpe: BytePairEncoding,
    split: Regex,
}

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(Tokenizer::load);

impl Tokenizer {
    fn load() -> Self {
        let mut dictionary = String::new();
        GzDecoder::new(DICTIONARY_GZ)
            .read_to_string(&mut dictionary)
            .expect("the embedded joint-32k dictionary decompresses");
        let tokens = read_tiktoken(&dictionary).expect("the embedded dictionary is tiktoken");
        assert_eq!(
            tokens.len(),
            VOCAB_SIZE,
            "joint-32k has {VOCAB_SIZE} tokens"
        );
        Self {
            bpe: BytePairEncoding::from_dictionary(tokens, None),
            split: Regex::new_many(&SPLIT_PATTERNS).expect("the split patterns are valid"),
        }
    }

    fn encode(&self, text: &str) -> Vec<TokenId> {
        let mut tokens = Vec::new();
        for piece in self.pieces(text) {
            // The `bpe` crate speaks `u32`; narrow once here. The dictionary has `VOCAB_SIZE`
            // entries, so every id it returns is a token.
            tokens.extend(
                self.bpe
                    .encode_via_backtracking(piece.as_bytes())
                    .into_iter()
                    .map(|id| {
                        TokenId::try_from(id).expect("the dictionary only yields vocabulary ids")
                    }),
            );
        }
        tokens
    }

    const fn pieces<'a>(&'a self, text: &'a str) -> Pieces<'a> {
        Pieces {
            split: &self.split,
            text,
            last: 0,
        }
    }
}

/// Pre-tokenization pieces of a text. Emulates the `\s+(?!\S)` look-ahead by dropping the final
/// character of a [`LOOKAHEAD_PATTERN`] match.
struct Pieces<'a> {
    split: &'a Regex,
    text: &'a str,
    last: usize,
}

impl<'a> Iterator for Pieces<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        let input = Input::new(&self.text[self.last..]).anchored(Anchored::Yes);
        let found = self.split.find(input)?;
        let start = self.last;
        let mut end = start + found.end();
        if found.pattern().as_usize() == LOOKAHEAD_PATTERN {
            let last = self.text[start..end]
                .chars()
                .next_back()
                .expect("a look-ahead match holds at least one character");
            end -= last.len_utf8();
        }
        assert_ne!(end, start, "a split pattern must consume a character");
        self.last = end;
        Some(&self.text[start..end])
    }
}

/// Minimum number of texts before even considering parallelization.
/// Below this threshold, thread overhead exceeds benefit regardless of text size.
#[cfg(feature = "parallel")]
const MIN_TEXTS_FOR_PARALLEL_CONSIDERATION: usize = 8;

/// Minimum number of texts to always parallelize
#[cfg(feature = "parallel")]
const MIN_TEXTS_FOR_PARALLEL: usize = 1_000;

/// Minimum total bytes to consider parallelization (~1MB)
#[cfg(feature = "parallel")]
const MIN_BYTES_FOR_PARALLEL: usize = 1_000_000;

#[cfg(feature = "parallel")]
#[instrument(level = "debug", skip(texts), fields(num_texts = texts.len()))]
fn tokenize_texts_par(texts: &[&str]) -> Vec<Vec<TokenId>> {
    debug!(num_texts = texts.len(), "Using parallel tokenization");
    let tokenizer = &*TOKENIZER;

    // Use chunking to reduce thread synchronization overhead
    // Process ~100-1000 chunks instead of creating millions of parallel tasks
    let chunk_size = (texts.len() / 100).max(1000);

    let token_chunks: Vec<Vec<Vec<TokenId>>> = texts
        .par_chunks(chunk_size)
        .map(|chunk| chunk.iter().map(|text| tokenizer.encode(text)).collect())
        .collect();

    // Flatten chunks into single Vec
    token_chunks.into_iter().flatten().collect()
}

#[instrument(level = "debug", skip(texts), fields(num_texts = texts.len()))]
fn tokenize_texts(texts: &[&str]) -> Vec<Vec<TokenId>> {
    debug!(num_texts = texts.len(), "Using sequential tokenization");
    texts.iter().map(|text| TOKENIZER.encode(text)).collect()
}

/// Determine if parallel processing should be used based on workload characteristics.
///
/// Parallelization is beneficial when:
/// - There are >= `MIN_TEXTS_FOR_PARALLEL_CONSIDERATION` texts AND (>= `MIN_TEXTS_FOR_PARALLEL`
///   texts OR >= `MIN_BYTES_FOR_PARALLEL` total bytes)
///
/// This heuristic balances thread spawning overhead against tokenization work.
/// Very small workloads (< 8 texts) never parallelize, regardless of size.
#[cfg(feature = "parallel")]
#[inline]
fn should_use_parallel(texts: &[&str]) -> bool {
    let num_texts = texts.len();

    // Never parallelize tiny workloads - thread overhead exceeds benefit
    // (even a single 10MB text won't benefit from parallel processing)
    if num_texts < MIN_TEXTS_FOR_PARALLEL_CONSIDERATION {
        return false;
    }

    // If we have many texts, always parallelize
    if num_texts >= MIN_TEXTS_FOR_PARALLEL {
        return true;
    }

    // For medium-sized workloads, check total bytes
    let total_bytes: usize = texts.iter().map(|s| s.len()).sum();
    total_bytes >= MIN_BYTES_FOR_PARALLEL
}
/// Tokenize a single text with `joint-32k`.
#[must_use]
pub fn tokenize_one(text: &str) -> Vec<TokenId> {
    TOKENIZER.encode(text)
}

/// Tokenize texts with `joint-32k`.
///
/// Automatically parallelizes for large workloads (>= 1,000 texts or >= 1MB bytes) when the
/// `parallel` feature is enabled.
///
/// # Arguments
/// * `texts` - Input documents
///
/// # Returns
/// Vector of token ID sequences, one per input text
pub fn tokenize<T: AsRef<str>>(texts: &[T]) -> Vec<Vec<TokenId>> {
    tokenize_strs(&crate::as_strs(texts))
}

/// Byte length of one token: the encoding is byte-level, so a text's tokens' lengths sum to its
/// byte length and prefix sums give token positions back in the text.
#[must_use]
pub fn token_len(token: TokenId) -> usize {
    TOKENIZER.bpe.token_len(token.into())
}

/// The bytes of one token.
#[must_use]
pub fn token_bytes(token: TokenId) -> &'static [u8] {
    TOKENIZER.bpe.token_bytes(token.into())
}

/// Decode token ids back to the bytes they encode.
#[must_use]
pub fn decode(tokens: &[TokenId]) -> Vec<u8> {
    let raw: Vec<u32> = tokens.iter().map(|&token| token.into()).collect();
    TOKENIZER.bpe.decode_tokens(&raw)
}

#[cfg(feature = "parallel")]
#[instrument(level = "debug", skip(texts), fields(num_texts = texts.len(), use_parallel = should_use_parallel(texts)))]
fn tokenize_strs(texts: &[&str]) -> Vec<Vec<TokenId>> {
    if should_use_parallel(texts) {
        tokenize_texts_par(texts)
    } else {
        tokenize_texts(texts)
    }
}

#[cfg(not(feature = "parallel"))]
#[instrument(level = "debug", skip(texts), fields(num_texts = texts.len()))]
fn tokenize_strs(texts: &[&str]) -> Vec<Vec<TokenId>> {
    tokenize_texts(texts)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_tokenize_basic() {
        let texts = vec!["Hello world", "Test"];
        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 2);
        assert_ne!(tokens[0].len(), 0);
    }

    #[test]
    fn test_tokenize_empty() {
        let tokens = tokenize(&[""]);
        assert_eq!(tokens[0].len(), 0);
    }

    #[test]
    fn test_tokenize_deterministic() {
        let texts = vec!["test"];
        let tokens1 = tokenize(&texts);
        let tokens2 = tokenize(&texts);
        assert_eq!(tokens1, tokens2);
    }

    // Threshold boundaries

    #[cfg(feature = "parallel")]
    #[test]
    fn test_tokenize_exactly_1000_texts_parallel() {
        // Exactly at MIN_TEXTS_FOR_PARALLEL threshold should trigger parallel
        let texts: Vec<String> = (0..1000).map(|i| format!("Text {i}")).collect();
        assert!(
            should_use_parallel(&crate::as_strs(&texts)),
            "1000 texts should use parallel"
        );

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 1000);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_tokenize_999_texts_sequential() {
        // One below threshold: should check byte size
        let texts: Vec<String> = (0..999).map(|i| format!("Short {i}")).collect();
        let total_bytes: usize = texts.iter().map(String::len).sum();

        if total_bytes < MIN_BYTES_FOR_PARALLEL {
            assert!(
                !should_use_parallel(&crate::as_strs(&texts)),
                "999 small texts should use sequential"
            );
        }

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 999);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_tokenize_1mb_single_text_parallel() {
        // Single text >= 1MB should now use SEQUENTIAL (< 8 texts threshold)
        let large_text = "a".repeat(1_000_000);
        let texts = vec![large_text.as_str()];

        assert!(
            !should_use_parallel(&texts),
            "Single text should use sequential regardless of size"
        );

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 1);
        assert_ne!(tokens[0].len(), 0);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_tokenize_below_1mb_sequential() {
        // Below 1MB and < 1000 texts should use sequential
        let text = "a".repeat(500_000); // 500KB
        let texts = vec![text.as_str()];

        assert!(
            !should_use_parallel(&texts),
            "500KB text should use sequential"
        );

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 1);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_threshold_with_byte_check() {
        // 500 texts, each 3KB = 1.5MB total -> should parallelize
        // (>= 8 texts AND >= 1MB)
        let large_texts: Vec<String> = (0..500)
            .map(|i| format!("Text {} {}", i, "x".repeat(3000)))
            .collect();

        let total_bytes: usize = large_texts.iter().map(String::len).sum();
        assert!(total_bytes >= MIN_BYTES_FOR_PARALLEL);
        assert!(
            should_use_parallel(&crate::as_strs(&large_texts)),
            "500 texts with >= 1MB should parallelize"
        );

        let tokens = tokenize(&large_texts);
        assert_eq!(tokens.len(), 500);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_min_texts_threshold() {
        // Test the MIN_TEXTS_FOR_PARALLEL_CONSIDERATION boundary

        // 7 texts: never parallelize (even with huge size)
        let huge_text = "a".repeat(2_000_000); // 2MB each
        let seven_huge: Vec<_> = (0..7).map(|_| huge_text.as_str()).collect();
        assert!(
            !should_use_parallel(&seven_huge),
            "< 8 texts never parallelize"
        );

        // 8 texts with enough bytes: should parallelize
        let eight_huge: Vec<_> = (0..8).map(|_| huge_text.as_str()).collect();
        assert!(
            should_use_parallel(&eight_huge),
            "8 texts with >= 1MB should parallelize"
        );

        // 8 texts without enough bytes: should not parallelize
        let small_text = "hello";
        let eight_small: Vec<_> = (0..8).map(|_| small_text).collect();
        assert!(
            !should_use_parallel(&eight_small),
            "8 small texts below byte threshold should not parallelize"
        );
    }

    // Sequential/parallel equivalence

    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_sequential_same_result() {
        // Force both paths and compare results
        let texts = vec!["Hello world", "Test text", "Sample data"];

        // Force sequential
        let seq_tokens = tokenize_texts(&texts);

        // Force parallel
        let par_tokens = tokenize_texts_par(&texts);

        assert_eq!(
            seq_tokens, par_tokens,
            "Sequential and parallel should produce identical results"
        );
    }

    #[test]
    fn test_batch_sizes_crossing_threshold() {
        // Test behavior around the 1000-text threshold
        let small_batch: Vec<String> = (0..100).map(|i| format!("Text {i}")).collect();
        let medium_batch: Vec<String> = (0..999).map(|i| format!("Text {i}")).collect();
        let large_batch: Vec<String> = (0..1001).map(|i| format!("Text {i}")).collect();

        let tokens_small = tokenize(&small_batch);
        let tokens_medium = tokenize(&medium_batch);
        let tokens_large = tokenize(&large_batch);

        assert_eq!(tokens_small.len(), 100);
        assert_eq!(tokens_medium.len(), 999);
        assert_eq!(tokens_large.len(), 1001);

        // Verify determinism across threshold
        for tokens_vec in [&tokens_small, &tokens_medium, &tokens_large] {
            for (i, tokens) in tokens_vec.iter().enumerate() {
                let text = format!("Text {i}");
                let expected = tokenize(&[text.as_str()]);
                assert_eq!(
                    tokens, &expected[0],
                    "Text {i} should tokenize consistently"
                );
            }
        }
    }

    // Unicode edge cases

    #[test]
    fn test_tokenize_mixed_scripts() {
        let texts = vec![
            "English text",         // Latin
            "日本語のテキスト",     // Japanese
            "مرحبا بالعالم",        // Arabic
            "Привет мир",           // Cyrillic
            "Mixed 日本語 English", // Mixed
        ];

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), texts.len());

        for (i, token_vec) in tokens.iter().enumerate() {
            assert!(
                !token_vec.is_empty(),
                "Text '{:?}' should produce tokens",
                texts[i]
            );
        }
    }

    #[test]
    fn test_tokenize_emojis_and_special_chars() {
        let texts = vec![
            "Hello 😀 world 🎉",
            "Math: ∑∫∂∇",
            "Arrows: →←↑↓",
            "Emoji sequence: 👨‍👩‍👧‍👦",
        ];

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), texts.len());

        for token_vec in &tokens {
            assert_ne!(token_vec.len(), 0);
        }
    }

    #[test]
    fn test_tokenize_combining_diacritics() {
        // Combining diacritics (é vs e + combining acute)
        let texts = vec![
            "café",         // Precomposed
            "cafe\u{0301}", // Decomposed (e + combining acute)
        ];

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 2);

        // Both should produce valid tokens
        for token_vec in &tokens {
            assert_ne!(token_vec.len(), 0);
        }
    }

    #[test]
    fn test_tokenize_zero_width_characters() {
        let texts = vec![
            "Hello\u{200B}world", // Zero-width space
            "Test\u{FEFF}text",   // Zero-width no-break space (BOM)
        ];

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 2);

        for token_vec in &tokens {
            assert_ne!(token_vec.len(), 0);
        }
    }

    // Boundary conditions

    #[cfg(feature = "parallel")]
    #[test]
    fn test_tokenize_very_long_single_text() {
        // Test with a 10MB text (should use SEQUENTIAL - only 1 text)
        let large_text = "This is a test sentence. ".repeat(400_000); // ~10MB
        let texts = vec![large_text.as_str()];

        assert!(
            !should_use_parallel(&texts),
            "Single text should use sequential"
        );

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 1);
        assert!(
            tokens[0].len() > 100_000,
            "Large text should produce many tokens"
        );
    }

    #[test]
    fn test_tokenize_empty_string() {
        let tokens = tokenize(&[""]);
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0].len(), 0);
    }

    #[test]
    fn test_tokenize_whitespace_only() {
        let texts = vec!["   ", "\t\t", "\n\n", "    \n\t  "];
        let tokens = tokenize(&texts);

        assert_eq!(tokens.len(), texts.len());
        // Whitespace-only strings may produce tokens (depending on BPE)
        // Just verify no panic and consistent behavior
        for (i, token_vec) in tokens.iter().enumerate() {
            let text = texts[i];
            let expected = tokenize(&[text]);
            assert_eq!(token_vec, &expected[0]);
        }
    }

    #[test]
    fn test_tokenize_repeated_characters() {
        // Long repetitions can stress tokenizer
        let texts = vec!["a".repeat(1000), "123".repeat(500), "🎉".repeat(200)];

        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 3);

        for token_vec in &tokens {
            assert_ne!(token_vec.len(), 0);
        }
    }

    #[test]
    fn test_tokenize_deterministic_parallel() {
        // Verify parallel tokenization is deterministic
        let texts: Vec<String> = (0..1500).map(|i| format!("Test text number {i}")).collect();

        let tokens1 = tokenize(&texts);
        let tokens2 = tokenize(&texts);
        let tokens3 = tokenize(&texts);

        assert_eq!(tokens1, tokens2);
        assert_eq!(tokens1, tokens3);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_should_use_parallel_edge_cases() {
        // Empty
        assert!(!should_use_parallel(&Vec::<&str>::new()));

        // Single small text
        assert!(!should_use_parallel(&["hello"]));

        // Single text at byte threshold (still sequential - only 1 text)
        let exactly_1mb = "a".repeat(1_000_000);
        assert!(
            !should_use_parallel(&[exactly_1mb.as_str()]),
            "Single text never parallelizes"
        );

        // 7 texts (below MIN_TEXTS_FOR_PARALLEL_CONSIDERATION)
        let seven_small: Vec<&str> = vec!["text"; 7];
        assert!(
            !should_use_parallel(&seven_small),
            "< 8 texts never parallelizes"
        );

        // 8 small texts (at threshold, but not enough bytes)
        let eight_small: Vec<&str> = vec!["text"; 8];
        assert!(
            !should_use_parallel(&eight_small),
            "8 small texts don't reach byte threshold"
        );

        // 8 large texts (at threshold, enough bytes)
        let large_text = "a".repeat(150_000); // 150KB each, 8 * 150KB = 1.2MB
        let eight_large: Vec<_> = (0..8).map(|_| large_text.as_str()).collect();
        assert!(
            should_use_parallel(&eight_large),
            "8 texts with >= 1MB should parallelize"
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_chunked_tokenization_correctness() {
        // Test that chunked parallel tokenization produces identical results to sequential
        use rayon::prelude::*;

        let texts: Vec<String> = (0..10000)
            .map(|i| format!("Test document {i} with varied content"))
            .collect();

        // Sequential reference
        let tokens_sequential: Vec<Vec<TokenId>> =
            texts.iter().map(|text| tokenize_one(text)).collect();

        // Chunked parallel (mimics the actual implementation in tokenize_texts_par)
        let chunk_size = (texts.len() / 100).max(1000);
        let token_chunks: Vec<Vec<Vec<TokenId>>> = texts
            .par_chunks(chunk_size)
            .map(|chunk| chunk.iter().map(|text| tokenize_one(text)).collect())
            .collect();
        let tokens_chunked: Vec<Vec<TokenId>> = token_chunks.into_iter().flatten().collect();

        // Verify lengths match
        assert_eq!(
            tokens_sequential.len(),
            tokens_chunked.len(),
            "Chunked and sequential should produce same number of token sequences"
        );

        // Verify each document's tokens match exactly
        for (i, (seq_tokens, chunked_tokens)) in tokens_sequential
            .iter()
            .zip(tokens_chunked.iter())
            .enumerate()
        {
            assert_eq!(
                seq_tokens, chunked_tokens,
                "Document {i}: token sequences don't match"
            );
        }
    }
}
