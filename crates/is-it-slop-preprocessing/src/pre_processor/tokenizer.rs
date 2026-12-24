//! Text tokenization with the embedded `joint-32k` byte-level BPE.
//!
//! The byte-pair tables (32,768 tokens, rank = id) are derived from `assets/joint-32k.tiktoken.gz`
//! by `build.rs` and read in place from the binary (see [`super::bpe`]). Text is split with the
//! `o200k` pre-tokenization pattern, then each piece is byte-pair encoded; the pattern and ranks
//! match the Hugging Face tokenizer the model trains on. Byte-level BPE has no out-of-vocabulary
//! tokens.
//!
//! Automatically switches between sequential and parallel processing based on workload:
//!
//! - Parallel: >= 1,000 texts, or >= 8 texts totalling >= 1 MB
//! - Sequential: anything smaller, including one text of any size (avoids thread overhead)

use std::{cell::RefCell, sync::LazyLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use regex_automata::{
    Anchored, Input,
    meta::{Cache, Regex},
};

use super::{
    TokenId, VOCAB_SIZE,
    bpe::{Node, PAIR_SLOTS, Tables},
};

macro_rules! table {
    ($file:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $file))
    };
}

/// The tables `build.rs` writes: little-endian `u16`s and `u32`s, read in place.
struct Embedded {
    token_bytes: &'static [u8],
    token_starts: &'static [[u8; 4]],
    nodes: &'static [[u8; 8]],
    labels: &'static [u8],
    prefixes: &'static [[u8; 2]],
    splits: &'static [[u8; 4]],
    pairs: &'static [[u8; 2]],
}

/// `bytes` as whole `N`-byte words.
const fn words<const N: usize>(bytes: &'static [u8]) -> &'static [[u8; N]] {
    let (words, rest) = bytes.as_chunks();
    assert!(rest.is_empty(), "a table is whole words");
    words
}

static TABLES: Embedded = Embedded {
    token_bytes: table!("token_bytes.bin"),
    token_starts: words(table!("token_starts.bin")),
    nodes: words(table!("trie_nodes.bin")),
    labels: table!("trie_labels.bin"),
    prefixes: words(table!("prefixes.bin")),
    splits: words(table!("splits.bin")),
    pairs: words(table!("pairs.bin")),
};

const _: () = {
    assert!(
        TABLES.token_starts.len() == VOCAB_SIZE + 1,
        "one start per token, plus the end"
    );
    assert!(TABLES.prefixes.len() == VOCAB_SIZE, "one prefix per token");
    assert!(TABLES.splits.len() == VOCAB_SIZE, "one split per token");
    assert!(TABLES.pairs.len() == PAIR_SLOTS, "the whole pair table");
    assert!(
        TABLES.nodes.len() == TABLES.labels.len(),
        "one label per trie node"
    );
};

const fn u32_at(words: &[[u8; 4]], index: usize) -> usize {
    u32::from_le_bytes(words[index]) as usize
}

impl Embedded {
    fn token_bytes(&self, token: TokenId) -> &'static [u8] {
        let token = usize::from(token);
        &self.token_bytes[u32_at(self.token_starts, token)..u32_at(self.token_starts, token + 1)]
    }
}

impl Tables for Embedded {
    fn token_len(&self, token: u16) -> usize {
        let token = usize::from(token);
        u32_at(self.token_starts, token + 1) - u32_at(self.token_starts, token)
    }

    fn node(&self, index: usize) -> Node {
        Node::from_le_bytes(self.nodes[index])
    }

    fn labels(&self) -> &[u8] {
        self.labels
    }

    fn prefix_of(&self, token: u16) -> u16 {
        u16::from_le_bytes(self.prefixes[usize::from(token)])
    }

    fn split(&self, token: u16) -> (u16, u16) {
        let [l0, l1, r0, r1] = self.splits[usize::from(token)];
        (u16::from_le_bytes([l0, l1]), u16::from_le_bytes([r0, r1]))
    }

    fn pair_at(&self, slot: usize) -> u16 {
        u16::from_le_bytes(self.pairs[slot])
    }
}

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
    split: Regex,
}

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| Tokenizer {
    split: Regex::new_many(&SPLIT_PATTERNS).expect("the split patterns are valid"),
});

thread_local! {
    /// This thread's search cache for [`Tokenizer::split`]. The regex's own cache pool costs a
    /// lock per search on every thread but the first to use it, and a fresh cache per text loses
    /// the lazy DFA states it has built.
    static SPLIT_CACHE: RefCell<Cache> = RefCell::new(TOKENIZER.split.create_cache());
}

impl Tokenizer {
    fn encode(&self, text: &str) -> Vec<TokenId> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        let mut reached = Vec::new();
        SPLIT_CACHE.with_borrow_mut(|cache| {
            for piece in self.pieces(text, cache) {
                TABLES.encode_into(piece.as_bytes(), &mut ids, &mut reached);
            }
        });
        ids.into_iter()
            .map(|id| TokenId::new(id).expect("the tables only hold vocabulary ids"))
            .collect()
    }

    const fn pieces<'a>(&'a self, text: &'a str, cache: &'a mut Cache) -> Pieces<'a> {
        Pieces {
            split: &self.split,
            cache,
            text,
            last: 0,
        }
    }
}

/// Pre-tokenization pieces of a text. Emulates the `\s+(?!\S)` look-ahead by dropping the final
/// character of a [`LOOKAHEAD_PATTERN`] match.
struct Pieces<'a> {
    split: &'a Regex,
    cache: &'a mut Cache,
    text: &'a str,
    last: usize,
}

impl<'a> Iterator for Pieces<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        let input = Input::new(&self.text[self.last..]).anchored(Anchored::Yes);
        let found = self.split.search_with(self.cache, &input)?;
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
fn tokenize_texts_par(texts: &[&str]) -> Vec<Vec<TokenId>> {
    let tokenizer = &*TOKENIZER;
    texts
        .par_iter()
        .map(|text| tokenizer.encode(text))
        .collect()
}

fn tokenize_texts(texts: &[&str]) -> Vec<Vec<TokenId>> {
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
/// Returns one token id sequence per text. With the `parallel` feature, large workloads (>= 1,000
/// texts, or >= 8 texts totalling >= 1 MB) run in parallel.
#[must_use]
pub fn tokenize<T: AsRef<str>>(texts: &[T]) -> Vec<Vec<TokenId>> {
    tokenize_strs(&crate::as_strs(texts))
}

/// Byte length of one token: the encoding is byte-level, so a text's tokens' lengths sum to its
/// byte length and prefix sums give token positions back in the text.
#[must_use]
pub fn token_len(token: TokenId) -> usize {
    TABLES.token_len(token.get())
}

/// The bytes of one token.
#[must_use]
pub fn token_bytes(token: TokenId) -> &'static [u8] {
    TABLES.token_bytes(token)
}

/// Decode token ids back to the bytes they encode.
#[must_use]
pub fn decode(tokens: &[TokenId]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|&token| TABLES.token_bytes(token))
        .copied()
        .collect()
}

#[cfg(feature = "parallel")]
fn tokenize_strs(texts: &[&str]) -> Vec<Vec<TokenId>> {
    if should_use_parallel(texts) {
        tokenize_texts_par(texts)
    } else {
        tokenize_texts(texts)
    }
}

#[cfg(not(feature = "parallel"))]
fn tokenize_strs(texts: &[&str]) -> Vec<Vec<TokenId>> {
    tokenize_texts(texts)
}

#[cfg(test)]
mod tests {
    use ::bpe::byte_pair_encoding::{BytePairEncoding as ReferenceBpe, read_tiktoken};

    use super::*;

    /// The `bpe` crate's encoder over the same dictionary, the reference for [`TABLES`]. It also
    /// parses the dictionary independently of `build.rs`.
    fn reference() -> ReferenceBpe {
        use std::io::Read;
        let gzipped = include_bytes!("../../assets/joint-32k.tiktoken.gz");
        let mut dictionary = String::new();
        flate2::read::GzDecoder::new(&gzipped[..])
            .read_to_string(&mut dictionary)
            .unwrap();
        let tokens = read_tiktoken(&dictionary).unwrap();
        ReferenceBpe::from_dictionary(tokens, Some(8_950_938_444_818_179_001))
    }

    #[test]
    fn tables_hold_the_bpe_crate_vocabulary() {
        let reference = reference();
        assert_eq!(reference.num_tokens(), VOCAB_SIZE);
        for id in 0..u16::try_from(VOCAB_SIZE).unwrap() {
            let token = TokenId::new(id).unwrap();
            assert_eq!(
                token_bytes(token),
                reference.token_bytes(u32::from(id)),
                "token {id}"
            );
        }
    }

    #[test]
    fn tables_encode_like_the_bpe_crate() {
        let reference = reference();
        let encode = |bytes: &[u8]| {
            let mut ids = Vec::new();
            TABLES.encode_into(bytes, &mut ids, &mut Vec::new());
            ids.into_iter().map(u32::from).collect::<Vec<_>>()
        };
        // Runs of random tokens, so merges straddle token boundaries.
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut bytes = Vec::new();
        for _ in 0..20_000 {
            bytes.clear();
            for _ in 0..=state % 12 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let id = TokenId::new(u16::try_from(state % VOCAB_SIZE as u64).unwrap()).unwrap();
                bytes.extend(token_bytes(id));
            }
            assert_eq!(
                encode(&bytes),
                reference.encode_via_backtracking(&bytes),
                "{bytes:?}"
            );
        }
        let text = "Byte-pair encoding: don't re-merge 1234567 tokens\u{2014}naïve café 🦀!\n\n  ";
        let mut cache = TOKENIZER.split.create_cache();
        for piece in TOKENIZER.pieces(text, &mut cache) {
            assert_eq!(
                encode(piece.as_bytes()),
                reference.encode_via_backtracking(piece.as_bytes())
            );
        }
    }

    #[test]
    fn test_tokenize_basic() {
        let texts = vec!["Hello world", "Test"];
        let tokens = tokenize(&texts);
        assert_eq!(tokens.len(), 2);
        assert_ne!(tokens[0].len(), 0);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn large_batches_tokenize_in_parallel_in_input_order() {
        let texts: Vec<String> = (0..8)
            .map(|i| format!("Document {i}. {}", "Some words to tokenize. ".repeat(6_000)))
            .collect();
        assert!(texts.iter().map(String::len).sum::<usize>() >= MIN_BYTES_FOR_PARALLEL);
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        assert!(should_use_parallel(&refs));
        let expected: Vec<_> = refs.iter().map(|text| tokenize_one(text)).collect();
        assert_eq!(tokenize(&texts), expected);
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
    fn test_tokenize_1mb_single_text_sequential() {
        // Fewer than 8 texts never parallelize, whatever their size.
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
        let seven_huge: Vec<_> = std::iter::repeat_n(huge_text.as_str(), 7).collect();
        assert!(
            !should_use_parallel(&seven_huge),
            "< 8 texts never parallelize"
        );

        // 8 texts with enough bytes: should parallelize
        let eight_huge: Vec<_> = std::iter::repeat_n(huge_text.as_str(), 8).collect();
        assert!(
            should_use_parallel(&eight_huge),
            "8 texts with >= 1MB should parallelize"
        );

        // 8 texts without enough bytes: should not parallelize
        let small_text = "hello";
        let eight_small: Vec<_> = std::iter::repeat_n(small_text, 8).collect();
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
        let eight_large: Vec<_> = std::iter::repeat_n(large_text.as_str(), 8).collect();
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
