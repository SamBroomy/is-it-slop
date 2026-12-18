//! Text to the model's rectangular id grid — the one encoding shared by training and inference.
//!
//! Strip (optionally clean), tokenize with the embedded `joint-32k` BPE, and cut constant-size
//! non-overlapping chunks, padding the remainder. Token ids are the embedding rows directly; the
//! padding row is [`PAD_ID`]. Inference reconstructs the encoding a model was trained with from
//! its shipped config via [`DocumentEncoder::from_bundle`].

use std::{borrow::Cow, ops::Range};

use crate::{
    as_strs,
    pre_processor::{
        PAD_ID, TokenId, VOCAB_SIZE, text_cleaner_for_inference, token_len, tokenize, tokenize_one,
    },
};

/// The tokenizer name a bundle's `encoder_config.json` records.
pub const TOKENIZER_NAME: &str = "joint-32k";

/// Tokens per chunk.
pub const CHUNK_SIZE: usize = 256;

/// Chunks per training window.
pub const TRAINING_MAX_CHUNKS: usize = 8;

/// Chunks per document when evaluating on a fixed-size grid ([`DocumentEncoder::encode_batch`]).
/// Inference ([`DocumentEncoder::encode_chunks`]) is not capped.
pub const EVAL_MAX_CHUNKS: usize = 32;

/// Failures loading or validating encoder artifacts.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EncoderError {
    /// `encoder_config.json` (de)serialization failure.
    #[error(transparent)]
    Config(#[from] serde_json::Error),
    /// The bundle was produced by a preprocessing crate this one is not semver-compatible with, so
    /// its encoding cannot be assumed identical.
    #[error("bundle preprocessing_version {bundle} is not compatible with this crate's {current}")]
    IncompatibleVersion {
        /// What the bundle records.
        bundle: String,
        /// This crate's version.
        current: String,
    },
    /// The bundle was encoded with a tokenizer this crate does not ship.
    #[error("bundle tokenizer {0:?} is not {TOKENIZER_NAME}")]
    UnsupportedTokenizer(String),
    /// The bundle used overlapping chunks; this encoder cuts contiguous ones.
    #[error("bundle overlap {0} is not 0; this encoder cuts contiguous chunks")]
    UnsupportedOverlap(usize),
    /// `encoder_config.json` describes a different vocabulary than the embedded one.
    #[error(
        "bundle vocabulary (size {vocab_size}, pad {pad_id}) is not {TOKENIZER_NAME} \
         (size {VOCAB_SIZE}, pad {PAD_ID})"
    )]
    VocabularyMismatch {
        /// The bundle's vocabulary size.
        vocab_size: usize,
        /// The bundle's padding id.
        pad_id: u16,
    },
    /// Grid dimensions or `min_fill` are invalid and would panic during chunking.
    #[error(
        "invalid encoder grid (chunk_size={chunk_size}, max_chunks={max_chunks}, min_fill={min_fill})"
    )]
    InvalidGrid {
        /// Tokens per chunk (must be > 0).
        chunk_size: usize,
        /// Chunks per training window (must be > 0).
        max_chunks: usize,
        /// Minimum trailing chunk fill ratio (must be in `[0.0, 1.0]`).
        min_fill: f64,
    },
}

/// The bundle's `encoder_config.json`: everything inference needs to reproduce this encoding.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct EncoderBundleConfig {
    /// Which build of this crate produced the bundle; inference must tokenize identically.
    pub preprocessing_version: String,
    /// The BPE scheme behind the token ids.
    pub tokenizer: String,
    /// Tokens per chunk.
    pub chunk_size: usize,
    /// The training-time chunk budget; the network accepts any count.
    pub max_chunks_seen_in_training: usize,
    /// Drop a trailing chunk this empty.
    pub min_fill: f64,
    /// Chunks are contiguous and non-overlapping.
    pub overlap: usize,
    /// Number of tokens; ids are `0..vocab_size`.
    pub vocab_size: usize,
    /// Id for padding.
    pub pad_id: u16,
}

/// One document, encoded to the rectangular `[max_chunks * chunk_size]` grid of token ids
/// (padding included), plus its label.
///
/// Ids are `u16`: the vocabulary and the padding id fit, and the compact width keeps a full
/// encoded split ~4x smaller in memory than wide ids would.
#[derive(Debug, Clone)]
pub struct EncodedDocument {
    /// Token ids, row-major `[max_chunks, chunk_size]`.
    pub ids: Vec<u16>,
    /// 1.0 for AI, 0.0 for human.
    pub label: f32,
}

/// A token and the bytes of the raw input it came from; see [`DocumentEncoder::encode_with_spans`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenSpan {
    /// The token id.
    pub id: TokenId,
    /// Byte range of the raw input this token covers.
    pub span: Range<usize>,
}

/// One raw text encoded for inference in a single pass: the chunk grid the model reads, and the
/// bytes of the raw text behind every token and chunk; see [`DocumentEncoder::encode_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedText {
    /// Chunk ids, row-major `[chunks, chunk_size]`, only the last chunk padded.
    pub ids: Vec<u16>,
    /// Every token of the text with the bytes of the raw input it covers, in order.
    pub spans: Vec<TokenSpan>,
    /// The tokens of each chunk, as ranges into `spans`. Tokens a dropped tail leaves out belong
    /// to no chunk.
    pub chunks: Vec<Range<usize>>,
}

/// Whether the encoder cleans text before tokenizing.
///
/// The training parquets were cleaned during dataset curation, so the training path tokenizes
/// them as-is; raw user input at inference gets the universal cleanup first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextCleaning {
    /// Tokenize the input as-is (training on curated data).
    Off,
    /// Apply the universal inference cleaner first (raw user input).
    Inference,
}

/// Encodes documents into `[max_chunks, chunk_size]` grids of token ids.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentEncoder {
    chunk_size: usize,
    max_chunks: usize,
    min_fill: f64,
    cleaning: TextCleaning,
}

impl Default for DocumentEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DocumentEncoder {
    /// The id padding is filled with.
    #[must_use]
    pub const fn pad_id(&self) -> u16 {
        PAD_ID
    }

    /// The frozen encoding: 256-token chunks, 8-chunk training budget, 10% minimum fill.
    /// Cleaning is off — the training path encodes curated data.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            chunk_size: CHUNK_SIZE,
            max_chunks: TRAINING_MAX_CHUNKS,
            min_fill: 0.10,
            cleaning: TextCleaning::Off,
        }
    }

    /// Reconstruct the encoder a bundle shipped: the exact grid shape the model was trained
    /// with, with inference cleaning on for raw user input.
    ///
    /// Refuses a bundle whose `preprocessing_version` is not semver-compatible with this crate,
    /// since a different encoder would load fine and be quietly worse.
    ///
    /// # Errors
    ///
    /// Returns [`EncoderError`] if the config is invalid, the preprocessing version is
    /// incompatible, or the config describes a different tokenizer than the embedded one.
    pub fn from_bundle(config_json: &str) -> Result<Self, EncoderError> {
        let config: EncoderBundleConfig = serde_json::from_str(config_json)?;
        let current = env!("CARGO_PKG_VERSION");
        if !compatible_versions(&config.preprocessing_version, current) {
            return Err(EncoderError::IncompatibleVersion {
                bundle: config.preprocessing_version,
                current: current.to_owned(),
            });
        }
        if config.tokenizer != TOKENIZER_NAME {
            return Err(EncoderError::UnsupportedTokenizer(config.tokenizer));
        }
        if config.overlap != 0 {
            return Err(EncoderError::UnsupportedOverlap(config.overlap));
        }
        if config.chunk_size == 0
            || config.max_chunks_seen_in_training == 0
            || !(0.0..=1.0).contains(&config.min_fill)
        {
            return Err(EncoderError::InvalidGrid {
                chunk_size: config.chunk_size,
                max_chunks: config.max_chunks_seen_in_training,
                min_fill: config.min_fill,
            });
        }
        if config.vocab_size != VOCAB_SIZE || config.pad_id != PAD_ID {
            return Err(EncoderError::VocabularyMismatch {
                vocab_size: config.vocab_size,
                pad_id: config.pad_id,
            });
        }
        Ok(Self {
            chunk_size: config.chunk_size,
            max_chunks: config.max_chunks_seen_in_training,
            min_fill: config.min_fill,
            cleaning: TextCleaning::Inference,
        })
    }

    /// Override the grid shape (for tests and experiments; the defaults are the frozen recipe).
    ///
    /// # Panics
    ///
    /// Panics if `chunk_size` or `max_chunks` is zero, or if `min_fill` is outside `[0.0, 1.0]`.
    #[must_use]
    pub fn with_grid(mut self, chunk_size: usize, max_chunks: usize, min_fill: f64) -> Self {
        assert!(chunk_size > 0, "chunk_size must be positive");
        assert!(max_chunks > 0, "max_chunks must be positive");
        assert!(
            (0.0..=1.0).contains(&min_fill),
            "min_fill must be in [0.0, 1.0], got {min_fill}"
        );
        self.chunk_size = chunk_size;
        self.max_chunks = max_chunks;
        self.min_fill = min_fill;
        self
    }

    /// Override the cleaning mode.
    #[must_use]
    pub const fn with_cleaning(mut self, cleaning: TextCleaning) -> Self {
        self.cleaning = cleaning;
        self
    }

    /// Tokens per chunk.
    #[must_use]
    pub const fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Chunk slots per document grid.
    #[must_use]
    pub const fn max_chunks(&self) -> usize {
        self.max_chunks
    }

    /// Everything the bundle's `encoder_config.json` records.
    #[must_use]
    pub fn bundle_config(&self) -> EncoderBundleConfig {
        EncoderBundleConfig {
            preprocessing_version: env!("CARGO_PKG_VERSION").to_owned(),
            tokenizer: TOKENIZER_NAME.to_owned(),
            chunk_size: self.chunk_size,
            max_chunks_seen_in_training: self.max_chunks,
            min_fill: self.min_fill,
            overlap: 0,
            vocab_size: VOCAB_SIZE,
            pad_id: PAD_ID,
        }
    }

    /// Clean (per the encoder's mode), trim, and tokenize; tokenization parallelizes internally
    /// for large batches.
    fn token_lists(&self, texts: &[&str]) -> Vec<Vec<TokenId>> {
        match self.cleaning {
            TextCleaning::Off => {
                let trimmed: Vec<&str> = texts.iter().map(|t| t.trim()).collect();
                tokenize(&trimmed)
            }
            TextCleaning::Inference => {
                let cleaner = text_cleaner_for_inference();
                let cleaned: Vec<String> = cleaner.clean_batch(texts);
                let trimmed: Vec<&str> = cleaned.iter().map(|t| t.trim()).collect();
                tokenize(&trimmed)
            }
        }
    }

    /// The text the tokenizer sees for one document: [`Self::token_lists`] for a single text.
    fn cleaned<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self.cleaning {
            TextCleaning::Off => Cow::Borrowed(text.trim()),
            TextCleaning::Inference => match text_cleaner_for_inference().clean(text) {
                Cow::Borrowed(cleaned) => Cow::Borrowed(cleaned.trim()),
                Cow::Owned(cleaned) => {
                    let trimmed = cleaned.trim();
                    if trimmed.len() == cleaned.len() {
                        Cow::Owned(cleaned)
                    } else {
                        Cow::Owned(trimmed.to_owned())
                    }
                }
            },
        }
    }

    /// The text of each chunk the model scores for `text`, in order.
    ///
    /// Same cleaning, tokenization and chunking as [`Self::encode_batch_chunks`], so the k-th
    /// string is what the k-th chunk holds. Text a tail rule drops is absent;
    /// a document that tokenizes to nothing yields one empty chunk, matching the model's
    /// always-real first slot. Chunk boundaries fall between tokens, so they are snapped forward
    /// to the next character boundary when a token straddles one.
    ///
    /// # Panics
    ///
    /// Panics if a token boundary cannot be mapped to a character boundary; byte-level BPE
    /// boundaries are always valid.
    #[must_use]
    pub fn chunk_texts(&self, text: &str) -> Vec<String> {
        let cleaned = self.cleaned(text);
        let tokens = tokenize_one(&cleaned);

        // Byte offset of every token boundary; byte-level BPE covers the text exactly.
        let mut starts = Vec::with_capacity(tokens.len() + 1);
        let mut end = 0;
        starts.push(end);
        for &token in &tokens {
            end += token_len(token);
            starts.push(end);
        }
        debug_assert_eq!(
            end,
            cleaned.len(),
            "token byte offsets must cover the cleaned text"
        );

        let boundary = |byte: usize| -> usize {
            (byte..=cleaned.len())
                .find(|&b| cleaned.is_char_boundary(b))
                .expect("the end of the text is a char boundary")
        };
        self.chunk_ranges(tokens.len())
            .map(|chunk| {
                cleaned[boundary(starts[chunk.start])..boundary(starts[chunk.end])].to_owned()
            })
            .collect()
    }

    /// Encode one raw text for inference with one cleaning and one tokenization: the chunk ids
    /// the model reads, plus the raw bytes behind every token and chunk.
    ///
    /// The ids and chunks are those of [`Self::encode_chunks`], and the spans those of
    /// [`Self::encode_with_spans`].
    #[must_use]
    pub fn encode_text(&self, raw: &str) -> EncodedText {
        let (cleaned, origin) = self.cleaned_with_offsets(raw);
        let tokens = tokenize_one(&cleaned);
        let chunks: Vec<Range<usize>> = self.chunk_ranges(tokens.len()).collect();
        EncodedText {
            ids: self.chunk_ids(&tokens),
            spans: token_spans(&tokens, &origin),
            chunks,
        }
    }

    /// Tokenize `raw` the way the encoder does and pair every token with the bytes of `raw` it
    /// covers, so a token (or a run of them, such as a chunk) maps back to exact source text.
    ///
    /// Cleaning is tracked byte by byte (see [`TextCleaner::clean_with_offsets`]), so a token that
    /// overlaps text the cleaner rewrote covers the whole original text. Two tokens that split a
    /// multi-byte character share its range. Spans always lie on character boundaries of `raw`,
    /// and tokens stay in text order.
    ///
    /// [`TextCleaner::clean_with_offsets`]: crate::pre_processor::TextCleaner::clean_with_offsets
    #[must_use]
    pub fn encode_with_spans(&self, raw: &str) -> Vec<TokenSpan> {
        let (cleaned, origin) = self.cleaned_with_offsets(raw);
        token_spans(&tokenize_one(&cleaned), &origin)
    }

    /// The tokenizer's input for `raw` — [`Self::cleaned`] — with, for each of its bytes, the byte
    /// range of `raw` it came from.
    fn cleaned_with_offsets(&self, raw: &str) -> (String, Vec<Range<usize>>) {
        let (text, origin) = match self.cleaning {
            TextCleaning::Off => {
                let origin = raw
                    .char_indices()
                    .flat_map(|(at, c)| std::iter::repeat_n(at..at + c.len_utf8(), c.len_utf8()))
                    .collect();
                (raw.to_owned(), origin)
            }
            TextCleaning::Inference => text_cleaner_for_inference().clean_with_offsets(raw),
        };
        let start = text.len() - text.trim_start().len();
        let end = (start + text.trim().len()).max(start);
        (text[start..end].to_owned(), origin[start..end].to_vec())
    }

    /// Encode a batch of raw texts with their labels, one grid per document.
    ///
    /// A document longer than the grid is truncated — this is the evaluation-side encoding,
    /// where one document must yield exactly one prediction.
    pub fn encode_batch<T: AsRef<str>>(&self, texts: &[T], labels: &[f32]) -> Vec<EncodedDocument> {
        self.encode_strs(&as_strs(texts), labels)
    }

    fn encode_strs(&self, texts: &[&str], labels: &[f32]) -> Vec<EncodedDocument> {
        assert_eq!(
            texts.len(),
            labels.len(),
            "every text needs exactly one label"
        );
        self.token_lists(texts)
            .iter()
            .zip(labels)
            .map(|(tokens, &label)| EncodedDocument {
                ids: self.grid(tokens),
                label,
            })
            .collect()
    }

    /// Encode a batch for training, splitting long documents instead of truncating them.
    ///
    /// A document longer than the `max_chunks * chunk_size` grid becomes several training
    /// examples — consecutive full grids plus the remainder — so no text is discarded (the
    /// campaign measured real headroom in the 2000+-token band that truncation was leaving on
    /// the table). Every fragment carries the document's label, which is exact for whole-document
    /// labels. A trailing fragment shorter than `min_fill * chunk_size` tokens is dropped, the
    /// window-level analogue of `grid`'s trailing-chunk rule. Evaluation must use
    /// [`Self::encode_batch`] instead: fragments would count as extra documents in split-level
    /// metrics.
    pub fn encode_batch_split<T: AsRef<str>>(
        &self,
        texts: &[T],
        labels: &[f32],
    ) -> Vec<EncodedDocument> {
        self.encode_split_strs(&as_strs(texts), labels)
    }

    fn encode_split_strs(&self, texts: &[&str], labels: &[f32]) -> Vec<EncodedDocument> {
        assert_eq!(
            texts.len(),
            labels.len(),
            "every text needs exactly one label"
        );
        self.token_lists(texts)
            .iter()
            .zip(labels)
            .flat_map(|(tokens, &label)| {
                self.split_grids(tokens)
                    .into_iter()
                    .map(move |ids| EncodedDocument { ids, label })
            })
            .collect()
    }

    /// Encode a single document for inference: its real chunks, row-major `[chunks, chunk_size]`,
    /// with only the last chunk padded.
    #[must_use]
    pub fn encode_chunks(&self, text: &str) -> Vec<u16> {
        let cleaned = self.cleaned(text);
        let tokens = tokenize_one(&cleaned);
        self.chunk_ids(&tokens)
    }

    /// Encode a batch for inference: each document's real chunks, row-major
    /// `[chunks, chunk_size]`, with only the last chunk padded.
    ///
    /// The model's chunk axis is dynamic — `max_chunks` is a training budget, not a limit — so
    /// inference hands it exactly the chunks the document fills (always at least one) and pays
    /// for no padding rows. The chunks are the same ones [`Self::encode_batch_split`]'s window
    /// tiling produces, minus the padding that made every window `max_chunks` tall.
    pub fn encode_batch_chunks<T: AsRef<str>>(&self, texts: &[T]) -> Vec<Vec<u16>> {
        self.encode_chunks_strs(&as_strs(texts))
    }

    fn encode_chunks_strs(&self, texts: &[&str]) -> Vec<Vec<u16>> {
        self.token_lists(texts)
            .iter()
            .map(|tokens| self.chunk_ids(tokens))
            .collect()
    }

    /// Every real chunk of the tokens, `chunk_size` ids each, the last padded.
    fn chunk_ids(&self, tokens: &[TokenId]) -> Vec<u16> {
        let cs = self.chunk_size;
        let ranges: Vec<Range<usize>> = self.chunk_ranges(tokens.len()).collect();
        let mut out = vec![PAD_ID; ranges.len() * cs];
        for (k, chunk) in ranges.into_iter().enumerate() {
            for (slot, &token) in out[k * cs..].iter_mut().zip(&tokens[chunk]) {
                *slot = token.get();
            }
        }
        out
    }

    /// One grid per `max_chunks * chunk_size` window of the tokens; see
    /// [`Self::encode_batch_split`] for the tail rule.
    fn split_grids(&self, tokens: &[TokenId]) -> Vec<Vec<u16>> {
        self.window_ranges(tokens.len())
            .map(|window| self.grid(&tokens[window]))
            .collect()
    }

    /// Fill a `[max_chunks * chunk_size]` grid with contiguous, non-overlapping chunks.
    ///
    /// The final chunk is padded rather than back-filled from earlier text: duplication is
    /// measurably harmful and padding is masked out by the model.
    fn grid(&self, tokens: &[TokenId]) -> Vec<u16> {
        let cs = self.chunk_size;
        let mut out = vec![PAD_ID; self.max_chunks * cs];
        for (k, chunk) in self.chunk_ranges_in(0..tokens.len()).enumerate() {
            for (slot, &token) in out[k * cs..].iter_mut().zip(&tokens[chunk]) {
                *slot = token.get();
            }
        }
        out
    }

    /// Token ranges of every chunk the model scores, in order across windows: the one
    /// definition of "which tokens are real" that the grids and [`Self::chunk_texts`] share.
    fn chunk_ranges(&self, n_tokens: usize) -> impl Iterator<Item = Range<usize>> {
        self.window_ranges(n_tokens)
            .flat_map(move |window| self.chunk_ranges_in(window))
    }

    /// Token ranges of the `max_chunks * chunk_size` windows tiling a document. A trailing
    /// window shorter than `min_fill * chunk_size` tokens is dropped; there is always at least
    /// one window.
    fn window_ranges(&self, n_tokens: usize) -> impl Iterator<Item = Range<usize>> {
        let span = self.max_chunks * self.chunk_size;
        let full = n_tokens / span;
        let tail = n_tokens % span;
        let tail = f64::from(u32::try_from(tail).expect("token count fits u32"));
        let chunk_size = f64::from(u32::try_from(self.chunk_size).expect("chunk size fits u32"));
        let keep_tail = tail >= self.min_fill * chunk_size;
        let windows = (full + usize::from(keep_tail)).max(1);
        (0..windows).map(move |w| w * span..((w + 1) * span).min(n_tokens))
    }

    /// Token ranges of the chunks within one window.
    ///
    /// A trailing chunk below `min_fill` is dropped unless it is the only one, since with no
    /// overlap it discards at most `min_fill * chunk_size` tokens. An empty window still has
    /// one (empty) chunk: the model always treats slot 0 as real.
    fn chunk_ranges_in(&self, window: Range<usize>) -> impl Iterator<Item = Range<usize>> {
        let cs = self.chunk_size;
        let n_full = window.len() / cs;
        let remainder = window.len() % cs;
        let remainder = f64::from(u32::try_from(remainder).expect("token count fits u32"));
        let chunk_size = f64::from(u32::try_from(cs).expect("chunk size fits u32"));
        let keep_tail = remainder >= self.min_fill * chunk_size;
        let n_chunks = (n_full + usize::from(keep_tail)).clamp(1, self.max_chunks);
        (0..n_chunks)
            .map(move |k| window.start + k * cs..(window.start + (k + 1) * cs).min(window.end))
    }
}

/// Pair each token with the span of the raw input its bytes came from, given the raw range of
/// each byte of the tokenized text.
fn token_spans(tokens: &[TokenId], origin: &[Range<usize>]) -> Vec<TokenSpan> {
    let mut start = 0;
    tokens
        .iter()
        .map(|&token| {
            let end = start + token_len(token);
            let covered = &origin[start..end];
            start = end;
            TokenSpan {
                id: token,
                span: covered.iter().map(|r| r.start).min().unwrap_or(0)
                    ..covered.iter().map(|r| r.end).max().unwrap_or(0),
            }
        })
        .collect()
}

/// Cargo's compatibility rule: the same major, and also the same minor while the major is 0.
/// Pre-release and build tags are ignored; anything unparsable is incompatible.
fn compatible_versions(a: &str, b: &str) -> bool {
    fn major_minor(version: &str) -> Option<(u64, u64)> {
        let mut parts = version.split(['.', '-', '+']);
        let major = parts.next()?.parse().ok()?;
        let minor = parts.next()?.parse().ok()?;
        Some((major, minor))
    }
    match (major_minor(a), major_minor(b)) {
        (Some((0, minor_a)), Some((0, minor_b))) => minor_a == minor_b,
        (Some((major_a, _)), Some((major_b, _))) => major_a == major_b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pre_processor::{decode, token_bytes};

    fn encoder(chunk_size: usize, max_chunks: usize) -> DocumentEncoder {
        DocumentEncoder::new().with_grid(chunk_size, max_chunks, 0.10)
    }

    fn grid(enc: &DocumentEncoder, tokens: &[TokenId]) -> Vec<u16> {
        enc.grid(tokens)
    }

    /// Token ids `0..n`, which `joint-32k` assigns to single bytes, so tests can chunk without
    /// caring what the text tokenizes to.
    fn ids(n: u16) -> Vec<TokenId> {
        (0..n).map(|id| TokenId::new(id).unwrap()).collect()
    }

    fn tokens_of(raw: &[u16]) -> Vec<TokenId> {
        raw.iter().map(|&id| TokenId::new(id).unwrap()).collect()
    }

    #[test]
    fn defaults_are_the_frozen_recipe() {
        let enc = DocumentEncoder::new();
        assert_eq!(enc.chunk_size(), 256);
        assert_eq!(enc.max_chunks(), 8);
        assert_eq!(enc.pad_id(), 32_768);
        assert_eq!(EVAL_MAX_CHUNKS, 32);
        let config = enc.bundle_config();
        assert_eq!(config.tokenizer, "joint-32k");
        assert_eq!((config.vocab_size, config.pad_id), (32_768, 32_768));
    }

    #[test]
    fn chunking_matches_python_semantics() {
        let enc = encoder(4, 3);
        let pad = enc.pad_id();

        // Empty: all pad (the model's slot-0 clamp keeps the forward finite).
        assert_eq!(grid(&enc, &[]), vec![pad; 12]);

        // Exact multiple: two full chunks, third slot padded.
        assert_eq!(
            grid(&enc, &tokens_of(&[0, 1, 2, 3, 4, 5, 0, 1])),
            vec![0, 1, 2, 3, 4, 5, 0, 1, pad, pad, pad, pad]
        );

        // Remainder above min_fill (1 >= 0.4): trailing partial chunk kept.
        assert_eq!(
            grid(&enc, &tokens_of(&[0, 1, 2, 3, 4])),
            vec![0, 1, 2, 3, 4, pad, pad, pad, pad, pad, pad, pad]
        );

        // A short single chunk is always kept even below min_fill of a *second* chunk.
        assert_eq!(grid(&enc, &tokens_of(&[5])), {
            let mut want = vec![pad; 12];
            want[0] = 5;
            want
        });

        // Longer than the budget: truncated at max_chunks.
        let got = grid(&enc, &ids(20));
        assert_eq!(got.len(), 12);
        assert!(got.iter().all(|&r| r != pad), "a full grid has no padding");
    }

    #[test]
    fn min_fill_drops_a_nearly_empty_tail() {
        // chunk_size 10, min_fill 0.2: the threshold is 2 tokens, and Python's rule is
        // `remainder >= min_fill * chunk_size` — at the boundary the tail is kept.
        let enc = encoder(10, 2).with_grid(10, 2, 0.2);
        let pad = enc.pad_id();

        // remainder 1 < 2 (=0.2*10): tail dropped.
        let got = enc.grid(&ids(11));
        assert!(
            got[10..].iter().all(|&r| r == pad),
            "tail below min_fill is dropped"
        );

        // remainder 2 == 2: tail kept.
        let got = enc.grid(&ids(12));
        assert!(
            got[10..12].iter().all(|&r| r != pad),
            "tail at min_fill is kept"
        );
    }

    #[test]
    fn splitting_covers_every_window_and_drops_a_runt_tail() {
        // chunk_size 4, max_chunks 3: a window spans 12 tokens; min_fill 0.10 keeps any tail
        // window of >= 0.4 tokens, i.e. any non-empty one.
        let enc = encoder(4, 3);
        let pad = enc.pad_id();

        // 30 tokens: two full windows plus a 6-token tail -> three grids.
        let tokens = ids(30);
        let grids = enc.split_grids(&tokens);
        assert_eq!(grids.len(), 3);
        assert!(grids[0].iter().all(|&r| r != pad), "window 0 is full");
        assert!(grids[1].iter().all(|&r| r != pad), "window 1 is full");
        // The tail window holds 6 tokens: one full chunk plus a kept 2-token remainder.
        assert_eq!(grids[2].iter().filter(|&&r| r != pad).count(), 6);

        // Windows tile the document: window w starts at token 12*w.
        assert_eq!(grids[1][0], tokens[12].get());
        assert_eq!(grids[2][0], tokens[24].get());

        // A short document is one grid, identical to the truncating path.
        let short = ids(5);
        assert_eq!(enc.split_grids(&short), vec![enc.grid(&short)]);
        assert_eq!(enc.split_grids(&[]), vec![enc.grid(&[])]);

        // A runt tail below min_fill of one chunk is dropped: threshold 2 tokens at min_fill 0.2.
        let enc = encoder(10, 2).with_grid(10, 2, 0.2);
        assert_eq!(
            enc.split_grids(&ids(21)).len(),
            1,
            "1-token tail window dropped"
        );
        assert_eq!(
            enc.split_grids(&ids(22)).len(),
            2,
            "tail at the threshold kept"
        );
    }

    /// Chunks the model would score for `text`.
    fn real_chunks(enc: &DocumentEncoder, text: &str) -> usize {
        enc.encode_batch_chunks(&[text]).remove(0).len() / enc.chunk_size()
    }

    #[test]
    fn chunk_ids_are_the_window_grids_without_their_padding_rows() {
        // The training tiling pads every window to max_chunks rows; inference keeps just the real
        // rows. Both must agree on which tokens land in which chunk, including the tail rules.
        let enc = encoder(4, 3);
        let pad = enc.pad_id();
        for n in [0_u16, 1, 3, 4, 5, 12, 13, 24, 25, 30, 100] {
            let tokens = ids(n);
            let from_windows: Vec<u16> = enc
                .split_grids(&tokens)
                .iter()
                .flat_map(|grid| grid.chunks(4))
                .filter(|row| row.iter().any(|&r| r != pad))
                .flatten()
                .copied()
                .collect();
            let chunk_ids = enc.chunk_ids(&tokens);
            if n == 0 {
                assert_eq!(chunk_ids, vec![pad; 4], "empty text is one pad chunk");
            } else {
                assert_eq!(chunk_ids, from_windows, "{n} tokens");
            }
            assert_eq!(chunk_ids.len() % 4, 0);
        }
    }

    #[test]
    fn encode_text_agrees_with_the_separate_encodings() {
        let enc = DocumentEncoder::new()
            .with_grid(8, 4, 0.10)
            .with_cleaning(TextCleaning::Inference);
        for raw in [
            "  Hello, wörld! This is **markdown** text with a [link](https://example.com).  ",
            "short",
            "   ",
            &"The quick brown fox jumps over the lazy dog. ".repeat(20),
        ] {
            let encoded = enc.encode_text(raw);
            assert_eq!(encoded.ids, enc.encode_chunks(raw), "{raw:.30?}");
            assert_eq!(encoded.spans, enc.encode_with_spans(raw), "{raw:.30?}");
            assert_eq!(encoded.ids.len(), encoded.chunks.len() * 8);
            let last = encoded.chunks.last().map_or(0, |c| c.end);
            assert!(last <= encoded.spans.len());
        }
    }

    #[test]
    fn chunk_texts_partition_the_text_the_grid_holds() {
        // chunk_size 4, max_chunks 3, min_fill 0.10: every tail survives.
        let enc = encoder(4, 3);
        let text = "  one two three four five six seven eight nine ten eleven twelve thirteen \
                    fourteen fifteen sixteen seventeen eighteen nineteen twenty  ";
        let chunks = enc.chunk_texts(text);
        assert_eq!(chunks.len(), real_chunks(&enc, text));
        assert!(chunks.len() > 3, "spans more than one window: {chunks:?}");
        assert_eq!(chunks.concat(), text.trim(), "chunks tile the trimmed text");
        assert!(chunks.iter().all(|c| !c.is_empty()));

        // A short text is one chunk; nothing is one empty chunk (the model's slot-0 rule).
        assert_eq!(enc.chunk_texts("hi"), vec!["hi"]);
        assert_eq!(enc.chunk_texts("   "), vec![""]);
        assert_eq!(real_chunks(&enc, "   "), 1);

        // A runt tail below min_fill is dropped from the text as it is from the grid.
        let enc = encoder(10, 2).with_grid(10, 2, 0.2);
        let tokens_21 = "a b c d e f g h i j k l m n o p q r s t u";
        assert_eq!(
            tokenize(&[tokens_21]).remove(0).len(),
            21,
            "one token per word"
        );
        let chunks = enc.chunk_texts(tokens_21);
        assert_eq!(chunks.len(), real_chunks(&enc, tokens_21));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks.concat(), "a b c d e f g h i j k l m n o p q r s t");
    }

    #[test]
    fn chunk_texts_never_split_a_character() {
        let enc = encoder(3, 2);
        let text = "日本語のテキスト 🎉🎊✨ e\u{301}e\u{301}e\u{301} Ünïcödé everywhere";
        let chunks = enc.chunk_texts(text);
        assert_eq!(chunks.len(), real_chunks(&enc, text));
        assert_eq!(chunks.concat(), text, "no min_fill drop at these lengths");
        assert!(chunks.iter().all(|c| !c.contains('\u{FFFD}')));
    }

    /// A document of `n` tokens: every word is one token.
    fn words(n: usize) -> String {
        vec!["the"; n].join(" ")
    }

    #[test]
    fn chunks_are_256_tokens_by_default() {
        let enc = DocumentEncoder::new();
        // 600 tokens: two full chunks and an 88-token remainder (>= 10% of 256).
        let tokens = tokenize_one(&words(600));
        assert_eq!(tokens.len(), 600, "one token per word");
        let ids = enc.chunk_ids(&tokens);
        assert_eq!(ids.len(), 3 * 256);
        assert!(ids[..600].iter().all(|&id| id != PAD_ID));
        assert!(ids[600..].iter().all(|&id| id == PAD_ID));
        // Exactly one chunk's worth is one chunk, not two.
        let tokens = tokenize_one(&words(256));
        assert_eq!(enc.chunk_ids(&tokens).len(), 256);
    }

    #[test]
    fn inference_keeps_every_chunk_past_the_training_budget() {
        let enc = DocumentEncoder::new().with_cleaning(TextCleaning::Inference);
        for chunks in [9_usize, 32, 33, 50] {
            let text = words(chunks * 256);
            assert_eq!(
                real_chunks(&enc, &text),
                chunks,
                "{chunks} chunks of text are all scored"
            );
        }
        // The fixed evaluation grid is the one that truncates, at the configured budget.
        let eval = DocumentEncoder::new().with_grid(CHUNK_SIZE, EVAL_MAX_CHUNKS, 0.10);
        let long = words(40 * 256);
        let [doc] = eval.encode_batch(&[long], &[0.0]).try_into().unwrap();
        assert_eq!(doc.ids.len(), 32 * 256);
        assert!(doc.ids.iter().all(|&id| id != PAD_ID));
    }

    #[test]
    fn ids_round_trip_with_no_out_of_vocabulary_tokens() {
        let texts = [
            "The quick brown fox jumps over the lazy dog.",
            "Punctuation: (a) [b] {c}; \"quoted\" — it's 100% fine! #1 @home ~tilde `tick`",
            "Emoji 🎉🚀👨‍👩‍👧‍👦 and 日本語のテキスト and Привет мир and مرحبا",
            "tabs\tand\nnewlines\r\n  and   runs of   spaces\n\n\n\nend",
            "A very long_snake_case_identifier and a URL https://example.com/a/b?c=d&e=f#frag",
            "",
        ];
        for text in texts {
            // Every token is a `TokenId`, so is in the vocabulary by construction.
            let tokens = tokenize_one(text);
            assert_eq!(decode(&tokens), text.as_bytes(), "round trip of {text:?}");
        }
    }

    #[test]
    fn every_byte_is_a_token() {
        // Byte-level BPE can encode anything because all 256 single bytes are in the vocabulary.
        for byte in 0..=u8::MAX {
            let found = (0..u16::MAX)
                .filter_map(TokenId::new)
                .any(|t| token_bytes(t) == [byte]);
            assert!(found, "byte {byte:#04x} is a token");
        }
    }

    /// `(token text, raw text it maps to)` for every token of `raw`.
    fn spans(enc: &DocumentEncoder, raw: &str) -> Vec<(String, String)> {
        enc.encode_with_spans(raw)
            .into_iter()
            .map(|t| {
                let token = String::from_utf8_lossy(token_bytes(t.id)).into_owned();
                (token, raw[t.span].to_owned())
            })
            .collect()
    }

    fn inference() -> DocumentEncoder {
        DocumentEncoder::new().with_cleaning(TextCleaning::Inference)
    }

    #[test]
    fn spans_of_untouched_text_are_the_token_text() {
        for enc in [DocumentEncoder::new(), inference()] {
            let raw = "Hello, world! This is plain text.";
            let tokens = enc.encode_with_spans(raw);
            assert_eq!(
                tokens.iter().map(|t| t.id).collect::<Vec<_>>(),
                tokenize_one(raw)
            );
            for (token, source) in spans(&enc, raw) {
                assert_eq!(token, source);
            }
            let rebuilt: String = tokens.iter().map(|t| &raw[t.span.clone()]).collect();
            assert_eq!(rebuilt, raw, "spans tile untouched text");
        }
    }

    #[test]
    fn spans_skip_the_trimmed_margin() {
        let raw = "   \n  padded text  \n";
        for enc in [DocumentEncoder::new(), inference()] {
            let tokens = enc.encode_with_spans(raw);
            let first = tokens.first().unwrap();
            let last = tokens.last().unwrap();
            assert_eq!(first.span.start, raw.find("padded").unwrap());
            assert_eq!(last.span.end, raw.find("text").unwrap() + "text".len());
            assert_eq!(&raw[first.span.start..last.span.end], "padded text");
        }
    }

    #[test]
    fn spans_map_entities_and_tags_to_the_text_they_replaced() {
        let enc = inference();
        let raw = "Tom &amp; Jerry said &quot;hi&quot;<br/>then left";
        let spans = spans(&enc, raw);
        // The cleaned text is `Tom & Jerry said "hi" then left`; the ampersand token covers all
        // of `&amp;` and the line break its whole tag.
        let amp = spans.iter().find(|(token, _)| token.contains('&')).unwrap();
        assert!(amp.1.contains("&amp;"), "{amp:?}");
        assert!(
            spans.iter().any(|(_, source)| source.contains("<br/>")),
            "{spans:?}"
        );
        for (_, source) in &spans {
            assert!(
                !source.is_empty() && raw.contains(source.as_str()),
                "every span is real text of the input: {source:?}"
            );
        }
        // Words the cleaner left alone map exactly.
        for word in ["Jerry", "said", "then", "left"] {
            assert!(
                spans
                    .iter()
                    .any(|(t, s)| t.contains(word) && s.contains(word)),
                "{word}: {spans:?}"
            );
        }
    }

    #[test]
    fn spans_survive_unicode_scrubbing_and_whitespace_collapse() {
        let enc = inference();
        // Zero-width characters vanish and NBSP becomes a space: byte lengths change, so offsets
        // after them only line up if the map is tracked rather than assumed.
        let raw = "caf\u{e9}\u{200B}\u{200B} na\u{a0}\u{a0}ve   \u{1F389} end";
        let tokens = enc.encode_with_spans(raw);
        let end = tokens.last().unwrap();
        assert_eq!(&raw[end.span.clone()], " end");
        let party = tokens
            .iter()
            .find(|t| raw[t.span.clone()].contains('\u{1F389}'))
            .unwrap();
        assert!(raw.is_char_boundary(party.span.start) && raw.is_char_boundary(party.span.end));
        // Spans only move forward through the document.
        for pair in tokens.windows(2) {
            assert!(pair[0].span.start <= pair[1].span.start, "{tokens:?}");
        }
        // Mojibake quotes (3 raw chars each) collapse to one; the following word maps cleanly.
        let raw = "he said â€œstopâ€\u{9d} now";
        let tokens = enc.encode_with_spans(raw);
        let now = tokens.last().unwrap();
        assert_eq!(&raw[now.span.clone()], " now");
    }

    #[test]
    fn spans_through_urls_and_markdown_stay_on_the_source_text() {
        let enc = inference();
        let raw = "See **bold** at https://example.com/a?x=1&amp;y=2 or `code` here.";
        let spans = spans(&enc, raw);
        let bold = spans.iter().find(|(t, _)| t.contains("bold")).unwrap();
        assert!(bold.1.contains("bold"), "{bold:?}");
        let query = spans.iter().find(|(t, _)| t.contains('y')).unwrap();
        assert!(query.1.contains('y'), "{query:?}");
        let code = spans.iter().find(|(t, _)| t.contains("code")).unwrap();
        assert!(code.1.contains("code"), "{code:?}");
        let here = spans.last().unwrap();
        assert_eq!(here.1, ".");
    }

    #[test]
    fn spans_of_empty_and_blank_text() {
        for enc in [DocumentEncoder::new(), inference()] {
            assert_eq!(enc.encode_with_spans(""), vec![]);
            assert_eq!(enc.encode_with_spans("  \n\t "), vec![]);
        }
    }

    #[test]
    fn from_bundle_round_trips_the_shipped_encoding() {
        let training_encoder = DocumentEncoder::new().with_grid(4, 3, 0.10);
        let config_json = serde_json::to_string(&training_encoder.bundle_config()).unwrap();

        let restored = DocumentEncoder::from_bundle(&config_json).unwrap();
        assert_eq!(restored.chunk_size(), 4);
        assert_eq!(restored.max_chunks(), 3);
        assert_eq!(restored.cleaning, TextCleaning::Inference);

        // Grids agree between the training encoder and the reconstructed one.
        let tokens = ids(10);
        assert_eq!(restored.grid(&tokens), training_encoder.grid(&tokens));

        let parse = |json: &str| serde_json::from_str::<EncoderBundleConfig>(json).unwrap();
        let reject = |mutate: fn(&mut EncoderBundleConfig)| {
            let mut config = parse(&config_json);
            mutate(&mut config);
            DocumentEncoder::from_bundle(&serde_json::to_string(&config).unwrap()).unwrap_err()
        };

        // A config for a different vocabulary is refused.
        assert!(matches!(
            reject(|c| c.vocab_size = 999),
            EncoderError::VocabularyMismatch { .. }
        ));
        assert!(matches!(
            reject(|c| c.pad_id = 16_385),
            EncoderError::VocabularyMismatch { .. }
        ));

        // So is another tokenizer, such as the previous o200k bundles.
        assert!(matches!(
            reject(|c| c.tokenizer = "o200k_base".to_owned()),
            EncoderError::UnsupportedTokenizer(_)
        ));

        // And a bundle from an incompatible preprocessing crate.
        assert!(matches!(
            reject(|c| c.preprocessing_version = "0.1.0".to_owned()),
            EncoderError::IncompatibleVersion { .. }
        ));

        // Zero chunk_size, zero max_chunks, or out-of-range min_fill are rejected before chunking.
        let invalid_grids: [fn(&mut EncoderBundleConfig); 4] = [
            |c| c.chunk_size = 0,
            |c| c.max_chunks_seen_in_training = 0,
            |c| c.min_fill = -0.1,
            |c| c.min_fill = 1.5,
        ];
        for mutate in invalid_grids {
            assert!(matches!(reject(mutate), EncoderError::InvalidGrid { .. }));
        }
    }

    #[test]
    fn version_compatibility_follows_cargo() {
        assert!(compatible_versions("0.7.0-alpha.1", "0.7.2"));
        assert!(compatible_versions("1.2.0", "1.9.3+build"));
        assert!(!compatible_versions("0.7.0", "0.8.0"));
        assert!(!compatible_versions("1.0.0", "2.0.0"));
        assert!(!compatible_versions("garbage", "0.7.0"));
        assert!(!compatible_versions("0", "0.7.0"));
    }
}
