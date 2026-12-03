//! Text to the model's rectangular id grid — the one encoding shared by training and inference.
//!
//! Strip (optionally clean), tokenize, apply the vocabulary, and cut constant-size
//! non-overlapping chunks, padding the remainder. Training builds the encoder from a fresh
//! [`Vocabulary`]; inference reconstructs the exact same encoding from a shipped bundle via
//! [`DocumentEncoder::from_bundle`].

mod vocabulary;

use std::{borrow::Cow, ops::Range};

pub use vocabulary::{O200K_CEILING, Vocabulary};

use crate::{
    as_strs,
    pre_processor::{text_cleaner_for_inference, token_len, tokenize, tokenize_one},
};

/// Tokenizer owned by [`DocumentEncoder`]; adding a custom tokenizer adds a variant here without
/// touching call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tokenizer {
    O200k,
}

impl Tokenizer {
    const fn name(self) -> &'static str {
        match self {
            Self::O200k => "o200k_base",
        }
    }

    fn encode_one(self, text: &str) -> Vec<u32> {
        match self {
            Self::O200k => tokenize_one(text),
        }
    }

    fn encode_batch(self, texts: &[&str]) -> Vec<Vec<u32>> {
        match self {
            Self::O200k => tokenize(texts),
        }
    }

    fn token_len(self, token: u32) -> usize {
        match self {
            Self::O200k => token_len(token),
        }
    }
}

/// Failures loading or validating encoder artifacts.
#[derive(Debug, thiserror::Error)]
pub enum EncoderError {
    /// Filesystem failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Vocabulary (de)serialization failure.
    #[error(transparent)]
    Safetensors(#[from] safetensors::SafeTensorError),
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
    #[error("bundle tokenizer {0:?} is not o200k_base")]
    UnsupportedTokenizer(String),
    /// The bundle used overlapping chunks; this encoder cuts contiguous ones.
    #[error("bundle overlap {0} is not 0; this encoder cuts contiguous chunks")]
    UnsupportedOverlap(usize),
    /// `token_vocabulary.safetensors` and `encoder_config.json` describe different vocabularies.
    #[error("vocabulary {vocabulary} disagrees with encoder_config.json {config}")]
    VocabularyMismatch {
        /// What the lookup table holds.
        vocabulary: VocabularyShape,
        /// What the config claims.
        config: VocabularyShape,
    },
    /// The lookup table tensor is not the `i32 [O200K_CEILING]` this crate writes.
    #[error(
        "token_to_row must be i32 [{}], got {dtype:?} {shape:?}",
        O200K_CEILING
    )]
    LookupTableShape {
        /// Element type found.
        dtype: safetensors::Dtype,
        /// Shape found.
        shape: Vec<usize>,
    },
    /// A lookup table entry is not a compact row.
    #[error("token_to_row value {0} outside the compact row range")]
    RowOutOfRange(i32),
    /// The vocabulary is too large for u16 rows once OOV and padding are added.
    #[error("vocabulary of {0} rows no longer fits u16 with OOV and padding")]
    VocabularyTooLarge(usize),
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

/// The three numbers that pin a vocabulary's row layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabularyShape {
    /// Ranked token rows.
    pub vocab_size: usize,
    /// The row rare tokens collapse onto.
    pub oov_id: u16,
    /// The row the encoder pads with.
    pub pad_id: u16,
}

impl std::fmt::Display for VocabularyShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "({} rows, oov {}, pad {})",
            self.vocab_size, self.oov_id, self.pad_id
        )
    }
}

/// The bundle's `encoder_config.json`: everything inference needs to reproduce this encoding.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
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
    /// Distinct token rows kept.
    pub vocab_size: usize,
    /// Row for tokens outside the vocabulary.
    pub oov_id: u16,
    /// Row for padding.
    pub pad_id: u16,
}

/// One document, encoded to the rectangular `[max_chunks * chunk_size]` grid of compact token
/// ids (padding included), plus its label.
///
/// Ids are `u16`: the vocabulary asserts `vocab_size + 2` fits, and the compact width keeps a
/// full encoded split ~4x smaller in memory than wide ids would.
#[derive(Debug, Clone)]
pub struct EncodedDocument {
    /// Compact token ids, row-major `[max_chunks, chunk_size]`.
    pub ids: Vec<u16>,
    /// 1.0 for AI, 0.0 for human.
    pub label: f32,
}

/// Whether the encoder cleans text before tokenizing.
///
/// The training parquets were cleaned during dataset curation, so the training path tokenizes
/// them as-is; raw user input at inference gets the universal cleanup first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextCleaning {
    /// Tokenize the input as-is (training on curated data).
    Off,
    /// Apply the universal inference cleaner first (raw user input).
    Inference,
}

/// Encodes documents into `[max_chunks, chunk_size]` grids of compact ids.
#[derive(Debug)]
pub struct DocumentEncoder {
    tokenizer: Tokenizer,
    vocabulary: Vocabulary,
    chunk_size: usize,
    max_chunks: usize,
    min_fill: f64,
    cleaning: TextCleaning,
}

impl DocumentEncoder {
    /// The id padding is filled with (the vocabulary's padding row).
    #[must_use]
    pub const fn pad_id(&self) -> u16 {
        self.vocabulary.pad_id()
    }

    /// The frozen encoding: 192-token chunks, 8-chunk training budget, 10% minimum fill.
    /// Cleaning is off — the training path encodes curated data.
    #[must_use]
    pub const fn new(vocabulary: Vocabulary) -> Self {
        Self {
            tokenizer: Tokenizer::O200k,
            vocabulary,
            chunk_size: 192,
            max_chunks: 8,
            min_fill: 0.10,
            cleaning: TextCleaning::Off,
        }
    }

    /// Reconstruct the encoder a bundle shipped: the exact grid shape and vocabulary the model
    /// was trained with, with inference cleaning on for raw user input.
    ///
    /// Refuses a bundle whose `preprocessing_version` is not semver-compatible with this crate,
    /// since a different encoder would load fine and be quietly worse.
    ///
    /// # Errors
    ///
    /// Returns [`EncoderError`] if the config is invalid, the preprocessing version is
    /// incompatible, or the vocabulary cannot be parsed.
    pub fn from_bundle(vocab_bytes: &[u8], config_json: &str) -> Result<Self, EncoderError> {
        let config: EncoderBundleConfig = serde_json::from_str(config_json)?;
        let current = env!("CARGO_PKG_VERSION");
        if !compatible_versions(&config.preprocessing_version, current) {
            return Err(EncoderError::IncompatibleVersion {
                bundle: config.preprocessing_version,
                current: current.to_owned(),
            });
        }
        let tokenizer = match config.tokenizer.as_str() {
            "o200k_base" => Tokenizer::O200k,
            _ => return Err(EncoderError::UnsupportedTokenizer(config.tokenizer)),
        };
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
        let vocabulary = Vocabulary::from_bytes(vocab_bytes)?;
        let found = VocabularyShape {
            vocab_size: vocabulary.vocab_size(),
            oov_id: vocabulary.oov_id(),
            pad_id: vocabulary.pad_id(),
        };
        let claimed = VocabularyShape {
            vocab_size: config.vocab_size,
            oov_id: config.oov_id,
            pad_id: config.pad_id,
        };
        if found != claimed {
            return Err(EncoderError::VocabularyMismatch {
                vocabulary: found,
                config: claimed,
            });
        }
        Ok(Self {
            tokenizer,
            vocabulary,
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

    /// The vocabulary this encoder applies.
    #[must_use]
    pub const fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// Everything the bundle's `encoder_config.json` records.
    #[must_use]
    pub fn bundle_config(&self) -> EncoderBundleConfig {
        EncoderBundleConfig {
            preprocessing_version: env!("CARGO_PKG_VERSION").to_string(),
            tokenizer: self.tokenizer.name().to_string(),
            chunk_size: self.chunk_size,
            max_chunks_seen_in_training: self.max_chunks,
            min_fill: self.min_fill,
            overlap: 0,
            vocab_size: self.vocabulary.vocab_size(),
            oov_id: self.vocabulary.oov_id(),
            pad_id: self.vocabulary.pad_id(),
        }
    }

    /// Clean (per the encoder's mode), trim, and tokenize; tokenization parallelizes internally
    /// for large batches.
    fn token_lists(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        match self.cleaning {
            TextCleaning::Off => {
                let trimmed: Vec<&str> = texts.iter().map(|t| t.trim()).collect();
                self.tokenizer.encode_batch(&trimmed)
            }
            TextCleaning::Inference => {
                let cleaner = text_cleaner_for_inference();
                let cleaned: Vec<String> = cleaner.clean_batch(texts);
                let trimmed: Vec<&str> = cleaned.iter().map(|t| t.trim()).collect();
                self.tokenizer.encode_batch(&trimmed)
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
        let tokens = self.tokenizer.encode_one(&cleaned);

        // Byte offset of every token boundary; byte-level BPE covers the text exactly.
        let mut starts = Vec::with_capacity(tokens.len() + 1);
        let mut end = 0;
        starts.push(end);
        for &token in &tokens {
            end += self.tokenizer.token_len(token);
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
        let tokens = self.tokenizer.encode_one(&cleaned);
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
    fn chunk_ids(&self, tokens: &[u32]) -> Vec<u16> {
        let cs = self.chunk_size;
        let ranges: Vec<Range<usize>> = self.chunk_ranges(tokens.len()).collect();
        let mut out = vec![self.vocabulary.pad_id(); ranges.len() * cs];
        for (k, chunk) in ranges.into_iter().enumerate() {
            for (slot, &token) in out[k * cs..].iter_mut().zip(&tokens[chunk]) {
                *slot = self.vocabulary.row(token);
            }
        }
        out
    }

    /// One grid per `max_chunks * chunk_size` window of the tokens; see
    /// [`Self::encode_batch_split`] for the tail rule.
    fn split_grids(&self, tokens: &[u32]) -> Vec<Vec<u16>> {
        self.window_ranges(tokens.len())
            .map(|window| self.grid(&tokens[window]))
            .collect()
    }

    /// Fill a `[max_chunks * chunk_size]` grid with contiguous, non-overlapping chunks.
    ///
    /// The final chunk is padded rather than back-filled from earlier text: duplication is
    /// measurably harmful and padding is masked out by the model.
    fn grid(&self, tokens: &[u32]) -> Vec<u16> {
        let cs = self.chunk_size;
        let mut out = vec![self.vocabulary.pad_id(); self.max_chunks * cs];
        for (k, chunk) in self.chunk_ranges_in(0..tokens.len()).enumerate() {
            for (slot, &token) in out[k * cs..].iter_mut().zip(&tokens[chunk]) {
                *slot = self.vocabulary.row(token);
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

/// Cargo's compatibility rule: the same major, and also the same minor while the major is 0.
/// Pre-release and build tags are ignored; anything unparseable is incompatible.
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

    fn encoder(chunk_size: usize, max_chunks: usize) -> DocumentEncoder {
        // Identity-ish vocabulary over tokens 0..6: rank = first-seen order of a fixed corpus.
        let vocab = Vocabulary::from_token_lists(&[vec![0, 1, 2, 3, 4, 5]], 6);
        DocumentEncoder::new(vocab).with_grid(chunk_size, max_chunks, 0.10)
    }

    fn grid(enc: &DocumentEncoder, tokens: &[u32]) -> Vec<u16> {
        enc.grid(tokens)
    }

    #[test]
    fn chunking_matches_python_semantics() {
        let enc = encoder(4, 3);
        let pad = enc.vocabulary().pad_id();

        // Empty: all pad (the model's slot-0 clamp keeps the forward finite).
        assert_eq!(grid(&enc, &[]), vec![pad; 12]);

        // Exact multiple: two full chunks, third slot padded.
        assert_eq!(
            grid(&enc, &[0, 1, 2, 3, 4, 5, 0, 1]),
            vec![0, 1, 2, 3, 4, 5, 0, 1, pad, pad, pad, pad]
        );

        // Remainder above min_fill (1 >= 0.4): trailing partial chunk kept.
        assert_eq!(
            grid(&enc, &[0, 1, 2, 3, 4]),
            vec![0, 1, 2, 3, 4, pad, pad, pad, pad, pad, pad, pad]
        );

        // A short single chunk is always kept even below min_fill of a *second* chunk.
        assert_eq!(grid(&enc, &[5]), {
            let mut want = vec![pad; 12];
            want[0] = 5;
            want
        });

        // Longer than the budget: truncated at max_chunks.
        let long: Vec<u32> = (0..20).map(|i| i % 6).collect();
        let got = grid(&enc, &long);
        assert_eq!(got.len(), 12);
        assert!(got.iter().all(|&r| r != pad), "a full grid has no padding");
    }

    #[test]
    fn min_fill_drops_a_nearly_empty_tail() {
        // chunk_size 10, min_fill 0.2: the threshold is 2 tokens, and Python's rule is
        // `remainder >= min_fill * chunk_size` — at the boundary the tail is kept.
        let enc = encoder(10, 2).with_grid(10, 2, 0.2);
        let pad = enc.vocabulary().pad_id();

        // remainder 1 < 2 (=0.2*10): tail dropped.
        let tokens: Vec<u32> = (0..11).map(|i| i % 6).collect();
        let got = enc.grid(&tokens);
        assert!(
            got[10..].iter().all(|&r| r == pad),
            "tail below min_fill is dropped"
        );

        // remainder 2 == 2: tail kept.
        let tokens: Vec<u32> = (0..12).map(|i| i % 6).collect();
        let got = enc.grid(&tokens);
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

        // 30 tokens: two full windows plus a 6-token tail -> three grids, recursively. Period 5
        // over the 6-token vocabulary so each window's first token differs.
        let tokens: Vec<u32> = (0..30).map(|i| i % 5).collect();
        let grids = enc.split_grids(&tokens);
        assert_eq!(grids.len(), 3);
        let pad = enc.vocabulary().pad_id();
        assert!(grids[0].iter().all(|&r| r != pad), "window 0 is full");
        assert!(grids[1].iter().all(|&r| r != pad), "window 1 is full");
        // The tail window holds 6 tokens: one full chunk plus a kept 2-token remainder.
        assert_eq!(grids[2].iter().filter(|&&r| r != pad).count(), 6);

        // Windows tile the document: window w starts at token 12*w.
        assert_eq!(grids[1][0], enc.vocabulary().row(tokens[12]));
        assert_eq!(grids[2][0], enc.vocabulary().row(tokens[24]));

        // A short document is one grid, identical to the truncating path.
        let short: Vec<u32> = (0..5).collect();
        assert_eq!(enc.split_grids(&short), vec![enc.grid(&short)]);
        assert_eq!(enc.split_grids(&[]), vec![enc.grid(&[])]);

        // A runt tail below min_fill of one chunk is dropped: threshold 2 tokens at min_fill 0.2.
        let enc = encoder(10, 2).with_grid(10, 2, 0.2);
        let tokens: Vec<u32> = (0..21).map(|i| i % 6).collect();
        assert_eq!(
            enc.split_grids(&tokens).len(),
            1,
            "1-token tail window dropped"
        );
        let tokens: Vec<u32> = (0..22).map(|i| i % 6).collect();
        assert_eq!(
            enc.split_grids(&tokens).len(),
            2,
            "tail at the threshold kept"
        );
    }

    #[test]
    fn oov_tokens_collapse_onto_the_oov_row() {
        let enc = encoder(4, 1);
        let got = enc.grid(&[0, 99_999, 3]);
        assert_eq!(got[0], 0);
        assert_eq!(got[1], enc.vocabulary().oov_id());
        assert_eq!(got[2], 3);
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
        let pad = enc.vocabulary().pad_id();
        for n in [0usize, 1, 3, 4, 5, 12, 13, 24, 25, 30, 100] {
            let n32 = u32::try_from(n).expect("test sizes fit u32");
            let tokens: Vec<u32> = (0..n32).map(|i| i % 6).collect();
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

    #[test]
    fn from_bundle_round_trips_the_shipped_encoding() {
        let vocab = Vocabulary::from_token_lists(&[vec![0, 1, 2, 3, 4, 5]], 6);
        let training_encoder = DocumentEncoder::new(vocab).with_grid(4, 3, 0.10);
        let config_json = serde_json::to_string(&training_encoder.bundle_config()).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let vocab_path = dir.path().join("token_vocabulary.safetensors");
        training_encoder.vocabulary().save(&vocab_path).unwrap();
        let vocab_bytes = std::fs::read(&vocab_path).unwrap();

        let restored = DocumentEncoder::from_bundle(&vocab_bytes, &config_json).unwrap();
        assert_eq!(restored.chunk_size(), 4);
        assert_eq!(restored.max_chunks(), 3);
        assert_eq!(restored.cleaning, TextCleaning::Inference);

        // Grids agree between the training encoder and the reconstructed one.
        let tokens: Vec<u32> = (0..10).collect();
        assert_eq!(restored.grid(&tokens), training_encoder.grid(&tokens));

        // A config that disagrees with the vocabulary is refused.
        let mut bad: EncoderBundleConfig =
            serde_json::from_str(&config_json).expect("config parses");
        bad.vocab_size = 999;
        let bad_json = serde_json::to_string(&bad).unwrap();
        assert!(DocumentEncoder::from_bundle(&vocab_bytes, &bad_json).is_err());

        // So is a bundle from an incompatible preprocessing crate.
        let mut old: EncoderBundleConfig = serde_json::from_str(&config_json).unwrap();
        old.preprocessing_version = "0.1.0".to_owned();
        let old_json = serde_json::to_string(&old).unwrap();
        assert!(matches!(
            DocumentEncoder::from_bundle(&vocab_bytes, &old_json),
            Err(EncoderError::IncompatibleVersion { .. })
        ));

        // Zero chunk_size, zero max_chunks, or out-of-range min_fill are rejected before chunking.
        for mutate in [
            |c: &mut EncoderBundleConfig| c.chunk_size = 0,
            |c: &mut EncoderBundleConfig| c.max_chunks_seen_in_training = 0,
            |c: &mut EncoderBundleConfig| c.min_fill = -0.1,
            |c: &mut EncoderBundleConfig| c.min_fill = 1.5,
        ] {
            let mut invalid: EncoderBundleConfig = serde_json::from_str(&config_json).unwrap();
            mutate(&mut invalid);
            let invalid_json = serde_json::to_string(&invalid).unwrap();
            assert!(matches!(
                DocumentEncoder::from_bundle(&vocab_bytes, &invalid_json),
                Err(EncoderError::InvalidGrid { .. })
            ));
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
