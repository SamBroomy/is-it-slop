//! Inference pipeline for AI text detection.
//!
//! This module implements the complete prediction pipeline for classifying text as
//! human-written or AI-generated.
//!
//! # Pipeline Flow
//!
//! 1. **Encoding**: clean (universal rules), tokenize with the embedded `joint-32k` BPE, and tile
//!    into 256-token chunks — the exact encoding the model was trained with, reconstructed from the
//!    shipped config
//! 2. **Forward pass**: Burn forwards over `[docs, chunks, 256]`, spread over passes and threads by
//!    the compiled backend's [`Strategy`] (one document per pass, concurrent, on the CPU; many per
//!    pass, sequential, on a GPU, with calls too small to be worth a GPU launch routed to a CPU
//!    copy of the model); the network's document head aggregates the chunks (learned end to end —
//!    nothing outside the model recombines chunk scores)
//! 3. **Calibration**: document probability = `sigmoid(doc_logit / T)`; the shipped classification
//!    threshold was fitted on these calibrated probabilities
//! 4. **Token scores**: the per-token logits become smoothed probabilities and the AI, human and
//!    neutral shares (see [`TokenScores`]); [`hotspots`] maps runs of them back to the input text
//!
//! Long documents are *not* truncated: the chunk axis is dynamic, so every chunk of the
//! document goes through the same forward pass (up to [`MAX_CHUNKS_PER_DOCUMENT`]), and a
//! document is padded only to its own last chunk.
//!
//! # Public API
//!
//! - [`predict`]: single text prediction
//! - [`predict_batch`]: batch prediction for multiple texts, all or nothing
//! - [`predict_each`]: batch prediction with a result per text
//! - [`predict_each_with`]: the same under an explicit scheduling [`Strategy`]
//! - [`chunk_texts`]: the text behind each chunk prediction
//! - [`hotspots`]: the stretches of the input that read as AI or human
//!
//! # Example
//!
//! ```rust
//! use is_it_slop::{Predictor, pipeline::PipelineError};
//!
//! let predictor = Predictor::new();
//! let result = predictor.predict("Example text")?;
//! println!("AI probability: {:.2}%", result.ai_probability() * 100.0);
//! println!(
//!     "Classification: {}",
//!     result.classification(predictor.threshold())
//! );
//! # Ok::<(), PipelineError>(())
//! ```

mod classification;
mod forward;
mod prediction;
mod schedule;
mod tokens;

// `accelerated` is set by build.rs when any GPU backend feature is on. The CPU policy module is
// always present: an accelerated build routes small calls through it.
#[cfg(accelerated)]
mod accelerated;
mod cpu;
#[cfg(accelerated)]
use accelerated as backend;
pub use classification::Classification;
#[cfg(not(accelerated))]
use cpu as backend;
pub use error::{PipelineError, Result};
pub use prediction::{Prediction, PredictionError, UnifiedPrediction};
pub use schedule::{Concurrency, Strategy};
pub use tokens::{Hotspot, TokenScores, TokenShares, Verdict};

use crate::model::ENCODER;

/// The compiled primary backend's scheduling policy, used by [`predict_each`].
///
/// A function rather than `Strategy: Default`, so [`Strategy`] does not depend on the backend
/// modules that are built from it.
#[must_use]
pub const fn default_strategy() -> Strategy {
    backend::STRATEGY
}

/// Cap on chunks per document (~65k tokens at the shipped encoding).
///
/// The chunk axis is dynamic but memory grows with document length, so extremely long inputs
/// are judged on their first ~65k tokens.
pub const MAX_CHUNKS_PER_DOCUMENT: usize = 256;

/// Predict classification for a single text.
///
/// Runs the complete pipeline: encode → forward → calibrate.
///
/// # Errors
///
/// Returns [`PipelineError::EmptyInput`] if `input` is blank.
///
/// # Example
///
/// ```rust
/// use is_it_slop::pipeline::{PipelineError, predict};
///
/// let result = predict("Some text")?;
/// println!("AI probability: {:.2}%", result.ai_probability() * 100.0);
/// # Ok::<(), PipelineError>(())
/// ```
pub fn predict(input: &str) -> Result<UnifiedPrediction> {
    if input.trim().is_empty() {
        return Err(PipelineError::EmptyInput);
    }
    Ok(backend::infer_each(&[input]).remove(0))
}

/// Predict each text under the compiled backend's policy.
///
/// Results come back in input order. A blank text fails on its own with
/// [`PipelineError::EmptyInput`] rather than failing the batch, so callers processing a stream
/// can report it in place. An empty slice yields an empty vector. On a CPU build every call runs
/// one document per forward pass, passes concurrent; an accelerated build does the same on the CPU
/// for small calls and batches large ones onto the GPU (see [`Strategy`]).
///
/// # Example
///
/// ```rust
/// use is_it_slop::pipeline::predict_each;
///
/// let results = predict_each(&["Text 1", "   ", "Text 3"]);
/// assert!(results[0].is_ok());
/// assert!(results[1].is_err());
/// assert!(results[2].is_ok());
/// ```
#[must_use]
pub fn predict_each(inputs: &[&str]) -> Vec<Result<UnifiedPrediction>> {
    each_valid(inputs, backend::infer_each)
}

/// [`predict_each`] with an explicit [`Strategy`] on the primary backend, for tuning to
/// particular hardware; an accelerated build's CPU routing does not apply here.
///
/// Every strategy yields the same predictions; only the time taken differs.
#[must_use]
pub fn predict_each_with(inputs: &[&str], strategy: Strategy) -> Vec<Result<UnifiedPrediction>> {
    each_valid(inputs, |valid| schedule::run(valid, strategy, forward::run))
}

/// Score the non-blank inputs with `infer` and put the results, and the blanks' errors, back in
/// input order.
fn each_valid(
    inputs: &[&str],
    infer: impl FnOnce(&[&str]) -> Vec<UnifiedPrediction>,
) -> Vec<Result<UnifiedPrediction>> {
    let is_blank = |text: &&str| text.trim().is_empty();
    let valid: Vec<&str> = inputs.iter().copied().filter(|t| !is_blank(t)).collect();
    let mut predictions = if valid.is_empty() {
        Vec::new()
    } else {
        infer(&valid)
    }
    .into_iter();
    inputs
        .iter()
        .map(|text| {
            if is_blank(text) {
                Err(PipelineError::EmptyInput)
            } else {
                Ok(predictions
                    .next()
                    .expect("one prediction per non-blank input"))
            }
        })
        .collect()
}

/// Predict classifications for multiple texts, all or nothing.
///
/// Fails with [`PipelineError::EmptyInput`] if the slice is empty or any text is blank; use
/// [`predict_each`] for per-text results.
///
/// # Errors
///
/// Returns [`PipelineError::EmptyInput`] if the slice is empty or any text is blank.
///
/// # Example
///
/// ```rust
/// use is_it_slop::pipeline::{PipelineError, predict_batch};
///
/// let texts = vec!["Text 1", "Text 2", "Text 3"];
/// let results = predict_batch(&texts)?;
///
/// for (i, result) in results.iter().enumerate() {
///     println!("Text {}: {:.2}% AI", i + 1, result.ai_probability() * 100.0);
/// }
/// # Ok::<(), PipelineError>(())
/// ```
pub fn predict_batch(inputs: &[&str]) -> Result<Vec<UnifiedPrediction>> {
    if inputs.is_empty() || inputs.iter().any(|text| text.trim().is_empty()) {
        return Err(PipelineError::EmptyInput);
    }
    Ok(backend::infer_each(inputs))
}

/// The stretches of `input` that read as AI-written or human-written, as byte ranges of `input`.
///
/// `prediction` must be the result of predicting `input`. This tokenizes `input` again to map the
/// per-token scores back to its text, so it is not free; it is separate from [`predict`] for that
/// reason.
///
/// # Example
///
/// ```rust
/// use is_it_slop::pipeline::{PipelineError, hotspots, predict};
///
/// let text = "Some text";
/// let prediction = predict(text)?;
/// for spot in hotspots(text, &prediction) {
///     println!("{:?}: {}", spot.verdict(), &text[spot.range().clone()]);
/// }
/// # Ok::<(), PipelineError>(())
/// ```
#[must_use]
pub fn hotspots(input: &str, prediction: &UnifiedPrediction) -> Vec<Hotspot> {
    prediction
        .tokens()
        .hotspots(&ENCODER.encode_with_spans(input))
}

/// The text of each chunk behind [`predict`]'s chunk predictions for `input`, in order.
///
/// This is the cleaned text the model saw, cut at the same chunk boundaries and capped at
/// [`MAX_CHUNKS_PER_DOCUMENT`], so it lines up index for index with the chunk predictions.
///
/// # Example
///
/// ```rust
/// use is_it_slop::pipeline::{PipelineError, chunk_texts, predict};
///
/// let text = "Some text";
/// let result = predict(text)?;
/// let chunks = chunk_texts(text);
/// assert_eq!(chunks.len(), result.chunk_predictions().len());
/// # Ok::<(), PipelineError>(())
/// ```
#[must_use]
pub fn chunk_texts(input: &str) -> Vec<String> {
    let mut texts = ENCODER.chunk_texts(input);
    texts.truncate(MAX_CHUNKS_PER_DOCUMENT);
    texts
}

mod error {
    use thiserror::Error;

    /// Result type for the prediction pipeline.
    pub type Result<T> = std::result::Result<T, PipelineError>;

    /// Errors that can occur during the prediction pipeline.
    #[non_exhaustive]
    #[derive(Debug, Error)]
    pub enum PipelineError {
        /// The input text is empty or reduces to nothing after cleaning.
        ///
        /// This covers both a literally empty/whitespace-only string and text
        /// that contains only cleaning artifacts (HTML entities, encoding noise,
        /// etc.) with no real content left after the universal cleaning step.
        #[error("Input text must be non-empty")]
        EmptyInput,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predict_end_to_end() {
        let result =
            predict("This is a test sentence for the full pipeline.").expect("predict succeeds");

        assert!(result.human_probability() >= 0.0);
        assert!(result.human_probability() <= 1.0);
        assert!(result.ai_probability() >= 0.0);
        assert!(result.ai_probability() <= 1.0);
        assert!((result.human_probability() + result.ai_probability() - 1.0).abs() < 1e-5);
        assert_ne!(result.num_chunks(), 0);
    }

    #[test]
    fn test_predict_batch_end_to_end() {
        let texts = [
            "First test sentence.",
            "Second test sentence here.",
            "Third example of text.",
        ];
        let results = predict_batch(&texts).expect("batch predict succeeds");

        assert_eq!(results.len(), 3);
        for result in &results {
            assert!(result.human_probability() >= 0.0);
            assert!(result.ai_probability() <= 1.0);
        }
    }

    #[test]
    fn test_batch_matches_single() {
        // The concurrent batch path and the single path must agree exactly.
        let long = "This sentence repeats to span multiple chunks of the encoding. ".repeat(80);
        let texts = ["Short text.", long.as_str()];

        let batched = predict_batch(&texts).expect("batch");
        for (text, from_batch) in texts.iter().zip(&batched) {
            let alone = predict(text).expect("single");
            assert!(
                (alone.ai_probability() - from_batch.ai_probability()).abs() < 1e-5,
                "batched and single predictions disagree for {text:?}"
            );
            assert_eq!(
                alone.chunk_predictions().len(),
                from_batch.chunk_predictions().len()
            );
        }
    }

    #[test]
    fn every_strategy_gives_the_single_document_answer() {
        // Grouped passes pad documents to the longest in their group and may reorder them by
        // length; the results must still be the single-document ones, in input order.
        let long =
            "Grouping puts this long document next to short ones in a padded pass. ".repeat(60);
        let texts = [
            "Short one.",
            long.as_str(),
            "   ",
            "Another short document of a different length entirely.",
            "Mid-length text that spans a little more than the shortest ones do here.",
        ];
        let alone: Vec<_> = texts.iter().map(|t| predict(t).ok()).collect();
        for strategy in [
            Strategy::SEQUENTIAL,
            Strategy::new(1, Concurrency::Concurrent),
            Strategy::new(2, Concurrency::Sequential),
            Strategy::new(3, Concurrency::Concurrent),
            Strategy::new(usize::MAX, Concurrency::Sequential),
        ] {
            let grouped = predict_each_with(&texts, strategy);
            for (i, (want, got)) in alone.iter().zip(&grouped).enumerate() {
                match (want, got) {
                    (None, Err(PipelineError::EmptyInput)) => {}
                    (Some(want), Ok(got)) => {
                        assert!(
                            (want.ai_probability() - got.ai_probability()).abs() < 1e-5,
                            "{strategy:?} text {i}"
                        );
                        assert_eq!(
                            want.chunk_predictions().len(),
                            got.chunk_predictions().len(),
                            "{strategy:?} text {i}"
                        );
                        for (k, (w, g)) in want
                            .chunk_predictions()
                            .iter()
                            .zip(got.chunk_predictions())
                            .enumerate()
                        {
                            assert!(
                                (w.ai_probability() - g.ai_probability()).abs() < 1e-5,
                                "{strategy:?} text {i} chunk {k}"
                            );
                        }
                    }
                    other => panic!("{strategy:?} text {i}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn chunk_texts_line_up_with_chunk_predictions() {
        let long =
            "Each sentence here adds a handful of tokens to the running document. ".repeat(300);
        // `""` (two quote characters) is non-blank but cleans to nothing: the model's slot-0
        // rule still yields one chunk prediction, so one (empty) chunk text must match it.
        for text in ["Short text.", "  padded  ", "\"\"", long.as_str()] {
            let chunks = chunk_texts(text);
            let prediction = predict(text).expect("predict");
            assert_eq!(
                chunks.len(),
                prediction.chunk_predictions().len(),
                "{text:.40?}"
            );
        }
        assert!(
            chunk_texts(long.as_str()).len() > ENCODER.max_chunks(),
            "spans windows"
        );
    }

    #[test]
    fn test_long_document_uses_all_chunks() {
        // ~24 tokens * 150 ≈ 3600 tokens, past one 8-chunk (1536-token) window: the dynamic
        // chunk axis must grow instead of truncating.
        let long = "The quick brown fox jumps over the lazy dog while contemplating \
                    the nature of statistical language models and their outputs. "
            .repeat(150);
        let result = predict(&long).expect("long predict succeeds");
        assert!(
            result.chunk_predictions().len() > 8,
            "expected more than one window of chunks, got {}",
            result.chunk_predictions().len()
        );
    }

    #[test]
    fn test_predict_rejects_empty() {
        assert!(predict("").is_err());
        assert!(predict("   \n\t  ").is_err());
    }

    #[test]
    fn test_predict_each_fails_blank_texts_in_place() {
        let results = predict_each(&["Real text here.", "   ", "", "More real text."]);
        assert_eq!(results.len(), 4);
        assert!(results[0].is_ok());
        assert!(matches!(results[1], Err(PipelineError::EmptyInput)));
        assert!(matches!(results[2], Err(PipelineError::EmptyInput)));
        let alone = predict("More real text.").unwrap();
        let batched = results[3].as_ref().unwrap();
        assert!((alone.ai_probability() - batched.ai_probability()).abs() < 1e-5);

        assert!(predict_each(&[]).is_empty());
        assert!(predict_each(&["  "]).iter().all(Result::is_err));
    }

    #[test]
    fn test_predict_batch_rejects_any_blank_text() {
        assert!(predict_batch(&["Real text here.", "   "]).is_err());
    }

    #[test]
    fn test_predict_batch_rejects_empty() {
        let empty: &[&str] = &[];
        assert!(predict_batch(empty).is_err());

        let all_whitespace = ["   ", "\t\t", "\n\n"];
        assert!(predict_batch(&all_whitespace).is_err());
    }

    #[test]
    fn test_dispersion_present_for_multichunk() {
        let long = "Different sentences with varied content and structure appear here. ".repeat(60);
        let result = predict(&long).expect("predict succeeds");
        assert!(result.chunk_predictions().len() > 1);
        assert!(result.chunk_dispersion().is_some());
    }
}
