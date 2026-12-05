//! Prediction types.
//!
//! - [`Prediction`]: single prediction with P(Human) and P(AI) probabilities
//! - [`UnifiedPrediction`]: document-level prediction plus per-chunk and per-token analysis
//!
//! # The decision contract
//!
//! The document probability is `sigmoid(doc_logit / T)` with a temperature `T` that depends on
//! the document's length (see [`document_temperature`](crate::model::document_temperature)),
//! fitted on the validation split; the classification threshold was fitted on those calibrated
//! probabilities.
//! The network's document head *is* the chunk aggregation — it was trained end to end to combine
//! chunk representations, so nothing outside the model recombines chunk scores.
//!
//! Per-chunk probabilities (`sigmoid(chunk_logit / T_chunk)`) are exposed for inspection: which
//! parts of a document look AI-written, and how much the chunks disagree
//! ([`UnifiedPrediction::chunk_dispersion`]). [`UnifiedPrediction::is_mixed_content`] combines
//! that with the token shares, which also cover documents of a single chunk.
//!
//! The network also scores every token. [`UnifiedPrediction::shares`] says what fraction of the
//! document reads as AI, human or neither, and [`UnifiedPrediction::tokens`] holds the smoothed
//! probabilities behind it (see [`TokenScores`]).

use core::fmt;

use super::{Classification, TokenScores, TokenShares};
use crate::{Threshold, model::SHORT_TEXT_WARNING_TOKENS};

/// Chunk dispersion above which a document reads as mixed human/AI.
const MIXED_CHUNK_DISPERSION: f32 = 0.25;

/// Documents at least this long, with at least [`MIXED_MIN_SHARE`] of tokens in both the AI and
/// the human share, read as mixed. Shorter ones have too few tokens for the shares to be stable.
const MIXED_MIN_TOKENS: usize = 48;

/// See [`MIXED_MIN_TOKENS`].
const MIXED_MIN_SHARE: f32 = 0.20;

/// Single prediction result containing probabilities for both classes.
///
/// Contains P(Human) and P(AI), which always sum to 1.0.
///
/// # Examples
///
/// ```rust
/// use is_it_slop::{Predictor, pipeline::PipelineError};
///
/// let predictor = Predictor::new();
/// let result = predictor.predict("some text")?;
///
/// println!("Human: {:.2}%", result.human_probability() * 100.0);
/// println!("AI: {:.2}%", result.ai_probability() * 100.0);
/// # Ok::<(), PipelineError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction(f32, f32);

/// Invalid probability values passed to [`Prediction`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum PredictionError {
    /// A probability outside `[0.0, 1.0]` or `NaN`.
    #[error("probability must be in [0.0, 1.0], got {0}")]
    OutOfRange(f32),
    /// Human and AI probabilities do not sum to `1.0`.
    #[error("probabilities must sum to 1.0, got {human} + {ai}")]
    InvalidSum {
        /// Supplied human probability.
        human: f32,
        /// Supplied AI probability.
        ai: f32,
    },
}

impl Prediction {
    /// Create a new `Prediction` instance.
    pub(crate) fn new(human_prob: f32, ai_prob: f32) -> Self {
        debug_assert!(
            (0.0..=1.0).contains(&human_prob) && (0.0..=1.0).contains(&ai_prob),
            "Probabilities must be in [0.0, 1.0], got ({human_prob}, {ai_prob})"
        );
        debug_assert!(
            (human_prob + ai_prob - 1.0).abs() < 1e-5,
            "Probabilities must sum to 1.0, got {human_prob} + {ai_prob} = {}",
            human_prob + ai_prob
        );
        Self(human_prob, ai_prob)
    }

    /// Create a prediction from AI probability (`P(Human) = 1 - P(AI)`).
    ///
    /// # Errors
    ///
    /// Returns [`PredictionError::OutOfRange`] if `ai_prob` is outside `[0.0, 1.0]` or `NaN`.
    pub fn try_from_ai_probability(ai_prob: f32) -> Result<Self, PredictionError> {
        if !(0.0..=1.0).contains(&ai_prob) {
            return Err(PredictionError::OutOfRange(ai_prob));
        }
        Ok(Self::new(1.0 - ai_prob, ai_prob))
    }

    /// Create a prediction from AI probability (`P(Human) = 1 - P(AI)`).
    ///
    /// # Panics
    ///
    /// Panics if `ai_prob` is outside `[0.0, 1.0]` or `NaN`.
    #[must_use]
    pub fn from_ai_probability(ai_prob: f32) -> Self {
        Self::try_from_ai_probability(ai_prob).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Get the probability that the text is human-written (0.0 to 1.0).
    #[must_use]
    pub const fn human_probability(&self) -> f32 {
        self.0
    }

    /// Get the probability that the text is AI-generated (0.0 to 1.0).
    #[must_use]
    pub const fn ai_probability(&self) -> f32 {
        self.1
    }

    /// Get the binary classification using the given threshold.
    ///
    /// Returns [`Classification::AI`] if `ai_probability >= threshold`,
    /// otherwise returns [`Classification::Human`].
    #[inline]
    #[must_use]
    pub fn classification(&self, threshold: Threshold) -> Classification {
        if self.1 >= threshold.value() {
            Classification::AI
        } else {
            Classification::Human
        }
    }

    /// Get probabilities as an array: [P(Human), P(AI)]
    #[must_use]
    pub const fn probabilities(&self) -> [f32; 2] {
        [self.0, self.1]
    }
}

impl fmt::Display for Prediction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "P(Human)={:.3}, P(AI)={:.3}", self.0, self.1)
    }
}

impl TryFrom<[f32; 2]> for Prediction {
    type Error = PredictionError;

    fn try_from([human, ai]: [f32; 2]) -> Result<Self, Self::Error> {
        if !(0.0..=1.0).contains(&human) {
            return Err(PredictionError::OutOfRange(human));
        }
        if !(0.0..=1.0).contains(&ai) {
            return Err(PredictionError::OutOfRange(ai));
        }
        if (human + ai - 1.0).abs() >= 1e-5 {
            return Err(PredictionError::InvalidSum { human, ai });
        }
        Ok(Self::new(human, ai))
    }
}

/// Document-level prediction with per-chunk and per-token analysis.
///
/// The document probability comes straight from the network's document head (calibrated by the
/// shipped temperature); the chunk probabilities are the auxiliary chunk head's view of each
/// 256-token chunk, and the token scores the per-token head's view of every token. Both are for
/// locating AI-looking passages and measuring mixed content.
#[derive(Debug, Clone)]
pub struct UnifiedPrediction {
    /// Calibrated prediction for the full document.
    prediction: Prediction,
    /// Per-chunk predictions (real chunks only).
    chunk_predictions: Vec<Prediction>,
    /// Per-token scores for the tokens the model read.
    tokens: TokenScores,
}

impl UnifiedPrediction {
    /// Build from the calibrated document probability, the real chunks' AI probabilities and the
    /// document's token scores.
    ///
    /// # Panics
    ///
    /// Panics if any probability is outside `[0.0, 1.0]` or `NaN`.
    #[must_use]
    pub fn new(
        doc_ai_probability: f32,
        chunk_ai_probabilities: &[f32],
        tokens: TokenScores,
    ) -> Self {
        Self {
            prediction: Prediction::from_ai_probability(doc_ai_probability),
            chunk_predictions: chunk_ai_probabilities
                .iter()
                .map(|&p| Prediction::from_ai_probability(p))
                .collect(),
            tokens,
        }
    }

    /// Calibrated document-level prediction.
    #[must_use]
    pub const fn prediction(&self) -> Prediction {
        self.prediction
    }

    /// Per-chunk predictions (real chunks only).
    #[must_use]
    pub fn chunk_predictions(&self) -> &[Prediction] {
        &self.chunk_predictions
    }

    /// Calibrated probability that the document is AI-generated, in `[0.0, 1.0]`.
    #[must_use]
    pub const fn ai_probability(&self) -> f32 {
        self.prediction.ai_probability()
    }

    /// Calibrated probability that the document is human-written, in `[0.0, 1.0]`.
    #[must_use]
    pub const fn human_probability(&self) -> f32 {
        self.prediction.human_probability()
    }

    /// Number of chunks the document was split into.
    #[must_use]
    pub const fn num_chunks(&self) -> usize {
        self.chunk_predictions.len()
    }

    /// The per-token scores: smoothed AI probabilities, shares and hotspots.
    #[must_use]
    pub const fn tokens(&self) -> &TokenScores {
        &self.tokens
    }

    /// The fraction of tokens that read as AI-written, human-written or neither.
    #[must_use]
    pub fn shares(&self) -> TokenShares {
        self.tokens.shares()
    }

    /// Number of tokens the model read, which is capped for very long documents.
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.tokens.len()
    }

    /// The calibrated margin: distance of the calibrated probability from 0.5, scaled to
    /// 0.0-1.0. Near 0 means the model is guessing; near 1 means it is certain either way.
    ///
    /// Length is already in it: the temperature grows for short documents, which pulls their
    /// probability towards 0.5. Even so, documents under [`SHORT_TEXT_WARNING_TOKENS`] tokens
    /// calibrate much worse than longer ones; see [`Self::is_short_text`].
    #[must_use]
    pub fn confidence(&self) -> f32 {
        (self.prediction.ai_probability() - 0.5).abs() * 2.0
    }

    /// Standard deviation of chunk AI probabilities over real chunks.
    ///
    /// High dispersion is the mixed-content signal: some chunks look AI, others human.
    /// `None` for single-chunk documents.
    ///
    /// # Panics
    ///
    /// Panics if the document has more than `u16::MAX` chunks; the encoder caps chunks far below
    /// that.
    #[must_use]
    pub fn chunk_dispersion(&self) -> Option<f32> {
        let len = self.chunk_predictions.len();
        if len < 2 {
            return None;
        }
        let count = f32::from(u16::try_from(len).expect("chunk count fits u16"));
        let mean = self
            .chunk_predictions
            .iter()
            .map(Prediction::ai_probability)
            .sum::<f32>()
            / count;
        let variance = self
            .chunk_predictions
            .iter()
            .map(|p| (p.ai_probability() - mean).powi(2))
            .sum::<f32>()
            / count;
        Some(variance.sqrt())
    }

    /// Whether the document is short enough that its probability is markedly less reliable.
    #[must_use]
    pub const fn is_short_text(&self) -> bool {
        self.token_count() < SHORT_TEXT_WARNING_TOKENS
    }

    /// Whether the document reads as a mix of human and AI writing.
    ///
    /// True when the chunks disagree ([`Self::chunk_dispersion`]), or, for documents too short for
    /// that, when both the AI and the human share of tokens are substantial.
    #[must_use]
    pub fn is_mixed_content(&self) -> bool {
        let shares = self.shares();
        self.chunk_dispersion()
            .is_some_and(|dispersion| dispersion > MIXED_CHUNK_DISPERSION)
            || (self.token_count() >= MIXED_MIN_TOKENS
                && shares.ai().min(shares.human()) >= MIXED_MIN_SHARE)
    }

    /// Get the binary classification using the given threshold.
    #[must_use]
    pub fn classification(&self, threshold: Threshold) -> Classification {
        self.prediction.classification(threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unified(doc: f32, chunks: &[f32]) -> UnifiedPrediction {
        UnifiedPrediction::new(doc, chunks, TokenScores::from_logits(&[]))
    }

    #[test]
    fn test_prediction_classification() {
        let threshold = Threshold::new(0.5);

        let pred_ai = Prediction::from_ai_probability(0.7);
        assert!(matches!(
            pred_ai.classification(threshold),
            Classification::AI
        ));

        let pred_human = Prediction::from_ai_probability(0.3);
        assert!(matches!(
            pred_human.classification(threshold),
            Classification::Human
        ));

        // Exactly at threshold should classify as AI (>= threshold)
        let pred_threshold = Prediction::from_ai_probability(0.5);
        assert!(matches!(
            pred_threshold.classification(threshold),
            Classification::AI
        ));
    }

    #[test]
    fn test_confidence_is_calibrated_margin() {
        let sure_ai = unified(0.95, &[0.9]);
        assert!((sure_ai.confidence() - 0.9).abs() < 1e-6);

        let sure_human = unified(0.05, &[0.1]);
        assert!((sure_human.confidence() - 0.9).abs() < 1e-6);

        let coin_flip = unified(0.5, &[0.5]);
        assert!(coin_flip.confidence() < 1e-6);
    }

    fn with_tokens(logits: &[f32]) -> UnifiedPrediction {
        UnifiedPrediction::new(0.5, &[0.5], TokenScores::from_logits(logits))
    }

    #[test]
    fn test_short_text_flag() {
        assert!(with_tokens(&[0.0; SHORT_TEXT_WARNING_TOKENS - 1]).is_short_text());
        assert!(!with_tokens(&[0.0; SHORT_TEXT_WARNING_TOKENS]).is_short_text());
    }

    #[test]
    fn test_mixed_content_from_token_shares() {
        let half_and_half: Vec<f32> = [[8.0; 60], [-8.0; 60]].concat();
        assert!(with_tokens(&half_and_half).is_mixed_content());
        assert!(!with_tokens(&[8.0; 120]).is_mixed_content());
        // Too short for the shares to count.
        let short: Vec<f32> = [[8.0; 20], [-8.0; 20]].concat();
        assert!(!with_tokens(&short).is_mixed_content());
    }

    #[test]
    fn test_mixed_content_from_chunk_dispersion() {
        let mixed = UnifiedPrediction::new(0.6, &[0.05, 0.95], TokenScores::from_logits(&[]));
        assert!(mixed.is_mixed_content());
    }

    #[test]
    fn test_chunk_dispersion_single_chunk_none() {
        let single = unified(0.8, &[0.8]);
        assert!(single.chunk_dispersion().is_none());
        assert_eq!(single.num_chunks(), 1);
    }

    #[test]
    fn test_chunk_dispersion_uniform_chunks_zero() {
        let uniform = unified(0.8, &[0.7, 0.7, 0.7]);
        assert!(uniform.chunk_dispersion().unwrap() < 1e-6);
    }

    #[test]
    fn test_chunk_dispersion_mixed_content_high() {
        let mixed = unified(0.6, &[0.05, 0.95, 0.1, 0.9]);
        let dispersion = mixed.chunk_dispersion().unwrap();
        assert!(
            dispersion > 0.4,
            "chunks split between classes should disperse widely, got {dispersion}"
        );

        let consistent = unified(0.9, &[0.85, 0.9, 0.95, 0.88]);
        assert!(consistent.chunk_dispersion().unwrap() < 0.05);
    }

    #[test]
    fn test_prediction_try_constructors() {
        assert!(Prediction::try_from_ai_probability(0.0).is_ok());
        assert!(Prediction::try_from_ai_probability(1.0).is_ok());
        assert!(matches!(
            Prediction::try_from_ai_probability(-0.1),
            Err(PredictionError::OutOfRange(_))
        ));
        assert!(matches!(
            Prediction::try_from_ai_probability(1.1),
            Err(PredictionError::OutOfRange(_))
        ));
        assert!(matches!(
            Prediction::try_from_ai_probability(f32::NAN),
            Err(PredictionError::OutOfRange(_))
        ));

        let valid = Prediction::try_from([0.3, 0.7]).expect("valid pair");
        assert!((valid.human_probability() - 0.3).abs() < 1e-6);
        assert!((valid.ai_probability() - 0.7).abs() < 1e-6);
        assert!(matches!(
            Prediction::try_from([0.3, 0.8]),
            Err(PredictionError::InvalidSum { .. })
        ));
        assert!(matches!(
            Prediction::try_from([-0.1, 1.1]),
            Err(PredictionError::OutOfRange(_))
        ));
    }

    #[test]
    #[should_panic(expected = "probability must be in [0.0, 1.0]")]
    fn test_prediction_from_ai_probability_panics_on_nan() {
        let _ = Prediction::from_ai_probability(f32::NAN);
    }
}
