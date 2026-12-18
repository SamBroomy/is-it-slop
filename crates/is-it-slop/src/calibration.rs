//! From the network's raw logits to calibrated probabilities and 3-state CRF decodes.
//!
//! The shipped `calibration.json` (see [`is_it_slop_model::pretrained`]) is the decision contract:
//! - The document logit is divided by a length-aware temperature (`T(L) = t0 + c / sqrt(L)`).
//! - Per-chunk AI probabilities come from the expected value of the 15-bucket softmax distribution.
//! - Per-token 3-class provenance logits (`human`, `ai-assisted`, `ai-generated`) are fused with
//!   triangular-projected chunk bucket log-priors and decoded with a 3-state Potts CRF whose switch
//!   penalty is relaxed by the chunk mixed-authorship head, followed by sentence-boundary majority
//!   snapping and minimum-run merging.

use is_it_slop_preprocessing::encoder::TokenSpan;

use crate::{
    buckets::{self, BUCKETS},
    model::document_temperature,
    tokens::TokenScores,
};

/// What the network outputs for one document, before calibration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RawScores {
    /// The document head's logit (mean of syntactic and lexical branch logits).
    pub doc_logit: f32,
    /// Syntactic/structural branch document logit.
    pub syn_logit: f32,
    /// Lexical/word-choice branch document logit.
    pub lex_logit: f32,
    /// Per-chunk 15-bucket ordered AI-fraction logits, one per real chunk.
    pub chunk_bucket_logits: Vec<[f32; BUCKETS]>,
    /// Per-chunk mixed-authorship logits, one per real chunk.
    pub chunk_mixed_logits: Vec<f32>,
    /// Per-token 3-class provenance logits (`[human, ai-assisted, ai-generated]`), in order.
    pub token_logits: Vec<[f32; 3]>,
}

/// Gap between the two branch probabilities at which they count as disagreeing; see
/// [`BranchScores::is_split`].
pub const BRANCH_SPLIT_GAP: f32 = 0.25;

/// Calibrated AI probabilities of the two document branches (`syntactic` vs `lexical`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BranchScores {
    syntactic_ai_probability: f32,
    lexical_ai_probability: f32,
}

impl BranchScores {
    /// Calibrated AI probability from the syntactic/structural branch (dilated convolutions).
    #[must_use]
    pub const fn syntactic_ai_probability(&self) -> f32 {
        self.syntactic_ai_probability
    }

    /// Calibrated AI probability from the lexical/word-choice branch (token-pair convolution).
    #[must_use]
    pub const fn lexical_ai_probability(&self) -> f32 {
        self.lexical_ai_probability
    }

    /// Absolute gap between the syntactic and lexical branch probabilities, in `[0.0, 1.0]`.
    #[must_use]
    pub fn disagreement(&self) -> f32 {
        (self.syntactic_ai_probability - self.lexical_ai_probability).abs()
    }

    /// Whether the branches disagree by at least [`BRANCH_SPLIT_GAP`].
    #[must_use]
    pub fn is_split(&self) -> bool {
        self.disagreement() >= BRANCH_SPLIT_GAP
    }
}

/// A document's calibrated document, branch, chunk, and 3-state CRF token scores.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Calibrated {
    /// P(AI) of the whole document.
    pub doc: f32,
    /// P(AI) of the syntactic and lexical branches separately.
    pub branches: BranchScores,
    /// Expected AI fraction of each real chunk, from the 15-bucket distribution.
    pub chunks: Vec<f32>,
    /// 3-state CRF decoded token states, Forward-Backward marginals, and pre-CRF raw scores.
    pub tokens: TokenScores,
}

impl RawScores {
    /// Apply the shipped calibration and 3-state CRF decoding.
    pub(crate) fn calibrate(
        &self,
        text: &str,
        spans: &[TokenSpan],
        chunk_size: usize,
    ) -> Calibrated {
        let temperature = document_temperature(self.token_logits.len());
        Calibrated {
            doc: sigmoid(self.doc_logit / temperature),
            branches: BranchScores {
                syntactic_ai_probability: sigmoid(self.syn_logit / temperature),
                lexical_ai_probability: sigmoid(self.lex_logit / temperature),
            },
            chunks: self
                .chunk_bucket_logits
                .iter()
                .map(buckets::expected_ai_fraction)
                .collect(),
            tokens: TokenScores::decode_crf(
                &self.token_logits,
                &self.chunk_bucket_logits,
                &self.chunk_mixed_logits,
                chunk_size,
                text,
                spans,
            ),
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_documents_are_pulled_towards_one_half() {
        let raw = |tokens: usize| RawScores {
            doc_logit: 3.0,
            syn_logit: 3.0,
            lex_logit: 3.0,
            chunk_bucket_logits: vec![[0.0; 15]],
            chunk_mixed_logits: vec![0.0],
            token_logits: vec![[0.0; 3]; tokens],
        };
        let short = raw(16).calibrate("", &[], 256).doc;
        let long = raw(2000).calibrate("", &[], 256).doc;
        assert!(0.5 < short && short < long, "{short} {long}");
    }

    #[test]
    fn uniform_logits_give_one_half_at_any_length() {
        let raw = RawScores {
            doc_logit: 0.0,
            syn_logit: 0.0,
            lex_logit: 0.0,
            chunk_bucket_logits: vec![[0.0; 15]; 2],
            chunk_mixed_logits: vec![0.0; 2],
            token_logits: vec![[0.0; 3]; 100],
        };
        let calibrated = raw.calibrate("", &[], 256);
        assert!((calibrated.doc - 0.5).abs() < 1e-6);
        assert!(calibrated.chunks.iter().all(|c| (c - 0.5).abs() < 1e-6));
    }

    #[test]
    fn branch_scores_track_separate_logits_and_disagreement() {
        let raw = RawScores {
            doc_logit: 0.0,
            syn_logit: 2.0,
            lex_logit: -2.0,
            chunk_bucket_logits: vec![[0.0; 15]],
            chunk_mixed_logits: vec![0.0],
            token_logits: vec![[0.0; 3]; 100],
        };
        let cal = raw.calibrate("", &[], 256);
        assert!(cal.branches.syntactic_ai_probability() > 0.8);
        assert!(cal.branches.lexical_ai_probability() < 0.2);
        assert!(cal.branches.disagreement() > 0.6);
        assert!((cal.tokens.raw_mean_probability() - 0.5).abs() < 1e-6);
    }
}
