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

use crate::{model::document_temperature, tokens::TokenScores};

/// What the network outputs for one document, before calibration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RawScores {
    /// The document head's logit.
    pub doc_logit: f32,
    /// Per-chunk 15-bucket ordered AI-fraction logits, one per real chunk.
    pub chunk_bucket_logits: Vec<[f32; 15]>,
    /// Per-chunk mixed-authorship logits, one per real chunk.
    pub chunk_mixed_logits: Vec<f32>,
    /// Per-token 3-class provenance logits (`[human, ai-assisted, ai-generated]`), in order.
    pub token_logits: Vec<[f32; 3]>,
}

/// A document's calibrated document, chunk, and 3-state CRF token scores.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Calibrated {
    /// P(AI) of the whole document.
    pub doc: f32,
    /// Expected AI fraction of each real chunk, from the 15-bucket distribution.
    pub chunks: Vec<f32>,
    /// 3-state CRF decoded token states and Forward-Backward marginals.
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
            chunks: self
                .chunk_bucket_logits
                .iter()
                .map(expected_bucket_ai_fraction)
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

/// Expected AI fraction `sum_{b=0..15} softmax(logits)[b] * (b / 14.0)`.
pub(crate) fn expected_bucket_ai_fraction(logits: &[f32; 15]) -> f32 {
    let probs = softmax15(logits);
    let mut acc = 0.0_f64;
    for (b, &p) in probs.iter().enumerate() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "bucket index 0..15 fits f64 exactly"
        )]
        let center = (b as f64) / 14.0;
        acc += p * center;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "probability in [0, 1] fits f32"
    )]
    let out = acc.clamp(0.0, 1.0) as f32;
    out
}

pub(crate) fn softmax15(logits: &[f32; 15]) -> [f64; 15] {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ex = [0.0_f64; 15];
    let mut sum = 0.0_f64;
    for (dst, &v) in ex.iter_mut().zip(logits) {
        let e = f64::from(v - max_l).exp();
        *dst = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for v in &mut ex {
        *v *= inv;
    }
    ex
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
            chunk_bucket_logits: vec![[0.0; 15]; 2],
            chunk_mixed_logits: vec![0.0; 2],
            token_logits: vec![[0.0; 3]; 100],
        };
        let calibrated = raw.calibrate("", &[], 256);
        assert!((calibrated.doc - 0.5).abs() < 1e-6);
        assert!(calibrated.chunks.iter().all(|c| (c - 0.5).abs() < 1e-6));
    }

    #[test]
    fn bucket_expectation_spans_zero_to_one() {
        let mut hu = [-20.0_f32; 15];
        hu[0] = 20.0;
        let mut ai = [-20.0_f32; 15];
        ai[14] = 20.0;
        assert!(expected_bucket_ai_fraction(&hu) < 1e-5);
        assert!(expected_bucket_ai_fraction(&ai) > 1.0 - 1e-5);
    }
}
