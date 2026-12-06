//! From the network's raw logits to probabilities.
//!
//! The shipped `calibration.json` (see [`is_it_slop_model::pretrained`]) is the decision contract:
//! the document logit is divided by a temperature that grows for short documents, chunk logits by
//! their own temperature, and per-token logits by theirs. The classification threshold was fitted
//! on the calibrated document probabilities, so they must be used together.

use crate::{
    model::{CHUNK_TEMPERATURE, document_temperature},
    tokens::TokenScores,
};

/// What the network outputs for one document, before calibration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RawScores {
    /// The document head's logit.
    pub doc_logit: f32,
    /// One logit per real chunk.
    pub chunk_logits: Vec<f32>,
    /// One logit per real token, in order.
    pub token_logits: Vec<f32>,
}

/// A document's scores as probabilities.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Calibrated {
    /// P(AI) of the whole document.
    pub doc: f32,
    /// P(AI) of each real chunk.
    pub chunks: Vec<f32>,
    /// Smoothed P(AI) of each real token.
    pub tokens: TokenScores,
}

impl RawScores {
    /// Apply the shipped calibration.
    pub(crate) fn calibrate(&self) -> Calibrated {
        let temperature = document_temperature(self.token_logits.len());
        Calibrated {
            doc: sigmoid(self.doc_logit / temperature),
            chunks: self
                .chunk_logits
                .iter()
                .map(|&logit| sigmoid(logit / CHUNK_TEMPERATURE))
                .collect(),
            tokens: TokenScores::from_logits(&self.token_logits),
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
            chunk_logits: vec![3.0],
            token_logits: vec![0.0; tokens],
        };
        let short = raw(16).calibrate().doc;
        let long = raw(2000).calibrate().doc;
        assert!(0.5 < short && short < long, "{short} {long}");
    }

    #[test]
    fn a_logit_of_zero_is_one_half_at_any_length() {
        let raw = RawScores {
            doc_logit: 0.0,
            chunk_logits: vec![0.0, 0.0],
            token_logits: vec![0.0; 100],
        };
        let calibrated = raw.calibrate();
        assert!((calibrated.doc - 0.5).abs() < 1e-6);
        assert!(calibrated.chunks.iter().all(|c| (c - 0.5).abs() < 1e-6));
    }
}
