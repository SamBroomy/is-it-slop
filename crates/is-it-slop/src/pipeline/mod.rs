//! Encoding and scoring: from raw texts to the network's raw scores.
//!
//! 1. **Encoding**: clean (universal rules), tokenize with the embedded `joint-32k` BPE, and tile
//!    into 256-token chunks, the exact encoding the model was trained with, reconstructed from the
//!    shipped config. One pass also records the raw bytes behind every token and chunk.
//! 2. **Forward pass**: Burn forwards over `[docs, chunks, 256]`, spread over passes and threads by
//!    the compiled backend's [`Strategy`] (one document per pass, concurrent, on the CPU; many per
//!    pass, sequential, on a GPU, with calls too small to be worth a GPU launch routed to a CPU
//!    copy of the model). The network's document head aggregates the chunks (learned end to end,
//!    nothing outside the model recombines chunk scores).
//!
//! Long documents are not truncated at a training-sized window: the chunk axis is dynamic, so every
//! chunk of the document goes through the same forward pass (up to [`MAX_CHUNKS_PER_DOCUMENT`]),
//! and a document is padded only to its own last chunk.
//!
//! Calibrating the raw scores is `crate::calibration`; the result users see is
//! [`crate::Analysis`].

mod forward;
mod schedule;

// `accelerated` is set by build.rs when any GPU backend feature is on. The CPU policy module is
// always present: an accelerated build routes small calls through it.
#[cfg(accelerated)]
mod accelerated;
mod cpu;
#[cfg(accelerated)]
use accelerated as backend;
#[cfg(not(accelerated))]
use cpu as backend;
use is_it_slop_preprocessing::encoder::EncodedText;
pub use schedule::{Concurrency, Strategy};

use crate::calibration::RawScores;

/// Cap on chunks per document (~65k tokens at the shipped encoding).
///
/// The chunk axis is dynamic but memory grows with document length, so extremely long inputs
/// are judged on their first ~65k tokens.
pub(crate) const MAX_CHUNKS_PER_DOCUMENT: usize = 256;

/// One document after encoding and the forward pass.
#[derive(Debug)]
pub(crate) struct Scored {
    /// The scored part of the encoding: chunks and spans of the tokens the model read.
    pub encoded: EncodedText,
    /// The network's output.
    pub raw: RawScores,
    /// Whether the document had more chunks than [`MAX_CHUNKS_PER_DOCUMENT`].
    pub truncated: bool,
}

/// The compiled primary backend's scheduling policy.
///
/// A function rather than `Strategy: Default`, so [`Strategy`] does not depend on the backend
/// modules that are built from it.
#[must_use]
pub const fn default_strategy() -> Strategy {
    backend::STRATEGY
}

/// Score non-blank texts under the compiled backend's policy, results in input order.
pub(crate) fn infer_each(texts: &[&str]) -> Vec<Scored> {
    backend::infer_each(texts)
}

/// Score non-blank texts on the primary backend under an explicit `strategy`; an accelerated
/// build's CPU routing does not apply here.
pub(crate) fn infer_with(texts: &[&str], strategy: Strategy) -> Vec<Scored> {
    schedule::run(texts, strategy, forward::run)
}
