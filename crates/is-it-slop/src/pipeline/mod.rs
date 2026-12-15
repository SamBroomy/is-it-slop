//! Encoding and scoring: from raw texts to the network's raw scores.
//!
//! 1. **Encoding**: clean (universal rules), tokenize with the embedded `joint-32k` BPE, and tile
//!    into 256-token chunks, the exact encoding the model was trained with, reconstructed from the
//!    shipped config. One pass also records the raw bytes behind every token and chunk.
//! 2. **Forward pass**: Burn forwards over `[docs, chunks, 256]`, spread over passes and threads by
//!    the selected backend's [`Strategy`] (one document per pass, concurrent, on Flex; many per
//!    pass, sequential, on an accelerator, with calls too small to be worth a GPU launch routed to
//!    a Flex copy of the model). The network's document head aggregates the chunks (learned end to
//!    end, nothing outside the model recombines chunk scores).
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
#[cfg(any(accelerated, test))]
mod fallback;
use is_it_slop_preprocessing::encoder::EncodedText;
pub use schedule::{Concurrency, Strategy};

use crate::{
    CpuFallback,
    backend::{Backend, Resolved},
    calibration::RawScores,
};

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

/// The scheduling policy for a resolved concrete backend.
#[must_use]
pub(crate) const fn strategy_for(backend: Backend) -> Strategy {
    match backend {
        Backend::Flex => cpu::STRATEGY,
        Backend::Metal => Strategy::new(64, Concurrency::Sequential),
        Backend::Cuda | Backend::Rocm | Backend::Wgpu | Backend::Vulkan => {
            Strategy::new(8, Concurrency::Sequential)
        }
        Backend::Auto => panic!("resolve the backend before selecting its strategy"),
    }
}

/// The default scheduling policy for the backend this process would pick.
///
/// # Panics
///
/// Panics if `IS_IT_SLOP_BACKEND` is invalid or names an unavailable backend.
#[must_use]
pub fn default_strategy() -> Strategy {
    let resolved = crate::backend::resolve(Backend::Auto);
    strategy_for(resolved.backend)
}

/// Score non-blank texts under an explicit `strategy` on the resolved primary backend; an
/// accelerated build's CPU routing does not apply here. With `strategy == None`, use the resolved
/// backend's default policy and route small accelerator calls to Flex.
pub(crate) fn infer_each(
    texts: &[&str],
    resolved: &Resolved,
    strategy: Option<Strategy>,
    cpu_fallback: CpuFallback,
) -> Vec<Scored> {
    if let Some(strategy) = strategy {
        return schedule::run(texts, strategy, |docs| {
            forward::run_for(resolved.backend, &resolved.device, docs, cpu_fallback)
        });
    }

    #[cfg(accelerated)]
    if resolved.backend.is_accelerated() && texts.len() < accelerated::CPU_UP_TO {
        let device = crate::model::device_for(Backend::Flex);
        return schedule::run(texts, cpu::STRATEGY, |docs| {
            forward::run_for(Backend::Flex, &device, docs, cpu_fallback)
        });
    }

    let strategy = strategy_for(resolved.backend);
    schedule::run(texts, strategy, |docs| {
        forward::run_for(resolved.backend, &resolved.device, docs, cpu_fallback)
    })
}

/// Fallback report for `backend`, or `None` when it is Flex or has never failed.
#[cfg(accelerated)]
pub(crate) fn fallback_report(backend: Backend) -> Option<crate::FallbackReport> {
    forward::fallback_report(backend)
}
