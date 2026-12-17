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
#[cfg(accelerated)]
pub(crate) use forward::ForwardError;

mod cpu;
#[cfg(any(accelerated, test))]
mod fallback;
#[cfg(accelerated)]
use burn::tensor::Device;
use is_it_slop_preprocessing::encoder::EncodedText;
use schedule::docs;
pub use schedule::{Concurrency, Strategy};

use crate::{CpuFallback, Error, backend::Backend, calibration::RawScores, resolved::Resolved};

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

// Scheduling policy on accelerator backends (cuda, rocm, metal, wgpu, vulkan).
//
// A pass has a near-constant launch and sync cost plus little per-document work, and passes
// serialize on the device queue. Batching amortizes the launch cost, length-sorted grouping keeps
// padding small, and sequential passes avoid device contention and peak-memory spikes. The
// per-pass token budget caps the storage-buffer binding size; defaults and measurements are in
// `docs/benchmarks.md`.

/// The scheduling policy for a resolved concrete backend.
#[must_use]
pub(crate) const fn strategy_for(backend: Backend) -> Strategy {
    match backend {
        Backend::Flex => cpu::STRATEGY,
        Backend::Metal => Strategy::new(docs(64), Concurrency::Sequential),
        Backend::Cuda | Backend::Rocm | Backend::Wgpu | Backend::Vulkan => {
            Strategy::new(docs(8), Concurrency::Sequential)
        }
        Backend::Auto => panic!("resolve the backend before selecting its strategy"),
    }
}

/// The default scheduling policy for the backend [`Backend::Auto`] picks on this host.
#[must_use]
pub fn default_strategy() -> Strategy {
    strategy_for(Resolved::auto().backend)
}

/// Warmed calls below this many documents route to Flex on an accelerator.
///
/// Metal's launch overhead is large enough that small warm calls are still faster on Flex; on
/// CUDA/WGPU warm device calls win from one document. This threshold only applies once the device
/// is ready.
#[cfg(accelerated)]
pub(crate) const fn cpu_route_limit(backend: Backend) -> usize {
    match backend {
        Backend::Metal => 8,
        Backend::Cuda | Backend::Rocm | Backend::Wgpu | Backend::Vulkan => 1,
        Backend::Auto | Backend::Flex => 0,
    }
}

#[cfg(accelerated)]
pub(crate) fn prewarm(
    backend: Backend,
    device: &Device,
    model: &is_it_slop_model::ConvLex,
) -> Result<(), ForwardError> {
    forward::prewarm(backend, device, model)
}

/// Score non-blank texts on `resolved`, a result per text in input order.
///
/// On an accelerated build, [`crate::engine::route`] decides whether a call runs on the device or
/// on Flex. `strategy` replaces the backend's own policy for passes on the resolved backend;
/// documents Flex scores use Flex's policy.
pub(crate) fn infer_each(
    texts: &[&str],
    resolved: &Resolved,
    strategy: Option<Strategy>,
    cpu_fallback: CpuFallback,
) -> Vec<Result<Scored, Error>> {
    #[cfg(accelerated)]
    if resolved.backend.is_accelerated() {
        return infer_routed(texts, resolved, strategy, cpu_fallback);
    }
    infer_on(texts, resolved, strategy, cpu_fallback)
}

/// Score `texts` on `resolved` itself.
fn infer_on(
    texts: &[&str],
    resolved: &Resolved,
    strategy: Option<Strategy>,
    cpu_fallback: CpuFallback,
) -> Vec<Result<Scored, Error>> {
    let strategy = strategy.unwrap_or_else(|| strategy_for(resolved.backend));
    schedule::run(texts, strategy, |docs| {
        forward::run_for(resolved.backend, &resolved.device, docs, cpu_fallback)
    })
}

/// Score `texts` on an accelerated build: on the device, on Flex, or on Flex until
/// [`engine::Switch`](crate::engine::Switch) moves the documents not yet started to the device.
#[cfg(accelerated)]
fn infer_routed(
    texts: &[&str],
    resolved: &Resolved,
    strategy: Option<Strategy>,
    cpu_fallback: CpuFallback,
) -> Vec<Result<Scored, Error>> {
    use crate::engine::{self, Route, Switch};

    let flex = Resolved::flex();
    match engine::route(resolved, cpu_fallback, texts) {
        Ok(Route::Device) => infer_on(texts, resolved, strategy, cpu_fallback),
        Ok(Route::Flex) => infer_on(texts, &flex, None, cpu_fallback),
        Ok(Route::FlexFirst) => {
            let switch = Switch::new(resolved, texts);
            let on_flex = |&text: &&str| {
                switch.claim(text).then(|| {
                    let started = std::time::Instant::now();
                    let scored = schedule::score_one(text, |docs| {
                        forward::run_for(Backend::Flex, &flex.device, docs, cpu_fallback)
                    });
                    switch.scored(text, started.elapsed());
                    scored
                })
            };
            #[cfg(feature = "parallel")]
            let flexed: Vec<Option<Result<Scored, Error>>> = {
                use rayon::prelude::*;
                texts.par_iter().map(on_flex).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let flexed: Vec<Option<Result<Scored, Error>>> = texts.iter().map(on_flex).collect();
            let Some(prepared) = switch.finish() else {
                return flexed
                    .into_iter()
                    .map(|scored| scored.expect("an open switch claims every document"))
                    .collect();
            };
            let left: Vec<&str> = texts
                .iter()
                .zip(&flexed)
                .filter_map(|(&text, scored)| scored.is_none().then_some(text))
                .collect();
            let rest = match prepared {
                Ok(()) => infer_on(&left, resolved, strategy, cpu_fallback),
                Err(_) if cpu_fallback == CpuFallback::Enabled => {
                    infer_on(&left, &flex, None, cpu_fallback)
                }
                Err(error) => left.iter().map(|_| Err(error.clone())).collect(),
            };
            let mut rest = rest.into_iter();
            flexed
                .into_iter()
                .map(|scored| {
                    scored.unwrap_or_else(|| rest.next().expect("a result per document left"))
                })
                .collect()
        }
        Err(error) => texts.iter().map(|_| Err(error.clone())).collect(),
    }
}

/// Fallback report for `backend`, or `None` when it is Flex or has never failed.
#[cfg(accelerated)]
pub(crate) fn fallback_report(backend: Backend) -> Option<crate::FallbackReport> {
    forward::fallback_report(backend)
}
