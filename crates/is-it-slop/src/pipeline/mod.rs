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
pub use schedule::{Concurrency, Strategy};

use crate::{
    CpuFallback, WarmupPolicy,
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

/// Warmed calls below this many documents route to Flex on an accelerator.
///
/// Metal's launch overhead is large enough that small warm calls are still faster on Flex; on
/// CUDA/WGPU warm device calls win from one document. This threshold only applies once the device
/// is ready; while it is preparing, [`WarmupPolicy::AllowCpu`] handles the routing.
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

#[cfg(accelerated)]
pub(crate) fn wait_for_device(
    backend: Backend,
    device: &Device,
) -> Result<(), std::sync::Arc<crate::engine::InitError>> {
    crate::engine::wait_ready(backend, device)
}

/// Score non-blank texts under an explicit `strategy` on the resolved primary backend; an
/// accelerated build's CPU routing does not apply here. With `strategy == None`, use the resolved
/// backend's default policy and let the accelerator warm-up state decide whether this call runs
/// on the device or on Flex.
#[cfg_attr(
    not(accelerated),
    expect(
        unused_variables,
        reason = "accelerator warm-up routing is compiled out on Flex-only builds"
    )
)]
pub(crate) fn infer_each(
    texts: &[&str],
    resolved: &Resolved,
    strategy: Option<Strategy>,
    cpu_fallback: CpuFallback,
    warmup: WarmupPolicy,
    requested: Backend,
) -> Vec<Scored> {
    #[cfg(accelerated)]
    if resolved.backend.is_accelerated() {
        if let Some(strategy) = strategy {
            if let Err(error) = crate::engine::wait_ready(resolved.backend, &resolved.device) {
                panic!(
                    "the {} backend failed to initialize: {error}",
                    resolved.backend.name()
                );
            }
            return schedule::run(texts, strategy, |docs| {
                forward::run_for(resolved.backend, &resolved.device, docs, cpu_fallback)
            });
        }
        let _ = crate::model::flex_model();
        let use_device = match crate::engine::route(
            resolved.backend,
            &resolved.device,
            requested,
            cpu_fallback,
            warmup,
            texts.len(),
        ) {
            Ok(use_device) => use_device,
            Err(error) => panic!(
                "the {} backend failed to initialize: {error}",
                resolved.backend.name()
            ),
        };
        if use_device {
            let strategy = strategy_for(resolved.backend);
            return schedule::run(texts, strategy, |docs| {
                forward::run_for(resolved.backend, &resolved.device, docs, cpu_fallback)
            });
        }
        let device = crate::model::device_for(Backend::Flex);
        return schedule::run(texts, cpu::STRATEGY, |docs| {
            forward::run_for(Backend::Flex, &device, docs, cpu_fallback)
        });
    }

    if let Some(strategy) = strategy {
        return schedule::run(texts, strategy, |docs| {
            forward::run_for(resolved.backend, &resolved.device, docs, cpu_fallback)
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
