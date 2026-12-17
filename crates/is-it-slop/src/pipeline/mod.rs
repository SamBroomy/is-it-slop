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

use crate::{
    CpuFallback, Error, WarmupPolicy, backend::Backend, calibration::RawScores, resolved::Resolved,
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

/// Score non-blank texts on `resolved`, a result per text in input order.
///
/// On an accelerator, the warm-up state and `warmup` decide which documents run on the device and
/// which on Flex (see [`crate::engine::route`]). `strategy` replaces the backend's own policy for
/// passes on the resolved backend; documents Flex scores use Flex's policy.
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
) -> Vec<Result<Scored, Error>> {
    #[cfg(accelerated)]
    if resolved.backend.is_accelerated() {
        return infer_routed(texts, resolved, strategy, cpu_fallback, warmup);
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

/// Documents Flex scores between checks on a preparing device: few enough that a device ready
/// mid-call soon takes the rest, enough to keep Flex's threads busy between checks.
#[cfg(accelerated)]
const WARMUP_SLICE: usize = 64;

/// Documents Flex times before the process has a rate to predict from: few, so that a large call
/// decides early whether to start the device.
#[cfg(accelerated)]
const FIRST_SLICE: usize = 16;

/// Score `texts` on an accelerated build, routing the call slice by slice.
///
/// [`WarmupPolicy::WaitForDevice`] prepares the device first. Otherwise documents score on Flex
/// until the device is ready, and this call starts it when [`crate::engine::worth_starting`]; it
/// then waits for that preparation before returning, so no preparing thread outlives a call.
#[cfg(accelerated)]
fn infer_routed(
    texts: &[&str],
    resolved: &Resolved,
    strategy: Option<Strategy>,
    cpu_fallback: CpuFallback,
    warmup: WarmupPolicy,
) -> Vec<Result<Scored, Error>> {
    use crate::engine::{self, Route};

    if warmup == WarmupPolicy::WaitForDevice {
        return match engine::wait_for_device(resolved) {
            Ok(()) => infer_on(texts, resolved, strategy, cpu_fallback),
            Err(error) => texts.iter().map(|_| Err(error.clone())).collect(),
        };
    }
    let _ = crate::model::flex_model();
    let flex = Resolved::flex();
    let mut results = Vec::with_capacity(texts.len());
    std::thread::scope(|scope| {
        let mut preparing = if resolved.explicit {
            engine::start(scope, resolved)
        } else {
            None
        };
        let mut rest = texts;
        while !rest.is_empty() {
            // Polled with what is left: a tail below the device's minimum stays on Flex.
            let route = engine::poll(resolved, cpu_fallback, rest.len());
            let take = match route {
                Ok(Route::Cold) => match engine::worth_starting(resolved.backend, bytes(rest)) {
                    None => FIRST_SLICE,
                    Some(false) => rest.len(),
                    Some(true) => {
                        preparing = preparing.or_else(|| engine::start(scope, resolved));
                        continue;
                    }
                },
                Ok(Route::Preparing) => WARMUP_SLICE,
                Ok(Route::Device | Route::Flex) | Err(_) => rest.len(),
            };
            let (now, later) = rest.split_at(take.min(rest.len()));
            match route {
                Ok(Route::Device) => {
                    results.extend(infer_on(now, resolved, strategy, cpu_fallback));
                }
                Ok(Route::Flex | Route::Preparing | Route::Cold) => {
                    let started = std::time::Instant::now();
                    results.extend(infer_on(now, &flex, None, cpu_fallback));
                    engine::record_flex(bytes(now), started.elapsed());
                }
                Err(ref error) => results.extend(now.iter().map(|_| Err(error.clone()))),
            }
            rest = later;
        }
        if let Some(handle) = preparing {
            // A failed or panicked preparation records itself in the engine state.
            let _ = handle.join();
        }
    });
    results
}

#[cfg(accelerated)]
fn bytes(texts: &[&str]) -> usize {
    texts.iter().map(|text| text.len()).sum()
}

/// Fallback report for `backend`, or `None` when it is Flex or has never failed.
#[cfg(accelerated)]
pub(crate) fn fallback_report(backend: Backend) -> Option<crate::FallbackReport> {
    forward::fallback_report(backend)
}
