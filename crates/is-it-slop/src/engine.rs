//! Accelerator preparation and per-call routing.
//!
//! A device takes hundreds of milliseconds to load the model and compile its first kernels, while
//! Flex is ready in tens of milliseconds, and a warm device scores several times faster than Flex.
//! So [`Backend::Auto`] starts a call on Flex and moves the documents Flex has not started to the
//! device once the Flex time it predicts reaches what preparing costs (see [`route`] and
//! [`Switch`]). Preparation runs inside the call that needs it, never on a thread that outlives
//! the call, so a process never exits while one is inside the driver. The prepared device is
//! process-wide: later calls use it at once.

use std::{
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use burn::tensor::Device;

use crate::{
    Backend, CpuFallback, Error,
    pipeline::{ForwardError, cpu_route_limit},
    resolved::Resolved,
};

/// Why accelerator preparation failed.
#[derive(Debug, thiserror::Error)]
pub(crate) enum InitError {
    /// Loading the embedded weights onto the accelerator failed.
    #[error("loading the model on the accelerator failed: {0}")]
    Load(#[from] is_it_slop_model::ConvLexLoadError),
    /// Preparing the default pass shape failed while reading model outputs.
    #[error("preparing the accelerator failed: {0}")]
    Forward(#[from] ForwardError),
    /// Preparation panicked before reporting a result.
    #[error("preparing the accelerator panicked")]
    Panicked,
}

#[derive(Debug)]
enum State {
    Idle,
    Running,
    Ready,
    Failed(Arc<InitError>),
}

struct BackendState {
    state: Mutex<State>,
    ready: Condvar,
}

impl BackendState {
    const fn new() -> Self {
        Self {
            state: Mutex::new(State::Idle),
            ready: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .expect("accelerator preparation lock poisoned")
    }

    /// Record the outcome of a preparation and wake its waiters.
    fn finish(&self, result: Result<(), InitError>) {
        *self.lock() = match result {
            Ok(()) => State::Ready,
            Err(error) => State::Failed(Arc::new(error)),
        };
        self.ready.notify_all();
    }

    /// Prepare `backend` on this thread; the caller has moved the state to `Running`.
    fn prepare(&self, backend: Backend, device: &Device) {
        let mut guard = InitGuard {
            backend: self,
            completed: false,
        };
        let result = crate::model::try_model_for(backend)
            .map_err(InitError::from)
            .and_then(|model| {
                crate::pipeline::prewarm(backend, device, model).map_err(InitError::from)
            });
        guard.completed = true;
        self.finish(result);
    }
}

static CUDA: BackendState = BackendState::new();
static ROCM: BackendState = BackendState::new();
static METAL: BackendState = BackendState::new();
static WGPU: BackendState = BackendState::new();
static VULKAN: BackendState = BackendState::new();

const fn state_for(backend: Backend) -> &'static BackendState {
    match backend {
        Backend::Cuda => &CUDA,
        Backend::Rocm => &ROCM,
        Backend::Metal => &METAL,
        Backend::Wgpu => &WGPU,
        Backend::Vulkan => &VULKAN,
        Backend::Auto | Backend::Flex => panic!("only accelerators are prepared"),
    }
}

/// Marks a preparation as failed if it panics, without catching the panic.
struct InitGuard<'a> {
    backend: &'a BackendState,
    completed: bool,
}

impl Drop for InitGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.backend.finish(Err(InitError::Panicked));
        }
    }
}

/// The public error for an accelerator that failed to prepare.
fn init_error(backend: Backend, error: &InitError) -> Error {
    Error::DeviceInit {
        backend,
        message: error.to_string(),
    }
}

/// Block until the accelerator `resolved` names is ready, preparing it on this thread unless
/// another thread already is.
pub(crate) fn wait_for_device(resolved: &Resolved) -> Result<(), Error> {
    let backend = resolved.backend;
    let state = state_for(backend);
    let mut current = state.lock();
    loop {
        match &*current {
            State::Ready => return Ok(()),
            State::Failed(error) => return Err(init_error(backend, error)),
            State::Running => {
                current = state
                    .ready
                    .wait(current)
                    .expect("accelerator preparation lock poisoned");
            }
            State::Idle => {
                *current = State::Running;
                drop(current);
                state.prepare(backend, &resolved.device);
                current = state.lock();
            }
        }
    }
}

/// Where a call's documents go on an accelerated build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    /// Score them on the device.
    Device,
    /// Score them on Flex.
    Flex,
    /// Score them on Flex through a [`Switch`], which moves the documents not yet started to the
    /// device once preparing it pays off.
    FlexFirst,
}

/// Where `texts`, a call's documents, go; preparing the device on this thread when it is chosen.
///
/// A named device is always prepared and scores every call. [`Backend::Auto`] uses a device that
/// is ready (calls under [`cpu_route_limit`] stay on Flex), prepares it first when the Flex time
/// it predicts for the call already reaches [`start_budget`], and otherwise starts on Flex. An
/// automatic selection whose device failed to prepare scores on Flex (with
/// [`CpuFallback::Enabled`]); a named device, or [`CpuFallback::Disabled`], reports
/// [`Error::DeviceInit`].
pub(crate) fn route(
    resolved: &Resolved,
    cpu_fallback: CpuFallback,
    texts: &[&str],
) -> Result<Route, Error> {
    let backend = resolved.backend;
    let on_device = || {
        if texts.len() >= cpu_route_limit(backend) {
            Route::Device
        } else {
            Route::Flex
        }
    };
    let fall_back = |error: Error| {
        if !resolved.explicit && cpu_fallback == CpuFallback::Enabled {
            Ok(Route::Flex)
        } else {
            Err(error)
        }
    };
    if resolved.explicit {
        return wait_for_device(resolved).map(|()| Route::Device);
    }
    let ready = match &*state_for(backend).lock() {
        State::Ready => true,
        State::Failed(error) => return fall_back(init_error(backend, error)),
        State::Idle | State::Running => false,
    };
    if ready {
        return Ok(on_device());
    }
    if flex_record().worth_starting(backend, Duration::ZERO, bytes(texts)) {
        return wait_for_device(resolved).map_or_else(fall_back, |()| Ok(on_device()));
    }
    Ok(Route::FlexFirst)
}

/// Flex scoring time past which preparing `backend` pays off: about its warm-up time plus the
/// kernels its first real passes compile. From the whole-process crossover between Flex and
/// waiting for the device in `docs/benchmarks.md` ("Choosing Flex or the device").
const fn start_budget(backend: Backend) -> Duration {
    match backend {
        Backend::Cuda | Backend::Rocm => Duration::from_millis(2500),
        Backend::Metal | Backend::Vulkan => Duration::from_millis(1200),
        Backend::Wgpu => Duration::from_millis(600),
        Backend::Auto | Backend::Flex => Duration::ZERO,
    }
}

/// Documents Flex must have scored in this process before its rate predicts anything.
const TIMED_DOCS: u64 = 32;

/// Flex scoring this process has done on accelerated builds while its device was not ready:
/// wall time spent, per-document time summed over threads, and the documents and bytes behind it.
static FLEX_SPENT: AtomicU64 = AtomicU64::new(0);
static FLEX_WORK: AtomicU64 = AtomicU64::new(0);
static FLEX_DOCS: AtomicU64 = AtomicU64::new(0);
static FLEX_BYTES: AtomicU64 = AtomicU64::new(0);

/// A snapshot of the Flex record.
#[derive(Debug, Clone, Copy)]
struct FlexRecord {
    spent: Duration,
    work: Duration,
    docs: u64,
    bytes: u64,
}

fn flex_record() -> FlexRecord {
    FlexRecord {
        spent: Duration::from_nanos(FLEX_SPENT.load(Ordering::Relaxed)),
        work: Duration::from_nanos(FLEX_WORK.load(Ordering::Relaxed)),
        docs: FLEX_DOCS.load(Ordering::Relaxed),
        bytes: FLEX_BYTES.load(Ordering::Relaxed),
    }
}

impl FlexRecord {
    /// Whether preparing `backend` pays off: the Flex time spent, plus `elapsed` of the current
    /// call, plus what Flex would take for `remaining` bytes, reaches [`start_budget`]. One large
    /// call prepares the device at once; small calls do once their Flex time adds up. The rate is
    /// per-document time spread over Flex's threads: a few documents wait on the longest one, so
    /// their wall time overstates what more text costs. False until [`TIMED_DOCS`] are timed:
    /// documents are capped at `MAX_CHUNKS_PER_DOCUMENT` chunks, so a call of fewer documents
    /// takes about one long document's time on Flex.
    fn worth_starting(self, backend: Backend, elapsed: Duration, remaining: u64) -> bool {
        if self.docs < TIMED_DOCS || self.bytes == 0 {
            return false;
        }
        let predicted =
            self.work.as_nanos() * u128::from(remaining) / u128::from(self.bytes) / flex_threads();
        (self.spent + elapsed).as_nanos() + predicted >= start_budget(backend).as_nanos()
    }
}

/// The threads Flex scores documents on.
fn flex_threads() -> u128 {
    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    threads as u128
}

/// The bytes of text in `texts`, the unit Flex time is predicted in.
fn bytes(texts: &[&str]) -> u64 {
    texts.iter().map(|text| text.len() as u64).sum()
}

fn nanos(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

/// One call's move from Flex to the device: Flex workers [`claim`](Self::claim) each document
/// before scoring it and report it [`scored`](Self::scored); once preparing the device pays off,
/// the worker that notices closes the call to Flex and prepares the device, while documents
/// already started finish on Flex. The caller scores the unclaimed documents on the device.
pub(crate) struct Switch<'call> {
    resolved: &'call Resolved,
    started: Instant,
    /// The documents not yet claimed, and their bytes.
    unclaimed_docs: AtomicUsize,
    unclaimed_bytes: AtomicU64,
    closed: AtomicBool,
    prepared: OnceLock<Result<(), Error>>,
}

impl<'call> Switch<'call> {
    pub(crate) fn new(resolved: &'call Resolved, texts: &[&str]) -> Self {
        Self {
            resolved,
            started: Instant::now(),
            unclaimed_docs: AtomicUsize::new(texts.len()),
            unclaimed_bytes: AtomicU64::new(bytes(texts)),
            closed: AtomicBool::new(false),
            prepared: OnceLock::new(),
        }
    }

    /// Whether Flex should score `text`: false once the call has moved to the device.
    pub(crate) fn claim(&self, text: &str) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return false;
        }
        self.unclaimed_docs.fetch_sub(1, Ordering::AcqRel);
        self.unclaimed_bytes
            .fetch_sub(text.len() as u64, Ordering::Relaxed);
        true
    }

    /// Record that Flex scored `text` in `took`, and move the rest of the call to the device if
    /// that now pays off.
    pub(crate) fn scored(&self, text: &str, took: Duration) {
        FLEX_WORK.fetch_add(nanos(took), Ordering::Relaxed);
        FLEX_DOCS.fetch_add(1, Ordering::Relaxed);
        FLEX_BYTES.fetch_add(text.len() as u64, Ordering::Relaxed);
        if self.closed.load(Ordering::Acquire) || self.unclaimed_docs.load(Ordering::Acquire) == 0 {
            return;
        }
        let worth_it = flex_record().worth_starting(
            self.resolved.backend,
            self.started.elapsed(),
            self.unclaimed_bytes.load(Ordering::Relaxed),
        );
        if !worth_it
            || self
                .closed
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return;
        }
        // Workers may have claimed the last documents between the check above and the close.
        if self.unclaimed_docs.load(Ordering::Acquire) > 0 {
            self.prepared.get_or_init(|| wait_for_device(self.resolved));
        }
    }

    /// End the Flex part of the call: `None` if Flex scored every document, else whether the
    /// device was prepared for the documents Flex left.
    pub(crate) fn finish(self) -> Option<Result<(), Error>> {
        let prepared = self.prepared.into_inner();
        if prepared.is_none() {
            FLEX_SPENT.fetch_add(nanos(self.started.elapsed()), Ordering::Relaxed);
        }
        prepared
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record of `docs` documents and 1,000 bytes that took `work_ms` of thread time in all, and
    /// `spent_ms` of wall time.
    fn record(docs: u64, work_ms: u64, spent_ms: u64) -> FlexRecord {
        let threads = u64::try_from(flex_threads()).expect("thread count fits");
        FlexRecord {
            spent: Duration::from_millis(spent_ms),
            work: Duration::from_millis(work_ms * threads),
            docs,
            bytes: 1_000,
        }
    }

    #[test]
    fn no_prediction_until_enough_documents_are_timed() {
        let record = record(TIMED_DOCS - 1, 1_000, 10_000);
        assert!(!record.worth_starting(Backend::Wgpu, Duration::ZERO, 1_000_000));
    }

    #[test]
    fn starts_once_spent_plus_predicted_reaches_the_budget() {
        // 1 ms of Flex time per byte on all threads, wgpu budget 600 ms.
        let record = record(TIMED_DOCS, 1_000, 0);
        assert!(!record.worth_starting(Backend::Wgpu, Duration::ZERO, 500));
        assert!(record.worth_starting(Backend::Wgpu, Duration::ZERO, 600));
        assert!(record.worth_starting(Backend::Wgpu, Duration::from_millis(100), 500));
        assert!(!record.worth_starting(Backend::Cuda, Duration::ZERO, 600));
        assert!(record.worth_starting(Backend::Cuda, Duration::ZERO, 2_500));
    }

    #[test]
    fn time_spent_on_earlier_calls_counts() {
        let record = record(TIMED_DOCS, 1_000, 550);
        assert!(record.worth_starting(Backend::Wgpu, Duration::ZERO, 50));
    }

    #[test]
    fn failed_model_load_records_device_init_error() {
        let state = BackendState::new();
        let error = InitError::Load(is_it_slop_model::ConvLexLoadError::Missing(vec![
            "weights".to_owned(),
        ]));
        state.finish(Err(error));
        let guard = state.lock();
        let State::Failed(recorded) = &*guard else {
            panic!("expected State::Failed");
        };
        let recorded = Arc::clone(recorded);
        drop(guard);
        let err = init_error(Backend::Wgpu, &recorded);
        assert!(matches!(
            err,
            Error::DeviceInit {
                backend: Backend::Wgpu,
                ..
            }
        ));
        assert!(
            err.to_string()
                .contains("loading the model on the accelerator failed")
        );
    }
}
