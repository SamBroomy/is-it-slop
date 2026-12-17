//! Accelerator preparation and per-call routing.
//!
//! A device takes hundreds of milliseconds to load the model and compile its first kernels, while
//! Flex is ready in tens of milliseconds, and a warm device scores several times faster than Flex.
//! So each call of [`Backend::Auto`] picks one: Flex while the Flex time it predicts is less than
//! preparing would cost, otherwise the device, prepared on the calling thread first (see
//! [`route`]). Preparation never runs on a thread of its own, so a process never exits while one
//! is inside the driver. The prepared device is process-wide: later calls use it at once.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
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
        self.state.lock().expect("accelerator warmup lock poisoned")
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
        let guard = InitGuard {
            backend: self,
            completed: false,
        };
        let model = crate::model::model_for(backend);
        let result = crate::pipeline::prewarm(backend, device, model).map_err(InitError::from);
        let mut guard = guard;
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
        Backend::Auto | Backend::Flex => panic!("only accelerators have warm-up state"),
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
                    .expect("accelerator warmup lock poisoned");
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
    /// Flex has never been timed in this process: score the first [`RATE_SLICE`] documents on
    /// Flex to time it, then route the rest.
    Sample,
}

/// Documents Flex scores to time itself when the process has no rate yet: enough to use Flex's
/// threads, so the rate is close to what a larger call sees.
pub(crate) const RATE_SLICE: usize = 64;

/// Where `texts`, the rest of a call, go; preparing the device on this thread when it is chosen.
///
/// A named device is always prepared and used. [`Backend::Auto`] uses a device that is ready, and
/// otherwise prepares it once [`worth_starting`]: until then the call scores on Flex. An automatic
/// selection whose device fails to prepare scores on Flex (with [`CpuFallback::Enabled`]); a named
/// device, or [`CpuFallback::Disabled`], reports [`Error::DeviceInit`].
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
        return wait_for_device(resolved).map(|()| on_device());
    }
    let ready = match &*state_for(backend).lock() {
        State::Ready => true,
        State::Failed(error) => return fall_back(init_error(backend, error)),
        State::Idle | State::Running => false,
    };
    if ready {
        return Ok(on_device());
    }
    match worth_starting(backend, texts) {
        None => Ok(Route::Sample),
        Some(false) => Ok(Route::Flex),
        Some(true) => wait_for_device(resolved).map_or_else(fall_back, |()| Ok(on_device())),
    }
}

/// Flex scoring time past which preparing `backend` pays off: about its warm-up time plus the
/// kernels its first real passes compile. From the whole-process crossover between Flex and
/// waiting for the device in `docs/benchmarks.md` ("Choosing Flex or the device").
const fn start_budget(backend: Backend) -> Duration {
    match backend {
        Backend::Cuda | Backend::Rocm => Duration::from_millis(2500),
        Backend::Vulkan => Duration::from_millis(1200),
        Backend::Wgpu | Backend::Metal => Duration::from_millis(600),
        Backend::Auto | Backend::Flex => Duration::ZERO,
    }
}

/// Flex scoring this process has timed on accelerated builds: elapsed time, the work behind it,
/// and the text it scored.
static FLEX_SPENT: AtomicU64 = AtomicU64::new(0);
static FLEX_WORK: AtomicU64 = AtomicU64::new(0);
static FLEX_BYTES: AtomicU64 = AtomicU64::new(0);

/// One timed run of Flex.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlexTiming {
    /// Bytes of text scored.
    pub(crate) bytes: usize,
    /// Wall-clock time the run took.
    pub(crate) elapsed: Duration,
    /// Forward-pass time summed over Flex's threads, divided by their number: what the run would
    /// take with every thread busy. A small run waits on its longest document, so its elapsed
    /// time overstates what more text costs.
    pub(crate) work: Duration,
}

impl FlexTiming {
    /// Add this run to the process's Flex record.
    pub(crate) fn record(self) {
        let nanos = |time: Duration| u64::try_from(time.as_nanos()).unwrap_or(u64::MAX);
        FLEX_SPENT.fetch_add(nanos(self.elapsed), Ordering::Relaxed);
        FLEX_WORK.fetch_add(nanos(self.work), Ordering::Relaxed);
        FLEX_BYTES.fetch_add(self.bytes as u64, Ordering::Relaxed);
    }
}

/// The bytes of text in `texts`, the unit Flex time is predicted in.
pub(crate) fn bytes(texts: &[&str]) -> usize {
    texts.iter().map(|text| text.len()).sum()
}

/// Whether preparing `backend` is worth it for `texts`: the Flex time this process has spent plus
/// the time Flex would take for `texts` reaches [`start_budget`]. One large call prepares the
/// device at once; a process making small calls prepares it once their Flex time adds up to what
/// preparing costs. `None` until Flex has been timed.
fn worth_starting(backend: Backend, texts: &[&str]) -> Option<bool> {
    let spent = FLEX_SPENT.load(Ordering::Relaxed);
    let work = FLEX_WORK.load(Ordering::Relaxed);
    let scored = FLEX_BYTES.load(Ordering::Relaxed);
    if scored == 0 {
        return None;
    }
    let predicted = u128::from(work) * bytes(texts) as u128 / u128::from(scored);
    Some(u128::from(spent) + predicted >= start_budget(backend).as_nanos())
}
