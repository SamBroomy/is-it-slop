//! Accelerator preparation and warm-up routing.
//!
//! A device takes hundreds of milliseconds to load the model and compile its first kernels, while
//! Flex is ready in tens of milliseconds. [`WarmupPolicy::WaitForDevice`](crate::WarmupPolicy::WaitForDevice) (and
//! [`crate::Detector::warm_up`]) prepares the device on the calling thread. Under
//! [`WarmupPolicy::AllowCpu`](crate::WarmupPolicy::AllowCpu), a call scores on Flex and starts
//! preparing the device once the Flex time it predicts is worth it (see [`worth_starting`]); the
//! preparing thread is scoped to that call, which scores on Flex meanwhile and moves the rest of
//! its documents to the device once it is ready. No preparing thread outlives the call that started
//! it, so a process never exits while one is inside the driver. The prepared device is
//! process-wide: later calls use it at once.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, Scope, ScopedJoinHandle},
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
    /// The preparing thread could not be spawned.
    #[error("spawning the {backend} preparing thread failed: {source}")]
    Spawn {
        /// The accelerator being prepared.
        backend: Backend,
        /// Why the OS refused the thread.
        #[source]
        source: std::io::Error,
    },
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

/// Start preparing `resolved`'s accelerator on a thread scoped to the current call, unless it is
/// already started. The caller joins the returned handle before the call returns.
pub(crate) fn start<'scope>(
    scope: &'scope Scope<'scope, '_>,
    resolved: &Resolved,
) -> Option<ScopedJoinHandle<'scope, ()>> {
    let backend = resolved.backend;
    let state = state_for(backend);
    let mut current = state.lock();
    if !matches!(*current, State::Idle) {
        return None;
    }
    *current = State::Running;
    drop(current);
    let device = resolved.device.clone();
    let spawned = thread::Builder::new()
        .name(format!("{}-warmup", backend.as_str()))
        .spawn_scoped(scope, move || state.prepare(backend, &device));
    match spawned {
        Ok(handle) => Some(handle),
        Err(source) => {
            state.finish(Err(InitError::Spawn { backend, source }));
            None
        }
    }
}

/// Where the rest of a call goes on an accelerated build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    /// The device is ready: score the rest there.
    Device,
    /// Score the rest on Flex: too few documents for the device, or it failed and this call may
    /// fall back.
    Flex,
    /// The device is preparing: score a slice on Flex, then poll again.
    Preparing,
    /// Nobody has started the device: score on Flex, and start it if [`worth_starting`].
    Cold,
}

/// Where the next `documents` documents of a call go.
///
/// An automatic selection keeps using Flex if preparation fails (with [`CpuFallback::Enabled`]);
/// an explicitly requested device reports [`Error::DeviceInit`], as does
/// [`CpuFallback::Disabled`]. The warm-up policy is the caller's concern: this only reads the
/// state.
pub(crate) fn poll(
    resolved: &Resolved,
    cpu_fallback: CpuFallback,
    documents: usize,
) -> Result<Route, Error> {
    let backend = resolved.backend;
    match &*state_for(backend).lock() {
        State::Ready if documents >= cpu_route_limit(backend) => Ok(Route::Device),
        State::Ready => Ok(Route::Flex),
        State::Failed(_) if !resolved.explicit && cpu_fallback == CpuFallback::Enabled => {
            Ok(Route::Flex)
        }
        State::Failed(error) => Err(init_error(backend, error)),
        State::Running => Ok(Route::Preparing),
        State::Idle => Ok(Route::Cold),
    }
}

/// Flex time a process should spend before starting `backend`: the extra wall time starting it
/// cost a single call that then waited for it, measured in `docs/benchmarks.md` ("When a call
/// should start the device"). It covers CPU contention while the device prepares and, on CUDA,
/// kernels compiled for each new shape after the first.
const fn start_budget(backend: Backend) -> Duration {
    match backend {
        Backend::Cuda | Backend::Rocm => Duration::from_millis(3000),
        Backend::Vulkan => Duration::from_millis(2400),
        Backend::Wgpu | Backend::Metal => Duration::from_millis(1200),
        Backend::Auto | Backend::Flex => Duration::ZERO,
    }
}

/// Flex scoring this process has timed on accelerated builds, to predict the next.
static FLEX_NANOS: AtomicU64 = AtomicU64::new(0);
static FLEX_BYTES: AtomicU64 = AtomicU64::new(0);

/// Record that Flex scored `bytes` of text in `elapsed`.
pub(crate) fn record_flex(bytes: usize, elapsed: Duration) {
    let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    FLEX_NANOS.fetch_add(nanos, Ordering::Relaxed);
    FLEX_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Whether starting `backend` is worth it with `bytes` of text left in this call: the Flex time
/// spent so far plus the predicted Flex time for those bytes reaches [`start_budget`]. A process
/// that keeps scoring on Flex therefore starts the device once it has spent about what starting
/// costs. `None` until Flex has been timed once.
pub(crate) fn worth_starting(backend: Backend, bytes: usize) -> Option<bool> {
    let spent = FLEX_NANOS.load(Ordering::Relaxed);
    let scored = FLEX_BYTES.load(Ordering::Relaxed);
    if scored == 0 {
        return None;
    }
    let predicted = u128::from(spent) * bytes as u128 / u128::from(scored);
    Some(u128::from(spent) + predicted >= start_budget(backend).as_nanos())
}
