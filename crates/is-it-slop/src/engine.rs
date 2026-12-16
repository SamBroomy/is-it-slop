//! Background accelerator preparation and warm-up routing.
//!
//! A device takes hundreds of milliseconds to load the model and compile its first kernels, while
//! Flex is ready in tens of milliseconds. Rather than stall a short run, the first large call (or
//! an explicit accelerator request) prepares the CPU model synchronously, starts accelerator
//! preparation on its own thread, and (with
//! [`WarmupPolicy::AllowCpu`](crate::WarmupPolicy::AllowCpu)) scores on Flex until the device is
//! ready. [`WarmupPolicy::WaitForDevice`] blocks on readiness instead.
//!
//! Preparing threads are joined when a detector drops so the driver is never torn down underneath
//! an active thread.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

use burn::tensor::Device;

use crate::{
    Backend, CpuFallback, WarmupPolicy,
    pipeline::{ForwardError, cpu_route_limit},
};

/// A first automatic call smaller than this stays on Flex without starting the device.
const GPU_START_BATCH: usize = 8;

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
    /// The preparing thread panicked before reporting a result.
    #[error("the preparing thread panicked")]
    Panicked,
}

#[derive(Debug)]
enum State {
    Idle,
    Running,
    Ready,
    Failed(Arc<InitError>),
}

#[derive(Debug)]
struct Init {
    state: State,
    handle: Option<JoinHandle<()>>,
}

struct BackendState {
    init: Mutex<Init>,
    ready: Condvar,
    calls: AtomicUsize,
}

impl BackendState {
    const fn new() -> Self {
        Self {
            init: Mutex::new(Init {
                state: State::Idle,
                handle: None,
            }),
            ready: Condvar::new(),
            calls: AtomicUsize::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Init> {
        self.init.lock().expect("accelerator warmup lock poisoned")
    }
}

static CUDA: BackendState = BackendState::new();
static ROCM: BackendState = BackendState::new();
static METAL: BackendState = BackendState::new();
static WGPU: BackendState = BackendState::new();
static VULKAN: BackendState = BackendState::new();
static STATES: [&BackendState; 5] = [&CUDA, &ROCM, &METAL, &WGPU, &VULKAN];

const fn state_for(backend: Backend) -> Option<&'static BackendState> {
    match backend {
        Backend::Cuda => Some(&CUDA),
        Backend::Rocm => Some(&ROCM),
        Backend::Metal => Some(&METAL),
        Backend::Wgpu => Some(&WGPU),
        Backend::Vulkan => Some(&VULKAN),
        Backend::Auto | Backend::Flex => None,
    }
}

/// Marks an initialization run as failed if the preparing thread panics; no panic catching.
struct InitGuard {
    backend: &'static BackendState,
    completed: bool,
}

impl Drop for InitGuard {
    fn drop(&mut self) {
        if !self.completed {
            let mut init = self.backend.lock();
            init.state = State::Failed(Arc::new(InitError::Panicked));
            drop(init);
            self.backend.ready.notify_all();
        }
    }
}

fn finish(backend: &'static BackendState, result: Result<(), InitError>) {
    let mut init = backend.lock();
    init.state = match result {
        Ok(()) => State::Ready,
        Err(error) => State::Failed(Arc::new(error)),
    };
    drop(init);
    backend.ready.notify_all();
}

fn initialize(backend: Backend, device: &Device) -> Result<(), InitError> {
    let model = crate::model::model_for(backend);
    crate::pipeline::prewarm(backend, device, model).map_err(InitError::from)
}

/// Start preparing `backend` once, and return immediately.
fn start(backend: Backend, device: &Device) -> &'static BackendState {
    let state = state_for(backend).expect("accelerators have engine state");
    let mut init = state.lock();
    if matches!(init.state, State::Idle) {
        init.state = State::Running;
        let device = device.clone();
        let spawned = thread::Builder::new()
            .name(format!("{}-warmup", backend.name()))
            .spawn(move || {
                let state = state_for(backend).expect("accelerator has engine state");
                let guard = InitGuard {
                    backend: state,
                    completed: false,
                };
                let result = initialize(backend, &device);
                let mut guard = guard;
                guard.completed = true;
                finish(state, result);
            });
        match spawned {
            Ok(handle) => init.handle = Some(handle),
            Err(error) => {
                init.state = State::Failed(Arc::new(InitError::Spawn {
                    backend,
                    source: error,
                }));
                drop(init);
                state.ready.notify_all();
            }
        }
    }
    state
}

/// Block until `backend` is ready, or return the initialization error.
pub(crate) fn wait_ready(backend: Backend, device: &Device) -> Result<(), Arc<InitError>> {
    let state = start(backend, device);
    let mut init = state.lock();
    loop {
        match &init.state {
            State::Ready => return Ok(()),
            State::Failed(error) => return Err(Arc::clone(error)),
            State::Idle | State::Running => {
                init = state
                    .ready
                    .wait(init)
                    .expect("accelerator warmup lock poisoned");
            }
        }
    }
}

/// Whether this call should run on the device for `backend`.
///
/// With [`WarmupPolicy::AllowCpu`], a call scores on Flex while the device is still preparing, and
/// an automatic selection keeps using Flex if preparation fails. An explicitly requested device
/// fails loudly, as does [`WarmupPolicy::WaitForDevice`].
pub(crate) fn route(
    backend: Backend,
    device: &Device,
    requested: Backend,
    cpu_fallback: CpuFallback,
    policy: WarmupPolicy,
    documents: usize,
) -> Result<bool, Arc<InitError>> {
    if policy == WarmupPolicy::WaitForDevice {
        wait_ready(backend, device)?;
        return Ok(true);
    }
    let state = state_for(backend).expect("accelerators have engine state");
    let call = state.calls.fetch_add(1, Ordering::Relaxed);
    let start_now = requested != Backend::Auto || documents >= GPU_START_BATCH || call > 0;
    if !start_now {
        return Ok(false);
    }
    let state = start(backend, device);
    let init = state.lock();
    match &init.state {
        State::Ready => Ok(documents >= cpu_route_limit(backend)),
        State::Failed(error) => {
            if requested == Backend::Auto && cpu_fallback == CpuFallback::Enabled {
                Ok(false)
            } else {
                Err(Arc::clone(error))
            }
        }
        State::Idle | State::Running => Ok(false),
    }
}

/// Join any preparing threads so they are not torn down with the process or driver.
fn join_all() {
    for state in STATES {
        let handle = {
            let mut init = state.lock();
            init.handle.take()
        };
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

/// Dropping a detector lets in-progress accelerator preparation finish first.
#[derive(Debug, Clone, Default)]
pub(crate) struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        join_all();
    }
}
