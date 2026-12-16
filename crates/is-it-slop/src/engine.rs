//! Background accelerator preparation and warm-up routing.
//!
//! A device takes hundreds of milliseconds to load the model and compile its first kernels, while
//! Flex is ready in tens of milliseconds. Rather than stall a short run, the first large call (or
//! an explicit accelerator request) prepares the CPU model synchronously, starts accelerator
//! preparation on its own thread, and (with
//! [`WarmupPolicy::AllowCpu`](crate::WarmupPolicy::AllowCpu)) scores on Flex until the device is
//! ready, checking between slices of a call so the device takes over the rest of a long call.
//! [`WarmupPolicy::WaitForDevice`] blocks on readiness instead.
//!
//! Preparing threads run detached, and the process joins them at exit (see [`join_at_exit`]) so
//! the driver is never torn down underneath an active thread.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

use burn::tensor::Device;

use crate::{
    Backend, CpuFallback, Error, WarmupPolicy,
    pipeline::{ForwardError, cpu_route_limit},
    resolved::Resolved,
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
    join_at_exit(ExitJoin::AfterDriver);
    crate::pipeline::prewarm(backend, device, model).map_err(InitError::from)
}

/// Start preparing `backend` once, and return immediately.
fn start(backend: Backend, device: &Device) -> &'static BackendState {
    let state = state_for(backend).expect("accelerators have engine state");
    let mut init = state.lock();
    if matches!(init.state, State::Idle) {
        init.state = State::Running;
        join_at_exit(ExitJoin::BeforeDriver);
        let device = device.clone();
        let spawned = thread::Builder::new()
            .name(format!("{}-warmup", backend.as_str()))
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
fn wait_ready(backend: Backend, device: &Device) -> Result<(), Arc<InitError>> {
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

/// The public error for an accelerator that failed to prepare.
fn init_error(backend: Backend, error: &InitError) -> Error {
    Error::DeviceInit {
        backend,
        message: error.to_string(),
    }
}

/// Block until the accelerator `resolved` names is ready.
pub(crate) fn wait_for_device(resolved: &Resolved) -> Result<(), Error> {
    wait_ready(resolved.backend, &resolved.device)
        .map_err(|error| init_error(resolved.backend, &error))
}

/// Where the documents of a call go on an accelerated build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    /// The device is ready: score the rest of the call there.
    Device,
    /// The device is preparing: score a slice on Flex, then [`poll`] again.
    FlexWhileWarming,
    /// Score the rest of the call on Flex: too few documents to start or use the device, or it
    /// failed and this call may fall back.
    Flex,
}

/// Where a call of `documents` documents starts, starting the device when the call warrants it.
///
/// With [`WarmupPolicy::AllowCpu`], documents score on Flex while the device is preparing, and an
/// automatic selection keeps using Flex if preparation fails. An explicitly requested device
/// reports [`Error::DeviceInit`], as does [`WarmupPolicy::WaitForDevice`] and
/// [`CpuFallback::Disabled`].
pub(crate) fn route(
    resolved: &Resolved,
    cpu_fallback: CpuFallback,
    policy: WarmupPolicy,
    documents: usize,
) -> Result<Route, Error> {
    if policy == WarmupPolicy::WaitForDevice {
        wait_for_device(resolved)?;
        return Ok(Route::Device);
    }
    let state = state_for(resolved.backend).expect("accelerators have engine state");
    let call = state.calls.fetch_add(1, Ordering::Relaxed);
    if !(resolved.explicit || documents >= GPU_START_BATCH || call > 0) {
        return Ok(Route::Flex);
    }
    start(resolved.backend, &resolved.device);
    poll(resolved, cpu_fallback, documents)
}

/// Where the next `documents` documents of a call go, once [`route`] has started the device.
pub(crate) fn poll(
    resolved: &Resolved,
    cpu_fallback: CpuFallback,
    documents: usize,
) -> Result<Route, Error> {
    let backend = resolved.backend;
    let state = state_for(backend).expect("accelerators have engine state");
    let init = state.lock();
    match &init.state {
        State::Ready if documents >= cpu_route_limit(backend) => Ok(Route::Device),
        State::Ready => Ok(Route::Flex),
        State::Failed(_) if !resolved.explicit && cpu_fallback == CpuFallback::Enabled => {
            Ok(Route::Flex)
        }
        State::Failed(error) => Err(init_error(backend, error)),
        State::Idle | State::Running => Ok(Route::FlexWhileWarming),
    }
}

/// Join any preparing threads.
pub(crate) fn join_all() {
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

/// When an exit handler that joins the preparing threads is registered, relative to the driver.
#[derive(Debug, Clone, Copy)]
enum ExitJoin {
    /// Before the preparing thread first touches the driver: covers an exit while it loads.
    BeforeDriver,
    /// Once the driver is loaded: runs before the driver's own teardown, so exiting never tears
    /// the driver down under a thread still compiling kernels.
    AfterDriver,
}

/// Join preparing threads when the process exits, once per [`ExitJoin`] point. Rust has no exit
/// hook of its own, so this registers with the C runtime's `atexit`, which runs handlers in
/// reverse order of registration, interleaved with the teardown GPU drivers register the same way.
fn join_at_exit(point: ExitJoin) {
    extern "C" fn join() {
        join_all();
    }
    static BEFORE_DRIVER: std::sync::Once = std::sync::Once::new();
    static AFTER_DRIVER: std::sync::Once = std::sync::Once::new();
    let once = match point {
        ExitJoin::BeforeDriver => &BEFORE_DRIVER,
        ExitJoin::AfterDriver => &AFTER_DRIVER,
    };
    once.call_once(|| {
        // SAFETY: `atexit` only stores the pointer; `join` is a plain function that lives for the
        // whole process.
        let _ = unsafe { libc::atexit(join) };
    });
}
