//! The backend tests and benches run on. The library reads no environment, so `IS_IT_SLOP_BACKEND`
//! is read here, which lets the `just inference::test-*` and `bench-*` recipes pick the backend.

use is_it_slop::{Backend, Detector};

/// The backend `IS_IT_SLOP_BACKEND` names, or `auto` when it is unset.
pub(crate) fn backend() -> Backend {
    Backend::from_env()
        .expect("IS_IT_SLOP_BACKEND names a backend")
        .unwrap_or_default()
}

/// A detector on [`backend`].
pub(crate) fn detector() -> Detector {
    Detector::new()
        .with_backend(backend())
        .expect("the selected backend is available")
}

/// The concrete backend under test: [`backend`], or for `auto` the one it prefers on this host.
pub(crate) fn concrete_backend() -> Backend {
    match backend() {
        Backend::Auto => is_it_slop::available_backends()[0],
        backend => backend,
    }
}
