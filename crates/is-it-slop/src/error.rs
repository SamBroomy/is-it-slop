//! The error type of the crate.

use crate::Backend;

/// Result type for analysing text.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a detector could not be built or a text could not be analysed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The input text is empty or contains only whitespace.
    ///
    /// A non-blank input that reduces to nothing after cleaning (for example, `""`) is still
    /// scored with a single empty chunk and zero tokens rather than returning this error.
    #[error("input text is empty or only whitespace")]
    EmptyInput,
    /// The requested backend is not compiled into this build, or this host has no device for it.
    #[error(
        "backend `{backend}` is unavailable: {} (available backends: {})",
        if *.compiled { "no hardware GPU was found" } else { "not compiled into this build" },
        names(.available)
    )]
    BackendUnavailable {
        /// The backend that was asked for.
        backend: Backend,
        /// Whether this build includes the backend (so the host has no device for it).
        compiled: bool,
        /// What this build can run on this host, in preference order.
        available: Vec<Backend>,
    },
    /// The accelerator could not load the model or compile its first kernels.
    ///
    /// A failed preparation is not retried in this process: later calls for the same backend
    /// return this error again, and [`Backend::Auto`] keeps using Flex.
    #[error("the {backend} backend failed to initialize: {message}")]
    DeviceInit {
        /// The accelerator that failed.
        backend: Backend,
        /// The device's error.
        message: String,
    },
    /// A forward pass failed on the device, and [`CpuFallback::Disabled`](crate::CpuFallback)
    /// (or a failure on Flex itself) left no other device to score on.
    #[error("the {backend} backend failed: {message}")]
    Device {
        /// The backend that failed.
        backend: Backend,
        /// The device's error.
        message: String,
    },
}

fn names(backends: &[Backend]) -> String {
    backends
        .iter()
        .map(|backend| backend.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}
