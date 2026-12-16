//! Runtime inference-backend selection.
//!
//! A build may compile several Burn backends; the backend actually used is chosen at run time
//! from the requested [`Backend`], availability, and `IS_IT_SLOP_BACKEND`.

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "metal",
    feature = "wgpu",
    feature = "vulkan"
))]
use std::sync::LazyLock;
use std::{fmt, str::FromStr};

use burn::tensor::Device;
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "metal",
    feature = "wgpu",
    feature = "vulkan"
))]
use burn::tensor::DeviceType;

/// An inference backend, either an explicit choice or automatic selection.
///
/// The variants are always present; a build only enables the matching backend when its cargo
/// feature is compiled in. Use [`available_backends`] to see which ones this build can actually
/// run on this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Backend {
    /// Pick the first available accelerator, or [`Backend::Flex`] if none is available.
    #[default]
    Auto,
    /// Burn's pure-Rust CPU backend.
    Flex,
    /// NVIDIA CUDA.
    Cuda,
    /// AMD `ROCm`.
    Rocm,
    /// Apple Metal.
    Metal,
    /// wgpu's automatic graphics-API choice (Vulkan, Metal, or DX12 as available).
    Wgpu,
    /// wgpu pinned to Vulkan. Experimental: keep out of automatic selection until teardown is
    /// stable.
    Vulkan,
}

impl Backend {
    /// The lowercase name used by the CLI, environment variable, and language bindings.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Flex => "flex",
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::Wgpu => "wgpu",
            Self::Vulkan => "vulkan",
        }
    }

    /// Whether this backend runs on an accelerator rather than on the CPU.
    #[must_use]
    #[cfg(accelerated)]
    pub(crate) const fn is_accelerated(self) -> bool {
        matches!(
            self,
            Self::Cuda | Self::Rocm | Self::Metal | Self::Wgpu | Self::Vulkan
        )
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Backend {
    type Err = BackendParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let backend = match value.trim() {
            name if name.eq_ignore_ascii_case("auto") => Self::Auto,
            name if name.eq_ignore_ascii_case("flex") => Self::Flex,
            name if name.eq_ignore_ascii_case("cuda") => Self::Cuda,
            name if name.eq_ignore_ascii_case("rocm") => Self::Rocm,
            name if name.eq_ignore_ascii_case("metal") => Self::Metal,
            name if name.eq_ignore_ascii_case("wgpu") => Self::Wgpu,
            name if name.eq_ignore_ascii_case("vulkan") => Self::Vulkan,
            _ => {
                return Err(BackendParseError {
                    value: value.to_owned(),
                });
            }
        };
        Ok(backend)
    }
}

/// Error returned when a backend name is not one of the known backends.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown backend {value:?} (expected auto, flex, cuda, rocm, metal, wgpu or vulkan)")]
pub struct BackendParseError {
    value: String,
}

/// The backend and device resolved for one detector.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct BackendInfo {
    /// The concrete backend selected; never [`Backend::Auto`].
    pub backend: Backend,
    /// A short label for the selected device, for example `"cuda:0"` or `"flex"`.
    pub device: String,
}

/// The backends this build can run on this host, in preference order.
///
/// [`Backend::Flex`] is always last. [`Backend::Vulkan`] is listed when it is compiled and a
/// Vulkan device is found but it is experimental and not part of automatic selection.
#[must_use]
pub fn available_backends() -> Vec<Backend> {
    ALL_BACKENDS
        .into_iter()
        .filter(|&backend| backend == Backend::Flex || probe(backend).is_some())
        .collect()
}

/// All concrete backends in preference order (including experimental Vulkan at the end).
const ALL_BACKENDS: [Backend; 6] = [
    Backend::Cuda,
    Backend::Rocm,
    Backend::Metal,
    Backend::Wgpu,
    Backend::Vulkan,
    Backend::Flex,
];

/// Automatic selection order. Vulkan is excluded until its teardown crash is fixed.
const AUTO_ORDER: [Backend; 5] = [
    Backend::Cuda,
    Backend::Rocm,
    Backend::Metal,
    Backend::Wgpu,
    Backend::Flex,
];

/// A resolved concrete backend and its device.
pub(crate) struct Resolved {
    pub(crate) backend: Backend,
    pub(crate) device: Device,
}

impl Resolved {
    pub(crate) fn info(&self) -> BackendInfo {
        BackendInfo {
            backend: self.backend,
            device: device_label(self.backend).to_owned(),
        }
    }
}

/// The backend a caller effectively asked for: an explicit backend, or the environment's choice
/// when the caller passed `Auto`; still `Auto` when neither names one.
pub(crate) fn requested_backend(requested: Backend) -> Backend {
    if requested == Backend::Auto {
        requested_from_env()
    } else {
        requested
    }
}

/// Resolve `requested` to a concrete backend and device.
///
/// `Auto` consults `IS_IT_SLOP_BACKEND` first; an unset or `auto` environment value picks the
/// first available accelerator in [`AUTO_ORDER`], falling back to Flex. An explicit backend (from
/// the caller or the environment) that is not compiled in or has no device panics.
pub(crate) fn resolve(requested: Backend) -> Resolved {
    let requested = requested_backend(requested);

    if requested == Backend::Auto {
        for backend in AUTO_ORDER {
            if let Some(device) = probe(backend) {
                return Resolved { backend, device };
            }
        }
        unreachable!("Flex is always available");
    }

    probe(requested).map_or_else(
        || unavailable(requested),
        |device| Resolved {
            backend: requested,
            device,
        },
    )
}

/// The device for a concrete backend, or `None` when it is not compiled or no device is found.
pub(crate) fn device_for(backend: Backend) -> Option<Device> {
    probe(backend)
}

fn requested_from_env() -> Backend {
    let Ok(value) = std::env::var("IS_IT_SLOP_BACKEND") else {
        return Backend::Auto;
    };
    if value.trim().is_empty() {
        return Backend::Auto;
    }
    value.parse::<Backend>().unwrap_or_else(|error| {
        panic!("invalid IS_IT_SLOP_BACKEND={value:?}: {error}");
    })
}

fn unavailable(backend: Backend) -> ! {
    let reason = if compiled(backend) {
        "no device was found by Device::enumerate"
    } else {
        "not compiled into this build; enable its cargo feature"
    };
    let available = available_backends()
        .iter()
        .map(|backend| backend.name())
        .collect::<Vec<_>>()
        .join(", ");
    panic!(
        "backend `{}` is unavailable: {reason} (available backends: {available})",
        backend.name()
    );
}

const fn compiled(backend: Backend) -> bool {
    match backend {
        Backend::Auto | Backend::Flex => true,
        Backend::Cuda => cfg!(feature = "cuda"),
        Backend::Rocm => cfg!(feature = "rocm"),
        Backend::Metal => cfg!(feature = "metal"),
        Backend::Wgpu => cfg!(feature = "wgpu"),
        Backend::Vulkan => cfg!(feature = "vulkan"),
    }
}

fn device_label(backend: Backend) -> &'static str {
    match backend {
        Backend::Auto => unreachable!("auto is resolved before a device label is needed"),
        Backend::Flex => "flex",
        Backend::Cuda => "cuda:0",
        Backend::Rocm => "rocm:0",
        Backend::Metal => "metal:default",
        Backend::Wgpu => "wgpu:default",
        Backend::Vulkan => "vulkan:default",
    }
}

fn probe(backend: Backend) -> Option<Device> {
    match backend {
        Backend::Auto => None,
        Backend::Flex => Some(Device::flex()),
        Backend::Cuda => cuda_device(),
        Backend::Rocm => rocm_device(),
        Backend::Metal => metal_device(),
        Backend::Wgpu => wgpu_device(),
        Backend::Vulkan => vulkan_device(),
    }
}

#[cfg(feature = "cuda")]
fn cuda_device() -> Option<Device> {
    static DEVICE: LazyLock<Option<Device>> = LazyLock::new(|| {
        Device::enumerate(DeviceType::Cuda)
            .into_vec()
            .into_iter()
            .next()
    });
    DEVICE.clone()
}

#[cfg(not(feature = "cuda"))]
const fn cuda_device() -> Option<Device> {
    None
}

#[cfg(feature = "rocm")]
fn rocm_device() -> Option<Device> {
    static DEVICE: LazyLock<Option<Device>> = LazyLock::new(|| {
        Device::enumerate(DeviceType::Rocm)
            .into_vec()
            .into_iter()
            .next()
    });
    DEVICE.clone()
}

#[cfg(not(feature = "rocm"))]
const fn rocm_device() -> Option<Device> {
    None
}

#[cfg(feature = "metal")]
fn metal_device() -> Option<Device> {
    static DEVICE: LazyLock<Option<Device>> = LazyLock::new(|| {
        Device::enumerate(DeviceType::Metal)
            .into_vec()
            .into_iter()
            .next()
    });
    DEVICE.clone()
}

#[cfg(not(feature = "metal"))]
const fn metal_device() -> Option<Device> {
    None
}

#[cfg(feature = "wgpu")]
fn wgpu_device() -> Option<Device> {
    static DEVICE: LazyLock<Option<Device>> = LazyLock::new(|| {
        Device::enumerate(DeviceType::Wgpu)
            .into_vec()
            .into_iter()
            .next()
    });
    DEVICE.clone()
}

#[cfg(not(feature = "wgpu"))]
const fn wgpu_device() -> Option<Device> {
    None
}

#[cfg(feature = "vulkan")]
fn vulkan_device() -> Option<Device> {
    static DEVICE: LazyLock<Option<Device>> = LazyLock::new(|| {
        Device::enumerate(DeviceType::Vulkan)
            .into_vec()
            .into_iter()
            .next()
    });
    DEVICE.clone()
}

#[cfg(not(feature = "vulkan"))]
const fn vulkan_device() -> Option<Device> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_formats_backend_names() {
        for (name, backend) in [
            ("auto", Backend::Auto),
            ("flex", Backend::Flex),
            ("cuda", Backend::Cuda),
            ("rocm", Backend::Rocm),
            ("metal", Backend::Metal),
            ("wgpu", Backend::Wgpu),
            ("vulkan", Backend::Vulkan),
        ] {
            assert_eq!(name.parse::<Backend>(), Ok(backend));
            assert_eq!(backend.name(), name);
            assert_eq!(backend.to_string(), name);
        }
        assert!("tpu".parse::<Backend>().is_err());
        assert_eq!("CUDA".parse::<Backend>(), Ok(Backend::Cuda));
    }

    #[test]
    fn available_backends_ends_in_flex() {
        let available = available_backends();
        assert_eq!(available.last(), Some(&Backend::Flex));
        assert!(!available.contains(&Backend::Auto));
        assert!(available.iter().all(|backend| compiled(*backend)));
    }

    #[test]
    fn flex_is_always_available() {
        let resolved = resolve(Backend::Flex);
        assert_eq!(resolved.backend, Backend::Flex);
        assert_eq!(resolved.info().device, "flex");
    }

    #[cfg(not(any(
        feature = "cuda",
        feature = "rocm",
        feature = "metal",
        feature = "wgpu",
        feature = "vulkan"
    )))]
    #[test]
    fn auto_falls_back_to_flex_in_a_cpu_only_build() {
        let resolved = resolve(Backend::Auto);
        assert_eq!(resolved.backend, Backend::Flex);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    #[should_panic(expected = "backend `cuda` is unavailable: not compiled into this build")]
    fn explicit_unavailable_backend_panics_with_its_name() {
        let _ = resolve(Backend::Cuda);
    }
}
