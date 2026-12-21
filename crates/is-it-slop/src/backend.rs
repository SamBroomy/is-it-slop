//! Runtime inference-backend selection.
//!
//! A build may compile several Burn backends; the backend actually used is chosen when a
//! [`Detector`](crate::Detector) is built, from the requested [`Backend`] and what this host can
//! run.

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
#[cfg(any(feature = "metal", feature = "wgpu", feature = "vulkan"))]
use burn::tensor::DeviceKind;
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "metal",
    feature = "wgpu",
    feature = "vulkan"
))]
use burn::tensor::DeviceType;

use crate::settings::{BACKEND_ENV, EnvError, ParseError, normalise, read_env};

/// An inference backend, either an explicit choice or automatic selection.
///
/// Every variant exists in every build; a backend runs only when its cargo feature is compiled in
/// and the host has a device for it. [`available_backends`] lists what this build can run here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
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
    /// The machine name used by the CLI, `IS_IT_SLOP_BACKEND`, and the language bindings.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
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

    /// The backend named by `IS_IT_SLOP_BACKEND`, or `None` when it is unset or blank.
    ///
    /// # Errors
    ///
    /// Returns [`EnvError`] when the variable is not a backend name.
    pub fn from_env() -> Result<Option<Self>, EnvError> {
        read_env(BACKEND_ENV)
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
        f.pad(self.as_str())
    }
}

/// Accepts a backend's [`as_str`](Backend::as_str) name in any ASCII case.
impl FromStr for Backend {
    type Err = ParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let backend = match normalise(value).as_str() {
            "auto" => Self::Auto,
            "flex" => Self::Flex,
            "cuda" => Self::Cuda,
            "rocm" => Self::Rocm,
            "metal" => Self::Metal,
            "wgpu" => Self::Wgpu,
            "vulkan" => Self::Vulkan,
            _ => {
                return Err(ParseError::new(
                    "backend",
                    value,
                    "auto, flex, cuda, rocm, metal, wgpu or vulkan",
                ));
            }
        };
        Ok(backend)
    }
}

/// The backend and device a detector resolved to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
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
pub(crate) const AUTO_ORDER: [Backend; 5] = [
    Backend::Cuda,
    Backend::Rocm,
    Backend::Metal,
    Backend::Wgpu,
    Backend::Flex,
];

pub(crate) const fn compiled(backend: Backend) -> bool {
    match backend {
        Backend::Auto | Backend::Flex => true,
        Backend::Cuda => cfg!(feature = "cuda"),
        Backend::Rocm => cfg!(feature = "rocm"),
        Backend::Metal => cfg!(feature = "metal"),
        Backend::Wgpu => cfg!(feature = "wgpu"),
        Backend::Vulkan => cfg!(feature = "vulkan"),
    }
}

pub(crate) fn device_label(backend: Backend) -> &'static str {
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

pub(crate) fn probe(backend: Backend) -> Option<Device> {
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

/// Pick the first hardware GPU (`DiscreteGpu(0)` then `IntegratedGpu(0)`), ignoring software
/// rasterizers (`Cpu`: WARP, llvmpipe, lavapipe) and paravirtualized VM adapters (`VirtualGpu`:
/// Apple Paravirtualized Graphics). Software adapters are far slower than Flex SIMD, and VM
/// virtual GPUs fail or abort on compute shaders.
#[cfg(any(feature = "metal", feature = "wgpu", feature = "vulkan"))]
fn hardware_device(enumerated: &[Device], make: fn(DeviceKind) -> Device) -> Option<Device> {
    [DeviceKind::DiscreteGpu(0), DeviceKind::IntegratedGpu(0)]
        .into_iter()
        .map(make)
        .find(|candidate| enumerated.contains(candidate))
}

#[cfg(feature = "metal")]
fn metal_device() -> Option<Device> {
    static DEVICE: LazyLock<Option<Device>> = LazyLock::new(|| {
        let devices = Device::enumerate(DeviceType::Metal).into_vec();
        hardware_device(&devices, Device::metal)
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
        let devices = Device::enumerate(DeviceType::Wgpu).into_vec();
        hardware_device(&devices, Device::wgpu)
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
        let devices = Device::enumerate(DeviceType::Vulkan).into_vec();
        hardware_device(&devices, Device::vulkan)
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
            assert_eq!(backend.as_str(), name);
            assert_eq!(backend.to_string(), name);
        }
        "tpu".parse::<Backend>().unwrap_err();
        assert_eq!("CUDA".parse::<Backend>(), Ok(Backend::Cuda));
        assert_eq!(" flex ".parse::<Backend>(), Ok(Backend::Flex));
    }

    #[test]
    fn available_backends_ends_in_flex() {
        let available = available_backends();
        assert_eq!(available.last(), Some(&Backend::Flex));
        assert!(!available.contains(&Backend::Auto));
        assert!(available.iter().all(|backend| compiled(*backend)));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn hardware_device_skips_software_and_virtual_adapters() {
        assert_eq!(
            hardware_device(
                &[
                    Device::wgpu(DeviceKind::VirtualGpu(0)),
                    Device::wgpu(DeviceKind::Cpu)
                ],
                Device::wgpu
            ),
            None
        );
        assert_eq!(
            hardware_device(
                &[
                    Device::wgpu(DeviceKind::IntegratedGpu(0)),
                    Device::wgpu(DeviceKind::DiscreteGpu(0)),
                ],
                Device::wgpu
            ),
            Some(Device::wgpu(DeviceKind::DiscreteGpu(0)))
        );
        assert_eq!(
            hardware_device(
                &[
                    Device::wgpu(DeviceKind::VirtualGpu(0)),
                    Device::wgpu(DeviceKind::IntegratedGpu(0)),
                ],
                Device::wgpu
            ),
            Some(Device::wgpu(DeviceKind::IntegratedGpu(0)))
        );
    }
}
