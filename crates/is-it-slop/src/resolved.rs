//! The backend a detector runs on, resolved once when the detector is built.

use burn::tensor::Device;

use crate::{
    Backend, BackendInfo, Error,
    backend::{AUTO_ORDER, available_backends, compiled, device_label, probe},
};

/// A concrete backend with its device, and whether the caller named it or `Auto` picked it.
#[derive(Debug, Clone)]
pub(crate) struct Resolved {
    pub(crate) backend: Backend,
    pub(crate) device: Device,
    /// The caller asked for this backend by name; its failures are not hidden by falling back.
    #[cfg_attr(
        not(any(accelerated, test)),
        expect(dead_code, reason = "only accelerator warm-up routing reads it")
    )]
    pub(crate) explicit: bool,
}

impl Resolved {
    /// The first available backend in [`AUTO_ORDER`]; Flex when no accelerator is found.
    pub(crate) fn auto() -> Self {
        let (backend, device) = AUTO_ORDER
            .into_iter()
            .find_map(|backend| probe(backend).map(|device| (backend, device)))
            .unwrap_or_else(|| (Backend::Flex, Device::flex()));
        Self {
            backend,
            device,
            explicit: false,
        }
    }

    /// Flex, which every build can run.
    #[cfg(accelerated)]
    pub(crate) fn flex() -> Self {
        Self {
            backend: Backend::Flex,
            device: Device::flex(),
            explicit: true,
        }
    }

    /// Resolve `requested` to a concrete backend and device; `Auto` is [`Self::auto`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendUnavailable`] for an explicit backend that is not compiled in or
    /// has no device.
    pub(crate) fn new(requested: Backend) -> Result<Self, Error> {
        if requested == Backend::Auto {
            return Ok(Self::auto());
        }
        probe(requested)
            .map(|device| Self {
                backend: requested,
                device,
                explicit: true,
            })
            .ok_or_else(|| Error::BackendUnavailable {
                backend: requested,
                compiled: compiled(requested),
                available: available_backends(),
            })
    }

    pub(crate) fn info(&self) -> BackendInfo {
        BackendInfo {
            backend: self.backend,
            device: device_label(self.backend).to_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flex_is_always_available() {
        let resolved = Resolved::new(Backend::Flex).unwrap();
        assert_eq!(resolved.backend, Backend::Flex);
        assert!(resolved.explicit);
        assert_eq!(resolved.info().device, "flex");
        assert!(!Resolved::new(Backend::Auto).unwrap().explicit);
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
        assert_eq!(Resolved::new(Backend::Auto).unwrap().backend, Backend::Flex);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn explicit_unavailable_backend_is_an_error_naming_it() {
        let error = Resolved::new(Backend::Cuda).unwrap_err();
        assert!(matches!(
            error,
            Error::BackendUnavailable {
                backend: Backend::Cuda,
                compiled: false,
                ..
            }
        ));
        assert!(
            error
                .to_string()
                .starts_with("backend `cuda` is unavailable: not compiled into this build"),
            "{error}"
        );
    }
}
