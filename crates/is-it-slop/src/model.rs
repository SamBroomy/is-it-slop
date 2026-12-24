//! The embedded model and its process-wide caches.
//!
//! The trained model ships inside `is-it-slop-model` (see [`is_it_slop_model::pretrained`]) and
//! is built on first use, one cache per concrete backend.

use std::sync::LazyLock;
#[cfg(accelerated)]
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use burn::tensor::{Device, FloatDType};
pub(crate) use is_it_slop_model::pretrained::{
    CRF_GAMMA, CRF_LAMBDA, CRF_MIN_RUN, CRF_UNARY_BIAS, CRF_UNARY_WEIGHT, DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD, SHORT_TEXT_WARNING_TOKENS, document_temperature,
};
use is_it_slop_model::{ConvLex, ConvLexLoadError, pretrained};
use is_it_slop_preprocessing::encoder::DocumentEncoder;

#[cfg(accelerated)]
use crate::backend;
use crate::backend::Backend;

/// The network for a concrete backend, loaded from the embedded weights on first use.
///
/// Burn modules are immutable at inference time, so no lock is needed after loading; the forward
/// pass takes `&self` and is safe to share across threads.
///
/// # Panics
///
/// Panics if `backend` is [`Backend::Auto`], not compiled into this build, has no device, or
/// fails to load the embedded weights.
pub(crate) fn model_for(backend: Backend) -> &'static ConvLex {
    try_model_for(backend).unwrap_or_else(|error| {
        panic!(
            "the {} backend failed to load the model: {error}",
            backend.as_str()
        )
    })
}

/// Fallible version of [`model_for`]: returns [`ConvLexLoadError`] if loading onto the device
/// fails, without poisoning the cache so a retry remains possible.
pub(crate) fn try_model_for(backend: Backend) -> Result<&'static ConvLex, ConvLexLoadError> {
    match backend {
        Backend::Flex => Ok(flex_model()),
        #[cfg(accelerated)]
        Backend::Cuda | Backend::Rocm | Backend::Metal | Backend::Wgpu | Backend::Vulkan => {
            accelerator_slot(backend).get_or_try_init(backend)
        }
        #[cfg(not(accelerated))]
        Backend::Cuda | Backend::Rocm | Backend::Metal | Backend::Wgpu | Backend::Vulkan => {
            uncompiled_backend(backend)
        }
        Backend::Auto => unresolved_backend(),
    }
}

/// The Flex network, also used for small calls and CPU fallback on an accelerated build.
pub(crate) fn flex_model() -> &'static ConvLex {
    static MODEL: LazyLock<ConvLex> =
        LazyLock::new(|| pretrained::load(&Device::flex(), FloatDType::F32));
    &MODEL
}

fn unresolved_backend() -> ! {
    panic!("resolve the backend before loading a model")
}

#[cfg(any(
    not(feature = "cuda"),
    not(feature = "rocm"),
    not(feature = "metal"),
    not(feature = "wgpu"),
    not(feature = "vulkan")
))]
fn uncompiled_backend(backend: Backend) -> ! {
    panic!(
        "the {} backend is not compiled into this build",
        backend.as_str()
    )
}

#[cfg(accelerated)]
struct ModelSlot {
    model: OnceLock<ConvLex>,
    init: Mutex<()>,
}

#[cfg(accelerated)]
impl ModelSlot {
    const fn new() -> Self {
        Self {
            model: OnceLock::new(),
            init: Mutex::new(()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ()> {
        // The mutex guards no data, so a panic during an earlier load leaves nothing inconsistent.
        self.init.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn get_or_try_init(&self, backend: Backend) -> Result<&ConvLex, ConvLexLoadError> {
        if let Some(model) = self.model.get() {
            return Ok(model);
        }
        let _guard = self.lock();
        if let Some(model) = self.model.get() {
            return Ok(model);
        }
        let loaded = pretrained::try_load(&device_for(backend), compute_dtype(backend))?;
        Ok(self.model.get_or_init(|| loaded))
    }
}

/// Compute precision for an accelerated backend.
///
/// `Wgpu`, `Vulkan` and `Metal` run in `F16` (+8–18% on Metal, +19–52% on WGPU, +85–104% on
/// Vulkan; holdout AUC delta `-3e-6` across 23,869 documents). `Cuda` and `Rocm` stay in `F32` so
/// `cubek-matmul` uses TF32 Tensor Cores automatically; without per-process autotune its
/// `F16`/`BF16` fallback is ~2x slower on Blackwell.
#[cfg(accelerated)]
fn compute_dtype(backend: Backend) -> FloatDType {
    match backend {
        Backend::Wgpu | Backend::Vulkan | Backend::Metal => FloatDType::F16,
        Backend::Cuda | Backend::Rocm | Backend::Flex => FloatDType::F32,
        Backend::Auto => unresolved_backend(),
    }
}

#[cfg(accelerated)]
fn device_for(backend: Backend) -> Device {
    backend::probe(backend)
        .unwrap_or_else(|| panic!("the {} backend has no device", backend.as_str()))
}

#[cfg(accelerated)]
fn accelerator_slot(backend: Backend) -> &'static ModelSlot {
    match backend {
        Backend::Cuda => cuda_slot(),
        Backend::Rocm => rocm_slot(),
        Backend::Metal => metal_slot(),
        Backend::Wgpu => wgpu_slot(),
        Backend::Vulkan => vulkan_slot(),
        Backend::Auto | Backend::Flex => unreachable!("only accelerators use ModelSlot"),
    }
}

#[cfg(all(accelerated, feature = "cuda"))]
fn cuda_slot() -> &'static ModelSlot {
    static SLOT: ModelSlot = ModelSlot::new();
    &SLOT
}

#[cfg(all(accelerated, not(feature = "cuda")))]
fn cuda_slot() -> &'static ModelSlot {
    uncompiled_backend(Backend::Cuda)
}

#[cfg(all(accelerated, feature = "rocm"))]
fn rocm_slot() -> &'static ModelSlot {
    static SLOT: ModelSlot = ModelSlot::new();
    &SLOT
}

#[cfg(all(accelerated, not(feature = "rocm")))]
fn rocm_slot() -> &'static ModelSlot {
    uncompiled_backend(Backend::Rocm)
}

#[cfg(all(accelerated, feature = "metal"))]
fn metal_slot() -> &'static ModelSlot {
    static SLOT: ModelSlot = ModelSlot::new();
    &SLOT
}

#[cfg(all(accelerated, not(feature = "metal")))]
fn metal_slot() -> &'static ModelSlot {
    uncompiled_backend(Backend::Metal)
}

#[cfg(all(accelerated, feature = "wgpu"))]
fn wgpu_slot() -> &'static ModelSlot {
    static SLOT: ModelSlot = ModelSlot::new();
    &SLOT
}

#[cfg(all(accelerated, not(feature = "wgpu")))]
fn wgpu_slot() -> &'static ModelSlot {
    uncompiled_backend(Backend::Wgpu)
}

#[cfg(all(accelerated, feature = "vulkan"))]
fn vulkan_slot() -> &'static ModelSlot {
    static SLOT: ModelSlot = ModelSlot::new();
    &SLOT
}

#[cfg(all(accelerated, not(feature = "vulkan")))]
fn vulkan_slot() -> &'static ModelSlot {
    uncompiled_backend(Backend::Vulkan)
}

/// The document encoder, reconstructing the exact encoding the model was trained with
/// (inference cleaning on for raw user input).
pub(crate) static ENCODER: LazyLock<DocumentEncoder> = LazyLock::new(|| {
    DocumentEncoder::from_bundle(pretrained::ENCODER_CONFIG)
        .expect("embedded encoder config is compatible")
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_version_format() {
        use is_it_slop_model::pretrained::MODEL_VERSION;

        // Verify MODEL_VERSION is in semver-like format (X.Y.Z)
        assert_ne!(MODEL_VERSION, "");

        let parts: Vec<&str> = MODEL_VERSION.split('.').collect();
        assert!(
            parts.len() >= 2,
            "Model version should have at least major.minor"
        );

        // Each part should be parseable as a number
        for part in parts {
            assert!(
                part.parse::<u32>().is_ok(),
                "Version part '{part}' should be a number"
            );
        }
    }

    #[test]
    fn test_model_lazy_initialization() {
        use burn::module::Module;
        // Loading is fallible only on a corrupt bundle; both accesses hit the same instance.
        let model = flex_model();
        let params = model.num_params();
        assert!(params > 100_000, "model should have real parameters");
        assert_eq!(params, model.num_params());
        assert!(std::ptr::eq(try_model_for(Backend::Flex).unwrap(), model));
    }

    #[test]
    fn test_encoder_matches_bundle() {
        let config: serde_json::Value = serde_json::from_str(pretrained::ENCODER_CONFIG).unwrap();
        let chunk_size =
            usize::try_from(config["chunk_size"].as_u64().unwrap()).expect("chunk_size fits usize");
        assert_eq!(ENCODER.chunk_size(), chunk_size);
        assert_eq!(
            ENCODER.bundle_config().vocab_size,
            usize::try_from(config["vocab_size"].as_u64().unwrap()).expect("vocab_size fits usize")
        );
    }
}
