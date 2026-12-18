//! The embedded model and its process-wide caches.
//!
//! The trained model ships inside `is-it-slop-model` (see [`is_it_slop_model::pretrained`]) and
//! is built on first use behind a [`LazyLock`], one cache per concrete backend.

use std::sync::LazyLock;

#[cfg(accelerated)]
use burn::tensor::Device;
pub use is_it_slop_model::pretrained::{
    CRF_GAMMA, CRF_LAMBDA, CRF_MIN_RUN, CRF_UNARY_BIAS, CRF_UNARY_WEIGHT, DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, document_temperature,
};
use is_it_slop_model::{ConvLex, pretrained};
use is_it_slop_preprocessing::encoder::DocumentEncoder;

use crate::backend::{self, Backend};

/// The network for a concrete backend, loaded from the embedded weights on first use.
///
/// Burn modules are immutable at inference time, so no lock is needed after loading; the forward
/// pass takes `&self` and is safe to share across threads.
pub(crate) fn model_for(backend: Backend) -> &'static ConvLex {
    match backend {
        Backend::Flex => flex_model(),
        Backend::Cuda => cuda_model(),
        Backend::Rocm => rocm_model(),
        Backend::Metal => metal_model(),
        Backend::Wgpu => wgpu_model(),
        Backend::Vulkan => vulkan_model(),
        Backend::Auto => panic!("resolve the backend before loading a model"),
    }
}

/// The Flex network, also used for small calls and CPU fallback on an accelerated build.
pub(crate) fn flex_model() -> &'static ConvLex {
    static MODEL: LazyLock<ConvLex> = LazyLock::new(|| load(Backend::Flex));
    &MODEL
}

#[cfg(feature = "cuda")]
fn cuda_model() -> &'static ConvLex {
    static MODEL: LazyLock<ConvLex> = LazyLock::new(|| load(Backend::Cuda));
    &MODEL
}

#[cfg(not(feature = "cuda"))]
fn cuda_model() -> &'static ConvLex {
    panic!("the cuda backend is not compiled into this build")
}

#[cfg(feature = "rocm")]
fn rocm_model() -> &'static ConvLex {
    static MODEL: LazyLock<ConvLex> = LazyLock::new(|| load(Backend::Rocm));
    &MODEL
}

#[cfg(not(feature = "rocm"))]
fn rocm_model() -> &'static ConvLex {
    panic!("the rocm backend is not compiled into this build")
}

#[cfg(feature = "metal")]
fn metal_model() -> &'static ConvLex {
    static MODEL: LazyLock<ConvLex> = LazyLock::new(|| load(Backend::Metal));
    &MODEL
}

#[cfg(not(feature = "metal"))]
fn metal_model() -> &'static ConvLex {
    panic!("the metal backend is not compiled into this build")
}

#[cfg(feature = "wgpu")]
fn wgpu_model() -> &'static ConvLex {
    static MODEL: LazyLock<ConvLex> = LazyLock::new(|| load(Backend::Wgpu));
    &MODEL
}

#[cfg(not(feature = "wgpu"))]
fn wgpu_model() -> &'static ConvLex {
    panic!("the wgpu backend is not compiled into this build")
}

#[cfg(feature = "vulkan")]
fn vulkan_model() -> &'static ConvLex {
    static MODEL: LazyLock<ConvLex> = LazyLock::new(|| load(Backend::Vulkan));
    &MODEL
}

#[cfg(not(feature = "vulkan"))]
fn vulkan_model() -> &'static ConvLex {
    panic!("the vulkan backend is not compiled into this build")
}

fn load(backend: Backend) -> ConvLex {
    let device = backend::device_for(backend)
        .unwrap_or_else(|| panic!("the {} backend has no device", backend.as_str()));
    pretrained::load(&device)
}

/// The device for a concrete backend.
#[cfg(accelerated)]
pub(crate) fn device_for(backend: Backend) -> Device {
    backend::device_for(backend)
        .unwrap_or_else(|| panic!("the {} backend has no device", backend.as_str()))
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
