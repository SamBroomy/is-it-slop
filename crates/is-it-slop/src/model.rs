//! The embedded model and its global state.
//!
//! The trained model ships inside `is-it-slop-model` (see [`is_it_slop_model::pretrained`]) and
//! is built on first use behind a [`LazyLock`], so callers do not need to manage model lifetimes.

use std::sync::LazyLock;

use burn::tensor::Device;
pub use is_it_slop_model::pretrained::{
    AI_SHARE_THRESHOLD, CHUNK_TEMPERATURE, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD,
    HUMAN_SHARE_THRESHOLD, MODEL_VERSION, POSITION_TEMPERATURE, SHORT_TEXT_WARNING_TOKENS,
    SMOOTHING_WINDOW, document_temperature,
};
use is_it_slop_model::{ConvLex, pretrained};
use is_it_slop_preprocessing::encoder::DocumentEncoder;

/// The CPU backend's name, for logs and benchmark labels.
const CPU_BACKEND: &str = if cfg!(feature = "cpu") {
    "cpu"
} else if cfg!(feature = "accelerate") {
    "ndarray-accelerate"
} else if cfg!(feature = "ndarray") {
    "ndarray"
} else if cfg!(feature = "apple-amx") {
    "flex-amx"
} else {
    "flex"
};

/// The primary backend's name, for logs and benchmark labels. Precedence: `cuda`, `rocm`, `metal`,
/// `vulkan`, `webgpu`, `wgpu` (accelerators, which set `cfg(accelerated)`), then the CPU backend.
pub const BACKEND: &str = if cfg!(feature = "cuda") {
    "cuda"
} else if cfg!(feature = "rocm") {
    "rocm"
} else if cfg!(feature = "metal") {
    "metal"
} else if cfg!(feature = "vulkan") {
    "vulkan"
} else if cfg!(feature = "webgpu") {
    "webgpu"
} else if cfg!(feature = "wgpu") {
    "wgpu"
} else {
    CPU_BACKEND
};

/// The primary inference device, chosen at compile time by cargo feature in the same precedence
/// as [`BACKEND`] (the wgpu family implies `wgpu`, so the more specific one wins).
///
/// Inference must run on a device without autodiff: forward passes with autodiff on accumulate
/// graph state and leak.
#[must_use]
pub(crate) fn device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::cuda(0);
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    return Device::rocm(0);
    #[cfg(all(feature = "metal", not(any(feature = "cuda", feature = "rocm"))))]
    return Device::metal(burn::tensor::DeviceKind::default());
    #[cfg(all(
        feature = "vulkan",
        not(any(feature = "cuda", feature = "rocm", feature = "metal"))
    ))]
    return Device::vulkan(burn::tensor::DeviceKind::default());
    #[cfg(all(
        feature = "webgpu",
        not(any(
            feature = "cuda",
            feature = "rocm",
            feature = "metal",
            feature = "vulkan"
        ))
    ))]
    return Device::webgpu(burn::tensor::DeviceKind::default());
    #[cfg(all(
        feature = "wgpu",
        not(any(
            feature = "cuda",
            feature = "rocm",
            feature = "metal",
            feature = "vulkan",
            feature = "webgpu"
        ))
    ))]
    return Device::wgpu(burn::tensor::DeviceKind::default());
    #[cfg(not(accelerated))]
    return cpu_device();
}

/// The CPU device: burn-cpu (`cpu`), else ndarray (`ndarray`, which `accelerate` implies), else
/// Flex, burn's pure-Rust CPU backend. It is [`device`] itself in a CPU build and the fallback for
/// small calls in an accelerated one (see `pipeline::accelerated`).
#[must_use]
pub(crate) fn cpu_device() -> Device {
    #[cfg(feature = "cpu")]
    return Device::cpu();
    #[cfg(all(feature = "ndarray", not(feature = "cpu")))]
    return Device::ndarray();
    #[cfg(not(any(feature = "cpu", feature = "ndarray")))]
    return Device::flex();
}

/// The network, initialized from the embedded config and weights on first access.
///
/// Burn modules are immutable at inference time, so no lock is needed; the forward pass
/// takes `&self` and is safe to share across threads.
pub(crate) static MODEL: LazyLock<ConvLex> = LazyLock::new(|| pretrained::load(&device()));

/// The same network on the [`cpu_device`], for the calls too small to be worth a GPU pass.
/// Loaded on first such call, so a build that only ever batches never pays for it.
#[cfg(accelerated)]
pub(crate) static CPU_MODEL: LazyLock<ConvLex> = LazyLock::new(|| pretrained::load(&cpu_device()));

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
        let params = MODEL.num_params();
        assert!(params > 100_000, "model should have real parameters");
        assert_eq!(params, MODEL.num_params());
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
