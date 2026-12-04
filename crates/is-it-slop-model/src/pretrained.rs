//! The trained model, embedded at compile time.
//!
//! Everything a caller needs to run it ships in `model/`, written by `training export` (see
//! `python/training`):
//!
//! - `model.f16.safetensors`: the weights, half precision
//! - `model_config.json`: the network's shape
//! - `encoder_config.json`: how text becomes ids; read by `is-it-slop-preprocessing`
//! - `calibration.json`: the decision contract, baked into the constants below by the build script

use burn::tensor::Device;

use crate::{ConvLex, ConvLexConfig};

include!(concat!(env!("OUT_DIR"), "/calibration.rs"));

/// Version of the embedded model. It changes when the weights do, independently of the crate
/// version.
pub const MODEL_VERSION: &str = env!("MODEL_VERSION");

/// The embedded weights (half-precision safetensors).
const WEIGHTS: &[u8] = include_bytes!("../model/model.f16.safetensors");

/// The embedded model configuration JSON.
const MODEL_CONFIG: &str = include_str!("../model/model_config.json");

/// The embedded encoder configuration JSON, for `DocumentEncoder::from_bundle`.
pub const ENCODER_CONFIG: &str = include_str!("../model/encoder_config.json");

/// The trained network on `device`.
///
/// # Panics
///
/// Panics if the embedded files are corrupt, which the tests of this crate rule out.
#[must_use]
pub fn load(device: &Device) -> ConvLex {
    let config: ConvLexConfig =
        serde_json::from_str(MODEL_CONFIG).expect("embedded model_config.json parses");
    config
        .load_pytorch(WEIGHTS, device)
        .expect("embedded weights load into the configured model")
}

#[cfg(test)]
mod tests {
    use burn::module::Module;

    use super::*;

    #[test]
    fn embedded_model_loads_with_the_expected_size() {
        let model = load(&Device::flex());
        // Run 29: trunk width 160.
        assert_eq!(model.num_params(), 2_726_246);
        assert!(
            WEIGHTS.len() < 6_000_000,
            "the weights must stay under 6 MB"
        );
    }

    #[test]
    fn decision_contract_is_sane() {
        const {
            assert!(CLASSIFICATION_THRESHOLD > 0.0 && CLASSIFICATION_THRESHOLD < 1.0);
            assert!(CALIBRATION_TEMPERATURE > 0.0 && POSITION_TEMPERATURE > 0.0);
            assert!(HUMAN_SHARE_THRESHOLD < AI_SHARE_THRESHOLD);
            assert!(SMOOTHING_WINDOW % 2 == 1);
        }
    }
}
