//! The trained model, embedded at compile time.
//!
//! Everything a caller needs to run it ships in `model/`, written by `training export` (see
//! `python/training`):
//!
//! - `model.f16.safetensors`: the weights, half precision
//! - `model_config.json`: the network's shape
//! - `encoder_config.json`: how text becomes ids; read by `is-it-slop-preprocessing`
//! - `calibration.json`: the decision contract, baked into the constants below by the build script

use burn::tensor::{Device, FloatDType};

use crate::{ConvLex, ConvLexConfig};

include!(concat!(env!("OUT_DIR"), "/calibration.rs"));

/// Version of the embedded model. It changes when the weights do, independently of the crate
/// version.
pub const MODEL_VERSION: &str = env!("MODEL_VERSION");

/// Documents shorter than this are scored as if they had this many tokens, the shortest the
/// length fit saw.
const MIN_CALIBRATION_TOKENS: usize = 8;

/// A document temperature that falls with length: `base + coeff / sqrt(tokens)`.
///
/// Short documents have noisier logits, so they get a higher temperature. The embedded model's
/// curve is [`LENGTH_TEMPERATURE`]; build one for the numbers of another `calibration.json`, such
/// as a candidate bundle being evaluated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LengthTemperature {
    /// The temperature of a long document (`temperature` in `calibration.json`).
    pub base: f32,
    /// How much a short document's temperature exceeds `base`, scaled by `1 / sqrt(tokens)`
    /// (`length_temperature_coeff` in `calibration.json`).
    pub coeff: f32,
}

impl LengthTemperature {
    /// The temperature for a document of `token_count` tokens.
    #[must_use]
    pub fn at(self, token_count: usize) -> f32 {
        let tokens = u16::try_from(token_count.max(MIN_CALIBRATION_TOKENS)).unwrap_or(u16::MAX);
        self.base + self.coeff / f32::from(tokens).sqrt()
    }
}

/// Temperature the embedded model's document logit is divided by for a document of
/// `token_count` tokens: [`LENGTH_TEMPERATURE`] at that length.
#[must_use]
pub fn document_temperature(token_count: usize) -> f32 {
    LENGTH_TEMPERATURE.at(token_count)
}

/// The embedded weights (half-precision safetensors).
const WEIGHTS: &[u8] = include_bytes!("../model/model.f16.safetensors");

/// The embedded model configuration JSON.
const MODEL_CONFIG: &str = include_str!("../model/model_config.json");

/// The embedded encoder configuration JSON, for `DocumentEncoder::from_bundle`.
pub const ENCODER_CONFIG: &str = include_str!("../model/encoder_config.json");

fn model_config() -> ConvLexConfig {
    serde_json::from_str(MODEL_CONFIG).expect("embedded model_config.json parses")
}

/// Load the trained network onto `device`.
///
/// # Errors
///
/// Returns [`ConvLexLoadError`](crate::ConvLexLoadError) if the embedded weights cannot be loaded
/// onto `device` (for example, a device error while uploading tensors), or if the embedded weights
/// are corrupt.
///
/// # Panics
///
/// Panics if the embedded `model_config.json` fails to parse, which this crate's tests rule out.
pub fn try_load(device: &Device) -> Result<ConvLex, crate::ConvLexLoadError> {
    try_load_with_dtype(device, FloatDType::F32)
}

/// Load the trained network onto `device`, running floating-point ops in `dtype`.
///
/// # Errors
///
/// Returns [`ConvLexLoadError`](crate::ConvLexLoadError) if the embedded weights cannot be loaded
/// onto `device` or are corrupt.
///
/// # Panics
///
/// Panics if the embedded `model_config.json` fails to parse, which this crate's tests rule out.
pub fn try_load_with_dtype(
    device: &Device,
    dtype: FloatDType,
) -> Result<ConvLex, crate::ConvLexLoadError> {
    model_config().load_pytorch_with_dtype(WEIGHTS, device, dtype)
}

/// The trained network on `device`.
///
/// # Panics
///
/// Panics if the embedded files are corrupt, which the tests of this crate rule out.
#[must_use]
pub fn load(device: &Device) -> ConvLex {
    try_load(device).expect("embedded weights load into the configured model")
}

/// The trained network on `device` in `dtype`.
///
/// # Panics
///
/// Panics if the embedded files are corrupt, which the tests of this crate rule out.
#[must_use]
pub fn load_with_dtype(device: &Device, dtype: FloatDType) -> ConvLex {
    try_load_with_dtype(device, dtype).expect("embedded weights load into the configured model")
}

#[cfg(test)]
mod tests {
    use burn::module::Module;

    use super::*;

    #[test]
    fn embedded_model_loads_with_the_expected_size() {
        let model = load(&Device::flex());
        // ConvLexV2: trunk width 288, hidden 384, 4 dilated conv blocks, 15 chunk buckets, 3-class
        // pos head.
        assert_eq!(model.num_params(), 4_343_831);
        assert!(
            WEIGHTS.len() < 9_200_000,
            "the weights must stay comfortably under the crates.io 10 MB limit"
        );
    }

    #[test]
    fn decision_contract_is_sane() {
        const {
            assert!(DOC_HUMAN_THRESHOLD > 0.0 && DOC_HUMAN_THRESHOLD < DOC_AI_THRESHOLD);
            assert!(DOC_AI_THRESHOLD < 1.0);
            assert!(LENGTH_TEMPERATURE.base > 0.0 && LENGTH_TEMPERATURE.coeff >= 0.0);
            assert!(CRF_LAMBDA >= 0.0 && CRF_GAMMA >= 0.0 && CRF_MIN_RUN > 0);
        }
    }

    #[test]
    fn short_documents_get_a_higher_temperature() {
        assert!(document_temperature(16) > document_temperature(512));
        assert!(document_temperature(512) > LENGTH_TEMPERATURE.base);
        assert!((document_temperature(0) - document_temperature(8)).abs() < f32::EPSILON);
    }
}
