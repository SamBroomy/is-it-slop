//! An explicit binary classification threshold.

use core::fmt;
use std::str::FromStr;

use crate::DOC_AI_THRESHOLD;

/// A value that is not a classification threshold.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ThresholdError {
    /// Outside `[0.0, 1.0]`.
    #[error("threshold must be in [0.0, 1.0], got {0}")]
    OutOfRange(f32),
    /// Text that is not a number.
    #[error("threshold is not a number: {0}")]
    Parse(#[from] std::num::ParseFloatError),
}

/// A validated binary classification threshold in the range `[0.0, 1.0]`.
///
/// By default [`Detector`](crate::Detector) uses the model's calibrated four-way bands
/// ([`DOC_HUMAN_THRESHOLD`](crate::DOC_HUMAN_THRESHOLD) and [`DOC_AI_THRESHOLD`]) to return
/// `Human`, `AI`, `Mixed` or `Uncertain`. Passing a `Threshold` to
/// [`Detector::with_threshold`](crate::Detector::with_threshold) or
/// [`Analysis::classification_at`](crate::Analysis::classification_at) collapses that decision to
/// binary: `AI` if `ai_probability >= threshold`, else `Human`.
///
/// Construct with [`Threshold::new`] (panics on invalid input) or
/// [`Threshold::try_new`] (returns `Err` on invalid input). Also constructible
/// via [`TryFrom`] for `f32` and `f64`, and via [`FromStr`].
///
/// # Examples
///
/// ```rust
/// use is_it_slop::{Threshold, ThresholdError};
///
/// let t = Threshold::new(0.7);
///
/// // Fallible construction
/// let t = Threshold::try_new(0.7)?;
/// assert!(Threshold::try_new(1.5).is_err());
///
/// // From numeric types or strings
/// let t = Threshold::try_from(0.7_f32)?;
/// let t = Threshold::try_from(0.7_f64)?;
/// let t: Threshold = "0.7".parse()?;
/// assert!((t.value() - 0.7).abs() < 1e-6);
/// # Ok::<(), ThresholdError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct Threshold(f32);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Threshold {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = <f32 as serde::Deserialize>::deserialize(deserializer)?;
        Self::try_new(value).map_err(serde::de::Error::custom)
    }
}

impl Threshold {
    /// Create a `Threshold`, panicking if `value` is outside `[0.0, 1.0]`.
    ///
    /// Use this when the value is a compile-time constant or programmer-controlled.
    /// For user-supplied values, prefer [`Threshold::try_new`].
    ///
    /// # Panics
    ///
    /// Panics if `value` is not in the range `[0.0, 1.0]`.
    #[must_use]
    pub fn new(value: f32) -> Self {
        Self::try_new(value).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Create a `Threshold`, returning `Err` if `value` is outside `[0.0, 1.0]`.
    ///
    /// Use this when the value comes from user input or configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ThresholdError::OutOfRange`] if `value` is outside `[0.0, 1.0]`.
    pub fn try_new(value: f32) -> Result<Self, ThresholdError> {
        if (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(ThresholdError::OutOfRange(value))
        }
    }

    /// The underlying threshold value in `[0.0, 1.0]`.
    #[must_use]
    pub const fn value(self) -> f32 {
        self.0
    }

    /// The shipped AI probability cutoff ([`DOC_AI_THRESHOLD`]).
    const fn doc_ai_threshold() -> Self {
        Self(DOC_AI_THRESHOLD)
    }
}

impl From<Threshold> for f32 {
    fn from(threshold: Threshold) -> Self {
        threshold.0
    }
}

impl TryFrom<f64> for Threshold {
    type Error = ThresholdError;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "thresholds are in [0, 1]; f64 to f32 is intentional"
    )]
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if !(0.0..=1.0).contains(&value) {
            return Err(ThresholdError::OutOfRange(value as f32));
        }
        Self::try_new(value as f32)
    }
}

impl TryFrom<f32> for Threshold {
    type Error = ThresholdError;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}

impl FromStr for Threshold {
    type Err = ThresholdError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::try_new(value.parse::<f32>()?)
    }
}

impl Default for Threshold {
    fn default() -> Self {
        Self::doc_ai_threshold()
    }
}

impl fmt::Display for Threshold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "threshold must be in [0.0, 1.0]")]
    fn test_with_threshold_rejects_negative() {
        let _ = Threshold::new(-0.1);
    }

    #[test]
    #[should_panic(expected = "threshold must be in [0.0, 1.0]")]
    fn test_with_threshold_rejects_over_one() {
        let _ = Threshold::new(1.5);
    }

    #[test]
    fn test_threshold_from_str() {
        assert!((("0.65".parse::<Threshold>().unwrap()).value() - 0.65).abs() < 1e-6);
        assert!("1.5".parse::<Threshold>().is_err());
        assert!("not-a-number".parse::<Threshold>().is_err());
    }

    #[test]
    fn test_threshold_try_new_valid() {
        assert!(Threshold::try_new(0.0).is_ok());
        assert!(Threshold::try_new(0.5).is_ok());
        assert!(Threshold::try_new(1.0).is_ok());
    }

    #[test]
    fn test_threshold_try_new_invalid() {
        assert!(Threshold::try_new(-0.1).is_err());
        assert!(Threshold::try_new(1.1).is_err());
        let err = Threshold::try_new(-0.5).unwrap_err();
        assert_eq!(err, ThresholdError::OutOfRange(-0.5));
    }

    #[test]
    fn test_threshold_try_from() {
        assert!(Threshold::try_from(0.5_f32).is_ok());
        assert!(Threshold::try_from(1.5_f32).is_err());
        assert!(Threshold::try_from(0.5_f64).is_ok());
        assert!(Threshold::try_from(-0.1_f64).is_err());
        assert!(
            Threshold::try_from(1.0 + 1e-10_f64).is_err(),
            "out-of-range f64 that rounds to 1.0_f32 must still fail"
        );
        assert!(Threshold::try_from(f64::NAN).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_serde_round_trip_and_validation() {
        let threshold = Threshold::new(0.7);
        let json = serde_json::to_string(&threshold).unwrap();
        assert_eq!(json, "0.7");
        assert_eq!(serde_json::from_str::<Threshold>(&json).unwrap(), threshold);
        assert!(serde_json::from_str::<Threshold>("1.5").is_err());
        assert!(serde_json::from_str::<Threshold>("NaN").is_err());
    }
}
