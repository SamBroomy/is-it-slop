//! Run-time choices that are not about one text: CPU fallback and accelerator warm-up, their
//! machine names, and the environment variables a host may read them from.
//!
//! The library never reads the environment on its own. A host that wants the
//! `IS_IT_SLOP_*` variables (the CLI and the language bindings do) calls the `from_env`
//! constructors and passes the result to [`Detector`](crate::Detector).

use core::{fmt, str::FromStr};

/// Environment variable naming the inference [`Backend`](crate::Backend).
pub const BACKEND_ENV: &str = "IS_IT_SLOP_BACKEND";
/// Environment variable for [`CpuFallback`].
pub const CPU_FALLBACK_ENV: &str = "IS_IT_SLOP_CPU_FALLBACK";
/// Environment variable for [`WarmupPolicy`].
pub const WARMUP_ENV: &str = "IS_IT_SLOP_WARMUP";

/// A value that is not one of a setting's accepted names.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown {setting} {value:?} (expected {expected})")]
pub struct ParseError {
    setting: &'static str,
    value: String,
    expected: &'static str,
}

impl ParseError {
    pub(crate) fn new(setting: &'static str, value: &str, expected: &'static str) -> Self {
        Self {
            setting,
            value: value.to_owned(),
            expected,
        }
    }

    /// The text that was not recognised.
    #[must_use]
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// An `IS_IT_SLOP_*` environment variable set to a value its setting does not accept.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{name}: {source}")]
pub struct EnvError {
    name: &'static str,
    #[source]
    source: ParseError,
}

impl EnvError {
    /// The variable's name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }
}

/// Read `name` and parse it; unset or blank is `None`. Parsing trims and ignores ASCII case.
pub(crate) fn read_env<T: FromStr<Err = ParseError>>(
    name: &'static str,
) -> Result<Option<T>, EnvError> {
    let Some(value) = std::env::var_os(name) else {
        return Ok(None);
    };
    let value = value.to_string_lossy();
    if value.trim().is_empty() {
        return Ok(None);
    }
    value
        .parse()
        .map(Some)
        .map_err(|source| EnvError { name, source })
}

/// `value` trimmed, lower-cased, with `-` read as `_`.
pub(crate) fn normalise(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace('-', "_")
}

/// How an accelerated backend behaves while its model and first kernels are being prepared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum WarmupPolicy {
    /// Prepare the CPU model synchronously and score on Flex while the accelerator is not ready
    /// yet; switch to the accelerator once it is ready (the default).
    #[default]
    AllowCpu,
    /// Block until the accelerator is ready, then always score on it.
    WaitForDevice,
}

impl WarmupPolicy {
    /// The machine name: `allow_cpu` or `wait_for_device`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AllowCpu => "allow_cpu",
            Self::WaitForDevice => "wait_for_device",
        }
    }

    /// The policy named by `IS_IT_SLOP_WARMUP`, or `None` when it is unset or blank.
    ///
    /// # Errors
    ///
    /// Returns [`EnvError`] when the variable holds a value [`FromStr`] rejects.
    pub fn from_env() -> Result<Option<Self>, EnvError> {
        read_env(WARMUP_ENV)
    }
}

/// Accepts `allow_cpu` (also `cpu`) or `wait_for_device` (also `wait`, `device`), in any ASCII
/// case and with `-` for `_`.
impl FromStr for WarmupPolicy {
    type Err = ParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match normalise(value).as_str() {
            "allow_cpu" | "cpu" => Ok(Self::AllowCpu),
            "wait_for_device" | "wait" | "device" => Ok(Self::WaitForDevice),
            _ => Err(ParseError::new(
                "warm-up policy",
                value,
                "allow_cpu or wait_for_device",
            )),
        }
    }
}

impl fmt::Display for WarmupPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// What happens when a valid accelerator fails at run time (out of memory, a lost device).
///
/// This only controls failure fallback; intentional CPU routing for small accelerator calls and
/// [`WarmupPolicy`] are separate controls. It covers failures the device reports as errors when
/// results are read back, which is where an asynchronous GPU queue surfaces them; a panic inside
/// the GPU runtime itself is not caught.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CpuFallback {
    /// Score on the Flex CPU model while the accelerator cools down, then probe it again after
    /// 2 s, doubling per consecutive failure up to a 5 min cap (the default).
    #[default]
    Enabled,
    /// Report a runtime accelerator failure as [`Error::Device`](crate::Error::Device) instead of
    /// falling back to Flex.
    Disabled,
}

impl CpuFallback {
    /// The machine name: `enabled` or `disabled`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enabled => "enabled",
            Self::Disabled => "disabled",
        }
    }

    /// The choice named by `IS_IT_SLOP_CPU_FALLBACK`, or `None` when it is unset or blank.
    ///
    /// # Errors
    ///
    /// Returns [`EnvError`] when the variable holds a value [`FromStr`] rejects.
    pub fn from_env() -> Result<Option<Self>, EnvError> {
        read_env(CPU_FALLBACK_ENV)
    }
}

/// Accepts `enabled` (also `1`, `true`, `yes`, `on`) or `disabled` (also `0`, `false`, `no`,
/// `off`), in any ASCII case.
impl FromStr for CpuFallback {
    type Err = ParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match normalise(value).as_str() {
            "enabled" | "1" | "true" | "yes" | "on" => Ok(Self::Enabled),
            "disabled" | "0" | "false" | "no" | "off" => Ok(Self::Disabled),
            _ => Err(ParseError::new(
                "CPU fallback",
                value,
                "enabled or disabled (or 1/0, true/false)",
            )),
        }
    }
}

impl fmt::Display for CpuFallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmup_names_parse_in_any_spelling() {
        for allow in ["allow-cpu", "ALLOW_CPU", "cpu", " allow-cpu "] {
            assert_eq!(allow.parse(), Ok(WarmupPolicy::AllowCpu), "{allow:?}");
        }
        for wait in ["wait", "wait-for-device", "DEVICE", "wait_for_device"] {
            assert_eq!(wait.parse(), Ok(WarmupPolicy::WaitForDevice), "{wait:?}");
        }
        assert!("sometimes".parse::<WarmupPolicy>().is_err());
        for policy in [WarmupPolicy::AllowCpu, WarmupPolicy::WaitForDevice] {
            assert_eq!(policy.as_str().parse(), Ok(policy));
        }
    }

    #[test]
    fn cpu_fallback_names_parse_in_any_spelling() {
        for enabled in ["1", "true", "TRUE", "yes", "on", " 1 ", "enabled"] {
            assert_eq!(enabled.parse(), Ok(CpuFallback::Enabled), "{enabled:?}");
        }
        for disabled in ["0", "false", "NO", "off", " 0 ", "disabled"] {
            assert_eq!(disabled.parse(), Ok(CpuFallback::Disabled), "{disabled:?}");
        }
        let error = "maybe".parse::<CpuFallback>().unwrap_err();
        assert_eq!(error.value(), "maybe");
    }
}
