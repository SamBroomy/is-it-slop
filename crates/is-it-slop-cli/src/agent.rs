//! Detect when the CLI is invoked inside an AI coding agent harness (modeled on `bosun`).
//!
//! Detection checks standard harness session environment variables and requires non-empty values
//! so unset or blank variables never trigger agent mode. `IS_IT_SLOP_AGENT` overrides detection
//! for a whole environment (a justfile, a CI job); `--agent`, `--no-agent` and `--output <FORMAT>`
//! override both.

use std::ffi::OsString;

/// Session/runtime environment variables exported by coding agent harnesses.
pub const AGENT_ENV_VARS: &[&str] = &[
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDECODE",
    "CODEX_THREAD_ID",
    "CODEX_SANDBOX",
    "PI_SESSION_ID",
    "BOSUN_PI_PID",
    "GEMINI_CLI",
    "ANTIGRAVITY_AGENT",
    "CURSOR_AGENT",
    "OPENCODE",
];

/// Return the first matching non-empty agent harness variable from `env`, or `None`.
pub(crate) fn detect_with(env: impl Fn(&str) -> Option<OsString>) -> Option<&'static str> {
    AGENT_ENV_VARS
        .iter()
        .copied()
        .find(|name| env(name).is_some_and(|value| !value.is_empty()))
}

/// Set to `1` to force agent mode or `0` to turn detection off.
pub(crate) const AGENT_ENV: &str = "IS_IT_SLOP_AGENT";

/// Whether to default to agent output in `env`: [`AGENT_ENV`] if set, else harness detection.
///
/// # Errors
///
/// Returns a message naming [`AGENT_ENV`] if it is set to anything but `0`, `1` or blank.
pub(crate) fn agent_mode_with(env: impl Fn(&str) -> Option<OsString>) -> Result<bool, String> {
    match env(AGENT_ENV) {
        Some(value) if value == "1" => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(value) if !value.is_empty() => Err(format!(
            "{AGENT_ENV}={} is not valid: use 1 (agent mode) or 0 (no agent mode)",
            value.to_string_lossy()
        )),
        _ => Ok(detect_with(env).is_some()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| OsString::from(v))
        }
    }

    #[test]
    fn the_override_beats_detection_and_rejects_other_values() {
        let harness = ("CLAUDECODE", "1");
        assert_eq!(agent_mode_with(env_lookup(&[harness])), Ok(true));
        assert_eq!(
            agent_mode_with(env_lookup(&[harness, (AGENT_ENV, "0")])),
            Ok(false)
        );
        assert_eq!(agent_mode_with(env_lookup(&[(AGENT_ENV, "1")])), Ok(true));
        assert_eq!(
            agent_mode_with(env_lookup(&[harness, (AGENT_ENV, "")])),
            Ok(true)
        );
        agent_mode_with(env_lookup(&[(AGENT_ENV, "yes")])).unwrap_err();
    }

    #[test]
    fn plain_shell_and_empty_vars_do_not_trigger_agent_mode() {
        assert_eq!(detect_with(env_lookup(&[])), None);
        assert_eq!(
            detect_with(env_lookup(&[
                ("CODEX_THREAD_ID", ""),
                ("CLAUDE_CODE_SESSION_ID", ""),
            ])),
            None
        );
    }

    #[test]
    fn non_empty_harness_env_var_triggers_agent_mode() {
        for name in [
            "CLAUDE_CODE_SESSION_ID",
            "CLAUDECODE",
            "CODEX_THREAD_ID",
            "PI_SESSION_ID",
            "GEMINI_CLI",
            "ANTIGRAVITY_AGENT",
            "CURSOR_AGENT",
        ] {
            assert_eq!(detect_with(env_lookup(&[(name, "1")])), Some(name));
        }
    }
}
