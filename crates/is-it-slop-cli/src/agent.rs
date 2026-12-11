//! Detect when the CLI is invoked inside an AI coding agent harness (modeled on `bosun`).
//!
//! Detection checks standard harness session environment variables and requires non-empty values
//! so unset or blank variables never trigger agent mode. Callers can always override detection
//! explicitly via `--agent`, `--no-agent`, or `--output <FORMAT>`.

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

/// Whether the current process environment looks like an agent harness session.
#[must_use]
pub(crate) fn is_agent_env() -> bool {
    detect_with(|name| std::env::var_os(name)).is_some()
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
