//! Device-failure cooldown policy for accelerated backends.
//!
//! A valid device can still fail mid-run (out of memory, a lost device). Rather than a permanent
//! sticky switch, a failure cools down briefly and then allows one caller at a time to probe the
//! device again.

#[cfg(accelerated)]
use std::{sync::LazyLock, time::Instant};
use std::{
    sync::{Mutex, MutexGuard},
    time::Duration,
};

use super::forward::ForwardError;
use crate::{Backend, Error, FallbackReport, calibration::RawScores};

/// Delay before the first probe after a device failure; doubles per consecutive failure.
pub(crate) const BASE_COOLDOWN: Duration = Duration::from_secs(2);
/// Longest delay between probes, reached after repeated failures.
pub(crate) const MAX_COOLDOWN: Duration = Duration::from_mins(5);

#[cfg(accelerated)]
static MONOTONIC_EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Monotonic timestamp measured since a process-wide epoch.
#[cfg(accelerated)]
pub(crate) fn monotonic_now() -> Duration {
    MONOTONIC_EPOCH.elapsed()
}

/// What a caller should do for one group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attempt {
    /// No failure is recorded; use the accelerator.
    Device,
    /// The cooldown elapsed and this caller holds the single probe slot.
    Probe,
    /// The accelerator is cooling down or another caller is probing; use the CPU.
    Cpu,
}

/// What recording a failure means for the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Failure {
    /// Whether this failure started a fallback transition (warn once per transition).
    pub(crate) first_failure: bool,
    /// Delay until the next accelerator probe.
    pub(crate) retry_after: Duration,
}

#[derive(Debug, Default)]
struct State {
    consecutive_failures: u32,
    failures: u64,
    cpu_groups: u64,
    last_error: Option<String>,
    next_retry: Option<Duration>,
    probe_in_flight: bool,
}

/// Fallback state for one concrete backend.
#[derive(Debug, Default)]
pub(crate) struct FallbackState {
    state: Mutex<State>,
}

impl FallbackState {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(State {
                consecutive_failures: 0,
                failures: 0,
                cpu_groups: 0,
                last_error: None,
                next_retry: None,
                probe_in_flight: false,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("fallback state lock poisoned")
    }

    /// Decide whether this caller may use the accelerator, probe it, or must use the CPU.
    pub(crate) fn attempt(&self, now: Duration) -> Attempt {
        let mut state = self.lock();
        if state.consecutive_failures == 0 {
            return Attempt::Device;
        }
        if state.probe_in_flight {
            return Attempt::Cpu;
        }
        match state.next_retry {
            Some(next_retry) if now < next_retry => Attempt::Cpu,
            _ => {
                state.probe_in_flight = true;
                Attempt::Probe
            }
        }
    }

    /// Record a successful accelerator call; returns the previous failure count on recovery.
    pub(crate) fn record_success(&self) -> Option<u32> {
        let mut state = self.lock();
        let failures = state.consecutive_failures;
        state.consecutive_failures = 0;
        state.next_retry = None;
        state.probe_in_flight = false;
        drop(state);
        (failures > 0).then_some(failures)
    }

    /// Record a failed accelerator call and schedule the next probe.
    pub(crate) fn record_failure(&self, now: Duration, error: &str) -> Failure {
        let mut state = self.lock();
        let first_failure = state.consecutive_failures == 0;
        state.consecutive_failures = state.consecutive_failures.saturating_add(1);
        state.failures = state.failures.saturating_add(1);
        state.last_error = Some(error.to_owned());
        let retry_after = cooldown(state.consecutive_failures);
        state.next_retry = Some(now + retry_after);
        state.probe_in_flight = false;
        drop(state);
        Failure {
            first_failure,
            retry_after,
        }
    }

    /// Count one group scored on the CPU because the accelerator failed or is cooling down.
    pub(crate) fn record_cpu_group(&self) {
        let mut state = self.lock();
        state.cpu_groups = state.cpu_groups.saturating_add(1);
    }

    /// A snapshot for reporting after processing, or `None` if the device never failed.
    pub(crate) fn report(&self, backend: Backend, now: Duration) -> Option<FallbackReport> {
        let state = self.lock();
        if state.failures == 0 {
            return None;
        }
        let retry_in = state
            .next_retry
            .filter(|_| state.consecutive_failures > 0)
            .map(|next_retry| next_retry.saturating_sub(now));
        Some(FallbackReport {
            backend,
            failures: state.failures,
            cpu_groups: state.cpu_groups,
            consecutive_failures: state.consecutive_failures,
            last_error: state.last_error.clone(),
            retry_in,
        })
    }

    #[cfg(test)]
    fn snapshot(&self) -> (u32, Option<Duration>, bool) {
        let state = self.lock();
        (
            state.consecutive_failures,
            state.next_retry,
            state.probe_in_flight,
        )
    }
}

/// Process-wide fallback state for `backend`.
#[cfg(accelerated)]
pub(crate) fn state(backend: Backend) -> &'static FallbackState {
    static CUDA: FallbackState = FallbackState::new();
    static ROCM: FallbackState = FallbackState::new();
    static METAL: FallbackState = FallbackState::new();
    static WGPU: FallbackState = FallbackState::new();
    static VULKAN: FallbackState = FallbackState::new();

    match backend {
        Backend::Cuda => &CUDA,
        Backend::Rocm => &ROCM,
        Backend::Metal => &METAL,
        Backend::Wgpu => &WGPU,
        Backend::Vulkan => &VULKAN,
        Backend::Auto | Backend::Flex => {
            unreachable!("only accelerated backends have fallback state")
        }
    }
}

/// Run `try_device`, scoring on the CPU while the backend is cooling down or when the device call
/// fails. `now` is the clock, injected for deterministic tests.
///
/// Tracing fires only on failure and recovery, never on the healthy path.
pub(crate) fn run(
    backend: Backend,
    state: &FallbackState,
    now: impl Fn() -> Duration,
    try_device: impl FnOnce() -> Result<Vec<RawScores>, ForwardError>,
    run_cpu: impl FnOnce() -> Result<Vec<RawScores>, Error>,
) -> Result<Vec<RawScores>, Error> {
    let attempt = state.attempt(now());
    if attempt == Attempt::Cpu {
        state.record_cpu_group();
        return run_cpu();
    }
    // A probe that unwinds (a panic in the GPU runtime, caught by a host) must not keep the probe
    // slot, or every later call would stay on the CPU.
    let mut probe = (attempt == Attempt::Probe).then(|| ProbeSlot::arm(state));
    match try_device() {
        Ok(scores) => {
            if let Some(failures) = state.record_success() {
                tracing::info!(
                    "the {} device recovered after {failures} failed attempt(s); using it again",
                    backend.as_str(),
                );
            }
            if let Some(slot) = &mut probe {
                slot.disarm();
            }
            Ok(scores)
        }
        Err(failure) => {
            let message = failure.to_string();
            let first_line = message.lines().next().unwrap_or_default();
            let record = state.record_failure(now(), first_line);
            if let Some(slot) = &mut probe {
                slot.disarm();
            }
            if record.first_failure {
                tracing::warn!(
                    "the {} device failed ({first_line}); scoring on flex for now (retrying in {}s)",
                    backend.as_str(),
                    record.retry_after.as_secs(),
                );
            } else {
                tracing::debug!(
                    "the {} device probe failed ({first_line}); next retry in {}s",
                    backend.as_str(),
                    record.retry_after.as_secs(),
                );
            }
            tracing::debug!("device failure: {failure}");
            state.record_cpu_group();
            run_cpu()
        }
    }
}

/// Frees the probe slot when a probing call ends, however it ends.
struct ProbeSlot<'a> {
    state: &'a FallbackState,
    armed: bool,
}

impl<'a> ProbeSlot<'a> {
    const fn arm(state: &'a FallbackState) -> Self {
        Self { state, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProbeSlot<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.state.lock().probe_in_flight = false;
        }
    }
}

fn cooldown(consecutive_failures: u32) -> Duration {
    if consecutive_failures == 0 {
        return Duration::ZERO;
    }
    let exponent = consecutive_failures.saturating_sub(1).min(8);
    let seconds = BASE_COOLDOWN.as_secs().saturating_mul(1_u64 << exponent);
    Duration::from_secs(seconds.min(MAX_COOLDOWN.as_secs()))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use burn::tensor::TensorReadError;

    use super::*;

    fn mock_scores(value: f32) -> Vec<RawScores> {
        vec![RawScores {
            doc_logit: value,
            syn_logit: 0.0,
            lex_logit: 0.0,
            chunk_bucket_logits: Vec::new(),
            chunk_mixed_logits: Vec::new(),
            token_logits: Vec::new(),
        }]
    }

    fn mock_device_error() -> ForwardError {
        ForwardError::Read {
            what: "test logits",
            dims: vec![1],
            source: Box::new(TensorReadError::InvalidShape {
                expected: 1,
                actual: 0,
            }),
        }
    }

    #[test]
    fn initial_attempt_uses_the_device() {
        let state = FallbackState::new();
        assert_eq!(state.attempt(Duration::ZERO), Attempt::Device);
        assert_eq!(state.record_success(), None);
        assert_eq!(state.snapshot(), (0, None, false));
        assert!(state.report(Backend::Cuda, Duration::ZERO).is_none());
    }

    #[test]
    fn failure_starts_cooldown_and_success_recovers() {
        let start = Duration::ZERO;
        let state = FallbackState::new();

        let failure = state.record_failure(start, "lost device");
        assert!(failure.first_failure);
        assert_eq!(failure.retry_after, Duration::from_secs(2));
        assert_eq!(state.attempt(start), Attempt::Cpu);
        assert_eq!(state.attempt(start + Duration::from_secs(1)), Attempt::Cpu);

        // At the cooldown boundary one caller wins the probe; others stay on the CPU.
        let probe_at = start + Duration::from_secs(2);
        assert_eq!(state.attempt(probe_at), Attempt::Probe);
        assert_eq!(state.attempt(probe_at), Attempt::Cpu);

        let report = state
            .report(Backend::Cuda, start + Duration::from_secs(2))
            .unwrap();
        assert_eq!(report.backend, Backend::Cuda);
        assert_eq!(report.failures, 1);
        assert_eq!(report.cpu_groups, 0);
        assert_eq!(report.consecutive_failures, 1);
        assert_eq!(report.last_error.as_deref(), Some("lost device"));
        assert_eq!(report.retry_in, Some(Duration::ZERO));

        assert_eq!(state.record_success(), Some(1));
        assert_eq!(state.snapshot(), (0, None, false));
        assert_eq!(state.attempt(probe_at), Attempt::Device);

        let report = state.report(Backend::Cuda, probe_at).unwrap();
        assert_eq!(report.consecutive_failures, 0);
        assert_eq!(report.retry_in, None);
        assert_eq!(report.last_error.as_deref(), Some("lost device"));
        assert_eq!(
            report.to_string(),
            "cuda failed 1 time(s); 0 group(s) scored on flex (last error: lost device); the device recovered"
        );
    }

    #[test]
    fn repeated_failures_back_off_to_the_cap() {
        let state = FallbackState::new();
        let mut now = Duration::ZERO;
        let expected = [2, 4, 8, 16, 32, 64, 128, 256, 300, 300];
        let mut last_failure = None;

        for (i, &seconds) in expected.iter().enumerate() {
            assert_eq!(
                state.attempt(now),
                if i == 0 {
                    Attempt::Device
                } else {
                    Attempt::Probe
                }
            );
            let failed_at = now;
            let failure = state.record_failure(failed_at, "boom");
            assert_eq!(failure.first_failure, i == 0);
            assert_eq!(failure.retry_after, Duration::from_secs(seconds));
            last_failure = Some(failed_at);

            assert_eq!(
                state.attempt(now + Duration::from_secs(seconds - 1)),
                Attempt::Cpu
            );
            now += Duration::from_secs(seconds);
        }

        let (failures, next_retry, probing) = state.snapshot();
        assert_eq!(failures, 10);
        assert_eq!(
            next_retry,
            last_failure.map(|at| at + Duration::from_secs(300))
        );
        assert!(!probing);

        let report = state.report(Backend::Cuda, now).unwrap();
        assert_eq!(report.failures, 10);
        assert_eq!(report.consecutive_failures, 10);
        assert_eq!(report.last_error.as_deref(), Some("boom"));
    }

    #[test]
    fn successful_pre_probe_calls_clear_the_failure_state() {
        let start = Duration::ZERO;
        let state = FallbackState::new();
        state.record_failure(start, "boom");
        assert_eq!(state.record_success(), Some(1));
        let failure = state.record_failure(start + Duration::from_secs(1), "boom again");
        assert!(failure.first_failure);
        assert_eq!(failure.retry_after, Duration::from_secs(2));
    }

    #[test]
    fn policy_path_falls_back_and_recovers_on_a_mock_backend() {
        let state = FallbackState::new();
        let now = Cell::new(Duration::ZERO);
        let clock = || now.get();
        let device_calls = Cell::new(0);
        let cpu_calls = Cell::new(0);

        // First call fails, runs on the CPU, and enters cooldown.
        let got = run(
            Backend::Cuda,
            &state,
            clock,
            || -> Result<Vec<RawScores>, ForwardError> {
                device_calls.set(device_calls.get() + 1);
                Err(mock_device_error())
            },
            || {
                cpu_calls.set(cpu_calls.get() + 1);
                Ok(mock_scores(7.0))
            },
        );
        assert_eq!(got.as_ref().unwrap()[0].doc_logit, 7.0);
        assert_eq!((device_calls.get(), cpu_calls.get()), (1, 1));

        // Inside the cooldown the device is not tried.
        now.set(now.get() + Duration::from_secs(1));
        let got = run(
            Backend::Cuda,
            &state,
            clock,
            || -> Result<Vec<RawScores>, ForwardError> {
                device_calls.set(device_calls.get() + 1);
                Err(mock_device_error())
            },
            || {
                cpu_calls.set(cpu_calls.get() + 1);
                Ok(mock_scores(8.0))
            },
        );
        assert_eq!(got.as_ref().unwrap()[0].doc_logit, 8.0);
        assert_eq!((device_calls.get(), cpu_calls.get()), (1, 2));

        // At the cooldown boundary the probe fails too, doubling the next cooldown.
        now.set(now.get() + Duration::from_secs(1));
        let got = run(
            Backend::Cuda,
            &state,
            clock,
            || -> Result<Vec<RawScores>, ForwardError> {
                device_calls.set(device_calls.get() + 1);
                Err(mock_device_error())
            },
            || {
                cpu_calls.set(cpu_calls.get() + 1);
                Ok(mock_scores(9.0))
            },
        );
        assert_eq!(got.as_ref().unwrap()[0].doc_logit, 9.0);
        assert_eq!((device_calls.get(), cpu_calls.get()), (2, 3));
        assert_eq!(state.snapshot().0, 2);

        // 3 s later still cooling down; at 4 s a successful probe resets the state.
        now.set(now.get() + Duration::from_secs(3));
        let got = run(
            Backend::Cuda,
            &state,
            clock,
            || -> Result<Vec<RawScores>, ForwardError> {
                device_calls.set(device_calls.get() + 1);
                Err(mock_device_error())
            },
            || {
                cpu_calls.set(cpu_calls.get() + 1);
                Ok(mock_scores(10.0))
            },
        );
        assert_eq!(got.as_ref().unwrap()[0].doc_logit, 10.0);
        assert_eq!((device_calls.get(), cpu_calls.get()), (2, 4));

        now.set(now.get() + Duration::from_secs(1));
        let got = run(
            Backend::Cuda,
            &state,
            clock,
            || -> Result<Vec<RawScores>, ForwardError> {
                device_calls.set(device_calls.get() + 1);
                Ok(mock_scores(11.0))
            },
            || {
                cpu_calls.set(cpu_calls.get() + 1);
                Ok(mock_scores(0.0))
            },
        );
        assert_eq!(got.as_ref().unwrap()[0].doc_logit, 11.0);
        assert_eq!((device_calls.get(), cpu_calls.get()), (3, 4));
        assert_eq!(state.snapshot(), (0, None, false));

        // Once recovered, the device is used without a cooldown.
        let got = run(
            Backend::Cuda,
            &state,
            clock,
            || -> Result<Vec<RawScores>, ForwardError> {
                device_calls.set(device_calls.get() + 1);
                Ok(mock_scores(12.0))
            },
            || {
                cpu_calls.set(cpu_calls.get() + 1);
                Ok(mock_scores(0.0))
            },
        );
        assert_eq!(got.as_ref().unwrap()[0].doc_logit, 12.0);
        assert_eq!((device_calls.get(), cpu_calls.get()), (4, 4));

        let report = state.report(Backend::Cuda, now.get()).unwrap();
        assert_eq!(report.failures, 2);
        assert_eq!(report.cpu_groups, 4);
        assert_eq!(report.consecutive_failures, 0);
        assert_eq!(
            report.last_error.as_deref(),
            Some("reading test logits [1]: Expected 1 tensor element(s), but got 0")
        );
    }

    #[test]
    fn a_probe_that_panics_frees_the_probe_slot() {
        let state = FallbackState::new();
        state.record_failure(Duration::ZERO, "boom");
        let probe_at = Duration::from_secs(2);
        let panicked = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    run(
                        Backend::Cuda,
                        &state,
                        || probe_at,
                        || -> Result<Vec<RawScores>, ForwardError> {
                            panic!("the GPU runtime panicked")
                        },
                        || Ok(mock_scores(0.0)),
                    )
                })
                .join()
                .is_err()
        });
        assert!(panicked);
        assert!(!state.snapshot().2, "the probe slot is free again");
        assert_eq!(state.attempt(probe_at), Attempt::Probe);
    }

    #[test]
    fn slow_cpu_fallback_does_not_clear_a_subsequent_probe() {
        let state = FallbackState::new();
        state.record_failure(Duration::ZERO, "boom");
        let first_probe_at = Duration::from_secs(2);
        let second_probe_at = Duration::from_secs(6);

        let got = run(
            Backend::Cuda,
            &state,
            || first_probe_at,
            || Err(mock_device_error()),
            || {
                // While the first probe's CPU fallback is still running, the second cooldown
                // expires and another caller claims the next probe slot.
                assert!(!state.snapshot().2, "probe slot released after try_device");
                assert_eq!(state.attempt(second_probe_at), Attempt::Probe);
                assert!(state.snapshot().2);
                Ok(mock_scores(4.0))
            },
        );
        assert_eq!(got.unwrap()[0].doc_logit, 4.0);
        assert!(
            state.snapshot().2,
            "returning from slow run_cpu must not clear the newer active probe"
        );
        assert_eq!(state.attempt(second_probe_at), Attempt::Cpu);
    }
}
