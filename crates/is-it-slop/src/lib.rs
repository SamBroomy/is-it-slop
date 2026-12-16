//! # is-it-slop
//!
//! A fast and accurate AI text detector built with Rust.
//!
//! Supports multiple platforms including macOS (Apple Silicon), Linux, and Windows.
//!
//! This crate classifies whether text was written by AI or a human, using a small convolutional
//! network over BPE tokens, run natively with Burn: no runtime dependencies, the whole model ships
//! inside the binary.
//!
//! ## Quick start
//!
//! ```rust
//! use is_it_slop::Detector;
//!
//! let detector = Detector::new();
//! let analysis = detector.analyze("Some text to analyze")?;
//! println!("AI probability: {:.2}%", analysis.ai_probability() * 100.0);
//! println!("Classification: {}", analysis.classification());
//! # Ok::<(), is_it_slop::Error>(())
//! ```
//!
//! An [`Analysis`] borrows the text and carries everything the model found: the probability, the
//! share of tokens that read as AI or human, the stretches behind them ([`Analysis::hotspots`],
//! [`Analysis::chunks`]) and [`Warnings`] on how far to trust it. Asking for those views costs
//! nothing extra and never tokenizes again.
//!
//! ## Custom binary threshold
//!
//! ```rust
//! use is_it_slop::{Detector, Threshold};
//!
//! // By default `Detector::new()` returns a four-way verdict (`Human`, `AI`, `Mixed`,
//! // `Uncertain`) using [`DOC_HUMAN_THRESHOLD`] and [`DOC_AI_THRESHOLD`]. Passing a custom
//! // threshold collapses the verdict to binary `Human` or `AI`:
//! let detector = Detector::new().with_threshold(Threshold::new(0.7));
//! let class = detector.classify("Some text")?;
//! # Ok::<(), is_it_slop::Error>(())
//! ```
//!
//! ## Many texts
//!
//! ```rust
//! use is_it_slop::Detector;
//!
//! let texts = ["First text", "Second text", "Third text"];
//! // All or nothing:
//! let analyses = Detector::new().analyze_batch(&texts)?;
//! // Or a result per text, with a blank text failing on its own:
//! let each = Detector::new().analyze_each(&["Real text", "   "]);
//! assert!(each[0].is_ok() && each[1].is_err());
//! # Ok::<(), is_it_slop::Error>(())
//! ```

// This is the public crate: document failure modes and panics on its API.
#![warn(clippy::missing_errors_doc, clippy::missing_panics_doc)]

mod analysis;
mod backend;
mod buckets;
mod calibration;
mod classification;
#[cfg(accelerated)]
mod engine;
mod error;
#[cfg(accelerated)]
type EngineGuard = engine::Guard;
#[cfg(not(accelerated))]
type EngineGuard = ();
mod model;
mod pipeline;
mod threshold;
mod tokens;

pub use analysis::{
    Analysis, Chunk, MIXED_MIN_SHARE, STRENGTH_LOGIT_MARGIN, STRENGTH_SHARE_MARGIN, Warnings,
};
pub use backend::{Backend, BackendInfo, BackendParseError, available_backends};
pub use calibration::{BRANCH_SPLIT_GAP, BranchScores};
pub use classification::{Basis, Classification, Strength};
pub use error::{Error, Result};
use is_it_slop_preprocessing::as_strs;
pub use model::{DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS};
use pipeline::Scored;
pub use threshold::{Threshold, ThresholdError};
pub use tokens::{Hotspot, SentenceScore, TokenShares, Verdict};

/// Scheduling knobs for tuning throughput on particular hardware. The defaults suit the selected
/// backend, and every setting gives the same predictions; only the time taken differs.
pub mod tuning {
    pub use crate::pipeline::{Concurrency, Strategy, default_strategy};
}

/// Explicit strategy settings that still leave the rest to the resolved backend's default.
#[derive(Debug, Clone, Copy, Default)]
struct StrategyOverrides {
    docs_per_forward: Option<std::num::NonZeroUsize>,
    concurrency: Option<tuning::Concurrency>,
}

/// How an accelerated backend behaves while its model and first kernels are being prepared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum WarmupPolicy {
    /// Prepare the CPU model synchronously and score on Flex while the accelerator is not ready
    /// yet; switch to the accelerator once it is ready (the default).
    #[default]
    AllowCpu,
    /// Block until the accelerator is ready, then always score on it.
    WaitForDevice,
}

/// What happens when a valid accelerator fails at run time (out of memory, a lost device).
///
/// This only controls failure fallback; intentional CPU routing for small accelerator calls and
/// [`WarmupPolicy`] are separate controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CpuFallback {
    /// Score on the Flex CPU model while the accelerator cools down, then probe it again after
    /// 2 s, doubling per consecutive failure up to a 5 min cap (the default).
    #[default]
    Enabled,
    /// Treat a runtime accelerator failure as fatal instead of falling back to Flex.
    Disabled,
}

/// What a process's accelerator fallback did after a runtime device failure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FallbackReport {
    /// The accelerator that failed.
    pub backend: Backend,
    /// Total failed accelerator forward passes since process start.
    pub failures: u64,
    /// Groups scored on Flex because of a failure or cooldown.
    pub cpu_groups: u64,
    /// Consecutive failures still blocking the accelerator; `0` means it recovered.
    pub consecutive_failures: u32,
    /// First line of the most recent device error.
    pub last_error: Option<String>,
    /// Time until the next accelerator probe while cooling down.
    pub retry_in: Option<std::time::Duration>,
}

impl std::fmt::Display for FallbackReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} failed {} time(s); {} group(s) scored on flex",
            self.backend, self.failures, self.cpu_groups
        )?;
        if let Some(error) = &self.last_error {
            write!(f, " (last error: {error})")?;
        }
        if let Some(retry_in) = self.retry_in {
            write!(f, "; next retry in {}s", retry_in.as_secs().max(1))?;
        } else if self.consecutive_failures == 0 {
            write!(f, "; the device recovered")?;
        }
        Ok(())
    }
}

/// Entry point for analysing text.
///
/// A `Detector` is cheap configuration: the model is a process-wide cache per backend, so creating
/// one does no work and detectors can be created freely or shared across threads. The
/// classification [`Threshold`] only decides [`Analysis::classification`]; it never changes a
/// probability.
///
/// # Examples
///
/// ```rust
/// use is_it_slop::{Backend, Detector, Threshold};
///
/// let detector = Detector::new()
///     .with_threshold(Threshold::new(0.6))
///     .with_backend(Backend::Auto);
/// let analysis = detector.analyze("Example text")?;
/// println!("{}", analysis.classification());
/// # Ok::<(), is_it_slop::Error>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct Detector {
    threshold: Option<Threshold>,
    strategy: Option<tuning::Strategy>,
    strategy_overrides: StrategyOverrides,
    backend: Backend,
    cpu_fallback: CpuFallback,
    warmup: WarmupPolicy,
    _engine: EngineGuard,
}

impl Detector {
    /// A detector using the shipped four-way calibrated bands, automatic backend selection
    /// (`IS_IT_SLOP_BACKEND` if set, otherwise [`Backend::Auto`]), and its own scheduling.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the calibrated four-way verdict with a binary threshold (`AI` if
    /// `ai_probability >= threshold`, else `Human`); see [`Threshold`].
    #[must_use]
    pub const fn with_threshold(mut self, threshold: Threshold) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Choose the inference backend; the default is [`Backend::Auto`], which also honours
    /// `IS_IT_SLOP_BACKEND` when set.
    ///
    /// A concrete backend that is not compiled in or has no device panics when the detector is
    /// used or [`Self::backend_info`] is called.
    #[must_use]
    pub const fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// Choose whether a runtime accelerator failure falls back to Flex; the default is
    /// [`CpuFallback::Enabled`].
    ///
    /// With [`CpuFallback::Disabled`], an accelerator that fails after it was chosen panics
    /// instead of falling back.
    #[must_use]
    pub const fn with_cpu_fallback(mut self, cpu_fallback: CpuFallback) -> Self {
        self.cpu_fallback = cpu_fallback;
        self
    }

    /// Whether a running accelerator may fall back to Flex after a device failure.
    #[must_use]
    pub const fn cpu_fallback(&self) -> CpuFallback {
        self.cpu_fallback
    }

    /// Choose how an accelerator behaves while it is being prepared; the default is
    /// [`WarmupPolicy::AllowCpu`].
    #[must_use]
    pub const fn with_warmup_policy(mut self, warmup: WarmupPolicy) -> Self {
        self.warmup = warmup;
        self
    }

    /// The warm-up policy currently set.
    #[must_use]
    pub const fn warmup_policy(&self) -> WarmupPolicy {
        self.warmup
    }

    /// Prepare the resolved backend's model eagerly, blocking until an accelerator is ready.
    ///
    /// On a Flex-only build (or a Flex detector) this loads the embedded CPU model. On an
    /// accelerated detector it loads the CPU model and waits for the accelerator's model and
    /// default-shape kernels, so later calls can use the device without the first-call start-up
    /// cost.
    ///
    /// # Panics
    ///
    /// Panics if the explicitly selected backend is unavailable or the accelerator fails to
    /// initialize.
    pub fn warm_up(&self) {
        let resolved = backend::resolve(self.backend);
        #[cfg(accelerated)]
        if resolved.backend.is_accelerated() {
            let _ = model::flex_model();
            if let Err(error) = pipeline::wait_for_device(resolved.backend, &resolved.device) {
                panic!(
                    "the {} backend failed to initialize: {error}",
                    resolved.backend.name()
                );
            }
            return;
        }
        let _ = model::model_for(resolved.backend);
    }

    /// Schedule batches with `strategy` instead of the resolved backend's own; see [`tuning`].
    #[must_use]
    pub const fn with_strategy(mut self, strategy: tuning::Strategy) -> Self {
        self.strategy = Some(strategy);
        self.strategy_overrides = StrategyOverrides {
            docs_per_forward: None,
            concurrency: None,
        };
        self
    }

    /// Replace parts of the resolved backend's strategy; a setting left `None` keeps the
    /// backend's own, and with both `None` nothing changes.
    #[must_use]
    pub const fn with_strategy_overrides(
        mut self,
        docs_per_forward: Option<std::num::NonZeroUsize>,
        concurrency: Option<tuning::Concurrency>,
    ) -> Self {
        if docs_per_forward.is_none() && concurrency.is_none() {
            return self;
        }
        self.strategy = None;
        self.strategy_overrides = StrategyOverrides {
            docs_per_forward,
            concurrency,
        };
        self
    }

    /// The backend and device this detector resolves to.
    ///
    /// # Panics
    ///
    /// Panics if `IS_IT_SLOP_BACKEND` is invalid or names an unavailable backend, or if an
    /// explicitly selected backend is not compiled in or has no device.
    #[must_use]
    pub fn backend_info(&self) -> BackendInfo {
        backend::resolve(self.backend).info()
    }

    /// A summary of accelerator fallback events for this detector's resolved backend since
    /// process start, or `None` if no accelerator failure has been observed.
    ///
    /// Always `None` in a Flex-only build. The report is process-wide and persists after the
    /// device recovers so callers can tell what happened during a run.
    #[must_use]
    #[cfg_attr(
        not(accelerated),
        expect(
            clippy::missing_const_for_fn,
            reason = "accelerated builds resolve the backend and read mutable fallback state"
        )
    )]
    pub fn fallback_report(&self) -> Option<FallbackReport> {
        #[cfg(accelerated)]
        {
            pipeline::fallback_report(backend::resolve(self.backend).backend)
        }
        #[cfg(not(accelerated))]
        {
            None
        }
    }

    /// The full strategy to use on `backend`, or `None` for automatic routing.
    fn strategy_for(&self, backend: Backend) -> Option<tuning::Strategy> {
        if let Some(strategy) = self.strategy {
            return Some(strategy);
        }
        let overrides = self.strategy_overrides;
        if overrides.docs_per_forward.is_none() && overrides.concurrency.is_none() {
            return None;
        }
        let default = pipeline::strategy_for(backend);
        let docs_per_forward = overrides
            .docs_per_forward
            .map_or(default.docs_per_forward, std::num::NonZeroUsize::get);
        let concurrency = overrides.concurrency.unwrap_or(default.concurrency);
        Some(tuning::Strategy::new(docs_per_forward, concurrency))
    }

    /// The explicit binary threshold override, or `None` for calibrated four-way verdicts.
    #[must_use]
    pub const fn threshold(&self) -> Option<Threshold> {
        self.threshold
    }

    /// Analyse one text.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyInput`] if `text` is blank.
    #[expect(
        clippy::missing_panics_doc,
        reason = "one text in always gives one result out"
    )]
    pub fn analyze<'t, T: AsRef<str> + ?Sized>(&self, text: &'t T) -> Result<Analysis<'t>> {
        self.analyze_strs(&[text.as_ref()])
            .pop()
            .expect("one result per text")
    }

    /// Analyse many texts, all or nothing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyInput`] if `texts` is empty or any text is blank; use
    /// [`Self::analyze_each`] for a result per text.
    pub fn analyze_batch<'t, T: AsRef<str>>(&self, texts: &'t [T]) -> Result<Vec<Analysis<'t>>> {
        if texts.is_empty() || texts.iter().any(|text| text.as_ref().trim().is_empty()) {
            return Err(Error::EmptyInput);
        }
        self.analyze_each(texts).into_iter().collect()
    }

    /// Analyse each text on its own, in input order.
    ///
    /// A blank text fails with [`Error::EmptyInput`] in its place rather than failing the rest, so
    /// callers working through a stream can report it and carry on. No texts give no results.
    #[must_use]
    pub fn analyze_each<'t, T: AsRef<str>>(&self, texts: &'t [T]) -> Vec<Result<Analysis<'t>>> {
        self.analyze_strs(&as_strs(texts))
    }

    fn analyze_strs<'t>(&self, texts: &[&'t str]) -> Vec<Result<Analysis<'t>>> {
        let is_blank = |text: &&str| text.trim().is_empty();
        let valid: Vec<&str> = texts.iter().copied().filter(|t| !is_blank(t)).collect();
        let mut scored = if valid.is_empty() {
            Vec::new()
        } else {
            let requested = backend::requested_backend(self.backend);
            let resolved = backend::resolve(requested);
            let strategy = self.strategy_for(resolved.backend);
            pipeline::infer_each(
                &valid,
                &resolved,
                strategy,
                self.cpu_fallback,
                self.warmup,
                requested,
            )
        }
        .into_iter();
        texts
            .iter()
            .map(|&text| {
                if is_blank(&text) {
                    Err(Error::EmptyInput)
                } else {
                    let scored: Scored = scored.next().expect("one result per non-blank text");
                    Ok(Analysis::new(text, self.threshold, scored))
                }
            })
            .collect()
    }

    /// Classify one text as human or AI.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyInput`] if `text` is blank.
    pub fn classify<T: AsRef<str> + ?Sized>(&self, text: &T) -> Result<Classification> {
        self.analyze(text).map(|analysis| analysis.classification())
    }
}

/// [`Detector::analyze`] with the default detector.
///
/// # Errors
///
/// Returns [`Error::EmptyInput`] if `text` is blank.
pub fn analyze<T: AsRef<str> + ?Sized>(text: &T) -> Result<Analysis<'_>> {
    Detector::new().analyze(text)
}

/// [`Detector::classify`] with the default detector.
///
/// # Errors
///
/// Returns [`Error::EmptyInput`] if `text` is blank.
pub fn classify<T: AsRef<str> + ?Sized>(text: &T) -> Result<Classification> {
    Detector::new().classify(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyze_gives_consistent_probabilities() {
        let analysis = Detector::new()
            .analyze("This is a test text")
            .expect("analysis succeeds");
        assert!((0.0..=1.0).contains(&analysis.ai_probability()));
        assert!((analysis.human_probability() + analysis.ai_probability() - 1.0).abs() < 1e-6);
        assert!(analysis.chunks().iter().all(|c| {
            (0.0..=1.0).contains(&c.ai_probability())
                && (c.human_probability() + c.ai_probability() - 1.0).abs() < 1e-6
        }));
    }

    #[test]
    fn the_threshold_only_changes_the_classification() {
        let text = "This is a test text";
        let default = Detector::new().analyze(text).unwrap();
        let strict = Detector::new()
            .with_threshold(Threshold::new(1.0))
            .analyze(text)
            .unwrap();
        assert!((default.ai_probability() - strict.ai_probability()).abs() < f32::EPSILON);
        assert_eq!(strict.classification(), Classification::Human);
        assert_eq!(
            Detector::new()
                .with_threshold(Threshold::new(0.0))
                .classify(text)
                .unwrap(),
            Classification::AI
        );
    }

    #[test]
    fn default_detector_uses_calibrated_four_way_verdict() {
        assert!(Detector::new().threshold().is_none());
        assert_eq!(
            Detector::new()
                .with_threshold(Threshold::new(0.7))
                .threshold(),
            Some(Threshold::new(0.7))
        );
        assert_eq!(Detector::new().cpu_fallback(), CpuFallback::Enabled);
        assert_eq!(Detector::new().warmup_policy(), WarmupPolicy::AllowCpu);
        assert_eq!(
            Detector::new()
                .with_warmup_policy(WarmupPolicy::WaitForDevice)
                .warmup_policy(),
            WarmupPolicy::WaitForDevice
        );
        assert_eq!(
            Detector::new()
                .with_cpu_fallback(CpuFallback::Disabled)
                .cpu_fallback(),
            CpuFallback::Disabled
        );
        assert!(
            Detector::new()
                .with_backend(Backend::Flex)
                .fallback_report()
                .is_none()
        );
    }

    #[test]
    fn analyze_each_fails_blank_texts_in_place() {
        let texts = ["Real text here.", "   ", "", "More real text."];
        let results = Detector::new().analyze_each(&texts);
        assert_eq!(results.len(), 4);
        assert!(results[0].is_ok());
        assert_eq!(results[1].as_ref().err(), Some(&Error::EmptyInput));
        assert_eq!(results[2].as_ref().err(), Some(&Error::EmptyInput));
        let alone = analyze("More real text.").unwrap();
        let batched = results[3].as_ref().unwrap();
        assert!((alone.ai_probability() - batched.ai_probability()).abs() < 1e-5);
        assert!(Detector::new().analyze_each::<&str>(&[]).is_empty());
    }

    #[test]
    fn analyze_batch_is_all_or_nothing() {
        let detector = Detector::new();
        assert!(detector.analyze_batch(&["Real text here.", "   "]).is_err());
        assert!(detector.analyze_batch::<&str>(&[]).is_err());
        assert_eq!(detector.analyze_batch(&["One.", "Two."]).unwrap().len(), 2);
    }

    #[test]
    fn blank_text_is_an_error() {
        assert!(analyze("").is_err());
        assert!(analyze("   \n\t  ").is_err());
    }

    #[test]
    fn batch_matches_single() {
        // The concurrent batch path and the single path must agree exactly.
        let long = "This sentence repeats to span multiple chunks of the encoding. ".repeat(80);
        let texts = ["Short text.", long.as_str()];
        let batched = Detector::new().analyze_batch(&texts).unwrap();
        for (text, from_batch) in texts.iter().zip(&batched) {
            let alone = analyze(text).unwrap();
            assert!((alone.ai_probability() - from_batch.ai_probability()).abs() < 1e-5);
            assert_eq!(alone.num_chunks(), from_batch.num_chunks());
        }
    }

    #[test]
    fn strategy_overrides_fill_the_rest_from_the_resolved_backend() {
        use std::num::NonZeroUsize;

        use tuning::{Concurrency, Strategy};

        let backend = Detector::new().backend_info().backend;
        let default = pipeline::strategy_for(backend);

        assert_eq!(
            Detector::new()
                .with_strategy_overrides(None, None)
                .strategy_for(backend),
            None
        );
        let two = NonZeroUsize::new(2);
        assert_eq!(
            Detector::new()
                .with_strategy_overrides(two, None)
                .strategy_for(backend),
            Some(Strategy::new(2, default.concurrency))
        );
        assert_eq!(
            Detector::new()
                .with_strategy_overrides(None, Some(Concurrency::Concurrent))
                .strategy_for(backend),
            Some(Strategy::new(
                default.docs_per_forward,
                Concurrency::Concurrent
            ))
        );
    }

    #[test]
    fn backend_default_strategies_match_the_benchmark_policy() {
        use tuning::{Concurrency, Strategy};

        assert_eq!(
            pipeline::strategy_for(Backend::Flex),
            Strategy::new(1, Concurrency::Concurrent)
        );
        assert_eq!(
            pipeline::strategy_for(Backend::Metal),
            Strategy::new(64, Concurrency::Sequential)
        );
        for backend in [Backend::Cuda, Backend::Rocm, Backend::Wgpu, Backend::Vulkan] {
            assert_eq!(
                pipeline::strategy_for(backend),
                Strategy::new(8, Concurrency::Sequential),
                "{} default strategy",
                backend.name()
            );
        }
    }

    #[test]
    fn flex_backend_can_be_selected_explicitly() {
        let info = Detector::new().with_backend(Backend::Flex).backend_info();
        assert_eq!(info.backend, Backend::Flex);
        assert_eq!(info.device, "flex");
    }

    #[test]
    fn every_strategy_gives_the_single_document_answer() {
        use tuning::{Concurrency, Strategy};

        // GPU kernels pick different reduction orders for different batch shapes, so their
        // scores drift further between strategies than the CPU's.
        const BATCHING_TOLERANCE: f32 = if cfg!(accelerated) { 1e-3 } else { 1e-5 };

        // Grouped passes pad documents to the longest in their group and may reorder them by
        // length; the results must still be the single-document ones, in input order.
        let long =
            "Grouping puts this long document next to short ones in a padded pass. ".repeat(60);
        let texts = [
            "Short one.",
            long.as_str(),
            "   ",
            "Another short document of a different length entirely.",
            "Mid-length text that spans a little more than the shortest ones do here.",
        ];
        let alone: Vec<_> = texts.iter().map(|t| analyze(t).ok()).collect();
        for strategy in [
            Strategy::SEQUENTIAL,
            Strategy::new(1, Concurrency::Concurrent),
            Strategy::new(2, Concurrency::Sequential),
            Strategy::new(3, Concurrency::Concurrent),
            Strategy::new(usize::MAX, Concurrency::Sequential),
        ] {
            let grouped = Detector::new().with_strategy(strategy).analyze_each(&texts);
            for (i, (want, got)) in alone.iter().zip(&grouped).enumerate() {
                match (want, got) {
                    (None, Err(Error::EmptyInput)) => {}
                    (Some(want), Ok(got)) => {
                        assert!(
                            approx::abs_diff_eq!(
                                want.ai_probability(),
                                got.ai_probability(),
                                epsilon = BATCHING_TOLERANCE
                            ),
                            "{strategy:?} text {i}: {} vs {}",
                            want.ai_probability(),
                            got.ai_probability()
                        );
                        assert_eq!(want.num_chunks(), got.num_chunks(), "{strategy:?} text {i}");
                        for (k, (w, g)) in want.chunks().iter().zip(got.chunks()).enumerate() {
                            assert!(
                                approx::abs_diff_eq!(
                                    w.ai_probability(),
                                    g.ai_probability(),
                                    epsilon = BATCHING_TOLERANCE
                                ),
                                "{strategy:?} text {i} chunk {k}: {} vs {}",
                                w.ai_probability(),
                                g.ai_probability()
                            );
                        }
                    }
                    other => panic!("{strategy:?} text {i}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn long_documents_use_every_chunk() {
        // ~24 tokens * 150 ≈ 3600 tokens, past one 8-chunk (2048-token) window: the dynamic chunk
        // axis must grow instead of truncating.
        let long = "The quick brown fox jumps over the lazy dog while contemplating \
                    the nature of statistical language models and their outputs. "
            .repeat(150);
        let analysis = analyze(&long).unwrap();
        assert!(analysis.num_chunks() > 8, "got {}", analysis.num_chunks());
        assert!(analysis.chunk_dispersion().is_some());
        assert!(!analysis.warnings().truncated);
    }

    #[test]
    fn chunks_and_hotspots_are_slices_of_the_input() {
        let text =
            "Each sentence here adds a handful of tokens to the running document. ".repeat(300);
        let analysis = analyze(&text).unwrap();
        let chunks = analysis.chunks();
        assert_eq!(chunks.len(), analysis.num_chunks());
        let mut previous_end = 0;
        for chunk in &chunks {
            assert_eq!(chunk.text(), &text[chunk.range().clone()]);
            assert!(chunk.range().start >= previous_end);
            previous_end = chunk.range().end;
        }
        for spot in analysis.hotspots() {
            assert_eq!(spot.text(), &text[spot.range().clone()]);
        }
        // Chunks tile the text apart from at most the whitespace the cleaner trimmed.
        assert!(chunks[0].range().start < 2 && text.len() - previous_end < 2);
    }

    #[test]
    fn a_text_that_cleans_to_nothing_still_has_one_empty_chunk() {
        // `""` (two quote characters) is non-blank but cleans to nothing: the model's slot-0 rule
        // still yields one chunk score, so one (empty) chunk must match it.
        let analysis = analyze("\"\"").unwrap();
        assert_eq!(analysis.num_chunks(), 1);
        assert_eq!(analysis.chunks().len(), 1);
    }

    #[test]
    fn ranges_stay_on_character_boundaries_for_multi_byte_text() {
        let texts = [
            "日本語のテキストです。".repeat(300),
            "Emoji 🚀🙂 and accents é à ü ñ, mixed with ASCII. ".repeat(200),
            "Line one\r\nLine two\r\n".repeat(300),
        ];
        for text in &texts {
            let analysis = analyze(text).unwrap();
            let mut end = 0;
            for chunk in analysis.chunks() {
                let range = chunk.range().clone();
                assert!(text.is_char_boundary(range.start) && text.is_char_boundary(range.end));
                assert!(range.start >= end, "chunks overlap");
                assert_eq!(chunk.text(), &text[range.clone()]);
                end = range.end;
            }
            let mut end = 0;
            for spot in analysis.hotspots() {
                let range = spot.range().clone();
                assert!(text.is_char_boundary(range.start) && text.is_char_boundary(range.end));
                assert!(range.start >= end, "hotspots overlap");
                assert_eq!(spot.text(), &text[range.clone()]);
                end = range.end;
            }
        }
    }
}
