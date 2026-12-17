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
//!
//! ## Backends and the environment
//!
//! [`Detector::with_backend`] checks the backend once, when the detector is built. The library
//! never reads the environment itself; a host that honours `IS_IT_SLOP_BACKEND`,
//! `IS_IT_SLOP_CPU_FALLBACK` and `IS_IT_SLOP_WARMUP` (as the CLI and the language bindings do)
//! reads them with [`Backend::from_env`], [`CpuFallback::from_env`] and
//! [`WarmupPolicy::from_env`].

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
mod model;
pub mod offsets;
mod pipeline;
mod resolved;
mod settings;
mod threshold;
mod tokens;

use std::num::NonZeroUsize;

pub use analysis::{Analysis, Chunk, Warnings};
pub use backend::{Backend, BackendInfo, available_backends};
pub use calibration::BranchScores;
pub use classification::{Basis, Classification, Strength};
pub use error::{Error, Result};
use is_it_slop_preprocessing::as_strs;
pub use model::{DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS};
use resolved::Resolved;
pub use settings::{
    BACKEND_ENV, CPU_FALLBACK_ENV, CpuFallback, EnvError, ParseError, WARMUP_ENV, WarmupPolicy,
};
pub use threshold::{Threshold, ThresholdError};
pub use tokens::{Hotspot, SentenceScore, TokenShares, Verdict};
use tuning::{Concurrency, Strategy};

/// The constants behind [`Analysis::classification`] and [`Analysis::strength`], beyond the
/// calibrated bands ([`DOC_HUMAN_THRESHOLD`], [`DOC_AI_THRESHOLD`]). They belong to the shipped
/// model and may change with it.
pub mod decision {
    pub use crate::{
        analysis::{MIXED_MIN_SHARE, STRENGTH_LOGIT_MARGIN, STRENGTH_SHARE_MARGIN},
        calibration::BRANCH_SPLIT_GAP,
    };
}

/// Scheduling knobs for tuning throughput on particular hardware. The defaults suit the selected
/// backend, and every setting gives the same predictions; only the time taken differs.
pub mod tuning {
    pub use crate::pipeline::{Concurrency, Strategy, default_strategy};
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
/// A `Detector` is configuration plus the backend it resolved to: the model is a process-wide
/// cache per backend, so detectors can be created freely, cloned, and shared across threads. The
/// classification [`Threshold`] only decides [`Analysis::classification`]; it never changes a
/// probability.
///
/// On an accelerated build, a large call starts preparing the device on a background thread.
/// Dropping the process's last detector waits for that thread, so exiting never tears the driver
/// down under it. Keep one detector for the life of the application: a temporary such as
/// `Detector::new().analyze(..)`, or the free [`analyze`], is often the last detector, so its drop
/// waits for warm-up the call started. A detector in a `static` is never dropped, so nothing waits
/// and exiting during warm-up can abort the process.
///
/// # Examples
///
/// ```rust
/// use is_it_slop::{Backend, Detector, Threshold};
///
/// let detector = Detector::new()
///     .with_backend(Backend::Flex)?
///     .with_threshold(Threshold::new(0.6));
/// let analysis = detector.analyze("Example text")?;
/// println!("{}", analysis.classification());
/// # Ok::<(), is_it_slop::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Detector {
    resolved: Resolved,
    threshold: Option<Threshold>,
    docs_per_forward: Option<NonZeroUsize>,
    concurrency: Option<Concurrency>,
    cpu_fallback: CpuFallback,
    warmup: WarmupPolicy,
    #[cfg(accelerated)]
    _live: engine::Live,
}

impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}

impl Detector {
    /// A detector using the shipped four-way calibrated bands, [`Backend::Auto`], and its
    /// backend's own scheduling. Picking the backend enumerates this host's devices once per
    /// process.
    #[must_use]
    pub fn new() -> Self {
        Self {
            resolved: Resolved::auto(),
            threshold: None,
            docs_per_forward: None,
            concurrency: None,
            cpu_fallback: CpuFallback::Enabled,
            warmup: WarmupPolicy::AllowCpu,
            #[cfg(accelerated)]
            _live: engine::Live::new(),
        }
    }

    /// Choose the inference backend; the default is [`Backend::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendUnavailable`] if `backend` is not compiled into this build or this
    /// host has no device for it.
    pub fn with_backend(mut self, backend: Backend) -> Result<Self> {
        self.resolved = Resolved::new(backend)?;
        Ok(self)
    }

    /// Override the calibrated four-way verdict with a binary threshold (`AI` if
    /// `ai_probability >= threshold`, else `Human`); see [`Threshold`].
    #[must_use]
    pub const fn with_threshold(mut self, threshold: Threshold) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// The explicit binary threshold override, or `None` for calibrated four-way verdicts.
    #[must_use]
    pub const fn threshold(&self) -> Option<Threshold> {
        self.threshold
    }

    /// Choose whether a runtime accelerator failure falls back to Flex; the default is
    /// [`CpuFallback::Enabled`].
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

    /// Put `docs_per_forward` documents in each forward pass instead of the backend's own number;
    /// see [`tuning`]. Applies to passes on the resolved backend, not to documents an accelerated
    /// build scores on Flex (small calls, or while the device prepares or after it failed). Add
    /// [`WarmupPolicy::WaitForDevice`] to keep every call on the device.
    #[must_use]
    pub const fn with_docs_per_forward(mut self, docs_per_forward: NonZeroUsize) -> Self {
        self.docs_per_forward = Some(docs_per_forward);
        self
    }

    /// Schedule forward passes with `concurrency` instead of the backend's own; see [`tuning`].
    /// Applies like [`Self::with_docs_per_forward`].
    #[must_use]
    pub const fn with_concurrency(mut self, concurrency: Concurrency) -> Self {
        self.concurrency = Some(concurrency);
        self
    }

    /// Both settings of `strategy` at once: [`Self::with_docs_per_forward`] and
    /// [`Self::with_concurrency`].
    #[must_use]
    pub const fn with_strategy(self, strategy: Strategy) -> Self {
        self.with_docs_per_forward(strategy.docs_per_forward())
            .with_concurrency(strategy.concurrency())
    }

    /// The scheduling this detector uses on its resolved backend.
    #[must_use]
    pub fn strategy(&self) -> Strategy {
        let default = pipeline::strategy_for(self.resolved.backend);
        Strategy::new(
            self.docs_per_forward
                .unwrap_or_else(|| default.docs_per_forward()),
            self.concurrency.unwrap_or_else(|| default.concurrency()),
        )
    }

    /// The strategy explicitly set, or `None` to use the backend's own.
    fn strategy_override(&self) -> Option<Strategy> {
        (self.docs_per_forward.is_some() || self.concurrency.is_some()).then(|| self.strategy())
    }

    /// The backend and device this detector resolved to.
    #[must_use]
    pub fn backend_info(&self) -> BackendInfo {
        self.resolved.info()
    }

    /// Prepare the resolved backend's model eagerly, blocking until an accelerator is ready.
    ///
    /// On Flex this loads the embedded CPU model. On an accelerator it loads the CPU model and
    /// waits for the accelerator's model and default-shape kernels, so later calls can use the
    /// device without the first-call start-up cost.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceInit`] if the accelerator fails to prepare. An automatically
    /// selected accelerator still scores on Flex afterwards (with [`CpuFallback::Enabled`]).
    pub fn warm_up(&self) -> Result<()> {
        #[cfg(accelerated)]
        if self.resolved.backend.is_accelerated() {
            let _ = model::flex_model();
            return engine::wait_for_device(&self.resolved);
        }
        let _ = model::model_for(self.resolved.backend);
        Ok(())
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
            reason = "accelerated builds read mutable fallback state"
        )
    )]
    pub fn fallback_report(&self) -> Option<FallbackReport> {
        #[cfg(accelerated)]
        {
            pipeline::fallback_report(self.resolved.backend)
        }
        #[cfg(not(accelerated))]
        {
            None
        }
    }

    /// Analyse one text.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyInput`] if `text` is blank, and the device errors described on
    /// [`Self::analyze_each`].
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
    /// Returns [`Error::EmptyInput`] if `texts` is empty or any text is blank, before anything is
    /// scored, and otherwise the first error [`Self::analyze_each`] gives; use
    /// [`Self::analyze_each`] for a result per text.
    pub fn analyze_batch<'t, T: AsRef<str>>(&self, texts: &'t [T]) -> Result<Vec<Analysis<'t>>> {
        if texts.is_empty() || texts.iter().any(|text| text.as_ref().trim().is_empty()) {
            return Err(Error::EmptyInput);
        }
        self.analyze_each(texts).into_iter().collect()
    }

    /// Analyse each text on its own, in input order. No texts give no results.
    ///
    /// A text fails in its place rather than failing the rest, so callers working through a
    /// stream can report it and carry on:
    /// - [`Error::EmptyInput`] for a blank text;
    /// - [`Error::DeviceInit`] when the accelerator fails to prepare and the detector may not fall
    ///   back (an explicit backend, [`WarmupPolicy::WaitForDevice`] or [`CpuFallback::Disabled`]);
    /// - [`Error::Device`] when a forward pass fails under [`CpuFallback::Disabled`], for each text
    ///   in that pass.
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
            pipeline::infer_each(
                &valid,
                &self.resolved,
                self.strategy_override(),
                self.cpu_fallback,
                self.warmup,
            )
        }
        .into_iter();
        texts
            .iter()
            .map(|&text| {
                if is_blank(&text) {
                    Err(Error::EmptyInput)
                } else {
                    scored
                        .next()
                        .expect("one result per non-blank text")
                        .map(|scored| Analysis::new(text, self.threshold, scored))
                }
            })
            .collect()
    }

    /// Classify one text.
    ///
    /// # Errors
    ///
    /// As [`Self::analyze`].
    pub fn classify<T: AsRef<str> + ?Sized>(&self, text: &T) -> Result<Classification> {
        self.analyze(text).map(|analysis| analysis.classification())
    }
}

/// [`Detector::analyze`] with the default detector.
///
/// # Errors
///
/// As [`Detector::analyze`].
pub fn analyze<T: AsRef<str> + ?Sized>(text: &T) -> Result<Analysis<'_>> {
    Detector::new().analyze(text)
}

/// [`Detector::classify`] with the default detector.
///
/// # Errors
///
/// As [`Detector::analyze`].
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
            Classification::Ai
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
                .unwrap()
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
        // The concurrent batch path and the single path must agree exactly on one backend; waiting
        // for the device keeps both off Flex, whose float results differ from a GPU's.
        let long = "This sentence repeats to span multiple chunks of the encoding. ".repeat(80);
        let texts = ["Short text.", long.as_str()];
        let detector = Detector::new().with_warmup_policy(WarmupPolicy::WaitForDevice);
        let batched = detector.analyze_batch(&texts).unwrap();
        for (text, from_batch) in texts.iter().zip(&batched) {
            let alone = detector.analyze(text).unwrap();
            assert!((alone.ai_probability() - from_batch.ai_probability()).abs() < 1e-5);
            assert_eq!(alone.num_chunks(), from_batch.num_chunks());
        }
    }

    #[test]
    fn strategy_settings_fill_the_rest_from_the_resolved_backend() {
        use tuning::Concurrency;

        let default = pipeline::strategy_for(Detector::new().backend_info().backend);
        assert_eq!(Detector::new().strategy_override(), None);
        assert_eq!(Detector::new().strategy(), default);
        let two = NonZeroUsize::new(2).unwrap();
        assert_eq!(
            Detector::new()
                .with_docs_per_forward(two)
                .strategy_override(),
            Some(Strategy::new(two, default.concurrency()))
        );
        assert_eq!(
            Detector::new()
                .with_concurrency(Concurrency::Concurrent)
                .strategy_override(),
            Some(Strategy::new(
                default.docs_per_forward(),
                Concurrency::Concurrent
            ))
        );
        let strategy = Strategy::new(two, Concurrency::Sequential);
        assert_eq!(Detector::new().with_strategy(strategy).strategy(), strategy);
    }

    #[test]
    fn backend_default_strategies_match_the_benchmark_policy() {
        use pipeline::Concurrency;

        let docs = |n| NonZeroUsize::new(n).unwrap();
        assert_eq!(
            pipeline::strategy_for(Backend::Flex),
            Strategy::new(docs(1), Concurrency::Concurrent)
        );
        assert_eq!(
            pipeline::strategy_for(Backend::Metal),
            Strategy::new(docs(64), Concurrency::Sequential)
        );
        for backend in [Backend::Cuda, Backend::Rocm, Backend::Wgpu, Backend::Vulkan] {
            assert_eq!(
                pipeline::strategy_for(backend),
                Strategy::new(docs(8), Concurrency::Sequential),
                "{backend} default strategy"
            );
        }
    }

    #[test]
    fn flex_backend_can_be_selected_explicitly() {
        let info = Detector::new()
            .with_backend(Backend::Flex)
            .unwrap()
            .backend_info();
        assert_eq!(info.backend, Backend::Flex);
        assert_eq!(info.device, "flex");
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn an_unavailable_backend_fails_when_the_detector_is_built() {
        assert!(matches!(
            Detector::new().with_backend(Backend::Cuda),
            Err(Error::BackendUnavailable {
                backend: Backend::Cuda,
                ..
            })
        ));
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
            Strategy::new(NonZeroUsize::new(1).unwrap(), Concurrency::Concurrent),
            Strategy::new(NonZeroUsize::new(2).unwrap(), Concurrency::Sequential),
            Strategy::new(NonZeroUsize::new(3).unwrap(), Concurrency::Concurrent),
            Strategy::new(
                NonZeroUsize::new(usize::MAX).unwrap(),
                Concurrency::Sequential,
            ),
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
