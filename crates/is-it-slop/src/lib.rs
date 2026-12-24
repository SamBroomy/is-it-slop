//! # is-it-slop
//!
//! Detects AI-generated text. A small convolutional network scores BPE tokens, run with Burn on
//! the CPU or an accelerator. The model is embedded in the binary.
//!
//! ## Features
//!
//! - `flex-simd` (default): SIMD kernels for the CPU backend, which is always compiled.
//! - `parallel` (default): rayon for batch inference and preprocessing. Turn it off for
//!   single-threaded targets such as wasm32.
//! - `serde`: `Serialize` on the types an [`Analysis`] returns, and `Deserialize` on the enums and
//!   settings you pass in.
//! - `cuda`, `rocm`, `metal`, `wgpu`, `vulkan`: accelerator backends, chosen at run time; see
//!   [`Backend`] and [`available_backends`]. They suit different platforms, so `--all-features` is
//!   not a valid build.
//! - `apple-amx`: Apple AMX matrix instructions for the CPU backend; no effect off aarch64.
//!
//! Only the features above are supported; any others are internal.
//!
//! ## Limits
//!
//! Texts are read in 256-token chunks, up to 256 chunks (65,536 tokens) and 4 MiB of input per
//! text. [`Analysis::truncation`] reports how much of a longer text was read. Texts under
//! [`MIN_JUDGED_TOKENS`] tokens are [`Classification::Uncertain`] unless a [`Threshold`] is set.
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
//! share of tokens that read as AI or human, the stretches behind them ([`Analysis::spans`],
//! [`Analysis::chunks`]) and [`Warnings`] on how far to trust it. Asking for those views costs
//! nothing extra and never tokenizes again.
//!
//! ## Custom binary threshold
//!
//! By default [`Detector::new`] gives a four-way classification (`Human`, `AI`, `Mixed`,
//! `Uncertain`) using [`DOC_HUMAN_THRESHOLD`] and [`DOC_AI_THRESHOLD`]. A custom [`Threshold`]
//! collapses it to a binary `Human` or `AI`.
//!
//! ```rust
//! use is_it_slop::{Detector, Threshold};
//!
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
//! never reads the environment itself; a host that honours `IS_IT_SLOP_BACKEND` and
//! `IS_IT_SLOP_CPU_FALLBACK` (as the CLI and the language bindings do) reads them with
//! [`Backend::from_env`] and [`CpuFallback::from_env`].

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

// Compiles the README's snippet as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

use std::num::NonZeroUsize;

pub use analysis::{Analysis, Chunk, MIN_JUDGED_TOKENS, Truncation, Warnings};
pub use backend::{Backend, BackendInfo, available_backends};
pub use calibration::BranchScores;
pub use classification::{Basis, Classification, Strength};
pub use error::{Error, Result};
pub use is_it_slop_model::pretrained::{
    DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS,
};
use resolved::Resolved;
pub use settings::{BACKEND_ENV, CPU_FALLBACK_ENV, CpuFallback, EnvError, ParseError};
pub use threshold::{Threshold, ThresholdError};
pub use tokens::{SentenceScore, Span, SpanLabel, TokenShares};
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
    pub use crate::pipeline::{Concurrency, Strategy};
}

/// What a process's accelerator fallback did after a runtime device failure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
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
/// On an accelerated build with [`Backend::Auto`], each call runs on Flex or on the device: one
/// with enough work prepares the device on the calling thread first, and later calls use the device
/// at once.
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

    /// Override the calibrated four-way classification with a binary threshold (`AI` if
    /// `ai_probability >= threshold`, else `Human`); see [`Threshold`].
    #[must_use]
    pub const fn with_threshold(mut self, threshold: Threshold) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// The explicit binary threshold override, or `None` for calibrated four-way classifications.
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

    /// Put `docs_per_forward` documents in each forward pass instead of the backend's own number;
    /// see [`tuning`]. Applies to passes on the resolved backend, not to calls [`Backend::Auto`]
    /// scores on Flex. Name the device with [`Detector::with_backend`] to keep every call on it.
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
        let default = Strategy::for_backend(self.resolved.backend);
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
    /// Returns [`Error::DeviceInit`] if the accelerator fails to prepare. A failed preparation is
    /// not retried in this process. An automatically selected accelerator still scores on Flex
    /// afterwards (with [`CpuFallback::Enabled`]).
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
        if texts.is_empty() || first_blank(texts).is_some() {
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
    ///   back (an explicit backend or [`CpuFallback::Disabled`]);
    /// - [`Error::Device`] when a forward pass fails under [`CpuFallback::Disabled`], for each text
    ///   in that pass.
    #[must_use]
    pub fn analyze_each<'t, T: AsRef<str>>(&self, texts: &'t [T]) -> Vec<Result<Analysis<'t>>> {
        let texts: Vec<&str> = texts.iter().map(AsRef::as_ref).collect();
        self.analyze_strs(&texts)
    }

    fn analyze_strs<'t>(&self, texts: &[&'t str]) -> Vec<Result<Analysis<'t>>> {
        let valid: Vec<&str> = texts.iter().copied().filter(|t| !is_blank(t)).collect();
        let mut scored = if valid.is_empty() {
            Vec::new()
        } else {
            pipeline::infer_each(
                &valid,
                &self.resolved,
                self.strategy_override(),
                self.cpu_fallback,
            )
        }
        .into_iter();
        texts
            .iter()
            .map(|&text| {
                if is_blank(text) {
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

/// Whether `text` is empty or only whitespace, which the analysis functions reject with
/// [`Error::EmptyInput`].
fn is_blank(text: &str) -> bool {
    text.trim().is_empty()
}

/// The index of the first blank text (empty or only whitespace) in `texts`, if any.
///
/// [`Detector::analyze_batch`] rejects a batch with such a text before scoring anything, so a
/// caller can use this to say which one.
#[must_use]
pub fn first_blank<T: AsRef<str>>(texts: &[T]) -> Option<usize> {
    texts.iter().position(|text| is_blank(text.as_ref()))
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

    fn batch_tolerance(backend: Backend) -> f32 {
        match backend {
            Backend::Flex => 1e-6,
            Backend::Wgpu | Backend::Vulkan | Backend::Metal => 5e-3,
            _ => 1e-5,
        }
    }

    #[test]
    fn the_threshold_only_changes_the_classification() {
        let text = "This is a test text";
        let backend = available_backends()[0];
        let base = Detector::new().with_backend(backend).unwrap();
        let default = base.analyze(text).unwrap();
        let strict = base
            .clone()
            .with_threshold(Threshold::new(1.0))
            .analyze(text)
            .unwrap();
        assert!((default.ai_probability() - strict.ai_probability()).abs() < f32::EPSILON);
        assert_eq!(strict.classification(), Classification::Human);
        assert_eq!(
            base.with_threshold(Threshold::new(0.0))
                .classify(text)
                .unwrap(),
            Classification::Ai
        );
    }

    #[test]
    fn default_detector_uses_calibrated_four_way_classification() {
        assert!(Detector::new().threshold().is_none());
        assert_eq!(
            Detector::new()
                .with_threshold(Threshold::new(0.7))
                .threshold(),
            Some(Threshold::new(0.7))
        );
        assert_eq!(Detector::new().cpu_fallback(), CpuFallback::Enabled);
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
    fn blank_input_error_says_whitespace_counts() {
        assert_eq!(
            Error::EmptyInput.to_string(),
            "input text is empty or only whitespace"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn chunks_spans_and_sentences_serialize() {
        let text = "This is a test text. It has a few sentences in it. Here is another one.";
        let analysis = Detector::new().analyze(text).unwrap();
        let chunks = serde_json::to_value(analysis.chunks()).unwrap();
        assert_eq!(chunks[0]["range"]["start"], 0);
        assert!(chunks[0]["ai_probability"].is_number());
        let spans = serde_json::to_value(analysis.spans()).unwrap();
        assert!(spans[0]["label"].is_string());
        assert!(spans[0]["range"]["end"].is_number());
        let sentences = serde_json::to_value(analysis.top_ai_sentences(1)).unwrap();
        assert!(sentences[0]["text"].is_string());
    }

    #[test]
    fn analyze_each_fails_blank_texts_in_place() {
        let texts = ["Real text here.", "   ", "", "More real text."];
        let backend = available_backends()[0];
        let detector = Detector::new().with_backend(backend).unwrap();
        let results = detector.analyze_each(&texts);
        assert_eq!(results.len(), 4);
        results[0].as_ref().unwrap();
        assert_eq!(results[1].as_ref().err(), Some(&Error::EmptyInput));
        assert_eq!(results[2].as_ref().err(), Some(&Error::EmptyInput));
        let alone = detector.analyze("More real text.").unwrap();
        let batched = results[3].as_ref().unwrap();
        let tol = batch_tolerance(backend);
        assert!(
            (alone.ai_probability() - batched.ai_probability()).abs() < tol,
            "alone={} batched={} (tol={tol:e})",
            alone.ai_probability(),
            batched.ai_probability()
        );
        assert!(detector.analyze_each::<&str>(&[]).is_empty());
    }

    #[test]
    fn analyze_batch_is_all_or_nothing() {
        let detector = Detector::new();
        detector
            .analyze_batch(&["Real text here.", "   "])
            .unwrap_err();
        detector.analyze_batch::<&str>(&[]).unwrap_err();
        assert_eq!(detector.analyze_batch(&["One.", "Two."]).unwrap().len(), 2);
    }

    #[test]
    fn first_blank_names_the_text_the_batch_rejects() {
        assert_eq!(first_blank(&["a", "  ", ""]), Some(1));
        assert_eq!(first_blank(&["a", "b"]), None);
        assert_eq!(first_blank::<&str>(&[]), None);
    }

    #[test]
    fn blank_text_is_an_error() {
        analyze("").unwrap_err();
        analyze("   \n\t  ").unwrap_err();
    }

    #[test]
    fn batch_matches_single() {
        // The concurrent batch path and the single path must agree exactly on one backend; naming
        // the most preferred backend keeps both on it, as Flex results differ from a GPU's.
        let long = "This sentence repeats to span multiple chunks of the encoding. ".repeat(80);
        let texts = ["Short text.", long.as_str()];
        let backend = available_backends()[0];
        let detector = Detector::new().with_backend(backend).unwrap();
        let batched = detector.analyze_batch(&texts).unwrap();
        let tol = batch_tolerance(backend);
        for (text, from_batch) in texts.iter().zip(&batched) {
            let alone = detector.analyze(text).unwrap();
            assert!(
                (alone.ai_probability() - from_batch.ai_probability()).abs() < tol,
                "alone={} batched={} (tol={tol:e})",
                alone.ai_probability(),
                from_batch.ai_probability()
            );
            assert_eq!(alone.chunk_count(), from_batch.chunk_count());
        }
    }

    #[test]
    fn strategy_settings_fill_the_rest_from_the_resolved_backend() {
        use tuning::Concurrency;

        let default = Strategy::for_backend(Detector::new().backend_info().backend);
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
            Strategy::for_backend(Backend::Flex),
            Strategy::new(docs(1), Concurrency::Concurrent)
        );
        for backend in [
            Backend::Metal,
            Backend::Cuda,
            Backend::Rocm,
            Backend::Wgpu,
            Backend::Vulkan,
        ] {
            assert_eq!(
                Strategy::for_backend(backend),
                Strategy::new(docs(32), Concurrency::Sequential),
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
                        assert_eq!(
                            want.chunk_count(),
                            got.chunk_count(),
                            "{strategy:?} text {i}"
                        );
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
        assert!(analysis.chunk_count() > 8, "got {}", analysis.chunk_count());
        assert!(analysis.chunk_dispersion().is_some());
        assert!(!analysis.warnings().truncated);
        assert_eq!(analysis.truncation(), None);
    }

    #[test]
    fn texts_past_the_chunk_cap_report_how_much_was_read() {
        let chunk_cap_tokens = is_it_slop_preprocessing::encoder::MAX_CHUNKS_PER_DOCUMENT * 256;
        let long = "Every sentence in this text adds a few more tokens to read. ".repeat(10_000);
        let analysis = analyze(&long).unwrap();
        assert!(analysis.warnings().truncated);
        let cut = analysis.truncation().unwrap();
        assert_eq!(cut.tokens_read, analysis.token_count());
        assert!(cut.tokens_read <= chunk_cap_tokens);
        assert!(cut.tokens_read > chunk_cap_tokens - 256);
        assert_eq!(cut.chars_total, long.chars().count());
        assert!(0 < cut.chars_read && cut.chars_read < cut.chars_total);
    }

    #[test]
    fn chunks_and_spans_are_slices_of_the_input() {
        let text =
            "Each sentence here adds a handful of tokens to the running document. ".repeat(300);
        let analysis = analyze(&text).unwrap();
        let chunks = analysis.chunks();
        assert_eq!(chunks.len(), analysis.chunk_count());
        let mut previous_end = 0;
        for chunk in &chunks {
            assert_eq!(chunk.text(), &text[chunk.range().clone()]);
            assert!(chunk.range().start >= previous_end);
            previous_end = chunk.range().end;
        }
        for span in analysis.spans() {
            assert_eq!(span.text(), &text[span.range().clone()]);
        }
        // Chunks tile the text apart from at most the whitespace the cleaner trimmed.
        assert!(chunks[0].range().start < 2 && text.len() - previous_end < 2);
    }

    #[test]
    fn a_text_that_cleans_to_nothing_still_has_one_empty_chunk() {
        // `""` (two quote characters) is non-blank but cleans to nothing: the model's slot-0 rule
        // still yields one chunk score, so one (empty) chunk must match it.
        let analysis = analyze("\"\"").unwrap();
        assert_eq!(analysis.chunk_count(), 1);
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
            for span in analysis.spans() {
                let range = span.range().clone();
                assert!(text.is_char_boundary(range.start) && text.is_char_boundary(range.end));
                assert!(range.start >= end, "spans overlap");
                assert_eq!(span.text(), &text[range.clone()]);
                end = range.end;
            }
        }
    }
}
