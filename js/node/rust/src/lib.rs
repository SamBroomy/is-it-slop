//! Native Node.js (N-API) bindings for `is-it-slop`.
//!
//! Uses `is-it-slop`'s `flex-simd` and `parallel` (`rayon`) features for native single-document
//! and multi-threaded batch inference. All string offsets are UTF-16 code units matching
//! JavaScript's `String.prototype.slice`.

#![expect(
    clippy::needless_pass_by_value,
    reason = "napi-derive requires owned parameters for JS-to-Rust conversions"
)]

use std::{num::NonZeroUsize, ops::Range};

use is_it_slop::{
    Analysis, Backend, CpuFallback, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, Detector, Error,
    MIN_JUDGED_TOKENS, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, Threshold,
    available_backends as slop_available,
    decision::{BRANCH_SPLIT_GAP, MIXED_MIN_SHARE},
    first_blank,
    offsets::Cursor,
    tuning::Concurrency,
};
use napi::{
    Env, Task,
    bindgen_prelude::{AsyncTask, Result as NapiResult},
};
use napi_derive::napi;

/// Options passed from JS into [`analyze_each_native`].
#[derive(Debug, Default)]
#[napi(object)]
pub struct NativeAnalyzeOptions {
    /// Optional binary threshold override in `[0.0, 1.0]`.
    pub threshold: Option<f64>,
    /// Texts per forward pass (at least `1`); unset keeps the library default.
    pub docs_per_forward: Option<u32>,
    /// Whether forward passes run on a thread pool; unset keeps the library default.
    pub concurrent: Option<bool>,
    /// Inference backend name (`"auto"`, `"flex"`, `"cuda"`, ...); unset reads
    /// `IS_IT_SLOP_BACKEND`.
    pub backend: Option<String>,
    /// Whether a runtime accelerator failure falls back to Flex; unset reads
    /// `IS_IT_SLOP_CPU_FALLBACK` (default `true`).
    pub cpu_fallback: Option<bool>,
    /// Whether to include CRF sentence-aligned spans.
    pub spans: Option<bool>,
    /// Maximum number of top AI-leaning sentences to include (`0` omits them).
    pub top_sentences: Option<u32>,
}

/// Sliding-window chunk score with UTF-16 offsets.
#[derive(Debug)]
#[napi(object)]
pub struct NativeChunk {
    /// Start offset in UTF-16 code units.
    pub start: u32,
    /// End offset in UTF-16 code units.
    pub end: u32,
    /// AI probability for this window.
    pub ai_probability: f64,
    /// Complement `1.0 - ai_probability`.
    pub human_probability: f64,
}

/// Sentence-aligned CRF span with UTF-16 offsets.
#[derive(Debug)]
#[napi(object)]
pub struct NativeSpan {
    /// Start offset in UTF-16 code units.
    pub start: u32,
    /// End offset in UTF-16 code units.
    pub end: u32,
    /// Span label (`"human"`, `"ai_assisted"` or `"ai"`).
    pub label: String,
    /// Number of tokens in this span.
    pub tokens: u32,
    /// Mean marginal AI probability over this span (`0.5 * P(AI-assisted) + P(AI)`).
    pub ai_probability: f64,
}

/// Ranked sentence score with UTF-16 offsets.
#[derive(Debug)]
#[napi(object)]
pub struct NativeSentenceScore {
    /// Start offset in UTF-16 code units.
    pub start: u32,
    /// End offset in UTF-16 code units.
    pub end: u32,
    /// Number of tokens in this sentence.
    pub tokens: u32,
    /// Mean AI probability over this sentence.
    pub ai_probability: f64,
}

/// How much of a too-long text the model read.
#[derive(Debug)]
#[napi(object)]
pub struct NativeTruncation {
    /// Tokens read.
    pub tokens_read: u32,
    /// Unicode code points from the start of the text that those tokens cover (not UTF-16 units).
    pub chars_read: u32,
    /// Unicode code points in the whole text (not UTF-16 units).
    pub chars_total: u32,
}

/// Full document analysis result serialized as a plain JS object.
#[derive(Debug)]
#[napi(object)]
pub struct NativeAnalysis {
    /// Calibrated document AI probability.
    pub ai_probability: f64,
    /// Complement `1.0 - ai_probability`.
    pub human_probability: f64,
    /// Structure branch AI probability.
    pub structure_ai_probability: f64,
    /// Word-choice branch AI probability.
    pub word_choice_ai_probability: f64,
    /// Absolute gap between the structure and word-choice branch scores.
    pub branch_gap: f64,
    /// Top-level classification (`"human"`, `"ai"`, `"mixed"` or `"uncertain"`).
    pub classification: String,
    /// Decision basis (`"score"`, `"spans"`, `"contradiction"`, `"threshold"`, `"too_short"`).
    pub basis: String,
    /// Decision margin (`"clear"` or `"close"`).
    pub strength: String,
    /// Number of sliding windows scored.
    pub chunk_count: u32,
    /// Standard deviation across chunk probabilities (`None` for single-chunk text).
    pub chunk_dispersion: Option<f64>,
    /// Total tokens scored.
    pub token_count: u32,
    /// Fraction of tokens classified as AI.
    pub ai_share: f64,
    /// Fraction of tokens classified as AI-assisted.
    pub ai_assisted_share: f64,
    /// Fraction of tokens classified as human.
    pub human_share: f64,
    /// Uncalibrated mean per-token AI probability.
    pub raw_token_ai_mean: f64,
    /// True when `token_count < SHORT_TEXT_WARNING_TOKENS`.
    pub is_short_text: bool,
    /// True when the token shares meet a `mixed` rule: human and AI (or AI-assisted) shares both
    /// at least `MIXED_MIN_SHARE`, or a large AI-assisted share with little outright AI.
    pub is_mixed_content: bool,
    /// True when the document exceeded the maximum window cap.
    pub is_truncated: bool,
    /// How much of the text the model read (`Some` when `is_truncated`).
    pub truncation: Option<NativeTruncation>,
    /// Per-window scores.
    pub chunks: Vec<NativeChunk>,
    /// Optional CRF spans (`Some` when `spans = true`).
    pub spans: Option<Vec<NativeSpan>>,
    /// Highest-scoring AI-leaning sentences.
    pub top_ai_sentences: Vec<NativeSentenceScore>,
    /// Binary threshold override the analysis was made with.
    pub threshold: Option<f64>,
    /// Per-token CRF AI probabilities, `token_count` long.
    pub token_probabilities: Vec<f64>,
}

fn to_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// An `f32` as the `f64` of its shortest decimal form, so `0.3` reads back as `0.3` rather than the
/// widened `0.30000001192092896`. The WASM package prints the same digits.
fn shortest(value: f32) -> f64 {
    value
        .to_string()
        .parse()
        .expect("an f32's decimal form parses as an f64")
}

fn to_native_analysis(analysis: &Analysis<'_>, opts: &NativeAnalyzeOptions) -> NativeAnalysis {
    let spans = opts.spans.unwrap_or(false);
    let top_sentences = usize::try_from(opts.top_sentences.unwrap_or(0)).unwrap_or(0);
    let text = analysis.text();
    let branches = analysis.branch_scores();
    let shares = analysis.shares();
    let warnings = analysis.warnings();

    let mut cursor = Cursor::new(text);
    let chunks = analysis
        .chunks()
        .iter()
        .map(|chunk| {
            let Range { start, end } = cursor.range(chunk.range());
            let ai_probability = chunk.ai_probability();
            NativeChunk {
                start: to_u32(start.utf16),
                end: to_u32(end.utf16),
                ai_probability: shortest(ai_probability),
                human_probability: shortest(1.0 - ai_probability),
            }
        })
        .collect();

    let spans = spans.then(|| {
        analysis
            .spans()
            .iter()
            .map(|span| {
                let Range { start, end } = cursor.range(span.range());
                NativeSpan {
                    start: to_u32(start.utf16),
                    end: to_u32(end.utf16),
                    label: span.label().as_str().to_owned(),
                    tokens: to_u32(span.tokens()),
                    ai_probability: shortest(span.ai_probability()),
                }
            })
            .collect()
    });

    let top_ai_sentences = analysis
        .top_ai_sentences(top_sentences)
        .iter()
        .map(|sentence| {
            let Range { start, end } = cursor.range(sentence.range());
            NativeSentenceScore {
                start: to_u32(start.utf16),
                end: to_u32(end.utf16),
                tokens: to_u32(sentence.tokens()),
                ai_probability: shortest(sentence.ai_probability()),
            }
        })
        .collect();

    let ai_probability = analysis.ai_probability();
    NativeAnalysis {
        ai_probability: shortest(ai_probability),
        human_probability: shortest(1.0 - ai_probability),
        structure_ai_probability: shortest(branches.structure_ai_probability()),
        word_choice_ai_probability: shortest(branches.word_choice_ai_probability()),
        branch_gap: shortest(branches.gap()),
        classification: analysis.classification().as_str().to_owned(),
        basis: analysis.basis().as_str().to_owned(),
        strength: analysis.strength().as_str().to_owned(),
        chunk_count: to_u32(analysis.chunk_count()),
        chunk_dispersion: analysis.chunk_dispersion().map(shortest),
        token_count: to_u32(analysis.token_count()),
        ai_share: shortest(shares.ai()),
        ai_assisted_share: shortest(shares.ai_assisted()),
        human_share: shortest(shares.human()),
        raw_token_ai_mean: shortest(analysis.raw_token_ai_mean()),
        is_short_text: warnings.short_text,
        is_mixed_content: warnings.mixed_content,
        is_truncated: warnings.truncated,
        truncation: analysis.truncation().map(|cut| NativeTruncation {
            tokens_read: to_u32(cut.tokens_read),
            chars_read: to_u32(cut.chars_read),
            chars_total: to_u32(cut.chars_total),
        }),
        chunks,
        spans,
        top_ai_sentences,
        threshold: analysis.threshold().map(|t| shortest(t.value())),
        token_probabilities: analysis
            .token_probabilities()
            .iter()
            .copied()
            .map(shortest)
            .collect(),
    }
}

fn reason(error: impl std::fmt::Display) -> napi::Error {
    napi::Error::from_reason(error.to_string())
}

fn invalid_arg(error: impl std::fmt::Display) -> napi::Error {
    napi::Error::new(napi::Status::InvalidArg, error.to_string())
}

fn resolve_backend(backend: Option<&str>) -> NapiResult<Backend> {
    match backend {
        Some(name) => name.parse::<Backend>().map_err(invalid_arg),
        None => Ok(Backend::from_env()
            .map_err(invalid_arg)?
            .unwrap_or_default()),
    }
}

fn detector_for_backend(backend: Option<&str>) -> NapiResult<Detector> {
    Detector::new()
        .with_backend(resolve_backend(backend)?)
        .map_err(invalid_arg)
}

/// The backend and fallback options, each from `opts` or else its `IS_IT_SLOP_*`
/// environment variable.
fn detector(opts: &NativeAnalyzeOptions) -> NapiResult<Detector> {
    let cpu_fallback = match opts.cpu_fallback {
        Some(true) => CpuFallback::Enabled,
        Some(false) => CpuFallback::Disabled,
        None => CpuFallback::from_env()
            .map_err(invalid_arg)?
            .unwrap_or_default(),
    };
    let mut detector =
        detector_for_backend(opts.backend.as_deref())?.with_cpu_fallback(cpu_fallback);
    if let Some(threshold) = opts.threshold {
        let threshold = Threshold::try_from(threshold).map_err(invalid_arg)?;
        detector = detector.with_threshold(threshold);
    }
    if let Some(docs) = opts.docs_per_forward {
        let docs = NonZeroUsize::new(usize::try_from(docs).expect("a u32 fits in usize"))
            .ok_or_else(|| invalid_arg("docsPerForward must be an integer of at least 1, got 0"))?;
        detector = detector.with_docs_per_forward(docs);
    }
    if let Some(concurrent) = opts.concurrent {
        detector = detector.with_concurrency(Concurrency::from(concurrent));
    }
    Ok(detector)
}

/// Return the inference backends this build can run on this host.
#[must_use]
#[napi]
pub fn available_backends() -> Vec<String> {
    slop_available()
        .into_iter()
        .map(|backend| backend.as_str().to_owned())
        .collect()
}

/// The backend and device a call with these options runs on.
#[derive(Debug)]
#[napi(object)]
pub struct NativeBackendInfo {
    /// Backend name, e.g. `"flex"` or `"cuda"`.
    pub backend: String,
    /// Device label, e.g. `"flex"` or `"cuda:0"`.
    pub device: String,
}

/// What the accelerator fallback did after a runtime device failure.
#[derive(Debug)]
#[napi(object)]
pub struct NativeFallbackReport {
    /// The accelerator that failed.
    pub backend: String,
    /// Failed accelerator forward passes since the process started.
    pub failures: f64,
    /// Groups scored on Flex because of a failure or cooldown.
    pub cpu_groups: f64,
    /// Consecutive failures still blocking the accelerator; `0` means it recovered.
    pub consecutive_failures: u32,
    /// First line of the most recent device error.
    pub last_error: Option<String>,
    /// Milliseconds until the next accelerator probe while cooling down.
    pub retry_in_ms: Option<f64>,
}

/// Return the backend and device a call with `options` runs on.
#[napi]
pub fn backend_info(options: Option<NativeAnalyzeOptions>) -> NapiResult<NativeBackendInfo> {
    let backend = options.as_ref().and_then(|o| o.backend.as_deref());
    let info = detector_for_backend(backend)?.backend_info();
    Ok(NativeBackendInfo {
        backend: info.backend.as_str().to_owned(),
        device: info.device,
    })
}

/// Return what the accelerator fallback has done in this process, or `null` if the device has not
/// failed.
#[napi]
pub fn fallback_report(
    options: Option<NativeAnalyzeOptions>,
) -> NapiResult<Option<NativeFallbackReport>> {
    let backend = options.as_ref().and_then(|o| o.backend.as_deref());
    #[expect(
        clippy::cast_precision_loss,
        reason = "event counts stay far below 2^53"
    )]
    let report = detector_for_backend(backend)?
        .fallback_report()
        .map(|report| NativeFallbackReport {
            backend: report.backend.as_str().to_owned(),
            failures: report.failures as f64,
            cpu_groups: report.cpu_groups as f64,
            consecutive_failures: report.consecutive_failures,
            last_error: report.last_error,
            retry_in_ms: report.retry_in.map(|retry| retry.as_secs_f64() * 1000.0),
        });
    Ok(report)
}

/// Return the embedded model version string.
#[must_use]
#[napi]
pub fn model_version() -> String {
    MODEL_VERSION.to_owned()
}

/// Return the calibrated document AI threshold.
#[must_use]
#[napi]
pub fn doc_ai_threshold() -> f64 {
    shortest(DOC_AI_THRESHOLD)
}

/// Return the calibrated document human threshold.
#[must_use]
#[napi]
pub fn doc_human_threshold() -> f64 {
    shortest(DOC_HUMAN_THRESHOLD)
}

/// Return the token-count threshold below which `isShortText` is set.
#[must_use]
#[napi]
pub fn short_text_warning_tokens() -> u32 {
    u32::try_from(SHORT_TEXT_WARNING_TOKENS).expect("SHORT_TEXT_WARNING_TOKENS fits u32")
}

/// Return the token count below which the default classification is `"uncertain"` with basis
/// `"too_short"`.
#[must_use]
#[napi]
pub fn min_judged_tokens() -> u32 {
    u32::try_from(MIN_JUDGED_TOKENS).expect("MIN_JUDGED_TOKENS fits u32")
}

/// Return the minimum token share of human and of AI text for a `mixed` classification.
#[must_use]
#[napi]
pub fn mixed_min_share() -> f64 {
    shortest(MIXED_MIN_SHARE)
}

/// Return the gap between the branch scores at which they count as split.
#[must_use]
#[napi]
pub fn branch_split_gap() -> f64 {
    shortest(BRANCH_SPLIT_GAP)
}

/// Prepare the model for the backend `options` select, blocking until an accelerator is ready.
#[napi]
pub fn warm_up(options: Option<NativeAnalyzeOptions>) -> NapiResult<()> {
    detector(&options.unwrap_or_default())?
        .warm_up()
        .map_err(reason)
}

fn analyze_each_with(
    texts: &[String],
    opts: &NativeAnalyzeOptions,
) -> NapiResult<Vec<Option<NativeAnalysis>>> {
    let detector = detector(opts)?;
    detector
        .analyze_each(texts)
        .into_iter()
        .map(|result| match result {
            Ok(analysis) => Ok(Some(to_native_analysis(&analysis, opts))),
            Err(Error::EmptyInput) => Ok(None),
            Err(other) => Err(reason(other)),
        })
        .collect()
}

/// The index of the first blank text, by the core's rule, so a batch can be refused before any
/// text is scored.
#[must_use]
#[napi]
pub fn first_blank_text(texts: Vec<String>) -> Option<u32> {
    first_blank(&texts).map(to_u32)
}

/// Analyze each text in parallel using rayon, returning `None` for blank entries.
#[napi]
pub fn analyze_each_native(
    texts: Vec<String>,
    options: Option<NativeAnalyzeOptions>,
) -> NapiResult<Vec<Option<NativeAnalysis>>> {
    analyze_each_with(&texts, &options.unwrap_or_default())
}

/// [`analyze_each_native`] on libuv's thread pool, so the event loop keeps running.
#[derive(Debug)]
pub struct AnalyzeEachTask {
    texts: Vec<String>,
    options: NativeAnalyzeOptions,
}

impl Task for AnalyzeEachTask {
    type JsValue = Vec<Option<NativeAnalysis>>;
    type Output = Vec<Option<NativeAnalysis>>;

    fn compute(&mut self) -> NapiResult<Self::Output> {
        analyze_each_with(&self.texts, &self.options)
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> NapiResult<Self::JsValue> {
        Ok(output)
    }
}

/// Analyze each text off the main thread; resolves like [`analyze_each_native`].
#[napi(ts_return_type = "Promise<(NativeAnalysis | null)[]>")]
#[must_use]
pub fn analyze_each_native_async(
    texts: Vec<String>,
    options: Option<NativeAnalyzeOptions>,
) -> AsyncTask<AnalyzeEachTask> {
    AsyncTask::new(AnalyzeEachTask {
        texts,
        options: options.unwrap_or_default(),
    })
}

/// Run the command-line tool on `argv` (the program name first) and return its exit code. The
/// `is-it-slop` executable that npm links calls this.
#[napi]
#[must_use]
pub fn cli_main(argv: Vec<String>) -> u32 {
    use clap::Parser;
    use is_it_slop_cli::{Cli, InstallSource, Manager, dispatch, init_logging};

    init_logging();
    match Cli::try_parse_from(argv) {
        Ok(cli) => u32::from(dispatch(&cli, || InstallSource::Managed(Manager::Npm))),
        Err(error) => {
            let _ = error.print();
            u32::try_from(error.exit_code()).unwrap_or(2)
        }
    }
}
