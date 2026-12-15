//! Native Node.js (N-API) bindings for `is-it-slop`.
//!
//! Uses `is-it-slop`'s `flex-simd` and `parallel` (`rayon`) features for native single-document
//! and multi-threaded batch inference. All string offsets are UTF-16 code units matching
//! JavaScript's `String.prototype.slice`.

#![expect(
    clippy::missing_const_for_fn,
    reason = "N-API exports are called from Node.js across FFI"
)]
#![expect(
    clippy::needless_pass_by_value,
    reason = "napi-derive requires owned parameters for JS-to-Rust conversions"
)]

use std::num::NonZeroUsize;

use is_it_slop::{
    Analysis, BRANCH_SPLIT_GAP, Backend, Basis, Classification, CpuFallback, DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD, Detector, Error, MIXED_MIN_SHARE, MODEL_VERSION,
    SHORT_TEXT_WARNING_TOKENS, Strength, Threshold, Verdict, WarmupPolicy,
    available_backends as slop_available, tuning::Concurrency,
};
use napi::bindgen_prelude::Result as NapiResult;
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
    /// Inference backend name (`"auto"`, `"flex"`, `"cuda"`, ...); unset keeps the default.
    pub backend: Option<String>,
    /// Whether a runtime accelerator failure falls back to Flex; unset keeps the default (`true`).
    pub cpu_fallback: Option<bool>,
    /// Whether to wait for the accelerator before scoring; unset keeps the default (`false`).
    pub wait_for_device: Option<bool>,
    /// Whether to include CRF sentence-aligned hotspots.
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
pub struct NativeHotspot {
    /// Start offset in UTF-16 code units.
    pub start: u32,
    /// End offset in UTF-16 code units.
    pub end: u32,
    /// Span verdict (`"Human"`, `"AI-assisted"`, or `"AI"`).
    pub verdict: String,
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

/// Full document analysis result serialized as a plain JS object.
#[derive(Debug)]
#[napi(object)]
pub struct NativeAnalysis {
    /// Calibrated document AI probability.
    pub ai_probability: f64,
    /// Complement `1.0 - ai_probability`.
    pub human_probability: f64,
    /// Syntactic branch AI probability.
    pub syntactic_ai_probability: f64,
    /// Lexical branch AI probability.
    pub lexical_ai_probability: f64,
    /// Absolute gap between syntactic and lexical branch scores.
    pub branch_disagreement: f64,
    /// Top-level classification (`"Human"`, `"AI"`, `"Mixed"`, `"Uncertain"`).
    pub classification: String,
    /// Decision basis (`"score"`, `"spans"`, `"contradiction"`, `"threshold"`).
    pub basis: String,
    /// Decision margin (`"clear"` or `"close"`).
    pub strength: String,
    /// Number of sliding windows scored.
    pub num_chunks: u32,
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
    /// True when both human and AI spans exceed `MIXED_MIN_SHARE`.
    pub is_mixed_content: bool,
    /// True when the document exceeded the maximum window cap.
    pub is_truncated: bool,
    /// Per-window scores.
    pub chunks: Vec<NativeChunk>,
    /// Optional CRF hotspots (`Some` when `spans = true`).
    pub hotspots: Option<Vec<NativeHotspot>>,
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

fn classification_label(c: Classification) -> &'static str {
    match c {
        Classification::Human => "Human",
        Classification::AI => "AI",
        Classification::Mixed => "Mixed",
        _ => "Uncertain",
    }
}

fn basis_label(b: Basis) -> &'static str {
    match b {
        Basis::Score => "score",
        Basis::Spans => "spans",
        Basis::Contradiction => "contradiction",
        _ => "threshold",
    }
}

fn strength_label(s: Strength) -> &'static str {
    match s {
        Strength::Clear => "clear",
        _ => "close",
    }
}

fn verdict_label(v: Verdict) -> &'static str {
    match v {
        Verdict::Human => "Human",
        Verdict::AiAssisted => "AI-assisted",
        _ => "AI",
    }
}

fn to_native_analysis(analysis: &Analysis<'_>, opts: &NativeAnalyzeOptions) -> NativeAnalysis {
    let spans = opts.spans.unwrap_or(false);
    let top_sentences = usize::try_from(opts.top_sentences.unwrap_or(0)).unwrap_or(0);
    let text = analysis.text();
    let branches = analysis.branch_scores();
    let shares = analysis.shares();
    let warnings = analysis.warnings();

    let (mut byte, mut utf16) = (0usize, 0usize);
    let mut to_u16 = |to: usize| {
        utf16 += text[byte..to].chars().map(char::len_utf16).sum::<usize>();
        byte = to;
        utf16
    };
    let chunks = analysis
        .chunks()
        .into_iter()
        .map(|chunk| {
            let start = to_u32(to_u16(chunk.range().start));
            let end = to_u32(to_u16(chunk.range().end));
            let ai_probability = f64::from(chunk.ai_probability());
            NativeChunk {
                start,
                end,
                ai_probability,
                human_probability: 1.0 - ai_probability,
            }
        })
        .collect();

    let hotspots = spans.then(|| {
        let (mut b, mut u) = (0usize, 0usize);
        let mut advance = |to: usize| {
            u += text[b..to].chars().map(char::len_utf16).sum::<usize>();
            b = to;
            u
        };
        analysis
            .hotspots()
            .into_iter()
            .map(|spot| {
                let start = to_u32(advance(spot.range().start));
                let end = to_u32(advance(spot.range().end));
                NativeHotspot {
                    start,
                    end,
                    verdict: verdict_label(spot.verdict()).to_owned(),
                    tokens: to_u32(spot.tokens()),
                    ai_probability: f64::from(spot.probability()),
                }
            })
            .collect()
    });

    let top_ai_sentences = if top_sentences > 0 {
        analysis
            .top_ai_sentences(top_sentences)
            .into_iter()
            .map(|sent| {
                let r = sent.range();
                let start: usize = text[..r.start].chars().map(char::len_utf16).sum();
                let end = start
                    + text[r.start..r.end]
                        .chars()
                        .map(char::len_utf16)
                        .sum::<usize>();
                NativeSentenceScore {
                    start: to_u32(start),
                    end: to_u32(end),
                    tokens: to_u32(sent.tokens()),
                    ai_probability: f64::from(sent.ai_probability()),
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let ai_probability = f64::from(analysis.ai_probability());
    NativeAnalysis {
        ai_probability,
        human_probability: 1.0 - ai_probability,
        syntactic_ai_probability: f64::from(branches.syntactic_ai_probability()),
        lexical_ai_probability: f64::from(branches.lexical_ai_probability()),
        branch_disagreement: f64::from(branches.disagreement()),
        classification: classification_label(analysis.classification()).to_owned(),
        basis: basis_label(analysis.basis()).to_owned(),
        strength: strength_label(analysis.strength()).to_owned(),
        num_chunks: to_u32(analysis.num_chunks()),
        chunk_dispersion: analysis.chunk_dispersion().map(f64::from),
        token_count: to_u32(analysis.token_count()),
        ai_share: f64::from(shares.ai()),
        ai_assisted_share: f64::from(shares.ai_assisted()),
        human_share: f64::from(shares.human()),
        raw_token_ai_mean: f64::from(analysis.raw_token_ai_mean()),
        is_short_text: warnings.short_text,
        is_mixed_content: warnings.mixed_content,
        is_truncated: warnings.truncated,
        chunks,
        hotspots,
        top_ai_sentences,
        // Shortest decimal form, so `threshold: 0.3` reads back as 0.3 (as in the WASM package)
        // rather than the f32's exact 0.30000001192092896.
        threshold: analysis.threshold().map(|t| {
            t.value()
                .to_string()
                .parse()
                .expect("an f32's decimal form parses as an f64")
        }),
        token_probabilities: analysis
            .token_probabilities()
            .iter()
            .copied()
            .map(f64::from)
            .collect(),
    }
}

fn parse_backend(name: Option<&str>) -> NapiResult<Backend> {
    let Some(name) = name else {
        return Ok(Backend::Auto);
    };
    let backend: Backend = name
        .parse()
        .map_err(|error: is_it_slop::BackendParseError| {
            napi::Error::from_reason(error.to_string())
        })?;
    if backend != Backend::Auto && !slop_available().contains(&backend) {
        let names = slop_available()
            .iter()
            .map(|backend| backend.name())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(napi::Error::from_reason(format!(
            "backend `{}` is unavailable; available backends: {names}",
            backend.name()
        )));
    }
    Ok(backend)
}

fn detector(opts: &NativeAnalyzeOptions) -> NapiResult<Detector> {
    let cpu_fallback = if opts.cpu_fallback == Some(false) {
        CpuFallback::Disabled
    } else {
        CpuFallback::Enabled
    };
    let warmup = if opts.wait_for_device == Some(true) {
        WarmupPolicy::WaitForDevice
    } else {
        WarmupPolicy::AllowCpu
    };
    let mut detector = Detector::new()
        .with_backend(parse_backend(opts.backend.as_deref())?)
        .with_cpu_fallback(cpu_fallback)
        .with_warmup_policy(warmup);
    if let Some(t) = opts.threshold {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "JS numbers are f64; validated threshold in [0.0, 1.0] narrows cleanly to f32"
        )]
        let thr = Threshold::try_new(t as f32)
            .map_err(|e| napi::Error::from_reason(format!("invalid threshold: {e}")))?;
        detector = detector.with_threshold(thr);
    }
    let docs_per_forward = opts
        .docs_per_forward
        .map(|n| {
            NonZeroUsize::new(usize::try_from(n).unwrap_or(usize::MAX)).ok_or_else(|| {
                napi::Error::from_reason("invalid docsPerForward: must be at least 1, got 0")
            })
        })
        .transpose()?;
    Ok(detector.with_strategy_overrides(docs_per_forward, opts.concurrent.map(Concurrency::from)))
}

/// Return the inference backends this build can run on this machine.
#[must_use]
#[napi]
pub fn available_backends() -> Vec<String> {
    slop_available()
        .into_iter()
        .map(|backend| backend.name().to_owned())
        .collect()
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
    f64::from(DOC_AI_THRESHOLD)
}

/// Return the calibrated document human threshold.
#[must_use]
#[napi]
pub fn doc_human_threshold() -> f64 {
    f64::from(DOC_HUMAN_THRESHOLD)
}

/// Return the token-count threshold below which `isShortText` is set.
#[must_use]
#[napi]
pub fn short_text_warning_tokens() -> u32 {
    u32::try_from(SHORT_TEXT_WARNING_TOKENS).expect("SHORT_TEXT_WARNING_TOKENS fits u32")
}

/// Return the minimum span share required for `Mixed`.
#[must_use]
#[napi]
pub fn mixed_min_share() -> f64 {
    f64::from(MIXED_MIN_SHARE)
}

/// Return the branch-disagreement threshold that flags `Uncertain` via contradiction.
#[must_use]
#[napi]
pub fn branch_split_gap() -> f64 {
    f64::from(BRANCH_SPLIT_GAP)
}

/// Eagerly load the embedded model and tokenizer.
#[napi]
pub fn warm_up() {
    Detector::new().warm_up();
}

/// Analyze each text in parallel using rayon, returning `None` for blank entries.
#[napi]
pub fn analyze_each_native(
    texts: Vec<String>,
    options: Option<NativeAnalyzeOptions>,
) -> NapiResult<Vec<Option<NativeAnalysis>>> {
    let opts = options.unwrap_or_default();
    let detector = detector(&opts)?;
    let mut out = Vec::with_capacity(texts.len());
    for result in detector.analyze_each(&texts) {
        match result {
            Ok(analysis) => out.push(Some(to_native_analysis(&analysis, &opts))),
            Err(Error::EmptyInput) => out.push(None),
            Err(other) => return Err(napi::Error::from_reason(other.to_string())),
        }
    }
    Ok(out)
}

/// Run the command-line tool on `argv` (the program name first) and return its exit code. The
/// `is-it-slop` executable that npm links calls this.
#[napi]
#[must_use]
pub fn cli_main(argv: Vec<String>) -> u32 {
    use clap::Parser;
    use is_it_slop_cli::{
        Cli, dispatch,
        install_source::{InstallSource, Manager},
    };

    match Cli::try_parse_from(argv) {
        Ok(cli) => u32::from(dispatch(&cli, || InstallSource::Managed(Manager::Npm))),
        Err(error) => {
            let _ = error.print();
            u32::try_from(error.exit_code()).unwrap_or(2)
        }
    }
}
