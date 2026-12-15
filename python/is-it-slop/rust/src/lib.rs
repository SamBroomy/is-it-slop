//! Python bindings for AI text detection inference.
//!
//! Exposes the `is-it-slop` inference pipeline to Python via `PyO3`, mirroring the Rust crate's
//! `analyze`, `analyze_batch`, `analyze_each`, and `classify` API.

use std::num::NonZeroUsize;

use is_it_slop::{
    Analysis, BRANCH_SPLIT_GAP, Backend, CpuFallback, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD,
    Detector, Error, MIXED_MIN_SHARE, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, Threshold, Verdict,
    WarmupPolicy, available_backends, tuning::Concurrency,
};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Raw Rust-backed analysis result wrapped by the Python `Analysis` dataclass.
#[pyclass(from_py_object)]
#[derive(Debug, Clone)]
struct AnalysisResult {
    #[pyo3(get)]
    human_probability: f32,
    #[pyo3(get)]
    ai_probability: f32,
    #[pyo3(get)]
    syntactic_ai_probability: f32,
    #[pyo3(get)]
    lexical_ai_probability: f32,
    #[pyo3(get)]
    branch_disagreement: f32,
    #[pyo3(get)]
    classification: String,
    #[pyo3(get)]
    basis: String,
    #[pyo3(get)]
    strength: String,
    #[pyo3(get)]
    num_chunks: usize,
    #[pyo3(get)]
    chunk_dispersion: Option<f32>,
    #[pyo3(get)]
    token_count: usize,
    #[pyo3(get)]
    is_short_text: bool,
    #[pyo3(get)]
    is_mixed_content: bool,
    #[pyo3(get)]
    is_truncated: bool,
    #[pyo3(get)]
    ai_share: f32,
    #[pyo3(get)]
    ai_assisted_share: f32,
    #[pyo3(get)]
    human_share: f32,
    #[pyo3(get)]
    raw_token_ai_mean: f32,
    #[pyo3(get)]
    chunks: Vec<Chunk>,
    #[pyo3(get)]
    hotspots: Option<Vec<Hotspot>>,
    #[pyo3(get)]
    top_ai_sentences: Vec<SentenceScore>,
    #[pyo3(get)]
    threshold: Option<f64>,
    #[pyo3(get)]
    token_probabilities: Vec<f32>,
}

/// One 256-token chunk the model scored.
#[pyclass(from_py_object)]
#[derive(Debug, Clone)]
struct Chunk {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    ai_probability: f32,
}

#[pymethods]
impl Chunk {
    fn __repr__(&self) -> String {
        format!(
            "Chunk({}..{}, ai={:.3})",
            self.start, self.end, self.ai_probability
        )
    }
}

impl Chunk {
    fn all(analysis: &Analysis<'_>) -> Vec<Self> {
        let text = analysis.text();
        let (mut byte, mut chars) = (0, 0);
        let mut chars_at = |to: usize| {
            chars += text[byte..to].chars().count();
            byte = to;
            chars
        };
        analysis
            .chunks()
            .iter()
            .map(|chunk| Self {
                start: chars_at(chunk.range().start),
                end: chars_at(chunk.range().end),
                ai_probability: chunk.ai_probability(),
            })
            .collect()
    }
}

/// A sentence-aligned stretch of the text decoded as AI-written, AI-assisted, or human-written.
#[pyclass(from_py_object)]
#[derive(Debug, Clone)]
struct Hotspot {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    verdict: String,
    #[pyo3(get)]
    tokens: usize,
    #[pyo3(get)]
    ai_probability: f32,
}

#[pymethods]
impl Hotspot {
    fn __repr__(&self) -> String {
        format!(
            "Hotspot({}..{}, {}, ai={:.3})",
            self.start, self.end, self.verdict, self.ai_probability
        )
    }
}

impl Hotspot {
    fn all(analysis: &Analysis<'_>) -> Vec<Self> {
        let text = analysis.text();
        let (mut byte, mut chars) = (0, 0);
        let mut chars_at = |to: usize| {
            chars += text[byte..to].chars().count();
            byte = to;
            chars
        };
        analysis
            .hotspots()
            .iter()
            .map(|spot| Self {
                start: chars_at(spot.range().start),
                end: chars_at(spot.range().end),
                verdict: match spot.verdict() {
                    Verdict::Ai => "AI",
                    Verdict::AiAssisted => "AI-assisted",
                    _ => "Human",
                }
                .to_owned(),
                tokens: spot.tokens(),
                ai_probability: spot.probability(),
            })
            .collect()
    }
}

/// One sentence scored by the pre-CRF token head.
#[pyclass(from_py_object)]
#[derive(Debug, Clone)]
struct SentenceScore {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    tokens: usize,
    #[pyo3(get)]
    ai_probability: f32,
}

#[pymethods]
impl SentenceScore {
    fn __repr__(&self) -> String {
        format!(
            "SentenceScore({}..{}, tokens={}, ai={:.3})",
            self.start, self.end, self.tokens, self.ai_probability
        )
    }
}

impl SentenceScore {
    fn top(analysis: &Analysis<'_>, limit: usize) -> Vec<Self> {
        if limit == 0 {
            return Vec::new();
        }
        let text = analysis.text();
        // Top sentences are sorted by score, not by position, so compute each character offset
        // from the start of the text.
        analysis
            .top_ai_sentences(limit)
            .into_iter()
            .map(|sent| {
                let range = sent.range();
                let start = text[..range.start].chars().count();
                let end = start + text[range.start..range.end].chars().count();
                Self {
                    start,
                    end,
                    tokens: sent.tokens(),
                    ai_probability: sent.ai_probability(),
                }
            })
            .collect()
    }
}

#[pymethods]
impl AnalysisResult {
    fn __repr__(&self) -> String {
        format!(
            "AnalysisResult(human={:.3}, ai={:.3}, class={})",
            self.human_probability, self.ai_probability, self.classification
        )
    }

    fn __str__(&self) -> String {
        format!(
            "{} (AI: {:.1}%)",
            self.classification,
            self.ai_probability * 100.0
        )
    }
}

impl AnalysisResult {
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "private builder; options are named at every call site"
    )]
    fn from_analysis(analysis: &Analysis<'_>, spans: bool, top_sentences: usize) -> Self {
        let shares = analysis.shares();
        let branches = analysis.branch_scores();
        let warnings = analysis.warnings();
        Self {
            human_probability: analysis.human_probability(),
            ai_probability: analysis.ai_probability(),
            syntactic_ai_probability: branches.syntactic_ai_probability(),
            lexical_ai_probability: branches.lexical_ai_probability(),
            branch_disagreement: branches.disagreement(),
            classification: analysis.classification().to_string(),
            basis: analysis.basis().to_string(),
            strength: analysis.strength().to_string(),
            num_chunks: analysis.num_chunks(),
            chunk_dispersion: analysis.chunk_dispersion(),
            token_count: analysis.token_count(),
            is_short_text: warnings.short_text,
            is_mixed_content: warnings.mixed_content,
            is_truncated: warnings.truncated,
            ai_share: shares.ai(),
            ai_assisted_share: shares.ai_assisted(),
            human_share: shares.human(),
            raw_token_ai_mean: analysis.raw_token_ai_mean(),
            chunks: Chunk::all(analysis),
            hotspots: spans.then(|| Hotspot::all(analysis)),
            top_ai_sentences: SentenceScore::top(analysis, top_sentences),
            // Shortest decimal form, so `threshold=0.3` reads back as 0.3 rather than the f32's
            // exact 0.30000001192092896.
            threshold: analysis.threshold().map(|t| {
                t.value()
                    .to_string()
                    .parse()
                    .expect("an f32's decimal form parses as an f64")
            }),
            token_probabilities: analysis.token_probabilities().to_vec(),
        }
    }
}

fn parse_threshold(threshold: f32) -> PyResult<Threshold> {
    Threshold::try_new(threshold)
        .map_err(|e| PyValueError::new_err(format!("Invalid threshold: {e}")))
}

fn parse_backend(backend: Option<&str>) -> PyResult<Backend> {
    let Some(name) = backend else {
        return Ok(Backend::Auto);
    };
    let backend: Backend = name
        .parse()
        .map_err(|error: is_it_slop::BackendParseError| PyValueError::new_err(error.to_string()))?;
    if backend != Backend::Auto && !available_backends().contains(&backend) {
        let names = available_backends()
            .iter()
            .map(|backend| backend.name())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(PyValueError::new_err(format!(
            "backend `{}` is unavailable; available backends: {names}",
            backend.name()
        )));
    }
    Ok(backend)
}

fn detector(
    threshold: Option<f32>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<&str>,
    cpu_fallback: CpuFallback,
    warmup: WarmupPolicy,
) -> PyResult<Detector> {
    let mut detector = Detector::new()
        .with_backend(parse_backend(backend)?)
        .with_cpu_fallback(cpu_fallback)
        .with_warmup_policy(warmup);
    if let Some(threshold) = threshold {
        detector = detector.with_threshold(parse_threshold(threshold)?);
    }
    let docs_per_forward = docs_per_forward
        .map(|n| {
            NonZeroUsize::new(n).ok_or_else(|| {
                PyValueError::new_err("Invalid docs_per_forward: must be at least 1, got 0")
            })
        })
        .transpose()?;
    Ok(detector.with_strategy_overrides(docs_per_forward, concurrent.map(Concurrency::from)))
}

#[pyfunction(name = "available_backends")]
fn available_backends_py() -> Vec<String> {
    available_backends()
        .into_iter()
        .map(|backend| backend.name().to_owned())
        .collect()
}

fn analysis_error(error: &Error) -> PyErr {
    match error {
        Error::EmptyInput => {
            PyValueError::new_err("Input text is empty. Please provide a non-empty string.")
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

fn collect_texts(iterable: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    iterable.try_iter()?.map(|item| item?.extract()).collect()
}

#[pyfunction]
fn warm_up(py: Python<'_>) {
    py.detach(|| {
        Detector::new().warm_up();
    });
}

#[pyfunction]
#[pyo3(signature = (text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=true, wait_for_device=false, spans=false, top_sentences=0))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "a keyword-only Python flag; the Python wrapper names it at every call"
)]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts each keyword-only argument by value for the Python signature"
)]
fn analyze(
    py: Python<'_>,
    text: &str,
    threshold: Option<f32>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: bool,
    wait_for_device: bool,
    spans: bool,
    top_sentences: usize,
) -> PyResult<AnalysisResult> {
    let fallback = if cpu_fallback {
        CpuFallback::Enabled
    } else {
        CpuFallback::Disabled
    };
    let warmup = if wait_for_device {
        WarmupPolicy::WaitForDevice
    } else {
        WarmupPolicy::AllowCpu
    };
    let detector = detector(
        threshold,
        docs_per_forward,
        concurrent,
        backend.as_deref(),
        fallback,
        warmup,
    )?;
    py.detach(|| {
        let analysis = detector.analyze(text).map_err(|e| analysis_error(&e))?;
        Ok(AnalysisResult::from_analysis(
            &analysis,
            spans,
            top_sentences,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=true, wait_for_device=false))]
#[expect(
    clippy::fn_params_excessive_bools,
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts the keyword-only Python arguments by value"
)]
fn classify(
    py: Python<'_>,
    text: &str,
    threshold: Option<f32>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: bool,
    wait_for_device: bool,
) -> PyResult<String> {
    let fallback = if cpu_fallback {
        CpuFallback::Enabled
    } else {
        CpuFallback::Disabled
    };
    let warmup = if wait_for_device {
        WarmupPolicy::WaitForDevice
    } else {
        WarmupPolicy::AllowCpu
    };
    let detector = detector(
        threshold,
        docs_per_forward,
        concurrent,
        backend.as_deref(),
        fallback,
        warmup,
    )?;
    py.detach(|| {
        detector
            .classify(text)
            .map(|c| c.to_string())
            .map_err(|e| analysis_error(&e))
    })
}

#[pyfunction]
#[pyo3(signature = (texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=true, wait_for_device=false, spans=false, top_sentences=0))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "a keyword-only Python flag; the Python wrapper names it at every call"
)]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts each keyword-only argument by value for the Python signature"
)]
fn analyze_batch(
    py: Python<'_>,
    texts: &Bound<'_, PyAny>,
    threshold: Option<f32>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: bool,
    wait_for_device: bool,
    spans: bool,
    top_sentences: usize,
) -> PyResult<Vec<AnalysisResult>> {
    let fallback = if cpu_fallback {
        CpuFallback::Enabled
    } else {
        CpuFallback::Disabled
    };
    let warmup = if wait_for_device {
        WarmupPolicy::WaitForDevice
    } else {
        WarmupPolicy::AllowCpu
    };
    let detector = detector(
        threshold,
        docs_per_forward,
        concurrent,
        backend.as_deref(),
        fallback,
        warmup,
    )?;
    let texts = collect_texts(texts)?;
    if texts.is_empty() {
        return Err(PyValueError::new_err(
            "Input texts must be a non-empty list",
        ));
    }
    py.detach(|| {
        let analyses = detector
            .analyze_batch(&texts)
            .map_err(|e| analysis_error(&e))?;
        Ok(analyses
            .iter()
            .map(|analysis| AnalysisResult::from_analysis(analysis, spans, top_sentences))
            .collect())
    })
}

#[pyfunction]
#[pyo3(signature = (texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=true, wait_for_device=false, spans=false, top_sentences=0))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "a keyword-only Python flag; the Python wrapper names it at every call"
)]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts each keyword-only argument by value for the Python signature"
)]
fn analyze_each(
    py: Python<'_>,
    texts: &Bound<'_, PyAny>,
    threshold: Option<f32>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: bool,
    wait_for_device: bool,
    spans: bool,
    top_sentences: usize,
) -> PyResult<Vec<Option<AnalysisResult>>> {
    let fallback = if cpu_fallback {
        CpuFallback::Enabled
    } else {
        CpuFallback::Disabled
    };
    let warmup = if wait_for_device {
        WarmupPolicy::WaitForDevice
    } else {
        WarmupPolicy::AllowCpu
    };
    let detector = detector(
        threshold,
        docs_per_forward,
        concurrent,
        backend.as_deref(),
        fallback,
        warmup,
    )?;
    let texts = collect_texts(texts)?;
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    py.detach(|| {
        detector
            .analyze_each(&texts)
            .into_iter()
            .map(|result| match result {
                Ok(analysis) => Ok(Some(AnalysisResult::from_analysis(
                    &analysis,
                    spans,
                    top_sentences,
                ))),
                Err(Error::EmptyInput) => Ok(None),
                Err(other) => Err(analysis_error(&other)),
            })
            .collect()
    })
}

/// CLI entry point for Python console scripts.
#[pyfunction]
fn cli_main(py: Python<'_>) -> PyResult<()> {
    use clap::Parser;
    use is_it_slop_cli::{Cli, dispatch, install_source::InstallSource};

    // `sys.argv` rather than `std::env::args()`, which is empty in an extension module on musl.
    // Its first element is the script, which clap takes as the binary name.
    let argv: Vec<String> = py.import("sys")?.getattr("argv")?.extract()?;

    let cli = Cli::try_parse_from(&argv).map_err(|e| {
        let _ = e.print();
        PyErr::new::<pyo3::exceptions::PySystemExit, _>(e.exit_code())
    })?;

    // The executable is the interpreter, so the environment `sys.prefix` points into says how the
    // package was installed.
    let prefix: String = py.import("sys")?.getattr("prefix")?.extract()?;
    let source = || InstallSource::python(std::path::Path::new(&prefix));

    match py.detach(|| dispatch(&cli, source)) {
        0 => Ok(()),
        code => Err(PyErr::new::<pyo3::exceptions::PySystemExit, _>(i32::from(
            code,
        ))),
    }
}

#[pymodule]
#[pyo3(name = "_is_it_slop_rust_bindings")]
fn bindings(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("DOC_AI_THRESHOLD", DOC_AI_THRESHOLD)?;
    m.add("DOC_HUMAN_THRESHOLD", DOC_HUMAN_THRESHOLD)?;
    m.add("MODEL_VERSION", MODEL_VERSION)?;
    m.add("SHORT_TEXT_WARNING_TOKENS", SHORT_TEXT_WARNING_TOKENS)?;
    m.add("MIXED_MIN_SHARE", MIXED_MIN_SHARE)?;
    m.add("BRANCH_SPLIT_GAP", BRANCH_SPLIT_GAP)?;

    m.add_class::<AnalysisResult>()?;
    m.add_class::<Chunk>()?;
    m.add_class::<Hotspot>()?;
    m.add_class::<SentenceScore>()?;
    m.add_function(wrap_pyfunction!(warm_up, m)?)?;
    m.add_function(wrap_pyfunction!(available_backends_py, m)?)?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    m.add_function(wrap_pyfunction!(classify, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_batch, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_each, m)?)?;
    m.add_function(wrap_pyfunction!(cli_main, m)?)?;

    Ok(())
}
