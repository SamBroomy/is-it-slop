//! Python bindings for AI text detection inference.
//!
//! Exposes the `is-it-slop` inference pipeline to Python via `PyO3`, mirroring the Rust crate's
//! `analyze`, `analyze_batch`, `analyze_each`, and `classify` API. Offsets are character
//! (code point) indices, matching Python string slicing.

use std::{num::NonZeroUsize, ops::Range};

use is_it_slop::{
    Analysis, Backend, CpuFallback, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, Detector, Error,
    MIN_JUDGED_TOKENS, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, Threshold, available_backends,
    decision::{BRANCH_SPLIT_GAP, MIXED_MIN_SHARE},
    offsets::Cursor,
    tuning::Concurrency,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyString},
};

/// Raw Rust-backed analysis result wrapped by the Python `Analysis` dataclass.
#[pyclass(frozen)]
#[derive(Debug, Clone)]
struct AnalysisResult {
    #[pyo3(get)]
    human_probability: f32,
    #[pyo3(get)]
    ai_probability: f32,
    #[pyo3(get)]
    structure_ai_probability: f32,
    #[pyo3(get)]
    word_choice_ai_probability: f32,
    #[pyo3(get)]
    branch_gap: f32,
    #[pyo3(get)]
    classification: &'static str,
    #[pyo3(get)]
    basis: &'static str,
    #[pyo3(get)]
    strength: &'static str,
    #[pyo3(get)]
    chunk_count: usize,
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
    truncation: Option<Truncation>,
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
    spans: Option<Vec<Span>>,
    #[pyo3(get)]
    top_ai_sentences: Vec<SentenceScore>,
    #[pyo3(get)]
    threshold: Option<f64>,
    #[pyo3(get)]
    token_probabilities: Vec<f32>,
}

/// How much of a too-long text the model read.
#[pyclass(frozen)]
#[derive(Debug, Clone)]
struct Truncation {
    #[pyo3(get)]
    tokens_read: usize,
    #[pyo3(get)]
    chars_read: usize,
    #[pyo3(get)]
    chars_total: usize,
}

#[pymethods]
impl Truncation {
    fn __repr__(&self) -> String {
        format!(
            "Truncation(tokens_read={}, chars_read={}, chars_total={})",
            self.tokens_read, self.chars_read, self.chars_total
        )
    }
}

/// One 256-token chunk the model scored.
#[pyclass(frozen)]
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

/// A sentence-aligned stretch of the text decoded as AI-written, AI-assisted, or human-written.
#[pyclass(frozen)]
#[derive(Debug, Clone)]
struct Span {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    label: &'static str,
    #[pyo3(get)]
    tokens: usize,
    #[pyo3(get)]
    ai_probability: f32,
}

#[pymethods]
impl Span {
    fn __repr__(&self) -> String {
        format!(
            "Span({}..{}, {}, ai={:.3})",
            self.start, self.end, self.label, self.ai_probability
        )
    }
}

/// One sentence scored by the pre-CRF token head.
#[pyclass(frozen)]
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
        let mut cursor = Cursor::new(analysis.text());
        let chunks = analysis
            .chunks()
            .iter()
            .map(|chunk| {
                let Range { start, end } = cursor.range(chunk.range());
                Chunk {
                    start: start.char,
                    end: end.char,
                    ai_probability: chunk.ai_probability(),
                }
            })
            .collect();
        let spans = spans.then(|| {
            analysis
                .spans()
                .iter()
                .map(|span| {
                    let Range { start, end } = cursor.range(span.range());
                    Span {
                        start: start.char,
                        end: end.char,
                        label: span.label().as_str(),
                        tokens: span.tokens(),
                        ai_probability: span.ai_probability(),
                    }
                })
                .collect()
        });
        let top_ai_sentences = analysis
            .top_ai_sentences(top_sentences)
            .iter()
            .map(|sentence| {
                let Range { start, end } = cursor.range(sentence.range());
                SentenceScore {
                    start: start.char,
                    end: end.char,
                    tokens: sentence.tokens(),
                    ai_probability: sentence.ai_probability(),
                }
            })
            .collect();
        Self {
            human_probability: analysis.human_probability(),
            ai_probability: analysis.ai_probability(),
            structure_ai_probability: branches.structure_ai_probability(),
            word_choice_ai_probability: branches.word_choice_ai_probability(),
            branch_gap: branches.gap(),
            classification: analysis.classification().as_str(),
            basis: analysis.basis().as_str(),
            strength: analysis.strength().as_str(),
            chunk_count: analysis.chunk_count(),
            chunk_dispersion: analysis.chunk_dispersion(),
            token_count: analysis.token_count(),
            is_short_text: warnings.short_text,
            is_mixed_content: warnings.mixed_content,
            is_truncated: warnings.truncated,
            truncation: analysis.truncation().map(|cut| Truncation {
                tokens_read: cut.tokens_read,
                chars_read: cut.chars_read,
                chars_total: cut.chars_total,
            }),
            ai_share: shares.ai(),
            ai_assisted_share: shares.ai_assisted(),
            human_share: shares.human(),
            raw_token_ai_mean: analysis.raw_token_ai_mean(),
            chunks,
            spans,
            top_ai_sentences,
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

/// The backend and device a call with the given options runs on.
#[pyclass(frozen, from_py_object)]
#[derive(Debug, Clone)]
struct BackendInfo {
    #[pyo3(get)]
    backend: &'static str,
    #[pyo3(get)]
    device: String,
}

#[pymethods]
impl BackendInfo {
    fn __repr__(&self) -> String {
        format!("BackendInfo({}, {})", self.backend, self.device)
    }
}

/// What the accelerator fallback did after a runtime device failure.
#[pyclass(frozen, from_py_object)]
#[derive(Debug, Clone)]
struct FallbackReport {
    #[pyo3(get)]
    backend: &'static str,
    #[pyo3(get)]
    failures: u64,
    #[pyo3(get)]
    cpu_groups: u64,
    #[pyo3(get)]
    consecutive_failures: u32,
    #[pyo3(get)]
    last_error: Option<String>,
    #[pyo3(get)]
    retry_in_ms: Option<f64>,
    summary: String,
}

#[pymethods]
impl FallbackReport {
    fn __str__(&self) -> String {
        self.summary.clone()
    }
}

/// `EmptyInput` and backend choice are the caller's to fix; device failures are not.
fn analysis_error(error: &Error) -> PyErr {
    match error {
        Error::EmptyInput | Error::BackendUnavailable { .. } => {
            PyValueError::new_err(error.to_string())
        }
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// The keyword options that build a [`Detector`]; each `None` keeps the library default or reads
/// its `IS_IT_SLOP_*` environment variable.
#[derive(Debug, Default)]
struct Options {
    threshold: Option<f64>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: Option<bool>,
}

fn resolve_backend(backend: Option<&str>) -> PyResult<Backend> {
    match backend {
        Some(name) => name.parse::<Backend>().map_err(value_error),
        None => Ok(Backend::from_env()
            .map_err(value_error)?
            .unwrap_or_default()),
    }
}

fn detector_for_backend(backend: Option<&str>) -> PyResult<Detector> {
    Detector::new()
        .with_backend(resolve_backend(backend)?)
        .map_err(|e| analysis_error(&e))
}

impl Options {
    fn detector(&self) -> PyResult<Detector> {
        let cpu_fallback = match self.cpu_fallback {
            Some(true) => CpuFallback::Enabled,
            Some(false) => CpuFallback::Disabled,
            None => CpuFallback::from_env()
                .map_err(value_error)?
                .unwrap_or_default(),
        };
        let mut detector =
            detector_for_backend(self.backend.as_deref())?.with_cpu_fallback(cpu_fallback);
        if let Some(threshold) = self.threshold {
            let threshold = Threshold::try_from(threshold).map_err(value_error)?;
            detector = detector.with_threshold(threshold);
        }
        if let Some(docs) = self.docs_per_forward {
            let docs = NonZeroUsize::new(docs).ok_or_else(|| {
                PyValueError::new_err("docs_per_forward must be an integer of at least 1, got 0")
            })?;
            detector = detector.with_docs_per_forward(docs);
        }
        if let Some(concurrent) = self.concurrent {
            detector = detector.with_concurrency(Concurrency::from(concurrent));
        }
        Ok(detector)
    }
}

// The first device probe (`available_backends`, `Detector::with_backend`) initialises the driver,
// which can take seconds, so every detector is built inside `py.detach`, like inference.

#[pyfunction(name = "available_backends")]
fn available_backends_py(py: Python<'_>) -> Vec<&'static str> {
    py.detach(|| {
        available_backends()
            .into_iter()
            .map(Backend::as_str)
            .collect()
    })
}

/// A bare `str` or `bytes` is an iterable too, and would silently score one text per character.
fn collect_texts(iterable: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if iterable.is_instance_of::<PyString>() || iterable.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "texts must be an iterable of str, not a single str or bytes; use analyze() for one text",
        ));
    }
    iterable.try_iter()?.map(|item| item?.extract()).collect()
}

#[pyfunction]
#[pyo3(signature = (*, backend=None))]
fn backend_info(py: Python<'_>, backend: Option<&str>) -> PyResult<BackendInfo> {
    let info = py.detach(|| detector_for_backend(backend))?.backend_info();
    Ok(BackendInfo {
        backend: info.backend.as_str(),
        device: info.device,
    })
}

#[pyfunction]
#[pyo3(signature = (*, backend=None))]
fn fallback_report(py: Python<'_>, backend: Option<&str>) -> PyResult<Option<FallbackReport>> {
    let report = py
        .detach(|| detector_for_backend(backend))?
        .fallback_report();
    Ok(report.map(|report| FallbackReport {
        summary: report.to_string(),
        backend: report.backend.as_str(),
        failures: report.failures,
        cpu_groups: report.cpu_groups,
        consecutive_failures: report.consecutive_failures,
        last_error: report.last_error,
        retry_in_ms: report.retry_in.map(|retry| retry.as_secs_f64() * 1000.0),
    }))
}

#[pyfunction]
#[pyo3(signature = (*, backend=None, cpu_fallback=None))]
fn warm_up(py: Python<'_>, backend: Option<String>, cpu_fallback: Option<bool>) -> PyResult<()> {
    let options = Options {
        backend,
        cpu_fallback,
        ..Options::default()
    };
    py.detach(|| {
        options
            .detector()?
            .warm_up()
            .map_err(|e| analysis_error(&e))
    })
}

#[pyfunction]
#[pyo3(signature = (text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, spans=false, top_sentences=0))]
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "PyO3 takes each keyword-only Python argument as its own parameter"
)]
fn analyze(
    py: Python<'_>,
    text: &str,
    threshold: Option<f64>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: Option<bool>,
    spans: bool,
    top_sentences: usize,
) -> PyResult<AnalysisResult> {
    let options = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
    };
    py.detach(|| {
        let analysis = options
            .detector()?
            .analyze(text)
            .map_err(|e| analysis_error(&e))?;
        Ok(AnalysisResult::from_analysis(
            &analysis,
            spans,
            top_sentences,
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None))]
fn classify(
    py: Python<'_>,
    text: &str,
    threshold: Option<f64>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: Option<bool>,
) -> PyResult<&'static str> {
    let options = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
    };
    py.detach(|| {
        options
            .detector()?
            .classify(text)
            .map(is_it_slop::Classification::as_str)
            .map_err(|e| analysis_error(&e))
    })
}

#[pyfunction]
#[pyo3(signature = (texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, spans=false, top_sentences=0))]
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "PyO3 takes each keyword-only Python argument as its own parameter"
)]
fn analyze_batch(
    py: Python<'_>,
    texts: &Bound<'_, PyAny>,
    threshold: Option<f64>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: Option<bool>,
    spans: bool,
    top_sentences: usize,
) -> PyResult<Vec<AnalysisResult>> {
    let options = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
    };
    let texts = collect_texts(texts)?;
    if texts.is_empty() {
        return Err(PyValueError::new_err(
            "texts must contain at least one text",
        ));
    }
    py.detach(|| {
        let analyses = options.detector()?.analyze_batch(&texts).map_err(|error| {
            // The core rejects the batch before scoring anything, so a blank text is the
            // cause; point at the first.
            let blank = matches!(error, Error::EmptyInput)
                .then(|| texts.iter().position(|text| text.trim().is_empty()))
                .flatten();
            match blank {
                Some(index) => PyValueError::new_err(format!(
                    "text {index} is blank; use analyze_each to keep blank texts as None"
                )),
                None => analysis_error(&error),
            }
        })?;
        Ok(analyses
            .iter()
            .map(|analysis| AnalysisResult::from_analysis(analysis, spans, top_sentences))
            .collect())
    })
}

#[pyfunction]
#[pyo3(signature = (texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, spans=false, top_sentences=0))]
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "PyO3 takes each keyword-only Python argument as its own parameter"
)]
fn analyze_each(
    py: Python<'_>,
    texts: &Bound<'_, PyAny>,
    threshold: Option<f64>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: Option<bool>,
    spans: bool,
    top_sentences: usize,
) -> PyResult<Vec<Option<AnalysisResult>>> {
    let options = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
    };
    let texts = collect_texts(texts)?;
    py.detach(|| {
        let detector = options.detector()?;
        if texts.is_empty() {
            return Ok(Vec::new());
        }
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
    use is_it_slop_cli::{Cli, InstallSource, dispatch, init_logging};

    init_logging();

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
    m.add("MIN_JUDGED_TOKENS", MIN_JUDGED_TOKENS)?;
    m.add("MIXED_MIN_SHARE", MIXED_MIN_SHARE)?;
    m.add("BRANCH_SPLIT_GAP", BRANCH_SPLIT_GAP)?;

    m.add_class::<AnalysisResult>()?;
    m.add_class::<Chunk>()?;
    m.add_class::<Span>()?;
    m.add_class::<SentenceScore>()?;
    m.add_class::<Truncation>()?;
    m.add_class::<BackendInfo>()?;
    m.add_class::<FallbackReport>()?;
    m.add_function(wrap_pyfunction!(warm_up, m)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(fallback_report, m)?)?;
    m.add_function(wrap_pyfunction!(available_backends_py, m)?)?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    m.add_function(wrap_pyfunction!(classify, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_batch, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_each, m)?)?;
    m.add_function(wrap_pyfunction!(cli_main, m)?)?;

    Ok(())
}
