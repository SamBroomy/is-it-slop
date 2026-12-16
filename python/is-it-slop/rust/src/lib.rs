//! Python bindings for AI text detection inference.
//!
//! Exposes the `is-it-slop` inference pipeline to Python via `PyO3`, mirroring the Rust crate's
//! `analyze`, `analyze_batch`, `analyze_each`, and `classify` API. Offsets are character
//! (code point) indices, matching Python string slicing.

use std::{num::NonZeroUsize, sync::Mutex};

use is_it_slop::{
    Analysis, Backend, CpuFallback, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, Detector, Error,
    MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, Threshold, WarmupPolicy, available_backends,
    decision::{BRANCH_SPLIT_GAP, MIXED_MIN_SHARE},
    offsets::Cursor,
    tuning::Concurrency,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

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
    classification: &'static str,
    #[pyo3(get)]
    basis: &'static str,
    #[pyo3(get)]
    strength: &'static str,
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

/// A sentence-aligned stretch of the text decoded as AI-written, AI-assisted, or human-written.
#[pyclass(from_py_object)]
#[derive(Debug, Clone)]
struct Hotspot {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    verdict: &'static str,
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
                let (start, end) = cursor.range(chunk.range());
                Chunk {
                    start: start.char,
                    end: end.char,
                    ai_probability: chunk.ai_probability(),
                }
            })
            .collect();
        let hotspots = spans.then(|| {
            analysis
                .hotspots()
                .iter()
                .map(|spot| {
                    let (start, end) = cursor.range(spot.range());
                    Hotspot {
                        start: start.char,
                        end: end.char,
                        verdict: spot.verdict().as_str(),
                        tokens: spot.tokens(),
                        ai_probability: spot.probability(),
                    }
                })
                .collect()
        });
        let top_ai_sentences = analysis
            .top_ai_sentences(top_sentences)
            .iter()
            .map(|sentence| {
                let (start, end) = cursor.range(sentence.range());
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
            syntactic_ai_probability: branches.syntactic_ai_probability(),
            lexical_ai_probability: branches.lexical_ai_probability(),
            branch_disagreement: branches.disagreement(),
            classification: analysis.classification().as_str(),
            basis: analysis.basis().as_str(),
            strength: analysis.strength().as_str(),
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
            chunks,
            hotspots,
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

/// The backend and device a detector runs on.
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
    retry_in_seconds: Option<f64>,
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
    wait_for_device: Option<bool>,
}

impl Options {
    fn detector(&self) -> PyResult<Detector> {
        let backend = match self.backend.as_deref() {
            Some(name) => name.parse::<Backend>().map_err(value_error)?,
            None => Backend::from_env()
                .map_err(value_error)?
                .unwrap_or_default(),
        };
        let cpu_fallback = match self.cpu_fallback {
            Some(true) => CpuFallback::Enabled,
            Some(false) => CpuFallback::Disabled,
            None => CpuFallback::from_env()
                .map_err(value_error)?
                .unwrap_or_default(),
        };
        let warmup = match self.wait_for_device {
            Some(true) => WarmupPolicy::WaitForDevice,
            Some(false) => WarmupPolicy::AllowCpu,
            None => WarmupPolicy::from_env()
                .map_err(value_error)?
                .unwrap_or_default(),
        };
        let mut detector = Detector::new()
            .with_backend(backend)
            .map_err(|e| analysis_error(&e))?
            .with_cpu_fallback(cpu_fallback)
            .with_warmup_policy(warmup);
        if let Some(threshold) = self.threshold {
            let threshold = Threshold::try_from(threshold)
                .map_err(|e| PyValueError::new_err(format!("invalid threshold: {e}")))?;
            detector = detector.with_threshold(threshold);
        }
        if let Some(docs) = self.docs_per_forward {
            let docs = NonZeroUsize::new(docs).ok_or_else(|| {
                PyValueError::new_err("invalid docs_per_forward: must be at least 1, got 0")
            })?;
            detector = detector.with_docs_per_forward(docs);
        }
        if let Some(concurrent) = self.concurrent {
            detector = detector.with_concurrency(Concurrency::from(concurrent));
        }
        keep(&detector);
        Ok(detector)
    }
}

/// The detector kept between calls. Dropping a process's last detector waits for any GPU warm-up
/// still running, so without one kept here a call that starts warm-up would wait for it before
/// returning; releasing it at exit moves that wait there.
enum Kept {
    Empty,
    Holding(Detector),
    Released,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept::Empty);

fn keep(detector: &Detector) {
    let mut kept = KEPT.lock().expect("kept detector lock poisoned");
    if matches!(*kept, Kept::Empty) {
        *kept = Kept::Holding(detector.clone());
    }
}

/// Drop the kept detector, waiting for any GPU warm-up; later calls keep none.
fn release() {
    let kept = std::mem::replace(
        &mut *KEPT.lock().expect("kept detector lock poisoned"),
        Kept::Released,
    );
    if let Kept::Holding(detector) = kept {
        // Waits for warm-up outside the lock.
        drop(detector);
    }
}

#[pyfunction(name = "available_backends")]
fn available_backends_py() -> Vec<&'static str> {
    available_backends()
        .into_iter()
        .map(Backend::as_str)
        .collect()
}

fn collect_texts(iterable: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    iterable.try_iter()?.map(|item| item?.extract()).collect()
}

#[pyfunction]
#[pyo3(signature = (*, backend=None, cpu_fallback=None, wait_for_device=None))]
fn backend_info(
    backend: Option<String>,
    cpu_fallback: Option<bool>,
    wait_for_device: Option<bool>,
) -> PyResult<BackendInfo> {
    let info = Options {
        backend,
        cpu_fallback,
        wait_for_device,
        ..Options::default()
    }
    .detector()?
    .backend_info();
    Ok(BackendInfo {
        backend: info.backend.as_str(),
        device: info.device,
    })
}

#[pyfunction]
#[pyo3(signature = (*, backend=None))]
fn fallback_report(backend: Option<String>) -> PyResult<Option<FallbackReport>> {
    let report = Options {
        backend,
        ..Options::default()
    }
    .detector()?
    .fallback_report();
    Ok(report.map(|report| FallbackReport {
        summary: report.to_string(),
        backend: report.backend.as_str(),
        failures: report.failures,
        cpu_groups: report.cpu_groups,
        consecutive_failures: report.consecutive_failures,
        last_error: report.last_error,
        retry_in_seconds: report.retry_in.map(|retry| retry.as_secs_f64()),
    }))
}

#[pyfunction]
#[pyo3(signature = (*, backend=None, cpu_fallback=None, wait_for_device=None))]
fn warm_up(
    py: Python<'_>,
    backend: Option<String>,
    cpu_fallback: Option<bool>,
    wait_for_device: Option<bool>,
) -> PyResult<()> {
    let detector = Options {
        backend,
        cpu_fallback,
        wait_for_device,
        ..Options::default()
    }
    .detector()?;
    py.detach(|| detector.warm_up())
        .map_err(|e| analysis_error(&e))
}

#[pyfunction]
#[pyo3(signature = (text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, wait_for_device=None, spans=false, top_sentences=0))]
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
    wait_for_device: Option<bool>,
    spans: bool,
    top_sentences: usize,
) -> PyResult<AnalysisResult> {
    let detector = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
        wait_for_device,
    }
    .detector()?;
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
#[pyo3(signature = (text, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, wait_for_device=None))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 takes each keyword-only Python argument as its own parameter"
)]
fn classify(
    py: Python<'_>,
    text: &str,
    threshold: Option<f64>,
    docs_per_forward: Option<usize>,
    concurrent: Option<bool>,
    backend: Option<String>,
    cpu_fallback: Option<bool>,
    wait_for_device: Option<bool>,
) -> PyResult<&'static str> {
    let detector = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
        wait_for_device,
    }
    .detector()?;
    py.detach(|| {
        detector
            .classify(text)
            .map(is_it_slop::Classification::as_str)
            .map_err(|e| analysis_error(&e))
    })
}

#[pyfunction]
#[pyo3(signature = (texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, wait_for_device=None, spans=false, top_sentences=0))]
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
    wait_for_device: Option<bool>,
    spans: bool,
    top_sentences: usize,
) -> PyResult<Vec<AnalysisResult>> {
    let detector = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
        wait_for_device,
    }
    .detector()?;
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
#[pyo3(signature = (texts, *, threshold=None, docs_per_forward=None, concurrent=None, backend=None, cpu_fallback=None, wait_for_device=None, spans=false, top_sentences=0))]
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
    wait_for_device: Option<bool>,
    spans: bool,
    top_sentences: usize,
) -> PyResult<Vec<Option<AnalysisResult>>> {
    let detector = Options {
        threshold,
        docs_per_forward,
        concurrent,
        backend,
        cpu_fallback,
        wait_for_device,
    }
    .detector()?;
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
    use is_it_slop_cli::{Cli, InstallSource, dispatch};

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

    let release = wrap_pyfunction!(release_kept_detector, m)?;
    m.py()
        .import("atexit")?
        .call_method1("register", (release,))?;
    Ok(())
}

/// Registered with `atexit`: waits for GPU warm-up without holding the GIL.
#[pyfunction]
fn release_kept_detector(py: Python<'_>) {
    py.detach(release);
}
