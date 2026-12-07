//! Python bindings for AI text detection inference.
//!
//! This module exposes the inference pipeline to Python via `PyO3`.
//!
//! # Python API
//!
//! ```python
//! from is_it_slop import is_this_slop, is_this_slop_batch
//!
//! # Single prediction
//! result = is_this_slop("Some text to classify")
//! print(f"{result.classification}: {result.ai_probability:.2%}")
//!
//! # Batch prediction
//! results = is_this_slop_batch(["text 1", "text 2", "text 3"])
//! for r in results:
//!     print(f"{r.classification}: {r.ai_probability:.2%}")
//!
//! # Custom threshold
//! result = is_this_slop("Text", threshold=0.6)
//! ```
//!
//! # Return Type
//!
//! `PredictionResult` contains:
//! - `human_probability`: P(Human) in [0.0, 1.0]
//! - `ai_probability`: P(AI) in [0.0, 1.0]
//! - `classification`: "Human" or "AI"
//! - `confidence`: calibrated margin in [0.0, 1.0]
//! - `num_chunks` / `chunk_dispersion`: per-chunk analysis
//! - `is_short_text` / `is_mixed_content`: reliability and mixed-content flags
//! - `token_count` / `ai_share` / `human_share` / `neutral_share`: per-token analysis
//! - `hotspots`: stretches of the text that read as AI or human, with `spans=True`

use is_it_slop::{
    Predictor, Threshold, UnifiedPrediction,
    pipeline::{self, PipelineError, Verdict},
};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Python prediction result containing probabilities and classification.
///
/// Attributes:
///     `human_probability` (float): Probability that the text is human-written (0.0 to 1.0)
///     `ai_probability` (float): Probability that the text is AI-generated (0.0 to 1.0)
///     classification (str): Classification label ("Human" or "AI")
///     confidence (float): Calibrated margin from the coin-flip point (0.0 to 1.0)
///     `num_chunks` (int): Number of 256-token chunks the document produced
///     `chunk_dispersion` (float | None): Std dev of chunk AI probabilities; high values
///         suggest mixed human/AI content. None for single-chunk documents.
///     `token_count` (int): Number of tokens the model read
///     `is_short_text` (bool): The text is short enough that its probability is less reliable
///     `is_mixed_content` (bool): The chunks or the token shares suggest a mix of human and AI
///         writing
///     `ai_share` / `human_share` / `neutral_share` (float): Fractions of the tokens that read as
///         AI-written, human-written or neither; they add up to 1.0
///     hotspots (list[Hotspot] | None): Stretches of the text that read as AI or human; None
///         unless requested with `spans=True`
#[pyclass(from_py_object)]
#[derive(Debug, Clone)]
struct PredictionResult {
    #[pyo3(get)]
    human_probability: f32,
    #[pyo3(get)]
    ai_probability: f32,
    #[pyo3(get)]
    classification: String,
    #[pyo3(get)]
    confidence: f32,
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
    ai_share: f32,
    #[pyo3(get)]
    human_share: f32,
    #[pyo3(get)]
    neutral_share: f32,
    #[pyo3(get)]
    hotspots: Option<Vec<Hotspot>>,
}

/// A stretch of the text that reads as AI-written or human-written.
///
/// Attributes:
///     start (int): Start of the stretch, as a character offset into the text
///     end (int): End of the stretch (exclusive), as a character offset
///     verdict (str): "AI" or "Human"
///     tokens (int): Number of tokens in the stretch
///     `ai_probability` (float): Mean smoothed AI probability over the stretch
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
    /// The hotspots of `prediction` for `text`, with byte ranges turned into character offsets
    /// (Python indexes strings by character).
    fn all(text: &str, prediction: &UnifiedPrediction) -> Vec<Self> {
        // Hotspots are ordered and disjoint, so one forward pass over the text counts every
        // character offset.
        let (mut byte, mut chars) = (0, 0);
        let mut chars_at = |to: usize| {
            chars += text[byte..to].chars().count();
            byte = to;
            chars
        };
        pipeline::hotspots(text, prediction)
            .iter()
            .map(|spot| Self {
                start: chars_at(spot.range().start),
                end: chars_at(spot.range().end),
                verdict: match spot.verdict() {
                    Verdict::Ai => "AI",
                    _ => "Human",
                }
                .to_owned(),
                tokens: spot.tokens(),
                ai_probability: spot.probability(),
            })
            .collect()
    }
}

#[pymethods]
impl PredictionResult {
    fn __repr__(&self) -> String {
        format!(
            "PredictionResult(human={:.3}, ai={:.3}, class={})",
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

impl PredictionResult {
    fn new(
        prediction: &UnifiedPrediction,
        threshold: Threshold,
        hotspots: Option<Vec<Hotspot>>,
    ) -> Self {
        let shares = prediction.shares();
        Self {
            human_probability: prediction.human_probability(),
            ai_probability: prediction.ai_probability(),
            classification: prediction.classification(threshold).to_string(),
            confidence: prediction.confidence(),
            num_chunks: prediction.num_chunks(),
            chunk_dispersion: prediction.chunk_dispersion(),
            token_count: prediction.token_count(),
            is_short_text: prediction.is_short_text(),
            is_mixed_content: prediction.is_mixed_content(),
            ai_share: shares.ai(),
            human_share: shares.human(),
            neutral_share: shares.neutral(),
            hotspots,
        }
    }
}

/// Build a predictor from an optional user-supplied threshold.
fn predictor(threshold: Option<f32>) -> PyResult<Predictor> {
    let predictor = Predictor::new();
    match threshold {
        None => Ok(predictor),
        Some(t) => Threshold::try_new(t)
            .map(|t| predictor.with_threshold(t))
            .map_err(|e| PyValueError::new_err(format!("Invalid threshold: {e}"))),
    }
}

fn pipeline_error(error: &PipelineError) -> PyErr {
    match error {
        PipelineError::EmptyInput => {
            PyValueError::new_err("Input text is empty. Please provide a non-empty string.")
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Collect any Python iterable of strings into a Rust `Vec` in a single pass.
fn collect_texts(iterable: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    iterable.try_iter()?.map(|item| item?.extract()).collect()
}

#[pyfunction]
#[pyo3(signature = (text, *, threshold=None, spans=false))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "a keyword-only Python flag; the Python wrapper names it at every call"
)]
fn is_this_slop(
    py: Python<'_>,
    text: &str,
    threshold: Option<f32>,
    spans: bool,
) -> PyResult<PredictionResult> {
    let predictor = predictor(threshold)?;
    py.detach(|| {
        let prediction = predictor.predict(text).map_err(|e| pipeline_error(&e))?;
        let hotspots = spans.then(|| Hotspot::all(text, &prediction));
        Ok(PredictionResult::new(
            &prediction,
            predictor.threshold(),
            hotspots,
        ))
    })
}

/// All or nothing: any blank text raises `ValueError` for the whole batch.
#[pyfunction]
#[pyo3(signature = (texts, *, threshold=None, spans=false))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "a keyword-only Python flag; the Python wrapper names it at every call"
)]
fn is_this_slop_batch(
    py: Python<'_>,
    texts: &Bound<'_, PyAny>,
    threshold: Option<f32>,
    spans: bool,
) -> PyResult<Vec<PredictionResult>> {
    let predictor = predictor(threshold)?;
    let texts = collect_texts(texts)?;
    if texts.is_empty() {
        return Err(PyValueError::new_err(
            "Input texts must be a non-empty list",
        ));
    }
    py.detach(|| {
        let predictions = predictor
            .predict_batch(&texts)
            .map_err(|e| pipeline_error(&e))?;
        Ok(predictions
            .iter()
            .zip(&texts)
            .map(|(p, text)| {
                let hotspots = spans.then(|| Hotspot::all(text, p));
                PredictionResult::new(p, predictor.threshold(), hotspots)
            })
            .collect())
    })
}

/// One entry per input text, in order; blank texts yield `None` instead of failing the batch.
#[pyfunction]
#[pyo3(signature = (texts, *, threshold=None, spans=false))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "a keyword-only Python flag; the Python wrapper names it at every call"
)]
fn is_this_slop_each(
    py: Python<'_>,
    texts: &Bound<'_, PyAny>,
    threshold: Option<f32>,
    spans: bool,
) -> PyResult<Vec<Option<PredictionResult>>> {
    let predictor = predictor(threshold)?;
    let texts = collect_texts(texts)?;
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    py.detach(|| {
        predictor
            .predict_each(&texts)
            .into_iter()
            .zip(&texts)
            .map(|(result, text)| match result {
                Ok(p) => {
                    let hotspots = spans.then(|| Hotspot::all(text, &p));
                    Ok(Some(PredictionResult::new(
                        &p,
                        predictor.threshold(),
                        hotspots,
                    )))
                }
                Err(PipelineError::EmptyInput) => Ok(None),
                Err(other) => Err(pipeline_error(&other)),
            })
            .collect()
    })
}

/// CLI entry point for Python console scripts.
///
/// Parses arguments from `env::args()` and runs the CLI.
/// Handles errors cleanly without Python tracebacks.
///
/// **Note:** the GIL is released around `run` via `py.detach`, so scoring documents does not
/// block other Python threads; the inference itself is pure Rust either way.
#[pyfunction]
fn cli_main(py: Python<'_>) -> PyResult<()> {
    use clap::Parser;
    use is_it_slop_cli::{Cli, Commands, SelfCommand, run};

    let argv: Vec<String> = std::env::args().skip(1).collect();

    let cli = Cli::try_parse_from(&argv).map_err(|e| {
        let _ = e.print();
        PyErr::new::<pyo3::exceptions::PySystemExit, _>(e.exit_code())
    })?;

    // Handle self subcommands for Python installations
    if let Some(command) = &cli.command {
        match command {
            Commands::Self_(namespace) => match namespace.command {
                SelfCommand::Update { .. } => {
                    eprintln!(
                        "Error: The 'self update' command is not available for Python installations."
                    );
                    eprintln!();
                    eprintln!("Please upgrade using your package manager:");
                    eprintln!("  pip install --upgrade is-it-slop");
                    eprintln!("  # or");
                    eprintln!("  uv tool upgrade is-it-slop");
                    return Err(PyErr::new::<pyo3::exceptions::PySystemExit, _>(1));
                }
            },
        }
    }

    match py.detach(|| run(&cli)) {
        Ok(0) => Ok(()),
        Ok(code) => Err(PyErr::new::<pyo3::exceptions::PySystemExit, _>(i32::from(
            code,
        ))),
        Err(e) => {
            eprintln!("Error: {e:#}");
            Err(PyErr::new::<pyo3::exceptions::PySystemExit, _>(1))
        }
    }
}

#[pymodule]
#[pyo3(name = "_is_it_slop_rust_bindings")]
fn bindings(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add(
        "CLASSIFICATION_THRESHOLD",
        is_it_slop::CLASSIFICATION_THRESHOLD,
    )?;
    m.add("MODEL_VERSION", is_it_slop::MODEL_VERSION)?;

    m.add_class::<PredictionResult>()?;
    m.add_class::<Hotspot>()?;
    m.add_function(wrap_pyfunction!(is_this_slop, m)?)?;
    m.add_function(wrap_pyfunction!(is_this_slop_batch, m)?)?;
    m.add_function(wrap_pyfunction!(is_this_slop_each, m)?)?;
    m.add_function(wrap_pyfunction!(cli_main, m)?)?;

    Ok(())
}
