//! Python bindings: the training-time cleaner and the tokenizer, for the data pipeline.
//!
//! ```python
//! from is_it_slop_preprocessing import clean_for_training, count_tokens, tokenize
//!
//! clean_for_training(["  Some   raw text "])
//! count_tokens(["Some raw text"])  # joint-32k tokens
//! tokenize(["Some raw text"])  # their ids
//! ```
//!
//! Each function takes any iterable of strings (a list, a polars `Series`, a generator) and returns
//! a list. Internal: not part of the supported public API.

#![expect(
    clippy::fn_params_excessive_bools,
    reason = "PyO3 signatures mirror Python keyword arguments at the language boundary"
)]

use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyBytes, PyString},
};

/// Collect any Python iterable of strings into a Rust `Vec` in a single pass.
///
/// A bare `str` or `bytes` is an iterable too, and would silently be read one character at a time.
fn texts(iterable: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if iterable.is_instance_of::<PyString>() || iterable.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "texts must be an iterable of str, not a single str or bytes",
        ));
    }
    iterable.try_iter()?.map(|item| item?.extract()).collect()
}

/// Clean texts with the training-time cleaner (the one the shipped model's data went through).
///
/// Markdown markers are stripped (the words stay) unless `strip_markdown` is false, which exists
/// only for comparison experiments. A text that cleans to nothing comes back as an empty string.
#[pyfunction]
#[pyo3(signature = (iterable, *, strip_markdown=true))]
fn clean_for_training(
    py: Python<'_>,
    iterable: &Bound<'_, PyAny>,
    strip_markdown: bool,
) -> PyResult<Vec<String>> {
    let texts = texts(iterable)?;
    Ok(py.detach(|| {
        let cleaner = if strip_markdown {
            is_it_slop_preprocessing::pre_processor::TextCleaner::training()
        } else {
            is_it_slop_preprocessing::pre_processor::TextCleaner::training_keeping_markdown()
        };
        cleaner.clean_batch(&texts)
    }))
}

/// Clean texts with the inference-time universal cleaner.
#[pyfunction]
fn clean_for_inference(py: Python<'_>, iterable: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let texts = texts(iterable)?;
    Ok(py.detach(|| {
        is_it_slop_preprocessing::pre_processor::TextCleaner::inference().clean_batch(&texts)
    }))
}

/// Strip whitespace and straight quotes from both ends of each text, as every cleaner does last.
#[pyfunction]
fn trim_edges(iterable: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    Ok(texts(iterable)?
        .iter()
        .map(|text| is_it_slop_preprocessing::pre_processor::trim_edges(text).to_owned())
        .collect())
}

/// Number of `joint-32k` tokens in each text.
#[pyfunction]
fn count_tokens(py: Python<'_>, iterable: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let texts = texts(iterable)?;
    Ok(py.detach(|| {
        is_it_slop_preprocessing::pre_processor::tokenize(&texts)
            .into_iter()
            .map(|tokens| tokens.len())
            .collect()
    }))
}

/// The `joint-32k` token ids of each text, exactly what the model embeds.
#[pyfunction]
fn tokenize(py: Python<'_>, iterable: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<u16>>> {
    let texts = texts(iterable)?;
    Ok(py.detach(|| {
        is_it_slop_preprocessing::pre_processor::tokenize(&texts)
            .into_iter()
            .map(|tokens| tokens.into_iter().map(u16::from).collect())
            .collect()
    }))
}

#[pymodule]
#[pyo3(name = "_is_it_slop_preprocessing_rust_bindings")]
fn bindings(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(clean_for_training, m)?)?;
    m.add_function(wrap_pyfunction!(clean_for_inference, m)?)?;
    m.add_function(wrap_pyfunction!(trim_edges, m)?)?;
    m.add_function(wrap_pyfunction!(count_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(tokenize, m)?)?;
    Ok(())
}
