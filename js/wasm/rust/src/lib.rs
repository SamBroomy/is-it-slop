//! WebAssembly (`wasm-bindgen`) bindings for `is-it-slop`.
//!
//! Targets `wasm32-unknown-unknown` using `is-it-slop`'s single-threaded pure-Rust `burn-flex`
//! backend (`default-features = false`). Offsets in serialized `Chunk`, `Span`, and
//! `SentenceScore` objects are UTF-16 code units matching JavaScript's `String.prototype.slice`.

use std::{num::NonZeroUsize, ops::Range};

use is_it_slop::{
    Analysis, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, Detector, Error, MIN_JUDGED_TOKENS,
    MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, Threshold, ThresholdError,
    decision::{BRANCH_SPLIT_GAP, MIXED_MIN_SHARE},
    first_blank,
    offsets::Cursor,
    tuning::Concurrency,
};
use serde::Serialize;
use wasm_bindgen::prelude::{JsError, wasm_bindgen};

/// Options forwarded from JS into `analyze_each_json`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnalyzeOptions {
    /// Optional binary threshold override in `[0.0, 1.0]`.
    pub threshold: Option<f64>,
    /// Texts per forward pass (at least `1`); `None` keeps the library default.
    pub docs_per_forward: Option<usize>,
    /// Whether forward passes run concurrently; `None` keeps the library default. Without
    /// threads in this build, passes run one after another either way.
    pub concurrent: Option<bool>,
    /// Whether to include CRF sentence-aligned spans.
    pub spans: bool,
    /// Maximum number of top AI-leaning sentences to include (`0` omits them).
    pub top_sentences: usize,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChunkDto {
    start: usize,
    end: usize,
    ai_probability: f32,
    human_probability: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct SpanDto {
    start: usize,
    end: usize,
    label: &'static str,
    tokens: usize,
    ai_probability: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct SentenceScoreDto {
    start: usize,
    end: usize,
    tokens: usize,
    ai_probability: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TruncationDto {
    tokens_read: usize,
    chars_read: usize,
    chars_total: usize,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AnalysisDto<'a> {
    ai_probability: f32,
    human_probability: f32,
    structure_ai_probability: f32,
    word_choice_ai_probability: f32,
    branch_gap: f32,
    classification: &'static str,
    basis: &'static str,
    strength: &'static str,
    chunk_count: usize,
    chunk_dispersion: Option<f32>,
    token_count: usize,
    ai_share: f32,
    ai_assisted_share: f32,
    human_share: f32,
    raw_token_ai_mean: f32,
    is_short_text: bool,
    is_mixed_content: bool,
    is_truncated: bool,
    truncation: Option<TruncationDto>,
    chunks: Vec<ChunkDto>,
    spans: Option<Vec<SpanDto>>,
    top_ai_sentences: Vec<SentenceScoreDto>,
    threshold: Option<f32>,
    token_probabilities: &'a [f32],
}

fn to_dto<'a>(analysis: &'a Analysis<'_>, options: AnalyzeOptions) -> AnalysisDto<'a> {
    let branches = analysis.branch_scores();
    let shares = analysis.shares();
    let warnings = analysis.warnings();

    let mut cursor = Cursor::new(analysis.text());
    let chunks = analysis
        .chunks()
        .iter()
        .map(|chunk| {
            let Range { start, end } = cursor.range(chunk.range());
            let ai_probability = chunk.ai_probability();
            ChunkDto {
                start: start.utf16,
                end: end.utf16,
                ai_probability,
                human_probability: 1.0 - ai_probability,
            }
        })
        .collect();

    let spans = options.spans.then(|| {
        analysis
            .spans()
            .iter()
            .map(|span| {
                let Range { start, end } = cursor.range(span.range());
                SpanDto {
                    start: start.utf16,
                    end: end.utf16,
                    label: span.label().as_str(),
                    tokens: span.tokens(),
                    ai_probability: span.ai_probability(),
                }
            })
            .collect()
    });

    let top_ai_sentences = analysis
        .top_ai_sentences(options.top_sentences)
        .iter()
        .map(|sentence| {
            let Range { start, end } = cursor.range(sentence.range());
            SentenceScoreDto {
                start: start.utf16,
                end: end.utf16,
                tokens: sentence.tokens(),
                ai_probability: sentence.ai_probability(),
            }
        })
        .collect();

    let ai_probability = analysis.ai_probability();
    AnalysisDto {
        ai_probability,
        human_probability: 1.0 - ai_probability,
        structure_ai_probability: branches.structure_ai_probability(),
        word_choice_ai_probability: branches.word_choice_ai_probability(),
        branch_gap: branches.gap(),
        classification: analysis.classification().as_str(),
        basis: analysis.basis().as_str(),
        strength: analysis.strength().as_str(),
        chunk_count: analysis.chunk_count(),
        chunk_dispersion: analysis.chunk_dispersion(),
        token_count: analysis.token_count(),
        ai_share: shares.ai(),
        ai_assisted_share: shares.ai_assisted(),
        human_share: shares.human(),
        raw_token_ai_mean: analysis.raw_token_ai_mean(),
        is_short_text: warnings.short_text,
        is_mixed_content: warnings.mixed_content,
        is_truncated: warnings.truncated,
        truncation: analysis.truncation().map(|cut| TruncationDto {
            tokens_read: cut.tokens_read,
            chars_read: cut.chars_read,
            chars_total: cut.chars_total,
        }),
        chunks,
        spans,
        top_ai_sentences,
        threshold: analysis.threshold().map(Threshold::value),
        token_probabilities: analysis.token_probabilities(),
    }
}

/// An `f32` as the `f64` of its shortest decimal form, so a constant reads `0.3` rather than the
/// widened `0.30000001192092896`, as the analyses (serialized as shortest `f32` text) do.
fn shortest(value: f32) -> f64 {
    value
        .to_string()
        .parse()
        .expect("an f32's decimal form parses as an f64")
}

#[derive(Debug, thiserror::Error)]
enum WasmError {
    #[error(transparent)]
    Threshold(#[from] ThresholdError),
    #[error("docsPerForward must be an integer of at least 1, got 0")]
    ZeroDocsPerForward,
    #[error(transparent)]
    Analysis(#[from] Error),
    #[error("serialization failed: {0}")]
    Serialize(#[from] serde_json::Error),
}

fn detector(options: AnalyzeOptions) -> Result<Detector, WasmError> {
    let mut detector = Detector::new();
    if let Some(threshold) = options.threshold {
        detector = detector.with_threshold(Threshold::try_from(threshold)?);
    }
    if let Some(docs) = options.docs_per_forward {
        let docs = NonZeroUsize::new(docs).ok_or(WasmError::ZeroDocsPerForward)?;
        detector = detector.with_docs_per_forward(docs);
    }
    if let Some(concurrent) = options.concurrent {
        detector = detector.with_concurrency(Concurrency::from(concurrent));
    }
    Ok(detector)
}

/// Analyze each text and serialize the resulting `Vec<Option<AnalysisDto>>` as JSON.
fn analyze_each_json<T: AsRef<str>>(
    texts: &[T],
    options: AnalyzeOptions,
) -> Result<String, WasmError> {
    let detector = detector(options)?;
    let analyses: Vec<Option<Analysis<'_>>> = detector
        .analyze_each(texts)
        .into_iter()
        .map(|result| match result {
            Ok(analysis) => Ok(Some(analysis)),
            Err(Error::EmptyInput) => Ok(None),
            Err(other) => Err(WasmError::from(other)),
        })
        .collect::<Result<_, _>>()?;
    let out: Vec<Option<AnalysisDto<'_>>> = analyses
        .iter()
        .map(|analysis| analysis.as_ref().map(|a| to_dto(a, options)))
        .collect();
    Ok(serde_json::to_string(&out)?)
}

/// Return the embedded model version string.
#[must_use]
#[wasm_bindgen]
pub fn model_version() -> String {
    MODEL_VERSION.to_owned()
}

/// Return the calibrated document AI threshold.
#[must_use]
#[wasm_bindgen]
pub fn doc_ai_threshold() -> f64 {
    shortest(DOC_AI_THRESHOLD)
}

/// Return the calibrated document human threshold.
#[must_use]
#[wasm_bindgen]
pub fn doc_human_threshold() -> f64 {
    shortest(DOC_HUMAN_THRESHOLD)
}

/// Return the token-count threshold below which `isShortText` is set.
#[must_use]
#[wasm_bindgen]
pub fn short_text_warning_tokens() -> u32 {
    u32::try_from(SHORT_TEXT_WARNING_TOKENS).expect("SHORT_TEXT_WARNING_TOKENS fits u32")
}

/// Return the token count below which the default classification is `"uncertain"` with basis
/// `"too_short"`.
#[must_use]
#[wasm_bindgen]
pub fn min_judged_tokens() -> u32 {
    u32::try_from(MIN_JUDGED_TOKENS).expect("MIN_JUDGED_TOKENS fits u32")
}

/// Return the minimum token share of human and of AI text for a `mixed` classification.
#[must_use]
#[wasm_bindgen]
pub fn mixed_min_share() -> f64 {
    shortest(MIXED_MIN_SHARE)
}

/// Return the gap between the branch scores at which they count as split.
#[must_use]
#[wasm_bindgen]
pub fn branch_split_gap() -> f64 {
    shortest(BRANCH_SPLIT_GAP)
}

/// Eagerly initialize the embedded model and tokenizer.
///
/// # Errors
///
/// Never in practice: this build has only the Flex backend, which cannot fail to prepare.
#[wasm_bindgen]
pub fn warm_up() -> Result<(), JsError> {
    Ok(Detector::new().warm_up()?)
}

/// The index of the first blank text in a JSON-encoded `string[]`, by the core's rule, so a batch
/// can be refused before any text is scored.
///
/// # Errors
///
/// If `texts_json` is not a JSON string array.
#[wasm_bindgen]
pub fn first_blank_text(texts_json: &str) -> Result<Option<u32>, JsError> {
    let texts = parse_texts(texts_json)?;
    Ok(first_blank(&texts).map(|index| u32::try_from(index).unwrap_or(u32::MAX)))
}

fn parse_texts(texts_json: &str) -> Result<Vec<String>, JsError> {
    serde_json::from_str(texts_json)
        .map_err(|e| JsError::new(&format!("invalid texts payload: {e}")))
}

/// Analyze a JSON-encoded `string[]` and return a JSON-encoded `(Analysis | null)[]`.
///
/// `flags` bit 0 enables CRF spans (`spans`).
#[wasm_bindgen]
pub fn analyze_each_raw(
    texts_json: &str,
    threshold: Option<f64>,
    docs_per_forward: Option<u32>,
    concurrent: Option<bool>,
    flags: u32,
    top_sentences: u32,
) -> Result<String, JsError> {
    let texts = parse_texts(texts_json)?;
    let opts = AnalyzeOptions {
        threshold,
        docs_per_forward: docs_per_forward.map(|n| usize::try_from(n).unwrap_or(usize::MAX)),
        concurrent,
        spans: (flags & 1) != 0,
        top_sentences: usize::try_from(top_sentences).unwrap_or(0),
    };
    Ok(analyze_each_json(&texts, opts)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_camel_case_with_utf16_offsets_and_null_blanks() {
        let emoji = "Hello 🚀 world. Second sentence here.";
        let json = analyze_each_json(
            &[emoji, "   "],
            AnalyzeOptions {
                spans: true,
                top_sentences: 2,
                ..AnalyzeOptions::default()
            },
        )
        .expect("analysis succeeds");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        let arr = parsed.as_array().expect("json array");
        assert_eq!(arr.len(), 2, "two results returned");
        assert!(arr[0].is_object(), "first entry is object");
        assert!(arr[1].is_null(), "blank entry is null");
        assert!(
            arr[0]["aiProbability"].is_f64(),
            "camelCase aiProbability present"
        );
        assert!(arr[0]["spans"].is_array(), "spans present when spans=true");
        let chunk = &arr[0]["chunks"][0];
        let end = usize::try_from(chunk["end"].as_u64().expect("end is u64")).expect("fits usize");
        assert!(
            end <= emoji.encode_utf16().count(),
            "chunk end fits UTF-16 length"
        );
    }

    #[test]
    fn rejects_invalid_threshold() {
        assert!(
            analyze_each_json(
                &["hello"],
                AnalyzeOptions {
                    threshold: Some(1.5),
                    ..AnalyzeOptions::default()
                }
            )
            .is_err(),
            "threshold > 1.0 must error"
        );
        assert!(
            analyze_each_json(
                &["hello"],
                AnalyzeOptions {
                    docs_per_forward: Some(0),
                    ..AnalyzeOptions::default()
                }
            )
            .is_err(),
            "zero docs per forward must error"
        );
    }
}
