//! WebAssembly (`wasm-bindgen`) bindings for `is-it-slop`.
//!
//! Targets `wasm32-unknown-unknown` using `is-it-slop`'s single-threaded pure-Rust `burn-flex`
//! backend (`default-features = false`). Offsets in serialized `Chunk`, `Hotspot`, and
//! `SentenceScore` objects are UTF-16 code units matching JavaScript's `String.prototype.slice`.

#![expect(
    clippy::missing_const_for_fn,
    reason = "wasm-bindgen exports are called across the JS/WASM boundary"
)]

use is_it_slop::{
    Analysis, BRANCH_SPLIT_GAP, Basis, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD,
    Detector, Error, MIXED_MIN_SHARE, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, Strength,
    Threshold, Verdict,
    tuning::{Concurrency, Strategy, default_strategy},
};
use serde::Serialize;
use wasm_bindgen::prelude::{JsValue, wasm_bindgen};

/// Options forwarded from JS into [`analyze_each_json`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AnalyzeOptions {
    /// Optional binary threshold override in `[0.0, 1.0]`.
    pub threshold: Option<f32>,
    /// Texts per forward pass (at least `1`); `None` keeps the library default.
    pub docs_per_forward: Option<usize>,
    /// Whether forward passes run concurrently; `None` keeps the library default. Without
    /// threads in this build, passes run one after another either way.
    pub concurrent: Option<bool>,
    /// Whether to include CRF sentence-aligned hotspots.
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
struct HotspotDto {
    start: usize,
    end: usize,
    verdict: &'static str,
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
struct AnalysisDto<'a> {
    ai_probability: f32,
    human_probability: f32,
    syntactic_ai_probability: f32,
    lexical_ai_probability: f32,
    branch_disagreement: f32,
    classification: &'static str,
    basis: &'static str,
    strength: &'static str,
    num_chunks: usize,
    chunk_dispersion: Option<f32>,
    token_count: usize,
    ai_share: f32,
    ai_assisted_share: f32,
    human_share: f32,
    raw_token_ai_mean: f32,
    is_short_text: bool,
    is_mixed_content: bool,
    is_truncated: bool,
    chunks: Vec<ChunkDto>,
    hotspots: Option<Vec<HotspotDto>>,
    top_ai_sentences: Vec<SentenceScoreDto>,
    threshold: Option<f32>,
    token_probabilities: &'a [f32],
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

fn to_dto<'a>(analysis: &'a Analysis<'_>, options: AnalyzeOptions) -> AnalysisDto<'a> {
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
            let start = to_u16(chunk.range().start);
            let end = to_u16(chunk.range().end);
            let ai_probability = chunk.ai_probability();
            ChunkDto {
                start,
                end,
                ai_probability,
                human_probability: 1.0 - ai_probability,
            }
        })
        .collect();

    let hotspots = options.spans.then(|| {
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
                let start = advance(spot.range().start);
                let end = advance(spot.range().end);
                HotspotDto {
                    start,
                    end,
                    verdict: verdict_label(spot.verdict()),
                    tokens: spot.tokens(),
                    ai_probability: spot.probability(),
                }
            })
            .collect()
    });

    let top_ai_sentences = if options.top_sentences > 0 {
        analysis
            .top_ai_sentences(options.top_sentences)
            .into_iter()
            .map(|sent| {
                let r = sent.range();
                let start: usize = text[..r.start].chars().map(char::len_utf16).sum();
                let end = start
                    + text[r.start..r.end]
                        .chars()
                        .map(char::len_utf16)
                        .sum::<usize>();
                SentenceScoreDto {
                    start,
                    end,
                    tokens: sent.tokens(),
                    ai_probability: sent.ai_probability(),
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let ai_probability = analysis.ai_probability();
    AnalysisDto {
        ai_probability,
        human_probability: 1.0 - ai_probability,
        syntactic_ai_probability: branches.syntactic_ai_probability(),
        lexical_ai_probability: branches.lexical_ai_probability(),
        branch_disagreement: branches.disagreement(),
        classification: classification_label(analysis.classification()),
        basis: basis_label(analysis.basis()),
        strength: strength_label(analysis.strength()),
        num_chunks: analysis.num_chunks(),
        chunk_dispersion: analysis.chunk_dispersion(),
        token_count: analysis.token_count(),
        ai_share: shares.ai(),
        ai_assisted_share: shares.ai_assisted(),
        human_share: shares.human(),
        raw_token_ai_mean: analysis.raw_token_ai_mean(),
        is_short_text: warnings.short_text,
        is_mixed_content: warnings.mixed_content,
        is_truncated: warnings.truncated,
        chunks,
        hotspots,
        top_ai_sentences,
        threshold: analysis.threshold().map(Threshold::value),
        token_probabilities: analysis.token_probabilities(),
    }
}

fn detector(options: AnalyzeOptions) -> Result<Detector, String> {
    let mut detector = Detector::new();
    if let Some(t) = options.threshold {
        let thr = Threshold::try_new(t).map_err(|e| format!("invalid threshold: {e}"))?;
        detector = detector.with_threshold(thr);
    }
    if options.docs_per_forward.is_some() || options.concurrent.is_some() {
        let default = default_strategy();
        let docs_per_forward = options.docs_per_forward.unwrap_or(default.docs_per_forward);
        if docs_per_forward == 0 {
            return Err("invalid docsPerForward: must be at least 1, got 0".to_owned());
        }
        let concurrency = match options.concurrent {
            Some(true) => Concurrency::Concurrent,
            Some(false) => Concurrency::Sequential,
            None => default.concurrency,
        };
        detector = detector.with_strategy(Strategy::new(docs_per_forward, concurrency));
    }
    Ok(detector)
}

/// Analyze each text and serialize the resulting `Vec<Option<AnalysisDto>>` as JSON.
pub fn analyze_each_json<T: AsRef<str>>(
    texts: &[T],
    options: AnalyzeOptions,
) -> Result<String, String> {
    let detector = detector(options)?;
    let analyses: Vec<Option<Analysis<'_>>> = detector
        .analyze_each(texts)
        .into_iter()
        .map(|result| match result {
            Ok(analysis) => Ok(Some(analysis)),
            Err(Error::EmptyInput) => Ok(None),
            Err(other) => Err(other.to_string()),
        })
        .collect::<Result<_, _>>()?;
    let out: Vec<Option<AnalysisDto<'_>>> = analyses
        .iter()
        .map(|analysis| analysis.as_ref().map(|a| to_dto(a, options)))
        .collect();
    serde_json::to_string(&out).map_err(|e| format!("serialization failed: {e}"))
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
pub fn doc_ai_threshold() -> f32 {
    DOC_AI_THRESHOLD
}

/// Return the calibrated document human threshold.
#[must_use]
#[wasm_bindgen]
pub fn doc_human_threshold() -> f32 {
    DOC_HUMAN_THRESHOLD
}

/// Return the token-count threshold below which `isShortText` is set.
#[must_use]
#[wasm_bindgen]
pub fn short_text_warning_tokens() -> u32 {
    u32::try_from(SHORT_TEXT_WARNING_TOKENS).expect("SHORT_TEXT_WARNING_TOKENS fits u32")
}

/// Return the minimum span share required for `Mixed`.
#[must_use]
#[wasm_bindgen]
pub fn mixed_min_share() -> f32 {
    MIXED_MIN_SHARE
}

/// Return the branch-disagreement threshold that flags `Uncertain` via contradiction.
#[must_use]
#[wasm_bindgen]
pub fn branch_split_gap() -> f32 {
    BRANCH_SPLIT_GAP
}

/// Eagerly initialize the embedded model and tokenizer.
#[wasm_bindgen]
pub fn warm_up() {
    let _ = Detector::new().analyze("warm up");
}

/// Analyze a JSON-encoded `string[]` and return a JSON-encoded `(Analysis | null)[]`.
///
/// `flags` bit 0 enables CRF hotspots (`spans`).
#[wasm_bindgen]
pub fn analyze_each_raw(
    texts_json: &str,
    threshold: Option<f32>,
    docs_per_forward: Option<u32>,
    concurrent: Option<bool>,
    flags: u32,
    top_sentences: u32,
) -> Result<String, JsValue> {
    let texts: Vec<String> = serde_json::from_str(texts_json)
        .map_err(|e| JsValue::from_str(&format!("invalid texts payload: {e}")))?;
    let opts = AnalyzeOptions {
        threshold,
        docs_per_forward: docs_per_forward.map(|n| usize::try_from(n).unwrap_or(usize::MAX)),
        concurrent,
        spans: (flags & 1) != 0,
        top_sentences: usize::try_from(top_sentences).unwrap_or(0),
    };
    analyze_each_json(&texts, opts).map_err(|e| JsValue::from_str(&e))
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
        assert!(
            arr[0]["hotspots"].is_array(),
            "hotspots present when spans=true"
        );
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
