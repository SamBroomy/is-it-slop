//! JNI glue for the Kotlin/JVM and Android libraries (`is-it-slop-kotlin`).
//!
//! Kotlin hands over an array of texts plus options (`hasThreshold`, `threshold`,
//! `hasDocsPerForward`, `docsPerForward`, `hasConcurrent`, `concurrent`, `spans`, `topSentences`)
//! and receives a compact little-endian byte buffer containing the full
//! [`Analysis`] for every text (with UTF-16 code-unit offsets so `String.substring(start, end)`
//! works accurately across surrogate pairs). Every JNI entry point catches panics and turns them
//! into a Java exception because unwinding across JNI aborts the VM.
//!
//! Wire format (little-endian):
//! - `count: u32`
//! - Repeated `count` times:
//!   - `present: u8` (`0` = blank text -> `null`, `1` = analysis follows)
//!   - `ai_probability: f32`
//!   - `syntactic_ai_probability: f32`
//!   - `lexical_ai_probability: f32`
//!   - `branch_disagreement: f32`
//!   - `classification: u8` (`0=Human, 1=AI, 2=Mixed, 3=Uncertain`)
//!   - `basis: u8` (`0=Score, 1=Spans, 2=Contradiction, 3=Threshold`)
//!   - `strength: u8` (`0=Clear, 1=Close`)
//!   - `warning_flags: u8` (`1=short_text, 2=mixed_content, 4=truncated`)
//!   - `num_chunks: u32`
//!   - `chunk_dispersion: f32` (`NaN` for single-chunk texts)
//!   - `token_count: u32`
//!   - `ai_share: f32`, `ai_assisted_share: f32`, `human_share: f32`
//!   - `raw_token_ai_mean: f32`
//!   - `threshold: f32` (`NaN` when the analysis has no threshold override)
//!   - `chunks_len: u32`, then `chunks_len` × `(start_utf16: u32, end_utf16: u32, ai_prob: f32)`
//!   - `has_hotspots: u8`, `hotspots_len: u32`, then `hotspots_len` × `(start_utf16: u32,
//!     end_utf16: u32, verdict: u8, tokens: u32, ai_prob: f32)`
//!   - `top_sentences_len: u32`, then `top_sentences_len` × `(start_utf16: u32, end_utf16: u32,
//!     tokens: u32, ai_prob: f32)`
//!   - `token_probabilities_len: u32` (equal to `token_count`), then that many `ai_prob: f32`

#![expect(
    clippy::missing_const_for_fn,
    reason = "JNI entry points are called by the JVM, never const-evaluated"
)]

use std::{
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
};

use is_it_slop::{
    Analysis, BRANCH_SPLIT_GAP, Backend, Basis, Classification, CpuFallback, DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD, Detector, Error, MIXED_MIN_SHARE, MODEL_VERSION,
    SHORT_TEXT_WARNING_TOKENS, Strength, Threshold, ThresholdError, Verdict, WarmupPolicy,
    available_backends as slop_available, tuning::Concurrency,
};
use jni::{
    Env, EnvUnowned,
    errors::ThrowRuntimeExAndDefault,
    jni_str,
    objects::{JClass, JObjectArray, JString},
    strings::JNIString,
    sys::{jboolean, jbyteArray, jfloat, jint, jstring},
};

/// Options passed from Kotlin into `analyze_each_bytes`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnalyzeOptions {
    /// Optional binary threshold override in `[0.0, 1.0]`.
    pub threshold: Option<f32>,
    /// Texts per forward pass (at least `1`); `None` keeps the library default.
    pub docs_per_forward: Option<usize>,
    /// Whether forward passes run concurrently; `None` keeps the library default.
    pub concurrent: Option<bool>,
    /// Inference backend to use; defaults to `auto`.
    pub backend: Backend,
    /// Whether a runtime accelerator failure falls back to Flex; defaults to enabled.
    pub cpu_fallback: CpuFallback,
    /// Whether to wait for the accelerator before scoring; defaults to allowing CPU while warming.
    pub warmup: WarmupPolicy,
    /// Whether to encode CRF sentence-aligned hotspots.
    pub spans: bool,
    /// Maximum number of top AI-leaning sentences to encode (`0` omits them).
    pub top_sentences: usize,
}

fn push_u32(buf: &mut Vec<u8>, v: usize) {
    let n = u32::try_from(v).unwrap_or(u32::MAX);
    buf.extend_from_slice(&n.to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn encode_analysis(buf: &mut Vec<u8>, analysis: &Analysis<'_>, options: AnalyzeOptions) {
    let text = analysis.text();
    let branches = analysis.branch_scores();
    let shares = analysis.shares();
    let warnings = analysis.warnings();

    buf.push(1); // present
    push_f32(buf, analysis.ai_probability());
    push_f32(buf, branches.syntactic_ai_probability());
    push_f32(buf, branches.lexical_ai_probability());
    push_f32(buf, branches.disagreement());
    buf.push(match analysis.classification() {
        Classification::Human => 0,
        Classification::AI => 1,
        Classification::Mixed => 2,
        _ => 3,
    });
    buf.push(match analysis.basis() {
        Basis::Score => 0,
        Basis::Spans => 1,
        Basis::Contradiction => 2,
        _ => 3,
    });
    buf.push(match analysis.strength() {
        Strength::Clear => 0,
        _ => 1,
    });
    let flags = u8::from(warnings.short_text)
        | (u8::from(warnings.mixed_content) << 1)
        | (u8::from(warnings.truncated) << 2);
    buf.push(flags);

    push_u32(buf, analysis.num_chunks());
    push_f32(buf, analysis.chunk_dispersion().unwrap_or(f32::NAN));
    push_u32(buf, analysis.token_count());
    push_f32(buf, shares.ai());
    push_f32(buf, shares.ai_assisted());
    push_f32(buf, shares.human());
    push_f32(buf, analysis.raw_token_ai_mean());
    push_f32(buf, analysis.threshold().map_or(f32::NAN, Threshold::value));

    // Chunks with monotonic UTF-16 offsets.
    let chunks = analysis.chunks();
    push_u32(buf, chunks.len());
    let (mut byte, mut utf16) = (0usize, 0usize);
    let mut utf16_at = |to: usize| {
        utf16 += text[byte..to].chars().map(char::len_utf16).sum::<usize>();
        byte = to;
        utf16
    };
    for chunk in &chunks {
        let start = utf16_at(chunk.range().start);
        let end = utf16_at(chunk.range().end);
        push_u32(buf, start);
        push_u32(buf, end);
        push_f32(buf, chunk.ai_probability());
    }

    // Optional hotspots with monotonic UTF-16 offsets.
    if options.spans {
        let spots = analysis.hotspots();
        buf.push(1);
        push_u32(buf, spots.len());
        let (mut b, mut u) = (0usize, 0usize);
        let mut to_u16 = |to: usize| {
            u += text[b..to].chars().map(char::len_utf16).sum::<usize>();
            b = to;
            u
        };
        for spot in &spots {
            let start = to_u16(spot.range().start);
            let end = to_u16(spot.range().end);
            push_u32(buf, start);
            push_u32(buf, end);
            buf.push(match spot.verdict() {
                Verdict::Human => 0,
                Verdict::AiAssisted => 1,
                _ => 2,
            });
            push_u32(buf, spot.tokens());
            push_f32(buf, spot.probability());
        }
    } else {
        buf.push(0);
        push_u32(buf, 0);
    }

    // Optional top AI sentences (sorted by score, so compute UTF-16 offsets from text start).
    if options.top_sentences > 0 {
        let sents = analysis.top_ai_sentences(options.top_sentences);
        push_u32(buf, sents.len());
        for sent in &sents {
            let r = sent.range();
            let start: usize = text[..r.start].chars().map(char::len_utf16).sum();
            let end = start
                + text[r.start..r.end]
                    .chars()
                    .map(char::len_utf16)
                    .sum::<usize>();
            push_u32(buf, start);
            push_u32(buf, end);
            push_u32(buf, sent.tokens());
            push_f32(buf, sent.ai_probability());
        }
    } else {
        push_u32(buf, 0);
    }

    let probabilities = analysis.token_probabilities();
    push_u32(buf, probabilities.len());
    for &p in probabilities {
        push_f32(buf, p);
    }
}

#[derive(Debug, thiserror::Error)]
enum BindingError {
    #[error(transparent)]
    Threshold(#[from] ThresholdError),
    #[error("invalid docsPerForward: must be at least 1, got 0")]
    ZeroDocsPerForward,
    #[error(transparent)]
    BackendParse(#[from] is_it_slop::BackendParseError),
    #[error("backend `{0}` is unavailable; available backends: {1}")]
    BackendUnavailable(Backend, String),
    #[error(transparent)]
    Analysis(#[from] Error),
    #[error(transparent)]
    Jni(#[from] jni::errors::Error),
    #[error("native panic: {0}")]
    Panic(String),
}

impl BindingError {
    fn is_invalid_request(&self) -> bool {
        matches!(
            self,
            Self::Threshold(_)
                | Self::ZeroDocsPerForward
                | Self::BackendParse(_)
                | Self::BackendUnavailable(..)
        )
    }
}

fn parse_backend(name: &str) -> Result<Backend, BindingError> {
    let backend: Backend = name.parse()?;
    if backend != Backend::Auto && !slop_available().contains(&backend) {
        let names = slop_available()
            .iter()
            .map(|backend| backend.name())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(BindingError::BackendUnavailable(backend, names));
    }
    Ok(backend)
}

fn detector(options: AnalyzeOptions) -> Result<Detector, BindingError> {
    let mut detector = Detector::new()
        .with_backend(options.backend)
        .with_cpu_fallback(options.cpu_fallback)
        .with_warmup_policy(options.warmup);
    if let Some(t) = options.threshold {
        let thr = Threshold::try_new(t)?;
        detector = detector.with_threshold(thr);
    }
    let docs_per_forward = options
        .docs_per_forward
        .map(|n| NonZeroUsize::new(n).ok_or(BindingError::ZeroDocsPerForward))
        .transpose()?;
    Ok(detector
        .with_strategy_overrides(docs_per_forward, options.concurrent.map(Concurrency::from)))
}

/// Analyse each text and encode all results into the binary wire buffer described at the crate
/// root.
fn analyze_each_bytes<T: AsRef<str>>(
    texts: &[T],
    options: AnalyzeOptions,
) -> Result<Vec<u8>, BindingError> {
    let detector = detector(options)?;
    let mut buf = Vec::with_capacity(4 + texts.len() * 80);
    push_u32(&mut buf, texts.len());
    for result in detector.analyze_each(texts) {
        match result {
            Ok(analysis) => encode_analysis(&mut buf, &analysis, options),
            Err(Error::EmptyInput) => buf.push(0),
            Err(other) => return Err(other.into()),
        }
    }
    Ok(buf)
}

#[expect(
    clippy::disallowed_methods,
    reason = "JNI boundary converts Rust panics into a Java exception"
)]
fn guarded<R>(
    env: &mut Env<'_>,
    null: R,
    body: impl FnOnce(&mut Env<'_>) -> Result<R, BindingError>,
) -> R {
    let outcome = catch_unwind(AssertUnwindSafe(|| body(env)));
    let error = match outcome {
        Ok(Ok(value)) => return value,
        Ok(Err(error)) => error,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "native panic".to_owned());
            BindingError::Panic(message)
        }
    };
    if error.is_invalid_request() {
        let _ = env.throw_new(
            jni_str!("java/lang/IllegalArgumentException"),
            JNIString::new(error.to_string()),
        );
    } else {
        let _ = env.throw_new(
            jni_str!("java/lang/IllegalStateException"),
            JNIString::new(error.to_string()),
        );
    }
    null
}

fn read_texts(
    env: &mut Env<'_>,
    texts: &JObjectArray<'_, JString<'_>>,
) -> Result<Vec<String>, BindingError> {
    let len = texts.len(env)?;
    (0..len)
        .map(|i| {
            let element = texts.get_element(env, i)?;
            Ok(element.try_to_string(env)?)
        })
        .collect()
}

/// `NativeBridge.analyzeEach(texts, hasThreshold, threshold, hasDocsPerForward, docsPerForward,
/// hasConcurrent, concurrent, spans, topSentences, backend, cpuFallback): ByteArray`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_analyzeEach<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    texts: JObjectArray<'local, JString<'local>>,
    has_threshold: jboolean,
    threshold: jfloat,
    has_docs_per_forward: jboolean,
    docs_per_forward: jint,
    has_concurrent: jboolean,
    concurrent: jboolean,
    spans: jboolean,
    top_sentences: jint,
    backend: JString<'local>,
    cpu_fallback: jboolean,
    wait_for_device: jboolean,
) -> jbyteArray {
    env.with_env(|env| -> jni::errors::Result<jbyteArray> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            let texts = read_texts(env, &texts)?;
            let backend_name = backend.try_to_string(env)?;
            let opts = AnalyzeOptions {
                threshold: has_threshold.then_some(threshold),
                docs_per_forward: has_docs_per_forward
                    .then(|| usize::try_from(docs_per_forward.max(0)).unwrap_or(0)),
                concurrent: has_concurrent.then_some(concurrent),
                backend: parse_backend(&backend_name)?,
                cpu_fallback: if cpu_fallback {
                    CpuFallback::Enabled
                } else {
                    CpuFallback::Disabled
                },
                warmup: if wait_for_device {
                    WarmupPolicy::WaitForDevice
                } else {
                    WarmupPolicy::AllowCpu
                },
                spans,
                top_sentences: usize::try_from(top_sentences.max(0)).unwrap_or(0),
            };
            let bytes = analyze_each_bytes(&texts, opts)?;
            let array = env.byte_array_from_slice(&bytes)?;
            Ok(array.into_raw())
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `NativeBridge.warmUp(): Unit`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_warmUp<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
) {
    env.with_env(|env| -> jni::errors::Result<()> {
        guarded(env, (), |_env| {
            Detector::new().warm_up();
            Ok(())
        });
        Ok(())
    })
    .resolve::<ThrowRuntimeExAndDefault>();
}

/// `NativeBridge.availableBackends(): String`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_availableBackends<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jstring {
    env.with_env(|env| -> jni::errors::Result<jstring> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            let names = slop_available()
                .iter()
                .map(|backend| backend.name())
                .collect::<Vec<_>>()
                .join(",");
            Ok(env.new_string(names).map(JString::into_raw)?)
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `NativeBridge.modelVersion(): String`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_modelVersion<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jstring {
    env.with_env(|env| -> jni::errors::Result<jstring> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            Ok(env.new_string(MODEL_VERSION).map(JString::into_raw)?)
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `NativeBridge.docAiThreshold(): Float`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_docAiThreshold<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jfloat {
    DOC_AI_THRESHOLD
}

/// `NativeBridge.docHumanThreshold(): Float`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_docHumanThreshold<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jfloat {
    DOC_HUMAN_THRESHOLD
}

/// `NativeBridge.shortTextWarningTokens(): Int`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_shortTextWarningTokens<
    'local,
>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jint {
    i32::try_from(SHORT_TEXT_WARNING_TOKENS).expect("SHORT_TEXT_WARNING_TOKENS fits i32")
}

/// `NativeBridge.mixedMinShare(): Float`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_mixedMinShare<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jfloat {
    MIXED_MIN_SHARE
}

/// `NativeBridge.branchSplitGap(): Float`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_branchSplitGap<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jfloat {
    BRANCH_SPLIT_GAP
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_utf16_offsets_and_blanks() {
        let emoji = "Hello 🚀 world. Second sentence here.";
        let bytes = analyze_each_bytes(
            &[emoji, "   "],
            AnalyzeOptions {
                spans: true,
                top_sentences: 2,
                ..AnalyzeOptions::default()
            },
        )
        .expect("encoding succeeds");
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 2);
        assert_eq!(bytes[4], 1, "first entry present");
        assert_eq!(*bytes.last().unwrap(), 0, "second entry blank");
    }

    #[test]
    fn rejects_invalid_threshold() {
        assert!(
            analyze_each_bytes(
                &["hello"],
                AnalyzeOptions {
                    threshold: Some(1.5),
                    ..AnalyzeOptions::default()
                }
            )
            .is_err()
        );
        assert!(
            analyze_each_bytes(
                &["hello"],
                AnalyzeOptions {
                    docs_per_forward: Some(0),
                    ..AnalyzeOptions::default()
                }
            )
            .is_err()
        );
    }
}
