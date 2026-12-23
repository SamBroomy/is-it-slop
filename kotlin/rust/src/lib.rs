//! JNI glue for the Kotlin/JVM and Android libraries (`is-it-slop-kotlin`).
//!
//! Kotlin hands over an array of texts plus options (`hasThreshold`, `threshold`,
//! `hasDocsPerForward`, `docsPerForward`, `hasConcurrent`, `concurrent`, `spans`, `topSentences`,
//! `backend`, `cpuFallback`) and receives a compact little-endian byte buffer
//! containing the full [`Analysis`] for every text (with UTF-16 code-unit offsets so
//! `String.substring(start, end)` works accurately across surrogate pairs). Every JNI entry point
//! catches panics and turns them into a Java exception because unwinding across JNI aborts the VM.
//!
//! Wire format (little-endian):
//! - `count: u32`
//! - Repeated `count` times:
//!   - `present: u8` (`0` = blank text -> `null`, `1` = analysis follows)
//!   - `ai_probability: f32`
//!   - `structure_ai_probability: f32`
//!   - `word_choice_ai_probability: f32`
//!   - `branch_gap: f32`
//!   - `classification: u8` (`0=Human, 1=AI, 2=Mixed, 3=Uncertain`)
//!   - `basis: u8` (`0=Score, 1=Spans, 2=Contradiction, 3=Threshold, 4=TooShort`)
//!   - `strength: u8` (`0=Clear, 1=Close`)
//!   - `warning_flags: u8` (`1=short_text, 2=mixed_content, 4=truncated`)
//!   - `chunk_count: u32`
//!   - `chunk_dispersion: f32` (`NaN` for single-chunk texts)
//!   - `token_count: u32`
//!   - `ai_share: f32`, `ai_assisted_share: f32`, `human_share: f32`
//!   - `raw_token_ai_mean: f32`
//!   - `threshold: f32` (`NaN` when the analysis has no threshold override)
//!   - when the `truncated` flag is set: `tokens_read: u32`, `chars_read: u32`, `chars_total: u32`
//!     (Unicode scalar values, not UTF-16 units)
//!   - `chunks_len: u32`, then `chunks_len` × `(start_utf16: u32, end_utf16: u32, ai_prob: f32)`
//!   - `has_spans: u8`, `spans_len: u32`, then `spans_len` × `(start_utf16: u32, end_utf16: u32,
//!     label: u8, tokens: u32, ai_prob: f32)`
//!   - `top_sentences_len: u32`, then `top_sentences_len` × `(start_utf16: u32, end_utf16: u32,
//!     tokens: u32, ai_prob: f32)`
//!   - `token_probabilities_len: u32` (equal to `token_count`), then that many `ai_prob: f32`

#![expect(
    clippy::missing_const_for_fn,
    reason = "JNI entry points are called by the JVM, never const-evaluated"
)]

use std::{
    num::NonZeroUsize,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind},
};

use is_it_slop::{
    Analysis, Backend, Basis, Classification, CpuFallback, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD,
    Detector, EnvError, Error, FallbackReport, MIN_JUDGED_TOKENS, MODEL_VERSION, ParseError,
    SHORT_TEXT_WARNING_TOKENS, SpanLabel, Strength, Threshold, ThresholdError,
    available_backends as slop_available,
    decision::{BRANCH_SPLIT_GAP, MIXED_MIN_SHARE},
    first_blank,
    offsets::Cursor,
    tuning::Concurrency,
};
use jni::{
    Env, EnvUnowned,
    errors::ThrowRuntimeExAndDefault,
    jni_str,
    objects::{JClass, JObjectArray, JString},
    refs::IntoAuto,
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
    /// Whether to encode CRF sentence-aligned spans.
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

// Wire codes read by `decodeAnalysis` in IsItSlop.kt. A core variant without an arm here
// must fail loudly rather than decode as a neighbouring variant.
const fn classification_code(c: Classification) -> u8 {
    match c {
        Classification::Human => 0,
        Classification::Ai => 1,
        Classification::Mixed => 2,
        Classification::Uncertain => 3,
        _ => panic!("unmapped core Classification variant: add it to the Kotlin binding"),
    }
}

const fn basis_code(b: Basis) -> u8 {
    match b {
        Basis::Score => 0,
        Basis::Spans => 1,
        Basis::Contradiction => 2,
        Basis::Threshold => 3,
        Basis::TooShort => 4,
        _ => panic!("unmapped core Basis variant: add it to the Kotlin binding"),
    }
}

const fn strength_code(s: Strength) -> u8 {
    match s {
        Strength::Clear => 0,
        Strength::Close => 1,
        _ => panic!("unmapped core Strength variant: add it to the Kotlin binding"),
    }
}

const fn span_label_code(v: SpanLabel) -> u8 {
    match v {
        SpanLabel::Human => 0,
        SpanLabel::AiAssisted => 1,
        SpanLabel::Ai => 2,
        _ => panic!("unmapped core SpanLabel variant: add it to the Kotlin binding"),
    }
}

fn encode_analysis(buf: &mut Vec<u8>, analysis: &Analysis<'_>, options: AnalyzeOptions) {
    let text = analysis.text();
    let branches = analysis.branch_scores();
    let shares = analysis.shares();
    let warnings = analysis.warnings();

    buf.push(1); // present
    push_f32(buf, analysis.ai_probability());
    push_f32(buf, branches.structure_ai_probability());
    push_f32(buf, branches.word_choice_ai_probability());
    push_f32(buf, branches.gap());
    buf.push(classification_code(analysis.classification()));
    buf.push(basis_code(analysis.basis()));
    buf.push(strength_code(analysis.strength()));
    let flags = u8::from(warnings.short_text)
        | (u8::from(warnings.mixed_content) << 1)
        | (u8::from(warnings.truncated) << 2);
    buf.push(flags);

    push_u32(buf, analysis.chunk_count());
    push_f32(buf, analysis.chunk_dispersion().unwrap_or(f32::NAN));
    push_u32(buf, analysis.token_count());
    push_f32(buf, shares.ai());
    push_f32(buf, shares.ai_assisted());
    push_f32(buf, shares.human());
    push_f32(buf, analysis.raw_token_ai_mean());
    push_f32(buf, analysis.threshold().map_or(f32::NAN, Threshold::value));
    if let Some(cut) = analysis.truncation() {
        push_u32(buf, cut.tokens_read);
        push_u32(buf, cut.chars_read);
        push_u32(buf, cut.chars_total);
    }

    let mut cursor = Cursor::new(text);
    let chunks = analysis.chunks();
    push_u32(buf, chunks.len());
    for chunk in &chunks {
        let Range { start, end } = cursor.range(chunk.range());
        push_u32(buf, start.utf16);
        push_u32(buf, end.utf16);
        push_f32(buf, chunk.ai_probability());
    }

    if options.spans {
        let spans = analysis.spans();
        buf.push(1);
        push_u32(buf, spans.len());
        for span in &spans {
            let Range { start, end } = cursor.range(span.range());
            push_u32(buf, start.utf16);
            push_u32(buf, end.utf16);
            buf.push(span_label_code(span.label()));
            push_u32(buf, span.tokens());
            push_f32(buf, span.ai_probability());
        }
    } else {
        buf.push(0);
        push_u32(buf, 0);
    }

    let sentences = analysis.top_ai_sentences(options.top_sentences);
    push_u32(buf, sentences.len());
    for sentence in &sentences {
        let Range { start, end } = cursor.range(sentence.range());
        push_u32(buf, start.utf16);
        push_u32(buf, end.utf16);
        push_u32(buf, sentence.tokens());
        push_f32(buf, sentence.ai_probability());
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
    #[error("docsPerForward must be an integer of at least 1, got 0")]
    ZeroDocsPerForward,
    #[error(transparent)]
    BackendParse(#[from] ParseError),
    #[error(transparent)]
    Env(#[from] EnvError),
    #[error(transparent)]
    Analysis(#[from] Error),
    #[error(transparent)]
    Jni(#[from] jni::errors::Error),
    #[error("native panic: {0}")]
    Panic(String),
}

impl BindingError {
    /// Errors the caller can fix by changing the request; the rest are runtime failures.
    const fn is_invalid_request(&self) -> bool {
        matches!(
            self,
            Self::Threshold(_)
                | Self::ZeroDocsPerForward
                | Self::BackendParse(_)
                | Self::Env(_)
                | Self::Analysis(Error::EmptyInput | Error::BackendUnavailable { .. })
                | Self::Jni(jni::errors::Error::NullPtr(_))
        )
    }
}

/// A JNI tri-state boolean: `-1` unset, `0` false, anything else true.
fn tri_state(value: jint) -> Option<bool> {
    (value >= 0).then_some(value != 0)
}

impl AnalyzeOptions {
    /// Backend from the request, else `IS_IT_SLOP_BACKEND`.
    fn with_backend(mut self, env: &Env<'_>, backend: &JString<'_>) -> Result<Self, BindingError> {
        self.backend = if backend.is_null() {
            Backend::from_env()?.unwrap_or_default()
        } else {
            backend.try_to_string(env)?.parse()?
        };
        Ok(self)
    }

    /// Backend and fallback from the request, else their `IS_IT_SLOP_*` variables.
    fn with_backend_options(
        mut self,
        env: &Env<'_>,
        backend: &JString<'_>,
        cpu_fallback: jint,
    ) -> Result<Self, BindingError> {
        self = self.with_backend(env, backend)?;
        self.cpu_fallback = match tri_state(cpu_fallback) {
            Some(true) => CpuFallback::Enabled,
            Some(false) => CpuFallback::Disabled,
            None => CpuFallback::from_env()?.unwrap_or_default(),
        };
        Ok(self)
    }
}

fn detector(options: AnalyzeOptions) -> Result<Detector, BindingError> {
    let mut detector = Detector::new()
        .with_backend(options.backend)?
        .with_cpu_fallback(options.cpu_fallback);
    if let Some(threshold) = options.threshold {
        detector = detector.with_threshold(Threshold::try_from(threshold)?);
    }
    if let Some(docs) = options.docs_per_forward {
        let docs = NonZeroUsize::new(docs).ok_or(BindingError::ZeroDocsPerForward)?;
        detector = detector.with_docs_per_forward(docs);
    }
    if let Some(concurrent) = options.concurrent {
        detector = detector.with_concurrency(Concurrency::from(concurrent));
    }
    Ok(detector)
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

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_u32(buf, s.len());
    buf.extend_from_slice(s.as_bytes());
}

/// Encodes a [`FallbackReport`] as `present: u8`, then `backend: str`, `failures: u64`,
/// `cpu_groups: u64`, `consecutive_failures: u32`, `retry_in_ms: f64` (`NaN` for none),
/// `has_error: u8` and `last_error: str`, where `str` is a `u32` byte length and UTF-8 bytes.
fn encode_fallback_report(report: Option<&FallbackReport>) -> Vec<u8> {
    let Some(report) = report else {
        return vec![0];
    };
    let mut buf = vec![1];
    push_str(&mut buf, report.backend.as_str());
    buf.extend_from_slice(&report.failures.to_le_bytes());
    buf.extend_from_slice(&report.cpu_groups.to_le_bytes());
    buf.extend_from_slice(&report.consecutive_failures.to_le_bytes());
    let retry_ms = report
        .retry_in
        .map_or(f64::NAN, |retry| retry.as_secs_f64() * 1000.0);
    buf.extend_from_slice(&retry_ms.to_le_bytes());
    buf.push(u8::from(report.last_error.is_some()));
    push_str(&mut buf, report.last_error.as_deref().unwrap_or_default());
    buf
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
    let class = if error.is_invalid_request() {
        jni_str!("java/lang/IllegalArgumentException")
    } else {
        jni_str!("java/lang/IllegalStateException")
    };
    let _ = env.throw_new(class, JNIString::new(error.to_string()));
    null
}

fn read_texts(
    env: &mut Env<'_>,
    texts: &JObjectArray<'_, JString<'_>>,
) -> Result<Vec<String>, BindingError> {
    let len = texts.len(env)?;
    (0..len)
        .map(|i| {
            // Free each element's local reference now: Android 7's local reference table holds
            // 512, so a large batch would overflow it before the native call returns.
            let element = texts.get_element(env, i)?.auto();
            Ok(element.try_to_string(env)?)
        })
        .collect()
}

/// `NativeBridge.analyzeEach(texts, hasThreshold, threshold, hasDocsPerForward, docsPerForward,
/// hasConcurrent, concurrent, spans, topSentences, backend, cpuFallback): ByteArray`
///
/// `backend` is `null` and `cpuFallback` is `-1` when unset.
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
    cpu_fallback: jint,
) -> jbyteArray {
    env.with_env(|env| -> jni::errors::Result<jbyteArray> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            let texts = read_texts(env, &texts)?;
            let opts = AnalyzeOptions {
                threshold: has_threshold.then_some(threshold),
                docs_per_forward: has_docs_per_forward
                    .then(|| usize::try_from(docs_per_forward.max(0)).unwrap_or(0)),
                concurrent: has_concurrent.then_some(concurrent),
                spans,
                top_sentences: usize::try_from(top_sentences.max(0)).unwrap_or(0),
                ..AnalyzeOptions::default()
            }
            .with_backend_options(&*env, &backend, cpu_fallback)?;
            let bytes = analyze_each_bytes(&texts, opts)?;
            let array = env.byte_array_from_slice(&bytes)?;
            Ok(array.into_raw())
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// The index of the first blank text by the core's rule, or `-1`; `jint` is as far as an array
/// index goes.
fn first_blank_index(texts: &[String]) -> jint {
    first_blank(texts).map_or(-1, |index| jint::try_from(index).unwrap_or(jint::MAX))
}

/// `NativeBridge.firstBlank(texts): Int`, the index of the first blank text or `-1`, so a batch can
/// be refused before any text is scored.
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_firstBlank<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    texts: JObjectArray<'local, JString<'local>>,
) -> jint {
    env.with_env(|env| -> jni::errors::Result<jint> {
        Ok(guarded(env, -1, |env| {
            Ok(first_blank_index(&read_texts(env, &texts)?))
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `NativeBridge.warmUp(backend, cpuFallback): Unit`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_warmUp<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    backend: JString<'local>,
    cpu_fallback: jint,
) {
    env.with_env(|env| -> jni::errors::Result<()> {
        guarded(env, (), |env| {
            let opts =
                AnalyzeOptions::default().with_backend_options(env, &backend, cpu_fallback)?;
            Ok(detector(opts)?.warm_up()?)
        });
        Ok(())
    })
    .resolve::<ThrowRuntimeExAndDefault>();
}

/// `NativeBridge.backendInfo(backend): String`, as `"<backend>\n<device>"`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_backendInfo<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    backend: JString<'local>,
) -> jstring {
    env.with_env(|env| -> jni::errors::Result<jstring> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            let opts = AnalyzeOptions::default().with_backend(&*env, &backend)?;
            let info = detector(opts)?.backend_info();
            let text = format!("{}\n{}", info.backend.as_str(), info.device);
            Ok(env.new_string(text).map(JString::into_raw)?)
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `NativeBridge.fallbackReport(backend): ByteArray`, encoded by `encode_fallback_report`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_fallbackReport<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    backend: JString<'local>,
) -> jbyteArray {
    env.with_env(|env| -> jni::errors::Result<jbyteArray> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            let opts = AnalyzeOptions::default().with_backend(&*env, &backend)?;
            let report = detector(opts)?.fallback_report();
            let bytes = encode_fallback_report(report.as_ref());
            Ok(env.byte_array_from_slice(&bytes)?.into_raw())
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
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
                .map(|backend| backend.as_str())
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

/// `NativeBridge.minJudgedTokens(): Int`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_minJudgedTokens<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jint {
    i32::try_from(MIN_JUDGED_TOKENS).expect("MIN_JUDGED_TOKENS fits i32")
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

    /// Core has no variant list, so a new variant must be added here too.
    #[test]
    fn enum_codes_are_distinct_and_dense() {
        fn assert_dense(codes: &[u8]) {
            for (i, &code) in codes.iter().enumerate() {
                assert_eq!(usize::from(code), i, "codes must be 0..n in order");
            }
        }
        assert_dense(&[
            classification_code(Classification::Human),
            classification_code(Classification::Ai),
            classification_code(Classification::Mixed),
            classification_code(Classification::Uncertain),
        ]);
        assert_dense(&[
            basis_code(Basis::Score),
            basis_code(Basis::Spans),
            basis_code(Basis::Contradiction),
            basis_code(Basis::Threshold),
            basis_code(Basis::TooShort),
        ]);
        assert_dense(&[
            strength_code(Strength::Clear),
            strength_code(Strength::Close),
        ]);
        assert_dense(&[
            span_label_code(SpanLabel::Human),
            span_label_code(SpanLabel::AiAssisted),
            span_label_code(SpanLabel::Ai),
        ]);
    }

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
    fn first_blank_index_is_minus_one_without_a_blank() {
        let texts = |items: &[&str]| items.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert_eq!(first_blank_index(&texts(&["a", " \n", ""])), 1);
        assert_eq!(first_blank_index(&texts(&["a", "b"])), -1);
    }

    #[test]
    fn rejects_invalid_threshold() {
        analyze_each_bytes(
            &["hello"],
            AnalyzeOptions {
                threshold: Some(1.5),
                ..AnalyzeOptions::default()
            },
        )
        .unwrap_err();
        analyze_each_bytes(
            &["hello"],
            AnalyzeOptions {
                docs_per_forward: Some(0),
                ..AnalyzeOptions::default()
            },
        )
        .unwrap_err();
    }
}
