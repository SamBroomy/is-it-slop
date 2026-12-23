//! C ABI bindings for `is-it-slop`.
//!
//! Exposes `analyze`, `analyze_batch`, `analyze_each`, `classify`, `warm_up`, `backend_info`,
//! `fallback_report`, and the shipped model constants through a `#[repr(C)]`
//! interface matching `c/include/is_it_slop.h`.
//!
//! Every `extern "C"` entry point checks pointers, validates UTF-8, catches panics with
//! `catch_unwind`, and allocates results on the Rust heap to be freed with
//! [`is_it_slop_analysis_free`] or [`is_it_slop_analysis_batch_free`].

#![expect(
    clippy::missing_const_for_fn,
    reason = "extern \"C\" FFI entry points are invoked across the C ABI"
)]

use core::ffi::{c_char, c_int};
use std::{
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr, slice, str,
};

use is_it_slop::{
    Analysis, Backend, Basis, Classification, CpuFallback, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD,
    Detector, Error, MIN_JUDGED_TOKENS, MODEL_VERSION, SHORT_TEXT_WARNING_TOKENS, SpanLabel,
    Strength, Threshold, available_backends,
    decision::{BRANCH_SPLIT_GAP, MIXED_MIN_SHARE},
    tuning::Concurrency,
};

/// Return status for fallible C API functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsItSlopStatus {
    /// Operation succeeded.
    Ok = 0,
    /// A required pointer argument was `NULL`.
    NullPointer = 1,
    /// Input bytes were not valid UTF-8.
    InvalidUtf8 = 2,
    /// Input text was empty/whitespace-only, or batch was empty.
    EmptyInput = 3,
    /// Custom threshold was outside `[0.0, 1.0]` or `NaN`.
    InvalidThreshold = 4,
    /// An unexpected panic occurred inside the library.
    Panic = 5,
    /// The library reported an error this version of the binding does not know.
    Unknown = 6,
    /// `docs_per_forward` was set to `0`.
    InvalidDocsPerForward = 7,
    /// `backend` is not a known [`IsItSlopBackend`] value.
    InvalidBackend = 8,
    /// The requested backend is not compiled into this build or has no device.
    BackendUnavailable = 9,
    /// `cpu_fallback` is not a known [`IsItSlopCpuFallback`] value.
    InvalidCpuFallback = 10,
    /// `struct_size` is too small to hold it; start from [`is_it_slop_options_default`].
    InvalidOptions = 11,
    /// The accelerator failed to initialise or failed with no Flex fallback.
    Device = 12,
    /// An `IS_IT_SLOP_*` environment variable read for a `FROM_ENV` option has an unknown value.
    InvalidEnv = 13,
}

/// Whether a runtime accelerator failure falls back to Flex.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsItSlopCpuFallback {
    /// Read `IS_IT_SLOP_CPU_FALLBACK`, else enabled (the default).
    FromEnv = -1,
    /// Score on Flex with cooldown retry.
    Enabled = 0,
    /// Fail with [`IsItSlopStatus::Device`] instead of falling back.
    Disabled = 1,
}

/// Inference backend selected in [`IsItSlopOptions::backend`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsItSlopBackend {
    /// Read `IS_IT_SLOP_BACKEND`, else auto (the default).
    FromEnv = -1,
    /// First available accelerator, else Flex.
    Auto = 0,
    /// Pure-Rust CPU.
    Flex = 1,
    /// NVIDIA CUDA.
    Cuda = 2,
    /// AMD `ROCm`.
    Rocm = 3,
    /// Apple Metal.
    Metal = 4,
    /// wgpu automatic graphics API.
    Wgpu = 5,
    /// wgpu pinned to Vulkan (experimental).
    Vulkan = 6,
}

fn map_backend(code: c_int) -> Result<Backend, IsItSlopStatus> {
    match code {
        -1 => Ok(Backend::from_env()
            .map_err(|_err| IsItSlopStatus::InvalidEnv)?
            .unwrap_or_default()),
        0 => Ok(Backend::Auto),
        1 => Ok(Backend::Flex),
        2 => Ok(Backend::Cuda),
        3 => Ok(Backend::Rocm),
        4 => Ok(Backend::Metal),
        5 => Ok(Backend::Wgpu),
        6 => Ok(Backend::Vulkan),
        _ => Err(IsItSlopStatus::InvalidBackend),
    }
}

const fn map_backend_out(backend: Backend) -> IsItSlopBackend {
    match backend {
        Backend::Auto => IsItSlopBackend::Auto,
        Backend::Flex => IsItSlopBackend::Flex,
        Backend::Cuda => IsItSlopBackend::Cuda,
        Backend::Rocm => IsItSlopBackend::Rocm,
        Backend::Metal => IsItSlopBackend::Metal,
        Backend::Wgpu => IsItSlopBackend::Wgpu,
        Backend::Vulkan => IsItSlopBackend::Vulkan,
        _ => panic!("available_backends never returns an unknown backend"),
    }
}

impl From<Error> for IsItSlopStatus {
    fn from(error: Error) -> Self {
        match error {
            Error::EmptyInput => Self::EmptyInput,
            Error::BackendUnavailable { .. } => Self::BackendUnavailable,
            Error::DeviceInit { .. } | Error::Device { .. } => Self::Device,
            _ => Self::Unknown,
        }
    }
}

/// Four-way authorship classification.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsItSlopClassification {
    /// Confident the text is human-written.
    Human = 0,
    /// Confident the text is AI-generated.
    Ai = 1,
    /// Active evidence of mixed human and AI or AI-assisted writing.
    Mixed = 2,
    /// Insufficient or conflicting evidence.
    Uncertain = 3,
}

/// Which rule produced the classification.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsItSlopBasis {
    /// Calibrated document score against the Human and AI bands.
    Score = 0,
    /// Sentence-level CRF token shares.
    Spans = 1,
    /// Document score reached the AI band while sentences read human.
    Contradiction = 2,
    /// Custom binary threshold override.
    Threshold = 3,
    /// Fewer than `MIN_JUDGED_TOKENS` tokens; always `Uncertain`.
    TooShort = 4,
}

/// How firmly the evidence supports the classification.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsItSlopStrength {
    /// Well past the deciding line with agreeing branches and enough text.
    Clear = 0,
    /// Near the deciding line, branches split, short text, or `Uncertain`.
    Close = 1,
}

/// What a span reads as.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsItSlopSpanLabel {
    /// Stretch decoded as human-written.
    Human = 0,
    /// Stretch decoded as AI-assisted.
    AiAssisted = 1,
    /// Stretch decoded as AI-generated.
    Ai = 2,
}

/// Options controlling analysis. Pass `NULL` to use defaults, or start from
/// [`is_it_slop_options_default`] so `struct_size` is set.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IsItSlopOptions {
    /// `sizeof(IsItSlopOptions)` as the caller compiled it. Fields past it keep their defaults,
    /// so a caller built against an older header still works.
    pub struct_size: usize,
    /// When `true`, override calibrated four-way classifications with `threshold`.
    pub has_threshold: bool,
    /// Binary AI/Human threshold in `[0.0, 1.0]`, ignored when `has_threshold` is `false`.
    pub threshold: f32,
    /// When `true`, schedule `docs_per_forward` texts per forward pass instead of the library
    /// default. Scheduling changes speed, never results.
    pub has_docs_per_forward: bool,
    /// Texts per forward pass, at least `1`; ignored when `has_docs_per_forward` is `false`.
    pub docs_per_forward: usize,
    /// When `true`, choose whether forward passes run concurrently instead of the library default.
    pub has_concurrent: bool,
    /// Run forward passes on a thread pool; ignored when `has_concurrent` is `false`.
    pub concurrent: bool,
    /// When `true`, populate `spans` on each returned analysis.
    pub spans: bool,
    /// Maximum number of top AI-scoring sentences to populate (`0` omits them).
    pub top_sentences: usize,
    /// One of the `IS_IT_SLOP_BACKEND_*` / [`IsItSlopBackend`] values.
    pub backend: c_int,
    /// One of the `IS_IT_SLOP_CPU_FALLBACK_*` / [`IsItSlopCpuFallback`] values.
    pub cpu_fallback: c_int,
}

impl Default for IsItSlopOptions {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            has_threshold: false,
            threshold: 0.0,
            has_docs_per_forward: false,
            docs_per_forward: 0,
            has_concurrent: false,
            concurrent: false,
            spans: false,
            top_sentences: 0,
            backend: IsItSlopBackend::FromEnv as c_int,
            cpu_fallback: IsItSlopCpuFallback::FromEnv as c_int,
        }
    }
}

/// One 256-token chunk with UTF-8 byte offsets into the input string.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IsItSlopChunk {
    /// Inclusive UTF-8 byte start offset.
    pub start: usize,
    /// Exclusive UTF-8 byte end offset.
    pub end: usize,
    /// Calibrated AI probability for this chunk.
    pub ai_probability: f32,
    /// Complement `1.0 - ai_probability`.
    pub human_probability: f32,
}

/// One sentence-aligned span with UTF-8 byte offsets into the input string.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IsItSlopSpan {
    /// Inclusive UTF-8 byte start offset.
    pub start: usize,
    /// Exclusive UTF-8 byte end offset.
    pub end: usize,
    /// What this span reads as.
    pub label: IsItSlopSpanLabel,
    /// Number of tokens in this span.
    pub tokens: usize,
    /// Mean marginal AI probability over this span.
    pub ai_probability: f32,
}

/// One sentence scored by the pre-CRF token head with UTF-8 byte offsets.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IsItSlopSentenceScore {
    /// Inclusive UTF-8 byte start offset.
    pub start: usize,
    /// Exclusive UTF-8 byte end offset.
    pub end: usize,
    /// Number of tokens in this sentence.
    pub tokens: usize,
    /// Mean pre-CRF AI probability over this sentence.
    pub ai_probability: f32,
}

/// How much of a too-long text the model read, always from its start.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IsItSlopTruncation {
    /// Tokens read.
    pub tokens_read: usize,
    /// Unicode scalar values from the start of the text that those tokens cover (not bytes).
    pub chars_read: usize,
    /// Unicode scalar values in the whole text (not bytes).
    pub chars_total: usize,
}

/// Heap-allocated analysis result for one text. Free with [`is_it_slop_analysis_free`].
#[repr(C)]
#[derive(Debug)]
pub struct IsItSlopAnalysis {
    /// Calibrated probability that the text is AI-generated.
    pub ai_probability: f32,
    /// Calibrated probability that the text is human-written (`1.0 - ai_probability`).
    pub human_probability: f32,
    /// Calibrated AI probability from the structure branch.
    pub structure_ai_probability: f32,
    /// Calibrated AI probability from the word-choice branch.
    pub word_choice_ai_probability: f32,
    /// Absolute difference between the structure and word-choice probabilities.
    pub branch_gap: f32,
    /// Classification of the document.
    pub classification: IsItSlopClassification,
    /// Rule that produced `classification`.
    pub basis: IsItSlopBasis,
    /// Firmness of the classification.
    pub strength: IsItSlopStrength,
    /// Number of 256-token chunks scored.
    pub chunk_count: usize,
    /// Whether `chunk_dispersion` is valid (`false` for single-chunk texts).
    pub has_chunk_dispersion: bool,
    /// Standard deviation of chunk probabilities (`NaN` when `has_chunk_dispersion` is `false`).
    pub chunk_dispersion: f32,
    /// Number of tokens the model read.
    pub token_count: usize,
    /// Fraction of tokens decoded as AI-generated.
    pub ai_share: f32,
    /// Fraction of tokens decoded as AI-assisted.
    pub ai_assisted_share: f32,
    /// Fraction of tokens decoded as human-written.
    pub human_share: f32,
    /// Mean pre-CRF per-token AI probability.
    pub raw_token_ai_mean: f32,
    /// Warning: input was under `SHORT_TEXT_WARNING_TOKENS` tokens.
    pub is_short_text: bool,
    /// Warning: token shares suggest mixed human/AI writing.
    pub is_mixed_content: bool,
    /// Warning: input exceeded the model's maximum chunk cap.
    pub is_truncated: bool,
    /// Whether `truncation` is valid (equal to `is_truncated`).
    pub has_truncation: bool,
    /// How much of the text the model read (all zero when `has_truncation` is `false`).
    pub truncation: IsItSlopTruncation,
    /// Pointer to `chunks_len` chunks (`NULL` when empty).
    pub chunks: *const IsItSlopChunk,
    /// Number of entries in `chunks`.
    pub chunks_len: usize,
    /// Whether spans were requested (`spans` is populated).
    pub has_spans: bool,
    /// Pointer to `spans_len` spans (`NULL` when omitted or empty).
    pub spans: *const IsItSlopSpan,
    /// Number of entries in `spans`.
    pub spans_len: usize,
    /// Pointer to `top_ai_sentences_len` top AI sentences (`NULL` when omitted or empty).
    pub top_ai_sentences: *const IsItSlopSentenceScore,
    /// Number of entries in `top_ai_sentences`.
    pub top_ai_sentences_len: usize,
    /// Whether the analysis was made with a threshold override.
    pub has_threshold: bool,
    /// The threshold override (`NaN` when `has_threshold` is `false`).
    pub threshold: f32,
    /// Pointer to `token_probabilities_len` per-token CRF AI probabilities (`NULL` when empty).
    pub token_probabilities: *const f32,
    /// Number of entries in `token_probabilities` (equal to `token_count`).
    pub token_probabilities_len: usize,
}

/// Heap-allocated batch of analyses. Free with [`is_it_slop_analysis_batch_free`].
///
/// For `is_it_slop_analyze_each`, blank inputs have `items[i] == NULL`.
#[repr(C)]
#[derive(Debug)]
pub struct IsItSlopAnalysisBatch {
    /// Array of `len` pointers to [`IsItSlopAnalysis`] (elements may be `NULL` for
    /// `analyze_each`).
    pub items: *const *mut IsItSlopAnalysis,
    /// Number of entries in `items`.
    pub len: usize,
}

const fn map_classification(c: Classification) -> IsItSlopClassification {
    match c {
        Classification::Human => IsItSlopClassification::Human,
        Classification::Ai => IsItSlopClassification::Ai,
        Classification::Mixed => IsItSlopClassification::Mixed,
        Classification::Uncertain => IsItSlopClassification::Uncertain,
        _ => panic!("unmapped core Classification variant: add it to the C binding"),
    }
}

const fn map_basis(b: Basis) -> IsItSlopBasis {
    match b {
        Basis::Score => IsItSlopBasis::Score,
        Basis::Spans => IsItSlopBasis::Spans,
        Basis::Contradiction => IsItSlopBasis::Contradiction,
        Basis::Threshold => IsItSlopBasis::Threshold,
        Basis::TooShort => IsItSlopBasis::TooShort,
        _ => panic!("unmapped core Basis variant: add it to the C binding"),
    }
}

const fn map_strength(s: Strength) -> IsItSlopStrength {
    match s {
        Strength::Clear => IsItSlopStrength::Clear,
        Strength::Close => IsItSlopStrength::Close,
        _ => panic!("unmapped core Strength variant: add it to the C binding"),
    }
}

const fn map_span_label(v: SpanLabel) -> IsItSlopSpanLabel {
    match v {
        SpanLabel::Ai => IsItSlopSpanLabel::Ai,
        SpanLabel::AiAssisted => IsItSlopSpanLabel::AiAssisted,
        SpanLabel::Human => IsItSlopSpanLabel::Human,
        _ => panic!("unmapped core SpanLabel variant: add it to the C binding"),
    }
}

fn vec_into_raw_parts<T>(vec: Vec<T>) -> (*const T, usize) {
    let boxed: Box<[T]> = vec.into_boxed_slice();
    let len = boxed.len();
    if len == 0 {
        return (ptr::null(), 0);
    }
    let ptr = Box::into_raw(boxed).cast::<T>();
    (ptr.cast_const(), len)
}

/// Reclaim a slice previously allocated by [`vec_into_raw_parts`].
///
/// # Safety
/// `ptr` and `len` must have come from [`vec_into_raw_parts`] and must not have been freed before.
unsafe fn free_raw_slice<T>(ptr: *const T, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr.cast_mut(), len);
        // SAFETY: caller guarantees `ptr..ptr+len` came from `Box::into_raw(Box<[T]>)`.
        drop(unsafe { Box::from_raw(slice_ptr) });
    }
}

fn build_analysis(analysis: &Analysis<'_>, options: IsItSlopOptions) -> *mut IsItSlopAnalysis {
    let branches = analysis.branch_scores();
    let shares = analysis.shares();
    let warnings = analysis.warnings();
    let dispersion = analysis.chunk_dispersion();
    let truncation = analysis.truncation();
    let threshold = analysis.threshold();
    let (token_probabilities, token_probabilities_len) =
        vec_into_raw_parts(analysis.token_probabilities().to_vec());

    let chunks_vec: Vec<IsItSlopChunk> = analysis
        .chunks()
        .into_iter()
        .map(|c| {
            let ai_probability = c.ai_probability();
            IsItSlopChunk {
                start: c.range().start,
                end: c.range().end,
                ai_probability,
                human_probability: 1.0 - ai_probability,
            }
        })
        .collect();
    let (chunks, chunks_len) = vec_into_raw_parts(chunks_vec);

    let (spans, spans_len) = if options.spans {
        let spans: Vec<IsItSlopSpan> = analysis
            .spans()
            .into_iter()
            .map(|s| IsItSlopSpan {
                start: s.range().start,
                end: s.range().end,
                label: map_span_label(s.label()),
                tokens: s.tokens(),
                ai_probability: s.ai_probability(),
            })
            .collect();
        vec_into_raw_parts(spans)
    } else {
        (ptr::null(), 0)
    };

    let (top_ai_sentences, top_ai_sentences_len) = if options.top_sentences > 0 {
        let sents: Vec<IsItSlopSentenceScore> = analysis
            .top_ai_sentences(options.top_sentences)
            .into_iter()
            .map(|s| IsItSlopSentenceScore {
                start: s.range().start,
                end: s.range().end,
                tokens: s.tokens(),
                ai_probability: s.ai_probability(),
            })
            .collect();
        vec_into_raw_parts(sents)
    } else {
        (ptr::null(), 0)
    };

    let boxed = Box::new(IsItSlopAnalysis {
        ai_probability: analysis.ai_probability(),
        human_probability: analysis.human_probability(),
        structure_ai_probability: branches.structure_ai_probability(),
        word_choice_ai_probability: branches.word_choice_ai_probability(),
        branch_gap: branches.gap(),
        classification: map_classification(analysis.classification()),
        basis: map_basis(analysis.basis()),
        strength: map_strength(analysis.strength()),
        chunk_count: analysis.chunk_count(),
        has_chunk_dispersion: dispersion.is_some(),
        chunk_dispersion: dispersion.unwrap_or(f32::NAN),
        token_count: analysis.token_count(),
        ai_share: shares.ai(),
        ai_assisted_share: shares.ai_assisted(),
        human_share: shares.human(),
        raw_token_ai_mean: analysis.raw_token_ai_mean(),
        is_short_text: warnings.short_text,
        is_mixed_content: warnings.mixed_content,
        is_truncated: warnings.truncated,
        has_truncation: truncation.is_some(),
        truncation: truncation.map_or(
            IsItSlopTruncation {
                tokens_read: 0,
                chars_read: 0,
                chars_total: 0,
            },
            |cut| IsItSlopTruncation {
                tokens_read: cut.tokens_read,
                chars_read: cut.chars_read,
                chars_total: cut.chars_total,
            },
        ),
        chunks,
        chunks_len,
        has_spans: options.spans,
        spans,
        spans_len,
        top_ai_sentences,
        top_ai_sentences_len,
        has_threshold: threshold.is_some(),
        threshold: threshold.map_or(f32::NAN, Threshold::value),
        token_probabilities,
        token_probabilities_len,
    });
    Box::into_raw(boxed)
}

fn map_cpu_fallback(code: c_int) -> Result<CpuFallback, IsItSlopStatus> {
    match code {
        -1 => Ok(CpuFallback::from_env()
            .map_err(|_err| IsItSlopStatus::InvalidEnv)?
            .unwrap_or_default()),
        0 => Ok(CpuFallback::Enabled),
        1 => Ok(CpuFallback::Disabled),
        _ => Err(IsItSlopStatus::InvalidCpuFallback),
    }
}

fn build_detector(options: IsItSlopOptions) -> Result<Detector, IsItSlopStatus> {
    let mut detector = Detector::new()
        .with_backend(map_backend(options.backend)?)?
        .with_cpu_fallback(map_cpu_fallback(options.cpu_fallback)?);
    if options.has_threshold {
        let threshold = Threshold::try_new(options.threshold)
            .map_err(|_err| IsItSlopStatus::InvalidThreshold)?;
        detector = detector.with_threshold(threshold);
    }
    if options.has_docs_per_forward {
        let docs = NonZeroUsize::new(options.docs_per_forward)
            .ok_or(IsItSlopStatus::InvalidDocsPerForward)?;
        detector = detector.with_docs_per_forward(docs);
    }
    if options.has_concurrent {
        detector = detector.with_concurrency(Concurrency::from(options.concurrent));
    }
    Ok(detector)
}

/// Reads the first `struct_size` bytes of `options` over the defaults.
///
/// # Safety
/// `options` must be `NULL` or point to a readable [`IsItSlopOptions`] prefix of `struct_size`
/// bytes.
unsafe fn read_options(options: *const IsItSlopOptions) -> Result<IsItSlopOptions, IsItSlopStatus> {
    let mut out = IsItSlopOptions::default();
    if options.is_null() {
        return Ok(out);
    }
    // SAFETY: caller guarantees `options` points to at least its `struct_size` field.
    let size = unsafe { (*options).struct_size };
    if size < size_of::<usize>() {
        return Err(IsItSlopStatus::InvalidOptions);
    }
    let len = size.min(size_of::<IsItSlopOptions>());
    // SAFETY: the caller's struct has `size >= len` readable bytes, `out` has `len` writable
    // bytes, and a prefix of a valid `IsItSlopOptions` is a valid prefix of `out`.
    unsafe {
        ptr::copy_nonoverlapping(options.cast::<u8>(), (&raw mut out).cast::<u8>(), len);
    }
    out.struct_size = size_of::<IsItSlopOptions>();
    Ok(out)
}

/// # Safety
/// As [`read_options`].
unsafe fn configure(
    options: *const IsItSlopOptions,
) -> Result<(IsItSlopOptions, Detector), IsItSlopStatus> {
    // SAFETY: forwarded from the caller.
    let options = unsafe { read_options(options) }?;
    Ok((options, build_detector(options)?))
}

/// Copies `text` into `out` as a NUL-terminated string, truncated on a character boundary.
fn write_c_str(text: &str, out: &mut [c_char]) {
    let mut len = text.len().min(out.len() - 1);
    while !text.is_char_boundary(len) {
        len -= 1;
    }
    // SAFETY: `text` and `out` are disjoint, `len < out.len()`, and `c_char` is 1 byte on every
    // platform regardless of signedness.
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr(), out.as_mut_ptr().cast::<u8>(), len);
    }
    out[len] = 0;
}

/// The backend and device a detector runs on.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IsItSlopBackendInfo {
    /// The concrete backend; never `IS_IT_SLOP_BACKEND_AUTO`.
    pub backend: IsItSlopBackend,
    /// NUL-terminated device label, such as `"cuda:0"`.
    pub device: [c_char; 32],
}

/// What the accelerator fallback did after a runtime device failure.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IsItSlopFallbackReport {
    /// The accelerator that failed.
    pub backend: IsItSlopBackend,
    /// Failed accelerator forward passes since the process started.
    pub failures: u64,
    /// Groups scored on Flex because of a failure or cooldown.
    pub cpu_groups: u64,
    /// Consecutive failures still blocking the accelerator; `0` means it recovered.
    pub consecutive_failures: u32,
    /// Whether the accelerator is cooling down; `retry_in_ms` is set only then.
    pub has_retry_in: bool,
    /// Milliseconds until the next accelerator probe.
    pub retry_in_ms: f64,
    /// NUL-terminated first line of the most recent device error, truncated; empty if none.
    pub last_error: [c_char; 256],
}

/// # Safety
/// `ptr` must be `NULL` or valid for `len` readable bytes.
unsafe fn read_utf8<'a>(ptr: *const c_char, len: usize) -> Result<&'a str, IsItSlopStatus> {
    if ptr.is_null() {
        return Err(IsItSlopStatus::NullPointer);
    }
    // SAFETY: caller guarantees `ptr` points to at least `len` readable bytes.
    let bytes = unsafe { slice::from_raw_parts(ptr.cast::<u8>(), len) };
    str::from_utf8(bytes).map_err(|_err| IsItSlopStatus::InvalidUtf8)
}

#[expect(
    clippy::disallowed_methods,
    reason = "C FFI boundary converts Rust panics into an error status"
)]
fn guarded(body: impl FnOnce() -> IsItSlopStatus) -> IsItSlopStatus {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(IsItSlopStatus::Panic)
}

/// NUL-terminated static model version string.
static MODEL_VERSION_C: std::sync::LazyLock<std::ffi::CString> = std::sync::LazyLock::new(|| {
    std::ffi::CString::new(MODEL_VERSION).expect("MODEL_VERSION contains no NUL bytes")
});

/// Return default [`IsItSlopOptions`]: every `has_*` flag and `spans` `false`, `top_sentences = 0`.
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_options_default() -> IsItSlopOptions {
    IsItSlopOptions::default()
}

/// Write the available backends into `out` (up to `capacity`) and return the total count.
///
/// Pass `NULL`/`0` to query the count; the concrete backends are returned in preference order.
///
/// # Safety
/// When `out` is non-null it must be writable for `capacity` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_available_backends(
    out: *mut IsItSlopBackend,
    capacity: usize,
) -> usize {
    #[expect(
        clippy::disallowed_methods,
        reason = "C FFI boundary must not unwind; returns 0 without writing on panic"
    )]
    catch_unwind(AssertUnwindSafe(|| {
        let available: Vec<IsItSlopBackend> = available_backends()
            .into_iter()
            .map(map_backend_out)
            .collect();
        if !out.is_null() {
            for (i, &backend) in available.iter().take(capacity).enumerate() {
                // SAFETY: caller guarantees `out` is writable for `capacity` elements.
                let slot = unsafe { out.add(i) };
                // SAFETY: `slot` points at the i-th element, in bounds by the contract above.
                unsafe { slot.write(backend) };
            }
        }
        available.len()
    }))
    .unwrap_or(0)
}

/// Return a NUL-terminated static string with this library's version. Do not free.
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Return a NUL-terminated static string with the embedded model version. Do not free.
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_model_version() -> *const c_char {
    MODEL_VERSION_C.as_ptr()
}

/// Return the calibrated AI threshold (`DOC_AI_THRESHOLD`).
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_doc_ai_threshold() -> f32 {
    DOC_AI_THRESHOLD
}

/// Return the calibrated Human threshold (`DOC_HUMAN_THRESHOLD`).
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_doc_human_threshold() -> f32 {
    DOC_HUMAN_THRESHOLD
}

/// Return the short-text warning threshold in tokens (`SHORT_TEXT_WARNING_TOKENS`).
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_short_text_warning_tokens() -> usize {
    SHORT_TEXT_WARNING_TOKENS
}

/// Return the token count below which the default classification is `Uncertain` with basis
/// `TooShort` (`MIN_JUDGED_TOKENS`).
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_min_judged_tokens() -> usize {
    MIN_JUDGED_TOKENS
}

/// Return the minimum opposing token share for `Mixed` (`MIXED_MIN_SHARE`).
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_mixed_min_share() -> f32 {
    MIXED_MIN_SHARE
}

/// Return the branch gap threshold (`BRANCH_SPLIT_GAP`).
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_branch_split_gap() -> f32 {
    BRANCH_SPLIT_GAP
}

/// Prepare the model for the backend `options` selects, blocking until an accelerator is ready.
///
/// # Safety
/// `options` may be `NULL` or point to a valid [`IsItSlopOptions`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_warm_up(options: *const IsItSlopOptions) -> IsItSlopStatus {
    guarded(|| {
        // SAFETY: `options` is null or valid per `# Safety`.
        match unsafe { configure(options) } {
            Ok((_, detector)) => detector
                .warm_up()
                .map_or_else(IsItSlopStatus::from, |()| IsItSlopStatus::Ok),
            Err(status) => status,
        }
    })
}

/// Write the backend and device a detector with `options` runs on.
///
/// # Safety
/// - `options` may be `NULL` or point to a valid [`IsItSlopOptions`].
/// - `out` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_backend_info(
    options: *const IsItSlopOptions,
    out: *mut IsItSlopBackendInfo,
) -> IsItSlopStatus {
    guarded(|| {
        if out.is_null() {
            return IsItSlopStatus::NullPointer;
        }
        // SAFETY: `options` is null or valid per `# Safety`.
        let detector = match unsafe { configure(options) } {
            Ok((_, detector)) => detector,
            Err(status) => return status,
        };
        let info = detector.backend_info();
        let mut device = [0; 32];
        write_c_str(&info.device, &mut device);
        // SAFETY: `out` is non-null and writable per `# Safety`.
        unsafe {
            out.write(IsItSlopBackendInfo {
                backend: map_backend_out(info.backend),
                device,
            });
        }
        IsItSlopStatus::Ok
    })
}

/// Write what the accelerator fallback has done for the backend `options` selects. Sets
/// `*has_report` to `false`, leaving `*out` untouched, if that device has not failed.
///
/// # Safety
/// - `options` may be `NULL` or point to a valid [`IsItSlopOptions`].
/// - `out` and `has_report` must be valid non-null writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_fallback_report(
    options: *const IsItSlopOptions,
    out: *mut IsItSlopFallbackReport,
    has_report: *mut bool,
) -> IsItSlopStatus {
    guarded(|| {
        if out.is_null() || has_report.is_null() {
            return IsItSlopStatus::NullPointer;
        }
        // SAFETY: `options` is null or valid per `# Safety`.
        let detector = match unsafe { configure(options) } {
            Ok((_, detector)) => detector,
            Err(status) => return status,
        };
        let Some(report) = detector.fallback_report() else {
            // SAFETY: `has_report` is non-null and writable per `# Safety`.
            unsafe { has_report.write(false) };
            return IsItSlopStatus::Ok;
        };
        let mut last_error = [0; 256];
        write_c_str(
            report.last_error.as_deref().unwrap_or_default(),
            &mut last_error,
        );
        let value = IsItSlopFallbackReport {
            backend: map_backend_out(report.backend),
            failures: report.failures,
            cpu_groups: report.cpu_groups,
            consecutive_failures: report.consecutive_failures,
            has_retry_in: report.retry_in.is_some(),
            retry_in_ms: report
                .retry_in
                .map_or(0.0, |retry| retry.as_secs_f64() * 1000.0),
            last_error,
        };
        // SAFETY: `out` is non-null and writable per `# Safety`.
        unsafe { out.write(value) };
        // SAFETY: `has_report` is non-null and writable per `# Safety`.
        unsafe { has_report.write(true) };
        IsItSlopStatus::Ok
    })
}

/// Analyse one UTF-8 text buffer.
///
/// # Safety
/// - `text` must point to `len` readable UTF-8 bytes.
/// - `options` may be `NULL` or point to a valid [`IsItSlopOptions`].
/// - `out` must be a valid non-null writable pointer. On success `*out` must be freed with
///   [`is_it_slop_analysis_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_analyze(
    text: *const c_char,
    len: usize,
    options: *const IsItSlopOptions,
    out: *mut *mut IsItSlopAnalysis,
) -> IsItSlopStatus {
    guarded(|| {
        if out.is_null() {
            return IsItSlopStatus::NullPointer;
        }
        // SAFETY: `out` is non-null and writable per `# Safety`.
        unsafe { *out = ptr::null_mut() };

        // SAFETY: `text`/`len` validated by caller contract.
        let text = match unsafe { read_utf8(text, len) } {
            Ok(s) => s,
            Err(status) => return status,
        };
        // SAFETY: `options` is null or valid per `# Safety`.
        let (opts, detector) = match unsafe { configure(options) } {
            Ok(configured) => configured,
            Err(status) => return status,
        };
        match detector.analyze(text) {
            Ok(analysis) => {
                // SAFETY: `out` is non-null and writable per `# Safety`.
                unsafe { *out = build_analysis(&analysis, opts) };
                IsItSlopStatus::Ok
            }
            Err(e) => e.into(),
        }
    })
}

/// Classify one UTF-8 text buffer and write only its [`IsItSlopClassification`].
///
/// # Safety
/// - `text` must point to `len` readable UTF-8 bytes.
/// - `options` may be `NULL` or point to a valid [`IsItSlopOptions`].
/// - `out` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_classify(
    text: *const c_char,
    len: usize,
    options: *const IsItSlopOptions,
    out: *mut IsItSlopClassification,
) -> IsItSlopStatus {
    guarded(|| {
        if out.is_null() {
            return IsItSlopStatus::NullPointer;
        }
        // SAFETY: `text`/`len` validated by caller contract.
        let text = match unsafe { read_utf8(text, len) } {
            Ok(s) => s,
            Err(status) => return status,
        };
        // SAFETY: `options` is null or valid per `# Safety`.
        let (_, detector) = match unsafe { configure(options) } {
            Ok(configured) => configured,
            Err(status) => return status,
        };
        match detector.classify(text) {
            Ok(class) => {
                // SAFETY: `out` is non-null and writable per `# Safety`.
                unsafe { *out = map_classification(class) };
                IsItSlopStatus::Ok
            }
            Err(e) => e.into(),
        }
    })
}

/// Write whether `analysis` reaches `threshold`, without running the model again.
///
/// # Safety
/// - `analysis` must be `NULL` or a live pointer returned by this library.
/// - `out` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_is_ai_at(
    analysis: *const IsItSlopAnalysis,
    threshold: f32,
    out: *mut bool,
) -> IsItSlopStatus {
    if analysis.is_null() || out.is_null() {
        return IsItSlopStatus::NullPointer;
    }
    let Ok(threshold) = Threshold::try_new(threshold) else {
        return IsItSlopStatus::InvalidThreshold;
    };
    // SAFETY: `analysis` is non-null and live per `# Safety`.
    let ai_probability = unsafe { (*analysis).ai_probability };
    // SAFETY: `out` is non-null and writable per `# Safety`.
    unsafe { *out = ai_probability >= threshold.value() };
    IsItSlopStatus::Ok
}

/// Write the binary classification for `analysis` at `threshold` (`AI` if `ai_probability >=
/// threshold`, else `Human`), without running the model again.
///
/// # Safety
/// - `analysis` must be `NULL` or a live pointer returned by this library.
/// - `out` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_classification_at(
    analysis: *const IsItSlopAnalysis,
    threshold: f32,
    out: *mut IsItSlopClassification,
) -> IsItSlopStatus {
    if out.is_null() {
        return IsItSlopStatus::NullPointer;
    }
    let mut is_ai = false;
    // SAFETY: `analysis` is null or valid per `# Safety`; `is_ai` is a local.
    let status = unsafe { is_it_slop_is_ai_at(analysis, threshold, &raw mut is_ai) };
    if status == IsItSlopStatus::Ok {
        let class = if is_ai {
            IsItSlopClassification::Ai
        } else {
            IsItSlopClassification::Human
        };
        // SAFETY: `out` is non-null and writable per `# Safety`.
        unsafe { *out = class };
    }
    status
}

/// # Safety
/// `texts` and `lens` must point to `count` readable entries when `count > 0`.
unsafe fn read_text_batch<'a>(
    texts: *const *const c_char,
    lens: *const usize,
    count: usize,
) -> Result<Vec<&'a str>, IsItSlopStatus> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if texts.is_null() || lens.is_null() {
        return Err(IsItSlopStatus::NullPointer);
    }
    // SAFETY: caller guarantees `texts` points to `count` pointers.
    let text_ptrs = unsafe { slice::from_raw_parts(texts, count) };
    // SAFETY: caller guarantees `lens` points to `count` lengths.
    let text_lens = unsafe { slice::from_raw_parts(lens, count) };
    text_ptrs
        .iter()
        .zip(text_lens)
        .map(|(&p, &l)| {
            // SAFETY: each `(p, l)` is a readable UTF-8 buffer per caller contract.
            unsafe { read_utf8(p, l) }
        })
        .collect()
}

/// Batch items built so far. Dropping it frees them, so an error or a panic partway through a
/// batch leaks nothing.
#[derive(Default)]
struct PartialBatch(Vec<*mut IsItSlopAnalysis>);

impl PartialBatch {
    fn push(&mut self, item: *mut IsItSlopAnalysis) {
        self.0.push(item);
    }

    /// Hand the items to the caller as one batch.
    fn into_raw(mut self) -> *mut IsItSlopAnalysisBatch {
        let (ptr, len) = vec_into_raw_parts(std::mem::take(&mut self.0));
        Box::into_raw(Box::new(IsItSlopAnalysisBatch { items: ptr, len }))
    }
}

impl Drop for PartialBatch {
    fn drop(&mut self) {
        for &item in &self.0 {
            // SAFETY: each element is null or came from `build_analysis`, and is owned here.
            unsafe { is_it_slop_analysis_free(item) };
        }
    }
}

/// Analyse a batch of UTF-8 texts, all or nothing.
///
/// Fails with [`IsItSlopStatus::EmptyInput`] if `count == 0` or any text is blank.
///
/// # Safety
/// - `texts` and `lens` must each point to `count` valid entries.
/// - `options` may be `NULL` or point to a valid [`IsItSlopOptions`].
/// - `out` must be a valid non-null writable pointer. On success `*out` must be freed with
///   [`is_it_slop_analysis_batch_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_analyze_batch(
    texts: *const *const c_char,
    lens: *const usize,
    count: usize,
    options: *const IsItSlopOptions,
    out: *mut *mut IsItSlopAnalysisBatch,
) -> IsItSlopStatus {
    guarded(|| {
        if out.is_null() {
            return IsItSlopStatus::NullPointer;
        }
        // SAFETY: `out` is non-null and writable per `# Safety`.
        unsafe { *out = ptr::null_mut() };

        // SAFETY: `options` is null or valid per `# Safety`.
        let (opts, detector) = match unsafe { configure(options) } {
            Ok(configured) => configured,
            Err(status) => return status,
        };
        if count == 0 {
            return IsItSlopStatus::EmptyInput;
        }
        // SAFETY: `texts` and `lens` have `count` valid entries per `# Safety`.
        let strs = match unsafe { read_text_batch(texts, lens, count) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        match detector.analyze_batch(&strs) {
            Ok(analyses) => {
                let mut items = PartialBatch::default();
                for analysis in &analyses {
                    items.push(build_analysis(analysis, opts));
                }
                // SAFETY: `out` is non-null and writable per `# Safety`.
                unsafe { *out = items.into_raw() };
                IsItSlopStatus::Ok
            }
            Err(e) => e.into(),
        }
    })
}

/// Analyse a batch of UTF-8 texts independently; blank inputs yield `NULL` in `items[i]`.
///
/// An empty batch (`count == 0`) succeeds with `len == 0`.
///
/// # Safety
/// - `texts` and `lens` must each point to `count` valid entries when `count > 0`.
/// - `options` may be `NULL` or point to a valid [`IsItSlopOptions`].
/// - `out` must be a valid non-null writable pointer. On success `*out` must be freed with
///   [`is_it_slop_analysis_batch_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_analyze_each(
    texts: *const *const c_char,
    lens: *const usize,
    count: usize,
    options: *const IsItSlopOptions,
    out: *mut *mut IsItSlopAnalysisBatch,
) -> IsItSlopStatus {
    guarded(|| {
        if out.is_null() {
            return IsItSlopStatus::NullPointer;
        }
        // SAFETY: `out` is non-null and writable per `# Safety`.
        unsafe { *out = ptr::null_mut() };

        // SAFETY: `options` is null or valid per `# Safety`.
        let (opts, detector) = match unsafe { configure(options) } {
            Ok(configured) => configured,
            Err(status) => return status,
        };
        // SAFETY: `texts` and `lens` have `count` valid entries when `count > 0`.
        let strs = match unsafe { read_text_batch(texts, lens, count) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let mut items = PartialBatch::default();
        for res in detector.analyze_each(&strs) {
            match res {
                Ok(a) => items.push(build_analysis(&a, opts)),
                Err(Error::EmptyInput) => items.push(ptr::null_mut()),
                Err(e) => return e.into(),
            }
        }
        // SAFETY: `out` is non-null and writable per `# Safety`.
        unsafe { *out = items.into_raw() };
        IsItSlopStatus::Ok
    })
}

/// Free an [`IsItSlopAnalysis`] allocated by [`is_it_slop_analyze`]. Safe to pass `NULL`.
///
/// # Safety
/// `analysis` must be `NULL` or a pointer returned by [`is_it_slop_analyze`] that has not been
/// freed already.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_analysis_free(analysis: *mut IsItSlopAnalysis) {
    if analysis.is_null() {
        return;
    }
    // SAFETY: caller guarantees `analysis` came from `Box::into_raw` and is freed once.
    let boxed = unsafe { Box::from_raw(analysis) };
    // SAFETY: `chunks` came from `vec_into_raw_parts`.
    unsafe { free_raw_slice(boxed.chunks, boxed.chunks_len) };
    // SAFETY: `spans` came from `vec_into_raw_parts`.
    unsafe { free_raw_slice(boxed.spans, boxed.spans_len) };
    // SAFETY: `top_ai_sentences` came from `vec_into_raw_parts`.
    unsafe { free_raw_slice(boxed.top_ai_sentences, boxed.top_ai_sentences_len) };
    // SAFETY: `token_probabilities` came from `vec_into_raw_parts`.
    unsafe { free_raw_slice(boxed.token_probabilities, boxed.token_probabilities_len) };
}

/// Free an [`IsItSlopAnalysisBatch`] and every non-null element inside it. Safe to pass `NULL`.
///
/// # Safety
/// `batch` must be `NULL` or a pointer returned by [`is_it_slop_analyze_batch`] or
/// [`is_it_slop_analyze_each`] that has not been freed already.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn is_it_slop_analysis_batch_free(batch: *mut IsItSlopAnalysisBatch) {
    if batch.is_null() {
        return;
    }
    // SAFETY: caller guarantees `batch` came from `Box::into_raw` and is freed once.
    let boxed = unsafe { Box::from_raw(batch) };
    if !boxed.items.is_null() && boxed.len > 0 {
        let slice_ptr = ptr::slice_from_raw_parts_mut(boxed.items.cast_mut(), boxed.len);
        // SAFETY: `items` came from `vec_into_raw_parts`.
        let items = unsafe { Box::from_raw(slice_ptr) };
        for ptr in items {
            // SAFETY: each element is null or came from `build_analysis`.
            unsafe { is_it_slop_analysis_free(ptr) };
        }
    }
}

/// Return a static human-readable name for a status code (never `NULL`).
#[unsafe(no_mangle)]
pub extern "C" fn is_it_slop_status_message(status: c_int) -> *const c_char {
    match status {
        0 => c"ok".as_ptr(),
        1 => c"null pointer".as_ptr(),
        2 => c"invalid utf-8".as_ptr(),
        3 => c"empty input".as_ptr(),
        4 => c"invalid threshold".as_ptr(),
        7 => c"invalid docs_per_forward".as_ptr(),
        8 => c"invalid backend".as_ptr(),
        9 => c"backend unavailable".as_ptr(),
        5 => c"internal panic".as_ptr(),
        6 => c"unknown error".as_ptr(),
        10 => c"invalid cpu_fallback".as_ptr(),
        11 => c"invalid options struct_size".as_ptr(),
        12 => c"device failure".as_ptr(),
        13 => c"invalid IS_IT_SLOP_* environment variable".as_ptr(),
        _ => c"unknown status".as_ptr(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct EnvGuard {
        name: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn set(name: &'static str, value: &str) -> Self {
            let prev = std::env::var_os(name);
            // SAFETY: callers hold `ENV_LOCK`, serializing env access across tests in this module.
            unsafe { std::env::set_var(name, value) };
            Self { name, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match self.prev.as_deref() {
                Some(prev) => {
                    // SAFETY: callers hold `ENV_LOCK`, serializing env access across tests in this
                    // module.
                    unsafe { std::env::set_var(self.name, prev) };
                }
                None => {
                    // SAFETY: callers hold `ENV_LOCK`, serializing env access across tests in this
                    // module.
                    unsafe { std::env::remove_var(self.name) };
                }
            }
        }
    }

    /// Core has no variant list, so a new variant must be added here too. The C names must
    /// match the core machine names.
    /// The C header is hand-written; `c/tests/test_c_api.c` asserts the same numbers against it.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn layout_matches_the_header() {
        use std::mem::{offset_of, size_of};

        assert_eq!(size_of::<IsItSlopOptions>(), 56);
        assert_eq!(offset_of!(IsItSlopOptions, struct_size), 0);
        assert_eq!(offset_of!(IsItSlopOptions, has_threshold), 8);
        assert_eq!(offset_of!(IsItSlopOptions, threshold), 12);
        assert_eq!(offset_of!(IsItSlopOptions, has_docs_per_forward), 16);
        assert_eq!(offset_of!(IsItSlopOptions, docs_per_forward), 24);
        assert_eq!(offset_of!(IsItSlopOptions, has_concurrent), 32);
        assert_eq!(offset_of!(IsItSlopOptions, concurrent), 33);
        assert_eq!(offset_of!(IsItSlopOptions, spans), 34);
        assert_eq!(offset_of!(IsItSlopOptions, top_sentences), 40);
        assert_eq!(offset_of!(IsItSlopOptions, backend), 48);
        assert_eq!(offset_of!(IsItSlopOptions, cpu_fallback), 52);
        assert_eq!(size_of::<IsItSlopBackendInfo>(), 36);
        assert_eq!(offset_of!(IsItSlopBackendInfo, backend), 0);
        assert_eq!(offset_of!(IsItSlopBackendInfo, device), 4);
        assert_eq!(size_of::<IsItSlopFallbackReport>(), 296);
        assert_eq!(offset_of!(IsItSlopFallbackReport, backend), 0);
        assert_eq!(offset_of!(IsItSlopFallbackReport, failures), 8);
        assert_eq!(offset_of!(IsItSlopFallbackReport, cpu_groups), 16);
        assert_eq!(offset_of!(IsItSlopFallbackReport, consecutive_failures), 24);
        assert_eq!(offset_of!(IsItSlopFallbackReport, has_retry_in), 28);
        assert_eq!(offset_of!(IsItSlopFallbackReport, retry_in_ms), 32);
        assert_eq!(offset_of!(IsItSlopFallbackReport, last_error), 40);
        assert_eq!(size_of::<IsItSlopChunk>(), 24);
        assert_eq!(offset_of!(IsItSlopChunk, start), 0);
        assert_eq!(offset_of!(IsItSlopChunk, end), 8);
        assert_eq!(offset_of!(IsItSlopChunk, ai_probability), 16);
        assert_eq!(offset_of!(IsItSlopChunk, human_probability), 20);
        assert_eq!(size_of::<IsItSlopSpan>(), 40);
        assert_eq!(offset_of!(IsItSlopSpan, start), 0);
        assert_eq!(offset_of!(IsItSlopSpan, end), 8);
        assert_eq!(offset_of!(IsItSlopSpan, label), 16);
        assert_eq!(offset_of!(IsItSlopSpan, tokens), 24);
        assert_eq!(offset_of!(IsItSlopSpan, ai_probability), 32);
        assert_eq!(size_of::<IsItSlopSentenceScore>(), 32);
        assert_eq!(offset_of!(IsItSlopSentenceScore, start), 0);
        assert_eq!(offset_of!(IsItSlopSentenceScore, end), 8);
        assert_eq!(offset_of!(IsItSlopSentenceScore, tokens), 16);
        assert_eq!(offset_of!(IsItSlopSentenceScore, ai_probability), 24);
        assert_eq!(size_of::<IsItSlopTruncation>(), 24);
        assert_eq!(offset_of!(IsItSlopTruncation, tokens_read), 0);
        assert_eq!(offset_of!(IsItSlopTruncation, chars_read), 8);
        assert_eq!(offset_of!(IsItSlopTruncation, chars_total), 16);
        assert_eq!(size_of::<IsItSlopAnalysis>(), 184);
        assert_eq!(offset_of!(IsItSlopAnalysis, ai_probability), 0);
        assert_eq!(offset_of!(IsItSlopAnalysis, human_probability), 4);
        assert_eq!(offset_of!(IsItSlopAnalysis, structure_ai_probability), 8);
        assert_eq!(offset_of!(IsItSlopAnalysis, word_choice_ai_probability), 12);
        assert_eq!(offset_of!(IsItSlopAnalysis, branch_gap), 16);
        assert_eq!(offset_of!(IsItSlopAnalysis, classification), 20);
        assert_eq!(offset_of!(IsItSlopAnalysis, basis), 24);
        assert_eq!(offset_of!(IsItSlopAnalysis, strength), 28);
        assert_eq!(offset_of!(IsItSlopAnalysis, chunk_count), 32);
        assert_eq!(offset_of!(IsItSlopAnalysis, has_chunk_dispersion), 40);
        assert_eq!(offset_of!(IsItSlopAnalysis, chunk_dispersion), 44);
        assert_eq!(offset_of!(IsItSlopAnalysis, token_count), 48);
        assert_eq!(offset_of!(IsItSlopAnalysis, ai_share), 56);
        assert_eq!(offset_of!(IsItSlopAnalysis, ai_assisted_share), 60);
        assert_eq!(offset_of!(IsItSlopAnalysis, human_share), 64);
        assert_eq!(offset_of!(IsItSlopAnalysis, raw_token_ai_mean), 68);
        assert_eq!(offset_of!(IsItSlopAnalysis, is_short_text), 72);
        assert_eq!(offset_of!(IsItSlopAnalysis, is_mixed_content), 73);
        assert_eq!(offset_of!(IsItSlopAnalysis, is_truncated), 74);
        assert_eq!(offset_of!(IsItSlopAnalysis, has_truncation), 75);
        assert_eq!(offset_of!(IsItSlopAnalysis, truncation), 80);
        assert_eq!(offset_of!(IsItSlopAnalysis, chunks), 104);
        assert_eq!(offset_of!(IsItSlopAnalysis, chunks_len), 112);
        assert_eq!(offset_of!(IsItSlopAnalysis, has_spans), 120);
        assert_eq!(offset_of!(IsItSlopAnalysis, spans), 128);
        assert_eq!(offset_of!(IsItSlopAnalysis, spans_len), 136);
        assert_eq!(offset_of!(IsItSlopAnalysis, top_ai_sentences), 144);
        assert_eq!(offset_of!(IsItSlopAnalysis, top_ai_sentences_len), 152);
        assert_eq!(offset_of!(IsItSlopAnalysis, has_threshold), 160);
        assert_eq!(offset_of!(IsItSlopAnalysis, threshold), 164);
        assert_eq!(offset_of!(IsItSlopAnalysis, token_probabilities), 168);
        assert_eq!(offset_of!(IsItSlopAnalysis, token_probabilities_len), 176);
        assert_eq!(size_of::<IsItSlopAnalysisBatch>(), 16);
        assert_eq!(offset_of!(IsItSlopAnalysisBatch, items), 0);
        assert_eq!(offset_of!(IsItSlopAnalysisBatch, len), 8);
    }

    #[test]
    fn enum_maps_are_distinct_and_named_like_core() {
        let classifications = [
            (Classification::Human, IsItSlopClassification::Human, 0),
            (Classification::Ai, IsItSlopClassification::Ai, 1),
            (Classification::Mixed, IsItSlopClassification::Mixed, 2),
            (
                Classification::Uncertain,
                IsItSlopClassification::Uncertain,
                3,
            ),
        ];
        for (core, mapped, value) in classifications {
            assert_eq!(map_classification(core), mapped);
            assert_eq!(mapped as i32, value, "{}", core.as_str());
        }
        let bases = [
            (Basis::Score, IsItSlopBasis::Score, 0),
            (Basis::Spans, IsItSlopBasis::Spans, 1),
            (Basis::Contradiction, IsItSlopBasis::Contradiction, 2),
            (Basis::Threshold, IsItSlopBasis::Threshold, 3),
            (Basis::TooShort, IsItSlopBasis::TooShort, 4),
        ];
        for (core, mapped, value) in bases {
            assert_eq!(map_basis(core), mapped);
            assert_eq!(mapped as i32, value, "{}", core.as_str());
        }
        let strengths = [
            (Strength::Clear, IsItSlopStrength::Clear, 0),
            (Strength::Close, IsItSlopStrength::Close, 1),
        ];
        for (core, mapped, value) in strengths {
            assert_eq!(map_strength(core), mapped);
            assert_eq!(mapped as i32, value, "{}", core.as_str());
        }
        let labels = [
            (SpanLabel::Human, IsItSlopSpanLabel::Human, 0),
            (SpanLabel::AiAssisted, IsItSlopSpanLabel::AiAssisted, 1),
            (SpanLabel::Ai, IsItSlopSpanLabel::Ai, 2),
        ];
        for (core, mapped, value) in labels {
            assert_eq!(map_span_label(core), mapped);
            assert_eq!(mapped as i32, value, "{}", core.as_str());
        }
    }

    #[test]
    fn single_and_batch_round_trip() {
        let _lock = ENV_LOCK.lock().unwrap();
        let text = "Four score and seven years ago our fathers brought forth on this continent.";
        let opts = IsItSlopOptions {
            spans: true,
            top_sentences: 2,
            ..IsItSlopOptions::default()
        };
        let mut out: *mut IsItSlopAnalysis = ptr::null_mut();
        // SAFETY: valid UTF-8 pointer/len and writable `out`.
        let status = unsafe {
            is_it_slop_analyze(
                text.as_ptr().cast(),
                text.len(),
                &raw const opts,
                &raw mut out,
            )
        };
        assert_eq!(status, IsItSlopStatus::Ok, "analyze succeeds");
        assert!(!out.is_null(), "output pointer populated");
        // SAFETY: `out` is valid until freed below.
        let a = unsafe { &*out };
        assert!(
            (a.ai_probability + a.human_probability - 1.0).abs() < 1e-6,
            "probs sum to 1"
        );
        assert!(
            a.chunks_len == a.chunk_count && a.chunks_len == 1,
            "single chunk"
        );
        assert!(a.has_spans, "spans populated");
        assert!(a.top_ai_sentences_len <= 2, "top sentences bounded");
        // SAFETY: allocated by `is_it_slop_analyze`.
        unsafe { is_it_slop_analysis_free(out) };
    }

    #[test]
    fn options_struct_size_guards_the_layout() {
        let _lock = ENV_LOCK.lock().unwrap();
        let text = "Some text to score.";
        let analyze = |opts: &IsItSlopOptions| {
            let mut out: *mut IsItSlopAnalysis = ptr::null_mut();
            // SAFETY: valid UTF-8 pointer/len, valid options and writable `out`.
            let status =
                unsafe { is_it_slop_analyze(text.as_ptr().cast(), text.len(), opts, &raw mut out) };
            // SAFETY: null or allocated by `is_it_slop_analyze`.
            unsafe { is_it_slop_analysis_free(out) };
            status
        };
        let zeroed = IsItSlopOptions {
            struct_size: 0,
            ..IsItSlopOptions::default()
        };
        assert_eq!(analyze(&zeroed), IsItSlopStatus::InvalidOptions);
        // An older caller's struct ends before `backend`: the rest keep their defaults.
        let older = IsItSlopOptions {
            struct_size: core::mem::offset_of!(IsItSlopOptions, backend),
            backend: 99,
            ..IsItSlopOptions::default()
        };
        assert_eq!(analyze(&older), IsItSlopStatus::Ok);
        let bad_backend = IsItSlopOptions {
            backend: 99,
            ..IsItSlopOptions::default()
        };
        assert_eq!(analyze(&bad_backend), IsItSlopStatus::InvalidBackend);
    }

    #[test]
    fn backend_info_reports_flex() {
        let opts = IsItSlopOptions {
            backend: IsItSlopBackend::Flex as c_int,
            ..IsItSlopOptions::default()
        };
        let mut info = IsItSlopBackendInfo {
            backend: IsItSlopBackend::Auto,
            device: [0; 32],
        };
        // SAFETY: valid options and writable `info`.
        let status = unsafe { is_it_slop_backend_info(&raw const opts, &raw mut info) };
        assert_eq!(status, IsItSlopStatus::Ok);
        assert_eq!(info.backend, IsItSlopBackend::Flex);
        // SAFETY: `write_c_str` NUL-terminates `device`.
        let device = unsafe { core::ffi::CStr::from_ptr(info.device.as_ptr()) };
        assert_eq!(device, c"flex");
    }

    #[test]
    fn c_strings_truncate_on_a_char_boundary() {
        let mut out = [1; 4];
        write_c_str("aé€", &mut out);
        // SAFETY: `write_c_str` always NUL-terminates within `out`.
        let written = unsafe { core::ffi::CStr::from_ptr(out.as_ptr()) };
        assert_eq!(written.to_bytes(), "aé".as_bytes());
        assert_eq!(out[3], 0);
    }

    #[test]
    fn each_handles_blanks_and_null_guards() {
        let _lock = ENV_LOCK.lock().unwrap();
        let a = "First valid text.";
        let b = "   ";
        let ptrs = [a.as_ptr().cast::<c_char>(), b.as_ptr().cast::<c_char>()];
        let lens = [a.len(), b.len()];
        let mut batch: *mut IsItSlopAnalysisBatch = ptr::null_mut();
        // SAFETY: valid arrays of length 2.
        let status = unsafe {
            is_it_slop_analyze_each(ptrs.as_ptr(), lens.as_ptr(), 2, ptr::null(), &raw mut batch)
        };
        assert_eq!(status, IsItSlopStatus::Ok, "analyze_each succeeds");
        // SAFETY: `batch` is valid until freed below.
        let b_ref = unsafe { &*batch };
        assert_eq!(b_ref.len, 2, "two slots");
        // SAFETY: `items` has `len` elements.
        let items = unsafe { slice::from_raw_parts(b_ref.items, b_ref.len) };
        assert!(!items[0].is_null(), "first item present");
        assert!(items[1].is_null(), "blank item is null");
        // SAFETY: allocated by `is_it_slop_analyze_each`.
        unsafe { is_it_slop_analysis_batch_free(batch) };
    }

    #[test]
    fn env_vars_control_from_env_options() {
        let _lock = ENV_LOCK.lock().unwrap();
        let text = "Environment variable validation sample.";
        let analyze = |opts: &IsItSlopOptions| {
            let mut out: *mut IsItSlopAnalysis = ptr::null_mut();
            // SAFETY: valid UTF-8 pointer/len, valid options, writable `out`.
            let status =
                unsafe { is_it_slop_analyze(text.as_ptr().cast(), text.len(), opts, &raw mut out) };
            // SAFETY: null or allocated by `is_it_slop_analyze`.
            unsafe { is_it_slop_analysis_free(out) };
            status
        };

        {
            let _guard = EnvGuard::set("IS_IT_SLOP_BACKEND", "bogus");
            assert_eq!(
                analyze(&IsItSlopOptions::default()),
                IsItSlopStatus::InvalidEnv
            );
            let explicit_backend = IsItSlopOptions {
                backend: IsItSlopBackend::Flex as c_int,
                ..IsItSlopOptions::default()
            };
            assert_eq!(analyze(&explicit_backend), IsItSlopStatus::Ok);
        }

        {
            let _guard = EnvGuard::set("IS_IT_SLOP_BACKEND", "flex");
            let default_opts = IsItSlopOptions::default();
            let mut info = IsItSlopBackendInfo {
                backend: IsItSlopBackend::Auto,
                device: [0; 32],
            };
            // SAFETY: valid default options and writable `info`.
            let status = unsafe { is_it_slop_backend_info(&raw const default_opts, &raw mut info) };
            assert_eq!(status, IsItSlopStatus::Ok);
            assert_eq!(info.backend, IsItSlopBackend::Flex);
        }

        {
            let _guard = EnvGuard::set("IS_IT_SLOP_CPU_FALLBACK", "maybe");
            assert_eq!(
                analyze(&IsItSlopOptions::default()),
                IsItSlopStatus::InvalidEnv
            );
            let explicit_fallback = IsItSlopOptions {
                cpu_fallback: IsItSlopCpuFallback::Disabled as c_int,
                ..IsItSlopOptions::default()
            };
            assert_eq!(analyze(&explicit_fallback), IsItSlopStatus::Ok);
        }

        let _zero_fallback = EnvGuard::set("IS_IT_SLOP_CPU_FALLBACK", "0");
        assert_eq!(analyze(&IsItSlopOptions::default()), IsItSlopStatus::Ok);
    }
}
