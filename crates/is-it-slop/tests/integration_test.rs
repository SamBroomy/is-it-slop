//! Integration tests for the is-it-slop inference pipeline.
//!
//! These tests validate the full end-to-end pipeline from text input to prediction,
//! including text cleaning, tokenization, encoding, and the Burn forward pass.

#[cfg_attr(
    not(accelerated),
    expect(dead_code, reason = "only the device tests use `concrete_backend`")
)]
mod common;

use is_it_slop::{Classification, MODEL_VERSION, Threshold};

/// Test basic single-text prediction
#[test]
fn test_predict_single_text() {
    let text = "This is a test text for the inference pipeline.";
    let predictor = common::detector();
    let result = predictor.analyze(text);

    assert!(result.is_ok(), "Prediction should succeed");
    let prediction = result.unwrap();

    // Verify probabilities are valid
    assert!(
        prediction.ai_probability() >= 0.0,
        "AI probability should be non-negative"
    );
    assert!(
        prediction.ai_probability() <= 1.0,
        "AI probability should be at most 1.0"
    );

    // Verify probabilities sum to 1.0
    let total = prediction.ai_probability() + prediction.human_probability();
    assert!(
        (total - 1.0).abs() < 1e-5,
        "Probabilities should sum to 1.0, got {total}"
    );

    // Verify classification is one of the valid four-way classifications
    let classification = predictor.classify(text).unwrap();
    assert!(
        matches!(
            classification,
            Classification::Human
                | Classification::Ai
                | Classification::Mixed
                | Classification::Uncertain
        ),
        "Classification should be a valid classification, got {classification}"
    );

    // Verify chunk predictions exist
    assert!(
        prediction.chunk_count() > 0,
        "Should have at least one chunk prediction"
    );
}

/// Test prediction with short text (single chunk)
#[test]
fn test_predict_short_text() {
    let short_text = "Hello world";
    let predictor = common::detector();
    let result = predictor.analyze(short_text);

    assert!(result.is_ok(), "Short text prediction should succeed");
    let prediction = result.unwrap();

    // Short text should produce single chunk
    assert_eq!(
        prediction.chunk_count(),
        1,
        "Short text should produce exactly one chunk"
    );
    // Single chunk has no dispersion
    assert!(
        prediction.chunk_dispersion().is_none(),
        "Single chunk should have no dispersion"
    );
}

/// Test prediction with long text (multiple chunks)
#[test]
fn test_predict_long_text() {
    // Create text long enough to produce multiple chunks (~500 words)
    let long_text = "word example test sample ".repeat(125);
    let predictor = common::detector();
    let result = predictor.analyze(&long_text);

    assert!(result.is_ok(), "Long text prediction should succeed");
    let prediction = result.unwrap();

    // Long text should produce multiple chunks
    assert!(
        prediction.chunk_count() > 1,
        "Long text should produce multiple chunks, got {}",
        prediction.chunk_count()
    );

    // Verify all chunk predictions are valid
    for (i, chunk_pred) in prediction.chunks().iter().enumerate() {
        assert!(
            chunk_pred.ai_probability() >= 0.0 && chunk_pred.ai_probability() <= 1.0,
            "Chunk {i} has invalid probability: {}",
            chunk_pred.ai_probability()
        );
    }

    // Multi-chunk documents report a dispersion
    let dispersion = prediction
        .chunk_dispersion()
        .expect("multi-chunk document should have a dispersion");
    assert!(
        (0.0..=0.5).contains(&dispersion),
        "Chunk dispersion should be a probability std dev, got {dispersion}"
    );
}

/// Test batch prediction
#[test]
fn test_predict_batch() {
    let texts = vec!["First test text.", "Second test text.", "Third test text."];
    let predictor = common::detector();
    let results = predictor.analyze_batch(&texts);

    assert!(results.is_ok(), "Batch prediction should succeed");
    let predictions = results.unwrap();

    // Should return one prediction per input
    assert_eq!(
        predictions.len(),
        texts.len(),
        "Should have one prediction per input text"
    );

    // Verify all predictions are valid
    for (i, prediction) in predictions.iter().enumerate() {
        assert!(
            prediction.ai_probability() >= 0.0 && prediction.ai_probability() <= 1.0,
            "Prediction {i} has invalid probability"
        );
        assert!(
            prediction.chunk_count() > 0,
            "Prediction {i} should have chunk predictions"
        );
    }
}

/// Test batch prediction with empty input
#[test]
fn test_predict_batch_empty() {
    let texts: Vec<&str> = vec![];
    let predictor = common::detector();
    let err = predictor
        .analyze_batch(&texts)
        .expect_err("empty batch must return EmptyInput");
    assert!(
        matches!(err, is_it_slop::Error::EmptyInput),
        "unexpected error: {err}"
    );
}

/// Test prediction determinism
#[test]
fn test_predict_deterministic() {
    let text = "Deterministic prediction test.";
    let predictor = common::detector();

    let result1 = predictor.analyze(text).unwrap();
    let result2 = predictor.analyze(text).unwrap();

    // Same input should produce identical results
    assert_eq!(
        result1.ai_probability(),
        result2.ai_probability(),
        "Predictions should be deterministic"
    );
    assert_eq!(
        result1.classification(),
        result2.classification(),
        "Classifications should be deterministic"
    );
    assert_eq!(
        result1.chunk_count(),
        result2.chunk_count(),
        "Chunk counts should be deterministic"
    );
}

/// Test batch vs single consistency
#[test]
fn test_batch_vs_single_consistency() {
    let texts = vec!["Test one.", "Test two."];
    let predictor = common::detector();

    // Batch prediction
    let batch_results = predictor.analyze_batch(&texts).unwrap();

    // Individual predictions
    let single_results: Vec<_> = texts
        .iter()
        .map(|&text| predictor.analyze(text).unwrap())
        .collect();

    // Results should match (F32 GPUs sum across a batch in a different order; F16 rounds more
    // coarsely).
    let tol = match predictor.backend_info().backend {
        is_it_slop::Backend::Flex => 1e-6,
        is_it_slop::Backend::Wgpu | is_it_slop::Backend::Vulkan | is_it_slop::Backend::Metal => {
            1e-3
        }
        _ => 1e-5,
    };
    assert_eq!(batch_results.len(), single_results.len());
    for (batch, single) in batch_results.iter().zip(single_results.iter()) {
        let diff = (batch.ai_probability() - single.ai_probability()).abs();
        assert!(
            diff < tol,
            "Batch and single predictions should match (diff = {diff:e}, tol = {tol:e})"
        );
        assert_eq!(
            batch.classification(),
            single.classification(),
            "Batch and single classifications should match"
        );
    }
}

/// Test prediction with special characters
#[test]
fn test_predict_special_characters() {
    let text = "Test with émojis 🚀 and spëcial çhars ñ";
    let predictor = common::detector();
    let result = predictor.analyze(text);

    assert!(
        result.is_ok(),
        "Prediction with special characters should succeed"
    );
}

/// Test prediction with unicode text
#[test]
fn test_predict_unicode() {
    let texts = vec![
        "日本語テキスト",   // Japanese
        "Текст на русском", // Russian
        "النص العربي",      // Arabic
        "中文文本",         // Chinese
    ];
    let predictor = common::detector();

    for text in texts {
        let result = predictor.analyze(text);
        assert!(
            result.is_ok(),
            "Unicode text prediction should succeed for: {text}"
        );
    }
}

/// Test prediction with whitespace-only text
#[test]
fn test_predict_whitespace_only() {
    let text = "   \n\t  ";
    let predictor = common::detector();
    let result = predictor.analyze(text);

    assert!(result.is_err(), "Whitespace-only text should be rejected");
}

/// Test prediction with HTML entities
#[test]
fn test_predict_html_entities() {
    let text = "Test&nbsp;with&mdash;HTML&quot;entities";
    let predictor = common::detector();
    let result = predictor.analyze(text);

    assert!(
        result.is_ok(),
        "HTML entities should be cleaned and handled"
    );
}

/// Test large batch performance
#[test]
fn test_predict_large_batch() {
    let texts: Vec<String> = (0..100).map(|i| format!("Test text number {i}")).collect();
    let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let predictor = common::detector();

    let result = predictor.analyze_batch(&text_refs);

    assert!(result.is_ok(), "Large batch should succeed");
    let predictions = result.unwrap();

    assert_eq!(predictions.len(), 100, "Should predict all 100 texts");

    // All predictions should be valid
    for prediction in &predictions {
        assert!(prediction.ai_probability() >= 0.0);
        assert!(prediction.ai_probability() <= 1.0);
    }
}

/// Test classification using classify method
#[test]
fn test_classify_method() {
    let text = "Test classification method.";
    let predictor = common::detector();
    let result = predictor.classify(text);

    assert!(result.is_ok(), "Classification should succeed");
    let classification = result.unwrap();

    assert!(
        matches!(
            classification,
            Classification::Human
                | Classification::Ai
                | Classification::Mixed
                | Classification::Uncertain
        ),
        "Classification should be a valid four-way classification, got {classification}"
    );
}

/// Test model version is available
#[test]
fn test_model_version_available() {
    assert!(!MODEL_VERSION.is_empty(), "Model version should be set");
    assert!(
        MODEL_VERSION.contains('.'),
        "Model version should be in semver format"
    );
}

/// A short text is never a clear call, whatever its score.
#[test]
fn test_short_text_is_a_close_call() {
    let result = common::detector().analyze("A short note.").unwrap();
    assert!(result.warnings().short_text);
    assert_eq!(result.strength(), is_it_slop::Strength::Close);
}

/// Test chunking behavior with boundary cases
#[test]
fn test_chunking_boundaries() {
    // Contiguous 256-token chunks with no overlap.
    let boundary_text = "word ".repeat(256);
    let predictor = common::detector();
    let result = predictor.analyze(&boundary_text);

    assert!(result.is_ok(), "Boundary text should be handled");
    let prediction = result.unwrap();

    // Should produce at least one chunk
    assert_ne!(prediction.chunk_count(), 0);
}

/// Test empty text handling
#[test]
fn test_predict_empty_text() {
    let predictor = common::detector();
    let err = predictor
        .analyze("")
        .expect_err("empty text must return EmptyInput");
    assert!(
        matches!(err, is_it_slop::Error::EmptyInput),
        "unexpected error: {err}"
    );
}

/// Test mixed-length batch processing
#[test]
fn test_predict_batch_mixed_lengths() {
    let long_text = "Long text ".repeat(100);
    let texts = vec![
        "Short",
        "Medium length text here with more words",
        long_text.as_str(),
    ];
    let predictor = common::detector();

    let result = predictor.analyze_batch(&texts);

    assert!(result.is_ok(), "Mixed-length batch should succeed");
    let predictions = result.unwrap();

    assert_eq!(predictions.len(), 3, "Should predict all three texts");

    // Verify chunk counts vary with text length
    let short_chunks = predictions[0].chunk_count();
    let long_chunks = predictions[2].chunk_count();

    // Long text should have more chunks than short text
    assert!(
        long_chunks >= short_chunks,
        "Longer text should have at least as many chunks"
    );
}

/// Test custom threshold
#[test]
fn test_custom_threshold() {
    let text = "Test custom threshold.";

    // Create predictors with different thresholds
    let predictor_low = common::detector().with_threshold(Threshold::new(0.1));
    let predictor_high = common::detector().with_threshold(Threshold::new(0.9));

    let class_low = predictor_low.classify(text).unwrap();
    let class_high = predictor_high.classify(text).unwrap();

    // Both should return valid classifications
    assert!(matches!(
        class_low,
        Classification::Human | Classification::Ai
    ));
    assert!(matches!(
        class_high,
        Classification::Human | Classification::Ai
    ));
}

/// Test batch classification
#[test]
fn test_batch_classification() {
    let texts = vec!["Text 1", "Text 2", "Text 3"];
    let predictor = common::detector();

    let results = predictor.analyze_batch(&texts);

    assert!(results.is_ok(), "Batch classification should succeed");
    let classifications: Vec<Classification> = results
        .unwrap()
        .iter()
        .map(is_it_slop::Analysis::classification)
        .collect();

    assert_eq!(classifications.len(), 3);
    for classification in classifications {
        assert!(matches!(
            classification,
            Classification::Human
                | Classification::Ai
                | Classification::Mixed
                | Classification::Uncertain
        ));
    }
}

/// A forced 16-document forward pass reproduces the default routing on every accelerated backend.
#[cfg(accelerated)]
#[test]
fn accelerated_strategy_16_matches_default() {
    use is_it_slop::tuning::{Concurrency, Strategy};

    #[derive(serde::Deserialize)]
    struct Record {
        text: String,
    }

    let docs: Vec<String> = include_str!("../benches/corpus.jsonl")
        .lines()
        .map(|line| {
            serde_json::from_str::<Record>(line)
                .expect("corpus record")
                .text
        })
        .collect();
    let expected: Vec<f32> = common::detector()
        .with_cpu_fallback(is_it_slop::CpuFallback::Disabled)
        .with_backend(common::concrete_backend())
        .expect("the backend under test")
        .analyze_each(&docs)
        .into_iter()
        .map(|result| result.expect("default scores the corpus").ai_probability())
        .collect();
    let forced = common::detector()
        .with_cpu_fallback(is_it_slop::CpuFallback::Disabled)
        .with_backend(common::concrete_backend())
        .expect("the backend under test")
        .with_strategy(Strategy::new(
            std::num::NonZeroUsize::new(16).unwrap(),
            Concurrency::Sequential,
        ));
    let got: Vec<f32> = forced
        .analyze_each(&docs)
        .into_iter()
        .map(|result| {
            result
                .expect("16-doc passes score the corpus")
                .ai_probability()
        })
        .collect();
    assert_eq!(got.len(), expected.len());
    for (i, (want, got)) in expected.iter().zip(&got).enumerate() {
        assert!(
            (want - got).abs() < 1e-3,
            "document {i}: default {want}, 16-doc pass {got}"
        );
    }
}

/// A large automatic call prepares the device and scores there, matching the named device and
/// keeping every result in input order. Run first in its own process, the device starts cold.
#[cfg(accelerated)]
#[test]
fn a_large_automatic_call_matches_the_named_device() {
    #[derive(serde::Deserialize)]
    struct Record {
        text: String,
    }

    let corpus: Vec<String> = include_str!("../benches/corpus.jsonl")
        .lines()
        .map(|line| {
            serde_json::from_str::<Record>(line)
                .expect("corpus record")
                .text
        })
        .collect();
    let docs: Vec<&String> = corpus.iter().cycle().take(corpus.len() * 4).collect();
    let scores = |detector: &is_it_slop::Detector| -> Vec<f32> {
        detector
            .analyze_each(&docs)
            .into_iter()
            .map(|result| result.expect("every document scores").ai_probability())
            .collect()
    };
    let primary = is_it_slop::available_backends()[0];
    let tol = match primary {
        is_it_slop::Backend::Wgpu | is_it_slop::Backend::Vulkan | is_it_slop::Backend::Metal => {
            5e-3
        }
        _ => 1e-3,
    };
    let automatic = scores(&is_it_slop::Detector::new());
    let on_device = scores(
        &is_it_slop::Detector::new()
            .with_backend(primary)
            .expect("the preferred backend"),
    );
    assert_eq!(automatic.len(), docs.len());
    for (i, (want, got)) in on_device.iter().zip(&automatic).enumerate() {
        assert!(
            (want - got).abs() < tol,
            "document {i}: named device {want}, automatic {got}"
        );
    }
}
