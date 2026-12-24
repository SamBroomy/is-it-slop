//! `ConvLex` must reproduce the `PyTorch` reference's outputs from the same weights.
//!
//! The committed fixtures are small random-weight models (see `training parity tiny`), run on
//! padded batches that exercise every masking path. The ignored test does the same with the
//! trained checkpoint and real holdout documents.

#![expect(clippy::unwrap_used, reason = "helpers in a test file fail loudly")]

use std::{fs, path::PathBuf};

use burn::tensor::{Device, FloatDType, Int, Tensor};
use half::f16;
use is_it_slop_model::{ConvLex, ConvLexConfig, ConvLexLoadError, ConvLexOutput};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

/// Largest allowed absolute difference in any logit.
const TOLERANCE: f32 = 1e-4;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// A float32 tensor from a safetensors file: its shape and values.
fn floats(tensors: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<f32>) {
    let view = tensors.tensor(name).unwrap();
    assert_eq!(view.dtype(), Dtype::F32, "{name}");
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    (view.shape().to_vec(), values)
}

fn ints(tensors: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<i64>) {
    let view = tensors.tensor(name).unwrap();
    assert_eq!(view.dtype(), Dtype::I32, "{name}");
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i64::from(i32::from_le_bytes(*b)))
        .collect();
    (view.shape().to_vec(), values)
}

fn to_vec(tensor: Tensor<1>) -> Vec<f32> {
    tensor.into_data().try_to_vec().unwrap()
}

fn max_abs_diff(got: &[f32], want: &[f32], what: &str) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}: length");
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max)
}

/// Run `model` on the parity file's ids and assert every output matches `PyTorch`'s.
fn assert_matches_pytorch(model: &ConvLex, parity: &[u8], device: &Device, what: &str) -> f32 {
    let parity = SafeTensors::deserialize(parity).unwrap();
    let (shape, ids) = ints(&parity, "ids");
    let ids =
        Tensor::<1, Int>::from_ints(ids.as_slice(), device).reshape([shape[0], shape[1], shape[2]]);
    let ConvLexOutput {
        doc_logits,
        syn_logits,
        lex_logits,
        chunk_bucket_logits,
        chunk_mixed_logits,
        chunk_mask,
        pos_logits,
        ..
    } = model.forward(ids);
    let syn_v = to_vec(syn_logits);
    let lex_v = to_vec(lex_logits);
    let doc_v = to_vec(doc_logits.clone());
    for ((&s, &l), &d) in syn_v.iter().zip(&lex_v).zip(&doc_v) {
        assert!(
            (f32::midpoint(s, l) - d).abs() < 1e-5,
            "doc_logits = 0.5*(syn+lex)"
        );
    }

    let (_, want_doc) = floats(&parity, "doc_logits");
    let (_, want_buckets) = floats(&parity, "chunk_bucket_logits");
    let (_, want_mixed) = floats(&parity, "chunk_mixed_logits");
    let (_, want_mask) = ints(&parity, "chunk_mask");

    let doc = max_abs_diff(&to_vec(doc_logits), &want_doc, "doc logits");
    let buckets = max_abs_diff(
        &to_vec(chunk_bucket_logits.flatten(0, 2)),
        &want_buckets,
        "chunk bucket logits",
    );
    let mixed = max_abs_diff(
        &to_vec(chunk_mixed_logits.flatten(0, 1)),
        &want_mixed,
        "chunk mixed logits",
    );
    let mask: Vec<i64> = chunk_mask
        .into_data()
        .try_to_vec::<bool>()
        .unwrap()
        .into_iter()
        .map(i64::from)
        .collect();
    assert_eq!(mask, want_mask, "{what}: chunk mask");

    let (_, want_pos) = floats(&parity, "pos_logits");
    let pos = max_abs_diff(&to_vec(pos_logits.flatten(0, 3)), &want_pos, "pos logits");
    let worst = doc.max(buckets).max(mixed).max(pos);
    println!(
        "{what}: max |burn - pytorch| = {worst:e} (doc {doc:e}, buckets {buckets:e}, mixed {mixed:e}, pos {pos:e})"
    );
    assert!(worst < TOLERANCE, "{what}: max difference {worst}");
    worst
}

fn small_config() -> ConvLexConfig {
    ConvLexConfig::new()
        .with_n_embeddings(41)
        .with_embed_dim(8)
        .with_trunk_dim(16)
        .with_hidden(32)
}

fn load_small(config: &ConvLexConfig, name: &str) -> (ConvLex, Vec<u8>) {
    let device = Device::flex();
    let weights = fs::read(fixtures().join(format!("{name}.weights.safetensors"))).unwrap();
    let parity = fs::read(fixtures().join(format!("{name}.parity.safetensors"))).unwrap();
    let model = config
        .load_pytorch(&weights, &device, FloatDType::F32)
        .unwrap();
    (model, parity)
}

#[test]
fn matches_pytorch() {
    let (model, parity) = load_small(&small_config(), "conv_lex");
    assert_matches_pytorch(&model, &parity, &Device::flex(), "tiny");
}

/// The same weights stored as f16, as the shipped model is.
fn as_f16(weights: &[u8]) -> Vec<u8> {
    let tensors = SafeTensors::deserialize(weights).unwrap();
    let converted: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, view)| {
            assert_eq!(view.dtype(), Dtype::F32, "{name}");
            let bytes = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|b| f16::from_f32(f32::from_le_bytes(*b)).to_le_bytes())
                .collect();
            (name.to_owned(), view.shape().to_vec(), bytes)
        })
        .collect();
    let views = converted.iter().map(|(name, shape, bytes)| {
        (
            name.as_str(),
            TensorView::new(Dtype::F16, shape.clone(), bytes).unwrap(),
        )
    });
    safetensors::serialize(views, None).unwrap()
}

#[test]
fn half_precision_weights_load_and_stay_close() {
    let config = small_config();
    let (full, parity) = load_small(&config, "conv_lex");
    let weights = fs::read(fixtures().join("conv_lex.weights.safetensors")).unwrap();
    let half = config
        .load_pytorch(&as_f16(&weights), &Device::flex(), FloatDType::F32)
        .unwrap();

    let ids = {
        let parity = SafeTensors::deserialize(&parity).unwrap();
        let (shape, ids) = ints(&parity, "ids");
        Tensor::<1, Int>::from_ints(ids.as_slice(), &Device::flex())
            .reshape([shape[0], shape[1], shape[2]])
    };
    let want = to_vec(full.forward(ids.clone()).doc_logits);
    let got = to_vec(half.forward(ids).doc_logits);
    let worst = max_abs_diff(&got, &want, "doc logits");
    assert!(worst < 0.05, "f16 weights move a logit by {worst}");
}

#[test]
fn f16_compute_stays_close_to_f32() {
    let config = small_config();
    let (full, parity) = load_small(&config, "conv_lex");
    let weights = fs::read(fixtures().join("conv_lex.weights.safetensors")).unwrap();
    let half = config
        .load_pytorch(&weights, &Device::flex(), FloatDType::F16)
        .unwrap();

    let ids = {
        let parity = SafeTensors::deserialize(&parity).unwrap();
        let (shape, ids) = ints(&parity, "ids");
        Tensor::<1, Int>::from_ints(ids.as_slice(), &Device::flex())
            .reshape([shape[0], shape[1], shape[2]])
    };
    let want = full.forward(ids.clone());
    let got = half.forward(ids);

    let as_f32 = |t: Tensor<1>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let doc = max_abs_diff(&as_f32(got.doc_logits), &to_vec(want.doc_logits), "doc");
    let buckets = max_abs_diff(
        &as_f32(got.chunk_bucket_logits.flatten(0, 2)),
        &to_vec(want.chunk_bucket_logits.flatten(0, 2)),
        "buckets",
    );
    let mixed = max_abs_diff(
        &as_f32(got.chunk_mixed_logits.flatten(0, 1)),
        &to_vec(want.chunk_mixed_logits.flatten(0, 1)),
        "mixed",
    );
    let pos = max_abs_diff(
        &as_f32(got.pos_logits.flatten(0, 3)),
        &to_vec(want.pos_logits.flatten(0, 3)),
        "pos",
    );
    let worst = doc.max(buckets).max(mixed).max(pos);
    assert!(worst < 0.05, "f16 compute drifted by {worst}");
}

#[test]
fn weights_of_the_wrong_shape_are_refused() {
    let weights = fs::read(fixtures().join("conv_lex.weights.safetensors")).unwrap();
    let wider = small_config().with_hidden(64);
    let error = wider
        .load_pytorch(&weights, &Device::flex(), FloatDType::F32)
        .unwrap_err();
    assert!(
        matches!(&error, ConvLexLoadError::ShapeMismatch { expected, found, .. } if expected != found),
        "{error}"
    );
}

#[test]
fn bytes_that_are_not_safetensors_keep_their_cause() {
    let error = small_config()
        .load_pytorch(b"not safetensors", &Device::flex(), FloatDType::F32)
        .unwrap_err();
    assert!(matches!(error, ConvLexLoadError::Unreadable(_)), "{error}");
    assert!(
        std::error::Error::source(&error).is_some(),
        "the store's error is the source"
    );
}

/// A trained checkpoint on 32 real holdout documents. Generate the inputs with `training parity
/// real` (see `python/training`), then:
///
/// ```sh
/// IS_IT_SLOP_PARITY_DIR=/tmp/conv_lex_parity cargo test -p is-it-slop-model --release -- --ignored
/// ```
#[test]
#[ignore = "needs a trained checkpoint exported by `training parity real` (python/training)"]
fn matches_pytorch_on_real_holdout_documents() {
    let dir =
        PathBuf::from(std::env::var("IS_IT_SLOP_PARITY_DIR").expect("set IS_IT_SLOP_PARITY_DIR"));
    let device = Device::flex();
    let weights = fs::read(dir.join("conv_lex_real.weights.safetensors")).unwrap();
    let parity = fs::read(dir.join("conv_lex_real.parity.safetensors")).unwrap();
    let config: ConvLexConfig =
        serde_json::from_str(&fs::read_to_string(dir.join("conv_lex_real.config.json")).unwrap())
            .unwrap();
    let model = config
        .load_pytorch(&weights, &device, FloatDType::F32)
        .unwrap();
    assert_matches_pytorch(&model, &parity, &device, "real holdout");
}
