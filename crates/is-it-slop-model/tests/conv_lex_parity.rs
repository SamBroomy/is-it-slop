//! `ConvLex` must reproduce the `PyTorch` reference's outputs from the same weights.
//!
//! The committed fixtures are small random-weight models (see `tests/parity/generate.py`), run on
//! padded batches that exercise every masking path. The ignored test does the same with the
//! trained checkpoint and real holdout documents.

#![expect(clippy::unwrap_used, reason = "helpers in a test file fail loudly")]

use std::{fs, path::PathBuf};

use burn::tensor::{Device, Int, Tensor};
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
        chunk_logits,
        chunk_mask,
        pos_logits,
    } = model.forward(ids);

    let (_, want_doc) = floats(&parity, "doc_logits");
    let (_, want_chunk) = floats(&parity, "chunk_logits");
    let (_, want_mask) = ints(&parity, "chunk_mask");

    let doc = max_abs_diff(&to_vec(doc_logits), &want_doc, "doc logits");
    let chunk = max_abs_diff(
        &to_vec(chunk_logits.flatten(0, 1)),
        &want_chunk,
        "chunk logits",
    );
    let mask: Vec<i64> = chunk_mask
        .into_data()
        .try_to_vec::<bool>()
        .unwrap()
        .into_iter()
        .map(i64::from)
        .collect();
    assert_eq!(mask, want_mask, "{what}: chunk mask");

    let mut worst = doc.max(chunk);
    if let Some(pos) = pos_logits {
        let (_, want_pos) = floats(&parity, "pos_logits");
        worst = worst.max(max_abs_diff(
            &to_vec(pos.flatten(0, 2)),
            &want_pos,
            "pos logits",
        ));
    } else {
        assert!(
            parity.tensor("pos_logits").is_err(),
            "{what}: unexpected pos_logits"
        );
    }
    println!("{what}: max |burn - pytorch| = {worst:e} (doc {doc:e})");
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
    let model = config.load_pytorch(&weights, &device).unwrap();
    (model, parity)
}

#[test]
fn matches_pytorch_without_a_position_head() {
    let (model, parity) = load_small(&small_config(), "conv_lex_plain");
    assert_matches_pytorch(&model, &parity, &Device::flex(), "plain");
}

#[test]
fn matches_pytorch_with_a_position_head() {
    let (model, parity) = load_small(&small_config().with_pos_head(true), "conv_lex_pos");
    assert_matches_pytorch(&model, &parity, &Device::flex(), "with pos head");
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
            (name.to_string(), view.shape().to_vec(), bytes)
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
    let config = small_config().with_pos_head(true);
    let (full, parity) = load_small(&config, "conv_lex_pos");
    let weights = fs::read(fixtures().join("conv_lex_pos.weights.safetensors")).unwrap();
    let half = config
        .load_pytorch(&as_f16(&weights), &Device::flex())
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
fn a_state_dict_without_the_position_head_does_not_fit_a_model_with_one() {
    let weights = fs::read(fixtures().join("conv_lex_plain.weights.safetensors")).unwrap();
    let error = small_config()
        .with_pos_head(true)
        .load_pytorch(&weights, &Device::flex())
        .unwrap_err();
    assert!(
        matches!(error, ConvLexLoadError::Missing(ref paths) if paths.iter().any(|p| p.starts_with("pos_"))),
        "{error}"
    );
}

#[test]
fn a_state_dict_with_the_position_head_does_not_fit_a_model_without_one() {
    let weights = fs::read(fixtures().join("conv_lex_pos.weights.safetensors")).unwrap();
    let error = small_config()
        .load_pytorch(&weights, &Device::flex())
        .unwrap_err();
    assert!(
        matches!(error, ConvLexLoadError::Unexpected(ref paths) if paths.iter().any(|p| p.starts_with("pos_"))),
        "{error}"
    );
}

#[test]
fn weights_of_the_wrong_shape_are_refused() {
    let weights = fs::read(fixtures().join("conv_lex_plain.weights.safetensors")).unwrap();
    let wider = small_config().with_hidden(64);
    let error = wider.load_pytorch(&weights, &Device::flex()).unwrap_err();
    assert!(
        matches!(&error, ConvLexLoadError::ShapeMismatch { expected, found, .. } if expected != found),
        "{error}"
    );
}

#[test]
fn bytes_that_are_not_safetensors_keep_their_cause() {
    let error = small_config()
        .load_pytorch(b"not safetensors", &Device::flex())
        .unwrap_err();
    assert!(matches!(error, ConvLexLoadError::Unreadable(_)), "{error}");
    assert!(
        std::error::Error::source(&error).is_some(),
        "the store's error is the source"
    );
}

/// Trained checkpoints on 32 real holdout documents. Generate the inputs with
/// `tests/parity/generate.py real` (add `--span` for a checkpoint with a position head), then:
///
/// ```sh
/// IS_IT_SLOP_PARITY_DIR=/tmp/conv_lex_parity cargo test -p is-it-slop-model --release -- --ignored
/// ```
///
/// Every fixture found in the directory is checked.
#[test]
#[ignore = "needs a trained checkpoint exported by tests/parity/generate.py real"]
fn matches_pytorch_on_real_holdout_documents() {
    let dir =
        PathBuf::from(std::env::var("IS_IT_SLOP_PARITY_DIR").expect("set IS_IT_SLOP_PARITY_DIR"));
    let device = Device::flex();
    let mut checked = 0;
    for (name, config) in [
        ("conv_lex_real", ConvLexConfig::new()),
        (
            "conv_lex_real_pos",
            ConvLexConfig::new().with_trunk_dim(160).with_pos_head(true),
        ),
    ] {
        let Ok(weights) = fs::read(dir.join(format!("{name}.weights.safetensors"))) else {
            continue;
        };
        let parity = fs::read(dir.join(format!("{name}.parity.safetensors"))).unwrap();
        let model = config.load_pytorch(&weights, &device).unwrap();
        assert_matches_pytorch(&model, &parity, &device, name);
        checked += 1;
    }
    assert!(checked > 0, "no real fixtures in {}", dir.display());
}
