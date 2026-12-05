//! One forward pass over a group of encoded documents.

use burn::tensor::{Device, Int, Tensor, activation::sigmoid};
use is_it_slop_model::ConvLex;

use super::{TokenScores, UnifiedPrediction};
use crate::model::{CHUNK_TEMPERATURE, ENCODER, MODEL, device, document_temperature};

/// A function that scores one group of documents; see [`run`] for the contract.
pub(crate) type Forward = fn(&[&[u16]]) -> Vec<UnifiedPrediction>;

/// Score a group of documents in one forward pass on the primary backend.
///
/// Each document is its chunk ids, row-major `[chunks, chunk_size]`, already capped. The group
/// is padded to its longest member with pad-id chunks, which the model masks out of every
/// pooling step, so a document's result does not depend on what it was grouped with.
pub(crate) fn run(docs: &[&[u16]]) -> Vec<UnifiedPrediction> {
    run_with(&MODEL, &device(), docs)
}

/// [`run`] on the CPU backend's copy of the model.
#[cfg(accelerated)]
pub(crate) fn run_on_cpu(docs: &[&[u16]]) -> Vec<UnifiedPrediction> {
    run_with(&crate::model::CPU_MODEL, &crate::model::cpu_device(), docs)
}

fn run_with(model: &ConvLex, device: &Device, docs: &[&[u16]]) -> Vec<UnifiedPrediction> {
    let chunk_size = ENCODER.chunk_size();
    let pad = ENCODER.pad_id();
    let batch = docs.len();
    let max_chunks = docs
        .iter()
        .map(|doc| doc.len() / chunk_size)
        .max()
        .expect("a group has at least one document");

    let mut ids = vec![i64::from(pad); batch * max_chunks * chunk_size];
    for (row, doc) in docs.iter().enumerate() {
        debug_assert_eq!(
            doc.len() % chunk_size,
            0,
            "a document's ids are whole chunks"
        );
        let start = row * max_chunks * chunk_size;
        for (slot, &id) in ids[start..start + doc.len()].iter_mut().zip(*doc) {
            *slot = i64::from(id);
        }
    }
    let ids = Tensor::<1, Int>::from_ints(ids.as_slice(), device)
        .reshape([batch, max_chunks, chunk_size]);

    let output = model.forward(ids);

    let doc_logits: Vec<f32> = output
        .doc_logits
        .into_data()
        .try_to_vec()
        .expect("document logits");
    let chunk_probs: Vec<f32> = sigmoid(output.chunk_logits / f64::from(CHUNK_TEMPERATURE))
        .into_data()
        .try_to_vec()
        .expect("chunk probabilities");
    let token_logits: Vec<f32> = output
        .pos_logits
        .into_data()
        .try_to_vec()
        .expect("token logits");

    // Each document's real chunks are a contiguous prefix of length `doc.len() / chunk_size`
    // (always at least 1 because empty-after-cleaning inputs get slot 0). Verify against the
    // model's mask in debug builds without paying for a bool->int readback in release.
    #[cfg(debug_assertions)]
    {
        let chunk_mask: Vec<bool> = output
            .chunk_mask
            .int()
            .into_data()
            .iter::<i64>()
            .map(|real| real != 0)
            .collect();
        for (row, doc) in docs.iter().enumerate() {
            let real_chunks = (doc.len() / chunk_size).max(1);
            let slots = row * max_chunks..(row + 1) * max_chunks;
            for (k, &real) in chunk_mask[slots].iter().enumerate() {
                debug_assert_eq!(
                    real,
                    k < real_chunks,
                    "chunk_mask disagrees with encoded chunk count at doc {row} chunk {k}"
                );
            }
        }
    }

    doc_logits
        .iter()
        .zip(docs)
        .enumerate()
        .map(|(row, (&doc_logit, doc))| {
            let real_chunks = (doc.len() / chunk_size).max(1);
            let start = row * max_chunks;
            // Padding only fills the end of the last chunk, so the real tokens are a prefix.
            let real_tokens = doc.iter().filter(|&&id| id != pad).count();
            let doc_prob = 1.0 / (1.0 + (-doc_logit / document_temperature(real_tokens)).exp());
            let first_token = row * max_chunks * chunk_size;
            UnifiedPrediction::new(
                doc_prob,
                &chunk_probs[start..start + real_chunks],
                TokenScores::from_logits(&token_logits[first_token..first_token + real_tokens]),
            )
        })
        .collect()
}
