//! One forward pass over a group of encoded documents.

use burn::tensor::{DataError, Device, Int, Tensor, TensorReadError};
use is_it_slop_model::ConvLex;

#[cfg(accelerated)]
use crate::model::flex_model;
use crate::{
    backend::Backend,
    buckets::BUCKETS,
    calibration::RawScores,
    model::{ENCODER, model_for},
};

/// Score a group of documents in one forward pass on `backend` and its `device`.
///
/// Each document is its chunk ids, row-major `[chunks, chunk_size]`, already capped. The group
/// is padded to its longest member with pad-id chunks, which the model masks out of every
/// pooling step, so a document's result does not depend on what it was grouped with.
///
/// An accelerated backend whose device fails (no memory left, a lost device) warns once, and from
/// then on scores every group on the Flex model without trying the device again.
pub(crate) fn run_for(backend: Backend, device: &Device, docs: &[&[u16]]) -> Vec<RawScores> {
    #[cfg(accelerated)]
    if backend.is_accelerated() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static DEVICE_FAILED: AtomicBool = AtomicBool::new(false);

        if DEVICE_FAILED.load(Ordering::Relaxed) {
            return run_group_on_cpu(docs);
        }
        return match run_with(model_for(backend), device, docs) {
            Ok(scores) => scores,
            Err(failure) => {
                if !DEVICE_FAILED.swap(true, Ordering::Relaxed) {
                    let message = failure.to_string();
                    let first_line = message.lines().next().unwrap_or_default();
                    tracing::warn!(
                        "the {} device failed ({first_line}); scoring on the CPU from now on",
                        backend.name(),
                    );
                    tracing::debug!("device failure: {failure}");
                }
                run_group_on_cpu(docs)
            }
        };
    }

    run_with(model_for(backend), device, docs)
        .unwrap_or_else(|failure| panic!("the {} backend failed: {failure}", backend.name()))
}

/// A group meant for the device, scored on Flex the way the CPU policy would: one document per
/// pass, passes on rayon's pool. Batched CPU passes pad and run several times slower.
#[cfg(accelerated)]
fn run_group_on_cpu(docs: &[&[u16]]) -> Vec<RawScores> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        docs.par_iter()
            .flat_map_iter(|doc| run_on_cpu(&[doc]))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    docs.iter().flat_map(|doc| run_on_cpu(&[doc])).collect()
}

#[cfg(accelerated)]
fn run_on_cpu(docs: &[&[u16]]) -> Vec<RawScores> {
    let device = crate::model::device_for(Backend::Flex);
    run_with(flex_model(), &device, docs)
        .unwrap_or_else(|failure| panic!("the flex backend failed: {failure}"))
}

/// Errors returned while reading the model's output tensors back to the host.
#[derive(Debug, thiserror::Error)]
enum ForwardError {
    /// Reading a tensor from the device failed.
    #[error("reading {what} {dims:?}: {source}")]
    Read {
        what: &'static str,
        dims: Vec<usize>,
        #[source]
        source: Box<TensorReadError>,
    },
    /// Converting the readback tensor to floats failed.
    #[error("decoding {what} {dims:?}: {source}")]
    Decode {
        what: &'static str,
        dims: Vec<usize>,
        #[source]
        source: Box<DataError>,
    },
}

/// Read a tensor back to the host, reporting a device failure instead of panicking.
fn read<const D: usize>(tensor: Tensor<D>, what: &'static str) -> Result<Vec<f32>, ForwardError> {
    let dims = tensor.dims().to_vec();
    let data = tensor
        .try_into_data_as::<f32>()
        .map_err(|source| ForwardError::Read {
            what,
            dims: dims.clone(),
            source: Box::new(source),
        })?;
    data.try_into_vec::<f32>()
        .map_err(|source| ForwardError::Decode {
            what,
            dims,
            source: Box::new(source),
        })
}

fn run_with(
    model: &ConvLex,
    device: &Device,
    docs: &[&[u16]],
) -> Result<Vec<RawScores>, ForwardError> {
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

    let doc_logits = read(output.doc_logits, "document logits")?;
    let syn_logits = read(output.syn_logits, "syntactic logits")?;
    let lex_logits = read(output.lex_logits, "lexical logits")?;
    let [_, _, n_buckets] = output.chunk_bucket_logits.dims();
    debug_assert_eq!(
        n_buckets, 15,
        "ConvLexV2 emits 15 ordered AI-fraction buckets"
    );
    let chunk_bucket_logits = read(output.chunk_bucket_logits, "chunk bucket logits")?;
    let chunk_mixed_logits = read(output.chunk_mixed_logits, "chunk mixed logits")?;
    let token_logits = read(output.pos_logits, "token logits")?;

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

    Ok(doc_logits
        .iter()
        .zip(docs)
        .enumerate()
        .map(|(row, (&doc_logit, doc))| {
            let real_chunks = (doc.len() / chunk_size).max(1);
            let chunk_start = row * max_chunks;
            let bucket_slice =
                &chunk_bucket_logits[chunk_start * 15..(chunk_start + real_chunks) * 15];
            let buckets: Vec<[f32; BUCKETS]> = bucket_slice.as_chunks::<BUCKETS>().0.to_vec();
            let mixed = chunk_mixed_logits[chunk_start..chunk_start + real_chunks].to_vec();

            // Padding only fills the end of the last chunk, so the real tokens are a prefix.
            let real_tokens = doc.iter().filter(|&&id| id != pad).count();
            let first_token = row * max_chunks * chunk_size;
            let tok_slice = &token_logits[first_token * 3..(first_token + real_tokens) * 3];
            let tokens: Vec<[f32; 3]> = tok_slice.as_chunks::<3>().0.to_vec();

            RawScores {
                doc_logit,
                syn_logit: syn_logits[row],
                lex_logit: lex_logits[row],
                chunk_bucket_logits: buckets,
                chunk_mixed_logits: mixed,
                token_logits: tokens,
            }
        })
        .collect())
}
