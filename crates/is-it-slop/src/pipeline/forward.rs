//! One forward pass over a group of encoded documents.

use burn::tensor::{DataError, Device, Int, Tensor, TensorReadError};
use is_it_slop_model::ConvLex;

use crate::{
    CpuFallback, Error,
    backend::Backend,
    buckets::BUCKETS,
    calibration::RawScores,
    model::{ENCODER, model_for},
};
#[cfg(accelerated)]
use crate::{model::flex_model, pipeline::fallback};

/// Score a group of documents in one forward pass on `backend` and its `device`.
///
/// Each document is its chunk ids, row-major `[chunks, chunk_size]`, already capped. The group
/// is padded to its longest member with pad-id chunks, which the model masks out of every
/// pooling step, so a document's result does not depend on what it was grouped with.
///
/// With [`CpuFallback::Enabled`], an accelerated backend whose device fails (no memory left, a
/// lost device) scores the group on Flex, then retries the device after an exponential cooldown
/// (2 s doubling up to 5 min), one caller probing at a time. With [`CpuFallback::Disabled`], a
/// device failure is returned as [`Error::Device`].
#[cfg_attr(
    not(accelerated),
    expect(
        unused_variables,
        reason = "CPU fallback only applies to accelerated builds"
    )
)]
pub(crate) fn run_for(
    backend: Backend,
    device: &Device,
    docs: &[&[u16]],
    cpu_fallback: CpuFallback,
) -> Result<Vec<RawScores>, Error> {
    #[cfg(accelerated)]
    if backend.is_accelerated() && cpu_fallback == CpuFallback::Enabled {
        return fallback::run(
            backend,
            fallback::state(backend),
            fallback::monotonic_now,
            || run_with(model_for(backend), device, docs),
            || run_group_on_cpu(docs),
        );
    }

    run_with(model_for(backend), device, docs).map_err(|failure| failure.on(backend))
}

/// Load the model's kernels for the default pass shape on `backend` without reading any real input.
#[cfg(accelerated)]
pub(crate) fn prewarm(
    backend: Backend,
    device: &Device,
    model: &ConvLex,
) -> Result<(), ForwardError> {
    let batch = super::Strategy::for_backend(backend)
        .docs_per_forward()
        .get();
    let chunk = vec![0_u16; ENCODER.chunk_size()];
    let docs: Vec<&[u16]> = std::iter::repeat_n(chunk.as_slice(), batch).collect();
    run_with(model, device, &docs).map(|_| ())
}

/// Fallback report for `backend`, or `None` when it is Flex or has never failed.
#[cfg(accelerated)]
pub(crate) fn fallback_report(backend: Backend) -> Option<crate::FallbackReport> {
    if !backend.is_accelerated() {
        return None;
    }
    fallback::state(backend).report(backend, fallback::monotonic_now())
}

/// A group meant for the device, scored on Flex the way the CPU policy would: one document per
/// pass, passes on rayon's pool. Batched CPU passes pad and run several times slower.
#[cfg(accelerated)]
fn run_group_on_cpu(docs: &[&[u16]]) -> Result<Vec<RawScores>, Error> {
    #[cfg(feature = "parallel")]
    let groups: Vec<Result<Vec<RawScores>, Error>> = {
        use rayon::prelude::*;
        docs.par_iter().map(|doc| run_on_cpu(&[doc])).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let groups: Vec<Result<Vec<RawScores>, Error>> =
        docs.iter().map(|doc| run_on_cpu(&[doc])).collect();
    let mut scores = Vec::with_capacity(docs.len());
    for group in groups {
        scores.extend(group?);
    }
    Ok(scores)
}

#[cfg(accelerated)]
fn run_on_cpu(docs: &[&[u16]]) -> Result<Vec<RawScores>, Error> {
    run_with(flex_model(), &Device::flex(), docs).map_err(|failure| failure.on(Backend::Flex))
}

/// Errors returned while reading the model's output tensors back to the host.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ForwardError {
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

impl ForwardError {
    /// The public error for this failure on `backend`.
    pub(crate) fn on(&self, backend: Backend) -> Error {
        Error::Device {
            backend,
            message: self.to_string(),
        }
    }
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
    let syn_logits = read(output.syn_logits, "structure logits")?;
    let lex_logits = read(output.lex_logits, "word-choice logits")?;
    let [_, _, n_buckets] = output.chunk_bucket_logits.dims();
    debug_assert_eq!(
        n_buckets, BUCKETS,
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
            .try_into_data()
            .map_err(|source| ForwardError::Read {
                what: "chunk mask",
                dims: vec![batch, max_chunks],
                source: Box::new(TensorReadError::Execution(source)),
            })?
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
                &chunk_bucket_logits[chunk_start * BUCKETS..(chunk_start + real_chunks) * BUCKETS];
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
