//! One forward pass over a group of encoded documents.

#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::{
    cell::RefCell,
    collections::HashSet,
    rc::Rc,
    sync::{Mutex, PoisonError},
};

use burn::tensor::{DataError, Device, Int, Tensor, TensorData, TensorReadError, Transaction};
#[cfg(any(feature = "cuda", feature = "rocm"))]
use burn::tensor::{Graph, capture};
use is_it_slop_model::{ConvLex, ConvLexOutput};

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
            || run_for_model(backend, model_for(backend), device, docs),
            || run_group_on_cpu(docs),
        );
    }

    run_for_model(backend, model_for(backend), device, docs).map_err(|failure| failure.on(backend))
}

/// Load the model's kernels for the default pass shape on `backend` without reading any real input.
///
/// Compiles only the full-chunk (256-token) bucket so cold start does not pay multiple shape
/// compiles; shorter single-chunk buckets (`32, 64, 128`) compile lazily on first use.
#[cfg(accelerated)]
pub(crate) fn prewarm(
    backend: Backend,
    device: &Device,
    model: &ConvLex,
) -> Result<(), ForwardError> {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    let _device_guard = matches!(backend, Backend::Cuda | Backend::Rocm).then(|| {
        GRAPH_DEVICE_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    });
    let batch = super::Strategy::for_backend(backend)
        .docs_per_forward()
        .get();
    let chunk = vec![0_u16; ENCODER.chunk_size()];
    let docs: Vec<&[u16]> = std::iter::repeat_n(chunk.as_slice(), batch).collect();
    run_eager(model, device, &docs).map(|_| ())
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
    run_eager(flex_model(), &Device::flex(), docs).map_err(|failure| failure.on(Backend::Flex))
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
    /// Converting a readback tensor to floats failed.
    #[error("decoding {what} {dims:?}: {source}")]
    Decode {
        what: &'static str,
        dims: Vec<usize>,
        #[source]
        source: Box<DataError>,
    },
    /// Replaying a captured hardware graph failed.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[error("replaying hardware graph {dims:?}: {message}")]
    Replay { dims: Vec<usize>, message: String },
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

/// Convert one `TensorData` returned by a readback transaction to `Vec<f32>`.
fn decode_f32(data: TensorData, what: &'static str) -> Result<Vec<f32>, ForwardError> {
    let dims = data.shape().to_vec();
    data.convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|source| ForwardError::Decode {
            what,
            dims,
            source: Box::new(source),
        })
}

/// Effective token length per chunk for a pass.
///
/// When every document in the group fits in one chunk (`max_chunks == 1`), trailing padding past
/// the longest document's last real token has no effect on any layer once one pad token is kept so
/// the lexical branch's boundary pair `(real_len - 1, real_len)` matches the full chunk. On Flex,
/// trim to the exact needed length; on accelerators, bucket to powers of two (`32, 64, 128, 256`)
/// so kernels are compiled at most once per bucket instead of once per exact length.
fn effective_chunk_len(
    docs: &[&[u16]],
    max_chunks: usize,
    chunk_size: usize,
    pad: u16,
    device: &Device,
) -> usize {
    if max_chunks > 1 {
        return chunk_size;
    }
    let max_real = docs
        .iter()
        .map(|doc| doc.iter().rposition(|&id| id != pad).map_or(0, |i| i + 1))
        .max()
        .unwrap_or(0);
    let exact = (max_real + 1).clamp(2, chunk_size);
    if *device == Device::flex() {
        exact
    } else {
        exact.max(32).next_power_of_two().min(chunk_size)
    }
}

/// Dimensions of one forward pass (`[batch, chunks, len]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PassShape {
    batch: usize,
    chunks: usize,
    len: usize,
}

impl PassShape {
    const fn dims(self) -> [usize; 3] {
        [self.batch, self.chunks, self.len]
    }

    const fn tokens(self) -> usize {
        self.batch * self.chunks * self.len
    }
}

/// Token IDs packed row-major for one forward pass.
struct PackedPass {
    ids: Vec<i32>,
    shape: PassShape,
}

fn pack_ids(docs: &[&[u16]], device: &Device) -> PackedPass {
    let chunk_size = ENCODER.chunk_size();
    let pad = ENCODER.pad_id();
    let batch = docs.len();
    let chunks = docs
        .iter()
        .map(|doc| doc.len() / chunk_size)
        .max()
        .expect("a group has at least one document");
    let len = effective_chunk_len(docs, chunks, chunk_size, pad, device);
    let shape = PassShape { batch, chunks, len };

    let mut ids = vec![i32::from(pad); shape.tokens()];
    for (row, doc) in docs.iter().enumerate() {
        debug_assert_eq!(
            doc.len() % chunk_size,
            0,
            "a document's ids are whole chunks"
        );
        let start = row * chunks * len;
        let copy_len = doc.len().min(chunks * len);
        for (slot, &id) in ids[start..start + copy_len]
            .iter_mut()
            .zip(&doc[..copy_len])
        {
            *slot = i32::from(id);
        }
    }
    PackedPass { ids, shape }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
type GraphKey = (Backend, PassShape);

#[cfg(any(feature = "cuda", feature = "rocm"))]
type ForwardClosure = Box<dyn FnMut() -> ConvLexOutput>;

#[cfg(any(feature = "cuda", feature = "rocm"))]
struct CapturedGraph {
    key: GraphKey,
    ids_buf: Rc<RefCell<Tensor<3, Int>>>,
    graph: Graph<ConvLexOutput, ForwardClosure>,
}

/// Per-thread cache of captured hardware graphs (CUDA/HIP) keyed by `(backend, shape)`.
///
/// Storing graphs thread-locally keeps `ids_buf` on the exact `burn-fusion` `StreamId` that
/// captured it, so `Tensor::inplace(slice_assign)` writes the captured device buffer in place
/// instead of triggering a cross-stream shared-view copy. Capturing on the second call for a shape
/// keeps one-off calls free of warmup cost, and capping to launch-bound shapes (`<= 4096` tokens)
/// keeps pinned pool memory small and avoids eviction thrashing on compute-bound batches.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Default)]
struct GraphCache {
    seen_once: HashSet<GraphKey>,
    failed: HashSet<GraphKey>,
    entries: Vec<CapturedGraph>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl Drop for GraphCache {
    fn drop(&mut self) {
        if !self.entries.is_empty() {
            // Destroying a CUDA graph syncs the stream; hold the device lock so thread-exit TLS
            // teardown cannot race an in-progress global capture on another thread.
            let _device_guard = GRAPH_DEVICE_LOCK
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.entries.clear();
        }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
const MAX_CACHED_GRAPHS: usize = 16;
#[cfg(any(feature = "cuda", feature = "rocm"))]
const MAX_GRAPH_TOKENS: usize = 4_096;

/// Serializes CUDA/HIP forward passes across threads so `CU_STREAM_CAPTURE_MODE_GLOBAL` is never
/// aborted by a concurrent allocation or sync from another thread.
#[cfg(any(feature = "cuda", feature = "rocm"))]
static GRAPH_DEVICE_LOCK: Mutex<()> = Mutex::new(());

#[cfg(any(feature = "cuda", feature = "rocm"))]
thread_local! {
    static GRAPH_CACHE: RefCell<GraphCache> = RefCell::new(GraphCache::default());
}

/// Replay `graph` and convert any internal `burn::tensor::Graph::replay` panic into a
/// [`ForwardError::Replay`] so callers can fall back to CPU cleanly.
///
/// # Safety
///
/// Same contract as [`Graph::replay`]: all buffers read or written by the captured closure must
/// remain alive, unshared concurrently, and refreshed/read on the capture stream.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[expect(
    clippy::disallowed_methods,
    reason = "burn 0.22's Graph::replay panics on device errors instead of returning Result"
)]
unsafe fn replay_graph(
    graph: &mut Graph<ConvLexOutput, ForwardClosure>,
    shape: PassShape,
) -> Result<&ConvLexOutput, ForwardError> {
    // SAFETY: forwarded verbatim from `replay_graph`'s safety contract; `AssertUnwindSafe` is safe
    // because any caught panic evicts this graph before the cache returns.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        let _ = graph.replay();
    }));
    match result {
        Ok(()) => Ok(graph.output()),
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "hardware graph replay panicked".to_owned());
            Err(ForwardError::Replay {
                dims: shape.dims().to_vec(),
                message,
            })
        }
    }
}

fn run_for_model(
    backend: Backend,
    model: &'static ConvLex,
    device: &Device,
    docs: &[&[u16]],
) -> Result<Vec<RawScores>, ForwardError> {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    if matches!(backend, Backend::Cuda | Backend::Rocm) {
        return run_with_graph(backend, model, device, docs);
    }
    let _ = backend;
    run_eager(model, device, docs)
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn run_with_graph(
    backend: Backend,
    model: &'static ConvLex,
    device: &Device,
    docs: &[&[u16]],
) -> Result<Vec<RawScores>, ForwardError> {
    let pass = pack_ids(docs, device);
    let shape = pass.shape;
    let key = (backend, shape);
    let _device_guard = GRAPH_DEVICE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    GRAPH_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();

        // Cache hit: verify the captured input buffer is still uniquely owned so `inplace` writes
        // in place instead of copying to a new buffer, then replay and read outputs before
        // releasing the device lock.
        if let Some(pos) = cache.entries.iter().position(|entry| entry.key == key) {
            let last = cache.entries.len() - 1;
            if pos != last {
                let entry = cache.entries.remove(pos);
                cache.entries.push(entry);
            }
            let can_refresh = cache
                .entries
                .last()
                .expect("non-empty cache")
                .ids_buf
                .borrow()
                .can_mut();
            if can_refresh {
                let fresh =
                    Tensor::<1, Int>::from_ints(pass.ids.as_slice(), device).reshape(shape.dims());
                {
                    let entry = cache.entries.last_mut().expect("non-empty cache");
                    entry.ids_buf.borrow_mut().inplace(|t| {
                        t.slice_assign([0..shape.batch, 0..shape.chunks, 0..shape.len], fresh)
                    });
                }
                let entry = cache.entries.last_mut().expect("non-empty cache");
                // SAFETY: `entry.ids_buf` and `entry.graph.output()` stay alive for the lifetime
                // of `entry`, `model` is `'static`, `GRAPH_DEVICE_LOCK` serializes all device work,
                // and `GRAPH_CACHE` is thread-local so refreshes and replays share the capture
                // stream.
                let replay_res = unsafe { replay_graph(&mut entry.graph, shape) };
                match replay_res {
                    Ok(output) => return read_outputs(output, docs, shape),
                    Err(error) => {
                        cache.entries.pop();
                        cache.failed.insert(key);
                        return Err(error);
                    }
                }
            }
            // Buffer became shared unexpectedly; evict and fall back to eager execution rather
            // than risking a stale replay.
            cache.entries.pop();
            cache.failed.insert(key);
        }

        // Compute-bound shape, previously failed capture, or first time seen: run eagerly.
        if shape.tokens() > MAX_GRAPH_TOKENS
            || cache.failed.contains(&key)
            || cache.seen_once.insert(key)
        {
            let tensor =
                Tensor::<1, Int>::from_ints(pass.ids.as_slice(), device).reshape(shape.dims());
            let output = model.forward(tensor);
            return read_outputs(&output, docs, shape);
        }

        // Second time seeing this launch-bound shape: capture a hardware graph.
        let ids_buf = Rc::new(RefCell::new(
            Tensor::<1, Int>::from_ints(pass.ids.as_slice(), device).reshape(shape.dims()),
        ));
        let ids_for_closure = Rc::clone(&ids_buf);
        let closure: ForwardClosure = Box::new(move || {
            let input = ids_for_closure.borrow().clone();
            model.forward(input)
        });
        let mut graph = capture(device, closure);
        if !graph.is_hardware() {
            // If CUDA/HIP started recording and `stop_capture` then refused the graph, the
            // recorded output buffers were never executed and carry the refusal error. Drop the
            // failed graph and run a fresh eager pass instead of reading those buffers.
            drop(graph);
            cache.failed.insert(key);
            let tensor =
                Tensor::<1, Int>::from_ints(pass.ids.as_slice(), device).reshape(shape.dims());
            let output = model.forward(tensor);
            return read_outputs(&output, docs, shape);
        }

        // The capture run records without executing, so replay once to populate `graph.output()`.
        // SAFETY: same invariants as above; `ids_buf` is still alive and holds `pass.ids`.
        let scores = match unsafe { replay_graph(&mut graph, shape) } {
            Ok(output) => read_outputs(output, docs, shape)?,
            Err(error) => {
                cache.failed.insert(key);
                return Err(error);
            }
        };
        if cache.entries.len() >= MAX_CACHED_GRAPHS {
            let evicted = cache.entries.remove(0);
            cache.seen_once.remove(&evicted.key);
        }
        cache.entries.push(CapturedGraph {
            key,
            ids_buf,
            graph,
        });
        Ok(scores)
    })
}

fn run_eager(
    model: &ConvLex,
    device: &Device,
    docs: &[&[u16]],
) -> Result<Vec<RawScores>, ForwardError> {
    let pass = pack_ids(docs, device);
    let ids = Tensor::<1, Int>::from_ints(pass.ids.as_slice(), device).reshape(pass.shape.dims());
    let output = model.forward(ids);
    read_outputs(&output, docs, pass.shape)
}

fn read_outputs(
    output: &ConvLexOutput,
    docs: &[&[u16]],
    shape: PassShape,
) -> Result<Vec<RawScores>, ForwardError> {
    let chunk_size = ENCODER.chunk_size();
    let pad = ENCODER.pad_id();
    let [_, _, n_buckets] = output.chunk_bucket_logits.dims();
    debug_assert_eq!(
        n_buckets, BUCKETS,
        "ConvLexV2 emits 15 ordered AI-fraction buckets"
    );

    // Read all output tensors in a single transaction so accelerators synchronize once per pass
    // instead of six times.
    let [
        doc_data,
        syn_data,
        lex_data,
        bucket_data,
        mixed_data,
        token_data,
    ]: [TensorData; 6] = Transaction::default()
        .register(output.doc_logits.clone())
        .register(output.syn_logits.clone())
        .register(output.lex_logits.clone())
        .register(output.chunk_bucket_logits.clone())
        .register(output.chunk_mixed_logits.clone())
        .register(output.pos_logits.clone())
        .try_execute()
        .map_err(|source| ForwardError::Read {
            what: "model outputs",
            dims: shape.dims().to_vec(),
            source: Box::new(TensorReadError::Execution(source)),
        })?
        .try_into()
        .expect("transaction returns one TensorData per registered tensor");

    let doc_logits = decode_f32(doc_data, "document logits")?;
    let syn_logits = decode_f32(syn_data, "structure logits")?;
    let lex_logits = decode_f32(lex_data, "word-choice logits")?;
    let chunk_bucket_logits = decode_f32(bucket_data, "chunk bucket logits")?;
    let chunk_mixed_logits = decode_f32(mixed_data, "chunk mixed logits")?;
    let token_logits = decode_f32(token_data, "token logits")?;

    // Each document's real chunks are a contiguous prefix of length `doc.len() / chunk_size`
    // (always at least 1 because empty-after-cleaning inputs get slot 0). Verify against the
    // model's mask in debug builds without paying for a bool->int readback in release.
    #[cfg(debug_assertions)]
    {
        let chunk_mask: Vec<bool> = output
            .chunk_mask
            .clone()
            .int()
            .try_into_data()
            .map_err(|source| ForwardError::Read {
                what: "chunk mask",
                dims: vec![shape.batch, shape.chunks],
                source: Box::new(TensorReadError::Execution(source)),
            })?
            .iter::<i64>()
            .map(|real| real != 0)
            .collect();
        for (row, doc) in docs.iter().enumerate() {
            let real_chunks = (doc.len() / chunk_size).max(1);
            let slots = row * shape.chunks..(row + 1) * shape.chunks;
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
            let chunk_start = row * shape.chunks;
            let bucket_slice =
                &chunk_bucket_logits[chunk_start * BUCKETS..(chunk_start + real_chunks) * BUCKETS];
            let buckets: Vec<[f32; BUCKETS]> = bucket_slice.as_chunks::<BUCKETS>().0.to_vec();
            let mixed = chunk_mixed_logits[chunk_start..chunk_start + real_chunks].to_vec();

            // Padding only fills the end of the last chunk, so the real tokens are a prefix.
            let real_tokens = doc.iter().filter(|&&id| id != pad).count();
            let first_token = row * shape.chunks * shape.len;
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
