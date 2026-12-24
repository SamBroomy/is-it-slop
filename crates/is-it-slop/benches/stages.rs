//! Wall time per pipeline stage on Flex, one document at a time on the calling thread.
//!
//! Stages: cleaning (with offsets), BPE tokenization, `encode_text` (both, plus chunking and span
//! mapping), the model forward with readback, and post-processing (`analyze` minus `encode_text`
//! and the forward: CRF decoding, sentence snapping, calibration). Run with
//! `cargo bench -p is-it-slop --bench stages -- <corpus.jsonl> [docs]`; set `RAYON_NUM_THREADS`
//! to bound Flex's own kernel threads.

use std::{
    hint::black_box,
    path::{Path, PathBuf},
    time::Instant,
};

use burn::tensor::{Device, FloatDType, Int, Tensor};
use is_it_slop::{Backend, Detector};
#[cfg(feature = "parallel")]
use is_it_slop_model::ChunkEncoding;
use is_it_slop_model::pretrained;
use is_it_slop_preprocessing::{
    encoder::{DocumentEncoder, MAX_CHUNKS_PER_DOCUMENT},
    pre_processor::{TextCleaner, tokenize_one},
};

#[derive(serde::Deserialize)]
struct Record {
    text: String,
}

#[derive(Default)]
struct Totals {
    clean: f64,
    tokenize: f64,
    encode: f64,
    forward: f64,
    analyze: f64,
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/// Resolve a relative path from the workspace root: `cargo bench` runs from the crate directory.
fn resolve_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest.parent().and_then(Path::parent).unwrap_or(manifest);
    workspace.join(path)
}

fn main() {
    let args: Vec<String> = std::env::args()
        .filter(|arg| arg != "--bench")
        .skip(1)
        .collect();
    let Some(path) = args.first() else {
        eprintln!("usage: stages <corpus.jsonl> [docs]");
        return;
    };
    let count: usize = args
        .get(1)
        .map_or(64, |n| n.parse().expect("docs is a number"));
    let resolved = resolve_path(Path::new(path));
    let docs: Vec<String> = std::fs::read_to_string(&resolved)
        .unwrap_or_else(|err| panic!("reading corpus {}: {err}", resolved.display()))
        .lines()
        .filter(|line| !line.trim().is_empty())
        .take(count)
        .map(|line| {
            serde_json::from_str::<Record>(line)
                .expect("a JSONL record")
                .text
        })
        .collect();
    assert!(
        !docs.is_empty(),
        "corpus {} has no documents",
        resolved.display()
    );

    let encoder = DocumentEncoder::from_bundle(pretrained::ENCODER_CONFIG).expect("encoder");
    let cleaner = TextCleaner::inference();
    let device = Device::flex();
    let model = pretrained::load(&device, FloatDType::F32);
    let detector = Detector::new()
        .with_backend(Backend::Flex)
        .expect("Flex is always built");
    let chunk_size = encoder.chunk_size();
    let pad_u16 = encoder.pad_id();
    let pad = i32::from(pad_u16);

    let cleaned: Vec<String> = docs
        .iter()
        .map(|text| cleaner.clean(text).into_owned())
        .collect();
    // Match `pipeline::schedule` + `pipeline::forward` (chunk cap + single-chunk trailing-pad
    // trim) so `forward` measures the exact tensor shape `detector.analyze` executes.
    let grids: Vec<(Vec<i32>, [usize; 2])> = docs
        .iter()
        .map(|text| {
            let mut ids = encoder.encode_text(text).ids;
            ids.truncate(MAX_CHUNKS_PER_DOCUMENT * chunk_size);
            if ids.is_empty() {
                (vec![pad; 2], [1, 2])
            } else {
                let chunks = ids.len() / chunk_size;
                let len = if chunks == 1 {
                    let real = ids
                        .iter()
                        .rposition(|&id| id != pad_u16)
                        .map_or(0, |i| i + 1);
                    (real + 1).clamp(2, chunk_size)
                } else {
                    chunk_size
                };
                let trimmed = ids[..chunks * len]
                    .iter()
                    .map(|&id| i32::from(id))
                    .collect();
                (trimmed, [chunks, len])
            }
        })
        .collect();

    // Each stage runs over every document in a loop of its own, so a forward pass does not evict
    // the caches the small stages depend on.
    let stage = |work: &mut dyn FnMut(usize)| {
        let start = Instant::now();
        for doc in 0..docs.len() {
            work(doc);
        }
        ms(start)
    };
    let mut totals = Totals::default();
    for round in 0..2 {
        let clean = stage(&mut |doc| drop(black_box(cleaner.clean_with_offsets(&docs[doc]))));
        let tokenize = stage(&mut |doc| drop(black_box(tokenize_one(&cleaned[doc]))));
        let encode = stage(&mut |doc| drop(black_box(encoder.encode_text(&docs[doc]))));
        let forward = stage(&mut |doc| {
            let (ids, [chunks, len]) = &grids[doc];
            #[cfg(feature = "parallel")]
            let out = if *chunks > 1 && rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                let parts: Vec<ChunkEncoding> = ids
                    .par_chunks_exact(*len)
                    .map(|chunk| {
                        let tensor = Tensor::<1, Int>::from_ints(chunk, &device).reshape([1, *len]);
                        model.encode_chunks(tensor)
                    })
                    .collect();
                model.pool_flat(ChunkEncoding::cat(parts), &[*chunks])
            } else {
                model.forward_flat(
                    Tensor::<1, Int>::from_ints(ids.as_slice(), &device).reshape([*chunks, *len]),
                    &[*chunks],
                )
            };
            #[cfg(not(feature = "parallel"))]
            let out = model.forward_flat(
                Tensor::<1, Int>::from_ints(ids.as_slice(), &device).reshape([*chunks, *len]),
                &[*chunks],
            );
            black_box(out.doc_logits.into_data());
            black_box(out.syn_logits.into_data());
            black_box(out.lex_logits.into_data());
            black_box(out.pos_logits.into_data());
            black_box(out.chunk_bucket_logits.into_data());
            black_box(out.chunk_mixed_logits.into_data());
        });
        let analyze =
            stage(&mut |doc| drop(black_box(detector.analyze(&docs[doc]).expect("analysis"))));
        // The first round warms caches and lazily built state.
        if round == 1 {
            totals = Totals {
                clean,
                tokenize,
                encode,
                forward,
                analyze,
            };
        }
    }

    let n = docs.len() as f64;
    let post = totals.analyze - totals.encode - totals.forward;
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "all".to_owned());
    println!(
        "corpus={path} docs={} threads={threads} per-doc ms: clean={:.3} tokenize={:.3} encode={:.3} forward={:.3} post={:.3} analyze={:.3}",
        docs.len(),
        totals.clean / n,
        totals.tokenize / n,
        totals.encode / n,
        totals.forward / n,
        post / n,
        totals.analyze / n,
    );
}
