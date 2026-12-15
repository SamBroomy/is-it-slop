//! How a batch of documents is spread over forward passes and threads.
//!
//! The two knobs trade against each other differently per backend, which is why the defaults live
//! in the backend module (`cpu` or `accelerated`) and the bench sweeps both.

use is_it_slop_preprocessing::encoder::EncodedText;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{MAX_CHUNKS_PER_DOCUMENT, Scored};
use crate::{calibration::RawScores, model::ENCODER};

/// Token positions one forward pass may hold.
///
/// The widest activation is the per-token feature tensor: `[docs * chunks * 256, 5 * trunk]`,
/// about 5.6 KiB per position at the shipped model. 262,144 positions is about 1.5 GiB, below
/// wgpu's 2 GiB storage-buffer binding limit; a 16-document batch of 128-chunk documents
/// (32,768 positions each) asked for 3 GiB and failed on wgpu.
const MAX_TOKEN_POSITIONS_PER_PASS: usize = 262_144;

/// Whether forward passes run one after another or concurrently on rayon's pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Concurrency {
    /// One pass at a time.
    Sequential,
    /// Passes run on rayon's global pool.
    Concurrent,
}

/// `true` is `Concurrent`, for bindings that take a plain flag.
impl From<bool> for Concurrency {
    fn from(concurrent: bool) -> Self {
        if concurrent {
            Self::Concurrent
        } else {
            Self::Sequential
        }
    }
}

/// How many documents share a forward pass, and how those passes are scheduled.
///
/// Built with [`Strategy::new`], which enforces at least one document per pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Strategy {
    /// Documents per forward pass; a pass is padded to its longest document.
    pub docs_per_forward: usize,
    /// How the passes are scheduled.
    pub concurrency: Concurrency,
}

impl Strategy {
    /// One document per pass, passes one after another.
    pub const SEQUENTIAL: Self = Self::new(1, Concurrency::Sequential);

    /// Build a strategy; `docs_per_forward` must be at least one.
    ///
    /// # Panics
    ///
    /// Panics if `docs_per_forward` is zero.
    #[must_use]
    pub const fn new(docs_per_forward: usize, concurrency: Concurrency) -> Self {
        assert!(docs_per_forward > 0, "a forward pass needs a document");
        Self {
            docs_per_forward,
            concurrency,
        }
    }
}

/// Encode one text for scoring: the encoding capped at [`MAX_CHUNKS_PER_DOCUMENT`] chunks, and
/// whether the cap cut anything.
fn encode(text: &str) -> (EncodedText, bool) {
    let mut encoded = ENCODER.encode_text(text);
    let truncated = encoded.chunks.len() > MAX_CHUNKS_PER_DOCUMENT;
    if truncated {
        encoded.chunks.truncate(MAX_CHUNKS_PER_DOCUMENT);
        encoded
            .ids
            .truncate(MAX_CHUNKS_PER_DOCUMENT * ENCODER.chunk_size());
    }
    // The tokens past the last scored chunk are not part of the result.
    let scored = encoded.chunks.last().map_or(0, |chunk| chunk.end);
    encoded.spans.truncate(scored);
    (encoded, truncated)
}

/// Split `order` into pass ranges, capped by `docs_per_forward` and by the padded token budget.
fn group_ranges(
    order: &[usize],
    positions: &[usize],
    docs_per_forward: usize,
    max_positions: usize,
) -> Vec<std::ops::Range<usize>> {
    debug_assert!(docs_per_forward >= 1, "a pass needs at least one document");
    let mut groups = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut widest = positions[order[start]];
        let mut end = start + 1;
        while end < order.len() && end - start < docs_per_forward {
            let next_widest = widest.max(positions[order[end]]);
            if (end - start + 1) * next_widest > max_positions {
                break;
            }
            widest = next_widest;
            end += 1;
        }
        groups.push(start..end);
        start = end;
    }
    groups
}

/// Score non-blank texts under `strategy`, one `forward` per group, results in input order.
pub(crate) fn run(
    texts: &[&str],
    strategy: Strategy,
    forward: impl Fn(&[&[u16]]) -> Vec<RawScores> + Sync,
) -> Vec<Scored> {
    // For single-document passes (the CPU default), fuse clean -> tokenize -> chunk -> forward per
    // document so single calls never touch rayon and medium batches (like CLI 256-doc windows)
    // parallelize tokenization alongside inference with no batch-wide intermediate buffers.
    if strategy.docs_per_forward == 1 {
        let score_one = |text: &str| {
            let (encoded, truncated) = encode(text);
            let raw = forward(&[encoded.ids.as_slice()]).remove(0);
            Scored {
                encoded,
                raw,
                truncated,
            }
        };
        #[cfg(feature = "parallel")]
        if matches!(strategy.concurrency, Concurrency::Concurrent) && texts.len() > 1 {
            return texts.par_iter().map(|&text| score_one(text)).collect();
        }
        return texts.iter().map(|&text| score_one(text)).collect();
    }

    #[cfg(feature = "parallel")]
    let docs: Vec<(EncodedText, bool)> = texts.par_iter().map(|&text| encode(text)).collect();
    #[cfg(not(feature = "parallel"))]
    let docs: Vec<(EncodedText, bool)> = texts.iter().map(|&text| encode(text)).collect();

    // Neighbours in length share a pass, so each pass pads as little as possible.
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by_key(|&i| docs[i].0.ids.len());
    let positions: Vec<usize> = docs.iter().map(|(encoded, _)| encoded.ids.len()).collect();
    let groups: Vec<&[usize]> = group_ranges(
        &order,
        &positions,
        strategy.docs_per_forward,
        MAX_TOKEN_POSITIONS_PER_PASS,
    )
    .into_iter()
    .map(|range| &order[range])
    .collect();
    let score = |group: &[usize]| {
        let batch: Vec<&[u16]> = group.iter().map(|&i| docs[i].0.ids.as_slice()).collect();
        forward(&batch)
    };
    let raws: Vec<Vec<RawScores>> = {
        #[cfg(feature = "parallel")]
        if matches!(strategy.concurrency, Concurrency::Concurrent) && groups.len() > 1 {
            groups.par_iter().map(|group| score(group)).collect()
        } else {
            groups.iter().map(|group| score(group)).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            groups.iter().map(|group| score(group)).collect()
        }
    };

    let mut raw_by_doc: Vec<Option<RawScores>> = vec![None; docs.len()];
    for (group, group_raws) in groups.iter().zip(raws) {
        for (&i, raw) in group.iter().zip(group_raws) {
            raw_by_doc[i] = Some(raw);
        }
    }
    docs.into_iter()
        .zip(raw_by_doc)
        .map(|((encoded, truncated), raw)| Scored {
            encoded,
            raw: raw.expect("every document scored exactly once"),
            truncated,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ENCODER;

    #[test]
    fn groups_respect_the_token_budget_and_doc_limit() {
        let order: Vec<usize> = (0..8).collect();
        assert_eq!(
            group_ranges(&order, &[512; 8], 8, 1536),
            vec![0..3, 3..6, 6..8],
            "three 512-position documents fill 1536; a fourth would exceed it"
        );
        assert_eq!(
            group_ranges(&order, &[1; 8], 4, 1536),
            vec![0..4, 4..8],
            "the document limit still applies when the budget is not reached"
        );
        let order = vec![0, 1, 3, 2, 4, 5];
        let positions = vec![100, 200, 400, 300, 500, 600];
        assert_eq!(
            group_ranges(&order, &positions, 10, 900),
            vec![0..3, 3..4, 4..5, 5..6],
            "the widest document sets the padded cost of its pass"
        );
    }

    /// A forward pass that scores everything zero, shaped like the real one.
    fn zeros(docs: &[&[u16]]) -> Vec<RawScores> {
        let pad = ENCODER.pad_id();
        docs.iter()
            .map(|doc| {
                let n_chunks = (doc.len() / ENCODER.chunk_size()).max(1);
                RawScores {
                    doc_logit: 0.0,
                    syn_logit: 0.0,
                    lex_logit: 0.0,
                    chunk_bucket_logits: vec![[0.0; 15]; n_chunks],
                    chunk_mixed_logits: vec![0.0; n_chunks],
                    token_logits: vec![[0.0; 3]; doc.iter().filter(|&&id| id != pad).count()],
                }
            })
            .collect()
    }

    #[test]
    fn a_document_past_the_chunk_cap_is_cut_and_flagged_on_every_path() {
        let long = "word ".repeat(80_000);
        for strategy in [
            Strategy::SEQUENTIAL,
            Strategy::new(4, Concurrency::Sequential),
        ] {
            let scored = run(&["short text", long.as_str()], strategy, zeros);
            let (short, long) = (&scored[0], &scored[1]);
            assert!(!short.truncated);
            assert!(long.truncated, "{strategy:?}");
            assert_eq!(long.encoded.chunks.len(), MAX_CHUNKS_PER_DOCUMENT);
            let tokens = MAX_CHUNKS_PER_DOCUMENT * ENCODER.chunk_size();
            assert_eq!(long.encoded.ids.len(), tokens);
            assert_eq!(long.encoded.spans.len(), tokens, "{strategy:?}");
            assert_eq!(long.raw.token_logits.len(), tokens);
        }
    }

    static PASSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn budget_forward(docs: &[&[u16]]) -> Vec<RawScores> {
        PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let widest = docs.iter().map(|doc| doc.len()).max().expect("a pass");
        assert!(
            docs.len() * widest <= MAX_TOKEN_POSITIONS_PER_PASS,
            "a pass of {} documents padded to {widest} tokens exceeds the budget",
            docs.len()
        );
        zeros(docs)
    }

    #[test]
    fn long_documents_split_into_budgeted_passes() {
        use std::sync::atomic::Ordering;

        PASSES.store(0, Ordering::Relaxed);
        let long = "word ".repeat(40_000);
        let texts = vec![long.as_str(); 16];
        let scored = run(
            &texts,
            Strategy::new(16, Concurrency::Sequential),
            budget_forward,
        );
        assert_eq!(scored.len(), 16);
        assert!(
            PASSES.load(Ordering::Relaxed) > 1,
            "16 long documents should need more than one budgeted pass"
        );
    }
}
