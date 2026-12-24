//! How a batch of documents is spread over forward passes and threads.
//!
//! The two knobs trade against each other differently per backend, which is why each backend has
//! its own default ([`Strategy::for_backend`]) and the bench sweeps both.

use std::num::NonZeroUsize;

use is_it_slop_preprocessing::encoder::EncodedText;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{MAX_CHUNKS_PER_DOCUMENT, Scored};
use crate::{Backend, Error, calibration::RawScores, model::ENCODER, resolved::Resolved};

/// Hard cap on token positions per forward pass (wgpu's 2 GiB storage-buffer limit: `[n, 5*trunk]`
/// is ~5.6 KiB/position, so 262,144 positions is ~1.5 GiB). Used when a caller explicitly overrides
/// `docs_per_forward` to a value other than the backend default.
pub(crate) const MAX_TOKEN_POSITIONS_PER_PASS: usize = 262_144;

/// Default token budget per pass on accelerators (`48` chunks). Keeps short 1-chunk batches at the
/// full 32 docs/pass while capping multi-chunk `mixed`/`long` passes around 8–16 docs so
/// activations stay inside GPU L2 cache and peak VRAM stays modest.
pub(crate) const DEFAULT_GPU_TOKEN_BUDGET: usize = 12_288;

/// Input bytes read per document: 64 bytes for each token the chunk cap keeps (prose averages
/// about 4). Encoding tracks every input byte, so without this a huge input costs memory in
/// proportion to its size even though only its first part is scored.
const MAX_INPUT_BYTES: usize = MAX_CHUNKS_PER_DOCUMENT * 256 * 64;

/// Whether forward passes run one after another or concurrently on rayon's pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Concurrency {
    /// One pass at a time.
    Sequential,
    /// Passes run on rayon's global pool. Without the `parallel` feature they run one at a time.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Strategy {
    docs_per_forward: NonZeroUsize,
    concurrency: Concurrency,
}

impl Strategy {
    /// One document per pass, passes one after another.
    pub const SEQUENTIAL: Self = Self::new(NonZeroUsize::MIN, Concurrency::Sequential);

    /// Build a strategy.
    #[must_use]
    pub const fn new(docs_per_forward: NonZeroUsize, concurrency: Concurrency) -> Self {
        Self {
            docs_per_forward,
            concurrency,
        }
    }

    /// The default strategy for the backend [`Backend::Auto`] picks on this host.
    #[must_use]
    pub fn host_default() -> Self {
        Self::for_backend(Resolved::auto().backend)
    }

    /// The default strategy for a resolved concrete backend; measurements are in
    /// `docs/benchmarks.md`.
    ///
    /// Flex: a single-chunk CPU forward runs on one thread, multi-chunk documents split chunks
    /// across rayon's pool, and independent document passes run concurrently on rayon's pool.
    ///
    /// Accelerators: a pass has a near-constant launch and sync cost plus compute proportional to
    /// real chunks, and passes serialize on the device queue. Flat-chunk packing eliminates padded
    /// chunk slots across documents in a pass, length-sorted grouping keeps single-chunk length
    /// buckets tight, and sequential passes avoid device contention and peak-memory spikes.
    #[must_use]
    pub(crate) const fn for_backend(backend: Backend) -> Self {
        match backend {
            Backend::Flex => Self::new(docs(1), Concurrency::Concurrent),
            Backend::Metal | Backend::Cuda | Backend::Rocm | Backend::Wgpu | Backend::Vulkan => {
                Self::new(docs(32), Concurrency::Sequential)
            }
            Backend::Auto => panic!("resolve the backend before selecting its strategy"),
        }
    }

    /// Maximum documents per forward pass (further bounded by the pass token budget).
    #[must_use]
    pub const fn docs_per_forward(self) -> NonZeroUsize {
        self.docs_per_forward
    }

    /// How the passes are scheduled.
    #[must_use]
    pub const fn concurrency(self) -> Concurrency {
        self.concurrency
    }
}

/// `n` documents per pass, for the built-in strategies.
pub(crate) const fn docs(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("a forward pass needs a document")
}

/// Encode one text for scoring: the encoding capped at [`MAX_CHUNKS_PER_DOCUMENT`] chunks (and
/// the input at [`MAX_INPUT_BYTES`]), and whether either cap cut anything.
fn encode(text: &str) -> (EncodedText, bool) {
    let cut_input = text.len() > MAX_INPUT_BYTES;
    let read = if cut_input {
        &text[..text.floor_char_boundary(MAX_INPUT_BYTES)]
    } else {
        text
    };
    let mut encoded = ENCODER.encode_text(read);
    let cut_chunks = encoded.chunks.len() > MAX_CHUNKS_PER_DOCUMENT;
    if cut_chunks {
        encoded.chunks.truncate(MAX_CHUNKS_PER_DOCUMENT);
        encoded
            .ids
            .truncate(MAX_CHUNKS_PER_DOCUMENT * ENCODER.chunk_size());
    }
    // The tokens past the last scored chunk are not part of the result.
    let scored = encoded.chunks.last().map_or(0, |chunk| chunk.end);
    encoded.spans.truncate(scored);
    (encoded, cut_input || cut_chunks)
}

/// Split `order` into pass ranges, capped by `docs_per_forward` and by the total real token
/// positions (flat-chunk packing runs only real chunks through the trunk).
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
        let mut total = positions[order[start]];
        let mut end = start + 1;
        while end < order.len() && end - start < docs_per_forward {
            let next_total = total + positions[order[end]];
            if next_total > max_positions {
                break;
            }
            total = next_total;
            end += 1;
        }
        groups.push(start..end);
        start = end;
    }
    groups
}

/// Encode `text` and score it in a forward pass of its own.
pub(crate) fn score_one(
    text: &str,
    forward: impl Fn(&[&[u16]]) -> Result<Vec<RawScores>, Error>,
) -> Result<Scored, Error> {
    let (encoded, truncated) = encode(text);
    let raw = forward(&[encoded.ids.as_slice()])?.remove(0);
    Ok(Scored {
        encoded,
        raw,
        truncated,
    })
}

/// Score non-blank texts under `strategy` and `max_positions`, one `forward` per group, results in
/// input order. A group whose forward pass fails gives that error to each of its documents.
pub(crate) fn run(
    texts: &[&str],
    strategy: Strategy,
    max_positions: usize,
    forward: impl Fn(&[&[u16]]) -> Result<Vec<RawScores>, Error> + Sync,
) -> Vec<Result<Scored, Error>> {
    // For single-document passes (the CPU default), fuse clean -> tokenize -> chunk -> forward per
    // document so single calls never touch rayon and medium batches (like CLI 256-doc windows)
    // parallelize tokenization alongside inference with no batch-wide intermediate buffers.
    if strategy.docs_per_forward == NonZeroUsize::MIN {
        let score_one = |text: &str| score_one(text, &forward);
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

    // Neighbours in length share a pass: sorting by `(chunk_slots, real_tokens)` keeps multi-chunk
    // docs together and also groups short single-chunk docs into the same length bucket (`32`,
    // `64`, `128`, `256`).
    let pad = ENCODER.pad_id();
    let sort_keys: Vec<(usize, usize)> = docs
        .iter()
        .map(|(encoded, _)| {
            let real_len = encoded
                .ids
                .iter()
                .rposition(|&id| id != pad)
                .map_or(0, |i| i + 1);
            (encoded.ids.len(), real_len)
        })
        .collect();
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by_key(|&i| sort_keys[i]);
    let chunk_size = ENCODER.chunk_size();
    let positions: Vec<usize> = docs
        .iter()
        .map(|(encoded, _)| encoded.ids.len().max(chunk_size))
        .collect();
    let groups: Vec<&[usize]> = group_ranges(
        &order,
        &positions,
        strategy.docs_per_forward.get(),
        max_positions,
    )
    .into_iter()
    .map(|range| &order[range])
    .collect();
    let score = |group: &[usize]| {
        let batch: Vec<&[u16]> = group.iter().map(|&i| docs[i].0.ids.as_slice()).collect();
        forward(&batch)
    };
    let raws: Vec<Result<Vec<RawScores>, Error>> = {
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

    let mut raw_by_doc: Vec<Option<Result<RawScores, Error>>> = vec![None; docs.len()];
    for (group, group_raws) in groups.iter().zip(raws) {
        match group_raws {
            Ok(group_raws) => {
                for (&i, raw) in group.iter().zip(group_raws) {
                    raw_by_doc[i] = Some(Ok(raw));
                }
            }
            Err(error) => {
                for &i in *group {
                    raw_by_doc[i] = Some(Err(error.clone()));
                }
            }
        }
    }
    docs.into_iter()
        .zip(raw_by_doc)
        .map(|((encoded, truncated), raw)| {
            raw.expect("every document scored exactly once")
                .map(|raw| Scored {
                    encoded,
                    raw,
                    truncated,
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
            vec![0..3, 3..5, 5..6],
            "flat-chunk packing budgets by the sum of real positions in the pass"
        );
    }

    /// A forward pass that scores everything zero, shaped like the real one.
    #[expect(clippy::unnecessary_wraps, reason = "matches the forward signature")]
    fn zeros(docs: &[&[u16]]) -> Result<Vec<RawScores>, Error> {
        let pad = ENCODER.pad_id();
        Ok(docs
            .iter()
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
            .collect())
    }

    #[test]
    fn a_document_past_the_chunk_cap_is_cut_and_flagged_on_every_path() {
        let long = "word ".repeat(80_000);
        for strategy in [
            Strategy::SEQUENTIAL,
            Strategy::new(docs(4), Concurrency::Sequential),
        ] {
            let scored = run(
                &["short text", long.as_str()],
                strategy,
                MAX_TOKEN_POSITIONS_PER_PASS,
                zeros,
            );
            let (short, long) = (scored[0].as_ref().unwrap(), scored[1].as_ref().unwrap());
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

    #[expect(clippy::panic_in_result_fn, reason = "the assertion is the test")]
    fn budget_forward(docs: &[&[u16]]) -> Result<Vec<RawScores>, Error> {
        PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let total: usize = docs.iter().map(|doc| doc.len()).sum();
        assert!(
            total <= MAX_TOKEN_POSITIONS_PER_PASS,
            "a pass of {} documents totalling {total} tokens exceeds the budget",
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
            Strategy::new(docs(16), Concurrency::Sequential),
            MAX_TOKEN_POSITIONS_PER_PASS,
            budget_forward,
        );
        assert_eq!(scored.len(), 16);
        assert!(
            PASSES.load(Ordering::Relaxed) > 1,
            "16 long documents should need more than one budgeted pass"
        );
    }

    #[test]
    fn a_failed_pass_fails_only_its_own_documents() {
        let failing = |docs: &[&[u16]]| {
            if docs.iter().any(|doc| doc.len() > ENCODER.chunk_size()) {
                Err(Error::Device {
                    backend: Backend::Cuda,
                    message: "out of memory".to_owned(),
                })
            } else {
                zeros(docs)
            }
        };
        let long = "word ".repeat(2_000);
        let texts = ["short", long.as_str(), "also short", long.as_str()];
        for strategy in [
            Strategy::SEQUENTIAL,
            Strategy::new(docs(2), Concurrency::Sequential),
        ] {
            let scored = run(&texts, strategy, MAX_TOKEN_POSITIONS_PER_PASS, failing);
            let failed: Vec<bool> = scored.iter().map(Result::is_err).collect();
            assert_eq!(failed, [false, true, false, true], "{strategy:?}");
        }
    }

    #[test]
    fn an_input_past_the_byte_cap_is_read_only_up_to_it() {
        // Whitespace collapses in cleaning, so this is far past the byte cap but few tokens.
        let text = format!("start {} end", " ".repeat(MAX_INPUT_BYTES));
        let scored = run(
            &[text.as_str()],
            Strategy::SEQUENTIAL,
            MAX_TOKEN_POSITIONS_PER_PASS,
            zeros,
        );
        let scored = scored[0].as_ref().unwrap();
        assert!(scored.truncated);
        assert!(
            scored
                .encoded
                .spans
                .iter()
                .all(|t| t.span.end <= MAX_INPUT_BYTES)
        );
    }
}
