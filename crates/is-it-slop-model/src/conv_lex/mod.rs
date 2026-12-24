//! `ConvLex`: the dual-branch document classifier, an inference port of the `PyTorch` `conv_lex`
//! architecture.
//!
//! Input is `[batch, chunks, chunk_size]` token ids where [`ConvLexConfig::pad_id`] marks padding.
//! Both branches read the same embeddings:
//!
//! - **Syntactic**: four residual dilated depthwise convolutions (61-token receptive field), then a
//!   per-chunk pool of attention, mean and max views.
//! - **Lexical**: a width-2 convolution over overlapping token pairs, then a per-chunk mean and
//!   max.
//!
//! Each branch pools its chunk vectors into a document logit with tamed reductions, no hard max
//! over chunks: the syntactic branch with bounded soft attention, mean and standard deviation,
//! the lexical branch with mean and standard deviation. The document logit is their mean.
//! The chunk axis is dynamic, and padding is masked out of every reduction.
//!
//! Auxiliary heads produce per-chunk 15-bucket AI-fraction distributions, per-chunk mixed
//! authorship logits, and 3-class per-token provenance logits (`human`, `ai-assisted`,
//! `ai-generated`) for calibrated CRF decoding.
//!
//! The network is inference-only: there is no dropout, and training happens in `PyTorch`. Weights
//! come from a `PyTorch` state dict via [`ConvLexConfig::load_pytorch`].

mod blocks;
mod load;

use blocks::{
    DILATIONS, DistributionalChunkPool, DsConvBlock, MASK_FILL, TokenEmbedder, build_pos_features,
    fast_gelu, i64_dim, masked_max, masked_mean, masked_std, with_first_on,
};
use burn::{
    config::Config,
    module::Module,
    nn::{
        EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{Bool, Device, FloatDType, Int, Tensor, activation::softmax},
};
pub use load::ConvLexLoadError;

/// Everything that changes the trained network's shape.
#[derive(Config, Debug)]
pub struct ConvLexConfig {
    /// Embedding rows: the vocabulary plus one padding row, which is the last.
    #[config(default = 32_769)]
    pub n_embeddings: usize,
    /// Embedding width.
    #[config(default = 64)]
    pub embed_dim: usize,
    /// Channel width of both branches.
    #[config(default = 288)]
    pub trunk_dim: usize,
    /// Width of a chunk vector.
    #[config(default = 384)]
    pub hidden: usize,
    /// Ordered AI-fraction buckets emitted per chunk.
    #[config(default = 15)]
    pub n_buckets: usize,
}

impl ConvLexConfig {
    /// The id padding uses: the last embedding row.
    ///
    /// # Panics
    ///
    /// Panics if `n_embeddings` is zero.
    #[must_use]
    pub const fn pad_id(&self) -> usize {
        assert!(self.n_embeddings > 0, "the embedding needs a padding row");
        self.n_embeddings - 1
    }

    /// Initialize the model with fresh weights on `device`.
    ///
    /// # Panics
    ///
    /// Panics if `n_embeddings` is zero.
    #[must_use]
    pub fn init(&self, device: &Device) -> ConvLex {
        assert!(self.n_embeddings > 0, "the embedding needs a padding row");
        let (embed, trunk, hidden) = (self.embed_dim, self.trunk_dim, self.hidden);
        ConvLex {
            embedder: TokenEmbedder {
                embed: EmbeddingConfig::new(self.n_embeddings, embed).init(device),
            },
            in_proj: LinearConfig::new(embed, trunk).init(device),
            in_norm: LayerNormConfig::new(trunk).init(device),
            blocks: DILATIONS
                .iter()
                .map(|&dilation| DsConvBlock::new(trunk, dilation, device))
                .collect(),
            chunk_pool: DistributionalChunkPool::new(trunk, hidden, device),
            chunk_bucket_head: LinearConfig::new(hidden, self.n_buckets).init(device),
            chunk_mixed_head: LinearConfig::new(hidden, 1).init(device),
            doc_attend: LinearConfig::new(hidden, 1).init(device),
            doc_norm: LayerNormConfig::new(3 * hidden).init(device),
            doc_head: LinearConfig::new(3 * hidden, 1).init(device),
            lex_conv: Conv1dConfig::new(embed, trunk, 2)
                .with_padding(PaddingConfig1d::Valid)
                .init(device),
            lex_norm1: LayerNormConfig::new(trunk).init(device),
            lex_fc: LinearConfig::new(trunk, trunk).init(device),
            lex_chunk_norm: LayerNormConfig::new(2 * trunk).init(device),
            lex_doc_norm: LayerNormConfig::new(4 * trunk).init(device),
            lex_head: LinearConfig::new(4 * trunk, 1).init(device),
            pos_norm: LayerNormConfig::new(5 * trunk).init(device),
            pos_fc: LinearConfig::new(5 * trunk, trunk).init(device),
            pos_head: LinearConfig::new(trunk, 3).init(device),
            gelu: Gelu::new(),
            pad_id: self.pad_id(),
        }
    }
}

/// The dual-branch syntactic/lexical document and token classifier.
#[derive(Module, Debug)]
pub struct ConvLex {
    embedder: TokenEmbedder,
    in_proj: Linear,
    in_norm: LayerNorm,
    blocks: Vec<DsConvBlock>,
    chunk_pool: DistributionalChunkPool,
    chunk_bucket_head: Linear,
    chunk_mixed_head: Linear,
    doc_attend: Linear,
    doc_norm: LayerNorm,
    doc_head: Linear,
    lex_conv: Conv1d,
    lex_norm1: LayerNorm,
    lex_fc: Linear,
    lex_chunk_norm: LayerNorm,
    lex_doc_norm: LayerNorm,
    lex_head: Linear,
    pos_norm: LayerNorm,
    pos_fc: Linear,
    pos_head: Linear,
    gelu: Gelu,
    pad_id: usize,
}

/// The model's raw outputs for one batch.
#[derive(Debug)]
#[non_exhaustive]
pub struct ConvLexOutput {
    /// Document logits, `[batch]`: the mean of the two branch logits.
    pub doc_logits: Tensor<1>,
    /// Syntactic-branch document logits, `[batch]`.
    pub syn_logits: Tensor<1>,
    /// Lexical-branch document logits, `[batch]`.
    pub lex_logits: Tensor<1>,
    /// Per-chunk ordered AI-fraction bucket logits, `[batch, chunks, n_buckets]`.
    pub chunk_bucket_logits: Tensor<3>,
    /// Per-chunk mixed-authorship logits, `[batch, chunks]`.
    pub chunk_mixed_logits: Tensor<2>,
    /// Which chunk slots are real (slot 0 always counts), `[batch, chunks]`.
    pub chunk_mask: Tensor<2, Bool>,
    /// 3-class per-token provenance logits `[batch, chunks, chunk_size, 3]` (`human`,
    /// `ai-assisted`, `ai-generated`), zero on padding.
    pub pos_logits: Tensor<4>,
}

/// Raw outputs for a flat-chunk (ragged) batch where documents have different chunk counts.
///
/// Per-chunk and per-token tensors contain only the real chunks (`total_chunks = sum(doc_chunks)`),
/// eliminating padding waste in the chunk trunk and readbacks.
#[derive(Debug)]
#[non_exhaustive]
pub struct FlatConvLexOutput {
    /// Document logits, `[batch]`: the mean of the two branch logits.
    pub doc_logits: Tensor<1>,
    /// Syntactic-branch document logits, `[batch]`.
    pub syn_logits: Tensor<1>,
    /// Lexical-branch document logits, `[batch]`.
    pub lex_logits: Tensor<1>,
    /// Per-chunk ordered AI-fraction bucket logits, `[total_chunks, n_buckets]`.
    pub chunk_bucket_logits: Tensor<2>,
    /// Per-chunk mixed-authorship logits, `[total_chunks]`.
    pub chunk_mixed_logits: Tensor<1>,
    /// Which chunk slots are real (slot 0 always counts), `[batch, max_chunks]`.
    pub chunk_mask: Tensor<2, Bool>,
    /// 3-class per-token provenance logits `[total_chunks, len, 3]` (`human`, `ai-assisted`,
    /// `ai-generated`), zero on padding.
    pub pos_logits: Tensor<3>,
}

/// Pooled chunk vectors and per-token logits emitted by [`ConvLex::encode_chunks`].
///
/// Chunks are independent, so callers may split a flat chunk batch across threads and rejoin the
/// pieces with [`Self::cat`] before passing the result to [`ConvLex::pool_flat`].
#[derive(Debug)]
pub struct ChunkEncoding {
    /// Syntactic chunk vectors, `[n, hidden]`.
    syn: Tensor<2>,
    /// Lexical chunk vectors, `[n, 2 * trunk_dim]`.
    lex: Tensor<2>,
    /// Whether each chunk holds any real token, `[n, 1]`.
    chunk_real: Tensor<2>,
    /// 3-class per-token provenance logits, `[n, len, 3]`.
    pos: Tensor<3>,
}

impl ChunkEncoding {
    /// Concatenate chunk encodings along the chunk axis.
    ///
    /// # Panics
    ///
    /// Panics if `parts` is empty.
    #[must_use]
    pub fn cat(parts: Vec<Self>) -> Self {
        assert!(
            !parts.is_empty(),
            "ChunkEncoding::cat needs at least one part"
        );
        if parts.len() == 1 {
            return parts.into_iter().next().expect("checked non-empty");
        }
        let mut syn = Vec::with_capacity(parts.len());
        let mut lex = Vec::with_capacity(parts.len());
        let mut chunk_real = Vec::with_capacity(parts.len());
        let mut pos = Vec::with_capacity(parts.len());
        for part in parts {
            syn.push(part.syn);
            lex.push(part.lex);
            chunk_real.push(part.chunk_real);
            pos.push(part.pos);
        }
        Self {
            syn: Tensor::cat(syn, 0),
            lex: Tensor::cat(lex, 0),
            chunk_real: Tensor::cat(chunk_real, 0),
            pos: Tensor::cat(pos, 0),
        }
    }
}

impl ConvLex {
    /// Run the network over ids `[batch, chunks, chunk_size]`.
    ///
    /// Ids must be below `n_embeddings`; the padding id is [`ConvLexConfig::pad_id`]. An id out of
    /// range is not checked and behaves differently on each backend.
    ///
    /// # Panics
    ///
    /// Panics if `chunk_size` is below 2, since the lexical branch needs a pair of tokens.
    #[must_use]
    pub fn forward(&self, ids: Tensor<3, Int>) -> ConvLexOutput {
        let [b, c, len] = ids.dims();
        assert!(len >= 2, "chunks need at least two tokens, got {len}");
        let encoded = self.encode_chunks(ids.reshape([b * c, len]));
        let doc_chunks = vec![c; b];
        let flat = self.pool_flat(encoded, &doc_chunks);
        let n_buckets = flat.chunk_bucket_logits.dims()[1];
        ConvLexOutput {
            doc_logits: flat.doc_logits,
            syn_logits: flat.syn_logits,
            lex_logits: flat.lex_logits,
            chunk_bucket_logits: flat.chunk_bucket_logits.reshape([b, c, n_buckets]),
            chunk_mixed_logits: flat.chunk_mixed_logits.reshape([b, c]),
            chunk_mask: flat.chunk_mask,
            pos_logits: flat.pos_logits.reshape([b, c, len, 3]),
        }
    }

    /// Run the network over tightly packed chunks `[total_chunks, len]` belonging to documents
    /// whose chunk counts are `doc_chunks` (`sum(doc_chunks) == total_chunks`).
    ///
    /// Unlike [`Self::forward`], shorter documents are not padded to the longest document's chunk
    /// count during the chunk trunk, avoiding wasted compute and readback on mixed-length batches.
    ///
    /// # Panics
    ///
    /// Panics if `len < 2`, `doc_chunks` is empty, any document has 0 chunks, or `doc_chunks` does
    /// not sum to `total_chunks`.
    #[must_use]
    pub fn forward_flat(&self, ids: Tensor<2, Int>, doc_chunks: &[usize]) -> FlatConvLexOutput {
        let encoded = self.encode_chunks(ids);
        self.pool_flat(encoded, doc_chunks)
    }

    /// Run both branches and the per-token head over independent chunks `[n, len]`.
    ///
    /// # Panics
    ///
    /// Panics if `len < 2`, since the lexical branch needs a pair of tokens.
    #[must_use]
    pub fn encode_chunks(&self, ids: Tensor<2, Int>) -> ChunkEncoding {
        let [n, len] = ids.dims();
        assert!(len >= 2, "chunks need at least two tokens, got {len}");
        let float_dtype = self.float_dtype();
        let real = ids.clone().not_equal_elem(i64_dim(self.pad_id));
        let real_f = real.clone().cast(float_dtype).reshape([n, len, 1]);
        let chunk_real = real.clone().any_dim(1).cast(float_dtype);

        // Burn's `Embedding` has no padding index; zeroing the pad positions is equivalent.
        let embedded = self.embedder.embed.forward(ids) * real_f.clone();

        let (lex, pair_f, lex_tokens) =
            self.lexical_branch(&embedded, &real, &chunk_real, float_dtype);

        let mut h = fast_gelu(
            &self.gelu,
            self.in_norm.forward(self.in_proj.forward(embedded)),
        ) * real_f.clone();
        for block in &self.blocks {
            h = block.forward(h, &real_f);
        }
        let syn = self
            .chunk_pool
            .forward(h.clone(), &real, &real_f, &chunk_real);

        let features = build_pos_features(h, lex_tokens, pair_f, &real, &real_f);
        let features = fast_gelu(
            &self.gelu,
            self.pos_fc.forward(self.pos_norm.forward(features)),
        );
        let pos = self.pos_head.forward(features) * real_f;
        ChunkEncoding {
            syn,
            lex,
            chunk_real,
            pos,
        }
    }

    /// Pool flat [`ChunkEncoding`] vectors into per-document and per-chunk logits.
    ///
    /// # Panics
    ///
    /// Panics if `doc_chunks` is empty, any count is 0, or the counts do not sum to the number of
    /// encoded chunks.
    #[must_use]
    pub fn pool_flat(&self, encoded: ChunkEncoding, doc_chunks: &[usize]) -> FlatConvLexOutput {
        let total_chunks = encoded.syn.dims()[0];
        let b = doc_chunks.len();
        assert!(b > 0, "pool_flat requires at least one document");
        assert!(
            doc_chunks.iter().all(|&c| c > 0),
            "every document needs at least one chunk slot"
        );
        assert_eq!(
            doc_chunks.iter().sum::<usize>(),
            total_chunks,
            "doc_chunks sum must match encoded chunk count"
        );

        let chunk_bucket_logits = self.chunk_bucket_head.forward(encoded.syn.clone());
        let chunk_mixed_logits = self
            .chunk_mixed_head
            .forward(encoded.syn.clone())
            .reshape([total_chunks]);

        let max_chunks = doc_chunks.iter().copied().max().expect("checked non-empty");
        let float_dtype = self.float_dtype();
        let (syn, lex, chunk_mask) = if total_chunks == b * max_chunks {
            // Uniform chunk count across the batch: reshape zero-copy with no gather.
            let chunk_mask =
                with_first_on(encoded.chunk_real.equal_elem(1.0).reshape([b, max_chunks]));
            (
                encoded.syn.reshape([b, max_chunks, self.hidden()]),
                encoded.lex.reshape([b, max_chunks, self.lex_width()]),
                chunk_mask,
            )
        } else {
            // Ragged batch: gather only the compact chunk vectors (`[total_chunks, hidden]`) into
            // `[b, max_chunks, hidden]` and mask out the padded chunk slots.
            let device = encoded.syn.device();
            let mut gather_idx = vec![0_i32; b * max_chunks];
            let mut slot_valid = vec![0_i32; b * max_chunks];
            let mut offset = 0_usize;
            for (doc, &count) in doc_chunks.iter().enumerate() {
                for k in 0..count {
                    let dst = doc * max_chunks + k;
                    gather_idx[dst] = i32::try_from(offset + k).expect("chunk index fits in i32");
                    slot_valid[dst] = 1;
                }
                offset += count;
            }
            let idx = Tensor::<1, Int>::from_ints(gather_idx.as_slice(), &device);
            let valid = Tensor::<1, Int>::from_ints(slot_valid.as_slice(), &device)
                .equal_elem(1)
                .reshape([b, max_chunks]);
            let syn = encoded
                .syn
                .select(0, idx.clone())
                .reshape([b, max_chunks, self.hidden()]);
            let lex = encoded
                .lex
                .select(0, idx.clone())
                .reshape([b, max_chunks, self.lex_width()]);
            let chunk_real = encoded
                .chunk_real
                .reshape([total_chunks])
                .select(0, idx)
                .reshape([b, max_chunks])
                .equal_elem(1.0)
                .bool_and(valid);
            let chunk_mask = with_first_on(chunk_real);
            (syn, lex, chunk_mask)
        };

        let keep_f = chunk_mask
            .clone()
            .cast(float_dtype)
            .reshape([b, max_chunks, 1]);

        // Bounded soft attention (`2 * tanh(0.5 * x)`) + mean + std prevent one noisy chunk
        // from hijacking the document logit.
        let raw_w = (self
            .doc_attend
            .forward(syn.clone())
            .reshape([b, max_chunks])
            * 0.5)
            .tanh()
            * 2.0;
        let weights = raw_w.mask_fill(chunk_mask.clone().bool_not(), MASK_FILL);
        let weights = softmax(weights, 1).reshape([b, max_chunks, 1]);
        let attended = (syn.clone() * weights)
            .sum_dim(1)
            .reshape([b, self.hidden()]);
        let doc_mean = masked_mean(syn.clone(), keep_f.clone());
        let doc_std = masked_std(syn, doc_mean.clone(), keep_f.clone());
        let doc = Tensor::cat(vec![attended, doc_mean, doc_std], 1);
        let syn_logit = self
            .doc_head
            .forward(self.doc_norm.forward(doc))
            .reshape([b]);

        let lex_mean = masked_mean(lex.clone(), keep_f.clone());
        let lex_std = masked_std(lex, lex_mean.clone(), keep_f);
        let lex_doc = Tensor::cat(vec![lex_mean, lex_std], 1);
        let lex_logit = self
            .lex_head
            .forward(self.lex_doc_norm.forward(lex_doc))
            .reshape([b]);

        FlatConvLexOutput {
            doc_logits: (syn_logit.clone() + lex_logit.clone()) * 0.5,
            syn_logits: syn_logit,
            lex_logits: lex_logit,
            chunk_bucket_logits,
            chunk_mixed_logits,
            chunk_mask,
            pos_logits: encoded.pos,
        }
    }

    /// The lexical branch over the overlapping token pairs of `embedded` `[n, len, embed]`.
    ///
    /// Returns the chunk vectors `[n, 2 * trunk_dim]`, which pairs are real `[n, len - 1, 1]`,
    /// and the per-pair features `[n, len - 1, trunk_dim]`.
    fn lexical_branch(
        &self,
        embedded: &Tensor<3>,
        real: &Tensor<2, Bool>,
        chunk_real: &Tensor<2>,
        float_dtype: FloatDType,
    ) -> (Tensor<2>, Tensor<3>, Tensor<3>) {
        let [n, len] = real.dims();
        // A pair is real if either token is.
        let pair_real = real
            .clone()
            .slice([0..n, 0..len - 1])
            .bool_or(real.clone().slice([0..n, 1..len]));
        let pair_f = pair_real.clone().cast(float_dtype).reshape([n, len - 1, 1]);

        let [n, len, embed] = embedded.dims();
        let trunk = self.lex_conv.weight.dims()[0];
        let pairs_in = Tensor::cat(
            vec![
                embedded.clone().slice([0..n, 0..len - 1, 0..embed]),
                embedded.clone().slice([0..n, 1..len, 0..embed]),
            ],
            2,
        );
        // Valid kernel-2 Conv1d over overlapping token pairs as a single 2D GEMM, avoiding
        // Burn's unvectorized direct_conv2d fallback on GPU (~8% of CUDA time) and transposes.
        let w = self
            .lex_conv
            .weight
            .val()
            .permute([2, 1, 0])
            .reshape([2 * embed, trunk]);
        let mut pairs = pairs_in.reshape([n * (len - 1), 2 * embed]).matmul(w);
        if let Some(bias) = &self.lex_conv.bias {
            pairs = pairs + bias.val().reshape([1, trunk]);
        }
        let pairs = pairs.reshape([n, len - 1, trunk]);
        let pairs = self.lex_norm1.forward(fast_gelu(&self.gelu, pairs)) * pair_f.clone();
        let pairs = fast_gelu(&self.gelu, self.lex_fc.forward(pairs)) * pair_f.clone();

        let mean = masked_mean(pairs.clone(), pair_f.clone());
        // The first pair stays live so a fully padded chunk has something to take the max of.
        let max = masked_max(pairs.clone(), with_first_on(pair_real));
        let chunk = self
            .lex_chunk_norm
            .forward(Tensor::cat(vec![mean, max], 1) * chunk_real.clone());
        (chunk, pair_f, pairs)
    }

    fn float_dtype(&self) -> FloatDType {
        self.embedder.embed.weight.dtype().into()
    }

    fn hidden(&self) -> usize {
        self.chunk_mixed_head.weight.dims()[0]
    }

    fn lex_width(&self) -> usize {
        self.lex_chunk_norm.gamma.dims()[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flex() -> Device {
        Device::flex()
    }

    /// Ids `[docs, chunks, len]` where doc `d` has `real[d]` real tokens followed by padding.
    fn ids(cfg: &ConvLexConfig, real: &[usize], chunks: usize, len: usize) -> Tensor<3, Int> {
        let pad = i64_dim(cfg.pad_id());
        let mut data = vec![pad; real.len() * chunks * len];
        for (doc, &n_real) in real.iter().enumerate() {
            for t in 0..n_real {
                data[doc * chunks * len + t] = i64_dim((t * 7 + doc) % cfg.pad_id());
            }
        }
        Tensor::<1, Int>::from_ints(data.as_slice(), &flex()).reshape([real.len(), chunks, len])
    }

    fn small() -> ConvLexConfig {
        ConvLexConfig::new()
            .with_n_embeddings(41)
            .with_embed_dim(8)
            .with_trunk_dim(16)
            .with_hidden(32)
    }

    #[test]
    fn parameter_count_matches_pytorch() {
        // ConvLexV2 (trunk width 256, hidden 320, 4 dilated blocks, 15 buckets, 3-class pos head).
        let model = ConvLexConfig::new()
            .with_trunk_dim(256)
            .with_hidden(320)
            .init(&flex());
        assert_eq!(model.num_params(), 3_864_215);
    }

    #[test]
    fn shapes_masks_and_finiteness() {
        let cfg = small();
        let model = cfg.init(&flex());
        // Doc 0: 1.5 chunks of real tokens. Doc 1: nothing real (the slot-0 clamp case).
        let out = model.forward(ids(&cfg, &[12, 0], 3, 8));
        assert_eq!(out.doc_logits.dims(), [2]);
        assert_eq!(out.chunk_bucket_logits.dims(), [2, 3, 15]);
        assert_eq!(out.chunk_mixed_logits.dims(), [2, 3]);
        assert_eq!(out.pos_logits.dims(), [2, 3, 8, 3]);

        let mask: Vec<bool> = out.chunk_mask.into_data().try_to_vec().unwrap();
        assert_eq!(mask, vec![true, true, false, true, false, false]);

        let doc: Vec<f32> = out.doc_logits.into_data().try_to_vec().unwrap();
        let buckets: Vec<f32> = out.chunk_bucket_logits.into_data().try_to_vec().unwrap();
        let mixed: Vec<f32> = out.chunk_mixed_logits.into_data().try_to_vec().unwrap();
        let pos: Vec<f32> = out.pos_logits.into_data().try_to_vec().unwrap();
        for values in [&doc, &buckets, &mixed, &pos] {
            assert!(values.iter().all(|v| v.is_finite()), "{values:?}");
        }
        // Padding is never scored: the whole empty document and the pad tail of doc 0.
        assert!(pos[3 * 8 * 3..].iter().all(|&v| v == 0.0));
        assert!(pos[12 * 3..3 * 8 * 3].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_document_does_not_depend_on_its_batch_neighbours_or_trailing_padding() {
        let cfg = small();
        let model = cfg.init(&flex());
        let logit = |real: &[usize], chunks: usize| -> f32 {
            let out = model.forward(ids(&cfg, real, chunks, 8));
            out.doc_logits.into_data().try_to_vec::<f32>().unwrap()[0]
        };
        // The same 12 tokens, alone or with a longer neighbour forcing more padding chunks.
        let alone = logit(&[12], 2);
        let padded = logit(&[12, 20], 4);
        assert!((alone - padded).abs() < 1e-5, "{alone} vs {padded}");
    }

    #[test]
    fn unusual_layouts_stay_finite() {
        let cfg = small();
        let model = cfg.init(&flex());
        let pad = i64_dim(cfg.pad_id());
        // (token ids, chunks, chunk size) for one document each.
        let cases = [
            ("the shortest legal chunk", vec![3, 5], 1, 2),
            (
                "a real chunk after an all-pad one",
                vec![pad, pad, 3, 5, 7, pad],
                3,
                2,
            ),
            (
                "padding first, real tokens after",
                vec![pad, 4, 6, pad],
                2,
                2,
            ),
        ];
        for (what, data, chunks, len) in cases {
            let ids =
                Tensor::<1, Int>::from_ints(data.as_slice(), &flex()).reshape([1, chunks, len]);
            let out = model.forward(ids);
            let doc: Vec<f32> = out.doc_logits.into_data().try_to_vec().unwrap();
            let buckets: Vec<f32> = out.chunk_bucket_logits.into_data().try_to_vec().unwrap();
            let mixed: Vec<f32> = out.chunk_mixed_logits.into_data().try_to_vec().unwrap();
            let pos: Vec<f32> = out.pos_logits.into_data().try_to_vec().unwrap();
            for values in [&doc, &buckets, &mixed, &pos] {
                assert!(values.iter().all(|v| v.is_finite()), "{what}: {values:?}");
            }
        }
    }

    #[test]
    fn forward_flat_and_chunk_cat_match_padded_forward() {
        let cfg = small();
        let model = cfg.init(&flex());
        let pad = i32::try_from(cfg.pad_id()).unwrap();
        let len = 8;
        // Ragged batch: 2 chunks (12 tokens), 1 empty all-pad chunk (0 tokens), 3 chunks (21
        // tokens), 1 partial chunk (5 tokens).
        let doc_reals = [12_usize, 0, 21, 5];
        let doc_chunks = [2_usize, 1, 3, 1];
        let max_chunks = 3;

        let padded_out = model.forward(ids(&cfg, &doc_reals, max_chunks, len));

        let mut flat_ids = Vec::new();
        for (doc, (&n_real, &chunks)) in doc_reals.iter().zip(&doc_chunks).enumerate() {
            for t in 0..chunks * len {
                if t < n_real {
                    flat_ids.push(i32::try_from((t * 7 + doc) % cfg.pad_id()).unwrap());
                } else {
                    flat_ids.push(pad);
                }
            }
        }
        let total_chunks: usize = doc_chunks.iter().sum();
        let flat_tensor =
            Tensor::<1, Int>::from_ints(flat_ids.as_slice(), &flex()).reshape([total_chunks, len]);
        let flat_out = model.forward_flat(flat_tensor, &doc_chunks);

        // Also test split encode_chunks + ChunkEncoding::cat + pool_flat.
        let parts: Vec<ChunkEncoding> = flat_ids
            .chunks_exact(len)
            .map(|chunk| {
                model.encode_chunks(Tensor::<1, Int>::from_ints(chunk, &flex()).reshape([1, len]))
            })
            .collect();
        let split_out = model.pool_flat(ChunkEncoding::cat(parts), &doc_chunks);

        let want_doc: Vec<f32> = padded_out.doc_logits.into_data().try_to_vec().unwrap();
        let want_syn: Vec<f32> = padded_out.syn_logits.into_data().try_to_vec().unwrap();
        let want_lex: Vec<f32> = padded_out.lex_logits.into_data().try_to_vec().unwrap();
        let want_buckets: Vec<f32> = padded_out
            .chunk_bucket_logits
            .into_data()
            .try_to_vec()
            .unwrap();
        let want_mixed: Vec<f32> = padded_out
            .chunk_mixed_logits
            .into_data()
            .try_to_vec()
            .unwrap();
        let want_pos: Vec<f32> = padded_out.pos_logits.into_data().try_to_vec().unwrap();
        let want_mask: Vec<bool> = padded_out.chunk_mask.into_data().try_to_vec().unwrap();

        for out in [flat_out, split_out] {
            let got_doc: Vec<f32> = out.doc_logits.into_data().try_to_vec().unwrap();
            let got_syn: Vec<f32> = out.syn_logits.into_data().try_to_vec().unwrap();
            let got_lex: Vec<f32> = out.lex_logits.into_data().try_to_vec().unwrap();
            let got_buckets: Vec<f32> = out.chunk_bucket_logits.into_data().try_to_vec().unwrap();
            let got_mixed: Vec<f32> = out.chunk_mixed_logits.into_data().try_to_vec().unwrap();
            let got_pos: Vec<f32> = out.pos_logits.into_data().try_to_vec().unwrap();
            let got_mask: Vec<bool> = out.chunk_mask.into_data().try_to_vec().unwrap();

            assert_eq!(got_mask, want_mask);
            for (g, w) in got_doc
                .iter()
                .zip(&want_doc)
                .chain(got_syn.iter().zip(&want_syn))
                .chain(got_lex.iter().zip(&want_lex))
            {
                assert!((g - w).abs() < 1e-5, "{g} vs {w}");
            }

            let mut flat_c = 0;
            for (doc, &chunks) in doc_chunks.iter().enumerate() {
                for k in 0..chunks {
                    let pad_c = doc * max_chunks + k;
                    assert!(
                        (got_mixed[flat_c] - want_mixed[pad_c]).abs() < 1e-5,
                        "mixed doc {doc} chunk {k}"
                    );
                    for b in 0..cfg.n_buckets {
                        let g = got_buckets[flat_c * cfg.n_buckets + b];
                        let w = want_buckets[pad_c * cfg.n_buckets + b];
                        assert!((g - w).abs() < 1e-5, "bucket doc {doc} chunk {k} b {b}");
                    }
                    for t in 0..len * 3 {
                        let g = got_pos[flat_c * len * 3 + t];
                        let w = want_pos[pad_c * len * 3 + t];
                        assert!((g - w).abs() < 1e-5, "pos doc {doc} chunk {k} t {t}");
                    }
                    flat_c += 1;
                }
            }
        }
    }
}
