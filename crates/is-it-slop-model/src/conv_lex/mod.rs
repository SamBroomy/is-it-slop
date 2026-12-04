//! `ConvLex`: the dual-branch document classifier, an inference port of the `PyTorch` `conv_lex`
//! architecture.
//!
//! Input is `[batch, chunks, chunk_size]` token ids where [`ConvLexConfig::pad_id`] marks padding.
//! Both branches read the same embeddings:
//!
//! - **Syntactic**: three residual dilated depthwise convolutions (29-token receptive field), then
//!   a per-chunk pool of attention, mean and max views.
//! - **Lexical**: a width-2 convolution over overlapping token pairs, then a per-chunk mean and
//!   max.
//!
//! Each branch pools its chunk vectors into a document logit; the document logit is their mean.
//! The chunk axis is dynamic, and padding is masked out of every reduction.
//!
//! A model built with [`ConvLexConfig::pos_head`] also scores every token, for locating the spans
//! that drive a verdict. The head sees each token's syntactic features, their 31- and 63-token
//! local means, and the lexical features' 31-token mean and max (about 91 tokens of context).
//!
//! The network is inference-only: there is no dropout, and training happens in `PyTorch`. Weights
//! come from a `PyTorch` state dict via [`ConvLexConfig::load_pytorch`].

mod blocks;
mod load;

use blocks::{
    DILATIONS, DistributionalChunkPool, DsConvBlock, MASK_FILL, POOL_LONG, POOL_SHORT,
    TokenEmbedder, i64_dim, masked_max, masked_mean, masked_window_max, masked_window_mean,
    with_first_on,
};
use burn::{
    config::Config,
    module::Module,
    nn::{
        EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{Bool, Device, Int, Tensor, activation::softmax},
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
    #[config(default = 128)]
    pub trunk_dim: usize,
    /// Width of a chunk vector.
    #[config(default = 256)]
    pub hidden: usize,
    /// Whether the model also scores every token, from the branches' features pooled over local
    /// windows.
    #[config(default = false)]
    pub pos_head: bool,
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
            chunk_head: LinearConfig::new(hidden, 1).init(device),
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
            pos_norm: self
                .pos_head
                .then(|| LayerNormConfig::new(5 * trunk).init(device)),
            pos_fc: self
                .pos_head
                .then(|| LinearConfig::new(5 * trunk, trunk).init(device)),
            pos_head: self
                .pos_head
                .then(|| LinearConfig::new(trunk, 1).init(device)),
            gelu: Gelu::new(),
            pad_id: self.pad_id(),
        }
    }
}

/// The dual-branch classifier; see the [module documentation](self).
#[derive(Module, Debug)]
pub struct ConvLex {
    embedder: TokenEmbedder,
    in_proj: Linear,
    in_norm: LayerNorm,
    blocks: Vec<DsConvBlock>,
    chunk_pool: DistributionalChunkPool,
    chunk_head: Linear,
    doc_attend: Linear,
    doc_norm: LayerNorm,
    doc_head: Linear,
    lex_conv: Conv1d,
    lex_norm1: LayerNorm,
    lex_fc: Linear,
    lex_chunk_norm: LayerNorm,
    lex_doc_norm: LayerNorm,
    lex_head: Linear,
    pos_norm: Option<LayerNorm>,
    pos_fc: Option<Linear>,
    pos_head: Option<Linear>,
    gelu: Gelu,
    pad_id: usize,
}

/// The model's raw outputs for one batch.
#[derive(Debug)]
pub struct ConvLexOutput {
    /// Document logits, `[batch]`: the mean of the two branch logits.
    pub doc_logits: Tensor<1>,
    /// Per-chunk logits, `[batch, chunks]`, from the syntactic branch.
    pub chunk_logits: Tensor<2>,
    /// Which chunk slots are real (slot 0 always counts), `[batch, chunks]`.
    pub chunk_mask: Tensor<2, Bool>,
    /// Per-token logits, `[batch, chunks, chunk_size]`, zero on padding. `None` unless the model
    /// was built with [`ConvLexConfig::pos_head`].
    pub pos_logits: Option<Tensor<3>>,
}

/// One chunk's pooled vectors from each branch, plus its token-level features.
struct ChunkEncoding {
    /// Syntactic chunk vectors, `[n, hidden]`.
    syn: Tensor<2>,
    /// Lexical chunk vectors, `[n, 2 * trunk_dim]`.
    lex: Tensor<2>,
    /// Whether each chunk holds any real token, `[n, 1]`.
    chunk_real: Tensor<2>,
    /// Per-token logits, `[n, len]`, when the model scores tokens.
    pos: Option<Tensor<2>>,
}

impl ConvLex {
    /// Run the network over ids `[batch, chunks, chunk_size]`.
    ///
    /// # Panics
    ///
    /// Panics if `chunk_size` is below 2, since the lexical branch needs a pair of tokens.
    #[must_use]
    pub fn forward(&self, ids: Tensor<3, Int>) -> ConvLexOutput {
        let [b, c, len] = ids.dims();
        assert!(len >= 2, "chunks need at least two tokens, got {len}");
        let encoded = self.encode_chunks(ids.reshape([b * c, len]));

        // Slot 0 always counts as real: a document that tokenizes to nothing still needs one
        // finite slot, or the document pools reduce over an empty set.
        let chunk_mask = with_first_on(encoded.chunk_real.clone().equal_elem(1.0).reshape([b, c]));
        let syn = encoded.syn.reshape([b, c, self.hidden()]);
        let lex = encoded.lex.reshape([b, c, self.lex_width()]);
        let keep_f = chunk_mask.clone().float().reshape([b, c, 1]);

        let chunk_logits = self.chunk_head.forward(syn.clone()).reshape([b, c]);

        let weights = self
            .doc_attend
            .forward(syn.clone())
            .reshape([b, c])
            .mask_fill(chunk_mask.clone().bool_not(), MASK_FILL);
        let weights = softmax(weights, 1).reshape([b, c, 1]);
        let attended = (syn.clone() * weights)
            .sum_dim(1)
            .reshape([b, self.hidden()]);
        let doc = Tensor::cat(
            vec![
                attended,
                masked_max(syn.clone(), chunk_mask.clone()),
                masked_mean(syn, keep_f.clone()),
            ],
            1,
        );
        let syn_logit = self
            .doc_head
            .forward(self.doc_norm.forward(doc))
            .reshape([b]);

        let lex_doc = Tensor::cat(
            vec![
                masked_mean(lex.clone(), keep_f),
                masked_max(lex, chunk_mask.clone()),
            ],
            1,
        );
        let lex_logit = self
            .lex_head
            .forward(self.lex_doc_norm.forward(lex_doc))
            .reshape([b]);

        ConvLexOutput {
            doc_logits: (syn_logit + lex_logit) * 0.5,
            chunk_logits,
            chunk_mask,
            pos_logits: encoded.pos.map(|pos| pos.reshape([b, c, len])),
        }
    }

    /// Both branches over flattened chunks `[n, len]`.
    fn encode_chunks(&self, ids: Tensor<2, Int>) -> ChunkEncoding {
        let [n, len] = ids.dims();
        let real = ids.clone().not_equal_elem(i64_dim(self.pad_id));
        let real_f = real.clone().float().reshape([n, len, 1]);
        let chunk_real = real.clone().any_dim(1).float();

        // Burn's `Embedding` has no padding index; zeroing the pad positions is equivalent.
        let embedded = self.embedder.embed.forward(ids) * real_f.clone();

        let (lex, pair_f, lex_tokens) = self.lexical_branch(&embedded, &real, &chunk_real);

        let mut h = self
            .gelu
            .forward(self.in_norm.forward(self.in_proj.forward(embedded)))
            * real_f.clone();
        for block in &self.blocks {
            h = block.forward(h, &real_f);
        }
        let syn = self.chunk_pool.forward(h.clone(), &real, &chunk_real);

        let pos = match (&self.pos_norm, &self.pos_fc, &self.pos_head) {
            (Some(norm), Some(fc), Some(head)) => {
                let lex_tok = align_pairs_to_tokens(lex_tokens, pair_f, &real_f);
                let features = Tensor::cat(
                    vec![
                        h.clone(),
                        masked_window_mean(h.clone(), &real_f, POOL_SHORT),
                        masked_window_mean(h, &real_f, POOL_LONG),
                        masked_window_mean(lex_tok.clone(), &real_f, POOL_SHORT),
                        masked_window_max(lex_tok, &real, &real_f, POOL_SHORT),
                    ],
                    2,
                );
                let features = self.gelu.forward(fc.forward(norm.forward(features)));
                Some(head.forward(features).reshape([n, len]) * real.float())
            }
            _ => None,
        };
        ChunkEncoding {
            syn,
            lex,
            chunk_real,
            pos,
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
    ) -> (Tensor<2>, Tensor<3>, Tensor<3>) {
        let [n, len] = real.dims();
        // A pair is real if either token is.
        let pair_real = real
            .clone()
            .slice([0..n, 0..len - 1])
            .bool_or(real.clone().slice([0..n, 1..len]));
        let pair_f = pair_real.clone().float().reshape([n, len - 1, 1]);

        let pairs = self
            .lex_conv
            .forward(embedded.clone().swap_dims(1, 2))
            .swap_dims(1, 2);
        let pairs = self.lex_norm1.forward(self.gelu.forward(pairs)) * pair_f.clone();
        let pairs = self.gelu.forward(self.lex_fc.forward(pairs)) * pair_f.clone();

        let mean = masked_mean(pairs.clone(), pair_f.clone());
        // The first pair stays live so a fully padded chunk has something to take the max of.
        let max = masked_max(pairs.clone(), with_first_on(pair_real));
        let chunk = self
            .lex_chunk_norm
            .forward(Tensor::cat(vec![mean, max], 1) * chunk_real.clone());
        (chunk, pair_f, pairs)
    }

    fn hidden(&self) -> usize {
        self.chunk_head.weight.dims()[0]
    }

    fn lex_width(&self) -> usize {
        self.lex_chunk_norm.gamma.dims()[0]
    }
}

/// Spread per-pair features `[n, len - 1, c]` onto tokens `[n, len, c]`: token `t` averages the
/// real pairs `(t - 1, t)` and `(t, t + 1)`; padding is zero.
fn align_pairs_to_tokens(pairs: Tensor<3>, pair_f: Tensor<3>, real_f: &Tensor<3>) -> Tensor<3> {
    let [n, _, c] = pairs.dims();
    let device = pairs.device();
    let edge = Tensor::<3>::zeros([n, 1, c], &device);
    let edge_f = Tensor::<3>::zeros([n, 1, 1], &device);

    let left = Tensor::cat(vec![edge.clone(), pairs.clone()], 1);
    let right = Tensor::cat(vec![pairs, edge], 1);
    let left_f = Tensor::cat(vec![edge_f.clone(), pair_f.clone()], 1);
    let right_f = Tensor::cat(vec![pair_f, edge_f], 1);
    (left + right) / (left_f + right_f).clamp_min(1.0) * real_f.clone()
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
        // `summary.json` of the conv_lex run reports 2,443,973 parameters.
        let model = ConvLexConfig::new().init(&flex());
        assert_eq!(model.num_params(), 2_443_973);
        // The per-token head adds a layer norm over 5 * 128 channels, a 640 -> 128 layer and a
        // 128 -> 1 layer.
        let with_pos = ConvLexConfig::new().with_pos_head(true).init(&flex());
        assert_eq!(
            with_pos.num_params(),
            2_443_973 + 2 * 640 + 640 * 128 + 128 + 128 + 1
        );
    }

    #[test]
    fn shapes_masks_and_finiteness() {
        let cfg = small().with_pos_head(true);
        let model = cfg.init(&flex());
        // Doc 0: 1.5 chunks of real tokens. Doc 1: nothing real (the slot-0 clamp case).
        let out = model.forward(ids(&cfg, &[12, 0], 3, 8));
        assert_eq!(out.doc_logits.dims(), [2]);
        assert_eq!(out.chunk_logits.dims(), [2, 3]);
        assert_eq!(out.pos_logits.as_ref().unwrap().dims(), [2, 3, 8]);

        let mask: Vec<bool> = out.chunk_mask.into_data().try_to_vec().unwrap();
        assert_eq!(mask, vec![true, true, false, true, false, false]);

        let doc: Vec<f32> = out.doc_logits.into_data().try_to_vec().unwrap();
        let chunks: Vec<f32> = out.chunk_logits.into_data().try_to_vec().unwrap();
        let pos: Vec<f32> = out.pos_logits.unwrap().into_data().try_to_vec().unwrap();
        for values in [&doc, &chunks, &pos] {
            assert!(values.iter().all(|v| v.is_finite()), "{values:?}");
        }
        // Padding is never scored: the whole empty document and the pad tail of doc 0.
        assert!(pos[3 * 8..].iter().all(|&v| v == 0.0));
        assert!(pos[12..3 * 8].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_document_does_not_depend_on_its_batch_neighbours_or_trailing_padding() {
        let cfg = small().with_pos_head(true);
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
        let cfg = small().with_pos_head(true);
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
            let chunk: Vec<f32> = out.chunk_logits.into_data().try_to_vec().unwrap();
            let pos: Vec<f32> = out.pos_logits.unwrap().into_data().try_to_vec().unwrap();
            for values in [&doc, &chunk, &pos] {
                assert!(values.iter().all(|v| v.is_finite()), "{what}: {values:?}");
            }
        }
    }

    #[test]
    fn without_a_pos_head_there_are_no_pos_logits() {
        let cfg = small();
        let out = cfg.init(&flex()).forward(ids(&cfg, &[5], 1, 8));
        assert!(out.pos_logits.is_none());
    }
}
