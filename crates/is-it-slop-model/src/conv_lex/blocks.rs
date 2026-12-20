//! The layers [`ConvLex`](super::ConvLex) is built from, and the masked reductions they share.
//!
//! Field names match the `PyTorch` modules in the training code (`embedder.embed`, `blocks.0.dw`,
//! `chunk_pool.proj`, ...) so a `PyTorch` state dict loads without renaming any key.

use burn::{
    module::Module,
    nn::{
        Embedding, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{
        Bool, Device, Int, Tensor,
        activation::softmax,
        module::{avg_pool1d, max_pool1d},
        ops::{AvgPoolOptions, MaxPoolOptions},
    },
};

/// What masked-out positions are filled with before a max or softmax: finite, as in the `PyTorch`
/// reference, so a fully masked row stays finite.
pub(super) const MASK_FILL: f64 = -1e4;

/// Convolution width of the syntactic branch's depthwise convolutions.
const KERNEL: usize = 5;

/// Dilations of the four syntactic blocks; together they see 61 tokens.
pub(super) const DILATIONS: [usize; 4] = [1, 2, 4, 8];

pub(super) fn i64_dim(value: usize) -> i64 {
    i64::try_from(value).expect("model dimensions fit in i64")
}

/// `mask` with its first position forced on, so a fully padded row still reduces over one slot.
pub(super) fn with_first_on(mask: Tensor<2, Bool>) -> Tensor<2, Bool> {
    let [n, len] = mask.dims();
    let first = Tensor::<1, Int>::arange(0..i64_dim(len), &mask.device())
        .equal_elem(0)
        .reshape([1, len])
        .expand([n, len]);
    mask.bool_or(first)
}

/// Mean of `x` `[n, len, d]` over the positions `keep_f` `[n, len, 1]` marks with 1; `[n, d]`.
pub(super) fn masked_mean(x: Tensor<3>, keep_f: Tensor<3>) -> Tensor<2> {
    let [n, _, d] = x.dims();
    let total = (x * keep_f.clone()).sum_dim(1);
    let count = keep_f.sum_dim(1).clamp_min(1.0);
    (total / count).reshape([n, d])
}

/// Population standard deviation of `x` `[n, len, d]` around `mean` `[n, d]` over `keep_f`
/// `[n, len, 1]`, floored at `sqrt(1e-6)` so single-slot documents stay smooth and finite; `[n,
/// d]`.
pub(super) fn masked_std(x: Tensor<3>, mean: Tensor<2>, keep_f: Tensor<3>) -> Tensor<2> {
    let [n, _, d] = x.dims();
    let diff = x - mean.reshape([n, 1, d]);
    let var = (diff.clone() * diff * keep_f.clone()).sum_dim(1) / keep_f.sum_dim(1).clamp_min(1.0);
    var.clamp_min(1e-6).sqrt().reshape([n, d])
}

/// Max of `x` `[n, len, d]` over the positions `keep` `[n, len]` marks; `[n, d]`.
pub(super) fn masked_max(x: Tensor<3>, keep: Tensor<2, Bool>) -> Tensor<2> {
    let [n, len, d] = x.dims();
    x.mask_fill(
        keep.bool_not().reshape([n, len, 1]).expand([n, len, d]),
        MASK_FILL,
    )
    .max_dim(1)
    .reshape([n, d])
}

/// Window of the local pools in the per-token head: short and long averages plus a short max.
pub(super) const POOL_SHORT: usize = 31;
pub(super) const POOL_LONG: usize = 63;

/// Centered average of `x` `[n, len, c]` over `window` positions, counting only the real ones
/// (`real_f` `[n, len, 1]`); padding comes out zero.
pub(super) fn masked_window_mean(x: Tensor<3>, real_f: &Tensor<3>, window: usize) -> Tensor<3> {
    let pool = |t: Tensor<3>| {
        let options = AvgPoolOptions::new([window])
            .with_stride([1])
            .with_padding([window / 2]);
        avg_pool1d(t.swap_dims(1, 2), options).swap_dims(1, 2) * window as f32
    };
    let total = pool(x * real_f.clone());
    let count = pool(real_f.clone()).clamp_min(1.0);
    total / count * real_f.clone()
}

/// Centered max of `x` `[n, len, c]` over `window` positions, ignoring padding (`real`
/// `[n, len]`); padding comes out zero.
pub(super) fn masked_window_max(
    x: Tensor<3>,
    real: &Tensor<2, Bool>,
    real_f: &Tensor<3>,
    window: usize,
) -> Tensor<3> {
    let [n, len, c] = x.dims();
    let filled = x.mask_fill(
        real.clone()
            .bool_not()
            .reshape([n, len, 1])
            .expand([n, len, c]),
        MASK_FILL,
    );
    let options = MaxPoolOptions::new([window])
        .with_stride([1])
        .with_padding([window / 2]);
    max_pool1d(filled.swap_dims(1, 2), options).swap_dims(1, 2) * real_f.clone()
}

/// Token embedding table; the last row is padding.
#[derive(Module, Debug)]
pub(super) struct TokenEmbedder {
    pub(super) embed: Embedding,
}

/// A residual depthwise-separable convolution block: layer norm, a dilated depthwise convolution
/// over positions, then a channel-mixing MLP. Padding is re-zeroed after every step.
#[derive(Module, Debug)]
pub(super) struct DsConvBlock {
    norm: LayerNorm,
    dw: Conv1d,
    pw1: Linear,
    pw2: Linear,
    gelu: Gelu,
}

impl DsConvBlock {
    pub(super) fn new(channels: usize, dilation: usize, device: &Device) -> Self {
        let pad = (KERNEL - 1) * dilation / 2;
        Self {
            norm: LayerNormConfig::new(channels).init(device),
            dw: Conv1dConfig::new(channels, channels, KERNEL)
                .with_padding(PaddingConfig1d::Explicit(pad, pad))
                .with_dilation(dilation)
                .with_groups(channels)
                .init(device),
            pw1: LinearConfig::new(channels, channels * 2).init(device),
            pw2: LinearConfig::new(channels * 2, channels).init(device),
            gelu: Gelu::new(),
        }
    }

    /// `x` and the result are `[n, len, channels]`; `mask_f` is `[n, len, 1]`.
    pub(super) fn forward(&self, x: Tensor<3>, mask_f: &Tensor<3>) -> Tensor<3> {
        let h = self.norm.forward(x.clone()) * mask_f.clone();
        let h = self.dw.forward(h.swap_dims(1, 2)).swap_dims(1, 2) * mask_f.clone();
        let h = self.pw2.forward(self.gelu.forward(self.pw1.forward(h)));
        (x + h) * mask_f.clone()
    }
}

/// Pools the positions of each chunk into one vector from three views: attention, mean and max.
#[derive(Module, Debug)]
pub(super) struct DistributionalChunkPool {
    pos_attend: Linear,
    proj: Linear,
    norm: LayerNorm,
    gelu: Gelu,
}

impl DistributionalChunkPool {
    pub(super) fn new(in_dim: usize, out_dim: usize, device: &Device) -> Self {
        Self {
            pos_attend: LinearConfig::new(in_dim, 1).init(device),
            proj: LinearConfig::new(in_dim * 3, out_dim).init(device),
            norm: LayerNormConfig::new(out_dim).init(device),
            gelu: Gelu::new(),
        }
    }

    /// `x` is `[n, len, d]`, `real` marks real positions `[n, len]`, `chunk_real` marks chunks
    /// holding any real position `[n]`. Returns `[n, out_dim]`.
    pub(super) fn forward(
        &self,
        x: Tensor<3>,
        real: &Tensor<2, Bool>,
        chunk_real: &Tensor<2>,
    ) -> Tensor<2> {
        let [n, len, d] = x.dims();
        // A fully padded chunk keeps one live slot so its softmax and max stay finite.
        let safe_real = with_first_on(real.clone());

        let weights = self
            .pos_attend
            .forward(x.clone())
            .reshape([n, len])
            .mask_fill(safe_real.clone().bool_not(), MASK_FILL);
        let weights = softmax(weights, 1).reshape([n, len, 1]);
        let attended = (x.clone() * weights).sum_dim(1).reshape([n, d]);

        let mean = masked_mean(x.clone(), real.clone().float().reshape([n, len, 1]));
        let max = masked_max(x, safe_real);

        let pooled = Tensor::cat(vec![attended, mean, max], 1) * chunk_real.clone();
        self.norm
            .forward(self.gelu.forward(self.proj.forward(pooled)))
    }
}
