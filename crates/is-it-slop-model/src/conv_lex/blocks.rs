//! The layers [`ConvLex`](super::ConvLex) is built from, and the masked reductions they share.
//!
//! Field names match the `PyTorch` modules in the training code (`embedder.embed`, `blocks.0.dw`,
//! `chunk_pool.proj`, ...) so a `PyTorch` state dict loads without renaming any key.

use std::fmt::Write as _;

use burn::{
    module::Module,
    nn::{
        Embedding, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{
        Bool, DType, Device, Int, Tensor, TensorData,
        activation::softmax,
        module::{avg_pool1d, max_pool1d},
        ops::{AvgPoolOptions, MaxPoolOptions},
    },
};

/// What masked-out positions are filled with before a max or softmax: finite, as in the `PyTorch`
/// reference, so a fully masked row stays finite.
pub(super) const MASK_FILL: f32 = -1e4;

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

/// Whether `device` is Burn's pure-Rust CPU `Flex` backend, checked without naming `Device::flex()`
/// so `is-it-slop-model` compiles even when `burn/flex` is not enabled.
fn is_flex_device(device: &Device) -> bool {
    struct PrefixMatch {
        matched: usize,
        mismatch: bool,
    }
    impl std::fmt::Write for PrefixMatch {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            const PREFIX: &[u8] = b"Flex(";
            for &b in s.as_bytes() {
                if self.matched < PREFIX.len() {
                    if b == PREFIX[self.matched] {
                        self.matched += 1;
                    } else {
                        self.mismatch = true;
                        return Err(std::fmt::Error);
                    }
                }
            }
            Ok(())
        }
    }
    let mut matcher = PrefixMatch {
        matched: 0,
        mismatch: false,
    };
    let _ = write!(&mut matcher, "{:?}", device.as_dispatch());
    !matcher.mismatch && matcher.matched == 5
}

/// Apply `GELU`, using a single-pass in-place rational `erf` on Flex (Abramowitz & Stegun 7.1.28,
/// max error < 1e-6 over all finite `f32`). `burn-flex`'s built-in `gelu` calls scalar
/// `libm::erff`, and expressing the polynomial as separate tensor ops allocates temporaries that
/// thrash L3 cache on multi-chunk documents across many threads. Accelerators keep Burn's built-in
/// `Gelu`, which fuses into a single GPU kernel.
pub(super) fn fast_gelu<const D: usize>(gelu: &Gelu, x: Tensor<D>) -> Tensor<D> {
    let device = x.device();
    if is_flex_device(&device) && x.dtype() == DType::F32 {
        debug_assert!(!gelu.approximate, "fast_gelu implements exact GELU");
        let mut data = x.into_data();
        if let Ok(slice) = data.as_mut_slice::<f32>() {
            for value in slice {
                let v = *value;
                let abs_v = v.abs();
                let t = abs_v * std::f32::consts::FRAC_1_SQRT_2;
                let p = (((((0.000_043_063_8_f32 * t + 0.000_276_567_2_f32) * t
                    + 0.000_152_014_3_f32)
                    * t
                    + 0.009_270_527_f32)
                    * t
                    + 0.042_282_01_f32)
                    * t
                    + 0.070_523_076_f32)
                    * t
                    + 1.0_f32;
                let p2 = p * p;
                let p4 = p2 * p2;
                let p8 = p4 * p4;
                let p16 = p8 * p8;
                let erf_abs = 1.0_f32 - 1.0_f32 / p16;
                *value = (0.5_f32 * v) + (0.5_f32 * abs_v) * erf_abs;
            }
            return Tensor::from_data(data, &device);
        }
        return gelu.forward(Tensor::from_data(data, &device));
    }
    gelu.forward(x)
}

/// Window of the local pools in the per-token head: short and long averages plus a short max.
pub(super) const POOL_SHORT: usize = 31;
pub(super) const POOL_LONG: usize = 63;

/// Build the `[n, len, 5 * channels]` per-token feature tensor:
/// `[h, mean_31(h), mean_63(h), mean_31(lex_tok), max_31(lex_tok)]`, where `lex_tok` spreads
/// per-pair features `lex_pairs` `[n, len - 1, channels]` onto tokens.
///
/// `h` must already be zeroed on padding (`* real_f`) and `lex_pairs` zeroed on non-real pairs
/// (`* pair_f`).
///
/// On Flex (`f32`), fuses pair-to-token alignment and all four pools into a single allocation,
/// processing one chunk at a time so working buffers stay in L2 cache even at 24 rayon threads
/// (prefix sums for the means, van Herk / Gil-Werman block prefix+suffix for the O(1) window-31
/// max). On accelerators, aligns pairs with `cat` and runs native `avg_pool1d` / `max_pool1d` via
/// [`masked_window_pools`].
pub(super) fn build_pos_features(
    h: Tensor<3>,
    lex_pairs: Tensor<3>,
    pair_f: Tensor<3>,
    real: &Tensor<2, Bool>,
    real_f: &Tensor<3>,
) -> Tensor<3> {
    let device = h.device();
    if is_flex_device(&device) && h.dtype() == DType::F32 {
        return build_pos_features_flex(h, lex_pairs, real, &device);
    }
    let lex_tok = align_pairs_to_tokens(lex_pairs, pair_f, real_f);
    let (w_h31, w_h63, w_l31, w_max) = masked_window_pools(&h, lex_tok, real, real_f);
    Tensor::cat(vec![h, w_h31, w_h63, w_l31, w_max], 2)
}

/// Spread per-pair features `[n, len - 1, c]` onto tokens `[n, len, c]`: token `t` averages the
/// real pairs `(t - 1, t)` and `(t, t + 1)`; padding is zero.
fn align_pairs_to_tokens(pairs: Tensor<3>, pair_f: Tensor<3>, real_f: &Tensor<3>) -> Tensor<3> {
    let [n, _, c] = pairs.dims();
    let device = pairs.device();
    let dtype = pairs.dtype();
    let edge = Tensor::<3>::zeros([n, 1, c], (&device, dtype));
    let edge_f = Tensor::<3>::zeros([n, 1, 1], (&device, dtype));

    let left = Tensor::cat(vec![edge.clone(), pairs.clone()], 1);
    let right = Tensor::cat(vec![pairs, edge], 1);
    let left_f = Tensor::cat(vec![edge_f.clone(), pair_f.clone()], 1);
    let right_f = Tensor::cat(vec![pair_f, edge_f], 1);
    (left + right) / (left_f + right_f).clamp_min(1.0) * real_f.clone()
}

/// Single-allocation, L2-resident Flex implementation of [`build_pos_features`].
fn build_pos_features_flex(
    h: Tensor<3>,
    lex_pairs: Tensor<3>,
    real: &Tensor<2, Bool>,
    device: &Device,
) -> Tensor<3> {
    const {
        assert!(
            POOL_SHORT > 0 && POOL_SHORT % 2 == 1,
            "POOL_SHORT must be a positive odd window"
        );
        assert!(
            POOL_LONG % 2 == 1 && POOL_LONG > POOL_SHORT,
            "POOL_LONG must be odd and wider than POOL_SHORT"
        );
    }
    let [n, len, channels] = h.dims();
    let pair_len = len - 1;
    let r_short = POOL_SHORT / 2;
    let r_long = POOL_LONG / 2;
    let mask_fill = MASK_FILL;

    let h_data = h.into_data();
    let pairs_data = lex_pairs.into_data();
    let real_vec: Vec<bool> = real
        .clone()
        .into_data()
        .try_into_vec()
        .expect("real mask is bool");
    let h_slice = h_data.as_slice::<f32>().expect("h is f32");
    let pairs_slice = pairs_data.as_slice::<f32>().expect("lex_pairs is f32");

    let out_stride = 5 * channels;
    let mut out = vec![0.0_f32; n * len * out_stride];

    // Reused per-chunk scratch buffers (fit inside per-core L2 cache).
    let padded_len = len + 2 * r_short;
    let buf_rows = padded_len.max(len + 1);
    let mut buf_a = vec![0.0_f32; buf_rows * channels];
    let mut buf_b = vec![0.0_f32; padded_len * channels];
    let mut lex_c = vec![0.0_f32; len * channels];
    let mut cnt_ps = vec![0_u32; len + 1];
    let mut inv_short = vec![0.0_f32; len];
    let mut inv_long = vec![0.0_f32; len];

    for chunk in 0..n {
        let real_c = &real_vec[chunk * len..(chunk + 1) * len];
        let h_c = &h_slice[chunk * len * channels..(chunk + 1) * len * channels];
        let pairs_c = &pairs_slice[chunk * pair_len * channels..(chunk + 1) * pair_len * channels];
        let out_c = &mut out[chunk * len * out_stride..(chunk + 1) * len * out_stride];

        // Prefix sum of real-token counts.
        cnt_ps[0] = 0;
        for t in 0..len {
            cnt_ps[t + 1] = cnt_ps[t] + u32::from(real_c[t]);
        }
        if cnt_ps[len] == 0 {
            continue;
        }
        // Align per-pair features onto tokens in L2 scratch: for any real token `t`, every
        // adjacent pair touching `t` is real (`real[t] || real[neighbour] == true`), so edge
        // tokens copy their one pair and interior tokens average their two pairs; padding is 0.
        for t in 0..len {
            let dst = &mut lex_c[t * channels..(t + 1) * channels];
            if !real_c[t] {
                dst.fill(0.0_f32);
            } else if t == 0 {
                dst.copy_from_slice(&pairs_c[..channels]);
            } else if t == pair_len {
                dst.copy_from_slice(&pairs_c[(pair_len - 1) * channels..pair_len * channels]);
            } else {
                let left = &pairs_c[(t - 1) * channels..t * channels];
                let right = &pairs_c[t * channels..(t + 1) * channels];
                #[expect(
                    clippy::manual_midpoint,
                    reason = "auto-vectorizes over finite activations without midpoint's overflow branch"
                )]
                for j in 0..channels {
                    dst[j] = 0.5_f32 * (left[j] + right[j]);
                }
            }
        }
        for t in 0..len {
            if real_c[t] {
                let lo_s = t.saturating_sub(r_short);
                let hi_s = (t + r_short + 1).min(len);
                let lo_l = t.saturating_sub(r_long);
                let hi_l = (t + r_long + 1).min(len);
                inv_short[t] = 1.0_f32 / (cnt_ps[hi_s] - cnt_ps[lo_s]).max(1) as f32;
                inv_long[t] = 1.0_f32 / (cnt_ps[hi_l] - cnt_ps[lo_l]).max(1) as f32;
            }
        }

        // Prefix sum of `h` into `buf_a[0..(len + 1) * channels]`, then emit slots 0, 1, 2.
        buf_a[..channels].fill(0.0_f32);
        for t in 0..len {
            let (prev, rest) = buf_a[t * channels..(t + 2) * channels].split_at_mut(channels);
            let src = &h_c[t * channels..(t + 1) * channels];
            for j in 0..channels {
                rest[j] = prev[j] + src[j];
            }
        }
        for t in 0..len {
            if !real_c[t] {
                continue;
            }
            let dst = &mut out_c[t * out_stride..(t + 1) * out_stride];
            dst[..channels].copy_from_slice(&h_c[t * channels..(t + 1) * channels]);

            let lo_s = t.saturating_sub(r_short) * channels;
            let hi_s = (t + r_short + 1).min(len) * channels;
            let inv_s = inv_short[t];
            let ps_lo_s = &buf_a[lo_s..lo_s + channels];
            let ps_hi_s = &buf_a[hi_s..hi_s + channels];
            let dst_s = &mut dst[channels..2 * channels];
            for j in 0..channels {
                dst_s[j] = (ps_hi_s[j] - ps_lo_s[j]) * inv_s;
            }

            let lo_l = t.saturating_sub(r_long) * channels;
            let hi_l = (t + r_long + 1).min(len) * channels;
            let inv_l = inv_long[t];
            let ps_lo_l = &buf_a[lo_l..lo_l + channels];
            let ps_hi_l = &buf_a[hi_l..hi_l + channels];
            let dst_l = &mut dst[2 * channels..3 * channels];
            for j in 0..channels {
                dst_l[j] = (ps_hi_l[j] - ps_lo_l[j]) * inv_l;
            }
        }

        // Reuse `buf_a` for prefix sum of `lex_tok`, then emit slot 3.
        buf_a[..channels].fill(0.0_f32);
        for t in 0..len {
            let (prev, rest) = buf_a[t * channels..(t + 2) * channels].split_at_mut(channels);
            let src = &lex_c[t * channels..(t + 1) * channels];
            for j in 0..channels {
                rest[j] = prev[j] + src[j];
            }
        }
        for t in 0..len {
            if !real_c[t] {
                continue;
            }
            let lo_s = t.saturating_sub(r_short) * channels;
            let hi_s = (t + r_short + 1).min(len) * channels;
            let inv_s = inv_short[t];
            let ps_lo = &buf_a[lo_s..lo_s + channels];
            let ps_hi = &buf_a[hi_s..hi_s + channels];
            let dst = &mut out_c[t * out_stride + 3 * channels..t * out_stride + 4 * channels];
            for j in 0..channels {
                dst[j] = (ps_hi[j] - ps_lo[j]) * inv_s;
            }
        }

        // van Herk / Gil-Werman O(1) centered window-31 max over `lex_tok` (with MASK_FILL pad).
        // `buf_a` holds block-wise prefix maxes, `buf_b` holds block-wise suffix maxes.
        for i in 0..padded_len {
            let valid = i >= r_short && i < r_short + len && real_c[i - r_short];
            if i % POOL_SHORT == 0 {
                let dst = &mut buf_a[i * channels..(i + 1) * channels];
                if valid {
                    let t = i - r_short;
                    dst.copy_from_slice(&lex_c[t * channels..(t + 1) * channels]);
                } else {
                    dst.fill(mask_fill);
                }
            } else {
                let (prev, cur) =
                    buf_a[(i - 1) * channels..(i + 1) * channels].split_at_mut(channels);
                if valid {
                    let t = i - r_short;
                    let src = &lex_c[t * channels..(t + 1) * channels];
                    for j in 0..channels {
                        cur[j] = prev[j].max(src[j]);
                    }
                } else {
                    for j in 0..channels {
                        cur[j] = prev[j].max(mask_fill);
                    }
                }
            }
        }
        for i in (0..padded_len).rev() {
            let valid = i >= r_short && i < r_short + len && real_c[i - r_short];
            if i == padded_len - 1 || (i + 1) % POOL_SHORT == 0 {
                let dst = &mut buf_b[i * channels..(i + 1) * channels];
                if valid {
                    let t = i - r_short;
                    dst.copy_from_slice(&lex_c[t * channels..(t + 1) * channels]);
                } else {
                    dst.fill(mask_fill);
                }
            } else {
                let (cur, next) = buf_b[i * channels..(i + 2) * channels].split_at_mut(channels);
                if valid {
                    let t = i - r_short;
                    let src = &lex_c[t * channels..(t + 1) * channels];
                    for j in 0..channels {
                        cur[j] = next[j].max(src[j]);
                    }
                } else {
                    for j in 0..channels {
                        cur[j] = next[j].max(mask_fill);
                    }
                }
            }
        }
        for t in 0..len {
            if !real_c[t] {
                continue;
            }
            let suf = &buf_b[t * channels..(t + 1) * channels];
            let pre = &buf_a[(t + 2 * r_short) * channels..(t + 2 * r_short + 1) * channels];
            let dst = &mut out_c[t * out_stride + 4 * channels..(t + 1) * out_stride];
            for j in 0..channels {
                dst[j] = suf[j].max(pre[j]);
            }
        }
    }

    Tensor::from_data(TensorData::new(out, [n, len, out_stride]), device)
}

/// Accelerator path for the four local per-token window pools.
///
/// Uses Burn's `avg_pool1d` / `max_pool1d` (much faster on GPU than `burn-cubecl`'s sequential
/// `cumsum` kernel), sharing the short-window real-token count between `h` and `lex_tok`.
fn masked_window_pools(
    h: &Tensor<3>,
    lex_tok: Tensor<3>,
    real: &Tensor<2, Bool>,
    real_f: &Tensor<3>,
) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
    let avg = |t: Tensor<3>, window: usize| {
        let options = AvgPoolOptions::new([window])
            .with_stride([1])
            .with_padding([window / 2]);
        avg_pool1d(t.swap_dims(1, 2), options).swap_dims(1, 2) * window as f32
    };

    let inv_short = real_f.clone() / avg(real_f.clone(), POOL_SHORT).clamp_min(1.0);
    let inv_long = real_f.clone() / avg(real_f.clone(), POOL_LONG).clamp_min(1.0);

    // `h` and `lex_tok` are already zeroed on padding.
    let w_h31 = avg(h.clone(), POOL_SHORT) * inv_short.clone();
    let w_h63 = avg(h.clone(), POOL_LONG) * inv_long;
    let w_l31 = avg(lex_tok.clone(), POOL_SHORT) * inv_short;

    let [n, len, channels] = lex_tok.dims();
    let filled = lex_tok.mask_fill(
        real.clone()
            .bool_not()
            .reshape([n, len, 1])
            .expand([n, len, channels]),
        MASK_FILL,
    );
    let max_options = MaxPoolOptions::new([POOL_SHORT])
        .with_stride([1])
        .with_padding([POOL_SHORT / 2]);
    let w_max = max_pool1d(filled.swap_dims(1, 2), max_options).swap_dims(1, 2) * real_f.clone();

    (w_h31, w_h63, w_l31, w_max)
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
        let h = self.pw2.forward(fast_gelu(&self.gelu, self.pw1.forward(h)));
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
        real_f: &Tensor<3>,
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

        let mean = masked_mean(x.clone(), real_f.clone());
        let max = masked_max(x, safe_real);

        let pooled = Tensor::cat(vec![attended, mean, max], 1) * chunk_real.clone();
        self.norm
            .forward(fast_gelu(&self.gelu, self.proj.forward(pooled)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flex_device_is_detected_without_flex_feature_on_lib() {
        assert!(is_flex_device(&Device::flex()));
    }
}
