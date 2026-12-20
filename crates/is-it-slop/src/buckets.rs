//! The chunk head's 15 ordered AI-fraction buckets: bucket `b` stands for an AI fraction of
//! `b / 14`. Both the chunk scores and the CRF's chunk priors read them.

/// Number of AI-fraction buckets the chunk head predicts.
pub(crate) const BUCKETS: usize = 15;

/// AI fraction bucket `b` stands for, `b / (BUCKETS - 1)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "bucket index 0..BUCKETS fits f64 exactly"
)]
pub(crate) const fn center(b: usize) -> f64 {
    (b as f64) / ((BUCKETS - 1) as f64)
}

/// Softmax over one chunk's bucket logits.
pub(crate) fn softmax(logits: &[f32; BUCKETS]) -> [f64; BUCKETS] {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ex = [0.0_f64; BUCKETS];
    let mut sum = 0.0_f64;
    for (dst, &v) in ex.iter_mut().zip(logits) {
        let e = f64::from(v - max_l).exp();
        *dst = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for v in &mut ex {
        *v *= inv;
    }
    ex
}

/// Expected AI fraction `sum_b softmax(logits)[b] * (b / 14)`.
pub(crate) fn expected_ai_fraction(logits: &[f32; BUCKETS]) -> f32 {
    let mut acc = 0.0_f64;
    for (b, &p) in softmax(logits).iter().enumerate() {
        acc += p * center(b);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "probability in [0, 1] fits f32"
    )]
    let out = acc.clamp(0.0, 1.0) as f32;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expectation_spans_zero_to_one() {
        let mut hu = [-20.0_f32; BUCKETS];
        hu[0] = 20.0;
        let mut ai = [-20.0_f32; BUCKETS];
        ai[BUCKETS - 1] = 20.0;
        assert!(expected_ai_fraction(&hu) < 1e-5);
        assert!(expected_ai_fraction(&ai) > 1.0 - 1e-5);
    }
}
