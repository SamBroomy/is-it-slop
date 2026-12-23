//! The per-token provenance view: 3-state Potts CRF decoding, sentence-aligned snapping,
//! continuous marginal AI probabilities, provenance shares, and labelled spans.
//!
//! Each token receives a 3-class provenance state: [`SpanLabel::Human`], [`SpanLabel::AiAssisted`]
//! or [`SpanLabel::Ai`]. Per-token logits and
//! triangular-projected 15-bucket chunk log-priors feed a calibrated multinomial unary score,
//! decoded with an exact 3-state linear-chain Potts CRF whose transition penalty is relaxed by
//! the chunk mixed-authorship head, snapped to sentence boundaries by majority vote, and cleaned
//! with a minimum-run merge.

use core::{fmt, ops::Range};
use std::collections::BTreeSet;

use is_it_slop_preprocessing::encoder::TokenSpan;

use crate::{
    buckets::{self, BUCKETS},
    model::{CRF_GAMMA, CRF_LAMBDA, CRF_MIN_RUN, CRF_UNARY_BIAS, CRF_UNARY_WEIGHT},
};

/// Exact triangular basis projecting 15 ordered AI-fraction buckets onto `[human, ai_assisted,
/// ai]`.
const PHI_15X3: [[f64; 3]; BUCKETS] = {
    let mut out = [[0.0; 3]; BUCKETS];
    let mut b = 0;
    while b < BUCKETS {
        let x = buckets::center(b);
        let p0 = 1.0 - 2.0 * x;
        let p1 = 1.0 - 2.0 * (x - 0.5).abs();
        let p2 = 2.0 * x - 1.0;
        out[b][0] = if p0 > 0.0 { p0 } else { 0.0 };
        out[b][1] = if p1 > 0.0 { p1 } else { 0.0 };
        out[b][2] = if p2 > 0.0 { p2 } else { 0.0 };
        b += 1;
    }
    out
};

/// The fraction of a document's tokens decoded as AI-generated, AI-assisted, or human-written.
///
/// The three shares add up to 1.0 (up to rounding). A document with no tokens has no decoded
/// sentences to share out, so all three are 0.0.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TokenShares {
    ai: f32,
    ai_assisted: f32,
    human: f32,
}

impl TokenShares {
    /// Fraction of tokens decoded as AI-generated.
    #[must_use]
    pub const fn ai(&self) -> f32 {
        self.ai
    }

    /// Fraction of tokens decoded as AI-assisted (lightly to moderately rewritten).
    #[must_use]
    pub const fn ai_assisted(&self) -> f32 {
        self.ai_assisted
    }

    /// Fraction of tokens decoded as human-written.
    #[must_use]
    pub const fn human(&self) -> f32 {
        self.human
    }
}

impl fmt::Display for TokenShares {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AI {:.1}%, AI-assisted {:.1}%, human {:.1}%",
            self.ai * 100.0,
            self.ai_assisted * 100.0,
            self.human * 100.0
        )
    }
}

/// What a [`Span`] reads as.
///
/// `Display` prints the reader-facing label (`AI`, `AI-assisted`, `Human`), as it does for
/// [`Classification`](crate::Classification); [`as_str`](Self::as_str) is the machine name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum SpanLabel {
    /// AI-generated prose.
    Ai,
    /// Human writing substantially rewritten or polished by AI.
    AiAssisted,
    /// Human-written prose, including light grammar or spelling edits.
    Human,
}

impl SpanLabel {
    const fn from_state(state: u8) -> Self {
        match state {
            2 => Self::Ai,
            1 => Self::AiAssisted,
            _ => Self::Human,
        }
    }

    /// The machine name: `ai`, `ai_assisted` or `human`, as serde spells it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ai => "ai",
            Self::AiAssisted => "ai_assisted",
            Self::Human => "human",
        }
    }
}

impl fmt::Display for SpanLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::Ai => "AI",
            Self::AiAssisted => "AI-assisted",
            Self::Human => "Human",
        })
    }
}

/// A sentence from the input scored by its mean pre-CRF per-token AI probability.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SentenceScore<'t> {
    text: &'t str,
    range: Range<usize>,
    tokens: usize,
    ai_probability: f32,
}

impl<'t> SentenceScore<'t> {
    /// The sentence text slice.
    #[must_use]
    pub const fn text(&self) -> &'t str {
        self.text
    }

    /// Byte range into the original input text.
    #[must_use]
    pub const fn range(&self) -> &Range<usize> {
        &self.range
    }

    /// Number of tokens in the sentence.
    #[must_use]
    pub const fn tokens(&self) -> usize {
        self.tokens
    }

    /// Mean pre-CRF per-token AI probability (`0.5 * P(ai_assisted) + P(ai)`) across the sentence.
    #[must_use]
    pub const fn ai_probability(&self) -> f32 {
        self.ai_probability
    }
}

/// Decoded 3-state token sequence, Forward-Backward marginals, and pre-CRF raw token AI scores.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TokenScores {
    /// Continuous CRF marginal expected AI fraction `0.5 * P(ai_assisted) + P(ai)` per token.
    probabilities: Vec<f32>,
    /// Pre-CRF per-token expected AI fraction `0.5 * P_raw(ai_assisted) + P_raw(ai)` per token.
    raw_probabilities: Vec<f32>,
    /// Final decoded 3-state sequence (`0 = Human`, `1 = AiAssisted`, `2 = Ai`).
    states: Vec<u8>,
}

impl TokenScores {
    /// Decode 3-class per-token logits fused with 15-bucket chunk log-priors via the 3-state
    /// Potts CRF, sentence-boundary majority snapping, and minimum-run merging.
    #[must_use]
    pub(crate) fn decode_crf(
        token_logits: &[[f32; 3]],
        chunk_bucket_logits: &[[f32; BUCKETS]],
        chunk_mixed_logits: &[f32],
        chunk_size: usize,
        text: &str,
        spans: &[TokenSpan],
    ) -> Self {
        let n = token_logits.len();
        if n == 0 {
            return Self {
                probabilities: Vec::new(),
                raw_probabilities: Vec::new(),
                states: Vec::new(),
            };
        }
        let chunk_size = chunk_size.max(1);
        let log_priors: Vec<[f64; 3]> = if chunk_bucket_logits.is_empty() {
            vec![[-(3.0_f64.ln()); 3]]
        } else {
            chunk_bucket_logits
                .iter()
                .map(project_buckets_to_log_priors)
                .collect()
        };
        let n_chunks = log_priors.len();

        let mut unary = Vec::with_capacity(n);
        let mut taus = Vec::with_capacity(n);
        for (t, tok) in token_logits.iter().enumerate() {
            let c = (t / chunk_size).min(n_chunks - 1);
            let lp = log_priors[c];
            let t0 = f64::from(tok[0]);
            let t1 = f64::from(tok[1]);
            let t2 = f64::from(tok[2]);
            let lse = lse3(t0, t1, t2);
            let feat = [t0 - lse, t1 - lse, t2 - lse, lp[0], lp[1], lp[2]];
            let mut u = [0.0_f64; 3];
            for s in 0..3 {
                let mut acc = f64::from(CRF_UNARY_BIAS[s]);
                for j in 0..6 {
                    acc += f64::from(CRF_UNARY_WEIGHT[s][j]) * feat[j];
                }
                u[s] = acc;
            }
            unary.push(u);

            let mixed = chunk_mixed_logits
                .get(c.min(chunk_mixed_logits.len().saturating_sub(1)))
                .copied()
                .unwrap_or(0.0);
            let tau = (-f64::from(CRF_LAMBDA) + f64::from(CRF_GAMMA) * f64::from(mixed)).min(0.0);
            taus.push(tau);
        }

        let (mut path, marginals) = crf_viterbi_and_marginals(&unary, &taus);
        if !text.is_empty() && !spans.is_empty() {
            let sent_ranges = sentence_ranges(text, &spans[..spans.len().min(n)]);
            snap_to_sentences(&mut path, &marginals, &sent_ranges);
        }
        merge_short_runs(&mut path, CRF_MIN_RUN);

        let probabilities = marginals
            .iter()
            .map(|m| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "probability in [0, 1] fits f32"
                )]
                let p = (0.5 * m[1] + m[2]).clamp(0.0, 1.0) as f32;
                p
            })
            .collect();

        let raw_probabilities = token_logits
            .iter()
            .map(|tok| {
                let m = tok[0].max(tok[1]).max(tok[2]);
                let e0 = f64::from(tok[0] - m).exp();
                let e1 = f64::from(tok[1] - m).exp();
                let e2 = f64::from(tok[2] - m).exp();
                let inv = 1.0 / (e0 + e1 + e2).max(1e-12);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "probability in [0, 1] fits f32"
                )]
                let p = ((0.5 * e1 + e2) * inv).clamp(0.0, 1.0) as f32;
                p
            })
            .collect();

        Self {
            probabilities,
            raw_probabilities,
            states: path,
        }
    }

    /// Continuous marginal AI probability (`0.5 * P(ai_assisted) + P(ai)`) of each token.
    #[must_use]
    pub(crate) fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }

    /// Pre-CRF mean expected AI fraction across all real tokens, or `0.5` when empty.
    #[must_use]
    pub(crate) fn raw_mean_probability(&self) -> f32 {
        if self.raw_probabilities.is_empty() {
            return 0.5;
        }
        self.raw_probabilities.iter().sum::<f32>() / to_f32(self.raw_probabilities.len())
    }

    /// Top `limit` highest raw AI-scoring sentences (skipping fragments shorter than 4 tokens).
    #[must_use]
    pub(crate) fn top_ai_sentences<'t>(
        &self,
        text: &'t str,
        spans: &[TokenSpan],
        limit: usize,
    ) -> Vec<SentenceScore<'t>> {
        let len = spans.len().min(self.raw_probabilities.len());
        if len == 0 || text.is_empty() || limit == 0 {
            return Vec::new();
        }
        let ranges = sentence_ranges(text, &spans[..len]);
        let mut out: Vec<SentenceScore<'t>> = ranges
            .into_iter()
            .filter(|r| r.len() >= 4)
            .filter_map(|r| {
                let from = spans[r.start].span.start;
                let to = spans[r.end - 1].span.end;
                let slice = text.get(from..to)?;
                let trimmed_start = slice.trim_start();
                let start = from + (slice.len() - trimmed_start.len());
                let trimmed = trimmed_start.trim_end();
                if trimmed.is_empty() {
                    return None;
                }
                let end = start + trimmed.len();
                let mean = self.raw_probabilities[r.clone()].iter().sum::<f32>() / to_f32(r.len());
                Some(SentenceScore {
                    text: trimmed,
                    range: start..end,
                    tokens: r.len(),
                    ai_probability: mean,
                })
            })
            .collect();
        out.sort_by(|a, b| b.ai_probability.total_cmp(&a.ai_probability));
        out.truncate(limit);
        out
    }

    /// Number of tokens.
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.states.len()
    }

    /// Whether the document had no tokens.
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Mean marginal AI probability across all real tokens, or `0.5` when empty.
    #[must_use]
    pub(crate) fn mean_probability(&self) -> f32 {
        if self.is_empty() {
            return 0.5;
        }
        self.probabilities.iter().sum::<f32>() / to_f32(self.len())
    }

    /// Decoded 3-class provenance shares (`ai`, `ai_assisted`, `human`).
    #[must_use]
    pub(crate) fn shares(&self) -> TokenShares {
        if self.is_empty() {
            return TokenShares {
                ai: 0.0,
                ai_assisted: 0.0,
                human: 0.0,
            };
        }
        let mut c0 = 0_usize;
        let mut c1 = 0_usize;
        let mut c2 = 0_usize;
        for &s in &self.states {
            match s {
                2 => c2 += 1,
                1 => c1 += 1,
                _ => c0 += 1,
            }
        }
        let total = to_f32(self.len());
        TokenShares {
            ai: to_f32(c2) / total,
            ai_assisted: to_f32(c1) / total,
            human: to_f32(c0) / total,
        }
    }

    /// Contiguous sentence-aligned runs from the decoded 3-state CRF sequence, mapped to byte
    /// ranges of the raw input.
    #[must_use]
    pub(crate) fn spans<'t>(&self, text: &'t str, tokens: &[TokenSpan]) -> Vec<Span<'t>> {
        let len = tokens.len().min(self.states.len());
        if len == 0 {
            return Vec::new();
        }
        let mut runs = Vec::new();
        let mut start = 0;
        while start < len {
            let state = self.states[start];
            let mut end = start + 1;
            while end < len && self.states[end] == state {
                end += 1;
            }
            let run = &tokens[start..end];
            let from = run[0]
                .span
                .start
                .max(runs.last().map_or(0, |s: &Span<'_>| s.range.end));
            let to = run[run.len() - 1].span.end.max(from);
            runs.push(Span {
                label: SpanLabel::from_state(state),
                text: &text[from..to],
                range: from..to,
                tokens: end - start,
                ai_probability: self.probabilities[start..end].iter().sum::<f32>()
                    / to_f32(end - start),
            });
            start = end;
        }
        runs
    }
}

fn project_buckets_to_log_priors(bucket_logits: &[f32; BUCKETS]) -> [f64; 3] {
    let probs = buckets::softmax(bucket_logits);
    let mut q = [0.0_f64; 3];
    for (b, &p) in probs.iter().enumerate() {
        q[0] += p * PHI_15X3[b][0];
        q[1] += p * PHI_15X3[b][1];
        q[2] += p * PHI_15X3[b][2];
    }
    [
        q[0].clamp(1e-6, 1.0).ln(),
        q[1].clamp(1e-6, 1.0).ln(),
        q[2].clamp(1e-6, 1.0).ln(),
    ]
}

fn lse3(a: f64, b: f64, c: f64) -> f64 {
    let m = a.max(b).max(c);
    m + ((a - m).exp() + (b - m).exp() + (c - m).exp()).ln()
}

fn argmax3(a: f64, b: f64, c: f64) -> u8 {
    if a >= b && a >= c {
        0
    } else if b >= c {
        1
    } else {
        2
    }
}

/// Exact 3-state linear-chain Potts CRF Viterbi decode and Forward-Backward marginals.
fn crf_viterbi_and_marginals(unary: &[[f64; 3]], taus: &[f64]) -> (Vec<u8>, Vec<[f64; 3]>) {
    let n = unary.len();
    let mut bp = vec![[0_u8; 3]; n];
    let mut dp = unary[0];

    for t in 1..n {
        let tau = taus[t];
        let u = unary[t];
        let mut next = [0.0_f64; 3];
        for c in 0..3 {
            let s0 = if c == 0 { dp[0] } else { dp[0] + tau };
            let s1 = if c == 1 { dp[1] } else { dp[1] + tau };
            let s2 = if c == 2 { dp[2] } else { dp[2] + tau };
            let best_prev = argmax3(s0, s1, s2);
            let best_score = match best_prev {
                0 => s0,
                1 => s1,
                _ => s2,
            };
            next[c] = best_score + u[c];
            bp[t][c] = best_prev;
        }
        dp = next;
    }

    let mut path = vec![0_u8; n];
    let mut last = argmax3(dp[0], dp[1], dp[2]);
    path[n - 1] = last;
    for t in (0..n - 1).rev() {
        last = bp[t + 1][usize::from(last)];
        path[t] = last;
    }

    // Forward pass
    let mut alpha = vec![[0.0_f64; 3]; n];
    alpha[0] = unary[0];
    for t in 1..n {
        let tau = taus[t];
        let p = alpha[t - 1];
        let u = unary[t];
        alpha[t] = [
            lse3(p[0], p[1] + tau, p[2] + tau) + u[0],
            lse3(p[0] + tau, p[1], p[2] + tau) + u[1],
            lse3(p[0] + tau, p[1] + tau, p[2]) + u[2],
        ];
    }
    let log_z = lse3(alpha[n - 1][0], alpha[n - 1][1], alpha[n - 1][2]);

    // Backward pass + normalized marginals
    let mut marginals = vec![[0.0_f64; 3]; n];
    let mut beta = [0.0_f64; 3];
    for t in (0..n).rev() {
        let a = alpha[t];
        let l0 = a[0] + beta[0] - log_z;
        let l1 = a[1] + beta[1] - log_z;
        let l2 = a[2] + beta[2] - log_z;
        let norm = lse3(l0, l1, l2);
        marginals[t] = [(l0 - norm).exp(), (l1 - norm).exp(), (l2 - norm).exp()];

        if t > 0 {
            let tau = taus[t];
            let x0 = beta[0] + unary[t][0];
            let x1 = beta[1] + unary[t][1];
            let x2 = beta[2] + unary[t][2];
            beta = [
                lse3(x0, x1 + tau, x2 + tau),
                lse3(x0 + tau, x1, x2 + tau),
                lse3(x0 + tau, x1 + tau, x2),
            ];
        }
    }

    (path, marginals)
}

/// Split token indices into sentence ranges at newlines or terminal punctuation (`.`, `!`, `?`,
/// optionally followed by closing quotes or brackets) followed by whitespace or end-of-text.
fn sentence_ranges(text: &str, spans: &[TokenSpan]) -> Vec<Range<usize>> {
    const fn is_closing(c: char) -> bool {
        matches!(c, '"' | '\'' | ')' | ']' | '\u{201d}' | '\u{2019}')
    }

    let mut ranges = Vec::new();
    let mut start = 0;
    let mut pending_close = false;
    for (i, tok) in spans.iter().enumerate() {
        let seg = text.get(tok.span.clone()).unwrap_or("");
        let tail = text.get(tok.span.end..).unwrap_or("");
        let next_ch = tail.chars().next();
        let trimmed = seg.trim_end();

        let is_break = if seg.contains('\n') {
            pending_close = false;
            true
        } else if pending_close && !trimmed.is_empty() && trimmed.chars().all(is_closing) {
            if next_ch.is_none_or(char::is_whitespace) {
                pending_close = false;
                true
            } else {
                pending_close = next_ch.is_some_and(is_closing);
                false
            }
        } else {
            pending_close = false;
            let core = trimmed.trim_end_matches(is_closing);
            if matches!(core.as_bytes().last(), Some(b'.' | b'!' | b'?')) {
                if next_ch.is_none_or(char::is_whitespace) {
                    true
                } else if next_ch.is_some_and(is_closing) {
                    pending_close = true;
                    false
                } else {
                    false
                }
            } else {
                false
            }
        };
        if is_break {
            ranges.push(start..i + 1);
            start = i + 1;
        }
    }
    if start < spans.len() {
        ranges.push(start..spans.len());
    }
    ranges
}

/// Snap each sentence to its majority decoded state, breaking ties by summed marginals.
fn snap_to_sentences(path: &mut [u8], marginals: &[[f64; 3]], ranges: &[Range<usize>]) {
    for range in ranges {
        if range.len() <= 1 {
            continue;
        }
        let mut counts = [0_usize; 3];
        for &s in &path[range.clone()] {
            counts[usize::from(s.min(2))] += 1;
        }
        let max_c = counts[0].max(counts[1]).max(counts[2]);
        let mut best_state = 0_u8;
        let mut best_marg = f64::NEG_INFINITY;
        for (s, &cnt) in counts.iter().enumerate() {
            if cnt == max_c {
                let m_sum: f64 = marginals[range.clone()].iter().map(|m| m[s]).sum();
                if m_sum > best_marg {
                    best_marg = m_sum;
                    #[expect(clippy::cast_possible_truncation, reason = "state index is 0..3")]
                    let st = s as u8;
                    best_state = st;
                }
            }
        }
        path[range.clone()].fill(best_state);
    }
}

/// A run of one state in [`merge_short_runs`], linked to its neighbours by index.
#[derive(Clone, Copy)]
struct Run {
    start: usize,
    len: usize,
    state: u8,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Merge contiguous runs shorter than `min_run` tokens into their longer neighbour.
fn merge_short_runs(path: &mut [u8], min_run: usize) {
    if path.is_empty() || min_run <= 1 {
        return;
    }
    if path.len() < min_run * 2 {
        let mut counts = [0_usize; 3];
        for &s in path.iter() {
            counts[usize::from(s.min(2))] += 1;
        }
        let winner = if counts[0] >= counts[1] && counts[0] >= counts[2] {
            0
        } else if counts[1] >= counts[2] {
            1
        } else {
            2
        };
        path.fill(winner);
        return;
    }

    // Repeatedly absorb the shortest run (the first, on ties) into its longer neighbour (the left,
    // on ties), until every run is at least `min_run` long. Runs are a linked list ordered by
    // (len, start) in a set, so each merge costs O(log runs).
    let mut runs: Vec<Run> = Vec::new();
    let mut start = 0;
    for i in 1..=path.len() {
        if i == path.len() || path[i] != path[start] {
            let id = runs.len();
            runs.push(Run {
                start,
                len: i - start,
                state: path[start],
                prev: id.checked_sub(1),
                next: None,
            });
            if let Some(prev) = id.checked_sub(1) {
                runs[prev].next = Some(id);
            }
            start = i;
        }
    }
    let key = |run: &Run, id: usize| (run.len, run.start, id);
    let mut by_len: BTreeSet<(usize, usize, usize)> = runs
        .iter()
        .enumerate()
        .map(|(id, run)| key(run, id))
        .collect();

    while by_len.len() > 1 {
        let &(len, _, id) = by_len.first().expect("more than one run");
        if len >= min_run {
            break;
        }
        let run = runs[id];
        let left_len = run.prev.map_or(0, |k| runs[k].len);
        let right_len = run.next.map_or(0, |k| runs[k].len);
        let (into, other) = match (run.prev, run.next) {
            (Some(left), right) if left_len >= right_len => (left, right),
            (left, Some(right)) => (right, left),
            (_, None) => unreachable!("a lone run ends the loop"),
        };
        let state = runs[into].state;
        let mut merged = [
            Some(id),
            Some(into),
            other.filter(|&o| runs[o].state == state),
        ];
        merged.sort_by_key(|m| m.map(|k| runs[k].start));
        let merged: Vec<usize> = merged.into_iter().flatten().collect();
        for &k in &merged {
            by_len.remove(&key(&runs[k], k));
        }
        let (first, last) = (merged[0], merged[merged.len() - 1]);
        let new = Run {
            start: runs[first].start,
            len: merged.iter().map(|&k| runs[k].len).sum(),
            state,
            prev: runs[first].prev,
            next: runs[last].next,
        };
        runs[into] = new;
        if let Some(prev) = new.prev {
            runs[prev].next = Some(into);
        }
        if let Some(next) = new.next {
            runs[next].prev = Some(into);
        }
        by_len.insert(key(&new, into));
    }

    for &(_, _, id) in &by_len {
        let run = runs[id];
        path[run.start..run.start + run.len].fill(run.state);
    }
}

/// A contiguous sentence-aligned stretch of the input with a single [`SpanLabel`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Span<'t> {
    label: SpanLabel,
    text: &'t str,
    range: Range<usize>,
    tokens: usize,
    ai_probability: f32,
}

impl<'t> Span<'t> {
    /// The label decoded for this stretch.
    #[must_use]
    pub const fn label(&self) -> SpanLabel {
        self.label
    }

    /// The stretch of the input.
    #[must_use]
    pub const fn text(&self) -> &'t str {
        self.text
    }

    /// Byte range of the input, on character boundaries.
    #[must_use]
    pub const fn range(&self) -> &Range<usize> {
        &self.range
    }

    /// Number of tokens in the run.
    #[must_use]
    pub const fn tokens(&self) -> usize {
        self.tokens
    }

    /// Mean marginal AI probability over the stretch.
    #[must_use]
    pub const fn ai_probability(&self) -> f32 {
        self.ai_probability
    }
}

/// A count as `f32`; document lengths are far below the 2^24 where that stops being exact.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts are far below 2^24 tokens"
)]
const fn to_f32(count: usize) -> f32 {
    count as f32
}

#[cfg(test)]
mod tests {
    use is_it_slop_preprocessing::pre_processor::TokenId;

    use super::*;

    fn spans(n: usize) -> Vec<TokenSpan> {
        (0..n)
            .map(|i| TokenSpan {
                id: TokenId::new(0).expect("in vocabulary"),
                span: i * 2..i * 2 + 2,
            })
            .collect()
    }

    #[test]
    fn triangular_basis_sums_to_one_everywhere() {
        for row in PHI_15X3 {
            let s = row[0] + row[1] + row[2];
            assert!((s - 1.0).abs() < 1e-12, "{row:?}");
        }
        assert!((PHI_15X3[0][0] - 1.0).abs() < 1e-12);
        assert!((PHI_15X3[7][1] - 1.0).abs() < 1e-12);
        assert!((PHI_15X3[14][2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn crf_prefers_smooth_runs_and_marginals_sum_to_one() {
        let mut unary = vec![[4.0, -2.0, -4.0]; 40];
        // One noisy outlier token in the middle should be suppressed by transition penalty.
        unary[20] = [-1.0, -1.0, 2.0];
        let taus = vec![-5.0; 40];
        let (path, marg) = crf_viterbi_and_marginals(&unary, &taus);
        assert!(path.iter().all(|&s| s == 0), "{path:?}");
        for m in &marg {
            let s = m[0] + m[1] + m[2];
            assert!((s - 1.0).abs() < 1e-9, "{m:?}");
        }
    }

    #[test]
    fn merge_short_runs_absorbs_glitches_into_longer_neighbour() {
        let mut path = vec![0_u8; 30];
        path.extend(vec![2_u8; 5]);
        path.extend(vec![0_u8; 30]);
        merge_short_runs(&mut path, 10);
        assert!(path.iter().all(|&s| s == 0));
    }

    /// The straightforward version: rebuild the runs and absorb the shortest, once per merge.
    fn merge_short_runs_reference(path: &mut [u8], min_run: usize) {
        loop {
            let mut runs: Vec<(usize, usize, u8)> = Vec::new();
            let mut s = 0;
            for i in 1..path.len() {
                if path[i] != path[s] {
                    runs.push((s, i, path[s]));
                    s = i;
                }
            }
            runs.push((s, path.len(), path[s]));
            if runs.len() <= 1 {
                break;
            }
            let (idx, &(rs, re, _)) = runs
                .iter()
                .enumerate()
                .min_by_key(|(_, (a, b, _))| b - a)
                .unwrap();
            if re - rs >= min_run {
                break;
            }
            let left_len = idx.checked_sub(1).map_or(0, |k| runs[k].1 - runs[k].0);
            let right_len = runs.get(idx + 1).map_or(0, |r| r.1 - r.0);
            let fill = if left_len >= right_len && idx > 0 {
                runs[idx - 1].2
            } else {
                runs[idx + 1].2
            };
            path[rs..re].fill(fill);
        }
    }

    #[test]
    fn merge_short_runs_matches_the_reference_on_random_paths() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..2_000 {
            let min_run = 2 + usize::try_from(next() % 12).unwrap();
            let len = min_run * 2 + usize::try_from(next() % 300).unwrap();
            let mut path = Vec::with_capacity(len);
            while path.len() < len {
                let state = u8::try_from(next() % 3).unwrap();
                let run = 1 + usize::try_from(next() % (min_run as u64 * 2)).unwrap();
                path.extend(std::iter::repeat_n(state, run.min(len - path.len())));
            }
            let mut expected = path.clone();
            merge_short_runs_reference(&mut expected, min_run);
            merge_short_runs(&mut path, min_run);
            assert_eq!(path, expected, "case {case}, min_run {min_run}");
        }
    }

    #[test]
    fn sentence_snapping_aligns_runs_to_sentence_boundaries() {
        let text = "Hello world. Second sentence here.";
        // Pretend each byte-range token covers one word + punctuation
        let tok_spans = vec![
            TokenSpan {
                id: TokenId::new(0).unwrap(),
                span: 0..5,
            },
            TokenSpan {
                id: TokenId::new(0).unwrap(),
                span: 5..12,
            }, // " world."
            TokenSpan {
                id: TokenId::new(0).unwrap(),
                span: 12..19,
            },
            TokenSpan {
                id: TokenId::new(0).unwrap(),
                span: 19..28,
            },
            TokenSpan {
                id: TokenId::new(0).unwrap(),
                span: 28..34,
            }, // " here."
        ];
        let ranges = sentence_ranges(text, &tok_spans);
        assert_eq!(ranges, vec![0..2, 2..5]);
        let mut path = vec![0, 2, 2, 2, 0];
        let marg = vec![
            [0.9, 0.05, 0.05],
            [0.4, 0.1, 0.5],
            [0.1, 0.1, 0.8],
            [0.1, 0.1, 0.8],
            [0.6, 0.2, 0.2],
        ];
        snap_to_sentences(&mut path, &marg, &ranges);
        assert_eq!(path, vec![0, 0, 2, 2, 2]);
    }

    #[test]
    fn sentence_ranges_handle_closing_quotes_both_merged_and_split() {
        let text = "He said \"Hi.\" Next.";
        let tid = TokenId::new(0).unwrap();
        // Merged `."` BPE token (as joint-32k emits for `."`).
        let merged = vec![
            TokenSpan {
                id: tid,
                span: 0..9,
            }, // He said "
            TokenSpan {
                id: tid,
                span: 9..11,
            }, // Hi
            TokenSpan {
                id: tid,
                span: 11..13,
            }, // ."
            TokenSpan {
                id: tid,
                span: 13..19,
            }, //  Next.
        ];
        assert_eq!(sentence_ranges(text, &merged), vec![0..3, 3..4]);

        // Split `.` and `"` tokens keep the closing quote in the first sentence.
        let split = vec![
            TokenSpan {
                id: tid,
                span: 0..9,
            },
            TokenSpan {
                id: tid,
                span: 9..11,
            },
            TokenSpan {
                id: tid,
                span: 11..12,
            }, // .
            TokenSpan {
                id: tid,
                span: 12..13,
            }, // "
            TokenSpan {
                id: tid,
                span: 13..19,
            },
        ];
        assert_eq!(sentence_ranges(text, &split), vec![0..4, 4..5]);
    }

    #[test]
    fn shares_and_spans_cover_three_classes() {
        let scores = TokenScores {
            probabilities: [vec![0.05; 30], vec![0.5; 30], vec![0.95; 30]].concat(),
            raw_probabilities: [vec![0.05; 30], vec![0.5; 30], vec![0.95; 30]].concat(),
            states: [vec![0_u8; 30], vec![1_u8; 30], vec![2_u8; 30]].concat(),
        };
        let shares = scores.shares();
        assert!((shares.human() - 1.0 / 3.0).abs() < 1e-6);
        assert!((shares.ai_assisted() - 1.0 / 3.0).abs() < 1e-6);
        assert!((shares.ai() - 1.0 / 3.0).abs() < 1e-6);

        let body = "ab".repeat(90);
        let runs = scores.spans(&body, &spans(90));
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].label(), SpanLabel::Human);
        assert_eq!(runs[1].label(), SpanLabel::AiAssisted);
        assert_eq!(runs[2].label(), SpanLabel::Ai);
    }

    #[test]
    fn top_ai_sentences_sorts_filters_and_keeps_exact_ranges() {
        let text = "Short. First real sentence here.  Second stronger sentence here.";
        let tid = TokenId::new(0).unwrap();
        let tok_spans = vec![
            TokenSpan {
                id: tid,
                span: 0..6,
            }, // Short. (1 tok -> filtered < 4)
            TokenSpan {
                id: tid,
                span: 6..12,
            }, //  First
            TokenSpan {
                id: tid,
                span: 12..17,
            }, //  real
            TokenSpan {
                id: tid,
                span: 17..26,
            }, //  sentence
            TokenSpan {
                id: tid,
                span: 26..32,
            }, //  here.
            TokenSpan {
                id: tid,
                span: 32..40,
            }, //   Second (leading double space!)
            TokenSpan {
                id: tid,
                span: 40..49,
            }, //  stronger
            TokenSpan {
                id: tid,
                span: 49..58,
            }, //  sentence
            TokenSpan {
                id: tid,
                span: 58..64,
            }, //  here.
        ];
        let scores = TokenScores {
            probabilities: vec![0.9, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8],
            raw_probabilities: vec![0.9, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8],
            states: vec![0; 9],
        };
        let top = scores.top_ai_sentences(text, &tok_spans, 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].text(), "Second stronger sentence here.");
        assert_eq!(&text[top[0].range().clone()], top[0].text());
        assert!((top[0].ai_probability() - 0.8).abs() < 1e-6);
        assert_eq!(top[1].text(), "First real sentence here.");
        assert_eq!(&text[top[1].range().clone()], top[1].text());
        assert_eq!(scores.top_ai_sentences(text, &tok_spans, 1).len(), 1);
    }

    #[test]
    fn no_tokens_has_no_shares() {
        let scores = TokenScores::decode_crf(&[], &[], &[], 256, "", &[]);
        let shares = scores.shares();
        assert_eq!(
            (shares.ai(), shares.ai_assisted(), shares.human()),
            (0.0, 0.0, 0.0)
        );
    }
}
