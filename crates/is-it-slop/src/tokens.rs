//! The per-token view of a document: smoothed AI probabilities, the shares they add up to, and
//! the spans they mark.
//!
//! The network scores every token. A token's logit is divided by [`POSITION_TEMPERATURE`] and
//! passed through a sigmoid, then averaged with its neighbours over [`SMOOTHING_WINDOW`] tokens
//! (a single token says little on its own). A smoothed probability at or above
//! [`AI_SHARE_THRESHOLD`] marks the token as AI, one at or below [`HUMAN_SHARE_THRESHOLD`] as
//! human, and anything between as neutral. The thresholds were fitted so that a pure human or pure
//! AI document puts about 5% of its tokens in the wrong share.

use core::{fmt, ops::Range};

use is_it_slop_preprocessing::encoder::TokenSpan;

use crate::model::{
    AI_SHARE_THRESHOLD, HUMAN_SHARE_THRESHOLD, POSITION_TEMPERATURE, SMOOTHING_WINDOW,
};

/// The fraction of a document's tokens that look AI-written, human-written, or neither.
///
/// The three add up to 1.0 (up to rounding); a document with no tokens is all neutral.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenShares {
    ai: f32,
    human: f32,
    neutral: f32,
}

impl TokenShares {
    /// Fraction of tokens whose smoothed probability is at least [`AI_SHARE_THRESHOLD`].
    #[must_use]
    pub const fn ai(&self) -> f32 {
        self.ai
    }

    /// Fraction of tokens whose smoothed probability is at most [`HUMAN_SHARE_THRESHOLD`].
    #[must_use]
    pub const fn human(&self) -> f32 {
        self.human
    }

    /// Fraction of tokens in between.
    #[must_use]
    pub const fn neutral(&self) -> f32 {
        self.neutral
    }
}

impl fmt::Display for TokenShares {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AI {:.1}%, human {:.1}%, neutral {:.1}%",
            self.ai * 100.0,
            self.human * 100.0,
            self.neutral * 100.0
        )
    }
}

/// How a token's smoothed probability reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Verdict {
    /// At or above [`AI_SHARE_THRESHOLD`].
    Ai,
    /// At or below [`HUMAN_SHARE_THRESHOLD`].
    Human,
    /// Neither.
    Neutral,
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Ai => "ai",
            Self::Human => "human",
            Self::Neutral => "neutral",
        })
    }
}

impl Verdict {
    fn of(probability: f32) -> Self {
        if probability >= AI_SHARE_THRESHOLD {
            Self::Ai
        } else if probability <= HUMAN_SHARE_THRESHOLD {
            Self::Human
        } else {
            Self::Neutral
        }
    }
}

/// Smoothed, calibrated AI probabilities, one per token of the document the model read.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TokenScores {
    probabilities: Vec<f32>,
}

impl TokenScores {
    /// Scores from the network's per-token logits for the document's real tokens, in order.
    #[must_use]
    pub(crate) fn from_logits(logits: &[f32]) -> Self {
        let probabilities: Vec<f32> = logits
            .iter()
            .map(|&logit| sigmoid(logit / POSITION_TEMPERATURE))
            .collect();
        Self {
            probabilities: smooth(&probabilities, SMOOTHING_WINDOW),
        }
    }

    /// The smoothed AI probability of each token.
    #[must_use]
    pub(crate) fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }

    /// Number of tokens.
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.probabilities.len()
    }

    /// Whether the document had no tokens.
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.probabilities.is_empty()
    }

    /// Mean smoothed AI probability across all real tokens, or `0.5` when empty.
    #[must_use]
    pub(crate) fn mean_probability(&self) -> f32 {
        if self.is_empty() {
            return 0.5;
        }
        self.probabilities.iter().sum::<f32>() / to_f32(self.len())
    }

    /// The AI, human and neutral shares of the tokens.
    #[must_use]
    pub(crate) fn shares(&self) -> TokenShares {
        if self.is_empty() {
            return TokenShares {
                ai: 0.0,
                human: 0.0,
                neutral: 1.0,
            };
        }
        let count = |wanted: Verdict| {
            self.probabilities
                .iter()
                .filter(|&&p| Verdict::of(p) == wanted)
                .count()
        };
        let total = to_f32(self.len());
        let (ai, human) = (to_f32(count(Verdict::Ai)), to_f32(count(Verdict::Human)));
        TokenShares {
            ai: ai / total,
            human: human / total,
            neutral: (total - ai - human) / total,
        }
    }

    /// Runs of consecutive tokens that all read AI or all read human, as byte ranges of the raw
    /// input. `tokens` are the document's [`TokenSpan`]s (see
    /// [`DocumentEncoder::encode_with_spans`](is_it_slop_preprocessing::encoder::DocumentEncoder::encode_with_spans)).
    ///
    /// `text` is the raw input the `tokens` were encoded from.
    ///
    /// Runs shorter than [`SMOOTHING_WINDOW`] tokens are dropped: smoothing cannot resolve
    /// anything finer. Neutral tokens break a run and belong to no span, except a gap of at most
    /// [`MAX_BRIDGED_GAP`] of them between two runs with the same verdict, which is part of one
    /// span.
    #[must_use]
    pub(crate) fn hotspots<'t>(&self, text: &'t str, tokens: &[TokenSpan]) -> Vec<Hotspot<'t>> {
        let tokens = &tokens[..tokens.len().min(self.len())];
        let probabilities = &self.probabilities[..tokens.len()];
        let mut spots = Vec::new();
        for Run {
            verdict,
            start,
            end,
        } in verdict_runs(probabilities)
        {
            if verdict != Verdict::Neutral && end - start >= SMOOTHING_WINDOW {
                let run = &tokens[start..end];
                // Two tokens that split one character share its range; keep the spans apart.
                let from = run[0]
                    .span
                    .start
                    .max(spots.last().map_or(0, |s: &Hotspot<'_>| s.range.end));
                let to = run[run.len() - 1].span.end.max(from);
                spots.push(Hotspot {
                    verdict,
                    text: &text[from..to],
                    range: from..to,
                    tokens: end - start,
                    probability: probabilities[start..end].iter().sum::<f32>()
                        / to_f32(end - start),
                });
            }
        }
        spots
    }
}

/// Neutral tokens between two runs of the same verdict that [`TokenScores::hotspots`] reads
/// through, so one stray token does not split a passage.
const MAX_BRIDGED_GAP: usize = 4;

/// A stretch of tokens, `start..end`, that all read as `verdict`.
struct Run {
    verdict: Verdict,
    start: usize,
    end: usize,
}

/// The document as runs of one verdict, with short neutral gaps inside a verdict absorbed.
fn verdict_runs(probabilities: &[f32]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    let mut start = 0;
    while start < probabilities.len() {
        let verdict = Verdict::of(probabilities[start]);
        let end = start
            + probabilities[start..]
                .iter()
                .take_while(|&&p| Verdict::of(p) == verdict)
                .count();
        // A short neutral gap sits between `before` and this run; fold all three into one.
        if let [.., before, gap] = runs.as_mut_slice()
            && verdict != Verdict::Neutral
            && verdict == before.verdict
            && gap.verdict == Verdict::Neutral
            && gap.end - gap.start <= MAX_BRIDGED_GAP
        {
            before.end = end;
            runs.pop();
        } else {
            runs.push(Run {
                verdict,
                start,
                end,
            });
        }
        start = end;
    }
    runs
}

/// A stretch of the input that reads as AI-written or human-written.
#[derive(Debug, Clone, PartialEq)]
pub struct Hotspot<'t> {
    verdict: Verdict,
    text: &'t str,
    range: Range<usize>,
    tokens: usize,
    probability: f32,
}

impl<'t> Hotspot<'t> {
    /// Whether the stretch reads AI or human (never neutral).
    #[must_use]
    pub const fn verdict(&self) -> Verdict {
        self.verdict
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

    /// Mean smoothed AI probability over the run.
    #[must_use]
    pub const fn probability(&self) -> f32 {
        self.probability
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

/// A count as `f32`; document lengths are far below the 2^24 where that stops being exact.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts are far below 2^24 tokens"
)]
const fn to_f32(count: usize) -> f32 {
    count as f32
}

/// Centered moving average with `window` tokens, repeating the edge value past the ends.
///
/// Matches the evaluation in `python/training`: the window shrinks to the document's length and
/// is made odd, and a sequence of one token or a window of one is returned unchanged.
fn smooth(values: &[f32], window: usize) -> Vec<f32> {
    let n = values.len();
    if n <= 1 || window <= 1 {
        return values.to_vec();
    }
    let mut k = window.min(n);
    if k.is_multiple_of(2) {
        k = (k - 1).max(1);
    }
    let pad = k / 2;
    let padded: Vec<f64> = (0..n + 2 * pad)
        .map(|i| f64::from(values[i.saturating_sub(pad).min(n - 1)]))
        .collect();
    let mut sum: f64 = padded[..k].iter().sum();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        #[expect(clippy::cast_possible_truncation, reason = "a probability fits f32")]
        out.push((sum / to_f64(k)) as f32);
        if i + k < padded.len() {
            sum += padded[i + k] - padded[i];
        }
    }
    out
}

#[expect(clippy::cast_precision_loss, reason = "a window is far below 2^52")]
const fn to_f64(count: usize) -> f64 {
    count as f64
}

#[cfg(test)]
mod tests {
    use is_it_slop_preprocessing::pre_processor::TokenId;

    use super::*;

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-6, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn smoothing_averages_with_edge_padding() {
        // Window 3 over [0, 0, 3, 0, 0]: the middle three become 1, the ends see their own edge.
        close(
            &smooth(&[0.0, 0.0, 3.0, 0.0, 0.0], 3),
            &[0.0, 1.0, 1.0, 1.0, 0.0],
        );
        // The ends repeat: [1, 0, 0] with window 3 gives (1+1+0)/3 first.
        close(&smooth(&[1.0, 0.0, 0.0], 3), &[2.0 / 3.0, 1.0 / 3.0, 0.0]);
    }

    #[test]
    fn smoothing_shrinks_to_short_inputs_and_keeps_degenerate_ones() {
        assert_eq!(smooth(&[0.7], 15), vec![0.7]);
        assert_eq!(smooth(&[], 15), Vec::<f32>::new());
        assert_eq!(smooth(&[0.1, 0.9], 1), vec![0.1, 0.9]);
        // Two tokens: the window is clamped to 2, made odd (1), so nothing changes.
        close(&smooth(&[0.1, 0.9], 15), &[0.1, 0.9]);
        // Four tokens, window 4 -> 3.
        close(
            &smooth(&[0.0, 0.0, 4.0, 4.0], 15),
            &smooth(&[0.0, 0.0, 4.0, 4.0], 3),
        );
    }

    #[test]
    fn a_constant_sequence_is_unchanged_by_smoothing() {
        close(&smooth(&[0.3; 40], SMOOTHING_WINDOW), &[0.3; 40]);
    }

    fn scores(probabilities: Vec<f32>) -> TokenScores {
        TokenScores { probabilities }
    }

    #[test]
    fn shares_split_tokens_by_threshold() {
        let mut p = vec![0.99; 6];
        p.extend([0.01; 3]);
        p.push(0.5);
        let shares = scores(p).shares();
        assert!((shares.ai() - 0.6).abs() < 1e-6);
        assert!((shares.human() - 0.3).abs() < 1e-6);
        assert!((shares.neutral() - 0.1).abs() < 1e-6);
        assert!((shares.ai() + shares.human() + shares.neutral() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn no_tokens_is_all_neutral() {
        let shares = scores(Vec::new()).shares();
        assert_eq!(
            (shares.ai(), shares.human(), shares.neutral()),
            (0.0, 0.0, 1.0)
        );
    }

    /// ASCII text whose byte `2i..2i+2` is token `i` of [`spans`].
    fn text(n: usize) -> String {
        "ab".repeat(n)
    }

    fn spans(n: usize) -> Vec<TokenSpan> {
        (0..n)
            .map(|i| TokenSpan {
                id: TokenId::new(0).expect("in vocabulary"),
                span: i * 2..i * 2 + 2,
            })
            .collect()
    }

    #[test]
    fn hotspots_join_runs_and_skip_short_or_neutral_ones() {
        let w = SMOOTHING_WINDOW;
        // AI run, a neutral gap, a run of human, then an AI run too short to keep.
        let mut p = vec![0.99; w + 2];
        p.extend(vec![0.5; 3]);
        p.extend(vec![0.01; w]);
        p.extend(vec![0.99; w - 1]);
        let scores = scores(p);
        let tokens = spans(scores.len());
        let body = text(scores.len());
        let spots = scores.hotspots(&body, &tokens);
        assert_eq!(spots.len(), 2, "{spots:?}");
        assert_eq!(spots[0].verdict(), Verdict::Ai);
        assert_eq!(spots[0].range(), &(0..(w + 2) * 2));
        assert_eq!(spots[0].tokens(), w + 2);
        assert_eq!(spots[1].verdict(), Verdict::Human);
        assert_eq!(spots[1].range().start, (w + 5) * 2);
        assert_eq!(spots[1].range().end, (2 * w + 5) * 2);
    }

    #[test]
    fn hotspots_read_through_short_neutral_gaps_inside_a_verdict() {
        let w = SMOOTHING_WINDOW;
        let mut p = vec![0.99; w];
        p.extend(vec![0.5; MAX_BRIDGED_GAP]);
        p.extend(vec![0.99; w]);
        let joined = scores(p);
        let body = text(joined.len());
        let spots = joined.hotspots(&body, &spans(joined.len()));
        assert_eq!(spots.len(), 1, "{spots:?}");
        assert_eq!(spots[0].tokens(), 2 * w + MAX_BRIDGED_GAP);

        // Each side is shorter than the window, but together they make one kept span.
        let mut p = vec![0.01; w - 3];
        p.push(0.5);
        p.extend(vec![0.01; w - 3]);
        let split = scores(p);
        assert_eq!(
            split
                .hotspots(&text(split.len()), &spans(split.len()))
                .len(),
            1
        );
    }

    #[test]
    fn hotspots_do_not_bridge_long_gaps_or_different_verdicts() {
        let w = SMOOTHING_WINDOW;
        let mut long_gap = vec![0.99; w];
        long_gap.extend(vec![0.5; MAX_BRIDGED_GAP + 1]);
        long_gap.extend(vec![0.99; w]);
        let long_gap = scores(long_gap);
        assert_eq!(
            long_gap
                .hotspots(&text(long_gap.len()), &spans(long_gap.len()))
                .len(),
            2
        );

        let mut flip = vec![0.99; w];
        flip.extend(vec![0.5; 3]);
        flip.extend(vec![0.01; w]);
        let flip = scores(flip);
        assert_eq!(
            flip.hotspots(&text(flip.len()), &spans(flip.len())).len(),
            2
        );
    }

    #[test]
    fn hotspots_only_cover_tokens_the_model_scored() {
        let scores = scores(vec![0.99; SMOOTHING_WINDOW]);
        // More spans than scores (the document was capped): only the scored prefix is used.
        let body = text(SMOOTHING_WINDOW + 10);
        let spots = scores.hotspots(&body, &spans(SMOOTHING_WINDOW + 10));
        assert_eq!(spots.len(), 1);
        assert_eq!(spots[0].tokens(), SMOOTHING_WINDOW);
    }

    #[test]
    fn logits_become_smoothed_probabilities() {
        let scores = TokenScores::from_logits(&[40.0; 20]);
        assert_eq!(scores.len(), 20);
        assert!(scores.probabilities().iter().all(|&p| p > 0.999));
        assert_eq!(scores.shares().ai(), 1.0);
    }
}
