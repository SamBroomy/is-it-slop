//! The result of analysing one text.
//!
//! An [`Analysis`] borrows the text it was made from. The document probability and the shares are
//! computed once, from calibrated scores; the stretches behind them ([`Analysis::hotspots`],
//! [`Analysis::chunks`]) are slices of that same text, cut with the token spans recorded while
//! encoding, so asking for them never tokenizes again and cannot be given the wrong text.
//!
//! # The decision contract
//!
//! The document probability is `sigmoid(doc_logit / T)` with a temperature `T` that depends on
//! the document's length (see [`document_temperature`](crate::model::document_temperature)),
//! fitted on the validation split; the classification threshold was fitted on those calibrated
//! probabilities. The network's document head *is* the chunk aggregation: it was trained end to
//! end to combine chunk representations, so nothing outside the model recombines chunk scores.
//!
//! Per-chunk probabilities (expected value over the 15-bucket chunk head) show which parts of a
//! document look AI-written and how much the chunks disagree ([`Analysis::chunk_dispersion`]).
//! [`Analysis::is_mixed_content`] inspects the decoded token shares, which also cover documents of
//! a single chunk.
//!
//! The network also scores every token into three classes via a Potts CRF snapped to sentence
//! boundaries. [`Analysis::shares`] says what fraction of the document reads as AI, AI-assisted or
//! human, and [`Analysis::hotspots`] marks where.

use core::ops::Range;

use is_it_slop_preprocessing::encoder::TokenSpan;

use crate::{
    Basis, Classification, Strength, Threshold,
    calibration::BranchScores,
    model::{DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, SHORT_TEXT_WARNING_TOKENS},
    pipeline::Scored,
    tokens::{Hotspot, SentenceScore, TokenScores, TokenShares},
};

/// The fewest tokens a text needs for a verdict.
///
/// Shorter texts are [`Classification::Uncertain`] with [`Basis::TooShort`] unless a
/// [`Threshold`] forces a binary verdict. On holdout documents cut to
/// fewer tokens the document score barely ranks AI above human (AUC 0.49 at one token, 0.66 at
/// 8-15, 0.72 at 16-23), so a verdict below this would be little better than a guess.
pub const MIN_JUDGED_TOKENS: usize = 16;

/// Documents at least this long, with at least [`MIXED_MIN_SHARE`] of tokens in both the AI and
/// the human share, read as mixed. Shorter ones have too few tokens for the shares to be stable.
const MIXED_MIN_TOKENS: usize = SHORT_TEXT_WARNING_TOKENS;

/// The share of tokens both the AI side and the human side need for a text to read as mixed; see
/// [`Analysis::classification`].
pub const MIXED_MIN_SHARE: f32 = 0.20;

/// The AI-assisted share that alone makes a text mixed, while its AI share stays under
/// [`MIXED_ASSISTED_MAX_AI`].
const MIXED_ASSISTED_MIN_SHARE: f32 = 0.35;

/// See [`MIXED_ASSISTED_MIN_SHARE`].
const MIXED_ASSISTED_MAX_AI: f32 = 0.50;

/// How far, in log-odds, a `Human` or `AI` score must sit past its cut-off to be
/// [`Strength::Clear`].
///
/// At the shipped cut-offs, one unit takes the AI band's edge from about 85% to about 94%, and
/// the Human band's edge from about 27% to about 12%.
pub const STRENGTH_LOGIT_MARGIN: f32 = 1.0;

/// How far past their minimum the shares behind a `Mixed` verdict must be for it to be
/// [`Strength::Clear`].
pub const STRENGTH_SHARE_MARGIN: f32 = 0.10;

/// Guard against document-head false positives where the token head strongly reads the text as
/// human: if at least this share of tokens read human and the mean CRF token AI probability is at
/// most [`CONTRADICTION_MAX_MEAN_TOKEN_PROB`], demote `AI` to `Uncertain`.
const CONTRADICTION_HUMAN_SHARE: f32 = 0.60;

/// See [`CONTRADICTION_HUMAN_SHARE`].
const CONTRADICTION_MAX_MEAN_TOKEN_PROB: f32 = 0.44;

/// Things a reader of the result should know about how far to trust it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct Warnings {
    /// The text is short enough that its probability is markedly less reliable.
    pub short_text: bool,
    /// The token shares meet a `Mixed` rule (see [`Analysis::classification`]), whatever the
    /// verdict.
    pub mixed_content: bool,
    /// The text was longer than the model reads; the result covers its first part, which
    /// [`Analysis::truncation`] measures.
    pub truncated: bool,
}

/// The part of a too-long text the model read, always from its start; see
/// [`Analysis::truncation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub struct Truncation {
    /// Tokens read.
    pub tokens_read: usize,
    /// Characters from the start of the text that those tokens cover.
    pub chars_read: usize,
    /// Characters in the whole text.
    pub chars_total: usize,
}

/// One chunk of the text the model scored: a stretch of the input and the chunk's AI probability.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk<'t> {
    text: &'t str,
    range: Range<usize>,
    ai_probability: f32,
}

impl<'t> Chunk<'t> {
    /// The stretch of the input behind the chunk.
    #[must_use]
    pub const fn text(&self) -> &'t str {
        self.text
    }

    /// Byte range of the input, on character boundaries (bytes, not characters).
    #[must_use]
    pub const fn range(&self) -> &Range<usize> {
        &self.range
    }

    /// Calibrated probability that this chunk is AI-generated.
    #[must_use]
    pub const fn ai_probability(&self) -> f32 {
        self.ai_probability
    }

    /// Calibrated probability that this chunk is human-written.
    #[must_use]
    pub fn human_probability(&self) -> f32 {
        1.0 - self.ai_probability
    }
}

/// What the model made of one text. Made by [`Detector::analyze`](crate::Detector::analyze).
///
/// # Examples
///
/// ```rust
/// use is_it_slop::Detector;
///
/// let text = "Some text to analyze";
/// let analysis = Detector::new().analyze(text)?;
/// println!(
///     "{}: {:.1}% AI",
///     analysis.classification(),
///     analysis.ai_probability() * 100.0
/// );
/// for spot in analysis.hotspots() {
///     println!("{:?}: {}", spot.verdict(), spot.text());
/// }
/// # Ok::<(), is_it_slop::Error>(())
/// ```
#[derive(Clone)]
pub struct Analysis<'t> {
    text: &'t str,
    threshold: Option<Threshold>,
    ai_probability: f32,
    branches: BranchScores,
    chunk_probabilities: Vec<f32>,
    tokens: TokenScores,
    spans: Vec<TokenSpan>,
    chunk_tokens: Vec<Range<usize>>,
    truncated: bool,
    /// Read by most accessors; computing it walks every token.
    shares: TokenShares,
}

impl core::fmt::Debug for Analysis<'_> {
    // Not derived: the spans and token scores run to one entry per token.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Analysis")
            .field("ai_probability", &self.ai_probability)
            .field("threshold", &self.threshold)
            .field("tokens", &self.tokens.len())
            .field("chunks", &self.chunk_probabilities.len())
            .field("truncated", &self.truncated)
            .finish_non_exhaustive()
    }
}

impl<'t> Analysis<'t> {
    /// Calibrate a scored document.
    pub(crate) fn new(text: &'t str, threshold: Option<Threshold>, scored: Scored) -> Self {
        let calibrated = scored.raw.calibrate(
            text,
            &scored.encoded.spans,
            crate::model::ENCODER.chunk_size(),
        );
        let shares = calibrated.tokens.shares();
        Self {
            text,
            threshold,
            ai_probability: calibrated.doc,
            branches: calibrated.branches,
            chunk_probabilities: calibrated.chunks,
            tokens: calibrated.tokens,
            spans: scored.encoded.spans,
            chunk_tokens: scored.encoded.chunks,
            truncated: scored.truncated,
            shares,
        }
    }

    /// The text this is an analysis of.
    #[must_use]
    pub const fn text(&self) -> &'t str {
        self.text
    }

    /// Calibrated probability that the text is AI-generated, in `[0.0, 1.0]`.
    #[must_use]
    pub const fn ai_probability(&self) -> f32 {
        self.ai_probability
    }

    /// Calibrated probability that the text is human-written, in `[0.0, 1.0]`.
    #[must_use]
    pub fn human_probability(&self) -> f32 {
        1.0 - self.ai_probability
    }

    /// Separate calibrated AI probabilities from the syntactic and lexical branches.
    #[must_use]
    pub const fn branch_scores(&self) -> BranchScores {
        self.branches
    }

    /// Explicit binary threshold override, if the detector was configured with one.
    ///
    /// `None` means [`Self::classification`] uses the shipped four-way calibrated bands
    /// ([`DOC_HUMAN_THRESHOLD`], [`DOC_AI_THRESHOLD`]).
    #[must_use]
    pub const fn threshold(&self) -> Option<Threshold> {
        self.threshold
    }

    /// Verdict for this text.
    ///
    /// With the default detector this returns one of four states:
    /// - [`Classification::Uncertain`] with [`Basis::TooShort`] when the text has fewer than
    ///   [`MIN_JUDGED_TOKENS`] tokens, whatever its score.
    /// - [`Classification::Mixed`] when both AI and human token shares are substantial, or the
    ///   AI-assisted share is substantial on its own.
    /// - [`Classification::Ai`] when `ai_probability >= DOC_AI_THRESHOLD` and the token head does
    ///   not strongly contradict it.
    /// - [`Classification::Human`] when `ai_probability <= DOC_HUMAN_THRESHOLD`.
    /// - [`Classification::Uncertain`] otherwise.
    ///
    /// If the detector was configured with an explicit [`Threshold`], this collapses to binary
    /// [`Classification::Ai`] or [`Classification::Human`] at that threshold, even for texts under
    /// [`MIN_JUDGED_TOKENS`]: the caller asked for a forced decision. [`Warnings::short_text`]
    /// still flags them.
    #[must_use]
    pub fn classification(&self) -> Classification {
        self.decide().0
    }

    /// Which rule produced [`Self::classification`].
    #[must_use]
    pub fn basis(&self) -> Basis {
        self.decide().1
    }

    fn decide(&self) -> (Classification, Basis) {
        if let Some(threshold) = self.threshold {
            return (self.classification_at(threshold), Basis::Threshold);
        }
        if self.token_count() < MIN_JUDGED_TOKENS {
            return (Classification::Uncertain, Basis::TooShort);
        }
        if self.is_mixed_content() {
            return (Classification::Mixed, Basis::Spans);
        }
        if self.ai_probability >= DOC_AI_THRESHOLD {
            let contradicted = self.shares().human() >= CONTRADICTION_HUMAN_SHARE
                && self.tokens.mean_probability() <= CONTRADICTION_MAX_MEAN_TOKEN_PROB;
            return if contradicted {
                (Classification::Uncertain, Basis::Contradiction)
            } else {
                (Classification::Ai, Basis::Score)
            };
        }
        let class = if self.ai_probability <= DOC_HUMAN_THRESHOLD {
            Classification::Human
        } else {
            Classification::Uncertain
        };
        (class, Basis::Score)
    }

    /// Binary classification under an explicit threshold (`AI` if `>= threshold`, else `Human`).
    #[must_use]
    pub fn classification_at(&self, threshold: Threshold) -> Classification {
        if self.is_ai_at(threshold) {
            Classification::Ai
        } else {
            Classification::Human
        }
    }

    /// Whether [`Self::ai_probability`] reaches `threshold`.
    #[must_use]
    pub fn is_ai_at(&self, threshold: Threshold) -> bool {
        self.ai_probability >= threshold.value()
    }

    /// How firmly the evidence supports [`Self::classification`].
    ///
    /// - `Human` or `AI` from the score or a threshold is [`Strength::Clear`] when the score is at
    ///   least [`STRENGTH_LOGIT_MARGIN`] past the line that decided it and the branches agree
    ///   ([`BranchScores::is_split`]).
    /// - `Mixed` is clear when the shares that made it mixed clear their minimum by
    ///   [`STRENGTH_SHARE_MARGIN`].
    /// - `Uncertain` and texts under [`SHORT_TEXT_WARNING_TOKENS`] tokens are always
    ///   [`Strength::Close`].
    #[must_use]
    pub fn strength(&self) -> Strength {
        let (class, basis) = self.decide();
        let clear = !self.warnings().short_text
            && match (class, basis) {
                (Classification::Mixed, _) => self.shares_mixed_by(STRENGTH_SHARE_MARGIN),
                (Classification::Human | Classification::Ai, _) => {
                    let line = match (self.threshold, class) {
                        (Some(threshold), _) => threshold.value(),
                        (None, Classification::Ai) => DOC_AI_THRESHOLD,
                        (None, _) => DOC_HUMAN_THRESHOLD,
                    };
                    (logit(self.ai_probability) - logit(line)).abs() >= STRENGTH_LOGIT_MARGIN
                        && !self.branches.is_split()
                }
                _ => false,
            };
        if clear {
            Strength::Clear
        } else {
            Strength::Close
        }
    }

    /// Number of tokens the model read, which is capped for very long texts.
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.tokens.len()
    }

    /// How much of the text the model read, when it was too long to read whole
    /// ([`Warnings::truncated`]).
    #[must_use]
    pub fn truncation(&self) -> Option<Truncation> {
        self.truncated.then(|| {
            let end = self.spans.last().map_or(0, |token| token.span.end);
            Truncation {
                tokens_read: self.token_count(),
                chars_read: self.text[..end].chars().count(),
                chars_total: self.text.chars().count(),
            }
        })
    }

    /// The fraction of tokens decoded as AI-written, AI-assisted, or human-written.
    #[must_use]
    pub const fn shares(&self) -> TokenShares {
        self.shares
    }

    /// The CRF marginal AI probability (`0.5 * P(ai_assisted) + P(ai)`) of each token the model
    /// read.
    #[must_use]
    pub fn token_probabilities(&self) -> &[f32] {
        self.tokens.probabilities()
    }

    /// Mean pre-CRF per-token AI probability (`0.5 * P_raw(ai_assisted) + P_raw(ai)`).
    ///
    /// Unlike [`Self::shares`], this reflects scattered AI-leaning phrases before the CRF removes
    /// short runs.
    #[must_use]
    pub fn raw_token_ai_mean(&self) -> f32 {
        self.tokens.raw_mean_probability()
    }

    /// Up to `limit` highest AI-scoring sentences from the pre-CRF token head, sorted descending.
    #[must_use]
    pub fn top_ai_sentences(&self, limit: usize) -> Vec<SentenceScore<'t>> {
        self.tokens.top_ai_sentences(self.text, &self.spans, limit)
    }

    /// Runs of consecutive tokens sharing a decoded class (`AI`, `AI-assisted`, or `Human`), with
    /// the stretch of the text each covers. Runs are snapped to sentences, and a run shorter than
    /// the model's minimum run length is absorbed into its longer neighbour.
    #[must_use]
    pub fn hotspots(&self) -> Vec<Hotspot<'t>> {
        self.tokens.hotspots(self.text, &self.spans)
    }

    /// Number of chunks the text was split into (at least one).
    #[must_use]
    pub const fn num_chunks(&self) -> usize {
        self.chunk_probabilities.len()
    }

    /// Each chunk the model scored, in order, with the stretch of the text behind it.
    #[must_use]
    pub fn chunks(&self) -> Vec<Chunk<'t>> {
        let mut previous_end = 0;
        self.chunk_tokens
            .iter()
            .zip(&self.chunk_probabilities)
            .map(|(tokens, &ai_probability)| {
                // Tokens that split one character share its range, so a chunk may start before
                // the previous one ended; keep the stretches apart.
                let (from, to) = match (self.spans.get(tokens.start), tokens.end.checked_sub(1)) {
                    (Some(first), Some(last)) if !tokens.is_empty() => {
                        let from = first.span.start.max(previous_end);
                        (from, self.spans[last].span.end.max(from))
                    }
                    _ => (previous_end, previous_end),
                };
                previous_end = to;
                Chunk {
                    text: &self.text[from..to],
                    range: from..to,
                    ai_probability,
                }
            })
            .collect()
    }

    /// Standard deviation of chunk AI probabilities.
    ///
    /// High dispersion means some chunks look AI and others human. It is reported for display
    /// only; [`Self::classification`] reads the token shares instead. `None` for a single chunk.
    ///
    /// # Panics
    ///
    /// Panics if the text has more than `u16::MAX` chunks; the pipeline caps chunks far below
    /// that.
    #[must_use]
    pub fn chunk_dispersion(&self) -> Option<f32> {
        let len = self.chunk_probabilities.len();
        if len < 2 {
            return None;
        }
        let count = f32::from(u16::try_from(len).expect("chunk count fits u16"));
        let mean = self.chunk_probabilities.iter().sum::<f32>() / count;
        let variance = self
            .chunk_probabilities
            .iter()
            .map(|p| (p - mean).powi(2))
            .sum::<f32>()
            / count;
        Some(variance.sqrt())
    }

    /// How far to trust this result.
    #[must_use]
    pub fn warnings(&self) -> Warnings {
        Warnings {
            short_text: self.token_count() < SHORT_TEXT_WARNING_TOKENS,
            mixed_content: self.is_mixed_content(),
            truncated: self.truncated,
        }
    }

    /// Whether the text shows active evidence of both human and AI passages, or substantial
    /// AI-assisted rewriting.
    fn is_mixed_content(&self) -> bool {
        self.token_count() >= MIXED_MIN_TOKENS && self.shares_mixed_by(0.0)
    }

    /// Whether the shares meet either Mixed rule with `margin` to spare on its minimum share.
    fn shares_mixed_by(&self, margin: f32) -> bool {
        let shares = self.shares();
        let ai_any = shares.ai() + shares.ai_assisted();
        ai_any.min(shares.human()) >= MIXED_MIN_SHARE + margin
            || (shares.ai_assisted() >= MIXED_ASSISTED_MIN_SHARE + margin
                && shares.ai() < MIXED_ASSISTED_MAX_AI)
    }
}

/// Log-odds of `p`, clamped so that 0 and 1 stay finite.
fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

#[cfg(test)]
mod tests {
    use is_it_slop_preprocessing::encoder::EncodedText;

    use super::*;
    use crate::{buckets::BUCKETS, calibration::RawScores};

    /// Build a 15-bucket logit vector concentrated at bucket `b`.
    fn bucket_at(b: usize) -> [f32; BUCKETS] {
        let mut arr = [-10.0_f32; BUCKETS];
        arr[b] = 10.0;
        arr
    }

    fn tok_ai() -> [f32; 3] {
        [-8.0, -8.0, 12.0]
    }

    fn tok_hu() -> [f32; 3] {
        [12.0, -8.0, -8.0]
    }

    fn tok_neutral() -> [f32; 3] {
        [0.0, 0.0, 0.0]
    }

    /// An analysis of `text` with the given document logit, chunk bucket indices, and 3-class
    /// token logits, and no spans.
    fn fake<'t>(text: &'t str, doc: f32, buckets: &[usize], tokens: &[[f32; 3]]) -> Analysis<'t> {
        fake_with(text, None, doc, buckets, tokens)
    }

    fn fake_with<'t>(
        text: &'t str,
        threshold: Option<Threshold>,
        doc: f32,
        buckets: &[usize],
        tokens: &[[f32; 3]],
    ) -> Analysis<'t> {
        Analysis::new(
            text,
            threshold,
            Scored {
                encoded: EncodedText {
                    ids: Vec::new(),
                    spans: Vec::new(),
                    chunks: vec![0..0; buckets.len()],
                },
                raw: RawScores {
                    doc_logit: doc,
                    syn_logit: doc,
                    lex_logit: doc,
                    chunk_bucket_logits: buckets.iter().map(|&b| bucket_at(b)).collect(),
                    chunk_mixed_logits: vec![0.0; buckets.len()],
                    token_logits: tokens.to_vec(),
                },
                truncated: false,
            },
        )
    }

    #[test]
    fn four_way_classification_covers_all_states() {
        let decided = |a: Analysis<'_>| (a.classification(), a.basis());
        assert_eq!(
            decided(fake("", 8.0, &[14], &vec![tok_ai(); 100])),
            (Classification::Ai, Basis::Score)
        );
        assert_eq!(
            decided(fake("", -8.0, &[0], &vec![tok_hu(); 100])),
            (Classification::Human, Basis::Score)
        );
        assert_eq!(
            decided(fake("", 0.0, &[0], &vec![tok_hu(); 100])),
            (Classification::Uncertain, Basis::Score)
        );
        // Two chunks: chunk 0 is AI (bucket 14), chunk 1 is Human (bucket 0).
        let half_and_half: Vec<[f32; 3]> = [vec![tok_ai(); 256], vec![tok_hu(); 256]].concat();
        assert_eq!(
            decided(fake("", 8.0, &[14, 0], &half_and_half)),
            (Classification::Mixed, Basis::Spans),
            "spans override even a confident AI score"
        );
        assert_eq!(
            decided(fake("", 8.0, &[0], &vec![tok_hu(); 100])),
            (Classification::Uncertain, Basis::Contradiction)
        );
        assert_eq!(
            decided(fake_with(
                "",
                Some(Threshold::new(0.4)),
                0.0,
                &[14, 0],
                &half_and_half
            )),
            (Classification::Ai, Basis::Threshold),
            "a binary threshold ignores the spans"
        );
        assert_eq!(
            fake("", 8.0, &[14], &vec![tok_ai(); 100]).classification_at(Threshold::new(1.0)),
            Classification::Human
        );
        assert!(fake("", 8.0, &[14], &vec![tok_ai(); 100]).is_ai_at(Threshold::new(0.5)));
    }

    #[test]
    fn strength_is_clear_only_well_past_the_deciding_line() {
        let ai = |doc| fake("", doc, &[14], &vec![tok_ai(); 500]);
        let sure = ai(12.0);
        assert_eq!(
            (sure.classification(), sure.strength()),
            (Classification::Ai, Strength::Clear)
        );
        // The first document logit that reaches the AI band is just past the cut-off.
        let just_ai = (0..200)
            .map(|step| ai(f32::from(u8::try_from(step).unwrap()) * 0.05))
            .find(|a| a.classification() == Classification::Ai)
            .expect("some logit reaches the AI band");
        assert_eq!(just_ai.strength(), Strength::Close);

        let uncertain = fake("", 0.0, &[0], &vec![tok_hu(); 100]);
        assert_eq!(uncertain.classification(), Classification::Uncertain);
        assert_eq!(uncertain.strength(), Strength::Close);

        let short = fake("", -12.0, &[0], &[tok_hu(); 20]);
        assert_eq!(
            (short.classification(), short.strength()),
            (Classification::Human, Strength::Close)
        );

        let half_and_half: Vec<[f32; 3]> = [vec![tok_ai(); 256], vec![tok_hu(); 256]].concat();
        let mixed = fake("", 0.0, &[14, 0], &half_and_half);
        assert_eq!(
            (mixed.classification(), mixed.strength()),
            (Classification::Mixed, Strength::Clear)
        );
    }

    #[test]
    fn texts_under_the_floor_are_too_short_unless_a_threshold_forces_a_verdict() {
        let decided = |a: Analysis<'_>| (a.classification(), a.basis(), a.strength());
        for n in [0, MIN_JUDGED_TOKENS - 1] {
            let analysis = fake("", 8.0, &[14], &vec![tok_ai(); n]);
            assert!(
                analysis.ai_probability() > DOC_AI_THRESHOLD,
                "the score is kept"
            );
            assert_eq!(
                decided(analysis),
                (Classification::Uncertain, Basis::TooShort, Strength::Close),
                "{n} tokens"
            );
        }
        assert_eq!(
            decided(fake("", 8.0, &[14], &[tok_ai(); MIN_JUDGED_TOKENS])),
            (Classification::Ai, Basis::Score, Strength::Close),
            "judged, but close under the short-text warning"
        );
        for n in [0, MIN_JUDGED_TOKENS - 1, MIN_JUDGED_TOKENS] {
            let forced = fake_with(
                "",
                Some(Threshold::new(0.5)),
                8.0,
                &[14],
                &vec![tok_ai(); n],
            );
            assert!(forced.warnings().short_text, "{n} tokens");
            assert_eq!(
                decided(forced),
                (Classification::Ai, Basis::Threshold, Strength::Close),
                "{n} tokens"
            );
        }
    }

    #[test]
    fn short_text_flag_follows_length() {
        let tokens = |n| vec![tok_hu(); n];
        assert!(
            fake("", 0.0, &[0], &tokens(SHORT_TEXT_WARNING_TOKENS - 1))
                .warnings()
                .short_text
        );
        assert!(
            !fake("", 0.0, &[0], &tokens(SHORT_TEXT_WARNING_TOKENS))
                .warnings()
                .short_text
        );
    }

    #[test]
    fn mixed_content_requires_substantial_opposing_token_shares() {
        let half_and_half: Vec<[f32; 3]> = [vec![tok_ai(); 256], vec![tok_hu(); 256]].concat();
        assert!(
            fake("", 0.0, &[14, 0], &half_and_half)
                .warnings()
                .mixed_content
        );
        assert!(
            !fake("", 0.0, &[14], &vec![tok_ai(); 120])
                .warnings()
                .mixed_content
        );
        // High chunk dispersion alone without opposing token shares does not trigger Mixed.
        assert!(
            !fake("", 0.0, &[0, 14], &vec![tok_hu(); 120])
                .warnings()
                .mixed_content
        );
        // Substantial AI-assisted share (< 50% pure AI) also marks mixed/edited content.
        let assisted: Vec<[f32; 3]> = [vec![tok_neutral(); 70], vec![tok_hu(); 50]].concat();
        assert!(fake("", 0.0, &[7], &assisted).warnings().mixed_content);
        assert_eq!(
            fake("", 0.0, &[7], &assisted).classification(),
            Classification::Mixed
        );
        // Too short for the shares to count.
        let short: Vec<[f32; 3]> = [vec![tok_ai(); 20], vec![tok_hu(); 20]].concat();
        assert!(!fake("", 0.0, &[7], &short).warnings().mixed_content);
    }

    #[test]
    fn chunk_dispersion_is_none_for_one_chunk_and_small_for_agreeing_ones() {
        assert!(fake("", 0.0, &[14], &[]).chunk_dispersion().is_none());
        let agree = fake("", 0.0, &[14, 14, 14], &[]);
        assert!(agree.chunk_dispersion().unwrap() < 1e-6);
        let split = fake("", 0.0, &[0, 14, 0, 14], &[]);
        assert!(split.chunk_dispersion().unwrap() > 0.4);
    }
}
