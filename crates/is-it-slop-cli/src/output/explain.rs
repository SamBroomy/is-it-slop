//! Plain-language wording of an [`Analysis`], shared by every output format so they all say the
//! same thing: a one-line summary of the classification, the reasons behind it, and reliability
//! warnings.

use is_it_slop::{
    Analysis, Basis, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, MIN_JUDGED_TOKENS,
    SHORT_TEXT_WARNING_TOKENS, Strength, Threshold, decision::MIXED_MIN_SHARE,
};

/// Sentences scoring below this raw AI probability are not worth listing as AI-leaning.
pub(crate) const TOP_SENTENCE_MIN_AI: f32 = 0.5;

/// A probability as a whole percentage, e.g. `54%`.
pub(crate) fn pct(value: f32) -> String {
    format!("{:.0}%", value * 100.0)
}

/// A probability to one decimal place, e.g. `85.7%`, for comparisons against a cut-off, where
/// whole percentages could read as "86% is above 86%".
fn pct1(value: f32) -> String {
    format!("{:.1}%", value * 100.0)
}

/// How the classification was decided: the calibrated bands, or a custom binary threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Decision {
    /// Human at or below `human_max`, AI at or above `ai_min`, Uncertain between.
    Bands { human_max: f32, ai_min: f32 },
    /// AI at or above `ai_min`, Human below.
    Threshold { ai_min: f32 },
}

impl Decision {
    pub(crate) fn of(analysis: &Analysis<'_>) -> Self {
        analysis.threshold().map_or(
            Self::Bands {
                human_max: DOC_HUMAN_THRESHOLD,
                ai_min: DOC_AI_THRESHOLD,
            },
            |t| Self::Threshold { ai_min: t.value() },
        )
    }

    /// The score at which the lean flips from human to AI.
    pub(crate) const fn midpoint(self) -> f32 {
        match self {
            Self::Bands { .. } => 0.5,
            Self::Threshold { ai_min } => ai_min,
        }
    }
}

/// One sentence summing up the classification, naming the rule that produced it.
pub(crate) fn summary(analysis: &Analysis<'_>) -> String {
    let ai = analysis.ai_probability();
    let branches = analysis.branch_scores();
    match (analysis.classification(), analysis.basis()) {
        (Classification::Human, Basis::Score) => match analysis.strength() {
            Strength::Clear => "Clearly reads as human-written.".to_owned(),
            _ => "Leans human-written, but it is a close call.".to_owned(),
        },
        (Classification::Ai, Basis::Score) => match analysis.strength() {
            Strength::Clear => "Clearly reads as AI-generated.".to_owned(),
            _ => "Leans AI-generated, but it is a close call.".to_owned(),
        },
        (Classification::Uncertain, Basis::Score) if analysis.warnings().short_text => format!(
            "Short text, inconclusive ({} tokens).",
            analysis.token_count()
        ),
        (Classification::Uncertain, Basis::Score) if branches.is_split() => {
            "Too close to call: structure and word choice disagree.".to_owned()
        }
        (Classification::Uncertain, Basis::Score) => {
            format!(
                "Too close to call: {} AI is between the Human and AI cutoffs.",
                pct(ai)
            )
        }
        (_, Basis::Contradiction) => format!(
            "Scores AI overall ({}), but the sentences read human.",
            pct(ai)
        ),
        (_, Basis::Spans) => mixed_summary(analysis),
        (_, Basis::TooShort) => format!(
            "Too short to judge: {} tokens, under {MIN_JUDGED_TOKENS}.",
            analysis.token_count()
        ),
        (class, Basis::Threshold) => {
            let side = if class.is_ai() {
                "at or above"
            } else {
                "below"
            };
            let threshold = analysis.threshold().map_or(0.0, Threshold::value);
            format!(
                "{} AI is {side} the --threshold cutoff ({}).",
                pct1(ai),
                pct1(threshold)
            )
        }
        (class, _) => format!("{class}."),
    }
}

/// `Mixed`: describe the actual sentence mix directly rather than contrasting it against the
/// whole-text score.
fn mixed_summary(analysis: &Analysis<'_>) -> String {
    let shares = analysis.shares();
    let hu = shares.human();
    let aa = shares.ai_assisted();
    let ai = shares.ai();
    // Below the minimum human share, Mixed comes from the AI-assisted rule.
    if hu < MIXED_MIN_SHARE {
        if ai >= 0.05 {
            return format!(
                "Mix of AI-assisted ({}) and AI ({}) passages.",
                pct(aa),
                pct(ai)
            );
        }
        return format!(
            "Reads as AI-assisted ({}): human writing rewritten by AI.",
            pct(aa)
        );
    }

    let mut parts = vec![format!("human ({})", pct(hu))];
    if aa >= 0.05 {
        parts.push(format!("AI-assisted ({})", pct(aa)));
    }
    if ai >= 0.05 {
        parts.push(format!("AI ({})", pct(ai)));
    }
    if parts.len() == 1 {
        if aa >= ai {
            parts.push(format!("AI-assisted ({})", pct(aa)));
        } else {
            parts.push(format!("AI ({})", pct(ai)));
        }
    }
    match parts.as_slice() {
        [a, b] => format!("Mix of {a} and {b} passages."),
        [a, b, c] => format!("Mix of {a}, {b} and {c} passages."),
        _ => format!("Mix of {} passages.", parts.join(", ")),
    }
}

/// Explain how the whole-text `Overall` score relates to the `Sentences` breakdown on `Mixed`.
fn mixed_reason(analysis: &Analysis<'_>) -> String {
    let ai_prob = analysis.ai_probability();
    let shares = analysis.shares();
    let hu = shares.human();
    let aa = shares.ai_assisted();
    let ai = shares.ai();
    let ai_kind = if ai >= 0.05 && aa >= 0.05 {
        "AI/AI-assisted"
    } else if aa > ai {
        "AI-assisted"
    } else {
        "AI"
    };

    if hu < MIXED_MIN_SHARE {
        format!(
            "Overall ({}) scores the whole text; sentences read as AI-assisted.",
            pct(ai_prob)
        )
    } else if ai_prob >= DOC_AI_THRESHOLD {
        format!(
            "Overall ({}) is AI-presence likelihood; clear {ai_kind} parts push it high.",
            pct(ai_prob)
        )
    } else if ai_prob <= DOC_HUMAN_THRESHOLD {
        format!(
            "Overall ({}) stays low, though {} of sentences read as {ai_kind}.",
            pct(ai_prob),
            pct(aa + ai)
        )
    } else {
        format!(
            "Overall ({}) sits in the middle as sentences split human and {ai_kind}.",
            pct(ai_prob)
        )
    }
}

/// The evidence behind the classification, beyond what [`summary`] says.
pub(crate) fn reasons(analysis: &Analysis<'_>) -> Vec<String> {
    let mut out = Vec::new();
    let shares = analysis.shares();
    let branches = analysis.branch_scores();
    let structure = branches.structure_ai_probability();
    let word_choice = branches.word_choice_ai_probability();
    let raw = analysis.raw_token_ai_mean();

    match (analysis.classification(), analysis.basis()) {
        (Classification::Human, Basis::Score) => out.push(format!(
            "The score ({} AI) is at or below the Human cutoff ({}).",
            pct1(analysis.ai_probability()),
            pct1(DOC_HUMAN_THRESHOLD)
        )),
        (Classification::Ai, Basis::Score) => out.push(format!(
            "The score ({} AI) is at or above the AI cutoff ({}).",
            pct1(analysis.ai_probability()),
            pct1(DOC_AI_THRESHOLD)
        )),
        (_, Basis::Score) => out.push(format!(
            "Scores between {} and {} AI are too close to call.",
            pct(DOC_HUMAN_THRESHOLD),
            pct(DOC_AI_THRESHOLD)
        )),
        (_, Basis::Spans) => out.push(mixed_reason(analysis)),
        (_, Basis::Contradiction) => out.push(format!(
            "{} of the text reads human, so the AI score is not trusted.",
            pct(shares.human())
        )),
        (_, Basis::TooShort) => out.push(format!(
            "Under {MIN_JUDGED_TOKENS} tokens the score ({} AI) is too unreliable to decide on.",
            pct(analysis.ai_probability())
        )),
        _ => {}
    }

    // A split or a short text is a close call too, but its own line already says so.
    let class = analysis.classification();
    if analysis.strength() == Strength::Close
        && class != Classification::Uncertain
        && !branches.is_split()
        && !analysis.warnings().short_text
    {
        out.push(
            match (class, analysis.basis()) {
                (Classification::Mixed, _) => {
                    "Close call: the sentence mix is only just enough for Mixed."
                }
                (_, Basis::Threshold) => "Close call: the score is near the --threshold cutoff.",
                (Classification::Ai, _) => "Close call: the score is near the AI cutoff.",
                _ => "Close call: the score is near the Human cutoff.",
            }
            .to_owned(),
        );
    }

    if analysis.basis() != Basis::TooShort {
        if branches.is_split() {
            out.push(format!(
                "Structure ({} AI) and word choice ({} AI) disagree.",
                pct(structure),
                pct(word_choice)
            ));
        } else if structure >= 0.7 && word_choice >= 0.7 {
            out.push("Structure and word choice both read AI.".to_owned());
        } else if structure <= 0.3 && word_choice <= 0.3 {
            out.push("Structure and word choice both read human.".to_owned());
        }

        let ai_any = shares.ai() + shares.ai_assisted();
        if analysis.token_count() > 0 && raw >= 0.15 && ai_any < 0.05 {
            out.push(format!(
                "Some phrases lean AI ({}), but no AI passage was long enough to count.",
                pct(raw)
            ));
        } else if analysis.token_count() > 0
            && raw <= 0.85
            && shares.ai() > 0.95
            && analysis.ai_probability() < 0.9
        {
            out.push(format!(
                "Every sentence reads AI, though the word-level signal is softer ({} AI).",
                pct(raw)
            ));
        }
    }

    if let Some(spread) = analysis.chunk_dispersion()
        && spread >= 0.20
    {
        out.push(format!(
            "Parts of the text score very differently (chunk spread {spread:.2})."
        ));
    }
    out
}

/// Caveats on how far to trust the result.
pub(crate) fn warnings(analysis: &Analysis<'_>) -> Vec<String> {
    let flags = analysis.warnings();
    let mut out = Vec::new();
    // Under the floor the summary already says the text is too short to judge.
    if flags.short_text && analysis.basis() != Basis::TooShort {
        out.push(format!(
            "Short text ({} tokens): under {SHORT_TEXT_WARNING_TOKENS}, scores are less reliable.",
            analysis.token_count()
        ));
    }
    if let Some(cut) = analysis.truncation() {
        out.push(format!(
            "Long text: only the first {} tokens were read, {} of {} characters ({:.1}%).",
            cut.tokens_read,
            cut.chars_read,
            cut.chars_total,
            percent(cut.chars_read, cut.chars_total),
        ));
    }
    // Without a threshold, mixed content is the Mixed classification itself.
    if flags.mixed_content && analysis.basis() == Basis::Threshold {
        out.push("The sentences suggest mixed authorship, which --threshold ignores.".to_owned());
    }
    out
}

/// The machine names of the raised warnings, for the agent and JSON formats.
pub(crate) fn warning_flags(analysis: &Analysis<'_>) -> Vec<&'static str> {
    let flags = analysis.warnings();
    [
        (flags.short_text, "is_short_text"),
        (flags.truncated, "is_truncated"),
        (flags.mixed_content, "is_mixed_content"),
    ]
    .into_iter()
    .filter_map(|(raised, name)| raised.then_some(name))
    .collect()
}

/// `part` as a percentage of `whole`, for display.
#[expect(
    clippy::cast_precision_loss,
    reason = "character counts stay far below 2^52"
)]
fn percent(part: usize, whole: usize) -> f64 {
    part as f64 * 100.0 / whole as f64
}

#[cfg(test)]
mod tests {
    use is_it_slop::Detector;

    use super::*;

    #[test]
    fn custom_threshold_is_named_in_the_summary() {
        let analysis = Detector::new()
            .with_threshold(Threshold::new(0.5))
            .analyze("Short sample text.")
            .unwrap();
        assert!(
            summary(&analysis).contains("the --threshold cutoff (50.0%)"),
            "{}",
            summary(&analysis)
        );
        assert!(warnings(&analysis)[0].starts_with("Short text"));
    }

    const GETTYSBURG: &str = "Four score and seven years ago our fathers brought forth on this \
        continent, a new nation, conceived in Liberty, and dedicated to the proposition that all \
        men are created equal. Now we are engaged in a great civil war, testing whether that \
        nation, or any nation so conceived and so dedicated, can long endure. We are met on a \
        great battle-field of that war. We have come to dedicate a portion of that field, as a \
        final resting place for those who here gave their lives that that nation might live. It \
        is altogether fitting and proper that we should do this. But, in a larger sense, we can \
        not dedicate, we can not consecrate, we can not hallow this ground.";

    fn close_call_lines(analysis: &Analysis<'_>) -> Vec<String> {
        reasons(analysis)
            .into_iter()
            .filter(|r| r.starts_with("Close call"))
            .collect()
    }

    #[test]
    fn strength_shows_in_the_summary_and_close_calls_say_why() {
        let clear = Detector::new().analyze(GETTYSBURG).unwrap();
        assert_eq!(clear.strength(), Strength::Clear);
        assert_eq!(summary(&clear), "Clearly reads as human-written.");
        assert_eq!(close_call_lines(&clear), Vec::<String>::new());

        // The text scores about 2% AI, so a 3% threshold leaves it a close Human call.
        let near = Detector::new()
            .with_threshold(Threshold::new(0.03))
            .analyze(GETTYSBURG)
            .unwrap();
        assert_eq!(near.strength(), Strength::Close);
        assert_eq!(
            close_call_lines(&near),
            ["Close call: the score is near the --threshold cutoff."]
        );

        // A short text is close, but its warning already says why.
        let short = Detector::new()
            .analyze(
                "This is a sample sentence with enough words to score properly. Here is \
                 another sentence.",
            )
            .unwrap();
        assert_ne!(short.basis(), Basis::TooShort);
        assert_eq!(short.strength(), Strength::Close);
        assert_eq!(close_call_lines(&short), Vec::<String>::new());
        assert!(warnings(&short)[0].starts_with("Short text"));

        // Under the floor the summary says it, so no short-text warning repeats it.
        let too_short = Detector::new().analyze("A short note.").unwrap();
        assert_eq!(too_short.basis(), Basis::TooShort);
        assert_eq!(warnings(&too_short), Vec::<String>::new());
    }

    #[test]
    fn mixed_from_ai_assisted_rewriting_alone_does_not_claim_human_passages() {
        // Reads almost entirely AI-assisted with no human share: Mixed through the AI-assisted
        // rule, which needs no human passages.
        let text = "On May 14th, JrockRevolution.com and Anime Network launched Bento BeatBox, which \
                    became available On Demand across the United States. For viewers who couldn't \
                    catch it on television, a ten-minute onsite preview was also offered. Hosted by \
                    Xion of VAEIDOS, the premiere showcased five artists, both longtime favorites and \
                    rising talents: Gackt, VAMPS, LUNA SEA, Angelo, and DELUHI. The episode also \
                    featured a convention segment and a live news update, courtesy of Ai Aota. While \
                    strong interest was anticipated, the response exceeded expectations: Bento \
                    BeatBox drew over 40,000 views and claimed the #6 spot in Anime Network's \
                    rankings.";
        let analysis = Detector::new().analyze(text).unwrap();
        assert_eq!(analysis.classification(), Classification::Mixed);
        assert!(analysis.shares().human() < 0.05);
        let line = summary(&analysis);
        assert!(line.starts_with("Reads as AI-assisted"), "{line}");
        assert!(!line.contains("human."), "{line}");
    }

    #[test]
    fn mixed_with_high_overall_score_explains_overall_vs_sentences() {
        let spliced = format!(
            "{GETTYSBURG} In today's rapidly evolving digital landscape, the intersection of \
             artificial intelligence and modern education represents a transformative paradigm \
             shift that offers unprecedented opportunities for personalized learning. By \
             leveraging sophisticated algorithms and data-driven insights, educators can tailor \
             instructional materials to meet the diverse needs of individual students, thereby \
             fostering deeper engagement and cultivating essential critical-thinking skills. \
             Furthermore, these innovative tools empower teachers to streamline administrative \
             workflows, allowing them to dedicate more meaningful time to mentorship and holistic \
             student development. Ultimately, embracing these technological advancements with \
             thoughtful ethical frameworks will pave the way for a more equitable, dynamic, and \
             future-ready educational ecosystem."
        );
        let analysis = Detector::new().analyze(&spliced).unwrap();
        assert_eq!(analysis.classification(), Classification::Mixed);
        let line = summary(&analysis);
        assert!(line.starts_with("Mix of human ("), "{line}");
        assert!(!line.contains("but"), "{line}");
        let why = reasons(&analysis);
        assert!(why[0].contains("AI-presence likelihood"), "{why:?}");
    }

    #[test]
    fn short_uncertain_text_is_inconclusive_not_too_short_to_judge() {
        let analysis = Detector::new()
            .analyze(
                "The meeting moved to Thursday because the room was booked, so please bring \
                 your notes and a laptop to the second floor.",
            )
            .unwrap();
        assert_eq!(
            (analysis.classification(), analysis.basis()),
            (Classification::Uncertain, Basis::Score)
        );
        assert!(analysis.warnings().short_text);
        assert_eq!(summary(&analysis), "Short text, inconclusive (24 tokens).");
    }

    #[test]
    fn text_under_the_floor_says_it_is_too_short_to_judge() {
        let analysis = Detector::new().analyze("See you at 3pm.").unwrap();
        assert_eq!(
            (analysis.classification(), analysis.basis()),
            (Classification::Uncertain, Basis::TooShort)
        );
        assert!(
            summary(&analysis).starts_with("Too short to judge"),
            "{}",
            summary(&analysis)
        );
        assert!(
            reasons(&analysis)[0].contains("too unreliable to decide on"),
            "{:?}",
            reasons(&analysis)
        );
        assert!(
            reasons(&analysis)
                .iter()
                .all(|r| !r.starts_with("Structure and word choice")),
            "{:?}",
            reasons(&analysis)
        );
    }
}
