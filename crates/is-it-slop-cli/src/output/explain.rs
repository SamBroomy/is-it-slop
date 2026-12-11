//! Plain-language wording of an [`Analysis`], shared by every output format so they all say the
//! same thing: a one-line summary of the verdict, the reasons behind it, and reliability warnings.

use is_it_slop::{
    Analysis, Basis, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD,
    SHORT_TEXT_WARNING_TOKENS, Threshold,
};

/// Minimum gap between the structure and word-choice AI probabilities to call them split.
pub(crate) const BRANCH_SPLIT_GAP: f32 = 0.25;

/// Sentences scoring below this raw AI probability are not worth listing as AI-leaning.
pub(crate) const TOP_SENTENCE_MIN_AI: f32 = 0.5;

/// A probability as a whole percentage, e.g. `54%`.
pub(crate) fn pct(value: f32) -> String {
    format!("{:.0}%", value * 100.0)
}

/// How the verdict was decided: the calibrated bands, or a custom binary threshold.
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

/// One sentence summing up the verdict, naming the rule that produced it.
pub(crate) fn summary(analysis: &Analysis<'_>) -> String {
    let ai = analysis.ai_probability();
    let branches = analysis.branch_scores();
    match (analysis.classification(), analysis.basis()) {
        (Classification::Human, Basis::Score) => "Reads as human-written.".to_owned(),
        (Classification::AI, Basis::Score) => "Reads as AI-generated.".to_owned(),
        (Classification::Uncertain, Basis::Score) if analysis.warnings().short_text => format!(
            "Too short to judge reliably ({} tokens).",
            analysis.token_count()
        ),
        (Classification::Uncertain, Basis::Score)
            if branches.disagreement() >= BRANCH_SPLIT_GAP =>
        {
            "Too close to call: structure and word choice disagree.".to_owned()
        }
        (Classification::Uncertain, Basis::Score) => {
            format!("Too close to call: {} AI is between the bands.", pct(ai))
        }
        (_, Basis::Contradiction) => format!(
            "Scores AI overall ({}), but the sentences read human.",
            pct(ai)
        ),
        (_, Basis::Spans) => mixed_summary(analysis),
        (class, Basis::Threshold) => {
            let side = if class.is_ai() {
                "at or above"
            } else {
                "below"
            };
            let threshold = analysis.threshold().map_or(0.0, Threshold::value);
            format!(
                "{} AI is {side} your threshold ({}).",
                pct(ai),
                pct(threshold)
            )
        }
        (class, _) => format!("{class}."),
    }
}

/// `Mixed`: the overall lean, contrasted with the share of the text that reads the other way.
fn mixed_summary(analysis: &Analysis<'_>) -> String {
    let ai = analysis.ai_probability();
    let shares = analysis.shares();
    if ai < 0.5 {
        let (share, kind) = if shares.ai() >= 0.05 && shares.ai_assisted() >= 0.05 {
            (shares.ai() + shares.ai_assisted(), "AI or AI-assisted")
        } else if shares.ai_assisted() > shares.ai() {
            (shares.ai_assisted(), "AI-assisted")
        } else {
            (shares.ai(), "AI")
        };
        format!(
            "Leans human overall ({} AI), but {} reads as {kind}.",
            pct(ai),
            pct(share)
        )
    } else {
        format!(
            "Leans AI overall ({}), but {} reads as human.",
            pct(ai),
            pct(shares.human())
        )
    }
}

/// The evidence behind the verdict, beyond what [`summary`] says.
pub(crate) fn reasons(analysis: &Analysis<'_>) -> Vec<String> {
    let mut out = Vec::new();
    let shares = analysis.shares();
    let branches = analysis.branch_scores();
    let structure = branches.syntactic_ai_probability();
    let word_choice = branches.lexical_ai_probability();
    let raw = analysis.raw_token_ai_mean();

    match (analysis.classification(), analysis.basis()) {
        (Classification::Human, Basis::Score) => out.push(format!(
            "The score ({} AI) is below the Human cutoff ({}).",
            pct(analysis.ai_probability()),
            pct(DOC_HUMAN_THRESHOLD)
        )),
        (Classification::AI, Basis::Score) => out.push(format!(
            "The score ({} AI) is above the AI cutoff ({}).",
            pct(analysis.ai_probability()),
            pct(DOC_AI_THRESHOLD)
        )),
        (_, Basis::Score) => out.push(format!(
            "Scores between {} and {} AI are too close to call.",
            pct(DOC_HUMAN_THRESHOLD),
            pct(DOC_AI_THRESHOLD)
        )),
        (_, Basis::Spans) => out
            .push("Mixed is decided sentence by sentence, whatever the overall score.".to_owned()),
        (_, Basis::Contradiction) => out.push(format!(
            "{} of the text reads human, so the AI score is not trusted.",
            pct(shares.human())
        )),
        _ => {}
    }

    if branches.disagreement() >= BRANCH_SPLIT_GAP {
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
            "Some phrases lean AI ({}), but no AI stretch was long enough to count.",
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
    if flags.short_text {
        out.push(format!(
            "Short text ({} tokens): under {SHORT_TEXT_WARNING_TOKENS}, scores are less reliable.",
            analysis.token_count()
        ));
    }
    if flags.truncated {
        out.push("Long text: only the first part was read.".to_owned());
    }
    // Without a threshold, mixed content is the Mixed verdict itself.
    if flags.mixed_content && analysis.basis() == Basis::Threshold {
        out.push("The sentences suggest mixed authorship, which a threshold ignores.".to_owned());
    }
    out
}

/// The machine names of the raised warnings, for the agent and JSON formats.
pub(crate) fn warning_flags(analysis: &Analysis<'_>) -> Vec<&'static str> {
    let flags = analysis.warnings();
    [
        (flags.short_text, "short_text"),
        (flags.truncated, "truncated"),
        (flags.mixed_content, "mixed_content"),
    ]
    .into_iter()
    .filter_map(|(raised, name)| raised.then_some(name))
    .collect()
}

#[cfg(test)]
mod tests {
    use is_it_slop::{Detector, Threshold};

    use super::*;

    #[test]
    fn custom_threshold_is_named_in_the_summary() {
        let analysis = Detector::new()
            .with_threshold(Threshold::new(0.5))
            .analyze("Short sample text.")
            .unwrap();
        assert!(
            summary(&analysis).contains("your threshold (50%)"),
            "{}",
            summary(&analysis)
        );
        assert!(warnings(&analysis)[0].starts_with("Short text"));
    }

    #[test]
    fn short_uncertain_text_says_it_is_too_short() {
        let analysis = Detector::new()
            .analyze("See you at 3pm by the station.")
            .unwrap();
        assert_eq!(analysis.classification(), Classification::Uncertain);
        assert!(
            summary(&analysis).starts_with("Too short"),
            "{}",
            summary(&analysis)
        );
        assert!(
            reasons(&analysis)
                .iter()
                .any(|r| r.contains("too close to call")),
            "{:?}",
            reasons(&analysis)
        );
    }
}
