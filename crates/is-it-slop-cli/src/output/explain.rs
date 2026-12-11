//! Deterministic, model-grounded explanations built strictly from [`Analysis`] outputs.
//!
//! Shared by both the human-readable [`super::pretty::Pretty`] sink and [`super::agent::Agent`]
//! so both views report the exact same underlying reasons.

use is_it_slop::{
    Analysis, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, SHORT_TEXT_WARNING_TOKENS,
};

/// Minimum gap between syntactic and lexical branch AI probabilities to call out disagreement.
pub(crate) const BRANCH_DISAGREE_GAP: f32 = 0.25;

/// Crisp plain-language reasons explaining why the model produced this verdict.
pub(crate) fn reasons(analysis: &Analysis<'_>) -> Vec<String> {
    let mut out = Vec::new();
    let class = analysis.classification();
    let ai_p = analysis.ai_probability();
    let shares = analysis.shares();
    let branches = analysis.branch_scores();
    let syn = branches.syntactic_ai_probability();
    let lex = branches.lexical_ai_probability();
    let gap = branches.disagreement();
    let raw_tok = analysis.raw_token_ai_mean();
    let warnings = analysis.warnings();

    if let Some(thr) = analysis.threshold() {
        let cmp = if ai_p >= thr.value() {
            "meets"
        } else {
            "is below"
        };
        out.push(format!(
            "Document score ({:.1}% AI) {cmp} custom threshold ({:.1}%).",
            ai_p * 100.0,
            thr.value() * 100.0,
        ));
    } else {
        match class {
            Classification::AI => out.push(format!(
                "Document score ({:.1}% AI) exceeds the calibrated AI threshold ({:.1}%).",
                ai_p * 100.0,
                DOC_AI_THRESHOLD * 100.0,
            )),
            Classification::Human => out.push(format!(
                "Document score ({:.1}% AI) is below the calibrated Human threshold ({:.1}%).",
                ai_p * 100.0,
                DOC_HUMAN_THRESHOLD * 100.0,
            )),
            Classification::Mixed => out.push(format!(
                "Substantial mixed/opposing span coverage (AI {:.1}%, AI-assisted {:.1}%, human {:.1}%).",
                shares.ai() * 100.0,
                shares.ai_assisted() * 100.0,
                shares.human() * 100.0,
            )),
            _ if ai_p >= DOC_AI_THRESHOLD => out.push(format!(
                "Document head leaned AI ({:.1}%), but the token head strongly read human — demoted to Uncertain.",
                ai_p * 100.0,
            )),
            _ => out.push(format!(
                "Document score ({:.1}% AI) falls inside the Uncertain band ({:.1}%..{:.1}%).",
                ai_p * 100.0,
                DOC_HUMAN_THRESHOLD * 100.0,
                DOC_AI_THRESHOLD * 100.0,
            )),
        }
    }

    if gap >= BRANCH_DISAGREE_GAP {
        out.push(format!(
            "Structure ({:.1}% AI) and word choice ({:.1}% AI) disagree by {:.1}pp.",
            syn * 100.0,
            lex * 100.0,
            gap * 100.0,
        ));
    } else if syn >= 0.70 && lex >= 0.70 {
        out.push(format!(
            "Both structure ({:.1}% AI) and word choice ({:.1}% AI) point to AI.",
            syn * 100.0,
            lex * 100.0,
        ));
    } else if syn <= 0.30 && lex <= 0.30 {
        out.push(format!(
            "Both structure ({:.1}% AI) and word choice ({:.1}% AI) point to human.",
            syn * 100.0,
            lex * 100.0,
        ));
    }

    let crf_ai_any = shares.ai() + shares.ai_assisted();
    if analysis.token_count() > 0 && raw_tok >= 0.15 && crf_ai_any < 0.05 {
        out.push(format!(
            "Scattered AI-leaning phrases ({:.1}% raw token lean), but no contiguous AI span survived CRF decoding.",
            raw_tok * 100.0,
        ));
    } else if analysis.token_count() > 0 && raw_tok <= 0.85 && shares.ai() > 0.95 && ai_p < 0.90 {
        out.push(format!(
            "Spans decoded uniformly AI, though raw token lean is softer ({:.1}% AI).",
            raw_tok * 100.0,
        ));
    }

    if let Some(disp) = analysis.chunk_dispersion()
        && disp >= 0.20
    {
        out.push(format!(
            "Chunk scores vary noticeably across the text (dispersion {disp:.2})."
        ));
    }

    if warnings.short_text {
        out.push(format!(
            "Short text ({} tokens, under {SHORT_TEXT_WARNING_TOKENS}); probabilities are pulled toward 50%.",
            analysis.token_count(),
        ));
    }

    out
}

#[cfg(test)]
mod tests {
    use is_it_slop::{Detector, Threshold};

    use super::*;

    #[test]
    fn reasons_reflect_custom_threshold_and_short_text() {
        let analysis = Detector::new()
            .with_threshold(Threshold::new(0.5))
            .analyze("Short sample text.")
            .unwrap();
        let list = reasons(&analysis);
        assert!(
            list.iter().any(|r| r.contains("custom threshold (50.0%)")),
            "{list:?}"
        );
        assert!(list.iter().any(|r| r.contains("Short text")), "{list:?}");
    }

    #[test]
    fn reasons_explain_calibrated_uncertain_band() {
        let analysis = Detector::new()
            .analyze("See you at 3pm by the station.")
            .unwrap();
        let list = reasons(&analysis);
        assert!(
            list.iter().any(|r| r.contains("Uncertain band")),
            "{list:?}"
        );
    }
}
