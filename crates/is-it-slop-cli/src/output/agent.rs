//! Dense, ANSI-free structured plain-text sink built for AI agents to read and distill.

use std::io::{self, Write};

use is_it_slop::{Analysis, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD};

use super::{RunSummary, Sink, SinkOptions, explain, report_error};
use crate::input::DocumentId;

const TOP_SENTENCES: usize = 3;
const SENTENCE_PREVIEW_CHARS: usize = 120;

pub(crate) struct Agent {
    labelled: bool,
    spans: bool,
}

impl Agent {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            labelled: options.labelled,
            spans: options.spans,
        }
    }
}

impl Sink for Agent {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        if self.labelled {
            writeln!(out, "--- {id} ---")?;
        }
        let class = analysis.classification();
        let ai_p = analysis.ai_probability();
        let hu_p = analysis.human_probability();
        let conf = analysis.confidence();
        let branches = analysis.branch_scores();
        let shares = analysis.shares();
        let warnings = analysis.warnings();
        let chunks = analysis.chunks();

        if let Some(thr) = analysis.threshold() {
            writeln!(
                out,
                "verdict: {class} (ai={ai_p:.3}, human={hu_p:.3}, confidence={conf:.3}, custom_threshold={:.3})",
                thr.value(),
            )?;
        } else {
            writeln!(
                out,
                "verdict: {class} (ai={ai_p:.3}, human={hu_p:.3}, confidence={conf:.3}, bands: human<={DOC_HUMAN_THRESHOLD:.3}, ai>={DOC_AI_THRESHOLD:.3})",
            )?;
        }
        writeln!(
            out,
            "branches: syntactic_ai={:.3} lexical_ai={:.3} disagreement={:.3}",
            branches.syntactic_ai_probability(),
            branches.lexical_ai_probability(),
            branches.disagreement(),
        )?;
        writeln!(
            out,
            "tokens: count={} raw_ai_mean={:.3} crf_spans=(ai={:.1}%, ai_assisted={:.1}%, human={:.1}%)",
            analysis.token_count(),
            analysis.raw_token_ai_mean(),
            shares.ai() * 100.0,
            shares.ai_assisted() * 100.0,
            shares.human() * 100.0,
        )?;
        let chunk_scores: Vec<String> = chunks
            .iter()
            .map(|c| format!("{:.3}", c.ai_probability()))
            .collect();
        match analysis.chunk_dispersion() {
            Some(disp) => writeln!(
                out,
                "chunks: count={} dispersion={disp:.3} scores=[{}]",
                chunks.len(),
                chunk_scores.join(", "),
            )?,
            None => writeln!(
                out,
                "chunks: count={} scores=[{}]",
                chunks.len(),
                chunk_scores.join(", "),
            )?,
        }

        let mut warn_list = Vec::new();
        if warnings.short_text {
            warn_list.push("short_text");
        }
        if warnings.mixed_content {
            warn_list.push("mixed_content");
        }
        if warnings.truncated {
            warn_list.push("truncated");
        }
        writeln!(
            out,
            "warnings: {}",
            if warn_list.is_empty() {
                "none".to_owned()
            } else {
                warn_list.join(", ")
            }
        )?;

        writeln!(out, "why:")?;
        for reason in explain::reasons(analysis) {
            writeln!(out, "  - {reason}")?;
        }

        let top = analysis.top_ai_sentences(TOP_SENTENCES);
        if !top.is_empty() {
            writeln!(out, "top_ai_sentences:")?;
            for (i, sent) in top.iter().enumerate() {
                writeln!(
                    out,
                    "  {}. [raw_ai={:.2}, tokens={}] {:?}",
                    i + 1,
                    sent.ai_probability(),
                    sent.tokens(),
                    collapse(sent.text(), SENTENCE_PREVIEW_CHARS),
                )?;
            }
        }

        if self.spans {
            writeln!(out, "spans:")?;
            for spot in analysis.hotspots() {
                writeln!(
                    out,
                    "  - [{} tokens={} crf_ai={:.2}] {:?}",
                    spot.verdict(),
                    spot.tokens(),
                    spot.probability(),
                    collapse(spot.text(), SENTENCE_PREVIEW_CHARS),
                )?;
            }
        }
        if self.labelled {
            writeln!(out)?;
        }
        Ok(())
    }

    fn emit_error(
        &mut self,
        _out: &mut dyn Write,
        id: &DocumentId,
        error: &anyhow::Error,
    ) -> io::Result<()> {
        report_error(self.labelled, id, error);
        Ok(())
    }

    fn finish(&mut self, out: &mut dyn Write, summary: &RunSummary) -> io::Result<()> {
        if !self.labelled {
            return Ok(());
        }
        writeln!(
            out,
            "summary: total={} ai={} human={} mixed={} uncertain={} errors={}",
            summary.documents(),
            summary.ai,
            summary.human,
            summary.mixed,
            summary.uncertain,
            summary.errors,
        )
    }
}

fn collapse(text: &str, max_chars: usize) -> String {
    let mut out: String = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max_chars + 1)
        .collect();
    if out.chars().count() > max_chars {
        out.truncate(
            out.char_indices()
                .nth(max_chars)
                .map_or(out.len(), |(i, _)| i),
        );
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{super::tests::*, *};

    #[test]
    fn agent_output_is_structured_and_ansi_free() {
        let out = render(
            &mut Agent::new(SinkOptions {
                spans: true,
                ..SinkOptions::default()
            }),
            &[(
                file_id(1),
                Ok(analyzed(
                    "This is a sample sentence with enough words to score properly. Here is another sentence.",
                )),
            )],
        );
        assert!(!out.contains('\u{1b}'), "agent output must not emit ANSI");
        for key in [
            "verdict:",
            "branches:",
            "tokens:",
            "chunks:",
            "warnings:",
            "why:",
            "top_ai_sentences:",
            "spans:",
        ] {
            assert!(out.contains(key), "missing {key} in:\n{out}");
        }
    }
}
