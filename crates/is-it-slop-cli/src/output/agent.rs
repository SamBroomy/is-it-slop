//! Dense, ANSI-free `key: value` text for AI agents to read and distil for a person.
//!
//! One document gets a full block. Several get one `key=value` line each, so a batch stays
//! readable; `--verbose` gives every document a full block, and `--quiet` gives one line even for
//! a single document.

use std::io::{self, Write};

use is_it_slop::{Analysis, Basis};

use super::{
    Detail, RunSummary, Sink, SinkOptions,
    explain::{self, Decision, TOP_SENTENCE_MIN_AI},
    preview, report_error,
};
use crate::input::DocumentId;

const TOP_SENTENCES: usize = 3;
const PREVIEW_CHARS: usize = 120;

pub(crate) struct Agent {
    labelled: bool,
    detail: Detail,
    chunks: bool,
    spans: bool,
}

impl Agent {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            labelled: options.labelled,
            detail: options.detail,
            chunks: options.chunks,
            spans: options.spans,
        }
    }

    /// `--spans` and `--chunks` ask for per-document detail, so they need a full block.
    const fn one_line(&self) -> bool {
        match self.detail {
            Detail::Quiet => true,
            Detail::Normal => self.labelled && !self.spans && !self.chunks,
            Detail::Verbose => false,
        }
    }

    fn write_line(
        &self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        let branches = analysis.branch_scores();
        let shares = analysis.shares();
        let warnings = explain::warning_flags(analysis);
        if self.labelled {
            write!(out, "id={:?} ", id.to_string())?;
        }
        write!(
            out,
            "classification={} basis={} strength={} ai_probability={:.3} \
             structure_ai_probability={:.3} word_choice_ai_probability={:.3}",
            analysis.classification(),
            analysis.basis(),
            analysis.strength(),
            analysis.ai_probability(),
            branches.structure_ai_probability(),
            branches.word_choice_ai_probability(),
        )?;
        if analysis.basis() != Basis::TooShort {
            write!(
                out,
                " ai_share={:.3} ai_assisted_share={:.3} human_share={:.3}",
                shares.ai(),
                shares.ai_assisted(),
                shares.human(),
            )?;
        }
        writeln!(
            out,
            " warnings={}",
            if warnings.is_empty() {
                "none".to_owned()
            } else {
                warnings.join(",")
            },
        )
    }

    fn write_block(
        &self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        if self.labelled {
            writeln!(out, "--- {} ---", id.single_line())?;
        }
        let branches = analysis.branch_scores();
        let shares = analysis.shares();
        let warnings = explain::warning_flags(analysis);
        let decision = match Decision::of(analysis) {
            Decision::Bands { human_max, ai_min } => {
                format!("bands human<={human_max:.3} ai>={ai_min:.3}")
            }
            Decision::Threshold { ai_min } => format!("threshold ai>={ai_min:.3}"),
        };
        writeln!(
            out,
            "classification: {} (basis={}, strength={})",
            analysis.classification(),
            analysis.basis(),
            analysis.strength()
        )?;
        writeln!(out, "summary: {}", explain::summary(analysis))?;
        writeln!(
            out,
            "ai_probability: {:.3} ({decision})",
            analysis.ai_probability()
        )?;
        writeln!(
            out,
            "branches: structure_ai_probability={:.3} word_choice_ai_probability={:.3} \
             branch_gap={:.3}",
            branches.structure_ai_probability(),
            branches.word_choice_ai_probability(),
            branches.gap(),
        )?;
        if analysis.basis() != Basis::TooShort {
            writeln!(
                out,
                "shares: ai_share={:.3} ai_assisted_share={:.3} human_share={:.3}",
                shares.ai(),
                shares.ai_assisted(),
                shares.human(),
            )?;
        }
        writeln!(
            out,
            "tokens: token_count={} raw_token_ai_mean={:.3}",
            analysis.token_count(),
            analysis.raw_token_ai_mean(),
        )?;
        let chunks = analysis.chunks();
        let scores: Vec<String> = chunks
            .iter()
            .map(|c| format!("{:.3}", c.ai_probability()))
            .collect();
        let dispersion = analysis
            .chunk_dispersion()
            .map_or_else(String::new, |d| format!(" chunk_dispersion={d:.3}"));
        writeln!(
            out,
            "chunks: chunk_count={}{dispersion} scores=[{}]",
            chunks.len(),
            scores.join(", "),
        )?;
        writeln!(
            out,
            "warnings: {}",
            if warnings.is_empty() {
                "none".to_owned()
            } else {
                warnings.join(", ")
            }
        )?;
        let notes: Vec<String> = explain::reasons(analysis)
            .into_iter()
            .chain(explain::warnings(analysis))
            .collect();
        if !notes.is_empty() {
            writeln!(out, "why:")?;
            for note in notes {
                writeln!(out, "  - {note}")?;
            }
        }

        let top: Vec<_> = if analysis.basis() == Basis::TooShort {
            Vec::new()
        } else {
            analysis
                .top_ai_sentences(TOP_SENTENCES)
                .into_iter()
                .filter(|s| s.ai_probability() >= TOP_SENTENCE_MIN_AI)
                .collect()
        };
        if !top.is_empty() {
            writeln!(out, "top_ai_sentences:")?;
            for (i, sentence) in top.iter().enumerate() {
                writeln!(
                    out,
                    "  {}. [raw_ai={:.2}, tokens={}] {:?}",
                    i + 1,
                    sentence.ai_probability(),
                    sentence.tokens(),
                    preview(sentence.text(), PREVIEW_CHARS),
                )?;
            }
        }
        if self.chunks || self.detail == Detail::Verbose {
            writeln!(out, "chunk_texts:")?;
            for (i, chunk) in chunks.iter().enumerate() {
                writeln!(
                    out,
                    "  {}. [ai={:.3}] {:?}",
                    i + 1,
                    chunk.ai_probability(),
                    preview(chunk.text(), PREVIEW_CHARS),
                )?;
            }
        }
        if self.spans {
            writeln!(out, "spans:")?;
            for span in analysis.spans() {
                writeln!(
                    out,
                    "  - [{} tokens={} ai_probability={:.2}] {:?}",
                    span.label().as_str(),
                    span.tokens(),
                    span.ai_probability(),
                    preview(span.text(), PREVIEW_CHARS),
                )?;
            }
        }
        if self.labelled {
            writeln!(out)?;
        }
        Ok(())
    }
}

impl Sink for Agent {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        if self.one_line() {
            self.write_line(out, id, analysis)
        } else {
            self.write_block(out, id, analysis)
        }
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

#[cfg(test)]
mod tests {
    use super::{super::tests::*, *};
    use crate::input::Source;

    const TEXT: &str =
        "This is a sample sentence with enough words to score properly. Here is another sentence.";

    #[test]
    fn single_document_gets_an_ansi_free_block() {
        let out = render(
            &mut Agent::new(SinkOptions {
                spans: true,
                ..SinkOptions::default()
            }),
            &[(DocumentId::Whole(Source::Argument), Ok(analyzed(TEXT)))],
        );
        assert!(!out.contains('\u{1b}'), "agent output must not emit ANSI");
        for key in [
            "classification:",
            "summary:",
            "ai_probability:",
            "branches:",
            "shares:",
            "tokens:",
            "chunks:",
            "warnings:",
            "spans:",
        ] {
            assert!(out.contains(key), "missing {key} in:\n{out}");
        }
        assert!(!out.contains("confidence"), "{out}");
    }

    #[test]
    fn several_documents_get_one_line_each_unless_verbose() {
        let items = [(file_id(1), Ok(ai())), (file_id(2), Ok(human()))];
        let labelled = SinkOptions {
            labelled: true,
            ..SinkOptions::default()
        };
        let out = render(&mut Agent::new(labelled), &items);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 3, "{out}");
        assert!(
            lines[0].starts_with(
                "id=\"texts.txt:1\" classification=AI basis=threshold strength=close "
            ),
            "{out}"
        );
        assert!(lines[2].starts_with("summary: total=2"), "{out}");

        let verbose = render(
            &mut Agent::new(SinkOptions {
                detail: Detail::Verbose,
                ..labelled
            }),
            &items,
        );
        assert!(verbose.contains("--- texts.txt:1 ---"), "{verbose}");
        assert!(verbose.contains("chunk_texts:"), "{verbose}");

        let spans = render(
            &mut Agent::new(SinkOptions {
                spans: true,
                ..labelled
            }),
            &items,
        );
        assert!(
            spans.contains("spans:"),
            "--spans needs full blocks: {spans}"
        );
    }

    #[test]
    fn too_short_texts_omit_shares_and_top_sentences() {
        let analysis = analyzed("Hi there.");
        assert_eq!(analysis.basis(), Basis::TooShort);
        let block = render(
            &mut Agent::new(SinkOptions::default()),
            &[(DocumentId::Whole(Source::Argument), Ok(analysis.clone()))],
        );
        for absent in ["shares:", "ai_share", "top_ai_sentences:", "Short text"] {
            assert!(!block.contains(absent), "{absent} in:\n{block}");
        }
        let line = render(
            &mut Agent::new(SinkOptions {
                detail: Detail::Quiet,
                ..SinkOptions::default()
            }),
            &[(DocumentId::Whole(Source::Argument), Ok(analysis))],
        );
        assert!(!line.contains("ai_share"), "{line}");
        assert!(line.contains("warnings=is_short_text"), "{line}");
    }

    #[test]
    fn quiet_is_one_line_for_a_single_document() {
        let out = render(
            &mut Agent::new(SinkOptions {
                detail: Detail::Quiet,
                ..SinkOptions::default()
            }),
            &[(DocumentId::Whole(Source::Argument), Ok(analyzed(TEXT)))],
        );
        assert_eq!(out.lines().count(), 1, "{out}");
        assert!(out.starts_with("classification="), "{out}");
    }
}
