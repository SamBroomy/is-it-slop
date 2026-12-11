//! The human-readable sink: a probability bar, the calibrated confidence, the token shares and
//! warnings.

use std::io::{self, Write};

use is_it_slop::{Analysis, Chunk, Classification, SHORT_TEXT_WARNING_TOKENS, Verdict};
use owo_colors::{OwoColorize, Style};

use super::{Detail, RunSummary, Sink, SinkOptions, report_error};
use crate::input::DocumentId;

const STYLE_HEADER: Style = Style::new().bold();
const STYLE_DIM: Style = Style::new().dimmed();
const STYLE_WARN: Style = Style::new().yellow();
const STYLE_AI_LABEL: Style = Style::new().cyan().bold();
const STYLE_HUMAN_LABEL: Style = Style::new().truecolor(0xFF, 0x8C, 0x00).bold();
const STYLE_MIXED_LABEL: Style = Style::new().magenta().bold();
const STYLE_UNCERTAIN_LABEL: Style = Style::new().yellow().bold();
const STYLE_AI_BAR: Style = Style::new().cyan();
const STYLE_HUMAN_BAR: Style = Style::new().truecolor(0xFF, 0x8C, 0x00);
const STYLE_MIXED_BAR: Style = Style::new().magenta();
const STYLE_UNCERTAIN_BAR: Style = Style::new().yellow();

// "Human" (5 chars) is the widest label; BAR_WIDTH matches render_bar's visual width.
const LABEL_WIDTH: usize = 5;
const BAR_WIDTH: usize = 20;
/// Characters of each chunk's text shown in the chunk list.
const CHUNK_PREVIEW_CHARS: usize = 60;

#[expect(
    clippy::struct_excessive_bools,
    reason = "independent display switches, one per command line flag"
)]
pub(crate) struct Pretty {
    labelled: bool,
    color: bool,
    detail: Detail,
    chunks: bool,
    spans: bool,
}

impl Pretty {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            labelled: options.labelled,
            color: options.color,
            detail: options.detail,
            chunks: options.chunks,
            spans: options.spans,
        }
    }

    fn paint(&self, text: &str, style: Style) -> String {
        if self.color {
            style.style(text).to_string()
        } else {
            text.to_owned()
        }
    }

    fn truecolor(&self, text: &str, (r, g, b): (u8, u8, u8)) -> String {
        if self.color {
            text.truecolor(r, g, b).to_string()
        } else {
            text.to_owned()
        }
    }

    fn write_block(&self, out: &mut dyn Write, analysis: &Analysis<'_>) -> io::Result<()> {
        let class = analysis.classification();
        let human_prob = analysis.human_probability();
        let ai_prob = analysis.ai_probability();
        let margin = analysis.confidence();
        let warnings = analysis.warnings();

        let ai_dominant = match class {
            Classification::AI => true,
            Classification::Human => false,
            _ => ai_prob >= 0.5,
        };
        let (bar_value, left_class, right_class) = if ai_dominant {
            (ai_prob, Classification::AI, Classification::Human)
        } else {
            (human_prob, Classification::Human, Classification::AI)
        };
        let bar_style = match class {
            Classification::Human => STYLE_HUMAN_BAR,
            Classification::AI => STYLE_AI_BAR,
            Classification::Mixed => STYLE_MIXED_BAR,
            _ => STYLE_UNCERTAIN_BAR,
        };
        let bar = self.paint(&render_bar(bar_value), bar_style);

        // Left = stronger pole probability, right = other pole probability.
        let left_pct = format!("{:.1}%", bar_value * 100.0);
        let right_pct = format!("{:.1}%", (1.0 - bar_value) * 100.0);
        let left_label = self.class_label(left_class, &format!("{left_class:>LABEL_WIDTH$}"));
        let right_label = self.class_label(right_class, &format!("{right_class:<LABEL_WIDTH$}"));

        writeln!(out)?;
        writeln!(
            out,
            "  {} {}",
            self.paint(&format!("{:<12}", "Verdict"), STYLE_HEADER),
            self.class_label(class, &class.to_string()),
        )?;
        writeln!(out, "  {left_label}  [{bar}]  {right_label}")?;

        // Indent to align percentages inside the [ ]: 2sp + LABEL_WIDTH + 2sp + "["
        let pct_indent = " ".repeat(LABEL_WIDTH + 5);
        let pct_right_width = BAR_WIDTH - left_pct.len();
        writeln!(out, "{pct_indent}{left_pct}{right_pct:>pct_right_width$}")?;

        if self.detail == Detail::Quiet {
            return Ok(());
        }

        if self.detail == Detail::Verbose && analysis.num_chunks() > 1 {
            let num_chunks = analysis.num_chunks();
            let chunk_dispersion = analysis.chunk_dispersion();
            writeln!(out)?;
            writeln!(out, "{}", self.paint("Chunk Analysis", STYLE_HEADER))?;
            let chunks_f = f32::from(u16::try_from(num_chunks).expect("chunk count fits u16"));
            let chunks_t = ((chunks_f - 4.0) / 6.0).clamp(0.0, 1.0);
            writeln!(
                out,
                "  {:<12} {}",
                "Chunks",
                self.truecolor(&num_chunks.to_string(), rose_rgb(chunks_t))
            )?;
            if let Some(dispersion) = chunk_dispersion {
                writeln!(
                    out,
                    "  {:<12} {}",
                    "Dispersion",
                    self.truecolor(
                        &format!("{dispersion:.3}"),
                        rose_rgb(1.0 - (dispersion * 3.0).min(1.0))
                    )
                )?;
            }
        }

        writeln!(out)?;
        let confidence_label = self.paint(&format!("{:<12}", "Confidence"), STYLE_HEADER);
        let confidence =
            self.truecolor(&format!("{:>5.1}%", margin * 100.0), confidence_rgb(margin));
        writeln!(out, "  {confidence_label} {confidence}")?;

        if analysis.token_count() > 0 {
            let shares = analysis.shares();
            let label = self.paint(&format!("{:<12}", "Token shares"), STYLE_HEADER);
            writeln!(
                out,
                "  {label} {} {} {}",
                self.paint(&format!("AI {:.1}%", shares.ai() * 100.0), STYLE_AI_BAR),
                self.paint(
                    &format!("AI-assisted {:.1}%", shares.ai_assisted() * 100.0),
                    STYLE_MIXED_BAR
                ),
                self.paint(
                    &format!("human {:.1}%", shares.human() * 100.0),
                    STYLE_HUMAN_BAR
                ),
            )?;
            if self.detail == Detail::Verbose {
                let label = self.paint(&format!("{:<12}", "Tokens"), STYLE_HEADER);
                writeln!(out, "  {label} {}", analysis.token_count())?;
            }
        }

        if warnings.short_text {
            writeln!(out)?;
            writeln!(
                out,
                "{}",
                self.paint(
                    &format!(
                        "Short input (under {SHORT_TEXT_WARNING_TOKENS} tokens) — lower reliability"
                    ),
                    STYLE_WARN
                )
            )?;
        }
        if warnings.truncated {
            writeln!(out)?;
            writeln!(
                out,
                "{}",
                self.paint("Long input — only the first part was read", STYLE_WARN)
            )?;
        }
        if warnings.mixed_content && !class.is_mixed() {
            writeln!(out)?;
            writeln!(
                out,
                "{}",
                self.paint("Possible mixed human/AI content", STYLE_WARN)
            )?;
        } else if margin < 0.3 && !class.is_uncertain() && !class.is_mixed() {
            writeln!(out)?;
            writeln!(
                out,
                "{}",
                self.paint("Low confidence — prediction uncertain", STYLE_WARN)
            )?;
        }

        // Last: the text and the list can be long, and the summary above should not scroll away.
        if self.spans {
            self.write_marked(out, analysis)?;
        }
        if self.chunks {
            self.write_chunks(out, &analysis.chunks())?;
        }
        Ok(())
    }

    /// The input text with the stretches that read as AI or human marked: coloured, or in
    /// `[[ai: ...]]` brackets without colour.
    fn write_marked(&self, out: &mut dyn Write, analysis: &Analysis<'_>) -> io::Result<()> {
        let text = analysis.text();
        writeln!(out)?;
        let legend = if self.color {
            String::new()
        } else {
            " ([[ai: ...]], [[ai-assisted: ...]] and [[human: ...]])".to_owned()
        };
        writeln!(
            out,
            "{}{}",
            self.paint("Text", STYLE_HEADER),
            self.paint(&legend, STYLE_DIM)
        )?;
        if self.color {
            writeln!(
                out,
                "{} {} {}",
                self.paint("AI", STYLE_AI_BAR),
                self.paint("AI-assisted", STYLE_MIXED_BAR),
                self.paint("human", STYLE_HUMAN_BAR)
            )?;
        }
        let mut rendered = String::with_capacity(text.len());
        let mut at = 0;
        for spot in analysis.hotspots() {
            // Two tokens that split one character share its range, so neighbours can touch.
            let start = spot.range().start.max(at);
            let end = spot.range().end.max(start);
            rendered.push_str(&text[at..start]);
            rendered.push_str(&self.mark(spot.verdict(), &text[start..end]));
            at = end;
        }
        rendered.push_str(&text[at..]);
        writeln!(out, "{}", rendered.trim_end())
    }

    fn mark(&self, verdict: Verdict, text: &str) -> String {
        let (style, name) = match verdict {
            Verdict::Ai => (STYLE_AI_BAR, "ai"),
            Verdict::AiAssisted => (STYLE_MIXED_BAR, "ai-assisted"),
            Verdict::Human => (STYLE_HUMAN_BAR, "human"),
            _ => return text.to_owned(),
        };
        if self.color {
            self.paint(text, style)
        } else {
            format!("[[{name}: {text}]]")
        }
    }

    /// One line per chunk: its AI score as a bar and the start of its text. The bar is always
    /// AI-oriented and coloured by which side of 0.5 the chunk score falls, not by the run's
    /// threshold.
    fn write_chunks(&self, out: &mut dyn Write, chunks: &[Chunk<'_>]) -> io::Result<()> {
        writeln!(out)?;
        writeln!(out, "{}", self.paint("Chunks", STYLE_HEADER))?;
        let index_width = chunks.len().to_string().len();
        for (i, chunk) in chunks.iter().enumerate() {
            let ai = chunk.ai_probability();
            let style = if ai >= 0.5 {
                STYLE_AI_BAR
            } else {
                STYLE_HUMAN_BAR
            };
            let bar = self.paint(&render_bar(ai), style);
            let pct = format!("{:>5.1}% AI", ai * 100.0);
            let preview = self.paint(&preview(chunk.text()), STYLE_DIM);
            writeln!(out, "  {:>index_width$}  [{bar}]  {pct}  {preview}", i + 1)?;
        }
        Ok(())
    }

    fn class_label(&self, class: Classification, text: &str) -> String {
        let style = match class {
            Classification::AI => STYLE_AI_LABEL,
            Classification::Human => STYLE_HUMAN_LABEL,
            Classification::Mixed => STYLE_MIXED_LABEL,
            _ => STYLE_UNCERTAIN_LABEL,
        };
        self.paint(text, style)
    }
}

/// The start of a chunk on one line: whitespace collapsed, cut at [`CHUNK_PREVIEW_CHARS`].
fn preview(text: &str) -> String {
    let mut out: String = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(CHUNK_PREVIEW_CHARS + 1)
        .collect();
    if out.chars().count() > CHUNK_PREVIEW_CHARS {
        out.truncate(
            out.char_indices()
                .nth(CHUNK_PREVIEW_CHARS)
                .map_or(out.len(), |(i, _)| i),
        );
        out.push('…');
    }
    out
}

impl Sink for Pretty {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        if self.labelled {
            writeln!(out, "--- {id} ---")?;
        }
        self.write_block(out, analysis)?;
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
        let mut parts = vec![
            format!("{} AI", summary.ai),
            format!("{} Human", summary.human),
        ];
        if summary.mixed > 0 {
            parts.push(format!("{} Mixed", summary.mixed));
        }
        if summary.uncertain > 0 {
            parts.push(format!("{} Uncertain", summary.uncertain));
        }
        if summary.errors > 0 {
            parts.push(format!("{} failed", summary.errors));
        }
        writeln!(
            out,
            "{} documents: {}",
            summary.documents(),
            parts.join(", ")
        )
    }
}

/// Round an interpolated channel value and clamp it to a byte.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is rounded and clamped to [0, 255] before the cast"
)]
const fn channel(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

/// Linear interpolation between two channel endpoints.
fn mix(from: f32, to: f32, t: f32) -> f32 {
    from + t * (to - from)
}

fn confidence_rgb(value: f32) -> (u8, u8, u8) {
    let t = value.clamp(0.0, 1.0);
    (
        channel(mix(130.0, 204.0, t)),
        channel(mix(55.0, 153.0, t)),
        channel(mix(185.0, 255.0, t)),
    )
}

fn rose_rgb(t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    (
        channel(mix(185.0, 255.0, t)),
        channel(mix(75.0, 176.0, t)),
        channel(mix(115.0, 204.0, t)),
    )
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is clamped to [0, 1], so the rounded product is in [0, BAR_WIDTH]"
)]
fn bar_fill(value: f32) -> usize {
    let width = BAR_WIDTH as f32;
    (value.clamp(0.0, 1.0) * width).round() as usize
}

fn render_bar(value: f32) -> String {
    let filled = bar_fill(value);
    format!("{}{}", "█".repeat(filled), "░".repeat(BAR_WIDTH - filled))
}

#[cfg(test)]
mod tests {
    use is_it_slop::Detector;

    use super::{super::tests::*, *};
    use crate::input::Source;

    const LONG: &str = "The quick brown fox jumps over the lazy dog while contemplating the \
                        nature of statistical language models and their outputs. ";

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "test helper; the flag is named at its call sites"
    )]
    fn options(labelled: bool) -> SinkOptions {
        SinkOptions {
            labelled,
            color: false,
            detail: Detail::Normal,
            chunks: false,
            spans: false,
        }
    }

    fn one(analysis: Analysis<'_>) -> Vec<(DocumentId, super::super::Item<'_>)> {
        vec![(DocumentId::Whole(Source::Argument), Ok(analysis))]
    }

    #[test]
    fn preview_collapses_whitespace_and_cuts_long_text() {
        assert_eq!(
            preview("First   chunk\nof the document."),
            "First chunk of the document."
        );
        let long = preview(&"x".repeat(200));
        assert!(long.ends_with('…'));
        assert_eq!(
            long.chars().filter(|&c| c == 'x').count(),
            CHUNK_PREVIEW_CHARS
        );
    }

    #[test]
    fn chunk_list_shows_one_scored_line_per_chunk() {
        let text = LONG.repeat(40);
        let analysis = Detector::new().analyze(&text).unwrap();
        let chunks = analysis.chunks();
        assert!(chunks.len() > 1);

        let mut sink = Pretty::new(SinkOptions {
            chunks: true,
            ..options(false)
        });
        let out = render(&mut sink, &one(analysis.clone()));
        assert!(out.lines().any(|l| l == "Chunks"), "{out}");
        for (i, chunk) in chunks.iter().enumerate() {
            let line = format!(
                "  {}  [{}]  {:>5.1}% AI  {}",
                i + 1,
                render_bar(chunk.ai_probability()),
                chunk.ai_probability() * 100.0,
                preview(chunk.text())
            );
            assert!(out.contains(&line), "missing {line:?} in {out}");
        }

        let without = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(!without.lines().any(|l| l == "Chunks"), "{without}");
    }

    #[test]
    fn token_shares_are_listed_when_there_are_tokens() {
        let analysis = analyzed("Some text with a few tokens in it.");
        let shares = analysis.shares();
        let out = render(&mut Pretty::new(options(false)), &one(analysis));
        let line = format!(
            "Token shares AI {:.1}% AI-assisted {:.1}% human {:.1}%",
            shares.ai() * 100.0,
            shares.ai_assisted() * 100.0,
            shares.human() * 100.0
        );
        assert!(out.contains(&line), "{out}");
    }

    #[test]
    fn spans_mark_the_stretches_that_read_as_ai_or_human() {
        let text = LONG.repeat(60);
        let analysis = Detector::new().analyze(&text).unwrap();
        let hotspots = analysis.hotspots();
        assert!(!hotspots.is_empty(), "a long text has at least one hotspot");

        let mut sink = Pretty::new(SinkOptions {
            spans: true,
            ..options(false)
        });
        let out = render(&mut sink, &one(analysis.clone()));
        assert!(
            out.contains("Text ([[ai: ...]], [[ai-assisted: ...]] and [[human: ...]])"),
            "{out}"
        );
        for spot in &hotspots {
            let name = match spot.verdict() {
                Verdict::Ai => "ai",
                Verdict::AiAssisted => "ai-assisted",
                _ => "human",
            };
            assert!(
                out.contains(&format!("[[{name}: {}]]", spot.text())),
                "{out}"
            );
        }
        let without = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(!without.contains("[["), "{without}");
    }

    #[test]
    fn single_document_has_bar_and_confidence_and_no_summary() {
        let analysis = analyzed("Some text to look at.");
        let class = analysis.classification();
        let confidence = format!(
            "{:<12} {:>5.1}%",
            "Confidence",
            analysis.confidence() * 100.0
        );
        let out = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(out.contains(&class.to_string()), "{out}");
        assert!(out.contains("Human") && out.contains("AI"), "{out}");
        assert!(out.contains(&confidence), "{out}");
        assert!(!out.contains("documents:"), "{out}");
        assert!(!out.contains("---"), "{out}");
    }

    #[test]
    fn labelled_run_has_headers_and_summary() {
        let out = render(
            &mut Pretty::new(options(true)),
            &[
                (file_id(1), Ok(ai())),
                (file_id(2), Err(failed())),
                (file_id(3), Ok(human())),
            ],
        );
        assert!(out.contains("--- texts.txt:1 ---"), "{out}");
        assert!(out.contains("--- texts.txt:3 ---"), "{out}");
        assert!(!out.contains("texts.txt:2"), "errors go to stderr: {out}");
        assert!(
            out.ends_with("3 documents: 1 AI, 1 Human, 1 failed\n"),
            "{out}"
        );
    }

    #[test]
    fn quiet_and_verbose_toggle_sections() {
        let text = LONG.repeat(40);
        let analysis = Detector::new().analyze(&text).unwrap();
        let chunks = analysis.num_chunks();

        let quiet = render(
            &mut Pretty::new(SinkOptions {
                detail: Detail::Quiet,
                ..options(false)
            }),
            &one(analysis.clone()),
        );
        assert!(!quiet.contains("Confidence"), "{quiet}");

        let verbose = render(
            &mut Pretty::new(SinkOptions {
                detail: Detail::Verbose,
                ..options(false)
            }),
            &one(analysis),
        );
        assert!(verbose.contains("Chunk Analysis"), "{verbose}");
        assert!(
            verbose.contains(&format!("Chunks       {chunks}")),
            "{verbose}"
        );
    }

    #[test]
    fn short_texts_are_warned_about_and_long_ones_are_not() {
        let short = render(
            &mut Pretty::new(options(false)),
            &one(analyzed("Hi there.")),
        );
        assert!(short.contains("Short input"), "{short}");
        let text = LONG.repeat(40);
        let long = render(
            &mut Pretty::new(options(false)),
            &one(Detector::new().analyze(&text).unwrap()),
        );
        assert!(!long.contains("Short input"), "{long}");
    }

    #[test]
    fn color_flag_controls_ansi() {
        let plain = render(&mut Pretty::new(options(false)), &one(ai()));
        assert!(!plain.contains('\u{1b}'), "{plain}");
        let coloured = render(
            &mut Pretty::new(SinkOptions {
                color: true,
                ..options(false)
            }),
            &one(ai()),
        );
        assert!(coloured.contains('\u{1b}'), "{coloured}");
    }
}
