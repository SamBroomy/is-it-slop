//! The human-readable sink: calibrated spectrum bar with band markers, optional 2D Branch Map
//! (`Structure × Word Choice`), cleanly separated signal rows, deterministic explanations, and
//! warnings.

use std::io::{self, Write};

use is_it_slop::{
    Analysis, Chunk, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD,
    SHORT_TEXT_WARNING_TOKENS, Verdict,
};
use owo_colors::{OwoColorize, Style};

use super::{Detail, RunSummary, Sink, SinkOptions, explain, preview, report_error};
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

const BAR_WIDTH: usize = 20;
const SPECTRUM_WIDTH: usize = 28;
const GRID_HALF_W: usize = 13;
const GRID_WIDTH: usize = GRID_HALF_W * 2 + 1; // 27 cols: 13 left + 1 center divider + 13 right
const GRID_HEIGHT: usize = 5; // 2 top + 1 center divider + 2 bottom
const GRID_Y_PAD: usize = 14;
const CHUNK_PREVIEW_CHARS: usize = 60;
const SENTENCE_PREVIEW_CHARS: usize = 88;
const TOP_SENTENCES: usize = 3;

#[expect(
    clippy::struct_excessive_bools,
    reason = "independent display switches, one per command line flag"
)]
pub(crate) struct Pretty {
    labelled: bool,
    color: bool,
    detail: Detail,
    grid: bool,
    chunks: bool,
    spans: bool,
}

impl Pretty {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            labelled: options.labelled,
            color: options.color,
            detail: options.detail,
            grid: options.grid,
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
        let ai_prob = analysis.ai_probability();
        let human_prob = analysis.human_probability();
        let margin = analysis.confidence();
        let warnings = analysis.warnings();

        writeln!(out)?;
        writeln!(
            out,
            "  {}  {}  {}",
            self.paint(&format!("{:<12}", "Verdict"), STYLE_HEADER),
            self.class_label(class, &class.to_string()),
            self.paint(
                &format!(
                    "({:.1}% AI · {:.1}% Human · {:.0}% certainty)",
                    ai_prob * 100.0,
                    human_prob * 100.0,
                    margin * 100.0,
                ),
                STYLE_DIM,
            ),
        )?;

        self.write_spectrum(out, analysis)?;

        if self.detail == Detail::Quiet {
            return Ok(());
        }

        if self.grid {
            self.write_branch_grid(out, analysis)?;
        }

        // Cleanly separated Signals block so every diagnostic has breathing room.
        let branches = analysis.branch_scores();
        let syn = branches.syntactic_ai_probability();
        let lex = branches.lexical_ai_probability();
        let gap_note = if branches.disagreement() >= explain::BRANCH_DISAGREE_GAP {
            self.paint(
                &format!(
                    "  ({:.1}pp gap — branches disagree)",
                    branches.disagreement() * 100.0
                ),
                STYLE_WARN,
            )
        } else {
            String::new()
        };

        writeln!(out)?;
        writeln!(out, "  {}", self.paint("Signals", STYLE_HEADER))?;
        writeln!(
            out,
            "    {:<13} {}",
            "Structure",
            self.paint(
                &format!("{:.1}% AI", syn * 100.0),
                if syn >= 0.5 {
                    STYLE_AI_BAR
                } else {
                    STYLE_HUMAN_BAR
                },
            ),
        )?;
        writeln!(
            out,
            "    {:<13} {}{}",
            "Word choice",
            self.paint(
                &format!("{:.1}% AI", lex * 100.0),
                if lex >= 0.5 {
                    STYLE_AI_BAR
                } else {
                    STYLE_HUMAN_BAR
                },
            ),
            gap_note,
        )?;

        if analysis.token_count() > 0 {
            let shares = analysis.shares();
            let raw_mean = analysis.raw_token_ai_mean();
            let crf_ai_any = shares.ai() + shares.ai_assisted();
            writeln!(
                out,
                "    {:<13} {} · {} · {}",
                "Spans (CRF)",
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
            if self.detail == Detail::Verbose || (raw_mean - crf_ai_any).abs() >= 0.12 {
                let tok_note = if self.detail == Detail::Verbose {
                    format!("  ({} tokens)", analysis.token_count())
                } else {
                    String::new()
                };
                writeln!(
                    out,
                    "    {:<13} {}{}",
                    "Raw tokens",
                    self.paint(&format!("{:.1}% AI", raw_mean * 100.0), STYLE_DIM),
                    self.paint(&tok_note, STYLE_DIM),
                )?;
            }
        }

        let reasons = explain::reasons(analysis);
        if !reasons.is_empty() {
            writeln!(out)?;
            writeln!(out, "  {}", self.paint("Why", STYLE_HEADER))?;
            for reason in reasons {
                writeln!(out, "    • {reason}")?;
            }
        }

        if self.detail == Detail::Verbose {
            if analysis.num_chunks() > 1 {
                let num_chunks = analysis.num_chunks();
                writeln!(out)?;
                writeln!(out, "  {}", self.paint("Chunk Analysis", STYLE_HEADER))?;
                let chunks_f = f32::from(u16::try_from(num_chunks).expect("chunk count fits u16"));
                let chunks_t = ((chunks_f - 4.0) / 6.0).clamp(0.0, 1.0);
                writeln!(
                    out,
                    "    {:<13} {}",
                    "Chunks",
                    self.truecolor(&num_chunks.to_string(), rose_rgb(chunks_t))
                )?;
                if let Some(dispersion) = analysis.chunk_dispersion() {
                    writeln!(
                        out,
                        "    {:<13} {}",
                        "Dispersion",
                        self.truecolor(
                            &format!("{dispersion:.3}"),
                            rose_rgb(1.0 - (dispersion * 3.0).min(1.0))
                        )
                    )?;
                }
            }

            let top_sents = analysis.top_ai_sentences(TOP_SENTENCES);
            if !top_sents.is_empty() {
                writeln!(out)?;
                writeln!(
                    out,
                    "  {}",
                    self.paint("Top AI-Leaning Sentences", STYLE_HEADER)
                )?;
                for (i, sent) in top_sents.iter().enumerate() {
                    let style = if sent.ai_probability() >= 0.5 {
                        STYLE_AI_BAR
                    } else {
                        STYLE_DIM
                    };
                    writeln!(
                        out,
                        "    {}  {}  {}",
                        i + 1,
                        self.paint(&format!("{:>5.1}%", sent.ai_probability() * 100.0), style),
                        self.paint(&preview(sent.text(), SENTENCE_PREVIEW_CHARS), STYLE_DIM),
                    )?;
                }
            }
        }

        if warnings.short_text {
            writeln!(out)?;
            writeln!(
                out,
                "  {}",
                self.paint(
                    &format!(
                        "Warning: short input (under {SHORT_TEXT_WARNING_TOKENS} tokens) — lower reliability"
                    ),
                    STYLE_WARN
                )
            )?;
        }
        if warnings.truncated {
            writeln!(out)?;
            writeln!(
                out,
                "  {}",
                self.paint(
                    "Warning: long input — only the first part was read",
                    STYLE_WARN
                )
            )?;
        }
        if warnings.mixed_content && !class.is_mixed() {
            writeln!(out)?;
            writeln!(
                out,
                "  {}",
                self.paint("Warning: possible mixed human/AI content", STYLE_WARN)
            )?;
        }

        // Last: marked text and chunk list can be long, so the summary stays at the top.
        if self.spans {
            self.write_marked(out, analysis)?;
        }
        if self.chunks {
            self.write_chunks(out, &analysis.chunks())?;
        }
        Ok(())
    }

    /// Fixed-direction `Human -> AI` spectrum bar with calibrated band markers and a `▲` pointer.
    fn write_spectrum(&self, out: &mut dyn Write, analysis: &Analysis<'_>) -> io::Result<()> {
        let ai_prob = analysis.ai_probability();
        let class = analysis.classification();
        let bar_style = match class {
            Classification::Human => STYLE_HUMAN_BAR,
            Classification::AI => STYLE_AI_BAR,
            Classification::Mixed => STYLE_MIXED_BAR,
            _ => STYLE_UNCERTAIN_BAR,
        };
        let marker = scale_col(ai_prob, SPECTRUM_WIDTH);
        let ticks: Vec<usize> = analysis.threshold().map_or_else(
            || {
                vec![
                    scale_col(DOC_HUMAN_THRESHOLD, SPECTRUM_WIDTH),
                    scale_col(DOC_AI_THRESHOLD, SPECTRUM_WIDTH),
                ]
            },
            |thr| vec![scale_col(thr.value(), SPECTRUM_WIDTH)],
        );

        let mut bar = String::with_capacity(SPECTRUM_WIDTH * 3);
        for col in 0..SPECTRUM_WIDTH {
            if col == marker {
                bar.push('◆');
            } else if ticks.contains(&col) {
                bar.push('│');
            } else if col < marker {
                bar.push('━');
            } else {
                bar.push('─');
            }
        }
        writeln!(
            out,
            "  {}  {} [{}] {}",
            self.paint(&format!("{:<12}", "Spectrum"), STYLE_HEADER),
            self.paint("Human", STYLE_HUMAN_LABEL),
            self.paint(&bar, bar_style),
            self.paint("AI", STYLE_AI_LABEL),
        )?;

        // Align under spectrum interior: "  " + 12 + "  " + "Human [" = 23 chars.
        // Omit a band tick label if the pointer label would collide with it.
        let mut legend = vec![' '; SPECTRUM_WIDTH + 6];
        let ptr_label = format!("▲{:.0}%", ai_prob * 100.0);
        let ptr_end = marker + ptr_label.chars().count();
        let mut place_tick = |col: usize, text: &str| {
            let tick_end = col + text.chars().count();
            if tick_end < marker || ptr_end < col {
                place_str(&mut legend, col, text);
            }
        };
        if let Some(thr) = analysis.threshold() {
            place_tick(
                scale_col(thr.value(), SPECTRUM_WIDTH),
                &format!("{:.0}%", thr.value() * 100.0),
            );
        } else {
            place_tick(
                scale_col(DOC_HUMAN_THRESHOLD, SPECTRUM_WIDTH),
                &format!("{:.0}%", DOC_HUMAN_THRESHOLD * 100.0),
            );
            place_tick(
                scale_col(DOC_AI_THRESHOLD, SPECTRUM_WIDTH),
                &format!("{:.0}%", DOC_AI_THRESHOLD * 100.0),
            );
        }
        place_str(&mut legend, marker, &ptr_label);
        let legend_s: String = legend.into_iter().collect();
        writeln!(
            out,
            "{}{}",
            " ".repeat(23),
            self.paint(legend_s.trim_end(), STYLE_DIM),
        )
    }

    /// 2D Branch Map plotting the two independent document branches:
    /// X = Structure (syntactic AI %, left=Human, right=AI)
    /// Y = Word choice (lexical AI %, bottom=Human, top=AI).
    fn write_branch_grid(&self, out: &mut dyn Write, analysis: &Analysis<'_>) -> io::Result<()> {
        let branches = analysis.branch_scores();
        let syn = branches.syntactic_ai_probability();
        let lex = branches.lexical_ai_probability();
        let class = analysis.classification();
        let dot_col = scale_col(syn, GRID_WIDTH);
        let dot_row = GRID_HEIGHT - 1 - scale_col(lex, GRID_HEIGHT);
        let dot_char = if class.is_mixed() { '◆' } else { '●' };
        let dot_style = match class {
            Classification::Human => STYLE_HUMAN_LABEL,
            Classification::AI => STYLE_AI_LABEL,
            Classification::Mixed => STYLE_MIXED_LABEL,
            _ => STYLE_UNCERTAIN_LABEL,
        };

        writeln!(out)?;
        writeln!(
            out,
            "  {}",
            self.paint("Branch Map (Structure × Word Choice)", STYLE_HEADER)
        )?;
        let border = format!("┌{}┬{}┐", "─".repeat(GRID_HALF_W), "─".repeat(GRID_HALF_W));
        writeln!(
            out,
            "  {}{}",
            " ".repeat(GRID_Y_PAD),
            self.paint(&border, STYLE_DIM)
        )?;

        for row in 0..GRID_HEIGHT {
            let y_lbl = match row {
                0 => "          AI  ",
                2 => " Word choice  ",
                4 => "       Human  ",
                _ => "              ",
            };
            let mut inner = String::new();
            for col in 0..GRID_WIDTH {
                if row == dot_row && col == dot_col {
                    inner.push_str(&self.paint(&dot_char.to_string(), dot_style));
                } else if row == GRID_HEIGHT / 2 && col == GRID_HALF_W {
                    inner.push_str(&self.paint("┼", STYLE_DIM));
                } else if row == GRID_HEIGHT / 2 {
                    inner.push_str(&self.paint("─", STYLE_DIM));
                } else if col == GRID_HALF_W {
                    inner.push_str(&self.paint("│", STYLE_DIM));
                } else {
                    inner.push(' ');
                }
            }
            let right_note = match row {
                0 => self.paint("  top-right: Both AI", STYLE_DIM),
                1 => self.paint("  top-left:  Word-choice AI only", STYLE_DIM),
                3 => self.paint("  bot-right: Structure AI only", STYLE_DIM),
                4 => self.paint("  bot-left:  Both Human", STYLE_DIM),
                _ => String::new(),
            };
            let left_edge = if row == GRID_HEIGHT / 2 { "├" } else { "│" };
            let right_edge = if row == GRID_HEIGHT / 2 { "┤" } else { "│" };
            writeln!(
                out,
                "  {}{}{}{}{}",
                self.paint(y_lbl, STYLE_DIM),
                self.paint(left_edge, STYLE_DIM),
                inner,
                self.paint(right_edge, STYLE_DIM),
                right_note,
            )?;
        }

        let bottom = format!("└{}┴{}┘", "─".repeat(GRID_HALF_W), "─".repeat(GRID_HALF_W));
        writeln!(
            out,
            "  {}{}",
            " ".repeat(GRID_Y_PAD),
            self.paint(&bottom, STYLE_DIM)
        )?;
        writeln!(
            out,
            "  {}{}",
            " ".repeat(GRID_Y_PAD),
            self.paint("Human     Structure        AI", STYLE_DIM),
        )
    }

    /// The input text with the stretches that read as AI, AI-assisted, or human marked.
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

    /// One line per chunk: its AI score as a bar and the start of its text.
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
            let preview = self.paint(&preview(chunk.text(), CHUNK_PREVIEW_CHARS), STYLE_DIM);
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

fn place_str(buf: &mut [char], col: usize, text: &str) {
    for (offset, ch) in text.chars().enumerate() {
        if let Some(slot) = buf.get_mut(col + offset) {
            *slot = ch;
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "clamped [0, 1] scaled into small terminal width"
)]
fn scale_col(value: f32, width: usize) -> usize {
    if width <= 1 {
        return 0;
    }
    (value.clamp(0.0, 1.0) * (width - 1) as f32).round() as usize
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

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is rounded and clamped to [0, 255] before the cast"
)]
const fn channel(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

fn mix(from: f32, to: f32, t: f32) -> f32 {
    from + t * (to - from)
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
            ..SinkOptions::default()
        }
    }

    fn one(analysis: Analysis<'_>) -> Vec<(DocumentId, super::super::Item<'_>)> {
        vec![(DocumentId::Whole(Source::Argument), Ok(analysis))]
    }

    #[test]
    fn preview_collapses_whitespace_and_cuts_long_text() {
        assert_eq!(
            preview("First   chunk\nof the document.", CHUNK_PREVIEW_CHARS),
            "First chunk of the document."
        );
        let long = preview(&"x".repeat(200), CHUNK_PREVIEW_CHARS);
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
                preview(chunk.text(), CHUNK_PREVIEW_CHARS)
            );
            assert!(out.contains(&line), "missing {line:?} in {out}");
        }

        let without = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(!without.lines().any(|l| l == "Chunks"), "{without}");
    }

    #[test]
    fn signals_and_spans_are_listed_when_there_are_tokens() {
        let analysis = analyzed("Some text with a few tokens in it.");
        let shares = analysis.shares();
        let out = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(out.contains("Signals"), "{out}");
        assert!(out.contains("Structure"), "{out}");
        assert!(out.contains("Word choice"), "{out}");
        assert!(out.contains("Spans (CRF)"), "{out}");
        assert!(out.contains("Why"), "{out}");
        assert!(
            out.contains(&format!("AI {:.1}%", shares.ai() * 100.0)),
            "{out}"
        );
    }

    #[test]
    fn grid_renders_closed_branch_map_when_enabled() {
        let analysis = analyzed("This is a sample paragraph to render on the 2D branch map.");
        let out = render(
            &mut Pretty::new(SinkOptions {
                grid: true,
                ..options(false)
            }),
            &one(analysis),
        );
        assert!(
            out.contains("Branch Map (Structure × Word Choice)"),
            "{out}"
        );
        assert!(
            out.contains('┌') && out.contains('┐') && out.contains('└') && out.contains('┘'),
            "{out}"
        );
        assert!(out.contains('●') || out.contains('◆'), "{out}");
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
    fn single_document_has_spectrum_and_no_summary() {
        let analysis = analyzed("Some text to look at.");
        let class = analysis.classification();
        let out = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(out.contains(&class.to_string()), "{out}");
        assert!(out.contains("Spectrum"), "{out}");
        assert!(out.contains("certainty"), "{out}");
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
        assert!(!quiet.contains("Signals"), "{quiet}");
        assert!(!quiet.contains("Why"), "{quiet}");

        let verbose = render(
            &mut Pretty::new(SinkOptions {
                detail: Detail::Verbose,
                grid: true,
                ..options(false)
            }),
            &one(analysis),
        );
        assert!(verbose.contains("Chunk Analysis"), "{verbose}");
        assert!(verbose.contains("Branch Map"), "{verbose}");
        assert!(
            verbose.contains(&format!("Chunks        {chunks}")),
            "{verbose}"
        );
    }

    #[test]
    fn short_texts_are_warned_about_and_long_ones_are_not() {
        let short = render(
            &mut Pretty::new(options(false)),
            &one(analyzed("Hi there.")),
        );
        assert!(short.contains("short input"), "{short}");
        let text = LONG.repeat(40);
        let long = render(
            &mut Pretty::new(options(false)),
            &one(Detector::new().analyze(&text).unwrap()),
        );
        assert!(!long.contains("short input"), "{long}");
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
