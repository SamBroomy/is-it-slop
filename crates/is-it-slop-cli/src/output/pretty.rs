//! The human-readable sink.
//!
//! One document gets a block of rows drawn on a shared Human -> AI axis: the overall score, the
//! sentence-level shares, and the two branches behind the score. A run of several documents gets
//! one compact row each and a summary, unless `--verbose` asks for full blocks.

use std::io::{self, Write};

use is_it_slop::{Analysis, Basis, Chunk, Classification, TokenShares, Verdict};
use owo_colors::Style;

use super::{
    Detail, RunSummary, Sink, SinkOptions,
    explain::{self, BRANCH_SPLIT_GAP, Decision, TOP_SENTENCE_MIN_AI, pct},
    preview, report_error,
};
use crate::input::DocumentId;

const HUMAN_RGB: (u8, u8, u8) = (0xFF, 0x8C, 0x00);

const STYLE_HEADER: Style = Style::new().bold();
const STYLE_DIM: Style = Style::new().dimmed();
const STYLE_WARN: Style = Style::new().yellow();
const STYLE_AI: Style = Style::new().cyan();
const STYLE_HUMAN: Style = Style::new().truecolor(HUMAN_RGB.0, HUMAN_RGB.1, HUMAN_RGB.2);
const STYLE_MIXED: Style = Style::new().magenta();
const STYLE_AI_TRACK: Style = Style::new().cyan().dimmed();
const STYLE_HUMAN_TRACK: Style = Style::new()
    .truecolor(HUMAN_RGB.0, HUMAN_RGB.1, HUMAN_RGB.2)
    .dimmed();
const STYLE_UNCERTAIN_TRACK: Style = Style::new().yellow().dimmed();

/// Cells in a block's axis, 0% to 100% AI.
const TRACK: usize = 36;
/// Cells in a compact row's axis.
const COMPACT_TRACK: usize = 20;
/// Width of the row labels, so every axis starts in the same column.
const LABEL: usize = 12;
/// Width of the longest verdict, `Uncertain`, so the text after it never moves.
const VERDICT: usize = 9;
const INDENT: &str = "  ";
/// The terminal width a block fits in.
const WIDTH: usize = 80;
/// Column where an axis starts; captions and tick labels line up with it.
const AXIS_COLUMN: usize = INDENT.len() + LABEL + 1;

const CHUNK_PREVIEW_CHARS: usize = 60;
const SENTENCE_PREVIEW_CHARS: usize = 68;
const TOP_SENTENCES: usize = 3;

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

    /// Several documents get one row each, unless `--verbose`, `--spans` or `--chunks` asks for
    /// per-document detail.
    fn compact(&self) -> bool {
        self.labelled && self.detail != Detail::Verbose && !self.spans && !self.chunks
    }

    fn verdict(&self, class: Classification) -> String {
        let style = match class {
            Classification::AI => STYLE_AI,
            Classification::Human => STYLE_HUMAN,
            Classification::Mixed => STYLE_MIXED,
            _ => STYLE_WARN,
        };
        self.paint(&format!("{:<VERDICT$}", class.to_string()), style.bold())
    }

    fn write_block(&self, out: &mut dyn Write, analysis: &Analysis<'_>) -> io::Result<()> {
        let verbose = self.detail == Detail::Verbose;
        writeln!(out)?;
        writeln!(
            out,
            "{INDENT}{}   {}",
            self.verdict(analysis.classification()),
            explain::summary(analysis)
        )?;
        writeln!(out)?;

        let ai = analysis.ai_probability();
        writeln!(
            out,
            "{}",
            row(
                "Overall",
                &self.overall_track(analysis, TRACK),
                &format!("{} AI", pct(ai)),
                ""
            )
        )?;
        writeln!(out, "{}", self.ticks(Decision::of(analysis)))?;
        if verbose {
            let caption = match Decision::of(analysis) {
                Decision::Bands { .. } => "Whole-text score. The dotted band is too close to call.",
                Decision::Threshold { .. } => "The whole text's score against your threshold.",
            };
            self.caption(out, caption)?;
        }

        if self.detail == Detail::Quiet {
            return self.write_bullets(out, &[], &explain::warnings(analysis));
        }

        if analysis.token_count() > 0 {
            let shares = analysis.shares();
            let bar = format!(
                "{INDENT}{:<LABEL$} {}",
                "Sentences",
                self.sentence_bar(shares)
            );
            // Three shares do not fit beside the bar in 80 columns; they go underneath.
            if AXIS_COLUMN + TRACK + 2 + share_list_width(shares) <= WIDTH {
                writeln!(out, "{bar}  {}", self.share_list(shares))?;
            } else {
                writeln!(out, "{bar}")?;
                writeln!(
                    out,
                    "{}{}",
                    " ".repeat(AXIS_COLUMN),
                    self.share_list(shares)
                )?;
            }
            if verbose {
                self.caption(out, "Each sentence read as human, AI-assisted or AI.")?;
            }
        }
        writeln!(out)?;

        let branches = analysis.branch_scores();
        let structure = branches.syntactic_ai_probability();
        let word_choice = branches.lexical_ai_probability();
        writeln!(
            out,
            "{}",
            row(
                "Structure",
                &self.dot_track(structure, TRACK),
                &format!("{} AI", pct(structure)),
                ""
            )
        )?;
        if verbose {
            self.caption(out, "Sentence rhythm, punctuation and flow.")?;
        }
        let split = if branches.disagreement() >= BRANCH_SPLIT_GAP {
            self.paint(
                &format!("{:.0} pts apart", branches.disagreement() * 100.0),
                STYLE_WARN,
            )
        } else {
            String::new()
        };
        writeln!(
            out,
            "{}",
            row(
                "Word choice",
                &self.dot_track(word_choice, TRACK),
                &format!("{} AI", pct(word_choice)),
                &split
            )
        )?;
        if verbose {
            self.caption(
                out,
                "Vocabulary and phrasing. Far from Structure: they disagree.",
            )?;
            if analysis.token_count() > 0 {
                let raw = analysis.raw_token_ai_mean();
                let tokens = self.paint(&format!("{} tokens", analysis.token_count()), STYLE_DIM);
                writeln!(
                    out,
                    "{}",
                    row(
                        "Word-level",
                        &self.dot_track(raw, TRACK),
                        &format!("{} AI", pct(raw)),
                        &tokens
                    )
                )?;
                self.caption(
                    out,
                    "Average lean of single words, before sentences are read.",
                )?;
            }
        }
        writeln!(
            out,
            "{}{}{}{}",
            " ".repeat(AXIS_COLUMN),
            self.paint("Human", STYLE_HUMAN_TRACK),
            " ".repeat(TRACK - "Human".len() - "AI".len()),
            self.paint("AI", STYLE_AI_TRACK)
        )?;

        self.write_bullets(
            out,
            &explain::reasons(analysis),
            &explain::warnings(analysis),
        )?;

        if verbose {
            self.write_verbose_extras(out, analysis)?;
        }
        // Last: marked text and the chunk list can be long, so the summary stays at the top.
        if self.spans {
            self.write_marked(out, analysis)?;
        }
        if self.chunks {
            self.write_chunks(out, &analysis.chunks())?;
        }
        Ok(())
    }

    /// One row per document for multi-document runs: verdict, axis, score, id and a short note.
    fn write_compact(
        &self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        let mut notes = Vec::new();
        match analysis.basis() {
            Basis::Spans => notes.push(self.share_list(analysis.shares())),
            Basis::Contradiction => notes.push("sentences read human".to_owned()),
            _ => {}
        }
        let flags = analysis.warnings();
        if flags.short_text {
            notes.push(self.paint("short text", STYLE_WARN));
        }
        if flags.truncated {
            notes.push(self.paint("truncated", STYLE_WARN));
        }
        let note = if notes.is_empty() {
            String::new()
        } else {
            format!("  {}", notes.join(&self.paint(" · ", STYLE_DIM)))
        };
        writeln!(
            out,
            "{INDENT}{}  {}  {:>4} AI  {id}{note}",
            self.verdict(analysis.classification()),
            self.overall_track(analysis, COMPACT_TRACK),
            pct(analysis.ai_probability()),
        )
    }

    fn caption(&self, out: &mut dyn Write, text: &str) -> io::Result<()> {
        writeln!(
            out,
            "{}{}",
            " ".repeat(AXIS_COLUMN),
            self.paint(text, STYLE_DIM)
        )
    }

    /// The overall score as a bar growing from the midpoint toward the side it leans to, over a
    /// track shaded by verdict zone, so a short bar in the dotted band reads as "too close to
    /// call".
    fn overall_track(&self, analysis: &Analysis<'_>, width: usize) -> String {
        let decision = Decision::of(analysis);
        let ai = analysis.ai_probability();
        let marker = cell(ai, width);
        let middle = cell(decision.midpoint(), width);
        let lean = if ai >= decision.midpoint() {
            STYLE_AI
        } else {
            STYLE_HUMAN
        };
        let (from, to) = (marker.min(middle), marker.max(middle));
        (0..width)
            .map(|i| {
                if i == marker {
                    self.paint("◆", lean.bold())
                } else if (from..=to).contains(&i) {
                    self.paint("━", lean)
                } else {
                    self.zone(decision, centre(i, width))
                }
            })
            .collect()
    }

    fn zone(&self, decision: Decision, at: f32) -> String {
        let (human_max, ai_min) = match decision {
            Decision::Bands { human_max, ai_min } => (human_max, ai_min),
            Decision::Threshold { ai_min } => (ai_min, ai_min),
        };
        if at < human_max {
            self.paint("─", STYLE_HUMAN_TRACK)
        } else if at >= ai_min {
            self.paint("─", STYLE_AI_TRACK)
        } else {
            self.paint("·", STYLE_UNCERTAIN_TRACK)
        }
    }

    /// The cut-offs' percentages, under the overall axis.
    fn ticks(&self, decision: Decision) -> String {
        let cuts = match decision {
            Decision::Bands { human_max, ai_min } => vec![human_max, ai_min],
            Decision::Threshold { ai_min } => vec![ai_min],
        };
        let mut line = vec![' '; TRACK + 2];
        for cut in cuts {
            let label = pct(cut);
            let start = cell(cut, TRACK).saturating_sub(label.len() / 2);
            for (slot, ch) in line.iter_mut().skip(start).zip(label.chars()) {
                *slot = ch;
            }
        }
        let line: String = line.into_iter().collect();
        format!(
            "{}{}",
            " ".repeat(AXIS_COLUMN),
            self.paint(line.trim_end(), STYLE_DIM)
        )
    }

    /// A score as a dot on a plain track. Branch scores are not calibrated against the verdict
    /// bands, so their track carries no zones.
    fn dot_track(&self, value: f32, width: usize) -> String {
        let at = cell(value, width);
        let style = if value >= 0.5 { STYLE_AI } else { STYLE_HUMAN };
        (0..width)
            .map(|i| {
                if i == at {
                    self.paint("●", style)
                } else {
                    self.paint("─", STYLE_DIM)
                }
            })
            .collect()
    }

    /// The sentence shares stacked human -> AI-assisted -> AI, in the axis' direction. Without
    /// colour the three are told apart by shade.
    fn sentence_bar(&self, shares: TokenShares) -> String {
        // Cumulative rounding, so an empty share never gets a stray cell.
        let human_end = cell_count(shares.human(), TRACK);
        let assisted_end = cell_count(shares.human() + shares.ai_assisted(), TRACK).max(human_end);
        let parts = [
            (human_end, "░", STYLE_HUMAN),
            (assisted_end - human_end, "▒", STYLE_MIXED),
            (TRACK - assisted_end, "█", STYLE_AI),
        ];
        parts
            .into_iter()
            .filter(|&(cells, ..)| cells > 0)
            .map(|(cells, plain, style)| {
                if self.color {
                    self.paint(&"█".repeat(cells), style)
                } else {
                    plain.repeat(cells)
                }
            })
            .collect()
    }

    /// The non-empty shares, largest first, each in its colour.
    fn share_list(&self, shares: TokenShares) -> String {
        share_parts(shares)
            .into_iter()
            .map(|(text, style)| self.paint(&text, style))
            .collect::<Vec<_>>()
            .join(&self.paint(SHARE_SEPARATOR, STYLE_DIM))
    }

    fn write_bullets(
        &self,
        out: &mut dyn Write,
        reasons: &[String],
        warnings: &[String],
    ) -> io::Result<()> {
        if reasons.is_empty() && warnings.is_empty() {
            return Ok(());
        }
        writeln!(out)?;
        for reason in reasons {
            writeln!(out, "{INDENT}{} {reason}", self.paint("•", STYLE_DIM))?;
        }
        for warning in warnings {
            writeln!(
                out,
                "{INDENT}{}",
                self.paint(&format!("! {warning}"), STYLE_WARN)
            )?;
        }
        Ok(())
    }

    fn write_verbose_extras(&self, out: &mut dyn Write, analysis: &Analysis<'_>) -> io::Result<()> {
        if let Some(spread) = analysis.chunk_dispersion() {
            writeln!(out)?;
            writeln!(
                out,
                "{INDENT}{:<LABEL$} {} chunks of up to 256 tokens, spread {spread:.2}",
                "Chunks",
                analysis.num_chunks()
            )?;
        }
        let top: Vec<_> = analysis
            .top_ai_sentences(TOP_SENTENCES)
            .into_iter()
            .filter(|s| s.ai_probability() >= TOP_SENTENCE_MIN_AI)
            .collect();
        if !top.is_empty() {
            writeln!(out)?;
            writeln!(
                out,
                "{INDENT}{}",
                self.paint("Most AI-like sentences", STYLE_HEADER)
            )?;
            for sentence in top {
                writeln!(
                    out,
                    "{INDENT}{:>5}  {}",
                    self.paint(&pct(sentence.ai_probability()), STYLE_AI),
                    self.paint(&preview(sentence.text(), SENTENCE_PREVIEW_CHARS), STYLE_DIM),
                )?;
            }
        }
        Ok(())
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
                self.paint("AI", STYLE_AI),
                self.paint("AI-assisted", STYLE_MIXED),
                self.paint("human", STYLE_HUMAN)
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
            Verdict::Ai => (STYLE_AI, "ai"),
            Verdict::AiAssisted => (STYLE_MIXED, "ai-assisted"),
            Verdict::Human => (STYLE_HUMAN, "human"),
            _ => return text.to_owned(),
        };
        if self.color {
            self.paint(text, style)
        } else {
            format!("[[{name}: {text}]]")
        }
    }

    /// One line per chunk: its AI score as a dot and the start of its text.
    fn write_chunks(&self, out: &mut dyn Write, chunks: &[Chunk<'_>]) -> io::Result<()> {
        writeln!(out)?;
        writeln!(out, "{}", self.paint("Chunks", STYLE_HEADER))?;
        let index_width = chunks.len().to_string().len();
        for (i, chunk) in chunks.iter().enumerate() {
            let ai = chunk.ai_probability();
            writeln!(
                out,
                "  {:>index_width$}  {}  {:>4} AI  {}",
                i + 1,
                self.dot_track(ai, COMPACT_TRACK),
                pct(ai),
                self.paint(&preview(chunk.text(), CHUNK_PREVIEW_CHARS), STYLE_DIM)
            )?;
        }
        Ok(())
    }
}

const SHARE_SEPARATOR: &str = " · ";

/// The non-empty sentence shares, largest first, as `NN% name` with each one's colour.
fn share_parts(shares: TokenShares) -> Vec<(String, Style)> {
    let mut parts = [
        (shares.human(), "human", STYLE_HUMAN),
        (shares.ai_assisted(), "AI-assisted", STYLE_MIXED),
        (shares.ai(), "AI", STYLE_AI),
    ];
    parts.sort_by(|a, b| b.0.total_cmp(&a.0));
    parts
        .into_iter()
        .filter(|&(share, ..)| share >= 0.005)
        .map(|(share, name, style)| (format!("{} {name}", pct(share)), style))
        .collect()
}

/// Printed width of [`Pretty::share_list`], without colour codes.
fn share_list_width(shares: TokenShares) -> usize {
    let parts = share_parts(shares);
    let text: usize = parts.iter().map(|(text, _)| text.chars().count()).sum();
    text + SHARE_SEPARATOR.chars().count() * parts.len().saturating_sub(1)
}

/// A labelled axis row with a right-aligned value and an optional note.
fn row(label: &str, track: &str, value: &str, note: &str) -> String {
    let line = format!("{INDENT}{label:<LABEL$} {track}  {value:>7}  {note}");
    line.trim_end().to_owned()
}

/// The cell of a `width`-cell axis that holds `value` in `[0, 1]`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "value is clamped to [0, 1] and width is a small terminal width"
)]
fn cell(value: f32, width: usize) -> usize {
    ((value.clamp(0.0, 1.0) * width as f32) as usize).min(width - 1)
}

/// How many of `width` cells a share in `[0, 1]` fills, rounded.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "share is clamped to [0, 1] and width is a small terminal width"
)]
fn cell_count(share: f32, width: usize) -> usize {
    (share.clamp(0.0, 1.0) * width as f32).round() as usize
}

/// The score at the centre of cell `i`.
#[expect(
    clippy::cast_precision_loss,
    reason = "terminal widths are far below f32's exact-integer range"
)]
fn centre(i: usize, width: usize) -> f32 {
    (i as f32 + 0.5) / width as f32
}

impl Sink for Pretty {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        if self.compact() {
            return self.write_compact(out, id, analysis);
        }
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
        let parts: Vec<String> = [
            (summary.ai, "AI"),
            (summary.mixed, "Mixed"),
            (summary.uncertain, "Uncertain"),
            (summary.human, "Human"),
            (summary.errors, "failed"),
        ]
        .into_iter()
        .filter(|&(count, _)| count > 0)
        .map(|(count, name)| format!("{count} {name}"))
        .collect();
        if self.compact() {
            writeln!(out)?;
        }
        writeln!(
            out,
            "{} documents: {}",
            summary.documents(),
            parts.join(", ")
        )
    }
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
        for chunk in &chunks {
            let tail = format!(
                "{:>4} AI  {}",
                pct(chunk.ai_probability()),
                preview(chunk.text(), CHUNK_PREVIEW_CHARS)
            );
            assert!(out.contains(&tail), "missing {tail:?} in {out}");
        }

        let without = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(!without.lines().any(|l| l == "Chunks"), "{without}");
    }

    #[test]
    fn block_rows_share_one_axis_column() {
        let analysis = analyzed("Some text with a few tokens in it.");
        let out = render(&mut Pretty::new(options(false)), &one(analysis));
        let starts: Vec<usize> = ["Overall", "Sentences", "Structure", "Word choice"]
            .iter()
            .map(|label| {
                let line = out
                    .lines()
                    .find(|l| l.trim_start().starts_with(label))
                    .unwrap_or_else(|| panic!("no {label} row in {out}"));
                line.chars().position(|c| "─·━◆●░▒█".contains(c)).unwrap()
            })
            .collect();
        assert!(
            starts.iter().all(|&s| s == AXIS_COLUMN),
            "{starts:?}\n{out}"
        );
        assert!(!out.contains("certainty"), "{out}");
    }

    #[test]
    fn the_verdict_is_padded_so_the_summary_never_moves() {
        for analysis in [ai(), human()] {
            let class = analysis.classification().to_string();
            let out = render(&mut Pretty::new(options(false)), &one(analysis));
            let header = out.lines().find(|l| l.contains(&class)).unwrap();
            assert_eq!(header.find(&class), Some(INDENT.len()), "{header}");
            assert_eq!(
                header[INDENT.len() + VERDICT..].find(|c: char| c != ' '),
                Some(3),
                "{header}"
            );
        }
    }

    #[test]
    fn sentence_bar_fills_the_axis_without_stray_cells() {
        let analysis = analyzed("Some text with a few tokens in it.");
        let bar = Pretty::new(options(false)).sentence_bar(analysis.shares());
        assert_eq!(bar.chars().count(), TRACK);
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
    fn single_document_has_a_block_and_no_summary() {
        let analysis = analyzed("Some text to look at.");
        let class = analysis.classification();
        let out = render(&mut Pretty::new(options(false)), &one(analysis));
        assert!(out.contains(&class.to_string()), "{out}");
        assert!(out.contains("Overall"), "{out}");
        assert!(!out.contains("documents:"), "{out}");
        assert!(!out.contains("---"), "{out}");
    }

    #[test]
    fn several_documents_get_one_row_each_and_a_summary() {
        let items = [
            (file_id(1), Ok(ai())),
            (file_id(2), Err(failed())),
            (file_id(3), Ok(human())),
        ];
        let out = render(&mut Pretty::new(options(true)), &items);
        let rows: Vec<&str> = out.lines().filter(|l| l.contains("texts.txt")).collect();
        assert_eq!(rows.len(), 2, "errors go to stderr: {out}");
        assert!(rows[0].trim_start().starts_with("AI "), "{out}");
        assert!(!out.contains("Overall"), "{out}");
        assert!(
            out.ends_with("\n3 documents: 1 AI, 1 Human, 1 failed\n"),
            "{out}"
        );

        let verbose = render(
            &mut Pretty::new(SinkOptions {
                detail: Detail::Verbose,
                ..options(true)
            }),
            &items,
        );
        assert!(verbose.contains("--- texts.txt:1 ---"), "{verbose}");
        assert!(verbose.contains("Overall"), "{verbose}");

        let chunks = render(
            &mut Pretty::new(SinkOptions {
                chunks: true,
                ..options(true)
            }),
            &items,
        );
        assert!(
            chunks.contains("--- texts.txt:1 ---") && chunks.contains("\nChunks\n"),
            "--chunks needs full blocks: {chunks}"
        );
    }

    #[test]
    fn quiet_and_verbose_toggle_sections() {
        let text = LONG.repeat(40);
        let analysis = Detector::new().analyze(&text).unwrap();

        let quiet = render(
            &mut Pretty::new(SinkOptions {
                detail: Detail::Quiet,
                ..options(false)
            }),
            &one(analysis.clone()),
        );
        assert!(quiet.contains("Overall"), "{quiet}");
        assert!(!quiet.contains("Structure"), "{quiet}");
        assert!(!quiet.contains('•'), "{quiet}");

        let verbose = render(
            &mut Pretty::new(SinkOptions {
                detail: Detail::Verbose,
                ..options(false)
            }),
            &one(analysis),
        );
        assert!(verbose.contains("Word-level"), "{verbose}");
        assert!(verbose.contains("too close to call"), "captions: {verbose}");
        assert!(verbose.contains("chunks of up to 256 tokens"), "{verbose}");
    }

    #[test]
    fn short_texts_are_warned_about_even_when_quiet() {
        for detail in [Detail::Normal, Detail::Quiet] {
            let short = render(
                &mut Pretty::new(SinkOptions {
                    detail,
                    ..options(false)
                }),
                &one(analyzed("Hi there.")),
            );
            assert!(short.contains("! Short text"), "{short}");
        }
        let text = LONG.repeat(40);
        let long = render(
            &mut Pretty::new(options(false)),
            &one(Detector::new().analyze(&text).unwrap()),
        );
        assert!(!long.contains("Short text"), "{long}");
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
