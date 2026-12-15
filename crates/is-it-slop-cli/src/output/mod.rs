//! Where the CLI's results go.
//!
//! A [`Sink`] receives one scored document at a time and writes it in one format; the format
//! is chosen once from `--output`. Human-readable sinks report failed documents on stderr so
//! stdout stays parseable; the JSON sinks carry them inline as `status: "error"` rows.

mod agent;
mod binary;
mod explain;
mod json;
mod jsonl;
mod label;
mod pretty;
mod score;
mod tsv;

use std::{
    io::{self, Write},
    ops::Range,
};

use clap::ValueEnum;
use explain::Decision;
use is_it_slop::{Analysis, Chunk, Classification, Hotspot, MODEL_VERSION, Verdict};

use super::input::DocumentId;

/// One document's outcome: scored, or failed before or during prediction.
pub type Item<'t> = Result<Analysis<'t>, anyhow::Error>;

/// Writes results in one output format.
pub trait Sink: Send {
    /// Called once before the first item.
    ///
    /// # Errors
    ///
    /// The default implementation is infallible; implementations may fail while writing.
    fn begin(&mut self, out: &mut dyn Write) -> io::Result<()> {
        let _ = out;
        Ok(())
    }

    /// Write one scored document.
    ///
    /// # Errors
    ///
    /// Returns an error if writing to `out` fails.
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()>;

    /// Report one document that could not be scored.
    ///
    /// # Errors
    ///
    /// Returns an error if writing to `out` fails.
    fn emit_error(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        error: &anyhow::Error,
    ) -> io::Result<()>;

    /// Write one item whose bytes were rendered by a worker (without array punctuation).
    ///
    /// # Errors
    ///
    /// Returns an error if writing to `out` fails.
    fn emit_pre_rendered(&mut self, out: &mut dyn Write, bytes: &[u8]) -> io::Result<()> {
        out.write_all(bytes)
    }

    /// Called once after the last item.
    ///
    /// # Errors
    ///
    /// The default implementation is infallible; implementations may fail while flushing.
    fn finish(&mut self, out: &mut dyn Write, summary: &RunSummary) -> io::Result<()> {
        let _ = (out, summary);
        Ok(())
    }
}

/// Per-run settings a sink may need.
#[derive(Debug, Clone, Copy, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent display switches, one per command line flag"
)]
pub struct SinkOptions {
    /// Whether the run can produce more than one document, so results need their id.
    pub labelled: bool,
    /// Whether to emit ANSI colour.
    pub color: bool,
    /// How much the pretty and agent formats show per document.
    pub detail: Detail,
    /// Whether the pretty and agent formats list every chunk with its score and text.
    pub chunks: bool,
    /// Whether results carry the stretches of text that read as AI, AI-assisted, or human.
    pub spans: bool,
}

/// How much the pretty and agent formats show per document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Detail {
    /// The verdict, the overall score and warnings.
    Quiet,
    /// The verdict with its evidence. Several documents get one line each.
    #[default]
    Normal,
    /// Normal plus explanations and extra diagnostics, and a full block for every document.
    Verbose,
}

/// The output formats `--output` offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum OutputFormat {
    /// Verdict, score bars on a shared Human -> AI axis, reasons and warnings.
    #[default]
    Pretty,
    /// ANSI-free structured diagnostics tailored for AI coding agents.
    Agent,
    /// `Human`, `AI`, `Mixed`, or `Uncertain`, one per line.
    Label,
    /// The AI probability, one per line.
    Score,
    /// `1` for AI and `0` for Human, one per line; uses --threshold, or 0.5 without it.
    Binary,
    /// Tab-separated `id`, label and AI probability.
    Tsv,
    /// One JSON array of result objects.
    Json,
    /// One JSON result object per line.
    Jsonl,
}

impl OutputFormat {
    /// The name `--output` takes for this format.
    #[must_use]
    pub fn name(self) -> String {
        self.to_possible_value()
            .expect("every format has a value")
            .get_name()
            .to_owned()
    }

    /// Build the sink for this format.
    #[must_use]
    pub fn sink(self, options: SinkOptions) -> Box<dyn Sink> {
        match self {
            Self::Pretty => Box::new(pretty::Pretty::new(options)),
            Self::Agent => Box::new(agent::Agent::new(options)),
            Self::Label => Box::new(label::Label::new(options)),
            Self::Score => Box::new(score::Score::new(options)),
            Self::Binary => Box::new(binary::Binary::new(options)),
            Self::Tsv => Box::new(tsv::Tsv),
            Self::Json => Box::new(json::Json::new(options)),
            Self::Jsonl => Box::new(jsonl::Jsonl::new(options)),
        }
    }
}

/// When to colour output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum ColorChoice {
    /// Colour when stdout is a terminal and `NO_COLOR` is unset.
    #[default]
    Auto,
    /// Always colour.
    Always,
    /// Never colour.
    Never,
}

/// How the process exit code reports on the documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExitPolicy {
    /// 0 on success, 1 if any document failed.
    #[default]
    Standard,
    /// With `--exit-status`: 0 = AI detected, 1 = Human only, 2 = Error, 3 = Mixed, 4 = Uncertain.
    Classification,
}

impl ExitPolicy {
    const fn is_classification(self) -> bool {
        matches!(self, Self::Classification)
    }

    /// The exit code for a run that failed before scoring anything.
    #[must_use]
    pub const fn setup_error_code(self) -> u8 {
        match self {
            Self::Standard => 1,
            Self::Classification => 2,
        }
    }
}

/// Counts of how the run's documents came out; decides the exit code.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RunSummary {
    /// Documents classified as AI.
    pub ai: usize,
    /// Documents classified as human.
    pub human: usize,
    /// Documents classified as mixed human/AI.
    pub mixed: usize,
    /// Documents classified as uncertain.
    pub uncertain: usize,
    /// Documents that could not be scored.
    pub errors: usize,
}

impl RunSummary {
    /// Count one successful classification.
    pub const fn record_classification(&mut self, classification: Classification) {
        match classification {
            Classification::AI => self.ai += 1,
            Classification::Human => self.human += 1,
            Classification::Mixed => self.mixed += 1,
            _ => self.uncertain += 1,
        }
    }

    /// Count one failed document.
    pub const fn record_error(&mut self) {
        self.errors += 1;
    }

    /// Count one document's outcome.
    pub fn record(&mut self, item: &Item<'_>) {
        match item {
            Ok(analysis) => self.record_classification(analysis.classification()),
            Err(_) => self.record_error(),
        }
    }

    /// Every document seen, scored or not.
    #[must_use]
    pub const fn documents(&self) -> usize {
        self.ai + self.human + self.mixed + self.uncertain + self.errors
    }

    /// Exit code under `policy`.
    ///
    /// Under [`ExitPolicy::Standard`], 0 means success and 1 means at least one document failed.
    /// Under [`ExitPolicy::Classification`], priority across documents is:
    /// error (`2`) > AI (`0`) > Mixed (`3`) > Uncertain (`4`) > Human (`1`).
    #[must_use]
    pub const fn exit_code(&self, policy: ExitPolicy) -> u8 {
        if !policy.is_classification() {
            return if self.errors > 0 { 1 } else { 0 };
        }
        if self.errors > 0 {
            2
        } else if self.ai > 0 {
            0
        } else if self.mixed > 0 {
            3
        } else if self.uncertain > 0 {
            4
        } else {
            1
        }
    }
}

/// Character offsets of ordered, disjoint byte ranges into `text`.
///
/// The library reports chunks and hotspots as byte ranges; the JSON rows report character offsets
/// so consumers can slice `text[start..end]` in languages that index strings by character.
/// Ranges are ordered and disjoint, so one forward pass over the text counts every offset.
fn char_spans<'a>(
    text: &'a str,
    ranges: impl Iterator<Item = &'a Range<usize>>,
) -> Vec<(usize, usize)> {
    let mut byte = 0;
    let mut chars = 0;
    ranges
        .map(|range| {
            chars += text[byte..range.start].chars().count();
            let start = chars;
            chars += text[range.start..range.end].chars().count();
            byte = range.end;
            (start, chars)
        })
        .collect()
}

/// Version of the JSON row shape; bump it whenever a field is renamed, removed or changes
/// meaning.
pub(crate) const SCHEMA_VERSION: u32 = 1;

/// The machine name of a span's class, shared by the agent and JSON formats.
pub(crate) const fn span_class(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Ai => "ai",
        Verdict::AiAssisted => "ai_assisted",
        _ => "human",
    }
}

/// The JSON object for one scored document. Spans are included when `spans` is set.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "private helper; the flag is named at every call site"
)]
fn ok_row(id: &DocumentId, analysis: &Analysis<'_>, spans: bool) -> serde_json::Value {
    let text = analysis.text();
    let shares = analysis.shares();
    let branches = analysis.branch_scores();
    let warnings = analysis.warnings();
    let chunks = analysis.chunks();
    let chunk_spans = char_spans(text, chunks.iter().map(Chunk::range));
    let decision = match Decision::of(analysis) {
        Decision::Bands { human_max, ai_min } => serde_json::json!({
            "kind": "bands",
            "human_max": human_max,
            "ai_min": ai_min,
        }),
        Decision::Threshold { ai_min } => serde_json::json!({
            "kind": "threshold",
            "ai_min": ai_min,
        }),
    };
    let mut row = serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "status": "ok",
        "id": id.to_json(),
        "classification": analysis.classification(),
        "basis": analysis.basis(),
        "strength": analysis.strength(),
        "summary": explain::summary(analysis),
        "reasons": explain::reasons(analysis),
        "warning_messages": explain::warnings(analysis),
        "ai_probability": analysis.ai_probability(),
        "decision": decision,
        "branches": {
            "structure": branches.syntactic_ai_probability(),
            "word_choice": branches.lexical_ai_probability(),
            "gap": branches.disagreement(),
        },
        "sentences": {
            "human": shares.human(),
            "ai_assisted": shares.ai_assisted(),
            "ai": shares.ai(),
        },
        "tokens": {
            "count": analysis.token_count(),
            "raw_ai_mean": analysis.raw_token_ai_mean(),
        },
        "chunks": {
            "count": analysis.num_chunks(),
            "dispersion": analysis.chunk_dispersion(),
            "items": chunk_spans.iter().zip(&chunks).map(|(&(start, end), chunk)| {
                serde_json::json!({
                    "start": start,
                    "end": end,
                    "ai_probability": chunk.ai_probability(),
                })
            }).collect::<Vec<_>>(),
        },
        "warnings": {
            "short_text": warnings.short_text,
            "truncated": warnings.truncated,
            "mixed_content": warnings.mixed_content,
        },
    });
    if spans {
        let hotspots = analysis.hotspots();
        let hotspot_spans = char_spans(text, hotspots.iter().map(Hotspot::range));
        row["sentences"]["spans"] = hotspot_spans
            .iter()
            .zip(&hotspots)
            .map(|(&(start, end), spot)| {
                serde_json::json!({
                    "class": span_class(spot.verdict()),
                    "start": start,
                    "end": end,
                    "tokens": spot.tokens(),
                    "ai_probability": spot.probability(),
                })
            })
            .collect();
    }
    row
}

/// The JSON object for one failed document.
fn error_row(id: &DocumentId, error: &anyhow::Error) -> serde_json::Value {
    serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "status": "error",
        "id": id.to_json(),
        "error": format!("{error:#}"),
    })
}

/// The stderr line for a failed document in the human-readable formats.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "private formatting helper; the flag is named at every call site"
)]
fn report_error(labelled: bool, id: &DocumentId, error: &anyhow::Error) {
    if labelled {
        eprintln!("{id}: {error:#}");
    } else {
        eprintln!("Error: {error:#}");
    }
}

/// Collapse whitespace and truncate to `max_chars` characters with an ellipsis.
pub(super) fn preview(text: &str, max_chars: usize) -> String {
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

/// `"{id}: "` when results need their id, otherwise nothing.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "private formatting helper; the flag is named at every call site"
)]
fn prefix(labelled: bool, id: &DocumentId) -> String {
    if labelled {
        format!("{id}: ")
    } else {
        String::new()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::path::PathBuf;

    use is_it_slop::{Detector, Threshold};

    use super::*;
    use crate::input::Source;

    /// A real analysis of `text`.
    pub(crate) fn analyzed(text: &'static str) -> Analysis<'static> {
        Detector::new().analyze(text).expect("analysis succeeds")
    }

    /// A real analysis of `text` whose classification is `class`, by putting the threshold at
    /// one end of the range.
    pub(crate) fn analyzed_as(text: &'static str, class: Classification) -> Analysis<'static> {
        let threshold = match class {
            Classification::AI => Threshold::new(0.0),
            Classification::Human => Threshold::new(1.0),
            _ => unreachable!("only Human and AI can be forced via binary threshold"),
        };
        let analysis = Detector::new()
            .with_threshold(threshold)
            .analyze(text)
            .expect("analysis succeeds");
        assert_eq!(analysis.classification(), class);
        analysis
    }

    pub(crate) fn ai() -> Analysis<'static> {
        analyzed_as("A short text.", Classification::AI)
    }

    pub(crate) fn human() -> Analysis<'static> {
        analyzed_as("A short text.", Classification::Human)
    }

    pub(crate) fn file_id(index: usize) -> DocumentId {
        DocumentId::Record {
            source: Source::File(PathBuf::from("texts.txt")),
            index,
            id: None,
        }
    }

    pub(crate) fn failed() -> anyhow::Error {
        anyhow::anyhow!("boom")
    }

    /// Drive a sink over `items` into a buffer, returning the text it wrote.
    pub(crate) fn render(sink: &mut dyn Sink, items: &[(DocumentId, Item<'_>)]) -> String {
        let mut out = Vec::new();
        let mut summary = RunSummary::default();
        sink.begin(&mut out).unwrap();
        for (id, item) in items {
            match item {
                Ok(analysis) => sink.emit(&mut out, id, analysis).unwrap(),
                Err(error) => sink.emit_error(&mut out, id, error).unwrap(),
            }
            summary.record(item);
        }
        sink.finish(&mut out, &summary).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn summary_counts_and_exit_codes() {
        let mut summary = RunSummary::default();
        assert_eq!(summary.exit_code(ExitPolicy::Standard), 0);
        assert_eq!(
            summary.exit_code(ExitPolicy::Classification),
            1,
            "no documents means no AI found"
        );

        summary.record(&Ok(analyzed_as("A short text.", Classification::Human)));
        assert_eq!(summary.exit_code(ExitPolicy::Standard), 0);
        assert_eq!(summary.exit_code(ExitPolicy::Classification), 1);

        summary.record(&Ok(analyzed_as("A short text.", Classification::AI)));
        assert_eq!(summary.exit_code(ExitPolicy::Classification), 0);

        summary.record(&Err(failed()));
        assert_eq!(
            summary,
            RunSummary {
                ai: 1,
                human: 1,
                mixed: 0,
                uncertain: 0,
                errors: 1
            }
        );
        assert_eq!(summary.documents(), 3);
        assert_eq!(summary.exit_code(ExitPolicy::Standard), 1);
        assert_eq!(summary.exit_code(ExitPolicy::Classification), 2);

        let uncertain = RunSummary {
            human: 1,
            uncertain: 1,
            ..RunSummary::default()
        };
        assert_eq!(uncertain.exit_code(ExitPolicy::Classification), 4);
        let mixed = RunSummary {
            human: 1,
            uncertain: 1,
            mixed: 1,
            ..RunSummary::default()
        };
        assert_eq!(mixed.exit_code(ExitPolicy::Classification), 3);
    }

    #[test]
    fn error_row_shape() {
        let row = error_row(&file_id(2), &failed());
        assert_eq!(row["status"], "error");
        assert_eq!(row["id"], "texts.txt:2");
        assert_eq!(row["error"], "boom");
    }

    #[test]
    fn char_spans_counts_characters_not_bytes() {
        // "é" and "ö" are two bytes, "✓" three, so byte offsets run ahead of character offsets:
        // 17 bytes, 13 characters.
        let text = "héllo wörld ✓";
        let wörld = 7..13;
        assert_eq!(char_spans(text, [&wörld].into_iter()), vec![(6, 11)]);
        let whole = 0..text.len();
        assert_eq!(char_spans(text, [&whole].into_iter()), vec![(0, 13)]);
    }
}
