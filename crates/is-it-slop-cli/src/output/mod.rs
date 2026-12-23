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
use is_it_slop::{Analysis, Classification, MODEL_VERSION, offsets::Cursor};
use serde::Serialize;

use super::input::{DocumentId, Source};

/// One document's outcome: scored, or failed before or during prediction.
#[cfg(test)]
pub(crate) type Item<'t> = Result<Analysis<'t>, anyhow::Error>;

/// Writes results in one output format.
pub(crate) trait Sink: Send {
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
pub(crate) struct SinkOptions {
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
pub(crate) enum Detail {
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
pub(crate) enum OutputFormat {
    /// Verdict, score bars on a shared Human -> AI axis, reasons and warnings.
    #[default]
    Pretty,
    /// ANSI-free structured diagnostics tailored for AI coding agents.
    Agent,
    /// Human, AI, Mixed or Uncertain, one per line.
    Label,
    /// The AI probability, one per line.
    Score,
    /// 1 for AI and 0 for Human, one per line; uses --threshold, or 0.5 without it.
    Binary,
    /// Tab-separated id, classification, basis, strength and AI probability, with a header.
    Tsv,
    /// One JSON array of result objects.
    Json,
    /// One JSON result object per line.
    Jsonl,
}

impl OutputFormat {
    /// The name `--output` takes for this format.
    #[must_use]
    pub(crate) fn name(self) -> String {
        self.to_possible_value()
            .expect("every format has a value")
            .get_name()
            .to_owned()
    }

    /// Build the sink for this format.
    #[must_use]
    pub(crate) fn sink(self, options: SinkOptions) -> Box<dyn Sink> {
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
#[expect(
    clippy::doc_markdown,
    reason = "clap prints these doc comments as help text, where backticks would show"
)]
pub(crate) enum ColorChoice {
    /// Colour when stdout is a terminal and NO_COLOR is unset.
    #[default]
    Auto,
    /// Always colour.
    Always,
    /// Never colour.
    Never,
}

/// How the process exit code reports on the documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ExitPolicy {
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
    pub(crate) const fn setup_error_code(self) -> u8 {
        match self {
            Self::Standard => 1,
            Self::Classification => 2,
        }
    }
}

/// Counts of how the run's documents came out; decides the exit code.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RunSummary {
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
    /// Tokens read across the scored documents.
    pub tokens: usize,
}

impl RunSummary {
    /// Count one successful classification of a document the model read `tokens` of.
    pub(crate) const fn record_classification(
        &mut self,
        classification: Classification,
        tokens: usize,
    ) {
        self.tokens += tokens;
        match classification {
            Classification::Ai => self.ai += 1,
            Classification::Human => self.human += 1,
            Classification::Mixed => self.mixed += 1,
            _ => self.uncertain += 1,
        }
    }

    /// Count one failed document.
    pub(crate) const fn record_error(&mut self) {
        self.errors += 1;
    }

    /// Count one document's outcome.
    #[cfg(test)]
    pub(crate) fn record(&mut self, item: &Item<'_>) {
        match item {
            Ok(analysis) => {
                self.record_classification(analysis.classification(), analysis.token_count());
            }
            Err(_) => self.record_error(),
        }
    }

    /// Every document seen, scored or not.
    #[must_use]
    pub(crate) const fn documents(&self) -> usize {
        self.ai + self.human + self.mixed + self.uncertain + self.errors
    }

    /// Exit code under `policy`.
    ///
    /// Under [`ExitPolicy::Standard`], 0 means success and 1 means at least one document failed.
    /// Under [`ExitPolicy::Classification`], priority across documents is:
    /// error (`2`) > AI (`0`) > Mixed (`3`) > Uncertain (`4`) > Human (`1`).
    #[must_use]
    pub(crate) const fn exit_code(&self, policy: ExitPolicy) -> u8 {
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

/// Version of the JSON row shape; bump it whenever a field is renamed, removed or changes
/// meaning. `summary`, `reasons`, `warning_messages` and `error` are English display text: their
/// wording may change in any release.
pub(crate) const SCHEMA_VERSION: u32 = 1;

/// The JSON row for one scored document. Offsets are in characters (Unicode scalar values), so
/// `text[start..end]` slices the input in languages that index strings by character. The analysis
/// fields carry the names of the language bindings' `Analysis`.
#[derive(Serialize)]
pub(super) struct OkRow {
    schema_version: u32,
    model_version: &'static str,
    status: &'static str,
    id: serde_json::Value,
    classification: &'static str,
    basis: &'static str,
    strength: &'static str,
    summary: String,
    reasons: Vec<String>,
    warning_messages: Vec<String>,
    decision: DecisionRow,
    ai_probability: f32,
    human_probability: f32,
    structure_ai_probability: f32,
    word_choice_ai_probability: f32,
    branch_gap: f32,
    ai_share: f32,
    ai_assisted_share: f32,
    human_share: f32,
    token_count: usize,
    raw_token_ai_mean: f32,
    chunk_count: usize,
    chunk_dispersion: Option<f32>,
    chunks: Vec<ChunkRow>,
    is_short_text: bool,
    is_mixed_content: bool,
    is_truncated: bool,
    /// What the model read of a text past its cap; `null` otherwise.
    truncation: Option<TruncationRow>,
    /// Present only with `--spans`.
    #[serde(skip_serializing_if = "Option::is_none")]
    spans: Option<Vec<SpanRow>>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum DecisionRow {
    Bands { human_max: f32, ai_min: f32 },
    Threshold { ai_min: f32 },
}

#[derive(Serialize)]
struct ChunkRow {
    start: usize,
    end: usize,
    ai_probability: f32,
}

#[derive(Serialize)]
struct TruncationRow {
    tokens_read: usize,
    chars_read: usize,
    chars_total: usize,
}

#[derive(Serialize)]
struct SpanRow {
    label: &'static str,
    start: usize,
    end: usize,
    tokens: usize,
    ai_probability: f32,
}

/// The JSON row for one failed document.
#[derive(Serialize)]
pub(super) struct ErrorRow {
    schema_version: u32,
    status: &'static str,
    id: serde_json::Value,
    error: String,
}

/// The JSON object for one scored document. Spans are included when `spans` is set.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "private helper; the flag is named at every call site"
)]
fn ok_row(id: &DocumentId, analysis: &Analysis<'_>, spans: bool) -> OkRow {
    let text = analysis.text();
    let shares = analysis.shares();
    let branches = analysis.branch_scores();
    let warnings = analysis.warnings();
    let mut cursor = Cursor::new(text);
    let chunks = analysis
        .chunks()
        .iter()
        .map(|chunk| {
            let Range { start, end } = cursor.range(chunk.range());
            ChunkRow {
                start: start.char,
                end: end.char,
                ai_probability: chunk.ai_probability(),
            }
        })
        .collect();
    let spans = spans.then(|| {
        let mut cursor = Cursor::new(text);
        analysis
            .spans()
            .iter()
            .map(|span| {
                let Range { start, end } = cursor.range(span.range());
                SpanRow {
                    label: span.label().as_str(),
                    start: start.char,
                    end: end.char,
                    tokens: span.tokens(),
                    ai_probability: span.ai_probability(),
                }
            })
            .collect()
    });
    OkRow {
        schema_version: SCHEMA_VERSION,
        model_version: MODEL_VERSION,
        status: "ok",
        id: id.to_json(),
        classification: analysis.classification().as_str(),
        basis: analysis.basis().as_str(),
        strength: analysis.strength().as_str(),
        summary: explain::summary(analysis),
        reasons: explain::reasons(analysis),
        warning_messages: explain::warnings(analysis),
        decision: match Decision::of(analysis) {
            Decision::Bands { human_max, ai_min } => DecisionRow::Bands { human_max, ai_min },
            Decision::Threshold { ai_min } => DecisionRow::Threshold { ai_min },
        },
        ai_probability: analysis.ai_probability(),
        human_probability: analysis.human_probability(),
        structure_ai_probability: branches.structure_ai_probability(),
        word_choice_ai_probability: branches.word_choice_ai_probability(),
        branch_gap: branches.gap(),
        ai_share: shares.ai(),
        ai_assisted_share: shares.ai_assisted(),
        human_share: shares.human(),
        token_count: analysis.token_count(),
        raw_token_ai_mean: analysis.raw_token_ai_mean(),
        chunk_count: analysis.chunk_count(),
        chunk_dispersion: analysis.chunk_dispersion(),
        chunks,
        is_short_text: warnings.short_text,
        is_mixed_content: warnings.mixed_content,
        is_truncated: warnings.truncated,
        truncation: analysis.truncation().map(|cut| TruncationRow {
            tokens_read: cut.tokens_read,
            chars_read: cut.chars_read,
            chars_total: cut.chars_total,
        }),
        spans,
    }
}

/// The JSON row for one failed document.
fn error_row(id: &DocumentId, error: &anyhow::Error) -> ErrorRow {
    ErrorRow {
        schema_version: SCHEMA_VERSION,
        status: "error",
        id: id.to_json(),
        error: format!("{error:#}"),
    }
}

/// The stderr line for a failed document in the human-readable formats. The message does not
/// name the source, so the line names it: always with several documents, and for a single file.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "private formatting helper; the flag is named at every call site"
)]
fn report_error(labelled: bool, id: &DocumentId, error: &anyhow::Error) {
    if labelled {
        eprintln!("{}: {error:#}", id.single_line());
    } else if matches!(id, DocumentId::Whole(Source::File(_))) {
        eprintln!("Error: {}: {error:#}", id.single_line());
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
        format!("{}: ", id.single_line())
    } else {
        String::new()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::path::PathBuf;

    use is_it_slop::{Detector, Threshold};

    use super::*;

    /// A real analysis of `text`.
    pub(crate) fn analyzed(text: &'static str) -> Analysis<'static> {
        Detector::new().analyze(text).expect("analysis succeeds")
    }

    /// A real analysis of `text` whose classification is `class`, by putting the threshold at
    /// one end of the range.
    pub(crate) fn analyzed_as(text: &'static str, class: Classification) -> Analysis<'static> {
        let threshold = match class {
            Classification::Ai => Threshold::new(0.0),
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
        analyzed_as("A short text.", Classification::Ai)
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

        let human = analyzed_as("A short text.", Classification::Human);
        let human_tokens = human.token_count();
        summary.record(&Ok(human));
        assert_eq!(summary.tokens, human_tokens);
        assert_eq!(summary.exit_code(ExitPolicy::Standard), 0);
        assert_eq!(summary.exit_code(ExitPolicy::Classification), 1);

        summary.record(&Ok(analyzed_as("A short text.", Classification::Ai)));
        assert_eq!(summary.exit_code(ExitPolicy::Classification), 0);

        summary.record(&Err(failed()));
        assert_eq!(
            summary,
            RunSummary {
                ai: 1,
                human: 1,
                mixed: 0,
                uncertain: 0,
                errors: 1,
                tokens: summary.tokens,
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
        let row = serde_json::to_value(error_row(&file_id(2), &failed())).unwrap();
        assert_eq!(row["status"], "error");
        assert_eq!(row["id"], "texts.txt:2");
        assert_eq!(row["error"], "boom");
    }

    #[test]
    fn prefix_escapes_line_breaks_and_keeps_backslashes() {
        let id = DocumentId::Record {
            source: Source::File(PathBuf::from(r"C:\texts\a.txt")),
            index: 1,
            id: Some(serde_json::json!("a\nb\rc\td")),
        };
        assert_eq!(prefix(true, &id), r"C:\texts\a.txt:a\nb\rc\td: ");
        assert_eq!(prefix(false, &id), "");
    }
}
