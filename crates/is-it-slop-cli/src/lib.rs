//! CLI module for the is-it-slop text classification tool.
//!
//! A run is a pipeline: an [`input::Input`] yields documents, the detector scores them, and an
//! [`output::Sink`] writes each result in the `--output` format. Input location and framing are
//! orthogonal (`--input`), and so are output format and exit policy (`--exit-status`).
//!
//! # Examples
//!
//! ```bash
//! is-it-slop "some text"
//! is-it-slop -o label "some text"
//! is-it-slop -o score "some text"             # bare float for scripting
//! is-it-slop -e -o label "text"               # exit 0 if AI, 1 if Human, 2 on error
//! is-it-slop -o json "some text"              # JSON array of results
//! echo "text" | is-it-slop
//! is-it-slop -f document.txt                  # one document per file
//! is-it-slop -f a.txt -f b.txt -o tsv
//! is-it-slop -f texts.txt -i lines            # one document per line
//! is-it-slop -f texts.json -i json            # JSON array of strings or {id, text}
//! cat texts.jsonl | is-it-slop -i jsonl -o jsonl
//! ```

use std::{
    io::{self, Write},
    num::NonZeroUsize,
    path::PathBuf,
};

use anyhow::Result;
use clap::{
    Args, Parser, Subcommand,
    builder::{
        Styles,
        styling::{AnsiColor, Effects},
    },
};
use owo_colors::OwoColorize;

pub mod agent;
pub mod input;
#[cfg(not(feature = "self-update"))]
pub mod install_source;
pub mod output;
#[cfg(feature = "self-update")]
pub mod self_update;

use input::{Document, DocumentId, Framing, Input, SourceError};
use is_it_slop::{Detector, Threshold};
use output::{ColorChoice, Detail, ExitPolicy, Item, OutputFormat, RunSummary, Sink, SinkOptions};

const AFTER_LONG_HELP: &str = "\
\u{1b}[1;33mVerdicts:\u{1b}[0m
    \u{1b}[1mHuman\u{1b}[0m      The overall score is at or below 17.4% AI.
    \u{1b}[1mAI\u{1b}[0m         The overall score is at or above 85.7% AI (fitted at 1% false positives).
    \u{1b}[1mMixed\u{1b}[0m      Substantial parts read human and others AI, or much of the text is
               AI-assisted (human writing rewritten by AI). Decided sentence by sentence,
               whatever the overall score.
    \u{1b}[1mUncertain\u{1b}[0m  The score is between the cutoffs, or it reads AI while the sentences read
               human.
  --threshold replaces this with a binary AI/Human decision at that cutoff.

\u{1b}[1;33mReading the output:\u{1b}[0m
  Every row is drawn on the same axis: Human on the left, AI on the right.
    \u{1b}[1mOverall\u{1b}[0m      The whole text's score. The bar grows from the middle toward the side
                 it leans to; the dotted middle band is too close to call.
    \u{1b}[1mSentences\u{1b}[0m    How much of the text reads human, AI-assisted or AI, sentence by sentence.
    \u{1b}[1mStructure\u{1b}[0m    Sentence rhythm, punctuation and flow.
    \u{1b}[1mWord choice\u{1b}[0m  Vocabulary and phrasing. When its dot is far from Structure's, the two
                 signals disagree and the verdict is less settled.
  The summary says whether the verdict is clear or a close call (strength=clear|close in agent,
  JSON and TSV output): a close call is near its cutoff, has split signals, or is a short text.
  --verbose adds these explanations under each row, the word-level score, chunk spread and the
  most AI-like sentences. With several documents, pretty and agent output give one line each;
  --verbose gives each a full block.

\u{1b}[1;33mAgent mode:\u{1b}[0m
  When invoked inside a coding agent harness (Claude Code, Codex, Pi, Gemini, Cursor, etc.),
  default output switches to ANSI-free structured text (`-o agent`). --verbose and --quiet apply
  to it as to pretty. Override with --agent, --no-agent, or an explicit --output format.

\u{1b}[1;33mExit status:\u{1b}[0m
  0 on success, 1 if any document could not be scored. With --exit-status:
  0 = AI detected, 1 = Human only, 2 = Error, 3 = Mixed detected, 4 = Uncertain.
  (Priority across multiple documents: error > AI > Mixed > Uncertain > Human.)
";

fn output_welcome(color: ColorChoice) {
    let color = color.enabled();
    let version = env!("CARGO_PKG_VERSION");
    let bold = |text: &str| {
        if color {
            text.bold().to_string()
        } else {
            text.to_owned()
        }
    };
    println!(
        "{} v{version} — {}",
        bold("is-it-slop"),
        bold("Detect AI-generated text")
    );
    println!();
    println!("{}", bold("Usage:"));
    println!("  is-it-slop [OPTIONS] [TEXT]");
    println!();
    println!("{}", bold("Examples:"));
    println!("  is-it-slop \"Hello world\"              Classify text directly");
    println!("  is-it-slop -f essay.txt               Classify a file");
    println!("  is-it-slop -f texts.txt -i lines      One document per line");
    println!("  echo \"text\" | is-it-slop              Pipe text on stdin");
    println!("  is-it-slop -o jsonl -f texts.jsonl    Machine-readable output");
    println!("  is-it-slop --help                     See all options & metric glossary");
}

/// Top-level commands for is-it-slop
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Manage the is-it-slop executable
    #[command(name = "self")]
    Self_(SelfNamespace),
}

/// Self management namespace
#[derive(Debug, Args)]
pub struct SelfNamespace {
    /// Self subcommand to execute
    #[command(subcommand)]
    pub command: SelfCommand,
}

/// Self subcommands
#[derive(Debug, Subcommand)]
pub enum SelfCommand {
    /// Update to the latest version
    Update {
        /// Install an older release than the installed version
        #[arg(long)]
        allow_downgrade: bool,
    },
}

/// Command-line arguments for the is-it-slop text classifier.
#[derive(Debug, Parser)]
#[expect(clippy::struct_excessive_bools, reason = "independent clap CLI flags")]
#[command(
    name = "is-it-slop",
    author = env!("CARGO_PKG_AUTHORS"),
    bin_name = "is-it-slop",
    version = env!("CARGO_PKG_VERSION"),
    about = "Detect AI-generated text",
    long_about = "Detect AI-generated text using machine learning.\n\n\
        Analyze text from a positional argument, files, or stdin to determine\n\
        whether it was written by a human or generated by AI.",
    after_long_help = AFTER_LONG_HELP,
    styles = Styles::styled()
        .error(AnsiColor::Red.on_default() | Effects::BOLD)
        .header(AnsiColor::Yellow.on_default() | Effects::BOLD)
        .invalid(AnsiColor::Red.on_default())
        .literal(AnsiColor::Green.on_default())
        .placeholder(AnsiColor::Cyan.on_default())
        .usage(AnsiColor::Yellow.on_default() | Effects::BOLD)
        .valid(AnsiColor::Green.on_default()),

)]
pub struct Cli {
    /// Subcommands
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Text to analyze ("-" reads stdin)
    #[arg(value_name = "TEXT", conflicts_with = "file")]
    pub text: Option<String>,

    /// Read from files ("-" for stdin); repeatable
    #[arg(short, long, value_name = "PATH", help_heading = HEADING_INPUT)]
    pub file: Vec<PathBuf>,

    /// How each input splits into documents
    #[arg(
        short,
        long,
        value_enum,
        value_name = "FRAMING",
        default_value_t,
        help_heading = HEADING_INPUT
    )]
    pub input: Framing,

    /// Output format (defaults to `agent` inside agent harnesses, `pretty` otherwise)
    #[arg(short, long, value_enum, value_name = "FORMAT", help_heading = HEADING_OUTPUT)]
    pub output: Option<OutputFormat>,

    /// Force ANSI-free structured output for AI agents
    #[arg(long, conflicts_with = "no_agent", help_heading = HEADING_OUTPUT)]
    pub agent: bool,

    /// Disable automatic agent-harness detection and use human pretty output
    #[arg(long, help_heading = HEADING_OUTPUT)]
    pub no_agent: bool,

    /// How much the pretty and agent formats show.
    #[command(flatten)]
    pub detail: DetailOptions,

    /// Mark the stretches of text that read as AI, AI-assisted, or human (pretty, agent, json,
    /// jsonl)
    #[arg(long, help_heading = HEADING_OUTPUT)]
    pub spans: bool,

    /// When to colour output (`NO_COLOR` is honoured in auto)
    #[arg(
        long,
        value_enum,
        value_name = "WHEN",
        default_value_t,
        help_heading = HEADING_OUTPUT
    )]
    pub color: ColorChoice,

    /// Override calibrated four-way verdicts with a binary AI/Human threshold in [0.0, 1.0]
    #[arg(short = 't', long, help_heading = HEADING_CLASSIFICATION)]
    pub threshold: Option<Threshold>,

    /// Documents buffered before each inference pass (use 1 for line-by-line streaming)
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_BATCH_SIZE,
        help_heading = HEADING_INPUT
    )]
    pub batch_size: NonZeroUsize,

    /// Exit 0 = AI, 1 = Human only, 2 = Error, 3 = Mixed, 4 = Uncertain
    #[arg(short, long, help_heading = HEADING_CLASSIFICATION)]
    pub exit_status: bool,
}

/// The flags that the pretty and agent formats honour.
#[derive(Args, Debug, Clone, Copy, Default)]
pub struct DetailOptions {
    /// Pretty and agent: explain each row and add diagnostics; a full block per document
    #[arg(
        short = 'v',
        long,
        conflicts_with = "quiet",
        help_heading = HEADING_OUTPUT
    )]
    pub verbose: bool,

    /// Pretty and agent: show only the verdict, the overall score and warnings
    #[arg(short = 'q', long, help_heading = HEADING_OUTPUT)]
    pub quiet: bool,

    /// Pretty and agent: list every 256-token chunk with its own score and text
    #[arg(long, conflicts_with = "quiet", help_heading = HEADING_OUTPUT)]
    pub chunks: bool,
}

impl DetailOptions {
    const fn any(self) -> bool {
        self.verbose || self.quiet || self.chunks
    }

    /// Resolve the mutually exclusive `--verbose` and `--quiet` flags.
    const fn detail(self) -> Detail {
        assert!(
            !(self.verbose && self.quiet),
            "clap rejects --verbose with --quiet"
        );
        if self.verbose {
            Detail::Verbose
        } else if self.quiet {
            Detail::Quiet
        } else {
            Detail::Normal
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallerEnv {
    Human,
    Agent,
}

impl Cli {
    /// Resolve the effective output format from `--output`, `--agent`/`--no-agent`, and the
    /// process environment. Explicit `--output` always wins.
    #[must_use]
    pub fn resolve_output(&self) -> OutputFormat {
        let env = if agent::is_agent_env() {
            CallerEnv::Agent
        } else {
            CallerEnv::Human
        };
        self.resolve_output_with(env)
    }

    const fn resolve_output_with(&self, env: CallerEnv) -> OutputFormat {
        if let Some(format) = self.output {
            format
        } else if self.agent {
            OutputFormat::Agent
        } else if self.no_agent {
            OutputFormat::Pretty
        } else if matches!(env, CallerEnv::Agent) {
            OutputFormat::Agent
        } else {
            OutputFormat::Pretty
        }
    }
}

const HEADING_INPUT: &str = "Input";
const HEADING_OUTPUT: &str = "Output";
const HEADING_CLASSIFICATION: &str = "Classification";

/// Run the CLI with the given arguments and return the process exit code.
///
/// Results go to stdout. Documents that cannot be scored are reported by the sink; only setup
/// failures come back as `Err`.
///
/// # Errors
///
/// Returns an error if the output options are inconsistent or setting up the run fails.
pub fn run(cli: &Cli) -> Result<u8> {
    let format = cli.resolve_output();
    if !matches!(format, OutputFormat::Pretty | OutputFormat::Agent) && cli.detail.any() {
        anyhow::bail!("--verbose, --quiet and --chunks only apply to --output pretty and agent");
    }
    if cli.spans
        && !matches!(
            format,
            OutputFormat::Pretty | OutputFormat::Agent | OutputFormat::Json | OutputFormat::Jsonl
        )
    {
        anyhow::bail!("--spans only applies to --output pretty, agent, json and jsonl");
    }
    if cli.spans && cli.detail.quiet {
        anyhow::bail!("--spans cannot be combined with --quiet");
    }

    let Some(input) = Input::from_cli(cli) else {
        output_welcome(cli.color);
        return Ok(0);
    };
    let color = cli.color.enabled();
    let mut sink = format.sink(SinkOptions {
        labelled: input.is_multi(),
        color,
        detail: cli.detail.detail(),
        chunks: cli.detail.chunks,
        spans: cli.spans,
    });
    let mut detector = Detector::new();
    if let Some(threshold) = cli.threshold {
        detector = detector.with_threshold(threshold);
    }

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let exit_policy = if cli.exit_status {
        ExitPolicy::Classification
    } else {
        ExitPolicy::Standard
    };
    match drive(
        &input,
        &detector,
        sink.as_mut(),
        &mut out,
        cli.batch_size.get(),
    ) {
        Ok(summary) => Ok(summary.exit_code(exit_policy)),
        // A consumer such as `head` closed the pipe: it got what it asked for.
        Err(e) if is_broken_pipe(&e) => Ok(0),
        Err(e) => Err(e),
    }
}

fn is_broken_pipe(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<io::Error>()
        .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
}

/// Documents handed to the detector per pass; the backend's scheduling strategy decides how
/// a pass is spread over forwards and threads. Bounds memory and how much output waits on the
/// model at once. 256 is the knee of the window sweep on the CPU backend (97% of the plateau,
/// ~85 ms to first output) and holds four of the GPU backend's 64-document passes.
pub const BATCH_SIZE: usize = 256;

const DEFAULT_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(BATCH_SIZE).expect("BATCH_SIZE > 0");

/// Stream documents through the model in batches, handing each result to the sink in input
/// order as soon as its batch is scored.
fn drive(
    input: &Input,
    detector: &Detector,
    sink: &mut dyn Sink,
    out: &mut dyn Write,
    batch_size: usize,
) -> Result<RunSummary> {
    let mut run = Run {
        detector,
        sink,
        out,
        summary: RunSummary::default(),
        pending: Vec::with_capacity(batch_size),
    };
    run.sink.begin(run.out)?;
    for document in input.documents() {
        match document {
            Ok(document) => {
                run.pending.push(document);
                if run.pending.len() == batch_size {
                    run.score_pending()?;
                    run.out.flush()?;
                }
            }
            Err(SourceError { id, error }) => {
                // Flush first so the failure lands where the source produced it.
                run.score_pending()?;
                run.emit(&id, &Err(error))?;
                run.out.flush()?;
            }
        }
    }
    run.score_pending()?;
    run.sink.finish(run.out, &run.summary)?;
    run.out.flush()?;
    Ok(run.summary)
}

/// One run's moving parts: the batch waiting to be scored and where results go.
struct Run<'a> {
    detector: &'a Detector,
    sink: &'a mut dyn Sink,
    out: &'a mut dyn Write,
    summary: RunSummary,
    pending: Vec<Document>,
}

impl Run<'_> {
    fn score_pending(&mut self) -> Result<()> {
        // Swapped out so the buffer keeps its capacity across batches.
        let mut batch = std::mem::take(&mut self.pending);
        let texts: Vec<&str> = batch.iter().map(|d| d.text.as_str()).collect();
        let results = self.detector.analyze_each(&texts);
        for (document, result) in batch.iter().zip(results) {
            self.emit(&document.id, &result.map_err(Into::into))?;
        }
        drop(texts);
        batch.clear();
        self.pending = batch;
        Ok(())
    }

    fn emit(&mut self, id: &DocumentId, item: &Item<'_>) -> Result<()> {
        match item {
            Ok(analysis) => self.sink.emit(self.out, id, analysis)?,
            Err(error) => self.sink.emit_error(self.out, id, error)?,
        }
        self.summary.record(item);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_output_honours_explicit_flags_and_agent_env() {
        let plain = Cli::parse_from(["is-it-slop", "hello"]);
        assert_eq!(
            plain.resolve_output_with(CallerEnv::Human),
            OutputFormat::Pretty
        );
        assert_eq!(
            plain.resolve_output_with(CallerEnv::Agent),
            OutputFormat::Agent
        );

        let no_agent = Cli::parse_from(["is-it-slop", "--no-agent", "hello"]);
        assert_eq!(
            no_agent.resolve_output_with(CallerEnv::Agent),
            OutputFormat::Pretty
        );

        let forced = Cli::parse_from(["is-it-slop", "--agent", "hello"]);
        assert_eq!(
            forced.resolve_output_with(CallerEnv::Human),
            OutputFormat::Agent
        );

        let explicit = Cli::parse_from(["is-it-slop", "-o", "json", "hello"]);
        assert_eq!(
            explicit.resolve_output_with(CallerEnv::Agent),
            OutputFormat::Json
        );

        let verbose = Cli::parse_from(["is-it-slop", "--verbose", "hello"]);
        assert_eq!(
            verbose.resolve_output_with(CallerEnv::Agent),
            OutputFormat::Agent,
            "detail flags apply to agent output, so they keep agent mode"
        );
    }
}
