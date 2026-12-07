//! CLI module for the is-it-slop text classification tool.
//!
//! A run is a pipeline: an [`input::Input`] yields documents, the predictor scores them, and an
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

pub mod input;
#[cfg(not(feature = "self-update"))]
pub mod install_source;
pub mod output;
#[cfg(feature = "self-update")]
pub mod self_update;

use input::{Document, DocumentId, Framing, Input, SourceError};
use is_it_slop::{Predictor, Threshold, pipeline};
use output::{
    ColorChoice, Detail, ExitPolicy, Item, OutputFormat, RunSummary, Scored, Sink, SinkOptions,
};

const AFTER_LONG_HELP: &str = "\
\u{1b}[1;33mConfidence:\u{1b}[0m
  The probability is calibrated (temperature-scaled on the validation split), so its
  distance from the 50% coin-flip point is a meaningful certainty measure:

  \u{1b}[1mConfidence\u{1b}[0m  0% = the model is guessing, 100% = certain either way.

  Use --verbose to also show:

\u{1b}[1mToken Shares\u{1b}[0m
    The model also scores every token. Each score is averaged with its neighbours, then the
    token counts as AI, human or neither (neutral). The three shares add up to 100%. The cut
    offs were fitted so that a document written entirely by one side puts about 5% of its tokens
    in the wrong share. Use --spans to see which text each share covers.

\u{1b}[1mChunk Analysis\u{1b}[0m (multi-chunk documents, >256 tokens):
    \u{1b}[1mChunks\u{1b}[0m       Number of 256-token chunks analyzed.
    \u{1b}[1mDispersion\u{1b}[0m   Standard deviation of per-chunk AI probabilities.
                High dispersion = chunks disagree = possible mixed human/AI content.

  Use --chunks to list every chunk with its AI score and the start of its text. Chunk
  scores come from the model's auxiliary chunk head and are not calibrated: they locate
  AI-looking passages but are not comparable to the document probability or --threshold.

\u{1b}[1;33mExit status:\u{1b}[0m
  0 on success, 1 if any document could not be scored. With --exit-status:
  0 if any document is AI, 1 if none are, 2 if any document could not be scored.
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

    /// Text to analyze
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

    /// Output format
    #[arg(
        short,
        long,
        value_enum,
        value_name = "FORMAT",
        default_value_t,
        help_heading = HEADING_OUTPUT
    )]
    pub output: OutputFormat,

    /// What the pretty format shows.
    #[command(flatten)]
    pub pretty: PrettyOptions,

    /// Mark the stretches of text that read as AI or human (pretty, json and jsonl output)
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

    /// Classification threshold
    #[arg(
        short = 't',
        long,
        default_value_t = Threshold::default(),
        help_heading = HEADING_CLASSIFICATION
    )]
    pub threshold: Threshold,

    /// Documents buffered before each inference pass (use 1 for line-by-line streaming)
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_BATCH_SIZE,
        help_heading = HEADING_INPUT
    )]
    pub batch_size: NonZeroUsize,

    /// Exit 0 if any document is AI, 1 if none are, 2 on error
    #[arg(short, long, help_heading = HEADING_CLASSIFICATION)]
    pub exit_status: bool,
}

/// The flags that only the pretty format honours.
#[derive(Args, Debug, Clone, Copy, Default)]
pub struct PrettyOptions {
    /// Pretty output only: also show the chunk analysis
    #[arg(
        short = 'v',
        long,
        conflicts_with = "quiet",
        help_heading = HEADING_OUTPUT
    )]
    pub verbose: bool,

    /// Pretty output only: show the classification bar and nothing else
    #[arg(short = 'q', long, help_heading = HEADING_OUTPUT)]
    pub quiet: bool,

    /// Pretty output only: list every 256-token chunk with its own score and text
    #[arg(long, conflicts_with = "quiet", help_heading = HEADING_OUTPUT)]
    pub chunks: bool,
}

impl PrettyOptions {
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
    if cli.output != OutputFormat::Pretty && cli.pretty.any() {
        anyhow::bail!("--verbose, --quiet and --chunks only apply to --output pretty");
    }
    if cli.spans
        && !matches!(
            cli.output,
            OutputFormat::Pretty | OutputFormat::Json | OutputFormat::Jsonl
        )
    {
        anyhow::bail!("--spans only applies to --output pretty, json and jsonl");
    }
    if cli.spans && cli.pretty.quiet {
        anyhow::bail!("--spans cannot be combined with --quiet");
    }

    let Some(input) = Input::from_cli(cli) else {
        output_welcome(cli.color);
        return Ok(0);
    };
    let color = cli.color.enabled();
    let mut sink = cli.output.sink(SinkOptions {
        labelled: input.is_multi(),
        color,
        detail: cli.pretty.detail(),
        chunks: cli.pretty.chunks,
        spans: cli.spans,
    });
    let predictor = Predictor::default().with_threshold(cli.threshold);

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let exit_policy = if cli.exit_status {
        ExitPolicy::Classification
    } else {
        ExitPolicy::Standard
    };
    match drive(
        &input,
        &predictor,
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

/// Documents handed to the predictor per pass; the backend's [`pipeline::Strategy`] decides how
/// a pass is spread over forwards and threads. Bounds memory and how much output waits on the
/// model at once. 256 is the knee of the window sweep on the CPU backend (97% of the plateau,
/// ~85 ms to first output) and holds four of the GPU backend's 64-document passes.
pub const BATCH_SIZE: usize = 256;

const DEFAULT_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(BATCH_SIZE).expect("BATCH_SIZE > 0");

/// Stream documents through the model in batches, handing each result to the sink in input
/// order as soon as its batch is scored.
fn drive(
    input: &Input,
    predictor: &Predictor,
    sink: &mut dyn Sink,
    out: &mut dyn Write,
    batch_size: usize,
) -> Result<RunSummary> {
    let mut run = Run {
        predictor,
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
    predictor: &'a Predictor,
    sink: &'a mut dyn Sink,
    out: &'a mut dyn Write,
    summary: RunSummary,
    pending: Vec<Document>,
}

impl Run<'_> {
    fn score_pending(&mut self) -> Result<()> {
        let texts: Vec<&str> = self.pending.iter().map(|d| d.text.as_str()).collect();
        let results = pipeline::predict_each(&texts);
        // Swapped out so the buffer keeps its capacity across batches.
        let mut batch = std::mem::take(&mut self.pending);
        let want_chunk_texts = self.sink.wants_chunk_texts();
        let want_hotspots = self.sink.wants_hotspots();
        for (document, result) in batch.iter().zip(results) {
            let item = result
                .map(|prediction| {
                    let mut scored = Scored::new(prediction, self.predictor.threshold());
                    if want_chunk_texts {
                        scored = scored.with_chunk_texts(pipeline::chunk_texts(&document.text));
                    }
                    if want_hotspots {
                        let hotspots = pipeline::hotspots(&document.text, &scored.prediction);
                        scored = scored.with_hotspots(document.text.clone(), hotspots);
                    }
                    scored
                })
                .map_err(Into::into);
            self.emit(&document.id, &item)?;
        }
        batch.clear();
        self.pending = batch;
        Ok(())
    }

    fn emit(&mut self, id: &DocumentId, item: &Item) -> Result<()> {
        match item {
            Ok(scored) => self.sink.emit(self.out, id, scored)?,
            Err(error) => self.sink.emit_error(self.out, id, error)?,
        }
        self.summary.record(item);
        Ok(())
    }
}
