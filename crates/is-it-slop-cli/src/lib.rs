//! CLI module for the is-it-slop text classification tool.
//!
//! A run is a pipeline: an input yields documents, the detector scores them, and an
//! output sink writes each result in the `--output` format. Input location and framing are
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
    collections::BTreeMap,
    io::{self, Write},
    num::NonZeroUsize,
    path::PathBuf,
    thread,
    time::Instant,
};

use anyhow::{Context as _, Result};
use clap::{
    Args, Parser, Subcommand,
    builder::{
        Styles,
        styling::{AnsiColor, Effects},
    },
};
use crossbeam_channel::{Receiver, Sender, bounded};
use owo_colors::OwoColorize;

mod agent;
mod config;
mod failure;
mod input;
mod install_source;
mod output;
mod self_update;
mod stats;

// Public only for the integration tests in `tests/cli.rs`.
#[doc(hidden)]
pub use agent::{AGENT_ENV, AGENT_ENV_VARS};
use config::{Config, Environment};
use failure::Failure;
use input::{Document, DocumentId, Framing, Input, SourceError};
pub use install_source::{InstallSource, Manager};
use is_it_slop::{
    Backend, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, Detector, MIN_JUDGED_TOKENS,
    Threshold,
};
use output::{ColorChoice, Detail, ExitPolicy, OutputFormat, RunSummary, Sink, SinkOptions};

/// The `--help` epilogue, with the cut-offs of the model this build ships.
fn after_long_help() -> String {
    let human = f64::from(DOC_HUMAN_THRESHOLD) * 100.0;
    let ai = f64::from(DOC_AI_THRESHOLD) * 100.0;
    format!(
        "\
\u{1b}[1;33mVerdicts:\u{1b}[0m
    \u{1b}[1mHuman\u{1b}[0m      The overall score is at or below {human:.1}% AI.
    \u{1b}[1mAI\u{1b}[0m         The overall score is at or above {ai:.1}% AI (fitted at 1% false positives).
{AFTER_LONG_HELP_MIXED}    \u{1b}[1mUncertain\u{1b}[0m  The score is between the cutoffs, it reads AI while the sentences read
               human, or the text has under {MIN_JUDGED_TOKENS} tokens, too few to judge.
{AFTER_LONG_HELP_REST}"
    )
}

// Starts on the opening line: a `\` line continuation would also strip the Mixed row's indent.
const AFTER_LONG_HELP_MIXED: &str = "    \u{1b}[1mMixed\u{1b}[0m      Substantial parts read human and others AI, or much of the text is
               AI-assisted (human writing rewritten by AI). Decided sentence by sentence,
               whatever the overall score.
";

const AFTER_LONG_HELP_REST: &str = "  --threshold replaces this with a binary AI/Human decision at that cutoff, even for short texts.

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
  Under 16 tokens the summary says 'Too short to judge'; from 16 to 63 tokens an undecided score
  says 'Short text, inconclusive'.
  Below the reasons come the most AI-like sentences. Texts under 16 tokens show neither them nor
  the Sentences row. --verbose adds explanations under each row,
  the word-level score and chunk spread. With several documents, pretty and agent output give
  one line each; --verbose gives each a full block.

\u{1b}[1;33mOutput formats and the options each accepts:\u{1b}[0m
    pretty   rich terminal view for people     --verbose --quiet --chunks --spans --color
    agent    dense ANSI-free text for agents   --verbose --quiet --chunks --spans
    json     one JSON array of rows            --spans
    jsonl    one JSON row per line             --spans
    tsv      id, classification, basis, strength, ai_probability, with a header
    label    the verdict: Human, AI, Mixed or Uncertain
    score    the AI probability, 0.0 to 1.0
    binary   1 for AI, 0 for Human, at --threshold (0.5 without it)
  JSON rows use the field names of the library bindings' `Analysis` (classification, basis,
  strength, ai_probability, structure_ai_probability, word_choice_ai_probability, branch_gap,
  ai_share, chunks, spans[].label, ...), plus status, id, summary and reasons.
  Any other combination is rejected. --quiet excludes --chunks and --spans. --color only
  affects pretty.

\u{1b}[1;33mRecipes:\u{1b}[0m
  is-it-slop -f essay.txt                   read one document
  is-it-slop -f essay.txt --spans           ...and see which parts read as AI
  is-it-slop -f a.txt -f b.txt              one row per document; add -v for full blocks
  is-it-slop -f texts.jsonl -i jsonl -o jsonl   score a dataset for another tool
  is-it-slop -o label -e -f essay.txt       branch on the verdict in a shell script
  is-it-slop -o binary -t 0.9 -f essay.txt  a strict 0/1 for tools that want a yes or no

\u{1b}[1;33mAgent mode:\u{1b}[0m
  When invoked inside a coding agent harness (Claude Code, Codex, Pi, Gemini, Cursor, etc.),
  default output switches to ANSI-free structured text (`-o agent`). --verbose and --quiet apply
  to it as to pretty. IS_IT_SLOP_AGENT=1 or 0 forces it on or off for a whole environment;
  --agent, --no-agent and --output override both; any other value is an error.

\u{1b}[1;33mExit status:\u{1b}[0m
  0 on success, 1 if any document could not be scored, 2 for an invalid command line.
  With --exit-status: 0 = AI detected, 1 = Human only, 2 = Error, 3 = Mixed detected,
  4 = Uncertain. (Priority across multiple documents: error > AI > Mixed > Uncertain > Human.)
";

fn output_welcome(out: &mut impl Write, render: config::Render) -> io::Result<()> {
    let color = matches!(render, config::Render::Pretty { color: true, .. });
    let version = env!("CARGO_PKG_VERSION");
    let bold = |text: &str| {
        if color {
            text.bold().to_string()
        } else {
            text.to_owned()
        }
    };
    writeln!(
        out,
        "{} v{version} — {}",
        bold("is-it-slop"),
        bold("Detect AI-generated text")
    )?;
    writeln!(out)?;
    writeln!(out, "{}", bold("Usage:"))?;
    writeln!(out, "  is-it-slop [OPTIONS] [TEXT]")?;
    writeln!(out)?;
    writeln!(out, "{}", bold("Examples:"))?;
    writeln!(
        out,
        "  is-it-slop \"Hello world\"              Classify text directly"
    )?;
    writeln!(
        out,
        "  is-it-slop -f essay.txt               Classify a file"
    )?;
    writeln!(
        out,
        "  is-it-slop -f texts.txt -i lines      One document per line"
    )?;
    writeln!(
        out,
        "  echo \"text\" | is-it-slop              Pipe text on stdin"
    )?;
    writeln!(
        out,
        "  is-it-slop -o jsonl -f texts.jsonl    Machine-readable output"
    )?;
    writeln!(
        out,
        "  is-it-slop --help                     See all options & metric glossary"
    )?;
    out.flush()
}

/// Top-level commands for is-it-slop
#[derive(Debug, Subcommand)]
pub(crate) enum Commands {
    /// Manage the is-it-slop executable
    #[command(name = "self")]
    Self_(SelfNamespace),
}

/// Self management namespace
#[derive(Debug, Args)]
pub(crate) struct SelfNamespace {
    /// Self subcommand to execute
    #[command(subcommand)]
    pub(crate) command: SelfCommand,
}

/// Self subcommands
#[derive(Debug, Subcommand)]
pub(crate) enum SelfCommand {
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
    after_long_help = after_long_help(),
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
    pub(crate) command: Option<Commands>,

    /// Text to analyze ("-" reads stdin)
    #[arg(value_name = "TEXT", conflicts_with = "file")]
    pub(crate) text: Option<String>,

    /// Read from files ("-" for stdin); repeatable
    #[arg(short, long, value_name = "PATH", help_heading = HEADING_INPUT)]
    pub(crate) file: Vec<PathBuf>,

    /// How each input splits into documents
    #[arg(
        short,
        long,
        value_enum,
        value_name = "FRAMING",
        default_value_t,
        help_heading = HEADING_INPUT
    )]
    pub(crate) input: Framing,

    /// Output format (defaults to `agent` inside agent harnesses, `pretty` otherwise)
    #[arg(short, long, value_enum, value_name = "FORMAT", help_heading = HEADING_OUTPUT)]
    pub(crate) output: Option<OutputFormat>,

    /// Force ANSI-free structured output for AI agents (same as --output agent)
    #[arg(long, conflicts_with_all = ["no_agent", "output"], help_heading = HEADING_OUTPUT)]
    pub(crate) agent: bool,

    /// Disable automatic agent-harness detection and use human pretty output
    #[arg(long, conflicts_with = "output", help_heading = HEADING_OUTPUT)]
    pub(crate) no_agent: bool,

    /// Print run statistics to stderr when done: documents, tokens, scoring time, throughput
    /// (not printed if writing the results fails)
    #[arg(long, help_heading = HEADING_OUTPUT)]
    pub(crate) stats: bool,

    /// How much the pretty and agent formats show.
    #[command(flatten)]
    pub(crate) detail: DetailOptions,

    /// Mark the stretches of text that read as AI, AI-assisted, or human (pretty, agent, json,
    /// jsonl)
    #[arg(long, help_heading = HEADING_OUTPUT)]
    pub(crate) spans: bool,

    /// When to colour output (`NO_COLOR` is honoured in auto)
    #[arg(
        long,
        value_enum,
        value_name = "WHEN",
        default_value_t,
        help_heading = HEADING_OUTPUT
    )]
    pub(crate) color: ColorChoice,

    /// Override calibrated four-way verdicts with a binary AI/Human threshold in [0.0, 1.0]
    #[arg(short = 't', long, help_heading = HEADING_CLASSIFICATION)]
    pub(crate) threshold: Option<Threshold>,

    /// Inference backend to use (default: `IS_IT_SLOP_BACKEND`, else auto)
    #[arg(long, value_enum, value_name = "BACKEND", help_heading = HEADING_INFERENCE)]
    pub(crate) backend: Option<config::BackendChoice>,

    /// Print the resolved backend and device, then exit
    #[arg(long, help_heading = HEADING_INFERENCE)]
    pub(crate) backend_info: bool,

    /// Never fall back to Flex if the selected accelerator fails; report the documents it could
    /// not score as errors instead (env: `IS_IT_SLOP_CPU_FALLBACK=0`)
    #[arg(long, help_heading = HEADING_INFERENCE)]
    pub(crate) no_cpu_fallback: bool,

    /// Inference threads: the workers, and the CPU threads scoring uses (default: up to 8 workers
    /// on Flex, 2 on accelerators, scoring on every core)
    #[arg(long, value_name = "N", help_heading = HEADING_INFERENCE)]
    pub(crate) threads: Option<NonZeroUsize>,

    /// Input reader threads for multiple input files (default: up to 4 when several files are
    /// given)
    #[arg(long, value_name = "N", help_heading = HEADING_INFERENCE)]
    pub(crate) readers: Option<NonZeroUsize>,

    /// Documents buffered before each inference pass (use 1 for line-by-line streaming)
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_BATCH_SIZE,
        help_heading = HEADING_INPUT
    )]
    pub(crate) batch_size: NonZeroUsize,

    /// Exit 0 = AI, 1 = Human only, 2 = Error, 3 = Mixed, 4 = Uncertain
    #[arg(short, long, help_heading = HEADING_CLASSIFICATION)]
    pub(crate) exit_status: bool,
}

impl Cli {
    /// The exit policy `--exit-status` asks for.
    pub(crate) const fn exit_policy(&self) -> ExitPolicy {
        if self.exit_status {
            ExitPolicy::Classification
        } else {
            ExitPolicy::Standard
        }
    }
}
/// The flags that the pretty and agent formats honour.
#[derive(Args, Debug, Clone, Copy, Default)]
pub(crate) struct DetailOptions {
    /// Pretty and agent: explain each row and add diagnostics; a full block per document
    #[arg(
        short = 'v',
        long,
        conflicts_with = "quiet",
        help_heading = HEADING_OUTPUT
    )]
    pub(crate) verbose: bool,

    /// Pretty and agent: show only the verdict, the overall score and warnings
    #[arg(short = 'q', long, help_heading = HEADING_OUTPUT)]
    pub(crate) quiet: bool,

    /// Pretty and agent: list every 256-token chunk with its own score and text
    #[arg(long, conflicts_with = "quiet", help_heading = HEADING_OUTPUT)]
    pub(crate) chunks: bool,
}

impl DetailOptions {
    /// The first of these flags given, to name in an error.
    const fn first_given(self) -> Option<&'static str> {
        if self.verbose {
            Some("--verbose")
        } else if self.quiet {
            Some("--quiet")
        } else if self.chunks {
            Some("--chunks")
        } else {
            None
        }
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
const HEADING_INFERENCE: &str = "Inference";

/// Send warnings from is-it-slop itself (a GPU that fails and falls back to flex) to stderr; the
/// GPU runtime's own retry chatter stays off. Does nothing when a subscriber is already installed.
pub fn init_logging() {
    use tracing_subscriber::{
        filter::{LevelFilter, Targets},
        prelude::*,
    };

    let _ = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(io::stderr)
                .without_time()
                .with_target(false),
        )
        .with(Targets::new().with_target("is_it_slop", LevelFilter::WARN))
        .try_init();
}

/// Run a parsed command line and return the process exit code.
///
/// `install_source` is asked only for `self update`, so a host whose executable is not the CLI (the
/// Python and Node.js launchers) can say how it was installed.
#[must_use]
pub fn dispatch(cli: &Cli, install_source: impl FnOnce() -> InstallSource) -> u8 {
    match &cli.command {
        Some(Commands::Self_(SelfNamespace {
            command: SelfCommand::Update { allow_downgrade },
        })) if !cli.backend_info => self_update::run_update(install_source(), *allow_downgrade),
        _ => {
            let exit = cli.exit_policy();
            match execute(cli) {
                Ok(code) => code,
                Err(failure) => failure.report(exit),
            }
        }
    }
}

/// Validate the command line and run it, returning the exit code of a run that completed.
fn execute(cli: &Cli) -> Result<u8, Failure> {
    if cli.backend_info {
        if cli.command.is_some() {
            return Err(config::usage(
                clap::error::ErrorKind::ArgumentConflict,
                "--backend-info cannot be combined with a subcommand",
            )
            .into());
        }
        write_backend_info(&mut io::stdout().lock(), cli)?;
        return Ok(0);
    }
    run(&Config::from_cli(cli, Environment::detect()?)?)
}

fn write_backend_info(out: &mut impl Write, cli: &Cli) -> Result<(), Failure> {
    let info = backend_info_text(cli)?;
    write!(out, "{info}")?;
    out.flush()?;
    Ok(())
}

/// The backend the command line resolves to; a backend this host cannot run is a usage error, as
/// it is for a scoring run.
fn backend_info_text(cli: &Cli) -> Result<String, clap::Error> {
    let backend = config::Inference::from_cli(cli)?.backend;
    let info = Detector::new()
        .with_backend(backend)
        .map_err(|error| config::usage(clap::error::ErrorKind::InvalidValue, &error.to_string()))?
        .backend_info();
    Ok(format!(
        "backend: {}\ndevice: {}\n",
        info.backend, info.device
    ))
}

/// Run a validated configuration and return the process exit code.
///
/// Results go to stdout. Documents that cannot be scored are reported by the sink; only setup,
/// input and output failures come back as `Err`.
fn run(config: &Config) -> Result<u8, Failure> {
    let Some(input) = &config.input else {
        output_welcome(&mut io::stdout().lock(), config.render)?;
        return Ok(0);
    };
    let (format, options) = config.render.sink_options(input);
    let mut sink = format.sink(options);
    let detector = &config.detector;
    let backend = detector.backend_info().backend;
    let threads = config
        .threads
        .map_or_else(|| default_threads(backend), NonZeroUsize::get);
    let readers = config
        .readers
        .map_or_else(|| default_readers(input), NonZeroUsize::get);

    let stdout = io::stdout();
    let mut out = stdout.lock();
    // `--threads` bounds the scoring too: otherwise each pass spreads over rayon's global pool,
    // one thread per core.
    let pool = config
        .threads
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.get())
                .thread_name(|index| format!("is-it-slop-score-{index}"))
                .build()
        })
        .transpose()
        .context("building the scoring thread pool")?;
    let worker_detector = detector.clone();
    let started = Instant::now();
    let result = drive(
        input,
        move |batch| match &pool {
            Some(pool) => pool.install(|| process_batch(&worker_detector, format, options, batch)),
            None => process_batch(&worker_detector, format, options, batch),
        },
        sink.as_mut(),
        &mut out,
        PipelineConfig {
            batch_size: config.batch_size.get(),
            threads,
            readers,
        },
    );
    let elapsed = started.elapsed();
    if let Some(report) = detector.fallback_report() {
        eprintln!("warning: {report}");
    }
    // A run that fails to write its results loses its summary, so it has no stats line.
    let summary = result?;
    if config.stats {
        eprintln!(
            "{}",
            stats::RunStats {
                summary,
                elapsed,
                backend,
                threads
            }
        );
    }
    Ok(summary.exit_code(config.exit))
}

/// Documents handed to the detector per pass.
///
/// The backend's scheduling strategy decides how a pass is spread over forwards and threads. Bounds
/// memory and how much output waits on the model at once; 256 also holds four of the accelerator
/// backends' 64-document passes.
// Public only for the integration tests in `tests/cli.rs`.
#[doc(hidden)]
pub const BATCH_SIZE: usize = 256;

const DEFAULT_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(BATCH_SIZE).expect("BATCH_SIZE > 0");

/// One run's threading settings.
#[derive(Debug, Clone, Copy)]
struct PipelineConfig {
    batch_size: usize,
    threads: usize,
    readers: usize,
}

/// Flex parallelizes a batch over rayon; a few outer workers overlap batching and encoding with
/// its rayon work while keeping thread and memory use bounded. An accelerator benefits from a
/// second worker overlapping the next batch with the device pass.
fn default_threads(backend: Backend) -> usize {
    if backend == Backend::Flex {
        thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .min(8)
    } else {
        2
    }
}

/// Reading is sequential within one stream; several input files can be read in parallel.
fn default_readers(input: &Input) -> usize {
    let locations = input.location_count();
    if locations <= 1 {
        1
    } else {
        thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .min(locations)
            .min(4)
    }
}

#[derive(Debug)]
enum BatchInput {
    Document(Document),
    SourceError(SourceError),
}

impl From<Result<Document, SourceError>> for BatchInput {
    fn from(item: Result<Document, SourceError>) -> Self {
        match item {
            Ok(document) => Self::Document(document),
            Err(error) => Self::SourceError(error),
        }
    }
}

struct Batch {
    seq: usize,
    items: Vec<BatchInput>,
}

enum WorkerItem {
    Ok {
        classification: Classification,
        tokens: usize,
        bytes: Vec<u8>,
    },
    Err {
        id: DocumentId,
        error: anyhow::Error,
    },
}

struct BatchResult {
    seq: usize,
    items: Vec<WorkerItem>,
}

enum LoadItem {
    Item(Result<Document, SourceError>),
    End,
}

/// Run the reader -> batcher -> inference workers -> ordered writer pipeline.
///
/// Every queue is bounded: readers backpressure on their location channel, the batcher on the
/// batch queue, and workers on the result queue. `permit_tx`/`permit_rx` bounds all dispatched
/// batches (including those waiting for order) so out-of-order completion cannot grow memory.
///
/// `process` scores one batch on a worker thread. A panic in any pipeline thread stops the run and
/// is re-raised on this thread once every thread has ended, so it never hangs or becomes an error.
fn drive(
    input: &Input,
    process: impl Fn(Batch) -> Vec<WorkerItem> + Send + Sync + 'static,
    sink: &mut dyn Sink,
    out: &mut dyn Write,
    config: PipelineConfig,
) -> Result<RunSummary, Failure> {
    let PipelineConfig {
        batch_size,
        threads,
        readers,
    } = config;
    let process = std::sync::Arc::new(process);
    let threads = threads.max(1);
    let queue = threads * 2 + 1;
    let (batch_tx, batch_rx) = bounded::<Batch>(queue);
    let (result_tx, result_rx) = bounded::<WorkerMessage>(queue);
    let (permit_tx, permit_rx) = bounded::<()>(queue);
    for _ in 0..queue {
        let _ = permit_tx.try_send(());
    }

    let mut worker_handles = Vec::with_capacity(threads);
    for index in 0..threads {
        let rx = batch_rx.clone();
        let tx = result_tx.clone();
        let process = std::sync::Arc::clone(&process);
        let name = format!("is-it-slop-infer-{index}");
        let handle = thread::Builder::new()
            .name(name)
            .spawn(move || inference_worker(&*process, &rx, &tx))
            .context("spawning an inference worker")?;
        worker_handles.push(handle);
    }
    drop(batch_rx);
    let locations = input.split_locations();
    let producer_tx = batch_tx.clone();
    let producer = thread::Builder::new()
        .name("is-it-slop-batch".to_owned())
        .spawn(move || produce_batches(&locations, batch_size, readers, &producer_tx, &permit_rx))
        .context("spawning the batch thread")?;
    drop(batch_tx);
    drop(result_tx);

    let mut pending: BTreeMap<usize, BatchResult> = BTreeMap::new();
    let mut next_seq = 0_usize;
    let mut summary = RunSummary::default();
    let mut failure: Option<Failure> = sink.begin(out).err().map(Failure::Output);
    let mut worker_panicked = false;
    if failure.is_none() {
        while let Ok(message) = result_rx.recv() {
            let WorkerMessage::Scored(result) = message else {
                worker_panicked = true;
                break;
            };
            pending.insert(result.seq, result);
            while let Some(result) = pending.remove(&next_seq) {
                let step: io::Result<()> = (|| {
                    for item in result.items {
                        match item {
                            WorkerItem::Ok {
                                classification,
                                tokens,
                                bytes,
                            } => {
                                sink.emit_pre_rendered(out, &bytes)?;
                                summary.record_classification(classification, tokens);
                            }
                            WorkerItem::Err { id, error } => {
                                out.flush()?;
                                sink.emit_error(out, &id, &error)?;
                                summary.record_error();
                            }
                        }
                    }
                    out.flush()?;
                    Ok(())
                })();
                if let Err(error) = step {
                    failure = Some(Failure::Output(error));
                    break;
                }
                let _ = permit_tx.send(());
                next_seq += 1;
            }
            if failure.is_some() {
                break;
            }
        }
    }
    drop(result_rx);

    // A panic in any pipeline thread is re-raised here once every thread has ended.
    let mut panic = None;
    if failure.is_none() && !worker_panicked {
        match producer.join() {
            Ok(Ok(total)) if next_seq != total || !pending.is_empty() => {
                failure = Some(Failure::Run(anyhow::anyhow!(
                    "inference pipeline lost {} result batch(es)",
                    total.saturating_sub(next_seq) + pending.len()
                )));
            }
            Ok(Ok(_)) => {}
            Ok(Err(error)) => failure = Some(Failure::Run(error)),
            Err(producer_panic) => panic = Some(producer_panic),
        }
    } else {
        // Output failed or a worker panicked: stop the producer and let workers drain their
        // current batch so a caller of `run` does not leave reader/inference threads behind.
        drop(permit_tx);
        panic = producer.join().err();
    }
    for handle in worker_handles {
        if let Err(worker_panic) = handle.join() {
            panic.get_or_insert(worker_panic);
        }
    }
    if let Some(panic) = panic {
        std::panic::resume_unwind(panic);
    }

    if let Some(error) = failure {
        return Err(error);
    }
    sink.finish(out, &summary)?;
    out.flush()?;
    Ok(summary)
}

fn produce_batches(
    locations: &[Input],
    batch_size: usize,
    readers: usize,
    batch_tx: &Sender<Batch>,
    permit_rx: &Receiver<()>,
) -> Result<usize> {
    let count = locations.len();
    if count == 0 {
        return Ok(0);
    }
    let capacity = if count == 1 {
        batch_size
    } else {
        batch_size.min(4)
    };
    let mut senders = Vec::with_capacity(count);
    let mut receivers = Vec::with_capacity(count);
    for _ in 0..count {
        let (tx, rx) = bounded(capacity);
        senders.push(Some(tx));
        receivers.push(Some(rx));
    }
    let spawn_limit = readers.max(1).min(count);
    let mut next_spawn = 0_usize;
    let mut handles = Vec::with_capacity(count);
    while next_spawn < spawn_limit {
        spawn_reader(next_spawn, locations, &mut senders, &mut handles)?;
        next_spawn += 1;
    }
    let mut batch = Vec::with_capacity(batch_size);
    let mut seq = 0_usize;
    for (location, receiver) in receivers.iter_mut().enumerate() {
        let receiver = receiver.take().expect("each location has a receiver");
        loop {
            match receiver.recv() {
                Ok(LoadItem::Item(item)) => {
                    batch.push(BatchInput::from(item));
                    if batch.len() == batch_size {
                        dispatch_batch(&mut batch, batch_size, &mut seq, batch_tx, permit_rx)?;
                    }
                }
                Ok(LoadItem::End) => break,
                Err(_) => {
                    // A reader drops its sender without `End` only by panicking.
                    if let Err(panic) = handles.remove(location).join() {
                        std::panic::resume_unwind(panic);
                    }
                    anyhow::bail!(
                        "input reader for location {} stopped unexpectedly",
                        location + 1
                    )
                }
            }
        }
        if next_spawn < count {
            spawn_reader(next_spawn, locations, &mut senders, &mut handles)?;
            next_spawn += 1;
        }
    }
    if !batch.is_empty() {
        dispatch_batch(&mut batch, batch_size, &mut seq, batch_tx, permit_rx)?;
    }
    drop(receivers);
    drop(senders);
    for handle in handles {
        if let Err(panic) = handle.join() {
            std::panic::resume_unwind(panic);
        }
    }
    Ok(seq)
}

fn spawn_reader(
    index: usize,
    locations: &[Input],
    senders: &mut [Option<Sender<LoadItem>>],
    handles: &mut Vec<thread::JoinHandle<()>>,
) -> Result<()> {
    let sender = senders[index]
        .take()
        .expect("each location reader is spawned once");
    let input = locations[index].clone();
    let handle = thread::Builder::new()
        .name(format!("is-it-slop-read-{index}"))
        .spawn(move || {
            for item in input.documents() {
                if sender.send(LoadItem::Item(item)).is_err() {
                    return;
                }
            }
            let _ = sender.send(LoadItem::End);
        })
        .map_err(|error| anyhow::anyhow!("spawning input reader: {error}"))?;
    handles.push(handle);
    Ok(())
}

fn dispatch_batch(
    batch: &mut Vec<BatchInput>,
    batch_size: usize,
    seq: &mut usize,
    batch_tx: &Sender<Batch>,
    permit_rx: &Receiver<()>,
) -> Result<()> {
    permit_rx
        .recv()
        .map_err(|_stopped| anyhow::anyhow!("pipeline stopped before dispatching a batch"))?;
    let items = std::mem::replace(batch, Vec::with_capacity(batch_size));
    batch_tx
        .send(Batch { seq: *seq, items })
        .map_err(|_stopped| anyhow::anyhow!("inference workers stopped"))?;
    *seq += 1;
    Ok(())
}

fn inference_worker(
    process: &dyn Fn(Batch) -> Vec<WorkerItem>,
    receiver: &Receiver<Batch>,
    sender: &Sender<WorkerMessage>,
) {
    let _signal = PanicSignal(sender);
    while let Ok(batch) = receiver.recv() {
        let seq = batch.seq;
        let items = process(batch);
        if sender
            .send(WorkerMessage::Scored(BatchResult { seq, items }))
            .is_err()
        {
            break;
        }
    }
}

/// What a worker tells the writer.
enum WorkerMessage {
    Scored(BatchResult),
    /// The worker panicked: its batch will never arrive, so the run stops.
    Panicked,
}

/// Tells the writer when its worker unwinds, so the run stops instead of waiting for the batch.
struct PanicSignal<'a>(&'a Sender<WorkerMessage>);

impl Drop for PanicSignal<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            let _ = self.0.send(WorkerMessage::Panicked);
        }
    }
}

fn process_batch(
    detector: &Detector,
    format: OutputFormat,
    options: SinkOptions,
    batch: Batch,
) -> Vec<WorkerItem> {
    let items = batch.items;
    let mut outcomes: Vec<Option<WorkerItem>> =
        std::iter::repeat_with(|| None).take(items.len()).collect();
    {
        let texts: Vec<&str> = items
            .iter()
            .filter_map(|item| match item {
                BatchInput::Document(document) => Some(document.text.as_str()),
                BatchInput::SourceError(_) => None,
            })
            .collect();
        let mut results = detector.analyze_each(&texts).into_iter();
        for (index, item) in items.iter().enumerate() {
            let BatchInput::Document(document) = item else {
                continue;
            };
            let result = results.next().expect("one result per document");
            outcomes[index] = Some(match result {
                Ok(analysis) => {
                    let mut bytes = Vec::new();
                    let mut sink = format.sink(options);
                    match sink.emit(&mut bytes, &document.id, &analysis) {
                        Ok(()) => WorkerItem::Ok {
                            classification: analysis.classification(),
                            tokens: analysis.token_count(),
                            bytes,
                        },
                        Err(error) => WorkerItem::Err {
                            id: document.id.clone(),
                            error: anyhow::Error::new(error),
                        },
                    }
                }
                Err(error) => WorkerItem::Err {
                    id: document.id.clone(),
                    error: anyhow::Error::new(error),
                },
            });
        }
    }
    for (index, item) in items.into_iter().enumerate() {
        if let BatchInput::SourceError(source) = item {
            outcomes[index] = Some(WorkerItem::Err {
                id: source.id,
                error: source.error,
            });
        }
    }
    outcomes
        .into_iter()
        .map(|item| item.expect("every batch item is either a document or a source error"))
        .collect()
}

#[cfg(test)]
mod tests {
    use config::{Classify, Render, tests::every_command_line};
    use output::Item;

    use super::*;

    const ONE: &str = "Four score and seven years ago our fathers brought forth on this \
        continent, a new nation, conceived in Liberty, and dedicated to the proposition that all \
        men are created equal. Now we are engaged in a great civil war, testing whether that \
        nation, or any nation so conceived and so dedicated, can long endure.";

    /// One distinct valid configuration and a command line that produces it.
    struct Case {
        render: Render,
        classify: Classify,
        exit: ExitPolicy,
        input: Input,
        argv: Vec<String>,
    }

    /// Every distinct configuration a valid command line can produce, for one document and for
    /// two.
    fn every_valid_case() -> Vec<Case> {
        let mut cases: Vec<Case> = Vec::new();
        for (args, env) in every_command_line() {
            for color in [false, true] {
                let env = Environment {
                    stdout_supports_color: color,
                    ..env
                };
                for framing in ["text", "lines"] {
                    let mut argv = args.clone();
                    argv.extend(["-i".to_owned(), framing.to_owned(), "x".to_owned()]);
                    let Ok(config) = Cli::try_parse_from(&argv)
                        .map_err(drop)
                        .and_then(|cli| Config::from_cli(&cli, env).map_err(drop))
                    else {
                        continue;
                    };
                    let classify = config.classify();
                    let input = config.input.expect("the command line names a text");
                    let seen = cases.iter().any(|c| {
                        (c.render, c.classify, c.exit, c.input.is_multi())
                            == (config.render, classify, config.exit, input.is_multi())
                    });
                    if !seen {
                        cases.push(Case {
                            render: config.render,
                            classify,
                            exit: config.exit,
                            input,
                            argv,
                        });
                    }
                }
            }
        }
        cases
    }

    /// Every distinct valid configuration meets its format's contract, on one document and on
    /// two. The texts are scored once per classification and rendered by every configuration,
    /// since only the output stage differs between them.
    #[test]
    fn every_valid_combination_writes_well_formed_output() {
        let cases = every_valid_case();
        assert!(cases.len() > 100, "only {} distinct cases", cases.len());
        let two = format!("{ONE}\nA short second line.");
        for (multi, texts) in [
            (false, vec![ONE]),
            (true, vec![ONE, two.lines().nth(1).unwrap()]),
        ] {
            let ids: Vec<DocumentId> = (1..=texts.len())
                .map(|index| DocumentId::Record {
                    source: input::Source::Argument,
                    index,
                    id: None,
                })
                .collect();
            let mut classifies: Vec<Classify> = Vec::new();
            for case in cases.iter().filter(|c| c.input.is_multi() == multi) {
                if !classifies.contains(&case.classify) {
                    classifies.push(case.classify);
                }
            }
            for classify in classifies {
                let items: Vec<Item<'_>> = classify
                    .detector(Backend::Auto, is_it_slop::CpuFallback::Enabled)
                    .expect("auto always resolves")
                    .analyze_each(&texts)
                    .into_iter()
                    .map(|result| result.map_err(anyhow::Error::from))
                    .collect();
                assert!(items.iter().all(Result::is_ok), "every text scores");
                for case in cases
                    .iter()
                    .filter(|c| c.input.is_multi() == multi && c.classify == classify)
                {
                    check_case(case, &ids, &items);
                }
            }
        }
    }

    fn check_case(case: &Case, ids: &[DocumentId], items: &[Item<'_>]) {
        let (format, options) = case.render.sink_options(&case.input);
        let mut sink = format.sink(options);
        let mut out = Vec::new();
        let mut summary = RunSummary::default();
        sink.begin(&mut out).unwrap();
        for (id, item) in ids.iter().zip(items) {
            match item {
                Ok(analysis) => sink.emit(&mut out, id, analysis).unwrap(),
                Err(error) => sink.emit_error(&mut out, id, error).unwrap(),
            }
            summary.record(item);
        }
        sink.finish(&mut out, &summary).unwrap();
        let out = String::from_utf8(out).expect("output is UTF-8");
        check_contract(case, &out, ids.len());
        let code = summary.exit_code(case.exit);
        let codes = match case.exit {
            ExitPolicy::Standard => 0..=0,
            ExitPolicy::Classification => 0..=4,
        };
        assert!(codes.contains(&code), "exit {code} for {:?}", case.argv);
    }

    fn check_contract(case: &Case, out: &str, docs: usize) {
        let argv = &case.argv;
        let lines: Vec<&str> = out.lines().collect();
        let binary = matches!(case.classify, Classify::Binary(_));
        match case.render {
            Render::Pretty { color, .. } => {
                assert_eq!(
                    out.contains('\x1b'),
                    color,
                    "colour as asked: {argv:?}\n{out}"
                );
                if !color {
                    for line in &lines {
                        assert!(line.chars().count() <= 80, "{argv:?} too wide: {line}");
                    }
                }
            }
            Render::Agent(_) => assert!(!out.contains('\x1b'), "{argv:?}\n{out}"),
            Render::Json { .. } => {
                let rows: Vec<serde_json::Value> = serde_json::from_str(out).expect("JSON array");
                assert_eq!(rows.len(), docs, "{argv:?}");
            }
            Render::Jsonl { .. } => {
                assert_eq!(lines.len(), docs, "{argv:?}");
                for line in lines {
                    let _: serde_json::Value = serde_json::from_str(line).expect("JSON line");
                }
            }
            Render::Tsv => {
                assert_eq!(lines.len(), docs + 1, "{argv:?}");
                let columns = lines[0].split('\t').count();
                assert!(lines.iter().all(|l| l.split('\t').count() == columns));
            }
            Render::Label | Render::Score | Render::Binary => {
                assert_eq!(lines.len(), docs, "{argv:?}");
                for line in lines {
                    let value = line
                        .rsplit('\t')
                        .next()
                        .unwrap()
                        .rsplit(": ")
                        .next()
                        .unwrap();
                    match case.render {
                        Render::Label if binary => assert!(["AI", "Human"].contains(&value)),
                        Render::Label => {
                            assert!(["AI", "Human", "Mixed", "Uncertain"].contains(&value));
                        }
                        Render::Score => {
                            let p: f32 = value.parse().expect("a probability");
                            assert!((0.0..=1.0).contains(&p));
                        }
                        _ => assert!(["0", "1"].contains(&value), "{argv:?}: {line}"),
                    }
                }
            }
        }
    }

    #[test]
    fn help_verdict_rows_share_one_indent() {
        let help = after_long_help();
        for verdict in ["Human", "AI", "Mixed", "Uncertain"] {
            let row = format!("\n    \u{1b}[1m{verdict}\u{1b}[0m");
            assert!(help.contains(&row), "{verdict} row is not indented");
        }
    }

    fn backend_info(argv: &[&str]) -> Result<String, clap::Error> {
        backend_info_text(
            &Cli::try_parse_from([&["is-it-slop", "--backend-info"], argv].concat()).unwrap(),
        )
    }

    #[test]
    fn backend_info_reports_flex_and_rejects_unavailable_backends() {
        assert_eq!(
            backend_info(&["--backend", "flex"]).unwrap(),
            "backend: flex\ndevice: flex\n"
        );
        #[cfg(not(feature = "cuda"))]
        {
            let error = backend_info(&["--backend", "cuda"]).unwrap_err();
            assert!(
                error.to_string().contains("backend `cuda` is unavailable"),
                "{error}"
            );
            assert_eq!(Failure::from(error).report(ExitPolicy::Standard), 2);
        }
    }

    #[test]
    fn backend_info_cannot_be_combined_with_a_subcommand() {
        let cli = Cli::try_parse_from(["is-it-slop", "--backend-info", "self", "update"]).unwrap();
        assert!(matches!(execute(&cli), Err(Failure::Usage(_))));
    }

    /// Run five one-document batches on `threads` workers, the second of which panics.
    fn drive_with_a_panicking_worker(threads: usize) {
        let cli = Cli::try_parse_from(["is-it-slop", "-i", "lines", "a\nb\nc\nd\ne"]).unwrap();
        let input = Input::from_cli(&cli).unwrap();
        let process = |batch: Batch| -> Vec<WorkerItem> {
            batch
                .items
                .into_iter()
                .map(|item| match item {
                    BatchInput::Document(document) if document.text == "b" => {
                        panic!("scoring failed")
                    }
                    BatchInput::Document(document) => WorkerItem::Ok {
                        classification: Classification::Human,
                        tokens: 1,
                        bytes: format!("{}\n", document.text).into_bytes(),
                    },
                    BatchInput::SourceError(_) => unreachable!("the input is well formed"),
                })
                .collect()
        };
        let mut sink = OutputFormat::Label.sink(SinkOptions {
            labelled: false,
            color: false,
            detail: Detail::Normal,
            chunks: false,
            spans: false,
        });
        let _ = drive(
            &input,
            process,
            sink.as_mut(),
            &mut Vec::new(),
            PipelineConfig {
                batch_size: 1,
                threads,
                readers: 1,
            },
        );
    }

    #[test]
    #[should_panic(expected = "scoring failed")]
    fn a_worker_panic_reaches_the_caller_with_one_worker() {
        drive_with_a_panicking_worker(1);
    }

    #[test]
    #[should_panic(expected = "scoring failed")]
    fn a_worker_panic_reaches_the_caller_with_several_workers() {
        drive_with_a_panicking_worker(3);
    }

    #[test]
    fn broken_pipe_in_welcome_and_backend_info_exits_zero() {
        struct BrokenPipeWriter;

        impl Write for BrokenPipeWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::from(io::ErrorKind::BrokenPipe))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let welcome_err =
            Failure::from(output_welcome(&mut BrokenPipeWriter, Render::Label).unwrap_err());
        assert_eq!(welcome_err.report(ExitPolicy::Standard), 0);

        let cli =
            Cli::try_parse_from(["is-it-slop", "--backend-info", "--backend", "flex"]).unwrap();
        let info_err = write_backend_info(&mut BrokenPipeWriter, &cli).unwrap_err();
        assert!(matches!(
            info_err,
            Failure::Output(ref err) if err.kind() == io::ErrorKind::BrokenPipe
        ));
        assert_eq!(info_err.report(ExitPolicy::Standard), 0);
    }
}
