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
mod input;
mod install_source;
mod output;
mod self_update;

pub use agent::AGENT_ENV_VARS;
use config::{Config, Environment};
use input::{Document, DocumentId, Framing, Input, SourceError};
pub use install_source::{InstallSource, Manager};
use is_it_slop::{
    Backend, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, Detector, Threshold,
};
use output::{ColorChoice, Detail, OutputFormat, RunSummary, Sink, SinkOptions};

/// The `--help` epilogue, with the cut-offs of the model this build ships.
fn after_long_help() -> String {
    let human = f64::from(DOC_HUMAN_THRESHOLD) * 100.0;
    let ai = f64::from(DOC_AI_THRESHOLD) * 100.0;
    format!(
        "\
\u{1b}[1;33mVerdicts:\u{1b}[0m
    \u{1b}[1mHuman\u{1b}[0m      The overall score is at or below {human:.1}% AI.
    \u{1b}[1mAI\u{1b}[0m         The overall score is at or above {ai:.1}% AI (fitted at 1% false positives).
{AFTER_LONG_HELP_REST}"
    )
}

const AFTER_LONG_HELP_REST: &str = "\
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
  Below the reasons come the most AI-like sentences. --verbose adds explanations under each row,
  the word-level score and chunk spread. With several documents, pretty and agent output give
  one line each; --verbose gives each a full block.

\u{1b}[1;33mOutput formats and the options each accepts:\u{1b}[0m
    pretty   rich terminal view for people     --verbose --quiet --chunks --spans --color
    agent    dense ANSI-free text for agents   --verbose --quiet --chunks --spans
    json     one JSON array                    --spans
    jsonl    one JSON object per line          --spans
    tsv      id, classification, basis, strength, ai_probability, with a header
    label    the verdict: Human, AI, Mixed or Uncertain
    score    the AI probability, 0.0 to 1.0
    binary   1 for AI, 0 for Human, at --threshold (0.5 without it)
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
  to it as to pretty. Override with --agent or --no-agent, or pick a format with --output.

\u{1b}[1;33mExit status:\u{1b}[0m
  0 on success, 1 if any document could not be scored, 2 for an invalid command line.
  With --exit-status: 0 = AI detected, 1 = Human only, 2 = Error, 3 = Mixed detected,
  4 = Uncertain. (Priority across multiple documents: error > AI > Mixed > Uncertain > Human.)
";

fn output_welcome(render: config::Render) {
    let color = matches!(render, config::Render::Pretty { color: true, .. });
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

    /// Force ANSI-free structured output for AI agents (same as --output agent)
    #[arg(long, conflicts_with_all = ["no_agent", "output"], help_heading = HEADING_OUTPUT)]
    pub agent: bool,

    /// Disable automatic agent-harness detection and use human pretty output
    #[arg(long, conflicts_with = "output", help_heading = HEADING_OUTPUT)]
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

    /// Inference backend to use (default: `IS_IT_SLOP_BACKEND`, else auto)
    #[arg(long, value_enum, value_name = "BACKEND", help_heading = HEADING_INFERENCE)]
    pub backend: Option<config::BackendChoice>,

    /// Print the resolved backend and device, then exit
    #[arg(long, help_heading = HEADING_INFERENCE)]
    pub backend_info: bool,

    /// Never fall back to Flex if the selected accelerator fails; report the documents it could
    /// not score as errors instead (env: `IS_IT_SLOP_CPU_FALLBACK=0`)
    #[arg(long, help_heading = HEADING_INFERENCE)]
    pub no_cpu_fallback: bool,

    /// Wait for the accelerator before scoring instead of using Flex while it warms up (env:
    /// `IS_IT_SLOP_WARMUP=allow_cpu|wait_for_device`)
    #[arg(long, help_heading = HEADING_INFERENCE)]
    pub wait_for_device: bool,

    /// Inference threads: the workers, and the CPU threads scoring uses (default: up to 8 workers
    /// on Flex, 2 on accelerators, scoring on every core)
    #[arg(long, value_name = "N", help_heading = HEADING_INFERENCE)]
    pub threads: Option<NonZeroUsize>,

    /// Input reader threads for multiple input files (default: up to 4 when several files are
    /// given)
    #[arg(long, value_name = "N", help_heading = HEADING_INFERENCE)]
    pub readers: Option<NonZeroUsize>,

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

/// Run a parsed command line and return the process exit code. `install_source` is asked only for
/// `self update`, so a host whose executable is not the CLI (the Python and Node.js launchers)
/// can say how it was installed.
#[must_use]
pub fn dispatch(cli: &Cli, install_source: impl FnOnce() -> InstallSource) -> u8 {
    if cli.backend_info {
        if cli.command.is_some() {
            eprintln!("Error: --backend-info cannot be combined with a subcommand");
            return 2;
        }
        return print_backend_info(cli);
    }
    match &cli.command {
        Some(Commands::Self_(SelfNamespace {
            command: SelfCommand::Update { allow_downgrade },
        })) => self_update::run_update(install_source(), *allow_downgrade),
        None => execute(cli),
    }
}

fn backend_info_text(backend: Backend) -> Result<String, is_it_slop::Error> {
    let info = Detector::new().with_backend(backend)?.backend_info();
    Ok(format!(
        "backend: {}\ndevice: {}\n",
        info.backend, info.device
    ))
}

/// Print the backend the command line resolves to; a backend this host cannot run is a usage
/// error (exit 2), as it is for a scoring run.
fn print_backend_info(cli: &Cli) -> u8 {
    let text = config::Inference::from_cli(cli).and_then(|inference| {
        backend_info_text(inference.backend).map_err(|error| {
            config::usage(clap::error::ErrorKind::InvalidValue, &error.to_string())
        })
    });
    match text {
        Ok(text) => {
            print!("{text}");
            0
        }
        Err(error) => {
            let _ = error.print();
            u8::try_from(error.exit_code()).unwrap_or(2)
        }
    }
}

/// Validate the command line, run it, and return the process exit code. Usage errors print
/// like clap's own and exit 2; other setup errors print and exit 1, or 2 under --exit-status,
/// where 1 means "Human only".
#[must_use]
fn execute(cli: &Cli) -> u8 {
    let config = match Config::from_cli(cli, Environment::detect()) {
        Ok(config) => config,
        Err(error) => {
            let _ = error.print();
            return u8::try_from(error.exit_code()).unwrap_or(2);
        }
    };
    match run(&config) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("Error: {error:#}");
            config.exit.setup_error_code()
        }
    }
}

/// Run a validated configuration and return the process exit code.
///
/// Results go to stdout. Documents that cannot be scored are reported by the sink; only setup
/// failures come back as `Err`.
///
/// # Errors
///
/// Returns an error if setting up the run or writing its output fails.
fn run(config: &Config) -> Result<u8> {
    let Some(input) = &config.input else {
        output_welcome(config.render);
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
    if let Some(report) = detector.fallback_report() {
        eprintln!("warning: {report}");
    }
    is_it_slop::finish_warmup();
    match result {
        Ok(summary) => Ok(summary.exit_code(config.exit)),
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
/// model at once; 256 also holds four of the accelerator backends' 64-document passes.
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
/// `process` scores one batch on a worker thread. A worker that panics still answers for its
/// batch (see [`InFlight`]), so the writer never waits on a batch that will not come.
fn drive(
    input: &Input,
    process: impl Fn(Batch) -> Vec<WorkerItem> + Send + Sync + 'static,
    sink: &mut dyn Sink,
    out: &mut dyn Write,
    config: PipelineConfig,
) -> Result<RunSummary> {
    let PipelineConfig {
        batch_size,
        threads,
        readers,
    } = config;
    let process = std::sync::Arc::new(process);
    let threads = threads.max(1);
    let queue = threads * 2 + 1;
    let (batch_tx, batch_rx) = bounded::<Batch>(queue);
    let (result_tx, result_rx) = bounded::<BatchResult>(queue);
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
            .name(format!("{name}-supervisor"))
            .spawn(move || {
                // Restart the worker after a panic: its batch has failed (see `InFlight`), and
                // the remaining batches still need scoring.
                while thread::scope(|scope| {
                    thread::Builder::new()
                        .name(name.clone())
                        .spawn_scoped(scope, || inference_worker(&*process, &rx, &tx))
                        .is_ok_and(|worker| worker.join().is_err())
                }) {}
            })
            .map_err(|error| anyhow::anyhow!("spawning inference worker: {error}"))?;
        worker_handles.push(handle);
    }
    drop(batch_rx);
    let locations = input.split_locations();
    let producer_tx = batch_tx.clone();
    let producer = thread::Builder::new()
        .name("is-it-slop-batch".to_owned())
        .spawn(move || produce_batches(&locations, batch_size, readers, &producer_tx, &permit_rx))
        .map_err(|error| anyhow::anyhow!("spawning batch thread: {error}"))?;
    drop(batch_tx);
    drop(result_tx);

    let mut pending: BTreeMap<usize, BatchResult> = BTreeMap::new();
    let mut next_seq = 0usize;
    let mut summary = RunSummary::default();
    let mut write_error: Option<anyhow::Error> = sink.begin(out).err().map(Into::into);
    if write_error.is_none() {
        while let Ok(result) = result_rx.recv() {
            pending.insert(result.seq, result);
            while let Some(result) = pending.remove(&next_seq) {
                let step: Result<()> = (|| {
                    for item in result.items {
                        match item {
                            WorkerItem::Ok {
                                classification,
                                bytes,
                            } => {
                                sink.emit_pre_rendered(out, &bytes)?;
                                summary.record_classification(classification);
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
                    write_error = Some(error);
                    break;
                }
                let _ = permit_tx.send(());
                next_seq += 1;
            }
            if write_error.is_some() {
                break;
            }
        }
    }
    drop(result_rx);

    if write_error.is_none() {
        match producer.join() {
            Ok(Ok(total)) => {
                if next_seq != total || !pending.is_empty() {
                    write_error = Some(anyhow::anyhow!(
                        "inference pipeline lost {} result batch(es)",
                        total.saturating_sub(next_seq) + pending.len()
                    ));
                }
            }
            Ok(Err(error)) => write_error = Some(error),
            Err(_) => write_error = Some(anyhow::anyhow!("input pipeline thread panicked")),
        }
    } else {
        // Output failed: stop the producer and let workers drain their current batch so a
        // caller of `run` does not leave reader/inference threads behind.
        drop(permit_tx);
        let _ = producer.join();
    }
    // Workers restart after a panic, so they only end once the batches run out.
    for handle in worker_handles {
        let _ = handle.join();
    }

    if let Some(error) = write_error {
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
    let mut next_spawn = 0usize;
    let mut handles = Vec::with_capacity(count);
    while next_spawn < spawn_limit {
        spawn_reader(next_spawn, locations, &mut senders, &mut handles)?;
        next_spawn += 1;
    }
    let mut batch = Vec::with_capacity(batch_size);
    let mut seq = 0usize;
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
        if handle.join().is_err() {
            anyhow::bail!("an input reader thread panicked");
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
    sender: &Sender<BatchResult>,
) {
    while let Ok(batch) = receiver.recv() {
        let in_flight = InFlight::new(&batch, sender);
        let items = process(batch);
        if !in_flight.finish(items) {
            break;
        }
    }
}

/// A batch a worker is scoring. If the worker unwinds before [`Self::finish`], dropping this sends
/// the batch back with every document failed.
struct InFlight<'a> {
    seq: usize,
    ids: Vec<DocumentId>,
    sender: &'a Sender<BatchResult>,
    done: bool,
}

impl<'a> InFlight<'a> {
    fn new(batch: &Batch, sender: &'a Sender<BatchResult>) -> Self {
        let ids = batch
            .items
            .iter()
            .map(|item| match item {
                BatchInput::Document(document) => document.id.clone(),
                BatchInput::SourceError(error) => error.id.clone(),
            })
            .collect();
        Self {
            seq: batch.seq,
            ids,
            sender,
            done: false,
        }
    }

    /// Send the scored batch; `false` once the writer has stopped.
    fn finish(mut self, items: Vec<WorkerItem>) -> bool {
        self.done = true;
        self.sender
            .send(BatchResult {
                seq: self.seq,
                items,
            })
            .is_ok()
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let items = std::mem::take(&mut self.ids)
            .into_iter()
            .map(|id| WorkerItem::Err {
                id,
                error: anyhow::anyhow!(
                    "scoring panicked in {} (its message is on stderr)",
                    thread::current().name().unwrap_or("an inference worker")
                ),
            })
            .collect();
        let _ = self.sender.send(BatchResult {
            seq: self.seq,
            items,
        });
    }
}

fn process_batch(
    detector: &Detector,
    format: OutputFormat,
    options: SinkOptions,
    batch: Batch,
) -> Vec<WorkerItem> {
    let items = batch.items;
    let mut outcomes: Vec<Option<WorkerItem>> = (0..items.len()).map(|_| None).collect();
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
    use output::{ExitPolicy, Item};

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
                    .detector(
                        Backend::Auto,
                        is_it_slop::CpuFallback::Enabled,
                        is_it_slop::WarmupPolicy::AllowCpu,
                    )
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
    fn backend_info_reports_flex_and_rejects_unavailable_backends() {
        assert_eq!(
            backend_info_text(Backend::Flex).unwrap(),
            "backend: flex\ndevice: flex\n"
        );
        #[cfg(not(feature = "cuda"))]
        assert!(
            backend_info_text(Backend::Cuda)
                .unwrap_err()
                .to_string()
                .contains("backend `cuda` is unavailable")
        );
    }

    #[test]
    fn backend_info_flag_parses_and_conflicts_with_self() {
        let cli = Cli::try_parse_from(["is-it-slop", "--backend-info"]).unwrap();
        assert!(cli.backend_info);
        assert!(
            Cli::try_parse_from(["is-it-slop", "self", "--backend-info"]).is_err(),
            "--backend-info cannot be combined with a subcommand"
        );
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn backend_info_for_an_unavailable_backend_is_a_usage_error() {
        let cli =
            Cli::try_parse_from(["is-it-slop", "--backend", "cuda", "--backend-info"]).unwrap();
        assert_eq!(print_backend_info(&cli), 2);
    }

    #[test]
    fn a_panicking_worker_fails_its_documents_without_stopping_the_run() {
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
                        bytes: format!("{}\n", document.text).into_bytes(),
                    },
                    BatchInput::SourceError(_) => unreachable!("the input is well formed"),
                })
                .collect()
        };
        for threads in [1, 3] {
            let mut sink = OutputFormat::Label.sink(SinkOptions {
                labelled: false,
                color: false,
                detail: Detail::Normal,
                chunks: false,
                spans: false,
            });
            let mut out = Vec::new();
            let summary = drive(
                &input,
                process,
                sink.as_mut(),
                &mut out,
                PipelineConfig {
                    batch_size: 1,
                    threads,
                    readers: 1,
                },
            )
            .unwrap();
            assert_eq!((summary.human, summary.errors), (4, 1), "{threads} threads");
            assert_eq!(String::from_utf8(out).unwrap(), "a\nc\nd\ne\n");
        }
    }
}
