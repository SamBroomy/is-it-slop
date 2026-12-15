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
pub mod config;
pub mod input;
pub mod install_source;
pub mod output;
pub mod self_update;

use config::{Config, Environment};
use input::{Document, DocumentId, Framing, Input, SourceError};
use is_it_slop::{Backend, Detector, Threshold};
use output::{ColorChoice, Detail, Item, OutputFormat, RunSummary, Sink};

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

    /// Inference backend to use (env: `IS_IT_SLOP_BACKEND`)
    #[arg(
        long,
        value_enum,
        value_name = "BACKEND",
        default_value = "auto",
        env = "IS_IT_SLOP_BACKEND",
        help_heading = HEADING_INFERENCE
    )]
    pub backend: config::BackendChoice,

    /// Print the resolved backend and device, then exit
    #[arg(long, help_heading = HEADING_INFERENCE)]
    pub backend_info: bool,

    /// Never fall back to Flex if the selected accelerator fails; panic instead (env:
    /// `IS_IT_SLOP_CPU_FALLBACK`)
    #[arg(long, help_heading = HEADING_INFERENCE)]
    pub no_cpu_fallback: bool,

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
pub fn dispatch(cli: &Cli, install_source: impl FnOnce() -> install_source::InstallSource) -> u8 {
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

/// Why `backend` cannot be used by this build on this machine, or `None` if it can.
pub(crate) fn backend_unavailable(backend: Backend) -> Option<String> {
    if backend == Backend::Auto {
        return None;
    }
    let available = is_it_slop::available_backends();
    if available.contains(&backend) {
        return None;
    }
    let names = available
        .iter()
        .map(|backend| backend.name())
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "backend `{}` is unavailable on this build (available backends: {names})",
        backend.name()
    ))
}

fn backend_info_text(backend: Backend) -> Result<String> {
    if let Some(message) = backend_unavailable(backend) {
        anyhow::bail!(message);
    }
    let info = Detector::new().with_backend(backend).backend_info();
    Ok(format!(
        "backend: {}\ndevice: {}\n",
        info.backend, info.device
    ))
}

fn print_backend_info(cli: &Cli) -> u8 {
    match backend_info_text(cli.backend.into()) {
        Ok(text) => {
            print!("{text}");
            0
        }
        Err(message) => {
            eprintln!("Error: {message}");
            1
        }
    }
}

/// Validate the command line, run it, and return the process exit code. Usage errors print
/// like clap's own and exit 2; other setup errors print and exit 1, or 2 under --exit-status,
/// where 1 means "Human only".
#[must_use]
pub fn execute(cli: &Cli) -> u8 {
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
pub fn run(config: &Config) -> Result<u8> {
    let Some(input) = &config.input else {
        output_welcome(config.render);
        return Ok(0);
    };
    let (format, options) = config.render.sink_options(input);
    let mut sink = format.sink(options);
    let detector = config
        .classify
        .detector(config.backend, config.cpu_fallback);

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let result = drive(
        input,
        &detector,
        sink.as_mut(),
        &mut out,
        config.batch_size.get(),
    );
    if let Some(report) = detector.fallback_report() {
        eprintln!("warning: {report}");
    }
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
    use config::{Classify, Render, tests::every_command_line};
    use output::ExitPolicy;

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
                    let input = config.input.expect("the command line names a text");
                    let seen = cases.iter().any(|c| {
                        (c.render, c.classify, c.exit, c.input.is_multi())
                            == (
                                config.render,
                                config.classify,
                                config.exit,
                                input.is_multi(),
                            )
                    });
                    if !seen {
                        cases.push(Case {
                            render: config.render,
                            classify: config.classify,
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
}
