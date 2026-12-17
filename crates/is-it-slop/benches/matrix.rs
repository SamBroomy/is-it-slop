//! Backend tuning matrix: warm throughput/latency and process cold start to CSV.
//!
//! Run with `just inference::bench-matrix` (see `crates/is-it-slop/justfile`) or
//! `cargo bench -p is-it-slop --bench matrix -- <args>`. The target runs one backend per process
//! because each compiled backend shares the embedded model cache; the recipe builds the requested
//! feature combination and selects the backend with `--backend`.
//!
//! Warm mode sweeps counts x strategies (auto policy, or explicit docs-per-forward x
//! concurrency), warming each shape before timing `--repeats` calls. Cold mode re-runs itself as a
//! fresh child process per sample and records the first call, second call, their difference
//! (start-up) and the full child process wall time.

use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    str::FromStr,
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use is_it_slop::{
    Backend, CpuFallback, Detector,
    tuning::{Concurrency, Strategy},
};
use serde::Deserialize;

const HEADER: &str = "phase,backend,device,corpus,count,docs_per_forward,concurrency,warmup,repeats,samples,median_ms,min_ms,mean_ms,docs_per_s,first_ms,second_ms,startup_ms,process_ms";

#[derive(Parser, Debug)]
#[command(about = "Benchmark inference backends and write CSV rows for plotting")]
struct Args {
    #[arg(long, env = "IS_IT_SLOP_BACKEND", default_value = "auto")]
    backend: String,
    #[arg(long)]
    corpus: PathBuf,
    #[arg(long)]
    corpus_name: Option<String>,
    /// Optional backend label in CSV rows, to tell build variants of one backend apart.
    #[arg(long)]
    label: Option<String>,
    #[arg(long, value_delimiter = ',', default_value = "1")]
    counts: Vec<usize>,
    /// `auto` uses the backend's default policy; numbers are docs per forward pass.
    #[arg(long, value_delimiter = ',', default_value = "auto,1,2,4,8,16,32,64")]
    batches: Vec<BatchArg>,
    /// Concurrency for explicit batch sizes (`seq` or `par`); `auto` batches ignore it.
    #[arg(long, value_delimiter = ',', default_value = "seq,par")]
    concurrency: Vec<ConcurrencyArg>,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    #[arg(long, default_value_t = 3)]
    repeats: usize,
    #[arg(long, value_enum, default_value_t = Mode::Warm)]
    mode: Mode,
    #[arg(long, default_value_t = 7)]
    samples: usize,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    append: bool,
    #[arg(long, hide = true)]
    child: bool,
    #[arg(long, hide = true)]
    shape_probe: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Mode {
    Warm,
    Cold,
    Shape,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchArg {
    Auto,
    Fixed(NonZeroUsize),
}

impl FromStr for BatchArg {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        value
            .parse()
            .map(Self::Fixed)
            .map_err(|error| format!("invalid batch size {value:?} (at least 1): {error}"))
    }
}

impl BatchArg {
    fn label(self) -> String {
        match self {
            Self::Auto => "auto".to_owned(),
            Self::Fixed(docs) => docs.to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConcurrencyArg {
    Sequential,
    Concurrent,
}

impl FromStr for ConcurrencyArg {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "seq" | "sequential" => Ok(Self::Sequential),
            "par" | "concurrent" => Ok(Self::Concurrent),
            other => Err(format!(
                "unknown concurrency {other:?} (expected seq or par)"
            )),
        }
    }
}

impl ConcurrencyArg {
    const fn label(self) -> &'static str {
        match self {
            Self::Sequential => "seq",
            Self::Concurrent => "par",
        }
    }

    const fn value(self) -> Concurrency {
        match self {
            Self::Sequential => Concurrency::Sequential,
            Self::Concurrent => Concurrency::Concurrent,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StrategySpec {
    batch: BatchArg,
    concurrency: Option<ConcurrencyArg>,
}

impl StrategySpec {
    fn strategy(self) -> Option<Strategy> {
        match self.batch {
            BatchArg::Auto => None,
            BatchArg::Fixed(docs) => Some(Strategy::new(
                docs,
                self.concurrency
                    .unwrap_or(ConcurrencyArg::Sequential)
                    .value(),
            )),
        }
    }

    fn batch_label(self) -> String {
        self.batch.label()
    }

    const fn concurrency_label(self) -> &'static str {
        match self.concurrency {
            Some(concurrency) => concurrency.label(),
            None => "auto",
        }
    }

    const fn child_concurrency(self) -> &'static str {
        match self.concurrency {
            Some(concurrency) => concurrency.label(),
            None => "seq",
        }
    }
}

fn strategy_specs(args: &Args) -> Vec<StrategySpec> {
    let mut specs = Vec::new();
    for &batch in &args.batches {
        match batch {
            BatchArg::Auto => specs.push(StrategySpec {
                batch,
                concurrency: None,
            }),
            BatchArg::Fixed(_) => {
                for &concurrency in &args.concurrency {
                    specs.push(StrategySpec {
                        batch,
                        concurrency: Some(concurrency),
                    });
                }
            }
        }
    }
    specs.dedup_by(|a, b| a.batch == b.batch && a.concurrency == b.concurrency);
    specs
}

#[derive(Deserialize)]
struct Record {
    text: String,
}

/// Resolve a relative path from the workspace root: `cargo bench` runs the target with the crate
/// directory as its working directory, while the recipes and docs use repo-root-relative paths.
fn resolve_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest.parent().and_then(Path::parent).unwrap_or(manifest);
    workspace.join(path)
}

fn load_corpus(path: &Path) -> Result<Vec<String>> {
    let path = resolve_path(path);
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("reading corpus {}", path.display()))?;
    let mut docs = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: Record = serde_json::from_str(line)
            .with_context(|| format!("{}:{}: bad record", path.display(), index + 1))?;
        docs.push(record.text);
    }
    ensure!(!docs.is_empty(), "{} has no records", path.display());
    Ok(docs)
}

fn backend_label(args: &Args, info: &is_it_slop::BackendInfo) -> String {
    args.label
        .clone()
        .unwrap_or_else(|| info.backend.as_str().to_owned())
}

fn corpus_name(args: &Args) -> String {
    args.corpus_name.clone().unwrap_or_else(|| {
        args.corpus.file_stem().map_or_else(
            || "corpus".to_owned(),
            |stem| stem.to_string_lossy().into_owned(),
        )
    })
}

fn parse_backend(value: &str) -> Result<Backend> {
    value
        .parse::<Backend>()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

fn build_detector(
    backend: &str,
    spec: StrategySpec,
) -> Result<(Detector, is_it_slop::BackendInfo)> {
    let backend = parse_backend(backend)?;
    let mut detector = Detector::new()
        .with_backend(backend)?
        .with_cpu_fallback(CpuFallback::Disabled);
    if let Some(strategy) = spec.strategy() {
        // An explicit strategy is measured on the device, never on Flex while it prepares.
        detector = detector
            .with_strategy(strategy)
            .with_warmup_policy(is_it_slop::WarmupPolicy::WaitForDevice);
    }
    let info = detector.backend_info();
    Ok((detector, info))
}

fn check_results(results: Vec<Result<is_it_slop::Analysis<'_>, is_it_slop::Error>>) -> Result<()> {
    for result in results {
        result.map_err(|error| anyhow::anyhow!("analysis failed: {error}"))?;
    }
    Ok(())
}

fn stats(values: &mut [f64]) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    let median = values[values.len() / 2];
    let min = values[0];
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (median, min, mean)
}

fn csv_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

#[derive(Debug, Clone, Copy)]
enum WriteMode {
    Truncate,
    Append,
}

struct CsvWriter {
    out: BufWriter<File>,
}

impl CsvWriter {
    fn open(path: &Path, mode: WriteMode) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let existing = path.metadata().is_ok_and(|meta| meta.len() > 0);
        let (file, write_header) = if matches!(mode, WriteMode::Append) && existing {
            (
                OpenOptions::new()
                    .append(true)
                    .open(path)
                    .with_context(|| format!("opening {}", path.display()))?,
                false,
            )
        } else {
            (
                File::create(path).with_context(|| format!("creating {}", path.display()))?,
                true,
            )
        };
        let mut writer = Self {
            out: BufWriter::new(file),
        };
        if write_header {
            writeln!(writer.out, "{HEADER}")?;
        }
        Ok(writer)
    }

    fn row(&mut self, fields: &[String]) -> Result<()> {
        for (index, field) in fields.iter().enumerate() {
            if index > 0 {
                write!(self.out, ",")?;
            }
            write!(self.out, "{}", csv_field(field))?;
        }
        writeln!(self.out)?;
        self.out.flush()?;
        Ok(())
    }
}

fn run_warm(args: &Args, writer: &mut CsvWriter) -> Result<()> {
    ensure!(args.repeats > 0, "--repeats must be at least 1");
    ensure!(!args.counts.is_empty(), "--counts must not be empty");
    let docs = load_corpus(&args.corpus)?;
    let max_count = args.counts.iter().copied().max().unwrap_or(0);
    ensure!(
        docs.len() >= max_count,
        "{} has {} documents; requested count {max_count}",
        args.corpus.display(),
        docs.len()
    );
    let name = corpus_name(args);
    for &count in &args.counts {
        ensure!(count > 0, "a document count must be at least 1");
        let texts = &docs[..count];
        for spec in strategy_specs(args) {
            let (detector, info) = build_detector(&args.backend, spec)?;
            for _ in 0..args.warmup {
                check_results(detector.analyze_each(texts))?;
            }
            let mut times = Vec::with_capacity(args.repeats);
            for _ in 0..args.repeats {
                let start = Instant::now();
                let results = detector.analyze_each(texts);
                let elapsed = start.elapsed();
                check_results(results)?;
                times.push(elapsed.as_secs_f64() * 1e3);
            }
            let (median_ms, min_ms, mean_ms) = stats(&mut times);
            let docs_per_s = count as f64 * 1e3 / median_ms;
            let row = vec![
                "warm".to_owned(),
                backend_label(args, &info),
                info.device.clone(),
                name.clone(),
                count.to_string(),
                spec.batch_label(),
                spec.concurrency_label().to_owned(),
                args.warmup.to_string(),
                args.repeats.to_string(),
                String::new(),
                format!("{median_ms:.3}"),
                format!("{min_ms:.3}"),
                format!("{mean_ms:.3}"),
                format!("{docs_per_s:.2}"),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            ];
            writer.row(&row)?;
            eprintln!(
                "warm {} {} count={count} batch={} conc={} {docs_per_s:.1} docs/s ({median_ms:.2} ms)",
                backend_label(args, &info),
                name,
                spec.batch_label(),
                spec.concurrency_label()
            );
        }
    }
    Ok(())
}

fn run_child(args: &Args) -> Result<()> {
    ensure!(
        args.counts.len() == 1,
        "child mode needs exactly one --counts value"
    );
    ensure!(
        args.batches.len() == 1,
        "child mode needs exactly one --batches value"
    );
    let count = args.counts[0];
    ensure!(count > 0, "a document count must be at least 1");
    let batch = args.batches[0];
    let concurrency = if batch == BatchArg::Auto {
        None
    } else {
        Some(
            *args
                .concurrency
                .first()
                .context("child mode needs a concurrency")?,
        )
    };
    let spec = StrategySpec { batch, concurrency };
    let docs = load_corpus(&args.corpus)?;
    ensure!(
        docs.len() >= count,
        "{} has {} documents; requested count {count}",
        args.corpus.display(),
        docs.len()
    );
    let (detector, _) = build_detector(&args.backend, spec)?;
    if args.shape_probe {
        let warm_count = 8.min(docs.len());
        let warm_spec = StrategySpec {
            batch: BatchArg::Fixed(NonZeroUsize::new(8).expect("non-zero")),
            concurrency: Some(ConcurrencyArg::Sequential),
        };
        let (warm_detector, _) = build_detector(&args.backend, warm_spec)?;
        check_results(warm_detector.analyze_each(&docs[..warm_count]))?;
    }
    let call = || -> Result<f64> {
        let start = Instant::now();
        let results = detector.analyze_each(&docs[..count]);
        let elapsed = start.elapsed();
        check_results(results)?;
        Ok(elapsed.as_secs_f64() * 1e3)
    };
    let first = call()?;
    let second = call()?;
    println!("{first:.4} {second:.4}");
    Ok(())
}

fn run_cold_like(args: &Args, writer: &mut CsvWriter, mode: Mode) -> Result<()> {
    let shape_probe = matches!(mode, Mode::Shape);
    let phase = if shape_probe { "shape" } else { "cold" };
    ensure!(args.samples > 0, "--samples must be at least 1");
    ensure!(!args.counts.is_empty(), "--counts must not be empty");
    let backend = parse_backend(&args.backend)?;
    let info = Detector::new().with_backend(backend)?.backend_info();
    let name = corpus_name(args);
    let exe = std::env::current_exe().context("resolving benchmark binary")?;
    let corpus = args
        .corpus
        .to_str()
        .context("corpus path is not valid UTF-8")?;
    for &count in &args.counts {
        ensure!(count > 0, "a document count must be at least 1");
        for spec in strategy_specs(args) {
            let mut firsts = Vec::with_capacity(args.samples);
            let mut seconds = Vec::with_capacity(args.samples);
            let mut startups = Vec::with_capacity(args.samples);
            let mut processes = Vec::with_capacity(args.samples);
            for _ in 0..args.samples {
                let start = Instant::now();
                let mut command = Command::new(&exe);
                command.args([
                    "--child",
                    "--backend",
                    info.backend.as_str(),
                    "--corpus",
                    corpus,
                    "--counts",
                    &count.to_string(),
                    "--batches",
                    &spec.batch_label(),
                    "--concurrency",
                    spec.child_concurrency(),
                    "--mode",
                    "warm",
                ]);
                if shape_probe {
                    command.arg("--shape-probe");
                }
                let output = command
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .output()
                    .context("spawning cold-start child")?;
                let process_ms = start.elapsed().as_secs_f64() * 1e3;
                ensure!(
                    output.status.success(),
                    "cold-start child failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let text = String::from_utf8(output.stdout).context("child stdout is UTF-8")?;
                let (first, second) = text
                    .trim()
                    .split_once(' ')
                    .context("child did not print two times")?;
                let first: f64 = first.parse().context("child first time")?;
                let second: f64 = second.parse().context("child second time")?;
                firsts.push(first);
                seconds.push(second);
                startups.push((first - second).max(0.0));
                processes.push(process_ms);
            }
            let (first_ms, _, _) = stats(&mut firsts);
            let (second_ms, _, _) = stats(&mut seconds);
            let (startup_ms, _, _) = stats(&mut startups);
            let (process_ms, _, _) = stats(&mut processes);
            let row = vec![
                phase.to_owned(),
                backend_label(args, &info),
                info.device.clone(),
                name.clone(),
                count.to_string(),
                spec.batch_label(),
                spec.concurrency_label().to_owned(),
                String::new(),
                String::new(),
                args.samples.to_string(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                format!("{first_ms:.3}"),
                format!("{second_ms:.3}"),
                format!("{startup_ms:.3}"),
                format!("{process_ms:.3}"),
            ];
            writer.row(&row)?;
            eprintln!(
                "{phase} {} {} count={count} batch={} conc={} first={first_ms:.1} startup={startup_ms:.1} process={process_ms:.1} ms",
                backend_label(args, &info),
                name,
                spec.batch_label(),
                spec.concurrency_label()
            );
        }
    }
    Ok(())
}

fn run_cold(args: &Args, writer: &mut CsvWriter) -> Result<()> {
    run_cold_like(args, writer, Mode::Cold)
}

fn run_shape(args: &Args, writer: &mut CsvWriter) -> Result<()> {
    run_cold_like(args, writer, Mode::Shape)
}

fn main() -> Result<()> {
    let mut argv: Vec<String> = std::env::args().collect();
    let bench_mode = argv.iter().any(|arg| arg == "--bench");
    if !bench_mode {
        eprintln!(
            "bench_matrix: run with `cargo bench -p is-it-slop --bench matrix -- <args>` or `just inference::bench-matrix`"
        );
        return Ok(());
    }
    argv.retain(|arg| arg != "--bench");
    let args = Args::parse_from(argv);
    if args.child {
        return run_child(&args);
    }
    let out = args
        .out
        .as_deref()
        .context("--out is required outside child mode")?;
    let out = resolve_path(out);
    let mode = if args.append {
        WriteMode::Append
    } else {
        WriteMode::Truncate
    };
    let mut writer = CsvWriter::open(&out, mode)?;
    match args.mode {
        Mode::Warm => run_warm(&args, &mut writer),
        Mode::Cold => run_cold(&args, &mut writer),
        Mode::Shape => run_shape(&args, &mut writer),
    }
}
