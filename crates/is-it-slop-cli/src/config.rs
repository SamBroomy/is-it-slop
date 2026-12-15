//! The run a command line asks for, validated once.
//!
//! A run is a pipeline of four independent stages: [`Input`] → [`Classify`] → [`Render`] →
//! [`ExitPolicy`]. Stages combine freely; only [`Render`] has rules of its own, and each of its
//! variants carries exactly the options that format accepts. [`Config::from_cli`] is the one
//! place a command line is checked: a [`Config`] that exists is a run that makes sense.

use std::{ffi::OsStr, num::NonZeroUsize};

use clap::{CommandFactory, ValueEnum, error::ErrorKind};
use is_it_slop::{Backend, CpuFallback, Detector, Threshold, WarmupPolicy};

use crate::{
    Cli,
    input::Input,
    output::{ColorChoice, Detail, ExitPolicy, OutputFormat, SinkOptions},
};

/// The `--backend` value on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum BackendChoice {
    /// First available accelerator, else Flex
    #[default]
    Auto,
    /// Pure-Rust CPU
    Flex,
    /// NVIDIA CUDA
    Cuda,
    /// AMD `ROCm`
    Rocm,
    /// Apple Metal
    Metal,
    /// wgpu automatic graphics API
    Wgpu,
    /// wgpu pinned to Vulkan (experimental)
    Vulkan,
}

impl From<BackendChoice> for Backend {
    fn from(choice: BackendChoice) -> Self {
        match choice {
            BackendChoice::Auto => Self::Auto,
            BackendChoice::Flex => Self::Flex,
            BackendChoice::Cuda => Self::Cuda,
            BackendChoice::Rocm => Self::Rocm,
            BackendChoice::Metal => Self::Metal,
            BackendChoice::Wgpu => Self::Wgpu,
            BackendChoice::Vulkan => Self::Vulkan,
        }
    }
}

impl std::fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(Backend::from(*self).name())
    }
}

/// What the process sees around it; read once, and passed in so tests can vary it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Environment {
    /// Running inside a coding-agent harness, so the default format is `agent`.
    pub agent_harness: bool,
    /// Stdin is a terminal, so with no other input there is nothing to read.
    pub stdin_is_terminal: bool,
    /// Stdout can show colour (`--color auto`).
    pub stdout_supports_color: bool,
}

impl Environment {
    /// Read the real environment.
    #[must_use]
    pub fn detect() -> Self {
        use std::io::IsTerminal;
        Self {
            agent_harness: crate::agent::is_agent_env(),
            stdin_is_terminal: std::io::stdin().is_terminal(),
            stdout_supports_color: supports_color::on(supports_color::Stream::Stdout).is_some(),
        }
    }

    /// Whether to colour output under `choice`.
    #[must_use]
    pub const fn colors(self, choice: ColorChoice) -> bool {
        match choice {
            ColorChoice::Auto => self.stdout_supports_color,
            ColorChoice::Always => true,
            ColorChoice::Never => false,
        }
    }
}

/// How each document's verdict is decided.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Classify {
    /// The calibrated four-way verdict: Human, AI, Mixed or Uncertain.
    FourWay,
    /// AI at or above the threshold, Human below.
    Binary(Threshold),
}

/// What the pretty and agent formats show for each document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    /// How much to show: `--quiet`, the default, or `--verbose`.
    pub detail: Detail,
    /// List every chunk with its score and text (`--chunks`).
    pub chunks: bool,
    /// Mark the text that reads as AI, AI-assisted or human (`--spans`).
    pub spans: bool,
}

impl Classify {
    /// A detector that decides verdicts this way on `backend` with `cpu_fallback`.
    #[must_use]
    pub fn detector(
        self,
        backend: Backend,
        cpu_fallback: CpuFallback,
        warmup: WarmupPolicy,
    ) -> Detector {
        let detector = Detector::new()
            .with_backend(backend)
            .with_cpu_fallback(cpu_fallback)
            .with_warmup_policy(warmup);
        match self {
            Self::FourWay => detector,
            Self::Binary(threshold) => detector.with_threshold(threshold),
        }
    }
}

/// The output format, with the options that format accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Render {
    /// Rich terminal output for people.
    Pretty {
        /// What to show.
        view: View,
        /// Whether to colour it.
        color: bool,
    },
    /// Dense, ANSI-free text for coding agents.
    Agent(View),
    /// One JSON array of result objects.
    Json {
        /// Include each document's marked spans.
        spans: bool,
    },
    /// One JSON result object per line.
    Jsonl {
        /// Include each document's marked spans.
        spans: bool,
    },
    /// Tab-separated rows with a header.
    Tsv,
    /// The verdict, one per line.
    Label,
    /// The AI probability, one per line.
    Score,
    /// `1` for AI and `0` for Human, one per line.
    Binary,
}

impl Render {
    /// The sink settings for this format over `input`.
    #[must_use]
    pub fn sink_options(self, input: &Input) -> (OutputFormat, SinkOptions) {
        let plain = SinkOptions {
            labelled: input.is_multi(),
            color: false,
            detail: Detail::Normal,
            chunks: false,
            spans: false,
        };
        match self {
            Self::Pretty { view, color } => (
                OutputFormat::Pretty,
                SinkOptions {
                    color,
                    detail: view.detail,
                    chunks: view.chunks,
                    spans: view.spans,
                    ..plain
                },
            ),
            Self::Agent(view) => (
                OutputFormat::Agent,
                SinkOptions {
                    detail: view.detail,
                    chunks: view.chunks,
                    spans: view.spans,
                    ..plain
                },
            ),
            Self::Json { spans } => (OutputFormat::Json, SinkOptions { spans, ..plain }),
            Self::Jsonl { spans } => (OutputFormat::Jsonl, SinkOptions { spans, ..plain }),
            Self::Tsv => (OutputFormat::Tsv, plain),
            Self::Label => (OutputFormat::Label, plain),
            Self::Score => (OutputFormat::Score, plain),
            Self::Binary => (OutputFormat::Binary, plain),
        }
    }
}

/// A validated run.
#[derive(Debug)]
pub struct Config {
    /// The documents to score; `None` when nothing was given and stdin is a terminal.
    pub input: Option<Input>,
    /// How each verdict is decided.
    pub classify: Classify,
    /// How results are written.
    pub render: Render,
    /// What the exit code reports.
    pub exit: ExitPolicy,
    /// Documents buffered before each inference pass.
    pub batch_size: NonZeroUsize,
    /// Inference backend to use.
    pub backend: Backend,
    /// Whether a runtime accelerator failure falls back to Flex.
    pub cpu_fallback: CpuFallback,
    /// How the accelerator behaves while it is being prepared.
    pub warmup: WarmupPolicy,
    /// Inference worker threads; `None` sizes them for the backend.
    pub threads: Option<NonZeroUsize>,
    /// Input reader threads; `None` sizes them for the input.
    pub readers: Option<NonZeroUsize>,
}

/// The threshold `-o binary` uses when `--threshold` is not given: where the calibrated
/// probability starts to lean AI.
const BINARY_DEFAULT_THRESHOLD: f32 = 0.5;

impl Config {
    /// Check the command line and resolve it against the environment.
    ///
    /// # Errors
    ///
    /// Returns a usage error, formatted like clap's own, when options contradict each other or
    /// do not apply to the chosen format.
    pub fn from_cli(cli: &Cli, env: Environment) -> Result<Self, clap::Error> {
        let input = Input::from_cli(cli)
            .or_else(|| (!env.stdin_is_terminal).then(|| Input::stdin(cli.input)));
        if input.as_ref().is_some_and(|i| i.stdin_reads() > 1) {
            return Err(usage(
                ErrorKind::ArgumentConflict,
                "stdin (\"-\") can only be read once",
            ));
        }

        let format = cli.output.unwrap_or(match (cli.agent, cli.no_agent) {
            (true, _) => OutputFormat::Agent,
            (_, true) => OutputFormat::Pretty,
            _ if env.agent_harness => OutputFormat::Agent,
            _ => OutputFormat::Pretty,
        });
        let render = Self::render(cli, format, env)?;

        let classify = match (cli.threshold, render) {
            (Some(threshold), _) => Classify::Binary(threshold),
            (None, Render::Binary) => Classify::Binary(Threshold::new(BINARY_DEFAULT_THRESHOLD)),
            (None, _) => Classify::FourWay,
        };

        let backend = Backend::from(cli.backend);
        if let Some(message) = crate::backend_unavailable(backend) {
            return Err(usage(ErrorKind::InvalidValue, &message));
        }
        let cpu_fallback = resolve_cpu_fallback(
            cli.no_cpu_fallback.then_some(CpuFallback::Disabled),
            std::env::var_os("IS_IT_SLOP_CPU_FALLBACK").as_deref(),
        )?;
        let warmup = resolve_warmup(
            cli.wait_for_device,
            std::env::var_os("IS_IT_SLOP_WARMUP").as_deref(),
        )?;
        if let Some(threads) = cli.threads
            && threads.get() > 256
        {
            return Err(usage(
                ErrorKind::InvalidValue,
                "--threads must be between 1 and 256",
            ));
        }
        if let Some(readers) = cli.readers
            && readers.get() > 256
        {
            return Err(usage(
                ErrorKind::InvalidValue,
                "--readers must be between 1 and 256",
            ));
        }

        Ok(Self {
            input,
            classify,
            render,
            exit: if cli.exit_status {
                ExitPolicy::Classification
            } else {
                ExitPolicy::Standard
            },
            batch_size: cli.batch_size,
            backend,
            cpu_fallback,
            warmup,
            threads: cli.threads,
            readers: cli.readers,
        })
    }

    fn render(cli: &Cli, format: OutputFormat, env: Environment) -> Result<Render, clap::Error> {
        let detail_options = cli.detail;
        let detail = detail_options.detail();
        let chunks = detail_options.chunks;
        let spans = cli.spans;
        let name = format.name();
        if let Some(flag) = detail_options.first_given()
            && !matches!(format, OutputFormat::Pretty | OutputFormat::Agent)
        {
            return Err(usage(
                ErrorKind::ArgumentConflict,
                &format!("{flag} applies to --output pretty and agent, not {name}"),
            ));
        }
        if spans && detail == Detail::Quiet {
            return Err(usage(
                ErrorKind::ArgumentConflict,
                "--spans cannot be combined with --quiet",
            ));
        }
        let no_spans = |render| {
            if spans {
                Err(usage(
                    ErrorKind::ArgumentConflict,
                    &format!(
                        "--spans applies to --output pretty, agent, json and jsonl, not {name}"
                    ),
                ))
            } else {
                Ok(render)
            }
        };
        let view = View {
            detail,
            chunks,
            spans,
        };
        match format {
            OutputFormat::Pretty => Ok(Render::Pretty {
                view,
                color: env.colors(cli.color),
            }),
            OutputFormat::Agent => Ok(Render::Agent(view)),
            OutputFormat::Json => Ok(Render::Json { spans }),
            OutputFormat::Jsonl => Ok(Render::Jsonl { spans }),
            OutputFormat::Tsv => no_spans(Render::Tsv),
            OutputFormat::Label => no_spans(Render::Label),
            OutputFormat::Score => no_spans(Render::Score),
            OutputFormat::Binary => no_spans(Render::Binary),
        }
    }
}

fn usage(kind: ErrorKind, message: &str) -> clap::Error {
    Cli::command().error(kind, message)
}

/// Resolve the fallback choice: `--no-cpu-fallback` wins, else `IS_IT_SLOP_CPU_FALLBACK`
/// accepts `0`/`false`/`off`/`no` or `1`/`true`/`on`/`yes`, else fallback is enabled.
fn resolve_cpu_fallback(
    flag: Option<CpuFallback>,
    env_value: Option<&OsStr>,
) -> Result<CpuFallback, clap::Error> {
    if let Some(choice) = flag {
        return Ok(choice);
    }
    let Some(value) = env_value else {
        return Ok(CpuFallback::Enabled);
    };
    let Some(value) = value.to_str() else {
        return Err(usage(
            ErrorKind::InvalidValue,
            "IS_IT_SLOP_CPU_FALLBACK must be 0/false or 1/true",
        ));
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(CpuFallback::Enabled),
        "0" | "false" | "no" | "off" => Ok(CpuFallback::Disabled),
        _ => Err(usage(
            ErrorKind::InvalidValue,
            &format!("IS_IT_SLOP_CPU_FALLBACK must be 0/false or 1/true, got `{value}`"),
        )),
    }
}

/// Resolve the accelerator warm-up policy: `--wait-for-device` wins, else
/// `IS_IT_SLOP_WARMUP` accepts `allow-cpu` or `wait`, else Flex may serve calls while warming.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "private helper; the CLI flag wins over the environment value"
)]
fn resolve_warmup(flag: bool, env_value: Option<&OsStr>) -> Result<WarmupPolicy, clap::Error> {
    if flag {
        return Ok(WarmupPolicy::WaitForDevice);
    }
    let Some(value) = env_value else {
        return Ok(WarmupPolicy::AllowCpu);
    };
    let Some(value) = value.to_str() else {
        return Err(usage(
            ErrorKind::InvalidValue,
            "IS_IT_SLOP_WARMUP must be allow-cpu or wait",
        ));
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "allow-cpu" | "allow_cpu" | "cpu" => Ok(WarmupPolicy::AllowCpu),
        "wait" | "wait-for-device" | "device" => Ok(WarmupPolicy::WaitForDevice),
        _ => Err(usage(
            ErrorKind::InvalidValue,
            &format!("IS_IT_SLOP_WARMUP must be allow-cpu or wait, got `{value}`"),
        )),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use clap::{Parser, ValueEnum};

    use super::*;

    const FORMATS: [Option<&str>; 9] = [
        None,
        Some("pretty"),
        Some("agent"),
        Some("json"),
        Some("jsonl"),
        Some("tsv"),
        Some("label"),
        Some("score"),
        Some("binary"),
    ];

    /// Every combination of the options that interact, in every environment, as argv (without
    /// the input) and the environment to resolve it in.
    pub(crate) fn every_command_line() -> Vec<(Vec<String>, Environment)> {
        let mut all = Vec::new();
        for format in FORMATS {
            for mode in [None, Some("--agent"), Some("--no-agent")] {
                for detail in [None, Some("--verbose"), Some("--quiet")] {
                    for flags in 0..16_u8 {
                        let mut argv = vec!["is-it-slop".to_owned()];
                        if let Some(format) = format {
                            argv.extend(["-o".to_owned(), format.to_owned()]);
                        }
                        argv.extend(mode.map(str::to_owned));
                        argv.extend(detail.map(str::to_owned));
                        if flags & 1 != 0 {
                            argv.push("--chunks".to_owned());
                        }
                        if flags & 2 != 0 {
                            argv.push("--spans".to_owned());
                        }
                        if flags & 4 != 0 {
                            argv.extend(["-t".to_owned(), "0.7".to_owned()]);
                        }
                        if flags & 8 != 0 {
                            argv.push("-e".to_owned());
                        }
                        for agent_harness in [false, true] {
                            let env = Environment {
                                agent_harness,
                                stdin_is_terminal: true,
                                stdout_supports_color: false,
                            };
                            all.push((argv.clone(), env));
                        }
                    }
                }
            }
        }
        all
    }

    /// The rules written out plainly: `Err` for a command line that must be rejected, else the
    /// render, classification and exit policy it must produce.
    fn expected(argv: &[String], env: Environment) -> Result<(Render, Classify, ExitPolicy), ()> {
        let has = |flag: &str| argv.iter().any(|a| a == flag);
        let output = argv
            .iter()
            .position(|a| a == "-o")
            .map(|i| argv[i + 1].as_str());
        let (verbose, quiet, chunks, spans) = (
            has("--verbose"),
            has("--quiet"),
            has("--chunks"),
            has("--spans"),
        );
        let contradicts = (output.is_some() && (has("--agent") || has("--no-agent")))
            || (verbose && quiet)
            || (quiet && chunks)
            || (spans && quiet);
        if contradicts {
            return Err(());
        }
        let agent = has("--agent") || (env.agent_harness && !has("--no-agent"));
        let format = output.unwrap_or(if agent { "agent" } else { "pretty" });
        if (verbose || quiet || chunks) && !matches!(format, "pretty" | "agent") {
            return Err(());
        }
        if spans && !matches!(format, "pretty" | "agent" | "json" | "jsonl") {
            return Err(());
        }
        let detail = if verbose {
            Detail::Verbose
        } else if quiet {
            Detail::Quiet
        } else {
            Detail::Normal
        };
        let view = View {
            detail,
            chunks,
            spans,
        };
        let render = match format {
            "pretty" => Render::Pretty { view, color: false },
            "agent" => Render::Agent(view),
            "json" => Render::Json { spans },
            "jsonl" => Render::Jsonl { spans },
            "tsv" => Render::Tsv,
            "label" => Render::Label,
            "score" => Render::Score,
            "binary" => Render::Binary,
            // Fails the comparison, since clap accepted it.
            _ => return Err(()),
        };
        let classify = if has("-t") {
            Classify::Binary(Threshold::new(0.7))
        } else if render == Render::Binary {
            Classify::Binary(Threshold::new(0.5))
        } else {
            Classify::FourWay
        };
        let exit = if has("-e") {
            ExitPolicy::Classification
        } else {
            ExitPolicy::Standard
        };
        Ok((render, classify, exit))
    }

    #[test]
    fn the_grid_covers_every_format() {
        let mut names: Vec<String> = OutputFormat::value_variants()
            .iter()
            .map(|f| f.name())
            .collect();
        let mut grid: Vec<&str> = FORMATS.iter().flatten().copied().collect();
        names.sort();
        grid.sort_unstable();
        assert_eq!(grid, names);
    }

    #[test]
    fn every_command_line_is_accepted_or_rejected_by_the_rules() {
        for (mut argv, env) in every_command_line() {
            argv.push("some text".to_owned());
            let actual = Cli::try_parse_from(&argv)
                .map_err(drop)
                .and_then(|cli| Config::from_cli(&cli, env).map_err(drop))
                .map(|config| (config.render, config.classify, config.exit));
            assert_eq!(actual, expected(&argv, env), "{argv:?} in {env:?}");
        }
    }

    #[test]
    fn stdin_can_only_be_read_once() {
        let env = Environment {
            agent_harness: false,
            stdin_is_terminal: false,
            stdout_supports_color: false,
        };
        let cli = Cli::try_parse_from(["is-it-slop", "-f", "-", "-f", "-"]).unwrap();
        let error = Config::from_cli(&cli, env).unwrap_err();
        assert!(error.to_string().contains("only be read once"), "{error}");
    }

    #[test]
    fn nothing_to_read_at_a_terminal_means_no_input() {
        let env = Environment {
            agent_harness: false,
            stdin_is_terminal: true,
            stdout_supports_color: true,
        };
        let cli = Cli::try_parse_from(["is-it-slop"]).unwrap();
        let config = Config::from_cli(&cli, env).unwrap();
        assert!(config.input.is_none());
        assert!(matches!(config.render, Render::Pretty { color: true, .. }));
    }

    #[test]
    fn backend_defaults_to_auto_and_accepts_flex() {
        let env = Environment {
            agent_harness: false,
            stdin_is_terminal: true,
            stdout_supports_color: false,
        };
        let cli = Cli::try_parse_from(["is-it-slop", "hello"]).unwrap();
        let config = Config::from_cli(&cli, env).unwrap();
        assert_eq!(config.backend, Backend::Auto);

        let cli = Cli::try_parse_from(["is-it-slop", "--backend", "flex", "hello"]).unwrap();
        let config = Config::from_cli(&cli, env).unwrap();
        assert_eq!(config.backend, Backend::Flex);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn unavailable_backend_is_a_usage_error() {
        let env = Environment {
            agent_harness: false,
            stdin_is_terminal: true,
            stdout_supports_color: false,
        };
        let cli = Cli::try_parse_from(["is-it-slop", "--backend", "cuda", "hello"]).unwrap();
        let error = Config::from_cli(&cli, env).unwrap_err();
        assert!(error.to_string().contains("backend `cuda` is unavailable"));
    }

    #[test]
    fn warmup_defaults_allow_cpu_and_flag_or_env_selects_wait() {
        assert_eq!(resolve_warmup(false, None).unwrap(), WarmupPolicy::AllowCpu);
        for allow in ["allow-cpu", "ALLOW_CPU", "cpu", " allow-cpu "] {
            assert_eq!(
                resolve_warmup(false, Some(OsStr::new(allow))).unwrap(),
                WarmupPolicy::AllowCpu,
                "{allow:?}"
            );
        }
        for wait in ["wait", "wait-for-device", "DEVICE"] {
            assert_eq!(
                resolve_warmup(false, Some(OsStr::new(wait))).unwrap(),
                WarmupPolicy::WaitForDevice,
                "{wait:?}"
            );
        }
        assert_eq!(
            resolve_warmup(true, Some(OsStr::new("allow-cpu"))).unwrap(),
            WarmupPolicy::WaitForDevice
        );
        assert!(resolve_warmup(false, Some(OsStr::new("sometimes"))).is_err());
    }

    #[test]
    fn threads_and_readers_parse_and_validate_bounds() {
        let env = Environment {
            agent_harness: false,
            stdin_is_terminal: true,
            stdout_supports_color: false,
        };
        let cli = Cli::try_parse_from(["is-it-slop", "--threads", "3", "--readers", "2", "hello"])
            .unwrap();
        let config = Config::from_cli(&cli, env).unwrap();
        assert_eq!(config.threads.map(NonZeroUsize::get), Some(3));
        assert_eq!(config.readers.map(NonZeroUsize::get), Some(2));
        for argv in [
            ["is-it-slop", "--threads", "257", "hello"],
            ["is-it-slop", "--readers", "257", "hello"],
        ] {
            let cli = Cli::try_parse_from(argv).unwrap();
            assert!(Config::from_cli(&cli, env).is_err(), "{argv:?}");
        }
        assert!(Cli::try_parse_from(["is-it-slop", "--threads", "0", "hello"]).is_err());
        assert!(Cli::try_parse_from(["is-it-slop", "--readers", "0", "hello"]).is_err());
    }

    #[test]
    fn cpu_fallback_defaults_enabled_and_flag_disables_it() {
        let env = Environment {
            agent_harness: false,
            stdin_is_terminal: true,
            stdout_supports_color: false,
        };
        let cli = Cli::try_parse_from(["is-it-slop", "hello"]).unwrap();
        let config = Config::from_cli(&cli, env).unwrap();
        assert_eq!(config.cpu_fallback, CpuFallback::Enabled);

        let cli = Cli::try_parse_from(["is-it-slop", "--no-cpu-fallback", "hello"]).unwrap();
        let config = Config::from_cli(&cli, env).unwrap();
        assert_eq!(config.cpu_fallback, CpuFallback::Disabled);
    }

    #[test]
    fn cpu_fallback_env_values_parse_and_flag_wins() {
        assert_eq!(
            resolve_cpu_fallback(None, None).unwrap(),
            CpuFallback::Enabled
        );
        for enabled in ["1", "true", "TRUE", "yes", "on", " 1 "] {
            assert_eq!(
                resolve_cpu_fallback(None, Some(OsStr::new(enabled))).unwrap(),
                CpuFallback::Enabled,
                "{enabled:?}"
            );
        }
        for disabled in ["0", "false", "NO", "off", " 0 "] {
            assert_eq!(
                resolve_cpu_fallback(None, Some(OsStr::new(disabled))).unwrap(),
                CpuFallback::Disabled,
                "{disabled:?}"
            );
        }
        assert_eq!(
            resolve_cpu_fallback(Some(CpuFallback::Disabled), Some(OsStr::new("1"))).unwrap(),
            CpuFallback::Disabled
        );
        assert!(resolve_cpu_fallback(None, Some(OsStr::new("maybe"))).is_err());
    }
}
