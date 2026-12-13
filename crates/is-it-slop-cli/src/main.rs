//! Command line interface for is-it-slop

use std::process::ExitCode;

use clap::Parser;
use is_it_slop_cli::{self as cli, Cli, Commands, SelfCommand};
use tracing_subscriber::{
    filter::{LevelFilter, Targets},
    prelude::*,
};

fn main() -> ExitCode {
    // Warnings from is-it-slop itself (a GPU that fails and falls back to the CPU) go to stderr;
    // the GPU runtime's own retry chatter stays off.
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .without_time()
                .with_target(false),
        )
        .with(Targets::new().with_target("is_it_slop", LevelFilter::WARN))
        .init();
    let cli = Cli::parse();

    if let Some(command) = cli.command {
        return match command {
            Commands::Self_(namespace) => match namespace.command {
                SelfCommand::Update { allow_downgrade } => handle_self_update(allow_downgrade),
            },
        };
    }

    ExitCode::from(cli::execute(&cli))
}

/// Handle the self update command based on feature flags
#[cfg(feature = "self-update")]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the CLI's --allow-downgrade flag maps directly onto this switch"
)]
fn handle_self_update(allow_downgrade: bool) -> ExitCode {
    cli::self_update::run_update(allow_downgrade)
}

/// Handle the self update command for package manager installations
#[cfg(not(feature = "self-update"))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the CLI's --allow-downgrade flag maps directly onto this switch"
)]
fn handle_self_update(_allow_downgrade: bool) -> ExitCode {
    use cli::install_source::InstallSource;

    const BASE_MESSAGE: &str =
        "is-it-slop was installed through a package manager and cannot update itself.";

    if let Some(source) = InstallSource::detect() {
        eprintln!("{BASE_MESSAGE}\n");
        eprintln!("You installed is-it-slop using {}.", source.description());
        eprintln!("To update, run: {}", source.update_instructions());
    } else {
        eprintln!("{BASE_MESSAGE}");
        eprintln!("Please use your package manager to update is-it-slop.");
    }

    ExitCode::FAILURE
}
