//! Command line interface for is-it-slop

use std::process::ExitCode;

use clap::Parser;
use is_it_slop_cli::{self as cli, Cli, install_source::InstallSource};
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

    ExitCode::from(cli::dispatch(&cli, InstallSource::detect))
}
