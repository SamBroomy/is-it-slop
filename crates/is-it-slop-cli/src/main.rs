//! Command line interface for is-it-slop

use std::process::ExitCode;

use clap::Parser;
use is_it_slop_cli::{self as cli, Cli, InstallSource};

fn main() -> ExitCode {
    cli::init_logging();
    let cli = Cli::parse();

    ExitCode::from(cli::dispatch(&cli, InstallSource::detect))
}
