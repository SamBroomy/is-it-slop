//! Why a command did not run to completion, and the exit code each reason gives.

use std::io;

use crate::output::ExitPolicy;

#[derive(Debug, thiserror::Error)]
pub(crate) enum Failure {
    /// The command line or its environment is invalid; printed the way clap prints its own.
    #[error(transparent)]
    Usage(#[from] clap::Error),
    /// Writing results to stdout failed.
    #[error("writing results: {0}")]
    Output(#[from] io::Error),
    /// Setting up the run, or reading its input, failed.
    #[error(transparent)]
    Run(#[from] anyhow::Error),
}

impl Failure {
    /// Print the failure to stderr and return the process exit code under `exit`.
    pub(crate) fn report(&self, exit: ExitPolicy) -> u8 {
        match self {
            Self::Usage(error) => {
                let _ = error.print();
                u8::try_from(error.exit_code()).unwrap_or(2)
            }
            // A consumer such as `head` closed the pipe: it got what it asked for.
            Self::Output(error) if error.kind() == io::ErrorKind::BrokenPipe => 0,
            Self::Output(_) | Self::Run(_) => {
                eprintln!("Error: {self:#}");
                exit.setup_error_code()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;

    use super::*;

    #[test]
    fn each_failure_has_its_exit_code() {
        let usage = Failure::Usage(crate::config::usage(ErrorKind::InvalidValue, "bad"));
        let closed = Failure::Output(io::ErrorKind::BrokenPipe.into());
        let output = Failure::Output(io::ErrorKind::StorageFull.into());
        let run = Failure::Run(anyhow::anyhow!("reader failed"));
        for exit in [ExitPolicy::Standard, ExitPolicy::Classification] {
            assert_eq!(usage.report(exit), 2);
            assert_eq!(closed.report(exit), 0);
        }
        for failure in [output, run] {
            assert_eq!(failure.report(ExitPolicy::Standard), 1);
            assert_eq!(failure.report(ExitPolicy::Classification), 2);
        }
    }
}
