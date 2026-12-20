//! `--stats`: what a run did and how fast, as one `key=value` line on stderr so stdout stays the
//! results.

use std::{fmt, time::Duration};

use is_it_slop::Backend;

use crate::output::RunSummary;

/// One finished run, as `--stats` reports it.
pub(crate) struct RunStats {
    pub summary: RunSummary,
    /// Time from the first document read to the last result written; excludes loading the model.
    pub elapsed: Duration,
    pub backend: Backend,
    /// Inference worker threads.
    pub threads: usize,
}

impl fmt::Display for RunStats {
    #[expect(
        clippy::cast_precision_loss,
        reason = "document and token counts stay far below 2^52"
    )]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            summary,
            elapsed,
            backend,
            threads,
        } = self;
        let documents = summary.documents();
        let seconds = elapsed.as_secs_f64();
        // A run too fast to time has no meaningful rate.
        let rate = |count: usize| {
            if seconds > 0.0 {
                count as f64 / seconds
            } else {
                0.0
            }
        };
        write!(
            f,
            "stats: documents={documents} scored={} failed={} tokens={} seconds={seconds:.3} \
             docs_per_second={:.1} tokens_per_second={:.0} backend={} threads={threads}",
            documents - summary.errors,
            summary.errors,
            summary.tokens,
            rate(documents),
            rate(summary.tokens),
            backend.as_str(),
        )
    }
}

#[cfg(test)]
mod tests {
    use is_it_slop::Classification;

    use super::*;

    #[test]
    fn reports_counts_time_and_rates() {
        let mut summary = RunSummary::default();
        summary.record_classification(Classification::Ai, 300);
        summary.record_classification(Classification::Human, 100);
        summary.record_error();
        let stats = RunStats {
            summary,
            elapsed: Duration::from_secs(2),
            backend: Backend::Flex,
            threads: 4,
        };
        assert_eq!(
            stats.to_string(),
            "stats: documents=3 scored=2 failed=1 tokens=400 seconds=2.000 docs_per_second=1.5 \
             tokens_per_second=200 backend=flex threads=4"
        );
    }

    #[test]
    fn an_instant_run_has_zero_rates() {
        let stats = RunStats {
            summary: RunSummary::default(),
            elapsed: Duration::ZERO,
            backend: Backend::Flex,
            threads: 1,
        };
        assert!(
            stats
                .to_string()
                .contains("docs_per_second=0.0 tokens_per_second=0 ")
        );
    }
}
