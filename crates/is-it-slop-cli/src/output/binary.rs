//! `1` for AI and `0` for Human, one per line. The run classifies at a binary threshold, so no
//! other verdict reaches this sink.

use std::io::{self, Write};

use is_it_slop::{Analysis, Classification};

use super::{Sink, SinkOptions, prefix, report_error};
use crate::input::DocumentId;

pub(crate) struct Binary {
    labelled: bool,
}

impl Binary {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            labelled: options.labelled,
        }
    }
}

impl Sink for Binary {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        let bit = match analysis.classification() {
            Classification::Ai => 1,
            Classification::Human => 0,
            other => unreachable!("binary output runs with a threshold, so never {other}"),
        };
        writeln!(out, "{}{bit}", prefix(self.labelled, id))
    }

    fn emit_error(
        &mut self,
        _out: &mut dyn Write,
        id: &DocumentId,
        error: &anyhow::Error,
    ) -> io::Result<()> {
        report_error(self.labelled, id, error);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{super::tests::*, *};

    #[test]
    fn ai_is_one_and_human_is_zero() {
        let text = render(
            &mut Binary::new(SinkOptions::default()),
            &[(file_id(1), Ok(ai())), (file_id(2), Ok(human()))],
        );
        assert_eq!(text, "1\n0\n");
    }
}
