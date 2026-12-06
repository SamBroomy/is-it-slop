//! Tab-separated `id`, label and AI probability, always three columns so consumers can rely on
//! the shape whether or not the run had several documents.

use std::io::{self, Write};

use is_it_slop::Analysis;

use super::{Sink, report_error};
use crate::input::DocumentId;

pub(crate) struct Tsv;

impl Sink for Tsv {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        writeln!(
            out,
            "{id}\t{}\t{:.4}",
            analysis.classification(),
            analysis.ai_probability()
        )
    }

    fn emit_error(
        &mut self,
        _out: &mut dyn Write,
        id: &DocumentId,
        error: &anyhow::Error,
    ) -> io::Result<()> {
        report_error(true, id, error);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{super::tests::*, *};

    #[test]
    fn three_columns_and_errors_off_stdout() {
        let text = render(
            &mut Tsv,
            &[(file_id(1), Ok(ai())), (file_id(2), Err(failed()))],
        );
        assert_eq!(
            text,
            format!("texts.txt:1\tAI\t{:.4}\n", ai().ai_probability())
        );
    }
}
