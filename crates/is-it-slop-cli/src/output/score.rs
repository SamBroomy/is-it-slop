//! The AI probability, one per line.

use std::io::{self, Write};

use is_it_slop::Analysis;

use super::{Sink, SinkOptions, prefix, report_error};
use crate::input::DocumentId;

pub(crate) struct Score {
    labelled: bool,
}

impl Score {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            labelled: options.labelled,
        }
    }
}

impl Sink for Score {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        writeln!(
            out,
            "{}{:.4}",
            prefix(self.labelled, id),
            analysis.ai_probability()
        )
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
    use crate::{input::Source, output::Detail};

    #[test]
    fn four_decimal_scores() {
        let options = SinkOptions {
            labelled: false,
            color: false,
            detail: Detail::Normal,
            chunks: false,
            spans: false,
        };
        let text = render(
            &mut Score::new(options),
            &[(DocumentId::Whole(Source::Argument), Ok(ai()))],
        );
        assert_eq!(text, format!("{:.4}\n", ai().ai_probability()));

        let text = render(
            &mut Score::new(SinkOptions {
                labelled: true,
                ..options
            }),
            &[(file_id(4), Ok(human()))],
        );
        assert_eq!(
            text,
            format!("texts.txt:4: {:.4}\n", human().ai_probability())
        );
    }
}
