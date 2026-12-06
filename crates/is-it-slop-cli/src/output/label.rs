//! `Human` or `AI`, one per line.

use std::io::{self, Write};

use is_it_slop::Analysis;

use super::{Sink, SinkOptions, prefix, report_error};
use crate::input::DocumentId;

pub(crate) struct Label {
    labelled: bool,
}

impl Label {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            labelled: options.labelled,
        }
    }
}

impl Sink for Label {
    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        writeln!(
            out,
            "{}{}",
            prefix(self.labelled, id),
            analysis.classification()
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
    fn one_label_per_line_with_id_only_when_labelled() {
        let options = SinkOptions {
            labelled: true,
            color: false,
            detail: Detail::Normal,
            chunks: false,
            spans: false,
        };
        let text = render(
            &mut Label::new(options),
            &[
                (file_id(1), Ok(ai())),
                (file_id(2), Err(failed())),
                (file_id(3), Ok(human())),
            ],
        );
        assert_eq!(text, "texts.txt:1: AI\ntexts.txt:3: Human\n");

        let text = render(
            &mut Label::new(SinkOptions {
                labelled: false,
                ..options
            }),
            &[(DocumentId::Whole(Source::Argument), Ok(human()))],
        );
        assert_eq!(text, "Human\n");
    }
}
