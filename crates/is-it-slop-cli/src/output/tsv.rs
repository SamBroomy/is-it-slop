//! Tab-separated `id`, `classification`, `basis`, `strength` and `ai_probability` under a header
//! row, always the same columns so consumers can rely on the shape whether or not the run had
//! several documents. Values use the machine names the JSON rows use (`ai`, not `AI`).

use std::io::{self, Write};

use is_it_slop::Analysis;

use super::{Sink, report_error};
use crate::input::DocumentId;

const HEADER: &str = "id\tclassification\tbasis\tstrength\tai_probability";

pub(crate) struct Tsv;

/// Escape the characters that would break a TSV field, the way PostgreSQL's text format does.
fn field(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

impl Sink for Tsv {
    fn begin(&mut self, out: &mut dyn Write) -> io::Result<()> {
        writeln!(out, "{HEADER}")
    }

    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{:.4}",
            field(&id.to_string()),
            analysis.classification().as_str(),
            analysis.basis().as_str(),
            analysis.strength().as_str(),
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
    use crate::input::Source;

    #[test]
    fn header_then_one_row_per_document_with_errors_off_stdout() {
        let text = render(
            &mut Tsv,
            &[(file_id(1), Ok(ai())), (file_id(2), Err(failed()))],
        );
        assert_eq!(
            text,
            format!(
                "{HEADER}\ntexts.txt:1\tai\tthreshold\tclose\t{:.4}\n",
                ai().ai_probability()
            )
        );
    }

    #[test]
    fn ids_with_tabs_or_newlines_stay_in_one_field() {
        let id = DocumentId::Record {
            source: Source::Stdin,
            index: 1,
            id: Some(serde_json::json!("a\tb\nc\\d")),
        };
        let text = render(&mut Tsv, &[(id, Ok(ai()))]);
        let row = text.lines().nth(1).unwrap();
        assert!(row.starts_with("a\\tb\\nc\\\\d\t"), "{row}");
        assert_eq!(row.split('\t').count(), HEADER.split('\t').count(), "{row}");
    }
}
