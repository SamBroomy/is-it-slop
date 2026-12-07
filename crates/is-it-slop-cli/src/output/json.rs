//! One JSON array of result objects, written incrementally so it needs no buffering.

use std::io::{self, Write};

use super::{RunSummary, Scored, Sink, SinkOptions, error_row, ok_row};
use crate::input::DocumentId;

pub(crate) struct Json {
    written: usize,
    spans: bool,
}

impl Json {
    pub(crate) const fn new(options: SinkOptions) -> Self {
        Self {
            written: 0,
            spans: options.spans,
        }
    }

    fn write_row(&mut self, out: &mut dyn Write, row: &serde_json::Value) -> io::Result<()> {
        if self.written > 0 {
            write!(out, ",")?;
        }
        self.written += 1;
        serde_json::to_writer(out, row)?;
        Ok(())
    }
}

impl Sink for Json {
    fn wants_hotspots(&self) -> bool {
        self.spans
    }

    fn begin(&mut self, out: &mut dyn Write) -> io::Result<()> {
        write!(out, "[")
    }

    fn emit(&mut self, out: &mut dyn Write, id: &DocumentId, scored: &Scored) -> io::Result<()> {
        self.write_row(out, &ok_row(id, scored))
    }

    fn emit_error(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        error: &anyhow::Error,
    ) -> io::Result<()> {
        self.write_row(out, &error_row(id, error))
    }

    fn finish(&mut self, out: &mut dyn Write, _summary: &RunSummary) -> io::Result<()> {
        writeln!(out, "]")
    }
}

#[cfg(test)]
mod tests {
    use is_it_slop::{
        Threshold, UnifiedPrediction,
        pipeline::{self, TokenScores},
    };

    use super::{super::tests::*, *};
    use crate::{
        input::{DocumentId, Source},
        output::Detail,
    };

    fn plain() -> SinkOptions {
        SinkOptions {
            labelled: false,
            color: false,
            detail: Detail::Normal,
            chunks: false,
            spans: false,
        }
    }

    #[test]
    fn array_of_rows_including_errors() {
        let text = render(
            &mut Json::new(plain()),
            &[
                (file_id(1), Ok(scored(0.9, &[0.9]))),
                (file_id(2), Err(failed())),
            ],
        );
        let rows: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["status"], "ok");
        assert_eq!(rows[0]["id"], "texts.txt:1");
        assert_eq!(rows[0]["classification"], "AI");
        assert!(rows[0]["confidence"].is_f64());
        assert!(rows[0]["short_text"].is_boolean());
        assert!(rows[0]["mixed_content"].is_boolean());
        assert_eq!(rows[0]["chunks"]["count"], 1);
        assert!(rows[0]["chunks"]["dispersion"].is_null());
        assert_eq!(
            rows[0]["chunks"]["predictions"].as_array().unwrap().len(),
            1
        );
        assert_eq!(rows[1]["status"], "error");
        assert_eq!(rows[1]["error"], "boom");
    }

    #[test]
    fn empty_run_is_an_empty_array() {
        assert_eq!(render(&mut Json::new(plain()), &[]), "[]\n");
    }

    #[test]
    fn hotspot_rows_use_character_offsets() {
        // "é", "ö" and "✓" are multi-byte, so the byte-range offsets differ from the character
        // offsets the row must report.
        let words = "héllo wörld ✓ one two three four five six seven eight nine ten eleven twelve \
                     thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty";
        let prediction =
            UnifiedPrediction::new(0.9, &[0.9], TokenScores::from_logits(&vec![40.0; 200]));
        let hotspots = pipeline::hotspots(words, &prediction);
        assert_eq!(hotspots.len(), 1, "{hotspots:?}");
        let item =
            Scored::new(prediction, Threshold::new(0.5)).with_hotspots(words.to_owned(), hotspots);

        let sink = &mut Json::new(SinkOptions {
            spans: true,
            ..plain()
        });
        let text = render(sink, &[(DocumentId::Whole(Source::Argument), Ok(item))]);
        let rows: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
        assert!(
            words.len() > words.chars().count(),
            "the test text must contain multi-byte characters"
        );
        let spot = &rows[0]["tokens"]["hotspots"][0];
        assert_eq!(spot["start"], 0);
        assert_eq!(spot["end"], words.chars().count());
    }
}
