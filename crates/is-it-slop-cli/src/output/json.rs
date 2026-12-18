//! One JSON array of result objects, written incrementally so it needs no buffering.

use std::io::{self, Write};

use is_it_slop::Analysis;

use super::{RunSummary, Sink, SinkOptions, error_row, ok_row};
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

    fn write_row(&mut self, out: &mut dyn Write, row: &impl serde::Serialize) -> io::Result<()> {
        if self.written > 0 {
            write!(out, ",")?;
        }
        self.written += 1;
        serde_json::to_writer(out, row)?;
        Ok(())
    }
}

impl Sink for Json {
    fn begin(&mut self, out: &mut dyn Write) -> io::Result<()> {
        write!(out, "[")
    }

    fn emit(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        analysis: &Analysis<'_>,
    ) -> io::Result<()> {
        self.write_row(out, &ok_row(id, analysis, self.spans))
    }

    fn emit_error(
        &mut self,
        out: &mut dyn Write,
        id: &DocumentId,
        error: &anyhow::Error,
    ) -> io::Result<()> {
        self.write_row(out, &error_row(id, error))
    }

    fn emit_pre_rendered(&mut self, out: &mut dyn Write, bytes: &[u8]) -> io::Result<()> {
        if self.written > 0 {
            write!(out, ",")?;
        }
        self.written += 1;
        out.write_all(bytes)
    }

    fn finish(&mut self, out: &mut dyn Write, _summary: &RunSummary) -> io::Result<()> {
        writeln!(out, "]")
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::{SCHEMA_VERSION, tests::*},
        *,
    };
    use crate::input::Source;

    fn plain() -> SinkOptions {
        SinkOptions::default()
    }

    #[test]
    fn array_of_rows_including_errors() {
        let text = render(
            &mut Json::new(plain()),
            &[(file_id(1), Ok(ai())), (file_id(2), Err(failed()))],
        );
        let rows: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["status"], "ok");
        assert_eq!(rows[0]["id"], "texts.txt:1");
        assert_eq!(rows[0]["classification"], "ai");
        assert_eq!(rows[0]["schema_version"], SCHEMA_VERSION);
        assert_eq!(rows[0]["basis"], "threshold");
        assert_eq!(rows[0]["strength"], "close");
        assert_eq!(rows[0]["decision"]["kind"], "threshold");
        assert!(rows[0]["summary"].is_string());
        assert!(rows[0]["reasons"].is_array());
        assert!(rows[0]["warning_messages"].is_array());
        assert!(rows[0]["ai_probability"].is_f64());
        for branch in ["structure", "word_choice", "gap"] {
            assert!(rows[0]["branches"][branch].is_f64(), "{branch}");
        }
        for share in ["human", "ai_assisted", "ai"] {
            assert!(rows[0]["shares"][share].is_f64(), "{share}");
        }
        assert!(rows[0]["tokens"]["raw_ai_mean"].is_f64());
        for flag in ["short_text", "mixed_content", "truncated"] {
            assert!(rows[0]["warnings"][flag].is_boolean(), "{flag}");
        }
        assert!(rows[0]["truncation"].is_null());
        assert_eq!(rows[0]["chunks"]["count"], 1);
        assert!(rows[0]["chunks"]["dispersion"].is_null());
        assert_eq!(rows[0]["chunks"]["items"].as_array().unwrap().len(), 1);
        assert!(rows[0].get("spans").is_none(), "only with spans");
        assert!(rows[0].get("confidence").is_none());
        assert_eq!(rows[1]["status"], "error");
        assert_eq!(rows[1]["schema_version"], SCHEMA_VERSION);
        assert_eq!(rows[1]["error"], "boom");
    }

    #[test]
    fn empty_run_is_an_empty_array() {
        assert_eq!(render(&mut Json::new(plain()), &[]), "[]\n");
    }

    #[test]
    fn chunk_and_hotspot_rows_use_character_offsets() {
        // Multi-byte characters ("é", "ö", "✓") make UTF-8 byte offsets diverge from character
        // offsets; both chunk items and hotspots in JSON must report character offsets.
        let words = "héllo wörld ✓ Furthermore, it is important to note that delving into this \
                     comprehensive landscape reveals a nuanced tapestry of interconnected \
                     considerations. Moreover, leveraging these multifaceted strategies fosters \
                     sustainable innovation across diverse operational contexts.";
        let analysis = analyzed(words);
        let expected_hotspots = analysis.hotspots();
        assert!(
            !expected_hotspots.is_empty(),
            "test text must yield at least one hotspot"
        );
        assert!(
            words.len() > words.chars().count(),
            "the test text must contain multi-byte characters"
        );

        let sink = &mut Json::new(SinkOptions {
            spans: true,
            ..plain()
        });
        let text = render(sink, &[(DocumentId::Whole(Source::Argument), Ok(analysis))]);
        let rows: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
        let chars: Vec<char> = words.chars().collect();

        let chunk = &rows[0]["chunks"]["items"][0];
        assert_eq!(chunk["start"], 0);
        assert_eq!(chunk["end"], chars.len());

        let spots = rows[0]["spans"].as_array().unwrap();
        assert_eq!(spots.len(), expected_hotspots.len());
        for (row, spot) in spots.iter().zip(&expected_hotspots) {
            let start = usize::try_from(row["start"].as_u64().unwrap()).unwrap();
            let end = usize::try_from(row["end"].as_u64().unwrap()).unwrap();
            let sliced: String = chars[start..end].iter().collect();
            assert_eq!(sliced, spot.text());
        }
    }
}
