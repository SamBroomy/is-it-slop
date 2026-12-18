//! The text edits the cleaners are built from, over plain text and over text that remembers where
//! each byte came from.
//!
//! The cleaning pipelines are written once against [`Rewrite`]. `Cow<str>` runs them
//! allocation-free when nothing matches; [`Tracked`] runs the same steps while keeping a map back
//! to the raw input.

use std::{borrow::Cow, ops::Range};

use regex::{Captures, Regex};

/// An edit step a cleaner can apply to its working text.
pub(super) trait Rewrite: Sized {
    fn as_str(&self) -> &str;

    /// Replace every occurrence of `needle`.
    fn replace_literal(self, needle: &str, replacement: &str) -> Self;

    /// Replace every match of `regex`; `$n` in `replacement` expands to capture groups.
    fn replace_regex(self, regex: &Regex, replacement: &str) -> Self;

    /// Replace every match of `regex` with what `replace` builds from its captures.
    fn replace_regex_with(self, regex: &Regex, replace: impl Fn(&Captures<'_>) -> String) -> Self;

    /// Replace every character for which `map` returns `Some(replacement)` in one pass.
    fn map_chars(self, map: impl Fn(char) -> Option<&'static str>) -> Self;

    /// Keep at most `max_run` consecutive occurrences of `run_char`.
    fn collapse_runs(self, run_char: char, max_run: usize) -> Self;

    /// Strip leading and trailing characters `strip` accepts.
    fn trim_matches(self, strip: impl Fn(char) -> bool) -> Self;
}

impl Rewrite for Cow<'_, str> {
    fn as_str(&self) -> &str {
        self
    }

    fn replace_literal(self, needle: &str, replacement: &str) -> Self {
        if self.contains(needle) {
            Cow::Owned(self.replace(needle, replacement))
        } else {
            self
        }
    }

    fn replace_regex(self, regex: &Regex, replacement: &str) -> Self {
        match regex.replace_all(&self, replacement) {
            Cow::Owned(new) => Cow::Owned(new),
            Cow::Borrowed(_) => self,
        }
    }

    fn replace_regex_with(self, regex: &Regex, replace: impl Fn(&Captures<'_>) -> String) -> Self {
        match regex.replace_all(&self, |captures: &Captures<'_>| replace(captures)) {
            Cow::Owned(new) => Cow::Owned(new),
            Cow::Borrowed(_) => self,
        }
    }

    fn map_chars(self, map: impl Fn(char) -> Option<&'static str>) -> Self {
        if !self.chars().any(|c| map(c).is_some()) {
            return self;
        }
        let mut out = String::with_capacity(self.len());
        for ch in self.chars() {
            if let Some(replacement) = map(ch) {
                out.push_str(replacement);
            } else {
                out.push(ch);
            }
        }
        Cow::Owned(out)
    }

    fn collapse_runs(self, run_char: char, max_run: usize) -> Self {
        let mut out = String::with_capacity(self.len());
        let mut run = 0_usize;
        for ch in self.chars() {
            if ch == run_char {
                run += 1;
                if run <= max_run {
                    out.push(ch);
                }
            } else {
                run = 0;
                out.push(ch);
            }
        }
        Cow::Owned(out)
    }

    fn trim_matches(self, strip: impl Fn(char) -> bool) -> Self {
        match self {
            Cow::Borrowed(text) => Cow::Borrowed(text.trim_matches(strip)),
            Cow::Owned(text) => {
                let trimmed = text.trim_matches(&strip);
                if trimmed.len() == text.len() {
                    Cow::Owned(text)
                } else {
                    Cow::Owned(trimmed.to_owned())
                }
            }
        }
    }
}

/// Text paired with, for every byte, the byte range of the raw input it came from.
///
/// A byte that survives every edit unchanged maps to its own source character. Bytes written by a
/// replacement map to the whole source range the replacement overwrote, so a span over cleaned
/// text always covers at least the raw text that produced it.
#[derive(Debug, Clone)]
pub(super) struct Tracked {
    text: String,
    origin: Vec<Range<usize>>,
}

impl Tracked {
    pub(super) fn new(raw: &str) -> Self {
        let mut origin = Vec::with_capacity(raw.len());
        for (start, ch) in raw.char_indices() {
            let range = start..start + ch.len_utf8();
            origin.extend(std::iter::repeat_n(range, ch.len_utf8()));
        }
        Self {
            text: raw.to_owned(),
            origin,
        }
    }

    pub(super) fn into_parts(self) -> (String, Vec<Range<usize>>) {
        (self.text, self.origin)
    }

    /// The raw range covering the bytes `range` of the current text; a point for an empty range.
    fn source_of(&self, range: &Range<usize>) -> Range<usize> {
        let covered = &self.origin[range.clone()];
        // Earlier replacements can leave neighbouring bytes with overlapping ranges, so take the
        // extremes rather than the first and last.
        let start = covered.iter().map(|r| r.start).min();
        let end = covered.iter().map(|r| r.end).max();
        if let (Some(start), Some(end)) = (start, end) {
            return start..end;
        }
        let at = self
            .origin
            .get(range.start)
            .map_or_else(|| self.origin.last().map_or(0, |r| r.end), |r| r.start);
        at..at
    }

    /// Apply non-overlapping `edits`, sorted by position, replacing each range with its text.
    fn splice(self, edits: &[(Range<usize>, String)]) -> Self {
        if edits.is_empty() {
            return self;
        }
        let mut text = String::with_capacity(self.text.len());
        let mut origin = Vec::with_capacity(self.origin.len());
        let mut at = 0;
        for (range, replacement) in edits {
            text.push_str(&self.text[at..range.start]);
            origin.extend_from_slice(&self.origin[at..range.start]);
            let source = self.source_of(range);
            text.push_str(replacement);
            origin.extend(std::iter::repeat_n(source, replacement.len()));
            at = range.end;
        }
        text.push_str(&self.text[at..]);
        origin.extend_from_slice(&self.origin[at..]);
        Self { text, origin }
    }
}

impl Rewrite for Tracked {
    fn as_str(&self) -> &str {
        &self.text
    }

    fn replace_literal(self, needle: &str, replacement: &str) -> Self {
        let edits: Vec<_> = self
            .text
            .match_indices(needle)
            .map(|(at, found)| (at..at + found.len(), replacement.to_owned()))
            .collect();
        self.splice(&edits)
    }

    fn replace_regex(self, regex: &Regex, replacement: &str) -> Self {
        let edits: Vec<_> = regex
            .captures_iter(&self.text)
            .map(|captures| {
                let whole = captures.get(0).expect("group 0 is the whole match");
                let mut expanded = String::new();
                captures.expand(replacement, &mut expanded);
                (whole.range(), expanded)
            })
            .collect();
        self.splice(&edits)
    }

    fn replace_regex_with(self, regex: &Regex, replace: impl Fn(&Captures<'_>) -> String) -> Self {
        let edits: Vec<_> = regex
            .captures_iter(&self.text)
            .map(|captures| {
                let whole = captures.get(0).expect("group 0 is the whole match");
                (whole.range(), replace(&captures))
            })
            .collect();
        self.splice(&edits)
    }

    fn map_chars(self, map: impl Fn(char) -> Option<&'static str>) -> Self {
        let edits: Vec<_> = self
            .text
            .char_indices()
            .filter_map(|(at, c)| {
                map(c).map(|replacement| (at..at + c.len_utf8(), replacement.to_owned()))
            })
            .collect();
        self.splice(&edits)
    }

    fn collapse_runs(self, run_char: char, max_run: usize) -> Self {
        let mut edits = Vec::new();
        let mut run = 0_usize;
        for (at, ch) in self.text.char_indices() {
            if ch == run_char {
                run += 1;
                if run > max_run {
                    edits.push((at..at + ch.len_utf8(), String::new()));
                }
            } else {
                run = 0;
            }
        }
        self.splice(&edits)
    }

    fn trim_matches(mut self, strip: impl Fn(char) -> bool) -> Self {
        let start = self.text.len() - self.text.trim_start_matches(&strip).len();
        let end = self.text.trim_end_matches(&strip).len().max(start);
        self.text.truncate(end);
        self.text.drain(..start);
        self.origin.truncate(end);
        self.origin.drain(..start);
        self
    }
}
