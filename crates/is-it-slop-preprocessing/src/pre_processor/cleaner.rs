//! Text cleaning for consistent preprocessing.
//!
//! This module provides two-stage text cleaning:
//!
//! 1. **Universal Cleaning** (always applied):
//!    - HTML entities (`&quot;`, `&#39;`, etc.)
//!    - UTF-8 punctuation mis-decoded as Windows-1252 (`â€™`)
//!    - Invisible characters, Unicode spaces, and typographic quotes, dashes and ellipses
//!    - Simple HTML tags (`<br>`, `<p>`, ...)
//!    - Markdown formatting (bold, headers, bullets, code blocks, tables)
//!    - Whitespace normalization
//!
//! 2. **Dataset Artifact Cleaning** (curation only):
//!    - Academic citations `[1]`, `[2]`
//!    - News wire metadata (datelines, agency attributions)
//!    - Academic section headers
//!    - Timestamps and timezone abbreviations
//!
//! Dataset-artifact rules target source-specific collection artifacts; they are applied during
//! curation and not at inference. Universal cleaning (including markdown stripping) runs at both
//! training curation and inference.
//!
//! With the `training` feature enabled, `TextCleaner::training()` adds dataset-artifact
//! cleaning on top of universal cleaning; `TextCleaner::training_keeping_markdown()` is for
//! comparison experiments.

#![expect(
    clippy::unwrap_used,
    reason = "every regular expression is a string literal exercised by the tests below"
)]

use std::{borrow::Cow, ops::Range, sync::LazyLock};

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use regex::Regex;

use super::rewrite::{Rewrite, Tracked};

/// Universal text cleaning - applied at BOTH training and inference.
///
/// Only the patterns that need regexes are compiled here; literal encoding/entity
/// fixes and whitespace normalization run in fast, allocation-free passes when nothing matches.
#[derive(Debug, Clone)]
struct UniversalCleaner {
    // HTML entities / tags that require pattern matching
    html_numeric: Regex,
    partial_apostrophe: Regex,
    partial_quote: Regex,
    br_tag: Regex,
    common_tags: Regex,
    // Markdown: markers go, the words stay (`None` keeps markdown, for comparison experiments)
    markdown: Option<[(Regex, &'static str); 12]>,
}

/// What markdown leaves behind once its markers are removed: each step deletes the markers and
/// keeps the words. Order matters (fences before inline code, bold before italics).
///
/// Patterns use ASCII classes so `regex` does not need Unicode tables in inference builds.
const MARKDOWN_STEPS: [(&str, &str); 12] = [
    (r"(?m)^[ \t]*```[A-Za-z0-9_+-]*[ \t]*$\n?", ""), // code fences
    (r"`([^`\n]+)`", "${1}"),                         // inline code
    (r"(?m)^[ \t]*#{1,6}[ \t]+", ""),                 // headings
    (r"(?m)^[ \t]*>[ \t]?", ""),                      // block quotes
    (
        r"(?m)^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*:?-*:?[ \t]*$\n?",
        "",
    ), // table rules
    (r"(?m)^([ \t]*)\|[ \t]*", "${1}"),               // table row starts
    (r"[ \t]*\|[ \t]*", " "),                         // table cell bars
    (r"(?m)^[ \t]*(?:[-*\u{2022}+]|[0-9]+[.)])[ \t]+", ""), // list markers
    (r"\*\*\*([^*\n]+)\*\*\*", "${1}"),               // bold italic
    (r"\*\*([^*\n]+)\*\*", "${1}"),                   // bold
    (r"__([^_\n]+)__", "${1}"),                       // bold (underscores)
    (r"(?:^|[ \t(])\*([^*\t\n\r ][^*\n]*?)\*", " ${1}"), // italics
];

const fn map_non_ascii_char(c: char) -> Option<&'static str> {
    match c {
        // Invisible characters (soft hyphen, zero-width spaces/joiners, BOM)
        '\u{00AD}' | '\u{200B}'..='\u{200D}' | '\u{FEFF}' => Some(""),
        // Unicode spaces -> ASCII space
        '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => Some(" "),
        // Curly / typographic double quotes -> ASCII "
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{00AB}' | '\u{00BB}' => Some("\""),
        // Curly / typographic single quotes and prime -> ASCII '
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' => Some("'"),
        // Ellipsis -> three dots
        '\u{2026}' => Some("..."),
        // Hyphen variants, en-dash, figure dash, horizontal bar, minus sign -> ASCII hyphen
        // (em-dash '—' is kept as stylistic signal).
        '\u{2010}'..='\u{2013}' | '\u{2015}' | '\u{2212}' => Some("-"),
        _ => None,
    }
}

/// The character a `&#N;` or `&#xH;` entity names; nothing for an invalid code point or a control
/// character other than a line break or tab.
fn decode_numeric_entity(captures: &regex::Captures<'_>) -> String {
    let code = match (captures.get(1), captures.get(2)) {
        (Some(decimal), _) => decimal.as_str().parse().ok(),
        (None, Some(hex)) => u32::from_str_radix(hex.as_str(), 16).ok(),
        (None, None) => unreachable!("the entity regex captures a decimal or a hex code"),
    };
    code.and_then(char::from_u32)
        .filter(|c| !c.is_control() || matches!(c, '\n' | '\r' | '\t'))
        .map_or_else(String::new, String::from)
}

fn clean_non_ascii<T: Rewrite>(mut text: T) -> T {
    if text.as_str().is_ascii() {
        return text;
    }
    // Fix UTF-8 punctuation decoded as Windows-1252 before mapping typographic characters,
    // because cp1252 en-dash/em-dash mojibake end in U+201C/U+201D.
    if text.as_str().contains("â€") {
        text = text.replace_literal("â€™", "'");
        text = text.replace_literal("â€˜", "'");
        text = text.replace_literal("â€œ", "\"");
        text = text.replace_literal("â€\u{009D}", "\"");
        text = text.replace_literal("â€¦", "...");
        text = text.replace_literal("â€\u{201C}", "-");
        text = text.replace_literal("â€\u{201D}", "—");
        text = text.replace_literal("â€\"", "—");
    }
    text.map_chars(map_non_ascii_char)
}

fn normalize_whitespace<T: Rewrite>(mut text: T) -> T {
    if text.as_str().contains('\r') {
        text = text
            .replace_literal("\r\n", "\n")
            .replace_literal("\r", "\n");
    }
    if text.as_str().contains("  ") {
        text = text.collapse_runs(' ', 1);
    }
    text = text
        .replace_literal(" \n", "\n")
        .replace_literal("\n ", "\n");
    if text.as_str().contains("\n\n") {
        text = text.collapse_runs('\n', 1);
    }
    text
}

impl UniversalCleaner {
    /// The cleaner that ships: markdown is stripped.
    fn new() -> Self {
        let steps = MARKDOWN_STEPS
            .map(|(pattern, replacement)| (Regex::new(pattern).unwrap(), replacement));
        Self::build(Some(steps))
    }

    /// The same cleaner without markdown stripping, for comparison experiments.
    #[cfg(feature = "training")]
    fn keeping_markdown() -> Self {
        Self::build(None)
    }

    fn build(markdown: Option<[(Regex, &'static str); 12]>) -> Self {
        Self {
            markdown,
            html_numeric: Regex::new("&#(?:([0-9]{1,7})|[xX]([0-9a-fA-F]{1,6}));").unwrap(),
            partial_apostrophe: Regex::new("&?#39;?").unwrap(),
            partial_quote: Regex::new("&?quot;").unwrap(),
            br_tag: Regex::new(r"<br[ \t\r\n]*/?>").unwrap(),
            common_tags: Regex::new("</?(p|div|span|strong|em|b|i|ul|ol|li|h[1-6])>").unwrap(),
        }
    }

    fn clean<T: Rewrite>(&self, text: T) -> T {
        macro_rules! apply {
            ($text:ident, $regex:expr, $replacement:expr) => {
                $text = $text.replace_regex(&$regex, $replacement)
            };
        }
        macro_rules! has {
            ($text:ident, $byte:expr) => {
                $text.as_str().as_bytes().contains(&$byte)
            };
        }

        let mut text = text;
        // Scraped text often double-encodes entities (`&amp;#8217;`, `&amp;quot;`), so `&amp;`
        // decodes first.
        if text.as_str().contains("&amp;") {
            text = text.replace_literal("&amp;", "&");
        }
        // Numeric entities decode before the Unicode mapping, so `&#8217;` ends as `'` like a
        // literal `’` would.
        if text.as_str().contains("&#") {
            text = text.replace_regex_with(&self.html_numeric, decode_numeric_entity);
        }
        let mut text = clean_non_ascii(text);

        if has!(text, b'&') {
            text = text.replace_literal("&quot;", "\"");
            text = text.replace_literal("&lt;", "<");
            text = text.replace_literal("&gt;", ">");
            text = text.replace_literal("&nbsp;", " ");
        }
        if text.as_str().contains("#39") {
            apply!(text, self.partial_apostrophe, "'");
        }
        if text.as_str().contains("quot;") {
            apply!(text, self.partial_quote, "\"");
        }
        if has!(text, b'<') {
            apply!(text, self.br_tag, " ");
            apply!(text, self.common_tags, "");
        }
        if let Some(steps) = &self.markdown {
            // Each markdown step can only match if its trigger byte appears in the text.
            if has!(text, b'`') {
                apply!(text, steps[0].0, steps[0].1);
                apply!(text, steps[1].0, steps[1].1);
            }
            if has!(text, b'#') {
                apply!(text, steps[2].0, steps[2].1);
            }
            if has!(text, b'>') {
                apply!(text, steps[3].0, steps[3].1);
            }
            if has!(text, b'|') {
                apply!(text, steps[4].0, steps[4].1);
                apply!(text, steps[5].0, steps[5].1);
                apply!(text, steps[6].0, steps[6].1);
            }
            if text
                .as_str()
                .as_bytes()
                .iter()
                .any(|&b| matches!(b, b'-' | b'*' | b'+' | b'0'..=b'9' | 0xE2))
            {
                apply!(text, steps[7].0, steps[7].1);
            }
            if has!(text, b'*') {
                apply!(text, steps[8].0, steps[8].1);
                apply!(text, steps[9].0, steps[9].1);
            }
            if has!(text, b'_') {
                apply!(text, steps[10].0, steps[10].1);
            }
            if has!(text, b'*') {
                apply!(text, steps[11].0, steps[11].1);
            }
        }

        normalize_whitespace(text)
    }
}

impl Default for UniversalCleaner {
    fn default() -> Self {
        Self::new()
    }
}

/// Dataset-specific artifact cleaning - applied only during training curation.
#[cfg(feature = "training")]
#[derive(Debug, Clone)]
struct DatasetArtifactCleaner {
    // Citation markers (Wikipedia/academic artifacts)
    citation_with_punct: Regex,
    malformed_citation: Regex,
    citation_newline: Regex,
    citation_open: Regex,
    citation_close: Regex,
    citation_full: Regex,

    // News wire attributions
    news_agency_parens: Regex,
    news_agency_dash: Regex,
    news_agency_extended: Regex,
    news_agency_dash_extended: Regex,
    dateline_start: Regex,
    dateline_newline: Regex,
    dateline_ending: Regex,
    dateline_cities_start: Regex,
    dateline_cities_newline: Regex,
    state_abbreviations: Regex,
    em_dash_parens: Regex,

    // Academic headers (dataset collection artifacts)
    academic_keywords: Regex,
    academic_section_headers: Regex,
    wikipedia_headers: Regex,
    wikipedia_headers_start: Regex,
    description_header: Regex,
    description_header_start: Regex,

    // Timestamp markers (news metadata)
    timezone_abbrev: Regex,
    time_pattern: Regex,

    // Academic prompts (dataset-specific)
    academic_prompt_start: Regex,
    academic_prompt_newline: Regex,

    // Numbered lists (when at document start - likely table of contents artifacts)
    numbered_start: Regex,
    numbered_newline: Regex,
}

#[cfg(feature = "training")]
impl DatasetArtifactCleaner {
    fn new() -> Self {
        Self {
            // Citations
            citation_with_punct: Regex::new(r"\[\d+\]([\.,;:\)\]])?").unwrap(),
            malformed_citation: Regex::new(r"\s+\d+\]([\.,;])?").unwrap(),
            citation_newline: Regex::new(r"\[\d+\]\s*\n").unwrap(),
            citation_open: Regex::new(r"\[\d+").unwrap(),
            citation_close: Regex::new(r"\d+\]").unwrap(),
            citation_full: Regex::new(r"\[\d+\]").unwrap(),

            // News wire
            news_agency_parens: Regex::new(r"\s*\((?:AP|AFP|Reuters|UPI|Bloomberg)\)\s*").unwrap(),
            news_agency_dash: Regex::new(r"\b(?:AP|AFP|Reuters|UPI|Bloomberg)\s*[-—]\s*").unwrap(),
            news_agency_extended: Regex::new(r"\s*\([A-Z]{2,}\)\s*").unwrap(),
            news_agency_dash_extended: Regex::new(r"\b[A-Z]{2,}\s*[-—]\s*").unwrap(),
            dateline_start: Regex::new(
                r"^(?:WASHINGTON|NEW YORK|LONDON|PARIS|BEIJING|MOSCOW|TOKYO|BERLIN|BRUSSELS|GENEVA|ROME|MADRID|SEOUL|SYDNEY|MEXICO CITY|LOS ANGELES|SAN\s*FRANCISCO|CHICAGO|BOSTON|MIAMI|ATLANTA|HOUSTON|DALLAS|PHILADELPHIA|PHOENIX|SAN DIEGO|SEATTLE|DETROIT|DENVER)(?:,\s*[A-Z][A-Za-z.]*\s*)?[,—]\s*"
            ).unwrap(),
            dateline_newline: Regex::new(
                r"\n(?:WASHINGTON|NEW YORK|LONDON|PARIS|BEIJING|MOSCOW|TOKYO|BERLIN|BRUSSELS|GENEVA|ROME|MADRID|SEOUL|SYDNEY|MEXICO CITY|LOS ANGELES|SAN\s*FRANCISCO|CHICAGO|BOSTON|MIAMI|ATLANTA|HOUSTON|DALLAS|PHILADELPHIA|PHOENIX|SAN DIEGO|SEATTLE|DETROIT|DENVER)(?:,\s*[A-Za-z.]+\s*)?[,—]\s*"
            ).unwrap(),
            dateline_ending: Regex::new(r"—\s+(The|A)\s+").unwrap(),
            dateline_cities_start: Regex::new(
                r"^[A-Z][A-Z\s]+(?:,\s*(?:Ala|Ariz|Ark|Calif|Colo|Conn|Del|Fla|Ga|Ill|Ind|Kan|Ky|La|Md|Mass|Mich|Minn|Miss|Mo|Mont|Neb|Nev|N\.Y|N\.C|N\.D|Ohio|Okla|Ore|Pa|R\.I|S\.C|S\.D|Tenn|Tex|Vt|Va|Wash|W\.Va|Wis|Wyo)\.\s*)?[,—]\s*"
            ).unwrap(),
            dateline_cities_newline: Regex::new(
                r"\n[A-Z][A-Z\s]+(?:,\s*(?:Ala|Ariz|Ark|Calif|Colo|Conn|Del|Fla|Ga|Ill|Ind|Kan|Ky|La|Md|Mass|Mich|Minn|Miss|Mo|Mont|Neb|Nev|N\.Y|N\.C|N\.D|Ohio|Okla|Ore|Pa|R\.I|S\.C|S\.D|Tenn|Tex|Vt|Va|Wash|W\.Va|Wis|Wyo)\.\s*)?[,—]\s*"
            ).unwrap(),
            state_abbreviations: Regex::new(
                r",\s*(?:Ala|Ariz|Ark|Calif|Colo|Conn|Del|Fla|Ga|Ill|Ind|Kan|Ky|La|Md|Mass|Mich|Minn|Miss|Mo|Mont|Neb|Nev|N\.Y|N\.C|N\.D|Ohio|Okla|Ore|Pa|R\.I|S\.C|S\.D|Tenn|Tex|Vt|Va|Wash|W\.Va|Wis|Wyo)\.\s+"
            ).unwrap(),
            em_dash_parens: Regex::new(r"\([A-Z]+\)\s*—\s*").unwrap(),

            // Academic
            academic_keywords: Regex::new(
                r"\b(?:ABSTRACT|BACKGROUND|OBJECTIVE|METHODS?|RESULTS?|CONCLUSIONS?|DISCUSSION|INTRODUCTION)[\s:]*"
            ).unwrap(),
            academic_section_headers: Regex::new(
                r"(?:^|\n)\s*(?:BACKGROUND|OBJECTIVE|METHODS|RESULTS|CONCLUSION|CONCLUSIONS|INTRODUCTION|DISCUSSION|ABSTRACT|SUMMARY):\s*"
            ).unwrap(),
            wikipedia_headers: Regex::new(
                r"\.\s*(?:History|Biography|Early life|Background|Career|Personal life|Death|Legacy|Education|Awards|References|External links)\s*\n"
            ).unwrap(),
            wikipedia_headers_start: Regex::new(
                r"^\s*(?:History|Biography|Early life|Background|Career|Personal life|Death|Legacy|Education|Awards|References|External links)\s*\n"
            ).unwrap(),
            description_header: Regex::new(r"\.\s*Description\s*\n").unwrap(),
            description_header_start: Regex::new(r"^\s*Description\s*\n").unwrap(),

            // Timestamps
            timezone_abbrev: Regex::new(r"\s+(?:EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC)([,\.]?)\s+").unwrap(),
            time_pattern: Regex::new(
                r"\s+at\s+\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?\s*(?:EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC)?\s*[,\.]?"
            ).unwrap(),

            // Academic prompts
            academic_prompt_start: Regex::new(r"^This (?:paper|study|article|abstract|research|work)\s+(?:presents|discusses|examines|explores|investigates|demonstrates|shows|describes)\s*").unwrap(),
            academic_prompt_newline: Regex::new(r"\nThis (?:paper|study|article|abstract|research|work)\s+(?:presents|discusses|examines|explores|investigates|demonstrates|shows|describes)\s*").unwrap(),

            // Numbered lists
            numbered_start: Regex::new(r"^\d+\.\s+").unwrap(),
            numbered_newline: Regex::new(r"\n\d+\.\s+").unwrap(),
        }
    }

    fn clean<T: Rewrite>(&self, mut text: T) -> T {
        macro_rules! apply {
            ($regex:expr, $replacement:expr) => {
                text = text.replace_regex(&$regex, $replacement)
            };
        }
        // Citations
        apply!(self.citation_with_punct, "$1");
        apply!(self.malformed_citation, "$1");
        apply!(self.citation_newline, "\n");
        apply!(self.citation_open, "");
        apply!(self.citation_close, "");
        apply!(self.citation_full, "");

        // News wire
        apply!(self.em_dash_parens, "— ");
        apply!(self.news_agency_parens, "");
        apply!(self.news_agency_dash, "");
        apply!(self.news_agency_extended, " ");
        apply!(self.news_agency_dash_extended, "");
        apply!(self.dateline_start, "");
        apply!(self.dateline_newline, "\n");
        apply!(self.dateline_ending, " $1 ");
        apply!(self.state_abbreviations, ", ");
        apply!(self.dateline_cities_start, "");
        apply!(self.dateline_cities_newline, "\n");

        // Academic
        apply!(self.academic_keywords, "");
        apply!(self.academic_section_headers, "\n");
        apply!(self.wikipedia_headers, ".\n");
        apply!(self.wikipedia_headers_start, "");
        apply!(self.description_header, ".\n");
        apply!(self.description_header_start, "");

        // Timestamps
        apply!(self.timezone_abbrev, "$1 ");
        apply!(self.time_pattern, " ");

        // Academic prompts
        apply!(self.academic_prompt_start, "");
        apply!(self.academic_prompt_newline, "\n");

        // Numbered lists
        apply!(self.numbered_start, "");
        apply!(self.numbered_newline, "\n");

        text
    }
}

#[cfg(feature = "training")]
impl Default for DatasetArtifactCleaner {
    fn default() -> Self {
        Self::new()
    }
}

/// Whitespace and straight quotes, which every cleaner strips from both ends of its output.
const fn is_edge(c: char) -> bool {
    c.is_whitespace() || c == '\'' || c == '"'
}

/// Strip whitespace and straight quotes from both ends of `text`.
///
/// This is the last step of every [`TextCleaner`]. A pipeline that edits cleaned text (training
/// curation trims fragments) calls this again last, so its texts end the way inference input does.
#[must_use]
pub fn trim_edges(text: &str) -> &str {
    text.trim_matches(is_edge)
}

/// Two-stage text cleaner for training and inference.
///
/// Combines universal cleaning (always applied) with optional dataset artifact
/// cleaning (training only, behind the `training` feature).
///
/// # Stages
///
/// 1. **Dataset Artifacts** (if enabled): Remove training-specific patterns
///    - Academic citations, news metadata, timestamps
/// 2. **Universal Cleaning** (always): Normalize text for consistent tokenization
///    - HTML entities, encoding artifacts, markdown formatting
///
/// # Usage
///
/// ```rust
/// use is_it_slop_preprocessing::pre_processor::TextCleaner;
///
/// let cleaner = TextCleaner::inference();
/// let result = cleaner.clean("Text with &quot;HTML&quot;");
/// ```
#[derive(Debug, Clone)]
pub struct TextCleaner {
    universal: UniversalCleaner,
    #[cfg(feature = "training")]
    dataset_artifacts: Option<DatasetArtifactCleaner>,
}

impl TextCleaner {
    /// Clean the input text before tokenization
    #[must_use]
    pub fn clean<'a>(&self, text: &'a str) -> Cow<'a, str> {
        self.run(Cow::Borrowed(text))
    }

    /// [`Self::clean`] that also reports where the cleaned text came from.
    ///
    /// Returns the cleaned text, identical to `clean(raw)`, and one entry per byte of it: the byte
    /// range of `raw` that byte stands for. An untouched character maps to itself; text a rewrite
    /// produced (an unescaped entity, a collapsed run) maps to the whole range it replaced. The
    /// ranges of consecutive bytes can overlap but never leave `raw`, and the span from a cleaned
    /// range's first byte to its last is always a valid slice of `raw`.
    #[must_use]
    pub fn clean_with_offsets(&self, raw: &str) -> (String, Vec<Range<usize>>) {
        self.run(Tracked::new(raw)).into_parts()
    }

    /// The one cleaning pipeline, run over plain or offset-tracking text.
    fn run<T: Rewrite>(&self, text: T) -> T {
        // Apply dataset-artifact cleaning first when enabled (training curation only).
        #[cfg(feature = "training")]
        let text = match &self.dataset_artifacts {
            Some(cleaner) => cleaner.clean(text),
            None => text,
        };
        self.universal.clean(text).trim_matches(is_edge)
    }

    /// Clean a batch of texts in parallel (when the `parallel` feature is enabled).
    pub fn clean_batch<T: AsRef<str>>(&self, texts: &[T]) -> Vec<String> {
        self.clean_strs(&crate::as_strs(texts))
    }

    #[cfg(feature = "parallel")]
    fn clean_strs(&self, texts: &[&str]) -> Vec<String> {
        if texts.len() <= 1 {
            return texts
                .iter()
                .map(|text| self.clean(text).into_owned())
                .collect();
        }
        texts
            .par_iter()
            .map(|text| self.clean(text).into_owned())
            .collect()
    }

    #[cfg(not(feature = "parallel"))]
    fn clean_strs(&self, texts: &[&str]) -> Vec<String> {
        texts
            .iter()
            .map(|text| self.clean(text).into_owned())
            .collect()
    }
}

// Use lazy lock to avoid recompiling regexes on each call
static UNIVERSAL_CLEANER: LazyLock<UniversalCleaner> = LazyLock::new(UniversalCleaner::new);
#[cfg(feature = "training")]
static DATASET_ARTIFACT_CLEANER: LazyLock<DatasetArtifactCleaner> =
    LazyLock::new(DatasetArtifactCleaner::new);

#[cfg(feature = "training")]
static TRAINING_CLEANER: LazyLock<TextCleaner> = LazyLock::new(|| TextCleaner {
    universal: UNIVERSAL_CLEANER.clone(),
    dataset_artifacts: Some(DATASET_ARTIFACT_CLEANER.clone()),
});

static INFERENCE_CLEANER: LazyLock<TextCleaner> = LazyLock::new(|| TextCleaner {
    universal: UNIVERSAL_CLEANER.clone(),
    #[cfg(feature = "training")]
    dataset_artifacts: None,
});

#[cfg(feature = "training")]
static TRAINING_CLEANER_KEEPING_MARKDOWN: LazyLock<TextCleaner> = LazyLock::new(|| TextCleaner {
    universal: UniversalCleaner::keeping_markdown(),
    dataset_artifacts: Some(DATASET_ARTIFACT_CLEANER.clone()),
});

impl TextCleaner {
    /// The universal cleaner applied to raw input at inference.
    ///
    /// ```
    /// use is_it_slop_preprocessing::pre_processor::TextCleaner;
    ///
    /// let cleaned = TextCleaner::inference().clean("Text with &quot;quotes&quot;");
    /// ```
    #[must_use]
    pub fn inference() -> &'static Self {
        &INFERENCE_CLEANER
    }

    /// The training curation cleaner: dataset-artifact cleaning, then universal cleaning.
    #[cfg(feature = "training")]
    #[must_use]
    pub fn training() -> &'static Self {
        &TRAINING_CLEANER
    }

    /// The training cleaner without markdown stripping.
    ///
    /// Only for comparison experiments: a model trained on text cleaned this way must be run on
    /// text cleaned this way, and the shipped inference cleaner strips markdown.
    #[cfg(feature = "training")]
    #[must_use]
    pub fn training_keeping_markdown() -> &'static Self {
        &TRAINING_CLEANER_KEEPING_MARKDOWN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================================
    // Universal Cleaner Tests (apply to both training and inference)
    // ============================================================================

    mod universal_cleaner {
        use super::*;

        fn strip(text: &str) -> String {
            UniversalCleaner::new().clean(Cow::from(text)).into_owned()
        }

        #[test]
        fn markdown_markers_go_and_words_stay() {
            assert_eq!(
                strip("## Heading\n\nSome **bold** and *italic* text."),
                "Heading\nSome bold and italic text."
            );
            assert_eq!(
                strip("- one\n- two\n1. three\n2) four"),
                "one\ntwo\nthree\nfour"
            );
            assert_eq!(strip("Use `cargo build` now"), "Use cargo build now");
            assert_eq!(strip("```rust\nlet x = 1;\n```\nDone"), "let x = 1;\nDone");
            assert_eq!(strip("> quoted\n> more"), "quoted\nmore");
            assert_eq!(strip("| a | b |\n|---|---|\n| 1 | 2 |"), "a b\n1 2 ");
        }

        #[cfg(feature = "training")]
        #[test]
        fn markdown_can_be_kept_for_experiments() {
            let keep = UniversalCleaner::keeping_markdown();
            assert_eq!(keep.clean(Cow::from("**bold**")), "**bold**");
        }

        #[test]
        fn plain_text_is_untouched_by_markdown_steps() {
            let text = "2 * 3 = 6, and a - b is fine. Cost: 5-10 dollars.";
            assert_eq!(strip(text), text);
        }

        #[test]
        fn test_zero_width_spaces() {
            let cleaner = UniversalCleaner::new();
            // Note: These might not be in the text when copy-pasted
            // Test with explicit unicode escapes
            let input = Cow::Borrowed("hello\u{200B}world");
            let result = cleaner.clean(input);
            // The regex removes zero-width space, but doesn't add space
            assert_eq!(result, "helloworld");

            assert_eq!(cleaner.clean(Cow::from("test\u{200C}ing")), "testing");
            assert_eq!(cleaner.clean(Cow::from("no\u{200D}space")), "nospace");
        }

        #[test]
        fn test_non_breaking_spaces() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("hello\u{00A0}world")),
                "hello world"
            );
            // Multiple non-breaking spaces become regular spaces
            // But then multiple_spaces regex collapses them
            assert_eq!(
                cleaner.clean(Cow::from("multiple\u{00A0}\u{00A0}spaces")),
                "multiple spaces"
            );
        }

        #[test]
        fn test_malformed_utf8_quotes() {
            let cleaner = UniversalCleaner::new();
            // For now, test what we CAN match:
            assert_eq!(cleaner.clean(Cow::from("Itâ€™s")), "It's");
            // If the regex doesn't match, it returns unchanged:
            assert_eq!(cleaner.clean(Cow::from("It's")), "It's"); // Already correct
        }
        #[test]
        fn test_malformed_utf8_dashes() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("em dashâ€\"here")), "em dash—here");
            assert_eq!(
                cleaner.clean(Cow::from("em dashâ€\u{201D}here")),
                "em dash—here"
            );
            assert_eq!(
                cleaner.clean(Cow::from("en dashâ€\u{201C}here")),
                "en dash-here"
            );
            assert_eq!(cleaner.clean(Cow::from("waitâ€¦")), "wait...");
        }

        #[test]
        fn test_unicode_punctuation_and_spaces_normalized() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("“Hello,” she said — ‘it’s 2020–2024…’")),
                "\"Hello,\" she said — 'it's 2020-2024...'"
            );
            assert_eq!(
                cleaner.clean(Cow::from("«guillemets» and\u{2009}thin\u{202F}space")),
                "\"guillemets\" and thin space"
            );
            assert_eq!(
                cleaner.clean(Cow::from(
                    "soft\u{00AD}hyphen and non\u{2011}breaking\u{2010}dash 3\u{2212}1"
                )),
                "softhyphen and non-breaking-dash 3-1"
            );
        }

        #[test]
        fn test_html_entities() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("It&#39;s great")), "It's great");
            assert_eq!(cleaner.clean(Cow::from("&quot;Hello&quot;")), "\"Hello\"");
            assert_eq!(cleaner.clean(Cow::from("A&amp;B")), "A&B");
            assert_eq!(cleaner.clean(Cow::from("&lt;tag&gt;")), "<tag>");
            assert_eq!(cleaner.clean(Cow::from("&nbsp;space")), " space");
            assert_eq!(cleaner.clean(Cow::from("&amp;quot;hi&amp;quot;")), "\"hi\"");
            assert_eq!(cleaner.clean(Cow::from("a&amp;nbsp;b")), "a b");
        }

        #[test]
        fn test_html_numeric_entities() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("&#65; to &#90;")), "A to Z");
            assert_eq!(cleaner.clean(Cow::from("a&#160;space")), "a space");
            // Decoded before the Unicode mapping, so they end like the literal character would.
            assert_eq!(cleaner.clean(Cow::from("It&#8217;s")), "It's");
            assert_eq!(cleaner.clean(Cow::from("It&#x2019;s")), "It's");
            assert_eq!(cleaner.clean(Cow::from("It&amp;#8217;s")), "It's");
            assert_eq!(cleaner.clean(Cow::from("zero&#8203;width")), "zerowidth");
            // Invalid code points and control characters are dropped.
            assert_eq!(cleaner.clean(Cow::from("a&#xD800;b&#0;c")), "abc");
            // Line breaks and tabs are kept, like their literal characters.
            assert_eq!(
                cleaner.clean(Cow::from("foo&#10;bar&#9;baz&#13;qux")),
                "foo\nbar\tbaz\nqux"
            );
        }

        #[test]
        fn numeric_entities_keep_offsets() {
            let raw = "It&#8217;s";
            let (text, origin) = UniversalCleaner::new()
                .clean(Tracked::new(raw))
                .into_parts();
            assert_eq!(text, "It's");
            assert_eq!(origin[2], 2..9);
        }

        #[test]
        fn test_partial_html_entities() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("test#39;here")), "test'here");
            assert_eq!(cleaner.clean(Cow::from("testquot;mark")), "test\"mark");
        }

        #[test]
        fn test_html_tags() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("Hello<br>world")), "Hello world");
            assert_eq!(cleaner.clean(Cow::from("Hello<br/>world")), "Hello world");
            assert_eq!(cleaner.clean(Cow::from("Hello<br />world")), "Hello world");
            assert_eq!(cleaner.clean(Cow::from("<p>paragraph</p>")), "paragraph");
            assert_eq!(cleaner.clean(Cow::from("<strong>bold</strong>")), "bold");
            assert_eq!(
                cleaner.clean(Cow::from("<div><span>nested</span></div>")),
                "nested"
            );
        }

        #[test]
        fn test_whitespace_normalization() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("too   many    spaces")),
                "too many spaces"
            );
            assert_eq!(
                cleaner.clean(Cow::from("too\n\n\n\nmany\nlines")),
                "too\nmany\nlines"
            );
            assert_eq!(
                cleaner.clean(Cow::from("crlf\r\n\r\npara\rsingle")),
                "crlf\npara\nsingle"
            );
            assert_eq!(
                cleaner.clean(Cow::from("para1\n   \npara2")),
                "para1\npara2"
            );
            assert_eq!(
                cleaner.clean(Cow::from("space before \nnewline")),
                "space before\nnewline"
            );
            assert_eq!(
                cleaner.clean(Cow::from("newline after\n space")),
                "newline after\nspace"
            );
        }

        #[test]
        fn test_empty_and_whitespace_only() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("")), "");
            assert_eq!(cleaner.clean(Cow::from("   ")), " ");
            assert_eq!(cleaner.clean(Cow::from("  \n  ")), "\n");
        }

        #[test]
        fn test_no_changes_needed() {
            let cleaner = UniversalCleaner::new();
            let clean_text = "This is already clean text.";
            assert_eq!(cleaner.clean(Cow::from(clean_text)), clean_text);
        }

        #[test]
        fn test_multiple_issues() {
            let cleaner = UniversalCleaner::new();
            let input = "It&#39;s  <strong>working</strong>&nbsp;&nbsp;fine";
            let expected = "It's working fine";
            assert_eq!(cleaner.clean(Cow::from(input)), expected);
        }

        #[test]
        fn test_accepts_string() {
            let cleaner = UniversalCleaner::new();
            let owned = String::from("test&#39;s");
            assert_eq!(cleaner.clean(Cow::from(owned)), "test's");
        }

        #[test]
        fn test_accepts_str() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("test&#39;s")), "test's");
        }
    }

    // ============================================================================
    // Dataset Artifact Cleaner Tests (training only)
    // ============================================================================

    #[cfg(feature = "training")]
    mod dataset_artifact_cleaner {
        use super::*;

        #[test]
        fn test_citation_markers() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("This is a fact[1].")),
                "This is a fact."
            );
            assert_eq!(
                cleaner.clean(Cow::from("Multiple[1][2][3] refs")),
                "Multiple refs"
            );
            assert_eq!(cleaner.clean(Cow::from("Test[123].")), "Test.");
            assert_eq!(
                cleaner.clean(Cow::from("Test[1], continues")),
                "Test, continues"
            );
        }

        #[test]
        fn test_malformed_citations() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("Test 1].")), "Test.");
            assert_eq!(cleaner.clean(Cow::from("Test 42], here")), "Test, here");
        }

        #[test]
        fn test_citation_with_newline() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("Test[1].\nNext")), "Test.\nNext");
        }

        #[test]
        fn test_news_agency_parentheses() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("(AP) The story")), "The story");
            assert_eq!(
                cleaner.clean(Cow::from("(Reuters) Breaking news")),
                "Breaking news"
            );
            assert_eq!(cleaner.clean(Cow::from("(UPI) Update")), "Update");
            assert_eq!(cleaner.clean(Cow::from("(AFP) Report")), "Report");
            assert_eq!(cleaner.clean(Cow::from("(Bloomberg) Markets")), "Markets");
        }

        #[test]
        fn test_news_agency_dash() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("AP - The story")), "The story");
            assert_eq!(cleaner.clean(Cow::from("Reuters — Breaking")), "Breaking");
            assert_eq!(cleaner.clean(Cow::from("UPI - Update")), "Update");
        }

        #[test]
        fn test_dateline_cities() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("WASHINGTON — The president")),
                "The president"
            );
            assert_eq!(cleaner.clean(Cow::from("NEW YORK, Officials")), "Officials");
            assert_eq!(cleaner.clean(Cow::from("LONDON — Markets")), "Markets");
            assert_eq!(cleaner.clean(Cow::from("PARIS, The summit")), "The summit");
        }

        #[test]
        fn test_dateline_cities_after_newline() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("Previous.\nWASHINGTON — Next")),
                "Previous.\nNext"
            );
        }

        #[test]
        fn test_extended_dateline_cities() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("TOKYO — Report")), "Report");
            assert_eq!(cleaner.clean(Cow::from("BRUSSELS, Meeting")), "Meeting");
            assert_eq!(cleaner.clean(Cow::from("SYDNEY — News")), "News");
        }

        #[test]
        fn test_state_abbreviations() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("City, Calif. Story")),
                "City, Story"
            );
            assert_eq!(cleaner.clean(Cow::from("Town, N.Y. News")), "Town, News");
            assert_eq!(
                cleaner.clean(Cow::from("Place, Mass. Update")),
                "Place, Update"
            );
        }

        #[test]
        fn test_dateline_endings() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("CITY — The story")), "The story");
            assert_eq!(cleaner.clean(Cow::from("PLACE — A report")), "A report");
        }

        #[test]
        fn test_em_dash_parentheses() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("(AP) — Story")), "— Story");
        }

        #[test]
        fn test_academic_keywords() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("ABSTRACT: Text here")), "Text here");
            assert_eq!(cleaner.clean(Cow::from("INTRODUCTION Text")), "Text");
            assert_eq!(cleaner.clean(Cow::from("METHODS: Study")), "Study");
            assert_eq!(cleaner.clean(Cow::from("RESULTS Data")), "Data");
            assert_eq!(cleaner.clean(Cow::from("CONCLUSION: Final")), "Final");
        }

        #[test]
        fn test_academic_section_headers() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("ABSTRACT: Study")), "Study");
            assert_eq!(cleaner.clean(Cow::from("\nMETHODS: Data")), "\nData");
            assert_eq!(cleaner.clean(Cow::from("DISCUSSION: Findings")), "Findings");
        }

        #[test]
        fn test_wikipedia_headers() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("Text. Biography\nMore")),
                "Text.\nMore"
            );
            assert_eq!(
                cleaner.clean(Cow::from("Info. Early life\nData")),
                "Info.\nData"
            );
            assert_eq!(
                cleaner.clean(Cow::from("Story. Career\nNext")),
                "Story.\nNext"
            );
        }

        #[test]
        fn test_wikipedia_headers_at_start() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("Biography\nText")), "Text");
            assert_eq!(cleaner.clean(Cow::from("History\nContent")), "Content");
        }

        #[test]
        fn test_description_headers() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("Intro. Description\nText")),
                "Intro.\nText"
            );
            assert_eq!(cleaner.clean(Cow::from("Description\nContent")), "Content");
        }

        #[test]
        fn test_timezone_abbreviations() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("Meeting EST today")),
                "Meeting today"
            );
            assert_eq!(
                cleaner.clean(Cow::from("Call PST, tomorrow")),
                "Call, tomorrow"
            );
            assert_eq!(cleaner.clean(Cow::from("Event GMT. here")), "Event. here");
        }

        #[test]
        fn test_time_patterns() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("Call at 3:00 PM EST today")),
                "Call today"
            );
            assert_eq!(
                cleaner.clean(Cow::from("Meeting at 10:30 tomorrow")),
                "Meeting tomorrow"
            );
        }

        #[test]
        fn test_academic_prompts() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("This paper presents a method")),
                "a method"
            );
            assert_eq!(
                cleaner.clean(Cow::from("This study shows results")),
                "results"
            );
            assert_eq!(cleaner.clean(Cow::from("\nThis article discusses")), "\n");
        }

        #[test]
        fn test_numbered_lists() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("1. First item")), "First item");
            assert_eq!(cleaner.clean(Cow::from("Text\n2. Second")), "Text\nSecond");
            assert_eq!(cleaner.clean(Cow::from("123. Many")), "Many");
        }

        #[test]
        fn test_complex_news_article() {
            let cleaner = DatasetArtifactCleaner::new();
            let input = "WASHINGTON — (AP) The president said[1] today.";
            let expected = "The president said today.";
            assert_eq!(cleaner.clean(Cow::from(input)), expected);
        }

        #[test]
        fn test_complex_academic_abstract() {
            let cleaner = DatasetArtifactCleaner::new();
            let input = "ABSTRACT: This study presents[1] results.\nMETHODS: Data collected.";
            let expected = "results.\nData collected.";
            assert_eq!(cleaner.clean(Cow::from(input)), expected);
        }

        #[test]
        fn test_raid_bench_artifacts() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("This is important!!")),
                "This is important!!"
            );
            assert_eq!(
                cleaner.clean(Cow::from("Alert!! Please read")),
                "Alert!! Please read"
            );
        }
    }

    // ============================================================================
    // TextCleaner Tests (mode-specific behavior)
    // ============================================================================

    mod text_cleaner {
        use super::*;

        #[test]
        fn test_inference_mode_universal_only() {
            let cleaner = TextCleaner::inference();

            // Should clean HTML entities (universal)
            let input = "Test&#39;s working";
            assert_eq!(cleaner.clean(input), "Test's working");

            // Should NOT remove citations (dataset artifact)
            let input = "Fact[1] remains";
            assert_eq!(cleaner.clean(input), "Fact[1] remains");

            // Should NOT remove datelines (dataset artifact)
            let input = "WASHINGTON — Story";
            assert_eq!(cleaner.clean(input), "WASHINGTON — Story");
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_training_mode_both_cleaners() {
            let cleaner = TextCleaner::training();

            // Should clean HTML entities (universal)
            let input = "Test&#39;s working";
            assert_eq!(cleaner.clean(input), "Test's working");

            // Should remove citations (dataset artifact)
            let input = "Fact[1] remains";
            assert_eq!(cleaner.clean(input), "Fact remains");

            // Should remove datelines (dataset artifact)
            let input = "WASHINGTON — Story";
            assert_eq!(cleaner.clean(input), "Story");
        }

        #[test]
        fn test_trimming() {
            let cleaner = TextCleaner::inference();

            // Leading/trailing whitespace
            assert_eq!(cleaner.clean("  text  "), "text");

            // Leading/trailing quotes
            assert_eq!(cleaner.clean("'quote'"), "quote");
            assert_eq!(cleaner.clean("\"quote\""), "quote");

            // Both whitespace and quotes, including padding inside enclosing quotes
            assert_eq!(cleaner.clean("  'text'  "), "text");
            assert_eq!(cleaner.clean("'\"  hello  \"'"), "hello");
            assert_eq!(cleaner.clean("\" hello \""), "hello");
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_empty_after_cleaning() {
            let cleaner = TextCleaner::training();

            assert_eq!(cleaner.clean("   "), "");
            assert_eq!(cleaner.clean("'\"'"), "");
            assert_eq!(cleaner.clean("[1][2][3]"), "");
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_complex_mixed_artifacts() {
            let cleaner = TextCleaner::training();

            let input = "  WASHINGTON — (AP) The &quot;president&quot; said[1]  ";
            let expected = "The \"president\" said";
            assert_eq!(cleaner.clean(input), expected);
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_real_world_news_article() {
            let cleaner = TextCleaner::training();

            let input = "WASHINGTON, D.C. — (Reuters) President Biden announced[1] today that &quot;climate change&quot; is a priority. The announcement at 3:00 PM EST came after consultations[2][3].";

            let expected = "President Biden announced today that \"climate change\" is a priority. The announcement came after consultations.";

            assert_eq!(cleaner.clean(input), expected);
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_real_world_academic_paper() {
            let cleaner = TextCleaner::training();

            let input = "ABSTRACT: This paper presents a novel approach[1] to text classification.\nMETHODS: We collected data from multiple sources[2].";

            let expected = "a novel approach to text classification.\nWe collected data from multiple sources.";

            assert_eq!(cleaner.clean(input), expected);
        }

        #[test]
        fn test_strips_markdown_but_keeps_the_words() {
            let cleaner = TextCleaner::inference();

            // Markdown is a formatting habit, not a property of the words, so the markers go
            // (the model must not learn "uses bold" as "is AI"); the words stay.
            assert_eq!(
                cleaner.clean("## Introduction\n\nThis is **important** text."),
                "Introduction\nThis is important text."
            );
            assert_eq!(
                cleaner.clean("- First point\n- Second point"),
                "First point\nSecond point"
            );
            assert_eq!(
                cleaner.clean("Here are 3 steps:\n1. Do this\n2. Then this"),
                "Here are 3 steps:\nDo this\nThen this"
            );
        }

        #[test]
        fn test_accepts_string_ownership() {
            let cleaner = TextCleaner::inference();

            let owned = String::from("test&#39;s");
            let result = cleaner.clean(&owned);
            assert_eq!(result, "test's");
        }

        #[test]
        fn test_accepts_str_reference() {
            let cleaner = TextCleaner::inference();

            let result = cleaner.clean("test&#39;s");
            assert_eq!(result, "test's");
        }

        #[test]
        fn test_unicode_preservation() {
            let cleaner = TextCleaner::inference();

            // Should preserve legitimate unicode
            assert_eq!(cleaner.clean("Café résumé"), "Café résumé");
            assert_eq!(cleaner.clean("日本語"), "日本語");
            assert_eq!(cleaner.clean("Привет"), "Привет");
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_long_text_performance() {
            use std::fmt::Write;
            let cleaner = TextCleaner::training();

            // Generate a longer text with multiple issues
            let input = (0..100).fold(String::new(), |mut output, i| {
                let _ = write!(output, "Sentence {i}[{i}] with &quot;quotes&quot; here. ");
                output
            });

            let result = cleaner.clean(&input);

            // Should clean all instances
            assert!(!result.contains('['));
            assert!(!result.contains("&quot;"));
            assert!(result.contains("Sentence"));
        }
    }

    // ============================================================================
    // Edge Cases and Regression Tests
    // ============================================================================

    mod edge_cases {
        use super::*;

        #[cfg(feature = "training")]
        #[test]
        fn test_extremely_long_citation() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("Text[123456789]")), "Text");
        }

        #[test]
        fn test_mixed_quote_styles() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("&#39;single&#39; and &quot;double&quot;")),
                "'single' and \"double\""
            );
        }

        #[test]
        fn test_nested_html_tags() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("<div><p><strong>nested</strong></p></div>")),
                "nested"
            );
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_consecutive_artifacts() {
            let cleaner = DatasetArtifactCleaner::new();
            assert_eq!(cleaner.clean(Cow::from("[1][2][3][4][5]")), "");
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_only_whitespace_and_artifacts() {
            let cleaner = TextCleaner::training();
            assert_eq!(cleaner.clean("  [1]  [2]  "), "");
        }

        #[test]
        fn test_newlines_collapsed_to_single() {
            let cleaner = TextCleaner::inference();
            assert_eq!(
                cleaner.clean("Line1\nLine2\n\nLine3"),
                "Line1\nLine2\nLine3"
            );
        }

        #[test]
        fn test_no_over_trimming() {
            let cleaner = TextCleaner::inference();
            // Should preserve internal quotes
            assert_eq!(
                cleaner.clean("He said 'hello' there"),
                "He said 'hello' there"
            );
        }

        #[test]
        fn test_clean_batch_equivalence() {
            let texts: Vec<&str> = vec![
                "Hello &amp; world",
                "",
                "Text with &quot;quotes&quot; and  multiple  spaces",
            ];

            let batch_results = TextCleaner::inference().clean_batch(&texts);
            let sequential: Vec<String> = texts
                .iter()
                .map(|t| TextCleaner::inference().clean(t).to_string())
                .collect();

            assert_eq!(batch_results.len(), sequential.len());
            for (i, (batch, seq)) in batch_results.iter().zip(sequential.iter()).enumerate() {
                assert_eq!(batch, seq, "clean_batch and clean disagree at index {i}");
            }
        }
    }

    mod offsets {
        use super::*;

        /// Inputs that exercise every cleaning step: entities, tags, markdown, invisible and
        /// non-ASCII characters, mojibake, whitespace runs and outer quotes.
        const CORPUS: &[&str] = &[
            "",
            "   ",
            "plain text",
            "  padded  ",
            "\"quoted\"",
            "' \"mixed\" '",
            "Tom &amp; Jerry &lt;tag&gt; &quot;hi&quot; &#39;x&#39; &nbsp;y",
            "partial #39; and quot; and &#65; numeric",
            "line<br/>break<br />and <p>para</p> <strong>bold</strong>",
            "**bold** __bold__ *italic* `code` ***both***",
            "# Heading\n## Sub\n> quote\n- bullet\n1. numbered\n| a | b |\n|---|---|\n| 1 | 2 |",
            "```rust\nlet x = 1;\n```\nafter fence",
            "zero\u{200B}width\u{200D}joiner\u{FEFF}bom and\u{a0}nbsp\u{a0}\u{a0}runs",
            "Itâ€™s â€œquotedâ€\u{9d} and dashâ€\"here",
            "“Smart” ‘quotes’ and 2020–2024… plus — em-dash\r\n\r\nnext",
            "too   many    spaces\n\n\n\nand newlines \n with \n padding",
            "日本語 &amp; 🎉 emoji &quot;mixed&quot; ünïcödé\u{200B}!",
            "he said *this* and   **that**  with \u{a0}\u{a0} 日本語",
        ];

        fn cleaners() -> Vec<&'static TextCleaner> {
            #[cfg(feature = "training")]
            {
                vec![
                    TextCleaner::inference(),
                    TextCleaner::training(),
                    TextCleaner::training_keeping_markdown(),
                ]
            }
            #[cfg(not(feature = "training"))]
            {
                vec![TextCleaner::inference()]
            }
        }

        #[test]
        fn the_cleaned_text_is_exactly_what_clean_returns() {
            for cleaner in cleaners() {
                for raw in CORPUS {
                    let (text, origin) = cleaner.clean_with_offsets(raw);
                    assert_eq!(text, cleaner.clean(raw), "text of {raw:?}");
                    assert_eq!(origin.len(), text.len(), "one entry per byte of {raw:?}");
                }
            }
        }

        #[test]
        fn every_range_is_a_slice_of_the_raw_text() {
            for cleaner in cleaners() {
                for raw in CORPUS {
                    let (_, origin) = cleaner.clean_with_offsets(raw);
                    for range in &origin {
                        assert!(range.start < range.end, "{raw:?}: empty {range:?}");
                        assert!(
                            raw.is_char_boundary(range.start) && raw.is_char_boundary(range.end),
                            "{raw:?}: {range:?} is not on character boundaries"
                        );
                    }
                }
            }
        }

        /// The raw text each cleaned character stands for.
        fn sources<'a>(
            raw: &'a str,
            cleaned: &str,
            origin: &[Range<usize>],
        ) -> Vec<(char, &'a str)> {
            cleaned
                .char_indices()
                .map(|(at, c)| (c, &raw[origin[at].clone()]))
                .collect()
        }

        #[test]
        fn untouched_text_maps_to_itself_after_a_trimmed_margin() {
            let raw = "  hello wörld  ";
            let (text, origin) = TextCleaner::inference().clean_with_offsets(raw);
            assert_eq!(text, "hello wörld");
            for (c, source) in sources(raw, &text, &origin) {
                assert_eq!(source, c.to_string());
            }
            assert_eq!(origin[0], 2..3, "the margin shifts every offset");
        }

        #[test]
        fn replacements_map_to_the_whole_text_they_replaced() {
            let raw = "A&amp;B &quot;c&quot;<br/>d";
            let (text, origin) = TextCleaner::inference().clean_with_offsets(raw);
            assert_eq!(text, "A&B \"c\" d");
            let map = sources(raw, &text, &origin);
            assert_eq!(map[0], ('A', "A"));
            assert_eq!(map[1], ('&', "&amp;"));
            assert_eq!(map[2], ('B', "B"));
            assert_eq!(map[4], ('"', "&quot;"));
            assert_eq!(map[5], ('c', "c"));
            assert_eq!(map[6], ('"', "&quot;"));
            assert_eq!(map[7], (' ', "<br/>"));
            assert_eq!(map[8], ('d', "d"));
        }

        #[test]
        fn deleted_text_shifts_the_offsets_after_it() {
            // Zero-width characters are deleted and the NBSP is rewritten; `end` must still point
            // at its own bytes in the raw text, which are far from where a naive offset would land.
            let raw = "a\u{200B}\u{200B}\u{200B} b\u{a0}c   end";
            let (text, origin) = TextCleaner::inference().clean_with_offsets(raw);
            assert_eq!(text, "a b c end");
            let end_at = text.find("end").unwrap();
            assert_eq!(&raw[origin[end_at].start..origin[end_at + 2].end], "end");
            let nbsp = text.find('c').unwrap() - 1;
            assert_eq!(&raw[origin[nbsp].clone()], "\u{a0}");
        }

        #[test]
        fn collapsed_runs_keep_the_first_character_of_the_run() {
            let raw = "one     two\n\n\n\nthree";
            let (text, origin) = TextCleaner::inference().clean_with_offsets(raw);
            assert_eq!(text, "one two\nthree");
            let two = text.find("two").unwrap();
            assert_eq!(&raw[origin[two].start..origin[two + 2].end], "two");
            let three = text.find("three").unwrap();
            assert_eq!(&raw[origin[three].start..origin[three + 4].end], "three");
        }

        #[test]
        fn multibyte_punctuation_maps_back_to_source_character() {
            let raw = "“hi” … 2020–2024";
            let (text, origin) = TextCleaner::inference().clean_with_offsets(raw);
            assert_eq!(text, "hi\" ... 2020-2024");
            let dots = text.find("...").unwrap();
            for offset in dots..dots + 3 {
                assert_eq!(&raw[origin[offset].clone()], "…");
            }
            let dash = text.find('-').unwrap();
            assert_eq!(&raw[origin[dash].clone()], "–");
        }

        #[test]
        fn markdown_markers_vanish_and_the_words_keep_their_place() {
            let raw = "Some **bold** and `code` words";
            let (text, origin) = TextCleaner::inference().clean_with_offsets(raw);
            assert_eq!(text, "Some bold and code words");
            let words = text.find("words").unwrap();
            assert_eq!(&raw[origin[words].start..origin[words + 4].end], "words");
            // `bold` is rewritten from `**bold**`, so it maps to at least those bytes.
            let bold = text.find("bold").unwrap();
            let covered = &raw[origin[bold].start..origin[bold + 3].end];
            assert!(covered.contains("bold"), "{covered:?}");
        }

        #[test]
        fn empty_and_blank_input_have_no_offsets() {
            for raw in ["", "   ", "\n\t "] {
                let (text, origin) = TextCleaner::inference().clean_with_offsets(raw);
                assert!(text.is_empty() && origin.is_empty(), "{raw:?}");
            }
        }
    }
}
