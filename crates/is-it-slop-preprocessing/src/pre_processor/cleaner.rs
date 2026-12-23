//! Text cleaning for consistent preprocessing, applied identically at training and inference:
//!
//! - HTML entities and tags. A fixed list of named entities decodes (`&amp;`, `&quot;`, `&apos;`,
//!   `&lt;`, `&gt;`, `&nbsp;`, the dashes, ellipsis and curly quotes); others such as `&eacute;`
//!   stay literal. Numeric entities decode too, except control characters (so `&#146;` is dropped).
//!   A bare `#39;` or `quot;` also decodes, because scraped text loses the `&`; this turns "issue
//!   #39" into "issue '". Only a short list of tags (`<br>`, `<p>`, `<div>`, `<span>`, emphasis,
//!   lists, headings) is removed.
//! - Encoding artifacts: Windows-1252 mojibake, the soft hyphen, zero-width spaces and joiners, and
//!   the byte order mark. Other invisible characters, such as `U+2060` and the direction marks,
//!   stay.
//! - Typographic quote and dash normalization (the em-dash `—` is kept).
//! - Markdown markers: fences, inline code, horizontal rules, links, headings, block quotes,
//!   tables, bold, list markers and italics.
//! - Whitespace and outer-quote trimming.
//!
//! These rules shape the model's inputs, so a change to any of them needs a retrain.
//!
//! Source-specific collection artifacts (newswire datelines, `PubMed` headers, scraping footers)
//! are repaired per source in the repository's curation package, not here.
//!
//! With the `training` feature, [`TextCleaner::training`] is the same cleaner as inference, kept
//! for the training bindings; [`TextCleaner::training_keeping_markdown`] is for comparison
//! experiments only.

#![expect(
    clippy::unwrap_used,
    reason = "every regular expression is a string literal exercised by the tests below"
)]

use std::{borrow::Cow, ops::Range, sync::LazyLock};

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use regex::Regex;

use super::rewrite::{Rewrite, Tracked};

/// The cleaning rules shared by training and inference.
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
    markdown: Option<[(Regex, &'static str); 14]>,
}

/// What markdown leaves behind once its markers are removed: each step deletes the markers and
/// keeps the words. Order matters: fences before inline code, horizontal rules before bold/lists,
/// bold before list markers (so `**1. Item**` loses both), and list markers before italics (so
/// `- *word*` loses both without mis-matching bullet `*`).
const MARKDOWN_STEPS: [(&str, &str); 14] = [
    (r"(?m)^[ \t]*```[A-Za-z0-9_+-]*[ \t]*$\n?", ""), // 0: code fences
    (r"`([^`\n]+)`", "${1}"),                         // 1: inline code
    (r"(?m)^[ \t]*(?:---+|\*\*\*+|___+)[ \t]*$\n?", ""), // 2: horizontal rules
    (r"\[([^\]\n]+)\]\(https?://[^)\s]+\)", "${1}"),  // 3: markdown links
    (r"(?m)^[ \t]*#{1,6}[ \t]+", ""),                 // 4: headings
    (r"(?m)^[ \t]*>[ \t]?", ""),                      // 5: block quotes
    (
        r"(?m)^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*:?-*:?[ \t]*$\n?",
        "",
    ), // 6: table rules
    (r"(?m)^([ \t]*)\|[ \t]*", "${1}"),               // 7: table row starts
    (r"[ \t]*\|[ \t]*", " "),                         // 8: table cell bars
    (r"\*\*\*([^*\n]+)\*\*\*", "${1}"),               // 9: bold italic
    (r"\*\*([^*\n]+)\*\*", "${1}"),                   // 10: bold
    (r"__([^_\n]+)__", "${1}"),                       // 11: bold (underscores)
    (r"(?m)^[ \t]*(?:[-*\u{2022}+]|[0-9]+[.)])[ \t]+", ""), // 12: list markers
    (r"(?m)(^|[ \t(])\*([^*\t\n\r ][^*\n]*?)\*", "${1}${2}"), // 13: italics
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
    if text.as_str().contains('\t') {
        text = text.replace_literal("\t", " ");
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

    fn build(markdown: Option<[(Regex, &'static str); 14]>) -> Self {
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
            text = text.replace_literal("&apos;", "'");
            text = text.replace_literal("&quot;", "\"");
            text = text.replace_literal("&lt;", "<");
            text = text.replace_literal("&gt;", ">");
            text = text.replace_literal("&nbsp;", " ");
            text = text.replace_literal("&mdash;", "—");
            text = text.replace_literal("&ndash;", "-");
            text = text.replace_literal("&hellip;", "...");
            text = text.replace_literal("&lsquo;", "'");
            text = text.replace_literal("&rsquo;", "'");
            text = text.replace_literal("&ldquo;", "\"");
            text = text.replace_literal("&rdquo;", "\"");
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
            // Each markdown step can only match if its trigger bytes appear in the text.
            if has!(text, b'`') {
                apply!(text, steps[0].0, steps[0].1);
                apply!(text, steps[1].0, steps[1].1);
            }
            if text.as_str().contains("---")
                || text.as_str().contains("***")
                || text.as_str().contains("___")
            {
                apply!(text, steps[2].0, steps[2].1);
            }
            if text.as_str().contains("](") {
                apply!(text, steps[3].0, steps[3].1);
            }
            if has!(text, b'#') {
                apply!(text, steps[4].0, steps[4].1);
            }
            if has!(text, b'>') {
                apply!(text, steps[5].0, steps[5].1);
            }
            if has!(text, b'|') {
                apply!(text, steps[6].0, steps[6].1);
                apply!(text, steps[7].0, steps[7].1);
                apply!(text, steps[8].0, steps[8].1);
            }
            if has!(text, b'*') {
                apply!(text, steps[9].0, steps[9].1);
                apply!(text, steps[10].0, steps[10].1);
            }
            if has!(text, b'_') {
                apply!(text, steps[11].0, steps[11].1);
            }
            if text
                .as_str()
                .as_bytes()
                .iter()
                .any(|&b| matches!(b, b'-' | b'*' | b'+' | b'0'..=b'9' | 0xE2))
            {
                apply!(text, steps[12].0, steps[12].1);
            }
            if has!(text, b'*') {
                apply!(text, steps[13].0, steps[13].1);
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

/// Text cleaner for training and inference.
///
/// Applies universal normalization (HTML entities, encoding artifacts, markdown formatting,
/// whitespace and outer-quote trimming) identically at curation and inference.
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
}

impl TextCleaner {
    /// Cleans `text`; borrows it when nothing changes.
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
        self.universal.clean(text).trim_matches(is_edge)
    }

    /// Cleans each text, in parallel with the `parallel` feature.
    #[must_use]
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

static INFERENCE_CLEANER: LazyLock<TextCleaner> = LazyLock::new(|| TextCleaner {
    universal: UNIVERSAL_CLEANER.clone(),
});

#[cfg(feature = "training")]
static TRAINING_CLEANER_KEEPING_MARKDOWN: LazyLock<TextCleaner> = LazyLock::new(|| TextCleaner {
    universal: UniversalCleaner::keeping_markdown(),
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

    /// The cleaner for training data; identical to [`Self::inference`].
    #[cfg(feature = "training")]
    #[must_use]
    pub fn training() -> &'static Self {
        &INFERENCE_CLEANER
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
            assert_eq!(
                strip(
                    "Intro\n**1. First Item**\n- *Second Item*\n---\nSee [Docs](https://example.com) now."
                ),
                "Intro\nFirst Item\nSecond Item\nSee Docs now."
            );
            assert_eq!(
                strip("a\n*Example:* test\n***\n___\nb"),
                "a\nExample: test\nb"
            );
            assert_eq!(strip("hello\t\tworld"), "hello world");
        }

        #[test]
        fn html_hex_and_double_escaped_entities() {
            let cleaner = UniversalCleaner::new();
            assert_eq!(
                cleaner.clean(Cow::from("a&#x200B;b &amp;#x200B;c &amp;nbsp;d &mdash; &ndash; &hellip; &lsquo;x&rsquo; &ldquo;y&rdquo; &apos;z&apos;")),
                "ab c d — - ... 'x' \"y\" 'z'"
            );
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
            // Line breaks and tabs are kept as their literal characters and then normalized.
            assert_eq!(
                cleaner.clean(Cow::from("foo&#10;bar&#9;baz&#13;qux")),
                "foo\nbar baz\nqux"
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
    // TextCleaner Tests
    // ============================================================================

    mod text_cleaner {
        use super::*;

        #[test]
        fn test_inference_mode_preserves_prose_and_cleans_universal() {
            let cleaner = TextCleaner::inference();

            // Cleans HTML entities (universal)
            assert_eq!(cleaner.clean("Test&#39;s working"), "Test's working");

            // Preserves prose tokens that old global dataset-artifact rules used to mangle
            assert_eq!(cleaner.clean("Fact[1] remains"), "Fact[1] remains");
            assert_eq!(cleaner.clean("WASHINGTON — Story"), "WASHINGTON — Story");
            assert_eq!(
                cleaner.clean("COVID-19 and GPT-4 (USA) at 3:00 PM EST."),
                "COVID-19 and GPT-4 (USA) at 3:00 PM EST."
            );
        }

        #[cfg(feature = "training")]
        #[test]
        fn test_training_and_inference_cleaners_match() {
            let train = TextCleaner::training();
            let infer = TextCleaner::inference();
            for sample in [
                "Test&#39;s working",
                "Fact[1] remains",
                "WASHINGTON — Story",
                "COVID-19 (USA) **1. Heading**\n---\n*Note:* [link](https://example.com)",
            ] {
                assert_eq!(train.clean(sample), infer.clean(sample), "{sample:?}");
            }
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

        #[test]
        fn test_empty_after_cleaning() {
            let cleaner = TextCleaner::inference();

            assert_eq!(cleaner.clean("   "), "");
            assert_eq!(cleaner.clean("'\"'"), "");
            assert_eq!(cleaner.clean("---\n***\n&#x200B;"), "");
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

        #[test]
        fn test_long_text_performance() {
            use std::fmt::Write;
            let cleaner = TextCleaner::inference();

            let input = (0..100).fold(String::new(), |mut output, i| {
                let _ = write!(
                    output,
                    "Sentence {i} with &quot;quotes&quot; and **bold**. "
                );
                output
            });

            let result = cleaner.clean(&input);

            assert!(!result.contains("&quot;"));
            assert!(!result.contains("**"));
            assert!(result.contains("Sentence"));
        }
    }

    // ============================================================================
    // Edge Cases and Regression Tests
    // ============================================================================

    mod edge_cases {
        use super::*;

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
            "**1. Bold item**\n*Line italic*\n---\nSee [Docs](https://example.com)\there &amp;#x200B;&amp;nbsp;ok",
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
