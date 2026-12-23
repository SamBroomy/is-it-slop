use core::fmt;

/// Four-way authorship classification of a text.
///
/// `Display` prints the reader-facing label (`Human`, `AI`, `Mixed`, `Uncertain`), as it does for
/// [`SpanLabel`](crate::SpanLabel); [`as_str`](Self::as_str) is the machine name.
///
/// Separates composition (`Human` <-> `Mixed` <-> `AI`) from confidence (`Uncertain`):
///
/// - [`Classification::Human`]: confident the text is human-written.
/// - [`Classification::Ai`]: confident the text is AI-generated.
/// - [`Classification::Mixed`]: active evidence of both human and AI passages.
/// - [`Classification::Uncertain`]: insufficient or conflicting evidence for a confident result.
///
/// When a detector is configured with an explicit custom [`Threshold`](crate::Threshold), the
/// classification collapses to binary `Human` or `AI`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Classification {
    /// Confident the text is human-written.
    Human,
    /// Confident the text is AI-generated.
    Ai,
    /// Active evidence of both human-written and AI-generated passages.
    Mixed,
    /// Insufficient or conflicting evidence to assign a confident classification.
    Uncertain,
}

impl Classification {
    /// Returns `true` if this classification is [`Classification::Human`].
    #[must_use]
    pub const fn is_human(self) -> bool {
        matches!(self, Self::Human)
    }

    /// Returns `true` if this classification is [`Classification::Ai`].
    #[must_use]
    pub const fn is_ai(self) -> bool {
        matches!(self, Self::Ai)
    }

    /// Returns `true` if this classification is [`Classification::Mixed`].
    #[must_use]
    pub const fn is_mixed(self) -> bool {
        matches!(self, Self::Mixed)
    }

    /// Returns `true` if this classification is [`Classification::Uncertain`].
    #[must_use]
    pub const fn is_uncertain(self) -> bool {
        matches!(self, Self::Uncertain)
    }

    /// Returns `true` if the classification indicates AI content ([`Classification::Ai`] or
    /// [`Classification::Mixed`]).
    #[must_use]
    pub const fn contains_ai(self) -> bool {
        matches!(self, Self::Ai | Self::Mixed)
    }
}

/// Which rule produced a [`Classification`], so callers can explain a classification without
/// re-deriving the decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Basis {
    /// The calibrated document score against the Human and AI bands: `Human`, `AI`, or
    /// `Uncertain` when it falls between them.
    Score,
    /// The sentence-level shares show substantial human and AI or AI-assisted writing, or
    /// substantial AI-assisted rewriting on its own. Always `Mixed`, whatever the document score.
    Spans,
    /// The document score reached the AI band, but the sentences read strongly human. Always
    /// `Uncertain`.
    Contradiction,
    /// A custom binary threshold. Always `Human` or `AI`.
    Threshold,
    /// The text has fewer than [`MIN_JUDGED_TOKENS`](crate::MIN_JUDGED_TOKENS) tokens, too few
    /// for its score to mean much. Always `Uncertain`; the score is still reported.
    TooShort,
}

/// How firmly the evidence supports a [`Classification`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Strength {
    /// Well past the line that decided it, with the structure and word-choice signals agreeing
    /// and enough text to score reliably.
    Clear,
    /// Near the line that decided it, the two signals disagree, or the text is short.
    /// `Uncertain` is always close.
    Close,
}

impl Classification {
    /// The machine name: `human`, `ai`, `mixed` or `uncertain`, as serde and the CLI's
    /// structured output spell it. [`Display`](fmt::Display) gives the label (`AI`, `Human`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Ai => "ai",
            Self::Mixed => "mixed",
            Self::Uncertain => "uncertain",
        }
    }
}

impl Basis {
    /// The machine name, as serde spells it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Score => "score",
            Self::Spans => "spans",
            Self::Contradiction => "contradiction",
            Self::Threshold => "threshold",
            Self::TooShort => "too_short",
        }
    }
}

impl Strength {
    /// The machine name, as serde spells it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Close => "close",
        }
    }
}

impl fmt::Display for Strength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl fmt::Display for Basis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl fmt::Display for Classification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::Human => "Human",
            Self::Ai => "AI",
            Self::Mixed => "Mixed",
            Self::Uncertain => "Uncertain",
        })
    }
}

#[cfg(all(test, feature = "serde"))]
mod tests {
    use super::*;

    #[test]
    fn serde_names_match_as_str() {
        for class in [
            Classification::Human,
            Classification::Ai,
            Classification::Mixed,
            Classification::Uncertain,
        ] {
            let json = serde_json::to_string(&class).unwrap();
            assert_eq!(json, format!("\"{}\"", class.as_str()));
            assert_eq!(
                serde_json::from_str::<Classification>(&json).unwrap(),
                class
            );
        }
        for basis in [
            Basis::Score,
            Basis::Spans,
            Basis::Contradiction,
            Basis::Threshold,
            Basis::TooShort,
        ] {
            assert_eq!(
                serde_json::to_string(&basis).unwrap(),
                format!("\"{}\"", basis.as_str())
            );
        }
    }
}
