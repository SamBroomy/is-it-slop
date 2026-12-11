use core::fmt;

/// Four-way authorship verdict for a text.
///
/// Separates composition (`Human` <-> `Mixed` <-> `AI`) from confidence (`Uncertain`):
///
/// - [`Classification::Human`]: confident the text is human-written.
/// - [`Classification::AI`]: confident the text is AI-generated.
/// - [`Classification::Mixed`]: active evidence of both human and AI passages.
/// - [`Classification::Uncertain`]: insufficient or conflicting evidence for a confident verdict.
///
/// When a detector is configured with an explicit custom [`Threshold`](crate::Threshold), the
/// verdict collapses to binary `Human` or `AI`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Classification {
    /// Confident the text is human-written.
    Human,
    /// Confident the text is AI-generated.
    AI,
    /// Active evidence of both human-written and AI-generated passages.
    Mixed,
    /// Insufficient or conflicting evidence to assign a confident verdict.
    Uncertain,
}

impl Classification {
    /// Returns `true` if this classification is [`Classification::Human`].
    #[must_use]
    pub const fn is_human(self) -> bool {
        matches!(self, Self::Human)
    }

    /// Returns `true` if this classification is [`Classification::AI`].
    #[must_use]
    pub const fn is_ai(self) -> bool {
        matches!(self, Self::AI)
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

    /// Returns `true` if the verdict indicates AI content ([`Classification::AI`] or
    /// [`Classification::Mixed`]).
    #[must_use]
    pub const fn contains_ai(self) -> bool {
        matches!(self, Self::AI | Self::Mixed)
    }
}

/// Which rule produced a [`Classification`], so callers can explain a verdict without
/// re-deriving the decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
}

impl fmt::Display for Basis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::Score => "score",
            Self::Spans => "spans",
            Self::Contradiction => "contradiction",
            Self::Threshold => "threshold",
        })
    }
}

impl fmt::Display for Classification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Human => f.pad("Human"),
            Self::AI => f.pad("AI"),
            Self::Mixed => f.pad("Mixed"),
            Self::Uncertain => f.pad("Uncertain"),
        }
    }
}
