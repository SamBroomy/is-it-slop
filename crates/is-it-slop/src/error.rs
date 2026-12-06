//! The error type of the crate.

/// Result type for analysing text.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a text could not be analysed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The input text is empty or reduces to nothing after cleaning.
    ///
    /// This covers both a literally empty or whitespace-only string and text that contains only
    /// cleaning artifacts (HTML entities, encoding noise, etc.) with no real content left.
    #[error("Input text must be non-empty")]
    EmptyInput,
}
