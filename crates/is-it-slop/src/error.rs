//! The error type of the crate.

/// Result type for analysing text.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a text could not be analysed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The input text is empty or contains only whitespace.
    ///
    /// A non-blank input that reduces to nothing after cleaning (for example, `""`) is still
    /// scored with a single empty chunk and zero tokens rather than returning this error.
    #[error("Input text must be non-empty")]
    EmptyInput,
}
