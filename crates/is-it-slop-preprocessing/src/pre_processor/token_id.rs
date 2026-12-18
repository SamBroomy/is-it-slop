//! The id of one `joint-32k` token.

/// Number of tokens in the `joint-32k` vocabulary; token ids are `0..VOCAB_SIZE`.
pub const VOCAB_SIZE: usize = 32_768;

/// The id the encoder pads grids with: one past the last token.
pub const PAD_ID: u16 = 32_768;

/// The id of a `joint-32k` token: a rank in `0..VOCAB_SIZE`, which is also its embedding row.
///
/// Only vocabulary tokens are `TokenId`s. The padding row is not a token, so grids hold plain
/// `u16` rows ([`PAD_ID`] included).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct TokenId(u16);

/// A raw id that is not a `joint-32k` token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("id {0} is outside the joint-32k vocabulary (0..{VOCAB_SIZE})")]
pub struct OutOfVocabulary(u32);

impl OutOfVocabulary {
    /// The rejected id.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.0
    }
}

impl TokenId {
    /// The token with this id, or `None` if it is outside the vocabulary.
    #[must_use]
    pub fn new(id: u16) -> Option<Self> {
        (usize::from(id) < VOCAB_SIZE).then_some(Self(id))
    }

    /// The id as the `u16` embedding row.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

impl TryFrom<u32> for TokenId {
    type Error = OutOfVocabulary;

    fn try_from(id: u32) -> Result<Self, OutOfVocabulary> {
        u16::try_from(id)
            .ok()
            .and_then(Self::new)
            .ok_or(OutOfVocabulary(id))
    }
}

impl From<TokenId> for u16 {
    fn from(token: TokenId) -> Self {
        token.0
    }
}

impl From<TokenId> for u32 {
    fn from(token: TokenId) -> Self {
        Self::from(token.0)
    }
}

impl From<TokenId> for usize {
    fn from(token: TokenId) -> Self {
        Self::from(token.0)
    }
}

impl std::fmt::Display for TokenId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_vocabulary_ids_are_tokens() {
        assert_eq!(TokenId::new(0).map(TokenId::get), Some(0));
        assert_eq!(TokenId::new(32_767).map(TokenId::get), Some(32_767));
        assert_eq!(TokenId::new(32_768), None, "the padding row is not a token");
        assert_eq!(
            TokenId::try_from(70_000_u32).map_err(OutOfVocabulary::id),
            Err(70_000)
        );
        assert_eq!(u32::from(TokenId::try_from(5_u32).unwrap()), 5);
    }
}
