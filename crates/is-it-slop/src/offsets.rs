//! Byte offsets into a text, converted for hosts that index strings differently.
//!
//! An [`Analysis`](crate::Analysis) reports ranges in UTF-8 bytes. Python slices strings by
//! character (Unicode scalar value); JavaScript, Kotlin and Java by UTF-16 code unit. [`Cursor`]
//! converts a sequence of byte offsets into all three units in one pass when the offsets mostly
//! move forward, as chunk and hotspot ranges do.

use std::ops::Range;

/// One position in a text in every unit hosts index by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct Offset {
    /// UTF-8 bytes from the start.
    pub byte: usize,
    /// Characters (Unicode scalar values) from the start.
    pub char: usize,
    /// UTF-16 code units from the start.
    pub utf16: usize,
}

/// Converts byte offsets into `text` to [`Offset`]s. Each call costs the distance from the
/// previous offset, so walk ranges in order where possible.
///
/// # Examples
///
/// ```rust
/// use is_it_slop::offsets::Cursor;
///
/// let text = "a🚀b";
/// let mut cursor = Cursor::new(text);
/// let at_b = cursor.at(5);
/// assert_eq!((at_b.byte, at_b.char, at_b.utf16), (5, 2, 3));
/// ```
#[derive(Debug, Clone)]
pub struct Cursor<'t> {
    text: &'t str,
    at: Offset,
}

impl<'t> Cursor<'t> {
    /// A cursor at the start of `text`.
    #[must_use]
    pub const fn new(text: &'t str) -> Self {
        Self {
            text,
            at: Offset {
                byte: 0,
                char: 0,
                utf16: 0,
            },
        }
    }

    /// The position of byte offset `byte`.
    ///
    /// # Panics
    ///
    /// Panics if `byte` is past the end of the text or not on a character boundary; every range
    /// this crate reports is on character boundaries.
    pub fn at(&mut self, byte: usize) -> Offset {
        let (chars, utf16) = if byte >= self.at.byte {
            count(&self.text[self.at.byte..byte])
        } else {
            count(&self.text[byte..self.at.byte])
        };
        self.at = if byte >= self.at.byte {
            Offset {
                byte,
                char: self.at.char + chars,
                utf16: self.at.utf16 + utf16,
            }
        } else {
            Offset {
                byte,
                char: self.at.char - chars,
                utf16: self.at.utf16 - utf16,
            }
        };
        self.at
    }

    /// The positions of a byte range's two ends.
    ///
    /// # Panics
    ///
    /// As [`Self::at`].
    pub fn range(&mut self, range: &Range<usize>) -> Range<Offset> {
        self.at(range.start)..self.at(range.end)
    }
}

/// Characters and UTF-16 code units in `text`.
fn count(text: &str) -> (usize, usize) {
    text.chars().fold((0, 0), |(chars, utf16), c| {
        (chars + 1, utf16 + c.len_utf16())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_agree_with_direct_counts_forwards_and_backwards() {
        let text = "héllo 🚀 wörld ✓ end";
        let boundaries: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .collect();
        let mut cursor = Cursor::new(text);
        for &byte in boundaries.iter().chain(boundaries.iter().rev()) {
            let got = cursor.at(byte);
            assert_eq!(got.char, text[..byte].chars().count(), "{byte}");
            assert_eq!(got.utf16, text[..byte].encode_utf16().count(), "{byte}");
        }
    }
}
