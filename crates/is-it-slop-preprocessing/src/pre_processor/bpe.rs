//! Byte-pair encoding over flat `u16` tables, shared by `build.rs` (which derives the tables) and
//! the tokenizer (which reads them from the binary).
//!
//! The algorithm is the backtracking encoder of the `bpe` crate: take the longest token that
//! prefixes the rest of the text, and back off to shorter prefixes while the new token cannot
//! follow the previous one under byte-pair merging. Only the tables it reads are kept, with token
//! ids as `u16`: a byte trie for the longest-prefix match, each token's next-shorter prefix token,
//! the merge each token came from, and a pair table from merges back to tokens.

/// "No token" in the `u16` tables. Token ids stay below `VOCAB_SIZE`, so it is never an id.
pub(crate) const NONE: u16 = u16::MAX;

/// Number of slots in the open-addressed pair table: twice the number of merges, rounded up to
/// a power of two, so linear probes stay short.
pub(crate) const PAIR_SLOTS: usize = 1 << 16;

/// The first slot to probe for the merge `(left, right)`.
pub(crate) const fn pair_slot(left: u16, right: u16) -> usize {
    let key = ((left as u32) << 16) | right as u32;
    (key.wrapping_mul(0x9E37_79B1) >> 16) as usize
}

/// One trie node: where its children start, how many there are, and the token its path spells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Node {
    /// Index of the first child; siblings are contiguous.
    pub(crate) first_child: u32,
    /// Number of children.
    pub(crate) children: u16,
    /// The token whose bytes spell the path here, or [`NONE`].
    pub(crate) token: u16,
}

impl Node {
    /// The node from its 8-byte table record: `first_child`, `children` and `token`, little-endian.
    pub(crate) const fn from_le_bytes(record: [u8; 8]) -> Self {
        Self {
            first_child: u32::from_le_bytes([record[0], record[1], record[2], record[3]]),
            children: u16::from_le_bytes([record[4], record[5]]),
            token: u16::from_le_bytes([record[6], record[7]]),
        }
    }
}

/// The tables one encoder reads, stored by `build.rs` as vectors and by the tokenizer as embedded
/// bytes.
///
/// The trie holds every token's bytes. Its nodes are numbered breadth-first with siblings in
/// byte order, and every byte is a token, so the root's children are the 256 single bytes.
pub(crate) trait Tables {
    /// Length in bytes of `token`.
    fn token_len(&self, token: u16) -> usize;
    /// Trie node `index`; the root is node 0.
    fn node(&self, index: usize) -> Node;
    /// The byte on the edge into each trie node, by node index.
    fn labels(&self) -> &[u8];
    /// The longest token that prefixes `token` without its last byte, or [`NONE`].
    fn prefix_of(&self, token: u16) -> u16;
    /// The tokens `token` was merged from; a base token splits into itself twice.
    fn split(&self, token: u16) -> (u16, u16);
    /// The pair-table slot `slot`: a merged token, or [`NONE`].
    fn pair_at(&self, slot: usize) -> u16;

    /// The index of `node`'s child along `byte`.
    fn child(&self, node: Node, byte: u8) -> Option<usize> {
        let first = node.first_child as usize;
        if node.children == 256 {
            // All 256 bytes, in order.
            return Some(first + usize::from(byte));
        }
        let labels = &self.labels()[first..first + usize::from(node.children)];
        labels.binary_search(&byte).ok().map(|k| first + k)
    }

    /// The longest token that prefixes `text`, or `None` for empty text.
    fn longest_prefix(&self, text: &[u8]) -> Option<u16> {
        let mut node = self.node(0);
        let mut longest = None;
        for &byte in text {
            let Some(next) = self.child(node, byte) else {
                break;
            };
            node = self.node(next);
            if node.token != NONE {
                longest = Some(node.token);
            }
        }
        longest
    }

    /// The longest token that prefixes `token` without its last byte.
    fn next_prefix(&self, token: u16) -> Option<u16> {
        let prefix = self.prefix_of(token);
        (prefix != NONE).then_some(prefix)
    }

    /// The token merged from `left` and `right`, if byte-pair encoding has one.
    fn pair(&self, left: u16, right: u16) -> Option<u16> {
        let mut slot = pair_slot(left, right);
        loop {
            let token = self.pair_at(slot);
            if token == NONE {
                return None;
            }
            if self.split(token) == (left, right) {
                return Some(token);
            }
            slot = (slot + 1) % PAIR_SLOTS;
        }
    }

    /// Whether byte-pair encoding can emit `right` right after `left`: no merge across the
    /// boundary would have been chosen first.
    fn is_valid_pair(&self, left: u16, right: u16) -> bool {
        let (mut left, mut right) = (u32::from(left), u32::from(right));
        // The highest-ranked token that can still be chosen across the split point.
        let mut limit = u32::MAX;
        loop {
            if self
                .pair(narrow(left), narrow(right))
                .is_some_and(|combined| u32::from(combined) < limit)
            {
                return false;
            }
            // Reverse the later of the two merges.
            if left > right {
                limit = left;
                left = u32::from(self.split(narrow(left)).1);
                if left == limit {
                    limit = right + 1;
                    right = u32::from(self.split(narrow(right)).0);
                    if right + 1 == limit {
                        return true;
                    }
                }
            } else {
                limit = right + 1;
                right = u32::from(self.split(narrow(right)).0);
                if right + 1 == limit {
                    limit = left;
                    left = u32::from(self.split(narrow(left)).1);
                    if left == limit {
                        return true;
                    }
                }
            }
        }
    }

    /// Encode `text` onto the end of `tokens`. `reached` is scratch: one bit per byte position,
    /// cleared where backtracking proved no encoding of the prefix can end.
    fn encode_into(&self, text: &[u8], tokens: &mut Vec<u16>, reached: &mut Vec<u64>) {
        let first = tokens.len();
        reached.clear();
        reached.resize((text.len() + 1).div_ceil(64), u64::MAX);
        let mut pos = 0;
        let mut next = self.longest_prefix(text);
        while let Some(mut token) = next {
            let last = tokens[first..].last().copied();
            loop {
                let end = pos + self.token_len(token);
                if reached[end / 64] & (1 << (end % 64)) != 0
                    && last.is_none_or(|last| self.is_valid_pair(last, token))
                {
                    tokens.push(token);
                    pos = end;
                    next = self.longest_prefix(&text[end..]);
                    break;
                } else if let Some(shorter) = self.next_prefix(token) {
                    token = shorter;
                } else {
                    reached[pos / 64] &= !(1 << (pos % 64));
                    if last.is_some() {
                        tokens.pop();
                    }
                    pos -= last.map_or(0, |last| self.token_len(last));
                    next = last;
                    break;
                }
            }
        }
    }
}

/// A token id held in `u32` arithmetic, back as the `u16` it came from.
fn narrow(id: u32) -> u16 {
    u16::try_from(id).expect("token ids fit u16")
}
