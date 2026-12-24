//! Derives the `joint-32k` byte-pair tables once, at compile time, and writes them to `OUT_DIR`
//! as little-endian arrays the tokenizer reads in place (see `src/pre_processor/bpe.rs`).

use std::{collections::BTreeMap, env, io::Read, path::Path};

#[path = "src/pre_processor/bpe.rs"]
mod bpe;

use bpe::{NONE, Node, PAIR_SLOTS, Tables, pair_slot};

const DICTIONARY_PATH: &str = "assets/joint-32k.tiktoken.gz";

/// The tables as vectors while they are derived.
#[derive(Default)]
struct Built {
    token_starts: Vec<u32>,
    token_bytes: Vec<u8>,
    nodes: Vec<Node>,
    labels: Vec<u8>,
    prefixes: Vec<u16>,
    splits: Vec<(u16, u16)>,
    pairs: Vec<u16>,
}

impl Tables for Built {
    fn token_len(&self, token: u16) -> usize {
        let token = usize::from(token);
        (self.token_starts[token + 1] - self.token_starts[token]) as usize
    }

    fn node(&self, index: usize) -> Node {
        self.nodes[index]
    }

    fn labels(&self) -> &[u8] {
        &self.labels
    }

    fn prefix_of(&self, token: u16) -> u16 {
        self.prefixes[usize::from(token)]
    }

    fn split(&self, token: u16) -> (u16, u16) {
        self.splits[usize::from(token)]
    }

    fn pair_at(&self, slot: usize) -> u16 {
        self.pairs[slot]
    }
}

impl Built {
    fn token(&self, token: u16) -> &[u8] {
        let token = usize::from(token);
        &self.token_bytes[self.token_starts[token] as usize..self.token_starts[token + 1] as usize]
    }

    /// The token spelled exactly by `bytes`.
    fn find(&self, bytes: &[u8]) -> Option<u16> {
        let mut node = self.nodes[0];
        for &byte in bytes {
            node = self.nodes[self.child(node, byte)?];
        }
        (node.token != NONE).then_some(node.token)
    }

    fn insert_pair(&mut self, left: u16, right: u16, token: u16) {
        let mut slot = pair_slot(left, right);
        while self.pairs[slot] != NONE {
            slot = (slot + 1) % PAIR_SLOTS;
        }
        self.pairs[slot] = token;
    }
}

/// Number the trie of `tokens` breadth-first, siblings in byte order.
fn build_trie(built: &mut Built, tokens: &[Vec<u8>]) {
    struct Branch {
        children: BTreeMap<u8, usize>,
        token: u16,
    }
    let mut nodes = vec![Branch {
        children: BTreeMap::new(),
        token: NONE,
    }];
    for (id, bytes) in tokens.iter().enumerate() {
        let mut node = 0;
        for &byte in bytes {
            let fresh = nodes.len();
            node = *nodes[node].children.entry(byte).or_insert(fresh);
            if node == fresh {
                nodes.push(Branch {
                    children: BTreeMap::new(),
                    token: NONE,
                });
            }
        }
        assert_eq!(nodes[node].token, NONE, "token {id} is a duplicate");
        nodes[node].token = u16::try_from(id).expect("ids fit u16");
    }
    assert!(
        (0..=u8::MAX).all(|byte| nodes[0]
            .children
            .get(&byte)
            .is_some_and(|&n| nodes[n].token != NONE)),
        "every byte is a token, so the root's children are the 256 bytes"
    );

    let mut order = vec![0];
    let mut labels = vec![0];
    let mut head = 0;
    while head < order.len() {
        let node = &nodes[order[head]];
        built.nodes.push(Node {
            first_child: u32::try_from(order.len()).expect("node count fits u32"),
            children: u16::try_from(node.children.len()).expect("at most 256 children"),
            token: node.token,
        });
        for (&byte, &child) in &node.children {
            order.push(child);
            labels.push(byte);
        }
        head += 1;
    }
    built.labels = labels;
}

fn build(tokens: &[Vec<u8>]) -> Built {
    let count = u16::try_from(tokens.len()).expect("the vocabulary fits u16 ids");
    assert!(count < NONE, "NONE is not a token id");
    let mut built = Built {
        token_starts: vec![0],
        pairs: vec![NONE; PAIR_SLOTS],
        ..Built::default()
    };
    for bytes in tokens {
        assert!(!bytes.is_empty(), "tokens are non-empty");
        built.token_bytes.extend(bytes);
        built
            .token_starts
            .push(u32::try_from(built.token_bytes.len()).expect("token bytes fit u32"));
    }
    build_trie(&mut built, tokens);
    built.prefixes = (0..count)
        .map(|id| {
            let bytes = built.token(id);
            built
                .longest_prefix(&bytes[..bytes.len() - 1])
                .unwrap_or(NONE)
        })
        .collect();

    // Recover each token's merge: its longest prefix token whose remainder is a token, both
    // older than it, that byte-pair encoding could have placed side by side.
    let mut merges = 0;
    for id in 0..count {
        built.splits.push((id, id));
        let mut left = built.prefixes[usize::from(id)];
        while left != NONE {
            let rest = &built.token(id)[built.token_len(left)..];
            if let Some(right) = built.find(rest)
                && left < id
                && right < id
                && built.is_valid_pair(left, right)
            {
                built.splits[usize::from(id)] = (left, right);
                built.insert_pair(left, right, id);
                merges += 1;
                break;
            }
            left = built.prefixes[usize::from(left)];
        }
    }
    assert!(
        2 * merges <= PAIR_SLOTS,
        "the pair table stays at most half full"
    );

    let mut encoded = Vec::new();
    let mut reached = Vec::new();
    for id in 0..count {
        encoded.clear();
        built.encode_into(built.token(id), &mut encoded, &mut reached);
        assert_eq!(encoded, [id], "token {id} encodes to itself");
    }
    built
}

fn write(out: &Path, name: &str, bytes: &[u8]) {
    std::fs::write(out.join(name), bytes).expect("OUT_DIR is writable");
}

/// The 8-byte table record of `node`, which [`Node::from_le_bytes`] reads.
fn node_record(node: Node) -> [u8; 8] {
    let mut record = [0; 8];
    record[..4].copy_from_slice(&node.first_child.to_le_bytes());
    record[4..6].copy_from_slice(&node.children.to_le_bytes());
    record[6..].copy_from_slice(&node.token.to_le_bytes());
    assert_eq!(Node::from_le_bytes(record), node, "the record round-trips");
    record
}

fn le<T: Copy, const N: usize>(values: &[T], to_le: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&value| to_le(value)).collect()
}

/// Token byte strings from a tiktoken file: one `<base64 token> <rank>` line per token, in rank
/// order, so a token's id is its line number.
fn read_tiktoken(dictionary: &str) -> Vec<Vec<u8>> {
    use base64::{Engine, prelude::BASE64_STANDARD};
    dictionary
        .lines()
        .enumerate()
        .map(|(id, line)| {
            let (token, rank) = line
                .split_once(' ')
                .unwrap_or_else(|| panic!("line {id} is `<token> <rank>`"));
            assert_eq!(rank.parse(), Ok(id), "line {id} holds rank {rank}");
            BASE64_STANDARD
                .decode(token)
                .unwrap_or_else(|error| panic!("line {id} is not base64: {error}"))
        })
        .collect()
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/pre_processor/bpe.rs");
    println!("cargo::rerun-if-changed={DICTIONARY_PATH}");

    let gzipped = std::fs::read(DICTIONARY_PATH).expect("the joint-32k dictionary is present");
    let mut dictionary = String::new();
    flate2::read::GzDecoder::new(gzipped.as_slice())
        .read_to_string(&mut dictionary)
        .expect("the joint-32k dictionary decompresses");
    let built = build(&read_tiktoken(&dictionary));

    let out = env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    let out = Path::new(&out);
    write(out, "token_bytes.bin", &built.token_bytes);
    write(
        out,
        "token_starts.bin",
        &le(&built.token_starts, u32::to_le_bytes),
    );
    write(out, "trie_nodes.bin", &le(&built.nodes, node_record));
    write(out, "trie_labels.bin", &built.labels);
    write(out, "prefixes.bin", &le(&built.prefixes, u16::to_le_bytes));
    let splits: Vec<u16> = built
        .splits
        .iter()
        .flat_map(|&split| <[u16; 2]>::from(split))
        .collect();
    write(out, "splits.bin", &le(&splits, u16::to_le_bytes));
    write(out, "pairs.bin", &le(&built.pairs, u16::to_le_bytes));
}
