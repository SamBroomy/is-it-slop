//! Builds the `joint-32k` byte-pair automaton once, at compile time, and serializes it to
//! `OUT_DIR`. Building it at startup instead costs ~55 ms per process; loading it costs ~2 ms.

use std::{
    env,
    fs::File,
    io::{BufWriter, Read},
    path::PathBuf,
};

use bpe::byte_pair_encoding::{BytePairEncoding, read_tiktoken};
use serde::Serialize;

const DICTIONARY_PATH: &str = "assets/joint-32k.tiktoken.gz";

/// A hash factor under which no two `joint-32k` tokens collide, found once with
/// `find_hash_factor_for_dictionary`. Pinned so the serialized automaton is reproducible; a
/// different dictionary needs a new factor.
const HASH_FACTOR: u64 = 8_950_938_444_818_179_001;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={DICTIONARY_PATH}");

    let gzipped = std::fs::read(DICTIONARY_PATH).expect("the joint-32k dictionary is present");
    let mut dictionary = String::new();
    flate2::read::GzDecoder::new(&gzipped[..])
        .read_to_string(&mut dictionary)
        .expect("the joint-32k dictionary decompresses");
    let tokens = read_tiktoken(&dictionary).expect("the joint-32k dictionary is tiktoken");

    let bpe = BytePairEncoding::from_dictionary(tokens, Some(HASH_FACTOR));
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("joint-32k.bpe");
    let mut writer = rmp_serde::Serializer::new(BufWriter::new(
        File::create(out).expect("OUT_DIR is writable"),
    ));
    bpe.serialize(&mut writer)
        .expect("the automaton serializes");
}
