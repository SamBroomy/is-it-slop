//! The embedded tokenizer must agree id for id with the Hugging Face `joint-32k` tokenizer the
//! model is trained with. The fixture holds that tokenizer's ids for texts chosen to hit the
//! pre-tokenization edge cases: contractions, case boundaries, digit runs, whitespace runs and
//! look-ahead, newlines, scripts, combining marks and emoji.

use is_it_slop_preprocessing::pre_processor::{
    TokenId, VOCAB_SIZE, decode, token_bytes, tokenize_one,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Golden {
    text: String,
    ids: Vec<u32>,
}

#[test]
fn matches_the_huggingface_tokenizer() {
    let golden: Vec<Golden> =
        serde_json::from_str(include_str!("fixtures/joint_32k_golden.json")).unwrap();
    assert!(golden.len() >= 40);
    for Golden { text, ids } in golden {
        let got: Vec<u32> = tokenize_one(&text).into_iter().map(u32::from).collect();
        assert_eq!(got, ids, "text {text:?}");
    }
}

#[test]
fn every_token_encodes_back_to_itself() {
    // Also catches dictionary hash collisions, which would make a token unfindable.
    let all: Vec<TokenId> = (0..u16::MAX).filter_map(TokenId::new).collect();
    assert_eq!(all.len(), VOCAB_SIZE);
    for id in all {
        let bytes = token_bytes(id);
        assert_eq!(decode(&[id]), bytes);
        if let Ok(text) = std::str::from_utf8(bytes) {
            let tokens = tokenize_one(text);
            assert_eq!(decode(&tokens), bytes, "token {id} {text:?} round trip");
        }
    }
}
