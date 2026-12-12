//! Smoke test against a real released split. Ignored by default because the parquets are not in
//! git; run with the data directory:
//!
//! ```sh
//! IS_IT_SLOP_DATA=/path/to/repo/data/6.0.0 cargo test -p is-it-slop-eval -- --ignored
//! ```

use is_it_slop_eval::data::read_split;

#[test]
#[ignore = "needs the released data parquets"]
fn reads_a_real_split() {
    let dir = std::env::var("IS_IT_SLOP_DATA").expect("set IS_IT_SLOP_DATA to the split directory");
    let split = read_split(
        std::path::Path::new(&dir)
            .join("validation.parquet")
            .as_path(),
    )
    .expect("read validation split");

    assert!(!split.is_empty(), "the validation split has rows");
    let ai = split.labels.iter().filter(|&&l| l > 0.5).count();
    assert!(0 < ai && ai < split.len(), "both classes are present");
    assert!(split.texts.iter().take(100).any(|t| !t.trim().is_empty()));
}
