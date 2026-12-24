//! Golden outputs of the inference pipeline: the shipped model's document and chunk
//! probabilities and token shares for a fixed set of real documents, recorded in
//! `fixtures/inference_golden.json`.
//!
//! Any change to encoding, batching or padding must reproduce these to within `TOLERANCE`.
//! Regenerate deliberately, and only when the model artifacts change:
//!
//! ```text
//! IS_IT_SLOP_UPDATE_GOLDEN=1 cargo test -p is-it-slop --test inference_golden
//! ```

#[expect(
    dead_code,
    reason = "the golden test names its backend through `concrete_backend`"
)]
mod common;

use std::path::PathBuf;

use is_it_slop::{Analysis, Backend, Chunk, Detector, tuning::Strategy};
use is_it_slop_preprocessing::pre_processor::tokenize;

/// The goldens come from the CPU backend (F32). F32 GPUs sum in a different order and drift by
/// ~1e-4; F16 GPUs (WGPU/Vulkan/Metal) drift up to ~4e-3 on unsaturated chunks.
fn tolerance_for(backend: Backend) -> f32 {
    match backend {
        Backend::Flex => 1e-5,
        Backend::Wgpu | Backend::Vulkan | Backend::Metal => 5e-3,
        Backend::Auto => unreachable!("golden test resolves a concrete backend"),
        _ => 1e-3,
    }
}

/// Chunk counts the corpus is sampled at; each is served by the nearest real document whose
/// scores are least saturated.
const TARGET_CHUNKS: [usize; 7] = [1, 2, 4, 7, 8, 9, 12];

/// A probability this close to 0 or 1 cannot register a regression at the CPU tolerance: a shift
/// of several logits moves it by less than the tolerance, so such cases are avoided when selecting.
const SATURATED: f32 = 1e-3;

#[derive(serde::Serialize, serde::Deserialize)]
struct Golden {
    cases: Vec<Case>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Case {
    name: String,
    text: String,
    doc_ai_probability: f32,
    chunk_ai_probabilities: Vec<f32>,
    token_count: usize,
    ai_share: f32,
    ai_assisted_share: f32,
    human_share: f32,
}

#[derive(serde::Deserialize)]
struct Record {
    text: String,
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inference_golden.json")
}

/// The documents the golden covers: real corpus documents at a spread of chunk counts, two of
/// them concatenated for a many-window document, one whose token count leaves a runt tail for
/// the `min_fill` rule to drop, and the degenerate inputs.
fn select_texts(predictor: &Detector) -> Vec<(String, String)> {
    let corpus: Vec<String> = include_str!("../benches/corpus.jsonl")
        .lines()
        .map(|l| {
            serde_json::from_str::<Record>(l)
                .expect("corpus record")
                .text
        })
        .collect();
    let chunks_of = |text: &str| predictor.analyze(text).map_or(0, |a| a.chunk_count());
    // How many chunk scores of `text` sit away from 0 and 1, i.e. could register a regression.
    let live_chunks = |text: &str| {
        predictor
            .analyze(text)
            .expect("analyze")
            .chunks()
            .iter()
            .filter(|chunk| {
                let p = chunk.ai_probability();
                p > SATURATED && p < 1.0 - SATURATED
            })
            .count()
    };
    let docs: Vec<(usize, usize)> = corpus
        .iter()
        .map(|t| (chunks_of(t), live_chunks(t)))
        .collect();

    let mut cases = Vec::new();
    for target in TARGET_CHUNKS {
        // The liveliest single document at exactly this count; if every one is saturated (or
        // there is none), join two live documents whose combined chunking lands on the count.
        let mut best: Option<(usize, String, String)> = (0..corpus.len())
            .filter(|&i| docs[i].0 == target)
            .max_by_key(|&i| docs[i].1)
            .map(|i| (docs[i].1, format!("chunks_{target}"), corpus[i].clone()));
        if best.as_ref().is_none_or(|(live, _, _)| *live == 0) {
            let live: Vec<usize> = (0..corpus.len()).filter(|&i| docs[i].1 > 0).collect();
            let mut joins: Vec<(usize, String)> = Vec::new();
            for (n, &a) in live.iter().enumerate() {
                for &b in &live[n + 1..] {
                    let sum = docs[a].0 + docs[b].0;
                    if sum < target.saturating_sub(1) || sum > target + 1 {
                        continue;
                    }
                    let text = format!("{}\n\n{}", corpus[a], corpus[b]);
                    if chunks_of(&text) == target {
                        joins.push((docs[a].1 + docs[b].1, text));
                    }
                }
            }
            joins.sort_by_key(|(live, _)| std::cmp::Reverse(*live));
            for (_, text) in joins.into_iter().take(4) {
                let live = live_chunks(&text);
                if best
                    .as_ref()
                    .is_none_or(|(best_live, _, _)| live > *best_live)
                {
                    best = Some((live, format!("chunks_{target}_joined"), text));
                }
            }
        }
        let (live, name, text) = best.expect("a document or join at this chunk count");
        assert!(live > 0, "{name}: every chunk score is saturated");
        cases.push((name, text));
    }

    let mut by_len: Vec<&String> = corpus.iter().collect();
    by_len.sort_by_key(|t| std::cmp::Reverse(t.len()));
    let joined = format!("{}\n\n{}\n\n{}", by_len[0], by_len[1], by_len[2]);
    cases.push((format!("chunks_{}_joined", chunks_of(&joined)), joined));

    // A token count just past a chunk boundary: the tail is below min_fill (10% of 256) and
    // dropped, so the last real chunk ends before the text does. Liveliest such document.
    let chunk_size = 256;
    let runt = (0..corpus.len())
        .filter(|&i| {
            let n = tokenize(&[corpus[i].as_str()])[0].len();
            n > chunk_size && (1..26).contains(&(n % chunk_size))
        })
        .max_by_key(|&i| docs[i].1)
        .expect("a corpus document with a runt tail");
    cases.push(("runt_tail".to_owned(), corpus[runt].clone()));

    cases.push(("short".to_owned(), "Short text.".to_owned()));
    cases.push(("padded".to_owned(), "  Short text.  ".to_owned()));
    // Non-blank, but the cleaner strips it to nothing: the all-pad, slot-0-only grid.
    cases.push(("cleans_to_nothing".to_owned(), "\"\"".to_owned()));
    cases
}

fn record(predictor: &Detector) -> Golden {
    let cases = select_texts(predictor)
        .into_iter()
        .map(|(name, text)| {
            let prediction = predictor.analyze(&text).expect("analyze");
            let shares = prediction.shares();
            Case {
                name,
                token_count: prediction.token_count(),
                ai_share: shares.ai(),
                ai_assisted_share: shares.ai_assisted(),
                human_share: shares.human(),
                doc_ai_probability: prediction.ai_probability(),
                chunk_ai_probabilities: prediction
                    .chunks()
                    .iter()
                    .map(Chunk::ai_probability)
                    .collect(),
                text,
            }
        })
        .collect();
    Golden { cases }
}

fn assert_matches(case: &Case, got: &Analysis<'_>, how: &str, tolerance: f32) {
    let doc = got.ai_probability();
    assert!(
        (doc - case.doc_ai_probability).abs() <= tolerance,
        "{} via {how}: document {doc} vs golden {}",
        case.name,
        case.doc_ai_probability
    );
    let chunks: Vec<f32> = got.chunks().iter().map(Chunk::ai_probability).collect();
    assert_eq!(
        chunks.len(),
        case.chunk_ai_probabilities.len(),
        "{} via {how}: chunk count",
        case.name
    );
    for (i, (got, want)) in chunks.iter().zip(&case.chunk_ai_probabilities).enumerate() {
        assert!(
            (got - want).abs() <= tolerance,
            "{} via {how}: chunk {i} {got} vs golden {want}",
            case.name
        );
    }
    assert_eq!(
        got.token_count(),
        case.token_count,
        "{} via {how}: token count",
        case.name
    );
    // A share is a count over the tokens, so it moves in steps of 1 / token_count: a token that
    // crosses a threshold by rounding noise is allowed, a different split is not.
    let step = 1.0 / f32::from(u16::try_from(case.token_count.max(1)).unwrap_or(u16::MAX));
    let shares = got.shares();
    for (name, got, want) in [
        ("ai", shares.ai(), case.ai_share),
        ("ai_assisted", shares.ai_assisted(), case.ai_assisted_share),
        ("human", shares.human(), case.human_share),
    ] {
        assert!(
            (got - want).abs() <= 2.0 * step + tolerance,
            "{} via {how}: {name} share {got} vs golden {want}",
            case.name
        );
    }
}

#[test]
fn shipped_model_reproduces_the_golden_outputs() {
    // Every golden call runs straight on the backend under test: on a device, a GPU failure must
    // fail the test, and small calls must not take the CPU routing path.
    let backend = common::concrete_backend();
    let predictor = Detector::new()
        .with_backend(backend)
        .expect("the backend under test is available");
    let predictor = if backend == Backend::Flex {
        predictor
    } else {
        predictor
            .with_cpu_fallback(is_it_slop::CpuFallback::Disabled)
            .with_strategy(Strategy::host_default())
    };
    let path = fixture_path();

    if std::env::var_os("IS_IT_SLOP_UPDATE_GOLDEN").is_some() {
        // Flex is the reference numerics; a GPU selection must not re-record the truth.
        assert_eq!(
            predictor.backend_info().backend,
            Backend::Flex,
            "regenerate the golden on the Flex backend only (set IS_IT_SLOP_BACKEND=flex)"
        );
        let golden = record(&predictor);
        let mut json = serde_json::to_string_pretty(&golden).unwrap();
        json.push('\n');
        std::fs::write(&path, json).unwrap();
        eprintln!("wrote {} cases to {}", golden.cases.len(), path.display());
        return;
    }

    let golden: Golden = serde_json::from_str(
        &std::fs::read_to_string(&path)
            .expect("fixture present; regenerate with IS_IT_SLOP_UPDATE_GOLDEN=1"),
    )
    .expect("fixture parses");
    assert!(golden.cases.len() >= 10, "fixture looks truncated");

    let tolerance = tolerance_for(backend);

    // One at a time.
    for case in &golden.cases {
        let got = predictor.analyze(&case.text).expect("analyze");
        assert_matches(case, &got, "analyze", tolerance);
    }

    // All together, both batch entry points, in input order.
    let texts: Vec<&str> = golden.cases.iter().map(|c| c.text.as_str()).collect();
    let batch = predictor.analyze_batch(&texts).expect("analyze_batch");
    for (case, got) in golden.cases.iter().zip(&batch) {
        assert_matches(case, got, "analyze_batch", tolerance);
    }
    let each = predictor.analyze_each(&texts);
    for (case, got) in golden.cases.iter().zip(&each) {
        assert_matches(
            case,
            got.as_ref().expect("analyze_each"),
            "analyze_each",
            tolerance,
        );
    }
    // Explicitly select the primary backend's policy for the whole batch as well.
    let primary = predictor
        .clone()
        .with_strategy(Strategy::host_default())
        .analyze_each(&texts);
    for (case, got) in golden.cases.iter().zip(&primary) {
        assert_matches(
            case,
            got.as_ref().expect("analyze_each with strategy"),
            "with_strategy(default)",
            tolerance,
        );
    }
}
