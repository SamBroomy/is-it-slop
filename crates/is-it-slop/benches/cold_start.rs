//! Time to the first result in a fresh process, on the compiled backend.
//!
//! Criterion warms up and loops inside one process, so it cannot see start-up costs: loading the
//! model and, on an accelerated build, opening the device and compiling kernels. This bench
//! re-runs itself once per sample and times the first `analyze_each` call in the child:
//!
//! - `default`: one document under the backend's default policy (an accelerated build runs this on
//!   the CPU, so it is the latency a caller sees without waiting for the device).
//! - `device`: one document on the device (the backend named).
//! - `device_batch`: 64 documents on the device.
//!
//! The child makes the same call twice. The first call pays for start-up (model load, and on an
//! accelerated build device open, weight upload and kernel compile); the second is the warm cost,
//! so their difference is the start-up cost of that path. Comparing it between a CPU build and a
//! GPU build gives how much longer the GPU takes to get going. Prints medians in ms. Run on a quiet
//! machine, once per backend feature: `just inference::threshold`.

#[path = "../tests/common/mod.rs"]
mod common;

use std::{num::NonZeroUsize, process::Command, time::Instant};

use is_it_slop::{
    Detector,
    tuning::{Concurrency, Strategy, default_strategy},
};

const CORPUS: &str = include_str!("corpus.jsonl");
const SAMPLES: usize = 7;
const CHILD: &str = "--cold-start-child";

fn documents(n: usize) -> Vec<String> {
    CORPUS
        .lines()
        .cycle()
        .take(n)
        .map(|line| {
            let row: serde_json::Value = serde_json::from_str(line).expect("corpus row");
            row["text"].as_str().expect("text").to_owned()
        })
        .collect()
}

/// A detector on the device itself, never Flex.
fn on_device() -> Detector {
    Detector::new()
        .with_backend(common::concrete_backend())
        .expect("the backend under test")
}

/// The first and second call of a fresh process, in ms.
fn child(mode: &str) -> (f64, f64) {
    let (detector, n) = match mode {
        "default" => (common::detector(), 1),
        "device" => (on_device().with_strategy(default_strategy()), 1),
        "device_batch" => (
            on_device().with_strategy(Strategy::new(
                NonZeroUsize::new(64).expect("non-zero"),
                Concurrency::Sequential,
            )),
            64,
        ),
        other => panic!("unknown mode {other}"),
    };
    let docs = documents(n);
    let call = || {
        let start = Instant::now();
        let results = detector.analyze_each(&docs);
        let elapsed = start.elapsed();
        assert!(results.iter().all(Result::is_ok), "every document scores");
        elapsed.as_secs_f64() * 1e3
    };
    let first = call();
    (first, call())
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn parent(samples: usize) {
    let exe = std::env::current_exe().expect("current exe");
    let backend = common::detector().backend_info().backend;
    println!(
        "{}, fresh process, ms (median of {samples})",
        backend.as_str()
    );
    println!(
        "  {:<13} {:>9} {:>9} {:>9}",
        "", "first", "second", "start-up"
    );
    // On a CPU build the device is the CPU, so only the default call means anything.
    let modes: &[&str] = if cfg!(accelerated) {
        &["default", "device", "device_batch"]
    } else {
        &["default"]
    };
    for &mode in modes {
        let (first, second): (Vec<f64>, Vec<f64>) = (0..samples)
            .map(|_| {
                let out = Command::new(&exe)
                    .args([CHILD, mode])
                    .output()
                    .expect("spawn child");
                assert!(out.status.success(), "child failed: {out:?}");
                let text = String::from_utf8_lossy(&out.stdout);
                let (a, b) = text.trim().split_once(' ').expect("child prints two times");
                (
                    a.parse::<f64>().expect("first"),
                    b.parse::<f64>().expect("second"),
                )
            })
            .unzip();
        let (first, second) = (median(first), median(second));
        println!(
            "  {mode:<13} {first:>9.1} {second:>9.1} {:>9.1}",
            first - second
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(at) = args.iter().position(|arg| arg == CHILD) {
        let (first, second) = child(&args[at + 1]);
        println!("{first:.2} {second:.2}");
        return;
    }
    // `cargo test` runs this target without `--bench`: one sample is a smoke test.
    let samples = if args.iter().any(|arg| arg == "--bench") {
        SAMPLES
    } else {
        1
    };
    parent(samples);
}
