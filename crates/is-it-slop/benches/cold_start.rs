//! Time to the first result in a fresh process, on the compiled backend.
//!
//! Criterion warms up and loops inside one process, so it cannot see start-up costs: loading the
//! model and, on an accelerated build, opening the device and compiling kernels. This bench
//! re-runs itself once per sample and times the first `analyze_each` call in the child:
//!
//! - `default`: one document under the backend's default policy (an accelerated build runs this on
//!   the CPU, so it is the latency a caller sees without waiting for the device).
//! - `device`: one document forced onto the device.
//! - `device_batch`: 64 documents forced onto the device.
//!
//! Prints the median, minimum and maximum in ms. Run on a quiet machine, once per backend feature:
//! `just inference::threshold`.

use std::{process::Command, time::Instant};

use is_it_slop::{
    BACKEND, Detector,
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

/// The first call of a fresh process, in ms.
fn child(mode: &str) -> f64 {
    let (detector, n) = match mode {
        "default" => (Detector::new(), 1),
        "device" => (Detector::new().with_strategy(default_strategy()), 1),
        "device_batch" => (
            Detector::new().with_strategy(Strategy::new(64, Concurrency::Sequential)),
            64,
        ),
        other => panic!("unknown mode {other}"),
    };
    let docs = documents(n);
    let start = Instant::now();
    let results = detector.analyze_each(&docs);
    let elapsed = start.elapsed();
    assert!(results.iter().all(Result::is_ok), "every document scores");
    elapsed.as_secs_f64() * 1e3
}

fn parent(samples: usize) {
    let exe = std::env::current_exe().expect("current exe");
    println!("{BACKEND}: first call in a fresh process, ms (median, min, max of {samples})");
    for mode in ["default", "device", "device_batch"] {
        let mut times: Vec<f64> = (0..samples)
            .map(|_| {
                let out = Command::new(&exe)
                    .args([CHILD, mode])
                    .output()
                    .expect("spawn child");
                assert!(out.status.success(), "child failed: {out:?}");
                String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .parse()
                    .expect("child prints its time")
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "  {mode:<13} {:>9.1} {:>9.1} {:>9.1}",
            times[times.len() / 2],
            times[0],
            times[times.len() - 1]
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(at) = args.iter().position(|arg| arg == CHILD) {
        println!("{:.2}", child(&args[at + 1]));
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
