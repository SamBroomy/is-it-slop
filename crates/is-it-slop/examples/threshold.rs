//! Latency by document count for the compiled backend, and its cold start, as CSV on stdout.
//!
//! ```sh
//! cargo run --release -p is-it-slop --example threshold                  # sweep
//! cargo run --release -p is-it-slop --example threshold -- cold-default  # first call, default policy
//! cargo run --release -p is-it-slop --example threshold -- cold-device   # first call, forced onto the device
//! ```
//!
//! The sweep times each count under the default policy (an accelerated build runs small calls on
//! the CPU) and forced onto the primary device, so the two curves show where the device starts to
//! win. Run it once per backend feature, on a quiet machine: `just inference::threshold`.

use std::time::Instant;

use is_it_slop::{
    BACKEND, Detector,
    tuning::{Concurrency, Strategy},
};

const CORPUS: &str = include_str!("../benches/corpus.jsonl");
const COUNTS: [usize; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];
const REPEATS: usize = 7;

fn texts() -> Vec<String> {
    CORPUS
        .lines()
        .map(|line| {
            let row: serde_json::Value = serde_json::from_str(line).expect("corpus row");
            row["text"].as_str().expect("text").to_owned()
        })
        .collect()
}

fn time_ms(detector: &Detector, docs: &[String]) -> f64 {
    let start = Instant::now();
    let results = detector.analyze_each(docs);
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    assert!(results.iter().all(Result::is_ok));
    elapsed
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() {
    let corpus = texts();
    let device = Detector::new().with_strategy(Strategy::new(64, Concurrency::Sequential));
    match std::env::args().nth(1).as_deref() {
        Some("cold-default") => println!(
            "{BACKEND},cold-default,1,{:.1}",
            time_ms(&Detector::new(), &corpus[..1])
        ),
        Some("cold-device") => println!(
            "{BACKEND},cold-device,1,{:.1}",
            time_ms(&device, &corpus[..1])
        ),
        _ => {
            println!("backend,mode,documents,ms");
            for (mode, detector) in [("default", Detector::new()), ("device", device)] {
                for &n in &COUNTS {
                    let docs: Vec<String> = corpus.iter().cycle().take(n).cloned().collect();
                    time_ms(&detector, &docs);
                    let runs = (0..REPEATS).map(|_| time_ms(&detector, &docs)).collect();
                    println!("{BACKEND},{mode},{n},{:.2}", median(runs));
                }
            }
        }
    }
}
