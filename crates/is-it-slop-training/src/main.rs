//! Score a trained model on the dataset splits and check its calibration.
//!
//! Training happens in `PyTorch` (`python/training`). This tool reruns the shipped model, or a
//! candidate bundle written by `training export`, in Burn, so what the Rust crate will do on a
//! split can be checked before the bundle is committed:
//!
//! ```sh
//! cargo run --release -p is-it-slop-training -- evaluate --data-dir data/5.0.0
//! cargo run --release -p is-it-slop-training -- evaluate --data-dir data/5.0.0 \
//!     --bundle-dir /tmp/candidate --splits validation,test --scores-dir /tmp/scores
//! ```
//!
//! For each split it prints the AUC, the metrics at the bundle's own classification threshold,
//! and the temperature and threshold a refit on that split would pick, which is how a stale
//! calibration shows up. The cross-check of Burn against `PyTorch` logits is the ignored test in
//! `crates/is-it-slop-model/tests/conv_lex_parity.rs`.

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use burn::tensor::Device;
use clap::{Parser, Subcommand};
use is_it_slop_model::{ConvLex, ConvLexConfig, pretrained};
use is_it_slop_preprocessing::encoder::{DocumentEncoder, TextCleaning};
use is_it_slop_training::{
    data::{SplitData, read_split},
    evaluation::{fit_temperature, roc_auc, score, threshold_at_best_f1},
};

/// Documents per forward pass.
const BATCH: usize = 256;

#[derive(Parser, Debug)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Score splits and report AUC, metrics at the bundle's threshold, and a calibration refit.
    Evaluate(EvaluateArgs),
}

#[derive(clap::Args, Debug)]
struct EvaluateArgs {
    /// Directory holding the split parquets.
    #[arg(long)]
    data_dir: PathBuf,
    /// Splits to score, comma separated.
    #[arg(long, value_delimiter = ',', default_value = "validation,test,holdout")]
    splits: Vec<String>,
    /// A bundle written by `training export`; the model embedded in the crate if absent.
    #[arg(long)]
    bundle_dir: Option<PathBuf>,
    /// Rows per split, for smoke runs (a stride sample, since the parquets are grouped by label).
    #[arg(long)]
    limit: Option<usize>,
    /// Also write `<split>.scores.txt`: one calibrated AI probability per row, in row order.
    #[arg(long)]
    scores_dir: Option<PathBuf>,
}

/// A model with the encoder and decision contract that go with it.
struct Bundle {
    model: ConvLex,
    encoder: DocumentEncoder,
    temperature: f64,
    threshold: f32,
}

#[derive(serde::Deserialize)]
struct Calibration {
    temperature: f64,
    classification_threshold: f32,
}

impl Bundle {
    /// The model embedded in `is-it-slop-model`.
    fn shipped(device: &Device) -> Result<Self> {
        Ok(Self {
            model: pretrained::load(device),
            encoder: curated_encoder(pretrained::ENCODER_CONFIG)?,
            temperature: f64::from(pretrained::CALIBRATION_TEMPERATURE),
            threshold: pretrained::CLASSIFICATION_THRESHOLD,
        })
    }

    /// A bundle directory: `model.f16.safetensors` (or `model.safetensors`) and the three JSON
    /// files.
    fn from_dir(dir: &Path, device: &Device) -> Result<Self> {
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .with_context(|| format!("reading {name} from {}", dir.display()))
        };
        let config: ConvLexConfig =
            serde_json::from_str(&read("model_config.json")?).context("model_config.json")?;
        let weights = ["model.f16.safetensors", "model.safetensors"]
            .iter()
            .find_map(|name| std::fs::read(dir.join(name)).ok())
            .with_context(|| format!("no model weights in {}", dir.display()))?;
        let calibration: Calibration =
            serde_json::from_str(&read("calibration.json")?).context("calibration.json")?;
        Ok(Self {
            model: config.load_pytorch(&weights, device)?,
            encoder: curated_encoder(&read("encoder_config.json")?)?,
            temperature: calibration.temperature,
            threshold: calibration.classification_threshold,
        })
    }
}

/// The bundle's encoder with cleaning off: the curated splits are already cleaned.
fn curated_encoder(config_json: &str) -> Result<DocumentEncoder> {
    Ok(DocumentEncoder::from_bundle(config_json)
        .context("loading the bundle's encoder")?
        .with_cleaning(TextCleaning::Off))
}

fn load(data_dir: &Path, limit: Option<usize>, name: &str) -> Result<SplitData> {
    let mut split = read_split(&data_dir.join(format!("{name}.parquet")))
        .with_context(|| format!("reading the {name} split"))?;
    if let Some(limit) = limit
        && limit < split.len()
    {
        let len = split.len();
        split.texts = (0..limit)
            .map(|i| std::mem::take(&mut split.texts[i * len / limit]))
            .collect();
        split.labels = (0..limit).map(|i| split.labels[i * len / limit]).collect();
    }
    Ok(split)
}

/// The raw document logits of `split`, one per row.
fn logits(bundle: &Bundle, split: &SplitData, device: &Device) -> Vec<f32> {
    use burn::tensor::{Int, Tensor};

    let (chunks, size) = (bundle.encoder.max_chunks(), bundle.encoder.chunk_size());
    let encoded = bundle.encoder.encode_batch(&split.texts, &split.labels);
    let mut out = Vec::with_capacity(encoded.len());
    for docs in encoded.chunks(BATCH) {
        let ids: Vec<i64> = docs
            .iter()
            .flat_map(|doc| doc.ids.iter().map(|&id| i64::from(id)))
            .collect();
        let ids =
            Tensor::<1, Int>::from_ints(ids.as_slice(), device).reshape([docs.len(), chunks, size]);
        out.extend(
            bundle
                .model
                .forward(ids)
                .doc_logits
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("logits are readable as f32"),
        );
    }
    out
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the temperature is a small positive scalar"
)]
fn calibrated(logits: &[f32], temperature: f64) -> Vec<f32> {
    let t = temperature as f32;
    logits
        .iter()
        .map(|z| 1.0 / (1.0 + (-z / t).exp()))
        .collect()
}

fn evaluate(args: &EvaluateArgs) -> Result<()> {
    let device = Device::flex();
    let bundle = match &args.bundle_dir {
        Some(dir) => Bundle::from_dir(dir, &device)?,
        None => Bundle::shipped(&device)?,
    };
    println!(
        "temperature {:.4}, threshold {:.4}",
        bundle.temperature, bundle.threshold
    );
    if let Some(dir) = &args.scores_dir {
        std::fs::create_dir_all(dir)?;
    }
    for name in &args.splits {
        let split = load(&args.data_dir, args.limit, name)?;
        let logits = logits(&bundle, &split, &device);
        let probs = calibrated(&logits, bundle.temperature);

        let metrics = score(&split.labels, &probs, bundle.threshold);
        let refit_t = fit_temperature(&split.labels, &logits);
        let refit_threshold = threshold_at_best_f1(&split.labels, &calibrated(&logits, refit_t));
        println!(
            "{name}: {} rows, AUC {:.4}\n  at the bundle's threshold: {}\n  refit on this split: temperature {refit_t:.4}, best-F1 threshold {refit_threshold:.4}",
            split.len(),
            roc_auc(&split.labels, &logits),
            serde_json::to_string(&metrics)?,
        );

        if let Some(dir) = &args.scores_dir {
            let mut body = String::new();
            for p in &probs {
                writeln!(body, "{p}")?;
            }
            let path = dir.join(format!("{name}.scores.txt"));
            std::fs::write(&path, body).with_context(|| format!("writing {}", path.display()))?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().init();
    match Cli::parse().command {
        Command::Evaluate(args) => evaluate(&args),
    }
}
