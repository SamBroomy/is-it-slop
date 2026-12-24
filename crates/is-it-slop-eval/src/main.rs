//! Score a trained model on the dataset splits and check its calibration.
//!
//! Training happens in `PyTorch` (`python/training`). This tool reruns the shipped model, or a
//! candidate bundle written by `training export`, in Burn, so what the Rust crate will do on a
//! split can be checked before the bundle is committed:
//!
//! ```sh
//! cargo run --release -p is-it-slop-eval -- evaluate --data-dir data/7.0.0
//! cargo run --release -p is-it-slop-eval -- evaluate --data-dir data/7.0.0 \
//!     --bundle-dir /tmp/candidate --splits validation,test --scores-dir /tmp/scores
//! ```
//!
//! For each split it prints the AUC, the metrics at the bundle's own classification threshold,
//! and the single global temperature and threshold a refit on that split would pick, which is how
//! a stale calibration shows up. The cross-check of Burn against `PyTorch` logits is the ignored
//! test in `crates/is-it-slop-model/tests/conv_lex_parity.rs`.

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use burn::tensor::{Device, FloatDType};
use clap::{Parser, Subcommand, ValueEnum};
use is_it_slop_eval::{
    data::{SplitData, read_split},
    evaluation::{fit_temperature, roc_auc, score, threshold_at_best_f1},
};
use is_it_slop_model::{
    ConvLex, ConvLexConfig,
    pretrained::{self, LengthTemperature},
};
use is_it_slop_preprocessing::encoder::{DocumentEncoder, MAX_CHUNKS_PER_DOCUMENT, TextCleaning};

/// Documents per forward pass.
const BATCH: usize = 256;
/// Padded token positions per forward pass, which bounds memory when long documents share one.
const MAX_TOKEN_POSITIONS_PER_PASS: usize = 262_144;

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

#[derive(ValueEnum, Clone, Copy, Debug)]
enum ComputeDType {
    F32,
    F16,
    Bf16,
}

impl From<ComputeDType> for FloatDType {
    fn from(dtype: ComputeDType) -> Self {
        match dtype {
            ComputeDType::F32 => Self::F32,
            ComputeDType::F16 => Self::F16,
            ComputeDType::Bf16 => Self::BF16,
        }
    }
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
    /// Rows per split, for smoke runs (an even stride through the file).
    #[arg(long)]
    limit: Option<usize>,
    /// Also write `<split>.scores.txt`: one calibrated AI probability per row, in row order.
    #[arg(long)]
    scores_dir: Option<PathBuf>,
    /// Floating-point precision to run the model in.
    #[arg(long, value_enum, default_value_t = ComputeDType::F32)]
    dtype: ComputeDType,
    /// Run on CUDA device 0 instead of Flex (requires `--features cuda`).
    #[arg(long)]
    cuda: bool,
}

/// A model with the encoder and decision contract that go with it.
struct Bundle {
    model: ConvLex,
    encoder: DocumentEncoder,
    calibration: Calibration,
}

/// The document-level part of `calibration.json`.
#[derive(serde::Deserialize)]
#[serde(from = "CalibrationJson")]
struct Calibration {
    temperature: LengthTemperature,
    doc_ai_threshold: f32,
    doc_human_threshold: f32,
}

/// [`Calibration`] as `calibration.json` spells it.
#[derive(serde::Deserialize)]
struct CalibrationJson {
    temperature: f32,
    length_temperature_coeff: f32,
    doc_ai_threshold: f32,
    doc_human_threshold: f32,
}

impl From<CalibrationJson> for Calibration {
    fn from(json: CalibrationJson) -> Self {
        Self {
            temperature: LengthTemperature {
                base: json.temperature,
                coeff: json.length_temperature_coeff,
            },
            doc_ai_threshold: json.doc_ai_threshold,
            doc_human_threshold: json.doc_human_threshold,
        }
    }
}

impl Bundle {
    /// The model embedded in `is-it-slop-model`.
    fn shipped(device: &Device, dtype: FloatDType) -> Result<Self> {
        Ok(Self {
            model: pretrained::try_load(device, dtype)?,
            encoder: curated_encoder(pretrained::ENCODER_CONFIG)?,
            calibration: Calibration {
                temperature: pretrained::LENGTH_TEMPERATURE,
                doc_ai_threshold: pretrained::DOC_AI_THRESHOLD,
                doc_human_threshold: pretrained::DOC_HUMAN_THRESHOLD,
            },
        })
    }

    /// A bundle directory: `model.f16.safetensors` (or `model.safetensors`) and the three JSON
    /// files.
    fn from_dir(dir: &Path, device: &Device, dtype: FloatDType) -> Result<Self> {
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .with_context(|| format!("reading {name} from {}", dir.display()))
        };
        let config: ConvLexConfig =
            serde_json::from_str(&read("model_config.json")?).context("model_config.json")?;
        let weights = match std::fs::read(dir.join("model.f16.safetensors")) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                std::fs::read(dir.join("model.safetensors"))
            }
            other => other,
        }
        .with_context(|| format!("reading model weights from {}", dir.display()))?;
        let calibration: Calibration =
            serde_json::from_str(&read("calibration.json")?).context("calibration.json")?;
        Ok(Self {
            model: config.load_pytorch(&weights, device, dtype)?,
            encoder: curated_encoder(&read("encoder_config.json")?)?,
            calibration,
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

/// The raw document logits of `split` and the token count of each document, one per row.
///
/// Every chunk of a document is scored, up to the same cap inference applies, so long documents
/// get the result the crate would give them.
fn logits(bundle: &Bundle, split: &SplitData, device: &Device) -> (Vec<f32>, Vec<usize>) {
    use burn::tensor::{Int, Tensor};

    let size = bundle.encoder.chunk_size();
    let pad = bundle.encoder.pad_id();
    let mut encoded = bundle.encoder.encode_batch_chunks(&split.texts);
    for ids in &mut encoded {
        ids.truncate(MAX_CHUNKS_PER_DOCUMENT * size);
    }
    let tokens = encoded
        .iter()
        .map(|ids| ids.iter().filter(|&&id| id != pad).count())
        .collect();

    // Shortest first, so the documents of one pass pad to similar lengths.
    let mut order: Vec<usize> = (0..encoded.len()).collect();
    order.sort_by_key(|&row| encoded[row].len());
    let mut out = vec![0.0; encoded.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len()
            && end - start < BATCH
            && (end + 1 - start) * encoded[order[end]].len() <= MAX_TOKEN_POSITIONS_PER_PASS
        {
            end += 1;
        }
        let group = &order[start..end];
        let width = encoded[group[group.len() - 1]].len();
        let mut ids = vec![i64::from(pad); group.len() * width];
        for (slot, &row) in group.iter().enumerate() {
            for (to, &id) in ids[slot * width..].iter_mut().zip(&encoded[row]) {
                *to = i64::from(id);
            }
        }
        let ids = Tensor::<1, Int>::from_ints(ids.as_slice(), device).reshape([
            group.len(),
            width / size,
            size,
        ]);
        let doc_logits = bundle
            .model
            .forward(ids)
            .doc_logits
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("logits are readable as f32");
        for (&row, logit) in group.iter().zip(doc_logits) {
            out[row] = logit;
        }
        start = end;
    }
    (out, tokens)
}

/// `sigmoid(logit / temperature)` for each logit, with the temperature chosen per row.
fn calibrated(logits: &[f32], temperature: impl Fn(usize) -> f32) -> Vec<f32> {
    logits
        .iter()
        .enumerate()
        .map(|(row, z)| 1.0 / (1.0 + (-z / temperature(row)).exp()))
        .collect()
}

fn evaluate(args: &EvaluateArgs) -> Result<()> {
    let dtype = FloatDType::from(args.dtype);
    let device = if args.cuda {
        #[cfg(feature = "cuda")]
        {
            Device::cuda(0)
        }
        #[cfg(not(feature = "cuda"))]
        {
            anyhow::bail!("--cuda requires compiling is-it-slop-eval with `--features cuda`");
        }
    } else {
        Device::flex()
    };
    let bundle = match &args.bundle_dir {
        Some(dir) => Bundle::from_dir(dir, &device, dtype)?,
        None => Bundle::shipped(&device, dtype)?,
    };
    let calibration = &bundle.calibration;
    println!(
        "temperature {:.4} + {:.4}/sqrt(tokens), human <= {:.4}, ai >= {:.4}",
        calibration.temperature.base,
        calibration.temperature.coeff,
        calibration.doc_human_threshold,
        calibration.doc_ai_threshold,
    );
    if let Some(dir) = &args.scores_dir {
        std::fs::create_dir_all(dir)?;
    }
    for name in &args.splits {
        let split = load(&args.data_dir, args.limit, name)?;
        let (logits, tokens) = logits(&bundle, &split, &device);
        let probs = calibrated(&logits, |row| calibration.temperature.at(tokens[row]));

        let metrics = score(&split.labels, &probs, calibration.doc_ai_threshold);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the temperature is a small positive scalar"
        )]
        let refit_t = fit_temperature(&split.labels, &logits) as f32;
        let refit_threshold =
            threshold_at_best_f1(&split.labels, &calibrated(&logits, |_| refit_t));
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
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .init();
    match Cli::parse().command {
        Command::Evaluate(args) => evaluate(&args),
    }
}
