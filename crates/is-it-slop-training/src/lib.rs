//! Evaluation and calibration checks for the is-it-slop model.
//!
//! The model is trained in `PyTorch` (`python/training`). This crate runs the exported model in
//! Burn over the dataset splits and holds the metrics, so what the Rust crate will do can be
//! checked before a bundle is committed. Preprocessing belongs to `is-it-slop-preprocessing`,
//! which this crate and inference share so the two sides cannot drift.

pub mod data;
pub mod evaluation;
