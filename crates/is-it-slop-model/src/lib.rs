//! The `ConvLex` slop classifier and its trained weights, for `is-it-slop`. This is a support
//! crate; for AI text detection use `is-it-slop`.
//!
//! [`ConvLex`] is the network, an inference-only port of the `PyTorch` model in `python/training`
//! that loads `PyTorch` safetensors with [`ConvLexConfig::load_pytorch`]. [`pretrained`] embeds the
//! trained model, its encoder config and its calibration, the way `is-it-slop-preprocessing`
//! embeds the tokenizer.

mod conv_lex;
pub mod pretrained;

pub use conv_lex::{
    ChunkEncoding, ConvLex, ConvLexConfig, ConvLexLoadError, ConvLexOutput, FlatConvLexOutput,
};
