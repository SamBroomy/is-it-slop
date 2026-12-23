# is-it-slop-model

The ConvLexV2 classifier network and its trained weights, for [`is-it-slop`](https://crates.io/crates/is-it-slop). This is a support crate; for AI text detection use `is-it-slop`.

The crate holds the network (a Burn `Module` named `ConvLex`: a structure branch and a word-choice branch, a document head and a per-token head) and the trained model embedded in `model/`: half-precision weights, the network and encoder configs, and the calibration. The repository's `python/training` package trains the model and writes those files.

## The network

![How ConvLexV2 reads a document](https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/convlex.svg)

[API docs](https://docs.rs/is-it-slop-model) · [Repository](https://github.com/SamBroomy/is-it-slop) · MIT
