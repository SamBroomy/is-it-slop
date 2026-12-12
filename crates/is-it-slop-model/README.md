# is-it-slop-model

The ConvLex slop classifier network and its trained weights, used by the [`is-it-slop`](https://crates.io/crates/is-it-slop) inference crate and the evaluation tooling.

> **Note:** This is an internal crate. For AI text detection, use the main [`is-it-slop`](https://crates.io/crates/is-it-slop) crate instead.

The crate contains the network (a Burn `Module`: a syntactic and a lexical branch, a document head and a per-token head) and the trained model embedded in `model/`: half-precision weights, the network and encoder configs, and the calibration. `python/training` trains the model and writes those files.

## The network

![How ConvLexV2 reads a document](https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/assets/convlex.svg)

## License

MIT
