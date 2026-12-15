# is-it-slop-cli

Command-line interface (`is-it-slop`) for detecting AI-generated text using [`is-it-slop`](https://crates.io/crates/is-it-slop).

## Install

```bash
cargo binstall is-it-slop-cli
# or build from source:
cargo install is-it-slop-cli --locked
```

Once installed, run the binary as `is-it-slop`:

```bash
is-it-slop "Your text here"
```

For large runs the pipeline reads, batches and scores in parallel with bounded queues and keeps
input order: `--batch-size N` sets documents per pass (default 256, `1` streams line by line),
`--threads N` sets inference workers (default 1 on Flex, 2 on accelerators) and `--readers N`
sets input readers (default up to 4 for multiple inputs). On GPU builds the accelerator prepares
in the background while Flex scores (`--wait-for-device`, or `IS_IT_SLOP_WARMUP=wait`, blocks
until it is ready and then always uses the device).

See the [main repository](https://github.com/SamBroomy/is-it-slop) for full usage and other installation methods.

## License

MIT
