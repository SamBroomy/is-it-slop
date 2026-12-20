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

`--backend BACKEND` (or `IS_IT_SLOP_BACKEND`) selects `auto`, `flex`, `cuda`, `rocm`, `metal`, `wgpu` or `vulkan`; `--backend-info` prints the resolved backend and device. `--no-cpu-fallback` (or `IS_IT_SLOP_CPU_FALLBACK=0`) makes a runtime accelerator failure fatal instead of falling back to Flex with cooldown retry.

For large runs the pipeline reads, batches and scores in parallel with bounded queues and keeps input order: `--batch-size N` sets documents per pass (default 256, `1` streams line by line), `--threads N` sets inference workers (default up to 8 on Flex, 2 on accelerators) and `--readers N` sets input readers (default up to 4 for multiple inputs). `--stats` prints documents, tokens, scoring time and throughput to stderr as one `key=value` line. On GPU builds `--backend auto` scores each batch on Flex until the Flex time it predicts is worth preparing the device, then prepares it once and uses it for every later batch; naming the device (`--backend cuda`) always uses it.

See the [main repository](https://github.com/SamBroomy/is-it-slop) for full usage and other installation methods.

## License

MIT
