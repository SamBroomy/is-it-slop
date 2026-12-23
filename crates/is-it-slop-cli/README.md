# is-it-slop-cli

Detect AI-generated text from the command line. This is the `is-it-slop` command; the model is embedded in the binary and runs on the CPU, with no runtime downloads.

## Install

```bash
cargo binstall is-it-slop-cli
# or build from source:
cargo install is-it-slop-cli --locked
```

## Use

```bash
is-it-slop -f essay.txt          # verdict and score bars
is-it-slop -o json -f essay.txt  # machine-readable
is-it-slop --help                # all options, output formats and exit codes
```

GPU backends (cuda, rocm, metal, wgpu, and the experimental vulkan) need a source build with the matching feature, for example `cargo install is-it-slop-cli --locked --features cuda`. Select one with `--backend` or `IS_IT_SLOP_BACKEND`.

The [main README](https://github.com/SamBroomy/is-it-slop) has sample output, the [verdict definitions](https://github.com/SamBroomy/is-it-slop#verdicts) and the other installation methods.

## License

MIT
