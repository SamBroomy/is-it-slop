# is-it-slop

Detect AI-generated text with a small model embedded in the package.

This is the Rust library. A small convolutional network over BPE tokens runs with [Burn](https://burn.dev), on the CPU by default, and the model is embedded in the crate: no Python runtime and nothing to download. For the command line use [`is-it-slop-cli`](https://crates.io/crates/is-it-slop-cli).

```shell
cargo add is-it-slop
```

```rust
use is_it_slop::Detector;

fn main() -> Result<(), is_it_slop::Error> {
    let analysis = Detector::new().analyze("Your text here")?;
    println!("{}: {:.2}% AI", analysis.classification(), analysis.ai_probability() * 100.0);
    for span in analysis.spans() {
        println!("{}: {}", span.label(), span.text());
    }
    Ok(())
}
```

`analyze_batch` and `analyze_each` score many texts at once. A threshold collapses the four verdicts (Human, AI, Mixed, Uncertain) to a binary Human or AI; the verdicts are defined in the [main README](https://github.com/SamBroomy/is-it-slop#verdicts).

## Features

- `flex-simd` and `parallel` (default): SIMD kernels for the CPU backend and rayon batching. Turn `parallel` off for single-threaded targets such as wasm32.
- `serde`: `Serialize` on the types an `Analysis` returns, and `Deserialize` on the enums and settings you pass in.
- `cuda`, `rocm`, `metal`, `wgpu`, `vulkan`: accelerator backends, chosen at run time (`vulkan` is experimental and never picked by `Backend::Auto`). A build with any of them keeps a Flex copy of the model for small calls and fallback.

[API docs](https://docs.rs/is-it-slop) · [Repository](https://github.com/SamBroomy/is-it-slop) · MIT
