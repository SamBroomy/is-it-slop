# `is-it-slop` C Bindings

C99-compatible ABI (`c/include/is_it_slop.h`) backed by `is-it-slop-c` (`cdylib` and `staticlib`). Usable directly from C, C++, Go (`cgo`), Swift, Zig, and any language with a C FFI.

## Install

Each release has one archive per target (`is-it-slop-c-<version>-<target>.tar.gz`, `.zip` on Windows) with a `.sha256` file, on the [releases page](https://github.com/SamBroomy/is-it-slop/releases). Targets: Linux x86_64 and aarch64 (glibc and musl), macOS x86_64 and arm64, Windows x86_64 and arm64 (MSVC).

An archive holds `include/is_it_slop.h`, the shared and static libraries in `lib/`, and `lib/pkgconfig/is-it-slop.pc`:

```bash
tar xzf is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu.tar.gz
export PKG_CONFIG_PATH=$PWD/is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu/lib/pkgconfig
cc example.c $(pkg-config --cflags --libs is-it-slop) -o example
```

## Building & Testing

```bash
just c::build   # builds target/release/libis_it_slop_c.{so,dylib,dll,a}
just c::test    # runs Rust unit tests and the C99 gcc test suite
```

## Example

```c
#include "is_it_slop.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    const char *text = "Some text to check.";
    IsItSlopOptions opts = is_it_slop_options_default();
    opts.spans = true;
    opts.top_sentences = 3;

    IsItSlopAnalysis *analysis = NULL;
    if (is_it_slop_analyze(text, strlen(text), &opts, &analysis) == IS_IT_SLOP_OK) {
        printf("class=%d ai=%.3f\n", analysis->classification, analysis->ai_probability);
        is_it_slop_analysis_free(analysis);
    }
    return 0;
}
```

## Beyond the example

- `IsItSlopAnalysis` also carries `has_threshold`/`threshold` (the override it was made with) and `token_probabilities` (`token_probabilities_len == token_count` per-token CRF AI probabilities, freed with the analysis).
- `is_it_slop_classification_at` and `is_it_slop_is_ai_at` reclassify an existing analysis at another threshold without running the model again; an invalid threshold returns `IS_IT_SLOP_ERR_INVALID_THRESHOLD`.
- `IsItSlopOptions` takes `has_docs_per_forward`/`docs_per_forward` (texts per forward pass, at least `1`, else `IS_IT_SLOP_ERR_INVALID_DOCS_PER_FORWARD`) and `has_concurrent`/`concurrent` (run passes on a thread pool). Unset ones keep the library default; they change speed, never results.
- `IsItSlopOptions.backend` selects the inference backend (`IS_IT_SLOP_BACKEND_AUTO`, `_FLEX`, `_CUDA`, ...); an unknown value returns `IS_IT_SLOP_ERR_INVALID_BACKEND` and an unavailable/not-compiled backend returns `IS_IT_SLOP_ERR_BACKEND_UNAVAILABLE`. `is_it_slop_available_backends(out, capacity)` returns the backends this build can run on this machine. Default source builds are Flex-only; release archives compile the platform backend set into the same archive and keep the same ABI (see [`docs/gpu-wheels.md`](../docs/gpu-wheels.md)). `IsItSlopOptions.cpu_fallback` (`ENABLED` by default) disables falling back to Flex after a runtime accelerator failure when `DISABLED`; an unknown value returns `IS_IT_SLOP_ERR_INVALID_CPU_FALLBACK`. `IsItSlopOptions.warmup_policy` (`ALLOW_CPU` by default) selects `WAIT_FOR_DEVICE` to wait for the accelerator instead of scoring on Flex while it warms up; an unknown value returns `IS_IT_SLOP_ERR_INVALID_WARMUP_POLICY`.
