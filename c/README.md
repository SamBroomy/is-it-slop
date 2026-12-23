# `is-it-slop` C Bindings

C99-compatible ABI (`c/include/is_it_slop.h`) backed by `is-it-slop-c` (`cdylib` and `staticlib`). Usable directly from C, C++, Go (`cgo`), Swift, Zig, and any language with a C FFI.

## Install

Each release attaches one archive per target (`is-it-slop-c-<version>-<target>.tar.gz`, `.zip` on Windows) with a `.sha256` checksum on the [releases page](https://github.com/SamBroomy/is-it-slop/releases). Targets: Linux `x86_64` and `aarch64` (`gnu` and `musl`), macOS `x86_64` and `arm64`, Windows `x86_64` and `arm64` (MSVC).

An archive contains `include/is_it_slop.h`, the shared and static libraries in `lib/` (`libis_it_slop_c.{so,dylib,a}` on Unix; `is_it_slop_c.dll`, `is_it_slop_c.dll.lib`, and `is_it_slop_c.lib` on Windows), and `lib/pkgconfig/is-it-slop.pc` (not in the Windows archives):

```bash
sha256sum -c is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu.tar.gz.sha256
tar xzf is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu.tar.gz
export PKG_CONFIG_PATH=$PWD/is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu/lib/pkgconfig
cc example.c $(pkg-config --cflags --libs is-it-slop) -o example
./example
```

The `.pc` file puts the extracted `lib/` directory on the program's runtime search path; if you move the library, set `LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS). On macOS use `shasum -a 256 -c` for the checksum. To link statically on Linux or macOS, pass `lib/libis_it_slop_c.a` and the `Libs.private` entries of the `.pc` instead of `-lis_it_slop_c`.

On Windows, extract the `.zip` archive and link against `lib/is_it_slop_c.dll.lib` with `lib/is_it_slop_c.dll` on `PATH` or next to the executable. Linking `lib/is_it_slop_c.lib` statically also needs the system libraries that `cargo rustc -p is-it-slop-c --release -- --print native-static-libs` lists.

## Building & Testing

```bash
just c::build   # builds target/release/libis_it_slop_c.{so,dylib,a} (or is_it_slop_c.{dll,lib} on Windows)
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

- Every function is safe to call from several threads at once. Each call builds its own detector over process-wide model caches, so there is nothing to create or shut down.
- `is_it_slop_classify`, `is_it_slop_analyze_batch`, and `is_it_slop_analyze_each` provide classification-only and multi-document scoring (free batches with `is_it_slop_analysis_batch_free`, never item by item). `is_it_slop_status_message` formats any `IsItSlopStatus`, and `is_it_slop_version` (the library) and `is_it_slop_model_version` plus the threshold/constant accessors in `c/include/is_it_slop.h` expose the embedded model metadata.
- `IsItSlopAnalysis` also carries `has_threshold`/`threshold` (the override it was made with) and `token_probabilities` (`token_probabilities_len == token_count` per-token CRF AI probabilities, freed with the analysis).
- For a text past the model's 256-chunk cap, `is_truncated` and `has_truncation` are set and `truncation` holds `tokens_read`, `chars_read` and `chars_total` (all zero otherwise). The character counts are Unicode scalar values, not the UTF-8 bytes that every other offset uses.
- A text under `is_it_slop_min_judged_tokens()` tokens is `IS_IT_SLOP_CLASS_UNCERTAIN` with `IS_IT_SLOP_BASIS_TOO_SHORT`, though `ai_probability` is still set; a threshold in the options forces Human or AI instead.
- `is_it_slop_classification_at` and `is_it_slop_is_ai_at` reclassify an existing analysis at another threshold without running the model again; an invalid threshold returns `IS_IT_SLOP_ERR_INVALID_THRESHOLD`.
- `IsItSlopOptions` takes `has_docs_per_forward`/`docs_per_forward` (texts per forward pass, at least `1`, else `IS_IT_SLOP_ERR_INVALID_DOCS_PER_FORWARD`) and `has_concurrent`/`concurrent` (run passes on a thread pool). Unset ones keep the library default; they change speed, never results.
- `IsItSlopOptions.backend` selects the inference backend (`IS_IT_SLOP_BACKEND_AUTO`, `_FLEX`, `_CUDA`, `_ROCM`, `_METAL`, `_WGPU`, `_VULKAN`, `_FROM_ENV`); an unknown value returns `IS_IT_SLOP_ERR_INVALID_BACKEND` and an unavailable/not-compiled backend returns `IS_IT_SLOP_ERR_BACKEND_UNAVAILABLE`. `is_it_slop_available_backends(out, capacity)` returns the backends this build can run on this host. Default source builds are Flex-only; release archives compile the platform backend set into the same archive and keep the same ABI (see [`docs/gpu-wheels.md`](../docs/gpu-wheels.md)). `IsItSlopOptions.cpu_fallback` set to `IS_IT_SLOP_CPU_FALLBACK_DISABLED` returns `IS_IT_SLOP_ERR_DEVICE` after a runtime accelerator failure instead of falling back to Flex; an unknown value returns `IS_IT_SLOP_ERR_INVALID_CPU_FALLBACK`. `IS_IT_SLOP_BACKEND_AUTO` scores each call on Flex or the device, whichever it predicts is faster; naming a device always uses it. `is_it_slop_options_default()` sets `backend` and `cpu_fallback` to their `FROM_ENV` values, which read `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK` and then fall back to auto and enabled; an unknown variable value returns `IS_IT_SLOP_ERR_INVALID_ENV`.
- Always start from `is_it_slop_options_default()`: it sets `struct_size`, which lets a newer library read an options struct compiled against an older header. A zeroed struct returns `IS_IT_SLOP_ERR_INVALID_OPTIONS`.
- `is_it_slop_warm_up(options)` prepares the selected accelerator and blocks until it is ready.
- `is_it_slop_backend_info(options, &info)` writes the concrete backend and device label; `is_it_slop_fallback_report(options, &report, &has_report)` writes what the accelerator fallback has done, if the device has failed.
