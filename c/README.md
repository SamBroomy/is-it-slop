# is-it-slop C library

Detect AI-generated text with a small model embedded in the package.

C99-compatible ABI (`include/is_it_slop.h`) over the Rust library, as a shared and a static library with the model embedded. Usable from C, C++, Go (`cgo`), Swift, Zig and any language with a C FFI.

## Install

Each [release](https://github.com/SamBroomy/is-it-slop/releases) attaches one archive per target (`is-it-slop-c-<version>-<target>.tar.gz`, `.zip` on Windows) with a `.sha256` checksum. Targets: Linux `x86_64` and `aarch64` (`gnu` and `musl`), macOS `x86_64` and `arm64`, Windows `x86_64` and `arm64` (MSVC). The Linux `gnu` libraries need glibc 2.35 or newer.

An archive contains `include/is_it_slop.h`, the libraries in `lib/` (`libis_it_slop_c.{so,dylib,a}` on Unix; `is_it_slop_c.dll`, `is_it_slop_c.dll.lib` and `is_it_slop_c.lib` on Windows), and `lib/pkgconfig/is-it-slop.pc` (not in the Windows archives):

```bash
sha256sum -c is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu.tar.gz.sha256
tar xzf is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu.tar.gz
export PKG_CONFIG_PATH=$PWD/is-it-slop-c-0.7.0-x86_64-unknown-linux-gnu/lib/pkgconfig
cc example.c $(pkg-config --cflags --libs is-it-slop) -o example
./example
```

The `.pc` file puts the extracted `lib/` directory on the program's runtime search path; if you move the library, set `LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS). On macOS use `shasum -a 256 -c` for the checksum. To link statically on Linux or macOS, pass `lib/libis_it_slop_c.a` and the `Libs.private` entries of the `.pc` instead of `-lis_it_slop_c`.

On Windows, extract the `.zip` archive and link against `lib/is_it_slop_c.dll.lib` with `lib/is_it_slop_c.dll` on `PATH` or next to the executable. Linking `lib/is_it_slop_c.lib` statically also needs the system libraries that `cargo rustc -p is-it-slop-c --release -- --print native-static-libs` lists.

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
    IsItSlopStatus status = is_it_slop_analyze(text, strlen(text), &opts, &analysis);
    if (status != IS_IT_SLOP_OK) {
        fprintf(stderr, "%s\n", is_it_slop_status_message(status));
        return 1;
    }
    /* 0 human, 1 AI, 2 mixed, 3 uncertain (the IS_IT_SLOP_CLASS_* values) */
    printf("classification=%d ai=%.3f\n", analysis->classification, analysis->ai_probability);
    is_it_slop_analysis_free(analysis);
    return 0;
}
```

The verdicts and their cutoffs are defined in the [main README](https://github.com/SamBroomy/is-it-slop#verdicts). The header documents every function, struct and status code.

## API

- Always start from `is_it_slop_options_default()`. It sets `struct_size`, which lets a newer library read an options struct compiled against an older header; a zeroed struct returns `IS_IT_SLOP_ERR_INVALID_OPTIONS`.
- Every function is safe to call from several threads at once. There is nothing to create or shut down.
- `is_it_slop_classify`, `is_it_slop_analyze_batch` and `is_it_slop_analyze_each` score classification-only and many texts. Free a batch with `is_it_slop_analysis_batch_free`, never item by item. `is_it_slop_status_message` formats any `IsItSlopStatus`. `is_it_slop_version` and `is_it_slop_model_version`, plus the threshold and constant accessors, expose the library and model metadata.
- A text under `is_it_slop_min_judged_tokens()` tokens is `IS_IT_SLOP_CLASS_UNCERTAIN` with `IS_IT_SLOP_BASIS_TOO_SHORT`. A threshold in the options replaces the four verdicts with a binary Human or AI decision, even for short texts. `is_it_slop_classification_at` and `is_it_slop_is_ai_at` reclassify an analysis at another threshold without running the model again.
- Past the model's 256-chunk cap (65,536 tokens), `is_truncated` and `has_truncation` are set and `truncation` holds `tokens_read`, `chars_read` and `chars_total`. The character counts are Unicode scalar values; every other offset is a UTF-8 byte offset.
- `has_docs_per_forward`/`docs_per_forward` and `has_concurrent`/`concurrent` tune batch scheduling and never change results.
- `IsItSlopOptions.backend` selects `IS_IT_SLOP_BACKEND_AUTO`, `_FLEX`, `_CUDA`, `_ROCM`, `_METAL`, `_WGPU`, `_VULKAN` (experimental) or `_FROM_ENV`, the default, which reads `IS_IT_SLOP_BACKEND` and then uses auto. `auto` scores each call on Flex (Burn's CPU backend) or the accelerator, whichever it predicts is faster.
- An unknown backend returns `IS_IT_SLOP_ERR_INVALID_BACKEND`, and one not compiled into this build or unusable on this host returns `IS_IT_SLOP_ERR_BACKEND_UNAVAILABLE`. `is_it_slop_available_backends(out, capacity)` lists what this build can run on this host. Release archives include the platform's GPU backends, see [docs/gpu-wheels.md](https://github.com/SamBroomy/is-it-slop/blob/main/docs/gpu-wheels.md).
- `cpu_fallback` set to `IS_IT_SLOP_CPU_FALLBACK_DISABLED` returns `IS_IT_SLOP_ERR_DEVICE` after a runtime accelerator failure instead of scoring on Flex; the default reads `IS_IT_SLOP_CPU_FALLBACK`. An unknown environment value returns `IS_IT_SLOP_ERR_INVALID_ENV`.
- `is_it_slop_warm_up(options)` prepares the selected accelerator and blocks until it is ready. `is_it_slop_backend_info` and `is_it_slop_fallback_report` report the device in use and what the fallback has done.

## License

MIT. [Repository](https://github.com/SamBroomy/is-it-slop)
