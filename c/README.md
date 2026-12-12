# `is-it-slop` C Bindings

C99-compatible ABI (`c/include/is_it_slop.h`) backed by `is-it-slop-c` (`cdylib` and `staticlib`). Usable directly from C, C++, Go (`cgo`), Swift, Zig, and any language with a C FFI.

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
