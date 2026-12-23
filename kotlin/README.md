# is-it-slop (Kotlin / JVM and Android)

Detect AI-generated text with a small model embedded in the package.

Kotlin API over the Rust library, for JVM applications (`io.github.sambroomy:is-it-slop`) and Android apps (`io.github.sambroomy:is-it-slop-android`). Both embed the model. The API is Kotlin and usable from Java.

## Install

Stable releases are on Maven Central:

```kotlin
implementation("io.github.sambroomy:is-it-slop:<version>")          // JVM, JDK 17+
implementation("io.github.sambroomy:is-it-slop-android:<version>")  // Android, API 24+
```

Every [GitHub Release](https://github.com/SamBroomy/is-it-slop/releases), including prereleases, also attaches `is-it-slop-<version>.jar` and `is-it-slop-android-<version>.aar` with `.sha256` checksums.

- The JAR bundles native libraries for Linux x86_64 and aarch64 (glibc 2.35 or newer; Alpine and other musl JVMs cannot load it), macOS x86_64 and arm64, and Windows x86_64 and arm64. It extracts the matching one at run time.
- The AAR bundles `libis_it_slop_kotlin.so` for `arm64-v8a`, `armeabi-v7a`, `x86_64` and `x86`.

## Example

```kotlin
import io.github.sambroomy.isitslop.IsItSlop

// Suspend API (runs on Dispatchers.Default)
val result = IsItSlop.analyze(text, spans = true, topSentences = 3)
println("${result.classification.label} (${result.aiProbability})")
println("basis=${result.basis.wire} strength=${result.strength.wire}")

for (span in result.spans.orEmpty()) {
    println("[${span.label.label}] ${text.substring(span.start, span.end)}")
}

// Blocking overloads, for Java and non-coroutine code
val classification = IsItSlop.classifyBlocking(text)
val batch = IsItSlop.analyzeBatchBlocking(listOf(doc1, doc2))
val maybeEach = IsItSlop.analyzeEachBlocking(listOf(doc1, "   ", doc2))
```

The verdicts and their cutoffs are defined in the [main README](https://github.com/SamBroomy/is-it-slop#verdicts).

## API

- `analyze`, `analyzeBatch`, `analyzeEach` and `classify` have blocking `...Blocking` overloads. `analyze` and `analyzeBatch` throw `IllegalArgumentException` for a blank text; `analyzeEach` returns `null` in its place.
- `start`/`end` offsets are UTF-16 code units, so `text.substring(start, end)` works. Past the model's 256-chunk cap (65,536 tokens), `isTruncated` is set and `truncation` gives `tokensRead`, `charsRead` and `charsTotal`; those counts are Unicode code points.
- A text under `IsItSlop.MIN_JUDGED_TOKENS` tokens is `Classification.Uncertain` with `Basis.TooShort`. A `threshold` replaces the four verdicts with a binary Human or AI decision at that score, even for short texts. `classificationAt(threshold)` and `isAiAt(threshold)` reclassify an `Analysis` without running the model again.
- `docsPerForward`, `concurrent`, `backend` and `cpuFallback` are optional; `null` uses the library default, or `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK` for the last two. `docsPerForward` and `concurrent` tune batch scheduling and never change results.
- `Backend.Auto` scores each call on Flex (Burn's CPU backend) or the accelerator, whichever it predicts is faster. `IsItSlop.availableBackends()`, `backendInfo()` and `fallbackReport()` report what this host can run and what the accelerator has done. Experimental: `Backend.Vulkan`.
- JVM release libraries include the platform's GPU backends. The AAR is built with wgpu on `arm64-v8a` and `x86_64` (not yet tested on devices) and is Flex only on `armeabi-v7a` and `x86`. See [docs/gpu-wheels.md](https://github.com/SamBroomy/is-it-slop/blob/main/docs/gpu-wheels.md).
- Each enum's `wire` is its machine name (`ai`, `ai_assisted`, ...), matching the CLI's JSON. `Classification` and `SpanLabel` also have a display `label`.

## License

MIT. [Repository](https://github.com/SamBroomy/is-it-slop) · [Publishing notes](https://github.com/SamBroomy/is-it-slop/blob/main/docs/publishing.md)
