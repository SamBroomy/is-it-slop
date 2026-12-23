# Kotlin / JVM & Android bindings (`is-it-slop-kotlin`)

Multi-module Gradle build exposing the embedded Rust `is-it-slop` detector to both pure Kotlin/JVM applications and Android apps:

- `:core` (`io.github.sambroomy:is-it-slop`) — Kotlin/JVM API (`IsItSlop`, `Analysis`, `Chunk`, `Span`, `SentenceScore`, `Truncation`, `Classification`, `Basis`, `Strength`, `SpanLabel`). Release JARs bundle `libis_it_slop_kotlin` for Linux x86_64/aarch64, macOS x86_64/arm64 and Windows x86_64/arm64 and extract the matching library at runtime; local source builds fall back to `java.library.path` (see [`docs/publishing.md`](../docs/publishing.md)).
- `:android` (`io.github.sambroomy:is-it-slop-android`) — self-contained Android AAR bundling the full Kotlin API and `libis_it_slop_kotlin.so` for `arm64-v8a`, `armeabi-v7a`, `x86_64`, and `x86`.
- `rust/` (`is-it-slop-kotlin`) — shared JNI bridge crate built for host JVM tests or cross-compiled via `cargo-ndk` for Android.

## Install

Stable releases are published to Maven Central:

```kotlin
// Kotlin / JVM
implementation("io.github.sambroomy:is-it-slop:<version>")

// Android
implementation("io.github.sambroomy:is-it-slop-android:<version>")
```

Every [GitHub Release](https://github.com/SamBroomy/is-it-slop/releases) (both prereleases and stable releases) also attaches `is-it-slop-<version>.jar` and `is-it-slop-android-<version>.aar` with `.sha256` checksums for direct download.

## Usage

```kotlin
import io.github.sambroomy.isitslop.IsItSlop

// Suspend API (runs on Dispatchers.Default)
val result = IsItSlop.analyze(text, spans = true, topSentences = 3)
println("${result.classification.label} (${result.aiProbability})")
println("basis=${result.basis.wire} strength=${result.strength.wire}")

for (span in result.spans.orEmpty()) {
    val snippet = text.substring(span.start, span.end)
    println("[${span.label.label}] $snippet")
}

// Blocking / Java-friendly overloads
val classification = IsItSlop.classifyBlocking(text)
val batch = IsItSlop.analyzeBatchBlocking(listOf(doc1, doc2))
val maybeEach = IsItSlop.analyzeEachBlocking(listOf(doc1, "   ", doc2))
```

All `start`/`end` offsets are UTF-16 code units matching `String.substring(start, end)`.

A text under `IsItSlop.MIN_JUDGED_TOKENS` tokens is `Classification.Uncertain` with `Basis.TooShort`, though `aiProbability` is still reported; a `threshold` forces Human or AI instead. For a text past the model's 256-chunk cap, `isTruncated` is set and `truncation` (`null` otherwise) gives `tokensRead`, `charsRead` and `charsTotal`; these characters are Unicode code points, not UTF-16 code units, so they are below `String.length` for emoji and other astral characters. Each `Analysis` also has `threshold` (the option it was made with, or `null`), `tokenProbabilities` (per-token CRF AI probabilities, `tokenCount` long), and `classificationAt(threshold)` / `isAiAt(threshold)` to reclassify it at another threshold without running the model again.

The `docsPerForward` (texts per forward pass, at least `1`) and `concurrent` (run passes on a thread pool) parameters tune batch scheduling; `null` keeps the library default. They change speed, never results. The optional `backend: Backend?` parameter selects the backend (`Backend.Auto`, `Flex`, `Cuda`, ...); `IsItSlop.availableBackends()` lists the backends this build can run on this host. Default source builds are Flex-only unless platform features are enabled. Release JVM JARs and the Android AAR compile platform accelerator features; the Android AAR includes wgpu (Vulkan/GLES) with Flex fallback on arm64-v8a and x86_64, and Flex only on armeabi-v7a and x86 (see [`docs/gpu-wheels.md`](../docs/gpu-wheels.md)). `cpuFallback` (default `true`) disables falling back to Flex after a runtime accelerator failure when `false`. Left `null`, `backend` and `cpuFallback` read `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK`; `Backend.Auto` scores each call on Flex or the device, whichever it predicts is faster, and naming a device always uses it. `IsItSlop.backendInfo()` and `IsItSlop.fallbackReport()` report the device in use and any accelerator fallback. Each enum's `wire` is its machine name (`ai`, `ai_assisted`, ...), matching the CLI's JSON; `Classification` and `SpanLabel` also carry a display `label`.

## Building and testing

```bash
# Run all Kotlin tests (Rust JNI glue + pure-JVM Kotlin)
just kotlin::test

# Rust JNI glue unit tests (no JVM required)
just kotlin::test-rust

# Pure-JVM Kotlin tests (builds host libis_it_slop_kotlin and runs :core:test; JDK 17 comes from the default Nix shell)
just kotlin::test-jvm

# Android release AAR (requires Android SDK 35, NDK 27, cargo-ndk; runs in the Nix `android` shell unless they are on PATH)
just kotlin::build-aar
```
