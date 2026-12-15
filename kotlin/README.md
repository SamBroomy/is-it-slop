# Kotlin / JVM & Android bindings (`is-it-slop-kotlin`)

Multi-module Gradle build exposing the embedded Rust `is-it-slop` detector to both pure Kotlin/JVM applications and Android apps:

- `:core` (`io.github.sambroomy:is-it-slop`) — pure Kotlin/JVM API (`IsItSlop`, `Analysis`, `Chunk`, `Hotspot`, `SentenceScore`, `Classification`, `Basis`, `Strength`, `Verdict`). The JVM JAR contains only bytecode and expects the host-built `libis_it_slop_kotlin` shared library on `java.library.path` (`-Djava.library.path=...`).
- `:android` (`io.github.sambroomy:is-it-slop-android`) — self-contained Android AAR bundling the full Kotlin API and `libis_it_slop_kotlin.so` for `arm64-v8a`, `armeabi-v7a`, `x86_64`, and `x86`.
- `rust/` (`is-it-slop-kotlin`) — shared JNI bridge crate built for host JVM tests or cross-compiled via `cargo-ndk` for Android.

## Usage

```kotlin
import io.github.sambroomy.isitslop.IsItSlop

// Suspend API (runs on Dispatchers.Default)
val result = IsItSlop.analyze(text, spans = true, topSentences = 3)
println("${result.classification.label} (${result.aiProbability})")
println("basis=${result.basis.label} strength=${result.strength.label}")

for (spot in result.hotspots.orEmpty()) {
    val snippet = text.substring(spot.start, spot.end)
    println("[${spot.verdict.label}] $snippet")
}

// Blocking / Java-friendly overloads
val verdict = IsItSlop.classifyBlocking(text)
val batch = IsItSlop.analyzeBatchBlocking(listOf(doc1, doc2))
val maybeEach = IsItSlop.analyzeEachBlocking(listOf(doc1, "   ", doc2))
```

All `start`/`end` offsets are UTF-16 code units matching `String.substring(start, end)`.

Each `Analysis` also has `threshold` (the option it was made with, or `null`), `tokenProbabilities` (per-token CRF AI probabilities, `tokenCount` long), and `classificationAt(threshold)` / `isAiAt(threshold)` to reclassify it at another threshold without running the model again.

The `docsPerForward` (texts per forward pass, at least `1`) and `concurrent` (run passes on a thread pool) parameters tune batch scheduling; `null` keeps the library default. They change speed, never results. The optional `backend: Backend?` parameter selects the backend (`Backend.Auto`, `Flex`, `Cuda`, ...); `IsItSlop.availableBackends()` lists the backends this build can run on this machine. Default source builds are Flex-only; the Android AAR compiles wgpu (Vulkan/GLES) as well, with Flex as the fallback until runtime validation on Android hardware/emulator is complete (see [`docs/gpu-wheels.md`](../docs/gpu-wheels.md)). `cpuFallback` (default `true`) disables falling back to Flex after a runtime accelerator failure when `false`; `waitForDevice` (default `false`) waits for the accelerator instead of scoring on Flex while it warms up.

## Building and testing

```bash
# Rust JNI glue unit tests (no JVM required)
just kotlin::test-rust

# Pure-JVM Kotlin tests (builds host libis_it_slop_kotlin and runs :core:test; `nix develop .#kotlin` provides JDK 17)
just kotlin::test-jvm

# Android release AAR (requires Android SDK 35, NDK 27, cargo-ndk — `nix develop .#android`)
just kotlin::build-aar
```
