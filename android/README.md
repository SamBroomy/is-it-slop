# is-it-slop for Android

Detect AI-generated text on device. A thin Kotlin library over the same Rust model as the CLI and
Python package: the model is embedded in a native `.so`, no network and no extra runtime.

Everything Android-specific (Gradle, Kotlin, the JNI glue crate) lives in this folder.

## Usage

```kotlin
// suspend functions run on Dispatchers.Default, so they are safe from the main thread
val prediction = IsItSlop.predict("Some text to check")
println("${prediction.classification}: ${prediction.aiProbability}")

// `classification` is the calibrated four-way verdict (Human, Ai, Mixed, Uncertain), and
// `basis` names the rule behind it (Score, Spans, Contradiction), and `strength` says whether
// it is a Clear or a Close call.
// Use `classify(threshold)` only for an explicit binary override.
prediction.classify(threshold = 0.7f)

// Many texts: all or nothing, or one nullable result per text (null = blank text)
IsItSlop.predictAll(listOf("a", "b"))
IsItSlop.predictEach(listOf("a", ""))
```

Blocking variants (`predictBlocking`, ...) exist for non-coroutine code; never call them on the main
thread. Errors are thrown as `IsItSlopException` (`EmptyInput`, `Native`).

## Layout

| Path | What |
| --- | --- |
| `library/src/main/kotlin` | Public Kotlin API (`IsItSlop.kt`) and the JNI surface (`NativeBridge.kt`) |
| `library/rust` | The JNI glue crate, `is-it-slop-android`, a member of the root Cargo workspace |
| `library/build.gradle.kts` | Builds the Rust crate with cargo-ndk and packages the AAR; the version comes from the workspace `Cargo.toml` |
| `justfile` | `just android::build-aar`, `test`, `publish-local` from the repo root |

The native layer is stateless and returns one row of floats per text, including the calibrated verdict and warning flags; explicit binary overrides are applied in Kotlin.

## Building

You need JDK 17 and the Android SDK with NDK 27 (`ANDROID_NDK_HOME` set; `android/local.properties` with `sdk.dir=...` if `ANDROID_HOME` is not set). Gradle comes from the wrapper (`./gradlew`). Plus:

```sh
cargo install cargo-ndk
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android i686-linux-android
just android::build-aar   # AAR in android/library/build/outputs/aar/
```

All four ABIs are built: `arm64-v8a` (phones), `armeabi-v7a` (old 32-bit phones), `x86_64` and `x86` (emulators). Each `.so` is ~40 MB (~20 MB compressed) because the tokenizer tables are embedded, so the AAR is large, but an app only packages the ABIs it targets. The Rust glue tests
run on the host with `cargo test -p is-it-slop-android`.

## Releasing

`.github/workflows/android-release.yaml` runs when a GitHub release is published: it builds the AAR, attaches it to the release, and, if the secrets below exist, publishes to Maven Central as `io.github.sambroomy:is-it-slop:<workspace version>`. You can also run it by hand with a tag. Untested until the first release.

One-time setup: create a [Central Portal](https://central.sonatype.com) account, verify the `io.github.sambroomy` namespace (automatic via GitHub login), generate a user token and a GPG key, and add repository secrets `MAVEN_CENTRAL_USERNAME`, `MAVEN_CENTRAL_PASSWORD`, `SIGNING_KEY` (armored private key) and `SIGNING_KEY_PASSWORD`.

## Using the library

```kotlin
dependencies {
    implementation("io.github.sambroomy:is-it-slop:<version>")
}
```

(Maven Central is in every Android project by default; no extra repository needed.)
