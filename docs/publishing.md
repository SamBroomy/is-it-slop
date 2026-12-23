# Publishing and package registries

Each ecosystem has a standard distribution channel. This table records what we publish, what users install, and what account or signing setup the release workflow needs.

| Ecosystem | Registry | What we publish | User install | Registry account / signing |
| --- | --- | --- | --- | --- |
| Rust libraries | crates.io | `is-it-slop-preprocessing`, `is-it-slop-model`, `is-it-slop`, `is-it-slop-cli` source crates via release-plz | `cargo add is-it-slop`, `cargo install is-it-slop-cli` | crates.io trusted publisher for `release-plz.yaml` (environment `crates`) |
| CLI binaries | GitHub Releases, Homebrew, Scoop, WinGet, AUR, Nix, `.deb` | dist-built archives for 10 targets, installers, MSI, `.deb` | Installer script, package manager, `cargo binstall` | GitHub token, tap/bucket tokens, WinGet PAT, AUR SSH key |
| Python | PyPI | CPython 3.11-3.15 wheels per platform (manylinux_2_34/musllinux_1_2, macOS x64/arm64, Windows x64/arm64) plus an sdist fallback; CLI via console script | `pip install is-it-slop`, `uv add is-it-slop`, `uvx is-it-slop` | PyPI trusted publisher (`pypi` environment) |
| Node.js / TypeScript | npm | Main `is-it-slop` package (library and `is-it-slop` bin), one optional native package per platform, and `is-it-slop-wasm` | `npm install is-it-slop`, `npm install -g is-it-slop`, `npx is-it-slop` (also pnpm/yarn/bun) | npm account and `NPM_TOKEN` in `npm` environment |
| WebAssembly | npm | `is-it-slop-wasm` ESM bindings plus the `.wasm` module | `npm install is-it-slop-wasm` in browser/Node/Bun/Deno | same npm account as Node.js |
| Kotlin/JVM | Maven Central, GitHub Releases | `io.github.sambroomy:is-it-slop` JAR (`is-it-slop-<version>.jar` + `.sha256` on every GitHub Release; Maven Central on stable releases) with bundled desktop native libraries | Gradle/Maven dependency or JAR download | Central Portal token and GPG signing key |
| Android | Maven Central, GitHub Releases | `io.github.sambroomy:is-it-slop-android` AAR (`is-it-slop-android-<version>.aar` + `.sha256` on every GitHub Release; Maven Central on stable releases) with native `.so` files | Gradle Android dependency or AAR download | same Central Portal token and GPG key |
| C/C++ | GitHub Releases (no central registry) | Per-target archives (`is-it-slop-c-<version>-<target>.tar.gz`, `.zip` on Windows) for 8 targets with `include/is_it_slop.h`, shared/static libs, `pkg-config` file, `.sha256` checksums | Extract and link with `pkg-config` | none |

## Rust

`cargo` packages carry their own source and build scripts, so crates.io hosts source releases and users compile locally. The workspace publishes the internal crates plus `is-it-slop` and `is-it-slop-cli`; release-plz decides versions and tags from the workspace manifest. The standalone binaries are a separate release asset channel because crates.io does not distribute prebuilt executables.

## Python

PyPI hosts source and prebuilt wheels. Unlike cargo, users expect a wheel for their interpreter and platform, with a source distribution as the fallback for anything not covered. The Python extension is built for each CPython version (it is not abi3), so the wheel matrix covers the supported Python versions and platforms; `uv` and `pip` both consume the same PyPI packages, and the console script in the wheel provides the CLI. Release wheels compile the platform GPU backends and fall back to Flex on machines without drivers.

## JavaScript, TypeScript and WebAssembly

npm is effectively the single JavaScript/TypeScript registry: npm, pnpm, yarn and bun all read packages from it, and Deno can import `npm:` packages. There is no separate packaging system per client. A native Node addon cannot be one portable package, so the standard pattern is a small main package plus optional platform packages; npm installs only the matching platform package. WASM is also published on npm as a normal JavaScript package that loads the `.wasm` module; browsers consume it through a bundler or module script, and Node/Bun/Deno can import the same package. Raw `.wasm` files can also be attached to a release, but no mainstream registry is used instead of npm for them. The npm account/token covers both `is-it-slop` and `is-it-slop-wasm`.

## Java, Kotlin and Android

Maven Central is the central registry for JVM and Android libraries; Gradle and Maven both resolve from it. JVM libraries are JARs of bytecode with Maven metadata declaring transitive dependencies (Kotlin stdlib and coroutines); Android libraries are AARs with Android resources and native `.so` files. Publishing requires a Central Portal user token and a GPG signing key. The Kotlin API is usable from Java, though it is idiomatic Kotlin and brings the Kotlin runtime/coroutines transitively; keep the published artifact as Kotlin rather than maintaining a separate Java API. Android and JVM use the same registry but different coordinates and artifact formats (`is-it-slop-android` AAR versus `is-it-slop` JAR). The JVM JAR bundles native libraries for the desktop platforms and extracts the matching one at runtime; the Android AAR bundles its own `.so` files and includes wgpu with Flex fallback. Every GitHub Release (including prereleases) attaches `is-it-slop-<version>.jar` and `is-it-slop-android-<version>.aar` with `.sha256` checksums, while Maven Central publishing runs on stable releases only.

## C and C ABI

There is no single standard package registry for C libraries. Releasing per-target header/library archives (`is-it-slop-c-<version>-<target>.tar.gz`, `.zip` on Windows, with `.sha256` checksums, `pkg-config` metadata, and a clear ABI across 8 desktop/server targets) is a normal approach; distro packages, Homebrew, Conan and vcpkg are separate optional fronts. C++ and other languages that can call C can wrap this ABI, but each has its own registry if it wants native packages. Keep the GitHub Release archives as the source of truth and add a Conan/vcpkg recipe only if there is demand.

## Other possible bindings

The C ABI makes additional bindings relatively cheap. Go modules (through `proxy.golang.org`), Swift Package Manager (through the C library or an XCFramework), .NET/NuGet (P/Invoke over the C ABI), RubyGems and CRAN are possible if users ask. Prioritise based on demand; they would reuse the existing C archives rather than needing new model packaging.

## Release workflow setup

- crates.io: trusted publisher for workflow `release-plz.yaml`, environment `crates`; `RELEASE_PLZ_TOKEN` lets the tag and release it creates trigger the other workflows.
- PyPI: trusted publisher for workflow `pypi.yaml`, environment `pypi`.
- npm: account/names for the platform packages and `is-it-slop-wasm`, `NPM_TOKEN` in environment `npm`.
- Maven Central: account with Central Portal token and GPG key in `MAVEN_CENTRAL_*`/`SIGNING_KEY*`; `kotlin-release.yaml` builds the JVM native libraries and the Android AAR, attaches `is-it-slop-<version>.jar` and `is-it-slop-android-<version>.aar` (with `.sha256` checksums) to every GitHub Release, and publishes to Maven Central on stable releases only.
- GitHub Releases are used for CLI, C, JVM JAR and Android AAR artifacts; no extra registry account is needed beyond repository write permission.
