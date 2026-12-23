# Publishing and package registries

What we publish, what users install, and the account or signing setup each release workflow needs. The workflows and secrets are described in [`.github/workflows/README.md`](../.github/workflows/README.md).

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

## Notes

- Rust: crates.io hosts source, so users compile locally. Prebuilt CLI binaries are a separate dist channel.
- Python: the extension is built per CPython version (not abi3), so the wheel matrix covers each supported version and platform. The sdist is the fallback. Wheels compile the platform GPU backends and fall back to Flex without drivers.
- JavaScript: npm serves npm, pnpm, yarn and bun, and Deno imports `npm:` packages. A native addon cannot be one portable package, so `is-it-slop` has optional per-platform packages and npm installs the matching one. `is-it-slop-wasm` is a plain package that loads the `.wasm` module.
- JVM and Android: Maven Central resolves both. The JAR bundles the desktop native libraries and extracts the matching one at run time; the AAR bundles its own `.so` files. The API is Kotlin, usable from Java. Every GitHub Release, including prereleases, carries the JAR and AAR with `.sha256` files; Maven Central gets stable releases only.
- C: there is no standard registry, so the per-target archives on GitHub Releases are the source of truth. Distro packages, Conan and vcpkg can come later if there is demand.
