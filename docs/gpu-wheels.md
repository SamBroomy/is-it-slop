# Platform GPU builds

Release workflows build one artifact per platform with the relevant accelerator backends compiled in, instead of separate backend wheels or extras. Binary size is not a concern for language bindings, and one combined artifact keeps installation, versioning and the runtime API simple.

The Rust crate and CLI compile multiple backends together and choose one at run time. `auto` takes the first accelerator the host can run, in the order `cuda`, `rocm`, `metal`, `wgpu`, and decides per call whether Flex or that device scores it (see `docs/benchmarks.md`, "Choosing Flex or the device"); `available_backends()` reports what the host can run. The native bindings expose `backend`, `available_backends()`, `cpu_fallback` and `warm_up()`; WASM stays Flex-only.

## Binding matrix

The binding crates expose `cuda`, `metal`, `rocm`, `wgpu` and `vulkan` passthrough features to the core crate. Local and default builds remain Flex-only; the release workflows pass the platform feature set below.

| Binding | Platform targets | Features compiled in |
| --- | --- | --- |
| Python wheel | Linux x86_64 glibc (`manylinux_2_34`) | `cuda,rocm,wgpu` |
| Python wheel | Linux aarch64 glibc (`manylinux_2_34`) | `cuda,wgpu` |
| Python wheel | Linux x86_64/aarch64 musl (`musllinux_1_2`) | `wgpu` |
| Python wheel | Windows x86_64 | `cuda,wgpu` |
| Python wheel | Windows arm64 | `wgpu` |
| Python wheel | macOS arm64 | `metal` |
| Python wheel | macOS x86_64 | `wgpu` |
| Node addon | Linux x64 glibc | `cuda,rocm,wgpu` |
| Node addon | Linux arm64 glibc | `cuda,wgpu` |
| Node addon | Linux x64/arm64 musl | `wgpu` |
| Node addon | Windows x64 | `cuda,wgpu` |
| Node addon | Windows arm64 | `wgpu` |
| Node addon | macOS arm64 | `metal` |
| Node addon | macOS x64 | `wgpu` |
| C archive | Linux x86_64 glibc | `cuda,rocm,wgpu` |
| C archive | Linux aarch64 glibc | `cuda,wgpu` |
| C archive | Linux x86_64/aarch64 musl | `wgpu` |
| C archive | Windows x86_64 | `cuda,wgpu` |
| C archive | Windows arm64 | `wgpu` |
| C archive | macOS arm64 | `metal` |
| C archive | macOS x86_64 | `wgpu` |
| Kotlin Android AAR | Android arm64/x86_64; armv7/x86 | `flex,wgpu`; `flex` (cubecl's `buildid` does not compile for 32-bit) |
| Kotlin/JVM `:core` JAR | Linux x86_64/aarch64, macOS x86_64/arm64, Windows x86_64/arm64 | Same platform features as Node/C; bundles native libraries in the JAR |
| WASM | wasm32-unknown-unknown | `flex` + SIMD128 |

- CUDA and ROCm are built for glibc Linux and Windows only. ROCm is off on Windows, and off on Linux arm64 because `cubecl-hip` does not compile there (`c_char` is unsigned on aarch64). Musl builds omit both because NVIDIA and AMD drivers need glibc, so they ship `wgpu` with the Flex fallback.
- macOS x86_64 uses `wgpu` because CubeCL's `MslCompiler` panics on Intel Mac GPUs without Metal 3 compute. Apple Silicon uses Metal.
- A machine without a usable hardware GPU driver falls back to Flex. Software rasterizers and paravirtualized VM GPUs are excluded from automatic probing.
- The CLI archives and installers from dist are Flex-only. A GPU CLI is built from source with `cargo install is-it-slop-cli --features cuda` (or `rocm`, `metal`).
- WASM is Flex with SIMD128. Burn's wgpu backend targets WebGPU on WASM and needs async initialization, which would drop runtimes without WebGPU.
- A single `all` feature is not portable (CUDA is Linux and Windows, ROCm is Linux, Metal is Apple), so the workflows pass the platform features above.
- The Kotlin/JVM JAR bundles the native libraries for six desktop platforms under `native/<os>-<arch>/` and extracts the matching one at run time. The Android AAR carries its own `.so` files.
- GitHub's macOS VMs expose paravirtualized Metal without full Metal 3 compute, so macOS smoke tests in CI set `IS_IT_SLOP_BACKEND=flex`. Run the GPU backends on real hardware before a release (see `.github/workflows/README.md`).
