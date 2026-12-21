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

CUDA and ROCm are Linux glibc and Windows builds only: ROCm is not enabled on Windows, on Linux arm64 ROCm is omitted because `cubecl-hip` fails to compile there (`c_char` is unsigned on aarch64), and on Linux musl both CUDA and ROCm are omitted because NVIDIA and AMD GPU drivers require glibc (`musl` builds ship `wgpu` with Flex fallback). On Linux x86_64 glibc, `cuda,rocm,wgpu` covers NVIDIA (CUDA preferred), AMD (ROCm preferred) and other Vulkan/DX12 GPUs via wgpu; any machine without a usable hardware GPU driver falls back to Flex (software rasterizers and paravirtualized VM GPUs are excluded from automatic probing). Linux arm64 glibc gets CUDA and wgpu. On macOS arm64 (Apple Silicon), Metal is the accelerator; macOS x86_64 (Intel) uses `wgpu` because CubeCL's `MslCompiler` panics on Intel Mac GPUs that lack Metal 3 compute features, whereas `wgpu` allows WGSL fallback. On Windows arm64, wgpu is the only accelerator. WASM remains synchronous Flex; Vulkan/wgpu are not compiled there.

## Android and WASM research

- Android: Burn's wgpu documentation lists Vulkan and OpenGL as supported on Android, and CubeCL's wgpu runtime reports the same platform support. The Android AAR build passes `--features wgpu` to cargo-ndk for arm64-v8a and x86_64; armeabi-v7a and x86 are Flex-only because cubecl's `buildid` dependency does not compile for 32-bit targets, and `cargo ndk -t arm64-v8a check -p is-it-slop-kotlin --features wgpu` compiles. Device initialization, shader compilation, GPU limits and fallback behavior still need a smoke test on an Android Vulkan device or emulator; keep Flex as the fallback until that is verified.
- WASM: Burn's wgpu backend supports WebGPU only on WASM (Linux/Windows/macOS/Android rows are No for WebGpu), and requires the async `init_async` path plus a browser/runtime with WebGPU enabled. The current WASM API is synchronous and runs in browsers, Node, Bun, Deno and edge runtimes without a GPU; switching would make initialization async and exclude runtimes without WebGPU. Stay Flex + SIMD for WASM.

## Kotlin/JVM packaging

The `:core` JVM JAR bundles native libraries under `native/<os>-<arch>/` for Linux x86_64/aarch64, macOS x86_64/arm64 and Windows x86_64/arm64, with the same platform features as the Node/C artifacts. `NativeBridge` detects the platform, extracts the matching library from the JAR to a temporary directory and loads it; local source builds and unsupported platforms still resolve `libis_it_slop_kotlin` through `java.library.path`. `kotlin-release.yaml` builds the native libraries in a platform matrix and stages them into Gradle with `-PisItSlopNativeDir=...` before packaging and publishing; the publish job verifies every platform resource is present. The Android AAR remains a separate artifact with its own `.so` files and wgpu support.

## Testing GPU builds without hardware

- wgpu/Vulkan: Mesa lavapipe is a software Vulkan implementation that runs on CPUs; point `VK_ICD_FILENAMES` at the lavapipe ICD (or install `mesa-vulkan-drivers`/`vulkan-tools`) to run golden and binding smoke tests in CI or a container. Performance and driver-specific bugs still need real GPUs.
- Android: an emulator with SwiftShader software rendering can exercise Vulkan/GLES on a standard Linux runner; real devices or a device farm are needed for actual GPU drivers. Install an Android system image and run the emulator headless, or use a hardware/cloud device farm.
- CUDA: there is no CPU emulation for CUDA; runtime tests and goldens need an NVIDIA GPU (a local NVIDIA GPU, self-hosted runner, or cloud GPU). Build and smoke tests on a CPU runner exercise loading/`available_backends()` and the Flex fallback only. Podman can pass through a host NVIDIA GPU with the NVIDIA container toolkit.
- Metal: only macOS hardware can run Metal; Linux cannot emulate it. Docker/podman and QEMU emulate CPU environments, not CUDA/Metal GPUs; for CPU-only software Vulkan or Android emulation they are useful.

## Build and runtime notes

- CUDA and ROCm use runtime driver loading through Burn/CubeCL; release runners do not need GPU hardware. Run the workflows in dry-run mode first to confirm the container/toolchain side (CUDA/ROCm bindings compile without a toolkit, but the CUDA/LLVM build scripts should be checked on each runner image).
- A single `all` feature is not portable because CUDA targets Linux/Windows, ROCm is Linux-only, and Metal is Apple-only; the platform table above is applied by CI build flags instead.
- Artifacts get larger: reference dist CLI builds are roughly 82 MB with CUDA, 39 MB with wgpu and 18 MB with Flex alone. That is acceptable for Python/Node/Kotlin/C packages, though CI build time and package caches grow.
- Cold start is unchanged for Flex and `auto` still falls back to Flex when no GPU driver is present; accelerator initialization only happens when that backend is selected. GPU builds keep the Flex fallback and the per-call choice between Flex and the device (see `docs/benchmarks.md`, "Choosing Flex or the device").
- Release checks: run golden outputs within the existing accelerated tolerance, verify `available_backends()` reports the host backend set (Metal on macOS, CUDA/ROCm/wgpu on Linux/Windows where drivers exist, Flex with no driver), test `cpu_fallback` and `auto` moving a large call to the device, and keep the Flex-only path working on no-driver machines.
