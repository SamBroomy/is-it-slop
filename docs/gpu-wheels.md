# Platform GPU builds

The release workflows now build one artifact per platform with the relevant accelerator backends compiled in, instead of separate backend wheels or extras. Earlier published artifacts are Flex-only; the next release will carry the platform feature sets below. Binary size is not a concern for language bindings, and one combined artifact keeps installation, versioning and the runtime API simple.

The Rust crate and CLI already compile multiple backends together and choose one at run time. `auto` probes the compiled backends in order (`cuda`, `rocm`, `metal`, `wgpu`, then `flex`); `available_backends()` reports what the current machine can actually run. The native bindings expose `backend`, `available_backends()`, `cpu_fallback` and the warm-up controls; WASM stays Flex-only.

## Binding matrix

The binding crates expose `cuda`, `metal`, `rocm`, `wgpu` and `vulkan` passthrough features to the core crate. Local and default builds remain Flex-only; the release workflows pass the platform feature set below.

| Binding | Platform targets | Features compiled in |
| --- | --- | --- |
| Python wheel | Linux x86_64, glibc and musl | `cuda,rocm,wgpu` |
| Python wheel | Linux aarch64, glibc and musl | `cuda,wgpu` |
| Python wheel | Windows x86_64 | `cuda,wgpu` |
| Python wheel | macOS x86_64/arm64 | `metal` |
| Node addon | Linux x64, glibc and musl | `cuda,rocm,wgpu` |
| Node addon | Linux arm64, glibc and musl | `cuda,wgpu` |
| Node addon | Windows x64 | `cuda,wgpu` |
| Node addon | Windows arm64 | `wgpu` |
| Node addon | macOS x64/arm64 | `metal` |
| C archive | Linux x86_64, glibc and musl | `cuda,rocm,wgpu` |
| C archive | Linux aarch64, glibc and musl | `cuda,wgpu` |
| C archive | Windows x86_64 | `cuda,wgpu` |
| C archive | Windows arm64 | `wgpu` |
| C archive | macOS x86_64/arm64 | `metal` |
| Kotlin Android AAR | Android arm64/armv7/x86/x86_64 | `flex,wgpu` |
| Kotlin/JVM `:core` JAR | Maven Central (bytecode only) | No native library bundled; expects host-built library on `java.library.path` |
| WASM | wasm32-unknown-unknown | `flex` + SIMD128 |

CUDA and ROCm are Linux/Windows builds only; ROCm is not enabled on Windows, and on Linux arm64 ROCm is omitted because cubecl-hip fails to compile there (`c_char` is unsigned on aarch64). On Linux x86_64, `cuda,rocm,wgpu` covers NVIDIA (CUDA preferred), AMD (ROCm preferred) and other Vulkan/DX12 GPUs via wgpu; any machine without a usable driver falls back to Flex. Linux arm64 gets CUDA and wgpu. On macOS, Metal is the accelerator and wgpu is unnecessary. On Windows arm64 no CUDA/ROCm build is practical here, so wgpu is the only accelerator. WASM remains synchronous Flex; Vulkan/wgpu are not compiled there.

## Android and WASM research

- Android: Burn's wgpu documentation lists Vulkan and OpenGL as supported on Android, and CubeCL's wgpu runtime reports the same platform support. The Android AAR build passes `--features wgpu` to cargo-ndk, and `cargo ndk -t arm64-v8a check -p is-it-slop-kotlin --features wgpu` compiles. Device initialization, shader compilation, GPU limits and fallback behavior still need a smoke test on an Android Vulkan device or emulator; keep Flex as the fallback until that is verified.
- WASM: Burn's wgpu backend supports WebGPU only on WASM (Linux/Windows/macOS/Android rows are No for WebGpu), and requires the async `init_async` path plus a browser/runtime with WebGPU enabled. The current WASM API is synchronous and runs in browsers, Node, Bun, Deno and edge runtimes without a GPU; switching would make initialization async and exclude runtimes without WebGPU. Stay Flex + SIMD for WASM.

## Kotlin/JVM packaging

The `:core` JVM JAR is bytecode only: it expects `libis_it_slop_kotlin` on `java.library.path`, which is why `:android` ships an AAR with the native `.so` files but `:core` does not yet include them. The usual JVM pattern is to put platform native libraries in the JAR under resources (one artifact, with a loader that detects OS/arch, extracts the right file to a temporary directory and calls `System.load`), or to publish per-platform native artifacts/classifiers and have the loader pick them. Bundling resources into `:core` is the simplest user experience (one Maven dependency, works with Gradle/Maven without users setting `java.library.path`); it requires building host native libraries for Linux x86_64/aarch64, macOS x86_64/arm64 and Windows x86_64/arm64 in CI, then adding them to the JAR. Per-platform classifier artifacts are also standard for larger libraries but require users or Gradle variant metadata to select the right classifier. Publishing the current bytecode-only `:core` JAR without a native library is not useful as a standalone JVM package.

## Testing GPU builds without hardware

- wgpu/Vulkan: Mesa lavapipe is a software Vulkan implementation that runs on CPUs; point `VK_ICD_FILENAMES` at the lavapipe ICD (or install `mesa-vulkan-drivers`/`vulkan-tools`) to run golden and binding smoke tests in CI or a container. Performance and driver-specific bugs still need real GPUs.
- Android: an emulator with SwiftShader software rendering can exercise Vulkan/GLES on a standard Linux runner; real devices or a device farm are needed for actual GPU drivers. Install an Android system image and run the emulator headless, or use a hardware/cloud device farm.
- CUDA: there is no CPU emulation for CUDA; runtime tests and goldens need an NVIDIA GPU (local RTX, self-hosted runner, or cloud GPU). Build and smoke tests on a CPU runner exercise loading/`available_backends()` and the Flex fallback only. Podman can pass through a host NVIDIA GPU with the NVIDIA container toolkit.
- Metal: only macOS hardware can run Metal; Linux cannot emulate it. Docker/podman and QEMU emulate CPU environments, not CUDA/Metal GPUs; for CPU-only software Vulkan or Android emulation they are useful.

## Build and runtime notes

- CUDA and ROCm use runtime driver loading through Burn/CubeCL; release runners do not need GPU hardware. Run the workflows in dry-run mode first to confirm the container/toolchain side (CUDA/ROCm bindings compile without a toolkit, but the CUDA/LLVM build scripts should be checked on each runner image).
- A single `all` feature is not portable because CUDA targets Linux/Windows, ROCm is Linux-only, and Metal is Apple-only; the platform table above is applied by CI build flags instead.
- Artifacts get larger: local dist CLI builds measure roughly 82 MB with CUDA, 39 MB with wgpu and 18 MB with Flex alone. That is acceptable for Python/Node/Kotlin/C packages, though CI build time and package caches grow.
- Cold start is unchanged for Flex and `auto` still falls back to Flex when no GPU driver is present; accelerator initialization only happens when that backend is selected. GPU builds keep the Flex fallback and warm-up policy already exposed by the bindings.
- Release checks: run golden outputs within the existing accelerated tolerance, verify `available_backends()` reports the true machine set (Metal on macOS, CUDA/ROCm/wgpu on Linux/Windows where drivers exist, Flex with no driver), test `cpu_fallback` and warm-up behavior, and keep the Flex-only path working on no-driver machines.
