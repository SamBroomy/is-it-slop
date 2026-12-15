# Platform GPU builds

The release workflows now build one artifact per platform with the relevant accelerator backends compiled in, instead of separate backend wheels or extras. Earlier published artifacts are Flex-only; the next release will carry the platform feature sets below. Binary size is not a concern for language bindings, and one combined artifact keeps installation, versioning and the runtime API simple.

The Rust crate and CLI already compile multiple backends together and choose one at run time. `auto` probes the compiled backends in order (`cuda`, `rocm`, `metal`, `wgpu`, then `flex`); `available_backends()` reports what the current machine can actually run. The native bindings expose `backend`, `available_backends()`, `cpu_fallback` and the warm-up controls; WASM stays Flex-only.

## Binding matrix

The binding crates expose `cuda`, `metal`, `rocm`, `wgpu` and `vulkan` passthrough features to the core crate. Local and default builds remain Flex-only; the release workflows pass the platform feature set below.

| Binding | Platform targets | Features compiled in |
| --- | --- | --- |
| Python wheel | Linux x86_64/aarch64, glibc and musl | `cuda,rocm,wgpu` |
| Python wheel | Windows x86_64 | `cuda,wgpu` |
| Python wheel | macOS x86_64/arm64 | `metal` |
| Node addon | Linux x64/arm64, glibc and musl | `cuda,rocm,wgpu` |
| Node addon | Windows x64 | `cuda,wgpu` |
| Node addon | Windows arm64 | `wgpu` |
| Node addon | macOS x64/arm64 | `metal` |
| C archive | Linux x86_64/aarch64, glibc and musl | `cuda,rocm,wgpu` |
| C archive | Windows x86_64 | `cuda,wgpu` |
| C archive | Windows arm64 | `wgpu` |
| C archive | macOS x86_64/arm64 | `metal` |
| Kotlin Android AAR | Android arm64/armv7/x86/x86_64 | `flex` only for now |
| Kotlin JVM host library | Built locally, not published as a prebuilt native library | Same OS/arch split if added |
| WASM | wasm32-unknown-unknown | `flex` + SIMD128 |

CUDA and ROCm are Linux/Windows builds only; ROCm is not enabled on Windows. On Linux, `cuda,rocm,wgpu` covers NVIDIA (CUDA preferred), AMD (ROCm preferred) and other Vulkan/DX12 GPUs via wgpu; any machine without a usable driver falls back to Flex. On macOS, Metal is the accelerator and wgpu is unnecessary. On Windows arm64 no CUDA/ROCm build is practical here, so wgpu is the only accelerator. WASM remains synchronous Flex; Vulkan/wgpu are not compiled there.

## Android and WASM research

- Android: Burn's wgpu documentation lists Vulkan and OpenGL as supported on Android, and CubeCL's wgpu runtime reports the same platform support. The Rust path should therefore compile for Android, but device initialization, shader compilation, GPU limits and fallback behavior have not been validated on an Android device or emulator here. The AAR stays Flex-only until a `wgpu` build is smoke-tested on a real Android Vulkan driver; the Kotlin/JNI crate already accepts `--features wgpu` for that test.
- WASM: Burn's wgpu backend supports WebGPU only on WASM (Linux/Windows/macOS/Android rows are No for WebGpu), and requires the async `init_async` path plus a browser/runtime with WebGPU enabled. The current WASM API is synchronous and runs in browsers, Node, Bun, Deno and edge runtimes without a GPU; switching would make initialization async and exclude runtimes without WebGPU. Stay Flex + SIMD for WASM.

## Build and runtime notes

- CUDA and ROCm use runtime driver loading through Burn/CubeCL; release runners do not need GPU hardware. Run the workflows in dry-run mode first to confirm the container/toolchain side (CUDA/ROCm bindings compile without a toolkit, but the CUDA/LLVM build scripts should be checked on each runner image).
- A single `all` feature is not portable because CUDA targets Linux/Windows, ROCm is Linux-only, and Metal is Apple-only; the platform table above is applied by CI build flags instead.
- Artifacts get larger: local dist CLI builds measure roughly 82 MB with CUDA, 39 MB with wgpu and 18 MB with Flex alone. That is acceptable for Python/Node/Kotlin/C packages, though CI build time and package caches grow.
- Cold start is unchanged for Flex and `auto` still falls back to Flex when no GPU driver is present; accelerator initialization only happens when that backend is selected. GPU builds keep the Flex fallback and warm-up policy already exposed by the bindings.
- Release checks: run golden outputs within the existing accelerated tolerance, verify `available_backends()` reports the true machine set (Metal on macOS, CUDA/ROCm/wgpu on Linux/Windows where drivers exist, Flex with no driver), test `cpu_fallback` and warm-up behavior, and keep the Flex-only path working on no-driver machines.
