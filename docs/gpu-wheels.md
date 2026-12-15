# Platform GPU builds

Published Python, Node, Kotlin and C artifacts are currently Flex-only. The intended approach for GPU support is one artifact per platform with the relevant accelerator backends compiled in, not separate backend wheels or extras. Binary size is not a concern for language bindings, and one combined artifact keeps installation, versioning and the runtime API simple.

The Rust crate and CLI already compile multiple backends together and choose one at run time. `auto` probes the compiled backends in order (`cuda`, `rocm`, `metal`, `wgpu`, then `flex`); `available_backends()` reports what the current machine can actually run. The native bindings already expose `backend`, `available_backends()`, `cpu_fallback` and the warm-up controls; WASM stays Flex-only.

## What it would look like

Add backend passthrough features to each native binding crate (`cuda`, `metal`, `rocm`, `wgpu`, `vulkan` forwarding to the core crate; already added to Python, Node, Kotlin/JNI and C). Local and default builds remain Flex-only. The release workflows then pass a platform feature set when building the usual artifact:

| Target | Compiled backends | Runtime behavior |
| --- | --- | --- |
| Linux x86_64 (glibc), Windows x86_64 | `cuda`, `wgpu` | NVIDIA driver gives CUDA and wgpu; other GPUs use wgpu; no GPU uses Flex |
| Linux aarch64, Linux musl, Windows arm64 | `wgpu` (add `cuda` only when that target has a CUDA build toolchain) | wgpu where a graphics driver exists, else Flex |
| macOS x86_64 and arm64 | `metal` | Metal accelerator, else Flex |
| Android AAR | Flex | CUDA/Metal do not exist; mobile wgpu/Vulkan needs validation first |
| JVM desktop native library (if shipped separately) | Same OS/arch split as above | Same `available_backends()` behavior |
| WASM | Flex + SIMD | unchanged |

A single `all` feature is not portable: CUDA builds need a CUDA toolkit on the build machine and target Linux/Windows, ROCm needs the AMD toolchain, and Metal/Vulkan SDK requirements differ by host. Enabling both `cuda` and `wgpu` on the same Linux/Windows build works and is the useful "all GPUs" build; macOS only needs Metal. Because compilation happens per wheel/addon/archive, the platform matrix above is just CI build flags.

## Effort and tradeoffs

- Requesting the feature flags in the binding crates is done; changing the release workflows to pass them per target is small but needs testing because each build runner needs the right toolchain (CUDA toolkit at build time; the runtime only needs the driver). Local/self-hosted validation on a driver machine and a no-driver machine is still required.
- Artifacts get larger: local dist CLI builds measure roughly 82 MB with CUDA, 39 MB with wgpu and 18 MB with Flex alone. That is acceptable for Python/Node/Kotlin/C packages, though CI build time and package caches grow.
- Cold start is unchanged for Flex and `auto` still falls back to Flex when no GPU driver is present; accelerator initialization only happens when that backend is selected. GPU builds keep the Flex fallback and warm-up policy already exposed by the bindings.
- Release checks: run golden outputs within the existing accelerated tolerance, verify `available_backends()` reports the true machine set (Metal on macOS, CUDA/wgpu on Linux/Windows, Flex with no driver), test `cpu_fallback` and warm-up behavior, and keep the Flex-only wheel path available for unsupported targets.

Until the release workflows enable these features, published artifacts remain Flex-only; this document records the direction for replacing the earlier separate-wheel plan.
