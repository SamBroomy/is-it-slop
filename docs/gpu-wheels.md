# Future GPU wheels (deferred)

Published Python, Node, Kotlin and C artifacts remain Flex-only; WASM is fixed Flex. The Rust
crate and CLI can already compile `cuda`, `rocm`, `metal`, `wgpu` and `vulkan` features, and the
native bindings expose the runtime `backend` choice, `available_backends`, `cpu_fallback` and
warm-up controls (`wait_for_device` / `warmup_policy`). Any future GPU artifact must keep those
APIs and the default Flex behavior unchanged.

## Packaging shape

- Ship backend artifacts as separate distributions or optional extras (for example
  `is-it-slop-cuda`, or `is-it-slop[cuda]` depending on `is-it-slop-cuda`), never as the default
  wheel. A default install stays small, works without a driver, and cannot select CUDA on a
  machine without an NVIDIA GPU.
- Use platform markers so installers pick the matching backend artifact, and keep one Python ABI
  tag per interpreter version as today. Mirror the split for Node optional platform packages,
  Kotlin AAR variants and C release archives.
- Keep `backend="auto"` as the default. A GPU artifact reports its backend through
  `available_backends()` and falls back to Flex while it prepares or after a runtime failure
  unless `cpu_fallback` is disabled.

## CUDA and other backends

- CUDA is the first candidate: the Rust crate already builds with Burn/CubeCL CUDA and the CLI
  exposes `--backend cuda`. Before packaging, prove runtime driver loading works without a CUDA
  toolkit on the user machine and record which `cudarc`/CUDA versions are supported. Current
  local builds need `CUDARC_CUDA_VERSION=13040` on CUDA 13.5 because cudarc supports up to 13.4.
- Test against a driver-only machine and a no-driver machine (`CUDA_VISIBLE_DEVICES=""`) to check
  `available_backends()` and the missing-device error path.
- Metal is the macOS arm64 candidate (the M5 benchmark matrix must run first; keep the current
  64-document policy until then). ROCm is Linux-only. wgpu is portable but limited by its shader
  and storage-buffer paths; Vulkan stays experimental and out of `auto` until its teardown abort
  is fixed. Android/iOS GPU wheels are out of scope until a mobile backend is validated.

## Size, matrix and release checks

- Record the wheel size of the Flex baseline and each backend artifact separately. The embedded
  model is 8.7 MB; backend libraries and runtime shader tooling add to that and should stay opt-in.
- Build matrix to fill in when implementation starts: Python/Node/Kotlin/C versions per OS and
  architecture, CUDA (Linux x86_64/aarch64, Windows x86_64), Metal (macOS arm64), ROCm (Linux
  x86_64), and the Flex fallback everywhere.
- GPU release checks: golden outputs within the existing accelerated tolerance of Flex, warm-up
  `AllowCpu`/`WaitForDevice` behavior, cooldown fallback, `available_backends()` on driver and
  no-driver machines, and a clean process exit while warm-up is running. GitHub-hosted runners do
  not provide GPUs, so these checks need a self-hosted GPU job or a manual release gate.
