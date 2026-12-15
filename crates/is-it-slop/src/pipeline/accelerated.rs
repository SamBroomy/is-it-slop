//! Scheduling policy on accelerator backends (cuda, rocm, metal, wgpu, vulkan).
//!
//! A GPU pass costs a near-constant launch and sync overhead (6-8 ms on Apple silicon, whether the
//! document has 1 chunk or 16) plus very little per chunk, and passes serialise on the device
//! queue. So many documents per pass amortise the overhead, concurrency across passes only contends
//! (25-40% slower at 32-64 per pass on 512 documents), and length-sorted grouping (see `schedule`)
//! keeps the padding batching adds small. The `strategy` sweep in `just inference::bench-gpu` over
//! the real corpus put the knee at 64 per pass on Metal: 1 / 16 / 32 / 64 / 128 gave 172 / 2465 /
//! 4294 / 4882 / 4639 docs/s on Metal, with the same shape on wgpu.
//!
//! On an RTX card (real training documents, 16,000 per run) 1 / 2 / 4 / 8 / 16 per pass gave
//! 248 / 444 / 672 / 714 / 559 docs/s through the CLI, and 64 ran out of device memory. wgpu's
//! WGSL path also caps a storage-buffer binding at 2 GB, so long documents are split by the
//! per-pass token budget in `schedule` rather than only by the document count.
//!
//! Current defaults and the benchmark method are in `docs/benchmarks.md`: Metal keeps 64 per pass
//! and CUDA/ROCm/WGPU/Vulkan use 8, all sequential. Larger batches pad more within each
//! length-sorted group, which cost 10-50% at smaller call sizes on CUDA/WGPU despite occasional
//! wins at 2048 documents; concurrent passes contend and can exhaust device memory.
//!
//! On an Apple M-series machine one call took 6.1 ms Metal / 3.6 ms Flex for 1 document, 7.5 / 5.0
//! for 4, and 8.9 / 9.0 for 8. On discrete GPUs warm calls win from one document, but a fresh
//! process pays the cold device start first.

/// Calls with fewer documents than this run on Flex instead of the accelerator.
///
/// This guards the cold-start path (a fresh CUDA process spends ~1.2 s and wgpu ~0.5 s on the
/// first device pass, while Flex is ready in ~80 ms). Warm, the device wins even at one document.
pub(crate) const CPU_UP_TO: usize = 8;
