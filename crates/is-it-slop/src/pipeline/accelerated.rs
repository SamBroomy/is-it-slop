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
//! The launch cost also means a small call is faster on the CPU, so calls below [`CPU_UP_TO`] run
//! on the Flex model under the CPU policy. Latency of one call in ms on an Apple M-series machine
//! (`input_size` group): 1 document 6.1 Metal / 3.6 Flex, 4 documents 7.5 / 5.0, 8 documents
//! 8.9 / 9.0. Flex ties Metal at 8 documents; a discrete GPU crosses lower.

/// Calls with fewer documents than this run on Flex instead of the accelerator.
pub(crate) const CPU_UP_TO: usize = 8;
