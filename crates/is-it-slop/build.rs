//! Build script for the is-it-slop crate.

use std::env;

/// The backend features that run on an accelerator rather than the CPU; `cfg(accelerated)` is set
/// when any is enabled so the scheduling policy has one switch (see `pipeline::Strategy`).
const ACCELERATED_FEATURES: [&str; 6] = ["CUDA", "ROCM", "METAL", "VULKAN", "WEBGPU", "WGPU"];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(accelerated)");
    if ACCELERATED_FEATURES
        .iter()
        .any(|feature| env::var_os(format!("CARGO_FEATURE_{feature}")).is_some())
    {
        println!("cargo:rustc-cfg=accelerated");
    }
}
