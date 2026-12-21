//! Linker flags for macOS dynamic libraries.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // `cubecl-runtime` pulls in `buildid`, which references the host executable's
    // `_mh_execute_header` symbol on macOS. Allow ld64 to resolve it dynamically from the
    // loading executable when linking a cdylib.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo::rustc-cdylib-link-arg=-Wl,-U,__mh_execute_header");
    }
}
