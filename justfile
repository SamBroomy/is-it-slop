# is-it-slop workspace recipes.
# Domain-specific recipes live beside the code they operate on; run `just --list` or
# `just --list <module>` (or `just <module>`) to explore them.

mod kotlin
mod c
mod js
mod cli 'crates/is-it-slop-cli'
mod curation 'python/curation'
mod inference 'crates/is-it-slop'
mod python
mod pytraining 'python/training'
mod eval 'crates/is-it-slop-eval'
mod install-test 'install-tests'

# Show available recipes
default:
    @just --list

# Install Python dependencies and pre-commit hooks
[group('setup')]
bootstrap: && install-pre-commit
    uv sync --dev --all-extras --all-groups

# Install and run pre-commit hooks
[group('setup')]
install-pre-commit:
    uv run prek install
    uv run prek run --all-files

# Run all Rust and Python tests
[group('dev')]
test: test-rust python::test

# Run binding test suites (Python, C, Kotlin Rust glue, JS WASM + Node; use `nix develop .#bindings` for JDK 17, Node, wasm-bindgen, and tsc)
[group('dev')]
test-bindings: python::test c::test kotlin::test-rust js::test

# Run lightweight linters across all bindings (all tools live in the default Nix shell)
[group('lint')]
lint-bindings: python::lint c::lint kotlin::lint js::lint

# Run Rust tests across the workspace (excluding PyO3/N-API cdylib crates, tested via their runtimes)
[group('dev')]
test-rust:
    cargo test --workspace --exclude is-it-slop-python --exclude is-it-slop-preprocessing-python --exclude is-it-slop-node --features all-testable

# Full CI check locally (format + clippy + tests + docs)
[group('dev')]
check:
    cargo +nightly fmt --all --check
    cargo clippy --all-targets --workspace --features all-testable -- -D warnings
    cargo check -p is-it-slop --no-default-features
    cargo check -p is-it-slop-preprocessing --no-default-features
    just test-rust
    cargo doc --workspace --no-deps --features all-testable

# Pre-release validation before tagging
[group('release')]
pre-release:
    @echo "Running pre-release checks..."
    cargo +nightly fmt --all --check
    cargo clippy --all-targets --workspace --features all-testable -- -D warnings
    cargo test -p is-it-slop-preprocessing --features all-testable
    cargo test -p is-it-slop --features all-testable
    cargo test -p is-it-slop-cli --features all-testable
    cargo doc --workspace --no-deps --features all-testable
    cargo package -p is-it-slop-preprocessing -p is-it-slop-model -p is-it-slop -p is-it-slop-cli --no-verify --allow-dirty
    @echo "All pre-release checks passed."

# Check one cross target in the dedicated Nix shell (e.g. just cross-check aarch64-unknown-linux-gnu "wgpu")
[group('dev')]
cross-check target="aarch64-unknown-linux-gnu" features="wgpu":
    nix develop .#cross -c cargo check -p is-it-slop --target {{ target }} --features {{ features }}

# Show workspace and model versions
[group('dev')]
show-versions:
    @echo "=== Package Versions ==="
    @echo "Workspace:" && grep '^version' Cargo.toml | head -1
    @echo "Model:    " && grep 'const MODEL_VERSION' crates/is-it-slop-model/build.rs | head -1

# Build workspace docs
[group('lint')]
cargo-docs:
    cargo doc --workspace --no-deps --features all-testable

# Check that each published crate fits crates.io's 10 MB limit (the model's weights are most of it)
[group('release')]
package-size:
    #!/usr/bin/env bash
    set -euo pipefail
    for crate in is-it-slop-model is-it-slop-preprocessing is-it-slop; do
        files=$(cargo package -p "$crate" --list --allow-dirty)
        # Generated entries (Cargo.toml.orig, .cargo_vcs_info.json) are not files on disk.
        bytes=$(cd "crates/$crate" && echo "$files" | while read -r f; do [ -f "$f" ] && stat -c %s "$f"; done | paste -sd+ | bc)
        echo "$crate: $bytes bytes before compression"
        test "$bytes" -gt 50000
        test "$bytes" -lt 10000000
    done

# Security and yank audit
[group('lint')]
cargo-audit:
    cargo audit --deny unsound --deny yanked
