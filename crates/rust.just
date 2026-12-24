# Rust workspace recipes. Run from repo root as `just rust::<recipe>`.

set working-directory := '..'
set script-interpreter := ['bash', '-euo', 'pipefail']

# Keep the date equal to `nightlyRustfmt` in flake.nix.
nightly := "nightly-2026-12-11"

# Print start/success/failure banners around a command, preserving its exit code.
step := '''
step() {
  local label=$1 s=0
  shift
  printf "\n\033[1;36m==> %s\033[0m\n" "$label" >&2
  "$@" || s=$?
  if [ $s -eq 0 ]; then
    printf "\033[1;32mOK: %s\033[0m\n" "$label" >&2
  else
    printf "\033[1;31mFAILED: %s (exit %d)\033[0m\n" "$label" "$s" >&2
  fi
  return $s
}
'''

[private]
default:
    @just --list

# Install the pinned nightly toolchain that formats Rust (only needed outside `nix develop`)
[group('setup')]
[script]
install-nightly:
    if [ -n "${RUSTFMT:-}" ]; then
        echo "using RUSTFMT=$RUSTFMT from the Nix shell"
    else
        rustup toolchain install {{ nightly }} --profile minimal --component rustfmt
    fi

# Format Rust sources with the pinned nightly rustfmt
[group('format')]
[script]
fmt:
    if [ -n "${RUSTFMT:-}" ]; then
        cargo fmt --all
    else
        cargo +{{ nightly }} fmt --all
    fi

# Check Rust formatting
[group('lint')]
[script]
fmt-check:
    if [ -n "${RUSTFMT:-}" ]; then
        cargo fmt --all --check
    else
        cargo +{{ nightly }} fmt --all --check
    fi

# Lint Rust sources with Clippy
[group('lint')]
clippy:
    cargo clippy --all-targets --workspace --features all-testable --locked -- -D warnings

# Check feature powersets for the small crates and no-default builds for the core crates
[group('lint')]
feature-checks:
    cargo hack check -p is-it-slop-preprocessing --feature-powerset --locked
    cargo hack check -p is-it-slop-model --feature-powerset --locked
    cargo check -p is-it-slop --no-default-features --locked
    cargo check -p is-it-slop-preprocessing --no-default-features --locked

# Run Rust tests with nextest (excluding PyO3/N-API cdylib crates, tested via their runtimes)
[group('test')]
test-nextest:
    cargo nextest run --profile ci --workspace --exclude is-it-slop-python --exclude is-it-slop-preprocessing-python --exclude is-it-slop-node --features all-testable --locked

# Run Rust documentation tests
[group('test')]
test-doc:
    cargo test --workspace --doc --exclude is-it-slop-python --exclude is-it-slop-preprocessing-python --exclude is-it-slop-node --features all-testable --locked

# Run all Rust tests: nextest plus doctests
[group('test')]
[script]
test:
    {{ step }}
    step 'nextest' just --justfile {{ source_file() }} test-nextest
    step 'doctests' just --justfile {{ source_file() }} test-doc

# Build workspace docs with warnings denied
[group('lint')]
docs:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --features all-testable --locked

# License, advisory, ban and source audit with cargo-deny
[group('lint')]
audit:
    cargo deny check

# Check that each published crate fits crates.io's 10 MB limit (the model's weights are most of it)
[group('release')]
[script]
package-size:
    for crate in is-it-slop-model is-it-slop-preprocessing is-it-slop; do
        files=$(cargo package -p "$crate" --list --allow-dirty)
        bytes=0
        # Generated entries (Cargo.toml.orig, .cargo_vcs_info.json) are not files on disk.
        while IFS= read -r f; do
            [ -n "$f" ] || continue
            path="crates/$crate/$f"
            if [ -f "$path" ]; then
                bytes=$((bytes + $(wc -c < "$path")))
            fi
        done <<< "$files"
        echo "$crate: $bytes bytes before compression"
        test "$bytes" -gt 50000
        test "$bytes" -lt 10000000
    done

# Find unused Rust dependencies
[group('lint')]
shear:
    cargo shear --deny-warnings
