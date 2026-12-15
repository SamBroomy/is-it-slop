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

nightly := "nightly-2026-10-25"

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

# Tracked files plus new files git does not ignore, minus files pending deletion.
# A path may not contain a space.
ls-files := "git ls-files --cached --others --exclude-standard --deduplicate"
on-disk := "while IFS= read -r f; do if [ -f \"$f\" ]; then echo \"$f\"; fi; done"
nix-files := "$(" + ls-files + " '*.nix' | " + on-disk + ")"
toml-files := "$(" + ls-files + " '*.toml' | " + on-disk + ")"
yaml-files := "$(" + ls-files + " '*.yaml' '*.yml' | " + on-disk + " | grep -vx .github/workflows/release.yml || true)"
just-files := "$(" + ls-files + " 'justfile' '*/justfile' '*.just' | " + on-disk + ")"
shell-files := "$(" + ls-files + " '*.sh' | " + on-disk + ")"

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
    prek install
    prek run --all-files

# Format every source
[group('format')]
fmt:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ step }}
    step 'justfiles' just fmt-just
    step 'nix' just fmt-nix
    step 'rust' just fmt-rust
    step 'python' just python::fmt
    step 'js' just js::fmt
    step 'c' just c::fmt
    step 'kotlin' just kotlin::fmt
    step 'toml' just fmt-toml
    step 'yaml' just fmt-yaml
    step 'markdown' just fmt-markdown

# Format justfiles
[group('format')]
fmt-just:
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ just-files }}
    [ -n "$files" ] || exit 0
    for f in $files; do just --unstable --fmt --justfile "$f"; done

# Check justfile formatting
[group('lint')]
fmt-check-just:
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ just-files }}
    [ -n "$files" ] || exit 0
    status=0
    for f in $files; do just --unstable --fmt --check --justfile "$f" || status=1; done
    exit $status

# Format Nix files
[group('format')]
fmt-nix:
    nix fmt

# Check Nix formatting
[group('lint')]
fmt-check-nix:
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ nix-files }}
    [ -n "$files" ] || exit 0
    nixfmt --check $files

# Lint Nix files with nixfmt, statix, deadnix and nixf-tidy
[group('lint')]
lint-nix: fmt-check-nix
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ nix-files }}
    [ -n "$files" ] || exit 0
    statix check
    deadnix --fail $files
    for f in $files; do
        out=$(nixf-tidy --variable-lookup < "$f")
        if [ "$out" != "[]" ]; then
            printf '%s: %s\n' "$f" "$out" >&2
            exit 1
        fi
    done

# Format Rust sources with the pinned nightly rustfmt
[group('format')]
fmt-rust:
    cargo +{{ nightly }} fmt --all

# Check Rust formatting
[group('lint')]
fmt-check-rust:
    cargo +{{ nightly }} fmt --all --check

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

# Find unused Rust dependencies
[group('lint')]
lint-cargo-shear:
    cargo shear --deny-warnings

# Check structural lint rules with deslop-please
[group('lint')]
lint-deslop:
    deslop-please --allow .deslop-please.allow

# Format TOML files
[group('format')]
fmt-toml:
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ toml-files }}
    [ -n "$files" ] || exit 0
    tombi format $files

# Check TOML formatting and lint TOML against schemas
[group('lint')]
lint-toml:
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ toml-files }}
    [ -n "$files" ] || exit 0
    tombi format --check $files
    tombi lint $files

# Format YAML files
[group('format')]
fmt-yaml:
    yamlfmt

# Lint YAML files and GitHub Actions workflows
[group('lint')]
lint-yaml:
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ yaml-files }}
    [ -n "$files" ] || exit 0
    yamllint --strict -c .yamllint.yaml $files
    yamlfmt -lint
    workflows=$(printf '%s\n' $files | grep '^\.github/workflows/' || true)
    [ -z "$workflows" ] || actionlint $workflows

# Format Markdown files
[group('format')]
fmt-markdown:
    markdownlint-cli2 --fix

# Lint Markdown files
[group('lint')]
lint-markdown:
    markdownlint-cli2

# Lint shell scripts
[group('lint')]
lint-shell:
    #!/usr/bin/env bash
    set -euo pipefail
    files={{ shell-files }}
    [ -n "$files" ] || exit 0
    shellcheck -e SC3043 $files

# Lint all files with the pre-commit hooks
[group('lint')]
lint:
    prek run --all-files --show-diff-on-failure

# Run all Rust and Python tests
[group('dev')]
test:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ step }}
    step 'Rust tests' just test-rust
    step 'Python tests' just python::test

# Run binding test suites (Python, C, Kotlin Rust glue, JS WASM + Node; use `nix develop .#bindings` for JDK 17, Node, wasm-bindgen, and tsc)
[group('dev')]
test-bindings:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ step }}
    step 'Python tests' just python::test
    step 'C tests' just c::test
    step 'Kotlin Rust glue tests' just kotlin::test-rust
    step 'JS tests' just js::test

# Run lightweight linters across all bindings (all tools live in the default Nix shell)
[group('lint')]
lint-bindings:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ step }}
    step 'Python lint' just python::lint
    step 'C lint' just c::lint
    step 'Kotlin lint' just kotlin::lint
    step 'JS lint' just js::lint

# Run Rust tests with nextest (excluding PyO3/N-API cdylib crates, tested via their runtimes)
[group('dev')]
test-rust-nextest:
    cargo nextest run --workspace --exclude is-it-slop-python --exclude is-it-slop-preprocessing-python --exclude is-it-slop-node --features all-testable --locked

# Run Rust documentation tests
[group('dev')]
test-rust-doc:
    cargo test --workspace --doc --exclude is-it-slop-python --exclude is-it-slop-preprocessing-python --exclude is-it-slop-node --features all-testable --locked

# Run all Rust tests: nextest plus doctests
[group('dev')]
test-rust:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ step }}
    step 'nextest' just test-rust-nextest
    step 'doctests' just test-rust-doc

# Full local checks: pre-commit hooks, pre-push hooks (except the network audit), and Python tests
[group('dev')]
check:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ step }}
    step 'pre-commit hooks' just lint
    step 'pre-push hooks' prek run --all-files --stage pre-push --skip cargo-deny
    step 'Python tests' just python::test

# Alias for `just check`
[group('dev')]
ci: check

# Pre-release validation before tagging
[group('release')]
pre-release:
    @echo "Running pre-release checks..."
    cargo +{{ nightly }} fmt --all --check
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

# Build workspace docs with warnings denied
[group('lint')]
cargo-docs:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --features all-testable --locked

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

# Security, yank and source audit with cargo-deny
[group('lint')]
audit:
    cargo deny check advisories sources -D yanked -D source-not-allowed
