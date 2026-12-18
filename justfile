# is-it-slop workspace recipes.
# Domain-specific recipes live beside the code they operate on; run `just --list` or
# `just --list <module>` (or `just <module>`) to explore them.

set script-interpreter := ['bash', '-euo', 'pipefail']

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

nightly := "nightly-2026-12-14"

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
yaml-files := "$(" + ls-files + " '*.yaml' '*.yml' | " + on-disk + " | grep -vx .github/workflows/release.yml || true)"
just-files := "$(" + ls-files + " 'justfile' '*/justfile' '*.just' | " + on-disk + ")"
shell-files := "$(" + ls-files + " '*.sh' | " + on-disk + ")"

# Show available recipes
default:
    @just --list

# Install Python dependencies and pre-commit hooks
[group('setup')]
bootstrap: && install-pre-commit
    just python::uv-sync

# Install and run pre-commit hooks
[group('setup')]
install-pre-commit:
    prek install
    prek run --all-files

# Format every source
[group('format')]
[script]
fmt:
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
[script]
fmt-just:
    files={{ just-files }}
    [ -n "$files" ] || exit 0
    for f in $files; do just --unstable --fmt --justfile "$f"; done

# Check justfile formatting
[group('lint')]
[script]
fmt-check-just:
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
[script]
fmt-check-nix:
    files={{ nix-files }}
    [ -n "$files" ] || exit 0
    nixfmt --check $files

# Lint Nix files with nixfmt, statix, deadnix and nixf-tidy
[group('lint')]
[script]
lint-nix: fmt-check-nix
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
    deslop-please

# Format TOML files
[group('format')]
fmt-toml:
    tombi format

# Check TOML formatting and lint TOML against schemas
[group('lint')]
lint-toml:
    tombi format --check
    tombi lint

# Format YAML files
[group('format')]
fmt-yaml:
    yamlfmt -conf .config/yamlfmt.yaml

# Lint YAML files, and GitHub Actions workflows with actionlint and zizmor
[group('lint')]
[script]
lint-yaml:
    files={{ yaml-files }}
    [ -n "$files" ] || exit 0
    yamllint --strict -c .config/yamllint.yaml $files
    yamlfmt -conf .config/yamlfmt.yaml -lint
    workflows=$(printf '%s\n' $files | grep '^\.github/workflows/' || true)
    [ -z "$workflows" ] || actionlint $workflows
    [ -z "$workflows" ] || zizmor --offline -q $workflows

# Format Markdown files
[group('format')]
fmt-markdown:
    rumdl fmt

# Lint Markdown files
[group('lint')]
lint-markdown:
    rumdl check

# Lint shell scripts
[group('lint')]
[script]
lint-shell:
    files={{ shell-files }}
    [ -n "$files" ] || exit 0
    shellcheck -e SC3043 $files

# Check spelling across the repo (configured in typos.toml)
[group('lint')]
lint-typos:
    typos

# Lint every source: the commit-stage hooks run each module's `lint` and the root file linters
[group('lint')]
lint:
    prek run --all-files --show-diff-on-failure

# Run Rust tests with nextest (excluding PyO3/N-API cdylib crates, tested via their runtimes)
[group('test')]
test-rust-nextest:
    cargo nextest run --profile ci --workspace --exclude is-it-slop-python --exclude is-it-slop-preprocessing-python --exclude is-it-slop-node --features all-testable --locked

# Run Rust documentation tests
[group('test')]
test-rust-doc:
    cargo test --workspace --doc --exclude is-it-slop-python --exclude is-it-slop-preprocessing-python --exclude is-it-slop-node --features all-testable --locked

# Run all Rust tests: nextest plus doctests
[group('test')]
[script]
test-rust:
    {{ step }}
    step 'nextest' just test-rust-nextest
    step 'doctests' just test-rust-doc

# Run every binding's tests (JS and Kotlin enter their Nix shell on their own)
[group('test')]
[script]
test-bindings:
    {{ step }}
    step 'Python' just python::test
    step 'C' just c::test
    step 'Kotlin Rust glue' just kotlin::test-rust
    step 'Kotlin JVM' just kotlin::test-jvm
    step 'JS' just js::test

# Run every test suite: Rust, then each binding
[group('test')]
[script]
test:
    {{ step }}
    step 'Rust' just test-rust
    step 'bindings' just test-bindings

# Full local checks in the default shell: commit-stage hooks, pre-push hooks (except the network audit) and Python tests
[group('check')]
[script]
check:
    {{ step }}
    step 'pre-commit hooks' just lint
    step 'pre-push hooks' prek run --all-files --stage pre-push --skip cargo-deny
    step 'Python tests' just python::test

alias ci := check

# Before tagging: every local check, the dependency audit and the crates.io size limit
[group('release')]
[script]
pre-release:
    {{ step }}
    step 'checks' just check
    step 'audit' just audit
    step 'package size' just package-size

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
[script]
package-size:
    for crate in is-it-slop-model is-it-slop-preprocessing is-it-slop; do
        files=$(cargo package -p "$crate" --list --allow-dirty)
        # Generated entries (Cargo.toml.orig, .cargo_vcs_info.json) are not files on disk.
        bytes=$(cd "crates/$crate" && echo "$files" | while read -r f; do [ -f "$f" ] && stat -c %s "$f"; done | paste -sd+ | bc)
        echo "$crate: $bytes bytes before compression"
        test "$bytes" -gt 50000
        test "$bytes" -lt 10000000
    done

# License, advisory, ban and source audit with cargo-deny
[group('lint')]
audit:
    cargo deny check
