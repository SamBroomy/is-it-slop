# is-it-slop workspace recipes.
# Domain-specific recipes live beside the code they operate on; run `just --list` or
# `just --list <module>` (or `just <module>`) to explore them.

set script-interpreter := ['bash', '-euo', 'pipefail']

mod rust 'crates/rust.just'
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

# Show available recipes
default:
    @just --list

# Install the pinned nightly rustfmt, the Python dependencies and the git hooks
[group('setup')]
bootstrap: rust::install-nightly && install-pre-commit
    just python::uv-sync

# Install the git hooks and run them on every file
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
    step 'rust' just rust::fmt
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
    files=()
    while IFS= read -r f; do [ -f "$f" ] && files+=("$f"); done < <(git ls-files --cached --others --exclude-standard --deduplicate -- 'justfile' '*/justfile' '*.just')
    [ ${#files[@]} -gt 0 ] || exit 0
    for f in "${files[@]}"; do just --unstable --fmt --justfile "$f"; done

# Check justfile formatting
[group('lint')]
[script]
fmt-check-just:
    files=()
    while IFS= read -r f; do [ -f "$f" ] && files+=("$f"); done < <(git ls-files --cached --others --exclude-standard --deduplicate -- 'justfile' '*/justfile' '*.just')
    [ ${#files[@]} -gt 0 ] || exit 0
    status=0
    for f in "${files[@]}"; do just --unstable --fmt --check --justfile "$f" || status=1; done
    exit $status

# Format Nix files
[group('format')]
fmt-nix:
    nix fmt

# Check Nix formatting
[group('lint')]
[script]
fmt-check-nix:
    files=()
    while IFS= read -r f; do [ -f "$f" ] && files+=("$f"); done < <(git ls-files --cached --others --exclude-standard --deduplicate -- '*.nix')
    [ ${#files[@]} -gt 0 ] || exit 0
    nixfmt --check "${files[@]}"

# Lint Nix files with nixfmt, statix, deadnix and nixf-tidy
[group('lint')]
[script]
lint-nix: fmt-check-nix
    files=()
    while IFS= read -r f; do [ -f "$f" ] && files+=("$f"); done < <(git ls-files --cached --others --exclude-standard --deduplicate -- '*.nix')
    [ ${#files[@]} -gt 0 ] || exit 0
    statix check
    deadnix --fail "${files[@]}"
    for f in "${files[@]}"; do
        out=$(nixf-tidy --variable-lookup < "$f")
        if [ "$out" != "[]" ]; then
            printf '%s: %s\n' "$f" "$out" >&2
            exit 1
        fi
    done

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
    files=()
    workflows=()
    while IFS= read -r f; do
        if [ -f "$f" ] && [ "$f" != ".github/workflows/release.yml" ]; then
            files+=("$f")
            case "$f" in .github/workflows/*) workflows+=("$f") ;; esac
        fi
    done < <(git ls-files --cached --others --exclude-standard --deduplicate -- '*.yaml' '*.yml')
    [ ${#files[@]} -gt 0 ] || exit 0
    yamllint --strict -c .config/yamllint.yaml "${files[@]}"
    yamlfmt -conf .config/yamlfmt.yaml -lint
    if [ ${#workflows[@]} -gt 0 ]; then
        actionlint "${workflows[@]}"
        zizmor --offline -q "${workflows[@]}"
    fi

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
    files=()
    while IFS= read -r f; do [ -f "$f" ] && files+=("$f"); done < <(git ls-files --cached --others --exclude-standard --deduplicate -- '*.sh')
    [ ${#files[@]} -gt 0 ] || exit 0
    shellcheck -e SC3043 "${files[@]}"

# Check that each package's LICENSE copy matches the root LICENSE (copies, not symlinks: Windows checkouts turn symlinks into text files)
[group('lint')]
[script]
lint-license:
    status=0
    for f in $(git ls-files -- '*/LICENSE'); do
        [ ! -L "$f" ] || { echo "$f must be a copy, not a symlink" >&2; status=1; continue; }
        cmp -s LICENSE "$f" || { echo "$f differs from LICENSE; copy it again: cp LICENSE $f" >&2; status=1; }
    done
    exit $status

# Check spelling across the repo (configured in typos.toml)
[group('lint')]
lint-typos:
    typos

# Run the commit-stage hooks on every file
[group('lint')]
lint:
    prek run --all-files --show-diff-on-failure

# Run every binding's tests (the Android build is not among them)
[group('test')]
[script]
test-bindings:
    {{ step }}
    step 'Python' just python::test
    step 'C' just c::test
    step 'Kotlin' just kotlin::test
    step 'JS' just js::test

# Run every test suite: Rust, bindings, and Python curation/training
[group('test')]
[script]
test:
    {{ step }}
    step 'Rust' just rust::test
    step 'bindings' just test-bindings
    step 'curation' just curation::test
    step 'training' just pytraining::test

# Local checks: the commit and pre-push hooks (no audit), then every binding, curation and training test
[group('check')]
[script]
check:
    {{ step }}
    step 'uv sync' just python::uv-sync
    step 'pre-commit hooks' just lint
    step 'pre-push hooks' prek run --all-files --stage pre-push --skip cargo-deny --skip uv-sync
    step 'bindings' just test-bindings
    step 'curation' just curation::test
    step 'training' just pytraining::test

# Before tagging: every local check, the dependency audit and the crates.io size limit
[group('release')]
[script]
pre-release:
    {{ step }}
    step 'checks' just check
    step 'audit' just rust::audit
    step 'package size' just rust::package-size

# Check one cross target in the dedicated Nix shell (e.g. just cross-check aarch64-unknown-linux-gnu "wgpu")
[group('dev')]
cross-check target="aarch64-unknown-linux-gnu" features="wgpu":
    nix develop .#cross -c cargo check -p is-it-slop --target {{ target }} --features {{ features }}

# Show workspace and model versions
[group('dev')]
show-versions:
    @echo "workspace: $(cargo pkgid -p is-it-slop | sed 's/.*[#@]//')"
    @echo "model:     $(sed -n 's/.*MODEL_VERSION: &str = "\([^"]*\)".*/\1/p' crates/is-it-slop-model/build.rs)"
