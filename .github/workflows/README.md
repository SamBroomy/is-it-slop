# GitHub Actions Workflows

## Pipeline overview

```text
push/PR
  ├─ PR Checks ─────── fmt, clippy, Rust/C tests, Python tests, JS WASM + Node tests
  └─ Android ───────── Kotlin Rust glue, `:core:test`, Android AAR build

push to main
  └─ Crates.io Publish ── publish crates to crates.io
       │                    create GitHub Release
       ├─ PyPI Publish ──── Python wheels → PyPI
       ├─ Release Assets ── CLI binaries → GitHub Release
       └─ Android Release ─ Android AAR + Maven Central publish
```

## Workflows

| Name | File | Trigger | What it does |
| --- | --- | --- | --- |
| **PR Checks** | `CI.yaml` | `push: main` (path-filtered), `pull_request` | Rust fmt/clippy/tests/docs, C ABI tests, Python maturin + pytest, JS WASM + native Node.js tests |
| **Android** | `android.yaml` | `push: main` (path-filtered), `pull_request` | Kotlin JNI Rust tests, `:core:test` JVM suite, and `:android:assembleRelease` AAR build |
| **Crates.io Publish** | `release-plz.yaml` | `push: main` | Opens version-bump PRs (`release-pr` job); on merge: publishes to crates.io, creates git tag + GitHub Release (`release` job) |
| **PyPI Publish** | `release.yaml` | `release: published`, `workflow_dispatch` | Builds wheels for 12 targets (3 OS × 4 platforms) via maturin, publishes to PyPI via `uv publish` |
| **Android Release** | `android-release.yaml` | `release: published`, `workflow_dispatch` | Builds the Android AAR, attaches it to the GitHub Release, and publishes `:core` and `:android` to Maven Central when signing secrets are configured |
| **Release Assets** | `release-assets.yaml` | `release: published`, `workflow_dispatch` | Cross-compiles `is-it-slop` CLI for 5 targets and attaches them to the GitHub Release |

## How releases work

1. **Push to main** → `PR Checks` runs (skip if only non-code changes)
2. **Crates.io Publish** opens a version-bump PR (e.g. `release-plz-2026-...`)
3. **Merge the PR** → `PR Checks` runs again → `Crates.io Publish` publishes the crate to crates.io and creates a GitHub Release
4. **GitHub Release created** → triggers both `PyPI Publish` and `Release Assets` (parallel)
5. **Result**: new version on crates.io, PyPI, and GitHub Releases

## Manual fallback

Both `PyPI Publish` and `Release Assets` accept a `workflow_dispatch` with a `tag` input — useful if a `release: published` event was missed (e.g. PAT cascading failure).

## Feature flag matrix

| Crate | `python` | `cli` |
| --- | --- | --- |
| `is-it-slop` | `pyo3` | `clap, serde, anyhow` |
