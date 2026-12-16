# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Migrating from 0.6

The CLI moved to the `is-it-slop-cli` crate and its flags changed:

- `--classify` printed `0` for AI and `1` for Human. Its replacement, `-o binary`, prints `1` for AI and `0` for Human, at `--threshold` (0.5 without it).
- `--json` and `--jsonl` are `-o json` and `-o jsonl`; `--label` and `--score` are `-o label` and `-o score`; `--batch FILE` is `-f FILE -i lines` (or `-i json` for a JSON array); `--no-color` is `--color never`.
- JSON rows have a new shape, versioned by `schema_version`: `class`, `probabilities` and `chunk_predictions` became `classification`, `ai_probability`, `shares` and `chunks`. Enum values are lower-case machine names (`ai`, `ai_assisted`); `summary`, `reasons`, `warning_messages` and `error` are display text.
- `-o tsv` and the JSON rows write `ai`, `human`, `mixed` and `uncertain`; `-o label` and the pretty output still write `AI` and `Human`.

In the library:

- `Detector::with_backend` returns `Result` and fails with `Error::BackendUnavailable` for a backend this build or host cannot run. `warm_up` returns `Result`. Device failures come back as `Error::DeviceInit` and `Error::Device` instead of panics.
- The library no longer reads `IS_IT_SLOP_BACKEND`. Read it, `IS_IT_SLOP_CPU_FALLBACK` and `IS_IT_SLOP_WARMUP` with `Backend::from_env`, `CpuFallback::from_env` and `WarmupPolicy::from_env`.
- `Classification::AI` is `Classification::Ai`. Every public enum has `as_str()`, and serde uses the same lower-case names. `Backend::name` is `Backend::as_str`.
- `Strategy::new` takes `NonZeroUsize`, and its fields are getters. `with_strategy_overrides` is `with_docs_per_forward` and `with_concurrency`. A strategy no longer forces an accelerated build onto the device: small calls and calls during warm-up still run on Flex. Use `WarmupPolicy::WaitForDevice` to keep every call on the device.
- Dropping a `Detector` no longer waits for accelerator warm-up; call `is_it_slop::finish_warmup()` before exit.
- `MIXED_MIN_SHARE`, `STRENGTH_*_MARGIN` and `BRANCH_SPLIT_GAP` moved to `is_it_slop::decision`. `Threshold` no longer implements `Default`.

In the language bindings:

- Classifications and span verdicts use the CLI's machine names: Python `Classification.AI == "ai"` (`.label` gives `"AI"`), JS `"ai"` and `"ai_assisted"`, Kotlin `.wire` (Basis and Strength `label` is now `wire`).
- An unset backend, CPU-fallback or warm-up option reads its `IS_IT_SLOP_*` variable. Python and Kotlin `cpu_fallback`/`wait_for_device` default to `None`/`null`.
- Device failures raise `RuntimeError` (Python), `IsItSlopException` (Kotlin) or return `IS_IT_SLOP_ERR_DEVICE` (C). `warm_up` takes backend options and reports failures.
- New `backend_info` and `fallback_report` in Python, Node, Kotlin and C; Node adds `analyzeAsync`, `analyzeBatchAsync` and `analyzeEachAsync`.
- C: `IsItSlopOptions` starts with `struct_size` and gains the `warmup_policy` field the header was missing; build options with `is_it_slop_options_default()`. `is_it_slop_warm_up` takes options; call `is_it_slop_finish_warmup()` before exit.

## [0.6.3](https://github.com/SamBroomy/is-it-slop/compare/v0.6.2...v0.6.3) - 2026-06-02

### Fixed

- fix linker and artifact names

### Other

- updated readme

## [0.6.2](https://github.com/SamBroomy/is-it-slop/compare/v0.6.1...v0.6.2) - 2026-06-02

### Other

- update readme

## [0.6.1](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0...v0.6.1) - 2026-06-02

### Added

- added android/kotlin bindings

## [0.6.0](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0-beta.1...v0.6.0) - 2026-06-01

### Other

- update readme

## [0.6.0-beta.1](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0-beta.0...v0.6.0-beta.1) - 2026-06-01

### Other

- update Cargo.lock dependencies

## [0.6.0-alpha.5](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0-alpha.4...v0.6.0-alpha.5) - 2026-06-01

### Fixed

- binstall pkg-fmt

### Other

- updated readme
- self update & brew installs

## [0.6.0-alpha.4](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0-alpha.3...v0.6.0-alpha.4) - 2026-05-18

### Other

- cleanup of files and dirs
- workflow, documentation, display output

## [0.6.0-alpha.3](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0-alpha.2...v0.6.0-alpha.3) - 2026-05-05

### Other

- ci updates

## [0.6.0-alpha.2](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0-alpha.1...v0.6.0-alpha.2) - 2026-05-04

### Other

- remove mimalloc
- remove mimalloc to fix static TLS allocate error

## [0.6.0-alpha.1](https://github.com/SamBroomy/is-it-slop/compare/v0.6.0-alpha.0...v0.6.0-alpha.1) - 2026-05-04

### Other

- release v0.6.0-alpha.0

## [0.6.0-alpha.0](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0...v0.6.0-alpha.0) - 2026-05-04

### Fixed

- fixed tests

### Other

- readme update
- artifacts released
- v0.6
- profiled code and uses batch pre-processing

## [0.5.0-beta.7](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0-beta.6...v0.5.0-beta.7) - 2026-02-18

### Fixed

- native-tls 0.2.17 breaks builds, pinning 0.2.16 for now

## [0.5.0-beta.6](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0-beta.5...v0.5.0-beta.6) - 2026-02-18

### Other

- update Cargo.lock dependencies

## [0.5.0-beta.4](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0-beta.3...v0.5.0-beta.4) - 2026-02-18

### Fixed

- upload using uv not maturin

## [0.5.0-beta.3](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0-beta.2...v0.5.0-beta.3) - 2026-02-18

### Other

- added docs to see if release-me works

## [0.5.0-beta.2](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0-beta.1...v0.5.0-beta.2) - 2026-02-18

### Other

- added docs to see if release-me works

## [0.5.0-beta.1](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0-beta.0...v0.5.0-beta.1) - 2026-02-17

### Other

- update Cargo.lock dependencies

## [0.5.0-alpha.1](https://github.com/SamBroomy/is-it-slop/compare/v0.5.0-alpha.0...v0.5.0-alpha.1) - 2026-02-17

### Other

- workflow changes

## [0.5.0-alpha.0](https://github.com/SamBroomy/is-it-slop/compare/v0.4.0...v0.5.0-alpha.0) - 2026-02-17

### Fixed

- fixed tests

### Other

- chunking
- Update README.md
- updated repo metadata
- updated repo metadata
- fmt
- stub model (no model download for docs build)
