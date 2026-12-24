# Inference benchmark methodology and results

Flex scores ~712 mixed documents per second on 24 Linux CPUs (522 on an Apple M5 Pro); CUDA scores ~1,955 to 2,084, Vulkan F16 ~2,149, and Metal 4 F16 ~1,119 (see "Warm throughput: current v0.7.0").

Measured on two machines:

- Linux x86_64 (Intel Core Ultra 9 285HX, 24 logical CPUs, no AVX-512 exposed, NVIDIA RTX PRO 4000 Blackwell SFF 24 GiB, driver `620.73.04`, CUDA `13.5`, Linux kernel 7.0.0) on 2026-12-24 with the shipped model `7.0.0` (earlier baseline sweeps, cold-start, and CLI tables were measured 2026-12-15 to 2026-12-17 on the same hardware).
- macOS arm64 (Apple M5 Pro, 15 CPU cores, 16 GPU cores, 24 GiB unified memory, Metal 4, Darwin 25.6.0) on 2026-12-24 with the shipped model `7.0.0` (earlier baseline sweeps, cold-start, and CLI routing tables were measured 2026-12-19 to 2026-12-20).

Benchmarks ran on idle machines with builds and tests stopped. The harness is `crates/is-it-slop/benches/matrix.rs` (recipes in `crates/is-it-slop/justfile`), plus `crates/is-it-slop/benches/stages.rs` for per-stage Flex breakdowns. Baseline sweep CSVs are in [`benchmarks/results.csv`](benchmarks/results.csv) (Linux) and [`benchmarks/metal_results.csv`](benchmarks/metal_results.csv) (macOS/Metal), with plots in [`benchmarks/plots/`](benchmarks/plots/). Each backend ran in its own process with `CpuFallback::Disabled`, so a failed device pass fails the run instead of silently scoring on Flex.

## Corpora

`python/training/bench_corpus.py` samples `data/7.0.0/train.parquet` deterministically (seed 42) into three 16,384-document JSONL files under `target/bench-corpus/`:

| Corpus | Selection | Mean chars | p50 | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| `mixed` | uniform random sample | 2098 | 1317 | 6231 | 95,987 |
| `short` | `<= 500` chars | 266 | 260 | 474 | 500 |
| `long` | `3000..=12000` chars | 5001 | 4407 | 9179 | 11,999 |

Requested counts are prefixes of these fixed, shuffled samples, so 1, 2, ... 16,384 are nested.

## Method

- **Warm throughput/latency**: one or two warm-up calls per strategy/shape, then `--repeats` timed calls; median ms and docs/s are recorded.
- **Cold start**: `--mode cold` spawns a fresh child process per sample; the child records its first `analyze_each` call and a second call, and the parent records their medians, `startup = first - second`, and full child process wall time. `process_ms` includes reading the 16k-document corpus in the child, so use `first_ms`/`startup_ms` for model/device comparison.
- **Shape compile**: `--mode shape` warms the model on 8 documents, then runs the target configuration (512 documents) and records `startup = first target call - second target call`, isolating kernel compilation for new sequence shapes.
- **Strategy sweep**: `docs_per_forward` in 1, 2, 4, 8, 16, 32, 64 and both sequential and concurrent scheduling, plus `auto` (backend default).
- `x86-v4` needs AVX-512 hardware and ROCm needs AMD hardware; neither was measured. `apple-amx` and Metal were measured on the Apple M5 Pro (below). Vulkan is experimental and `auto` never chooses it.

## Warm throughput: current v0.7.0

Measured 2026-12-24 with the shipped `7.0.0` model and default `auto` scheduling (flat-chunk ragged packing, multi-chunk Flex parallelism, in-place Flex GELU and L2-resident window pools, GEMM `lex_conv`, batched `Transaction` readbacks, `F16` on Metal/WGPU/Vulkan, `F32`/TF32 + thread-local CUDA graphs on CUDA, and 32-doc / 12,288-token GPU passes).

### Linux GPU (`auto`, docs/s; 1-doc column also shows median ms)

| Backend | Corpus | 1 | 8 | 64 | 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| `cuda` (F32/TF32) | short | 963 (1.04 ms) | 4,648 | 7,269 | 10,498 |
| `cuda` (F32/TF32) | mixed | 705 (1.42 ms) | 1,363 | 2,084 | 1,955 |
| `cuda` (F32/TF32) | long | 670 (1.49 ms) | 722 | 890 | 885 |
| `vulkan` (F16) | short | 349 (2.87 ms) | 2,437 | 6,940 | 8,421 |
| `vulkan` (F16) | mixed | 338 (2.96 ms) | 1,383 | 2,120 | 2,149 |
| `vulkan` (F16) | long | 324 (3.08 ms) | 787 | 985 | 1,084 |

`vulkan` (`F16`) uses SPIR-V cooperative matrix (`VK_KHR_cooperative_matrix`) on Blackwell and reaches 1,084 docs/s on `long` at 512 documents, 22% ahead of `cuda` (`F32`/TF32). On 23,869 holdout documents, `F16` stays within `-0.000003` ROC-AUC of `F32` (median per-document score diff `6e-6`, p99 `1.3e-3`, max `4.0e-3`, 2 verdict flips out of 23,869).

### Linux Flex CPU scaling (Intel Core Ultra 9 285HX, `RAYON_NUM_THREADS`)

| Threads | Short 1 doc | Mixed 1 doc | Long 1 doc | Short 256 (docs/s) | Mixed 256 (docs/s) | Long 256 (docs/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.86 ms | 25.86 ms | 24.86 ms | 448 | 58 | 26 |
| 4 | 4.06 ms | 13.99 ms | 13.39 ms | 1,714 | 232 | 101 |
| 8 | 3.83 ms | 13.67 ms | 13.67 ms | 3,167 | 430 | 186 |
| 24 | 3.85 ms | 13.38 ms | 13.57 ms | 5,070 | 712 | 302 |

Splitting multi-chunk Flex documents across rayon threads cuts single-document latency on `mixed` and `long` nearly in half from 4 threads up, while keeping each chunk's working set in L2 cache at high thread counts.

### Apple M5 Pro (`auto`, 15 CPU cores / 16 GPU cores, Metal 4)

| Backend | Corpus | 1 doc | 8 (docs/s) | 512 (docs/s) |
| --- | --- | ---: | ---: | ---: |
| `flex` (M5 Pro CPU, 15 threads) | short | 4.84 ms | — | 3,877 |
| `flex` (M5 Pro CPU, 15 threads) | mixed | 11.15 ms | — | 522 |
| `flex` (M5 Pro CPU, 15 threads) | long | 11.14 ms | — | 223 |
| `metal` (F16) | short | — | — | 5,556 |
| `metal` (F16) | mixed | — | 785 | 1,119 |
| `metal` (F16) | long | — | 422 | 534 |

Cold-start `mixed` at 64 documents stayed ~1.62 s on Metal after switching to flat-chunk ragged packing (no extra shader compilations).

## Baseline full-range scaling, batch knees, cold start and CLI routing

The sections below record the full 1-to-16,384 count sweeps, strategy knees, cold-start profiles, and CLI routing measurements collected on 2026-12-15 to 2026-12-20 (before the flat-chunk, F16, Flex, and CUDA graph pass above). They remain in [`benchmarks/results.csv`](benchmarks/results.csv), [`benchmarks/metal_results.csv`](benchmarks/metal_results.csv), and [`benchmarks/plots/`](benchmarks/plots/) because the relative scaling shape, cold-start costs, and CLI pipeline tradeoffs carry over.

### Baseline warm throughput (2026-12-15, pre-optimization, docs/s)

These runs sent accelerated calls under 8 documents to Flex, so the 1-document rows are Flex speed on every backend; from 8 documents the accelerator scored every call.

| Backend | Corpus | 1 | 8 | 64 | 512 | 2048 | 16,384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flex | mixed | 21 | 55 | 144 | 230 | 260 | 241 |
| flex | short | 55 | 285 | 679 | 752 | 773 | 733 |
| flex | long | 4 | 33 | 95 | 113 | 112 | 111 |
| cuda | mixed | 22 | 829 | 1206 | 1392 | 1398 | 1289 |
| cuda | short | 57 | 3011 | 3021 | 3019 | 3075 | 2933 |
| cuda | long | 4 | 416 | 713 | 746 | 728 | 717 |
| wgpu | mixed | 22 | 497 | 669 | 763 | 806 | 811 |
| wgpu | short | 57 | 1458 | 1474 | 1491 | 1427 | 1449 |
| wgpu | long | 4 | 265 | 430 | 452 | 415 | 453 |

![Default-policy throughput against document count](benchmarks/plots/warm_auto_by_count.png)

### Batch/concurrency knee (pre-flat-chunk baseline)

Before flat-chunk ragged packing, larger `docs_per_forward` values padded every document in a group to the longest document's chunk count, peaking at 8 docs/forward (`mixed`, 512 documents, docs/s):

| docs/forward | cuda seq | cuda par | wgpu seq | wgpu par |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 294 | 83 | 170 | 108 |
| 2 | 524 | 167 | 321 | 285 |
| 4 | 879 | 313 | 578 | 532 |
| 8 | 1238 | 630 | 782 | 736 |
| 16 | 1290 | OOM | 837 | 793 |
| 32 | 1083 | — | 757 | 774 |
| 64 | 771 | — | 586 | OOM |

With flat-chunk packing, trunk compute and readbacks contain zero padded chunk slots, removing the mixed-length padding penalty. Sweeping `docs_per_forward` on flat-chunk passes showed 32 docs/forward paired with a 12,288-token (48-chunk) L2 budget maximizes both `short` (32 docs/pass) and `mixed`/`long` (around 8–16 docs/pass) across CUDA, Vulkan, and Metal.

Flex mixed, 256 documents (docs/s, baseline):

| Strategy | docs/s | Strategy | docs/s |
| --- | ---: | --- | ---: |
| auto (1, concurrent) | 192 | 1, sequential | 19 |
| 1, concurrent | 212 | 2, sequential | 19 |
| 2, concurrent | 168 | 4, sequential | 18 |
| 4, concurrent | 102 | 8, sequential | 16 |
| 8, concurrent | 61 | 16, sequential | 13 |
| 16, concurrent | 34 | 32, sequential | 10 |
| 32, concurrent | 18 | 64, sequential | 7 |

Flex stays at 1 document per pass, concurrent; batching documents together on Flex enlarges working sets past L2/L3 and loses throughput.

![CUDA batch knee](benchmarks/plots/warm_batch_cuda_mixed_512.png)
![WGPU batch knee](benchmarks/plots/warm_batch_wgpu_mixed_512.png)
![Flex batch knee](benchmarks/plots/warm_batch_flex_mixed_256.png)

### CPU/GPU crossover and cold start (baseline)

Warm call in ms, scored on Flex and on the device:

| Backend/corpus | 1 doc Flex | 1 doc device | 4 docs Flex | 4 docs device |
| --- | ---: | ---: | ---: | ---: |
| cuda mixed | 45.99 | 2.49 | 47.15 | 2.93 |
| cuda short | 17.44 | 2.47 | 20.64 | 2.24 |
| cuda long | 226.03 | 3.13 | 233.71 | 9.35 |
| wgpu mixed | 44.80 | 4.61 | 46.98 | 5.40 |
| wgpu short | 17.43 | 4.19 | 27.85 | 4.68 |
| wgpu long | 224.55 | 6.40 | 234.87 | 16.90 |

Warm, the device wins from one document on CUDA/WGPU; cold start is the opposite:

| Backend/corpus | mode | first ms | startup ms |
| --- | --- | ---: | ---: |
| flex mixed 1 | Flex | 81.3 | 34.9 |
| cuda mixed 1 | Flex | 82.6 | 36.4 |
| cuda mixed 1 | device | 1223.0 | 1219.7 |
| cuda mixed 8 | auto/device | ~1215 | ~1205 |
| cuda mixed 64 | auto | 1620.0 | 1565.2 |
| wgpu mixed 1 | Flex | 80.9 | 34.3 |
| wgpu mixed 1 | device | 510.9 | 504.0 |
| wgpu mixed 8 | auto/device | ~518 | ~498 |
| wgpu mixed 64 | auto | 600.5 | 508.5 |

CUDA cold `startup_ms` rises from ~1.2 s at 8 docs to ~1.57 s at 64 docs because more shapes are compiled in the first call; wgpu stays ~0.5 s. A one-shot single-document GPU call therefore loses to Flex, while a warm GPU wins by an order of magnitude.

Per-shape compile cost after the model is warm (`--mode shape`, 512-document target):

| docs/forward | cuda startup ms | wgpu startup ms |
| ---: | ---: | ---: |
| 1 | 523 | 0 |
| 2 | 404 | 0 |
| 4 | 446 | 66 |
| 8 | 603 | 30 |
| 16 | 545 | 46 |
| 32 | 616 | 37 |
| 64 | 526 | 89 |

![Cold first call, CUDA](benchmarks/plots/cold_first_cuda.png)
![Cold start-up, CUDA](benchmarks/plots/cold_startup_cuda.png)
![Cold first call, WGPU](benchmarks/plots/cold_first_wgpu.png)

### Choosing Flex or the device

On 2026-12-17 (24 logical CPUs, RTX PRO 4000 Blackwell SFF), whole-process wall time for one `analyze_each` call on N mixed documents, then exit: `flex` names Flex, `auto` picks per call, `device` names the accelerator and prepares it before scoring. hyperfine medians of 3 runs, ms:

| docs | wgpu flex | wgpu auto | wgpu device | cuda flex | cuda auto | cuda device |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 207 | 218 | 664 | 213 | 165 | 1799 |
| 8 | 258 | 265 | 640 | 333 | 201 | 1840 |
| 16 | 602 | 606 | 719 | 702 | 577 | 1827 |
| 32 | 639 | 629 | 723 | 720 | 613 | 1975 |
| 64 | 665 | 693 | 732 | 715 | 666 | 2101 |
| 128 | 837 | 970 | 811 | 1007 | 919 | 2318 |
| 256 | 1465 | 1147 | 954 | 1662 | 1530 | 2024 |
| 384 | 2015 | 1325 | 1122 | 1915 | 1967 | 2188 |
| 512 | 2428 | 1503 | 1265 | 2367 | 2584 | 2265 |
| 1024 | 4621 | 2252 | 1889 | 4510 | 2933 | 2559 |
| 2048 | 9774 | 4670 | 4492 | 8811 | 3705 | 3308 |

![One call per process: Flex, auto and the device](benchmarks/plots/first_call_modes.png)

`auto` starts each call on Flex and times every document: its rate is the forward-pass time summed over Flex's threads. Once 32 documents have been timed in the process, it prepares the device as soon as the Flex time spent plus the time it predicts for the documents not yet started reaches the backend's start budget (wgpu 0.6 s, Metal and Vulkan 1.2 s, CUDA and ROCm 2.5 s); the documents Flex has started finish there and the rest move to the device. Because `auto` adapts dynamically to observed Flex throughput, the faster v0.7.0 Flex path naturally keeps larger one-shot calls on CPU until the workload genuinely pays off device start-up.

### CLI wall time (whole process, baseline)

`just cli::bench` on 2026-12-15, dist-profile binaries, hyperfine with 2 warm-ups and 10 runs (mean wall time, cold process including model/accelerator start-up; scenarios are one short text, one long text, and the 128-row `crates/is-it-slop/benches/corpus.jsonl` through `-i jsonl -o jsonl`):

| Scenario | flex | cuda | vulkan | wgpu |
| --- | ---: | ---: | ---: | ---: |
| short | 70 ms | 1345 ms | 1189 ms | 752 ms |
| long | 170 ms | 1367 ms | 1195 ms | 749 ms |
| corpus (128 docs) | 985 ms | 1731 ms | 1513 ms | 1164 ms |

Peak RSS was 51/324/353/354 MiB (short) and 476/745/785/779 MiB (corpus) for flex/cuda/vulkan/wgpu. For a one-shot small input, use `auto` (which stays on Flex without starting an accelerator) or plain Flex; the warm throughput tables above are the right comparison for long-lived workers.

Pipeline settings, whole-process wall time in seconds (single runs, `-i jsonl -o jsonl` on mixed documents):

| Documents | Backend | Setting | Seconds |
| --- | --- | --- | --- |
| 512 | flex | batch size 64 / 128 / 256 / 512 | 4.3 / 3.3 / 2.95 / 2.8 |
| 512 | flex | batch 256, threads 1 / 2 / 4 | 2.95 / 2.7 / 2.65 |
| 512 | flex | four input files, readers 1 / 4 | 3.14 / 3.20 |
| 512 | cuda | batch size 128 / 256 / 512 | 3.3 / 3.2 / 3.0 |
| 512 | cuda | batch 256, threads 1 / 2 / 4 | 3.2 / 3.0 / 2.95 |
| 512 | cuda | four input files, readers 1 / 4 | 2.97 / 2.95 |
| 2048 | flex | workers 1 / 2 / 4 / 8 / 24 | 11.4 / 10.3 / 10.6 / 10.2 / 10.0 |
| 2048 | flex | eight input files, 8 readers, workers 1 / 24 | 11.86 / 9.95 |

Larger batches and more workers give roughly 5-10% and keep streaming latency low, so the CLI defaults are batch 256, up to 8 Flex workers, 2 accelerator workers, and up to 4 readers when several files are given.

### Apple Silicon baseline sweeps (`apple-amx`, cold start, and CLI routing)

Measured 2026-12-19–20 on the Apple M5 Pro (`benchmarks/metal_results.csv`, before the 2026-12-24 optimization pass above):

- **`apple-amx`:** within ~0–3% of plain Flex across every corpus and count (within run noise, because `ConvLexV2` at `batch=1` is dominated by depthwise 1D convolutions and narrow projections rather than large GEMMs). Kept off by default.
- **Cold start (`--mode cold`, 5 samples):** `flex` mixed 1 doc `first = 106.3 ms` (`startup = 15.2 ms`); `metal` `first = 1041 ms` (`startup = 1028 ms`) at 1 doc, `921 ms` (`877 ms`) at 8 docs, `1207 ms` (`1111 ms`) at 64 docs.
- **Per-shape compile (`metal`, seq, 512 mixed docs, 3 samples):** `768 ms` at batch 1, `542 ms` at batch 2, `512 ms` at batch 4, `313 ms` at batch 8, `297 ms` at batch 16, `304 ms` at batch 32, `191 ms` at batch 64.

![Metal batch knee](benchmarks/plots/warm_batch_metal_mixed_512.png)
![Metal warm throughput by count](benchmarks/plots/warm_count_metal_mixed.png)
![Cold first call, Metal](benchmarks/plots/cold_first_metal.png)
![Cold start-up, Metal](benchmarks/plots/cold_startup_metal.png)

## Decisions

- **Flex** scores 1 document per forward pass, concurrent, and splits multi-chunk documents across rayon threads. In-place rational GELU and single-allocation L2-resident positional pooling keep working sets in L2 cache. `apple-amx` stays off by default.
- **CUDA, ROCm, Metal, wgpu and Vulkan** use up to 32 documents per forward pass, sequential, capped at a 12,288-token (48-chunk) L2 budget per pass (`DEFAULT_GPU_TOKEN_BUDGET`) with flat-chunk ragged packing so trunk compute and readbacks contain zero padded chunk slots. Explicit `docs_per_forward` overrides use the 262,144-token hard cap (`MAX_TOKEN_POSITIONS_PER_PASS`).
- **Precision and graphs:** `Metal`, `wgpu`, and `Vulkan` run `F16` compute (`-0.000003` holdout AUC delta vs `F32`). `Flex`, `CUDA`, and `ROCm` run `F32` (`CUDA` executes hardware TF32 Tensor Cores automatically and caches thread-local CUDA graphs up to 8,192 tokens).
- **Routing:** `flex` and a named accelerator score every call on that backend. `auto` starts a call on Flex and, once the Flex time spent plus the predicted time reaches the backend's start budget (wgpu 0.6 s, Metal and Vulkan 1.2 s, CUDA and ROCm 2.5 s), prepares the device and moves the documents Flex has not started to it; later calls use the device at once. Preparation never runs on a background thread, so no thread is inside the driver at exit.
- **Failure fallback** is separate from routing: a runtime device error scores the group on Flex and retries the device after a 2 s cooldown, doubling to 5 min. Disable it with `CpuFallback::Disabled` or `--no-cpu-fallback`.

## Reproduce

```sh
just inference::bench-corpus
# Run the matrix per backend (or use `just inference::bench-matrix <backend> "..."`):
# feature flags: none for Flex, --features wgpu, --features cuda, --features vulkan, --features metal
BENCH="cargo bench -q -p is-it-slop --bench matrix"
# Warm scaling (repeat for each corpus and backend):
$BENCH --features cuda -- --backend cuda --corpus target/bench-corpus/mixed.jsonl \
  --counts 1,2,4,8,16,32,64,128,256,512 --batches auto --warmup 2 --repeats 5 \
  --out docs/benchmarks/results.csv --append
# Batch knee:
$BENCH --features cuda -- --backend cuda --corpus target/bench-corpus/mixed.jsonl --counts 512 \
  --batches auto,1,2,4,8,16,32,64 --concurrency seq,par --warmup 1 --repeats 2 \
  --out docs/benchmarks/results.csv --append
# Cold start and per-shape compile:
$BENCH --features cuda -- --backend cuda --corpus target/bench-corpus/mixed.jsonl --counts 1,8,64 \
  --batches auto --samples 5 --mode cold --out docs/benchmarks/results.csv --append
$BENCH --features cuda -- --backend cuda --corpus target/bench-corpus/mixed.jsonl --counts 512 \
  --batches 1,2,4,8,16,32,64 --concurrency seq --samples 3 --mode shape \
  --out docs/benchmarks/results.csv --append
# Plots (the committed ones are the ones this page links):
uv run --script python/training/plot_bench.py --input docs/benchmarks/results.csv \
  --out-dir docs/benchmarks/plots
```
