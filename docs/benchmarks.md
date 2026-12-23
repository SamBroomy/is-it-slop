# Inference benchmark methodology and results

Last run: 2026-12-15 and 2026-12-17 (Linux x86_64: 24 logical CPUs, no AVX-512 exposed, NVIDIA GPU 24 GiB, Linux kernel 7.0.0; earlier v0.7 pre-release model) and 2026-12-19–20 (macOS arm64: Apple M5 Pro, 15 CPU cores, 16 GPU cores, 24 GiB unified memory, Metal 4, shipped model `7.0.0`). Benchmarks ran alone; builds and tests were not running during measurements.

The harness is `crates/is-it-slop/benches/matrix.rs` (recipes in `crates/is-it-slop/justfile`). Raw rows are in [`benchmarks/results.csv`](benchmarks/results.csv) (Linux) and [`benchmarks/metal_results.csv`](benchmarks/metal_results.csv) (macOS/Metal), plots in [`benchmarks/plots/`](benchmarks/plots/). Each backend was built and run in its own process with `CpuFallback::Disabled`, so a failed device pass fails the run instead of silently scoring on Flex.

## Corpora

`python/training/bench_corpus.py` samples `data/7.0.0/train.parquet` deterministically (seed 42) into three 16,384-document JSONL files under `target/bench-corpus/`:

| Corpus | Selection | Mean chars | p50 | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| `mixed` | uniform random sample | 2098 | 1317 | 6231 | 95,987 |
| `short` | `<= 500` chars | 266 | 260 | 474 | 500 |
| `long` | `3000..=12000` chars | 5001 | 4407 | 9179 | 11,999 |

Requested counts are prefixes of these fixed, shuffled samples, so 1, 2, ... 16,384 are nested.

## Method

- **Warm throughput/latency**: one warm-up call per strategy/shape, then `--repeats` timed calls; median ms and docs/s are recorded. Small counts used multiple warm-up/repeat calls; large Flex counts used one call after model load (Flex has no per-shape compilation; model load is under 0.1 s, negligible at 1024+ documents). Accelerated large counts used one warm-up call.
- **Cold start**: `--mode cold` spawns a fresh child process per sample; the child records its first `analyze_each` call and a second call, and the parent records their medians, `startup = first - second`, and full child process wall time. `process_ms` includes reading the 16k-document corpus in the child, so use `first_ms`/`startup_ms` for model/device comparison.
- **Shape compile**: `--mode shape` warms the model on 8 documents with batch 8/sequential, then runs the target configuration (512 documents) and records `startup = first target call - second target call`, isolating kernel compilation for new sequence shapes.
- **Strategy sweep**: `docs_per_forward` in 1, 2, 4, 8, 16, 32, 64 and both sequential and concurrent scheduling, plus `auto` (backend default and small-call CPU routing).
- **Tails/ramp-off**: counts around batch boundaries with explicit 8 and 16 docs/forward passes.
- `flex-rayon` was the Flex build with Burn's rayon backend (a removed feature). `x86-v4` needs AVX-512 hardware and ROCm requires AMD hardware; `apple-amx` and Metal were measured on Apple M5 Pro (below); Vulkan remains experimental/out of `auto` until its teardown abort is fixed.

## Warm throughput: default policy

Documents/second with `batches=auto`. These measurements predate per-call routing and used the earlier small-call guard (accelerated builds routed calls under 8 documents to Flex); the current warm routing policy is in Decisions below.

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

`flex-rayon` against plain `flex` on the same corpus/counts:

| Count / corpus | flex | flex-rayon |
| --- | ---: | ---: |
| mixed 8 | 55 | 87 |
| mixed 64 | 144 | 184 |
| mixed 256 | 210 | 197 |
| mixed 1024 | 238 | 228 |
| mixed 4096 | 264 | 240 |
| short 256 | 746 | 643 |
| long 256 | 110 | 106 |

Small-count gains (8, 64) did not hold at steady-state sizes, so the `flex-rayon` feature was removed.

## Batch/concurrency knee

Mixed corpus, 512 documents forced onto the device (docs/s, median of 2 timed calls after a warm-up):

| docs/forward | cuda seq | cuda par | wgpu seq | wgpu par |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 294 | 83 | 170 | 108 |
| 2 | 524 | 167 | 321 | 285 |
| 4 | 879 | 313 | 578 | 532 |
| 8 | 1238 | 630 | 782 | 736 |
| 16 | 1290 | OOM | 837 | 793 |
| 32 | 1083 | — | 757 | 774 |
| 64 | 771 | — | 586 | OOM |

CUDA batch 16 concurrent and wgpu batch 64 concurrent exhausted device memory; sequential sweeps completed. `auto` measured 1397 docs/s on CUDA and 764 on wgpu (within run-to-run noise of batch 8).

Batch 8 against 16 on the mixed corpus (docs/s, separate confirmation run):

| count | cuda 8 | cuda 16 | wgpu 8 | wgpu 16 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1138 | 761 | 678 | 521 |
| 32 | 875 | 519 | 551 | 353 |
| 64 | 1180 | 775 | 658 | 558 |
| 128 | 1340 | 1088 | 739 | 679 |
| 256 | 1332 | 1227 | 770 | 754 |
| 1024 | 1328 | 1254 | 713 | 716 |

Batch 16 wins on some isolated large/short runs (wgpu short 512: 1783 vs 1401) but loses 10-50% on mixed calls at 16-256 documents because length-sorted groups pad more as docs/forward grows. Batch 8 is the robust default for CUDA/ROCm/WGPU/Vulkan.

Flex mixed, 256 documents (docs/s):

| Strategy | docs/s | Strategy | docs/s |
| --- | ---: | --- | ---: |
| auto (1, concurrent) | 192 | 1, sequential | 19 |
| 1, concurrent | 212 | 2, sequential | 19 |
| 2, concurrent | 168 | 4, sequential | 18 |
| 4, concurrent | 102 | 8, sequential | 16 |
| 8, concurrent | 61 | 16, sequential | 13 |
| 16, concurrent | 34 | 32, sequential | 10 |
| 32, concurrent | 18 | 64, sequential | 7 |

Flex should stay at 1 document per pass, concurrent; batching on Flex multiplies the padded matrix and loses throughput.

![CUDA batch knee](benchmarks/plots/warm_batch_cuda_mixed_512.png)
![WGPU batch knee](benchmarks/plots/warm_batch_wgpu_mixed_512.png)
![Flex batch knee](benchmarks/plots/warm_batch_flex_mixed_256.png)

## CPU/GPU crossover and cold start

Warm call shown in ms (the earlier small-call route sent calls under 8 documents to Flex, versus explicit batch 8/sequential forced on the device; the current warm policy is described in Decisions):

| Backend/corpus | 1 doc auto (CPU) | 1 doc device | 4 docs auto (CPU) | 4 docs device |
| --- | ---: | ---: | ---: | ---: |
| cuda mixed | 45.99 | 2.49 | 47.15 | 2.93 |
| cuda short | 17.44 | 2.47 | 20.64 | 2.24 |
| cuda long | 226.03 | 3.13 | 233.71 | 9.35 |
| wgpu mixed | 44.80 | 4.61 | 46.98 | 5.40 |
| wgpu short | 17.43 | 4.19 | 27.85 | 4.68 |
| wgpu long | 224.55 | 6.40 | 234.87 | 16.90 |

Warm, the device wins from one document on CUDA/WGPU; at 8+ documents both paths use the device and match within noise. Cold start is the opposite:

| Backend/corpus | mode | first ms | startup ms |
| --- | --- | ---: | ---: |
| flex mixed 1 | auto | 81.3 | 34.9 |
| cuda mixed 1 | auto (CPU route) | 82.6 | 36.4 |
| cuda mixed 1 | device batch 8 | 1223.0 | 1219.7 |
| cuda mixed 8 | auto/device | ~1215 | ~1205 |
| cuda mixed 64 | auto | 1620.0 | 1565.2 |
| wgpu mixed 1 | auto (CPU route) | 80.9 | 34.3 |
| wgpu mixed 1 | device batch 8 | 510.9 | 504.0 |
| wgpu mixed 8 | auto/device | ~518 | ~498 |
| wgpu mixed 64 | auto | 600.5 | 508.5 |

CUDA cold `startup_ms` rises from ~1.2 s at 8 docs to ~1.57 s at 64 docs because more shapes are compiled in the first call; wgpu stays ~0.5 s. A one-shot single-document GPU call therefore loses badly to Flex (82 ms vs 1.2 s CUDA / 0.5 s wgpu), while a warm GPU wins by an order of magnitude.

Per-shape compile cost after the model/batch-8 shape is warm (`--mode shape`, 512-document target):

| docs/forward | cuda startup ms | wgpu startup ms |
| ---: | ---: | ---: |
| 1 | 523 | 0 |
| 2 | 404 | 0 |
| 4 | 446 | 66 |
| 8 | 603 | 30 |
| 16 | 545 | 46 |
| 32 | 616 | 37 |
| 64 | 526 | 89 |

CUDA pays a large per-shape JIT penalty; wgpu is much cheaper to recompile.

![Cold first call, CUDA](benchmarks/plots/cold_first_cuda.png)
![Cold start-up, CUDA](benchmarks/plots/cold_startup_cuda.png)
![Cold first call, WGPU](benchmarks/plots/cold_first_wgpu.png)

### Choosing Flex or the device

On 2026-12-17 (24 logical CPUs, RTX PRO 4000 Blackwell SFF; earlier v0.7 pre-release model), whole-process wall time for one `analyze_each` call on N mixed documents, then exit: `flex` names Flex, `auto` picks per call, `device` names the accelerator and prepares it before scoring. hyperfine medians of 3 runs, ms:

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

The device alone beats Flex from about 100 documents on wgpu and about 400 on CUDA. `auto` starts each call on Flex and times every document: its rate is the forward-pass time summed over Flex's threads (a few documents wait on the longest one, so their wall time overstates the rate). Once 32 documents have been timed in the process, it prepares the device as soon as the Flex time spent plus the time it predicts for the documents not yet started reaches the backend's budget in `engine::start_budget` (wgpu 0.6 s, CUDA 2.5 s); the documents Flex has started finish there and the rest move to the device. `auto` matches Flex up to 64 documents on wgpu and 256 on CUDA, and trails the device alone by about 0.2–0.4 s from there: the Flex time before the switch, and documents Flex had started finishing there. An earlier version that timed a separate 64-document sample first lost about 0.6 s on large calls and 0.4 s on calls of 128–256 documents.

## Tails and ramp-off observations

Mixed corpus, explicit 8 and 16 docs/forward, counts around batch boundaries (docs/s):

| Backend/batch | 16 | 17 | 32 | 33 | 64 | 65 | 128 | 129 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cuda 8 | 1190 | 1080 | 842 | 1296 | 1157 | 1234 | 1298 | 1424 |
| cuda 16 | 781 | 673 | 480 | 1117 | 749 | 1068 | 1022 | 1270 |
| wgpu 8 | 699 | 620 | 532 | 712 | 654 | 736 | 427 | 828 |
| wgpu 16 | 492 | 472 | 349 | 671 | 548 | 702 | 707 | 770 |

The sawtooth comes mainly from length-sorted grouping/padding and call shapes, not just a final partial batch: the same batch size wins or loses depending on the document mix in that prefix. There is no evidence here that a steady-state count-based tail is faster on Flex — warm GPU single documents are already faster than Flex single documents for every corpus. Two things do matter for a future ramp-off/overflow policy:

1. **CUDA shape compilation** costs ~0.4-0.6 s per new sequence shape (wgpu 0-0.09 s). Keeping shapes stable or routing a new-shape tail to CPU may win on CUDA when shapes change every call (for example real streaming CLI batches with varying lengths).
2. **Overlapping CPU work with a busy GPU** is not tested by these sequential measurements; the CLI pipeline overlaps readers, batching and inference workers, but a CPU overflow/tail policy still needs an end-to-end measurement before changing the scheduling policy.

## CLI wall time (whole process)

`just cli::bench` on 2026-12-15, dist-profile binaries, hyperfine with 2 warm-ups and 10 runs (mean wall time, cold process including model/accelerator start-up; scenarios are one short text, one long text, and the 128-row `crates/is-it-slop/benches/corpus.jsonl` through `-i jsonl -o jsonl`). `--backend` forces the backend for every scenario, so a one-shot accelerator run also pays the device warm-up before the process exits; Flex is the no-device baseline.

| Scenario | flex | cuda | vulkan | wgpu |
| --- | ---: | ---: | ---: | ---: |
| short | 70 ms | 1345 ms | 1189 ms | 752 ms |
| long | 170 ms | 1367 ms | 1195 ms | 749 ms |
| corpus (128 docs) | 985 ms | 1731 ms | 1513 ms | 1164 ms |

Peak RSS was 51/324/353/354 MiB (short) and 476/745/785/779 MiB (corpus) for flex/cuda/vulkan/wgpu. For a one-shot small input, use `auto` (which stays on Flex without starting an accelerator) or plain Flex; the warm throughput matrix above is the right comparison for long-lived workers.

A parameter sweep on 512 mixed documents (2 runs each) gave Flex batch 64/128/256/512 = 4.3/3.3/2.95/2.8 s; Flex batch 256 with threads 1/2/4 = 2.95/2.7/2.65 s; four input files with readers 1 vs 4 = 3.14/3.20 s. CUDA (`--backend cuda`) batch 128/256/512 = 3.3/3.2/3.0 s; batch 256 threads 1/2/4 = 3.2/3.0/2.95 s; four files readers 1 vs 4 = 2.97/2.95 s. Larger batches/workers give roughly 5-10% and keep streaming latency low, so the defaults are batch 256, up to 8 Flex workers, 2 accelerator workers, and 1 reader (up to 4 for multiple inputs). A full-pipeline Flex run on 2,048 mixed documents confirmed the existing internal parallelism: wall times were 11.4 s at 1 worker, 10.3 s at 2, 10.6 s at 4, 10.2 s at 8 and 10.0 s at all 24 logical CPUs (user time ~204-221 s, peak RSS ~0.95-1.06 GiB); 8 workers capture nearly all of the gain without unbounded memory/thread growth, and `--threads 24` remains available for callers who want all CPUs. On eight input files, 8 readers with 1 or 24 workers was 11.86 s and 9.95 s, so readers do not change the steady-state picture.

## Apple Silicon (Metal, Flex, and `apple-amx`)

Measured 2026-12-19–20 on an Apple M5 Pro (15 CPU cores, 16 GPU cores, 24 GiB unified memory, Metal 4, macOS Darwin 25.6.0, model `7.0.0`; raw rows in [`benchmarks/metal_results.csv`](benchmarks/metal_results.csv)). All Metal tests (`67` unit, golden parity, `22` integration, `7` doctests) passed with zero exit teardown errors.

### Metal batch/concurrency knee (`mixed`, 512 docs)

| docs/forward | metal seq | metal par |
| ---: | ---: | ---: |
| 1 | 298 | 180 |
| 2 | 469 | 320 |
| 4 | 600 | 482 |
| 8 | 642 | 553 |
| 16 | 573 | 399 |
| 32 | 520 | 349 |
| 64 | 547 | 220 |

![Metal batch knee](benchmarks/plots/warm_batch_metal_mixed_512.png)

Across realistic mixed-length batches, `batch=8` sequential beats the earlier `batch=64` Metal setting by up to 3.0x (`677` vs `228` docs/s at 64 mixed docs; `676` vs `274` at 128; `647` vs `552` at 512) and up to 2.2x on long documents (`347` vs `157` docs/s at 64 long docs), while tying at 2,048 docs (`743` vs `754` mixed; `405` vs `396` long). Only uniform 1-chunk short corpora favor `batch=64` (`2056` vs `1450` docs/s, already under 0.7 ms/doc). Metal therefore uses the same `8` docs/forward sequential default as CUDA/ROCm/WGPU/Vulkan.

### Warm throughput on Apple M5 Pro (docs/s)

| Backend | Corpus | 1 | 8 | 64 | 256 | 512 | 2048 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `flex` (M5 Pro CPU) | mixed | 11 | 27 | 135 | 116 | 119 | 142 |
| `flex` (`apple-amx`) | mixed | 11 | 26 | 140 | 119 | 116 | — |
| `metal` (`batch=8`, seq) | mixed | 239 | 227 | 677 | 624 | 647 | 743 |
| `flex` (M5 Pro CPU) | short | 37 | 219 | 351 | 377 | 341 | 350 |
| `flex` (`apple-amx`) | short | 36 | 227 | 364 | 389 | 352 | — |
| `metal` (`batch=8`, seq) | short | 246 | 1380 | 1447 | 1449 | 1450 | 1454 |
| `flex` (M5 Pro CPU) | long | 11 | 17 | 60 | 70 | 66 | 65 |
| `flex` (`apple-amx`) | long | 11 | 18 | 60 | 66 | 67 | — |
| `metal` (`batch=8`, seq) | long | 267 | 153 | 347 | 394 | 395 | 405 |

![Metal warm throughput by count](benchmarks/plots/warm_count_metal_mixed.png)

- **`apple-amx`:** within ~0–3% of plain Flex across every corpus and count (within run noise, because `ConvLexV2` at `batch=1` is dominated by depthwise 1D convolutions and narrow projections rather than large GEMMs). Keep `apple-amx` off by default.
- **Warm single-document crossover:** warm Metal beats M5 Pro Flex from one document across every corpus (`3.7–4.2 ms` vs `27–96 ms`, 6.7x–26x faster), so `cpu_route_limit(Backend::Metal)` is `1` (matching CUDA/WGPU).

### Metal cold start, per-shape compile, and CLI routing

Cold start (`--mode cold`, 5 samples) and per-shape compile (`--mode shape`, 512 mixed docs, 3 samples):

- `flex` mixed 1 doc: `first = 106.3 ms`, `startup = 15.2 ms`.
- `metal` (`batch=8`, seq): `first = 1041 ms` (`startup = 1028 ms`) at 1 doc, `921 ms` (`877 ms`) at 8 docs, `1207 ms` (`1111 ms`) at 64 docs.
- Per-shape compile (`metal`, seq): `768 ms` at batch 1, `542 ms` at batch 2, `512 ms` at batch 4, `313 ms` at batch 8, `297 ms` at batch 16, `304 ms` at batch 32, `191 ms` at batch 64.

![Cold first call, Metal](benchmarks/plots/cold_first_metal.png)
![Cold start-up, Metal](benchmarks/plots/cold_startup_metal.png)

Whole-process CLI wall time (`just cli::bench "flex metal" 10`, tuned `batch=8`):

| Scenario | `flex` | `metal` (forced) | Peak RSS (`flex` / `metal`) |
| --- | ---: | ---: | --- |
| short | 35.2 ms | 1100.0 ms | 65 / 101 MiB |
| long | 117.4 ms | 949.6 ms | 76 / 100 MiB |
| corpus (128 docs) | 796.1 ms | 1320.1 ms | 439 / 115 MiB (3.8x less on Metal) |

Whole-process first-call routing sweep on `mixed` (`hyperfine`, 3 runs, `start_budget(Metal) = 1.2 s`, ms mean):

| docs | `flex` | `auto` | `metal` (named) | Peak RSS (`flex` / `auto` / `metal`) |
| ---: | ---: | ---: | ---: | --- |
| 1 | 100 | 101 | 1081 | 88 / 88 / 96 MiB |
| 8 | 260 | 261 | 1025 | 177 / 178 / 99 MiB |
| 16 | 267 | 266 | 1113 | 231 / 223 / 107 MiB |
| 32 | 309 | 297 | 1120 | 238 / 244 / 108 MiB |
| 64 | 419 | 404 | 1189 | 284 / 287 / 111 MiB |
| 128 | 765 | 698 | 1313 | 353 / 373 / 114 MiB |
| 256 | 1707 | 1751 | 1501 | 495 / 376 / 119 MiB |
| 512 | 3212 | 2125 | 1958 | 715 / 339 / 138 MiB |
| 1024 | 5972 | 2791 | 4488 | 811 / 366 / 148 MiB |

`auto` matches Flex up to 128 documents, crosses over cleanly around 256 documents, and reaches 2.1x faster than Flex at 1,024 documents while cutting peak RSS by more than half.

## Decisions

- **Flex** stays 1 document per forward pass, concurrent; `flex-rayon` was removed (see Warm throughput) and `apple-amx` stays off by default (~0–3% delta on M5 Pro).
- **CUDA/ROCm/Metal/WGPU/Vulkan** all use 8 documents per forward pass, sequential. Batch 16 helps on some isolated runs but regresses mixed calls at smaller counts because of padding/memory; batch 32/64 and concurrent large batches lose or fail (including up to 3.0x regression on Metal mixed 64).
- **Routing:** `flex` and a named accelerator score every call on that backend. `auto` starts a call on Flex and, once the Flex time spent plus predicted reaches the backend's start budget (`wgpu` 0.6 s, `metal`/`vulkan` 1.2 s, `cuda`/`rocm` 2.5 s), prepares the device and moves the documents Flex has not started to it; later calls use the device at once (`cpu_route_limit = 1` on every measured accelerator). Preparation never runs on a background thread, so no thread is inside the driver at exit. See "Choosing Flex or the device" and "Apple Silicon".
- **Failure fallback** is separate from routing: a runtime device error scores the group on Flex and retries the device after a 2 s cooldown, doubling to 5 min; disable with `CpuFallback::Disabled` / `--no-cpu-fallback`.
- **Ramp-off/overflow:** the CLI pipeline overlaps reading, batching and writing through bounded channels; a count-based tail policy is still deferred until CUDA shape compilation and CPU/GPU overlap are measured end to end.
- `autotune`, `capture`/CUDA graphs and custom CubeCL kernels remain deferred; `x86-v4` and ROCm wait for suitable hardware.

## Reproduce

```sh
just inference::bench-corpus
# Run the matrix per backend (or use `just inference::bench-matrix <backend> "..."`):
# feature flags: none for Flex, --features wgpu, --features cuda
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
# Plots:
uv run --script python/training/plot_bench.py --input docs/benchmarks/results.csv \
  --out-dir docs/benchmarks/plots
```
