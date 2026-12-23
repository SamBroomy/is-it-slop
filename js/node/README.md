# Native Node.js bindings (`is-it-slop`)

Native Node-API (`napi-rs`) addon with the same analysis API as `is-it-slop-wasm`, plus backend selection, async variants and the `is-it-slop` command line tool, backed by `is-it-slop` with native SIMD (`flex-simd`) and multi-threaded `rayon` batch inference (`parallel`).

## Install

```bash
npm install is-it-slop          # the library
npm install --global is-it-slop # also puts the `is-it-slop` command on your PATH
npx is-it-slop "some text"      # or run the command without installing
```

npm installs the prebuilt addon for your platform (`is-it-slop-<platform>`, an optional dependency): Linux x64 and arm64 (glibc and musl), macOS x64 and arm64, and Windows x64 and arm64. Node.js 22 or newer.

## Command line

The package also ships the `is-it-slop` command line tool, the same one the Python package and the standalone binary provide. See `is-it-slop --help`. `is-it-slop self update` tells you to run `npm update --global is-it-slop`.

## Usage

```js
import { analyze, analyzeBatch, analyzeEach, classify } from "is-it-slop";

const res = analyze(text, { spans: true, topSentences: 3 });
console.log(res.classification, res.aiProbability, res.basis, res.strength);
for (const spot of res.hotspots ?? []) {
  console.log(spot.verdict, text.slice(spot.start, spot.end));
}

// Parallel multi-threaded batch scoring via rayon
const batch = analyzeBatch([doc1, doc2, doc3]);
```

All `start`/`end` offsets are UTF-16 code units matching `String.prototype.slice`.

For a text past the model's 256-chunk cap, `isTruncated` is set and `truncation` (`null` otherwise) gives `tokensRead`, `charsRead` and `charsTotal`. These characters are Unicode code points, not UTF-16 code units, so they differ from `text.length` for astral characters like emoji.

Each `Analysis` also has `threshold` (the option it was made with, or `null`), `tokenProbabilities` (per-token CRF AI probabilities, `tokenCount` long), and `classificationAt(threshold)` / `isAiAt(threshold)` to reclassify it at another threshold without running the model again.

The `docsPerForward` (texts per forward pass, at least `1`) and `concurrent` (run passes on a thread pool) options tune batch scheduling; unset ones keep the library default. They change speed, never results. The optional `backend` (a `Backend`: `"auto"`, `"flex"`, `"cuda"`, ...) selects the inference backend; `availableBackends()` lists the backends this build can run on this host. Default source builds are Flex-only; release addons compile the platform backend set into the same package and keep the same API (see [`docs/gpu-wheels.md`](https://github.com/SamBroomy/is-it-slop/blob/main/docs/gpu-wheels.md)). `cpuFallback` (default `true`) disables falling back to Flex after a runtime accelerator failure when `false`. Left unset, `backend` and `cpuFallback` read `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK`. `"auto"` scores each call on Flex or the device, whichever it predicts is faster; naming a device always uses it. `backendInfo({ backend })` and `fallbackReport({ backend })` report the device in use and any accelerator fallback; `warmUp(options)` prepares the selected accelerator. `analyzeAsync`, `analyzeBatchAsync` and `analyzeEachAsync` run inference on libuv's thread pool and return promises. String fields use machine names matching the CLI's JSON: `classification` is `"human"`, `"ai"`, `"mixed"` or `"uncertain"`, `basis` is `"score"`, `"spans"`, `"contradiction"`, `"threshold"` or `"too_short"` (a text under `MIN_JUDGED_TOKENS` tokens is `"uncertain"` unless a `threshold` forces a verdict), and a hotspot `verdict` is `"human"`, `"ai_assisted"` or `"ai"`.

## Building and testing

```bash
# Build native .node addon for the host platform
just js::build-node

# Run Node.js test suite against the native addon
just js::test-node
```
