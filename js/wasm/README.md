# WebAssembly bindings (`is-it-slop-wasm`)

Single-threaded pure-Rust `burn-flex` WASM build (compiled with `flex-simd` and WASM SIMD128) of `is-it-slop` that runs synchronously in modern browsers, Node.js, Bun, Deno, and edge runtimes with zero native addon dependencies.

## Install

```bash
npm install is-it-slop-wasm
```

## Usage

In Node.js / Bun (synchronous auto-init via conditional package exports):

```js
import { analyze, analyzeBatch, analyzeEach, classify } from "is-it-slop-wasm";

const res = analyze(text, { spans: true, topSentences: 3 });
console.log(res.classification, res.aiProbability, res.basis, res.strength);
for (const spot of res.hotspots ?? []) {
  console.log(spot.verdict, text.slice(spot.start, spot.end));
}
```

In browsers / edge runtimes:

```js
import init, { analyze } from "is-it-slop-wasm";

await init();
const res = analyze(text);
```

All `start`/`end` offsets are UTF-16 code units matching `String.prototype.slice`.

For a text past the model's 256-chunk cap, `isTruncated` is set and `truncation` (`null` otherwise) gives `tokensRead`, `charsRead` and `charsTotal`. These characters are Unicode code points, not UTF-16 code units, so they differ from `text.length` for astral characters like emoji.

Each `Analysis` also has `threshold` (the option it was made with, or `null`), `tokenProbabilities` (per-token CRF AI probabilities, `tokenCount` long), and `classificationAt(threshold)` / `isAiAt(threshold)` to reclassify it at another threshold without running the model again.

The `docsPerForward` (texts per forward pass, at least `1`) and `concurrent` options tune batch scheduling; unset ones keep the library default. They change speed, never results. This build is single-threaded, so `concurrent` has no effect here. String fields use machine names matching the CLI's JSON: `classification` is `"human"`, `"ai"`, `"mixed"` or `"uncertain"`, `basis` is `"score"`, `"spans"`, `"contradiction"`, `"threshold"` or `"too_short"` (a text under `MIN_JUDGED_TOKENS` tokens is `"uncertain"` unless a `threshold` forces a verdict), and a hotspot `verdict` is `"human"`, `"ai_assisted"` or `"ai"`.

## Building and testing

```bash
# Build wasm32-unknown-unknown + generate pkg/ via wasm-bindgen
just js::build-wasm

# Run Node.js test suite against the compiled WASM module
just js::test-wasm
```
