# Native Node.js bindings (`is-it-slop`)

Native Node-API (`napi-rs`) addon exposing the exact same TypeScript/JavaScript API as `is-it-slop-wasm`, backed by `is-it-slop` with native SIMD (`flex-simd`) and multi-threaded `rayon` batch inference (`parallel`).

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

Each `Analysis` also has `threshold` (the option it was made with, or `null`), `tokenProbabilities` (per-token CRF AI probabilities, `tokenCount` long), and `classificationAt(threshold)` / `isAiAt(threshold)` to reclassify it at another threshold without running the model again.

The `docsPerForward` (texts per forward pass, at least `1`) and `concurrent` (run passes on a thread pool) options tune batch scheduling; unset ones keep the library default. They change speed, never results.

## Building and testing

```bash
# Build native .node addon for the host platform
just js::build-node

# Run Node.js test suite against the native addon
just js::test-node
```
