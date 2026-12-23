# is-it-slop

Detect AI-generated text in Node.js, with the `is-it-slop` command.

Native Node-API addon over the Rust library, with SIMD and multi-threaded batch scoring. The model is embedded in the package. Works from JavaScript and TypeScript; the package ships its type declarations, so the whole API is typed. The same TypeScript API is available as [`is-it-slop-wasm`](https://www.npmjs.com/package/is-it-slop-wasm) for browsers and other runtimes.

## Install

```shell
npm install is-it-slop           # the library
npm install --global is-it-slop  # also puts the `is-it-slop` command on your PATH
npx is-it-slop "some text"       # or run the command without installing
```

Node.js 22 or newer, ESM only. npm installs the matching `is-it-slop-<os>-<cpu>[-<libc>]` package as an optional dependency: Linux x64 and arm64 (glibc 2.35 or newer, or musl), macOS x64 and arm64, Windows x64 and arm64.

## Example

```js
import { analyze, analyzeBatch } from "is-it-slop";

const result = analyze(text, { spans: true, topSentences: 3 });
console.log(
  result.classification,
  result.aiProbability,
  result.basis,
  result.strength,
);
for (const span of result.spans ?? []) {
  console.log(span.label, text.slice(span.start, span.end));
}

const results = analyzeBatch([doc1, doc2, doc3]);
```

The verdicts and their cutoffs are defined in the [main README](https://github.com/SamBroomy/is-it-slop#verdicts). `start`/`end` offsets are UTF-16 code units, so `text.slice(start, end)` works. Probabilities are 32-bit floats; compare them with a tolerance.

## API

- `analyze`, `analyzeBatch`, `analyzeEach` and `classify` score synchronously. `analyzeAsync`, `analyzeBatchAsync` and `analyzeEachAsync` return promises and run on libuv's thread pool; they cannot be cancelled.
- `analyze` and `analyzeBatch` throw `RangeError` for a blank text. `analyzeEach` returns `null` in its place.
- A `threshold` option replaces the four verdicts with a binary Human or AI decision at that score, even for short texts. `classificationAt(threshold)` and `isAiAt(threshold)` reclassify an `Analysis` without running the model again.
- Past the model's 256-chunk cap (65,536 tokens), `isTruncated` is set and `truncation` gives `tokensRead`, `charsRead` and `charsTotal`. Those counts are Unicode code points, so they differ from `text.length` for emoji.
- `docsPerForward` and `concurrent` tune batch scheduling and never change results.
- `backend` (`"auto"`, `"flex"`, `"cuda"`, `"rocm"`, `"metal"`, `"wgpu"`, or the experimental `"vulkan"`) and `cpuFallback` default to `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK`. `auto` scores each call on Flex (Burn's CPU backend) or the accelerator, whichever it predicts is faster. `availableBackends()` lists what this host can run; `backendInfo`, `fallbackReport` and `warmUp` take the same options. Release addons include GPU backends, see [docs/gpu-wheels.md](https://github.com/SamBroomy/is-it-slop/blob/main/docs/gpu-wheels.md).
- `classification` is `"human"`, `"ai"`, `"mixed"` or `"uncertain"`, and `basis` is `"score"`, `"spans"`, `"contradiction"`, `"threshold"` or `"too_short"` (a text under `MIN_JUDGED_TOKENS` tokens is `"uncertain"`, unless a `threshold` forces a result). A span `label` is `"human"`, `"ai_assisted"` or `"ai"`.

`is-it-slop --help` lists the command line options. `is-it-slop self update` tells you to run `npm update --global is-it-slop`.

## License

MIT. [Repository](https://github.com/SamBroomy/is-it-slop)
