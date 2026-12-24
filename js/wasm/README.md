# is-it-slop-wasm

Detect AI-generated text in browsers, Node.js, Bun and Deno.

WebAssembly build of the Rust library, with the model embedded. Works from JavaScript and TypeScript; the package ships its type declarations, so the whole API is typed. It is single-threaded, runs synchronously and needs no native addon. It always runs on the CPU (Burn's Flex backend with WASM SIMD128); there are no backend options. For Node.js with a native addon and the `is-it-slop` command, use [`is-it-slop`](https://www.npmjs.com/package/is-it-slop).

## Install

```shell
npm install is-it-slop-wasm
```

The `.wasm` file is 13.0 MB (9.5 MB gzipped). The model is 8.7 MB of it and the prebuilt tokenizer tables 1.27 MB.

## Example

In Node.js and Bun, the module initializes itself on import:

```js
import { analyze } from "is-it-slop-wasm";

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
```

In browsers and edge runtimes, initialize it first:

```js
import init, { analyze } from "is-it-slop-wasm";

await init();
const result = analyze(text);
```

The verdicts and their cutoffs are defined in the [main README](https://github.com/SamBroomy/is-it-slop#verdicts).

## API

- `analyze`, `analyzeBatch`, `analyzeEach` and `classify` have the same API as the Node.js package, without the async variants and backend options. `analyze` and `analyzeBatch` throw `RangeError` for a blank text; `analyzeEach` returns `null` in its place.
- Scoring blocks the calling thread. In a browser, run it in a Web Worker.
- Pass a URL, `Response` or `WebAssembly.Module` to `init(...)` where the default `.wasm` path does not resolve, such as Cloudflare Workers or a bundler that does not rewrite the URL. `initSync` takes bytes or a compiled module. The `is-it-slop-wasm/web` and `is-it-slop-wasm/node` subpaths pick an entry explicitly. Bundlers that target Node should externalize `is-it-slop-wasm`.
- `MODEL_VERSION` and the other constants are empty or `0` until `init()` resolves.
- `start`/`end` offsets are UTF-16 code units, so `text.slice(start, end)` works. Probabilities are 32-bit floats; compare them with a tolerance.
- A `threshold` option replaces the four verdicts with a binary Human or AI decision at that score, even for short texts. `classificationAt(threshold)` and `isAiAt(threshold)` reclassify an `Analysis` without running the model again.
- Past the model's 256-chunk cap (65,536 tokens), `isTruncated` is set and `truncation` gives `tokensRead`, `charsRead` and `charsTotal`. Those counts are Unicode code points.
- `docsPerForward` tunes batch scheduling and never changes results; `concurrent` has no effect in this build.
- `classification` is `"human"`, `"ai"`, `"mixed"` or `"uncertain"`, and `basis` is `"score"`, `"spans"`, `"contradiction"`, `"threshold"` or `"too_short"` (a text under `MIN_JUDGED_TOKENS` tokens is `"uncertain"`, unless a `threshold` forces a result). A span `label` is `"human"`, `"ai_assisted"` or `"ai"`.

## License

MIT. [Repository](https://github.com/SamBroomy/is-it-slop)
