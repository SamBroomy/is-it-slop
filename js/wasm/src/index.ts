import initWasm, {
  analyze_each_raw,
  branch_split_gap,
  first_blank_text,
  doc_ai_threshold,
  doc_human_threshold,
  initSync as initWasmSync,
  mixed_min_share,
  model_version,
  short_text_warning_tokens,
  min_judged_tokens,
  warm_up,
} from "../pkg/is_it_slop_wasm.js";
import { createApi } from "./shared.js";

export type {
  Analysis,
  AnalyzeOptions,
  Basis,
  Chunk,
  Classification,
  ClassifyOptions,
  Span,
  SentenceScore,
  Strength,
  Truncation,
  SpanLabel,
} from "./shared.js";

export type InitInput =
  | RequestInfo
  | URL
  | Response
  | BufferSource
  | WebAssembly.Module;

export type SyncInitInput = BufferSource | WebAssembly.Module;

export type WasmInitInput =
  | { module_or_path: InitInput | Promise<InitInput> }
  | InitInput
  | Promise<InitInput>;

export type WasmSyncInitInput = { module: SyncInitInput } | SyncInitInput;

// The constants are set by `init()` or `initSync()`; they are `""` or `0` before.
/** Version of the embedded model. */
export let MODEL_VERSION = "";
/** Calibrated probability at or above which a document reads as AI. */
export let DOC_AI_THRESHOLD = 0;
/** Calibrated probability at or below which a document reads as human. */
export let DOC_HUMAN_THRESHOLD = 0;
/** Token count below which `isShortText` is set. */
export let SHORT_TEXT_WARNING_TOKENS = 0;
/** Token count below which the default classification is `"uncertain"` with basis `"too_short"`. */
export let MIN_JUDGED_TOKENS = 0;
/** Minimum token share of human and of AI text for a `"mixed"` classification. */
export let MIXED_MIN_SHARE = 0;
/** Gap between the branch scores at which they count as split. */
export let BRANCH_SPLIT_GAP = 0;

let initialized = false;

function syncConstants(): void {
  MODEL_VERSION = model_version();
  DOC_AI_THRESHOLD = doc_ai_threshold();
  DOC_HUMAN_THRESHOLD = doc_human_threshold();
  SHORT_TEXT_WARNING_TOKENS = short_text_warning_tokens();
  MIN_JUDGED_TOKENS = min_judged_tokens();
  MIXED_MIN_SHARE = mixed_min_share();
  BRANCH_SPLIT_GAP = branch_split_gap();
  initialized = true;
}

/** Initialize the WebAssembly module asynchronously. Pass a URL, `Response` or `WebAssembly.Module` where the default `.wasm` path does not resolve. */
export async function init(moduleOrPath?: WasmInitInput): Promise<unknown> {
  const exports = await initWasm(moduleOrPath);
  syncConstants();
  return exports;
}

/** Synchronously initialize the WebAssembly module from bytes or a compiled module. */
export function initSync(module: WasmSyncInitInput): unknown {
  const exports = initWasmSync(module);
  syncConstants();
  return exports;
}

// Without this, a call before `init()` fails inside the wasm-bindgen glue with an unrelated TypeError.
function requireInit(): void {
  if (!initialized) {
    throw new Error(
      "is-it-slop-wasm is not initialized: call `await init()` (or `initSync`) first",
    );
  }
}

const api = createApi({
  analyze_each_raw(...args) {
    requireInit();
    return analyze_each_raw(...args);
  },
  first_blank_text(...args) {
    requireInit();
    return first_blank_text(...args);
  },
  warm_up() {
    requireInit();
    warm_up();
  },
});

export const warmUp = api.warmUp;
export const analyze = api.analyze;
export const analyzeBatch = api.analyzeBatch;
export const analyzeEach = api.analyzeEach;
export const classify = api.classify;

export default init;
