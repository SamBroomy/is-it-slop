import initWasm, {
  analyze_each_raw,
  branch_split_gap,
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
  Hotspot,
  SentenceScore,
  Strength,
  Truncation,
  Verdict,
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

export let MODEL_VERSION = "";
export let DOC_AI_THRESHOLD = 0;
export let DOC_HUMAN_THRESHOLD = 0;
export let SHORT_TEXT_WARNING_TOKENS = 0;
export let MIN_JUDGED_TOKENS = 0;
export let MIXED_MIN_SHARE = 0;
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

/** Initialize the WebAssembly module in browser / edge runtimes. */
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
