import initWasm, {
  initSync as initWasmSync,
  analyze_each_raw,
  branch_split_gap,
  doc_ai_threshold,
  doc_human_threshold,
  mixed_min_share,
  model_version,
  short_text_warning_tokens,
  warm_up,
} from "../pkg/is_it_slop_wasm.js";
import { createApi } from "./shared.mjs";

const wasm = {
  analyze_each_raw,
  warm_up,
};

export let MODEL_VERSION = "";
export let DOC_AI_THRESHOLD = 0;
export let DOC_HUMAN_THRESHOLD = 0;
export let SHORT_TEXT_WARNING_TOKENS = 0;
export let MIXED_MIN_SHARE = 0;
export let BRANCH_SPLIT_GAP = 0;

function syncConstants() {
  MODEL_VERSION = model_version();
  DOC_AI_THRESHOLD = doc_ai_threshold();
  DOC_HUMAN_THRESHOLD = doc_human_threshold();
  SHORT_TEXT_WARNING_TOKENS = short_text_warning_tokens();
  MIXED_MIN_SHARE = mixed_min_share();
  BRANCH_SPLIT_GAP = branch_split_gap();
}

export async function init(moduleOrPath) {
  const exports = await initWasm(moduleOrPath);
  syncConstants();
  return exports;
}

export function initSync(module) {
  const exports = initWasmSync(module);
  syncConstants();
  return exports;
}

const api = createApi(wasm);

export const warmUp = api.warmUp;
export const analyze = api.analyze;
export const analyzeBatch = api.analyzeBatch;
export const analyzeEach = api.analyzeEach;
export const classify = api.classify;

export default init;
