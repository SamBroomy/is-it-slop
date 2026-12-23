import { readFileSync } from "node:fs";
import {
  analyze_each_raw,
  branch_split_gap,
  first_blank_text,
  doc_ai_threshold,
  doc_human_threshold,
  initSync,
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

const wasmBytes = readFileSync(
  new URL("../pkg/is_it_slop_wasm_bg.wasm", import.meta.url),
);
initSync({ module: wasmBytes });

export const MODEL_VERSION: string = model_version();
export const DOC_AI_THRESHOLD: number = doc_ai_threshold();
export const DOC_HUMAN_THRESHOLD: number = doc_human_threshold();
export const SHORT_TEXT_WARNING_TOKENS: number = short_text_warning_tokens();
export const MIN_JUDGED_TOKENS: number = min_judged_tokens();
export const MIXED_MIN_SHARE: number = mixed_min_share();
export const BRANCH_SPLIT_GAP: number = branch_split_gap();

const api = createApi({ analyze_each_raw, first_blank_text, warm_up });

export const warmUp = api.warmUp;
export const analyze = api.analyze;
export const analyzeBatch = api.analyzeBatch;
export const analyzeEach = api.analyzeEach;
export const classify = api.classify;
