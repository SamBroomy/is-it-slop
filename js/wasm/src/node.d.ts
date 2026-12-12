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
  Verdict,
} from "./index.d.ts";

export {
  BRANCH_SPLIT_GAP,
  DOC_AI_THRESHOLD,
  DOC_HUMAN_THRESHOLD,
  MIXED_MIN_SHARE,
  MODEL_VERSION,
  SHORT_TEXT_WARNING_TOKENS,
  analyze,
  analyzeBatch,
  analyzeEach,
  classify,
  warmUp,
} from "./index.d.ts";
