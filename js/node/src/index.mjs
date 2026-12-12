import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const native = require("../is_it_slop_node.node");

export const MODEL_VERSION = native.modelVersion();
export const DOC_AI_THRESHOLD = native.docAiThreshold();
export const DOC_HUMAN_THRESHOLD = native.docHumanThreshold();
export const SHORT_TEXT_WARNING_TOKENS = native.shortTextWarningTokens();
export const MIXED_MIN_SHARE = native.mixedMinShare();
export const BRANCH_SPLIT_GAP = native.branchSplitGap();

function validateOptions(options = {}) {
  const { threshold, spans = false, topSentences = 0 } = options ?? {};
  const hasThreshold = threshold !== undefined && threshold !== null;
  if (hasThreshold) {
    if (
      typeof threshold !== "number" ||
      !Number.isFinite(threshold) ||
      threshold < 0 ||
      threshold > 1
    ) {
      throw new RangeError(
        `threshold must be a finite number in [0.0, 1.0], got ${threshold}`,
      );
    }
  }
  if (typeof spans !== "boolean") {
    throw new TypeError(`spans must be a boolean, got ${typeof spans}`);
  }
  if (
    typeof topSentences !== "number" ||
    !Number.isInteger(topSentences) ||
    topSentences < 0 ||
    topSentences > 0xffff_ffff
  ) {
    throw new RangeError(
      `topSentences must be an integer in [0, 4294967295], got ${topSentences}`,
    );
  }
  return {
    threshold: hasThreshold ? threshold : undefined,
    spans,
    topSentences,
  };
}

function normalizeAnalysis(item) {
  if (item === null || item === undefined) {
    return null;
  }
  return {
    ...item,
    chunkDispersion: item.chunkDispersion ?? null,
    hotspots: item.hotspots ?? null,
  };
}

export function warmUp() {
  native.warmUp();
}

export function analyzeEach(texts, options) {
  const opts = validateOptions(options);
  if (!Array.isArray(texts)) {
    throw new TypeError("texts must be an array of strings");
  }
  if (texts.length === 0) {
    return [];
  }
  for (let i = 0; i < texts.length; i += 1) {
    if (typeof texts[i] !== "string") {
      throw new TypeError(`texts[${i}] must be a string`);
    }
  }
  return native.analyzeEachNative(texts, opts).map(normalizeAnalysis);
}

export function analyze(text, options) {
  validateOptions(options);
  if (typeof text !== "string" || text.trim().length === 0) {
    throw new RangeError("text must be a non-empty, non-blank string");
  }
  const [result] = analyzeEach([text], options);
  if (result === null) {
    throw new RangeError("text must be a non-empty, non-blank string");
  }
  return result;
}

export function analyzeBatch(texts, options) {
  validateOptions(options);
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new RangeError("texts must be a non-empty array of strings");
  }
  for (let i = 0; i < texts.length; i += 1) {
    if (typeof texts[i] !== "string" || texts[i].trim().length === 0) {
      throw new RangeError(
        `texts[${i}] must be a non-empty, non-blank string`,
      );
    }
  }
  return analyzeEach(texts, options);
}

export function classify(text, options) {
  return analyze(text, { threshold: options?.threshold }).classification;
}
