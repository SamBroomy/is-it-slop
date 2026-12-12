export type Classification = "Human" | "AI" | "Mixed" | "Uncertain";
export type Basis = "score" | "spans" | "contradiction" | "threshold";
export type Strength = "clear" | "close";
export type Verdict = "Human" | "AI-assisted" | "AI";

export interface AnalyzeOptions {
  /** Override the four-way calibration with a binary AI threshold in `[0.0, 1.0]`. */
  threshold?: number;
  /** Include sentence-aligned CRF hotspots (`Analysis.hotspots`). Defaults to `false`. */
  spans?: boolean;
  /** Number of highest-scoring AI-leaning sentences to return. Defaults to `0`. */
  topSentences?: number;
}

export interface ClassifyOptions {
  /** Override the four-way calibration with a binary AI threshold in `[0.0, 1.0]`. */
  threshold?: number;
}

/** Sliding window score covering `text.slice(start, end)` (UTF-16 code units). */
export interface Chunk {
  start: number;
  end: number;
  aiProbability: number;
  humanProbability: number;
}

/** Sentence-aligned CRF span covering `text.slice(start, end)` (UTF-16 code units). */
export interface Hotspot {
  start: number;
  end: number;
  verdict: Verdict;
  tokens: number;
  aiProbability: number;
}

/** Sentence ranked by AI probability covering `text.slice(start, end)` (UTF-16 code units). */
export interface SentenceScore {
  start: number;
  end: number;
  tokens: number;
  aiProbability: number;
}

export interface Analysis {
  aiProbability: number;
  humanProbability: number;
  syntacticAiProbability: number;
  lexicalAiProbability: number;
  branchDisagreement: number;
  classification: Classification;
  basis: Basis;
  strength: Strength;
  numChunks: number;
  chunkDispersion: number | null;
  tokenCount: number;
  aiShare: number;
  aiAssistedShare: number;
  humanShare: number;
  rawTokenAiMean: number;
  isShortText: boolean;
  isMixedContent: boolean;
  isTruncated: boolean;
  chunks: Chunk[];
  hotspots: Hotspot[] | null;
  topAiSentences: SentenceScore[];
}

export interface WasmBindings {
  warm_up(): void;
  analyze_each_raw(
    textsJson: string,
    threshold: number | undefined,
    flags: number,
    topSentences: number,
  ): string;
}

interface NormalizedOptions {
  threshold: number | undefined;
  spans: boolean;
  topSentences: number;
}

const MAX_U32 = 0xffff_ffff;

export function validateOptions(options?: AnalyzeOptions): NormalizedOptions {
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
        `threshold must be a finite number in [0.0, 1.0], got ${String(threshold)}`,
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
    topSentences > MAX_U32
  ) {
    throw new RangeError(
      `topSentences must be an integer in [0, ${MAX_U32}], got ${String(topSentences)}`,
    );
  }
  return {
    threshold: hasThreshold ? threshold : undefined,
    spans,
    topSentences,
  };
}

export interface SlopApi {
  warmUp(): void;
  analyze(text: string, options?: AnalyzeOptions): Analysis;
  analyzeBatch(texts: readonly string[], options?: AnalyzeOptions): Analysis[];
  analyzeEach(
    texts: readonly string[],
    options?: AnalyzeOptions,
  ): (Analysis | null)[];
  classify(text: string, options?: ClassifyOptions): Classification;
}

export function createApi(wasm: WasmBindings): SlopApi {
  function runEach(
    texts: readonly string[],
    options?: AnalyzeOptions,
  ): (Analysis | null)[] {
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
    const raw = wasm.analyze_each_raw(
      JSON.stringify(texts),
      opts.threshold,
      opts.spans ? 1 : 0,
      opts.topSentences,
    );
    return JSON.parse(raw) as (Analysis | null)[];
  }

  function analyze(text: string, options?: AnalyzeOptions): Analysis {
    validateOptions(options);
    if (typeof text !== "string" || text.trim().length === 0) {
      throw new RangeError("text must be a non-empty, non-blank string");
    }
    const [result] = runEach([text], options);
    if (result === null || result === undefined) {
      throw new RangeError("text must be a non-empty, non-blank string");
    }
    return result;
  }

  function analyzeBatch(
    texts: readonly string[],
    options?: AnalyzeOptions,
  ): Analysis[] {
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
    return runEach(texts, options) as Analysis[];
  }

  function analyzeEach(
    texts: readonly string[],
    options?: AnalyzeOptions,
  ): (Analysis | null)[] {
    return runEach(texts, options);
  }

  function classify(text: string, options?: ClassifyOptions): Classification {
    return analyze(text, { threshold: options?.threshold }).classification;
  }

  return {
    warmUp() {
      wasm.warm_up();
    },
    analyze,
    analyzeBatch,
    analyzeEach,
    classify,
  };
}
