export type Classification = "human" | "ai" | "mixed" | "uncertain";
export type Basis =
  | "score"
  | "spans"
  | "contradiction"
  | "threshold"
  | "too_short";
export type Strength = "clear" | "close";
export type Verdict = "human" | "ai_assisted" | "ai";

export interface AnalyzeOptions {
  /** Override the four-way calibration with a binary AI threshold in `[0.0, 1.0]`. */
  threshold?: number | undefined;
  /** Texts per forward pass, at least `1`. Scheduling changes speed, never results. */
  docsPerForward?: number | undefined;
  /** Run forward passes concurrently; this build is single-threaded, so it has no effect. */
  concurrent?: boolean | undefined;
  /** Include sentence-aligned CRF hotspots (`Analysis.hotspots`). Defaults to `false`. */
  spans?: boolean | undefined;
  /** Number of highest-scoring AI-leaning sentences to return. Defaults to `0`. */
  topSentences?: number | undefined;
}

export type ClassifyOptions = Pick<
  AnalyzeOptions,
  "threshold" | "docsPerForward" | "concurrent"
>;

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

/**
 * How much of a too-long text the model read, always from its start. The character counts are
 * Unicode code points, not UTF-16 code units: use `[...text].length` to compare, not `text.length`.
 */
export interface Truncation {
  tokensRead: number;
  charsRead: number;
  charsTotal: number;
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
  /** The part of the text the model read, or `null` unless `isTruncated`. */
  truncation: Truncation | null;
  chunks: Chunk[];
  hotspots: Hotspot[] | null;
  topAiSentences: SentenceScore[];
  /** The `threshold` option the analysis was made with, or `null`. */
  threshold: number | null;
  /** Per-token CRF AI probabilities, `tokenCount` long. */
  tokenProbabilities: number[];
  /** Binary verdict at `threshold` without running the model again; throws `RangeError` outside `[0.0, 1.0]`. */
  classificationAt(threshold: number): Classification;
  /** Whether `aiProbability` reaches `threshold`; throws `RangeError` outside `[0.0, 1.0]`. */
  isAiAt(threshold: number): boolean;
}

type AnalysisData = Omit<Analysis, "classificationAt" | "isAiAt">;

export interface WasmBindings {
  warm_up(): void;
  analyze_each_raw(
    textsJson: string,
    threshold: number | undefined,
    docsPerForward: number | undefined,
    concurrent: boolean | undefined,
    flags: number,
    topSentences: number,
  ): string;
}

interface NormalizedOptions {
  threshold: number | undefined;
  docsPerForward: number | undefined;
  concurrent: boolean | undefined;
  spans: boolean;
  topSentences: number;
}

const MAX_U32 = 0xffff_ffff;

function validateThreshold(threshold: unknown): asserts threshold is number {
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

export function validateOptions(options?: AnalyzeOptions): NormalizedOptions {
  const {
    threshold,
    docsPerForward,
    concurrent,
    spans = false,
    topSentences = 0,
  } = options ?? {};
  const hasThreshold = threshold !== undefined && threshold !== null;
  if (hasThreshold) {
    validateThreshold(threshold);
  }
  const hasDocsPerForward =
    docsPerForward !== undefined && docsPerForward !== null;
  if (
    hasDocsPerForward &&
    (typeof docsPerForward !== "number" ||
      !Number.isInteger(docsPerForward) ||
      docsPerForward < 1 ||
      docsPerForward > MAX_U32)
  ) {
    throw new RangeError(
      `docsPerForward must be an integer in [1, ${MAX_U32}], got ${String(docsPerForward)}`,
    );
  }
  const hasConcurrent = concurrent !== undefined && concurrent !== null;
  if (hasConcurrent && typeof concurrent !== "boolean") {
    throw new TypeError(
      `concurrent must be a boolean, got ${typeof concurrent}`,
    );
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
    docsPerForward: hasDocsPerForward ? docsPerForward : undefined,
    concurrent: hasConcurrent ? concurrent : undefined,
    spans,
    topSentences,
  };
}

// Shared prototype, so the methods stay off each result's own (enumerable, JSON) fields.
const analysisMethods: Pick<Analysis, "classificationAt" | "isAiAt"> = {
  classificationAt(this: Analysis, threshold: number): Classification {
    return this.isAiAt(threshold) ? "ai" : "human";
  },
  isAiAt(this: Analysis, threshold: number): boolean {
    validateThreshold(threshold);
    // The library compares in f32; round both sides the same way.
    return Math.fround(this.aiProbability) >= Math.fround(threshold);
  },
};

function withMethods(data: AnalysisData | null): Analysis | null {
  return data === null
    ? null
    : Object.assign(Object.create(analysisMethods), data);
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
      opts.docsPerForward,
      opts.concurrent,
      opts.spans ? 1 : 0,
      opts.topSentences,
    );
    return (JSON.parse(raw) as (AnalysisData | null)[]).map(withMethods);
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
    if (!Array.isArray(texts)) {
      throw new TypeError("texts must be an array of strings");
    }
    if (texts.length === 0) {
      throw new RangeError("texts must be a non-empty array of strings");
    }
    for (let i = 0; i < texts.length; i += 1) {
      if (typeof texts[i] !== "string") {
        throw new TypeError(`texts[${i}] must be a string`);
      }
      if (texts[i].trim().length === 0) {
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
    return analyze(text, {
      threshold: options?.threshold,
      docsPerForward: options?.docsPerForward,
      concurrent: options?.concurrent,
    }).classification;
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
