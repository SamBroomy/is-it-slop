export type Classification = "human" | "ai" | "mixed" | "uncertain";
export type Basis =
  | "score"
  | "spans"
  | "contradiction"
  | "threshold"
  | "too_short";
export type Strength = "clear" | "close";
export type SpanLabel = "human" | "ai_assisted" | "ai";

/**
 * Options for one call. This build always runs on the single-threaded Flex backend, so there are
 * no `backend` or `cpuFallback` options and no environment variables are read.
 */
export interface AnalyzeOptions {
  /** Override the four-way calibration with a binary AI threshold in `[0.0, 1.0]`. */
  threshold?: number | undefined;
  /** Texts per forward pass, at least `1`. Scheduling changes speed, never results. */
  docsPerForward?: number | undefined;
  /** Run forward passes concurrently; this build is single-threaded, so it has no effect. */
  concurrent?: boolean | undefined;
  /** Include sentence-aligned CRF spans (`Analysis.spans`). Defaults to `false`. */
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
export interface Span {
  start: number;
  end: number;
  label: SpanLabel;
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
  structureAiProbability: number;
  wordChoiceAiProbability: number;
  branchGap: number;
  classification: Classification;
  basis: Basis;
  strength: Strength;
  chunkCount: number;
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
  spans: Span[] | null;
  topAiSentences: SentenceScore[];
  /** The `threshold` option the analysis was made with, or `null`. */
  threshold: number | null;
  /** Per-token CRF AI probabilities, `tokenCount` long. */
  tokenProbabilities: number[];
  /** Binary classification at `threshold` without running the model again; throws `RangeError` outside `[0.0, 1.0]`. */
  classificationAt(threshold: number): Classification;
  /** Whether `aiProbability` reaches `threshold`; throws `RangeError` outside `[0.0, 1.0]`. */
  isAiAt(threshold: number): boolean;
}

type AnalysisData = Omit<Analysis, "classificationAt" | "isAiAt">;

export interface WasmBindings {
  warm_up(): void;
  first_blank_text(textsJson: string): number | undefined;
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
      `threshold must be in [0.0, 1.0], got ${String(threshold)}`,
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
      `docsPerForward must be an integer of at least 1, got ${String(docsPerForward)}`,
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
  /** Load the model and tokenizer now, so the first analysis is not slower. */
  warmUp(): void;
  /** Analyze one document; throws `RangeError` for a blank one. */
  analyze(text: string, options?: AnalyzeOptions): Analysis;
  /** Analyze a non-empty array of documents; one blank text throws `RangeError`. */
  analyzeBatch(texts: readonly string[], options?: AnalyzeOptions): Analysis[];
  /** Analyze each document, returning `null` for blank entries and `[]` for an empty array. */
  analyzeEach(
    texts: readonly string[],
    options?: AnalyzeOptions,
  ): (Analysis | null)[];
  /** Return only the classification of one non-blank document. */
  classify(text: string, options?: ClassifyOptions): Classification;
}

const BLANK_TEXT = "must be a non-empty, non-blank string";

/** `JSON.stringify` writes a lone surrogate as an escape that the Rust side rejects; replace it with U+FFFD, as the native addon does. */
function wellFormed(text: string): string {
  return text.replace(/\p{Surrogate}/gu, "\uFFFD");
}

/** Blankness is the core's call, so an entry returned as `null` is the blank one. */
function requireText(
  result: Analysis | null | undefined,
  name: string,
): Analysis {
  if (result === null || result === undefined) {
    throw new RangeError(`${name} ${BLANK_TEXT}`);
  }
  return result;
}

function validateTexts(texts: readonly string[]): void {
  if (!Array.isArray(texts)) {
    throw new TypeError("texts must be an array of strings");
  }
  for (let i = 0; i < texts.length; i += 1) {
    if (typeof texts[i] !== "string") {
      throw new TypeError(`texts[${i}] must be a string`);
    }
  }
}

export function createApi(wasm: WasmBindings): SlopApi {
  function runEach(
    texts: readonly string[],
    options?: AnalyzeOptions,
  ): (Analysis | null)[] {
    const opts = validateOptions(options);
    validateTexts(texts);
    if (texts.length === 0) {
      return [];
    }
    return runJson(JSON.stringify(texts.map(wellFormed)), opts);
  }

  function runJson(
    textsJson: string,
    opts: ReturnType<typeof validateOptions>,
  ): (Analysis | null)[] {
    const raw = wasm.analyze_each_raw(
      textsJson,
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
    if (typeof text !== "string") {
      throw new TypeError("text must be a string");
    }
    return requireText(runEach([text], options)[0], "text");
  }

  function analyzeBatch(
    texts: readonly string[],
    options?: AnalyzeOptions,
  ): Analysis[] {
    validateOptions(options);
    validateTexts(texts);
    if (texts.length === 0) {
      throw new RangeError("texts must be a non-empty array of strings");
    }
    // Refuse a blank text before any text is scored; the core's rule says which is blank.
    const json = JSON.stringify(texts.map(wellFormed));
    const blank = wasm.first_blank_text(json);
    if (blank !== undefined) {
      throw new RangeError(
        `texts[${blank}] is blank; use analyzeEach to keep blank texts as null`,
      );
    }
    return runJson(json, validateOptions(options)).map((result, i) =>
      requireText(result, `texts[${i}]`),
    );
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
