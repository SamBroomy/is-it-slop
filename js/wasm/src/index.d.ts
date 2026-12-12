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

export declare const MODEL_VERSION: string;
export declare const DOC_AI_THRESHOLD: number;
export declare const DOC_HUMAN_THRESHOLD: number;
export declare const SHORT_TEXT_WARNING_TOKENS: number;
export declare const MIXED_MIN_SHARE: number;
export declare const BRANCH_SPLIT_GAP: number;

/** Initialize the WebAssembly module in browser / edge runtimes. */
export declare function init(
  moduleOrPath?: RequestInfo | URL | Response | BufferSource | WebAssembly.Module,
): Promise<unknown>;

/** Synchronously initialize the WebAssembly module from bytes or a compiled module. */
export declare function initSync(
  module: BufferSource | WebAssembly.Module | { module: BufferSource | WebAssembly.Module },
): unknown;

/** Eagerly load the embedded model and tokenizer. */
export declare function warmUp(): void;

/** Analyze a single non-blank document. */
export declare function analyze(text: string, options?: AnalyzeOptions): Analysis;

/** Analyze a non-empty list of non-blank documents. */
export declare function analyzeBatch(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Analysis[];

/** Analyze each document, returning `null` in place for blank entries and `[]` for empty input. */
export declare function analyzeEach(
  texts: readonly string[],
  options?: AnalyzeOptions,
): (Analysis | null)[];

/** Return only the top-level classification for a single non-blank document. */
export declare function classify(
  text: string,
  options?: ClassifyOptions,
): Classification;

export default init;
