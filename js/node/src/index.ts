import { createRequire } from "node:module";

export type Classification = "Human" | "AI" | "Mixed" | "Uncertain";
export type Basis = "score" | "spans" | "contradiction" | "threshold";
export type Strength = "clear" | "close";
export type Verdict = "Human" | "AI-assisted" | "AI";

export interface AnalyzeOptions {
  /** Override the four-way calibration with a binary AI threshold in `[0.0, 1.0]`. */
  threshold?: number;
  /** Texts per forward pass, at least `1`. Scheduling changes speed, never results. */
  docsPerForward?: number;
  /** Run forward passes on a thread pool. Scheduling changes speed, never results. */
  concurrent?: boolean;
  /** Inference backend (`"auto"`, `"flex"`, `"cuda"`, ...). Defaults to `"auto"`. */
  backend?: string;
  /** Allow Flex fallback after a runtime accelerator failure. Defaults to `true`. */
  cpuFallback?: boolean;
  /** Wait for the accelerator before scoring instead of using Flex while it warms up. Defaults to `false`. */
  waitForDevice?: boolean;
  /** Include sentence-aligned CRF hotspots (`Analysis.hotspots`). Defaults to `false`. */
  spans?: boolean;
  /** Number of highest-scoring AI-leaning sentences to return. Defaults to `0`. */
  topSentences?: number;
}

export type ClassifyOptions = Pick<
  AnalyzeOptions,
  | "threshold"
  | "docsPerForward"
  | "concurrent"
  | "backend"
  | "cpuFallback"
  | "waitForDevice"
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

interface RawNativeAnalysis extends Omit<
  AnalysisData,
  "chunkDispersion" | "hotspots" | "threshold"
> {
  chunkDispersion?: number | null;
  hotspots?: Hotspot[] | null;
  threshold?: number | null;
}

interface NativeOptions {
  threshold: number | undefined;
  docsPerForward: number | undefined;
  concurrent: boolean | undefined;
  backend: string | undefined;
  cpuFallback: boolean | undefined;
  waitForDevice: boolean | undefined;
  spans: boolean;
  topSentences: number;
}

interface NativeAddon {
  modelVersion(): string;
  docAiThreshold(): number;
  docHumanThreshold(): number;
  shortTextWarningTokens(): number;
  mixedMinShare(): number;
  branchSplitGap(): number;
  availableBackends(): string[];
  warmUp(): void;
  cliMain(argv: string[]): number;
  analyzeEachNative(
    texts: string[],
    options: NativeOptions,
  ): (RawNativeAnalysis | null | undefined)[] | Error;
}

const require = createRequire(import.meta.url);

/** The npm package holding the prebuilt addon for this platform, e.g. `is-it-slop-linux-x64-gnu`. */
function platformPackage(): string {
  const { platform, arch } = process;
  if (platform === "linux") {
    // Node reports the glibc version it runs on; there is none on musl.
    const glibc = process.report?.getReport().header.glibcVersionRuntime;
    return `is-it-slop-linux-${arch}-${glibc ? "gnu" : "musl"}`;
  }
  return `is-it-slop-${platform}-${arch}`;
}

/** A build next to the package (`just js::build-node`), else the platform package npm installed. */
function loadNative(): NativeAddon {
  try {
    return require("../is_it_slop_node.node") as NativeAddon;
  } catch (error) {
    if ((error as { code?: string }).code !== "MODULE_NOT_FOUND") {
      throw error;
    }
  }
  const name = platformPackage();
  try {
    return require(`${name}/is_it_slop_node.node`) as NativeAddon;
  } catch (error) {
    if ((error as { code?: string }).code !== "MODULE_NOT_FOUND") {
      throw error;
    }
    throw new Error(
      `is-it-slop has no prebuilt binary for ${process.platform}-${process.arch}: ` +
        `the optional dependency ${name} is not installed (was it installed with --no-optional?)`,
    );
  }
}

const native = loadNative();

export const MODEL_VERSION: string = native.modelVersion();
export const DOC_AI_THRESHOLD: number = native.docAiThreshold();
export const DOC_HUMAN_THRESHOLD: number = native.docHumanThreshold();
export const SHORT_TEXT_WARNING_TOKENS: number =
  native.shortTextWarningTokens();
export const MIXED_MIN_SHARE: number = native.mixedMinShare();
export const BRANCH_SPLIT_GAP: number = native.branchSplitGap();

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

function validateOptions(options?: AnalyzeOptions): NativeOptions {
  const {
    threshold,
    docsPerForward,
    concurrent,
    backend,
    cpuFallback,
    waitForDevice,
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
  const hasBackend = backend !== undefined && backend !== null;
  if (hasBackend && typeof backend !== "string") {
    throw new TypeError(`backend must be a string, got ${typeof backend}`);
  }
  const hasCpuFallback = cpuFallback !== undefined && cpuFallback !== null;
  if (hasCpuFallback && typeof cpuFallback !== "boolean") {
    throw new TypeError(
      `cpuFallback must be a boolean, got ${typeof cpuFallback}`,
    );
  }
  const hasWaitForDevice =
    waitForDevice !== undefined && waitForDevice !== null;
  if (hasWaitForDevice && typeof waitForDevice !== "boolean") {
    throw new TypeError(
      `waitForDevice must be a boolean, got ${typeof waitForDevice}`,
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
    backend: hasBackend ? backend : undefined,
    cpuFallback: hasCpuFallback ? cpuFallback : undefined,
    waitForDevice: hasWaitForDevice ? waitForDevice : undefined,
    spans,
    topSentences,
  };
}

// Shared prototype, so the methods stay off each result's own (enumerable, JSON) fields.
const analysisMethods: Pick<Analysis, "classificationAt" | "isAiAt"> = {
  classificationAt(this: Analysis, threshold: number): Classification {
    return this.isAiAt(threshold) ? "AI" : "Human";
  },
  isAiAt(this: Analysis, threshold: number): boolean {
    validateThreshold(threshold);
    // The library compares in f32; round both sides the same way.
    return Math.fround(this.aiProbability) >= Math.fround(threshold);
  },
};

function normalizeAnalysis(
  item: RawNativeAnalysis | null | undefined,
): Analysis | null {
  if (item === null || item === undefined) {
    return null;
  }
  const data: AnalysisData = {
    ...item,
    chunkDispersion: item.chunkDispersion ?? null,
    hotspots: item.hotspots ?? null,
    threshold: item.threshold ?? null,
  };
  return Object.assign(Object.create(analysisMethods), data);
}

/**
 * Run the `is-it-slop` command line on `argv` (the program name first) and return its exit code.
 * The package's `is-it-slop` executable calls this.
 */
export function cliMain(argv: readonly string[]): number {
  return native.cliMain([...argv]);
}

/** Return the inference backends this build can run on this host. */
export function availableBackends(): string[] {
  return native.availableBackends();
}

/** Eagerly load the embedded model and tokenizer. */
export function warmUp(): void {
  native.warmUp();
}

/** Analyze each document in parallel, returning `null` for blank entries and `[]` for empty input. */
export function analyzeEach(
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
  const result = native.analyzeEachNative([...texts], opts);
  if (result instanceof Error) {
    throw result;
  }
  return result.map(normalizeAnalysis);
}

/** Analyze a single non-blank document. */
export function analyze(text: string, options?: AnalyzeOptions): Analysis {
  validateOptions(options);
  if (typeof text !== "string" || text.trim().length === 0) {
    throw new RangeError("text must be a non-empty, non-blank string");
  }
  const [result] = analyzeEach([text], options);
  if (result === null || result === undefined) {
    throw new RangeError("text must be a non-empty, non-blank string");
  }
  return result;
}

/** Analyze a non-empty list of non-blank documents in parallel. */
export function analyzeBatch(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Analysis[] {
  validateOptions(options);
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new RangeError("texts must be a non-empty array of strings");
  }
  for (let i = 0; i < texts.length; i += 1) {
    if (typeof texts[i] !== "string" || texts[i].trim().length === 0) {
      throw new RangeError(`texts[${i}] must be a non-empty, non-blank string`);
    }
  }
  return analyzeEach(texts, options) as Analysis[];
}

/** Return only the top-level classification for a single non-blank document. */
export function classify(
  text: string,
  options?: ClassifyOptions,
): Classification {
  return analyze(text, {
    threshold: options?.threshold,
    docsPerForward: options?.docsPerForward,
    concurrent: options?.concurrent,
    backend: options?.backend,
    cpuFallback: options?.cpuFallback,
    waitForDevice: options?.waitForDevice,
  }).classification;
}
