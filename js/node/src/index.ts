import { createRequire } from "node:module";

export type Classification = "human" | "ai" | "mixed" | "uncertain";
export type Basis =
  | "score"
  | "spans"
  | "contradiction"
  | "threshold"
  | "too_short";
export type Strength = "clear" | "close";
export type Verdict = "human" | "ai_assisted" | "ai";
/** Every backend name, `"auto"` first; `availableBackends()` lists the ones this host can run. */
export const BACKENDS = [
  "auto",
  "flex",
  "cuda",
  "rocm",
  "metal",
  "wgpu",
  "vulkan",
] as const;
export type Backend = (typeof BACKENDS)[number];
/** A backend a call runs on: never `"auto"`, which resolves to one of these. */
export type ConcreteBackend = Exclude<Backend, "auto">;

export interface AnalyzeOptions {
  /** Override the four-way calibration with a binary AI threshold in `[0.0, 1.0]`. */
  threshold?: number | undefined;
  /** Texts per forward pass, at least `1`. Scheduling changes speed, never results. */
  docsPerForward?: number | undefined;
  /** Run forward passes on a thread pool. Scheduling changes speed, never results. */
  concurrent?: boolean | undefined;
  /** Inference backend (`"auto"`, `"flex"`, `"cuda"`, ...). Defaults to `IS_IT_SLOP_BACKEND`, else `"auto"`. */
  backend?: Backend | undefined;
  /** Allow Flex fallback after a runtime accelerator failure. Defaults to `IS_IT_SLOP_CPU_FALLBACK`, else `true`. */
  cpuFallback?: boolean | undefined;
  /** Include sentence-aligned CRF hotspots (`Analysis.hotspots`). Defaults to `false`. */
  spans?: boolean | undefined;
  /** Number of highest-scoring AI-leaning sentences to return. Defaults to `0`. */
  topSentences?: number | undefined;
}

export type ClassifyOptions = Pick<
  AnalyzeOptions,
  "threshold" | "docsPerForward" | "concurrent" | "backend" | "cpuFallback"
>;

/** The options that choose and prepare a backend. */
export type BackendOptions = Pick<AnalyzeOptions, "backend" | "cpuFallback">;

/** The option that selects a backend. */
export type BackendSelection = Pick<AnalyzeOptions, "backend">;

/** The backend and device a detector runs on. */
export interface BackendInfo {
  /** The concrete backend, e.g. `"flex"` or `"cuda"`; never `"auto"`. */
  backend: ConcreteBackend;
  /** Device label, e.g. `"flex"` or `"cuda:0"`. */
  device: string;
}

/** What the accelerator fallback did after a runtime device failure. */
export interface FallbackReport {
  /** The accelerator that failed. */
  backend: ConcreteBackend;
  /** Failed accelerator forward passes since the process started. */
  failures: number;
  /** Groups scored on Flex because of a failure or cooldown. */
  cpuGroups: number;
  /** Consecutive failures still blocking the accelerator; `0` means it recovered. */
  consecutiveFailures: number;
  /** First line of the most recent device error. */
  lastError: string | null;
  /** Milliseconds until the next accelerator probe while cooling down. */
  retryInMs: number | null;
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

interface RawNativeAnalysis extends Omit<
  AnalysisData,
  "chunkDispersion" | "hotspots" | "threshold" | "truncation"
> {
  chunkDispersion?: number | null;
  hotspots?: Hotspot[] | null;
  threshold?: number | null;
  truncation?: Truncation | null;
}

interface NativeOptions {
  threshold: number | undefined;
  docsPerForward: number | undefined;
  concurrent: boolean | undefined;
  backend: string | undefined;
  cpuFallback: boolean | undefined;
  spans: boolean;
  topSentences: number;
}

interface NativeAddon {
  modelVersion(): string;
  docAiThreshold(): number;
  docHumanThreshold(): number;
  shortTextWarningTokens(): number;
  minJudgedTokens(): number;
  mixedMinShare(): number;
  branchSplitGap(): number;
  availableBackends(): ConcreteBackend[];
  backendInfo(options: NativeOptions): BackendInfo | Error;
  fallbackReport(
    options: NativeOptions,
  ): RawFallbackReport | null | undefined | Error;
  warmUp(options: NativeOptions): undefined | Error;
  cliMain(argv: string[]): number;
  analyzeEachNative(
    texts: string[],
    options: NativeOptions,
  ): (RawNativeAnalysis | null | undefined)[] | Error;
  analyzeEachNativeAsync(
    texts: string[],
    options: NativeOptions,
  ): Promise<(RawNativeAnalysis | null | undefined)[]>;
}

interface RawFallbackReport extends Omit<
  FallbackReport,
  "lastError" | "retryInMs"
> {
  lastError?: string | null;
  retryInMs?: number | null;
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
      { cause: error },
    );
  }
}

const native = loadNative();

export const MODEL_VERSION: string = native.modelVersion();
export const DOC_AI_THRESHOLD: number = native.docAiThreshold();
export const DOC_HUMAN_THRESHOLD: number = native.docHumanThreshold();
export const SHORT_TEXT_WARNING_TOKENS: number =
  native.shortTextWarningTokens();
export const MIN_JUDGED_TOKENS: number = native.minJudgedTokens();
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
    truncation: item.truncation ?? null,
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
export function availableBackends(): ConcreteBackend[] {
  return native.availableBackends();
}

/** The addon returns a failure as an `Error` value; throw it. */
function unwrap<T>(value: T | Error): T {
  if (value instanceof Error) {
    throw value;
  }
  return value;
}

/** Return the backend and device a detector with these options runs on. */
export function backendInfo(options?: BackendSelection): BackendInfo {
  return unwrap(native.backendInfo(validateOptions(options)));
}

/**
 * Return what the accelerator fallback has done in this process for the backend these options
 * select, or `null` if its device has not failed.
 */
export function fallbackReport(
  options?: BackendSelection,
): FallbackReport | null {
  const report = unwrap(native.fallbackReport(validateOptions(options)));
  if (report === null || report === undefined) {
    return null;
  }
  return {
    ...report,
    lastError: report.lastError ?? null,
    retryInMs: report.retryInMs ?? null,
  };
}

/** Prepare the model for the backend these options select, blocking until an accelerator is ready. */
export function warmUp(options?: BackendOptions): void {
  unwrap(native.warmUp(validateOptions(options)));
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

function validateBatch(texts: readonly string[]): void {
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new RangeError("texts must be a non-empty array of strings");
  }
  for (let i = 0; i < texts.length; i += 1) {
    if (typeof texts[i] !== "string" || texts[i].trim().length === 0) {
      throw new RangeError(`texts[${i}] must be a non-empty, non-blank string`);
    }
  }
}

function validateText(text: string): void {
  if (typeof text !== "string" || text.trim().length === 0) {
    throw new RangeError("text must be a non-empty, non-blank string");
  }
}

/**
 * Analyze each document in parallel, returning `null` for blank entries and `[]` for empty input.
 * A device error (with `cpuFallback: false`) fails the whole call.
 */
export function analyzeEach(
  texts: readonly string[],
  options?: AnalyzeOptions,
): (Analysis | null)[] {
  const opts = validateOptions(options);
  validateTexts(texts);
  if (texts.length === 0) {
    return [];
  }
  const result = native.analyzeEachNative([...texts], opts);
  if (result instanceof Error) {
    throw result;
  }
  return result.map(normalizeAnalysis);
}

/** {@link analyzeEach} on a worker thread, so the event loop keeps running. */
export async function analyzeEachAsync(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Promise<(Analysis | null)[]> {
  const opts = validateOptions(options);
  validateTexts(texts);
  if (texts.length === 0) {
    return [];
  }
  const result = await native.analyzeEachNativeAsync([...texts], opts);
  return result.map(normalizeAnalysis);
}

/** Analyze a single non-blank document. */
export function analyze(text: string, options?: AnalyzeOptions): Analysis {
  validateOptions(options);
  validateText(text);
  return analyzeEach([text], options)[0] as Analysis;
}

/** {@link analyze} on a worker thread, so the event loop keeps running. */
export async function analyzeAsync(
  text: string,
  options?: AnalyzeOptions,
): Promise<Analysis> {
  validateOptions(options);
  validateText(text);
  return (await analyzeEachAsync([text], options))[0] as Analysis;
}

/** Analyze a non-empty list of non-blank documents in parallel. */
export function analyzeBatch(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Analysis[] {
  validateOptions(options);
  validateBatch(texts);
  return analyzeEach(texts, options) as Analysis[];
}

/** {@link analyzeBatch} on a worker thread, so the event loop keeps running. */
export async function analyzeBatchAsync(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Promise<Analysis[]> {
  validateOptions(options);
  validateBatch(texts);
  return (await analyzeEachAsync(texts, options)) as Analysis[];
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
  }).classification;
}
