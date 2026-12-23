import { readdirSync } from "node:fs";
import { createRequire } from "node:module";

export type Classification = "human" | "ai" | "mixed" | "uncertain";
export type Basis =
  | "score"
  | "spans"
  | "contradiction"
  | "threshold"
  | "too_short";
export type Strength = "clear" | "close";
export type SpanLabel = "human" | "ai_assisted" | "ai";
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

/**
 * Options for one call. There is no detector object: pass them on each call. `backend` and
 * `cpuFallback` read `IS_IT_SLOP_BACKEND` and `IS_IT_SLOP_CPU_FALLBACK` on every call they are unset.
 */
export interface AnalyzeOptions {
  /** Override the four-way calibration with a binary AI threshold in `[0.0, 1.0]`. */
  threshold?: number | undefined;
  /** Texts per forward pass, at least `1`. Scheduling changes speed, never results. */
  docsPerForward?: number | undefined;
  /** Run forward passes on a thread pool. Scheduling changes speed, never results. */
  concurrent?: boolean | undefined;
  /** Inference backend (`"auto"`, `"flex"`, `"cuda"`, ...); an unknown name throws `RangeError`. Defaults to `IS_IT_SLOP_BACKEND`, else `"auto"`. */
  backend?: Backend | undefined;
  /** Allow Flex fallback after a runtime accelerator failure. Defaults to `IS_IT_SLOP_CPU_FALLBACK`, else `true`. */
  cpuFallback?: boolean | undefined;
  /** Include sentence-aligned CRF spans (`Analysis.spans`). Defaults to `false`. */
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

/** The backend and device a call with the given options runs on. */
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

interface RawNativeAnalysis extends Omit<
  AnalysisData,
  "chunkDispersion" | "spans" | "threshold" | "truncation"
> {
  chunkDispersion?: number | null;
  spans?: Span[] | null;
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
  firstBlankText(texts: string[]): number | null | undefined;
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

/** Node reports the glibc version it runs on; there is none on musl. Without `process.report`, look for musl's loader. */
function isMusl(): boolean {
  const report = process.report?.getReport();
  if (report !== undefined) {
    return !report.header.glibcVersionRuntime;
  }
  try {
    return readdirSync("/lib").some((name) => name.startsWith("ld-musl-"));
  } catch {
    return false;
  }
}

/** The npm package holding the prebuilt addon for this platform, e.g. `is-it-slop-linux-x64-gnu`. */
function platformPackage(): string {
  const { platform, arch } = process;
  if (platform === "linux") {
    return `is-it-slop-linux-${arch}-${isMusl() ? "musl" : "gnu"}`;
  }
  return `is-it-slop-${platform}-${arch}`;
}

/** The platform packages this version lists as optional dependencies. */
function supportedPlatforms(): string[] {
  const manifest = require("../package.json") as {
    optionalDependencies?: Record<string, string>;
  };
  return Object.keys(manifest.optionalDependencies ?? {}).map((name: string) =>
    name.slice("is-it-slop-".length),
  );
}

function missingBinaryError(name: string, cause: unknown): Error {
  const platform = name.slice("is-it-slop-".length);
  const supported = supportedPlatforms();
  const message = supported.includes(platform)
    ? `is-it-slop could not find its binary for ${platform}: the optional dependency ${name} is not installed. Reinstall without --omit=optional.`
    : `is-it-slop has no prebuilt binary for ${platform}. Supported: ${supported.join(", ")}.`;
  return new Error(message, { cause });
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
    throw missingBinaryError(name, error);
  }
}

const native = loadNative();

/** Version of this npm package. */
export const VERSION: string = (
  require("../package.json") as { version: string }
).version;
/** Version of the embedded model, which changes less often than the package. */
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
      `threshold must be in [0.0, 1.0], got ${String(threshold)}`,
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
      `docsPerForward must be an integer of at least 1, got ${String(docsPerForward)}`,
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
  const normalizedBackend = hasBackend ? backend.toLowerCase() : undefined;
  if (
    normalizedBackend !== undefined &&
    !(BACKENDS as readonly string[]).includes(normalizedBackend)
  ) {
    throw new RangeError(
      `backend must be one of ${BACKENDS.join(", ")}, got ${backend}`,
    );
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
    backend: normalizedBackend,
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
    spans: item.spans ?? null,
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

/** Map native `InvalidArg` errors (unavailable backend, bad env var) to `RangeError`. */
function rethrowNative(err: unknown): never {
  if (err instanceof Error && "code" in err && err.code === "InvalidArg") {
    throw new RangeError(err.message);
  }
  throw err;
}

/** Run a synchronous native call, turning `InvalidArg` failures into `RangeError`. */
function callNative<T>(fn: () => T | Error): T {
  try {
    const value = fn();
    if (value instanceof Error) {
      rethrowNative(value);
    }
    return value;
  } catch (err) {
    rethrowNative(err);
  }
}

/** Return the backend and device a call with these options runs on. */
export function backendInfo(options?: BackendSelection): BackendInfo {
  return callNative(() => native.backendInfo(validateOptions(options)));
}

/**
 * Return what the accelerator fallback has done in this process for the backend these options
 * select, or `null` if its device has not failed.
 */
export function fallbackReport(
  options?: BackendSelection,
): FallbackReport | null {
  const report = callNative(() =>
    native.fallbackReport(validateOptions(options)),
  );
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
  callNative(() => native.warmUp(validateOptions(options)));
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

const BLANK_TEXT = "must be a non-empty, non-blank string";

/** Blankness is the core's call, so an entry the addon returns as `null` is the blank one. */
function requireText(
  result: Analysis | null | undefined,
  name: string,
): Analysis {
  if (result === null || result === undefined) {
    throw new RangeError(`${name} ${BLANK_TEXT}`);
  }
  return result;
}

function requireTexts(results: (Analysis | null)[]): Analysis[] {
  return results.map((result, i) => requireText(result, `texts[${i}]`));
}

function validateText(text: string): void {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
}

/** Refuse a batch with a blank text before any text is scored; the core's rule says which is blank. */
function validateNoBlanks(texts: readonly string[]): void {
  const blank = native.firstBlankText([...texts]);
  if (blank !== null && blank !== undefined) {
    throw new RangeError(
      `texts[${blank}] is blank; use analyzeEach to keep blank texts as null`,
    );
  }
}

/**
 * Analyze each document in parallel, returning `null` for blank entries and `[]` for empty input.
 * A device error (with `cpuFallback: false`) fails the whole call and discards the texts already scored.
 */
export function analyzeEach(
  texts: readonly string[],
  options?: AnalyzeOptions,
): (Analysis | null)[] {
  const opts = validateOptions(options);
  validateTexts(texts);
  const result = callNative(() => native.analyzeEachNative([...texts], opts));
  return result.map(normalizeAnalysis);
}

/**
 * {@link analyzeEach} on libuv's thread pool, so the event loop keeps running. The call holds one
 * of the pool's threads (4 by default, shared with `fs`, `dns` and `crypto`) until it finishes
 * and cannot be cancelled.
 */
export async function analyzeEachAsync(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Promise<(Analysis | null)[]> {
  const opts = validateOptions(options);
  validateTexts(texts);
  try {
    const result = await native.analyzeEachNativeAsync([...texts], opts);
    return result.map(normalizeAnalysis);
  } catch (err) {
    rethrowNative(err);
  }
}

/** Analyze a single non-blank document; throws `RangeError` for a blank one. */
export function analyze(text: string, options?: AnalyzeOptions): Analysis {
  validateOptions(options);
  validateText(text);
  return requireText(analyzeEach([text], options)[0], "text");
}

/** {@link analyze} on libuv's thread pool; see {@link analyzeEachAsync} for its limits. */
export async function analyzeAsync(
  text: string,
  options?: AnalyzeOptions,
): Promise<Analysis> {
  validateOptions(options);
  validateText(text);
  return requireText((await analyzeEachAsync([text], options))[0], "text");
}

/** Analyze a non-empty list of non-blank documents in parallel; one blank text throws `RangeError`. */
export function analyzeBatch(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Analysis[] {
  const opts = validateOptions(options);
  validateTexts(texts);
  if (texts.length === 0) {
    throw new RangeError("texts must be a non-empty array of strings");
  }
  // Validate backend availability and IS_IT_SLOP_* env vars before rejecting blank text.
  callNative(() => native.analyzeEachNative([], opts));
  validateNoBlanks(texts);
  return requireTexts(
    callNative(() => native.analyzeEachNative([...texts], opts)).map(
      normalizeAnalysis,
    ),
  );
}

/** {@link analyzeBatch} on libuv's thread pool; see {@link analyzeEachAsync} for its limits. */
export async function analyzeBatchAsync(
  texts: readonly string[],
  options?: AnalyzeOptions,
): Promise<Analysis[]> {
  const opts = validateOptions(options);
  validateTexts(texts);
  if (texts.length === 0) {
    throw new RangeError("texts must be a non-empty array of strings");
  }
  // Validate backend availability and IS_IT_SLOP_* env vars before rejecting blank text.
  callNative(() => native.analyzeEachNative([], opts));
  validateNoBlanks(texts);
  try {
    const result = await native.analyzeEachNativeAsync([...texts], opts);
    return requireTexts(result.map(normalizeAnalysis));
  } catch (err) {
    rethrowNative(err);
  }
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
