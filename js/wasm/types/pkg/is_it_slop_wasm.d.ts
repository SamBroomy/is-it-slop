export type InitInput =
  | RequestInfo
  | URL
  | Response
  | BufferSource
  | WebAssembly.Module;

export type SyncInitInput = BufferSource | WebAssembly.Module;

export default function init(
  moduleOrPath?:
    | { module_or_path: InitInput | Promise<InitInput> }
    | InitInput
    | Promise<InitInput>,
): Promise<unknown>;
export function initSync(
  module: { module: SyncInitInput } | SyncInitInput,
): unknown;
export function model_version(): string;
export function doc_ai_threshold(): number;
export function doc_human_threshold(): number;
export function short_text_warning_tokens(): number;
export function min_judged_tokens(): number;
export function mixed_min_share(): number;
export function branch_split_gap(): number;
export function warm_up(): void;
export function first_blank_text(textsJson: string): number | undefined;
export function analyze_each_raw(
  textsJson: string,
  threshold: number | undefined,
  docsPerForward: number | undefined,
  concurrent: boolean | undefined,
  flags: number,
  topSentences: number,
): string;
