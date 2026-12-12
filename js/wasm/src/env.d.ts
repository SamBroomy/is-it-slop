declare module "node:fs" {
  export function readFileSync(path: URL): Uint8Array;
}

declare module "../pkg/is_it_slop_wasm.js" {
  export type InitInput =
    | RequestInfo
    | URL
    | Response
    | BufferSource
    | WebAssembly.Module;

  export type SyncInitInput =
    | BufferSource
    | WebAssembly.Module
    | { module: BufferSource | WebAssembly.Module };

  export default function init(moduleOrPath?: InitInput): Promise<unknown>;
  export function initSync(module: SyncInitInput): unknown;
  export function model_version(): string;
  export function doc_ai_threshold(): number;
  export function doc_human_threshold(): number;
  export function short_text_warning_tokens(): number;
  export function mixed_min_share(): number;
  export function branch_split_gap(): number;
  export function warm_up(): void;
  export function analyze_each_raw(
    textsJson: string,
    threshold: number | undefined,
    flags: number,
    topSentences: number,
  ): string;
}
