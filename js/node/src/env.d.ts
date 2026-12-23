declare module "node:module" {
  export function createRequire(url: string): (id: string) => unknown;
}

declare module "node:fs" {
  export function readdirSync(path: string): string[];
}

declare const process: {
  platform: string;
  arch: string;
  report?: { getReport(): { header: { glibcVersionRuntime?: string } } };
};
