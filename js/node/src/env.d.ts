declare module "node:module" {
  export function createRequire(url: string): (id: string) => unknown;
}

declare const process: {
  platform: string;
  arch: string;
  report?: { getReport(): { header: { glibcVersionRuntime?: string } } };
  once(event: "exit", listener: () => void): void;
};
