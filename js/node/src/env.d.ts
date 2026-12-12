declare module "node:module" {
  export function createRequire(url: string): (id: string) => unknown;
}
