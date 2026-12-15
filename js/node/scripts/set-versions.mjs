// Set one version on every npm package and pin the main package's platform dependencies to it.
// Usage: node scripts/set-versions.mjs <version>   (run from js/node)
import { readFileSync, writeFileSync } from "node:fs";

const version = process.argv[2];
if (!version) {
  throw new Error("usage: set-versions.mjs <version>");
}

const platforms = JSON.parse(readFileSync("platforms.json", "utf8"));

function update(path, change) {
  const manifest = JSON.parse(readFileSync(path, "utf8"));
  manifest.version = version;
  change(manifest);
  writeFileSync(path, `${JSON.stringify(manifest, null, 2)}\n`);
}

update("package.json", (manifest) => {
  manifest.optionalDependencies = Object.fromEntries(
    platforms.map(({ package: name }) => [name, version]),
  );
});
update("../wasm/package.json", () => {});
