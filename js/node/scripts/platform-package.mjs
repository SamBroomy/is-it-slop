// Write the npm package that carries one platform's addon.
// Usage: node scripts/platform-package.mjs <package> <addon.node> <out-dir>   (run from js/node)
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [name, addon, outDir] = process.argv.slice(2);
if (!name || !addon || !outDir) {
  throw new Error(
    "usage: platform-package.mjs <package> <addon.node> <out-dir>",
  );
}

const platform = JSON.parse(readFileSync("platforms.json", "utf8")).find(
  (entry) => entry.package === name,
);
if (!platform) {
  throw new Error(`${name} is not in platforms.json`);
}
const main = JSON.parse(readFileSync("package.json", "utf8"));

mkdirSync(outDir, { recursive: true });
copyFileSync(addon, join(outDir, "is_it_slop_node.node"));
copyFileSync("../../LICENSE", join(outDir, "LICENSE"));
writeFileSync(
  join(outDir, "package.json"),
  `${JSON.stringify(
    {
      name,
      version: main.version,
      description: `The ${platform.os}-${platform.cpu}${platform.libc ? `-${platform.libc}` : ""} binary of is-it-slop. Install is-it-slop instead.`,
      license: main.license,
      homepage: main.homepage,
      repository: main.repository,
      os: [platform.os],
      cpu: [platform.cpu],
      ...(platform.libc && { libc: [platform.libc] }),
      files: ["is_it_slop_node.node", "LICENSE"],
    },
    null,
    2,
  )}\n`,
);
