#!/usr/bin/env node
// Importing the package loads the native addon; report a missing one as one line, not a stack trace.
const loaded = await import("../dist/index.js").catch((error) => {
  console.error(
    `is-it-slop: ${error instanceof Error ? error.message : error}`,
  );
  process.exitCode = 1;
});

if (loaded) {
  process.exitCode = loaded.cliMain(["is-it-slop", ...process.argv.slice(2)]);
}
