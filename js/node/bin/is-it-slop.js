#!/usr/bin/env node
import { cliMain } from "../dist/index.js";

process.exitCode = cliMain(["is-it-slop", ...process.argv.slice(2)]);
