import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { cpSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  analyze,
  analyzeAsync,
  analyzeBatch,
  analyzeBatchAsync,
  analyzeEach,
  analyzeEachAsync,
  availableBackends,
  BACKENDS,
  backendInfo,
  fallbackReport,
  BRANCH_SPLIT_GAP,
  classify,
  DOC_AI_THRESHOLD,
  DOC_HUMAN_THRESHOLD,
  MIN_JUDGED_TOKENS,
  MIXED_MIN_SHARE,
  MODEL_VERSION,
  SHORT_TEXT_WARNING_TOKENS,
  VERSION,
  warmUp,
} from "../dist/index.js";

const HUMAN_TEXT =
  "Four score and seven years ago our fathers brought forth on this continent, " +
  "a new nation, conceived in Liberty, and dedicated to the proposition that all men " +
  "are created equal. Now we are engaged in a great civil war, testing whether that " +
  "nation, or any nation so conceived and so dedicated, can long endure.";

const SOURCE = readFileSync(
  new URL("../src/index.ts", import.meta.url),
  "utf8",
);

/** The names declared inside `interface <name> { ... }` that match `pattern`. */
function declared(name, pattern) {
  const body = SOURCE.split(`interface ${name} `)[1].split("\n}")[0];
  return [...body.matchAll(pattern)].map((match) => match[1]).toSorted();
}

/** A float32 widened to a double prints 17 digits; its shortest decimal form has at most 9. */
const isShortF32 = (x) => Number(x.toPrecision(9)) === x;

const AI_TEXT =
  "Artificial intelligence has fundamentally transformed the landscape of modern technology, " +
  "revolutionizing industries ranging from healthcare to finance. By leveraging sophisticated " +
  "machine learning algorithms and neural network architectures, organizations can unlock " +
  "unprecedented insights from vast datasets, thereby streamlining operations and fostering " +
  "innovation at an extraordinary pace. Furthermore, it is crucial to navigate the ethical " +
  "implications of these advancements thoughtfully.";

test("constants are exposed", () => {
  assert.equal(typeof MODEL_VERSION, "string");
  assert.ok(MODEL_VERSION.length > 0);
  assert.match(VERSION, /^\d+\.\d+\.\d+/);
  assert.ok(DOC_AI_THRESHOLD > 0 && DOC_AI_THRESHOLD < 1);
  assert.ok(DOC_HUMAN_THRESHOLD > 0 && DOC_HUMAN_THRESHOLD < DOC_AI_THRESHOLD);
  assert.ok(SHORT_TEXT_WARNING_TOKENS > 0);
  assert.equal(MIN_JUDGED_TOKENS, 16);
  assert.ok(MIXED_MIN_SHARE > 0 && MIXED_MIN_SHARE < 1);
  assert.ok(BRANCH_SPLIT_GAP > 0 && BRANCH_SPLIT_GAP < 1);
});

test("the addon exports exactly what the NativeAddon interface declares", () => {
  const addon = createRequire(import.meta.url)("../is_it_slop_node.node");
  assert.deepEqual(
    Object.keys(addon).toSorted(),
    declared("NativeAddon", /^ {2}(\w+)\(/gm),
  );
});

test("an analysis has exactly the fields the Analysis interface declares", () => {
  const keys = Object.keys(analyze(HUMAN_TEXT)).toSorted();
  assert.deepEqual(keys, declared("Analysis", /^ {2}(\w+)\??:/gm));
});

test("analyzes human and AI text and matches classify", () => {
  warmUp();
  const human = analyze(HUMAN_TEXT, { spans: true, topSentences: 2 });
  const ai = analyze(AI_TEXT, { spans: true, topSentences: 2 });

  assert.ok(human.aiProbability < ai.aiProbability);
  assert.equal(ai.classification, "ai");
  assert.equal(classify(AI_TEXT), ai.classification);
  assert.ok(Math.abs(human.aiProbability + human.humanProbability - 1) < 1e-5);
  assert.ok(
    Math.abs(human.aiShare + human.aiAssistedShare + human.humanShare - 1) <
      1e-4,
  );
  assert.ok(human.tokenCount > 0);
  assert.equal(human.chunks.length, human.chunkCount);
  assert.ok(Array.isArray(human.spans) && human.spans.length > 0);
  assert.ok(ai.topAiSentences.length > 0 && ai.topAiSentences.length <= 2);

  const minimal = analyze(AI_TEXT);
  assert.equal(minimal.spans, null);
  assert.deepEqual(minimal.topAiSentences, []);
});

test("threshold override produces binary threshold basis", () => {
  const low = analyze(HUMAN_TEXT, { threshold: 0.0 });
  assert.equal(low.classification, "ai");
  assert.equal(low.basis, "threshold");

  const high = analyze(AI_TEXT, { threshold: 1.0 });
  assert.equal(high.classification, "human");
  assert.equal(high.basis, "threshold");
});

test("a very short text is uncertain as too short unless a threshold forces it", () => {
  const short = analyze("See you at 3pm.");
  assert.equal(short.classification, "uncertain");
  assert.equal(short.basis, "too_short");
  assert.equal(short.strength, "close");
  assert.ok(short.aiProbability > 0 && short.aiProbability < 1);
  assert.equal(
    analyze("See you at 3pm.", { threshold: 0.0 }).basis,
    "threshold",
  );
});

test("batch and each handle blanks and empty lists", () => {
  assert.deepEqual(analyzeEach([]), []);

  const each = analyzeEach([HUMAN_TEXT, "   ", AI_TEXT]);
  assert.equal(each.length, 3);
  assert.ok(each[0] !== null);
  assert.equal(each[1], null);
  assert.ok(each[2] !== null);

  const batch = analyzeBatch([HUMAN_TEXT, AI_TEXT]);
  assert.equal(batch.length, 2);
  assert.ok(Math.abs(batch[0].aiProbability - each[0].aiProbability) < 1e-5);
  assert.ok(Math.abs(batch[1].aiProbability - each[2].aiProbability) < 1e-5);
});

test("UTF-16 offsets slice surrogate pairs accurately", () => {
  const text = `🚀 Launch notes: ${AI_TEXT} 🎉 Final line.`;
  const result = analyze(text, { spans: true, topSentences: 3 });

  for (const chunk of result.chunks) {
    assert.ok(
      chunk.start >= 0 && chunk.start <= chunk.end && chunk.end <= text.length,
    );
    text.slice(chunk.start, chunk.end);
  }
  for (const span of result.spans) {
    assert.ok(
      span.start >= 0 && span.start <= span.end && span.end <= text.length,
    );
    assert.ok(text.slice(span.start, span.end).length > 0);
  }
  for (const sent of result.topAiSentences) {
    assert.ok(
      sent.start >= 0 && sent.start <= sent.end && sent.end <= text.length,
    );
    assert.ok(text.slice(sent.start, sent.end).length > 0);
  }
});

test("truncation reports what the model read", () => {
  const short = analyze(HUMAN_TEXT);
  assert.equal(short.isTruncated, false);
  assert.equal(short.truncation, null);

  const text = "The quick brown fox jumps over the lazy dog. ".repeat(10_000);
  const long = analyze(text);
  assert.equal(long.isTruncated, true);
  const cut = long.truncation;
  assert.equal(cut.tokensRead, long.tokenCount);
  assert.ok(cut.charsRead > 0 && cut.charsRead < cut.charsTotal);
  assert.equal(cut.charsTotal, text.length);
});

test("validates invalid inputs", () => {
  assert.throws(() => analyze(""), RangeError);
  assert.throws(() => analyze("   \n\t "), RangeError);
  assert.throws(() => analyze("hello", { threshold: -0.1 }), RangeError);
  assert.throws(() => analyze("hello", { threshold: 1.1 }), RangeError);
  assert.throws(() => analyze("hello", { threshold: Number.NaN }), RangeError);
  assert.throws(() => analyze("hello", { topSentences: -1 }), RangeError);
  assert.throws(() => analyze("hello", { topSentences: 2 ** 32 }), RangeError);
  assert.throws(() => analyzeBatch([]), RangeError);
  assert.throws(() => analyzeBatch(["ok", " "]), RangeError);
  assert.throws(() => analyzeBatch([123]), TypeError);
  assert.throws(() => analyze(123), TypeError);
  assert.throws(() => analyze("hello", { backend: "tpu" }), RangeError);
  assert.throws(() => analyzeEach([], { threshold: 2.0 }), RangeError);
});

test("threshold round-trips and reclassifies without rerunning", () => {
  const base = analyze(HUMAN_TEXT);
  assert.equal(base.threshold, null);
  assert.equal(analyze(HUMAN_TEXT, { threshold: 0.3 }).threshold, 0.3);
  for (const t of [0, 0.25, 0.3, base.aiProbability, 1]) {
    const at = analyze(HUMAN_TEXT, { threshold: t });
    assert.equal(base.classificationAt(t), at.classification);
    assert.equal(base.isAiAt(t), at.classification === "ai");
  }
  assert.throws(() => base.classificationAt(1.5), RangeError);
  assert.throws(() => base.isAiAt(Number.NaN), RangeError);
  assert.ok(!Object.keys(base).includes("isAiAt"));
});

test("token probabilities cover every token", () => {
  const result = analyze(AI_TEXT);
  assert.equal(result.tokenProbabilities.length, result.tokenCount);
  assert.ok(result.tokenCount > 0);
  assert.ok(result.tokenProbabilities.every((p) => p >= 0 && p <= 1));
});

test("scheduling options keep results", () => {
  const texts = [HUMAN_TEXT, AI_TEXT, "A third, short text."];
  const base = analyzeBatch(texts);
  for (const options of [
    { docsPerForward: 1, concurrent: false },
    { docsPerForward: 2, concurrent: true },
    { concurrent: false },
    { docsPerForward: 3 },
  ]) {
    const tuned = analyzeBatch(texts, options);
    for (let i = 0; i < texts.length; i += 1) {
      assert.ok(
        Math.abs(tuned[i].aiProbability - base[i].aiProbability) < 1e-5,
      );
      assert.equal(tuned[i].classification, base[i].classification);
    }
  }
  assert.throws(() => analyze("hello", { docsPerForward: 0 }), RangeError);
  assert.throws(() => analyze("hello", { docsPerForward: 1.5 }), RangeError);
  assert.throws(() => classify("hello", { docsPerForward: 0 }), RangeError);
});

test("backend selection keeps results and exposes available backends", async () => {
  const available = availableBackends();
  assert.ok(available.includes("flex"));
  assert.ok(!available.includes("auto"));
  const base = analyze(AI_TEXT);
  const flex = analyze(AI_TEXT, { backend: "flex" });
  const flexUpper = analyze(AI_TEXT, { backend: "FLEX" });
  assert.ok(Math.abs(base.aiProbability - flex.aiProbability) < 1e-6);
  assert.equal(flex.classification, base.classification);
  assert.equal(flexUpper.aiProbability, flex.aiProbability);
  const each = analyzeEach([HUMAN_TEXT, AI_TEXT], { backend: "flex" });
  assert.ok(each[0] !== null && each[1] !== null);
  assert.throws(
    () => analyze("hello", { backend: "tpu" }),
    /backend must be one of/,
  );
  // Every name is one Rust knows: it runs, or this build or host lacks it.
  for (const backend of BACKENDS) {
    if (backend === "auto" || available.includes(backend)) {
      backendInfo({ backend });
    } else {
      assert.throws(() => backendInfo({ backend }), /unavailable/);
    }
  }
  assert.ok(available.every((backend) => BACKENDS.includes(backend)));
  if (!available.includes("cuda")) {
    assert.throws(() => analyze("hello", { backend: "cuda" }), {
      name: "RangeError",
      message: /unavailable/,
    });
    assert.throws(() => backendInfo({ backend: "cuda" }), {
      name: "RangeError",
      message: /unavailable/,
    });
    assert.throws(() => analyzeBatch(["   "], { backend: "cuda" }), {
      name: "RangeError",
      message: /unavailable/,
    });
    await assert.rejects(analyzeBatchAsync(["   "], { backend: "cuda" }), {
      name: "RangeError",
      message: /unavailable/,
    });
  }
  assert.deepEqual(backendInfo({ backend: "flex" }), {
    backend: "flex",
    device: "flex",
  });
  assert.equal(fallbackReport({ backend: "flex" }), null);
  warmUp({ backend: "flex" });
  assert.throws(() => analyzeEach([], { backend: "tpu" }), RangeError);
  await assert.rejects(analyzeEachAsync([], { backend: "tpu" }), RangeError);
});

test("backend and cpuFallback read the environment", async () => {
  const prevBackend = process.env.IS_IT_SLOP_BACKEND;
  const prevFallback = process.env.IS_IT_SLOP_CPU_FALLBACK;
  try {
    process.env.IS_IT_SLOP_BACKEND = "bogus";
    assert.throws(() => analyze("Some text."), {
      name: "RangeError",
      message: /IS_IT_SLOP_BACKEND/,
    });
    assert.throws(() => analyzeEach([]), {
      name: "RangeError",
      message: /IS_IT_SLOP_BACKEND/,
    });
    await assert.rejects(analyzeEachAsync([]), {
      name: "RangeError",
      message: /IS_IT_SLOP_BACKEND/,
    });
    assert.throws(() => analyzeBatch(["   "]), {
      name: "RangeError",
      message: /IS_IT_SLOP_BACKEND/,
    });
    await assert.rejects(analyzeBatchAsync(["   "]), {
      name: "RangeError",
      message: /IS_IT_SLOP_BACKEND/,
    });
    assert.equal(backendInfo({ backend: "flex" }).backend, "flex");

    process.env.IS_IT_SLOP_BACKEND = "flex";
    assert.equal(backendInfo().backend, "flex");

    process.env.IS_IT_SLOP_CPU_FALLBACK = "0";
    assert.ok(analyze("Some text.").aiProbability >= 0);

    process.env.IS_IT_SLOP_CPU_FALLBACK = "maybe";
    assert.throws(() => analyze("Some text."), /IS_IT_SLOP_CPU_FALLBACK/);
    assert.throws(() => analyzeEach([]), /IS_IT_SLOP_CPU_FALLBACK/);
    assert.ok(analyze("Some text.", { cpuFallback: false }).aiProbability >= 0);
    assert.equal(backendInfo().backend, "flex");
    assert.equal(fallbackReport(), null);
  } finally {
    if (prevBackend === undefined) {
      delete process.env.IS_IT_SLOP_BACKEND;
    } else {
      process.env.IS_IT_SLOP_BACKEND = prevBackend;
    }
    if (prevFallback === undefined) {
      delete process.env.IS_IT_SLOP_CPU_FALLBACK;
    } else {
      process.env.IS_IT_SLOP_CPU_FALLBACK = prevFallback;
    }
  }
});

test("async variants match the sync ones", async () => {
  const sync = analyze(AI_TEXT);
  const later = await analyzeAsync(AI_TEXT);
  assert.equal(later.aiProbability, sync.aiProbability);
  assert.equal(later.classificationAt(0), "ai");
  const batch = await analyzeBatchAsync([HUMAN_TEXT, AI_TEXT]);
  assert.equal(batch.length, 2);
  await assert.rejects(analyzeAsync("   "), RangeError);
});

test("the core decides what is blank", () => {
  // U+0085 is whitespace to the core but not to JavaScript's trim(); U+FEFF is the reverse.
  assert.throws(() => analyze("\u0085"), RangeError);
  assert.throws(() => analyzeBatch([HUMAN_TEXT, "\u0085"]), RangeError);
  assert.equal(analyzeEach(["\u0085"])[0], null);
  assert.ok(analyze("\uFEFF").aiProbability >= 0);
});

test("a batch with a blank text is refused, naming it", async () => {
  const texts = [HUMAN_TEXT, AI_TEXT, "\u0085"];
  const message =
    "texts[2] is blank; use analyzeEach to keep blank texts as null";
  assert.throws(() => analyzeBatch(texts), new RangeError(message));
  await assert.rejects(analyzeBatchAsync(texts), new RangeError(message));
});

test("a lone surrogate is replaced, not rejected", () => {
  assert.ok(analyze(`${HUMAN_TEXT} \ud800 end`).aiProbability >= 0);
});

test("probabilities print as their shortest f32 decimal", () => {
  const result = analyze(AI_TEXT, { threshold: 0.3 });
  assert.equal(result.threshold, 0.3);
  assert.ok(
    isShortF32(result.aiProbability) && isShortF32(result.humanProbability),
  );
  assert.ok(result.tokenProbabilities.every(isShortF32));
});

const BIN = fileURLToPath(new URL("../bin/is-it-slop.js", import.meta.url));

test("the is-it-slop executable scores text", () => {
  const out = execFileSync(process.execPath, [BIN, "-o", "score", HUMAN_TEXT], {
    encoding: "utf8",
  });
  const score = Number(out.trim());
  assert.ok(score >= 0 && score <= 1, out);
});

test("the is-it-slop executable reports usage errors", () => {
  const run = spawnSync(process.execPath, [BIN, "--no-such-flag"], {
    encoding: "utf8",
  });
  assert.equal(run.status, 2);
});

test("self update points npm installs at npm", () => {
  const run = spawnSync(process.execPath, [BIN, "self", "update"], {
    encoding: "utf8",
  });
  assert.equal(run.status, 1);
  assert.match(run.stderr, /npm update --global is-it-slop/);
});

test("a missing binary is reported as one line", (t) => {
  // A copy of the package without the addon or its platform package.
  const dir = mkdtempSync(join(tmpdir(), "is-it-slop-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const root = fileURLToPath(new URL("..", import.meta.url));
  for (const name of ["bin", "dist", "package.json"]) {
    cpSync(join(root, name), join(dir, name), { recursive: true });
  }
  const run = (...flags) =>
    spawnSync(process.execPath, [...flags, join(dir, "bin", "is-it-slop.js")], {
      encoding: "utf8",
    });

  const installed = run();
  assert.equal(installed.status, 1);
  assert.match(installed.stderr, /^is-it-slop: .*optional dependency/);
  assert.equal(installed.stderr.trim().split("\n").length, 1);

  const unsupported = run(
    "--import",
    "data:text/javascript,Object.defineProperty(process,'platform',{value:'freebsd'})",
  );
  assert.equal(unsupported.status, 1);
  assert.match(
    unsupported.stderr,
    /no prebuilt binary for freebsd-.*Supported: /,
  );
  assert.equal(unsupported.stderr.trim().split("\n").length, 1);
});
