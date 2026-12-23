import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import * as webApi from "../dist/index.js";
import {
  analyze,
  analyzeBatch,
  analyzeEach,
  BRANCH_SPLIT_GAP,
  classify,
  DOC_AI_THRESHOLD,
  DOC_HUMAN_THRESHOLD,
  MIN_JUDGED_TOKENS,
  MIXED_MIN_SHARE,
  MODEL_VERSION,
  SHORT_TEXT_WARNING_TOKENS,
  warmUp,
} from "../dist/node.js";

const HUMAN_TEXT =
  "Four score and seven years ago our fathers brought forth on this continent, " +
  "a new nation, conceived in Liberty, and dedicated to the proposition that all men " +
  "are created equal. Now we are engaged in a great civil war, testing whether that " +
  "nation, or any nation so conceived and so dedicated, can long endure.";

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
  assert.ok(DOC_AI_THRESHOLD > 0 && DOC_AI_THRESHOLD < 1);
  assert.ok(DOC_HUMAN_THRESHOLD > 0 && DOC_HUMAN_THRESHOLD < DOC_AI_THRESHOLD);
  assert.ok(SHORT_TEXT_WARNING_TOKENS > 0);
  assert.equal(MIN_JUDGED_TOKENS, 16);
  assert.ok(MIXED_MIN_SHARE > 0 && MIXED_MIN_SHARE < 1);
  assert.ok(BRANCH_SPLIT_GAP > 0 && BRANCH_SPLIT_GAP < 1);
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

test("an analysis has exactly the fields the Analysis interface declares", () => {
  const source = readFileSync(
    new URL("../src/shared.ts", import.meta.url),
    "utf8",
  );
  const body = source.split("export interface Analysis ")[1].split("\n}")[0];
  const declared = [...body.matchAll(/^ {2}(\w+)\??:/gm)]
    .map((match) => match[1])
    .toSorted();
  assert.deepEqual(Object.keys(analyze(HUMAN_TEXT)).toSorted(), declared);
});

test("the core decides what is blank", () => {
  // U+0085 is whitespace to the core but not to JavaScript's trim(); U+FEFF is the reverse.
  assert.throws(() => analyze("\u0085"), RangeError);
  assert.throws(() => analyzeBatch([HUMAN_TEXT, "\u0085"]), RangeError);
  assert.equal(analyzeEach(["\u0085"])[0], null);
  assert.ok(analyze("\uFEFF").aiProbability >= 0);
});

test("a batch with a blank text is refused, naming it", () => {
  assert.throws(
    () => analyzeBatch([HUMAN_TEXT, AI_TEXT, "\u0085"]),
    new RangeError(
      "texts[2] is blank; use analyzeEach to keep blank texts as null",
    ),
  );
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
  assert.ok(isShortF32(DOC_AI_THRESHOLD) && isShortF32(MIXED_MIN_SHARE));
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
  assert.throws(() => analyzeBatch("not an array"), TypeError);
  assert.throws(() => analyzeBatch([123]), TypeError);
  assert.throws(() => analyzeBatch(["ok", " "]), RangeError);
  assert.throws(() => analyzeEach([], { threshold: 2.0 }), RangeError);
});

test("web entrypoint initializes live constant bindings and scores identically", () => {
  assert.throws(() => webApi.classify(AI_TEXT), /not initialized/);
  const bytes = readFileSync(
    new URL("../pkg/is_it_slop_wasm_bg.wasm", import.meta.url),
  );
  webApi.initSync({ module: bytes });
  assert.equal(webApi.MODEL_VERSION, MODEL_VERSION);
  assert.equal(webApi.DOC_AI_THRESHOLD, DOC_AI_THRESHOLD);
  assert.equal(webApi.classify(AI_TEXT), "ai");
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
