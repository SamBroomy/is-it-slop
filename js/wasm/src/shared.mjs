export function validateOptions(options = {}) {
  const { threshold, spans = false, topSentences = 0 } = options ?? {};
  const hasThreshold = threshold !== undefined && threshold !== null;
  if (hasThreshold) {
    if (
      typeof threshold !== "number" ||
      !Number.isFinite(threshold) ||
      threshold < 0 ||
      threshold > 1
    ) {
      throw new RangeError(
        `threshold must be a finite number in [0.0, 1.0], got ${threshold}`,
      );
    }
  }
  if (typeof spans !== "boolean") {
    throw new TypeError(`spans must be a boolean, got ${typeof spans}`);
  }
  if (
    typeof topSentences !== "number" ||
    !Number.isInteger(topSentences) ||
    topSentences < 0 ||
    topSentences > 0xffff_ffff
  ) {
    throw new RangeError(
      `topSentences must be an integer in [0, 4294967295], got ${topSentences}`,
    );
  }
  return {
    hasThreshold,
    threshold: hasThreshold ? threshold : 0,
    spans,
    topSentences,
  };
}

export function createApi(wasm) {
  function runEach(texts, options) {
    const opts = validateOptions(options);
    if (!Array.isArray(texts)) {
      throw new TypeError("texts must be an array of strings");
    }
    if (texts.length === 0) {
      return [];
    }
    for (let i = 0; i < texts.length; i += 1) {
      if (typeof texts[i] !== "string") {
        throw new TypeError(`texts[${i}] must be a string`);
      }
    }
    const raw = wasm.analyze_each_raw(
      JSON.stringify(texts),
      opts.hasThreshold ? opts.threshold : undefined,
      opts.spans ? 1 : 0,
      opts.topSentences,
    );
    return JSON.parse(raw);
  }

  function analyze(text, options) {
    validateOptions(options);
    if (typeof text !== "string" || text.trim().length === 0) {
      throw new RangeError("text must be a non-empty, non-blank string");
    }
    const [result] = runEach([text], options);
    if (result === null) {
      throw new RangeError("text must be a non-empty, non-blank string");
    }
    return result;
  }

  return {
    warmUp() {
      wasm.warm_up();
    },

    analyze,

    analyzeBatch(texts, options) {
      validateOptions(options);
      if (!Array.isArray(texts) || texts.length === 0) {
        throw new RangeError("texts must be a non-empty array of strings");
      }
      for (let i = 0; i < texts.length; i += 1) {
        if (typeof texts[i] !== "string" || texts[i].trim().length === 0) {
          throw new RangeError(
            `texts[${i}] must be a non-empty, non-blank string`,
          );
        }
      }
      return runEach(texts, options);
    },

    analyzeEach(texts, options) {
      return runEach(texts, options);
    },

    classify(text, options) {
      return analyze(text, { threshold: options?.threshold }).classification;
    },
  };
}
