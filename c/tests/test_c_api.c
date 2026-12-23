#include "is_it_slop.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The header is hand-written, so these literals pin its layout. The Rust
 * `layout_matches_the_header` test asserts the same numbers against the Rust
 * structs: a change to either side fails one of the two. Sizes assume a 64-bit
 * `size_t`, as on every shipped target. C99 has no _Static_assert, so a
 * negative array size fails the build instead. */
#define LAYOUT_CHECK(id, cond) typedef char layout_##id[(cond) ? 1 : -1]
#define LAYOUT_SIZE(type, size)                                                \
  LAYOUT_CHECK(type##_size, sizeof(type) == (size))
#define LAYOUT_OFFSET(type, field, offset)                                     \
  LAYOUT_CHECK(type##_##field, offsetof(type, field) == (offset))

#if SIZE_MAX == UINT64_MAX
LAYOUT_SIZE(IsItSlopOptions, 56);
LAYOUT_OFFSET(IsItSlopOptions, struct_size, 0);
LAYOUT_OFFSET(IsItSlopOptions, has_threshold, 8);
LAYOUT_OFFSET(IsItSlopOptions, threshold, 12);
LAYOUT_OFFSET(IsItSlopOptions, has_docs_per_forward, 16);
LAYOUT_OFFSET(IsItSlopOptions, docs_per_forward, 24);
LAYOUT_OFFSET(IsItSlopOptions, has_concurrent, 32);
LAYOUT_OFFSET(IsItSlopOptions, concurrent, 33);
LAYOUT_OFFSET(IsItSlopOptions, spans, 34);
LAYOUT_OFFSET(IsItSlopOptions, top_sentences, 40);
LAYOUT_OFFSET(IsItSlopOptions, backend, 48);
LAYOUT_OFFSET(IsItSlopOptions, cpu_fallback, 52);
LAYOUT_SIZE(IsItSlopBackendInfo, 36);
LAYOUT_OFFSET(IsItSlopBackendInfo, backend, 0);
LAYOUT_OFFSET(IsItSlopBackendInfo, device, 4);
LAYOUT_SIZE(IsItSlopFallbackReport, 296);
LAYOUT_OFFSET(IsItSlopFallbackReport, backend, 0);
LAYOUT_OFFSET(IsItSlopFallbackReport, failures, 8);
LAYOUT_OFFSET(IsItSlopFallbackReport, cpu_groups, 16);
LAYOUT_OFFSET(IsItSlopFallbackReport, consecutive_failures, 24);
LAYOUT_OFFSET(IsItSlopFallbackReport, has_retry_in, 28);
LAYOUT_OFFSET(IsItSlopFallbackReport, retry_in_ms, 32);
LAYOUT_OFFSET(IsItSlopFallbackReport, last_error, 40);
LAYOUT_SIZE(IsItSlopChunk, 24);
LAYOUT_OFFSET(IsItSlopChunk, start, 0);
LAYOUT_OFFSET(IsItSlopChunk, end, 8);
LAYOUT_OFFSET(IsItSlopChunk, ai_probability, 16);
LAYOUT_OFFSET(IsItSlopChunk, human_probability, 20);
LAYOUT_SIZE(IsItSlopSpan, 40);
LAYOUT_OFFSET(IsItSlopSpan, start, 0);
LAYOUT_OFFSET(IsItSlopSpan, end, 8);
LAYOUT_OFFSET(IsItSlopSpan, label, 16);
LAYOUT_OFFSET(IsItSlopSpan, tokens, 24);
LAYOUT_OFFSET(IsItSlopSpan, ai_probability, 32);
LAYOUT_SIZE(IsItSlopSentenceScore, 32);
LAYOUT_OFFSET(IsItSlopSentenceScore, start, 0);
LAYOUT_OFFSET(IsItSlopSentenceScore, end, 8);
LAYOUT_OFFSET(IsItSlopSentenceScore, tokens, 16);
LAYOUT_OFFSET(IsItSlopSentenceScore, ai_probability, 24);
LAYOUT_SIZE(IsItSlopTruncation, 24);
LAYOUT_OFFSET(IsItSlopTruncation, tokens_read, 0);
LAYOUT_OFFSET(IsItSlopTruncation, chars_read, 8);
LAYOUT_OFFSET(IsItSlopTruncation, chars_total, 16);
LAYOUT_SIZE(IsItSlopAnalysis, 184);
LAYOUT_OFFSET(IsItSlopAnalysis, ai_probability, 0);
LAYOUT_OFFSET(IsItSlopAnalysis, human_probability, 4);
LAYOUT_OFFSET(IsItSlopAnalysis, structure_ai_probability, 8);
LAYOUT_OFFSET(IsItSlopAnalysis, word_choice_ai_probability, 12);
LAYOUT_OFFSET(IsItSlopAnalysis, branch_gap, 16);
LAYOUT_OFFSET(IsItSlopAnalysis, classification, 20);
LAYOUT_OFFSET(IsItSlopAnalysis, basis, 24);
LAYOUT_OFFSET(IsItSlopAnalysis, strength, 28);
LAYOUT_OFFSET(IsItSlopAnalysis, chunk_count, 32);
LAYOUT_OFFSET(IsItSlopAnalysis, has_chunk_dispersion, 40);
LAYOUT_OFFSET(IsItSlopAnalysis, chunk_dispersion, 44);
LAYOUT_OFFSET(IsItSlopAnalysis, token_count, 48);
LAYOUT_OFFSET(IsItSlopAnalysis, ai_share, 56);
LAYOUT_OFFSET(IsItSlopAnalysis, ai_assisted_share, 60);
LAYOUT_OFFSET(IsItSlopAnalysis, human_share, 64);
LAYOUT_OFFSET(IsItSlopAnalysis, raw_token_ai_mean, 68);
LAYOUT_OFFSET(IsItSlopAnalysis, is_short_text, 72);
LAYOUT_OFFSET(IsItSlopAnalysis, is_mixed_content, 73);
LAYOUT_OFFSET(IsItSlopAnalysis, is_truncated, 74);
LAYOUT_OFFSET(IsItSlopAnalysis, has_truncation, 75);
LAYOUT_OFFSET(IsItSlopAnalysis, truncation, 80);
LAYOUT_OFFSET(IsItSlopAnalysis, chunks, 104);
LAYOUT_OFFSET(IsItSlopAnalysis, chunks_len, 112);
LAYOUT_OFFSET(IsItSlopAnalysis, has_spans, 120);
LAYOUT_OFFSET(IsItSlopAnalysis, spans, 128);
LAYOUT_OFFSET(IsItSlopAnalysis, spans_len, 136);
LAYOUT_OFFSET(IsItSlopAnalysis, top_ai_sentences, 144);
LAYOUT_OFFSET(IsItSlopAnalysis, top_ai_sentences_len, 152);
LAYOUT_OFFSET(IsItSlopAnalysis, has_threshold, 160);
LAYOUT_OFFSET(IsItSlopAnalysis, threshold, 164);
LAYOUT_OFFSET(IsItSlopAnalysis, token_probabilities, 168);
LAYOUT_OFFSET(IsItSlopAnalysis, token_probabilities_len, 176);
LAYOUT_SIZE(IsItSlopAnalysisBatch, 16);
LAYOUT_OFFSET(IsItSlopAnalysisBatch, items, 0);
LAYOUT_OFFSET(IsItSlopAnalysisBatch, len, 8);
#endif

static void test_constants(void) {
  const char *ver = is_it_slop_model_version();
  assert(ver != NULL && strlen(ver) >= 3);
  const char *version = is_it_slop_version();
  assert(version != NULL && strlen(version) >= 5);
  float hu = is_it_slop_doc_human_threshold();
  float ai = is_it_slop_doc_ai_threshold();
  assert(hu > 0.0f && hu < ai && ai < 1.0f);
  assert(is_it_slop_short_text_warning_tokens() == 64);
  assert(is_it_slop_min_judged_tokens() == 16);
  assert(is_it_slop_mixed_min_share() > 0.0f &&
         is_it_slop_mixed_min_share() < 0.5f);
  assert(is_it_slop_branch_split_gap() > 0.0f &&
         is_it_slop_branch_split_gap() < 0.5f);
  assert(is_it_slop_warm_up(NULL) == IS_IT_SLOP_OK);
}

static void test_backends(void) {
  size_t count = is_it_slop_available_backends(NULL, 0);
  assert(count >= 1);
  IsItSlopBackend available[8];
  assert(is_it_slop_available_backends(available, 8) == count);
  bool has_flex = false;
  for (size_t i = 0; i < count; ++i) {
    if (available[i] == IS_IT_SLOP_BACKEND_FLEX) {
      has_flex = true;
    }
  }
  assert(has_flex);

  IsItSlopOptions opts = is_it_slop_options_default();
  assert(opts.struct_size == sizeof(IsItSlopOptions));
  assert(opts.backend == IS_IT_SLOP_BACKEND_FROM_ENV);
  assert(opts.cpu_fallback == IS_IT_SLOP_CPU_FALLBACK_FROM_ENV);
  opts.backend = IS_IT_SLOP_BACKEND_FLEX;
  IsItSlopAnalysis *a = NULL;
  assert(is_it_slop_analyze("hello", 5, &opts, &a) == IS_IT_SLOP_OK);
  is_it_slop_analysis_free(a);

  // An out-of-range value is what this checks.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  opts.backend = (IsItSlopBackend)99;
  assert(is_it_slop_analyze("hello", 5, &opts, &a) ==
         IS_IT_SLOP_ERR_INVALID_BACKEND);

  const IsItSlopBackend all[] = {
      IS_IT_SLOP_BACKEND_FLEX, IS_IT_SLOP_BACKEND_CUDA,
      IS_IT_SLOP_BACKEND_ROCM, IS_IT_SLOP_BACKEND_METAL,
      IS_IT_SLOP_BACKEND_WGPU, IS_IT_SLOP_BACKEND_VULKAN,
  };
  for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
    bool listed = false;
    for (size_t j = 0; j < count; ++j) {
      if (available[j] == all[i]) {
        listed = true;
      }
    }
    if (!listed) {
      opts.backend = all[i];
      assert(is_it_slop_analyze("hello", 5, &opts, &a) ==
             IS_IT_SLOP_ERR_BACKEND_UNAVAILABLE);
    }
  }
  assert(strcmp(is_it_slop_status_message(IS_IT_SLOP_ERR_INVALID_BACKEND),
                "invalid backend") == 0);
  assert(strcmp(is_it_slop_status_message(IS_IT_SLOP_ERR_BACKEND_UNAVAILABLE),
                "backend unavailable") == 0);
  assert(strcmp(is_it_slop_status_message(IS_IT_SLOP_ERR_INVALID_CPU_FALLBACK),
                "invalid cpu_fallback") == 0);
  assert(strcmp(is_it_slop_status_message(IS_IT_SLOP_ERR_INVALID_ENV),
                "invalid IS_IT_SLOP_* environment variable") == 0);
  assert(strcmp(is_it_slop_status_message(99), "unknown status") == 0);

  opts.backend = IS_IT_SLOP_BACKEND_FLEX;
  opts.cpu_fallback = IS_IT_SLOP_CPU_FALLBACK_DISABLED;
  assert(is_it_slop_analyze("hello", 5, &opts, &a) == IS_IT_SLOP_OK);
  is_it_slop_analysis_free(a);
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  opts.cpu_fallback = (IsItSlopCpuFallback)99;
  assert(is_it_slop_analyze("hello", 5, &opts, &a) ==
         IS_IT_SLOP_ERR_INVALID_CPU_FALLBACK);
  opts.cpu_fallback = IS_IT_SLOP_CPU_FALLBACK_ENABLED;

  /* A zeroed struct has no struct_size. */
  IsItSlopOptions zeroed;
  memset(&zeroed, 0, sizeof(zeroed));
  assert(is_it_slop_analyze("hello", 5, &zeroed, &a) ==
         IS_IT_SLOP_ERR_INVALID_OPTIONS);

  IsItSlopOptions flex = is_it_slop_options_default();
  flex.backend = IS_IT_SLOP_BACKEND_FLEX;
  IsItSlopBackendInfo info;
  assert(is_it_slop_backend_info(&flex, &info) == IS_IT_SLOP_OK);
  assert(info.backend == IS_IT_SLOP_BACKEND_FLEX);
  assert(strcmp(info.device, "flex") == 0);
  IsItSlopFallbackReport report;
  bool has_report = true;
  assert(is_it_slop_fallback_report(&flex, &report, &has_report) ==
         IS_IT_SLOP_OK);
  assert(!has_report);
  assert(is_it_slop_warm_up(&flex) == IS_IT_SLOP_OK);
}

static void test_single_and_options(void) {
  const char *text =
      "Four score and seven years ago our fathers brought forth on this "
      "continent, "
      "a new nation, conceived in Liberty, and dedicated to the proposition "
      "that all men "
      "are created equal. Now we are engaged in a great civil war, testing "
      "whether that "
      "nation, or any nation so conceived and so dedicated, can long endure.";
  size_t len = strlen(text);

  IsItSlopOptions opts = is_it_slop_options_default();
  opts.spans = true;
  opts.top_sentences = 2;

  IsItSlopAnalysis *a = NULL;
  assert(is_it_slop_analyze(text, len, &opts, &a) == IS_IT_SLOP_OK);
  assert(a != NULL);
  assert(fabsf(a->ai_probability + a->human_probability - 1.0f) < 1e-5f);
  assert(a->classification == IS_IT_SLOP_CLASS_HUMAN);
  assert(a->basis == IS_IT_SLOP_BASIS_SCORE);
  assert(fabsf(a->branch_gap - fabsf(a->structure_ai_probability -
                                     a->word_choice_ai_probability)) < 1e-5f);
  assert(fabsf(a->ai_share + a->ai_assisted_share + a->human_share - 1.0f) <
         1e-5f);
  assert(a->chunks_len == a->chunk_count && a->chunks_len == 1);
  assert(a->chunks[0].start == 0 && a->chunks[0].end == len);
  assert(fabsf(a->chunks[0].ai_probability + a->chunks[0].human_probability -
               1.0f) < 1e-5f);
  assert(a->has_spans && a->spans_len >= 1);
  assert(a->top_ai_sentences_len >= 1 && a->top_ai_sentences_len <= 2);
  for (size_t i = 0; i < a->top_ai_sentences_len; ++i) {
    assert(a->top_ai_sentences[i].start < a->top_ai_sentences[i].end);
    assert(a->top_ai_sentences[i].end <= len);
  }

  IsItSlopClassification cls = IS_IT_SLOP_CLASS_UNCERTAIN;
  assert(is_it_slop_classify(text, len, NULL, &cls) == IS_IT_SLOP_OK);
  assert(cls == a->classification);

  /* Custom threshold */
  opts.has_threshold = true;
  opts.threshold = 0.0f;
  IsItSlopAnalysis *forced = NULL;
  assert(is_it_slop_analyze(text, len, &opts, &forced) == IS_IT_SLOP_OK);
  assert(forced->classification == IS_IT_SLOP_CLASS_AI);
  assert(forced->basis == IS_IT_SLOP_BASIS_THRESHOLD);
  assert(forced->has_threshold && forced->threshold == 0.0f);
  assert(!a->has_threshold && isnan(a->threshold));

  /* Reclassify without rerunning, against analyses made at that threshold */
  const float thresholds[3] = {0.0f, a->ai_probability, 1.0f};
  for (size_t i = 0; i < 3; ++i) {
    opts.threshold = thresholds[i];
    IsItSlopAnalysis *at = NULL;
    assert(is_it_slop_analyze(text, len, &opts, &at) == IS_IT_SLOP_OK);
    IsItSlopClassification reclass = IS_IT_SLOP_CLASS_UNCERTAIN;
    bool is_ai = false;
    assert(is_it_slop_classification_at(a, thresholds[i], &reclass) ==
           IS_IT_SLOP_OK);
    assert(is_it_slop_is_ai_at(a, thresholds[i], &is_ai) == IS_IT_SLOP_OK);
    assert(reclass == at->classification);
    assert(is_ai == (at->classification == IS_IT_SLOP_CLASS_AI));
    is_it_slop_analysis_free(at);
  }
  assert(is_it_slop_classification_at(a, 1.5f, &cls) ==
         IS_IT_SLOP_ERR_INVALID_THRESHOLD);
  assert(is_it_slop_is_ai_at(NULL, 0.5f, &(bool){false}) ==
         IS_IT_SLOP_ERR_NULL_POINTER);

  /* Token probabilities */
  assert(a->token_probabilities_len == a->token_count && a->token_count > 0);
  for (size_t i = 0; i < a->token_probabilities_len; ++i) {
    assert(a->token_probabilities[i] >= 0.0f &&
           a->token_probabilities[i] <= 1.0f);
  }

  /* Scheduling options keep results */
  IsItSlopOptions tuned = is_it_slop_options_default();
  tuned.has_docs_per_forward = true;
  tuned.docs_per_forward = 2;
  tuned.has_concurrent = true;
  tuned.concurrent = true;
  IsItSlopAnalysis *same = NULL;
  assert(is_it_slop_analyze(text, len, &tuned, &same) == IS_IT_SLOP_OK);
  assert(fabsf(same->ai_probability - a->ai_probability) < 1e-6f);
  assert(same->classification == a->classification);
  is_it_slop_analysis_free(same);

  is_it_slop_analysis_free(forced);
  is_it_slop_analysis_free(a);
  is_it_slop_analysis_free(NULL);
}

static void test_too_short_to_judge(void) {
  const char *text = "See you at 3pm.";
  size_t len = strlen(text);
  IsItSlopOptions opts = is_it_slop_options_default();

  IsItSlopAnalysis *a = NULL;
  assert(is_it_slop_analyze(text, len, &opts, &a) == IS_IT_SLOP_OK);
  assert(a->token_count < is_it_slop_min_judged_tokens());
  assert(a->classification == IS_IT_SLOP_CLASS_UNCERTAIN);
  assert(a->basis == IS_IT_SLOP_BASIS_TOO_SHORT);
  assert(a->strength == IS_IT_SLOP_STRENGTH_CLOSE);
  assert(a->ai_probability > 0.0f && a->ai_probability < 1.0f);
  is_it_slop_analysis_free(a);

  opts.has_threshold = true;
  opts.threshold = 0.0f;
  IsItSlopAnalysis *forced = NULL;
  assert(is_it_slop_analyze(text, len, &opts, &forced) == IS_IT_SLOP_OK);
  assert(forced->classification == IS_IT_SLOP_CLASS_AI);
  assert(forced->basis == IS_IT_SLOP_BASIS_THRESHOLD);
  assert(forced->is_short_text);
  is_it_slop_analysis_free(forced);
}

static void test_truncation(void) {
  const char *text = "A short text with nothing cut off.";
  IsItSlopAnalysis *a = NULL;
  assert(is_it_slop_analyze(text, strlen(text), NULL, &a) == IS_IT_SLOP_OK);
  assert(!a->is_truncated && !a->has_truncation);
  assert(a->truncation.tokens_read == 0 && a->truncation.chars_total == 0);
  is_it_slop_analysis_free(a);

  /* Far past the 256-chunk cap. */
  const char *sentence = "The quick brown fox jumps over the lazy dog. ";
  const size_t sentence_len = strlen(sentence);
  const size_t long_len = sentence_len * 10000;
  char *long_text = malloc(long_len);
  assert(long_text != NULL);
  for (size_t i = 0; i < long_len; ++i) {
    long_text[i] = sentence[i % sentence_len];
  }
  assert(is_it_slop_analyze(long_text, long_len, NULL, &a) == IS_IT_SLOP_OK);
  assert(a->is_truncated && a->has_truncation);
  assert(a->truncation.tokens_read == a->token_count);
  assert(a->truncation.chars_read > 0);
  assert(a->truncation.chars_read < a->truncation.chars_total);
  assert(a->truncation.chars_total == long_len); /* ASCII: scalars == bytes */
  is_it_slop_analysis_free(a);
  free(long_text);
}

static void test_batch_and_errors(void) {
  const char *texts[3] = {"Hello world.", "   ",
                          "Another sample sentence with UTF-8 café 🚀."};
  const size_t lens[3] = {strlen(texts[0]), strlen(texts[1]), strlen(texts[2])};

  IsItSlopAnalysisBatch *batch = NULL;
  assert(is_it_slop_analyze_batch(texts, lens, 3, NULL, &batch) ==
         IS_IT_SLOP_ERR_EMPTY_INPUT);
  assert(batch == NULL);

  assert(is_it_slop_analyze_each(texts, lens, 3, NULL, &batch) ==
         IS_IT_SLOP_OK);
  assert(batch != NULL && batch->len == 3);
  assert(batch->items[0] != NULL);
  assert(batch->items[1] == NULL);
  assert(batch->items[2] != NULL);
  assert(batch->items[2]->chunks[0].end == lens[2]);
  is_it_slop_analysis_batch_free(batch);
  is_it_slop_analysis_batch_free(NULL);

  /* Error codes */
  IsItSlopAnalysis *out = NULL;
  assert(is_it_slop_analyze(NULL, 0, NULL, &out) ==
         IS_IT_SLOP_ERR_NULL_POINTER);
  assert(is_it_slop_analyze("hi", 2, NULL, NULL) ==
         IS_IT_SLOP_ERR_NULL_POINTER);
  assert(is_it_slop_analyze("   ", 3, NULL, &out) ==
         IS_IT_SLOP_ERR_EMPTY_INPUT);
  const char bad_utf8[2] = {(char)0xFF, (char)0xFE};
  assert(is_it_slop_analyze(bad_utf8, 2, NULL, &out) ==
         IS_IT_SLOP_ERR_INVALID_UTF8);

  IsItSlopOptions bad_opts = is_it_slop_options_default();
  bad_opts.has_threshold = true;
  bad_opts.threshold = 1.5f;
  assert(is_it_slop_analyze("hello", 5, &bad_opts, &out) ==
         IS_IT_SLOP_ERR_INVALID_THRESHOLD);

  IsItSlopOptions zero_docs = is_it_slop_options_default();
  zero_docs.has_docs_per_forward = true;
  zero_docs.docs_per_forward = 0;
  assert(is_it_slop_analyze("hello", 5, &zero_docs, &out) ==
         IS_IT_SLOP_ERR_INVALID_DOCS_PER_FORWARD);
  assert(is_it_slop_analyze_batch(texts, lens, 3, &zero_docs, &batch) ==
         IS_IT_SLOP_ERR_INVALID_DOCS_PER_FORWARD);
}

int main(void) {
  test_constants();
  test_backends();
  test_single_and_options();
  test_too_short_to_judge();
  test_truncation();
  test_batch_and_errors();
  printf("All C API tests passed!\n");
  return 0;
}
