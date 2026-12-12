#include "is_it_slop.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void test_constants(void) {
  const char *ver = is_it_slop_model_version();
  assert(ver != NULL && strlen(ver) >= 3);
  float hu = is_it_slop_doc_human_threshold();
  float ai = is_it_slop_doc_ai_threshold();
  assert(hu > 0.0f && hu < ai && ai < 1.0f);
  assert(is_it_slop_short_text_warning_tokens() == 64);
  assert(is_it_slop_mixed_min_share() > 0.0f &&
         is_it_slop_mixed_min_share() < 0.5f);
  assert(is_it_slop_branch_split_gap() > 0.0f &&
         is_it_slop_branch_split_gap() < 0.5f);
  assert(is_it_slop_warm_up() == IS_IT_SLOP_OK);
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
  assert(fabsf(a->branch_disagreement -
               fabsf(a->syntactic_ai_probability - a->lexical_ai_probability)) <
         1e-5f);
  assert(fabsf(a->ai_share + a->ai_assisted_share + a->human_share - 1.0f) <
         1e-5f);
  assert(a->chunks_len == a->num_chunks && a->chunks_len == 1);
  assert(a->chunks[0].start == 0 && a->chunks[0].end == len);
  assert(fabsf(a->chunks[0].ai_probability + a->chunks[0].human_probability -
               1.0f) < 1e-5f);
  assert(a->has_hotspots && a->hotspots_len >= 1);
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

  is_it_slop_analysis_free(forced);
  is_it_slop_analysis_free(a);
  is_it_slop_analysis_free(NULL);
}

static void test_batch_and_errors(void) {
  const char *texts[3] = {"Hello world.", "   ",
                          "Another sample sentence with UTF-8 café 🚀."};
  size_t lens[3] = {strlen(texts[0]), strlen(texts[1]), strlen(texts[2])};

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
}

int main(void) {
  test_constants();
  test_single_and_options();
  test_batch_and_errors();
  printf("All C API tests passed!\n");
  return 0;
}
