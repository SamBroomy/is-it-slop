#ifndef IS_IT_SLOP_H
#define IS_IT_SLOP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum IsItSlopStatus {
  IS_IT_SLOP_OK = 0,
  IS_IT_SLOP_ERR_NULL_POINTER = 1,
  IS_IT_SLOP_ERR_INVALID_UTF8 = 2,
  IS_IT_SLOP_ERR_EMPTY_INPUT = 3,
  IS_IT_SLOP_ERR_INVALID_THRESHOLD = 4,
  /* A bug inside the library; the call stopped without unwinding into C */
  IS_IT_SLOP_ERR_PANIC = 5,
  /* An error newer than this header */
  IS_IT_SLOP_ERR_UNKNOWN = 6,
  IS_IT_SLOP_ERR_INVALID_DOCS_PER_FORWARD = 7,
  IS_IT_SLOP_ERR_INVALID_BACKEND = 8,
  IS_IT_SLOP_ERR_BACKEND_UNAVAILABLE = 9,
  IS_IT_SLOP_ERR_INVALID_CPU_FALLBACK = 10,
  /* `struct_size` is too small; start from is_it_slop_options_default() */
  IS_IT_SLOP_ERR_INVALID_OPTIONS = 12,
  /* The accelerator failed to initialise, or failed with no Flex fallback */
  IS_IT_SLOP_ERR_DEVICE = 13,
  /* An IS_IT_SLOP_* variable read for a FROM_ENV option has an unknown value */
  IS_IT_SLOP_ERR_INVALID_ENV = 14
} IsItSlopStatus;

/* Each FROM_ENV value reads its IS_IT_SLOP_* environment variable, else the
 * library default. is_it_slop_options_default() uses them. */
typedef enum IsItSlopBackend {
  IS_IT_SLOP_BACKEND_FROM_ENV = -1,
  IS_IT_SLOP_BACKEND_AUTO = 0,
  IS_IT_SLOP_BACKEND_FLEX = 1,
  IS_IT_SLOP_BACKEND_CUDA = 2,
  IS_IT_SLOP_BACKEND_ROCM = 3,
  IS_IT_SLOP_BACKEND_METAL = 4,
  IS_IT_SLOP_BACKEND_WGPU = 5,
  IS_IT_SLOP_BACKEND_VULKAN = 6
} IsItSlopBackend;

typedef enum IsItSlopCpuFallback {
  IS_IT_SLOP_CPU_FALLBACK_FROM_ENV = -1,
  IS_IT_SLOP_CPU_FALLBACK_ENABLED = 0,
  IS_IT_SLOP_CPU_FALLBACK_DISABLED = 1
} IsItSlopCpuFallback;

typedef enum IsItSlopClassification {
  IS_IT_SLOP_CLASS_HUMAN = 0,
  IS_IT_SLOP_CLASS_AI = 1,
  IS_IT_SLOP_CLASS_MIXED = 2,
  IS_IT_SLOP_CLASS_UNCERTAIN = 3
} IsItSlopClassification;

typedef enum IsItSlopBasis {
  IS_IT_SLOP_BASIS_SCORE = 0,
  IS_IT_SLOP_BASIS_SPANS = 1,
  IS_IT_SLOP_BASIS_CONTRADICTION = 2,
  IS_IT_SLOP_BASIS_THRESHOLD = 3,
  /* Under is_it_slop_min_judged_tokens() tokens; always UNCERTAIN. */
  IS_IT_SLOP_BASIS_TOO_SHORT = 4
} IsItSlopBasis;

typedef enum IsItSlopStrength {
  IS_IT_SLOP_STRENGTH_CLEAR = 0,
  IS_IT_SLOP_STRENGTH_CLOSE = 1
} IsItSlopStrength;

typedef enum IsItSlopVerdict {
  IS_IT_SLOP_VERDICT_HUMAN = 0,
  IS_IT_SLOP_VERDICT_AI_ASSISTED = 1,
  IS_IT_SLOP_VERDICT_AI = 2
} IsItSlopVerdict;

/* Start from is_it_slop_options_default(), which sets struct_size. */
typedef struct IsItSlopOptions {
  /* sizeof(IsItSlopOptions) as compiled; later fields keep their defaults */
  size_t struct_size;
  bool has_threshold;
  float threshold;
  /* Batch scheduling: changes speed, never results */
  bool has_docs_per_forward;
  size_t docs_per_forward; /* at least 1 */
  bool has_concurrent;
  bool concurrent;
  bool spans;
  size_t top_sentences;
  /* Inference backend; IS_IT_SLOP_BACKEND_AUTO picks the first available GPU,
   * else Flex. */
  IsItSlopBackend backend;
  /* Runtime accelerator failure fallback: enabled uses Flex with cooldown
   * retry, disabled returns IS_IT_SLOP_ERR_DEVICE instead. */
  IsItSlopCpuFallback cpu_fallback;
} IsItSlopOptions;

typedef struct IsItSlopBackendInfo {
  IsItSlopBackend backend; /* never IS_IT_SLOP_BACKEND_AUTO */
  char device[32];         /* NUL-terminated, e.g. "cuda:0" */
} IsItSlopBackendInfo;

typedef struct IsItSlopFallbackReport {
  IsItSlopBackend backend;
  uint64_t failures;
  uint64_t cpu_groups;
  uint32_t consecutive_failures; /* 0 means the accelerator recovered */
  bool has_retry_in;
  double retry_in_ms;
  char last_error[256]; /* NUL-terminated, truncated; empty if none */
} IsItSlopFallbackReport;

typedef struct IsItSlopChunk {
  size_t start;
  size_t end;
  float ai_probability;
  float human_probability;
} IsItSlopChunk;

typedef struct IsItSlopHotspot {
  size_t start;
  size_t end;
  IsItSlopVerdict verdict;
  size_t tokens;
  float ai_probability;
} IsItSlopHotspot;

typedef struct IsItSlopSentenceScore {
  size_t start;
  size_t end;
  size_t tokens;
  float ai_probability;
} IsItSlopSentenceScore;

/* How much of a too-long text the model read, always from its start. Counts
   are tokens and Unicode scalar values (not bytes). */
typedef struct IsItSlopTruncation {
  size_t tokens_read;
  size_t chars_read;
  size_t chars_total;
} IsItSlopTruncation;

typedef struct IsItSlopAnalysis {
  float ai_probability;
  float human_probability;
  float syntactic_ai_probability;
  float lexical_ai_probability;
  float branch_disagreement;
  IsItSlopClassification classification;
  IsItSlopBasis basis;
  IsItSlopStrength strength;
  size_t num_chunks;
  bool has_chunk_dispersion;
  float chunk_dispersion;
  size_t token_count;
  float ai_share;
  float ai_assisted_share;
  float human_share;
  float raw_token_ai_mean;
  bool is_short_text;
  bool is_mixed_content;
  bool is_truncated;
  /* has_truncation equals is_truncated; truncation is all zero without it. */
  bool has_truncation;
  IsItSlopTruncation truncation;
  const IsItSlopChunk *chunks;
  size_t chunks_len;
  bool has_hotspots;
  const IsItSlopHotspot *hotspots;
  size_t hotspots_len;
  const IsItSlopSentenceScore *top_ai_sentences;
  size_t top_ai_sentences_len;
  bool has_threshold;
  float threshold;
  const float *token_probabilities;
  size_t token_probabilities_len;
} IsItSlopAnalysis;

typedef struct IsItSlopAnalysisBatch {
  IsItSlopAnalysis *const *items;
  size_t len;
} IsItSlopAnalysisBatch;

/* Every function is safe to call from several threads at once. Returned
 * strings are static: do not free them. */

/* Constants and defaults */
IsItSlopOptions is_it_slop_options_default(void);
const char *is_it_slop_model_version(void);
/* Write up to `capacity` available backends into `out` and return the total
   count. Pass NULL/0 to query the count. Backends are returned in preference
   order. */
size_t is_it_slop_available_backends(IsItSlopBackend *out, size_t capacity);
float is_it_slop_doc_ai_threshold(void);
float is_it_slop_doc_human_threshold(void);
size_t is_it_slop_short_text_warning_tokens(void);
size_t is_it_slop_min_judged_tokens(void);
float is_it_slop_mixed_min_share(void);
float is_it_slop_branch_split_gap(void);
const char *is_it_slop_status_message(int status);

/* Model lifecycle. warm_up blocks until the accelerator `options` selects is
 * ready. */
IsItSlopStatus is_it_slop_warm_up(const IsItSlopOptions *options);

/* Backend diagnostics. fallback_report sets *has_report to false, leaving *out
 * untouched, when the selected device has not failed. */
IsItSlopStatus is_it_slop_backend_info(const IsItSlopOptions *options,
                                       IsItSlopBackendInfo *out);
IsItSlopStatus is_it_slop_fallback_report(const IsItSlopOptions *options,
                                          IsItSlopFallbackReport *out,
                                          bool *has_report);

/* Inference (byte offsets in Chunk / Hotspot / SentenceScore are UTF-8 offsets
 * into `text`) */
IsItSlopStatus is_it_slop_analyze(const char *text, size_t len,
                                  const IsItSlopOptions *options,
                                  IsItSlopAnalysis **out);

IsItSlopStatus is_it_slop_classify(const char *text, size_t len,
                                   const IsItSlopOptions *options,
                                   IsItSlopClassification *out);

IsItSlopStatus is_it_slop_analyze_batch(const char *const *texts,
                                        const size_t *lens, size_t count,
                                        const IsItSlopOptions *options,
                                        IsItSlopAnalysisBatch **out);

IsItSlopStatus is_it_slop_analyze_each(const char *const *texts,
                                       const size_t *lens, size_t count,
                                       const IsItSlopOptions *options,
                                       IsItSlopAnalysisBatch **out);

/* Reclassify an analysis at another threshold without running the model */
IsItSlopStatus is_it_slop_classification_at(const IsItSlopAnalysis *analysis,
                                            float threshold,
                                            IsItSlopClassification *out);

IsItSlopStatus is_it_slop_is_ai_at(const IsItSlopAnalysis *analysis,
                                   float threshold, bool *out);

/* Memory management (safe to pass NULL). Free a batch only as a whole, never
 * its items one by one. On error, `*out` is left NULL. */
void is_it_slop_analysis_free(IsItSlopAnalysis *analysis);
void is_it_slop_analysis_batch_free(IsItSlopAnalysisBatch *batch);

#ifdef __cplusplus
}
#endif

#endif /* IS_IT_SLOP_H */
