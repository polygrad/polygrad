/* Private, bounded compiler queries. No graph from this scope may be published. */
#ifndef POLY_COMPILER_QUERY_H
#define POLY_COMPILER_QUERY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct PolyCompilerQuery {
  size_t nodes_left;
  size_t steps_left;
  bool failed;
  /* Borrowed only inside the scratch context. Track the exact axis through
   * rangeification so an unrelated collapse cannot certify this reduction. */
  struct PolyUOp *target, *range;
  size_t single_hit_collapses;
  struct PolyUPatThreadOwned *patterns;
  struct PolyPatternMatcher **cache_slots[64];
  size_t n_cache_slots;
} PolyCompilerQuery;

/* Allocation helpers consult this only on failure. The query owns a fresh
 * context and runs no runtime callbacks; callers restore the previous scope
 * after destroying that context. Ordinary allocation policy is unchanged. */
extern _Thread_local PolyCompilerQuery *poly_active_compiler_query;

static inline bool poly_compiler_query_fail(void) {
  if (!poly_active_compiler_query) return false;
  poly_active_compiler_query->failed = true;
  return true;
}

static inline void *poly_compiler_malloc(size_t size) {
  void *p = malloc(size);
  if (!p && size) poly_compiler_query_fail();
  return p;
}

static inline void *poly_compiler_calloc(size_t count, size_t size) {
  void *p = calloc(count, size);
  if (!p && count && size) poly_compiler_query_fail();
  return p;
}

static inline void *poly_compiler_realloc(void *old, size_t size) {
  void *p = realloc(old, size);
  if (!p && size) poly_compiler_query_fail();
  return p;
}

static inline char *poly_compiler_strdup(const char *text) {
  /* This header is also used by strict C11 Wasm units without POSIX declarations. */
  size_t size = strlen(text) + 1;
  char *p = poly_compiler_malloc(size);
  if (p) memcpy(p, text, size);
  return p;
}

static inline bool poly_compiler_query_step(PolyCompilerQuery *q) {
  if (!q) return true;
  if (q->failed || !q->steps_left) {
    q->failed = true;
    return false;
  }
  q->steps_left--;
  return true;
}

#endif
