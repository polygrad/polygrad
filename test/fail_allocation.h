#ifndef POLY_TEST_FAIL_ALLOCATION_H
#define POLY_TEST_FAIL_ALLOCATION_H

#include <stdlib.h>
#include <string.h>

/* Include before the owner in a standalone test executable. Calls in other
 * translation units, including graph construction, use the normal allocator.
 * A negative index counts allocations on the success path. */
static int allocation_count;
static int failure_index = -1;

static void fail_allocation_at(int index) {
  allocation_count = 0;
  failure_index = index;
}

static inline void *test_malloc(size_t size) {
  return allocation_count++ == failure_index ? NULL : malloc(size);
}

static inline void *test_calloc(size_t count, size_t size) {
  return allocation_count++ == failure_index ? NULL : calloc(count, size);
}

static inline void *test_realloc(void *ptr, size_t size) {
  return allocation_count++ == failure_index ? NULL : realloc(ptr, size);
}

static inline char *test_strdup(const char *str) {
  return allocation_count++ == failure_index ? NULL : strdup(str);
}

#define malloc test_malloc
#define calloc test_calloc
#define realloc test_realloc
#define strdup test_strdup

#endif
