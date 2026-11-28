#ifndef POLY_TEST_JSON_ALLOC_H
#define POLY_TEST_JSON_ALLOC_H
#include "../vendor/cjson/cJSON.h"
#include <stdlib.h>

/* Tests are serialized. Fail exactly one cJSON allocation, then restore the
 * process-wide hooks before assertions, decoding controls or other tests. */
static int json_alloc_calls, json_alloc_fail_at;
static void *json_test_malloc(size_t size) {
  if (++json_alloc_calls == json_alloc_fail_at) return NULL;
  return malloc(size);
}
static void json_alloc_begin(int fail_at) {
  json_alloc_calls = 0;
  json_alloc_fail_at = fail_at;
  cJSON_Hooks hooks = {.malloc_fn = json_test_malloc, .free_fn = free};
  cJSON_InitHooks(&hooks);
}
static int json_alloc_end(void) {
  int calls = json_alloc_calls;
  cJSON_InitHooks(NULL);
  return calls;
}
#endif
