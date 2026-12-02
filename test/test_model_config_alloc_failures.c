#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "fail_allocation.h"
#include "../src/models/registry.c"

static void *failing_cjson_malloc(size_t size) {
  (void)size;
  return NULL;
}

int main(void) {
  const char *json = "{\"layers\":2,\"lr\":0.25,\"name\":\"demo\"}";

  /* Normal construction and accessors succeed. */
  fail_allocation_at(-1);
  PolyModelConfig *cfg = poly_model_config_new();
  assert(cfg != NULL);
  poly_model_config_set_int(cfg, "layers", 3);
  poly_model_config_set_float(cfg, "lr", 0.5f);
  assert(poly_model_config_get_int(cfg, "layers", 0) == 3);
  assert(poly_model_config_get_float(cfg, "lr", 0.0f) == 0.5f);
  poly_model_config_free(cfg);

  cfg = poly_model_config_from_json(json, (int)strlen(json));
  assert(cfg != NULL);
  assert(poly_model_config_get_int(cfg, "layers", 0) == 2);
  assert(poly_model_config_get_float(cfg, "lr", 0.0f) == 0.25f);
  assert(strcmp(poly_model_config_get_string(cfg, "name", ""), "demo") == 0);
  poly_model_config_free(cfg);

  /* calloc failure in poly_model_config_new returns NULL without crashing. */
  fail_allocation_at(0);
  assert(poly_model_config_new() == NULL);
  assert(allocation_count == 1);

  /* cJSON_CreateObject failure frees cfg and returns NULL cleanly. */
  fail_allocation_at(-1);
  cJSON_Hooks hooks = {.malloc_fn = failing_cjson_malloc, .free_fn = free};
  cJSON_InitHooks(&hooks);
  assert(poly_model_config_new() == NULL);
  cJSON_InitHooks(NULL);

  /* calloc failure in poly_model_config_from_json frees parsed cJSON root. */
  fail_allocation_at(0);
  assert(poly_model_config_from_json(json, (int)strlen(json)) == NULL);
  assert(allocation_count == 1);

  /* Retry succeeds after injected failures. */
  fail_allocation_at(-1);
  cfg = poly_model_config_from_json(json, (int)strlen(json));
  assert(cfg != NULL);
  assert(poly_model_config_get_int(cfg, "layers", 0) == 2);
  poly_model_config_free(cfg);

  printf("ModelConfig: allocation failures and ownership cleanup passed\n");
  return 0;
}
