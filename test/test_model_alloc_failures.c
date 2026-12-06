#include <assert.h>
#include <stdio.h>
#include "fail_allocation.h"
#include "../src/model.c"

int main(void) {
  int count = 0;
  for (int fail = -1; fail < count; fail++) {
    fail_allocation_at(-1);
    PolyCtx *ctx = poly_ctx_new();
    PolyModel *m = poly_model_new(ctx, NULL);
    assert(ctx && m);
    int64_t shape[] = {1};
    PolyTensor *x = poly_model_input(m, "x", POLY_FLOAT32, shape, 1);
    assert(x && poly_model_output(m, "y", x) == POLY_STATUS_OK);
    const char *inputs[] = {"x"}, *outputs[] = {"y"};
    PolyEntrypointOptions opts = {.objective = "y"};
    fail_allocation_at(fail);
    int rc = poly_model_entrypoint(m, "forward", inputs, 1, outputs, 1, &opts);
    if (fail == -1) {
      assert(rc == POLY_STATUS_OK);
      count = allocation_count;
    } else {
      assert(rc == POLY_STATUS_NOMEM);
      PolyDiagnostic d;
      assert(poly_model_error_copy(m, &d, sizeof(d)) == 1);
      assert(!strcmp(d.code, "OUT_OF_MEMORY"));
      assert(!strcmp(d.operation, "poly_model_entrypoint"));
      assert(m->build->n_entrypoints == 0);
      fail_allocation_at(-1);
      assert(poly_model_entrypoint(m, "forward", inputs, 1, outputs, 1, &opts) == POLY_STATUS_OK);
      assert(poly_model_error_copy(m, &d, sizeof(d)) == 0);
    }
    fail_allocation_at(-1);
    poly_model_free(m);
    poly_ctx_destroy(ctx);
  }
  printf("Model entrypoint: %d allocation failures, cleanup and retries passed\n", count);
  return 0;
}
