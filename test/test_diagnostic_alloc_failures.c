#include <assert.h>
#include <stdio.h>
#include "fail_allocation.h"
#include "../src/diagnostic.c"
#include "../src/ctx.c"

int main(void) {
  PolyDiagnostic d;
  /* The first context allocation is recoverable. Other owners' existing
   * fatal OOM policies are outside this diagnostic-transport contract. */
  fail_allocation_at(0);
  assert(poly_ctx_new_checked(&d, sizeof(d)) == NULL);
  assert(allocation_count == 1);
  assert(d.severity == 2 && d.outcome == 1);
  assert(strcmp(d.code, "OUT_OF_MEMORY") == 0);
  fail_allocation_at(-1);
  PolyCtx *ctx = poly_ctx_new_checked(&d, sizeof(d));
  assert(ctx && d.severity == 0);
  PolyErrorScope scope;
  fail_allocation_at(0);
  poly_error_begin(ctx, &scope, "allocation-free report");
  poly_error_set(ctx, "OUT_OF_MEMORY", "test", "allocation failed");
  poly_error_end(ctx, &scope, -1);
  assert(poly_ctx_error_copy(ctx, &d, sizeof(d)) == 1);
  assert(allocation_count == 0);
  fail_allocation_at(-1);
  poly_ctx_destroy(ctx);
  puts("diagnostics: bootstrap OOM and allocation-free report/copy passed");
  return 0;
}
