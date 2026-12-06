#include "../src/error.h"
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
  /* Nested failures and later successful callbacks must preserve the parent's
   * cause even when no storage can be allocated for a second error record. */
  PolyErrorScope child;
  poly_error_begin(ctx, &child, "nested failure");
  poly_error_set(ctx, "CHILD", "test", "independent child failure");
  poly_error_end(ctx, &child, -1);
  assert(poly_ctx_error_copy(ctx, &d, sizeof(d)) == 1);
  assert(strcmp(d.code, "CHILD") == 0);
  poly_error_begin(ctx, &child, "nested success");
  poly_error_end(ctx, &child, 0);
  assert(poly_ctx_error_copy(ctx, &d, sizeof(d)) == 0);
  poly_error_end(ctx, &scope, -1);
  assert(poly_ctx_error_copy(ctx, &d, sizeof(d)) == 1);
  assert(strcmp(d.code, "OUT_OF_MEMORY") == 0);
  assert(strcmp(d.operation, "allocation-free report") == 0);
  assert(allocation_count == 0);
  fail_allocation_at(-1);
  poly_ctx_destroy(ctx);
  puts("diagnostics: bootstrap OOM and allocation-free report/copy passed");
  return 0;
}
