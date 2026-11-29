#include <assert.h>
#include <stdio.h>
#include "fail_allocation.h"
#include "../src/ir.c"

int main(void) {
  PolyCtx *ctx = poly_ctx_new();
  assert(ctx);
  /* Distinct entrypoint names force both string-table and byte-buffer growth. */
  enum { ENTRY_COUNT = 160 };
  PolyIrEntrypoint entries[ENTRY_COUNT] = {0};
  char names[ENTRY_COUNT][32];
  for (int i = 0; i < ENTRY_COUNT; i++) {
    snprintf(names[i], sizeof(names[i]), "entry_%03d", i);
    PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(i));
    entries[i].name = names[i];
    entries[i].sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, value, poly_arg_none());
  }
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = entries, .n_entrypoints = ENTRY_COUNT};
  fail_allocation_at(-1);
  int expected_len = 0;
  uint8_t *expected = poly_ir_export(&spec, &expected_len);
  int count = allocation_count;
  assert(expected && expected_len > 4096 && count > 0);

  for (int i = 0; i < count; i++) {
    fail_allocation_at(i);
    int len = -1;
    uint8_t *result = poly_ir_export(&spec, &len);
    assert(allocation_count > i && result == NULL && len == 0);
  }
  fail_allocation_at(-1);
  int len = 0;
  uint8_t *retry = poly_ir_export(&spec, &len);
  assert(retry && len == expected_len && memcmp(retry, expected, (size_t)len) == 0);
  free(retry);
  free(expected);
  poly_ctx_destroy(ctx);
  printf("IR export: %d allocation failures and successful retry\n", count);
  return 0;
}
