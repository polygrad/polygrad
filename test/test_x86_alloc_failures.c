#include <assert.h>
#include <stdio.h>
#include "fail_allocation.h"
#include "../src/renderer/isa/x86.c"

int main(void) {
  PolyCtx *ctx = poly_ctx_new();
  assert(ctx);
  PolyUOp *src =
      poly_uop_tagged(ctx, POLY_OP_NOOP, POLY_INT32, NULL, 0, poly_arg_none(), 0x41000001);
  PolyUOp *dst = poly_uop_tagged(
      ctx, POLY_OP_INS, POLY_INT32, &src, 1, poly_arg_int(POLY_X86_MOV), 0x41000000
  );
  /* Repeated two-byte MOVs exercise successive encoder buffer expansions. */
  enum { INS_COUNT = 1000 };
  PolyUOp *instructions[INS_COUNT];
  for (int i = 0; i < INS_COUNT; i++)
    instructions[i] = dst;
  fail_allocation_at(-1);
  int expected_len = 0;
  uint8_t *expected = poly_render_x86(instructions, INS_COUNT, &expected_len);
  int render_count = allocation_count;
  assert(expected && expected_len == 2 * INS_COUNT && render_count > 0);
  for (int i = 0; i < render_count; i++) {
    fail_allocation_at(i);
    int len = -1;
    uint8_t *result = poly_render_x86(instructions, INS_COUNT, &len);
    assert(allocation_count > i && result == NULL && len == 0);
  }
  fail_allocation_at(-1);
  int len = 0;
  uint8_t *retry = poly_render_x86(instructions, INS_COUNT, &len);
  assert(retry && len == expected_len && memcmp(retry, expected, (size_t)len) == 0);
  free(retry);
  free(expected);

  const uint8_t ret[] = {0xc3};
  fail_allocation_at(-1);
  PolyX86Program *program = poly_compile_x86(ret, sizeof(ret));
  int compile_count = allocation_count;
  assert(program && compile_count > 0);
  poly_x86_program_destroy(program);
  for (int i = 0; i < compile_count; i++) {
    fail_allocation_at(i);
    program = poly_compile_x86(ret, sizeof(ret));
    assert(allocation_count > i && program == NULL);
  }
  fail_allocation_at(-1);
  program = poly_compile_x86(ret, sizeof(ret));
  assert(program);
  poly_x86_program_destroy(program);
  poly_ctx_destroy(ctx);
  printf(
      "X86: %d render and %d compile allocation failures and successful retries\n", render_count,
      compile_count
  );
  return 0;
}
