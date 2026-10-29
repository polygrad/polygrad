#include "test_harness.h"
#include "../src/uop/spec.h"

TEST(spec, index_accepts_invalid_only_before_program_lowering) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *param = poly_uop_param(ctx, 0, buffer);
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, invalid, poly_arg_none());
  /* Tinygrad spec_shared accepts Invalid index coordinates; spec_program must
   * still reject the sentinel, which lowering removes before execution. */
  bool accepts_invalid = poly_type_verify_tensor(ctx, index);
  bool rejects_program = !poly_type_verify_program(ctx, invalid);
  PolyUOp *ordinary_bool = poly_uop_const(ctx, poly_arg_bool(false), POLY_BOOL);
  PolyUOp *bad_index =
      poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, ordinary_bool, poly_arg_none());
  bool rejects_bool = !poly_type_verify_tensor(ctx, bad_index);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(accepts_invalid);
  ASSERT_TRUE(rejects_program);
  ASSERT_TRUE(rejects_bool);
  PASS();
}
