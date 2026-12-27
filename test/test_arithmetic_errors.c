/* Integer division has the same edge values at folding, lowering and replay. */
#include "test_harness.h"
#include "../src/uop/ops.h"
#include "../src/uop/symbolic.h"
#include <limits.h>

TEST(arithmetic_errors, edge_constants_fold_to_defined_results) {
  PolyCtx *ctx = poly_ctx_new();
  const PolyOps ops[] = {POLY_OP_CDIV, POLY_OP_CMOD, POLY_OP_FLOORDIV, POLY_OP_FLOORMOD};
  const PolyDType types[] = {POLY_INT8, POLY_INT16, POLY_INT32, POLY_INT64, POLY_UINT32};
  const int64_t mins[] = {INT8_MIN, INT16_MIN, INT32_MIN, INT64_MIN, 0};
  bool valid = true;
  for (int t = 0; t < 5; t++) {
    for (int o = 0; o < 4; o++) {
      for (int overflow = 0; overflow < (t < 4 ? 2 : 1); overflow++) {
        PolyUOp *a = poly_uop_const(ctx, poly_arg_int(overflow ? mins[t] : 7), types[t]);
        PolyUOp *b = poly_uop_const(ctx, poly_arg_int(overflow ? -1 : 0), types[t]);
        PolyUOp *u = poly_uop2(ctx, ops[o], types[t], a, b, poly_arg_none());
        PolyUOp *rewritten = poly_graph_rewrite(ctx, u, poly_sym());
        int64_t want = (o & 1) ? (overflow ? 0 : 7) : (overflow ? mins[t] : 0);
        valid &= rewritten && rewritten->op == POLY_OP_CONST && rewritten->arg.i == want;
      }
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, self_division_requires_nonzero_proof) {
  PolyCtx *ctx = poly_ctx_new();
  bool valid = true;
  const PolyOps ops[] = {POLY_OP_FLOORDIV, POLY_OP_FLOORMOD};
  for (int positive = 0; positive < 2; positive++) {
    PolyUOp *x = poly_uop_variable(
        ctx, positive ? "positive" : "may_zero", poly_arg_int(positive ? 1 : -2), poly_arg_int(4),
        POLY_INT32, 1, false
    );
    for (int o = 0; o < 2; o++) {
      PolyUOp *u = poly_uop2(ctx, ops[o], POLY_INT32, x, x, poly_arg_none());
      PolyUOp *rewritten = poly_graph_rewrite(ctx, u, poly_sym());
      valid &= rewritten && rewritten->op == (positive || o ? POLY_OP_CONST : ops[o]);
      if (positive || o) valid &= rewritten && rewritten->arg.i == (o == 0 ? 1 : 0);
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, raw_constants_cannot_prove_normalized_operands_safe) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT8, poly_arg_int(7));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT8, poly_arg_int(256));
  PolyUOp *u = poly_uop2(ctx, POLY_OP_CDIV, POLY_UINT8, a, b, poly_arg_none());
  bool valid = poly_uop_integer_may_equal(ctx, u->src[1], 0);
  a = poly_uop0(ctx, POLY_OP_CONST, POLY_INT8, poly_arg_int(128));
  b = poly_uop0(ctx, POLY_OP_CONST, POLY_INT8, poly_arg_int(-1));
  u = poly_uop2(ctx, POLY_OP_CDIV, POLY_INT8, a, b, poly_arg_none());
  valid &= poly_uop_integer_may_equal(ctx, u->src[0], INT8_MIN);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, nested_raw_constants_cannot_prove_division_safe) {
  PolyCtx *ctx = poly_ctx_new();
  const int64_t values[] = {127, -128, 128};
  const bool faults[] = {false, true, true};
  const PolyOps ops[] = {POLY_OP_CDIV, POLY_OP_CMOD, POLY_OP_FLOORDIV, POLY_OP_FLOORMOD};
  bool valid = true;
  for (int i = 0; i < 3; i++) {
    PolyUOp *raw = poly_uop0(ctx, POLY_OP_CONST, POLY_INT8, poly_arg_int(values[i]));
    PolyUOp *positive = poly_uop2(
        ctx, POLY_OP_CMPLT, POLY_BOOL, poly_uop_const(ctx, poly_arg_int(0), POLY_INT8), raw,
        poly_arg_none()
    );
    PolyUOp *divisor = poly_uop_cast(ctx, positive, POLY_INT32);
    /* The comparison hides the invalid int8 bound: raw 128 becomes -128,
     * making this divisor zero even though its mathematical bound is one. */
    for (int o = 0; o < 4; o++) {
      PolyUOp *u = poly_uop2(
          ctx, ops[o], POLY_INT32, poly_uop_const(ctx, poly_arg_int(7), POLY_INT32), divisor,
          poly_arg_none()
      );
      valid &= poly_uop_integer_may_equal(ctx, u->src[1], 0) == faults[i];
    }
    /* The same hidden leaf can conceal INT_MIN in the dividend. */
    PolyUOp *dividend = poly_uop2(
        ctx, POLY_OP_ADD, POLY_INT32, poly_uop_const(ctx, poly_arg_int(INT32_MIN), POLY_INT32),
        divisor, poly_arg_none()
    );
    for (int o = 0; o < 4; o++) {
      PolyUOp *u = poly_uop2(
          ctx, ops[o], POLY_INT32, dividend, poly_uop_const(ctx, poly_arg_int(-1), POLY_INT32),
          poly_arg_none()
      );
      valid &= poly_uop_integer_may_equal(ctx, u->src[0], INT32_MIN) == faults[i];
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, floor_div_neg_one_wraps_typed_minimum) {
  PolyCtx *ctx = poly_ctx_new();
  const int values[] = {127, INT8_MIN, 128};
  bool valid = true;
  for (int i = 0; i < 3; i++) {
    PolyUOp *x = poly_uop0(ctx, POLY_OP_CONST, POLY_INT8, poly_arg_int(values[i]));
    PolyUOp *minus_one = poly_uop_const(ctx, poly_arg_int(-1), POLY_INT8);
    PolyUOp *q = poly_uop2(ctx, POLY_OP_FLOORDIV, POLY_INT8, x, minus_one, poly_arg_none());
    /* Both raw 128 and canonical -128 execute as INT8_MIN. */
    PolyUOp *reduced = poly_graph_rewrite(ctx, q, poly_symbolic());
    if (values[i] == 127)
      valid &= reduced && reduced->op == POLY_OP_CONST && reduced->arg.kind == POLY_ARG_INT &&
               reduced->arg.i == -127;
    else
      valid &= reduced && reduced->op == POLY_OP_CONST && reduced->arg.i == INT8_MIN;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, missing_proof_cannot_omit_division_check) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *u = poly_uop2(
      ctx, POLY_OP_CDIV, POLY_INT32, poly_uop_const(ctx, poly_arg_int(7), POLY_INT32),
      poly_uop_const(ctx, poly_arg_int(2), POLY_INT32), poly_arg_none()
  );
  bool safe = !poly_uop_integer_may_equal(ctx, u->src[1], 0);
  poly_test_exact_int_range_alloc_fail(true);
  bool guarded = poly_uop_integer_may_equal(ctx, u->src[1], 0);
  poly_test_exact_int_range_alloc_fail(false);
  guarded &= poly_uop_integer_may_equal(NULL, u->src[1], 0);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(safe && guarded);
  PASS();
}

/* Old PROGRAMs may contain a trapping divide or a private status argument. */
#ifndef __EMSCRIPTEN__
#include "../src/ir.h"
#include "../src/codegen/codegen.h"
#include "../src/renderer/cstyle.h"
#include "../src/engine/schedule.h"
#ifdef POLY_HAS_X86
#include "../src/renderer/isa/x86.h"
#endif
#include <stdlib.h>
#include <string.h>

static PolyUOp *arithmetic_saved_program(
    PolyCtx *ctx,
    PolyDevice device,
    bool safe,
    const char *source,
    const uint8_t *binary,
    int n_binary
) {
  PolyUOp *p[3];
  for (int i = 0; i < 3; i++)
    p[i] = poly_test_program_param(ctx, POLY_INT32, 1, i);
  PolyUOp *zero = poly_uop_const_dtype(ctx, poly_arg_int(0), POLY_INT32);
  PolyUOp *a = poly_uop_load(ctx, poly_uop_index(ctx, p[1], &zero, 1));
  PolyUOp *b = safe ? poly_uop_const(ctx, poly_arg_int(2), POLY_INT32)
                    : poly_uop_load(ctx, poly_uop_index(ctx, p[2], &zero, 1));
  PolyUOp *q = poly_uop2(ctx, POLY_OP_CDIV, POLY_INT32, a, b, poly_arg_none());
  PolyUOp *store = poly_uop_store(ctx, poly_uop_index(ctx, p[0], &zero, 1), q);
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "old_div");
  int n = 0;
  PolyUOp **ops = NULL;
#ifdef POLY_HAS_X86
  if (device == POLY_DEVICE_X86 && !binary) {
    sink = poly_rewrite_x86(ctx, sink);
    ops = poly_linearize_x86_rewritten(ctx, sink, &n);
  } else
#endif
    ops = poly_do_linearize(ctx, sink, &n);
  if (!ops) return NULL;
  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, ops, n, poly_arg_none());
  char *rendered = source ? NULL : poly_render_c(ctx, ops, n, "old_div");
  free(ops);
  const char *text = source ? source : rendered;
  if (!text) return NULL;
  PolyUOp *parts[] = {
      sink, linear, poly_uop0(ctx, POLY_OP_SOURCE, POLY_VOID, poly_arg_str(text)), NULL};
  free(rendered);
  if (binary)
    parts[3] = poly_uop0(ctx, POLY_OP_BINARY, POLY_UINT8, poly_arg_bytes(binary, n_binary));
  int globals[] = {0, 1, 2}, outs[] = {0}, ins[] = {1, 2};
  PolyProgramInfo info = {
      .name = "old_div",
      .target = poly_device_name(device),
      .globals = globals,
      .n_globals = safe ? 2 : 3,
      .outs = outs,
      .n_outs = 1,
      .ins = ins,
      .n_ins = safe ? 1 : 2,
  };
  return poly_uop(
      ctx, POLY_OP_PROGRAM, POLY_VOID, parts, binary ? 4 : 3, poly_arg_program_info(&info)
  );
}

static bool arithmetic_saved_program_runs(
    PolyCtx *ctx,
    PolyUOp *program,
    PolyDevice device,
    bool safe
) {
  if (!program) return false;
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, program, poly_arg_none());
  PolyIrEntrypoint entry = {.name = "run", .sink = linear};
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = &entry, .n_entrypoints = 1};
  PolyIrSpec imported = {0};
  int len = 0;
  uint8_t *bytes = poly_program_graph_export(&spec, &len);
  if (!bytes) return false;
  bool valid = bytes[4] == POLY_PROGRAM_GUARDED_DIVISION;
  bytes[4] = POLY_PROGRAM_VERSION;
  valid &= poly_program_graph_import(bytes, len, &imported) == 0;
  free(bytes);
  if (!valid) return false;
  ctx = imported.ctx;
  program = imported.entrypoints[0].sink->src[0];
  valid = program->n_src == (safe ? 3 : 1);
  PolyUOp *slots[] = {
      program, poly_test_program_param(ctx, POLY_INT32, 1, 0),
      poly_test_program_param(ctx, POLY_INT32, 1, 1),
      poly_test_program_param(ctx, POLY_INT32, 1, 2)};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, slots, safe ? 3 : 4, poly_arg_none());
  PolyRunner runner = {.program = program, .n_params = safe ? 2 : 3};
  const PolyBackendDesc *backend = poly_backend_get(device);
  if (!valid || !backend ||
      (safe ? backend->lower_item(ctx, program, "old_div", &runner)
            : poly_time_call_prepare(ctx, call, device, &runner)) != 0) {
    valid = false;
    goto done;
  }
  int32_t out = 0, a = 7, b = 2;
  void *args[] = {&out, &a, &b};
  valid &= runner.execute(&runner, args, runner.n_params) == 0 && out == 3;
  if (!safe) {
    b = 0;
    valid &= runner.execute(&runner, args, 3) == 0 && out == 0;
    a = INT32_MIN;
    b = -1;
    valid &= runner.execute(&runner, args, 3) == 0 && out == INT32_MIN;
    a = -7;
    b = 2;
    valid &= runner.execute(&runner, args, 3) == 0 && out == -3;
  }
  if (safe)
    backend->free_runner(&runner);
  else
    poly_time_call_finish(ctx, &runner, device);
done:
  poly_ir_spec_free(&imported);
  poly_ctx_destroy(ctx);
  return valid;
}

TEST(arithmetic_errors, nested_raw_divisor_is_guarded_in_generated_c) {
  const int64_t values[] = {127, -128, 128};
  const PolyOps ops[] = {POLY_OP_CDIV, POLY_OP_CMOD};
  bool valid = true;
  for (int i = 0; i < 3; i++) {
    for (int o = 0; o < 2; o++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *raw = poly_uop0(ctx, POLY_OP_CONST, POLY_INT8, poly_arg_int(values[i]));
      PolyUOp *positive = poly_uop2(
          ctx, POLY_OP_CMPLT, POLY_BOOL, poly_uop_const(ctx, poly_arg_int(0), POLY_INT8), raw,
          poly_arg_none()
      );
      PolyUOp *q = poly_uop2(
          ctx, ops[o], POLY_INT32, poly_uop_const(ctx, poly_arg_int(7), POLY_INT32),
          poly_uop_cast(ctx, positive, POLY_INT32), poly_arg_none()
      );
      PolyUOp *zero = poly_uop_const_int(ctx, 0);
      PolyUOp *sink = poly_uop_sink1(
          ctx,
          poly_uop_store(
              ctx, poly_uop_index(ctx, poly_test_program_param(ctx, POLY_INT32, 1, 0), &zero, 1), q
          )
      );
      /* Exercise the raw renderer boundary without first normalizing the leaf. */
      PolyUOp *guarded = poly_prepare_alu(ctx, sink, NULL);
      bool checked = guarded && guarded != sink;
      int n = 0;
      PolyUOp **linear = poly_do_linearize(ctx, guarded, &n);
      char *source = linear ? poly_render_c(ctx, linear, n, "raw_divisor") : NULL;
      valid &= source && checked == (i != 0);
      /* A missing guard must fail the assertion, not terminate the test process. */
      PolyProgram *program =
          source && (i == 0 || checked) ? poly_compile_c(source, "raw_divisor") : NULL;
      int32_t output = 99;
      if (program) {
        void *args[] = {&output};
        poly_program_call(program, args, 1);
        valid &= output == (i ? (o ? 7 : 0) : (o ? 0 : 7));
        poly_program_destroy(program);
      } else
        valid = false;
      free(source);
      free(linear);
      poly_ctx_destroy(ctx);
    }
  }
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, symbolic_divisor_is_guarded_on_each_call) {
  const PolyDevice devices[] = {
      POLY_DEVICE_CPU,
#ifdef POLY_HAS_X86
      POLY_DEVICE_X86,
#endif
  };
  bool valid = true;
  for (size_t d = 0; d < sizeof(devices) / sizeof(devices[0]); d++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = poly_test_program_param(ctx, POLY_INT32, 1, 0);
    PolyUOp *input = poly_test_program_param(ctx, POLY_INT32, 1, 1);
    PolyUOp *scalar =
        poly_uop_variable(ctx, "divisor", poly_arg_int(-1), poly_arg_int(2), POLY_INT32, 1, true);
    PolyParamArg scalar_arg = *scalar->arg.param;
    scalar_arg.slot = 2;
    scalar = poly_uop(
        ctx, scalar->op, scalar->dtype, scalar->src, scalar->n_src, poly_arg_param(&scalar_arg)
    );
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *a = poly_uop_load(ctx, poly_uop_index(ctx, input, &zero, 1));
    PolyUOp *q = poly_uop2(ctx, POLY_OP_CDIV, POLY_INT32, a, scalar, poly_arg_none());
    PolyUOp *store = poly_uop_store(ctx, poly_uop_index(ctx, out, &zero, 1), q);
    PolyUOp *body = poly_test_kernel_sink(ctx, &store, 1, "scalar_div");
#ifdef POLY_HAS_X86
    if (devices[d] == POLY_DEVICE_X86)
      body = poly_rewrite_x86(ctx, body);
    else
#endif
      body = poly_prepare_alu(ctx, body, NULL);
    int globals[] = {0, 1}, outs[] = {0}, ins[] = {1};
    PolyProgramInfo info = {
        .name = "scalar_div",
        .target = poly_device_name(devices[d]),
        .globals = globals,
        .n_globals = 2,
        .outs = outs,
        .n_outs = 1,
        .ins = ins,
        .n_ins = 1,
        .vars = &scalar,
        .n_vars = 1};
    PolyUOp *program =
        poly_uop(ctx, POLY_OP_PROGRAM, POLY_VOID, &body, 1, poly_arg_program_info(&info));
    PolyUOp *slots[] = {program, out, input, scalar};
    PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, slots, 4, poly_arg_none());
    PolyRunner runner;
    ASSERT_INT_EQ(poly_time_call_prepare(ctx, call, devices[d], &runner), 0);
    int32_t got = 0, numerator = 7;
    int64_t divisor = 2;
    void *args[] = {&got, &numerator, &divisor};
    valid &= runner.execute(&runner, args, 3) == 0 && got == 3;
    divisor = 0;
    valid &= runner.execute(&runner, args, 3) == 0 && got == 0;
    numerator = INT32_MIN;
    divisor = -1;
    valid &= runner.execute(&runner, args, 3) == 0 && got == INT32_MIN;
    numerator = -7;
    divisor = 2;
    valid &= runner.execute(&runner, args, 3) == 0 && got == -3;
    poly_time_call_finish(ctx, &runner, devices[d]);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, retained_safe_source_keeps_its_abi) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *program = arithmetic_saved_program(ctx, POLY_DEVICE_CPU, true, NULL, NULL, 0);
  ASSERT_NOT_NULL(program);
  PolyUOp *linear = poly_program_linear(program);
  ASSERT_TRUE(poly_render_c(NULL, linear->src, linear->n_src, "old_div") == NULL);
  ASSERT_TRUE(poly_render_wgsl(NULL, linear->src, linear->n_src, "old_div") == NULL);
#ifdef POLY_HAS_CUDA
  ASSERT_TRUE(poly_render_cuda(NULL, linear->src, linear->n_src, "old_div", 1) == NULL);
#endif
  ASSERT_TRUE(strstr(program->src[2]->arg.str, "poly_arithmetic_status") == NULL);
  bool valid = arithmetic_saved_program_runs(ctx, program, POLY_DEVICE_CPU, true);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, retained_unchecked_source_is_regenerated) {
  /* Generated by bb1ec1c's C renderer for this exact scalar CDIV body.
   * It has neither an error check nor the appended private status argument. */
  const char *old_source =
      "#include <math.h>\n#include <stdint.h>\n#include <stdbool.h>\n#include <string.h>\n"
      "void old_div(int* restrict data0_1, int* restrict data1_1, int* restrict data2_1) {\n"
      "  int val0;\n  int val1;\n  val0 = (*(data1_1+0));\n  val1 = (*(data2_1+0));\n"
      "  *(data0_1+0) = (val0/val1);\n}\n"
      "void old_div_call(void **args) {\n"
      "  old_div((int*)args[0], (int*)args[1], (int*)args[2]);\n}\n"
      "void old_div_call_core(void **args, int core_id) {\n"
      "  old_div((int*)args[0], (int*)args[1], (int*)args[2]);\n}\n";
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *program = arithmetic_saved_program(ctx, POLY_DEVICE_CPU, false, old_source, NULL, 0);
  bool valid = arithmetic_saved_program_runs(ctx, program, POLY_DEVICE_CPU, false);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

#ifdef POLY_HAS_X86
TEST(arithmetic_errors, x86_unbound_slots_rejected_in_body_and_linear) {
  bool valid = true;
  for (int malformed = 0; malformed < 2; malformed++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *program =
        arithmetic_saved_program(ctx, POLY_DEVICE_X86, false, "unused source", NULL, 0);
    ASSERT_NOT_NULL(program);
    PolyUOp *parts[] = {program->src[0], program->src[1], program->src[2]};
    if (malformed == 0) {
      /* A public body cannot smuggle an unbound argument behind the private
       * status name, even when its retained LINEAR is otherwise valid. */
      PolyParamArg arg = {
          .slot = 3,
          .dtype = POLY_UINT32,
          .addrspace = POLY_ADDR_GLOBAL,
          .name = "__poly_arithmetic_status",
          .device = "X86"};
      PolyUOp *extra = poly_uop1(
          ctx, POLY_OP_PARAM, POLY_UINT32, poly_uop_const_int(ctx, 1), poly_arg_param(&arg)
      );
      PolyUOp *body = parts[0];
      PolyUOp *effects[] = {body->src[0], extra};
      parts[0] = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, effects, 2, body->arg);
    } else {
      int count = 0;
      PolyUOp **topo = poly_uop_toposort_alloc(ctx, parts[1], &count);
      PolyUOp *from = NULL;
      for (int i = 0; i < count; i++)
        if (topo[i]->op == POLY_OP_PARAM) from = topo[i];
      poly_uop_toposort_free(topo);
      ASSERT_NOT_NULL(from);
      PolyParamArg arg = *from->arg.param;
      arg.slot = 3;
      PolyUOp *to = poly_uop_tagged_arg(
          ctx, from->op, from->dtype, from->src, from->n_src, poly_arg_param(&arg), from->tag,
          from->tag_arg
      );
      parts[1] = poly_uop_substitute(ctx, parts[1], &from, &to, 1);
    }
    PolyUOp *bad = poly_uop(ctx, POLY_OP_PROGRAM, POLY_VOID, parts, 3, program->arg);
    PolyUOp *args[] = {
        bad, poly_test_program_param(ctx, POLY_INT32, 1, 0),
        poly_test_program_param(ctx, POLY_INT32, 1, 1),
        poly_test_program_param(ctx, POLY_INT32, 1, 2)};
    PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, args, 4, poly_arg_none());
    PolyRunner runner;
    int status = poly_time_call_prepare(ctx, call, POLY_DEVICE_X86, &runner);
    valid &= status != 0;
    if (status == 0) poly_time_call_finish(ctx, &runner, POLY_DEVICE_X86);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(valid);
  PASS();
}

TEST(arithmetic_errors, retained_unchecked_x86_binary_is_regenerated) {
  /* Exact SysV x86-64 bytes emitted by bb1ec1c for the same scalar body.
   * IDIV at offset 66 can trap and the function has only three arguments. */
  static const uint8_t old_binary[] = {
      0x48, 0x81, 0xec, 0x20, 0x00, 0x00, 0x00, 0x48, 0x89, 0x3c, 0x24, 0x48, 0x89, 0x74, 0x24,
      0x08, 0x48, 0x89, 0x54, 0x24, 0x10, 0x48, 0x8b, 0x74, 0x24, 0x08, 0x48, 0x8b, 0xc6, 0x8b,
      0x00, 0x89, 0x44, 0x24, 0x18, 0x8b, 0xc0, 0x8b, 0x4c, 0x24, 0x18, 0x8b, 0xd1, 0x89, 0x54,
      0x24, 0x1c, 0x48, 0x8b, 0x54, 0x24, 0x10, 0x48, 0x8b, 0xca, 0x8b, 0x09, 0x8b, 0xc9, 0x8b,
      0x54, 0x24, 0x1c, 0xc1, 0xfa, 0x1f, 0xf7, 0xf9, 0x8b, 0xc0, 0x48, 0x8b, 0x3c, 0x24, 0x48,
      0x8b, 0xcf, 0x89, 0x01, 0x48, 0x81, 0xc4, 0x20, 0x00, 0x00, 0x00, 0xc3,
  };
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *program = arithmetic_saved_program(
      ctx, POLY_DEVICE_X86, false, "old binary", old_binary, sizeof(old_binary)
  );
  bool valid = arithmetic_saved_program_runs(ctx, program, POLY_DEVICE_X86, false);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}
#endif
#endif
