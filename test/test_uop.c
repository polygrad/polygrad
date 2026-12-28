/*
 * test_uop.c — Tests for UOp creation, CSE, and toposort
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L /* fileno/dup2 in the diagnostic capture test. */
#endif
#include "test_harness.h"
#include "../src/polygrad.h"
#include "../src/frontend.h"
#include "../src/engine/realize.h"
#include "../src/placer.h"
#include "../src/hashmap.h"
#include "../src/ctx.h"
#include "../src/device.h"
#include "../src/tensor.h"
#include "../src/nn/nn.h"
#include "../src/nn/optim.h"
#include "../src/uop/movement.h"
#include "../src/uop/ops.h"
#include "../src/uop/spec.h"
#include "../src/utils.h"
#include "../src/bigint.h"
#include "../src/uop/symbolic.h"
#include "../src/schedule/indexing.h"
#include "../src/schedule/rangeify.h"
#include "../src/codegen/decomp/dtype.h"
#include "../src/codegen/codegen.h"
#include "../src/mixin/elementwise.h"
#ifndef _WIN32
#include <unistd.h>
#endif

TEST(uop, variables_order_symbols_and_collapse_multiple_bindings) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *b =
      poly_uop_variable(ctx, "b", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *values[] = {
      poly_uop_bind(ctx, n, 3), b, poly_uop_bind(ctx, n, 5),
      poly_uop_range(ctx, 4, 0, POLY_AXIS_DEVICE), poly_uop_range(ctx, 5, 1, POLY_AXIS_LOOP)};
  PolyUOp *root = poly_uop_sink_n(ctx, values, 5);
  PolyUOp *vars = poly_uop_variables(ctx, root);
  ASSERT_NOT_NULL(vars);
  ASSERT_INT_EQ(vars->n_src, 3);
  ASSERT_STR_EQ(poly_uop_expr(vars->src[0]), "_device_num");
  ASSERT_INT_EQ(vars->src[0]->arg.param->max_val.i, 3);
  ASSERT_PTR_EQ(vars->src[1], b);
  ASSERT_PTR_EQ(vars->src[2], n);
  ASSERT_INT_EQ(poly_uop_variables(ctx, values[4])->n_src, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, kernel_info_options_are_owned_and_do_not_disable_rewriting) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = poly_uop_sink(ctx, NULL, 0);
  PolyUOp *automatic = poly_uop_kernel_info(ctx, sink, false);
  PolyUOp *empty = poly_uop_kernel_info(ctx, sink, true);
  ASSERT_TRUE(!automatic->arg.kernel_info->has_opts_to_apply);
  ASSERT_TRUE(empty->arg.kernel_info->has_opts_to_apply);
  ASSERT_INT_EQ(empty->tag, 0);
  ASSERT_INT_EQ(empty->arg.kernel_info->n_opts_to_apply, 0);
  int64_t args[] = {2, 1, 0};
  PolyUOp *explicit =
      poly_uop_kernel_opt(ctx, empty, POLY_OPT_TC, true, 0, POLY_OPT_ARG_INT_TUPLE, args, 3);
  ASSERT_NOT_NULL(explicit);
  args[0] = 99;
  ASSERT_INT_EQ(explicit->arg.kernel_info->opts_to_apply[0].arg_tuple[0], 2);
  ASSERT_INT_EQ(explicit->arg.kernel_info->n_opts_to_apply, 1);
  ASSERT_INT_EQ(empty->arg.kernel_info->n_opts_to_apply, 0);
  ASSERT_TRUE(poly_uop_kernel_opt(ctx, empty, -1, false, 0, POLY_OPT_ARG_NONE, NULL, 0) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, source_count_limit_accepts_boundary) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp **sources = malloc(UINT16_MAX * sizeof(*sources));
  ASSERT_NOT_NULL(sources);
  PolyUOp *value = poly_uop_const_int(ctx, 1);
  for (int i = 0; i < UINT16_MAX; i++)
    sources[i] = value;
  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, sources, UINT16_MAX, poly_arg_none());
  free(sources);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(linear->n_src, UINT16_MAX);
  poly_ctx_destroy(ctx);
  PASS();
}

#ifndef _WIN32
TEST(uop, source_count_limit_reports_requested_count) {
  PolyCtx *ctx = poly_ctx_new();
  FILE *capture = tmpfile();
  ASSERT_NOT_NULL(capture);
  fflush(stderr);
  int original = dup(fileno(stderr));
  ASSERT_TRUE(original >= 0);
  ASSERT_TRUE(dup2(fileno(capture), fileno(stderr)) >= 0);
  /* Oversize nodes must fail before inspecting the source array. */
  PolyUOp *boundary = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, NULL, 65536, poly_arg_none());
  PolyUOp *large = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, NULL, 72000, poly_arg_none());
  fflush(stderr);
  dup2(original, fileno(stderr));
  close(original);
  rewind(capture);
  char diagnostic[512] = {0};
  fread(diagnostic, 1, sizeof(diagnostic) - 1, capture);
  fclose(capture);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(boundary == NULL);
  ASSERT_TRUE(large == NULL);
  ASSERT_TRUE(strstr(diagnostic, "LINEAR requires 65536 sources; limit is 65535"));
  ASSERT_TRUE(strstr(diagnostic, "LINEAR requires 72000 sources; limit is 65535"));
  PASS();
}
#endif

TEST(uop, fp8_bounds_are_shared_by_constants_and_symbolic_queries) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_FP8E4M3, POLY_FP8E5M2,  POLY_FP8E4M3FNUZ, POLY_FP8E5M2FNUZ,
                       POLY_FLOAT16, POLY_BFLOAT16, POLY_FLOAT32,     POLY_FLOAT64};
  double maxima[] = {448., INFINITY, 240., 57344., INFINITY, INFINITY, INFINITY, INFINITY};
  for (int i = 0; i < 8; i++) {
    PolyUOp *lo = NULL, *hi = NULL;
    ASSERT_TRUE(poly_dtype_bound_const(ctx, types[i], true, &lo));
    ASSERT_TRUE(poly_dtype_bound_const(ctx, types[i], false, &hi));
    ASSERT_TRUE(lo->arg.f == -maxima[i]);
    ASSERT_TRUE(hi->arg.f == maxima[i]);
    PolyUOp *value = poly_test_uop_param(ctx, types[i], 1, i, POLY_ADDR_ALU);
    PolyUOp *bounded = poly_uop_variable_like_bounds(ctx, "fp8_bound", value);
    ASSERT_NOT_NULL(bounded);
    ASSERT_TRUE(
        bounded->arg.param->min_val.kind == POLY_ARG_FLOAT &&
        bounded->arg.param->min_val.f == -maxima[i]
    );
    ASSERT_TRUE(
        bounded->arg.param->max_val.kind == POLY_ARG_FLOAT &&
        bounded->arg.param->max_val.f == maxima[i]
    );
  }
  poly_ctx_destroy(ctx);
  PASS();
}
#include "../src/interp.h"
#include <float.h>

TEST(uop, validity_simplification_rejects_integer_and) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_cast(ctx, poly_uop_range(ctx, 16, 0, POLY_AXIS_LOOP), POLY_INT32);
  PolyUOp *k = poly_uop_cast(ctx, poly_uop_const_int(ctx, 12), POLY_INT32);
  PolyUOp *inner = poly_uop_alu2(ctx, POLY_OP_AND, r, k);
  PolyUOp *root = poly_uop_alu2(ctx, POLY_OP_AND, inner, r);
  PolyUOp *out = poly_graph_rewrite(ctx, root, poly_pm_simplify_valid());
  ASSERT_PTR_EQ(out, root);
  ASSERT_TRUE(poly_dtype_eq(out->dtype, POLY_INT32));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, fp8_max_identity_is_representable) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_FP8E4M3, POLY_FP8E5M2, POLY_FP8E4M3FNUZ, POLY_FP8E5M2FNUZ};
  double expected[] = {-448., -INFINITY, -240., -57344.};
  for (int i = 0; i < 4; i++) {
    PolyUOp *identity = poly_uop_identity_element(ctx, POLY_OP_MAX, types[i]);
    ASSERT_NOT_NULL(identity);
    ASSERT_TRUE(identity->arg.f == expected[i]);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

static bool content_keys_equal(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  size_t na = 0, nb = 0;
  uint8_t *ka = poly_uop_key(ctx, a, &na), *kb = poly_uop_key(ctx, b, &nb);
  bool equal = ka && kb && na == nb && !memcmp(ka, kb, na);
  const uint8_t *da = poly_uop_digest(ctx, a), *db = poly_uop_digest(ctx, b);
  if (!da || !db || equal != (!memcmp(da, db, 32))) abort();
  free(ka);
  free(kb);
  return equal;
}

TEST(uop, graph_rewrite_pinned_stack_capacity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *root = poly_uop_const(ctx, poly_arg_float(1), POLY_FLOAT32);
  /* A valid deep DAG exceeds the old 100k guard but fits tinygrad's 250k. */
  for (int i = 0; i < 120000; i++)
    root = poly_uop(ctx, POLY_OP_NEG, POLY_FLOAT32, &root, 1, poly_arg_none());
  PolyUOp *rewritten = poly_graph_rewrite(ctx, root, NULL);
  bool same = rewritten == root;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
}

static bool content_args_differ(PolyCtx *ctx, PolyArg a, PolyArg b) {
  PolyUOp *x = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, a);
  PolyUOp *y = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, b);
  size_t nx = 0, ny = 0;
  uint8_t *kx = poly_uop_key(ctx, x, &nx), *ky = poly_uop_key(ctx, y, &ny);
  bool different = kx && ky && (nx != ny || memcmp(kx, ky, nx));
  const uint8_t *dx = poly_uop_digest(ctx, x), *dy = poly_uop_digest(ctx, y);
  different &= dx && dy && memcmp(dx, dy, 32);
  free(kx);
  free(ky);
  return different;
}

TEST(uop, content_key_context_tags_and_order) {
  PolyCtx *ctx = poly_ctx_new(), *other = poly_ctx_new();
  PolyUOp *a = poly_uop_const_int(ctx, 2), *b = poly_uop_const_int(ctx, 3);
  PolyUOp *x = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *tagged =
      poly_uop_tagged_arg(ctx, x->op, x->dtype, x->src, x->n_src, x->arg, 9, poly_arg_int(99));
  bool ok = content_keys_equal(
      ctx, poly_uop_alu2(ctx, POLY_OP_MUL, x, x), poly_uop_alu2(ctx, POLY_OP_MUL, x, tagged)
  );
  ok &= !content_keys_equal(ctx, x, poly_uop_alu2(ctx, POLY_OP_ADD, b, a));
  ok &= !content_keys_equal(ctx, x, poly_uop(ctx, x->op, POLY_UINT32, x->src, x->n_src, x->arg));
  for (int i = 0; i < 37; i++)
    (void)poly_uop_const_int(other, i + 100);
  PolyUOp *other_b = poly_uop_const_int(other, 3), *other_a = poly_uop_const_int(other, 2);
  PolyUOp *y = poly_uop_alu2(other, POLY_OP_ADD, other_a, other_b);
  size_t nx = 0, ny = 0;
  uint8_t *kx = poly_uop_key(ctx, x, &nx), *ky = poly_uop_key(other, y, &ny);
  const uint8_t *dx = poly_uop_digest(ctx, x), *dy = poly_uop_digest(other, y);
  ok &= dx && dy && !memcmp(dx, dy, 32);
  poly_ctx_destroy(ctx);
  poly_ctx_destroy(other);
  ok &= kx && ky && nx == ny && !memcmp(kx, ky, nx);
  free(kx);
  free(ky);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, content_key_argument_vocabulary) {
  PolyCtx *ctx = poly_ctx_new();
  bool ok = true;
  uint32_t limbs[] = {1, 2, 3};
  PolyArg values[] = {
      poly_arg_none(),
      poly_arg_int(7),
      poly_arg_float(0.25),
      poly_arg_bool(true),
      poly_arg_str("name"),
      poly_arg_int_tuple((int64_t[]){1, INT64_MAX}, 2),
      poly_arg_string_tuple((const char *[]){"CPU", "CUDA"}, 2),
      {.kind = POLY_ARG_OPS, .ops = POLY_OP_ADD},
      {.kind = POLY_ARG_REDUCE, .reduce = {POLY_OP_ADD, 2}},
      {.kind = POLY_ARG_RANGE, .range = {17, POLY_AXIS_REDUCE, (int64_t[]){2, 4}, 2}},
      {.kind = POLY_ARG_ALLREDUCE, .allreduce = {.op = POLY_OP_ADD, .device = "CPU"}},
      poly_arg_bufferize_opts_int(77, POLY_ADDR_LOCAL, true),
      {.kind = POLY_ARG_TENSOR_CORE,
       .tensor_core =
           {.dims = {16, 16, 8}, .dtype_in = POLY_FLOAT16, .device = "CUDA", .threads = 32}},
      {.kind = POLY_ARG_BYTES, .bytes = {(const uint8_t *)"a\0b", 3}},
      {.kind = POLY_ARG_INVALID},
      {.kind = POLY_ARG_BIGINT, .bigint = {1, 3, limbs}},
      {.kind = POLY_ARG_DTYPE, .dtype = POLY_FLOAT32},
  };
  for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++)
    for (size_t j = i + 1; j < sizeof(values) / sizeof(values[0]); j++)
      ok &= content_args_differ(ctx, values[i], values[j]);
  ok &= content_args_differ(ctx, poly_arg_int(1), poly_arg_int(INT64_C(1) << 32));
  ok &= content_args_differ(ctx, poly_arg_str("ab"), poly_arg_str("ac"));
  ok &= content_args_differ(ctx, poly_arg_float(0.25), poly_arg_float(0.5));
  PolyArg big = {.kind = POLY_ARG_BIGINT, .bigint = {1, 3, (uint32_t[]){1, 2, 4}}};
  ok &= content_args_differ(ctx, values[15], big);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, content_key_typed_parameter_and_metadata_edges) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg param = {
      .slot = 7,
      .dtype = POLY_FLOAT32,
      .name = "batch",
      .addrspace = POLY_ADDR_ALU,
      .has_minmax = true,
      .min_val = poly_arg_int(1),
      .max_val = poly_arg_float(17.5),
      .has_multiple_of = true,
      .multiple_of = 2};
  PolyParamArg changed = param;
  bool ok = true;
#define PARAM_CHANGE(field, value)                                                                 \
  do {                                                                                             \
    changed = param;                                                                               \
    changed.field = value;                                                                         \
    ok &= content_args_differ(ctx, poly_arg_param(&param), poly_arg_param(&changed));              \
  } while (0)
  PARAM_CHANGE(slot, 8);
  PARAM_CHANGE(dtype, POLY_FLOAT16);
  PARAM_CHANGE(name, "other");
  PARAM_CHANGE(addrspace, POLY_ADDR_GLOBAL);
  PARAM_CHANGE(volatile_, true);
  PARAM_CHANGE(has_axis, true);
  PARAM_CHANGE(device, "CUDA");
  PARAM_CHANGE(has_minmax, false);
  PARAM_CHANGE(min_val, poly_arg_float(1.5));
  PARAM_CHANGE(max_val, poly_arg_int(18));
  PARAM_CHANGE(multiple_of, 3);
  PARAM_CHANGE(has_multiple_of, false);
#undef PARAM_CHANGE
  PolyUOp *one = poly_uop_const_int(ctx, 1), *two = poly_uop_const_int(ctx, 2);
  PolyEstimates estimates = {.ops = one, .lds = one, .mem = two};
  PolyKernelInfo kernel = {.name = "kernel", .estimates = &estimates};
  PolyUOp *first = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_kernel_info(&kernel));
  estimates.ops = two;
  PolyUOp *second = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_kernel_info(&kernel));
  ok &= content_args_differ(ctx, first->arg, second->arg);
  PolyUOp *vars[] = {one};
  PolyProgramInfo program = {.name = "program", .target = "CPU", .vars = vars, .n_vars = 1};
  first = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_program_info(&program));
  vars[0] = two;
  second = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_program_info(&program));
  ok &= content_args_differ(ctx, first->arg, second->arg);
  PolyCallInfo call = {.name = "call"}, other = {.name = "call", .precompile = true};
  ok &= content_args_differ(ctx, poly_arg_call_info(&call), poly_arg_call_info(&other));
  other.has_grad_fxn = true;
  other.grad_fxn_key = 123;
  size_t size = 123;
  uint8_t *key =
      poly_uop_key(ctx, poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_call_info(&other)), &size);
  ok &= key == NULL && size == 0;
  ok &= poly_uop_digest(ctx, poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_call_info(&other))) ==
        NULL;
  free(key);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, content_key_deep_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *u = poly_uop_const_int(ctx, 1);
  for (int i = 0; i < 20000; i++)
    u = poly_uop1(ctx, POLY_OP_NOOP, POLY_VOID, u, poly_arg_none());
  size_t size = 0;
  uint8_t *key = poly_uop_key(ctx, u, &size);
  bool ok = key && size > 0;
  const uint8_t *digest = poly_uop_digest(ctx, u);
  size_t bytes = ctx->uop_storage_bytes;
  ok &= digest && poly_uop_digest(ctx, u) == digest && ctx->uop_storage_bytes == bytes;
  free(key);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}
#include "../src/uop/weak.h"
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <unistd.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#endif

/* Basic creation */

TEST(nn, optimizer_config_layout) {
  ASSERT_INT_EQ(offsetof(PolyOptimConfig, tcoef), 56);
  ASSERT_INT_EQ(offsetof(PolyOptimConfig, ns_steps), 64);
  ASSERT_INT_EQ(offsetof(PolyOptimConfig, n_ns_coefficients), 68);
  ASSERT_INT_EQ(offsetof(PolyOptimConfig, ns_coefficients), 72);
  ASSERT_INT_EQ(offsetof(PolyOptimConfig, pre_wd), 72 + sizeof(void *));
  ASSERT_INT_EQ(sizeof(PolyOptimConfig), sizeof(void *) == 8 ? 88 : 80);
  PASS();
}

TEST(nn, rmsnorm_float_accumulation_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_FLOAT16, POLY_FLOAT32, POLY_FLOAT64};
  for (int i = 0; i < 3; i++) {
    PolyUOp *x = poly_uop_reshape(ctx, poly_test_buffer(ctx, types[i], 4), (int64_t[]){2, 2}, 2);
    PolyUOp *xf = poly_uop_cast(ctx, x, POLY_FLOAT32);
    PolyUOp *mean = poly_uop_mean_reduce(ctx, poly_uop_mul(ctx, xf, xf), -1, 1);
    PolyUOp *scale = poly_uop_rsqrt(
        ctx, poly_uop_add(ctx, mean, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 1e-6))
    );
    PolyUOp *ret = poly_uop_mul(ctx, xf, scale);
    ASSERT_PTR_EQ(poly_uop_rmsnorm_apply(ctx, x, NULL, 1e-6), poly_uop_cast(ctx, ret, types[i]));
    PolyUOp *w = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 2), (int64_t[]){2}, 1);
    PolyUOp *weighted = poly_uop_mul(ctx, ret, w);
    ASSERT_PTR_EQ(poly_uop_rmsnorm_apply(ctx, x, w, 1e-6), poly_uop_cast(ctx, weighted, types[i]));
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, layernorm_weak_epsilon_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT16, 4), (int64_t[]){2, 2}, 2);
  PolyUOp *centered = poly_uop_sub(ctx, x, poly_uop_mean_reduce(ctx, x, -1, 1));
  PolyUOp *variance = poly_uop_mean_reduce(ctx, poly_uop_mul(ctx, centered, centered), -1, 1);
  PolyUOp *scale = poly_uop_rsqrt(
      ctx, poly_uop_add(ctx, variance, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 1e-5))
  );
  ASSERT_TRUE(
      poly_uop_layernorm_apply(ctx, x, NULL, NULL, -1, 1e-5) == poly_uop_mul(ctx, centered, scale)
  );
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, normalization_axes_and_stats_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 4, 2}, 3, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(x);
  PolyUOp *u = x->uop_physical;
  int64_t axes[] = {-1, -2};
  PolyUOp *centered = poly_uop_sub(ctx, u, poly_uop_mean_axes(ctx, u, axes, 2, true));
  PolyUOp *expected = poly_uop_mul(
      ctx, centered,
      poly_uop_rsqrt(
          ctx,
          poly_uop_add(
              ctx, poly_uop_mean_axes(ctx, poly_uop_mul(ctx, centered, centered), axes, 2, true),
              poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 1e-5)
          )
      )
  );
  ASSERT_TRUE(poly_uop_layernorm_axes_apply(ctx, u, NULL, NULL, axes, 2, 1e-5) == expected);
  PolyUOp *flat = poly_uop_reshape(ctx, u, (int64_t[]){2, 2, 4}, 3);
  ASSERT_TRUE(
      poly_uop_groupnorm_apply(ctx, u, NULL, NULL, 2, 1e-5) ==
      poly_uop_reshape(
          ctx, poly_uop_layernorm_apply(ctx, flat, NULL, NULL, -1, 1e-5), (int64_t[]){2, 4, 2}, 3
      )
  );
  PolyTensor *mean = NULL, *var = NULL;
  ASSERT_INT_EQ(poly_tensor_batchnorm_stats(ctx, x, NULL, NULL, true, &mean, &var), 0);
  int64_t batch_axes[] = {0, 2};
  PolyUOp *m = poly_uop_mean_axes(ctx, u, batch_axes, 2, false);
  PolyUOp *y =
      poly_uop_sub(ctx, u, poly_uop_reshape(ctx, poly_uop_detach(ctx, m), (int64_t[]){1, 4, 1}, 3));
  ASSERT_TRUE(mean->uop_physical == m);
  ASSERT_TRUE(
      var->uop_physical == poly_uop_mean_axes(ctx, poly_uop_mul(ctx, y, y), batch_axes, 2, false)
  );
  poly_tensor_release(mean);
  poly_tensor_release(var);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, empty_storage_readback_after_ensure_allocated) {
  /* Pinned Tensor._buffer finishes realization, then Buffer.ensure_allocated.
   * Empty storage is readable, but its initial contents are unspecified. */
  PolyCtx *ctx = poly_ctx_new();
  PolyDevice device = poly_device_default();
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){4}, 1, device);
  ASSERT_NOT_NULL(x);
  PolyUOp *buf = poly_uop_buffer(ctx, x->uop_physical);
  float values[4];
  int rc = poly_buffer_ensure_allocated(ctx, buf, device);
  if (rc == 0) rc = poly_buffer_read(ctx, buf, values, sizeof(values));
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(rc, 0);
  PASS();
}

TEST(nn, mean_uses_symbolic_reduction_extent_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "nn_extent", poly_arg_int(1), poly_arg_int(4), POLY_WEAKINT, 1, false);
  PolyUOp *x = poly_uop_expand_symbolic(ctx, poly_uop_const_typed(ctx, POLY_FLOAT32, 3), &n, 1);
  int64_t axis = 0;
  PolyUOp *sum = poly_uop_sum_reduce(ctx, x, 0, 0);
  PolyUOp *denominator = poly_uop_mul(ctx, poly_uop_const_int(ctx, 1), n);
  PolyUOp *expected = poly_uop_cast(ctx, poly_uop_div(ctx, sum, denominator), POLY_FLOAT32);
  ASSERT_TRUE(poly_uop_mean_axes(ctx, x, &axis, 1, false) == expected);
  ASSERT_TRUE(
      expected !=
      poly_uop_cast(ctx, poly_uop_div(ctx, sum, poly_uop_const_int(ctx, 4)), POLY_FLOAT32)
  );
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, sdpa_accumulation_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *q = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT16, 2), (int64_t[]){1, 2}, 2);
  PolyUOp *k = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT16, 4), (int64_t[]){2, 2}, 2);
  PolyUOp *v = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT16, 2), (int64_t[]){2, 1}, 2);
  PolyUOp *kt = poly_uop_permute(ctx, k, (int64_t[]){1, 0}, 2);
  PolyDType acc = POLY_FLOAT32;
  PolyUOp *scores = poly_uop_dot_dtype(ctx, q, kt, &acc);
  scores = poly_uop_div(ctx, scores, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, sqrt(2.0)));
  PolyUOp *expected =
      poly_uop_dot(ctx, poly_uop_softmax(ctx, poly_uop_cast(ctx, scores, q->dtype), -1), v);
  ASSERT_TRUE(poly_uop_sdpa(ctx, q, k, v, NULL, 0, 0) == expected);
  PolyUOp *mask =
      poly_uop_tril(ctx, poly_uop_const_like_dtype(ctx, scores, poly_arg_bool(true), POLY_BOOL), 0);
  PolyUOp *bias = poly_uop_where(
      ctx, mask, poly_uop_const_int(ctx, 0), poly_uop_const_typed(ctx, POLY_WEAKFLOAT, -INFINITY)
  );
  expected = poly_uop_dot(
      ctx, poly_uop_softmax(ctx, poly_uop_cast(ctx, poly_uop_add(ctx, scores, bias), q->dtype), -1),
      v
  );
  bool causal_matches = poly_uop_sdpa(ctx, q, k, v, NULL, 1, 0) == expected;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(causal_matches);
  PASS();
}

TEST(nn, lstm_cell_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 2), (int64_t[]){1, 2}, 2);
  PolyUOp *h = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 2), (int64_t[]){1, 2}, 2);
  PolyUOp *c = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 2), (int64_t[]){1, 2}, 2);
  PolyUOp *wi =
      poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 16), (int64_t[]){8, 2}, 2);
  PolyUOp *wh =
      poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 16), (int64_t[]){8, 2}, 2);
  PolyUOp *g = poly_uop_add(
      ctx, poly_uop_linear_apply(ctx, x, wi, NULL), poly_uop_linear_apply(ctx, h, wh, NULL)
  );
  PolyUOp *i = poly_uop_sigmoid(ctx, poly_uop_shrink(ctx, g, (int64_t[][2]){{0, 1}, {0, 2}}, 2));
  PolyUOp *f = poly_uop_sigmoid(ctx, poly_uop_shrink(ctx, g, (int64_t[][2]){{0, 1}, {2, 4}}, 2));
  PolyUOp *v = poly_uop_tanh(ctx, poly_uop_shrink(ctx, g, (int64_t[][2]){{0, 1}, {4, 6}}, 2));
  PolyUOp *o = poly_uop_sigmoid(ctx, poly_uop_shrink(ctx, g, (int64_t[][2]){{0, 1}, {6, 8}}, 2));
  PolyUOp *expected_c = poly_uop_add(ctx, poly_uop_mul(ctx, f, c), poly_uop_mul(ctx, i, v));
  PolyUOp *expected_h = poly_uop_mul(ctx, o, poly_uop_tanh(ctx, expected_c));
  PolyUOp *actual_h = NULL, *actual_c = NULL;
  ASSERT_INT_EQ(poly_uop_lstm_cell(ctx, x, h, c, wi, wh, NULL, NULL, &actual_h, &actual_c), 0);
  ASSERT_TRUE(actual_h == expected_h && actual_c == expected_c);
  ASSERT_INT_EQ(poly_uop_lstm_cell(ctx, x, h, NULL, wi, wh, NULL, NULL, &actual_h, &actual_c), -1);
  ASSERT_TRUE(actual_h == NULL && actual_c == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, newton_schulz_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 6), (int64_t[]){2, 3}, 2);
  PolyUOp *sum =
      poly_uop_reduce_axis(ctx, POLY_OP_ADD, poly_uop_mul(ctx, x, x), (int64_t[]){0, 1}, 2);
  sum = poly_uop_reshape(ctx, sum, (int64_t[]){1, 1}, 2);
  PolyUOp *norm = poly_uop_add(
      ctx, poly_uop_alu1(ctx, POLY_OP_SQRT, sum), poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 1e-7)
  );
  PolyUOp *g = poly_uop_div(ctx, x, norm);
  PolyUOp *gram = poly_uop_dot(ctx, g, poly_uop_permute(ctx, g, (int64_t[]){1, 0}, 2));
  PolyUOp *expected = poly_uop_add(
      ctx, poly_uop_mul(ctx, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 2), g),
      poly_uop_mul(ctx, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, -1), poly_uop_dot(ctx, gram, g))
  );
  ASSERT_TRUE(poly_uop_newton_schulz(ctx, x, 1, (double[]){2, -1}, 2, 1e-7) == expected);
  ASSERT_TRUE(poly_uop_newton_schulz(ctx, x, 0, (double[]){2, -1}, 2, 1e-7) == g);
  poly_ctx_destroy(ctx);
  PASS();
}

static PolyUOp *gradient_function_square(PolyCtx *ctx, PolyUOp *x, bool precompile) {
  PolyUOp *param = poly_uop_param(ctx, 0, x);
  PolyUOp *body =
      poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, poly_uop_mul(ctx, param, param), poly_arg_none());
  PolyCallInfo info = {.name = "square", .precompile = precompile};
  PolyUOp *function =
      poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, x, poly_arg_call_info(&info));
  return poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, function, poly_arg_int(0));
}

extern void poly_uop_test_substitute_fail_after(int count);

TEST(uop, indexing_owner_reshape_failure_does_not_publish_placeholders) {
  for (int fail = 0; fail < 2; fail++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *in_shape[] = {poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, 3)};
    PolyUOp *out_shape[] = {poly_uop_const_int(ctx, 6)};
    PolyUOp *r = poly_uop_range(ctx, 6, 12, POLY_AXIS_WEAK);
    PolyUOp *coords[] = {r, r};
    int ndim = 7;
    poly_uop_test_substitute_fail_after(fail);
    bool ok = poly_apply_reshape(ctx, in_shape, 2, out_shape, 1, &r, 1, coords, &ndim);
    poly_uop_test_substitute_fail_after(-1);
    bool untouched = coords[0] == r && coords[1] == r && ndim == 7;
    poly_ctx_destroy(ctx);
    ASSERT_FALSE(ok);
    ASSERT_TRUE(untouched);
  }
  PASS();
}

TEST(uop, indexing_owner_reshape_restores_range_dependencies) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *in_shape[] = {poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, 3)};
  PolyUOp *out_shape[] = {poly_uop_const_int(ctx, 6)};
  PolyUOp *dep = poly_uop_range(ctx, 2, 19, POLY_AXIS_WEAK);
  PolyUOp *r = poly_uop2(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, out_shape[0], dep, poly_arg_range(12, POLY_AXIS_WEAK)
  );
  ASSERT_NOT_NULL(r);
  PolyUOp *coords[2] = {NULL, NULL};
  int ndim = 0;
  ASSERT_TRUE(poly_apply_reshape(ctx, in_shape, 2, out_shape, 1, &r, 1, coords, &ndim));
  ASSERT_INT_EQ(ndim, 2);
  ASSERT_INT_EQ(coords[0]->op, POLY_OP_FLOORDIV);
  ASSERT_INT_EQ(coords[1]->op, POLY_OP_FLOORMOD);
  ASSERT_PTR_EQ(coords[0]->src[0], r);
  ASSERT_PTR_EQ(coords[1]->src[0], r);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, indexing_owner_full_reshape_is_not_partial_indexing) {
  PolyCtx *ctx = poly_ctx_new();
  for (int scalar = 0; scalar < 2; scalar++) {
    PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, scalar ? 1 : 10);
    int64_t dims[] = {2, 5};
    PolyUOp *reshape = poly_uop_reshape(ctx, x, dims, scalar ? 0 : 2);
    PolyUOp *r = scalar ? poly_uop_const_int(ctx, 0) : poly_uop_range(ctx, 10, 3, POLY_AXIS_WEAK);
    PolyUOp *result = NULL;
    int ndim = 0;
    ASSERT_TRUE(poly_apply_movement_op(
        ctx, reshape, reshape->op, poly_uop_max_shape_cached(ctx, x), reshape->arg, &r, 1, &result,
        &ndim, NULL
    ));
    ASSERT_INT_EQ(ndim, 1);
    ASSERT_PTR_EQ(result, r);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, indexing_owner_full_movement_coordinate_arity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 20), (int64_t[]){4, 5}, 2);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *starts[] = {zero, zero},
          *sizes[] = {poly_uop_const_int(ctx, 4), poly_uop_const_int(ctx, 5)};
  PolyUOp *starts_uop = poly_uop(ctx, POLY_OP_STACK, POLY_WEAKINT, starts, 2, poly_arg_none());
  PolyUOp *sizes_uop = poly_uop(ctx, POLY_OP_STACK, POLY_WEAKINT, sizes, 2, poly_arg_none());
  PolyUOp *ops[] = {
      poly_uop_expand(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 5), (int64_t[]){2, 5}, 2),
      poly_uop3(ctx, POLY_OP_SHRINK, x->dtype, x, starts_uop, sizes_uop, poly_arg_none()),
      poly_uop1(ctx, POLY_OP_FLIP, x->dtype, x, poly_arg_int_tuple((int64_t[]){0, 0}, 2)),
      poly_uop3(ctx, POLY_OP_PAD, x->dtype, x, starts_uop, sizes_uop, poly_arg_none()),
      poly_uop_permute(ctx, x, (int64_t[]){1, 0}, 2),
  };
  PolyUOp *r = poly_uop_range(ctx, 4, 29, POLY_AXIS_WEAK);
  for (int i = 0; i < 5; i++) {
    PolyUOp *movement = ops[i], *coords[2] = {NULL, NULL};
    ASSERT_NOT_NULL(movement);
    int ndim = -1;
    bool ok = poly_apply_movement_op(
        ctx, movement, movement->op, poly_uop_max_shape_cached(ctx, movement->src[0]),
        movement->arg, &r, 1, coords, &ndim, NULL
    );
    if (i == 4) {
      ASSERT_FALSE(ok);
    } else {
      ASSERT_TRUE(ok);
      ASSERT_INT_EQ(ndim, i == 0 ? 0 : 1);
      if (i > 0) ASSERT_PTR_EQ(coords[0], r);
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, indexing_owner_flip_uses_symbolic_extent) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(2), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *x = poly_uop_expand_symbolic(ctx, poly_uop_const_float(ctx, 1.0), &n, 1);
  int64_t axes[] = {1};
  PolyUOp *flip = poly_uop1(ctx, POLY_OP_FLIP, x->dtype, x, poly_arg_int_tuple(axes, 1));
  PolyUOp *r = poly_uop_range(ctx, 8, 7, POLY_AXIS_WEAK), *coord = NULL;
  int ndim = 0;
  ASSERT_TRUE(poly_apply_movement_op(
      ctx, flip, flip->op, poly_uop_max_shape_cached(ctx, x), flip->arg, &r, 1, &coord, &ndim, NULL
  ));
  PolyUOp *from[] = {n, r}, *to[] = {poly_uop_const_int(ctx, 4), poly_uop_const_int(ctx, 1)};
  PolyUOp *evaluated = poly_uop_substitute(ctx, coord, from, to, 2);
  evaluated = poly_graph_rewrite(ctx, evaluated, poly_symbolic());
  int64_t value = -1;
  ASSERT_INT_EQ(poly_uop_const_i64(evaluated, &value), 0);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(value, 2);
  PASS();
}

TEST(uop, indexing_owner_reduction_uses_symbolic_extent) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(2), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *dims[] = {n, poly_uop_const_int(ctx, 2)};
  PolyUOp *x = poly_uop_expand_symbolic(ctx, poly_uop_const_float(ctx, 1.0), dims, 2);
  PolyUOp *reduce = poly_uop1(ctx, POLY_OP_REDUCE, x->dtype, x, poly_arg_reduce(POLY_OP_ADD, 1));
  PolyUOp *contiguous = poly_uop1(ctx, POLY_OP_CONTIGUOUS, reduce->dtype, reduce, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, contiguous);
  PolyIndexingCtx *ictx = poly_indexing_ctx_new(ctx);
  ASSERT_TRUE(poly_realize_map_build(ictx, sink));
  ASSERT_TRUE(poly_range_propagate(ictx, sink));
  PolyRangeEntry *entry = poly_range_map_get(ictx, reduce);
  ASSERT_NOT_NULL(entry);
  ASSERT_INT_EQ(entry->n_in, 2);
  bool exact = entry->in_rngs[0]->op == POLY_OP_RANGE && entry->in_rngs[0]->src[0] == n;
  poly_indexing_ctx_destroy(ictx);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(exact);
  PASS();
}

TEST(uop, indexing_owner_movement_failure_aborts_propagation) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_FLOAT32, 6), (int64_t[]){2, 3}, 2);
  PolyUOp *contiguous = poly_uop1(ctx, POLY_OP_CONTIGUOUS, x->dtype, x, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, contiguous);
  PolyIndexingCtx *ictx = poly_indexing_ctx_new(ctx);
  ASSERT_TRUE(poly_realize_map_build(ictx, sink));
  poly_uop_test_substitute_fail_after(0);
  bool ok = poly_range_propagate(ictx, sink);
  poly_uop_test_substitute_fail_after(-1);
  poly_indexing_ctx_destroy(ictx);
  poly_ctx_destroy(ctx);
  ASSERT_FALSE(ok);
  PASS();
}

TEST(uop, indexing_owner_symbolic_singleton_has_no_range) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *one =
      poly_uop_variable(ctx, "one", poly_arg_int(1), poly_arg_int(1), POLY_WEAKINT, 1, false);
  PolyUOp *x = poly_uop_expand_symbolic(ctx, poly_uop_const_float(ctx, 1.0), &one, 1);
  PolyUOp *contiguous = poly_uop1(ctx, POLY_OP_CONTIGUOUS, x->dtype, x, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, contiguous);
  PolyIndexingCtx *ictx = poly_indexing_ctx_new(ctx);
  ASSERT_TRUE(poly_realize_map_build(ictx, sink));
  ASSERT_TRUE(poly_range_propagate(ictx, sink));
  PolyRangeEntry *entry = poly_range_map_get(ictx, contiguous);
  ASSERT_NOT_NULL(entry);
  int64_t value = -1;
  bool zero =
      entry->n_out == 1 && poly_uop_const_i64(entry->out_rngs[0], &value) == 0 && value == 0;
  poly_indexing_ctx_destroy(ictx);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(zero);
  PASS();
}

TEST(uop, indexing_owner_scalar_contiguous_is_staged) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop1(
      ctx, POLY_OP_CONTIGUOUS, POLY_FLOAT32, poly_uop_const_float(ctx, 1.0), poly_arg_none()
  );
  PolyUOp *result = poly_run_rangeify(ctx, poly_uop_sink1(ctx, x), false);
  ASSERT_NOT_NULL(result);
  bool staged = result->src[0]->op == POLY_OP_STAGE && result->src[0]->n_src == 1;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(staged);
  PASS();
}

TEST(uop, indexing_owner_consumer_map_deduplicates_edges) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *y = poly_uop_add(ctx, x, x);
  PolyIndexingCtx *ictx = poly_indexing_ctx_new(ctx);
  ictx->consumer_map = poly_consumer_map_build(ctx, poly_uop_sink1(ctx, y));
  PolyConsumerList *consumers = poly_consumer_map_get(ictx->consumer_map, x);
  ASSERT_NOT_NULL(consumers);
  int count = consumers->count;
  ASSERT_PTR_EQ(consumers->items[0], y);
  poly_indexing_ctx_destroy(ictx);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(count, 1);
  PASS();
}

TEST(uop, function_gradient_recovers_argument_shape_from_flat_param) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t dims[] = {2, 3};
  PolyUOp *buf = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 6, POLY_DEVICE_CPU);
  PolyUOp *x = poly_uop_reshape(ctx, buf, dims, 2);
  PolyUOp *out = gradient_function_square(ctx, x, false), *grad = NULL;
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, out, x, &x, 1, &grad), 0);
  ASSERT_NOT_NULL(grad);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, grad), 2);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(ctx, grad)[0], 2);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(ctx, grad)[1], 3);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, function_gradient_captures_free_variables_before_numbered_params) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  PolyUOp *p = poly_uop_param(ctx, 0, x), *v[2], *g;
  for (int i = 0; i < 2; i++) {
    PolyUOp *s = poly_uop_variable(
        ctx, i ? "a" : "b", poly_arg_int(1), poly_arg_int(6), POLY_WEAKINT, 1, false
    );
    v[i] = poly_uop_bind(ctx, s, 2 + i);
  }
  PolyUOp *value =
      poly_uop_sub(ctx, poly_uop_cast(ctx, v[0], x->dtype), poly_uop_cast(ctx, v[1], x->dtype));
  PolyUOp *scale =
      poly_uop_expand(ctx, poly_uop_reshape(ctx, value, (int64_t[]){1}, 1), (int64_t[]){2}, 1);
  PolyUOp *body =
      poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, poly_uop_mul(ctx, p, scale), poly_arg_none());
  PolyCallInfo info = {0};
  PolyUOp *f = poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, x, poly_arg_call_info(&info));
  PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, f, poly_arg_int(0));
  int rc = poly_uop_grad_many(ctx, out, x, &x, 1, &g);
  bool matched = !rc && g && g->op == POLY_OP_GETTUPLE && g->src[0]->n_src == 4 &&
                 g->src[0]->src[1] == v[0] && g->src[0]->src[2] == v[1] && g->src[0]->src[3] == x;
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(rc, 0);
  ASSERT_TRUE(matched);
  PASS();
}

TEST(uop, graph_owner_function_compaction_failure_preserves_outputs) {
  /* Only precompiled calls also substitute saved forward outputs. */
  for (int pre = 0; pre < 2; pre++)
    for (int fail = 0; fail <= pre; fail++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
      PolyUOp *out = gradient_function_square(ctx, x, pre);
      PolyUOp *seed = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
      PolyUOp *grad = seed;
      uint8_t present = 7;
      poly_uop_test_substitute_fail_after(fail);
      int rc = poly_uop_grad_many_ex(ctx, out, seed, &x, 1, &grad, &present);
      poly_uop_test_substitute_fail_after(-1);
      ASSERT_INT_EQ(rc, -1);
      ASSERT_PTR_EQ(grad, seed);
      ASSERT_INT_EQ(present, 7);
      ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, out, seed, &x, 1, &grad, &present), 0);
      ASSERT_INT_EQ(grad->op, POLY_OP_GETTUPLE);
      ASSERT_INT_EQ(present, 1);
      poly_ctx_destroy(ctx);
    }
  PASS();
}

TEST(uop, graph_owner_function_deviceless_gradient_stays_inline) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  PolyUOp *out = gradient_function_square(ctx, x, false);
  int64_t shape[] = {2};
  PolyUOp *value =
      poly_uop_add(ctx, poly_uop_const_float(ctx, 2.0), poly_uop_const_float(ctx, 3.0));
  PolyUOp *seed = poly_uop_expand(ctx, value, shape, 1);
  PolyUOp *grad = NULL;
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, out, seed, &x, 1, &grad), 0);
  ASSERT_INT_EQ(grad->op, POLY_OP_GETTUPLE);
  PolyUOp *backward = grad->src[0];
  ASSERT_INT_EQ(backward->op, POLY_OP_FUNCTION);
  ASSERT_INT_EQ(backward->n_src, 2);
  ASSERT_PTR_EQ(backward->src[1], x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, graph_owner_function_shape_failure_is_retryable) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *param = poly_uop_param(ctx, 0, n);
  PolyUOp *k =
      poly_uop_variable(ctx, "k", poly_arg_int(2), poly_arg_int(5), POLY_WEAKINT, 1, false);
  PolyUOp *dims[] = {param, poly_uop_add(ctx, k, param)};
  PolyUOp *value = poly_uop_expand_symbolic(ctx, poly_uop_const_float(ctx, 1.0), dims, 2);
  PolyUOp *body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, value, poly_arg_none());
  PolyCallInfo info = {.name = "dynamic"};
  PolyUOp *function =
      poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, n, poly_arg_call_info(&info));
  PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, POLY_FLOAT32, function, poly_arg_int(0));
  ASSERT_INT_EQ(poly_uop_ndim(ctx, value), 2);
  poly_uop_test_substitute_fail_after(0);
  int ndim = poly_uop_ndim(ctx, out);
  poly_uop_test_substitute_fail_after(-1);
  ASSERT_INT_EQ(ndim, -1);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, out), 2);
  ASSERT_PTR_EQ(poly_uop_shape_dim(ctx, out, 0), n);
  ASSERT_PTR_EQ(poly_uop_shape_dim(ctx, out, 1), poly_uop_add(ctx, k, n));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, graph_owner_permute_shape_rejects_partial_and_duplicate_axes) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t dims[] = {2, 3};
  PolyUOp *x = poly_uop_expand(ctx, poly_uop_const_float(ctx, 1.0), dims, 2);
  int64_t axes[] = {0, 0};
  for (int n = 1; n <= 2; n++) {
    PolyUOp *order = poly_uop_static_shape_arg(ctx, axes, n);
    PolyUOp *bad = poly_uop2(ctx, POLY_OP_PERMUTE, x->dtype, x, order, poly_arg_none());
    ASSERT_NOT_NULL(bad);
    ASSERT_FALSE(poly_type_verify_tensor(ctx, bad));
    ASSERT_INT_EQ(poly_uop_ndim(ctx, bad), -1);
  }
  PolyUOp *scalar = poly_uop_const_float(ctx, 1.0);
  PolyUOp *empty = poly_uop2(
      ctx, POLY_OP_PERMUTE, scalar->dtype, scalar, poly_uop_static_shape_arg(ctx, NULL, 0),
      poly_arg_none()
  );
  ASSERT_INT_EQ(poly_uop_ndim(ctx, empty), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, graph_owner_flip_shape_requires_rank_matched_boolean_axes) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t dims[] = {2, 3}, axes[] = {0, 2};
  PolyUOp *x = poly_uop_expand(ctx, poly_uop_const_float(ctx, 1.0), dims, 2);
  for (int n = 1; n <= 2; n++) {
    PolyUOp *bad = poly_uop1(ctx, POLY_OP_FLIP, x->dtype, x, poly_arg_int_tuple(axes, n));
    ASSERT_INT_EQ(poly_uop_ndim(ctx, bad), -1);
  }
  axes[1] = 1;
  PolyUOp *valid = poly_uop1(ctx, POLY_OP_FLIP, x->dtype, x, poly_arg_int_tuple(axes, 2));
  ASSERT_INT_EQ(poly_uop_ndim(ctx, valid), 2);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(ctx, valid)[1], 3);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, graph_owner_flatten_preserves_symbolic_product) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *two = poly_uop_const_int(ctx, 2);
  PolyUOp *dims[] = {n, two};
  PolyUOp *x = poly_uop_expand_symbolic(ctx, poly_uop_const_float(ctx, 1.0), dims, 2);
  PolyUOp *flat = poly_uop_flatten(ctx, x);
  ASSERT_NOT_NULL(flat);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, flat), 1);
  PolyUOp *expected = poly_uop_mul(ctx, n, two);
  ASSERT_PTR_EQ(poly_uop_shape_dim(ctx, flat, 0), expected);
  ASSERT_PTR_EQ(poly_uop_flatten(ctx, flat), flat);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, graph_owner_unshard_dtype_follows_replaced_source) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *before = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *after = poly_test_buffer(ctx, POLY_INT64, 2);
  PolyUOp *range = poly_uop_range(ctx, 2, -1, POLY_AXIS_DEVICE);
  int64_t axis = 0;
  PolyUOp *u = poly_uop_unshard(ctx, before, &axis, &range, 1);
  ASSERT_NOT_NULL(u);
  PolyUOp *sources[] = {after, range};
  PolyDType inferred = POLY_VOID;
  ASSERT_TRUE(poly_dtype_from_uop(u->op, sources, 2, u->arg, u->dtype, &inferred));
  ASSERT_TRUE(poly_dtype_eq(inferred, POLY_INT64));
  ASSERT_TRUE(poly_dtype_eq(poly_uop_rebuild_dtype(u, sources), POLY_INT64));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, graph_owner_function_precompiled_gradient_reuses_forward) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  PolyUOp *seed = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  PolyUOp *p = poly_uop_param(ctx, 0, x);
  PolyUOp *exp = poly_uop1(ctx, POLY_OP_EXP2, x->dtype, p, poly_arg_none());
  PolyUOp *body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, exp, poly_arg_none());
  for (int flags = 0; flags < 4; flags++) {
    PolyCallInfo info = {
        .name = "exp2", .precompile = flags & 1, .precompile_backward = (flags & 2) != 0};
    PolyUOp *fn = poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, x, poly_arg_call_info(&info));
    PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, fn, poly_arg_int(0));
    PolyUOp *grad = NULL;
    ASSERT_INT_EQ(poly_uop_grad_many(ctx, out, seed, &x, 1, &grad), 0);
    ASSERT_NOT_NULL(grad);
    ASSERT_INT_EQ(grad->op, POLY_OP_GETTUPLE);
    PolyUOp *back = grad->src[0];
    ASSERT_INT_EQ(back->op, POLY_OP_FUNCTION);
    ASSERT_INT_EQ(back->arg.call_info->precompile, info.precompile_backward);
    ASSERT_FALSE(back->arg.call_info->precompile_backward);
    /* d exp2(x) only needs the result and the seed. Slots compact in order. */
    ASSERT_INT_EQ(back->n_src, 3);
    ASSERT_PTR_EQ(back->src[1], info.precompile ? seed : x);
    ASSERT_PTR_EQ(back->src[2], info.precompile ? out : seed);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, graph_owner_function_unsupported_gradient_flags_fail_closed) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  PolyUOp *plain = gradient_function_square(ctx, x, false)->src[0];
  PolyUOp *seed = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  for (int kind = 0; kind < 2; kind++) {
    PolyCallInfo info = {.name = "unsupported", .has_aux = kind == 0, .has_grad_fxn = kind == 1};
    PolyUOp *fn = poly_uop(
        ctx, POLY_OP_FUNCTION, POLY_VOID, plain->src, plain->n_src, poly_arg_call_info(&info)
    );
    PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, fn, poly_arg_int(0));
    PolyUOp *grad = seed;
    uint8_t present = 7;
    ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, out, seed, &x, 1, &grad, &present), -1);
    ASSERT_PTR_EQ(grad, seed);
    ASSERT_INT_EQ(present, 7);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, gradient_owner_copy_returns_to_source_device) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *source = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *seed = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyUOp *dest = poly_uop_device_uop_cached(ctx, seed, NULL);
  PolyUOp *copied = poly_uop_copy_to_device(ctx, source, dest);
  PolyUOp *grad = NULL;
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, copied, seed, &source, 1, &grad), 0);
  ASSERT_NOT_NULL(grad);
  ASSERT_INT_EQ(grad->op, POLY_OP_COPY);
  ASSERT_PTR_EQ(grad->src[0], seed);
  ASSERT_PTR_EQ(
      poly_uop_device_uop_cached(ctx, grad, NULL), poly_uop_device_uop_cached(ctx, source, NULL)
  );
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, gradient_owner_target_identity_does_not_differentiate_target) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_const_float(ctx, 2.0);
  PolyUOp *seed = poly_uop_const_float(ctx, 3.0);
  PolyUOp *targets[] = {
      poly_uop_detach(ctx, x),
      poly_uop1(ctx, POLY_OP_CUSTOM, POLY_FLOAT32, x, poly_arg_none()),
  };
  for (int i = 0; i < 2; i++) {
    PolyUOp *grad = NULL;
    uint8_t present = 0;
    ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, targets[i], seed, &targets[i], 1, &grad, &present), 0);
    ASSERT_INT_EQ(present, 1);
    ASSERT_PTR_EQ(grad, seed);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

extern void poly_test_grad_target_walk_fail_alloc(bool fail);

TEST(uop, gradient_owner_target_walk_failure_is_not_zero_gradient) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_const_float(ctx, 2.0), *seed = poly_uop_const_float(ctx, 3.0);
  PolyUOp *root = poly_uop_mul(ctx, x, x);
  PolyUOp *grad = seed;
  uint8_t present = 7;
  size_t scratch_before = poly_arena_used(ctx->scratch);
  poly_test_grad_target_walk_fail_alloc(true);
  int rc = poly_uop_grad_many_ex(ctx, root, seed, &x, 1, &grad, &present);
  poly_test_grad_target_walk_fail_alloc(false);
  ASSERT_INT_EQ(rc, -1);
  ASSERT_PTR_EQ(grad, seed);
  ASSERT_INT_EQ(present, 7);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);
  ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, root, seed, &x, 1, &grad, &present), 0);
  ASSERT_NOT_NULL(grad);
  ASSERT_INT_EQ(present, 1);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, gradient_owner_tuple_accumulation_preserves_noop_slots) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_const_float(ctx, 2.0), *seed = poly_uop_const_float(ctx, 3.0);
  PolyUOp *noop = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *pair = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, x, x, poly_arg_none());
  PolyUOp *root = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, pair, pair, poly_arg_none());
  PolyUOp *left = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, seed, noop, poly_arg_none());
  PolyUOp *right = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, noop, seed, poly_arg_none());
  PolyUOp *initial = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, left, right, poly_arg_none());
  PolyUOp *grad = NULL;
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, root, initial, &x, 1, &grad), 0);
  ASSERT_NOT_NULL(grad);
  ASSERT_INT_EQ(grad->op, POLY_OP_ADD);
  ASSERT_PTR_EQ(grad->src[0], seed);
  ASSERT_PTR_EQ(grad->src[1], seed);
  /* Same-slot contributions add; two absent slots stay absent. */
  initial = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, left, left, poly_arg_none());
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, root, initial, &x, 1, &grad), 0);
  ASSERT_INT_EQ(grad->op, POLY_OP_ADD);
  ASSERT_PTR_EQ(grad->src[0], seed);
  ASSERT_PTR_EQ(grad->src[1], seed);
  PolyUOp *empty = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, noop, noop, poly_arg_none());
  initial = poly_uop2(ctx, POLY_OP_TUPLE, POLY_VOID, empty, empty, poly_arg_none());
  uint8_t present = 1;
  ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, root, initial, &x, 1, &grad, &present), 0);
  ASSERT_INT_EQ(present, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, gradient_owner_reshape_gradient_preserves_symbolic_dimension) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *one = poly_uop_const(ctx, poly_arg_int(1), POLY_WEAKINT);
  PolyUOp *x = poly_uop_expand_symbolic(ctx, poly_uop_const_float(ctx, 2.0), &n, 1);
  PolyUOp *shape[] = {one, n};
  PolyUOp *root = poly_uop_reshape_symbolic(ctx, x, shape, 2);
  PolyUOp *seed = poly_uop_expand_symbolic(ctx, poly_uop_const_float(ctx, 3.0), shape, 2);
  PolyUOp *grad = NULL;
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, root, seed, &x, 1, &grad), 0);
  ASSERT_NOT_NULL(grad);
  ASSERT_INT_EQ(grad->op, POLY_OP_RESHAPE);
  ASSERT_PTR_EQ(grad->src[0], seed);
  ASSERT_PTR_EQ(poly_uop_shape_dim(ctx, grad, 0), n);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, typed_param_bounds_long_repr) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  char decimal[601];
  memset(decimal, '9', sizeof(decimal) - 1);
  decimal[sizeof(decimal) - 1] = '\0';
  PolyInt value;
  poly_int_init(&value);
  ASSERT_TRUE(poly_int_from_decimal(&value, decimal));
  PolyUOp *v = poly_uop_variable(
      ctx, "long_bound", poly_arg_int(0), poly_int_as_arg(&value), POLY_WEAKINT, 1, false
  );
  ASSERT_NOT_NULL(v);
  poly_int_free(&value);
  char *text = poly_uop_str(v);
  ASSERT_NOT_NULL(text);
  ASSERT_TRUE(strstr(text, decimal) != NULL);
  ASSERT_TRUE(strstr(text, "name='long_bound'") != NULL);
  ASSERT_TRUE(text[strlen(text) - 1] == ')');
  free(text);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, typed_param_bounds_symbolic_consumers) {
  PolyCtx *ctx = poly_ctx_new();
  uint32_t lo[] = {0, 0x80000000}, hi[] = {UINT32_MAX, UINT32_MAX}, mid[] = {2, 0x80000000};
  PolyArg upper = poly_arg_bigint(1, hi, 2);
  PolyUOp *point = poly_uop_variable(ctx, "point", upper, upper, POLY_UINT64, 1, true);
  PolyUOp *range =
      poly_uop_variable(ctx, "range", poly_arg_bigint(1, lo, 2), upper, POLY_UINT64, 1, true);
  PolyUOp *c = poly_uop_const(ctx, poly_arg_bigint(1, mid, 2), POLY_UINT64);
  PolyUOp *maximum = poly_uop_alu2(ctx, POLY_OP_MAX, range, c);
  PolyUOp *p = poly_graph_rewrite(ctx, point, poly_symbolic());
  PolyUOp *m = poly_graph_rewrite(ctx, maximum, poly_symbolic());
  bool correct =
      p->op == POLY_OP_CONST && poly_arg_python_numeric_eq(p->arg, upper) && m->op == POLY_OP_MAX;
  if (!correct)
    fprintf(
        stderr, "typed bounds: point=%s maximum=%s\n", poly_op_name(p->op), poly_op_name(m->op)
    );
  PolyUOp *source = poly_test_program_param(ctx, POLY_UINT64, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *load = poly_uop1(
      ctx, POLY_OP_LOAD, POLY_UINT64, poly_uop_index(ctx, source, &zero, 1), poly_arg_none()
  );
  PolyUOp *temporary = poly_uop_variable_like_bounds(ctx, "temporary", load);
  correct &= temporary && poly_arg_python_numeric_eq(temporary->arg.param->max_val, upper);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

/* uop/ops.py:ParamArg.vmin_vmax keeps Python scalar values independently of
 * dtype. Arena ownership replaces Python's immutable integer object owner. */
TEST(uop, typed_param_bounds_identity_and_ownership) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *fraction = poly_uop_variable(
      ctx, "fraction", poly_arg_float(.25), poly_arg_float(.75), POLY_FLOAT32, 1, true
  );
  ASSERT_NOT_NULL(fraction);
  ASSERT_TRUE(fraction->arg.param->min_val.kind == POLY_ARG_FLOAT);
  ASSERT_TRUE(fraction->arg.param->min_val.f == .25);
  PolyUOp *copy = poly_uop_variable_like_bounds(ctx, "copy", fraction);
  ASSERT_NOT_NULL(copy);
  ASSERT_TRUE(poly_arg_eq(copy->arg.param->min_val, fraction->arg.param->min_val));
  ASSERT_TRUE(poly_arg_eq(copy->arg.param->max_val, fraction->arg.param->max_val));
  PolyUOp *a =
      poly_uop_variable(ctx, "key", poly_arg_int(0), poly_arg_int(1), POLY_FLOAT32, 1, true);
  PolyUOp *b =
      poly_uop_variable(ctx, "key", poly_arg_float(-0.), poly_arg_float(1.), POLY_FLOAT32, 1, true);
  ASSERT_PTR_EQ(a, b);
  uint32_t limbs[] = {0, 0, 0, 0, 4}; /* 2**130 */
  PolyArg huge = poly_arg_bigint(1, limbs, 5);
  PolyUOp *wide = poly_uop_variable(ctx, "wide", huge, huge, POLY_WEAKINT, 1, true);
  ASSERT_NOT_NULL(wide);
  poly_uop_retain(ctx, wide);
  limbs[4] = 8;
  PolyUOp *other = poly_uop_variable(ctx, "wide", huge, huge, POLY_WEAKINT, 1, true);
  ASSERT_TRUE(other != wide);
  poly_ctx_collect(ctx);
  char *decimal = poly_arg_integer_to_decimal(wide->arg.param->min_val);
  ASSERT_STR_EQ(decimal, "1361129467683753853853498429727072845824");
  free(decimal);
  copy = poly_uop_variable_like_bounds(ctx, "wide_copy", wide);
  ASSERT_NOT_NULL(copy);
  ASSERT_TRUE(poly_arg_eq(wide->arg.param->min_val, copy->arg.param->min_val));
  poly_uop_release(ctx, wide);
  ASSERT_TRUE(
      poly_uop_variable(
          ctx, "bad", poly_arg_float(NAN), poly_arg_float(1), POLY_FLOAT32, 1, true
      ) == NULL
  );
  ASSERT_TRUE(
      poly_uop_variable(ctx, "bad", poly_arg_float(2), poly_arg_float(1), POLY_FLOAT32, 1, true) ==
      NULL
  );
  poly_ctx_destroy(ctx);
  PASS();
}

typedef struct {
  int reads;
  bool fail;
} ReadbackProbe;

static int readback_probe_copyout(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    void *userdata
) {
  ReadbackProbe *probe = userdata;
  probe->reads++;
  if (probe->fail) return -1;
  memcpy(dst->ptr, src->ptr, nbytes);
  return 0;
}

/* device.py:Buffer.as_memoryview copies to caller-owned temporary storage;
 * reading does not attach a permanent CPU allocation to the source Buffer. */
TEST(uop, buffer_read_is_copyout_without_retained_host_shadow) {
  PolyCtx *ctx = poly_ctx_new();
  ReadbackProbe probe = {0};
  PolyAllocator allocator = {.copy_out = readback_probe_copyout, .dev_ctx = &probe};
  float data[4] = {1, 2, 3, 4}, output[4] = {0};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyBuffer handle = {
      .ptr = data,
      .nbytes = sizeof(data),
      .device = POLY_DEVICE_CUDA,
      .allocator = &allocator,
      .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, buf, &handle), 0);
  PolyBuffer *before = poly_buffer_get(ctx, buf);
  bool ok = true;
  for (int i = 0; i < 3; i++) {
    ok = ok && poly_buffer_read(ctx, buf, output, sizeof(output)) == 0 &&
         memcmp(data, output, sizeof(data)) == 0 && before == poly_buffer_get(ctx, buf) &&
         before->src == NULL;
  }
  PolyCtxStats stats;
  poly_ctx_stats(ctx, &stats);
  ok = ok && probe.reads == 3 && stats.buffer_read_count == 3 &&
       stats.buffer_owned_source_bytes == 0;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, buffer_read_validates_extent_before_transfer_or_allocation) {
  PolyCtx *ctx = poly_ctx_new();
  ReadbackProbe probe = {0};
  PolyAllocator allocator = {.copy_out = readback_probe_copyout, .dev_ctx = &probe};
  float data[4] = {1, 2, 3, 4}, output[5] = {9, 9, 9, 9, 9};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyBuffer handle = {
      .ptr = data,
      .nbytes = sizeof(data),
      .device = POLY_DEVICE_CUDA,
      .allocator = &allocator,
      .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, buf, &handle), 0);
  bool ok = poly_buffer_read(ctx, buf, output, 0) == -1 &&
            poly_buffer_read(ctx, buf, output, sizeof(output)) == -1 && probe.reads == 0 &&
            poly_buffer_get(ctx, buf)->src == NULL && output[0] == 9;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, buffer_read_failure_and_partial_read_preserve_residency) {
  PolyCtx *ctx = poly_ctx_new();
  ReadbackProbe probe = {.fail = true};
  PolyAllocator allocator = {.copy_out = readback_probe_copyout, .dev_ctx = &probe};
  float data[4] = {1, 2, 3, 4}, output[2] = {9, 9};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyBuffer handle = {
      .ptr = data,
      .nbytes = sizeof(data),
      .device = POLY_DEVICE_CUDA,
      .allocator = &allocator,
      .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, buf, &handle), 0);
  bool ok = poly_buffer_read(ctx, buf, output, sizeof(output)) == -1 && output[0] == 9 &&
            poly_buffer_get(ctx, buf)->src == NULL;
  probe.fail = false;
  ok = ok && poly_buffer_read(ctx, buf, output, sizeof(output)) == 0 && output[0] == 1 &&
       output[1] == 2 && poly_buffer_get(ctx, buf)->src == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, buffer_read_preserves_explicit_mirror_and_uses_authoritative_storage) {
  PolyCtx *ctx = poly_ctx_new();
  ReadbackProbe probe = {0};
  PolyAllocator allocator = {.copy_out = readback_probe_copyout, .dev_ctx = &probe};
  float data[4] = {1, 2, 3, 4}, output[4] = {0};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyBuffer handle = {
      .ptr = data,
      .nbytes = sizeof(data),
      .device = POLY_DEVICE_CUDA,
      .allocator = &allocator,
      .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, buf, &handle), 0);
  PolyBuffer *mirror = NULL;
  ASSERT_INT_EQ(poly_buffer_ensure_host_current(ctx, buf, &mirror), 0);
  ASSERT_NOT_NULL(mirror);
  PolyBuffer *cur = poly_buffer_get(ctx, buf);
  data[0] = 5;
  ASSERT_INT_EQ(poly_buffer_mark_residency_written(ctx, buf, POLY_DEVICE_CUDA), 0);
  bool ok = poly_buffer_read(ctx, buf, output, sizeof(output)) == 0 && output[0] == 5 &&
            cur->src == mirror && !mirror->valid && ((float *)mirror->ptr)[0] == 1;
  ((float *)mirror->ptr)[0] = 7;
  ASSERT_INT_EQ(poly_buffer_mark_host_written(ctx, buf), 0);
  ok = ok && poly_buffer_read(ctx, buf, output, sizeof(output)) == 0 && output[0] == 7 &&
       !cur->valid && cur->src == mirror && probe.reads == 2;
  mirror->valid = false;
  ok = ok && poly_buffer_read(ctx, buf, output, sizeof(output)) == -1 && probe.reads == 2;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, buffer_copyout_rejects_invalid_extent_before_transfer) {
  PolyCtx *ctx = poly_ctx_new();
  ReadbackProbe probe = {0};
  PolyAllocator allocator = {.copy_out = readback_probe_copyout, .dev_ctx = &probe};
  float data[5] = {1, 2, 3, 4, 5}, output[5] = {0};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyBuffer handle = {
      .ptr = data,
      .nbytes = 4 * sizeof(float),
      .device = POLY_DEVICE_CUDA,
      .allocator = &allocator,
      .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, buf, &handle), 0);
  bool ok = poly_buffer_copyout(ctx, buf, output, sizeof(output)) == -1 &&
            poly_buffer_copyout(ctx, buf, output, 0) == -1 && probe.reads == 0;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, buffer_copyin_rejects_missing_transfer_operation) {
  PolyCtx *ctx = poly_ctx_new();
  PolyAllocator allocator = {0};
  float data[4] = {1, 2, 3, 4}, input[4] = {5, 6, 7, 8};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyBuffer handle = {
      .ptr = data,
      .nbytes = sizeof(data),
      .device = POLY_DEVICE_CUDA,
      .allocator = &allocator,
      .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, buf, &handle), 0);
  int rc = poly_buffer_copyin(ctx, buf, input, sizeof(input));
  bool ok = rc == -1 && data[0] == 1 && poly_buffer_get(ctx, buf)->valid;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, buffer_copyout_rejects_missing_transfer_operation) {
  PolyCtx *ctx = poly_ctx_new();
  PolyAllocator allocator = {0};
  float data[4] = {1, 2, 3, 4}, output[4] = {0};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyBuffer handle = {
      .ptr = data,
      .nbytes = sizeof(data),
      .device = POLY_DEVICE_CUDA,
      .allocator = &allocator,
      .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, buf, &handle), 0);
  int rc = poly_buffer_copyout(ctx, buf, output, sizeof(output));
  bool ok = rc == -1 && output[0] == 0;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

#ifdef POLY_TESTING
extern void poly_test_buffer_handle_fail_after(int count);
extern void poly_test_range_alloc_fail_after(int count);

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
TEST(uop, range_cache_allocation_failure_never_returns_empty_or_writes_past_capacity) {
  bool ok = true;
  for (int ended = 0; ended < 2; ended++) {
    for (int membership = 0; membership < 2; membership++) {
      for (int fail_after = 0; fail_after < 5; fail_after++) {
        pid_t child = fork();
        ASSERT_TRUE(child >= 0);
        if (child == 0) {
          struct rlimit no_core = {0, 0};
          (void)setrlimit(RLIMIT_CORE, &no_core);
          PolyCtx *ctx = poly_ctx_new();
          PolyUOp *ranges[5], *out[5];
          for (int i = 0; i < 5; i++) {
            ranges[i] = poly_uop1(
                ctx, POLY_OP_RANGE, POLY_INT32, poly_uop_const_int(ctx, 8),
                poly_arg_range(i, POLY_AXIS_REDUCE)
            );
            if (poly_uop_ranges(ctx, ranges[i], out, 5) != 1) _exit(2);
          }
          PolyUOp *root;
          if (ended) {
            PolyUOp *src[6] = {poly_uop_const_int(ctx, 8)};
            for (int i = 0; i < 5; i++)
              src[i + 1] = ranges[i];
            root = poly_uop(ctx, POLY_OP_END, POLY_INT32, src, 6, poly_arg_none());
          } else {
            root = poly_uop_sink_n(ctx, ranges, 5);
          }
          /* Sources are cached: inject each owner allocation, including the
           * fifth RANGE's growth. Failure must not return a valid-looking
           * empty set/membership answer (hashmap's existing fatal-OOM policy). */
          poly_test_range_alloc_fail_after(fail_after);
          if (membership)
            (void)poly_uop_in_ranges(ctx, root, ranges[0]);
          else
            (void)poly_uop_ranges(ctx, root, out, 5);
          poly_test_range_alloc_fail_after(-1);
          poly_ctx_destroy(ctx);
          _exit(3);
        }
        int status = 0;
        bool waited = waitpid(child, &status, 0) == child;
        ok = waited && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && ok;
      }
    }
  }
  ASSERT_TRUE(ok);
  PASS();
}
#endif

static void replacement_count_free(const PolyBuffer *buffer, void *arg) {
  (void)buffer;
  (*(int *)arg)++;
}

static void *replacement_no_alloc(size_t nbytes, void *arg) {
  (void)nbytes;
  (void)arg;
  /* Reading already attached storage must not allocate it again. */
  return NULL;
}

/* Storage ownership fixtures need a host-addressable backend shared by native
 * and Wasm, not native CPU compiler support. */
static bool replacement_preserves_old(int operation, bool with_view) {
  PolyCtx *ctx = poly_ctx_new();
  int frees = 0;
  PolyAllocator allocator = {
      .alloc = replacement_no_alloc,
      .free = replacement_count_free,
      .dev_ctx = &frees,
      .host_addressable = true};
  float old_data[4] = {1, 2, 3, 4}, new_data[4] = {5, 6, 7, 8};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  poly_uop_retain(ctx, buf);
  PolyBuffer old = {
      .ptr = old_data,
      .nbytes = sizeof(old_data),
      .device = POLY_DEVICE_INTERP,
      .owned = true,
      .valid = true,
      .allocator = &allocator};
  poly_buffer_adopt(ctx, buf, &old);
  PolyBuffer *before = poly_buffer_get(ctx, buf);
  PolyBuffer *view = NULL;
  PolyUOp *cast = NULL;
  if (with_view) {
    cast = poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT32, buf, poly_arg_none());
    view = poly_uop_buffer_handle(ctx, cast);
  }
  PolyBuffer candidate = old;
  candidate.ptr = new_data;
  if (!with_view) poly_test_buffer_handle_fail_after(0);
  int rc = operation == 0
               ? poly_buffer_set(ctx, buf, new_data, sizeof(new_data), POLY_DEVICE_INTERP)
           : operation == 1 ? poly_buffer_attach(ctx, buf, &candidate)
                            : poly_buffer_adopt(ctx, buf, &candidate);
  poly_test_buffer_handle_fail_after(-1);
  bool preserved = rc == -1 && frees == 0 && poly_buffer_get(ctx, buf) == before;
  if (preserved)
    preserved = before->ptr == old_data && old_data[2] == 3 &&
                (!with_view || (view && view->base == before));
  if (preserved) {
    float readback[4] = {0};
    preserved = poly_buffer_read(ctx, with_view ? cast : buf, readback, sizeof(readback)) == 0 &&
                memcmp(readback, old_data, sizeof(readback)) == 0;
  }
  /* The red set case leaves a freed map value. Remove only that dangling
   * entry so teardown does not hide the original replacement failure. */
  if (frees && !with_view && operation == 0)
    poly_map_remove(ctx->buffers, poly_ptr_hash(buf), buf, poly_ptr_eq);
  if (preserved) {
    /* Unretained view metadata is collectible; the retained BUFFER keeps
     * the old binding alive. Retrying must transfer ownership only now. */
    if (with_view) preserved = poly_ctx_collect(ctx) == 0;
    rc = operation == 0 ? poly_buffer_set(ctx, buf, new_data, sizeof(new_data), POLY_DEVICE_INTERP)
         : operation == 1 ? poly_buffer_attach(ctx, buf, &candidate)
                          : poly_buffer_adopt(ctx, buf, &candidate);
    PolyBuffer *after = poly_buffer_get(ctx, buf);
    preserved = preserved && rc == 0 && frees == 1 && after && after->ptr == new_data;
  }
  poly_ctx_destroy(ctx);
  return preserved && frees == (operation == 2 ? 2 : 1);
}

TEST(uop, buffer_set_allocation_failure_preserves_storage) {
  ASSERT_TRUE(replacement_preserves_old(0, false));
  PASS();
}

TEST(uop, buffer_attach_allocation_failure_preserves_storage) {
  ASSERT_TRUE(replacement_preserves_old(1, false));
  PASS();
}

TEST(uop, buffer_adopt_allocation_failure_preserves_storage) {
  ASSERT_TRUE(replacement_preserves_old(2, false));
  PASS();
}

TEST(uop, buffer_replacement_preserves_live_views) {
  for (int operation = 0; operation < 3; operation++)
    ASSERT_TRUE(replacement_preserves_old(operation, true));
  PASS();
}

TEST(uop, buffer_host_constructor_rejects_attachment_failure) {
  PolyCtx *ctx = poly_ctx_new();
  float data[4] = {0};
  int64_t dims[] = {4};
  poly_test_buffer_handle_fail_after(0);
  PolyUOp *buf =
      poly_buffer_from_host(ctx, data, sizeof(data), poly_dtype_id_by_name("float32"), dims, 1);
  poly_test_buffer_handle_fail_after(-1);
  bool rejected = buf == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(uop, buffer_initial_attachment_failure_keeps_caller_ownership) {
  for (int operation = 0; operation < 3; operation++) {
    PolyCtx *ctx = poly_ctx_new();
    int frees = 0;
    PolyAllocator allocator = {.free = replacement_count_free, .dev_ctx = &frees};
    float data[4] = {0};
    PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
    PolyBuffer candidate = {
        .ptr = data,
        .nbytes = sizeof(data),
        .device = POLY_DEVICE_INTERP,
        .owned = true,
        .valid = true,
        .allocator = &allocator};
    poly_test_buffer_handle_fail_after(0);
    int rc = operation == 0   ? poly_buffer_set(ctx, buf, data, sizeof(data), POLY_DEVICE_INTERP)
             : operation == 1 ? poly_buffer_attach(ctx, buf, &candidate)
                              : poly_buffer_adopt(ctx, buf, &candidate);
    poly_test_buffer_handle_fail_after(-1);
    bool unpublished = rc == -1 && !poly_buffer_get(ctx, buf);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(unpublished);
    ASSERT_INT_EQ(frees, 0);
  }
  PASS();
}

TEST(uop, buffer_replacement_rejects_storage_and_multibuffer_aliases) {
  for (int alias = 0; alias < 3; alias++) {
    PolyCtx *ctx = poly_ctx_new();
    int frees = 0;
    float data[4] = {1, 2, 3, 4}, next[4] = {5, 6, 7, 8};
    PolyAllocator allocator = {
        .alloc = replacement_no_alloc,
        .free = replacement_count_free,
        .dev_ctx = &frees,
        .host_addressable = true};
    PolyBuffer owned = {
        .ptr = data,
        .nbytes = sizeof(data),
        .device = POLY_DEVICE_INTERP,
        .owned = true,
        .valid = true,
        .allocator = &allocator};
    PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
    ASSERT_INT_EQ(poly_buffer_adopt(ctx, buf, &owned), 0);
    PolyBuffer *before = poly_buffer_get(ctx, buf);
    if (alias == 1) {
      PolyUOp *stack = poly_uop1(ctx, POLY_OP_MSTACK, POLY_FLOAT32, buf, poly_arg_none());
      ASSERT_NOT_NULL(poly_uop_buffer_handle(ctx, stack));
    } else if (alias == 2) {
      PolyUOp *other = poly_test_buffer(ctx, POLY_FLOAT32, 3);
      PolyBuffer view = owned;
      view.ptr = data + 1;
      view.nbytes = 3 * sizeof(float);
      ASSERT_INT_EQ(poly_buffer_attach(ctx, other, &view), 0);
    }
    int rc = poly_buffer_set(ctx, buf, alias == 0 ? data : next, sizeof(data), POLY_DEVICE_INTERP);
    bool preserved = rc == -1 && frees == 0 && poly_buffer_get(ctx, buf) == before;
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(preserved);
    ASSERT_INT_EQ(frees, 1);
  }
  PASS();
}

TEST(uop, buffer_replacement_retires_the_complete_owned_chain) {
  PolyCtx *ctx = poly_ctx_new();
  int frees = 0;
  float data[2] = {1, 2}, source[2] = {3, 4}, next[2] = {5, 6};
  PolyAllocator allocator = {
      .free = replacement_count_free, .dev_ctx = &frees, .host_addressable = true};
  PolyBuffer owned = {
      .ptr = data,
      .nbytes = sizeof(data),
      .device = POLY_DEVICE_INTERP,
      .owned = true,
      .valid = true,
      .allocator = &allocator};
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  ASSERT_INT_EQ(poly_buffer_adopt(ctx, buf, &owned), 0);
  PolyBuffer *before = poly_buffer_get(ctx, buf);
  before->src = calloc(1, sizeof(PolyBuffer));
  ASSERT_NOT_NULL(before->src);
  *before->src = owned;
  before->src->ptr = source;
  poly_test_buffer_handle_fail_after(0);
  int rc = poly_buffer_set(ctx, buf, next, sizeof(next), POLY_DEVICE_INTERP);
  poly_test_buffer_handle_fail_after(-1);
  bool preserved = rc == -1 && frees == 0 && poly_buffer_get(ctx, buf) == before;
  rc = poly_buffer_set(ctx, buf, next, sizeof(next), POLY_DEVICE_INTERP);
  bool retired = rc == 0 && frees == 2;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(preserved && retired);
  ASSERT_INT_EQ(frees, 2);
  PASS();
}

static PolyCtx *replacement_callback_ctx;
static PolyUOp *replacement_callback_buf;
static int replacement_callback_count;
static bool replacement_callback_saw_publication;

static void replacement_frontend_release(uintptr_t key) {
  if (++replacement_callback_count == 1)
    replacement_callback_saw_publication =
        poly_buffer_get_key(replacement_callback_ctx, replacement_callback_buf) != key;
}

TEST(uop, buffer_host_snapshot_write_accounting) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_buffer(ctx, POLY_UINT8, 4);
  replacement_callback_ctx = ctx;
  replacement_callback_buf = buf;
  replacement_callback_count = 0;
  ctx->frontend_buffer_release = replacement_frontend_release;
  ASSERT_INT_EQ(poly_buffer_set(ctx, buf, NULL, 4, POLY_DEVICE_HOST), 0);
  PolyCtxStats stats;
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.buffer_write_count, 1);
  ASSERT_INT_EQ(stats.buffer_write_bytes, 4);
  uint64_t key = poly_buffer_get_key(ctx, buf);
  poly_test_buffer_handle_fail_after(0);
  int rc = poly_buffer_set(ctx, buf, NULL, 4, POLY_DEVICE_HOST);
  poly_test_buffer_handle_fail_after(-1);
  ASSERT_INT_EQ(rc, -1);
  ASSERT_TRUE(poly_buffer_get_key(ctx, buf) == key);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.buffer_write_count, 1);
  ASSERT_INT_EQ(stats.buffer_write_bytes, 4);
  ASSERT_INT_EQ(poly_buffer_set(ctx, buf, NULL, 4, POLY_DEVICE_HOST), 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.buffer_write_count, 2);
  ASSERT_INT_EQ(stats.buffer_write_bytes, 8);
  poly_ctx_reset_counters(ctx);
  /* Empty registration and ordinary borrowed storage are not frontend writes. */
  ASSERT_INT_EQ(poly_buffer_set(ctx, buf, NULL, 0, POLY_DEVICE_HOST), 0);
  uint8_t borrowed[4] = {0};
  ASSERT_INT_EQ(poly_buffer_set(ctx, buf, borrowed, 4, POLY_DEVICE_INTERP), 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.buffer_write_count, 2);
  ASSERT_INT_EQ(stats.buffer_write_bytes, 8);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, buffer_host_replacement_publishes_before_release_callback) {
  for (int empty = 0; empty < 2; empty++) {
    PolyCtx *ctx = poly_ctx_new();
    ctx->frontend_buffer_release = replacement_frontend_release;
    replacement_callback_ctx = ctx;
    replacement_callback_buf = poly_test_buffer(ctx, POLY_UINT8, empty ? 0 : 4);
    replacement_callback_count = 0;
    replacement_callback_saw_publication = false;
    uint8_t data[4] = {0};
    PolyUOp *buf = replacement_callback_buf;
    ASSERT_INT_EQ(
        poly_buffer_set(ctx, buf, empty ? NULL : data, empty ? 0 : sizeof(data), POLY_DEVICE_HOST),
        0
    );
    uint64_t old_key = poly_buffer_get_key(ctx, buf);
    poly_test_buffer_handle_fail_after(0);
    int rc = poly_buffer_set(ctx, buf, NULL, 0, POLY_DEVICE_HOST);
    poly_test_buffer_handle_fail_after(-1);
    bool unchanged =
        rc == -1 && poly_buffer_get_key(ctx, buf) == old_key && replacement_callback_count == 0;
    rc = poly_buffer_set(ctx, buf, NULL, 0, POLY_DEVICE_HOST);
    bool published =
        rc == 0 && replacement_callback_count == 1 && replacement_callback_saw_publication;
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(unchanged && published);
    ASSERT_INT_EQ(replacement_callback_count, 2);
  }
  replacement_callback_ctx = NULL;
  replacement_callback_buf = NULL;
  PASS();
}

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
static bool replacement_file_is_mapped(const char *path) {
  FILE *maps = fopen("/proc/self/maps", "r");
  if (!maps) return true;
  char line[1024];
  bool found = false;
  while (fgets(line, sizeof(line), maps))
    if (strstr(line, path)) found = true;
  fclose(maps);
  return found;
}

TEST(uop, buffer_file_adoption_failure_releases_mapping) {
  char path[] = "/tmp/polygrad_buffer_XXXXXX";
  int fd = mkstemp(path);
  ASSERT_TRUE(fd >= 0);
  uint8_t data[4] = {1, 2, 3, 4};
  bool written = write(fd, data, sizeof(data)) == sizeof(data);
  close(fd);
  PolyCtx *ctx = poly_ctx_new();
  poly_test_buffer_handle_fail_after(0);
  PolyUOp *failed = poly_buffer_from_file(ctx, path, poly_dtype_id_by_name("uint8"));
  poly_test_buffer_handle_fail_after(-1);
  bool rejected = !failed && !replacement_file_is_mapped(path);
  PolyUOp *retry = poly_buffer_from_file(ctx, path, poly_dtype_id_by_name("uint8"));
  uint8_t output[4] = {0};
  bool readable = retry && poly_buffer_read(ctx, retry, output, sizeof(output)) == 0 &&
                  memcmp(data, output, sizeof(data)) == 0;
  poly_ctx_destroy(ctx);
  bool released = !replacement_file_is_mapped(path);
  unlink(path);
  ASSERT_TRUE(written && rejected && readable && released);
  PASS();
}
#endif
#endif

TEST(uop, create_const) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(3.14));
  ASSERT_NOT_NULL(c);
  ASSERT_EQ(c->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(c->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(c->n_src, 0);
  ASSERT_EQ(c->arg.kind, POLY_ARG_FLOAT);
  ASSERT_FLOAT_EQ(c->arg.f, 3.14, 1e-10);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, concrete_literals_state_width_on_the_cast) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t dims[] = {2, 3};
  PolyUOp *small = poly_uop_const_int_dtype(ctx, 257, POLY_INT8);
  ASSERT_NOT_NULL(small);
  ASSERT_EQ(small->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(small->dtype, POLY_INT8));
  ASSERT_TRUE(small->src[0] == poly_uop_const_int(ctx, 1));
  PolyUOp *fill = poly_uop_full_float_dtype(ctx, dims, 2, 1.00048828125, POLY_FLOAT16);
  ASSERT_NOT_NULL(fill);
  ASSERT_EQ(fill->op, POLY_OP_EXPAND);
  ASSERT_EQ(fill->src[0]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(fill->src[0]->dtype, POLY_FLOAT16));
  ASSERT_TRUE(fill->src[0]->src[0] == poly_uop_const_float(ctx, 1));
  ASSERT_TRUE(poly_uop_const_like_dtype(ctx, fill, poly_arg_float(1.0), POLY_FLOAT16) == fill);
  ASSERT_EQ(poly_uop_full_int_dtype(ctx, dims, 2, 7, POLY_WEAKINT)->src[0]->op, POLY_OP_CONST);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, constant_casts_allow_explicit_width) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *flag = poly_uop_const_int_dtype(ctx, 1, POLY_BOOL);
  PolyUOp *three = poly_uop_const_int(ctx, 3);
  PolyUOp *sum = poly_uop_add(ctx, three, three);
  ASSERT_PTR_EQ(poly_uop_ccast(ctx, flag, POLY_BOOL), flag);
  PolyUOp *forced = poly_uop_cconst(ctx, flag, POLY_BOOL);
  ASSERT_NOT_NULL(forced);
  ASSERT_EQ(forced->op, POLY_OP_CAST);
  ASSERT_PTR_EQ(forced->src[0], flag);
  ASSERT_PTR_EQ(
      poly_uop_ccast(ctx, poly_uop_const_int(ctx, 259), POLY_UINT8),
      poly_uop_cast(ctx, three, POLY_UINT8)
  );
  ASSERT_PTR_EQ(poly_uop_ccast(ctx, sum, POLY_UINT8), poly_uop_cast(ctx, sum, POLY_UINT8));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, default_literal_helpers_match_current_uop_const) {
  /* Current UOp.const infers weak kinds and converts values through an
   * explicit target dtype (uop/ops.py:609-615, dtype.py:77-82). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *i = poly_uop_const_int(ctx, 1);
  PolyUOp *f = poly_uop_const_float(ctx, 1.0);
  ASSERT_NOT_NULL(i);
  ASSERT_NOT_NULL(f);
  ASSERT_TRUE(poly_dtype_eq(i->dtype, POLY_WEAKINT));
  ASSERT_TRUE(poly_dtype_eq(f->dtype, POLY_WEAKFLOAT));

  int float_id = poly_dtype_id_by_name("float32");
  int int_id = poly_dtype_id_by_name("int32");
  int bool_id = poly_dtype_id_by_name("bool");
  PolyUOp *i_to_f = poly_uop_const_int_by_id(ctx, 1, float_id);
  PolyUOp *f_to_i = poly_uop_const_float_by_id(ctx, 1.75, int_id);
  PolyUOp *i_to_b = poly_uop_const_int_by_id(ctx, 2, bool_id);
  ASSERT_NOT_NULL(i_to_f);
  ASSERT_NOT_NULL(f_to_i);
  ASSERT_NOT_NULL(i_to_b);
  ASSERT_TRUE(poly_dtype_eq(i_to_f->dtype, POLY_FLOAT32));
  ASSERT_EQ(i_to_f->op, POLY_OP_CAST);
  ASSERT_PTR_EQ(i_to_f->src[0], f);
  ASSERT_INT_EQ(i_to_f->src[0]->arg.kind, POLY_ARG_FLOAT);
  ASSERT_FLOAT_EQ(i_to_f->src[0]->arg.f, 1.0, 0.0);
  ASSERT_TRUE(poly_dtype_eq(f_to_i->dtype, POLY_INT32));
  ASSERT_EQ(f_to_i->op, POLY_OP_CAST);
  ASSERT_PTR_EQ(f_to_i->src[0], i);
  ASSERT_INT_EQ(f_to_i->src[0]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(f_to_i->src[0]->arg.i, 1);
  ASSERT_TRUE(poly_dtype_eq(i_to_b->dtype, POLY_BOOL));
  ASSERT_INT_EQ(i_to_b->arg.kind, POLY_ARG_BOOL);
  ASSERT_TRUE(i_to_b->arg.b);

  PolyUOp *strong = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  PolyUOp *sum = poly_uop_binop(ctx, POLY_OP_ADD, strong, i);
  ASSERT_NOT_NULL(sum);
  ASSERT_TRUE(poly_dtype_eq(sum->dtype, POLY_FLOAT32));
  ASSERT_PTR_EQ(sum->src[0], strong);
  ASSERT_TRUE(poly_dtype_eq(sum->src[1]->dtype, POLY_WEAKFLOAT));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, float_integer_constants_preserve_python_int_range) {
  /* Raw compiler literals keep exact integers. v0.15 UOp.const truncates
   * at a concrete dtype before creating the weak payload and CAST. */
  const double values[] = {
      0x1p63, -0x1.0000000000001p63, 0x1p64, 0x1p100, 0x1.fffffffffffffp62, -0x1p63, 1.75, -1.75};
  const char *integers[] = {
      "9223372036854775808",
      "-9223372036854777856",
      "18446744073709551616",
      "1267650600228229401496703205376",
      "9223372036854774784",
      "-9223372036854775808",
      "1",
      "-1"};
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  const PolyDType dtypes[] = {POLY_INT64, POLY_UINT64, POLY_WEAKINT, POLY_INT32};
  for (size_t d = 0; d < sizeof(dtypes) / sizeof(*dtypes); d++) {
    for (size_t i = 0; i < sizeof(values) / sizeof(*values); i++) {
      PolyUOp *u = poly_uop_const_typed(ctx, dtypes[d], values[i]);
      PolyInt exact = {0};
      ASSERT_TRUE(poly_int_from_decimal(&exact, integers[i]));
      PolyUOp *expected = poly_uop_const(ctx, poly_int_as_arg(&exact), dtypes[d]);
      ASSERT_NOT_NULL(u);
      ASSERT_PTR_EQ(u, expected);
      PolyUOp *literal = poly_uop_const_float_dtype(ctx, values[i], dtypes[d]);
      if (poly_dtype_is_weak(dtypes[d])) {
        ASSERT_PTR_EQ(literal, expected);
      } else {
        PolyInt truncated = {0};
        ASSERT_TRUE(poly_int_truncate(
            &truncated, &exact, dtypes[d].bitsize, poly_dtype_is_unsigned(dtypes[d])
        ));
        ASSERT_INT_EQ(literal->op, POLY_OP_CAST);
        ASSERT_TRUE(poly_dtype_eq(literal->dtype, dtypes[d]));
        ASSERT_PTR_EQ(
            literal->src[0], poly_uop_const(ctx, poly_int_as_arg(&truncated), POLY_WEAKINT)
        );
        poly_int_free(&truncated);
      }
      poly_int_free(&exact);
      ASSERT_INT_EQ(u->op, POLY_OP_CONST);
      ASSERT_INT_EQ(u->n_src, 0);
      ASSERT_TRUE(poly_dtype_eq(u->dtype, dtypes[d]));
    }
  }
  /* Largest finite double is (2**53-1) << 971. The UOp copies stack limbs. */
  uint32_t limbs[32] = {0};
  limbs[30] = UINT32_C(0xfffff800);
  limbs[31] = UINT32_MAX;
  for (int sign = -1; sign <= 1; sign += 2) {
    PolyUOp *expected = poly_uop_const(ctx, poly_arg_bigint(sign, limbs, 32), POLY_WEAKINT);
    ASSERT_PTR_EQ(poly_uop_const_typed(ctx, POLY_WEAKINT, sign * DBL_MAX), expected);
  }
  ASSERT_TRUE(poly_uop_const_typed(ctx, POLY_INT64, INFINITY) == NULL);
  ASSERT_TRUE(poly_uop_const_typed(ctx, POLY_INT64, -INFINITY) == NULL);
  ASSERT_TRUE(poly_uop_const_typed(ctx, POLY_INT64, NAN) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, elementwise_promotion_preserves_invalid_base) {
  /* ElementwiseMixin._broadcasted preserves invalid bases before promotion,
   * including movement/DETACH wrappers. Ordinary bool values still cast. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  int64_t shape[] = {2};
  PolyUOp *expanded = poly_uop_expand(ctx, invalid, shape, 1);
  PolyUOp *variants[] = {invalid, expanded, poly_uop_alu1(ctx, POLY_OP_DETACH, expanded)};
  PolyDType dtypes[] = {POLY_INT32, POLY_FLOAT32};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      PolyUOp *value = poly_uop_const(ctx, poly_arg_int(3), dtypes[j]);
      PolyUOp *sum = poly_uop_binop(ctx, POLY_OP_ADD, variants[i], value);
      ASSERT_NOT_NULL(sum);
      ASSERT_INT_EQ(sum->op, POLY_OP_ADD);
      ASSERT_INT_EQ(sum->n_src, 2);
      ASSERT_TRUE(poly_dtype_eq(sum->dtype, dtypes[j]));
      ASSERT_PTR_EQ(sum->src[0], variants[i]);
      ASSERT_PTR_EQ(sum->src[1], value);
      ASSERT_TRUE(poly_dtype_eq(sum->src[0]->dtype, POLY_BOOL));

      PolyUOp *valid_bool = poly_uop_const(ctx, poly_arg_bool(false), POLY_BOOL);
      PolyUOp *control = poly_uop_binop(ctx, POLY_OP_ADD, valid_bool, value);
      ASSERT_INT_EQ(control->src[0]->op, POLY_OP_CAST);
      ASSERT_TRUE(poly_dtype_eq(control->src[0]->dtype, dtypes[j]));
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, unsharded_base_preserves_nested_shard_boundary) {
  /* UOp.unsharded_base removes the first wrapper, then calls base; it does
   * not recursively strip every UNSHARD encountered under movement/DETACH. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 6, POLY_DEVICE_CPU);
  PolyUOp *range = poly_uop_range_by_id(ctx, 2, -1, POLY_AXIS_DEVICE);
  int64_t axis[] = {0};
  PolyUOp *unshard = poly_uop_unshard(ctx, buffer, axis, &range, 1);
  ASSERT_NOT_NULL(unshard);
  int64_t shape[] = {2, 6};
  PolyUOp *movement = poly_uop_reshape(ctx, unshard, shape, 2);
  PolyUOp *detach = poly_uop_alu1(ctx, POLY_OP_DETACH, unshard);
  ASSERT_PTR_EQ(poly_uop_unsharded_base(unshard), buffer);
  ASSERT_PTR_EQ(poly_uop_unsharded_base(movement), unshard);
  ASSERT_PTR_EQ(poly_uop_unsharded_base(detach), unshard);
  ASSERT_PTR_EQ(poly_uop_base(movement), unshard);
  ASSERT_PTR_EQ(poly_uop_unsharded_base(buffer), buffer);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, mselect_has_buffer_identity_without_collapsing_lanes) {
  /* has_buffer_identity is a predicate, not extraction of a single BUFFER.
   * The buffer resolver must still preserve the selected runtime lane. */
  PolyCtx *ctx = poly_ctx_new();
  const char *devices[] = {"CPU", "CPU:1"};
  PolyUOp *tuple = poly_uop0(ctx, POLY_OP_DEVICE, POLY_VOID, poly_arg_string_tuple(devices, 2));
  PolyUOp *buffer = poly_uop_new_buffer(ctx, tuple, 6, POLY_FLOAT32, 7302);
  PolyUOp *select0 = poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, buffer, poly_arg_int(0));
  PolyUOp *select1 = poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, buffer, poly_arg_int(1));
  ASSERT_TRUE(poly_uop_has_buffer_identity(select0));
  ASSERT_TRUE(poly_uop_has_buffer_identity(select1));
  PolyUOp *after = poly_uop1(ctx, POLY_OP_AFTER, POLY_FLOAT32, select0, poly_arg_none());
  ASSERT_TRUE(!poly_uop_has_buffer_identity(after));
  ASSERT_TRUE(!poly_uop_has_buffer_identity(poly_uop_alu1(ctx, POLY_OP_DETACH, select0)));
  PolyUOp *stack = poly_uop2(ctx, POLY_OP_MSTACK, POLY_FLOAT32, select0, select1, poly_arg_none());
  ASSERT_TRUE(!poly_uop_has_buffer_identity(
      poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, stack, poly_arg_int(0))
  ));
  ASSERT_PTR_EQ(poly_uop_contiguous(ctx, select0), select0);
  ASSERT_PTR_EQ(poly_uop_contiguous(ctx, select1), select1);
  ASSERT_PTR_NEQ(poly_uop_buf_uop(ctx, select0), poly_uop_buf_uop(ctx, select1));
  ASSERT_TRUE(poly_uop_get_buffer_identity(select0) == NULL);
  ASSERT_TRUE(poly_uop_get_buffer_identity(select1) == NULL);
  PolyBuffer *child0 = poly_uop_buffer_handle(ctx, select0);
  PolyBuffer *child1 = poly_uop_buffer_handle(ctx, select1);
  ASSERT_NOT_NULL(child0);
  ASSERT_NOT_NULL(child1);
  ASSERT_PTR_NEQ(child0, child1);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, placeholder_preserves_current_negative_local_slot) {
  /* tinygrad@2026-08-22/a9069c177a9d uop/ops.py:1138-1149 accepts
   * negative LOCAL slots used by X86 scratch placeholders. */
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {3};
  PolyUOp *buf =
      poly_uop_placeholder(ctx, shape, 1, POLY_FLOAT32, -1, POLY_ADDR_LOCAL, NULL, false);

  ASSERT_NOT_NULL(buf);
  ASSERT_INT_EQ(buf->op, POLY_OP_BUFFER);
  ASSERT_INT_EQ(buf->arg.kind, POLY_ARG_PARAM);
  ASSERT_INT_EQ(buf->arg.param->slot, -1);
  ASSERT_INT_EQ(buf->arg.param->addrspace, POLY_ADDR_LOCAL);
  ASSERT_TRUE(buf->n_src == 1 && buf->src[0]->op == POLY_OP_CONST);
  ASSERT_INT_EQ(buf->src[0]->arg.i, 3);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, release014_placeholder_defaults_use_existing_identity_and_tag) {
  /* UOp.placeholder(slot=None, tag=...) is construction sugar: allocate
   * from the existing context counter, then tag storage before reshaping.
   * C keeps explicit arguments; no sentinel may consume valid negative slots. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *values[2];
  for (int i = 0; i < 2; i++) {
    int64_t flat[] = {6};
    PolyUOp *storage = poly_uop_placeholder(
        ctx, flat, 1, POLY_WEAKFLOAT, poly_ctx_next_unique_id(ctx), POLY_ADDR_LOCAL, NULL, false
    );
    ASSERT_NOT_NULL(storage);
    storage = poly_uop_tagged_arg(
        ctx, storage->op, storage->dtype, storage->src, storage->n_src, storage->arg, 0,
        poly_arg_str("scratch")
    );
    values[i] = poly_uop_reshape(ctx, storage, (int64_t[]){2, 3}, 2);
    ASSERT_NOT_NULL(values[i]);
    ASSERT_INT_EQ(values[i]->op, POLY_OP_RESHAPE);
    ASSERT_INT_EQ(values[i]->tag_arg.kind, POLY_ARG_NONE);
    ASSERT_INT_EQ(storage->op, POLY_OP_BUFFER);
    ASSERT_INT_EQ(storage->src[0]->arg.i, 6);
    ASSERT_TRUE(poly_dtype_eq(storage->dtype, POLY_FLOAT32));
    ASSERT_STR_EQ(storage->tag_arg.str, "scratch");
  }
  ASSERT_PTR_NEQ(values[0], values[1]);
  ASSERT_TRUE(values[0]->src[0]->arg.param->slot != values[1]->src[0]->arg.param->slot);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, create_with_sources) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, a, b, poly_arg_none());

  ASSERT_NOT_NULL(add);
  ASSERT_EQ(add->op, POLY_OP_ADD);
  ASSERT_INT_EQ(add->n_src, 2);
  ASSERT_PTR_EQ(add->src[0], a);
  ASSERT_PTR_EQ(add->src[1], b);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, shape_to_shape_arg_matches_current_rank_topology) {
  /* Current tinygrad uop/ops.py:96-100 returns the sole shape dimension
   * directly and uses STACK only for rank zero or more than one dimension. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *four = poly_uop_const_int(ctx, 4);
  PolyUOp *five = poly_uop_const_int(ctx, 5);
  PolyUOp *dims[2] = {four, five};

  PolyUOp *rank0 = poly_shape_to_shape_arg(ctx, NULL, 0);
  PolyUOp *rank1 = poly_shape_to_shape_arg(ctx, dims, 1);
  PolyUOp *rank2 = poly_shape_to_shape_arg(ctx, dims, 2);
  ASSERT_NOT_NULL(rank0);
  ASSERT_PTR_EQ(rank1, four);
  ASSERT_NOT_NULL(rank2);
  ASSERT_INT_EQ(rank0->op, POLY_OP_STACK);
  ASSERT_INT_EQ(rank0->n_src, 0);
  ASSERT_TRUE(poly_dtype_eq(rank0->dtype, POLY_VOID));
  ASSERT_INT_EQ(rank2->op, POLY_OP_STACK);
  ASSERT_INT_EQ(rank2->n_src, 2);
  ASSERT_PTR_EQ(rank2->src[0], four);
  ASSERT_PTR_EQ(rank2->src[1], five);
  ASSERT_TRUE(poly_dtype_eq(rank2->dtype, POLY_WEAKINT));

  PolyUOp *bad[1] = {poly_uop_const_float(ctx, 4.0)};
  ASSERT_TRUE(poly_shape_to_shape_arg(ctx, bad, 1) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, image_index_dtype_is_inferred_from_param_shape) {
  /* Tinygrad 2026-08-22/a9069c177a9d uop/ops.py:dtype_from_uop infers
   * image access from PARAM shape (H,W,4), without ImageDType. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape_src[3] = {
      poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, 3), poly_uop_const_int(ctx, 4)};
  PolyUOp *shape = poly_shape_to_shape_arg(ctx, shape_src, 3);
  PolyParamArg image_arg = {.slot = 0, .dtype = POLY_FLOAT16, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *image = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT16, shape, poly_arg_param(&image_arg));
  PolyUOp *coord[2] = {poly_uop_const_int(ctx, 1), poly_uop_const_int(ctx, 2)};
  PolyUOp *index = poly_uop_index(ctx, image, coord, 2);
  PolyUOp *load = poly_uop_load(ctx, index);

  ASSERT_NOT_NULL(index);
  ASSERT_NOT_NULL(load);
  ASSERT_TRUE(poly_dtype_eq(index->dtype, POLY_FLOAT32));
  ASSERT_TRUE(poly_dtype_eq(load->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(poly_uop_ndim(ctx, index), 1);
  ASSERT_INT_EQ(poly_uop_max_numel(ctx, index), 4);
  PolyAddrSpace addrspace = POLY_ADDR_GLOBAL;
  ASSERT_TRUE(poly_uop_addrspace(index, &addrspace));
  ASSERT_INT_EQ(addrspace, POLY_ADDR_GLOBAL);
  ASSERT_TRUE(poly_uop_addrspace(load, &addrspace));
  ASSERT_INT_EQ(addrspace, POLY_ADDR_ALU);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, group_keeps_ordered_stores_and_masked_effects) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_INT32, 2, 0, POLY_ADDR_GLOBAL);
  PolyUOp *stores[2];
  for (int i = 0; i < 2; i++) {
    PolyUOp *coord = poly_uop_const_int(ctx, i);
    stores[i] = poly_uop_store_val(
        ctx, poly_uop_index(ctx, buf, &coord, 1),
        poly_uop_const(ctx, poly_arg_int(i + 1), POLY_INT32)
    );
    ASSERT_NOT_NULL(stores[i]);
  }
  PolyUOp *empty = poly_uop_group(ctx, NULL, 0);
  ASSERT_NOT_NULL(empty);
  ASSERT_INT_EQ(empty->op, POLY_OP_STACK);
  ASSERT_INT_EQ(empty->n_src, 0);
  ASSERT_PTR_EQ(poly_uop_group(ctx, stores, 1), stores[0]);
  PolyUOp *masked =
      poly_uop_after(ctx, poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none()), stores[0]);
  PolyUOp *effects[] = {masked, stores[1]};
  PolyUOp *group = poly_uop_group(ctx, effects, 2);
  ASSERT_NOT_NULL(group);
  ASSERT_INT_EQ(group->op, POLY_OP_AFTER);
  ASSERT_INT_EQ(group->n_src, 3);
  ASSERT_PTR_EQ(group->src[0], empty);
  ASSERT_PTR_EQ(group->src[1], masked);
  ASSERT_PTR_EQ(group->src[2], stores[1]);
  PolyUOp *sink = poly_graph_rewrite(ctx, poly_uop_sink(ctx, &group, 1), poly_sym());
  ASSERT_INT_EQ(sink->op, POLY_OP_SINK);
  ASSERT_INT_EQ(sink->n_src, 2);
  ASSERT_PTR_EQ(sink->src[0], stores[0]);
  ASSERT_PTR_EQ(sink->src[1], stores[1]);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, addrspace_recursive_property_handles_shared_dags) {
  /* tinygrad@2026-08-22/a9069c177a9d uop/ops.py:866-878 caches this
   * immutable recursive property. Reusing each ADD twice must stay linear. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *param = poly_test_uop_param(ctx, POLY_FLOAT32, 1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *index = poly_uop_index(ctx, param, (PolyUOp *[]){poly_uop_const_int(ctx, 0)}, 1);
  PolyUOp *value = poly_uop_load(ctx, index);
  for (int i = 0; i < 128; i++)
    value = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, value, value, poly_arg_none());

  PolyAddrSpace addrspace = POLY_ADDR_GLOBAL;
  ASSERT_TRUE(poly_uop_addrspace(value, &addrspace));
  ASSERT_INT_EQ(addrspace, POLY_ADDR_ALU);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, mop_cleanup_merges_shrink_offsets_without_changing_sizes) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *base = poly_uop_placeholder(
      ctx, (int64_t[]){8, 10}, 2, POLY_FLOAT32, 0, POLY_ADDR_GLOBAL, NULL, false
  );
  PolyUOp *inner = poly_uop_shrink(ctx, base, (int64_t[][2]){{1, 7}, {2, 9}}, 2);
  PolyUOp *outer = poly_uop_shrink(ctx, inner, (int64_t[][2]){{2, 5}, {1, 4}}, 2);
  PolyUOp *want = poly_uop_shrink(ctx, base, (int64_t[][2]){{3, 6}, {3, 6}}, 2);
  ASSERT_NOT_NULL(want);
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, outer, poly_mop_cleanup()), want);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, mop_cleanup_matches_current_tinygrad_topology) {
  /* Current tinygrad/uop/movement.py:mop_cleanup canonicalizes all movement
   * forms through one shared matcher used by symbolic and codegen. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *lanes[6];
  for (int i = 0; i < 6; i++)
    lanes[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(i));
  PolyUOp *stack6 = poly_uop_stack(ctx, lanes, 6);
  PolyUOp *shape23_src[] = {
      poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2)),
      poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(3)),
  };
  PolyUOp *shape23 = poly_shape_to_shape_arg(ctx, shape23_src, 2);
  PolyUOp *base = poly_uop2(ctx, POLY_OP_RESHAPE, POLY_FLOAT32, stack6, shape23, poly_arg_none());
  ASSERT_NOT_NULL(base);

  PolyUOp *same_shape =
      poly_uop2(ctx, POLY_OP_RESHAPE, POLY_FLOAT32, base, shape23, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, same_shape, poly_mop_cleanup()), base);

  PolyUOp *shape6 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(6));
  PolyUOp *nested = poly_uop2(ctx, POLY_OP_RESHAPE, POLY_FLOAT32, base, shape6, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, nested, poly_mop_cleanup()), stack6);

  PolyUOp *identity = poly_uop_static_shape_arg(ctx, (int64_t[]){0, 1}, 2);
  PolyUOp *noop_permute =
      poly_uop2(ctx, POLY_OP_PERMUTE, POLY_FLOAT32, base, identity, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, noop_permute, poly_mop_cleanup()), base);

  int64_t swap_vals[] = {1, 0};
  PolyUOp *swap_once = poly_uop_permute(ctx, base, swap_vals, 2);
  PolyUOp *swap_twice = poly_uop_permute(ctx, swap_once, swap_vals, 2);
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, swap_twice, poly_mop_cleanup()), base);

  PolyUOp *stack3_src[3] = {lanes[0], lanes[1], lanes[2]};
  PolyUOp *stack3 = poly_uop_stack(ctx, stack3_src, 3);
  PolyUOp *indexed[3];
  for (int i = 0; i < 3; i++) {
    PolyUOp *lane = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i));
    indexed[i] = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, stack3, lane, poly_arg_none());
  }
  PolyUOp *restacked = poly_uop_stack(ctx, indexed, 3);
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, restacked, poly_mop_cleanup()), stack3);
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, restacked, poly_symbolic_simple()), stack3);

  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *stack_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, stack3, one, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, stack_index, poly_mop_cleanup()), lanes[1]);

  PolyUOp *ptr = poly_test_uop_param(ctx, POLY_FLOAT32, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *inner = poly_uop2(ctx, POLY_OP_INDEX, ptr->dtype, ptr, zero, poly_arg_none());
  PolyUOp *outer = poly_uop2(ctx, POLY_OP_INDEX, ptr->dtype, inner, one, poly_arg_none());
  PolyUOp *flattened = poly_graph_rewrite(ctx, outer, poly_mop_cleanup());
  ASSERT_NOT_NULL(flattened);
  ASSERT_INT_EQ(flattened->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(flattened->n_src, 3);
  ASSERT_PTR_EQ(flattened->src[0], ptr);
  ASSERT_PTR_EQ(flattened->src[1], zero);
  ASSERT_PTR_EQ(flattened->src[2], one);

  PolyUOp *coord_src[] = {zero, one};
  PolyUOp *coord = poly_uop_stack(ctx, coord_src, 2);
  PolyUOp *shaped_inner = poly_uop2(ctx, POLY_OP_INDEX, ptr->dtype, ptr, coord, poly_arg_none());
  PolyUOp *shaped_outer =
      poly_uop2(ctx, POLY_OP_INDEX, ptr->dtype, shaped_inner, one, poly_arg_none());
  PolyUOp *shaped = poly_graph_rewrite(ctx, shaped_outer, poly_mop_cleanup());
  ASSERT_NOT_NULL(shaped);
  ASSERT_INT_EQ(shaped->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(shaped->n_src, 2);
  ASSERT_PTR_EQ(shaped->src[0], ptr);
  ASSERT_PTR_EQ(shaped->src[1], one);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, mop_cleanup_flattens_empty_index_coordinates) {
  /* tinygrad/uop/movement.py:index-on-index permits either coordinate
   * tuple to be empty; INDEX(base) is still a shaped address operation. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *base = poly_uop_placeholder(
      ctx, (int64_t[]){2, 3}, 2, POLY_FLOAT32, 0, POLY_ADDR_GLOBAL, NULL, false
  );
  ASSERT_NOT_NULL(base);
  PolyUOp *coords[] = {poly_uop_const_int(ctx, 0), poly_uop_const_int(ctx, 1)};
  for (int inner_n = 0; inner_n <= 1; inner_n++) {
    for (int outer_n = 0; outer_n <= 1; outer_n++) {
      PolyUOp *inner = poly_uop_index(ctx, base, coords, inner_n);
      PolyUOp *outer = poly_uop_index(ctx, inner, coords + inner_n, outer_n);
      PolyUOp *expected = poly_uop_index(ctx, base, coords, inner_n + outer_n);
      ASSERT_NOT_NULL(inner);
      ASSERT_NOT_NULL(outer);
      ASSERT_NOT_NULL(expected);
      ASSERT_PTR_EQ(poly_graph_rewrite(ctx, outer, poly_mop_cleanup()), expected);
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, permute_mixin_identity_and_negative_axes) {
  /* MovementMixin.permute resolves axes and returns identity before _mop;
   * this must hold for C callers without frontend normalization too. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *base = poly_uop_placeholder(
      ctx, (int64_t[]){2, 3}, 2, POLY_FLOAT32, 0, POLY_ADDR_GLOBAL, NULL, false
  );
  ASSERT_NOT_NULL(base);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){0, 1}, 2), base);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){-2, -1}, 2), base);
  PolyUOp *swap = poly_uop_permute(ctx, base, (int64_t[]){1, 0}, 2);
  ASSERT_NOT_NULL(swap);
  ASSERT_INT_EQ(swap->op, POLY_OP_PERMUTE);
  ASSERT_INT_EQ(swap->n_src, 2);
  ASSERT_PTR_EQ(swap->src[0], base);
  ASSERT_INT_EQ(swap->arg.kind, POLY_ARG_NONE);
  PolyUOp *axes = swap->src[1];
  ASSERT_INT_EQ(axes->op, POLY_OP_STACK);
  ASSERT_INT_EQ(axes->n_src, 2);
  for (int i = 0; i < 2; i++) {
    ASSERT_INT_EQ(axes->src[i]->op, POLY_OP_CONST);
    ASSERT_TRUE(poly_dtype_eq(axes->src[i]->dtype, POLY_WEAKINT));
    ASSERT_INT_EQ(axes->src[i]->arg.i, 1 - i);
  }
  ASSERT_TRUE(poly_type_verify_tensor(ctx, swap));
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){-1, -2}, 2), swap);
  PolyUOp *scalar = poly_uop_const_float(ctx, 1.0);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, scalar, NULL, 0), scalar);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, permute_mixin_rejects_invalid_axes) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *base = poly_uop_placeholder(
      ctx, (int64_t[]){2, 3}, 2, POLY_FLOAT32, 0, POLY_ADDR_GLOBAL, NULL, false
  );
  ASSERT_NOT_NULL(base);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){0, 0}, 2), NULL);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){0}, 1), NULL);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){0, 2}, 2), NULL);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){-3, 0}, 2), NULL);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){0, 1, 2}, 3), NULL);
  ASSERT_PTR_EQ(poly_uop_permute(ctx, base, (int64_t[]){INT64_MIN, INT64_MAX}, 2), NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, contiguous_view_offset_matches_current_tinygrad) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  int64_t square_shape[2] = {4, 4};
  PolyUOp *square = poly_uop_reshape(
      ctx, poly_test_buffer_on_device(ctx, POLY_FLOAT32, 16, POLY_DEVICE_CPU), square_shape, 2
  );
  ASSERT_NOT_NULL(square);

  int64_t reshape_shape[2] = {2, 8};
  int64_t row_pairs[2][2] = {{1, 3}, {0, 4}};
  int64_t column_pairs[2][2] = {{0, 4}, {1, 3}};
  int64_t transpose[2] = {1, 0};
  int64_t flip_axis[1] = {0};
  PolyUOp *reshape = poly_uop_reshape(ctx, square, reshape_shape, 2);
  PolyUOp *row_shrink = poly_uop_shrink(ctx, square, row_pairs, 2);
  PolyUOp *column_shrink = poly_uop_shrink(ctx, square, column_pairs, 2);
  PolyUOp *permute = poly_uop_permute(ctx, square, transpose, 2);
  PolyUOp *flip = poly_uop_flip(ctx, square, flip_axis, 1);
  ASSERT_NOT_NULL(reshape);
  ASSERT_NOT_NULL(row_shrink);
  ASSERT_NOT_NULL(column_shrink);
  ASSERT_NOT_NULL(permute);
  ASSERT_NOT_NULL(flip);

  int64_t offset = -1;
  ASSERT_INT_EQ(poly_uop_contiguous_view_offset(ctx, reshape, &offset), 0);
  ASSERT_INT_EQ(offset, 0);
  ASSERT_INT_EQ(poly_uop_contiguous_view_offset(ctx, row_shrink, &offset), 0);
  ASSERT_INT_EQ(offset, 4);
  ASSERT_TRUE(poly_uop_contiguous_view_offset(ctx, column_shrink, &offset) < 0);
  ASSERT_TRUE(poly_uop_contiguous_view_offset(ctx, permute, &offset) < 0);
  ASSERT_TRUE(poly_uop_contiguous_view_offset(ctx, flip, &offset) < 0);

  int64_t degenerate_shape[2] = {1, 3};
  PolyUOp *degenerate = poly_uop_reshape(
      ctx, poly_test_buffer_on_device(ctx, POLY_FLOAT32, 3, POLY_DEVICE_CPU), degenerate_shape, 2
  );
  PolyUOp *degenerate_permute = poly_uop_permute(ctx, degenerate, transpose, 2);
  ASSERT_NOT_NULL(degenerate_permute);
  ASSERT_INT_EQ(poly_uop_contiguous_view_offset(ctx, degenerate_permute, &offset), 0);
  ASSERT_INT_EQ(offset, 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, storage_view_metadata_rejects_unbindable_webgpu_offsets) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyDevice devices[] = {POLY_DEVICE_CPU, POLY_DEVICE_WEBGPU, POLY_DEVICE_WEBGPU};
  for (int i = 0; i < 3; i++) {
    int64_t start = i == 2 ? 64 : 1;
    int64_t shape[] = {67}, pairs[][2] = {{start, start + 2}};
    PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, devices[i]);
    PolyTensor *y = x ? poly_tensor_shrink(ctx, x, pairs, 1) : NULL;
    ASSERT_NOT_NULL(y);
    PolyUOp *base = NULL;
    PolyShape out;
    int64_t count, symbolic_offset = -1;
    size_t offset;
    bool accepted =
        poly_uop_contiguous_view_info(ctx, y->uop_physical, &base, &out, &count, &offset);
    ASSERT_INT_EQ(accepted, i != 1);
    ASSERT_INT_EQ(
        poly_uop_contiguous_view_offset(ctx, y->uop_physical, &symbolic_offset) == 0,
        devices[i] == POLY_DEVICE_CPU
    );
    if (accepted) {
      ASSERT_INT_EQ(offset, start * sizeof(float));
      ASSERT_INT_EQ(count, 2);
    } else {
      ASSERT_PTR_EQ(poly_uop_buffer(ctx, y->uop_physical), NULL);
    }
    poly_tensor_release(y);
    poly_tensor_release(x);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, cast_and_bitcast_store_exact_dtype_arg) {
  /* Current tinygrad DTypeMixin.cast/bitcast passes the target DType as arg,
   * and dtype_from_uop derives the result dtype from that same object
   * (mixin/dtype.py:16-50, uop/ops.py:169-172). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *src = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  ASSERT_NOT_NULL(src);

  PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, src, poly_arg_none());
  ASSERT_NOT_NULL(cast);
  ASSERT_INT_EQ(cast->arg.kind, POLY_ARG_DTYPE);
  ASSERT_TRUE(poly_dtype_eq(cast->arg.dtype, POLY_WEAKINT));
  char *text = poly_uop_str(cast);
  ASSERT_NOT_NULL(text);
  ASSERT_TRUE(strstr(text, "dtypes.weakint") != NULL);
  free(text);

  PolyUOp *bitcast = poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT8, src, poly_arg_none());
  ASSERT_NOT_NULL(bitcast);
  ASSERT_INT_EQ(bitcast->arg.kind, POLY_ARG_DTYPE);
  ASSERT_TRUE(poly_dtype_eq(bitcast->arg.dtype, POLY_UINT8));

  ASSERT_TRUE(poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, src, poly_arg_dtype(POLY_INT32)) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, transcendental_dtype_matches_current_tinygrad) {
  /* Current UOp dtype inference promotes these five ops without inserting a
   * source CAST (uop/ops.py:144-145; dtype.py:187-188). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *weak_two = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *reciprocal = poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, weak_two);
  ASSERT_NOT_NULL(reciprocal);
  ASSERT_TRUE(poly_dtype_eq(reciprocal->dtype, POLY_WEAKFLOAT));
  ASSERT_PTR_EQ(reciprocal->src[0], weak_two);
  ASSERT_TRUE(poly_dtype_eq(reciprocal->src[0]->dtype, POLY_WEAKINT));

  PolyUOp *integer = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyUOp *sin = poly_uop_alu1(ctx, POLY_OP_SIN, integer);
  ASSERT_NOT_NULL(sin);
  ASSERT_TRUE(poly_dtype_eq(sin->dtype, POLY_FLOAT32));
  ASSERT_PTR_EQ(sin->src[0], integer);
  ASSERT_TRUE(poly_dtype_eq(sin->src[0]->dtype, POLY_INT32));

  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *shape[1] = {poly_uop_const_int(ctx, 1)};
  PolyUOp *moved_invalid = poly_uop_reshape_symbolic(ctx, invalid, shape, 1);
  PolyUOp *sqrt_invalid = poly_uop_alu1(ctx, POLY_OP_SQRT, moved_invalid);
  ASSERT_NOT_NULL(sqrt_invalid);
  ASSERT_TRUE(poly_dtype_eq(sqrt_invalid->dtype, POLY_BOOL));
  ASSERT_PTR_EQ(sqrt_invalid->src[0], moved_invalid);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, log2_retains_construction_dtype) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *x = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(8));
  int old = poly_get_default_float();
  poly_set_default_float(poly_dtype_id_by_name("float16"));
  PolyUOp *half = poly_uop_alu1(ctx, POLY_OP_LOG2, x);
  poly_set_default_float(poly_dtype_id_by_name("float64"));
  PolyUOp *wide = poly_uop_alu1(ctx, POLY_OP_LOG2, x);
  poly_set_default_float(old);
  ASSERT_TRUE(half && wide && half != wide);
  ASSERT_TRUE(poly_dtype_eq(half->dtype, POLY_FLOAT16));
  ASSERT_TRUE(poly_dtype_eq(wide->dtype, POLY_FLOAT64));
  ASSERT_PTR_EQ(half->src[0], x);
  ASSERT_PTR_EQ(wide->src[0], x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, create_int_arg) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(42));
  ASSERT_EQ(c->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(c->arg.i, 42);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, frontend_resolve_simplifies_before_using_bounds) {
  /* Pinned tinygrad/uop/ops.py:50-54 simplifies first, then consults exact
   * vmin/vmax and uses the caller default only for an unresolved boolean. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *v =
      poly_uop_variable(ctx, "resolve_v", poly_arg_int(0), poly_arg_int(5), POLY_WEAKINT, 1, false);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *three = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(3));
  PolyUOp *ten = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(10));
  ASSERT_NOT_NULL(v);
  ASSERT_INT_EQ(poly_uop_resolve(ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, v, ten), 0), 1);
  ASSERT_INT_EQ(poly_uop_resolve(ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, v, zero), 1), 0);
  PolyUOp *dynamic = poly_uop_alu2(ctx, POLY_OP_CMPLT, v, three);
  ASSERT_INT_EQ(poly_uop_eval_bool(ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, v, ten)), 1);
  ASSERT_INT_EQ(poly_uop_eval_bool(ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, v, zero)), 0);
  ASSERT_INT_EQ(poly_uop_eval_bool(ctx, dynamic), -2);
  ASSERT_INT_EQ(poly_uop_eval_bool(ctx, v), -1);
  ASSERT_INT_EQ(poly_uop_resolve(ctx, dynamic, 1), 1);
  ASSERT_INT_EQ(poly_uop_resolve(ctx, dynamic, 0), 0);
  PolyUOp *true_const = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  PolyUOp *self_ne = poly_uop_alu2(ctx, POLY_OP_CMPNE, v, v);
  PolyUOp *self_equal = poly_uop_alu2(ctx, POLY_OP_CMPNE, self_ne, true_const);
  ASSERT_INT_EQ(poly_uop_resolve(ctx, self_equal, 0), 1);
  PolyUOp *mul_zero = poly_uop_alu2(ctx, POLY_OP_MUL, v, zero);
  PolyUOp *mul_ne = poly_uop_alu2(ctx, POLY_OP_CMPNE, mul_zero, zero);
  PolyUOp *mul_equal = poly_uop_alu2(ctx, POLY_OP_CMPNE, mul_ne, true_const);
  ASSERT_INT_EQ(poly_uop_resolve(ctx, mul_equal, 0), 1);
  ASSERT_INT_EQ(poly_uop_resolve(ctx, v, 0), -1);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, create_string_arg) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *u = poly_uop0(ctx, POLY_OP_DEVICE, POLY_VOID, poly_arg_str("CPU"));
  ASSERT_EQ(u->arg.kind, POLY_ARG_STRING);
  ASSERT_STR_EQ(u->arg.str, "CPU");
  /* string should be arena-copied, not pointing to the original */
  ASSERT_PTR_NEQ(u->arg.str, "CPU");
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, bufferize_integer_identity_cse) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *value =
      poly_uop_new_buffer(ctx, poly_device_uop_from_name(ctx, "CPU"), 1, POLY_FLOAT32, 0);
  const int64_t ids[] = {0, 7, INT64_C(1) << 40, -1};
  PolyUOp *stages[4];
  for (int i = 0; i < 4; i++) {
    PolyArg arg = poly_arg_bufferize_opts_int(ids[i], POLY_ADDR_LOCAL, true);
    ASSERT_FALSE(poly_arg_eq(arg, poly_arg_bufferize_opts(NULL, POLY_ADDR_LOCAL, true)));
    ASSERT_FALSE(poly_arg_eq(arg, poly_arg_bufferize_opts("7", POLY_ADDR_LOCAL, true)));
    stages[i] = poly_uop1(ctx, POLY_OP_STAGE, POLY_FLOAT32, value, arg);
    ASSERT_NOT_NULL(stages[i]);
    ASSERT_PTR_EQ(stages[i], poly_uop1(ctx, POLY_OP_STAGE, POLY_FLOAT32, value, arg));
    for (int j = 0; j < i; j++)
      ASSERT_TRUE(stages[i] != stages[j]);
    ASSERT_TRUE(poly_uop_device_uop_cached(ctx, stages[i], NULL) == NULL);
    ASSERT_EQ(poly_uop_device(stages[i]), POLY_DEVICE_AUTO);
    ASSERT_TRUE(poly_bufferize_arg_device(arg) == NULL);
    char expected[80];
    snprintf(expected, sizeof(expected), "StageOpts(device=%lld,", (long long)ids[i]);
    char *text = poly_uop_str(stages[i]);
    ASSERT_NOT_NULL(text);
    bool exact = strstr(text, expected) != NULL;
    free(text);
    ASSERT_TRUE(exact);
    PolyUOp *replacement = poly_uop_const_float(ctx, 2.0f);
    PolyUOp *changed = poly_uop_substitute(ctx, stages[i], &value, &replacement, 1);
    ASSERT_NOT_NULL(changed);
    ASSERT_TRUE(poly_arg_eq(changed->arg, arg));
    ASSERT_EQ(poly_arg_hash(changed->arg), poly_arg_hash(arg));
  }
  PolyArg invalid = poly_arg_bufferize_opts_int(7, POLY_ADDR_LOCAL, true);
  invalid.bufferize_opts.device = "CPU";
  ASSERT_TRUE(poly_uop1(ctx, POLY_OP_STAGE, POLY_FLOAT32, value, invalid) == NULL);
  invalid.bufferize_opts.device = NULL;
  invalid.bufferize_opts.device_is_tuple = true;
  ASSERT_TRUE(poly_uop1(ctx, POLY_OP_STAGE, POLY_FLOAT32, value, invalid) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, device_constructor_uses_canonical_string_identity) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Pinned Device._canonicalize removes only ordinal zero, and UOp.new_buffer
   * stores the resulting string in DEVICE.arg (device.py:15-24,
   * uop/ops.py:733-746). */
  PolyUOp *cuda = poly_device_uop_from_name(ctx, "cuda");
  PolyUOp *cuda0 = poly_device_uop_from_name(ctx, "CUDA:0");
  PolyUOp *cuda1 = poly_device_uop_from_name(ctx, "cuda:1");
  ASSERT_NOT_NULL(cuda);
  ASSERT_NOT_NULL(cuda0);
  ASSERT_NOT_NULL(cuda1);
  ASSERT_PTR_EQ(cuda, cuda0);
  ASSERT_PTR_NEQ(cuda, cuda1);
  ASSERT_EQ(cuda->arg.kind, POLY_ARG_STRING);
  ASSERT_EQ(cuda1->arg.kind, POLY_ARG_STRING);
  ASSERT_STR_EQ(cuda->arg.str, "CUDA");
  ASSERT_STR_EQ(cuda1->arg.str, "CUDA:1");
  ASSERT_INT_EQ(poly_uop_device_from_device_uop(cuda), POLY_DEVICE_CUDA);
  ASSERT_INT_EQ(poly_uop_device_from_device_uop(cuda1), POLY_DEVICE_CUDA);
  ASSERT_FALSE(poly_uop_explicit_devices_supported(ctx, cuda1));
  PolyUOp *old_integer_dialect =
      poly_uop0(ctx, POLY_OP_DEVICE, POLY_VOID, poly_arg_int(POLY_DEVICE_CUDA));
  ASSERT_INT_EQ(poly_uop_device_from_device_uop(old_integer_dialect), POLY_DEVICE_AUTO);

  PolyUOp *cpu = poly_device_uop(ctx, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(cpu);
  ASSERT_EQ(cpu->arg.kind, POLY_ARG_STRING);
  ASSERT_STR_EQ(cpu->arg.str, "CPU");
  PolyUOp *cpu1 = poly_device_uop_from_name(ctx, "CPU:1");
  ASSERT_INT_EQ(poly_uop_device_from_device_uop(cpu1), POLY_DEVICE_CPU);
  ASSERT_TRUE(poly_uop_explicit_devices_supported(ctx, cpu1));

  /* The canonicalizer's temporary storage must not escape into CSE. Cover
   * both short stack-backed names and the heap fallback for long DISK paths. */
  char path[1024];
  memset(path, 'a', sizeof(path));
  memcpy(path, "disk:/MiXeD/", 12);
  path[sizeof(path) - 1] = '\0';
  PolyUOp *disk = poly_device_uop_from_name(ctx, path);
  ASSERT_NOT_NULL(disk);
  ASSERT_STR_EQ(disk->arg.str + 4, path + 4);
  ASSERT_TRUE(strncmp(disk->arg.str, "DISK", 4) == 0);
  ASSERT_PTR_EQ(poly_device_uop_from_name(ctx, path), disk);
  memset(path, 0, sizeof(path));
  ASSERT_INT_EQ(strlen(disk->arg.str), sizeof(path) - 1);
  ASSERT_STR_EQ(cuda->arg.str, "CUDA");

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, device_constructor_preserves_ordered_tuple_identity) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Pinned canonicalize_device maps every element independently, preserves
   * tuple order, and collapses only a one-element tuple (device.py:57-59).
   * DEVICE.arg stores the exact tuple (uop/ops.py:770-783). */
  const char *names_a[] = {"CPU:0", "cpu:1"};
  const char *names_b[] = {"CPU", "CPU:1"};
  const char *names_rev[] = {"CPU:1", "CPU"};
  const char *single[] = {"cpu:0"};
  PolyUOp *tuple_a = poly_device_uop_from_names(ctx, names_a, 2);
  PolyUOp *tuple_b = poly_device_uop_from_names(ctx, names_b, 2);
  PolyUOp *tuple_rev = poly_device_uop_from_names(ctx, names_rev, 2);
  PolyUOp *scalar = poly_device_uop_from_names(ctx, single, 1);
  ASSERT_NOT_NULL(tuple_a);
  ASSERT_PTR_EQ(tuple_a, tuple_b);
  ASSERT_PTR_NEQ(tuple_a, tuple_rev);
  ASSERT_PTR_EQ(scalar, poly_device_uop_from_name(ctx, "CPU"));
  ASSERT_INT_EQ(tuple_a->arg.kind, POLY_ARG_STRING_TUPLE);
  ASSERT_INT_EQ(tuple_a->arg.string_tuple.n, 2);
  ASSERT_STR_EQ(tuple_a->arg.string_tuple.vals[0], "CPU");
  ASSERT_STR_EQ(tuple_a->arg.string_tuple.vals[1], "CPU:1");
  ASSERT_INT_EQ(poly_uop_device_from_device_uop(tuple_a), POLY_DEVICE_AUTO);
  /* Exact tuple identity has no scalar backend enum, but every CPU ordinal is
   * executable and schedule/multi lowers it to supported scalar occurrences. */
  ASSERT_TRUE(poly_uop_explicit_devices_supported(ctx, tuple_a));

  PolyUOp *buffer =
      poly_uop_new_buffer(ctx, poly_device_uop_from_name(ctx, "CPU"), 8, POLY_INT32, 1);
  PolyUOp *copy = poly_uop_copy_to_device(ctx, buffer, tuple_a);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, copy, NULL), tuple_a);
  ASSERT_TRUE(poly_uop_explicit_devices_supported(ctx, copy));

  /* Pinned UOp.device selects one tuple element for MSELECT and constructs an
   * ordered tuple for MSTACK (uop/ops.py:770-783). MSTACK returns a tuple even
   * with one source; that path does not call canonicalize_device. */
  PolyUOp *cpu = poly_device_uop_from_name(ctx, "CPU");
  PolyUOp *cpu1 = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *buffer1 = poly_uop_new_buffer(ctx, cpu1, 8, POLY_INT32, 2);
  PolyUOp *stack_src[] = {buffer, buffer1};
  PolyUOp *stack = poly_uop(ctx, POLY_OP_MSTACK, POLY_INT32, stack_src, 2, poly_arg_none());
  PolyUOp *stack_device = poly_uop_device_uop_cached(ctx, stack, NULL);
  ASSERT_NOT_NULL(stack_device);
  ASSERT_INT_EQ(stack_device->arg.kind, POLY_ARG_STRING_TUPLE);
  ASSERT_INT_EQ(stack_device->arg.string_tuple.n, 2);
  ASSERT_STR_EQ(stack_device->arg.string_tuple.vals[0], "CPU");
  ASSERT_STR_EQ(stack_device->arg.string_tuple.vals[1], "CPU:1");
  PolyUOp *select0 = poly_uop1(ctx, POLY_OP_MSELECT, POLY_INT32, stack, poly_arg_int(0));
  PolyUOp *select1 = poly_uop1(ctx, POLY_OP_MSELECT, POLY_INT32, stack, poly_arg_int(1));
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, select0, NULL), cpu);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, select1, NULL), cpu1);

  PolyUOp *single_stack = poly_uop1(ctx, POLY_OP_MSTACK, POLY_INT32, buffer, poly_arg_none());
  PolyUOp *single_stack_device = poly_uop_device_uop_cached(ctx, single_stack, NULL);
  ASSERT_NOT_NULL(single_stack_device);
  ASSERT_INT_EQ(single_stack_device->arg.kind, POLY_ARG_STRING_TUPLE);
  ASSERT_INT_EQ(single_stack_device->arg.string_tuple.n, 1);
  ASSERT_STR_EQ(single_stack_device->arg.string_tuple.vals[0], "CPU");

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, device_query_preserves_tuple_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  const char *names[] = {"CPU", "CPU:1"};
  PolyUOp *shape = poly_uop_const_int(ctx, 1);
  PolyUOp *source =
      poly_uop_new_buffer(ctx, poly_device_uop(ctx, POLY_DEVICE_CPU), 1, POLY_FLOAT32, 0);
  unsigned wrong = 0;
  for (int n = 0; n <= 2; n++) {
    PolyParamArg param = {
        .slot = 0,
        .addrspace = POLY_ADDR_GLOBAL,
        .device_is_tuple = true,
        .devices = names,
        .n_devices = n};
    PolyUOp *nodes[] = {
        poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&param)),
        poly_uop1(ctx, POLY_OP_BUFFER, POLY_FLOAT32, shape, poly_arg_param(&param)),
        poly_uop2(
            ctx, POLY_OP_STAGE, POLY_FLOAT32, source, shape,
            poly_arg_bufferize_opts_tuple(names, n, POLY_ADDR_GLOBAL, false)
        ),
        poly_uop1(ctx, POLY_OP_COPY, POLY_FLOAT32, source, poly_arg_string_tuple(names, n)),
        poly_uop1(
            ctx, POLY_OP_ALLREDUCE, POLY_FLOAT32, source,
            poly_arg_allreduce(POLY_OP_ADD, NULL, names, n)
        ),
    };
    for (int i = 0; i < 5; i++) {
      PolyUOp *device = poly_uop_device_uop_cached(ctx, nodes[i], NULL);
      bool correct = device && device->op == POLY_OP_DEVICE &&
                     device->arg.kind == POLY_ARG_STRING_TUPLE && device->arg.string_tuple.n == n;
      for (int j = 0; j < n && correct; j++)
        correct = strcmp(device->arg.string_tuple.vals[j], names[j]) == 0;
      const char **queried = NULL;
      bool is_tuple = false;
      int count = poly_uop_device_names(ctx, nodes[i], &queried, &is_tuple);
      correct = correct && is_tuple && count == n;
      for (int j = 0; j < n && correct; j++)
        correct = queried && strcmp(queried[j], names[j]) == 0;
      if (n > 0) {
        PolyUOp *select = poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, nodes[i], poly_arg_int(0));
        const char *selected = poly_uop_device_name(ctx, select);
        correct = correct && selected && strcmp(selected, "CPU") == 0;
      }
      if (!correct) {
        fprintf(stderr, "device tuple mismatch: %s count=%d\n", poly_op_name(nodes[i]->op), n);
        wrong |= 1u << (n * 5 + i);
      }
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(wrong, 0);
  PASS();
}

TEST(uop, device_query_preserves_exact_physical_identity) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* tinygrad@2026-08-22/a9069c177a9d uop/ops.py:847-861 reads
   * BUFFER/ParamArg.device and COPY.arg, follows AFTER src[0], and takes the
   * first concrete generic source. */
  PolyUOp *cpu1 = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *cuda = poly_device_uop_from_name(ctx, "CUDA");
  PolyUOp *buffer0 = poly_uop_new_buffer(ctx, cpu1, 1, POLY_FLOAT32, 0);
  PolyUOp *buffer1 = poly_uop_new_buffer(ctx, cuda, 1, POLY_FLOAT32, 1);
  PolyUOp *copy = poly_uop_copy_to_device(ctx, buffer1, cpu1);
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, copy, buffer0, poly_arg_none());
  PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, POLY_FLOAT32, copy, store, poly_arg_none());
  PolyUOp *mixed = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, buffer0, buffer1, poly_arg_none());
  PolyUOp *constant = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));

  PolyUOp *shape = poly_uop_const_int(ctx, 1);
  PolyParamArg param_arg = {
      .slot = 0,
      .addrspace = POLY_ADDR_GLOBAL,
      .device = "CPU:1",
  };
  PolyUOp *param = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&param_arg));
  PolyUOp *stage_src[2] = {buffer0, shape};
  PolyUOp *stage = poly_uop(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, stage_src, 2,
      poly_arg_bufferize_opts("CPU:1", POLY_ADDR_GLOBAL, false)
  );
  const char *tuple_names[2] = {"CPU", "CPU:1"};
  const char *reversed_names[2] = {"CPU:1", "CPU"};
  PolyUOp *tuple_stage = poly_uop(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, stage_src, 2,
      poly_arg_bufferize_opts_tuple(tuple_names, 2, POLY_ADDR_GLOBAL, false)
  );
  PolyUOp *tuple_stage_same = poly_uop(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, stage_src, 2,
      poly_arg_bufferize_opts_tuple(tuple_names, 2, POLY_ADDR_GLOBAL, false)
  );
  PolyUOp *tuple_stage_reversed = poly_uop(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, stage_src, 2,
      poly_arg_bufferize_opts_tuple(reversed_names, 2, POLY_ADDR_GLOBAL, false)
  );
  PolyParamArg unsupported_arg = {
      .slot = 1,
      .addrspace = POLY_ADDR_GLOBAL,
      .device = "CUDA:1",
  };
  PolyUOp *unsupported =
      poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&unsupported_arg));

  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, cpu1, NULL), cpu1);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, buffer0, NULL), cpu1);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, copy, NULL), cpu1);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, after, NULL), cpu1);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, mixed, NULL), cpu1);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, param, NULL), cpu1);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, stage, NULL), cpu1);
  PolyUOp *tuple_stage_device = poly_uop_device_uop_cached(ctx, tuple_stage, NULL);
  ASSERT_NOT_NULL(tuple_stage_device);
  ASSERT_INT_EQ(tuple_stage_device->arg.kind, POLY_ARG_STRING_TUPLE);
  ASSERT_INT_EQ(tuple_stage_device->arg.string_tuple.n, 2);
  ASSERT_STR_EQ(tuple_stage_device->arg.string_tuple.vals[0], "CPU");
  ASSERT_STR_EQ(tuple_stage_device->arg.string_tuple.vals[1], "CPU:1");
  ASSERT_PTR_EQ(tuple_stage, tuple_stage_same);
  ASSERT_PTR_NEQ(tuple_stage, tuple_stage_reversed);
  ASSERT_STR_EQ(poly_uop_device_name(ctx, mixed), "CPU:1");
  const char **queried = NULL;
  bool is_tuple = true;
  ASSERT_INT_EQ(poly_uop_device_names(ctx, mixed, &queried, &is_tuple), 1);
  ASSERT_FALSE(is_tuple);
  ASSERT_STR_EQ(queried[0], "CPU:1");
  ASSERT_INT_EQ(poly_uop_device_names(ctx, constant, &queried, &is_tuple), 0);
  ASSERT_FALSE(is_tuple);
  ASSERT_TRUE(queried == NULL);
  ASSERT_INT_EQ(poly_uop_device_names(ctx, NULL, &queried, &is_tuple), -1);
  ASSERT_INT_EQ(poly_uop_device_names(NULL, mixed, &queried, &is_tuple), -1);
  ASSERT_INT_EQ(poly_uop_device_names(ctx, mixed, NULL, &is_tuple), -1);
  ASSERT_INT_EQ(poly_uop_device_names(ctx, mixed, &queried, NULL), -1);
  ASSERT_TRUE(poly_uop_device_uop_cached(ctx, constant, NULL) == NULL);
  ASSERT_TRUE(poly_uop_device_name(ctx, constant) == NULL);
  ASSERT_TRUE(poly_uop_explicit_devices_supported(ctx, param));
  ASSERT_TRUE(poly_uop_explicit_devices_supported(ctx, tuple_stage));
  ASSERT_FALSE(poly_uop_explicit_devices_supported(ctx, unsupported));

  poly_ctx_destroy(ctx);
  PASS();
}

extern int poly_test_device_query_count(bool reset);
extern int poly_test_device_admission_count(bool reset);

TEST(uop, device_admission_reuses_immutable_proof) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *good = poly_uop1(
      ctx, POLY_OP_SINK, POLY_VOID, poly_device_uop_from_name(ctx, "CPU:1"), poly_arg_none()
  );
  PolyUOp *bad = poly_uop1(
      ctx, POLY_OP_SINK, POLY_VOID, poly_device_uop_from_name(ctx, "CUDA:1"), poly_arg_none()
  );
  poly_test_device_admission_count(true);
  bool ok = true;
  for (int i = 0; i < 10; i++) {
    ok &= poly_uop_explicit_devices_supported(ctx, good);
    ok &= !poly_uop_explicit_devices_supported(ctx, bad);
  }
  int visits = poly_test_device_admission_count(false);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  ASSERT_INT_EQ(visits, 2);
  PASS();
}

TEST(uop, device_queries_handle_deep_graphs) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *value = poly_uop_new_buffer(ctx, device, 1, POLY_FLOAT32, 0);
  for (int i = 0; i < 65536; i++)
    value = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, value, poly_arg_none());
  ASSERT_NOT_NULL(value);
  ASSERT_INT_EQ(poly_uop_device(value), POLY_DEVICE_CPU);
  ASSERT_STR_EQ(poly_uop_device_name(ctx, value), "CPU:1");
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, value, NULL), device);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, device_property_memoizes_shared_deviceless_graphs) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *node = poly_uop_const_float(ctx, 1.0);
  for (int i = 0; i < 16; ++i)
    node = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, node, node, poly_arg_none());
  poly_test_device_query_count(true);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, node, NULL), NULL);
  int visits = poly_test_device_query_count(false);
  ASSERT_TRUE(visits <= 17);
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, node, NULL), NULL);
  ASSERT_INT_EQ(poly_test_device_query_count(false), visits);
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *mixed = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, node, x, poly_arg_none());
  ASSERT_PTR_EQ(
      poly_uop_device_uop_cached(ctx, mixed, NULL), poly_device_uop(ctx, POLY_DEVICE_CPU)
  );
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, device_property_reuses_node_owned_result) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL, .device = "CPU:1"};
  PolyUOp *param =
      poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, poly_uop_const_int(ctx, 4), poly_arg_param(&arg));
  ASSERT_INT_EQ(poly_uop_retain(ctx, param), 0);
  poly_test_device_query_count(true);
  PolyUOp *device = poly_uop_device_uop_cached(ctx, param, NULL);
  ASSERT_NOT_NULL(device);
  ASSERT_STR_EQ(device->arg.str, "CPU:1");
  for (int i = 0; i < 100; i++)
    ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, param, NULL), device);
  ASSERT_INT_EQ(poly_test_device_query_count(false), 1);
  /* A derived DEVICE is not a source edge. Its querying node must own it,
   * but must not keep it alive after that node is collected. */
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_TRUE(poly_uop_storage_contains(ctx, device));
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, param, NULL), device);
  poly_uop_release(ctx, param);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_FALSE(poly_uop_storage_contains(ctx, device));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, device_property_collection_preserves_tuple_and_replacement) {
  PolyCtx *ctx = poly_ctx_new();
  const char *names[] = {"CPU", "CPU:1"};
  PolyParamArg arg = {
      .slot = 0,
      .addrspace = POLY_ADDR_GLOBAL,
      .device_is_tuple = true,
      .devices = names,
      .n_devices = 2};
  PolyUOp *param =
      poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, poly_uop_const_int(ctx, 4), poly_arg_param(&arg));
  ASSERT_INT_EQ(poly_uop_retain(ctx, param), 0);
  PolyUOp *tuple = poly_uop_device_uop_cached(ctx, param, NULL);
  ASSERT_NOT_NULL(tuple);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_TRUE(poly_uop_storage_contains(ctx, tuple));
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, param, NULL), tuple);
  ASSERT_INT_EQ(tuple->arg.string_tuple.n, 2);
  ASSERT_STR_EQ(tuple->arg.string_tuple.vals[1], "CPU:1");
  PolyUOp *copy = poly_uop1(ctx, POLY_OP_COPY, POLY_FLOAT32, param, poly_arg_str("CPU:2"));
  ASSERT_STR_EQ(poly_uop_device_name(ctx, copy), "CPU:2");
  ASSERT_PTR_EQ(poly_uop_device_uop_cached(ctx, param, NULL), tuple);
  poly_uop_release(ctx, param);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_FALSE(poly_uop_storage_contains(ctx, tuple));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, create_int_tuple_arg) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t perm[] = {1, 0, 1};
  PolyArg arg = {.kind = POLY_ARG_INT_TUPLE, .int_tuple = {perm, 3}};
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *u = poly_uop1(ctx, POLY_OP_FLIP, POLY_FLOAT32, a, arg);
  ASSERT_EQ(u->arg.kind, POLY_ARG_INT_TUPLE);
  ASSERT_INT_EQ(u->arg.int_tuple.n, 3);
  ASSERT_INT_EQ(u->arg.int_tuple.vals[0], 1);
  ASSERT_INT_EQ(u->arg.int_tuple.vals[1], 0);
  ASSERT_INT_EQ(u->arg.int_tuple.vals[2], 1);
  /* should be arena-copied */
  ASSERT_PTR_NEQ(u->arg.int_tuple.vals, perm);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, range_arg_keeps_current_typed_identity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(8));
  PolyUOp *legacy = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(5));
  PolyUOp *canonical =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_range(5, POLY_AXIS_LOOP));

  ASSERT_TRUE(!poly_arg_eq(poly_arg_int(5), poly_arg_range(5, POLY_AXIS_LOOP)));
  ASSERT_PTR_NEQ(legacy, canonical);
  ASSERT_EQ(legacy->arg.kind, POLY_ARG_INT);
  ASSERT_EQ(canonical->arg.kind, POLY_ARG_RANGE);
  ASSERT_INT_EQ(poly_range_axis_id(canonical->arg), 5);
  ASSERT_EQ(poly_range_axis_type(canonical->arg), POLY_AXIS_LOOP);

  poly_ctx_destroy(ctx);
  PASS();
}

/* CSE (Common Subexpression Elimination) */

TEST(uop, cse_uses_resident_identity) {
  PolyCtx *ctx = poly_ctx_new();
  size_t before = ctx->uop_storage_bytes;
  PolyUOp *x = poly_uop_const_int(ctx, 9417);
  size_t bytes = ctx->uop_storage_bytes - before;
  /* Scalar records need only the UOp and ownership metadata. A second
   * copy of even one PolyArg would exceed this bound. */
  bool ok = x && bytes >= sizeof(*x) && bytes < sizeof(*x) + sizeof(PolyArg) &&
            poly_uop_retain(ctx, x) == 0;
  if (ok) {
    poly_uop_digest(ctx, x);
    ok = poly_ctx_collect(ctx) == 0 && poly_uop_const_int(ctx, 9417) == x;
    poly_uop_release(ctx, x);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, cse_same_const) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  ASSERT_PTR_EQ(a, b);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, cse_hash_matches_dtype_eq_for_fmtless_scalar) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType fmtless = POLY_FLOAT32;
  fmtless.fmt = 0;

  ASSERT_TRUE(poly_dtype_eq(POLY_FLOAT32, fmtless));

  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, fmtless, poly_arg_float(0.0));

  ASSERT_PTR_EQ(a, b);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, cse_different_const) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  ASSERT_PTR_NEQ(a, b);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, cse_different_dtype) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT64, poly_arg_float(1.0));
  ASSERT_PTR_NEQ(a, b);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, cse_same_add) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *y = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  PolyUOp *add1 = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, x, y, poly_arg_none());
  PolyUOp *add2 = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, x, y, poly_arg_none());
  ASSERT_PTR_EQ(add1, add2);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, cse_different_order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *y = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  PolyUOp *add1 = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, x, y, poly_arg_none());
  PolyUOp *add2 = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, y, x, poly_arg_none());
  /* Different source order → different UOps (CSE is identity-based) */
  ASSERT_PTR_NEQ(add1, add2);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, cse_int_tuple) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  int64_t perm1[] = {1, 0};
  int64_t perm2[] = {1, 0};
  PolyArg arg1 = {.kind = POLY_ARG_INT_TUPLE, .int_tuple = {perm1, 2}};
  PolyArg arg2 = {.kind = POLY_ARG_INT_TUPLE, .int_tuple = {perm2, 2}};
  PolyUOp *u1 = poly_uop1(ctx, POLY_OP_FLIP, POLY_FLOAT32, a, arg1);
  PolyUOp *u2 = poly_uop1(ctx, POLY_OP_FLIP, POLY_FLOAT32, a, arg2);
  ASSERT_PTR_EQ(u1, u2);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, call_info_is_value_metadata) {
  /* Pinned CallInfo is FUNCTION value metadata, so equal field values CSE and
   * every differing supported field stays distinct
   * (tinygrad 2026-08-22/a9069c177a9d uop/ops.py:1261-1272). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *body = poly_uop0(ctx, POLY_OP_TUPLE, POLY_VOID, poly_arg_none());
  ASSERT_NOT_NULL(body);
  PolyCallInfo first = {.name = "forward"};
  PolyCallInfo same = {.name = "forward"};
  PolyCallInfo other = {.name = "other"};
  PolyCallInfo precompiled = {.name = "forward", .precompile = true};
  PolyCallInfo first_grad = {.name = "forward", .has_grad_fxn = true, .grad_fxn_key = 1};
  PolyCallInfo other_grad = {.name = "forward", .has_grad_fxn = true, .grad_fxn_key = 2};
  PolyUOp *a = poly_uop1(ctx, POLY_OP_FUNCTION, POLY_VOID, body, poly_arg_call_info(&first));
  PolyUOp *b = poly_uop1(ctx, POLY_OP_FUNCTION, POLY_VOID, body, poly_arg_call_info(&same));
  PolyUOp *c = poly_uop1(ctx, POLY_OP_FUNCTION, POLY_VOID, body, poly_arg_call_info(&other));
  PolyUOp *d = poly_uop1(ctx, POLY_OP_FUNCTION, POLY_VOID, body, poly_arg_call_info(&precompiled));
  PolyUOp *e = poly_uop1(ctx, POLY_OP_FUNCTION, POLY_VOID, body, poly_arg_call_info(&first_grad));
  PolyUOp *f = poly_uop1(ctx, POLY_OP_FUNCTION, POLY_VOID, body, poly_arg_call_info(&other_grad));
  ASSERT_NOT_NULL(a);
  ASSERT_PTR_EQ(a, b);
  ASSERT_PTR_NEQ(a, c);
  ASSERT_PTR_NEQ(a, d);
  ASSERT_PTR_NEQ(e, f);
  first.name = "mutated-after-construction";
  ASSERT_STR_EQ(a->arg.call_info->name, "forward");
  char *text = poly_uop_str(a);
  ASSERT_NOT_NULL(text);
  ASSERT_STR_EQ(text, "UOp(FUNCTION, CallInfo(None,'forward',False,False), src=1)");
  free(text);
  poly_ctx_destroy(ctx);
  PASS();
}

/* Toposort */

TEST(uop, toposort_single) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  int n;
  PolyUOp **sorted = poly_uop_toposort(ctx, c, &n);
  ASSERT_INT_EQ(n, 1);
  ASSERT_PTR_EQ(sorted[0], c);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_linear_chain) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *b = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, a, poly_arg_none());
  PolyUOp *c = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, b, poly_arg_none());

  int n;
  PolyUOp **sorted = poly_uop_toposort(ctx, c, &n);
  ASSERT_INT_EQ(n, 3);
  /* Sources before consumers */
  ASSERT_PTR_EQ(sorted[0], a);
  ASSERT_PTR_EQ(sorted[1], b);
  ASSERT_PTR_EQ(sorted[2], c);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_diamond) {
  PolyCtx *ctx = poly_ctx_new();
  /*    a
   *   / \
   *  b   c
   *   \ /
   *    d
   */
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *b = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, a, poly_arg_none());
  PolyUOp *c = poly_uop1(ctx, POLY_OP_SQRT, POLY_FLOAT32, a, poly_arg_none());
  PolyUOp *d = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, b, c, poly_arg_none());

  int n;
  PolyUOp **sorted = poly_uop_toposort(ctx, d, &n);
  ASSERT_INT_EQ(n, 4); /* a, b, c, d — each appears once */
  ASSERT_PTR_EQ(sorted[0], a); /* a first (leaf) */
  ASSERT_PTR_EQ(sorted[3], d); /* d last (root) */
  /* b and c can be in either order but both must come before d */
  ASSERT_TRUE((sorted[1] == b && sorted[2] == c) || (sorted[1] == c && sorted[2] == b));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_shared_subgraph) {
  PolyCtx *ctx = poly_ctx_new();
  /* shared = a + b, root = shared * shared
   * Should not duplicate shared in toposort */
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(3.0));
  PolyUOp *shared = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, a, b, poly_arg_none());
  PolyUOp *root = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, shared, shared, poly_arg_none());

  int n;
  PolyUOp **sorted = poly_uop_toposort(ctx, root, &n);
  ASSERT_INT_EQ(n, 4); /* a, b, shared, root */
  ASSERT_PTR_EQ(sorted[3], root);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_arena_result_contract) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *b = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, a, poly_arg_none());

  int n = 0;
  PolyUOp **sorted = poly_uop_toposort(ctx, b, &n);
  ASSERT_INT_EQ(n, 2);
  ASSERT_TRUE(poly_ctx_owns_ptr(ctx, sorted));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_alloc_is_owned_and_does_not_grow_ctx_arena) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *x = a;
  for (int i = 0; i < 32; i++)
    x = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, x, poly_arg_none());

  size_t before = poly_arena_used(poly_ctx_arena(ctx));
  for (int i = 0; i < 128; i++) {
    int n = 0;
    PolyUOp **sorted = poly_uop_toposort_alloc(ctx, x, &n);
    ASSERT_NOT_NULL(sorted);
    ASSERT_INT_EQ(n, 33);
    ASSERT_FALSE(poly_ctx_owns_ptr(ctx, sorted));
    poly_uop_toposort_free(sorted);
  }
  size_t after = poly_arena_used(poly_ctx_arena(ctx));
  ASSERT_INT_EQ(after, before);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_scratch_rewinds_without_growing_ctx_arena) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *x = a;
  for (int i = 0; i < 32; i++)
    x = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, x, poly_arg_none());

  size_t main_before = poly_arena_used(poly_ctx_arena(ctx));
  size_t scratch_before = poly_arena_used(ctx->scratch);
  PolyScratchMark mark = poly_ctx_scratch_mark(ctx);

  int n = 0;
  PolyUOp **sorted = poly_toposort_scratch(ctx, x, &n);
  ASSERT_NOT_NULL(sorted);
  ASSERT_INT_EQ(n, 33);
  ASSERT_FALSE(poly_ctx_owns_ptr(ctx, sorted));
  ASSERT_INT_EQ(poly_arena_used(poly_ctx_arena(ctx)), main_before);
  ASSERT_TRUE(poly_arena_used(ctx->scratch) > scratch_before);

  poly_ctx_scratch_rewind(ctx, mark);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);
  ASSERT_INT_EQ(poly_arena_used(poly_ctx_arena(ctx)), main_before);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, view_assign_callify_preserves_bitcast_destination) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *view = poly_uop_bitcast(ctx, buffer, POLY_UINT32);
  PolyUOp *value = poly_uop_const_like_int(ctx, view, 0x40800000);
  PolyUOp *store = poly_uop_store_val(ctx, view, value);
  PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, POLY_UINT32, view, store, poly_arg_none());
  PolyUOp *out = NULL;
  ASSERT_NOT_NULL(after);
  ASSERT_NOT_NULL(poly_transform_to_call(ctx, &after, 1, &out));
  /* Pinned tensor.finalize_after removes AFTER, not the typed storage view.
   * A fresh BUFFER here means callify discarded the in-place write. */
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->op, POLY_OP_BITCAST);
  ASSERT_PTR_EQ(out->src[0], buffer);
  ASSERT_TRUE(poly_dtype_eq(out->dtype, POLY_UINT32));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, view_assign_callify_binds_typed_offset_storage) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *slice = poly_uop_shrink(ctx, buffer, (int64_t[1][2]){{1, 3}}, 1);
  PolyUOp *view = poly_uop_bitcast(ctx, slice, POLY_UINT32);
  PolyUOp *value = poly_uop_const_like_int(ctx, view, 0x40800000);
  PolyUOp *store = poly_uop_store_val(ctx, view, value);
  PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, POLY_UINT32, view, store, poly_arg_none());
  PolyUOp *out = NULL;
  PolyUOp *call = poly_transform_to_call(ctx, &after, 1, &out);
  ASSERT_NOT_NULL(call);
  /* tensor.contiguous_mops_to_view registers the whole typed slice as a
   * call argument. Lowering its offset as a computed STORE target is wrong. */
  bool typed_argument = false;
  for (int i = 1; i < call->n_src; i++) {
    if (call->src[i] != view) continue;
    PolyBuffer *storage = poly_buffer_get(ctx, view);
    ASSERT_NOT_NULL(storage);
    ASSERT_INT_EQ(storage->offset, sizeof(float));
    ASSERT_INT_EQ(storage->nbytes, 2 * sizeof(float));
    typed_argument = true;
  }
  ASSERT_TRUE(typed_argument);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, substitute_nested_replacements_rewrite_replacement_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *z = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *two = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  PolyUOp *replacement = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, y, one, poly_arg_none());
  PolyUOp *expr = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, x, two, poly_arg_none());

  PolyUOp *from[2] = {x, y};
  PolyUOp *to[2] = {replacement, z};
  PolyUOp *sub = poly_uop_substitute(ctx, expr, from, to, 2);

  ASSERT_TRUE(sub->op == POLY_OP_MUL);
  ASSERT_TRUE(sub->src[1] == two);
  ASSERT_TRUE(sub->src[0]->op == POLY_OP_ADD);
  ASSERT_TRUE(sub->src[0]->src[0] == z);
  ASSERT_TRUE(sub->src[0]->src[1] == one);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, substitute_recursive_cycles_and_shared_results) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *z = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *from[] = {x, y}, *to[] = {y, x}, *out = NULL;
  ASSERT_INT_EQ(poly_uop_substitute_many(ctx, &x, 1, from, to, 2, &out), -1);
  ASSERT_INT_EQ(poly_uop_substitute_many_walk(ctx, &x, 1, from, to, 2, &out), 0);
  ASSERT_PTR_EQ(out, y);
  to[1] = poly_uop_add(ctx, x, z);
  ASSERT_INT_EQ(poly_uop_substitute_many(ctx, &x, 1, from, to, 2, &out), -1);
  to[1] = z;
  PolyUOp *shared = poly_uop_add(ctx, x, y);
  ASSERT_INT_EQ(poly_uop_substitute_many(ctx, &shared, 1, from, to, 2, &out), 0);
  ASSERT_PTR_EQ(out, poly_uop_add(ctx, z, z));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, substitute_many_walk_is_single_pass) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *z = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *two = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));

  /* 1. Replacement values are not traversed in walk mode. */
  PolyUOp *replacement = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, y, one, poly_arg_none());
  PolyUOp *expr = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, x, two, poly_arg_none());
  PolyUOp *from1[2] = {x, y};
  PolyUOp *to1[2] = {replacement, z};
  PolyUOp *out1 = NULL;
  ASSERT_INT_EQ(poly_uop_substitute_many_walk(ctx, &expr, 1, from1, to1, 2, &out1), 0);
  ASSERT_NOT_NULL(out1);
  ASSERT_INT_EQ(out1->op, POLY_OP_MUL);
  ASSERT_PTR_EQ(out1->src[1], two);
  ASSERT_PTR_EQ(out1->src[0], replacement);
  ASSERT_PTR_EQ(out1->src[0]->src[0], y);

  /* 2. Rebuilt parents are not re-matched against sub_map in walk mode.
   * When c1 = x + 1 and c2 = c1 + 1, substituting {c1 -> x} must rewrite c2
   * into x + 1 (== c1) rather than re-matching c1 and collapsing c2 to x. */
  PolyUOp *c1 = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, x, one, poly_arg_none());
  PolyUOp *c2 = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, c1, one, poly_arg_none());
  PolyUOp *c3 = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, c2, one, poly_arg_none());
  PolyUOp *roots[2] = {c2, c3};
  PolyUOp *out2[2] = {NULL, NULL};
  PolyUOp *from2[1] = {c1};
  PolyUOp *to2[1] = {x};
  ASSERT_INT_EQ(poly_uop_substitute_many_walk(ctx, roots, 2, from2, to2, 1, out2), 0);
  ASSERT_PTR_EQ(out2[0], c1);
  ASSERT_PTR_EQ(out2[1], c2);
  ASSERT_PTR_NEQ(out2[0], out2[1]);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, substitute_direct_read_before_function_body_matches_pin) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *c1 = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyUOp *c2 = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(2));
  PolyUOp *tup = poly_uop(ctx, POLY_OP_TUPLE, POLY_VOID, &c1, 1, poly_arg_none());
  PolyUOp *wrap = poly_uop(ctx, POLY_OP_GROUP, POLY_VOID, &tup, 1, poly_arg_none());
  PolyUOp *fn_src[2] = {tup, c1};
  PolyUOp *fn = poly_uop(ctx, POLY_OP_FUNCTION, POLY_VOID, fn_src, 2, poly_arg_none());
  PolyUOp *from[1] = {c1};
  PolyUOp *to[1] = {c2};

  for (int walk = 0; walk < 2; walk++) {
    /* 1. Direct consumer before FUNCTION: consumer gets 2, FUNCTION body stays 1. */
    PolyUOp *sink_wrap_first_src[2] = {wrap, fn};
    PolyUOp *sink_wrap_first =
        poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sink_wrap_first_src, 2, poly_arg_none());
    PolyUOp *out_single = NULL;
    int rc = walk
                 ? poly_uop_substitute_many_walk(ctx, &sink_wrap_first, 1, from, to, 1, &out_single)
                 : poly_uop_substitute_many(ctx, &sink_wrap_first, 1, from, to, 1, &out_single);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_NOT_NULL(out_single);
    ASSERT_PTR_EQ(out_single->src[0]->src[0]->src[0], c2);
    ASSERT_PTR_EQ(out_single->src[1]->src[0]->src[0], c1);
    ASSERT_PTR_EQ(out_single->src[1]->src[1], c2);

    /* Multi-root form matches single SINK order. */
    PolyUOp *roots_wrap_first[2] = {wrap, fn};
    PolyUOp *out_multi[2] = {NULL, NULL};
    rc = walk ? poly_uop_substitute_many_walk(ctx, roots_wrap_first, 2, from, to, 1, out_multi)
              : poly_uop_substitute_many(ctx, roots_wrap_first, 2, from, to, 1, out_multi);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_PTR_EQ(out_multi[0]->src[0]->src[0], c2);
    ASSERT_PTR_EQ(out_multi[1]->src[0]->src[0], c1);
    ASSERT_PTR_EQ(out_multi[1]->src[1], c2);

    /* 2. FUNCTION before direct consumer: FUNCTION pins tup -> tup so both stay 1. */
    PolyUOp *sink_fn_first_src[2] = {fn, wrap};
    PolyUOp *sink_fn_first =
        poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sink_fn_first_src, 2, poly_arg_none());
    PolyUOp *out_fn_first = NULL;
    rc = walk ? poly_uop_substitute_many_walk(ctx, &sink_fn_first, 1, from, to, 1, &out_fn_first)
              : poly_uop_substitute_many(ctx, &sink_fn_first, 1, from, to, 1, &out_fn_first);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_PTR_EQ(out_fn_first->src[0]->src[0]->src[0], c1);
    ASSERT_PTR_EQ(out_fn_first->src[0]->src[1], c2);
    ASSERT_PTR_EQ(out_fn_first->src[1]->src[0]->src[0], c1);

    /* 3. Non-opaque CALL (dataflow callee) rewrites src[0] like pinned ops.py:1662. */
    PolyUOp *call_src[2] = {c1, c1};
    PolyUOp *dataflow_call = poly_uop(ctx, POLY_OP_CALL, POLY_INT32, call_src, 2, poly_arg_none());
    PolyUOp *out_call = NULL;
    rc = walk ? poly_uop_substitute_many_walk(ctx, &dataflow_call, 1, from, to, 1, &out_call)
              : poly_uop_substitute_many(ctx, &dataflow_call, 1, from, to, 1, &out_call);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_PTR_EQ(out_call->src[0], c2);
    ASSERT_PTR_EQ(out_call->src[1], c2);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, substitute_keeps_call_and_function_bodies_opaque) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *old = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *new_value = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *body = poly_uop_sink1(ctx, old);
  ASSERT_NOT_NULL(ctx);
  ASSERT_NOT_NULL(old);
  ASSERT_NOT_NULL(new_value);
  ASSERT_NOT_NULL(body);

  PolyOps opaque_ops[2] = {POLY_OP_CALL, POLY_OP_FUNCTION};
  for (int i = 0; i < 2; i++) {
    PolyUOp *opaque_src[2] = {body, old};
    PolyUOp *opaque = poly_uop(ctx, opaque_ops[i], POLY_VOID, opaque_src, 2, poly_arg_none());
    PolyUOp *root = poly_uop_sink1(ctx, opaque);
    PolyUOp *from[1] = {old};
    PolyUOp *to[1] = {new_value};
    PolyUOp *rewritten = poly_uop_substitute(ctx, root, from, to, 1);
    ASSERT_NOT_NULL(opaque);
    ASSERT_NOT_NULL(root);
    ASSERT_NOT_NULL(rewritten);
    ASSERT_PTR_NEQ(rewritten, root);
    ASSERT_INT_EQ(rewritten->op, POLY_OP_SINK);
    ASSERT_INT_EQ(rewritten->n_src, 1);

    PolyUOp *rewritten_opaque = rewritten->src[0];
    ASSERT_NOT_NULL(rewritten_opaque);
    ASSERT_INT_EQ(rewritten_opaque->op, opaque_ops[i]);
    ASSERT_INT_EQ(rewritten_opaque->n_src, 2);
    ASSERT_PTR_EQ(rewritten_opaque->src[0], body);
    ASSERT_PTR_EQ(rewritten_opaque->src[0]->src[0], old);
    ASSERT_FALSE(poly_uop_reachable(ctx, rewritten_opaque->src[0], new_value));
    ASSERT_PTR_EQ(rewritten_opaque->src[1], new_value);
    for (int walk = 0; walk <= 1; walk++) {
      PolyUOp *entered = NULL;
      ASSERT_INT_EQ(
          poly_uop_substitute_many_ex(ctx, &root, 1, from, to, 1, walk, true, &entered), 0
      );
      ASSERT_PTR_EQ(entered->src[0]->src[0]->src[0], new_value);
      ASSERT_PTR_EQ(entered->src[0]->src[1], new_value);
      ASSERT_PTR_EQ(opaque->src[0], body);
    }
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, substitute_many_opaque_body_is_root_order_independent) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *old = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *new_value = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *body = poly_uop_sink1(ctx, old);
  ASSERT_NOT_NULL(ctx);
  ASSERT_NOT_NULL(old);
  ASSERT_NOT_NULL(new_value);
  ASSERT_NOT_NULL(body);

  PolyOps opaque_ops[2] = {POLY_OP_CALL, POLY_OP_FUNCTION};
  for (int op_index = 0; op_index < 2; op_index++) {
    PolyUOp *opaque_src[2] = {body, old};
    PolyUOp *opaque =
        poly_uop(ctx, opaque_ops[op_index], POLY_VOID, opaque_src, 2, poly_arg_none());
    ASSERT_NOT_NULL(opaque);

    for (int opaque_first = 0; opaque_first < 2; opaque_first++) {
      PolyUOp *roots[2] = {
          opaque_first ? opaque : body,
          opaque_first ? body : opaque,
      };
      PolyUOp *from[1] = {old};
      PolyUOp *to[1] = {new_value};
      PolyUOp *out[2] = {NULL, NULL};
      ASSERT_INT_EQ(poly_uop_substitute_many(ctx, roots, 2, from, to, 1, out), 0);

      PolyUOp *rewritten_body = out[opaque_first ? 1 : 0];
      PolyUOp *rewritten_opaque = out[opaque_first ? 0 : 1];
      ASSERT_PTR_EQ(rewritten_body, body);
      ASSERT_PTR_EQ(rewritten_body->src[0], old);
      ASSERT_FALSE(poly_uop_reachable(ctx, rewritten_body, new_value));
      ASSERT_NOT_NULL(rewritten_opaque);
      ASSERT_INT_EQ(rewritten_opaque->op, opaque_ops[op_index]);
      ASSERT_INT_EQ(rewritten_opaque->n_src, 2);
      ASSERT_PTR_EQ(rewritten_opaque->src[0], body);
      ASSERT_PTR_EQ(rewritten_opaque->src[1], new_value);
    }
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, substitute_deep_chain_is_iterative) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *expr = x;
  const int depth = 20000;
  for (int i = 0; i < depth; i++) {
    expr = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, expr, one, poly_arg_none());
  }

  PolyUOp *from[1] = {x};
  PolyUOp *to[1] = {y};
  PolyUOp *sub = poly_uop_substitute(ctx, expr, from, to, 1);

  PolyUOp *cur = sub;
  for (int i = 0; i < depth; i++) {
    ASSERT_TRUE(cur->op == POLY_OP_ADD);
    ASSERT_TRUE(cur->src[1] == one);
    cur = cur->src[0];
  }
  ASSERT_TRUE(cur == y);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, ctx_stats_reports_arena_and_scratch_high_water) {
  ASSERT_INT_EQ(poly_ctx_stats(NULL, NULL), -1);

  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyCtxStats stats = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(poly_arena_high_water(poly_ctx_arena(ctx)), stats.arena_high_water);
  ASSERT_INT_EQ(poly_arena_high_water(ctx->scratch), stats.scratch_high_water);
  ASSERT_INT_EQ(stats.scratch_bytes, 0);
  ASSERT_INT_EQ(stats.buffer_owned_bytes, 0);
  ASSERT_INT_EQ(stats.launch_count, 0);
  ASSERT_INT_EQ(stats.runtime_cache_hits, 0);
  ASSERT_INT_EQ(stats.runtime_cache_misses, 0);
  ASSERT_INT_EQ(stats.buffer_read_count, 0);
  ASSERT_INT_EQ(stats.buffer_read_bytes, 0);
  ASSERT_INT_EQ(stats.buffer_write_count, 0);
  ASSERT_INT_EQ(stats.buffer_write_bytes, 0);
  ASSERT_INT_EQ(stats.buffer_copy_count, 0);
  ASSERT_INT_EQ(stats.buffer_copy_bytes, 0);
  ASSERT_INT_EQ(stats.buffer_owned_current_bytes, 0);
  ASSERT_INT_EQ(stats.buffer_owned_source_bytes, 0);

  PolyUOp *borrowed_buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  float borrowed_data[4] = {0};
  PolyBuffer borrowed = poly_buffer_make_host_view(borrowed_data, sizeof(borrowed_data));
  ASSERT_INT_EQ(poly_uop_retain(ctx, borrowed_buf), 0);
  poly_buffer_attach(ctx, borrowed_buf, &borrowed);

  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.buffer_entries, 1);
  ASSERT_INT_EQ(stats.buffer_owned_bytes, 0);

  PolyUOp *owned_buf = poly_test_buffer(ctx, POLY_FLOAT32, 8);
  PolyBuffer *owned_host = NULL;
  ASSERT_INT_EQ(
      poly_buffer_alloc_owned_host(ctx, owned_buf, 8 * sizeof(float), true, &owned_host), 0
  );
  ASSERT_NOT_NULL(owned_host);

  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.buffer_entries, 2);
  ASSERT_INT_EQ(stats.buffer_owned_current_bytes, 8 * sizeof(float));
  ASSERT_INT_EQ(stats.buffer_owned_source_bytes, 0);
  ASSERT_INT_EQ(stats.buffer_owned_bytes, 8 * sizeof(float));

  float write_data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  float read_data[8] = {0};
  ASSERT_INT_EQ(poly_buffer_write(ctx, owned_buf, write_data, sizeof(write_data)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, owned_buf, read_data, sizeof(read_data)), 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.buffer_write_count, 1);
  ASSERT_INT_EQ(stats.buffer_write_bytes, sizeof(write_data));
  ASSERT_INT_EQ(stats.buffer_read_count, 1);
  ASSERT_INT_EQ(stats.buffer_read_bytes, sizeof(read_data));

  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *x = a;
  for (int i = 0; i < 16; i++)
    x = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, x, poly_arg_none());

  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_TRUE(stats.arena_bytes > 0);
  ASSERT_TRUE(stats.arena_high_water >= stats.arena_bytes);
  ASSERT_TRUE(stats.cse_entries >= 17);

  PolyScratchMark mark = poly_ctx_scratch_mark(ctx);
  int n = 0;
  PolyUOp **sorted = poly_toposort_scratch(ctx, x, &n);
  ASSERT_NOT_NULL(sorted);
  ASSERT_INT_EQ(n, 17);

  PolyCtxStats during = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &during), 0);
  ASSERT_TRUE(during.scratch_bytes > 0);
  ASSERT_TRUE(during.scratch_high_water >= during.scratch_bytes);

  poly_ctx_scratch_rewind(ctx, mark);

  PolyCtxStats after = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &after), 0);
  ASSERT_INT_EQ(after.scratch_bytes, 0);
  ASSERT_TRUE(after.scratch_high_water >= during.scratch_high_water);
  ASSERT_INT_EQ(after.arena_bytes, during.arena_bytes);

  poly_uop_release(ctx, borrowed_buf);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, axis_literals_follow_weak_cse_lifetime) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *live = poly_uop_const_int(ctx, 1);
  ASSERT_INT_EQ(poly_uop_retain(ctx, live), 0);
  for (int pass = 0; pass < 3; pass++) {
    for (int i = -1; i <= POLY_MAX_DIMS; i++) {
      PolyUOp *cached = poly_uop_const_int(ctx, i);
      ASSERT_NOT_NULL(cached);
      ASSERT_TRUE(cached == poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i)));
    }
    ASSERT_TRUE(live == poly_uop_const_int(ctx, 1));
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  }
  poly_uop_release(ctx, live);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, ir_collection_evicts_weak_rows_and_preserves_declared_roots) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *logical_leaf = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *logical_one = poly_uop_const_float(ctx, 1.0);
  PolyUOp *logical = poly_uop_add(ctx, logical_leaf, logical_one);
  PolyUOp *physical = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyTensor *tensor =
      poly_tensor_create_with_roots(ctx, logical, physical, POLY_TENSOR_VALUE, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(tensor);

  PolyUOp *raw_two = poly_uop_const_float(ctx, 2.0);
  PolyUOp *raw = poly_uop_mul(ctx, logical, raw_two);
  ASSERT_NOT_NULL(raw);
  ASSERT_INT_EQ(poly_uop_retain(ctx, raw), 0);

  PolyUOp *dead = poly_uop_buffer_f32(ctx, 7);
  for (int i = 0; i < 32; i++)
    dead = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, dead, poly_arg_none());
  ASSERT_NOT_NULL(dead);
  ASSERT_INT_EQ(poly_uop_max_shape_cached(ctx, logical).ndim, 1);
  ASSERT_INT_EQ(poly_uop_max_shape_cached(ctx, raw).ndim, 1);
  ASSERT_INT_EQ(poly_uop_max_shape_cached(ctx, dead).ndim, 1);

  PolyCtxStats before = {0}, after = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &before), 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &after), 0);
  ASSERT_TRUE(after.cse_entries < before.cse_entries);
  ASSERT_TRUE(after.shape_cache_entries < before.shape_cache_entries);

  ASSERT_PTR_EQ(poly_tensor_uop_logical(tensor), logical);
  ASSERT_PTR_EQ(poly_tensor_uop_physical(tensor), physical);
  ASSERT_PTR_EQ(poly_uop_add(ctx, logical_leaf, logical_one), logical);
  ASSERT_PTR_EQ(poly_uop_mul(ctx, logical, raw_two), raw);

  poly_uop_release(ctx, raw);
  poly_tensor_release(tensor);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, partial_external_release_keeps_live_ir_clean) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *raw = poly_uop_const_int(ctx, 7);
  ASSERT_NOT_NULL(raw);
  ASSERT_INT_EQ(poly_uop_retain(ctx, raw), 0);
  ASSERT_INT_EQ(poly_uop_retain(ctx, raw), 0);
  ASSERT_FALSE(ctx->collection_dirty);
  ASSERT_FALSE(ctx->ir_collection_dirty);

  /* Tinygrad keeps the weak-cache row while either strong reference lives. */
  poly_uop_release(ctx, raw);
  ASSERT_FALSE(ctx->collection_dirty);
  ASSERT_FALSE(ctx->ir_collection_dirty);

  poly_uop_release(ctx, raw);
  ASSERT_TRUE(ctx->collection_dirty);
  ASSERT_TRUE(ctx->ir_collection_dirty);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, stats_defers_small_ir_sweep_until_explicit_collect) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *raw = poly_uop_const_int(ctx, 11);
  ASSERT_NOT_NULL(raw);
  ASSERT_INT_EQ(poly_uop_retain(ctx, raw), 0);
  poly_uop_release(ctx, raw);
  ASSERT_TRUE(ctx->ir_collection_dirty);

  PolyCtxStats stats = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  /* Tinygrad counter reads do not run a global UOp trace. */
  ASSERT_TRUE(ctx->ir_collection_dirty);

  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_FALSE(ctx->ir_collection_dirty);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, raw_c_100k_churn_is_reclaimed_only_at_explicit_safe_point) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  PolyCtxStats baseline = {0}, before = {0}, observed = {0}, after = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &baseline), 0);

  double start_ms = poly_now_ms();
  PolyUOp *last = NULL;
  for (int64_t i = 0; i < 100000; i++)
    last = poly_uop0(ctx, POLY_OP_CONST, POLY_INT64, poly_arg_int(i));
  ASSERT_NOT_NULL(last);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &before), 0);
  ASSERT_TRUE(before.cse_entries >= 100000);
  ASSERT_TRUE(before.arena_bytes > baseline.arena_bytes);

  /* Counter reads are observational; raw allocation-only callers choose the
   * explicit collection boundary documented by the C API. */
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &observed), 0);
  ASSERT_INT_EQ(observed.arena_bytes, before.arena_bytes);
  ASSERT_INT_EQ(observed.cse_entries, before.cse_entries);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &after), 0);
  ASSERT_INT_EQ(after.arena_bytes, baseline.arena_bytes);
  ASSERT_INT_EQ(after.cse_entries, baseline.cse_entries);
  ASSERT_TRUE(poly_now_ms() - start_ms < 30000.0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, safe_point_collects_after_bounded_ir_growth) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);

  PolyUOp *dead = poly_uop_const_int(ctx, 13);
  for (int i = 0; i < 4096; i++)
    dead = poly_uop1(ctx, POLY_OP_NEG, POLY_INT32, dead, poly_arg_none());
  ASSERT_NOT_NULL(dead);
  size_t peak = ctx->uop_storage_bytes;
  ASSERT_TRUE(peak > ctx->ir_collection_baseline_bytes + POLY_IR_COLLECTION_MIN_GROWTH);
  ASSERT_INT_EQ(poly_uop_retain(ctx, dead), 0);
  poly_uop_release(ctx, dead);

  ASSERT_INT_EQ(poly_ctx_collect_at_safe_point(ctx), 0);
  ASSERT_FALSE(ctx->ir_collection_dirty);
  ASSERT_TRUE(ctx->uop_storage_bytes < peak);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, safe_point_amortizes_tracing_over_a_live_graph) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *live = poly_uop_const_int(ctx, 1);
  for (int i = 0; i < 8192; i++)
    live = poly_uop1(ctx, POLY_OP_NEG, POLY_INT32, live, poly_arg_none());
  ASSERT_INT_EQ(poly_uop_retain(ctx, live), 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  size_t baseline = ctx->uop_storage_bytes;

  /* A repeated step smaller than the live graph should reuse its interned
   * expressions. Different steps must eventually trigger a full sweep. */
  size_t warm = 0, after[3];
  for (int i = 0; i < 3; i++) {
    PolyUOp *step = poly_uop_const_int(ctx, i < 2 ? 2 : 3);
    for (int j = 0; j < 6144; j++)
      step = poly_uop1(ctx, POLY_OP_NEG, POLY_INT32, step, poly_arg_none());
    ASSERT_INT_EQ(poly_uop_retain(ctx, step), 0);
    poly_uop_release(ctx, step);
    if (!i) warm = ctx->uop_storage_bytes;
    ASSERT_INT_EQ(poly_ctx_collect_at_safe_point(ctx), 0);
    after[i] = ctx->uop_storage_bytes;
  }
  poly_uop_release(ctx, live);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(after[0], warm);
  ASSERT_INT_EQ(after[1], warm);
  ASSERT_INT_EQ(after[2], baseline);
  PASS();
}

TEST(uop, ir_collection_reclaims_dead_uop_storage_and_preserves_live_address) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *one = poly_uop_const_float(ctx, 1.0);
  PolyUOp *live = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, one, poly_arg_none());
  ASSERT_NOT_NULL(live);
  ASSERT_INT_EQ(poly_uop_retain(ctx, live), 0);

  PolyCtxStats baseline = {0}, peak = {0}, after = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &baseline), 0);
  PolyUOp *dead = poly_uop_const_float(ctx, 2.0);
  for (int i = 0; i < 1024; i++)
    dead = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, dead, poly_arg_none());
  ASSERT_NOT_NULL(dead);
  ASSERT_INT_EQ(poly_uop_max_shape_cached(ctx, dead).ndim, 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &peak), 0);
  ASSERT_TRUE(peak.arena_bytes > baseline.arena_bytes);

  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &after), 0);
  ASSERT_TRUE(after.arena_bytes < peak.arena_bytes);
  ASSERT_PTR_EQ(poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, one, poly_arg_none()), live);

  PolyCtxStats stable = after;
  for (int round = 0; round < 64; round++) {
    PolyUOp *churn = poly_uop_const_float(ctx, 1000.0 + round);
    for (int i = 0; i < 32; i++)
      churn = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, churn, poly_arg_none());
    ASSERT_NOT_NULL(churn);
    ASSERT_INT_EQ(poly_uop_max_shape_cached(ctx, churn).ndim, 0);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_PTR_EQ(poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, one, poly_arg_none()), live);
  }
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &after), 0);
  ASSERT_INT_EQ(after.arena_bytes, stable.arena_bytes);
  ASSERT_INT_EQ(after.cse_entries, stable.cse_entries);
  ASSERT_INT_EQ(after.shape_cache_entries, stable.shape_cache_entries);

  poly_uop_release(ctx, live);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, can_run_op_probes_backend_lowering) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int f32 = poly_dtype_id_by_name("float32");
  ASSERT_TRUE(f32 >= 0);

  int64_t add_shape[1] = {4};
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "add", f32, add_shape, 1), 1);

  int64_t mm_shape[3] = {2, 3, 4};
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "matmul", f32, mm_shape, 3), 1);

  int64_t gather_shape[2] = {2, 3};
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "gather", f32, gather_shape, 2), 1);
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "sort", f32, gather_shape, 2), 1);
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "argsort", f32, gather_shape, 2), 1);
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "topk", f32, gather_shape, 2), 1);

  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_HOST, "add", f32, add_shape, 1), 1);
  ASSERT_TRUE(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "add", f32, NULL, -1) < 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, can_run_op_reports_declined_probe_budgets) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int f32 = poly_dtype_id_by_name("float32");
  /* A probe's construction budget is not a backend capability verdict. */
  ASSERT_INT_EQ(
      poly_can_run_op(ctx, POLY_DEVICE_INTERP, "qr", (int)f32, (int64_t[]){17, 17}, 2), -2
  );
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "solve", f32, (int64_t[]){13, 13}, 2), -2);
  ASSERT_INT_EQ(
      poly_can_run_op(ctx, POLY_DEVICE_INTERP, "matmul", f32, (int64_t[]){1, 65, 65}, 3), -2
  );
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "add", f32, (int64_t[]){9000}, 1), -2);
  ASSERT_INT_EQ(poly_can_run_op(ctx, POLY_DEVICE_INTERP, "qr", f32, (int64_t[]){129, 129}, 2), -2);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, ffi_creation_adapters_delegate_to_typed_core) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int f32 = poly_dtype_id_by_name("float32"), i32 = poly_dtype_id_by_name("int32");
  int64_t shape[] = {2, 3};
  ASSERT_PTR_EQ(
      poly_uop_const_int_by_id(ctx, 3, i32), poly_uop_const_int_dtype(ctx, 3, POLY_INT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_const_uint_by_id(ctx, UINT64_MAX, i32),
      poly_uop_const_uint_dtype(ctx, UINT64_MAX, POLY_INT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_const_float_by_id(ctx, 1.5, f32), poly_uop_const_float_dtype(ctx, 1.5, POLY_FLOAT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_full_int_by_id(ctx, shape, 2, 3, i32),
      poly_uop_full_int_dtype(ctx, shape, 2, 3, POLY_INT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_full_uint_by_id(ctx, shape, 2, 3, i32),
      poly_uop_full_uint_dtype(ctx, shape, 2, 3, POLY_INT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_full_float_by_id(ctx, shape, 2, 1.5, f32),
      poly_uop_full_float_dtype(ctx, shape, 2, 1.5, POLY_FLOAT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_full_invalid_by_id(ctx, shape, 2, i32),
      poly_uop_full_invalid_dtype(ctx, shape, 2, POLY_INT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_arange_int_by_id(ctx, 2, 10, 2, i32),
      poly_uop_arange_int_dtype(ctx, 2, 10, 2, POLY_INT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_arange_float_by_id(ctx, 1, 3, 0.5, f32),
      poly_uop_arange_float_dtype(ctx, 1, 3, 0.5, POLY_FLOAT32)
  );
  ASSERT_PTR_EQ(
      poly_uop_linspace_by_id(ctx, 1, 3, 3, f32),
      poly_uop_linspace_dtype(ctx, 1, 3, 3, POLY_FLOAT32)
  );
  ASSERT_PTR_EQ(poly_uop_eye_by_id(ctx, 2, 3, f32), poly_uop_eye_dtype(ctx, 2, 3, POLY_FLOAT32));
  ASSERT_TRUE(poly_uop_full_int_by_id(ctx, shape, 2, 3, -1) == NULL);
  ASSERT_TRUE(poly_uop_arange_float_by_id(ctx, 0, 3, 1, -1) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, collect_ordered_buffers_uses_transient_toposort) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *b = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *val = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *store = poly_uop_store_val(ctx, out, val);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  size_t before = poly_arena_used(poly_ctx_arena(ctx));
  for (int i = 0; i < 128; i++) {
    PolyUOp *ordered[8];
    int n = poly_collect_ordered_buffers(ctx, sink, ordered, 8);
    ASSERT_INT_EQ(n, 3);
    ASSERT_PTR_EQ(ordered[0], out);
    ASSERT_TRUE((ordered[1] == a && ordered[2] == b) || (ordered[1] == b && ordered[2] == a));
  }
  size_t after = poly_arena_used(poly_ctx_arena(ctx));
  ASSERT_INT_EQ(after, before);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, ordered_buffers_keep_shaped_slice_inside_call) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *matrix = poly_uop_reshape(ctx, buffer, (int64_t[]){2, 4}, 2);
  PolyUOp *row = poly_uop_shrink(ctx, matrix, (int64_t[][2]){{1, 2}, {0, 4}}, 2);
  PolyUOp *slice = poly_uop_shrink(ctx, buffer, (int64_t[][2]){{4, 8}}, 1);
  /* Proving a contiguous view can leave both the shaped expression and
   * the canonical flat slice in the storage table. Only the latter is
   * an external storage argument in pinned tensor.pm_replace_buf. */
  ASSERT_NOT_NULL(poly_uop_buffer(ctx, row));
  ASSERT_NOT_NULL(poly_uop_buffer(ctx, slice));
  PolyUOp *ordered[4];
  int n = poly_collect_ordered_buffers(ctx, poly_uop_sink1(ctx, row), ordered, 4);
  bool ok = n == 1 && ordered[0] == buffer;
  n = poly_collect_ordered_buffers(ctx, poly_uop_sink1(ctx, slice), ordered, 4);
  ok = ok && n == 1 && ordered[0] == slice;
  /* A cached slice ceases to be a separate argument when the function writes its base. */
  PolyUOp *store = poly_uop_store_val(ctx, buffer, poly_uop_const_float(ctx, 3));
  PolyUOp *sink = poly_uop2(ctx, POLY_OP_SINK, POLY_VOID, slice, store, poly_arg_none());
  n = poly_collect_ordered_buffers(ctx, sink, ordered, 4);
  ok = ok && n == 1 && ordered[0] == buffer;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, ordered_buffers_count_unique_outputs_beyond_capacity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *input = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *outputs[32], *stores[64];
  for (int i = 0; i < 32; i++) {
    outputs[i] = poly_test_buffer(ctx, POLY_FLOAT32, 4);
    stores[i] = stores[i + 32] = poly_uop_store_val(ctx, outputs[i], input);
  }
  PolyUOp *sink = poly_uop_sink_n(ctx, stores, 64);
  PolyUOp *prefix[2], **all = NULL;
  int n = 0;
  ASSERT_INT_EQ(poly_collect_ordered_buffers(ctx, sink, prefix, 2), 33);
  ASSERT_TRUE(poly_collect_ordered_buffers_alloc(ctx, sink, &all, &n));
  ASSERT_INT_EQ(n, 33);
  ASSERT_PTR_EQ(prefix[0], all[0]);
  ASSERT_PTR_EQ(prefix[1], all[1]);
  for (int i = 0; i < 32; i++)
    ASSERT_PTR_EQ(all[i], outputs[i]);
  ASSERT_PTR_EQ(all[32], input);
  free(all);
  poly_ctx_destroy(ctx);
  PASS();
}

/* Ops helpers */

TEST(uop, unshard_keeps_sorted_axes_and_explicit_ranges) {
  /* Current UOp.unshard stores one RANGE per sorted sharded axis
   * (`tinygrad/uop/ops.py:667-681`). */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *storage = poly_uop_buffer_f32(ctx, 4);
  int64_t local_shape[] = {2, 2};
  PolyUOp *local = poly_uop_reshape(ctx, storage, local_shape, 2);
  PolyUOp *r0 = poly_uop_range_by_id(ctx, 2, -1, POLY_AXIS_DEVICE);
  PolyUOp *r1 = poly_uop_range_by_id(ctx, 2, -2, POLY_AXIS_DEVICE);
  int64_t axes[] = {1, 0};
  PolyUOp *ranges[] = {r1, r0};
  PolyUOp *unshard = poly_uop_unshard(ctx, local, axes, ranges, 2);

  ASSERT_NOT_NULL(unshard);
  ASSERT_INT_EQ(unshard->op, POLY_OP_UNSHARD);
  ASSERT_INT_EQ(unshard->n_src, 3);
  ASSERT_PTR_EQ(unshard->src[0], local);
  ASSERT_PTR_EQ(unshard->src[1], r0);
  ASSERT_PTR_EQ(unshard->src[2], r1);
  ASSERT_INT_EQ(unshard->arg.kind, POLY_ARG_INT_TUPLE);
  ASSERT_INT_EQ(unshard->arg.int_tuple.n, 2);
  ASSERT_INT_EQ(unshard->arg.int_tuple.vals[0], 0);
  ASSERT_INT_EQ(unshard->arg.int_tuple.vals[1], 1);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, unshard), 2);
  const int64_t *shape = poly_uop_max_shape_dims(ctx, unshard);
  ASSERT_NOT_NULL(shape);
  ASSERT_INT_EQ(shape[0], 4);
  ASSERT_INT_EQ(shape[1], 4);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ops, op_name) {
  ASSERT_EQ(poly_op_name((PolyOps)0), NULL);
  ASSERT_STR_EQ(poly_op_name(POLY_OP_ADD), "ADD");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_CONST), "CONST");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_SINK), "SINK");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_RESHAPE), "RESHAPE");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_STAGE), "STAGE");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_UNSHARD), "UNSHARD");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_RECIPROCAL), "RECIP");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_CDIV), "TRUNCDIV");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_CMOD), "TRUNCMOD");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_FLOORDIV), "DIV");
  ASSERT_STR_EQ(poly_op_name(POLY_OP_FLOORMOD), "MOD");
  PASS();
}

TEST(ops, op_value_matches_tinygrad_sort_order) {
  /* Tinygrad v0.15.0 Ops.value determines the order of common ops. */
  static const struct {
    PolyOps op;
    int value;
  } expected[] = {
      {POLY_OP_SPECIAL, 1},
      {POLY_OP_BUFFER, 2},
      {POLY_OP_ALLOC, 3},
      {POLY_OP_EXTERN, 4},
      {POLY_OP_NOOP, 5},
      {POLY_OP_REWRITE_ERROR, 6},
      {POLY_OP_PARAM, 7},
      {POLY_OP_CALL, 9},
      {POLY_OP_PROGRAM, 10},
      {POLY_OP_LINEAR, 11},
      {POLY_OP_SOURCE, 12},
      {POLY_OP_BINARY, 13},
      {POLY_OP_SINK, 14},
      {POLY_OP_AFTER, 15},
      {POLY_OP_STACK, 16},
      {POLY_OP_INDEX, 18},
      {POLY_OP_SHRINK, 19},
      {POLY_OP_LOAD, 20},
      {POLY_OP_STORE, 21},
      {POLY_OP_WMMA, 22},
      {POLY_OP_CAST, 23},
      {POLY_OP_BITCAST, 24},
      {POLY_OP_EXP2, 25},
      {POLY_OP_LOG2, 26},
      {POLY_OP_SIN, 27},
      {POLY_OP_SQRT, 28},
      {POLY_OP_RECIPROCAL, 29},
      {POLY_OP_NEG, 30},
      {POLY_OP_TRUNC, 31},
      {POLY_OP_ADD, 32},
      {POLY_OP_MUL, 33},
      {POLY_OP_SHL, 34},
      {POLY_OP_SHR, 35},
      {POLY_OP_CDIV, 36},
      {POLY_OP_MAX, 37},
      {POLY_OP_CMOD, 38},
      {POLY_OP_CMPLT, 39},
      {POLY_OP_CMPNE, 40},
      {POLY_OP_CMPEQ, 41},
      {POLY_OP_XOR, 42},
      {POLY_OP_OR, 43},
      {POLY_OP_AND, 44},
      {POLY_OP_THREEFRY, 45},
      {POLY_OP_SUB, 46},
      {POLY_OP_FDIV, 47},
      {POLY_OP_POW, 48},
      {POLY_OP_FLOORDIV, 49},
      {POLY_OP_FLOORMOD, 50},
      {POLY_OP_WHERE, 51},
      {POLY_OP_MULACC, 52},
      {POLY_OP_BARRIER, 53},
      {POLY_OP_RANGE, 54},
      {POLY_OP_IF, 55},
      {POLY_OP_END, 56},
      {POLY_OP_ENDIF, 57},
      {POLY_OP_CONST, 59},
      {POLY_OP_CONTIGUOUS_BACKWARD, 60},
      {POLY_OP_DETACH, 61},
      {POLY_OP_STAGE, 62},
      {POLY_OP_COPY, 63},
      {POLY_OP_MSELECT, 64},
      {POLY_OP_MSTACK, 65},
      {POLY_OP_RESHAPE, 67},
      {POLY_OP_PERMUTE, 68},
      {POLY_OP_EXPAND, 69},
      {POLY_OP_PAD, 70},
      {POLY_OP_REDUCE, 72},
      {POLY_OP_ALLREDUCE, 73},
      {POLY_OP_FUNCTION, 75},
      {POLY_OP_GROUP, 76},
      {POLY_OP_TUPLE, 77},
      {POLY_OP_GETTUPLE, 78},
      {POLY_OP_CUSTOM, 79},
      {POLY_OP_CUSTOMI, 80},
      {POLY_OP_INS, 81},
      {POLY_OP_CONTIGUOUS, 82},
      {POLY_OP_CUSTOM_FUNCTION, 83},
      {POLY_OP_FLIP, 84},
      {POLY_OP_UNSHARD, 85},
      {POLY_OP_UNIQUE, 86},
      {POLY_OP_DEVICE, 87},
  };
  ASSERT_INT_EQ(sizeof(expected) / sizeof(expected[0]), POLY_OP_COUNT - 1);
  for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); i++)
    ASSERT_INT_EQ(poly_op_value(expected[i].op), expected[i].value);
  PASS();
}

TEST(uop, constructor_rejects_null_children) {
  /* Tinygrad UOp sources are always UOps. Reject malformed C graphs at entry. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *src[] = {poly_uop_const_int(ctx, 1), NULL};
  ASSERT_TRUE(poly_uop(ctx, POLY_OP_ADD, POLY_WEAKINT, src, 2, poly_arg_none()) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, copy_uses_current_one_source_device_arg) {
  /* tinygrad@2026-08-22/a9069c177a9d uop/ops.py:745-748 stores the
   * destination in COPY.arg; DEVICE is placement metadata, not a source. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *value =
      poly_uop_new_buffer(ctx, poly_device_uop_from_name(ctx, "CPU"), 4, POLY_FLOAT32, 0);
  PolyUOp *cuda = poly_device_uop_from_name(ctx, "CUDA");
  ASSERT_NOT_NULL(value);
  ASSERT_NOT_NULL(cuda);

  PolyUOp *copy = poly_uop_copy_to_device(ctx, value, cuda);
  ASSERT_NOT_NULL(copy);
  ASSERT_INT_EQ(copy->op, POLY_OP_COPY);
  ASSERT_INT_EQ(copy->n_src, 1);
  ASSERT_PTR_EQ(copy->src[0], value);
  ASSERT_INT_EQ(copy->arg.kind, POLY_ARG_STRING);
  ASSERT_STR_EQ(copy->arg.str, "CUDA");
  ASSERT_INT_EQ(poly_uop_device(copy), POLY_DEVICE_CUDA);

  PolyUOp *retired_src[2] = {value, cuda};
  ASSERT_TRUE(poly_uop(ctx, POLY_OP_COPY, POLY_FLOAT32, retired_src, 2, poly_arg_none()) == NULL);
  PolyUOp *unique = poly_uop0(ctx, POLY_OP_UNIQUE, POLY_VOID, poly_arg_int(9));
  PolyUOp *retired_buffer_src[2] = {unique, cuda};
  ASSERT_TRUE(
      poly_uop(ctx, POLY_OP_BUFFER, POLY_FLOAT32, retired_buffer_src, 2, poly_arg_int(4)) == NULL
  );
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ops, opset) {
  ASSERT_TRUE(poly_opset_has(POLY_GROUP_UNARY, POLY_OP_EXP2));
  ASSERT_TRUE(poly_opset_has(POLY_GROUP_UNARY, POLY_OP_NEG));
  ASSERT_FALSE(poly_opset_has(POLY_GROUP_UNARY, POLY_OP_ADD));

  ASSERT_TRUE(poly_opset_has(POLY_GROUP_BINARY, POLY_OP_ADD));
  ASSERT_TRUE(poly_opset_has(POLY_GROUP_BINARY, POLY_OP_MUL));
  ASSERT_FALSE(poly_opset_has(POLY_GROUP_BINARY, POLY_OP_NEG));

  ASSERT_TRUE(poly_opset_has(POLY_GROUP_ALU, POLY_OP_ADD));
  ASSERT_TRUE(poly_opset_has(POLY_GROUP_ALU, POLY_OP_NEG));
  ASSERT_TRUE(poly_opset_has(POLY_GROUP_ALU, POLY_OP_WHERE));
  ASSERT_FALSE(poly_opset_has(POLY_GROUP_ALU, POLY_OP_CONST));

  ASSERT_TRUE(poly_opset_has(POLY_GROUP_MOVEMENT, POLY_OP_RESHAPE));
  ASSERT_TRUE(poly_opset_has(POLY_GROUP_MOVEMENT, POLY_OP_PERMUTE));
  ASSERT_FALSE(poly_opset_has(POLY_GROUP_MOVEMENT, POLY_OP_ADD));

  ASSERT_TRUE(poly_opset_has(POLY_GROUP_COMMUTATIVE, POLY_OP_ADD));
  ASSERT_TRUE(poly_opset_has(POLY_GROUP_COMMUTATIVE, POLY_OP_MUL));
  ASSERT_FALSE(poly_opset_has(POLY_GROUP_COMMUTATIVE, POLY_OP_SUB));
  PASS();
}

/* Pretty-print */

TEST(uop, print_const) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(3.14));
  char *s = poly_uop_str(c);
  ASSERT_NOT_NULL(s);
  /* Should contain "CONST" and "float" and "3.14" */
  ASSERT_TRUE(strstr(s, "CONST") != NULL);
  ASSERT_TRUE(strstr(s, "float") != NULL);
  ASSERT_TRUE(strstr(s, "3.14") != NULL);
  free(s);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, print_graph_includes_shared_dependencies_once) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_const_int(ctx, 7);
  PolyUOp *sum = poly_uop_add(ctx, x, x);
  char *text = poly_uop_graph_str(sum);
  bool complete =
      text && strstr(text, "UOp(CONST,") && strstr(text, "UOp(ADD,") && strstr(text, " <- ");
  int lines = 0;
  if (text)
    for (const char *p = text; *p; p++)
      lines += *p == '\n';
  free(text);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(complete);
  ASSERT_EQ(lines, 2);
  ASSERT_TRUE(poly_uop_graph_str(NULL) == NULL);
  PASS();
}

TEST(uop, print_float_arg_round_trips_double) {
  /* Pinned tinygrad UOp.argstr uses Python's round-trippable float repr
   * (uop/ops.py:166-171). Diagnostic serialization must not collapse distinct
   * double values to the six significant digits provided by plain %g. */
  PolyCtx *ctx = poly_ctx_new();
  double expected = 1.0 / 3.0;
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(expected));
  char *s = poly_uop_str(c);
  ASSERT_NOT_NULL(s);

  const char *arg = strstr(s, ", 0.");
  ASSERT_NOT_NULL(arg);
  char *end = NULL;
  double parsed = strtod(arg + 2, &end);
  ASSERT_TRUE(end != arg + 2);
  ASSERT_TRUE(parsed == expected);

  free(s);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, print_preserves_reduce_arg) {
  /* Tinygrad 2026-08-22/a9069c177a9d UOp.argstr (uop/ops.py:166-168)
   * preserves the complete REDUCE operation and axis count. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *input = poly_test_buffer(ctx, POLY_FLOAT32, 6);

  PolyUOp *reduce =
      poly_uop1(ctx, POLY_OP_REDUCE, POLY_FLOAT32, input, poly_arg_reduce(POLY_OP_ADD, 2));
  char *reduce_s = poly_uop_str(reduce);
  ASSERT_NOT_NULL(reduce_s);
  ASSERT_STR_EQ(reduce_s, "UOp(REDUCE, float, (ADD,2), src=1)");

  free(reduce_s);
  poly_ctx_destroy(ctx);
  PASS();
}

/* Arena basics */

TEST(arena, allocation_alignment_and_growth) {
  PolyArena *a = poly_arena_new(31);
  bool ok = a != NULL;
  for (int repeat = 0; ok && repeat < 3; repeat++) {
    for (size_t align = 1; ok && align <= 64; align *= 2) {
      void *p = poly_arena_alloc(a, 17, align);
      ok = p && (uintptr_t)p % align == 0;
      if (p) memset(p, 0x5a, 17);
    }
    poly_arena_reset(a);
  }
  if (a) poly_arena_destroy(a);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(arena, overflow_preserves_allocation_state) {
  PolyArena *a = poly_arena_new(64);
  ASSERT_NOT_NULL(a);
  PolyArenaMark before = poly_arena_mark(a);
  bool rejected = poly_arena_alloc(a, SIZE_MAX, 8) == NULL;
  rejected &= poly_arena_alloc(a, 16, 3) == NULL;
  PolyArena *oversized = poly_arena_new(SIZE_MAX);
  rejected &= oversized == NULL;
  if (oversized) poly_arena_destroy(oversized);
  PolyArenaMark after = poly_arena_mark(a);
  bool unchanged = before.head == after.head && before.used == after.used &&
                   before.total_used == after.total_used;
  poly_arena_destroy(a);
  ASSERT_TRUE(rejected && unchanged);
  PASS();
}

TEST(arena, alloc_and_destroy) {
  PolyArena *a = poly_arena_new(1024);
  ASSERT_NOT_NULL(a);

  void *p1 = poly_arena_alloc(a, 64, 8);
  ASSERT_NOT_NULL(p1);
  void *p2 = poly_arena_alloc(a, 128, 8);
  ASSERT_NOT_NULL(p2);
  ASSERT_PTR_NEQ(p1, p2);

  ASSERT_TRUE(poly_arena_used(a) >= 192);
  poly_arena_destroy(a);
  PASS();
}

TEST(arena, large_alloc) {
  PolyArena *a = poly_arena_new(64); /* tiny initial block */
  /* allocate more than initial capacity */
  void *p = poly_arena_alloc(a, 256, 8);
  ASSERT_NOT_NULL(p);
  poly_arena_destroy(a);
  PASS();
}

TEST(arena, reset) {
  PolyArena *a = poly_arena_new(1024);
  poly_arena_alloc(a, 512, 8);
  ASSERT_TRUE(poly_arena_used(a) >= 512);
  poly_arena_reset(a);
  ASSERT_INT_EQ(poly_arena_used(a), 0);
  /* Can allocate again after reset */
  void *p = poly_arena_alloc(a, 64, 8);
  ASSERT_NOT_NULL(p);
  poly_arena_destroy(a);
  PASS();
}

/* Hashmap */

static bool int_key_eq(const void *a, const void *b) {
  return *(const int *)a == *(const int *)b;
}

TEST(hashmap, basic_set_get) {
  PolyMap *m = poly_map_new(16);
  ASSERT_NOT_NULL(m);

  int key1 = 42;
  int key2 = 99;
  poly_map_set(m, 42, &key1, (void *)(uintptr_t)100, int_key_eq);
  poly_map_set(m, 99, &key2, (void *)(uintptr_t)200, int_key_eq);

  ASSERT_INT_EQ(poly_map_len(m), 2);
  ASSERT_EQ((uintptr_t)poly_map_get(m, 42, &key1, int_key_eq), 100);
  ASSERT_EQ((uintptr_t)poly_map_get(m, 99, &key2, int_key_eq), 200);

  int key3 = 77;
  ASSERT_EQ(poly_map_get(m, 77, &key3, int_key_eq), NULL);

  poly_map_destroy(m);
  PASS();
}

TEST(hashmap, remove) {
  PolyMap *m = poly_map_new(16);
  int key1 = 42;
  poly_map_set(m, 42, &key1, (void *)(uintptr_t)100, int_key_eq);
  ASSERT_INT_EQ(poly_map_len(m), 1);

  poly_map_remove(m, 42, &key1, int_key_eq);
  ASSERT_INT_EQ(poly_map_len(m), 0);
  ASSERT_EQ(poly_map_get(m, 42, &key1, int_key_eq), NULL);

  poly_map_destroy(m);
  PASS();
}

TEST(hashmap, grow) {
  PolyMap *m = poly_map_new(4);
  int keys[100];
  for (int i = 0; i < 100; i++) {
    keys[i] = i;
    poly_map_set(m, (uint32_t)i, &keys[i], (void *)(uintptr_t)(i + 1000), int_key_eq);
  }
  ASSERT_INT_EQ(poly_map_len(m), 100);

  /* verify all values */
  for (int i = 0; i < 100; i++) {
    void *v = poly_map_get(m, (uint32_t)i, &keys[i], int_key_eq);
    ASSERT_EQ((uintptr_t)v, (uintptr_t)(i + 1000));
  }

  poly_map_destroy(m);
  PASS();
}

typedef struct {
  unsigned int mask;
  int visits[12];
} MapFilter;

static bool retain_selected(const void *key, void *value, void *data) {
  MapFilter *filter = data;
  int index = *(const int *)key;
  filter->visits[index]++;
  return value == key && (filter->mask & (1u << index));
}

TEST(hashmap, retain_wraparound_clusters_and_reinsert) {
  /* All subsets of a 75%-full map with equal hashes, a cluster crossing
   * slot zero, and holes that cannot be filled past an entry's home. */
  int keys[12];
  const uint32_t hashes[] = {14, 1, 15, 14, 0, 0, 13, 17, 7, 7, 9, 8};
  PolyMap *map = poly_map_new(16);
  ASSERT_NOT_NULL(map);
  for (unsigned int mask = 0; mask < (1u << 12); mask++) {
    poly_map_clear(map);
    MapFilter filter = {.mask = mask};
    for (int i = 0; i < 12; i++) {
      keys[i] = i;
      poly_map_set(map, hashes[i], &keys[i], &keys[i], int_key_eq);
    }
    poly_map_retain(map, retain_selected, &filter);
    int remaining = 0;
    for (int i = 0; i < 12; i++) {
      ASSERT_INT_EQ(filter.visits[i], 1);
      bool kept = (mask & (1u << i)) != 0;
      ASSERT_PTR_EQ(poly_map_get(map, hashes[i], &keys[i], int_key_eq), kept ? &keys[i] : NULL);
      remaining += kept;
    }
    ASSERT_INT_EQ(poly_map_len(map), remaining);
    for (int i = 11; i >= 0; i--)
      if (!(mask & (1u << i))) poly_map_set(map, hashes[i], &keys[i], &keys[i], int_key_eq);
    ASSERT_INT_EQ(poly_map_len(map), 12);
    for (int i = 0; i < 12; i++)
      ASSERT_PTR_EQ(poly_map_get(map, hashes[i], &keys[i], int_key_eq), &keys[i]);
  }
  poly_map_destroy(map);
  PASS();
}

TEST(hashmap, null_helpers_are_noops) {
  poly_map_destroy(NULL);
  poly_map_clear(NULL);
  poly_map_foreach(NULL, NULL, NULL);
  ASSERT_INT_EQ(poly_map_len(NULL), 0);
  PASS();
}

/* Toposort gate and enter_calls */

static bool gate_skip_neg(PolyUOp *u) {
  return u->op != POLY_OP_NEG;
}

TEST(uop, toposort_gate_skips_subtree) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *neg = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, a, poly_arg_none());
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  /* ADD(NEG(a), b) -- gate skips NEG, so NEG and a should not appear */
  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, neg, b, poly_arg_none());

  int n = 0;
  PolyUOp **topo = poly_uop_toposort_ex(ctx, add, &n, gate_skip_neg, true);
  /* Only b and add should be in the result (NEG subtree skipped) */
  ASSERT_INT_EQ(n, 2);
  bool found_neg = false, found_a = false;
  for (int i = 0; i < n; i++) {
    if (topo[i] == neg) found_neg = true;
    if (topo[i] == a) found_a = true;
  }
  ASSERT_TRUE(!found_neg);
  ASSERT_TRUE(!found_a);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_enter_calls_false) {
  const PolyOps opaque_ops[] = {POLY_OP_CALL, POLY_OP_FUNCTION};
  for (int op_idx = 0; op_idx < 2; op_idx++) {
    PolyCtx *ctx = poly_ctx_new();
    /* Build: CALL/FUNCTION(callee_body, arg1)
     * callee_body = ADD(c1, c2), arg1 = CONST(42). */
    PolyUOp *c1 = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
    PolyUOp *c2 = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
    PolyUOp *callee_body = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, c1, c2, poly_arg_none());
    PolyUOp *arg1 = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(42.0));
    PolyUOp *opaque =
        poly_uop2(ctx, opaque_ops[op_idx], POLY_FLOAT32, callee_body, arg1, poly_arg_none());

    int n_all = 0;
    PolyUOp **topo_all = poly_uop_toposort_ex(ctx, opaque, &n_all, NULL, true);
    ASSERT_NOT_NULL(topo_all);
    ASSERT_INT_EQ(n_all, 5);

    int n_no = 0;
    PolyUOp **topo_no = poly_uop_toposort_ex(ctx, opaque, &n_no, NULL, false);
    ASSERT_NOT_NULL(topo_no);
    ASSERT_INT_EQ(n_no, 2);
    bool found_callee = false;
    for (int i = 0; i < n_no; i++) {
      if (topo_no[i] == callee_body || topo_no[i] == c1 || topo_no[i] == c2) found_callee = true;
    }
    ASSERT_TRUE(!found_callee);
    ASSERT_TRUE(topo_no[0] == arg1);
    ASSERT_TRUE(topo_no[1] == opaque);

    PolyUOp *body_only =
        poly_uop1(ctx, opaque_ops[op_idx], POLY_FLOAT32, callee_body, poly_arg_none());
    int n_body_only = 0;
    PolyUOp **topo_body_only = poly_uop_toposort_ex(ctx, body_only, &n_body_only, NULL, false);
    ASSERT_NOT_NULL(topo_body_only);
    ASSERT_INT_EQ(n_body_only, 1);
    ASSERT_PTR_EQ(topo_body_only[0], body_only);

    poly_ctx_destroy(ctx);
  }
  PASS();
}

/* Range helpers (poly_uop_no_range / poly_uop_in_ranges / poly_uop_ranges) *
 * Each test mirrors a tinygrad ground-truth case verified against
 * references/tinygrad_latest (conda env tiny). Ground-truth generator:
 *   PYTHONPATH=.../references/tinygrad_latest python /tmp/tg_ranges_gt.py
 *
 * Semantics differ between `no_range` and `ranges`:
 *   - no_range(u)   : walks backward slice, True iff no RANGE anywhere
 *                     (structural — doesn't subtract ended ranges).
 *   - u.ranges      : set of *active* ranges at u's position — REDUCE,
 *                     STORE, END, BUFFERIZE, WMMA, CALL, COPY
 *                     end their trailing RANGE srcs. */

static PolyUOp *make_range(PolyCtx *ctx, int64_t n, int64_t axis_id) {
  PolyUOp *size = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(n));
  return poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, size, poly_arg_range(axis_id, POLY_AXIS_LOOP));
}

TEST(uop, no_range_const) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  /* [tg] CONST   no_range=True */
  ASSERT_TRUE(poly_uop_no_range(ctx, c));
  ASSERT_INT_EQ(poly_uop_ranges(ctx, c, (PolyUOp *[8]){0}, 8), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, no_range_bare_range) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  /* [c1] RANGE(5,0)  no_range=False  |ranges|=1 (contains self) */
  ASSERT_TRUE(!poly_uop_no_range(ctx, r));
  PolyUOp *rs[8] = {0};
  int n = poly_uop_ranges(ctx, r, rs, 8);
  ASSERT_INT_EQ(n, 1);
  ASSERT_TRUE(rs[0] == r);
  ASSERT_TRUE(poly_uop_in_ranges(ctx, r, r));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, no_range_expr_r_plus_3) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  PolyUOp *e = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, r, c, poly_arg_none());
  /* [c2] r+3   no_range=False  |ranges|=1 */
  ASSERT_TRUE(!poly_uop_no_range(ctx, e));
  PolyUOp *rs[8] = {0};
  int n = poly_uop_ranges(ctx, e, rs, 8);
  ASSERT_INT_EQ(n, 1);
  ASSERT_TRUE(rs[0] == r);
  ASSERT_TRUE(poly_uop_in_ranges(ctx, e, r));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, reduce_keeps_ordered_loop) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOOP);
  PolyUOp *red = poly_uop_reduce(ctx, POLY_OP_ADD, r, &r, 1);
  ASSERT_NOT_NULL(red);
  ASSERT_PTR_EQ(red->src[0], r);
  ASSERT_PTR_EQ(red->src[1], r);
  PolyUOp *active[1];
  ASSERT_EQ(poly_uop_ranges(ctx, red, active, 1), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, no_range_reduce_ends_range) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  PolyUOp *e = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, r, c, poly_arg_none());
  PolyUOp *red_src[2] = {e, r};
  PolyUOp *red =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_INT32, red_src, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  /* [c3] REDUCE(r+3, r)  no_range=False (r still in backward slice)
   *                      |ranges|=0  (r is ended by the reduce) */
  ASSERT_TRUE(!poly_uop_no_range(ctx, red));
  PolyUOp *rs[8] = {0};
  int n = poly_uop_ranges(ctx, red, rs, 8);
  ASSERT_INT_EQ(n, 0);
  ASSERT_TRUE(!poly_uop_in_ranges(ctx, red, r));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, ranges_two_ranges_union) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *r2 = make_range(ctx, 7, 1);
  PolyUOp *e = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, r, r2, poly_arg_none());
  /* [c4] r+r2  |ranges|=2 */
  PolyUOp *rs[8] = {0};
  int n = poly_uop_ranges(ctx, e, rs, 8);
  ASSERT_INT_EQ(n, 2);
  ASSERT_TRUE(poly_uop_in_ranges(ctx, e, r));
  ASSERT_TRUE(poly_uop_in_ranges(ctx, e, r2));
  poly_ctx_destroy(ctx);
  PASS();
}

static PolyUOp *capacity_coordinate(PolyCtx *ctx, int first, int count, PolyUOp **ranges) {
  PolyUOp *idx = NULL;
  for (int i = 0; i < count; i++) {
    ranges[i] = poly_uop1(
        ctx, POLY_OP_RANGE, POLY_WEAKINT, poly_uop_const_int(ctx, 2),
        poly_arg_range(first + i, POLY_AXIS_WEAK)
    );
    idx = idx ? poly_uop_add(ctx, idx, ranges[i]) : ranges[i];
  }
  return idx;
}

TEST(uop, range_capacity_query_is_atomic) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[20], *out[20];
  PolyUOp *idx = capacity_coordinate(ctx, 0, 20, ranges);
  for (int i = 0; i < 20; i++)
    out[i] = idx;
  int short_count = poly_uop_ranges(ctx, idx, out, 16);
  bool untouched = true;
  for (int i = 0; i < 20; i++)
    untouched &= out[i] == idx;
  int full_count = poly_uop_ranges(ctx, idx, out, 20);
  bool complete = true;
  for (int i = 0; i < 20; i++)
    complete &= out[i] == ranges[i];
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(short_count, -1);
  ASSERT_TRUE(untouched);
  ASSERT_INT_EQ(full_count, 20);
  ASSERT_TRUE(complete);
  PASS();
}

TEST(uop, range_capacity_ending_preserves_insertion_order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[4], *out[4];
  PolyUOp *idx = capacity_coordinate(ctx, 0, 4, ranges);
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, idx, ranges[0], poly_arg_none());
  int count = poly_uop_ranges(ctx, end, out, 4);
  bool ordered = count == 3;
  for (int i = 0; ordered && i < 3; i++)
    ordered &= out[i] == ranges[i + 1];
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ordered);
  PASS();
}

TEST(uop, range_capacity_range_precedes_its_dependencies) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *dependency = poly_uop_range_by_id(ctx, 2, 0, POLY_AXIS_LOOP);
  PolyUOp *src[] = {poly_uop_const_int(ctx, 2), dependency};
  PolyUOp *range =
      poly_uop(ctx, POLY_OP_RANGE, POLY_WEAKINT, src, 2, poly_arg_range(42, POLY_AXIS_LOOP));
  PolyUOp *out[2];
  int count = poly_uop_ranges(ctx, range, out, 2);
  bool ordered = count == 2 && out[0] == range && out[1] == dependency;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ordered);
  PASS();
}

TEST(uop, decomposition_owner_long_to_double_keeps_precision) {
  const int64_t values[] = {
      INT64_C(1099511693313), -INT64_C(1099511693313), INT64_C(4294967297), -INT64_C(4294967297)};
  PolyCtx *ctx = poly_ctx_new();
  bool exact = true, no_float32 = true;
  for (int i = 0; i < 4; i++) {
    PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_INT64, poly_arg_int(values[i]));
    PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT64, value, poly_arg_dtype(POLY_FLOAT64));
    unsigned char rewrite_ctx = 0;
    PolyUOp *ret = poly_graph_rewrite_ctx_ex(ctx, cast, poly_pm_long_decomp(), &rewrite_ctx, true);
    int n = 0;
    PolyUOp **topo = ret ? poly_uop_toposort_alloc(ctx, ret, &n) : NULL;
    if (!topo) exact = false;
    for (int j = 0; j < n; j++)
      no_float32 &= !poly_dtype_eq(topo[j]->dtype, POLY_FLOAT32);
    poly_uop_toposort_free(topo);
    PolyUOp *folded = ret ? poly_graph_rewrite(ctx, ret, poly_symbolic()) : NULL;
    exact &= folded && folded->op == POLY_OP_CONST && folded->arg.kind == POLY_ARG_FLOAT &&
             folded->arg.f == (double)values[i];
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(no_float32);
  ASSERT_TRUE(exact);
  PASS();
}

TEST(uop, range_capacity_materialization_ends_every_range) {
  /* Pinned bufferize_to_store sorts the complete idx.ranges, independent of
   * Tensor rank. This is one flattened coordinate containing twenty ranges. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[20];
  PolyUOp *idx = capacity_coordinate(ctx, 0, 20, ranges);
  PolyUOp *value = poly_uop_const_typed(ctx, POLY_FLOAT32, 1);
  PolyUOp *stage = poly_uop2(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, value, idx,
      poly_arg_bufferize_opts("CPU", POLY_ADDR_GLOBAL, false)
  );
  int slot = 0;
  PolyUOp *ret = poly_graph_rewrite_ctx_ex2(ctx, stage, poly_pm_add_buffers(), &slot, true, true);
  bool complete = ret && ret->op == POLY_OP_AFTER && ret->n_src == 2;
  PolyUOp *end = complete ? ret->src[1] : NULL;
  complete &= end && end->op == POLY_OP_END && end->n_src == 21;
  for (int i = 0; complete && i < 20; i++)
    complete &= end->src[i + 1] == ranges[i];
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(complete);
  PASS();
}

TEST(uop, range_capacity_materialization_merges_every_range) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[40];
  PolyUOp *idx = capacity_coordinate(ctx, 0, 20, ranges);
  PolyUOp *target_idx = capacity_coordinate(ctx, 20, 20, ranges + 20);
  PolyUOp *buf = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 21, POLY_DEVICE_CPU);
  PolyUOp *target = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, buf, target_idx, poly_arg_none());
  PolyUOp *store = poly_uop_store_val(ctx, target, poly_uop_const_typed(ctx, POLY_FLOAT32, 1));
  PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, POLY_FLOAT32, buf, store, poly_arg_none());
  PolyUOp *stage = poly_uop2(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, after, idx,
      poly_arg_bufferize_opts("CPU", POLY_ADDR_GLOBAL, false)
  );
  int slot = 0;
  PolyUOp *ret = poly_graph_rewrite_ctx_ex2(ctx, stage, poly_pm_add_buffers(), &slot, true, true);
  bool complete = ret && ret->op == POLY_OP_AFTER && ret->n_src == 2 && ret->src[0] == buf;
  PolyUOp *end = complete ? ret->src[1] : NULL;
  complete &= end && end->op == POLY_OP_END && end->n_src == 41;
  for (int i = 0; complete && i < 40; i++)
    complete &= end->src[i + 1] == ranges[i];
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(complete);
  PASS();
}

TEST(uop, range_capacity_materialization_sorts_complete_keys) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t extra0 = 0, extra1 = 1;
  PolyUOp *bound = poly_uop_const_int(ctx, 2);
  PolyUOp *a = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(3, POLY_AXIS_WEAK, &extra0, 1)
  );
  PolyUOp *b = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(3, POLY_AXIS_WEAK, &extra1, 1)
  );
  PolyUOp *idx = poly_uop_add(ctx, b, a);
  PolyUOp *stage = poly_uop2(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, poly_uop_const_typed(ctx, POLY_FLOAT32, 1), idx,
      poly_arg_bufferize_opts("CPU", POLY_ADDR_GLOBAL, false)
  );
  int slot = 0;
  PolyUOp *ret = poly_graph_rewrite_ctx_ex2(ctx, stage, poly_pm_add_buffers(), &slot, true, true);
  bool sorted = ret && ret->op == POLY_OP_AFTER && ret->n_src == 2;
  PolyUOp *end = sorted ? ret->src[1] : NULL;
  sorted &= end && end->op == POLY_OP_END && end->n_src == 3;
  sorted &= end && end->n_src == 3 && end->src[1] == a && end->src[2] == b;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(sorted);
  PASS();
}

#ifdef POLY_TESTING
TEST(uop, extraction_owner_renumber_preserves_range_dependencies) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t extra = 7;
  PolyUOp *dependency = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *src[] = {poly_uop_const_int(ctx, 2), dependency};
  PolyUOp *range = poly_uop_tagged_arg(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, src, 2, poly_arg_range_ex(42, POLY_AXIS_LOOP, &extra, 1),
      0x5247, poly_arg_none()
  );
  PolyUOp *ret = poly_test_kernel_split(ctx, range);
  bool complete = ret && ret->op == POLY_OP_RANGE && ret->n_src == 2 && ret->src[0] == src[0] &&
                  ret->src[1] == dependency && ret->tag == 0 && poly_range_axis_id(ret->arg) == 0 &&
                  poly_range_n_extra(ret->arg) == 1 && poly_range_extra(ret->arg)[0] == 7 &&
                  poly_range_axis_type(ret->arg) == POLY_AXIS_LOOP;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(complete);
  PASS();
}

extern PolyUOp *poly_test_limit_bufs(PolyCtx *ctx, PolyUOp *sink, int fail_after);

TEST(uop, range_capacity_limit_buffers_rejects_unrepresentable_stage_rank) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[POLY_MAX_DIMS + 1];
  PolyUOp *idx = capacity_coordinate(ctx, 0, POLY_MAX_DIMS + 1, ranges);
  PolyUOp *values[32];
  for (int i = 0; i < 32; i++) {
    PolyUOp *buf =
        poly_test_buffer_on_device(ctx, POLY_FLOAT32, POLY_MAX_DIMS + 2, POLY_DEVICE_CPU);
    PolyUOp *param = poly_uop_param(ctx, i, buf);
    values[i] = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, idx, poly_arg_none());
  }
  PolyUOp *sum = values[0];
  for (int i = 1; i < 32; i++)
    sum = poly_uop_add(ctx, sum, values[i]);
  PolyUOp *ret = poly_test_limit_bufs(ctx, sum, -1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ret == NULL);
  PASS();
}

TEST(uop, extraction_owner_limit_buffers_substitution_failure) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range_by_id(ctx, 2, 0, POLY_AXIS_REDUCE);
  PolyUOp *sum = NULL;
  for (int i = 0; i < 32; i++) {
    PolyUOp *buf = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
    PolyUOp *param = poly_uop_param(ctx, i, buf);
    PolyUOp *value = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, r, poly_arg_none());
    sum = sum ? poly_uop_add(ctx, sum, value) : value;
  }
  poly_uop_test_substitute_fail_after(0);
  PolyUOp *failed = poly_test_limit_bufs(ctx, sum, -1);
  poly_uop_test_substitute_fail_after(-1);
  PolyUOp *retry = poly_test_limit_bufs(ctx, sum, -1);
  bool ok = failed == NULL && retry != NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

static bool kernel_split_allocation_failure_retries(void) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffers[10];
  for (int i = 0; i < 10; i++)
    buffers[i] = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, buffers, 10, poly_arg_none());
  bool ok = true;
  /* Both arrays on initial allocation and on growth must fail cleanly. */
  for (int fail = 0; fail < 4; fail++) {
    ok &= poly_test_kernel_split_fail_after(ctx, sink, fail) == NULL;
    ok &= poly_test_kernel_split(ctx, sink) != NULL;
  }
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(uop, extraction_owner_buffer_map_failure_is_transactional) {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
  pid_t pid = fork();
  ASSERT_TRUE(pid >= 0);
  if (pid == 0) {
    struct rlimit no_core = {0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
    _exit(kernel_split_allocation_failure_retries() ? 0 : 1);
  }
  int status = 0;
  ASSERT_INT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
  /* Also run in-process with leak detection on green, including wasm32. */
  ASSERT_TRUE(kernel_split_allocation_failure_retries());
  PASS();
}

TEST(uop, extraction_owner_call_publication_failure_is_not_no_match) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *idx =
      poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, buf, poly_uop_const_int(ctx, 0), poly_arg_none());
  PolyUOp *store = poly_uop_store_val(ctx, idx, poly_uop_const_typed(ctx, POLY_FLOAT32, 1));
  /* The two map columns succeed; the final CALL-source allocation fails. */
  PolyUOp *failed = poly_test_split_kernels(ctx, store, 2);
  PolyUOp *retry = poly_test_split_kernels(ctx, store, -1);
  bool ok = failed == NULL && retry && retry->op == POLY_OP_CALL && retry->n_src == 2 &&
            retry->src[0]->op == POLY_OP_SINK && retry->src[1] == buf;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}
#endif

TEST(uop, decomposition_owner_half_transcendental_execution) {
  /* Execute the decomposed half graph, not the interpreter's native SIN/
   * LOG2. The graph tests separately require the pinned exact topology. */
  PolyOps ops[] = {POLY_OP_LOG2, POLY_OP_SIN};
  uint16_t inputs[][5] = {
      {0x3400, 0x3800, 0x3c00, 0x4000, 0x4400}, {0x0000, 0x3c00, 0xbc00, 0x5000, 0x6400}};
  double expected[][5] = {
      {-2, -1, 0, 1, 2},
      {0, 0.8414709848078965, -0.8414709848078965, 0.5514266812416906, -0.15853338004399595}};
  bool ok = true;
  for (int op = 0; op < 2; op++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *in = poly_test_uop_param(ctx, POLY_FLOAT16, 1, 1, POLY_ADDR_GLOBAL);
    PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT32, 1, 0, POLY_ADDR_GLOBAL);
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *addr = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT16, in, zero, poly_arg_none());
    PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT16, addr, poly_arg_none());
    PolyUOp *value = poly_uop1(ctx, ops[op], POLY_FLOAT16, load, poly_arg_none());
    value = poly_graph_rewrite(ctx, value, poly_get_transcendental_patterns((PolyRendererCaps){0}));
    PolyUOp *dst = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, zero, poly_arg_none());
    PolyUOp *sink =
        poly_uop_sink1(ctx, poly_uop_store_val(ctx, dst, poly_uop_cast(ctx, value, POLY_FLOAT32)));
    sink = poly_graph_rewrite(ctx, sink, poly_pm_commit_weak());
    int n = 0;
    PolyUOp **lin = poly_linearize(ctx, sink, &n);
    ok &= lin != NULL;
    for (int i = 0; lin && i < 5; i++) {
      float result = 123;
      void *args[] = {&result, &inputs[op][i]};
      int status = poly_interp_eval(ctx, lin, n, args, 2);
      if (status || !isfinite(result) || fabs(result - expected[op][i]) > 0.002) {
        fprintf(
            stderr, "half %s sample%d: status%d, result%.9g, expected%.9g\n", poly_op_name(ops[op]),
            i, status, result, expected[op][i]
        );
        ok = false;
      }
    }
    free(lin);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(ok);
  PASS();
}

TEST(uop, ranges_partial_reduce_leaves_other_active) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *r2 = make_range(ctx, 7, 1);
  PolyUOp *e = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, r, r2, poly_arg_none());
  PolyUOp *red_src[2] = {e, r};
  PolyUOp *red =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_INT32, red_src, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  /* [c5] REDUCE(r+r2, r)  |ranges|=1  (r ended, r2 still active) */
  PolyUOp *rs[8] = {0};
  int n = poly_uop_ranges(ctx, red, rs, 8);
  ASSERT_INT_EQ(n, 1);
  ASSERT_TRUE(rs[0] == r2);
  ASSERT_TRUE(!poly_uop_in_ranges(ctx, red, r));
  ASSERT_TRUE(poly_uop_in_ranges(ctx, red, r2));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, ranges_deep_chain_is_iterative) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyUOp *expr = r;
  for (int i = 0; i < 12000; i++) {
    expr = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, expr, one, poly_arg_none());
  }

  PolyUOp *rs[8] = {0};
  int n = poly_uop_ranges(ctx, expr, rs, 8);
  ASSERT_INT_EQ(n, 1);
  ASSERT_TRUE(rs[0] == r);
  ASSERT_TRUE(poly_uop_in_ranges(ctx, expr, r));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, ranges_use_rewound_scratch_toposort) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyUOp *expr = r;
  for (int i = 0; i < 32; i++)
    expr = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, expr, one, poly_arg_none());

  size_t scratch_before = poly_arena_used(ctx->scratch);
  PolyUOp *rs[8] = {0};
  int n = poly_uop_ranges(ctx, expr, rs, 8);
  ASSERT_INT_EQ(n, 1);
  ASSERT_TRUE(rs[0] == r);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, buf_uop_matches_current_tinygrad_storage_states) {
  /* references/tinygrad_latest/tinygrad/uop/ops.py:881-889. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *stack_src[] = {a, b};
  PolyUOp *stack = poly_uop(ctx, POLY_OP_MSTACK, POLY_FLOAT32, stack_src, 2, poly_arg_none());
  PolyUOp *select = poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, stack, poly_arg_int(1));
  PolyUOp *expected_select = poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, stack, poly_arg_int(1));
  PolyUOp *store = poly_uop_store_val(ctx, a, b);
  PolyUOp *after_src[] = {a, store};
  PolyUOp *after = poly_uop(ctx, POLY_OP_AFTER, POLY_FLOAT32, after_src, 2, poly_arg_none());

  ASSERT_PTR_EQ(poly_uop_buf_uop(ctx, a), a);
  ASSERT_PTR_EQ(poly_uop_buf_uop(ctx, stack), stack);
  ASSERT_PTR_EQ(poly_uop_buf_uop(ctx, select), expected_select);
  ASSERT_PTR_EQ(poly_uop_buf_uop(ctx, after), a);

  poly_ctx_destroy(ctx);
  PASS();
}

/* Gate closure test for poly_uop_toposort_ex_user: collect only nodes whose
 * backward slice contains a specific RANGE. */
static bool gate_in_r(PolyUOp *u, void *user_data) {
  PolyUOp *r = (PolyUOp *)user_data;
  /* NOTE: this gate uses a fresh PolyCtx each call via global storage,
   * which we don't have here. For the test we just check pointer identity
   * on the root RANGE — enough to exercise the user_data plumbing. */
  return u != NULL && u != (PolyUOp *)((uintptr_t)r ^ 0xdeadbeef);
}

TEST(uop, toposort_ex_user_passes_user_data) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  PolyUOp *e = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, r, c, poly_arg_none());
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_ex_user(ctx, e, &n, gate_in_r, r, true);
  ASSERT_NOT_NULL(topo);
  /* Gate returns true for all nodes (no collision with the xor sentinel),
   * so we should see every node in the graph. */
  ASSERT_TRUE(n >= 3); /* at least RANGE size const, RANGE, ADD */
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(uop, toposort_ex_user_scratch_rewinds_without_growing_ctx_arena) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = make_range(ctx, 5, 0);
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  PolyUOp *e = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, r, c, poly_arg_none());

  size_t main_before = poly_arena_used(poly_ctx_arena(ctx));
  size_t scratch_before = poly_arena_used(ctx->scratch);
  PolyScratchMark mark = poly_ctx_scratch_mark(ctx);

  int n = 0;
  PolyUOp **topo = poly_toposort_ex_user_scratch(ctx, e, &n, gate_in_r, r, true);
  ASSERT_NOT_NULL(topo);
  ASSERT_TRUE(n >= 3);
  ASSERT_FALSE(poly_ctx_owns_ptr(ctx, topo));
  ASSERT_INT_EQ(poly_arena_used(poly_ctx_arena(ctx)), main_before);
  ASSERT_TRUE(poly_arena_used(ctx->scratch) > scratch_before);

  poly_ctx_scratch_rewind(ctx, mark);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);
  ASSERT_INT_EQ(poly_arena_used(poly_ctx_arena(ctx)), main_before);

  poly_ctx_destroy(ctx);
  PASS();
}
