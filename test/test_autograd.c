/*
 * test_autograd.c — End-to-end tests for reverse-mode autodiff
 */

#include <math.h>

#include "test_harness.h"
#include "../src/ctx.h"
#include "../src/polygrad.h"
#include "../src/engine/schedule.h"
#include "../src/schedule/rangeify.h"
#include "../src/schedule/indexing.h"
#include "../src/utils.h"
#include "../src/codegen/codegen.h"
#include "../src/frontend.h"
#include "../src/engine/realize.h"
#include "../src/uop/ops.h"
#include "../src/tensor.h"

TEST(autograd, integer_edges_are_absent_but_root_seed_is_retained) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x =
      poly_uop_variable(ctx, "x", poly_arg_float(-4), poly_arg_float(4), POLY_FLOAT32, 1, false);
  PolyDType discrete[] = {POLY_INT32, POLY_BOOL};
  for (int i = 0; i < 2; i++) {
    PolyUOp *integer = poly_uop_cast(ctx, x, discrete[i]);
    PolyUOp *loss = poly_uop_cast(ctx, integer, POLY_FLOAT32);
    PolyUOp *targets[] = {x, integer, loss}, *grads[3];
    uint8_t present[3] = {0};
    ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, loss, NULL, targets, 3, grads, present), 0);
    ASSERT_TRUE(!present[0] && !present[1] && present[2]);
    /* The source-edge filter must not discard an explicitly seeded root. */
    ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, integer, NULL, &integer, 1, grads, present), 0);
    ASSERT_TRUE(present[0]);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, custom_output_discovery_deduplicates_in_dependency_order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_const_float(ctx, 1);
  PolyUOp *body = poly_uop_sink_n(ctx, &x, 1);
  PolyUOp *call = poly_uop_call(ctx, body, &x, 1);
  PolyUOp *first = poly_uop2(ctx, POLY_OP_AFTER, x->dtype, x, call, poly_arg_none());
  PolyUOp *second_call = poly_uop_call(ctx, body, &first, 1);
  PolyUOp *second =
      poly_uop2(ctx, POLY_OP_AFTER, first->dtype, first, second_call, poly_arg_none());
  PolyUOp *root = poly_uop_add(ctx, second, first);
  PolyUOp *outputs = poly_uop_custom_gradient_outputs(ctx, root);
  ASSERT_NOT_NULL(outputs);
  ASSERT_EQ(outputs->n_src, 2);
  ASSERT_TRUE(outputs->src[0] == first && outputs->src[1] == second);
  PolyUOp *empty = poly_uop_custom_gradient_outputs(ctx, x);
  ASSERT_NOT_NULL(empty);
  ASSERT_EQ(empty->n_src, 0);
  ASSERT_TRUE(poly_uop_custom_gradient_outputs(ctx, NULL) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, custom_gradient_scope_binds_parameter_and_stops_discrete_paths) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_const_typed(ctx, POLY_FLOAT32, 3),
          *out = poly_uop_const_typed(ctx, POLY_FLOAT32, 0);
  PolyUOp *p = poly_uop_param(ctx, 0, x), *sink = poly_uop_sink_n(ctx, &p, 1);
  ASSERT_NOT_NULL(p);
  PolyUOp *args[] = {
      p, poly_uop_cast(ctx, p, POLY_INT32),
      poly_uop1(ctx, POLY_OP_DETACH, p->dtype, p, poly_arg_none())};
  for (int i = 0; i < 3; i++) {
    PolyUOp *call = poly_uop_call(ctx, sink, (PolyUOp *[]){out, args[i]}, 2);
    PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, out->dtype, out, call, poly_arg_none());
    PolyUOp *tuple = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, after, poly_arg_none());
    PolyUOp *fn = poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, tuple, x, poly_arg_none());
    PolyUOp *y = poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, fn, poly_arg_int(0));
    PolyUOp *scope = poly_uop_sink_n(ctx, (PolyUOp *[]){y, x}, 2);
    PolyUOp *bound = poly_uop_custom_gradient_bind(ctx, scope);
    ASSERT_NOT_NULL(bound);
    ASSERT_EQ(bound->n_src, 2);
    ASSERT_PTR_EQ(bound->src[0]->src[1], x);
    ASSERT_EQ(bound->src[1]->n_src, i == 0 ? 1 : 0);
    if (!i) {
      PolyUOp *active = bound->src[1]->src[0]->src[1];
      ASSERT_PTR_EQ(active->src[0], sink);
      ASSERT_PTR_EQ(active->src[2], x);
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

/* Autograd e2e tests compile concrete scheduled kernels, not the earlier
 * pre-codegen kernel graph returned by poly_get_kernel_graph(). */
static PolyUOp *single_scheduled_root(PolyCtx *ctx, PolyUOp *sink) {
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  return linear && linear->n_src == 1 ? poly_test_linear_call_body(linear, 0) : NULL;
}

#define LN2_F 0.69314718055994530942f

static int run_grad_expr(
    PolyCtx *ctx,
    PolyUOp *out_buf,
    PolyUOp *expr,
    const char *fn_name,
    void **args,
    int n_args
) {
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_buf, expr, poly_arg_none());
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, (PolyUOp *[]){store}, 1, poly_arg_none());

  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  if (!linear || linear->n_src != 1 || !poly_test_linear_call_body(linear, 0)) return -1;

  if (poly_test_linear_call_is_copy(linear, 0)) {
    PolyUOp **buffers = NULL;
    int n_buffers = 0;
    if (!poly_collect_ordered_buffers_alloc(ctx, sink, &buffers, &n_buffers) ||
        n_buffers != n_args) {
      free(buffers);
      return -1;
    }
    PolyTestBufferView *bindings =
        calloc((size_t)(n_args > 0 ? n_args : 1), sizeof(PolyTestBufferView));
    if (!bindings) {
      free(buffers);
      return -1;
    }
    for (int i = 0; i < n_args; i++)
      bindings[i] = POLY_TEST_HOST_VIEW(buffers[i], args[i]);
    free(buffers);
    int ret = poly_test_realize_buffer_views(ctx, sink, bindings, n_args);
    free(bindings);
    return ret;
  }

  PolyUOp *kernel = poly_test_linear_call_body(linear, 0);
  int n_lin = 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, kernel, &n_lin);
  if (!lin || n_lin <= 0) {
    free(lin);
    return -1;
  }

  char *src = poly_render_c(ctx, lin, n_lin, fn_name);
  free(lin);
  if (!src) {
    return -1;
  }

  PolyProgram *prog = poly_compile_c(src, fn_name);
  free(src);
  if (!prog) {
    return -1;
  }

  poly_program_call(prog, args, n_args);
  poly_program_destroy(prog);
  return 0;
}

#define RUN_GRAD_EXPR(ctx, out_buf, expr, fn_name, args, n_args)                                   \
  do {                                                                                             \
    ASSERT_INT_EQ(run_grad_expr((ctx), (out_buf), (expr), (fn_name), (args), (n_args)), 0);        \
  } while (0)

TEST(autograd, after_store_passes_gradient_to_stored_value) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *target = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, target, x, poly_arg_none());
  PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, POLY_FLOAT32, target, store, poly_arg_none());
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, after, (int64_t[]){0}, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  float gx_data[4] = {0};
  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  void *args[1] = {gx_data};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_after_store", args, 1);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(gx_data[i], 1.0f, 1e-6f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, capture_reports_prewrite_gradient_and_clears_on_success) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyUOp *z = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *write = poly_uop_store_val(ctx, z, poly_uop_mul(ctx, z, x));
  PolyUOp *after = poly_uop_after(ctx, z, write);
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, after, (int64_t[]){0}, 1);
  ASSERT_INT_EQ(poly_uop_retain(ctx, loss), 0);
  float data[] = {1, 2};
  PolyBuffer host = {
      .device = POLY_DEVICE_HOST, .ptr = data, .nbytes = sizeof(data), .valid = true};
  ASSERT_INT_EQ(poly_buffer_attach(ctx, z, &host), 0);
  PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
  ASSERT_NOT_NULL(capture);
  PolyUOp *grad = NULL;
  PolyDiagnostic d;
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, loss, NULL, &x, 1, &grad), -1);
  bool recorded = poly_ctx_error_copy(ctx, &d, sizeof(d)) == 1;
  poly_tensor_capture_end(capture);
  ASSERT_NOT_NULL(poly_uop_grad(ctx, loss, x));
  PolyDiagnostic next;
  ASSERT_INT_EQ(poly_ctx_error_copy(ctx, &next, sizeof(next)), 0);
  poly_uop_release(ctx, loss);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(recorded && !strcmp(d.code, "GRADIENT_MUTATION") && !strcmp(d.phase, "gradient"));
  PASS();
}

TEST(autograd, after_call_splits_data_and_boundary_gradients) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *data = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *body = poly_uop_sink(ctx, &data, 1);
  PolyUOp *args[] = {data};
  PolyUOp *call = poly_uop_call(ctx, body, args, 1);
  PolyUOp *after = poly_uop_after(ctx, data, call);
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, after, (int64_t[]){0}, 1);
  PolyUOp *gdata = poly_uop_grad(ctx, loss, data);
  PolyUOp *gafter = poly_uop_grad(ctx, loss, after);
  ASSERT_NOT_NULL(gdata);
  ASSERT_NOT_NULL(gafter);

  float gdata_values[4] = {0};
  float gafter_values[4] = {0};
  PolyUOp *data_out = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *after_out = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  void *data_args[] = {gdata_values};
  void *after_args[] = {gafter_values};
  RUN_GRAD_EXPR(ctx, data_out, gdata, "ad_after_call_data", data_args, 1);
  RUN_GRAD_EXPR(ctx, after_out, gafter, "ad_after_call_boundary", after_args, 1);
  for (int i = 0; i < 4; i++) {
    ASSERT_FLOAT_EQ(gdata_values[i], 1.0f, 1e-6f);
    ASSERT_FLOAT_EQ(gafter_values[i], 1.0f, 1e-6f);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

static int compile_expr_program(
    PolyCtx *ctx,
    PolyUOp *expr,
    const char *fn_name,
    PolyProgram **prog_out
) {
  PolyUOp *out = poly_test_buffer(ctx, expr->dtype, 1);
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out, expr, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());

  int n_lin = 0;
  PolyUOp *kernel = single_scheduled_root(ctx, sink);
  if (!kernel) return 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, kernel, &n_lin);
  if (!lin) return 0;
  char *src = poly_render_c(ctx, lin, n_lin, fn_name);
  if (!src) {
    free(lin);
    return 0;
  }

  PolyProgram *prog = poly_compile_c(src, fn_name);
  free(src);
  free(lin);
  if (!prog) return 0;

  *prog_out = prog;
  return 1;
}

/* Central finite-difference check for one target input buffer.
 * Uses a single compiled loss program and replays it with +/- h perturbations. */
static int finite_diff_check(
    PolyCtx *ctx,
    PolyUOp *loss,
    float **inputs,
    int n_inputs,
    int target_input,
    int n,
    const float *ad_grad,
    float h,
    float tol,
    const char *fn_name,
    int *bad_i,
    float *bad_num,
    float *bad_ad
) {
  *bad_i = -1;
  *bad_num = 0.0f;
  *bad_ad = 0.0f;

  PolyProgram *prog = NULL;
  if (!compile_expr_program(ctx, loss, fn_name, &prog)) return 0;

  float out = 0.0f;
  void *args[1 + 8] = {0};
  if (n_inputs > 8) {
    poly_program_destroy(prog);
    return 0;
  }
  args[0] = &out;
  for (int i = 0; i < n_inputs; i++)
    args[i + 1] = inputs[i];

  float *target = inputs[target_input];
  for (int i = 0; i < n; i++) {
    float orig = target[i];

    target[i] = orig + h;
    poly_program_call(prog, args, 1 + n_inputs);
    float plus = out;

    target[i] = orig - h;
    poly_program_call(prog, args, 1 + n_inputs);
    float minus = out;

    target[i] = orig;

    float num = (plus - minus) / (2.0f * h);
    float ad = ad_grad[i];
    if (fabsf(num - ad) > tol) {
      *bad_i = i;
      *bad_num = num;
      *bad_ad = ad;
      poly_program_destroy(prog);
      return 1;
    }
  }

  poly_program_destroy(prog);
  return 1;
}

TEST(autograd, mul_reduce_sum_1d_e2e) {
  int N = 8;
  float x_d[8], gx_d[8];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i - 3);
    gx_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *mul = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, x, x, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, mul, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);
  /* Pinned gradient.py:64 constructs x*ctx for each MUL source, and
   * compute_gradient:124 accumulates the repeated contribution with ADD.
   * Preserve both ordered topology and shared-node identity before lowering. */
  ASSERT_INT_EQ(gx->op, POLY_OP_ADD);
  ASSERT_TRUE(gx->src[0] == gx->src[1]);
  ASSERT_INT_EQ(gx->src[0]->op, POLY_OP_MUL);
  ASSERT_TRUE(gx->src[0]->src[0] == x);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_mul_sum", args, 2);

  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(gx_d[i], 2.0f * x_d[i], 1e-5);

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 1, 0, N, gx_d, 1e-3f, 2e-3f, "fd_mul_sum", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, fdiv_const_reduce_sum_1d_e2e) {
  int N = 6;
  float x_d[6], gx_d[6];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i + 2);
    gx_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0));
  PolyUOp *q = poly_uop2(ctx, POLY_OP_FDIV, POLY_FLOAT32, x, c, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, q, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_fdiv_const", args, 2);

  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(gx_d[i], 0.5f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

/* Each derivative visits the inputs in a different order. Bind storage
 * identities so the compiled CALL supplies its own parameter order. */
static int run_binary_grad(
    PolyCtx *ctx,
    PolyUOp *out,
    PolyUOp *expr,
    float *result,
    PolyUOp *x,
    float *x_data,
    PolyUOp *y,
    float *y_data
) {
  PolyTestBufferView views[] = {
      POLY_TEST_HOST_VIEW(out, result), POLY_TEST_HOST_VIEW(x, x_data),
      POLY_TEST_HOST_VIEW(y, y_data)};
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out, expr, poly_arg_none());
  PolyUOp *linear = poly_test_create_linear(ctx, poly_uop_sink_n(ctx, &store, 1));
  if (!linear || linear->n_src != 1) return -1;
  return poly_test_run_linear_buffer_views(ctx, linear, views, 3, NULL, 0);
}

TEST(autograd, pow_zero_base_gradients_match_pinned) {
  float base_data[4] = {0.0f, 0.0f, 2.0f, 4.0f};
  float exponent_data[4] = {0.0f, 2.0f, 3.0f, 0.5f};
  float base_grad_data[4] = {0};
  float exponent_grad_data[4] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *base = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *exponent = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *power = poly_uop2(ctx, POLY_OP_POW, POLY_FLOAT32, base, exponent, poly_arg_none());
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, power, (int64_t[]){0}, 1);
  PolyUOp *base_grad = poly_uop_grad(ctx, loss, base);
  PolyUOp *exponent_grad = poly_uop_grad(ctx, loss, exponent);
  ASSERT_NOT_NULL(base_grad);
  ASSERT_NOT_NULL(exponent_grad);

  PolyUOp *base_out = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  ASSERT_INT_EQ(
      run_binary_grad(
          ctx, base_out, base_grad, base_grad_data, base, base_data, exponent, exponent_data
      ),
      0
  );
  PolyUOp *exponent_out = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  ASSERT_INT_EQ(
      run_binary_grad(
          ctx, exponent_out, exponent_grad, exponent_grad_data, base, base_data, exponent,
          exponent_data
      ),
      0
  );

  float expected_base[4] = {0.0f, 0.0f, 12.0f, 0.25f};
  float expected_exponent[4] = {0.0f, 0.0f, 5.54517746f, 2.77258873f};
  for (int i = 0; i < 4; i++) {
    ASSERT_FLOAT_EQ(base_grad_data[i], expected_base[i], 1e-5f);
    ASSERT_FLOAT_EQ(exponent_grad_data[i], expected_exponent[i], 1e-5f);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, raw_pow_uses_current_weak_literal_topology) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Pinned UOp.alu broadcasts shaped operands before every ALU construction
   * (tinygrad/uop/ops.py:543-551). Exercise the raw/import boundary where the
   * POW operands have broadcast-compatible but unequal shapes. */
  PolyUOp *base_storage = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *exponent_storage = poly_test_buffer(ctx, POLY_FLOAT32, 3);
  PolyUOp *base = poly_uop_reshape(ctx, base_storage, (int64_t[]){2, 1}, 2);
  PolyUOp *exponent = poly_uop_reshape(ctx, exponent_storage, (int64_t[]){1, 3}, 2);
  PolyUOp *power = poly_uop2(ctx, POLY_OP_POW, POLY_FLOAT32, base, exponent, poly_arg_none());
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, power, (int64_t[]){0, 1}, 2);
  PolyUOp *base_grad = poly_uop_grad(ctx, loss, base_storage);
  PolyUOp *exponent_grad = poly_uop_grad(ctx, loss, exponent_storage);
  ASSERT_NOT_NULL(base_grad);
  ASSERT_NOT_NULL(exponent_grad);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, base_grad, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *derivative_pow = NULL;
  int and_count = 0;
  int pow_count = 0;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_AND) and_count++;
    if (topo[i]->op == POLY_OP_POW) {
      derivative_pow = topo[i];
      pow_count++;
    }
  }
  /* Current gradient.py:60 uses only e.eq(0) for the base derivative.  The
   * June-era (b.eq(0) & e.eq(0)) guard no longer exists. */
  ASSERT_INT_EQ(and_count, 0);

  /* Current ElementwiseMixin._broadcasted promotes dtype but keeps shape
   * broadcasting implicit.  b.pow(e-1) therefore retains the original base
   * and an ADD exponent; it must not insert eager EXPAND operands. */
  ASSERT_INT_EQ(pow_count, 1);
  ASSERT_NOT_NULL(derivative_pow);
  ASSERT_INT_EQ(derivative_pow->n_src, 2);
  ASSERT_PTR_EQ(derivative_pow->src[0], base);
  ASSERT_INT_EQ(derivative_pow->src[1]->op, POLY_OP_ADD);
  PolyShape derivative_shape = poly_uop_max_shape_cached(ctx, derivative_pow);
  ASSERT_INT_EQ(derivative_shape.ndim, 2);
  ASSERT_INT_EQ(derivative_shape.dims[0], 2);
  ASSERT_INT_EQ(derivative_shape.dims[1], 3);

  /* Match temp/pow_broadcast_vjp_values_20260731.py exactly. The paired
   * pinned/current probe records the expected gradients below. */
  float base_data[2] = {0.5f, 2.0f};
  float exponent_data[3] = {2.0f, 3.0f, 0.5f};
  float base_grad_data[2] = {0};
  float exponent_grad_data[3] = {0};
  PolyUOp *base_out = poly_test_buffer(ctx, POLY_FLOAT32, 2);
  ASSERT_INT_EQ(
      run_binary_grad(
          ctx, base_out, base_grad, base_grad_data, base_storage, base_data, exponent_storage,
          exponent_data
      ),
      0
  );
  PolyUOp *exponent_out = poly_test_buffer(ctx, POLY_FLOAT32, 3);
  ASSERT_INT_EQ(
      run_binary_grad(
          ctx, exponent_out, exponent_grad, exponent_grad_data, base_storage, base_data,
          exponent_storage, exponent_data
      ),
      0
  );

  const float expected_base[2] = {2.45710683f, 16.35355377f};
  const float expected_exponent[3] = {2.59930182f, 5.45853424f, 0.49012905f};
  for (int i = 0; i < 2; i++)
    ASSERT_FLOAT_EQ(base_grad_data[i], expected_base[i], 1e-5f);
  for (int i = 0; i < 3; i++)
    ASSERT_FLOAT_EQ(exponent_grad_data[i], expected_exponent[i], 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, expand_reduce_e2e) {
  float x_d[1] = {3};
  float gx_d[1] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  int64_t eshape[] = {5};
  PolyUOp *xs = poly_uop_reshape(ctx, x, NULL, 0);
  int64_t aligned_shape[] = {1};
  PolyUOp *aligned = poly_uop_reshape(ctx, xs, aligned_shape, 1);
  PolyUOp *xe = poly_uop_expand(ctx, aligned, eshape, 1);
  ASSERT_INT_EQ(xe->op, POLY_OP_EXPAND);
  ASSERT_INT_EQ(xe->n_src, 2);
  ASSERT_INT_EQ(xe->arg.kind, POLY_ARG_NONE);
  ASSERT_INT_EQ(xe->src[0]->op, POLY_OP_RESHAPE);
  ASSERT_PTR_EQ(xe->src[0]->src[0], aligned);
  ASSERT_INT_EQ(aligned->op, POLY_OP_RESHAPE);
  ASSERT_INT_EQ(aligned->n_src, 2);
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, xe, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);
  ASSERT_INT_EQ(gx->op, POLY_OP_RESHAPE);
  ASSERT_INT_EQ(gx->n_src, 2);
  ASSERT_INT_EQ(gx->src[0]->op, POLY_OP_RESHAPE);
  ASSERT_INT_EQ(gx->src[0]->n_src, 2);
  ASSERT_INT_EQ(gx->src[0]->src[0]->op, POLY_OP_RESHAPE);
  ASSERT_INT_EQ(gx->src[0]->src[0]->n_src, 2);
  PolyUOp *reduced = gx->src[0]->src[0]->src[0];
  ASSERT_INT_EQ(reduced->op, POLY_OP_REDUCE);
  ASSERT_INT_EQ(reduced->arg.kind, POLY_ARG_REDUCE);
  ASSERT_INT_EQ(reduced->arg.reduce.op, POLY_OP_ADD);
  ASSERT_INT_EQ(reduced->arg.reduce.num_axes, 1);
  ASSERT_INT_EQ(reduced->src[0]->op, POLY_OP_EXPAND);
  ASSERT_INT_EQ(reduced->src[0]->n_src, 2);
  ASSERT_INT_EQ(reduced->src[0]->src[0]->op, POLY_OP_CAST);
  ASSERT_INT_EQ(reduced->src[0]->src[0]->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(reduced->src[0]->src[0]->src[0]->dtype, POLY_WEAKFLOAT));

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_expand", args, 2);

  ASSERT_FLOAT_EQ(gx_d[0], 5.0f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, permute_reduce_e2e) {
  float x_d[6], gx_d[6];
  for (int i = 0; i < 6; i++) {
    x_d[i] = (float)(i + 1);
    gx_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 6);
  int64_t shape[] = {2, 3};
  int64_t perm[] = {1, 0};
  PolyUOp *xr = poly_uop_reshape(ctx, x, shape, 2);
  PolyUOp *xp = poly_uop_permute(ctx, xr, perm, 2);
  int64_t ax[] = {0, 1};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, xp, ax, 2);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 6);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_permute", args, 2);

  for (int i = 0; i < 6; i++)
    ASSERT_FLOAT_EQ(gx_d[i], 1.0f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, shrink_reduce_e2e) {
  float x_d[6], gx_d[6];
  for (int i = 0; i < 6; i++) {
    x_d[i] = (float)i;
    gx_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 6);
  int64_t pairs[1][2] = {{1, 5}};
  PolyUOp *xs = poly_uop_shrink(ctx, x, pairs, 1);
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, xs, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 6);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_shrink", args, 2);

  float expected[6] = {0, 1, 1, 1, 1, 0};
  for (int i = 0; i < 6; i++)
    ASSERT_FLOAT_EQ(gx_d[i], expected[i], 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, pad_reduce_e2e) {
  float x_d[4] = {2, 4, 6, 8};
  float gx_d[4] = {0, 0, 0, 0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  int64_t pairs[1][2] = {{1, 2}};
  PolyUOp *xp = poly_uop_pad(ctx, x, pairs, 1);
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, xp, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_pad", args, 2);

  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(gx_d[i], 1.0f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, no_path_zero_e2e) {
  int N = 5;
  float a_d[5], b_d[5], gb_d[5];
  for (int i = 0; i < N; i++) {
    a_d[i] = (float)(i + 1);
    b_d[i] = (float)(10 + i);
    gb_d[i] = -1.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *b = poly_test_buffer(ctx, POLY_FLOAT32, N);
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, a, ax, 1);
  PolyUOp *gb = poly_uop_grad(ctx, loss, b);
  ASSERT_NOT_NULL(gb);
  ASSERT_INT_EQ(gb->op, POLY_OP_EXPAND);
  ASSERT_INT_EQ(gb->arg.kind, POLY_ARG_NONE);
  ASSERT_INT_EQ(gb->n_src, 2);
  ASSERT_INT_EQ(gb->src[0]->op, POLY_OP_CAST);
  ASSERT_INT_EQ(gb->src[0]->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(gb->src[0]->src[0]->dtype, POLY_WEAKFLOAT));
  ASSERT_INT_EQ(gb->src[1]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(gb->src[1]->arg.i, N);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[3] = {gb_d, a_d, b_d};
  RUN_GRAD_EXPR(ctx, out, gb, "ad_zero", args, 3);

  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(gb_d[i], 0.0f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, no_path_zero_preserves_symbolic_shape_sources) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false);
  int64_t inner[] = {2};
  PolyUOp *target = poly_test_buffer_var(ctx, POLY_FLOAT32, n, inner, 1);
  PolyUOp *unrelated = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, unrelated, (int64_t[]){0}, 1);
  PolyUOp *grad = poly_uop_grad(ctx, loss, target);
  ASSERT_NOT_NULL(grad);

  ASSERT_INT_EQ(grad->op, POLY_OP_EXPAND);
  ASSERT_INT_EQ(grad->arg.kind, POLY_ARG_NONE);
  ASSERT_INT_EQ(grad->n_src, 2);
  ASSERT_INT_EQ(grad->src[0]->op, POLY_OP_CAST);
  ASSERT_INT_EQ(grad->src[0]->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(grad->src[0]->src[0]->dtype, POLY_WEAKFLOAT));
  ASSERT_INT_EQ(grad->src[1]->op, POLY_OP_STACK);
  ASSERT_INT_EQ(grad->src[1]->n_src, 2);
  ASSERT_PTR_EQ(grad->src[1]->src[0], n);
  ASSERT_INT_EQ(grad->src[1]->src[1]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(grad->src[1]->src[1]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(grad->src[1]->src[1]->arg.i, 2);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, neg_reduce_sum_e2e) {
  int N = 7;
  float x_d[7], gx_d[7];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i - 2);
    gx_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *nx = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, x, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, nx, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_neg", args, 2);

  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(gx_d[i], -1.0f, 1e-5);

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 1, 0, N, gx_d, 1e-3f, 2e-3f, "fd_neg", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, add_reduce_sum_e2e) {
  int N = 6;
  float x_d[6], y_d[6], gx_d[6], gy_d[6];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i + 1);
    y_d[i] = (float)(10 + i);
    gx_d[i] = 0.0f;
    gy_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *z = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, x, y, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, z, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  PolyUOp *gy = poly_uop_grad(ctx, loss, y);
  ASSERT_NOT_NULL(gx);
  ASSERT_NOT_NULL(gy);

  PolyUOp *outx = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *outy = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args_x[3] = {gx_d, x_d, y_d};
  void *args_y[3] = {gy_d, x_d, y_d};
  RUN_GRAD_EXPR(ctx, outx, gx, "ad_add_x", args_x, 3);
  RUN_GRAD_EXPR(ctx, outy, gy, "ad_add_y", args_y, 3);

  for (int i = 0; i < N; i++) {
    ASSERT_FLOAT_EQ(gx_d[i], 1.0f, 1e-5);
    ASSERT_FLOAT_EQ(gy_d[i], 1.0f, 1e-5);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d, y_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 2, 0, N, gx_d, 1e-3f, 2e-3f, "fd_add_x", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 2, 1, N, gy_d, 1e-3f, 2e-3f, "fd_add_y", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, sub_reduce_sum_e2e) {
  int N = 6;
  float x_d[6], y_d[6], gx_d[6], gy_d[6];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i + 1);
    y_d[i] = (float)(10 + i);
    gx_d[i] = 0.0f;
    gy_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *z = poly_uop2(ctx, POLY_OP_SUB, POLY_FLOAT32, x, y, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, z, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  PolyUOp *gy = poly_uop_grad(ctx, loss, y);
  ASSERT_NOT_NULL(gx);
  ASSERT_NOT_NULL(gy);

  PolyUOp *outx = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *outy = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args_x[3] = {gx_d, x_d, y_d};
  void *args_y[3] = {gy_d, x_d, y_d};
  RUN_GRAD_EXPR(ctx, outx, gx, "ad_sub_x", args_x, 3);
  RUN_GRAD_EXPR(ctx, outy, gy, "ad_sub_y", args_y, 3);

  for (int i = 0; i < N; i++) {
    ASSERT_FLOAT_EQ(gx_d[i], 1.0f, 1e-5);
    ASSERT_FLOAT_EQ(gy_d[i], -1.0f, 1e-5);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d, y_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 2, 0, N, gx_d, 1e-3f, 2e-3f, "fd_sub_x", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 2, 1, N, gy_d, 1e-3f, 2e-3f, "fd_sub_y", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, exp2_reduce_sum_e2e) {
  int N = 5;
  float x_d[5] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
  float gx_d[5] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *e = poly_uop1(ctx, POLY_OP_EXP2, POLY_FLOAT32, x, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, e, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_exp2", args, 2);

  for (int i = 0; i < N; i++) {
    float expected = exp2f(x_d[i]) * LN2_F;
    ASSERT_FLOAT_EQ(gx_d[i], expected, 2e-5);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 1, 0, N, gx_d, 1e-3f, 2e-3f, "fd_exp2", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, log2_reduce_sum_e2e) {
  int N = 5;
  float x_d[5] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f};
  float gx_d[5] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *l = poly_uop1(ctx, POLY_OP_LOG2, POLY_FLOAT32, x, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, l, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_log2", args, 2);

  for (int i = 0; i < N; i++) {
    float expected = 1.0f / (x_d[i] * LN2_F);
    ASSERT_FLOAT_EQ(gx_d[i], expected, 5e-5);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 1, 0, N, gx_d, 1e-3f, 2e-3f, "fd_log2", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, sqrt_reduce_sum_e2e) {
  int N = 5;
  float x_d[5] = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f};
  float gx_d[5] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *s = poly_uop1(ctx, POLY_OP_SQRT, POLY_FLOAT32, x, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, s, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_sqrt", args, 2);

  for (int i = 0; i < N; i++) {
    float expected = 1.0f / (2.0f * sqrtf(x_d[i]));
    ASSERT_FLOAT_EQ(gx_d[i], expected, 5e-5);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 1, 0, N, gx_d, 1e-3f, 2e-3f, "fd_sqrt", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, recip_reduce_sum_e2e) {
  int N = 5;
  float x_d[5] = {1.0f, 2.0f, -3.0f, 4.0f, -5.0f};
  float gx_d[5] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *r = poly_uop1(ctx, POLY_OP_RECIPROCAL, POLY_FLOAT32, x, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, r, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_recip", args, 2);

  for (int i = 0; i < N; i++) {
    float expected = -1.0f / (x_d[i] * x_d[i]);
    ASSERT_FLOAT_EQ(gx_d[i], expected, 2e-5);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 1, 0, N, gx_d, 1e-3f, 2e-3f, "fd_recip", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, where_reduce_sum_e2e) {
  int N = 8;
  float x_d[8] = {-3.0f, -1.0f, 0.0f, 0.1f, 2.0f, -5.0f, 7.0f, -0.2f};
  float gx_d[8] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0));
  PolyUOp *cond = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, zero, x, poly_arg_none());
  PolyUOp *y = poly_uop3(ctx, POLY_OP_WHERE, POLY_FLOAT32, cond, x, zero, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, y, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_where", args, 2);

  for (int i = 0; i < N; i++) {
    float expected = x_d[i] > 0.0f ? 1.0f : 0.0f;
    ASSERT_FLOAT_EQ(gx_d[i], expected, 1e-5);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, reshape_reduce_e2e) {
  int N = 6;
  float x_d[6], gx_d[6];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i + 1);
    gx_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  int64_t shape[] = {2, 3};
  PolyUOp *xr = poly_uop_reshape(ctx, x, shape, 2);
  int64_t ax[] = {0, 1};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, xr, ax, 2);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_reshape", args, 2);

  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(gx_d[i], 1.0f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, flip_reduce_e2e) {
  int N = 7;
  float x_d[7], gx_d[7];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i + 1);
    gx_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  int64_t axes[] = {0};
  PolyUOp *xf = poly_uop_flip(ctx, x, axes, 1);
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, xf, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_flip", args, 2);

  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(gx_d[i], 1.0f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, chain_mul_exp2_e2e) {
  int N = 6;
  float x_d[6] = {-1.5f, -0.5f, 0.25f, 0.75f, 1.25f, 2.0f};
  float gx_d[6] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *sq = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, x, x, poly_arg_none());
  PolyUOp *e = poly_uop1(ctx, POLY_OP_EXP2, POLY_FLOAT32, sq, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, e, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);

  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args[2] = {gx_d, x_d};
  RUN_GRAD_EXPR(ctx, out, gx, "ad_chain_mul_exp2", args, 2);

  for (int i = 0; i < N; i++) {
    float expected = 2.0f * x_d[i] * exp2f(x_d[i] * x_d[i]) * LN2_F;
    ASSERT_FLOAT_EQ(gx_d[i], expected, 2e-4);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 1, 0, N, gx_d, 1e-3f, 2e-3f, "fd_chain_mul_exp2", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, pending_assignment_uses_independent_copy_for_backward) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *source = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_HOST);
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyUOp *z = poly_uop_copy_to_device(ctx, source, poly_device_uop(ctx, POLY_DEVICE_INTERP));
  PolyUOp *after = poly_uop_after(ctx, z, poly_uop_store_val(ctx, z, poly_uop_mul(ctx, z, x)));
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, after, (int64_t[]){0}, 1);
  PolyUOp *grad = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(grad);
  ASSERT_TRUE(!poly_uop_reachable(ctx, grad, after));
  ASSERT_TRUE(!poly_uop_reachable(ctx, grad, z));
  ASSERT_TRUE(poly_uop_reachable(ctx, grad, source));
  ASSERT_PTR_EQ(after->src[0], z);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, max_comparison_shares_materialized_values) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyUOp *values = poly_uop_add(ctx, poly_uop_mul(ctx, x, x), x);
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_MAX, values, (int64_t[]){0}, 1);
  PolyUOp *grad = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(grad);
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, grad, &n);
  ASSERT_NOT_NULL(topo);
  bool shared = false;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_CMPEQ) continue;
    PolyUOp *a = u->src[0], *b = poly_uop_base(u->src[1]);
    shared |= a->op == POLY_OP_STAGE && a->src[0] == values && b->op == POLY_OP_REDUCE &&
              b->arg.reduce.op == POLY_OP_MAX && b->src[0] == a;
  }
  poly_uop_toposort_free(topo);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(shared);
  PASS();
}

TEST(autograd, max_pool_gradient_reuses_staged_sum) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 32, POLY_DEVICE_INTERP);
  PolyUOp *data = poly_uop_reshape(ctx, x, (int64_t[]){2, 1, 1, 4, 4}, 5);
  PolyUOp *sum = poly_uop_reduce_axis(ctx, POLY_OP_ADD, data, (int64_t[]){0}, 1);
  PolyUOp *pool =
      poly_uop_max_pool2d(ctx, sum, (int64_t[]){2, 2}, 2, NULL, NULL, (int64_t[]){1, 1}, 2);
  ASSERT_NOT_NULL(pool);
  PolyUOp *top = poly_uop_base(pool);
  ASSERT_TRUE(top->op == POLY_OP_REDUCE && top->arg.reduce.op == POLY_OP_MAX);
  PolyUOp *pad = poly_uop_base(top->src[0]), *producer = poly_uop_base(sum);
  ASSERT_PTR_EQ(poly_uop_padded_sum_source(pad), producer);
  /* A bare sum, a data-dependent mask, a computed value or a variable
   * fill does not meet the constant-padding contract. */
  ASSERT_TRUE(!poly_uop_padded_sum_source(producer));
  PolyUOp *mask = pad->src[0], *value = pad->src[1], *fill = pad->src[2];
  PolyUOp *alternatives[] = {
      poly_uop_where(ctx, poly_uop_ne(ctx, value, fill), value, fill),
      poly_uop_where(ctx, mask, poly_uop_add(ctx, value, value), fill),
      poly_uop_where(ctx, mask, value, poly_uop_mul(ctx, value, value)),
  };
  for (int i = 0; i < 3; i++)
    ASSERT_TRUE(alternatives[i] && !poly_uop_padded_sum_source(alternatives[i]));
  PolyUOp *grad = poly_uop_grad(ctx, pool, x);
  ASSERT_NOT_NULL(grad);
  /* The mask shares the forward maximum, even for padded windows. The
   * common sum, not a copy of the window tensor, must survive fusion. */
  bool shared = poly_uop_reachable(ctx, grad, top);
  PolyIndexingCtx *ictx = poly_indexing_ctx_new(ctx);
  ASSERT_NOT_NULL(ictx);
  ASSERT_TRUE(poly_realize_map_build(ictx, poly_uop_sink(ctx, &grad, 1)));
  bool staged = poly_is_realized(ictx, producer) &&
                poly_map_get(ictx->non_removable, poly_ptr_hash(producer), producer, poly_ptr_eq);
  poly_indexing_ctx_destroy(ictx);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(shared);
  ASSERT_TRUE(staged);
  PASS();
}

TEST(autograd, realize_snapshot_retain_failure_rolls_back) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyTensor *a =
      poly_tensor_create_with_roots(ctx, NULL, x, POLY_TENSOR_VALUE, POLY_DEVICE_INTERP);
  PolyTensor *b =
      poly_tensor_create_with_roots(ctx, NULL, x, POLY_TENSOR_VALUE, POLY_DEVICE_INTERP);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  PolyTensorRealizeSnapshot *snapshots = NULL;
  int n = 0;
  size_t retained = poly_map_len(ctx->retained_uops);
  /* Fail only the second retain, after the first snapshot owns both references. */
  b->owner_refs = UINT32_MAX;
  int rc =
      poly_tensor_apply_realize_map_tracked(ctx, &x, &out, 1, POLY_DEVICE_AUTO, &snapshots, &n);
  b->owner_refs = 1;
  ASSERT_INT_EQ(rc, -1);
  ASSERT_TRUE(!snapshots && !n);
  ASSERT_TRUE(a->owner_refs == 1 && a->uop_physical == x && b->uop_physical == x);
  ASSERT_TRUE(poly_map_len(ctx->retained_uops) == retained);
  poly_tensor_release(a);
  poly_tensor_release(b);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, max_reduce_backward_e2e) {
  /* Exercise the complete scheduler because the gradient contains nested
   * reductions. */
  int N = 6;
  float x_d[6] = {1.0f, 3.0f, 2.0f, 4.0f, 5.0f, 6.0f};
  float gx_d[6] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f32(ctx, N);
  int64_t shape[] = {2, 3};
  PolyUOp *xr = poly_uop_reshape(ctx, x, shape, 2);
  int64_t ax[] = {1};
  PolyUOp *m = poly_uop_reduce_axis(ctx, POLY_OP_MAX, xr, ax, 1);
  int64_t ax2[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, m, ax2, 1);
  /* Differentiate wrt the reshaped UOp (logical shape), not the flat BUFFER.
   * This matches the Python frontend which uses leaf._uop (RESHAPE(BUFFER)). */
  PolyUOp *gx = poly_uop_grad(ctx, loss, xr);
  ASSERT_NOT_NULL(gx);
  int n_grad_topo = 0;
  PolyUOp **grad_topo = poly_uop_toposort_alloc(ctx, gx, &n_grad_topo);
  ASSERT_NOT_NULL(grad_topo);
  for (int i = 0; i < n_grad_topo; i++)
    ASSERT_TRUE(grad_topo[i]->op != POLY_OP_CONTIGUOUS);
  poly_uop_toposort_free(grad_topo);

  PolyUOp *out = poly_uop_buffer_f32(ctx, N);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out, gx);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  PolyTestBufferView bindings[] = {POLY_TEST_HOST_VIEW(x, x_d), POLY_TEST_HOST_VIEW(out, gx_d)};
  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 2);
  ASSERT_INT_EQ(ret, 0);

  float expected[6] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(gx_d[i], expected[i], 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, fdiv_both_e2e) {
  int N = 6;
  float x_d[6] = {1.0f, 2.0f, 3.0f, -1.0f, -2.0f, 4.0f};
  float y_d[6] = {2.0f, 4.0f, -2.0f, 5.0f, -3.0f, 8.0f};
  float gx_d[6] = {0}, gy_d[6] = {0};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *q = poly_uop2(ctx, POLY_OP_FDIV, POLY_FLOAT32, x, y, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, q, ax, 1);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  PolyUOp *gy = poly_uop_grad(ctx, loss, y);
  ASSERT_NOT_NULL(gx);
  ASSERT_NOT_NULL(gy);

  PolyUOp *outx = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *outy = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args_x[2] = {gx_d, y_d};
  void *args_y[3] = {gy_d, x_d, y_d};
  RUN_GRAD_EXPR(ctx, outx, gx, "ad_fdiv_both_x", args_x, 2);
  RUN_GRAD_EXPR(ctx, outy, gy, "ad_fdiv_both_y", args_y, 3);

  for (int i = 0; i < N; i++) {
    float ex = 1.0f / y_d[i];
    float ey = -x_d[i] / (y_d[i] * y_d[i]);
    ASSERT_FLOAT_EQ(gx_d[i], ex, 1e-5);
    ASSERT_FLOAT_EQ(gy_d[i], ey, 1e-5);
  }

  int bad_i;
  float bad_num, bad_ad;
  float *inputs[] = {x_d, y_d};
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 2, 0, N, gx_d, 1e-3f, 2e-3f, "fd_fdiv_x", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);
  ASSERT_TRUE(finite_diff_check(
      ctx, loss, inputs, 2, 1, N, gy_d, 1e-3f, 2e-3f, "fd_fdiv_y", &bad_i, &bad_num, &bad_ad
  ));
  ASSERT_INT_EQ(bad_i, -1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, multi_wrt_same_loss_e2e) {
  int N = 5;
  float x_d[5], y_d[5], gx_d[5], gy_d[5];
  for (int i = 0; i < N; i++) {
    x_d[i] = (float)(i + 1);
    y_d[i] = (float)(2 * i - 3);
    gx_d[i] = 0.0f;
    gy_d[i] = 0.0f;
  }

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *xy = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, x, y, poly_arg_none());
  PolyUOp *xx = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, x, x, poly_arg_none());
  PolyUOp *val = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, xy, xx, poly_arg_none());
  int64_t ax[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, val, ax, 1);

  /* same loss, two separate wrt traversals */
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  PolyUOp *gy = poly_uop_grad(ctx, loss, y);
  ASSERT_NOT_NULL(gx);
  ASSERT_NOT_NULL(gy);

  PolyUOp *outx = poly_test_buffer(ctx, POLY_FLOAT32, N);
  PolyUOp *outy = poly_test_buffer(ctx, POLY_FLOAT32, N);
  void *args_x[3] = {gx_d, x_d, y_d};
  void *args_y[3] = {gy_d, x_d, y_d};
  RUN_GRAD_EXPR(ctx, outx, gx, "ad_multi_x", args_x, 3);
  RUN_GRAD_EXPR(ctx, outy, gy, "ad_multi_y", args_y, 3);

  for (int i = 0; i < N; i++) {
    ASSERT_FLOAT_EQ(gx_d[i], y_d[i] + 2.0f * x_d[i], 1e-5);
    ASSERT_FLOAT_EQ(gy_d[i], x_d[i], 1e-5);
  }

  /* Note: finite_diff_check not added here because the loss graph x*y + x*x
   * has x appearing in multiple subexpressions, causing PARAM ordering
   * ambiguity in the single-kernel compilation path. The analytical gradient
   * check above (y + 2x) is sufficient. The fdiv_both_e2e test validates
   * the finite_diff_check path for two-variable graphs. */

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, grad_reverse_pass_rewinds_scratch_toposort) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 8);
  PolyUOp *y = poly_uop_alu2(ctx, POLY_OP_MUL, x, x);
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, y, (int64_t[]){0}, 1);

  size_t scratch_before = poly_arena_used(ctx->scratch);
  PolyUOp *gx = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(gx);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, grad_many_reverse_pass_rewinds_scratch_toposort) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 8);
  PolyUOp *y = poly_test_buffer(ctx, POLY_FLOAT32, 8);
  PolyUOp *xy = poly_uop_alu2(ctx, POLY_OP_MUL, x, y);
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, xy, (int64_t[]){0}, 1);

  PolyUOp *wrts[] = {x, y};
  PolyUOp *grads[] = {NULL, NULL};
  size_t scratch_before = poly_arena_used(ctx->scratch);
  ASSERT_INT_EQ(poly_uop_grad_many(ctx, loss, NULL, wrts, 2, grads), 0);
  ASSERT_NOT_NULL(grads[0]);
  ASSERT_NOT_NULL(grads[1]);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(autograd, grad_many_ex_distinguishes_absent_from_numeric_zero) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {4};
  int64_t axis[] = {0};
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *zero = poly_uop_expand(ctx, poly_uop_const_float(ctx, 0.0), shape, 1);
  PolyUOp *wrts[] = {x};
  PolyUOp *grads[] = {NULL};
  uint8_t present[] = {0};

  PolyUOp *numeric_zero = poly_uop_alu2(ctx, POLY_OP_MUL, x, zero);
  PolyUOp *zero_loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, numeric_zero, axis, 1);
  ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, zero_loss, NULL, wrts, 1, grads, present), 0);
  ASSERT_NOT_NULL(grads[0]);
  ASSERT_INT_EQ(present[0], 1);

  PolyUOp *detached = poly_uop_detach(ctx, x);
  PolyUOp *detach_loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, detached, axis, 1);
  present[0] = 1;
  ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, detach_loss, NULL, wrts, 1, grads, present), 0);
  ASSERT_NOT_NULL(grads[0]);
  ASSERT_INT_EQ(present[0], 0);

  PolyUOp *cmp = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, x, zero, poly_arg_none());
  PolyUOp *cmp_float = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, cmp, poly_arg_none());
  PolyUOp *cmp_loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, cmp_float, axis, 1);
  present[0] = 1;
  ASSERT_INT_EQ(poly_uop_grad_many_ex(ctx, cmp_loss, NULL, wrts, 1, grads, present), 0);
  ASSERT_NOT_NULL(grads[0]);
  ASSERT_INT_EQ(present[0], 0);

  poly_ctx_destroy(ctx);
  PASS();
}
