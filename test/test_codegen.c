#include "../src/error.h"
/*
 * test_codegen.c — Tests for linearizer, C renderer, and CPU runtime
 */

#include "test_harness.h"
#include "../src/codegen/codegen.h"
#include "../src/codegen/decomp/dtype.h"
#include "../src/codegen/late/coalesce.h"
#include "../src/codegen/late/gater.h"
#include "../src/codegen/opt/tune.h"
#include "../src/codegen/simplify.h"
#include "../src/renderer/cstyle.h"
#include "../src/bigint.h"
#include "../src/frontend.h"
#include "../src/engine/schedule.h"
#include "../src/interp.h"
#include "../src/tensor.h" /* poly_uop_sum_reduce */
#include "../src/uop/spec.h"
#include "../src/uop/symbolic.h"
#include "../src/uop/weak.h"
#include "../src/utils.h"
#include "../src/kernels/kernels.h"
#include "../src/schedule/indexing.h"
#include "../src/uop/movement.h"
#include "../src/schedule/rangeify.h"
#include "../src/device.h"
#include "../src/mixin/creation.h"
#include "../src/mixin/elementwise.h"

#include <inttypes.h>
#include <unistd.h>
#include <sys/stat.h>

TEST(codegen, forced_transcendental_isolates_matcher_cache) {
  int saved = poly_get_transcendental();
  PolyCtx *ctx = poly_ctx_new();
  PolyRendererCaps caps = {.has_sin = true, .has_exp2 = true, .has_log2 = true};
  PolyUOp *x = poly_uop_const_typed(ctx, POLY_FLOAT32, .25);
  const PolyOps ops[] = {POLY_OP_SIN, POLY_OP_EXP2, POLY_OP_LOG2};
  bool ok = true;
  for (int i = 0; i < 3; i++) {
    PolyUOp *input = poly_uop1(ctx, ops[i], POLY_FLOAT32, x, poly_arg_none());
    poly_set_transcendental(1);
    PolyUOp *native = poly_graph_rewrite(ctx, input, poly_get_transcendental_patterns(caps));
    poly_set_transcendental(2);
    PolyUOp *forced = poly_graph_rewrite(ctx, input, poly_get_transcendental_patterns(caps));
    poly_set_transcendental(1);
    PolyUOp *restored = poly_graph_rewrite(ctx, input, poly_get_transcendental_patterns(caps));
    PolyUOp *unsupported =
        poly_graph_rewrite(ctx, input, poly_get_transcendental_patterns((PolyRendererCaps){0}));
    /* Forcing uses exactly the existing decomposition graph, including sharing. */
    ok &=
        native == input && forced && forced != input && restored == input && forced == unsupported;
  }
  poly_set_transcendental(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, forced_sqrt_decomposes_and_restores_native_graph) {
  int saved = poly_get_transcendental();
  PolyCtx *ctx = poly_ctx_new();
  PolyRendererCaps caps = {.has_sin = true, .has_exp2 = true, .has_log2 = true};
  PolyDType types[] = {POLY_FLOAT16, POLY_FLOAT32, POLY_FLOAT64};
  bool ok = true;
  for (int i = 0; i < 3; i++) {
    PolyUOp *x = poly_uop0(ctx, POLY_OP_PARAM, types[i], poly_arg_int(0));
    PolyUOp *input = poly_uop_alu1(ctx, POLY_OP_SQRT, x);
    poly_set_transcendental(1);
    ok &= poly_graph_rewrite(ctx, input, poly_get_transcendental_patterns(caps)) == input;
    poly_set_transcendental(2);
    PolyUOp *forced = poly_graph_rewrite(ctx, input, poly_get_transcendental_patterns(caps));
    int n = 0;
    PolyUOp **nodes = forced ? poly_uop_toposort(ctx, forced, &n) : NULL;
    ok &= forced && forced != input && nodes && n > 10 && poly_dtype_eq(forced->dtype, types[i]);
    for (int j = 0; j < n; j++)
      ok &= nodes[j]->op != POLY_OP_SQRT && nodes[j]->op != POLY_OP_LOG2 &&
            nodes[j]->op != POLY_OP_EXP2;
    poly_set_transcendental(1);
    ok &= poly_graph_rewrite(ctx, input, poly_get_transcendental_patterns(caps)) == input;
  }
  poly_set_transcendental(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, reduction_value_has_explicit_accumulator_load) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 2, 0, POLY_AXIS_REDUCE);
  PolyUOp *input = poly_test_program_param(ctx, POLY_INT32, 2, 0);
  PolyUOp *load = poly_uop_load(ctx, poly_uop_index(ctx, input, &r, 1));
  PolyUOp *src[] = {load, r};
  PolyUOp *red = poly_uop(ctx, POLY_OP_REDUCE, POLY_INT32, src, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *out = poly_apply_pm_reduce(ctx, red);
  bool value =
      out && out->op == POLY_OP_LOAD && out->n_src == 1 && out->src[0]->op == POLY_OP_AFTER;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(value);
  PASS();
}

TEST(codegen, interval_sum_selection_preserves_generic_fallback) {
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *v = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1, 5, 2}, 3, POLY_DEVICE_CPU);
  PolyTensor *lo = poly_tensor_empty(ctx, POLY_INT32, (int64_t[]){4, 1, 1}, 3, POLY_DEVICE_CPU);
  PolyTensor *hi = poly_tensor_empty(ctx, POLY_INT32, (int64_t[]){4, 1, 1}, 3, POLY_DEVICE_CPU);
  PolyUOp *idx = poly_uop_reshape(
      ctx, poly_uop_arange_int_dtype(ctx, 0, 5, 1, POLY_INT32), (int64_t[]){1, 5, 1}, 3
  );
  PolyUOp *mask = poly_uop_alu2(
      ctx, POLY_OP_AND, poly_uop_ge(ctx, idx, lo->uop_physical),
      poly_uop_alu2(ctx, POLY_OP_CMPLT, idx, hi->uop_physical)
  );
  PolyUOp *zero = poly_uop_const_float(ctx, 0);
  PolyUOp *root = poly_uop_sum_reduce(ctx, poly_uop_where(ctx, mask, v->uop_physical, zero), 1, 0);
  ASSERT_EQ(poly_ctx_set_kernel_policy(ctx, 1), 0);
  PolyUOp *selected = poly_kernel_select(ctx, root);
  bool replaced = selected && selected != root;
  PolyUOp *one = poly_uop_expand(
      ctx,
      poly_uop_reshape(
          ctx, poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true)), (int64_t[]){1, 1, 1},
          3
      ),
      (int64_t[]){4, 5, 1}, 3
  );
  PolyUOp *broadcast_mask = poly_uop_alu2(
      ctx, POLY_OP_AND,
      poly_uop_alu2(
          ctx, POLY_OP_CMPNE, poly_uop_alu2(ctx, POLY_OP_CMPLT, idx, lo->uop_physical), one
      ),
      poly_uop_alu2(ctx, POLY_OP_CMPLT, idx, hi->uop_physical)
  );
  PolyUOp *broadcast =
      poly_uop_sum_reduce(ctx, poly_uop_where(ctx, broadcast_mask, v->uop_physical, zero), 1, 0);
  PolyUOp *chosen = poly_kernel_select(ctx, broadcast);
  bool broadcast_replaced = chosen && chosen != broadcast;
  /* A nonzero mask fallback cannot be implemented by skipping excluded rows. */
  PolyUOp *other = poly_uop_sum_reduce(
      ctx, poly_uop_where(ctx, mask, v->uop_physical, poly_uop_const_float(ctx, 1)), 1, 0
  );
  bool rejected = poly_kernel_select(ctx, other) == other;
  poly_tensor_release(v);
  poly_tensor_release(lo);
  poly_tensor_release(hi);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(replaced);
  ASSERT_TRUE(broadcast_replaced);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(codegen, gemm_recognizes_forward_and_backward_views) {
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){8, 24}, 2, POLY_DEVICE_CPU);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){24, 48}, 2, POLY_DEVICE_CPU);
  PolyTensor *dy = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){8, 48}, 2, POLY_DEVICE_CPU);
  PolyUOp *a = poly_tensor_uop_physical(x), *b = poly_tensor_uop_physical(w);
  PolyUOp *g = poly_tensor_uop_physical(dy);
  PolyUOp *products[] = {
      poly_uop_dot(ctx, a, b), poly_uop_dot(ctx, g, poly_uop_permute(ctx, b, (int64_t[]){1, 0}, 2)),
      poly_uop_dot(ctx, poly_uop_permute(ctx, a, (int64_t[]){1, 0}, 2), g)};
  const int64_t expected[][3] = {{8, 48, 24}, {8, 24, 48}, {24, 48, 8}};
  bool correct = true;
  for (int p = 0; p < 3; p++) {
    int count = 0, hits = 0;
    PolyUOp **nodes = poly_uop_toposort(ctx, products[p], &count);
    for (int i = 0; i < count; i++) {
      PolyGemmDesc d;
      if (!poly_kernel_match_gemm(ctx, nodes[i], &d)) continue;
      hits++;
      correct &= d.M == expected[p][0] && d.N == expected[p][1] && d.K == expected[p][2];
    }
    correct &= hits == 1;
  }
  poly_tensor_release(x);
  poly_tensor_release(w);
  poly_tensor_release(dy);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, wasm_gemm_default_is_device_scoped_and_optional) {
  const char *old = getenv("POLY_KERNELS");
  char *saved = old ? strdup(old) : NULL;
  unsetenv("POLY_KERNELS");
  bool correct = true;
  const PolyDevice devices[] = {POLY_DEVICE_WASM, POLY_DEVICE_CPU, POLY_DEVICE_WEBGPU};
  const int rows[] = {1, 16, 64}, inner[] = {32, 128, 64}, cols[] = {8, 192, 128};
  const char *names[] = {"wasm_gemm", "avx2_gemm", "webgpu_gemm"};
  for (int target = 0; target < 3; target++)
    for (int policy = -1; policy <= 1; policy++) {
      PolyCtx *ctx = poly_ctx_new();
      if (policy >= 0) correct &= poly_ctx_set_kernel_policy(ctx, policy) == 0;
      PolyTensor *a = poly_tensor_empty(
          ctx, POLY_FLOAT32, (int64_t[]){rows[target], inner[target]}, 2, devices[target]
      );
      PolyTensor *b = poly_tensor_empty(
          ctx, POLY_FLOAT32, (int64_t[]){cols[target], inner[target]}, 2, devices[target]
      );
      PolyUOp *dot = poly_uop_dot(
          ctx, a->uop_physical, poly_uop_permute(ctx, b->uop_physical, (int64_t[]){1, 0}, 2)
      );
      PolyUOp *chosen = poly_kernel_select(ctx, dot);
      bool expect = policy == 1 || (target == 0 && policy == -1);
      correct &= chosen && (chosen != dot) == expect;
      int n = 0, calls = 0;
      PolyUOp **nodes = poly_uop_toposort_alloc(ctx, chosen, &n);
      for (int i = 0; i < n; i++)
        if (nodes[i]->op == POLY_OP_CALL) {
          calls++;
          /* Ordinary row-major weights stay in producer order, not panel packed. */
          PolyUOp *right = nodes[i]->src[3];
          while (right->op == POLY_OP_RESHAPE || right->op == POLY_OP_STAGE)
            right = right->src[0];
          if (target == 0) correct &= right == poly_uop_base(b->uop_physical);
          correct &= nodes[i]->src[0]->arg.kind == POLY_ARG_KERNEL_INFO &&
                     !strcmp(nodes[i]->src[0]->arg.kernel_info->name, names[target]);
        }
      correct &= calls == (expect ? 1 : 0);
      poly_uop_toposort_free(nodes);
      poly_tensor_release(a);
      poly_tensor_release(b);
      poly_ctx_destroy(ctx);
    }
  if (saved) {
    setenv("POLY_KERNELS", saved, 1);
    free(saved);
  } else
    unsetenv("POLY_KERNELS");
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, wasm_softmax_matches_only_stable_last_axis_outputs) {
  /* PG-DIV-122. Large bounds here only construct graphs. */
  const struct {
    int rows, width, axis, enabled;
    PolyDevice device;
    PolyDType dtype;
    bool selected;
  } cases[] = {
      {64, 32, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, true},
      {8, 257, 1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, true},
      {1, 4096, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, true},
      {2048, 4096, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, true},
      {2049, 4096, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, false},
      {1, 4097, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, false},
      {80, 31, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, false},
      {63, 32, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT32, false},
      {64, 32, -1, 0, POLY_DEVICE_WASM, POLY_FLOAT32, false},
      {64, 32, 0, 1, POLY_DEVICE_WASM, POLY_FLOAT32, false},
      {64, 32, -1, 1, POLY_DEVICE_WASM, POLY_FLOAT64, false},
      {64, 32, -1, 1, POLY_DEVICE_CPU, POLY_FLOAT32, false},
      {64, 32, -1, 1, POLY_DEVICE_WEBGPU, POLY_FLOAT32, false},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    PolyCtx *ctx = poly_ctx_new();
    ASSERT_EQ(poly_ctx_set_kernel_policy(ctx, cases[i].enabled), 0);
    int64_t shape[] = {cases[i].rows, cases[i].width};
    PolyTensor *x = poly_tensor_empty(ctx, cases[i].dtype, shape, 2, cases[i].device);
    ASSERT_NOT_NULL(x);
    PolyUOp *p = poly_uop_softmax(ctx, x->uop_physical, cases[i].axis);
    ASSERT_NOT_NULL(p);
    PolyUOp *selected = poly_kernel_select_node(ctx, p);
    ASSERT_NOT_NULL(selected);
    ASSERT_TRUE((selected != p) == cases[i].selected);
    ASSERT_TRUE(poly_kernel_select_node(ctx, selected) == selected);
    if (cases[i].selected) {
      PolyUOp *after = poly_uop_base(selected);
      ASSERT_EQ(after->op, POLY_OP_AFTER);
      PolyUOp *call = after->src[1];
      ASSERT_EQ(call->op, POLY_OP_CALL);
      ASSERT_EQ(call->n_src, 3);
      ASSERT_TRUE(call->src[1] == after->src[0]);
      ASSERT_TRUE(strcmp(call->src[0]->arg.kernel_info->name, "wasm_softmax") == 0);
    }
    poly_tensor_release(x);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(codegen, wasm_softmax_rejects_similar_normalized_exponentials) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_EQ(poly_ctx_set_kernel_policy(ctx, 1), 0);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 8, 129}, 3, POLY_DEVICE_WASM);
  ASSERT_NOT_NULL(x);
  PolyUOp *a = x->uop_physical;
  PolyUOp *shift = poly_uop_sub(ctx, a, poly_uop_max_reduce(ctx, a, -1, 1));
  PolyUOp *e = poly_uop_exp(ctx, shift);
  PolyUOp *wrong_axis = poly_uop_sub(ctx, a, poly_uop_max_reduce(ctx, a, 1, 1));
  PolyUOp *terms[] = {
      poly_uop_exp(ctx, a), poly_uop_exp(ctx, wrong_axis), poly_uop_alu1(ctx, POLY_OP_EXP2, shift),
      e};
  for (int i = 0; i < 4; i++) {
    PolyUOp *sum = poly_uop_sum_reduce(ctx, terms[i], i == 3 ? 1 : -1, 1);
    PolyUOp *p = poly_uop_mul(ctx, terms[i], poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, sum));
    ASSERT_NOT_NULL(p);
    ASSERT_TRUE(poly_kernel_select_node(ctx, p) == p);
  }
  /* Callify has removed the DETACH. The shifted exponential still matches. */
  PolyUOp *total = poly_uop_sum_reduce(ctx, e, -1, 1);
  PolyUOp *p = poly_uop_mul(ctx, e, poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, total));
  PolyUOp *selected = poly_kernel_select_node(ctx, p);
  ASSERT_NOT_NULL(selected);
  ASSERT_TRUE(selected != p);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, wasm_attention_materializes_only_reused_probabilities) {
  /* PG-DIV-121. Check the physical rewrite, its fixed point and both
   * memory bounds without executing or allocating the large test tables. */
  const struct {
    int rows, k, n, batches, enabled;
    PolyDType dtype;
    bool materialize;
  } cases[] = {
      {64, 32, 32, 2, 1, POLY_FLOAT32, true},     {33, 63, 47, 2, 1, POLY_FLOAT32, true},
      {64, 32, 32, 2, 0, POLY_FLOAT32, false},    {63, 32, 32, 2, 1, POLY_FLOAT32, false},
      {80, 31, 32, 2, 1, POLY_FLOAT32, false},    {64, 32, 31, 2, 1, POLY_FLOAT32, false},
      {64, 32, 32, 2, 1, POLY_FLOAT64, false},    {512, 32, 32, 1, 1, POLY_FLOAT32, false},
      {1, 4096, 32, 2, 1, POLY_FLOAT32, true},    {1, 4097, 32, 2, 1, POLY_FLOAT32, true},
      {2048, 2048, 32, 2, 1, POLY_FLOAT32, true}, {2048, 2049, 32, 2, 1, POLY_FLOAT32, false},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    PolyCtx *ctx = poly_ctx_new();
    ASSERT_EQ(poly_ctx_set_kernel_policy(ctx, cases[i].enabled), 0);
    int64_t ps[] = {2, cases[i].rows, cases[i].k};
    int64_t vs[] = {cases[i].batches, cases[i].k, cases[i].n};
    PolyTensor *x = poly_tensor_empty(ctx, cases[i].dtype, ps, 3, POLY_DEVICE_WASM);
    PolyTensor *v = poly_tensor_empty(ctx, cases[i].dtype, vs, 3, POLY_DEVICE_WASM);
    ASSERT_NOT_NULL(x);
    ASSERT_NOT_NULL(v);
    PolyUOp *p = poly_uop_softmax(ctx, x->uop_physical, -1);
    PolyUOp *dot = poly_uop_dot(ctx, p, v->uop_physical);
    PolyUOp *selected = poly_kernel_select(ctx, dot);
    ASSERT_NOT_NULL(selected);
    ASSERT_TRUE(poly_kernel_select(ctx, selected) == selected);
    ASSERT_TRUE(poly_kernel_select(ctx, p) == p);
    PolyUOp *table = p;
    if (cases[i].materialize && cases[i].k <= 4096) {
      PolyGemmDesc d;
      ASSERT_TRUE(poly_kernel_match_gemm(ctx, poly_uop_base(selected), &d));
      ASSERT_EQ(d.a->op, POLY_OP_RESHAPE);
      table = d.a->src[0];
      PolyUOp *after = poly_uop_base(table);
      ASSERT_EQ(after->op, POLY_OP_AFTER);
      ASSERT_EQ(after->src[1]->op, POLY_OP_CALL);
      ASSERT_TRUE(strcmp(after->src[1]->src[0]->arg.kernel_info->name, "wasm_softmax") == 0);
    } else if (cases[i].materialize) {
      table = poly_uop_contiguous(ctx, p);
    }
    ASSERT_TRUE(selected == poly_uop_dot(ctx, table, v->uop_physical));
    PolyUOp *plain = poly_uop_dot(ctx, x->uop_physical, v->uop_physical);
    ASSERT_TRUE(poly_kernel_select(ctx, plain) == plain);
    poly_tensor_release(x);
    poly_tensor_release(v);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(codegen, wasm_attention_preserves_unshifted_exponentials) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_EQ(poly_ctx_set_kernel_policy(ctx, 1), 0);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 64, 32}, 3, POLY_DEVICE_WASM);
  PolyTensor *v = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 32, 32}, 3, POLY_DEVICE_WASM);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(v);
  /* The reuse rule applies, but adding a max shift would change overflow. */
  PolyUOp *e = poly_uop_exp(ctx, x->uop_physical);
  PolyUOp *sum = poly_uop_sum_reduce(ctx, e, -1, 1);
  PolyUOp *p = poly_uop_mul(ctx, e, poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, sum));
  PolyUOp *table = poly_uop_contiguous(ctx, p);
  ASSERT_TRUE(poly_kernel_select_node(ctx, table) == table);
  PolyUOp *dot = poly_uop_dot(ctx, p, v->uop_physical);
  ASSERT_NOT_NULL(dot);
  ASSERT_TRUE(poly_kernel_select(ctx, dot) == poly_uop_dot(ctx, table, v->uop_physical));
  poly_tensor_release(x);
  poly_tensor_release(v);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, wasm_gemm_reads_registers_outside_the_ended_reduction) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_INT_EQ(poly_ctx_set_kernel_policy(ctx, 1), 0);
  PolyTensor *x =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){6, 12, 12, 12}, 4, POLY_DEVICE_WASM);
  PolyUOp *flat = poly_uop_reshape(ctx, x->uop_physical, (int64_t[]){6, 1728}, 2);
  PolyUOp *dot = poly_uop_dot(ctx, flat, poly_uop_permute(ctx, flat, (int64_t[]){1, 0}, 2));
  PolyUOp *chosen = poly_kernel_select(ctx, dot);
  int n = 0, reads = 0, leaks = 0;
  PolyUOp **nodes = poly_uop_toposort_alloc(ctx, chosen, &n);
  for (int i = 0; i < n; i++) {
    PolyUOp *u = nodes[i];
    if (u->op != POLY_OP_AFTER || u->n_src != 2 || u->src[1]->op != POLY_OP_END) continue;
    PolyUOp *end = u->src[1];
    if (end->n_src != 2 || end->src[1]->op != POLY_OP_RANGE ||
        poly_range_axis_type(end->src[1]->arg) != POLY_AXIS_REDUCE)
      continue;
    reads++;
    /* An independent link to a store inside K would survive a rewrite
     * replacing the reduction ranges under END. */
    leaks += poly_uop_in_ranges(ctx, u->src[0], end->src[1]);
  }
  poly_uop_toposort_free(nodes);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(reads > 0);
  ASSERT_INT_EQ(leaks, 0);
  PASS();
}

TEST(codegen, portable_packed_gemm_selection) {
  const char *old = getenv("POLY_KERNELS");
  char *saved = old ? strdup(old) : NULL;
  setenv("POLY_KERNELS", "1", 1);
  const PolyDevice devices[] = {POLY_DEVICE_WASM, POLY_DEVICE_WEBGPU};
  const char *names[] = {"wasm_gemm", "webgpu_gemm"};
  bool correct = true;
  for (int target = 0; target < 2; target++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){16, 128}, 2, devices[target]);
    PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){128, 128}, 2, devices[target]);
    PolyUOp *dot = poly_uop_dot(ctx, poly_tensor_uop_physical(a), poly_tensor_uop_physical(b));
    PolyUOp *selected = poly_kernel_select(ctx, dot);
    int n = 0, hits = 0;
    PolyUOp **nodes = selected ? poly_uop_toposort(ctx, selected, &n) : NULL;
    for (int i = 0; i < n; i++) {
      hits += nodes[i]->arg.kind == POLY_ARG_KERNEL_INFO &&
              !strcmp(nodes[i]->arg.kernel_info->name, names[target]);
      /* Browser targets cannot consume a C intrinsic string. */
      correct &= nodes[i]->op != POLY_OP_CUSTOM && nodes[i]->op != POLY_OP_CUSTOMI;
    }
    correct &= hits == (target == 0 ? 1 : 0);
    if (target == 1) correct &= selected == dot;
    correct &= poly_ctx_set_kernel_policy(ctx, 0) == -1;
    correct &= poly_ctx_set_kernel_policy(ctx, 1) == 0;
    poly_tensor_release(a);
    poly_tensor_release(b);
    poly_ctx_destroy(ctx);
  }
  if (saved) {
    setenv("POLY_KERNELS", saved, 1);
    free(saved);
  } else
    unsetenv("POLY_KERNELS");
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, wasm_gemm_non_float32_fallback) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_kernel_policy(ctx, 1);
  PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT64, (int64_t[]){32, 63}, 2, POLY_DEVICE_WASM);
  PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT64, (int64_t[]){63, 64}, 2, POLY_DEVICE_WASM);
  PolyUOp *dot = poly_uop_dot(ctx, poly_tensor_uop_physical(a), poly_tensor_uop_physical(b));
  bool unchanged = poly_kernel_select(ctx, dot) == dot;
  poly_tensor_release(a);
  poly_tensor_release(b);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(unchanged);
  PASS();
}

TEST(codegen, webgpu_gemm_workgroup_tiling) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_kernel_policy(ctx, 1);
  PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){64, 64}, 2, POLY_DEVICE_WEBGPU);
  PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){64, 128}, 2, POLY_DEVICE_WEBGPU);
  PolyUOp *dot = poly_uop_dot(ctx, poly_tensor_uop_physical(a), poly_tensor_uop_physical(b));
  PolyUOp *selected = poly_kernel_select(ctx, dot), *kernel = NULL;
  int count = 0;
  PolyUOp **nodes = poly_uop_toposort(ctx, selected, &count);
  for (int i = 0; i < count; i++)
    if (nodes[i]->arg.kind == POLY_ARG_KERNEL_INFO &&
        !strcmp(nodes[i]->arg.kernel_info->name, "webgpu_gemm"))
      kernel = nodes[i];
  int nl = 0;
  PolyUOp **lin = kernel ? poly_linearize_webgpu(ctx, kernel, &nl) : NULL;
  char *wgsl = lin ? poly_render_wgsl(ctx, lin, nl, "webgpu_gemm") : NULL;
  int barriers = 0;
  if (wgsl)
    for (char *p = wgsl; (p = strstr(p, "workgroupBarrier()")); p++)
      barriers++;
  bool valid = wgsl && strstr(wgsl, "var<workgroup>") && strstr(wgsl, "@workgroup_size(32,") &&
               barriers == 2;
  free(wgsl);
  free(lin);
  poly_tensor_release(a);
  poly_tensor_release(b);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(codegen, cpu_packed_gemm_selection) {
  int expected = 0;
#if defined(__x86_64__) && !defined(__EMSCRIPTEN__)
  const char *arch = getenv("POLY_CPU_ARCH");
  expected = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
             (!arch || !arch[0] || !strcmp(arch, "native"));
#endif
  const char *old = getenv("POLY_KERNELS");
  char *saved = old ? strdup(old) : NULL;
  setenv("POLY_KERNELS", "1", 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){4, 7}, 2, POLY_DEVICE_CPU);
  PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){7, 24}, 2, POLY_DEVICE_CPU);
  PolyUOp *dot = poly_uop_dot(ctx, poly_tensor_uop_physical(a), poly_tensor_uop_physical(b));
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, dot, poly_arg_none());
  PolyUOp *graph = poly_kernel_select(ctx, sink);
  int n = 0, selected = 0;
  PolyUOp **nodes = graph ? poly_uop_toposort(ctx, graph, &n) : NULL;
  for (int i = 0; i < n; i++)
    selected += nodes[i]->arg.kind == POLY_ARG_KERNEL_INFO &&
                !strcmp(nodes[i]->arg.kernel_info->name, "avx2_gemm");
  setenv("POLY_KERNELS", "0", 1);
  /* Selection allocates fresh CALL buffers; compare the selected provider,
   * not graph identity, when checking that the environment is sampled once. */
  PolyUOp *reselected = poly_kernel_select(ctx, sink);
  int selected_again = 0;
  nodes = reselected ? poly_uop_toposort(ctx, reselected, &n) : NULL;
  for (int i = 0; i < n; i++)
    selected_again += nodes[i]->arg.kind == POLY_ARG_KERNEL_INFO &&
                      !strcmp(nodes[i]->arg.kernel_info->name, "avx2_gemm");
  bool unchanged = reselected && selected_again == selected;
  setenv("POLY_KERNELS", "1", 1);
  float av[28], bv[168], actual[96];
  for (int i = 0; i < 28; i++)
    av[i] = (i % 9 - 4) / 11.0f;
  for (int i = 0; i < 168; i++)
    bv[i] = (i % 13 - 6) / 17.0f;
  bool correct =
      poly_buffer_write(
          ctx, (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(a)), av, sizeof(av)
      ) == 0 &&
      poly_buffer_write(
          ctx, (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(b)), bv, sizeof(bv)
      ) == 0;
  PolyTensor *out = poly_tensor_dot(ctx, a, b), *realized = NULL;
  correct &= out && poly_realize_tensors(ctx, &out, 1, &realized) == 0;
  correct &= realized &&
             poly_buffer_read(
                 ctx, (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(realized)),
                 actual, sizeof(actual)
             ) == 0;
  if (correct)
    for (int m = 0; m < 4; m++)
      for (int n = 0; n < 24; n++) {
        double ref = 0;
        for (int k = 0; k < 7; k++)
          ref += (double)av[m * 7 + k] * bv[k * 24 + n];
        correct &= fabs(actual[m * 24 + n] - ref) < 2e-5;
      }
  if (out) poly_tensor_release(out);
  /* A computed, permuted producer must keep its own materialization order.
   * Flattening the view before the CALL changes upstream reduction tiling. */
  PolyUOp *base = poly_uop_add(
      ctx, poly_uop_reshape(ctx, poly_tensor_uop_physical(a), (int64_t[]){2, 2, 7}, 3),
      poly_uop_const_float(ctx, 1)
  );
  PolyUOp *view = poly_uop_permute(ctx, base, (int64_t[]){1, 0, 2}, 3);
  view = poly_uop_reshape(ctx, view, (int64_t[]){4, 7}, 2);
  graph = poly_kernel_select(ctx, poly_uop_dot(ctx, view, poly_tensor_uop_physical(b)));
  nodes = poly_uop_toposort(ctx, graph, &n);
  bool preserves_layout = !expected;
  for (int i = 0; i < n; i++) {
    if (nodes[i]->op != POLY_OP_CALL || nodes[i]->n_src != 4) continue;
    PolyUOp *input = nodes[i]->src[2];
    while (input->op == POLY_OP_RESHAPE)
      input = input->src[0];
    preserves_layout = input->op == POLY_OP_STAGE && input->src[0] == base;
  }
  /* Attention AV must consume one materialized probability table, not
   * recompute its exponential for every output channel in the reduction. */
  PolyUOp *prob = poly_uop_softmax(ctx, poly_tensor_uop_physical(a), -1);
  PolyUOp *values = poly_uop_shrink_to(ctx, poly_tensor_uop_physical(b), (int64_t[]){7, 8}, 2);
  PolyUOp *attention = poly_uop_dot(ctx, prob, values);
  graph = poly_kernel_select(ctx, attention);
  PolyUOp *attention_graph = graph;
  nodes = poly_uop_toposort(ctx, graph, &n);
  bool materializes_prob = false;
  for (int i = 0; i < n; i++)
    materializes_prob |= nodes[i]->op == POLY_OP_STAGE && nodes[i]->src[0] == prob;
  PolyUOp *exponential = poly_uop_exp(ctx, poly_tensor_uop_physical(a));
  PolyUOp *unnormalized = poly_uop_mul(
      ctx, exponential, poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, poly_tensor_uop_physical(a))
  );
  PolyUOp *other_dot = poly_uop_dot(ctx, unnormalized, values);
  bool leaves_other_dot = poly_kernel_select(ctx, other_dot) == other_dot;
  setenv("POLY_KERNELS", "0", 1);
  bool attention_unchanged = poly_kernel_select(ctx, attention) == attention_graph;
  poly_tensor_release(a);
  poly_tensor_release(b);
  poly_ctx_destroy(ctx);
  if (saved) {
    setenv("POLY_KERNELS", saved, 1);
    free(saved);
  } else
    unsetenv("POLY_KERNELS");
  ASSERT_INT_EQ(selected, expected);
  ASSERT_TRUE(unchanged && correct);
  ASSERT_TRUE(preserves_layout);
  ASSERT_INT_EQ(materializes_prob, expected);
  ASSERT_TRUE(attention_unchanged);
  ASSERT_TRUE(leaves_other_dot);
  PASS();
}

TEST(codegen, cpu_gemm_expanded_tiles_preserve_ordered_fma) {
  int n_impls = 0;
  poly_cpu_kernel_impls(&n_impls);
  if (!n_impls) SKIP("AVX2/FMA provider unavailable");
  bool correct = true;
  for (int m = 1; m <= 4; m *= 2) {
    for (int n = 8; n <= 24; n += 8) {
      const int k = 1024;
      PolyCtx *ctx = poly_ctx_new();
      poly_ctx_set_kernel_policy(ctx, 1);
      PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){m, k}, 2, POLY_DEVICE_CPU);
      PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){k, n}, 2, POLY_DEVICE_CPU);
      float *av = malloc((size_t)m * k * sizeof(float));
      float *bv = malloc((size_t)k * n * sizeof(float));
      float actual[4 * 24] = {0};
      for (int i = 0; i < m * k; i++)
        av[i] = (i % 19 - 9) / 31.0f;
      for (int i = 0; i < k * n; i++)
        bv[i] = (i % 17 - 8) / 23.0f;
      /* Cancellation and nonfinites exercise the accumulation contract,
       * not merely a tolerance against a differently ordered BLAS result. */
      av[0] = 0x1p24f;
      av[1] = 1;
      av[2] = -0x1p24f;
      bv[0] = INFINITY;
      bv[1] = NAN;
      correct &= poly_buffer_write(
                     ctx, poly_uop_buffer(ctx, a->uop_physical), av, (size_t)m * k * sizeof(float)
                 ) == 0;
      correct &= poly_buffer_write(
                     ctx, poly_uop_buffer(ctx, b->uop_physical), bv, (size_t)k * n * sizeof(float)
                 ) == 0;
      PolyTensor *out = poly_tensor_dot(ctx, a, b), *realized = NULL;
      PolyUOp *selected = poly_kernel_select(ctx, out->uop_physical);
      int count = 0, fmadds = 0;
      PolyUOp **nodes = poly_uop_toposort(ctx, selected, &count);
      for (int i = 0; i < count; i++)
        fmadds += nodes[i]->op == POLY_OP_CUSTOM && nodes[i]->arg.kind == POLY_ARG_STRING &&
                  strstr(nodes[i]->arg.str, "vfmaddps256") != NULL;
      correct &= fmadds == m * (n / 8);
      correct &= poly_realize_tensors(ctx, &out, 1, &realized) == 0 && realized;
      PolyUOp *buf = realized ? poly_uop_buffer(ctx, realized->uop_physical) : NULL;
      correct &= buf && poly_buffer_read(ctx, buf, actual, (size_t)m * n * sizeof(float)) == 0;
      if (buf)
        for (int row = 0; row < m; row++)
          for (int col = 0; col < n; col++) {
            float ref = 0;
            for (int q = 0; q < k; q++)
              ref = fmaf(av[row * k + q], bv[q * n + col], ref);
            float got = actual[row * n + col];
            correct &= isnan(ref) ? isnan(got) : memcmp(&got, &ref, sizeof(float)) == 0;
          }
      free(av);
      free(bv);
      poly_tensor_release(out);
      poly_tensor_release(a);
      poly_tensor_release(b);
      poly_ctx_destroy(ctx);
    }
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, packed_gemm_function_and_thread_boundaries) {
  const char *keys[] = {"POLY_KERNELS", "NUM_CPU_THREADS", "THREADS"};
  char *saved[3];
  for (int i = 0; i < 3; i++)
    saved[i] = getenv(keys[i]) ? strdup(getenv(keys[i])) : NULL;
  setenv(keys[0], "1", 1);
  setenv(keys[1], "4", 1);
  setenv(keys[2], "1", 1);
  int n_impls = 0;
  poly_cpu_kernel_impls(&n_impls);
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){12, 1024}, 2, POLY_DEVICE_CPU);
  PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1024, 72}, 2, POLY_DEVICE_CPU);
  PolyUOp *pa = poly_uop_param(ctx, 0, poly_tensor_uop_physical(a));
  PolyUOp *pb = poly_uop_param(ctx, 1, poly_tensor_uop_physical(b));
  PolyUOp *params[] = {pa, pb};
  for (int i = 0; i < 2; i++) {
    PolyUOp *p = poly_uop_base(params[i]);
    ASSERT_INT_EQ(p->op, POLY_OP_PARAM);
    PolyParamArg arg = *p->arg.param;
    arg.device = NULL;
    PolyUOp *bare = poly_uop1(ctx, POLY_OP_PARAM, p->dtype, p->src[0], poly_arg_param(&arg));
    params[i] = poly_uop_substitute(ctx, params[i], &p, &bare, 1);
  }
  PolyUOp *dot = poly_uop_dot(ctx, params[0], params[1]);
  PolyUOp *body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, dot, poly_arg_none());
  PolyUOp *src[] = {body, poly_tensor_uop_physical(a), poly_tensor_uop_physical(b)};
  PolyCallInfo info = {.name = "matmul"};
  PolyUOp *fn = poly_uop(ctx, POLY_OP_FUNCTION, POLY_VOID, src, 3, poly_arg_call_info(&info));
  PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, POLY_FLOAT32, fn, poly_arg_int(0));
  PolyUOp *resolved = poly_apply_earliest_rewrites(ctx, out);
  int count = 0, selected = 0, workers = 0;
  PolyUOp **nodes = resolved ? poly_uop_toposort(ctx, resolved, &count) : NULL;
  for (int i = 0; i < count; i++) {
    selected += nodes[i]->arg.kind == POLY_ARG_KERNEL_INFO &&
                !strcmp(nodes[i]->arg.kernel_info->name, "avx2_gemm");
    if (nodes[i]->op == POLY_OP_RANGE && poly_range_axis_type(nodes[i]->arg) == POLY_AXIS_THREAD)
      workers = nodes[i]->src[0]->arg.i;
  }
  /* A precompiled body is authored kernel code, not an invitation to rewrite
   * its internal contractions. Both the selector and FUNCTION resolver skip it. */
  info.precompile = true;
  PolyUOp *opaque = poly_uop(ctx, POLY_OP_FUNCTION, POLY_VOID, src, 3, poly_arg_call_info(&info));
  bool untouched = poly_kernel_select(ctx, opaque) == opaque &&
                   poly_apply_earliest_rewrites(ctx, opaque) == opaque;
  poly_tensor_release(a);
  poly_tensor_release(b);
  poly_ctx_destroy(ctx);
  for (int i = 0; i < 3; i++) {
    if (saved[i]) {
      setenv(keys[i], saved[i], 1);
      free(saved[i]);
    } else
      unsetenv(keys[i]);
  }
  ASSERT_INT_EQ(selected, n_impls ? 1 : 0);
  ASSERT_INT_EQ(workers, n_impls ? 3 : 0);
  ASSERT_TRUE(untouched);
  PASS();
}

TEST(codegen, float_value_slices_are_not_storage_views) {
  /* #18278 leaves SHRINK to inherit its rewritten source dtype. LOAD/STACK
   * value slices still must not acquire storage tags or a cast around storage. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *values[] = {poly_uop_const_float(ctx, 1.0f), poly_uop_const_float(ctx, 2.0f)};
  for (int i = 0; i < 2; i++)
    values[i] = poly_uop_cast(ctx, values[i], POLY_FLOAT16);
  PolyUOp *stack = poly_uop_stack(ctx, values, 2);
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_FLOAT16, 4, 0, POLY_ADDR_GLOBAL);
  PolyUOp *address = poly_uop_shrink(ctx, buf, (int64_t[][2]){{0, 2}}, 1);
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT16, address, poly_arg_none());
  PolyUOp *sources[] = {stack, load};
  bool correct = true;
  for (int i = 0; i < 2; i++) {
    PolyUOp *slice = poly_uop_shrink(ctx, sources[i], (int64_t[][2]){{0, 1}}, 1);
    PolyFloatDecompContext fctx = {.from = POLY_FLOAT16, .to = POLY_FLOAT32};
    /* Match the pinned walk with the upstream hunk: SHRINK no longer matches
     * the catch-all, so the single pass descends into its value source. */
    PolyUOp *out = poly_graph_walk_rewrite(ctx, slice, NULL, poly_pm_float_decomp(), &fctx, true);
    correct &= out && out->op == POLY_OP_SHRINK && out->tag_arg.kind == POLY_ARG_NONE &&
               poly_dtype_eq(out->dtype, POLY_FLOAT32) && out->src[0]->op == POLY_OP_STACK &&
               out->src[0]->n_src == 2 && out->src[1] == slice->src[1] &&
               out->src[2] == slice->src[2];
    for (int j = 0; correct && j < 2; j++) {
      PolyUOp *lane = out->src[0]->src[j];
      correct &= poly_dtype_eq(lane->dtype, POLY_FLOAT32) &&
                 lane->op == (i ? POLY_OP_BITCAST : POLY_OP_CAST);
      if (!i) correct &= lane->src[0] == values[j];
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, domains_gpudims_symbolic_limits) {
  /* v0.14 get_grouped_dims rejects unresolved cap comparisons and cannot
   * factor a variable by factoring its maximum. Binding n=9 must not
   * silently launch floor(9/2)*2 workitems. */
  bool correct = true;
  const int lows[] = {4, 9, 4, 8};
  const int highs[] = {16, 16, 8, 8};
  const int limits[] = {8, 8, 8, 4};
  for (int i = 0; i < 4; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *n = poly_uop_variable(
        ctx, "n", poly_arg_int(lows[i]), poly_arg_int(highs[i]), POLY_WEAKINT, 1, true
    );
    PolyUOp *r =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, n, poly_arg_range(0, POLY_AXIS_GLOBAL));
    PolyUOp *sink = poly_test_kernel_sink(ctx, &r, 1, "symbolic_limit");
    PolyUOp *out =
        poly_add_gpudims_ex(ctx, sink, (PolyRendererCaps){.global_max = {limits[i], 64, 64}});
    if (i < 2)
      correct &= out == NULL;
    else if (i == 2)
      correct &= out && out->src[0]->op == POLY_OP_SPECIAL && out->src[0]->src[0] == n;
    else
      correct &= out && out->src[0]->op != POLY_OP_RANGE;
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, tail_gpudims_unit_cap) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 2, 0, POLY_AXIS_GLOBAL);
  PolyUOp *sink = poly_test_kernel_sink(ctx, &r, 1, "unit_cap");
  PolyUOp *out = poly_add_gpudims_ex(ctx, sink, (PolyRendererCaps){.global_max = {1, 2, 2}});
  bool correct =
      out && out->src[0]->op == POLY_OP_SPECIAL && strcmp(out->src[0]->arg.str, "gidx1") == 0;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, tail_gpudims_range_key_precedence) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *global = poly_uop_range(ctx, 4, 0, POLY_AXIS_GLOBAL);
  PolyUOp *local = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOCAL);
  PolyUOp *reduce = poly_uop_range(ctx, 4, 0, POLY_AXIS_REDUCE);
  PolyUOp *src[] = {global, local};
  PolyUOp *out = poly_add_gpudims(ctx, poly_test_kernel_sink(ctx, src, 2, "local_last"));
  bool local_last = out && out->src[0] == out->src[1] && out->src[0]->op == POLY_OP_SPECIAL &&
                    strcmp(out->src[0]->arg.str, "lidx0") == 0;
  src[0] = reduce;
  src[1] = global;
  out = poly_add_gpudims(ctx, poly_test_kernel_sink(ctx, src, 2, "reduce_first"));
  bool preserve_reduce = out && out->src[0] == reduce && out->src[1]->op == POLY_OP_SPECIAL;
  src[0] = global;
  src[1] = reduce;
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 2, "reduce_last");
  bool reduce_last = poly_add_gpudims(ctx, sink) == sink;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(local_last);
  ASSERT_TRUE(preserve_reduce);
  ASSERT_TRUE(reduce_last);
  PASS();
}

/* Pinned coalesce.py chooses width on the ungated coordinate using UOp.divides,
 * including ParamArg.multiple_of, then reapplies the predicate to SHRINK. */
static int bundle_coalesced_loads(PolyDType dtype, bool masked, bool aligned) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_program_param(ctx, dtype, 64, 0);
  PolyUOp *r = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOOP);
  PolyUOp *base = aligned
                      ? poly_uop_variable(
                            ctx, "aligned", poly_arg_int(0), poly_arg_int(60), POLY_WEAKINT, 4, true
                        )
                      : poly_uop_mul(ctx, r, poly_uop_const_like_int(ctx, r, 4));
  PolyUOp *gate = poly_uop_alu2(ctx, POLY_OP_CMPLT, r, poly_uop_const_like_int(ctx, r, 2));
  PolyUOp *loads[4];
  for (int i = 0; i < 4; i++) {
    PolyUOp *idx = poly_uop_add(ctx, base, poly_uop_const_like_int(ctx, base, i));
    if (masked)
      idx = poly_uop3(
          ctx, POLY_OP_WHERE, idx->dtype, gate, idx,
          poly_uop_const(ctx, poly_arg_invalid(), idx->dtype), poly_arg_none()
      );
    loads[i] = poly_uop_load(ctx, poly_uop_index(ctx, buf, &idx, 1));
  }
  PolyUOp *out = poly_memory_coalescing(
      ctx, poly_uop_sink(ctx, loads, 4), (PolyRendererCaps){.max_vec_width = 4}
  );
  int n = 0, count = 0;
  PolyUOp **topo = out ? poly_uop_toposort(ctx, out, &n) : NULL;
  for (int i = 0; i < n; i++) {
    if (topo[i]->op != POLY_OP_LOAD) continue;
    count++;
    if (topo[i]->src[0]->op != POLY_OP_SHRINK)
      count += 100;
    else {
      PolyUOp *addr = topo[i]->src[0];
      if (addr->n_src != 3 || addr->src[2]->arg.i != 4 ||
          (masked && (addr->src[1]->op != POLY_OP_WHERE || addr->src[1]->src[0] != gate)))
        count += 100;
    }
  }
  poly_ctx_destroy(ctx);
  return count;
}

TEST(codegen, bundle_coalesce_mask_after_width) {
  ASSERT_INT_EQ(bundle_coalesced_loads(POLY_FLOAT32, true, false), 1);
  PASS();
}

TEST(codegen, bundle_coalesce_param_alignment) {
  ASSERT_INT_EQ(bundle_coalesced_loads(POLY_FLOAT32, false, true), 1);
  PASS();
}

TEST(codegen, bundle_coalesce_fp8_storage) {
  ASSERT_INT_EQ(bundle_coalesced_loads(POLY_FP8E4M3, false, false), 1);
  PASS();
}

TEST(codegen, wasm_unaligned_coalescing_preserves_accesses_and_predicates) {
  const char *devices[] = {"WASM", "CPU", "WEBGPU", NULL};
  bool correct = true;
  for (int device = 0; device < 4; device++)
    for (int store = 0; store < 2; store++)
      for (int start = 0; start < 4; start++)
        for (int count = 1; count <= 7; count++)
          for (int masked_tail = 0; masked_tail < 2; masked_tail++) {
            PolyCtx *ctx = poly_ctx_new();
            PolyUOp *buf = poly_test_program_param(ctx, POLY_FLOAT32, start + count, 0);
            PolyUOp *gate = poly_uop_variable(
                ctx, "valid", poly_arg_int(0), poly_arg_int(1), POLY_BOOL, 1, true
            );
            PolyUOp *accesses[7];
            for (int j = 0; j < count; j++) {
              PolyUOp *idx = poly_uop_const_int(ctx, start + j);
              if (masked_tail && j == count - 1)
                idx = poly_uop3(
                    ctx, POLY_OP_WHERE, idx->dtype, gate, idx,
                    poly_uop_const(ctx, poly_arg_invalid(), idx->dtype), poly_arg_none()
                );
              PolyUOp *address = poly_uop_index(ctx, buf, &idx, 1);
              accesses[j] = store ? poly_uop_store(ctx, address, poly_uop_const_float(ctx, j))
                                  : poly_uop_load(ctx, address);
            }
            PolyUOp *out = poly_memory_coalescing(
                ctx, poly_uop_sink(ctx, accesses, count),
                (PolyRendererCaps){.device = devices[device], .max_vec_width = 4}
            );
            int n = 0, widths[7] = {0};
            unsigned covered = 0;
            PolyUOp **nodes = out ? poly_uop_toposort_alloc(ctx, out, &n) : NULL;
            correct &= nodes != NULL;
            for (int j = 0; j < n; j++) {
              if (nodes[j]->op != (store ? POLY_OP_STORE : POLY_OP_LOAD)) continue;
              PolyUOp *address = nodes[j]->src[0], *idx = address->src[1];
              bool gated = idx->op == POLY_OP_WHERE;
              if (gated) {
                correct &= idx->src[0] == gate;
                idx = idx->src[1];
              }
              int offset = (int)idx->arg.i - start;
              int width = address->op == POLY_OP_SHRINK ? (int)address->src[2]->arg.i : 1;
              if (offset < 0 || offset + width > count) {
                correct = false;
                continue;
              }
              correct &= gated == (masked_tail && offset == count - 1);
              if (masked_tail && !gated) correct &= offset + width <= count - 1;
              unsigned bits = ((1u << width) - 1) << offset;
              correct &= !(covered & bits);
              covered |= bits;
              widths[offset] = width;
            }
            correct &= covered == (1u << count) - 1;
            for (int pos = 0; pos < count;) {
              int remaining = count - pos - (masked_tail && pos != count - 1);
              int expected = 4;
              while (expected > remaining || (device != 0 && (start + pos) % expected))
                expected /= 2;
              correct &= widths[pos] == expected;
              pos += expected;
            }
            poly_uop_toposort_free(nodes);
            poly_ctx_destroy(ctx);
          }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, bundle_gpudims_uncapped_four_axes) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[4];
  for (int i = 0; i < 4; i++)
    ranges[i] = poly_uop_range(ctx, 2, i, POLY_AXIS_GLOBAL);
  PolyUOp *out = poly_add_gpudims(ctx, poly_test_kernel_sink(ctx, ranges, 4, "four_axes"));
  int n = 0, specials = 0, remaining = 0;
  PolyUOp **topo = out ? poly_uop_toposort(ctx, out, &n) : NULL;
  for (int i = 0; i < n; i++) {
    specials += topo[i]->op == POLY_OP_SPECIAL;
    remaining += topo[i]->op == POLY_OP_RANGE;
  }
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(specials, 4);
  ASSERT_INT_EQ(remaining, 0);
  PASS();
}

TEST(codegen, bundle_gpudims_gates_unchanged_store) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *idx = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop_store(
      ctx, poly_uop_index(ctx, buf, &idx, 1), poly_uop_const(ctx, poly_arg_float(3), POLY_FLOAT32)
  );
  PolyUOp *local = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOCAL);
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, local, poly_arg_none());
  PolyUOp *out = poly_add_gpudims(ctx, poly_test_kernel_sink(ctx, &end, 1, "independent_store"));
  PolyUOp *coord = out->src[0]->src[0]->src[0]->src[1];
  bool gated = coord->op == POLY_OP_WHERE && coord->src[2]->arg.kind == POLY_ARG_INVALID;
  int n = 0, remaining = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
  for (int i = 0; i < n; i++)
    remaining += topo[i]->op == POLY_OP_RANGE;
  gated &= coord->src[0] ==
           poly_uop_eq(ctx, out->src[0]->src[1], poly_uop_const_like_int(ctx, local, 0));
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(gated);
  ASSERT_INT_EQ(remaining, 0);
  PASS();
}

TEST(codegen, bundle_gpudims_no_locals_contract) {
  PolyCtx *ctx = poly_ctx_new();
  PolyKernelInfo info = {.name = "no_locals", .dont_use_locals = true};
  PolyUOp *global = poly_uop_range(ctx, 4, 0, POLY_AXIS_GLOBAL);
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, &global, 1, poly_arg_kernel_info(&info));
  PolyUOp *out = poly_add_gpudims(ctx, sink);
  bool named =
      out && out->src[0]->op == POLY_OP_SPECIAL && strcmp(out->src[0]->arg.str, "idx0") == 0;
  PolyUOp *local = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOCAL);
  sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, &local, 1, poly_arg_kernel_info(&info));
  bool rejected = poly_add_gpudims(ctx, sink) == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(named);
  ASSERT_TRUE(rejected);
  PASS();
}

#ifndef __EMSCRIPTEN__
static PolyUOp *beam_action_sink(PolyCtx *ctx, PolyAxisType type, int n) {
  PolyUOp *r = poly_uop_range(ctx, n, 0, type);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, n, 0);
  PolyUOp *value = poly_uop_cast(ctx, r, POLY_FLOAT32);
  PolyUOp *index = r;
  if (type == POLY_AXIS_REDUCE) {
    PolyUOp *src[] = {value, r};
    value = poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, src, 2, poly_arg_reduce(POLY_OP_ADD, 0));
    index = poly_uop_const_int(ctx, 0);
  }
  PolyUOp *ptr = poly_uop_index(ctx, out, &index, 1);
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, ptr, value, poly_arg_none());
  if (type != POLY_AXIS_REDUCE)
    store = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, r, poly_arg_none());
  return poly_test_kernel_sink(ctx, &store, 1, "test");
}

TEST(codegen, beam_compile_timeout_reaps_compiler) {
  char path[] = "temp/beam-timeout-compiler.XXXXXX";
  int fd = mkstemp(path);
  ASSERT_TRUE(fd >= 0);
  FILE *script = fdopen(fd, "w");
  ASSERT_NOT_NULL(script);
  fputs("#!/bin/sh\nsleep 2\nexit 1\n", script);
  fclose(script);
  chmod(path, 0700);
  const char *cc = getenv("CC"), *timeout = getenv("BEAM_TIMEOUT_SEC"),
             *strict = getenv("BEAM_STRICT_MODE");
  char *old_cc = cc ? strdup(cc) : NULL, *old_timeout = timeout ? strdup(timeout) : NULL;
  char *old_strict = strict ? strdup(strict) : NULL;
  setenv("CC", path, 1);
  setenv("BEAM_TIMEOUT_SEC", "1", 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 8);
  int n_args = 0;
  double start = poly_now_ms();
  double result = poly_test_beam_compile_and_time(
      ctx, sink, (PolyRewriteOpts){.caps = poly_c_renderer_caps(), .device = POLY_DEVICE_CPU}, 1,
      &n_args
  );
  double elapsed = poly_now_ms() - start;
  setenv("BEAM_STRICT_MODE", "1", 1);
  start = poly_now_ms();
  PolyUOp *strict_result = poly_full_rewrite_to_sink_ex(
      ctx, sink,
      (PolyRewriteOpts
      ){.optimize = true,
        .beam_width = 1,
        .caps = poly_c_renderer_caps(),
        .device = POLY_DEVICE_CPU}
  );
  double strict_elapsed = poly_now_ms() - start;
  bool restored = poly_compile_deadline_ms == 0;
  poly_ctx_destroy(ctx);
  if (old_cc)
    setenv("CC", old_cc, 1);
  else
    unsetenv("CC");
  if (old_timeout)
    setenv("BEAM_TIMEOUT_SEC", old_timeout, 1);
  else
    unsetenv("BEAM_TIMEOUT_SEC");
  free(old_cc);
  free(old_timeout);
  if (old_strict)
    setenv("BEAM_STRICT_MODE", old_strict, 1);
  else
    unsetenv("BEAM_STRICT_MODE");
  free(old_strict);
  remove(path);
  ASSERT_TRUE(!isfinite(result));
  ASSERT_TRUE(elapsed < 1800);
  ASSERT_TRUE(!strict_result && strict_elapsed < 1800 && restored);
  PASS();
}

TEST(codegen, beam_compile_deadline_cancels_rewrites_without_poisoning_context) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *value = poly_uop_const_int(ctx, 7);
  poly_compile_deadline_ms = poly_now_ms() - 1;
  bool rejected = !poly_graph_rewrite(ctx, value, poly_symbolic()) &&
                  !poly_graph_walk_rewrite(ctx, value, poly_symbolic(), NULL, NULL, true);
  poly_compile_deadline_ms = 0;
  bool recovered = poly_graph_rewrite(ctx, value, poly_symbolic()) == value &&
                   poly_graph_walk_rewrite(ctx, value, poly_symbolic(), NULL, NULL, true) == value;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected && recovered);
  PASS();
}

TEST(codegen, beam_strict_compile_failure_differs_from_budget_rejection) {
  const char *names[] = {"CC", "BEAM_STRICT_MODE", "BEAM_UOPS_MAX", "CACHELEVEL"};
  char *old[4];
  for (int i = 0; i < 4; i++)
    old[i] = getenv(names[i]) ? strdup(getenv(names[i])) : NULL;
  setenv("CC", "false", 1);
  setenv("CACHELEVEL", "0", 1);
  setenv("BEAM_UOPS_MAX", "3000", 1);
  setenv("BEAM_STRICT_MODE", "0", 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  PolyRewriteOpts opts = {
      .optimize = true, .beam_width = 1, .device = POLY_DEVICE_CPU, .caps = poly_c_renderer_caps()};
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "beam-test");
  bool ordinary = poly_full_rewrite_to_sink_ex(ctx, sink, opts) != NULL;
  ordinary &= !scope.has_error;
  poly_error_end(ctx, &scope, 0);
  setenv("BEAM_STRICT_MODE", "1", 1);
  poly_error_begin(ctx, &scope, "beam-test");
  bool strict = poly_full_rewrite_to_sink_ex(ctx, sink, opts) == NULL;
  strict &= scope.has_error && strcmp(scope.diagnostic.code, "COMPILER_FAILED") == 0;
  poly_error_end(ctx, &scope, -1);
  setenv("BEAM_UOPS_MAX", "1", 1);
  bool strict_before_budget = poly_full_rewrite_to_sink_ex(ctx, sink, opts) == NULL;
  PolyDiagnostic error;
  strict_before_budget &= poly_ctx_error_copy(ctx, &error, sizeof(error)) == 1 &&
                          !strcmp(error.code, "COMPILER_FAILED") &&
                          !strcmp(error.phase, "compile.cpu");
  if (old[0])
    setenv("CC", old[0], 1);
  else
    unsetenv("CC");
  bool budget = poly_full_rewrite_to_sink_ex(ctx, sink, opts) != NULL;
  budget &= poly_ctx_error_copy(ctx, &error, sizeof(error)) == 0;
  poly_ctx_destroy(ctx);
  for (int i = 0; i < 4; i++) {
    if (old[i])
      setenv(names[i], old[i], 1);
    else
      unsetenv(names[i]);
    free(old[i]);
  }
  ASSERT_TRUE(ordinary && strict && strict_before_budget && budget);
  PASS();
}

TEST(codegen, beam_actions_match_pinned_catalogue) {
  PolyOpt actions[256];
  int count = poly_test_beam_actions(actions, 256);
  int expected =
      193 + (poly_getenv_flag("BEAM_PADTO") ? 7 : 0) + (poly_getenv_flag("NOLOCALS") ? 1 : 0);
  ASSERT_INT_EQ(count, expected);
  ASSERT_INT_EQ(actions[0].op, POLY_OPT_UPCAST);
  ASSERT_INT_EQ(actions[0].arg, 0);
  ASSERT_INT_EQ(actions[8].arg, 2);
  ASSERT_INT_EQ(actions[48].op, POLY_OPT_UNROLL);
  ASSERT_INT_EQ(actions[63].op, POLY_OPT_LOCAL);
  PASS();
}

static bool scheduler_large_opt(int n_ranges, int n_buffers) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[65], *ends[65];
  for (int i = 0; i < n_ranges; i++)
    ranges[i] = poly_uop_range(ctx, 8, i, POLY_AXIS_GLOBAL);
  int n_ends = n_ranges > n_buffers ? n_ranges : n_buffers;
  for (int i = 0; i < n_ends; i++) {
    PolyUOp *r = ranges[i % n_ranges];
    PolyUOp *buf = poly_test_program_param(ctx, POLY_FLOAT32, 8, i % n_buffers);
    PolyUOp *ptr = poly_uop_index(ctx, buf, &r, 1);
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, ptr, poly_uop_cast(ctx, r, POLY_FLOAT32), poly_arg_none()
    );
    ends[i] = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, r, poly_arg_none());
  }
  PolyUOp *sink = poly_test_kernel_sink(ctx, ends, n_ends, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST,
      .has_axis = true,
      .axis = n_ranges - 1,
      .arg_kind = POLY_OPT_ARG_INT,
      .arg = 4};
  PolyUOp *out = poly_test_apply_opt(ctx, sink, (PolyRendererCaps){.device = "CPU"}, opt);
  PolyUOp *r = ranges[n_ranges - 1];
  PolyUOp *remaining = poly_uop1(ctx, POLY_OP_RANGE, r->dtype, poly_uop_const_int(ctx, 2), r->arg);
  PolyUOp *up = poly_uop_range(ctx, 4, n_ranges, POLY_AXIS_UPCAST);
  PolyUOp *replacement = poly_uop2(
      ctx, POLY_OP_ADD, r->dtype,
      poly_uop2(ctx, POLY_OP_MUL, r->dtype, remaining, poly_uop_const_int(ctx, 4), poly_arg_none()),
      up, poly_arg_none()
  );
  PolyUOp *expected = poly_uop_substitute(ctx, sink, &r, &replacement, 1);
  bool ok = out && out->n_src == expected->n_src;
  for (int i = 0; ok && i < out->n_src; i++)
    ok &= out->src[i] == expected->src[i];
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(codegen, scheduler_splits_beyond_64_ranges) {
  ASSERT_TRUE(scheduler_large_opt(65, 1));
  PASS();
}

TEST(codegen, scheduler_splits_with_33_buffers) {
  ASSERT_TRUE(scheduler_large_opt(1, 33));
  PASS();
}

TEST(codegen, scheduler_snapshot_allocation_failure_preserves_parent) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 8);
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  bool ok = poly_test_scheduler_copy_rollback(ctx, sink, opt);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_reachability_crosses_word_boundary) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[65];
  for (int i = 0; i < 65; i++)
    ranges[i] = poly_uop_range(ctx, 8, i, POLY_AXIS_GLOBAL);
  PolyUOp *coord = poly_uop_alu2(ctx, POLY_OP_ADD, ranges[0], ranges[64]);
  PolyUOp *buffer = poly_test_program_param(ctx, POLY_FLOAT32, 16, 0);
  PolyUOp *index = poly_uop_index(ctx, buffer, &coord, 1);
  PolyUOp *src[66];
  memcpy(src, ranges, sizeof(ranges));
  src[65] = index;
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 66, "test");
  bool ok = poly_test_scheduler_reaches(ctx, sink, index, ranges[0]) &&
            poly_test_scheduler_reaches(ctx, sink, index, ranges[64]) &&
            !poly_test_scheduler_reaches(ctx, sink, index, ranges[1]);
  /* backward_slice excludes the root itself, even when that root is RANGE. */
  PolyUOp *direct = poly_uop_index(ctx, buffer, &ranges[64], 1);
  src[65] = direct;
  sink = poly_test_kernel_sink(ctx, src, 66, "test");
  ok &= !poly_test_scheduler_reaches(ctx, sink, direct, ranges[64]);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_includes_buffer_backed_indexes) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 8, 0, POLY_AXIS_GLOBAL);
  PolyUOp *coord = poly_uop_alu2(ctx, POLY_OP_MUL, r, poly_uop_const_int(ctx, 2));
  PolyUOp *buffer = poly_uop_buffer_f32(ctx, 16);
  PolyUOp *index = poly_uop_index(ctx, buffer, &coord, 1);
  PolyUOp *sink = poly_test_kernel_sink(ctx, &index, 1, "test");
  bool ok = poly_test_scheduler_reaches(ctx, sink, index, r);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_heuristic_records_applied_options) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 64);
  PolyUOp *out = poly_apply_opts_heuristic_ex(
      ctx, sink, (PolyRendererCaps){.device = "CPU", .max_vec_width = 4}
  );
  const PolyKernelInfo *info =
      out && out->arg.kind == POLY_ARG_KERNEL_INFO ? out->arg.kernel_info : NULL;
  bool ok = info && info->n_applied_opts == 1 && info->applied_opts[0].op == POLY_OPT_UPCAST &&
            info->applied_opts[0].arg == 4;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

static PolyUOp *policy_const(PolyCtx *ctx, int64_t value) {
  return poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(value));
}

static PolyUOp *policy_range(PolyCtx *ctx, int size, int axis, PolyAxisType type) {
  return poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, policy_const(ctx, size), poly_arg_range(axis, type)
  );
}

static bool policy_matches(
    PolyCtx *ctx,
    PolyUOp *sink,
    PolyRendererCaps caps,
    const PolyOpt *opts,
    int n
) {
  PolyUOp *expected = sink;
  for (int i = 0; expected && i < n; i++)
    expected = poly_test_apply_opt(ctx, expected, caps, opts[i]);
  return expected && poly_apply_opts_heuristic_ex(ctx, sink, caps) == expected;
}

TEST(codegen, scheduler_policy_masked_upcast_history) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = policy_range(ctx, 3, 0, POLY_AXIS_GLOBAL);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 3, 0);
  PolyUOp *cond =
      poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, r, policy_const(ctx, 2), poly_arg_none());
  PolyUOp *value =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, cond, r, policy_const(ctx, 0), poly_arg_none());
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &r, 1),
      poly_uop_cast(ctx, value, POLY_FLOAT32), poly_arg_none()
  );
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, r, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 0};
  bool ok = policy_matches(ctx, sink, (PolyRendererCaps){.device = "CPU"}, &opt, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

static PolyUOp *policy_math_chain(
    PolyCtx *ctx,
    int n,
    PolyDType dtype,
    PolyOps op,
    int steps,
    bool broadcast,
    int gate
) {
  PolyUOp *r = policy_range(ctx, n, 0, POLY_AXIS_WEAK);
  PolyUOp *idx = broadcast ? policy_const(ctx, 0) : r;
  PolyUOp *x = poly_uop_index(ctx, poly_test_program_param(ctx, dtype, n, 1), &idx, 1);
  PolyUOp *scale = poly_uop_const_typed(ctx, dtype, .25);
  for (int i = 0; i < steps; i++)
    x = poly_uop_alu1(ctx, op, poly_uop_alu2(ctx, POLY_OP_MUL, x, scale));
  if (gate) {
    PolyUOp *cond = gate < 0 ? poly_uop_alu2(ctx, POLY_OP_CMPLT, x, scale)
                             : poly_uop_alu2(ctx, POLY_OP_CMPLT, r, policy_const(ctx, gate));
    x = poly_uop_alu3(ctx, POLY_OP_WHERE, cond, x, scale);
  }
  PolyUOp *dst = poly_uop_index(ctx, poly_test_program_param(ctx, dtype, n, 0), &r, 1);
  PolyUOp *end = poly_uop_end(ctx, poly_uop_store(ctx, dst, x), &r, 1);
  return poly_test_kernel_sink(ctx, &end, 1, "test");
}

TEST(codegen, scalar_divide_preserves_packed_float_work) {
  PolyCtx *ctx = poly_ctx_new();
  PolyRendererCaps caps = poly_c_renderer_caps();
  caps.has_simd_float = caps.has_simd_int = true;
  PolyOpt four = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  PolyUOp *r = policy_range(ctx, 65536, 0, POLY_AXIS_WEAK);
  PolyUOp *buf[4];
  for (int i = 0; i < 4; i++)
    buf[i] = poly_uop_index(
        ctx, poly_test_program_param(ctx, i < 2 ? POLY_FLOAT32 : POLY_INT64, 65536, i), &r, 1
    );
  PolyUOp *f = buf[1];
  for (int i = 0; i < 40; i++)
    f = poly_uop_add(ctx, poly_uop_mul(ctx, f, buf[1]), buf[1]);
  PolyUOp *rem = poly_uop_alu2(ctx, POLY_OP_FLOORMOD, buf[2], buf[3]);
  PolyUOp *store =
      poly_uop_store(ctx, buf[0], poly_uop_add(ctx, f, poly_uop_cast(ctx, rem, POLY_FLOAT32)));
  PolyUOp *end = poly_uop_end(ctx, store, &r, 1);
  bool ok = policy_matches(ctx, poly_test_kernel_sink(ctx, &end, 1, "test"), caps, &four, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_cpu_math_expansion) {
  PolyCtx *ctx = poly_ctx_new();
  PolyRendererCaps caps = poly_c_renderer_caps();
  PolyOpt four = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  PolyOpt masked = four;
  masked.arg = 0;
  PolyUOp *large = policy_math_chain(ctx, 16, POLY_FLOAT32, POLY_OP_EXP2, 350, false, 0);
  bool ok = policy_matches(ctx, large, caps, NULL, 0);
  /* The 310-step FP32 chain fits in 64,547 CPU instructions. Keep its four lanes. */
  PolyUOp *fits = policy_math_chain(ctx, 16, POLY_FLOAT32, POLY_OP_EXP2, 310, false, 0);
  ok &= policy_matches(ctx, fits, caps, &four, 1);
  ok &= policy_matches(
      ctx, policy_math_chain(ctx, 4096, POLY_FLOAT32, POLY_OP_EXP2, 350, false, 0), caps, NULL, 0
  );
  ok &= policy_matches(
      ctx, policy_math_chain(ctx, 16, POLY_FLOAT64, POLY_OP_LOG2, 300, false, 4), caps, NULL, 0
  );
  ok &= policy_matches(
      ctx, policy_math_chain(ctx, 16, POLY_FLOAT64, POLY_OP_SIN, 38, false, 0), caps, NULL, 0
  );
  ok &= policy_matches(
      ctx, policy_math_chain(ctx, 4, POLY_FLOAT32, POLY_OP_EXP2, 350, false, -1), caps, NULL, 0
  );
  /* Full expansion folds the last three lanes of r < 1. A uniform chain is shared. */
  ok &= policy_matches(
      ctx, policy_math_chain(ctx, 4, POLY_FLOAT32, POLY_OP_EXP2, 350, false, 1), caps, &masked, 1
  );
  ok &= policy_matches(
      ctx, policy_math_chain(ctx, 16, POLY_FLOAT32, POLY_OP_EXP2, 350, true, 0), caps, &four, 1
  );
  PolyKernelInfo info = {.name = "test", .beam = 1};
  PolyUOp *beam =
      poly_uop(ctx, POLY_OP_SINK, POLY_VOID, large->src, large->n_src, poly_arg_kernel_info(&info));
  ok &= policy_matches(ctx, beam, caps, &four, 1);
  PolyRendererCaps packed = caps;
  packed.has_simd_float = packed.has_simd_int = true;
  ok &= policy_matches(ctx, large, packed, &four, 1);
  caps.device = "CUDA";
  ok &= policy_matches(ctx, large, caps, &four, 1);
  caps.device = "CPU";
  caps.has_exp2 = true;
  int saved = poly_get_transcendental();
  poly_set_transcendental(1);
  ok &= policy_matches(ctx, large, caps, &four, 1);
  poly_set_transcendental(2);
  ok &= policy_matches(ctx, large, caps, NULL, 0);
  poly_set_transcendental(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

static PolyUOp *policy_batch_matmul(PolyCtx *ctx, int maximum, bool symbolic) {
  PolyUOp *size =
      symbolic ? poly_uop_variable(
                     ctx, "batch", poly_arg_int(1), poly_arg_int(maximum), POLY_WEAKINT, 1, false
                 )
               : policy_const(ctx, maximum);
  PolyUOp *m =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, size, poly_arg_range(0, POLY_AXIS_GLOBAL));
  PolyUOp *n = policy_range(ctx, 256, 1, POLY_AXIS_GLOBAL);
  PolyUOp *r = policy_range(ctx, 256, 2, POLY_AXIS_REDUCE);
  PolyUOp *a = poly_test_program_param(ctx, POLY_FLOAT32, maximum * 256, 0);
  PolyUOp *b = poly_test_program_param(ctx, POLY_FLOAT32, 256 * 256, 1);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, maximum * 256, 2);
  PolyUOp *row = poly_uop_alu2(ctx, POLY_OP_MUL, m, policy_const(ctx, 256));
  PolyUOp *ai = poly_uop_alu2(ctx, POLY_OP_ADD, row, r);
  PolyUOp *bi = poly_uop_alu2(
      ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, r, policy_const(ctx, 256)), n
  );
  PolyUOp *oi = poly_uop_alu2(ctx, POLY_OP_ADD, row, n);
  PolyUOp *mul = poly_uop_alu2(
      ctx, POLY_OP_MUL, poly_uop_index(ctx, a, &ai, 1), poly_uop_index(ctx, b, &bi, 1)
  );
  PolyUOp *sum =
      poly_uop2(ctx, POLY_OP_REDUCE, POLY_FLOAT32, mul, r, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &oi, 1), sum, poly_arg_none()
  );
  PolyUOp *end =
      poly_uop(ctx, POLY_OP_END, POLY_VOID, (PolyUOp *[]){store, m, n}, 3, poly_arg_none());
  return poly_test_kernel_sink(ctx, &end, 1, "bounded_batch");
}

TEST(codegen, scheduler_cpu_bounded_batch_upcasts_only_static_axes) {
  PolyCtx *ctx = poly_ctx_new();
  PolyOpt opts[] = {
      {.op = POLY_OPT_UPCAST, .has_axis = true, .axis = 1, .arg_kind = POLY_OPT_ARG_INT, .arg = 4},
      {.op = POLY_OPT_UNROLL, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4}};
  PolyRendererCaps cpu = {.device = "CPU"};
  PolyUOp *symbolic = policy_batch_matmul(ctx, 221, true);
  ASSERT_TRUE(policy_matches(ctx, symbolic, cpu, opts, 2));
  ASSERT_TRUE(policy_matches(ctx, policy_batch_matmul(ctx, 221, false), cpu, opts, 2));
  /* Non-CPU and small bounds retain the pinned unroll-only policy. */
  ASSERT_TRUE(policy_matches(ctx, symbolic, (PolyRendererCaps){.device = "NULL"}, opts + 1, 1));
  ASSERT_TRUE(policy_matches(ctx, policy_batch_matmul(ctx, 2, true), cpu, opts + 1, 1));
  /* Fixed-shape optimized ASTs are identical, not merely numerically close. */
  for (int maximum = 1; maximum <= 256; maximum++) {
    PolyUOp *sink = policy_batch_matmul(ctx, maximum, false);
    ASSERT_PTR_EQ(
        poly_apply_opts_heuristic_ex(ctx, sink, cpu),
        poly_apply_opts_heuristic_ex(ctx, sink, (PolyRendererCaps){.device = "NULL"})
    );
    PolyRendererCaps threaded = {.device = "CPU", .has_threads = true, .global_max = {16}};
    PolyUOp *actual = poly_apply_opts_heuristic_ex(ctx, sink, threaded);
    threaded.device = "WASM";
    ASSERT_PTR_EQ(actual, poly_apply_opts_heuristic_ex(ctx, sink, threaded));
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, scheduler_policy_fallback_ignores_vector_cap) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 64);
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  bool ok =
      policy_matches(ctx, sink, (PolyRendererCaps){.device = "CPU", .max_vec_width = 8}, &opt, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

static bool policy_thread_case(int lower, bool symbolic, bool legacy_cap) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *g = policy_range(ctx, 1 << 18, 0, POLY_AXIS_WEAK);
  PolyUOp *value = poly_uop_cast(ctx, g, POLY_FLOAT32);
  if (symbolic) {
    PolyUOp *n =
        poly_uop_variable(ctx, "n", poly_arg_int(lower), poly_arg_int(4), POLY_WEAKINT, 1, false);
    PolyUOp *r =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, n, poly_arg_range(1, POLY_AXIS_REDUCE));
    value = poly_uop2(
        ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_cast(ctx, r, POLY_FLOAT32), r,
        poly_arg_reduce(POLY_OP_ADD, 0)
    );
  }
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 1 << 18, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &g, 1), value, poly_arg_none()
  );
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, g, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyOpt opts[] = {
      {.op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4},
      {.op = POLY_OPT_THREAD, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 2}};
  PolyRendererCaps caps = {
      .device = "CPU",
      .has_threads = true,
      .global_max = {2, 0, 0},
      .max_threads = legacy_cap ? 2 : 0};
  bool ok = policy_matches(ctx, sink, caps, opts, 2);
  caps.device = "WASM";
  ok &= policy_matches(ctx, sink, caps, opts, symbolic && !lower ? 1 : 2);
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(codegen, scheduler_policy_threads_use_global_max) {
  ASSERT_TRUE(policy_thread_case(0, false, false));
  PASS();
}

TEST(codegen, scheduler_policy_threads_prove_symbolic_work) {
  ASSERT_TRUE(policy_thread_case(2, true, true));
  ASSERT_TRUE(policy_thread_case(0, true, true));
  PASS();
}

static bool policy_stride_case(bool big) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = policy_range(ctx, 32, 0, POLY_AXIS_WEAK);
  PolyUOp *y = policy_range(ctx, 32, 1, POLY_AXIS_WEAK);
  PolyUOp *idx = NULL;
  const char *coeffs[] = {"1180591620717411303424", "-1180591620717411303421"};
  for (int i = 0; i < (big ? 2 : 4); i++) {
    PolyUOp *coefficient;
    if (big) {
      PolyInt v = {0};
      if (!poly_int_from_decimal(&v, coeffs[i])) {
        poly_ctx_destroy(ctx);
        return false;
      }
      coefficient = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_int_as_arg(&v));
      poly_int_free(&v);
    } else
      coefficient = policy_const(ctx, i < 2 ? INT64_MAX : -INT64_MAX);
    PolyUOp *term = poly_uop2(ctx, POLY_OP_MUL, POLY_WEAKINT, x, coefficient, poly_arg_none());
    idx = idx ? poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, idx, term, poly_arg_none()) : term;
  }
  /* Large intermediates cancel: the actual index is y or 3*x+y (<128). */
  idx = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, idx, y, poly_arg_none());
  PolyUOp *buf = poly_test_program_param(ctx, POLY_FLOAT32, 128, 0);
  PolyUOp *scalar = poly_test_program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *zero = policy_const(ctx, 0);
  PolyUOp *src[] = {poly_uop_index(ctx, buf, &idx, 1), poly_uop_index(ctx, scalar, &zero, 1)};
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 2, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST,
      .has_axis = true,
      .axis = big ? 1 : 0,
      .arg_kind = POLY_OPT_ARG_INT,
      .arg = 4};
  bool ok = policy_matches(ctx, sink, (PolyRendererCaps){.device = "CPU"}, &opt, 1);
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(codegen, scheduler_policy_stride_score_overflow) {
  ASSERT_TRUE(policy_stride_case(false));
  PASS();
}

TEST(codegen, scheduler_policy_stride_score_bigint) {
  ASSERT_TRUE(policy_stride_case(true));
  PASS();
}

TEST(codegen, scheduler_policy_upcast_product_exceeds_host_integer) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *src[17];
  for (int i = 0; i < 16; i++)
    src[i] = policy_range(ctx, 16, i, POLY_AXIS_UPCAST);
  PolyUOp *r = policy_range(ctx, 2, 16, POLY_AXIS_REDUCE);
  src[16] = poly_uop2(
      ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_cast(ctx, r, POLY_FLOAT32), r,
      poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 17, "test");
  bool unchanged = policy_matches(ctx, sink, (PolyRendererCaps){.device = "CPU"}, NULL, 0);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(unchanged);
  PASS();
}

TEST(codegen, scheduler_policy_dsp_uses_single_wide_upcast) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = policy_range(ctx, 128, 0, POLY_AXIS_WEAK);
  PolyUOp *y = policy_range(ctx, 32, 1, POLY_AXIS_WEAK);
  PolyUOp *idx =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, x, policy_const(ctx, 32)), y);
  PolyUOp *zero = policy_const(ctx, 0);
  PolyUOp *a = poly_test_program_param(ctx, POLY_FLOAT32, 4096, 0);
  PolyUOp *b = poly_test_program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *src[] = {poly_uop_index(ctx, a, &idx, 1), poly_uop_index(ctx, b, &zero, 1)};
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 2, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 128};
  bool ok = policy_matches(ctx, sink, (PolyRendererCaps){.device = "DSP"}, &opt, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_symbolic_upcast_thresholds) {
  int64_t bounds[][2] = {{64, 128}, {1, 2}, {1, 128}};
  for (int i = 0; i < 3; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *size = poly_uop_variable(
        ctx, "up", poly_arg_int(bounds[i][0]), poly_arg_int(bounds[i][1]), POLY_WEAKINT, 1, false
    );
    PolyUOp *u =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, size, poly_arg_range(0, POLY_AXIS_UPCAST));
    PolyUOp *r = policy_range(ctx, 8, 1, POLY_AXIS_REDUCE);
    PolyUOp *sources[] = {
        u, poly_uop2(
               ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_cast(ctx, r, POLY_FLOAT32), r,
               poly_arg_reduce(POLY_OP_ADD, 0)
           )};
    PolyUOp *sink = poly_test_kernel_sink(ctx, sources, 2, "test");
    PolyUOp *expected = i == 2 ? NULL : sink;
    if (i == 1)
      expected = poly_test_apply_opt(
          ctx, sink, (PolyRendererCaps){.device = "CPU"},
          (PolyOpt
          ){.op = POLY_OPT_UNROLL,
            .has_axis = true,
            .axis = 0,
            .arg_kind = POLY_OPT_ARG_INT,
            .arg = 0}
      );
    PolyUOp *actual = poly_apply_opts_heuristic_ex(ctx, sink, (PolyRendererCaps){.device = "CPU"});
    bool same = actual == expected && (i != 1 || expected);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(same);
  }
  PASS();
}

TEST(codegen, scheduler_matvec_requires_integer_output_shape) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop_alu2(
      ctx, POLY_OP_MUL, policy_const(ctx, 16),
      poly_uop_variable(ctx, "matvec", poly_arg_int(2), poly_arg_int(4), POLY_WEAKINT, 1, false)
  );
  PolyUOp *g =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_GLOBAL));
  PolyUOp *r = policy_range(ctx, 8, 1, POLY_AXIS_REDUCE);
  PolyUOp *index =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, g, policy_const(ctx, 8)), r);
  PolyUOp *a = poly_test_program_param(ctx, POLY_FLOAT32, 8, 0);
  PolyUOp *b = poly_test_program_param(ctx, POLY_FLOAT32, 512, 1);
  PolyUOp *p = poly_test_program_param(ctx, POLY_FLOAT32, 64, 2);
  PolyUOp *mul = poly_uop_alu2(
      ctx, POLY_OP_MUL, poly_uop_index(ctx, a, &r, 1), poly_uop_index(ctx, b, &index, 1)
  );
  PolyUOp *red =
      poly_uop2(ctx, POLY_OP_REDUCE, POLY_FLOAT32, mul, r, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *store =
      poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, p, &g, 1), red, poly_arg_none());
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, g, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UNROLL, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 0};
  bool same = policy_matches(
      ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true, .shared_max = 32768}, &opt,
      1
  );
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, scheduler_beam_proves_symbolic_budgets) {
  PolyAxisType types[] = {POLY_AXIS_UPCAST, POLY_AXIS_LOCAL};
  int bounds[][3][2] = {{{2, 4}, {128, 256}, {1, 128}}, {{2, 4}, {2048, 4096}, {1, 2048}}};
  for (int type = 0; type < 2; type++) {
    for (int span = 0; span < 3; span++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *g = policy_range(ctx, 8, 0, POLY_AXIS_GLOBAL);
      PolyUOp *n = poly_uop_variable(
          ctx, "budget", poly_arg_int(bounds[type][span][0]), poly_arg_int(bounds[type][span][1]),
          POLY_WEAKINT, 1, false
      );
      PolyUOp *u = poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, n, poly_arg_range(1, types[type]));
      PolyUOp *sources[] = {g, u};
      PolyUOp *sink = poly_test_kernel_sink(ctx, sources, 2, "test");
      PolyOpt opt = {
          .op = POLY_OPT_UPCAST,
          .has_axis = true,
          .axis = 0,
          .arg_kind = POLY_OPT_ARG_INT,
          .arg = 4};
      int result = poly_test_beam_kernel_action(
          ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true}, opt
      );
      poly_ctx_destroy(ctx);
      ASSERT_INT_EQ(result, span == 0 ? 1 : span == 1 ? 0 : -1);
    }
  }
  PASS();
}

TEST(codegen, scheduler_full_axis_uses_proved_symbolic_maximum) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "whole", poly_arg_int(0), poly_arg_int(16), POLY_WEAKINT, 16, false);
  PolyUOp *r = poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, n, poly_arg_range(0, POLY_AXIS_GLOBAL));
  PolyUOp *sink = poly_test_kernel_sink(ctx, &r, 1, "test");
  PolyRendererCaps caps = {.device = "CPU"};
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 16};
  PolyUOp *expected = poly_test_apply_opt(ctx, sink, caps, opt);
  opt.arg = 0;
  PolyUOp *actual = poly_test_apply_opt(ctx, sink, caps, opt);
  bool same = actual && expected && actual->src[0] == expected->src[0] &&
              actual->arg.kernel_info->applied_opts[0].arg == 0;
  /* Nonconstant full_shape is not equal to integer0: do not remove this
   * action as a duplicate before apply_opt proves the full-axis split. */
  same &= poly_test_beam_kernel_action(ctx, sink, caps, opt) == 1;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, scheduler_negative_relative_axes) {
  PolyOptOps ops[] = {POLY_OPT_UNROLL, POLY_OPT_GROUP, POLY_OPT_GROUPTOP};
  for (int i = 0; i < 3; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *r0 = policy_range(ctx, 8, 0, POLY_AXIS_REDUCE),
            *r1 = policy_range(ctx, 12, 1, POLY_AXIS_REDUCE);
    PolyUOp *sources[] = {
        poly_uop_cast(ctx, poly_uop_alu2(ctx, POLY_OP_ADD, r0, r1), POLY_FLOAT32), r0, r1};
    PolyUOp *red =
        poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, sources, 3, poly_arg_reduce(POLY_OP_ADD, 0));
    PolyUOp *sink = poly_test_kernel_sink(ctx, &red, 1, "test");
    PolyRendererCaps caps = {.device = "CUDA", .has_local = true, .shared_max = 32768};
    PolyOpt opt = {
        .op = ops[i], .has_axis = true, .axis = 1, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
    PolyUOp *expected = poly_test_apply_opt(ctx, sink, caps, opt);
    opt.axis = -1;
    PolyUOp *actual = poly_test_apply_opt(ctx, sink, caps, opt);
    bool same = actual && expected && actual->src[0] == expected->src[0] &&
                actual->arg.kernel_info->applied_opts[0].axis == -1;
    opt.axis = -3;
    same &= !poly_test_apply_opt(ctx, sink, caps, opt);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(same);
  }
  PASS();
}

TEST(codegen, scheduler_swap_negative_target) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sources[] = {
      policy_range(ctx, 8, 0, POLY_AXIS_GLOBAL), policy_range(ctx, 12, 1, POLY_AXIS_GLOBAL)};
  PolyUOp *sink = poly_test_kernel_sink(ctx, sources, 2, "test");
  PolyOpt opt = {
      .op = POLY_OPT_SWAP, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = -1};
  PolyUOp *actual = poly_test_apply_opt(ctx, sink, (PolyRendererCaps){.device = "CUDA"}, opt);
  bool same = actual && actual->src[0] == policy_range(ctx, 8, 1, POLY_AXIS_GLOBAL) &&
              actual->src[1] == policy_range(ctx, 12, 0, POLY_AXIS_GLOBAL);
  opt.arg = -3;
  same &= !poly_test_apply_opt(ctx, sink, (PolyRendererCaps){.device = "CUDA"}, opt);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, scheduler_zero_shared_budget_uses_renderer_default) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_REDUCE, 8);
  PolyOpt opt = {
      .op = POLY_OPT_GROUP, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  PolyUOp *actual = poly_test_apply_opt(
      ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true, .shared_max = 0}, opt
  );
  PolyUOp *expected = poly_test_apply_opt(
      ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true, .shared_max = 32768}, opt
  );
  bool same = actual && actual == expected;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, scheduler_symbolic_shared_memory_admission) {
  int limits[] = {128, 16, 48};
  for (int i = 0; i < 3; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *size =
        poly_uop_variable(ctx, "up", poly_arg_int(2), poly_arg_int(4), POLY_WEAKINT, 1, false);
    PolyUOp *u =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, size, poly_arg_range(0, POLY_AXIS_UPCAST));
    PolyUOp *r = policy_range(ctx, 8, 1, POLY_AXIS_REDUCE);
    PolyUOp *sources[] = {
        u, poly_uop2(
               ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_cast(ctx, r, POLY_FLOAT32), r,
               poly_arg_reduce(POLY_OP_ADD, 0)
           )};
    PolyUOp *sink = poly_test_kernel_sink(ctx, sources, 2, "test");
    PolyOpt opt = {
        .op = POLY_OPT_GROUP, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
    PolyUOp *actual = poly_test_apply_opt(
        ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true, .shared_max = limits[i]},
        opt
    );
    PolyUOp *part = policy_range(ctx, 2, 1, POLY_AXIS_REDUCE);
    PolyUOp *split = policy_range(ctx, 4, 2, POLY_AXIS_GROUP_REDUCE);
    PolyUOp *idx = poly_uop_alu2(
        ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, part, policy_const(ctx, 4)), split
    );
    PolyUOp *expected = poly_uop_substitute(ctx, sink, &r, &idx, 1);
    bool same = i ? actual == NULL
                  : actual && actual->n_src == expected->n_src &&
                        actual->src[0] == expected->src[0] && actual->src[1] == expected->src[1] &&
                        actual->arg.kernel_info->n_applied_opts == 1;
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(same);
  }
  PASS();
}

TEST(codegen, scheduler_symbolic_group_reduction) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *g = policy_range(ctx, 4, 0, POLY_AXIS_GLOBAL);
  PolyUOp *size = poly_uop_alu2(
      ctx, POLY_OP_MUL, policy_const(ctx, 16),
      poly_uop_variable(ctx, "rsize", poly_arg_int(2), poly_arg_int(4), POLY_WEAKINT, 1, false)
  );
  PolyUOp *r =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, size, poly_arg_range(1, POLY_AXIS_REDUCE));
  PolyUOp *p = poly_test_program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *value = poly_uop2(
      ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_cast(ctx, r, POLY_FLOAT32), r,
      poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, p, &g, 1), value, poly_arg_none()
  );
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, g, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyOpt opt = {
      .op = POLY_OPT_GROUPTOP,
      .has_axis = true,
      .axis = 0,
      .arg_kind = POLY_OPT_ARG_INT,
      .arg = 16};
  bool same =
      policy_matches(ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true}, &opt, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, scheduler_local_requires_literal_bound) {
  const int factors[][2] = {{2, 2}, {3, 16}};
  for (int i = 0; i < 2; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *g = poly_uop1(
        ctx, POLY_OP_RANGE, POLY_WEAKINT,
        poly_uop_alu2(
            ctx, POLY_OP_MUL, policy_const(ctx, factors[i][0]), policy_const(ctx, factors[i][1])
        ),
        poly_arg_range(0, POLY_AXIS_GLOBAL)
    );
    PolyUOp *u = policy_range(ctx, 4, 1, POLY_AXIS_UPCAST);
    PolyUOp *p = poly_test_program_param(ctx, POLY_FLOAT32, factors[i][0] * factors[i][1] * 4, 0);
    PolyUOp *idx = poly_uop_alu2(
        ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, g, policy_const(ctx, 4)), u
    );
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, p, &idx, 1),
        poly_uop_cast(ctx, g, POLY_FLOAT32), poly_arg_none()
    );
    PolyUOp *sources[] = {store, g, u};
    PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, sources, 3, poly_arg_none());
    PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
    bool same =
        policy_matches(ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true}, NULL, 0);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(same);
  }
  PASS();
}

TEST(codegen, scheduler_propagates_mandatory_heuristic_failure) {
  const char *value = getenv("NOLOCALS");
  char *saved = value ? strdup(value) : NULL;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *g = policy_range(ctx, 64, 0, POLY_AXIS_GLOBAL);
  PolyUOp *l = policy_range(ctx, 4, 1, POLY_AXIS_LOCAL);
  PolyUOp *u = policy_range(ctx, 4, 2, POLY_AXIS_UPCAST);
  PolyUOp *p = poly_test_program_param(ctx, POLY_FLOAT32, 1024, 0);
  PolyUOp *idx = poly_uop_alu2(
      ctx, POLY_OP_ADD,
      poly_uop_alu2(
          ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, g, policy_const(ctx, 16)),
          poly_uop_alu2(ctx, POLY_OP_MUL, l, policy_const(ctx, 4))
      ),
      u
  );
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, p, &idx, 1),
      poly_uop_cast(ctx, g, POLY_FLOAT32), poly_arg_none()
  );
  PolyUOp *sources[] = {store, g, l, u};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, sources, 4, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  setenv("NOLOCALS", "1", 1);
  PolyUOp *result = poly_apply_opts_heuristic_ex(
      ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true}
  );
  if (saved)
    setenv("NOLOCALS", saved, 1);
  else
    unsetenv("NOLOCALS");
  free(saved);
  bool rejected = result == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(codegen, scheduler_matvec_requires_symbolic_divisibility) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *g = policy_range(ctx, 16, 0, POLY_AXIS_GLOBAL);
  PolyUOp *size = poly_uop_alu2(
      ctx, POLY_OP_MUL, policy_const(ctx, 3),
      poly_uop_variable(ctx, "rsize", poly_arg_int(2), poly_arg_int(4), POLY_WEAKINT, 1, false)
  );
  PolyUOp *r =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, size, poly_arg_range(1, POLY_AXIS_REDUCE));
  PolyUOp *idx =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, g, policy_const(ctx, 12)), r);
  PolyUOp *a = poly_test_program_param(ctx, POLY_FLOAT32, 12, 0);
  PolyUOp *b = poly_test_program_param(ctx, POLY_FLOAT32, 192, 1);
  PolyUOp *p = poly_test_program_param(ctx, POLY_FLOAT32, 16, 2);
  PolyUOp *value = poly_uop2(
      ctx, POLY_OP_REDUCE, POLY_FLOAT32,
      poly_uop_alu2(
          ctx, POLY_OP_MUL, poly_uop_index(ctx, a, &r, 1), poly_uop_index(ctx, b, &idx, 1)
      ),
      r, poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, p, &g, 1), value, poly_arg_none()
  );
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, g, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyOpt opts[] = {
      {.op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4},
      {.op = POLY_OPT_LOCAL, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4}};
  bool same =
      policy_matches(ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true}, opts, 2);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, beam_debug_reports_search_and_candidates) {
  const char *names[] = {"BEAM_DEBUG", "CACHELEVEL", "DEBUG"};
  char *old[3];
  for (int i = 0; i < 3; i++)
    old[i] = getenv(names[i]) ? strdup(getenv(names[i])) : NULL;
  FILE *log = tmpfile();
  ASSERT_NOT_NULL(log);
  fflush(stderr);
  int saved = dup(STDERR_FILENO);
  ASSERT_TRUE(saved >= 0);
  ASSERT_TRUE(dup2(fileno(log), STDERR_FILENO) >= 0);
  setenv("BEAM_DEBUG", "2", 1);
  setenv("CACHELEVEL", "0", 1);
  setenv("DEBUG", "0", 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  PolyUOp *out = poly_full_rewrite_to_sink_ex(
      ctx, sink,
      (PolyRewriteOpts
      ){.optimize = true,
        .beam_width = 1,
        .device = POLY_DEVICE_INTERP,
        .caps = {.device = "PYTHON", .has_int64 = true}}
  );
  bool ok = out != NULL;
  poly_ctx_destroy(ctx);
  fflush(stderr);
  dup2(saved, STDERR_FILENO);
  close(saved);
  rewind(log);
  char line[4096];
  bool start = false, final = false, candidate = false;
  while (fgets(line, sizeof(line), log)) {
    start |= strstr(line, "BEAM_SEARCH:") != NULL;
    final |= strstr(line, "applied_opts=") != NULL;
    candidate |= strstr(line, "compile/") != NULL && strstr(line, "run") != NULL;
  }
  fclose(log);
  for (int i = 0; i < 3; i++) {
    if (old[i])
      setenv(names[i], old[i], 1);
    else
      unsetenv(names[i]);
    free(old[i]);
  }
  ASSERT_TRUE(ok && start && final && candidate);
  PASS();
}

TEST(codegen, scheduler_policy_image_upcasts_before_masked_occupancy) {
  char *old = getenv("IMAGE") ? strdup(getenv("IMAGE")) : NULL;
  setenv("IMAGE", "1", 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *g = policy_range(ctx, 3, 0, POLY_AXIS_GLOBAL);
  PolyUOp *r = policy_range(ctx, 8, 1, POLY_AXIS_GLOBAL);
  PolyUOp *idx =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, g, policy_const(ctx, 8)), r);
  PolyUOp *p = poly_test_program_param(ctx, POLY_FLOAT32, 24, 0);
  PolyUOp *value = poly_uop3(
      ctx, POLY_OP_WHERE, POLY_WEAKINT, poly_uop_alu2(ctx, POLY_OP_CMPLT, g, policy_const(ctx, 2)),
      r, policy_const(ctx, 0), poly_arg_none()
  );
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, p, &idx, 1),
      poly_uop_cast(ctx, value, POLY_FLOAT32), poly_arg_none()
  );
  PolyUOp *end =
      poly_uop(ctx, POLY_OP_END, POLY_VOID, (PolyUOp *[]){store, g, r}, 3, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 1, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  bool ok = policy_matches(
      ctx, sink, (PolyRendererCaps){.device = "NULL", .arch = "IMAGE_PITCH_ALIGNMENT=1"}, &opt, 1
  );
  poly_ctx_destroy(ctx);
  if (old)
    setenv("IMAGE", old, 1);
  else
    unsetenv("IMAGE");
  free(old);
  ASSERT_TRUE(ok);
  PASS();
}

static bool matvec_heuristic_matches_options(bool first_max, int prefix) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *g = poly_uop_range(ctx, 16, 0, POLY_AXIS_GLOBAL);
  PolyUOp *r = poly_uop_range(ctx, 8, 1, POLY_AXIS_REDUCE);
  PolyUOp *idx = r;
  if (prefix) {
    idx = poly_uop_const_int(ctx, 1);
    for (int i = 1; i < prefix; i++)
      idx =
          poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, idx, poly_uop_const_int(ctx, 1), poly_arg_none());
    idx = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, idx, r, poly_arg_none());
  }
  PolyUOp *a = poly_test_program_param(ctx, POLY_FLOAT32, 512, 0);
  PolyUOp *b = poly_test_program_param(ctx, POLY_FLOAT32, 512, 1);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 512, 2);
  PolyUOp *av = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, a, idx, poly_arg_none());
  PolyUOp *bi = poly_uop2(
      ctx, POLY_OP_ADD, POLY_INT32, idx,
      poly_uop2(ctx, POLY_OP_MUL, POLY_INT32, g, poly_uop_const_int(ctx, 8), poly_arg_none()),
      poly_arg_none()
  );
  PolyUOp *bv = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, b, bi, poly_arg_none());
  PolyUOp *mul = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, av, bv, poly_arg_none());
  PolyUOp *value =
      poly_uop2(ctx, POLY_OP_REDUCE, POLY_FLOAT32, mul, r, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &g, 1), value, poly_arg_none()
  );
  PolyUOp *ends[2];
  int n = 0;
  if (first_max) {
    PolyUOp *aux = poly_test_program_param(ctx, POLY_FLOAT32, 512, 3);
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *mx = poly_uop2(
        ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_cast(ctx, r, POLY_FLOAT32), r,
        poly_arg_reduce(POLY_OP_MAX, 0)
    );
    ends[n++] = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, aux, &zero, 1), mx, poly_arg_none()
    );
  }
  ends[n++] = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, g, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, ends, n, "matvec");
  PolyRendererCaps caps = {.device = "CUDA", .has_local = true, .shared_max = 49152};
  PolyOpt opts[] = {
      {.op = first_max ? POLY_OPT_UNROLL : POLY_OPT_GROUP,
       .has_axis = true,
       .axis = 0,
       .arg_kind = POLY_OPT_ARG_INT,
       .arg = first_max ? 0 : 8},
      {.op = POLY_OPT_LOCAL,
       .has_axis = true,
       .axis = 0,
       .arg_kind = POLY_OPT_ARG_INT,
       .arg = first_max ? 16 : 4},
      {.op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4}};
  PolyUOp *expected = sink;
  for (int i = 0; expected && i < (first_max ? 2 : 3); i++)
    expected = poly_test_apply_opt(ctx, expected, caps, opts[i]);
  PolyUOp *actual = poly_apply_opts_heuristic_ex(ctx, sink, caps);
  bool ok = expected && actual == expected;
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(codegen, scheduler_matvec_uses_first_reduction) {
  ASSERT_TRUE(matvec_heuristic_matches_options(false, 0));
  ASSERT_TRUE(matvec_heuristic_matches_options(true, 0));
  PASS();
}

TEST(codegen, scheduler_matvec_visits_all_addends) {
  ASSERT_TRUE(matvec_heuristic_matches_options(false, 256));
  PASS();
}

static bool webgpu_matvec_policy_matches_dtype(
    int k,
    int n,
    const char *device,
    bool extra_global,
    int block,
    int threads,
    int rows,
    PolyDType dtype
) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *g = poly_uop_range(ctx, n, extra_global ? 1 : 0, POLY_AXIS_GLOBAL);
  PolyUOp *r = poly_uop_range(ctx, k, 2, POLY_AXIS_REDUCE);
  PolyUOp *h = extra_global ? poly_uop_range(ctx, 2, 0, POLY_AXIS_GLOBAL) : NULL;
  PolyUOp *oi =
      h ? poly_uop_alu2(
              ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, h, poly_uop_const_int(ctx, n)), g
          )
        : g;
  PolyUOp *wi = poly_uop_alu2(
      ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, oi, poly_uop_const_int(ctx, k)), r
  );
  PolyUOp *x = poly_test_program_param(ctx, dtype, k, 0);
  PolyUOp *w = poly_test_program_param(ctx, dtype, (int64_t)k * n * (h ? 2 : 1), 1);
  PolyUOp *out = poly_test_program_param(ctx, dtype, n * (h ? 2 : 1), 2);
  PolyUOp *xv = poly_uop2(ctx, POLY_OP_INDEX, dtype, x, r, poly_arg_none());
  PolyUOp *wv = poly_uop2(ctx, POLY_OP_INDEX, dtype, w, wi, poly_arg_none());
  PolyUOp *value = poly_uop2(
      ctx, POLY_OP_REDUCE, dtype, poly_uop_alu2(ctx, POLY_OP_MUL, xv, wv), r,
      poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &oi, 1), value, poly_arg_none()
  );
  PolyUOp *ends[] = {store, g, h};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, ends, h ? 3 : 2, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "webgpu_matvec");
  PolyRendererCaps caps = {.device = device, .has_local = true, .shared_max = 16384};
  PolyOpt opts[] = {
      {.op = block ? POLY_OPT_GROUP : POLY_OPT_GROUPTOP,
       .has_axis = true,
       .axis = 0,
       .arg_kind = POLY_OPT_ARG_INT,
       .arg = threads},
      {.op = POLY_OPT_LOCAL,
       .has_axis = true,
       .axis = extra_global ? 1 : 0,
       .arg_kind = POLY_OPT_ARG_INT,
       .arg = block},
      {.op = POLY_OPT_UPCAST,
       .has_axis = true,
       .axis = extra_global ? 1 : 0,
       .arg_kind = POLY_OPT_ARG_INT,
       .arg = rows}};
  bool ok = policy_matches(ctx, sink, caps, opts, block ? (rows > 1 ? 3 : 2) : 1);
  poly_ctx_destroy(ctx);
  return ok;
}

static bool webgpu_matvec_policy_matches(
    int k,
    int n,
    const char *device,
    bool extra_global,
    int block,
    int threads,
    int rows
) {
  return webgpu_matvec_policy_matches_dtype(
      k, n, device, extra_global, block, threads, rows, POLY_FLOAT32
  );
}

TEST(codegen, scheduler_webgpu_small_matvec_policy_scope) {
  const char *keys[] = {"MV", "MV_BLOCKSIZE", "MV_THREADS_PER_ROW", "MV_ROWS_PER_THREAD"};
  char *saved[4];
  for (int i = 0; i < 4; i++) {
    saved[i] = getenv(keys[i]) ? strdup(getenv(keys[i])) : NULL;
    unsetenv(keys[i]);
  }
  bool ok = true;
  ok &= webgpu_matvec_policy_matches(256, 384, "WEBGPU", false, 2, 16, 1);
  ok &= webgpu_matvec_policy_matches(32000, 768, "WEBGPU", false, 2, 16, 1);
  ok &= webgpu_matvec_policy_matches(256, 1024, "WEBGPU", false, 2, 16, 1);
  /* Preserve the pin outside the measured one-output-axis region. */
  const int outputs[] = {1040, 2048, 4096, 32000};
  for (int i = 0; i < 4; i++)
    ok &= webgpu_matvec_policy_matches(256, outputs[i], "WEBGPU", false, 4, 8, 4);
  const int reductions[] = {16, 64, 248, 264};
  for (int i = 0; i < 4; i++)
    ok &= webgpu_matvec_policy_matches(reductions[i], 768, "WEBGPU", false, 4, 8, 4);
  ok &= webgpu_matvec_policy_matches(256, 770, "WEBGPU", false, 0, 16, 1);
  ok &= webgpu_matvec_policy_matches(256, 384, "WEBGPU", true, 4, 8, 4);
  ok &= webgpu_matvec_policy_matches(256, 384, "CUDA", false, 4, 8, 4);
  ok &= webgpu_matvec_policy_matches_dtype(256, 384, "WEBGPU", false, 4, 8, 4, POLY_FLOAT16);
  ok &= webgpu_matvec_policy_matches_dtype(256, 384, "WEBGPU", false, 4, 8, 4, POLY_INT32);
  /* A single explicit override retains pinned defaults for the other knobs. */
  setenv(keys[1], "2", 1);
  ok &= webgpu_matvec_policy_matches(256, 384, "WEBGPU", false, 2, 8, 4);
  setenv(keys[1], "", 1);
  ok &= webgpu_matvec_policy_matches(256, 384, "WEBGPU", false, 4, 8, 4);
  unsetenv(keys[1]);
  setenv(keys[2], "16", 1);
  ok &= webgpu_matvec_policy_matches(256, 384, "WEBGPU", false, 4, 16, 4);
  unsetenv(keys[2]);
  setenv(keys[3], "2", 1);
  ok &= webgpu_matvec_policy_matches(256, 384, "WEBGPU", false, 4, 8, 2);
  for (int i = 0; i < 4; i++) {
    if (saved[i])
      setenv(keys[i], saved[i], 1);
    else
      unsetenv(keys[i]);
    free(saved[i]);
  }
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_copy_survives_parent_and_sibling_disposal) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 8);
  bool ok = poly_test_scheduler_copy_lifetime(ctx, sink);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_heuristic_honors_nolocals) {
  const char *env = getenv("NOLOCALS");
  char *old = env ? strdup(env) : NULL;
  setenv("NOLOCALS", "1", 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 64);
  PolyUOp *out = poly_apply_opts_heuristic_ex(
      ctx, sink, (PolyRendererCaps){.device = "CUDA", .max_vec_width = 4, .has_local = true}
  );
  const PolyKernelInfo *info =
      out && out->arg.kind == POLY_ARG_KERNEL_INFO ? out->arg.kernel_info : NULL;
  bool ok = info && info->dont_use_locals;
  int n = 0;
  PolyUOp **topo = out ? poly_uop_toposort_alloc(ctx, out, &n) : NULL;
  for (int i = 0; topo && i < n; i++)
    if (topo[i]->op == POLY_OP_RANGE && poly_range_axis_type(topo[i]->arg) == POLY_AXIS_LOCAL)
      ok = false;
  poly_uop_toposort_free(topo);
  poly_ctx_destroy(ctx);
  if (old)
    setenv("NOLOCALS", old, 1);
  else
    unsetenv("NOLOCALS");
  free(old);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_heuristic_does_not_thread_nested_output) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 1 << 20, 0, POLY_AXIS_WEAK);
  PolyUOp *noop = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *inner = poly_uop2(ctx, POLY_OP_END, POLY_VOID, noop, r, poly_arg_none());
  PolyUOp *outer = poly_uop1(ctx, POLY_OP_END, POLY_VOID, inner, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &outer, 1, "test");
  PolyUOp *out = poly_apply_opts_heuristic_ex(ctx, sink, poly_c_renderer_caps());
  bool ok = out != NULL;
  int n = 0;
  PolyUOp **topo = out ? poly_uop_toposort_alloc(ctx, out, &n) : NULL;
  for (int i = 0; topo && i < n; i++)
    if (topo[i]->op == POLY_OP_RANGE && poly_range_axis_type(topo[i]->arg) == POLY_AXIS_THREAD)
      ok = false;
  poly_uop_toposort_free(topo);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, scheduler_globalizes_only_top_level_outputs) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 8, 0, POLY_AXIS_WEAK);
  PolyUOp *noop = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *inner = poly_uop2(ctx, POLY_OP_END, POLY_VOID, noop, r, poly_arg_none());
  PolyUOp *outer = poly_uop1(ctx, POLY_OP_END, POLY_VOID, inner, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &outer, 1, "test");
  bool correct = poly_test_convert_loop_to_global(ctx, sink) == sink;
  PolyUOp *direct = poly_test_kernel_sink(ctx, &inner, 1, "test");
  PolyUOp *global = poly_uop_range(ctx, 8, 0, POLY_AXIS_GLOBAL);
  correct &= poly_test_convert_loop_to_global(ctx, direct) ==
             poly_uop_substitute(ctx, direct, &r, &global, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, scheduler_globalizes_all_output_ranges) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ranges[65], *globals[65], *ends[65];
  PolyUOp *noop = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  for (int i = 0; i < 65; i++) {
    ranges[i] = poly_uop_range(ctx, 8, i, POLY_AXIS_WEAK);
    globals[i] = poly_uop_range(ctx, 8, i, POLY_AXIS_GLOBAL);
    ends[i] = poly_uop2(ctx, POLY_OP_END, POLY_VOID, noop, ranges[i], poly_arg_none());
  }
  PolyUOp *sink = poly_test_kernel_sink(ctx, ends, 65, "test");
  bool correct = poly_test_convert_loop_to_global(ctx, sink) ==
                 poly_uop_substitute(ctx, sink, ranges, globals, 65);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, scheduler_globalizes_complete_range_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t path[20];
  for (int i = 0; i < 20; i++)
    path[i] = i;
  PolyUOp *bound = poly_uop_const_int(ctx, 8);
  PolyUOp *r = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(0, POLY_AXIS_WEAK, path, 20)
  );
  PolyUOp *g = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(0, POLY_AXIS_GLOBAL, path, 20)
  );
  PolyUOp *end = poly_uop2(
      ctx, POLY_OP_END, POLY_VOID, poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none()), r,
      poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  bool correct =
      poly_test_convert_loop_to_global(ctx, sink) == poly_uop_substitute(ctx, sink, &r, &g, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, scheduler_control_flow_rejects_cyclic_siblings) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r0 = poly_uop_range(ctx, 8, 0, POLY_AXIS_WEAK);
  PolyUOp *r1 = poly_uop_range(ctx, 8, 1, POLY_AXIS_WEAK);
  PolyUOp *n0 = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_int(0));
  PolyUOp *n1 = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_int(1));
  PolyUOp *e0 = poly_uop2(ctx, POLY_OP_END, POLY_VOID, n0, r0, poly_arg_none());
  PolyUOp *e1 = poly_uop2(ctx, POLY_OP_END, POLY_VOID, n1, r1, poly_arg_none());
  PolyUOp *ends[] = {e0, e1};
  PolyUOp *sink = poly_test_kernel_sink(ctx, ends, 2, "test");
  PolyUOp *ordered =
      poly_uop1(ctx, POLY_OP_RANGE, r1->dtype, poly_uop_after(ctx, r1->src[0], e0), r1->arg);
  PolyUOp *expected = poly_uop_substitute(ctx, sink, &r1, &ordered, 1);
  bool correct = poly_apply_control_flow(ctx, sink) == expected;
  bool complete = false;
  for (int budget = 0; budget < 64; budget++) {
    poly_test_linearizer_alloc_fail_after(budget);
    PolyUOp *result = poly_apply_control_flow(ctx, sink);
    poly_test_linearizer_alloc_fail_after(-1);
    if (result) {
      complete = result == expected;
      break;
    }
  }
  correct &= complete;
  ends[1] = poly_uop2(ctx, POLY_OP_END, POLY_VOID, n1, r0, poly_arg_none());
  sink = poly_test_kernel_sink(ctx, ends, 2, "test");
  correct &= poly_apply_control_flow(ctx, sink) == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, linearizer_control_sets_cross_word_boundaries) {
  enum { LOOPS = 67 };
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ends[LOOPS];
  for (int i = 0; i < LOOPS; i++) {
    PolyUOp *range = poly_uop_range(ctx, 8, i, POLY_AXIS_LOOP);
    PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_int(i));
    ends[i] = poly_uop_end(ctx, body, &range, 1);
  }
  PolyUOp *sink =
      poly_apply_control_flow(ctx, poly_test_kernel_sink(ctx, ends, LOOPS, "many_loops"));
  int n = 0, closed = 0;
  PolyUOp **linear = sink ? poly_linearize(ctx, sink, &n) : NULL;
  PolyUOp *active = NULL, *last_end = NULL;
  bool valid = linear != NULL;
  for (int i = 0; valid && i < n; i++) {
    PolyUOp *u = linear[i];
    if (u->op == POLY_OP_RANGE) {
      valid = !active && u->n_src == 1 &&
              (last_end ? u->src[0]->op == POLY_OP_AFTER && u->src[0]->n_src == 2 &&
                              u->src[0]->src[1] == last_end
                        : u->src[0]->op == POLY_OP_CONST);
      active = u;
    } else if (u->op == POLY_OP_END) {
      valid = active && u->n_src == 2 && u->src[1] == active;
      last_end = u;
      active = NULL;
      closed++;
    }
  }
  free(linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid && !active && closed == LOOPS);
  PASS();
}

TEST(codegen, scheduler_range_tuple_orders_split_before_type) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t apath = 5, bpath = 0;
  PolyUOp *bound = poly_uop_const_int(ctx, 8);
  PolyUOp *a = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(0, POLY_AXIS_GLOBAL, &apath, 1)
  );
  PolyUOp *b = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(0, POLY_AXIS_WEAK, &bpath, 1)
  );
  PolyUOp *src[] = {a, b};
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 2, "test");
  int n = 0, ai = -1, bi = -1;
  PolyUOp **linear = poly_linearize(ctx, sink, &n);
  for (int i = 0; linear && i < n; i++) {
    if (linear[i] == a) ai = i;
    if (linear[i] == b) bi = i;
  }
  bool correct = bi >= 0 && ai > bi;
  free(linear);
  PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *end_src[] = {body, a, b};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 3, poly_arg_none());
  PolyUOp *expected = poly_uop2(
      ctx, POLY_OP_END, POLY_VOID, poly_uop2(ctx, POLY_OP_END, POLY_VOID, body, a, poly_arg_none()),
      b, poly_arg_none()
  );
  correct &= poly_graph_rewrite(ctx, end, poly_pm_split_ends()) == expected;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, beam_scheduler_local_and_group_actions) {
  PolyOptOps ops[] = {POLY_OPT_LOCAL, POLY_OPT_GROUP, POLY_OPT_GROUPTOP, POLY_OPT_THREAD};
  PolyAxisType inputs[] = {POLY_AXIS_GLOBAL, POLY_AXIS_REDUCE, POLY_AXIS_REDUCE, POLY_AXIS_WEAK};
  PolyAxisType outputs[] = {
      POLY_AXIS_LOCAL, POLY_AXIS_GROUP_REDUCE, POLY_AXIS_GROUP_REDUCE, POLY_AXIS_THREAD};
  for (int i = 0; i < 4; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyRendererCaps caps = {
        .device = "CUDA",
        .has_local = true,
        .has_threads = true,
        .max_threads = 32,
        .global_max = {32, 1, 1}};
    PolyUOp *sink = beam_action_sink(ctx, inputs[i], 8);
    PolyOpt opt = {
        .op = ops[i], .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
    PolyUOp *actual = poly_test_apply_opt(ctx, sink, caps, opt);
    PolyUOp *r = poly_uop_range(ctx, 8, 0, inputs[i]);
    PolyUOp *part = poly_uop_range(ctx, 2, 0, inputs[i]);
    PolyUOp *split = poly_uop_range(ctx, 4, 1, outputs[i]);
    bool top = ops[i] == POLY_OPT_GROUPTOP || ops[i] == POLY_OPT_THREAD;
    PolyUOp *replacement = poly_uop_alu2(
        ctx, POLY_OP_ADD,
        poly_uop_alu2(ctx, POLY_OP_MUL, top ? split : part, poly_uop_const_int(ctx, top ? 2 : 4)),
        top ? part : split
    );
    PolyUOp *expected = poly_uop_substitute(ctx, sink, &r, &replacement, 1);
    bool same = actual && actual->n_src == expected->n_src && actual->src[0] == expected->src[0] &&
                actual->arg.kind == POLY_ARG_KERNEL_INFO &&
                actual->arg.kernel_info->n_applied_opts == 1 &&
                poly_kernel_info_eq(
                    actual->arg.kernel_info,
                    &(PolyKernelInfo){.name = "test", .applied_opts = &opt, .n_applied_opts = 1}
                );
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(same);
  }
  PASS();
}

TEST(codegen, beam_scheduler_full_axis_and_nolocals) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 8);
  PolyRendererCaps caps = {.device = "CUDA", .has_local = true};
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 0};
  PolyUOp *up = poly_test_apply_opt(ctx, sink, caps, opt);
  PolyUOp *no = poly_test_apply_opt(ctx, sink, caps, (PolyOpt){.op = POLY_OPT_NOLOCALS});
  bool success =
      up && no && no->arg.kind == POLY_ARG_KERNEL_INFO && no->arg.kernel_info->dont_use_locals;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(success);
  PASS();
}

TEST(codegen, beam_scheduler_excludes_void_and_device_ranges) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop_const_int(ctx, 8);
  PolyUOp *loop =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_VOID, bound, poly_arg_range(0, POLY_AXIS_WEAK));
  PolyUOp *device = poly_uop_range(ctx, 8, 1, POLY_AXIS_DEVICE);
  PolyUOp *range = poly_uop_range(ctx, 8, 2, POLY_AXIS_WEAK);
  PolyUOp *src[] = {loop, device, range};
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 3, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  PolyUOp *result = poly_test_apply_opt(ctx, sink, (PolyRendererCaps){.device = "CPU"}, opt);
  bool correct = result && result->src[0] == loop && result->src[1] == device &&
                 result->src[2] != range && result->src[2]->op == POLY_OP_ADD;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, padto_reduction_needs_an_unconditional_indexed_term) {
  PolyCtx *ctx = poly_ctx_new();
  PolyRendererCaps caps = {.device = "CUDA", .has_local = true};
  PolyOpt pad = {
      .op = POLY_OPT_PADTO, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 64};
  PolyUOp *r = poly_uop_range(ctx, 4106, 0, POLY_AXIS_REDUCE);
  PolyUOp *in = poly_test_program_param(ctx, POLY_FLOAT32, 4106, 1);
  PolyUOp *x = poly_uop_index(ctx, in, &r, 1);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *dst = poly_uop_index(ctx, out, &zero, 1);
  PolyUOp *mask = poly_uop_alu2(ctx, POLY_OP_CMPLT, r, poly_uop_const_int(ctx, 4099));
  PolyUOp *fill = poly_uop_const_float(ctx, 0);
  bool ok = true;
  for (int masked = 0; masked < 2; masked++) {
    PolyUOp *term = masked ? poly_uop_alu3(ctx, POLY_OP_WHERE, mask, x, fill) : x;
    PolyUOp *exp = poly_uop1(ctx, POLY_OP_EXP2, POLY_FLOAT32, term, poly_arg_none());
    PolyUOp *sum =
        poly_uop2(ctx, POLY_OP_REDUCE, POLY_FLOAT32, exp, r, poly_arg_reduce(POLY_OP_ADD, 0));
    PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, dst, sum, poly_arg_none());
    PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "test");
    ok &= poly_test_beam_kernel_action(ctx, sink, caps, pad) == !masked;
  }
  /* Explicit LOADs can hide Invalid from a later unary op. Only the
   * plain dot has two zero-filled factors when the range is padded. */
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, x, poly_arg_none());
  PolyUOp *shift = poly_uop1(ctx, POLY_OP_EXP2, POLY_FLOAT32, load, poly_arg_none());
  for (int nonlinear = 0; nonlinear < 2; nonlinear++) {
    PolyUOp *factor = nonlinear ? shift : load;
    PolyUOp *product = poly_uop_alu2(ctx, POLY_OP_MUL, factor, factor);
    PolyUOp *sum =
        poly_uop2(ctx, POLY_OP_REDUCE, POLY_FLOAT32, product, r, poly_arg_reduce(POLY_OP_ADD, 0));
    PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, dst, sum, poly_arg_none());
    PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "test");
    ok &= poly_test_beam_kernel_action(ctx, sink, caps, pad) == !nonlinear;
  }
  PolyUOp *indices = beam_action_sink(ctx, POLY_AXIS_REDUCE, 4106);
  ok &= poly_test_beam_kernel_action(ctx, indices, caps, pad) == 0;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, beam_scheduler_padto_guards_loads_and_stores) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 12, 0, POLY_AXIS_GLOBAL);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 12, 0);
  PolyUOp *in = poly_test_program_param(ctx, POLY_FLOAT32, 12, 1);
  PolyUOp *load = poly_uop_index(ctx, in, &r, 1);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &r, 1), load, poly_arg_none()
  );
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, r, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyUOp *actual = poly_test_apply_opt(
      ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true},
      (PolyOpt
      ){.op = POLY_OPT_PADTO, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 32}
  );
  PolyUOp *padded = poly_uop_range(ctx, 32, 0, POLY_AXIS_GLOBAL);
  PolyUOp *valid = poly_uop_alu2(ctx, POLY_OP_CMPLT, padded, poly_uop_const_int(ctx, 12));
  PolyUOp *mask = poly_uop_alu2(
      ctx, POLY_OP_AND, valid, poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true))
  );
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *index =
      poly_uop3(ctx, POLY_OP_WHERE, padded->dtype, mask, padded, invalid, poly_arg_none());
  PolyUOp *gated_load = poly_uop3(
      ctx, POLY_OP_WHERE, load->dtype, valid, poly_uop_index(ctx, in, &index, 1), invalid,
      poly_arg_none()
  );
  PolyUOp *expected_store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &index, 1), gated_load,
      poly_arg_none()
  );
  PolyUOp *expected_end =
      poly_uop2(ctx, POLY_OP_END, POLY_VOID, expected_store, padded, poly_arg_none());
  bool same = actual && actual->src[0] == expected_end;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, beam_scheduler_splits_symbolic_divisible_bound) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(2), poly_arg_int(8), POLY_WEAKINT, 1, false);
  PolyUOp *four = poly_uop_const_int(ctx, 4);
  PolyUOp *bound = poly_uop_alu2(ctx, POLY_OP_MUL, n, four);
  PolyUOp *r =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_WEAK));
  PolyUOp *sink = poly_test_kernel_sink(ctx, &r, 1, "test");
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  PolyUOp *actual = poly_test_apply_opt(ctx, sink, (PolyRendererCaps){.device = "CPU"}, opt);
  /* UOp.divides keeps n*1 structural until the normal symbolic pass. */
  PolyUOp *remaining = poly_uop_alu2(ctx, POLY_OP_MUL, n, poly_uop_const_int(ctx, 1));
  PolyUOp *part = poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, remaining, r->arg);
  PolyUOp *split = poly_uop_range(ctx, 4, 1, POLY_AXIS_UPCAST);
  PolyUOp *expected =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, part, four), split);
  bool correct = actual && actual->src[0] == expected;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, beam_explicit_invalid_option_fails_closed) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *base = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 3};
  PolyKernelInfo info = {
      .name = "test", .has_opts_to_apply = true, .opts_to_apply = &opt, .n_opts_to_apply = 1};
  PolyUOp *sink =
      poly_uop(ctx, POLY_OP_SINK, POLY_VOID, base->src, base->n_src, poly_arg_kernel_info(&info));
  PolyUOp *result = poly_full_rewrite_to_sink_ex(
      ctx, sink, (PolyRewriteOpts){.optimize = true, .caps = poly_c_renderer_caps()}
  );
  bool rejected = result == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(codegen, beam_explicit_options_override_search_and_noopt) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *base = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
  int previous = poly_get_noopt();
  poly_set_noopt(1);
  bool correct = true;
  for (int count = 0; count <= 1; count++) {
    PolyKernelInfo info = {
        .name = "test", .has_opts_to_apply = true, .opts_to_apply = &opt, .n_opts_to_apply = count};
    PolyUOp *sink =
        poly_uop(ctx, POLY_OP_SINK, POLY_VOID, base->src, base->n_src, poly_arg_kernel_info(&info));
    PolyUOp *result = poly_full_rewrite_to_sink_ex(
        ctx, sink,
        (PolyRewriteOpts){.optimize = true, .beam_width = 2, .caps = poly_c_renderer_caps()}
    );
    correct &= result && result->tag == 1 && result->arg.kind == POLY_ARG_KERNEL_INFO;
    if (result && result->arg.kind == POLY_ARG_KERNEL_INFO) {
      const PolyKernelInfo *scheduled = result->arg.kernel_info;
      correct &= !scheduled->has_opts_to_apply && scheduled->n_applied_opts == count;
      if (count && scheduled->n_applied_opts == 1)
        correct &= scheduled->applied_opts[0].op == opt.op && scheduled->applied_opts[0].arg == 4;
    }
  }
  poly_set_noopt(previous);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, beam_scheduler_swap_preserves_connections) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r0 = poly_uop_range(ctx, 2, 0, POLY_AXIS_GLOBAL);
  PolyUOp *r1 = poly_uop_range(ctx, 3, 1, POLY_AXIS_GLOBAL);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 6, 0);
  PolyUOp *index = poly_uop_alu2(
      ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, r0, poly_uop_const_int(ctx, 3)), r1
  );
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &index, 1),
      poly_uop_cast(ctx, r0, POLY_FLOAT32), poly_arg_none()
  );
  PolyUOp *src[] = {store, r0, r1};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, src, 3, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");
  PolyUOp *actual = poly_test_apply_opt(
      ctx, sink, (PolyRendererCaps){.device = "CUDA", .has_local = true},
      (PolyOpt
      ){.op = POLY_OPT_SWAP, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 1}
  );
  PolyUOp *from[] = {r0, r1};
  PolyUOp *to[] = {
      poly_uop_range(ctx, 2, 1, POLY_AXIS_GLOBAL), poly_uop_range(ctx, 3, 0, POLY_AXIS_GLOBAL)};
  PolyUOp *expected = poly_uop_substitute(ctx, end, from, to, 2);
  bool same = actual && actual->src[0] == expected;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, beam_candidate_normalizes_ended_range_expressions) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *two = poly_uop_const_int(ctx, 2);
  PolyUOp *r0 = poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, two, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *r1 = poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, two, poly_arg_range(1, POLY_AXIS_LOOP));
  PolyUOp *idx = poly_uop_alu2(ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, r0, two), r1);
  PolyUOp *ptr = poly_uop_index(ctx, out, &idx, 1);
  PolyUOp *store =
      poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, ptr, poly_uop_const_float(ctx, 1), poly_arg_none());
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, idx, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "beam_shifted_range");
  int n_args = 0;
  double elapsed = poly_test_beam_compile_and_time(
      ctx, sink, (PolyRewriteOpts){.caps = poly_c_renderer_caps()}, 1, &n_args
  );
  ASSERT_TRUE(isfinite(elapsed));
  ASSERT_INT_EQ(n_args, 1);
  PolyUOp *normalized = poly_graph_rewrite(ctx, sink, poly_pm_flatten_range());
  ASSERT_NOT_NULL(normalized);
  ASSERT_INT_EQ(normalized->src[0]->n_src, 3);
  ASSERT_TRUE(normalized->src[0]->src[0] == store);
  ASSERT_TRUE(normalized->src[0]->src[1] == r0);
  ASSERT_TRUE(normalized->src[0]->src[2] == r1);
  PolyUOp *lowered = poly_full_rewrite_to_sink_ex(
      ctx, normalized, (PolyRewriteOpts){.caps = poly_c_renderer_caps()}
  );
  int n = 0;
  PolyUOp **lin = poly_do_linearize(ctx, lowered, &n);
  ASSERT_NOT_NULL(lin);
  char *source = poly_render_c(ctx, lin, n, "beam_shifted_values");
  ASSERT_NOT_NULL(source);
  PolyProgram *program = poly_compile_c(source, "beam_shifted_values");
  ASSERT_NOT_NULL(program);
  float values[4] = {0};
  void *args[] = {values};
  poly_program_call(program, args, 1);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(values[i], 1.0, 0.0);
  poly_program_destroy(program);
  free(source);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, beam_scratch_uses_storage_dtype) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT64, 8, 0);
  int n_args = 0;
  void **args = poly_test_beam_args_from_ast(ctx, param, &n_args);
  ASSERT_NOT_NULL(args);
  ASSERT_INT_EQ(n_args, 1);
  /* A float32-sized allocation for this f64 parameter overruns here. */
  ((double *)args[0])[7] = 3.0;
  ASSERT_TRUE(((double *)args[0])[7] == 3.0);
  free(args[0]);
  free(args);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, beam_scratch_uses_argument_slot_order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *params[] = {
      poly_test_program_param(ctx, POLY_FLOAT32, 1, 9),
      poly_test_program_param(ctx, POLY_FLOAT32, 32, 4)};
  PolyUOp *sink = poly_test_kernel_sink(ctx, params, 2, "beam_order");
  int n_args = 0;
  void **args = poly_test_beam_args_from_ast(ctx, sink, &n_args);
  ASSERT_NOT_NULL(args);
  ASSERT_INT_EQ(n_args, 2);
  ((float *)args[0])[31] = 4.0;
  ASSERT_FLOAT_EQ(((float *)args[0])[31], 4.0, 0.0);
  for (int i = 0; i < n_args; i++)
    free(args[i]);
  free(args);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, beam_scratch_samples_scalar_midpoint) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg arg = {
      .slot = 2,
      .addrspace = POLY_ADDR_ALU,
      .name = "n",
      .min_val = poly_arg_int(-9),
      .max_val = poly_arg_int(-4),
      .has_minmax = true};
  PolyUOp *variable = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT32, poly_arg_param(&arg));
  int n_args = 0;
  void **args = poly_test_beam_args_from_ast(ctx, variable, &n_args);
  ASSERT_NOT_NULL(args);
  ASSERT_INT_EQ(n_args, 1);
  int64_t value = *(int64_t *)args[0];
  free(args[0]);
  free(args);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(value, -7);
  PASS();
}

TEST(codegen, beam_scratch_uses_c_wrapper_scalar_abi) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg arg = {
      .slot = 0,
      .addrspace = POLY_ADDR_ALU,
      .name = "n",
      .min_val = poly_arg_int(4),
      .max_val = poly_arg_int(9),
      .has_minmax = true};
  PolyUOp *variable = poly_uop0(ctx, POLY_OP_PARAM, POLY_UINT8, poly_arg_param(&arg));
  int n_args = 0;
  void **args = poly_test_beam_args_from_ast(ctx, variable, &n_args);
  ASSERT_NOT_NULL(args);
  ASSERT_INT_EQ(n_args, 1);
  /* The native C wrapper reads an int, then converts to the declared dtype. */
  int64_t value = *(int64_t *)args[0];
  free(args[0]);
  free(args);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(value, 6);
  PASS();
}

TEST(codegen, beam_scratch_mixed_arguments_and_symbolic_extent) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg var_arg = {
      .slot = 0,
      .addrspace = POLY_ADDR_ALU,
      .name = "n",
      .min_val = poly_arg_int(4),
      .max_val = poly_arg_int(9),
      .has_minmax = true};
  PolyUOp *variable = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT32, poly_arg_param(&var_arg));
  PolyParamArg buf_arg = {.slot = 7, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *buffer = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT64, variable, poly_arg_param(&buf_arg));
  var_arg.slot = 8;
  var_arg.name = "core_id";
  PolyUOp *core_id = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT32, poly_arg_param(&var_arg));
  PolyUOp *src[] = {variable, buffer, core_id};
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 3, "beam_mixed");
  int n_args = 0;
  void **args = poly_test_beam_args_from_ast(ctx, sink, &n_args);
  ASSERT_NOT_NULL(args);
  ASSERT_INT_EQ(n_args, 2);
  /* Buffer capacity uses the maximum, not the sampled scalar or topo order. */
  ((double *)args[0])[8] = 7.0;
  ASSERT_TRUE(((double *)args[0])[8] == 7.0);
  ASSERT_TRUE(*(int64_t *)args[1] == 6);
  free(args[0]);
  free(args[1]);
  free(args);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, beam_scratch_scalar_bounds_and_failed_candidate_cleanup) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg arg = {
      .slot = 1,
      .addrspace = POLY_ADDR_ALU,
      .name = "n",
      .min_val = poly_arg_int(INT64_MIN),
      .max_val = poly_arg_int(INT64_MAX),
      .has_minmax = true};
  PolyUOp *variable = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT64, poly_arg_param(&arg));
  int n_args = 0;
  void **args = poly_test_beam_args_from_ast(ctx, variable, &n_args);
  ASSERT_NOT_NULL(args);
  ASSERT_TRUE(*(int64_t *)args[0] == -1);
  free(args[0]);
  free(args);
  PolyUOp *buffer = poly_test_program_param(ctx, POLY_FLOAT64, 8, 0);
  arg.min_val = arg.max_val = poly_arg_int(INT64_MAX);
  variable = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT64, poly_arg_param(&arg));
  PolyUOp *src[] = {buffer, variable};
  PolyUOp *sink = poly_test_kernel_sink(ctx, src, 2, "beam_wide_scalar");
  args = poly_test_beam_args_from_ast(ctx, sink, &n_args);
  ASSERT_NOT_NULL(args);
  ASSERT_INT_EQ(n_args, 2);
  ASSERT_TRUE(*(int64_t *)args[1] == INT64_MAX);
  free(args[0]);
  free(args[1]);
  free(args);
  arg.min_val = poly_arg_int(8);
  arg.max_val = poly_arg_int(4);
  /* An invalid candidate still releases buffers allocated before its scalar. */
  variable = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT64, poly_arg_param(&arg));
  src[1] = variable;
  sink = poly_test_kernel_sink(ctx, src, 2, "beam_invalid_scalar");
  args = poly_test_beam_args_from_ast(ctx, sink, &n_args);
  ASSERT_TRUE(args == NULL && n_args == 0);
  /* Failure releases the already allocated buffer; a later candidate works. */
  args = poly_test_beam_args_from_ast(ctx, buffer, &n_args);
  ASSERT_NOT_NULL(args);
  free(args[0]);
  free(args);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, beam_parameter_inventory_is_not_fixed_at_64) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *stores[65];
  for (int i = 0; i < 65; i++) {
    PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, i);
    PolyUOp *index = poly_uop_index(ctx, param, &zero, 1);
    stores[i] = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, one, poly_arg_none());
  }
  PolyUOp *sink = poly_test_kernel_sink(ctx, stores, 65, "beam_many_params");
  PolyRewriteOpts opts = {.caps = poly_c_renderer_caps()};
  int n_args = 0;
  double elapsed = poly_test_beam_compile_and_time(ctx, sink, opts, 1, &n_args);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(n_args, 65);
  ASSERT_TRUE(isfinite(elapsed) && elapsed >= 0);
  PASS();
}

TEST(codegen, beam_candidate_uses_selected_backend) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  int n_args = 0;
  double elapsed = poly_test_beam_compile_and_time(
      ctx, sink,
      (PolyRewriteOpts
      ){.device = POLY_DEVICE_INTERP, .caps = {.device = "PYTHON", .has_int64 = true}},
      1, &n_args
  );
  int device = poly_test_beam_last_device();
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(isfinite(elapsed));
  ASSERT_INT_EQ(n_args, 1);
  ASSERT_INT_EQ(device, POLY_DEVICE_INTERP);
  PASS();
}

TEST(codegen, beam_cache_key_covers_width_and_device) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  uint64_t base = poly_test_beam_cache_key(ctx, sink, 1, POLY_DEVICE_CPU);
  uint64_t width = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
  uint64_t device = poly_test_beam_cache_key(ctx, sink, 1, POLY_DEVICE_INTERP);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(base != width && base != device);
  PASS();
}

TEST(codegen, beam_padding_changes_only_beam_cache_identity) {
  const char *old = getenv("BEAM_PADTO");
  char *saved = old ? strdup(old) : NULL;
  ASSERT_TRUE(!old || saved);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_REDUCE, 31);
  setenv("BEAM_PADTO", "0", 1);
  uint64_t base = poly_test_beam_cache_key(ctx, sink, 1, POLY_DEVICE_CPU);
  uint64_t tune = poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CPU);
  setenv("BEAM_PADTO", "1", 1);
  uint64_t padded = poly_test_beam_cache_key(ctx, sink, 1, POLY_DEVICE_CPU);
  uint64_t again = poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CPU);
  if (saved)
    setenv("BEAM_PADTO", saved, 1);
  else
    unsetenv("BEAM_PADTO");
  free(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(base && padded && base != padded && tune && tune == again);
  PASS();
}

TEST(codegen, search_cache_separates_admission_settings) {
  const char *names[] = {"BEAM_UOPS_MAX", "BEAM_LOCAL_MAX", "BEAM_UPCAST_MAX",
                         "NOLOCALS",      "IMAGE",          "TC",
                         "TC_OPT",        "ALLOW_TF32"};
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 384);
  bool distinct = true;
  for (size_t i = 0; i < sizeof(names) / sizeof(*names); i++) {
    char *saved = getenv(names[i]) ? strdup(getenv(names[i])) : NULL;
    for (int width = 0; width <= 1; width++) {
      setenv(names[i], "0", 1);
      uint64_t a = poly_test_beam_cache_key(ctx, sink, width, POLY_DEVICE_CUDA);
      setenv(names[i], "1", 1);
      uint64_t b = poly_test_beam_cache_key(ctx, sink, width, POLY_DEVICE_CUDA);
      distinct &= a && b && a != b;
    }
    if (saved)
      setenv(names[i], saved, 1);
    else
      unsetenv(names[i]);
    free(saved);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(distinct);
  PASS();
}

TEST(codegen, tune_rejects_invalid_modes_and_caps_trials) {
  int saved = poly_get_tune();
  int mode = poly_set_tune(-1);
  int bad = poly_set_tune(-2);
  int after = poly_get_tune();
  int large = poly_set_tune(100);
  int trials = poly_get_tune();
  poly_set_tune(saved);
  ASSERT_EQ(mode, 0);
  ASSERT_EQ(bad, -1);
  ASSERT_EQ(after, -1);
  ASSERT_EQ(large, 0);
  ASSERT_EQ(trials, POLY_TUNE_MAX);
  PASS();
}

TEST(codegen, tune_cuda_contiguous_rows) {
  int64_t rows[] = {512, 4096};
  PolyAxisType axes[] = {POLY_AXIS_WEAK, POLY_AXIS_REDUCE};
  PolyTuneChoice choices[POLY_TUNE_MAX];
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_CUDA, rows, axes, 2, POLY_TUNE_SUM_F64, true, choices), 1
  );
  ASSERT_EQ(choices[0].count, 1);
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_GROUP);
  ASSERT_EQ(choices[0].opts[0].arg, 32);
  ASSERT_EQ(choices[0].lowering, POLY_TUNE_WARP_SUM);
  ASSERT_EQ(poly_tune_choices(POLY_DEVICE_CUDA, rows, axes, 2, POLY_TUNE_SUM, true, choices), 1);
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_GROUP);
  ASSERT_EQ(choices[0].opts[0].arg, 64);
  ASSERT_EQ(choices[0].lowering, POLY_TUNE_WARP_SUM);
  ASSERT_TRUE(
      poly_tune_choices(POLY_DEVICE_CUDA, rows, axes, 2, POLY_TUNE_SUM, false, choices) > 0
  );
  ASSERT_EQ(choices[0].lowering, POLY_TUNE_WARP_SUM);
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_CUDA, rows, axes, 2, POLY_TUNE_GENERIC, true, choices), 0
  );
  rows[1] = 512;
  ASSERT_EQ(poly_tune_choices(POLY_DEVICE_CUDA, rows, axes, 2, POLY_TUNE_SUM, true, choices), 0);
  rows[0] = 8192;
  ASSERT_EQ(poly_tune_choices(POLY_DEVICE_CUDA, rows, axes, 2, POLY_TUNE_SUM, true, choices), 1);
  ASSERT_EQ(choices[0].lowering, POLY_TUNE_WARP_SUM);
  ASSERT_EQ(choices[0].opts[0].arg, 64);
  int64_t masked[] = {32, 24, 4099};
  PolyAxisType types[] = {POLY_AXIS_WEAK, POLY_AXIS_WEAK, POLY_AXIS_REDUCE};
  ASSERT_EQ(poly_tune_choices(POLY_DEVICE_CUDA, masked, types, 3, POLY_TUNE_SUM, true, choices), 1);
  ASSERT_EQ(choices[0].count, 2);
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_PADTO);
  ASSERT_EQ(choices[0].opts[0].axis, 2);
  ASSERT_EQ(choices[0].opts[1].op, POLY_OPT_GROUP);
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, masked, types, 3, POLY_TUNE_SUM, true, choices), 0
  );
  PASS();
}

TEST(codegen, tune_cuda_pointwise_tail) {
  int64_t n = 65537;
  PolyAxisType axis = POLY_AXIS_GLOBAL;
  PolyTuneChoice choices[POLY_TUNE_MAX];
  ASSERT_EQ(poly_tune_choices(POLY_DEVICE_CUDA, &n, &axis, 1, POLY_TUNE_MAP, true, choices), 1);
  ASSERT_EQ(choices[0].count, 2);
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_PADTO);
  ASSERT_EQ(choices[0].opts[1].op, POLY_OPT_LOCAL);
  ASSERT_EQ(choices[0].opts[1].arg, 128);
  ASSERT_EQ(choices[0].lowering, POLY_TUNE_DEFAULT_LOWERING);
  n = 65536;
  ASSERT_EQ(poly_tune_choices(POLY_DEVICE_CUDA, &n, &axis, 1, POLY_TUNE_MAP, true, choices), 0);
  int64_t shape[] = {8, 4099};
  PolyAxisType axes[] = {POLY_AXIS_GLOBAL, POLY_AXIS_GLOBAL};
  ASSERT_EQ(poly_tune_choices(POLY_DEVICE_CUDA, shape, axes, 2, POLY_TUNE_MAP, true, choices), 1);
  ASSERT_EQ(choices[0].opts[0].axis, 1);
  ASSERT_EQ(choices[0].opts[1].axis, 1);
  PASS();
}

TEST(codegen, tune_choices_use_static_axes_and_preserve_beam_keys) {
  int64_t sizes[] = {32, 128, 64};
  PolyAxisType types[] = {POLY_AXIS_WEAK, POLY_AXIS_WEAK, POLY_AXIS_REDUCE};
  PolyTuneChoice choices[POLY_TUNE_MAX];
  ASSERT_TRUE(
      poly_tune_choices(POLY_DEVICE_CPU, sizes, types, 3, POLY_TUNE_MATMUL, false, choices) > 0
  );
  ASSERT_EQ(choices[0].lowering, POLY_TUNE_COMPACT_WORKER);
  int cpu = poly_tune_choices(POLY_DEVICE_CPU, sizes, types, 3, POLY_TUNE_GENERIC, false, choices);
  ASSERT_TRUE(cpu > 1 && cpu <= POLY_TUNE_MAX);
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_UPCAST);
  ASSERT_EQ(choices[0].opts[0].axis, 1);
  ASSERT_TRUE(
      poly_tune_choices(POLY_DEVICE_WASM, sizes, types, 3, POLY_TUNE_GENERIC, false, choices) > 0
  );
  types[0] = types[1] = POLY_AXIS_GLOBAL;
  int gpu = poly_tune_choices(POLY_DEVICE_CUDA, sizes, types, 3, POLY_TUNE_GENERIC, false, choices);
  ASSERT_TRUE(gpu > 1 && gpu <= POLY_TUNE_MAX);
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_LOCAL);
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, sizes, types, 3, POLY_TUNE_GENERIC, false, choices), 0
  );
  int64_t rows[] = {256, 4096};
  PolyAxisType row_axes[] = {POLY_AXIS_WEAK, POLY_AXIS_REDUCE};
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, rows, row_axes, 2, POLY_TUNE_SUM, false, choices), 0
  );
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, rows, row_axes, 2, POLY_TUNE_SUM, true, choices), 0
  );
  rows[0] = 512;
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, rows, row_axes, 2, POLY_TUNE_SUM, false, choices), 0
  );
  rows[0] = 256;
  rows[1] = 8192;
  ASSERT_TRUE(
      poly_tune_choices(POLY_DEVICE_WEBGPU, rows, row_axes, 2, POLY_TUNE_SUM, false, choices) > 0
  );
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, rows, row_axes, 2, POLY_TUNE_SUM, true, choices), 1
  );
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_GROUP);
  rows[0] = 1024;
  rows[1] = 4096;
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, rows, row_axes, 2, POLY_TUNE_SUM, true, choices), 1
  );
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_GROUP);
  rows[1] = 4099;
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_WEBGPU, rows, row_axes, 2, POLY_TUNE_SUM, true, choices), 1
  );
  ASSERT_EQ(choices[0].count, 2);
  ASSERT_EQ(choices[0].opts[0].op, POLY_OPT_PADTO);
  ASSERT_EQ(choices[0].opts[1].op, POLY_OPT_GROUP);
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_INTERP, sizes, types, 3, POLY_TUNE_GENERIC, false, choices), 0
  );
  sizes[0] = -1;
  ASSERT_EQ(
      poly_tune_choices(POLY_DEVICE_CUDA, sizes, types, 3, POLY_TUNE_GENERIC, false, choices), 0
  );

  int saved = poly_get_tune();
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_WEAK, 1024);
  poly_set_tune(1);
  uint64_t one = poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CPU);
  uint64_t beam = poly_test_beam_cache_key(ctx, sink, 1, POLY_DEVICE_CPU);
  poly_set_tune(2);
  uint64_t two = poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CPU);
  uint64_t again = poly_test_beam_cache_key(ctx, sink, 1, POLY_DEVICE_CPU);
  poly_set_tune(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(one && two && beam && one != two && one != beam && beam == again);
  PASS();
}

TEST(codegen, beam_cache_key_covers_transcendental_policy) {
  int saved = poly_get_transcendental();
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_const_int(ctx, 1));
  poly_set_transcendental(1);
  uint64_t native = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
  poly_set_transcendental(2);
  uint64_t forced = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
  poly_set_transcendental(1);
  uint64_t restored = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
  poly_set_transcendental(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(native && forced && native != forced && restored == native);
  PASS();
}

TEST(codegen, beam_cache_key_covers_comparison_policy) {
  const char *previous = getenv("BEAM_COMPARE");
  char *saved = previous ? strdup(previous) : NULL;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  setenv("BEAM_COMPARE", "0", 1);
  uint64_t pinned = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
  uint64_t cpu = poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CPU);
  uint64_t cuda = poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CUDA);
  setenv("BEAM_COMPARE", "1", 1);
  uint64_t compared = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
  bool same = cpu && cuda && cpu == poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CPU) &&
              cuda == poly_test_beam_cache_key(ctx, sink, 0, POLY_DEVICE_CUDA);
  if (saved)
    setenv("BEAM_COMPARE", saved, 1);
  else
    unsetenv("BEAM_COMPARE");
  free(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(pinned != compared);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, beam_webgpu_comparison_cache_tracks_matvec_policy) {
  const char *keys[] = {"MV", "MV_BLOCKSIZE", "MV_THREADS_PER_ROW", "MV_ROWS_PER_THREAD"};
  char *saved[4];
  for (int i = 0; i < 4; i++) {
    saved[i] = getenv(keys[i]) ? strdup(getenv(keys[i])) : NULL;
    unsetenv(keys[i]);
  }
  int compare = poly_get_beam_compare();
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 384);
  bool ok = true;
  for (int enabled = 0; enabled <= 1; enabled++) {
    poly_set_beam_compare(enabled);
    uint64_t webgpu = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_WEBGPU);
    uint64_t cpu = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
    for (int i = 0; i < 4; i++) {
      setenv(keys[i], i ? "4" : "0", 1);
      uint64_t changed = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_WEBGPU);
      ok &= webgpu && cpu && changed && (enabled ? changed != webgpu : changed == webgpu);
      ok &= poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU) == cpu;
      setenv(keys[i], "", 1);
      uint64_t empty = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_WEBGPU);
      ok &= empty && (enabled ? empty != webgpu : empty == webgpu);
      ok &= poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU) == cpu;
      unsetenv(keys[i]);
      ok &= poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_WEBGPU) == webgpu;
    }
  }
  poly_set_beam_compare(compare);
  poly_ctx_destroy(ctx);
  for (int i = 0; i < 4; i++) {
    if (saved[i])
      setenv(keys[i], saved[i], 1);
    else
      unsetenv(keys[i]);
    free(saved[i]);
  }
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, beam_comparison_selects_valid_faster_schedule) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 128);
  PolyRewriteOpts opts = {.caps = poly_c_renderer_caps()};
  PolyOpt opt = {
      .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 2};
  PolyUOp *searched = poly_test_apply_opt(ctx, sink, opts.caps, opt);
  PolyUOp *heuristic = poly_apply_opts_heuristic_ex(ctx, sink, opts.caps);
  ASSERT_NOT_NULL(searched);
  ASSERT_NOT_NULL(heuristic);
  ASSERT_TRUE(searched != heuristic);
  /* Compile and execute both real kernels; replace only their timings so
   * selection and failed-candidate behavior are deterministic in ordinary CI. */
  ASSERT_TRUE(poly_test_beam_compare(ctx, sink, searched, opts, 400, 200) == heuristic);
  ASSERT_TRUE(poly_test_beam_compare(ctx, sink, searched, opts, 100, 200) == searched);
  ASSERT_TRUE(poly_test_beam_compare(ctx, sink, searched, opts, INFINITY, 200) == heuristic);
  ASSERT_TRUE(poly_test_beam_compare(ctx, sink, searched, opts, 100, INFINITY) == searched);
  ASSERT_TRUE(poly_test_beam_compare(ctx, sink, searched, opts, INFINITY, INFINITY) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, beam_search_rejects_failed_final_comparison) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 128);
  PolyUOp *result = poly_test_beam_search_rejected_comparison(ctx, sink);
  bool rejected = result == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(codegen, beam_cache_key_covers_graph_edges) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_const_int(ctx, 2), *b = poly_uop_const_int(ctx, 3);
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *left = poly_uop_alu2(ctx, POLY_OP_MUL, sum, a);
  PolyUOp *right = poly_uop_alu2(ctx, POLY_OP_MUL, sum, b);
  PolyUOp *x = poly_test_kernel_sink(ctx, &left, 1, "test");
  PolyUOp *y = poly_test_kernel_sink(ctx, &right, 1, "test");
  uint64_t xkey = poly_test_beam_cache_key(ctx, x, 1, POLY_DEVICE_CPU);
  uint64_t ykey = poly_test_beam_cache_key(ctx, y, 1, POLY_DEVICE_CPU);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(xkey != ykey);
  PASS();
}

TEST(codegen, beam_cache_key_ignores_tags_and_tag_only_sharing) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_const_int(ctx, 2), *b = poly_uop_const_int(ctx, 3);
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *tagged = poly_uop_tagged_arg(
      ctx, sum->op, sum->dtype, sum->src, sum->n_src, sum->arg, 91, poly_arg_str("debug")
  );
  PolyUOp *shared = poly_uop_alu2(ctx, POLY_OP_MUL, sum, sum);
  PolyUOp *split = poly_uop_alu2(ctx, POLY_OP_MUL, sum, tagged);
  PolyUOp *x = poly_test_kernel_sink(ctx, &shared, 1, "test");
  PolyUOp *y = poly_test_kernel_sink(ctx, &split, 1, "test");
  uint64_t xkey = poly_test_beam_cache_key(ctx, x, 1, POLY_DEVICE_CPU);
  uint64_t ykey = poly_test_beam_cache_key(ctx, y, 1, POLY_DEVICE_CPU);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(xkey != 0 && xkey == ykey);
  PASS();
}

TEST(codegen, beam_binary_identity_is_independent_of_temporary_path) {
  const char *source = "void test_call(void **args) { *(float *)args[0] = 7; }";
  PolyProgram *a = poly_compile_c(source, "test");
  PolyProgram *b = poly_compile_c(source, "test");
  int na = 0, nb = 0;
  uint8_t *ba = a ? poly_program_read_binary(a, &na) : NULL;
  uint8_t *bb = b ? poly_program_read_binary(b, &nb) : NULL;
  bool equal = ba && bb && na > 0 && na == nb && !memcmp(ba, bb, (size_t)na);
  free(ba);
  free(bb);
  poly_program_destroy(a);
  poly_program_destroy(b);
  ASSERT_TRUE(equal);
  PASS();
}

TEST(codegen, beam_cache_replays_long_history_and_rejects_truncation) {
  const PolyDevice devices[] = {
      POLY_DEVICE_CPU, POLY_DEVICE_CUDA, POLY_DEVICE_HIP, POLY_DEVICE_WEBGPU};
  for (int d = 0; d < 4; d++) {
    PolyDevice device = devices[d];
    char directory[] = "temp/beam-cache-test.XXXXXX";
    ASSERT_NOT_NULL(mkdtemp(directory));
    const char *previous = getenv("XDG_CACHE_HOME");
    char *saved = previous ? strdup(previous) : NULL;
    ASSERT_TRUE(!previous || saved);
    setenv("XDG_CACHE_HOME", directory, 1);
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_GLOBAL, 128), *result = sink;
    PolyOpt opt = {
        .op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 2};
    for (int i = 0; result && i < 7; i++)
      result = poly_test_apply_opt(ctx, result, (PolyRendererCaps){.device = "CPU"}, opt);
    char path[600] = {0};
    bool correct =
        result && result->arg.kernel_info->n_applied_opts == 7 &&
        poly_test_beam_cache_write(ctx, sink, result, 17, device, path, sizeof(path)) == 0;
    correct &= poly_test_beam_cache_read(ctx, sink, 17, device) == result;
    PolyCtx *other = poly_ctx_new();
    PolyUOp *other_sink = beam_action_sink(other, POLY_AXIS_GLOBAL, 128);
    other_sink = poly_uop_tagged_arg(
        other, other_sink->op, other_sink->dtype, other_sink->src, other_sink->n_src,
        other_sink->arg, 99, poly_arg_str("diagnostic")
    );
    PolyUOp *replayed = poly_test_beam_cache_read(other, other_sink, 17, device);
    correct &= replayed && replayed->arg.kernel_info->n_applied_opts == 7;
    size_t original_size = 0, replayed_size = 0;
    uint8_t *original_key = poly_uop_key(ctx, result, &original_size);
    uint8_t *replayed_key = poly_uop_key(other, replayed, &replayed_size);
    correct &= original_key && replayed_key && original_size == replayed_size &&
               !memcmp(original_key, replayed_key, original_size);
    free(original_key);
    free(replayed_key);
    poly_ctx_destroy(other);
    /* A colliding filename must not bypass the stored full-key comparison. */
    FILE *collision = path[0] ? fopen(path, "r+b") : NULL;
    if (collision) {
      correct &= fseek(collision, 5 * sizeof(uint32_t), SEEK_SET) == 0;
      int byte = fgetc(collision);
      correct &= byte != EOF && fseek(collision, -1, SEEK_CUR) == 0;
      correct &= fputc(byte ^ 1, collision) != EOF;
      fclose(collision);
    }
    correct &= collision != NULL && poly_test_beam_cache_read(ctx, sink, 17, device) == NULL;
    FILE *file = path[0] ? fopen(path, "wb") : NULL;
    if (file) {
      fputc(0, file);
      fclose(file);
    }
    correct &= file != NULL && poly_test_beam_cache_read(ctx, sink, 17, device) == NULL;
    correct &= sink->arg.kernel_info->n_applied_opts == 0;
    poly_ctx_destroy(ctx);
    if (path[0]) remove(path);
    char subdir[600];
    snprintf(subdir, sizeof(subdir), "%s/polygrad/beam", directory);
    rmdir(subdir);
    snprintf(subdir, sizeof(subdir), "%s/polygrad", directory);
    rmdir(subdir);
    rmdir(directory);
    if (saved)
      setenv("XDG_CACHE_HOME", saved, 1);
    else
      unsetenv("XDG_CACHE_HOME");
    free(saved);
    ASSERT_TRUE(correct);
  }
  PASS();
}

TEST(codegen, beam_time_call_owns_binary_and_program_without_runtime_cache) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = beam_action_sink(ctx, POLY_AXIS_WEAK, 8);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 8, 0);
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  PolyRunner runner;
  ASSERT_INT_EQ(poly_time_call_prepare(ctx, call, POLY_DEVICE_CPU, &runner), 0);
  ASSERT_NOT_NULL(runner.compiled_binary);
  ASSERT_INT_EQ(runner.compiled_binary->op, POLY_OP_BINARY);
  ASSERT_INT_EQ(poly_runtime_cache_len(ctx), 0);
  ASSERT_INT_EQ(poly_to_program_cache_len(ctx), 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  float values[8] = {0};
  void *args[] = {values};
  double time = poly_time_call(&runner, POLY_DEVICE_CPU, args, 1, NULL, 0, 3, INFINITY, 65536);
  bool correct = isfinite(time) && !runner.wait;
  for (int i = 0; i < 8; i++)
    correct &= values[i] == (float)i;
  poly_time_call_finish(ctx, &runner, POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}
#endif

TEST(codegen, c_render_parameter_inventory_is_not_fixed_at_64) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *params[65];
  for (int i = 0; i < 65; i++) {
    PolyParamArg arg = {.slot = i, .addrspace = POLY_ADDR_GLOBAL};
    params[i] = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&arg));
  }
  char *source = poly_render_c(ctx, params, 65, "many_params");
  bool accepted = source && strstr(source, "data64");
  free(source);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(accepted);
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST(codegen, cuda_render_parameter_inventory_is_not_fixed_at_64) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *params[65];
  for (int i = 0; i < 65; i++) {
    PolyParamArg arg = {.slot = i, .addrspace = POLY_ADDR_GLOBAL};
    params[i] = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&arg));
  }
  char *source = poly_render_cuda(ctx, params, 65, "many_params", 1);
  ASSERT_NOT_NULL(source);
  ASSERT_NOT_NULL(strstr(source, "data64"));
  free(source);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, cuda_closes_all_nested_ranges) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  enum { N = 129 };
  PolyUOp *ops[2 * N + 1];
  ops[0] = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(2));
  for (int i = 1; i <= N; i++)
    ops[i] = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, ops[0], poly_arg_range(i, POLY_AXIS_LOOP));
  for (int i = 1; i <= N; i++)
    ops[N + i] =
        poly_uop2(ctx, POLY_OP_END, POLY_VOID, ops[N + i - 1], ops[N + 1 - i], poly_arg_none());
  char *source = poly_render_cuda(ctx, ops, 2 * N + 1, "nested", 1);
  ASSERT_NOT_NULL(source);
  int depth = 0, loops = 0;
  for (char *p = source; *p; p++) {
    depth += (*p == '{') - (*p == '}');
    loops += strncmp(p, "for (", 5) == 0;
  }
  free(source);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(loops, N);
  ASSERT_INT_EQ(depth, 0);
  PASS();
}

TEST(codegen, cuda_render_failure_releases_owned_scratch) {
  /* C cleanup for CStyleLanguage._render's rejected WMMA. Include a named
   * parameter so failure must release both parameter strings and scratch. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *param = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&arg));
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_WMMA, POLY_FLOAT32, poly_arg_none());
  PolyUOp *ops[] = {param, invalid};
  char *failed = poly_render_cuda(ctx, ops, 2, "rejected", 1);
  bool rejected = !failed;
  free(failed);
  PolyUOp *args[] = {NULL, shape};
  PolyUOp index = {.op = POLY_OP_INDEX, .dtype = POLY_FLOAT32, .src = args, .n_src = 2};
  ops[1] = &index;
  ASSERT_TRUE(poly_render_cuda(ctx, ops, 2, "missing_operand", 1) == NULL);
  ops[1] = NULL;
  ASSERT_TRUE(poly_render_cuda(ctx, ops, 2, "missing_node", 1) == NULL);
  char *retry = poly_render_cuda(ctx, ops, 1, "retry", 1);
  bool recovered = retry && strstr(retry, "__launch_bounds__(1) retry(");
  free(retry);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected && recovered);
  PASS();
}
#endif

static uint64_t topology_fnv_bytes(uint64_t h, const void *data, size_t n) {
  const uint8_t *bytes = (const uint8_t *)data;
  for (size_t i = 0; i < n; i++) {
    h ^= bytes[i];
    h *= UINT64_C(1099511628211);
  }
  return h;
}

static uint64_t topology_fnv_u32(uint64_t h, uint32_t value) {
  for (int i = 0; i < 4; i++) {
    uint8_t byte = (uint8_t)(value >> (i * 8));
    h = topology_fnv_bytes(h, &byte, 1);
  }
  return h;
}

static uint64_t topology_fnv_u64(uint64_t h, uint64_t value) {
  for (int i = 0; i < 8; i++) {
    uint8_t byte = (uint8_t)(value >> (i * 8));
    h = topology_fnv_bytes(h, &byte, 1);
  }
  return h;
}

/* Cross-language structural fingerprint used by the pinned direct-UOp
 * transcendental probes. PARAM shape/metadata is intentionally excluded:
 * PG-PARITY-002 tracks that independent vocabulary migration. */
static uint64_t normalized_topology_fingerprint(
    PolyCtx *ctx,
    PolyUOp **topo,
    int n_topo,
    PolyUOp *root
) {
  uint64_t *hashes = calloc((size_t)n_topo, sizeof(*hashes));
  if (!hashes) return 0;
  uint64_t root_hash = 0;
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    PolyDType scalar = u->dtype;
    uint8_t category = poly_dtype_eq(scalar, POLY_BOOL)   ? 1
                       : poly_dtype_is_unsigned(scalar)   ? 3
                       : poly_dtype_is_int(scalar)        ? 2
                       : poly_dtype_is_float(scalar)      ? 4
                       : poly_dtype_eq(scalar, POLY_VOID) ? 5
                                                          : 0;
    uint64_t h = UINT64_C(1469598103934665603);
    const char *op_name = poly_op_name(u->op);
    h = topology_fnv_bytes(h, op_name, strlen(op_name) + 1);
    h = topology_fnv_bytes(h, &category, 1);
    uint8_t bits = (uint8_t)scalar.bitsize;
    h = topology_fnv_bytes(h, &bits, 1);
    h = topology_fnv_u32(h, (uint32_t)poly_uop_max_numel(ctx, u));

    uint8_t arg_tag = 0;
    uint64_t arg_value = 0;
    if (u->op == POLY_OP_CONST) {
      if (category == 4 && u->arg.kind == POLY_ARG_FLOAT) {
        arg_tag = 2;
        if (isnan(u->arg.f)) {
          arg_value = scalar.bitsize == 64 ? UINT64_C(0x7ff8000000000000) : UINT64_C(0x7fc00000);
        } else if (scalar.bitsize == 64) {
          memcpy(&arg_value, &u->arg.f, sizeof(arg_value));
        } else {
          float value = (float)u->arg.f;
          uint32_t value_bits = 0;
          memcpy(&value_bits, &value, sizeof(value_bits));
          arg_value = value_bits;
        }
      } else if (category == 1 && u->arg.kind == POLY_ARG_BOOL) {
        arg_tag = 3;
        arg_value = u->arg.b ? 1 : 0;
      } else if (u->arg.kind == POLY_ARG_INT || u->arg.kind == POLY_ARG_BIGINT) {
        arg_tag = 1;
        arg_value = poly_arg_integer_to_u64_mod(u->arg);
        if (scalar.bitsize > 0 && scalar.bitsize < 64)
          arg_value &= (UINT64_C(1) << scalar.bitsize) - 1;
      }
    }
    h = topology_fnv_bytes(h, &arg_tag, 1);
    h = topology_fnv_u64(h, arg_value);

    int n_src = u->op == POLY_OP_PARAM ? 0 : u->n_src;
    h = topology_fnv_u32(h, (uint32_t)n_src);
    for (int s = 0; s < n_src; s++) {
      uint64_t child_hash = 0;
      for (int j = 0; j < i; j++) {
        if (topo[j] == u->src[s]) {
          child_hash = hashes[j];
          break;
        }
      }
      h = topology_fnv_u64(h, child_hash);
    }
    hashes[i] = h;
    if (u == root) root_hash = h;
  }
  free(hashes);
  return root_hash;
}

/* Helper: build c[i] = a[i] OP b[i] kernel IR */

typedef struct {
  PolyCtx *ctx;
  PolyUOp *sink;
  int n; /* loop bound */
} VecKernel;

/* Current Tinygrad final programs use scalar PARAM(dtype, shape, ParamArg),
 * never pointer-typed PARAM(arg=slot). */
static PolyUOp *program_param(PolyCtx *ctx, PolyDType dtype, int64_t numel, int slot) {
  PolyUOp *shape = poly_uop_const_int(ctx, numel);
  PolyParamArg arg = {
      .slot = slot,
      .dtype = dtype,
      .addrspace = POLY_ADDR_GLOBAL,
  };
  return poly_uop1(ctx, POLY_OP_PARAM, dtype, shape, poly_arg_param(&arg));
}

static VecKernel make_vec_binop(PolyOps alu_op, int n) {
  PolyCtx *ctx = poly_ctx_new();
  /* Current UOp.placeholder/rangeify.debuf form: scalar PARAM values carry
   * storage extent in src[0] and ABI identity in ParamArg.slot. */
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(n));
  PolyParamArg args[3] = {
      {.slot = 0, .addrspace = POLY_ADDR_GLOBAL},
      {.slot = 1, .addrspace = POLY_ADDR_GLOBAL},
      {.slot = 2, .addrspace = POLY_ADDR_GLOBAL},
  };
  PolyUOp *p0 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&args[0]));
  PolyUOp *p1 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&args[1]));
  PolyUOp *p2 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&args[2]));

  /* loop: for Lidx0 in range(n) */
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(n));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_WEAK));

  /* index into buffers */
  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, range, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());
  PolyUOp *idx2 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p2, range, poly_arg_none());

  /* load */
  PolyUOp *load0 = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *load1 = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx1, poly_arg_none());

  /* ALU */
  PolyUOp *alu = poly_uop2(ctx, alu_op, POLY_FLOAT32, load0, load1, poly_arg_none());

  /* store */
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx2, alu, poly_arg_none());

  /* end loop + sink */
  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  /* Current Tinygrad to_program requires KernelInfo on compilable SINKs. */
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "test");

  return (VecKernel){ctx, sink, n};
}

static int count_lin_ops(PolyUOp **lin, int n, PolyOps op) {
  int c = 0;
  for (int i = 0; i < n; i++)
    if (lin[i]->op == op) c++;
  return c;
}

static int count_reg_storage_ops(PolyUOp **lin, int n) {
  int c = 0;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = lin[i];
    if (u->op == POLY_OP_BUFFER && u->arg.kind == POLY_ARG_PARAM && u->arg.param &&
        u->arg.param->addrspace == POLY_ADDR_REG)
      c++;
  }
  return c;
}

static int count_special_named(PolyUOp **lin, int n, const char *name) {
  int c = 0;
  for (int i = 0; i < n; i++) {
    if (lin[i]->op == POLY_OP_SPECIAL && lin[i]->arg.str && strcmp(lin[i]->arg.str, name) == 0) c++;
  }
  return c;
}

static int64_t special_bound_hi_named(PolyUOp **lin, int n, const char *name) {
  for (int i = 0; i < n; i++) {
    if (lin[i]->op != POLY_OP_SPECIAL || !lin[i]->arg.str || strcmp(lin[i]->arg.str, name) != 0 ||
        lin[i]->n_src <= 0)
      continue;
    int64_t lo = 0, hi = 0;
    poly_uop_minmax(NULL, lin[i]->src[0], &lo, &hi);
    return hi;
  }
  return -1;
}

static VecKernel make_vec_copy_with_weak_index_expr(int n) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_FLOAT32, n, 0);
  PolyUOp *p1 = program_param(ctx, POLY_FLOAT32, n, 1);

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(n));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_LOOP));

  /* tinygrad carries address expressions as weakint through most of codegen,
   * then pm_lower_weak narrows them to a concrete integer dtype. This
   * test mirrors that path; explicit user casts to int64 are intentionally not
   * stripped by tinygrad and are not part of this invariant. */
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *addr = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, range, zero, poly_arg_none());

  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, addr, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());
  PolyUOp *load0 = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx1, load0, poly_arg_none());

  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());
  return (VecKernel){ctx, sink, n};
}

static bool subtree_has_i64_dtype(PolyUOp *u) {
  if (!u) return false;
  PolyDType scalar = u->dtype;
  if (poly_dtype_is_int(scalar) && scalar.bitsize == 64) return true;
  for (int i = 0; i < u->n_src; i++)
    if (subtree_has_i64_dtype(u->src[i])) return true;
  return false;
}

static int count_indexes_with_i64_addr(PolyUOp **nodes, int n) {
  int bad = 0;
  for (int i = 0; i < n; i++) {
    if (nodes[i]->op != POLY_OP_INDEX || nodes[i]->n_src < 2) continue;
    if (subtree_has_i64_dtype(nodes[i]->src[1])) bad++;
    if (nodes[i]->n_src >= 3 && subtree_has_i64_dtype(nodes[i]->src[2])) bad++;
  }
  return bad;
}

static PolyUOp *make_shaped_f32_buf(PolyCtx *ctx, const int64_t *shape, int ndim) {
  int64_t numel = 1;
  for (int i = 0; i < ndim; i++)
    numel *= shape[i];
  PolyUOp *buf = poly_uop_buffer_f32(ctx, numel);
  return ndim > 1 ? poly_uop_reshape(ctx, buf, (int64_t *)shape, ndim) : buf;
}

static int wgsl_workgroup_product(const char *wgsl, int dims[3]) {
  dims[0] = dims[1] = dims[2] = 1;
  const char *p = strstr(wgsl, "@workgroup_size(");
  if (!p) return 1;
  p += strlen("@workgroup_size(");
  for (int i = 0; i < 3 && *p; i++) {
    dims[i] = atoi(p);
    const char *comma = strchr(p, ',');
    const char *close = strchr(p, ')');
    if (!comma || (close && close < comma)) break;
    p = comma + 1;
  }
  return dims[0] * dims[1] * dims[2];
}

/* Linearizer tests */

TEST(codegen, linearize_order) {
  VecKernel k = make_vec_binop(POLY_OP_ADD, 10);
  int n;
  PolyUOp **lin = poly_linearize(k.ctx, k.sink, &n);

  ASSERT_TRUE(n >= 6);
  ASSERT_INT_EQ(count_lin_ops(lin, n, POLY_OP_PARAM), 3);

  /* SINK should be last */
  ASSERT_TRUE(lin[n - 1]->op == POLY_OP_SINK);

  /* END should come just before SINK */
  ASSERT_TRUE(lin[n - 2]->op == POLY_OP_END);

  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, linearize_deps) {
  /* Verify: every UOp's sources appear before it in the linearized list */
  VecKernel k = make_vec_binop(POLY_OP_ADD, 10);
  int n;
  PolyUOp **lin = poly_linearize(k.ctx, k.sink, &n);

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < lin[i]->n_src; j++) {
      PolyUOp *src = lin[i]->src[j];
      bool found = false;
      for (int k = 0; k < i; k++) {
        if (lin[k] == src) {
          found = true;
          break;
        }
      }
      ASSERT_TRUE(found);
    }
  }

  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, split_ends_preserves_nested_end_backedge) {
  /* Pinned do_split_ends excludes void backedges from range collection,
   * then reattaches them. An inner END is an effect, not a removable range. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(3, POLY_AXIS_LOOP));
  PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *outer_body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_str("outer"));
  PolyUOp *inner_srcs[2] = {body, range};
  PolyUOp *inner = poly_uop(ctx, POLY_OP_END, POLY_VOID, inner_srcs, 2, poly_arg_none());
  PolyUOp *outer_srcs[2] = {outer_body, inner};
  PolyUOp *outer = poly_uop(ctx, POLY_OP_END, POLY_VOID, outer_srcs, 2, poly_arg_none());

  PolyUOp *rewritten = poly_graph_rewrite(ctx, outer, poly_pm_split_ends());
  ASSERT_PTR_EQ(rewritten, outer);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, dependent_range_executes_inner_then_outer_store) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_program_param(ctx, POLY_INT32, 16, 0);
  PolyUOp *row = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOOP);
  PolyUOp *col =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, row, poly_arg_range(1, POLY_AXIS_LOOP));
  PolyUOp *base = poly_uop_mul(ctx, row, poly_uop_const_int(ctx, 4));
  PolyUOp *idx = poly_uop_add(ctx, base, col);
  PolyUOp *value = poly_uop_cast(
      ctx, poly_uop_add(ctx, poly_uop_mul(ctx, row, poly_uop_const_int(ctx, 10)), col), POLY_INT32
  );
  PolyUOp *store = poly_uop_store(ctx, poly_uop_index(ctx, out, &idx, 1), value);
  PolyUOp *done = poly_uop_end(ctx, store, &col, 1);
  /* The diagonal write must still execute inside row, after its possibly
   * empty inner loop. Prematurely closing row makes this graph invalid. */
  PolyUOp *diagonal = poly_uop_add(ctx, base, row);
  PolyUOp *finish = poly_uop_store(
      ctx, poly_uop_index(ctx, poly_uop_after(ctx, out, done), &diagonal, 1),
      poly_uop_cast(ctx, poly_uop_const_int(ctx, 99), POLY_INT32)
  );
  PolyUOp *end = poly_uop_end(ctx, finish, &row, 1);
  PolyKernelInfo info = {.name = "dependent_range", .has_opts_to_apply = true};
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_kernel_info(&info));
  PolyUOp *lowered = poly_full_rewrite_to_sink_ex(
      ctx, sink, (PolyRewriteOpts){.caps = poly_c_renderer_caps(), .optimize = true}
  );
  int count = 0;
  PolyUOp **linear = lowered ? poly_do_linearize(ctx, lowered, &count) : NULL;
  char *source = linear ? poly_render_c(ctx, linear, count, "dependent_range") : NULL;
  PolyProgram *program = source ? poly_compile_c(source, "dependent_range") : NULL;
  bool correct = program != NULL;
  int32_t values[16];
  for (int i = 0; i < 16; i++)
    values[i] = -1;
  if (program) {
    void *args[] = {values};
    poly_program_call(program, args, 1);
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        correct &= values[4 * i + j] == (j < i ? 10 * i + j : j == i ? 99 : -1);
    poly_program_destroy(program);
  }
  free(source);
  free(linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, split_ends_retains_ranges_still_active_in_dependency) {
  /* An arithmetic dependency on RANGE rebuilds exactly END(body, r). */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(3, POLY_AXIS_LOOP));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *active = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, range, one, poly_arg_none());
  PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_str("outer"));
  PolyUOp *end_srcs[2] = {body, active};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_srcs, 2, poly_arg_none());

  PolyUOp *rewritten = poly_graph_rewrite(ctx, end, poly_pm_split_ends());
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_END);
  ASSERT_INT_EQ(rewritten->n_src, 2);
  ASSERT_TRUE(rewritten->src[0] == body);
  ASSERT_TRUE(rewritten->src[1] == range);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, split_ends_preserves_predicate_and_effect_order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r0 = poly_uop_range(ctx, 2, 0, POLY_AXIS_LOOP);
  PolyUOp *r1 = poly_uop_range(ctx, 3, 1, POLY_AXIS_LOOP);
  PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *predicate = poly_uop_alu2(ctx, POLY_OP_CMPLT, r0, poly_uop_const_int(ctx, 1));
  PolyUOp *effect =
      poly_uop1(ctx, POLY_OP_NOOP, POLY_VOID, poly_uop_const_int(ctx, 7), poly_arg_none());
  PolyUOp *pred_end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, body, predicate, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, pred_end, poly_pm_split_ends()), pred_end);
  PolyUOp *effect_end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, body, effect, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, effect_end, poly_pm_split_ends()), effect_end);
  PolyUOp *src[] = {body, r1, predicate, r0, effect};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, src, 5, poly_arg_none());
  PolyUOp *inner = poly_uop2(ctx, POLY_OP_END, POLY_VOID, body, r1, poly_arg_none());
  inner = poly_uop2(ctx, POLY_OP_END, POLY_VOID, inner, r0, poly_arg_none());
  PolyUOp *expected_src[] = {inner, predicate, effect};
  PolyUOp *expected = poly_uop(ctx, POLY_OP_END, POLY_VOID, expected_src, 3, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, end, poly_pm_split_ends()), expected);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, split_ends_orders_full_range_arguments) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop_const_int(ctx, 3);
  int64_t high[] = {9}, low[] = {1, 0};
  PolyUOp *rhigh = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(7, POLY_AXIS_LOOP, high, 1)
  );
  PolyUOp *rlow = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range_ex(7, POLY_AXIS_LOOP, low, 2)
  );
  PolyUOp *rshort = poly_uop_range(ctx, 3, 7, POLY_AXIS_LOOP);
  PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *src[] = {body, rhigh, rlow, rshort};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, src, 4, poly_arg_none());
  PolyUOp *expected = poly_uop2(ctx, POLY_OP_END, POLY_VOID, body, rhigh, poly_arg_none());
  expected = poly_uop2(ctx, POLY_OP_END, POLY_VOID, expected, rlow, poly_arg_none());
  expected = poly_uop2(ctx, POLY_OP_END, POLY_VOID, expected, rshort, poly_arg_none());
  PolyUOp *actual = poly_graph_rewrite(ctx, end, poly_pm_split_ends());
  bool same = actual == expected;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(same);
  PASS();
}

TEST(codegen, split_ends_does_not_merge_sibling_effects) {
  /* tinygrad@2026-08-22/a9069c177a9d codegen/late/linearizer.py:87-95
   * rewrites END only; sibling effects remain separate SINK sources. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(3, POLY_AXIS_LOOP));
  PolyUOp *left = poly_uop0(ctx, POLY_OP_CUSTOM, POLY_VOID, poly_arg_str("left"));
  PolyUOp *right = poly_uop0(ctx, POLY_OP_CUSTOM, POLY_VOID, poly_arg_str("right"));
  PolyUOp *left_end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, left, range, poly_arg_none());
  PolyUOp *right_end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, right, range, poly_arg_none());
  PolyUOp *sink_src[2] = {left_end, right_end};
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sink_src, 2, poly_arg_none());

  PolyUOp *rewritten = poly_graph_rewrite(ctx, sink, poly_pm_split_ends());
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_SINK);
  ASSERT_INT_EQ(rewritten->n_src, 2);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_END);
  ASSERT_INT_EQ(rewritten->src[1]->op, POLY_OP_END);
  ASSERT_PTR_EQ(rewritten->src[0]->src[0], left);
  ASSERT_PTR_EQ(rewritten->src[1]->src[0], right);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_merge_shared_end) {
  /* Current rangeify PARAM/REDUCE form: two reductions over one RANGE share
   * one merged END while retaining distinct REG placeholders. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *eight = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyParamArg args[3] = {
      {.slot = 0, .addrspace = POLY_ADDR_GLOBAL},
      {.slot = 1, .addrspace = POLY_ADDR_GLOBAL},
      {.slot = 2, .addrspace = POLY_ADDR_GLOBAL},
  };
  PolyUOp *pin = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, eight, poly_arg_param(&args[0]));
  PolyUOp *pout0 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, one, poly_arg_param(&args[1]));
  PolyUOp *pout1 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, one, poly_arg_param(&args[2]));
  PolyUOp *r0 =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, eight, poly_arg_range(0, POLY_AXIS_REDUCE));

  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, pin, r0, poly_arg_none());
  PolyUOp *in_ld = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_idx, poly_arg_none());

  PolyUOp *red0_srcs[2] = {in_ld, r0};
  PolyUOp *red1_srcs[2] = {in_ld, r0};
  PolyUOp *sum =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, red0_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *mx =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, red1_srcs, 2, poly_arg_reduce(POLY_OP_MAX, 0));

  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *out0_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, pout0, zero, poly_arg_none());
  PolyUOp *out1_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, pout1, zero, poly_arg_none());
  PolyUOp *st0 = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out0_idx, sum, poly_arg_none());
  PolyUOp *st1 = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out1_idx, mx, poly_arg_none());
  PolyUOp *stores[2] = {st0, st1};
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, stores, 2, poly_arg_none());

  int n = 0;
  PolyRewriteOpts opts = {.optimize = false, .caps = poly_c_renderer_caps()};
  PolyUOp **lin = poly_test_full_rewrite_and_linearize_ex(ctx, sink, opts, &n);
  ASSERT_TRUE(n > 0);
  ASSERT_INT_EQ(count_reg_storage_ops(lin, n), 2);
  ASSERT_INT_EQ(count_lin_ops(lin, n, POLY_OP_END), 1);

  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_merge_applies_independent_groups_atomically) {
  /* Pinned tinygrad/codegen/__init__.py:190-208 collects every
   * mergeable END replacement and applies the complete substitution map once.
   * Two independent reduce-range groups catch the order-dependent failure
   * where rewriting the first group invalidates pointer keys in the second. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *r0 =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_REDUCE));
  PolyUOp *r1 =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(1, POLY_AXIS_REDUCE));
  PolyUOp *v0 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, r0, poly_arg_none());
  PolyUOp *v1 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, r1, poly_arg_none());
  PolyUOp *red_srcs0[2] = {v0, r0};
  PolyUOp *red_srcs1[2] = {v1, r1};
  PolyUOp *roots[4] = {
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, red_srcs0, 2, poly_arg_reduce(POLY_OP_ADD, 0)),
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, red_srcs0, 2, poly_arg_reduce(POLY_OP_MAX, 0)),
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, red_srcs1, 2, poly_arg_reduce(POLY_OP_ADD, 0)),
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, red_srcs1, 2, poly_arg_reduce(POLY_OP_MAX, 0)),
  };
  PolyUOp *sink = poly_uop_sink(ctx, roots, 4);
  PolyUOp *rewritten = poly_apply_pm_reduce(ctx, sink);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  int n_end = 0, n_group = 0, n_range = 0;
  for (int i = 0; i < n_topo; i++) {
    n_end += topo[i]->op == POLY_OP_END;
    n_group += topo[i]->op == POLY_OP_AFTER && topo[i]->src[0]->op == POLY_OP_STACK &&
               !topo[i]->src[0]->n_src;
    n_range += topo[i]->op == POLY_OP_RANGE;
    if (topo[i]->op == POLY_OP_END) {
      ASSERT_INT_EQ(topo[i]->n_src, 2);
      ASSERT_INT_EQ(topo[i]->src[0]->op, POLY_OP_AFTER);
      ASSERT_INT_EQ(topo[i]->src[0]->src[0]->op, POLY_OP_STACK);
      ASSERT_INT_EQ(topo[i]->src[0]->src[0]->n_src, 0);
      ASSERT_INT_EQ(topo[i]->src[0]->n_src, 3);
      ASSERT_INT_EQ(topo[i]->src[1]->op, POLY_OP_RANGE);
    }
  }
  ASSERT_INT_EQ(n_end, 2);
  ASSERT_INT_EQ(n_group, 2);
  ASSERT_INT_EQ(n_range, 2);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_merge_cloned_context_preserves_wide_metadata) {
  /* Pinned codegen/__init__.py:190-208 clones a shared reduction RANGE for a
   * second active-range context with one unrestricted
   * e.substitute(dict(zip(r, tr))).  The cloned path must retain every STACK
   * lane and the ancestor tag. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *r =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_REDUCE));
  PolyUOp *c0_bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *c1_bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(3));
  PolyUOp *c0 =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, c0_bound, poly_arg_range(1, POLY_AXIS_LOOP));
  PolyUOp *c1 =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, c1_bound, poly_arg_range(2, POLY_AXIS_LOOP));

  PolyUOp *simple_add = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, r, c0, poly_arg_none());
  PolyUOp *simple_cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, simple_add, poly_arg_none());
  PolyUOp *simple_srcs[2] = {simple_cast, r};
  PolyUOp *simple =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, simple_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));

  PolyUOp *wide_srcs[70];
  wide_srcs[0] = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, r, c1, poly_arg_none());
  for (int i = 1; i < 70; i++)
    wide_srcs[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i));
  PolyDType wide_dtype = POLY_WEAKINT;
  PolyUOp *wide = poly_uop_tagged_arg(
      ctx, POLY_OP_STACK, wide_dtype, wide_srcs, 70, poly_arg_none(), 77,
      poly_arg_str("wide-survives")
  );
  PolyUOp *wide_reduce_srcs[2] = {wide, r};
  PolyUOp *wide_reduce = poly_uop(
      ctx, POLY_OP_REDUCE, wide_dtype, wide_reduce_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *roots[2] = {simple, wide_reduce};
  PolyUOp *out = poly_apply_pm_reduce(ctx, poly_uop_sink(ctx, roots, 2));
  ASSERT_NOT_NULL(out);

  int n_topo = 0, tagged_wide = 0, max_axis = -1;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n_topo);
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_RANGE && u->arg.kind == POLY_ARG_RANGE &&
        poly_range_axis_id(u->arg) > max_axis)
      max_axis = (int)poly_range_axis_id(u->arg);
    if (u->op != POLY_OP_STACK || u->tag != 77) continue;
    tagged_wide++;
    ASSERT_INT_EQ(u->n_src, 70);
    ASSERT_INT_EQ(u->tag_arg.kind, POLY_ARG_STRING);
    ASSERT_STR_EQ(u->tag_arg.str, "wide-survives");
  }
  ASSERT_INT_EQ(tagged_wide, 1);
  ASSERT_TRUE(max_axis >= 3);

  poly_ctx_destroy(ctx);
  PASS();
}

/* Scalar IR loop count is independent of Tensor's maximum shape rank. */
static PolyUOp *reduce_test_ranges(PolyCtx *ctx, int n_reduce, int n_outer) {
  PolyUOp *src[1 + 80];
  PolyUOp *value = NULL;
  for (int i = 0; i < n_reduce + n_outer; i++) {
    PolyUOp *r = poly_uop_range(ctx, 2, i, i < n_reduce ? POLY_AXIS_REDUCE : POLY_AXIS_LOOP);
    if (i < n_reduce) src[i + 1] = r;
    PolyUOp *v = poly_uop_cast(ctx, r, POLY_INT32);
    value = value ? poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, value, v, poly_arg_none()) : v;
  }
  src[0] = value;
  PolyUOp *red =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_INT32, src, n_reduce + 1, poly_arg_reduce(POLY_OP_ADD, 0));
  return poly_apply_pm_reduce(ctx, poly_uop_sink(ctx, &red, 1));
}

TEST(codegen, reduce_ranges_have_one_tagged_end) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = reduce_test_ranges(ctx, 2, 0);
  ASSERT_NOT_NULL(out);
  int n = 0, ends = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_END) continue;
    ends++;
    ASSERT_INT_EQ(u->n_src, 3);
    ASSERT_INT_EQ(u->src[0]->op, POLY_OP_STORE);
    ASSERT_INT_EQ(u->tag_arg.kind, POLY_ARG_STRING);
    ASSERT_STR_EQ(u->tag_arg.str, "mergeable");
    for (int j = 1; j < 3; j++)
      ASSERT_INT_EQ(poly_range_axis_id(u->src[j]->arg), j - 1);
  }
  ASSERT_INT_EQ(ends, 1);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_weak_input_accumulates_in_strong_storage_dtype) {
  PolyDType dtypes[] = {POLY_WEAKINT, POLY_WEAKFLOAT};
  PolyOps ops[] = {POLY_OP_ADD, POLY_OP_MUL, POLY_OP_MAX};
  for (int d = 0; d < 2; d++)
    for (int op = 0; op < 3; op++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *r = poly_uop_range(ctx, 2, 0, POLY_AXIS_REDUCE);
      PolyUOp *src[] = {poly_uop_cast(ctx, r, dtypes[d]), r};
      PolyUOp *red = poly_uop(ctx, POLY_OP_REDUCE, dtypes[d], src, 2, poly_arg_reduce(ops[op], 0));
      PolyUOp *out = poly_apply_pm_reduce(ctx, poly_uop_sink(ctx, &red, 1));
      ASSERT_NOT_NULL(out);
      int n = 0, updates = 0;
      PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
      for (int i = 0; i < n; i++) {
        PolyUOp *u = topo[i];
        if (u->op != POLY_OP_STORE || u->src[1]->op != ops[op]) continue;
        updates++;
        ASSERT_TRUE(poly_dtype_eq(u->src[1]->dtype, poly_dtype_strong(dtypes[d])));
        ASSERT_TRUE(poly_dtype_eq(u->src[0]->dtype, u->src[1]->dtype));
      }
      ASSERT_INT_EQ(updates, 1);
      poly_ctx_destroy(ctx);
    }
  PASS();
}

TEST(codegen, reduce_loop_count_exceeds_tensor_rank) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = reduce_test_ranges(ctx, POLY_MAX_DIMS + 1, 0);
  ASSERT_NOT_NULL(out);
  int n = 0, ends = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
  for (int i = 0; i < n; i++) {
    if (topo[i]->op != POLY_OP_END) continue;
    ends++;
    ASSERT_INT_EQ(topo[i]->n_src, POLY_MAX_DIMS + 2);
  }
  ASSERT_INT_EQ(ends, 1);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_initializer_does_not_reopen_staged_ranges) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_range(ctx, 3, 0, POLY_AXIS_LOOP);
  PolyUOp *y = poly_uop_range(ctx, 3, 1, POLY_AXIS_LOOP);
  PolyUOp *stage = poly_uop2(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, poly_uop_cast(ctx, x, POLY_FLOAT32), x,
      poly_arg_bufferize_opts(NULL, POLY_ADDR_LOCAL, false)
  );
  PolyUOp *v = poly_uop_index(ctx, stage, &y, 1);
  PolyUOp *red =
      poly_uop2(ctx, POLY_OP_REDUCE, POLY_FLOAT32, v, y, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *out = poly_apply_pm_reduce(ctx, red);
  int n = 0, init = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, out, &n);
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_STORE && u->src[1]->op == POLY_OP_CONST && u->src[0]->op == POLY_OP_BUFFER)
      init++;
  }
  poly_uop_toposort_free(topo);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(init, 1);
  PASS();
}

TEST(codegen, reduce_initialization_preserves_all_outer_ranges) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = reduce_test_ranges(ctx, 1, 65);
  ASSERT_NOT_NULL(out);
  int n = 0, initializers = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_STORE || u->src[1]->op != POLY_OP_CONST) continue;
    initializers++;
    ASSERT_INT_EQ(u->src[0]->op, POLY_OP_AFTER);
    ASSERT_INT_EQ(u->src[0]->n_src, 66);
    for (int j = 1; j < 66; j++)
      ASSERT_INT_EQ(poly_range_axis_id(u->src[0]->src[j]->arg), j);
  }
  ASSERT_INT_EQ(initializers, 1);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_merge_discovers_tagged_ends_without_registration) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 2, 0, POLY_AXIS_REDUCE);
  PolyUOp *v = poly_uop_cast(ctx, r, POLY_INT32);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyUOp *roots[2];
  for (int i = 0; i < 2; i++) {
    PolyUOp *body =
        poly_uop2(ctx, i ? POLY_OP_MUL : POLY_OP_ADD, POLY_INT32, v, one, poly_arg_none());
    PolyUOp *src[] = {body, r};
    roots[i] = poly_uop_tagged_arg(
        ctx, POLY_OP_END, POLY_VOID, src, 2, poly_arg_none(), 0, poly_arg_str("mergeable")
    );
  }
  PolyUOp *out = poly_apply_pm_reduce(ctx, poly_uop_sink(ctx, roots, 2));
  ASSERT_NOT_NULL(out);
  int n = 0, ends = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
  for (int i = 0; i < n; i++) {
    if (topo[i]->op != POLY_OP_END) continue;
    ends++;
    ASSERT_INT_EQ(topo[i]->src[0]->op, POLY_OP_AFTER);
    ASSERT_INT_EQ(topo[i]->src[0]->src[0]->op, POLY_OP_STACK);
    ASSERT_INT_EQ(topo[i]->src[0]->src[0]->n_src, 0);
    ASSERT_INT_EQ(topo[i]->src[0]->n_src, 3);
    ASSERT_TRUE(topo[i]->src[1] == r);
  }
  ASSERT_INT_EQ(ends, 1);
  ASSERT_TRUE(poly_apply_pm_reduce(ctx, out) == out);
  poly_ctx_destroy(ctx);
  PASS();
}

/* The two active-range sets agree through64 entries and differ at65. */
static PolyUOp *reduce_test_context_ends(PolyCtx *ctx) {
  int64_t extra[] = {91, 92};
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *r = poly_uop_tagged_arg(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, &bound, 1, poly_arg_range_ex(0, POLY_AXIS_REDUCE, extra, 2),
      17, poly_arg_str("range-metadata")
  );
  PolyUOp *shared = poly_uop_cast(ctx, r, POLY_INT32);
  for (int i = 1; i <= 64; i++) {
    PolyUOp *v = poly_uop_cast(ctx, poly_uop_range(ctx, 2, i, POLY_AXIS_LOOP), POLY_INT32);
    shared = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, shared, v, poly_arg_none());
  }
  PolyUOp *ends[2];
  for (int i = 0; i < 2; i++) {
    PolyUOp *v = poly_uop_cast(ctx, poly_uop_range(ctx, 2, 65 + i, POLY_AXIS_LOOP), POLY_INT32);
    PolyUOp *body = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, shared, v, poly_arg_none());
    PolyUOp *src[] = {body, r};
    ends[i] = poly_uop_tagged_arg(
        ctx, POLY_OP_END, POLY_VOID, src, 2, poly_arg_none(), 0, poly_arg_str("mergeable")
    );
  }
  return poly_uop_sink(ctx, ends, 2);
}

TEST(codegen, reduce_merge_preserves_large_contexts_and_range_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_apply_pm_reduce(ctx, reduce_test_context_ends(ctx));
  ASSERT_NOT_NULL(out);
  int n = 0, ends = 0, cloned = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_END) continue;
    ends++;
    ASSERT_INT_EQ(u->src[0]->op, POLY_OP_ADD);
    PolyUOp *r = u->src[1];
    ASSERT_INT_EQ(r->tag, 17);
    ASSERT_STR_EQ(r->tag_arg.str, "range-metadata");
    ASSERT_INT_EQ(poly_range_n_extra(r->arg), 2);
    ASSERT_INT_EQ(poly_range_extra(r->arg)[0], 91);
    ASSERT_INT_EQ(poly_range_extra(r->arg)[1], 92);
    int64_t axis = poly_range_axis_id(r->arg);
    ASSERT_TRUE(axis == 0 || axis == 67);
    cloned += axis == 67;
    PolyUOp *active[66];
    ASSERT_INT_EQ(poly_uop_ranges(ctx, u, active, 66), 65);
  }
  ASSERT_INT_EQ(ends, 2);
  ASSERT_INT_EQ(cloned, 1);
  ASSERT_TRUE(poly_apply_pm_reduce(ctx, out) == out);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_scratch_failure_does_not_publish_partial_graph) {
  for (int kind = 0; kind < 2; kind++) {
    int failures = 0;
    bool completed = false;
    for (int allocation = 0; allocation < 32; allocation++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *sink = kind ? reduce_test_context_ends(ctx) : NULL;
      poly_test_reduce_alloc_fail_after(allocation);
      PolyUOp *out = kind ? poly_apply_pm_reduce(ctx, sink) : reduce_test_ranges(ctx, 2, 0);
      poly_test_reduce_alloc_fail_after(-1);
      if (out)
        completed = true;
      else
        failures++;
      if (sink)
        ASSERT_NOT_NULL(poly_apply_pm_reduce(ctx, sink));
      else
        ASSERT_NOT_NULL(reduce_test_ranges(ctx, 2, 0));
      poly_ctx_destroy(ctx);
      if (completed) break;
    }
    ASSERT_TRUE(completed);
    ASSERT_TRUE(failures > 0);
  }
  PASS();
}

TEST(codegen, reduce_accumulator_uses_tinygrad_placeholder_topology) {
  /* Current codegen/__init__.py:210-220 and uop/ops.py:1138-1150 create
   * placeholder_like directly as scalar storage with flattened shape. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_REDUCE));
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, range, poly_arg_none());
  PolyUOp *reduce_srcs[2] = {value, range};
  PolyUOp *reduce =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_INT32, reduce_srcs, 2, poly_arg_reduce(POLY_OP_MAX, 0));
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, reduce, poly_arg_none());
  PolyUOp *rewritten = poly_apply_pm_reduce(ctx, sink);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  PolyUOp *acc = NULL;
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_BUFFER && u->arg.kind == POLY_ARG_PARAM && u->arg.param &&
        u->arg.param->addrspace == POLY_ADDR_REG)
      acc = u;
  }
  ASSERT_NOT_NULL(acc);
  ASSERT_TRUE(poly_dtype_eq(acc->dtype, POLY_INT32));
  ASSERT_INT_EQ(acc->arg.kind, POLY_ARG_PARAM);
  ASSERT_NOT_NULL(acc->arg.param);
  ASSERT_INT_EQ(acc->arg.param->slot, 0);
  ASSERT_INT_EQ(acc->arg.param->addrspace, POLY_ADDR_REG);
  ASSERT_INT_EQ(acc->n_src, 1);
  ASSERT_INT_EQ(acc->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(acc->src[0]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(acc->src[0]->arg.i, 1);

  int accumulator_stores = 0;
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_STORE || u->n_src != 2 ||
        !(u->src[0] == acc || (u->src[0]->op == POLY_OP_AFTER && u->src[0]->src[0] == acc)))
      continue;
    accumulator_stores++;
  }
  ASSERT_INT_EQ(accumulator_stores, 2);

  /* Storage sizes stay weak through the final literal pass. */
  PolyRewriteOpts opts = {
      .optimize = false,
  };
  opts.caps = poly_c_renderer_caps();
  PolyUOp *final = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(final);
  int n_final = 0;
  PolyUOp **final_topo = poly_uop_toposort(ctx, final, &n_final);
  PolyUOp *final_acc = NULL;
  for (int i = 0; i < n_final; i++) {
    PolyUOp *u = final_topo[i];
    if (u->op == POLY_OP_BUFFER && u->arg.kind == POLY_ARG_PARAM && u->arg.param &&
        u->arg.param->addrspace == POLY_ADDR_REG)
      final_acc = u;
  }
  ASSERT_NOT_NULL(final_acc);
  ASSERT_INT_EQ(final_acc->n_src, 1);
  ASSERT_INT_EQ(final_acc->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(final_acc->src[0]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(final_acc->src[0]->arg.i, 1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_vector_accumulator_preserves_placeholder_lane_shape) {
  /* Current placeholder_like flattens the shaped STACK to four scalar
   * elements in one REG buffer. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_REDUCE));
  PolyUOp *lanes[4];
  for (int i = 0; i < 4; i++) {
    PolyUOp *off = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i));
    PolyUOp *sum = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, range, off, poly_arg_none());
    lanes[i] = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, sum, poly_arg_none());
  }
  PolyUOp *value = poly_uop_stack(ctx, lanes, 4);
  PolyUOp *reduce_srcs[2] = {value, range};
  PolyUOp *reduce =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, reduce_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *rewritten =
      poly_apply_pm_reduce(ctx, poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, reduce, poly_arg_none()));
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0, n_acc = 0;
  PolyUOp *acc = NULL;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_BUFFER || u->arg.kind != POLY_ARG_PARAM || !u->arg.param ||
        u->arg.param->addrspace != POLY_ADDR_REG)
      continue;
    n_acc++;
    acc = u;
  }
  ASSERT_INT_EQ(n_acc, 1);
  ASSERT_NOT_NULL(acc);
  ASSERT_TRUE(poly_dtype_eq(acc->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(acc->n_src, 1);
  PolyUOp *shape = acc->src[0];
  ASSERT_INT_EQ(shape->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(shape->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(shape->arg.i, 4);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_matrix_accumulator_restores_placeholder_shape) {
  /* Current codegen/__init__.py:210 and uop/ops.py:1138-1150 preserve the
   * REDUCE result's rank around flattened REG storage. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_REDUCE));
  PolyUOp *lanes[4];
  for (int i = 0; i < 4; i++) {
    PolyUOp *offset = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(i));
    PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, range, poly_arg_none());
    lanes[i] = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, value, offset, poly_arg_none());
  }
  PolyUOp *matrix = poly_uop_reshape(ctx, poly_uop_stack(ctx, lanes, 4), (int64_t[]){2, 2}, 2);
  PolyUOp *reduce_src[2] = {matrix, range};
  PolyUOp *reduce =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, reduce_src, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *rewritten =
      poly_apply_pm_reduce(ctx, poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, reduce, poly_arg_none()));
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0, shaped_accumulators = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_RESHAPE || u->n_src < 1 || u->src[0]->op != POLY_OP_BUFFER ||
        u->src[0]->arg.kind != POLY_ARG_PARAM || !u->src[0]->arg.param ||
        u->src[0]->arg.param->addrspace != POLY_ADDR_REG)
      continue;
    shaped_accumulators++;
    ASSERT_INT_EQ(poly_uop_ndim(ctx, u), 2);
    const int64_t *shape = poly_uop_max_shape_dims(ctx, u);
    ASSERT_NOT_NULL(shape);
    ASSERT_INT_EQ(shape[0], 2);
    ASSERT_INT_EQ(shape[1], 2);
  }
  ASSERT_INT_EQ(shaped_accumulators, 1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, horizontal_reduce_indexes_shaped_axis_like_tinygrad) {
  /* Current codegen/__init__.py:222-224 indexes every element of the leading
   * reduced shape and folds them with the reduction ALU. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *lanes[4];
  for (int i = 0; i < 4; i++)
    lanes[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(i + 1));
  PolyUOp *stack = poly_uop_stack(ctx, lanes, 4);
  PolyUOp *value = poly_uop_reshape(ctx, stack, (int64_t[]){4, 1}, 2);
  PolyUOp *reduce =
      poly_uop1(ctx, POLY_OP_REDUCE, POLY_FLOAT32, value, poly_arg_reduce(POLY_OP_ADD, 1));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *reshape = poly_uop2(ctx, POLY_OP_RESHAPE, POLY_FLOAT32, reduce, one, poly_arg_none());
  ASSERT_NOT_NULL(reshape);
  ASSERT_INT_EQ(reshape->op, POLY_OP_RESHAPE);
  PolyUOp *rewritten =
      poly_apply_pm_reduce(ctx, poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, reshape, poly_arg_none()));
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0, n_add = 0, n_reduce = 0, n_reshape = 0;
  PolyUOp *remaining_reshape = NULL;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  for (int i = 0; i < n_topo; i++) {
    n_add += topo[i]->op == POLY_OP_ADD;
    n_reduce += topo[i]->op == POLY_OP_REDUCE;
    if (topo[i]->op == POLY_OP_RESHAPE) {
      n_reshape++;
      remaining_reshape = topo[i];
    }
  }
  ASSERT_INT_EQ(n_add, 3);
  ASSERT_INT_EQ(n_reduce, 0);
  ASSERT_INT_EQ(n_reshape, 1);
  ASSERT_PTR_EQ(remaining_reshape, value);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, store_broadcast_is_devectorized_like_current_tinygrad) {
  /* Current pm_expand_broadcast computes the common source shape before
   * devectorizer2 scalarizes STORE((), (1,)) to one scalar STORE. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *dst = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *target = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, dst, zero, poly_arg_none());
  PolyUOp *a_ptr = program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *b_ptr = program_param(ctx, POLY_FLOAT32, 1, 2);
  PolyUOp *a_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, a_ptr, zero, poly_arg_none());
  PolyUOp *b_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, b_ptr, zero, poly_arg_none());
  PolyUOp *a = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, a_index, poly_arg_none());
  PolyUOp *b = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, b_index, poly_arg_none());
  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, a, b, poly_arg_none());
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *value = poly_uop2(ctx, POLY_OP_RESHAPE, POLY_FLOAT32, add, one, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, target, value, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());
  PolyRewriteOpts opts = {
      .optimize = false,
      .caps = poly_c_renderer_caps(),
      .device = POLY_DEVICE_CPU,
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0, n_reshape = 0, n_store = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  for (int i = 0; i < n_topo; i++) {
    n_reshape += topo[i]->op == POLY_OP_RESHAPE;
    if (topo[i]->op == POLY_OP_STORE) {
      n_store++;
      ASSERT_INT_EQ(topo[i]->n_src, 2);
      ASSERT_TRUE(topo[i]->src[1]->op != POLY_OP_RESHAPE);
    }
  }
  ASSERT_INT_EQ(n_store, 1);
  ASSERT_INT_EQ(n_reshape, 0);

  poly_ctx_destroy(ctx);
  PASS();
}

/* Renderer tests */

TEST(codegen, renderers_size_register_buffer_from_casted_shape_const) {
  /* The renderer also accepts explicitly committed buffer sizes. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *weak_twelve = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(12));
  PolyUOp *twelve = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, weak_twelve, poly_arg_none());
  PolyParamArg reg_arg = {.slot = 0, .addrspace = POLY_ADDR_REG};
  PolyUOp *reg = poly_uop1(ctx, POLY_OP_BUFFER, POLY_FLOAT32, twelve, poly_arg_param(&reg_arg));
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, reg, poly_arg_none());
  PolyUOp *uops[] = {weak_twelve, twelve, reg, sink};

  char *c = poly_render_c(ctx, uops, 4, "reg_extent");
#ifdef POLY_HAS_CUDA
  char *cuda = poly_render_cuda(ctx, uops, 4, "reg_extent", 1);
#endif
#ifdef POLY_HAS_HIP
  char *hip = poly_render_hip(ctx, uops, 4, "reg_extent", 1, "gfx1100");
#endif
  char *wgsl = poly_render_wgsl(ctx, uops, 4, "reg_extent");
  ASSERT_NOT_NULL(c);
#ifdef POLY_HAS_CUDA
  ASSERT_NOT_NULL(cuda);
#endif
#ifdef POLY_HAS_HIP
  ASSERT_NOT_NULL(hip);
#endif
  ASSERT_NOT_NULL(wgsl);
  ASSERT_NOT_NULL(strstr(c, "float r0[12];"));
#ifdef POLY_HAS_CUDA
  ASSERT_NOT_NULL(strstr(cuda, "float r0[12];"));
#endif
#ifdef POLY_HAS_HIP
  ASSERT_NOT_NULL(strstr(hip, "float r0[12];"));
#endif
  ASSERT_NOT_NULL(strstr(wgsl, "var r0: array<f32,12>;"));

  free(c);
#ifdef POLY_HAS_CUDA
  free(cuda);
#endif
#ifdef POLY_HAS_HIP
  free(hip);
#endif
  free(wgsl);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_range_names_preserve_full_argument_tuple) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT32, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *bound8 = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(8));
  PolyUOp *bound4 = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(4));
  int64_t outer_extra[] = {0, 1};
  int64_t inner_extra[] = {1};
  PolyUOp *outer = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_INT32, bound8, poly_arg_range_ex(1, POLY_AXIS_LOOP, outer_extra, 2)
  );
  PolyUOp *inner = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_INT32, bound4, poly_arg_range_ex(1, POLY_AXIS_LOOP, inner_extra, 1)
  );
  PolyUOp *four = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(4));
  PolyUOp *flat = poly_uop2(
      ctx, POLY_OP_ADD, POLY_INT32,
      poly_uop2(ctx, POLY_OP_MUL, POLY_INT32, outer, four, poly_arg_none()), inner, poly_arg_none()
  );
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, flat, poly_arg_none());
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, one, poly_arg_none());
  PolyUOp *end_inner = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, inner, poly_arg_none());
  PolyUOp *end_outer = poly_uop2(ctx, POLY_OP_END, POLY_VOID, end_inner, outer, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end_outer, poly_arg_none());
  PolyUOp *linear[] = {
      out,  bound8, outer, bound4, inner,     four,      flat->src[0],
      flat, idx,    one,   store,  end_inner, end_outer, sink,
  };

  int n_linear = (int)(sizeof(linear) / sizeof(linear[0]));
  char *sources[] = {
      poly_render_c(ctx, linear, n_linear, "range_identity"),
#ifdef POLY_HAS_CUDA
      poly_render_cuda(ctx, linear, n_linear, "range_identity", 1),
#endif
#ifdef POLY_HAS_HIP
      poly_render_hip(ctx, linear, n_linear, "range_identity", 1, "gfx1100"),
#endif
      poly_render_wgsl(ctx, linear, n_linear, "range_identity"),
  };
  for (size_t i = 0; i < sizeof(sources) / sizeof(sources[0]); i++) {
    ASSERT_NOT_NULL(sources[i]);
    ASSERT_NOT_NULL(strstr(sources[i], "Lidx1_0_1"));
    ASSERT_NOT_NULL(strstr(sources[i], "Lidx1_1"));
    free(sources[i]);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_long_range_names_without_truncation) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t extra[160];
  for (int i = 0; i < 160; i++)
    extra[i] = 123456789;
  PolyUOp *out = poly_test_uop_param(ctx, POLY_INT32, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyArg arg = poly_arg_range_ex(1, POLY_AXIS_LOOP, extra, 160);
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, arg);
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, idx, poly_arg_none());
  PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, range, poly_arg_none());
  /* MAX repeats its operands: summing their lengths once is not a size bound. */
  PolyUOp *add = poly_uop2(ctx, POLY_OP_MAX, POLY_INT32, range, bound, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, add, poly_arg_none());
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, range, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());
  PolyUOp *linear[] = {out, bound, range, idx, load, cast, add, store, end, sink};
  char *sources[] = {
      poly_render_c(ctx, linear, 10, "long_range"),
#ifdef POLY_HAS_CUDA
      poly_render_cuda(ctx, linear, 10, "long_range", 1),
#endif
      poly_render_wgsl(ctx, linear, 10, "long_range"),
#ifdef POLY_HAS_HIP
      poly_render_hip(ctx, linear, 10, "long_range", 1, "gfx1100"),
#endif
  };
  char *suffix = poly_uop_range_str(range->arg);
  bool correct = true;
  for (size_t i = 0; i < sizeof(sources) / sizeof(sources[0]); i++) {
    correct &= sources[i] != NULL;
    int uses = 0;
    for (const char *p = sources[i]; p && (p = strstr(p, "Lidx")); p += 4) {
      uses++;
      if (strncmp(p + 4, suffix, strlen(suffix)) != 0) {
        fprintf(stderr, "renderer %zu truncated range reference\n", i);
        correct = false;
      }
    }
    correct &= uses >= 7;
    free(sources[i]);
  }
  free(suffix);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, render_missing_operands_fail_closed) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *missing = poly_test_uop_param(ctx, POLY_INT32, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *cases[] = {
      poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, missing, zero, poly_arg_none()),
      poly_uop1(ctx, POLY_OP_STACK, POLY_INT32, missing, poly_arg_none()),
      poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, missing, zero, poly_arg_none()),
  };
  bool rejected = true;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    PolyUOp *linear[] = {zero, cases[i]};
    char *sources[] = {
        poly_render_c(ctx, linear, 2, "missing_operand"),
#ifdef POLY_HAS_CUDA
        poly_render_cuda(ctx, linear, 2, "missing_operand", 1),
#endif
        poly_render_wgsl(ctx, linear, 2, "missing_operand"),
#ifdef POLY_HAS_HIP
        poly_render_hip(ctx, linear, 2, "missing_operand", 1, "gfx1100"),
#endif
    };
    for (size_t j = 0; j < sizeof(sources) / sizeof(sources[0]); j++) {
      if (sources[j]) {
        fprintf(
            stderr, "renderer %zu accepted missing operand for %s\n", j, poly_op_name(cases[i]->op)
        );
        rejected = false;
      }
      free(sources[j]);
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(codegen, clang_rejects_unlowered_bf16_arithmetic) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_BFLOAT16, poly_arg_float(1.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_BFLOAT16, poly_arg_float(-2.0));
  PolyUOp *cases[] = {
      poly_uop2(ctx, POLY_OP_ADD, POLY_BFLOAT16, a, b, poly_arg_none()),
      poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, a, b, poly_arg_none()),
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, a, poly_arg_none()),
  };
  bool rejected = true;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    PolyUOp *linear[] = {a, b, cases[i]};
    char *source = poly_render_c(ctx, linear, 3, "unlowered_bf16");
    rejected &= source == NULL;
    free(source);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(codegen, scalar_param_numbering_follows_highest_buffer_slot) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_INT32, 1, 0);
  PolyUOp *input = program_param(ctx, POLY_INT32, 1, 5);
  PolyUOp *factor = poly_uop_variable(
      ctx, "sparse_factor", poly_arg_int(1), poly_arg_int(9), POLY_INT32, 1, true
  );
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *read = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, input, zero, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, read, poly_arg_none());
  PolyUOp *sum = poly_uop_add(ctx, value, factor);
  PolyUOp *write = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, zero, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, write, sum, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "sparse_scalar_slots");
  int n_linear = 0;
  PolyUOp **linear = poly_test_full_rewrite_and_linearize(ctx, sink, &n_linear);
  int64_t scalar_slot = -1;
  bool kept_input_slot = false;
  for (int i = 0; linear && i < n_linear; i++) {
    if (linear[i]->op != POLY_OP_PARAM) continue;
    if (poly_uop_is_alu_param(linear[i]) && poly_uop_expr(linear[i]) &&
        strcmp(poly_uop_expr(linear[i]), "sparse_factor") == 0)
      scalar_slot = poly_program_buffer_slot(linear[i]);
    else if (poly_program_buffer_slot(linear[i]) == 5)
      kept_input_slot = true;
  }
  free(linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(kept_input_slot);
  /* Upstream cff94ae882 starts scalar slots after the highest global identity,
   * so pointer arguments precede scalars even after unused buffers disappear. */
  ASSERT_INT_EQ(scalar_slot, 6);
  PASS();
}

TEST(codegen, render_sparse_param_slots_use_compact_call_abi) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 2, 0);
  PolyUOp *left = program_param(ctx, POLY_FLOAT32, 1, 2);
  PolyUOp *right = program_param(ctx, POLY_FLOAT32, 1, 3);
  PolyUOp *two = poly_uop_const_int(ctx, 2);
  PolyUOp *one = poly_uop_const_int(ctx, 1);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, two, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *out_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, range, poly_arg_none());
  PolyUOp *left_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, left, zero, poly_arg_none());
  PolyUOp *right_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, right, zero, poly_arg_none());
  PolyUOp *left_value = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, left_index, poly_arg_none());
  PolyUOp *right_value = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, right_index, poly_arg_none());
  PolyUOp *gate = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, range, one, poly_arg_none());
  PolyUOp *value =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_FLOAT32, gate, left_value, right_value, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_index, value, poly_arg_none());
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, range, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "sparse_param_abi");

  int n_linear = 0;
  PolyUOp **linear = poly_test_full_rewrite_and_linearize(ctx, sink, &n_linear);
  ASSERT_NOT_NULL(linear);
  char *source = poly_render_c(ctx, linear, n_linear, "sparse_param_abi");
  ASSERT_NOT_NULL(source);
  /* tinygrad@2026-08-22/a9069c177a9d ProgramInfo.from_sink passes globals
   * `(0,2,3)` as three compact runtime arguments. */
  ASSERT_NOT_NULL(strstr(source, "(float*)args[0]"));
  ASSERT_NOT_NULL(strstr(source, "(float*)args[1]"));
  ASSERT_NOT_NULL(strstr(source, "(float*)args[2]"));
  ASSERT_TRUE(strstr(source, "args[3]") == NULL);

  free(source);
  free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_thread_variable_and_sparse_buffer_slot_do_not_collide) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_INT32, 4, 0);
  PolyUOp *input = program_param(ctx, POLY_INT32, 1, 5);
  PolyParamArg arg = {
      .slot = 5,
      .addrspace = POLY_ADDR_ALU,
      .name = "core_id",
      .min_val = poly_arg_int(0),
      .max_val = poly_arg_int(3),
      .has_minmax = true};
  PolyUOp *worker = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT32, poly_arg_param(&arg));
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *read = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, input, zero, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, read, poly_arg_none());
  PolyUOp *sum = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, value, worker, poly_arg_none());
  PolyUOp *write = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, worker, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, write, sum, poly_arg_none());
  PolyUOp *linear[] = {out, input, worker, zero, read, value, sum, write, store};
  char *source = poly_render_c(ctx, linear, 9, "sparse_thread_param");
  char *wgsl = poly_render_wgsl(ctx, linear, 9, "sparse_thread_param");
  bool names_ok = true;
  char *rendered[] = {
      source,
      wgsl,
#ifdef POLY_HAS_CUDA
      poly_render_cuda(ctx, linear, 9, "sparse_thread_param", 1),
#endif
#ifdef POLY_HAS_HIP
      poly_render_hip(ctx, linear, 9, "sparse_thread_param", 1, "gfx1100"),
#endif
  };
  for (size_t i = 0; i < sizeof(rendered) / sizeof(*rendered); i++)
    names_ok &= rendered[i] && strstr(rendered[i], "data5_1") &&
                (strstr(rendered[i], "data5_ ") || strstr(rendered[i], "data5_:") ||
                 strstr(rendered[i], "data5_)") || strstr(rendered[i], "data5_,"));
  PolyProgram *program = source ? poly_compile_c(source, "sparse_thread_param") : NULL;
  bool ok = program != NULL;
  if (program) {
    int32_t actual[4] = {0}, input_value = 42;
    void *args[] = {actual, &input_value};
    poly_program_call_threaded(program, args, 2, 4);
    for (int i = 0; i < 4; i++)
      ok &= actual[i] == input_value + i;
    memset(actual, 0, sizeof(actual));
    input_value = 71;
    poly_program_call_serial(program, args, 2, 4);
    for (int i = 0; i < 4; i++)
      ok &= actual[i] == input_value + i;
    poly_program_destroy(program);
  }
  for (size_t i = 0; i < sizeof(rendered) / sizeof(*rendered); i++)
    free(rendered[i]);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok && names_ok);
  PASS();
}

TEST(codegen, render_vecadd) {
  VecKernel k = make_vec_binop(POLY_OP_ADD, 10);
  const char *old_expand_ssa = getenv("EXPAND_SSA");
  char *saved_expand_ssa = old_expand_ssa ? strdup(old_expand_ssa) : NULL;
  unsetenv("EXPAND_SSA");

  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(k.ctx, k.sink, &n);
  char *src = poly_render_c(k.ctx, lin, n, "vecadd");

  /* Pinned cstyle.py:194,232-237 inlines a single-consumer ALU unless
   * EXPAND_SSA is enabled. */
  /* PG-DIV-120 keeps the optimization boundary on the typed function. */
  ASSERT_NOT_NULL(strstr(src, "__attribute__((noinline))\n#endif\nvoid vecadd("));
  ASSERT_NOT_NULL(strstr(src, "float* restrict data0"));
  ASSERT_NOT_NULL(strstr(src, "float* restrict data1"));
  ASSERT_NOT_NULL(strstr(src, "float* restrict data2"));
  ASSERT_NOT_NULL(strstr(src, "for (int Lidx0 = 0; Lidx0 < 10; Lidx0++)"));
  ASSERT_NOT_NULL(strstr(src, "float val0"));
  ASSERT_NOT_NULL(strstr(src, "float val1"));
  ASSERT_TRUE(strstr(src, "float alu0") == NULL);
  /* wrapper function */
  ASSERT_NOT_NULL(strstr(src, "void vecadd_call(void **args)"));
  ASSERT_NOT_NULL(strstr(src, "void vecadd_call_core(void **args, int core_id)"));

  free(src);

  setenv("EXPAND_SSA", "1", 1);
  src = poly_render_c(k.ctx, lin, n, "vecadd_expanded");
  ASSERT_NOT_NULL(src);
  ASSERT_NOT_NULL(strstr(src, "float alu0"));

  if (saved_expand_ssa)
    setenv("EXPAND_SSA", saved_expand_ssa, 1);
  else
    unsetenv("EXPAND_SSA");
  free(saved_expand_ssa);
  free(lin);
  free(src);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, floating_operand_grouping) {
  /* Use raw LINEAR inputs to isolate rendering from symbolic rewrites. */
  for (int mul = 0; mul <= 1; mul++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *in = program_param(ctx, POLY_FLOAT32, 3, 1);
    PolyUOp *out = program_param(ctx, POLY_FLOAT32, 2, 0);
    PolyUOp *idx[3], *v[3];
    for (int i = 0; i < 3; i++) {
      idx[i] = poly_uop_const_typed(ctx, POLY_INT32, i);
      v[i] = poly_uop_load(ctx, poly_uop_index(ctx, in, &idx[i], 1));
    }
    PolyOps op = mul ? POLY_OP_MUL : POLY_OP_ADD;
    PolyUOp *right = poly_uop_alu2(ctx, op, v[0], poly_uop_alu2(ctx, op, v[1], v[2]));
    PolyUOp *left = poly_uop_alu2(ctx, op, poly_uop_alu2(ctx, op, v[0], v[1]), v[2]);
    PolyUOp *stores[] = {
        poly_uop_store(ctx, poly_uop_index(ctx, out, &idx[0], 1), right),
        poly_uop_store(ctx, poly_uop_index(ctx, out, &idx[1], 1), left)};
    PolyUOp *sink = poly_test_kernel_sink(ctx, stores, 2, "grouping");
    int n = 0;
    PolyUOp **lin = poly_uop_toposort_alloc(ctx, sink, &n);
    char *sources[] = {
        poly_render_c(ctx, lin, n, "grouping"),
        poly_render_wgsl(ctx, lin, n, "grouping"),
#ifdef POLY_HAS_CUDA
        poly_render_cuda(ctx, lin, n, "grouping", 1),
#endif
#ifdef POLY_HAS_HIP
        poly_render_hip(ctx, lin, n, "grouping", 1, "gfx1100"),
#endif
    };
    float x[] = {mul ? 0x1p80f : 1e20f, mul ? 0x1p80f : -1e20f, mul ? 0x1p-100f : 1};
    float y[2] = {NAN, NAN};
    void *args[] = {y, x};
    PolyProgram *prog = sources[0] ? poly_compile_c(sources[0], "grouping") : NULL;
    if (prog) {
      poly_program_call(prog, args, 2);
      poly_program_destroy(prog);
    }
    bool ok = true;
    for (size_t i = 0; i < sizeof(sources) / sizeof(*sources); i++) {
      ok &= sources[i] && strstr(sources[i], mul ? "(val0*(val1*val2))" : "(val0+(val1+val2))") &&
            strstr(sources[i], mul ? "(val0*val1*val2)" : "(val0+val1+val2)");
      free(sources[i]);
    }
    poly_uop_toposort_free(lin);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(y[0] == (mul ? 0x1p60f : 0));
    ASSERT_TRUE(y[1] == (mul ? INFINITY : 1));
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(codegen, deep_floating_operand_grouping) {
  /* Right-associated additions need all inner parentheses. Clang rejects
   * more than 256 nested brackets in one expression by default. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *in = program_param(ctx, POLY_FLOAT32, 3, 1);
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *idx[3], *v[3];
  for (int i = 0; i < 3; i++) {
    idx[i] = poly_uop_const_typed(ctx, POLY_INT32, i);
    v[i] = poly_uop_load(ctx, poly_uop_index(ctx, in, &idx[i], 1));
  }
  PolyUOp *value = poly_uop_add(ctx, v[1], v[2]);
  for (int i = 0; i < 512; i++)
    value = poly_uop_add(ctx, v[0], value);
  PolyUOp *store = poly_uop_store(ctx, poly_uop_index(ctx, out, &idx[0], 1), value);
  int n = 0;
  PolyUOp **lin = poly_uop_toposort_alloc(ctx, store, &n);
  char *source = poly_render_c(ctx, lin, n, "deep_grouping");
  PolyProgram *prog = source ? poly_compile_c(source, "deep_grouping") : NULL;
  float x[] = {1, 1e20f, -1e20f}, y = NAN;
  if (prog) {
    void *args[] = {&y, x};
    poly_program_call(prog, args, 2);
    poly_program_destroy(prog);
  }
  free(source);
  poly_uop_toposort_free(lin);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(y == 512);
  PASS();
}

TEST(codegen, render_half_single_consumer_chain_preserves_grouping) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  const char *old_expand_ssa = getenv("EXPAND_SSA");
  char *saved_expand_ssa = old_expand_ssa ? strdup(old_expand_ssa) : NULL;
  unsetenv("EXPAND_SSA");

  PolyUOp *a = poly_test_uop_param(ctx, POLY_FLOAT16, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *b = poly_test_uop_param(ctx, POLY_FLOAT16, -1, 1, POLY_ADDR_GLOBAL);
  PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT16, -1, 2, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *a_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT16, a, zero, poly_arg_none());
  PolyUOp *b_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT16, b, zero, poly_arg_none());
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT16, out, zero, poly_arg_none());
  PolyUOp *a_load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT16, a_idx, poly_arg_none());
  PolyUOp *b_load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT16, b_idx, poly_arg_none());
  PolyUOp *scale = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(1.702));
  PolyUOp *inner = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT16, b_load, scale, poly_arg_none());
  PolyUOp *value = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT16, a_load, inner, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, value, poly_arg_none());
  PolyUOp *linear[] = {
      a, b, out, zero, a_idx, b_idx, out_idx, a_load, b_load, scale, inner, value, store,
  };

  char *src = poly_render_c(ctx, linear, (int)(sizeof(linear) / sizeof(linear[0])), "half_chain");
  ASSERT_NOT_NULL(src);
  /* Keep the pin's half literal and single-use inlining, with the
   * right-hand product grouped as specified by LINEAR. */
  ASSERT_TRUE(strstr(src, "__fp16 alu") == NULL);
  ASSERT_NOT_NULL(strstr(src, "((__fp16)(1.702"));
  ASSERT_NOT_NULL(strstr(src, "(val0*(val1*"));

  bool hip_matches = true;
#ifdef POLY_HAS_HIP
  char *hip = poly_render_hip(
      ctx, linear, (int)(sizeof(linear) / sizeof(linear[0])), "half_chain", 1, NULL
  );
  hip_matches = hip && !strstr(hip, "half alu") && strstr(hip, "(val0*(val1*");
  free(hip);
#endif

  if (saved_expand_ssa)
    setenv("EXPAND_SSA", saved_expand_ssa, 1);
  else
    unsetenv("EXPAND_SSA");
  free(saved_expand_ssa);
  free(src);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(hip_matches);
  PASS();
}

TEST(codegen, c_promotes_half_vector_before_lane_arithmetic) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *slice[3];
  for (int i = 0; i < 3; i++) {
    PolyDType dt = i == 1 ? POLY_UINT16 : POLY_FLOAT16;
    slice[i] = poly_uop3(
        ctx, POLY_OP_SHRINK, dt, program_param(ctx, dt, 4, i), poly_uop_const_int(ctx, 0),
        poly_uop_const_int(ctx, 4), poly_arg_none()
    );
  }
  PolyUOp *load = poly_uop_load(ctx, slice[2]), *x[4], *bits[4];
  for (int i = 0; i < 4; i++) {
    PolyUOp *idx = poly_uop_cast(ctx, poly_uop_const_int(ctx, i), POLY_INT32);
    x[i] = poly_uop_index(ctx, load, &idx, 1);
    bits[i] = poly_uop_bitcast(ctx, x[i], POLY_UINT16);
  }
  /* The same lanes feed arithmetic, a raw copy and a bitcast. */
  PolyUOp *mixed[] = {poly_uop_mul(ctx, x[0], x[1]), poly_uop_add(ctx, x[0], x[1]), x[0], x[1]};
  PolyUOp *stores[] = {
      poly_uop_store(ctx, slice[0], poly_uop_stack(ctx, mixed, 4)),
      poly_uop_store(ctx, slice[1], poly_uop_stack(ctx, bits, 4))};
  int n = 0;
  PolyUOp **linear = poly_uop_toposort_alloc(ctx, poly_uop_sink(ctx, stores, 2), &n);
  char *source = poly_render_c(ctx, linear, n, "half_lanes");
  ASSERT_NOT_NULL(source);
  const char *cast = strstr(source, "__builtin_convertvector(val0,");
  bool once = cast && !strstr(cast + 1, "__builtin_convertvector(");
  PolyProgram *prog = poly_compile_c(source, "half_lanes");
  ASSERT_NOT_NULL(prog);
  uint16_t in[4] = {0x4000, 0x4200, 0x7d55, 0xfeab}, out[4], raw[4];
  void *args[] = {out, raw, in};
  poly_program_call(prog, args, 3);
  bool ok = out[0] == 0x4600 && out[1] == 0x4500 && !memcmp(raw, in, sizeof(in));
  /* Include signaling NaNs. Arithmetic can quiet them, raw uses cannot. */
  for (int i = 0; i < 65536; i += 2) {
    in[0] = (uint16_t)i;
    in[1] = (uint16_t)(i + 1);
    poly_program_call(prog, args, 3);
    ok &= out[2] == in[0] && out[3] == in[1] && !memcmp(raw, in, sizeof(in));
  }
  poly_program_destroy(prog);
  free(source);
  poly_uop_toposort_free(linear);

  /* Explicit widening must also precede extraction, even without half arithmetic. */
  PolyUOp *dst = poly_uop3(
      ctx, POLY_OP_SHRINK, POLY_FLOAT32, program_param(ctx, POLY_FLOAT32, 4, 0),
      poly_uop_const_int(ctx, 0), poly_uop_const_int(ctx, 4), poly_arg_none()
  );
  PolyUOp *widen[4];
  for (int i = 0; i < 4; i++)
    widen[i] = poly_uop_cast(ctx, x[i], POLY_FLOAT32);
  PolyUOp *wide[] = {poly_uop_store(ctx, dst, poly_uop_stack(ctx, widen, 4)), stores[1]};
  linear = poly_uop_toposort_alloc(ctx, poly_uop_sink(ctx, wide, 2), &n);
  source = poly_render_c(ctx, linear, n, "half_widen");
  ASSERT_NOT_NULL(source);
  cast = strstr(source, "__builtin_convertvector(val0,");
  ok &= cast && !strstr(cast + 1, "__builtin_convertvector(");
  prog = poly_compile_c(source, "half_widen");
  ASSERT_NOT_NULL(prog);
  float promoted[4];
  args[0] = promoted;
  in[0] = 0x4000;
  in[1] = 0x4200;
  poly_program_call(prog, args, 3);
  ok &= promoted[0] == 2 && promoted[1] == 3 && !memcmp(raw, in, sizeof(in));
  poly_program_destroy(prog);
  free(source);
  poly_uop_toposort_free(linear);

  /* Mixing scalar comparisons and a converted vector doubles conversions
   * on Clang 14. Let the compiler promote these operands together. */
  mixed[2] =
      poly_uop_where(ctx, poly_uop_binop(ctx, POLY_OP_CMPLT, x[0], x[1]), mixed[0], mixed[1]);
  PolyUOp *store = poly_uop_store(ctx, slice[0], poly_uop_stack(ctx, mixed, 4));
  linear = poly_uop_toposort_alloc(ctx, poly_uop_sink1(ctx, store), &n);
  source = poly_render_c(ctx, linear, n, "half_compare");
  ASSERT_NOT_NULL(source);
  ok &= !strstr(source, "__builtin_convertvector(");
  free(source);
  poly_uop_toposort_free(linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(once && ok);
  PASS();
}

TEST(codegen, c_widened_half_square_accumulation) {
  PolyCtx *ctx = poly_ctx_new();
  enum { NATIVE, SQUARE, POINTWISE, NESTED, REVERSED };
  for (int mode = NATIVE; mode <= REVERSED; mode++) {
    bool half = mode != NATIVE;
    PolyUOp *idx = poly_uop_cast(ctx, poly_uop_const_int(ctx, 0), POLY_INT32);
    PolyParamArg reg = {.slot = 0, .addrspace = POLY_ADDR_REG};
    PolyUOp *acc = poly_uop1(
        ctx, POLY_OP_BUFFER, POLY_FLOAT32, poly_uop_const_int(ctx, 1), poly_arg_param(&reg)
    );
    PolyUOp *dst = mode == POINTWISE ? program_param(ctx, POLY_FLOAT32, 1, 0) : acc;
    dst = poly_uop_index(ctx, dst, &idx, 1);
    PolyUOp *src = program_param(ctx, half ? POLY_FLOAT16 : POLY_FLOAT32, 1, 1);
    PolyUOp *v = poly_uop_load(ctx, poly_uop_index(ctx, src, &idx, 1));
    PolyUOp *sq = poly_uop_square(ctx, poly_uop_cast(ctx, v, POLY_FLOAT32));
    PolyUOp *val = poly_uop_load(ctx, dst);
    if (mode == NESTED) sq = poly_uop_add(ctx, sq, poly_uop_const_float(ctx, 1.0));
    PolyUOp *sum = mode == REVERSED ? poly_uop_add(ctx, sq, val) : poly_uop_add(ctx, val, sq);
    int n = 0;
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store(ctx, dst, sum));
    PolyUOp **linear = poly_uop_toposort_alloc(ctx, sink, &n);
    char *source = poly_render_c(ctx, linear, n, "add_square");
    ASSERT_NOT_NULL(source);
    bool named = strstr(source, "alu0 = (cast0*cast0);") != NULL;
    free(source);
    poly_uop_toposort_free(linear);
    ASSERT_INT_EQ(named, mode == SQUARE || mode == REVERSED);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, c_packed_dot_products) {
  /* Mix in one non-dot lane to check that ordinary packed expressions stay inline. */
  for (int mixed = 0; mixed <= 1; ++mixed) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 4, 0);
    PolyUOp *slice = poly_uop3(
        ctx, POLY_OP_SHRINK, POLY_FLOAT32, buf, poly_uop_const_int(ctx, 0),
        poly_uop_const_int(ctx, 4), poly_arg_none()
    );
    PolyUOp *load = poly_uop_load(ctx, slice), *lanes[4], *x[4];
    for (int i = 0; i < 4; ++i) {
      PolyUOp *idx = poly_uop_cast(ctx, poly_uop_const_int(ctx, i), POLY_INT32);
      x[i] = poly_uop_index(ctx, load, &idx, 1);
    }
    for (int i = 0; i < 4; ++i) {
      PolyUOp *a = poly_uop_mul(ctx, x[i], x[0]);
      PolyUOp *b = poly_uop_mul(ctx, x[3 - i], x[1]);
      lanes[i] = mixed && i == 3 ? a : poly_uop_add(ctx, a, b);
    }
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store(ctx, slice, poly_uop_stack(ctx, lanes, 4)));
    int n = 0;
    PolyUOp **linear = poly_uop_toposort(ctx, sink, &n);
    char *source = poly_render_c(ctx, linear, n, "packed_dots");
    ASSERT_NOT_NULL(source);
    /* One kernel must support both the default compiler and its GCC fallback. */
    bool locals = strstr(source, " dot0;") != NULL;
    bool inlined = strstr(source, "#else\n#define dot0 dot0_expr\n") != NULL;
    bool scoped = strstr(source, "#undef dot0_expr\n#undef dot0\n") != NULL;
    PolyProgram *prog = poly_compile_c(source, "packed_dots");
    ASSERT_NOT_NULL(prog);
    float data[] = {1, 2, 3, 4}, expected[] = {9, 8, 7, mixed ? 4 : 6};
    void *args[] = {data};
    poly_program_call(prog, args, 1);
    poly_program_destroy(prog);
    free(source);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(memcmp(data, expected, sizeof(data)) == 0);
    ASSERT_TRUE(locals == !mixed && inlined == !mixed && scoped == !mixed);
  }
  PASS();
}

TEST(codegen, c_scalar_lane_memory) {
  /* Model the mixed float/integer exponent construction in the exp2 polynomial.
   * Reverse the four lanes in-place on a scalar-aligned buffer to check that
   * the whole input is read before the first write. */
  enum { EXPONENT, SIMPLE, VECTOR_USER, MASKED, DYNAMIC };
  for (int kind = EXPONENT; kind <= DYNAMIC; kind++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 4, 0);
    PolyUOp *slice = poly_uop3(
        ctx, POLY_OP_SHRINK, POLY_FLOAT32, buf, poly_uop_const_int(ctx, 0),
        poly_uop_const_int(ctx, 4), poly_arg_none()
    );
    PolyUOp *load = poly_uop_load(ctx, slice), *lanes[4];
    if (kind == MASKED) {
      PolyUOp *zero = poly_uop_const_float(ctx, 0);
      PolyUOp *zeros[] = {zero, zero, zero, zero};
      load = poly_uop3(
          ctx, POLY_OP_LOAD, POLY_FLOAT32, slice, poly_uop_stack(ctx, zeros, 4),
          poly_uop_const(ctx, poly_arg_bool(false), POLY_BOOL), poly_arg_none()
      );
    }
    for (int i = 0; i < 4; i++) {
      PolyUOp *idx = poly_uop_cast(ctx, poly_uop_const_int(ctx, 3 - i), POLY_INT32);
      if (kind == DYNAMIC && i == 0) {
        PolyUOp *indices = program_param(ctx, POLY_INT32, 1, 1);
        PolyUOp *zero = poly_uop_const_int(ctx, 0);
        idx = poly_uop_load(ctx, poly_uop_index(ctx, indices, &zero, 1));
      }
      PolyUOp *src = kind == VECTOR_USER && i == 0 ? poly_uop_add(ctx, load, load) : load;
      PolyUOp *x = poly_uop_index(ctx, src, &idx, 1);
      PolyUOp *e = poly_uop_cast(ctx, x, POLY_INT32);
      PolyUOp *biased = poly_uop_add(ctx, e, poly_uop_const_like_int(ctx, e, 127));
      PolyUOp *bits = poly_uop_mul(ctx, biased, poly_uop_const_like_int(ctx, e, 1 << 23));
      lanes[i] =
          kind == SIMPLE ? poly_uop_add(ctx, x, x) : poly_uop_bitcast(ctx, bits, POLY_FLOAT32);
    }
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store(ctx, slice, poly_uop_stack(ctx, lanes, 4)));
    int n = 0;
    PolyUOp **linear = poly_uop_toposort(ctx, sink, &n);
    char *source = poly_render_c(ctx, linear, n, "scalar_lanes");
    ASSERT_NOT_NULL(source);
    bool scalar = strstr(source, "float val0[4];") && strstr(source, ")[3] = ");
    bool fallback = strstr(source, "aligned(4)") != NULL;
    _Alignas(64) float data[] = {99, 1, 2, 3, 4, -99};
    if (kind == EXPONENT) {
      PolyProgram *prog = poly_compile_c(source, "scalar_lanes");
      ASSERT_NOT_NULL(prog);
      void *args[] = {data + 1};
      poly_program_call(prog, args, 1);
      poly_program_destroy(prog);
    }
    free(source);
    poly_ctx_destroy(ctx);
    const float expected[] = {99, 16, 8, 4, 2, -99};
    if (kind == EXPONENT) ASSERT_TRUE(memcmp(data, expected, sizeof(data)) == 0);
    ASSERT_TRUE(fallback);
    ASSERT_TRUE(scalar == (kind == EXPONENT));
  }
  PASS();
}

TEST(codegen, vector_memory_scalar_alignment) {
  /* fbdf00b6c: a precompiled vector kernel may receive a scalar-aligned view.
   * Test each pointer independently and keep sentinels around the write. */
  PolyDType types[] = {POLY_FLOAT32, POLY_FLOAT64, POLY_INT32, POLY_INT16};
  for (int d = 0; d < 4; d++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyDType dt = types[d];
    int bytes = poly_dtype_itemsize(dt);
    PolyUOp *out = program_param(ctx, dt, 4, 0);
    PolyUOp *in = program_param(ctx, dt, 4, 1);
    PolyUOp *zero = poly_uop_const_int(ctx, 0), *four = poly_uop_const_int(ctx, 4);
    PolyUOp *dst = poly_uop3(ctx, POLY_OP_SHRINK, dt, out, zero, four, poly_arg_none());
    PolyUOp *src = poly_uop3(ctx, POLY_OP_SHRINK, dt, in, zero, four, poly_arg_none());
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store(ctx, dst, poly_uop_load(ctx, src)));
    int n = 0;
    PolyUOp **lin = poly_uop_toposort_alloc(ctx, sink, &n);
    char *code = poly_render_c(ctx, lin, n, "unaligned_copy");
    ASSERT_NOT_NULL(code);
    char alignment[32];
    snprintf(alignment, sizeof(alignment), "aligned(%d)", bytes);
    bool annotated = strstr(code, alignment) != NULL;
    PolyProgram *prog = poly_compile_c(code, "unaligned_copy");
    ASSERT_NOT_NULL(prog);
    /* Check the contract before calling miscompiled code on the red build. */
    if (annotated) {
      _Alignas(64) unsigned char input[64], output[64], expected[64];
      for (int i = 0; i < 64; i++)
        input[i] = (unsigned char)(i + 1);
      for (int si = 0; si <= 1; si++) {
        for (int di = 0; di <= 1; di++) {
          memset(output, 0x55, sizeof(output));
          memcpy(expected, output, sizeof(output));
          memcpy(expected + di * bytes, input + si * bytes, 4 * bytes);
          void *args[] = {output + di * bytes, input + si * bytes};
          poly_program_call(prog, args, 2);
          ASSERT_TRUE(memcmp(output, expected, sizeof(output)) == 0);
        }
      }
    }
    poly_program_destroy(prog);
    free(code);
    poly_uop_toposort_free(lin);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(annotated);
  }
  PASS();
}

TEST(codegen, render_vecmul) {
  VecKernel k = make_vec_binop(POLY_OP_MUL, 8);
  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(k.ctx, k.sink, &n);
  char *src = poly_render_c(k.ctx, lin, n, "vecmul");

  /* Default C path follows tinygrad's ClangRenderer float4 upcast:
   * 8 elements become a 2-iteration loop with vec4 loads/stores. */
  ASSERT_NOT_NULL(strstr(src, "void vecmul("));
  ASSERT_NOT_NULL(strstr(src, "Lidx0 < 2"));
  /* Both inputs and the output share one vector type and one scalar-aligned memory type. */
  const char *vec = strstr(src, "__attribute__((vector_size(16)))");
  const char *mem = strstr(src, "aligned(4)");
  ASSERT_NOT_NULL(vec);
  ASSERT_NOT_NULL(mem);
  ASSERT_TRUE(!strstr(vec + 1, "__attribute__((vector_size("));
  ASSERT_TRUE(!strstr(mem + 1, "aligned("));
  ASSERT_NOT_NULL(strstr(src, "val0[0]"));
  ASSERT_NOT_NULL(strstr(src, "*"));

  free(src);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

/* End-to-end tests */

TEST(codegen, render_int64_min_literal_is_portable) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_INT64, 1, 0);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT64, out, zero, poly_arg_none());
  PolyUOp *val = poly_uop0(ctx, POLY_OP_CONST, POLY_INT64, poly_arg_int(INT64_MIN));
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, val, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());

  int n = 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(lin);
  char *src = poly_render_c(ctx, lin, n, "store_i64_min");
  ASSERT_NOT_NULL(src);
  ASSERT_TRUE(strstr(src, "(-9223372036854775807ll - 1ll)") != NULL);
  ASSERT_TRUE(strstr(src, "-9223372036854775808ll") == NULL);

  PolyProgram *prog = poly_compile_c(src, "store_i64_min");
  ASSERT_NOT_NULL(prog);
  int64_t out_data = 0;
  void *args[1] = {&out_data};
  poly_program_call(prog, args, 1);
  ASSERT_TRUE(out_data == INT64_MIN);

  poly_program_destroy(prog);
  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, exact_uint64_bigint_const_executes_like_tinygrad) {
  /* Pinned CStyleLanguage truncates uint64 CONST args at rendering
   * (renderer/cstyle.py:37), while the UOp retains the exact Python int. */
  PolyCtx *ctx = poly_ctx_new();
  PolyInt value = {0};
  ASSERT_TRUE(poly_int_from_decimal(&value, "18446744073709550593"));
  PolyUOp *constant = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT64, poly_int_as_arg(&value));
  poly_int_free(&value);

  PolyUOp *out = program_param(ctx, POLY_UINT64, 1, 0);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT64, out, zero, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, constant, poly_arg_none())
  );

  int n = 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(lin);
  char *src = poly_render_c(ctx, lin, n, "store_exact_uint64");
  ASSERT_NOT_NULL(src);
  ASSERT_NOT_NULL(strstr(src, "18446744073709550593ull"));
  PolyProgram *prog = poly_compile_c(src, "store_exact_uint64");
  ASSERT_NOT_NULL(prog);

  uint64_t output = 0;
  void *args[1] = {&output};
  poly_program_call(prog, args, 1);
  ASSERT_TRUE(output == UINT64_C(18446744073709550593));
  output = 0;
  ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n, args, 1), 0);
  ASSERT_TRUE(output == UINT64_C(18446744073709550593));

  poly_program_destroy(prog);
  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

#ifdef POLY_TESTING
extern void poly_test_interp_alloc_fail_after(int count);

TEST(codegen, interp_undecomposed_alu_fails_closed) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_const_typed(ctx, POLY_UINT64, 123);
  PolyUOp *b = poly_uop_const_typed(ctx, POLY_UINT64, 456);
  PolyUOp *raw = poly_uop2(ctx, POLY_OP_THREEFRY, POLY_UINT64, a, b, poly_arg_none());
  PolyUOp *linear[] = {a, b, raw};
  int rc = poly_interp_eval(ctx, linear, 3, NULL, 0);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rc < 0);
  PASS();
}

TEST(codegen, interp_local_allocation_failure_is_not_success) {
  PolyAddrSpace spaces[] = {POLY_ADDR_REG, POLY_ADDR_LOCAL};
  for (int i = 0; i < 2; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *reg = poly_test_uop_param(ctx, POLY_INT32, 1, 0, spaces[i]);
    PolyUOp *linear[] = {reg->src[0], reg};
    /* Value table, two index-map arrays, then PythonProgram's bytearray. */
    poly_test_interp_alloc_fail_after(3);
    int rc = poly_interp_eval(ctx, linear, 2, NULL, 0);
    poly_test_interp_alloc_fail_after(-1);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(rc < 0);
  }
  PASS();
}

TEST(codegen, interp_index_map_allocation_failure_is_clean) {
  for (int fail = 1; fail <= 2; fail++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *one = poly_uop_const_int(ctx, 1);
    PolyUOp *linear[] = {one};
    poly_test_interp_alloc_fail_after(fail);
    int rc = poly_interp_eval(ctx, linear, 1, NULL, 0);
    poly_test_interp_alloc_fail_after(-1);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(rc < 0);
  }
  PASS();
}

TEST(codegen, interp_local_allocation_byte_product_does_not_overflow_int) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *reg = poly_test_uop_param(ctx, POLY_FLOAT64, INT32_MAX, 0, POLY_ADDR_REG);
  PolyUOp *linear[] = {reg->src[0], reg};
  /* Reject the allocation without requesting gigabytes; byte sizing must
   * reach the allocator without a signed intermediate multiplication. */
  poly_test_interp_alloc_fail_after(3);
  int rc = poly_interp_eval(ctx, linear, 2, NULL, 0);
  poly_test_interp_alloc_fail_after(-1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rc < 0);
  PASS();
}

TEST(codegen, interp_lane_arena_count_does_not_overflow_int) {
  PolyCtx *ctx = poly_ctx_new();
  int count = INT32_MAX / UINT16_MAX + 1;
  PolyUOp **linear = malloc((size_t)(count + 1) * sizeof(*linear));
  ASSERT_NOT_NULL(linear);
  linear[0] = poly_uop_const_int(ctx, UINT16_MAX);
  for (int i = 0; i < count; i++)
    linear[i + 1] = poly_test_uop_param(ctx, POLY_INT32, UINT16_MAX, i, POLY_ADDR_REG);
  /* The value table fits; fail the oversized arena before requesting its
   * storage. Each UOp and its lane count fit the current representation. */
  poly_test_interp_alloc_fail_after(1);
  int rc = poly_interp_eval(ctx, linear, count + 1, NULL, 0);
  poly_test_interp_alloc_fail_after(-1);
  free(linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rc < 0);
  PASS();
}
#endif

TEST(codegen, interp_null_argument_table_is_rejected) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_uop_param(ctx, POLY_INT32, 1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *linear[] = {out->src[0], out};
  int rc = poly_interp_eval(ctx, linear, 2, NULL, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rc < 0);
  PASS();
}

TEST(codegen, interp_image_store_rejects_active_invalid_coordinates) {
  /* PythonProgram only masks STORE through IF. An invalid image address
   * is a zero-valued LOAD, but is not a successful active STORE. */
  for (int x = 0; x < 2; x++) {
    for (int active = 0; active < 2; active++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *one = poly_uop_const_int(ctx, 1), *four = poly_uop_const_int(ctx, 4);
      PolyUOp *dims[] = {one, one, four};
      PolyUOp *shape = poly_uop(ctx, POLY_OP_STACK, POLY_WEAKINT, dims, 3, poly_arg_none());
      PolyParamArg arg = {.slot = 0, .dtype = POLY_FLOAT32, .addrspace = POLY_ADDR_GLOBAL};
      PolyUOp *out = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&arg));
      PolyUOp *y = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
      PolyUOp *xx = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(x));
      PolyUOp *index = poly_uop3(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, y, xx, poly_arg_none());
      PolyUOp *scalar = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(7));
      PolyUOp *lanes[] = {scalar, scalar, scalar, scalar};
      PolyUOp *value = poly_uop(ctx, POLY_OP_STACK, POLY_FLOAT32, lanes, 4, poly_arg_none());
      PolyUOp *flag = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(active != 0));
      PolyUOp *gate = poly_uop1(ctx, POLY_OP_IF, POLY_VOID, flag, poly_arg_none());
      PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, value, poly_arg_none());
      PolyUOp *end = poly_uop1(ctx, POLY_OP_ENDIF, POLY_VOID, gate, poly_arg_none());
      PolyUOp *linear[] = {one,    four,  shape, out,  y,     xx, index,
                           scalar, value, flag,  gate, store, end};
      float data[] = {11, 11, 11, 11};
      void *args[] = {data};
      int rc = poly_interp_eval(ctx, linear, (int)(sizeof(linear) / sizeof(linear[0])), args, 1);
      poly_ctx_destroy(ctx);
      ASSERT_TRUE(x && active ? rc < 0 : rc == 0);
      for (int i = 0; i < 4; i++)
        ASSERT_FLOAT_EQ(data[i], !x && active ? 7 : 11, 0);
    }
  }
  PASS();
}

TEST(codegen, interp_loop_local_storage_is_reclaimed) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_uop_param(ctx, POLY_INT32, 1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *reg = poly_test_uop_param(ctx, POLY_INT32, 1, 0, POLY_ADDR_REG);
  PolyUOp *three = poly_uop_const_int(ctx, 3);
  PolyUOp *loop =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, three, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *ri = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, reg, zero, poly_arg_none());
  PolyUOp *oi = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, zero, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, loop, poly_arg_none());
  PolyUOp *rs = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, ri, value, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, ri, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, oi, load, poly_arg_none());
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, loop, poly_arg_none());
  PolyUOp *linear[] = {out->src[0], out,   three, loop, reg,   zero, ri,
                       oi,          value, rs,    load, store, end};
  int32_t result = -1;
  void *args[] = {&result};
  int rc = poly_interp_eval(ctx, linear, (int)(sizeof(linear) / sizeof(linear[0])), args, 1);
  ASSERT_INT_EQ(rc, 0);
  ASSERT_INT_EQ(result, 2);
#ifdef POLY_TESTING
  for (int fail = 4; fail <= 5; fail++) {
    result = -1;
    poly_test_interp_alloc_fail_after(fail);
    rc = poly_interp_eval(ctx, linear, (int)(sizeof(linear) / sizeof(linear[0])), args, 1);
    poly_test_interp_alloc_fail_after(-1);
    ASSERT_TRUE(rc < 0);
    ASSERT_INT_EQ(result, fail - 4);
  }
#endif
  poly_ctx_destroy(ctx);
  /* LSan must reclaim all three bytearrays, not just the last value-table row. */
  PASS();
}

TEST(codegen, interp_if_masks_nested_stores_not_values) {
  /* PythonProgram keeps evaluating values under IF, but combines execution
   * masks for STORE. ENDIF restores the enclosing mask, not unconditional true. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_uop_param(ctx, POLY_INT32, 3, 0, POLY_ADDR_GLOBAL);
  PolyUOp *flags = poly_test_uop_param(ctx, POLY_BOOL, 2, 1, POLY_ADDR_GLOBAL);
  PolyUOp *data = poly_test_uop_param(ctx, POLY_INT32, 1, 2, POLY_ADDR_GLOBAL);
  PolyUOp *offsets[3], *oi[3], *fi[2];
  for (int i = 0; i < 3; i++) {
    offsets[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i));
    oi[i] = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, offsets[i], poly_arg_none());
    if (i < 2) fi[i] = poly_uop2(ctx, POLY_OP_INDEX, POLY_BOOL, flags, offsets[i], poly_arg_none());
  }
  PolyUOp *di = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, data, offsets[0], poly_arg_none());
  PolyUOp *a = poly_uop1(ctx, POLY_OP_LOAD, POLY_BOOL, fi[0], poly_arg_none());
  PolyUOp *b = poly_uop1(ctx, POLY_OP_LOAD, POLY_BOOL, fi[1], poly_arg_none());
  PolyUOp *outer = poly_uop1(ctx, POLY_OP_IF, POLY_VOID, a, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, di, poly_arg_none());
  PolyUOp *inner = poly_uop1(ctx, POLY_OP_IF, POLY_VOID, b, poly_arg_none());
  PolyUOp *stores[3];
  for (int i = 0; i < 3; i++)
    stores[i] = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, oi[i], value, poly_arg_none());
  PolyUOp *inner_end = poly_uop1(ctx, POLY_OP_ENDIF, POLY_VOID, inner, poly_arg_none());
  PolyUOp *outer_end = poly_uop1(ctx, POLY_OP_ENDIF, POLY_VOID, outer, poly_arg_none());
  PolyUOp *linear[] = {
      out,   flags,     data,      offsets[0], offsets[1], offsets[2], oi[0], oi[1],
      oi[2], fi[0],     fi[1],     di,         a,          b,          outer, value,
      inner, stores[0], inner_end, stores[1],  outer_end,  stores[2],
  };
  int n = (int)(sizeof(linear) / sizeof(linear[0]));
  for (int av = 0; av < 2; av++) {
    for (int bv = 0; bv < 2; bv++) {
      int32_t output[] = {-1, -1, -1}, input = 17;
      bool conditions[] = {av != 0, bv != 0};
      void *args[] = {output, conditions, &input};
      int rc = poly_interp_eval(ctx, linear, n, args, 3);
      if (rc != 0) {
        poly_ctx_destroy(ctx);
        FAIL("INTERP rejected nested IF/ENDIF");
      }
      ASSERT_INT_EQ(output[0], av && bv ? 17 : -1);
      ASSERT_INT_EQ(output[1], av ? 17 : -1);
      ASSERT_INT_EQ(output[2], 17);
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, interp_store_converts_to_destination_storage) {
  bool correct = true;
  for (int lanes = 1; lanes <= 4; lanes *= 4) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT32, 4, 0, POLY_ADDR_GLOBAL);
    PolyUOp *address = poly_uop3(
        ctx, POLY_OP_SHRINK, POLY_FLOAT32, out, poly_uop_const_int(ctx, 0),
        poly_uop_const_int(ctx, lanes), poly_arg_none()
    );
    PolyUOp *items[4];
    for (int i = 0; i < lanes; i++)
      items[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(11 + i));
    PolyUOp *value = lanes == 1 ? items[0] : poly_uop_stack(ctx, items, lanes);
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store(ctx, address, value));
    int n = 0;
    PolyUOp **linear = poly_uop_toposort_ex_alloc(ctx, sink, &n, NULL, false);
    float result[4] = {0};
    void *args[] = {result};
    correct &= poly_interp_eval(ctx, linear, n, args, 1) == 0;
    for (int i = 0; i < lanes; i++)
      correct &= result[i] == 11 + i;
    free(linear);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, interp_store_packs_wide_integer_and_rejects_invalid_conversion) {
  bool correct = true;
  for (int mode = 0; mode < 4; mode++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyDType dst = mode == 0 || mode == 3 ? POLY_UINT8 : mode == 1 ? POLY_INT32 : POLY_UINT32;
    PolyDType src = mode == 0 || mode == 3 ? POLY_UINT32 : mode == 1 ? POLY_FLOAT32 : POLY_INT32;
    PolyUOp *out = poly_test_uop_param(ctx, dst, mode == 3 ? 1 : 8, 0, POLY_ADDR_GLOBAL);
    PolyUOp *address = poly_uop_index(ctx, out, (PolyUOp *[]){poly_uop_const_int(ctx, 0)}, 1);
    PolyUOp *value = poly_uop0(
        ctx, POLY_OP_CONST, src,
        mode == 1 ? poly_arg_float(1.5) : poly_arg_int(mode == 0 ? 0x12345678 : -1)
    );
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store(ctx, address, value));
    int n = 0;
    PolyUOp **linear = poly_uop_toposort_ex_alloc(ctx, sink, &n, NULL, false);
    uint32_t result[8] = {0};
    void *args[] = {result};
    int rc = poly_interp_eval(ctx, linear, n, args, 1);
    if (mode == 0) {
      uint8_t *bytes = (uint8_t *)result;
      correct &= rc == 0 && bytes[0] == 0x78 && bytes[1] == 0x56 && bytes[2] == 0x34 &&
                 bytes[3] == 0x12 && bytes[4] == 0;
    } else
      correct &= rc != 0 && result[0] == 0;
    free(linear);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, interp_float_to_narrow_integer_wraps) {
  /* PythonProgram CAST truncates after converting to int, including negatives. */
  PolyDType types[] = {POLY_INT8, POLY_UINT8, POLY_INT16, POLY_UINT16};
  const int expected[] = {16, 16, -240, 65296};
  for (int i = 0; i < 4; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = poly_test_uop_param(ctx, POLY_INT32, 1, 0, POLY_ADDR_GLOBAL);
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, zero, poly_arg_none());
    PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(-240.5));
    PolyUOp *narrow = poly_uop1(ctx, POLY_OP_CAST, types[i], value, poly_arg_none());
    PolyUOp *wide = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, narrow, poly_arg_none());
    PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, wide, poly_arg_none());
    PolyUOp *linear[] = {out, zero, index, value, narrow, wide, store};
    int32_t result = 0;
    void *args[] = {&result};
    int rc = poly_interp_eval(ctx, linear, 7, args, 1);
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(result, expected[i]);
  }
  PASS();
}

TEST(codegen, interp_float_to_wide_integer_wraps_and_rejects_nonfinite) {
  /* Pinned PythonProgram: int() then ctypes truncation, so finite values wrap
   * modulo 2^bits, and int() raises for inf and NaN. */
  PolyDType types[] = {POLY_INT32, POLY_UINT32, POLY_INT64, POLY_UINT64};
  double input[] = {0x1p31, 0x1p32, 0x1p63, 0x1p64, -0x1p64, 3.75, -1.5, INFINITY, -INFINITY, NAN};
  const uint64_t expected[4][7] = {
      {0x80000000u, 0, 0, 0, 0, 3, 0xffffffffu},
      {0x80000000u, 0, 0, 0, 0, 3, 0xffffffffu},
      {UINT64_C(1) << 31, UINT64_C(1) << 32, UINT64_C(1) << 63, 0, 0, 3, UINT64_MAX},
      {UINT64_C(1) << 31, UINT64_C(1) << 32, UINT64_C(1) << 63, 0, 0, 3, UINT64_MAX}};
  for (int t = 0; t < 4; t++) {
    for (int i = 0; i < 10; i++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *out = poly_test_uop_param(ctx, types[t], 1, 0, POLY_ADDR_GLOBAL);
      PolyUOp *zero = poly_uop_const_int(ctx, 0);
      PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, types[t], out, zero, poly_arg_none());
      PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT64, poly_arg_float(input[i]));
      PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, types[t], value, poly_arg_none());
      PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, cast, poly_arg_none());
      PolyUOp *linear[] = {out, zero, index, value, cast, store};
      uint64_t result = 0;
      void *args[] = {&result};
      int rc = poly_interp_eval(ctx, linear, 6, args, 1);
      poly_ctx_destroy(ctx);
      if (i >= 7) {
        ASSERT_TRUE(rc != 0);
        continue;
      }
      ASSERT_INT_EQ(rc, 0);
      if (types[t].bitsize == 32) result &= 0xffffffffu;
      ASSERT_TRUE(result == expected[t][i]);
    }
  }
  PASS();
}

TEST(codegen, interp_floating_cast_rounds_before_widening) {
  /* PythonProgram CAST uses dtype.truncate even when no narrow STORE follows. */
  PolyDType types[] = {POLY_BFLOAT16, POLY_BFLOAT16, POLY_BFLOAT16, POLY_FLOAT32};
  double input[] = {1.005859375, 1.00390625, -1.01171875, 16777217.0};
  double expected[] = {1.0078125, 1.0, -1.015625, 16777216.0};
  for (int i = 0; i < 4; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT64, 1, 0, POLY_ADDR_GLOBAL);
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT64, out, zero, poly_arg_none());
    PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT64, poly_arg_float(input[i]));
    PolyUOp *narrow = poly_uop1(ctx, POLY_OP_CAST, types[i], value, poly_arg_none());
    PolyUOp *wide = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT64, narrow, poly_arg_none());
    PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, wide, poly_arg_none());
    PolyUOp *linear[] = {out, zero, index, value, narrow, wide, store};
    double result = 0;
    void *args[] = {&result};
    int rc = poly_interp_eval(ctx, linear, 7, args, 1);
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_FLOAT_EQ(result, expected[i], 0.0);
  }
  PASS();
}

TEST(codegen, interp_bfloat16_alu_rounds_nearest_even) {
  for (int sign = -1; sign <= 1; sign += 2) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT64, 1, 0, POLY_ADDR_GLOBAL);
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT64, out, zero, poly_arg_none());
    PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_BFLOAT16, poly_arg_float(sign));
    PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_BFLOAT16, poly_arg_float(sign * .005859375));
    PolyUOp *sum = poly_uop2(ctx, POLY_OP_ADD, POLY_BFLOAT16, a, b, poly_arg_none());
    PolyUOp *wide = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT64, sum, poly_arg_none());
    PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, wide, poly_arg_none());
    PolyUOp *linear[] = {out, zero, index, a, b, sum, wide, store};
    double result = 0;
    void *args[] = {&result};
    int rc = poly_interp_eval(ctx, linear, 8, args, 1);
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_FLOAT_EQ(result, sign * 1.0078125, 0.0);
  }
  PASS();
}

TEST(codegen, interp_bitcast_uint8_to_int8_reinterprets_sign_bit) {
  /* Pinned PythonProgram delegates BITCAST to uop/ops.py:1199-1207, which
   * packs with the uint8 format and unpacks the same byte as int8. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = poly_test_uop_param(ctx, POLY_INT32, 1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *in = poly_test_uop_param(ctx, POLY_UINT8, 1, 1, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, zero, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT8, in, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_UINT8, in_idx, poly_arg_none());
  PolyUOp *signed_byte = poly_uop1(ctx, POLY_OP_BITCAST, POLY_INT8, load, poly_arg_none());
  PolyUOp *wide = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, signed_byte, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, wide, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, store);
  PolyUOp *linear[] = {
      out, in, zero, out_idx, in_idx, load, signed_byte, wide, store, sink,
  };

  uint8_t input = 159;
  int32_t output = 0;
  void *args[] = {&output, &input};
  ASSERT_INT_EQ(
      poly_interp_eval(ctx, linear, (int)(sizeof(linear) / sizeof(linear[0])), args, 2), 0
  );
  ASSERT_INT_EQ(output, -97);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, interp_shaped_load_store_uses_max_numel) {
  /* Tinygrad PythonProgram iterates shaped LOAD/STORE values by max_numel,
   * not scalar dtype count (runtime/ops_python.py:84-88,133-138). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyParamArg out_arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL};
  PolyParamArg in_arg = {.slot = 1, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *out = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&out_arg));
  PolyUOp *in = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&in_arg));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *length = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *out_src[] = {out, zero, length};
  PolyUOp *in_src[] = {in, zero, length};
  PolyUOp *out_view = poly_uop(ctx, POLY_OP_SHRINK, POLY_FLOAT32, out_src, 3, poly_arg_none());
  PolyUOp *in_view = poly_uop(ctx, POLY_OP_SHRINK, POLY_FLOAT32, in_src, 3, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_view, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_view, load, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  ASSERT_INT_EQ(poly_uop_max_numel(ctx, load), 4);
  ASSERT_TRUE(poly_dtype_eq(load->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(store->n_src, 2);
  ASSERT_PTR_EQ(store->src[0], out_view);
  ASSERT_PTR_EQ(store->src[1], load);

  int n_linear = 0;
  PolyUOp **linear = poly_uop_toposort_alloc(ctx, sink, &n_linear);
  ASSERT_NOT_NULL(linear);
  float input[] = {1.0f, 2.0f, 4.0f, 8.0f};
  float output[] = {0.0f, 0.0f, 0.0f, 0.0f};
  void *args[] = {output, input};
  ASSERT_INT_EQ(poly_interp_eval(ctx, linear, n_linear, args, 2), 0);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(output[i], input[i], 0.0);

  poly_uop_toposort_free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, interp_sparse_param_slots_consume_compact_runtime_args) {
  /* Tinygrad 2026-08-22/a9069c177a9d PythonProgram consumes PARAM buffers in
   * linear occurrence order after ProgramInfo.globals selects sparse slots. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *in = program_param(ctx, POLY_FLOAT32, 1, 3);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, zero, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, in, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_idx, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, load, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  int n_linear = 0;
  PolyUOp **linear = poly_uop_toposort_alloc(ctx, sink, &n_linear);
  ASSERT_NOT_NULL(linear);
  int64_t slots[2] = {-1, -1};
  int n_params = 0;
  for (int i = 0; i < n_linear; i++) {
    if (linear[i]->op != POLY_OP_PARAM) continue;
    ASSERT_TRUE(n_params < 2);
    slots[n_params++] = poly_program_buffer_slot(linear[i]);
  }
  ASSERT_INT_EQ(n_params, 2);
  ASSERT_INT_EQ(slots[0], 0);
  ASSERT_INT_EQ(slots[1], 3);

  float output = 0.0f, input = 7.25f;
  void *args[2] = {&output, &input};
  ASSERT_INT_EQ(poly_interp_eval(ctx, linear, n_linear, args, 2), 0);
  ASSERT_FLOAT_EQ(output, input, 0.0);

  poly_uop_toposort_free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, raw_bool_neg_matches_pinned_arithmetic_typed_identity) {
  /* PG-DIV-126. Keep the arithmetic NEG in the authored graph, but
   * eliminate bool(-x) before widening the result for a byte store. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = program_param(ctx, POLY_BOOL, 1, 0);
  PolyUOp *in = program_param(ctx, POLY_BOOL, 1, 1);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_BOOL, out, zero, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_BOOL, in, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_BOOL, in_idx, poly_arg_none());
  PolyUOp *neg = poly_uop1(ctx, POLY_OP_NEG, POLY_BOOL, load, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, neg, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  int n = 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(lin);
  ASSERT_INT_EQ(neg->op, POLY_OP_NEG);
  for (int i = 0; i < n; i++)
    ASSERT_TRUE(lin[i]->op != POLY_OP_NEG);
  char *src = poly_render_c(ctx, lin, n, "raw_bool_neg");
  ASSERT_NOT_NULL(src);
  ASSERT_TRUE(strstr(src, "(-") == NULL);
  ASSERT_NOT_NULL(strstr(src, "!="));
  ASSERT_TRUE(strstr(src, "(!") == NULL);

  PolyProgram *prog = poly_compile_c(src, "raw_bool_neg");
  ASSERT_NOT_NULL(prog);
  uint8_t in_false = 0, in_true = 1, out_value = 0;
  void *args[2] = {&out_value, &in_false};
  poly_program_call(prog, args, 2);
  ASSERT_INT_EQ(out_value, 0);
  args[1] = &in_true;
  out_value = 0;
  poly_program_call(prog, args, 2);
  ASSERT_INT_EQ(out_value, 1);

  args[1] = &in_false;
  out_value = 1;
  ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n, args, 2), 0);
  ASSERT_INT_EQ(out_value, 0);
  for (int i = 1; i < 256; i++) {
    uint8_t input = i;
    args[1] = &input;
    out_value = 0;
    ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n, args, 2), 0);
    ASSERT_INT_EQ(out_value, 1);
    out_value = 0;
    poly_program_call(prog, args, 2);
    ASSERT_INT_EQ(out_value, 1);
    ASSERT_INT_EQ(input, i);
  }

  char *wgsl = poly_render_wgsl(ctx, lin, n, "raw_bool_neg_wgsl");
  ASSERT_NOT_NULL(wgsl);
  ASSERT_TRUE(strstr(wgsl, "(!") == NULL);

  poly_program_destroy(prog);
  free(wgsl);
  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, e2e_vecadd) {
  /* c[i] = a[i] + b[i] for i in 0..9 */
  VecKernel k = make_vec_binop(POLY_OP_ADD, 10);
  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(k.ctx, k.sink, &n);
  char *src = poly_render_c(k.ctx, lin, n, "vecadd");

  PolyProgram *prog = poly_compile_c(src, "vecadd");
  ASSERT_NOT_NULL(prog);

  float a[10], b[10], c[10];
  for (int i = 0; i < 10; i++) {
    a[i] = (float)(i + 1); /* 1, 2, ..., 10 */
    b[i] = (float)((i + 1) * 10); /* 10, 20, ..., 100 */
    c[i] = 0.0f;
  }

  void *args[3] = {a, b, c};
  poly_program_call(prog, args, 3);

  for (int i = 0; i < 10; i++) {
    ASSERT_FLOAT_EQ(c[i], a[i] + b[i], 1e-6);
  }

  poly_program_destroy(prog);
  free(src);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, e2e_vecmul) {
  /* c[i] = a[i] * b[i] for i in 0..7 */
  VecKernel k = make_vec_binop(POLY_OP_MUL, 8);
  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(k.ctx, k.sink, &n);
  char *src = poly_render_c(k.ctx, lin, n, "vecmul");

  PolyProgram *prog = poly_compile_c(src, "vecmul");
  ASSERT_NOT_NULL(prog);

  float a[8], b[8], c[8];
  for (int i = 0; i < 8; i++) {
    a[i] = (float)(i + 1);
    b[i] = 0.5f;
    c[i] = 0.0f;
  }

  void *args[3] = {a, b, c};
  poly_program_call(prog, args, 3);

  for (int i = 0; i < 8; i++) {
    ASSERT_FLOAT_EQ(c[i], a[i] * 0.5f, 1e-6);
  }

  poly_program_destroy(prog);
  free(src);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, e2e_vecsub) {
  /* c[i] = a[i] - b[i] for i in 0..3 */
  VecKernel k = make_vec_binop(POLY_OP_SUB, 4);
  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(k.ctx, k.sink, &n);
  char *src = poly_render_c(k.ctx, lin, n, "vecsub");

  PolyProgram *prog = poly_compile_c(src, "vecsub");
  ASSERT_NOT_NULL(prog);

  float a[4] = {10, 20, 30, 40};
  float b[4] = {1, 2, 3, 4};
  float c[4] = {0};

  void *args[3] = {a, b, c};
  poly_program_call(prog, args, 3);

  for (int i = 0; i < 4; i++) {
    ASSERT_FLOAT_EQ(c[i], a[i] - b[i], 1e-6);
  }

  poly_program_destroy(prog);
  free(src);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

/* WGSL renderer tests */

TEST(codegen, wgsl_self_compare_uses_nan_bits_like_pinned) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType floats[] = {POLY_FLOAT16, POLY_FLOAT32};
  PolyDType uints[] = {POLY_UINT16, POLY_UINT32};
  int64_t masks[] = {0x7fff, 0x7fffffff}, infinities[] = {0x7c00, 0x7f800000};
  bool matches = true;
  for (int i = 0; i < 2; i++) {
    PolyUOp *x = poly_uop0(ctx, POLY_OP_PARAM, floats[i], poly_arg_int(i));
    PolyUOp *bits = poly_uop1(ctx, POLY_OP_BITCAST, uints[i], x, poly_arg_none());
    PolyUOp *mask = poly_uop0(ctx, POLY_OP_CONST, uints[i], poly_arg_int(masks[i]));
    PolyUOp *inf = poly_uop0(ctx, POLY_OP_CONST, uints[i], poly_arg_int(infinities[i]));
    PolyUOp *absbits = poly_uop2(ctx, POLY_OP_AND, uints[i], bits, mask, poly_arg_none());
    PolyUOp *isnan = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, inf, absbits, poly_arg_none());
    PolyUOp *truth = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
    PolyUOp *notnan = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, isnan, truth, poly_arg_none());
    PolyUOp *ne = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, x, x, poly_arg_none());
    PolyUOp *eq = poly_uop2(ctx, POLY_OP_CMPEQ, POLY_BOOL, x, x, poly_arg_none());
    matches &= poly_graph_rewrite(ctx, ne, poly_pm_wgsl_extra()) == isnan;
    matches &= poly_graph_rewrite(ctx, eq, poly_pm_wgsl_extra()) == notnan;
    PolyUOp *y = poly_uop0(ctx, POLY_OP_PARAM, floats[i], poly_arg_int(i + 2));
    PolyUOp *other = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, x, y, poly_arg_none());
    /* dff473bce: general inequality also retains unordered operands. */
    PolyUOp *lowered = poly_graph_rewrite(ctx, other, poly_pm_wgsl_extra());
    int n = 0;
    PolyUOp **topo = poly_uop_toposort(ctx, lowered, &n);
    matches &=
        lowered && lowered->op == POLY_OP_OR && count_lin_ops(topo, n, POLY_OP_BITCAST) == 2 &&
        count_lin_ops(topo, n, POLY_OP_CMPLT) == 4 && count_lin_ops(topo, n, POLY_OP_CMPNE) == 0;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(codegen, wgsl_keeps_unsafe_scale_products_separate) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *in = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *x = poly_uop_load(ctx, poly_uop_index(ctx, in, &zero, 1));
  PolyUOp *dst = poly_uop_index(ctx, out, &zero, 1);
  const double scales[] = {0.5, 0x1p-70, 0x1p-80, 0x1p80};
  for (int i = 0; i < 4; i++) {
    PolyUOp *c = poly_uop_const_dtype(ctx, poly_arg_float(scales[i]), POLY_FLOAT32);
    PolyUOp *y = poly_uop_mul(ctx, poly_uop_mul(ctx, x, c), c);
    int n = 0;
    PolyUOp **linear = poly_uop_toposort_alloc(ctx, poly_uop_store_val(ctx, dst, y), &n);
    char *source = poly_render_wgsl(ctx, linear, n, "scale");
    ASSERT_NOT_NULL(source);
    bool kept = strstr(source, "fma(") != NULL;
    free(source);
    free(linear);
    ASSERT_INT_EQ(kept, i != 0);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, wgsl_bounds_inline_expression_complexity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *in = poly_test_program_param(ctx, POLY_INT32, 1, 0);
  PolyUOp *out = poly_test_program_param(ctx, POLY_INT32, 1, 1);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *x =
      poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, poly_uop_index(ctx, in, &zero, 1), poly_arg_none());
  bool ok = true;
  /* Flattened associative expressions and deeply nested unary expressions
   * both exhausted Chrome's WGSL parser under unrestricted single-use inlining. */
  for (int unary = 0; unary < 2; unary++) {
    PolyUOp *value = unary ? x : NULL;
    for (int i = 0; i < 1024; i++) {
      if (unary)
        value = poly_uop1(ctx, POLY_OP_NEG, POLY_INT32, value, poly_arg_none());
      else {
        PolyUOp *eq = poly_uop2(
            ctx, POLY_OP_CMPEQ, POLY_BOOL, x, poly_uop_const(ctx, poly_arg_int(i), POLY_INT32),
            poly_arg_none()
        );
        value = value ? poly_uop2(ctx, POLY_OP_OR, POLY_BOOL, value, eq, poly_arg_none()) : eq;
      }
    }
    if (!unary)
      value = poly_uop3(
          ctx, POLY_OP_WHERE, POLY_INT32, value, poly_uop_const(ctx, poly_arg_int(1), POLY_INT32),
          poly_uop_const(ctx, poly_arg_int(0), POLY_INT32), poly_arg_none()
      );
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, out, &zero, 1), value, poly_arg_none()
    );
    int count = 0;
    PolyUOp **linear = poly_uop_toposort_alloc(ctx, store, &count);
    char *source = poly_render_wgsl(ctx, linear, count, "bounded_expression");
    ok &= source != NULL;
    int syntax = 0, temporaries = 0;
    for (const char *c = source; c && *c; c++) {
      if (*c == '\n') {
        ok &= syntax < 512;
        syntax = 0;
      } else if (strchr("()[]+-*/%&|^!~<>=,", *c))
        syntax++;
      if (strncmp(c, "var alu", 7) == 0) temporaries++;
    }
    ok &= temporaries > 1;
    free(source);
    poly_uop_toposort_free(linear);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, wgsl_pinned_expression_emission) {
  VecKernel k = make_vec_binop(POLY_OP_ADD, 10);
  int n = 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(k.ctx, k.sink, &n);
  char *saved = getenv("EXPAND_SSA") ? strdup(getenv("EXPAND_SSA")) : NULL;
  unsetenv("EXPAND_SSA");
  char *compact = poly_render_wgsl(k.ctx, lin, n, "compact");
  setenv("EXPAND_SSA", "1", 1);
  char *expanded = poly_render_wgsl(k.ctx, lin, n, "expanded");
  if (saved)
    setenv("EXPAND_SSA", saved, 1);
  else
    unsetenv("EXPAND_SSA");
  free(saved);
  /* Pinned CStyleLanguage._render: keep global loads, inline one-use ADD,
   * and declare at the UOp's position inside the loop, not at function entry. */
  bool ok = compact && expanded && !strstr(compact, "var alu") &&
            strstr(expanded, "var alu0: f32 = (val0+val1);") &&
            strstr(compact, "data2_10[Lidx0] = (val0+val1);");
  const char *loop = compact ? strstr(compact, "for (") : NULL;
  const char *load = compact ? strstr(compact, "var val0: f32 = ") : NULL;
  ok &= loop && load && loop < load;
  float a[10], b[10], out[10] = {0};
  for (int i = 0; i < 10; i++) {
    a[i] = (float)i - 5;
    b[i] = (float)i * .25f;
  }
  void *args[] = {a, b, out};
  ok &= poly_interp_eval(k.ctx, lin, n, args, 3) == 0;
  for (int i = 0; i < 10; i++)
    ok &= out[i] == a[i] + b[i];
  free(compact);
  free(expanded);
  free(lin);
  poly_ctx_destroy(k.ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, wgsl_register_load_use_counts) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *size = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyParamArg reg_arg = {.slot = 0, .addrspace = POLY_ADDR_REG};
  PolyUOp *reg = poly_uop1(ctx, POLY_OP_BUFFER, POLY_FLOAT32, size, poly_arg_param(&reg_arg));
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1));
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, reg, zero, poly_arg_none());
  PolyUOp *init = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, one, poly_arg_none());
  PolyUOp *ready = poly_uop2(ctx, POLY_OP_AFTER, POLY_FLOAT32, reg, init, poly_arg_none());
  PolyUOp *read_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, ready, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, read_idx, poly_arg_none());
  PolyUOp *twice = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, load, load, poly_arg_none());
  PolyUOp *write = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, twice, poly_arg_none());
  PolyUOp *dst = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, zero, poly_arg_none());
  PolyUOp *save = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, dst, load, poly_arg_none());
  PolyUOp *lin[] = {size,  reg,      out,  zero,  one,   idx, init,
                    ready, read_idx, load, twice, write, dst, save};
  int n = sizeof(lin) / sizeof(*lin);
  char *source = poly_render_wgsl(ctx, lin, n, "reg_uses");
  /* Three source edges must keep the old register value before its write. */
  bool ok = source && strstr(source, "var val0: f32 = r0[0];") &&
            strstr(source, "r0[0] = (val0+val0);") && strstr(source, "data0_1[0] = val0;");
  float result = 0;
  void *args[] = {&result};
  ok &= poly_interp_eval(ctx, lin, n, args, 1) == 0 && result == 1;
  free(source);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, wgsl_left_shift_matches_pinned_bitcasts) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = program_param(ctx, POLY_INT32, 1, 0);
  PolyUOp *amount = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  PolyUOp *cast_amount = poly_uop_cast(ctx, amount, POLY_UINT32);
  PolyUOp *bits = poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT32, x, poly_arg_none());
  PolyUOp *shift = poly_uop2(ctx, POLY_OP_SHL, POLY_UINT32, bits, cast_amount, poly_arg_none());
  PolyUOp *expected = poly_uop1(ctx, POLY_OP_BITCAST, POLY_INT32, shift, poly_arg_none());
  PolyUOp *raw = poly_uop2(ctx, POLY_OP_SHL, POLY_INT32, x, amount, poly_arg_none());
  bool ok = poly_graph_rewrite(ctx, raw, poly_pm_wgsl_extra()) == expected;
  /* The pin leaves an already-u32 count alone and keeps signed right shift. */
  PolyUOp *ready = poly_uop2(ctx, POLY_OP_SHL, POLY_INT32, x, cast_amount, poly_arg_none());
  ok &= poly_graph_rewrite(ctx, ready, poly_pm_wgsl_extra()) == ready;
  PolyUOp *right = poly_uop2(ctx, POLY_OP_SHR, POLY_INT32, x, amount, poly_arg_none());
  PolyUOp *right_expected =
      poly_uop2(ctx, POLY_OP_SHR, POLY_INT32, x, cast_amount, poly_arg_none());
  ok &= poly_graph_rewrite(ctx, right, poly_pm_wgsl_extra()) == right_expected;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, render_wgsl_vecadd) {
  VecKernel k = make_vec_binop(POLY_OP_ADD, 10);
  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(k.ctx, k.sink, &n);
  char *src = poly_render_wgsl(k.ctx, lin, n, "vecadd");

  /* preamble: INFINITY uniform at binding(0) */
  ASSERT_NOT_NULL(strstr(src, "fn nan()"));
  ASSERT_NOT_NULL(strstr(src, "var<uniform> INFINITY"));
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(0)"));

  /* buffer bindings: offset by +1 (binding 0 = INFINITY) */
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(1)"));
  ASSERT_NOT_NULL(strstr(src, "var<storage,read_write> data0_10: array<f32>"));
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(2)"));
  ASSERT_NOT_NULL(strstr(src, "var<storage,read_write> data1_10: array<f32>"));
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(3)"));
  ASSERT_NOT_NULL(strstr(src, "var<storage,read_write> data2_10: array<f32>"));

  /* compute shader entry point: workgroup_id + local_invocation_id */
  ASSERT_NOT_NULL(strstr(src, "@compute @workgroup_size(1)"));
  ASSERT_NOT_NULL(strstr(src, "fn vecadd("));
  ASSERT_NOT_NULL(strstr(src, "@builtin(workgroup_id) gindex"));
  ASSERT_NOT_NULL(strstr(src, "@builtin(local_invocation_id) lindex"));

  /* loop */
  ASSERT_NOT_NULL(strstr(src, "for (var Lidx0: i32 = 0; Lidx0 < 10; Lidx0++)"));

  /* array indexing (not pointer arithmetic) */
  ASSERT_NOT_NULL(strstr(src, "data0_10[Lidx0]"));
  ASSERT_NOT_NULL(strstr(src, "data1_10[Lidx0]"));
  ASSERT_NOT_NULL(strstr(src, "data2_10[Lidx0]"));

  /* variable declarations with WGSL types */
  ASSERT_NOT_NULL(strstr(src, "var val0: f32"));
  ASSERT_NOT_NULL(strstr(src, "var val1: f32"));
  ASSERT_TRUE(strstr(src, "var alu0: f32") == NULL);
  ASSERT_NOT_NULL(strstr(src, "data2_10[Lidx0] = (val0+val1);"));

  /* no C-style wrapper */
  ASSERT_TRUE(strstr(src, "_call") == NULL);

  free(src);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, render_wgsl_vecmul) {
  VecKernel k = make_vec_binop(POLY_OP_MUL, 8);
  int n;
  PolyUOp **lin = poly_linearize_webgpu(k.ctx, k.sink, &n);
  char *src = poly_render_wgsl(k.ctx, lin, n, "vecmul");

  ASSERT_NOT_NULL(strstr(src, "fn vecmul("));
  ASSERT_NOT_NULL(strstr(src, "@compute @workgroup_size(2,1,1)"));
  ASSERT_NOT_NULL(strstr(src, "var lidx0: i32 = i32(lindex.x);"));
  /* The tinygrad-style recursive tuplize tiebreak may order vector lanes as
   * offsets first and base lane last. The semantic contract is four scalar
   * stores to the four lanes, not a specific temporary-number pairing. */
  ASSERT_NOT_NULL(strstr(src, "data2_8[alu0] ="));
  ASSERT_NOT_NULL(strstr(src, "data2_8[alu1] ="));
  ASSERT_NOT_NULL(strstr(src, "data2_8[alu2] ="));
  int stores = 0;
  for (const char *p = src; (p = strstr(p, "data2_8[")); p++)
    stores++;
  ASSERT_INT_EQ(stores, 4); /* The one-use base index now renders inline. */
  ASSERT_NOT_NULL(strstr(src, "*")); /* multiply operator */
  ASSERT_TRUE(strstr(src, "for (var ridx0") == NULL);
  ASSERT_TRUE(strstr(src, "vec4<f32>") == NULL);

  free(src);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, webgpu_preserves_native_sin_without_long_shift) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *p1 = program_param(ctx, POLY_FLOAT32, 4, 1);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(4));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, range, poly_arg_none());
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_idx, poly_arg_none());
  PolyUOp *sin_uop = poly_uop1(ctx, POLY_OP_SIN, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, sin_uop, poly_arg_none());
  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n = 0;
  PolyUOp **lin = poly_linearize_webgpu(ctx, sink, &n);
  ASSERT_NOT_NULL(lin);
  /* The four-element loop may be scalarized into four native SINs.  The
   * renderer contract is that SIN survives lowering, not a particular
   * scalarization width or count. */
  ASSERT_TRUE(count_lin_ops(lin, n, POLY_OP_SIN) > 0);
  for (int i = 0; i < n; i++) {
    PolyDType scalar = lin[i]->dtype;
    ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
  }

  char *src = poly_render_wgsl(ctx, lin, n, "native_sin");
  ASSERT_NOT_NULL(src);
  ASSERT_NOT_NULL(strstr(src, "sin("));
  ASSERT_TRUE(strstr(src, "<<32u") == NULL);
  ASSERT_TRUE(strstr(src, "<< 32u") == NULL);

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, full_rewrite_casts_float_alu_operands_before_decomposition) {
  /* Current tinygrad codegen/__init__.py:252-257,365 keeps the Tensor-stage
   * SIN(float <- int) topology, then legalizes its operand immediately before
   * decompositions.  Final renderers must never depend on an implicit numeric
   * conversion or reinterpret an integer lane as float. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *input = program_param(ctx, POLY_INT32, 1, 0);
  PolyUOp *output = program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, input, zero, poly_arg_none());
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, output, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, in_idx, poly_arg_none());
  PolyUOp *sin_uop = poly_uop1(ctx, POLY_OP_SIN, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, sin_uop, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());

  PolyRewriteOpts opts = {
      .optimize = false,

      .caps =
          {.has_mulacc = true,
           .has_max = true,
           .has_exp2 = true,
           .has_log2 = true,
           .has_sin = true,
           .has_fdiv = true,
           .has_int64 = true,
           .max_vec_width = 1},
      .device = POLY_DEVICE_INTERP,
      .opt_policy = POLY_OPT_HEURISTIC,
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0, n_sin = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op != POLY_OP_SIN) continue;
    n_sin++;
    ASSERT_TRUE(poly_dtype_eq(topo[i]->dtype, POLY_FLOAT32));
    ASSERT_INT_EQ(topo[i]->n_src, 1);
    ASSERT_INT_EQ(topo[i]->src[0]->op, POLY_OP_CAST);
    ASSERT_TRUE(poly_dtype_eq(topo[i]->src[0]->dtype, POLY_FLOAT32));
    ASSERT_INT_EQ(topo[i]->src[0]->n_src, 1);
    ASSERT_TRUE(poly_dtype_eq(topo[i]->src[0]->src[0]->dtype, POLY_INT32));
  }
  ASSERT_INT_EQ(n_sin, 1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, webgpu_keeps_reciprocal_without_fdiv_like_pinned_wgsl) {
  /* Pinned WGSLRenderer inherits RECIPROCAL from CStyleLanguage and does not
   * advertise FDIV (renderer/wgsl.py:56-66). */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *in = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 4, 1);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(4));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, in, range, poly_arg_none());
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_idx, poly_arg_none());
  PolyUOp *reciprocal = poly_uop1(ctx, POLY_OP_RECIPROCAL, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, reciprocal, poly_arg_none());
  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, end);

  int n = 0;
  PolyUOp **lin = poly_linearize_webgpu(ctx, sink, &n);
  ASSERT_NOT_NULL(lin);
  ASSERT_TRUE(count_lin_ops(lin, n, POLY_OP_RECIPROCAL) > 0);
  ASSERT_INT_EQ(count_lin_ops(lin, n, POLY_OP_FDIV), 0);

  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, clang_bf16_roundtrip_keeps_rounding_before_render) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *in = program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, zero, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, in, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_idx, poly_arg_none());
  PolyUOp *value = poly_uop_cast(ctx, poly_uop_cast(ctx, load, POLY_BFLOAT16), POLY_FLOAT32);
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, value, poly_arg_none())
  );
  PolyRewriteOpts opts = {
      .caps = poly_c_renderer_caps(),
      .device = POLY_DEVICE_CPU,
      .extra_matcher = poly_clang_renderer_extra_matcher(),
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  int n = 0, shifts = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, rewritten, &n);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n; i++)
    shifts += topo[i]->op == POLY_OP_SHR;
  poly_uop_toposort_free(topo);
  ASSERT_TRUE(shifts > 0); /* A float->BF16->float cast is not an identity. */
  int previous = poly_get_emulated_dtypes();
  ASSERT_INT_EQ(poly_set_emulated_dtypes(1 << poly_dtype_id_by_name("bfloat16")), 0);
  PolyUOp *emulated = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  poly_set_emulated_dtypes(previous);
  ASSERT_NOT_NULL(emulated);
  topo = poly_uop_toposort_alloc(ctx, emulated, &n);
  shifts = 0;
  for (int i = 0; i < n; i++)
    shifts += topo[i]->op == POLY_OP_SHR;
  poly_uop_toposort_free(topo);
  /* v0.15 rounds explicit casts even when a fused consumer reads FP32. */
  ASSERT_INT_EQ(shifts, 4);
  PolyUOp **ops = poly_do_linearize(ctx, emulated, &n);
  ASSERT_NOT_NULL(ops);
  float x = 1.1f, result = 0;
  void *args[] = {&result, &x};
  int rc = poly_interp_eval(ctx, ops, n, args, 2);
  free(ops);
  ASSERT_INT_EQ(rc, 0);
  ASSERT_FLOAT_EQ(result, 1.1015625f, 0.0);
  ASSERT_TRUE(poly_full_rewrite_to_sink_ex(ctx, sink, opts) == rewritten);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, webgpu_decomposes_bf16_before_wgsl_render) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *in = program_param(ctx, POLY_BFLOAT16, 4, 1);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, range, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_BFLOAT16, in, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_BFLOAT16, in_idx, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, value, poly_arg_none())
  );

  PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n_topo; i++) {
    PolyDType scalar = topo[i]->dtype;
    ASSERT_FALSE(
        scalar.priority == POLY_BFLOAT16.priority && strcmp(scalar.name, POLY_BFLOAT16.name) == 0
    );
  }

  int n_lin = 0;
  PolyUOp **lin = poly_do_linearize(ctx, rewritten, &n_lin);
  ASSERT_NOT_NULL(lin);
  char *src = poly_render_wgsl(ctx, lin, n_lin, "bf16_to_f32");
  ASSERT_NOT_NULL(src);
  ASSERT_NOT_NULL(strstr(src, "array<atomic<u32>>"));
  ASSERT_TRUE(strstr(src, "data1_4: array<f32>") == NULL);

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, webgpu_without_shader_f16_emulates_fp8_through_float32) {
  /* Tinygrad 2026-08-22/a9069c177a9d renderer/wgsl.py:104-105 and
   * codegen/decomp/dtype.py:198-206 select f32 when Target.arch omits
   * shader-f16. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *in = program_param(ctx, POLY_FP8E4M3, 4, 1);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, range, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FP8E4M3, in, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FP8E4M3, in_idx, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, value, poly_arg_none())
  );

  PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0, u8_loads = 0, half_nodes = 0, fp8_nodes = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n_topo; i++) {
    u8_loads += topo[i]->op == POLY_OP_LOAD && poly_dtype_eq(topo[i]->dtype, POLY_UINT8);
    half_nodes += poly_dtype_eq(topo[i]->dtype, POLY_FLOAT16);
    fp8_nodes += poly_dtype_is_fp8(topo[i]->dtype);
  }
  ASSERT_INT_EQ(u8_loads, 1);
  ASSERT_INT_EQ(half_nodes, 0);
  ASSERT_INT_EQ(fp8_nodes, 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, emulated_dtype_looped_max_preserves_accumulator_storage) {
  /* tinygrad #18278: even a four-element max needs a storage AFTER when
   * NOOPT keeps its reduction loop. Force emulation, including native half. */
  PolyDType types[] = {POLY_FLOAT16,     POLY_BFLOAT16,    POLY_FP8E4M3, POLY_FP8E5M2,
                       POLY_FP8E4M3FNUZ, POLY_FP8E5M2FNUZ, POLY_FLOAT32};
  for (size_t d = 0; d < sizeof(types) / sizeof(*types); d++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *input = poly_test_uop_param(ctx, POLY_FLOAT32, 4, 0, POLY_ADDR_GLOBAL);
    PolyUOp *output = poly_test_uop_param(ctx, POLY_FLOAT32, 1, 1, POLY_ADDR_GLOBAL);
    PolyUOp *range = poly_uop1(
        ctx, POLY_OP_RANGE, POLY_WEAKINT, poly_uop_const_int(ctx, 4),
        poly_arg_range(0, POLY_AXIS_REDUCE)
    );
    PolyUOp *load = poly_uop1(
        ctx, POLY_OP_LOAD, POLY_FLOAT32, poly_uop_index(ctx, input, &range, 1), poly_arg_none()
    );
    PolyUOp *sources[] = {poly_uop_cast(ctx, load, types[d]), range};
    PolyUOp *maximum =
        poly_uop(ctx, POLY_OP_REDUCE, types[d], sources, 2, poly_arg_reduce(POLY_OP_MAX, 0));
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *sink = poly_uop_sink1(
        ctx,
        poly_uop_store(
            ctx, poly_uop_index(ctx, output, &zero, 1), poly_uop_cast(ctx, maximum, POLY_FLOAT32)
        )
    );
    PolyRendererCaps caps = poly_c_renderer_caps();
    caps.supports_float16 = caps.supports_bfloat16 = false;
    PolyUOp *lowered = poly_full_rewrite_to_sink_ex(
        ctx, sink, (PolyRewriteOpts){.optimize = false, .caps = caps, .device = POLY_DEVICE_CPU}
    );
    int n = 0;
    PolyUOp **linear = lowered ? poly_do_linearize(ctx, lowered, &n) : NULL;
    char *code = linear ? poly_render_c(ctx, linear, n, "emulated_max") : NULL;
    PolyProgram *program = code ? poly_compile_c(code, "emulated_max") : NULL;
    bool ok = program && count_reg_storage_ops(linear, n) == 1 &&
              count_lin_ops(linear, n, POLY_OP_END) == 1;
    if (program) {
      float input_values[] = {0, 1, 2, 3, 4, 5, 6, 7}, result = -1;
      for (int row = 0; row < 2; row++) {
        void *args[] = {input_values + row * 4, &result};
        poly_program_call(program, args, 2);
        ok &= result == (float)(row * 4 + 3);
      }
      poly_program_destroy(program);
    }
    free(code);
    free(linear);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(codegen, python311_f16_dtype_decomposition_keeps_native_transcendental) {
  /* Pinned PythonRenderer on Python 3.11 keeps EXP2 in code_for_op but
   * emulates unsupported f16 LOAD/ALU/STORE through f32 and uint16 storage
   * (ops_python.py:203-223; decompositions.py:388-429,532-564). */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT16, 4, 0, POLY_ADDR_GLOBAL);
  PolyUOp *in = poly_test_uop_param(ctx, POLY_FLOAT16, 4, 1, POLY_ADDR_GLOBAL);
  PolyUOp *idx = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT16, out, idx, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT16, in, idx, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT16, in_idx, poly_arg_none());
  PolyUOp *exp2 = poly_uop1(ctx, POLY_OP_EXP2, POLY_FLOAT16, load, poly_arg_none());
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, exp2, poly_arg_none()));

  PolyFloatDecompContext fctx = {.from = POLY_FLOAT16, .to = POLY_FLOAT32};
  PolyUOp *rewritten = poly_graph_rewrite_ctx_ex(ctx, sink, poly_pm_float_decomp(), &fctx, true);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_EXP2), 1);
  int f32_exp2 = 0, u16_load = 0, u16_store_value = 0, residual_f16 = 0;
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    PolyDType scalar = u->dtype;
    if (u->op == POLY_OP_EXP2 && poly_dtype_eq(u->dtype, POLY_FLOAT32)) f32_exp2++;
    if (u->op == POLY_OP_LOAD && poly_dtype_eq(u->dtype, POLY_UINT16)) u16_load++;
    if (u->op == POLY_OP_STORE && u->n_src == 2 && poly_dtype_eq(u->src[1]->dtype, POLY_UINT16))
      u16_store_value++;
    if (poly_dtype_is_float(scalar) && scalar.priority == POLY_FLOAT16.priority &&
        scalar.bitsize == 16)
      residual_f16++;
  }
  ASSERT_INT_EQ(f32_exp2, 1);
  ASSERT_INT_EQ(u16_load, 1);
  ASSERT_INT_EQ(u16_store_value, 1);
  ASSERT_INT_EQ(residual_f16, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, emulated_half_cast_preserves_rounding_step) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_cast(ctx, x, POLY_FLOAT16));
  for (int gpu = 0; gpu < 2; gpu++) {
    PolyDTypeDecompsContext dctx = {.caps = {.device = gpu ? "WEBGPU" : "WASM"}};
    PolyUOp *wide = poly_graph_rewrite_ctx(ctx, sink, poly_pm_dtype_decomps(), &dctx);
    int n = 0, rounded = 0;
    PolyUOp **nodes = poly_uop_toposort_alloc(ctx, wide, &n);
    for (int i = 0; i < n; i++) {
      PolyUOp *sub = nodes[i];
      if (sub->op != POLY_OP_SUB || sub->src[0]->op != POLY_OP_ADD) continue;
      /* Only the shader needs protection against cancelling (x + bias) - bias. */
      rounded += (sub->src[1] != sub->src[0]->src[1]) == gpu;
    }
    poly_uop_toposort_free(nodes);
    ASSERT_INT_EQ(rounded, 1);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, float_dtype_decomposition_uses_shaped_load_store_lanes) {
  /* Current f2f_load/f2f_store use max_numel and ordinary INDEX, so a
   * two-element SHRINK becomes STACK(two scalar loads) or GROUP(two scalar
   * stores) (tinygrad/codegen/decomp/dtype.py:129-136). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyDType storage_dtypes[] = {POLY_BFLOAT16, POLY_FLOAT16};
  for (int d = 0; d < 2; d++) {
    PolyFloatDecompContext fctx = {.from = storage_dtypes[d], .to = POLY_FLOAT32};
    PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
    PolyParamArg arg = {.slot = d, .addrspace = POLY_ADDR_GLOBAL};
    PolyUOp *buf = poly_uop1(ctx, POLY_OP_PARAM, storage_dtypes[d], shape, poly_arg_param(&arg));
    int64_t bounds[1][2] = {{0, 2}};
    PolyUOp *address = poly_uop_shrink(ctx, buf, bounds, 1);
    ASSERT_NOT_NULL(address);

    PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, storage_dtypes[d], address, poly_arg_none());
    PolyUOp *load_out = poly_graph_rewrite_ctx_ex(ctx, load, poly_pm_float_decomp(), &fctx, true);
    ASSERT_NOT_NULL(load_out);
    ASSERT_INT_EQ(load_out->op, POLY_OP_STACK);
    ASSERT_TRUE(poly_dtype_eq(load_out->dtype, POLY_FLOAT32));
    ASSERT_INT_EQ(load_out->n_src, 2);
    for (int i = 0; i < load_out->n_src; i++)
      ASSERT_INT_EQ(poly_uop_max_numel(ctx, load_out->src[i]), 1);

    PolyUOp *values[] = {
        poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0)),
        poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0)),
    };
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, address, poly_uop_stack(ctx, values, 2), poly_arg_none()
    );
    PolyUOp *store_out = poly_graph_rewrite_ctx_ex(ctx, store, poly_pm_float_decomp(), &fctx, true);
    ASSERT_NOT_NULL(store_out);
    ASSERT_INT_EQ(store_out->op, POLY_OP_AFTER);
    ASSERT_INT_EQ(store_out->src[0]->op, POLY_OP_STACK);
    ASSERT_INT_EQ(store_out->src[0]->n_src, 0);
    ASSERT_INT_EQ(store_out->n_src, 3);
    for (int i = 1; i < store_out->n_src; i++) {
      ASSERT_INT_EQ(store_out->src[i]->op, POLY_OP_STORE);
      ASSERT_INT_EQ(poly_uop_max_numel(ctx, store_out->src[i]->src[0]), 1);
      ASSERT_INT_EQ(poly_uop_max_numel(ctx, store_out->src[i]->src[1]), 1);
    }
    if (poly_dtype_eq(storage_dtypes[d], POLY_FLOAT16)) {
      /* Storing an explicit cast must run the same encoder once per lane.
       * Encoding, decoding, then encoding again doubles conversion work. */
      for (int i = 0; i < 2; i++)
        values[i] = poly_uop_cast(ctx, values[i], POLY_FLOAT16);
      PolyUOp *narrow = poly_uop2(
          ctx, POLY_OP_STORE, POLY_VOID, address, poly_uop_stack(ctx, values, 2), poly_arg_none()
      );
      ASSERT_PTR_EQ(
          poly_graph_rewrite_ctx_ex(ctx, narrow, poly_pm_float_decomp(), &fctx, true), store_out
      );
    }
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, emulated_long_cast_splits_magnitude_before_narrowing) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *dst = poly_uop_index(ctx, poly_test_program_param(ctx, POLY_INT64, 1, 0), &zero, 1);
  PolyUOp *src = poly_uop_index(ctx, poly_test_program_param(ctx, POLY_FLOAT32, 1, 1), &zero, 1);
  PolyUOp *store =
      poly_uop_store(ctx, dst, poly_uop_cast(ctx, poly_uop_load(ctx, src), POLY_INT64));
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "word_cast");
  int previous = poly_get_emulated_dtypes();
  ASSERT_INT_EQ(poly_set_emulated_dtypes(1 << poly_dtype_id_by_name("long")), 0);
  PolyRewriteOpts opts = {.caps = poly_c_renderer_caps(), .device = POLY_DEVICE_CPU};
  PolyUOp *lowered = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  poly_set_emulated_dtypes(previous);
  ASSERT_NOT_NULL(lowered);
  int n = 0;
  PolyUOp **ops = poly_do_linearize(ctx, lowered, &n);
  ASSERT_NOT_NULL(ops);
  int words = 0;
  for (int i = 0; i < n; i++)
    if (ops[i]->op == POLY_OP_CAST && poly_dtype_is_float(ops[i]->src[0]->dtype) &&
        poly_dtype_eq(ops[i]->dtype, POLY_UINT32))
      words++;
  float values[] = {-5.5f,    -0.5f,          0x1.000008p33f, -0x1p40f,
                    -0x1p63f, 0x1.fffffep31f, -0x1.fffffep31f};
  int64_t result = 0;
  bool valid = true;
  for (size_t i = 0; i < sizeof(values) / sizeof(*values); i++) {
    void *args[] = {&result, &values[i]};
    valid &= poly_interp_eval(ctx, ops, n, args, 2) == 0 && result == (int64_t)values[i];
  }
  free(ops);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  ASSERT_INT_EQ(words, 2);
  PASS();
}

TEST(codegen, fp8_cast_rounds_before_a_fused_consumer) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_FP8E4M3, POLY_FP8E5M2, POLY_FP8E4M3FNUZ, POLY_FP8E5M2FNUZ};
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *dst = poly_uop_index(ctx, poly_test_program_param(ctx, POLY_FLOAT32, 1, 0), &zero, 1);
  PolyUOp *src = poly_uop_index(ctx, poly_test_program_param(ctx, POLY_FLOAT32, 1, 1), &zero, 1);
  for (int i = 0; i < 4; i++) {
    PolyUOp *x = poly_uop_cast(ctx, poly_uop_load(ctx, src), types[i]);
    PolyUOp *store = poly_uop_store(ctx, dst, poly_uop_cast(ctx, x, POLY_FLOAT32));
    PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "fp8_cast");
    PolyRewriteOpts opts = {.caps = poly_c_renderer_caps(), .device = POLY_DEVICE_CPU};
    PolyUOp *lowered = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
    ASSERT_NOT_NULL(lowered);
    int n = 0;
    PolyUOp **ops = poly_do_linearize(ctx, lowered, &n);
    ASSERT_NOT_NULL(ops);
    bool valid = true, packed = false;
    for (int j = 0; j < n; j++)
      packed |= ops[j]->op == POLY_OP_CAST && poly_dtype_eq(ops[j]->dtype, POLY_UINT8);
    float step = poly_fp8_to_float(1, types[i]);
    float samples[] = {1.0625f,   1.1f, 1.1875f,  -1.3f, 0.0f,  -0.0f,       INFINITY,
                       -INFINITY, NAN,  step / 2, step,  -step, 1.5f * step, 0x1p20f};
    for (size_t j = 0; j < sizeof(samples) / sizeof(*samples); j++) {
      float expected = poly_fp8_to_float(poly_float_to_fp8(samples[j], types[i]), types[i]);
      float value = 0;
      void *args[] = {&value, &samples[j]};
      valid &= poly_interp_eval(ctx, ops, n, args, 2) == 0;
      valid &= isnan(expected) ? isnan(value) : memcmp(&expected, &value, sizeof(value)) == 0;
    }
    free(ops);
    ASSERT_TRUE(valid);
    ASSERT_TRUE(packed);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

static bool float_store_decomp_has_pinned_constants(
    PolyDType storage,
    PolyDType compute,
    int64_t expected
) {
  PolyCtx *ctx = poly_ctx_new();
  if (!ctx) return false;
  PolyUOp *buf = poly_test_uop_param(ctx, storage, 1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *idx =
      poly_uop2(ctx, POLY_OP_INDEX, storage, buf, poly_uop_const_int(ctx, 0), poly_arg_none());
  PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, compute, poly_arg_float(1.0));
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, value, poly_arg_none());
  PolyFloatDecompContext fctx = {.from = storage, .to = compute};
  PolyUOp *result = poly_graph_rewrite_ctx_ex(ctx, store, poly_pm_float_decomp(), &fctx, true);
  int n = 0;
  PolyUOp **topo = result ? poly_uop_toposort_alloc(ctx, result, &n) : NULL;
  bool found = false;
  for (int i = 0; topo && i < n; i++)
    if (topo[i]->op == POLY_OP_CONST && poly_dtype_eq(topo[i]->dtype, POLY_WEAKINT) &&
        topo[i]->arg.kind == POLY_ARG_INT && topo[i]->arg.i == expected)
      found = true;
  bool ok = found && count_lin_ops(topo, n, POLY_OP_STORE) == 1 &&
            count_lin_ops(topo, n, POLY_OP_FLOORDIV) == 3 &&
            count_lin_ops(topo, n, POLY_OP_AND) == 6;
  poly_uop_toposort_free(topo);
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(codegen, float_store_decomp_double_sign_mask) {
  /* Pinned dtype.py:f2f uses Python (1 << 63) - 1, not signed C shifting. */
  ASSERT_TRUE(float_store_decomp_has_pinned_constants(POLY_FLOAT32, POLY_FLOAT64, INT64_MAX));
  PASS();
}

TEST(codegen, float_store_decomp_negative_fnuz_bias) {
  /* f16 bias15 minus e5m2fnuz bias16, shifted by two mantissa bits, is -4. */
  ASSERT_TRUE(float_store_decomp_has_pinned_constants(POLY_FP8E5M2FNUZ, POLY_FLOAT16, -4));
  PASS();
}

TEST(codegen, emulated_long_uses_one_word_pair_per_expression) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *u = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT64, poly_arg_int(INT64_C(0x100000002)));
  PolyUOp *shift = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT32, poly_arg_int(4));
  PolyUOp *x = poly_uop2(ctx, POLY_OP_SHL, POLY_UINT64, u, shift, poly_arg_none());
  PolyUOp *split = poly_pm_rewrite(poly_pm_long_decomp(), ctx, poly_uop_cast(ctx, x, POLY_UINT32));
  ASSERT_NOT_NULL(split);
  ASSERT_INT_EQ(split->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(split->src[0]->op, POLY_OP_BITCAST);
  ASSERT_INT_EQ(split->src[0]->src[0]->op, POLY_OP_STACK);
  ASSERT_PTR_EQ(split->src[0]->src[0]->src[0], x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, emulates_words_introduced_by_sine_reduction) {
  /* v0.15 runs dtype decomposition after transcendental lowering. Float
   * Payne-Hanek introduces ulong arithmetic even with no ulong inputs. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT32, 1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *in = poly_test_uop_param(ctx, POLY_FLOAT32, 1, 1, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *addr = poly_uop_index(ctx, in, &zero, 1);
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, addr, poly_arg_none());
  PolyUOp *sine = poly_uop1(ctx, POLY_OP_SIN, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *store = poly_uop_store_val(ctx, poly_uop_index(ctx, out, &zero, 1), sine);
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "emulated_sin");
  PolyRewriteOpts opts = {.caps = {.device = "PYTHON", .has_sin = false, .has_int64 = false}};
  PolyUOp *result = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(result);
  int n = 0;
  PolyUOp **ops = poly_do_linearize(ctx, result, &n);
  ASSERT_NOT_NULL(ops);
  ASSERT_INT_EQ(count_lin_ops(ops, n, POLY_OP_SIN), 0);
  for (int i = 0; i < n; i++) {
    ASSERT_FALSE(poly_dtype_eq(ops[i]->dtype, POLY_INT64));
    ASSERT_FALSE(poly_dtype_eq(ops[i]->dtype, POLY_UINT64));
  }
  float values[] = {0.5f, 1024.f, -1e5f, 1e14f}, y;
  for (int i = 0; i < 4; i++) {
    void *args[] = {&y, values + i};
    ASSERT_INT_EQ(poly_interp_eval(ctx, ops, n, args, 2), 0);
    ASSERT_FLOAT_EQ(y, sinf(values[i]), 1e-6);
  }
  free(ops);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, dtype_decomposition_matchers_match_current_row_counts) {
  /* Tinygrad v0.15 plus the bounded AND index rule (PG-DIV-072). */
  ASSERT_INT_EQ(poly_pm_rule_count(poly_pm_long_decomp()), 10);
  ASSERT_INT_EQ(poly_pm_rule_count(poly_pm_float_decomp()), 9);
  ASSERT_INT_EQ(poly_pm_rule_count(poly_pm_dtype_decomps()), 1);
  PASS();
}

TEST(codegen, fp8_dtype_decomposition_uses_float32_even_with_native_half) {
  /* Upstream 988651638 preserves small FNUZ normals by avoiding half. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL, .dtype = POLY_FP8E4M3};
  PolyUOp *buf = poly_uop1(ctx, POLY_OP_PARAM, POLY_FP8E4M3, shape, poly_arg_param(&arg));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FP8E4M3, buf, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FP8E4M3, idx, poly_arg_none());
  PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, load, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *sink = poly_uop_sink1(ctx, cast);
  PolyDTypeDecompsContext dctx = {.caps = {.supports_float16 = true}};
  PolyUOp *rewritten = poly_graph_rewrite_ctx(ctx, sink, poly_pm_dtype_decomps(), &dctx);
  ASSERT_NOT_NULL(rewritten);

  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, rewritten, &n);
  ASSERT_NOT_NULL(topo);
  int u8_load = 0, half_bitcast = 0, float_bitcast = 0, fp8_nodes = 0;
  for (int i = 0; i < n; i++) {
    u8_load += topo[i]->op == POLY_OP_LOAD && poly_dtype_eq(topo[i]->dtype, POLY_UINT8);
    half_bitcast += topo[i]->op == POLY_OP_BITCAST && poly_dtype_eq(topo[i]->dtype, POLY_FLOAT16);
    float_bitcast += topo[i]->op == POLY_OP_BITCAST && poly_dtype_eq(topo[i]->dtype, POLY_FLOAT32);
    fp8_nodes += poly_dtype_is_fp8(topo[i]->dtype);
  }
  ASSERT_INT_EQ(u8_load, 1);
  ASSERT_INT_EQ(half_bitcast, 0);
  ASSERT_INT_EQ(float_bitcast, 1);
  ASSERT_INT_EQ(fp8_nodes, 0);
  poly_uop_toposort_free(topo);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, float_narrowing_keeps_sign_outside_underflow_magnitude) {
  /* v0.15 applies the sign after selecting the finite or special magnitude. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_ALU, .dtype = POLY_FLOAT32};
  PolyUOp *f32 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&arg));
  PolyUOp *raw = poly_uop1(ctx, POLY_OP_BITCAST, POLY_INT16, f32, poly_arg_none());
  PolyFloatDecompContext fctx = {.from = POLY_BFLOAT16, .to = POLY_FLOAT32};
  PolyUOp *rewritten = poly_graph_rewrite_ctx_ex(ctx, raw, poly_pm_float_decomp(), &fctx, true);
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_BITCAST);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_CAST);
  PolyUOp *bits = rewritten->src[0]->src[0];
  ASSERT_INT_EQ(bits->op, POLY_OP_OR);
  ASSERT_INT_EQ(bits->src[0]->op, POLY_OP_AND);
  ASSERT_INT_EQ(bits->src[1]->op, POLY_OP_WHERE);
  PolyUOp *magnitude = bits->src[1]->src[1];
  ASSERT_INT_EQ(magnitude->op, POLY_OP_WHERE);
  ASSERT_INT_EQ(magnitude->src[1]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(magnitude->src[1]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(magnitude->src[1]->arg.i, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, fnuz_narrowing_masks_sign_and_magnitude_once) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_FP8E4M3FNUZ, POLY_FP8E5M2FNUZ};
  for (int i = 0; i < 2; i++) {
    PolyUOp *f32 = poly_test_uop_param(ctx, POLY_FLOAT32, 1, i, POLY_ADDR_ALU);
    PolyUOp *raw = poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT8, f32, poly_arg_none());
    PolyFloatDecompContext fctx = {.from = types[i], .to = POLY_FLOAT32};
    PolyUOp *out = poly_graph_rewrite_ctx_ex(ctx, raw, poly_pm_float_decomp(), &fctx, true);
    ASSERT_NOT_NULL(out);
    ASSERT_INT_EQ(out->op, POLY_OP_BITCAST);
    ASSERT_INT_EQ(out->src[0]->op, POLY_OP_CAST);
    PolyUOp *special = out->src[0]->src[0];
    ASSERT_INT_EQ(special->op, POLY_OP_WHERE);
    PolyUOp *finite = special->src[1];
    ASSERT_INT_EQ(finite->op, POLY_OP_WHERE);
    ASSERT_INT_EQ(finite->src[1]->op, POLY_OP_CONST);
    ASSERT_INT_EQ(finite->src[1]->arg.i, 0);
    /* A rounded zero discards the sign. Nonzero subnormals retain it. */
    PolyUOp *bits = finite->src[2];
    ASSERT_INT_EQ(bits->op, POLY_OP_OR);
    ASSERT_INT_EQ(bits->src[0]->op, POLY_OP_AND);
    ASSERT_INT_EQ(bits->src[1]->op, POLY_OP_WHERE);
    ASSERT_PTR_EQ(finite->src[0]->src[0], bits->src[1]);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, long_to_float_decomposition_keeps_weak_constants) {
  /* The 24-bit chunk and 16-bit rescaling factors are weak literals.
   * Rounding the two input words separately loses the discarded tail. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT64, poly_arg_int(INT64_C(0x100000002)));
  PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, value, poly_arg_dtype(POLY_FLOAT32));
  unsigned char rewrite_ctx = 0;
  PolyUOp *rewritten =
      poly_graph_rewrite_ctx_ex(ctx, cast, poly_pm_long_decomp(), &rewrite_ctx, true);
  ASSERT_NOT_NULL(rewritten);

  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, rewritten, &n);
  ASSERT_NOT_NULL(topo);
  bool chunk = false, scale = false, sticky = false, mask = false;
  int signed_chunks = 0;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_CAST && poly_dtype_eq(u->dtype, POLY_FLOAT32) &&
        poly_dtype_eq(u->src[0]->dtype, POLY_INT32))
      signed_chunks++;
    if (u->op != POLY_OP_CONST) continue;
    if (poly_dtype_eq(u->dtype, POLY_INT32) && u->arg.kind == POLY_ARG_INT) {
      sticky |= u->arg.i == 0xffff;
      mask |= u->arg.i == 0xffffff;
    }
    if (poly_dtype_eq(u->dtype, POLY_WEAKFLOAT) && u->arg.kind == POLY_ARG_FLOAT) {
      chunk |= u->arg.f == 0x1p24;
      scale |= u->arg.f == 0x1p16;
    }
  }
  ASSERT_TRUE(chunk && scale);
  ASSERT_TRUE(sticky && mask);
  ASSERT_INT_EQ(signed_chunks, 2);
  poly_uop_toposort_free(topo);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, float_dtype_decomposition_matches_same_width_bitcast_load) {
  /* Tinygrad 2026-08-22/a9069c177a9d dtype.py:177-179 removes the redundant
   * same-width BITCAST after rewriting a half LOAD to ushort storage. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL, .dtype = POLY_FLOAT16};
  PolyUOp *buf = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT16, shape, poly_arg_param(&arg));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT16, buf, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT16, idx, poly_arg_none());
  PolyUOp *bitcast =
      poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT16, load, poly_arg_dtype(POLY_UINT16));
  PolyFloatDecompContext fctx = {.from = POLY_FLOAT16, .to = POLY_FLOAT32};
  PolyUOp *rewritten = poly_graph_rewrite_ctx_ex(ctx, bitcast, poly_pm_float_decomp(), &fctx, true);
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(rewritten->dtype, POLY_UINT16));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, dtype_reindex_changes_shrink_to_two_source_index) {
  /* Tinygrad 2026-08-22/a9069c177a9d dtype.py:13-17 changes SHRINK to INDEX;
   * the replacement has exactly the storage source and scalar offset. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL, .dtype = POLY_FLOAT16};
  PolyUOp *buf = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT16, shape, poly_arg_param(&arg));
  int64_t bounds[1][2] = {{0, 2}};
  PolyUOp *shrink = poly_uop_shrink(ctx, buf, bounds, 1);
  ASSERT_NOT_NULL(shrink);
  PolyUOp *reindexed = poly_reindex(ctx, shrink, 1, 1);
  ASSERT_NOT_NULL(reindexed);
  ASSERT_INT_EQ(reindexed->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(reindexed->n_src, 2);
  ASSERT_TRUE(reindexed->src[0] == shrink->src[0]);
  ASSERT_INT_EQ(reindexed->src[1]->op, POLY_OP_ADD);
  ASSERT_PTR_EQ(reindexed->src[1]->src[0], shrink->src[1]);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, renderer_float_final_matchers_match_current_topology) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py:276-281,440-444,
   * 522-529: the float rows remain unchanged; upstream 51f657643 adds one narrow-uint row. */

  PolyUOp *a = poly_uop0(ctx, POLY_OP_CONST, POLY_BFLOAT16, poly_arg_float(1.0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_CONST, POLY_BFLOAT16, poly_arg_float(2.0));
  PolyUOp *const_rewritten = poly_graph_rewrite(ctx, a, poly_hip_renderer_extra_matcher());
  ASSERT_NOT_NULL(const_rewritten);
  ASSERT_INT_EQ(const_rewritten->op, POLY_OP_BITCAST);
  ASSERT_TRUE(poly_dtype_eq(const_rewritten->dtype, POLY_BFLOAT16));
  ASSERT_INT_EQ(const_rewritten->n_src, 1);
  ASSERT_INT_EQ(const_rewritten->src[0]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(const_rewritten->src[0]->dtype, POLY_UINT16));

  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_BFLOAT16, a, b, poly_arg_none());
  PolyUOp *add_rewritten = poly_graph_rewrite(ctx, add, poly_hip_renderer_extra_matcher());
  ASSERT_NOT_NULL(add_rewritten);
  ASSERT_INT_EQ(add_rewritten->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(add_rewritten->dtype, POLY_BFLOAT16));
  ASSERT_INT_EQ(add_rewritten->n_src, 1);
  ASSERT_INT_EQ(add_rewritten->src[0]->op, POLY_OP_ADD);
  ASSERT_TRUE(poly_dtype_eq(add_rewritten->src[0]->dtype, POLY_FLOAT32));

  PolyUOp *bf16_to_f32 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, a, poly_arg_none());
  PolyUOp *bf16_to_f32_rewritten =
      poly_graph_rewrite(ctx, bf16_to_f32, poly_hip_renderer_extra_matcher());
  ASSERT_NOT_NULL(bf16_to_f32_rewritten);
  ASSERT_INT_EQ(bf16_to_f32_rewritten->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(bf16_to_f32_rewritten->dtype, POLY_FLOAT32));
  ASSERT_TRUE(poly_dtype_eq(bf16_to_f32_rewritten->src[0]->dtype, POLY_BFLOAT16));

  PolyUOp *f32 = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.25));
  PolyUOp *f32_to_bf16 = poly_uop1(ctx, POLY_OP_CAST, POLY_BFLOAT16, f32, poly_arg_none());
  PolyUOp *f32_to_bf16_rewritten =
      poly_graph_rewrite(ctx, f32_to_bf16, poly_hip_renderer_extra_matcher());
  ASSERT_NOT_NULL(f32_to_bf16_rewritten);
  ASSERT_INT_EQ(f32_to_bf16_rewritten->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(f32_to_bf16_rewritten->dtype, POLY_BFLOAT16));
  ASSERT_TRUE(poly_dtype_eq(f32_to_bf16_rewritten->src[0]->dtype, POLY_FLOAT32));

  /* A BF16 literal is rendered as unsigned storage bits. Introducing a
   * float cast here cycles with constant folding in the final matcher. */
  PolyUOp *lit = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(-0.0));
  PolyUOp *bf16_lit = poly_uop_cast(ctx, lit, POLY_BFLOAT16);
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, bf16_lit, poly_clang_renderer_extra_matcher()), bf16_lit);

  PolyUOp *clang_f32_to_bf16 =
      poly_graph_rewrite(ctx, f32_to_bf16, poly_clang_renderer_extra_matcher());
  ASSERT_NOT_NULL(clang_f32_to_bf16);
  ASSERT_INT_EQ(clang_f32_to_bf16->op, POLY_OP_BITCAST);
  ASSERT_TRUE(poly_dtype_eq(clang_f32_to_bf16->dtype, POLY_BFLOAT16));
  int n_clang = 0;
  PolyUOp **clang_topo = poly_uop_toposort(ctx, clang_f32_to_bf16, &n_clang);
  ASSERT_NOT_NULL(clang_topo);
  int neg_count = 0;
  bool weak_minus_one = false, weak_shift = false;
  for (int i = 0; i < n_clang; i++) {
    neg_count += clang_topo[i]->op == POLY_OP_NEG;
    if (clang_topo[i]->op != POLY_OP_CONST || !poly_dtype_eq(clang_topo[i]->dtype, POLY_WEAKINT) ||
        clang_topo[i]->arg.kind != POLY_ARG_INT)
      continue;
    weak_minus_one |= clang_topo[i]->arg.i == -1;
    weak_shift |= clang_topo[i]->arg.i == 16;
  }
  ASSERT_INT_EQ(neg_count, 0);
  ASSERT_TRUE(weak_minus_one);
  ASSERT_TRUE(weak_shift);

  PolyUOp *a_src[] = {a, a, a, a};
  PolyUOp *b_src[] = {b, b, b, b};
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0));
  PolyUOp *c_src[] = {zero, zero, zero, zero};
  PolyUOp *a_vec = poly_uop(ctx, POLY_OP_STACK, POLY_BFLOAT16, a_src, 4, poly_arg_none());
  PolyUOp *b_vec = poly_uop(ctx, POLY_OP_STACK, POLY_BFLOAT16, b_src, 4, poly_arg_none());
  PolyUOp *c_vec = poly_uop(ctx, POLY_OP_STACK, POLY_FLOAT32, c_src, 4, poly_arg_none());
  PolyUOp *wmma_src[] = {a_vec, b_vec, c_vec};
  int bf16_dims[] = {16, 16, 16};
  PolyUOp *wmma = poly_uop(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, wmma_src, 3,
      poly_arg_tensor_core(bf16_dims, POLY_BFLOAT16, "AMD", 64, NULL, NULL, false)
  );
  PolyUOp *wmma_rewritten = poly_graph_rewrite(ctx, wmma, poly_hip_renderer_extra_matcher());
  /* Pinned graph_rewrite rebuilds the WMMA because its BF16 CONST leaves are
   * converted, but preserves the WMMA and BF16 fragment topology. */
  ASSERT_NOT_NULL(wmma_rewritten);
  ASSERT_INT_EQ(wmma_rewritten->op, POLY_OP_WMMA);
  ASSERT_FALSE(wmma_rewritten == wmma);
  ASSERT_FALSE(wmma_rewritten->src[0] == a_vec);
  ASSERT_FALSE(wmma_rewritten->src[1] == b_vec);
  ASSERT_INT_EQ(wmma_rewritten->src[0]->op, POLY_OP_STACK);
  ASSERT_INT_EQ(wmma_rewritten->src[1]->op, POLY_OP_STACK);
  ASSERT_TRUE(poly_dtype_eq(wmma_rewritten->src[0]->dtype, POLY_BFLOAT16));
  ASSERT_TRUE(poly_dtype_eq(wmma_rewritten->src[1]->dtype, POLY_BFLOAT16));
  for (int lane = 0; lane < 4; lane++) {
    ASSERT_INT_EQ(wmma_rewritten->src[0]->src[lane]->op, POLY_OP_BITCAST);
    ASSERT_INT_EQ(wmma_rewritten->src[1]->src[lane]->op, POLY_OP_BITCAST);
    ASSERT_TRUE(poly_dtype_eq(wmma_rewritten->src[0]->src[lane]->dtype, POLY_BFLOAT16));
    ASSERT_TRUE(poly_dtype_eq(wmma_rewritten->src[1]->src[lane]->dtype, POLY_BFLOAT16));
  }

  PolyUOp *fa = poly_uop0(ctx, POLY_OP_CONST, POLY_FP8E4M3, poly_arg_float(1.0));
  PolyUOp *fb = poly_uop0(ctx, POLY_OP_CONST, POLY_FP8E4M3, poly_arg_float(2.0));
  PolyUOp *fp8_add = poly_uop2(ctx, POLY_OP_ADD, POLY_FP8E4M3, fa, fb, poly_arg_none());
  PolyUOp *cuda_add = poly_graph_rewrite(ctx, fp8_add, poly_cuda_renderer_extra_matcher());
  ASSERT_NOT_NULL(cuda_add);
  ASSERT_INT_EQ(cuda_add->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(cuda_add->dtype, POLY_FP8E4M3));
  ASSERT_INT_EQ(cuda_add->src[0]->op, POLY_OP_ADD);
  ASSERT_TRUE(poly_dtype_eq(cuda_add->src[0]->dtype, POLY_FLOAT32));
  ASSERT_TRUE(poly_dtype_eq(cuda_add->src[0]->src[0]->dtype, POLY_FLOAT32));
  ASSERT_TRUE(poly_dtype_eq(cuda_add->src[0]->src[1]->dtype, POLY_FLOAT32));

  PolyUOp *cross = poly_uop1(ctx, POLY_OP_CAST, POLY_FP8E5M2, fa, poly_arg_none());
  PolyUOp *cuda_cross = poly_graph_rewrite(ctx, cross, poly_cuda_renderer_extra_matcher());
  ASSERT_NOT_NULL(cuda_cross);
  ASSERT_INT_EQ(cuda_cross->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(cuda_cross->dtype, POLY_FP8E5M2));
  ASSERT_INT_EQ(cuda_cross->src[0]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(cuda_cross->src[0]->dtype, POLY_FLOAT32));
  ASSERT_TRUE(cuda_cross->src[0]->src[0] == fa);

  PolyUOp *fp8_lanes[] = {fa, fa, fa, fa, fa, fa, fa, fa};
  PolyUOp *fp8_vec = poly_uop_stack(ctx, fp8_lanes, 8);
  PolyUOp *fp8_acc = poly_uop_stack(ctx, (PolyUOp *[]){zero, zero, zero, zero}, 4);
  int fp8_dims[3] = {16, 16, 32};
  PolyUOp *fp8_wmma = poly_uop(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, (PolyUOp *[]){fp8_vec, fp8_vec, fp8_acc}, 3,
      poly_arg_tensor_core(fp8_dims, POLY_FP8E4M3, "AMD", 64, NULL, NULL, false)
  );
  PolyUOp *fp8_wmma_rewritten =
      poly_graph_rewrite(ctx, fp8_wmma, poly_hip_renderer_extra_matcher());
  ASSERT_NOT_NULL(fp8_wmma_rewritten);
  ASSERT_INT_EQ(fp8_wmma_rewritten->op, POLY_OP_WMMA);
  ASSERT_INT_EQ(fp8_wmma_rewritten->src[0]->op, POLY_OP_BITCAST);
  ASSERT_INT_EQ(fp8_wmma_rewritten->src[1]->op, POLY_OP_BITCAST);
  ASSERT_TRUE(poly_dtype_eq(fp8_wmma_rewritten->src[0]->dtype, POLY_UINT64));
  ASSERT_TRUE(poly_dtype_eq(fp8_wmma_rewritten->src[1]->dtype, POLY_UINT64));
  ASSERT_INT_EQ(poly_uop_max_numel(ctx, fp8_wmma_rewritten->src[0]), 1);
  ASSERT_TRUE(fp8_wmma_rewritten->src[2] == fp8_acc);

  ASSERT_INT_EQ(poly_pm_rule_count(poly_clang_renderer_extra_matcher()), 12);
  ASSERT_INT_EQ(poly_pm_rule_count(poly_cuda_renderer_extra_matcher()), 6);
  ASSERT_INT_EQ(poly_pm_rule_count(poly_hip_renderer_extra_matcher()), 9);
  ASSERT_INT_EQ(poly_pm_rule_count(poly_pm_manual_bf16_cast()), 2);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, tensor_core_arch_tables_match_current_tinygrad) {
  /* Tinygrad 2026-08-22/a9069c177a9d codegen/opt/tc.py:75-137. */
  int count = -1;
  const PolyTensorCore *tcs = poly_tc_get_cuda(70, &count);
  ASSERT_INT_EQ(count, 0);
  ASSERT_TRUE(tcs == NULL);

  tcs = poly_tc_get_cuda(75, &count);
  ASSERT_NOT_NULL(tcs);
  ASSERT_INT_EQ(count, 2);
  ASSERT_TRUE(poly_dtype_eq(tcs[0].dtype_in, POLY_FLOAT16));
  ASSERT_TRUE(poly_dtype_eq(tcs[0].dtype_out, POLY_FLOAT32));
  ASSERT_TRUE(poly_dtype_eq(tcs[1].dtype_out, POLY_FLOAT16));
  ASSERT_INT_EQ(tcs[0].dims[2], 8);
  ASSERT_STR_EQ(tcs[0].swizzle[0][0][0], "r1");
  ASSERT_STR_EQ(tcs[0].swizzle[0][0][1], "r2");
  ASSERT_STR_EQ(tcs[0].swizzle[0][1][0], "r0");

  tcs = poly_tc_get_cuda(80, &count);
  ASSERT_NOT_NULL(tcs);
  ASSERT_INT_EQ(count, 6);
  ASSERT_INT_EQ(tcs[0].dims[2], 16);
  ASSERT_TRUE(poly_dtype_eq(tcs[1].dtype_in, POLY_BFLOAT16));
  ASSERT_TRUE(poly_dtype_eq(tcs[5].dtype_in, POLY_FLOAT32));

  tcs = poly_tc_get_cuda(89, &count);
  ASSERT_NOT_NULL(tcs);
  ASSERT_INT_EQ(count, 8);
  ASSERT_INT_EQ(tcs[6].dims[2], 32);
  ASSERT_TRUE(poly_dtype_eq(tcs[6].dtype_in, POLY_FP8E4M3));
  ASSERT_TRUE(poly_dtype_eq(tcs[7].dtype_in, POLY_FP8E5M2));
  ASSERT_INT_EQ(tcs[6].elements_per_thread[0], 16);
  ASSERT_INT_EQ(tcs[6].swizzle_len[0][2], 5);

  tcs = poly_tc_get_amd("gfx1100", &count);
  ASSERT_NOT_NULL(tcs);
  ASSERT_INT_EQ(count, 4);
  ASSERT_INT_EQ(tcs[0].threads, 32);
  ASSERT_TRUE(poly_dtype_eq(tcs[3].dtype_in, POLY_INT8));
  ASSERT_TRUE(poly_dtype_eq(tcs[3].dtype_out, POLY_INT32));
  ASSERT_STR_EQ(tcs[0].swizzle[0][0][0], "l4");
  ASSERT_STR_EQ(tcs[0].swizzle[0][0][1], "u0");

  tcs = poly_tc_get_amd("gfx942", &count);
  ASSERT_NOT_NULL(tcs);
  ASSERT_INT_EQ(count, 4);
  ASSERT_TRUE(poly_dtype_eq(tcs[0].dtype_in, POLY_FP8E5M2));
  ASSERT_TRUE(poly_dtype_eq(tcs[1].dtype_in, POLY_FP8E4M3));
  ASSERT_INT_EQ(tcs[0].dims[2], 32);
  ASSERT_INT_EQ(tcs[2].dims[2], 16);

  tcs = poly_tc_get_amd("gfx950", &count);
  ASSERT_NOT_NULL(tcs);
  ASSERT_INT_EQ(count, 8);
  ASSERT_INT_EQ(tcs[0].dims[2], 128);
  ASSERT_TRUE(poly_dtype_eq(tcs[0].dtype_in, POLY_FP8E5M2));
  ASSERT_INT_EQ(tcs[0].elements_per_thread[0], 32);
  ASSERT_INT_EQ(tcs[0].swizzle_len[0][2], 7);

  tcs = poly_tc_get_amd("gfx1200", &count);
  ASSERT_NOT_NULL(tcs);
  ASSERT_INT_EQ(count, 4);
  ASSERT_INT_EQ(tcs[0].threads, 32);
  ASSERT_TRUE(poly_dtype_eq(tcs[3].dtype_in, POLY_BFLOAT16));
  ASSERT_TRUE(poly_dtype_eq(tcs[3].dtype_out, POLY_BFLOAT16));
  PASS();
}

TEST(codegen, rdna3_tensor_core_catalogue_matches_all_pinned_fields) {
  const PolyDType inputs[] = {POLY_FLOAT16, POLY_FLOAT16, POLY_BFLOAT16, POLY_INT8};
  const PolyDType outputs[] = {POLY_FLOAT32, POLY_FLOAT16, POLY_FLOAT32, POLY_INT32};
  const char *opts = "l0l0l0l0l1u1u1u1";
  const char *swizzles[2][3][5] = {
      {{"l4", "u0", "u1", "u2", "l0"}, {"r1", "r2", "r3"}, {"l1", "l2", "l3", "r0"}},
      {{"l0", "l1", "l2", "l3", "l4"}, {"r1", "r2", "r3"}, {"u0", "u1", "u2", "r0"}}};
  const int lengths[] = {5, 3, 4};
  int count = 0;
  const PolyTensorCore *tcs = poly_tc_get_amd("gfx1100", &count);
  ASSERT_INT_EQ(count, 4);
  ASSERT_NOT_NULL(tcs);
  for (int i = 0; i < count; i++) {
    const PolyTensorCore *tc = &tcs[i];
    ASSERT_TRUE(poly_dtype_eq(tc->dtype_in, inputs[i]));
    ASSERT_TRUE(poly_dtype_eq(tc->dtype_out, outputs[i]));
    ASSERT_INT_EQ(tc->threads, 32);
    ASSERT_INT_EQ(tc->n_opts, 8);
    for (int j = 0; j < 3; j++) {
      ASSERT_INT_EQ(tc->dims[j], 16);
      ASSERT_INT_EQ(tc->elements_per_thread[j], j < 2 ? 16 : 8);
    }
    for (int j = 0; j < 8; j++) {
      ASSERT_INT_EQ(tc->opts[j].type, opts[2 * j]);
      ASSERT_INT_EQ(tc->opts[j].dim, opts[2 * j + 1] - '0');
    }
    for (int side = 0; side < 2; side++)
      for (int part = 0; part < 3; part++) {
        ASSERT_INT_EQ(tc->swizzle_len[side][part], lengths[part]);
        for (int j = 0; j < lengths[part]; j++)
          ASSERT_STR_EQ(tc->swizzle[side][part][j], swizzles[side][part][j]);
      }
  }
  PASS();
}

#ifdef POLY_HAS_HIP
TEST(codegen, hip_bf16_dynamic_vector_scalarizes_before_final_matcher) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *a_buf = poly_test_uop_param(ctx, POLY_BFLOAT16, 16, 0, POLY_ADDR_GLOBAL);
  PolyUOp *b_buf = poly_test_uop_param(ctx, POLY_BFLOAT16, 16, 1, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *four = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *a_addr_src[] = {a_buf, zero, four};
  PolyUOp *b_addr_src[] = {b_buf, zero, four};
  PolyUOp *a_addr = poly_uop(ctx, POLY_OP_SHRINK, POLY_BFLOAT16, a_addr_src, 3, poly_arg_none());
  PolyUOp *b_addr = poly_uop(ctx, POLY_OP_SHRINK, POLY_BFLOAT16, b_addr_src, 3, poly_arg_none());
  PolyUOp *a_vec = poly_uop1(ctx, POLY_OP_LOAD, POLY_BFLOAT16, a_addr, poly_arg_none());
  PolyUOp *b_vec = poly_uop1(ctx, POLY_OP_LOAD, POLY_BFLOAT16, b_addr, poly_arg_none());
  PolyUOp *add_vec = poly_uop2(ctx, POLY_OP_ADD, POLY_BFLOAT16, a_vec, b_vec, poly_arg_none());
  PolyUOp *zero_lane = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0));
  PolyUOp *zero_src[] = {zero_lane, zero_lane, zero_lane, zero_lane};
  PolyUOp *zero_vec = poly_uop(ctx, POLY_OP_STACK, POLY_FLOAT32, zero_src, 4, poly_arg_none());
  PolyUOp *wmma_src[] = {add_vec, add_vec, zero_vec};
  int bf16_dims[] = {16, 16, 16};
  PolyUOp *wmma = poly_uop(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, wmma_src, 3,
      poly_arg_tensor_core(bf16_dims, POLY_BFLOAT16, "AMD", 64, NULL, NULL, false)
  );

  PolyUOp *rewritten = poly_rewrite_hip(ctx, poly_uop_sink1(ctx, wmma));
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  int raw_bf16_consts = 0;
  int encoded_scalar_bf16_lanes = 0;
  int scalar_bf16_loads = 0;
  int vector_bf16_loads = 0;
  int scalar_f32_adds = 0;
  int vector_bf16_alu = 0;
  int vector_bf16_bitcasts = 0;
  int wmma_count = 0;
  PolyUOp *wmma_rewritten = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_CONST && poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16))
      raw_bf16_consts++;
    if (topo[i]->op == POLY_OP_BITCAST) {
      if (poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16))
        encoded_scalar_bf16_lanes++;
      else if (poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16) && poly_uop_max_numel(ctx, topo[i]) > 1)
        vector_bf16_bitcasts++;
    }
    if (topo[i]->op == POLY_OP_LOAD && poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16)) {
      if (poly_uop_max_numel(ctx, topo[i]) == 1)
        scalar_bf16_loads++;
      else
        vector_bf16_loads++;
    }
    if (topo[i]->op == POLY_OP_ADD && poly_dtype_eq(topo[i]->dtype, POLY_FLOAT32))
      scalar_f32_adds++;
    if (poly_opset_has(POLY_GROUP_ALU, topo[i]->op) &&
        poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16) && poly_uop_max_numel(ctx, topo[i]) > 1)
      vector_bf16_alu++;
    if (topo[i]->op == POLY_OP_WMMA) {
      wmma_count++;
      wmma_rewritten = topo[i];
    }
  }
  /* tinygrad@2026-08-22/a9069c177a9d codegen/__init__.py:123-156 scalarizes BF16
   * vector memory and ALU before HIPRenderer.extra_matcher encodes each lane
   * (codegen/late/coalesce.py:129-162; renderer/cstyle.py:510-526). */
  ASSERT_INT_EQ(raw_bf16_consts, 0);
  ASSERT_INT_EQ(encoded_scalar_bf16_lanes, 4);
  ASSERT_INT_EQ(scalar_bf16_loads, 8);
  ASSERT_INT_EQ(vector_bf16_loads, 0);
  ASSERT_INT_EQ(scalar_f32_adds, 4);
  ASSERT_INT_EQ(vector_bf16_alu, 0);
  ASSERT_INT_EQ(vector_bf16_bitcasts, 0);
  ASSERT_INT_EQ(wmma_count, 1);
  ASSERT_NOT_NULL(wmma_rewritten);
  ASSERT_INT_EQ(wmma_rewritten->src[0]->op, POLY_OP_STACK);
  ASSERT_INT_EQ(wmma_rewritten->src[1]->op, POLY_OP_STACK);
  ASSERT_INT_EQ(wmma_rewritten->src[0]->n_src, 4);
  ASSERT_INT_EQ(wmma_rewritten->src[1]->n_src, 4);
  for (int lane = 0; lane < 4; lane++) {
    ASSERT_INT_EQ(wmma_rewritten->src[0]->src[lane]->op, POLY_OP_BITCAST);
    ASSERT_INT_EQ(wmma_rewritten->src[1]->src[lane]->op, POLY_OP_BITCAST);
    ASSERT_TRUE(poly_dtype_eq(wmma_rewritten->src[0]->src[lane]->dtype, POLY_BFLOAT16));
    ASSERT_TRUE(poly_dtype_eq(wmma_rewritten->src[1]->src[lane]->dtype, POLY_BFLOAT16));
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, hip_float_and_half4_memory_use_renderer_vector_width) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyDType scalar_dtypes[] = {POLY_FLOAT16, POLY_FLOAT32};
  for (int d = 0; d < 2; d++) {
    PolyDType scalar = scalar_dtypes[d];
    PolyUOp *out_buf = poly_test_uop_param(ctx, scalar, 16, d * 3, POLY_ADDR_GLOBAL);
    PolyUOp *a_buf = poly_test_uop_param(ctx, scalar, 16, d * 3 + 1, POLY_ADDR_GLOBAL);
    PolyUOp *b_buf = poly_test_uop_param(ctx, scalar, 16, d * 3 + 2, POLY_ADDR_GLOBAL);
    PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
    PolyUOp *four = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
    PolyUOp *out_src[] = {out_buf, zero, four};
    PolyUOp *a_src[] = {a_buf, zero, four};
    PolyUOp *b_src[] = {b_buf, zero, four};
    PolyUOp *out_addr = poly_uop(ctx, POLY_OP_SHRINK, scalar, out_src, 3, poly_arg_none());
    PolyUOp *a_addr = poly_uop(ctx, POLY_OP_SHRINK, scalar, a_src, 3, poly_arg_none());
    PolyUOp *b_addr = poly_uop(ctx, POLY_OP_SHRINK, scalar, b_src, 3, poly_arg_none());
    PolyUOp *a_vec = poly_uop1(ctx, POLY_OP_LOAD, scalar, a_addr, poly_arg_none());
    PolyUOp *b_vec = poly_uop1(ctx, POLY_OP_LOAD, scalar, b_addr, poly_arg_none());
    PolyUOp *add_vec = poly_uop2(ctx, POLY_OP_ADD, scalar, a_vec, b_vec, poly_arg_none());
    PolyUOp *sink = poly_uop_sink1(
        ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_addr, add_vec, poly_arg_none())
    );

    PolyUOp *rewritten = poly_rewrite_hip(ctx, sink);
    ASSERT_NOT_NULL(rewritten);
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
    ASSERT_NOT_NULL(topo);
    int scalar_loads = 0, vector_loads = 0;
    int scalar_adds = 0, vector_adds = 0;
    int scalar_stores = 0, vector_stores = 0;
    for (int i = 0; i < n_topo; i++) {
      if (topo[i]->op == POLY_OP_LOAD && poly_dtype_eq(topo[i]->dtype, scalar)) {
        if (poly_uop_max_numel(ctx, topo[i]) == 1)
          scalar_loads++;
        else if (poly_uop_max_numel(ctx, topo[i]) == 4)
          vector_loads++;
      }
      if (topo[i]->op == POLY_OP_ADD && poly_dtype_eq(topo[i]->dtype, scalar)) {
        if (poly_uop_max_numel(ctx, topo[i]) == 1)
          scalar_adds++;
        else if (poly_uop_max_numel(ctx, topo[i]) == 4)
          vector_adds++;
      }
      if (topo[i]->op == POLY_OP_STORE && topo[i]->n_src >= 2 &&
          poly_dtype_eq(topo[i]->src[1]->dtype, scalar)) {
        if (poly_uop_max_numel(ctx, topo[i]->src[1]) == 1)
          scalar_stores++;
        else if (poly_uop_max_numel(ctx, topo[i]->src[1]) == 4)
          vector_stores++;
      }
    }
    /* tinygrad@2026-08-22/a9069c177a9d HIP inherits supports_float4=True: aligned float16x4
     * and float32x4 memory operations survive while devectorize_alu scalarizes
     * the ADD (renderer/__init__.py:59-64; codegen/__init__.py:123-156;
     * codegen/late/coalesce.py:129-162). */
    ASSERT_INT_EQ(scalar_loads, 0);
    ASSERT_INT_EQ(vector_loads, 2);
    ASSERT_INT_EQ(scalar_adds, 4);
    ASSERT_INT_EQ(vector_adds, 0);
    ASSERT_INT_EQ(scalar_stores, 0);
    ASSERT_INT_EQ(vector_stores, 1);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, hip_bf16_vector_memory_scalarizes) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out_buf = poly_test_uop_param(ctx, POLY_BFLOAT16, 16, 0, POLY_ADDR_GLOBAL);
  PolyUOp *in_buf = poly_test_uop_param(ctx, POLY_BFLOAT16, 16, 1, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *four = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *out_src[] = {out_buf, zero, four};
  PolyUOp *in_src[] = {in_buf, zero, four};
  PolyUOp *out_addr = poly_uop(ctx, POLY_OP_SHRINK, POLY_BFLOAT16, out_src, 3, poly_arg_none());
  PolyUOp *in_addr = poly_uop(ctx, POLY_OP_SHRINK, POLY_BFLOAT16, in_src, 3, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_LOAD, POLY_BFLOAT16, in_addr, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_addr, value, poly_arg_none())
  );
  PolyUOp *rewritten = poly_rewrite_hip(ctx, sink);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  int scalar_loads = 0, vector_loads = 0;
  int scalar_stores = 0, vector_stores = 0;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_LOAD && poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16)) {
      if (poly_uop_max_numel(ctx, topo[i]) == 1)
        scalar_loads++;
      else if (poly_uop_max_numel(ctx, topo[i]) == 4)
        vector_loads++;
    }
    if (topo[i]->op == POLY_OP_STORE && topo[i]->n_src >= 2 &&
        poly_dtype_eq(topo[i]->src[1]->dtype, POLY_BFLOAT16)) {
      if (poly_uop_max_numel(ctx, topo[i]->src[1]) == 1)
        scalar_stores++;
      else if (poly_uop_max_numel(ctx, topo[i]->src[1]) == 4)
        vector_stores++;
    }
  }
  /* tinygrad@2026-08-22/a9069c177a9d memory_coalescing only retains vector
   * memory for float/half/fp8; BF16 takes the scalar fallback
   * (codegen/late/coalesce.py:129-162). */
  ASSERT_INT_EQ(scalar_loads, 4);
  ASSERT_INT_EQ(vector_loads, 0);
  ASSERT_INT_EQ(scalar_stores, 4);
  ASSERT_INT_EQ(vector_stores, 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, hip_gated_bf16_load_legalizes_late_zero_alternative) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_BFLOAT16, 1, 0, POLY_ADDR_GLOBAL);
  PolyParamArg gate_arg = {.slot = 1, .addrspace = POLY_ADDR_ALU};
  PolyUOp *gate = poly_uop1(
      ctx, POLY_OP_PARAM, POLY_BOOL, poly_uop_stack(ctx, NULL, 0), poly_arg_param(&gate_arg)
  );
  PolyUOp *offset = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *gated_offset =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, gate, offset, invalid, poly_arg_none());
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_BFLOAT16, buf, gated_offset, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_BFLOAT16, index, poly_arg_none());
  PolyUOp *rewritten = poly_rewrite_hip(ctx, poly_uop_sink1(ctx, load));
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *gated_load = NULL;
  int raw_bf16_consts = 0;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_LOAD && poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16) &&
        topo[i]->n_src == 3)
      gated_load = topo[i];
    if (topo[i]->op == POLY_OP_CONST && poly_dtype_eq(topo[i]->dtype, POLY_BFLOAT16))
      raw_bf16_consts++;
  }
  /* Pinned codegen/__init__.py:124-137 moves gates before the renderer-final
   * matcher. The BF16 zero alternative introduced by gater.py:14-18 is
   * therefore encoded by HIPRenderer.extra_matcher instead of remaining a raw
   * numeric CONST in uint16 storage. */
  ASSERT_NOT_NULL(gated_load);
  ASSERT_INT_EQ(gated_load->src[1]->op, POLY_OP_BITCAST);
  ASSERT_TRUE(poly_dtype_eq(gated_load->src[1]->dtype, POLY_BFLOAT16));
  ASSERT_INT_EQ(raw_bf16_consts, 0);

  poly_ctx_destroy(ctx);
  PASS();
}
#endif

TEST(codegen, webgpu_decomposes_u64_threefry_buffers_to_u32_lanes) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_UINT64, 1, 0);
  PolyUOp *xbuf = program_param(ctx, POLY_UINT64, 1, 1);
  PolyUOp *kbuf = program_param(ctx, POLY_UINT64, 1, 2);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *oidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT64, out, zero, poly_arg_none());
  PolyUOp *xidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT64, xbuf, zero, poly_arg_none());
  PolyUOp *kidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT64, kbuf, zero, poly_arg_none());
  PolyUOp *x = poly_uop1(ctx, POLY_OP_LOAD, POLY_UINT64, xidx, poly_arg_none());
  PolyUOp *key = poly_uop1(ctx, POLY_OP_LOAD, POLY_UINT64, kidx, poly_arg_none());
  PolyUOp *value = poly_uop2(ctx, POLY_OP_THREEFRY, POLY_UINT64, x, key, poly_arg_none());
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, oidx, value, poly_arg_none()));

  PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  ASSERT_TRUE(n_topo > 0);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_THREEFRY), 0);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_LOAD), 4);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_STORE), 2);

  bool lane_seen[3][2] = {{false}};
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    PolyDType scalar = u->dtype;
    ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
    if (u->op == POLY_OP_PARAM) {
      ASSERT_INT_EQ(u->dtype.bitsize, 32);
      ASSERT_INT_EQ(poly_uop_max_numel(ctx, u), 2);
    }
    if ((u->op != POLY_OP_LOAD && u->op != POLY_OP_STORE) || u->n_src < 1) continue;
    PolyUOp *idx = u->src[0];
    ASSERT_TRUE(idx->op == POLY_OP_INDEX && idx->n_src >= 2);
    PolyUOp *param = idx->src[0], *offset = idx->src[1];
    ASSERT_TRUE(
        param->op == POLY_OP_PARAM && param->arg.kind == POLY_ARG_PARAM && param->arg.param
    );
    ASSERT_INT_EQ(offset->op, POLY_OP_CAST);
    ASSERT_TRUE(poly_dtype_eq(offset->dtype, POLY_INT32));
    ASSERT_INT_EQ(offset->n_src, 1);
    offset = offset->src[0];
    ASSERT_TRUE(
        offset->op == POLY_OP_CONST && poly_dtype_eq(offset->dtype, POLY_WEAKINT) &&
        offset->arg.kind == POLY_ARG_INT
    );
    ASSERT_TRUE(param->arg.param->slot >= 0 && param->arg.param->slot < 3);
    ASSERT_TRUE(offset->arg.i >= 0 && offset->arg.i < 2);
    lane_seen[param->arg.param->slot][offset->arg.i] = true;
  }
  for (int p = 0; p < 3; p++)
    for (int lane = 0; lane < 2; lane++)
      ASSERT_TRUE(lane_seen[p][lane]);

  int n_lin = 0;
  PolyUOp **lin = poly_do_linearize(ctx, rewritten, &n_lin);
  ASSERT_NOT_NULL(lin);
  char *src = poly_render_wgsl(ctx, lin, n_lin, "threefry_u64_buffers");
  ASSERT_NOT_NULL(src);
  ASSERT_NOT_NULL(strstr(src, "array<u32>"));
  ASSERT_TRUE(strstr(src, "<<32") == NULL && strstr(src, "<< 32") == NULL);
  ASSERT_TRUE(strstr(src, ">>32") == NULL && strstr(src, ">> 32") == NULL);

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, webgpu_decomposes_exact_uint64_bigint_const_to_u32_lanes) {
  /* v0.15 pm_long_decomp splits the value before the general CAST.
   * Check both compiler-created constants and the public CAST(CONST). */
  for (int committed = 0; committed < 2; committed++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyInt value = {0};
    ASSERT_TRUE(poly_int_from_decimal(&value, "18446744073709550593"));
    PolyUOp *constant = committed
                            ? poly_uop_const_dtype(ctx, poly_int_as_arg(&value), POLY_UINT64)
                            : poly_uop0(ctx, POLY_OP_CONST, POLY_UINT64, poly_int_as_arg(&value));
    poly_int_free(&value);

    PolyUOp *out = program_param(ctx, POLY_UINT64, 1, 0);
    PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
    PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT64, out, zero, poly_arg_none());
    PolyUOp *sink = poly_uop_sink1(
        ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, constant, poly_arg_none())
    );

    PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
    ASSERT_NOT_NULL(rewritten);
    int n = 0;
    PolyUOp **topo = poly_uop_toposort_alloc(ctx, rewritten, &n);
    ASSERT_NOT_NULL(topo);
    bool saw_low = false, saw_high = false;
    for (int i = 0; i < n; i++) {
      PolyUOp *u = topo[i];
      if (u->op != POLY_OP_CAST || !poly_dtype_eq(u->dtype, POLY_UINT32) || u->n_src != 1 ||
          u->src[0]->op != POLY_OP_CONST || !poly_dtype_eq(u->src[0]->dtype, POLY_WEAKINT))
        continue;
      uint64_t lane = poly_arg_integer_to_u64_mod(u->src[0]->arg);
      if (lane == UINT64_C(4294966273)) saw_low = true;
      if (lane == UINT64_C(4294967295)) saw_high = true;
    }
    ASSERT_TRUE(saw_low);
    ASSERT_TRUE(saw_high);
    poly_uop_toposort_free(topo);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(codegen, emulated_division_keeps_zero_guard_before_word_splitting) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *addr[3];
  for (int i = 0; i < 3; i++)
    addr[i] = poly_uop_index(ctx, poly_test_program_param(ctx, POLY_UINT64, 1, i), &zero, 1);
  PolyUOp *q =
      poly_uop_alu2(ctx, POLY_OP_CDIV, poly_uop_load(ctx, addr[1]), poly_uop_load(ctx, addr[2]));
  PolyUOp *store = poly_uop_store(ctx, addr[0], q);
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "word_div");
  int previous = poly_get_emulated_dtypes();
  ASSERT_INT_EQ(poly_set_emulated_dtypes(1 << poly_dtype_id_by_name("long")), 0);
  PolyRewriteOpts opts = {.caps = poly_c_renderer_caps(), .device = POLY_DEVICE_CPU};
  PolyUOp *lowered = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  poly_set_emulated_dtypes(previous);
  ASSERT_NOT_NULL(lowered);
  int n = 0;
  PolyUOp **ops = poly_do_linearize(ctx, lowered, &n);
  ASSERT_NOT_NULL(ops);
  /* No native divide remains for the C renderer to guard. */
  ASSERT_INT_EQ(count_lin_ops(ops, n, POLY_OP_CDIV), 0);
  uint64_t out = 1, a = UINT64_MAX, b = 0;
  void *args[] = {&out, &a, &b};
  bool valid = poly_interp_eval(ctx, ops, n, args, 3) == 0 && out == 0;
  b = 3;
  valid &= poly_interp_eval(ctx, ops, n, args, 3) == 0 && out == a / b;
  free(ops);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(codegen, webgpu_decomposes_long_divmod_without_shift32) {
  struct {
    PolyDType dtype;
    PolyOps op;
  } cases[] = {
      {POLY_INT64, POLY_OP_CDIV},
      {POLY_INT64, POLY_OP_CMOD},
      {POLY_UINT64, POLY_OP_CDIV},
      {POLY_UINT64, POLY_OP_CMOD},
  };

  for (int ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ci++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = program_param(ctx, cases[ci].dtype, 1, 0);
    PolyUOp *abuf = program_param(ctx, cases[ci].dtype, 1, 1);
    PolyUOp *bbuf = program_param(ctx, cases[ci].dtype, 1, 2);
    PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
    PolyUOp *oidx = poly_uop2(ctx, POLY_OP_INDEX, cases[ci].dtype, out, zero, poly_arg_none());
    PolyUOp *aidx = poly_uop2(ctx, POLY_OP_INDEX, cases[ci].dtype, abuf, zero, poly_arg_none());
    PolyUOp *bidx = poly_uop2(ctx, POLY_OP_INDEX, cases[ci].dtype, bbuf, zero, poly_arg_none());
    PolyUOp *a = poly_uop1(ctx, POLY_OP_LOAD, cases[ci].dtype, aidx, poly_arg_none());
    PolyUOp *b = poly_uop1(ctx, POLY_OP_LOAD, cases[ci].dtype, bidx, poly_arg_none());
    PolyUOp *value = poly_uop2(ctx, cases[ci].op, cases[ci].dtype, a, b, poly_arg_none());
    PolyUOp *sink =
        poly_uop_sink1(ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, oidx, value, poly_arg_none()));

    PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
    ASSERT_NOT_NULL(rewritten);
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
    ASSERT_NOT_NULL(topo);
    ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_LOAD), 4);
    ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_STORE), 2);
    for (int i = 0; i < n_topo; i++) {
      PolyUOp *u = topo[i];
      PolyDType scalar = u->dtype;
      ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
      if ((u->op == POLY_OP_SHL || u->op == POLY_OP_SHR) && u->n_src >= 2 &&
          u->src[1]->op == POLY_OP_CONST && u->src[1]->arg.kind == POLY_ARG_INT)
        ASSERT_TRUE(u->src[1]->arg.i >= 0 && u->src[1]->arg.i < 32);
      if (u->op == POLY_OP_PARAM) {
        ASSERT_INT_EQ(u->dtype.bitsize, 32);
        ASSERT_INT_EQ(poly_uop_max_numel(ctx, u), 2);
      }
    }
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(codegen, webgpu_long_shift_matches_current_word_decomposition) {
  /* Tinygrad 2026-08-22/a9069c177a9d dtype.py:40-48 consumes the count's
   * low word and branches only on low_word >= 32. */
  struct {
    PolyOps op;
    PolyDType dtype;
    uint64_t value;
    uint32_t shift;
    uint64_t expected;
  } cases[] = {
      {POLY_OP_SHR, POLY_INT64, UINT64_C(0x0000000080000000), 1, UINT64_C(0x0000000040000000)},
      {POLY_OP_SHR, POLY_INT64, UINT64_MAX, 32, UINT64_MAX},
      {POLY_OP_SHR, POLY_INT64, UINT64_C(0x8000000000000000), 64, UINT64_C(0xffffffff80000000)},
      {POLY_OP_SHR, POLY_INT64, UINT64_C(0x7fffffffffffffff), 64, UINT64_C(0x000000007fffffff)},
      {POLY_OP_SHL, POLY_INT64, UINT64_C(0x0000000080000000), 1, UINT64_C(0x0000000100000000)},
      {POLY_OP_SHL, POLY_INT64, UINT64_MAX, 64, UINT64_C(0xffffffff00000000)},
      {POLY_OP_SHR, POLY_UINT64, UINT64_MAX, 1, UINT64_C(0x7fffffffffffffff)},
  };

  for (int ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ci++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = program_param(ctx, cases[ci].dtype, 1, 0);
    PolyUOp *in = program_param(ctx, cases[ci].dtype, 1, 1);
    PolyUOp *shift = program_param(ctx, POLY_UINT32, 1, 2);
    PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
    PolyUOp *oidx = poly_uop2(ctx, POLY_OP_INDEX, cases[ci].dtype, out, zero, poly_arg_none());
    PolyUOp *iidx = poly_uop2(ctx, POLY_OP_INDEX, cases[ci].dtype, in, zero, poly_arg_none());
    PolyUOp *sidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT32, shift, zero, poly_arg_none());
    PolyUOp *value = poly_uop2(
        ctx, cases[ci].op, cases[ci].dtype,
        poly_uop1(ctx, POLY_OP_LOAD, cases[ci].dtype, iidx, poly_arg_none()),
        poly_uop1(ctx, POLY_OP_LOAD, POLY_UINT32, sidx, poly_arg_none()), poly_arg_none()
    );
    PolyUOp *sink =
        poly_uop_sink1(ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, oidx, value, poly_arg_none()));
    PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
    ASSERT_NOT_NULL(rewritten);

    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
    ASSERT_NOT_NULL(topo);
    for (int i = 0; i < n_topo; i++) {
      PolyDType scalar = topo[i]->dtype;
      ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
    }

    int n_lin = 0;
    PolyUOp **lin = poly_do_linearize(ctx, rewritten, &n_lin);
    ASSERT_NOT_NULL(lin);
    uint32_t out_words[2] = {0, 0};
    uint32_t in_words[2] = {(uint32_t)cases[ci].value, (uint32_t)(cases[ci].value >> 32)};
    uint32_t shift_value = cases[ci].shift;
    void *args[3] = {out_words, in_words, &shift_value};
    ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n_lin, args, 3), 0);
    uint64_t got = (uint64_t)out_words[0] | ((uint64_t)out_words[1] << 32);
    if (got != cases[ci].expected) {
      free(lin);
      poly_ctx_destroy(ctx);
      FAIL(
          "case %d %s value=0x%016" PRIx64 " shift=%" PRIu32 " got=0x%016" PRIx64
          " expected=0x%016" PRIx64,
          ci, poly_op_name(cases[ci].op), cases[ci].value, cases[ci].shift, got, cases[ci].expected
      );
    }

    free(lin);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(codegen, webgpu_long_shift_uses_dynamic_count_low_word) {
  struct {
    uint64_t value;
    uint64_t shift;
    uint64_t expected;
  } cases[] = {
      {UINT64_C(0x0000000080000000), 1, UINT64_C(0x0000000040000000)},
      {UINT64_C(0x8000000000000000), UINT64_C(1) << 32, UINT64_C(0x8000000000000000)},
  };

  for (int ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ci++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = program_param(ctx, POLY_INT64, 1, 0);
    PolyUOp *in = program_param(ctx, POLY_INT64, 1, 1);
    PolyUOp *shift = program_param(ctx, POLY_INT64, 1, 2);
    PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
    PolyUOp *oidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT64, out, zero, poly_arg_none());
    PolyUOp *iidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT64, in, zero, poly_arg_none());
    PolyUOp *sidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT64, shift, zero, poly_arg_none());
    PolyUOp *value = poly_uop2(
        ctx, POLY_OP_SHR, POLY_INT64,
        poly_uop1(ctx, POLY_OP_LOAD, POLY_INT64, iidx, poly_arg_none()),
        poly_uop1(ctx, POLY_OP_LOAD, POLY_INT64, sidx, poly_arg_none()), poly_arg_none()
    );
    PolyUOp *sink =
        poly_uop_sink1(ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, oidx, value, poly_arg_none()));
    PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
    ASSERT_NOT_NULL(rewritten);

    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
    ASSERT_NOT_NULL(topo);
    for (int i = 0; i < n_topo; i++) {
      PolyDType scalar = topo[i]->dtype;
      ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
    }

    int n_lin = 0;
    PolyUOp **lin = poly_do_linearize(ctx, rewritten, &n_lin);
    ASSERT_NOT_NULL(lin);
    uint32_t out_words[2] = {0, 0};
    uint32_t in_words[2] = {(uint32_t)cases[ci].value, (uint32_t)(cases[ci].value >> 32)};
    uint32_t shift_words[2] = {(uint32_t)cases[ci].shift, (uint32_t)(cases[ci].shift >> 32)};
    void *args[3] = {out_words, in_words, shift_words};
    ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n_lin, args, 3), 0);
    uint64_t got = (uint64_t)out_words[0] | ((uint64_t)out_words[1] << 32);
    if (got != cases[ci].expected) {
      free(lin);
      poly_ctx_destroy(ctx);
      FAIL(
          "case %d value=0x%016" PRIx64 " shift=0x%016" PRIx64 " got=0x%016" PRIx64
          " expected=0x%016" PRIx64,
          ci, cases[ci].value, cases[ci].shift, got, cases[ci].expected
      );
    }

    free(lin);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(codegen, webgpu_decomposes_raw_mixed_width_long_shift) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_INT64, 1, 0);
  PolyUOp *in = program_param(ctx, POLY_INT32, 1, 1);
  PolyUOp *shift = program_param(ctx, POLY_UINT32, 1, 2);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *input = poly_uop1(
      ctx, POLY_OP_LOAD, POLY_INT32,
      poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, in, zero, poly_arg_none()), poly_arg_none()
  );
  PolyUOp *value = poly_uop2(
      ctx, POLY_OP_SHL, POLY_INT64,
      poly_uop1(ctx, POLY_OP_CAST, POLY_INT64, input, poly_arg_none()),
      poly_uop1(
          ctx, POLY_OP_LOAD, POLY_UINT32,
          poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT32, shift, zero, poly_arg_none()), poly_arg_none()
      ),
      poly_arg_none()
  );
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop2(
               ctx, POLY_OP_STORE, POLY_VOID,
               poly_uop2(ctx, POLY_OP_INDEX, POLY_INT64, out, zero, poly_arg_none()), value,
               poly_arg_none()
           )
  );
  PolyUOp *rewritten = poly_rewrite_webgpu(ctx, sink);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n_topo; i++) {
    PolyDType scalar = topo[i]->dtype;
    ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
  }

  int n_lin = 0;
  PolyUOp **lin = poly_do_linearize(ctx, rewritten, &n_lin);
  ASSERT_NOT_NULL(lin);
  uint32_t out_words[2] = {0, 0};
  int32_t input_value = 7;
  uint32_t shift_value = 2;
  void *args[3] = {out_words, &input_value, &shift_value};
  ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n_lin, args, 3), 0);
  ASSERT_TRUE(((uint64_t)out_words[0] | ((uint64_t)out_words[1] << 32)) == UINT64_C(28));

  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, c_renderer_matches_pinned_clang_transcendental_caps) {
  /* Pinned ClangRenderer removes EXP2, LOG2, and SIN from code_for_op so
   * codegen applies the shared transcendental decompositions
   * (tinygrad/renderer/cstyle.py:246-269). */
  PolyRendererCaps caps = poly_c_renderer_caps();
  ASSERT_FALSE(caps.has_exp2);
  ASSERT_FALSE(caps.has_log2);
  ASSERT_FALSE(caps.has_sin);
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_FLOAT32, POLY_FLOAT64};
  for (int i = 0; i < 2; i++) {
    PolyUOp *input = poly_uop0(ctx, POLY_OP_PARAM, types[i], poly_arg_int(0));
    PolyUOp *sine = poly_uop1(ctx, POLY_OP_SIN, types[i], input, poly_arg_none());
    PolyUOp *lowered = poly_pm_rewrite(poly_get_transcendental_patterns(caps), ctx, sine);
    ASSERT_NOT_NULL(lowered);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, simplifying_pow2_floor_ops_precede_generic_floor_decomposition) {
  /* Current tinygrad codegen/decomp/op.py:get_simplifying_rewrite_patterns
   * lowers signed floor division/modulo by a power of two before the generic
   * floor-to-C rules. Arithmetic SHR and two's-complement AND are exact for
   * negative inputs too. */
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg arg = {
      .slot = -1,
      .name = "x",
      .min_val = poly_arg_int(-16),
      .max_val = poly_arg_int(16),
      .has_minmax = true,
      .addrspace = POLY_ADDR_ALU,
  };
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_STACK, POLY_VOID, poly_arg_none());
  PolyUOp *x = poly_uop1(ctx, POLY_OP_PARAM, POLY_INT32, shape, poly_arg_param(&arg));
  PolyUOp *eight = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyRendererCaps caps = poly_c_renderer_caps();

  PolyUOp *div = poly_uop2(ctx, POLY_OP_FLOORDIV, POLY_INT32, x, eight, poly_arg_none());
  PolyUOp *div_out = poly_graph_rewrite(ctx, div, poly_get_simplifying_rewrite_patterns(caps));
  ASSERT_INT_EQ(div_out->op, POLY_OP_SHR);
  ASSERT_TRUE(div_out->src[0] == x);
  ASSERT_INT_EQ(div_out->src[1]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(div_out->src[1]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(div_out->src[1]->arg.i, 3);

  PolyUOp *mod = poly_uop2(ctx, POLY_OP_FLOORMOD, POLY_INT32, x, eight, poly_arg_none());
  PolyUOp *mod_out = poly_graph_rewrite(ctx, mod, poly_get_simplifying_rewrite_patterns(caps));
  ASSERT_INT_EQ(mod_out->op, POLY_OP_AND);
  ASSERT_TRUE(mod_out->src[0] == x);
  ASSERT_INT_EQ(mod_out->src[1]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(mod_out->src[1]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(mod_out->src[1]->arg.i, 7);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, op_owner_default_rule_graphs) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_cast(
      ctx, poly_uop_variable(ctx, "x", poly_arg_int(-10), poly_arg_int(10), POLY_WEAKINT, 1, false),
      POLY_INT32
  );
  PolyUOp *y = poly_uop_cast(
      ctx, poly_uop_variable(ctx, "y", poly_arg_int(-10), poly_arg_int(10), POLY_WEAKINT, 1, false),
      POLY_INT32
  );
  PolyUOp *p = poly_uop_cast(
      ctx, poly_uop_variable(ctx, "p", poly_arg_int(0), poly_arg_int(10), POLY_WEAKINT, 1, false),
      POLY_INT32
  );
  PolyUOp *one = poly_uop_const_int(ctx, 1), *neg = poly_uop_const_int(ctx, -1);
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *three = poly_uop_const_int(ctx, 3);
  PolyUOp *four = poly_uop_const_int(ctx, 4), *five = poly_uop_const_int(ctx, 5),
          *eight = poly_uop_const_int(ctx, 8);
  PolyUOp *rem = poly_uop_alu2(ctx, POLY_OP_CMOD, x, three);
  PolyUOp *signs = poly_uop_binop(
      ctx, POLY_OP_CMPNE, poly_uop_binop(ctx, POLY_OP_CMPLT, x, zero),
      poly_uop_binop(ctx, POLY_OP_CMPLT, three, zero)
  );
  PolyUOp *adjust =
      poly_uop_binop(ctx, POLY_OP_AND, poly_uop_binop(ctx, POLY_OP_CMPNE, rem, zero), signs);
  PolyUOp *bias = poly_uop_where(
      ctx, poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(false)),
      poly_uop_sub(ctx, eight, one), zero
  );
  struct {
    const char *name;
    bool early;
    PolyUOp *raw, *expected;
  } cases[] = {
      {"mul_one", false, poly_uop_mul(ctx, x, one), NULL},
      {"cdiv_one", false, poly_uop_alu2(ctx, POLY_OP_CDIV, x, one), NULL},
      {"cdiv_positive", false, poly_uop_alu2(ctx, POLY_OP_CDIV, p, eight),
       poly_uop_binop(ctx, POLY_OP_SHR, poly_uop_add(ctx, p, bias), three)},
      {"not_lt", false, poly_uop_logical_not(ctx, poly_uop_binop(ctx, POLY_OP_CMPLT, x, four)),
       poly_uop_binop(ctx, POLY_OP_CMPLT, poly_uop_sub(ctx, four, one), x)},
      {"negative_compare", false,
       poly_uop_binop(ctx, POLY_OP_CMPLT, poly_uop_mul(ctx, x, neg), poly_uop_mul(ctx, y, three)),
       poly_uop_binop(ctx, POLY_OP_CMPLT, poly_uop_mul(ctx, y, poly_uop_mul(ctx, three, neg)), x)},
      {"negative_constant", false,
       poly_uop_binop(ctx, POLY_OP_CMPLT, poly_uop_mul(ctx, x, neg), three),
       poly_uop_binop(ctx, POLY_OP_CMPLT, poly_uop_mul(ctx, three, neg), x)},
      {"singleton_interval", false,
       poly_uop_binop(
           ctx, POLY_OP_AND, poly_uop_binop(ctx, POLY_OP_CMPLT, three, x),
           poly_uop_binop(ctx, POLY_OP_CMPLT, x, five)
       ),
       poly_uop_eq(ctx, x, poly_uop_add(ctx, three, one))},
      {"floor_general", true, poly_uop_alu2(ctx, POLY_OP_FLOORDIV, x, three),
       poly_uop_sub(ctx, poly_uop_alu2(ctx, POLY_OP_CDIV, x, three), adjust)},
      {"mod_general", true, poly_uop_alu2(ctx, POLY_OP_FLOORMOD, x, three),
       poly_uop_add(ctx, rem, poly_uop_where(ctx, adjust, three, zero))},
  };
  bool ok = true;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    PolyPatternMatcher *pm = cases[i].early
                                 ? poly_get_simplifying_rewrite_patterns(poly_c_renderer_caps())
                                 : poly_get_late_rewrite_patterns(poly_c_renderer_caps());
    PolyUOp *actual = poly_pm_rewrite(pm, ctx, cases[i].raw);
    if (actual != cases[i].expected) {
      fprintf(stderr, "op owner mismatch: %s\n", cases[i].name);
      ok = false;
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, late_demorgan_uses_renderer_or) {
  /* Current tinygrad codegen/decomp/op.py:get_late_rewrite_patterns rewrites
   * logical_not(x) & logical_not(y) to logical_not(x | y). */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_STACK, POLY_VOID, poly_arg_none());
  PolyParamArg x_arg = {
      .slot = -1,
      .name = "x",
      .min_val = poly_arg_int(0),
      .max_val = poly_arg_int(1),
      .has_minmax = true,
      .addrspace = POLY_ADDR_ALU,
  };
  PolyParamArg y_arg = x_arg;
  y_arg.name = "y";
  PolyUOp *x = poly_uop1(ctx, POLY_OP_PARAM, POLY_BOOL, shape, poly_arg_param(&x_arg));
  PolyUOp *y = poly_uop1(ctx, POLY_OP_PARAM, POLY_BOOL, shape, poly_arg_param(&y_arg));
  PolyUOp *true_const = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  PolyUOp *not_x = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, x, true_const, poly_arg_none());
  PolyUOp *not_y = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, y, true_const, poly_arg_none());
  PolyUOp *both = poly_uop2(ctx, POLY_OP_AND, POLY_BOOL, not_x, not_y, poly_arg_none());

  PolyUOp *out =
      poly_graph_rewrite(ctx, both, poly_get_late_rewrite_patterns(poly_c_renderer_caps()));
  ASSERT_INT_EQ(out->op, POLY_OP_CMPEQ);
  ASSERT_INT_EQ(out->src[0]->op, POLY_OP_OR);
  ASSERT_TRUE(out->src[0]->src[0] == x);
  ASSERT_TRUE(out->src[0]->src[1] == y);
  ASSERT_PTR_EQ(out->src[1], poly_uop_const_typed(ctx, POLY_BOOL, 0));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, late_fdiv_rewrites_follow_renderer_capability) {
  /* tinygrad@2026-08-22/a9069c177a9d codegen/decomp/op.py:134-136 gates both
   * RECIPROCAL(x) -> FDIV(1,x) and a*FDIV(1,b) -> FDIV(a,b) on FDIV being
   * present in the renderer op table. UPat multiplication is commutative. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop0(ctx, POLY_OP_PARAM, POLY_FLOAT32, poly_arg_int(0));
  PolyUOp *b = poly_uop0(ctx, POLY_OP_PARAM, POLY_FLOAT32, poly_arg_int(1));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *div = poly_uop2(ctx, POLY_OP_FDIV, POLY_FLOAT32, one, b, poly_arg_none());
  PolyUOp *raw = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, a, div, poly_arg_none());

  PolyRendererCaps without_fdiv = {0};
  PolyUOp *kept = poly_graph_rewrite(ctx, raw, poly_get_late_rewrite_patterns(without_fdiv));
  ASSERT_INT_EQ(kept->op, POLY_OP_MUL);
  ASSERT_INT_EQ(kept->n_src, 2);
  ASSERT_INT_EQ(kept->src[1]->op, POLY_OP_FDIV);

  PolyRendererCaps with_fdiv = {.has_fdiv = true};
  PolyUOp *folded = poly_graph_rewrite(ctx, raw, poly_get_late_rewrite_patterns(with_fdiv));
  ASSERT_INT_EQ(folded->op, POLY_OP_FDIV);
  ASSERT_INT_EQ(folded->n_src, 2);
  ASSERT_TRUE(folded->src[0] == a);
  ASSERT_TRUE(folded->src[1] == b);

  PolyUOp *raw_reversed = poly_uop2(ctx, POLY_OP_MUL, POLY_FLOAT32, div, a, poly_arg_none());
  PolyUOp *folded_reversed =
      poly_graph_rewrite(ctx, raw_reversed, poly_get_late_rewrite_patterns(with_fdiv));
  ASSERT_INT_EQ(folded_reversed->op, POLY_OP_FDIV);
  ASSERT_INT_EQ(folded_reversed->n_src, 2);
  ASSERT_TRUE(folded_reversed->src[0] == a);
  ASSERT_TRUE(folded_reversed->src[1] == b);

  PolyUOp *reciprocal = poly_uop1(ctx, POLY_OP_RECIPROCAL, POLY_FLOAT32, b, poly_arg_none());
  PolyUOp *reciprocal_out =
      poly_graph_rewrite(ctx, reciprocal, poly_get_late_rewrite_patterns(with_fdiv));
  ASSERT_INT_EQ(reciprocal_out->op, POLY_OP_FDIV);
  ASSERT_INT_EQ(reciprocal_out->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(reciprocal_out->src[0]->dtype, POLY_WEAKFLOAT));
  ASSERT_TRUE(
      reciprocal_out->src[0]->arg.kind == POLY_ARG_FLOAT && reciprocal_out->src[0]->arg.f == 1.0
  );
  ASSERT_TRUE(reciprocal_out->src[1] == b);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, decomp_owner_integer_mulacc) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_INT32, POLY_UINT64};
  bool ok = true;
  for (int i = 0; i < 2; i++) {
    PolyUOp *a = program_param(ctx, types[i], 1, 0);
    PolyUOp *b = program_param(ctx, types[i], 1, 1);
    PolyUOp *c = program_param(ctx, types[i], 1, 2);
    PolyUOp *raw = poly_uop_add(ctx, poly_uop_mul(ctx, a, b), c);
    PolyUOp *out = poly_pm_rewrite(
        poly_get_late_rewrite_patterns((PolyRendererCaps){.has_mulacc = true}), ctx, raw
    );
    ok &= out && out->op == POLY_OP_MULACC && out->n_src == 3 && out->src[0] == a &&
          out->src[1] == b && out->src[2] == c;
    ok &= poly_pm_rewrite(poly_get_late_rewrite_patterns((PolyRendererCaps){0}), ctx, raw) == NULL;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, decomp_owner_wide_shift_mulacc) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = program_param(ctx, POLY_UINT64, 1, 0);
  PolyUOp *c = program_param(ctx, POLY_UINT64, 1, 1);
  int shifts[] = {40, 63};
  bool ok = true;
  for (int i = 0; i < 2; i++) {
    PolyUOp *shl = poly_uop2(
        ctx, POLY_OP_SHL, POLY_UINT64, x, poly_uop_const_int(ctx, shifts[i]), poly_arg_none()
    );
    PolyUOp *out = poly_pm_rewrite(
        poly_get_late_rewrite_patterns((PolyRendererCaps){.has_mulacc = true}), ctx,
        poly_uop_add(ctx, shl, c)
    );
    ok &= out && out->op == POLY_OP_MULACC && out->n_src == 3 && out->src[0] == x &&
          out->src[2] == c && out->src[1]->op == POLY_OP_CONST &&
          poly_dtype_eq(out->src[1]->dtype, POLY_UINT64) &&
          poly_arg_integer_to_u64_mod(out->src[1]->arg) == (UINT64_C(1) << shifts[i]);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, decomp_owner_unsigned_power_of_two_endpoint) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = program_param(ctx, POLY_UINT64, 1, 0);
  uint32_t limbs[] = {0, UINT32_C(0x80000000)};
  PolyUOp *den = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_bigint(1, limbs, 2));
  PolyOps inputs[] = {POLY_OP_MUL, POLY_OP_CDIV, POLY_OP_FLOORDIV, POLY_OP_FLOORMOD};
  PolyOps outputs[] = {POLY_OP_SHL, POLY_OP_SHR, POLY_OP_SHR, POLY_OP_AND};
  bool ok = true;
  for (int i = 0; i < 4; i++) {
    PolyPatternMatcher *pm = i < 2 ? poly_get_late_rewrite_patterns((PolyRendererCaps){0})
                                   : poly_get_simplifying_rewrite_patterns((PolyRendererCaps){0});
    PolyUOp *raw = poly_uop2(ctx, inputs[i], POLY_UINT64, x, den, poly_arg_none());
    PolyUOp *out = poly_pm_rewrite(pm, ctx, raw);
    ok &= out && out->op == outputs[i] && out->n_src == 2 && out->src[0] == x &&
          out->src[1]->arg.kind == POLY_ARG_INT && out->src[1]->arg.i == (i == 3 ? INT64_MAX : 63);
  }
  /* Reading a BIGINT modulo 2^64 must not admit negative or oversized powers. */
  uint32_t too_wide[] = {0, 0, 1};
  PolyArg rejected[] = {poly_arg_int(-2), poly_arg_bigint(1, too_wide, 3)};
  for (int i = 0; i < 2; i++) {
    PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, rejected[i]);
    PolyUOp *raw = poly_uop2(ctx, POLY_OP_MUL, POLY_UINT64, x, c, poly_arg_none());
    ok &= poly_pm_rewrite(poly_get_late_rewrite_patterns((PolyRendererCaps){0}), ctx, raw) == NULL;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, decomp_owner_threefry_requires_uint64) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = program_param(ctx, POLY_UINT32, 1, 0);
  PolyUOp *raw = poly_uop2(ctx, POLY_OP_THREEFRY, POLY_UINT32, x, x, poly_arg_none());
  PolyUOp *out =
      poly_pm_rewrite(poly_get_simplifying_rewrite_patterns((PolyRendererCaps){0}), ctx, raw);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(out == NULL);
  PASS();
}

static bool decomp_owner_half_matches_pinned(PolyOps op, uint64_t expected) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_uop_const_int(ctx, 1);
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *input = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT16, shape, poly_arg_param(&arg));
  PolyUOp *raw = poly_uop1(ctx, op, POLY_FLOAT16, input, poly_arg_none());
  PolyUOp *lanes = poly_apply_devectorizer2_stage(ctx, raw, (PolyRendererCaps){.max_vec_width = 1});
  PolyUOp *out =
      poly_graph_rewrite(ctx, lanes, poly_get_transcendental_patterns((PolyRendererCaps){0}));
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, out, &n);
  bool ok = topo && count_lin_ops(topo, n, op) == 0 &&
            normalized_topology_fingerprint(ctx, topo, n, out) == expected;
  free(topo);
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(codegen, decomp_owner_half_log2) {
  ASSERT_TRUE(decomp_owner_half_matches_pinned(POLY_OP_LOG2, UINT64_C(0x438dfa682bf640ad)));
  PASS();
}

TEST(codegen, decomp_owner_half_sin) {
  ASSERT_TRUE(decomp_owner_half_matches_pinned(POLY_OP_SIN, UINT64_C(0x8c9d333d8581133f)));
  PASS();
}

TEST(codegen, transcendental_f64_reduction_preserves_precision) {
  /* PG-DIV-013 replaces the pin's 32-bit significand truncation. The lowered
   * graph must contain no native SIN and no narrowing to float32. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_FLOAT64, 1, 0);
  PolyUOp *in = program_param(ctx, POLY_FLOAT64, 1, 1);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *oidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT64, out, zero, poly_arg_none());
  PolyUOp *iidx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT64, in, zero, poly_arg_none());
  PolyUOp *value = poly_uop1(
      ctx, POLY_OP_SIN, POLY_FLOAT64,
      poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT64, iidx, poly_arg_none()), poly_arg_none()
  );
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, oidx, value, poly_arg_none()));
  PolyRewriteOpts opts = {
      .optimize = false,

      .caps = poly_c_renderer_caps(),
      .device = POLY_DEVICE_CPU,
      .opt_policy = POLY_OPT_HEURISTIC,
  };
  opts.caps.has_sin = false;
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0, f64_to_u64 = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    ASSERT_FALSE(u->op == POLY_OP_SIN);
    ASSERT_FALSE(poly_dtype_eq(u->dtype, POLY_FLOAT32));
    if (u->op != POLY_OP_BITCAST || u->n_src != 1) continue;
    PolyDType from = u->src[0]->dtype;
    PolyDType to = u->dtype;
    ASSERT_INT_EQ(from.bitsize, to.bitsize);
    if (poly_dtype_eq(from, POLY_FLOAT64) && poly_dtype_eq(to, POLY_UINT64)) f64_to_u64++;
  }
  ASSERT_TRUE(f64_to_u64 > 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, bf16_transcendental_widens_to_f32_like_tinygrad) {
  /* Current tinygrad get_transcendental_patterns keeps
   * BF16 outside TRANSCENDENTAL_DTYPES and rewrites it as
   * CAST(BF16, EXP2(CAST(F32, input))) after devectorizer2 scalarizes the
   * shaped PARAM. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *input = poly_uop1(ctx, POLY_OP_PARAM, POLY_BFLOAT16, shape, poly_arg_param(&arg));
  PolyUOp *raw = poly_uop1(ctx, POLY_OP_EXP2, POLY_BFLOAT16, input, poly_arg_none());
  PolyUOp *lanes = poly_apply_devectorizer2_stage(ctx, raw, (PolyRendererCaps){.max_vec_width = 1});
  ASSERT_NOT_NULL(lanes);
  ASSERT_INT_EQ(lanes->op, POLY_OP_STACK);
  PolyUOp *rewritten =
      poly_graph_rewrite(ctx, lanes, poly_get_transcendental_patterns((PolyRendererCaps){0}));
  ASSERT_NOT_NULL(rewritten);
  ASSERT_EQ(rewritten->op, POLY_OP_STACK);
  ASSERT_TRUE(poly_dtype_eq(rewritten->dtype, POLY_BFLOAT16));
  ASSERT_INT_EQ(rewritten->n_src, 1);

  int n_topo = 0;
  int raw_exp2 = 0, bf16_nodes = 0, bf16_to_f32 = 0, f32_to_bf16 = 0;
  int f32_bitcasts = 0, bf16_bitcasts = 0;
  int floordiv_nodes = 0, cdiv_nodes = 0, cmod_nodes = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  /* v0.15 polyN starts with the first coefficient, without 0*x. */
  ASSERT_INT_EQ(n_topo, 72);
  ASSERT_TRUE(
      normalized_topology_fingerprint(ctx, topo, n_topo, rewritten) == UINT64_C(0xaeceae5e90689581)
  );
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_EXP2) raw_exp2++;
    if (u->op == POLY_OP_FLOORDIV) floordiv_nodes++;
    if (u->op == POLY_OP_CDIV) cdiv_nodes++;
    if (u->op == POLY_OP_CMOD) cmod_nodes++;
    if (poly_dtype_eq(u->dtype, POLY_BFLOAT16)) bf16_nodes++;
    if (u->op == POLY_OP_CAST && u->n_src == 1 && poly_dtype_eq(u->src[0]->dtype, POLY_BFLOAT16) &&
        poly_dtype_eq(u->dtype, POLY_FLOAT32))
      bf16_to_f32++;
    if (u->op == POLY_OP_CAST && u->n_src == 1 && poly_dtype_eq(u->src[0]->dtype, POLY_FLOAT32) &&
        poly_dtype_eq(u->dtype, POLY_BFLOAT16))
      f32_to_bf16++;
    if (u->op == POLY_OP_BITCAST && poly_dtype_eq(u->dtype, POLY_FLOAT32)) f32_bitcasts++;
    if (u->op == POLY_OP_BITCAST && poly_dtype_eq(u->dtype, POLY_BFLOAT16)) bf16_bitcasts++;
  }
  ASSERT_INT_EQ(raw_exp2, 0);
  ASSERT_INT_EQ(bf16_nodes, 4);
  ASSERT_INT_EQ(bf16_to_f32, 1);
  ASSERT_INT_EQ(f32_to_bf16, 1);
  ASSERT_INT_EQ(f32_bitcasts, 2);
  ASSERT_INT_EQ(bf16_bitcasts, 0);
  ASSERT_INT_EQ(floordiv_nodes, 1);
  ASSERT_INT_EQ(cdiv_nodes, 0);
  ASSERT_INT_EQ(cmod_nodes, 0);
  free(topo);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, shaped_transcendentals_devectorize_before_decomposition) {
  /* Current devectorizer2 turns shaped SIN into scalar lanes before current
   * transcendental decomposition (tinygrad/codegen/__init__.py:148-163,365). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyDType dtypes[] = {POLY_BFLOAT16, POLY_FLOAT64};
  /* v0.15 folds adjacent constants before decomposition. Strong scalar
   * leaves and the PG-DIV-013 f64 reduction determine the C graph here. */
  int expected_nodes[] = {354, 1077};
  uint64_t expected_hashes[] = {UINT64_C(0x50d83fd8169fc8a8), UINT64_C(0xf8215ea3b7ba28a7)};
  for (int d = 0; d < 2; d++) {
    PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
    PolyParamArg arg = {.slot = d, .addrspace = POLY_ADDR_GLOBAL};
    PolyUOp *input = poly_uop1(ctx, POLY_OP_PARAM, dtypes[d], shape, poly_arg_param(&arg));
    PolyUOp *raw = poly_uop1(ctx, POLY_OP_SIN, dtypes[d], input, poly_arg_none());
    PolyUOp *lanes =
        poly_apply_devectorizer2_stage(ctx, raw, (PolyRendererCaps){.max_vec_width = 1});
    ASSERT_NOT_NULL(lanes);
    ASSERT_INT_EQ(lanes->op, POLY_OP_STACK);
    ASSERT_INT_EQ(lanes->n_src, 2);
    PolyPatternMatcher *transcendental = poly_pm_concat(
        poly_symbolic_simple(), poly_get_transcendental_patterns((PolyRendererCaps){0})
    );
    ASSERT_NOT_NULL(transcendental);
    PolyUOp *rewritten = poly_graph_rewrite(ctx, lanes, transcendental);
    poly_pm_destroy(transcendental);
    ASSERT_NOT_NULL(rewritten);
    ASSERT_INT_EQ(rewritten->op, POLY_OP_STACK);
    ASSERT_TRUE(poly_dtype_eq(rewritten->dtype, dtypes[d]));
    ASSERT_INT_EQ(rewritten->n_src, 2);

    int n_topo = 0, raw_sin = 0;
    PolyUOp **topo = poly_uop_toposort_alloc(ctx, rewritten, &n_topo);
    ASSERT_NOT_NULL(topo);
    for (int i = 0; i < n_topo; i++) {
      raw_sin += topo[i]->op == POLY_OP_SIN;
    }
    ASSERT_INT_EQ(raw_sin, 0);
    ASSERT_INT_EQ(n_topo, expected_nodes[d]);
    uint64_t fingerprint = normalized_topology_fingerprint(ctx, topo, n_topo, rewritten);
    if (fingerprint != expected_hashes[d])
      FAIL(
          "dtype=%s topology fingerprint=0x%016" PRIx64 " expected=0x%016" PRIx64, dtypes[d].name,
          fingerprint, expected_hashes[d]
      );
    poly_uop_toposort_free(topo);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, partial_reshape_index_matches_tinygrad_mop) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Pinned schedule/rangeify.py:63-77 collapses
   * PARAM(3).RESHAPE(1,3).INDEX(0) to PARAM(3) because the unindexed output
   * suffix exactly matches the input shape. */
  PolyUOp *like = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 3), (int64_t[]){1, 3}, 2);
  PolyUOp *input = poly_uop_placeholder_like(ctx, like, 1);
  PolyUOp *output = poly_uop_placeholder_like(ctx, poly_uop_buffer_f32(ctx, 1), 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *two = poly_uop_const_int(ctx, 2);
  PolyUOp *partial = poly_uop_index(ctx, input, &zero, 1);
  PolyUOp *value = poly_uop_index(ctx, partial, &two, 1);
  PolyUOp *address = poly_uop_index(ctx, output, &zero, 1);
  PolyUOp *store = poly_uop_store(ctx, address, value);
  PolyUOp *sink = poly_uop_sink(ctx, &store, 1);
  ASSERT_NOT_NULL(sink);

  PolyRewriteOpts opts = {
      .optimize = false,

      .caps = poly_c_renderer_caps(),
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_RESHAPE), 0);

  int n_linear = 0;
  PolyUOp **linear = poly_test_full_rewrite_and_linearize_ex(ctx, sink, opts, &n_linear);
  ASSERT_NOT_NULL(linear);
  char *source = poly_render_c(ctx, linear, n_linear, "partial_reshape_index");
  ASSERT_NOT_NULL(source);
  ASSERT_NOT_NULL(strstr(source, "data1_3+2"));
  PolyProgram *program = poly_compile_c(source, "partial_reshape_index");
  ASSERT_NOT_NULL(program);

  float out = 0.0f;
  float in[3] = {11.0f, 22.0f, 33.0f};
  void *args[2] = {&out, in};
  poly_program_call(program, args, 2);
  ASSERT_FLOAT_EQ(out, 33.0f, 1e-6);

  poly_program_destroy(program);
  free(source);
  free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, c_vector_store_requires_destination_type) {
  /* Pinned CStyleLanguage.render_access types the lvalue from the memory
   * destination. A raw int vector cannot be stored as float bits; CAST is
   * required. Scalar C assignment still permits numeric conversion. */
  bool correct = true;
  for (int lanes = 1; lanes <= 4; lanes *= 4) {
    for (int convert = 0; convert <= 1; convert++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT32, 4, 0, POLY_ADDR_GLOBAL);
      PolyUOp *address = poly_uop3(
          ctx, POLY_OP_SHRINK, POLY_FLOAT32, out, poly_uop_const_int(ctx, 0),
          poly_uop_const_int(ctx, lanes), poly_arg_none()
      );
      PolyUOp *items[4];
      for (int i = 0; i < lanes; i++)
        items[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(11 + i));
      PolyUOp *value = lanes == 1 ? items[0] : poly_uop_stack(ctx, items, lanes);
      if (convert) value = poly_uop_cast(ctx, value, POLY_FLOAT32);
      PolyUOp *store = poly_uop_store(ctx, address, value);
      PolyUOp *sink = poly_uop_sink(ctx, &store, 1);
      int n = 0;
      PolyUOp **linear = poly_uop_toposort(ctx, sink, &n);
      char *source = poly_render_c(ctx, linear, n, "typed_store");
      if (lanes > 1 && !convert) {
        correct &= source == NULL;
      } else {
        correct &= source != NULL;
        if (source) {
          PolyProgram *program = poly_compile_c(source, "typed_store");
          correct &= program != NULL;
          if (program) {
            float result[4] = {0};
            void *args[] = {result};
            poly_program_call(program, args, 1);
            for (int i = 0; i < lanes; i++)
              correct &= result[i] == 11.0f + i;
            poly_program_destroy(program);
          }
        }
      }
      free(source);
      poly_ctx_destroy(ctx);
    }
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, wgsl_narrow_inline_preserves_truncation_parentheses) {
  bool ok = true;
  PolyDType types[] = {POLY_INT8, POLY_UINT8, POLY_INT16, POLY_UINT16};
  const char *suffix[] = {" >> 24u)+", " & 255u)+", " >> 16u)+", " & 65535u)+"};
  for (int k = 0; k < 4; k++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyParamArg arg = {.slot = 1, .addrspace = POLY_ADDR_ALU};
    PolyUOp *x = poly_uop0(ctx, POLY_OP_PARAM, types[k], poly_arg_param(&arg));
    PolyUOp *out = program_param(ctx, POLY_INT32, 1, 0);
    PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
    PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, types[k], poly_arg_int(1));
    PolyUOp *first = poly_uop2(ctx, POLY_OP_ADD, types[k], x, one, poly_arg_none());
    PolyUOp *next = poly_uop2(ctx, POLY_OP_ADD, types[k], first, one, poly_arg_none());
    PolyUOp *wide = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, next, poly_arg_none());
    PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, zero, poly_arg_none());
    PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, wide, poly_arg_none());
    PolyUOp *ops[] = {x, out, zero, one, first, next, wide, idx, store};
    int n = sizeof(ops) / sizeof(*ops);
    char *source = poly_render_wgsl(ctx, ops, n, "nested_narrow");
    ok &= source && strstr(source, suffix[k]);
    int64_t input = k < 2 ? (k == 0 ? 126 : 255) : (k == 2 ? 32766 : 65535);
    int32_t result = 0, expected[] = {-128, 1, -32768, 1};
    void *args[] = {&result, &input};
    ok &= poly_interp_eval(ctx, ops, n, args, 2) == 0 && result == expected[k];
    free(source);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, wgsl_narrow_cast_and_alu_results) {
  /* PG-DIV-008: WGSL's i32/u32 registers must preserve the UOp's 8/16-bit
   * value before a later widening. Pinned PythonProgram truncates here;
   * pinned WGSLRenderer currently does not. */
  PolyDType types[] = {POLY_INT8, POLY_UINT8, POLY_INT16, POLY_UINT16};
  for (int i = 0; i < 4; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *weak = poly_uop_const_int(ctx, 65537);
    PolyUOp *strong = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, weak, poly_arg_none());
    PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, types[i], strong, poly_arg_none());
    PolyUOp *literal = poly_uop1(ctx, POLY_OP_CAST, types[i], weak, poly_arg_none());
    PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, types[i], cast, literal, poly_arg_none());
    PolyUOp *wide = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, add, poly_arg_none());
    PolyUOp *ops[] = {weak, strong, cast, literal, add, wide};
    char *src = poly_render_wgsl(ctx, ops, 6, "narrow_results");
    ASSERT_NOT_NULL(src);
    const char *suffix = i == 0   ? " << 24u) >> 24u)"
                         : i == 1 ? " & 255u)"
                         : i == 2 ? " << 16u) >> 16u)"
                                  : " & 65535u)";
    int count = 0;
    for (const char *p = src; (p = strstr(p, suffix)); p += strlen(suffix))
      count++;
    /* Normal cast, inlined weak cast, and ALU result each normalize. */
    free(src);
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(count, 3);
  }
  PASS();
}

static bool custom_intrinsics_format_and_reject_invalid_fields(char *(*render
)(PolyCtx *, PolyUOp **, int, const char *)) {
  bool correct = true;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_const_int(ctx, 4), *b = poly_uop_const_int(ctx, 9);
  const char *formats[] = {"({1}+{0}+{1})", "({}+{})", "/* {{literal}} */ ({0})"};
  const char *expected[] = {"(9+4+9)", "(4+9)", "/* {literal} */ (4)"};
  for (int mode = 0; mode < 2; mode++) {
    for (int i = 0; i < 3; i++) {
      PolyUOp *u = poly_uop2(
          ctx, mode ? POLY_OP_CUSTOMI : POLY_OP_CUSTOM, POLY_INT32, a, b, poly_arg_str(formats[i])
      );
      PolyUOp *out = poly_test_program_param(ctx, POLY_INT32, 1, 0);
      PolyUOp *zero = poly_uop_const_int(ctx, 0);
      PolyUOp *store = poly_uop_store(ctx, poly_uop_index(ctx, out, &zero, 1), u);
      int count = 0;
      PolyUOp **linear = poly_uop_toposort(ctx, store, &count);
      char *source = render(ctx, linear, count, "custom_format");
      correct &= source && strstr(source, expected[i]);
      if (!mode) correct &= source && strstr(source, "alu0 = ");
      free(source);
    }
  }
  const char *invalid[] = {"{", "}", "{2}", "{99999999999999999999}", "{name}", "{}{1}"};
  for (int i = 0; i < 6; i++) {
    PolyUOp *u = poly_uop2(ctx, POLY_OP_CUSTOMI, POLY_INT32, a, b, poly_arg_str(invalid[i]));
    PolyUOp *linear[] = {a, b, u};
    char *source = render(ctx, linear, 3, "invalid_custom");
    correct &= source == NULL;
    free(source);
  }
  for (int mode = 0; mode < 2; mode++) {
    PolyUOp *u = poly_uop0(
        ctx, mode ? POLY_OP_CUSTOMI : POLY_OP_CUSTOM, POLY_VOID, poly_arg_str("/* custom_void */")
    );
    char *source = render(ctx, &u, 1, "custom_void_test");
    correct &= source && ((strstr(source, "/* custom_void */") != NULL) == !mode);
    free(source);
  }
  poly_ctx_destroy(ctx);
  return correct;
}

TEST(codegen, c_custom_intrinsics_format_and_reject_invalid_fields) {
  ASSERT_TRUE(custom_intrinsics_format_and_reject_invalid_fields(poly_render_c));
  PASS();
}

#ifdef POLY_HAS_HIP
static char *render_hip_custom_test(PolyCtx *ctx, PolyUOp **uops, int n, const char *name) {
  return poly_render_hip(ctx, uops, n, name, 1, NULL);
}

TEST(codegen, hip_custom_intrinsics_format_and_reject_invalid_fields) {
  ASSERT_TRUE(custom_intrinsics_format_and_reject_invalid_fields(render_hip_custom_test));
  PASS();
}
#endif

TEST(codegen, wgsl_float_literals_stay_in_range) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_uop_const(ctx, poly_arg_int(1), POLY_WEAKINT);
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *out = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&arg));
  PolyUOp *index = poly_uop_const(ctx, poly_arg_int(0), POLY_INT32);
  PolyUOp *address = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, index, poly_arg_none());
  const float values[] = {FLT_MAX, -FLT_MAX, FLT_MIN, .1f, -0.0f};
  for (int i = 0; i < 5; i++) {
    PolyUOp *value = poly_uop_const(ctx, poly_arg_float(values[i]), POLY_FLOAT32);
    PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, address, value, poly_arg_none());
    int n = 0;
    PolyUOp **uops = poly_uop_toposort(ctx, store, &n);
    char *src = poly_render_wgsl(ctx, uops, n, "literal_range");
    ASSERT_NOT_NULL(src);
    char *literal = strstr(src, "data0_1[0] = ");
    ASSERT_NOT_NULL(literal);
    if (values[i] == 0 && signbit(values[i])) {
      ASSERT_NOT_NULL(strstr(literal, "= neg_zero();"));
      ASSERT_NOT_NULL(strstr(src, "let bits = 0x80000000u; return bitcast<f32>(bits);"));
    } else {
      ASSERT_TRUE(strstr(src, "neg_zero()") == NULL);
      double parsed = strtod(literal + strlen("data0_1[0] = "), NULL);
      ASSERT_TRUE(parsed == (double)values[i]);
      ASSERT_TRUE(!!signbit(parsed) == !!signbit(values[i]));
    }
    free(src);
  }
  poly_ctx_destroy(ctx);
}

TEST(codegen, renderers_inline_current_casted_literals) {
  /* Current tinygrad renderer/cstyle.py:26-47,238-241 renders
   * CAST(strong, CONST(weak/bool)) as the destination-typed literal itself.
   * pm_cast_const leaves this topology for every renderer. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(32));
  PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *out = poly_uop1(ctx, POLY_OP_PARAM, POLY_INT32, shape, poly_arg_param(&arg));
  PolyUOp *weak_index = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(20));
  PolyUOp *index = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, weak_index, poly_arg_none());
  PolyUOp *address = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, index, poly_arg_none());
  PolyUOp *weak_value = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(7));
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, weak_value, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, address, value, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());
  int n = 0;
  PolyUOp **uops = poly_uop_toposort(ctx, sink, &n);
  ASSERT_NOT_NULL(uops);

  char *c = poly_render_c(ctx, uops, n, "casted_const");
  ASSERT_NOT_NULL(c);
  ASSERT_NOT_NULL(strstr(c, "data0_32+20"));
  ASSERT_NOT_NULL(strstr(c, " = 7;"));
  ASSERT_TRUE(strstr(c, "cast0") == NULL);
  free(c);

  char *wgsl = poly_render_wgsl(ctx, uops, n, "casted_const");
  ASSERT_NOT_NULL(wgsl);
  ASSERT_NOT_NULL(strstr(wgsl, "data0_32[20] = 7;"));
  ASSERT_TRUE(strstr(wgsl, "var cast") == NULL);
  free(wgsl);

#ifdef POLY_HAS_CUDA
  char *cuda = poly_render_cuda(ctx, uops, n, "casted_const", 1);
  ASSERT_NOT_NULL(cuda);
  ASSERT_NOT_NULL(strstr(cuda, "data0_32+20"));
  ASSERT_NOT_NULL(strstr(cuda, " = 7;"));
  ASSERT_TRUE(strstr(cuda, "cast0") == NULL);
  free(cuda);
#endif

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, partial_reshape_index_maps_nonzero_input_prefix) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Pinned schedule/rangeify.py:68-77 maps
   * (2,3,4)->(6,4)->INDEX(5) to source.INDEX(1,2), retaining shape (4). */
  PolyUOp *like = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 24), (int64_t[]){2, 3, 4}, 3);
  PolyUOp *input = poly_uop_placeholder_like(ctx, like, 1);
  PolyUOp *output = poly_uop_placeholder_like(ctx, poly_uop_buffer_f32(ctx, 1), 0);
  PolyUOp *reshape = poly_uop_reshape(ctx, input, (int64_t[]){6, 4}, 2);
  PolyUOp *five = poly_uop_const_int(ctx, 5);
  PolyUOp *partial = poly_uop_index(ctx, reshape, &five, 1);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *value = poly_uop_index(ctx, partial, &zero, 1);
  PolyUOp *address = poly_uop_index(ctx, output, &zero, 1);
  PolyUOp *store = poly_uop_store(ctx, address, value);
  PolyUOp *sink = poly_uop_sink(ctx, &store, 1);
  ASSERT_NOT_NULL(sink);

  PolyRewriteOpts opts = {
      .optimize = false,

      .caps = poly_c_renderer_caps(),
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  /* Current full_rewrite_to_sink always runs devectorizer2. Its
   * mop_cleanup+pm_mops composition turns partial (1,2), then scalar (0),
   * into flat PARAM index 20. */
  ASSERT_FALSE(poly_uop_reachable(ctx, rewritten, reshape));
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_RESHAPE), 0);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_INDEX), 2);
  PolyUOp *read_load = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op != POLY_OP_LOAD) continue;
    ASSERT_TRUE(read_load == NULL);
    read_load = topo[i];
  }
  ASSERT_NOT_NULL(read_load);
  ASSERT_INT_EQ(read_load->n_src, 1);
  PolyUOp *read_index = read_load->src[0];
  ASSERT_NOT_NULL(read_index);
  ASSERT_INT_EQ(read_index->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(read_index->n_src, 2);
  ASSERT_INT_EQ(read_index->src[0]->op, POLY_OP_PARAM);
  ASSERT_INT_EQ(read_index->src[0]->arg.kind, POLY_ARG_PARAM);
  ASSERT_NOT_NULL(read_index->src[0]->arg.param);
  ASSERT_INT_EQ(read_index->src[0]->arg.param->slot, 1);
  ASSERT_INT_EQ(read_index->src[1]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(read_index->src[1]->dtype, POLY_INT32));
  ASSERT_INT_EQ(read_index->src[1]->n_src, 1);
  ASSERT_INT_EQ(read_index->src[1]->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(read_index->src[1]->src[0]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(read_index->src[1]->src[0]->arg.i, 20);

  int n_linear = 0;
  PolyUOp **linear = poly_test_full_rewrite_and_linearize_ex(ctx, sink, opts, &n_linear);
  ASSERT_NOT_NULL(linear);
  char *source = poly_render_c(ctx, linear, n_linear, "partial_reshape_index_prefix");
  ASSERT_NOT_NULL(source);
  ASSERT_NOT_NULL(strstr(source, "data1_24+20"));
  PolyProgram *program = poly_compile_c(source, "partial_reshape_index_prefix");
  ASSERT_NOT_NULL(program);

  float out = 0.0f;
  float in[24];
  for (int i = 0; i < 24; i++)
    in[i] = (float)(100 + i);
  void *args[2] = {&out, in};
  poly_program_call(program, args, 2);
  ASSERT_FLOAT_EQ(out, 120.0f, 1e-6);

  poly_program_destroy(program);
  free(source);
  free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, validates_index_coordinates_before_pointer_concat) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Pinned tinygrad/uop/spec.py:73-77 rejects a direct bool INDEX coordinate
   * before codegen preprocess, while integer WHERE(valid, idx, Invalid)
   * remains a valid coordinate for pm_syntactic_sugar. */
  PolyUOp *input = program_param(ctx, POLY_FLOAT32, 16, 0);
  PolyUOp *output = program_param(ctx, POLY_FLOAT32, 16, 1);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *two = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *gate = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, zero, one, poly_arg_none());
  ASSERT_NOT_NULL(gate);

  PolyUOp *bad_inner_indices[] = {zero, gate};
  PolyUOp *bad_inner = poly_uop_index(ctx, input, bad_inner_indices, 2);
  ASSERT_NOT_NULL(bad_inner); /* Construction matches pinned UOp.index. */
  PolyUOp *bad_outer = poly_uop_index(ctx, bad_inner, &one, 1);
  PolyUOp *bad_value = poly_uop_load(ctx, bad_outer);
  PolyUOp *out_index = poly_uop_index(ctx, output, &zero, 1);
  PolyUOp *bad_store = poly_uop_store(ctx, out_index, bad_value);
  PolyUOp *bad_sink = poly_uop_sink(ctx, &bad_store, 1);
  ASSERT_NOT_NULL(bad_sink);
  ASSERT_FALSE(poly_type_verify_tensor(ctx, bad_sink));

  PolyRewriteOpts opts = {
      .optimize = false,

      .caps = poly_c_renderer_caps(),
  };
  ASSERT_TRUE(poly_full_rewrite_to_sink_ex(ctx, bad_sink, opts) == NULL);

  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *valid_coord =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, gate, two, invalid, poly_arg_none());
  PolyUOp *good_index = poly_uop_index(ctx, input, &valid_coord, 1);
  PolyUOp *good_value = poly_uop_load(ctx, good_index);
  PolyUOp *good_store = poly_uop_store(ctx, out_index, good_value);
  PolyUOp *good_sink = poly_uop_sink(ctx, &good_store, 1);
  ASSERT_TRUE(poly_type_verify_tensor(ctx, good_sink));
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, good_sink, opts);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *read_index = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_LOAD && topo[i]->n_src >= 1 && topo[i]->src[0]->op == POLY_OP_INDEX)
      read_index = topo[i]->src[0];
    if (topo[i]->op != POLY_OP_INDEX) continue;
    for (int j = 1; j < topo[i]->n_src; j++)
      ASSERT_TRUE(poly_dtype_is_int(topo[i]->src[j]->dtype));
  }
  /* Current coalescing accepts the flat gated INDEX. Nested INDEX is valid
   * tensor IR but not a supported input to full_rewrite_to_sink. */
  ASSERT_NOT_NULL(read_index);
  ASSERT_INT_EQ(read_index->n_src, 2);
  ASSERT_INT_EQ(read_index->src[0]->op, POLY_OP_PARAM);
  ASSERT_INT_EQ(read_index->src[0]->arg.kind, POLY_ARG_PARAM);
  ASSERT_NOT_NULL(read_index->src[0]->arg.param);
  ASSERT_INT_EQ(read_index->src[0]->arg.param->slot, 0);
  ASSERT_INT_EQ(read_index->src[1]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(read_index->src[1]->dtype, POLY_INT32));
  ASSERT_INT_EQ(read_index->src[1]->n_src, 1);
  ASSERT_INT_EQ(read_index->src[1]->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(read_index->src[1]->src[0]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(read_index->src[1]->src[0]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(read_index->src[1]->src[0]->arg.i, 2);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, program_spec_rejects_movement_ops_like_tinygrad) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyParamArg arg = {
      .slot = 0,
      .dtype = POLY_FLOAT32,
      .addrspace = POLY_ADDR_GLOBAL,
  };
  PolyUOp *extent = poly_uop_const_int(ctx, 4);
  PolyUOp *param = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, extent, poly_arg_param(&arg));
  PolyUOp *valid = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, param, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_program(ctx, valid));

  PolyUOp *permute = poly_uop2(
      ctx, POLY_OP_PERMUTE, POLY_FLOAT32, param,
      poly_uop_static_shape_arg(ctx, (int64_t[]){1, 0}, 2), poly_arg_none()
  );
  ASSERT_NOT_NULL(permute);
  PolyUOp *invalid = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, permute, poly_arg_none());
  ASSERT_FALSE(poly_type_verify_program(ctx, invalid));

  PolyParamArg count_arg = {
      .slot = 1,
      .dtype = POLY_UINT32,
      .addrspace = POLY_ADDR_GLOBAL,
  };
  PolyParamArg x_arg = {
      .slot = 0,
      .dtype = POLY_INT32,
      .addrspace = POLY_ADDR_GLOBAL,
  };
  PolyUOp *x = poly_uop1(ctx, POLY_OP_PARAM, POLY_INT32, extent, poly_arg_param(&x_arg));
  PolyUOp *count = poly_uop1(ctx, POLY_OP_PARAM, POLY_UINT32, extent, poly_arg_param(&count_arg));
  PolyUOp *shift = poly_uop2(ctx, POLY_OP_SHL, POLY_INT32, x, count, poly_arg_none());
  PolyUOp *shift_sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, shift, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_program(ctx, shift_sink));

  PolyInt large = {0};
  ASSERT_TRUE(poly_int_from_decimal(&large, "8589934593"));
  PolyUOp *weak_bigint = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_int_as_arg(&large));
  poly_int_free(&large);
  PolyUOp *weak_bigint_sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, weak_bigint, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_program(ctx, weak_bigint_sink));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, tensor_spec_accepts_movement_and_rejects_program_if) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *param = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *reshape = poly_uop_reshape(ctx, param, (int64_t[]){2, 2}, 2);
  PolyUOp *permute = poly_uop_permute(ctx, reshape, (int64_t[]){1, 0}, 2);
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, permute)));

  PolyUOp *gate = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, zero, poly_arg_none());
  PolyUOp *if_uop = poly_uop2(ctx, POLY_OP_IF, POLY_VOID, gate, index, poly_arg_none());
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, if_uop)));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, shared_spec_matches_august_matrix) {
  /* tinygrad@2026-08-22/a9069c177a9d uop/spec.py:50-131. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *param = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *zero_f = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0));
  PolyUOp *one_f = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0));
  PolyUOp *zero_i = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *one_i = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyUOp *false_b = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(false));
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, zero_i, poly_arg_none());

  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, zero_f, one_f, poly_arg_none());
  PolyUOp *after_add = poly_uop1(ctx, POLY_OP_AFTER, POLY_FLOAT32, add, poly_arg_none());
  /* Current upstream admits AFTER on scalar values, including constants. */
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, after_add)));
  PolyUOp *after_index = poly_uop1(ctx, POLY_OP_AFTER, POLY_FLOAT32, index, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, after_index)));

  PolyUOp *barrier_void = poly_uop0(ctx, POLY_OP_BARRIER, POLY_VOID, poly_arg_none());
  PolyUOp *barrier_int = poly_uop0(ctx, POLY_OP_BARRIER, POLY_INT32, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, barrier_void)));
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, barrier_int)));

  PolyUOp *load_match =
      poly_uop3(ctx, POLY_OP_LOAD, POLY_FLOAT32, index, zero_f, false_b, poly_arg_none());
  PolyUOp *load_mismatch =
      poly_uop3(ctx, POLY_OP_LOAD, POLY_FLOAT32, index, zero_i, false_b, poly_arg_none());
  PolyUOp *load_nonbool_gate =
      poly_uop3(ctx, POLY_OP_LOAD, POLY_FLOAT32, index, zero_f, zero_i, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, load_match)));
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, load_mismatch)));
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, load_nonbool_gate)));

  ASSERT_TRUE(poly_type_verify_program(ctx, poly_uop_load(ctx, index)));
  ASSERT_TRUE(poly_type_verify_program(ctx, load_match));
  ASSERT_FALSE(poly_type_verify_program(
      ctx, poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT16, index, poly_arg_none())
  ));
  ASSERT_FALSE(poly_type_verify_program(
      ctx, poly_uop3(ctx, POLY_OP_LOAD, POLY_INT32, index, zero_i, false_b, poly_arg_none())
  ));

  PolyUOp *tensor_store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, param, zero_f, poly_arg_none());
  PolyUOp *nonvoid_store =
      poly_uop2(ctx, POLY_OP_STORE, POLY_FLOAT32, param, zero_f, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, tensor_store)));
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, nonvoid_store)));

  PolyUOp *cdiv_int = poly_uop2(ctx, POLY_OP_CDIV, POLY_INT32, zero_i, one_i, poly_arg_none());
  PolyUOp *cdiv_float = poly_uop2(ctx, POLY_OP_CDIV, POLY_FLOAT32, zero_f, one_f, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, cdiv_int)));
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, cdiv_float)));

  PolyUOp *noop = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *loop = poly_uop1(ctx, POLY_OP_RANGE, POLY_VOID, noop, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *end_srcs[] = {zero_f, loop, false_b};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_srcs, 3, poly_arg_none());
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, end)));
  PolyUOp *extra_end_srcs[] = {zero_f, loop, loop, false_b};
  PolyUOp *extra_end = poly_uop(ctx, POLY_OP_END, POLY_VOID, extra_end_srcs, 4, poly_arg_none());
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, extra_end)));

  PolyUOp *call_body = poly_uop_sink1(ctx, zero_f);
  PolyUOp *nonvoid_call = poly_uop1(ctx, POLY_OP_CALL, POLY_FLOAT32, call_body, poly_arg_none());
  ASSERT_FALSE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, nonvoid_call)));

  const char *devices[] = {"CPU", "CPU"};
  PolyParamArg multi_arg = {
      .slot = 1,
      .dtype = POLY_FLOAT32,
      .addrspace = POLY_ADDR_GLOBAL,
      .devices = devices,
      .n_devices = 2,
      .device_is_tuple = true,
  };
  PolyUOp *extent = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *multi = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, extent, poly_arg_param(&multi_arg));
  PolyUOp *unshard_srcs[] = {multi, extent};
  PolyUOp *unshard = poly_uop(
      ctx, POLY_OP_UNSHARD, POLY_FLOAT32, unshard_srcs, 2, poly_arg_int_tuple((int64_t[]){-1}, 1)
  );
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, unshard)));
  PolyUOp *mselect = poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, multi, poly_arg_int(-1));
  ASSERT_TRUE(poly_type_verify_tensor(ctx, poly_uop_sink1(ctx, mselect)));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_wgsl_unary) {
  /* b[i] = -a[i] for i in 0..5 */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_FLOAT32, 6, 0);
  PolyUOp *p1 = program_param(ctx, POLY_FLOAT32, 6, 1);

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(6));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));

  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, range, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());

  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *neg = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx1, neg, poly_arg_none());

  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  char *src = poly_render_wgsl(ctx, lin, n, "vecneg");

  /* only 2 bindings */
  ASSERT_NOT_NULL(strstr(src, "data0_6: array<f32>"));
  ASSERT_NOT_NULL(strstr(src, "data1_6: array<f32>"));
  ASSERT_NOT_NULL(strstr(src, "fn vecneg("));
  /* NEG renders as (-val) */
  ASSERT_NOT_NULL(strstr(src, "(-val0)"));

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_wgsl_where) {
  /* c[i] = cond ? a[i] : b[i], where cond = (a[i] < 5.0) */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *p1 = program_param(ctx, POLY_FLOAT32, 4, 1);
  PolyUOp *p2 = program_param(ctx, POLY_FLOAT32, 4, 2);

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(4));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));

  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, range, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());
  PolyUOp *idx2 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p2, range, poly_arg_none());

  PolyUOp *load0 = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *load1 = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx1, poly_arg_none());

  PolyUOp *five = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(5.0));
  PolyUOp *cond = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, load0, five, poly_arg_none());

  PolyUOp *where_src[3] = {cond, load0, load1};
  PolyUOp *where = poly_uop(ctx, POLY_OP_WHERE, POLY_FLOAT32, where_src, 3, poly_arg_none());

  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx2, where, poly_arg_none());

  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  char *src = poly_render_wgsl(ctx, lin, n, "vecwhere");

  /* WHERE maps to select(false_val, true_val, cond) */
  ASSERT_NOT_NULL(strstr(src, "select("));

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, wgsl_unsigned_negative_constant_wraps_before_rendering) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p = program_param(ctx, POLY_UINT32, 1, 0);
  PolyUOp *index =
      poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT32, p, poly_uop_const_int(ctx, 0), poly_arg_none());
  PolyUOp *constant =
      poly_uop0(ctx, POLY_OP_CONST, POLY_UINT32, poly_arg_int(-INT64_C(2147483649)));
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, constant, poly_arg_none());
  PolyUOp *ops[] = {p, index->src[1], index, constant, store};
  char *source = poly_render_wgsl(ctx, ops, 5, "uint_constant");
  bool correct = source && strstr(source, "2147483647u") && !strstr(source, "-2147483649");
  free(source);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, signed_safe_arithmetic_keeps_pinned_index_graph) {
  const PolyDType types[] = {POLY_INT8, POLY_INT16, POLY_INT32, POLY_INT64};
  const PolyOps ops[] = {POLY_OP_ADD, POLY_OP_SUB, POLY_OP_MUL, POLY_OP_SHL};
  PolyPatternMatcher *matchers[] = {
      poly_clang_renderer_extra_matcher(), poly_cuda_renderer_extra_matcher(),
      poly_hip_renderer_extra_matcher()};
  bool unchanged = true;
  for (int t = 0; t < 4; t++)
    for (int lanes = 1; lanes <= 4; lanes *= 4) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *x =
          poly_uop_variable(ctx, "safe_index", poly_arg_int(0), poly_arg_int(7), types[t], 1, true);
      PolyUOp *two = poly_uop_const(ctx, poly_arg_int(2), types[t]);
      if (lanes > 1) {
        PolyUOp *values[] = {x, x, x, x}, *constants[] = {two, two, two, two};
        x = poly_uop_stack(ctx, values, 4);
        two = poly_uop_stack(ctx, constants, 4);
      }
      for (int o = 0; o < 4; o++) {
        PolyUOp *value = poly_uop2(ctx, ops[o], types[t], x, two, poly_arg_none());
        for (int m = 0; m < 3; m++)
          unchanged &= poly_graph_rewrite(ctx, value, matchers[m]) == value;
      }
      poly_ctx_destroy(ctx);
    }
  ASSERT_TRUE(unchanged);
  PASS();
}

TEST(codegen, signed_shift_and_mulacc_require_defined_intermediates) {
  PolyPatternMatcher *matchers[] = {
      poly_clang_renderer_extra_matcher(), poly_cuda_renderer_extra_matcher(),
      poly_hip_renderer_extra_matcher()};
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *negative = poly_uop_variable(
      ctx, "negative_index", poly_arg_int(-8), poly_arg_int(-1), POLY_INT32, 1, true
  );
  PolyUOp *zero =
      poly_uop_variable(ctx, "zero_index", poly_arg_int(0), poly_arg_int(0), POLY_INT32, 1, true);
  PolyUOp *one = poly_uop_const(ctx, poly_arg_int(1), POLY_INT32);
  PolyUOp *large = poly_uop_variable(
      ctx, "large_index", poly_arg_int(1 << 30), poly_arg_int(1 << 30), POLY_INT32, 1, true
  );
  PolyUOp *values[] = {
      poly_uop2(ctx, POLY_OP_SHL, POLY_INT32, negative, one, poly_arg_none()),
      poly_uop2(
          ctx, POLY_OP_SHL, POLY_INT32, zero, poly_uop_const(ctx, poly_arg_int(32), POLY_INT32),
          poly_arg_none()
      ),
      poly_uop2(ctx, POLY_OP_SHL, POLY_INT32, large, one, poly_arg_none()),
      poly_uop3(
          ctx, POLY_OP_MULACC, POLY_INT32, large, poly_uop_const(ctx, poly_arg_int(2), POLY_INT32),
          poly_uop_const(ctx, poly_arg_int(-(1 << 30)), POLY_INT32), poly_arg_none()
      )};
  bool wrapped = true;
  for (int i = 0; i < 4; i++)
    for (int m = 0; m < 3; m++) {
      PolyUOp *out = poly_graph_rewrite(ctx, values[i], matchers[m]);
      wrapped &= out && out->op == POLY_OP_CAST && poly_dtype_eq(out->dtype, POLY_INT32) &&
                 poly_dtype_eq(out->src[0]->dtype, POLY_UINT32);
    }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(wrapped);
  PASS();
}

TEST(codegen, signed_raw_constants_cannot_prove_safe_arithmetic) {
  PolyPatternMatcher *matchers[] = {
      poly_clang_renderer_extra_matcher(), poly_cuda_renderer_extra_matcher(),
      poly_hip_renderer_extra_matcher()};
  const PolyDType types[] = {POLY_INT8, POLY_INT32};
  bool wrapped = true;
  for (int t = 0; t < 2; t++) {
    PolyCtx *ctx = poly_ctx_new();
    int64_t limit = INT64_C(1) << (types[t].bitsize - 1);
    PolyUOp *raw = poly_uop_const(ctx, poly_arg_int(limit), types[t]);
    PolyUOp *negative = poly_uop_variable(
        ctx, "negative_limit", poly_arg_int(-limit), poly_arg_int(-limit), types[t], 1, true
    );
    /* Mathematical cancellation would fit, but raw is not representable in
     * its own dtype. Its eventual typed value is the negative minimum. */
    PolyUOp *sum = poly_uop2(ctx, POLY_OP_ADD, types[t], raw, negative, poly_arg_none());
    for (int m = 0; m < 3; m++) {
      PolyUOp *out = poly_graph_rewrite(ctx, sum, matchers[m]);
      wrapped &= out && out->op == POLY_OP_CAST && poly_dtype_eq(out->src[0]->dtype, POLY_UINT32);
    }
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(wrapped);
  PASS();
}

TEST(codegen, signed_raw_descendant_cannot_hide_overflow) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *output = program_param(ctx, POLY_INT32, 1, 0);
  PolyUOp *x = poly_uop_variable(
      ctx, "raw_descendant_x", poly_arg_int(INT32_MAX), poly_arg_int(INT32_MAX), POLY_INT32, 1, true
  );
  PolyParamArg pa = *x->arg.param;
  pa.slot = 1;
  x = poly_uop(ctx, x->op, x->dtype, x->src, x->n_src, poly_arg_param(&pa));
  PolyUOp *raw = poly_uop_const(ctx, poly_arg_int(128), POLY_INT8);
  PolyUOp *test = poly_uop2(
      ctx, POLY_OP_CMPLT, POLY_BOOL, raw, poly_uop_const(ctx, poly_arg_int(0), POLY_INT8),
      poly_arg_none()
  );
  PolyUOp *sum = poly_uop2(
      ctx, POLY_OP_ADD, POLY_INT32, x, poly_uop_cast(ctx, test, POLY_INT32), poly_arg_none()
  );
  /* The raw int8 leaf becomes -128 when rendered, so test is true. Its
   * mathematical bound incorrectly says false; root children alone look safe. */
  PolyPatternMatcher *matchers[] = {
      poly_clang_renderer_extra_matcher(), poly_cuda_renderer_extra_matcher(),
      poly_hip_renderer_extra_matcher()};
  bool correct = true;
  for (int m = 0; m < 3; m++) {
    PolyUOp *out = poly_graph_rewrite(ctx, sum, matchers[m]);
    correct &= out && out->op == POLY_OP_CAST && poly_dtype_eq(out->src[0]->dtype, POLY_UINT32);
  }
  PolyUOp *negative = poly_uop2(
      ctx, POLY_OP_CMPLT, POLY_BOOL, sum, poly_uop_const(ctx, poly_arg_int(0), POLY_INT32),
      poly_arg_none()
  );
  PolyUOp *index = poly_uop_const_int(ctx, 0);
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop_store(
               ctx, poly_uop_index(ctx, output, &index, 1), poly_uop_cast(ctx, negative, POLY_INT32)
           )
  );
  sink = poly_graph_rewrite(ctx, sink, poly_clang_renderer_extra_matcher());
  int n = 0;
  PolyUOp **linear = poly_do_linearize(ctx, sink, &n);
  char *source = linear ? poly_render_c(ctx, linear, n, "raw_descendant") : NULL;
  PolyProgram *program = source ? poly_compile_c(source, "raw_descendant") : NULL;
  int32_t value = 99;
  int64_t input = INT32_MAX;
  if (program) {
    void *args[] = {&value, &input};
    poly_program_call(program, args, 2);
  }
  correct &= program && value == 1;
  if (program) poly_program_destroy(program);
  free(source);
  free(linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, signed_wrapping_alu_matches_scalar_and_vector_consumers) {
  const PolyDType types[] = {POLY_INT8, POLY_INT16, POLY_INT32, POLY_INT64};
  const PolyOps ops[] = {POLY_OP_ADD, POLY_OP_SUB, POLY_OP_MUL,
                         POLY_OP_NEG, POLY_OP_SHL, POLY_OP_MULACC};
  PolyPatternMatcher *matchers[] = {
      poly_clang_renderer_extra_matcher(), poly_cuda_renderer_extra_matcher(),
      poly_hip_renderer_extra_matcher()};
  bool correct = true;
  for (int t = 0; t < 4; t++)
    for (int lanes = 1; lanes <= 4; lanes *= 4)
      for (int o = 0; o < 6; o++) {
        PolyCtx *ctx = poly_ctx_new();
        PolyUOp *out = program_param(ctx, POLY_INT64, lanes, 0);
        PolyUOp *input = program_param(ctx, types[t], lanes, 1);
        PolyUOp *zero = poly_uop_const_int(ctx, 0);
        PolyUOp *count = poly_uop_const_int(ctx, lanes);
        PolyUOp *address =
            poly_uop3(ctx, POLY_OP_SHRINK, types[t], input, zero, count, poly_arg_none());
        PolyUOp *load = poly_uop_load(ctx, address);
        int64_t multiplier = ops[o] == POLY_OP_SHL                               ? 1
                             : ops[o] == POLY_OP_MUL || ops[o] == POLY_OP_MULACC ? 2
                                                                                 : 10;
        PolyUOp *rhs[4], *addend[4];
        for (int j = 0; j < lanes; j++) {
          rhs[j] = poly_uop_const(ctx, poly_arg_int(multiplier), types[t]);
          addend[j] = poly_uop_const(ctx, poly_arg_int(10), types[t]);
        }
        PolyUOp *sources[] = {
            load, lanes == 1 ? rhs[0] : poly_uop_stack(ctx, rhs, lanes),
            lanes == 1 ? addend[0] : poly_uop_stack(ctx, addend, lanes)};
        int arity = ops[o] == POLY_OP_NEG ? 1 : ops[o] == POLY_OP_MULACC ? 3 : 2;
        PolyUOp *value = poly_uop(ctx, ops[o], types[t], sources, arity, poly_arg_none());
        PolyUOp *rewritten = NULL;
        for (int m = 0; m < 3; m++) {
          PolyUOp *r = poly_graph_rewrite(ctx, value, matchers[m]);
          correct &= r && r->op == POLY_OP_CAST && poly_dtype_eq(r->dtype, types[t]) &&
                     r->src[0]->op == ops[o] &&
                     poly_dtype_eq(r->src[0]->dtype, t == 3 ? POLY_UINT64 : POLY_UINT32) &&
                     poly_uop_max_numel(ctx, r) == lanes;
          if (m == 0) rewritten = r;
        }
        PolyUOp *dest =
            poly_uop3(ctx, POLY_OP_SHRINK, POLY_INT64, out, zero, count, poly_arg_none());
        PolyUOp *sink = poly_uop_sink1(
            ctx, poly_uop_store(ctx, dest, poly_uop_cast(ctx, rewritten, POLY_INT64))
        );
        int n = 0;
        PolyUOp **linear = poly_uop_toposort(ctx, sink, &n);
        char *source = poly_render_c(ctx, linear, n, "signed_wrap");
        PolyProgram *program = source ? poly_compile_c(source, "signed_wrap") : NULL;
        correct &= program != NULL;
        if (program) {
          unsigned char data[32] = {0};
          int64_t result[4] = {0};
          int bits = types[t].bitsize, size = bits / 8;
          uint64_t sign = UINT64_C(1) << (bits - 1),
                   mask = t == 3 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
          uint64_t values[] = {sign - 8, sign, sign - 1, sign + 1};
          for (int j = 0; j < lanes; j++) {
            if (size == 1) {
              uint8_t v = (uint8_t)values[j];
              memcpy(data + j * size, &v, size);
            } else if (size == 2) {
              uint16_t v = (uint16_t)values[j];
              memcpy(data + j * size, &v, size);
            } else if (size == 4) {
              uint32_t v = (uint32_t)values[j];
              memcpy(data + j * size, &v, size);
            } else
              memcpy(data + j * size, &values[j], size);
          }
          void *args[] = {result, data};
          poly_program_call(program, args, 2);
          for (int j = 0; j < lanes; j++) {
            uint64_t a = values[j], b = (uint64_t)multiplier;
            uint64_t expected = ops[o] == POLY_OP_ADD   ? a + b
                                : ops[o] == POLY_OP_SUB ? a - b
                                : ops[o] == POLY_OP_MUL ? a * b
                                : ops[o] == POLY_OP_NEG ? -a
                                : ops[o] == POLY_OP_SHL ? a << b
                                                        : a * b + 10;
            expected &= mask;
            if (expected & sign) expected |= ~mask;
            int64_t signed_expected;
            memcpy(&signed_expected, &expected, sizeof(signed_expected));
            correct &= result[j] == signed_expected;
          }
          poly_program_destroy(program);
        }
        free(source);
        poly_ctx_destroy(ctx);
      }
  ASSERT_TRUE(correct);
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST(codegen, cuda_division_guard_is_local_to_each_lane) {
  const PolyDType types[] = {POLY_INT8,  POLY_UINT8,  POLY_INT16, POLY_UINT16,
                             POLY_INT32, POLY_UINT32, POLY_INT64, POLY_UINT64};
  bool correct = true;
  for (int t = 0; t < 8; t++)
    for (int lanes = 1; lanes <= 4; lanes *= 4)
      for (int safe = 0; safe <= 1; safe++) {
        /* Raw CUDA vectors use native int4/uint4 here; other arithmetic
         * widths reach this renderer through the normal scalarization. */
        if (lanes > 1 && t != 4 && t != 5) continue;
        PolyCtx *ctx = poly_ctx_new();
        PolyUOp *out = program_param(ctx, types[t], lanes, 0);
        PolyUOp *a = program_param(ctx, types[t], lanes, 1);
        PolyUOp *b = program_param(ctx, types[t], lanes, 2);
        PolyUOp *zero = poly_uop_const_int(ctx, 0), *count = poly_uop_const_int(ctx, lanes);
        PolyUOp *lhs = poly_uop_load(
            ctx, poly_uop3(ctx, POLY_OP_SHRINK, types[t], a, zero, count, poly_arg_none())
        );
        PolyUOp *rhs = poly_uop_load(
            ctx, poly_uop3(ctx, POLY_OP_SHRINK, types[t], b, zero, count, poly_arg_none())
        );
        if (safe) {
          PolyUOp *twos[4];
          for (int i = 0; i < lanes; i++)
            twos[i] = poly_uop_const(ctx, poly_arg_int(2), types[t]);
          rhs = lanes == 1 ? twos[0] : poly_uop_stack(ctx, twos, lanes);
        }
        PolyUOp *div = poly_uop2(ctx, POLY_OP_CDIV, types[t], lhs, rhs, poly_arg_none());
        PolyUOp *dest = poly_uop3(ctx, POLY_OP_SHRINK, types[t], out, zero, count, poly_arg_none());
        PolyUOp *barrier = poly_uop0(ctx, POLY_OP_BARRIER, POLY_VOID, poly_arg_none());
        PolyParamArg arg = {.slot = 9, .addrspace = POLY_ADDR_ALU, .name = "control"};
        PolyUOp *control = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT32, poly_arg_param(&arg));
        PolyUOp *roots[] = {poly_uop_store(ctx, dest, div), barrier, control};
        PolyUOp *sink = poly_uop_sink(ctx, roots, 3);
        int n = 0;
        PolyUOp *guarded = poly_prepare_alu(ctx, sink, NULL);
        correct &= guarded && (guarded == sink) == safe;
        PolyUOp **linear = poly_uop_toposort(ctx, guarded, &n);
        char *source = poly_render_cuda(ctx, linear, n, "checked_division", 32);
        correct &= source != NULL;
        if (source) {
          correct &= !strstr(source, "poly_arithmetic_status") && !strstr(source, "atomicExch");
          correct &= strstr(source, "__syncthreads()") && strstr(source, "const int data9_");
        }
        free(source);
        poly_ctx_destroy(ctx);
      }
  ASSERT_TRUE(correct);
  PASS();
}
#endif

#ifdef POLY_HAS_CUDA
TEST_BACKEND(cuda, integer_division_edges_across_launches) {
  if (!poly_cuda_available()) SKIP("CUDA runtime unavailable");
  const PolyDType types[] = {POLY_INT8,  POLY_UINT8,  POLY_INT16, POLY_UINT16,
                             POLY_INT32, POLY_UINT32, POLY_INT64, POLY_UINT64};
  bool correct = true;
  for (int t = 0; t < 8; t++)
    for (int mod = 0; mod < 2; mod++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *out = program_param(ctx, types[t], 1, 0);
      PolyUOp *a = program_param(ctx, types[t], 1, 1);
      PolyUOp *b = program_param(ctx, types[t], 1, 2);
      PolyUOp *zero = poly_uop_const_int(ctx, 0);
      PolyUOp *lhs = poly_uop_load(ctx, poly_uop_index(ctx, a, &zero, 1));
      PolyUOp *rhs = poly_uop_load(ctx, poly_uop_index(ctx, b, &zero, 1));
      PolyUOp *value =
          poly_uop2(ctx, mod ? POLY_OP_CMOD : POLY_OP_CDIV, types[t], lhs, rhs, poly_arg_none());
      PolyUOp *roots[] = {
          poly_uop_store(ctx, poly_uop_index(ctx, out, &zero, 1), value),
          poly_uop0(ctx, POLY_OP_BARRIER, POLY_VOID, poly_arg_none())};
      PolyUOp *sink = poly_uop_sink(ctx, roots, 2);
      int n = 0;
      PolyUOp **linear = poly_uop_toposort(ctx, poly_prepare_alu(ctx, sink, NULL), &n);
      char *source = poly_render_cuda(ctx, linear, n, "checked_retry", 1);
      PolyCudaProgram *program = source ? poly_compile_cuda(source, "checked_retry") : NULL;
      correct &= program != NULL;
      unsigned long long pointers[3] = {0};
      for (int i = 0; i < 3; i++)
        pointers[i] = poly_cuda_alloc(sizeof(uint64_t));
      bool allocated = pointers[0] && pointers[1] && pointers[2];
      correct &= allocated;
      if (program && allocated) {
        void *args[] = {&pointers[0], &pointers[1], &pointers[2]};
        for (int retry = 0; retry < (poly_dtype_is_unsigned(types[t]) ? 2 : 3); retry++) {
          uint64_t dividend = retry == 2 ? UINT64_C(1) << (types[t].bitsize - 1) : 7;
          uint64_t divisor = retry == 2 ? UINT64_MAX : retry ? 2 : 0;
          uint64_t result = 0;
          size_t bytes = (size_t)poly_dtype_itemsize(types[t]);
          correct &= poly_cuda_copy_htod(pointers[0], &result, sizeof(result)) == 0;
          correct &= poly_cuda_copy_htod(pointers[1], &dividend, bytes) == 0;
          correct &= poly_cuda_copy_htod(pointers[2], &divisor, bytes) == 0;
          correct &= poly_cuda_launch(program, args, 3, 1, 1, 1, 1, 1, 1) == 0;
          correct &= poly_cuda_copy_dtoh(&result, pointers[0], bytes) == 0;
          correct &= result == (retry == 1   ? (mod ? 1u : 3u)
                                : retry == 2 ? (mod ? 0 : dividend)
                                             : (mod ? 7u : 0));
        }
      }
      for (int i = 0; i < 3; i++)
        if (pointers[i]) poly_cuda_free(pointers[i]);
      if (program) poly_cuda_program_destroy(program);
      free(source);
      poly_ctx_destroy(ctx);
    }
  ASSERT_TRUE(correct);
  PASS();
}
#endif

TEST(codegen, renderer_narrow_unsigned_arithmetic_is_explicit) {
  const PolyDType types[] = {POLY_UINT8, POLY_UINT16};
  const PolyOps ops[] = {POLY_OP_ADD, POLY_OP_SUB, POLY_OP_MUL,
                         POLY_OP_NEG, POLY_OP_SHL, POLY_OP_MULACC};
  PolyPatternMatcher *matchers[] = {
      poly_clang_renderer_extra_matcher(), poly_cuda_renderer_extra_matcher(),
      poly_hip_renderer_extra_matcher(), poly_pm_wgsl_extra()};
  bool correct = true;
  for (int m = 0; m < 4; m++)
    for (int t = 0; t < 2; t++)
      for (int i = 0; i < 6; i++) {
        PolyCtx *ctx = poly_ctx_new();
        PolyUOp *src[3];
        for (int j = 0; j < 3; j++)
          src[j] = poly_uop1(
              ctx, POLY_OP_LOAD, types[t],
              poly_uop2(
                  ctx, POLY_OP_INDEX, types[t], program_param(ctx, types[t], 1, j),
                  poly_uop_const_int(ctx, 0), poly_arg_none()
              ),
              poly_arg_none()
          );
        int n = ops[i] == POLY_OP_NEG ? 1 : ops[i] == POLY_OP_MULACC ? 3 : 2;
        PolyUOp *u = poly_uop(ctx, ops[i], types[t], src, n, poly_arg_none());
        PolyUOp *r = poly_graph_rewrite(ctx, u, matchers[m]);
        correct &= r && r->op == POLY_OP_CAST && poly_dtype_eq(r->dtype, types[t]) &&
                   r->src[0]->op == ops[i] && poly_dtype_eq(r->src[0]->dtype, POLY_UINT32);
        if (r && r->op == POLY_OP_CAST)
          for (int j = 0; j < n; j++)
            correct &= poly_dtype_eq(r->src[0]->src[j]->dtype, POLY_UINT32);
        poly_ctx_destroy(ctx);
      }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, render_wgsl_uint32_ops) {
  /* out[i] = where(a[i] < b[i], (a[i] >> 1) + (a[i] % 31), a[i] // b[i]) */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_UINT32, 8, 0);
  PolyUOp *p1 = program_param(ctx, POLY_UINT32, 8, 1);
  PolyUOp *p2 = program_param(ctx, POLY_UINT32, 8, 2);

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(8));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));

  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT32, p0, range, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT32, p1, range, poly_arg_none());
  PolyUOp *idx2 = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT32, p2, range, poly_arg_none());

  PolyUOp *la = poly_uop1(ctx, POLY_OP_LOAD, POLY_UINT32, idx0, poly_arg_none());
  PolyUOp *lb = poly_uop1(ctx, POLY_OP_LOAD, POLY_UINT32, idx1, poly_arg_none());
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT32, poly_arg_int(1));
  PolyUOp *thirty_one = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT32, poly_arg_int(31));

  PolyUOp *cond = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, la, lb, poly_arg_none());
  PolyUOp *rhs = poly_uop2(
      ctx, POLY_OP_ADD, POLY_UINT32,
      poly_uop2(ctx, POLY_OP_SHR, POLY_UINT32, la, one, poly_arg_none()),
      poly_uop2(ctx, POLY_OP_MOD, POLY_UINT32, la, thirty_one, poly_arg_none()), poly_arg_none()
  );
  PolyUOp *lhs = poly_uop2(ctx, POLY_OP_IDIV, POLY_UINT32, la, lb, poly_arg_none());
  PolyUOp *sel_src[3] = {cond, rhs, lhs};
  PolyUOp *sel = poly_uop(ctx, POLY_OP_WHERE, POLY_UINT32, sel_src, 3, poly_arg_none());

  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx2, sel, poly_arg_none());
  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  char *src = poly_render_wgsl(ctx, lin, n, "vecu32");

  ASSERT_NOT_NULL(strstr(src, "array<u32>"));
  ASSERT_NOT_NULL(strstr(src, "var val0: u32"));
  ASSERT_NOT_NULL(strstr(src, "31u"));
  ASSERT_NOT_NULL(strstr(src, ">>"));
  ASSERT_NOT_NULL(strstr(src, "%"));
  ASSERT_NOT_NULL(strstr(src, "select("));

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_wgsl_uint8_storage_is_packed_like_tinygrad) {
  /* out[i] = in[i] for uint8. WGSL has no byte-addressable storage buffer,
   * so tinygrad packs byte/short storage into atomic<u32> lanes. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_UINT8, 5, 0);
  PolyUOp *p1 = program_param(ctx, POLY_UINT8, 5, 1);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(5));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));
  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT8, p0, range, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_UINT8, p1, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_UINT8, idx0, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx1, load, poly_arg_none());
  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  char *src = poly_render_wgsl(ctx, lin, n, "copy_u8");

  ASSERT_NOT_NULL(strstr(src, "data0_5: array<atomic<u32>>"));
  ASSERT_NOT_NULL(strstr(src, "data1_5: array<atomic<u32>>"));
  ASSERT_NOT_NULL(strstr(src, "atomicLoad(&data0_5[(Lidx0/4)]"));
  ASSERT_NOT_NULL(strstr(src, "atomicAnd(&data1_5[(Lidx0/4)]"));
  ASSERT_NOT_NULL(strstr(src, "atomicAdd(&data1_5[(Lidx0/4)]"));
  ASSERT_TRUE(strstr(src, "data1_5[Lidx0] =") == NULL);

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_wgsl_bool_storage_is_packed_like_tinygrad) {
  /* WGSL permits scalar bool values but forbids bool in storage buffers.
   * tinygrad's WGSLRenderer packs bool output storage into atomic<u32> byte
   * lanes, while keeping the comparison itself as a scalar bool expression. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_BOOL, 3, 0);
  PolyUOp *a = program_param(ctx, POLY_FLOAT32, 3, 1);
  PolyUOp *b = program_param(ctx, POLY_FLOAT32, 3, 2);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));
  PolyUOp *idx_out = poly_uop2(ctx, POLY_OP_INDEX, POLY_BOOL, out, range, poly_arg_none());
  PolyUOp *idx_a = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, a, range, poly_arg_none());
  PolyUOp *idx_b = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, b, range, poly_arg_none());
  PolyUOp *load_a = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx_a, poly_arg_none());
  PolyUOp *load_b = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx_b, poly_arg_none());
  PolyUOp *eq = poly_uop2(ctx, POLY_OP_CMPEQ, POLY_BOOL, load_a, load_b, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx_out, eq, poly_arg_none());
  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  char *src = poly_render_wgsl(ctx, lin, n, "eq_bool");

  ASSERT_NOT_NULL(strstr(src, "data0_3: array<atomic<u32>>"));
  ASSERT_TRUE(strstr(src, "array<bool>") == NULL);
  ASSERT_TRUE(strstr(src, "var alu0: bool") == NULL);
  ASSERT_NOT_NULL(strstr(src, "atomicAdd(&data0_3[(Lidx0/4)]"));
  ASSERT_NOT_NULL(strstr(src, "u32((val0==val1))"));

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

/* Pinned renderer/wgsl.py:is_packed,_packed_size,buf_map and render_load.
 * Exercise declaration and both accesses together, including an AFTER owner:
 * LOAD.addrspace itself is ALU, not the backing storage's address space. */
static bool check_wgsl_storage_address_space(PolyAddrSpace space) {
  PolyDType dtypes[] = {POLY_BOOL,  POLY_UINT8,   POLY_INT8,   POLY_UINT16,
                        POLY_INT16, POLY_FLOAT16, POLY_FLOAT32};
  const char *types[] = {"bool", "u32", "i32", "u32", "i32", "f16", "f32"};
  int64_t sizes[] = {1, 2, 3, 4, 5, 7, 8, 9};
  for (int d = 0; d < 7; d++) {
    for (int s = 0; s < 8; s++) {
      for (int wrapped = 0; wrapped < 2; wrapped++) {
        PolyCtx *ctx = poly_ctx_new();
        if (!ctx) return false;
        PolyDType dt = dtypes[d];
        int64_t size = sizes[s];
        PolyParamArg arg = {.slot = 0, .dtype = dt, .addrspace = space};
        PolyUOp *extent = poly_uop_const_int(ctx, size);
        PolyUOp *buffer = poly_uop1(
            ctx, space == POLY_ADDR_GLOBAL ? POLY_OP_PARAM : POLY_OP_BUFFER, dt, extent,
            poly_arg_param(&arg)
        );
        PolyUOp *offset = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(size - 1));
        PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, dt, buffer, offset, poly_arg_none());
        PolyArg value_arg = poly_dtype_is_bool(dt)       ? poly_arg_bool(true)
                            : poly_dtype_is_float(dt)    ? poly_arg_float(1.5)
                            : poly_dtype_is_unsigned(dt) ? poly_arg_int(42)
                                                         : poly_arg_int(-7);
        PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, dt, value_arg);
        PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, value, poly_arg_none());
        PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, dt, buffer, store, poly_arg_none());
        PolyUOp *read_idx =
            wrapped ? poly_uop2(ctx, POLY_OP_INDEX, dt, after, offset, poly_arg_none()) : idx;
        PolyUOp *gate = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(false));
        PolyUOp *load_src[] = {read_idx, value, gate};
        PolyUOp *load = poly_uop(ctx, POLY_OP_LOAD, dt, load_src, 3, poly_arg_none());
        PolyUOp *write_idx = read_idx;
        PolyUOp *copy = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, write_idx, load, poly_arg_none());
        PolyUOp *uops[] = {extent, buffer,   offset, idx,  value, store,
                           after,  read_idx, gate,   load, copy};
        /* The direct case shares its INDEX, so list that UOp only once. */
        if (!wrapped) {
          memmove(&uops[7], &uops[8], 3 * sizeof(*uops));
        }
        char *source = poly_render_wgsl(ctx, uops, wrapped ? 11 : 10, "storage_access");
        char global_name[64];
        snprintf(global_name, sizeof(global_name), "data0_%lld", (long long)size);
        const char *name = space == POLY_ADDR_GLOBAL  ? global_name
                           : space == POLY_ADDR_LOCAL ? "smem0"
                                                      : "r0";
        bool packed = d < 5 && space != POLY_ADDR_REG;
        int elems = packed ? 4 / poly_dtype_itemsize(dt) : 1;
        int64_t count = size / elems + (size % elems != 0);
        char declaration[128], load_expr[128], store_expr[128];
        if (space == POLY_ADDR_GLOBAL)
          snprintf(
              declaration, sizeof(declaration), "%s: array<%s>;", name,
              packed ? "atomic<u32>" : types[d]
          );
        else
          snprintf(
              declaration, sizeof(declaration), "%s: array<%s,%lld>;", name,
              packed ? "atomic<u32>" : types[d], (long long)count
          );
        if (packed) {
          snprintf(
              load_expr, sizeof(load_expr), "atomicLoad(&%s[(%lld/%d)]", name,
              (long long)(size - 1), elems
          );
          snprintf(
              store_expr, sizeof(store_expr), "atomicAnd(&%s[(%lld/%d)]", name,
              (long long)(size - 1), elems
          );
        } else {
          snprintf(load_expr, sizeof(load_expr), "%s[%lld]", name, (long long)(size - 1));
          snprintf(store_expr, sizeof(store_expr), "%s[%lld] =", name, (long long)(size - 1));
        }
        bool ok = source && strstr(source, declaration) && strstr(source, load_expr) &&
                  strstr(source, store_expr) && strstr(source, "select(") &&
                  (packed || !strstr(source, "atomic"));
        if (packed && (d == 2 || d == 4))
          ok = ok && strstr(source, d == 2 ? "<<24)>>24" : "<<16)>>16");
        if (ok && space == POLY_ADDR_LOCAL) {
          const char *local = strstr(source, "var<workgroup>");
          const char *compute = strstr(source, "@compute");
          ok = local && compute && local < compute;
        }
        if (!ok)
          fprintf(
              stderr, "WGSL storage space=%d dtype=%s size=%lld after=%d\n%s\n", space,
              poly_dtype_name(dt), (long long)size, wrapped, source ? source : "NULL"
          );
        free(source);
        poly_ctx_destroy(ctx);
        if (!ok) return false;
      }
    }
  }
  return true;
}

TEST(codegen, render_wgsl_reg_storage_stays_unpacked) {
  ASSERT_TRUE(check_wgsl_storage_address_space(POLY_ADDR_REG));
  PASS();
}

TEST(codegen, render_wgsl_local_storage_matches_packed_access) {
  ASSERT_TRUE(check_wgsl_storage_address_space(POLY_ADDR_LOCAL));
  PASS();
}

TEST(codegen, render_wgsl_global_storage_matches_packed_access) {
  ASSERT_TRUE(check_wgsl_storage_address_space(POLY_ADDR_GLOBAL));
  PASS();
}

TEST(codegen, render_wgsl_reduce) {
  /* Current rangeify graph for out[0] = sum(a[0..9]). */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *ten = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(10));
  PolyParamArg args[2] = {
      {.slot = 0, .addrspace = POLY_ADDR_GLOBAL},
      {.slot = 1, .addrspace = POLY_ADDR_GLOBAL},
  };
  PolyUOp *p0 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, ten, poly_arg_param(&args[0]));
  PolyUOp *p1 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, one, poly_arg_param(&args[1]));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, ten, poly_arg_range(0, POLY_AXIS_REDUCE));

  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *reduce_srcs[2] = {load, range};
  PolyUOp *reduce =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, reduce_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, zero, poly_arg_none());
  PolyUOp *store_out = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx1, reduce, poly_arg_none());

  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store_out, poly_arg_none());

  int n_lin;
  PolyRewriteOpts opts = {.optimize = false, .caps = poly_c_renderer_caps()};
  PolyUOp **lin = poly_test_full_rewrite_and_linearize_ex(ctx, sink, opts, &n_lin);
  char *src = poly_render_wgsl(ctx, lin, n_lin, "reduce_sum");

  /* Current WGSLRenderer renders REG BUFFERs as one-element arrays. */
  ASSERT_NOT_NULL(strstr(src, "var r0: array<f32,1>;"));
  ASSERT_NOT_NULL(strstr(src, "r0[0] = 0.0"));
  /* loop present */
  ASSERT_NOT_NULL(strstr(src, "for (var Ridx0: i32 = 0;"));
  /* accumulator store (not array write) */
  ASSERT_NOT_NULL(strstr(src, "r0[0] = "));
  /* Pinned one-use REG LOAD stays at its consumer, including EXPAND_SSA. */
  ASSERT_NOT_NULL(strstr(src, "r0[0] = (r0[0]+val0);"));
  /* output buffer store */
  ASSERT_NOT_NULL(strstr(src, "data1_1[0]"));

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_wgsl_alu_param) {
  /* Current WGSL renders GLOBAL PARAMs as storage and ALU PARAMs as uniforms. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_FLOAT32, 16, 0);
  PolyUOp *p1 = program_param(ctx, POLY_FLOAT32, 16, 1);
  PolyUOp *N = poly_uop_param(
      ctx, 2, poly_uop_variable(ctx, "N", poly_arg_int(1), poly_arg_int(16), POLY_INT32, 1, false)
  );

  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, N, poly_arg_int(0));

  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, range, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());

  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *cast_n = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, N, poly_arg_none());
  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, load, cast_n, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx1, add, poly_arg_none());

  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n_lin;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n_lin);
  char *src = poly_render_wgsl(ctx, lin, n_lin, "var_kernel");

  /* binding(0) = INFINITY uniform (always) */
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(0)\nvar<uniform> INFINITY"));

  /* binding(1) = data0_16 storage buffer */
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(1)\nvar<storage,read_write> data0_16: array<f32>")
  );

  /* binding(2) = data1_16 storage buffer */
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(2)\nvar<storage,read_write> data1_16: array<f32>")
  );

  /* binding(3) = scalar ALU PARAM */
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(3)\nvar<uniform> data2_: i32"));

  ASSERT_NOT_NULL(strstr(src, "f32(data2_)"));

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_wgsl_param_bindings_follow_encounter_order) {
  /* Match tinygrad WGSL binding assignment:
   * bindings are sequential in PARAM encounter order, not PARAM.arg.
   * Sparse PARAM ids used to leak into @binding(N), which mismatched runtime binding order. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p7 = program_param(ctx, POLY_FLOAT32, 8, 7);
  PolyUOp *p2 = program_param(ctx, POLY_FLOAT32, 8, 2);
  PolyUOp *p9 = program_param(ctx, POLY_FLOAT32, 8, 9);

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(8));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));

  PolyUOp *idx7 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p7, range, poly_arg_none());
  PolyUOp *idx2 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p2, range, poly_arg_none());
  PolyUOp *idx9 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p9, range, poly_arg_none());

  PolyUOp *lhs = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx2, poly_arg_none());
  PolyUOp *rhs = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx9, poly_arg_none());
  PolyUOp *sum = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, lhs, rhs, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx7, sum, poly_arg_none());

  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n_lin = 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n_lin);
  char *src = poly_render_wgsl(ctx, lin, n_lin, "param_order");

  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(1)\nvar<storage,read_write>"));
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(2)\nvar<storage,read_write>"));
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(3)\nvar<storage,read_write>"));
  ASSERT_NOT_NULL(strstr(src, "var<storage,read_write> data7_8: array<f32>;"));
  ASSERT_NOT_NULL(strstr(src, "var<storage,read_write> data2_8: array<f32>;"));
  ASSERT_NOT_NULL(strstr(src, "var<storage,read_write> data9_8: array<f32>;"));
  ASSERT_TRUE(
      strstr(src, "@group(0) @binding(8)\nvar<storage,read_write> data7_8: array<f32>") == NULL
  );
  ASSERT_TRUE(
      strstr(src, "@group(0) @binding(10)\nvar<storage,read_write> data9_8: array<f32>") == NULL
  );

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, render_wgsl_bindings_grow_past_old_fixed_cap) {
  PolyCtx *ctx = poly_ctx_new();
  enum { N_BINDINGS = 70 };
  PolyUOp **uops = calloc(N_BINDINGS, sizeof(PolyUOp *));
  ASSERT_NOT_NULL(uops);

  for (int i = 0; i < N_BINDINGS; i++)
    uops[i] = program_param(ctx, POLY_FLOAT32, 1, i);

  char *src = poly_render_wgsl(ctx, uops, N_BINDINGS, "many_bindings");
  ASSERT_NOT_NULL(src);

  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(65)\nvar<storage,read_write> data64"));
  ASSERT_NOT_NULL(strstr(src, "@group(0) @binding(70)\nvar<storage,read_write> data69"));

  free(src);
  free(uops);
  poly_ctx_destroy(ctx);
  PASS();
}

/* WebGPU GPU linearizer output tests */

TEST(codegen, linearize_webgpu_vecadd_emits_gpudims) {
  /* Verify GPU linearizer produces SPECIAL ops and correct WGSL builtins */
  VecKernel k = make_vec_binop(POLY_OP_ADD, 1024);
  int n_lin = 0;
  PolyUOp **lin = poly_linearize_webgpu(k.ctx, k.sink, &n_lin);
  ASSERT_NOT_NULL(lin);
  ASSERT_TRUE(n_lin > 0);

  /* GPU linearizer should produce at least gidx0 SPECIAL op */
  ASSERT_TRUE(count_special_named(lin, n_lin, "gidx0") >= 1);

  /* Render to WGSL and verify GPU-specific patterns */
  char *wgsl = poly_render_wgsl(k.ctx, lin, n_lin, "vecadd_gpu");
  ASSERT_NOT_NULL(wgsl);
  ASSERT_NOT_NULL(strstr(wgsl, "i32(gindex."));
  ASSERT_NOT_NULL(strstr(wgsl, "@compute @workgroup_size("));
  /* Builtins: workgroup_id + local_invocation_id */
  ASSERT_NOT_NULL(strstr(wgsl, "workgroup_id"));
  ASSERT_NOT_NULL(strstr(wgsl, "local_invocation_id"));

  free(wgsl);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, linearize_webgpu_masks_uneven_dispatch) {
  const int ns[] = {65537, 100003, 200006, 1000003};
  for (int i = 0; i < 4; i++) {
    VecKernel k = make_vec_binop(POLY_OP_ADD, ns[i]);
    int n = 0;
    PolyUOp **lin = poly_linearize_webgpu(k.ctx, k.sink, &n);
    ASSERT_NOT_NULL(lin);
    ASSERT_TRUE(count_special_named(lin, n, "gidx0") > 0);
    ASSERT_TRUE(special_bound_hi_named(lin, n, "gidx0") <= 65535);
    char *wgsl = poly_render_wgsl(k.ctx, lin, n, "uneven");
    ASSERT_NOT_NULL(wgsl);
    ASSERT_NOT_NULL(strstr(wgsl, "if ("));
    free(wgsl);
    free(lin);
    poly_ctx_destroy(k.ctx);
  }
  PASS();
}

TEST(codegen, linearize_webgpu_vecadd_splits_large_global_dispatch) {
  /* End-to-end through the WebGPU linearizer: the backend caps must flow into
   * add_gpudims, so oversized logical dispatches produce multiple hardware
   * workgroup_id SPECIALs instead of an illegal x-dimension. */
  VecKernel k = make_vec_binop(POLY_OP_ADD, 16777216);
  int n_lin = 0;
  PolyUOp **lin = poly_linearize_webgpu(k.ctx, k.sink, &n_lin);
  ASSERT_NOT_NULL(lin);

  ASSERT_INT_EQ(count_special_named(lin, n_lin, "gidx0"), 1);
  ASSERT_INT_EQ(count_special_named(lin, n_lin, "gidx1"), 1);
  ASSERT_INT_EQ((int)special_bound_hi_named(lin, n_lin, "gidx0"), 32768);
  ASSERT_INT_EQ((int)special_bound_hi_named(lin, n_lin, "gidx1"), 4);

  char *wgsl = poly_render_wgsl(k.ctx, lin, n_lin, "vecadd_split_gpu");
  ASSERT_NOT_NULL(wgsl);
  ASSERT_NOT_NULL(strstr(wgsl, "i32(gindex.x)"));
  ASSERT_NOT_NULL(strstr(wgsl, "i32(gindex.y)"));

  free(wgsl);
  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, add_gpudims_same_axis_ranges_share_special) {
  /* tinygrad gpudims groups ranges by axis tuple, not UOp identity. Distinct
   * RANGE nodes for the same axis, including weakint/int variants, must map to
   * one GPU builtin instead of rendering duplicate gidx/lidx declarations. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *b16_w = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  PolyUOp *b16_i = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(16));
  PolyUOp *rw =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, b16_w, poly_arg_range(0, POLY_AXIS_GLOBAL));
  PolyUOp *ri =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, b16_i, poly_arg_range(0, POLY_AXIS_GLOBAL));
  PolyUOp *srcs[2] = {rw, ri};
  PolyUOp *sink = poly_test_kernel_sink(ctx, srcs, 2, "same_axis");
  PolyUOp *rewritten = poly_add_gpudims(ctx, sink);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_SPECIAL), 1);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_RANGE), 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, add_gpudims_threads_uses_core_id_param) {
  /* tinygrad/codegen/gpudims.py:60 lowers THREAD through the shared
   * add_gpudims path to PARAM(core_id).cast(weakint), never SPECIAL. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_THREAD));
  PolyUOp *sink = poly_test_kernel_sink(ctx, &range, 1, "threads");
  PolyRendererCaps caps = {.has_threads = true, .max_threads = 8};

  PolyUOp *rewritten = poly_add_gpudims_ex(ctx, sink, caps);
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_CAST);
  ASSERT_INT_EQ(rewritten->src[0]->src[0]->op, POLY_OP_PARAM);
  ASSERT_TRUE(poly_uop_is_alu_param(rewritten->src[0]->src[0]));
  ASSERT_STR_EQ(poly_uop_expr(rewritten->src[0]->src[0]), "core_id");
  ASSERT_INT_EQ(rewritten->src[0]->src[0]->arg.param->min_val.i, 0);
  ASSERT_INT_EQ(rewritten->src[0]->src[0]->arg.param->max_val.i, 7);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_SPECIAL), 0);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_RANGE), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, add_gpudims_preserves_end_with_special_sources_like_tinygrad) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *c5 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(5));
  PolyUOp *c4 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *global =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, c5, poly_arg_range(1, POLY_AXIS_GLOBAL));
  PolyUOp *local =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, c4, poly_arg_range(3, POLY_AXIS_LOCAL));
  PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT32, 20, 0, POLY_ADDR_GLOBAL);
  PolyUOp *coord = poly_uop2(
      ctx, POLY_OP_ADD, POLY_WEAKINT,
      poly_uop2(ctx, POLY_OP_MUL, POLY_WEAKINT, global, c4, poly_arg_none()), local, poly_arg_none()
  );
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, coord, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, local, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, value, poly_arg_none());
  PolyUOp *end_srcs[3] = {store, global, local};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_srcs, 3, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "gpudims_end");
  PolyRendererCaps caps = {
      .has_local = true,
      .global_max = {INT32_MAX, 65535, 65535},
      .local_max = {1024, 1024, 64},
  };

  PolyUOp *rewritten = poly_add_gpudims_ex(ctx, sink, caps);
  ASSERT_NOT_NULL(rewritten);
  /* tinygrad/codegen/gpudims.py:58-105 uses s.substitute(subs), preserving
   * the END and substituting both range occurrences in-place. */
  ASSERT_INT_EQ(rewritten->op, POLY_OP_SINK);
  ASSERT_INT_EQ(rewritten->n_src, 1);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_END);
  ASSERT_INT_EQ(rewritten->src[0]->n_src, 3);
  ASSERT_INT_EQ(rewritten->src[0]->src[0]->op, POLY_OP_STORE);
  ASSERT_INT_EQ(rewritten->src[0]->src[1]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(rewritten->src[0]->src[1]->arg.str, "gidx0");
  ASSERT_INT_EQ(rewritten->src[0]->src[2]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(rewritten->src[0]->src[2]->arg.str, "lidx0");

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, add_gpudims_reverse_group_preserves_logical_axis_order) {
  /* Tinygrad 2026-08-22/a9069c177a9d codegen/gpudims.py:28-56 groups the
   * reversed (3,9) pair, reconstructs it as (gidx0//9,gidx0%9), then reverses
   * the result: (gidx2,gidx1,gidx0%9,gidx0//9). */
  PolyCtx *ctx = poly_ctx_new();
  const int64_t bounds[4] = {32, 2, 9, 3};
  PolyUOp *ranges[4];
  for (int i = 0; i < 4; i++) {
    PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(bounds[i]));
    ranges[i] =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(3 + i, POLY_AXIS_GLOBAL));
  }
  PolyUOp *sink = poly_test_kernel_sink(ctx, ranges, 4, "reverse_group");
  PolyRendererCaps caps = {.global_max = {INT32_MAX, 65535, 65535}};
  PolyUOp *rewritten = poly_add_gpudims_ex(ctx, sink, caps);

  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->n_src, 4);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(rewritten->src[0]->arg.str, "gidx2");
  ASSERT_INT_EQ(rewritten->src[1]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(rewritten->src[1]->arg.str, "gidx1");

  ASSERT_INT_EQ(rewritten->src[2]->op, POLY_OP_FLOORMOD);
  ASSERT_INT_EQ(rewritten->src[2]->src[0]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(rewritten->src[2]->src[0]->arg.str, "gidx0");
  ASSERT_INT_EQ(rewritten->src[2]->src[0]->src[0]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(rewritten->src[2]->src[0]->src[0]->arg.i, 27);
  ASSERT_INT_EQ(rewritten->src[2]->src[1]->arg.i, 9);

  ASSERT_INT_EQ(rewritten->src[3]->op, POLY_OP_FLOORDIV);
  ASSERT_TRUE(rewritten->src[3]->src[0] == rewritten->src[2]->src[0]);
  ASSERT_INT_EQ(rewritten->src[3]->src[1]->arg.i, 9);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx0"), 27);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx1"), 2);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx2"), 32);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, add_gpudims_reverse_group_handles_nonprefix_and_repeated_merges) {
  /* Pinned test/null/test_gpudims.py:73-79 covers reverse grouping when the
   * leftmost pair cannot merge. Keep the ordered-domain origins on that
   * non-prefix contraction as well. */
  PolyCtx *ctx = poly_ctx_new();
  const int64_t nonprefix_bounds[4] = {2, 3, 4, 5};
  PolyUOp *nonprefix_ranges[4];
  for (int i = 0; i < 4; i++) {
    PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(nonprefix_bounds[i]));
    nonprefix_ranges[i] =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(i, POLY_AXIS_GLOBAL));
  }
  PolyUOp *nonprefix_sink = poly_test_kernel_sink(ctx, nonprefix_ranges, 4, "nonprefix");
  PolyRendererCaps nonprefix_caps = {.global_max = {16, 16, 16}};
  PolyUOp *nonprefix = poly_add_gpudims_ex(ctx, nonprefix_sink, nonprefix_caps);
  ASSERT_INT_EQ(nonprefix->src[0]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(nonprefix->src[0]->arg.str, "gidx2");
  ASSERT_INT_EQ(nonprefix->src[1]->op, POLY_OP_FLOORMOD);
  ASSERT_INT_EQ(nonprefix->src[1]->src[0]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(nonprefix->src[1]->src[0]->arg.str, "gidx1");
  ASSERT_INT_EQ(nonprefix->src[1]->src[1]->arg.i, 3);
  ASSERT_INT_EQ(nonprefix->src[2]->op, POLY_OP_FLOORDIV);
  ASSERT_TRUE(nonprefix->src[2]->src[0] == nonprefix->src[1]->src[0]);
  ASSERT_INT_EQ(nonprefix->src[2]->src[1]->arg.i, 3);
  ASSERT_INT_EQ(nonprefix->src[3]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(nonprefix->src[3]->arg.str, "gidx0");
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, nonprefix, &n_topo);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx0"), 5);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx1"), 12);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx2"), 2);
  poly_ctx_destroy(ctx);

  /* Two ordered-domain merges must preserve the complete contraction order,
   * not only the first adjacent pair used by the HLB regression above. */
  ctx = poly_ctx_new();
  const int64_t repeated_bounds[5] = {6, 5, 4, 3, 2};
  PolyUOp *repeated_ranges[5];
  for (int i = 0; i < 5; i++) {
    PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(repeated_bounds[i]));
    repeated_ranges[i] =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(i, POLY_AXIS_GLOBAL));
  }
  PolyUOp *repeated_sink = poly_test_kernel_sink(ctx, repeated_ranges, 5, "repeated");
  PolyRendererCaps repeated_caps = {.global_max = {100, 100, 100}};
  PolyUOp *repeated = poly_add_gpudims_ex(ctx, repeated_sink, repeated_caps);
  ASSERT_INT_EQ(repeated->src[0]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(repeated->src[0]->arg.str, "gidx2");
  ASSERT_INT_EQ(repeated->src[1]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(repeated->src[1]->arg.str, "gidx1");
  ASSERT_INT_EQ(repeated->src[2]->op, POLY_OP_FLOORMOD);
  ASSERT_INT_EQ(repeated->src[2]->src[0]->op, POLY_OP_SPECIAL);
  ASSERT_STR_EQ(repeated->src[2]->src[0]->arg.str, "gidx0");
  ASSERT_INT_EQ(repeated->src[2]->src[0]->src[0]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(repeated->src[2]->src[0]->src[0]->arg.i, 24);
  ASSERT_INT_EQ(repeated->src[2]->src[1]->arg.i, 4);
  ASSERT_INT_EQ(repeated->src[3]->op, POLY_OP_FLOORMOD);
  ASSERT_INT_EQ(repeated->src[3]->src[0]->op, POLY_OP_FLOORDIV);
  ASSERT_TRUE(repeated->src[3]->src[0]->src[0] == repeated->src[2]->src[0]);
  ASSERT_INT_EQ(repeated->src[3]->src[0]->src[1]->arg.i, 4);
  ASSERT_INT_EQ(repeated->src[3]->src[1]->arg.i, 3);
  ASSERT_INT_EQ(repeated->src[4]->op, POLY_OP_FLOORDIV);
  ASSERT_TRUE(repeated->src[4]->src[0] == repeated->src[2]->src[0]);
  ASSERT_INT_EQ(repeated->src[4]->src[1]->arg.i, 12);
  n_topo = 0;
  topo = poly_uop_toposort(ctx, repeated, &n_topo);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx0"), 24);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx1"), 5);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx2"), 6);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, add_gpudims_rewrites_large_source_nodes) {
  /* C port guard: tinygrad substitution handles arbitrary source tuple sizes.
   * Polygrad must not cap rewritten source arrays at the small stack scratch
   * size, or model-scale SINK/END nodes can read past initialized sources. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_GLOBAL));
  PolyUOp *srcs[72];
  srcs[0] = range;
  for (int i = 1; i < 72; i++)
    srcs[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(i));
  PolyUOp *sink = poly_test_kernel_sink(ctx, srcs, 72, "large_srcs");
  PolyUOp *rewritten = poly_add_gpudims(ctx, sink);

  ASSERT_INT_EQ(rewritten->n_src, 72);
  ASSERT_TRUE(rewritten->src[0]->op == POLY_OP_SPECIAL);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_SPECIAL), 1);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_RANGE), 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, add_gpudims_webgpu_splits_oversized_global_dim) {
  /* tinygrad gpudims.py legalizes backend launch dimensions before rendering.
   * WebGPU caps workgroup_id.x at 65535, so a logical 1D launch of 73728
   * workgroups must split into two hardware SPECIAL dimensions while the
   * replacement expression reconstructs the original logical index. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(73728));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_GLOBAL));
  PolyUOp *sink = poly_test_kernel_sink(ctx, &range, 1, "split_global");

  PolyRendererCaps caps = {.global_max = {65535, 65535, 65535}, .local_max = {256, 256, 64}};
  PolyUOp *rewritten = poly_add_gpudims_ex(ctx, sink, caps);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_INT_EQ(count_special_named(topo, n_topo, "gidx0"), 1);
  ASSERT_INT_EQ(count_special_named(topo, n_topo, "gidx1"), 1);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx0"), 36864);
  ASSERT_INT_EQ((int)special_bound_hi_named(topo, n_topo, "gidx1"), 2);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_RANGE), 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, expander2_upcast_range_uses_shaped_scalar_stack_like_tinygrad) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(3, POLY_AXIS_UPCAST));
  PolyUOp *out = poly_apply_expander2(ctx, range);

  /* Current tinygrad codegen/__init__.py:52-54 constructs a scalar-dtype
   * STACK and applies an identity reshape. UOp CSE removes that reshape, so a
   * single expanded axis is the STACK itself. */
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->op, POLY_OP_STACK);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, out), 1);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(ctx, out)[0], 4);
  ASSERT_TRUE(poly_dtype_eq(out->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(out->n_src, 4);
  for (int i = 0; i < 4; i++) {
    ASSERT_INT_EQ(out->src[i]->op, POLY_OP_CONST);
    ASSERT_INT_EQ(out->src[i]->arg.kind, POLY_ARG_INT);
    ASSERT_INT_EQ(out->src[i]->arg.i, i);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, expander2_wmma_uses_movement_topology_like_tinygrad) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *half_rows[2];
  for (int row = 0; row < 2; row++) {
    PolyUOp *lanes[3];
    for (int col = 0; col < 3; col++)
      lanes[col] =
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float((double)(row * 3 + col + 1)));
    half_rows[row] = poly_uop_stack(ctx, lanes, 3);
  }
  PolyUOp *a = poly_uop_stack(ctx, half_rows, 2);
  PolyUOp *b = a;
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0));
  PolyUOp *acc = poly_uop_stack(ctx, (PolyUOp *[]){zero, zero}, 2);
  int dims[3] = {2, 2, 2};
  int64_t axes_data[3][1][2] = {{{0, 2}}, {{0, 2}}, {{0, 2}}};
  int64_t(*axes[3])[2] = {axes_data[0], axes_data[1], axes_data[2]};
  int n_axes[3] = {1, 1, 1};
  PolyUOp *wmma = poly_uop(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, (PolyUOp *[]){a, b, acc}, 3,
      poly_arg_tensor_core(dims, POLY_FLOAT16, "AMD", 64, axes, n_axes, true)
  );
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_UPCAST));
  PolyUOp *sink =
      poly_uop(ctx, POLY_OP_SINK, POLY_VOID, (PolyUOp *[]){wmma, range}, 2, poly_arg_none());
  PolyUOp *out = poly_apply_expander2(ctx, sink);
  ASSERT_NOT_NULL(out);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n_topo);
  PolyUOp *expanded_wmma = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_WMMA) expanded_wmma = topo[i];
  }
  ASSERT_NOT_NULL(expanded_wmma);
  ASSERT_TRUE(!expanded_wmma->arg.tensor_core.has_upcast_axes);
  ASSERT_INT_EQ(expanded_wmma->src[0]->op, POLY_OP_PERMUTE);
  ASSERT_INT_EQ(expanded_wmma->src[1]->op, POLY_OP_PERMUTE);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, wmma_add_is_absorbed_into_accumulator_like_tinygrad) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = poly_uop_stack(
      ctx,
      (PolyUOp *[]){
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(1.0)),
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(2.0)),
      },
      2
  );
  PolyUOp *b = poly_uop_stack(
      ctx,
      (PolyUOp *[]){
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(3.0)),
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(4.0)),
      },
      2
  );
  PolyUOp *acc = poly_uop_stack(
      ctx,
      (PolyUOp *[]){
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(5.0)),
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(6.0)),
      },
      2
  );
  PolyUOp *add = poly_uop_stack(
      ctx,
      (PolyUOp *[]){
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(7.0)),
          poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(8.0)),
      },
      2
  );
  int dims[3] = {2, 2, 2};
  int n_axes[3] = {0, 0, 0};
  PolyUOp *wmma = poly_uop(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, (PolyUOp *[]){a, b, acc}, 3,
      poly_arg_tensor_core(dims, POLY_FLOAT16, "AMD", 64, NULL, n_axes, false)
  );
  PolyUOp *sum = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, wmma, add, poly_arg_none());
  PolyUOp *out =
      poly_apply_pm_reduce(ctx, poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, sum, poly_arg_none()));
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->src[0]->op, POLY_OP_WMMA);
  ASSERT_INT_EQ(out->src[0]->src[2]->op, POLY_OP_ADD);
  ASSERT_PTR_EQ(out->src[0]->src[2]->src[0], acc);
  ASSERT_PTR_EQ(out->src[0]->src[2]->src[1], add);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, wmma_add_moves_only_broadcasts_that_preserve_the_output_shape) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t dims[] = {3, 2}, order[] = {1, 0};
  PolyUOp *a = poly_uop_reshape(ctx, program_param(ctx, POLY_FLOAT16, 6, 0), dims, 2);
  PolyUOp *b = poly_uop_reshape(ctx, program_param(ctx, POLY_FLOAT16, 6, 1), dims, 2);
  PolyUOp *acc = poly_uop_reshape(ctx, program_param(ctx, POLY_FLOAT32, 6, 2), dims, 2);
  PolyUOp *wmma = poly_uop3(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, a, b, acc,
      poly_arg_tensor_core((int[]){2, 2, 2}, POLY_FLOAT16, "AMD", 64, NULL, (int[]){0, 0, 0}, false)
  );
  bool small = true, large = true;
  for (int reshape = 0; reshape < 2; reshape++) {
    PolyUOp *value = reshape ? poly_uop_reshape(ctx, wmma, (int64_t[]){1, 6}, 2) : wmma;
    PolyUOp *perm = poly_uop_permute(ctx, value, order, 2);
    int64_t shape[] = {3, reshape ? 6 : 2, reshape ? 1 : 3};
    PolyUOp *add = program_param(ctx, POLY_FLOAT32, shape[2], 3);
    PolyUOp *big = poly_uop_reshape(ctx, program_param(ctx, POLY_FLOAT32, 18, 4), shape, 3);
    PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, big, perm);
    large &= poly_apply_pm_reduce(ctx, sum) == sum;
    PolyUOp *moved = poly_uop_permute(ctx, poly_uop_expand(ctx, add, shape + 1, 2), order, 2);
    if (reshape) moved = poly_uop_reshape(ctx, moved, dims, 2);
    PolyUOp *folded = poly_uop3(
        ctx, POLY_OP_WMMA, POLY_FLOAT32, a, b, poly_uop_alu2(ctx, POLY_OP_ADD, acc, moved),
        wmma->arg
    );
    if (reshape) folded = poly_uop_reshape(ctx, folded, (int64_t[]){1, 6}, 2);
    PolyUOp *expected = poly_uop_permute(ctx, folded, order, 2);
    small &= expected &&
             poly_apply_pm_reduce(ctx, poly_uop_alu2(ctx, POLY_OP_ADD, perm, add)) == expected;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(large);
  ASSERT_TRUE(small);
  PASS();
}

TEST(codegen, wmma_outer_broadcast_builds_indexed_fragments_like_tinygrad) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *half_vals[6], *float_vals[6];
  for (int i = 0; i < 6; i++) {
    half_vals[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float((double)i + 1.0));
    float_vals[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0));
  }
  PolyUOp *a_flat = poly_uop_stack(ctx, half_vals, 2);
  PolyUOp *b_flat = poly_uop_stack(ctx, half_vals, 6);
  PolyUOp *acc_flat = poly_uop_stack(ctx, float_vals, 6);
  PolyUOp *a = poly_uop_reshape(ctx, a_flat, (int64_t[]){1, 2}, 2);
  PolyUOp *b = poly_uop_reshape(ctx, b_flat, (int64_t[]){3, 2}, 2);
  PolyUOp *acc = poly_uop_reshape(ctx, acc_flat, (int64_t[]){3, 2}, 2);
  int dims[3] = {2, 2, 2};
  int n_axes[3] = {0, 0, 0};
  PolyUOp *wmma = poly_uop(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, (PolyUOp *[]){a, b, acc}, 3,
      poly_arg_tensor_core(dims, POLY_FLOAT16, "AMD", 64, NULL, n_axes, false)
  );
  PolyUOp *out = poly_apply_expand_broadcast_stage(
      ctx, poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, wmma, poly_arg_none())
  );
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->src[0]->op, POLY_OP_STACK);
  ASSERT_INT_EQ(out->src[0]->n_src, 3);
  for (int i = 0; i < 3; i++) {
    ASSERT_INT_EQ(out->src[0]->src[i]->op, POLY_OP_WMMA);
    ASSERT_INT_EQ(out->src[0]->src[i]->src[0]->op, POLY_OP_INDEX);
    ASSERT_INT_EQ(out->src[0]->src[i]->src[1]->op, POLY_OP_INDEX);
    ASSERT_INT_EQ(out->src[0]->src[i]->src[2]->op, POLY_OP_INDEX);
  }
  ASSERT_INT_EQ(poly_uop_ndim(ctx, out->src[0]), 2);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(ctx, out->src[0])[0], 3);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(ctx, out->src[0])[1], 2);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, owner_barriers_preserve_loop_load_order_and_existing_fences) {
  /* add_war_barrier walks backward_slice_with_self: body first, then its
   * dependencies. Keep that ordered source tuple even when body is a LOAD. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOOP);
  PolyUOp *buf =
      poly_uop_placeholder(ctx, (int64_t[]){4}, 1, POLY_FLOAT32, 0, POLY_ADDR_LOCAL, NULL, false);
  PolyUOp *ptr = poly_uop_index(ctx, buf, &r, 1);
  PolyUOp *old = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, ptr, poly_arg_none());
  PolyUOp *store = poly_uop_store_val(
      ctx, ptr, poly_uop_alu2(ctx, POLY_OP_ADD, old, poly_uop_cast(ctx, r, POLY_FLOAT32))
  );
  PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, POLY_FLOAT32, buf, store, poly_arg_none());
  PolyUOp *current = poly_uop1(
      ctx, POLY_OP_LOAD, POLY_FLOAT32, poly_uop_index(ctx, after, &r, 1), poly_arg_none()
  );
  PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, current, r, poly_arg_none());
  PolyUOp *out = poly_test_implicit_barriers(ctx, end);
  PolyUOp *expected_barrier = poly_uop(
      ctx, POLY_OP_BARRIER, POLY_VOID, (PolyUOp *[]){current, current, old}, 3, poly_arg_none()
  );
  bool matches =
      out == poly_uop2(ctx, POLY_OP_END, POLY_VOID, expected_barrier, r, poly_arg_none());
  matches &= out && poly_test_implicit_barriers(ctx, out) == NULL;
  PolyUOp *single = poly_uop_range(ctx, 1, 1, POLY_AXIS_LOOP);
  matches &= poly_test_implicit_barriers(
                 ctx, poly_uop2(ctx, POLY_OP_END, POLY_VOID, current, single, poly_arg_none())
             ) == NULL;
  PolyUOp *raw = poly_test_implicit_barriers(ctx, after);
  PolyUOp *fence = poly_uop1(ctx, POLY_OP_BARRIER, POLY_VOID, store, poly_arg_none());
  matches &= raw == poly_uop2(ctx, POLY_OP_AFTER, POLY_FLOAT32, buf, fence, poly_arg_none());
  matches &= raw && poly_test_implicit_barriers(ctx, raw) == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(codegen, owner_load_insertion_reads_indirect_indices_only) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 3, 0, POLY_AXIS_LOOP);
  PolyUOp *idx = poly_uop_index(ctx, program_param(ctx, POLY_INT32, 3, 0), &r, 1);
  PolyUOp *base = program_param(ctx, POLY_FLOAT32, 4, 1);
  PolyUOp *loaded = poly_uop_load(ctx, idx);
  PolyUOp *out = poly_test_add_loads(ctx, poly_uop_index(ctx, base, &idx, 1));
  bool matches =
      out && out == poly_uop_index(ctx, base, &loaded, 1) && !poly_test_add_loads(ctx, out);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(codegen, owner_load_insertion_distinguishes_alu_from_no_address_space) {
  /* UOp.addrspace includes ALU in its equality check. Ignoring it wrongly
   * turns mixed pointer/value arithmetic into a loadable memory expression. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *r = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOOP);
  PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *ptr = poly_uop_index(ctx, buf, &r, 1);
  PolyUOp *mixed = poly_uop_alu2(ctx, POLY_OP_ADD, ptr, poly_uop_cast(ctx, r, POLY_FLOAT32));
  PolyUOp *outer = poly_uop_stack(ctx, &mixed, 1);
  bool matches = poly_test_add_loads(ctx, outer) == NULL;
  PolyUOp *memory = poly_uop_stack(ctx, &ptr, 1);
  PolyUOp *loaded = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, ptr, poly_arg_none());
  matches &= poly_test_add_loads(ctx, memory) == poly_uop_stack(ctx, &loaded, 1);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(codegen, owner_load_insertion_visits_shared_dag_once) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *value = poly_uop_cast(ctx, poly_uop_range(ctx, 4, 0, POLY_AXIS_LOOP), POLY_FLOAT32);
  /* Forty nodes, not 2^40 paths. Address-space lookup must use the immutable
   * UOp property cache, as tinygrad's recursive_property does. */
  for (int i = 0; i < 40; i++)
    value = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, value, value, poly_arg_none());
  PolyUOp *outer = poly_uop_stack(ctx, &value, 1);
  ASSERT_TRUE(poly_test_add_loads(ctx, outer) == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, owner_expand_reduce_preserves_declared_axis_order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *value = poly_uop_placeholder(
      ctx, (int64_t[]){2, 3}, 2, POLY_FLOAT32, 0, POLY_ADDR_GLOBAL, NULL, false
  );
  PolyUOp *ints[] = {
      poly_uop_const_int(ctx, 0), poly_uop_const_int(ctx, 1), poly_uop_const_int(ctx, 2)};
  PolyUOp *axis0 = poly_uop_reshape(ctx, poly_uop_stack(ctx, ints, 2), (int64_t[]){2, 1}, 2);
  PolyUOp *axis1 = poly_uop_reshape(ctx, poly_uop_stack(ctx, ints, 3), (int64_t[]){1, 3}, 2);
  PolyUOp *red = poly_uop(
      ctx, POLY_OP_REDUCE, POLY_FLOAT32, (PolyUOp *[]){value, axis1, axis0}, 3,
      poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *permuted = poly_uop_permute(ctx, value, (int64_t[]){1, 0}, 2);
  PolyUOp *expected =
      poly_uop1(ctx, POLY_OP_REDUCE, POLY_FLOAT32, permuted, poly_arg_reduce(POLY_OP_ADD, 2));
  expected = poly_uop_reshape(ctx, expected, (int64_t[]){1, 1}, 2);
  bool matches = poly_apply_expander2(ctx, red) == poly_apply_expander2(ctx, expected);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(codegen, owner_linear_cleanup_rejects_graph_conditionals) {
  /* pm_linearize_cleanups admits IF/ENDIF only when it creates them from
   * a gated STORE, never as user-supplied graph nodes. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *gate = poly_uop_const(ctx, poly_arg_bool(true), POLY_BOOL);
  PolyUOp *ifu = poly_uop1(ctx, POLY_OP_IF, POLY_VOID, gate, poly_arg_none());
  PolyUOp *endif = poly_uop1(ctx, POLY_OP_ENDIF, POLY_VOID, ifu, poly_arg_none());
  int n = 0;
  PolyUOp **lines = poly_do_linearize(ctx, poly_uop_sink1(ctx, endif), &n);
  bool rejected = lines == NULL && n == 0;
  free(lines);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(codegen, stack_selection_slices_before_dynamic_axis) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *lanes[6];
  for (int j = 0; j < 6; j++)
    lanes[j] = poly_uop_const_int(ctx, j);
  PolyUOp *rows[] = {poly_uop_stack(ctx, lanes, 3), poly_uop_stack(ctx, lanes + 3, 3)};
  PolyUOp *i = poly_uop_range(ctx, 2, 0, POLY_AXIS_LOOP);
  PolyUOp *indices[] = {i, lanes[1]};
  PolyUOp *x = poly_uop_index(ctx, poly_uop_stack(ctx, rows, 2), indices, 2);
  PolyUOp *out = poly_graph_rewrite(ctx, x, poly_mop_cleanup());
  PolyUOp *column = poly_uop_stack(ctx, (PolyUOp *[]){lanes[1], lanes[4]}, 2);
  ASSERT_PTR_EQ(out, poly_uop_index(ctx, column, &i, 1));
  PolyUOp *gate = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, i, lanes[1], poly_arg_none());
  PolyUOp *masked =
      poly_uop_where(ctx, gate, i, poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL));
  PolyUOp *read = poly_uop_index(ctx, column, &masked, 1);
  PolyUOp *value = poly_apply_devectorizer2_stage(ctx, read, (PolyRendererCaps){0});
  ASSERT_NOT_NULL(value);
  ASSERT_INT_EQ(value->op, POLY_OP_AFTER);
  ASSERT_PTR_EQ(value->src[1], column);
  value = value->src[0];
  ASSERT_INT_EQ(value->op, POLY_OP_WHERE);
  ASSERT_PTR_EQ(value->src[2], lanes[0]);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, stack_selection_splits_on_highest_bit) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *lanes[5];
  for (int j = 0; j < 5; j++)
    lanes[j] = poly_uop_const_int(ctx, j);
  PolyUOp *i = poly_uop_range(ctx, 5, 0, POLY_AXIS_LOOP);
  PolyUOp *tree = poly_stack_select(ctx, i, lanes, 5);
  ASSERT_INT_EQ(tree->op, POLY_OP_WHERE);
  ASSERT_INT_EQ(tree->src[0]->op, POLY_OP_CMPLT);
  ASSERT_INT_EQ(tree->src[0]->src[0]->op, POLY_OP_FLOORMOD);
  ASSERT_PTR_EQ(tree->src[0]->src[1], lanes[4]);
  ASSERT_PTR_EQ(tree->src[2], lanes[4]);
  for (int j = 0; j < 5; j++) {
    PolyUOp *selected = poly_uop_substitute(ctx, tree, &i, &lanes[j], 1);
    ASSERT_PTR_EQ(poly_graph_rewrite(ctx, selected, poly_symbolic()), lanes[j]);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, boundary_index_stack_preserves_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf =
      poly_uop_placeholder(ctx, (int64_t[]){4}, 1, POLY_FLOAT32, 0, POLY_ADDR_GLOBAL, NULL, false);
  PolyUOp *coords[4];
  for (int i = 0; i < 4; i++)
    coords[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i));
  PolyUOp *src[] = {buf, poly_uop_stack(ctx, coords, 4)};
  PolyUOp *idx = poly_uop_tagged_arg(
      ctx, POLY_OP_INDEX, POLY_FLOAT32, src, 2, poly_arg_none(), 17, poly_arg_int(23)
  );
  /* v0.15 keeps a shaped address intact. LOAD scalarizes the address. */
  ASSERT_TRUE(!poly_test_devectorizer2(ctx, idx));
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx, poly_arg_none());
  PolyUOp *out = poly_apply_devectorizer2_stage(ctx, load, (PolyRendererCaps){0});
  bool ok = out && out->op == POLY_OP_STACK && out->n_src == 4;
  for (int i = 0; ok && i < 4; i++) {
    PolyUOp *lane_src[] = {buf, coords[i]};
    ok = out->src[i]->op == POLY_OP_LOAD &&
         out->src[i]->src[0] == poly_uop_replace_src(ctx, idx, lane_src);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, boolean_storage_uses_bytes_and_preserves_masks) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t dims[] = {4};
  PolyUOp *buf = poly_uop_placeholder(ctx, dims, 1, POLY_BOOL, 2, POLY_ADDR_GLOBAL, NULL, false);
  PolyUOp *raw = poly_uop_placeholder(ctx, dims, 1, POLY_UINT8, 2, POLY_ADDR_GLOBAL, NULL, false);
  PolyUOp *offset = poly_uop_const_int(ctx, 1);
  PolyUOp *ptr = poly_uop_index(ctx, buf, &offset, 1);
  PolyUOp *byte = poly_uop_index(ctx, raw, &offset, 1);
  PolyUOp *yes = poly_uop_const_int_dtype(ctx, 1, POLY_BOOL);
  PolyUOp *no = poly_uop_const_int_dtype(ctx, 0, POLY_BOOL);
  PolyUOp *load = poly_uop3(ctx, POLY_OP_LOAD, POLY_BOOL, ptr, yes, no, poly_arg_none());
  PolyUOp *store = poly_uop3(ctx, POLY_OP_STORE, POLY_VOID, ptr, yes, no, poly_arg_none());
  PolyUOp *read = poly_test_devectorizer2(ctx, load);
  PolyUOp *write = poly_test_devectorizer2(ctx, store);
  PolyUOp *one = poly_uop_cast(ctx, yes, POLY_UINT8);
  PolyUOp *read_u8 = poly_uop3(ctx, POLY_OP_LOAD, POLY_UINT8, byte, one, no, poly_arg_none());
  PolyUOp *write_u8 = poly_uop3(ctx, POLY_OP_STORE, POLY_VOID, byte, one, no, poly_arg_none());
  bool matches = read == poly_uop_cast(ctx, read_u8, POLY_BOOL) && write == write_u8;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(codegen, boolean_value_bitcasts_use_nonzero_truth) {
  PolyCtx *ctx = poly_ctx_new();
  PolyPatternMatcher *pm = poly_get_late_rewrite_patterns(poly_c_renderer_caps());
  PolyUOp *raw = poly_uop_const_int_dtype(ctx, 2, POLY_UINT8);
  PolyUOp *flag = poly_uop_const_int_dtype(ctx, 0, POLY_BOOL);
  bool ok = poly_pm_rewrite(pm, ctx, poly_uop_bitcast(ctx, raw, POLY_BOOL)) ==
                poly_uop_cast(ctx, raw, POLY_BOOL) &&
            poly_pm_rewrite(pm, ctx, poly_uop_bitcast(ctx, flag, POLY_INT8)) ==
                poly_uop_cast(ctx, flag, POLY_INT8);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, boundary_index_reshape_preserves_shape) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf =
      poly_uop_placeholder(ctx, (int64_t[]){4}, 1, POLY_FLOAT32, 0, POLY_ADDR_GLOBAL, NULL, false);
  PolyUOp *coords[4];
  for (int i = 0; i < 4; i++)
    coords[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i));
  PolyUOp *stack = poly_uop_stack(ctx, coords, 4);
  PolyUOp *shape = poly_uop_reshape(ctx, stack, (int64_t[]){2, 2}, 2);
  PolyUOp *addr = poly_uop_index(ctx, buf, &shape, 1);
  ASSERT_TRUE(!poly_test_devectorizer2(ctx, addr));
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, addr, poly_arg_none());
  PolyUOp *out = poly_apply_devectorizer2_stage(ctx, load, (PolyRendererCaps){0});
  bool ok = out && out->op == POLY_OP_RESHAPE && poly_uop_ndim(ctx, out) == 2 &&
            out->src[1] == shape->src[1];
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, local_stages_partition_only_by_live_thread_ranges) {
  PolyCtx *ctx = poly_ctx_new();
  int next = 7;
  bool ok = true;
  PolyUOp *loop = poly_uop_range(ctx, 3, 1, POLY_AXIS_LOOP);
  for (int axis = 0; axis < 3; axis++) {
    PolyUOp *thread = poly_uop_range(
        ctx, 4, 0, (PolyAxisType[]){POLY_AXIS_WARP, POLY_AXIS_LOCAL, POLY_AXIS_LOOP}[axis]
    );
    PolyUOp *value = poly_uop_cast(ctx, poly_uop_alu2(ctx, POLY_OP_ADD, thread, loop), POLY_INT32);
    for (int reg = 0; reg < 2; reg++) {
      PolyAddrSpace space = reg ? POLY_ADDR_REG : POLY_ADDR_LOCAL;
      PolyUOp *stage = poly_uop2(
          ctx, POLY_OP_STAGE, POLY_INT32, value, loop, poly_arg_bufferize_opts(NULL, space, false)
      );
      PolyUOp *out = poly_test_add_local_buffers(ctx, stage, &next);
      bool shared = !reg && axis < 2;
      if (!out || poly_uop_ndim(ctx, out) != 1 || poly_uop_max_shape_dims(ctx, out)[0] != 3) {
        ok = false;
        continue;
      }
      int n = 0, stores = 0, ends = 0;
      PolyUOp **topo = poly_uop_toposort_alloc(ctx, out, &n);
      for (int i = 0; i < n; i++) {
        PolyUOp *node = topo[i];
        if (node->op == POLY_OP_BUFFER)
          stores += poly_uop_max_shape_dims(ctx, node)[0] == (shared ? 12 : 3);
        if (node->op == POLY_OP_END) ends += node->n_src == 2 && node->src[1] == loop;
      }
      poly_uop_toposort_free(topo);
      ok &= stores == 1 && ends == 1 &&
            (!shared || (out->op == POLY_OP_INDEX && out->src[1] == thread));
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, local_buffers_canonicalize_each_allocation_once) {
  PolyCtx *ctx = poly_ctx_new();
  int next = 7;
  PolyUOp *dev = poly_device_uop(ctx, POLY_DEVICE_CPU);
  PolyUOp *x = poly_uop_alloc(ctx, dev, 23, POLY_INT32, 44);
  PolyUOp *y = poly_uop_alloc(ctx, dev, 23, POLY_INT32, 45);
  PolyUOp *out =
      poly_test_add_local_buffers(ctx, poly_uop_sink(ctx, (PolyUOp *[]){x, y, x}, 3), &next);
  bool ok = out && out->n_src == 3 && out->src[0] == out->src[2] && out->src[0] != out->src[1] &&
            next == 9;
  for (int i = 0; ok && i < 2; i++) {
    PolyUOp *u = out->src[i];
    ok = u->op == POLY_OP_BUFFER && poly_dtype_eq(u->dtype, POLY_INT32) && u->src[0] == x->src[0] &&
         (u->arg.param->slot == 7 || u->arg.param->slot == 8) && !u->arg.param->bind_on_realize;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, boundary_scalar_local_uses_storage_dtype_and_distinct_slots) {
  PolyCtx *ctx = poly_ctx_new();
  int next_slot = 0;
  bool ok = true;
  for (int i = 0; i < 2; i++) {
    PolyUOp *value = poly_uop0(
        ctx, POLY_OP_CONST, i ? POLY_FLOAT32 : POLY_WEAKINT,
        i ? poly_arg_float(2.0) : poly_arg_int(7)
    );
    PolyUOp *stage = poly_uop1(
        ctx, POLY_OP_STAGE, value->dtype, value,
        poly_arg_bufferize_opts(NULL, POLY_ADDR_LOCAL, false)
    );
    PolyUOp *out = poly_test_add_local_buffers(ctx, stage, &next_slot);
    ok = ok && out && out->op == POLY_OP_AFTER && out->n_src == 2;
    if (!ok) break;
    PolyUOp *buf = out->src[0], *store = out->src[1];
    ok = poly_dtype_eq(out->dtype, buf->dtype) && poly_uop_ndim(ctx, out) == 1 &&
         buf->arg.kind == POLY_ARG_PARAM && buf->arg.param->slot == i &&
         store->op == POLY_OP_STORE && store->src[0]->op == POLY_OP_INDEX &&
         poly_dtype_eq(store->src[0]->dtype, buf->dtype);
  }
  ok = ok && next_slot == 2;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, devectorizer2_mops_removes_index_of_expanded_scalar) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Current schedule/rangeify.py:41-47 and codegen/__init__.py:145-153:
   * indexing the injected axis of EXPAND(scalar, (3,)) maps to INDEX(scalar),
   * then devectorizer2 removes the empty INDEX. */
  PolyUOp *scalar = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(7));
  PolyUOp *expanded = poly_uop_expand(ctx, scalar, (int64_t[]){3}, 1);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *indexed = poly_uop_index(ctx, expanded, &one, 1);
  ASSERT_NOT_NULL(indexed);
  ASSERT_INT_EQ(indexed->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(indexed->src[0]->op, POLY_OP_EXPAND);

  PolyUOp *rewritten =
      poly_apply_devectorizer2_stage(ctx, indexed, (PolyRendererCaps){.max_vec_width = 1});
  ASSERT_PTR_EQ(rewritten, scalar);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, devectorizer2_normalizes_wmma_sources_to_stack) {
  /* Current do_stack_wmma indexes every non-STACK source into scalar lanes
   * before renderer lowering (tinygrad/codegen/__init__.py:132-140). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a_lanes[] = {
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(1.0)),
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(2.0)),
  };
  PolyUOp *b_lanes[] = {
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(3.0)),
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(4.0)),
  };
  PolyUOp *c_lanes[] = {
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0)),
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0)),
  };
  PolyUOp *stacks[] = {
      poly_uop_stack(ctx, a_lanes, 2),
      poly_uop_stack(ctx, b_lanes, 2),
      poly_uop_stack(ctx, c_lanes, 2),
  };
  PolyUOp *src[3];
  int64_t perm[] = {1, 0};
  for (int i = 0; i < 3; i++) {
    PolyUOp *matrix = poly_uop_reshape(ctx, stacks[i], (int64_t[]){1, 2}, 2);
    src[i] = poly_uop_reshape(ctx, poly_uop_permute(ctx, matrix, perm, 2), (int64_t[]){2}, 1);
    ASSERT_INT_EQ(src[i]->op, POLY_OP_RESHAPE);
  }
  int dims[] = {2, 2, 2}, n_axes[] = {0, 0, 0};
  PolyUOp *wmma = poly_uop(
      ctx, POLY_OP_WMMA, POLY_FLOAT32, src, 3,
      poly_arg_tensor_core(dims, POLY_FLOAT16, "AMD", 64, NULL, n_axes, false)
  );
  PolyUOp *out = poly_apply_devectorizer2_stage(ctx, wmma, (PolyRendererCaps){.max_vec_width = 1});
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->op, POLY_OP_WMMA);
  for (int i = 0; i < 3; i++) {
    ASSERT_INT_EQ(out->src[i]->op, POLY_OP_STACK);
    ASSERT_INT_EQ(out->src[i]->n_src, 2);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, devectorizer2_composes_complete_pm_mops_like_current_tinygrad) {
  /* Current devectorizer2 composes schedule/rangeify.py::pm_mops, so movement
   * is moved outside AFTER before later movement cleanup and scalarization. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *base = poly_test_buffer(ctx, POLY_FLOAT32, 6);
  PolyUOp *movement = poly_uop_reshape(ctx, base, (int64_t[]){2, 3}, 2);
  PolyUOp *effect = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *after_src[] = {movement, effect};
  PolyUOp *after = poly_uop(ctx, POLY_OP_AFTER, movement->dtype, after_src, 2, poly_arg_none());

  PolyUOp *rewritten =
      poly_apply_devectorizer2_stage(ctx, after, (PolyRendererCaps){.max_vec_width = 1});
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_RESHAPE);
  ASSERT_INT_EQ(rewritten->n_src, 2);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_AFTER);
  ASSERT_PTR_EQ(rewritten->src[0]->src[0], base);
  ASSERT_PTR_EQ(rewritten->src[0]->src[1], effect);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, invalid_broadcast_preserves_shape_before_devectorization) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *valid = poly_uop_const(ctx, poly_arg_bool(true), POLY_BOOL);
  PolyUOp *all = poly_uop_stack(ctx, (PolyUOp *[]){invalid, invalid}, 2);
  PolyUOp *mixed = poly_uop_stack(ctx, (PolyUOp *[]){invalid, valid}, 2);
  PolyUOp *out = poly_pm_rewrite(poly_symbolic_simple(), ctx, all);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->op, POLY_OP_EXPAND);
  ASSERT_PTR_EQ(poly_uop_base(out), invalid);
  ASSERT_INT_EQ(poly_uop_numel(ctx, out), 2);
  ASSERT_TRUE(!poly_pm_rewrite(poly_symbolic_simple(), ctx, mixed));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, devectorizer2_preserves_all_invalid_reshaped_lanes) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_FLOAT32, 6, 0, POLY_ADDR_GLOBAL);
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *coords[] = {invalid, invalid, invalid, invalid, invalid, invalid};
  PolyUOp *stack = poly_uop_stack(ctx, coords, 6);
  PolyUOp *shape = poly_uop_reshape(ctx, stack, (int64_t[]){2, 3}, 2);
  PolyUOp *indexed = poly_uop_index(ctx, buf, &shape, 1);
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, indexed, poly_arg_none());
  PolyUOp *out = poly_apply_devectorizer2_stage(ctx, load, (PolyRendererCaps){.max_vec_width = 1});
  ASSERT_NOT_NULL(out);
  PolyShape dims = poly_uop_max_shape_cached(ctx, out);
  ASSERT_INT_EQ(dims.ndim, 2);
  ASSERT_INT_EQ(dims.dims[0], 2);
  ASSERT_INT_EQ(dims.dims[1], 3);
  int count = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &count);
  for (int i = 0; i < count; i++)
    ASSERT_TRUE(topo[i]->op != POLY_OP_LOAD && topo[i]->op != POLY_OP_INDEX);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, devectorizer2_indexes_reshaped_stack_into_distinct_memory_lanes) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  /* Each lane must reach memory coalescing with its own address. */
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_FLOAT32, 4, 0, POLY_ADDR_GLOBAL);
  PolyUOp *coords[4];
  for (int i = 0; i < 4; i++)
    coords[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(i));
  PolyUOp *stack = poly_uop_stack(ctx, coords, 4);
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *reshaped = poly_uop_reshape_symbolic(ctx, stack, &shape, 1);
  PolyUOp *indexed = poly_uop_index(ctx, buf, &reshaped, 1);
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, indexed, poly_arg_none());

  PolyUOp *rewritten =
      poly_apply_devectorizer2_stage(ctx, load, (PolyRendererCaps){.max_vec_width = 1});
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  bool seen[4] = {false, false, false, false};
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_INDEX || u->n_src != 2 || u->src[0] != buf ||
        u->src[1]->op != POLY_OP_CONST || u->src[1]->arg.kind != POLY_ARG_INT)
      continue;
    if (u->src[1]->arg.i >= 0 && u->src[1]->arg.i < 4) seen[u->src[1]->arg.i] = true;
  }
  for (int i = 0; i < 4; i++)
    ASSERT_TRUE(seen[i]);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_local_preserves_group_range_replacement_metadata) {
  /* In v0.15 fix_group_for_reduce changes only the axis type and leading
   * identifier. The weak loop must index the exact shared stage. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  PolyUOp *group_srcs[1] = {bound};
  PolyUOp *group = poly_uop_tagged_arg(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, group_srcs, 1,
      poly_arg_range_ex(7, POLY_AXIS_GROUP_REDUCE, (int64_t[]){4, 9}, 2), 23,
      poly_arg_str("group-range")
  );
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, group, poly_arg_none());
  PolyUOp *reduce_srcs[2] = {value, group};
  PolyUOp *reduce =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, reduce_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, reduce, poly_arg_none());
  PolyUOp *grouped = poly_apply_pm_reduce(ctx, sink);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, grouped, &n_topo);
  PolyUOp *final_range = NULL;
  int n_reduce = 0, n_stage = 0;
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    n_reduce += u->op == POLY_OP_REDUCE;
    n_stage += u->op == POLY_OP_STAGE;
    if (u->op == POLY_OP_STAGE) {
      char *text = poly_uop_str(u);
      ASSERT_NOT_NULL(text);
      bool local =
          strstr(text, "StageOpts(device=None, addrspace=AddrSpace.LOCAL, removable=False)") !=
          NULL;
      free(text);
      ASSERT_TRUE(local);
      ASSERT_INT_EQ(u->n_src, 2);
      ASSERT_PTR_EQ(u->src[1], group);
    }
    if (u->op == POLY_OP_RANGE && poly_range_axis_type(u->arg) == POLY_AXIS_WEAK &&
        poly_range_axis_id(u->arg) == 107) {
      final_range = u;
    }
  }
  ASSERT_INT_EQ(n_reduce, 0);
  ASSERT_INT_EQ(n_stage, 1);
  ASSERT_NOT_NULL(final_range);
  ASSERT_TRUE(poly_dtype_eq(final_range->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(final_range->n_src, 1);
  ASSERT_PTR_EQ(final_range->src[0], bound);
  ASSERT_TRUE(
      poly_arg_eq(final_range->arg, poly_arg_range_ex(107, POLY_AXIS_WEAK, (int64_t[]){4, 9}, 2))
  );
  ASSERT_INT_EQ(final_range->tag, 23);
  ASSERT_TRUE(final_range->tag_arg.kind == POLY_ARG_STRING);
  ASSERT_STR_EQ(final_range->tag_arg.str, "group-range");

  bool direct_index_coordinate = false;
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_INDEX && u->n_src >= 2 && u->src[1] == final_range) {
      direct_index_coordinate = true;
      break;
    }
  }
  ASSERT_TRUE(direct_index_coordinate);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, grouped_reduce_keeps_non_group_loops_beyond_tensor_rank) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *src[POLY_MAX_DIMS + 3];
  src[1] = poly_uop_range(ctx, 2, 0, POLY_AXIS_GROUP_REDUCE);
  PolyUOp *value = poly_uop_cast(ctx, src[1], POLY_INT32);
  for (int i = 2; i < POLY_MAX_DIMS + 3; i++) {
    src[i] = poly_uop_range(ctx, 2, i - 1, POLY_AXIS_REDUCE);
    value = poly_uop2(
        ctx, POLY_OP_ADD, POLY_INT32, value, poly_uop_cast(ctx, src[i], POLY_INT32), poly_arg_none()
    );
  }
  src[0] = value;
  PolyUOp *red = poly_uop(
      ctx, POLY_OP_REDUCE, POLY_INT32, src, POLY_MAX_DIMS + 3, poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *out = poly_apply_pm_reduce(ctx, poly_uop_sink(ctx, &red, 1));
  ASSERT_NOT_NULL(out);
  int n = 0, stages = 0, partial_ends = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, out, &n);
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_STAGE) {
      stages++;
      ASSERT_INT_EQ(u->n_src, 2);
      ASSERT_PTR_EQ(u->src[1], src[1]);
    }
    if (u->op == POLY_OP_END && u->n_src == POLY_MAX_DIMS + 2) partial_ends++;
  }
  ASSERT_INT_EQ(stages, 1);
  ASSERT_INT_EQ(partial_ends, 1);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, grouped_reduce_consumes_horizontal_axes_only_once) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *group = poly_uop_range(ctx, 4, 7, POLY_AXIS_GROUP_REDUCE);
  PolyUOp *x = poly_uop_cast(ctx, group, POLY_FLOAT32);
  PolyUOp *lanes[] = {
      poly_uop_alu2(ctx, POLY_OP_ADD, x, poly_uop_const_float(ctx, 1)),
      poly_uop_alu2(ctx, POLY_OP_ADD, x, poly_uop_const_float(ctx, 2))};
  PolyUOp *stack = poly_uop_stack(ctx, lanes, 2);
  PolyUOp *reduce_src[] = {stack, group};
  PolyUOp *reduce =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, reduce_src, 2, poly_arg_reduce(POLY_OP_ADD, 1));
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *idx = poly_uop_index(ctx, out, &zero, 1);
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, reduce, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "horizontal_group");
  PolyUOp *lowered = poly_apply_pm_reduce(ctx, sink);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, lowered, &n_topo);
  ASSERT_NOT_NULL(topo);
  int reductions = count_lin_ops(topo, n_topo, POLY_OP_REDUCE);
  poly_uop_toposort_free(topo);
  ASSERT_INT_EQ(reductions, 0);
  int n = 0;
  PolyUOp **lin = poly_linearize_webgpu(ctx, sink, &n);
  ASSERT_NOT_NULL(lin);
  char *source = poly_render_wgsl(ctx, lin, n, "horizontal_group");
  ASSERT_NOT_NULL(source);
  ASSERT_NOT_NULL(strstr(source, "workgroupBarrier"));
  free(source);
#ifdef POLY_HAS_CUDA
  if (poly_cuda_available()) {
    source = poly_render_cuda(ctx, lin, n, "horizontal_group", 4);
    ASSERT_NOT_NULL(source);
    PolyCudaProgram *program = poly_compile_cuda(source, "horizontal_group");
    ASSERT_NOT_NULL(program);
    unsigned long long device = poly_cuda_alloc(sizeof(float));
    ASSERT_TRUE(device != 0);
    void *args[] = {&device};
    ASSERT_INT_EQ(poly_cuda_launch(program, args, 1, 1, 1, 1, 4, 1, 1), 0);
    ASSERT_INT_EQ(poly_cuda_sync(), 0);
    float result = 0;
    ASSERT_INT_EQ(poly_cuda_copy_dtoh(&result, device, sizeof(result)), 0);
    poly_cuda_free(device);
    poly_cuda_program_destroy(program);
    free(source);
    ASSERT_FLOAT_EQ(result, 24.0, 0.0);
  }
#endif
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, reduce_local_is_unbounded_and_preserves_ancestor_metadata) {
  /* Tinygrad 2026-08-22/a9069c177a9d pm_reduce_local is one unrestricted
   * graph_rewrite. More than 32 matches or 64 ancestor sources must not alter
   * source order, metadata, or nested-rewrite closure. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  PolyUOp *group =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(7, POLY_AXIS_GROUP_REDUCE));
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, group, poly_arg_none());
  PolyUOp *reduce_srcs[2] = {value, group};
  PolyUOp *reduce =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, reduce_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));

  PolyUOp *wide_srcs[70];
  wide_srcs[0] = reduce;
  for (int i = 1; i < 70; i++)
    wide_srcs[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(i));
  PolyUOp *wide = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, wide_srcs, 70, poly_arg_none());
  PolyUOp *wide_out = poly_apply_pm_reduce(ctx, wide);
  ASSERT_NOT_NULL(wide_out);
  ASSERT_INT_EQ(wide_out->n_src, 70);
  for (int i = 1; i < 70; i++)
    ASSERT_PTR_EQ(wide_out->src[i], wide_srcs[i]);

  PolyUOp *many_reduces[33];
  for (int i = 0; i < 33; i++) {
    PolyUOp *range = poly_uop1(
        ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(1000 + i, POLY_AXIS_GROUP_REDUCE)
    );
    PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, range, poly_arg_none());
    PolyUOp *srcs[2] = {cast, range};
    many_reduces[i] = poly_uop_tagged_arg(
        ctx, POLY_OP_REDUCE, POLY_FLOAT32, srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0),
        (uint64_t)(100 + i), poly_arg_none()
    );
  }
  PolyUOp *many = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, many_reduces, 33, poly_arg_none());
  PolyUOp *many_out = poly_apply_pm_reduce(ctx, many);
  ASSERT_NOT_NULL(many_out);
  ASSERT_INT_EQ(many_out->n_src, 33);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, many_out, &n_topo);
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_REDUCE) continue;
    for (int j = 1; j < u->n_src; j++) {
      ASSERT_FALSE(
          u->src[j]->op == POLY_OP_RANGE &&
          poly_range_axis_type(u->src[j]->arg) == POLY_AXIS_GROUP_REDUCE
      );
    }
  }

  PolyUOp *wrapped = poly_uop_tagged_arg(
      ctx, POLY_OP_NEG, POLY_FLOAT32, &reduce, 1, poly_arg_none(), 77, poly_arg_str("must-survive")
  );
  PolyUOp *tagged = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, wrapped, poly_arg_none());
  PolyUOp *tagged_out = poly_apply_pm_reduce(ctx, tagged);
  ASSERT_NOT_NULL(tagged_out);
  ASSERT_INT_EQ(tagged_out->n_src, 1);
  ASSERT_INT_EQ(tagged_out->src[0]->tag, 77);
  ASSERT_INT_EQ(tagged_out->src[0]->tag_arg.kind, POLY_ARG_STRING);
  ASSERT_STR_EQ(tagged_out->src[0]->tag_arg.str, "must-survive");

  /* graph_rewrite visits children before rebuilding/matching their parent.
   * The aggregate substitution must therefore also rewrite a grouped child
   * reachable only through the replacement constructed for a grouped parent. */
  PolyUOp *inner_range = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(2000, POLY_AXIS_GROUP_REDUCE)
  );
  PolyUOp *inner_cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, inner_range, poly_arg_none());
  PolyUOp *inner_srcs[2] = {inner_cast, inner_range};
  PolyUOp *inner =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, inner_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *outer_range = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(2001, POLY_AXIS_GROUP_REDUCE)
  );
  PolyUOp *outer_cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, outer_range, poly_arg_none());
  PolyUOp *outer_value =
      poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, inner, outer_cast, poly_arg_none());
  PolyUOp *outer_srcs[2] = {outer_value, outer_range};
  PolyUOp *outer =
      poly_uop(ctx, POLY_OP_REDUCE, POLY_FLOAT32, outer_srcs, 2, poly_arg_reduce(POLY_OP_ADD, 0));
  PolyUOp *nested = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, outer, poly_arg_none());
  PolyUOp *nested_out = poly_apply_pm_reduce(ctx, nested);
  ASSERT_NOT_NULL(nested_out);
  int n_nested = 0;
  PolyUOp **nested_topo = poly_uop_toposort(ctx, nested_out, &n_nested);
  for (int i = 0; i < n_nested; i++) {
    PolyUOp *u = nested_topo[i];
    if (u->op != POLY_OP_REDUCE) continue;
    for (int j = 1; j < u->n_src; j++) {
      ASSERT_FALSE(
          u->src[j]->op == POLY_OP_RANGE &&
          poly_range_axis_type(u->src[j]->arg) == POLY_AXIS_GROUP_REDUCE
      );
    }
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, add_gpudims_group_reduce_after_source_becomes_lidx) {
  /* tinygrad gpudims.py substitutes GROUP_REDUCE axes as local workitem
   * indices. It only skips AxisType.REDUCE. Polygrad must not infer "serial
   * reduce" from accumulator AFTER source lists, because group-reduce ranges can
   * appear there as input-context ranges and still need to become lidxN. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(256));
  PolyUOp *group_range = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(1000, POLY_AXIS_GROUP_REDUCE)
  );
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyParamArg reg_arg = {.slot = 0, .addrspace = POLY_ADDR_REG};
  PolyUOp *acc = poly_uop1(ctx, POLY_OP_BUFFER, POLY_FLOAT32, one, poly_arg_param(&reg_arg));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, acc, zero, poly_arg_none());
  PolyUOp *init = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, idx0,
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0)), poly_arg_none()
  );
  PolyUOp *after_srcs[3] = {acc, init, group_range};
  PolyUOp *after = poly_uop(ctx, POLY_OP_AFTER, POLY_FLOAT32, after_srcs, 3, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, after, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx1, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &load, 1, "group_reduce");

  PolyUOp *rewritten = poly_add_gpudims(ctx, sink);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);

  ASSERT_INT_EQ(count_special_named(topo, n_topo, "lidx0"), 1);
  for (int i = 0; i < n_topo; i++) {
    ASSERT_FALSE(
        topo[i]->op == POLY_OP_RANGE && poly_arg_is_range(topo[i]->arg) &&
        poly_range_axis_type(topo[i]->arg) == POLY_AXIS_GROUP_REDUCE
    );
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, gpu_output_gate_matches_pinned_gpudims_gater_and_linear_cleanup) {
  /* Pinned tinygrad:
   *   gpudims.py:92-99       -> INDEX(buf, WHERE(gate, idx, Invalid))
   *   late/gater.py:15-17    -> STORE(INDEX(buf, idx), data, gate)
   *   codegen/__init__.py:152-174 -> IF / STORE / ENDIF lines. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(32));
  PolyUOp *local =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_GROUP_REDUCE));
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, zero, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, local, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, value, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "gated_store");

  PolyRendererCaps caps = {
      .has_mulacc = true,
      .has_int64 = true,
      .has_local = true,
      .global_max = {2147483647, 65535, 65535},
      .local_max = {1024, 1024, 64},
  };
  PolyUOp *gpudims = poly_add_gpudims_ex(ctx, sink, caps);
  ASSERT_NOT_NULL(gpudims);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, gpudims, &n_topo);
  PolyUOp *gpudims_store = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_STORE) gpudims_store = topo[i];
  ASSERT_NOT_NULL(gpudims_store);
  ASSERT_INT_EQ(gpudims_store->n_src, 2);
  PolyUOp *gpudims_idx = poly_as_index(gpudims_store->src[0]);
  ASSERT_NOT_NULL(gpudims_idx);
  ASSERT_INT_EQ(gpudims_idx->n_src, 2);
  ASSERT_INT_EQ(gpudims_idx->src[1]->op, POLY_OP_WHERE);
  ASSERT_TRUE(poly_dtype_is_int(gpudims_idx->src[1]->dtype));
  ASSERT_TRUE(poly_dtype_eq(gpudims_idx->src[1]->src[0]->dtype, POLY_BOOL));
  ASSERT_INT_EQ(gpudims_idx->src[1]->src[2]->arg.kind, POLY_ARG_INVALID);
  PolyUOp *gpudims_gate = gpudims_idx->src[1]->src[0];
  ASSERT_INT_EQ(gpudims_gate->op, POLY_OP_CMPEQ);
  ASSERT_INT_EQ(gpudims_gate->n_src, 2);
  ASSERT_TRUE(poly_dtype_is_index(gpudims_gate->src[0]->dtype));
  ASSERT_TRUE(poly_dtype_is_index(gpudims_gate->src[1]->dtype));
  ASSERT_INT_EQ(gpudims_gate->src[1]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(gpudims_gate->src[1]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(gpudims_gate->src[1]->arg.i, 0);
  ASSERT_TRUE(poly_type_verify_tensor(ctx, gpudims));

  PolyRewriteOpts opts = {
      .optimize = false,

      .caps = caps,
      .device = POLY_DEVICE_CUDA,
      .opt_policy = POLY_OPT_HEURISTIC,
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  PolyUOp *final_store = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (poly_dtype_is_index(topo[i]->dtype)) {
      ASSERT_INT_EQ(topo[i]->op, POLY_OP_CONST);
      ASSERT_INT_EQ(topo[i]->arg.kind, POLY_ARG_INT);
    }
    ASSERT_FALSE(topo[i]->op == POLY_OP_CONST && topo[i]->arg.kind == POLY_ARG_INVALID);
    if (topo[i]->op == POLY_OP_STORE) final_store = topo[i];
    if (topo[i]->op != POLY_OP_INDEX) continue;
    for (int j = 1; j < topo[i]->n_src; j++)
      ASSERT_TRUE(poly_dtype_is_int(topo[i]->src[j]->dtype));
  }
  ASSERT_NOT_NULL(final_store);
  ASSERT_INT_EQ(final_store->n_src, 3);
  ASSERT_TRUE(poly_dtype_eq(final_store->src[2]->dtype, POLY_BOOL));
  PolyUOp *final_idx = poly_as_index(final_store->src[0]);
  ASSERT_NOT_NULL(final_idx);
  ASSERT_INT_EQ(final_idx->n_src, 2);
  ASSERT_TRUE(poly_type_verify_program(ctx, rewritten));

  int n_linear = 0;
  PolyUOp **linear = poly_do_linearize(ctx, rewritten, &n_linear);
  ASSERT_NOT_NULL(linear);
  int if_count = 0, endif_count = 0, store_count = 0;
  for (int i = 0; i < n_linear; i++) {
    if (linear[i]->op == POLY_OP_IF) {
      if_count++;
      ASSERT_TRUE(i + 2 < n_linear);
      ASSERT_INT_EQ(linear[i + 1]->op, POLY_OP_STORE);
      ASSERT_INT_EQ(linear[i + 1]->n_src, 2);
      ASSERT_INT_EQ(linear[i + 2]->op, POLY_OP_ENDIF);
      ASSERT_PTR_EQ(linear[i + 2]->src[0], linear[i]);
    }
    if (linear[i]->op == POLY_OP_ENDIF) endif_count++;
    if (linear[i]->op == POLY_OP_STORE) {
      store_count++;
      ASSERT_INT_EQ(linear[i]->n_src, 2);
    }
  }
  ASSERT_INT_EQ(if_count, 1);
  ASSERT_INT_EQ(endif_count, 1);
  ASSERT_INT_EQ(store_count, 1);

  free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, casted_invalid_index_reaches_gater_and_control_flow) {
  /* Tinygrad 2026-08-22/a9069c177a9d uop/symbolic.py:74-78 and
   * codegen/late/gater.py:5-17 preserve a casted validity predicate until it
   * becomes STORE(gate), then IF/STORE/ENDIF in the linear program. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 2, 0);
  PolyUOp *bound = poly_uop_const_int(ctx, 2);
  PolyUOp *index = poly_uop1(ctx, POLY_OP_SPECIAL, POLY_WEAKINT, bound, poly_arg_str("gidx0"));
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *gate = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, index, zero, poly_arg_none());
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *masked =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, gate, index, invalid, poly_arg_none());
  PolyUOp *casted = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, masked, poly_arg_none());
  PolyUOp *out_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, casted, poly_arg_none());
  PolyUOp *one = poly_uop_const_float(ctx, 1.0);
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_index, one, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "casted_invalid_gate");

  PolyRewriteOpts opts = {
      .optimize = false,
      .caps =
          {
              .has_mulacc = true,
              .has_int64 = true,
              .has_local = true,
              .global_max = {2147483647, 65535, 65535},
              .local_max = {1024, 1024, 64},
          },
      .device = POLY_DEVICE_CUDA,
      .opt_policy = POLY_OPT_HEURISTIC,
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  PolyUOp *final_store = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_STORE) final_store = topo[i];
  ASSERT_NOT_NULL(final_store);
  ASSERT_INT_EQ(final_store->n_src, 3);
  ASSERT_TRUE(poly_dtype_eq(final_store->src[2]->dtype, POLY_BOOL));

  int n_linear = 0;
  PolyUOp **linear = poly_do_linearize(ctx, rewritten, &n_linear);
  ASSERT_NOT_NULL(linear);
  int if_count = 0, store_count = 0, endif_count = 0;
  for (int i = 0; i < n_linear; i++) {
    if_count += linear[i]->op == POLY_OP_IF;
    store_count += linear[i]->op == POLY_OP_STORE;
    endif_count += linear[i]->op == POLY_OP_ENDIF;
  }
  ASSERT_INT_EQ(if_count, 1);
  ASSERT_INT_EQ(store_count, 1);
  ASSERT_INT_EQ(endif_count, 1);

  free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, move_where_on_load_preserves_cast_and_existing_valid) {
  /* Tinygrad 2026-08-22/a9069c177a9d uop/symbolic.py:398-416 moves
   * the outer range clause into the existing invalid coordinate and keeps
   * or_casted around the rebuilt INDEX. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = program_param(ctx, POLY_INT32, 4, 0);
  PolyUOp *range = poly_uop1(
      ctx, POLY_OP_RANGE, POLY_WEAKINT, poly_uop_const_int(ctx, 4),
      poly_arg_range(0, POLY_AXIS_LOOP)
  );
  PolyUOp *old_gate =
      poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, range, poly_uop_const_int(ctx, 3), poly_arg_none());
  PolyUOp *coord = poly_uop3(
      ctx, POLY_OP_WHERE, POLY_WEAKINT, old_gate, range,
      poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid()), poly_arg_none()
  );
  PolyUOp *outer_gate =
      poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, range, poly_uop_const_int(ctx, 0), poly_arg_none());
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, buf, coord, poly_arg_none());
  PolyUOp *casted = poly_uop_cast(ctx, index, POLY_FLOAT32);
  PolyUOp *where = poly_uop3(
      ctx, POLY_OP_WHERE, POLY_FLOAT32, outer_gate, casted, poly_uop_const_float(ctx, 0.0),
      poly_arg_none()
  );
  PolyPatternMatcher *stage = poly_pm_concat(poly_sym(), poly_pm_move_where_on_load());
  PolyUOp *rewritten = poly_graph_rewrite(ctx, where, stage);
  /* The invalid lanes of INDEX read positive zero, even through a cast. */
  PolyUOp *neg = poly_uop_const_float(ctx, -0.0);
  for (int reverse = 0; reverse < 2; reverse++) {
    PolyUOp *signed_fill = poly_uop3(
        ctx, POLY_OP_WHERE, POLY_FLOAT32, outer_gate, reverse ? neg : casted,
        reverse ? casted : neg, poly_arg_none()
    );
    PolyUOp *kept = poly_graph_rewrite(ctx, signed_fill, stage);
    ASSERT_NOT_NULL(kept);
    ASSERT_INT_EQ(kept->op, POLY_OP_WHERE);
    ASSERT_PTR_EQ(kept->src[reverse ? 1 : 2], neg);
  }
  poly_pm_destroy(stage);

  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_CAST);
  ASSERT_INT_EQ(rewritten->n_src, 1);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(rewritten->src[0]->n_src, 2);
  PolyUOp *new_coord = rewritten->src[0]->src[1];
  ASSERT_INT_EQ(new_coord->op, POLY_OP_WHERE);
  ASSERT_INT_EQ(new_coord->n_src, 3);
  ASSERT_INT_EQ(new_coord->src[0]->op, POLY_OP_AND);
  ASSERT_PTR_EQ(new_coord->src[0]->src[0], old_gate);
  ASSERT_PTR_EQ(new_coord->src[0]->src[1], outer_gate);
  ASSERT_PTR_EQ(new_coord->src[1], range);
  ASSERT_INT_EQ(new_coord->src[2]->arg.kind, POLY_ARG_INVALID);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, late_gater_keeps_effects_inside_combined_predicate) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *i = poly_uop1(
      ctx, POLY_OP_SPECIAL, POLY_WEAKINT, poly_uop_const_int(ctx, 8), poly_arg_str("gidx0")
  );
  PolyUOp *a = poly_uop_alu2(ctx, POLY_OP_CMPLT, i, poly_uop_const_int(ctx, 4));
  PolyUOp *b = poly_uop_alu2(ctx, POLY_OP_CMPNE, i, poly_uop_const_int(ctx, 1));
  PolyUOp *bad = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *masked = poly_uop3(ctx, POLY_OP_WHERE, i->dtype, a, i, bad, poly_arg_none());
  PolyUOp *effect = poly_uop_sink1(ctx, poly_uop_const_int(ctx, 5));
  PolyUOp *ordered = poly_uop_after(ctx, masked, effect);
  PolyUOp *both = poly_uop3(ctx, POLY_OP_WHERE, i->dtype, b, ordered, bad, poly_arg_none());
  PolyUOp *out = poly_graph_rewrite(ctx, both, poly_pm_move_gates_from_index());
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->op, POLY_OP_WHERE);
  ASSERT_PTR_EQ(out->src[0], poly_uop_alu2(ctx, POLY_OP_AND, b, a));
  ASSERT_PTR_EQ(out->src[1], poly_uop_after(ctx, i, effect));
  ASSERT_PTR_EQ(out->src[2], bad);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, late_gater_vector_alternatives_have_no_movement_ops) {
  /* Invalid must survive through gate propagation. After lowering, the
   * alternative must be a flat STACK, never an EXPAND. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 8, 0);
  PolyUOp *range = poly_uop_range(ctx, 2, 0, POLY_AXIS_LOOP);
  PolyUOp *gate =
      poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, range, poly_uop_const_int(ctx, 0), poly_arg_none());
  PolyUOp *idx = poly_uop3(
      ctx, POLY_OP_WHERE, POLY_WEAKINT, gate, poly_uop_const_int(ctx, 0),
      poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL), poly_arg_none()
  );
  bool correct = true;
  for (int width = 1; width <= 4; width += 3) {
    PolyUOp *address = width == 1 ? poly_uop_index(ctx, buf, &idx, 1)
                                  : poly_uop3(
                                        ctx, POLY_OP_SHRINK, POLY_FLOAT32, buf, idx,
                                        poly_uop_const_int(ctx, width), poly_arg_none()
                                    );
    PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, address, poly_arg_none());
    PolyUOp *out = poly_graph_rewrite(ctx, load, poly_pm_move_gates_from_index());
    for (int invalid_alt = 0; invalid_alt < 2; invalid_alt++) {
      if (invalid_alt) {
        PolyUOp *where = poly_uop3(
            ctx, POLY_OP_WHERE, POLY_FLOAT32, gate, out,
            poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL), poly_arg_none()
        );
        ASSERT_PTR_EQ(poly_graph_rewrite(ctx, where, poly_pm_move_gates_from_index()), where);
        PolyUOp *final = poly_graph_rewrite(ctx, where, poly_pm_remove_invalid());
        ASSERT_NOT_NULL(final);
        ASSERT_INT_EQ(final->op, POLY_OP_WHERE);
        ASSERT_PTR_EQ(final->src[0], gate);
        ASSERT_PTR_EQ(final->src[1], out);
        ASSERT_PTR_EQ(final->src[2], out->src[1]);
      }
      if (!out || out->op != POLY_OP_LOAD || out->n_src != 3) {
        correct = false;
        break;
      }
      correct &= out->src[2] == gate && out->src[0]->src[1] == poly_uop_const_int(ctx, 0);
      PolyUOp *alt = out->src[1];
      if (width == 4) {
        if (alt->op != POLY_OP_STACK || alt->n_src != 4) {
          correct = false;
          break;
        }
        for (int i = 1; i < 4; i++)
          correct &= alt->src[i] == alt->src[0];
        alt = alt->src[0];
      }
      correct &= alt->op == POLY_OP_CONST && poly_dtype_eq(alt->dtype, POLY_FLOAT32) &&
                 alt->arg.kind == POLY_ARG_FLOAT && alt->arg.f == 0.0;
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(codegen, late_gater_merges_where_into_existing_load_gate) {
  /* Tinygrad 2026-08-22/a9069c177a9d codegen/late/gater.py:5-21 turns
   * gate.where(LOAD(idx, zero, gate), alt) into LOAD(idx, alt, gate). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, buf, zero, poly_arg_none());
  PolyUOp *var = poly_uop1(
      ctx, POLY_OP_SPECIAL, POLY_WEAKINT, poly_uop_const_int(ctx, 2), poly_arg_str("gidx0")
  );
  PolyUOp *gate = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, var, zero, poly_arg_none());
  PolyUOp *load_src[3] = {idx, poly_uop_const_float(ctx, 0.0), gate};
  PolyUOp *load = poly_uop(ctx, POLY_OP_LOAD, POLY_FLOAT32, load_src, 3, poly_arg_none());
  PolyUOp *alt = poly_uop_const_float(ctx, 7.0);
  PolyUOp *where = poly_uop3(ctx, POLY_OP_WHERE, POLY_FLOAT32, gate, load, alt, poly_arg_none());

  PolyUOp *rewritten = poly_graph_rewrite(ctx, where, poly_pm_move_gates_from_index());
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_LOAD);
  ASSERT_INT_EQ(rewritten->n_src, 3);
  ASSERT_PTR_EQ(rewritten->src[0], idx);
  ASSERT_INT_EQ(rewritten->src[1]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(rewritten->src[1]->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(rewritten->src[1]->arg.kind, POLY_ARG_FLOAT);
  ASSERT_FLOAT_EQ(rewritten->src[1]->arg.f, 7.0, 0.0);
  ASSERT_PTR_EQ(rewritten->src[2], gate);

  PolyUOp *not_gate = poly_uop2(
      ctx, POLY_OP_CMPNE, POLY_BOOL, gate, poly_uop_const_typed(ctx, POLY_BOOL, 1.0),
      poly_arg_none()
  );
  /* The fallback belongs to the result type. Moving it below a cast
   * through an integer LOAD would round 1.5 to 1. */
  PolyUOp *int_src[] = {idx, poly_uop_const_typed(ctx, POLY_INT32, 0), gate};
  PolyUOp *int_load = poly_uop(ctx, POLY_OP_LOAD, POLY_INT32, int_src, 3, poly_arg_none());
  PolyUOp *cast = poly_uop_cast(ctx, int_load, POLY_FLOAT32);
  PolyUOp *fill = poly_uop_const_typed(ctx, POLY_FLOAT32, 1.5);
  PolyUOp *padded = poly_uop3(ctx, POLY_OP_WHERE, POLY_FLOAT32, gate, cast, fill, poly_arg_none());
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, padded, poly_pm_move_gates_from_index()), padded);

  PolyUOp *reverse_load_src[3] = {idx, poly_uop_const_float(ctx, 0.0), not_gate};
  PolyUOp *reverse_load =
      poly_uop(ctx, POLY_OP_LOAD, POLY_FLOAT32, reverse_load_src, 3, poly_arg_none());
  PolyUOp *reverse =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_FLOAT32, gate, alt, reverse_load, poly_arg_none());
  rewritten = poly_graph_rewrite(ctx, reverse, poly_pm_move_gates_from_index());
  /* v0.15 only folds an immediate load with the identical predicate.
   * The inverse gate and its distinct true value must both survive. */
  ASSERT_PTR_EQ(rewritten, reverse);
  ASSERT_PTR_EQ(rewritten->src[1], alt);
  ASSERT_PTR_EQ(rewritten->src[2]->src[2], not_gate);
  ASSERT_FLOAT_EQ(rewritten->src[1]->arg.f, 7.0, 0.0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, late_gater_only_ungates_coordinates_with_the_same_predicate) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *special = poly_uop1(
      ctx, POLY_OP_SPECIAL, POLY_WEAKINT, poly_uop_const_int(ctx, 2), poly_arg_str("gidx0")
  );
  PolyUOp *gate = poly_uop2(
      ctx, POLY_OP_CMPNE, POLY_BOOL, special, poly_uop_const_int(ctx, 0), poly_arg_none()
  );
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *coords[3];
  for (int i = 0; i < 3; i++) {
    PolyUOp *coord = poly_uop_const_int(ctx, i);
    coords[i] = poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, gate, coord, invalid, poly_arg_none());
  }
  PolyUOp *index_src[4] = {buf, coords[0], coords[1], coords[2]};
  PolyUOp *index = poly_uop(ctx, POLY_OP_INDEX, POLY_FLOAT32, index_src, 4, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, index, poly_arg_none());

  PolyUOp *rewritten = poly_graph_rewrite(ctx, load, poly_pm_move_gates_from_index());
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_LOAD);
  ASSERT_INT_EQ(rewritten->n_src, 3);
  ASSERT_PTR_EQ(rewritten->src[2], gate);
  ASSERT_INT_EQ(rewritten->src[0]->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(rewritten->src[0]->n_src, 4);
  ASSERT_INT_EQ(rewritten->src[0]->src[1]->op, POLY_OP_CONST);
  for (int j = 0; j < 3; j++)
    ASSERT_PTR_EQ(rewritten->src[0]->src[j + 1], coords[j]->src[1]);

  PolyUOp *other = poly_uop_logical_not(ctx, gate);
  index_src[2] =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, other, special, invalid, poly_arg_none());
  PolyUOp *mixed = poly_uop_replace_src(ctx, index, index_src);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, mixed, poly_uop_const_float(ctx, 3.0), poly_arg_none()
  );
  rewritten = poly_graph_rewrite(ctx, store, poly_pm_move_gates_from_index());
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->n_src, 3);
  ASSERT_PTR_EQ(rewritten->src[2], gate);
  ASSERT_PTR_EQ(rewritten->src[0]->src[1], coords[0]->src[1]);
  ASSERT_PTR_EQ(rewritten->src[0]->src[2], index_src[2]);
  ASSERT_PTR_EQ(rewritten->src[0]->src[3], coords[2]->src[1]);

  PolyUOp *image_index_src[3] = {buf, coords[0], coords[1]};
  PolyUOp *image_index =
      poly_uop(ctx, POLY_OP_INDEX, POLY_FLOAT32, image_index_src, 3, poly_arg_none());
  PolyUOp *image_load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, image_index, poly_arg_none());
  rewritten = poly_graph_rewrite(ctx, image_load, poly_pm_move_gates_from_index());
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->n_src, 3);
  ASSERT_PTR_EQ(rewritten->src[2], gate);
  ASSERT_INT_EQ(rewritten->src[0]->n_src, 3);
  ASSERT_INT_EQ(rewritten->src[0]->src[1]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(rewritten->src[0]->src[2]->op, POLY_OP_CONST);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, late_gater_has_no_index_source_cap) {
  /* All 65 axes share the predicate. The matcher cannot assume an index rank. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *special = poly_uop1(
      ctx, POLY_OP_SPECIAL, POLY_WEAKINT, poly_uop_const_int(ctx, 2), poly_arg_str("gidx0")
  );
  PolyUOp *gate = poly_uop2(
      ctx, POLY_OP_CMPNE, POLY_BOOL, special, poly_uop_const_int(ctx, 0), poly_arg_none()
  );
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *index_src[66] = {buf};
  for (int i = 0; i < 65; i++) {
    index_src[i + 1] = poly_uop3(
        ctx, POLY_OP_WHERE, POLY_WEAKINT, gate, poly_uop_const_int(ctx, i), invalid, poly_arg_none()
    );
  }
  PolyUOp *index = poly_uop(ctx, POLY_OP_INDEX, POLY_FLOAT32, index_src, 66, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, index, poly_arg_none());

  PolyUOp *rewritten = poly_graph_rewrite(ctx, load, poly_pm_move_gates_from_index());
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->n_src, 3);
  ASSERT_PTR_EQ(rewritten->src[2], gate);
  ASSERT_INT_EQ(rewritten->src[0]->n_src, 66);
  ASSERT_INT_EQ(rewritten->src[0]->src[1]->op, POLY_OP_CONST);
  for (int i = 2; i < 66; i++)
    ASSERT_PTR_EQ(rewritten->src[0]->src[i], index_src[i]->src[1]);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, gpu_output_gate_tracks_each_missing_local_range) {
  /* Pinned tinygrad codegen/gpudims.py:92-99 gates the exact set difference
   * `local_dims - idx.ranges`. An output index can contain one ordinary LOCAL
   * range while omitting a GROUP_REDUCE range; only the omitted occurrence
   * may appear in the validity predicate. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *c5 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(5));
  PolyUOp *c4 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *c8 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *global =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, c5, poly_arg_range(1, POLY_AXIS_GLOBAL));
  PolyUOp *group =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, c8, poly_arg_range(2, POLY_AXIS_GROUP_REDUCE));
  PolyUOp *local =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, c4, poly_arg_range(3, POLY_AXIS_LOCAL));
  PolyUOp *out = poly_test_uop_param(ctx, POLY_FLOAT32, 20, 0, POLY_ADDR_GLOBAL);
  PolyUOp *coord = poly_uop2(
      ctx, POLY_OP_ADD, POLY_WEAKINT,
      poly_uop2(ctx, POLY_OP_MUL, POLY_WEAKINT, global, c4, poly_arg_none()), local, poly_arg_none()
  );
  PolyUOp *target = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, coord, poly_arg_none());
  PolyUOp *value = poly_uop2(
      ctx, POLY_OP_ADD, POLY_FLOAT32,
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, local, poly_arg_none()),
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, group, poly_arg_none()), poly_arg_none()
  );
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, target, value, poly_arg_none());
  PolyUOp *end_srcs[4] = {store, global, group, local};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_srcs, 4, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "missing_local");
  PolyRendererCaps caps = {
      .has_local = true,
      .global_max = {INT32_MAX, 65535, 65535},
      .local_max = {1024, 1024, 64},
  };

  PolyUOp *rewritten = poly_add_gpudims_ex(ctx, sink, caps);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_WHERE), 1);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_CMPEQ), 1);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_CMPNE), 0);

  PolyUOp *where = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_WHERE) where = topo[i];
  ASSERT_NOT_NULL(where);
  ASSERT_INT_EQ(where->src[0]->op, POLY_OP_CMPEQ);
  ASSERT_INT_EQ(where->src[0]->src[1]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(where->src[0]->src[1]->arg.i, 0);
  int n_gate = 0;
  PolyUOp **gate_topo = poly_uop_toposort(ctx, where->src[0], &n_gate);
  ASSERT_INT_EQ(count_special_named(gate_topo, n_gate, "lidx0"), 1);
  ASSERT_INT_EQ(count_special_named(gate_topo, n_gate, "lidx1"), 0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, gpu_output_gate_accepts_element_typed_index_like_tinygrad) {
  /* Current tinygrad/codegen/gpudims.py:92 checks idx.src[0].addrspace.
   * Scheduled storage uses shaped PARAM<element>, not a pointer DType. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  PolyUOp *local =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_GROUP_REDUCE));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyParamArg out_arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *out = poly_uop1(ctx, POLY_OP_PARAM, POLY_INT32, one, poly_arg_param(&out_arg));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, zero, poly_arg_none());
  ASSERT_TRUE(poly_program_memory_is(idx->src[0], POLY_ADDR_GLOBAL));
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, local, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx, value, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "gate");
  PolyRendererCaps caps = {
      .has_local = true,
      .global_max = {INT32_MAX, 65535, 65535},
      .local_max = {1024, 1024, 64},
  };

  PolyUOp *rewritten = poly_add_gpudims_ex(ctx, sink, caps);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_WHERE), 1);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_CMPEQ), 1);
  ASSERT_INT_EQ(count_lin_ops(topo, n_topo, POLY_OP_CMPNE), 0);
  PolyUOp *where = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_WHERE) where = topo[i];
  ASSERT_NOT_NULL(where);
  ASSERT_INT_EQ(where->src[0]->op, POLY_OP_CMPEQ);
  ASSERT_INT_EQ(where->src[0]->src[1]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(where->src[0]->src[1]->arg.i, 0);
  ASSERT_INT_EQ(where->n_src, 3);
  ASSERT_INT_EQ(where->src[2]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(where->src[2]->arg.kind, POLY_ARG_INVALID);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_index_dtype_preserves_rank10_index_sources) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_FLOAT32, -1, 0, POLY_ADDR_GLOBAL);

  PolyUOp *idx_srcs[11];
  idx_srcs[0] = buf;
  for (int i = 1; i < 11; i++)
    idx_srcs[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));

  PolyUOp *idx = poly_uop(ctx, POLY_OP_INDEX, POLY_FLOAT32, idx_srcs, 11, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx, poly_arg_none());
  PolyUOp *sink = poly_test_kernel_sink(ctx, &load, 1, "rank10_index");

  PolyUOp *rewritten = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(rewritten);

  int n = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n);
  bool saw_rank10_index = false;
  for (int i = 0; i < n; i++) {
    if (topo[i]->op != POLY_OP_INDEX || topo[i]->n_src != 11) continue;
    saw_rank10_index = true;
    for (int j = 1; j < topo[i]->n_src; j++)
      ASSERT_TRUE(poly_dtype_eq(topo[i]->src[j]->dtype, POLY_INT32));
  }
  ASSERT_TRUE(saw_rank10_index);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_image_coords_narrow_each_axis_without_moving_gates) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg arg = {.slot = 0, .dtype = POLY_FLOAT32, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *shape = poly_uop_static_shape_arg(ctx, (int64_t[]){2, 3, 4}, 3);
  PolyUOp *image = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&arg));
  PolyUOp *x =
      poly_uop_variable(ctx, "x", poly_arg_int(-11), poly_arg_int(13), POLY_INT64, 1, true);
  PolyUOp *gate =
      poly_uop_alu2(ctx, POLY_OP_CMPLT, x, poly_uop_const(ctx, poly_arg_int(4), POLY_INT64));
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *masked = poly_uop3(ctx, POLY_OP_WHERE, POLY_INT64, gate, x, invalid, poly_arg_none());
  PolyUOp *narrow = poly_uop_cast(ctx, x, POLY_INT32);
  PolyUOp *valid =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_INT32, gate, narrow, invalid, poly_arg_none());
  for (int axis = 0; axis < 2; axis++) {
    PolyUOp *coords[] = {x, x};
    coords[axis] = masked;
    PolyUOp *idx = poly_uop_index(ctx, image, coords, 2);
    PolyUOp *out = poly_graph_rewrite(ctx, idx, poly_pm_lower_weak());
    ASSERT_NOT_NULL(out);
    ASSERT_PTR_EQ(out->src[1 + axis], valid);
    ASSERT_PTR_EQ(out->src[2 - axis], narrow);
    ASSERT_TRUE(poly_uop_is_image_shape(ctx, out->src[0]));
    ASSERT_INT_EQ(out->src[0]->arg.param->slot, 0);
  }
  PolyUOp *flat = program_param(ctx, POLY_FLOAT32, 24, 0);
  PolyUOp *index = poly_uop_index(ctx, flat, &x, 1);
  PolyUOp *out = poly_graph_rewrite(ctx, index, poly_pm_lower_weak());
  ASSERT_NOT_NULL(out);
  ASSERT_PTR_EQ(out->src[1], x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_const_takes_its_width_at_the_consumer) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *lit = poly_uop_const_int(ctx, 7);
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, lit, poly_pm_lower_weak()), lit);
  PolyUOp *pair = poly_uop_sink_n(ctx, (PolyUOp *[]){lit, lit}, 2);
  PolyUOp *out = poly_graph_rewrite(ctx, pair, poly_pm_lower_weak());
  ASSERT_NOT_NULL(out);
  ASSERT_PTR_EQ(out->src[0], poly_uop_const(ctx, poly_arg_int(7), POLY_INT32));
  ASSERT_PTR_EQ(out->src[1], out->src[0]);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_index_dtype_shares_repeated_weak_source) {
  /* All uses share one lowered value in the ordinary rewrite memo. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *two = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *shared = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, one, two, poly_arg_none());
  PolyUOp *src[64];
  for (int i = 0; i < 64; i++)
    src[i] = shared;
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, src, 64, poly_arg_none());

  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(lowered);
  ASSERT_INT_EQ(lowered->op, POLY_OP_SINK);
  ASSERT_INT_EQ(lowered->n_src, 64);
  ASSERT_INT_EQ(lowered->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(lowered->src[0]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered->src[0]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(lowered->src[0]->arg.i, 3);
  for (int i = 1; i < lowered->n_src; i++)
    ASSERT_PTR_EQ(lowered->src[i], lowered->src[0]);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_cast_const_survives_symbolic_until_consumer_lowering) {
  /* Current tinygrad symbolic.py:145-147 restricts CAST(CONST) folding to
   * concrete dtypes.all. weak.py:54-76 preserves a lone weak CAST and lets a
   * concrete consumer absorb its inner value during pm_lower_weak. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *four = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(4));
  PolyUOp *weak = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, four, poly_arg_none());

  PolyUOp *symbolic = poly_graph_rewrite(ctx, weak, poly_symbolic_simple());
  ASSERT_PTR_EQ(symbolic, weak);
  ASSERT_INT_EQ(symbolic->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_is_index(symbolic->dtype));
  ASSERT_PTR_EQ(symbolic->src[0], four);

  PolyUOp *noop = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *end_src[2] = {noop, weak};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  /* END(NOOP, ...) is dead in v0.15. Keep a live consumer of the same cast. */
  PolyUOp *sink = poly_uop2(ctx, POLY_OP_SINK, POLY_VOID, end, weak, poly_arg_none());
  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(lowered);
  ASSERT_INT_EQ(lowered->op, POLY_OP_SINK);
  ASSERT_INT_EQ(lowered->n_src, 1);
  ASSERT_PTR_EQ(lowered->src[0], four);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, default_dtype_lowering_keeps_integer_bound_policy) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *inputs[] = {poly_uop_const_float(ctx, 1.25), poly_uop_const_int(ctx, 1)};
  PolyUOp *sink = poly_graph_rewrite(ctx, poly_uop_sink_n(ctx, inputs, 2), poly_pm_lower_weak());
  ASSERT_NOT_NULL(sink);
  ASSERT_PTR_EQ(
      sink->src[0], poly_uop_const(ctx, poly_arg_float(1.25), poly_dtype_strong(POLY_WEAKFLOAT))
  );
  ASSERT_PTR_EQ(sink->src[1], poly_uop_const(ctx, poly_arg_int(1), POLY_INT32));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_padding_does_not_change_integer_reduction_width) {
  /* arange collapses a padded sum of ones into a RANGE. The zero must
   * not own the width of the one, which survives after the pad folds. */
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *x = poly_tensor_arange_int(ctx, 0, 15, 1, POLY_INT32, POLY_DEVICE_CPU);
  PolyTensor *eight = poly_tensor_full_from_value(
      ctx, poly_uop_const_int(ctx, 8), NULL, 0, POLY_DEVICE_CPU, POLY_WEAKINT, false, false
  );
  PolyTensor *rem = poly_tensor_alu2(ctx, POLY_OP_FLOORMOD, x, eight);
  PolyTensor *out = poly_tensor_cast(ctx, rem, POLY_UINT64);
  uint64_t values[15];
  bool valid = out && poly_tensor_read(ctx, out, values, sizeof(values)) == 0;
  if (valid)
    for (int i = 0; i < 15; i++)
      valid &= values[i] == (uint64_t)i % 8;
  poly_tensor_release(out);
  poly_tensor_release(rem);
  poly_tensor_release(eight);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(codegen, weak_literal_keeps_the_consumers_width) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *v = poly_uop_variable(ctx, "v", poly_arg_int(0), poly_arg_int(10), POLY_UINT32, 1, true);
  PolyUOp *four = poly_uop_const_int_dtype(ctx, 4, POLY_UINT32);
  PolyUOp *sum = poly_uop2(ctx, POLY_OP_ADD, POLY_UINT32, v, four, poly_arg_none());
  PolyUOp *out = poly_graph_rewrite(ctx, sum, poly_symbolic());
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->op, POLY_OP_ADD);
  ASSERT_PTR_EQ(out->src[1], four->src[0]);
  ASSERT_TRUE(poly_dtype_eq(out->dtype, POLY_UINT32));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_owner_stacked_casts_resolve_each_kind) {
  /* weak.py:pm_lower_weak resolves both kind conversions; a lone weak
   * cast remains for its consumer. Float-to-integer bounds can require int64. */
  PolyCtx *ctx = poly_ctx_new();
  PolyDType strong[] = {POLY_FLOAT64, POLY_INT64};
  PolyDType inner[] = {POLY_WEAKINT, POLY_WEAKFLOAT};
  PolyDType outer[] = {POLY_WEAKFLOAT, POLY_WEAKINT};
  PolyDType first[] = {POLY_INT32, POLY_FLOAT32};
  PolyDType second[] = {POLY_FLOAT32, POLY_INT64};
  for (int i = 0; i < 2; i++) {
    PolyUOp *x = poly_uop_const(ctx, poly_arg_int(3), strong[i]);
    PolyUOp *single = poly_uop_cast(ctx, x, inner[i]);
    ASSERT_PTR_EQ(poly_pm_rewrite(poly_pm_lower_weak(), ctx, single), NULL);
    PolyUOp *out = poly_pm_rewrite(poly_pm_lower_weak(), ctx, poly_uop_cast(ctx, single, outer[i]));
    PolyUOp *expected = poly_uop_cast(
        ctx, poly_uop_cast(ctx, poly_uop_cast(ctx, x, first[i]), second[i]), outer[i]
    );
    ASSERT_NOT_NULL(out);
    ASSERT_PTR_EQ(out, expected);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_owner_cast_width_is_a_floor) {
  /* weak.py:cast_weak_srcs commits arithmetic before the requested narrow
   * cast. Overflow bounds, not the output storage width, choose int32/int64. */
  PolyCtx *ctx = poly_ctx_new();
  PolyArg values[] = {poly_arg_int(200), poly_arg_int(INT32_MAX), poly_arg_float(1.25)};
  PolyDType weak[] = {POLY_WEAKINT, POLY_WEAKINT, POLY_WEAKFLOAT};
  PolyDType target[] = {POLY_INT8, POLY_INT8, POLY_FLOAT16};
  PolyDType floor[] = {POLY_INT32, POLY_INT64, POLY_FLOAT32};
  for (int i = 0; i < 3; i++) {
    PolyUOp *a = poly_uop_const(ctx, values[i], weak[i]);
    PolyUOp *b = poly_uop_const(ctx, poly_arg_int(1), weak[i]);
    PolyUOp *root = poly_uop_cast(ctx, poly_uop_alu2(ctx, POLY_OP_ADD, a, b), target[i]);
    PolyUOp *out = poly_pm_rewrite(poly_pm_commit_weak(), ctx, root);
    PolyUOp *expected = poly_uop_cast(
        ctx,
        poly_uop_alu2(
            ctx, POLY_OP_ADD, poly_uop_const(ctx, values[i], floor[i]),
            poly_uop_const(ctx, poly_arg_int(1), floor[i])
        ),
        target[i]
    );
    ASSERT_NOT_NULL(out);
    ASSERT_PTR_EQ(out, expected);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_owner_store_commit_preserves_effects) {
  /* weak.py:pm_commit_weak takes the destination dtype and preserves all
   * trailing effect sources and the STORE identity tag. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *ptr = poly_uop2(
      ctx, POLY_OP_INDEX, POLY_FLOAT32, buf, poly_uop_const(ctx, poly_arg_int(0), POLY_INT32),
      poly_arg_none()
  );
  PolyUOp *effect = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *src[] = {ptr, poly_uop_const_float(ctx, 1.25), effect};
  PolyUOp *root = poly_uop_tagged_arg(
      ctx, POLY_OP_STORE, POLY_VOID, src, 3, poly_arg_none(), 0, poly_arg_str("store")
  );
  PolyUOp *out = poly_pm_rewrite(poly_pm_commit_weak(), ctx, root);
  src[1] = poly_uop_const(ctx, poly_arg_float(1.25), POLY_FLOAT32);
  PolyUOp *expected = poly_uop_tagged_arg(
      ctx, POLY_OP_STORE, POLY_VOID, src, 3, poly_arg_none(), 0, poly_arg_str("store")
  );
  ASSERT_NOT_NULL(out);
  ASSERT_PTR_EQ(out, expected);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_weak_const_creates_untagged_literal) {
  /* Committing the literal for this edge preserves the tagged source. */
  PolyCtx *ctx = poly_ctx_new();
  PolyDType types[] = {POLY_WEAKINT, POLY_WEAKFLOAT};
  PolyArg values[] = {poly_arg_int(7), poly_arg_float(0.6931471825)};
  for (int i = 0; i < 2; i++) {
    PolyUOp *root = poly_uop_tagged_arg(
        ctx, POLY_OP_CONST, types[i], NULL, 0, values[i], 91, poly_arg_str("literal")
    );
    ASSERT_PTR_EQ(poly_graph_rewrite(ctx, root, poly_pm_lower_weak()), root);
    PolyUOp *out = poly_graph_rewrite(ctx, poly_uop_sink_n(ctx, &root, 1), poly_pm_lower_weak());
    ASSERT_NOT_NULL(out);
    ASSERT_INT_EQ(out->op, POLY_OP_SINK);
    ASSERT_INT_EQ(out->src[0]->op, POLY_OP_CONST);
    ASSERT_INT_EQ(out->src[0]->tag, 0);
    ASSERT_INT_EQ(out->src[0]->tag_arg.kind, POLY_ARG_NONE);
    ASSERT_PTR_EQ(out->src[0], poly_uop_const(ctx, values[i], poly_dtype_strong(types[i])));
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_weak_alu_resource_preserves_tag) {
  /* The PARAM/BUFFER rule replaces ParamArg.dtype and preserves UOp.tag. */
  PolyCtx *ctx = poly_ctx_new();
  PolyOps ops[] = {POLY_OP_PARAM, POLY_OP_BUFFER};
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyParamArg arg = {.slot = 0, .dtype = POLY_WEAKINT, .addrspace = POLY_ADDR_ALU};
  for (int i = 0; i < 2; i++) {
    PolyUOp *root = poly_uop_tagged_arg(
        ctx, ops[i], POLY_WEAKINT, &shape, 1, poly_arg_param(&arg), 92, poly_arg_str("resource")
    );
    PolyUOp *out = poly_graph_rewrite(ctx, root, poly_pm_lower_weak());
    ASSERT_NOT_NULL(out);
    ASSERT_INT_EQ(out->op, POLY_OP_CAST);
    ASSERT_INT_EQ(out->tag, 0);
    ASSERT_INT_EQ(out->tag_arg.kind, POLY_ARG_NONE);
    PolyUOp *resource = out->src[0];
    ASSERT_INT_EQ(resource->op, ops[i]);
    ASSERT_INT_EQ(resource->tag, 92);
    ASSERT_INT_EQ(resource->tag_arg.kind, POLY_ARG_STRING);
    ASSERT_STR_EQ(resource->tag_arg.str, "resource");
    ASSERT_INT_EQ(resource->arg.kind, POLY_ARG_PARAM);
    ASSERT_INT_EQ(resource->arg.param->slot, arg.slot);
    ASSERT_INT_EQ(resource->arg.param->addrspace, POLY_ADDR_ALU);
    ASSERT_TRUE(poly_dtype_eq(resource->arg.param->dtype, resource->dtype));
    ASSERT_TRUE(poly_dtype_eq(resource->dtype, POLY_INT64));
    ASSERT_INT_EQ(resource->n_src, 1);
    ASSERT_PTR_EQ(resource->src[0], shape);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, emulated_long_masked_address_only_narrows_proven_low_bits) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_shape_to_shape_arg(ctx, NULL, 0);
  PolyParamArg arg = {.slot = 1, .dtype = POLY_INT64, .addrspace = POLY_ADDR_ALU};
  PolyUOp *coord = poly_uop1(ctx, POLY_OP_PARAM, POLY_INT64, shape, poly_arg_param(&arg));
  PolyUOp *buf = poly_test_buffer(ctx, POLY_FLOAT32, 4);
  const int64_t masks[] = {3, INT32_MAX, (int64_t)INT32_MAX + 1, INT64_C(1) << 35, -1};
  bool ok = true;
  for (int i = 0; i < 5; i++) {
    PolyUOp *mask = poly_uop_const(ctx, poly_arg_int(masks[i]), POLY_INT64);
    for (int swapped = 0; swapped < 2; swapped++) {
      PolyUOp *offset = poly_uop2(
          ctx, POLY_OP_AND, POLY_INT64, swapped ? mask : coord, swapped ? coord : mask,
          poly_arg_none()
      );
      PolyUOp *src[] = {buf, offset};
      PolyUOp *idx = poly_uop_tagged_arg(
          ctx, POLY_OP_INDEX, POLY_FLOAT32, src, 2, poly_arg_none(), 93, poly_arg_str("address")
      );
      PolyUOp *out = poly_pm_rewrite(poly_pm_long_decomp(), ctx, idx);
      if (i >= 2) {
        ok &= out == NULL;
        continue;
      }
      ok &= out && out->tag == 93 && out->src[0] == buf && out->src[1]->op == POLY_OP_AND &&
            poly_dtype_eq(out->src[1]->dtype, POLY_INT32) &&
            out->src[1]->src[0]->op == POLY_OP_CAST && out->src[1]->src[0]->src[0] == coord;
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, lower_gated_index_preserves_tag_and_width_boundary) {
  /* pm_lower_weak narrows through n-1 <= INT32_MAX and replaces
   * INDEX/SHRINK without erasing their identity tags or SHRINK extent. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *shape = poly_shape_to_shape_arg(ctx, NULL, 0);
  PolyParamArg arg = {.slot = 1, .dtype = POLY_INT64, .addrspace = POLY_ADDR_ALU};
  PolyUOp *coord = poly_uop1(ctx, POLY_OP_PARAM, POLY_INT64, shape, poly_arg_param(&arg));
  PolyUOp *four = poly_uop_const(ctx, poly_arg_int(4), POLY_INT64);
  PolyUOp *gate = poly_uop_alu2(ctx, POLY_OP_CMPLT, coord, four);
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *valid = poly_uop3(ctx, POLY_OP_WHERE, POLY_INT64, gate, coord, invalid, poly_arg_none());
  int64_t sizes[] = {8, (int64_t)INT32_MAX + 1, (int64_t)INT32_MAX + 2};
  PolyOps ops[] = {POLY_OP_INDEX, POLY_OP_SHRINK};
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      PolyUOp *buffer = program_param(ctx, POLY_FLOAT32, sizes[j], 0);
      PolyUOp *sources[] = {buffer, valid, four};
      int n_src = i ? 3 : 2;
      PolyUOp *root = poly_uop_tagged_arg(
          ctx, ops[i], POLY_FLOAT32, sources, n_src, poly_arg_none(), 93, poly_arg_str("address")
      );
      ASSERT_NOT_NULL(root);
      PolyUOp *out = poly_graph_rewrite(ctx, root, poly_pm_lower_weak());
      ASSERT_NOT_NULL(out);
      ASSERT_INT_EQ(out->op, ops[i]);
      ASSERT_INT_EQ(out->n_src, n_src);
      if (i) ASSERT_PTR_EQ(out->src[2], four);
      ASSERT_INT_EQ(out->tag, 93);
      ASSERT_INT_EQ(out->tag_arg.kind, POLY_ARG_STRING);
      ASSERT_STR_EQ(out->tag_arg.str, "address");
      ASSERT_INT_EQ(out->src[0]->arg.param->slot, 0);
      ASSERT_INT_EQ(out->src[1]->op, POLY_OP_WHERE);
      PolyUOp *lowered_coord = out->src[1]->src[1];
      ASSERT_TRUE(poly_dtype_eq(lowered_coord->dtype, j < 2 ? POLY_INT32 : POLY_INT64));
      if (j < 2) {
        ASSERT_INT_EQ(lowered_coord->op, POLY_OP_CAST);
        ASSERT_PTR_EQ(lowered_coord->src[0], coord);
      } else {
        ASSERT_PTR_EQ(lowered_coord, coord);
      }
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_float_commit_uses_dtype_const_rounding) {
  /* Current tinygrad uop/weak.py:14-16 commits a weak CONST through
   * UOp.const(value, dtype). DType.const rounds float32 before CSE, so two
   * mathematically different doubles with the same float32 value coalesce. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *rounded =
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float((double)(float)0.6931471825));
  PolyUOp *weak = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(0.6931471825));
  PolyUOp *root = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, rounded, weak, poly_arg_none());
  PolyUOp *lowered = poly_graph_rewrite(ctx, root, poly_pm_commit_weak());
  ASSERT_NOT_NULL(lowered);
  ASSERT_INT_EQ(lowered->op, POLY_OP_ADD);
  ASSERT_PTR_EQ(lowered->src[0], rounded);
  ASSERT_PTR_EQ(lowered->src[1], rounded);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, linearizer_allocation_failure_rejects_partial_order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = policy_const(ctx, 9), *b = policy_const(ctx, 2);
  PolyUOp *sources[] = {a, b};
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sources, 2, poly_arg_none());
  bool complete = false;
  for (int budget = 0; budget < 64; budget++) {
    poly_test_linearizer_alloc_fail_after(budget);
    int count = -1;
    PolyUOp **linear = poly_linearize(ctx, sink, &count);
    poly_test_linearizer_alloc_fail_after(-1);
    if (linear) {
      complete = count == 3 && linear[0] == b && linear[1] == a && linear[2] == sink;
      free(linear);
      break;
    }
    ASSERT_INT_EQ(count, 0);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(complete);
  PASS();
}

TEST(codegen, linearize_keeps_store_before_empty_loop) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *q = program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *r = poly_uop_range(ctx, 0, 0, POLY_AXIS_LOOP);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *store =
      poly_uop_store(ctx, poly_uop_index(ctx, p, &zero, 1), poly_uop_const_float(ctx, 8));
  PolyUOp *address = poly_uop_after(ctx, poly_uop_after(ctx, q, store), r);
  PolyUOp *inner =
      poly_uop_store(ctx, poly_uop_index(ctx, address, &zero, 1), poly_uop_const_float(ctx, 64));
  PolyUOp *end = poly_uop_end(ctx, inner, &r, 1);
  PolyUOp *sink = poly_uop_sink(ctx, &end, 1);
  int n = 0, store_pos = -1, range_pos = -1;
  PolyUOp **linear = poly_linearize(ctx, sink, &n);
  for (int i = 0; linear && i < n; i++) {
    if (linear[i] == store) store_pos = i;
    if (linear[i] == r) range_pos = i;
  }
  free(linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(store_pos >= 0 && range_pos > store_pos);
  PASS();
}

TEST(codegen, linearize_orders_equal_depth_without_trip_counts) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_range(ctx, INT64_C(1) << 40, 0, POLY_AXIS_LOOP);
  PolyUOp *b = poly_uop_range(ctx, INT64_C(1) << 30, 1, POLY_AXIS_LOOP);
  PolyUOp *c = poly_uop_range(ctx, INT64_C(1) << 41, 2, POLY_AXIS_LOOP);
  PolyUOp *d = poly_uop_range(ctx, INT64_C(1) << 30, 3, POLY_AXIS_LOOP);
  PolyUOp *small = poly_uop_alu2(ctx, POLY_OP_MUL, a, b);
  PolyUOp *large = poly_uop_alu2(ctx, POLY_OP_ADD, c, d);
  PolyUOp *sources[] = {large, small};
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sources, 2, poly_arg_none());
  int count = 0, small_index = -1, large_index = -1;
  PolyUOp **linear = poly_linearize(ctx, sink, &count);
  for (int i = 0; linear && i < count; i++) {
    if (linear[i] == small) small_index = i;
    if (linear[i] == large) large_index = i;
  }
  free(linear);
  poly_ctx_destroy(ctx);
  /* cf335e26b: equal nesting depth uses the tuple order, irrespective of extents. */
  ASSERT_TRUE(large_index >= 0 && large_index < small_index);
  PASS();
}

TEST(codegen, linearize_honors_tuple_order) {
  const char *value = getenv("TUPLE_ORDER");
  char *saved = value ? strdup(value) : NULL;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *first = policy_const(ctx, 9), *second = policy_const(ctx, 2);
  PolyUOp *sources[] = {first, second};
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sources, 2, poly_arg_none());
  bool matches = true;
  for (int enabled = 0; enabled <= 1; enabled++) {
    setenv("TUPLE_ORDER", enabled ? "1" : "0", 1);
    int count = 0;
    PolyUOp **linear = poly_linearize(ctx, sink, &count);
    matches &= linear && count == 3 && linear[0] == (enabled ? second : first) &&
               linear[1] == (enabled ? first : second) && linear[2] == sink;
    free(linear);
  }
  if (saved)
    setenv("TUPLE_ORDER", saved, 1);
  else
    unsetenv("TUPLE_ORDER");
  free(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(codegen, linearize_orders_offsets_and_casts_by_device) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *four = poly_uop_const_int(ctx, 4), *ten = poly_uop_const_int(ctx, 10);
  PolyUOp *offsets = poly_test_kernel_sink(ctx, (PolyUOp *[]){ten, four}, 2, "offsets");
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(0.0));
  PolyUOp *i = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, four, poly_arg_dtype(POLY_INT32));
  PolyUOp *f = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, zero, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *casts = poly_test_kernel_sink(ctx, (PolyUOp *[]){i, f}, 2, "casts");
  const PolyDevice devices[] = {
      POLY_DEVICE_CPU, POLY_DEVICE_CUDA, POLY_DEVICE_WASM, POLY_DEVICE_X86};
  bool ok = true;
  for (size_t j = 0; j < sizeof(devices) / sizeof(*devices); j++) {
    bool numeric = devices[j] == POLY_DEVICE_WASM || devices[j] == POLY_DEVICE_X86;
    int n = 0;
    PolyUOp **linear = poly_do_linearize_for_device(ctx, offsets, devices[j], &n);
    ok &= linear && n == 3 && linear[0] == (numeric ? four : ten) &&
          linear[1] == (numeric ? ten : four);
    free(linear);
    linear = poly_do_linearize_for_device(ctx, casts, devices[j], &n);
    ok &= linear && n == 5 && linear[1] == (numeric ? i : f) && linear[3] == (numeric ? f : i);
    free(linear);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, linearize_orders_mixed_numeric_args_like_python_repr) {
  /* tinygrad v0.15 compares repr(arg). Integers sort before ConstFloat(...). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *four = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *i4 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, four, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(0.0));
  PolyUOp *f0 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, zero, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *sink_src[2] = {i4, f0};
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sink_src, 2, poly_arg_none());

  int n = 0;
  PolyUOp **linear = poly_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(n, 5);
  PolyOps expected[] = {
      POLY_OP_CONST, POLY_OP_CAST, POLY_OP_CONST, POLY_OP_CAST, POLY_OP_SINK,
  };
  for (int i = 0; i < n; i++)
    ASSERT_INT_EQ(linear[i]->op, expected[i]);
  ASSERT_PTR_EQ(linear[0], four);
  ASSERT_PTR_EQ(linear[2], zero);
  free(linear);

  PolyUOp *ten = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(10));
  PolyUOp *integer_src[2] = {four, ten};
  sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, integer_src, 2, poly_arg_none());
  linear = poly_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(n, 3);
  ASSERT_PTR_EQ(linear[0], ten);
  ASSERT_PTR_EQ(linear[1], four);
  free(linear);

  PolyUOp *nan = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(NAN));
  PolyUOp *fnan = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, nan, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *twenty_three = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(23));
  PolyUOp *i23 =
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, twenty_three, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *nan_src[2] = {fnan, i23};
  sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, nan_src, 2, poly_arg_none());
  linear = poly_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(n, 5);
  ASSERT_PTR_EQ(linear[0], twenty_three);
  ASSERT_PTR_EQ(linear[2], nan);
  free(linear);

  PolyInt huge_value = {0};
  ASSERT_TRUE(poly_int_from_decimal(&huge_value, "9007199254740993"));
  PolyUOp *huge = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_int_as_arg(&huge_value));
  poly_int_free(&huge_value);
  PolyUOp *fhuge = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, huge, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *rounded_huge =
      poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(9007199254740992.0));
  PolyUOp *frounded =
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, rounded_huge, poly_arg_dtype(POLY_FLOAT32));
  PolyUOp *huge_src[2] = {fhuge, frounded};
  sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, huge_src, 2, poly_arg_none());
  linear = poly_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(n, 5);
  ASSERT_PTR_EQ(linear[0], huge);
  ASSERT_PTR_EQ(linear[2], rounded_huge);

  free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, linearize_orders_paramarg_sources_by_current_dataclass_order) {
  /* Current tinygrad uop/ops.py:22-35 makes ParamArg an ordered dataclass;
   * nested PARAMs therefore order INDEX tuplize keys by slot. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *four = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(4));
  PolyUOp *size = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, four, poly_arg_dtype(POLY_INT32));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *index = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, zero, poly_arg_dtype(POLY_INT32));
  PolyParamArg p2_arg = {
      .slot = 2,
      .dtype = POLY_FLOAT32,
      .addrspace = POLY_ADDR_GLOBAL,
      .device = "CPU",
  };
  PolyParamArg p1_arg = p2_arg;
  p1_arg.slot = 1;
  PolyUOp *p2 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, size, poly_arg_param(&p2_arg));
  PolyUOp *p1 = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, size, poly_arg_param(&p1_arg));
  PolyUOp *x2 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p2, index, poly_arg_none());
  PolyUOp *x1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, index, poly_arg_none());
  PolyUOp *sink_src[2] = {x2, x1};
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, sink_src, 2, poly_arg_none());

  int n = 0;
  PolyUOp **linear = poly_linearize(ctx, sink, &n);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(n, 9);
  ASSERT_PTR_EQ(linear[2], p1);
  ASSERT_PTR_EQ(linear[3], p2);
  ASSERT_PTR_EQ(linear[6], x1);
  ASSERT_PTR_EQ(linear[7], x2);

  free(linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, placeholder_like_uses_current_shaped_param_topology) {
  /* Current tinygrad uop/ops.py:1138-1150: GLOBAL placeholders are scalar
   * value-typed PARAMs with a flattened shape source and ParamArg metadata;
   * rank greater than one is restored by an outer RESHAPE. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *like = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 6), (int64_t[]){2, 3}, 2);
  PolyUOp *out = poly_uop_placeholder_like(ctx, like, 7);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(out->op, POLY_OP_RESHAPE);
  ASSERT_INT_EQ(out->n_src, 2);
  PolyUOp *param = out->src[0];
  ASSERT_INT_EQ(param->op, POLY_OP_PARAM);
  ASSERT_TRUE(poly_dtype_eq(param->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(param->n_src, 1);
  ASSERT_INT_EQ(param->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_is_index(param->src[0]->dtype));
  ASSERT_INT_EQ(param->src[0]->arg.i, 6);
  ASSERT_INT_EQ(param->arg.kind, POLY_ARG_PARAM);
  ASSERT_NOT_NULL(param->arg.param);
  ASSERT_INT_EQ(param->arg.param->slot, 7);
  ASSERT_INT_EQ(param->arg.param->addrspace, POLY_ADDR_GLOBAL);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, out), 2);
  const int64_t *dims = poly_uop_max_shape_dims(ctx, out);
  ASSERT_NOT_NULL(dims);
  ASSERT_INT_EQ(dims[0], 2);
  ASSERT_INT_EQ(dims[1], 3);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_loaded_weak_index_uses_overflow_bounds) {
  /* Pinned tinygrad uop/ops.py:1655 lowers from u.overflows(int32), even when
   * the weak expression contains a LOAD. int32 bounds plus one require long;
   * forcing all loaded expressions to int32 silently wraps the address. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_INT32, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, buf, zero, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, index, poly_arg_none());
  PolyUOp *weak_load = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, load, poly_arg_none());
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *expr = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, weak_load, one, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, expr, poly_arg_none());

  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(lowered);
  ASSERT_INT_EQ(lowered->op, POLY_OP_SINK);
  ASSERT_INT_EQ(lowered->n_src, 1);
  PolyUOp *root = lowered->src[0];
  ASSERT_INT_EQ(root->op, POLY_OP_ADD);
  ASSERT_TRUE(poly_dtype_eq(root->dtype, POLY_INT64));
  ASSERT_INT_EQ(root->n_src, 2);
  ASSERT_INT_EQ(root->src[0]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(root->src[0]->dtype, POLY_INT64));
  ASSERT_INT_EQ(root->src[0]->n_src, 1);
  ASSERT_INT_EQ(root->src[0]->src[0]->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(root->src[0]->src[0]->dtype, POLY_INT32));
  ASSERT_INT_EQ(root->src[1]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(root->src[1]->dtype, POLY_INT64));
  ASSERT_INT_EQ(root->src[1]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(root->src[1]->arg.i, 1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, valid_gated_loaded_index_narrows_like_tinygrad) {
  /* Current uop/weak.py:74-81 narrows a gated long coordinate when the
   * indexed buffer's max_numel fits int32. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *indices = program_param(ctx, POLY_INT32, 1024, 0);
  PolyUOp *table = program_param(ctx, POLY_INT32, 1024, 1);
  PolyUOp *large_table = program_param(ctx, POLY_INT32, (int64_t)INT32_MAX + 64, 3);
  PolyUOp *out = program_param(ctx, POLY_INT32, 1024, 2);
  PolyUOp *lane = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *indices_at_lane =
      poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, indices, lane, poly_arg_none());
  PolyUOp *loaded = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, indices_at_lane, poly_arg_none());
  PolyUOp *weak_loaded = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, loaded, poly_arg_none());
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *two = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *true_uop = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  PolyUOp *below_zero =
      poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, weak_loaded, zero, poly_arg_none());
  PolyUOp *at_least_zero =
      poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, below_zero, true_uop, poly_arg_none());
  PolyUOp *below_two = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, weak_loaded, two, poly_arg_none());
  PolyUOp *gate = poly_uop2(ctx, POLY_OP_AND, POLY_BOOL, at_least_zero, below_two, poly_arg_none());
  PolyUOp *shifted = poly_uop2(ctx, POLY_OP_ADD, POLY_WEAKINT, weak_loaded, two, poly_arg_none());
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *gated =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, gate, shifted, invalid, poly_arg_none());
  PolyUOp *table_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, table, gated, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, table_index, poly_arg_none());
  PolyUOp *out_zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *out_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, out_zero, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_index, value, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());

  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(lowered);
  PolyUOp *lowered_coord = lowered->src[0]->src[1]->src[0]->src[1];
  ASSERT_INT_EQ(lowered_coord->op, POLY_OP_WHERE);
  ASSERT_TRUE(poly_dtype_eq(lowered_coord->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_coord->n_src, 3);
  ASSERT_INT_EQ(lowered_coord->src[1]->op, POLY_OP_ADD);
  ASSERT_TRUE(poly_dtype_eq(lowered_coord->src[1]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_coord->src[1]->src[0]->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(lowered_coord->src[1]->src[0]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_coord->src[1]->src[1]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(lowered_coord->src[1]->src[1]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_coord->src[1]->src[1]->arg.i, 2);
  int n_lowered = 0;
  PolyUOp **lowered_topo = poly_uop_toposort(ctx, lowered, &n_lowered);
  ASSERT_NOT_NULL(lowered_topo);
  for (int i = 0; i < n_lowered; i++) {
    PolyDType scalar = lowered_topo[i]->dtype;
    ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
  }

  PolyUOp *webgpu = poly_rewrite_webgpu(ctx, sink);
  ASSERT_NOT_NULL(webgpu);
  int n_webgpu = 0;
  PolyUOp **webgpu_topo = poly_uop_toposort(ctx, webgpu, &n_webgpu);
  ASSERT_NOT_NULL(webgpu_topo);
  for (int i = 0; i < n_webgpu; i++) {
    PolyDType scalar = webgpu_topo[i]->dtype;
    ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
  }
  ASSERT_TRUE(poly_type_verify_program(ctx, webgpu));

  /* The same coordinate remains long for a buffer larger than int32. */
  PolyUOp *i32max = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(INT32_MAX));
  PolyUOp *wide_upper =
      poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, weak_loaded, i32max, poly_arg_none());
  PolyUOp *wide_gate =
      poly_uop2(ctx, POLY_OP_AND, POLY_BOOL, at_least_zero, wide_upper, poly_arg_none());
  PolyUOp *wide_gated =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, wide_gate, shifted, invalid, poly_arg_none());
  PolyUOp *wide_index =
      poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, large_table, wide_gated, poly_arg_none());
  PolyUOp *wide_load = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, wide_index, poly_arg_none());
  PolyUOp *wide_store =
      poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_index, wide_load, poly_arg_none());
  PolyUOp *wide_sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, wide_store, poly_arg_none());
  PolyUOp *wide_lowered = poly_apply_post_index_symbolic_stage(ctx, wide_sink);
  ASSERT_NOT_NULL(wide_lowered);
  PolyUOp *wide_coord = wide_lowered->src[0]->src[1]->src[0]->src[1];
  ASSERT_INT_EQ(wide_coord->op, POLY_OP_WHERE);
  ASSERT_TRUE(poly_dtype_eq(wide_coord->dtype, POLY_INT64));
  ASSERT_INT_EQ(wide_coord->src[1]->op, POLY_OP_ADD);
  ASSERT_TRUE(poly_dtype_eq(wide_coord->src[1]->dtype, POLY_INT64));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, valid_index_simplifies_inside_devectorizer_like_tinygrad) {
  /* Pinned tinygrad codegen/__init__.py:105-110 includes
   * load_store_indexing in both the devectorizer and lower-index rewrites.
   * devectorizer.py:39-42 therefore reduces x%8 to x under 0<=x<8 before
   * weak-index dtype lowering; checking only the final graph misses that
   * stage-order contract and can produce materially worse kernels. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_INT32, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *input_index = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, buf, zero, poly_arg_none());
  PolyUOp *loaded = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, input_index, poly_arg_none());
  PolyUOp *weak_loaded = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, loaded, poly_arg_none());
  PolyUOp *width = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(8));
  PolyUOp *truth = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  PolyUOp *negative = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, weak_loaded, zero, poly_arg_none());
  PolyUOp *nonnegative = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, negative, truth, poly_arg_none());
  PolyUOp *below_width =
      poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, weak_loaded, width, poly_arg_none());
  PolyUOp *valid =
      poly_uop2(ctx, POLY_OP_AND, POLY_BOOL, nonnegative, below_width, poly_arg_none());
  PolyUOp *bounded_mod =
      poly_uop2(ctx, POLY_OP_FLOORMOD, POLY_WEAKINT, weak_loaded, width, poly_arg_none());
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *coord =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, valid, bounded_mod, invalid, poly_arg_none());
  PolyUOp *root = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, buf, coord, poly_arg_none());

  PolyRendererCaps caps = {.max_vec_width = 1};
  PolyUOp *devec = poly_apply_devectorizer2_stage(ctx, root, caps);
  ASSERT_NOT_NULL(devec);
  ASSERT_INT_EQ(devec->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(devec->n_src, 2);
  PolyUOp *devec_coord = devec->src[1];
  ASSERT_INT_EQ(devec_coord->op, POLY_OP_WHERE);
  ASSERT_TRUE(poly_dtype_eq(devec_coord->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(devec_coord->n_src, 3);
  ASSERT_INT_EQ(devec_coord->src[1]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(devec_coord->src[1]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(devec_coord->src[1]->n_src, 1);
  ASSERT_PTR_EQ(devec_coord->src[1]->src[0], loaded);

  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, devec);
  ASSERT_NOT_NULL(lowered);
  ASSERT_INT_EQ(lowered->op, POLY_OP_INDEX);
  PolyUOp *lowered_coord = lowered->src[1];
  ASSERT_INT_EQ(lowered_coord->op, POLY_OP_WHERE);
  ASSERT_TRUE(poly_dtype_eq(lowered_coord->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_coord->src[1]->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(lowered_coord->src[1]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_coord->src[1]->n_src, 1);
  PolyUOp *lowered_input_index = lowered_coord->src[1]->src[0];
  ASSERT_INT_EQ(lowered_input_index->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(lowered_input_index->n_src, 2);
  ASSERT_PTR_EQ(lowered_input_index->src[0], buf);
  ASSERT_INT_EQ(lowered_input_index->src[1]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(lowered_input_index->src[1]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_input_index->src[1]->arg.i, 0);

  int n = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, lowered, &n);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n; i++) {
    ASSERT_TRUE(topo[i]->op != POLY_OP_FLOORMOD);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, image_valid_index_simplifies_two_coordinates_like_tinygrad) {
  /* Tinygrad 2026-08-22/a9069c177a9d codegen/late/coalesce.py:43-61
   * removes a shared image bounds gate from both coordinates when image
   * out-of-range behavior already supplies the invalid value. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape_src[3] = {
      poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, 3), poly_uop_const_int(ctx, 4)};
  PolyUOp *shape = poly_shape_to_shape_arg(ctx, shape_src, 3);
  PolyParamArg image_arg = {.slot = 0, .dtype = POLY_FLOAT16, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *image = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT16, shape, poly_arg_param(&image_arg));
  PolyUOp *y = poly_uop_variable(ctx, "y", poly_arg_int(0), poly_arg_int(3), POLY_WEAKINT, 1, true);
  PolyUOp *two = poly_uop_const_int(ctx, 2);
  PolyUOp *x = poly_uop_const_int(ctx, 0);
  PolyUOp *valid = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, y, two, poly_arg_none());
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *gated_y =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, valid, y, invalid, poly_arg_none());
  PolyUOp *gated_x =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, valid, x, invalid, poly_arg_none());
  PolyUOp *coords[2] = {gated_y, gated_x};
  PolyUOp *index = poly_uop_index(ctx, image, coords, 2);

  PolyRendererCaps caps = {.device = "PYTHON", .max_vec_width = 4};
  PolyUOp *rewritten = poly_apply_devectorizer2_stage(ctx, index, caps);
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_INDEX);
  ASSERT_INT_EQ(rewritten->n_src, 3);
  ASSERT_PTR_EQ(rewritten->src[1], y);
  ASSERT_PTR_EQ(rewritten->src[2], x);
  ASSERT_TRUE(poly_dtype_eq(rewritten->dtype, POLY_FLOAT32));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, simplify_add_image_preserves_nonimage_cast_rounding) {
  /* Upstream #18294 removes the global roundtrip fold; half images still
   * round when stored, so only those stores may omit the intermediate cast. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_pm_rule_count(poly_pm_simplify_add_image()), 2);

  PolyUOp *shape_src[3] = {
      poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, 3), poly_uop_const_int(ctx, 4)};
  PolyUOp *shape = poly_shape_to_shape_arg(ctx, shape_src, 3);
  PolyParamArg image_arg = {.slot = 0, .dtype = POLY_FLOAT16, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *image = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT16, shape, poly_arg_param(&image_arg));
  PolyUOp *coords[2] = {poly_uop_const_int(ctx, 0), poly_uop_const_int(ctx, 1)};
  PolyUOp *index = poly_uop_index(ctx, image, coords, 2);

  /* Image addresses return float even when backed by half storage. */
  PolyUOp *load = poly_uop_load(ctx, index);
  ASSERT_TRUE(poly_dtype_eq(load->dtype, POLY_FLOAT32));
  PolyUOp *half_load = poly_uop_cast(ctx, load, POLY_FLOAT16);
  ASSERT_PTR_EQ(poly_graph_rewrite(ctx, half_load, poly_pm_simplify_add_image()), half_load);

  PolyUOp *half_value = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT16, poly_arg_float(1.0));
  PolyUOp *half_store = poly_uop_store_val(ctx, index, half_value);
  PolyUOp *store_out = poly_graph_rewrite(ctx, half_store, poly_pm_simplify_add_image());
  ASSERT_INT_EQ(store_out->op, POLY_OP_STORE);
  ASSERT_INT_EQ(store_out->src[1]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(store_out->src[1]->dtype, POLY_FLOAT32));
  ASSERT_PTR_EQ(store_out->src[1]->src[0], half_value);

  PolyUOp *value = program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *half = poly_uop_cast(ctx, value, POLY_FLOAT16);
  PolyUOp *roundtrip = poly_uop_cast(ctx, half, POLY_FLOAT32);
  PolyUOp *roundtrip_out = poly_graph_rewrite(ctx, roundtrip, poly_pm_simplify_add_image());
  ASSERT_PTR_EQ(roundtrip_out, roundtrip);
  PolyUOp *image_store = poly_uop_store_val(ctx, index, half);
  PolyUOp *image_out = poly_graph_rewrite(ctx, image_store, poly_pm_simplify_add_image());
  ASSERT_PTR_EQ(image_out->src[1], value);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, python_image_transform_executes_float_vector_like_tinygrad) {
  /* Tinygrad 2026-08-22/a9069c177a9d codegen/late/coalesce.py:73-101
   * maps a coalesced four-lane SHRINK to one image pixel.  A scalar RANGE
   * alone does not create this SHRINK; memory coalescing must expose it. */
  const char *saved_image = getenv("IMAGE");
  char *saved_image_copy = saved_image ? strdup(saved_image) : NULL;
  setenv("IMAGE", "1", 1);

  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shape = poly_uop_const_int(ctx, 8);
  PolyParamArg out_arg = {.slot = 0, .dtype = POLY_FLOAT32, .addrspace = POLY_ADDR_GLOBAL};
  PolyParamArg in_arg = {.slot = 1, .dtype = POLY_FLOAT32, .addrspace = POLY_ADDR_GLOBAL};
  PolyUOp *out = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&out_arg));
  PolyUOp *in = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&in_arg));
  PolyUOp *offset = poly_uop_const_int(ctx, 0), *lanes = poly_uop_const_int(ctx, 4);
  PolyUOp *out_shrink_src[3] = {out, offset, lanes};
  PolyUOp *in_shrink_src[3] = {in, offset, lanes};
  PolyUOp *out_shrink =
      poly_uop(ctx, POLY_OP_SHRINK, POLY_FLOAT32, out_shrink_src, 3, poly_arg_none());
  PolyUOp *in_shrink =
      poly_uop(ctx, POLY_OP_SHRINK, POLY_FLOAT32, in_shrink_src, 3, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_shrink, poly_arg_none());
  PolyUOp *store = poly_uop_store_val(ctx, out_shrink, load);
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "image_copy4");
  PolyRewriteOpts opts = {
      .optimize = false,
      .caps =
          {
              .device = "PYTHON",
              .arch = "IMAGE_PITCH_ALIGNMENT=1",
              .has_mulacc = true,
              .has_max = true,
              .has_exp2 = true,
              .has_log2 = true,
              .has_sin = true,
              .has_int64 = true,
              .max_vec_width = 4,
          },
      .device = POLY_DEVICE_INTERP,
      .opt_policy = POLY_OPT_HEURISTIC,
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  ASSERT_TRUE(poly_type_verify_program(ctx, rewritten));

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  int image_params = 0, image_indexes = 0;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_PARAM && poly_uop_is_image_shape(ctx, topo[i])) image_params++;
    if (topo[i]->op == POLY_OP_INDEX && topo[i]->n_src == 3 &&
        poly_uop_is_image_shape(ctx, topo[i]->src[0]))
      image_indexes++;
  }
  ASSERT_INT_EQ(image_params, 2);
  ASSERT_INT_EQ(image_indexes, 2);

  int n_lin = 0;
  PolyUOp **lin = poly_do_linearize(ctx, rewritten, &n_lin);
  ASSERT_NOT_NULL(lin);
  float input[8] = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f};
  float output[8] = {0};
  void *args[2] = {output, input};
  ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n_lin, args, 2), 0);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(output[i], input[i], 1e-6);
  for (int i = 4; i < 8; i++)
    ASSERT_FLOAT_EQ(output[i], 0.0f, 1e-6);

  free(lin);

  /* Reading and writing different pixels still uses one read/write buffer. */
  PolyUOp *second =
      poly_uop3(ctx, POLY_OP_SHRINK, POLY_FLOAT32, out, lanes, lanes, poly_arg_none());
  PolyUOp *first = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, out_shrink, poly_arg_none());
  PolyUOp *copy = poly_uop_store_val(ctx, second, first);
  sink = poly_test_kernel_sink(ctx, &copy, 1, "same_buffer_copy4");
  rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  ASSERT_TRUE(poly_type_verify_program(ctx, rewritten));
  topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  int params = 0;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_PARAM) {
      ASSERT_FALSE(poly_uop_is_image_shape(ctx, topo[i]));
      params++;
    }
  ASSERT_INT_EQ(params, 1);
  lin = poly_do_linearize(ctx, rewritten, &n_lin);
  ASSERT_NOT_NULL(lin);
  ASSERT_INT_EQ(poly_interp_eval(ctx, lin, n_lin, args, 1), 0);
  for (int i = 0; i < 8; i++)
    ASSERT_FLOAT_EQ(output[i], input[i % 4], 0.0);
  free(lin);
  poly_ctx_destroy(ctx);
  if (saved_image_copy) {
    setenv("IMAGE", saved_image_copy, 1);
    free(saved_image_copy);
  } else {
    unsetenv("IMAGE");
  }
  PASS();
}

TEST(codegen, post_index_strong_point_after_keeps_store) {
  /* e658743f2: even a point-valued AFTER must retain the gated write. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *two = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(2));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, two, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *cond = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, range, one, poly_arg_none());
  PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
  PolyUOp *coord =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_WEAKINT, cond, range, invalid, poly_arg_none());
  PolyUOp *buf = poly_test_uop_param(ctx, POLY_FLOAT32, -1, 0, POLY_ADDR_GLOBAL);
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, buf, coord, poly_arg_none());
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, index,
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0)), poly_arg_none()
  );
  PolyUOp *after = poly_uop2(
      ctx, POLY_OP_AFTER, POLY_FLOAT32,
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2.0)), store, poly_arg_none()
  );
  PolyUOp *outer = poly_uop3(
      ctx, POLY_OP_WHERE, POLY_FLOAT32, cond, after,
      poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(0.0)), poly_arg_none()
  );
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, outer, poly_arg_none());

  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(lowered);
  int n = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, lowered, &n);
  ASSERT_NOT_NULL(topo);
  ASSERT_INT_EQ(n, 17);
  ASSERT_INT_EQ(count_lin_ops(topo, n, POLY_OP_WHERE), 2);
  ASSERT_INT_EQ(count_lin_ops(topo, n, POLY_OP_STORE), 1);
  ASSERT_INT_EQ(count_lin_ops(topo, n, POLY_OP_AFTER), 1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_weak_preserves_invalid_base) {
  /* uop/weak.py:lower_weak_node commits concrete operands, but leaves
   * invalid bases untouched even when hidden beneath movement or DETACH. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  int64_t shape[] = {2};
  PolyUOp *expanded = poly_uop_expand(ctx, invalid, shape, 1);
  PolyUOp *variants[] = {invalid, expanded, poly_uop_alu1(ctx, POLY_OP_DETACH, expanded)};
  PolyDType strong_types[] = {POLY_FLOAT32, POLY_INT32};
  PolyDType weak_types[] = {POLY_WEAKFLOAT, POLY_WEAKINT};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      PolyUOp *strong = poly_uop_const(ctx, poly_arg_int(3), strong_types[j]);
      if (i) strong = poly_uop_expand(ctx, strong, shape, 1);
      PolyUOp *weak = poly_uop_cast(ctx, strong, weak_types[j]);
      PolyUOp *root = poly_uop_alu2(ctx, POLY_OP_ADD, weak, variants[i]);
      PolyUOp *lowered = poly_pm_rewrite(poly_pm_lower_weak(), ctx, root);
      ASSERT_NOT_NULL(lowered);
      ASSERT_INT_EQ(lowered->op, POLY_OP_CAST);
      ASSERT_INT_EQ(lowered->n_src, 1);
      ASSERT_TRUE(poly_dtype_eq(lowered->dtype, weak_types[j]));
      PolyUOp *add = lowered->src[0];
      ASSERT_INT_EQ(add->op, POLY_OP_ADD);
      ASSERT_INT_EQ(add->n_src, 2);
      ASSERT_PTR_EQ(add->src[1], variants[i]);
      ASSERT_TRUE(poly_dtype_eq(add->src[1]->dtype, POLY_BOOL));
      /* Movement now preserves the bounded integer value. */
      PolyDType concrete = strong_types[j];
      ASSERT_TRUE(poly_dtype_eq(add->dtype, concrete));
      ASSERT_PTR_EQ(add->src[0], poly_uop_cast(ctx, strong, concrete));
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_weak_comparison_legalizes_mixed_integer_operands) {
  /* Pinned tinygrad's GroupOp.Binary rule includes comparisons
   * (uop/ops.py:1657-1659): the result remains bool, but both weak-index
   * operands are cast to their least-upper concrete integer dtype. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buf32 = program_param(ctx, POLY_INT32, 1, 0);
  PolyUOp *buf64 = program_param(ctx, POLY_INT64, 1, 1);
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
  PolyUOp *idx32 = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, buf32, zero, poly_arg_none());
  PolyUOp *idx64 = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT64, buf64, zero, poly_arg_none());
  PolyUOp *load32 = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT32, idx32, poly_arg_none());
  PolyUOp *load64 = poly_uop1(ctx, POLY_OP_LOAD, POLY_INT64, idx64, poly_arg_none());
  PolyUOp *weak32 = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, load32, poly_arg_none());
  PolyUOp *weak64 = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, load64, poly_arg_none());
  PolyUOp *compare = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, weak32, weak64, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, compare, poly_arg_none());

  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(lowered);
  ASSERT_INT_EQ(lowered->op, POLY_OP_SINK);
  ASSERT_INT_EQ(lowered->n_src, 1);
  PolyUOp *root = lowered->src[0];
  ASSERT_INT_EQ(root->op, POLY_OP_CMPLT);
  ASSERT_TRUE(poly_dtype_eq(root->dtype, POLY_BOOL));
  ASSERT_INT_EQ(root->n_src, 2);
  ASSERT_INT_EQ(root->src[0]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(root->src[0]->dtype, POLY_INT64));
  PolyUOp *lowered_load32 = root->src[0]->src[0];
  ASSERT_INT_EQ(lowered_load32->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(lowered_load32->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_load32->src[0]->op, POLY_OP_INDEX);
  PolyUOp *lowered_buf32 = lowered_load32->src[0]->src[0];
  ASSERT_INT_EQ(lowered_buf32->op, POLY_OP_PARAM);
  ASSERT_TRUE(poly_dtype_eq(lowered_buf32->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered_buf32->arg.kind, POLY_ARG_PARAM);
  ASSERT_INT_EQ(lowered_buf32->arg.param->slot, 0);
  ASSERT_INT_EQ(lowered_buf32->src[0]->op, POLY_OP_CONST);
  ASSERT_PTR_EQ(lowered_buf32->src[0], buf32->src[0]);
  ASSERT_TRUE(poly_dtype_eq(lowered_buf32->src[0]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(root->src[1]->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(root->src[1]->dtype, POLY_INT64));
  ASSERT_INT_EQ(root->src[1]->src[0]->src[0]->arg.param->slot, 1);

  /* The weak wrappers are the provenance for this legalization. Pinned
   * pm_lower_weak leaves a raw mixed concrete comparison untouched so
   * validation can reject it; do not normalize arbitrary malformed IR. */
  PolyUOp *raw_compare = poly_uop2(ctx, POLY_OP_CMPLT, POLY_BOOL, load32, load64, poly_arg_none());
  PolyUOp *raw_sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, raw_compare, poly_arg_none());
  PolyUOp *raw_lowered = poly_apply_post_index_symbolic_stage(ctx, raw_sink);
  ASSERT_NOT_NULL(raw_lowered);
  ASSERT_INT_EQ(raw_lowered->src[0]->op, POLY_OP_CMPLT);
  ASSERT_TRUE(poly_dtype_eq(raw_lowered->src[0]->dtype, POLY_BOOL));
  ASSERT_INT_EQ(raw_lowered->src[0]->src[0]->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(raw_lowered->src[0]->src[0]->dtype, POLY_INT32));
  ASSERT_INT_EQ(raw_lowered->src[0]->src[1]->op, POLY_OP_LOAD);
  ASSERT_TRUE(poly_dtype_eq(raw_lowered->src[0]->src[1]->dtype, POLY_INT64));

  PolyUOp *out = program_param(ctx, POLY_INT32, 1, 2);
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_INT32, out, zero, poly_arg_none());
  PolyUOp *value = poly_uop1(ctx, POLY_OP_CAST, POLY_INT32, compare, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, value, poly_arg_none());
  PolyUOp *webgpu =
      poly_rewrite_webgpu(ctx, poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none()));
  ASSERT_NOT_NULL(webgpu);
  int n = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, webgpu, &n);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n; i++) {
    PolyDType scalar = topo[i]->dtype;
    ASSERT_TRUE(!poly_dtype_is_int(scalar) || scalar.bitsize != 64);
  }
  ASSERT_TRUE(poly_type_verify_program(ctx, webgpu));

  poly_ctx_destroy(ctx);
  PASS();
}

/* A value minted by the renderer must pass through pm_commit_weak again
 * before the final literal casts. */
static PolyUOp *test_renderer_mint_weak_from_neg(
    PolyCtx *ctx,
    PolyUOp *root,
    const PolyBindings *bindings
) {
  (void)bindings;
  if (!root || root->op != POLY_OP_NEG || root->n_src != 1 ||
      !poly_dtype_eq(root->dtype, POLY_FLOAT32))
    return NULL;
  PolyUOp *half = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(0.5));
  return poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, root->src[0], half, poly_arg_none());
}

TEST(codegen, final_renderer_matcher_recommits_weak_values) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *in = program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *out_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, out, range, poly_arg_none());
  PolyUOp *in_idx = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, in, range, poly_arg_none());
  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, in_idx, poly_arg_none());
  PolyUOp *neg = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out_idx, neg, poly_arg_none());
  PolyUOp *end_src[] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  PolyUPat *neg_pat = poly_upat_op(POLY_OP_NEG, NULL, 0, "u");
  PolyNamedRule rules[] = {POLY_RULE(neg_pat, test_renderer_mint_weak_from_neg)};
  PolyPatternMatcher *extra = poly_pm_new_named(rules, (int)(sizeof(rules) / sizeof(rules[0])));
  PolyRewriteOpts opts = {
      .optimize = false,

      .caps = poly_c_renderer_caps(),
      .extra_matcher = extra,
  };
  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(ctx, sink, opts);
  ASSERT_NOT_NULL(rewritten);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  int weak_literals = 0;
  PolyUOp *add = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (poly_dtype_is_weak(topo[i]->dtype)) {
      weak_literals++;
      ASSERT_INT_EQ(topo[i]->op, POLY_OP_CONST);
      for (int j = 0; j < n_topo; j++)
        for (int k = 0; k < topo[j]->n_src; k++)
          if (topo[j]->src[k] == topo[i]) {
            if (topo[j]->op == POLY_OP_PARAM) {
              ASSERT_PTR_EQ(topo[i], bound);
            } else {
              ASSERT_INT_EQ(topo[j]->op, POLY_OP_CAST);
              ASSERT_FALSE(poly_dtype_is_weak(topo[j]->dtype));
            }
          }
    }
    if (topo[i]->op == POLY_OP_ADD && poly_dtype_eq(topo[i]->dtype, POLY_FLOAT32)) add = topo[i];
  }
  ASSERT_NOT_NULL(add);
  ASSERT_TRUE(weak_literals >= 1);
  ASSERT_INT_EQ(add->n_src, 2);
  ASSERT_INT_EQ(add->src[1]->op, POLY_OP_CAST);
  ASSERT_TRUE(poly_dtype_eq(add->src[1]->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(add->src[1]->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(add->src[1]->src[0]->dtype, POLY_WEAKFLOAT));

  poly_pm_destroy(extra);
  poly_upat_free(neg_pat);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, weak_stack_rederives_dtype_from_committed_lanes) {
  /* Current STACK keeps its lane count in shape and re-derives only the
   * promoted scalar dtype (tinygrad/uop/ops.py:149-152). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *lanes[4];
  for (int i = 0; i < 4; i++)
    lanes[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(0.0));
  PolyUOp *stack = poly_uop_stack(ctx, lanes, 4);
  PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, stack, poly_arg_none());
  ASSERT_NOT_NULL(cast);

  PolyUOp *rewritten = poly_apply_post_index_symbolic_stage(ctx, cast);
  ASSERT_NOT_NULL(rewritten);
  ASSERT_INT_EQ(rewritten->op, POLY_OP_STACK);
  ASSERT_TRUE(poly_dtype_eq(rewritten->dtype, POLY_FLOAT32));
  ASSERT_INT_EQ(poly_uop_max_numel(ctx, rewritten), 4);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(ctx, rewritten, &n_topo);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n_topo; i++)
    ASSERT_TRUE(!poly_dtype_is_weak(topo[i]->dtype));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, lower_index_dtype_matches_pinned_range_bound_patterns) {
  /* Pinned pm_lower_weak matches a weak-wrapped RANGE bound regardless
   * of the RANGE's current dtype. Weak bounds choose int/long by overflow; an
   * explicitly concrete RANGE<long> with a concrete bound is unchanged. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *narrow_bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  PolyUOp *boundary_bound =
      poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(INT64_C(1) << 31));
  PolyUOp *wide_bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(INT64_C(1) << 40));
  PolyUOp *long_bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT64, poly_arg_int(16));
  PolyUOp *wrapped_int_bound = poly_uop1(
      ctx, POLY_OP_CAST, POLY_WEAKINT, poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(16)),
      poly_arg_none()
  );
  PolyUOp *ranges[5] = {
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, narrow_bound, poly_arg_range(0, POLY_AXIS_LOOP)),
      poly_uop1(
          ctx, POLY_OP_RANGE, POLY_WEAKINT, boundary_bound, poly_arg_range(1, POLY_AXIS_LOOP)
      ),
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, wide_bound, poly_arg_range(2, POLY_AXIS_LOOP)),
      poly_uop1(ctx, POLY_OP_RANGE, POLY_INT64, long_bound, poly_arg_range(3, POLY_AXIS_LOOP)),
      poly_uop1(
          ctx, POLY_OP_RANGE, POLY_INT32, wrapped_int_bound, poly_arg_range(4, POLY_AXIS_LOOP)
      ),
  };
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, ranges, 5, poly_arg_none());

  PolyUOp *lowered = poly_apply_post_index_symbolic_stage(ctx, sink);
  ASSERT_NOT_NULL(lowered);
  ASSERT_INT_EQ(lowered->op, POLY_OP_SINK);
  ASSERT_INT_EQ(lowered->n_src, 5);
  ASSERT_TRUE(poly_dtype_eq(lowered->src[0]->dtype, POLY_INT32));
  ASSERT_TRUE(poly_dtype_eq(lowered->src[0]->src[0]->dtype, POLY_INT32));
  ASSERT_TRUE(poly_dtype_eq(lowered->src[1]->dtype, POLY_INT64));
  ASSERT_TRUE(poly_dtype_eq(lowered->src[1]->src[0]->dtype, POLY_INT64));
  ASSERT_TRUE(poly_dtype_eq(lowered->src[2]->dtype, POLY_INT64));
  ASSERT_TRUE(poly_dtype_eq(lowered->src[2]->src[0]->dtype, POLY_INT64));
  ASSERT_PTR_EQ(lowered->src[3], ranges[3]);
  ASSERT_TRUE(poly_dtype_eq(lowered->src[3]->dtype, POLY_INT64));
  ASSERT_PTR_EQ(lowered->src[3]->src[0], long_bound);
  ASSERT_INT_EQ(lowered->src[4]->op, POLY_OP_RANGE);
  ASSERT_TRUE(poly_dtype_eq(lowered->src[4]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered->src[4]->n_src, 1);
  ASSERT_INT_EQ(lowered->src[4]->src[0]->op, POLY_OP_CONST);
  ASSERT_TRUE(poly_dtype_eq(lowered->src[4]->src[0]->dtype, POLY_INT32));
  ASSERT_INT_EQ(lowered->src[4]->src[0]->arg.kind, POLY_ARG_INT);
  ASSERT_INT_EQ(lowered->src[4]->src[0]->arg.i, 16);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, linearize_webgpu_reduce_emits_tinygrad_sized_shared_barrier) {
  /* tinygrad emits shared memory for this reduce, but with one local axis:
   * @workgroup_size(16). The regression is growing an extra local reduce axis
   * and producing @workgroup_size(16,256,1). */
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *a = poly_uop_buffer_f32(ctx, 4096);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *sum = poly_uop_sum_reduce(ctx, a, 0, 0);
  PolyUOp *store = poly_uop_store_val(ctx, out, sum);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  PolyUOp *linear_schedule = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear_schedule);

  bool found = false;
#ifdef POLY_HAS_CUDA
  bool cuda_found = false;
#endif
  for (int i = 0; i < linear_schedule->n_src; i++) {
    int n_lin = 0;
    PolyUOp **lin =
        poly_linearize_webgpu(ctx, poly_test_linear_call_body(linear_schedule, i), &n_lin);
    ASSERT_NOT_NULL(lin);
    char *wgsl = poly_render_wgsl(ctx, lin, n_lin, "reduce_webgpu");
    ASSERT_NOT_NULL(wgsl);
    int dims[3];
    int prod = wgsl_workgroup_product(wgsl, dims);
    ASSERT_TRUE(prod <= 256);
    ASSERT_INT_EQ(dims[0], 16);
    ASSERT_INT_EQ(dims[1], 1);
    ASSERT_INT_EQ(dims[2], 1);
    if (strstr(wgsl, "var<workgroup>") && strstr(wgsl, "workgroupBarrier();")) found = true;
    free(wgsl);
#ifdef POLY_HAS_CUDA
    /* Renderer-only parity: the same tinygrad-shaped LOCAL BUFFER must be
     * accepted by CUDA without probing or opening a CUDA runtime. */
    char *cuda = poly_render_cuda(ctx, lin, n_lin, "reduce_cuda", 256);
    ASSERT_NOT_NULL(cuda);
    if (strstr(cuda, "__shared__") && !strstr(cuda, "(null)")) cuda_found = true;
    free(cuda);
#endif
    free(lin);
  }

  poly_ctx_destroy(ctx);
  ASSERT_TRUE(found);
#ifdef POLY_HAS_CUDA
  ASSERT_TRUE(cuda_found);
#endif
  PASS();
}

TEST(codegen, linearize_webgpu_qwen_downproj_workgroup_matches_tinygrad) {
  /* Probe parity with tinygrad_latest:
   *   Tensor.empty((25,3072)).matmul(Tensor.empty((1024,3072)).T)
   * renders @workgroup_size(16), not @workgroup_size(16,256). */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = make_shaped_f32_buf(ctx, (int64_t[]){25, 3072}, 2);
  PolyUOp *w = make_shaped_f32_buf(ctx, (int64_t[]){1024, 3072}, 2);
  PolyUOp *wt = poly_uop_permute(ctx, w, (int64_t[]){1, 0}, 2);
  PolyUOp *y = poly_uop_dot(ctx, x, wt);
  PolyUOp *out = make_shaped_f32_buf(ctx, (int64_t[]){25, 1024}, 2);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, y));

  PolyUOp *linear_schedule = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear_schedule);
  ASSERT_INT_EQ(linear_schedule->n_src, 1);

  int n_lin = 0;
  PolyUOp **lin =
      poly_linearize_webgpu(ctx, poly_test_linear_call_body(linear_schedule, 0), &n_lin);
  ASSERT_NOT_NULL(lin);
  ASSERT_INT_EQ(count_special_named(lin, n_lin, "gidx0"), 1);
  ASSERT_INT_EQ(count_special_named(lin, n_lin, "gidx1"), 1);
  ASSERT_INT_EQ(count_special_named(lin, n_lin, "lidx0"), 1);
  ASSERT_INT_EQ((int)special_bound_hi_named(lin, n_lin, "gidx0"), 16);
  ASSERT_INT_EQ((int)special_bound_hi_named(lin, n_lin, "gidx1"), 25);
  ASSERT_INT_EQ((int)special_bound_hi_named(lin, n_lin, "lidx0"), 16);
  char *wgsl = poly_render_wgsl(ctx, lin, n_lin, "qwen_downproj");
  ASSERT_NOT_NULL(wgsl);

  int dims[3];
  int prod = wgsl_workgroup_product(wgsl, dims);
  ASSERT_TRUE(prod <= 256);
  ASSERT_INT_EQ(dims[0], 16);
  ASSERT_INT_EQ(dims[1], 1);
  ASSERT_INT_EQ(dims[2], 1);
  ASSERT_TRUE(strstr(wgsl, "@workgroup_size(16,256") == NULL);

  free(wgsl);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, full_rewrite_post_index_lowering_narrows_i64_addressing) {
  VecKernel k = make_vec_copy_with_weak_index_expr(32);
  PolyRewriteOpts opts = {
      .optimize = false,

      .caps = {.max_vec_width = 1},
      .device = POLY_DEVICE_WEBGPU,
  };

  PolyUOp *rewritten = poly_full_rewrite_to_sink_ex(k.ctx, k.sink, opts);
  ASSERT_NOT_NULL(rewritten);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(k.ctx, rewritten, &n_topo);
  ASSERT_TRUE(n_topo > 0);
  ASSERT_INT_EQ(count_indexes_with_i64_addr(topo, n_topo), 0);

  poly_ctx_destroy(k.ctx);
  PASS();
}

TEST(codegen, full_rewrite_lowers_weakint_like_address_dtype) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDType weak_like = POLY_WEAKINT;
  weak_like.bitsize = 144;

  PolyUOp *p0 = program_param(ctx, POLY_FLOAT32, 32, 0);
  PolyUOp *p1 = program_param(ctx, POLY_FLOAT32, 32, 1);
  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(32));
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, weak_like, poly_arg_int(1));
  PolyUOp *addr = poly_uop2(ctx, POLY_OP_ADD, weak_like, range, one, poly_arg_none());
  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, addr, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());
  PolyUOp *load0 = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx1, load0, poly_arg_none());
  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n_lin = 0;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n_lin);
  ASSERT_NOT_NULL(lin);
  for (int i = 0; i < n_lin; i++) {
    if (!poly_dtype_is_weak(lin[i]->dtype)) continue;
    ASSERT_INT_EQ(lin[i]->op, POLY_OP_CONST);
    bool casted = false;
    for (int j = 0; j < n_lin; j++)
      if (lin[j]->op == POLY_OP_CAST && lin[j]->n_src == 1 && lin[j]->src[0] == lin[i] &&
          !poly_dtype_is_weak(lin[j]->dtype))
        casted = true;
    ASSERT_TRUE(casted);
  }

  char *src = poly_render_c(ctx, lin, n_lin, "index_like_addr");
  ASSERT_NOT_NULL(src);
  ASSERT_TRUE(strstr(src, " weakint ") == NULL);

  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(codegen, linearize_webgpu_narrows_i64_addressing) {
  VecKernel k = make_vec_copy_with_weak_index_expr(32);
  int n_lin = 0;
  PolyUOp **lin = poly_linearize_webgpu(k.ctx, k.sink, &n_lin);
  ASSERT_NOT_NULL(lin);
  ASSERT_TRUE(n_lin > 0);
  ASSERT_INT_EQ(count_indexes_with_i64_addr(lin, n_lin), 0);

  free(lin);
  poly_ctx_destroy(k.ctx);
  PASS();
}

/* Unary op end-to-end */

TEST(codegen, e2e_neg) {
  /* b[i] = -a[i] for i in 0..5 */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0 = program_param(ctx, POLY_FLOAT32, 6, 0);
  PolyUOp *p1 = program_param(ctx, POLY_FLOAT32, 6, 1);

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(6));
  PolyUOp *range = poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_int(0));

  PolyUOp *idx0 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p0, range, poly_arg_none());
  PolyUOp *idx1 = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, p1, range, poly_arg_none());

  PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx0, poly_arg_none());
  PolyUOp *neg = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, load, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, idx1, neg, poly_arg_none());

  PolyUOp *end_src[2] = {store, range};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, end_src, 2, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, end, poly_arg_none());

  int n;
  PolyUOp **lin = poly_test_full_rewrite_and_linearize(ctx, sink, &n);
  char *src = poly_render_c(ctx, lin, n, "vecneg");

  PolyProgram *prog = poly_compile_c(src, "vecneg");
  ASSERT_NOT_NULL(prog);

  float a[6] = {1.0f, -2.5f, 3.14f, 0.0f, -100.0f, 42.0f};
  float b[6] = {0};

  void *args[2] = {a, b};
  poly_program_call(prog, args, 2);

  for (int i = 0; i < 6; i++) {
    ASSERT_FLOAT_EQ(b[i], -a[i], 1e-6);
  }

  poly_program_destroy(prog);
  free(src);
  free(lin);
  poly_ctx_destroy(ctx);
  PASS();
}
TEST(codegen, custom_formatter_rejects_missing_source_array) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_const(ctx, poly_arg_float(1.0), POLY_FLOAT32);
  PolyUOp *custom = poly_uop1(ctx, POLY_OP_CUSTOMI, POLY_FLOAT32, x, poly_arg_str("{}"));
  char *rendered = poly_render_custom(custom, NULL);
  bool rejected = rendered == NULL;
  free(rendered);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
}

TEST(codegen, gpudims_amd_combined_grid_limit) {
  /* HIPRenderer limits grid*block, while CUDA has independent axis caps. */
  const char *devices[] = {"AMD", "CUDA"};
  for (int d = 0; d < 2; d++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *ranges[] = {
        poly_uop_range(ctx, 33554432, 0, POLY_AXIS_GLOBAL),
        poly_uop_range(ctx, 256, 1, POLY_AXIS_LOCAL)};
    PolyUOp *sink = poly_test_kernel_sink(ctx, ranges, 2, "combined_grid_limit");
    PolyRendererCaps caps = {
        .device = devices[d], .has_local = true, .global_max = {INT32_MAX, 65535, 65535}};
    PolyUOp *out = poly_add_gpudims_ex(ctx, sink, caps);
    int n = 0;
    PolyUOp **topo = out ? poly_uop_toposort(ctx, out, &n) : NULL;
    int64_t x = special_bound_hi_named(topo, n, "gidx0");
    int64_t y = special_bound_hi_named(topo, n, "gidx1");
    int64_t local = special_bound_hi_named(topo, n, "lidx0");
    bool ok = out && x == (d == 0 ? 8388608 : 33554432) && local == 256 && (d != 0 || y == 4);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(codegen, shared_store_rejects_missing_local_writers) {
  const PolyAxisType kinds[] = {POLY_AXIS_LOCAL, POLY_AXIS_GROUP_REDUCE, POLY_AXIS_WARP};
  for (int k = 0; k < 4; k++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *x = poly_uop_range(ctx, 4, 0, POLY_AXIS_GROUP_REDUCE);
    PolyUOp *bound =
        k == 3 ? poly_uop_variable(
                     ctx, "lanes", poly_arg_int(1), poly_arg_int(3), POLY_WEAKINT, 1, false
                 )
               : poly_uop_const_int(ctx, 3);
    PolyUOp *y =
        poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(1, kinds[k % 3]));
    PolyUOp *buf = poly_test_uop_param(ctx, POLY_FLOAT32, 4, 0, POLY_ADDR_LOCAL);
    PolyUOp *idx = poly_uop_index(ctx, buf, &x, 1);
    PolyUOp *store = poly_uop_store(ctx, idx, poly_uop_cast(ctx, x, POLY_FLOAT32));
    PolyUOp *roots[] = {store, y};
    PolyUOp *sink = poly_test_kernel_sink(ctx, roots, 2, "duplicate_shared_writers");
    bool rejected = poly_add_gpudims(ctx, sink) == NULL;
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(rejected);
  }
  PASS();
}

TEST(codegen, shared_store_admission_preserves_existing_domains) {
  for (int mode = 0; mode < 4; mode++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *x = poly_uop_range(ctx, 4, 0, POLY_AXIS_LOCAL);
    PolyUOp *y = poly_uop_range(ctx, mode == 0 ? 1 : 3, 1, POLY_AXIS_LOCAL);
    PolyUOp *buf =
        poly_test_uop_param(ctx, POLY_FLOAT32, 12, 0, mode == 3 ? POLY_ADDR_REG : POLY_ADDR_LOCAL);
    PolyUOp *coord = x;
    if (mode == 1)
      coord = poly_uop_alu2(
          ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, x, poly_uop_const_int(ctx, 3)), y
      );
    PolyUOp *idx = poly_uop_index(ctx, buf, &coord, 1);
    PolyUOp *value = poly_uop_cast(ctx, x, POLY_FLOAT32);
    PolyUOp *store = poly_uop_store(ctx, idx, value);
    if (mode == 2)
      store = poly_uop3(
          ctx, POLY_OP_STORE, POLY_VOID, idx, value,
          poly_uop_eq(ctx, y, poly_uop_const_int(ctx, 0)), poly_arg_none()
      );
    PolyUOp *load = poly_uop1(ctx, POLY_OP_LOAD, POLY_FLOAT32, idx, poly_arg_none());
    PolyUOp *roots[] = {store, load, y};
    PolyUOp *out = poly_add_gpudims(ctx, poly_test_kernel_sink(ctx, roots, 3, "admitted_store"));
    /* This is only gpudims admission. Existing predicated STORE handling in
     * later passes is unchanged; this does not newly admit gated coalescing. */
    bool ok = out && out->src[0]->n_src == (mode == 2 ? 3 : 2) &&
              out->src[0]->src[0] == out->src[1]->src[0];
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(codegen, explicit_independent_groups_rejected_before_emission) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = make_shaped_f32_buf(ctx, (int64_t[]){4, 64}, 2);
  PolyUOp *b = make_shaped_f32_buf(ctx, (int64_t[]){4, 96}, 2);
  PolyUOp *value =
      poly_uop_add(ctx, poly_uop_sum_reduce(ctx, a, 1, 0), poly_uop_sum_reduce(ctx, b, 1, 0));
  PolyUOp *output = NULL;
  PolyVarBinding *vars = NULL;
  int nvars = 0;
  PolyUOp *linear = poly_linear_with_vars(ctx, &value, 1, &output, &vars, &nvars);
  free(vars);
  bool ok = linear && linear->n_src == 1 && nvars == 0;
  if (ok) {
    PolyUOp *body = poly_test_linear_call_body(linear, 0);
    PolyOpt opts[] = {
        {.op = POLY_OPT_GROUP, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 8},
        {.op = POLY_OPT_GROUP,
         .has_axis = true,
         .axis = 1,
         .arg_kind = POLY_OPT_ARG_INT,
         .arg = 8}};
    PolyKernelInfo info = *body->arg.kernel_info;
    info.has_opts_to_apply = true;
    info.opts_to_apply = opts;
    info.n_opts_to_apply = 2;
    body =
        poly_uop(ctx, body->op, body->dtype, body->src, body->n_src, poly_arg_kernel_info(&info));
    PolyUOp *result = poly_full_rewrite_to_sink_ex(
        ctx, body,
        (PolyRewriteOpts
        ){.optimize = true,
          .device = POLY_DEVICE_WEBGPU,
          .caps = {.device = "WEBGPU", .has_local = true, .shared_max = 32768}}
    );
    ok = result == NULL;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, broadcast_reduction_matvec_admission) {
  const int widths[] = {16, 32, 64, 256, 512};
  for (int k = 0; k < 5; k++) {
    PolyCtx *ctx = poly_ctx_new();
    int64_t shape[] = {widths[k]};
    PolyUOp *a = make_shaped_f32_buf(ctx, shape, 1);
    PolyUOp *b = make_shaped_f32_buf(ctx, shape, 1);
    PolyUOp *square = poly_uop_mul(ctx, b, b);
    PolyUOp *value = poly_uop_mul(ctx, a, poly_uop_sum_reduce(ctx, square, 0, 0));
    PolyUOp *output = NULL;
    PolyVarBinding *vars = NULL;
    int nvars = 0;
    PolyUOp *linear = poly_linear_with_vars(ctx, &value, 1, &output, &vars, &nvars);
    free(vars);
    bool ok = linear && linear->n_src == 1 && nvars == 0;
    if (ok) {
      PolyUOp *body = poly_test_linear_call_body(linear, 0);
      PolyUOp *result = poly_full_rewrite_to_sink_ex(
          ctx, body,
          (PolyRewriteOpts
          ){.optimize = true,
            .device = POLY_DEVICE_WEBGPU,
            .caps = {.device = "WEBGPU", .has_local = true, .shared_max = 32768}}
      );
      ok = result != NULL;
    }
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(codegen, broadcast_row_normalization_admission) {
  const int shapes[][2] = {{3, 16}, {3, 32}, {5, 64}, {17, 16}, {3, 256}};
  for (int k = 0; k < 5; k++) {
    PolyCtx *ctx = poly_ctx_new();
    int64_t shape[] = {shapes[k][0], shapes[k][1]};
    PolyUOp *a = make_shaped_f32_buf(ctx, shape, 2);
    PolyUOp *b = make_shaped_f32_buf(ctx, shape, 2);
    PolyUOp *sum = poly_uop_sum_reduce(ctx, poly_uop_mul(ctx, b, b), 1, 1);
    PolyUOp *value = poly_uop_div(ctx, a, poly_uop_alu1(ctx, POLY_OP_SQRT, sum));
    PolyUOp *output = NULL;
    PolyVarBinding *vars = NULL;
    int nvars = 0;
    PolyUOp *linear = poly_linear_with_vars(ctx, &value, 1, &output, &vars, &nvars);
    free(vars);
    bool ok = linear && linear->n_src > 0 && nvars == 0;
    for (int j = 0; ok && j < linear->n_src; j++) {
      PolyUOp *body = poly_test_linear_call_body(linear, j);
      PolyUOp *result = poly_full_rewrite_to_sink_ex(
          ctx, body,
          (PolyRewriteOpts
          ){.optimize = true,
            .device = POLY_DEVICE_WEBGPU,
            .caps = {.device = "WEBGPU", .has_local = true, .shared_max = 32768}}
      );
      ok = result != NULL;
    }
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(codegen, broadcast_reduction_preserves_nonshared_matvec_options) {
  const char *keys[] = {"MV", "MV_BLOCKSIZE", "MV_THREADS_PER_ROW", "MV_ROWS_PER_THREAD"};
  char *saved[4];
  for (int i = 0; i < 4; i++) {
    saved[i] = getenv(keys[i]) ? strdup(getenv(keys[i])) : NULL;
    unsetenv(keys[i]);
  }
  bool ok = true;
  const int choices[][2] = {{1, 4}, {8, 1}, {1, 1}};
  for (int mode = 0; mode < 3; mode++) {
    int threads = choices[mode][0], block = choices[mode][1];
    setenv(keys[1], block == 1 ? "1" : "4", 1);
    setenv(keys[2], threads == 1 ? "1" : "8", 1);
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *g = poly_uop_range(ctx, 16, 0, POLY_AXIS_GLOBAL);
    PolyUOp *r = poly_uop_range(ctx, 16, 1, POLY_AXIS_REDUCE);
    PolyUOp *x = poly_test_program_param(ctx, POLY_FLOAT32, 16, 0);
    PolyUOp *y = poly_test_program_param(ctx, POLY_FLOAT32, 16, 1);
    PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, 16, 2);
    PolyUOp *xv = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, x, g, poly_arg_none());
    PolyUOp *yv = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, y, r, poly_arg_none());
    PolyUOp *sum = poly_uop2(
        ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_mul(ctx, yv, yv), r,
        poly_arg_reduce(POLY_OP_ADD, 0)
    );
    PolyUOp *store =
        poly_uop_store(ctx, poly_uop_index(ctx, out, &g, 1), poly_uop_mul(ctx, xv, sum));
    PolyUOp *end = poly_uop2(ctx, POLY_OP_END, POLY_VOID, store, g, poly_arg_none());
    PolyUOp *sink = poly_test_kernel_sink(ctx, &end, 1, "broadcast_control");
    PolyRendererCaps caps = {.device = "WEBGPU", .has_local = true, .shared_max = 32768};
    PolyOpt opts[3];
    int n = 0;
    if (threads > 1)
      opts[n++] = (PolyOpt
      ){.op = POLY_OPT_GROUP,
        .has_axis = true,
        .axis = 0,
        .arg_kind = POLY_OPT_ARG_INT,
        .arg = threads};
    if (block > 1)
      opts[n++] = (PolyOpt
      ){.op = POLY_OPT_LOCAL,
        .has_axis = true,
        .axis = 0,
        .arg_kind = POLY_OPT_ARG_INT,
        .arg = block};
    opts[n++] = (PolyOpt
    ){.op = POLY_OPT_UPCAST, .has_axis = true, .axis = 0, .arg_kind = POLY_OPT_ARG_INT, .arg = 4};
    ok &= policy_matches(ctx, sink, caps, opts, n);
    poly_ctx_destroy(ctx);
  }
  for (int i = 0; i < 4; i++) {
    if (saved[i])
      setenv(keys[i], saved[i], 1);
    else
      unsetenv(keys[i]);
    free(saved[i]);
  }
  ASSERT_TRUE(ok);
  PASS();
}

/* Explicit fused row-normalization kernel: B is not divisible by 16, D is.
 * The only matvec-eligible output axis D is absent from the reduction. */
static PolyUOp *review_row_kernel(PolyCtx *ctx, int b, int d) {
  PolyUOp *g = poly_uop_range(ctx, b, 0, POLY_AXIS_GLOBAL);
  PolyUOp *h = poly_uop_range(ctx, d, 1, POLY_AXIS_GLOBAL);
  PolyUOp *r = poly_uop_range(ctx, d, 2, POLY_AXIS_REDUCE);
  PolyUOp *base = poly_uop_mul(ctx, g, poly_uop_const_int(ctx, d));
  PolyUOp *oi = poly_uop_add(ctx, base, h), *yi = poly_uop_add(ctx, base, r);
  PolyUOp *x = poly_test_program_param(ctx, POLY_FLOAT32, b * d, 0);
  PolyUOp *y = poly_test_program_param(ctx, POLY_FLOAT32, b * d, 1);
  PolyUOp *out = poly_test_program_param(ctx, POLY_FLOAT32, b * d, 2);
  PolyUOp *xv = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, x, oi, poly_arg_none());
  PolyUOp *yv = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, y, yi, poly_arg_none());
  PolyUOp *sum = poly_uop2(
      ctx, POLY_OP_REDUCE, POLY_FLOAT32, poly_uop_mul(ctx, yv, yv), r,
      poly_arg_reduce(POLY_OP_ADD, 0)
  );
  PolyUOp *value = poly_uop_div(ctx, xv, poly_uop_alu1(ctx, POLY_OP_SQRT, sum));
  PolyUOp *store = poly_uop_store(ctx, poly_uop_index(ctx, out, &oi, 1), value);
  PolyUOp *ends[] = {store, g, h};
  PolyUOp *end = poly_uop(ctx, POLY_OP_END, POLY_VOID, ends, 3, poly_arg_none());
  return poly_test_kernel_sink(ctx, &end, 1, "broadcast_row_normalization");
}

TEST(codegen, broadcast_fused_row_normalization_admission) {
  const int shapes[][2] = {{3, 16}, {3, 32}, {5, 64}, {17, 16}, {3, 256}};
  for (int i = 0; i < 5; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *sink = review_row_kernel(ctx, shapes[i][0], shapes[i][1]);
    PolyUOp *result = poly_full_rewrite_to_sink_ex(
        ctx, sink,
        (PolyRewriteOpts
        ){.optimize = true,
          .device = POLY_DEVICE_WEBGPU,
          .caps = {.device = "WEBGPU", .has_local = true, .shared_max = 32768}}
    );
    bool ok = result != NULL;
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(codegen, broadcast_reduction_preserves_rejected_group) {
  const char *keys[] = {"MV", "MV_BLOCKSIZE", "MV_THREADS_PER_ROW", "MV_ROWS_PER_THREAD"};
  const char *values[] = {"1", "4", "16384", "4"};
  char *saved[4];
  for (int i = 0; i < 4; i++) {
    saved[i] = getenv(keys[i]) ? strdup(getenv(keys[i])) : NULL;
    setenv(keys[i], values[i], 1);
  }
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = review_row_kernel(ctx, 3, 16384);
  PolyRendererCaps caps = {.device = "WEBGPU", .has_local = true, .shared_max = 32768};
  /* GROUP needs 64 KiB and is optional. Its rejection leaves the original
   * LOCAL/UPCAST schedule valid, so broadcast admission must preserve it. */
  PolyOpt opts[] = {
      {.op = POLY_OPT_LOCAL, .has_axis = true, .axis = 1, .arg_kind = POLY_OPT_ARG_INT, .arg = 4},
      {.op = POLY_OPT_UPCAST, .has_axis = true, .axis = 1, .arg_kind = POLY_OPT_ARG_INT, .arg = 4}};
  bool ok = policy_matches(ctx, sink, caps, opts, 2);
  poly_ctx_destroy(ctx);
  for (int i = 0; i < 4; i++) {
    if (saved[i])
      setenv(keys[i], saved[i], 1);
    else
      unsetenv(keys[i]);
    free(saved[i]);
  }
  ASSERT_TRUE(ok);
  PASS();
}
