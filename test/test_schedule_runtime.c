/* Current Tinygrad LINEAR compilation and execution gates. */

#define _POSIX_C_SOURCE 200809L
#include "test_harness.h"
#include <limits.h>

#include "../src/ctx.h"
#include "../src/error.h"
#include "../src/arena.h"
#include "../src/interp.h"
#include "../src/ir.h"
#include "../src/device.h"
#include "../src/engine/jit.h"
#include "../src/engine/realize.h"
#include "../src/engine/schedule.h"
#include "../src/frontend.h"
#include "../src/codegen/codegen.h"
#include "../src/codegen/late/linearizer.h"
#include "../src/schedule/memory.h"
#include "../src/runtime/support/memory.h"
#include "../src/schedule/rangeify.h"
#include "../src/schedule/schedule.h"
#include "../src/uop/spec.h"
#include "../src/uop/ops.h"
#include "../src/tensor.h"

TEST(schedule_runtime, cpu_pool_admission_uses_actual_work) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *batch =
      poly_uop_variable(ctx, "batch", poly_arg_int(1), poly_arg_int(221), POLY_INT64, 1, false);
  PolyUOp *ops = poly_uop_alu2(
      ctx, POLY_OP_MUL, batch, poly_uop0(ctx, POLY_OP_CONST, POLY_INT64, poly_arg_int(131072))
  );
  PolyVarBinding bind = {.var = batch, .value = 1};
  ASSERT_TRUE(poly_cpu_serial_launch(ops, 1, 16, &bind, 1));
  bind.value = 7;
  ASSERT_TRUE(poly_cpu_serial_launch(ops, 1, 16, &bind, 1));
  bind.value = 16;
  ASSERT_TRUE(!poly_cpu_serial_launch(ops, 1, 16, &bind, 1));
  bind.value = 221;
  ASSERT_TRUE(!poly_cpu_serial_launch(ops, 1, 16, &bind, 1));
  bind.value = 1;
  ASSERT_TRUE(!poly_cpu_serial_launch(ops, 0, 16, &bind, 1));
  ASSERT_TRUE(!poly_cpu_serial_launch(ops, 1, 1, &bind, 1));
  ASSERT_TRUE(!poly_cpu_serial_launch(ops, 1, 16, NULL, 0));
  ASSERT_TRUE(!poly_cpu_serial_launch(NULL, 1, 16, &bind, 1));
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_INT64, poly_arg_int(0));
  ASSERT_TRUE(!poly_cpu_serial_launch(zero, 1, 16, &bind, 1));
  PolyUOp *negative = poly_uop0(ctx, POLY_OP_CONST, POLY_INT64, poly_arg_int(-1));
  ASSERT_TRUE(!poly_cpu_serial_launch(negative, 1, 16, &bind, 1));
  poly_ctx_destroy(ctx);
  PASS();
}

static int execution_owner_probe(void *self, void **args, int n_args) {
  PolyRunner *runner = self;
  (*(int *)runner->handle)++;
  runner->elapsed_us = 1;
  return 0;
}

static PolyUOp *cache_clear_schedule(PolyCtx *ctx, int size) {
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, size, POLY_DEVICE_INTERP);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, size, POLY_DEVICE_INTERP);
  PolyUOp *requested[] = {poly_uop_add(ctx, a, b)}, *outputs[1] = {NULL};
  PolyUOp *call = poly_transform_to_call(ctx, requested, 1, outputs);
  PolyVarBinding *vars = NULL;
  int n_vars = 0;
  PolyUOp *linear = call ? poly_create_linear_with_vars(ctx, call, &vars, &n_vars) : NULL;
  free(vars);
  return linear;
}

TEST(schedule_runtime, selected_gemm_materializes_once) {
  for (int mode = 0; mode < 9; mode++) {
    PolyCtx *ctx = poly_ctx_new();
    /* This tests selected kernels, independently of the process default. */
    poly_ctx_set_kernel_policy(ctx, 1);
    int cols = mode == 6 ? 32 : mode == 7 ? 5 : 4;
    PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 32, POLY_DEVICE_WASM);
    PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, cols * 32, POLY_DEVICE_WASM);
    a = poly_uop_reshape(ctx, a, (int64_t[]){1, 32}, 2);
    b = poly_uop_reshape(ctx, b, (int64_t[]){cols, 32}, 2);
    PolyUOp *input = mode == 8 ? poly_uop_add(ctx, a, poly_uop_const_float(ctx, 1)) : a;
    PolyUOp *dot = poly_uop_dot(ctx, input, poly_uop_permute(ctx, b, (int64_t[]){1, 0}, 2));
    PolyUOp *requested[] = {dot, NULL}, *target = NULL;
    if (mode == 1) requested[0] = poly_uop_reshape(ctx, dot, (int64_t[]){cols}, 1);
    if (mode == 2) requested[0] = poly_uop_contiguous(ctx, dot);
    if (mode == 3) requested[0] = poly_uop_add(ctx, dot, poly_uop_const_float(ctx, 1));
    if (mode == 4) requested[1] = poly_uop_add(ctx, dot, poly_uop_const_float(ctx, 1));
    if (mode == 5 || mode == 6) {
      target = mode == 6
                   ? a
                   : poly_uop_reshape(
                         ctx, poly_test_buffer_on_device(ctx, POLY_FLOAT32, cols, POLY_DEVICE_WASM),
                         (int64_t[]){1, cols}, 2
                     );
      requested[0] = poly_uop_after(ctx, target, poly_uop_store_val(ctx, target, dot));
    }
    PolyUOp *outputs[2] = {0};
    PolyUOp *call = poly_transform_to_call(ctx, requested, mode == 4 ? 2 : 1, outputs);
    PolyVarBinding *vars = NULL;
    int n_vars = 0;
    PolyUOp *linear = call ? poly_create_linear_with_vars(ctx, call, &vars, &n_vars) : NULL;
    int kernels = linear ? linear->n_src : -1;
    bool shape = outputs[0] && poly_uop_ndim(ctx, outputs[0]) == (mode == 1 ? 1 : 2) &&
                 poly_shape_numel(poly_uop_max_shape_cached(ctx, outputs[0])) == cols;
    bool identity =
        !target || poly_uop_get_buffer_identity(outputs[0]) == poly_uop_get_buffer_identity(target);
    if (mode == 4)
      identity &=
          poly_uop_get_buffer_identity(outputs[0]) != poly_uop_get_buffer_identity(outputs[1]);
    free(vars);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(shape);
    ASSERT_TRUE(identity);
    /* Assignment (including an aliased input) keeps its destination and copy.
     * Shared results execute once; computed inputs and epilogues need one more
     * kernel. A column tail is a second provider CALL, not an output copy. */
    int expected = mode <= 2 ? 1 : 2;
    if (kernels != expected) fprintf(stderr, "selected GEMM mode%d: ", mode);
    ASSERT_INT_EQ(kernels, expected);
  }
  PASS();
}

TEST(schedule_runtime, cache_does_not_own_source_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 8, POLY_DEVICE_INTERP);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 8, POLY_DEVICE_INTERP);
  PolyUOp *requested[] = {poly_uop_add(ctx, a, b)}, *outputs[1];
  PolyUOp *call = poly_transform_to_call(ctx, requested, 1, outputs);
  ASSERT_NOT_NULL(call);
  PolyUOp *source = call->src[0];
  PolyVarBinding *vars = NULL;
  int n_vars = 0;
  ASSERT_NOT_NULL(poly_create_linear_with_vars(ctx, call, &vars, &n_vars));
  free(vars);
  ASSERT_INT_EQ((int)poly_schedule_cache_len(ctx), 1);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_FALSE(poly_ctx_owns_ptr(ctx, source));
  ASSERT_INT_EQ((int)poly_schedule_cache_len(ctx), 1);
  ASSERT_NOT_NULL(cache_clear_schedule(ctx, 8));
  ASSERT_INT_EQ((int)poly_schedule_cache_len(ctx), 1);
  ASSERT_INT_EQ(poly_schedule_cache_clear(ctx), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, failed_batch_invalidates_written_prefix_only) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *untouched = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  float old = 3, value = 0;
  ASSERT_INT_EQ(poly_buffer_write(ctx, out, &old, sizeof(old)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, untouched, &old, sizeof(old)), 0);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *idx = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &idx, 1),
      poly_uop_const_float(ctx, 7), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "failure_prefix");
  PolyUOp *first = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  PolyUOp *bad =
      poly_uop0(ctx, POLY_OP_CUSTOM_FUNCTION, POLY_VOID, poly_arg_str("invalid execution body"));
  PolyUOp *calls[] = {
      first, poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, bad, untouched, poly_arg_none()),
      poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, untouched, poly_arg_none())};
  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 3, poly_arg_none());
  ASSERT_INT_EQ(poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, false, false), -1);
  ASSERT_INT_EQ((int)ctx->launch_count, 1);
  ASSERT_TRUE(poly_buffer_failed(poly_buffer_get(ctx, out)));
  ASSERT_INT_EQ(poly_buffer_read(ctx, out, &value, sizeof(value)), -1);
  ASSERT_INT_EQ(poly_buffer_read(ctx, untouched, &value, sizeof(value)), 0);
  ASSERT_TRUE(value == old);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, realization_snapshot_restores_noninvertible_map) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyUOp *common = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyTensor *x =
      poly_tensor_create_with_roots(ctx, NULL, a, POLY_TENSOR_VALUE, POLY_DEVICE_INTERP);
  PolyTensor *y =
      poly_tensor_create_with_roots(ctx, NULL, b, POLY_TENSOR_VALUE, POLY_DEVICE_INTERP);
  PolyUOp *from[] = {a, b}, *to[] = {common, common};
  PolyTensorRealizeSnapshot *snapshots = NULL;
  int n = 0;
  ASSERT_INT_EQ(
      poly_tensor_apply_realize_map_tracked(ctx, from, to, 2, POLY_DEVICE_AUTO, &snapshots, &n), 0
  );
  ASSERT_INT_EQ(n, 2);
  ASSERT_TRUE(poly_tensor_uop_physical(x) == common && poly_tensor_uop_physical(y) == common);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_tensor_finish_realize_map(ctx, snapshots, n, false), 0);
  ASSERT_TRUE(poly_tensor_uop_physical(x) == a && poly_tensor_uop_physical(y) == b);
  poly_tensor_release(x);
  poly_tensor_release(y);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, schedule_cache_clear_growth_and_repopulation) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_schedule_cache_clear(ctx), 0);
  for (int round = 0; round < 3; round++) {
    for (int size = 2; size < 10; size++)
      ASSERT_NOT_NULL(cache_clear_schedule(ctx, size));
    ASSERT_INT_EQ((int)poly_schedule_cache_len(ctx), 8);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_TRUE(poly_map_len(ctx->retained_uops) > 0);
    ASSERT_INT_EQ(poly_schedule_cache_clear(ctx), 0);
    ASSERT_INT_EQ((int)poly_schedule_cache_len(ctx), 0);
    ASSERT_INT_EQ((int)poly_map_len(ctx->retained_uops), 0);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_INT_EQ((int)poly_map_len(ctx->uop_storage), 0);
    ASSERT_INT_EQ(poly_schedule_cache_clear(ctx), 0);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, schedule_cache_clear_preserves_independent_owner) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *linear = cache_clear_schedule(ctx, 4);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
  ASSERT_INT_EQ(poly_schedule_cache_clear(ctx), 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_TRUE(poly_ctx_owns_ptr(ctx, linear));
  ASSERT_INT_EQ(linear->op, POLY_OP_LINEAR);
  ASSERT_TRUE(linear->n_src > 0);
  poly_uop_release(ctx, linear);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ((int)poly_map_len(ctx->uop_storage), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, schedule_cache_clear_rejects_busy_without_mutation) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(cache_clear_schedule(ctx, 4));
  size_t count = poly_map_len(ctx->retained_uops);
  ctx->execution_depth++;
  int running = poly_schedule_cache_clear(ctx);
  ASSERT_INT_EQ(poly_ctx_clear_caches(ctx), -1);
  ctx->execution_depth--;
  ctx->collecting = true;
  int collecting = poly_schedule_cache_clear(ctx);
  ASSERT_INT_EQ(poly_ctx_clear_caches(ctx), -1);
  ctx->collecting = false;
  PolyJit *jit = poly_jit_new(ctx);
  ASSERT_NOT_NULL(jit);
  ctx->active_jit_capture = jit;
  int capturing = poly_schedule_cache_clear(ctx);
  ASSERT_INT_EQ(poly_ctx_clear_caches(ctx), -1);
  ctx->active_jit_capture = NULL;
  ASSERT_INT_EQ(running, -1);
  ASSERT_INT_EQ(collecting, -1);
  ASSERT_INT_EQ(capturing, -1);
  ASSERT_INT_EQ(poly_schedule_cache_clear(NULL), -1);
  ASSERT_INT_EQ(poly_ctx_clear_caches(NULL), -1);
  PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
  ASSERT_NOT_NULL(capture);
  ASSERT_INT_EQ(poly_ctx_clear_caches(ctx), -1);
  poly_tensor_capture_end(capture);
  ASSERT_INT_EQ((int)poly_schedule_cache_len(ctx), 1);
  ASSERT_TRUE(poly_map_len(ctx->retained_uops) == count);
  poly_jit_free(jit);
  ASSERT_INT_EQ(poly_schedule_cache_clear(ctx), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

typedef struct {
  int count, seen[65];
  bool tied, fail;
} LocalSizeProbe;

static double local_size_probe(void *opaque, const int *local) {
  LocalSizeProbe *p = opaque;
  p->count++;
  if (local[0] <= 64) p->seen[local[0]]++;
  if (p->fail) return INFINITY;
  return p->tied || local[0] == 8 ? 1 : 2;
}

TEST(schedule_runtime, local_size_candidate_minimum_ties_and_failure) {
  int global[3] = {64, 1, 1}, best[3] = {-1, -1, -1};
  LocalSizeProbe p = {0};
  bool ok = poly_test_optimize_local_size(global, local_size_probe, &p, best);
  ok &= p.count == 14 && best[0] == 8 && best[1] == 1 && best[2] == 1;
  for (int i = 1; i <= 64; i *= 2)
    ok &= p.seen[i] == 2;
  p = (LocalSizeProbe){.tied = true};
  global[0] = global[1] = 8;
  ok &= poly_test_optimize_local_size(global, local_size_probe, &p, best);
  ok &= p.count == 32 && best[0] == 1 && best[1] == 1 && best[2] == 1;
  p = (LocalSizeProbe){.fail = true};
  best[0] = best[1] = best[2] = -1;
  ok &= !poly_test_optimize_local_size(global, local_size_probe, &p, best);
  ok &= p.count == 32 && best[0] == -1 && best[1] == -1 && best[2] == -1;
  p = (LocalSizeProbe){0};
  global[0] = 3;
  global[1] = 1;
  ok &= poly_test_optimize_local_size(global, local_size_probe, &p, best);
  ok &= p.count == 4; /* 3/2 is rejected, never truncated to a one-block launch. */
  global[0] = 0;
  ok &= !poly_test_optimize_local_size(global, local_size_probe, &p, best);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, local_size_skips_fixed_and_symbolic_programs) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDevice devices[] = {
      POLY_DEVICE_INTERP,
#ifdef POLY_HAS_CUDA
      POLY_DEVICE_CUDA,
#endif
#ifdef __EMSCRIPTEN__
      POLY_DEVICE_WEBGPU,
#endif
  };
  PolyUOp *variable =
      poly_uop_variable(ctx, "n", poly_arg_int(1), poly_arg_int(64), POLY_WEAKINT, 1, false);
  PolyUOp *sink = poly_test_kernel_sink(ctx, NULL, 0, "local_size_admission");
  PolyUOp *stages[] = {
      sink, poly_uop0(ctx, POLY_OP_LINEAR, POLY_VOID, poly_arg_none()),
      poly_uop0(ctx, POLY_OP_SOURCE, POLY_VOID, poly_arg_str("must not compile or execute"))};
  bool ok = variable != NULL;
  for (size_t d = 0; d < sizeof(devices) / sizeof(*devices); d++) {
    PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 64, devices[d]);
    for (int mode = 0; mode < 4; mode++) {
      PolyProgramInfo info = {
          .name = "admission",
          .target = poly_device_name(devices[d]),
          .global_size = {64, 1, 1},
          .local_size = {8, 1, 1},
          .has_local_size = mode == 0};
      if (mode == 1) info.global_exprs[0] = variable;
      if (mode == 2) info.global_exprs[0] = poly_uop_const_float(ctx, 64.5);
      if (mode == 3) info.global_size[0] = 0;
      PolyUOp *program =
          poly_uop(ctx, POLY_OP_PROGRAM, POLY_VOID, stages, 3, poly_arg_program_info(&info));
      PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, program, out, poly_arg_none());
      PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
      PolyUOp *compiled = poly_compile_linear(ctx, linear, 0);
      ok &= mode == 3 && devices[d] != POLY_DEVICE_INTERP ? compiled == NULL : compiled == linear;
      ok &= poly_map_len(ctx->local_size_cache) == 0 && poly_runtime_cache_len(ctx) == 0;
    }
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, local_size_runtime_cache_read_without_insert) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *idx = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &idx, 1),
      poly_uop_const_float(ctx, 7), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "runtime_cache_policy");
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  const char *old = getenv("POLY_PCACHE");
  char *saved = old ? strdup(old) : NULL;
  setenv("POLY_PCACHE", "1", 1);
  bool ok = poly_test_runtime_cache_policy(ctx, call, POLY_DEVICE_INTERP, false) == 0;
  ok &= poly_runtime_cache_len(ctx) == 0;
  ok &= poly_test_runtime_cache_policy(ctx, call, POLY_DEVICE_INTERP, true) == 0;
  ok &= poly_runtime_cache_len(ctx) == 1;
  size_t hits = ctx->runtime_cache_hits;
  ok &= poly_test_runtime_cache_policy(ctx, call, POLY_DEVICE_INTERP, false) == 0;
  ok &= poly_runtime_cache_len(ctx) == 1 && ctx->runtime_cache_hits == hits + 1;
  setenv("POLY_PCACHE", "0", 1);
  hits = ctx->runtime_cache_hits;
  ok &= poly_test_runtime_cache_policy(ctx, call, POLY_DEVICE_INTERP, false) == 0;
  ok &= poly_runtime_cache_len(ctx) == 1 && ctx->runtime_cache_hits == hits;
  if (saved) {
    setenv("POLY_PCACHE", saved, 1);
    free(saved);
  } else
    unsetenv("POLY_PCACHE");
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST_BACKEND(cuda, local_size_compile_replay_uses_scratch) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 64, POLY_DEVICE_CUDA);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 64, 0);
  PolyUOp *idx = poly_uop1(
      ctx, POLY_OP_SPECIAL, POLY_WEAKINT, poly_uop_const_int(ctx, 64), poly_arg_str("idx0")
  );
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &idx, 1),
      poly_uop_const_float(ctx, 7), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "local_size");
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  float data[64];
  for (int i = 0; i < 64; i++)
    data[i] = -7;
  bool ok = poly_buffer_write(ctx, out, data, sizeof(data)) == 0;
  PolyUOp *compiled = poly_compile_linear(ctx, linear, 0);
  const PolyProgramInfo *info = compiled ? poly_program_info(ctx, compiled->src[0]->src[0]) : NULL;
  ok &= info && info->has_local_size && info->local_size[0] > 0 &&
        info->global_size[0] * info->local_size[0] == 64;
  ok &= poly_map_len(ctx->local_size_cache) == 1 && poly_runtime_cache_len(ctx) == 0;
  ok &= poly_buffer_read(ctx, out, data, sizeof(data)) == 0;
  for (int i = 0; i < 64; i++)
    ok &= data[i] == -7;
  if (compiled) {
    ok &= poly_compile_linear(ctx, linear, 0) == compiled;
    ok &= poly_compile_linear(ctx, compiled, 0) == compiled;
    ok &= poly_map_len(ctx->local_size_cache) == 1;
    PolyIrEntrypoint entry = {.name = "run", .sink = compiled};
    PolyIrSpec spec = {.ctx = ctx, .entrypoints = &entry, .n_entrypoints = 1};
    int size = 0;
    uint8_t *bytes = poly_program_graph_export(&spec, &size);
    PolyIrSpec imported = {0};
    bool loaded = bytes && poly_program_graph_import(bytes, size, &imported) == 0;
    ok &= loaded;
    if (loaded) {
      PolyUOp *restored = imported.entrypoints[0].sink;
      const PolyProgramInfo *restored_info =
          poly_program_info(imported.ctx, restored->src[0]->src[0]);
      ok &= restored_info && restored_info->has_local_size &&
            restored_info->local_size[0] == info->local_size[0] &&
            restored_info->global_size[0] == info->global_size[0];
      ok &= poly_compile_linear(imported.ctx, restored, 0) == restored;
      ok &= poly_map_len(imported.ctx->local_size_cache) == 0;
      poly_ir_spec_free(&imported);
      poly_ctx_destroy(imported.ctx);
    }
    free(bytes);
    ok &= poly_run_linear(ctx, compiled, NULL, 0, NULL, 0, true, true, true) == 0;
    ok &= poly_buffer_read(ctx, out, data, sizeof(data)) == 0;
    for (int i = 0; i < 64; i++)
      ok &= data[i] == 7;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}
#endif

TEST(schedule_runtime, execution_owner_launch_admission) {
  PolyCtx *ctx = poly_ctx_new();
  PolyArg invalid[] = {
      poly_arg_int(0),       poly_arg_int(-1),         poly_arg_int(INT64_C(1) << 31),
      poly_arg_float(8.5),   poly_arg_float(INFINITY), poly_arg_float(NAN),
      poly_arg_float(0x1p63)};
  bool ok = true;
  for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); i++) {
    int calls = 0;
    PolyRunner runner = {
        .handle = &calls, .execute = execution_owner_probe, .grid = {3, 4, 5}, .block = {6, 7, 8}};
    runner.grid_exprs[0] = poly_uop_const_int(ctx, 9);
    runner.block_exprs[1] = poly_uop_const(
        ctx, invalid[i], invalid[i].kind == POLY_ARG_FLOAT ? POLY_FLOAT64 : POLY_WEAKINT
    );
    double elapsed = poly_time_call(&runner, POLY_DEVICE_INTERP, NULL, 0, NULL, 0, 1, INFINITY, 0);
    if (isfinite(elapsed) || calls)
      fprintf(stderr, "invalid launch case%zu executed%d times\n", i, calls);
    ok &= isinf(elapsed) && calls == 0 && runner.grid[0] == 3 && runner.block[1] == 7;
  }
  int calls = 0;
  PolyRunner runner = {
      .handle = &calls, .execute = execution_owner_probe, .grid = {1, 1, 1}, .block = {1, 1, 1}};
  runner.grid_exprs[0] = poly_uop_const_int(ctx, 8);
  ok &= poly_time_call(&runner, POLY_DEVICE_INTERP, NULL, 0, NULL, 0, 1, INFINITY, 0) == 1;
  ok &= calls == 1 && runner.grid[0] == 8;
  runner.grid_exprs[0] = NULL;
  runner.grid[0] = 0;
  ok &= isinf(poly_time_call(&runner, POLY_DEVICE_INTERP, NULL, 0, NULL, 0, 1, INFINITY, 0));
  ok &= calls == 1 && runner.grid[0] == 0;
  PolyUOp *wide = poly_uop_variable(
      ctx, "wide_launch", poly_arg_int(1), poly_arg_int(INT64_MAX), POLY_INT64, 1, true
  );
  PolyVarBinding binding = {.var = wide, .value = INT64_C(9007199254740993)};
  runner.grid_exprs[0] = poly_uop2(
      ctx, POLY_OP_ADD, POLY_INT64, wide,
      poly_uop_const(ctx, poly_arg_int(-INT64_C(9007199254740992)), POLY_INT64), poly_arg_none()
  );
  ok &= poly_time_call(&runner, POLY_DEVICE_INTERP, NULL, 0, &binding, 1, 1, INFINITY, 0) == 1;
  ok &= calls == 2 && runner.grid[0] == 1;
  runner.grid_exprs[0] = wide;
  ok &= isinf(poly_time_call(&runner, POLY_DEVICE_INTERP, NULL, 0, &binding, 1, 1, INFINITY, 0));
  ok &= calls == 2 && runner.grid[0] == 1;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, symbolic_bitcast_launch_and_estimates) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n = poly_uop_variable(ctx, "n", poly_arg_int(1), poly_arg_int(16), POLY_INT32, 1, true);
  PolyUOp *bits = poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT32, n, poly_arg_none());
  PolyUOp *one = poly_uop_const(ctx, poly_arg_int(1), POLY_UINT32);
  PolyUOp *shift = poly_uop2(ctx, POLY_OP_SHL, POLY_UINT32, bits, one, poly_arg_none());
  PolyUOp *bound = poly_uop1(ctx, POLY_OP_BITCAST, POLY_INT32, shift, poly_arg_none());
  PolyVarBinding binding = {.var = n, .value = 3};
  int calls = 0;
  PolyRunner runner = {
      .handle = &calls, .execute = execution_owner_probe, .grid = {1, 1, 1}, .block = {1, 1, 1}};
  runner.grid_exprs[0] = bound;
  bool ok = poly_time_call(&runner, POLY_DEVICE_INTERP, NULL, 0, &binding, 1, 1, INFINITY, 0) == 1;
  ok &= calls == 1 && runner.grid[0] == 6;
  /* Estimates.from_uops retains symbolic bounds even when BITCAST's vmin
   * conservatively spans negative values. Actual bindings decide the size. */
  PolyUOp *special = poly_uop1(ctx, POLY_OP_SPECIAL, POLY_INT32, bound, poly_arg_str("gidx0"));
  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, n, n, poly_arg_none());
  PolyUOp *uops[] = {special, add};
  PolyEstimates built = {0};
  uint64_t built_ops = 0, built_lds = 0, built_mem = 0;
  ok &= poly_estimates_from_uops(ctx, uops, 2, false, &built) == 0;
  ok &= poly_estimates_infer(&built, &binding, 1, &built_ops, &built_lds, &built_mem) == 0;
  ok &= built_ops == 6 && built_lds == 0 && built_mem == 0;
  /* Moving validation to bound evaluation must not admit overflow or a
   * negative estimate. Neither becomes a wrapped positive work count. */
  const int64_t invalid_sizes[] = {-1, INT64_MAX};
  for (size_t i = 0; i < sizeof(invalid_sizes) / sizeof(*invalid_sizes); i++) {
    PolyUOp *size = poly_uop_const(ctx, poly_arg_int(invalid_sizes[i]), POLY_INT64);
    PolyUOp *count = poly_uop1(ctx, POLY_OP_SPECIAL, POLY_INT64, size, poly_arg_str("gidx0"));
    PolyUOp *alu = poly_uop3(ctx, POLY_OP_MULACC, POLY_INT32, n, n, n, poly_arg_none());
    PolyUOp *invalid[] = {count, alu};
    ok &= poly_estimates_from_uops(ctx, invalid, 2, false, &built) == 0;
    ok &= poly_estimates_infer(&built, &binding, 1, &built_ops, &built_lds, &built_mem) == -1;
  }
  /* sym_infer uses storage reinterpretation, not a numeric cast. */
  const struct {
    PolyDType from, to;
    PolyArg input;
    uint64_t expected;
  } cases[] = {
      {POLY_INT32, POLY_UINT32, poly_arg_int(-1), UINT32_MAX},
      {POLY_INT8, POLY_UINT8, poly_arg_int(-1), UINT8_MAX},
      {POLY_FLOAT32, POLY_INT32, poly_arg_float(3), UINT64_C(1077936128)},
      {POLY_INT32, POLY_FLOAT32, poly_arg_int(1077936128), 3},
      {POLY_FLOAT16, POLY_UINT16, poly_arg_float(1), 15360},
      {POLY_INT64, POLY_UINT64, poly_arg_int(INT64_MAX), INT64_MAX}};
  for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
    PolyUOp *x = poly_uop_const(ctx, cases[i].input, cases[i].from);
    PolyUOp *cast = poly_uop1(ctx, POLY_OP_BITCAST, cases[i].to, x, poly_arg_none());
    PolyEstimates estimates = {.ops = cast, .lds = bound, .mem = one};
    uint64_t ops = 0, lds = 0, mem = 0;
    ok &= poly_estimates_infer(&estimates, &binding, 1, &ops, &lds, &mem) == 0;
    ok &= ops == cases[i].expected && lds == 6 && mem == 1;
  }
  /* Host CAST does not narrow. BITCAST must reject an out-of-range storage
   * value as Python struct.pack does, rather than silently wrapping it. */
  PolyUOp *wide = poly_uop_const(ctx, poly_arg_int(257), POLY_INT32);
  PolyUOp *narrow = poly_uop1(ctx, POLY_OP_CAST, POLY_UINT8, wide, poly_arg_none());
  runner.grid_exprs[0] = poly_uop1(ctx, POLY_OP_BITCAST, POLY_INT8, narrow, poly_arg_none());
  ok &= isinf(poly_time_call(&runner, POLY_DEVICE_INTERP, NULL, 0, NULL, 0, 1, INFINITY, 0));
  ok &= calls == 1 && runner.grid[0] == 6;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, fixed_launch_preparation_preserves_program) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ptr = poly_test_program_param(ctx, POLY_FLOAT32, 8, 0);
  PolyUOp *bound = poly_uop_cast(ctx, poly_uop_const_int(ctx, 8), POLY_INT32);
  PolyUOp *idx = poly_uop1(ctx, POLY_OP_SPECIAL, POLY_INT32, bound, poly_arg_str("gidx0"));
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, ptr, &idx, 1),
      poly_uop_const_float(ctx, 7), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "fixed_launch");
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, ptr, poly_arg_none());
  PolyUOp *program = poly_program_from_call(ctx, call, "fixed_launch");
  ASSERT_NOT_NULL(program);
  ASSERT_INT_EQ(poly_uop_retain(ctx, program), 0);
  const PolyProgramInfo *info = poly_program_info(ctx, program);
  ASSERT_NOT_NULL(info);
  PolyUOp *original = info->global_exprs[0];
  call = poly_uop_replace_src(ctx, call, (PolyUOp *[]){program, ptr});
  PolyRunner runner = {0};
  ASSERT_INT_EQ(poly_time_call_prepare(ctx, call, POLY_DEVICE_INTERP, &runner), 0);
  bool ok = runner.grid[0] == 8 && runner.grid_exprs[0] == NULL;
  /* Derived runner metadata must not rewrite the serialized PROGRAM. */
  ok &= poly_program_info(ctx, program) == info && info->global_exprs[0] == original;
  poly_time_call_finish(ctx, &runner, POLY_DEVICE_INTERP);
  poly_uop_release(ctx, program);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, execution_owner_lane_binding_capacity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *key = poly_uop_const_int(ctx, 0);
  PolyVarBinding binding = {.var = key, .value = 1}, *out = NULL;
  int count = 0;
  /* Reject an unrepresentable result count before reading caller storage. */
  int rc = poly_test_linear_lane_vars(&binding, INT_MAX, key, 3, &out, &count);
  bool ok = rc == -1 && out == NULL && count == 0;
  free(out);
  out = NULL;
  ok &= poly_test_linear_lane_vars(&binding, 1, key, 3, &out, &count) == 0;
  ok &= out && count == 1 && out[0].var == key && out[0].value == 3;
  free(out);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, device_num_binding_only_for_multi_buffers) {
  bool ok = true;
  /* A one-child MultiBuffer still binds lane zero; a scalar buffer must
   * preserve the caller's variable, even when its name is _device_num. */
  for (int children = 0; children <= 2; children++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *buffers[] = {
        poly_test_buffer_on_device(ctx, POLY_INT32, 1, POLY_DEVICE_CPU),
        poly_test_buffer_on_device(ctx, POLY_INT32, 1, POLY_DEVICE_CPU)};
    PolyUOp *out =
        children ? poly_uop(ctx, POLY_OP_MSTACK, POLY_INT32, buffers, children, poly_arg_none())
                 : buffers[0];
    PolyUOp *ptr = poly_test_program_param(ctx, POLY_INT32, 1, 0);
    PolyUOp *var = poly_uop_variable(
        ctx, "_device_num", poly_arg_int(0), poly_arg_int(7), POLY_INT32, 1, true
    );
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, ptr, &zero, 1), var, poly_arg_none()
    );
    PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "device_num_binding");
    PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
    PolyUOp *linear = poly_compile_linear(
        ctx, poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none()), 0
    );
    ok &= linear != NULL;
    for (int value = 3; linear && value <= 4; value++) {
      PolyVarBinding binding = {.var = var, .value = value};
      int rc = poly_run_linear(ctx, linear, &binding, 1, NULL, 0, true, true, false);
      ok &= rc == 0;
      for (int lane = 0; lane < (children ? children : 1); lane++) {
        int32_t got = -1, expected = children ? lane : value;
        ok &= poly_buffer_read(ctx, buffers[lane], &got, sizeof(got)) == 0;
        if (got != expected)
          fprintf(
              stderr, "children=%d lane=%d got=%d expected=%d\n", children, lane, got, expected
          );
        ok &= got == expected;
      }
    }
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, execution_owner_call_access_classification) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_AUTO);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_AUTO);
  const char *names[] = {"encdec", "other"};
  bool ok = true;
  for (int i = 0; i < 2; i++) {
    PolyUOp *body = poly_uop1(ctx, POLY_OP_CUSTOM_FUNCTION, POLY_VOID, a, poly_arg_str(names[i]));
    PolyUOp *src[] = {body, a, b};
    PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, src, 3, poly_arg_none());
    bool outs[2] = {true, true}, ins[2] = {true, true};
    ok &= poly_call_get_outs_ins(ctx, call, outs, ins, 2) == 0;
    ok &= outs[0] == (i == 0) && !outs[1] && !ins[0] && ins[1] == (i == 0);
    fprintf(stderr, "access %s: out%d%d in%d%d\n", names[i], outs[0], outs[1], ins[0], ins[1]);
  }
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, a, poly_arg_none());
  int globals[] = {0, 1}, output = 0, input = 1;
  PolyProgramInfo info = {
      .globals = globals, .n_globals = 2, .outs = &output, .n_outs = 1, .ins = &input, .n_ins = 1};
  PolyUOp *program = poly_uop1(ctx, POLY_OP_PROGRAM, POLY_VOID, sink, poly_arg_program_info(&info));
  PolyUOp *bodies[] = {
      program, poly_uop1(ctx, POLY_OP_COPY, POLY_FLOAT32, b, poly_arg_str("CPU")), sink};
  for (int i = 0; i < 3; i++) {
    PolyUOp *src[] = {bodies[i], a, b};
    PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, src, 3, poly_arg_none());
    bool outs[2] = {true, true}, ins[2] = {true, true};
    ok &= poly_call_get_outs_ins(ctx, call, outs, ins, 2) == 0;
    ok &= outs[0] == (i < 2) && !outs[1] && !ins[0] && ins[1] == (i < 2);
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, owner_call_arguments_ignore_alu_values) {
  /* tinygrad.codegen.hcq2.get_call_arg_uops preserves order and duplicate storage. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *var =
      poly_uop_variable(ctx, "offset", poly_arg_int(0), poly_arg_int(4), POLY_WEAKINT, 1, false);
  PolyUOp *bound = poly_uop_bind(ctx, var, 2);
  PolyUOp *a = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *b = poly_test_program_param(ctx, POLY_FLOAT32, 1, 1);
  PolyUOp *sink = poly_uop0(ctx, POLY_OP_SINK, POLY_VOID, poly_arg_none());
  PolyUOp *sources[] = {sink,  bound, a,   poly_uop_const_int(ctx, 3),
                        bound, b,     var, poly_uop_add(ctx, var, poly_uop_const_int(ctx, 1)),
                        a,     sink};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, sources, 10, poly_arg_none());
  bool correct = poly_call_n_buffer_args(call) == 3 && poly_call_buffer_arg(call, 0) == a &&
                 poly_call_buffer_arg(call, 1) == b && poly_call_buffer_arg(call, 2) == a &&
                 poly_call_buffer_arg(call, 3) == NULL && poly_call_buffer_arg(call, -1) == NULL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

#ifdef POLY_TESTING
TEST(schedule_runtime, closeout_resolve_preserves_invocation_graph_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_program_param(ctx, POLY_FLOAT32, 4, 0);
  PolyUOp *b = poly_test_program_param(ctx, POLY_FLOAT32, 4, 1);
  PolyUOp *inputs[] = {
      poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU),
      poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU)};
  bool correct = poly_test_resolve_linear_param(ctx, a, inputs, 2) == inputs[0] &&
                 poly_test_resolve_linear_param(ctx, inputs[0], inputs, 2) == inputs[0];
  PolyUOp *select = poly_uop1(ctx, POLY_OP_MSELECT, POLY_FLOAT32, a, poly_arg_int(0));
  PolyUOp *slice = poly_uop_shrink(ctx, b, (int64_t[][2]){{1, 3}}, 1);
  PolyUOp *views[] = {select, slice};
  for (int i = 0; i < 2; i++) {
    PolyUOp **src = malloc((size_t)views[i]->n_src * sizeof(*src));
    memcpy(src, views[i]->src, (size_t)views[i]->n_src * sizeof(*src));
    src[0] = inputs[i];
    PolyUOp *expected = poly_uop_tagged_arg(
        ctx, views[i]->op, views[i]->dtype, src, views[i]->n_src, views[i]->arg, views[i]->tag,
        views[i]->tag_arg
    );
    correct &= poly_test_resolve_linear_param(ctx, views[i], inputs, 2) == expected;
    free(src);
  }
  /* A typed storage view may wrap either a whole input or a flat offset. */
  PolyUOp *typed = poly_uop_bitcast(ctx, b, POLY_UINT32);
  PolyUOp *typed_slice = poly_uop_bitcast(ctx, slice, POLY_UINT32);
  PolyUOp *bound_slice = poly_uop_shrink(ctx, inputs[1], (int64_t[][2]){{1, 3}}, 1);
  correct &= poly_test_resolve_linear_param(ctx, typed, inputs, 2) ==
             poly_uop_bitcast(ctx, inputs[1], POLY_UINT32);
  correct &= poly_test_resolve_linear_param(ctx, typed_slice, inputs, 2) ==
             poly_uop_bitcast(ctx, bound_slice, POLY_UINT32);
  correct &= !poly_test_resolve_linear_param(ctx, typed_slice, inputs, 1);
  correct &= typed_slice->src[0] == slice && slice->src[0] == b;
  PolyUOp *stack = poly_uop2(ctx, POLY_OP_MSTACK, POLY_FLOAT32, a, b, poly_arg_none());
  PolyUOp *expected =
      poly_uop2(ctx, POLY_OP_MSTACK, POLY_FLOAT32, inputs[0], inputs[1], poly_arg_none());
  correct &= poly_test_resolve_linear_param(ctx, stack, inputs, 2) == expected;
  correct &= !poly_test_resolve_linear_param(ctx, b, inputs, 1);
  correct &= !poly_test_resolve_linear_param(ctx, stack, inputs, 1);
  correct &= !poly_test_resolve_linear_param(ctx, a, NULL, 2);
  /* No resolution publishes its substitutions into the reusable template. */
  correct &= select->src[0] == a && slice->src[0] == b && stack->src[0] == a;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}
#endif

static int count_root_ops(PolyCtx *ctx, PolyUOp *root, PolyOps op) {
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, root, &n_topo);
  int count = 0;
  for (int i = 0; i < n_topo; i++)
    count += topo[i]->op == op;
  poly_uop_toposort_free(topo);
  return count;
}

static bool contains_uop(PolyUOp **items, int count, PolyUOp *item) {
  for (int i = 0; i < count; i++)
    if (items[i] == item) return true;
  return false;
}

/* resolve_linear_call replaces p0 in each CALL source, not positional data
 * inside another CALL's body. NOOP avoids unrelated kernel compilation here. */
static PolyUOp *binding_publication_call(PolyCtx *ctx, int64_t value, bool used) {
  PolyUOp *var = poly_uop_variable(
      ctx, "value", poly_arg_int(INT64_MIN), poly_arg_int(INT64_MAX), POLY_INT64, 1, false
  );
  PolyUOp *param = poly_uop_variable(
      ctx, "p0", poly_arg_int(INT64_MIN), poly_arg_int(INT64_MAX), POLY_INT64, 1, true
  );
  PolyUOp *body =
      poly_uop(ctx, POLY_OP_NOOP, POLY_VOID, used ? &param : NULL, used ? 1 : 0, poly_arg_none());
  PolyUOp *sources[] = {body, param};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, sources, used ? 2 : 1, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  return poly_uop2(
      ctx, POLY_OP_CALL, POLY_VOID, linear, poly_uop_bind(ctx, var, value), poly_arg_none()
  );
}

TEST(schedule_runtime, shared_kernel_preserves_binding_across_schedules) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  for (int i = 0; i < 3; i++) {
    int64_t value = INT64_C(4294967303) + i;
    PolyUOp *outer = binding_publication_call(ctx, value, true);
    PolyUOp *kernel = outer->src[0]->src[0];
    PolyUOp *repeated = poly_uop2(ctx, POLY_OP_LINEAR, POLY_VOID, kernel, kernel, poly_arg_none());
    PolyUOp *call =
        poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, repeated, outer->src[1], poly_arg_none());
    PolyVarBinding *bindings = NULL;
    int count = 0;
    PolyUOp *linear = poly_create_linear_with_vars(ctx, call, &bindings, &count);
    ASSERT_NOT_NULL(linear);
    ASSERT_INT_EQ(linear->n_src, 2);
    ASSERT_INT_EQ(count, 1);
    ASSERT_TRUE(bindings[0].value == value);
    for (int j = 0; j < 2; j++)
      ASSERT_PTR_EQ(bindings[0].var, linear->src[j]->src[0]->src[0]);
    free(bindings);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, binding_publication_rejects_narrowing) {
  /* create_linear_with_vars preserves values and PARAM substitution together. */
  const int64_t values[] = {
      INT32_MIN,
      INT32_MAX,
      (int64_t)INT32_MIN - 1,
      (int64_t)INT32_MAX + 1,
      INT64_C(4294967303),
      INT64_C(9007199254740993),
      INT64_MIN,
      INT64_MAX};
  bool correct = true;
  for (int used = 0; used < 2; used++) {
    for (size_t i = 0; i < sizeof(values) / sizeof(*values); i++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *call = binding_publication_call(ctx, values[i], used);
      PolyVarBinding *bindings = NULL;
      int count = 0;
      PolyUOp *linear = poly_create_linear_with_vars(ctx, call, &bindings, &count);
      if (!used)
        correct &= linear && count == 0;
      else {
        correct &= linear && count == 1 && bindings[0].value == values[i];
        if (linear) {
          PolyUOp *resolved = linear->src[0]->src[0]->src[0];
          correct &= resolved->op == POLY_OP_PARAM && strcmp(poly_uop_expr(resolved), "value") == 0;
        }
      }
      free(bindings);
      poly_ctx_destroy(ctx);
    }
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(schedule_runtime, binding_publication_memory_size_limits) {
  /* C size_t admission is not Python's arbitrary-precision size domain.
   * These are graph-only probes; never attempt the huge physical allocation. */
  const int64_t sizes[] = {1, 128, (int64_t)(SIZE_MAX / 2), INT64_MAX};
  bool correct = true;
  for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_UINT16, sizes[i], POLY_DEVICE_CPU);
    PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
    PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, body, buffer, poly_arg_none());
    PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
    PolyUOp *planned = poly_memory_plan_rewrite(ctx, linear, NULL, 0);
    correct &= i < 2 ? planned && planned->src[0]->src[1]->op == POLY_OP_BITCAST : !planned;
    correct &= call->src[1] == buffer && !poly_buffer_get(ctx, buffer);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(correct);
  PASS();
}

#ifdef POLY_TESTING
TEST(schedule_runtime, binding_publication_substitution_failure) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *call = binding_publication_call(ctx, 7, true);
  PolyUOp *original_param = call->src[0]->src[0]->src[0]->src[0];
  PolyVarBinding *bindings = NULL;
  int count = 0;
  bool correct = true;
  /* Also fail after one source was rewritten: no partially bound CALL may
   * escape, and the original must remain reusable. */
  for (int failure = 0; failure < 2; failure++) {
    poly_uop_test_substitute_fail_after(failure);
    PolyUOp *failed = poly_create_linear_with_vars(ctx, call, &bindings, &count);
    poly_uop_test_substitute_fail_after(-1);
    correct &= !failed && !bindings && count == 0;
    free(bindings);
  }
  PolyUOp *retry = poly_create_linear_with_vars(ctx, call, &bindings, &count);
  correct &= retry && count == 1 && bindings[0].value == 7;
  correct &= call->src[0]->src[0]->src[0]->src[0] == original_param;
  if (retry) {
    correct &= strcmp(poly_uop_expr(retry->src[0]->src[0]->src[0]), "value") == 0;
    correct &= retry->src[0]->src[1] == retry->src[0]->src[0]->src[0];
  }
  free(bindings);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(schedule_runtime, binding_publication_memory_failure) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 16, POLY_DEVICE_CPU);
  PolyUOp *body = poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, body, buffer, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  poly_uop_test_substitute_fail_after(0);
  PolyUOp *failed = poly_memory_plan_rewrite(ctx, linear, NULL, 0);
  poly_uop_test_substitute_fail_after(-1);
  PolyUOp *retry = poly_memory_plan_rewrite(ctx, linear, NULL, 0);
  bool correct = !failed && retry && retry != linear && retry->src[0]->src[0] == body &&
                 retry->src[0]->src[1]->op == POLY_OP_BITCAST && call->src[1] == buffer;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(schedule_runtime, binding_publication_jit_failure) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *input = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *output = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *copy = poly_uop1(ctx, POLY_OP_COPY, POLY_FLOAT32, input, poly_arg_str("INTERP"));
  PolyUOp *src[] = {copy, output, input};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, src, 3, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  PolyUOp *held[] = {input, output};
  poly_uop_test_substitute_fail_after(0);
  PolyUOp *failed = poly_jit_lower(ctx, linear, held, 2, &input, 1);
  poly_uop_test_substitute_fail_after(-1);
  PolyUOp *retry = poly_jit_lower(ctx, linear, held, 2, &input, 1);
  bool correct = retry && call->src[2] == input;
  if (retry) {
    correct &= retry->src[0]->src[2]->op == POLY_OP_PARAM;
    correct &= retry->src[0]->src[2]->arg.param->slot == 0;
    PolyUOp *replacement = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
    ASSERT_INT_EQ(poly_uop_retain(ctx, replacement), 0);
    float value = 13.0f, got = 0;
    correct &= poly_buffer_write(ctx, replacement, &value, sizeof(value)) == 0;
    correct &= poly_run_linear(ctx, retry, NULL, 0, &replacement, 1, true, true, false) == 0;
    correct &= poly_buffer_read(ctx, output, &got, sizeof(got)) == 0 && got == value;
    poly_uop_release(ctx, replacement);
  }
  if (failed) fprintf(stderr, "failed JIT input substitution returned an executable\n");
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(failed == NULL);
  ASSERT_TRUE(correct);
  PASS();
}
#endif

#ifdef POLY_TESTING
TEST(schedule_runtime, jit_input_scalar_substitution_failure_is_not_capture) {
  bool correct = true;
  for (int failure = 0; failure < 2; failure++) {
    PolyCtx *ctx = poly_ctx_new();
    int64_t shape[] = {6};
    PolyTensor *input = poly_tensor_empty_by_id(
        ctx, poly_dtype_id_by_name("float32"), shape, 1, POLY_DEVICE_INTERP
    );
    PolyUOp *var =
        poly_uop_variable(ctx, "offset", poly_arg_int(0), poly_arg_int(4), POLY_WEAKINT, 1, false);
    PolyUOp *start = poly_uop_bind(ctx, var, 2), *size = poly_uop_const_int(ctx, 2);
    PolyTensor *view = poly_tensor_shrink_uop(ctx, input, &start, &size, 1);
    PolyUOp *original = poly_tensor_uop_physical(view);
    PolyJit *jit = poly_jit_new(ctx);
    poly_uop_test_substitute_fail_after(failure);
    int rc = poly_jit_begin_capture(jit, &view, 1);
    poly_uop_test_substitute_fail_after(-1);
    correct &= rc == -1 && !poly_jit_is_capturing(jit) && ctx->active_jit_capture == NULL;
    if (!rc) poly_jit_cancel_capture(jit);
    correct &= poly_jit_begin_capture(jit, &view, 1) == 0;
    correct &= poly_tensor_uop_physical(view) == original;
    poly_jit_cancel_capture(jit);
    poly_jit_free(jit);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(correct);
  PASS();
}
#endif

TEST(schedule_runtime, interp_scalar_params_use_numeric_bindings) {
  /* PythonProgram consumes numeric vals, not PARAM-dtype-sized memory. */
  PolyDType types[] = {POLY_INT32, POLY_INT64, POLY_FLOAT32, POLY_FLOAT64};
  bool correct = true;
  for (size_t t = 0; t < sizeof(types) / sizeof(*types); t++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *buffer = poly_test_program_param(ctx, POLY_FLOAT64, 1, 0);
    PolyParamArg arg = {
        .slot = 1,
        .addrspace = POLY_ADDR_ALU,
        .name = "scalar",
        .has_minmax = true,
        .min_val = poly_arg_int(INT32_MIN),
        .max_val = poly_arg_int(INT32_MAX)};
    PolyUOp *scalar = poly_uop0(ctx, POLY_OP_PARAM, types[t], poly_arg_param(&arg));
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *ptr = poly_uop_index(ctx, buffer, &zero, 1);
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, ptr, poly_uop_cast(ctx, scalar, POLY_FLOAT64),
        poly_arg_none()
    );
    PolyKernelInfo info = {.name = "scalar_numeric_binding"};
    PolyUOp *sink =
        poly_uop_tagged(ctx, POLY_OP_SINK, POLY_VOID, &store, 1, poly_arg_kernel_info(&info), 1);
    PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, buffer, poly_arg_none());
    PolyRunner runner = {0};
    int rc = poly_time_call_prepare(ctx, call, POLY_DEVICE_INTERP, &runner);
    correct &= rc == 0;
    if (!rc) {
      int64_t *value = malloc(sizeof(*value));
      if (!value) {
        poly_time_call_finish(ctx, &runner, POLY_DEVICE_INTERP);
        poly_ctx_destroy(ctx);
        FAIL("scalar test allocation failed");
      }
      const int32_t values[] = {-3, 7, 16777217};
      for (size_t i = 0; i < sizeof(values) / sizeof(*values); i++) {
        *value = values[i];
        double got = NAN;
        void *args[] = {&got, value};
        PolyVarBinding binding = {.var = scalar, .value = *value};
        double elapsed =
            poly_time_call(&runner, POLY_DEVICE_INTERP, args, 2, &binding, 1, 1, INFINITY, 0);
        /* PythonProgram preserves numeric pvals until a consuming operation;
         * a float32 PARAM alone does not round the integer binding. */
        double expected = *value;
        correct &= isfinite(elapsed) && got == expected;
      }
      free(value);
      poly_time_call_finish(ctx, &runner, POLY_DEVICE_INTERP);
    }
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(schedule_runtime, interp_scalar_params_round_only_at_consumers) {
  /* Pinned PythonProgram loads numeric pvals unchanged; CAST, not PARAM,
   * applies the destination width. Keep both paths in the same regression. */
  struct {
    PolyDType dtype;
    int64_t input;
    int64_t casted;
  } cases[] = {
      {POLY_FLOAT32, -16777217, -16777216},
      {POLY_FLOAT32, 16777217, 16777216},
      {POLY_FLOAT16, -2049, -2048},
      {POLY_FLOAT16, 2049, 2048},
      {POLY_FLOAT16, 65505, 65504},
      {POLY_BFLOAT16, -257, -256},
      {POLY_BFLOAT16, 257, 256},
      {POLY_BFLOAT16, 65537, 65536},
      {POLY_INT8, -129, 127},
      {POLY_INT8, 128, -128},
      {POLY_INT8, 257, 1},
      {POLY_UINT8, 256, 0},
      {POLY_UINT8, 257, 1},
      {POLY_INT64, -INT64_C(9007199254740993), -INT64_C(9007199254740993)},
      {POLY_INT64, INT64_C(9007199254740993), INT64_C(9007199254740993)},
  };
  bool correct = true;
  for (size_t c = 0; c < sizeof(cases) / sizeof(*cases); c++) {
    for (int explicit_cast = 0; explicit_cast < 2; explicit_cast++) {
      PolyCtx *ctx = poly_ctx_new();
      bool integer_output = poly_dtype_eq(cases[c].dtype, POLY_INT64);
      PolyDType output_dtype = integer_output ? POLY_INT64 : POLY_FLOAT64;
      PolyUOp *out = poly_test_program_param(ctx, output_dtype, 1, 0);
      PolyParamArg arg = {
          .slot = 1,
          .addrspace = POLY_ADDR_ALU,
          .name = "scalar",
          .has_minmax = true,
          .min_val = poly_arg_int(INT64_MIN + 1),
          .max_val = poly_arg_int(INT64_MAX)};
      PolyUOp *param = poly_uop0(ctx, POLY_OP_PARAM, cases[c].dtype, poly_arg_param(&arg));
      PolyUOp *zero = poly_uop_const_int(ctx, 0);
      PolyUOp *index = poly_uop_index(ctx, out, &zero, 1);
      PolyUOp *linear[8] = {out, param, zero, index};
      int n = 4;
      PolyUOp *value = param;
      if (explicit_cast) {
        value = poly_uop1(ctx, POLY_OP_CAST, cases[c].dtype, value, poly_arg_none());
        linear[n++] = value;
      }
      value = poly_uop1(ctx, POLY_OP_CAST, output_dtype, value, poly_arg_none());
      linear[n++] = value;
      linear[n++] = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, index, value, poly_arg_none());
      size_t arena_used = ctx->arena->total_used;
      for (int repeat = 0; repeat < 128; repeat++) {
        union {
          int64_t i;
          double f;
        } output = {0};
        int64_t binding = cases[c].input;
        void *args[] = {&output, &binding};
        int rc = poly_interp_eval(ctx, linear, n, args, 2);
        int64_t expected = explicit_cast ? cases[c].casted : cases[c].input;
        bool matches = integer_output ? output.i == expected : output.f == (double)expected;
        if (rc || !matches) {
          fprintf(
              stderr, "scalar dtype=%s input=%lld cast=%d rc=%d got=%.17g expected=%lld\n",
              cases[c].dtype.name, (long long)binding, explicit_cast, rc,
              integer_output ? (double)output.i : output.f, (long long)expected
          );
          correct = false;
          break;
        }
      }
      correct &= ctx->arena->total_used == arena_used;
      poly_ctx_destroy(ctx);
    }
  }
  ASSERT_TRUE(correct);
  PASS();
}

TEST(schedule_runtime, beam_time_call_reads_scalar_values) {
#ifdef __EMSCRIPTEN__
  PolyDevice devices[] = {POLY_DEVICE_WASM, POLY_DEVICE_INTERP};
#else
  PolyDevice devices[] = {POLY_DEVICE_CPU, POLY_DEVICE_INTERP};
#endif
  for (size_t d = 0; d < sizeof(devices) / sizeof(devices[0]); d++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *buffer = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
    PolyParamArg arg = {
        .slot = 1,
        .addrspace = POLY_ADDR_ALU,
        .name = "scalar",
        .has_minmax = true,
        .min_val = poly_arg_int(-8),
        .max_val = poly_arg_int(8)};
    PolyUOp *scalar = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT32, poly_arg_param(&arg));
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *ptr = poly_uop_index(ctx, buffer, &zero, 1);
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, ptr, poly_uop_cast(ctx, scalar, POLY_FLOAT32),
        poly_arg_none()
    );
    PolyKernelInfo info = {.name = "test"};
    PolyUOp *sink =
        poly_uop_tagged(ctx, POLY_OP_SINK, POLY_VOID, &store, 1, poly_arg_kernel_info(&info), 1);
    PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, buffer, poly_arg_none());
    PolyRunner runner = {0};
    int rc = poly_time_call_prepare(ctx, call, devices[d], &runner);
    bool correct = rc == 0 && runner.n_params == 1 && runner.n_vars == 1;
    if (rc == 0) {
      int64_t values[] = {7, -3};
      for (int i = 0; i < 2; i++) {
        float output = NAN;
        void *args[] = {&output, &values[i]};
        PolyVarBinding binding = {.var = scalar, .value = values[i]};
        double elapsed = poly_time_call(&runner, devices[d], args, 2, &binding, 1, 1, INFINITY, 0);
        correct &= isfinite(elapsed) && output == values[i];
        if (output != values[i])
          fprintf(
              stderr, "scalar backend%d: expected%lld, got%g\n", devices[d], (long long)values[i],
              output
          );
      }
      poly_time_call_finish(ctx, &runner, devices[d]);
    }
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(correct);
  }
  PASS();
}

TEST(schedule_runtime, replay_resolves_live_exact_device_residency) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *a = poly_uop_new_buffer(ctx, device, 1, POLY_FLOAT32, poly_ctx_next_unique_id(ctx));
  PolyUOp *out = poly_uop_new_buffer(ctx, device, 1, POLY_FLOAT32, poly_ctx_next_unique_id(ctx));
  PolyUOp *linear = poly_compile_linear(
      ctx, poly_test_create_linear(ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, a))), 0
  );
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
  float values[] = {2, 5, 9, 13};
  for (int i = 0; i < 4; i++) {
    /* Replace the live handle between calls, including a host residency and
     * a stale exact device identity with the same backend class. */
    PolyBuffer replacement = poly_buffer_make_host_view(&values[i], sizeof(float));
    if (i != 1) replacement.device = POLY_DEVICE_CPU;
    ASSERT_INT_EQ(poly_buffer_attach(ctx, a, &replacement), 0);
    if (i == 2) poly_buffer_get(ctx, a)->device_uop = poly_device_uop(ctx, POLY_DEVICE_CPU);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    for (int repeat = 0; repeat < 2; repeat++) {
      ASSERT_INT_EQ(poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false), 0);
      float got = 0;
      ASSERT_INT_EQ(poly_buffer_read(ctx, out, &got, sizeof(got)), 0);
      ASSERT_FLOAT_EQ(got, values[i], 0);
      ASSERT_PTR_EQ(poly_buffer_get(ctx, a)->device_uop, device);
    }
  }
  /* A successful replay must not hide a subsequent live failure or poison an
   * output when execution never started. */
  poly_buffer_fail(poly_buffer_get(ctx, a));
  ASSERT_INT_EQ(poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false), -1);
  ASSERT_TRUE(!poly_buffer_failed(poly_buffer_get(ctx, out)));
  float got = 0;
  ASSERT_INT_EQ(poly_buffer_read(ctx, out, &got, sizeof(got)), 0);
  ASSERT_FLOAT_EQ(got, values[3], 0);
  poly_uop_release(ctx, linear);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, allocation_free_linear_does_not_collect_residency) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_CPU);
  float value = 1.0f;
  poly_buffer_set(ctx, buffer, &value, sizeof(value), POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(poly_buffer_get(ctx, buffer));
  ctx->collection_dirty = true;

  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, NULL, 0, poly_arg_none());
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false), 0);
  ASSERT_NOT_NULL(poly_buffer_get(ctx, buffer));
  ASSERT_TRUE(ctx->collection_dirty);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, create_schedule_returns_ordered_linear_calls) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, b)));

  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear);
  ASSERT_EQ(linear->op, POLY_OP_LINEAR);
  ASSERT_INT_EQ(linear->n_src, 1);
  ASSERT_EQ(poly_test_linear_call(linear, 0)->op, POLY_OP_CALL);
  ASSERT_EQ(poly_test_linear_call_body(linear, 0)->op, POLY_OP_SINK);
  ASSERT_INT_EQ(poly_test_linear_call_n_buffers(linear, 0), 3);
  ASSERT_PTR_EQ(poly_test_linear_call_buffer(linear, 0, 0), out);
  ASSERT_PTR_EQ(poly_test_linear_call_buffer(linear, 0, 1), a);
  ASSERT_PTR_EQ(poly_test_linear_call_buffer(linear, 0, 2), b);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, effect_sink_parameterizes_concrete_buffers) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 8, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 8, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 8, POLY_DEVICE_CPU);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, b)));
  PolyVarBinding *vars = NULL;
  int n_vars = 0;

  PolyUOp *linear = poly_linear_effect_sink(ctx, sink, &vars, &n_vars);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(n_vars, 0);
  ASSERT_INT_EQ(linear->n_src, 1);
  PolyUOp *body = poly_test_linear_call_body(linear, 0);
  ASSERT_NOT_NULL(body);
  ASSERT_INT_EQ(count_root_ops(ctx, body, POLY_OP_BUFFER), 0);
  ASSERT_INT_EQ(count_root_ops(ctx, body, POLY_OP_PARAM), 3);
  ASSERT_INT_EQ(poly_test_linear_call_n_buffers(linear, 0), 3);

  free(vars);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, call_rejects_unused_out_of_range_program_globals) {
  /* exec_kernel indexes resolved arguments for every global, including unused
   * parameters absent from outs/ins. C rejects before indexing runtime arrays. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_CPU);
  int slot = 1;
  PolyProgramInfo info = {.name = "invalid_global", .globals = &slot, .n_globals = 1};
  PolyUOp *program = poly_uop0(ctx, POLY_OP_PROGRAM, POLY_VOID, poly_arg_program_info(&info));
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, program, buffer, poly_arg_none());
  bool outs[1], ins[1];
  int result = poly_call_get_outs_ins(ctx, call, outs, ins, 1);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(result, -1);
  PASS();
}

TEST(schedule_runtime, compiler_sink_uses_kernel_info) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *sink = poly_uop_sink_ex(ctx, NULL, 0, "named", 1);
  ASSERT_NOT_NULL(sink);

  ASSERT_EQ(sink->arg.kind, POLY_ARG_KERNEL_INFO);
  ASSERT_NOT_NULL(sink->arg.kernel_info);
  ASSERT_STR_EQ(sink->arg.kernel_info->name, "named");
  ASSERT_INT_EQ(sink->arg.kernel_info->beam, 0);
  ASSERT_EQ(sink->tag_arg.kind, POLY_ARG_NONE);

  poly_ctx_destroy(ctx);
  PASS();
}

static PolyUOp *runtime_test_graph(PolyCtx *ctx, PolyUOp *linear) {
  PolyUOp *function =
      poly_uop1(ctx, POLY_OP_CUSTOM_FUNCTION, POLY_VOID, linear, poly_arg_str("graph"));
  PolyUOp *call = poly_uop1(ctx, POLY_OP_CALL, POLY_VOID, function, poly_arg_none());
  return poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
}

TEST(schedule_runtime, graph_call_owns_private_residency) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *scratch = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  float data[] = {1, 2, 3, 4}, got[4] = {0};
  ASSERT_INT_EQ(poly_buffer_write(ctx, scratch, data, sizeof(data)), 0);
  PolyUOp *program = poly_uop0(ctx, POLY_OP_PROGRAM, POLY_VOID, poly_arg_none());
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, program, scratch, poly_arg_none());
  PolyUOp *inner = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  PolyUOp *linear = runtime_test_graph(ctx, inner);
  ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, scratch, got, sizeof(got)), 0);
  ASSERT_TRUE(memcmp(data, got, sizeof(data)) == 0);
  poly_uop_release(ctx, linear);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(ctx->mem_used, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

/* lower_and_compile's final substitution does not enter opaque CALL bodies.
 * A graph runtime must receive a previously compiled inner LINEAR. */
TEST(schedule_runtime, execution_owner_preserves_opaque_call_bodies) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &zero, 1),
      poly_uop_const_float(ctx, 7), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "nested_compile");
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  PolyUOp *calls[] = {call, call};
  PolyUOp *inner = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 2, poly_arg_none());
  PolyUOp *linear = runtime_test_graph(ctx, inner);
  PolyUOp *compiled = poly_compile_linear(ctx, linear, 0);
  bool ok = compiled != NULL;
  if (compiled) {
    PolyUOp *body = compiled->src[0]->src[0]->src[0];
    ok &= body->op == POLY_OP_LINEAR && body->n_src == 2 && body->src[0] == body->src[1];
    ok &= body->src[0]->src[0] == sink && body == inner;
    ok &= body->src[0]->src[1] == out && call->src[0] == sink;
    ok &= poly_compile_linear(ctx, compiled, 0) == compiled;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

static bool execution_owner_wait_stats(PolyDevice device, bool graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, device);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &zero, 1),
      poly_uop_const_float(ctx, 7), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "wait_stats");
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  PolyUOp *linear =
      poly_compile_linear(ctx, poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none()), 0);
  if (linear && graph) linear = runtime_test_graph(ctx, linear);
  bool ok = linear != NULL;
  if (linear) {
    poly_ctx_reset_counters(ctx);
    for (int i = 0; i < 2; i++)
      ok &= poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, true) == 0;
    ok &= ctx->kernel_count == 2 && ctx->time_sum_s > 0;
    fprintf(
        stderr, "wait stats device%d graph%d: kernels%llu seconds%.9g\n", device, graph,
        (unsigned long long)ctx->kernel_count, ctx->time_sum_s
    );
    double elapsed = ctx->time_sum_s;
    ok &= poly_run_linear(ctx, linear, NULL, 0, NULL, 0, false, true, true) == 0;
    ok &= ctx->time_sum_s == elapsed && ctx->kernel_count == 2;
    float got = 0;
    ok &= poly_buffer_read(ctx, out, &got, sizeof(got)) == 0 && got == 7;
  }
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(schedule_runtime, execution_owner_wait_stats) {
  ASSERT_TRUE(execution_owner_wait_stats(POLY_DEVICE_INTERP, false));
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST_BACKEND(cuda, execution_owner_wait_stats) {
  ASSERT_TRUE(execution_owner_wait_stats(POLY_DEVICE_CUDA, false));
  PASS();
}
TEST_BACKEND(cuda, execution_owner_graph_wait_stats) {
  ASSERT_TRUE(execution_owner_wait_stats(POLY_DEVICE_CUDA, true));
  PASS();
}
#endif

static bool runtime_scalar_integer_args(PolyDevice device, bool graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_INT64, 1, device);
  PolyUOp *ptr = poly_test_program_param(ctx, POLY_INT64, 1, 0);
  PolyParamArg arg = {
      .slot = 1,
      .addrspace = POLY_ADDR_ALU,
      .name = "scalar",
      .has_minmax = true,
      .min_val = poly_arg_int(INT64_MIN),
      .max_val = poly_arg_int(INT64_MAX)};
  PolyUOp *var = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT64, poly_arg_param(&arg));
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, ptr, &zero, 1), var, poly_arg_none()
  );
  PolyKernelInfo info = {.name = "scalar_integer_args"};
  PolyUOp *sink =
      poly_uop_tagged(ctx, POLY_OP_SINK, POLY_VOID, &store, 1, poly_arg_kernel_info(&info), 1);
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  linear = poly_compile_linear(ctx, linear, 0);
  bool correct = linear != NULL;
  if (linear && graph) {
    linear = runtime_test_graph(ctx, linear);
    correct &= linear != NULL;
  }
  const int64_t values[] = {
      -3,        7,        INT32_MIN, INT32_MAX, INT64_C(4294967303), INT64_C(9007199254740993),
      INT64_MIN, INT64_MAX};
  for (size_t i = 0; linear && i < sizeof(values) / sizeof(*values); i++) {
    PolyVarBinding binding = {.var = var, .value = values[i]};
    int64_t got = 0;
    int rc = poly_run_linear(ctx, linear, &binding, 1, NULL, 0, true, false, true);
    correct &= rc == 0 && poly_buffer_read(ctx, out, &got, sizeof(got)) == 0;
    if (got != values[i])
      fprintf(
          stderr, "CUDA graph=%d scalar=%lld got=%lld\n", graph, (long long)values[i],
          (long long)got
      );
    correct &= got == values[i];
  }
  poly_ctx_destroy(ctx);
  return correct;
}

TEST(schedule_runtime, wide_scalar_integer_args) {
#ifdef __EMSCRIPTEN__
  PolyDevice devices[] = {POLY_DEVICE_INTERP, POLY_DEVICE_WASM};
#else
  PolyDevice devices[] = {
      POLY_DEVICE_INTERP,
      POLY_DEVICE_CPU,
#ifdef POLY_HAS_X86
      POLY_DEVICE_X86,
#endif
  };
#endif
  for (size_t i = 0; i < sizeof(devices) / sizeof(*devices); i++)
    ASSERT_TRUE(runtime_scalar_integer_args(devices[i], false));
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST_BACKEND(cuda, runtime_scalar_integer_args) {
  ASSERT_TRUE(runtime_scalar_integer_args(POLY_DEVICE_CUDA, false));
  PASS();
}

TEST_BACKEND(cuda, graph_scalar_integer_args) {
  ASSERT_TRUE(runtime_scalar_integer_args(POLY_DEVICE_CUDA, true));
  PASS();
}

#endif

static void runtime_estimates_cached(
    int *_passed,
    int *_failed,
    PolyDevice device,
    bool graph,
    bool symbolic,
    bool saturated
) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_INT64, 1, device);
  PolyUOp *ptr = poly_test_program_param(ctx, POLY_INT64, 1, 0);
  PolyParamArg arg = {
      .slot = 1,
      .addrspace = POLY_ADDR_ALU,
      .name = "estimate_n",
      .has_minmax = true,
      .min_val = poly_arg_int(INT64_MIN),
      .max_val = poly_arg_int(INT64_MAX)};
  PolyUOp *n = poly_uop0(ctx, POLY_OP_PARAM, POLY_INT64, poly_arg_param(&arg));
  ASSERT_INT_EQ(poly_uop_retain(ctx, n), 0);
  ASSERT_INT_EQ(poly_uop_retain(ctx, out), 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, ptr, &zero, 1), n, poly_arg_none()
  );
  PolyKernelInfo info = {.name = "graph_estimate_bindings"};
  PolyUOp *sink =
      poly_uop_tagged(ctx, POLY_OP_SINK, POLY_VOID, &store, 1, poly_arg_kernel_info(&info), 1);
  PolyUOp *calls[3] = {poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none())};
  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 1, poly_arg_none());
  linear = poly_compile_linear(ctx, linear, 0);
  ASSERT_NOT_NULL(linear);
  PolyUOp *other = poly_test_buffer_on_device(ctx, POLY_INT64, 1, device);
  PolyUOp *copied = poly_test_buffer_on_device(ctx, POLY_INT64, 1, device);
  PolyUOp *copy =
      poly_uop1(ctx, POLY_OP_COPY, POLY_INT64, other, poly_arg_str(poly_device_name(device)));
  calls[2] = poly_uop3(ctx, POLY_OP_CALL, POLY_VOID, copy, copied, other, poly_arg_none());
  /* Create derived metadata after compilation's collection safe point.
   * Pinned GraphRunner sums Estimates(2*n,8*n,8*n) twice plus an 8-byte COPY. */
  PolyUOp *two = poly_uop_const_typed(ctx, POLY_INT64, 2);
  PolyUOp *eight = poly_uop_const_typed(ctx, POLY_INT64, 8);
  PolyUOp *extent = symbolic ? n : poly_uop_const_typed(ctx, POLY_INT64, 3);
  PolyEstimates estimates = {
      .ops = poly_uop_alu2(ctx, POLY_OP_MUL, extent, two),
      .lds = poly_uop_alu2(ctx, POLY_OP_MUL, extent, eight),
      .mem = poly_uop_alu2(ctx, POLY_OP_MUL, extent, eight)};
  if (saturated) {
    /* Each estimate fits signed64; their graph total does not. Keep the
     * existing unsigned, saturating counter sum after simplification. */
    estimates.ops = estimates.lds = estimates.mem = poly_uop_alu2(
        ctx, POLY_OP_ADD, poly_uop_const(ctx, poly_arg_int(INT64_MAX), POLY_INT64),
        poly_uop_const_typed(ctx, POLY_INT64, 0)
    );
  }
  ASSERT_NOT_NULL(estimates.ops);
  for (int i = 0; i < 2; i++) {
    PolyUOp *program = linear->src[0]->src[0];
    PolyUOp *sources[4];
    ASSERT_TRUE(program->n_src <= 4);
    memcpy(sources, program->src, program->n_src * sizeof(*sources));
    PolyUOp *body = sources[0];
    PolyKernelInfo metadata = *body->arg.kernel_info;
    metadata.estimates = &estimates;
    sources[0] = poly_uop_tagged_arg(
        ctx, body->op, body->dtype, body->src, body->n_src, poly_arg_kernel_info(&metadata),
        body->tag, body->tag_arg
    );
    ASSERT_NOT_NULL(sources[0]);
    program = poly_uop_replace_src(ctx, program, sources);
    ASSERT_NOT_NULL(program);
    calls[i] = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, program, i ? other : out, poly_arg_none());
  }
  linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 3, poly_arg_none());
  ASSERT_NOT_NULL(linear);
  if (graph) linear = runtime_test_graph(ctx, linear);
  ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
  const int64_t values[] = {2, 7, 2};
  for (int i = 0; i < 3; i++) {
    PolyVarBinding binding = {.var = n, .value = values[i]};
    poly_ctx_reset_counters(ctx);
    poly_test_estimates_walk_count(true);
    ASSERT_INT_EQ(poly_run_linear(ctx, linear, &binding, 1, NULL, 0, true, true, false), 0);
    ASSERT_INT_EQ(ctx->kernel_count, graph ? 1 : 3);
    ASSERT_TRUE(
        ctx->global_ops == (saturated ? UINT64_MAX - 1 : 4 * (uint64_t)(symbolic ? values[i] : 3))
    );
    ASSERT_TRUE(
        ctx->global_mem == (saturated ? UINT64_MAX : 16 * (uint64_t)(symbolic ? values[i] : 3) + 8)
    );
    bool uncached = !graph && getenv("POLY_PCACHE") && strcmp(getenv("POLY_PCACHE"), "0") == 0;
    ASSERT_INT_EQ(poly_test_estimates_walk_count(false), symbolic || uncached ? 6 : 0);
    int64_t got = 0;
    ASSERT_INT_EQ(poly_buffer_read(ctx, copied, &got, sizeof(got)), 0);
    ASSERT_INT_EQ(got, values[i]);
    /* Graph runners still own their runtime entry after the map drops it. */
    if (i == 0) poly_runtime_cache_clear(ctx);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  }
  poly_ctx_reset_counters(ctx);
  ASSERT_INT_EQ(poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false), -1);
  ASSERT_INT_EQ(ctx->global_ops, 0);
  ASSERT_INT_EQ(ctx->global_mem, 0);
  /* Clearing graph runtimes must release the derived expression roots, then
   * permit rebuilding the same graph with a new binding. */
  ASSERT_INT_EQ(poly_ctx_clear_caches(ctx), 0);
  ASSERT_INT_EQ((int)poly_schedule_cache_len(ctx), 0);
  ASSERT_INT_EQ((int)poly_to_program_cache_len(ctx), 0);
  ASSERT_INT_EQ((int)poly_runtime_cache_len(ctx), 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  PolyVarBinding binding = {.var = n, .value = 5};
  ASSERT_INT_EQ(poly_run_linear(ctx, linear, &binding, 1, NULL, 0, true, true, false), 0);
  ASSERT_TRUE(ctx->global_ops == (saturated ? UINT64_MAX - 1 : symbolic ? 20 : 12));
  ASSERT_TRUE(ctx->global_mem == (saturated ? UINT64_MAX : symbolic ? 88 : 56));
  poly_uop_release(ctx, linear);
  poly_uop_release(ctx, n);
  poly_uop_release(ctx, out);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, runtime_estimates_cached_constants_without_walks) {
  runtime_estimates_cached(_passed, _failed, POLY_DEVICE_INTERP, false, false, false);
}

TEST(schedule_runtime, runtime_estimates_cached_symbolic_bindings_and_copy) {
  runtime_estimates_cached(_passed, _failed, POLY_DEVICE_INTERP, false, true, false);
}

TEST(schedule_runtime, runtime_estimates_cached_preserves_saturating_totals) {
  runtime_estimates_cached(_passed, _failed, POLY_DEVICE_INTERP, false, false, true);
}

TEST(schedule_runtime, runtime_estimates_cached_disabled) {
  const char *value = getenv("POLY_PCACHE");
  char *saved = value ? strdup(value) : NULL;
  setenv("POLY_PCACHE", "0", 1);
  runtime_estimates_cached(_passed, _failed, POLY_DEVICE_INTERP, false, false, false);
  if (saved) {
    setenv("POLY_PCACHE", saved, 1);
    free(saved);
  } else {
    unsetenv("POLY_PCACHE");
  }
}

#ifdef POLY_HAS_CUDA
TEST_BACKEND(cuda, graph_estimates_cached_symbolic_bindings_and_copy) {
  runtime_estimates_cached(_passed, _failed, POLY_DEVICE_CUDA, true, true, false);
}

TEST_BACKEND(cuda, graph_estimates_cached_constants_without_walks) {
  runtime_estimates_cached(_passed, _failed, POLY_DEVICE_CUDA, true, false, false);
}

TEST_BACKEND(cuda, graph_estimates_cached_preserves_saturating_totals) {
  runtime_estimates_cached(_passed, _failed, POLY_DEVICE_CUDA, true, false, true);
}
#endif

static bool partial_estimates_execute(PolyDevice device, bool graph, bool round_trip) {
  bool ok = true;
  /* Every incomplete combination is accepted by PGIR; the complete packet
   * is a control that must still contribute counters. */
  for (int mask = 1; mask <= 7; mask++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_INT64, 1, device);
    PolyUOp *ptr = poly_test_program_param(ctx, POLY_INT64, 1, 0);
    poly_uop_retain(ctx, out);
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, ptr, &zero, 1),
        poly_uop_const_typed(ctx, POLY_INT64, 42), poly_arg_none()
    );
    PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "partial_estimates");
    PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
    PolyUOp *linear = poly_compile_linear(
        ctx, poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none()), 0
    );
    if (!linear) {
      poly_ctx_destroy(ctx);
      return false;
    }
    PolyUOp *program = linear->src[0]->src[0];
    PolyEstimates estimates = {
        .ops = mask & 1 ? poly_uop_const_typed(ctx, POLY_INT64, 5) : NULL,
        .lds = mask & 2 ? poly_uop_const_typed(ctx, POLY_INT64, 7) : NULL,
        .mem = mask & 4 ? poly_uop_const_typed(ctx, POLY_INT64, 11) : NULL};
    PolyKernelInfo info = *program->src[0]->arg.kernel_info;
    info.estimates = &estimates;
    PolyUOp *body = program->src[0];
    PolyUOp **sources = malloc((size_t)program->n_src * sizeof(*sources));
    if (!sources) {
      poly_ctx_destroy(ctx);
      return false;
    }
    memcpy(sources, program->src, (size_t)program->n_src * sizeof(*sources));
    sources[0] = poly_uop_tagged_arg(
        ctx, body->op, body->dtype, body->src, body->n_src, poly_arg_kernel_info(&info), body->tag,
        body->tag_arg
    );
    program = poly_uop_replace_src(ctx, program, sources);
    free(sources);
    call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, program, out, poly_arg_none());
    linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
    PolyIrSpec imported = {0};
    if (round_trip) {
      PolyIrEntrypoint ep = {.name = "run", .sink = linear};
      PolyIrSpec spec = {.ctx = ctx, .entrypoints = &ep, .n_entrypoints = 1};
      int length = 0;
      uint8_t *bytes = poly_program_graph_export(&spec, &length);
      bool loaded = bytes && poly_program_graph_import(bytes, length, &imported) == 0;
      free(bytes);
      poly_ctx_destroy(ctx);
      if (!loaded) return false;
      ctx = imported.ctx;
      linear = imported.entrypoints[0].sink;
      out = linear->src[0]->src[1];
      poly_uop_retain(ctx, out);
    }
    if (graph) linear = runtime_test_graph(ctx, linear);
    poly_uop_retain(ctx, linear);
    for (int repeat = 0; repeat < 3; repeat++) {
      bool stats = repeat != 0;
      int64_t got = 0, reset = 0;
      ok &= poly_buffer_write(ctx, out, &reset, sizeof(reset)) == 0;
      poly_ctx_reset_counters(ctx);
      int rc = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, stats, true, false);
      int read = poly_buffer_read(ctx, out, &got, sizeof(got));
      bool correct = rc == 0 && read == 0 && got == 42 && ctx->kernel_count == (stats ? 1 : 0) &&
                     ctx->global_ops == (stats && mask == 7 ? 5 : 0) &&
                     ctx->global_mem == (stats && mask == 7 ? 11 : 0);
      if (!correct)
        fprintf(
            stderr,
            "partial estimates: device%d graph%d import%d mask%d stats%d rc%d kernels%llu ops%llu "
            "got%lld\n",
            device, graph, round_trip, mask, stats, rc, (unsigned long long)ctx->kernel_count,
            (unsigned long long)ctx->global_ops, (long long)got
        );
      ok &= correct;
      if (repeat == 1) poly_runtime_cache_clear(ctx);
      ok &= poly_ctx_collect(ctx) == 0;
    }
    poly_uop_release(ctx, linear);
    poly_uop_release(ctx, out);
    if (round_trip) poly_ir_spec_free(&imported);
    poly_ctx_destroy(ctx);
  }
  return ok;
}

TEST(schedule_runtime, partial_estimates_execute) {
  ASSERT_TRUE(partial_estimates_execute(POLY_DEVICE_INTERP, false, false));
  PASS();
}

TEST(schedule_runtime, partial_estimates_import_execute) {
  ASSERT_TRUE(partial_estimates_execute(POLY_DEVICE_INTERP, false, true));
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST_BACKEND(cuda, partial_estimates_execute) {
  ASSERT_TRUE(partial_estimates_execute(POLY_DEVICE_CUDA, false, false));
  PASS();
}

TEST_BACKEND(cuda, partial_estimates_graph_execute) {
  ASSERT_TRUE(partial_estimates_execute(POLY_DEVICE_CUDA, true, true));
  PASS();
}
#endif

TEST(schedule_runtime, program_rejects_unbound_buffer_parameter) {
  PolyDevice devices[] = {
#ifndef __EMSCRIPTEN__
      POLY_DEVICE_CPU,
#endif
      POLY_DEVICE_INTERP};
  bool ok = true;
  int64_t slots[] = {-1, 1, INT64_C(1) << 32, INT64_MAX};
  for (size_t d = 0; d < sizeof(devices) / sizeof(devices[0]); d++)
    for (size_t s = 0; s < sizeof(slots) / sizeof(slots[0]); s++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, devices[d]);
      PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 1);
      PolyParamArg arg = *param->arg.param;
      arg.slot = slots[s];
      param =
          poly_uop(ctx, param->op, param->dtype, param->src, param->n_src, poly_arg_param(&arg));
      PolyUOp *zero = poly_uop_const_int(ctx, 0);
      PolyUOp *store = poly_uop2(
          ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &zero, 1),
          poly_uop_const_float(ctx, 7), poly_arg_none()
      );
      PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "missing_argument");
      PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
      PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
      /* Do not execute the malformed kernel: CPU would dereference absent args. */
      bool metadata_rejected = poly_program_from_call(ctx, call, "missing_argument") == NULL;
      bool compile_rejected = poly_compile_linear(ctx, linear, 0) == NULL;
      if (!metadata_rejected || !compile_rejected)
        fprintf(
            stderr, "unbound PARAM device=%d slot=%lld metadata=%d compile=%d\n", devices[d],
            (long long)slots[s], metadata_rejected, compile_rejected
        );
      ok &= metadata_rejected && compile_rejected;
      ok &= poly_runtime_cache_len(ctx) == 0 && !poly_buffer_is_allocated(ctx, out);
      poly_ctx_destroy(ctx);
    }
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, program_rejects_hidden_buffer_parameter) {
  PolyDevice devices[] = {
#ifndef __EMSCRIPTEN__
      POLY_DEVICE_CPU,
#endif
      POLY_DEVICE_INTERP};
  bool ok = true;
  for (size_t d = 0; d < sizeof(devices) / sizeof(devices[0]); d++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, devices[d]);
    PolyUOp *unused = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, devices[d]);
    PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 1);
    PolyUOp *zero = poly_uop_const_int(ctx, 0);
    PolyUOp *store = poly_uop2(
        ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &zero, 1),
        poly_uop_const_float(ctx, 7), poly_arg_none()
    );
    PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "hidden_argument");
    PolyUOp *sources[] = {sink, unused, out};
    PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, sources, 3, poly_arg_none());
    PolyUOp *linear = poly_compile_linear(
        ctx, poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none()), 0
    );
    ASSERT_NOT_NULL(linear);
    PolyUOp *program = linear->src[0]->src[0];
    PolyProgramInfo bad = *poly_program_info(ctx, program);
    int hidden = 0;
    bad.globals = &hidden;
    bad.n_globals = 1;
    bad.outs = &hidden;
    bad.n_outs = 1;
    sources[0] = poly_uop(
        ctx, program->op, program->dtype, program->src, program->n_src, poly_arg_program_info(&bad)
    );
    call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, sources, 3, poly_arg_none());
    linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
    ok &= poly_compile_linear(ctx, linear, 0) == NULL;
    ok &= poly_runtime_cache_len(ctx) == 0 && !poly_buffer_is_allocated(ctx, out);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(ok);
  PASS();
}

static bool runtime_allocates_only_program_globals(PolyDevice device) {
  /* exec_kernel resolves CALL arguments, but only ProgramInfo.globals own
   * runtime allocations. An eliminated argument remains in the CALL. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, device);
  PolyUOp *unused = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, device);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &zero, 1),
      poly_uop_const_float(ctx, 7.0), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "unused_arg");
  PolyUOp *sources[] = {sink, out, unused};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, sources, 3, poly_arg_none());
  PolyUOp *linear = poly_compile_linear(
      ctx, poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none()), -1
  );
  if (!linear) {
    poly_ctx_destroy(ctx);
    return false;
  }
  const PolyProgramInfo *info = poly_program_info(ctx, linear->src[0]->src[0]);
  bool ok = info && info->n_globals == 1 && info->globals[0] == 0 &&
            poly_call_n_buffer_args(linear->src[0]) == 2;
  for (int replay = 0; replay < 2; replay++) {
    float got = 0;
    ok &= poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, true) == 0;
    ok &= poly_buffer_read(ctx, out, &got, sizeof(got)) == 0 && got == 7.0f;
    PolyBuffer *handle = poly_buffer_get(ctx, unused);
    ok &= !handle || !handle->ptr;
  }
  /* Unused does not mean an invalid lexical PARAM slot may be ignored. */
  PolyUOp *bad = poly_test_program_param(ctx, POLY_FLOAT32, 1, 7);
  PolyUOp *bad_sources[] = {linear->src[0]->src[0], out, bad};
  PolyUOp *bad_call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, bad_sources, 3, poly_arg_none());
  PolyUOp *bad_linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, bad_call, poly_arg_none());
  int rc = poly_run_linear(ctx, bad_linear, NULL, 0, NULL, 0, false, true, true);
  PolyDiagnostic error;
  ok &= rc == -1 && poly_ctx_error_copy(ctx, &error, sizeof(error)) == 1 &&
        !strcmp(error.operation, "poly_run_linear") &&
        !strcmp(error.code, "LINEAR_ARGUMENT_FAILED") && !strcmp(error.node_op, "PARAM") &&
        strstr(error.message, "call 0 argument 1");
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(schedule_runtime, runtime_allocates_only_program_globals) {
  ASSERT_TRUE(runtime_allocates_only_program_globals(POLY_DEVICE_AUTO));
  PASS();
}

static bool runtime_copy_accepts_empty_storage(PolyDevice device, bool graph) {
  /* COPY preserves unspecified empty-storage bytes, not an initialization
   * promise. Do not read them as values or require a particular bit pattern. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, device);
  PolyUOp *in = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, device);
  PolyUOp *copy = poly_uop1(
      ctx, POLY_OP_COPY, POLY_FLOAT32, in,
      poly_arg_str(poly_uop_device_uop_cached(ctx, out, NULL)->arg.str)
  );
  if (!copy) {
    poly_ctx_destroy(ctx);
    return false;
  }
  PolyUOp *sources[] = {copy, out, in};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, sources, 3, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  if (graph) linear = runtime_test_graph(ctx, linear);
  int rc = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, true);
  PolyBuffer *dst = poly_buffer_get(ctx, out);
  PolyBuffer *src = poly_buffer_get(ctx, in);
  bool allocated = dst && dst->ptr && src && src->ptr;
  if (!rc) rc = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, true);
  poly_ctx_destroy(ctx);
  if (rc) fprintf(stderr, "empty COPY device=%d graph=%d returned %d\n", device, graph, rc);
  return rc == 0 && allocated;
}

TEST(schedule_runtime, runtime_copy_accepts_empty_storage) {
  ASSERT_TRUE(runtime_copy_accepts_empty_storage(POLY_DEVICE_AUTO, false));
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST_BACKEND(cuda, runtime_graph_copy_accepts_empty_storage) {
  ASSERT_TRUE(runtime_copy_accepts_empty_storage(POLY_DEVICE_CUDA, true));
  PASS();
}
#endif

#ifdef POLY_TESTING
static PolyUOp *capacity_program(PolyCtx *ctx, PolyUOp *linear, PolyUOp *body, int limit) {
  PolyUOp *call = linear->src[0];
  PolyUOp **args = malloc(call->n_src * sizeof(*args));
  if (!args) return NULL;
  memcpy(args, call->src, call->n_src * sizeof(*args));
  args[0] = body;
  PolyUOp *changed = poly_uop_replace_src(ctx, call, args);
  free(args);
  PolyUOp *input = poly_uop_replace_src(ctx, linear, &changed);
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "capacity_test");
  ctx->test_linear_limit = limit;
  PolyUOp *compiled = poly_compile_linear(ctx, input, 0);
  poly_error_end(ctx, &scope, compiled ? 0 : -1);
  return poly_test_linear_call_body(compiled, 0);
}

static bool capacity_failure(PolyCtx *ctx, int actual, int limit, bool retried) {
  PolyDiagnostic d;
  char count[64];
  snprintf(count, sizeof(count), "%d instructions (limit %d)", actual, limit);
  return poly_ctx_error_copy(ctx, &d, sizeof(d)) == 1 && d.source_count == actual &&
         !strcmp(d.node_op, "LINEAR") && !strcmp(d.code, "LINEAR_CAPACITY_EXCEEDED") &&
         !strcmp(d.phase, "compile.linearize") &&
         !strcmp(d.device, poly_device_name(POLY_DEVICE_CPU)) && strstr(d.message, count) &&
         strstr(d.message, retried ? "retry=yes" : "retry=no");
}

static bool check_linear_capacity(PolyCtx *ctx, int delta) {
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 16, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 16, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 16, POLY_DEVICE_CPU);
  PolyUOp *v = poly_uop_alu1(ctx, POLY_OP_EXP2, poly_uop_alu2(ctx, POLY_OP_ADD, a, b));
  PolyUOp *linear =
      poly_test_create_linear(ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, v)));
  if (!linear || linear->n_src != 1 || poly_uop_retain(ctx, linear)) return false;
  PolyUOp *ast = poly_test_linear_call_body(linear, 0);
  float x[16] = {0, 1, 2}, y[16] = {1, 1, 1}, got[16];
  if (poly_buffer_write(ctx, a, x, sizeof(x)) || poly_buffer_write(ctx, b, y, sizeof(y)))
    return false;

  /* Measure both schedules without filling the PROGRAM cache being tested. */
  poly_set_noopt(0);
  PolyUOp *automatic = poly_full_rewrite_to_sink(ctx, ast);
  int big = 0, small = 0;
  free(poly_do_linearize(ctx, automatic, &big));
  poly_set_noopt(1);
  PolyUOp *scalar = poly_full_rewrite_to_sink(ctx, ast);
  free(poly_do_linearize(ctx, scalar, &small));
  if (big <= small || small <= 1 || capacity_program(ctx, linear, ast, small - 1) ||
      !capacity_failure(ctx, small, small - 1, false))
    return false;
  poly_set_noopt(0);
  if (capacity_program(ctx, linear, ast, small - 1) ||
      !capacity_failure(ctx, small, small - 1, true))
    return false;

  /* A failed linearization is not a capacity rejection, even when the
   * selected schedule would have exceeded the limit. */
  poly_test_linearizer_alloc_fail_after(0);
  PolyUOp *failed = capacity_program(ctx, linear, ast, 1);
  poly_test_linearizer_alloc_fail_after(-1);
  PolyDiagnostic error;
  if (failed || poly_ctx_error_copy(ctx, &error, sizeof(error)) != 1 ||
      !strcmp(error.code, "LINEAR_CAPACITY_EXCEEDED"))
    return false;

  PolyUOp *partial = poly_uop1(ctx, POLY_OP_PROGRAM, POLY_VOID, automatic, poly_arg_none());
  if (capacity_program(ctx, linear, partial, small) || !capacity_failure(ctx, big, small, false))
    return false;
  PolyUOp *tagged = poly_uop_tagged(ctx, ast->op, ast->dtype, ast->src, ast->n_src, ast->arg, 1);
  if (capacity_program(ctx, linear, tagged, 1) || !capacity_failure(ctx, small, 1, false))
    return false;

  const PolyKernelInfo *chosen = automatic->arg.kernel_info;
  for (int i = 0; i < 2; i++) {
    PolyKernelInfo info = *ast->arg.kernel_info;
    info.has_opts_to_apply = true;
    info.n_opts_to_apply = i ? chosen->n_applied_opts : 0;
    info.opts_to_apply = i ? chosen->applied_opts : NULL;
    PolyUOp *explicit =
        poly_uop(ctx, POLY_OP_SINK, ast->dtype, ast->src, ast->n_src, poly_arg_kernel_info(&info));
    if (capacity_program(ctx, linear, explicit, 1) ||
        !capacity_failure(ctx, i ? big : small, 1, false))
      return false;
  }
  int limit = delta < -1 ? small : big + delta;
  PolyUOp *program = capacity_program(ctx, linear, ast, limit);
  PolyDiagnostic d;
  if (!program || poly_ctx_error_copy(ctx, &d, sizeof(d)) || poly_get_noopt() ||
      poly_program_linear(program)->n_src != (limit < big ? small : big) ||
      program->src[0]->arg.kernel_info->n_applied_opts !=
          (limit < big ? 0 : chosen->n_applied_opts) ||
      !program->src[0]->arg.kernel_info->estimates || poly_uop_retain(ctx, program) ||
      poly_ctx_collect(ctx))
    return false;
  /* Neither a resumed PROGRAM nor a cache hit should reapply the options. */
  bool ok = capacity_program(ctx, linear, program, 1) == program &&
            capacity_program(ctx, linear, ast, limit) == program &&
            !poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, false, false) &&
            !poly_buffer_read(ctx, out, got, sizeof(got)) && got[0] == 2 && got[1] == 4 &&
            got[2] == 8;
  poly_uop_release(ctx, program);
  poly_uop_release(ctx, linear);
  return ok;
}

TEST(schedule_runtime, gated_store_linear_capacity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 2, 0);
  PolyUOp *gate = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  PolyUOp *stores[2];
  for (int i = 0; i < 2; i++) {
    PolyUOp *index = poly_uop_const_int(ctx, i);
    PolyUOp *address = poly_uop_index(ctx, param, &index, 1);
    PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(i + .5));
    stores[i] = poly_uop3(ctx, POLY_OP_STORE, POLY_VOID, address, value, gate, poly_arg_none());
  }
  PolyUOp *sink = poly_test_kernel_sink(ctx, stores, 2, "capacity_gates");
  PolyUOp *partial = poly_uop1(ctx, POLY_OP_PROGRAM, POLY_VOID, sink, poly_arg_none());
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, partial, out, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  int n = 0;
  free(poly_uop_toposort_alloc(ctx, sink, &n));
  /* Each gated STORE adds an IF and ENDIF after topological ordering. */
  bool ok = !capacity_program(ctx, linear, partial, n) && capacity_failure(ctx, n + 4, n, false);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, automatic_linear_capacity) {
  int previous = poly_get_noopt();
  bool ok = true;
  for (int i = -2; i <= 1 && ok; i++) {
    PolyCtx *ctx = poly_ctx_new();
    ok = check_linear_capacity(ctx, i);
    poly_ctx_destroy(ctx);
  }
  poly_set_noopt(previous);
  ASSERT_TRUE(ok);
  PASS();
}
#endif

TEST(schedule_runtime, compile_linear_replaces_compute_body_with_program) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, b)));
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear);
  PolyUOp *raw_body = poly_test_linear_call_body(linear, 0);
  ASSERT_EQ(raw_body->op, POLY_OP_SINK);

  PolyUOp *compiled = poly_compile_linear(ctx, linear, -1);
  ASSERT_NOT_NULL(compiled);
  ASSERT_EQ(compiled->op, POLY_OP_LINEAR);
  ASSERT_INT_EQ(compiled->n_src, 1);
  PolyUOp *program = poly_test_linear_call_body(compiled, 0);
  ASSERT_EQ(program->op, POLY_OP_PROGRAM);
  ASSERT_TRUE(program->n_src == 3 || program->n_src == 4);
  ASSERT_EQ(program->src[0]->op, POLY_OP_SINK);
  ASSERT_EQ(program->src[1]->op, POLY_OP_LINEAR);
  ASSERT_EQ(program->src[2]->op, POLY_OP_SOURCE);
  if (program->n_src == 4) {
    ASSERT_EQ(program->src[3]->op, POLY_OP_BINARY);
    ASSERT_TRUE(poly_dtype_eq(program->src[3]->dtype, POLY_UINT8));
  }
  ASSERT_EQ(poly_program_linear(program)->op, POLY_OP_LINEAR);
  ASSERT_PTR_NEQ(program->src[0], raw_body);
  ASSERT_NOT_NULL(poly_program_info(ctx, program));

  poly_ctx_destroy(ctx);
  PASS();
}

static bool boundary_program_resume(PolyDevice device, int missing_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, device);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, device);
  float input[] = {1, -2, 3.5f, 0}, got[4];
  bool written = poly_buffer_write(ctx, a, input, sizeof(input)) == 0;
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, a)));
  PolyUOp *compiled = poly_compile_linear(ctx, poly_test_create_linear(ctx, sink), -1);
  PolyUOp *full = compiled ? poly_test_linear_call_body(compiled, 0) : NULL;
  bool ok = written && full && full->op == POLY_OP_PROGRAM && full->n_src >= 2;
  for (int n = 1; ok && n <= full->n_src; n++) {
    if (missing_metadata == 2 && n != 2) continue;
    PolyUOp *prefix[4];
    memcpy(prefix, full->src, (size_t)n * sizeof(*prefix));
    if (missing_metadata == 2) {
      PolyKernelInfo info = *prefix[0]->arg.kernel_info;
      info.estimates = NULL;
      prefix[0] = poly_uop_tagged_arg(
          ctx, POLY_OP_SINK, prefix[0]->dtype, prefix[0]->src, prefix[0]->n_src,
          poly_arg_kernel_info(&info), prefix[0]->tag, prefix[0]->tag_arg
      );
    }
    PolyUOp *partial = poly_uop(
        ctx, full->op, full->dtype, prefix, n, missing_metadata == 1 ? poly_arg_none() : full->arg
    );
    PolyUOp *call = compiled->src[0];
    PolyUOp **src = malloc((size_t)call->n_src * sizeof(*src));
    if (!src) {
      ok = false;
      break;
    }
    memcpy(src, call->src, (size_t)call->n_src * sizeof(*src));
    src[0] = partial;
    PolyUOp *partial_call = poly_uop_replace_src(ctx, call, src);
    free(src);
    PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, partial_call, poly_arg_none());
    PolyUOp *resumed = poly_compile_linear(ctx, linear, -1);
    PolyUOp *program = resumed ? poly_test_linear_call_body(resumed, 0) : NULL;
    /* X86 also loads its hex SOURCE directly when BINARY is absent. */
    int expected_sources = device == POLY_DEVICE_X86 && n == 3 ? 3 : full->n_src;
    ok = program && program->n_src == expected_sources && poly_program_info(ctx, program) &&
         program->src[0]->arg.kernel_info->estimates;
    for (int i = 0; ok && i < n; i++)
      ok = program->src[i] == full->src[i];
    if (ok)
      ok = poly_run_linear(ctx, resumed, NULL, 0, NULL, 0, true, true, false) == 0 &&
           poly_buffer_read(ctx, out, got, sizeof(got)) == 0;
    for (int i = 0; ok && i < 4; i++)
      ok = got[i] == 2 * input[i];
    if (!ok) fprintf(stderr, "PROGRAM resume device=%d prefix=%d failed\n", device, n);
  }
  poly_ctx_destroy(ctx);
  return ok;
}

TEST(schedule_runtime, boundary_program_resume_cpu) {
  ASSERT_TRUE(boundary_program_resume(POLY_DEVICE_CPU, 0));
  PASS();
}

TEST(schedule_runtime, boundary_program_resume_interp) {
  ASSERT_TRUE(boundary_program_resume(POLY_DEVICE_INTERP, 0));
  PASS();
}

#ifdef POLY_HAS_X86
TEST(schedule_runtime, boundary_program_resume_x86) {
  ASSERT_TRUE(boundary_program_resume(POLY_DEVICE_X86, 0));
  ASSERT_TRUE(boundary_program_resume(POLY_DEVICE_X86, 1));
  ASSERT_TRUE(boundary_program_resume(POLY_DEVICE_X86, 2));
  PASS();
}
#endif

TEST(schedule_runtime, boundary_program_resume_missing_info) {
  ASSERT_TRUE(boundary_program_resume(POLY_DEVICE_CPU, 1));
  PASS();
}

TEST(schedule_runtime, boundary_program_resume_missing_estimates) {
  ASSERT_TRUE(boundary_program_resume(POLY_DEVICE_CPU, 2));
  PASS();
}

TEST(schedule_runtime, compile_linear_rewrites_interp_before_program_verification) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_INTERP);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_INTERP);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_INTERP);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, b)));
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear);
  PolyUOp *raw = poly_test_linear_call_body(linear, 0);
  ASSERT_NOT_NULL(raw);

  int n_raw = 0;
  PolyUOp **raw_topo = poly_uop_toposort_alloc(ctx, raw, &n_raw);
  ASSERT_NOT_NULL(raw_topo);
  int weak_ranges = 0;
  for (int i = 0; i < n_raw; i++)
    weak_ranges += raw_topo[i]->op == POLY_OP_RANGE && poly_dtype_is_weak(raw_topo[i]->dtype);
  poly_uop_toposort_free(raw_topo);
  ASSERT_TRUE(weak_ranges > 0);

  PolyUOp *compiled = poly_compile_linear(ctx, linear, -1);
  ASSERT_NOT_NULL(compiled);
  PolyUOp *program = poly_test_linear_call_body(compiled, 0);
  ASSERT_NOT_NULL(program);
  ASSERT_EQ(program->op, POLY_OP_PROGRAM);
  ASSERT_TRUE(program->n_src >= 2);
  ASSERT_EQ(program->src[0]->op, POLY_OP_SINK);
  ASSERT_EQ(program->src[1]->op, POLY_OP_LINEAR);
  ASSERT_TRUE(poly_type_verify_program(ctx, program->src[0]));

  int n_program = 0;
  PolyUOp **program_topo = poly_uop_toposort_alloc(ctx, program->src[0], &n_program);
  ASSERT_NOT_NULL(program_topo);
  for (int i = 0; i < n_program; i++)
    ASSERT_FALSE(
        program_topo[i]->op == POLY_OP_RANGE && poly_dtype_is_weak(program_topo[i]->dtype)
    );
  poly_uop_toposort_free(program_topo);

  ASSERT_INT_EQ(poly_uop_retain(ctx, compiled), 0);
  float a_data[2] = {1.0f, 2.0f};
  float b_data[2] = {3.0f, 4.0f};
  float got[2] = {0};
  ASSERT_INT_EQ(poly_buffer_write(ctx, a, a_data, sizeof(a_data)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, b, b_data, sizeof(b_data)), 0);
  ASSERT_INT_EQ(poly_run_linear(ctx, compiled, NULL, 0, NULL, 0, true, true, false), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, out, got, sizeof(got)), 0);
  ASSERT_FLOAT_EQ(got[0], 4.0f, 1e-6f);
  ASSERT_FLOAT_EQ(got[1], 6.0f, 1e-6f);

  poly_uop_release(ctx, compiled);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, compile_linear_sets_kernel_info_beam) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, b)));
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear);
  PolyUOp *call = poly_test_linear_call(linear, 0);
  PolyUOp *body = poly_test_linear_call_body(linear, 0);
  ASSERT_NOT_NULL(call);
  ASSERT_NOT_NULL(body);
  ASSERT_EQ(body->arg.kind, POLY_ARG_KERNEL_INFO);

  /* Tinygrad compile_linear's pm_beam changes only KernelInfo.beam. Tagging
   * the SINK skips optimization so this regression tests topology, not search. */
  PolyUOp *tagged = poly_uop_tagged_arg(
      ctx, POLY_OP_SINK, body->dtype, body->src, body->n_src, body->arg, 1, body->tag_arg
  );
  PolyUOp **call_src = malloc((size_t)call->n_src * sizeof(*call_src));
  ASSERT_NOT_NULL(call_src);
  memcpy(call_src, call->src, (size_t)call->n_src * sizeof(*call_src));
  call_src[0] = tagged;
  PolyUOp *tagged_call = poly_uop(ctx, POLY_OP_CALL, call->dtype, call_src, call->n_src, call->arg);
  free(call_src);
  ASSERT_NOT_NULL(tagged_call);
  PolyUOp *tagged_linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, tagged_call, poly_arg_none());
  PolyUOp *compiled = poly_compile_linear(ctx, tagged_linear, 4);
  ASSERT_NOT_NULL(compiled);
  PolyUOp *program = poly_test_linear_call_body(compiled, 0);
  ASSERT_EQ(program->op, POLY_OP_PROGRAM);
  ASSERT_EQ(program->src[0]->arg.kind, POLY_ARG_KERNEL_INFO);
  ASSERT_STR_EQ(program->src[0]->arg.kernel_info->name, body->arg.kernel_info->name);
  ASSERT_INT_EQ(program->src[0]->arg.kernel_info->beam, 4);
  ASSERT_INT_EQ(program->src[0]->tag, 1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, run_linear_executes_current_call_graph) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  float a_data[4] = {1, 2, 3, 4};
  float b_data[4] = {10, 20, 30, 40};
  float got[4] = {0};
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_uop_retain(ctx, a), 0);
  ASSERT_INT_EQ(poly_uop_retain(ctx, b), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, a, a_data, sizeof(a_data)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, b, b_data, sizeof(b_data)), 0);
  PolyUOp *value = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *realized = NULL;
  PolyVarBinding *vars = NULL;
  int n_vars = 0;
  PolyUOp *linear = poly_linear_with_vars(ctx, &value, 1, &realized, &vars, &n_vars);
  ASSERT_NOT_NULL(linear);
  ASSERT_NOT_NULL(realized);

  ASSERT_INT_EQ(poly_run_linear(ctx, linear, vars, n_vars, NULL, 0, true, false, false), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, realized, got, sizeof(got)), 0);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(got[i], a_data[i] + b_data[i], 1e-6f);

  free(vars);
  poly_uop_release(ctx, a);
  poly_uop_release(ctx, b);
  poly_ctx_destroy(ctx);
  PASS();
}

extern int poly_test_runtime_env_stamp_count(bool reset);
extern int poly_test_linear_scratch_allocations(bool reset);
extern void poly_test_linear_scratch_fail_after(int count);

static PolyUOp *scratch_copy_call(PolyCtx *ctx, PolyUOp *dst, PolyUOp *src) {
  PolyUOp *copy = poly_uop1(
      ctx, POLY_OP_COPY, src->dtype, src,
      poly_arg_str(poly_uop_device_uop_cached(ctx, dst, NULL)->arg.str)
  );
  PolyUOp *args[] = {copy, dst, src};
  return poly_uop(ctx, POLY_OP_CALL, POLY_VOID, args, 3, poly_arg_none());
}

TEST(schedule_runtime, linear_scratch_reused_but_bindings_are_fresh) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *c = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
  PolyUOp *calls[] = {
      scratch_copy_call(ctx, b, a), scratch_copy_call(ctx, c, b), scratch_copy_call(ctx, b, c)};
  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 3, poly_arg_none());
  ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
  bool ok = true;
  int counts[3];
  float inputs[] = {1, 2, 3};
  for (int i = 0; i < 3; i++) {
    float got = 0;
    PolyBuffer replacement = poly_buffer_make_host_view(&inputs[i], sizeof(inputs[i]));
    ok &= poly_buffer_attach(ctx, a, &replacement) == 0;
    poly_test_linear_scratch_allocations(true);
    ok &= poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false) == 0;
    counts[i] = poly_test_linear_scratch_allocations(false);
    ok &= poly_buffer_read(ctx, c, &got, sizeof(got)) == 0 && got == inputs[i];
  }
  PolyUOp *empty = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, NULL, 0, poly_arg_none());
  poly_test_linear_scratch_allocations(true);
  ok &= poly_run_linear(ctx, empty, NULL, 0, NULL, 0, true, true, false) == 0;
  int empty_count = poly_test_linear_scratch_allocations(false);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  for (int i = 0; i < 3; i++)
    ASSERT_INT_EQ(counts[i], 3);
  ASSERT_INT_EQ(empty_count, 0);
  PASS();
}

TEST(schedule_runtime, linear_scratch_program_arguments) {
  for (int n = 16; n <= 17; n++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *buf[17];
    for (int i = 0; i < n; i++) {
      buf[i] = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
      ASSERT_INT_EQ(poly_uop_retain(ctx, buf[i]), 0);
      float value = (float)i;
      ASSERT_INT_EQ(poly_buffer_write(ctx, buf[i], &value, sizeof(value)), 0);
    }
    PolyUOp *sum = buf[1];
    for (int i = 2; i < n; i++)
      sum = poly_uop_add(ctx, sum, buf[i]);
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, buf[0], sum));
    PolyUOp *linear = poly_compile_linear(ctx, poly_test_create_linear(ctx, sink), 0);
    ASSERT_NOT_NULL(linear);
    ASSERT_INT_EQ(poly_test_linear_call_n_buffers(linear, 0), n);
    ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
    /* Fail the first allocation after the three LINEAR binding arrays.
     * Only the larger program needs a heap argument list. */
    bool ok = true;
    for (int pass = 0; pass < 2; pass++) {
      float got = -1;
      poly_test_linear_scratch_allocations(true);
      poly_test_linear_scratch_fail_after(pass ? -1 : 3);
      int rc = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false);
      poly_test_linear_scratch_fail_after(-1);
      bool failed = !pass && n > 16;
      ok &= rc == (failed ? -1 : 0);
      ok &= poly_test_linear_scratch_allocations(false) == (n > 16 ? 4 : 3);
      ok &= poly_buffer_read(ctx, buf[0], &got, sizeof(got)) == 0;
      ok &= got == (failed ? 0 : n * (n - 1) / 2);
    }
    poly_uop_release(ctx, linear);
    for (int i = 0; i < n; i++)
      poly_uop_release(ctx, buf[i]);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
  }
  PASS();
}

TEST(schedule_runtime, linear_scratch_growth_failure_preserves_untouched_outputs) {
  /* First COPY needs two arguments, then PROGRAM needs three. Failure while
   * growing scratch may invalidate the written prefix, never the suffix. */
  for (int failure = -1; failure < 6; failure++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
    PolyUOp *out[3];
    ASSERT_INT_EQ(poly_uop_retain(ctx, a), 0);
    float input = 2, old = 7, got = 0;
    ASSERT_INT_EQ(poly_buffer_write(ctx, a, &input, sizeof(input)), 0);
    for (int i = 0; i < 3; i++) {
      out[i] = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
      ASSERT_INT_EQ(poly_uop_retain(ctx, out[i]), 0);
      ASSERT_INT_EQ(poly_buffer_write(ctx, out[i], &old, sizeof(old)), 0);
    }
    PolyUOp *program = poly_compile_linear(
        ctx,
        poly_test_create_linear(
            ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, out[1], poly_uop_add(ctx, out[0], a)))
        ),
        0
    );
    ASSERT_NOT_NULL(program);
    ASSERT_INT_EQ(poly_test_linear_call_n_buffers(program, 0), 3);
    PolyUOp *calls[] = {
        scratch_copy_call(ctx, out[0], a), program->src[0], scratch_copy_call(ctx, out[2], out[1]),
        program->src[0]};
    PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 4, poly_arg_none());
    poly_test_linear_scratch_allocations(true);
    poly_test_linear_scratch_fail_after(failure);
    int rc = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false);
    poly_test_linear_scratch_fail_after(-1);
    int count = poly_test_linear_scratch_allocations(false);
    bool ok = rc == (failure < 0 ? 0 : -1);
    ok &= poly_buffer_failed(poly_buffer_get(ctx, out[0])) == (failure >= 3);
    for (int i = 1; i < 3; i++)
      ok &= !poly_buffer_failed(poly_buffer_get(ctx, out[i])) &&
            poly_buffer_read(ctx, out[i], &got, sizeof(got)) == 0 && got == (failure < 0 ? 4 : old);
    ok &= !poly_buffer_failed(poly_buffer_get(ctx, a));
    for (int i = 0; i < 3; i++)
      poly_uop_release(ctx, out[i]);
    poly_uop_release(ctx, a);
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(ok);
    ASSERT_INT_EQ(count, failure >= 0 && failure < 3 ? 3 : 6);
  }
  PASS();
}

TEST(schedule_runtime, linear_scratch_clears_multi_and_scalar_items) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *input[2], *out[2];
  for (int i = 0; i < 2; i++) {
    input[i] = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
    out[i] = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_INTERP);
    ASSERT_INT_EQ(poly_uop_retain(ctx, input[i]), 0);
    float value = (float)(10 + i);
    ASSERT_INT_EQ(poly_buffer_write(ctx, input[i], &value, sizeof(value)), 0);
  }
  PolyUOp *in_stack = poly_uop(ctx, POLY_OP_MSTACK, POLY_FLOAT32, input, 2, poly_arg_none());
  PolyUOp *out_stack = poly_uop(ctx, POLY_OP_MSTACK, POLY_FLOAT32, out, 2, poly_arg_none());
  /* COPY's body describes the transfer; the CALL carries the MultiBuffers. */
  PolyUOp *scalar = scratch_copy_call(ctx, out[0], input[0]);
  PolyUOp *multi_args[] = {scalar->src[0], out_stack, in_stack};
  PolyUOp *multi = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, multi_args, 3, poly_arg_none());
  PolyUOp *calls[] = {multi, scalar, multi};
  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 3, poly_arg_none());
  poly_test_linear_scratch_allocations(true);
  int rc = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false);
  int count = poly_test_linear_scratch_allocations(false);
  bool ok = rc == 0;
  for (int i = 0; i < 2; i++) {
    float got = 0;
    ok &= poly_buffer_read(ctx, out[i], &got, sizeof(got)) == 0 && got == 10 + i;
  }
  /* Resolve the destination's allocated lane array, then fail on the source.
   * Cleanup must free those items without invalidating an unwritten output. */
  poly_buffer_fail(poly_buffer_get(ctx, input[0]));
  PolyUOp *failed = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, multi, poly_arg_none());
  ok &= poly_run_linear(ctx, failed, NULL, 0, NULL, 0, true, true, false) == -1;
  for (int i = 0; i < 2; i++)
    ok &= !poly_buffer_failed(poly_buffer_get(ctx, out[i]));
  for (int i = 0; i < 2; i++)
    poly_uop_release(ctx, input[i]);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  ASSERT_INT_EQ(count, 3);
  PASS();
}

TEST(schedule_runtime, replay_reads_compiler_policy_once_per_invocation) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_INTERP);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_INTERP);
  PolyUOp *linear = poly_test_create_linear(
      ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_add(ctx, a, a)))
  );
  PolyUOp *compiled = poly_compile_linear(ctx, linear, 0);
  ASSERT_NOT_NULL(compiled);
  ASSERT_INT_EQ(compiled->n_src, 1);
  PolyUOp *calls[] = {compiled->src[0], compiled->src[0]};
  PolyUOp *twice = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 2, poly_arg_none());
  ASSERT_INT_EQ(poly_uop_retain(ctx, twice), 0);
  float input[] = {2, 3}, got[2] = {0};
  ASSERT_INT_EQ(poly_buffer_write(ctx, a, input, sizeof(input)), 0);
  int old = poly_get_noopt(), counts[3];
  bool ok = true;
  for (int i = 0; i < 3; i++) {
    poly_set_noopt(i == 1 ? !old : old);
    poly_test_runtime_env_stamp_count(true);
    ok &= poly_run_linear(ctx, twice, NULL, 0, NULL, 0, true, true, false) == 0;
    counts[i] = poly_test_runtime_env_stamp_count(false);
    ok &= poly_runtime_cache_len(ctx) == (i == 0 ? 1u : 2u);
    ok &= poly_buffer_read(ctx, out, got, sizeof(got)) == 0;
    ok &= got[0] == 4 && got[1] == 6;
  }
  poly_set_noopt(old);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  ASSERT_INT_EQ(counts[0], 1);
  ASSERT_INT_EQ(counts[1], 1);
  ASSERT_INT_EQ(counts[2], 1);
  PASS();
}

extern uint64_t poly_test_beam_cache_key(PolyCtx *, PolyUOp *, int, PolyDevice);

TEST(schedule_runtime, cpu_ordered_reductions_separate_runtime_and_beam_caches) {
  const char *value = getenv("POLY_CPU_ORDERED_REDUCTIONS");
  char *saved = value ? strdup(value) : NULL;
  setenv("POLY_CPU_ORDERED_REDUCTIONS", "0", 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_add(ctx, a, a)));
  ASSERT_INT_EQ(poly_uop_retain(ctx, sink), 0);
  PolyUOp *linear = poly_compile_linear(ctx, poly_test_create_linear(ctx, sink), 0);
  bool ok = linear && poly_uop_retain(ctx, linear) == 0;
  uint64_t keys[3] = {0}, interp_keys[3] = {0};
  for (int i = 0; ok && i < 3; i++) {
    setenv("POLY_CPU_ORDERED_REDUCTIONS", i == 1 ? "1" : "0", 1);
    keys[i] = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_CPU);
    interp_keys[i] = poly_test_beam_cache_key(ctx, sink, 2, POLY_DEVICE_INTERP);
    ok &= poly_ctx_collect(ctx) == 0;
    float input[] = {i, 2, 3, 4}, got[4] = {0};
    ok &= poly_buffer_write(ctx, a, input, sizeof(input)) == 0;
    ok &= poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false) == 0;
    ok &= poly_runtime_cache_len(ctx) == (i == 0 ? 1u : 2u);
    ok &= poly_buffer_read(ctx, out, got, sizeof(got)) == 0;
    for (int j = 0; j < 4; j++)
      ok &= got[j] == 2 * input[j];
  }
  if (saved)
    setenv("POLY_CPU_ORDERED_REDUCTIONS", saved, 1);
  else
    unsetenv("POLY_CPU_ORDERED_REDUCTIONS");
  free(saved);
  if (linear) poly_uop_release(ctx, linear);
  poly_uop_release(ctx, sink);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  ASSERT_TRUE(keys[0] && keys[1] && keys[0] != keys[1] && keys[0] == keys[2]);
  ASSERT_TRUE(
      interp_keys[0] && interp_keys[0] == interp_keys[1] && interp_keys[0] == interp_keys[2]
  );
  PASS();
}

TEST(schedule_runtime, noopt_separates_program_cache) {
  int old = poly_get_noopt();
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 128, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 128, POLY_DEVICE_CPU);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, a)));
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  poly_set_noopt(0);
  PolyUOp *optimized = poly_compile_linear(ctx, linear, 0);
  if (optimized) poly_uop_retain(ctx, optimized);
  size_t first = poly_to_program_cache_len(ctx);
  poly_set_noopt(1);
  PolyUOp *unoptimized = poly_compile_linear(ctx, linear, 0);
  if (unoptimized) poly_uop_retain(ctx, unoptimized);
  size_t second = poly_to_program_cache_len(ctx);
  poly_set_noopt(0);
  PolyUOp *restored = poly_compile_linear(ctx, linear, 0);
  bool valid = optimized && unoptimized && optimized != unoptimized && restored == optimized &&
               second > first;
  float values[128], got[128];
  for (int i = 0; i < 128; i++)
    values[i] = (float)i;
  valid &= poly_buffer_write(ctx, a, values, sizeof(values)) == 0;
  PolyUOp *programs[] = {optimized, unoptimized};
  for (int p = 0; valid && p < 2; p++) {
    valid &= poly_run_linear(ctx, programs[p], NULL, 0, NULL, 0, true, true, false) == 0;
    valid &= poly_buffer_read(ctx, out, got, sizeof(got)) == 0;
    for (int i = 0; valid && i < 128; i++)
      valid &= got[i] == 2 * values[i];
  }
  poly_set_noopt(old);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(schedule_runtime, transcendental_separates_program_cache) {
  int old = poly_get_transcendental();
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 128, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 128, POLY_DEVICE_CPU);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, a)));
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  poly_set_transcendental(1);
  PolyUOp *optimized = poly_compile_linear(ctx, linear, 0);
  if (optimized) poly_uop_retain(ctx, optimized);
  size_t first = poly_to_program_cache_len(ctx);
  poly_set_transcendental(2);
  PolyUOp *unoptimized = poly_compile_linear(ctx, linear, 0);
  if (unoptimized) poly_uop_retain(ctx, unoptimized);
  size_t second = poly_to_program_cache_len(ctx);
  poly_set_transcendental(1);
  PolyUOp *restored = poly_compile_linear(ctx, linear, 0);
  bool valid = optimized && unoptimized && restored == optimized && second > first;
  float values[128], got[128];
  for (int i = 0; i < 128; i++)
    values[i] = (float)i;
  valid &= poly_buffer_write(ctx, a, values, sizeof(values)) == 0;
  PolyUOp *programs[] = {optimized, unoptimized};
  for (int p = 0; valid && p < 2; p++) {
    valid &= poly_run_linear(ctx, programs[p], NULL, 0, NULL, 0, true, true, false) == 0;
    valid &= poly_buffer_read(ctx, out, got, sizeof(got)) == 0;
    for (int i = 0; valid && i < 128; i++)
      valid &= got[i] == 2 * values[i];
  }
  poly_set_transcendental(old);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(schedule_runtime, default_dtypes_separate_program_cache) {
  int old_f = poly_get_default_float(), old_i = poly_get_default_int();
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *linear = poly_test_create_linear(
      ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_add(ctx, a, a)))
  );
  poly_set_default_float(12);
  poly_set_default_int(6);
  PolyUOp *first = poly_compile_linear(ctx, linear, 0);
  if (first) poly_uop_retain(ctx, first);
  size_t n_first = poly_to_program_cache_len(ctx);
  poly_set_default_float(13);
  PolyUOp *second = poly_compile_linear(ctx, linear, 0);
  if (second) poly_uop_retain(ctx, second);
  size_t n_second = poly_to_program_cache_len(ctx);
  poly_set_default_int(8);
  PolyUOp *third = poly_compile_linear(ctx, linear, 0);
  if (third) poly_uop_retain(ctx, third);
  size_t n_third = poly_to_program_cache_len(ctx);
  poly_set_default_float(12);
  poly_set_default_int(6);
  PolyUOp *restored = poly_compile_linear(ctx, linear, 0);
  /* Identical emitted instructions may CSE to the same PROGRAM; distinct
   * policy cache entries, not pointer inequality, prove the configuration key. */
  bool ok =
      first && second && third && restored == first && n_second > n_first && n_third > n_second;
  poly_set_default_float(old_f);
  poly_set_default_int(old_i);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, owner_compiler_options_separate_program_cache) {
  /* to_program_key includes compiler policy even when this particular graph
   * emits identical code. Restoring policy must reuse its original entry. */
  const char *names[] = {"NUM_CPU_THREADS", "NOLOCALS",        "TC_SELECT",     "TC_OPT",
                         "BEAM_UOPS_MAX",   "BEAM_UPCAST_MAX", "BEAM_LOCAL_MAX"};
  const char *first_values[] = {"1", "0", "-1", "0", "3000", "256", "1024"};
  const char *second_values[] = {"2", "1", "0", "256", "1", "4", "32"};
  bool ok = true;
  for (size_t i = 0; i < sizeof(names) / sizeof(*names); i++) {
    int beam = !strncmp(names[i], "BEAM_", 5);
    const char *prior = getenv(names[i]);
    char *saved = prior ? strdup(prior) : NULL;
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
    PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
    PolyUOp *linear = poly_test_create_linear(
        ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_add(ctx, a, a)))
    );
    setenv(names[i], first_values[i], 1);
    PolyUOp *first = poly_compile_linear(ctx, linear, beam);
    if (first) poly_uop_retain(ctx, first);
    size_t n_first = poly_to_program_cache_len(ctx);
    setenv(names[i], second_values[i], 1);
    PolyUOp *second = poly_compile_linear(ctx, linear, beam);
    size_t n_second = poly_to_program_cache_len(ctx);
    setenv(names[i], first_values[i], 1);
    PolyUOp *restored = poly_compile_linear(ctx, linear, beam);
    bool matched = first && second && restored == first && n_second > n_first &&
                   poly_to_program_cache_len(ctx) == n_second;
    if (!matched)
      fprintf(stderr, "cache policy %s: entries %zu -> %zu\n", names[i], n_first, n_second);
    ok &= matched;
    if (saved)
      setenv(names[i], saved, 1);
    else
      unsetenv(names[i]);
    free(saved);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(ok);
  PASS();
}

TEST(schedule_runtime, closeout_runtime_cache_preserves_call_device_identity) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_CPU);
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 1, 0);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *store = poly_uop2(
      ctx, POLY_OP_STORE, POLY_VOID, poly_uop_index(ctx, param, &zero, 1),
      poly_uop_const_float(ctx, 7.0), poly_arg_none()
  );
  PolyUOp *sink = poly_test_kernel_sink(ctx, &store, 1, "call_device_identity");
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, sink, out, poly_arg_none());
  PolyUOp *linear = poly_compile_linear(
      ctx, poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none()), -1
  );
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
  poly_runtime_cache_clear(ctx);
  bool correct = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, false, true, false) == 0;
  size_t first = poly_runtime_cache_len(ctx);
  PolyUOp *other = poly_uop_new_buffer(
      ctx, poly_device_uop_from_name(ctx, "CPU:1"), 1, POLY_FLOAT32, poly_ctx_next_unique_id(ctx)
  );
  PolyUOp *other_call =
      poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, linear->src[0]->src[0], other, poly_arg_none());
  PolyUOp *other_linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, other_call, poly_arg_none());
  correct &= poly_run_linear(ctx, other_linear, NULL, 0, NULL, 0, false, true, false) == 0;
  float value = 0;
  correct &= poly_buffer_read(ctx, other, &value, sizeof(value)) == 0 && value == 7.0f;
  if (poly_runtime_cache_len(ctx) != first + 1)
    fprintf(
        stderr, "CPU:1 reused CPU runtime identity: %zu -> %zu\n", first,
        poly_runtime_cache_len(ctx)
    );
  correct &= first == 1 && poly_runtime_cache_len(ctx) == first + 1;
  poly_uop_release(ctx, linear);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(schedule_runtime, program_and_runtime_caches_reuse_current_keys) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *sink =
      poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, poly_uop_alu2(ctx, POLY_OP_ADD, a, b)));
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear);
  poly_to_program_cache_clear(ctx);
  poly_runtime_cache_clear(ctx);

  PolyUOp *compiled0 = poly_compile_linear(ctx, linear, -1);
  ASSERT_NOT_NULL(compiled0);
  /* The C local is the owner corresponding to Tinygrad's live Python LINEAR. */
  ASSERT_INT_EQ(poly_uop_retain(ctx, compiled0), 0);
  size_t program_entries = poly_to_program_cache_len(ctx);
  ASSERT_TRUE(program_entries > 0);
  PolyUOp *compiled1 = poly_compile_linear(ctx, linear, -1);
  ASSERT_PTR_EQ(compiled1, compiled0);
  ASSERT_INT_EQ((int)poly_to_program_cache_len(ctx), (int)program_entries);

  float a_data[4] = {1, 2, 3, 4};
  float b_data[4] = {5, 6, 7, 8};
  ASSERT_INT_EQ(poly_buffer_write(ctx, a, a_data, sizeof(a_data)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, b, b_data, sizeof(b_data)), 0);
  ASSERT_INT_EQ(poly_run_linear(ctx, compiled0, NULL, 0, NULL, 0, true, true, false), 0);
  size_t runtime_entries = poly_runtime_cache_len(ctx);
  ASSERT_TRUE(runtime_entries > 0);
  ASSERT_INT_EQ(poly_run_linear(ctx, compiled1, NULL, 0, NULL, 0, true, true, false), 0);
  ASSERT_INT_EQ((int)poly_runtime_cache_len(ctx), (int)runtime_entries);

  PolyUOp *cached_program = compiled0->src[0]->src[0];
  ASSERT_INT_EQ(cached_program->op, POLY_OP_PROGRAM);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  PolyUOp *rebuilt = cached_program->tag || cached_program->tag_arg.kind != POLY_ARG_NONE
                         ? poly_uop_tagged_arg(
                               ctx, cached_program->op, cached_program->dtype, cached_program->src,
                               cached_program->n_src, cached_program->arg, cached_program->tag,
                               cached_program->tag_arg
                           )
                         : poly_uop(
                               ctx, cached_program->op, cached_program->dtype, cached_program->src,
                               cached_program->n_src, cached_program->arg
                           );
  ASSERT_PTR_EQ(rebuilt, cached_program);
  ASSERT_INT_EQ(poly_run_linear(ctx, compiled0, NULL, 0, NULL, 0, true, true, false), 0);
  ASSERT_INT_EQ((int)poly_runtime_cache_len(ctx), (int)runtime_entries);

  poly_uop_release(ctx, compiled0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, symbolic_template_replays_without_model_owner) {
  /* symcpg-style candidate x row loss evaluation stays a direct LINEAR client. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *inputs[8], *expanded[8];
  int64_t shape[] = {2, 3}, rows[] = {1, 3}, candidates[] = {2, 1}, axis[] = {1};
  for (int i = 0; i < 8; i++) {
    inputs[i] = poly_test_buffer_on_device(ctx, POLY_FLOAT32, i < 4 ? 3 : 2, POLY_DEVICE_CPU);
    expanded[i] = poly_uop_expand(
        ctx, poly_uop_reshape(ctx, inputs[i], i < 4 ? rows : candidates, 2), shape, 2
    );
  }
  PolyUOp *pred = poly_uop_add(
      ctx,
      poly_uop_add(
          ctx, poly_uop_mul(ctx, expanded[0], expanded[4]),
          poly_uop_mul(ctx, expanded[1], expanded[5])
      ),
      poly_uop_add(ctx, poly_uop_mul(ctx, expanded[2], expanded[6]), expanded[7])
  );
  PolyUOp *diff = poly_uop_sub(ctx, pred, expanded[3]);
  PolyUOp *loss = poly_uop_mul(
      ctx, poly_uop_reduce_axis(ctx, POLY_OP_ADD, poly_uop_mul(ctx, diff, diff), axis, 1),
      poly_uop_const_float(ctx, 1.0 / 3.0)
  );
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 2, POLY_DEVICE_CPU);
  PolyUOp *linear = poly_compile_linear(
      ctx, poly_test_create_linear(ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, loss))), -1
  );
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(poly_uop_retain(ctx, linear), 0);
  size_t programs = poly_to_program_cache_len(ctx), runtimes = 0;
  uint64_t resident = 0;
  float data[8][3] = {{1, 2, 3}, {2, -1, 1}, {2, -2, 3}, {0, 1, 2},
                      {1, 2},    {0, 1},     {1, -1},    {0, 2}};
  for (int repeat = 0; repeat < 12; repeat++) {
    data[0][0] = (float)repeat;
    data[4][1] = (float)repeat / 4;
    for (int i = 0; i < 8; i++)
      ASSERT_INT_EQ(poly_buffer_write(ctx, inputs[i], data[i], (i < 4 ? 3 : 2) * sizeof(float)), 0);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_INT_EQ(poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false), 0);
    float actual[2];
    ASSERT_INT_EQ(poly_buffer_read(ctx, out, actual, sizeof(actual)), 0);
    for (int k = 0; k < 2; k++) {
      float expected = 0;
      for (int r = 0; r < 3; r++) {
        float residual = data[4][k] * data[0][r] + data[5][k] * data[1][r] +
                         data[6][k] * data[2][r] + data[7][k] - data[3][r];
        expected += residual * residual / 3;
      }
      ASSERT_TRUE(isfinite(actual[k]));
      ASSERT_FLOAT_EQ(actual[k], expected, 1e-4f);
    }
    if (repeat == 0) {
      runtimes = poly_runtime_cache_len(ctx);
      resident = ctx->mem_used;
    }
    ASSERT_TRUE(poly_to_program_cache_len(ctx) == programs);
    ASSERT_TRUE(poly_runtime_cache_len(ctx) == runtimes);
    ASSERT_TRUE(ctx->mem_used == resident);
  }
  poly_uop_release(ctx, linear);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_TRUE(ctx->mem_used == 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, memory_plan_honors_no_memory_planner) {
  const char *value = getenv("NO_MEMORY_PLANNER");
  char *saved = value ? strdup(value) : NULL;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 16, POLY_DEVICE_CPU);
  PolyUOp *body = poly_uop_sink_ex(ctx, NULL, 0, "test", 1);
  PolyUOp *call = poly_uop2(ctx, POLY_OP_CALL, POLY_VOID, body, buffer, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  setenv("NO_MEMORY_PLANNER", "1", 1);
  bool disabled = poly_memory_plan_rewrite(ctx, linear, NULL, 0) == linear;
  setenv("NO_MEMORY_PLANNER", "0", 1);
  PolyUOp *planned = poly_memory_plan_rewrite(ctx, linear, NULL, 0);
  bool enabled = planned && planned != linear && planned->src[0]->src[1]->op == POLY_OP_BITCAST;
  if (saved)
    setenv("NO_MEMORY_PLANNER", saved, 1);
  else
    unsetenv("NO_MEMORY_PLANNER");
  free(saved);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(disabled);
  ASSERT_TRUE(enabled);
  PASS();
}

TEST(schedule_runtime, memory_plan_rewrite_uses_one_arena_for_disjoint_temporaries) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *input = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 256, POLY_DEVICE_CPU);
  PolyUOp *tmp0 = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 256, POLY_DEVICE_CPU);
  PolyUOp *tmp1 = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 256, POLY_DEVICE_CPU);
  PolyUOp *output = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 256, POLY_DEVICE_CPU);
  PolyUOp *body = poly_uop_sink_ex(ctx, NULL, 0, "test", 1);
  PolyUOp *call0_src[] = {body, tmp0, input};
  PolyUOp *call1_src[] = {body, tmp1, tmp0};
  PolyUOp *call2_src[] = {body, output, tmp1};
  PolyUOp *calls[] = {
      poly_uop(ctx, POLY_OP_CALL, POLY_VOID, call0_src, 3, poly_arg_none()),
      poly_uop(ctx, POLY_OP_CALL, POLY_VOID, call1_src, 3, poly_arg_none()),
      poly_uop(ctx, POLY_OP_CALL, POLY_VOID, call2_src, 3, poly_arg_none()),
  };
  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, 3, poly_arg_none());
  PolyUOp *held[] = {input, output};
  PolyUOp *planned = poly_memory_plan_rewrite(ctx, linear, held, 2);
  ASSERT_NOT_NULL(planned);
  PolyUOp *planned_tmp0 = planned->src[0]->src[1];
  PolyUOp *planned_tmp1 = planned->src[1]->src[1];
  ASSERT_EQ(planned_tmp0->op, POLY_OP_BITCAST);
  ASSERT_EQ(planned_tmp1->op, POLY_OP_BITCAST);
  ASSERT_EQ(planned_tmp0->src[0]->op, POLY_OP_SHRINK);
  ASSERT_EQ(planned_tmp1->src[0]->op, POLY_OP_SHRINK);
  ASSERT_PTR_EQ(planned_tmp0->src[0]->src[0], planned_tmp1->src[0]->src[0]);
  ASSERT_PTR_EQ(planned->src[0]->src[2], input);
  ASSERT_PTR_EQ(planned->src[2]->src[1], output);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, memory_allocator_rejects_wrapped_bucket_size) {
  PolyTLSFAllocator *allocator = poly_tlsf_allocator_new(SIZE_MAX - 255, 256, 32);
  ASSERT_NOT_NULL(allocator);
  bool rejected = poly_tlsf_allocator_alloc(allocator, SIZE_MAX) == SIZE_MAX;
  size_t small = poly_tlsf_allocator_alloc(allocator, 256);
  bool reusable = small == 0 && poly_tlsf_allocator_free(allocator, small) == 0;
  poly_tlsf_allocator_destroy(allocator);
  ASSERT_TRUE(rejected && reusable);
  PASS();
}

TEST(schedule_runtime, memory_plan_virtual_capacity_uses_peak_not_sum_limit) {
  /* No device allocation: disjoint lifetimes fit one arena even when the
   * planner's sum(bytes)*2 upper bound exceeds the host address width. */
  for (int count = 5; count <= 9; count += 4) {
    PolyCtx *ctx = poly_ctx_new();
    int64_t bytes = (int64_t)(SIZE_MAX / 8 + 1);
    PolyUOp *body = poly_uop_sink_ex(ctx, NULL, 0, "virtual_capacity", 1);
    PolyUOp *calls[9];
    for (int i = 0; i < count; i++) {
      PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, bytes / 4, POLY_DEVICE_CPU);
      PolyUOp *sources[] = {body, buffer};
      calls[i] = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, sources, 2, poly_arg_none());
    }
    PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, count, poly_arg_none());
    PolyUOp *planned = poly_memory_plan_rewrite(ctx, linear, NULL, 0);
    bool valid = planned != NULL;
    const PolyUOp *arena = NULL;
    for (int i = 0; valid && i < count; i++) {
      PolyUOp *view = planned->src[i]->src[1];
      const PolyUOp *current = view;
      while (current->n_src && (current->op == POLY_OP_BITCAST || current->op == POLY_OP_SHRINK ||
                                current->op == POLY_OP_RESHAPE))
        current = current->src[0];
      /* A full-arena SHRINK can fold away; ownership and extent are invariant. */
      valid = current->op == POLY_OP_BUFFER && (!arena || arena == current) &&
              poly_uop_max_numel(ctx, current) == bytes &&
              poly_uop_max_numel(ctx, view) == bytes / 4 &&
              poly_dtype_eq(view->dtype, POLY_FLOAT32);
      arena = current;
    }
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(valid);
  }
  PASS();
}

TEST(schedule_runtime, memory_plan_tuple_view_resolves_before_arena_allocation) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  const char *devices[] = {"CPU", "CPU:1"};
  PolyUOp *device = poly_device_uop_from_names(ctx, devices, 2);
  PolyUOp *arena = poly_uop_new_buffer(ctx, device, 256, POLY_INT8, poly_ctx_next_unique_id(ctx));
  ASSERT_NOT_NULL(arena);
  PolyUOp *slice = poly_uop_shrink(ctx, arena, (int64_t[][2]){{0, 16}}, 1);
  PolyUOp *view = poly_uop1(ctx, POLY_OP_BITCAST, POLY_FLOAT32, slice, poly_arg_none());
  ASSERT_NOT_NULL(view);

  /* Tinygrad 2026-08-22 a9069c17 UOp.buffer recursively creates base Buffer
   * metadata before constructing the memory-planner view (uop/ops.py:922-946). */
  ASSERT_FALSE(poly_buffer_is_allocated(ctx, arena));
  PolyBuffer *resolved = poly_uop_buffer_handle(ctx, view);
  ASSERT_NOT_NULL(resolved);
  ASSERT_TRUE(poly_buffer_is_multi(resolved));
  ASSERT_INT_EQ(resolved->n_bufs, 2);
  PolyBuffer *resolved_children[2];
  for (int lane = 0; lane < resolved->n_bufs; lane++) {
    PolyBuffer *child = poly_buffer_multi_child(resolved, lane);
    ASSERT_NOT_NULL(child);
    resolved_children[lane] = child;
    ASSERT_NOT_NULL(child->base);
    ASSERT_INT_EQ(child->nbytes, 16);
    ASSERT_INT_EQ(child->base->nbytes, 256);
    ASSERT_PTR_EQ(child->base->ptr, NULL);
  }
  ASSERT_PTR_EQ(poly_uop_buffer_handle(ctx, view), resolved);
  for (int lane = 0; lane < resolved->n_bufs; lane++)
    ASSERT_PTR_EQ(poly_buffer_multi_child(resolved, lane), resolved_children[lane]);
  PolyBuffer *lane0 = poly_buffer_multi_child(resolved, 0);
  ASSERT_INT_EQ(poly_buffer_handle_ensure_allocated(ctx, lane0), 0);
  ASSERT_NOT_NULL(lane0->ptr);
  ASSERT_NOT_NULL(lane0->base->ptr);
  ASSERT_PTR_EQ(poly_buffer_multi_child(resolved, 1)->base->ptr, NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, memory_plan_rewrite_plans_tuple_device_buffer) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  const char *names[] = {"CPU", "CPU:1"};
  PolyUOp *device = poly_device_uop_from_names(ctx, names, 2);
  ASSERT_NOT_NULL(device);
  PolyUOp *buffer = poly_uop_new_buffer(ctx, device, 4, POLY_FLOAT32, poly_ctx_next_unique_id(ctx));
  ASSERT_NOT_NULL(buffer);
  PolyUOp *body = poly_uop0(ctx, POLY_OP_CUSTOM_FUNCTION, POLY_VOID, poly_arg_str("probe"));
  PolyUOp *call_src[] = {body, buffer};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, call_src, 2, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
  PolyUOp *planned = poly_memory_plan_rewrite(ctx, linear, NULL, 0);
  ASSERT_NOT_NULL(planned);
  PolyUOp *arg = planned->src[0]->src[1];
  ASSERT_EQ(arg->op, POLY_OP_BITCAST);
  ASSERT_EQ(arg->src[0]->op, POLY_OP_SHRINK);
  ASSERT_EQ(arg->src[0]->src[0]->op, POLY_OP_BUFFER);
  PolyUOp *arena_device = poly_uop_device_uop_cached(ctx, arg->src[0]->src[0], NULL);
  ASSERT_NOT_NULL(arena_device);
  ASSERT_EQ(arena_device->arg.kind, POLY_ARG_STRING_TUPLE);
  ASSERT_INT_EQ(arena_device->arg.string_tuple.n, 2);
  ASSERT_STR_EQ(arena_device->arg.string_tuple.vals[0], "CPU");
  ASSERT_STR_EQ(arena_device->arg.string_tuple.vals[1], "CPU:1");

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, jit_capture_preserves_resolution_failure) {
  PolyCtx *ctx = poly_ctx_new();
  PolyJit *jit = poly_jit_new(ctx);
  PolyDiagnostic empty, failure;
  ASSERT_INT_EQ(poly_jit_begin_capture(jit, NULL, 0), 0);
  ASSERT_INT_EQ(poly_jit_end_capture(jit, NULL, 0), -1);
  ASSERT_INT_EQ(poly_ctx_error_copy(ctx, &empty, sizeof(empty)), 1);
  ASSERT_STR_EQ(empty.code, "JIT_CAPTURE_FAILED");
  ASSERT_STR_EQ(empty.message, "didn't JIT anything");

  /* Recreate the malformed CALL once emitted for a shaped GEMM slice.
   * Capture records work, but the first replay cannot bind the expression. */
  PolyUOp *param = poly_test_program_param(ctx, POLY_FLOAT32, 8, 0);
  PolyUOp *matrix = poly_uop_reshape(ctx, param, (int64_t[]){2, 4}, 2);
  PolyUOp *row = poly_uop_shrink(ctx, matrix, (int64_t[][2]){{1, 2}, {0, 4}}, 2);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_INTERP);
  PolyUOp *copy = poly_uop1(ctx, POLY_OP_COPY, POLY_FLOAT32, row, poly_arg_str("INTERP"));
  PolyUOp *args[] = {copy, out, row};
  PolyUOp *call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, args, 3, poly_arg_none());
  PolyUOp *linear = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, call, poly_arg_none());
#ifdef POLY_TESTING
  /* Exercise stage fallbacks when allocation fails without a deeper cause. */
  PolyTensor *input = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){8}, 1, POLY_DEVICE_INTERP);
  for (int i = 0; i < 2; i++) {
    ASSERT_INT_EQ(poly_jit_begin_capture(jit, &input, 1), 0);
    ASSERT_INT_EQ(poly_jit_record_linear(jit, linear, NULL, 0), 0);
    if (i == 0)
      poly_uop_test_substitute_fail_after(0);
    else
      poly_test_linear_scratch_fail_after(0);
    int rc = poly_jit_end_capture(jit, NULL, 0);
    poly_uop_test_substitute_fail_after(-1);
    poly_test_linear_scratch_fail_after(-1);
    ASSERT_INT_EQ(rc, -1);
    ASSERT_INT_EQ(poly_ctx_error_copy(ctx, &failure, sizeof(failure)), 1);
    ASSERT_STR_EQ(failure.phase, i == 0 ? "jit.lower" : "jit.execute");
    ASSERT_TRUE(strcmp(failure.message, empty.message) != 0);
  }
  poly_tensor_release(input);
#endif
  ASSERT_INT_EQ(poly_jit_begin_capture(jit, NULL, 0), 0);
  ASSERT_INT_EQ(poly_jit_record_linear(jit, linear, NULL, 0), 0);
  ASSERT_INT_EQ(poly_jit_end_capture(jit, NULL, 0), -1);
  ASSERT_INT_EQ(poly_ctx_error_copy(ctx, &failure, sizeof(failure)), 1);
  bool cleared = !poly_jit_is_captured(jit) && !poly_jit_is_capturing(jit);
  poly_jit_free(jit);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(cleared);
  ASSERT_STR_EQ(failure.operation, "poly_jit_end_capture");
  ASSERT_STR_EQ(failure.code, "LINEAR_ARGUMENT_FAILED");
  ASSERT_STR_EQ(failure.phase, "execute.resolve");
  ASSERT_STR_EQ(failure.node_op, "SHRINK");
  ASSERT_TRUE(strstr(failure.message, "call 0 argument 1 (SHRINK)"));
  PASS();
}

TEST(schedule_runtime, jit_capture_records_linear_before_memory_plan) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyJit *jit = poly_jit_new(ctx);
  ASSERT_NOT_NULL(jit);
  ASSERT_INT_EQ(poly_jit_begin_capture(jit, NULL, 0), 0);

  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 256, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 256, POLY_DEVICE_CPU);
  PolyUOp *value = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *realized = NULL;
  PolyVarBinding *vars = NULL;
  int n_vars = 0;
  PolyUOp *returned = poly_linear_with_vars(ctx, &value, 1, &realized, &vars, &n_vars);
  ASSERT_NOT_NULL(returned);
  ASSERT_NOT_NULL(realized);

  /* Tinygrad records the resolved LINEAR and returns an empty LINEAR. */
  ASSERT_EQ(returned->op, POLY_OP_LINEAR);
  ASSERT_INT_EQ(returned->n_src, 0);
  ASSERT_INT_EQ(poly_jit_schedule_count(jit), 1);

  free(vars);
  poly_jit_cancel_capture(jit);
  poly_jit_free(jit);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, jit_held_buffers_match_runtime_and_live_tensors) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *materialized = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *live_buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *unheld = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  float data[4] = {0};
  ASSERT_INT_EQ(poly_buffer_write(ctx, materialized, data, sizeof(data)), 0);
  PolyTensor *live = poly_tensor_create_with_roots(
      ctx, live_buffer, live_buffer, POLY_TENSOR_VALUE, POLY_DEVICE_CPU
  );
  ASSERT_NOT_NULL(live);

  PolyUOp **held = NULL;
  int n_held = 0;
  ASSERT_INT_EQ(poly_jit_collect_held_bufs(ctx, &live, 1, &held, &n_held), 0);
  ASSERT_TRUE(contains_uop(held, n_held, materialized));
  ASSERT_TRUE(contains_uop(held, n_held, live_buffer));
  ASSERT_FALSE(contains_uop(held, n_held, unheld));

  free(held);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(schedule_runtime, create_graph_call_deduplicates_params) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *b0 = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CUDA);
  PolyUOp *b1 = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CUDA);
  PolyUOp *p0 = poly_uop_param(ctx, 0, b0);
  PolyUOp *p1 = poly_uop_param(ctx, 1, b1);
  PolyUOp *program = poly_uop0(ctx, POLY_OP_PROGRAM, POLY_VOID, poly_arg_none());
  PolyUOp *call0_src[] = {program, p0, p1};
  PolyUOp *call1_src[] = {program, p1, p0};
  PolyUOp *calls[] = {
      poly_uop(ctx, POLY_OP_CALL, POLY_VOID, call0_src, 3, poly_arg_none()),
      poly_uop(ctx, POLY_OP_CALL, POLY_VOID, call1_src, 3, poly_arg_none()),
  };
  PolyUOp *graph = poly_create_graph_call(ctx, calls, 2);
  ASSERT_NOT_NULL(graph);
  ASSERT_EQ(graph->op, POLY_OP_CALL);
  ASSERT_INT_EQ(graph->n_src, 3);
  ASSERT_EQ(graph->src[0]->op, POLY_OP_CUSTOM_FUNCTION);
  ASSERT_STR_EQ(graph->src[0]->arg.str, "graph");
  ASSERT_EQ(graph->src[0]->src[0]->op, POLY_OP_LINEAR);
  ASSERT_INT_EQ(graph->src[0]->src[0]->n_src, 2);
  ASSERT_PTR_EQ(graph->src[1], p0);
  ASSERT_PTR_EQ(graph->src[2], p1);

  poly_ctx_destroy(ctx);
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST(schedule_runtime, retained_graph_rejects_checked_arithmetic_before_storage) {
  PolyCtx *ctx = poly_ctx_new();
  int32_t numerator = 7, denominator = 2, got = 0;
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_INT32, 1, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_INT32, 1, POLY_DEVICE_CPU);
  PolyUOp *out = poly_test_buffer_on_device(ctx, POLY_INT32, 1, POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_uop_retain(ctx, a), 0);
  ASSERT_INT_EQ(poly_uop_retain(ctx, b), 0);
  bool ok = poly_buffer_write(ctx, a, &numerator, sizeof(numerator)) == 0 &&
            poly_buffer_write(ctx, b, &denominator, sizeof(denominator)) == 0;
  PolyUOp *value = poly_uop_alu2(ctx, POLY_OP_CDIV, a, b);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, value));
  PolyUOp *linear = poly_compile_linear(ctx, poly_test_create_linear(ctx, sink), -1);
  ok &= linear && linear->n_src == 1 &&
        poly_program_checks_arithmetic(ctx, linear->src[0]->src[0]) && !poly_buffer_get(ctx, out);
  PolyUOp *graph = linear ? runtime_test_graph(ctx, linear) : NULL;
  /* CPU storage makes this retained CUDA-graph boundary probe safe on hosts
   * without CUDA. Previously it allocated the output before rejecting its
   * device. Checked graphs must fail before touching any bound storage. */
  for (int replay = 0; ok && replay < 2; replay++) {
    int rc = graph ? poly_run_linear(ctx, graph, NULL, 0, NULL, 0, true, true, false) : 0;
    bool allocated = poly_buffer_get(ctx, out) != NULL;
    ok = rc == -1 && !allocated && ctx->execution_write_epoch == 0;
    if (!ok)
      fprintf(
          stderr, "checked graph replay %d: rc=%d allocated=%d writes=%llu\n", replay, rc,
          allocated, (unsigned long long)ctx->execution_write_epoch
      );
  }
  if (ok)
    ok = poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, true, false) == 0 &&
         poly_buffer_read(ctx, out, &got, sizeof(got)) == 0 && got == 3;
  poly_uop_release(ctx, a);
  poly_uop_release(ctx, b);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}
#endif

TEST(schedule_runtime, multi_kernel_independent_values_execute_linear) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  float a_data[4] = {1, 2, 3, 4};
  float b_data[4] = {10, 20, 30, 40};
  float got_add[4] = {0}, got_mul[4] = {0};
  PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *b = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_uop_retain(ctx, a), 0);
  ASSERT_INT_EQ(poly_uop_retain(ctx, b), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, a, a_data, sizeof(a_data)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, b, b_data, sizeof(b_data)), 0);
  PolyUOp *values[] = {
      poly_uop_alu2(ctx, POLY_OP_ADD, a, b),
      poly_uop_alu2(ctx, POLY_OP_MUL, a, b),
  };
  PolyUOp *realized[2] = {0};
  PolyVarBinding *vars = NULL;
  int n_vars = 0;
  PolyUOp *linear = poly_linear_with_vars(ctx, values, 2, realized, &vars, &n_vars);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(linear->n_src, 2);
  ASSERT_INT_EQ(poly_run_linear(ctx, linear, vars, n_vars, NULL, 0, true, false, false), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, realized[0], got_add, sizeof(got_add)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, realized[1], got_mul, sizeof(got_mul)), 0);
  for (int i = 0; i < 4; i++) {
    ASSERT_FLOAT_EQ(got_add[i], a_data[i] + b_data[i], 1e-6f);
    ASSERT_FLOAT_EQ(got_mul[i], a_data[i] * b_data[i], 1e-6f);
  }

  free(vars);
  poly_uop_release(ctx, a);
  poly_uop_release(ctx, b);
  poly_ctx_destroy(ctx);
  PASS();
}
