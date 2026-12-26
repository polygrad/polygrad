/*
 * test_ir.c -- Tests for poly_ir binary export/import
 */

#include "test_harness.h"
#include "../src/ir.h"
#include "../src/bigint.h"
#include "../src/ctx.h"
#include "../src/frontend.h"
#include "../src/device.h"
#include "../src/engine/schedule.h"
#include <string.h>
#include <stdlib.h>
#include <limits.h>

extern void poly_test_ir_topo_fail_after(int count);
extern void poly_test_ir_import_fail_after(int count);

TEST(ir, rejects_fuzz_option_counts) {
  const char *paths[] = {
      "test/fixtures/import_fuzz/ir-applied-count.bin",
      "test/fixtures/import_fuzz/ir-to-apply-count.bin"};
  for (int i = 0; i < 2; i++) {
    FILE *file = fopen(paths[i], "rb");
    ASSERT_NOT_NULL(file);
    uint8_t bytes[1024];
    size_t size = fread(bytes, 1, sizeof(bytes), file);
    bool complete = !ferror(file) && feof(file);
    fclose(file);
    ASSERT_TRUE(complete && size > 0);
    PolyCtx *ctx = poly_ctx_new();
    PolyIrSpec spec = {0};
    ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, (int)size, &spec), -1);
    ASSERT_TRUE(spec.import_roots == NULL);
    ASSERT_INT_EQ(ctx->n_tensors, 0);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(ir, kernel_option_lists_bound_counts_and_release_partial_tuples) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t tuple[] = {2, 4, 8};
  PolyOpt opts[] = {
      {.op = POLY_OPT_TC,
       .has_axis = true,
       .axis = 0,
       .arg_kind = POLY_OPT_ARG_INT_TUPLE,
       .arg_tuple = tuple,
       .n_arg_tuple = 3},
      {.op = POLY_OPT_NOLOCALS, .arg_kind = POLY_OPT_ARG_NONE}};
  PolyKernelInfo info = {
      .name = "option_lists",
      .applied_opts = opts,
      .n_applied_opts = 2,
      .has_opts_to_apply = true,
      .opts_to_apply = opts,
      .n_opts_to_apply = 2};
  PolyUOp *sink = poly_uop0(ctx, POLY_OP_SINK, POLY_VOID, poly_arg_kernel_info(&info));
  PolyIrEntrypoint entry = {.name = "forward", .sink = sink};
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = &entry, .n_entrypoints = 1};
  int size = 0;
  uint8_t *bytes = poly_ir_export(&spec, &size);
  ASSERT_NOT_NULL(bytes);
  PolyIrSpec imported = {0};
  ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, size, &imported), 0);
  const PolyKernelInfo *copy = imported.entrypoints[0].sink->arg.kernel_info;
  ASSERT_INT_EQ(copy->n_applied_opts, 2);
  ASSERT_INT_EQ(copy->n_opts_to_apply, 2);
  ASSERT_INT_EQ(copy->applied_opts[0].arg_tuple[2], 8);
  ASSERT_INT_EQ(copy->opts_to_apply[0].arg_tuple[2], 8);
  poly_ir_spec_free(&imported);
  /* Every truncation includes failures both before and after a tuple has
   * been parsed. Sanitizers verify ownership on these failure paths. */
  for (int n = 0; n < size; n++) {
    PolyIrSpec bad = {0};
    ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, n, &bad), -1);
  }
  /* Locate the two encoder-produced option prefixes, then mutate only their
   * preceding count fields. No separate copy of the full PGIR schema. */
  const uint8_t prefix[] = {POLY_OPT_TC, 1, 0, 0, 0, 0, POLY_OPT_ARG_INT_TUPLE, 3, 0};
  int lists = 0;
  for (int pos = 4; pos + (int)sizeof(prefix) <= size; pos++) {
    if (memcmp(bytes + pos, prefix, sizeof(prefix))) continue;
    uint8_t saved[4];
    memcpy(saved, bytes + pos - 4, 4);
    memset(bytes + pos - 4, 0xff, 4);
    bytes[pos - 1] = 0x7f;
    PolyIrSpec bad = {0};
    ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, size, &bad), -1);
    memcpy(bytes + pos - 4, saved, 4);
    lists++;
  }
  ASSERT_INT_EQ(lists, 2);
  free(bytes);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ir, reads_unmodified_main_pgir19_artifact) {
  /* Exported by main@0664ccebee4577d2c2b1b887de6936b13ae6ec3c, not a
   * current-format artifact with its version byte changed. */
  FILE *file = fopen("test/fixtures/pgir19-main.bin", "rb");
  ASSERT_NOT_NULL(file);
  uint8_t bytes[202];
  size_t count = fread(bytes, 1, sizeof(bytes), file);
  int extra = fgetc(file);
  fclose(file);
  ASSERT_EQ(count, sizeof(bytes));
  ASSERT_EQ(extra, EOF);
  ASSERT_EQ(bytes[4], 19);
  PolyIrSpec imported = {0};
  ASSERT_EQ(poly_ir_import(bytes, (int)sizeof(bytes), &imported), 0);
  ASSERT_EQ(imported.n_entrypoints, 1);
  ASSERT_EQ(imported.n_controls, 0);
  ASSERT_STR_EQ(imported.entrypoints[0].name, "legacy");
  PolyUOp *value = imported.entrypoints[0].sink->src[0];
  ASSERT_EQ(value->op, POLY_OP_ADD);
  PolyCtx *ctx = imported.ctx;
  poly_ir_spec_free(&imported);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ir, partial_entrypoint_cleanup_after_allocation_failure) {
  PolyIrSpec spec = {0};
  spec.entrypoints = calloc(1, sizeof(*spec.entrypoints));
  ASSERT_NOT_NULL(spec.entrypoints);
  spec.n_entrypoints = 1;
  /* Parser records counts before allocating name arrays. An allocation failure
   * reaches the same spec/entrypoint cleanup with a NULL array and live count. */
  spec.entrypoints[0].n_inputs = 2;
  spec.entrypoints[0].n_outputs = 1;
  poly_ir_spec_free(&spec);
  ASSERT_TRUE(spec.entrypoints == NULL);
  PASS();
}

TEST(ir, import_into_freshens_storage_and_retains_aliases) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *logical = poly_uop_new_logical_buffer(ctx, POLY_FLOAT32, 4);
  PolyUOp *physical = poly_uop_new_buffer(
      ctx, poly_device_uop(ctx, POLY_DEVICE_CPU), 4, POLY_FLOAT32, poly_ctx_next_unique_id(ctx)
  );
  ASSERT_NOT_NULL(physical);
  physical = poly_uop_tagged(
      ctx, physical->op, physical->dtype, physical->src, physical->n_src, physical->arg, 17
  );
  PolyUOp *constant = poly_uop_const_int(ctx, 7);
  PolyUOp *variable = poly_uop_variable(
      ctx, "import_extent", poly_arg_int(1), poly_arg_int(32), POLY_WEAKINT, 1, false
  );
  PolyUOp *argument = poly_uop_param(ctx, 17, logical);
  PolyUOp *tagged_constant = poly_uop_tagged(
      ctx, constant->op, constant->dtype, constant->src, constant->n_src, constant->arg, 17
  );
  /* Deliberately reuse a BUFFER tag's number for unrelated semantic metadata.
   * Relocation must classify by owner/op, not blindly rewrite integer fields. */
  PolyUOp *src[] = {logical, logical, physical, constant, variable, argument, tagged_constant};
  PolyUOp *sink = poly_uop_sink_n(ctx, src, 7);
  ASSERT_INT_EQ(poly_uop_retain(ctx, sink), 0);
  const char *inputs[] = {"x"}, *outputs[] = {"y"};
  PolyIrEntrypoint ep = {
      .name = "forward",
      .sink = sink,
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1};
  PolyIrBufEntry bindings[] = {
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = logical, .shape = {4}, .ndim = 1},
      {.name = "y", .role = POLY_IR_ROLE_OUTPUT, .buffer = physical, .shape = {4}, .ndim = 1},
  };
  PolyIrSpec spec = {
      .ctx = ctx, .bufs = bindings, .n_bufs = 2, .entrypoints = &ep, .n_entrypoints = 1};
  int len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &len);
  ASSERT_NOT_NULL(bytes);
  PolyIrSpec a = {0}, b = {0};
  ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, len, &a), 0);
  ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, len, &b), 0);
  PolyUOp *sa = a.entrypoints[0].sink, *sb = b.entrypoints[0].sink;
  ASSERT_TRUE(sa != sink && sa != sb);
  ASSERT_PTR_EQ(sa->src[0], sa->src[1]);
  ASSERT_TRUE(sa->src[0] != logical && sa->src[0] != sb->src[0]);
  ASSERT_TRUE(sa->src[2] != physical && sa->src[2] != sb->src[2]);
  ASSERT_TRUE(sa->src[2]->arg.param->slot != physical->arg.param->slot);
  ASSERT_TRUE(sa->src[2]->arg.param->slot != sb->src[2]->arg.param->slot);
  ASSERT_TRUE(sa->src[2]->tag != sb->src[2]->tag);
  ASSERT_PTR_EQ(sa->src[3], constant);
  /* Symbolic BUFFER slots are sentinels, not storage allocation identities. */
  ASSERT_INT_EQ(sa->src[4]->arg.param->slot, -1);
  ASSERT_INT_EQ(sb->src[4]->arg.param->slot, -1);
  ASSERT_PTR_EQ(sa->src[4], variable);
  ASSERT_INT_EQ(sa->src[5]->arg.param->slot, 17);
  ASSERT_INT_EQ(sb->src[5]->arg.param->slot, 17);
  ASSERT_INT_EQ(sa->src[6]->tag, 17);
  ASSERT_PTR_EQ(sa->src[6], tagged_constant);
  /* A second generation cannot collapse independent imports, even if its
   * source artifact was itself relocated in this same populated context. */
  int roundtrip_len = 0;
  uint8_t *roundtrip = poly_ir_export(&a, &roundtrip_len);
  ASSERT_NOT_NULL(roundtrip);
  ASSERT_INT_EQ(roundtrip_len, len);
  ASSERT_INT_EQ(memcmp(roundtrip, bytes, (size_t)len), 0);
  PolyIrSpec c = {0};
  ASSERT_INT_EQ(poly_ir_import_into(ctx, roundtrip, roundtrip_len, &c), 0);
  PolyUOp *sc = c.entrypoints[0].sink;
  ASSERT_PTR_EQ(sc->src[0], sc->src[1]);
  ASSERT_TRUE(sc->src[0] != sa->src[0] && sc->src[0] != sb->src[0]);
  ASSERT_TRUE(sc->src[2] != sa->src[2] && sc->src[2] != sb->src[2]);
  ASSERT_PTR_EQ(sc->src[4], variable);
  ASSERT_INT_EQ(sc->src[5]->arg.param->slot, 17);
  ASSERT_PTR_EQ(sc->src[6], tagged_constant);
  poly_ir_spec_free(&c);
  free(roundtrip);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(sa->src[0]->src[0]->op, POLY_OP_UNIQUE);
  poly_ir_spec_free(&a);
  poly_ir_spec_free(&b);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  /* Every truncation releases parser ownership; pre-existing roots survive. */
  int baseline = (int)poly_map_len(ctx->cse);
  for (int n = 0; n < len; n++) {
    PolyIrSpec bad = {0};
    ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, n, &bad), -1);
    ASSERT_TRUE(bad.import_roots == NULL);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_INT_EQ(poly_map_len(ctx->cse), baseline);
  }
  ASSERT_PTR_EQ(sink->src[0], logical);
  /* Owning parse arrays fail before publication without losing existing roots. */
  for (int n = 0; n < 7; n++) {
    PolyIrSpec bad = {0};
    poly_test_ir_import_fail_after(n);
    ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, len, &bad), -1);
    poly_test_ir_import_fail_after(-1);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_INT_EQ(poly_map_len(ctx->cse), baseline);
  }
  ctx->execution_depth++;
  PolyIrSpec busy = {0};
  ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, len, &busy), -1);
  ctx->execution_depth--;
  ASSERT_INT_EQ(poly_map_len(ctx->cse), baseline);
  int64_t saved_unique = ctx->next_unique_id;
  ctx->next_unique_id = INT64_MAX;
  PolyIrSpec exhausted = {0};
  ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, len, &exhausted), -1);
  ASSERT_INT_EQ(ctx->next_unique_id, INT64_MAX);
  ctx->next_unique_id = saved_unique;
  free(bytes);
  poly_uop_release(ctx, sink);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ir, import_metadata_allocation_failures_preserve_owner) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *live = poly_uop_const_int(ctx, 19);
  ASSERT_INT_EQ(poly_uop_retain(ctx, live), 0);
  for (int kind = 0; kind < 2; kind++) {
    PolyArg arg =
        kind ? poly_arg_int_tuple((int64_t[]){2, 4}, 2)
             : (PolyArg
               ){.kind = POLY_ARG_RANGE, .range = {7, POLY_AXIS_REDUCE, (int64_t[]){2, 4}, 2}};
    PolyUOp *value = poly_uop1(ctx, POLY_OP_NOOP, POLY_VOID, live, arg);
    PolyUOp *sink = poly_uop_sink_n(ctx, &value, 1);
    PolyIrEntrypoint ep = {.name = "metadata", .sink = sink};
    PolyIrSpec spec = {.ctx = ctx, .entrypoints = &ep, .n_entrypoints = 1};
    int len = 0;
    uint8_t *bytes = poly_ir_export(&spec, &len);
    ASSERT_NOT_NULL(bytes);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    size_t baseline = poly_map_len(ctx->cse);
    int failures = 0, successes = 0;
    /* Sweep beyond all parser-table and temporary-vector allocations. A
     * failed import must unwind its roots without destroying the caller. */
    for (int n = 0; n < 16; n++) {
      PolyIrSpec imported = {0};
      poly_test_ir_import_fail_after(n);
      int rc = poly_ir_import_into(ctx, bytes, len, &imported);
      poly_test_ir_import_fail_after(-1);
      if (rc == 0) {
        successes++;
        PolyUOp *restored = imported.entrypoints[0].sink->src[0];
        ASSERT_INT_EQ(restored->arg.kind, arg.kind);
        ASSERT_INT_EQ(kind ? restored->arg.int_tuple.vals[1] : restored->arg.range.extra[1], 4);
        poly_ir_spec_free(&imported);
      } else {
        failures++;
        ASSERT_TRUE(imported.import_roots == NULL);
      }
      ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
      ASSERT_INT_EQ(poly_map_len(ctx->cse), baseline);
      ASSERT_PTR_EQ(poly_uop_const_int(ctx, 19), live);
    }
    ASSERT_TRUE(failures >= 5 && successes > 0);
    for (int n = 0; n < len; n++) {
      PolyIrSpec truncated = {0};
      ASSERT_INT_EQ(poly_ir_import_into(ctx, bytes, n, &truncated), -1);
      ASSERT_TRUE(truncated.import_roots == NULL);
      ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
      ASSERT_INT_EQ(poly_map_len(ctx->cse), baseline);
    }
    free(bytes);
  }
  poly_uop_release(ctx, live);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ir, export_rejects_failed_shared_root_traversal) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_const_int(ctx, 3));
  PolyIrEntrypoint eps[] = {{.name = "first", .sink = sink}, {.name = "second", .sink = sink}};
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = eps, .n_entrypoints = 2};
  int len = -1;
  poly_test_ir_topo_fail_after(1);
  uint8_t *bytes = poly_ir_export(&spec, &len);
  poly_test_ir_topo_fail_after(-1);
  bool rejected = bytes == NULL && len == 0;
  free(bytes);
  int retry_len = 0;
  bytes = poly_ir_export(&spec, &retry_len);
  bool retried = bytes && retry_len > 0;
  free(bytes);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  ASSERT_TRUE(retried);
  PASS();
}

TEST(ir, truncated_tensor_core_axes_release_partial_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t axes[][2] = {{7, 11}};
  int dims[] = {8, 8, 8};
  PolyArg arg = poly_arg_tensor_core(dims, POLY_FLOAT16, "CUDA", 32, NULL, NULL, false);
  arg.tensor_core.has_upcast_axes = true;
  for (int d = 0; d < 3; d++) {
    arg.tensor_core.upcast_axes[d] = axes;
    arg.tensor_core.n_upcast_axes[d] = 1;
  }
  PolyUOp *value = poly_uop0(ctx, POLY_OP_WMMA, POLY_FLOAT32, arg);
  PolyIrEntrypoint ep = {.name = "forward", .sink = poly_uop_sink1(ctx, value)};
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = &ep, .n_entrypoints = 1};
  int len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &len);
  ASSERT_NOT_NULL(bytes);
  uint8_t pattern[16] = {7, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0};
  int cut = -1;
  for (int i = 32; i + 18 < len; i++)
    if (!memcmp(bytes + i, pattern, 16)) {
      cut = i + 18;
      break;
    }
  ASSERT_TRUE(cut > 0);
  PolyIrSpec imported = {0};
  int rc = poly_ir_import(bytes, cut, &imported);
  if (rc == 0) {
    poly_ir_spec_free(&imported);
    poly_ctx_destroy(imported.ctx);
  }
  free(bytes);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rc != 0);
  PASS();
}

TEST(ir, ffi_buffer_uses_current_tinygrad_storage_topology) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_X86);

  PolyUOp *buffer = poly_uop_buffer_f32(ctx, 4);
  ASSERT_NOT_NULL(buffer);
  ASSERT_EQ(buffer->op, POLY_OP_BUFFER);
  ASSERT_INT_EQ(buffer->n_src, 1);
  ASSERT_EQ(buffer->src[0]->op, POLY_OP_CONST);
  ASSERT_INT_EQ(buffer->src[0]->arg.i, 4);
  ASSERT_EQ(buffer->arg.kind, POLY_ARG_PARAM);
  ASSERT_NOT_NULL(buffer->arg.param);
  ASSERT_EQ(buffer->arg.param->addrspace, POLY_ADDR_GLOBAL);
  ASSERT_STR_EQ(buffer->arg.param->device, "X86");

  poly_ctx_destroy(ctx);
  PASS();
}

/* Round-trip: simple add graph */

TEST(ir, round_trip_add) {
  PolyCtx *ctx = poly_ctx_new();

  /* Build: out = a + b */
  PolyUOp *a = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *b = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *store = poly_uop_store_val(ctx, out_buf, sum);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  int64_t shape4[] = {4};
  PolyIrBufEntry bufs[] = {
      {.name = "a", .role = POLY_IR_ROLE_INPUT, .buffer = a, .shape = {4}, .ndim = 1},
      {.name = "b", .role = POLY_IR_ROLE_INPUT, .buffer = b, .shape = {4}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out_buf, .shape = {4}, .ndim = 1},
  };
  (void)shape4;

  PolyIrEntrypoint eps[] = {
      {.name = "forward", .sink = sink},
  };

  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);
  ASSERT_TRUE(out_len > 32);

  /* Import */
  PolyIrSpec imported;
  int ret = poly_ir_import(bytes, out_len, &imported);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_NOT_NULL(imported.ctx);
  ASSERT_INT_EQ(imported.n_bufs, 3);
  ASSERT_INT_EQ(imported.n_entrypoints, 1);

  /* Check buffer names */
  ASSERT_STR_EQ(imported.bufs[0].name, "a");
  ASSERT_INT_EQ(imported.bufs[0].role, POLY_IR_ROLE_INPUT);
  ASSERT_INT_EQ(imported.bufs[0].ndim, 1);
  ASSERT_INT_EQ(imported.bufs[0].shape[0], 4);

  ASSERT_STR_EQ(imported.bufs[1].name, "b");
  ASSERT_STR_EQ(imported.bufs[2].name, "output");

  ASSERT_STR_EQ(imported.entrypoints[0].name, "forward");
  ASSERT_NOT_NULL(imported.entrypoints[0].sink);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, export_rewinds_scratch_root_toposorts) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *a = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *b = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out_buf, sum));

  PolyIrBufEntry bufs[] = {
      {.name = "a", .role = POLY_IR_ROLE_INPUT, .buffer = a, .shape = {4}, .ndim = 1},
      {.name = "b", .role = POLY_IR_ROLE_INPUT, .buffer = b, .shape = {4}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out_buf, .shape = {4}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  size_t scratch_before = poly_arena_used(ctx->scratch);
  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);
  ASSERT_TRUE(out_len > 0);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);

  free(bytes);
  poly_ctx_destroy(ctx);
  PASS();
}

/* Round-trip: graph with CONST args */

TEST(ir, round_trip_const) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *a = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *two = poly_uop_const_float(ctx, 2.0);
  PolyUOp *scaled = poly_uop_alu2(ctx, POLY_OP_MUL, a, two);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *store = poly_uop_store_val(ctx, out, scaled);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  PolyIrBufEntry bufs[] = {
      {.name = "input", .role = POLY_IR_ROLE_INPUT, .buffer = a, .shape = {4}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out, .shape = {4}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 2,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  int ret = poly_ir_import(bytes, out_len, &imported);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_INT_EQ(imported.n_bufs, 2);
  ASSERT_STR_EQ(imported.bufs[0].name, "input");
  ASSERT_STR_EQ(imported.bufs[1].name, "output");

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_current_weak_dtype_and_cast_arg) {
  /* PGIR carries Tinygrad 2026-08-22/a9069c177a9d weak scalar values and the exact DType
   * argument of CAST/BITCAST. The latter is redundant with the node dtype in
   * C storage but is part of UOp identity (uop/ops.py:169-178). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *weak = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(1.5));
  PolyUOp *cast = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, weak, poly_arg_none());
  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, cast));
  ASSERT_NOT_NULL(weak);
  ASSERT_NOT_NULL(cast);
  ASSERT_NOT_NULL(out);
  ASSERT_NOT_NULL(sink);

  PolyIrBufEntry bufs[] = {
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out, .shape = {1}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 1,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);
  ASSERT_TRUE(out_len > 32);
  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *imported_weak = NULL, *imported_cast = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_CONST && poly_dtype_eq(topo[i]->dtype, POLY_WEAKFLOAT))
      imported_weak = topo[i];
    if (topo[i]->op == POLY_OP_CAST) imported_cast = topo[i];
  }
  ASSERT_NOT_NULL(imported_weak);
  ASSERT_NOT_NULL(imported_cast);
  ASSERT_INT_EQ(imported_cast->arg.kind, POLY_ARG_DTYPE);
  ASSERT_TRUE(poly_dtype_eq(imported_cast->arg.dtype, POLY_FLOAT32));
  poly_uop_toposort_free(topo);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_current_fp8_dtype) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_FP8E4M3, poly_arg_float(0.1015625));
  PolyUOp *sink = poly_uop_sink1(ctx, value);
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = NULL,
      .n_bufs = 0,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int nbytes = 0;
  uint8_t *bytes = poly_ir_export(&spec, &nbytes);
  ASSERT_NOT_NULL(bytes);
  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, nbytes, &imported), 0);
  ASSERT_TRUE(poly_dtype_eq(imported.entrypoints[0].sink->src[0]->dtype, POLY_FP8E4M3));
  ASSERT_FLOAT_EQ(imported.entrypoints[0].sink->src[0]->arg.f, 0.1015625, 0.0);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_exact_bigint_arg_current_format) {
  /* Pinned tinygrad UOp args retain positive uint64 values above INT64_MAX.
   * The current Polygrad IR format must preserve the same exact identity, not
   * a signed surrogate. */
  PolyCtx *ctx = poly_ctx_new();
  PolyInt value = {0};
  ASSERT_TRUE(poly_int_from_decimal(&value, "18446744073709550593"));
  PolyUOp *constant = poly_uop0(ctx, POLY_OP_CONST, POLY_UINT64, poly_int_as_arg(&value));
  poly_int_free(&value);
  ASSERT_NOT_NULL(constant);

  PolyUOp *out = poly_test_buffer(ctx, POLY_UINT64, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out, constant));
  PolyIrBufEntry bufs[] = {
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out, .shape = {1}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 1,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);
  ASSERT_TRUE(out_len > 32);
  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *imported_big = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_CONST && topo[i]->arg.kind == POLY_ARG_BIGINT)
      imported_big = topo[i];
  ASSERT_NOT_NULL(imported_big);
  char *decimal = poly_arg_integer_to_decimal(imported_big->arg);
  ASSERT_STR_EQ(decimal, "18446744073709550593");
  free(decimal);
  poly_uop_toposort_free(topo);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, allocation_identity_and_binding_survive_roundtrip) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_uop_alloc(ctx, poly_device_uop(ctx, POLY_DEVICE_CPU), 4, POLY_FLOAT32, 99);
  ASSERT_NOT_NULL(buf);
  PolyIrEntrypoint ep = {.name = "forward", .sink = poly_uop_sink1(ctx, buf)};
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = &ep, .n_entrypoints = 1}, imported = {0};
  int len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &len);
  ASSERT_NOT_NULL(bytes);
  ASSERT_INT_EQ(poly_ir_import(bytes, len, &imported), 0);
  PolyUOp *other = imported.entrypoints[0].sink->src[0];
  ASSERT_INT_EQ(other->op, POLY_OP_ALLOC);
  ASSERT_TRUE(other->arg.param->bind_on_realize);
  ASSERT_TRUE(other->arg.param->slot != 99);
  PolyCtx *loaded_ctx = imported.ctx;
  poly_ir_spec_free(&imported);
  poly_ctx_destroy(loaded_ctx);
  free(bytes);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ir, symbolic_parameter_bindings_keep_distinct_values) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "n", poly_arg_int(-2), poly_arg_int(8), POLY_WEAKINT, 2, false);
  PolyUOp *values[] = {n, poly_uop_bind(ctx, n, 0), poly_uop_bind(ctx, n, -2)};
  ASSERT_NOT_NULL(values[1]);
  ASSERT_NOT_NULL(values[2]);
  ASSERT_TRUE(poly_uop_bind(ctx, n, 3) == NULL);
  PolyIrEntrypoint ep = {.name = "forward", .sink = poly_uop_sink_n(ctx, values, 3)};
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = &ep, .n_entrypoints = 1}, imported;
  int len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &len);
  ASSERT_NOT_NULL(bytes);
  ASSERT_INT_EQ(poly_ir_import(bytes, len, &imported), 0);
  PolyUOp *s = imported.entrypoints[0].sink;
  ASSERT_INT_EQ(s->n_src, 3);
  for (int i = 0; i < 3; i++) {
    ASSERT_INT_EQ(s->src[i]->op, POLY_OP_PARAM);
    ASSERT_PTR_EQ(poly_uop_unbind_var(s->src[i]), s->src[0]);
    ASSERT_TRUE(poly_arg_eq(s->src[i]->arg, values[i]->arg));
  }
  ASSERT_FALSE(poly_uop_is_bound_var(s->src[0]));
  ASSERT_TRUE(s->src[1] != s->src[2]);
  int64_t out;
  ASSERT_INT_EQ(poly_uop_bind_value(s->src[1], &out), 0);
  ASSERT_INT_EQ(out, 0);
  ASSERT_INT_EQ(poly_uop_bind_value(s->src[2], &out), 0);
  ASSERT_INT_EQ(out, -2);
  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  free(bytes);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ir, typed_param_bounds_roundtrip) {
  uint32_t limbs[] = {UINT32_MAX, UINT32_MAX};
  uint32_t lower_limbs[] = {0, 0x80000000};
  PolyArg lows[] = {
      poly_arg_float(.25), poly_arg_float(-INFINITY), poly_arg_bigint(1, lower_limbs, 2),
      poly_arg_bool(false)};
  PolyArg highs[] = {
      poly_arg_float(.75), poly_arg_float(INFINITY), poly_arg_bigint(1, limbs, 2),
      poly_arg_bool(true)};
  PolyDType types[] = {POLY_FLOAT32, POLY_FLOAT32, POLY_UINT64, POLY_BOOL};
  for (int mode = 0; mode < 2; mode++)
    for (int k = 0; k < 4; k++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *param = poly_uop_variable(ctx, "typed_bound", lows[k], highs[k], types[k], 4, true);
      PolyParamArg metadata = *param->arg.param;
      metadata.volatile_ = k % 2 != 0;
      param = poly_uop(
          ctx, param->op, param->dtype, param->src, param->n_src, poly_arg_param(&metadata)
      );
      PolyIrEntrypoint eps[] = {{.name = "forward", .sink = poly_uop_sink1(ctx, param)}};
      if (mode)
        eps[0].sink = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, eps[0].sink, poly_arg_none());
      PolyIrSpec spec = {
          .ctx = ctx,
          .bufs = NULL,
          .n_bufs = 0,
          .entrypoints = eps,
          .n_entrypoints = 1,
          .modules = NULL,
          .n_modules = 0};
      int len = 0;
      uint8_t *bytes = mode ? poly_program_graph_export(&spec, &len) : poly_ir_export(&spec, &len);
      ASSERT_NOT_NULL(bytes);
      PolyIrSpec imported;
      ASSERT_INT_EQ(
          mode ? poly_program_graph_import(bytes, len, &imported)
               : poly_ir_import(bytes, len, &imported),
          0
      );
      int count = 0, seen = 0;
      PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &count);
      for (int i = 0; i < count; i++)
        if (topo[i]->op == POLY_OP_PARAM) {
          const PolyParamArg *arg = topo[i]->arg.param;
          ASSERT_TRUE(poly_arg_eq(arg->min_val, param->arg.param->min_val));
          ASSERT_TRUE(poly_arg_eq(arg->max_val, param->arg.param->max_val));
          ASSERT_TRUE(arg->has_multiple_of);
          ASSERT_INT_EQ(arg->multiple_of, 4);
          ASSERT_TRUE(poly_arg_eq(topo[i]->arg, param->arg));
          seen++;
        }
      ASSERT_INT_EQ(seen, 1);
      poly_ir_spec_free(&imported);
      poly_ctx_destroy(imported.ctx);
      /* Reject the old wire version rather than reading scalar tags as i64. */
      uint8_t version = bytes[4];
      bytes[4]--;
      PolyIrSpec invalid;
      ASSERT_TRUE(
          (mode ? poly_program_graph_import(bytes, len, &invalid)
                : poly_ir_import(bytes, len, &invalid)) != 0
      );
      bytes[4] = version;
      if (k == 0) {
        uint64_t fraction_bits = UINT64_C(0x3fd0000000000000);
        uint8_t needle[9] = {POLY_ARG_FLOAT};
        for (int b = 0; b < 8; b++)
          needle[b + 1] = (uint8_t)(fraction_bits >> (8 * b));
        int offset = -1;
        for (int b = 0; b + 9 <= len; b++)
          if (!memcmp(bytes + b, needle, 9)) {
            offset = b;
            break;
          }
        ASSERT_TRUE(offset >= 0);
        bytes[offset] = POLY_ARG_STRING;
        ASSERT_TRUE(
            (mode ? poly_program_graph_import(bytes, len, &invalid)
                  : poly_ir_import(bytes, len, &invalid)) != 0
        );
        bytes[offset] = POLY_ARG_FLOAT;
        uint64_t nan_bits = UINT64_C(0x7ff8000000000000);
        for (int b = 0; b < 8; b++)
          bytes[offset + 1 + b] = (uint8_t)(nan_bits >> (8 * b));
        ASSERT_TRUE(
            (mode ? poly_program_graph_import(bytes, len, &invalid)
                  : poly_ir_import(bytes, len, &invalid)) != 0
        );
        memcpy(bytes + offset, needle, 9);
      }
      for (int cut = 0; cut < len; cut++) {
        PolyIrSpec truncated;
        ASSERT_TRUE(
            (mode ? poly_program_graph_import(bytes, cut, &truncated)
                  : poly_ir_import(bytes, cut, &truncated)) != 0
        );
      }
      free(bytes);
      poly_ctx_destroy(ctx);
    }
  PASS();
}

TEST(ir, round_trip_bufferize_opts_integer_identity) {
  const int64_t ids[] = {0, 7, INT64_C(1) << 40, -1};
  /* PGIR and the bound-program graph codec share argument encoding, not
   * artifact contracts. Exercise both readers, including every truncation. */
  for (int k = 0; k < 8; k++) {
    bool program = k >= 4;
    int64_t id = ids[k % 4];
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *input = poly_uop_buffer_f32(ctx, 8);
    PolyUOp *stage = poly_uop1(
        ctx, POLY_OP_STAGE, POLY_FLOAT32, input,
        poly_arg_bufferize_opts_int(id, POLY_ADDR_LOCAL, false)
    );
    PolyUOp *output = poly_uop_buffer_f32(ctx, 8);
    PolyIrBufEntry bufs[] = {
        {.name = "input", .role = POLY_IR_ROLE_INPUT, .buffer = input, .shape = {8}, .ndim = 1},
        {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {8}, .ndim = 1},
    };
    PolyIrEntrypoint eps[] = {
        {.name = "forward", .sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, stage))}};
    /* This is graph-codec coverage, not an executable PROGRAM fixture. */
    if (program)
      eps[0].sink = poly_uop1(ctx, POLY_OP_LINEAR, POLY_VOID, eps[0].sink, poly_arg_none());
    PolyIrSpec spec = {
        .ctx = ctx,
        .bufs = bufs,
        .n_bufs = 2,
        .entrypoints = eps,
        .n_entrypoints = 1,
        .modules = NULL,
        .n_modules = 0};
    int len = 0;
    uint8_t *bytes = program ? poly_program_graph_export(&spec, &len) : poly_ir_export(&spec, &len);
    ASSERT_NOT_NULL(bytes);
    PolyIrSpec imported;
    ASSERT_INT_EQ(
        program ? poly_program_graph_import(bytes, len, &imported)
                : poly_ir_import(bytes, len, &imported),
        0
    );
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &n_topo);
    int n_stage = 0;
    for (int i = 0; i < n_topo; i++) {
      if (topo[i]->op != POLY_OP_STAGE) continue;
      n_stage++;
      ASSERT_TRUE(topo[i]->arg.bufferize_opts.device_is_int);
      ASSERT_TRUE(topo[i]->arg.bufferize_opts.device_int == id);
      ASSERT_TRUE(poly_arg_eq(stage->arg, topo[i]->arg));
    }
    ASSERT_INT_EQ(n_stage, 1);
    poly_ir_spec_free(&imported);
    poly_ctx_destroy(imported.ctx);
    for (int cut = 0; cut < len; cut++) {
      PolyIrSpec rejected = {0};
      ASSERT_TRUE(
          (program ? poly_program_graph_import(bytes, cut, &rejected)
                   : poly_ir_import(bytes, cut, &rejected)) != 0
      );
    }
    /* Version is little-endian u32 after the four-byte magic. */
    bytes[4]--;
    PolyIrSpec rejected = {0};
    ASSERT_TRUE(
        (program ? poly_program_graph_import(bytes, len, &rejected)
                 : poly_ir_import(bytes, len, &rejected)) != 0
    );
    poly_ctx_destroy(ctx);
    free(bytes);
  }
  PASS();
}

TEST(ir, round_trip_bufferize_opts_arg) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *a = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *device = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *copy = poly_uop_copy_to_device(ctx, a, device);
  PolyUOp *bound = poly_uop_const_int(ctx, 8);
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *bsrc[] = {copy, range};
  PolyUOp *bufferize = poly_uop(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, bsrc, 2,
      poly_arg_bufferize_opts("CPU:1", POLY_ADDR_GLOBAL, false)
  );
  PolyUOp *out = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *store = poly_uop_store_val(ctx, out, bufferize);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  PolyIrBufEntry bufs[] = {
      {.name = "input", .role = POLY_IR_ROLE_INPUT, .buffer = a, .shape = {8}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out, .shape = {8}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 2,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  ASSERT_NOT_NULL(topo);
  bool found = false, found_copy = false;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_COPY) {
      ASSERT_INT_EQ(topo[i]->n_src, 1);
      ASSERT_EQ(topo[i]->arg.kind, POLY_ARG_STRING);
      ASSERT_STR_EQ(topo[i]->arg.str, "CPU:1");
      found_copy = true;
    }
    if (topo[i]->op != POLY_OP_STAGE) continue;
    ASSERT_INT_EQ(topo[i]->arg.kind, POLY_ARG_BUFFERIZE_OPTS);
    ASSERT_STR_EQ(poly_bufferize_arg_device(topo[i]->arg), "CPU:1");
    ASSERT_INT_EQ(poly_bufferize_arg_addrspace(topo[i]->arg), POLY_ADDR_GLOBAL);
    ASSERT_FALSE(poly_bufferize_arg_removable(topo[i]->arg));
    found = true;
  }
  ASSERT_TRUE(found);
  ASSERT_TRUE(found_copy);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_bufferize_opts_tuple_device) {
  /* Tinygrad 2026-08-22/a9069c177a9d BufferizeOpts.device preserves ordered device tuples
   * (tinygrad/schedule/indexing.py:38-43). PGIR must not collapse this to
   * unknown/AUTO metadata. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  const char *devices[] = {"CPU", "CPU:1"};
  PolyUOp *input = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *bound = poly_uop_const_int(ctx, 8);
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_range(0, POLY_AXIS_LOOP));
  PolyUOp *stage_src[] = {input, range};
  PolyUOp *stage = poly_uop(
      ctx, POLY_OP_STAGE, POLY_FLOAT32, stage_src, 2,
      poly_arg_bufferize_opts_tuple(devices, 2, POLY_ADDR_GLOBAL, false)
  );
  PolyUOp *output = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, stage));
  PolyIrBufEntry bufs[] = {
      {.name = "input", .role = POLY_IR_ROLE_INPUT, .buffer = input, .shape = {8}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {8}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 2,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);
  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *imported_stage = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_STAGE) imported_stage = topo[i];
  ASSERT_NOT_NULL(imported_stage);
  ASSERT_TRUE(poly_bufferize_arg_device_is_tuple(imported_stage->arg));
  ASSERT_INT_EQ(poly_bufferize_arg_n_devices(imported_stage->arg), 2);
  ASSERT_STR_EQ(poly_bufferize_arg_devices(imported_stage->arg)[0], "CPU");
  ASSERT_STR_EQ(poly_bufferize_arg_devices(imported_stage->arg)[1], "CPU:1");
  PolyUOp *imported_device = poly_uop_device_uop_cached(imported.ctx, imported_stage, NULL);
  ASSERT_NOT_NULL(imported_device);
  ASSERT_INT_EQ(imported_device->arg.kind, POLY_ARG_STRING_TUPLE);
  ASSERT_INT_EQ(imported_device->arg.string_tuple.n, 2);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_tuple_device_arg) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  const char *devices[] = {"CPU:0", "cpu:1"};
  PolyUOp *tuple_device = poly_device_uop_from_names(ctx, devices, 2);
  PolyUOp *input = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *copy = poly_uop_copy_to_device(ctx, input, tuple_device);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, copy));
  PolyIrBufEntry bufs[] = {
      {.name = "input", .role = POLY_IR_ROLE_INPUT, .buffer = input, .shape = {4}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {4}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 2,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);
  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *imported_copy = NULL;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_COPY && topo[i]->arg.kind == POLY_ARG_STRING_TUPLE) {
      imported_copy = topo[i];
      break;
    }
  }
  ASSERT_NOT_NULL(imported_copy);
  ASSERT_INT_EQ(imported_copy->n_src, 1);
  ASSERT_INT_EQ(imported_copy->arg.string_tuple.n, 2);
  ASSERT_STR_EQ(imported_copy->arg.string_tuple.vals[0], "CPU");
  ASSERT_STR_EQ(imported_copy->arg.string_tuple.vals[1], "CPU:1");

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_paramarg_exact_device_identity) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *shape = poly_uop_const_int(ctx, 4);
  PolyParamArg param_arg = {
      .slot = 3,
      .name = NULL,
      .addrspace = POLY_ADDR_GLOBAL,
      .device = "CPU:1",
  };
  PolyUOp *param = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&param_arg));
  PolyUOp *sink = poly_uop_sink1(ctx, param);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(sink);

  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = NULL,
      .n_bufs = 0,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};
  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *imported_param = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_PARAM && topo[i]->arg.kind == POLY_ARG_PARAM)
      imported_param = topo[i];
  ASSERT_NOT_NULL(imported_param);
  ASSERT_NOT_NULL(imported_param->arg.param);
  ASSERT_INT_EQ(imported_param->arg.param->slot, 3);
  ASSERT_STR_EQ(imported_param->arg.param->device, "CPU:1");
  ASSERT_STR_EQ(poly_uop_device_name(imported.ctx, imported_param), "CPU:1");

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_paramarg_ordered_device_tuple) {
  /* Tinygrad 2026-08-22/a9069c177a9d ParamArg.device preserves
   * str | tuple[str, ...] | None (tinygrad/uop/ops.py:23-32). PGIR retains tuple order and keeps
   * it CSE-distinct from a scalar identity. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *shape = poly_uop_const_int(ctx, 4);
  const char *devices[] = {"CPU", "CPU:1"};
  const char *reversed[] = {"CPU:1", "CPU"};
  PolyParamArg tuple_arg = {
      .slot = 4,
      .addrspace = POLY_ADDR_GLOBAL,
      .devices = devices,
      .n_devices = 2,
      .device_is_tuple = true,
  };
  PolyParamArg reversed_arg = {
      .slot = 4,
      .addrspace = POLY_ADDR_GLOBAL,
      .devices = reversed,
      .n_devices = 2,
      .device_is_tuple = true,
  };
  PolyParamArg scalar_arg = {
      .slot = 4,
      .addrspace = POLY_ADDR_GLOBAL,
      .device = "CPU",
  };
  PolyUOp *param = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&tuple_arg));
  PolyUOp *same = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&tuple_arg));
  PolyUOp *reverse =
      poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&reversed_arg));
  PolyUOp *scalar = poly_uop1(ctx, POLY_OP_PARAM, POLY_FLOAT32, shape, poly_arg_param(&scalar_arg));
  ASSERT_NOT_NULL(param);
  ASSERT_PTR_EQ(param, same);
  ASSERT_TRUE(param != reverse);
  ASSERT_TRUE(param != scalar);
  PolyUOp *device_range = poly_uop_range(ctx, 2, -1, POLY_AXIS_DEVICE);
  int64_t shard_axis = 0;
  PolyUOp *multi = poly_uop_unshard(ctx, param, &shard_axis, &device_range, 1);
  PolyShape multi_shape = poly_uop_max_shape(ctx, multi);
  ASSERT_INT_EQ(multi_shape.ndim, 1);
  ASSERT_INT_EQ(multi_shape.dims[0], 8);
  free(multi_shape.dims);

  PolyUOp *sink = poly_uop_sink1(ctx, param);
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = NULL,
      .n_bufs = 0,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};
  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  PolyUOp *imported_param = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_PARAM && topo[i]->arg.kind == POLY_ARG_PARAM)
      imported_param = topo[i];
  ASSERT_NOT_NULL(imported_param);
  ASSERT_TRUE(imported_param->arg.param->device_is_tuple);
  ASSERT_TRUE(imported_param->arg.param->device == NULL);
  ASSERT_INT_EQ(imported_param->arg.param->n_devices, 2);
  ASSERT_STR_EQ(imported_param->arg.param->devices[0], "CPU");
  ASSERT_STR_EQ(imported_param->arg.param->devices[1], "CPU:1");
  PolyUOp *imported_device_range = poly_uop_range(imported.ctx, 2, -1, POLY_AXIS_DEVICE);
  PolyUOp *imported_multi =
      poly_uop_unshard(imported.ctx, imported_param, &shard_axis, &imported_device_range, 1);
  PolyShape imported_shape = poly_uop_max_shape(imported.ctx, imported_multi);
  ASSERT_INT_EQ(imported_shape.ndim, 1);
  ASSERT_INT_EQ(imported_shape.dims[0], 8);
  free(imported_shape.dims);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_default_call_info) {
  /* PGIR v9 carries the serializable default CallInfo subset used by pinned
   * value-producing FUNCTIONs (tinygrad/uop/ops.py:1083-1092,1158-1170). */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(3.0));
  PolyUOp *body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, value, poly_arg_none());
  PolyCallInfo info = {.name = "round_trip"};
  PolyUOp *function = poly_uop1(ctx, POLY_OP_FUNCTION, POLY_VOID, body, poly_arg_call_info(&info));
  PolyUOp *selected = poly_uop1(ctx, POLY_OP_GETTUPLE, POLY_FLOAT32, function, poly_arg_int(0));
  PolyUOp *sink = poly_uop_sink1(ctx, selected);
  ASSERT_NOT_NULL(sink);

  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = NULL,
      .n_bufs = 0,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};
  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);
  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort(imported.ctx, imported.entrypoints[0].sink, &n_topo);
  ASSERT_NOT_NULL(topo);
  PolyUOp *imported_function = NULL;
  for (int i = 0; i < n_topo; i++)
    if (topo[i]->op == POLY_OP_FUNCTION) imported_function = topo[i];
  ASSERT_NOT_NULL(imported_function);
  ASSERT_INT_EQ(imported_function->arg.kind, POLY_ARG_CALL_INFO);
  ASSERT_NOT_NULL(imported_function->arg.call_info);
  ASSERT_STR_EQ(imported_function->arg.call_info->name, "round_trip");
  ASSERT_FALSE(imported_function->arg.call_info->precompile);
  ASSERT_FALSE(imported_function->arg.call_info->precompile_backward);
  ASSERT_FALSE(imported_function->arg.call_info->has_grad_fxn);
  ASSERT_FALSE(imported_function->arg.call_info->has_aux);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

/* Round-trip: multiple entrypoints */

TEST(ir, round_trip_multi_entry) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *x = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *fwd_out = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *fwd_store = poly_uop_store_val(ctx, fwd_out, x);
  PolyUOp *fwd_sink = poly_uop_sink1(ctx, fwd_store);

  PolyUOp *loss_out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *loss_val = poly_uop_const_float(ctx, 0.0);
  PolyUOp *loss_store = poly_uop_store_val(ctx, loss_out, loss_val);
  PolyUOp *loss_sink = poly_uop_sink1(ctx, loss_store);

  PolyIrBufEntry bufs[] = {
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = x, .shape = {4}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = fwd_out, .shape = {4}, .ndim = 1},
      {.name = "loss", .role = POLY_IR_ROLE_OUTPUT, .buffer = loss_out, .shape = {1}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {
      {.name = "forward", .sink = fwd_sink},
      {.name = "loss", .sink = loss_sink},
  };
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = eps,
      .n_entrypoints = 2,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  int ret = poly_ir_import(bytes, out_len, &imported);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_INT_EQ(imported.n_entrypoints, 2);
  ASSERT_STR_EQ(imported.entrypoints[0].name, "forward");
  ASSERT_STR_EQ(imported.entrypoints[1].name, "loss");

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, import_reserves_unique_ids_for_future_buffers) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *x = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *loss_out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *loss_store = poly_uop_store_val(ctx, loss_out, poly_uop_const_float(ctx, 0.0));
  PolyUOp *sink = poly_uop_sink1(ctx, loss_store);

  PolyIrBufEntry bufs[] = {
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = x, .shape = {4}, .ndim = 1},
      {.name = "loss", .role = POLY_IR_ROLE_OUTPUT, .buffer = loss_out, .shape = {1}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "loss", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 2,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  PolyUOp *fresh = poly_test_buffer(imported.ctx, POLY_FLOAT32, 1);
  ASSERT_NOT_NULL(fresh);
  for (int i = 0; i < imported.n_bufs; i++)
    ASSERT_TRUE(fresh != imported.bufs[i].buffer);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, round_trip_entrypoint_metadata) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *x = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *y = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *fwd_out = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *fwd_store = poly_uop_store_val(ctx, fwd_out, x);
  PolyUOp *fwd_sink = poly_uop_sink1(ctx, fwd_store);

  PolyUOp *loss_out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *loss_val = poly_uop_const_float(ctx, 0.0);
  PolyUOp *loss_store = poly_uop_store_val(ctx, loss_out, loss_val);
  PolyUOp *loss_sink = poly_uop_sink1(ctx, loss_store);

  PolyIrBufEntry bufs[] = {
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = x, .shape = {4}, .ndim = 1},
      {.name = "y", .role = POLY_IR_ROLE_TARGET, .buffer = y, .shape = {1}, .ndim = 1},
      {.name = "logits", .role = POLY_IR_ROLE_OUTPUT, .buffer = fwd_out, .shape = {4}, .ndim = 1},
      {.name = "loss", .role = POLY_IR_ROLE_OUTPUT, .buffer = loss_out, .shape = {1}, .ndim = 1},
  };
  const char *forward_inputs[] = {"x"};
  const char *forward_outputs[] = {"logits"};
  const char *loss_inputs[] = {"x", "y"};
  const char *loss_outputs[] = {"loss"};
  PolyIrEntrypoint eps[] = {
      {
          .name = "forward",
          .sink = fwd_sink,
          .inputs = forward_inputs,
          .n_inputs = 1,
          .outputs = forward_outputs,
          .n_outputs = 1,
      },
      {
          .name = "loss",
          .sink = loss_sink,
          .inputs = loss_inputs,
          .n_inputs = 2,
          .outputs = loss_outputs,
          .n_outputs = 1,
          .objective = "loss",
          .flags = 7,
      },
  };
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 4,
      .entrypoints = eps,
      .n_entrypoints = 2,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(bytes, out_len, &imported), 0);
  ASSERT_INT_EQ(imported.n_entrypoints, 2);
  ASSERT_STR_EQ(imported.entrypoints[0].name, "forward");
  ASSERT_INT_EQ(imported.entrypoints[0].n_inputs, 1);
  ASSERT_STR_EQ(imported.entrypoints[0].inputs[0], "x");
  ASSERT_INT_EQ(imported.entrypoints[0].n_outputs, 1);
  ASSERT_STR_EQ(imported.entrypoints[0].outputs[0], "logits");
  ASSERT_TRUE(imported.entrypoints[0].objective == NULL);

  ASSERT_STR_EQ(imported.entrypoints[1].name, "loss");
  ASSERT_INT_EQ(imported.entrypoints[1].n_inputs, 2);
  ASSERT_STR_EQ(imported.entrypoints[1].inputs[0], "x");
  ASSERT_STR_EQ(imported.entrypoints[1].inputs[1], "y");
  ASSERT_INT_EQ(imported.entrypoints[1].n_outputs, 1);
  ASSERT_STR_EQ(imported.entrypoints[1].outputs[0], "loss");
  ASSERT_STR_EQ(imported.entrypoints[1].objective, "loss");
  ASSERT_INT_EQ(imported.entrypoints[1].flags, 7);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

/* Round-trip: param roles */

TEST(ir, round_trip_roles) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *w = poly_uop_buffer_f32(ctx, 6);
  PolyUOp *x = poly_uop_buffer_f32(ctx, 3);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, w, x);
  PolyUOp *store = poly_uop_store_val(ctx, out, sum);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  PolyIrBufEntry bufs[] = {
      {.name = "layers.0.weight",
       .role = POLY_IR_ROLE_PARAM,
       .buffer = w,
       .shape = {2, 3},
       .ndim = 2},
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = x, .shape = {3}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out, .shape = {2}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = NULL,
      .n_modules = 0};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  int ret = poly_ir_import(bytes, out_len, &imported);
  ASSERT_INT_EQ(ret, 0);

  /* Check roles preserved */
  ASSERT_STR_EQ(imported.bufs[0].name, "layers.0.weight");
  ASSERT_INT_EQ(imported.bufs[0].role, POLY_IR_ROLE_PARAM);
  ASSERT_INT_EQ(imported.bufs[0].ndim, 2);
  ASSERT_INT_EQ(imported.bufs[0].shape[0], 2);
  ASSERT_INT_EQ(imported.bufs[0].shape[1], 3);

  ASSERT_INT_EQ(imported.bufs[1].role, POLY_IR_ROLE_INPUT);
  ASSERT_INT_EQ(imported.bufs[2].role, POLY_IR_ROLE_OUTPUT);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

/* Genuine scalar-dtype poly.ir.uops@1/@2 payloads. These fixtures use the
 * historical 11-byte node header; they are not v3 bytes with a changed version.
 * Graph: one void SINK named "main", with no interface buffers. */
static const uint8_t IR_V1_SCALAR_FIXTURE[] = {
    0x50, 0x47, 0x49, 0x52, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x04, 0x00, 0x6d, 0x61, 0x69, 0x6e, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

static const uint8_t IR_V2_SCALAR_FIXTURE[] = {
    0x50, 0x47, 0x49, 0x52, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x6d, 0x61, 0x69, 0x6e, 0x0f, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
};

TEST(ir, reject_genuine_v1_scalar_fixture) {
  PolyIrSpec imported;
  ASSERT_INT_EQ(
      poly_ir_import(IR_V1_SCALAR_FIXTURE, (int)sizeof(IR_V1_SCALAR_FIXTURE), &imported), -1
  );
  PASS();
}

TEST(ir, reject_genuine_v2_scalar_fixture) {
  PolyIrSpec imported;
  ASSERT_INT_EQ(
      poly_ir_import(IR_V2_SCALAR_FIXTURE, (int)sizeof(IR_V2_SCALAR_FIXTURE), &imported), -1
  );
  PASS();
}

/* Invalid data */

TEST(ir, import_bad_magic) {
  uint8_t data[32] = {0};
  PolyIrSpec spec;
  int ret = poly_ir_import(data, 32, &spec);
  ASSERT_INT_EQ(ret, -1);
  PASS();
}

TEST(ir, import_truncated) {
  uint8_t data[16] = {'P', 'G', 'I', 'R'};
  PolyIrSpec spec;
  int ret = poly_ir_import(data, 16, &spec);
  ASSERT_INT_EQ(ret, -1);
  PASS();
}

TEST(ir, import_rejects_zero_op_slot) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 1);
  PolyIrBufEntry row = {
      .name = "output",
      .role = POLY_IR_ROLE_OUTPUT,
      .buffer = out,
      .shape = {1},
      .ndim = 1,
  };
  PolyIrEntrypoint ep = {.name = "forward", .sink = poly_uop_sink1(ctx, out)};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = &row,
      .n_bufs = 1,
      .entrypoints = &ep,
      .n_entrypoints = 1,
  };
  int length = 0;
  uint8_t *bytes = poly_ir_export(&spec, &length);
  ASSERT_NOT_NULL(bytes);

  uint32_t n_strings = (uint32_t)bytes[16] | ((uint32_t)bytes[17] << 8) |
                       ((uint32_t)bytes[18] << 16) | ((uint32_t)bytes[19] << 24);
  int first_node = 32;
  for (uint32_t i = 0; i < n_strings; i++) {
    ASSERT_TRUE(first_node + 2 <= length);
    uint16_t n = (uint16_t)bytes[first_node] | ((uint16_t)bytes[first_node + 1] << 8);
    first_node += 2 + n;
  }
  ASSERT_TRUE(first_node + 2 <= length);
  bytes[first_node] = 0;
  bytes[first_node + 1] = 0;

  PolyIrSpec imported = {0};
  ASSERT_INT_EQ(poly_ir_import(bytes, length, &imported), -1);
  free(bytes);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(ir, interface_shape_capacity_is_enforced_on_export_and_import) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *value = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, value);
  int64_t rank_eight[] = {1, 1, 1, 1, 1, 1, 1, 1};
  PolyIrBufEntry row = {
      .name = "rank_boundary",
      .role = POLY_IR_ROLE_PARAM,
      .buffer = value,
      .shape = {1, 1, 1, 1, 1, 1, 1, 1},
      .ndim = POLY_IR_MAX_DIMS,
  };
  PolyIrEntrypoint ep = {.name = "forward", .sink = sink};
  PolyIrSpec spec = {.ctx = ctx, .bufs = &row, .n_bufs = 1, .entrypoints = &ep, .n_entrypoints = 1};

  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);
  PolyIrSpec imported = {0};
  ASSERT_INT_EQ(poly_ir_import(ir, ir_len, &imported), 0);
  ASSERT_INT_EQ(imported.bufs[0].ndim, POLY_IR_MAX_DIMS);
  ASSERT_TRUE(memcmp(imported.bufs[0].shape, rank_eight, sizeof(rank_eight)) == 0);
  PolyCtx *imported_ctx = imported.ctx;
  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported_ctx);

  /* The rank field is the four bytes immediately before the exact eight
   * serialized dimensions. Locate that unique interface payload and turn a
   * valid rank-8 artifact into a truncated rank-9 artifact. Import must reject
   * it before reading beyond the fixed interface row. */
  int rank_offset = -1;
  for (int i = 4; i + (int)sizeof(rank_eight) <= ir_len; i++) {
    if (ir[i - 4] == POLY_IR_MAX_DIMS && ir[i - 3] == 0 && ir[i - 2] == 0 && ir[i - 1] == 0 &&
        memcmp(ir + i, rank_eight, sizeof(rank_eight)) == 0) {
      ASSERT_INT_EQ(rank_offset, -1);
      rank_offset = i - 4;
    }
  }
  ASSERT_TRUE(rank_offset >= 0);
  ir[rank_offset] = POLY_IR_MAX_DIMS + 1;
  ASSERT_INT_EQ(poly_ir_import(ir, ir_len, &imported), -1);
  free(ir);

  row.ndim = POLY_IR_MAX_DIMS + 1;
  ir_len = 7;
  ASSERT_EQ(poly_ir_export(&spec, &ir_len), NULL);
  ASSERT_INT_EQ(ir_len, 0);

  row.ndim = 1;
  row.shape[0] = -1;
  ASSERT_EQ(poly_ir_export(&spec, &ir_len), NULL);
  row.ndim = 2;
  row.shape[0] = INT64_MAX;
  row.shape[1] = 2;
  ASSERT_EQ(poly_ir_export(&spec, &ir_len), NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

/* Round-trip: graph with int tuple args */

TEST(ir, round_trip_reshape) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *a = poly_uop_buffer_f32(ctx, 6);
  int64_t new_shape[] = {2, 3};
  PolyUOp *reshaped = poly_uop_reshape(ctx, a, new_shape, 2);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 6);
  PolyUOp *store = poly_uop_store_val(ctx, out, reshaped);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  PolyIrBufEntry bufs[] = {
      {.name = "input", .role = POLY_IR_ROLE_INPUT, .buffer = a, .shape = {6}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out, .shape = {2, 3}, .ndim = 2},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyUOp *module_inputs[] = {a};
  PolyIrModule modules[] = {
      {.name = "reshape", .inputs = module_inputs, .n_inputs = 1, .output = reshaped},
  };
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 2,
      .entrypoints = eps,
      .n_entrypoints = 1,
      .modules = modules,
      .n_modules = 1};

  int out_len = 0;
  uint8_t *bytes = poly_ir_export(&spec, &out_len);
  ASSERT_NOT_NULL(bytes);

  PolyIrSpec imported;
  int ret = poly_ir_import(bytes, out_len, &imported);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_INT_EQ(imported.n_bufs, 2);
  ASSERT_INT_EQ(imported.n_modules, 1);
  ASSERT_STR_EQ(imported.modules[0].name, "reshape");
  ASSERT_INT_EQ(imported.modules[0].n_inputs, 1);
  ASSERT_INT_EQ(imported.modules[0].inputs[0]->op, POLY_OP_BUFFER);
  ASSERT_INT_EQ(imported.modules[0].output->op, POLY_OP_RESHAPE);
  PolyUOp *imported_sink = imported.entrypoints[0].sink;
  ASSERT_NOT_NULL(imported_sink);
  ASSERT_INT_EQ(imported_sink->op, POLY_OP_SINK);
  ASSERT_INT_EQ(imported_sink->n_src, 1);
  PolyUOp *imported_store = imported_sink->src[0];
  ASSERT_INT_EQ(imported_store->op, POLY_OP_STORE);
  PolyUOp *imported_reshape = imported_store->src[1];
  ASSERT_INT_EQ(imported_reshape->op, POLY_OP_RESHAPE);
  ASSERT_INT_EQ(imported_reshape->arg.kind, POLY_ARG_NONE);
  ASSERT_INT_EQ(imported_reshape->n_src, 2);
  ASSERT_INT_EQ(imported_reshape->src[1]->op, POLY_OP_STACK);
  ASSERT_TRUE(poly_dtype_eq(imported_reshape->src[1]->dtype, POLY_WEAKINT));
  ASSERT_INT_EQ(imported_reshape->src[1]->n_src, 2);
  ASSERT_INT_EQ(imported_reshape->src[1]->src[0]->arg.i, 2);
  ASSERT_INT_EQ(imported_reshape->src[1]->src[1]->arg.i, 3);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  poly_ctx_destroy(ctx);
  free(bytes);
  PASS();
}

TEST(ir, permute_wire_tuple_restores_shape_operand) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 6), (int64_t[]){2, 3}, 2);
  PolyUOp *view = poly_uop_permute(ctx, x, (int64_t[]){1, 0}, 2);
  PolyIrEntrypoint ep = {.name = "transpose", .sink = poly_uop_sink1(ctx, view)};
  PolyIrSpec spec = {.ctx = ctx, .entrypoints = &ep, .n_entrypoints = 1}, copy = {0};
  int len = 0, len2 = 0;
  uint8_t *bytes = poly_ir_export(&spec, &len);
  ASSERT_NOT_NULL(bytes);
  /* PGIR's node count excludes the inline order STACK and both constants. */
  ASSERT_TRUE(len >= 32);
  ASSERT_INT_EQ(memcmp(bytes + 12, (uint8_t[]){8, 0, 0, 0}, 4), 0);
  ASSERT_INT_EQ(poly_ir_import(bytes, len, &copy), 0);
  PolyUOp *p = copy.entrypoints[0].sink->src[0];
  ASSERT_INT_EQ(p->op, POLY_OP_PERMUTE);
  ASSERT_INT_EQ(p->n_src, 2);
  ASSERT_PTR_EQ(p, poly_uop_permute(copy.ctx, p->src[0], (int64_t[]){1, 0}, 2));
  ASSERT_INT_EQ(poly_uop_max_shape_dims(copy.ctx, p)[0], 3);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(copy.ctx, p)[1], 2);
  uint8_t *again = poly_ir_export(&copy, &len2);
  ASSERT_NOT_NULL(again);
  ASSERT_INT_EQ(len2, len);
  ASSERT_INT_EQ(memcmp(bytes, again, len), 0);
  free(again);
  free(bytes);
  poly_ir_spec_free(&copy);
  poly_ctx_destroy(copy.ctx);
  poly_ctx_destroy(ctx);
  PASS();
}
