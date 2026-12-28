/*
 * test_nn.c -- Tests for nn convenience builders + frontend composed ops
 */

#include <math.h>
#include "../src/models/layers.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "../src/nn/nn.h"
#include "../src/model.h"
#include "../src/schedule/rangeify.h"
#include "../src/engine/realize.h"
#include "../src/tensor.h"
#include "../src/device.h"
#include "../src/frontend.h"
#include "../src/codegen/codegen.h"
#include "../src/engine/schedule.h"

static int nn_param_index(PolyModel *inst, const char *name) {
  int n = poly_model_param_count(inst);
  for (int i = 0; i < n; i++) {
    const char *got = poly_model_param_name(inst, i);
    if (got && strcmp(got, name) == 0) return i;
  }
  return -1;
}

/* Convenience builder tests */

TEST(nn, correctness_unit_dropout_keeps_input_edge) {
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2}, 1, POLY_DEVICE_CPU);
  PolyTensor *y = poly_tensor_dropout(ctx, x, 1, 1);
  PolyUOp *root = y ? poly_tensor_uop_physical(y) : NULL;
  PolyUOp *input = x ? poly_tensor_uop_physical(x) : NULL;
  bool valid = root && root->op == POLY_OP_MUL && (root->src[0] == input || root->src[1] == input);
  poly_tensor_release(y);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(nn, gated_delta_state_ownership_and_validation) {
  PolyCtx *ctx = poly_ctx_new(), *foreign = poly_ctx_new();
  float ones[2] = {1, 1}, values[2] = {2, 4}, decay[2] = {0, 0}, beta[2] = {.5f, .5f};
  PolyTensor *q =
      poly_tensor_from_host(ctx, ones, sizeof(ones), POLY_FLOAT32, (int64_t[]){1, 2, 1, 1}, 4);
  PolyTensor *v =
      poly_tensor_from_host(ctx, values, sizeof(values), POLY_FLOAT32, (int64_t[]){1, 2, 1, 1}, 4);
  PolyTensor *g =
      poly_tensor_from_host(ctx, decay, sizeof(decay), POLY_FLOAT32, (int64_t[]){1, 2, 1}, 3);
  PolyTensor *b =
      poly_tensor_from_host(ctx, beta, sizeof(beta), POLY_FLOAT32, (int64_t[]){1, 2, 1}, 3);
  PolyTensor *o = NULL, *s = NULL;
  ASSERT_INT_EQ(poly_tensor_gated_delta_rule(foreign, q, q, v, g, b, NULL, 2, false, &o, &s), -1);
  ASSERT_TRUE(!o && !s);
  ASSERT_INT_EQ(poly_tensor_gated_delta_rule(ctx, q, q, v, g, b, NULL, 3, false, &o, &s), -1);
  ASSERT_INT_EQ(poly_tensor_gated_delta_rule(ctx, q, q, v, g, b, NULL, 2, false, &o, &o), -1);
  ASSERT_INT_EQ(poly_tensor_gated_delta_rule(ctx, q, q, v, g, b, NULL, 2, false, &o, &s), 0);
  poly_tensor_release(q);
  poly_tensor_release(v);
  poly_tensor_release(g);
  poly_tensor_release(b);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  PolyTensor *outputs[] = {o, s};
  PolyTensor *realized[2] = {0};
  ASSERT_INT_EQ(poly_realize_tensors(ctx, outputs, 2, realized), 0);
  poly_tensor_release(o);
  poly_tensor_release(s);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  PolyCtxStats stats = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.tensor_records, 0);
  poly_ctx_destroy(foreign);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, sample_logits_ownership_and_validation) {
  PolyCtx *ctx = poly_ctx_new(), *foreign = poly_ctx_new();
  float data[8] = {1, 2, 3, 4, 4, 3, 2, 1};
  PolyTensor *x =
      poly_tensor_from_host(ctx, data, sizeof(data), POLY_FLOAT32, (int64_t[]){2, 4}, 2);
  float temperature = 1;
  PolyTensor *temp = poly_tensor_from_host(
      ctx, &temperature, sizeof(temperature), POLY_FLOAT32, (int64_t[]){1}, 1
  );
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(temp);
  ASSERT_TRUE(poly_tensor_sample_logits(foreign, x, temp, 0, 0) == NULL);
  ASSERT_TRUE(poly_tensor_sample_logits(ctx, x, temp, -1, 0) == NULL);
  ASSERT_TRUE(poly_tensor_sample_logits(ctx, x, temp, 5, 0) == NULL);
  ASSERT_TRUE(poly_tensor_sample_logits(ctx, x, x, 0, 0) == NULL);
  poly_tensor_manual_seed(ctx, 42);
  PolyTensor *out = poly_tensor_sample_logits(ctx, x, temp, 2, 0);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, out->uop_physical), 1);
  ASSERT_INT_EQ(poly_uop_max_shape_dims(ctx, out->uop_physical)[0], 2);
  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, &out, 1, &realized), 0);
  poly_tensor_release(out);
  poly_tensor_release(temp);
  poly_tensor_release(x);
  poly_tensor_manual_seed(ctx, 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  PolyCtxStats stats = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.tensor_records, 0);
  poly_ctx_destroy(foreign);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cached_attention_requires_storage_target) {
  PolyCtx *ctx = poly_ctx_new();
  PolyTensor *q =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1, 1, 1, 2}, 4, POLY_DEVICE_INTERP);
  PolyTensor *cache =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 1, 1, 4, 2}, 5, POLY_DEVICE_INTERP);
  PolyTensor *computed = poly_tensor_alu2(ctx, POLY_OP_ADD, cache, cache);
  ASSERT_NOT_NULL(computed);
  PolyTensor *out = poly_tensor_cached_sdpa(ctx, q, q, q, computed, poly_uop_const_int(ctx, 0));
  bool rejected = out == NULL;
  if (out) poly_tensor_release(out);
  poly_tensor_release(computed);
  poly_tensor_release(cache);
  poly_tensor_release(q);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(nn, cached_attention_variable_width_graph) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n =
      poly_uop_variable(ctx, "toks", poly_arg_int(1), poly_arg_int(4), POLY_WEAKINT, 1, false);
  PolyUOp *p =
      poly_uop_variable(ctx, "position", poly_arg_int(0), poly_arg_int(5), POLY_WEAKINT, 1, false);
  PolyUOp *one = poly_uop_const_int(ctx, 1), *two = poly_uop_const_int(ctx, 2);
  PolyTensor *q = poly_tensor_empty_uop(
      ctx, POLY_FLOAT32, (PolyUOp *[]){one, one, n, two}, 4, POLY_DEVICE_INTERP
  );
  PolyTensor *cache =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 1, 1, 6, 2}, 5, POLY_DEVICE_INTERP);
  PolyTensor *out = poly_tensor_cached_sdpa(ctx, q, q, q, cache, p);
  ASSERT_NOT_NULL(out);
  /* Pinned TransformerBlock._attention: STORE [p:p+n], AFTER(full cache),
   * then read [0:p+n]. Independent bounds must survive graph construction. */
  int count = 0, writes = 0, prefixes = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, out->uop_physical, &count);
  PolyUOp *end = poly_uop_add(ctx, p, n);
  for (int i = 0; i < count; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_STORE) {
      writes++;
      ASSERT_EQ(u->src[0]->op, POLY_OP_SHRINK);
      ASSERT_TRUE(poly_uop_shape_dim(ctx, u->src[0], 3) == n);
    }
    if (u->op == POLY_OP_SHRINK && u->src[0]->op == POLY_OP_AFTER) {
      prefixes++;
      ASSERT_TRUE(poly_uop_shape_dim(ctx, u, 3) == end);
    }
  }
  ASSERT_EQ(writes, 1);
  ASSERT_EQ(prefixes, 2);
  ASSERT_TRUE(poly_uop_shape_dim(ctx, out->uop_physical, 2) == n);
  poly_uop_toposort_free(topo);
  poly_tensor_release(out);
  poly_tensor_release(cache);
  poly_tensor_release(q);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cached_attention_fixed_width_checks_concrete_positions) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p =
      poly_uop_variable(ctx, "position", poly_arg_int(0), poly_arg_int(5), POLY_WEAKINT, 1, false);
  PolyTensor *q =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1, 1, 3, 2}, 4, POLY_DEVICE_INTERP);
  PolyTensor *cache =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 1, 1, 6, 2}, 5, POLY_DEVICE_INTERP);
  PolyTensor *symbolic = poly_tensor_cached_sdpa(ctx, q, q, q, cache, p);
  PolyTensor *last = poly_tensor_cached_sdpa(ctx, q, q, q, cache, poly_uop_bind(ctx, p, 3));
  ASSERT_NOT_NULL(symbolic);
  ASSERT_NOT_NULL(last);
  ASSERT_TRUE(!poly_tensor_cached_sdpa(ctx, q, q, q, cache, poly_uop_bind(ctx, p, 4)));
  ASSERT_TRUE(!poly_tensor_cached_sdpa(ctx, q, q, q, cache, poly_uop_const_int(ctx, 4)));
  poly_tensor_release(symbolic);
  poly_tensor_release(last);
  poly_tensor_release(cache);
  poly_tensor_release(q);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cached_attention_appends_and_masks_active_prefix) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyModel *m = poly_model_new(ctx, NULL);
  PolyTensor *q = poly_model_input(m, "q", POLY_FLOAT32, (int64_t[]){1, 4, 2, 2}, 4);
  PolyTensor *k = poly_model_input(m, "k", POLY_FLOAT32, (int64_t[]){1, 2, 2, 2}, 4);
  PolyTensor *v = poly_model_input(m, "v", POLY_FLOAT32, (int64_t[]){1, 2, 2, 2}, 4);
  PolyTensor *cache =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 1, 2, 6, 2}, 5, POLY_DEVICE_INTERP);
  ASSERT_EQ(poly_model_aux(m, "cache", cache, POLY_BIND_F_TRANSIENT_ZERO), POLY_STATUS_OK);
  PolyUOp *p = poly_uop_variable(
      ctx, "cache_position", poly_arg_int(0), poly_arg_int(4), POLY_WEAKINT, 1, false
  );
  PolyTensor *out = poly_tensor_cached_sdpa(ctx, q, k, v, cache, p);
  ASSERT_NOT_NULL(out);
  int nodes = 0, writes = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, out->uop_logical, &nodes);
  for (int i = 0; i < nodes; i++)
    if (topo[i]->op == POLY_OP_STORE) {
      writes++;
      ASSERT_EQ(poly_uop_ndim(ctx, topo[i]->src[0]), 5);
      ASSERT_EQ(topo[i]->src[0]->op, POLY_OP_SHRINK);
    }
  poly_uop_toposort_free(topo);
  ASSERT_EQ(writes, 1);
  ASSERT_EQ(poly_model_output(m, "out", out), POLY_STATUS_OK);
  ASSERT_EQ(
      poly_model_entrypoint(
          m, "forward", (const char *[]){"q", "k", "v"}, 3, (const char *[]){"out"}, 1, NULL
      ),
      POLY_STATUS_OK
  );
  ASSERT_EQ(poly_model_control(m, "forward", "position", p), POLY_STATUS_OK);
  ASSERT_EQ(poly_model_build(m, NULL), POLY_STATUS_OK);
  float qdata[16] = {0}, kdata[8] = {0}, vdata[8], got[16], state[48], expected[48];
  for (int i = 0; i < 48; i++)
    expected[i] = 99;
  ASSERT_EQ(poly_model_write_buf_named(m, "cache", expected, sizeof(expected)), 0);
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("q", qdata, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("k", kdata, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("v", vdata, POLY_FLOAT32)};
  for (int pos = 0; pos <= 4; pos += 2) {
    for (int h = 0; h < 2; h++)
      for (int t = 0; t < 2; t++)
        for (int d = 0; d < 2; d++) {
          float value = (float)(10 * h + pos + t + d);
          vdata[h * 4 + t * 2 + d] = value;
          expected[h * 12 + (pos + t) * 2 + d] = 0;
          expected[24 + h * 12 + (pos + t) * 2 + d] = value;
        }
    PolyControlBinding control = {"position", pos};
    ASSERT_EQ(poly_model_call_with_controls(m, "forward", io, 3, &control, 1), 0);
    ASSERT_EQ(poly_model_read_buf_named(m, "out", got, sizeof(got)), 0);
    for (int h = 0; h < 4; h++)
      for (int t = 0; t < 2; t++)
        for (int d = 0; d < 2; d++)
          ASSERT_FLOAT_EQ(got[h * 4 + t * 2 + d], 10 * (h / 2) + (pos + t) * 0.5f + d, 1e-5);
    ASSERT_EQ(poly_model_read_buf_named(m, "cache", state, sizeof(state)), 0);
    for (int i = 0; i < 48; i++)
      ASSERT_FLOAT_EQ(state[i], expected[i], 0);
  }
  ASSERT_EQ(poly_model_reset_transient(m), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "cache", state, sizeof(state)), 0);
  for (int i = 0; i < 48; i++)
    ASSERT_FLOAT_EQ(state[i], 0, 0);
  poly_model_free(m);
  poly_tensor_release(out);
  poly_tensor_release(cache);
  poly_tensor_release(q);
  poly_tensor_release(k);
  poly_tensor_release(v);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, model_aux_from_host_owns_snapshot) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(model);
  int64_t shape[] = {2};
  float data[] = {1.25f, -2.5f};
  ASSERT_TRUE(!poly_model_aux_from_host(model, "table", POLY_FLOAT32, shape, 1, data, 4));
  ASSERT_TRUE(!poly_model_aux_from_host(model, "table", POLY_FLOAT32, shape, 1, NULL, 8));
  ASSERT_TRUE(
      !poly_model_aux_from_host(model, "table", POLY_FLOAT32, (int64_t[]){INT64_MAX, 2}, 2, data, 8)
  );
  PolyTensor *table = poly_model_aux_from_host(model, "table", POLY_FLOAT32, shape, 1, data, 8);
  ASSERT_NOT_NULL(table);
  data[0] = data[1] = 99;
  ASSERT_INT_EQ(poly_model_output(model, "output", table), POLY_STATUS_OK);
  ASSERT_INT_EQ(
      poly_model_entrypoint(model, "forward", NULL, 0, (const char *[]){"output"}, 1, NULL),
      POLY_STATUS_OK
  );
  PolyDiagnostic err = {0};
  ASSERT_INT_EQ(poly_model_build(model, &err), POLY_STATUS_OK);
  poly_tensor_release(table);
  poly_ctx_collect(ctx);
  ASSERT_INT_EQ(poly_model_call(model, "forward", NULL, 0), 0);
  float actual[2];
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "table", actual, sizeof(actual)), 0);
  ASSERT_FLOAT_EQ(actual[0], 1.25f, 0);
  ASSERT_FLOAT_EQ(actual[1], -2.5f, 0);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, embedding_preserves_bounded_batch) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n = poly_uop_bind(
      ctx,
      poly_uop_variable(ctx, "batch", poly_arg_int(1), poly_arg_int(3), POLY_WEAKINT, 1, false), 3
  );
  PolyUOp *dims[] = {n, poly_uop_const_int(ctx, 3)};
  PolyTensor *indices = poly_tensor_empty_uop(ctx, POLY_INT32, dims, 2, POLY_DEVICE_CPU);
  PolyTensor *table = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){4, 4}, 2, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(indices);
  ASSERT_NOT_NULL(table);
  PolyTensor *out = poly_tensor_embedding_apply(ctx, indices, table);
  ASSERT_NOT_NULL(out);
  ASSERT_TRUE(poly_uop_shape_dim(ctx, poly_tensor_uop(out), 0) == n);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, poly_tensor_uop(out)), 3);
  poly_tensor_release(out);
  poly_tensor_release(table);
  poly_tensor_release(indices);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, rope_preserves_bounded_batch) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *n = poly_uop_bind(
      ctx,
      poly_uop_variable(ctx, "batch", poly_arg_int(1), poly_arg_int(3), POLY_WEAKINT, 1, false), 3
  );
  PolyUOp *dims[] = {
      n, poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, 3), poly_uop_const_int(ctx, 2)};
  PolyTensor *x = poly_tensor_empty_uop(ctx, POLY_FLOAT32, dims, 4, POLY_DEVICE_CPU);
  PolyTensor *freq =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1, 1, 3, 1}, 4, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(freq);
  PolyTensor *out = poly_tensor_rope(ctx, x, freq, freq);
  ASSERT_NOT_NULL(out);
  ASSERT_TRUE(poly_uop_shape_dim(ctx, poly_tensor_uop(out), 0) == n);
  poly_tensor_release(out);
  poly_tensor_release(freq);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, mixed_precision_rmsnorm_applies_weight_before_cast) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {2, 1};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT16, shape, 2, POLY_DEVICE_INTERP);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape + 1, 1, POLY_DEVICE_INTERP);
  PolyTensor *out = poly_tensor_rmsnorm_apply(ctx, x, w, 1e-6);
  bool ok = out && out->uop_physical->op == POLY_OP_CAST &&
            out->uop_physical->src[0]->op == POLY_OP_MUL &&
            poly_dtype_eq(out->uop_physical->dtype, POLY_FLOAT16) && out->uop_logical &&
            out->uop_logical->op == POLY_OP_CAST && out->uop_logical->src[0]->op == POLY_OP_MUL;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(nn, mixed_precision_batchnorm_casts_running_statistics) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {2, 1};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 2, POLY_DEVICE_INTERP);
  PolyTensor *m = poly_tensor_empty(ctx, POLY_FLOAT16, shape + 1, 1, POLY_DEVICE_INTERP);
  PolyTensor *v = poly_tensor_empty(ctx, POLY_FLOAT16, shape + 1, 1, POLY_DEVICE_INTERP);
  PolyTensor *n = poly_tensor_empty(ctx, POLY_INT32, NULL, 0, POLY_DEVICE_INTERP);
  uint16_t mean = 0, var = poly_float_to_f16(1);
  int32_t count = 0;
  bool ok = x && m && v && n &&
            !poly_buffer_write(ctx, poly_uop_buffer(ctx, x->uop_physical), (float[]){1, 3}, 8) &&
            !poly_buffer_write(ctx, poly_uop_buffer(ctx, m->uop_physical), &mean, sizeof(mean)) &&
            !poly_buffer_write(ctx, poly_uop_buffer(ctx, v->uop_physical), &var, sizeof(var)) &&
            !poly_buffer_write(ctx, poly_uop_buffer(ctx, n->uop_physical), &count, sizeof(count)) &&
            poly_tensor_batchnorm_apply(ctx, x, NULL, NULL, m, v, n, true, 1e-5, .5) &&
            !poly_tensor_read(ctx, m, &mean, sizeof(mean)) && poly_f16_to_float(mean) == 1 &&
            !poly_tensor_read(ctx, v, &var, sizeof(var)) && poly_f16_to_float(var) == 1.5 &&
            !poly_tensor_read(ctx, n, &count, sizeof(count)) && count == 1;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(nn, rmsnorm_half_numeric) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *input = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *x = poly_uop_cast(ctx, input, POLY_FLOAT16);
  PolyUOp *result = poly_uop_cast(ctx, poly_uop_rmsnorm_apply(ctx, x, NULL, 1e-6), POLY_FLOAT32);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 2);
  float data[] = {1000, 2000}, out[2] = {0};
  PolyTestBufferView views[] = {POLY_TEST_HOST_VIEW(input, data), POLY_TEST_HOST_VIEW(output, out)};
  int rc = poly_test_realize_buffer_views(
      ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, output, result)), views, 2
  );
  bool emulated_half = poly_ctx_get_preferred_device(ctx) == POLY_DEVICE_INTERP;
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(rc, 0);
  /* PG-DIV-029 preserves the half rounding boundary, matching the current
   * reference on native-half backends. INTERP, like pinned Python 3.11,
   * emulates half and rounds the mantissa only at storage. */
  ASSERT_FLOAT_EQ(out[0], emulated_half ? 0.632455587387085f : 0.63232421875f, 1e-6f);
  ASSERT_FLOAT_EQ(out[1], emulated_half ? 1.26491117477417f : 1.2646484375f, 1e-6f);
  PASS();
}

TEST(nn, sdpa_boolean_mask) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *q = poly_uop_full(ctx, (int64_t[]){1, 1}, 2, 0);
  PolyUOp *k = poly_uop_full(ctx, (int64_t[]){2, 1}, 2, 0);
  PolyUOp *values = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *v = poly_uop_reshape(ctx, values, (int64_t[]){2, 1}, 2);
  PolyUOp *mask =
      poly_uop_alu2(ctx, POLY_OP_CMPLT, poly_uop_arange(ctx, 0, 2, 1), poly_uop_const_int(ctx, 1));
  PolyUOp *result = poly_uop_sdpa(ctx, q, k, v, mask, 0, 0);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 1);
  float data[] = {10, 20}, out[1] = {0};
  PolyTestBufferView views[] = {
      POLY_TEST_HOST_VIEW(values, data), POLY_TEST_HOST_VIEW(output, out)};
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, output, result)), views, 2
      ),
      0
  );
  ASSERT_FLOAT_EQ(out[0], 10.0f, 1e-6f);
  ASSERT_TRUE(poly_uop_sdpa(ctx, q, k, v, mask, 1, 0) == NULL);
  /* A one-query causal mask admits only key zero, like the explicit mask. */
  result = poly_uop_sdpa(ctx, q, k, v, NULL, 1, 0);
  int rc = poly_test_realize_buffer_views(
      ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, output, result)), views, 2
  );
  bool causal_matches = rc == 0 && fabsf(out[0] - 10.0f) < 1e-6f;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(causal_matches);
  PASS();
}

TEST(nn, sdpa_empty_feature_dimension) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *q = poly_uop_full(ctx, (int64_t[]){2, 0}, 2, 0);
  PolyUOp *k = poly_uop_full(ctx, (int64_t[]){3, 0}, 2, 0);
  PolyUOp *v = poly_uop_full(ctx, (int64_t[]){3, 4}, 2, 1);
  PolyUOp *result = poly_uop_sdpa(ctx, q, k, v, NULL, 0, 0);
  ASSERT_NOT_NULL(result);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 8);
  float data[8] = {0};
  PolyTestBufferView view = POLY_TEST_HOST_VIEW(output, data);
  int rc = poly_test_realize_buffer_views(
      ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, output, result)), &view, 1
  );
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(rc, 0);
  for (int i = 0; i < 8; i++)
    ASSERT_TRUE(isnan(data[i]));
  PASS();
}

TEST(nn, sdpa_dropout_owner_and_admission) {
  PolyCtx *ctx = poly_ctx_new(), *foreign = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_NOT_NULL(foreign);
  float q_data[24] = {1}, k_data[18] = {1}, v_data[12] = {1};
  PolyTensor *q =
      poly_tensor_from_host(ctx, q_data, sizeof(q_data), POLY_FLOAT32, (int64_t[]){1, 4, 2, 3}, 4);
  PolyTensor *k =
      poly_tensor_from_host(ctx, k_data, sizeof(k_data), POLY_FLOAT32, (int64_t[]){1, 2, 3, 3}, 4);
  PolyTensor *v =
      poly_tensor_from_host(ctx, v_data, sizeof(v_data), POLY_FLOAT32, (int64_t[]){1, 2, 3, 2}, 4);
  ASSERT_NOT_NULL(q);
  ASSERT_NOT_NULL(k);
  ASSERT_NOT_NULL(v);
  ASSERT_TRUE(poly_tensor_dropout(ctx, NULL, 0.5, 1) == NULL);
  ASSERT_TRUE(poly_tensor_dropout(foreign, q, 0.5, 1) == NULL);
  ASSERT_TRUE(poly_tensor_dropout(ctx, q, NAN, 0) == NULL);
  PolyTensor *identity = poly_tensor_dropout(ctx, q, 0.5, 0);
  ASSERT_TRUE(identity == q);
  poly_tensor_release(identity);
  ASSERT_TRUE(poly_tensor_sdpa(ctx, q, k, v, NULL, 0, 0, 0, 0) == NULL);
  ASSERT_TRUE(poly_tensor_sdpa(foreign, q, k, v, NULL, 0, 0, 1, 0) == NULL);
  poly_tensor_manual_seed(ctx, 11);
  PolyTensor *out = poly_tensor_sdpa(ctx, q, k, v, NULL, 0.25, 1, 1, 1);
  ASSERT_NOT_NULL(out);
  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, &out, 1, &realized), 0);
  poly_tensor_release(out);
  poly_tensor_release(q);
  poly_tensor_release(k);
  poly_tensor_release(v);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  PolyCtxStats stats = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  /* Only the context RNG seed/counter survive call-local owners. */
  ASSERT_INT_EQ(stats.tensor_records, 2);
  poly_tensor_manual_seed(ctx, 0);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_INT_EQ(stats.tensor_records, 0);
  poly_ctx_destroy(foreign);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, instance_linear_declares_params) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t xs[] = {2, 4};
  PolyTensor *x_tensor = poly_model_input(inst, "x", POLY_FLOAT32, xs, 2);
  ASSERT_NOT_NULL(x_tensor);

  PolyTensor *out_tensor = poly_model_linear(inst, "fc1", x_tensor, 4, 8, true);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_logical(out_tensor));
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out_tensor));
  ASSERT_INT_EQ(poly_tensor_uop_logical(out_tensor)->op, POLY_OP_ADD);
  ASSERT_INT_EQ(poly_tensor_uop_physical(out_tensor)->op, POLY_OP_ADD);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out_tensor), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out_tensor));
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  int wi = nn_param_index(inst, "fc1.weight");
  int bi = nn_param_index(inst, "fc1.bias");
  ASSERT_TRUE(wi >= 0);
  ASSERT_TRUE(bi >= 0);
  int64_t shape[8];
  ASSERT_INT_EQ(poly_model_param_shape(inst, wi, shape, 8), 2);
  ASSERT_INT_EQ(shape[0], 8);
  ASSERT_INT_EQ(shape[1], 4);
  ASSERT_TRUE(poly_model_param_trainable(inst, wi));
  ASSERT_INT_EQ(poly_model_param_shape(inst, bi, shape, 8), 1);
  ASSERT_INT_EQ(shape[0], 8);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, instance_linear_no_bias) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t xs[] = {1, 4};
  PolyTensor *x_tensor = poly_model_input(inst, "x", POLY_FLOAT32, xs, 2);
  ASSERT_NOT_NULL(x_tensor);

  PolyTensor *out_tensor = poly_model_linear(inst, "fc", x_tensor, 4, 2, false);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out_tensor));
  ASSERT_INT_EQ(poly_tensor_uop_physical(out_tensor)->op, POLY_OP_REDUCE);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out_tensor), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_TRUE(nn_param_index(inst, "fc.weight") >= 0);
  ASSERT_INT_EQ(nn_param_index(inst, "fc.bias"), -1);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, instance_linear_duplicate_prefix_rejected) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t xs[] = {1, 4};
  PolyTensor *x_tensor = poly_model_input(inst, "x", POLY_FLOAT32, xs, 2);
  ASSERT_NOT_NULL(x_tensor);
  ASSERT_NOT_NULL(poly_model_linear(inst, "shared", x_tensor, 4, 8, true));
  ASSERT_TRUE(poly_model_linear(inst, "shared", x_tensor, 4, 8, true) == NULL);
  PolyDiagnostic err_record;
  const PolyDiagnostic *err =
      poly_model_error_copy(inst, &err_record, sizeof(err_record)) >= 0 ? &err_record : NULL;
  ASSERT_TRUE(err && strstr(err->message, "duplicate binding") != NULL);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, nn_linear_e2e) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t xs[] = {1, 2};
  PolyTensor *x_tensor = poly_model_input(inst, "x", POLY_FLOAT32, xs, 2);
  ASSERT_NOT_NULL(x_tensor);

  PolyTensor *out_tensor = poly_model_linear(inst, "fc", x_tensor, 2, 3, true);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out_tensor));
  ASSERT_INT_EQ(poly_model_output(inst, "output", out_tensor), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  /* Set weights: W = [[1,0],[0,1],[1,1]], b = [0,0,0] */
  float *wd = poly_model_buf_data_named(inst, "fc.weight", NULL);
  float w_init[] = {1, 0, 0, 1, 1, 1};
  memcpy(wd, w_init, sizeof(w_init));

  float *bd = poly_model_buf_data_named(inst, "fc.bias", NULL);
  memset(bd, 0, 3 * sizeof(float));

  /* Execute: x = [2, 3], expect [2, 3, 5] */
  float x_data[] = {2.0f, 3.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_call(inst, "forward", io, 1), 0);

  float *od = poly_model_buf_data_named(inst, "output", NULL);
  ASSERT_FLOAT_EQ(od[0], 2.0f, 1e-5);
  ASSERT_FLOAT_EQ(od[1], 3.0f, 1e-5);
  ASSERT_FLOAT_EQ(od[2], 5.0f, 1e-5);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, instance_layernorm_declares_params) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t xs[] = {2, 4};
  PolyTensor *x_tensor = poly_model_input(inst, "x", POLY_FLOAT32, xs, 2);
  ASSERT_NOT_NULL(x_tensor);

  PolyTensor *out_tensor = poly_model_layernorm(inst, "ln", x_tensor, 4, 1e-5);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_logical(out_tensor));
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out_tensor));
  ASSERT_INT_EQ(poly_tensor_uop_logical(out_tensor)->op, POLY_OP_ADD);
  ASSERT_INT_EQ(poly_tensor_uop_physical(out_tensor)->op, POLY_OP_ADD);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out_tensor), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_TRUE(nn_param_index(inst, "ln.weight") >= 0);
  ASSERT_TRUE(nn_param_index(inst, "ln.bias") >= 0);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, instance_rmsnorm_declares_params) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t xs[] = {2, 4};
  PolyTensor *x_tensor = poly_model_input(inst, "x", POLY_FLOAT32, xs, 2);
  ASSERT_NOT_NULL(x_tensor);

  PolyTensor *out_tensor = poly_model_rmsnorm(inst, "rms", x_tensor, 4, 1e-6);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_logical(out_tensor));
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out_tensor));
  ASSERT_INT_EQ(poly_tensor_uop_logical(out_tensor)->op, POLY_OP_MUL);
  ASSERT_INT_EQ(poly_tensor_uop_physical(out_tensor)->op, POLY_OP_MUL);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out_tensor), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_TRUE(nn_param_index(inst, "rms.weight") >= 0);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, instance_embedding_declares_params) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t ts[] = {3};
  PolyTensor *tok_tensor = poly_model_input(inst, "tokens", POLY_INT32, ts, 1);
  ASSERT_NOT_NULL(tok_tensor);

  PolyTensor *out_tensor = poly_model_embedding(inst, "emb", tok_tensor, 100, 64);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_logical(out_tensor));
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out_tensor));
  ASSERT_INT_EQ(poly_tensor_uop_logical(out_tensor)->op, POLY_OP_REDUCE);
  ASSERT_INT_EQ(poly_tensor_uop_physical(out_tensor)->op, POLY_OP_REDUCE);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out_tensor), POLY_STATUS_OK);
  const char *inputs[] = {"tokens"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  int wi = nn_param_index(inst, "emb.weight");
  ASSERT_TRUE(wi >= 0);
  int64_t shape[8];
  ASSERT_INT_EQ(poly_model_param_shape(inst, wi, shape, 8), 2);
  ASSERT_INT_EQ(shape[0], 100);
  ASSERT_INT_EQ(shape[1], 64);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, embedding_cpu_schedule_reuses_table) {
  /* test/backend/test_nn.py:test_embedding_one_kernel counts only SINK
   * calls. GlobalCounters also counts the HOST input COPY on each call. */
  int old_noopt = poly_get_noopt();
  for (int noopt = 0; noopt <= 1; noopt++) {
    poly_set_noopt(noopt);
    PolyCtx *ctx = poly_ctx_new();
    PolyTensor *zeros = poly_tensor_full_from_value(
        ctx, poly_uop_full(ctx, (int64_t[]){20, 30}, 2, 0), (int64_t[]){20, 30}, 2, POLY_DEVICE_CPU,
        POLY_FLOAT32, true, true
    );
    PolyTensor *table = poly_tensor_contiguous(ctx, zeros);
    ASSERT_NOT_NULL(table);
    int32_t tokens[2][9] = {{1, 5, 9, 11, 12, 19, 8, 1}, {1, 2, 3, 4, 5, 6, 7, 8, 9}};
    poly_ctx_reset_counters(ctx);
    for (int step = 0; step < 2; step++) {
      int64_t shape[] = {step ? 3 : 2, step ? 3 : 4};
      int count = step ? 9 : 8;
      PolyTensor *host =
          poly_tensor_from_host(ctx, tokens[step], count * sizeof(int32_t), POLY_INT32, shape, 2);
      PolyTensor *indices = poly_tensor_to_device(ctx, host, POLY_DEVICE_CPU);
      PolyTensor *result = poly_tensor_embedding_apply(ctx, indices, table);
      ASSERT_NOT_NULL(result);
      PolyUOp *root = result->uop_physical, *realized = NULL;
      PolyVarBinding *bindings = NULL;
      int n_bindings = 0;
      PolyUOp *linear = poly_linear_with_vars(ctx, &root, 1, &realized, &bindings, &n_bindings);
      ASSERT_NOT_NULL(linear);
      int kernels = 0, copies = 0;
      for (int i = 0; i < linear->n_src; i++) {
        kernels += linear->src[i]->src[0]->op == POLY_OP_SINK;
        copies += linear->src[i]->src[0]->op == POLY_OP_COPY;
      }
      free(bindings);
      ASSERT_INT_EQ(kernels, step ? 1 : 2);
      ASSERT_INT_EQ(copies, 1);
      ASSERT_NOT_NULL(poly_compile_linear(ctx, linear, 0));
      /* Use ordinary Tensor realization for live-table publication; do not
       * manually transplant raw scheduler outputs into frontend handles. */
      PolyTensor *output = NULL;
      ASSERT_INT_EQ(poly_realize_tensors(ctx, &result, 1, &output), 0);
      float values[9 * 30];
      ASSERT_INT_EQ(
          poly_buffer_read(
              ctx, poly_uop_buffer(ctx, output->uop_physical), values, count * 30 * sizeof(float)
          ),
          0
      );
      for (int i = 0; i < count * 30; i++)
        ASSERT_FLOAT_EQ(values[i], 0, 0);
    }
    PolyCtxStats stats;
    ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
    ASSERT_TRUE(stats.kernel_count == 5);
    /* Pinned NOOPT=1 also reports51, so its upstream <=0 assertion is a
     * reference failure. Preserve the measured value, not that false oracle. */
    ASSERT_TRUE(stats.global_ops == 51);
    poly_ctx_destroy(ctx);
  }
  poly_set_noopt(old_noopt);
  PASS();
}

TEST(nn, embedding_e2e) {
  PolyCtx *ctx = poly_ctx_new();

  /* table: (4, 3) weight matrix */
  PolyUOp *table_buf = poly_uop_buffer_f32(ctx, 12);
  int64_t table_shape[] = {4, 3};
  PolyUOp *table = poly_uop_reshape(ctx, table_buf, table_shape, 2);

  /* indices: (2,) tokens */
  PolyUOp *idx_buf = poly_test_buffer(ctx, POLY_INT32, 2);
  int64_t idx_shape[] = {2};
  PolyUOp *indices = poly_uop_reshape(ctx, idx_buf, idx_shape, 1);

  PolyUOp *result = poly_uop_embedding_apply(ctx, indices, table);
  ASSERT_NOT_NULL(result);

  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 6);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, result);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  float table_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  int32_t idx_data[] = {0, 2};
  float out_data[6] = {0};

  /* poly_uop_gather internally creates an arange const buffer --
   * const_registry fallback in build_slot_data_from_bindings should bind it */
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(out_buf, out_data),
      POLY_TEST_HOST_VIEW(idx_buf, idx_data),
      POLY_TEST_HOST_VIEW(table_buf, table_data),
  };
  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);

  fprintf(
      stderr, "  embedding out: [%.1f %.1f %.1f | %.1f %.1f %.1f]\n", out_data[0], out_data[1],
      out_data[2], out_data[3], out_data[4], out_data[5]
  );
  ASSERT_FLOAT_EQ(out_data[0], 1.0f, 1e-4);
  ASSERT_FLOAT_EQ(out_data[1], 2.0f, 1e-4);
  ASSERT_FLOAT_EQ(out_data[2], 3.0f, 1e-4);
  ASSERT_FLOAT_EQ(out_data[3], 7.0f, 1e-4);
  ASSERT_FLOAT_EQ(out_data[4], 8.0f, 1e-4);
  ASSERT_FLOAT_EQ(out_data[5], 9.0f, 1e-4);

  poly_ctx_destroy(ctx);
  PASS();
}

/* Existing composed op tests (kept, no PolyTensor dependency) */

TEST(nn, matmul_invalid_shape_returns_null) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 4), (int64_t[]){2, 2}, 2);
  PolyUOp *b = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 3), (int64_t[]){1, 3}, 2);

  PolyUOp *r = poly_uop_dot(ctx, a, b);

  ASSERT_TRUE(r == NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, matmul_broadcast_batch_numeric) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a_buf = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *b_buf = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *a = poly_uop_reshape(ctx, a_buf, (int64_t[]){2, 2, 2}, 3);
  PolyUOp *b = poly_uop_reshape(ctx, b_buf, (int64_t[]){1, 2, 2}, 3);

  PolyUOp *r = poly_uop_dot(ctx, a, b);
  ASSERT_NOT_NULL(r);
  PolyShape s = poly_uop_max_shape(ctx, r);
  ASSERT_INT_EQ(s.ndim, 3);
  ASSERT_INT_EQ(s.dims[0], 2);
  ASSERT_INT_EQ(s.dims[1], 2);
  ASSERT_INT_EQ(s.dims[2], 2);
  if (s.dims) free(s.dims);

  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, r);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  float a_data[] = {1, 2, 3, 4, 5, 6, 7, 8};
  float b_data[] = {1, 10, 100, 1000};
  float out_data[8] = {0};
  float expected[] = {201, 2010, 403, 4030, 605, 6050, 807, 8070};
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(a_buf, a_data),
      POLY_TEST_HOST_VIEW(b_buf, b_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };

  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);
  for (int i = 0; i < 8; i++)
    ASSERT_FLOAT_EQ(out_data[i], expected[i], 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, matmul_64x64_upcast_lane_e2e) {
  PolyCtx *ctx = poly_ctx_new();
  const int N = 64;
  PolyUOp *a_buf = poly_uop_buffer_f32(ctx, N * N);
  PolyUOp *b_buf = poly_uop_buffer_f32(ctx, N * N);
  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, N * N);
  PolyUOp *a = poly_uop_reshape(ctx, a_buf, (int64_t[]){N, N}, 2);
  PolyUOp *b = poly_uop_reshape(ctx, b_buf, (int64_t[]){N, N}, 2);

  PolyUOp *r = poly_uop_dot(ctx, a, b);
  ASSERT_NOT_NULL(r);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out_buf, r));

  float *a_data = calloc((size_t)N * (size_t)N, sizeof(float));
  float *b_data = calloc((size_t)N * (size_t)N, sizeof(float));
  float *out_data = calloc((size_t)N * (size_t)N, sizeof(float));
  ASSERT_NOT_NULL(a_data);
  ASSERT_NOT_NULL(b_data);
  ASSERT_NOT_NULL(out_data);

  for (int i = 0; i < N * N; i++) {
    a_data[i] = (float)((i * 13) % 37 - 18) * 0.03125f;
    b_data[i] = (float)((i * 17) % 41 - 20) * 0.015625f;
  }

  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(a_buf, a_data),
      POLY_TEST_HOST_VIEW(b_buf, b_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };
  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);

  /* 64x64 triggers tinygrad's CPU upcast+unroll matmul path. This catches
   * register-lane aliasing where four accumulators are broadcast across the
   * output vector instead of reading the sixteen distinct accumulator slots. */
  for (int row = 0; row < N; row++) {
    for (int col = 0; col < N; col++) {
      double expected = 0.0;
      for (int k = 0; k < N; k++)
        expected += (double)a_data[row * N + k] * (double)b_data[k * N + col];
      ASSERT_FLOAT_EQ(out_data[row * N + col], (float)expected, 1e-4f);
    }
  }

  free(a_data);
  free(b_data);
  free(out_data);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, matmul_invalid_broadcast_returns_null) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 24), (int64_t[]){2, 3, 4}, 3);
  PolyUOp *b = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 120), (int64_t[]){5, 4, 6}, 3);

  PolyUOp *r = poly_uop_dot(ctx, a, b);

  ASSERT_TRUE(r == NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, tensor_losses_shared_roots_and_ownership) {
  PolyCtx *ctx = poly_ctx_new(), *other = poly_ctx_new();
  for (int policy = 0; policy < 3; policy++) {
    poly_ctx_set_logical_policy(ctx, policy);
    PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 3}, 2, POLY_DEVICE_CPU);
    PolyTensor *y = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 3}, 2, POLY_DEVICE_CPU);
    PolyTensor *foreign =
        poly_tensor_empty(other, POLY_FLOAT32, (int64_t[]){2, 3}, 2, POLY_DEVICE_CPU);
    ASSERT_NOT_NULL(x);
    ASSERT_NOT_NULL(y);
    ASSERT_NOT_NULL(foreign);
    ASSERT_TRUE(poly_tensor_cross_entropy(ctx, x, foreign, 1, 2, 0) == NULL);
    ASSERT_TRUE(poly_tensor_mse_loss(ctx, x, foreign) == NULL);
    ASSERT_TRUE(poly_tensor_cross_entropy(ctx, x, y, 1, 3, 0) == NULL);
    ASSERT_TRUE(poly_tensor_cross_entropy(ctx, x, y, 1, 2, NAN) == NULL);
    PolyTensor *ce = poly_tensor_cross_entropy(ctx, x, y, 1, 2, 0);
    PolyTensor *mse = poly_tensor_mse_loss(ctx, x, y);
    ASSERT_NOT_NULL(ce);
    ASSERT_NOT_NULL(mse);
    ASSERT_TRUE(
        poly_tensor_uop_physical(ce) ==
        poly_uop_cross_entropy(ctx, poly_tensor_uop_physical(x), poly_tensor_uop_physical(y), 1)
    );
    ASSERT_TRUE(
        poly_tensor_uop_physical(mse) ==
        poly_uop_mse_loss(ctx, poly_tensor_uop_physical(x), poly_tensor_uop_physical(y))
    );
    ASSERT_TRUE((poly_tensor_uop_logical(ce) != NULL) == (policy != POLY_LOGICAL_NEVER));
    ASSERT_TRUE((poly_tensor_uop_logical(mse) != NULL) == (policy != POLY_LOGICAL_NEVER));
    poly_tensor_release(ce);
    poly_tensor_release(mse);
    poly_tensor_release(foreign);
    poly_tensor_release(y);
    poly_tensor_release(x);
  }
  poly_ctx_destroy(other);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cross_entropy_sparse_targets) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *logits_buf = poly_uop_buffer_f32(ctx, 6);
  PolyUOp *target_buf = poly_test_buffer(ctx, POLY_INT32, 2);
  PolyUOp *logits = poly_uop_reshape(ctx, logits_buf, (int64_t[]){2, 3}, 2);
  PolyUOp *target = poly_uop_reshape(ctx, target_buf, (int64_t[]){2}, 1);

  /* Pinned _one_hot_along_dim rejects floating class indices; do not restore
   * the old silent float-to-int conversion in the C loss helper. */
  ASSERT_TRUE(
      poly_uop_cross_entropy(ctx, logits, poly_uop_cast(ctx, target, POLY_FLOAT32), 1) == NULL
  );
  PolyUOp *loss = poly_uop_cross_entropy(ctx, logits, target, 1);
  ASSERT_NOT_NULL(loss);

  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, loss);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  float logits_data[] = {0, 0, 0, 0, 0, 0};
  int32_t target_data[] = {0, 2};
  float out_data[] = {0};
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(logits_buf, logits_data),
      POLY_TEST_HOST_VIEW(target_buf, target_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };

  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_FLOAT_EQ(out_data[0], logf(3.0f), 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cross_entropy_dense_targets) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *logits_buf = poly_uop_buffer_f32(ctx, 6);
  PolyUOp *target_buf = poly_uop_buffer_f32(ctx, 6);
  PolyUOp *logits = poly_uop_reshape(ctx, logits_buf, (int64_t[]){2, 3}, 2);
  PolyUOp *target = poly_uop_reshape(ctx, target_buf, (int64_t[]){2, 3}, 2);

  PolyUOp *loss = poly_uop_cross_entropy(ctx, logits, target, 1);
  ASSERT_NOT_NULL(loss);

  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, loss);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  float logits_data[] = {0, 0, 0, 0, 0, 0};
  float target_data[] = {1, 0, 0, 0, 0, 1};
  float out_data[] = {0};
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(logits_buf, logits_data),
      POLY_TEST_HOST_VIEW(target_buf, target_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };

  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_FLOAT_EQ(out_data[0], logf(3.0f), 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cross_entropy_sparse_targets_non_last_axis) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *logits_buf = poly_uop_buffer_f32(ctx, 12);
  PolyUOp *target_buf = poly_test_buffer(ctx, POLY_INT32, 4);
  PolyUOp *logits = poly_uop_reshape(ctx, logits_buf, (int64_t[]){2, 3, 2}, 3);
  PolyUOp *target = poly_uop_reshape(ctx, target_buf, (int64_t[]){2, 2}, 2);

  PolyUOp *loss = poly_uop_cross_entropy(ctx, logits, target, -2);
  ASSERT_NOT_NULL(loss);

  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, loss);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  float logits_data[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  int32_t target_data[] = {0, 2, 1, 0};
  float out_data[] = {0};
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(logits_buf, logits_data),
      POLY_TEST_HOST_VIEW(target_buf, target_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };

  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_FLOAT_EQ(out_data[0], logf(3.0f), 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cross_entropy_dense_targets_non_last_axis) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *logits_buf = poly_uop_buffer_f32(ctx, 12);
  PolyUOp *target_buf = poly_uop_buffer_f32(ctx, 12);
  PolyUOp *logits = poly_uop_reshape(ctx, logits_buf, (int64_t[]){2, 3, 2}, 3);
  PolyUOp *target = poly_uop_reshape(ctx, target_buf, (int64_t[]){2, 3, 2}, 3);

  PolyUOp *loss = poly_uop_cross_entropy(ctx, logits, target, 1);
  ASSERT_NOT_NULL(loss);

  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, loss);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  float logits_data[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  float target_data[] = {
      1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0,
  };
  float out_data[] = {0};
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(logits_buf, logits_data),
      POLY_TEST_HOST_VIEW(target_buf, target_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };

  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_FLOAT_EQ(out_data[0], logf(3.0f), 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, cross_entropy_invalid_shape_returns_null) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *logits = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 6), (int64_t[]){2, 3}, 2);
  PolyUOp *target = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 4), (int64_t[]){2, 2}, 2);

  PolyUOp *loss = poly_uop_cross_entropy(ctx, logits, target, 1);

  ASSERT_TRUE(loss == NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, log_softmax_non_last_axis_flat_buffer) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x_buf = poly_uop_buffer_f32(ctx, 12);
  PolyUOp *x = poly_uop_reshape(ctx, x_buf, (int64_t[]){2, 3, 2}, 3);

  PolyUOp *y = poly_uop_log_softmax(ctx, x, 1);
  ASSERT_NOT_NULL(y);

  PolyUOp *out_buf = poly_uop_buffer_f32(ctx, 12);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, y);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  float x_data[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  float out_data[12] = {0};
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(x_buf, x_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };

  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 2);
  ASSERT_INT_EQ(ret, 0);
  for (int i = 0; i < 12; i++)
    ASSERT_FLOAT_EQ(out_data[i], -logf(3.0f), 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, layernorm_non_last_axis) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t xs[] = {2, 3, 2};
  PolyUOp *x_buf = poly_test_buffer(ctx, POLY_FLOAT32, 12);
  PolyUOp *x = poly_uop_reshape(ctx, x_buf, xs, 3);

  PolyUOp *y = poly_uop_layernorm_apply(ctx, x, NULL, NULL, 1, 1e-5);
  ASSERT_NOT_NULL(y);
  PolyShape s = poly_uop_max_shape(ctx, y);
  ASSERT_INT_EQ(s.ndim, 3);
  ASSERT_INT_EQ(s.dims[0], 2);
  ASSERT_INT_EQ(s.dims[1], 3);
  ASSERT_INT_EQ(s.dims[2], 2);
  if (s.dims) free(s.dims);

  PolyUOp *out_buf = poly_test_buffer(ctx, POLY_FLOAT32, 12);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out_buf, y);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  /* All-zero input → layernorm output is 0/0 → NaN, but 0-0=0 so var=0.
   * Actually: (0-0)/sqrt(0+eps) = 0. Output should be 0. */
  float x_data[12] = {0};
  float out_data[12] = {0};
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(x_buf, x_data),
      POLY_TEST_HOST_VIEW(out_buf, out_data),
  };
  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 2);
  ASSERT_INT_EQ(ret, 0);

  for (int i = 0; i < 12; i++)
    ASSERT_FLOAT_EQ(out_data[i], 0.0f, 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, threefry_reference_vector_cpu) {
  /* Low words of the pinned packed-uint64 threefry2x32 primitive:
   * key0=1337, key1=0, x0=counters 0..19, x1=0.
   * uint32 inputs must widen before THREEFRY, not request a uint32 opcode. */
  const uint32_t ref[20] = {2732499619u, 3322027265u, 2482432314u, 3871860445u, 3571867126u,
                            3019569655u, 2459680734u, 2731866067u, 986922480u,  1616040745u,
                            4238711754u, 3594775990u, 3046419939u, 3519108299u, 586160567u,
                            3928687287u, 4074505382u, 4210472430u, 4094881238u, 3306411770u};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *counter = poly_test_buffer(ctx, POLY_UINT32, 20);
  PolyUOp *key = poly_test_buffer(ctx, POLY_UINT32, 20);
  PolyUOp *out = poly_test_buffer(ctx, POLY_UINT32, 20);
  PolyUOp *thr = poly_uop2(
      ctx, POLY_OP_THREEFRY, POLY_UINT64, poly_uop_cast(ctx, counter, POLY_UINT64),
      poly_uop_cast(ctx, key, POLY_UINT64), poly_arg_none()
  );
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_test_store_to_buffer(ctx, out, poly_uop_cast(ctx, thr, POLY_UINT32))
  );

  uint32_t counter_data[20], key_data[20], out_data[20];
  for (int i = 0; i < 20; i++) {
    counter_data[i] = (uint32_t)i;
    key_data[i] = 1337u;
    out_data[i] = 0u;
  }
  PolyTestBufferView binds[3] = {
      POLY_TEST_HOST_VIEW(counter, counter_data), POLY_TEST_HOST_VIEW(key, key_data),
      POLY_TEST_HOST_VIEW(out, out_data)};
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 3), 0);
  for (int i = 0; i < 20; i++)
    ASSERT_INT_EQ((int)out_data[i], (int)ref[i]);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, threefry_reference_vector_uint64_cpu) {
  /* Reference from JAX threefry2x32 primitive with packed uint64 lanes:
   * x = (x1<<32)|x0 with x0=0..19, x1=0
   * key = (key1<<32)|key0 with key0=1337, key1=0 */
  const uint64_t ref[20] = {
      2091981003842036387ull,  7289724007706926337ull,  5665610599518103866ull,
      1710967476831381213ull,  10223482319493553654ull, 17028600460329286135ull,
      17124603982541209566ull, 3105577853879908307ull,  2086892522412654064ull,
      3335679299718140713ull,  16051258882154404810ull, 6689751810128997814ull,
      14143017499898457571ull, 15433975895207007435ull, 585627789352245687ull,
      6751685475094430391ull,  13535415641566872742ull, 11824248585908041198ull,
      12094218887010381270ull, 17901838715724224250ull};

  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *counter = poly_test_buffer(ctx, POLY_UINT64, 20);
  PolyUOp *key = poly_test_buffer(ctx, POLY_UINT64, 20);
  PolyUOp *out = poly_test_buffer(ctx, POLY_UINT64, 20);
  PolyUOp *thr = poly_uop2(ctx, POLY_OP_THREEFRY, POLY_UINT64, counter, key, poly_arg_none());
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, thr));

  uint64_t counter_data[20], key_data[20], out_data[20];
  for (int i = 0; i < 20; i++) {
    counter_data[i] = (uint64_t)i;
    key_data[i] = 1337ull;
    out_data[i] = 0ull;
  }
  PolyTestBufferView binds[3] = {
      POLY_TEST_HOST_VIEW(counter, counter_data), POLY_TEST_HOST_VIEW(key, key_data),
      POLY_TEST_HOST_VIEW(out, out_data)};
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 3), 0);
  for (int i = 0; i < 20; i++) {
    if (out_data[i] != ref[i]) {
      FAIL(
          "out_data[%d]=%llu expected %llu", i, (unsigned long long)out_data[i],
          (unsigned long long)ref[i]
      );
    }
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, frontend_randn_stats_and_determinism) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[1] = {2048};
  PolyUOp *rn = poly_uop_randn(ctx, shape, 1, 2026u);
  ASSERT_NOT_NULL(rn);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 2048);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, rn));

  float *a = calloc(2048, sizeof(float));
  float *b = calloc(2048, sizeof(float));
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(out, a);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);
  bind.handle.ptr = b;
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);

  double mean = 0.0, var = 0.0;
  for (int i = 0; i < 2048; i++) {
    mean += a[i];
    ASSERT_FLOAT_EQ(a[i], b[i], 1e-7); /* deterministic replay */
  }
  mean /= 2048.0;
  for (int i = 0; i < 2048; i++) {
    double d = (double)a[i] - mean;
    var += d * d;
  }
  var /= 2048.0;
  ASSERT_TRUE(fabs(mean) < 0.1);
  ASSERT_TRUE(fabs(var - 1.0) < 0.2);

  free(a);
  free(b);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, frontend_creation_helpers) {
  PolyCtx *ctx = poly_ctx_new();

  /* arange(0,5,1) sum = 10 */
  PolyUOp *ar = poly_uop_arange(ctx, 0.0, 5.0, 1.0);
  ASSERT_NOT_NULL(ar);
  PolyUOp *ar_sum = poly_uop_sum_reduce(ctx, ar, 0, 0);
  PolyUOp *buf0 = poly_uop_buffer_f32(ctx, 1);

  float ar_out[1] = {0};
  PolyTestBufferView b0 = POLY_TEST_HOST_VIEW(buf0, ar_out);
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, buf0, ar_sum)), &b0, 1
      ),
      0
  );
  ASSERT_FLOAT_EQ(ar_out[0], 10.0f, 1e-5);

  /* eye(3) has trace/sum 3 */
  PolyUOp *eye = poly_uop_eye(ctx, 3);
  ASSERT_NOT_NULL(eye);
  PolyUOp *r1 = poly_uop_sum_reduce(ctx, eye, 1, 1);
  PolyUOp *r2 = poly_uop_sum_reduce(ctx, r1, 0, 0);
  PolyUOp *buf1 = poly_uop_buffer_f32(ctx, 1);
  float eye_out[1] = {0};
  PolyTestBufferView b1 = POLY_TEST_HOST_VIEW(buf1, eye_out);
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, buf1, r2)), &b1, 1
      ),
      0
  );
  ASSERT_FLOAT_EQ(eye_out[0], 3.0f, 1e-5);

  /* tril/triu on ones(3,3): both sums are 6 */
  int64_t e_shape[2] = {3, 3};
  PolyUOp *ones = poly_uop_full(ctx, e_shape, 2, 1.0);
  ASSERT_NOT_NULL(ones);
  PolyUOp *tl = poly_uop_tril(ctx, ones, 0);
  PolyUOp *tu = poly_uop_triu(ctx, ones, 0);
  ASSERT_NOT_NULL(tl);
  ASSERT_NOT_NULL(tu);
  PolyUOp *tl_s = poly_uop_sum_reduce(ctx, poly_uop_sum_reduce(ctx, tl, 1, 1), 0, 0);
  PolyUOp *tu_s = poly_uop_sum_reduce(ctx, poly_uop_sum_reduce(ctx, tu, 1, 1), 0, 0);
  PolyUOp *buf2 = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *buf3 = poly_uop_buffer_f32(ctx, 1);
  float tri_out[2] = {0, 0};
  PolyUOp *sink = poly_uop_sink_n(
      ctx, (PolyUOp *[]){poly_uop_store_val(ctx, buf2, tl_s), poly_uop_store_val(ctx, buf3, tu_s)},
      2
  );
  PolyTestBufferView binds[2] = {
      POLY_TEST_HOST_VIEW(buf2, &tri_out[0]), POLY_TEST_HOST_VIEW(buf3, &tri_out[1])};
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 2), 0);
  ASSERT_FLOAT_EQ(tri_out[0], 6.0f, 1e-5);
  ASSERT_FLOAT_EQ(tri_out[1], 6.0f, 1e-5);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, frontend_math_wrappers_and_lgamma_grad) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f32(ctx, 1);

  /* Forward checks: log1p/expm1 */
  PolyUOp *y1 = poly_uop_log1p(ctx, x);
  PolyUOp *y2 = poly_uop_expm1(ctx, x);
  PolyUOp *o1 = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *o2 = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *sink = poly_uop_sink_n(
      ctx,
      (PolyUOp *[]){
          poly_uop_store_val(ctx, o1, y1),
          poly_uop_store_val(ctx, o2, y2),
      },
      2
  );
  float xv[1] = {0.2f}, out1[1] = {0}, out2[1] = {0};
  PolyTestBufferView binds[3] = {
      POLY_TEST_HOST_VIEW(x, xv), POLY_TEST_HOST_VIEW(o1, out1), POLY_TEST_HOST_VIEW(o2, out2)};
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 3), 0);
  ASSERT_FLOAT_EQ(out1[0], log1pf(0.2f), 5e-3f);
  ASSERT_FLOAT_EQ(out2[0], expm1f(0.2f), 5e-3f);

  /* lgamma gradient check through direct autograd + realize. */
  PolyUOp *lg = poly_uop_lgamma(ctx, x);
  int64_t axes[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, lg, axes, 1);
  PolyUOp *grad = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(grad);

  float xin[1] = {3.2f}, lout[1] = {0}, gout[1] = {0};
  PolyUOp *loss_out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *grad_out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *grad_sink = poly_uop_sink_n(
      ctx,
      (PolyUOp *[]){
          poly_uop_store_val(ctx, loss_out, loss),
          poly_uop_store_val(ctx, grad_out, grad),
      },
      2
  );
  PolyTestBufferView grad_bindings[] = {
      POLY_TEST_HOST_VIEW(x, xin),
      POLY_TEST_HOST_VIEW(loss_out, lout),
      POLY_TEST_HOST_VIEW(grad_out, gout),
  };
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, grad_sink, grad_bindings, 3), 0);
  ASSERT_FLOAT_EQ(lout[0], (float)lgamma(3.2), 5e-3f);
  double h = 1e-4;
  double fd = (lgamma(3.2 + h) - lgamma(3.2 - h)) / (2.0 * h);
  ASSERT_FLOAT_EQ(gout[0], (float)fd, 5e-2f);

  poly_ctx_destroy(ctx);
  PASS();
}

/* Special math correctness tests (baked reference constants) */

/* Helper: compile a scalar f32 function, evaluate at given input, return output */
static float eval_scalar_f32(PolyUOp *(*fn)(PolyCtx *, PolyUOp *), float xval) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *y = fn(ctx, x);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y));
  float inv = xval, result = 0;
  PolyTestBufferView binds[] = {POLY_TEST_HOST_VIEW(x, &inv), POLY_TEST_HOST_VIEW(out, &result)};
  int rc = poly_test_realize_buffer_views(ctx, sink, binds, 2);
  poly_ctx_destroy(ctx);
  return (rc == 0) ? result : NAN;
}

/* Helper: compile a scalar f64 function, evaluate at given input, return output */
static double eval_scalar_f64(PolyUOp *(*fn)(PolyCtx *, PolyUOp *), double xval) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f64(ctx, 1);
  PolyUOp *y = fn(ctx, x);
  PolyUOp *out = poly_uop_buffer_f64(ctx, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y));
  double inv = xval, result = 0.0;
  PolyTestBufferView binds[] = {POLY_TEST_HOST_VIEW(x, &inv), POLY_TEST_HOST_VIEW(out, &result)};
  int rc = poly_test_realize_buffer_views(ctx, sink, binds, 2);
  poly_ctx_destroy(ctx);
  return (rc == 0) ? result : (double)NAN;
}

static double eval_derivative_f64(PolyUOp *(*fn)(PolyCtx *, PolyUOp *), double value, int order) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f64(ctx, 1), *y = fn(ctx, x);
  for (int i = 0; y && i < order; i++)
    y = poly_uop_grad(ctx, y, x);
  double result = NAN;
  if (y) {
    PolyUOp *out = poly_uop_buffer_f64(ctx, 1);
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(x, &value), POLY_TEST_HOST_VIEW(out, &result)};
    if (poly_test_realize_buffer_views(
            ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 2
        ))
      result = NAN;
  }
  poly_ctx_destroy(ctx);
  return result;
}

TEST(nn, special_math_logaddexp_integral_inputs) {
  PolyDType types[] = {POLY_UINT8, POLY_INT8};
  uint8_t left[][4] = {{0, 1, 254, 255}, {128, 255, 0, 1}};
  uint8_t right[][4] = {{1, 0, 255, 254}, {127, 1, 1, 0}};
  for (int t = 0; t < 2; t++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *a = poly_test_buffer(ctx, types[t], 4);
    PolyUOp *b = poly_test_buffer(ctx, types[t], 4);
    PolyUOp *y = poly_uop_logaddexp(ctx, a, b);
    PolyUOp *promoted = poly_uop_logaddexp(
        ctx, poly_uop_cast(ctx, a, POLY_FLOAT32), poly_uop_cast(ctx, b, POLY_FLOAT32)
    );
    bool same_graph = y && y == promoted;
    PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
    float values[4] = {0};
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(a, left[t]), POLY_TEST_HOST_VIEW(b, right[t]),
        POLY_TEST_HOST_VIEW(out, values)};
    int rc = poly_test_realize_buffer_views(
        ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    for (int i = 0; i < 4; i++) {
      double x = t ? (int8_t)left[t][i] : left[t][i];
      double z = t ? (int8_t)right[t][i] : right[t][i];
      double expected = fmax(x, z) + log1p(exp(-fabs(x - z)));
      ASSERT_TRUE(fabs(values[i] / expected - 1) < 2e-6);
    }
    ASSERT_TRUE(same_graph);
  }
  PASS();
}

TEST(nn, special_math_logsigmoid_integral_inputs) {
  PolyDType types[] = {POLY_BOOL, POLY_UINT8, POLY_INT8};
  uint8_t inputs[][4] = {{0, 1, 0, 1}, {0, 1, 254, 255}, {128, 255, 0, 1}};
  for (int t = 0; t < 3; t++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *x = poly_test_buffer(ctx, types[t], 4);
    PolyUOp *y = poly_uop_logsigmoid(ctx, x);
    bool same_graph = y && y == poly_uop_logsigmoid(ctx, poly_uop_cast(ctx, x, POLY_FLOAT32));
    PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
    float values[4] = {0};
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(x, inputs[t]), POLY_TEST_HOST_VIEW(out, values)};
    int rc = poly_test_realize_buffer_views(
        ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 2
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_TRUE(same_graph);
    for (int i = 0; i < 4; i++) {
      double v = t == 2 ? (int8_t)inputs[t][i] : inputs[t][i];
      float expected = (float)(-fmax(-v, 0) - log1p(exp(-fabs(v))));
      ASSERT_TRUE(fabs(values[i] - expected) <= fabs(expected) * 2e-6);
    }
  }
  PASS();
}

TEST(nn, special_math_logsigmoid_tails) {
  for (int i = 0; i < 2; i++) {
    double x = i ? 60 : 30, expected = -log1p(exp(-x));
    ASSERT_TRUE(fabs(eval_scalar_f32(poly_uop_logsigmoid, (float)x) / expected - 1) < 1e-5);
    ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_logsigmoid, x) / expected - 1) < 3e-13);
  }
  PASS();
}

TEST(nn, special_math_bce_logits_integral_inputs) {
  PolyDType types[] = {POLY_BOOL, POLY_UINT8, POLY_INT8};
  uint8_t inputs[][4] = {{1, 1, 0, 0}, {1, 1, 255, 255}, {128, 128, 1, 1}};
  float labels[] = {0, 1, 0, 1}, weights[] = {.5f, 3, .5f, 3};
  for (int t = 0; t < 3; t++) {
    for (int weighted = 0; weighted < 2; weighted++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *x = poly_test_buffer(ctx, types[t], 4);
      PolyUOp *target = poly_uop_buffer_f32(ctx, 4), *weight = poly_uop_buffer_f32(ctx, 4);
      PolyUOp *w = weighted ? weight : NULL;
      PolyUOp *y = poly_uop_binary_crossentropy_logits(ctx, x, target, w, 0);
      bool same_graph = y && y == poly_uop_binary_crossentropy_logits(
                                      ctx, poly_uop_cast(ctx, x, POLY_FLOAT32), target, w, 0
                                  );
      PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
      float values[4] = {0};
      PolyTestBufferView binds[] = {
          POLY_TEST_HOST_VIEW(x, inputs[t]), POLY_TEST_HOST_VIEW(target, labels),
          POLY_TEST_HOST_VIEW(out, values), POLY_TEST_HOST_VIEW(weight, weights)};
      int rc = poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, weighted ? 4 : 3
      );
      poly_ctx_destroy(ctx);
      ASSERT_INT_EQ(rc, 0);
      ASSERT_TRUE(same_graph);
      for (int i = 0; i < 4; i++) {
        double v = t == 2 ? (int8_t)inputs[t][i] : inputs[t][i];
        double z = labels[i] ? -v : v;
        float expected =
            (float)((fmax(z, 0) + log1p(exp(-fabs(z)))) * (weighted && labels[i] ? weights[i] : 1));
        ASSERT_TRUE(fabs(values[i] - expected) <= fabs(expected) * 2e-6);
      }
    }
  }
  PASS();
}

TEST(nn, binary_crossentropy_saturated_probabilities) {
  /* Evaluate loss and derivative together. A masked log(0) can still
   * produce 0/0 during backward, even when the loss itself is finite. */
  float p[] = {0, 1, .25f, .75f}, labels[] = {0, 1, .5f, .25f};
  float loss[4], grad[4];
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f32(ctx, 4), *y = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *bce = poly_uop_binary_crossentropy(ctx, x, y, 0);
  ASSERT_TRUE(bce && bce->op == POLY_OP_NOOP && bce->n_src == 5);
  PolyUOp *g = poly_uop_grad(ctx, poly_uop_binary_crossentropy(ctx, x, y, 1), x);
  int n = 0, divisions = 0, logs = 0, barriers = 0;
  PolyUOp **nodes = poly_uop_toposort_alloc(ctx, g, &n);
  for (int i = 0; i < n; i++) {
    divisions += nodes[i]->op == POLY_OP_FDIV;
    logs += nodes[i]->op == POLY_OP_LOG2;
    barriers += nodes[i]->op == POLY_OP_CONTIGUOUS_BACKWARD;
  }
  poly_uop_toposort_free(nodes);
  ASSERT_INT_EQ(divisions, 1);
  ASSERT_INT_EQ(logs + barriers, 0);
  PolyUOp *v = poly_uop_buffer_f32(ctx, 4), *d = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *stores[] = {
      poly_test_store_to_buffer(ctx, v, bce), poly_test_store_to_buffer(ctx, d, g)};
  PolyTestBufferView binds[] = {
      POLY_TEST_HOST_VIEW(x, p), POLY_TEST_HOST_VIEW(y, labels), POLY_TEST_HOST_VIEW(v, loss),
      POLY_TEST_HOST_VIEW(d, grad)};
  int rc = poly_test_realize_buffer_views(ctx, poly_uop_sink(ctx, stores, 2), binds, 4);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(rc, 0);
  for (int i = 0; i < 4; i++) {
    double want = i < 2 ? 0 : -labels[i] * log(p[i]) - (1 - labels[i]) * log1p(-p[i]);
    double slope = i < 2 ? 1 - 2 * p[i] : (p[i] - labels[i]) / (p[i] * (1 - p[i]));
    ASSERT_TRUE(fabs(loss[i] - want) < 1e-6);
    ASSERT_TRUE(fabs(grad[i] - slope) < 1e-6);
  }
  PASS();
}

TEST(nn, binary_crossentropy_half_gradient_range) {
  /* Dividing the loss by four makes -1/p fit for p = 2^-17. */
  uint16_t p[] = {0x0020, 0x0080, 0x0200, 0x3c00}, full[4], mean[4];
  float labels[] = {1, 1, 1, 1}, loss[4];
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT16, 4), *y = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *bce = poly_uop_binary_crossentropy(ctx, x, y, 0);
  PolyUOp *g = poly_uop_grad(ctx, poly_uop_binary_crossentropy(ctx, x, y, 1), x);
  PolyUOp *h = poly_uop_grad(ctx, poly_uop_binary_crossentropy(ctx, x, y, 2), x);
  PolyUOp *v = poly_uop_buffer_f32(ctx, 4), *d = poly_test_buffer(ctx, POLY_FLOAT16, 4);
  PolyUOp *m = poly_test_buffer(ctx, POLY_FLOAT16, 4);
  PolyUOp *stores[] = {
      poly_test_store_to_buffer(ctx, v, bce), poly_test_store_to_buffer(ctx, d, g),
      poly_test_store_to_buffer(ctx, m, h)};
  PolyTestBufferView binds[] = {
      POLY_TEST_HOST_VIEW(x, p), POLY_TEST_HOST_VIEW(y, labels), POLY_TEST_HOST_VIEW(v, loss),
      POLY_TEST_HOST_VIEW(d, full), POLY_TEST_HOST_VIEW(m, mean)};
  int rc = poly_test_realize_buffer_views(ctx, poly_uop_sink(ctx, stores, 3), binds, 5);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(rc, 0);
  ASSERT_TRUE(fabs(loss[0] - 19 * log(2.)) < 2e-6);
  ASSERT_TRUE(fabs(loss[1] - 17 * log(2.)) < 2e-6);
  ASSERT_TRUE(fabs(loss[2] - 15 * log(2.)) < 2e-6);
  ASSERT_TRUE(loss[3] == 0);
  const uint16_t want_full[] = {0, 0, 0xf800, 0xbc00};
  const uint16_t want_mean[] = {0, 0xf800, 0xf000, 0xb400};
  for (int i = 0; i < 4; i++) {
    ASSERT_INT_EQ(full[i], want_full[i]);
    ASSERT_INT_EQ(mean[i], want_mean[i]);
  }
  PASS();
}

TEST(nn, binary_crossentropy_broadcast_before_half_conversion) {
  /* Both contributions fit in half separately. Their sum does not. */
  PolyCtx *ctx = poly_ctx_new();
  uint16_t p[] = {0x0100, 0x3800}, grad[2]; /* 2^-16 and 1/2 */
  float labels[] = {.75f, 0, .5f, 0};
  PolyUOp *x = poly_test_buffer(ctx, POLY_FLOAT16, 2), *y = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *target = poly_uop_reshape(ctx, y, (int64_t[]){2, 2}, 2);
  PolyUOp *g = poly_uop_grad(ctx, poly_uop_binary_crossentropy(ctx, x, target, 1), x);
  PolyUOp *d = poly_test_buffer(ctx, POLY_FLOAT16, 2);
  PolyTestBufferView binds[] = {
      POLY_TEST_HOST_VIEW(x, p), POLY_TEST_HOST_VIEW(y, labels), POLY_TEST_HOST_VIEW(d, grad)};
  int rc = poly_test_realize_buffer_views(
      ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, d, g)), binds, 3
  );
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(rc, 0);
  ASSERT_INT_EQ(grad[0], 0);
  ASSERT_INT_EQ(grad[1], 0x4400); /* 4 */
  PASS();
}

TEST(nn, special_math_hyperbolic_and_bce_integral_inputs) {
  PolyUOp *(*ops[])(PolyCtx *, PolyUOp *) = {poly_uop_atanh,    poly_uop_asinh, poly_uop_acosh,
                                             poly_uop_sinh,     poly_uop_cosh,  poly_uop_softsign,
                                             poly_uop_hardswish};
  uint8_t u8_in[4] = {0, 1, 20, 255};
  int8_t i8_in[4] = {-128, 0, 1, 127};
  uint8_t bool_in[4] = {0, 1, 0, 1};
  for (size_t op = 0; op < sizeof(ops) / sizeof(ops[0]); op++) {
    PolyDType dtypes[3] = {POLY_UINT8, POLY_INT8, POLY_BOOL};
    const void *ptrs[3] = {u8_in, i8_in, bool_in};
    for (int d = 0; d < 3; d++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyUOp *x = poly_test_buffer(ctx, dtypes[d], 4);
      PolyUOp *y = ops[op](ctx, x);
      bool same_graph = y && y == ops[op](ctx, poly_uop_cast(ctx, x, POLY_FLOAT32));
      PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
      float values[4] = {0};
      PolyTestBufferView binds[] = {
          POLY_TEST_HOST_VIEW(x, (void *)ptrs[d]), POLY_TEST_HOST_VIEW(out, values)};
      int rc = poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 2
      );
      poly_ctx_destroy(ctx);
      ASSERT_INT_EQ(rc, 0);
      /* asinh/acosh use overflow-free integral scaling instead of raw FP32 squaring. */
      if (op != 1 && op != 2) ASSERT_TRUE(same_graph);
      for (int i = 0; i < 4; i++) {
        double v = d == 0 ? (double)u8_in[i] : (d == 1 ? (double)i8_in[i] : (double)bool_in[i]);
        double exp_val = op == 0   ? atanh(v)
                         : op == 1 ? asinh(v)
                         : op == 2 ? acosh(v)
                         : op == 3 ? sinh(v)
                         : op == 4 ? cosh(v)
                         : op == 5 ? v / (1.0 + fabs(v))
                                   : v * fmin(6, fmax(0, v + 3)) / 6;
        if (isnan(exp_val)) {
          ASSERT_TRUE(isnan(values[i]));
        } else if (isinf(exp_val) || fabs(exp_val) > 3.4e38) {
          ASSERT_TRUE(isinf(values[i]) && ((values[i] > 0) == (exp_val > 0)));
        } else {
          ASSERT_TRUE(fabs(values[i] - exp_val) <= fmax(fabs(exp_val) * 2e-5, 1e-5));
        }
      }
    }
  }

  /* asinh/acosh at UINT64_MAX must remain finite (~45.05456674), not overflow FP32 squaring,
   * and acosh on large negative integers must stay NaN rather than cancelling to -inf. */
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *u64 = poly_test_buffer(ctx, POLY_UINT64, 2);
    PolyUOp *out_asinh = poly_uop_buffer_f32(ctx, 2);
    PolyUOp *out_acosh = poly_uop_buffer_f32(ctx, 2);
    uint64_t uv[2] = {UINT64_MAX, UINT64_C(1) << 63};
    float av[2] = {0}, cv[2] = {0};
    PolyUOp *stores[2] = {
        poly_test_store_to_buffer(ctx, out_asinh, poly_uop_asinh(ctx, u64)),
        poly_test_store_to_buffer(ctx, out_acosh, poly_uop_acosh(ctx, u64))};
    PolyTestBufferView binds[3] = {
        POLY_TEST_HOST_VIEW(u64, uv), POLY_TEST_HOST_VIEW(out_asinh, av),
        POLY_TEST_HOST_VIEW(out_acosh, cv)};
    int rc = poly_test_realize_buffer_views(ctx, poly_uop_sink(ctx, stores, 2), binds, 3);
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_FLOAT_EQ(av[0], 45.05456674f, 1e-4f);
    ASSERT_FLOAT_EQ(cv[0], 45.05456674f, 1e-4f);
    ASSERT_FLOAT_EQ(av[1], 44.36141956f, 1e-4f);
    ASSERT_FLOAT_EQ(cv[1], 44.36141956f, 1e-4f);
  }
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *i64 = poly_test_buffer(ctx, POLY_INT64, 2);
    PolyUOp *out_asinh = poly_uop_buffer_f32(ctx, 2);
    PolyUOp *out_acosh = poly_uop_buffer_f32(ctx, 2);
    int64_t iv[2] = {INT64_MIN, -100000};
    float av[2] = {0}, cv[2] = {0};
    PolyUOp *stores[2] = {
        poly_test_store_to_buffer(ctx, out_asinh, poly_uop_asinh(ctx, i64)),
        poly_test_store_to_buffer(ctx, out_acosh, poly_uop_acosh(ctx, i64))};
    PolyTestBufferView binds[3] = {
        POLY_TEST_HOST_VIEW(i64, iv), POLY_TEST_HOST_VIEW(out_asinh, av),
        POLY_TEST_HOST_VIEW(out_acosh, cv)};
    int rc = poly_test_realize_buffer_views(ctx, poly_uop_sink(ctx, stores, 2), binds, 3);
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_FLOAT_EQ(av[0], -44.36141956f, 1e-4f);
    ASSERT_TRUE(isnan(cv[0]));
    ASSERT_TRUE(isnan(cv[1]));
  }

  /* Ordinary BCE with unsigned/bool target promotes before negation. */
  PolyDType target_types[2] = {POLY_UINT8, POLY_BOOL};
  uint8_t labels[4] = {0, 1, 0, 1};
  float probs[4] = {0.25f, 0.5f, 0.75f, 0.25f};
  for (int t = 0; t < 2; t++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *x = poly_uop_buffer_f32(ctx, 4);
    PolyUOp *target = poly_test_buffer(ctx, target_types[t], 4);
    PolyUOp *y = poly_uop_binary_crossentropy(ctx, x, target, 0);
    bool same_graph =
        y && y == poly_uop_binary_crossentropy(ctx, x, poly_uop_cast(ctx, target, POLY_FLOAT32), 0);
    PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
    float values[4] = {0};
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(x, probs), POLY_TEST_HOST_VIEW(target, labels),
        POLY_TEST_HOST_VIEW(out, values)};
    int rc = poly_test_realize_buffer_views(
        ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_TRUE(same_graph);
    for (int i = 0; i < 4; i++) {
      double expected = labels[i] ? -log((double)probs[i]) : -log(1.0 - (double)probs[i]);
      ASSERT_TRUE(fabs(values[i] - expected) <= 1e-5);
    }
  }
  PASS();
}

TEST(nn, special_math_isclose_integral_inputs) {
  /* Unsigned wraparound prevention: uint8(0) vs uint8(1) with atol=2 must be true. */
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *a = poly_test_buffer(ctx, POLY_UINT8, 4);
    PolyUOp *b = poly_test_buffer(ctx, POLY_UINT8, 4);
    PolyUOp *y = poly_uop_isclose(
        ctx, a, b, poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0),
        poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 2.0), false
    );
    PolyUOp *out = poly_test_buffer(ctx, POLY_BOOL, 4);
    uint8_t av[4] = {0, 1, 0, 255}, bv[4] = {1, 0, 3, 253}, got[4] = {0};
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(a, av), POLY_TEST_HOST_VIEW(b, bv), POLY_TEST_HOST_VIEW(out, got)};
    int rc = poly_test_realize_buffer_views(
        ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(got[0], 1);
    ASSERT_INT_EQ(got[1], 1);
    ASSERT_INT_EQ(got[2], 0);
    ASSERT_INT_EQ(got[3], 1);
  }
  /* Large int32/int64 values must remain distinguishable even at float32 precision limits. */
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *a = poly_test_buffer(ctx, POLY_INT32, 4);
    PolyUOp *b = poly_test_buffer(ctx, POLY_INT32, 4);
    PolyUOp *y = poly_uop_isclose(
        ctx, a, b, poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0),
        poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0), false
    );
    PolyUOp *out = poly_test_buffer(ctx, POLY_BOOL, 4);
    int32_t av[4] = {16777216, 16777216, INT32_MIN, INT32_MIN};
    int32_t bv[4] = {16777217, 16777216, INT32_MAX, INT32_MIN};
    uint8_t got[4] = {0};
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(a, av), POLY_TEST_HOST_VIEW(b, bv), POLY_TEST_HOST_VIEW(out, got)};
    int rc = poly_test_realize_buffer_views(
        ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(got[0], 0);
    ASSERT_INT_EQ(got[1], 1);
    ASSERT_INT_EQ(got[2], 0);
    ASSERT_INT_EQ(got[3], 1);
  }
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *a = poly_test_buffer(ctx, POLY_INT64, 4);
    PolyUOp *b = poly_test_buffer(ctx, POLY_INT64, 4);
    PolyUOp *y = poly_uop_isclose(
        ctx, a, b, poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0),
        poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0), false
    );
    PolyUOp *out = poly_test_buffer(ctx, POLY_BOOL, 4);
    int64_t big = INT64_C(1) << 60;
    int64_t av[4] = {big, big, INT64_MIN, INT64_MIN};
    int64_t bv[4] = {big + 1, big, INT64_MAX, INT64_MIN};
    uint8_t got[4] = {0};
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(a, av), POLY_TEST_HOST_VIEW(b, bv), POLY_TEST_HOST_VIEW(out, got)};
    int rc = poly_test_realize_buffer_views(
        ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(got[0], 0);
    ASSERT_INT_EQ(got[1], 1);
    ASSERT_INT_EQ(got[2], 0);
    ASSERT_INT_EQ(got[3], 1);
  }
  /* NaN tolerance must evaluate false, never true. */
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *a = poly_test_buffer(ctx, POLY_INT32, 2);
    PolyUOp *b = poly_test_buffer(ctx, POLY_INT32, 2);
    PolyUOp *y = poly_uop_isclose(
        ctx, a, b, poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0),
        poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, NAN), false
    );
    PolyUOp *out = poly_test_buffer(ctx, POLY_BOOL, 2);
    int32_t av[2] = {0, 5}, bv[2] = {0, 5};
    uint8_t got[2] = {1, 1};
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(a, av), POLY_TEST_HOST_VIEW(b, bv), POLY_TEST_HOST_VIEW(out, got)};
    int rc = poly_test_realize_buffer_views(
        ctx, poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y)), binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(got[0], 0);
    ASSERT_INT_EQ(got[1], 0);
  }
  /* Narrower signed int paired with uint64 in both operand orders. */
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *s32 = poly_test_buffer(ctx, POLY_INT32, 2);
    PolyUOp *u64 = poly_test_buffer(ctx, POLY_UINT64, 2);
    PolyUOp *zero = poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0);
    PolyUOp *out_fwd = poly_test_buffer(ctx, POLY_BOOL, 2);
    PolyUOp *out_rev = poly_test_buffer(ctx, POLY_BOOL, 2);
    int32_t sv[2] = {16777217, 16777216};
    uint64_t uv[2] = {16777216, 16777216};
    uint8_t gf[2] = {1, 0}, gr[2] = {1, 0};
    PolyUOp *stores[2] = {
        poly_test_store_to_buffer(ctx, out_fwd, poly_uop_isclose(ctx, s32, u64, zero, zero, false)),
        poly_test_store_to_buffer(
            ctx, out_rev, poly_uop_isclose(ctx, u64, s32, zero, zero, false)
        )};
    PolyTestBufferView binds[4] = {
        POLY_TEST_HOST_VIEW(s32, sv), POLY_TEST_HOST_VIEW(u64, uv),
        POLY_TEST_HOST_VIEW(out_fwd, gf), POLY_TEST_HOST_VIEW(out_rev, gr)};
    int rc = poly_test_realize_buffer_views(ctx, poly_uop_sink(ctx, stores, 2), binds, 4);
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(gf[0], 0);
    ASSERT_INT_EQ(gf[1], 1);
    ASSERT_INT_EQ(gr[0], 0);
    ASSERT_INT_EQ(gr[1], 1);
  }
  /* Carry boundary at 2^64: int64(-2) vs uint64(2^64-1) is 2^64+1 apart (> 2^64). */
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *s64 = poly_test_buffer(ctx, POLY_INT64, 2);
    PolyUOp *u64 = poly_test_buffer(ctx, POLY_UINT64, 2);
    PolyUOp *zero = poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 0.0);
    PolyUOp *atol_2p64 = poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, ldexp(1.0, 64));
    PolyUOp *out = poly_test_buffer(ctx, POLY_BOOL, 2);
    int64_t sv[2] = {-2, -1};
    uint64_t uv[2] = {UINT64_MAX, UINT64_MAX};
    uint8_t got[2] = {1, 0};
    PolyTestBufferView binds[3] = {
        POLY_TEST_HOST_VIEW(s64, sv), POLY_TEST_HOST_VIEW(u64, uv), POLY_TEST_HOST_VIEW(out, got)};
    int rc = poly_test_realize_buffer_views(
        ctx,
        poly_uop_sink1(
            ctx, poly_test_store_to_buffer(
                     ctx, out, poly_uop_isclose(ctx, s64, u64, zero, atol_2p64, false)
                 )
        ),
        binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(got[0], 0);
    ASSERT_INT_EQ(got[1], 1);
  }
  /* Mixed float / signed-min integer must not overflow abs(b) into negative tolerance. */
  {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *af = poly_uop_buffer_f32(ctx, 2);
    PolyUOp *bi = poly_test_buffer(ctx, POLY_INT32, 2);
    PolyUOp *out = poly_test_buffer(ctx, POLY_BOOL, 2);
    float fv[2] = {-2147483648.0f, 0.0f};
    int32_t iv[2] = {INT32_MIN, 0};
    uint8_t got[2] = {0, 0};
    PolyTestBufferView binds[3] = {
        POLY_TEST_HOST_VIEW(af, fv), POLY_TEST_HOST_VIEW(bi, iv), POLY_TEST_HOST_VIEW(out, got)};
    int rc = poly_test_realize_buffer_views(
        ctx,
        poly_uop_sink1(
            ctx, poly_test_store_to_buffer(
                     ctx, out,
                     poly_uop_isclose(
                         ctx, af, bi, poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 1e-5),
                         poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, 1e-8), false
                     )
                 )
        ),
        binds, 3
    );
    poly_ctx_destroy(ctx);
    ASSERT_INT_EQ(rc, 0);
    ASSERT_INT_EQ(got[0], 1);
    ASSERT_INT_EQ(got[1], 1);
  }
  PASS();
}

TEST(nn, special_math_logsigmoid_curvature) {
  double values[] = {-60, -30, 0, 30, 60};
  for (int i = 0; i < 5; i++) {
    double x = values[i], e = exp(-fabs(x));
    double first = 1 / (1 + exp(x)), second = -e / ((1 + e) * (1 + e));
    ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_logsigmoid, x, 1) / first - 1) < 3e-13);
    ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_logsigmoid, x, 2) / second - 1) < 1e-12);
  }
  PASS();
}

TEST(nn, special_math_log_ndtr) {
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_log_ndtr, -100) + 5005.524208694205) < 2e-11);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_log_ndtr, 10) / -7.619853024160473e-24 - 1) < 3e-13);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_log_ndtr, 0, 1) - 0.7978845608028654) < 2e-13);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_log_ndtr, 0, 2) + 0.6366197723675813) < 2e-13);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_log_ndtr, -INFINITY) == -INFINITY);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_log_ndtr, INFINITY) == 0);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_log_ndtr, NAN)));
  PASS();
}

TEST(nn, special_math_probability_gamma_derivatives) {
  /* SciPy polygamma, independently checked with 80-digit mpmath. */
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_lgamma, 3.2, 1) - 0.9988388912865998) < 2e-12);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_lgamma, 3.2, 2) - 0.3663211907314009) < 2e-12);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_lgamma, 1, 2) - 1.6449340668482264) < 2e-12);
  PASS();
}

TEST(nn, special_math_probability_gamma_domain) {
  double values[] = {-20.25, -6.5, -5.5, -0.5, 0.1, 0.5, 1, 6, 100};
  for (int i = 0; i < 9; i++)
    ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_lgamma, values[i]) - lgamma(values[i])) < 2e-11);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_lgamma, 0) == INFINITY);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_lgamma, -6) == INFINITY);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_digamma, -6.5) - 1.946757484246087) < 2e-12);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_digamma, 6) - 1.7061176684318005) < 2e-12);
  PASS();
}

TEST(nn, special_math_probability_gaussian_tails) {
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_erf, 0.1) - erf(0.1)) < 2e-15);
  double values[] = {-3, -1, 0, 0.1, 1, 3, 8, 20, 26};
  for (int i = 0; i < 9; i++)
    ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_erfc, values[i]) / erfc(values[i]) - 1) < 3e-13);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_ndtri, 1e-20) + 9.262340089798409) < 2e-13);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_ndtri, 1e-4) + 3.7190164854556804) < 2e-13);
  ASSERT_TRUE(fabsf(eval_scalar_f32(poly_uop_ndtri, 1e-8f) + 5.6120012452f) < 2e-6f);
  PASS();
}

TEST(nn, special_math_probability_inverse_derivatives) {
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_erfinv, 0, 1) - 0.8862269254527580) < 2e-13);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_erfinv, 0, 2)) < 2e-13);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_ndtri, 0.5, 1) - 2.5066282746310005) < 2e-13);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_ndtri, 0.5, 2)) < 2e-13);
  PASS();
}

TEST(nn, special_math_probability_endpoints_and_topology) {
  ASSERT_TRUE(eval_scalar_f64(poly_uop_erf, INFINITY) == 1);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_erfc, INFINITY) == 0);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_erfc, -INFINITY) == 2);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_erfc, NAN)));
  ASSERT_TRUE(eval_scalar_f64(poly_uop_ndtri, 0) == -INFINITY);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_ndtri, 1) == INFINITY);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_ndtri, -0.1)));
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_ndtri, 1.1)));
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_ndtri, NAN)));
  ASSERT_TRUE(eval_scalar_f64(poly_uop_erfinv, -1) == -INFINITY);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_erfinv, 1) == INFINITY);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_erfinv, 1.1)));
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_erfinv, NAN)));
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_erfinv, 1e-100) / 1e-100 - 0.8862269254527580) < 2e-15);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_ndtri, 1e-300) + 37.0470962993612) < 2e-13);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_digamma, -6)));
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f64(ctx, 1);
  PolyUOp *y = poly_uop_lgamma(ctx, x);
  int count = 0;
  PolyUOp **nodes = poly_uop_toposort_alloc(ctx, y, &count);
  ASSERT_NOT_NULL(nodes);
  for (int i = 0; i < count; i++)
    ASSERT_TRUE(nodes[i]->op != POLY_OP_DETACH);
  poly_uop_toposort_free(nodes);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, special_math_erf) {
  /* Reference: A&S Table 7.1, DLMF 7.2.1 */
  struct {
    float x;
    float ref;
  } cases[] = {
      {0.0f, 0.0f},          {0.5f, 0.5204998778f}, {1.0f, 0.8427007929f},
      {2.0f, 0.9953222650f}, {3.0f, 0.9999779095f}, {-1.0f, -0.8427007929f},
  };
  for (int i = 0; i < 6; i++) {
    float got = eval_scalar_f32(poly_uop_erf, cases[i].x);
    ASSERT_FLOAT_EQ(got, cases[i].ref, 5e-4f);
  }
  PASS();
}

TEST(nn, special_math_erfc) {
  /* Tail values from DLMF 7.2.2, evaluated without 1-erf cancellation. */
  struct {
    float x;
    float ref;
    float tol;
  } cases[] = {
      {0.0f, 1.0f, 1e-4f},
      {1.0f, 0.15729920706f, 1e-4f},
      {2.0f, 0.00467773498f, 1e-5f},
      {3.0f, 2.20904970e-5f, 5e-6f},
      {5.0f, 1.53745979e-12f, 1e-12f},
      /* Negative: erfc(-x) = 2 - erfc(x) */
      {-1.0f, 1.84270079294f, 1e-4f},
  };
  for (int i = 0; i < 6; i++) {
    float got = eval_scalar_f32(poly_uop_erfc, cases[i].x);
    ASSERT_TRUE(got >= 0.0f);
    /* For very small tail values, check relative error instead */
    if (cases[i].ref < 1e-4f && cases[i].ref > 0.0f) {
      float rel_err = fabsf(got - cases[i].ref) / cases[i].ref;
      ASSERT_TRUE(rel_err < 5e-6f);
    } else {
      ASSERT_FLOAT_EQ(got, cases[i].ref, cases[i].tol);
    }
  }
  PASS();
}

TEST(nn, special_math_erfinv) {
  /* Reference: erfinv values from Wolfram Alpha */
  struct {
    float x;
    float ref;
  } cases[] = {
      {0.0f, 0.0f},          {0.5f, 0.4769362762f},  {-0.5f, -0.4769362762f},
      {0.9f, 1.1630871536f}, {0.99f, 1.8213863677f}, {0.9999f, 2.7510639058f},
  };
  for (int i = 0; i < 6; i++) {
    float got = eval_scalar_f32(poly_uop_erfinv, cases[i].x);
    /* Winitzki approximation: ~0.35% max relative error */
    float tol = 0.01f + 0.005f * fabsf(cases[i].ref);
    ASSERT_FLOAT_EQ(got, cases[i].ref, tol);
  }

  /* Roundtrip: erfinv(erf(x)) ~= x */
  float roundtrip_x[] = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f};
  for (int i = 0; i < 7; i++) {
    float v = roundtrip_x[i];
    float erf_v = eval_scalar_f32(poly_uop_erf, v);
    float back = eval_scalar_f32(poly_uop_erfinv, erf_v);
    ASSERT_FLOAT_EQ(back, v, 0.05f);
  }
  PASS();
}

TEST(nn, special_math_ndtri) {
  /* Reference: inverse normal CDF from standard tables / Wolfram Alpha */
  struct {
    float p;
    float ref;
    float tol;
  } cases[] = {
      {0.5f, 0.0f, 1e-4f},
      {0.75f, 0.6744897502f, 0.01f},
      {0.9f, 1.2815515655f, 0.02f},
      {0.99f, 2.3263478740f, 0.05f},
      /* Tail tests -- PPL-critical */
      {1e-3f, -3.0902323062f, 0.1f},
      {1e-6f, -4.7534243060f, 0.2f},
  };
  for (int i = 0; i < 6; i++) {
    float got = eval_scalar_f32(poly_uop_ndtri, cases[i].p);
    ASSERT_FLOAT_EQ(got, cases[i].ref, cases[i].tol);
  }
  /* Symmetry: ndtri(1-p) = -ndtri(p) */
  float p_sym = 0.9f;
  float v1 = eval_scalar_f32(poly_uop_ndtri, p_sym);
  float v2 = eval_scalar_f32(poly_uop_ndtri, 1.0f - p_sym);
  ASSERT_FLOAT_EQ(v1, -v2, 0.02f);
  PASS();
}

TEST(nn, special_math_digamma) {
  /* Reference: DLMF 5.4.14, A&S Table 6.3 */
  struct {
    float x;
    float ref;
  } cases[] = {
      {1.0f, -0.5772156649f}, /* Euler-Mascheroni */
      {2.0f, 0.4227843351f},  {0.5f, -1.9635100260f}, {5.0f, 1.5061176685f}, {10.0f, 2.2517525890f},
  };
  for (int i = 0; i < 5; i++) {
    float got = eval_scalar_f32(poly_uop_digamma, cases[i].x);
    ASSERT_FLOAT_EQ(got, cases[i].ref, 5e-3f);
  }
  PASS();
}

TEST(nn, special_math_lgamma) {
  /* Reference: lgamma values from standard tables.
   * All computation is f32 (cf() emits POLY_FLOAT32), so expect ~1e-3 accuracy. */
  struct {
    float x;
    float ref;
    float tol;
  } cases[] = {
      {1.0f, 0.0f, 5e-4f},
      {2.0f, 0.0f, 5e-4f},
      {0.5f, 0.5723649429f, 1e-3f}, /* ln(sqrt(pi)) */
      {3.5f, 1.2009736024f, 1e-3f},
      {5.0f, 3.1780538303f, 5e-3f},
      {10.0f, 12.8018274801f, 0.02f},
  };
  for (int i = 0; i < 6; i++) {
    float got = eval_scalar_f32(poly_uop_lgamma, cases[i].x);
    ASSERT_FLOAT_EQ(got, cases[i].ref, cases[i].tol);
  }
  PASS();
}

TEST(nn, special_math_log1p_expm1) {
  /* Near-zero tests: the whole point of log1p/expm1 */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *y1 = poly_uop_log1p(ctx, x);
  PolyUOp *y2 = poly_uop_expm1(ctx, x);
  PolyUOp *o1 = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *o2 = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *sink = poly_uop_sink_n(
      ctx,
      (PolyUOp *[]){
          poly_uop_store_val(ctx, o1, y1),
          poly_uop_store_val(ctx, o2, y2),
      },
      2
  );

  struct {
    float x;
    float ref_log1p;
    float ref_expm1;
  } cases[] = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.6931471806f, 1.7182818285f},
      {0.2f, 0.1823215568f, 0.2214027582f},
      {1e-6f, 1e-6f, 1e-6f}, /* near-zero: should NOT be 0 */
  };
  for (int i = 0; i < 4; i++) {
    float xv = cases[i].x, out1 = 0, out2 = 0;
    PolyTestBufferView binds[] = {
        POLY_TEST_HOST_VIEW(x, &xv), POLY_TEST_HOST_VIEW(o1, &out1),
        POLY_TEST_HOST_VIEW(o2, &out2)};
    ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 3), 0);
    ASSERT_FLOAT_EQ(out1, cases[i].ref_log1p, 5e-4f);
    ASSERT_FLOAT_EQ(out2, cases[i].ref_expm1, 5e-4f);
    /* Critical: near-zero must not be zero */
    if (cases[i].x == 1e-6f) {
      ASSERT_TRUE(out1 > 0.0f);
      ASSERT_TRUE(out2 > 0.0f);
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, special_math_logsumexp) {
  /* logsumexp([a, b]) = max(a,b) + log(exp(a-max) + exp(b-max)) */
  PolyCtx *ctx = poly_ctx_new();

  /* Case 1: logsumexp([0, 0]) = ln(2) */
  {
    PolyUOp *x = poly_uop_buffer_f32(ctx, 2);
    PolyUOp *y = poly_uop_logsumexp(ctx, x, 0, 0);
    PolyUOp *out = poly_uop_buffer_f32(ctx, 1);
    PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, y));
    float xv[] = {0.0f, 0.0f}, result = 0;
    PolyTestBufferView binds[] = {POLY_TEST_HOST_VIEW(x, xv), POLY_TEST_HOST_VIEW(out, &result)};
    ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 2), 0);
    ASSERT_FLOAT_EQ(result, 0.6931471806f, 1e-4f); /* ln(2) */
  }

  /* Case 2: overflow stability -- logsumexp([1000, 1001]) */
  {
    PolyUOp *x2 = poly_uop_buffer_f32(ctx, 2);
    PolyUOp *y2 = poly_uop_logsumexp(ctx, x2, 0, 0);
    PolyUOp *out2 = poly_uop_buffer_f32(ctx, 1);
    PolyUOp *sink2 = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out2, y2));
    float xv2[] = {1000.0f, 1001.0f}, result2 = 0;
    PolyTestBufferView binds2[] = {
        POLY_TEST_HOST_VIEW(x2, xv2), POLY_TEST_HOST_VIEW(out2, &result2)};
    ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink2, binds2, 2), 0);
    /* Expected: 1001 + ln(1 + e^-1) = 1001.3133 */
    ASSERT_TRUE(isfinite(result2));
    ASSERT_FLOAT_EQ(result2, 1001.3133f, 0.01f);
  }

  /* Case 3: underflow stability -- logsumexp([-1000, -999]) */
  {
    PolyUOp *x3 = poly_uop_buffer_f32(ctx, 2);
    PolyUOp *y3 = poly_uop_logsumexp(ctx, x3, 0, 0);
    PolyUOp *out3 = poly_uop_buffer_f32(ctx, 1);
    PolyUOp *sink3 = poly_uop_sink1(ctx, poly_uop_store_val(ctx, out3, y3));
    float xv3[] = {-1000.0f, -999.0f}, result3 = 0;
    PolyTestBufferView binds3[] = {
        POLY_TEST_HOST_VIEW(x3, xv3), POLY_TEST_HOST_VIEW(out3, &result3)};
    ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink3, binds3, 2), 0);
    /* Expected: -999 + ln(1 + e^-1) = -998.6867 */
    ASSERT_TRUE(isfinite(result3));
    ASSERT_FLOAT_EQ(result3, -998.6867f, 0.01f);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

/* f64 accuracy tests — verify dtype-correct constants */

TEST(nn, special_math_f64_lgamma) {
  /* lgamma() is ISO C99 <math.h>; use it as reference for f64 accuracy. */
  struct {
    double x;
    double tol;
  } cases[] = {
      {1.0, 1e-12}, /* lgamma(1) = 0 exactly */
      {2.0, 1e-12}, /* lgamma(2) = 0 exactly */
      {0.5, 1e-12}, /* ln(sqrt(pi)) */
      {1.5, 1e-12}, {10.0, 1e-10},
  };
  for (int i = 0; i < 5; i++) {
    double got = eval_scalar_f64(poly_uop_lgamma, cases[i].x);
    double ref = lgamma(cases[i].x);
    double err = fabs(got - ref);
    ASSERT_TRUE(err < cases[i].tol);
  }
  PASS();
}

TEST(nn, special_math_f64_digamma) {
  /* digamma() is not in ISO C — use baked high-precision constants.
   * ψ(1) = -γ, ψ(2) = 1 - γ (via ψ(n+1) = ψ(n) + 1/n),
   * ψ(5) = precomputed.
   * Tolerance note: the algorithm uses 6 recurrence steps + 4-term Bernoulli
   * asymptotic at x=6, giving ~2-3e-9 truncation error.  Tolerances are set
   * to 1e-7 to stay well above this while still requiring f64 precision
   * (f32 gives ~1e-5 error due to transcendental polynomial approximation). */
  struct {
    double x;
    double ref;
    double tol;
  } cases[] = {
      {1.0, -0.5772156649015328606, 1e-7}, /* Euler-Mascheroni */
      {2.0, 0.4227843350984671394, 1e-7}, /* 1 - γ */
      {5.0, 1.5061176684318004727, 1e-7}, /* precomputed */
  };
  for (int i = 0; i < 3; i++) {
    double got = eval_scalar_f64(poly_uop_digamma, cases[i].x);
    double err = fabs(got - cases[i].ref);
    ASSERT_TRUE(err < cases[i].tol);
  }
  /* Recurrence check: ψ(x+1) = ψ(x) + 1/x */
  double psi15 = eval_scalar_f64(poly_uop_digamma, 1.5);
  double psi25 = eval_scalar_f64(poly_uop_digamma, 2.5);
  ASSERT_TRUE(fabs(psi25 - (psi15 + 1.0 / 1.5)) < 1e-10);
  PASS();
}

TEST(nn, special_math_f64_log1p) {
  /* log1p() is ISO C99 <math.h> */
  struct {
    double x;
    double tol;
  } cases[] = {
      {1e-10, 1e-18}, /* tiny x: f32 loses most digits */
      {1.0, 1e-14}, /* ln(2) */
      {0.2, 1e-13},
  };
  for (int i = 0; i < 3; i++) {
    double got = eval_scalar_f64(poly_uop_log1p, cases[i].x);
    double ref = log1p(cases[i].x);
    double err = fabs(got - ref);
    ASSERT_TRUE(err < cases[i].tol);
  }
  PASS();
}

TEST(nn, special_math_f64_expm1) {
  /* expm1() is ISO C99 <math.h> */
  struct {
    double x;
    double tol;
  } cases[] = {
      {1e-10, 1e-18}, /* tiny x: f32 loses most digits */
      {1.0, 1e-14}, /* e - 1 */
      {0.2, 1e-13},
  };
  for (int i = 0; i < 3; i++) {
    double got = eval_scalar_f64(poly_uop_expm1, cases[i].x);
    double ref = expm1(cases[i].x);
    double err = fabs(got - ref);
    ASSERT_TRUE(err < cases[i].tol);
  }
  PASS();
}

/* C5 primitive tests */

TEST(nn, c5_detach_stops_grad) {
  /* detach(x) passes forward value but blocks gradient */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f32(ctx, 1);
  /* loss = x^2 + detach(x)^2
   * d/dx = 2x + 0 = 2x (detach kills the second term's gradient) */
  PolyUOp *sq = poly_uop_alu2(ctx, POLY_OP_MUL, x, x);
  PolyUOp *dx = poly_uop_detach(ctx, x);
  PolyUOp *sq_det = poly_uop_alu2(ctx, POLY_OP_MUL, dx, dx);
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, sq, sq_det);
  int64_t axes[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, sum, axes, 1);

  PolyUOp *grad = poly_uop_grad(ctx, loss, x);
  ASSERT_NOT_NULL(grad);

  float xv = 3.0f, lout = 0, gout = 0;
  PolyUOp *loss_out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *grad_out = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *grad_sink = poly_uop_sink_n(
      ctx,
      (PolyUOp *[]){
          poly_uop_store_val(ctx, loss_out, loss),
          poly_uop_store_val(ctx, grad_out, grad),
      },
      2
  );
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(x, &xv),
      POLY_TEST_HOST_VIEW(loss_out, &lout),
      POLY_TEST_HOST_VIEW(grad_out, &gout),
  };
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, grad_sink, bindings, 3), 0);
  /* Forward: 3^2 + 3^2 = 18 */
  ASSERT_FLOAT_EQ(lout, 18.0f, 1e-3f);
  /* Gradient: 2*3 = 6 (NOT 2*3 + 2*3 = 12) */
  ASSERT_FLOAT_EQ(gout, 6.0f, 1e-3f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_linspace) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ls = poly_uop_linspace(ctx, 0.0, 1.0, 5);
  ASSERT_NOT_NULL(ls);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 5);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, ls));
  float result[5] = {0};
  PolyTestBufferView binds[] = {POLY_TEST_HOST_VIEW(out, result)};
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 1), 0);
  float expected[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
  for (int i = 0; i < 5; i++) {
    ASSERT_FLOAT_EQ(result[i], expected[i], 1e-6f);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_full) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {4};
  PolyUOp *f = poly_uop_full(ctx, shape, 1, 3.14);
  ASSERT_NOT_NULL(f);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, f));
  float result[4] = {0};
  PolyTestBufferView binds[] = {POLY_TEST_HOST_VIEW(out, result)};
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 1), 0);
  for (int i = 0; i < 4; i++) {
    ASSERT_FLOAT_EQ(result[i], 3.14f, 1e-5f);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

/* C2c: RNG determinism + cross-backend parity */

TEST(nn, c2c_rand_bitpattern_8) {
  /* v0.15 writes the new counter and clones the contiguous draw. */
  const uint32_t expected_bits[8] = {
      UINT32_C(0x3efa31a0), UINT32_C(0x3eb22b7c), UINT32_C(0x3f28c97e), UINT32_C(0x3f22effe),
      UINT32_C(0x3ef13c94), UINT32_C(0x3e10dd30), UINT32_C(0x3e8e61ec), UINT32_C(0x3d4c9dc0),
  };

  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[1] = {8};
  PolyUOp *r = poly_uop_rand(ctx, shape, 1, 1337u);
  ASSERT_NOT_NULL(r);
  int n_topo = 0, threefry_u64 = 0, after = 0, store = 0, copy = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, r, &n_topo);
  ASSERT_NOT_NULL(topo);
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_THREEFRY && poly_dtype_eq(topo[i]->dtype, POLY_UINT64))
      threefry_u64++;
    if (topo[i]->op == POLY_OP_AFTER) after++;
    if (topo[i]->op == POLY_OP_STORE) store++;
    if (topo[i]->op == POLY_OP_COPY) copy++;
  }
  ASSERT_INT_EQ(threefry_u64, 2);
  ASSERT_INT_EQ(after, 2);
  ASSERT_INT_EQ(store, 2);
  ASSERT_INT_EQ(copy, 2);
  ASSERT_INT_EQ(r->op, POLY_OP_AFTER);
  ASSERT_INT_EQ(r->n_src, 2);
  ASSERT_INT_EQ(r->src[0]->op, POLY_OP_ALLOC);
  ASSERT_INT_EQ(r->src[1]->op, POLY_OP_STORE);
  ASSERT_PTR_EQ(r->src[1]->src[0], r->src[0]);
  poly_uop_toposort_free(topo);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 8);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, r));
  float result[8] = {0};
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(out, result);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);
  if (memcmp(result, expected_bits, sizeof(expected_bits)) != 0) {
    for (int i = 0; i < 8; i++) {
      uint32_t got = 0;
      memcpy(&got, &result[i], sizeof(got));
      if (got != expected_bits[i])
        fprintf(stderr, "  [%d] got 0x%08x expected 0x%08x\n", i, got, expected_bits[i]);
    }
    FAIL("poly_uop_rand bitpattern mismatch (memcmp)");
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c2c_rand_optimized_small_bitpattern) {
  /* Current public Tensor.rand seed 0 reference. Storage identity prevents
   * literal THREEFRY folding under the optimized pipeline. */
  const uint32_t expected_bits[4] = {
      UINT32_C(0x3f53fc92),
      UINT32_C(0x3f1f7328),
      UINT32_C(0x3f0eaa8c),
      UINT32_C(0x3f165e0a),
  };

  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[1] = {4};
  PolyUOp *r = poly_uop_rand(ctx, shape, 1, 0u);
  ASSERT_NOT_NULL(r);
  PolyUOp *realized = NULL;
  PolyVarBinding *vars = NULL;
  int n_vars = 0;
  /* Tinygrad 2026-08-22/a9069c177a9d tensor.py:405-417 crosses
   * transform_to_call before scheduling a Tensor value. That callify pass
   * materializes this scalar CONTIGUOUS key as the first of two CALLs. */
  PolyUOp *linear = poly_linear_with_vars(ctx, &r, 1, &realized, &vars, &n_vars);
  ASSERT_NOT_NULL(linear);
  ASSERT_NOT_NULL(realized);
  float result[4] = {0};
  int run_rc = poly_run_linear(ctx, linear, vars, n_vars, NULL, 0, true, false, false);
  if (run_rc == 0) run_rc = poly_buffer_read(ctx, realized, result, sizeof(result));
  bool exact = memcmp(result, expected_bits, sizeof(expected_bits)) == 0;
  bool in_range = true;
  for (int i = 0; i < 4; i++)
    if (!(result[i] >= 0.0f && result[i] < 1.0f)) in_range = false;
  free(vars);
  poly_ctx_destroy(ctx);

  ASSERT_INT_EQ(run_rc, 0);
  ASSERT_TRUE(exact);
  ASSERT_TRUE(in_range);
  PASS();
}

TEST(nn, c2c_rand_seed_mixing) {
  /* Tensor._next_counter stores the Python seed in a uint32 Tensor. Current
   * Tinygrad therefore truncates explicit seed values to their low word. */
  int64_t shape[1] = {4};
  float r0[4], r1[4], rhi[4], rboth[4];
  float *all[4] = {r0, r1, rhi, rboth};
  uint64_t seeds[4] = {0, 1, 0x100000000ull, 0x100000001ull};

  PolyCtx *ctx = poly_ctx_new();
  for (int s = 0; s < 4; s++) {
    PolyUOp *t = poly_uop_rand(ctx, shape, 1, seeds[s]);
    ASSERT_NOT_NULL(t);
    PolyUOp *o = poly_uop_buffer_f32(ctx, 4);
    PolyUOp *sk = poly_uop_sink1(ctx, poly_uop_store_val(ctx, o, t));
    PolyTestBufferView b = POLY_TEST_HOST_VIEW(o, all[s]);
    ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sk, &b, 1), 0);
  }
  ASSERT_TRUE(memcmp(r0, r1, sizeof(r0)) != 0);
  ASSERT_TRUE(memcmp(r0, rhi, sizeof(r0)) == 0);
  ASSERT_TRUE(memcmp(r1, rboth, sizeof(r1)) == 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c2c_rand_range_and_stats) {
  /* Tier 2 statistical: uniform [0,1) with reasonable mean/variance. */
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[1] = {4096};
  PolyUOp *r = poly_uop_rand(ctx, shape, 1, 42u);
  ASSERT_NOT_NULL(r);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 4096);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, r));
  float *buf = calloc(4096, sizeof(float));
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(out, buf);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);

  double sum = 0;
  float vmin = buf[0], vmax = buf[0];
  int count_exact_one = 0;
  for (int i = 0; i < 4096; i++) {
    ASSERT_TRUE(buf[i] >= 0.0f);
    ASSERT_TRUE(buf[i] < 1.0f);
    if (buf[i] == 1.0f) count_exact_one++;
    if (buf[i] < vmin) vmin = buf[i];
    if (buf[i] > vmax) vmax = buf[i];
    sum += buf[i];
  }
  double mean = sum / 4096.0;
  ASSERT_TRUE(fabs(mean - 0.5) < 0.05);
  ASSERT_TRUE(vmin != vmax); /* not degenerate */
  ASSERT_INT_EQ(count_exact_one, 0); /* 1.0f should never appear with top-24-bit mapping */

  double var = 0;
  for (int i = 0; i < 4096; i++) {
    double d = buf[i] - mean;
    var += d * d;
  }
  var /= 4096.0;
  ASSERT_TRUE(fabs(var - 1.0 / 12.0) < 0.02);

  free(buf);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c2c_randn_tails) {
  /* Tier 2: Gaussian tails, no inf/NaN from Box-Muller. */
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[1] = {8192};
  PolyUOp *rn = poly_uop_randn(ctx, shape, 1, 99u);
  ASSERT_NOT_NULL(rn);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 8192);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, rn));
  float *buf = calloc(8192, sizeof(float));
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(out, buf);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);

  double mean = 0;
  double max_abs = 0;
  for (int i = 0; i < 8192; i++) {
    mean += buf[i];
    double a = fabs((double)buf[i]);
    if (a > max_abs) max_abs = a;
  }
  mean /= 8192.0;

  double var = 0;
  for (int i = 0; i < 8192; i++) {
    double d = buf[i] - mean;
    var += d * d;
  }
  var /= 8192.0;
  double sd = sqrt(var);

  int beyond_3sigma = 0;
  for (int i = 0; i < 8192; i++) {
    if (fabs(buf[i] - mean) > 3.0 * sd) beyond_3sigma++;
  }

  ASSERT_TRUE(fabs(mean) < 0.1);
  ASSERT_TRUE(fabs(var - 1.0) < 0.2);
  ASSERT_TRUE(beyond_3sigma < 80); /* expected ~22 for Gaussian */
  ASSERT_TRUE(max_abs < 8.0); /* catches inf/NaN or repeated-zero bugs */

  free(buf);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c2c_rand_determinism) {
  /* Same seed must produce identical output: (1) same graph replayed,
   * (2) two separately built graphs with same seed. */
  int64_t shape[1] = {32};

  /* Case 1: same graph, two realize calls */
  PolyCtx *ctx1 = poly_ctx_new();
  PolyUOp *r1 = poly_uop_rand(ctx1, shape, 1, 12345u);
  PolyUOp *o1 = poly_uop_buffer_f32(ctx1, 32);
  PolyUOp *s1 = poly_uop_sink1(ctx1, poly_uop_store_val(ctx1, o1, r1));
  float a[32] = {0}, b[32] = {0};
  PolyTestBufferView bind1 = POLY_TEST_HOST_VIEW(o1, a);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx1, s1, &bind1, 1), 0);
  bind1.handle.ptr = b;
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx1, s1, &bind1, 1), 0);
  if (memcmp(a, b, sizeof(a)) != 0) FAIL("same graph replay not deterministic");

  /* Case 2: two separately built graphs, different contexts */
  PolyCtx *ctx2 = poly_ctx_new();
  PolyUOp *r2 = poly_uop_rand(ctx2, shape, 1, 12345u);
  PolyUOp *o2 = poly_uop_buffer_f32(ctx2, 32);
  PolyUOp *s2 = poly_uop_sink1(ctx2, poly_uop_store_val(ctx2, o2, r2));
  float c[32] = {0};
  PolyTestBufferView bind2 = POLY_TEST_HOST_VIEW(o2, c);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx2, s2, &bind2, 1), 0);
  if (memcmp(a, c, sizeof(a)) != 0) FAIL("separate graphs with same seed not deterministic");

  poly_ctx_destroy(ctx1);
  poly_ctx_destroy(ctx2);
  PASS();
}

TEST(nn, c2c_threefry_lowered_in_compiled_kernel) {
  /* Verify THREEFRY is fully decomposed in the real compile path (not just
   * isolated rewrite helpers). Build a THREEFRY kernel, run full_rewrite_to_sink
   * with has_threefry=false, then scan the linearized output for residual ops. */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *counter = poly_test_buffer(ctx, POLY_UINT64, 8);
  PolyUOp *key = poly_test_buffer(ctx, POLY_UINT64, 8);
  PolyUOp *out = poly_test_buffer(ctx, POLY_UINT64, 8);
  PolyUOp *thr = poly_uop2(ctx, POLY_OP_THREEFRY, POLY_UINT64, counter, key, poly_arg_none());
  PolyUOp *store = poly_test_store_to_buffer(ctx, out, thr);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  /* Schedule + rewrite with has_threefry=false */
  PolyUOp *linear = poly_test_create_linear(ctx, sink);
  ASSERT_NOT_NULL(linear);
  ASSERT_TRUE(linear->n_src >= 1);
  PolyRewriteOpts opts = {0};
  opts.caps.has_threefry = false;
  opts.caps.has_mulacc = false;
  PolyUOp *rewritten =
      poly_full_rewrite_to_sink_ex(ctx, poly_test_linear_call_body(linear, 0), opts);
  ASSERT_NOT_NULL(rewritten);

  /* Tinygrad linearizes the already rewritten sink at this stage. */
  int n_uops = 0;
  PolyUOp **uops = poly_do_linearize(ctx, rewritten, &n_uops);
  ASSERT_NOT_NULL(uops);
  ASSERT_TRUE(n_uops > 0);
  int residual_threefry = 0;
  for (int i = 0; i < n_uops; i++) {
    if (uops[i]->op == POLY_OP_THREEFRY) residual_threefry++;
  }
  if (residual_threefry > 0)
    FAIL("found %d residual THREEFRY ops after full_rewrite_to_sink", residual_threefry);

  /* Also verify it actually executes on CPU */
  uint64_t counter_data[8], key_data[8], out_data[8];
  for (int i = 0; i < 8; i++) {
    counter_data[i] = (uint64_t)i;
    key_data[i] = 42u;
    out_data[i] = 0u;
  }
  PolyTestBufferView binds[3] = {
      POLY_TEST_HOST_VIEW(counter, counter_data), POLY_TEST_HOST_VIEW(key, key_data),
      POLY_TEST_HOST_VIEW(out, out_data)};
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, binds, 3), 0);
  /* Pinned uint64 THREEFRY, seed42: verify both words, not just nonzero output. */
  const uint64_t expected[8] = {5723167036595107001ull,  18313067817178486892ull,
                                1964069614479719466ull,  15876735867918476522ull,
                                744373940230691697ull,   2976408540508175754ull,
                                10786128305370340896ull, 14766023422270211685ull};
  for (int i = 0; i < 8; i++)
    ASSERT_TRUE(out_data[i] == expected[i]);

  free(uops);
  poly_ctx_destroy(ctx);
  PASS();
}

/* C5: Primitive edge-case tests */

TEST(nn, c5_arange_negative_step) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ar = poly_uop_arange(ctx, 5.0, 0.0, -1.0);
  ASSERT_NOT_NULL(ar);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 5);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, ar));
  float result[5] = {0};
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(out, result);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);
  float expected[] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
  for (int i = 0; i < 5; i++)
    ASSERT_FLOAT_EQ(result[i], expected[i], 1e-6f);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_arange_empty_and_zero_step) {
  PolyCtx *ctx = poly_ctx_new();
  /* start > stop with positive step -> zero-length buffer, not NULL */
  PolyUOp *ar = poly_uop_arange(ctx, 5.0, 3.0, 1.0);
  ASSERT_NOT_NULL(ar);
  /* step=0 -> NULL (error) */
  PolyUOp *bad = poly_uop_arange(ctx, 0.0, 5.0, 0.0);
  ASSERT_TRUE(bad == NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_arange_fractional_step) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *ar = poly_uop_arange(ctx, 0.0, 1.0, 0.3);
  ASSERT_NOT_NULL(ar);
  /* ceil((1.0-0.0)/0.3 - 1e-12) = ceil(3.333... - eps) = 4 */
  PolyUOp *out = poly_uop_buffer_f32(ctx, 4);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, ar));
  float result[4] = {0};
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(out, result);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);
  float expected[] = {0.0f, 0.3f, 0.6f, 0.9f};
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(result[i], expected[i], 1e-6f);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_eye_edge_cases) {
  PolyCtx *ctx = poly_ctx_new();
  /* eye(1) -> [[1.0]] */
  PolyUOp *e1 = poly_uop_eye(ctx, 1);
  ASSERT_NOT_NULL(e1);
  PolyUOp *o1 = poly_uop_buffer_f32(ctx, 1);
  float r1[1] = {0};
  PolyTestBufferView b1 = POLY_TEST_HOST_VIEW(o1, r1);
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, o1, e1)), &b1, 1
      ),
      0
  );
  ASSERT_FLOAT_EQ(r1[0], 1.0f, 1e-7f);
  /* eye(0) -> non-NULL zero-length buffer */
  PolyUOp *e0 = poly_uop_eye(ctx, 0);
  ASSERT_NOT_NULL(e0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_tril_triu_diagonal_offset) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[2] = {3, 3};
  PolyUOp *ones = poly_uop_full(ctx, shape, 2, 1.0);
  ASSERT_NOT_NULL(ones);

  /* tril(diagonal=1): keeps main diagonal + 1 superdiagonal
   * [[1,1,0],[1,1,1],[1,1,1]] -> sum=8 */
  PolyUOp *tl1 = poly_uop_tril(ctx, ones, 1);
  ASSERT_NOT_NULL(tl1);
  PolyUOp *sum_tl = poly_uop_sum_reduce(ctx, poly_uop_sum_reduce(ctx, tl1, 1, 1), 0, 0);
  PolyUOp *buf = poly_uop_buffer_f32(ctx, 1);
  float out[1] = {0};
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(buf, out);
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, buf, sum_tl)), &bind, 1
      ),
      0
  );
  ASSERT_FLOAT_EQ(out[0], 8.0f, 1e-5f);

  /* triu(diagonal=-1): keeps main diagonal + 1 subdiagonal
   * [[1,1,1],[1,1,1],[0,1,1]] -> sum=8 */
  PolyUOp *tu1 = poly_uop_triu(ctx, ones, -1);
  ASSERT_NOT_NULL(tu1);
  PolyUOp *sum_tu = poly_uop_sum_reduce(ctx, poly_uop_sum_reduce(ctx, tu1, 1, 1), 0, 0);
  PolyUOp *buf2 = poly_uop_buffer_f32(ctx, 1);
  float out2[1] = {0};
  PolyTestBufferView bind2 = POLY_TEST_HOST_VIEW(buf2, out2);
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, buf2, sum_tu)), &bind2, 1
      ),
      0
  );
  ASSERT_FLOAT_EQ(out2[0], 8.0f, 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_tril_zeros_check) {
  /* Verify masked-out elements are exactly zero, not just correct sum. */
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[2] = {3, 3};
  PolyUOp *ones = poly_uop_full(ctx, shape, 2, 1.0);
  PolyUOp *tl = poly_uop_tril(ctx, ones, 0);
  ASSERT_NOT_NULL(tl);
  PolyUOp *out = poly_uop_buffer_f32(ctx, 9);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_test_store_to_buffer(ctx, out, tl));
  float result[9] = {0};
  PolyTestBufferView bind = POLY_TEST_HOST_VIEW(out, result);
  ASSERT_INT_EQ(poly_test_realize_buffer_views(ctx, sink, &bind, 1), 0);
  /* Row-major: [[1,0,0],[1,1,0],[1,1,1]] */
  float expected[9] = {1, 0, 0, 1, 1, 0, 1, 1, 1};
  for (int i = 0; i < 9; i++)
    ASSERT_FLOAT_EQ(result[i], expected[i], 1e-7f);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, c5_linspace_edge_cases) {
  PolyCtx *ctx = poly_ctx_new();

  /* Single point: linspace(3,7,1) -> {3.0} (start) */
  PolyUOp *ls1 = poly_uop_linspace(ctx, 3.0, 7.0, 1);
  ASSERT_NOT_NULL(ls1);
  PolyUOp *o1 = poly_uop_buffer_f32(ctx, 1);
  float r1[1] = {0};
  PolyTestBufferView b1 = POLY_TEST_HOST_VIEW(o1, r1);
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, o1, ls1)), &b1, 1
      ),
      0
  );
  ASSERT_FLOAT_EQ(r1[0], 3.0f, 1e-7f);

  /* start == stop: linspace(5,5,3) -> {5,5,5} */
  PolyUOp *ls2 = poly_uop_linspace(ctx, 5.0, 5.0, 3);
  ASSERT_NOT_NULL(ls2);
  PolyUOp *o2 = poly_uop_buffer_f32(ctx, 3);
  float r2[3] = {0};
  PolyTestBufferView b2 = POLY_TEST_HOST_VIEW(o2, r2);
  ASSERT_INT_EQ(
      poly_test_realize_buffer_views(
          ctx, poly_uop_sink1(ctx, poly_uop_store_val(ctx, o2, ls2)), &b2, 1
      ),
      0
  );
  for (int i = 0; i < 3; i++)
    ASSERT_FLOAT_EQ(r2[i], 5.0f, 1e-7f);

  /* steps=0 -> non-NULL zero-length buffer */
  PolyUOp *ls0 = poly_uop_linspace(ctx, 0.0, 1.0, 0);
  ASSERT_NOT_NULL(ls0);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(wasm, abi_version) {
  ASSERT_INT_EQ(poly_abi_version(), POLYGRAD_ABI_VERSION);
  ASSERT_TRUE(poly_abi_version() >= 1);
  PASS();
}

/* C3: Float64 pipeline tests */

TEST(f64, const_typed) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *cf32 = poly_uop_const_typed(ctx, POLY_FLOAT32, 3.14);
  ASSERT_TRUE(poly_dtype_eq(cf32->dtype, POLY_FLOAT32));
  PolyUOp *cf64 = poly_uop_const_typed(ctx, POLY_FLOAT64, 3.14);
  ASSERT_TRUE(poly_dtype_eq(cf64->dtype, POLY_FLOAT64));
  PolyUOp *ci32 = poly_uop_const_typed(ctx, POLY_INT32, 42.0);
  ASSERT_TRUE(poly_dtype_eq(ci32->dtype, POLY_INT32));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(f64, vecadd_e2e) {
  int N = 8;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_uop_buffer_f64(ctx, N);
  PolyUOp *b = poly_uop_buffer_f64(ctx, N);
  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT64, N);
  PolyUOp *add = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out, add);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  double a_d[8], b_d[8], o_d[8];
  for (int i = 0; i < N; i++) {
    a_d[i] = (double)(i + 1) * 1.1;
    b_d[i] = (double)(i + 1) * 2.2;
  }

  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(out, o_d),
      POLY_TEST_HOST_VIEW(a, a_d),
      POLY_TEST_HOST_VIEW(b, b_d),
  };
  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);
  for (int i = 0; i < N; i++)
    ASSERT_FLOAT_EQ(o_d[i], a_d[i] + b_d[i], 1e-14);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(f64, exp_log_roundtrip) {
  /* exp(log(x)) roundtrip with f64 buffers.
   * poly_uop_log/poly_uop_exp use f32 constants internally (1/ln2, ln2 via cf()).
   * This limits precision to ~1e-7 even with f64 buffers. The test verifies
   * that the f64 renderer path works (exp2/log2 instead of exp2f/log2f)
   * and that f64 buffer I/O is correct. Full f64 precision requires
   * dtype-aware composed ops (future work). */
  int N = 4;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = poly_uop_buffer_f64(ctx, N);
  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT64, N);
  PolyUOp *lx = poly_uop_log(ctx, x);
  PolyUOp *elx = poly_uop_exp(ctx, lx);
  PolyUOp *store = poly_test_store_to_buffer(ctx, out, elx);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  double x_d[4] = {0.5, 1.0, 2.71828, 100.0};
  double o_d[4] = {0};

  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(out, o_d),
      POLY_TEST_HOST_VIEW(x, x_d),
  };
  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 2);
  ASSERT_INT_EQ(ret, 0);
  for (int i = 0; i < N; i++) {
    double rel_err = fabs(o_d[i] - x_d[i]) / fabs(x_d[i]);
    ASSERT_TRUE(rel_err < 1e-5);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(f64, value_and_grad) {
  /* Quadratic loss with f64 buffers: loss = sum(p*p), grad = 2*p */
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p = poly_uop_buffer_f64(ctx, 4);
  PolyUOp *sq = poly_uop_alu2(ctx, POLY_OP_MUL, p, p);
  int64_t axes[] = {0};
  PolyUOp *loss = poly_uop_reduce_axis(ctx, POLY_OP_ADD, sq, axes, 1);
  PolyUOp *grad = poly_uop_grad(ctx, loss, p);
  ASSERT_NOT_NULL(grad);

  double p_data[4] = {1.0, 2.0, -3.0, 4.0};
  double loss_out[1] = {0};
  double grad_out[4] = {0};
  PolyUOp *loss_buf = poly_uop_buffer_f64(ctx, 1);
  PolyUOp *grad_buf = poly_uop_buffer_f64(ctx, 4);
  PolyUOp *sink = poly_uop_sink_n(
      ctx,
      (PolyUOp *[]){
          poly_uop_store_val(ctx, loss_buf, loss),
          poly_uop_store_val(ctx, grad_buf, grad),
      },
      2
  );
  PolyTestBufferView bindings[] = {
      POLY_TEST_HOST_VIEW(p, p_data),
      POLY_TEST_HOST_VIEW(loss_buf, loss_out),
      POLY_TEST_HOST_VIEW(grad_buf, grad_out),
  };
  int ret = poly_test_realize_buffer_views(ctx, sink, bindings, 3);
  ASSERT_INT_EQ(ret, 0);
  /* loss = 1 + 4 + 9 + 16 = 30 */
  ASSERT_FLOAT_EQ(loss_out[0], 30.0, 1e-12);
  /* grad = 2 * p */
  ASSERT_FLOAT_EQ(grad_out[0], 2.0, 1e-12);
  ASSERT_FLOAT_EQ(grad_out[1], 4.0, 1e-12);
  ASSERT_FLOAT_EQ(grad_out[2], -6.0, 1e-12);
  ASSERT_FLOAT_EQ(grad_out[3], 8.0, 1e-12);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(nn, special_math_atan_accuracy_and_derivatives) {
  ASSERT_TRUE(signbit(eval_scalar_f32(poly_uop_atan, -0.0f)));
  ASSERT_TRUE(signbit(eval_scalar_f64(poly_uop_atan, -0.0)));
  ASSERT_TRUE(!signbit(eval_scalar_f64(poly_uop_atan, 0.0)));
  ASSERT_TRUE(eval_derivative_f64(poly_uop_atan, -0.0, 1) == 1.0);
  const double xs[] = {-1e200, -100, -1,   -.4142135623730951, -1e-12, 0, 1e-12, .4142135623730951,
                       1,      100,  1e200};
  for (size_t i = 0; i < sizeof(xs) / sizeof(*xs); i++) {
    double x = xs[i], actual = eval_scalar_f64(poly_uop_atan, x);
    ASSERT_TRUE(isfinite(actual));
    ASSERT_TRUE(fabs(actual - atan(x)) <= 3e-16);
    if (fabs(x) < 101) {
      double g = 1 / (1 + x * x);
      ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_atan, x, 1) - g) < 1e-13);
      ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_atan, x, 2) + 2 * x * g * g) < 1e-12);
    }
  }
  ASSERT_TRUE(fabs(eval_scalar_f32(poly_uop_atan, 1e20f) - (float)1.57079632679489661923) < 2e-7);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_atan, NAN)));
  PASS();
}

TEST(nn, special_math_inverse_log_normal_cdf) {
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_ndtri_exp, -800) + 39.88469483825668) < 3e-13);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_ndtri_exp, -1e-20) - 9.262340089798409) < 2e-13);
  ASSERT_TRUE(fabsf(eval_scalar_f32(poly_uop_ndtri_exp, -1000) + 44.6157487319694f) < 1e-5f);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_ndtri_exp, -INFINITY) == -INFINITY);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_ndtri_exp, 0) == INFINITY);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_ndtri_exp, 0.1)));
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_ndtri_exp, NAN)));
  /* At log(.5), q=0 and dq/dlogp = .5*sqrt(2*pi); d2q=dq. */
  ASSERT_TRUE(
      fabs(
          eval_derivative_f64(poly_uop_ndtri_exp, -0.69314718055994530942, 1) - 1.2533141373155003
      ) < 3e-13
  );
  ASSERT_TRUE(
      fabs(
          eval_derivative_f64(poly_uop_ndtri_exp, -0.69314718055994530942, 2) - 1.2533141373155003
      ) < 3e-13
  );
  PASS();
}

TEST(nn, special_math_log_erfcx) {
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_log_erfcx, 100) + 5.177585122664333) < 3e-14);
  ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_log_erfcx, -100) - 10000.69314718056) < 2e-11);
  ASSERT_TRUE(fabsf(eval_scalar_f32(poly_uop_log_erfcx, 1e20f) + 46.6240668f) < 1e-5f);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_log_erfcx, 0, 1) + 1.1283791670955126) < 3e-13);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_log_erfcx, 0, 2) - .7267604552648372) < 3e-13);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_log_erfcx, -INFINITY) == INFINITY);
  ASSERT_TRUE(eval_scalar_f64(poly_uop_log_erfcx, INFINITY) == -INFINITY);
  ASSERT_TRUE(isnan(eval_scalar_f64(poly_uop_log_erfcx, NAN)));
  PASS();
}

TEST(nn, special_math_small_changes) {
  double values[] = {-0.999, -0.5, -1e-4,        -0.0001953125, -1e-12, 0,
                     1e-12,  1e-4, 0.0001953125, 0.5,           1};
  for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
    double x = values[i];
    ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_log1p, x) - log1p(x)) <= 3e-14 * fabs(log1p(x)));
    ASSERT_TRUE(fabs(eval_scalar_f64(poly_uop_expm1, x) - expm1(x)) <= 3e-14 * fabs(expm1(x)));
    float y = (float)x;
    ASSERT_TRUE(fabs(eval_scalar_f32(poly_uop_log1p, y) - log1p(y)) <= 2e-6 * fabs(log1p(y)));
    ASSERT_TRUE(fabs(eval_scalar_f32(poly_uop_expm1, y) - expm1(y)) <= 2e-6 * fabs(expm1(y)));
  }
  ASSERT_TRUE(signbit(eval_scalar_f64(poly_uop_log1p, -0.0)));
  ASSERT_TRUE(signbit(eval_scalar_f64(poly_uop_expm1, -0.0)));
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_log1p, 0, 2) + 1) < 1e-14);
  ASSERT_TRUE(fabs(eval_derivative_f64(poly_uop_expm1, 0, 2) - 1) < 1e-14);
  PASS();
}
