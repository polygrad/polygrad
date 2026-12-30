/*
 * test_model.c -- Tests for PolyModel runtime
 */

#include "test_harness.h"
#include "../src/model.h"
#include "../src/models/models.h"
#include "../src/models/layers.h"
#include "../src/models/factory.h"
#include "../src/models/mlp.h"
#include "../src/models/gpt2.h"
#include "../src/models/qwen3.h"
#include "../src/codegen/codegen.h"
#include "../src/ctx.h"
#include "../src/engine/jit.h"
#include "../src/engine/realize.h"
#include "../src/engine/schedule.h"
#include "../src/ir.h"
#include "../src/bundle.h"
#include "../src/frontend.h"
#include "../src/engine/schedule.h"
#include "../src/nn/optim.h"
#include "../src/tensor.h"
#include "../src/device.h"
#include "../src/safetensors.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "../src/models/transformer.h"

static int test_find_model_buf(PolyModel *inst, const char *name);

TEST(model, metadata_rejects_lossy_and_ambiguous_json) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *m = poly_model_new(ctx, NULL);
  const char *invalid[] = {
      "{\"n\":1,\"n\":2}", "{\"a\":[{\"n\":1,\"\\u006e\":2}]}", "{\"s\":\"abc\\u0000def\"}",
      "{\"n\":1e400}", "{} trailing"};
  ASSERT_INT_EQ(poly_model_set_metadata(m, "{\"kept\":1}"), 0);
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
    ASSERT_INT_EQ(poly_model_set_metadata_key(m, "consumer", invalid[i]), -1);
    ASSERT_INT_EQ(poly_model_set_metadata(m, invalid[i]), -1);
    ASSERT_STR_EQ(poly_model_metadata(m), "{\"kept\":1}");
  }
  ASSERT_INT_EQ(
      poly_model_set_metadata_key(m, "consumer", " {\"s\":\"\\\\u0000\",\"a\":1,\"b\":1} \n"), 0
  );
  poly_model_free(m);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, application_metadata_preserves_reserved_keys_and_state) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *m = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(m);
  ASSERT_INT_EQ(poly_model_set_metadata(m, "{\"transformer\":{\"version\":1}}"), 0);
  PolyModelStateVersion before = poly_model_state_version(m);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "polyprob", "{\"site\":\"μ\"}"), 0);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "transformer", "{}"), -1);
  ASSERT_INT_EQ(poly_model_delete_metadata_key(m, "transformer"), -1);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "polygrad.future", "{}"), -1);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "polyprob", "{\"x\":\"a\\u0000b\"}"), -1);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "polyprob", "{\"a\\u0000b\":1}"), -1);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "polyprob", "{} trailing"), -1);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "polyprob", "1e999"), -1);
  char *text = poly_model_get_metadata_key(m, "transformer");
  ASSERT_STR_EQ(text, "{\"version\":1}");
  free(text);
  text = poly_model_get_metadata_key(m, "polyprob");
  ASSERT_STR_EQ(text, "{\"site\":\"μ\"}");
  free(text);
  ASSERT_INT_EQ(poly_model_set_metadata_key(m, "other", "\"\\\\u0000\""), 0);
  ASSERT_INT_EQ(poly_model_delete_metadata_key(m, "polyprob"), 0);
  ASSERT_TRUE(poly_model_get_metadata_key(m, "polyprob") == NULL);
  PolyModelStateVersion after = poly_model_state_version(m);
  ASSERT_TRUE(
      before.mutation == after.mutation && before.transient == after.transient &&
      before.reset == after.reset
  );
  poly_model_free(m);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, factory_error_is_always_failure_and_preserves_first_error) {
  ASSERT_FALSE(model_factory_error(NULL, "layers", "invalid dimension %d", 0));
  PolyDiagnostic err = {0};
  ASSERT_FALSE(model_factory_error(&err, "layers", "invalid dimension %d", 0));
  ASSERT_STR_EQ(err.code, "INVALID_ARGUMENT");
  ASSERT_STR_EQ(err.operation, "poly_model_from_config");
  ASSERT_STR_EQ(err.message, "layers: invalid dimension 0");
  ASSERT_FALSE(model_factory_error(&err, "loss", "later error"));
  ASSERT_STR_EQ(err.message, "layers: invalid dimension 0");
  char path[sizeof(err.message) + 1];
  memset(path, 'x', sizeof(path) - 1);
  path[sizeof(path) - 1] = '\0';
  err = (PolyDiagnostic){0};
  ASSERT_FALSE(model_factory_error(&err, path, "truncated"));
  ASSERT_STR_EQ(err.code, "INVALID_ARGUMENT");
  ASSERT_INT_EQ(err.message[sizeof(err.message) - 1], 0);
  PASS();
}

TEST(model, tabm_member_loss_batch_and_learning_rate) {
  PolyCtx *ctx = poly_ctx_new();
  const char *json = "{\"layers\":[1,1],\"n_ensemble\":2,\"batch_size\":4,\"loss\":\"mse\"}";
  PolyModel *m =
      poly_model_from_config(ctx, "tabm", json, (int)strlen(json), POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(m);
  float weights[] = {1, 3}, biases[] = {0, 0}, x[] = {1, 1}, y[] = {0, 0};
  ASSERT_EQ(poly_model_write_buf_named(m, "output.weight", weights, sizeof(weights)), 0);
  ASSERT_EQ(poly_model_write_buf_named(m, "output.bias", biases, sizeof(biases)), 0);
  int64_t shape[] = {2, 1};
  PolyIOBinding io[] = {
      {.name = "x",
       .data = x,
       .nbytes = sizeof(x),
       .dtype_id = poly_dtype_id_by_name("float32"),
       .shape = shape,
       .ndim = 2},
      {.name = "y",
       .data = y,
       .nbytes = sizeof(y),
       .dtype_id = poly_dtype_id_by_name("float32"),
       .shape = shape,
       .ndim = 2},
  };
  float loss;
  ASSERT_EQ(poly_model_value_and_grad(m, "loss", io, 2, &loss), 0);
  ASSERT_FLOAT_EQ(loss, 5, 1e-6);
  ASSERT_EQ(poly_model_set_optimizer(m, POLY_OPTIM_SGD, .1f, .9f, .999f, 1e-8f, 0), 0);
  ASSERT_EQ(poly_model_train_step(m, "loss", io, 2, &loss), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "output.weight", weights, sizeof(weights)), 0);
  ASSERT_FLOAT_EQ(weights[0], .9f, 1e-6);
  ASSERT_FLOAT_EQ(weights[1], 2.7f, 1e-6);
  PolyUOp *training_graph = poly_model_test_execution(m, true, false);
  ASSERT_EQ(poly_model_set_learning_rate(m, 0), 0);
  ASSERT_EQ(poly_model_train_step(m, "loss", io, 2, &loss), 0);
  ASSERT_TRUE(poly_model_test_execution(m, true, false) == training_graph);
  float unchanged[2];
  ASSERT_EQ(poly_model_read_buf_named(m, "output.weight", unchanged, sizeof(unchanged)), 0);
  ASSERT_EQ(memcmp(weights, unchanged, sizeof(weights)), 0);
  ASSERT_EQ(poly_model_set_learning_rate(m, -1), -1);
  ASSERT_EQ(poly_model_set_optimizer(m, POLY_OPTIM_ADAMW, .1f, .9f, .999f, 1e-8f, 0), 0);
  ASSERT_EQ(
      poly_model_set_optimizer_groups(
          m, "[{\"params\":[\"output.weight\"],\"lr\":0.1},{\"params\":[\"output.bias\"],\"lr\":0}]"
      ),
      0
  );
  ASSERT_EQ(poly_model_train_step(m, "loss", io, 2, &loss), 0);
  training_graph = poly_model_test_execution(m, true, false);
  ASSERT_EQ(poly_model_read_buf_named(m, "output.weight", weights, sizeof(weights)), 0);
  float moment[2], after_moment[2];
  ASSERT_EQ(poly_model_read_buf_named(m, "optim.adam.m.output.weight", moment, sizeof(moment)), 0);
  ASSERT_EQ(
      poly_model_set_optimizer_groups(
          m, "[{\"params\":[\"output.weight\"],\"lr\":0,\"weight_decay\":0.2},{\"params\":["
             "\"output.bias\"],\"lr\":0.2}]"
      ),
      0
  );
  ASSERT_EQ(
      poly_model_read_buf_named(
          m, "optim.adam.m.output.weight", after_moment, sizeof(after_moment)
      ),
      0
  );
  ASSERT_EQ(memcmp(moment, after_moment, sizeof(moment)), 0);
  ASSERT_EQ(poly_model_set_optimizer_groups(m, "[{\"params\":[\"output.weight\"]}]"), -1);
  ASSERT_EQ(
      poly_model_set_optimizer_groups(
          m, "[{\"params\":[\"output.weight\",\"output.weight\",\"output.bias\"]}]"
      ),
      -1
  );
  ASSERT_EQ(poly_model_train_step(m, "loss", io, 2, &loss), 0);
  ASSERT_TRUE(poly_model_test_execution(m, true, false) == training_graph);
  ASSERT_EQ(poly_model_read_buf_named(m, "output.weight", unchanged, sizeof(unchanged)), 0);
  ASSERT_EQ(memcmp(weights, unchanged, sizeof(weights)), 0);
  poly_model_free(m);
  poly_ctx_collect(ctx);
  ASSERT_EQ(ctx->n_tensors, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, input_requirements_reject_before_writes_and_survive_ir) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyModel *m = poly_model_new(ctx, NULL);
  PolyTensor *x = poly_model_input(m, "x", POLY_FLOAT32, (int64_t[]){2}, 1);
  PolyTensor *sum = poly_tensor_sum(ctx, x, (int64_t[]){0}, 1, false);
  PolyTensor *zero = poly_tensor_const_like_float(ctx, sum, 0);
  PolyTensor *ok = poly_tensor_alu2(ctx, POLY_OP_CMPLT, zero, sum);
  const char *inputs[] = {"x"}, *outputs[] = {"result"};
  ASSERT_EQ(poly_model_output(m, "result", sum), POLY_STATUS_OK);
  ASSERT_EQ(poly_model_entrypoint(m, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_EQ(poly_model_build(m, NULL), POLY_STATUS_OK);
  PolyBindingSpec bindings[] = {{"x", POLY_ROLE_INPUT, x, 0}, {"result", POLY_ROLE_OUTPUT, ok, 0}};
  PolyEntrypointSpec ep = {
      .name = "check", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1};
  PolyModel *check = poly_model_from_bindings(ctx, bindings, 2, &ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(check);
  /* PGIR22 ends at the controls table. A requirement-free v23 stream differs
   * only in its version and trailing zero requirement count. */
  int old_len = 0;
  uint8_t *old_ir = poly_model_export_ir(check, &old_len);
  ASSERT_NOT_NULL(old_ir);
  old_ir[4] = 22;
  PolyModel *old =
      poly_model_from_ir_into(ctx, old_ir, old_len - 4, NULL, 0, POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(old);
  poly_model_free(old);
  free(old_ir);
  ASSERT_EQ(poly_model_require(m, "missing", "positive sum required", check), POLY_STATUS_INVALID);
  ASSERT_EQ(poly_model_require(m, "forward", "positive sum required", m), POLY_STATUS_INVALID);
  ASSERT_EQ(poly_model_require(m, "forward", "positive sum required", check), POLY_STATUS_OK);
  ASSERT_EQ(poly_ctx_get_preferred_device(ctx), POLY_DEVICE_INTERP);
  poly_model_free(check); /* Parent owns an independent copy. */
  PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
  ASSERT_NOT_NULL(capture);
  PolyIOBinding captured_input = {.name = "x", .tensor = x};
  PolyTensor *captured_output = NULL;
  ASSERT_TRUE(poly_model_call_tensors(m, "forward", &captured_input, 1, &captured_output, 1) != 0);
  ASSERT_TRUE(captured_output == NULL);
  ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "input requirements") != NULL);
  poly_tensor_capture_end(capture);
  int len = 0;
  uint8_t *ir = poly_model_export_ir(m, &len);
  ASSERT_NOT_NULL(ir);
  PolyModel *loaded = poly_model_from_ir_into(ctx, ir, len, NULL, 0, POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(loaded);
  PolyIrSpec spec = {0};
  ASSERT_EQ(poly_ir_import_into(ctx, ir, len, &spec), 0);
  ASSERT_EQ(spec.n_requirements, 1);
  PolyIrRequirement original = spec.requirements[0];
  spec.requirements[0].ir = ir;
  spec.requirements[0].ir_len = len;
  int nested_len = 0;
  uint8_t *nested = poly_ir_export(&spec, &nested_len);
  ASSERT_NOT_NULL(nested);
  spec.requirements[0] = original;
  poly_ir_spec_free(&spec);
  ASSERT_TRUE(
      poly_model_from_ir_into(ctx, nested, nested_len, NULL, 0, POLY_DEVICE_INTERP, NULL) == NULL
  );
  PolyDiagnostic rejected;
  ASSERT_EQ(poly_ctx_error_copy(ctx, &rejected, sizeof(rejected)), 1);
  ASSERT_STR_EQ(rejected.code, "MODEL_LOAD_FAILED");
  ASSERT_STR_EQ(rejected.phase, "model.construct");
  free(nested);
  ASSERT_TRUE(poly_model_from_ir_into(ctx, ir, len - 1, NULL, 0, POLY_DEVICE_INTERP, NULL) == NULL);
  ASSERT_EQ(poly_ctx_error_copy(ctx, &rejected, sizeof(rejected)), 1);
  ASSERT_STR_EQ(rejected.phase, "model.import.ir");
  PolyModel *retry = poly_model_from_ir_into(ctx, ir, len, NULL, 0, POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(retry);
  ASSERT_EQ(poly_ctx_error_copy(ctx, &rejected, sizeof(rejected)), 0);
  poly_model_free(retry);
  free(ir);
  for (int pass = 0; pass < 2; pass++) {
    PolyModel *p = pass ? loaded : m;
    float good[] = {2, 3}, bad[] = {-5, -2}, actual[2] = {0};
    PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", good, POLY_FLOAT32);
    /* Fail the predicate's executable publication, not its boolean result. */
    ASSERT_EQ(poly_model_write_buf(p, test_find_model_buf(p, "x"), bad, sizeof(bad)), 0);
    poly_model_test_fail_residency_roots_after(0);
    ASSERT_TRUE(poly_model_call(p, "forward", &io, 1) != 0);
    ASSERT_STR_EQ(test_model_diagnostic(p).code, "INVALID_ARGUMENT");
    ASSERT_TRUE(strstr(test_model_diagnostic(p).details, "input check execution failed") != NULL);
    ASSERT_TRUE(strstr(test_model_diagnostic(p).message, "positive sum required") == NULL);
    ASSERT_TRUE(
        strstr(test_model_diagnostic(p).message, "entrypoint 'check' execution failed") != NULL
    );
    ASSERT_EQ(poly_model_read_buf(p, test_find_model_buf(p, "x"), actual, sizeof(actual)), 0);
    ASSERT_TRUE(!memcmp(actual, bad, sizeof(actual)));
    ASSERT_EQ(poly_model_call(p, "forward", &io, 1), 0);
    io.data = bad;
    ASSERT_TRUE(poly_model_call(p, "forward", &io, 1) != 0);
    ASSERT_TRUE(strstr(test_model_diagnostic(p).message, "positive sum required") != NULL);
    ASSERT_EQ(poly_model_read_buf(p, test_find_model_buf(p, "x"), actual, sizeof(actual)), 0);
    ASSERT_TRUE(!memcmp(actual, good, sizeof(actual)));
    io.data = good;
    ASSERT_EQ(poly_model_call(p, "forward", &io, 1), 0);
    poly_ctx_collect(ctx);
    ASSERT_EQ(poly_model_call(p, "forward", &io, 1), 0);
    int program_len = 99;
    ASSERT_TRUE(poly_model_export_program(p, &program_len) == NULL);
    ASSERT_EQ(program_len, 0);
  }
  poly_model_free(loaded);
  poly_model_free(m);
  poly_tensor_release(ok);
  poly_tensor_release(zero);
  poly_tensor_release(sum);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, imported_store_bounds_preserve_cache_bytes) {
  const char *json =
      "{\"hidden_size\":4,\"intermediate_size\":8,\"num_attention_heads\":1,"
      "\"num_hidden_layers\":1,\"vocab_size\":3,\"cache_capacity\":4,\"prefill_chunk_size\":2}";
  PolyModel *source =
      poly_model_from_config(NULL, "llama", json, (int)strlen(json), POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(source);
  for (int i = 0; i < poly_model_buf_count(source); i++) {
    if (poly_model_buf_role(source, i) != POLY_ROLE_PARAM) continue;
    size_t bytes = poly_model_buf_nbytes(source, i);
    void *zeros = calloc(1, bytes);
    ASSERT_NOT_NULL(zeros);
    ASSERT_EQ(poly_model_write_buf(source, i, zeros, bytes), 0);
    free(zeros);
  }
  int len = 0, weight_len = 0;
  uint8_t *ir = poly_model_export_ir(source, &len);
  uint8_t *weights = poly_model_export_weights(source, &weight_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  PolyModel *model = poly_model_from_ir(ir, len, weights, weight_len, NULL);
  ASSERT_NOT_NULL(model);
  ASSERT_EQ(poly_model_set_device(model, POLY_DEVICE_INTERP), 0);
  int cache_index = test_find_model_buf(model, "model.layers.0.cache_kv");
  ASSERT_TRUE(cache_index >= 0);
  size_t bytes = poly_model_buf_nbytes(model, cache_index);
  unsigned char *before_bytes = malloc(bytes), *after_bytes = malloc(bytes);
  ASSERT_NOT_NULL(before_bytes);
  ASSERT_NOT_NULL(after_bytes);
  memset(before_bytes, 0x3e, bytes);
  ASSERT_EQ(poly_model_write_buf(model, cache_index, before_bytes, bytes), 0);
  int32_t tokens[] = {1, 2};
  PolyIOBinding input = POLY_IO_BINDING_ARRAY("tokens_prefill", tokens, POLY_INT32);
  PolyControlBinding control = {"start_pos", 3};
  PolyModelStateVersion before = poly_model_state_version(model);
  int rc = poly_model_call_with_controls(model, "prefill", &input, 1, &control, 1);
  bool rejected = rc != 0 && strstr(test_model_diagnostic(model).message, "view bounds") &&
                  strstr(test_model_diagnostic(model).message, "start_pos=3") &&
                  strstr(test_model_diagnostic(model).message, "tokens_prefill[1]=2");
  bool unchanged = poly_model_state_version(model).mutation == before.mutation;
  unchanged &= poly_model_read_buf(model, cache_index, after_bytes, bytes) == 0 &&
               memcmp(before_bytes, after_bytes, bytes) == 0;
  free(after_bytes);
  free(before_bytes);
  poly_model_free(model);
  free(weights);
  free(ir);
  poly_model_free(source);
  ASSERT_TRUE(rejected);
  ASSERT_TRUE(unchanged);
  PASS();
}

TEST(model, decoder_rejects_before_writes_and_invalidates_partial_execution) {
  const char *json =
      "{\"hidden_size\":4,\"intermediate_size\":8,\"num_attention_heads\":1,"
      "\"num_hidden_layers\":1,\"vocab_size\":3,\"cache_capacity\":4,\"prefill_chunk_size\":2}";
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *m =
      poly_model_from_config(ctx, "llama", json, (int)strlen(json), POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(m);
  PolyTransformer *g = poly_transformer_from_model(m, NULL);
  ASSERT_NOT_NULL(g);
  for (int i = 0; i < poly_model_buf_count(m); i++) {
    if (poly_model_buf_role(m, i) != POLY_ROLE_PARAM) continue;
    size_t bytes = poly_model_buf_nbytes(m, i);
    float *data = malloc(bytes);
    ASSERT_NOT_NULL(data);
    for (size_t j = 0; j < bytes / sizeof(float); j++)
      data[j] = 0.125f;
    ASSERT_EQ(poly_model_write_buf(m, i, data, bytes), 0);
    free(data);
  }
  float out[3], cache[32], before[32];
  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(m, &ir_len);
  ASSERT_NOT_NULL(ir);
  PolyIrSpec spec = {0};
  ASSERT_EQ(poly_ir_import(ir, ir_len, &spec), 0);
  int found_sample = 0;
  for (int i = 0; i < spec.n_entrypoints; i++) {
    bool fused = !strcmp(spec.entrypoints[i].name, "decode_sample");
    if (!fused && strcmp(spec.entrypoints[i].name, "sample")) continue;
    found_sample++;
    int n = 0, random = 0, logs = 0, stores = 0;
    PolyUOp **nodes = poly_uop_toposort_alloc(spec.ctx, spec.entrypoints[i].sink, &n);
    ASSERT_NOT_NULL(nodes);
    for (int j = 0; j < n; j++) {
      random += nodes[j]->op == POLY_OP_THREEFRY;
      logs += nodes[j]->op == POLY_OP_LOG2;
      stores += nodes[j]->op == POLY_OP_STORE;
    }
    poly_uop_toposort_free(nodes);
    /* Pinned Gumbel-max needs both logarithms, graph RNG and its state write. */
    ASSERT_TRUE(random > 0 && logs >= 2 && stores >= 2);
    if (fused) ASSERT_TRUE(stores >= 3); /* Packed KV, RNG and sampled-token writes. */
  }
  ASSERT_EQ(found_sample, 2);
  PolyCtx *import_ctx = spec.ctx;
  poly_ir_spec_free(&spec);
  poly_ctx_destroy(import_ctx);
  free(ir);
  int32_t tokens[] = {0, 1, 2}, bad[] = {1, 3};
  ASSERT_EQ(poly_transformer_append(g, tokens, 2, out, 3), 0);
  ASSERT_EQ(poly_transformer_position(g), 2);
  PolyIOBinding input = POLY_IO_BINDING_BYTES("tokens_decode", tokens, sizeof(int32_t), POLY_INT32);
  PolyControlBinding invalid = {"start_pos", 4};
  ASSERT_TRUE(poly_model_call_with_controls(m, "decode", &input, 1, &invalid, 1) != 0);
  ASSERT_EQ(poly_transformer_position(g), 2);
  input.name = "tokens";
  ASSERT_EQ(poly_model_call(m, "forward", &input, 1), 0);
  ASSERT_EQ(poly_transformer_position(g), 2);
  ASSERT_EQ(poly_model_read_buf_named(m, "model.layers.0.cache_kv", before, sizeof(before)), 0);
  ASSERT_TRUE(poly_transformer_append(g, bad, 2, out, 3) != 0);
  ASSERT_EQ(poly_transformer_position(g), 2);
  ASSERT_EQ(poly_model_read_buf_named(m, "model.layers.0.cache_kv", cache, sizeof(cache)), 0);
  ASSERT_EQ(memcmp(cache, before, sizeof(cache)), 0);
  ASSERT_EQ(poly_model_reset_transient(m), 0);
  poly_transformer_test_fail_after(g, 1);
  ASSERT_TRUE(poly_transformer_append(g, tokens, 3, out, 3) != 0);
  ASSERT_EQ(poly_transformer_position(g), -1);
  ASSERT_EQ(poly_model_read_buf_named(m, "model.layers.0.cache_kv", cache, sizeof(cache)), 0);
  ASSERT_TRUE(cache[0] != 0); /* A real prefix write preceded the injected failure. */
  ASSERT_TRUE(poly_transformer_append(g, tokens, 1, out, 3) != 0);
  ASSERT_EQ(poly_model_reset_transient(m), 0);
  ASSERT_EQ(poly_transformer_position(g), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "model.layers.0.cache_kv", cache, sizeof(cache)), 0);
  for (int i = 0; i < 32; i++)
    ASSERT_FLOAT_EQ(cache[i], 0, 0);
  ASSERT_EQ(poly_transformer_append(g, tokens, 3, out, 3), 0);
  ASSERT_EQ(poly_transformer_position(g), 3);
  input.name = "tokens_decode";
  PolyControlBinding valid = {"start_pos", 0};
  ASSERT_EQ(poly_model_call_with_controls(m, "decode", &input, 1, &valid, 1), 0);
  ASSERT_EQ(poly_transformer_position(g), -1);
  ASSERT_EQ(poly_transformer_reset(g), 0);
  ASSERT_EQ(poly_transformer_start(g, tokens, 2), 0);
  int32_t next = -1;
  ASSERT_TRUE(poly_transformer_next(g, -1, &next) != 0);
  ASSERT_EQ(poly_transformer_position(g), 2);
  ASSERT_EQ(poly_transformer_next(g, 0, &next), 0);
  ASSERT_TRUE(next >= 0 && next < 3);
  poly_transformer_test_fail_after(g, 1);
  ASSERT_TRUE(poly_transformer_next(g, 0, &next) != 0);
  ASSERT_EQ(poly_transformer_position(g), -1);
  ASSERT_EQ(poly_transformer_reset(g), 0);
  ASSERT_EQ(poly_transformer_position(g), 0);
  poly_transformer_free(g);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, transformer_generation_reuses_output_storage) {
  const char *json =
      "{\"hidden_size\":4,\"intermediate_size\":8,\"num_attention_heads\":1,"
      "\"num_hidden_layers\":1,\"vocab_size\":3,\"cache_capacity\":16,\"prefill_chunk_size\":2}";
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *m =
      poly_model_from_config(ctx, "llama", json, (int)strlen(json), POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(m);
  for (int i = 0; i < poly_model_buf_count(m); i++) {
    if (poly_model_buf_role(m, i) != POLY_ROLE_PARAM) continue;
    size_t bytes = poly_model_buf_nbytes(m, i);
    float *data = malloc(bytes);
    ASSERT_NOT_NULL(data);
    for (size_t j = 0; j < bytes / sizeof(float); j++)
      data[j] = 0.125f;
    ASSERT_EQ(poly_model_write_buf(m, i, data, bytes), 0);
    free(data);
  }
  PolyTransformer *g = poly_transformer_from_model(m, NULL);
  ASSERT_NOT_NULL(g);
  int32_t tokens[] = {0, 1}, next = -1;
  ASSERT_EQ(poly_transformer_start(g, tokens, 2), 0);
  for (int i = 0; i < 3; i++)
    ASSERT_EQ(poly_transformer_next(g, 0, &next), 0);
  uint64_t order = ctx->next_tensor_order, bytes = ctx->mem_used;
  size_t misses = ctx->runtime_cache_misses;
  for (int i = 0; i < 8; i++) {
    ASSERT_EQ(poly_transformer_next(g, 0, &next), 0);
    ASSERT_TRUE(next >= 0 && next < 3);
    /* A Model-owned scalar output needs neither fresh Tensor snapshots nor
     * additional residency or compilation as the cache position advances. */
    ASSERT_EQ(ctx->next_tensor_order, order);
    ASSERT_EQ(ctx->mem_used, bytes);
    ASSERT_EQ(ctx->runtime_cache_misses, misses);
  }
  poly_transformer_free(g);
  poly_ctx_collect(ctx);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, portable_factory_allocates_only_active_binding_storage) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);
  MLPConfig cfg = poly_mlp_config_default();
  cfg.layers[0] = 16;
  cfg.layers[1] = 32;
  cfg.layers[2] = 4;
  cfg.n_layers = 3;
  cfg.loss = "none";
  PolyModel *model = poly_mlp_into(ctx, &cfg, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(model);
  poly_ctx_collect(ctx);
  uint64_t binding_bytes = 0;
  for (int i = 0; i < poly_model_buf_count(model); i++) {
    int64_t shape[POLY_MAX_DIMS];
    int ndim = poly_model_buf_shape(model, i, shape, POLY_MAX_DIMS);
    ASSERT_TRUE(ndim >= 0);
    int64_t numel = 1;
    for (int j = 0; j < ndim; j++)
      numel *= shape[j];
    /* This factory uses F32 and has no tied names. Portable identities must
     * not each retain a second, unused host allocation after activation. */
    binding_bytes += (uint64_t)numel * sizeof(float);
  }
  uint64_t resident_bytes = poly_ctx_mem_used_for_device(ctx, POLY_DEVICE_CPU);
  poly_model_free(model);
  poly_ctx_collect(ctx);
  ASSERT_INT_EQ(ctx->mem_used, 0);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(resident_bytes, binding_bytes);
  PASS();
}

TEST(model, capture_restores_author_and_retains_explicit_effects) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS);
  int64_t dims[] = {1};
  int dtype = poly_dtype_id_by_name("float32");
  PolyTensor *state =
      poly_tensor_full_float_by_id(ctx, dims, 1, 0, dtype, POLY_DEVICE_INTERP, true, false);
  PolyTensor *one =
      poly_tensor_full_float_by_id(ctx, dims, 1, 1, dtype, POLY_DEVICE_INTERP, false, false);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, dims, 1, POLY_DEVICE_INTERP);
  ASSERT_NOT_NULL(state);
  ASSERT_NOT_NULL(one);
  ASSERT_NOT_NULL(x);
  PolyUOp *before_logical = state->uop_logical, *before_physical = state->uop_physical;
  PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
  ASSERT_NOT_NULL(capture);
  ASSERT_TRUE(poly_tensor_capture_begin(ctx) == NULL);
  PolyTensor *increment = poly_tensor_alu2(ctx, POLY_OP_ADD, state, one);
  ASSERT_NOT_NULL(poly_tensor_assign(ctx, state, increment));
  PolyTensor *states[] = {state}, *outputs[] = {x}, *wrapped[] = {NULL};
  int mutable[] = {1};
  ASSERT_EQ(poly_tensor_capture_wrap(capture, states, mutable, 1, outputs, 1, wrapped), 0);
  ASSERT_EQ(state->uop_logical, before_logical);
  ASSERT_EQ(state->uop_physical, before_physical);
  ASSERT_EQ(wrapped[0]->uop_logical->op, POLY_OP_AFTER);
  ASSERT_EQ(wrapped[0]->uop_logical->n_src, 2);
  ASSERT_EQ(wrapped[0]->uop_logical->src[1]->op, POLY_OP_AFTER);
  ASSERT_EQ(wrapped[0]->uop_logical->src[1]->src[1]->op, POLY_OP_STORE);
  ASSERT_EQ(wrapped[0]->uop_logical->src[1]->src[1]->src[0], before_logical);
  ASSERT_EQ(wrapped[0]->uop_physical->src[1]->src[1]->src[0], before_physical);
  poly_tensor_capture_end(capture);
  PolyBindingSpec bindings[] = {
      {"x", POLY_ROLE_INPUT, x, 0},
      {"counter", POLY_ROLE_AUX, state, 0},
      {"prediction", POLY_ROLE_OUTPUT, wrapped[0], 0}};
  const char *inputs[] = {"x"}, *names[] = {"prediction"};
  PolyEntrypointSpec ep = {
      .name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = names, .n_outputs = 1};
  PolyModel *model = poly_model_from_bindings(ctx, bindings, 3, &ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(model);
  float value[] = {7}, counter;
  PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", value, POLY_FLOAT32);
  for (int i = 1; i <= 2; i++) {
    ASSERT_EQ(poly_model_call(model, "forward", &io, 1), 0);
    ASSERT_EQ(poly_model_read_buf(model, 1, &counter, sizeof(counter)), 0);
    ASSERT_FLOAT_EQ(counter, i, 0);
  }
  poly_model_free(model);
  poly_tensor_release(wrapped[0]);
  poly_tensor_release(increment);
  poly_tensor_release(x);
  poly_tensor_release(one);
  poly_tensor_release(state);
  poly_ctx_destroy(ctx);
  PASS();
}

extern void poly_test_tensor_alloc_fail_after(int count);

TEST(model, captured_calls_share_bindings_without_executing_child) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS);
  int64_t dims[] = {2};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, dims, 1, POLY_DEVICE_INTERP);
  PolyTensor *w = poly_tensor_full_float_by_id(
      ctx, dims, 1, 2, poly_dtype_id_by_name("float32"), POLY_DEVICE_INTERP, true, false
  );
  PolyTensor *y = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  PolyTensor *training = poly_tensor_full_float_by_id(
      ctx, dims, 1, 17, poly_dtype_id_by_name("float32"), POLY_DEVICE_INTERP, true, false
  );
  PolyTensor *fit = poly_tensor_alu2(ctx, POLY_OP_ADD, x, training);
  PolyBindingSpec bindings[] = {
      {"x", POLY_ROLE_INPUT, x, 0},
      {"w", POLY_ROLE_PARAM, w, 0},
      {"y", POLY_ROLE_OUTPUT, y, 0},
      {"data", POLY_ROLE_AUX, training, 0},
      {"fit", POLY_ROLE_OUTPUT, fit, 0}};
  const char *inputs[] = {"x"}, *names[] = {"y"};
  PolyEntrypointSpec ep[] = {
      {.name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = names, .n_outputs = 1},
      {.name = "fit",
       .inputs = inputs,
       .n_inputs = 1,
       .outputs = (const char *[]){"fit"},
       .n_outputs = 1}};
  PolyModel *child = poly_model_from_bindings(ctx, bindings, 5, ep, 2, NULL, NULL);
  ASSERT_NOT_NULL(child);
  /* Placing another Model may change the Runtime default, not this child. */
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);
  PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
  ASSERT_NOT_NULL(capture);
  PolyTensor *value = poly_tensor_retain(x);
  size_t artifacts = ctx->runtime_cache_misses;
  for (int i = 0; i < 3; i++) {
    PolyIOBinding io = {.name = "x", .tensor = value};
    PolyTensor *next = NULL;
    ASSERT_EQ(poly_model_call_tensors(child, "forward", &io, 1, &next, 1), 0);
    ASSERT_NOT_NULL(next);
    ASSERT_EQ(poly_tensor_device(next), POLY_DEVICE_INTERP);
    poly_tensor_release(value);
    value = next;
  }
  ASSERT_EQ(ctx->runtime_cache_misses, artifacts);
  PolyTensor *state = poly_tensor_capture_binding(capture, 0);
  ASSERT_NOT_NULL(state);
  ASSERT_EQ(poly_tensor_device(state), POLY_DEVICE_INTERP);
  ASSERT_TRUE(poly_tensor_capture_binding(capture, 1) == NULL);
  /* Fail at the source, binding, output target and returned value. Even
   * failures after registration must leave the prior binding intact. */
  PolyIOBinding fit_input = {.name = "x", .tensor = x};
  PolyTensor *discarded = NULL;
  int live = ctx->n_tensors;
  for (int fail = 0; fail < 4; fail++) {
    poly_test_tensor_alloc_fail_after(fail);
    int rc = poly_model_call_tensors(child, "fit", &fit_input, 1, &discarded, 1);
    poly_test_tensor_alloc_fail_after(-1);
    ASSERT_TRUE(rc != 0 && !discarded);
    ASSERT_EQ(ctx->n_tensors, live);
    ASSERT_TRUE(poly_tensor_capture_binding(capture, 1) == NULL);
  }
  ASSERT_EQ(poly_model_call_tensors(child, "fit", &fit_input, 1, &discarded, 1), 0);
  poly_tensor_release(discarded);
  PolyTensor *fit_state = poly_tensor_capture_binding(capture, 1);
  ASSERT_NOT_NULL(fit_state);
  poly_tensor_release(fit_state);
  poly_model_free(child);
  PolyTensor *wrapped = NULL;
  int immutable = 0;
  ASSERT_EQ(poly_tensor_capture_wrap(capture, &state, &immutable, 1, &value, 1, &wrapped), 0);
  PolyTensor *first = poly_tensor_capture_binding(capture, 0);
  ASSERT_TRUE(first == state);
  poly_tensor_release(first);
  ASSERT_TRUE(poly_tensor_capture_binding(capture, 1) == NULL);
  poly_tensor_capture_end(capture);
  bindings[1].tensor = state;
  bindings[2].tensor = wrapped;
  PolyModel *parent = poly_model_from_bindings(ctx, bindings, 3, ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(parent);
  float data[] = {1, 1}, result[2];
  PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", data, POLY_FLOAT32);
  ASSERT_EQ(poly_model_call(parent, "forward", &io, 1), 0);
  ASSERT_EQ(poly_model_read_buf_named(parent, "y", result, sizeof(result)), 0);
  ASSERT_FLOAT_EQ(result[0], 8, 0.0);
  ASSERT_FLOAT_EQ(result[1], 8, 0.0);
  poly_model_free(parent);
  poly_tensor_release(wrapped);
  poly_tensor_release(value);
  poly_tensor_release(state);
  poly_tensor_release(fit);
  poly_tensor_release(training);
  poly_tensor_release(y);
  poly_tensor_release(w);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, captured_bindings_follow_storage_across_wrapped_passes) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS);
  PolyTensor *matrix =
      poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){2, 3}, 2, POLY_DEVICE_INTERP);
  PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
  PolyTensor *bound = poly_tensor_capture_bind(capture, matrix);
  ASSERT_NOT_NULL(bound);
  PolyTensor *eval = NULL;
  ASSERT_EQ(poly_tensor_capture_wrap(capture, NULL, NULL, 0, &matrix, 1, &eval), 0);
  ASSERT_TRUE(poly_tensor_capture_binding(capture, 0) == NULL);
  /* A folded view reaches the fresh storage without its original RESHAPE.
   * The first pass shared physical bytes but used a different logical owner. */
  const PolyUOp *id = poly_uop_get_buffer_identity(bound->uop_logical);
  ASSERT_TRUE(id && id != bound->uop_logical);
  PolyTensor *flat = poly_tensor_create_with_roots(
      ctx, (PolyUOp *)id, (PolyUOp *)poly_uop_get_buffer_identity(bound->uop_physical),
      POLY_TENSOR_VALUE, POLY_DEVICE_INTERP
  );
  PolyTensor *loss = NULL;
  ASSERT_EQ(poly_tensor_capture_wrap(capture, NULL, NULL, 0, &flat, 1, &loss), 0);
  PolyTensor *selected = poly_tensor_capture_binding(capture, 0);
  ASSERT_TRUE(selected == bound);
  poly_tensor_capture_end(capture);
  poly_tensor_release(selected);
  poly_tensor_release(loss);
  poly_tensor_release(flat);
  poly_tensor_release(eval);
  poly_tensor_release(bound);
  poly_tensor_release(matrix);
  ASSERT_EQ(ctx->n_tensors, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, bindings_enforce_authored_state_roles) {
  for (int role = POLY_ROLE_PARAM; role <= POLY_ROLE_AUX; role++) {
    /* Outputs are declared values, not author-writable state bindings. */
    if (role == POLY_ROLE_OUTPUT) continue;
    PolyCtx *ctx = poly_ctx_new();
    poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS);
    PolyTensor *state = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1}, 1, POLY_DEVICE_CPU);
    PolyTensor *one = poly_tensor_full_float_by_id(
        ctx, (int64_t[]){1}, 1, 1, poly_dtype_id_by_name("float32"), POLY_DEVICE_CPU, false, false
    );
    PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
    ASSERT_NOT_NULL(poly_tensor_assign(ctx, state, one));
    PolyTensor *wrapped = NULL;
    int mutable = 1;
    ASSERT_EQ(poly_tensor_capture_wrap(capture, &state, &mutable, 1, &one, 1, &wrapped), 0);
    poly_tensor_capture_end(capture);
    PolyBindingSpec bindings[] = {
        {"state", role, state, 0}, {"result", POLY_ROLE_OUTPUT, wrapped, 0}};
    const char *inputs[] = {"state"}, *outputs[] = {"result", "state"};
    PolyEntrypointSpec entry = {
        .name = "write",
        .inputs = inputs,
        .n_inputs = role == POLY_ROLE_INPUT || role == POLY_ROLE_TARGET,
        .outputs = outputs,
        .n_outputs = role == POLY_ROLE_OUTPUT ? 2 : 1};
    PolyModel *model = poly_model_from_bindings(ctx, bindings, 2, &entry, 1, NULL, NULL);
    bool admitted = model != NULL;
    poly_model_free(model);
    poly_tensor_release(wrapped);
    poly_tensor_release(one);
    poly_tensor_release(state);
    poly_ctx_destroy(ctx);
    ASSERT_EQ(admitted, role == POLY_ROLE_AUX || role == POLY_ROLE_OUTPUT);
  }
  PASS();
}

TEST(model, capture_rejects_execution_and_undeclared_writes) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  int64_t dims[] = {1};
  int dtype = poly_dtype_id_by_name("float32");
  PolyTensor *state =
      poly_tensor_full_float_by_id(ctx, dims, 1, 0, dtype, POLY_DEVICE_INTERP, true, false);
  PolyTensor *one =
      poly_tensor_full_float_by_id(ctx, dims, 1, 1, dtype, POLY_DEVICE_INTERP, false, false);
  PolyUOp *before = state->uop_physical;
  for (int execution = 0; execution < 2; execution++) {
    PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
    ASSERT_NOT_NULL(capture);
    PolyTensor *increment = poly_tensor_alu2(ctx, POLY_OP_ADD, state, one);
    ASSERT_NOT_NULL(poly_tensor_assign(ctx, state, increment));
    PolyTensor *states[] = {state}, *outputs[] = {state}, *wrapped[] = {NULL};
    int mutable[] = {0};
    if (execution)
      ASSERT_TRUE(poly_realize_tensors(ctx, outputs, 1, wrapped) != 0);
    else
      ASSERT_TRUE(poly_tensor_capture_wrap(capture, states, mutable, 1, outputs, 1, wrapped) != 0);
    poly_tensor_capture_end(capture);
    ASSERT_EQ(state->uop_physical, before);
    poly_tensor_release(increment);
  }
  poly_tensor_release(one);
  poly_tensor_release(state);
  poly_ctx_destroy(ctx);
  PASS();
}

static void check_integer_controls(PolyDevice device, int *_passed, int *_failed) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, device);
  PolyModel *m = poly_model_new(ctx, NULL);
  PolyUOp *p =
      poly_uop_variable(ctx, "position", poly_arg_int(0), poly_arg_int(6), POLY_WEAKINT, 2, false);
  PolyTensor *x = poly_model_input(m, "x", POLY_FLOAT32, (int64_t[]){1}, 1);
  PolyTensor *position = poly_tensor_create_with_roots(ctx, p, p, POLY_TENSOR_VALUE, device);
  PolyTensor *y = poly_tensor_alu2(ctx, POLY_OP_ADD, x, position);
  ASSERT_NOT_NULL(y);
  ASSERT_EQ(poly_model_output(m, "y", y), POLY_STATUS_OK);
  ASSERT_EQ(
      poly_model_entrypoint(m, "forward", (const char *[]){"x"}, 1, (const char *[]){"y"}, 1, NULL),
      POLY_STATUS_OK
  );
  ASSERT_EQ(poly_model_control(m, "forward", "start", p), POLY_STATUS_OK);
  ASSERT_EQ(poly_model_control(m, "forward", "start", p), POLY_STATUS_INVALID);
  ASSERT_EQ(poly_model_build(m, NULL), POLY_STATUS_OK);
  int program_len = 123;
  ASSERT_TRUE(poly_model_export_program(m, &program_len) == NULL);
  ASSERT_EQ(program_len, 0);
  PolyUOp *unused =
      poly_uop_variable(ctx, "unused", poly_arg_int(0), poly_arg_int(4), POLY_WEAKINT, 1, false);
  ASSERT_EQ(poly_model_control(m, "forward", "unused", unused), POLY_STATUS_INVALID);
  ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "not used") != NULL);
  float input[] = {3}, output[1];
  PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", input, POLY_FLOAT32);
  PolyControlBinding c[] = {{"start", 4}, {"start", 4}};
  float loss = 123;
  ASSERT_TRUE(poly_model_train_step(m, "forward", &io, 1, &loss) != 0);
  ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "training") != NULL);
  ASSERT_TRUE(poly_model_value_and_grad(m, "forward", &io, 1, &loss) != 0);
  ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "training") != NULL);
  ASSERT_FLOAT_EQ(loss, 123, 0);
  ASSERT_EQ(poly_model_call_with_controls(m, "forward", &io, 1, c, 1), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "y", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], 7, 0);
  input[0] = 99;
  ASSERT_TRUE(poly_model_call_with_controls(m, "forward", &io, 1, c, 2) != 0);
  ASSERT_TRUE(poly_model_call(m, "forward", &io, 1) != 0);
  c[0].value = 3; /* The variable also declares divisibility, not just a range. */
  ASSERT_TRUE(poly_model_call_with_controls(m, "forward", &io, 1, c, 1) != 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "x", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], 3, 0);
  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(m, &ir_len);
  ASSERT_NOT_NULL(ir);
  /* The new table is last. Every partial row must release import ownership
   * without touching this live Model or its runtime. */
  for (int cut = ir_len - 16; cut < ir_len; cut++) {
    PolyIrSpec partial = {0};
    ASSERT_EQ(poly_ir_import_into(ctx, ir, cut, &partial), -1);
    ASSERT_EQ(partial.import_roots, NULL);
  }
  PolyModel *loaded = poly_model_from_ir_into(ctx, ir, ir_len, NULL, 0, device, NULL);
  ASSERT_NOT_NULL(loaded);
  c[0].value = 6;
  ASSERT_EQ(poly_model_call_with_controls(loaded, "forward", &io, 1, c, 1), 0);
  ASSERT_EQ(poly_model_read_buf_named(loaded, "y", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], 105, 0);
  poly_model_free(loaded);
  free(ir);
  poly_model_free(m);
  poly_tensor_release(y);
  poly_tensor_release(position);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, integer_controls_validate_before_writes_and_survive_import) {
  check_integer_controls(POLY_DEVICE_INTERP, _passed, _failed);
}

#ifdef POLY_HAS_X86
TEST_BACKEND(x86, integer_controls_survive_import) {
  check_integer_controls(POLY_DEVICE_X86, _passed, _failed);
}
#endif

TEST(model, staged_controls_reject_unused_and_objective_declarations) {
  for (int objective = 0; objective < 2; objective++) {
    PolyCtx *ctx = poly_ctx_new();
    poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
    PolyModel *m = poly_model_new(ctx, NULL);
    PolyTensor *x = poly_model_input(m, "x", POLY_FLOAT32, (int64_t[]){1}, 1);
    PolyUOp *p =
        poly_uop_variable(ctx, "p", poly_arg_int(0), poly_arg_int(3), POLY_WEAKINT, 1, false);
    PolyTensor *position =
        poly_tensor_create_with_roots(ctx, p, p, POLY_TENSOR_VALUE, POLY_DEVICE_INTERP);
    PolyTensor *y = poly_tensor_alu2(ctx, POLY_OP_ADD, x, objective ? position : x);
    ASSERT_EQ(poly_model_output(m, "y", y), POLY_STATUS_OK);
    PolyEntrypointOptions opts = {.objective = objective ? "y" : NULL};
    ASSERT_EQ(
        poly_model_entrypoint(
            m, "forward", (const char *[]){"x"}, 1, (const char *[]){"y"}, 1, &opts
        ),
        POLY_STATUS_OK
    );
    ASSERT_EQ(poly_model_control(m, "forward", "pos", p), POLY_STATUS_OK);
    PolyDiagnostic err = {0};
    ASSERT_EQ(poly_model_build(m, &err), POLY_STATUS_INVALID);
    ASSERT_TRUE(strstr(err.message, objective ? "training" : "not used") != NULL);
    poly_tensor_release(y);
    poly_tensor_release(position);
    poly_model_free(m);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(model, variable_invocations_preserve_result_owners) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyUOp *n = poly_uop_variable(
      ctx, "model_batch", poly_arg_int(1), poly_arg_int(32), POLY_WEAKINT, 1, false
  );
  PolyUOp *m = poly_uop_variable(
      ctx, "model_width", poly_arg_int(1), poly_arg_int(5), POLY_WEAKINT, 1, false
  );
  PolyUOp *dims[] = {poly_uop_bind(ctx, n, 17), poly_uop_bind(ctx, m, 2)};
  PolyTensor *x = poly_tensor_empty_uop_by_id(
      ctx, poly_dtype_id_by_name("float32"), dims, 2, POLY_DEVICE_INTERP
  );
  ASSERT_NOT_NULL(x);
  int64_t axes[] = {0, 1};
  PolyTensor *mean = poly_tensor_mean(ctx, x, axes, 2, false);
  ASSERT_NOT_NULL(mean);
  ASSERT_EQ(mean->uop_physical, poly_uop_mean_axes(ctx, x->uop_physical, axes, 2, false));
  ASSERT_EQ(mean->uop_logical, poly_uop_mean_axes(ctx, x->uop_logical, axes, 2, false));
  poly_tensor_release(mean);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, x, x);
  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "prediction", .role = POLY_ROLE_OUTPUT, .tensor = sum}};
  const char *inputs[] = {"x"}, *outputs[] = {"prediction"};
  PolyEntrypointSpec ep = {
      .name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1};
  PolyModel *model = poly_model_from_bindings(ctx, bindings, 2, &ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(model);
  float data[34], out[34];
  for (int i = 0; i < 34; i++)
    data[i] = (float)i;
  int64_t shape[] = {17, 2};
  PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", data, POLY_FLOAT32);
  io.shape = shape;
  io.ndim = 2;
  PolyTensor *first = NULL;
  ASSERT_EQ(poly_model_call_tensors(model, "forward", &io, 1, &first, 1), 0);
  ASSERT_NOT_NULL(first);
  shape[0] = 3;
  shape[1] = 3;
  io.nbytes = 9 * sizeof(float);
  ASSERT_EQ(poly_model_call(model, "forward", &io, 1), 0);
  int64_t current[2], lo[2], hi[2];
  ASSERT_EQ(poly_model_buf_current_shape(model, 1, current, 2), 2);
  ASSERT_EQ(current[0], 3);
  ASSERT_EQ(poly_model_buf_shape_bounds(model, 0, lo, hi, 2), 2);
  ASSERT_EQ(lo[0], 1);
  ASSERT_EQ(hi[0], 32);
  ASSERT_EQ(hi[1], 5);
  ASSERT_EQ(poly_model_read_buf(model, 1, out, 9 * sizeof(float)), 0);
  for (int i = 0; i < 9; i++)
    ASSERT_FLOAT_EQ(out[i], 2 * data[i], 0);
  int len = 0;
  ASSERT_TRUE(poly_model_export_program(model, &len) == NULL);
  poly_model_free(model);
  poly_tensor_release(sum);
  poly_tensor_release(x);
  ASSERT_EQ(poly_schedule_cache_clear(ctx), 0);
  poly_ctx_collect(ctx);
  ASSERT_EQ(poly_buffer_read(ctx, poly_uop_base(first->uop_physical), out, sizeof(out)), 0);
  for (int i = 0; i < 34; i++)
    ASSERT_FLOAT_EQ(out[i], 2 * data[i], 0);
  poly_tensor_release(first);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, tensor_io_snapshots_cross_input_aliases_before_host_writes) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyModel *m = poly_model_new(ctx, NULL);
  int64_t shape[] = {2};
  PolyTensor *x = poly_model_input(m, "x", POLY_FLOAT32, shape, 1);
  PolyTensor *y = poly_model_input(m, "y", POLY_FLOAT32, shape, 1);
  PolyTensor *difference = poly_tensor_alu2(ctx, POLY_OP_SUB, x, y);
  ASSERT_EQ(poly_model_output(m, "difference", difference), POLY_STATUS_OK);
  ASSERT_EQ(
      poly_model_entrypoint(
          m, "forward", (const char *[]){"x", "y"}, 2, (const char *[]){"difference"}, 1, NULL
      ),
      POLY_STATUS_OK
  );
  ASSERT_EQ(poly_model_build(m, NULL), POLY_STATUS_OK);
  float a[] = {1, 2}, b[] = {4, 8}, output[2];
  ASSERT_EQ(poly_model_set_device(m, POLY_DEVICE_INTERP), 0);
  PolyTensor *aliases[2];
  const char *names[] = {"x", "y"};
  for (int i = 0; i < 2; i++) {
    PolyUOp *buffer = poly_model_get_buffer(m, names[i]);
    aliases[i] =
        poly_tensor_create_with_roots(ctx, NULL, buffer, POLY_TENSOR_VALUE, POLY_DEVICE_INTERP);
    ASSERT_NOT_NULL(aliases[i]);
  }
  PolyIOBinding io[] = {{.name = "x", .tensor = aliases[1]}, {.name = "y", .tensor = aliases[0]}};
  ASSERT_EQ(poly_model_write_buf_named(m, "x", a, sizeof(a)), 0);
  ASSERT_EQ(poly_model_write_buf_named(m, "y", b, sizeof(b)), 0);
  ASSERT_EQ(poly_model_call(m, "forward", io, 2), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "difference", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], 3, 0);
  ASSERT_FLOAT_EQ(output[1], 6, 0);
  /* Host y is written before Tensor x is bound. x must retain y's old data. */
  io[1] = (PolyIOBinding)POLY_IO_BINDING_ARRAY("y", b, POLY_FLOAT32);
  ASSERT_EQ(poly_model_call(m, "forward", io, 2), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "difference", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], -3, 0);
  ASSERT_FLOAT_EQ(output[1], -6, 0);
  PolyTensor *flipped = poly_tensor_flip(ctx, aliases[1], (int64_t[]){0}, 1);
  ASSERT_NOT_NULL(flipped);
  io[0].tensor = flipped;
  io[1] = (PolyIOBinding)POLY_IO_BINDING_ARRAY("y", a, POLY_FLOAT32);
  ASSERT_EQ(poly_model_call(m, "forward", io, 2), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "difference", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], 7, 0);
  ASSERT_FLOAT_EQ(output[1], 2, 0);
  poly_tensor_release(flipped);
  poly_tensor_release(aliases[0]);
  poly_tensor_release(aliases[1]);
  poly_tensor_release(difference);
  poly_model_free(m);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, tensor_io_owns_outputs_and_rejects_invalid_bindings) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  int64_t shape[] = {2, 2};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 2, POLY_DEVICE_INTERP);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, x, x);
  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "prediction", .role = POLY_ROLE_OUTPUT, .tensor = sum},
  };
  const char *inputs[] = {"x"}, *outputs[] = {"prediction"};
  PolyEntrypointSpec ep = {
      .name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1};
  PolyModel *model = poly_model_from_bindings(ctx, bindings, 2, &ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(model);
  PolyTensor *input = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 2, POLY_DEVICE_INTERP);
  float data[] = {1, 2, 3, 4};
  ASSERT_EQ(poly_buffer_write(ctx, poly_uop_base(input->uop_physical), data, sizeof(data)), 0);
  PolyIOBinding io = {.name = "x", .tensor = input};
  PolyTensor *first = NULL, *second = NULL;
  uint64_t kernels_before = ctx->kernel_count;
  ASSERT_EQ(poly_model_call_tensors(model, "forward", &io, 1, &first, 1), 0);
  /* One input binding, one add, one independent output. A disjoint realized
   * input needs no preliminary snapshot before binding the named input. */
  ASSERT_EQ(ctx->kernel_count - kernels_before, 3);
  ASSERT_NOT_NULL(first);
  ASSERT_EQ(first->owner_refs, 1);
  ASSERT_TRUE(first->uop_logical == NULL);
  ASSERT_TRUE(first->source == NULL);
  ASSERT_TRUE(poly_uop_base(first->uop_physical) != poly_model_get_buffer(model, "prediction"));
  io.tensor = first;
  ASSERT_EQ(poly_model_call_tensors(model, "forward", &io, 1, &second, 1), 0);
  /* Ambiguous representation and an exact output-count mismatch fail without
   * publishing any handle or changing the previous output snapshot. */
  PolyTensor *rejected = first;
  io.data = data;
  ASSERT_EQ(poly_model_call_tensors(model, "forward", &io, 1, &rejected, 1), -1);
  ASSERT_TRUE(rejected == NULL);
  io.data = NULL;
  ASSERT_EQ(poly_model_call_tensors(model, "forward", &io, 1, &rejected, 0), -1);
  /* Equal storage lengths are not evidence of equal concrete shapes. Flat
   * host storage remains valid; explicit shape must match before any write. */
  PolyIOBinding host = POLY_IO_BINDING_ARRAY("x", data, POLY_FLOAT32);
  int64_t wrong_shape[] = {1, 4};
  host.shape = wrong_shape;
  host.ndim = 2;
  ASSERT_EQ(poly_model_call(model, "forward", &host, 1), -1);
  host.shape = shape;
  ASSERT_EQ(poly_model_call(model, "forward", &host, 1), 0);
  host.shape = NULL;
  ASSERT_EQ(poly_model_call(model, "forward", &host, 1), -1);
  host.ndim = 0;
  ASSERT_EQ(poly_model_call(model, "forward", &host, 1), 0);
  io.shape = shape;
  io.ndim = 2;
  ASSERT_EQ(poly_model_call(model, "forward", &io, 1), -1);
  poly_model_free(model);
  poly_schedule_cache_clear(ctx);
  poly_ctx_collect(ctx);
  float readback[4];
  ASSERT_EQ(
      poly_buffer_read(ctx, poly_uop_base(first->uop_physical), readback, sizeof(readback)), 0
  );
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(readback[i], 2 * data[i], 0);
  ASSERT_EQ(
      poly_buffer_read(ctx, poly_uop_base(second->uop_physical), readback, sizeof(readback)), 0
  );
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(readback[i], 4 * data[i], 0);
  poly_tensor_release(second);
  poly_tensor_release(first);
  poly_tensor_release(input);
  poly_tensor_release(sum);
  poly_tensor_release(x);
  poly_schedule_cache_clear(ctx);
  poly_ctx_collect(ctx);
  ASSERT_EQ(ctx->n_tensors, 0);
  poly_ctx_destroy(ctx);
}

TEST(model, family_factories_borrow_context_and_restore_defaults) {
  const char *types[] = {"mlp", "tabm", "nam", "gpt2"};
  const char *configs[] = {
      "{\"layers\":[2,3,1]}",
      "{\"layers\":[2,3,1],\"n_ensemble\":2}",
      "{\"n_features\":2,\"hidden_sizes\":[3],\"n_outputs\":1}",
      "{\"vocab_size\":8,\"n_embd\":4,\"n_head\":2,\"n_layer\":1,\"n_positions\":2}",
  };
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_NEVER);
  for (int i = 0; i < 4; i++) {
    PolyModel *a = poly_model_from_config(
        ctx, types[i], configs[i], (int)strlen(configs[i]), POLY_DEVICE_INTERP, NULL
    );
    PolyModel *b = poly_model_from_config(
        ctx, types[i], configs[i], (int)strlen(configs[i]), POLY_DEVICE_INTERP, NULL
    );
    ASSERT_NOT_NULL(a);
    ASSERT_NOT_NULL(b);
    ASSERT_PTR_EQ(poly_model_ctx(a), ctx);
    ASSERT_PTR_EQ(poly_model_ctx(b), ctx);
    const char *name = poly_model_param_name(a, 0);
    ASSERT_TRUE(poly_model_get_buffer(a, name) != poly_model_get_buffer(b, name));
    ASSERT_INT_EQ(poly_uop_device(poly_model_get_buffer(a, name)), POLY_DEVICE_INTERP);
    ASSERT_INT_EQ(poly_ctx_get_preferred_device(ctx), POLY_DEVICE_CPU);
    ASSERT_INT_EQ(poly_ctx_get_logical_policy(ctx), POLY_LOGICAL_NEVER);
    ctx->execution_depth++;
    ASSERT_TRUE(
        poly_model_from_config(
            ctx, types[i], configs[i], (int)strlen(configs[i]), POLY_DEVICE_INTERP, NULL
        ) == NULL
    );
    ctx->execution_depth--;
    poly_model_test_fail_residency_roots_after(0);
    PolyModel *failed = poly_model_from_config(
        ctx, types[i], configs[i], (int)strlen(configs[i]), POLY_DEVICE_INTERP, NULL
    );
    poly_model_test_fail_residency_roots_after(-1);
    ASSERT_TRUE(failed == NULL);
    ASSERT_INT_EQ(poly_ctx_get_preferred_device(ctx), POLY_DEVICE_CPU);
    ASSERT_INT_EQ(poly_ctx_get_logical_policy(ctx), POLY_LOGICAL_NEVER);
    poly_model_free(a);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_NOT_NULL(poly_model_get_sink(b, "forward"));
    poly_model_free(b);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    PolyCtxStats stats = {0};
    ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
    ASSERT_INT_EQ(stats.tensor_records, 0);
    ASSERT_INT_EQ(stats.mem_used, 0);
  }
  Qwen3Config cfg = poly_qwen3_config_default();
  cfg.vocab_size = 8;
  cfg.dim = 4;
  cfg.n_heads = 2;
  cfg.n_kv_heads = 1;
  cfg.n_layers = 1;
  cfg.hidden_dim = 8;
  cfg.max_seq_len = 2;
  cfg.n_heads = 0;
  ASSERT_TRUE(poly_qwen3_into(ctx, &cfg, POLY_DEVICE_INTERP) == NULL);
  cfg.n_heads = 2;
  GPT2Config invalid = poly_gpt2_config_default();
  invalid.n_head = 0;
  ASSERT_TRUE(poly_gpt2_into(ctx, &invalid, POLY_DEVICE_INTERP) == NULL);
  PolyModel *qwen = poly_qwen3_into(ctx, &cfg, POLY_DEVICE_INTERP);
  ASSERT_NOT_NULL(qwen);
  ASSERT_PTR_EQ(poly_model_ctx(qwen), ctx);
  ASSERT_INT_EQ(poly_ctx_get_preferred_device(ctx), POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_ctx_get_logical_policy(ctx), POLY_LOGICAL_NEVER);
  poly_model_free(qwen);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, composition_sequential_topology_and_cleanup) {
  const char *json =
      "{\"input\":{\"name\":\"x\",\"shape\":[1,2],\"dtype\":\"float32\"},"
      "\"layers\":[{\"name\":\"stack\",\"type\":\"repeat\",\"count\":2,"
      "\"body\":{\"type\":\"linear\",\"out_features\":2}}],\"output\":\"prediction\"}";
  PolyCtx *ctx = poly_ctx_new();
  PolyDiagnostic err = {0};
  for (int repeat = 0; repeat < 3; repeat++) {
    PolyModel *model =
        poly_model_from_config(ctx, "sequential", json, (int)strlen(json), POLY_DEVICE_AUTO, &err);
    ASSERT_NOT_NULL(model);
    ASSERT_INT_EQ(poly_model_param_count(model), 4);
    PolyUOp *sink = poly_model_get_sink(model, "forward");
    ASSERT_NOT_NULL(sink);
    int n = 0, buffers = 0, reductions = 0;
    PolyUOp **topo = poly_toposort_scratch(ctx, sink, &n);
    ASSERT_NOT_NULL(topo);
    /* Two linear applications keep distinct weight and bias identities plus
     * input/output storage; no Repeat or construction-runtime node remains. */
    for (int i = 0; i < n; i++) {
      buffers += topo[i]->op == POLY_OP_BUFFER;
      reductions += topo[i]->op == POLY_OP_REDUCE;
    }
    ASSERT_INT_EQ(buffers, 6);
    ASSERT_INT_EQ(reductions, 2);
    poly_model_free(model);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    PolyCtxStats stats = {0};
    ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
    ASSERT_INT_EQ(stats.tensor_records, 0);
    ASSERT_INT_EQ(stats.mem_used, 0);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, composition_invalid_cleanup) {
  const char *prefix =
      "{\"input\":{\"name\":\"x\",\"shape\":[1,2],\"dtype\":\"float32\"},\"layers\":[";
  const char *bad[] = {
      "{\"name\":\"a\",\"type\":\"linear\",\"out_features\":2},{\"name\":\"a\",\"type\":\"linear\","
      "\"out_features\":2}",
      "{\"name\":\"a\",\"type\":\"linear\",\"out_features\":2,\"activation\":\"bad\"}",
      "{\"name\":\"a\",\"type\":\"linear\",\"out_features\":1.5}",
      "{\"name\":\"a\",\"type\":\"repeat\",\"count\":1024,\"body\":{\"type\":\"identity\"}}",
      "{\"name\":\"a\",\"type\":\"repeat\",\"count\":2,\"body\":{\"type\":\"call\"}}",
      "{\"name\":\"a\",\"type\":\"reshape\",\"shape\":[3]}",
      "{\"name\":\"a\",\"type\":\"linear\",\"out_features\":2,\"bias\":1}",
  };
  PolyCtx *ctx = poly_ctx_new();
  for (int i = 0; i < (int)(sizeof(bad) / sizeof(bad[0])); i++) {
    char json[2048];
    snprintf(json, sizeof(json), "%s%s],\"output\":\"prediction\"}", prefix, bad[i]);
    PolyDiagnostic err = {0};
    PolyModel *model =
        poly_model_from_config(ctx, "sequential", json, (int)strlen(json), POLY_DEVICE_AUTO, &err);
    ASSERT_TRUE(model == NULL);
    ASSERT_TRUE(err.severity == 2 && err.message[0]);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    PolyCtxStats stats = {0};
    ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
    ASSERT_INT_EQ(stats.tensor_records, 0);
    ASSERT_INT_EQ(stats.mem_used, 0);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, composition_typed_bounded_mean) {
  const char *json = "{\"input\":{\"name\":\"x\",\"dtype\":\"int32\","
                     "\"shape\":[{\"name\":\"batch\",\"min\":1,\"max\":4},2]},"
                     "\"layers\":[{\"name\":\"average\",\"type\":\"mean\"}],\"output\":\"y\"}";
  PolyCtx *ctx = poly_ctx_new();
  PolyDiagnostic err = {0};
  PolyModel *model =
      poly_model_from_config(ctx, "sequential", json, (int)strlen(json), POLY_DEVICE_AUTO, &err);
  ASSERT_NOT_NULL(model);
  int64_t lo[2], hi[2], shape[] = {4, 2};
  ASSERT_EQ(poly_model_buf_shape_bounds(model, 0, lo, hi, 2), 2);
  ASSERT_EQ(lo[0], 1);
  ASSERT_EQ(hi[0], 4);
  int32_t data[] = {0, 1, 2, 3, 4, 5, 6, 7};
  PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", data, POLY_INT32);
  io.shape = shape;
  io.ndim = 2;
  int batches[] = {4, 1, 3};
  for (int i = 0; i < 3; i++) {
    shape[0] = batches[i];
    io.nbytes = (size_t)batches[i] * 2 * sizeof(int32_t);
    ASSERT_EQ(poly_model_call(model, "forward", &io, 1), 0);
    float value;
    ASSERT_EQ(poly_model_read_buf_named(model, "y", &value, sizeof(value)), 0);
    ASSERT_FLOAT_EQ(value, (batches[i] * 2 - 1) / 2.0f, 1e-6);
  }
  poly_model_free(model);
  poly_ctx_collect(ctx);
  PolyCtxStats stats = {0};
  ASSERT_EQ(poly_ctx_stats(ctx, &stats), 0);
  ASSERT_EQ(stats.tensor_records, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, composition_shape_validation_returns_before_using_dimensions) {
  /* Analyzer paths through def_error cannot continue as successful shape
   * validation. Exercise the public contract, including omitted error output. */
  const char *shapes[] = {
      "null",
      "{}",
      "[0]",
      "[-1]",
      "[1.5]",
      "[\"2\"]",
      "[1,1,1,1,1,1,1,1,1]",
      "[16777216,2]",
      "[{\"min\":1,\"max\":3},2]",
      "[{\"name\":\"n\",\"min\":3,\"max\":1},2]",
      "[2,{\"name\":\"n\",\"min\":1,\"max\":3}]"};
  PolyCtx *ctx = poly_ctx_new();
  for (int graph = 0; graph < 2; graph++) {
    for (int i = 0; i < (int)(sizeof(shapes) / sizeof(shapes[0])); i++) {
      char json[512];
      if (graph)
        snprintf(
            json, sizeof(json),
            "{\"inputs\":{\"x\":{\"shape\":%s,\"dtype\":\"float32\"}},"
            "\"nodes\":[],\"outputs\":{\"y\":\"x\"}}",
            shapes[i]
        );
      else
        snprintf(
            json, sizeof(json),
            "{\"input\":{\"name\":\"x\",\"shape\":%s,\"dtype\":\"float32\"},"
            "\"layers\":[{\"name\":\"id\",\"type\":\"identity\"}],\"output\":\"y\"}",
            shapes[i]
        );
      PolyDiagnostic err = {0};
      PolyModel *model =
          graph ? poly_model_from_config(
                      ctx, "graph", json, (int)strlen(json), POLY_DEVICE_AUTO, &err
                  )
                : poly_model_from_config(
                      ctx, "sequential", json, (int)strlen(json), POLY_DEVICE_AUTO, &err
                  );
      ASSERT_TRUE(model == NULL);
      ASSERT_TRUE(err.severity == 2 && err.message[0]);
      model = graph ? poly_model_from_config(
                          ctx, "graph", json, (int)strlen(json), POLY_DEVICE_AUTO, NULL
                      )
                    : poly_model_from_config(
                          ctx, "sequential", json, (int)strlen(json), POLY_DEVICE_AUTO, NULL
                      );
      ASSERT_TRUE(model == NULL);
      ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
      PolyCtxStats stats = {0};
      ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats), 0);
      ASSERT_INT_EQ(stats.tensor_records, 0);
      ASSERT_INT_EQ(stats.mem_used, 0);
    }
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, definition_density_gradient) {
  const char *json = "{\"inputs\":{\"theta\":{\"shape\":[2],\"dtype\":\"float64\"}},\"nodes\":["
                     "{\"name\":\"s\",\"type\":\"square\",\"inputs\":[\"theta\"]},"
                     "{\"name\":\"total\",\"type\":\"sum\",\"inputs\":[\"s\"]},"
                     "{\"name\":\"lp\",\"type\":\"neg\",\"inputs\":[\"total\"]},"
                     "{\"name\":\"g\",\"type\":\"gradient\",\"inputs\":[\"lp\",\"theta\"]}],"
                     "\"outputs\":{\"logp\":\"lp\",\"gradient\":\"g\"}}";
  PolyDiagnostic err = {0};
  PolyModel *model =
      poly_model_from_config(NULL, "graph", json, (int)strlen(json), POLY_DEVICE_CPU, &err);
  ASSERT_NOT_NULL(model);
  int len = 0;
  uint8_t *bytes = poly_model_export_ir(model, &len);
  ASSERT_NOT_NULL(bytes);
  PolyModel *restored = poly_model_from_ir(bytes, len, NULL, 0, NULL);
  ASSERT_NOT_NULL(restored);
  free(bytes);
  for (int i = 0; i < 2; i++) {
    PolyModel *current = i ? restored : model;
    double theta[] = {0.25, -0.5}, logp = 0, gradient[2] = {0};
    PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("theta", theta, POLY_FLOAT64)};
    ASSERT_EQ(poly_model_call(current, "forward", io, 1), 0);
    ASSERT_EQ(poly_model_read_buf_named(current, "logp", &logp, sizeof(logp)), 0);
    ASSERT_EQ(poly_model_read_buf_named(current, "gradient", gradient, sizeof(gradient)), 0);
    ASSERT_TRUE(logp == -0.3125 && gradient[0] == -0.5 && gradient[1] == 1);
  }
  poly_model_free(restored);
  poly_model_free(model);
  PASS();
}

TEST(model, definition_state_updates_are_simultaneous) {
  FILE *f = fopen("test/fixtures/model_state.json", "rb");
  ASSERT_NOT_NULL(f);
  char json[4096];
  size_t n = fread(json, 1, sizeof(json) - 1, f);
  fclose(f);
  json[n] = 0;
  PolyDiagnostic err = {0};
  PolyModel *m = poly_model_from_config(NULL, "graph", json, (int)n, POLY_DEVICE_CPU, &err);
  ASSERT_NOT_NULL(m);
  float a[] = {1, 2}, b[] = {3, 4}, got[2];
  ASSERT_EQ(poly_model_write_buf_named(m, "a", a, sizeof(a)), 0);
  ASSERT_EQ(poly_model_write_buf_named(m, "b", b, sizeof(b)), 0);
  PolyControlBinding control = {"iteration", 1};
  ASSERT_EQ(poly_model_call_with_controls(m, "step", NULL, 0, &control, 1), 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "a", got, sizeof(got)), 0);
  ASSERT_TRUE(got[0] == 3 && got[1] == 4);
  ASSERT_EQ(poly_model_read_buf_named(m, "b", got, sizeof(got)), 0);
  ASSERT_TRUE(got[0] == 2 && got[1] == 3);
  control.value = 11;
  ASSERT_TRUE(poly_model_call_with_controls(m, "step", NULL, 0, &control, 1) != 0);
  ASSERT_EQ(poly_model_read_buf_named(m, "b", got, sizeof(got)), 0);
  ASSERT_TRUE(got[0] == 2 && got[1] == 3);
  poly_model_free(m);
  PASS();
}

TEST(model, definition_shared_graph) {
  const char *json =
      "{\"format\":\"poly.modeldef@1\",\"type\":\"graph\","
      "\"inputs\":{\"x\":{\"shape\":[1,2],\"dtype\":\"float32\"}},"
      "\"modules\":{\"shared\":{\"type\":\"linear\",\"out_features\":2,\"bias\":false}},"
      "\"nodes\":[{\"name\":\"a\",\"call\":\"shared\",\"inputs\":[\"x\"]},"
      "{\"name\":\"b\",\"call\":\"shared\",\"inputs\":[\"a\"]},"
      "{\"name\":\"residual\",\"type\":\"add\",\"inputs\":[\"x\",\"b\"]}],"
      "\"outputs\":{\"prediction\":\"residual\"}}";
  PolyCtx *ctx = poly_ctx_new();
  PolyDiagnostic err = {0};
  PolyModel *model =
      poly_model_from_config(ctx, "graph", json, (int)strlen(json), POLY_DEVICE_AUTO, &err);
  if (!model) {
    fprintf(stderr, "%s\n", err.message);
    poly_ctx_destroy(ctx);
  }
  ASSERT_NOT_NULL(model);
  ASSERT_INT_EQ(poly_model_param_count(model), 1);
  float weights[] = {1, 2, 3, 4}, x[] = {1, 2}, output[2];
  ASSERT_INT_EQ(
      poly_model_write_buf_named(model, "modules.shared.weight", weights, sizeof(weights)), 0
  );
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_call(model, "forward", io, 1), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "prediction", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], 28, 1e-6);
  ASSERT_FLOAT_EQ(output[1], 61, 1e-6);
  poly_model_free(model);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

static PolyTensor *test_cpu_f32_tensor(
    PolyCtx *ctx,
    int64_t numel,
    float *data,
    PolyUOp **out_buffer
) {
  int64_t shape[] = {numel};
  PolyTensor *tensor = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyUOp *buffer =
      tensor ? (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(tensor)) : NULL;
  if (!buffer) return NULL;
  poly_buffer_set(ctx, buffer, data, (size_t)numel * sizeof(float), POLY_DEVICE_CPU);
  if (out_buffer) *out_buffer = buffer;
  return tensor;
}

static PolyDevice test_ctx_execution_device(PolyCtx *ctx) {
  PolyDevice device = poly_ctx_get_preferred_device(ctx);
  return poly_device_can_execute(device) ? device : poly_device_default();
}

static int model_count_root_op(PolyCtx *ctx, PolyUOp *root, PolyOps op) {
  int n_topo = 0;
  PolyUOp **topo = poly_toposort_scratch(ctx, root, &n_topo);
  if (!topo) return -1;
  int count = 0;
  for (int i = 0; i < n_topo; i++)
    if (topo[i] && topo[i]->op == op) count++;
  return count;
}

static PolyUOp *model_logical_f32(PolyCtx *ctx, int64_t size) {
  return poly_uop_new_logical_buffer(ctx, POLY_FLOAT32, size);
}

/* Helper: build IR bytes for a simple add graph */
/* out = a + b, forward entrypoint */
static uint8_t *make_add_ir(int *out_len) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *a = model_logical_f32(ctx, 4);
  PolyUOp *b = model_logical_f32(ctx, 4);
  PolyUOp *sum = poly_uop_alu2(ctx, POLY_OP_ADD, a, b);
  PolyUOp *out_buf = model_logical_f32(ctx, 4);
  PolyUOp *store = poly_uop_store_val(ctx, out_buf, sum);
  PolyUOp *sink = poly_uop_sink1(ctx, store);

  PolyIrBufEntry bufs[] = {
      {.name = "a", .role = POLY_IR_ROLE_INPUT, .buffer = a, .shape = {4}, .ndim = 1},
      {.name = "b", .role = POLY_IR_ROLE_INPUT, .buffer = b, .shape = {4}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out_buf, .shape = {4}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {.ctx = ctx, .bufs = bufs, .n_bufs = 3, .entrypoints = eps, .n_entrypoints = 1};

  uint8_t *bytes = poly_ir_export(&spec, out_len);
  poly_ctx_destroy(ctx);
  return bytes;
}

TEST(optim, rmsprop_state_updates_and_late_validation) {
  for (int use_momentum = 0; use_momentum < 2; use_momentum++) {
    PolyCtx *ctx = poly_ctx_new();
    float values[] = {.2f, -.4f}, gradients[] = {0, 0}, squares[] = {0, 0}, momenta[] = {0, 0};
    float rate = .003f;
    PolyUOp *p_buf = NULL, *g_buf = NULL, *v_buf = NULL, *lr_buf = NULL;
    PolyTensor *p = test_cpu_f32_tensor(ctx, 2, values, &p_buf);
    PolyTensor *g = test_cpu_f32_tensor(ctx, 2, gradients, &g_buf);
    PolyTensor *v = test_cpu_f32_tensor(ctx, 2, squares, &v_buf);
    PolyTensor *m = test_cpu_f32_tensor(ctx, 2, momenta, NULL);
    PolyTensor *lr = test_cpu_f32_tensor(ctx, 1, &rate, &lr_buf);
    PolyTensor *outs[3] = {0}, *realized[3] = {0};
    PolyOptimConfig cfg = {
        .kind = POLY_OPTIM_RMSPROP,
        .beta2 = .91,
        .eps = .0001,
        .weight_decay = .02,
        .momentum = use_momentum ? .7 : 0};
    PolyUOp *before = poly_tensor_uop_physical(p);
    ASSERT_INT_EQ(
        poly_optim_build_step(ctx, &cfg, lr, &p, &g, 1, &m, &lr, NULL, NULL, outs, 3), -1
    );
    ASSERT_PTR_EQ(poly_tensor_uop_physical(p), before);
    double expected[] = {.2, -.4}, square[] = {0, 0}, velocity[] = {0, 0};
    for (int i = 0; i < 8; i++) {
      float gradient[] = {i / 10.f, -i / 20.f};
      ASSERT_INT_EQ(poly_buffer_write(ctx, g_buf, gradient, sizeof(gradient)), 0);
      int n = poly_optim_build_step(ctx, &cfg, lr, &p, &g, 1, &m, &v, NULL, NULL, outs, 3);
      ASSERT_INT_EQ(n, use_momentum ? 3 : 2);
      ASSERT_PTR_EQ(outs[n - 1], p);
      ASSERT_PTR_EQ(outs[n - 2], v);
      ASSERT_INT_EQ(poly_tensor_uop_physical(v)->op, POLY_OP_AFTER);
      ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop_physical(p), poly_tensor_uop_physical(v))
      );
      rate = i < 4 ? .003f : .001f;
      ASSERT_INT_EQ(poly_buffer_write(ctx, lr_buf, &rate, sizeof(rate)), 0);
      ASSERT_INT_EQ(poly_realize_tensors(ctx, outs, n, realized), 0);
      float actual[2], actual_square[2];
      ASSERT_INT_EQ(poly_buffer_read(ctx, p_buf, actual, sizeof(actual)), 0);
      ASSERT_INT_EQ(poly_buffer_read(ctx, v_buf, actual_square, sizeof(actual_square)), 0);
      for (int j = 0; j < 2; j++) {
        double effective = gradient[j] + .02 * expected[j];
        square[j] = .91 * square[j] + .09 * effective * effective;
        velocity[j] = cfg.momentum * velocity[j] + effective / (sqrt(square[j]) + .0001);
        expected[j] -= rate * velocity[j];
        ASSERT_TRUE(isfinite(actual[j]) && isfinite(actual_square[j]));
        ASSERT_FLOAT_EQ(actual[j], expected[j], 2e-6);
        ASSERT_FLOAT_EQ(actual_square[j], square[j], 2e-7);
      }
    }
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(optim, build_step_sgd_uses_current_lr_tensor_with_after_store) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *p_buf = NULL;
  PolyUOp *g_buf = NULL;
  PolyUOp *lr_buf = NULL;
  float p_data[] = {1.0f};
  float g_data[] = {2.0f};
  float lr_data[] = {0.1f};
  PolyTensor *param = test_cpu_f32_tensor(ctx, 1, p_data, &p_buf);
  PolyTensor *grad = test_cpu_f32_tensor(ctx, 1, g_data, &g_buf);
  PolyTensor *lr = test_cpu_f32_tensor(ctx, 1, lr_data, &lr_buf);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(grad);
  ASSERT_NOT_NULL(lr);

  PolyOptimConfig cfg = {
      .kind = POLY_OPTIM_SGD,
      .beta1 = 0.0f,
      .beta2 = 0.0f,
      .eps = 0.0f,
      .weight_decay = 0.0f,
      .momentum = 0.0f,
      .nesterov = false,
      .classic = false,
  };
  int need =
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, NULL, NULL, NULL, NULL, NULL, 0);
  ASSERT_INT_EQ(need, 1);
  PolyTensor *outs[1] = {NULL};
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, NULL, NULL, NULL, NULL, outs, 1), 1
  );
  ASSERT_PTR_EQ(outs[0], param);
  ASSERT_INT_EQ(poly_tensor_uop(param)->op, POLY_OP_AFTER);
  ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop(param), lr_buf));

  /* The update graph was built while lr contained 0.1. Changing the existing
   * LR buffer before realization must make the update use 0.2. */
  lr_data[0] = 0.2f;
  ASSERT_INT_EQ(poly_buffer_write(ctx, lr_buf, lr_data, sizeof(lr_data)), 0);

  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, outs, 1, &realized), 0);
  ASSERT_PTR_EQ(realized, param);
  float p_after = 0.0f;
  ASSERT_INT_EQ(poly_buffer_read(ctx, p_buf, &p_after, sizeof(p_after)), 0);
  ASSERT_FLOAT_EQ(p_after, 0.6f, 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, pending_transfer_keeps_scheduled_learning_rate_live) {
  for (int host = 0; host <= 1; host++) {
    PolyCtx *ctx = poly_ctx_new();
    float initial = 1, gradient = 2, rate = .1f, updated = .2f, actual;
    PolyTensor *p = test_cpu_f32_tensor(ctx, 1, &initial, NULL);
    PolyTensor *g = test_cpu_f32_tensor(ctx, 1, &gradient, NULL);
    PolyTensor *source =
        poly_tensor_from_host(ctx, &rate, sizeof(rate), POLY_FLOAT32, (int64_t[]){1}, 1);
    if (!host) source = poly_tensor_to_device(ctx, source, POLY_DEVICE_INTERP);
    PolyTensor *lr = poly_tensor_to_device(ctx, source, POLY_DEVICE_CPU);
    ASSERT_NOT_NULL(lr);
    ASSERT_INT_EQ(lr->uop_physical->op, POLY_OP_COPY);
    PolyOptimConfig cfg = {.kind = POLY_OPTIM_SGD};
    PolyTensor *pending;
    ASSERT_INT_EQ(
        poly_optim_build_step(ctx, &cfg, lr, &p, &g, 1, NULL, NULL, NULL, NULL, &pending, 1), 1
    );
    PolyTensor *value = test_cpu_f32_tensor(ctx, 1, &updated, NULL);
    ASSERT_PTR_EQ(poly_tensor_assign(ctx, lr, value), lr);
    ASSERT_INT_EQ(poly_tensor_read(ctx, lr, &actual, sizeof(actual)), 0);
    ASSERT_FLOAT_EQ(actual, updated, 1e-6f);
    ASSERT_INT_EQ(poly_tensor_read(ctx, pending, &actual, sizeof(actual)), 0);
    ASSERT_FLOAT_EQ(actual, .6f, 1e-6f);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(optim, build_step_sgd_realizes_lazy_state_and_gradient_effects) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *p_buf = NULL;
  PolyUOp *m_buf = NULL;
  PolyUOp *grad_buf = NULL;
  PolyUOp *lr_buf = NULL;
  PolyUOp *g_value_buf = NULL;
  float p_data[] = {1.0f};
  float m_data[] = {0.0f};
  float grad_data[] = {0.0f};
  float lr_data[] = {0.02f};
  float g_data[] = {1.0f};

  PolyTensor *param = test_cpu_f32_tensor(ctx, 1, p_data, &p_buf);
  PolyTensor *momentum = test_cpu_f32_tensor(ctx, 1, m_data, &m_buf);
  PolyTensor *grad = test_cpu_f32_tensor(ctx, 1, grad_data, &grad_buf);
  PolyTensor *lr = test_cpu_f32_tensor(ctx, 1, lr_data, &lr_buf);
  PolyTensor *g_value = test_cpu_f32_tensor(ctx, 1, g_data, &g_value_buf);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(momentum);
  ASSERT_NOT_NULL(grad);
  ASSERT_NOT_NULL(lr);
  ASSERT_NOT_NULL(g_value);

  PolyUOp *zero = poly_uop_full(ctx, (int64_t[]){1}, 1, 0.0f);
  PolyUOp *m_logical = poly_tensor_uop_logical(momentum);
  PolyUOp *m_physical = poly_tensor_uop_physical(momentum);
  PolyUOp *m_init_store_logical = poly_uop_store_val(ctx, m_logical, zero);
  PolyUOp *m_init_store_physical = poly_uop_store_val(ctx, m_physical, zero);
  PolyUOp *m_init_logical_src[2] = {m_logical, m_init_store_logical};
  PolyUOp *m_init_physical_src[2] = {m_physical, m_init_store_physical};
  PolyUOp *m_init_logical =
      poly_uop(ctx, POLY_OP_AFTER, POLY_FLOAT32, m_init_logical_src, 2, poly_arg_none());
  PolyUOp *m_init_physical =
      poly_uop(ctx, POLY_OP_AFTER, POLY_FLOAT32, m_init_physical_src, 2, poly_arg_none());
  PolyUOp *grad_logical = poly_tensor_uop_logical(grad);
  PolyUOp *grad_physical = poly_tensor_uop_physical(grad);
  PolyUOp *grad_store_logical =
      poly_uop_store_val(ctx, grad_logical, poly_tensor_uop_logical(g_value));
  PolyUOp *grad_store_physical =
      poly_uop_store_val(ctx, grad_physical, poly_tensor_uop_physical(g_value));
  PolyUOp *grad_logical_src[2] = {grad_logical, grad_store_logical};
  PolyUOp *grad_physical_src[2] = {grad_physical, grad_store_physical};
  PolyUOp *grad_effect_logical =
      poly_uop(ctx, POLY_OP_AFTER, POLY_FLOAT32, grad_logical_src, 2, poly_arg_none());
  PolyUOp *grad_effect_physical =
      poly_uop(ctx, POLY_OP_AFTER, POLY_FLOAT32, grad_physical_src, 2, poly_arg_none());
  ASSERT_NOT_NULL(zero);
  ASSERT_NOT_NULL(m_init_store_logical);
  ASSERT_NOT_NULL(m_init_store_physical);
  ASSERT_NOT_NULL(m_init_logical);
  ASSERT_NOT_NULL(m_init_physical);
  ASSERT_NOT_NULL(grad_store_logical);
  ASSERT_NOT_NULL(grad_store_physical);
  ASSERT_NOT_NULL(grad_effect_logical);
  ASSERT_NOT_NULL(grad_effect_physical);
  ASSERT_INT_EQ(
      poly_tensor_replace_roots(
          ctx, momentum, m_init_logical, m_init_physical, POLY_TENSOR_VALUE, POLY_DEVICE_CPU
      ),
      0
  );
  ASSERT_INT_EQ(
      poly_tensor_replace_roots(
          ctx, grad, grad_effect_logical, grad_effect_physical, POLY_TENSOR_VALUE, POLY_DEVICE_CPU
      ),
      0
  );

  PolyOptimConfig cfg = {
      .kind = POLY_OPTIM_SGD,
      .weight_decay = 0.0f,
      .momentum = 0.85f,
      .nesterov = true,
      .classic = false,
  };
  PolyTensor *m_state[] = {momentum};
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, m_state, NULL, NULL, NULL, NULL, 0), 2
  );
  PolyTensor *targets[2] = {NULL, NULL};
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, m_state, NULL, NULL, NULL, targets, 2),
      2
  );
  ASSERT_PTR_EQ(targets[0], momentum);
  ASSERT_PTR_EQ(targets[1], param);
  PolyUOp *momentum_logical = poly_tensor_uop_logical(momentum);
  PolyUOp *param_logical = poly_tensor_uop_logical(param);
  ASSERT_NOT_NULL(momentum_logical);
  ASSERT_NOT_NULL(param_logical);
  ASSERT_EQ(momentum_logical->op, POLY_OP_AFTER);
  ASSERT_EQ(param_logical->op, POLY_OP_AFTER);
  ASSERT_TRUE(poly_uop_reachable(ctx, param_logical, momentum_logical));

  /* Current Tensor.linear_with_vars publishes callify's becomes-map before
   * create_linear_with_vars. Inspect that exact boundary before execution. */
  PolyUOp *physical_targets[2] = {
      poly_tensor_uop_physical(targets[0]), poly_tensor_uop_physical(targets[1])};
  PolyUOp *callified_targets[2] = {NULL, NULL};
  PolyUOp **map_orig = NULL;
  PolyUOp **map_repl = NULL;
  int map_n = 0;
  PolyUOp *big_call = poly_transform_to_call_with_map(
      ctx, physical_targets, 2, callified_targets, &map_orig, &map_repl, &map_n
  );
  ASSERT_NOT_NULL(big_call);
  ASSERT_INT_EQ(poly_tensor_apply_realize_map(ctx, map_orig, map_repl, map_n, POLY_DEVICE_AUTO), 0);
  PolyVarBinding *bindings = NULL;
  int n_bindings = 0;
  PolyUOp *linear = poly_create_linear_with_vars(ctx, big_call, &bindings, &n_bindings);
  ASSERT_NOT_NULL(linear);
  int max_call_args = 0;
  for (int i = 0; i < linear->n_src; i++) {
    PolyUOp *call = linear->src[i];
    ASSERT_EQ(call->op, POLY_OP_CALL);
    if (call->n_src - 1 > max_call_args) max_call_args = call->n_src - 1;
    int n_body_topo = 0;
    PolyUOp **body_topo = poly_uop_toposort(ctx, call->src[0], &n_body_topo);
    ASSERT_NOT_NULL(body_topo);
    bool seen_slots[16] = {false};
    int n_storage_params = 0;
    for (int j = 0; j < n_body_topo; j++) {
      PolyUOp *u = body_topo[j];
      if (u->op != POLY_OP_PARAM || u->arg.kind != POLY_ARG_PARAM || !u->arg.param ||
          u->arg.param->slot < 0)
        continue;
      int slot = (int)u->arg.param->slot;
      ASSERT_TRUE(slot < (int)(sizeof(seen_slots) / sizeof(seen_slots[0])));
      ASSERT_FALSE(seen_slots[slot]);
      seen_slots[slot] = true;
      n_storage_params++;
    }
    ASSERT_INT_EQ(n_storage_params, call->n_src - 1);
    for (int slot = 0; slot < n_storage_params; slot++)
      ASSERT_TRUE(seen_slots[slot]);
  }
  ASSERT_INT_EQ(max_call_args, 5);
  ASSERT_INT_EQ(poly_run_linear(ctx, linear, bindings, n_bindings, NULL, 0, true, false, false), 0);
  free(bindings);
  free(map_repl);
  free(map_orig);
  ASSERT_PTR_EQ(poly_tensor_uop_logical(momentum), momentum_logical);
  ASSERT_PTR_EQ(poly_tensor_uop_logical(param), param_logical);
  ASSERT_PTR_EQ(poly_tensor_uop(momentum), m_buf);
  ASSERT_PTR_EQ(poly_tensor_uop(param), p_buf);

  float momentum_after = 0.0f;
  float param_after = 0.0f;
  ASSERT_INT_EQ(poly_buffer_read(ctx, m_buf, &momentum_after, sizeof(momentum_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, p_buf, &param_after, sizeof(param_after)), 0);
  ASSERT_FLOAT_EQ(momentum_after, 1.0f, 1e-6f);
  ASSERT_FLOAT_EQ(param_after, 0.963f, 1e-6f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, build_step_sgd_broadcasts_shape_one_lr_across_vector_param) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *p_buf = NULL;
  PolyUOp *g_buf = NULL;
  PolyUOp *lr_buf = NULL;
  float p_data[] = {1.0f, 2.0f};
  float g_data[] = {1.0f, 2.0f};
  float lr_data[] = {0.1f};
  PolyTensor *param = test_cpu_f32_tensor(ctx, 2, p_data, &p_buf);
  PolyTensor *grad = test_cpu_f32_tensor(ctx, 2, g_data, &g_buf);
  PolyTensor *lr = test_cpu_f32_tensor(ctx, 1, lr_data, &lr_buf);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(grad);
  ASSERT_NOT_NULL(lr);

  PolyOptimConfig cfg = {.kind = POLY_OPTIM_SGD};
  PolyTensor *outs[1] = {NULL};
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, NULL, NULL, NULL, NULL, outs, 1), 1
  );
  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, outs, 1, &realized), 0);

  float p_after[2] = {0.0f, 0.0f};
  ASSERT_INT_EQ(poly_buffer_read(ctx, p_buf, p_after, sizeof(p_after)), 0);
  ASSERT_FLOAT_EQ(p_after[0], 0.9f, 1e-5f);
  ASSERT_FLOAT_EQ(p_after[1], 1.8f, 1e-5f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, build_step_sgd_realizes_momentum_before_dependent_param) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *p_buf = NULL;
  PolyUOp *g_buf = NULL;
  PolyUOp *m_buf = NULL;
  PolyUOp *lr_buf = NULL;
  float p_data[] = {1.0f, 2.0f};
  float g_data[] = {0.25f, -0.5f};
  float m_data[] = {0.0f, 0.0f};
  float lr_data[] = {0.1f};
  PolyTensor *param = test_cpu_f32_tensor(ctx, 2, p_data, &p_buf);
  PolyTensor *grad = test_cpu_f32_tensor(ctx, 2, g_data, &g_buf);
  PolyTensor *momentum = test_cpu_f32_tensor(ctx, 2, m_data, &m_buf);
  PolyTensor *lr = test_cpu_f32_tensor(ctx, 1, lr_data, &lr_buf);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(grad);
  ASSERT_NOT_NULL(momentum);
  ASSERT_NOT_NULL(lr);

  PolyOptimConfig cfg = {
      .kind = POLY_OPTIM_SGD,
      .weight_decay = 0.1f,
      .momentum = 0.9f,
      .nesterov = true,
  };
  PolyTensor *m_arr[] = {momentum};
  PolyTensor *outs[2] = {NULL};
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, m_arr, NULL, NULL, NULL, outs, 2), 2
  );
  ASSERT_PTR_EQ(outs[0], momentum);
  ASSERT_PTR_EQ(outs[1], param);
  ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop(param), poly_tensor_uop(momentum)));

  PolyTensor *realized[2] = {NULL};
  ASSERT_INT_EQ(poly_realize_tensors(ctx, outs, 2, realized), 0);
  float p_after[2] = {0.0f, 0.0f};
  float m_after[2] = {0.0f, 0.0f};
  ASSERT_INT_EQ(poly_buffer_read(ctx, p_buf, p_after, sizeof(p_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, m_buf, m_after, sizeof(m_after)), 0);
  ASSERT_FLOAT_EQ(m_after[0], 0.35f, 1e-6f);
  ASSERT_FLOAT_EQ(m_after[1], -0.3f, 1e-6f);
  ASSERT_FLOAT_EQ(p_after[0], 0.9335f, 1e-6f);
  ASSERT_FLOAT_EQ(p_after[1], 2.057f, 1e-6f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, build_step_sgd_lazy_parameter_executes_shared_momentum_effect_once) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  int64_t param_shape[2] = {2, 3};
  float g_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  float lr_data[] = {0.1f};
  int f32_id = poly_dtype_id_by_name("float32");
  int64_t grad_shape[1] = {6};
  int64_t lr_shape[1] = {1};
  PolyTensor *indices = poly_tensor_arange_float_by_id(ctx, 0.0, 6.0, 1.0, f32_id, POLY_DEVICE_CPU);
  PolyTensor *half = poly_tensor_const_float_by_id(ctx, 0.5, f32_id, POLY_DEVICE_CPU);
  PolyTensor *one = poly_tensor_const_float_by_id(ctx, 1.0, f32_id, POLY_DEVICE_CPU);
  PolyTensor *param_values =
      poly_tensor_alu2(ctx, POLY_OP_ADD, poly_tensor_alu2(ctx, POLY_OP_MUL, indices, half), one);
  PolyTensor *param = poly_tensor_reshape(ctx, param_values, param_shape, 2);
  PolyTensor *grad_host =
      poly_tensor_from_host_by_id(ctx, g_data, sizeof(g_data), f32_id, grad_shape, 1);
  PolyTensor *grad = poly_tensor_reshape(
      ctx, poly_tensor_to_device(ctx, grad_host, POLY_DEVICE_CPU), param_shape, 2
  );
  PolyTensor *momentum_source =
      poly_tensor_full_float_by_id(ctx, param_shape, 2, 0.0, f32_id, POLY_DEVICE_CPU, true, false);
  PolyTensor *momentum = poly_tensor_empty(ctx, POLY_FLOAT32, param_shape, 2, POLY_DEVICE_CPU);
  PolyTensor *lr_host =
      poly_tensor_from_host_by_id(ctx, lr_data, sizeof(lr_data), f32_id, lr_shape, 1);
  PolyTensor *lr = poly_tensor_to_device(ctx, lr_host, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(indices);
  ASSERT_NOT_NULL(half);
  ASSERT_NOT_NULL(one);
  ASSERT_NOT_NULL(param_values);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(grad_host);
  ASSERT_NOT_NULL(grad);
  ASSERT_NOT_NULL(momentum_source);
  ASSERT_NOT_NULL(momentum);
  ASSERT_NOT_NULL(lr_host);
  ASSERT_NOT_NULL(lr);
  ASSERT_FALSE(poly_uop_has_buffer_identity(poly_tensor_uop_physical(param)));

  /* Pinned _new_optim_param constructs a lazy zeros Tensor shaped like the
   * parameter (nn/optim.py:24-27). Keep the same lazy initialization effect on
   * the already-complete physical root; default realization must not place it. */
  ASSERT_PTR_EQ(poly_tensor_clone_into(ctx, momentum, momentum_source), momentum);
  PolyShape momentum_shape = poly_uop_max_shape_cached(ctx, poly_tensor_uop_physical(momentum));
  ASSERT_INT_EQ(momentum_shape.ndim, 2);
  ASSERT_INT_EQ(momentum_shape.dims[0], 2);
  ASSERT_INT_EQ(momentum_shape.dims[1], 3);
  ASSERT_EQ(poly_tensor_uop_physical(momentum)->op, POLY_OP_AFTER);

  PolyOptimConfig cfg = {.kind = POLY_OPTIM_SGD, .momentum = 0.9f};
  PolyTensor *m_arr[] = {momentum};
  PolyTensor *outs[2] = {NULL, NULL};
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, m_arr, NULL, NULL, NULL, outs, 2), 2
  );
  ASSERT_PTR_EQ(outs[0], momentum);
  ASSERT_PTR_EQ(outs[1], param);
  ASSERT_EQ(poly_tensor_uop_logical(momentum)->op, POLY_OP_AFTER);
  ASSERT_EQ(poly_tensor_uop_physical(momentum)->op, POLY_OP_AFTER);
  /* The parameter views a held pending initializer. The upstream lazy-view
   * fix gives that initializer storage and preserves the parameter reshape. */
  ASSERT_EQ(poly_tensor_uop_logical(param)->op, POLY_OP_RESHAPE);
  ASSERT_EQ(poly_tensor_uop_physical(param)->op, POLY_OP_RESHAPE);
  ASSERT_EQ(poly_tensor_uop_logical(param)->src[0]->op, POLY_OP_AFTER);
  ASSERT_EQ(poly_tensor_uop_physical(param)->src[0]->op, POLY_OP_AFTER);
  ASSERT_PTR_NEQ(poly_tensor_uop_logical(momentum), poly_tensor_uop_physical(momentum));
  ASSERT_PTR_NEQ(poly_tensor_uop_logical(param), poly_tensor_uop_physical(param));
  ASSERT_TRUE(
      poly_uop_reachable(ctx, poly_tensor_uop_logical(param), poly_tensor_uop_logical(momentum))
  );
  ASSERT_TRUE(
      poly_uop_reachable(ctx, poly_tensor_uop_physical(param), poly_tensor_uop_physical(momentum))
  );

  /* Pinned Optimizer.step realizes the returned update roots directly
   * (nn/optim.py:35-57). These roots are already the complete eager physical
   * graph, so scheduling them must not invoke a placement projection. */
  PolyUOp *targets[2] = {poly_tensor_uop_physical(outs[0]), poly_tensor_uop_physical(outs[1])};
  PolyUOp *resolved[2] = {NULL, NULL};
  ASSERT_NOT_NULL(targets[0]);
  ASSERT_NOT_NULL(targets[1]);
  PolyVarBinding *vars = NULL;
  int n_vars = 0;
  PolyUOp *linear = poly_linear_with_vars(ctx, targets, 2, resolved, &vars, &n_vars);
  ASSERT_NOT_NULL(linear);
  ASSERT_NOT_NULL(resolved[0]);
  ASSERT_NOT_NULL(resolved[1]);
  /* One extra initialization gives the held parameter view independent storage. */
  ASSERT_INT_EQ(linear->n_src, 6);

  const PolyUOp *m_buf = poly_uop_get_buffer_identity(resolved[0]);
  ASSERT_NOT_NULL(m_buf);
  /* get_call_outs_ins reads PROGRAM metadata; raw SINK calls have no access sets. */
  PolyUOp *compiled = poly_compile_linear(ctx, linear, -1);
  ASSERT_NOT_NULL(compiled);
  ASSERT_INT_EQ(compiled->n_src, linear->n_src);
  int momentum_writes = 0;
  int momentum_read_writes = 0;
  for (int k = 0; k < linear->n_src; k++) {
    PolyUOp *call = poly_test_linear_call(compiled, k);
    int n_args = poly_call_n_buffer_args(call);
    bool *call_outs = calloc((size_t)n_args, sizeof(*call_outs));
    bool *call_ins = calloc((size_t)n_args, sizeof(*call_ins));
    ASSERT_TRUE(n_args == 0 || (call_outs && call_ins));
    ASSERT_INT_EQ(poly_call_get_outs_ins(ctx, call, call_outs, call_ins, n_args), 0);
    for (int i = 0; i < n_args; i++) {
      if (poly_call_buffer_arg(call, i) == m_buf && call_outs[i]) {
        momentum_writes++;
        if (call_ins[i]) momentum_read_writes++;
      }
    }
    free(call_outs);
    free(call_ins);
  }
  /* Pinned tinygrad's exact first lazy step has one output-only state
   * initialization followed by one input/output momentum update. */
  ASSERT_INT_EQ(momentum_writes, 2);
  ASSERT_INT_EQ(momentum_read_writes, 1);

  ASSERT_INT_EQ(poly_run_linear(ctx, compiled, vars, n_vars, NULL, 0, true, false, false), 0);
  free(vars);
  float m_after[6] = {0};
  ASSERT_INT_EQ(poly_buffer_read(ctx, (PolyUOp *)m_buf, m_after, sizeof(m_after)), 0);
  const PolyUOp *param_identity = poly_uop_get_buffer_identity(resolved[1]);
  ASSERT_NOT_NULL(param_identity);
  float p_after[6] = {0};
  ASSERT_INT_EQ(poly_buffer_read(ctx, (PolyUOp *)param_identity, p_after, sizeof(p_after)), 0);
  for (int i = 0; i < 6; i++) {
    ASSERT_FLOAT_EQ(m_after[i], (float)(i + 1), 1e-6f);
    ASSERT_FLOAT_EQ(p_after[i], 1.0f + 0.5f * (float)i - 0.1f * (float)(i + 1), 1e-6f);
  }

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, build_step_adam_updates_beta_power_state_in_graph) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *p_buf = NULL;
  PolyUOp *g_buf = NULL;
  PolyUOp *m_buf = NULL;
  PolyUOp *v_buf = NULL;
  PolyUOp *bc1_buf = NULL;
  PolyUOp *bc2_buf = NULL;
  PolyUOp *lr_buf = NULL;
  float p_data[] = {1.0f}, g_data[] = {1.0f}, m_data[] = {0.0f}, v_data[] = {0.0f};
  float bc1_data[] = {1.0f}, bc2_data[] = {1.0f}, lr_data[] = {0.1f};
  PolyTensor *param = test_cpu_f32_tensor(ctx, 1, p_data, &p_buf);
  PolyTensor *grad = test_cpu_f32_tensor(ctx, 1, g_data, &g_buf);
  PolyTensor *m = test_cpu_f32_tensor(ctx, 1, m_data, &m_buf);
  PolyTensor *v = test_cpu_f32_tensor(ctx, 1, v_data, &v_buf);
  PolyTensor *bc1 = test_cpu_f32_tensor(ctx, 1, bc1_data, &bc1_buf);
  PolyTensor *bc2 = test_cpu_f32_tensor(ctx, 1, bc2_data, &bc2_buf);
  PolyTensor *lr = test_cpu_f32_tensor(ctx, 1, lr_data, &lr_buf);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(grad);
  ASSERT_NOT_NULL(m);
  ASSERT_NOT_NULL(v);
  ASSERT_NOT_NULL(bc1);
  ASSERT_NOT_NULL(bc2);
  ASSERT_NOT_NULL(lr);

  PolyOptimConfig cfg = {
      .kind = POLY_OPTIM_ADAM,
      .beta1 = 0.9f,
      .beta2 = 0.999f,
      .eps = 1e-8f,
      .weight_decay = 0.0f,
      .momentum = 0.0f,
      .nesterov = false,
      .classic = false,
  };
  PolyTensor *m_arr[] = {m};
  PolyTensor *v_arr[] = {v};
  int need =
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, m_arr, v_arr, bc1, bc2, NULL, 0);
  ASSERT_INT_EQ(need, 5);
  PolyTensor *outs[5] = {0};
  const double invalid[] = {-0.1, 1.0 - 0x1p-25, .99999999, 1.0, 1.1, INFINITY, NAN};
  for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
    PolyOptimConfig bad = cfg;
    bad.beta2 = invalid[i];
    ASSERT_INT_EQ(
        poly_optim_build_step(ctx, &bad, lr, &param, &grad, 1, m_arr, v_arr, bc1, bc2, outs, 5), -1
    );
    ASSERT_PTR_EQ(poly_tensor_uop(param), p_buf);
    ASSERT_PTR_EQ(poly_tensor_uop(m), m_buf);
    ASSERT_PTR_EQ(poly_tensor_uop(v), v_buf);
    ASSERT_PTR_EQ(poly_tensor_uop(bc1), bc1_buf);
    ASSERT_PTR_EQ(poly_tensor_uop(bc2), bc2_buf);
  }
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, &param, &grad, 1, m_arr, v_arr, bc1, bc2, outs, 5), 5
  );
  ASSERT_PTR_EQ(outs[0], bc1);
  ASSERT_PTR_EQ(outs[1], bc2);
  ASSERT_PTR_EQ(outs[2], m);
  ASSERT_PTR_EQ(outs[3], v);
  ASSERT_PTR_EQ(outs[4], param);
  ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop(param), lr_buf));
  ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop(param), poly_tensor_uop(m)));
  ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop(param), poly_tensor_uop(v)));
  ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop(param), poly_tensor_uop(bc1)));
  ASSERT_TRUE(poly_uop_reachable(ctx, poly_tensor_uop(param), poly_tensor_uop(bc2)));
  PolyTensor *realized[5] = {0};
  ASSERT_INT_EQ(poly_realize_tensors(ctx, outs, 5, realized), 0);

  float p_after = 0.0f, m_after = 0.0f, v_after = 0.0f, bc1_after = 0.0f, bc2_after = 0.0f;
  ASSERT_INT_EQ(poly_buffer_read(ctx, p_buf, &p_after, sizeof(p_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, m_buf, &m_after, sizeof(m_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, v_buf, &v_after, sizeof(v_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, bc1_buf, &bc1_after, sizeof(bc1_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, bc2_buf, &bc2_after, sizeof(bc2_after)), 0);
  ASSERT_FLOAT_EQ(p_after, 0.9f, 1e-4f);
  ASSERT_FLOAT_EQ(m_after, 0.1f, 1e-5f);
  ASSERT_FLOAT_EQ(v_after, 0.001f, 1e-6f);
  ASSERT_FLOAT_EQ(bc1_after, 0.9f, 1e-6f);
  ASSERT_FLOAT_EQ(bc2_after, 0.999f, 1e-6f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, build_update_adamw_depends_on_lr_uop) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *lr = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *param = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *grad = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *m = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *v = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *bc1 = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *bc2 = poly_uop_buffer_f32(ctx, 1);
  ASSERT_NOT_NULL(lr);

  PolyOptimConfig cfg = {
      .kind = POLY_OPTIM_ADAMW,
      .beta1 = 0.9f,
      .beta2 = 0.999f,
      .eps = 1e-8f,
      .weight_decay = 0.01f,
  };
  PolyOptimUpdate upd;
  ASSERT_INT_EQ(poly_optim_build_update(ctx, &cfg, lr, param, grad, m, v, bc1, bc2, 1, &upd), 0);
  ASSERT_NOT_NULL(upd.param_new);
  ASSERT_TRUE(poly_uop_reachable(ctx, upd.param_new, lr));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, build_step_late_failure_leaves_all_params_and_state_unchanged) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *p0_buf = NULL;
  PolyUOp *p1_buf = NULL;
  PolyUOp *g0_buf = NULL;
  PolyUOp *g1_buf = NULL;
  PolyUOp *m0_buf = NULL;
  PolyUOp *m1_buf = NULL;
  PolyUOp *lr_buf = NULL;
  float p0_data[] = {1.0f}, p1_data[] = {2.0f};
  float g0_data[] = {1.0f}, g1_data[] = {1.0f};
  float m0_data[] = {0.3f}, m1_data[] = {0.4f}, lr_data[] = {0.1f};
  PolyTensor *p0 = test_cpu_f32_tensor(ctx, 1, p0_data, &p0_buf);
  PolyTensor *p1 = test_cpu_f32_tensor(ctx, 1, p1_data, &p1_buf);
  PolyTensor *g0 = test_cpu_f32_tensor(ctx, 1, g0_data, &g0_buf);
  PolyTensor *g1 = test_cpu_f32_tensor(ctx, 1, g1_data, &g1_buf);
  PolyTensor *m0 = test_cpu_f32_tensor(ctx, 1, m0_data, &m0_buf);
  PolyTensor *m1 = test_cpu_f32_tensor(ctx, 1, m1_data, &m1_buf);
  PolyTensor *lr = test_cpu_f32_tensor(ctx, 1, lr_data, &lr_buf);
  ASSERT_NOT_NULL(p0);
  ASSERT_NOT_NULL(p1);
  ASSERT_NOT_NULL(g0);
  ASSERT_NOT_NULL(g1);
  ASSERT_NOT_NULL(m0);
  ASSERT_NOT_NULL(m1);
  ASSERT_NOT_NULL(lr);
  ASSERT_INT_EQ(
      poly_tensor_replace_roots(
          ctx, p1, poly_tensor_uop_logical(p1), poly_tensor_uop_physical(p1), POLY_TENSOR_VALUE,
          POLY_DEVICE_CUDA
      ),
      0
  );
  ASSERT_INT_EQ(
      poly_tensor_replace_roots(
          ctx, g1, poly_tensor_uop_logical(g1), poly_tensor_uop_physical(g1), POLY_TENSOR_VALUE,
          POLY_DEVICE_CUDA
      ),
      0
  );
  ASSERT_INT_EQ(
      poly_tensor_replace_roots(
          ctx, m1, poly_tensor_uop_logical(m1), poly_tensor_uop_physical(m1), POLY_TENSOR_VALUE,
          POLY_DEVICE_CUDA
      ),
      0
  );

  PolyUOp *p0_root = poly_tensor_uop(p0);
  PolyUOp *p1_root = poly_tensor_uop(p1);
  PolyUOp *m0_root = poly_tensor_uop(m0);
  PolyUOp *m1_root = poly_tensor_uop(m1);
  PolyTensor *params[] = {p0, p1};
  PolyTensor *grads[] = {g0, g1};
  PolyTensor *momenta[] = {m0, m1};
  PolyTensor *outs[4] = {NULL};
  PolyOptimConfig cfg = {.kind = POLY_OPTIM_SGD, .momentum = 0.9f};
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr, params, grads, 2, momenta, NULL, NULL, NULL, outs, 4), -1
  );

  ASSERT_PTR_EQ(poly_tensor_uop(p0), p0_root);
  ASSERT_PTR_EQ(poly_tensor_uop(p1), p1_root);
  ASSERT_PTR_EQ(poly_tensor_uop(m0), m0_root);
  ASSERT_PTR_EQ(poly_tensor_uop(m1), m1_root);
  for (int i = 0; i < 4; i++)
    ASSERT_PTR_EQ(outs[i], NULL);

  float p0_after = 0.0f, p1_after = 0.0f, m0_after = 0.0f, m1_after = 0.0f;
  ASSERT_INT_EQ(poly_buffer_read(ctx, p0_buf, &p0_after, sizeof(p0_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, p1_buf, &p1_after, sizeof(p1_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, m0_buf, &m0_after, sizeof(m0_after)), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, m1_buf, &m1_after, sizeof(m1_after)), 0);
  ASSERT_FLOAT_EQ(p0_after, 1.0f, 1e-6f);
  ASSERT_FLOAT_EQ(p1_after, 2.0f, 1e-6f);
  ASSERT_FLOAT_EQ(m0_after, 0.3f, 1e-6f);
  ASSERT_FLOAT_EQ(m1_after, 0.4f, 1e-6f);

  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, &p0, 1, &realized), 0);
  ASSERT_INT_EQ(poly_buffer_read(ctx, p0_buf, &p0_after, sizeof(p0_after)), 0);
  ASSERT_FLOAT_EQ(p0_after, 1.0f, 1e-6f);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(optim, build_step_rejects_invalid_lr_tensor_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  PolyCtx *other_ctx = poly_ctx_new();
  int64_t scalar_shape[] = {1};
  int64_t vector_shape[] = {2};
  PolyTensor *param = poly_tensor_empty(ctx, POLY_FLOAT32, scalar_shape, 1, POLY_DEVICE_CPU);
  PolyTensor *grad = poly_tensor_empty(ctx, POLY_FLOAT32, scalar_shape, 1, POLY_DEVICE_CPU);
  PolyTensor *lr_int = poly_tensor_empty(ctx, POLY_INT32, scalar_shape, 1, POLY_DEVICE_CPU);
  PolyTensor *lr_vec = poly_tensor_empty(ctx, POLY_FLOAT32, vector_shape, 1, POLY_DEVICE_CPU);
  PolyTensor *lr_f16 = poly_tensor_empty(ctx, POLY_FLOAT16, scalar_shape, 1, POLY_DEVICE_CPU);
  PolyTensor *lr_bf16 = poly_tensor_empty(ctx, POLY_BFLOAT16, scalar_shape, 1, POLY_DEVICE_CPU);
  PolyUOp *n = poly_uop_variable(
      ctx, "optim_lr_n", poly_arg_int(0), poly_arg_int(1), POLY_WEAKINT, 1, false
  );
  PolyUOp *symbolic_dims[] = {n};
  PolyUOp *lr_symbolic_uop =
      poly_uop_expand_symbolic(ctx, poly_uop_buffer_f32(ctx, 1), symbolic_dims, 1);
  PolyUOp *lr_symbolic_physical = poly_uop_expand_symbolic(
      ctx, poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_CPU), symbolic_dims, 1
  );
  PolyTensor *lr_symbolic = poly_tensor_create_with_roots(
      ctx, lr_symbolic_uop, lr_symbolic_physical, POLY_TENSOR_VALUE, POLY_DEVICE_CPU
  );
  PolyTensor *lr_scalar =
      poly_tensor_const_float_by_id(ctx, 0.1, poly_dtype_id_by_name("float32"), POLY_DEVICE_CPU);
  PolyTensor *lr_other =
      poly_tensor_empty(other_ctx, POLY_FLOAT32, scalar_shape, 1, POLY_DEVICE_CPU);
  PolyTensor *lr_cuda = poly_tensor_empty(ctx, POLY_FLOAT32, scalar_shape, 1, POLY_DEVICE_CUDA);
  ASSERT_NOT_NULL(param);
  ASSERT_NOT_NULL(grad);
  ASSERT_NOT_NULL(lr_int);
  ASSERT_NOT_NULL(lr_vec);
  ASSERT_NOT_NULL(lr_f16);
  ASSERT_NOT_NULL(lr_bf16);
  ASSERT_NOT_NULL(lr_symbolic);
  ASSERT_NOT_NULL(lr_scalar);
  ASSERT_NOT_NULL(lr_other);
  ASSERT_NOT_NULL(lr_cuda);
  ASSERT_NOT_NULL(lr_symbolic_physical);
  ASSERT_NOT_NULL(poly_uop_shape_dim(ctx, lr_symbolic_uop, 0));

  PolyOptimConfig cfg = {.kind = POLY_OPTIM_SGD};
  PolyTensor *out[1] = {NULL};
  ASSERT_INT_EQ(
      poly_optim_build_step(
          ctx, &cfg, lr_scalar, &param, &grad, 1, NULL, NULL, NULL, NULL, NULL, 0
      ),
      1
  );
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr_int, &param, &grad, 1, NULL, NULL, NULL, NULL, out, 1), -1
  );
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr_vec, &param, &grad, 1, NULL, NULL, NULL, NULL, out, 1), -1
  );
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr_f16, &param, &grad, 1, NULL, NULL, NULL, NULL, out, 1), -1
  );
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr_bf16, &param, &grad, 1, NULL, NULL, NULL, NULL, out, 1),
      -1
  );
  ASSERT_INT_EQ(
      poly_optim_build_step(
          ctx, &cfg, lr_symbolic, &param, &grad, 1, NULL, NULL, NULL, NULL, out, 1
      ),
      -1
  );
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr_other, &param, &grad, 1, NULL, NULL, NULL, NULL, out, 1),
      -1
  );
  ASSERT_INT_EQ(
      poly_optim_build_step(ctx, &cfg, lr_cuda, &param, &grad, 1, NULL, NULL, NULL, NULL, out, 1),
      -1
  );

  poly_ctx_destroy(other_ctx);
  poly_ctx_destroy(ctx);
  PASS();
}

/* Helper: build IR bytes for a trainable model */
/* out = w * x, loss = sum((out - y)^2) / N */
static uint8_t *make_train_ir(int n, int *out_len) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *w = model_logical_f32(ctx, n);
  PolyUOp *x = model_logical_f32(ctx, n);
  PolyUOp *y = model_logical_f32(ctx, n);
  PolyUOp *out_buf = model_logical_f32(ctx, n);
  PolyUOp *loss_buf = model_logical_f32(ctx, 1);

  /* Forward: out = w * x */
  PolyUOp *prod = poly_uop_alu2(ctx, POLY_OP_MUL, w, x);
  PolyUOp *fwd_store = poly_uop_store_val(ctx, out_buf, prod);
  PolyUOp *fwd_sink = poly_uop_sink1(ctx, fwd_store);

  /* Loss: sum((prod - y)^2) */
  PolyUOp *diff = poly_uop_alu2(ctx, POLY_OP_ADD, prod, poly_uop_alu1(ctx, POLY_OP_NEG, y));
  PolyUOp *sq = poly_uop_alu2(ctx, POLY_OP_MUL, diff, diff);
  int64_t axes[] = {0};
  PolyUOp *loss_val = poly_uop_reduce_axis(ctx, POLY_OP_ADD, sq, axes, 1);

  /* Scale by 1/N */
  PolyUOp *scale = poly_uop_const_float(ctx, 1.0 / (double)n);
  PolyUOp *mse = poly_uop_alu2(ctx, POLY_OP_MUL, loss_val, scale);

  PolyUOp *loss_store = poly_uop_store_val(ctx, loss_buf, mse);
  PolyUOp *loss_sink = poly_uop_sink1(ctx, loss_store);

  PolyIrBufEntry bufs[] = {
      {.name = "w", .role = POLY_IR_ROLE_PARAM, .buffer = w, .shape = {n}, .ndim = 1},
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = x, .shape = {n}, .ndim = 1},
      {.name = "y", .role = POLY_IR_ROLE_TARGET, .buffer = y, .shape = {n}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = out_buf, .shape = {n}, .ndim = 1},
      {.name = "loss", .role = POLY_IR_ROLE_OUTPUT, .buffer = loss_buf, .shape = {1}, .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {
      {.name = "forward", .sink = fwd_sink},
      {.name = "loss", .sink = loss_sink},
  };
  PolyIrSpec spec = {.ctx = ctx, .bufs = bufs, .n_bufs = 5, .entrypoints = eps, .n_entrypoints = 2};

  uint8_t *bytes = poly_ir_export(&spec, out_len);
  poly_ctx_destroy(ctx);
  return bytes;
}

/* Tests */

TEST(model, create_from_ir) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  ASSERT_NOT_NULL(ir);

  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  ASSERT_INT_EQ(poly_model_buf_count(inst), 3);
  ASSERT_INT_EQ(poly_model_param_count(inst), 0);

  ASSERT_STR_EQ(poly_model_buf_name(inst, 0), "a");
  ASSERT_INT_EQ(poly_model_buf_role(inst, 0), POLY_ROLE_INPUT);
  ASSERT_STR_EQ(poly_model_buf_name(inst, 1), "b");
  ASSERT_STR_EQ(poly_model_buf_name(inst, 2), "output");
  ASSERT_INT_EQ(poly_model_buf_role(inst, 2), POLY_ROLE_OUTPUT);
  for (int i = 0; i < poly_model_buf_count(inst); i++)
    ASSERT_INT_EQ(poly_model_find_buf(inst, poly_model_buf_name(inst, i)), i);
  ASSERT_INT_EQ(poly_model_find_buf(inst, "missing"), -1);
  ASSERT_INT_EQ(poly_model_find_buf(inst, ""), -1);
  ASSERT_INT_EQ(poly_model_find_buf(inst, NULL), -1);
  ASSERT_INT_EQ(poly_model_find_buf(NULL, "output"), -1);

  int64_t shape[8];
  int ndim = poly_model_buf_shape(inst, 2, shape, 8);
  ASSERT_INT_EQ(ndim, 1);
  ASSERT_INT_EQ((int)shape[0], 4);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, forward_add) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  float a_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  float b_data[] = {10.0f, 20.0f, 30.0f, 40.0f};
  PolyIOBinding inputs[] = {
      POLY_IO_BINDING_ARRAY("a", a_data, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("b", b_data, POLY_FLOAT32),
  };

  int ret = poly_model_forward(inst, inputs, 2);
  ASSERT_INT_EQ(ret, 0);

  /* Read output */
  int64_t numel;
  float *out = poly_model_buf_data(inst, 2, &numel);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ((int)numel, 4);
  ASSERT_TRUE(fabsf(out[0] - 11.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[1] - 22.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[2] - 33.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[3] - 44.0f) < 1e-5f);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, call_read_owns_host_snapshots_and_clears_failed_outputs) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {4};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *y = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, x, y);
  PolyBindingSpec bindings[] = {
      {.name = "a", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "b", .role = POLY_ROLE_INPUT, .tensor = y},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = sum},
  };
  const char *inputs[] = {"a", "b"}, *outputs[] = {"output"};
  PolyEntrypointSpec ep = {
      .name = "forward", .inputs = inputs, .n_inputs = 2, .outputs = outputs, .n_outputs = 1};
  PolyModel *m = poly_model_from_bindings(ctx, bindings, 3, &ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(m);
  poly_tensor_release(sum);
  poly_tensor_release(y);
  poly_tensor_release(x);
  float a[] = {1, 2, 3, 4}, b[] = {10, 20, 30, 40};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("a", a, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("b", b, POLY_FLOAT32)};
  void *first[1], *next[1];
  size_t sizes[1];
  ASSERT_INT_EQ(poly_model_call_read(m, "forward", io, 2, NULL, 0, first, sizes, 1), 0);
  ASSERT_INT_EQ(sizes[0], sizeof(a));
  ASSERT_FLOAT_EQ(((float *)first[0])[0], 11, 0);
  a[0] = 5;
  ASSERT_INT_EQ(poly_model_call_read(m, "forward", io, 2, NULL, 0, next, sizes, 1), 0);
  ASSERT_FLOAT_EQ(((float *)first[0])[0], 11, 0);
  ASSERT_FLOAT_EQ(((float *)next[0])[0], 15, 0);
  free(next[0]);
  ASSERT_INT_EQ(poly_model_call_read(m, "missing", io, 2, NULL, 0, next, sizes, 1), -1);
  ASSERT_TRUE(next[0] == NULL && sizes[0] == 0);
  poly_model_free(m);
  ASSERT_FLOAT_EQ(((float *)first[0])[3], 44, 0);
  free(first[0]);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, read_write_buf_named_forward_e2e) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  float a_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  float b_data[] = {10.0f, 20.0f, 30.0f, 40.0f};
  ASSERT_INT_EQ(poly_model_write_buf_named(inst, "a", a_data, sizeof(a_data)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(inst, "b", b_data, sizeof(b_data)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(inst, "missing", b_data, sizeof(b_data)), -1);

  ASSERT_INT_EQ(poly_model_forward(inst, NULL, 0), 0);

  float out[4] = {0};
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "output", out, sizeof(out)), 0);
  ASSERT_FLOAT_EQ(out[0], 11.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[1], 22.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[2], 33.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[3], 44.0f, 1e-5f);
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "missing", out, sizeof(out)), -1);

  float a2[] = {5.0f, 6.0f, 7.0f, 8.0f};
  ASSERT_INT_EQ(poly_model_write_buf_named(inst, "a", a2, sizeof(a2)), 0);
  ASSERT_INT_EQ(poly_model_forward(inst, NULL, 0), 0);

  int out_idx = -1;
  for (int i = 0; i < poly_model_buf_count(inst); i++)
    if (strcmp(poly_model_buf_name(inst, i), "output") == 0) out_idx = i;
  ASSERT_TRUE(out_idx >= 0);
  memset(out, 0, sizeof(out));
  ASSERT_INT_EQ(poly_model_read_buf(inst, out_idx, out, sizeof(out)), 0);
  ASSERT_FLOAT_EQ(out[0], 15.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[1], 26.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[2], 37.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[3], 48.0f, 1e-5f);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, bulk_read_validates_sources_and_owns_destinations) {
  int len = 0;
  uint8_t *ir = make_add_ir(&len);
  PolyModel *m = poly_model_from_ir(ir, len, NULL, 0, NULL);
  ASSERT_NOT_NULL(m);
  float a[] = {1, 2, 3, 4}, b[] = {10, 20, 30, 40}, x[4] = {0}, y[4] = {0};
  ASSERT_INT_EQ(poly_model_write_buf_named(m, "a", a, sizeof(a)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(m, "b", b, sizeof(b)), 0);
  ASSERT_INT_EQ(poly_model_forward(m, NULL, 0), 0);
  int indices[] = {poly_model_find_buf(m, "output"), poly_model_find_buf(m, "a")};
  void *dsts[] = {x, y};
  size_t sizes[] = {sizeof(x), sizeof(y)};
  ASSERT_INT_EQ(poly_model_read_bufs(m, indices, dsts, sizes, 2), 0);
  for (int i = 0; i < 4; i++) {
    ASSERT_FLOAT_EQ(x[i], a[i] + b[i], 0.0);
    ASSERT_FLOAT_EQ(y[i], a[i], 0.0);
  }
  x[0] = -123;
  indices[1] = -1;
  ASSERT_INT_EQ(poly_model_read_bufs(m, indices, dsts, sizes, 2), -1);
  ASSERT_FLOAT_EQ(x[0], -123.0, 0.0);
  indices[1] = indices[0];
  sizes[1]++;
  ASSERT_INT_EQ(poly_model_read_bufs(m, indices, dsts, sizes, 2), -1);
  ASSERT_FLOAT_EQ(x[0], -123.0, 0.0);
  sizes[1]--;
  ASSERT_INT_EQ(poly_model_read_bufs(m, indices, dsts, sizes, 2), 0);
  x[0] = -123;
  ASSERT_FLOAT_EQ(y[0], 11.0, 0.0);
  sizes[0] = sizes[1] = 0;
  dsts[0] = dsts[1] = NULL;
  ASSERT_INT_EQ(poly_model_read_bufs(m, indices, dsts, sizes, 2), 0);
  ASSERT_INT_EQ(poly_model_read_bufs(m, NULL, NULL, NULL, 0), 0);
  ASSERT_INT_EQ(poly_model_read_bufs(m, indices, dsts, sizes, -1), -1);
  ASSERT_INT_EQ(poly_model_read_bufs(m, NULL, dsts, sizes, 2), -1);
  poly_model_free(m);
  free(ir);
  ASSERT_FLOAT_EQ(y[0], 11.0, 0.0);
  PASS();
}

TEST(model, forward_rebuilds_runtime_cache_after_clear) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  float a1[] = {1.0f, 2.0f, 3.0f, 4.0f};
  float b1[] = {10.0f, 20.0f, 30.0f, 40.0f};
  PolyIOBinding io1[] = {
      POLY_IO_BINDING_ARRAY("a", a1, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("b", b1, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io1, 2), 0);

  ASSERT_TRUE(poly_runtime_cache_len(poly_model_ctx(inst)) > 0);
  poly_runtime_cache_clear(poly_model_ctx(inst));
  ASSERT_INT_EQ((int)poly_runtime_cache_len(poly_model_ctx(inst)), 0);

  float a2[] = {5.0f, 6.0f, 7.0f, 8.0f};
  float b2[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyIOBinding io2[] = {
      POLY_IO_BINDING_ARRAY("a", a2, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("b", b2, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io2, 2), 0);
  ASSERT_TRUE(poly_runtime_cache_len(poly_model_ctx(inst)) > 0);

  int64_t numel = 0;
  float *out = poly_model_buf_data(inst, 2, &numel);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ((int)numel, 4);
  ASSERT_FLOAT_EQ(out[0], 6.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[1], 8.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[2], 10.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[3], 12.0f, 1e-5f);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, staged_build_forward_e2e) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_stage(inst), POLY_MODEL_BUILDING);

  int64_t shape[] = {4};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);

  /* Pinned Tensor ALU constructs from current Tensor.uop operands. Use the C
   * Tensor boundary so Model retains both the portable logical graph and
   * the eager physical execution graph before realization. */
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_stage(inst), POLY_MODEL_BUILT);
  ASSERT_INT_EQ(poly_model_buf_count(inst), 3);
  ASSERT_INT_EQ(poly_model_param_count(inst), 1);

  int64_t numel = 0;
  float *w_data = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(w_data);
  ASSERT_INT_EQ((int)numel, 4);
  w_data[0] = 10.0f;
  w_data[1] = 20.0f;
  w_data[2] = 30.0f;
  w_data[3] = 40.0f;

  float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);

  float *y = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(y);
  ASSERT_INT_EQ((int)numel, 4);
  ASSERT_FLOAT_EQ(y[0], 11.0f, 1e-5f);
  ASSERT_FLOAT_EQ(y[1], 22.0f, 1e-5f);
  ASSERT_FLOAT_EQ(y[2], 33.0f, 1e-5f);
  ASSERT_FLOAT_EQ(y[3], 44.0f, 1e-5f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, nn_lstm_cell_staged_build) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(model);
  PolyTensor *x = poly_model_input(model, "x", POLY_FLOAT32, (int64_t[]){1, 2}, 2);
  PolyTensor *h = NULL, *c = NULL;
  ASSERT_INT_EQ(poly_model_lstm_cell(model, "cell", x, NULL, NULL, 2, 2, true, &h, &c), 0);
  ASSERT_NOT_NULL(h);
  ASSERT_NOT_NULL(c);
  ASSERT_INT_EQ(poly_model_output(model, "hidden", h), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_output(model, "cell_state", c), POLY_STATUS_OK);
  const char *inputs[] = {"x"}, *outputs[] = {"hidden", "cell_state"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(model, "forward", inputs, 1, outputs, 2, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(model, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_param_count(model), 4);
  float zero[16] = {0}, input[] = {1, 1}, output[2];
  ASSERT_INT_EQ(poly_model_write_buf_named(model, "cell.weight_ih", zero, sizeof(zero)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(model, "cell.weight_hh", zero, sizeof(zero)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(model, "cell.bias_ih", zero, 8 * sizeof(float)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(model, "cell.bias_hh", zero, 8 * sizeof(float)), 0);
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", input, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_call(model, "forward", io, 1), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "hidden", output, sizeof(output)), 0);
  ASSERT_FLOAT_EQ(output[0], 0, 1e-6);
  ASSERT_FLOAT_EQ(output[1], 0, 1e-6);
  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(model, &ir_len);
  ASSERT_NOT_NULL(ir);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(restored);
  free(ir);
  ASSERT_INT_EQ(poly_model_param_count(restored), 4);
  poly_model_free(restored);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, nn_lstm_explicit_state_training_checkpoint) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(model);
  int64_t shape[] = {1, 2};
  PolyTensor *x = poly_model_input(model, "x", POLY_FLOAT32, shape, 2);
  PolyTensor *h0 = poly_model_input(model, "h", POLY_FLOAT32, shape, 2);
  PolyTensor *c0 = poly_model_input(model, "c", POLY_FLOAT32, shape, 2);
  PolyTensor *h = NULL, *c = NULL;
  ASSERT_INT_EQ(poly_model_lstm_cell(model, "cell", x, h0, c0, 2, 2, false, &h, &c), 0);
  PolyTensor *square = poly_tensor_alu2(ctx, POLY_OP_MUL, h, h);
  PolyTensor *loss = poly_tensor_sum(ctx, square, (int64_t[]){0, 1}, 2, false);
  ASSERT_NOT_NULL(loss);
  ASSERT_INT_EQ(poly_model_output(model, "hidden", h), 0);
  ASSERT_INT_EQ(poly_model_output(model, "cell_state", c), 0);
  ASSERT_INT_EQ(poly_model_output(model, "cost", loss), 0);
  const char *inputs[] = {"x", "h", "c"}, *outputs[] = {"hidden", "cell_state"},
             *objective[] = {"cost"};
  ASSERT_INT_EQ(poly_model_entrypoint(model, "forward", inputs, 3, outputs, 2, NULL), 0);
  PolyEntrypointOptions options = {.objective = "cost"};
  ASSERT_INT_EQ(poly_model_entrypoint(model, "loss", inputs, 3, objective, 1, &options), 0);
  ASSERT_INT_EQ(poly_model_build(model, NULL), 0);
  float wi[16], wh[16], xd[] = {1, 2}, hd[2] = {0}, cd[2] = {0};
  for (int i = 0; i < 16; i++) {
    wi[i] = .25f;
    wh[i] = .125f;
  }
  ASSERT_INT_EQ(poly_model_write_buf_named(model, "cell.weight_ih", wi, sizeof(wi)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(model, "cell.weight_hh", wh, sizeof(wh)), 0);
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", xd, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("h", hd, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("c", cd, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_call(model, "forward", io, 3), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "hidden", hd, sizeof(hd)), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "cell_state", cd, sizeof(cd)), 0);
  float gate = 1.f / (1.f + expf(-.75f));
  ASSERT_FLOAT_EQ(cd[0], gate * tanhf(.75f), 1e-6);
  ASSERT_FLOAT_EQ(hd[0], gate * tanhf(cd[0]), 1e-6);
  float old_c = cd[0];
  ASSERT_INT_EQ(poly_model_call(model, "forward", io, 3), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "cell_state", cd, sizeof(cd)), 0);
  ASSERT_TRUE(cd[0] > old_c);
  ASSERT_INT_EQ(poly_model_set_optimizer(model, POLY_OPTIM_ADAM, .01f, .9f, .999f, 1e-8f, 0), 0);
  float loss_a, loss_b;
  ASSERT_INT_EQ(poly_model_train_step(model, "loss", io, 3, &loss_a), 0);
  int ir_len, weights_len;
  uint8_t *ir = poly_model_export_ir(model, &ir_len),
          *weights = poly_model_export_weights(model, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_INT_EQ(poly_model_set_optimizer(restored, POLY_OPTIM_ADAM, .01f, .9f, .999f, 1e-8f, 0), 0);
  ASSERT_INT_EQ(poly_model_train_step(model, "loss", io, 3, &loss_a), 0);
  ASSERT_INT_EQ(poly_model_train_step(restored, "loss", io, 3, &loss_b), 0);
  ASSERT_FLOAT_EQ(loss_a, loss_b, 1e-6);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "cell.weight_ih", wi, sizeof(wi)), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(restored, "cell.weight_ih", wh, sizeof(wh)), 0);
  for (int i = 0; i < 16; i++)
    ASSERT_FLOAT_EQ(wi[i], wh[i], 1e-6);
  ASSERT_TRUE(fabsf(wi[0] - .25f) > 1e-5);
  free(ir);
  free(weights);
  poly_model_free(restored);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_build_after_until_realize_uses_explicit_current_resource) {
  /* Approved Polygrad lifecycle: late capture cannot recover the retired ADD
   * producer. It packages the exact current BUFFER as a resource-backed,
   * zero-input program instead. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_UNTIL_REALIZE), 0);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  int64_t shape[1] = {2};
  float values[2] = {1.0f, 2.0f};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_INTERP);
  PolyTensor *one = poly_tensor_const_like_float(ctx, x, 1.0);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, one);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(one);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_buffer_write(ctx, x->uop_physical, values, sizeof(values)), 0);
  PolyUOp *producer = out->uop_logical;
  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, &out, 1, &realized), 0);
  ASSERT_PTR_EQ(realized, out);
  ASSERT_INT_EQ(out->logical_state, POLY_LOGICAL_RETIRED);
  ASSERT_FALSE(poly_uop_reachable(ctx, out->uop_logical, producer));

  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_state(inst, "current", out, 0), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(poly_model_entrypoint(inst, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_forward(inst, NULL, 0), 0);

  int64_t numel = 0;
  float *got = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(got);
  ASSERT_INT_EQ(numel, 2);
  ASSERT_FLOAT_EQ(got[0], 2.0f, 1e-6f);
  ASSERT_FLOAT_EQ(got[1], 3.0f, 1e-6f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_build_after_until_realize_requires_resource_binding) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_UNTIL_REALIZE), 0);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  int64_t shape[1] = {2};
  float values[2] = {1.0f, 2.0f};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_INTERP);
  PolyTensor *out =
      poly_tensor_alu2(ctx, POLY_OP_ADD, x, poly_tensor_const_like_float(ctx, x, 1.0));
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_buffer_write(ctx, x->uop_physical, values, sizeof(values)), 0);
  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, &out, 1, &realized), 0);
  ASSERT_INT_EQ(out->logical_state, POLY_LOGICAL_RETIRED);

  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(poly_model_entrypoint(inst, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK);
  PolyDiagnostic error = {0};
  ASSERT_INT_EQ(poly_model_build(inst, &error), POLY_STATUS_INVALID);
  ASSERT_TRUE(strstr(error.message, "unbound state storage BUFFER") != NULL);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_logical_only_output_places_and_runs) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(ctx);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {4};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  PolyUOp *logical =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_tensor_uop_logical(x), poly_tensor_uop_logical(w));
  PolyTensor *out =
      poly_tensor_create_with_roots(ctx, logical, NULL, POLY_TENSOR_VALUE, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(out);
  ASSERT_EQ(poly_tensor_uop_physical(out), NULL);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );

  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_stage(inst), POLY_MODEL_BUILT);

  int64_t n = 0;
  float *w_data = poly_model_param_data(inst, 0, &n);
  ASSERT_NOT_NULL(w_data);
  ASSERT_INT_EQ((int)n, 4);
  for (int i = 0; i < 4; i++)
    w_data[i] = (float)(10 * (i + 1));
  float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  float *result = poly_model_buf_data_named(inst, "output", &n);
  ASSERT_NOT_NULL(result);
  ASSERT_FLOAT_EQ(result[0], 11.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[1], 22.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[2], 33.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[3], 44.0f, 1e-5f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, typed_io_preserves_integer_bytes_and_rejects_partial_updates) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {3};
  PolyTensor *x = poly_model_input(inst, "x", POLY_INT32, shape, 1);
  PolyTensor *y = poly_model_input(inst, "y", POLY_INT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(y);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, x, y);
  ASSERT_NOT_NULL(sum);
  PolyTensor *out = poly_tensor_cast_by_id(ctx, sum, poly_dtype_id_by_name("float32"));
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);

  const char *inputs[] = {"x", "y"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 2, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  int32_t x_data[] = {0, 1, 2};
  int32_t y_data[] = {3, 4, 5};
  PolyIOBinding valid[] = {
      POLY_IO_BINDING_ARRAY("x", x_data, POLY_INT32),
      POLY_IO_BINDING_ARRAY("y", y_data, POLY_INT32),
  };
  ASSERT_INT_EQ(poly_model_forward(inst, valid, 2), 0);

  int32_t stored_x[3] = {0};
  int32_t stored_y[3] = {0};
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "x", stored_x, sizeof(stored_x)), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "y", stored_y, sizeof(stored_y)), 0);
  ASSERT_INT_EQ(stored_x[0], 0);
  ASSERT_INT_EQ(stored_x[1], 1);
  ASSERT_INT_EQ(stored_x[2], 2);
  ASSERT_INT_EQ(stored_y[0], 3);
  ASSERT_INT_EQ(stored_y[1], 4);
  ASSERT_INT_EQ(stored_y[2], 5);

  int64_t n = 0;
  float *out_data = poly_model_buf_data_named(inst, "output", &n);
  ASSERT_NOT_NULL(out_data);
  ASSERT_INT_EQ((int)n, 3);
  ASSERT_FLOAT_EQ(out_data[0], 3.0f, 0.0f);
  ASSERT_FLOAT_EQ(out_data[1], 5.0f, 0.0f);
  ASSERT_FLOAT_EQ(out_data[2], 7.0f, 0.0f);

  /* Pinned TinyJit rejects a replay whose complete input signature differs
   * (tinygrad/engine/jit.py:303-309). Missing and duplicate rows must fail
   * before either input buffer is changed. */
  int32_t replacement_x[] = {9, 9, 9};
  PolyIOBinding missing_y[] = {
      POLY_IO_BINDING_ARRAY("x", replacement_x, POLY_INT32),
  };
  ASSERT_TRUE(poly_model_forward(inst, missing_y, 1) < 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "x", stored_x, sizeof(stored_x)), 0);
  ASSERT_INT_EQ(stored_x[0], 0);

  PolyIOBinding duplicate_x[] = {
      POLY_IO_BINDING_ARRAY("x", replacement_x, POLY_INT32),
      POLY_IO_BINDING_ARRAY("x", replacement_x, POLY_INT32),
      POLY_IO_BINDING_ARRAY("y", y_data, POLY_INT32),
  };
  ASSERT_TRUE(poly_model_forward(inst, duplicate_x, 3) < 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "x", stored_x, sizeof(stored_x)), 0);
  ASSERT_INT_EQ(stored_x[0], 0);

  float wrong_y[] = {1.0f, 2.0f, 3.0f};
  PolyIOBinding wrong_dtype[] = {
      POLY_IO_BINDING_ARRAY("x", replacement_x, POLY_INT32),
      POLY_IO_BINDING_ARRAY("y", wrong_y, POLY_FLOAT32),
  };
  ASSERT_TRUE(poly_model_forward(inst, wrong_dtype, 2) < 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "x", stored_x, sizeof(stored_x)), 0);
  ASSERT_INT_EQ(stored_x[0], 0);
  ASSERT_INT_EQ(stored_x[1], 1);
  ASSERT_INT_EQ(stored_x[2], 2);

  PolyIOBinding wrong_length =
      POLY_IO_BINDING_BYTES("x", replacement_x, 2 * sizeof(int32_t), POLY_INT32);
  ASSERT_TRUE(poly_model_forward(inst, &wrong_length, 1) < 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(inst, "x", stored_x, sizeof(stored_x)), 0);
  ASSERT_INT_EQ(stored_x[0], 0);
  ASSERT_INT_EQ(stored_x[1], 1);
  ASSERT_INT_EQ(stored_x[2], 2);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, existing_bindings_retain_physical_entrypoint_and_portable_ir) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);

  int64_t shape[] = {4};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w =
      poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, poly_ctx_get_preferred_device(ctx));
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entries, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);

  PolyUOp *physical_sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(physical_sink);
  ASSERT_INT_EQ(physical_sink->op, POLY_OP_SINK);
  ASSERT_INT_EQ(physical_sink->n_src, 1);
  PolyUOp *physical_store = physical_sink->src[0];
  ASSERT_INT_EQ(physical_store->op, POLY_OP_STORE);
  ASSERT_INT_EQ(physical_store->n_src, 2);
  ASSERT_INT_EQ(poly_uop_device(physical_store->src[0]), POLY_DEVICE_CPU);
  PolyUOp *physical_add = physical_store->src[1];
  ASSERT_INT_EQ(physical_add->op, POLY_OP_ADD);
  ASSERT_INT_EQ(poly_uop_device(physical_add->src[0]), POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_uop_device(physical_add->src[1]), POLY_DEVICE_CPU);
  ASSERT_PTR_EQ(physical_add->src[0], poly_uop_get_buffer_identity(poly_tensor_uop_physical(x)));
  ASSERT_PTR_EQ(physical_add->src[1], poly_uop_get_buffer_identity(poly_tensor_uop_physical(w)));

  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  ASSERT_NOT_NULL(ir);
  PolyIrSpec imported = {0};
  ASSERT_INT_EQ(poly_ir_import(ir, ir_len, &imported), 0);
  ASSERT_INT_EQ(imported.n_entrypoints, 1);
  PolyUOp *logical_sink = imported.entrypoints[0].sink;
  ASSERT_INT_EQ(logical_sink->op, POLY_OP_SINK);
  PolyUOp *logical_store = logical_sink->src[0];
  ASSERT_INT_EQ(logical_store->op, POLY_OP_STORE);
  ASSERT_INT_EQ(poly_uop_device(logical_store->src[0]), POLY_DEVICE_AUTO);
  PolyUOp *logical_add = logical_store->src[1];
  ASSERT_INT_EQ(logical_add->op, POLY_OP_ADD);
  ASSERT_INT_EQ(poly_uop_device(logical_add->src[0]), POLY_DEVICE_AUTO);
  ASSERT_INT_EQ(poly_uop_device(logical_add->src[1]), POLY_DEVICE_AUTO);

  int64_t numel = 0;
  float *w_data = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(w_data);
  ASSERT_INT_EQ((int)numel, 4);
  w_data[0] = 10.0f;
  w_data[1] = 20.0f;
  w_data[2] = 30.0f;
  w_data[3] = 40.0f;
  float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  float *result = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(result);
  ASSERT_FLOAT_EQ(result[0], 11.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[1], 22.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[2], 33.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[3], 44.0f, 1e-5f);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, owns_physical_residency_after_source_tensors_retire) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);

  int64_t shape[] = {4};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entries, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_TRUE(ctx->mem_used > 0);

  poly_tensor_release(out);
  poly_tensor_release(w);
  poly_tensor_release(x);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_TRUE(ctx->mem_used > 0);

  float *w_data = poly_model_param_data(inst, 0, NULL);
  ASSERT_NOT_NULL(w_data);
  for (int i = 0; i < 4; i++)
    w_data[i] = (float)(10 * (i + 1));
  float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  float *result = poly_model_buf_data_named(inst, "output", NULL);
  ASSERT_NOT_NULL(result);
  ASSERT_FLOAT_EQ(result[0], 11.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[1], 22.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[2], 33.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[3], 44.0f, 1e-5f);

  poly_model_free(inst);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(ctx->mem_used, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_build_validation_rewinds_scratch_on_success) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {4};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);

  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );

  size_t scratch_before = poly_arena_used(ctx->scratch);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_stage_guards) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_forward(inst, NULL, 0), -1);

  int64_t shape[] = {1};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_INT_EQ(poly_model_output(inst, "output", x), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_TRUE(poly_model_param(inst, "late", POLY_FLOAT32, shape, 1) == NULL);
  PolyDiagnostic err_record;
  const PolyDiagnostic *err =
      poly_model_error_copy(inst, &err_record, sizeof(err_record)) >= 0 ? &err_record : NULL;
  ASSERT_NOT_NULL(err);
  ASSERT_STR_EQ(err->code, "BAD_STAGE");

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_build_validation_rewinds_scratch_on_unbound_storage) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {4};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);

  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, test_ctx_execution_device(ctx));
  ASSERT_NOT_NULL(w);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );

  size_t scratch_before = poly_arena_used(ctx->scratch);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_INVALID);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_build_rejects_unbound_storage_leaf) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {4};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);

  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, test_ctx_execution_device(ctx));
  ASSERT_NOT_NULL(w);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_INVALID);
  ASSERT_INT_EQ(poly_model_stage(inst), POLY_MODEL_FAILED);
  PolyDiagnostic err_record;
  const PolyDiagnostic *err =
      poly_model_error_copy(inst, &err_record, sizeof(err_record)) >= 0 ? &err_record : NULL;
  ASSERT_NOT_NULL(err);
  ASSERT_TRUE(strstr(err->message, "unbound storage") != NULL);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_bindings_set_tensor_provenance) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {4};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  PolyTensor *y = poly_model_target(inst, "y", POLY_FLOAT32, shape, 1);
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(y);
  ASSERT_NOT_NULL(w);

  ASSERT_INT_EQ(poly_tensor_provenance(x), POLY_TENSOR_PROVENANCE_USER_INPUT);
  ASSERT_INT_EQ(poly_tensor_provenance(y), POLY_TENSOR_PROVENANCE_USER_INPUT);
  ASSERT_INT_EQ(poly_tensor_provenance(w), POLY_TENSOR_PROVENANCE_PARAM_INIT);

  PolyTensor *bindings[] = {x, y, w};
  PolyDevice expected_device = poly_ctx_get_preferred_device(ctx);
  if (!poly_device_can_execute(expected_device)) expected_device = poly_device_default();
  for (int i = 0; i < 3; i++) {
    PolyUOp *logical =
        (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_logical(bindings[i]));
    PolyUOp *physical =
        (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(bindings[i]));
    ASSERT_NOT_NULL(logical);
    ASSERT_NOT_NULL(physical);
    ASSERT_PTR_NEQ(logical, physical);
    ASSERT_INT_EQ(logical->n_src, 1);
    ASSERT_INT_EQ(physical->n_src, 1);
    ASSERT_INT_EQ(physical->src[0]->op, POLY_OP_CONST);
    ASSERT_INT_EQ(physical->arg.kind, POLY_ARG_PARAM);
    ASSERT_INT_EQ(logical->src[0]->arg.i, physical->arg.param->slot);
    ASSERT_INT_EQ(poly_uop_device(physical), expected_device);
  }

  PolyTensor *w_cuda = poly_tensor_to_device(ctx, w, POLY_DEVICE_CUDA);
  ASSERT_NOT_NULL(w_cuda);
  ASSERT_INT_EQ(poly_tensor_provenance(w_cuda), POLY_TENSOR_PROVENANCE_PARAM_INIT);

  PolyTensor *state = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(state);
  ASSERT_INT_EQ(poly_model_state(inst, "loaded", state, 0), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_tensor_provenance(state), POLY_TENSOR_PROVENANCE_STATE_LOADED);

  PolyTensor *aux = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(aux);
  ASSERT_INT_EQ(poly_model_aux(inst, "aux", aux, 0), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_tensor_provenance(aux), POLY_TENSOR_PROVENANCE_STATE_LOADED);

  ASSERT_INT_EQ(poly_model_output(inst, "echo", x), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_tensor_provenance(x), POLY_TENSOR_PROVENANCE_USER_INPUT);

  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_tensor_provenance(out), POLY_TENSOR_PROVENANCE_COMPUTED);
  ASSERT_INT_EQ(poly_model_output(inst, "computed", out), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_tensor_provenance(out), POLY_TENSOR_PROVENANCE_COMPUTED);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_build_rejects_provenance_only_unbound_alias) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t x_shape[] = {2, 2};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, x_shape, 2);
  ASSERT_NOT_NULL(x);

  int64_t w_shape[] = {2, 2};
  PolyDevice device = test_ctx_execution_device(ctx);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, w_shape, 2, device);
  ASSERT_NOT_NULL(w);
  poly_tensor_set_provenance(w, POLY_TENSOR_PROVENANCE_PARAM_INIT);

  PolyTensor *w_alias = poly_tensor_create_with_roots(
      ctx, poly_tensor_uop_logical(w), poly_tensor_uop_physical(w), POLY_TENSOR_VALUE, device
  );
  ASSERT_NOT_NULL(w_alias);

  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w_alias);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_INVALID);
  PolyDiagnostic err_record;
  const PolyDiagnostic *err =
      poly_model_error_copy(inst, &err_record, sizeof(err_record)) >= 0 ? &err_record : NULL;
  ASSERT_NOT_NULL(err);
  ASSERT_TRUE(strstr(err->message, "unbound") != NULL);
  ASSERT_TRUE(strstr(err->message, "storage") != NULL);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_runtime_trainability_is_model_metadata) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t x_shape[] = {1, 1};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, x_shape, 2);
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT32, x_shape, 2);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_param_count(inst), 1);
  ASSERT_TRUE(poly_model_param_trainable(inst, 0));
  ASSERT_INT_EQ(poly_model_set_param_trainable(inst, 0, false), 0);
  ASSERT_TRUE(!poly_model_param_trainable(inst, 0));
  ASSERT_EQ(poly_model_set_param_trainable(inst, 0, true), 0);
  ASSERT_TRUE(poly_model_param_trainable(inst, 0));
  ASSERT_EQ(poly_model_set_param_trainable(inst, 0, false), 0);
  ASSERT_FALSE(poly_model_param_trainable(inst, 0));

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, binding_frozen_flag_sets_resource_trainability) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {1};
  PolyDevice device = test_ctx_execution_device(ctx);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w, .flags = POLY_BIND_F_FROZEN},
      {.name = "out", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"out"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1},
  };
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_param_count(inst), 1);
  ASSERT_TRUE(!poly_model_param_trainable(inst, 0));

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, residency_root_deduplication_is_linear) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyModel *model = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(model);
  int64_t shape[] = {1};
  PolyTensor *x = poly_model_input(model, "x", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  for (int i = 0; i < 128; i++) {
    char name[32];
    snprintf(name, sizeof(name), "weight%d", i);
    ASSERT_NOT_NULL(poly_model_param(model, name, POLY_FLOAT32, shape, 1));
  }
  ASSERT_INT_EQ(poly_model_output(model, "y", x), POLY_STATUS_OK);
  const char *inputs[] = {"x"}, *outputs[] = {"y"};
  ASSERT_INT_EQ(poly_model_entrypoint(model, "forward", inputs, 1, outputs, 1, NULL), 0);
  ASSERT_INT_EQ(poly_model_build(model, NULL), 0);
  size_t before = poly_model_test_residency_root_checks();
  ASSERT_INT_EQ(poly_model_set_param_trainable(model, 0, false), 0);
  size_t checks = poly_model_test_residency_root_checks() - before;
  int count = poly_model_buf_count(model);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  /* Count membership work, not timing: each published field gets one lookup. */
  ASSERT_TRUE(checks < (size_t)count * 12);
  PASS();
}

TEST(model, trainability_batch_validates_before_changing_any_buffer) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyModel *model = poly_model_new(ctx, NULL);
  int64_t shape[] = {1};
  PolyTensor *a = poly_model_param(model, "a", POLY_FLOAT32, shape, 1);
  PolyTensor *b = poly_model_param(model, "b", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  ASSERT_INT_EQ(poly_model_state(model, "alias", a, 0), 0);
  PolyTensor *y = poly_tensor_alu2(ctx, POLY_OP_ADD, a, b);
  ASSERT_INT_EQ(poly_model_output(model, "y", y), 0);
  const char *outputs[] = {"y"};
  ASSERT_INT_EQ(poly_model_entrypoint(model, "forward", NULL, 0, outputs, 1, NULL), 0);
  ASSERT_INT_EQ(poly_model_build(model, NULL), 0);
  int ai = poly_model_find_buf(model, "a"), bi = poly_model_find_buf(model, "b");
  int alias = poly_model_find_buf(model, "alias");
  ASSERT_TRUE(ai >= 0 && bi >= 0 && alias >= 0);
  int invalid[] = {ai, poly_model_buf_count(model)}, indices[] = {ai, bi, ai};
  ASSERT_INT_EQ(poly_model_set_bufs_trainable(model, invalid, 2, false), -1);
  ASSERT_INT_EQ(poly_model_set_bufs_trainable(model, NULL, 1, false), -1);
  ASSERT_INT_EQ(poly_model_set_bufs_trainable(model, indices, -1, false), -1);
  ASSERT_INT_EQ(poly_model_set_bufs_trainable(model, NULL, 0, false), 0);
  ASSERT_TRUE(poly_model_buf_trainable(model, ai));
  ASSERT_TRUE(poly_model_buf_trainable(model, bi));
  poly_model_test_fail_residency_roots_after(3);
  ASSERT_INT_EQ(poly_model_set_bufs_trainable(model, indices, 3, false), -1);
  ASSERT_TRUE(poly_model_buf_trainable(model, ai));
  ASSERT_TRUE(poly_model_buf_trainable(model, bi));
  ASSERT_INT_EQ(poly_model_set_bufs_trainable(model, indices, 3, false), 0);
  ASSERT_FALSE(poly_model_buf_trainable(model, ai));
  ASSERT_FALSE(poly_model_buf_trainable(model, bi));
  ASSERT_FALSE(poly_model_buf_trainable(model, alias));
  ASSERT_INT_EQ(poly_model_set_bufs_trainable(model, &alias, 1, true), 0);
  ASSERT_TRUE(poly_model_buf_trainable(model, ai));
  ASSERT_TRUE(poly_model_buf_trainable(model, alias));
  ASSERT_FALSE(poly_model_buf_trainable(model, bi));
  int ir_len;
  uint8_t *ir = poly_model_export_ir(model, &ir_len);
  ASSERT_NOT_NULL(ir);
  PolyModel *loaded = poly_model_from_ir_into(ctx, ir, ir_len, NULL, 0, POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(loaded);
  ASSERT_TRUE(poly_model_buf_trainable(loaded, poly_model_find_buf(loaded, "a")));
  ASSERT_FALSE(poly_model_buf_trainable(loaded, poly_model_find_buf(loaded, "b")));
  poly_model_free(loaded);
  free(ir);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_objective_accepts_one_element_output) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {1};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_INT_EQ(poly_model_output(inst, "loss", x), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"loss"};
  PolyEntrypointOptions opts = {.objective = "loss"};
  ASSERT_INT_EQ(poly_model_entrypoint(inst, "loss", inputs, 1, outputs, 1, &opts), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_objective_round_trips_through_ir) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t x_shape[] = {1};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, x_shape, 1);
  ASSERT_NOT_NULL(x);
  PolyTensor *y = poly_model_target(inst, "y", POLY_FLOAT32, x_shape, 1);
  ASSERT_NOT_NULL(y);

  ASSERT_INT_EQ(poly_model_output(inst, "logits", x), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_output(inst, "loss", y), POLY_STATUS_OK);

  const char *forward_inputs[] = {"x"};
  const char *forward_outputs[] = {"logits"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", forward_inputs, 1, forward_outputs, 1, NULL),
      POLY_STATUS_OK
  );

  const char *loss_inputs[] = {"x", "y"};
  const char *loss_outputs[] = {"loss"};
  PolyEntrypointOptions opts = {.objective = "loss", .flags = 5};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "loss", loss_inputs, 2, loss_outputs, 1, &opts), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  ASSERT_NOT_NULL(ir);

  PolyIrSpec imported;
  ASSERT_INT_EQ(poly_ir_import(ir, ir_len, &imported), 0);
  ASSERT_INT_EQ(imported.n_entrypoints, 2);
  ASSERT_STR_EQ(imported.entrypoints[1].name, "loss");
  ASSERT_INT_EQ(imported.entrypoints[1].n_inputs, 2);
  ASSERT_STR_EQ(imported.entrypoints[1].inputs[0], "x");
  ASSERT_STR_EQ(imported.entrypoints[1].inputs[1], "y");
  ASSERT_INT_EQ(imported.entrypoints[1].n_outputs, 1);
  ASSERT_STR_EQ(imported.entrypoints[1].outputs[0], "loss");
  ASSERT_STR_EQ(imported.entrypoints[1].objective, "loss");
  ASSERT_INT_EQ(imported.entrypoints[1].flags, 5);

  poly_ir_spec_free(&imported);
  poly_ctx_destroy(imported.ctx);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_objective_rejects_vector_output) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {2};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_INT_EQ(poly_model_output(inst, "loss", x), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"loss"};
  PolyEntrypointOptions opts = {.objective = "loss"};
  ASSERT_INT_EQ(poly_model_entrypoint(inst, "loss", inputs, 1, outputs, 1, &opts), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_INVALID);
  ASSERT_INT_EQ(poly_model_stage(inst), POLY_MODEL_FAILED);
  PolyDiagnostic err_record;
  const PolyDiagnostic *err =
      poly_model_error_copy(inst, &err_record, sizeof(err_record)) >= 0 ? &err_record : NULL;
  ASSERT_NOT_NULL(err);
  ASSERT_TRUE(strstr(err->message, "scalar or one element") != NULL);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, named_value_state_preserves_logical_program_and_binds_physical_storage) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyDevice device = test_ctx_execution_device(ctx);

  PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  float av[] = {1.0f, 2.0f};
  float bv[] = {3.0f, 4.0f};
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(a), av, sizeof(av)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(b), bv, sizeof(bv)), 0);

  PolyTensor *w = poly_tensor_alu2(ctx, POLY_OP_ADD, a, b);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *y = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(y);
  PolyUOp *source_logical = poly_tensor_uop_logical(w);
  PolyUOp *source_physical = poly_tensor_uop_physical(w);
  ASSERT_INT_EQ(source_logical->op, POLY_OP_ADD);
  ASSERT_INT_EQ(source_physical->op, POLY_OP_ADD);
  ASSERT_EQ(poly_uop_get_buffer_identity(source_logical), NULL);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = y},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1},
  };
  PolyDiagnostic error = {0};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, &error);
  ASSERT_NOT_NULL(inst);

  ASSERT_PTR_EQ(poly_tensor_uop_logical(w), source_logical);
  ASSERT_PTR_EQ(poly_tensor_uop_physical(w), source_physical);
  ASSERT_INT_EQ(model_count_root_op(ctx, poly_model_get_sink(inst, "forward"), POLY_OP_ADD), 0);

  int64_t n = 0;
  float *state_data = poly_model_param_data(inst, 0, &n);
  ASSERT_NOT_NULL(state_data);
  ASSERT_INT_EQ((int)n, 2);
  ASSERT_FLOAT_EQ(state_data[0], 4.0f, 1e-6f);
  ASSERT_FLOAT_EQ(state_data[1], 6.0f, 1e-6f);

  float xv[] = {2.0f, 3.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", xv, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  float *out = poly_model_buf_data_named(inst, "output", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 8.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[1], 18.0f, 1e-5f);

  int ir_len = 0, weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);

  /* Tinygrad load_state_dict replaces only the named Tensor's current UOp
   * (`nn/state.py:126-160`); it does not rewrite an already-built program.
   * Polygrad's portable divergence keeps that exact program and binds the
   * named value only while constructing the active physical graph. */
  PolyIrSpec portable = {0};
  ASSERT_INT_EQ(poly_ir_import(ir, ir_len, &portable), 0);
  PolyUOp *portable_w = NULL;
  for (int i = 0; i < portable.n_bufs; i++)
    if (strcmp(portable.bufs[i].name, "w") == 0) portable_w = portable.bufs[i].buffer;
  ASSERT_NOT_NULL(portable_w);
  ASSERT_INT_EQ(portable_w->op, POLY_OP_ADD);
  ASSERT_INT_EQ(model_count_root_op(portable.ctx, portable.entrypoints[0].sink, POLY_OP_ADD), 1);
  ASSERT_TRUE(poly_uop_reachable(portable.ctx, portable.entrypoints[0].sink, portable_w));
  PolyCtx *portable_ctx = portable.ctx;
  poly_ir_spec_free(&portable);
  poly_ctx_destroy(portable_ctx);

  ASSERT_EQ(poly_model_from_ir(ir, ir_len, NULL, 0, NULL), NULL);
  float unrelated_data[] = {9.0f, 9.0f};
  PolySafetensorEntry unrelated = {
      .name = "other",
      .data = unrelated_data,
      .shape = shape,
      .ndim = 1,
  };
  int partial_len = 0;
  uint8_t *partial = poly_safetensors_encode(&unrelated, 1, NULL, &partial_len);
  ASSERT_NOT_NULL(partial);
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, partial, partial_len, NULL), NULL);
  free(partial);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_INT_EQ(
      model_count_root_op(
          poly_model_ctx(restored), poly_model_get_sink(restored, "forward"), POLY_OP_ADD
      ),
      0
  );
  ASSERT_INT_EQ(poly_model_forward(restored, io, 1), 0);
  out = poly_model_buf_data_named(restored, "output", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 8.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out[1], 18.0f, 1e-5f);

  poly_model_free(restored);
  free(weights);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, fresh_import_evaluates_closed_named_initializer_once) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyUOp *x = poly_uop_new_logical_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *three = poly_uop_full(ctx, shape, 1, 3.0);
  PolyUOp *one = poly_uop_full(ctx, shape, 1, 1.0);
  PolyUOp *w = poly_uop_add(ctx, three, one);
  PolyUOp *y = poly_uop_mul(ctx, x, w);
  PolyUOp *out_buffer = poly_uop_new_logical_buffer(ctx, POLY_FLOAT32, 2);
  PolyUOp *store = poly_uop_store_val(ctx, out_buffer, y);
  PolyUOp *sink = poly_uop_sink1(ctx, store);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(y);
  ASSERT_NOT_NULL(out_buffer);
  ASSERT_NOT_NULL(sink);
  ASSERT_INT_EQ(w->op, POLY_OP_ADD);
  ASSERT_EQ(poly_uop_get_buffer_identity(w), NULL);

  PolyIrBufEntry bufs[] = {
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = x, .shape = {2}, .ndim = 1},
      {.name = "w",
       .role = POLY_IR_ROLE_PARAM,
       .buffer = w,
       .shape = {2},
       .ndim = 1,
       .trainable = true,
       .trainable_set = true},
      {.name = "output",
       .role = POLY_IR_ROLE_OUTPUT,
       .buffer = out_buffer,
       .shape = {2},
       .ndim = 1},
  };
  PolyIrEntrypoint eps[] = {{.name = "forward", .sink = sink}};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = eps,
      .n_entrypoints = 1,
  };
  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);

  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);
  PolyCtx *imported_ctx = poly_model_ctx(inst);
  ASSERT_INT_EQ(
      model_count_root_op(imported_ctx, poly_model_get_sink(inst, "forward"), POLY_OP_ADD), 0
  );
  int exported_len = 0;
  uint8_t *exported = poly_model_export_ir(inst, &exported_len);
  ASSERT_NOT_NULL(exported);
  PolyIrSpec portable = {0};
  ASSERT_INT_EQ(poly_ir_import(exported, exported_len, &portable), 0);
  PolyUOp *portable_w = NULL;
  for (int i = 0; i < portable.n_bufs; i++)
    if (strcmp(portable.bufs[i].name, "w") == 0) portable_w = portable.bufs[i].buffer;
  ASSERT_NOT_NULL(portable_w);
  ASSERT_INT_EQ(portable_w->op, POLY_OP_ADD);
  ASSERT_TRUE(poly_uop_reachable(portable.ctx, portable.entrypoints[0].sink, portable_w));
  PolyCtx *portable_ctx = portable.ctx;
  poly_ir_spec_free(&portable);
  poly_ctx_destroy(portable_ctx);
  free(exported);

  int64_t n = 0;
  float *weight = poly_model_param_data(inst, 0, &n);
  ASSERT_NOT_NULL(weight);
  ASSERT_INT_EQ(n, 2);
  ASSERT_FLOAT_EQ(weight[0], 4.0f, 1e-6f);
  ASSERT_FLOAT_EQ(weight[1], 4.0f, 1e-6f);
  float xv[] = {2.0f, 3.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", xv, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  float *output = poly_model_buf_data_named(inst, "output", &n);
  ASSERT_NOT_NULL(output);
  ASSERT_FLOAT_EQ(output[0], 8.0f, 1e-5f);
  ASSERT_FLOAT_EQ(output[1], 12.0f, 1e-5f);
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  weight = poly_model_param_data(inst, 0, &n);
  ASSERT_FLOAT_EQ(weight[0], 4.0f, 1e-6f);
  ASSERT_FLOAT_EQ(weight[1], 4.0f, 1e-6f);

  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, stochastic_named_state_requires_checkpoint_for_portable_activation) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  const int f32_id = poly_dtype_id_by_name("float32");
  PolyDevice device = test_ctx_execution_device(ctx);
  poly_tensor_manual_seed(ctx, 11);
  PolyTensor *w = poly_tensor_rand_by_id(ctx, shape, 1, f32_id, device, 1);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(model_count_root_op(ctx, poly_tensor_uop_logical(w), POLY_OP_CONTIGUOUS), 1);
  ASSERT_TRUE(model_count_root_op(ctx, poly_tensor_uop_logical(w), POLY_OP_AFTER) > 0);
  ASSERT_TRUE(model_count_root_op(ctx, poly_tensor_uop_logical(w), POLY_OP_STORE) > 0);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyDiagnostic error = {0};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, &error);
  ASSERT_NOT_NULL(inst);

  int ir_len = 0, weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);

  /* Pinned Tensor RNG advances storage-backed per-device counters through
   * STORE/AFTER (tensor.py:473-504).  The portable deterministic Model
   * contract cannot replay that history, so bytes are mandatory. */
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, NULL, 0, NULL), NULL);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_INT_EQ(poly_model_param_nbytes(restored, 0), poly_model_param_nbytes(inst, 0));
  ASSERT_TRUE(
      memcmp(
          poly_model_param_data_raw(inst, 0, NULL), poly_model_param_data_raw(restored, 0, NULL),
          poly_model_param_nbytes(inst, 0)
      ) == 0
  );

  float xv[] = {2.0f, 3.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", xv, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  ASSERT_INT_EQ(poly_model_forward(restored, io, 1), 0);
  int64_t source_n = 0, restored_n = 0;
  float *source_out = poly_model_buf_data_named(inst, "output", &source_n);
  float *restored_out = poly_model_buf_data_named(restored, "output", &restored_n);
  ASSERT_NOT_NULL(source_out);
  ASSERT_NOT_NULL(restored_out);
  ASSERT_INT_EQ(source_n, restored_n);
  for (int64_t i = 0; i < source_n; i++)
    ASSERT_FLOAT_EQ(source_out[i], restored_out[i], 0.0f);

  poly_model_free(restored);
  free(weights);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, duplicate_abi_storage_alias_fails_closed_like_tinyjit) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, test_ctx_execution_device(ctx));
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, x);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "a", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "b", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"a", "b"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 2,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entries, 1, NULL, NULL);
  ASSERT_EQ(inst, NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, dynamic_abi_storage_alias_with_persistent_state_fails_closed) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, test_ctx_execution_device(ctx));
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, x);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(out);

  /* Rejected packaging must not leave transaction rows dangling when a
   * collection safe point runs inside the build. */
  PolyTensor *retired = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(retired);
  float retired_data[] = {1.0f, 2.0f};
  ASSERT_INT_EQ(
      poly_buffer_write(ctx, poly_tensor_uop_physical(retired), retired_data, sizeof(retired_data)),
      0
  );
  poly_tensor_release(retired);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = x},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  ASSERT_EQ(poly_model_from_bindings(ctx, bindings, 3, entries, 1, NULL, NULL), NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, output_alias_of_dynamic_input_round_trips) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, test_ctx_execution_device(ctx));
  ASSERT_NOT_NULL(x);
  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = x},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 2, entries, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  float value[] = {3.0f, 4.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", value, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int64_t n = 0;
  float *out = poly_model_buf_data_named(inst, "output", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(n, 2);
  ASSERT_FLOAT_EQ(out[0], 3.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 4.0f, 0.0f);

  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  ASSERT_NOT_NULL(ir);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_INT_EQ(poly_model_forward(restored, io, 1), 0);
  out = poly_model_buf_data_named(restored, "output", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 3.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 4.0f, 0.0f);

  poly_model_free(restored);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, named_partial_view_state_fails_closed) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {4};
  int64_t x_shape[] = {2};
  int64_t bounds[][2] = {{1, 3}};
  PolyDevice device = test_ctx_execution_device(ctx);
  PolyTensor *base = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *view = poly_tensor_shrink(ctx, base, bounds, 1);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, x_shape, 1, device);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, view);
  ASSERT_NOT_NULL(base);
  ASSERT_NOT_NULL(view);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "base", .role = POLY_ROLE_PARAM, .tensor = base},
      {.name = "view", .role = POLY_ROLE_PARAM, .tensor = view},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyDiagnostic error = {0};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 4, entries, 1, NULL, &error);
  ASSERT_EQ(inst, NULL);
  ASSERT_TRUE(strstr(error.message, "unsupported named view state") != NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, input_dependent_named_state_effect_fails_closed) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {1};
  PolyDevice device = test_ctx_execution_device(ctx);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, w, x);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(sum);
  ASSERT_PTR_EQ(poly_tensor_assign(ctx, w, sum), w);
  ASSERT_TRUE(model_count_root_op(ctx, poly_tensor_uop_logical(w), POLY_OP_AFTER) > 0);
  ASSERT_TRUE(model_count_root_op(ctx, poly_tensor_uop_logical(w), POLY_OP_STORE) > 0);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = w},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyDiagnostic error = {0};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entries, 1, NULL, &error);
  ASSERT_EQ(inst, NULL);
  ASSERT_TRUE(strstr(error.message, "depends on an input or target") != NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, assigned_realized_input_exports_as_current_resource) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyDevice device = test_ctx_execution_device(ctx);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *value = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(value);
  ASSERT_PTR_EQ(poly_tensor_assign(ctx, x, value), x);
  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, &x, 1, &realized), 0);
  ASSERT_PTR_EQ(realized, x);
  ASSERT_TRUE(poly_uop_has_buffer_identity(poly_tensor_uop_physical(x)));
  ASSERT_TRUE(poly_uop_has_buffer_identity(poly_tensor_uop_logical(x)));
  ASSERT_INT_EQ(poly_tensor_logical_state(x), POLY_LOGICAL_RETIRED);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, x);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyDiagnostic error = {0};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 2, entries, 1, NULL, &error);
  ASSERT_NOT_NULL(inst);

  float runtime_x[] = {6.0f, 7.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", runtime_x, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int64_t n = 0;
  float *result = poly_model_buf_data_named(inst, "output", &n);
  ASSERT_NOT_NULL(result);
  ASSERT_INT_EQ((int)n, 2);
  ASSERT_FLOAT_EQ(result[0], 12.0f, 1e-6f);
  ASSERT_FLOAT_EQ(result[1], 14.0f, 1e-6f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, captured_random_draw_only_requires_named_stream_state) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyDevice device = test_ctx_execution_device(ctx);
  int64_t shape[] = {4};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensorCapture *capture = poly_tensor_capture_begin_seeded(ctx, 42);
  ASSERT_NOT_NULL(capture);
  PolyTensor *random = poly_tensor_rand(ctx, shape, 1, POLY_FLOAT32, device, 1);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, random);
  ASSERT_NOT_NULL(out);
  PolyTensor *state[2], *wrapped;
  ASSERT_EQ(poly_tensor_capture_rng(capture, 0, &state[0], &state[1]), device);
  ASSERT_INT_EQ(poly_tensor_capture_wrap(capture, state, (int[]){1, 1}, 2, &out, 1, &wrapped), 0);
  poly_tensor_capture_end(capture);
  PolyBindingSpec bindings[] = {
      {"x", POLY_ROLE_INPUT, x, 0},
      {"seed", POLY_ROLE_AUX, state[0], 0},
      {"counter", POLY_ROLE_AUX, state[1], 0},
      {"out", POLY_ROLE_OUTPUT, wrapped, 0}};
  const char *inputs[] = {"x"}, *outputs[] = {"out"};
  PolyEntrypointSpec ep = {
      .name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1};
  PolyDiagnostic error = {0};
  PolyModel *model = poly_model_from_bindings(ctx, bindings, 4, &ep, 1, NULL, &error);
  if (!model) fprintf(stderr, "%s\n", error.message);
  ASSERT_NOT_NULL(model);
  float values[4] = {0};
  PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", values, POLY_FLOAT32);
  for (uint32_t i = 1; i <= 2; i++) {
    uint32_t count[2];
    ASSERT_INT_EQ(poly_model_call(model, "forward", &io, 1), 0);
    ASSERT_INT_EQ(poly_model_read_buf(model, 2, count, sizeof(count)), 0);
    ASSERT_INT_EQ(count[0], 4 * i);
    ASSERT_INT_EQ(count[1], 0);
  }
  poly_model_free(model);
  poly_tensor_release(wrapped);
  poly_tensor_release(out);
  poly_tensor_release(random);
  poly_tensor_release(state[0]);
  poly_tensor_release(state[1]);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, stochastic_output_effect_requires_named_rng_state) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyDevice device = test_ctx_execution_device(ctx);
  poly_tensor_manual_seed(ctx, 123);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *random =
      poly_tensor_rand_by_id(ctx, shape, 1, poly_dtype_id_by_name("float32"), device, 1);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, random);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(random);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyDiagnostic error = {0};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 2, entries, 1, NULL, &error);
  ASSERT_EQ(inst, NULL);
  ASSERT_TRUE(strstr(error.message, "unbound storage") != NULL);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, import_rejects_duplicate_abi_storage_alias) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *input = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *sink = poly_uop_sink1(
      ctx, poly_uop_store_val(ctx, output, poly_uop_alu2(ctx, POLY_OP_ADD, input, input))
  );
  ASSERT_NOT_NULL(input);
  ASSERT_NOT_NULL(output);
  ASSERT_NOT_NULL(sink);
  PolyIrBufEntry bufs[] = {
      {.name = "a", .role = POLY_IR_ROLE_INPUT, .buffer = input, .shape = {2}, .ndim = 1},
      {.name = "b", .role = POLY_IR_ROLE_INPUT, .buffer = input, .shape = {2}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {2}, .ndim = 1},
  };
  const char *inputs[] = {"a", "b"};
  const char *outputs[] = {"output"};
  PolyIrEntrypoint entry = {
      .name = "forward",
      .sink = sink,
      .inputs = inputs,
      .n_inputs = 2,
      .outputs = outputs,
      .n_outputs = 1,
  };
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = &entry,
      .n_entrypoints = 1,
  };
  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, NULL, 0, NULL), NULL);

  free(ir);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, import_rejects_dynamic_abi_alias_with_persistent_state) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *shared = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, shared));
  ASSERT_NOT_NULL(shared);
  ASSERT_NOT_NULL(output);
  ASSERT_NOT_NULL(sink);
  PolyIrBufEntry bufs[] = {
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = shared, .shape = {2}, .ndim = 1},
      {.name = "w", .role = POLY_IR_ROLE_PARAM, .buffer = shared, .shape = {2}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {2}, .ndim = 1},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyIrEntrypoint entry = {
      .name = "forward",
      .sink = sink,
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  };
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = &entry,
      .n_entrypoints = 1,
  };
  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, NULL, 0, NULL), NULL);

  free(ir);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, import_rejects_named_partial_view_state) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *base = poly_uop_buffer_f32(ctx, 4);
  int64_t bounds[][2] = {{1, 3}};
  PolyUOp *view = poly_uop_shrink(ctx, base, bounds, 1);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, view));
  ASSERT_NOT_NULL(base);
  ASSERT_NOT_NULL(view);
  ASSERT_NOT_NULL(output);
  ASSERT_NOT_NULL(sink);
  PolyIrBufEntry bufs[] = {
      {.name = "base", .role = POLY_IR_ROLE_PARAM, .buffer = base, .shape = {4}, .ndim = 1},
      {.name = "view", .role = POLY_IR_ROLE_PARAM, .buffer = view, .shape = {2}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {2}, .ndim = 1},
  };
  const char *outputs[] = {"output"};
  PolyIrEntrypoint entry = {
      .name = "forward",
      .sink = sink,
      .outputs = outputs,
      .n_outputs = 1,
  };
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = &entry,
      .n_entrypoints = 1,
  };
  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, NULL, 0, NULL), NULL);

  free(ir);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, checkpoint_import_rejects_input_dependent_named_state_effect) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *input = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *state = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *updated = poly_uop_after(
      ctx, state, poly_uop_store_val(ctx, state, poly_uop_alu2(ctx, POLY_OP_ADD, state, input))
  );
  PolyUOp *output = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, updated));
  ASSERT_NOT_NULL(input);
  ASSERT_NOT_NULL(state);
  ASSERT_NOT_NULL(updated);
  ASSERT_NOT_NULL(output);
  ASSERT_NOT_NULL(sink);
  PolyIrBufEntry bufs[] = {
      {.name = "x", .role = POLY_IR_ROLE_INPUT, .buffer = input, .shape = {1}, .ndim = 1},
      {.name = "w", .role = POLY_IR_ROLE_PARAM, .buffer = updated, .shape = {1}, .ndim = 1},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {1}, .ndim = 1},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyIrEntrypoint entry = {
      .name = "forward",
      .sink = sink,
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  };
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = &entry,
      .n_entrypoints = 1,
  };
  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);
  float weight[] = {7.0f};
  int64_t shape[] = {1};
  PolySafetensorEntry weight_entry = {
      .name = "w",
      .data = weight,
      .shape = shape,
      .ndim = 1,
      .dtype = POLY_ST_F32,
  };
  int checkpoint_len = 0;
  uint8_t *checkpoint = poly_safetensors_encode(&weight_entry, 1, NULL, &checkpoint_len);
  ASSERT_NOT_NULL(checkpoint);
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, checkpoint, checkpoint_len, NULL), NULL);

  free(checkpoint);
  free(ir);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, multi_entrypoint_shared_state_round_trips_across_policy_replacement) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyDevice initial = test_ctx_execution_device(ctx);
  PolyDevice replacement = initial == POLY_DEVICE_INTERP ? POLY_DEVICE_CPU : POLY_DEVICE_INTERP;
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, initial);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, initial);
  PolyTensor *shared = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  PolyTensor *plus = poly_tensor_alu2(ctx, POLY_OP_ADD, shared, x);
  PolyTensor *minus = poly_tensor_alu2(ctx, POLY_OP_SUB, shared, x);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(shared);
  ASSERT_NOT_NULL(plus);
  ASSERT_NOT_NULL(minus);
  float weights_data[] = {2.0f, 3.0f};
  ASSERT_INT_EQ(
      poly_buffer_write(ctx, poly_tensor_uop_physical(w), weights_data, sizeof(weights_data)), 0
  );

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "plus", .role = POLY_ROLE_OUTPUT, .tensor = plus},
      {.name = "minus", .role = POLY_ROLE_OUTPUT, .tensor = minus},
  };
  const char *inputs[] = {"x"};
  const char *plus_outputs[] = {"plus"};
  const char *minus_outputs[] = {"minus"};
  PolyEntrypointSpec entries[] = {
      {
          .name = "plus_ep",
          .inputs = inputs,
          .n_inputs = 1,
          .outputs = plus_outputs,
          .n_outputs = 1,
      },
      {
          .name = "minus_ep",
          .inputs = inputs,
          .n_inputs = 1,
          .outputs = minus_outputs,
          .n_outputs = 1,
      },
  };
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 4, entries, 2, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_entrypoint_count(inst), 2);
  ASSERT_STR_EQ(poly_model_entrypoint_name(inst, 0), "plus_ep");
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(inst, "plus_ep"), 1);
  ASSERT_STR_EQ(poly_model_entrypoint_input_name(inst, "plus_ep", 0), "x");
  ASSERT_INT_EQ(poly_model_entrypoint_output_count(inst, "plus_ep"), 1);
  ASSERT_STR_EQ(poly_model_entrypoint_output_name(inst, "plus_ep", 0), "plus");
  ASSERT_INT_EQ(poly_model_entrypoint_output_count(inst, "minus_ep"), 1);
  ASSERT_STR_EQ(poly_model_entrypoint_output_name(inst, "minus_ep", 0), "minus");
  ASSERT_EQ(poly_model_entrypoint_output_count(inst, "missing"), -1);

  int ir_before_len = 0;
  uint8_t *ir_before = poly_model_export_ir(inst, &ir_before_len);
  ASSERT_NOT_NULL(ir_before);
  float input_data[] = {4.0f, 5.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", input_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_call(inst, "plus_ep", io, 1), 0);
  int64_t n = 0;
  float *out = poly_model_buf_data_named(inst, "plus", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ(n, 2);
  ASSERT_FLOAT_EQ(out[0], 12.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 20.0f, 0.0f);
  ASSERT_INT_EQ(poly_model_call(inst, "minus_ep", io, 1), 0);
  out = poly_model_buf_data_named(inst, "minus", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 4.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 10.0f, 0.0f);

  ASSERT_INT_EQ(poly_model_set_device(inst, replacement), 0);
  ASSERT_INT_EQ(poly_model_call(inst, "plus_ep", io, 1), 0);
  out = poly_model_buf_data_named(inst, "plus", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 12.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 20.0f, 0.0f);
  ASSERT_INT_EQ(poly_model_call(inst, "minus_ep", io, 1), 0);
  out = poly_model_buf_data_named(inst, "minus", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 4.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 10.0f, 0.0f);

  int ir_after_len = 0;
  uint8_t *ir_after = poly_model_export_ir(inst, &ir_after_len);
  ASSERT_NOT_NULL(ir_after);
  ASSERT_INT_EQ(ir_after_len, ir_before_len);
  ASSERT_TRUE(memcmp(ir_before, ir_after, (size_t)ir_before_len) == 0);
  int weights_len = 0;
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(weights);
  PolyModel *restored = poly_model_from_ir(ir_after, ir_after_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_INT_EQ(poly_model_call(restored, "plus_ep", io, 1), 0);
  out = poly_model_buf_data_named(restored, "plus", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 12.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 20.0f, 0.0f);
  ASSERT_INT_EQ(poly_model_call(restored, "minus_ep", io, 1), 0);
  out = poly_model_buf_data_named(restored, "minus", &n);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 4.0f, 0.0f);
  ASSERT_FLOAT_EQ(out[1], 10.0f, 0.0f);

  poly_model_free(restored);
  free(weights);
  free(ir_after);
  free(ir_before);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, float16_state_exports_and_imports_exact_storage_bytes) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  int64_t shape[] = {2};
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT16, shape, 1);
  ASSERT_NOT_NULL(w);
  ASSERT_INT_EQ(poly_model_output(inst, "output", w), POLY_STATUS_OK);
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(poly_model_entrypoint(inst, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  int64_t numel = 0;
  uint16_t *raw = poly_model_param_data_raw(inst, 0, &numel);
  ASSERT_NOT_NULL(raw);
  ASSERT_INT_EQ(numel, 2);
  ASSERT_EQ(poly_model_param_data(inst, 0, NULL), NULL);
  ASSERT_INT_EQ(poly_model_param_dtype_id(inst, 0), poly_dtype_id_by_name("float16"));
  ASSERT_INT_EQ(poly_model_param_nbytes(inst, 0), sizeof(uint16_t) * 2);
  raw[0] = 0x3e00; /* 1.5 */
  raw[1] = 0xc000; /* -2.0 */

  int weights_len = 0;
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(weights);
  int n_views = 0;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(weights, weights_len, &n_views, NULL);
  ASSERT_NOT_NULL(views);
  ASSERT_INT_EQ(n_views, 1);
  ASSERT_STR_EQ(views[0].name, "w");
  ASSERT_INT_EQ(views[0].dtype, POLY_ST_F16);
  ASSERT_INT_EQ(views[0].numel, 2);
  ASSERT_TRUE(memcmp(views[0].raw_data, raw, sizeof(uint16_t) * 2) == 0);
  free(views[0].name);
  free(views);

  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  ASSERT_NOT_NULL(ir);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  uint16_t *restored_raw = poly_model_param_data_raw(restored, 0, &numel);
  ASSERT_NOT_NULL(restored_raw);
  ASSERT_INT_EQ(numel, 2);
  ASSERT_TRUE(memcmp(restored_raw, raw, sizeof(uint16_t) * 2) == 0);
  ASSERT_INT_EQ(poly_model_param_nbytes(restored, 0), sizeof(uint16_t) * 2);

  poly_model_free(restored);
  free(ir);
  free(weights);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, supported_scalar_state_dtypes_round_trip_exact_storage_bytes) {
  const char *dtype_names[] = {
      "float32", "float16", "bfloat16", "float64", "int64",  "int32",  "int16",
      "int8",    "uint8",   "bool",     "uint16",  "uint32", "uint64",
  };
  for (size_t dtype_index = 0; dtype_index < sizeof(dtype_names) / sizeof(dtype_names[0]);
       dtype_index++) {
    PolyCtx *ctx = poly_ctx_new();
    ASSERT_NOT_NULL(ctx);
    PolyDType dtype;
    int dtype_id = poly_dtype_id_by_name(dtype_names[dtype_index]);
    ASSERT_TRUE(poly_dtype_by_id(dtype_id, &dtype));
    int itemsize = poly_dtype_itemsize(dtype);
    ASSERT_TRUE(itemsize > 0 && itemsize <= 8);

    PolyModel *inst = poly_model_new(ctx, NULL);
    ASSERT_NOT_NULL(inst);
    int64_t shape[] = {2};
    PolyTensor *w = poly_model_param(inst, "w", dtype, shape, 1);
    ASSERT_NOT_NULL(w);
    ASSERT_INT_EQ(poly_model_output(inst, "output", w), POLY_STATUS_OK);
    const char *outputs[] = {"output"};
    ASSERT_INT_EQ(
        poly_model_entrypoint(inst, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK
    );
    ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

    size_t nbytes = (size_t)itemsize * 2;
    uint8_t expected[16] = {0};
    for (size_t i = 0; i < nbytes; i++)
      expected[i] = (uint8_t)(17 + i * 29 + dtype_index);
    if (strcmp(dtype_names[dtype_index], "bool") == 0) {
      expected[0] = 0;
      expected[1] = 1;
    }
    void *raw = poly_model_param_data_raw(inst, 0, NULL);
    ASSERT_NOT_NULL(raw);
    ASSERT_INT_EQ(poly_model_param_nbytes(inst, 0), nbytes);
    memcpy(raw, expected, nbytes);

    int ir_len = 0, weights_len = 0;
    uint8_t *ir = poly_model_export_ir(inst, &ir_len);
    uint8_t *weights = poly_model_export_weights(inst, &weights_len);
    ASSERT_NOT_NULL(ir);
    ASSERT_NOT_NULL(weights);
    PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
    ASSERT_NOT_NULL(restored);
    ASSERT_INT_EQ(poly_model_param_dtype_id(restored, 0), dtype_id);
    ASSERT_INT_EQ(poly_model_param_nbytes(restored, 0), nbytes);
    ASSERT_TRUE(memcmp(poly_model_param_data_raw(restored, 0, NULL), expected, nbytes) == 0);

    poly_model_free(restored);
    free(weights);
    free(ir);
    poly_model_free(inst);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(model, checkpoint_validation_is_shape_exact_and_transactional) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  int64_t shape[] = {1};
  PolyTensor *a = poly_model_param(inst, "a", POLY_FLOAT32, shape, 1);
  PolyTensor *b = poly_model_param(inst, "b", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, a, b);
  ASSERT_NOT_NULL(sum);
  ASSERT_INT_EQ(poly_model_output(inst, "output", sum), POLY_STATUS_OK);
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(poly_model_entrypoint(inst, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  int64_t numel = 0;
  float *a_data = poly_model_param_data(inst, 0, &numel);
  float *b_data = poly_model_param_data(inst, 1, &numel);
  ASSERT_NOT_NULL(a_data);
  ASSERT_NOT_NULL(b_data);
  a_data[0] = 1.0f;
  b_data[0] = 2.0f;

  float replacement_a[] = {9.0f};
  float invalid_b[] = {7.0f, 8.0f};
  int64_t bad_shape[] = {2};
  PolySafetensorEntry rows[] = {
      {.name = "a", .data = replacement_a, .shape = shape, .ndim = 1, .dtype = POLY_ST_F32},
      {.name = "b", .data = invalid_b, .shape = bad_shape, .ndim = 1, .dtype = POLY_ST_F32},
  };
  int checkpoint_len = 0;
  uint8_t *checkpoint = poly_safetensors_encode(rows, 2, NULL, &checkpoint_len);
  ASSERT_NOT_NULL(checkpoint);
  ASSERT_INT_EQ(poly_model_import_weights(inst, checkpoint, checkpoint_len), -1);
  ASSERT_TRUE(strstr(test_model_diagnostic(inst).message, "'b'"));
  ASSERT_TRUE(strstr(test_model_diagnostic(inst).message, "dtype or shape"));
  ASSERT_FLOAT_EQ(poly_model_param_data(inst, 0, NULL)[0], 1.0f, 0.0f);
  ASSERT_FLOAT_EQ(poly_model_param_data(inst, 1, NULL)[0], 2.0f, 0.0f);

  free(checkpoint);
  rows[1].shape = shape;
  rows[1].name = "misspelled_b";
  checkpoint = poly_safetensors_encode(rows, 2, NULL, &checkpoint_len);
  int unknown_rc = poly_model_import_weights(inst, checkpoint, checkpoint_len);
  ASSERT_TRUE(
      strstr(test_model_diagnostic(inst).message, "unknown checkpoint tensor 'misspelled_b'")
  );
  free(checkpoint);
  checkpoint = poly_safetensors_encode(rows, 1, NULL, &checkpoint_len);
  int missing_rc = poly_model_import_weights(inst, checkpoint, checkpoint_len);
  ASSERT_TRUE(strstr(test_model_diagnostic(inst).message, "missing required tensor 'b'"));
  free(checkpoint);
  bool unchanged = poly_model_param_data(inst, 0, NULL)[0] == 1.0f &&
                   poly_model_param_data(inst, 1, NULL)[0] == 2.0f;
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(unknown_rc < 0 && missing_rc < 0 && unchanged);
  PASS();
}

TEST(model, alias_checkpoint_payloads_follow_deterministic_name_order) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {1};
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(w);
  float initial[] = {1.0f};
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(w), initial, sizeof(initial)), 0);
  PolyBindingSpec bindings[] = {
      {.name = "a", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "b", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = w},
  };
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .outputs = outputs, .n_outputs = 1},
  };
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_param_count(inst), 2);
  ASSERT_PTR_EQ(poly_model_param_data_raw(inst, 0, NULL), poly_model_param_data_raw(inst, 1, NULL));

  float first[] = {3.0f};
  float second[] = {9.0f};
  PolySafetensorEntry rows[] = {
      {.name = "b", .data = second, .shape = shape, .ndim = 1, .dtype = POLY_ST_F32},
      {.name = "a", .data = first, .shape = shape, .ndim = 1, .dtype = POLY_ST_F32},
  };
  int checkpoint_len = 0;
  uint8_t *checkpoint = poly_safetensors_encode(rows, 2, NULL, &checkpoint_len);
  ASSERT_NOT_NULL(checkpoint);
  ASSERT_INT_EQ(poly_model_import_weights(inst, checkpoint, checkpoint_len), 0);
  ASSERT_FLOAT_EQ(poly_model_param_data(inst, 0, NULL)[0], 9.0f, 0.0f);
  ASSERT_FLOAT_EQ(poly_model_param_data(inst, 1, NULL)[0], 9.0f, 0.0f);

  free(checkpoint);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, fresh_import_rejects_special_before_scheduling) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *bound = poly_uop_const_int(ctx, 4);
  PolyUOp *special = poly_uop1(ctx, POLY_OP_SPECIAL, POLY_WEAKINT, bound, poly_arg_str("gidx0"));
  PolyUOp *value = poly_uop_cast(ctx, special, POLY_FLOAT32);
  PolyUOp *output = poly_uop_buffer_f32(ctx, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, value));
  ASSERT_NOT_NULL(value);
  ASSERT_NOT_NULL(sink);
  PolyIrBufEntry bufs[] = {
      {.name = "w",
       .role = POLY_IR_ROLE_PARAM,
       .buffer = value,
       .ndim = 0,
       .trainable = true,
       .trainable_set = true},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {1}, .ndim = 1},
  };
  PolyIrEntrypoint ep = {.name = "forward", .sink = sink};
  PolyIrSpec spec = {.ctx = ctx, .bufs = bufs, .n_bufs = 2, .entrypoints = &ep, .n_entrypoints = 1};
  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, NULL, 0, NULL), NULL);

  free(ir);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, failed_from_bindings_does_not_snapshot_lazy_state) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  float init[] = {2.0f, 3.0f};
  PolyTensor *host_w = poly_tensor_from_host(ctx, init, sizeof(init), POLY_FLOAT32, shape, 1);
  PolyTensor *w = poly_tensor_to_device(ctx, host_w, POLY_DEVICE_CPU);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *unbound = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(unbound);
  PolyTensor *mul = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, mul, unbound);
  ASSERT_NOT_NULL(out);
  PolyUOp *logical_before = poly_tensor_uop_logical(w);
  PolyUOp *physical_before = poly_tensor_uop_physical(w);
  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1},
  };
  int tensors_before = ctx->n_tensors;
  size_t writes_before = ctx->buffer_write_count;
  uint64_t memory_before = ctx->mem_used;
  PolyTensorProvenance w_provenance_before = w->provenance;
  ASSERT_EQ(poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, NULL), NULL);
  ASSERT_INT_EQ(ctx->n_tensors, tensors_before);
  ASSERT_INT_EQ(ctx->buffer_write_count, writes_before);
  ASSERT_INT_EQ(ctx->mem_used, memory_before);
  ASSERT_PTR_EQ(poly_tensor_uop_logical(w), logical_before);
  ASSERT_PTR_EQ(poly_tensor_uop_physical(w), physical_before);
  ASSERT_EQ(w->provenance, w_provenance_before);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, rejected_from_bindings_preserves_realized_named_state) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS), 0);
  int64_t shape[] = {2};
  float init[] = {1.0f, 2.0f};
  float bias[] = {3.0f, 3.0f};
  PolyTensor *host_x = poly_tensor_from_host(ctx, init, sizeof(init), POLY_FLOAT32, shape, 1);
  PolyTensor *x = poly_tensor_to_device(ctx, host_x, POLY_DEVICE_CPU);
  PolyTensor *host_b = poly_tensor_from_host(ctx, bias, sizeof(bias), POLY_FLOAT32, shape, 1);
  PolyTensor *three = poly_tensor_to_device(ctx, host_b, POLY_DEVICE_CPU);
  PolyTensor *w = poly_tensor_alu2(ctx, POLY_OP_ADD, x, three);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  PolyTensor *realize_list[] = {x, w}, *realized[2] = {0};
  ASSERT_INT_EQ(poly_realize_tensors(ctx, realize_list, 2, realized), 0);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1},
  };
  /* Repeated rejection before snapshotting must not remove w's live residency. */
  for (int attempt = 0; attempt < 2; attempt++) {
    ASSERT_EQ(poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, NULL), NULL);
    float got[2] = {0};
    ASSERT_INT_EQ(poly_buffer_read(ctx, poly_uop_base(w->uop_physical), got, sizeof(got)), 0);
    ASSERT_FLOAT_EQ(got[0], 4.0f, 1e-6f);
    ASSERT_FLOAT_EQ(got[1], 5.0f, 1e-6f);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, later_build_failure_unwinds_named_value_snapshot_and_residency) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {1};
  float av[] = {2.0f};
  float bv[] = {3.0f};
  PolyTensor *a_source = poly_tensor_from_host(ctx, av, sizeof(av), POLY_FLOAT32, shape, 1);
  PolyTensor *b_source = poly_tensor_from_host(ctx, bv, sizeof(bv), POLY_FLOAT32, shape, 1);
  PolyTensor *a = poly_tensor_to_device(ctx, a_source, POLY_DEVICE_CPU);
  PolyTensor *b = poly_tensor_to_device(ctx, b_source, POLY_DEVICE_CPU);
  PolyTensor *good = poly_tensor_alu2(ctx, POLY_OP_ADD, a, b);
  ASSERT_NOT_NULL(a_source);
  ASSERT_NOT_NULL(b_source);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  ASSERT_NOT_NULL(good);

  /* The computed parameter above is snapshotted first.  This internal-only
   * output fixture keeps a valid movement shape but assigns the root VOID
   * dtype, so packing rejects it after initializing the parameter candidate. */
  PolyUOp *bad_value = poly_uop_full(ctx, shape, 1, 1.0);
  PolyUOp *bad_reshape = poly_uop_reshape(ctx, bad_value, shape, 1);
  ASSERT_NOT_NULL(bad_reshape);
  PolyUOp *bad_root = poly_uop(
      ctx, bad_reshape->op, POLY_VOID, bad_reshape->src, bad_reshape->n_src, bad_reshape->arg
  );
  PolyTensor *bad_output =
      poly_tensor_create_with_roots(ctx, bad_root, bad_root, POLY_TENSOR_VALUE, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(bad_output);

  PolyBindingSpec bindings[] = {
      {.name = "good", .role = POLY_ROLE_PARAM, .tensor = good},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = bad_output},
  };
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .outputs = outputs, .n_outputs = 1},
  };
  int tensors_before = ctx->n_tensors;
  uint64_t memory_before = ctx->mem_used;
  PolyCtxStats stats_before = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats_before), 0);
  ASSERT_INT_EQ(poly_tensor_uop_physical(a)->op, POLY_OP_COPY);
  ASSERT_INT_EQ(poly_tensor_uop_physical(b)->op, POLY_OP_COPY);
  PolyUOp *a_storage = (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(a)->src[0]);
  PolyUOp *b_storage = (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(b)->src[0]);
  ASSERT_NOT_NULL(a_storage);
  ASSERT_NOT_NULL(b_storage);
  PolyBuffer *a_head_before = poly_buffer_get(ctx, a_storage);
  PolyBuffer *b_head_before = poly_buffer_get(ctx, b_storage);
  ASSERT_NOT_NULL(a_head_before);
  ASSERT_NOT_NULL(b_head_before);
  PolyBuffer a_residency_before = *a_head_before;
  PolyBuffer b_residency_before = *b_head_before;
  PolyDiagnostic error = {0};
  PolyModel *failed = poly_model_from_bindings(ctx, bindings, 2, entrypoints, 1, NULL, &error);
  if (failed) poly_model_free(failed);
  ASSERT_EQ(failed, NULL);
  ASSERT_TRUE(!strcmp(error.code, "MODEL_LOAD_FAILED"));
  ASSERT_TRUE(!strcmp(error.phase, "model.construct"));
  ASSERT_TRUE(!strcmp(error.operation, "poly_model_from_bindings"));
  ASSERT_TRUE(strstr(error.message, "failed to construct Model") != NULL);
  ASSERT_TRUE(strstr(error.details, "failed to pack runtime model") != NULL);
  ASSERT_INT_EQ(ctx->n_tensors, tensors_before);
  ASSERT_INT_EQ(ctx->mem_used, memory_before);
  /* Candidate initialization can write to a device before rollback. Counters
   * record actual work; the rollback contract concerns caller state/ownership. */
  PolyCtxStats stats_after = {0};
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats_after), 0);
  ASSERT_INT_EQ(stats_after.buffer_entries, stats_before.buffer_entries);
  ASSERT_PTR_EQ(poly_buffer_get(ctx, a_storage), a_head_before);
  ASSERT_PTR_EQ(poly_buffer_get(ctx, b_storage), b_head_before);
  ASSERT_PTR_EQ(a_head_before->ptr, a_residency_before.ptr);
  ASSERT_PTR_EQ(b_head_before->ptr, b_residency_before.ptr);
  ASSERT_PTR_EQ(a_head_before->src, a_residency_before.src);
  ASSERT_PTR_EQ(b_head_before->src, b_residency_before.src);
  ASSERT_INT_EQ(a_head_before->device, a_residency_before.device);
  ASSERT_INT_EQ(b_head_before->device, b_residency_before.device);
  ASSERT_EQ(a_head_before->valid, a_residency_before.valid);
  ASSERT_EQ(b_head_before->valid, b_residency_before.valid);

  /* The failure remains repeatable and does not grow the long-lived caller
   * context on each packaging attempt. */
  memset(&error, 0, sizeof(error));
  failed = poly_model_from_bindings(ctx, bindings, 2, entrypoints, 1, NULL, &error);
  if (failed) poly_model_free(failed);
  ASSERT_EQ(failed, NULL);
  ASSERT_INT_EQ(ctx->n_tensors, tensors_before);
  ASSERT_INT_EQ(ctx->mem_used, memory_before);
  ASSERT_INT_EQ(poly_ctx_stats(ctx, &stats_after), 0);
  ASSERT_INT_EQ(stats_after.buffer_entries, stats_before.buffer_entries);
  ASSERT_PTR_EQ(poly_buffer_get(ctx, a_storage), a_head_before);
  ASSERT_PTR_EQ(poly_buffer_get(ctx, b_storage), b_head_before);
  ASSERT_PTR_EQ(a_head_before->ptr, a_residency_before.ptr);
  ASSERT_PTR_EQ(b_head_before->ptr, b_residency_before.ptr);
  ASSERT_PTR_EQ(a_head_before->src, a_residency_before.src);
  ASSERT_PTR_EQ(b_head_before->src, b_residency_before.src);
  ASSERT_INT_EQ(a_head_before->device, a_residency_before.device);
  ASSERT_INT_EQ(b_head_before->device, b_residency_before.device);
  ASSERT_EQ(a_head_before->valid, a_residency_before.valid);
  ASSERT_EQ(b_head_before->valid, b_residency_before.valid);

  ASSERT_INT_EQ(memcmp(a_head_before->ptr, av, sizeof(av)), 0);
  ASSERT_INT_EQ(memcmp(b_head_before->ptr, bv, sizeof(bv)), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, named_value_aliases_share_one_runtime_storage) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyDevice device = test_ctx_execution_device(ctx);
  PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  float av[] = {1.0f, 2.0f};
  float bv[] = {3.0f, 4.0f};
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(a), av, sizeof(av)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(b), bv, sizeof(bv)), 0);
  PolyTensor *state = poly_tensor_alu2(ctx, POLY_OP_ADD, a, b);
  ASSERT_NOT_NULL(state);

  PolyBindingSpec bindings[] = {
      {.name = "encoder.weight", .role = POLY_ROLE_PARAM, .tensor = state},
      {.name = "lm_head.weight", .role = POLY_ROLE_PARAM, .tensor = state},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = state},
  };
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .outputs = outputs, .n_outputs = 1},
  };
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  int64_t n0 = 0, n1 = 0;
  float *p0 = poly_model_buf_data_named(inst, "encoder.weight", &n0);
  float *p1 = poly_model_buf_data_named(inst, "lm_head.weight", &n1);
  ASSERT_NOT_NULL(p0);
  ASSERT_NOT_NULL(p1);
  ASSERT_PTR_EQ(p0, p1);
  ASSERT_INT_EQ((int)n0, 2);
  ASSERT_INT_EQ((int)n1, 2);
  ASSERT_FLOAT_EQ(p0[0], 4.0f, 1e-6f);
  ASSERT_FLOAT_EQ(p0[1], 6.0f, 1e-6f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, imported_alias_extent_must_match_exact_named_value) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t value_shape[] = {2};
  PolyUOp *value = poly_uop_add(
      ctx, poly_uop_full(ctx, value_shape, 1, 3.0), poly_uop_full(ctx, value_shape, 1, 1.0)
  );
  PolyUOp *output = poly_uop_buffer_f32(ctx, 2);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, output, value));
  ASSERT_NOT_NULL(value);
  ASSERT_NOT_NULL(output);
  ASSERT_NOT_NULL(sink);

  PolyIrBufEntry bufs[] = {
      {.name = "a",
       .role = POLY_IR_ROLE_PARAM,
       .buffer = value,
       .shape = {2},
       .ndim = 1,
       .trainable = true,
       .trainable_set = true},
      {.name = "b",
       .role = POLY_IR_ROLE_PARAM,
       .buffer = value,
       .shape = {3},
       .ndim = 1,
       .trainable = true,
       .trainable_set = true},
      {.name = "output", .role = POLY_IR_ROLE_OUTPUT, .buffer = output, .shape = {2}, .ndim = 1},
  };
  PolyIrEntrypoint entrypoint = {.name = "forward", .sink = sink};
  PolyIrSpec spec = {
      .ctx = ctx,
      .bufs = bufs,
      .n_bufs = 3,
      .entrypoints = &entrypoint,
      .n_entrypoints = 1,
  };
  int ir_len = 0;
  uint8_t *ir = poly_ir_export(&spec, &ir_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_TRUE(ir_len > 0);
  ASSERT_EQ(poly_model_from_ir(ir, ir_len, NULL, 0, NULL), NULL);

  free(ir);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, ambiguous_equal_logical_state_occurrences_fail_closed) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};
  PolyDevice device = test_ctx_execution_device(ctx);
  PolyTensor *a = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *b = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  PolyTensor *c = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  ASSERT_NOT_NULL(c);

  PolyUOp *logical =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_tensor_uop_logical(a), poly_tensor_uop_logical(b));
  PolyUOp *physical0 =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_tensor_uop_physical(a), poly_tensor_uop_physical(b));
  PolyUOp *physical1 =
      poly_uop_alu2(ctx, POLY_OP_ADD, poly_tensor_uop_physical(a), poly_tensor_uop_physical(c));
  ASSERT_NOT_NULL(logical);
  ASSERT_NOT_NULL(physical0);
  ASSERT_NOT_NULL(physical1);
  ASSERT_TRUE(physical0 != physical1);
  PolyTensor *state0 =
      poly_tensor_create_with_roots(ctx, logical, physical0, POLY_TENSOR_VALUE, device);
  PolyTensor *state1 =
      poly_tensor_create_with_roots(ctx, logical, physical1, POLY_TENSOR_VALUE, device);
  PolyTensor *output = poly_tensor_alu2(ctx, POLY_OP_ADD, state0, state1);
  ASSERT_NOT_NULL(state0);
  ASSERT_NOT_NULL(state1);
  ASSERT_NOT_NULL(output);

  PolyBindingSpec bindings[] = {
      {.name = "state0", .role = POLY_ROLE_PARAM, .tensor = state0},
      {.name = "state1", .role = POLY_ROLE_PARAM, .tensor = state1},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = output},
  };
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {
      {.name = "forward", .outputs = outputs, .n_outputs = 1},
  };
  PolyDiagnostic error = {0};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, &error);
  ASSERT_EQ(inst, NULL);
  ASSERT_TRUE(strstr(error.message, "ambiguous state occurrence") != NULL);
  ASSERT_PTR_EQ(poly_tensor_uop_logical(state0), logical);
  ASSERT_PTR_EQ(poly_tensor_uop_physical(state0), physical0);
  ASSERT_PTR_EQ(poly_tensor_uop_logical(state1), logical);
  ASSERT_PTR_EQ(poly_tensor_uop_physical(state1), physical1);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_state_aliases_share_storage) {
  PolyCtx *ctx = poly_ctx_new();
  float init[] = {3.0f, 4.0f};
  int64_t shape[] = {2};
  PolyTensor *state = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(state);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(state), init, sizeof(init)), 0);

  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_state(inst, "encoder.weight", state, 0), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_state(inst, "lm_head.weight", state, 0), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_output(inst, "output", state), POLY_STATUS_OK);
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(poly_model_entrypoint(inst, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);

  int64_t n0 = 0, n1 = 0;
  float *a = poly_model_buf_data_named(inst, "encoder.weight", &n0);
  float *b = poly_model_buf_data_named(inst, "lm_head.weight", &n1);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  ASSERT_PTR_EQ(a, b);
  ASSERT_INT_EQ((int)n0, 2);
  ASSERT_INT_EQ((int)n1, 2);
  ASSERT_FLOAT_EQ(a[0], 3.0f, 1e-6f);
  ASSERT_FLOAT_EQ(a[1], 4.0f, 1e-6f);

  /* Pinned tinygrad state traversal emits both names while preserving the
   * shared Tensor object (nn/state.py:87-110).  Polygrad's portable spelling
   * is two interface rows referencing the same serialized logical BUFFER. */
  int ir_len = 0;
  int weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);

  int64_t rn0 = 0, rn1 = 0;
  float *ra = poly_model_buf_data_named(restored, "encoder.weight", &rn0);
  float *rb = poly_model_buf_data_named(restored, "lm_head.weight", &rn1);
  ASSERT_NOT_NULL(ra);
  ASSERT_NOT_NULL(rb);
  ASSERT_PTR_EQ(ra, rb);
  ASSERT_INT_EQ((int)rn0, 2);
  ASSERT_INT_EQ((int)rn1, 2);
  ASSERT_FLOAT_EQ(ra[0], 3.0f, 1e-6f);
  ASSERT_FLOAT_EQ(ra[1], 4.0f, 1e-6f);

  ASSERT_INT_EQ(poly_model_forward(restored, NULL, 0), 0);
  float *restored_output = poly_model_buf_data_named(restored, "output", NULL);
  ASSERT_NOT_NULL(restored_output);
  ASSERT_FLOAT_EQ(restored_output[0], 3.0f, 1e-6f);
  ASSERT_FLOAT_EQ(restored_output[1], 4.0f, 1e-6f);

  poly_model_free(restored);
  free(weights);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, full_reshape_alias_round_trips_as_one_resource) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t flat_shape[] = {4};
  int64_t view_shape[] = {2, 2};
  float init[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyTensor *base = poly_tensor_empty(ctx, POLY_FLOAT32, flat_shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(base);
  ASSERT_INT_EQ(
      poly_buffer_write(
          ctx, (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(base)), init,
          sizeof(init)
      ),
      0
  );
  PolyTensor *view = poly_tensor_reshape(ctx, base, view_shape, 2);
  PolyTensor *view_flat = poly_tensor_reshape(ctx, view, flat_shape, 1);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, base, view_flat);
  ASSERT_NOT_NULL(view);
  ASSERT_NOT_NULL(view_flat);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "base", .role = POLY_ROLE_PARAM, .tensor = base},
      {.name = "view", .role = POLY_ROLE_PARAM, .tensor = view},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {{
      .name = "forward",
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);

  int base_idx = test_find_model_buf(inst, "base");
  int view_idx = test_find_model_buf(inst, "view");
  ASSERT_TRUE(base_idx >= 0);
  ASSERT_TRUE(view_idx >= 0);
  ASSERT_PTR_EQ(
      poly_model_buf_data_named(inst, "base", NULL), poly_model_buf_data_named(inst, "view", NULL)
  );
  int64_t shape_out[8] = {0};
  ASSERT_INT_EQ(poly_model_buf_shape(inst, base_idx, shape_out, 8), 1);
  ASSERT_INT_EQ(shape_out[0], 4);
  ASSERT_INT_EQ(poly_model_buf_shape(inst, view_idx, shape_out, 8), 2);
  ASSERT_INT_EQ(shape_out[0], 2);
  ASSERT_INT_EQ(shape_out[1], 2);

  int ir_len = 0;
  int weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_PTR_EQ(
      poly_model_buf_data_named(restored, "base", NULL),
      poly_model_buf_data_named(restored, "view", NULL)
  );
  base_idx = test_find_model_buf(restored, "base");
  view_idx = test_find_model_buf(restored, "view");
  ASSERT_INT_EQ(poly_model_buf_shape(restored, base_idx, shape_out, 8), 1);
  ASSERT_INT_EQ(shape_out[0], 4);
  ASSERT_INT_EQ(poly_model_buf_shape(restored, view_idx, shape_out, 8), 2);
  ASSERT_INT_EQ(shape_out[0], 2);
  ASSERT_INT_EQ(shape_out[1], 2);
  ASSERT_INT_EQ(poly_model_forward(restored, NULL, 0), 0);
  float *result = poly_model_buf_data_named(restored, "output", NULL);
  ASSERT_NOT_NULL(result);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(result[i], 2.0f * init[i], 1e-6f);

  poly_model_free(restored);
  free(weights);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, readonly_partial_view_round_trips_through_base_resource) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {4};
  int64_t pairs[][2] = {{1, 3}};
  float init[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyTensor *base = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(base);
  ASSERT_INT_EQ(
      poly_buffer_write(
          ctx, (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(base)), init,
          sizeof(init)
      ),
      0
  );
  PolyTensor *partial = poly_tensor_shrink(ctx, base, pairs, 1);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, partial, partial);
  ASSERT_NOT_NULL(partial);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "base", .role = POLY_ROLE_PARAM, .tensor = base},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {{
      .name = "forward",
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 2, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);

  int ir_len = 0;
  int weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_INT_EQ(poly_model_forward(restored, NULL, 0), 0);
  int64_t numel = 0;
  float *result = poly_model_buf_data_named(restored, "output", &numel);
  ASSERT_NOT_NULL(result);
  ASSERT_INT_EQ(numel, 2);
  ASSERT_FLOAT_EQ(result[0], 4.0f, 1e-6f);
  ASSERT_FLOAT_EQ(result[1], 6.0f, 1e-6f);

  poly_model_free(restored);
  free(weights);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_canonical_names_round_trip_through_ir) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {2};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_INT_EQ(poly_model_scope_push(inst, "layers.%d", 0), POLY_STATUS_OK);
  PolyTensor *w = poly_model_param(inst, "weight", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(w);
  ASSERT_INT_EQ(poly_model_scope_pop(inst), POLY_STATUS_OK);

  PolyTensor *logits = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(logits);
  ASSERT_INT_EQ(poly_model_output(inst, "logits", logits), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"logits"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_param_count(inst), 1);
  ASSERT_STR_EQ(poly_model_param_name(inst, 0), "layers.0.weight");

  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_TRUE(ir_len > 0);

  PolyModel *inst2 = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst2);
  ASSERT_INT_EQ(poly_model_param_count(inst2), 1);
  ASSERT_STR_EQ(poly_model_param_name(inst2, 0), "layers.0.weight");

  int found_x = 0, found_logits = 0;
  for (int i = 0; i < poly_model_buf_count(inst2); i++) {
    const char *name = poly_model_buf_name(inst2, i);
    if (name && strcmp(name, "x") == 0) found_x = 1;
    if (name && strcmp(name, "logits") == 0) found_logits = 1;
  }
  ASSERT_TRUE(found_x);
  ASSERT_TRUE(found_logits);

  poly_model_free(inst2);
  free(ir);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, from_binding_arrays_forward_e2e) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  int64_t shape[] = {2};
  float w_init[] = {2.0f, 3.0f};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(w), w_init, sizeof(w_init)), 0);

  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(out);

  const char *binding_names[] = {"x", "w", "output"};
  int binding_roles[] = {POLY_ROLE_INPUT, POLY_ROLE_PARAM, POLY_ROLE_OUTPUT};
  PolyTensor *binding_tensors[] = {x, w, out};
  uint32_t binding_flags[] = {0, 0, 0};

  const char *entry_names[] = {"forward"};
  const char *entry_inputs[] = {"x"};
  int entry_input_counts[] = {1};
  const char *entry_outputs[] = {"output"};
  int entry_output_counts[] = {1};
  const char *entry_objectives[] = {NULL};
  uint32_t entry_flags[] = {0};

  PolyDiagnostic err = {0};
  PolyModel *inst = poly_model_from_binding_arrays(
      ctx, binding_names, binding_roles, binding_tensors, binding_flags, 3, entry_names,
      entry_inputs, entry_input_counts, entry_outputs, entry_output_counts, entry_objectives,
      entry_flags, 1, NULL, &err
  );
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_param_count(inst), 1);
  ASSERT_STR_EQ(poly_model_param_name(inst, 0), "w");

  float x_data[] = {10.0f, 20.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);

  int64_t numel = 0;
  float *y = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(y);
  ASSERT_INT_EQ((int)numel, 2);
  ASSERT_FLOAT_EQ(y[0], 20.0f, 1e-5f);
  ASSERT_FLOAT_EQ(y[1], 60.0f, 1e-5f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, from_bindings_state_snapshot_preserves_internal_alias_only) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {2};
  float initial[] = {2, 3}, zeros[] = {0, 0}, inputs[] = {10, 20};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(w), initial, sizeof(initial)), 0);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w, .flags = POLY_BIND_F_SNAPSHOT},
      {.name = "alias", .role = POLY_ROLE_PARAM, .tensor = w, .flags = POLY_BIND_F_SNAPSHOT},
      {.name = "out", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *entry_inputs[] = {"x"}, *entry_outputs[] = {"out"};
  PolyEntrypointSpec entry = {
      .name = "forward",
      .inputs = entry_inputs,
      .n_inputs = 1,
      .outputs = entry_outputs,
      .n_outputs = 1,
  };
  PolyDiagnostic error = {0};
  bindings[2].flags = 0;
  ASSERT_TRUE(poly_model_from_bindings(ctx, bindings, 4, &entry, 1, NULL, &error) == NULL);
  bindings[2].flags = POLY_BIND_F_SNAPSHOT;
  bindings[0].flags = POLY_BIND_F_SNAPSHOT;
  ASSERT_TRUE(poly_model_from_bindings(ctx, bindings, 4, &entry, 1, NULL, &error) == NULL);
  bindings[0].flags = 0;
  PolyModel *first = poly_model_from_bindings(ctx, bindings, 4, &entry, 1, NULL, &error);
  PolyModel *second = poly_model_from_bindings(ctx, bindings, 4, &entry, 1, NULL, &error);
  ASSERT_NOT_NULL(first);
  ASSERT_NOT_NULL(second);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(w), zeros, sizeof(zeros)), 0);
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", inputs, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(first, io, 1), 0);
  int64_t count = 0;
  float *result = poly_model_buf_data_named(first, "out", &count);
  ASSERT_NOT_NULL(result);
  ASSERT_FLOAT_EQ(result[0], 20, 0);
  ASSERT_FLOAT_EQ(result[1], 60, 0);
  float *state = poly_model_buf_data_named(first, "w", &count);
  ASSERT_NOT_NULL(state);
  ASSERT_EQ(state, poly_model_buf_data_named(first, "alias", &count));
  state[0] = 7;
  ASSERT_FLOAT_EQ(poly_model_buf_data_named(second, "w", &count)[0], 2, 0);
  float author[2];
  ASSERT_INT_EQ(poly_buffer_read(ctx, poly_tensor_uop_physical(w), author, sizeof(author)), 0);
  ASSERT_FLOAT_EQ(author[0], 0, 0);
  poly_model_free(first);
  poly_model_free(second);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, from_bindings_snapshots_lazy_host_parameter) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  int64_t shape[] = {2};
  float w_init[] = {2.0f, 3.0f};
  PolyTensor *host_w = poly_tensor_from_host(ctx, w_init, sizeof(w_init), POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(host_w);
  PolyTensor *w = poly_tensor_to_device(ctx, host_w, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(w);
  ASSERT_FALSE(poly_uop_has_buffer_identity(poly_tensor_uop_physical(w)));

  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(out);

  const char *binding_names[] = {"x", "w", "output"};
  int binding_roles[] = {POLY_ROLE_INPUT, POLY_ROLE_PARAM, POLY_ROLE_OUTPUT};
  PolyTensor *binding_tensors[] = {x, w, out};
  uint32_t binding_flags[] = {0, 0, 0};
  const char *entry_names[] = {"forward"};
  const char *entry_inputs[] = {"x"};
  int entry_input_counts[] = {1};
  const char *entry_outputs[] = {"output"};
  int entry_output_counts[] = {1};
  const char *entry_objectives[] = {NULL};
  uint32_t entry_flags[] = {0};

  PolyDiagnostic err = {0};
  PolyModel *inst = poly_model_from_binding_arrays(
      ctx, binding_names, binding_roles, binding_tensors, binding_flags, 3, entry_names,
      entry_inputs, entry_input_counts, entry_outputs, entry_output_counts, entry_objectives,
      entry_flags, 1, NULL, &err
  );
  ASSERT_NOT_NULL(inst);

  float x_data[] = {10.0f, 20.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int64_t numel = 0;
  float *y = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(y);
  ASSERT_INT_EQ((int)numel, 2);
  ASSERT_FLOAT_EQ(y[0], 20.0f, 1e-5f);
  ASSERT_FLOAT_EQ(y[1], 60.0f, 1e-5f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, from_bindings_snapshots_weak_scalar_as_strong_storage) {
  /* Tinygrad 2026-08-22/a9069c177a9d UOp.new_buffer rejects weak storage,
   * while UOp.empty_like commits an inferred weak value through strong_dtype
   * (uop/ops.py:814-827). Model activation is the equivalent persistent
   * storage boundary for a named scalar initializer. */
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int weakfloat = poly_dtype_id_by_name("weakfloat");
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, NULL, 0, POLY_DEVICE_CPU);
  PolyTensor *w = poly_tensor_const_float_by_id(ctx, 3.0, weakfloat, POLY_DEVICE_CPU);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);
  ASSERT_NOT_NULL(out);

  /* A prior retired Tensor makes the next allocation a collection safe point.
   * The build-time named snapshot must stay owned until Model adopts it. */
  PolyTensor *retired = poly_tensor_empty(ctx, POLY_FLOAT32, NULL, 0, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(retired);
  poly_tensor_release(retired);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_param_dtype_id(inst, 0), poly_dtype_id_by_name("float32"));
  ASSERT_FLOAT_EQ(poly_model_param_data(inst, 0, NULL)[0], 3.0f, 0.0f);

  int ir_len = 0, weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);

  float xv = 2.0f;
  PolyIOBinding io[] = {POLY_IO_BINDING_BYTES("x", &xv, sizeof(xv), POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(restored, io, 1), 0);
  ASSERT_FLOAT_EQ(poly_model_buf_data_named(restored, "output", NULL)[0], 6.0f, 0.0f);
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int64_t numel = 0;
  float *y = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(y);
  ASSERT_INT_EQ(numel, 1);
  ASSERT_FLOAT_EQ(y[0], 6.0f, 0.0f);

  poly_model_free(restored);
  free(weights);
  free(ir);
  poly_model_free(inst);
  poly_tensor_release(out);
  poly_tensor_release(w);
  poly_tensor_release(x);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, from_binding_arrays_train_after_set_device_auto_updates_param) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  int64_t matrix_shape[] = {1, 1};
  float w_init[] = {1.0f};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, matrix_shape, 2, POLY_DEVICE_CPU);
  PolyTensor *y = poly_tensor_empty(ctx, POLY_FLOAT32, matrix_shape, 2, POLY_DEVICE_CPU);
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, matrix_shape, 2, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(y);
  ASSERT_NOT_NULL(w);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(w), w_init, sizeof(w_init)), 0);

  PolyTensor *pred = poly_tensor_dot(ctx, x, w);
  ASSERT_NOT_NULL(pred);

  PolyTensor *diff = poly_tensor_alu2(ctx, POLY_OP_SUB, pred, y);
  PolyTensor *loss = poly_tensor_alu2(ctx, POLY_OP_MUL, diff, diff);
  int64_t loss_axes[] = {0, 1};
  loss = poly_tensor_sum(ctx, loss, loss_axes, 2, false);
  PolyTensor *count =
      poly_tensor_const_float_by_id(ctx, 1.0, poly_dtype_id_by_name("float32"), POLY_DEVICE_CPU);
  loss = poly_tensor_div(ctx, loss, count, 0);
  ASSERT_NOT_NULL(loss);

  const char *binding_names[] = {"fit_x", "fit_y", "fit_w", "fit_out", "loss"};
  int binding_roles[] = {
      POLY_ROLE_INPUT, POLY_ROLE_TARGET, POLY_ROLE_PARAM, POLY_ROLE_OUTPUT, POLY_ROLE_OUTPUT,
  };
  PolyTensor *binding_tensors[] = {x, y, w, pred, loss};
  uint32_t binding_flags[] = {0, 0, 0, 0, 0};

  const char *entry_names[] = {"forward", "loss"};
  const char *entry_inputs[] = {"fit_x", "fit_x", "fit_y"};
  int entry_input_counts[] = {1, 2};
  const char *entry_outputs[] = {"fit_out", "loss"};
  int entry_output_counts[] = {1, 1};
  const char *entry_objectives[] = {NULL, "loss"};
  uint32_t entry_flags[] = {0, 0};

  PolyDiagnostic err = {0};
  PolyModel *inst = poly_model_from_binding_arrays(
      ctx, binding_names, binding_roles, binding_tensors, binding_flags, 5, entry_names,
      entry_inputs, entry_input_counts, entry_outputs, entry_output_counts, entry_objectives,
      entry_flags, 2, NULL, &err
  );
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_set_device(inst, POLY_DEVICE_AUTO), 0);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f), 0);

  float x_data[] = {1.0f};
  float y_data[] = {3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("fit_x", x_data, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("fit_y", y_data, POLY_FLOAT32)};

  float first = 0.0f;
  float last = 0.0f;
  for (int step = 0; step < 4; step++) {
    float loss_out = 0.0f;
    ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss_out), 0);
    if (step == 0) first = loss_out;
    last = loss_out;
  }

  int64_t numel = 0;
  float *w_data = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(w_data);
  ASSERT_INT_EQ((int)numel, 1);
  ASSERT_TRUE(last < first);
  ASSERT_TRUE(w_data[0] > 1.0f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, from_bindings_isolates_selected_graph) {
  PolyCtx *ctx = poly_ctx_new();
  int64_t shape[] = {4};
  float w_data[] = {2.0f, 3.0f, 4.0f, 5.0f};
  PolyTensor *w = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(w), w_data, sizeof(w_data)), 0);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_MUL, x, w);
  PolyTensor *unrelated = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  PolyBindingSpec bindings[] = {
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out}};
  PolyBindingSpec other_bindings[] = {
      {.name = "w", .role = POLY_ROLE_PARAM, .tensor = w},
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "stale", .role = POLY_ROLE_OUTPUT, .tensor = unrelated}};
  PolyEntrypointSpec entry = {
      .name = "forward",
      .inputs = (const char *[]){"x"},
      .n_inputs = 1,
      .outputs = (const char *[]){"output"},
      .n_outputs = 1};
  PolyEntrypointSpec other_entry = {
      .name = "stale",
      .inputs = (const char *[]){"x"},
      .n_inputs = 1,
      .outputs = (const char *[]){"stale"},
      .n_outputs = 1};
  /* Two live Models in one context must not discover each other's ABI. */
  PolyModel *other = poly_model_from_bindings(ctx, other_bindings, 3, &other_entry, 1, NULL, NULL);
  ASSERT_NOT_NULL(other);
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, &entry, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_EQ(poly_model_get_sink(inst, "stale"), NULL);
  poly_model_free(other);
  poly_tensor_release(unrelated);
  poly_tensor_release(out);
  poly_tensor_release(x);
  poly_tensor_release(w);
  poly_ctx_collect(ctx);
  ASSERT_INT_EQ(poly_model_param_count(inst), 1);
  ASSERT_STR_EQ(poly_model_param_name(inst, 0), "w");
  ASSERT_INT_EQ(poly_model_buf_count(inst), 3);
  for (int i = 0; i < poly_model_buf_count(inst); i++)
    ASSERT_TRUE(strcmp(poly_model_buf_name(inst, i), "stale") != 0);

  float x_data[] = {10.0f, 10.0f, 10.0f, 10.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int out_idx = -1;
  for (int i = 0; i < poly_model_buf_count(inst); i++)
    if (strcmp(poly_model_buf_name(inst, i), "output") == 0) out_idx = i;
  ASSERT_TRUE(out_idx >= 0);
  int64_t numel = 0;
  float *out_data = poly_model_buf_data(inst, out_idx, &numel);
  ASSERT_INT_EQ((int)numel, 4);
  ASSERT_FLOAT_EQ(out_data[0], 20.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out_data[1], 30.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out_data[2], 40.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out_data[3], 50.0f, 1e-5f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, staged_build_owns_logical_captured_before_output_realize) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  int64_t shape[] = {2};

  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w);

  float x_initial[] = {1.0f, 2.0f};
  float w_data[] = {3.0f, 4.0f};
  ASSERT_INT_EQ(
      poly_buffer_write(ctx, poly_tensor_uop_physical(x), x_initial, sizeof(x_initial)), 0
  );
  ASSERT_INT_EQ(poly_buffer_write(ctx, poly_tensor_uop_physical(w), w_data, sizeof(w_data)), 0);

  /* Pinned Tensor ALU composes the current Tensor.uop operands.  Use the C
   * Tensor boundary so this Model captures the retained logical graph and
   * the eager physical template before realization. */
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w);
  ASSERT_NOT_NULL(out);

  /* Capture the portable program before execution. Model owns this root
   * independently of the source Tensor's later logical retirement. */
  ASSERT_INT_EQ(poly_model_output(inst, "output", out), POLY_STATUS_OK);
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );

  PolyTensor *realized = NULL;
  ASSERT_INT_EQ(poly_realize_tensors(ctx, &out, 1, &realized), 0);
  ASSERT_PTR_EQ(realized, out);
  ASSERT_NOT_NULL(poly_tensor_uop_physical(out));
  ASSERT_NOT_NULL(poly_tensor_uop_logical(out));
  ASSERT_INT_EQ(poly_tensor_logical_policy(out), POLY_LOGICAL_UNTIL_REALIZE);
  ASSERT_INT_EQ(poly_tensor_logical_state(out), POLY_LOGICAL_RETIRED);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_stage(inst), POLY_MODEL_BUILT);

  float runtime_x[] = {5.0f, 6.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", runtime_x, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int64_t n = 0;
  float *result = poly_model_buf_data_named(inst, "output", &n);
  ASSERT_NOT_NULL(result);
  ASSERT_INT_EQ((int)n, 2);
  ASSERT_FLOAT_EQ(result[0], 8.0f, 1e-5f);
  ASSERT_FLOAT_EQ(result[1], 10.0f, 1e-5f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, portable_staging_rejects_tensors_without_logical_source) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_NEVER), 0);
  int64_t shape[] = {2};
  PolyTensor *tensor = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(tensor);
  ASSERT_PTR_EQ(poly_tensor_uop_logical(tensor), NULL);

  PolyModel *from_tensor = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(from_tensor);
  ASSERT_INT_EQ(poly_model_output(from_tensor, "output", tensor), POLY_STATUS_INVALID);
  PolyDiagnostic from_tensor_error_record;
  const PolyDiagnostic *from_tensor_error =
      poly_model_error_copy(
          from_tensor, &from_tensor_error_record, sizeof(from_tensor_error_record)
      ) >= 0
          ? &from_tensor_error_record
          : NULL;
  ASSERT_NOT_NULL(from_tensor_error);
  ASSERT_NOT_NULL(strstr(from_tensor_error->message, "logical"));

  PolyModel *declared = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(declared);
  ASSERT_PTR_EQ(poly_model_input(declared, "x", POLY_FLOAT32, shape, 1), NULL);
  PolyDiagnostic declared_error_record;
  const PolyDiagnostic *declared_error =
      poly_model_error_copy(declared, &declared_error_record, sizeof(declared_error_record)) >= 0
          ? &declared_error_record
          : NULL;
  ASSERT_NOT_NULL(declared_error);
  ASSERT_STR_EQ(declared_error->code, "INVALID_ARGUMENT");
  ASSERT_NOT_NULL(strstr(declared_error->message, "logical"));

  poly_model_free(declared);
  poly_model_free(from_tensor);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, param_enumeration) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  ASSERT_INT_EQ(poly_model_param_count(inst), 1);
  ASSERT_STR_EQ(poly_model_param_name(inst, 0), "w");

  int64_t shape[8];
  int ndim = poly_model_param_shape(inst, 0, shape, 8);
  ASSERT_INT_EQ(ndim, 1);
  ASSERT_INT_EQ((int)shape[0], 4);

  int64_t numel;
  float *data = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(data);
  ASSERT_INT_EQ((int)numel, 4);

  /* Params should be zero-initialized */
  for (int i = 0; i < 4; i++)
    ASSERT_TRUE(data[i] == 0.0f);

  poly_model_free(inst);
  free(ir);
  PASS();
}

static bool model_export_has_names(PolyModel *model, uint32_t flags, const char **names, int n) {
  int length = 0, count = 0;
  uint8_t *bytes = poly_model_export_weights_ex(model, &length, flags);
  PolySafetensorViewEx *views =
      bytes ? poly_safetensors_decode_ex(bytes, length, &count, NULL) : NULL;
  bool okay = count == n && strcmp(test_model_diagnostic(model).code, "") == 0;
  for (int i = 0; i < n; i++) {
    bool found = false;
    for (int j = 0; j < count; j++)
      found |= strcmp(names[i], views[j].name) == 0;
    okay &= found;
  }
  for (int j = 0; j < count; j++)
    free(views[j].name);
  free(views);
  free(bytes);
  return okay;
}

TEST(model, staged_export_flags_survive_build_aliases_and_inline) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *child = poly_model_new(ctx, NULL);
  float initial[] = {3, 5, 7};
  PolyTensor *value[3];
  const char *names[] = {"offset", "scratch", "moment"};
  uint32_t flags[] = {0, POLY_BIND_F_NO_SAVE, POLY_BIND_F_OPTIM};
  for (int i = 0; i < 3; i++) {
    value[i] = test_cpu_f32_tensor(ctx, 1, &initial[i], NULL);
    ASSERT_INT_EQ(poly_model_aux(child, names[i], value[i], flags[i]), 0);
  }
  /* Flags select names, not allocations: two names may intentionally select
   * different export groups while retaining one storage identity. */
  ASSERT_INT_EQ(poly_model_aux(child, "moment_alias", value[2], POLY_BIND_F_OPTIM), 0);
  ASSERT_INT_EQ(poly_model_state(child, "scratch_param", value[1], POLY_BIND_F_NO_SAVE), 0);
  PolyTensor *hidden_param = test_cpu_f32_tensor(ctx, 1, &initial[0], NULL);
  ASSERT_INT_EQ(poly_model_state(child, "hidden_param", hidden_param, POLY_BIND_F_NO_SAVE), 0);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, value[0], value[1]);
  sum = poly_tensor_alu2(ctx, POLY_OP_ADD, sum, value[2]);
  sum = poly_tensor_alu2(ctx, POLY_OP_ADD, sum, hidden_param);
  ASSERT_INT_EQ(poly_model_output(child, "out", sum), 0);
  const char *outputs[] = {"out"};
  ASSERT_INT_EQ(poly_model_entrypoint(child, "forward", NULL, 0, outputs, 1, NULL), 0);
  ASSERT_INT_EQ(poly_model_build(child, NULL), 0);

  PolyModel *parent = poly_model_new(ctx, NULL);
  PolyModelInlineOutput out;
  int count = 0;
  ASSERT_INT_EQ(
      poly_model_inline_entrypoint(
          parent, child, "forward", "child.", NULL, 0, false, &out, 1, &count
      ),
      0
  );
  ASSERT_INT_EQ(count, 1);
  ASSERT_INT_EQ(poly_model_output(parent, "out", out.tensor), 0);
  ASSERT_INT_EQ(poly_model_entrypoint(parent, "forward", NULL, 0, outputs, 1, NULL), 0);
  ASSERT_INT_EQ(poly_model_build(parent, NULL), 0);
  ASSERT_INT_EQ(poly_model_copy_prefixed_weights(parent, child, "child."), 0);
  /* copy_prefixed_weights copies PARAM rows; AUX values use named writes. */
  ASSERT_INT_EQ(poly_model_write_buf_named(parent, "child.offset", &initial[0], sizeof(float)), 0);
  ASSERT_INT_EQ(poly_model_write_buf_named(parent, "child.moment", &initial[2], sizeof(float)), 0);
  bool okay = true;
  PolyModel *models[] = {child, parent};
  for (int i = 0; i < 2; i++) {
    const char *model_names[] = {i ? "child.offset" : "offset"};
    const char *optim_names[] = {
        i ? "child.moment" : "moment", i ? "child.moment_alias" : "moment_alias"};
    const char *all_names[] = {model_names[0], optim_names[0], optim_names[1]};
    okay &= model_export_has_names(models[i], POLY_EXPORT_WEIGHTS_PARAMS, model_names, 1);
    okay &= model_export_has_names(models[i], POLY_EXPORT_WEIGHTS_OPTIMIZER, optim_names, 2);
    okay &= model_export_has_names(models[i], POLY_EXPORT_WEIGHTS_DEFAULT, all_names, 3);
    float actual = 0;
    okay &= poly_model_call(models[i], "forward", NULL, 0) == 0;
    okay &=
        poly_model_read_buf_named(models[i], "out", &actual, sizeof(actual)) == 0 && actual == 18;
    int length = 0;
    uint8_t *weights = poly_model_export_weights(models[i], &length);
    okay &= weights && poly_model_import_weights(models[i], weights, length) == 0;
    free(weights);
    float changed = 11;
    okay &= poly_model_write_buf_named(models[i], optim_names[1], &changed, sizeof(changed)) == 0;
    okay &= poly_model_read_buf_named(models[i], optim_names[0], &actual, sizeof(actual)) == 0 &&
            actual == 11;
  }
  poly_model_free(parent);
  poly_model_free(child);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(okay);
  PASS();
}

TEST(model, staged_export_flags_portable_storage_defaults) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = poly_model_new(ctx, NULL);
  float initial[] = {3, 5, 7};
  PolyTensor *values[3];
  const char *names[] = {"offset", "scratch", "moment"};
  for (int i = 0; i < 3; i++) {
    values[i] = test_cpu_f32_tensor(ctx, 1, &initial[i], NULL);
    ASSERT_INT_EQ(
        poly_model_aux(
            model, names[i], values[i],
            i == 1   ? POLY_BIND_F_NO_SAVE
            : i == 2 ? POLY_BIND_F_OPTIM
                     : 0
        ),
        0
    );
  }
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, values[0], values[1]);
  sum = poly_tensor_alu2(ctx, POLY_OP_ADD, sum, values[2]);
  ASSERT_INT_EQ(poly_model_output(model, "out", sum), 0);
  ASSERT_INT_EQ(
      poly_model_entrypoint(model, "forward", NULL, 0, (const char *[]){"out"}, 1, NULL), 0
  );
  ASSERT_INT_EQ(poly_model_build(model, NULL), 0);
  bool okay = true;
  for (int optimizer = 0; optimizer < 2; optimizer++) {
    int length = 0;
    uint8_t *bytes = poly_model_save_bundle_ex(
        model, &length, optimizer ? POLY_EXPORT_WEIGHTS_DEFAULT : POLY_EXPORT_WEIGHTS_PARAMS
    );
    PolyModel *restored =
        bytes
            ? poly_model_from_bundle_into(ctx, bytes, length, test_ctx_execution_device(ctx), NULL)
            : NULL;
    float actual = -1;
    okay &= restored && poly_model_call(restored, "forward", NULL, 0) == 0;
    okay &= restored && poly_model_read_buf_named(restored, "out", &actual, sizeof(actual)) == 0 &&
            actual == (optimizer ? 10 : 3);
    /* NO_SAVE/OPTIM are local export policy, not PGIR bits. Unselected plain
     * AUX storage reloads as zero; importing does not recreate local flags. */
    const char *all_names[] = {"offset", "scratch", "moment"};
    okay &= restored && model_export_has_names(restored, POLY_EXPORT_WEIGHTS_PARAMS, all_names, 3);
    poly_model_free(restored);
    free(bytes);
  }
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(okay);
  PASS();
}

TEST(model, staged_export_flags_reject_unrestorable_bundles) {
  bool okay = true;
  for (int state_role = 0; state_role < 2; state_role++) {
    for (int external = 0; external < 2; external++) {
      PolyCtx *ctx = poly_ctx_new();
      PolyModel *model = poly_model_new(ctx, NULL);
      float value = 3;
      PolyTensor *storage = test_cpu_f32_tensor(ctx, 1, &value, NULL);
      PolyTensor *base = external ? storage : poly_tensor_const_like_float(ctx, storage, 3.0);
      PolyTensor *one = poly_tensor_const_like_float(ctx, storage, 1.0);
      PolyTensor *computed = poly_tensor_alu2(ctx, POLY_OP_ADD, base, one);
      ASSERT_NOT_NULL(computed);
      ASSERT_INT_EQ(
          state_role ? poly_model_state(model, "hidden", computed, POLY_BIND_F_NO_SAVE)
                     : poly_model_aux(model, "hidden", computed, POLY_BIND_F_NO_SAVE),
          0
      );
      PolyTensor *saved = test_cpu_f32_tensor(ctx, 1, &value, NULL);
      ASSERT_INT_EQ(poly_model_aux(model, "saved", saved, POLY_BIND_F_OPTIM), 0);
      ASSERT_INT_EQ(poly_model_output(model, "out", computed), 0);
      ASSERT_INT_EQ(
          poly_model_entrypoint(model, "forward", NULL, 0, (const char *[]){"out"}, 1, NULL), 0
      );
      ASSERT_INT_EQ(poly_model_build(model, NULL), 0);
      int length = 99;
      uint8_t *bytes = poly_model_save_bundle(model, &length);
      okay &= !bytes && length == 0 &&
              strcmp(test_model_diagnostic(model).code, "INVALID_ARGUMENT") == 0;
      PolyDiagnostic rejected;
      okay &= poly_ctx_error_copy(ctx, &rejected, sizeof(rejected)) == 1 &&
              !strcmp(rejected.code, "INVALID_ARGUMENT") &&
              !strcmp(rejected.operation, "poly_model_save_bundle_ex");
      okay &= strstr(test_model_diagnostic(model).message, "hidden") != NULL;
      free(bytes);
      /* A weightless artifact can recreate a pure closed initializer, but
       * cannot recover an initializer depending on external storage. */
      length = 99;
      bytes = poly_model_save_bundle_ex(model, &length, POLY_EXPORT_WEIGHTS_PARAMS);
      if (external) {
        okay &= !bytes && length == 0 &&
                strcmp(test_model_diagnostic(model).code, "INVALID_ARGUMENT") == 0;
      } else {
        PolyModel *restored = bytes ? poly_model_from_bundle_into(
                                          ctx, bytes, length, test_ctx_execution_device(ctx), NULL
                                      )
                                    : NULL;
        float actual = 0;
        okay &= restored && poly_model_call(restored, "forward", NULL, 0) == 0;
        okay &= restored &&
                poly_model_read_buf_named(restored, "out", &actual, sizeof(actual)) == 0 &&
                actual == 4;
        poly_model_free(restored);
      }
      free(bytes);
      poly_model_free(model);
      poly_ctx_destroy(ctx);
    }
  }
  ASSERT_TRUE(okay);
  PASS();
}

TEST(model, export_includes_persistent_aux_without_optimizer) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = poly_model_new(ctx, NULL);
  float initial = 3.0f;
  PolyTensor *aux = test_cpu_f32_tensor(ctx, 1, &initial, NULL);
  ASSERT_NOT_NULL(aux);
  ASSERT_INT_EQ(poly_model_aux(model, "offset", aux, 0), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_output(model, "output", aux), POLY_STATUS_OK);
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(poly_model_entrypoint(model, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(model, NULL), POLY_STATUS_OK);
  int length = 0, n_views = 0;
  uint8_t *bytes = poly_model_export_weights_ex(model, &length, POLY_EXPORT_WEIGHTS_PARAMS);
  PolySafetensorViewEx *views =
      bytes ? poly_safetensors_decode_ex(bytes, length, &n_views, NULL) : NULL;
  bool saved = views && n_views == 1 && strcmp(views[0].name, "offset") == 0 &&
               views[0].numel == 1 && views[0].dtype == POLY_ST_F32 &&
               memcmp(views[0].raw_data, &initial, sizeof(float)) == 0;
  if (views) {
    for (int i = 0; i < n_views; i++)
      free(views[i].name);
    free(views);
  }
  free(bytes);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(saved);
  PASS();
}

TEST(model, checkpoint_replacement_requires_exported_state_and_preserves_legacy_loading) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = poly_model_new(ctx, NULL);
  const char *names[] = {"offset", "optim.slot", "transient"};
  uint32_t flags[] = {0, POLY_BIND_F_OPTIM, POLY_BIND_F_TRANSIENT_ZERO};
  float initial[] = {5, 6, 0};
  PolyTensor *offset = NULL;
  int64_t shape[] = {1};
  PolyDevice device = test_ctx_execution_device(ctx);
  for (int i = 0; i < 3; i++) {
    /* AUX values and the model-created parameter must share placement. */
    PolyTensor *value = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, device);
    ASSERT_NOT_NULL(value);
    ASSERT_INT_EQ(
        poly_buffer_write(ctx, poly_tensor_uop_physical(value), &initial[i], sizeof(float)), 0
    );
    ASSERT_INT_EQ(poly_model_aux(model, names[i], value, flags[i]), POLY_STATUS_OK);
    if (i == 0) offset = value;
  }
  PolyTensor *bias = poly_model_param(model, "bias", POLY_FLOAT32, shape, 1);
  PolyTensor *sum = poly_tensor_alu2(ctx, POLY_OP_ADD, offset, bias);
  ASSERT_INT_EQ(poly_model_output(model, "output", sum), POLY_STATUS_OK);
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(poly_model_entrypoint(model, "forward", NULL, 0, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_build(model, NULL), POLY_STATUS_OK);
  float bias_value = 2;
  ASSERT_INT_EQ(poly_model_write_buf_named(model, "bias", &bias_value, sizeof(float)), 0);
  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(model, &ir_len);
  ASSERT_NOT_NULL(ir);
  float replacement[] = {7, 3, 11};
  PolySafetensorEntry entries[] = {
      {.name = "offset", .data = &replacement[0], .shape = shape, .ndim = 1, .dtype = POLY_ST_F32},
      {.name = "bias", .data = &replacement[1], .shape = shape, .ndim = 1, .dtype = POLY_ST_F32},
      {.name = "optim.slot",
       .data = &replacement[2],
       .shape = shape,
       .ndim = 1,
       .dtype = POLY_ST_F32}};
  int length = 0;
  uint8_t *partial = poly_safetensors_encode(&entries[1], 1, NULL, &length);
  ASSERT_NOT_NULL(partial);
  PolyModelStateVersion before = poly_model_state_version(model);
  ASSERT_INT_EQ(poly_model_import_weights(model, partial, length), -1);
  ASSERT_TRUE(strstr(test_model_diagnostic(model).message, "missing required tensor 'offset'"));
  PolyModelStateVersion after = poly_model_state_version(model);
  ASSERT_TRUE(
      before.mutation == after.mutation && before.transient == after.transient &&
      before.reset == after.reset
  );
  float actual = 0;
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "bias", &actual, sizeof(actual)), 0);
  ASSERT_FLOAT_EQ(actual, 2, 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "offset", &actual, sizeof(actual)), 0);
  ASSERT_FLOAT_EQ(actual, 5, 0);

  /* Historical bundles only required parameters and computed AUX state.
   * They must keep loading even though explicit replacement is now complete. */
  int bundle_len = 0;
  uint8_t *bundle = poly_bundle_encode(ir, ir_len, partial, length, NULL, &bundle_len);
  PolyModel *legacy = poly_model_from_bundle(bundle, bundle_len, NULL);
  ASSERT_NOT_NULL(legacy);
  ASSERT_INT_EQ(poly_model_call(legacy, "forward", NULL, 0), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(legacy, "output", &actual, sizeof(actual)), 0);
  ASSERT_FLOAT_EQ(actual, 3, 0);
  poly_model_free(legacy);
  free(bundle);
  free(ir);
  free(partial);

  partial = poly_safetensors_encode(entries, 2, NULL, &length);
  ASSERT_INT_EQ(poly_model_import_weights(model, partial, length), -1);
  ASSERT_TRUE(strstr(test_model_diagnostic(model).message, "optim.slot"));
  free(partial);
  uint8_t *complete = poly_safetensors_encode(entries, 3, NULL, &length);
  ASSERT_INT_EQ(poly_model_import_weights(model, complete, length), 0);
  ASSERT_STR_EQ(test_model_diagnostic(model).code, "");
  ASSERT_INT_EQ(poly_model_call(model, "forward", NULL, 0), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "output", &actual, sizeof(actual)), 0);
  ASSERT_FLOAT_EQ(actual, 10, 0);
  free(complete);
  /* The default export and replacement selections must agree, including
   * optimizer state, while excluding zero-reset cache contents. */
  complete = poly_model_export_weights(model, &length);
  ASSERT_NOT_NULL(complete);
  ASSERT_INT_EQ(poly_model_import_weights(model, complete, length), 0);
  free(complete);
  complete = poly_model_export_weights_ex(model, &length, POLY_EXPORT_WEIGHTS_PARAMS);
  int count = 0;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(complete, length, &count, NULL);
  ASSERT_NOT_NULL(views);
  ASSERT_INT_EQ(count, 2);
  for (int i = 0; i < count; i++) {
    ASSERT_TRUE(!strcmp(views[i].name, "offset") || !strcmp(views[i].name, "bias"));
    free(views[i].name);
  }
  free(views);
  free(complete);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, weights_round_trip) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  /* Set param values */
  int64_t numel;
  float *w = poly_model_param_data(inst, 0, &numel);
  w[0] = 1.0f;
  w[1] = 2.0f;
  w[2] = 3.0f;
  w[3] = 4.0f;

  /* Export */
  int st_len = 0;
  uint8_t *st = poly_model_export_weights(inst, &st_len);
  ASSERT_NOT_NULL(st);
  ASSERT_TRUE(st_len > 0);

  /* Create new model and import */
  PolyModel *inst2 = poly_model_from_ir(ir, ir_len, st, st_len, NULL);
  ASSERT_NOT_NULL(inst2);

  float *w2 = poly_model_param_data(inst2, 0, &numel);
  ASSERT_TRUE(fabsf(w2[0] - 1.0f) < 1e-6f);
  ASSERT_TRUE(fabsf(w2[1] - 2.0f) < 1e-6f);
  ASSERT_TRUE(fabsf(w2[2] - 3.0f) < 1e-6f);
  ASSERT_TRUE(fabsf(w2[3] - 4.0f) < 1e-6f);

  poly_model_free(inst);
  poly_model_free(inst2);
  free(ir);
  free(st);
  PASS();
}

TEST(model, export_ir_round_trip) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  /* Re-export IR */
  int ir2_len = 0;
  uint8_t *ir2 = poly_model_export_ir(inst, &ir2_len);
  ASSERT_NOT_NULL(ir2);
  ASSERT_TRUE(ir2_len > 0);

  /* Create new model from re-exported IR */
  PolyModel *inst2 = poly_model_from_ir(ir2, ir2_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst2);
  ASSERT_INT_EQ(poly_model_buf_count(inst2), 3);
  ASSERT_STR_EQ(poly_model_buf_name(inst2, 0), "a");

  poly_model_free(inst);
  poly_model_free(inst2);
  free(ir);
  free(ir2);
  PASS();
}

TEST(model, train_step_sgd) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  /* Init weights to 1.0 */
  int64_t numel;
  float *w = poly_model_param_data(inst, 0, &numel);
  for (int i = 0; i < 4; i++)
    w[i] = 1.0f;

  /* Configure SGD */
  poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f);

  /* Training data: x=1,1,1,1; y=3,3,3,3 (target: w=3) */
  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };

  /* Run several train steps and check loss decreases */
  float prev_loss = 1e10f;
  for (int step = 0; step < 50; step++) {
    float loss;
    int ret = poly_model_train_step(inst, NULL, io, 2, &loss);
    ASSERT_INT_EQ(ret, 0);
    if (step > 0) ASSERT_TRUE(loss <= prev_loss + 1e-6f);
    prev_loss = loss;
  }

  /* Loss should decrease substantially */
  ASSERT_TRUE(prev_loss < 2.0f);

  poly_model_free(inst);
  free(ir);
  PASS();
}

static PolyModel *make_tied_scalar_train_model(PolyCtx *ctx) {
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t shape[] = {1};
  PolyTensor *w = inst ? poly_model_param(inst, "w0", POLY_FLOAT32, shape, 1) : NULL;
  if (!w || poly_model_state(inst, "w1", w, 0) != POLY_STATUS_OK) goto fail;
  PolyTensor *twice = poly_tensor_alu2(ctx, POLY_OP_ADD, w, w);
  PolyTensor *loss = twice ? poly_tensor_alu2(ctx, POLY_OP_MUL, twice, twice) : NULL;
  if (!loss || poly_model_output(inst, "loss", loss) != POLY_STATUS_OK) goto fail;
  const char *outputs[] = {"loss"};
  PolyEntrypointOptions options = {.objective = "loss"};
  if (poly_model_entrypoint(inst, "loss", NULL, 0, outputs, 1, &options) != POLY_STATUS_OK ||
      poly_model_build(inst, NULL) != POLY_STATUS_OK)
    goto fail;
  return inst;

fail:
  poly_model_free(inst);
  return NULL;
}

TEST(model, tied_parameter_aliases_receive_one_sgd_update) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = make_tied_scalar_train_model(ctx);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_param_count(inst), 2);
  int64_t numel = 0;
  float *w0 = poly_model_param_data(inst, 0, &numel);
  float *w1 = poly_model_param_data(inst, 1, &numel);
  ASSERT_NOT_NULL(w0);
  ASSERT_PTR_EQ(w0, w1);
  w0[0] = 1.0f;
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f), 0);
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, NULL, 0, &loss), 0);
  /* Execution may migrate the current residency.  Model data pointers are
   * borrowed host views and must be reacquired after any run. */
  w0 = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(w0);
  /* Pinned tinygrad nn/optim.py:13 deduplicates [w,w].  The loss gradient is
   * 8 at w=1, so one lr=0.1 update produces 0.2, not the pre-fix double-update
   * result 0.04. */
  ASSERT_FLOAT_EQ(w0[0], 0.2f, 1e-6f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, import_into_isolated_aliases_failure_and_lifetime) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *source = make_tied_scalar_train_model(ctx);
  ASSERT_NOT_NULL(source);
  float one = 1, two = 2, value = 0;
  ASSERT_INT_EQ(poly_model_write_buf_named(source, "w0", &one, sizeof(one)), 0);
  int len = 0;
  uint8_t *bytes = poly_model_save_bundle(source, &len);
  ASSERT_NOT_NULL(bytes);
  PolyDevice preferred = poly_ctx_get_preferred_device(ctx);
  PolyModel *a = poly_model_from_bundle_into(ctx, bytes, len, POLY_DEVICE_INTERP, NULL);
  PolyModel *b = poly_model_from_bundle_into(ctx, bytes, len, POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  ASSERT_PTR_EQ(poly_model_ctx(a), ctx);
  ASSERT_INT_EQ(poly_ctx_get_preferred_device(ctx), preferred);
  ASSERT_PTR_EQ(poly_model_get_buffer(a, "w0"), poly_model_get_buffer(a, "w1"));
  ASSERT_TRUE(poly_model_get_buffer(a, "w0") != poly_model_get_buffer(b, "w0"));
  ASSERT_TRUE(poly_model_get_buffer(a, "w0") != poly_model_get_buffer(source, "w0"));
  ASSERT_INT_EQ(poly_model_write_buf_named(a, "w1", &two, sizeof(two)), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(b, "w0", &value, sizeof(value)), 0);
  ASSERT_FLOAT_EQ(value, 1, 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(source, "w0", &value, sizeof(value)), 0);
  ASSERT_FLOAT_EQ(value, 1, 0);
  ASSERT_INT_EQ(poly_model_set_optimizer(a, POLY_OPTIM_SGD, .1f, 0, 0, 0, 0), 0);
  float loss = 0;
  ASSERT_INT_EQ(poly_model_train_step(a, "loss", NULL, 0, &loss), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(a, "w1", &value, sizeof(value)), 0);
  ASSERT_FLOAT_EQ(value, .4f, 1e-5f);
  ASSERT_INT_EQ(poly_model_read_buf_named(b, "w0", &value, sizeof(value)), 0);
  ASSERT_FLOAT_EQ(value, 1, 0);
  int ir_len = 0;
  uint8_t *ir = poly_model_export_ir(source, &ir_len);
  ASSERT_NOT_NULL(ir);
  uint8_t invalid_weights[] = {1, 2, 3};
  ASSERT_TRUE(
      poly_model_from_ir_into(
          ctx, ir, ir_len, invalid_weights, sizeof(invalid_weights), POLY_DEVICE_INTERP, NULL
      ) == NULL
  );
  poly_model_test_fail_residency_roots_after(0);
  ASSERT_TRUE(poly_model_from_bundle_into(ctx, bytes, len, POLY_DEVICE_INTERP, NULL) == NULL);
  poly_model_test_fail_residency_roots_after(-1);
  poly_model_free(a);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(b, "w0", &value, sizeof(value)), 0);
  ASSERT_FLOAT_EQ(value, 1, 0);
  poly_model_free(b);
  poly_model_free(source);
  free(ir);
  free(bytes);
  poly_ctx_destroy(ctx);
  PASS();
}

#ifdef POLY_TESTING
extern void poly_test_model_fail_named_logical(void);
TEST(model, optimizer_named_buffer_failure_reclaims_candidate_name) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = make_tied_scalar_train_model(ctx);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 0.1f, 0.9f, 0.999f, 1e-8f, 0), 0);
  poly_test_model_fail_named_logical();
  float loss;
  int rc = poly_model_train_step(inst, NULL, NULL, 0, &loss);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rc != 0);
  PASS();
}
#endif

TEST(model, tied_parameter_aliases_share_one_adam_state_family) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = make_tied_scalar_train_model(ctx);
  ASSERT_NOT_NULL(inst);
  int64_t numel = 0;
  float *w0 = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(w0);
  w0[0] = 1.0f;
  /* Placement changes physical bindings; both alias flags and the optimizer's
   * unique parameter list must still describe the same storage. */
  ASSERT_INT_EQ(poly_model_set_device(inst, POLY_DEVICE_INTERP), 0);
  ASSERT_INT_EQ(poly_model_set_param_trainable(inst, 0, false), 0);
  ASSERT_FALSE(poly_model_param_trainable(inst, 1));
  ASSERT_INT_EQ(poly_model_set_param_trainable(inst, 1, true), 0);
  ASSERT_TRUE(poly_model_param_trainable(inst, 0));
  ASSERT_INT_EQ(
      poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 0.1f, 0.9f, 0.999f, 1e-8f, 0.0f), 0
  );
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, NULL, 0, &loss), 0);
  w0 = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(w0);
  ASSERT_FLOAT_EQ(w0[0], 0.9f, 1e-5f);
  int optimizer_state = 0;
  bool has_w0_m = false, has_w0_v = false, has_w1_state = false;
  for (int i = 0; i < poly_model_buf_count(inst); i++) {
    const char *name = poly_model_buf_name(inst, i);
    if (!name || !strstr(name, "optim.")) continue;
    optimizer_state++;
    if (strcmp(name, "optim.adam.m.w0") == 0) has_w0_m = true;
    if (strcmp(name, "optim.adam.v.w0") == 0) has_w0_v = true;
    if (strstr(name, ".w1") != NULL) has_w1_state = true;
  }
  ASSERT_INT_EQ(optimizer_state, 5); /* lr, b1_t, b2_t, m.w0, v.w0 */
  /* One named loss, two beta powers, one m/v pair, one tied parameter update. */
  ASSERT_INT_EQ(poly_model_test_execution(inst, true, false)->n_src, 6);
  ASSERT_TRUE(has_w0_m);
  ASSERT_TRUE(has_w0_v);
  ASSERT_FALSE(has_w1_state);

  int ir_len = 0, weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  PolyModel *restored = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  ASSERT_INT_EQ(poly_model_set_device(restored, POLY_DEVICE_INTERP), 0);
  ASSERT_INT_EQ(poly_model_set_param_trainable(restored, 1, false), 0);
  ASSERT_FALSE(poly_model_param_trainable(restored, 0));
  ASSERT_INT_EQ(poly_model_set_param_trainable(restored, 0, true), 0);
  ASSERT_TRUE(poly_model_param_trainable(restored, 1));
  ASSERT_INT_EQ(
      poly_model_set_optimizer(restored, POLY_OPTIM_ADAM, 0.1f, 0.9f, 0.999f, 1e-8f, 0.0f), 0
  );
  float restored_loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, NULL, 0, &loss), 0);
  ASSERT_INT_EQ(poly_model_train_step(restored, NULL, NULL, 0, &restored_loss), 0);
  ASSERT_FLOAT_EQ(restored_loss, loss, 0.0f);
  for (int i = 0; i < poly_model_buf_count(inst); i++) {
    const char *name = poly_model_buf_name(inst, i);
    if (strcmp(name, "w0") && strcmp(name, "w1") && !strstr(name, "optim.")) continue;
    float expected = 0.0f, actual = 0.0f;
    ASSERT_INT_EQ(poly_model_read_buf_named(inst, name, &expected, sizeof(expected)), 0);
    ASSERT_INT_EQ(poly_model_read_buf_named(restored, name, &actual, sizeof(actual)), 0);
    ASSERT_FLOAT_EQ(actual, expected, 0.0f);
  }
  ASSERT_INT_EQ(poly_model_test_execution(restored, true, false)->n_src, 6);
  ASSERT_INT_EQ(poly_model_buf_count(restored), poly_model_buf_count(inst));
  poly_model_free(restored);
  free(ir);
  free(weights);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

static PolyModel *make_objective_model_dtype(PolyCtx *ctx, bool metric_first, PolyDType dtype) {
  PolyModel *inst = poly_model_new(ctx, NULL);
  int64_t shape[] = {1};
  PolyTensor *w = inst ? poly_model_param(inst, "w", dtype, shape, 1) : NULL;
  PolyTensor *a = w ? poly_tensor_alu2(ctx, POLY_OP_MUL, w, w) : NULL;
  PolyTensor *b = a ? poly_tensor_alu2(ctx, POLY_OP_MUL, a, w) : NULL;
  if (!b || poly_model_output(inst, "square", a) != POLY_STATUS_OK ||
      poly_model_output(inst, "cube", b) != POLY_STATUS_OK)
    goto fail;
  const char *outputs[] = {"square", "cube"};
  PolyEntrypointOptions a_opts = {.objective = "square"};
  PolyEntrypointOptions b_opts = {.objective = "cube"};
  if (poly_model_entrypoint(inst, "square_ep", NULL, 0, outputs, 1, &a_opts) != POLY_STATUS_OK ||
      poly_model_entrypoint(
          inst, "loss", NULL, 0, metric_first ? outputs : outputs + 1, metric_first ? 2 : 1, &b_opts
      ) != POLY_STATUS_OK ||
      poly_model_build(inst, NULL) != POLY_STATUS_OK)
    goto fail;
  float initial = 2.0f;
  double initial64 = 2.0;
  bool wide = poly_dtype_eq(dtype, POLY_FLOAT64);
  if (poly_model_write_buf_named(
          inst, "w", wide ? (void *)&initial64 : (void *)&initial,
          wide ? sizeof(initial64) : sizeof(initial)
      ) != 0)
    goto fail;
  /* The authoring handles are independent owners, not Model-owned state. */
  poly_tensor_release(b);
  poly_tensor_release(a);
  poly_tensor_release(w);
  return inst;
fail:
  poly_tensor_release(b);
  poly_tensor_release(a);
  poly_tensor_release(w);
  poly_model_free(inst);
  return NULL;
}

static PolyModel *make_objective_model(PolyCtx *ctx, bool metric_first) {
  return make_objective_model_dtype(ctx, metric_first, POLY_FLOAT32);
}

TEST(model, float64_objective_uses_typed_store_and_f32_diagnostic) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = make_objective_model_dtype(ctx, false, POLY_FLOAT64);
  ASSERT_NOT_NULL(model);
  float loss = 0;
  ASSERT_INT_EQ(poly_model_value_and_grad(model, "square_ep", NULL, 0, &loss), 0);
  ASSERT_FLOAT_EQ(loss, 4.0f, 0);
  ASSERT_INT_EQ(poly_model_set_optimizer(model, POLY_OPTIM_SGD, .1f, 0, 0, 0, 0), 0);
  ASSERT_INT_EQ(poly_model_train_step(model, "square_ep", NULL, 0, &loss), 0);
  ASSERT_FLOAT_EQ(loss, 4.0f, 0);
  double named = 0, weight = 0;
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "square", &named, sizeof(named)), 0);
  ASSERT_INT_EQ(poly_model_read_buf_named(model, "w", &weight, sizeof(weight)), 0);
  ASSERT_TRUE(named == 4.0 && fabs(weight - 1.6) < 1e-6);
  PolyUOp *sink = poly_model_test_execution(model, true, false);
  ASSERT_INT_EQ(sink->n_src, 3); /* exact loss, parameter update, diagnostic cast */
  ASSERT_PTR_EQ(
      poly_uop_get_buffer_identity(sink->src[0]->src[0]), poly_model_get_buffer(model, "square")
  );
  ASSERT_TRUE(poly_dtype_eq(sink->src[0]->src[1]->dtype, POLY_FLOAT64));
  ASSERT_TRUE(poly_dtype_eq(sink->src[2]->src[1]->dtype, POLY_FLOAT32));
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, unchanged_objective_and_state_writes_reuse_execution) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = make_objective_model(ctx, false);
  ASSERT_NOT_NULL(model);
  float loss = 0, weight = 2;
  ASSERT_INT_EQ(poly_model_set_optimizer(model, POLY_OPTIM_SGD, .1f, 0, 0, 0, 0), 0);
  ASSERT_INT_EQ(poly_model_train_step(model, "square_ep", NULL, 0, &loss), 0);
  PolyUOp *sink = poly_model_test_execution(model, true, false);
  PolyUOp *linear = poly_model_test_execution(model, true, true);
  ASSERT_NOT_NULL(linear);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  uint64_t resident = ctx->mem_used;
  for (int i = 0; i < 20; i++) {
    ASSERT_INT_EQ(poly_model_write_buf_named(model, "w", &weight, sizeof(weight)), 0);
    ASSERT_INT_EQ(poly_model_train_step(model, "square_ep", NULL, 0, &loss), 0);
    ASSERT_FLOAT_EQ(loss, 4.0f, 0);
    ASSERT_PTR_EQ(poly_model_test_execution(model, true, false), sink);
    ASSERT_PTR_EQ(poly_model_test_execution(model, true, true), linear);
    ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
    ASSERT_TRUE(ctx->mem_used == resident);
  }
  poly_model_free(model);
  ASSERT_INT_EQ(poly_ctx_collect(ctx), 0);
  uint64_t remaining = ctx->mem_used;
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(remaining == 0);
  PASS();
}

TEST(model, objective_cache_switches_a_b_a) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = make_objective_model(ctx, false);
  ASSERT_NOT_NULL(inst);
  float a = 0, b = 0, again = 0;
  int ra = poly_model_value_and_grad(inst, "square_ep", NULL, 0, &a);
  int rb = poly_model_value_and_grad(inst, "loss", NULL, 0, &b);
  int rc = poly_model_value_and_grad(inst, "square_ep", NULL, 0, &again);
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(ra, 0);
  ASSERT_INT_EQ(rb, 0);
  ASSERT_INT_EQ(rc, 0);
  ASSERT_FLOAT_EQ(a, 4.0f, 1e-6f);
  ASSERT_FLOAT_EQ(b, 8.0f, 1e-6f);
  ASSERT_FLOAT_EQ(again, 4.0f, 1e-6f);
  PASS();
}

static void check_selected_objective(bool metric_first, int *_passed, int *_failed) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = make_objective_model(ctx, metric_first);
  ASSERT_NOT_NULL(inst);
  float a = 0, loss = 0, w = 0, named = 0;
  ASSERT_INT_EQ(poly_model_value_and_grad(inst, "square_ep", NULL, 0, &a), 0);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_SGD, .1f, 0, 0, 0, 0), 0);
  int ret = poly_model_train_step(inst, "loss", NULL, 0, &loss);
  int rw = poly_model_read_buf_named(inst, "w", &w, sizeof(w));
  int rn = poly_model_read_buf_named(inst, "cube", &named, sizeof(named));
  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  ASSERT_INT_EQ(ret, 0);
  ASSERT_INT_EQ(rw, 0);
  ASSERT_INT_EQ(rn, 0);
  ASSERT_FLOAT_EQ(loss, 8.0f, 1e-6f);
  ASSERT_FLOAT_EQ(w, .8f, 1e-6f); /* cube gradient = 12, not square's 4 */
  ASSERT_FLOAT_EQ(named, loss, 1e-6f);
  PASS();
}

TEST(model, objective_training_after_other_vag) {
  check_selected_objective(false, _passed, _failed);
}
TEST(model, objective_selects_second_sink_output) {
  check_selected_objective(true, _passed, _failed);
}

TEST(model, train_step_rewinds_vag_shape_scan_scratch) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *inst = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t shape[] = {4};
  PolyTensor *x = poly_model_input(inst, "x", POLY_FLOAT32, shape, 1);
  PolyTensor *y = poly_model_target(inst, "y", POLY_FLOAT32, shape, 1);
  PolyTensor *w = poly_model_param(inst, "w", POLY_FLOAT32, shape, 1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(y);
  ASSERT_NOT_NULL(w);

  PolyTensor *prod = poly_tensor_alu2(ctx, POLY_OP_MUL, w, x);
  ASSERT_NOT_NULL(prod);
  PolyTensor *neg_y = poly_tensor_alu1(ctx, POLY_OP_NEG, y);
  PolyTensor *diff = poly_tensor_alu2(ctx, POLY_OP_ADD, prod, neg_y);
  PolyTensor *sq = poly_tensor_alu2(ctx, POLY_OP_MUL, diff, diff);
  int64_t axes[] = {0};
  PolyTensor *loss_val = poly_tensor_sum(ctx, sq, axes, 1, false);
  PolyTensor *quarter = poly_tensor_const_float_by_id(
      ctx, 0.25, poly_dtype_id_by_name("float32"), poly_ctx_get_preferred_device(ctx)
  );
  PolyTensor *loss = poly_tensor_alu2(ctx, POLY_OP_MUL, loss_val, quarter);
  ASSERT_NOT_NULL(loss);

  ASSERT_INT_EQ(poly_model_output(inst, "output", prod), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_output(inst, "loss", loss), POLY_STATUS_OK);

  const char *forward_inputs[] = {"x"};
  const char *forward_outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "forward", forward_inputs, 1, forward_outputs, 1, NULL),
      POLY_STATUS_OK
  );

  const char *loss_inputs[] = {"x", "y"};
  const char *loss_outputs[] = {"loss"};
  PolyEntrypointOptions opts = {.objective = "loss"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(inst, "loss", loss_inputs, 2, loss_outputs, 1, &opts), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(inst, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f), 0);

  int64_t numel = 0;
  float *w_data = poly_model_param_data(inst, 0, &numel);
  ASSERT_NOT_NULL(w_data);
  ASSERT_INT_EQ((int)numel, 4);
  for (int i = 0; i < 4; i++)
    w_data[i] = 1.0f;

  float x_data[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y_data[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y_data, POLY_FLOAT32)};

  size_t scratch_before = poly_arena_used(ctx->scratch);
  float loss_out = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss_out), 0);
  ASSERT_INT_EQ(poly_arena_used(ctx->scratch), scratch_before);
  ASSERT_TRUE(loss_out > 0.0f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, train_step_adam) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  /* Init weights */
  int64_t numel;
  float *w = poly_model_param_data(inst, 0, &numel);
  for (int i = 0; i < 4; i++)
    w[i] = 0.5f;

  /* Configure Adam */
  poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32)};

  float first_loss = -1.0f;
  float prev_loss = 1e10f;
  for (int step = 0; step < 50; step++) {
    float loss;
    int ret = poly_model_train_step(inst, NULL, io, 2, &loss);
    ASSERT_INT_EQ(ret, 0);
    if (step == 0) first_loss = loss;
    prev_loss = loss;
  }

  /* Loss should decrease from initial */
  ASSERT_TRUE(prev_loss < first_loss);

  poly_model_free(inst);
  free(ir);
  PASS();
}

static int test_find_model_buf(PolyModel *inst, const char *name) {
  for (int i = 0; i < poly_model_buf_count(inst); i++)
    if (strcmp(poly_model_buf_name(inst, i), name) == 0) return i;
  return -1;
}

static bool test_safetensors_has_name(PolySafetensorView *views, int n, const char *name) {
  for (int i = 0; i < n; i++)
    if (strcmp(views[i].name, name) == 0) return true;
  return false;
}

static void test_safetensors_free_views(PolySafetensorView *views, int n, char *metadata) {
  if (views) {
    for (int i = 0; i < n; i++)
      free(views[i].name);
  }
  free(views);
  free(metadata);
}

TEST(model, adam_optimizer_state_is_named_checkpoint_state) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t numel;
  float *w = poly_model_param_data(inst, 0, &numel);
  ASSERT_INT_EQ(numel, 4);
  for (int i = 0; i < 4; i++)
    w[i] = 0.5f;

  ASSERT_INT_EQ(
      poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f), 0
  );

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32)};
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss), 0);

  int b1_idx = test_find_model_buf(inst, "optim.adam.b1_t");
  int b2_idx = test_find_model_buf(inst, "optim.adam.b2_t");
  int m_idx = test_find_model_buf(inst, "optim.adam.m.w");
  int v_idx = test_find_model_buf(inst, "optim.adam.v.w");
  ASSERT_TRUE(b1_idx >= 0);
  ASSERT_TRUE(b2_idx >= 0);
  ASSERT_TRUE(m_idx >= 0);
  ASSERT_TRUE(v_idx >= 0);
  ASSERT_INT_EQ(poly_model_buf_role(inst, b1_idx), POLY_ROLE_AUX);
  ASSERT_INT_EQ(poly_model_buf_role(inst, m_idx), POLY_ROLE_AUX);

  int64_t n_b1 = 0;
  float *b1 = poly_model_buf_data(inst, b1_idx, &n_b1);
  ASSERT_INT_EQ(n_b1, 1);
  ASSERT_FLOAT_EQ(b1[0], 0.9f, 1e-6f);
  int64_t n_m = 0;
  float *m = poly_model_buf_data(inst, m_idx, &n_m);
  ASSERT_INT_EQ(n_m, 4);
  ASSERT_TRUE(fabsf(m[0]) > 0.0f);

  int weights_len = 0;
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(weights);
  int n_views = 0;
  char *metadata = NULL;
  PolySafetensorView *views = poly_safetensors_decode(weights, weights_len, &n_views, &metadata);
  ASSERT_NOT_NULL(views);
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "w"));
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "optim.adam.b1_t"));
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "optim.adam.b2_t"));
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "optim.adam.m.w"));
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "optim.adam.v.w"));
  test_safetensors_free_views(views, n_views, metadata);

  int model_only_len = 0;
  uint8_t *model_only =
      poly_model_export_weights_ex(inst, &model_only_len, POLY_EXPORT_WEIGHTS_PARAMS);
  ASSERT_NOT_NULL(model_only);
  n_views = 0;
  metadata = NULL;
  views = poly_safetensors_decode(model_only, model_only_len, &n_views, &metadata);
  ASSERT_NOT_NULL(views);
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "w"));
  ASSERT_FALSE(test_safetensors_has_name(views, n_views, "optim.adam.b1_t"));
  ASSERT_FALSE(test_safetensors_has_name(views, n_views, "optim.adam.m.w"));
  test_safetensors_free_views(views, n_views, metadata);
  free(model_only);

  int ir2_len = 0;
  uint8_t *ir2 = poly_model_export_ir(inst, &ir2_len);
  ASSERT_NOT_NULL(ir2);
  PolyModel *restored = poly_model_from_ir(ir2, ir2_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  int rb1_idx = test_find_model_buf(restored, "optim.adam.b1_t");
  ASSERT_TRUE(rb1_idx >= 0);
  float *rb1 = poly_model_buf_data(restored, rb1_idx, NULL);
  ASSERT_FLOAT_EQ(rb1[0], 0.9f, 1e-6f);

  ASSERT_INT_EQ(
      poly_model_set_optimizer(restored, POLY_OPTIM_ADAM, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f), 0
  );
  /* Reject replacement before changing the LR, state or current training graph. */
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_ADAMW, 2, 1, .9f, 1e-8f, 0), -1);
  ASSERT_TRUE(strstr(test_model_diagnostic(inst).message, "beta1=1") != NULL);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 2, .9f, NAN, 1e-8f, 0), -1);
  ASSERT_TRUE(strstr(test_model_diagnostic(inst).message, "beta2=") != NULL);
  int after_len = 0;
  uint8_t *after = poly_model_export_weights(inst, &after_len);
  ASSERT_NOT_NULL(after);
  ASSERT_INT_EQ(after_len, weights_len);
  ASSERT_INT_EQ(memcmp(weights, after, weights_len), 0);
  free(after);
  float source_loss = 0.0f, restored_loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &source_loss), 0);
  ASSERT_INT_EQ(poly_model_train_step(restored, NULL, io, 2, &restored_loss), 0);
  ASSERT_FLOAT_EQ(source_loss, restored_loss, 0.0f);
  float *source_w = poly_model_param_data(inst, 0, NULL);
  float *restored_w = poly_model_param_data(restored, 0, NULL);
  ASSERT_NOT_NULL(source_w);
  ASSERT_NOT_NULL(restored_w);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(source_w[i], restored_w[i], 0.0f);
  const char *adam_state_names[] = {
      "optim.adam.b1_t",
      "optim.adam.b2_t",
      "optim.adam.m.w",
      "optim.adam.v.w",
  };
  for (size_t i = 0; i < sizeof(adam_state_names) / sizeof(adam_state_names[0]); i++) {
    int source_idx = test_find_model_buf(inst, adam_state_names[i]);
    int restored_idx = test_find_model_buf(restored, adam_state_names[i]);
    ASSERT_TRUE(source_idx >= 0);
    ASSERT_TRUE(restored_idx >= 0);
    int64_t source_n = 0, restored_n = 0;
    float *source_state = poly_model_buf_data(inst, source_idx, &source_n);
    float *restored_state = poly_model_buf_data(restored, restored_idx, &restored_n);
    ASSERT_NOT_NULL(source_state);
    ASSERT_NOT_NULL(restored_state);
    ASSERT_INT_EQ(source_n, restored_n);
    for (int64_t j = 0; j < source_n; j++)
      ASSERT_FLOAT_EQ(source_state[j], restored_state[j], 0.0f);
  }
  rb1_idx = test_find_model_buf(restored, "optim.adam.b1_t");
  rb1 = poly_model_buf_data(restored, rb1_idx, NULL);
  ASSERT_FLOAT_EQ(rb1[0], 0.81f, 1e-5f);

  poly_model_free(restored);
  poly_model_free(inst);
  free(ir2);
  free(weights);
  free(ir);
  PASS();
}

TEST(model, sgd_momentum_state_is_named_checkpoint_state) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  int64_t numel;
  float *w = poly_model_param_data(inst, 0, &numel);
  ASSERT_INT_EQ(numel, 4);
  for (int i = 0; i < 4; i++)
    w[i] = 0.5f;

  ASSERT_INT_EQ(
      poly_model_set_optimizer_ex(
          inst, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.9f, false, false
      ),
      0
  );

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32)};
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss), 0);

  int b_idx = test_find_model_buf(inst, "optim.sgd.b.w");
  ASSERT_TRUE(b_idx >= 0);
  ASSERT_INT_EQ(poly_model_buf_role(inst, b_idx), POLY_ROLE_AUX);

  int64_t n_b = 0;
  float *b = poly_model_buf_data(inst, b_idx, &n_b);
  ASSERT_INT_EQ(n_b, 4);
  ASSERT_TRUE(fabsf(b[0]) > 0.0f);

  /* Make the reuse check strong: imported optimizer state should be consumed
   * as-is, not silently reinitialized to zero on the next train graph build. */
  for (int i = 0; i < 4; i++)
    b[i] = 7.0f;

  int weights_len = 0;
  uint8_t *weights = poly_model_export_weights(inst, &weights_len);
  ASSERT_NOT_NULL(weights);
  int n_views = 0;
  char *metadata = NULL;
  PolySafetensorView *views = poly_safetensors_decode(weights, weights_len, &n_views, &metadata);
  ASSERT_NOT_NULL(views);
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "w"));
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "optim.sgd.b.w"));
  test_safetensors_free_views(views, n_views, metadata);

  int model_only_len = 0;
  uint8_t *model_only =
      poly_model_export_weights_ex(inst, &model_only_len, POLY_EXPORT_WEIGHTS_PARAMS);
  ASSERT_NOT_NULL(model_only);
  n_views = 0;
  metadata = NULL;
  views = poly_safetensors_decode(model_only, model_only_len, &n_views, &metadata);
  ASSERT_NOT_NULL(views);
  ASSERT_TRUE(test_safetensors_has_name(views, n_views, "w"));
  ASSERT_FALSE(test_safetensors_has_name(views, n_views, "optim.sgd.b.w"));
  test_safetensors_free_views(views, n_views, metadata);
  free(model_only);

  int ir2_len = 0;
  uint8_t *ir2 = poly_model_export_ir(inst, &ir2_len);
  ASSERT_NOT_NULL(ir2);
  PolyModel *restored = poly_model_from_ir(ir2, ir2_len, weights, weights_len, NULL);
  ASSERT_NOT_NULL(restored);
  int rb_idx = test_find_model_buf(restored, "optim.sgd.b.w");
  ASSERT_TRUE(rb_idx >= 0);
  float *rb = poly_model_buf_data(restored, rb_idx, NULL);
  ASSERT_FLOAT_EQ(rb[0], 7.0f, 1e-6f);

  ASSERT_INT_EQ(
      poly_model_set_optimizer_ex(
          restored, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.9f, false, false
      ),
      0
  );
  float source_loss = 0.0f, restored_loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &source_loss), 0);
  ASSERT_INT_EQ(poly_model_train_step(restored, NULL, io, 2, &restored_loss), 0);
  ASSERT_FLOAT_EQ(source_loss, restored_loss, 0.0f);
  float *source_w = poly_model_param_data(inst, 0, NULL);
  float *restored_w = poly_model_param_data(restored, 0, NULL);
  ASSERT_NOT_NULL(source_w);
  ASSERT_NOT_NULL(restored_w);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(source_w[i], restored_w[i], 0.0f);
  rb_idx = test_find_model_buf(restored, "optim.sgd.b.w");
  rb = poly_model_buf_data(restored, rb_idx, NULL);
  b_idx = test_find_model_buf(inst, "optim.sgd.b.w");
  b = poly_model_buf_data(inst, b_idx, NULL);
  ASSERT_NOT_NULL(b);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(b[i], rb[i], 0.0f);
  ASSERT_TRUE(rb[0] > 5.0f);

  poly_model_free(restored);
  poly_model_free(inst);
  free(ir2);
  free(weights);
  free(ir);
  PASS();
}

TEST(model, inline_forward_copies_prefixed_weights) {
  int child_ir_len = 0;
  uint8_t *child_ir = make_train_ir(4, &child_ir_len);
  PolyModel *child = poly_model_from_ir(child_ir, child_ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(child);

  int64_t n;
  float *cw = poly_model_param_data(child, 0, &n);
  ASSERT_INT_EQ(n, 4);
  for (int i = 0; i < 4; i++)
    cw[i] = (float)(i + 2);

  PolyCtx *ctx = poly_ctx_new();
  PolyModel *parent = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(parent);
  int64_t s[] = {4};
  PolyTensor *x_tensor = poly_model_input(parent, "x", POLY_FLOAT32, s, 1);
  ASSERT_NOT_NULL(x_tensor);

  PolyModelInlineBinding binds[] = {{.name = "x", .tensor = x_tensor}};
  PolyModelInlineOutput outs[2];
  int n_out = 0;
  ASSERT_INT_EQ(
      poly_model_inline_entrypoint(
          parent, child, "forward", "child.", binds, 1, false, outs, 2, &n_out
      ),
      0
  );
  ASSERT_INT_EQ(n_out, 1);
  ASSERT_STR_EQ(outs[0].name, "output");
  ASSERT_NOT_NULL(outs[0].tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_logical(outs[0].tensor));
  ASSERT_NOT_NULL(poly_tensor_uop_physical(outs[0].tensor));

  PolyTensor *one = poly_tensor_const_float_by_id(
      ctx, 1.0, poly_dtype_id_by_name("float32"), poly_ctx_get_preferred_device(ctx)
  );
  PolyTensor *out_tensor = poly_tensor_alu2(ctx, POLY_OP_ADD, outs[0].tensor, one);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_INT_EQ(poly_model_output(parent, "output", out_tensor), POLY_STATUS_OK);

  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(parent, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(parent, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_copy_prefixed_weights(parent, child, "child."), 0);

  float x_data[] = {1, 1, 1, 1};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(parent, io, 1), 0);

  float *out_data = poly_model_buf_data_named(parent, "output", NULL);
  ASSERT_NOT_NULL(out_data);
  ASSERT_FLOAT_EQ(out_data[0], 3.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out_data[1], 4.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out_data[2], 5.0f, 1e-5f);
  ASSERT_FLOAT_EQ(out_data[3], 6.0f, 1e-5f);

  int child_w_idx = -1;
  for (int i = 0; i < poly_model_param_count(parent); i++)
    if (strcmp(poly_model_param_name(parent, i), "child.w") == 0) child_w_idx = i;
  ASSERT_TRUE(child_w_idx >= 0);
  ASSERT_TRUE(!poly_model_param_trainable(parent, child_w_idx));

  poly_model_free(parent);
  poly_ctx_destroy(ctx);
  poly_model_free(child);
  free(child_ir);
  PASS();
}

TEST(model, inline_computed_matrix_state_preserves_both_roots) {
  for (int saved = 0; saved < 2; saved++) {
    for (int cross_ctx = 0; cross_ctx < 2; cross_ctx++) {
      PolyCtx *ctx = poly_ctx_new();
      poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
      poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS);
      float weights[] = {1, 2, 3, 4, 5, 6};
      PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){3}, 1, POLY_DEVICE_INTERP);
      PolyTensor *host =
          poly_tensor_from_host(ctx, weights, sizeof(weights), POLY_FLOAT32, (int64_t[]){2, 3}, 2);
      PolyTensor *base = poly_tensor_to_device(ctx, host, POLY_DEVICE_INTERP);
      PolyTensor *two = poly_tensor_const_float_by_id(
          ctx, 2, poly_dtype_id_by_name("float32"), POLY_DEVICE_INTERP
      );
      PolyTensor *state = poly_tensor_alu2(ctx, POLY_OP_MUL, base, two);
      PolyTensor *y = poly_tensor_dot(ctx, state, x);
      PolyBindingSpec bindings[] = {
          {"x", POLY_ROLE_INPUT, x, 0},
          {"state", POLY_ROLE_PARAM, state, 0},
          {"y", POLY_ROLE_OUTPUT, y, 0}};
      const char *inputs[] = {"x"}, *outputs[] = {"y"};
      PolyEntrypointSpec ep = {
          .name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1};
      PolyModel *child = poly_model_from_bindings(ctx, bindings, 3, &ep, 1, NULL, NULL);
      ASSERT_NOT_NULL(child);
      if (saved) {
        int len = 0;
        uint8_t *bytes = poly_model_save_bundle_ex(child, &len, POLY_EXPORT_WEIGHTS_PARAMS);
        ASSERT_NOT_NULL(bytes);
        poly_model_free(child);
        child = poly_model_from_bundle_into(ctx, bytes, len, POLY_DEVICE_INTERP, NULL);
        free(bytes);
        ASSERT_NOT_NULL(child);
      }
      PolyCtx *dst = cross_ctx ? poly_ctx_new() : ctx;
      poly_ctx_set_preferred_device(dst, POLY_DEVICE_INTERP);
      poly_ctx_set_logical_policy(dst, POLY_LOGICAL_ALWAYS);
      PolyModel *parent = poly_model_new(dst, NULL);
      PolyTensor *input = poly_model_input(parent, "x", POLY_FLOAT32, (int64_t[]){3}, 1);
      PolyModelInlineBinding bind = {.name = "x", .tensor = input};
      PolyModelInlineOutput out[1];
      int count = 0;
      for (int wrong_dtype = 0; wrong_dtype < 2; wrong_dtype++) {
        PolyTensor *bad = poly_tensor_empty(
            dst, wrong_dtype ? POLY_INT32 : POLY_FLOAT32, (int64_t[]){wrong_dtype ? 3 : 2}, 1,
            POLY_DEVICE_INTERP
        );
        PolyModelInlineBinding invalid = {.name = "x", .tensor = bad};
        ASSERT_EQ(
            poly_model_inline_entrypoint(
                parent, child, "forward", "child.", &invalid, 1, false, out, 1, &count
            ),
            -1
        );
        ASSERT_EQ(count, 0);
        ASSERT_NOT_NULL(strstr(test_model_diagnostic(parent).message, "binding 'x'"));
        poly_tensor_release(bad);
      }
      ASSERT_EQ(
          poly_model_inline_entrypoint(
              parent, child, "forward", "child.", &bind, 1, false, out, 1, &count
          ),
          0
      );
      ASSERT_EQ(count, 1);
      PolyUOp *roots[] = {out[0].tensor->uop_logical, out[0].tensor->uop_physical};
      for (int r = 0; r < 2; r++) {
        PolyShape shape = poly_uop_max_shape_cached(dst, roots[r]);
        ASSERT_EQ(shape.ndim, 1);
        ASSERT_EQ(shape.dims[0], 2);
      }
      ASSERT_EQ(poly_model_output(parent, "y", out[0].tensor), 0);
      ASSERT_EQ(poly_model_entrypoint(parent, "forward", inputs, 1, outputs, 1, NULL), 0);
      ASSERT_EQ(poly_model_build(parent, NULL), 0);
      ASSERT_EQ(poly_model_copy_prefixed_weights(parent, child, "child."), 0);
      poly_model_free(child);
      poly_tensor_release(out[0].tensor);
      poly_tensor_release(y);
      poly_tensor_release(state);
      poly_tensor_release(two);
      poly_tensor_release(base);
      poly_tensor_release(host);
      poly_tensor_release(x);
      if (cross_ctx) poly_ctx_destroy(ctx);
      float data[] = {1, 2, 3}, actual[2];
      PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", data, POLY_FLOAT32);
      ASSERT_EQ(poly_model_forward(parent, &io, 1), 0);
      ASSERT_EQ(poly_model_read_buf_named(parent, "y", actual, sizeof(actual)), 0);
      ASSERT_FLOAT_EQ(actual[0], 28, 0);
      ASSERT_FLOAT_EQ(actual[1], 64, 0);
      poly_model_free(parent);
      poly_ctx_destroy(dst);
    }
  }
  PASS();
}

TEST(model, inline_preserves_output_shape_across_repeated_calls) {
  for (int ndim = 0; ndim <= 3; ndim++) {
    PolyCtx *ctx = poly_ctx_new();
    int64_t shape[] = {2, 3, 4};
    PolyModel *child = poly_model_new(ctx, NULL);
    PolyTensor *x = poly_model_input(child, "x", POLY_FLOAT32, shape, ndim);
    PolyTensor *weight = poly_model_param(child, "w", POLY_FLOAT32, shape, ndim);
    PolyTensor *y = poly_tensor_alu2(ctx, POLY_OP_MUL, x, weight);
    ASSERT_EQ(poly_model_output(child, "y", y), 0);
    const char *inputs[] = {"x"}, *outputs[] = {"y"};
    ASSERT_EQ(poly_model_entrypoint(child, "forward", inputs, 1, outputs, 1, NULL), 0);
    ASSERT_EQ(poly_model_build(child, NULL), 0);
    int len = 0;
    uint8_t *ir = poly_model_export_ir(child, &len);
    ASSERT_NOT_NULL(ir);
    PolyModel *loaded = poly_model_from_ir(ir, len, NULL, 0, NULL);
    ASSERT_NOT_NULL(loaded);
    for (int imported = 0; imported < 2; imported++) {
      PolyModel *parent = poly_model_new(ctx, NULL);
      PolyTensor *input = poly_model_input(parent, "x", POLY_FLOAT32, shape, ndim);
      PolyTensor *shared = poly_model_param(parent, "shared.w", POLY_FLOAT32, shape, ndim);
      PolyTensor *value = input;
      PolyModelInlineOutput out[1];
      for (int step = 0; step < 3; step++) {
        PolyModelInlineBinding bindings[] = {{"x", value}, {"w", shared}};
        int count = 0;
        ASSERT_EQ(
            poly_model_inline_entrypoint(
                parent, imported ? loaded : child, "forward", "child.", bindings, 2, false, out, 1,
                &count
            ),
            0
        );
        ASSERT_EQ(count, 1);
        value = out[0].tensor;
        PolyUOp *roots[] = {value->uop_logical, value->uop_physical};
        for (int r = 0; r < 2; r++) {
          ASSERT_EQ(poly_uop_ndim(ctx, roots[r]), ndim);
          for (int d = 0; d < ndim; d++) {
            int64_t extent = 0;
            ASSERT_EQ(poly_uop_const_i64(poly_uop_shape_dim(ctx, roots[r], d), &extent), 0);
            ASSERT_EQ(extent, shape[d]);
          }
        }
      }
      ASSERT_EQ(poly_model_output(parent, "y", value), 0);
      ASSERT_EQ(poly_model_entrypoint(parent, "forward", inputs, 1, outputs, 1, NULL), 0);
      ASSERT_EQ(poly_model_build(parent, NULL), 0);
      ASSERT_EQ(poly_model_param_count(parent), 1);
      int n = 1;
      for (int d = 0; d < ndim; d++)
        n *= (int)shape[d];
      float data[24], actual[24], weights[24];
      for (int i = 0; i < n; i++)
        data[i] = (float)(i + 1);
      for (int i = 0; i < n; i++)
        weights[i] = 2;
      ASSERT_EQ(
          poly_model_write_buf(
              parent, test_find_model_buf(parent, "shared.w"), weights, (size_t)n * sizeof(float)
          ),
          0
      );
      PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", data, POLY_FLOAT32);
      io.nbytes = (size_t)n * sizeof(float);
      int status = poly_model_forward(parent, &io, 1);
      if (status != 0)
        fprintf(
            stderr, "inline rank=%d imported=%d: %s\n", ndim, imported,
            test_model_diagnostic(parent).message
        );
      ASSERT_EQ(status, 0);
      ASSERT_EQ(
          poly_model_read_buf(
              parent, test_find_model_buf(parent, "y"), actual, (size_t)n * sizeof(float)
          ),
          0
      );
      for (int i = 0; i < n; i++)
        ASSERT_FLOAT_EQ(actual[i], 8 * data[i], 0.0);
      poly_model_free(parent);
    }
    poly_model_free(loaded);
    free(ir);
    poly_model_free(child);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(model, inline_frozen_submodel_not_updated_by_parent_train) {
  int child_ir_len = 0;
  uint8_t *child_ir = make_train_ir(4, &child_ir_len);
  PolyModel *child = poly_model_from_ir(child_ir, child_ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(child);
  float *cw = poly_model_param_data(child, 0, NULL);
  for (int i = 0; i < 4; i++)
    cw[i] = 2.0f;

  PolyCtx *ctx = poly_ctx_new();
  PolyModel *parent = poly_model_new(ctx, NULL);
  ASSERT_NOT_NULL(parent);
  int64_t s[] = {4};
  PolyTensor *x_tensor = poly_model_input(parent, "x", POLY_FLOAT32, s, 1);
  PolyTensor *target_tensor = poly_model_target(parent, "y", POLY_FLOAT32, s, 1);
  PolyTensor *head_tensor = poly_model_param(parent, "head", POLY_FLOAT32, s, 1);
  ASSERT_NOT_NULL(x_tensor);
  ASSERT_NOT_NULL(target_tensor);
  ASSERT_NOT_NULL(head_tensor);

  PolyModelInlineBinding binds[] = {{.name = "x", .tensor = x_tensor}};
  PolyModelInlineOutput outs[2];
  int n_out = 0;
  ASSERT_INT_EQ(
      poly_model_inline_entrypoint(
          parent, child, "forward", "enc.", binds, 1, false, outs, 2, &n_out
      ),
      0
  );
  ASSERT_INT_EQ(n_out, 1);
  ASSERT_NOT_NULL(outs[0].tensor);
  ASSERT_NOT_NULL(poly_tensor_uop_logical(outs[0].tensor));
  ASSERT_NOT_NULL(poly_tensor_uop_physical(outs[0].tensor));

  PolyTensor *out_tensor = poly_tensor_alu2(ctx, POLY_OP_MUL, outs[0].tensor, head_tensor);
  ASSERT_NOT_NULL(out_tensor);
  ASSERT_INT_EQ(poly_model_output(parent, "output", out_tensor), POLY_STATUS_OK);

  PolyTensor *diff = poly_tensor_alu2(ctx, POLY_OP_SUB, out_tensor, target_tensor);
  PolyTensor *sq = poly_tensor_alu2(ctx, POLY_OP_MUL, diff, diff);
  int64_t axes[] = {0};
  PolyTensor *loss_sum = poly_tensor_sum(ctx, sq, axes, 1, false);
  PolyTensor *quarter = poly_tensor_const_float_by_id(
      ctx, 0.25, poly_dtype_id_by_name("float32"), poly_ctx_get_preferred_device(ctx)
  );
  PolyTensor *loss_tensor = poly_tensor_alu2(ctx, POLY_OP_MUL, loss_sum, quarter);
  ASSERT_NOT_NULL(loss_tensor);
  ASSERT_INT_EQ(poly_model_output(parent, "loss", loss_tensor), POLY_STATUS_OK);

  const char *forward_inputs[] = {"x"};
  const char *forward_outputs[] = {"output"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(parent, "forward", forward_inputs, 1, forward_outputs, 1, NULL),
      POLY_STATUS_OK
  );
  const char *loss_inputs[] = {"x", "y"};
  const char *loss_outputs[] = {"loss"};
  PolyEntrypointOptions loss_opts = {.objective = "loss"};
  ASSERT_INT_EQ(
      poly_model_entrypoint(parent, "loss", loss_inputs, 2, loss_outputs, 1, &loss_opts),
      POLY_STATUS_OK
  );
  ASSERT_INT_EQ(poly_model_build(parent, NULL), POLY_STATUS_OK);
  ASSERT_INT_EQ(poly_model_copy_prefixed_weights(parent, child, "enc."), 0);

  for (int i = 0; i < poly_model_param_count(parent); i++) {
    float *p = poly_model_param_data(parent, i, NULL);
    if (strcmp(poly_model_param_name(parent, i), "head") == 0) {
      for (int j = 0; j < 4; j++)
        p[j] = 1.0f;
    }
  }

  float x_data[] = {1, 1, 1, 1};
  float y_data[] = {6, 6, 6, 6};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_set_optimizer(parent, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f), 0);

  float first_loss = 0.0f, last_loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(parent, NULL, io, 2, &first_loss), 0);
  for (int step = 0; step < 10; step++)
    ASSERT_INT_EQ(poly_model_train_step(parent, NULL, io, 2, &last_loss), 0);
  ASSERT_TRUE(last_loss < first_loss);

  int enc_idx = -1, head_idx = -1;
  for (int i = 0; i < poly_model_param_count(parent); i++) {
    if (strcmp(poly_model_param_name(parent, i), "enc.w") == 0) enc_idx = i;
    if (strcmp(poly_model_param_name(parent, i), "head") == 0) head_idx = i;
  }
  ASSERT_TRUE(enc_idx >= 0);
  ASSERT_TRUE(head_idx >= 0);
  ASSERT_TRUE(!poly_model_param_trainable(parent, enc_idx));
  ASSERT_TRUE(poly_model_param_trainable(parent, head_idx));

  float *enc_w = poly_model_param_data(parent, enc_idx, NULL);
  float *head_w = poly_model_param_data(parent, head_idx, NULL);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(enc_w[i], 2.0f, 1e-6f);
  ASSERT_TRUE(head_w[0] > 1.0f);

  poly_model_free(parent);
  poly_ctx_destroy(ctx);
  poly_model_free(child);
  free(child_ir);
  PASS();
}

TEST(model, null_safety) {
  ASSERT_INT_EQ(poly_model_buf_count(NULL), 0);
  ASSERT_INT_EQ(poly_model_param_count(NULL), 0);
  ASSERT_TRUE(poly_model_buf_name(NULL, 0) == NULL);
  ASSERT_TRUE(poly_model_param_name(NULL, 0) == NULL);
  ASSERT_TRUE(poly_model_param_data(NULL, 0, NULL) == NULL);
  poly_model_free(NULL); /* should not crash */
  PASS();
}

/* Phase 5: Backend-aware PolyModel tests */

TEST(model, call_basic) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  float a_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  float b_data[] = {10.0f, 20.0f, 30.0f, 40.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("a", a_data, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("b", b_data, POLY_FLOAT32)};

  /* Use poly_model_call instead of poly_model_forward */
  int ret = poly_model_call(inst, "forward", io, 2);
  ASSERT_INT_EQ(ret, 0);

  int64_t numel;
  float *out = poly_model_buf_data(inst, 2, &numel);
  ASSERT_NOT_NULL(out);
  ASSERT_TRUE(fabsf(out[0] - 11.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[1] - 22.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[2] - 33.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[3] - 44.0f) < 1e-5f);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, set_device_interp) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  /* Switch to interpreter */
  int ret = poly_model_set_device(inst, POLY_DEVICE_INTERP);
  ASSERT_INT_EQ(ret, 0);

  float a_data[] = {5.0f, 6.0f, 7.0f, 8.0f};
  float b_data[] = {100.0f, 200.0f, 300.0f, 400.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("a", a_data, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("b", b_data, POLY_FLOAT32)};

  ret = poly_model_forward(inst, io, 2);
  ASSERT_INT_EQ(ret, 0);

  int64_t numel;
  float *out = poly_model_buf_data(inst, 2, &numel);
  ASSERT_NOT_NULL(out);
  ASSERT_TRUE(fabsf(out[0] - 105.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[1] - 206.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[2] - 307.0f) < 1e-5f);
  ASSERT_TRUE(fabsf(out[3] - 408.0f) < 1e-5f);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, cpu_vs_interp_forward) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);

  /* Run on CPU */
  PolyModel *inst_cpu = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst_cpu);

  float a_data[] = {1.5f, 2.5f, 3.5f, 4.5f};
  float b_data[] = {0.1f, 0.2f, 0.3f, 0.4f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("a", a_data, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("b", b_data, POLY_FLOAT32)};

  ASSERT_INT_EQ(poly_model_forward(inst_cpu, io, 2), 0);
  int64_t numel;
  float *cpu_out = poly_model_buf_data(inst_cpu, 2, &numel);

  /* Run on INTERP */
  PolyModel *inst_interp = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst_interp);
  ASSERT_INT_EQ(poly_model_set_device(inst_interp, POLY_DEVICE_INTERP), 0);
  ASSERT_INT_EQ(poly_model_forward(inst_interp, io, 2), 0);
  float *interp_out = poly_model_buf_data(inst_interp, 2, &numel);

  /* Compare outputs */
  for (int i = 0; i < 4; i++)
    ASSERT_TRUE(fabsf(cpu_out[i] - interp_out[i]) < 1e-6f);

  poly_model_free(inst_cpu);
  poly_model_free(inst_interp);
  free(ir);
  PASS();
}

TEST(model, cpu_vs_interp_train) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32)};

  /* CPU training */
  PolyModel *inst_cpu = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst_cpu);
  {
    int64_t n;
    float *w = poly_model_param_data(inst_cpu, 0, &n);
    for (int i = 0; i < 4; i++)
      w[i] = 1.0f;
  }
  poly_model_set_optimizer(inst_cpu, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f);

  float cpu_losses[5];
  for (int s = 0; s < 5; s++) {
    ASSERT_INT_EQ(poly_model_train_step(inst_cpu, NULL, io, 2, &cpu_losses[s]), 0);
  }

  /* INTERP training */
  PolyModel *inst_interp = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst_interp);
  ASSERT_INT_EQ(poly_model_set_device(inst_interp, POLY_DEVICE_INTERP), 0);
  {
    int64_t n;
    float *w = poly_model_param_data(inst_interp, 0, &n);
    for (int i = 0; i < 4; i++)
      w[i] = 1.0f;
  }
  poly_model_set_optimizer(inst_interp, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f);

  float interp_losses[5];
  for (int s = 0; s < 5; s++) {
    ASSERT_INT_EQ(poly_model_train_step(inst_interp, NULL, io, 2, &interp_losses[s]), 0);
  }

  /* Compare loss trajectories */
  for (int s = 0; s < 5; s++)
    ASSERT_TRUE(fabsf(cpu_losses[s] - interp_losses[s]) < 1e-4f);

  /* Both should decrease */
  ASSERT_TRUE(cpu_losses[4] < cpu_losses[0]);

  poly_model_free(inst_cpu);
  poly_model_free(inst_interp);
  free(ir);
  PASS();
}

TEST(model, set_device_roundtrip) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  PolyCtx *ctx = poly_model_ctx(inst);
  PolyUOp *initial_a = poly_model_get_buffer(inst, "a");
  PolyUOp *initial_sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(ctx);
  ASSERT_NOT_NULL(initial_a);
  ASSERT_NOT_NULL(initial_sink);
  ASSERT_INT_EQ(poly_uop_retain(ctx, initial_a), 0);
  ASSERT_INT_EQ(poly_uop_retain(ctx, initial_sink), 0);
  PolyDevice initial_device = poly_uop_device(initial_a);
  ASSERT_TRUE(poly_device_can_execute(initial_device));
  ASSERT_FALSE(poly_tensor_root_has_unplaced_buffer(ctx, initial_sink));

  /* Reapplying the same uniform policy is pointer-idempotent. */
  ASSERT_INT_EQ(poly_model_set_device(inst, initial_device), 0);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "a"), initial_a);
  ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), initial_sink);

  float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
  float b[] = {10.0f, 20.0f, 30.0f, 40.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("a", a, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("b", b, POLY_FLOAT32)};
  float expected[] = {11.0f, 22.0f, 33.0f, 44.0f};
  int64_t numel;

  /* Run on CPU */
  ASSERT_INT_EQ(poly_model_forward(inst, io, 2), 0);
  float *out = poly_model_buf_data(inst, 2, &numel);
  for (int i = 0; i < 4; i++)
    ASSERT_TRUE(fabsf(out[i] - expected[i]) < 1e-5f);

  /* Switch to a distinct executable policy and run. */
  PolyDevice other_device =
      initial_device == POLY_DEVICE_INTERP ? POLY_DEVICE_CPU : POLY_DEVICE_INTERP;
  ASSERT_INT_EQ(poly_model_set_device(inst, other_device), 0);
  ASSERT_INT_EQ(poly_uop_device(poly_model_get_buffer(inst, "a")), other_device);
  ASSERT_PTR_NEQ(poly_model_get_sink(inst, "forward"), initial_sink);
  ASSERT_FALSE(poly_tensor_root_has_unplaced_buffer(ctx, poly_model_get_sink(inst, "forward")));
  ASSERT_INT_EQ(poly_model_forward(inst, io, 2), 0);
  out = poly_model_buf_data(inst, 2, &numel);
  for (int i = 0; i < 4; i++)
    ASSERT_TRUE(fabsf(out[i] - expected[i]) < 1e-5f);

  /* Returning to the original policy reconstructs the exact original graph. */
  ASSERT_INT_EQ(poly_model_set_device(inst, initial_device), 0);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "a"), initial_a);
  ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), initial_sink);
  ASSERT_INT_EQ(poly_model_forward(inst, io, 2), 0);
  out = poly_model_buf_data(inst, 2, &numel);
  for (int i = 0; i < 4; i++)
    ASSERT_TRUE(fabsf(out[i] - expected[i]) < 1e-5f);

  poly_uop_release(ctx, initial_sink);
  poly_uop_release(ctx, initial_a);
  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, set_device_name_preserves_exact_identity) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);
  PolyCtx *ctx = poly_model_ctx(inst);
  const char *names[] = {"CPU:1", "cpu:2", "CPU:0"};
  const char *canonical[] = {"CPU:1", "CPU:2", "CPU"};
  float a[] = {1, 2, 3, 4}, b[] = {10, 20, 30, 40};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("a", a, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("b", b, POLY_FLOAT32)};
  for (int d = 0; d < 3; d++) {
    ASSERT_INT_EQ(poly_model_set_device_name(inst, names[d]), 0);
    PolyUOp *buffer = poly_model_get_buffer(inst, "a");
    PolyUOp *device = poly_uop_device_uop_cached(ctx, buffer, NULL);
    ASSERT_NOT_NULL(device);
    ASSERT_STR_EQ(device->arg.str, canonical[d]);
    PolyUOp *sink = poly_model_get_sink(inst, "forward");
    ASSERT_INT_EQ(poly_uop_retain(ctx, sink), 0);
    ASSERT_INT_EQ(poly_model_set_device_name(inst, names[d]), 0);
    ASSERT_PTR_EQ(poly_model_get_buffer(inst, "a"), buffer);
    ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), sink);
    const char *invalid[] = {"CUDA:1", "CPU:bad", "AUTO", ""};
    for (int j = 0; j < 4; j++) {
      ASSERT_INT_EQ(poly_model_set_device_name(inst, invalid[j]), -1);
      ASSERT_PTR_EQ(poly_model_get_buffer(inst, "a"), buffer);
      ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), sink);
    }
    ASSERT_INT_EQ(poly_model_forward(inst, io, 2), 0);
    int64_t n;
    float *out = poly_model_buf_data(inst, 2, &n);
    ASSERT_NOT_NULL(out);
    ASSERT_INT_EQ(n, 4);
    for (int i = 0; i < 4; i++)
      ASSERT_TRUE(out[i] == a[i] + b[i]);
    poly_uop_release(ctx, sink);
  }
  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, failed_owner_root_preparation_does_not_publish_placement) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  PolyUOp *old_buffer = poly_model_get_buffer(inst, "a");
  PolyUOp *old_sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(old_buffer);
  ASSERT_NOT_NULL(old_sink);
  PolyDevice old_device = poly_uop_device(old_buffer);
  PolyDevice target = old_device == POLY_DEVICE_INTERP ? POLY_DEVICE_CPU : POLY_DEVICE_INTERP;

  poly_model_test_fail_residency_roots_after(0);
  ASSERT_INT_EQ(poly_model_set_device(inst, target), -1);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "a"), old_buffer);
  ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), old_sink);
  ASSERT_INT_EQ(poly_uop_device(poly_model_get_buffer(inst, "a")), old_device);

  float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
  float b[] = {10.0f, 20.0f, 30.0f, 40.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("a", a, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("b", b, POLY_FLOAT32),
  };
  ASSERT_INT_EQ(poly_model_forward(inst, io, 2), 0);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, failed_owner_root_preparation_does_not_publish_vag) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };
  float loss = 0.0f;
  poly_model_test_fail_residency_roots_after(0);
  ASSERT_INT_EQ(poly_model_value_and_grad(inst, "loss", io, 2, &loss), -1);
  ASSERT_FALSE(poly_model_test_has_vag(inst));

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, failed_owner_root_preparation_preserves_optimizer_and_train_state) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f), 0);

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss), 0);
  ASSERT_TRUE(poly_model_test_has_train(inst));

  poly_model_test_fail_residency_roots_after(0);
  ASSERT_INT_EQ(
      poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f), -1
  );
  ASSERT_INT_EQ(poly_model_test_optimizer_kind(inst), POLY_OPTIM_SGD);
  ASSERT_TRUE(poly_model_test_has_train(inst));

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, failed_owner_root_preparation_does_not_publish_train_state) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f), 0);

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_value_and_grad(inst, "loss", io, 2, &loss), 0);
  ASSERT_TRUE(poly_model_test_has_vag(inst));
  ASSERT_FALSE(poly_model_test_has_train(inst));

  poly_model_test_fail_residency_roots_after(0);
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss), -1);
  ASSERT_FALSE(poly_model_test_has_train(inst));

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, failed_owner_root_preparation_does_not_publish_optimizer_buffers) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(
      poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f), 0
  );

  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_value_and_grad(inst, "loss", io, 2, &loss), 0);
  int before = poly_model_buf_count(inst);

  poly_model_test_fail_residency_roots_after(0);
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss), -1);
  ASSERT_FALSE(poly_model_test_has_train(inst));
  ASSERT_INT_EQ(poly_model_buf_count(inst), before);
  for (int i = 0; i < poly_model_buf_count(inst); i++)
    ASSERT_TRUE(strncmp(poly_model_buf_name(inst, i), "optim.", 6) != 0);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, failed_owner_root_preparation_preserves_trainable_state) {
  int ir_len = 0;
  uint8_t *ir = make_train_ir(4, &ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_INT_EQ(poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f), 0);
  float x[] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[] = {3.0f, 3.0f, 3.0f, 3.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };
  float loss = 0.0f;
  ASSERT_INT_EQ(poly_model_train_step(inst, NULL, io, 2, &loss), 0);
  int w = test_find_model_buf(inst, "w");
  ASSERT_TRUE(w >= 0);
  ASSERT_TRUE(poly_model_buf_trainable(inst, w));
  ASSERT_TRUE(poly_model_test_has_vag(inst));
  ASSERT_TRUE(poly_model_test_has_train(inst));

  poly_model_test_fail_residency_roots_after(0);
  ASSERT_INT_EQ(poly_model_set_buf_trainable(inst, w, false), -1);
  ASSERT_TRUE(poly_model_buf_trainable(inst, w));
  ASSERT_TRUE(poly_model_test_has_vag(inst));
  ASSERT_TRUE(poly_model_test_has_train(inst));

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, portable_activation_starts_from_logical_and_drops_readonly_copy_history) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);

  int64_t shape[] = {4};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *to_interp = poly_tensor_to_device(ctx, x, POLY_DEVICE_INTERP);
  PolyTensor *roundtrip = poly_tensor_to_device(ctx, to_interp, POLY_DEVICE_CPU);
  PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, roundtrip);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(to_interp);
  ASSERT_NOT_NULL(roundtrip);
  ASSERT_NOT_NULL(out);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
  };
  const char *inputs[] = {"x"};
  const char *outputs[] = {"output"};
  PolyEntrypointSpec entries[] = {{
      .name = "forward",
      .inputs = inputs,
      .n_inputs = 1,
      .outputs = outputs,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 2, entries, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);

  PolyUOp *cpu_sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(cpu_sink);
  ASSERT_INT_EQ(model_count_root_op(ctx, cpu_sink, POLY_OP_COPY), 0);
  ASSERT_INT_EQ(poly_uop_device(poly_model_get_buffer(inst, "x")), POLY_DEVICE_CPU);

  ASSERT_INT_EQ(poly_model_set_device(inst, POLY_DEVICE_INTERP), 0);
  PolyUOp *interp_sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(interp_sink);
  ASSERT_PTR_NEQ(interp_sink, cpu_sink);
  ASSERT_INT_EQ(model_count_root_op(ctx, interp_sink, POLY_OP_COPY), 0);
  ASSERT_INT_EQ(poly_uop_device(poly_model_get_buffer(inst, "x")), POLY_DEVICE_INTERP);
  ASSERT_FALSE(poly_tensor_root_has_unplaced_buffer(ctx, interp_sink));

  float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int64_t numel = 0;
  float *result = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(result);
  ASSERT_INT_EQ((int)numel, 4);
  for (int i = 0; i < 4; i++)
    ASSERT_FLOAT_EQ(result[i], 2.0f * x_data[i], 1e-5f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, moved_mutation_portable_activation_fails_without_resource_identity) {
  for (int reader = 0; reader <= 1; reader++) {
    PolyCtx *ctx = poly_ctx_new();
    ASSERT_NOT_NULL(ctx);
    poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);

    int64_t shape[] = {2};
    PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
    PolyTensor *v = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
    PolyTensor *moved = poly_tensor_to_device(ctx, x, POLY_DEVICE_INTERP);
    PolyTensor *moved_v = poly_tensor_to_device(ctx, v, POLY_DEVICE_INTERP);
    ASSERT_NOT_NULL(x);
    ASSERT_NOT_NULL(v);
    ASSERT_NOT_NULL(moved);
    ASSERT_NOT_NULL(moved_v);
    PolyUOp *original = moved->uop_physical;
    if (reader) ASSERT_INT_EQ(poly_uop_retain(ctx, original), 0);
    ASSERT_PTR_EQ(poly_tensor_assign(ctx, moved, moved_v), moved);
    PolyTensor *moved_back = poly_tensor_to_device(ctx, moved, POLY_DEVICE_CPU);
    PolyTensor *out = poly_tensor_alu2(ctx, POLY_OP_ADD, x, moved_back);
    ASSERT_NOT_NULL(moved_back);
    ASSERT_NOT_NULL(out);

    PolyBindingSpec bindings[] = {
        {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
        {.name = "v", .role = POLY_ROLE_INPUT, .tensor = v},
        {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = out},
    };
    const char *inputs[] = {"x", "v"};
    const char *outputs[] = {"output"};
    PolyEntrypointSpec entries[] = {{
        .name = "forward",
        .inputs = inputs,
        .n_inputs = 2,
        .outputs = outputs,
        .n_outputs = 1,
    }};
    PolyDiagnostic error = {0};
    PolyModel *inst = poly_model_from_bindings(ctx, bindings, 3, entries, 1, NULL, &error);
    /* An observed transfer aliases the moved occurrence with x, while a
     * fresh destination has no named binding. Neither can be activated. */
    ASSERT_EQ(inst, NULL);
    ASSERT_TRUE((moved->uop_logical->src[0] == x->uop_logical) == reader);
    ASSERT_TRUE(
        strstr(
            error.message, reader ? "default placement failed"
                                  : "output 'output' references unbound storage BUFFER"
        ) != NULL
    );
    if (reader) poly_uop_release(ctx, original);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(model, module_device_map_restarts_from_logical_program) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);

  int64_t shape[] = {2};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w0 = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w1 = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *to_interp = poly_tensor_to_device(ctx, x, POLY_DEVICE_INTERP);
  PolyTensor *roundtrip = poly_tensor_to_device(ctx, to_interp, POLY_DEVICE_CPU);
  PolyTensor *hidden = poly_tensor_alu2(ctx, POLY_OP_ADD, roundtrip, w0);
  PolyTensor *output = poly_tensor_alu2(ctx, POLY_OP_MUL, hidden, w1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w0);
  ASSERT_NOT_NULL(w1);
  ASSERT_NOT_NULL(to_interp);
  ASSERT_NOT_NULL(roundtrip);
  ASSERT_NOT_NULL(hidden);
  ASSERT_NOT_NULL(output);

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "layers.0.weight", .role = POLY_ROLE_PARAM, .tensor = w0},
      {.name = "layers.1.weight", .role = POLY_ROLE_PARAM, .tensor = w1},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = output},
  };
  const char *input_names[] = {"x"};
  const char *output_names[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {{
      .name = "forward",
      .inputs = input_names,
      .n_inputs = 1,
      .outputs = output_names,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 4, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);

  PolyTensor *module0_inputs[] = {x};
  PolyTensor *module1_inputs[] = {hidden};
  PolyModelModuleSpec modules[] = {
      {.name = "layers.0", .inputs = module0_inputs, .n_inputs = 1, .output = hidden},
      {.name = "layers.1", .inputs = module1_inputs, .n_inputs = 1, .output = output},
  };
  ASSERT_INT_EQ(poly_model_define_modules(inst, modules, 2), 0);

  PolyModelDeviceMapEntry map[] = {
      {.module = "layers.0", .device = "CPU"},
      {.module = "layers.1", .device = "CPU:1"},
  };
  ASSERT_INT_EQ(poly_model_set_device_map(inst, map, 2), 0);
  PolyUOp *sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(sink);
  /* Portable placement starts from logical roots, so historical read-only
   * transports disappear and only the policy's CPU->CPU:1 boundary remains. */
  ASSERT_INT_EQ(model_count_root_op(ctx, sink, POLY_OP_COPY), 1);
  ASSERT_INT_EQ(model_count_root_op(ctx, sink, POLY_OP_STORE), 1);
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "x")), "CPU");
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "layers.1.weight")), "CPU:1");
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "output")), "CPU:1");

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, explicit_module_device_map_places_named_regions_atomically) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_CPU);

  int64_t shape[] = {2};
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w0 = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *w1 = poly_tensor_empty(ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  PolyTensor *hidden = poly_tensor_alu2(ctx, POLY_OP_ADD, x, w0);
  PolyTensor *output = poly_tensor_alu2(ctx, POLY_OP_MUL, hidden, w1);
  ASSERT_NOT_NULL(x);
  ASSERT_NOT_NULL(w0);
  ASSERT_NOT_NULL(w1);
  ASSERT_NOT_NULL(hidden);
  ASSERT_NOT_NULL(output);

  float w0_data[] = {3.0f, 4.0f};
  float w1_data[] = {2.0f, 3.0f};
  ASSERT_INT_EQ(
      poly_buffer_write(
          ctx, (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(w0)), w0_data,
          sizeof(w0_data)
      ),
      0
  );
  ASSERT_INT_EQ(
      poly_buffer_write(
          ctx, (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(w1)), w1_data,
          sizeof(w1_data)
      ),
      0
  );

  PolyBindingSpec bindings[] = {
      {.name = "x", .role = POLY_ROLE_INPUT, .tensor = x},
      {.name = "layers.0.weight", .role = POLY_ROLE_PARAM, .tensor = w0},
      {.name = "layers.1.weight", .role = POLY_ROLE_PARAM, .tensor = w1},
      {.name = "output", .role = POLY_ROLE_OUTPUT, .tensor = output},
  };
  const char *input_names[] = {"x"};
  const char *output_names[] = {"output"};
  PolyEntrypointSpec entrypoints[] = {{
      .name = "forward",
      .inputs = input_names,
      .n_inputs = 1,
      .outputs = output_names,
      .n_outputs = 1,
  }};
  PolyModel *inst = poly_model_from_bindings(ctx, bindings, 4, entrypoints, 1, NULL, NULL);
  ASSERT_NOT_NULL(inst);

  PolyTensor *module0_inputs[] = {x};
  PolyTensor *module1_inputs[] = {hidden};
  PolyModelModuleSpec modules[] = {
      {.name = "layers.0", .inputs = module0_inputs, .n_inputs = 1, .output = hidden},
      {.name = "layers.1", .inputs = module1_inputs, .n_inputs = 1, .output = output},
  };
  ASSERT_INT_EQ(poly_model_define_modules(inst, modules, 2), 0);

  /* Exact logical module boundaries are portable program metadata. Device
   * assignments are not: the imported Model must accept a newly supplied
   * policy against the restored boundaries. */
  int portable_ir_len = 0;
  uint8_t *portable_ir = poly_model_export_ir(inst, &portable_ir_len);
  int portable_weights_len = 0;
  uint8_t *portable_weights = poly_model_export_weights(inst, &portable_weights_len);
  ASSERT_NOT_NULL(portable_ir);
  ASSERT_NOT_NULL(portable_weights);
  PolyModel *restored = poly_model_from_ir(
      portable_ir, portable_ir_len, portable_weights, portable_weights_len, NULL
  );
  ASSERT_NOT_NULL(restored);
  PolyModelDeviceMapEntry restored_map[] = {
      {.module = "layers.0", .device = "CPU"},
      {.module = "layers.1", .device = "INTERP"},
  };
  ASSERT_INT_EQ(poly_model_set_device_map(restored, restored_map, 2), 0);
  float restored_x[] = {1.0f, 2.0f};
  PolyIOBinding restored_io[] = {
      POLY_IO_BINDING_ARRAY("x", restored_x, POLY_FLOAT32),
  };
  ASSERT_INT_EQ(poly_model_forward(restored, restored_io, 1), 0);
  int64_t restored_numel = 0;
  float *restored_output = poly_model_buf_data_named(restored, "output", &restored_numel);
  ASSERT_NOT_NULL(restored_output);
  ASSERT_INT_EQ(restored_numel, 2);
  ASSERT_FLOAT_EQ(restored_output[0], 8.0f, 1e-6f);
  ASSERT_FLOAT_EQ(restored_output[1], 18.0f, 1e-6f);
  poly_model_free(restored);
  free(portable_weights);
  free(portable_ir);

  /* Explicit placement is replacement from the immutable logical program, never
   * implicit composition over the current placed graph.  Pinned Tensor.to
   * composes COPY only when invoked on the previous result
   * (tinygrad/tensor.py:327-335); Model policy order is not such an
   * invocation.  Record direct uniform B before applying module policy A. */
  ASSERT_INT_EQ(poly_model_set_device(inst, POLY_DEVICE_INTERP), 0);
  PolyUOp *direct_uniform_sink = poly_model_get_sink(inst, "forward");
  PolyUOp *direct_uniform_bindings[4] = {
      poly_model_get_buffer(inst, "x"),
      poly_model_get_buffer(inst, "layers.0.weight"),
      poly_model_get_buffer(inst, "layers.1.weight"),
      poly_model_get_buffer(inst, "output"),
  };
  ASSERT_NOT_NULL(direct_uniform_sink);
  ASSERT_INT_EQ(model_count_root_op(ctx, direct_uniform_sink, POLY_OP_COPY), 0);
  ASSERT_INT_EQ(model_count_root_op(ctx, direct_uniform_sink, POLY_OP_STORE), 1);

  PolyModelDeviceMapEntry forward_map[] = {
      {.module = "layers.1", .device = "INTERP"},
      {.module = "layers.0", .device = "CPU"},
  };
  ASSERT_INT_EQ(poly_model_set_device_map(inst, forward_map, 2), 0);
  PolyUOp *forward_sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(forward_sink);
  ASSERT_INT_EQ(model_count_root_op(ctx, forward_sink, POLY_OP_COPY), 1);
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "x")), "CPU");
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "layers.0.weight")), "CPU");
  ASSERT_STR_EQ(
      poly_uop_device_name(ctx, poly_model_get_buffer(inst, "layers.1.weight")), "INTERP"
  );
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "output")), "INTERP");

  /* Pinned tinygrad lowers and executes each CALL through its own runner
   * (engine/realize.py:142-180,244-279).  The aggregate schedule device must
   * not erase the CPU -> INTERP boundary retained by explicit placement. */
  PolyVarBinding *forward_vars = NULL;
  int n_forward_vars = 0;
  PolyUOp *forward_linear =
      poly_linear_effect_sink(ctx, forward_sink, &forward_vars, &n_forward_vars);
  ASSERT_NOT_NULL(forward_linear);
  ASSERT_INT_EQ(forward_linear->n_src, 3);
  PolyUOp *forward_compiled = poly_compile_linear(ctx, forward_linear, -1);
  ASSERT_NOT_NULL(forward_compiled);
  ASSERT_INT_EQ(
      poly_uop_device_from_device_uop(
          poly_uop_device_uop_cached(ctx, poly_test_linear_call_body(forward_compiled, 0), NULL)
      ),
      POLY_DEVICE_CPU
  );
  ASSERT_INT_EQ(
      poly_uop_device_from_device_uop(
          poly_uop_device_uop_cached(ctx, poly_test_linear_call_body(forward_compiled, 1), NULL)
      ),
      POLY_DEVICE_INTERP
  );
  ASSERT_INT_EQ(
      poly_uop_device_from_device_uop(
          poly_uop_device_uop_cached(ctx, poly_test_linear_call_body(forward_compiled, 2), NULL)
      ),
      POLY_DEVICE_INTERP
  );
  free(forward_vars);

  /* A -> B must be pointer-identical to direct B because both compile from
   * the same immutable logical program.  The old mutable-template implementation
   * retained A's CPU:1 COPY here. */
  ASSERT_INT_EQ(poly_model_set_device(inst, POLY_DEVICE_INTERP), 0);
  ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), direct_uniform_sink);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "x"), direct_uniform_bindings[0]);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "layers.0.weight"), direct_uniform_bindings[1]);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "layers.1.weight"), direct_uniform_bindings[2]);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "output"), direct_uniform_bindings[3]);
  ASSERT_INT_EQ(model_count_root_op(ctx, poly_model_get_sink(inst, "forward"), POLY_OP_COPY), 0);
  ASSERT_INT_EQ(model_count_root_op(ctx, poly_model_get_sink(inst, "forward"), POLY_OP_STORE), 1);

  /* B -> A must reconstruct the exact direct A graph, not a second spelling
   * contaminated by B. */
  ASSERT_INT_EQ(poly_model_set_device_map(inst, forward_map, 2), 0);
  ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), forward_sink);

  float x_data[] = {1.0f, 2.0f};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", x_data, POLY_FLOAT32)};
  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  int64_t numel = 0;
  float *out = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_NOT_NULL(out);
  ASSERT_INT_EQ((int)numel, 2);
  ASSERT_FLOAT_EQ(out[0], 8.0f, 1e-6f);
  ASSERT_FLOAT_EQ(out[1], 18.0f, 1e-6f);

  PolyModelDeviceMapEntry incomplete[] = {
      {.module = "layers.0", .device = "CPU"},
  };
  PolyUOp *before_failed_sink = poly_model_get_sink(inst, "forward");
  PolyUOp *before_failed_bindings[4] = {
      poly_model_get_buffer(inst, "x"),
      poly_model_get_buffer(inst, "layers.0.weight"),
      poly_model_get_buffer(inst, "layers.1.weight"),
      poly_model_get_buffer(inst, "output"),
  };
  PolyDevice before_failed_preferred = poly_ctx_get_preferred_device(ctx);
  ASSERT_INT_EQ(poly_model_set_device_map(inst, incomplete, 1), -1);
  ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), before_failed_sink);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "x"), before_failed_bindings[0]);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "layers.0.weight"), before_failed_bindings[1]);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "layers.1.weight"), before_failed_bindings[2]);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "output"), before_failed_bindings[3]);
  ASSERT_EQ(poly_ctx_get_preferred_device(ctx), before_failed_preferred);

  PolyModelDeviceMapEntry unsupported_accelerator[] = {
      {.module = "layers.0", .device = "CUDA:1"},
      {.module = "layers.1", .device = "CUDA:1"},
  };
  ASSERT_INT_EQ(poly_model_set_device_map(inst, unsupported_accelerator, 2), -1);
  ASSERT_PTR_EQ(poly_model_get_sink(inst, "forward"), before_failed_sink);
  ASSERT_PTR_EQ(poly_model_get_buffer(inst, "x"), before_failed_bindings[0]);
  ASSERT_EQ(poly_ctx_get_preferred_device(ctx), before_failed_preferred);

  PolyModelDeviceMapEntry reverse_map[] = {
      {.module = "layers.0", .device = "INTERP"},
      {.module = "layers.1", .device = "CPU"},
  };
  ASSERT_INT_EQ(poly_model_set_device_map(inst, reverse_map, 2), 0);
  PolyUOp *reverse_sink = poly_model_get_sink(inst, "forward");
  ASSERT_NOT_NULL(reverse_sink);
  ASSERT_PTR_NEQ(reverse_sink, forward_sink);
  ASSERT_INT_EQ(model_count_root_op(ctx, reverse_sink, POLY_OP_COPY), 1);
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "x")), "INTERP");
  ASSERT_STR_EQ(poly_uop_device_name(ctx, poly_model_get_buffer(inst, "output")), "CPU");

  PolyVarBinding *reverse_vars = NULL;
  int n_reverse_vars = 0;
  PolyUOp *reverse_linear =
      poly_linear_effect_sink(ctx, reverse_sink, &reverse_vars, &n_reverse_vars);
  ASSERT_NOT_NULL(reverse_linear);
  ASSERT_INT_EQ(reverse_linear->n_src, 3);
  PolyUOp *reverse_compiled = poly_compile_linear(ctx, reverse_linear, -1);
  ASSERT_NOT_NULL(reverse_compiled);
  ASSERT_INT_EQ(
      poly_uop_device_from_device_uop(
          poly_uop_device_uop_cached(ctx, poly_test_linear_call_body(reverse_compiled, 0), NULL)
      ),
      POLY_DEVICE_INTERP
  );
  ASSERT_INT_EQ(
      poly_uop_device_from_device_uop(
          poly_uop_device_uop_cached(ctx, poly_test_linear_call_body(reverse_compiled, 1), NULL)
      ),
      POLY_DEVICE_CPU
  );
  ASSERT_INT_EQ(
      poly_uop_device_from_device_uop(
          poly_uop_device_uop_cached(ctx, poly_test_linear_call_body(reverse_compiled, 2), NULL)
      ),
      POLY_DEVICE_CPU
  );
  free(reverse_vars);

  ASSERT_INT_EQ(poly_model_forward(inst, io, 1), 0);
  out = poly_model_buf_data_named(inst, "output", &numel);
  ASSERT_FLOAT_EQ(out[0], 8.0f, 1e-6f);
  ASSERT_FLOAT_EQ(out[1], 18.0f, 1e-6f);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(model, set_device_unsupported) {
  int ir_len = 0;
  uint8_t *ir = make_add_ir(&ir_len);
  PolyModel *inst = poly_model_from_ir(ir, ir_len, NULL, 0, NULL);
  ASSERT_NOT_NULL(inst);

  /* CUDA: fails if not available, succeeds if available -- both are valid */
#ifdef POLY_HAS_CUDA
  if (!poly_cuda_available()) ASSERT_TRUE(poly_model_set_device(inst, POLY_DEVICE_CUDA) < 0);
#else
  ASSERT_TRUE(poly_model_set_device(inst, POLY_DEVICE_CUDA) < 0);
#endif

  /* set_device(NULL) */
  ASSERT_TRUE(poly_model_set_device(NULL, POLY_DEVICE_CPU) < 0);

  poly_model_free(inst);
  free(ir);
  PASS();
}

TEST(model, captured_dynamic_calls_preserve_symbolic_views) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS);
  PolyUOp *n = poly_uop_variable(
      ctx, "child_rows", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false
  );
  PolyUOp *m = poly_uop_variable(
      ctx, "parent_rows", poly_arg_int(1), poly_arg_int(8), POLY_WEAKINT, 1, false
  );
  PolyUOp *dims[] = {poly_uop_bind(ctx, n, 1)};
  PolyTensor *x = poly_tensor_empty_uop_by_id(
      ctx, poly_dtype_id_by_name("float32"), dims, 1, POLY_DEVICE_INTERP
  );
  PolyTensor *square = poly_tensor_square(ctx, x);
  PolyBindingSpec bindings[] = {{"x", POLY_ROLE_INPUT, x, 0}, {"y", POLY_ROLE_OUTPUT, square, 0}};
  const char *inputs[] = {"x"}, *outputs[] = {"y"};
  PolyEntrypointSpec ep = {
      .name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1};
  PolyModel *child = poly_model_from_bindings(ctx, bindings, 2, &ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(child);
  dims[0] = poly_uop_bind(ctx, m, 1);
  PolyTensor *input = poly_tensor_empty_uop_by_id(
      ctx, poly_dtype_id_by_name("float32"), dims, 1, POLY_DEVICE_INTERP
  );
  PolyTensor *twice = poly_tensor_alu2(ctx, POLY_OP_ADD, input, input);
  PolyTensorCapture *capture = poly_tensor_capture_begin(ctx);
  ASSERT_NOT_NULL(capture);
  PolyIOBinding call = {.name = "x", .tensor = twice};
  PolyTensor *result = NULL;
  ASSERT_EQ(poly_model_call_tensors(child, "forward", &call, -1, &result, 1), -1);
  ASSERT_TRUE(result == NULL);
  ASSERT_EQ(poly_model_call_tensors(child, "forward", NULL, 0, &result, 1), -1);
  ASSERT_TRUE(result == NULL);
  ASSERT_EQ(poly_model_call_tensors(child, "forward", &call, 1, &result, 1), 0);
  ASSERT_NOT_NULL(result);
  poly_tensor_capture_end(capture);
  poly_model_free(child);
  poly_tensor_release(x);
  poly_tensor_release(square);
  poly_tensor_release(twice);
  ASSERT_TRUE(poly_ctx_collect(ctx) >= 0);
  bindings[0].tensor = input;
  bindings[1].tensor = result;
  PolyModel *parent = poly_model_from_bindings(ctx, bindings, 2, &ep, 1, NULL, NULL);
  ASSERT_NOT_NULL(parent);
  poly_tensor_release(input);
  poly_tensor_release(result);
  for (int rows = 1; rows <= 8; rows++) {
    float data[8], actual[8];
    for (int i = 0; i < rows; i++)
      data[i] = (float)(i + 1);
    PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", data, POLY_FLOAT32);
    io.nbytes = (size_t)rows * sizeof(float);
    ASSERT_EQ(poly_model_call(parent, "forward", &io, 1), 0);
    ASSERT_EQ(poly_model_read_buf_named(parent, "y", actual, (size_t)rows * sizeof(float)), 0);
    for (int i = 0; i < rows; i++)
      ASSERT_FLOAT_EQ(actual[i], 4 * data[i] * data[i], 0);
  }
  poly_model_free(parent);
  poly_ctx_destroy(ctx);
  PASS();
}

static int diagnostic_partial_copy(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    void *dev_ctx
) {
  /* The destination may be device memory. Fail only after attempting the real transfer. */
  const PolyAllocator *original = dev_ctx;
  original->copy_in(dst, src, nbytes, original->dev_ctx);
  return -1;
}

TEST(model, diagnostics_partial_buffer_write_outcome) {
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *model = poly_model_new(ctx, NULL);
  int64_t shape[] = {2};
  PolyTensor *x = poly_model_input(model, "x", POLY_FLOAT32, shape, 1);
  ASSERT_EQ(poly_model_output(model, "y", x), POLY_STATUS_OK);
  const char *inputs[] = {"x"}, *outputs[] = {"y"};
  ASSERT_EQ(poly_model_entrypoint(model, "forward", inputs, 1, outputs, 1, NULL), POLY_STATUS_OK);
  ASSERT_EQ(poly_model_build(model, NULL), POLY_STATUS_OK);
  float before[] = {1, 2}, after[] = {3, 4};
  ASSERT_EQ(poly_model_write_buf_named(model, "x", before, sizeof(before)), 0);
  PolyUOp *buf = poly_model_get_buffer(model, "x");
  PolyBuffer *storage = poly_buffer_get(ctx, buf);
  ASSERT_NOT_NULL(storage);
  const PolyAllocator *original = storage->allocator;
  ASSERT_NOT_NULL(original);
  ASSERT_TRUE(original->copy_in != NULL);
  PolyDevice device = storage->device;
  PolyAllocator injected = *original;
  injected.copy_in = diagnostic_partial_copy;
  injected.dev_ctx = (void *)original;
  /* Host writes normally bypass the allocator. Exercise the driver path on every backend. */
  storage->allocator = &injected;
  if (original->host_addressable) storage->device = POLY_DEVICE_CUDA;
  int rc = poly_model_write_buf_named(model, "x", after, sizeof(after));
  PolyDiagnostic d;
  int found = poly_model_error_copy(model, &d, sizeof(d));
  storage->allocator = original;
  storage->device = device;
  float actual[2];
  int readback = poly_buffer_copyout(ctx, buf, actual, sizeof(actual));
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  ASSERT_EQ(rc, -1);
  ASSERT_EQ(readback, 0);
  ASSERT_TRUE(memcmp(actual, after, sizeof(after)) == 0);
  ASSERT_EQ(found, 1);
  ASSERT_STR_EQ(d.code, "TRANSFER_FAILED");
  ASSERT_EQ(d.outcome, 2);
  PASS();
}
