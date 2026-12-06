#include "test_harness.h"
#include "../src/loaders/onnx_loader.h"
#include "../src/core.h"
#include "../vendor/cjson/cJSON.h"

extern size_t poly_test_onnx_scatter_budget;
extern size_t poly_test_onnx_data_budget;
extern int poly_test_onnx_loop_condition_nodes;

TEST(onnx, fuzz_loop_bounds_repeated_constant_work) {
  PolyDiagnostic diagnostic = {0};
  /* The same loop with carries from named initializers and from Constant literals. */
  const char *paths[] = {
      "test/fixtures/import_fuzz/onnx-loop.onnx",
      "test/fixtures/import_fuzz/onnx-loop-literal.onnx",
      "test/fixtures/import_fuzz/onnx-loop-vector1.onnx",
      "test/fixtures/import_fuzz/onnx-loop-vector2.onnx",
      "test/fixtures/import_fuzz/onnx-loop-literal-vector.onnx",
      "test/fixtures/import_fuzz/onnx-loop-matrix.onnx"};
  for (size_t i = 0; i < sizeof(paths) / sizeof(*paths); i++) {
    FILE *file = fopen(paths[i], "rb");
    ASSERT_NOT_NULL(file);
    uint8_t bytes[1024];
    size_t size = fread(bytes, 1, sizeof(bytes), file);
    bool complete = !ferror(file) && feof(file);
    fclose(file);
    ASSERT_TRUE(complete && size > 0);
    PolyCtx *ctx = poly_ctx_new();
    poly_test_onnx_loop_condition_nodes = 0;
    PolyModel *model =
        poly_onnx_load_into(ctx, bytes, (int64_t)size, NULL, POLY_DEVICE_INTERP, &diagnostic);
    ASSERT_TRUE(model == NULL);
    ASSERT_STR_EQ(diagnostic.code, "IMPORT_PARSE");
    ASSERT_INT_EQ(ctx->n_tensors, 0);
    fprintf(stderr, "%s: condition_nodes=%d\n", paths[i], poly_test_onnx_loop_condition_nodes);
    /* The rejected file exhausts the 4096-value budget. Closed carried values
     * must not replay their entire arithmetic history at each condition read. */
    bool bounded = poly_test_onnx_loop_condition_nodes < 64;
    poly_ctx_destroy(ctx);
    ASSERT_TRUE(bounded);
  }
  PASS();
}

TEST(onnx, loop_checkpoint_data_budget_cleans_up) {
  PolyDiagnostic diagnostic = {0};
  const char *paths[] = {
      "test/fixtures/import_fuzz/onnx-loop-vector2.onnx",
      "test/fixtures/import_fuzz/onnx-loop-literal-vector.onnx"};
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_NEVER);
  for (size_t i = 0; i < sizeof(paths) / sizeof(*paths); i++) {
    FILE *file = fopen(paths[i], "rb");
    ASSERT_NOT_NULL(file);
    uint8_t bytes[1024];
    size_t size = fread(bytes, 1, sizeof(bytes), file);
    bool complete = !ferror(file) && feof(file);
    fclose(file);
    ASSERT_TRUE(complete && size > 0);
    /* Initializers fit, but retained checkpoints and readbacks exhaust this
     * shared budget before the independent value/node limits. */
    poly_test_onnx_data_budget = 128;
    PolyModel *model =
        poly_onnx_load_into(ctx, bytes, (int64_t)size, NULL, POLY_DEVICE_INTERP, &diagnostic);
    poly_test_onnx_data_budget = (size_t)1 << 30;
    ASSERT_TRUE(model == NULL);
    ASSERT_STR_EQ(diagnostic.code, "IMPORT_PARSE");
    ASSERT_TRUE(strstr(diagnostic.message, "data byte budget exceeded") != NULL);
    ASSERT_INT_EQ(ctx->n_tensors, 0);
    ASSERT_INT_EQ(poly_ctx_get_logical_policy(ctx), POLY_LOGICAL_NEVER);
  }
  FILE *file = fopen("test/fixtures/import_fuzz/onnx-loop-vector2-short.onnx", "rb");
  ASSERT_NOT_NULL(file);
  uint8_t bytes[1024];
  size_t size = fread(bytes, 1, sizeof(bytes), file);
  bool complete = !ferror(file) && feof(file);
  fclose(file);
  ASSERT_TRUE(complete && size > 0);
  /* 25 initializer bytes + three 8-byte checkpoints + three (host, buffer)
   * bool readbacks. Test the exact boundary and reuse after a rejected import. */
  for (size_t budget = 54; budget <= 55; budget++) {
    poly_test_onnx_data_budget = budget;
    PolyModel *model =
        poly_onnx_load_into(ctx, bytes, (int64_t)size, NULL, POLY_DEVICE_INTERP, &diagnostic);
    poly_test_onnx_data_budget = (size_t)1 << 30;
    bool ok = budget == 55 ? model != NULL : model == NULL;
    poly_model_free(model);
    ASSERT_TRUE(ok);
    ASSERT_INT_EQ(ctx->n_tensors, 0);
    ASSERT_INT_EQ(poly_ctx_get_logical_policy(ctx), POLY_LOGICAL_NEVER);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

static cJSON *onnx_fixture(void) {
  FILE *file = fopen("test/fixtures/onnx.json", "rb");
  if (!file) return NULL;
  if (fseek(file, 0, SEEK_END)) {
    fclose(file);
    return NULL;
  }
  long length = ftell(file);
  if (length <= 0 || fseek(file, 0, SEEK_SET)) {
    fclose(file);
    return NULL;
  }
  char *data = malloc((size_t)length);
  if (!data) {
    fclose(file);
    return NULL;
  }
  size_t n = fread(data, 1, (size_t)length, file);
  bool ok = !ferror(file) && n == (size_t)length;
  fclose(file);
  cJSON *result = ok ? cJSON_ParseWithLength(data, n) : NULL;
  free(data);
  return result;
}

static uint8_t *fixture_bytes(const char *str, size_t *size) {
  static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  uint8_t *out = malloc(strlen(str) + 1);
  if (!out) return NULL;
  unsigned acc = 0, bits = 0;
  *size = 0;
  for (; *str && *str != '='; str++) {
    const char *p = strchr(alphabet, *str);
    if (!p) {
      free(out);
      return NULL;
    }
    acc = (acc << 6) | (unsigned)(p - alphabet);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out[(*size)++] = (uint8_t)(acc >> bits);
    }
  }
  return out;
}

TEST(onnx, reference_graphs_preserve_context_and_storage) {
  cJSON *fixture = onnx_fixture();
  ASSERT_NOT_NULL(fixture);
  cJSON *cases = cJSON_GetObjectItemCaseSensitive(fixture, "cases");
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_NEVER);
  cJSON *row;
  cJSON_ArrayForEach(row, cases) {
    size_t size, external_size = 0;
    uint8_t *data = fixture_bytes(cJSON_GetObjectItem(row, "onnx")->valuestring, &size);
    ASSERT_NOT_NULL(data);
    char *dims = cJSON_PrintUnformatted(cJSON_GetObjectItem(row, "dimensions"));
    cJSON *external = cJSON_GetObjectItem(row, "external")->child;
    uint8_t *weight = external ? fixture_bytes(external->valuestring, &external_size) : NULL;
    const char *name = external ? external->string : NULL;
    const uint8_t *ptr = weight;
    int64_t length = (int64_t)external_size;
    PolyOnnxOptions options = {dims, &name, &ptr, &length, external ? 1 : 0};
    int before = ctx->n_tensors;
    bool budget_case =
        !strcmp(cJSON_GetObjectItem(row, "name")->valuestring, "scatter_nd_map_budget");
    /* Initializers 1544 + two retained materializations 3072 + maps 1024 +
     * one temporary readback 1536. Keeping both host copies must not fit. */
    if (budget_case) poly_test_onnx_scatter_budget = 7176;
    uint64_t reads_before = ctx->buffer_read_bytes;
    PolyModel *m =
        poly_onnx_load_into(ctx, data, (int64_t)size, &options, POLY_DEVICE_INTERP, NULL);
    poly_test_onnx_scatter_budget = (size_t)1 << 30;
    ASSERT_NOT_NULL(m);
    const char *case_name = cJSON_GetObjectItem(row, "name")->valuestring;
    if (!strcmp(case_name, "scatter_grid_large") || !strcmp(case_name, "scatter_computed_budget"))
      ASSERT_TRUE(ctx->buffer_read_bytes - reads_before < 4096);
    ASSERT_EQ(ctx->n_tensors, before);
    ASSERT_EQ(poly_ctx_get_logical_policy(ctx), POLY_LOGICAL_NEVER);
    memset(data, 0, size);
    free(data);
    free(weight);
    free(dims);
    PolyIOBinding io[128];
    float *inputs[128];
    int ni = 0;
    cJSON *input, *output;
    cJSON_ArrayForEach(input, cJSON_GetObjectItem(row, "inputs")) {
      ASSERT_TRUE(ni < 128);
      cJSON *values = cJSON_GetObjectItem(input, "values");
      int n = cJSON_GetArraySize(values);
      inputs[ni] = malloc((size_t)n * sizeof(float));
      ASSERT_NOT_NULL(inputs[ni]);
      for (int i = 0; i < n; i++)
        inputs[ni][i] = (float)cJSON_GetArrayItem(values, i)->valuedouble;
      io[ni] =
          POLY_IO_BINDING_BYTES(input->string, inputs[ni], (size_t)n * sizeof(float), POLY_FLOAT32);
      ni++;
    }
    ASSERT_EQ(poly_model_call(m, "forward", io, ni), 0);
    for (int i = 0; i < ni; i++)
      free(inputs[i]);
    cJSON_ArrayForEach(output, cJSON_GetObjectItem(row, "outputs")) {
      cJSON *values = cJSON_GetObjectItem(output, "values");
      int n = cJSON_GetArraySize(values);
      float *y = malloc((size_t)n * sizeof(float));
      ASSERT_NOT_NULL(y);
      ASSERT_EQ(poly_model_read_buf_named(m, output->string, y, (size_t)n * sizeof(float)), 0);
      for (int i = 0; i < n; i++) {
        if (!(fabsf(y[i] - (float)cJSON_GetArrayItem(values, i)->valuedouble) <= 2e-5f))
          fprintf(
              stderr, "ONNX fixture %s, output %s[%d]\n",
              cJSON_GetObjectItem(row, "name")->valuestring, output->string, i
          );
        ASSERT_FLOAT_EQ(y[i], cJSON_GetArrayItem(values, i)->valuedouble, 2e-5);
      }
      free(y);
    }
    /* Imported graphs use normal logical arithmetic/reduction roots, never an
     * opaque foreign execution node or retained protobuf interpreter. */
    int count = 0;
    PolyUOp *sink = poly_model_get_sink(m, "forward");
    PolyUOp **nodes = poly_uop_toposort(ctx, sink, &count);
    ASSERT_TRUE(count > 0);
    int reductions = 0, selections = 0;
    for (int i = 0; i < count; i++) {
      ASSERT_TRUE(nodes[i]->op != POLY_OP_CUSTOM);
      if (nodes[i]->op == POLY_OP_REDUCE) reductions++;
      if (nodes[i]->op == POLY_OP_WHERE) selections++;
    }
    if (!strcmp(cJSON_GetObjectItem(row, "name")->valuestring, "mlp")) {
      ASSERT_EQ(reductions, 2);
      ASSERT_EQ(selections, 1);
    }
    if (!strncmp(cJSON_GetObjectItem(row, "name")->valuestring, "if_", 3))
      ASSERT_EQ(selections, 1); /* Tinygrad If selects equal-shaped branch values with WHERE. */
    const char *fixture_name = cJSON_GetObjectItem(row, "name")->valuestring;
    if (!strcmp(fixture_name, "scatter_computed_budget")) {
      /* Follow the output through views to its sum and the staged scatter selection. */
      ASSERT_TRUE(sink->n_src == 1 && sink->src[0]->op == POLY_OP_STORE);
      PolyUOp *store = sink->src[0];
      ASSERT_EQ(store->n_src, 2);
      PolyUOp *sum = poly_uop_base(store->src[1]);
      ASSERT_TRUE(sum && sum->op == POLY_OP_REDUCE && sum->n_src == 1);
      ASSERT_TRUE(sum->arg.kind == POLY_ARG_REDUCE && sum->arg.reduce.op == POLY_OP_ADD);
      PolyUOp *scatter = poly_uop_base(sum->src[0]);
      ASSERT_TRUE(scatter && scatter->op == POLY_OP_CONTIGUOUS && scatter->n_src == 1);
      PolyUOp *selection = poly_uop_base(scatter->src[0]);
      ASSERT_TRUE(selection && selection->op == POLY_OP_WHERE && selection->n_src == 3);
      /* The selected update is guarded by a live, staged last-row map. A
       * final CONTIGUOUS alone still leaves an unbounded overwrite shader. */
      int parents = 0;
      PolyUOp **deps = poly_uop_toposort_alloc(ctx, selection->src[0], &parents);
      bool last_write = false;
      for (int j = 0; deps && j < parents; j++) {
        PolyUOp *node = deps[j];
        if (node->op != POLY_OP_CONTIGUOUS || node->n_src != 1) continue;
        PolyUOp *r = poly_uop_base(node->src[0]);
        if (r && r->op == POLY_OP_REDUCE && r->arg.kind == POLY_ARG_REDUCE &&
            r->arg.reduce.op == POLY_OP_MAX && poly_dtype_eq(r->dtype, POLY_INT32))
          last_write = true;
      }
      free(deps);
      ASSERT_TRUE(last_write);
    }
    if (!strncmp(fixture_name, "scatter_grid_", 13) && strcmp(fixture_name, "scatter_grid_large"))
      ASSERT_EQ(reductions, 0); /* Grid writes must not construct one-hot gather reductions. */
    int maps = 0;
    for (int i = 0; i < poly_model_buf_count(m); i++)
      if (!strncmp(poly_model_buf_name(m, i), "%onnx_scatter_", 14)) maps++;
    if (!strcmp(fixture_name, "scatter_nd_constant_grid")) {
      ASSERT_EQ(maps, 1);
      ASSERT_TRUE(count < 150);
      ASSERT_TRUE(selections <= 3);
    }
    if (budget_case) ASSERT_EQ(maps, 2);
    if (!strncmp(fixture_name, "scatter_pair_", 13))
      ASSERT_EQ(maps, strstr(fixture_name, "_constant") ? 1 : 0);
    if (!strcmp(fixture_name, "scatter_nd_constant_range") ||
        !strncmp(fixture_name, "scatter_grid_", 13) ||
        !strcmp(fixture_name, "scatter_computed_budget"))
      ASSERT_EQ(maps, 0);
    if (!strcmp(fixture_name, "scatter_nd_duplicate_overwrite") ||
        !strcmp(fixture_name, "scatter_nd_add") || !strcmp(fixture_name, "scatter_nd_mul") ||
        !strcmp(fixture_name, "scatter_nd_min") || !strcmp(fixture_name, "scatter_nd_max") ||
        !strcmp(fixture_name, "scatter_nd_batched_indices"))
      ASSERT_EQ(maps, 0);
    if (!strcmp(fixture_name, "scalar_constants")) {
      int powers = 0;
      for (int i = 0; i < count; i++)
        if (nodes[i]->op == POLY_OP_POW) {
          ASSERT_EQ(nodes[i]->src[1]->op, POLY_OP_CONST);
          ASSERT_FLOAT_EQ(nodes[i]->src[1]->arg.f, 2.0, 0);
          powers++;
        }
      ASSERT_TRUE(powers > 0);
      ASSERT_EQ(poly_model_param_count(m), 1); /* Only the mutable scalar weight. */
    }
    if (!strcmp(fixture_name, "attention_mode_0"))
      ASSERT_EQ(reductions, 4); /* QK, softmax max/sum, and probability @ V. */
    if (!strncmp(fixture_name, "rms_", 4)) ASSERT_EQ(reductions, 1);
    if (!strncmp(fixture_name, "rotary_", 7))
      /* Tinygrad advanced indexing adds three reductions for cache lookup. */
      ASSERT_EQ(reductions, !strcmp(fixture_name, "rotary_preselected_cache") ? 0 : 3);
    poly_model_free(m);
  }
  poly_ctx_destroy(ctx);
  cJSON_Delete(fixture);
}

TEST(onnx, grid_scatter_stages_output_before_convolution) {
  cJSON *fixture = onnx_fixture();
  ASSERT_NOT_NULL(fixture);
  cJSON *row, *match = NULL;
  cJSON_ArrayForEach(row, cJSON_GetObjectItem(fixture, "cases")) {
    if (!strcmp(cJSON_GetObjectItem(row, "name")->valuestring, "scatter_dilated_conv")) match = row;
  }
  ASSERT_NOT_NULL(match);
  size_t size;
  uint8_t *data = fixture_bytes(cJSON_GetObjectItem(match, "onnx")->valuestring, &size);
  PolyCtx *ctx = poly_ctx_new();
  PolyModel *m = poly_onnx_load_into(ctx, data, (int64_t)size, NULL, POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(m);
  int count = 0;
  PolyUOp **nodes = poly_uop_toposort(ctx, poly_model_get_sink(m, "forward"), &count);
  bool staged_scatter = false;
  for (int i = 0; i < count; i++)
    if (nodes[i]->op == POLY_OP_CONTIGUOUS && nodes[i]->n_src > 0 &&
        nodes[i]->src[0]->op == POLY_OP_WHERE)
      staged_scatter = true;
  /* Stage the selected, dilated value, not only the update expression:
   * otherwise the following convolution repeats padding/select work. */
  poly_model_free(m);
  poly_ctx_destroy(ctx);
  free(data);
  cJSON_Delete(fixture);
  ASSERT_TRUE(staged_scatter);
}

TEST(onnx, truncated_proto_and_varints_fail_without_leaking_handles) {
  PolyDiagnostic diagnostic = {0};
  cJSON *fixture = onnx_fixture();
  ASSERT_NOT_NULL(fixture);
  cJSON *row = cJSON_GetArrayItem(cJSON_GetObjectItem(fixture, "cases"), 0);
  size_t size;
  uint8_t *data = fixture_bytes(cJSON_GetObjectItem(row, "onnx")->valuestring, &size);
  ASSERT_NOT_NULL(data);
  PolyCtx *ctx = poly_ctx_new();
  PolyOnnxOptions options = {.dimensions_json = "{\"batch\":2}"};
  for (size_t n = 0; n < size; n++) {
    ASSERT_TRUE(
        poly_onnx_load_into(ctx, data, (int64_t)n, &options, POLY_DEVICE_INTERP, &diagnostic) ==
        NULL
    );
    ASSERT_TRUE(diagnostic.severity == 2);
    ASSERT_EQ(ctx->n_tensors, 0);
  }
  const uint8_t invalid[] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01};
  ASSERT_TRUE(
      poly_onnx_load_into(ctx, invalid, sizeof(invalid), NULL, POLY_DEVICE_INTERP, &diagnostic) ==
      NULL
  );
  poly_ctx_destroy(ctx);
  free(data);
  cJSON_Delete(fixture);
}
