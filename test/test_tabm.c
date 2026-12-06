/*
 * test_tabm.c -- Tests for TabM (BatchEnsemble MLP) builder
 */

#include "test_harness.h"
#include "../src/models/models.h"
#include "../src/model.h"
#include "../src/ctx.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>

/* Specs */

static const char *simple_tabm_spec =
    "{\"layers\":[2,4,1],\"activation\":\"relu\","
    "\"loss\":\"mse\",\"batch_size\":1,\"seed\":42,\"n_ensemble\":4}";

static const char *ce_tabm_spec =
    "{\"layers\":[2,4,3],\"activation\":\"relu\","
    "\"loss\":\"cross_entropy\",\"batch_size\":1,\"seed\":42,\"n_ensemble\":4}";

/* Tests */

TEST(tabm, captured_dropout_embeddings_lifetime) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  const char *spec =
      "{\"layers\":[2,4,1],\"n_ensemble\":2,\"batch_size\":4,\"seed\":123,"
      "\"loss\":\"mse\",\"dropout\":0.5,\"num_embeddings\":{\"type\":\"piecewise_linear\","
      "\"d_embedding\":3,\"bins\":[[-1,0,2],[0,2]]}}";
  PolyModel *a = poly_model_from_config(ctx, "tabm", spec, strlen(spec), POLY_DEVICE_INTERP, NULL);
  PolyModel *b = poly_model_from_config(ctx, "tabm", spec, strlen(spec), POLY_DEVICE_INTERP, NULL);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  ASSERT_INT_EQ(poly_model_set_optimizer(a, POLY_OPTIM_ADAM, .01f, .9f, .95f, 1e-8f, 0), 0);
  ASSERT_INT_EQ(poly_model_set_optimizer(b, POLY_OPTIM_ADAM, .01f, .9f, .95f, 1e-8f, 0), 0);
  float x[] = {-2, -.5, .3, 1, 3, 4, .7, .3}, y[] = {0, 0, 0, 0};
  int sizes[] = {4, 1, 3};
  for (int step = 0; step < 3; step++) {
    int n = sizes[step];
    PolyIOBinding io[] = {
        {.name = "x",
         .data = x,
         .nbytes = (size_t)n * 2 * sizeof(float),
         .dtype_id = poly_dtype_id_by_name("float32"),
         .shape = (int64_t[]){n, 2},
         .ndim = 2},
        {.name = "y",
         .data = y,
         .nbytes = (size_t)n * sizeof(float),
         .dtype_id = poly_dtype_id_by_name("float32"),
         .shape = (int64_t[]){n, 1},
         .ndim = 2},
    };
    float la, lb;
    ASSERT_INT_EQ(poly_model_train_step(a, "loss", io, 2, &la), 0);
    ASSERT_INT_EQ(poly_model_train_step(b, "loss", io, 2, &lb), 0);
    ASSERT_FLOAT_EQ(la, lb, 0);
    ASSERT_INT_EQ(poly_model_forward(a, io, 1), 0);
    ASSERT_INT_EQ(poly_model_forward(b, io, 1), 0);
    float out_a[4], out_b[4];
    ASSERT_INT_EQ(poly_model_read_buf_named(a, "output", out_a, (size_t)n * sizeof(float)), 0);
    ASSERT_INT_EQ(poly_model_read_buf_named(b, "output", out_b, (size_t)n * sizeof(float)), 0);
    ASSERT_INT_EQ(memcmp(out_a, out_b, (size_t)n * sizeof(float)), 0);
  }
  poly_model_free(a);
  poly_model_free(b);
  const char *bad = "{\"layers\":[2,4,1],\"loss\":\"mse\",\"dropout\":0.5,"
                    "\"num_embeddings\":{\"type\":\"piecewise_linear\",\"d_embedding\":3,\"bins\":["
                    "[0,0],[0,1]]}}";
  ASSERT_TRUE(
      poly_model_from_config(ctx, "tabm", bad, strlen(bad), POLY_DEVICE_INTERP, NULL) == NULL
  );
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(tabm, create_simple) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);

  /* One BatchEnsemble block plus an independent weight/bias head. */
  ASSERT_INT_EQ(poly_model_param_count(inst), 6);

  /* Check param names */
  ASSERT_STR_EQ(poly_model_param_name(inst, 0), "layers.0.weight");
  ASSERT_STR_EQ(poly_model_param_name(inst, 1), "layers.0.r");
  ASSERT_STR_EQ(poly_model_param_name(inst, 2), "layers.0.s");
  ASSERT_STR_EQ(poly_model_param_name(inst, 3), "layers.0.b");
  ASSERT_STR_EQ(poly_model_param_name(inst, 4), "output.weight");
  ASSERT_STR_EQ(poly_model_param_name(inst, 5), "output.bias");

  /* Check param shapes */
  int64_t shape[8];
  int ndim;

  /* layers.0.weight: (4, 2) */
  ndim = poly_model_param_shape(inst, 0, shape, 8);
  ASSERT_INT_EQ(ndim, 2);
  ASSERT_INT_EQ((int)shape[0], 4);
  ASSERT_INT_EQ((int)shape[1], 2);

  /* layers.0.r: (4, 2) -- k=4, in_dim=2 */
  ndim = poly_model_param_shape(inst, 1, shape, 8);
  ASSERT_INT_EQ(ndim, 2);
  ASSERT_INT_EQ((int)shape[0], 4); /* k */
  ASSERT_INT_EQ((int)shape[1], 2); /* in_dim */

  /* layers.0.s: (4, 4) -- k=4, out_dim=4 */
  ndim = poly_model_param_shape(inst, 2, shape, 8);
  ASSERT_INT_EQ(ndim, 2);
  ASSERT_INT_EQ((int)shape[0], 4); /* k */
  ASSERT_INT_EQ((int)shape[1], 4); /* out_dim */

  /* layers.0.b: (4, 4) -- k=4, out_dim=4 */
  ndim = poly_model_param_shape(inst, 3, shape, 8);
  ASSERT_INT_EQ(ndim, 2);
  ASSERT_INT_EQ((int)shape[0], 4); /* k */
  ASSERT_INT_EQ((int)shape[1], 4); /* out_dim */

  poly_model_free(inst);
  PASS();
}

TEST(tabm, staged_builder_does_not_use_ctx_registry) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);
  poly_model_free(inst);
  PASS();
}

TEST(tabm, init_values) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);

  /* First-block signs break member symmetry. */
  int64_t numel;
  float *r = poly_model_param_data(inst, 1, &numel);
  ASSERT_NOT_NULL(r);
  for (int64_t i = 0; i < numel; i++)
    ASSERT_TRUE(r[i] == 1.0f || r[i] == -1.0f);
  ASSERT_TRUE(memcmp(r, r + 2, 2 * sizeof(float)) != 0);

  /* s should be initialized to ones */
  float *s = poly_model_param_data(inst, 2, &numel);
  ASSERT_NOT_NULL(s);
  for (int64_t i = 0; i < numel; i++)
    ASSERT_TRUE(s[i] == 1.0f);

  /* Hidden biases start equal across members, within the Linear bound. */
  float *b = poly_model_param_data(inst, 3, &numel);
  ASSERT_NOT_NULL(b);
  for (int64_t i = 0; i < numel; i++)
    ASSERT_TRUE(b[i] == b[i % 4] && fabsf(b[i]) <= 1.0f / sqrtf(2));

  /* weight should have Kaiming init (bounded) */
  float *w = poly_model_param_data(inst, 0, &numel);
  float bound = 1.0f / sqrtf(2.0f); /* fan_in = 2 */
  for (int64_t i = 0; i < numel; i++)
    ASSERT_TRUE(w[i] >= -bound && w[i] <= bound);

  poly_model_free(inst);
  PASS();
}

TEST(tabm, deterministic_init) {
  PolyModel *inst1 = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  PolyModel *inst2 = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst1);
  ASSERT_NOT_NULL(inst2);

  int64_t numel1, numel2;
  float *w1 = poly_model_param_data(inst1, 0, &numel1);
  float *w2 = poly_model_param_data(inst2, 0, &numel2);
  ASSERT_INT_EQ((int)numel1, (int)numel2);

  for (int64_t i = 0; i < numel1; i++)
    ASSERT_TRUE(w1[i] == w2[i]);

  poly_model_free(inst1);
  poly_model_free(inst2);
  PASS();
}

TEST(tabm, forward_produces_output) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);

  float x[] = {1.0f, 2.0f};
  PolyIOBinding inputs[] = {POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32)};

  int ret = poly_model_forward(inst, inputs, 1);
  ASSERT_INT_EQ(ret, 0);

  /* Find output buffer */
  int n_bufs = poly_model_buf_count(inst);
  int found_output = 0;
  for (int i = 0; i < n_bufs; i++) {
    if (strcmp(poly_model_buf_name(inst, i), "output") == 0) {
      int64_t numel;
      float *out = poly_model_buf_data(inst, i, &numel);
      ASSERT_NOT_NULL(out);
      ASSERT_INT_EQ((int)numel, 1); /* batch=1, out_dim=1 */
      ASSERT_TRUE(isfinite(out[0]));
      found_output = 1;
      break;
    }
  }
  ASSERT_TRUE(found_output);

  poly_model_free(inst);
  PASS();
}

TEST(tabm, forward_deterministic) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);

  float x[] = {1.0f, 2.0f};
  PolyIOBinding inputs[] = {POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32)};

  poly_model_forward(inst, inputs, 1);
  float out1 = 0.0f;
  int n_bufs = poly_model_buf_count(inst);
  for (int i = 0; i < n_bufs; i++) {
    if (strcmp(poly_model_buf_name(inst, i), "output") == 0) {
      int64_t numel;
      float *out = poly_model_buf_data(inst, i, &numel);
      out1 = out[0];
      break;
    }
  }

  poly_model_forward(inst, inputs, 1);
  float out2 = 0.0f;
  for (int i = 0; i < n_bufs; i++) {
    if (strcmp(poly_model_buf_name(inst, i), "output") == 0) {
      int64_t numel;
      float *out = poly_model_buf_data(inst, i, &numel);
      out2 = out[0];
      break;
    }
  }

  ASSERT_TRUE(out1 == out2);

  poly_model_free(inst);
  PASS();
}

TEST(tabm, train_mse_loss_decreases) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);

  poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f);

  float x[] = {1.0f, 2.0f};
  float y[] = {5.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };

  float first_loss = -1.0f;
  float last_loss = 1e10f;
  for (int step = 0; step < 100; step++) {
    float loss;
    int ret = poly_model_train_step(inst, NULL, io, 2, &loss);
    ASSERT_INT_EQ(ret, 0);
    ASSERT_TRUE(isfinite(loss));
    if (step == 0) first_loss = loss;
    last_loss = loss;
  }

  ASSERT_TRUE(last_loss < first_loss);

  poly_model_free(inst);
  PASS();
}

TEST(tabm, train_cross_entropy_loss_decreases) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", ce_tabm_spec, (int)strlen(ce_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);

  poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f);

  float x[] = {1.0f, 0.0f};
  float y[] = {0.0f, 1.0f, 0.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32),
      POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32),
  };

  float first_loss = -1.0f;
  float last_loss = 1e10f;
  for (int step = 0; step < 100; step++) {
    float loss;
    int ret = poly_model_train_step(inst, NULL, io, 2, &loss);
    ASSERT_INT_EQ(ret, 0);
    ASSERT_TRUE(isfinite(loss));
    if (step == 0) first_loss = loss;
    last_loss = loss;
  }

  ASSERT_TRUE(last_loss < first_loss);

  poly_model_free(inst);
  PASS();
}

TEST(tabm, save_load_roundtrip) {
  PolyModel *inst = poly_model_from_config(
      NULL, "tabm", simple_tabm_spec, (int)strlen(simple_tabm_spec), POLY_DEVICE_AUTO, NULL
  );
  ASSERT_NOT_NULL(inst);

  /* Run a few training steps */
  poly_model_set_optimizer(inst, POLY_OPTIM_SGD, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f);
  float x[] = {1.0f, 2.0f};
  float y[] = {5.0f};
  PolyIOBinding io[] = {
      POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32), POLY_IO_BINDING_ARRAY("y", y, POLY_FLOAT32)};
  for (int i = 0; i < 10; i++) {
    float loss;
    poly_model_train_step(inst, NULL, io, 2, &loss);
  }

  /* Forward to get prediction before save */
  PolyIOBinding fwd[] = {POLY_IO_BINDING_ARRAY("x", x, POLY_FLOAT32)};
  poly_model_forward(inst, fwd, 1);
  float pred_before = 0.0f;
  int n_bufs = poly_model_buf_count(inst);
  for (int i = 0; i < n_bufs; i++) {
    if (strcmp(poly_model_buf_name(inst, i), "output") == 0) {
      int64_t numel;
      float *out = poly_model_buf_data(inst, i, &numel);
      pred_before = out[0];
      break;
    }
  }

  /* Export IR + weights */
  int ir_len = 0, w_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights(inst, &w_len);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);
  ASSERT_TRUE(ir_len > 0);
  ASSERT_TRUE(w_len > 0);

  /* Reload */
  PolyModel *inst2 = poly_model_from_ir(ir, ir_len, weights, w_len, NULL);
  ASSERT_NOT_NULL(inst2);

  /* Forward on reloaded */
  poly_model_forward(inst2, fwd, 1);
  float pred_after = 0.0f;
  int n_bufs2 = poly_model_buf_count(inst2);
  for (int i = 0; i < n_bufs2; i++) {
    if (strcmp(poly_model_buf_name(inst2, i), "output") == 0) {
      int64_t numel;
      float *out = poly_model_buf_data(inst2, i, &numel);
      pred_after = out[0];
      break;
    }
  }

  /* Predictions should match */
  float diff = fabsf(pred_before - pred_after);
  ASSERT_TRUE(diff < 1e-6f);

  free(ir);
  free(weights);
  poly_model_free(inst);
  poly_model_free(inst2);
  PASS();
}

TEST(tabm, null_and_invalid) {
  ASSERT_TRUE(poly_model_from_config(NULL, "tabm", NULL, 0, POLY_DEVICE_AUTO, NULL) == NULL);
  ASSERT_TRUE(poly_model_from_config(NULL, "tabm", "{}", 2, POLY_DEVICE_AUTO, NULL) == NULL);

  const char *no_layers = "{\"activation\":\"relu\",\"n_ensemble\":4}";
  ASSERT_TRUE(
      poly_model_from_config(
          NULL, "tabm", no_layers, (int)strlen(no_layers), POLY_DEVICE_AUTO, NULL
      ) == NULL
  );

  const char *one_layer = "{\"layers\":[4],\"n_ensemble\":4}";
  ASSERT_TRUE(
      poly_model_from_config(
          NULL, "tabm", one_layer, (int)strlen(one_layer), POLY_DEVICE_AUTO, NULL
      ) == NULL
  );

  PASS();
}
