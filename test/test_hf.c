/*
 * test_hf.c -- Tests for HuggingFace model loading infrastructure
 *
 * Covers: multi-dtype safetensors, PolyModelConfig, GPT-2 builder,
 *         HF loader, poly_uop_gather, poly_layernorm, poly_linear.
 */

#include "test_harness.h"
#include "../src/safetensors.h"
#include "../src/bundle.h"
#include "../src/models/models.h"
#include "../src/models/qwen3.h"
#include "../src/nn/nn.h"
#include "../src/frontend.h"
#include "../src/codegen/codegen.h"
#include "../src/engine/schedule.h"
#include "../src/loaders/hf_decode.h"
#include "../src/loaders/gguf_decode.h"
#include "../src/core.h"
#include "../src/loaders/bind.h"
#include "../src/models/registry.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>

TEST(hf, incremental_delivery_publication_and_abort) {
  const char *config = "{\"model_type\":\"gpt2\",\"n_embd\":8,\"n_head\":2,\"n_layer\":1,\"vocab_"
                       "size\":16,\"n_positions\":4}";
  PolyCtx *ctx = poly_ctx_new();
  PolyDiagnostic error = {0};
  PolyModel *template =
      poly_model_from_config(ctx, "GPT2", config, strlen(config), POLY_DEVICE_INTERP, &error);
  ASSERT_NOT_NULL(template);
  PolySafetensorEntry entries[32] = {0};
  int64_t shapes[32][8];
  float data[4096];
  for (int i = 0; i < 4096; i++)
    data[i] = 1;
  int count = 0;
  for (int i = 0; i < poly_model_buf_count(template); i++) {
    if (poly_model_buf_role(template, i) != POLY_ROLE_PARAM) continue;
    ASSERT_TRUE(count < 32);
    int ndim = poly_model_buf_shape(template, i, shapes[count], 8);
    const char *name = poly_model_buf_name(template, i);
    if (ndim == 2 && (strstr(name, "c_attn.weight") || strstr(name, "c_proj.weight") ||
                      strstr(name, "c_fc.weight"))) {
      int64_t tmp = shapes[count][0];
      shapes[count][0] = shapes[count][1];
      shapes[count][1] = tmp;
    }
    entries[count] = (PolySafetensorEntry){name, data, shapes[count], ndim, POLY_ST_F32};
    ASSERT_TRUE(poly_model_buf_nbytes(template, i) <= sizeof(data));
    count++;
  }
  int size = 0;
  uint8_t *bytes = poly_safetensors_encode(entries, count, NULL, &size);
  ASSERT_NOT_NULL(bytes);
  poly_model_free(template);
  uint64_t header = 8;
  for (int i = 0; i < 8; i++)
    header += (uint64_t)bytes[i] << (8 * i);
  for (int abort_after = 0; abort_after < 3; abort_after++) {
    PolyHfImport *s = poly_hf_import_new(ctx, config, 1, 4, POLY_DEVICE_INTERP, NULL);
    ASSERT_NOT_NULL(s);
    ASSERT_EQ(poly_hf_import_add_file(s, bytes, (int)header, size), 0);
    ASSERT_EQ(poly_hf_import_build(s), 0);
    int fed = 0;
    const char *request;
    while ((request = poly_hf_import_request(s))) {
      if (abort_after < 2 && fed == abort_after) break;
      cJSON *j = cJSON_Parse(request);
      ASSERT_NOT_NULL(j);
      size_t offset = cJSON_GetObjectItem(j, "offset")->valuedouble;
      size_t length = cJSON_GetObjectItem(j, "length")->valuedouble;
      cJSON_Delete(j);
      ASSERT_TRUE(offset <= (size_t)size && length <= (size_t)size - offset);
      ASSERT_EQ(poly_hf_import_feed(s, bytes + offset, length), 0);
      fed++;
    }
    PolyModel *model = poly_hf_import_finish(s);
    if (abort_after < 2)
      ASSERT_EQ(model, NULL);
    else
      ASSERT_NOT_NULL(model);
    poly_hf_import_free(s);
    if (model) {
      int length = 0;
      uint8_t *bundle = poly_model_save_bundle(model, &length);
      ASSERT_NOT_NULL(bundle);
      free(bundle);
      poly_model_free(model);
    }
  }
  free(bytes);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, qwen35_config_ownership_and_required_weights) {
  const char *config =
      "{\"hidden_size\":16,\"intermediate_size\":32,\"vocab_size\":32,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
      "\"head_dim\":8,\"linear_num_key_heads\":1,\"linear_num_value_heads\":2,"
      "\"linear_key_head_dim\":4,\"linear_value_head_dim\":4,\"linear_conv_kernel_dim\":3,"
      "\"layer_types\":[\"linear_attention\",\"full_attention\"],\"max_seq_len\":2,"
      "\"rope_parameters\":{\"rope_type\":\"default\",\"partial_rotary_factor\":0.5}}";
  PolyCtx *ctx = poly_ctx_new();
  PolyDiagnostic err = {0};
  PolyModel *m = poly_model_from_config(
      ctx, "Qwen35Text", config, (int)strlen(config), POLY_DEVICE_INTERP, &err
  );
  ASSERT_NOT_NULL(m);
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "forward"), 3);
  ASSERT_INT_EQ(poly_model_entrypoint_output_count(m, "forward"), 1);
  int size = 0;
  ASSERT_TRUE(poly_model_save_bundle(m, &size) == NULL);
  ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "not initialized") != NULL);
  int parameters = 0;
  for (int i = 0; i < poly_model_buf_count(m); i++)
    parameters += poly_model_buf_role(m, i) == POLY_ROLE_PARAM;
  poly_model_free(m);
  char cached[1024];
  snprintf(cached, sizeof(cached), "%.*s,\"cache_capacity\":8}", (int)strlen(config) - 1, config);
  m = poly_model_from_config(
      ctx, "Qwen35Text", cached, (int)strlen(cached), POLY_DEVICE_INTERP, &err
  );
  ASSERT_NOT_NULL(m);
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  int cached_parameters = 0;
  for (int i = 0; i < poly_model_buf_count(m); i++)
    cached_parameters += poly_model_buf_role(m, i) == POLY_ROLE_PARAM;
  ASSERT_INT_EQ(cached_parameters, parameters);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "prefill"), 1);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "decode"), 1);
  ASSERT_INT_EQ(poly_model_control_count(m, "prefill"), 1);
  ASSERT_INT_EQ(poly_model_control_count(m, "decode"), 1);
  poly_model_free(m);
  char composite[1536];
  snprintf(
      composite, sizeof(composite),
      "{\"text_config\":%s,\"vision_config\":{},\"modalities\":[\"text\"],"
      "\"architectures\":[\"Qwen3_5ForConditionalGeneration\"],\"tie_word_embeddings\":true,"
      "\"max_seq_len\":2,\"cache_capacity\":8}",
      config
  );
  m = poly_model_from_config(
      ctx, "Qwen35", composite, (int)strlen(composite), POLY_DEVICE_INTERP, &err
  );
  ASSERT_NOT_NULL(m);
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "decode_sample"), 2);
  ASSERT_INT_EQ(poly_model_control_count(m, "decode_sample"), 1);
  int lm_parameters = 0;
  for (int i = 0; i < poly_model_buf_count(m); i++)
    lm_parameters += poly_model_buf_role(m, i) == POLY_ROLE_PARAM;
  ASSERT_INT_EQ(lm_parameters, parameters); /* Tied head shares storage. */
  poly_model_free(m);
  cJSON *image = cJSON_Parse(composite);
  cJSON_ReplaceItemInObject(image, "modalities", cJSON_Parse("[\"text\",\"image\"]"));
  cJSON_AddNumberToObject(image, "image_token_id", 30);
  cJSON_AddItemToObject(image, "image_grid_thw", cJSON_Parse("[[1,2,2],[1,2,4]]"));
  cJSON_ReplaceItemInObject(image, "max_seq_len", cJSON_CreateNumber(7));
  cJSON *text = cJSON_GetObjectItemCaseSensitive(image, "text_config");
  cJSON_AddItemToObject(
      cJSON_GetObjectItemCaseSensitive(text, "rope_parameters"), "mrope_section",
      cJSON_Parse("[1,1,0]")
  );
  cJSON_ReplaceItemInObject(
      image, "vision_config",
      cJSON_Parse("{\"depth\":1,\"hidden_size\":16,\"intermediate_size\":32,\"num_heads\":2,"
                  "\"patch_size\":2,\"temporal_patch_size\":1,\"spatial_merge_size\":2,"
                  "\"out_hidden_size\":16,\"num_position_embeddings\":16}")
  );
  char *image_json = cJSON_PrintUnformatted(image);
  m = poly_model_from_config(
      ctx, "Qwen35", image_json, (int)strlen(image_json), POLY_DEVICE_INTERP, &err
  );
  free(image_json);
  ASSERT_NOT_NULL(m);
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "forward_image"), 5);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "prefill_image"), 4);
  ASSERT_INT_EQ(poly_model_control_count(m, "decode_sample"), 1);
  poly_model_free(m);
  cJSON_ReplaceItemInObject(image, "image_grid_thw", cJSON_Parse("[[1,3,2]]"));
  image_json = cJSON_PrintUnformatted(image);
  m = poly_model_from_config(
      ctx, "Qwen35", image_json, (int)strlen(image_json), POLY_DEVICE_INTERP, &err
  );
  free(image_json);
  cJSON_Delete(image);
  ASSERT_TRUE(m == NULL);
  ASSERT_TRUE(strstr(err.message, "image_grid_thw") != NULL);
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, typed_weight_binding_preserves_bfloat_range_and_shape) {
  PolyCtx *ctx = poly_ctx_new();
  poly_ctx_set_logical_policy(ctx, POLY_LOGICAL_ALWAYS);
  PolyModel *m = poly_model_new(ctx, NULL);
  uint16_t values[] = {0x4c00, 0xbf80}; /* 2^25 (outside F16 range), -1 */
  PolyDecodedTensor source = {
      .name = "weight",
      .data = values,
      .shape = {2},
      .ndim = 1,
      .numel = 2,
      .dtype = POLY_DECODED_BF16};
  PolyTensor *w = poly_import_parameter(m, &source, 1, "weight", (int64_t[]){2}, 1, NULL);
  ASSERT_NOT_NULL(w);
  ASSERT_TRUE(poly_dtype_eq(w->uop_physical->dtype, POLY_BFLOAT16));
  PolyTensor *out = poly_tensor_cast(ctx, w, POLY_FLOAT32);
  ASSERT_INT_EQ(poly_model_output(m, "out", out), POLY_STATUS_OK);
  ASSERT_INT_EQ(
      poly_model_entrypoint(m, "forward", NULL, 0, (const char *[]){"out"}, 1, NULL), POLY_STATUS_OK
  );
  PolyDiagnostic err = {0};
  ASSERT_INT_EQ(poly_model_build(m, &err), POLY_STATUS_OK);
  PolyBindIndex *index = poly_bind_index_create(m, NULL);
  ASSERT_NOT_NULL(index);
  source.ndim = 2;
  source.shape[0] = 1;
  source.shape[1] = 2;
  ASSERT_INT_EQ(poly_import_bind_tensor(index, "weight", &source, 0, -1), -1);
  source.ndim = 1;
  source.shape[0] = 2;
  ASSERT_INT_EQ(poly_import_bind_tensor(index, "weight", &source, 0, -1), 1);
  ASSERT_INT_EQ(poly_import_bind_tensor(index, "weight", &source, 0, -1), -1);
  int bi = poly_bind_index_find(index, "weight");
  ASSERT_INT_EQ(poly_model_buf_nbytes(m, bi), sizeof(values));
  uint16_t actual[2] = {0};
  ASSERT_INT_EQ(poly_model_read_buf(m, bi, actual, sizeof(actual)), 0);
  ASSERT_TRUE(!memcmp(actual, values, sizeof(values)));
  poly_bind_index_destroy(index);
  poly_tensor_release(w);
  poly_tensor_release(out);
  poly_model_free(m);
  poly_ctx_destroy(ctx);
  PASS();
}
/* Safetensors multi-dtype */

TEST(hf, whisper_config_ownership) {
  const char *config =
      "{\"d_model\":8,\"num_mel_bins\":4,\"max_source_positions\":4,"
      "\"max_target_positions\":8,\"max_seq_len\":3,\"vocab_size\":16,"
      "\"encoder_layers\":1,\"decoder_layers\":1,\"encoder_attention_heads\":2,"
      "\"decoder_attention_heads\":2,\"encoder_ffn_dim\":16,\"decoder_ffn_dim\":16}";
  PolyCtx *ctx = poly_ctx_new();
  PolyDiagnostic err = {0};
  PolyModel *m =
      poly_model_from_config(ctx, "Whisper", config, (int)strlen(config), POLY_DEVICE_INTERP, &err);
  ASSERT_NOT_NULL(m);
  ASSERT_INT_EQ(ctx->n_tensors, 0);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "encode"), 1);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "decode_sample"), 2);
  int size = 0;
  uint8_t *bundle = poly_model_save_bundle(m, &size);
  ASSERT_TRUE(bundle == NULL);
  ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "not initialized") != NULL);
  free(bundle);
  poly_model_free(m);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, embeddinggemma2_config_ownership) {
  const char *config =
      "{\"hidden_size\":8,\"intermediate_size\":16,\"hidden_size_per_layer_input\":4,"
      "\"embedding_dim\":6,\"vocab_size\":31,\"num_hidden_layers\":2,"
      "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
      "\"max_seq_len\":6,\"sliding_window\":2,"
      "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
      "\"per_layer_config\":{\"1\":{\"head_dim\":8}}}";
  PolyCtx *ctx = poly_ctx_new();
  for (int repeat = 0; repeat < 6; repeat++) {
    bool image = repeat % 3 == 1, audio = repeat % 3 == 2;
    char composite[2048];
    snprintf(
        composite, sizeof(composite),
        "{\"text_config\":%s,\"max_seq_len\":6,\"image_num_patches\":16,\"image_token_id\":30,"
        "\"vision_config\":{\"hidden_size\":8,\"intermediate_size\":16,\"head_dim\":4,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"num_hidden_layers\":2,"
        "\"patch_size\":2,\"pooling_kernel_size\":2,\"position_embedding_size\":32}}",
        config
    );
    if (audio)
      snprintf(
          composite, sizeof(composite),
          "{\"text_config\":%s,\"max_seq_len\":6,\"audio_seq_len\":17,\"audio_token_id\":28,"
          "\"audio_config\":{\"hidden_size\":8,\"num_attention_heads\":2,\"num_hidden_layers\":2,"
          "\"subsampling_conv_channels\":[8,2],\"output_proj_dims\":6,\"attention_chunk_size\":2,"
          "\"attention_context_left\":3,\"attention_context_right\":2,\"conv_kernel_size\":3}}",
          config
      );
    const char *spec = image || audio ? composite : config;
    PolyDiagnostic err = {0};
    PolyModel *m = poly_model_from_config(
        ctx, image || audio ? "EmbeddingGemma2" : "EmbeddingGemma2Text", spec, (int)strlen(spec),
        POLY_DEVICE_INTERP, &err
    );
    ASSERT_NOT_NULL(m);
    ASSERT_TRUE(poly_model_ctx(m) == ctx);
    ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "forward"), image || audio ? 4 : 2);
    ASSERT_INT_EQ(ctx->n_tensors, 0);
    ASSERT_TRUE(poly_model_param_count(m) > 30);
    int size = 0;
    uint8_t *bundle = poly_model_save_bundle(m, &size);
    ASSERT_TRUE(bundle == NULL);
    ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "not initialized") != NULL);
    free(bundle);
    poly_model_free(m);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, vision_config_factories_require_weights) {
  const char *types[] = {"ViT", "DINOv2", "DINOv3", "CLIP"};
  const char *encoder = "{\"hidden_size\":16,\"num_attention_heads\":2,\"num_hidden_layers\":1,"
                        "\"intermediate_size\":24,\"image_size\":8,\"patch_size\":4}";
  for (int i = 0; i < 4; i++) {
    char config[1024];
    if (i == 3)
      snprintf(
          config, sizeof(config),
          "{\"vision_config\":%s,\"text_config\":%s,\"projection_dim\":8,\"max_seq_len\":3}",
          encoder, encoder
      );
    else
      snprintf(config, sizeof(config), "%s", encoder);
    PolyCtx *ctx = poly_ctx_new();
    PolyDiagnostic err = {0};
    PolyModel *m = poly_model_from_config(
        ctx, types[i], config, (int)strlen(config), POLY_DEVICE_INTERP, &err
    );
    ASSERT_NOT_NULL(m);
    ASSERT_TRUE(poly_model_ctx(m) == ctx);
    /* Config factories publish UOps, not handles: intermediate Tensor wrappers
     * (including normalization temporaries) must leave the construction scope. */
    ASSERT_INT_EQ(ctx->n_tensors, 0);
    ASSERT_INT_EQ(poly_model_entrypoint_input_count(m, "forward"), i == 3 ? 2 : 1);
    int size = 0;
    uint8_t *data = poly_model_save_bundle(m, &size);
    ASSERT_TRUE(data == NULL);
    ASSERT_TRUE(strstr(test_model_diagnostic(m).message, "not initialized") != NULL);
    free(data);
    poly_model_free(m);
    poly_ctx_destroy(ctx);
  }
  PASS();
}

TEST(hf, decoded_output_byte_count_cannot_wrap) {
  float input = 1.0f;
  PolyDecodedTensor t = {.data = &input, .numel = INT64_MAX / 2 + 1, .dtype = POLY_DECODED_F32};
  float *out = poly_decoded_tensor_to_f32(&t);
  bool rejected = out == NULL;
  free(out);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(hf, decoded_quantization_rejects_partial_blocks) {
  uint8_t bytes[210] = {0};
  int types[] = {POLY_DECODED_Q4_0, POLY_DECODED_Q4_1, POLY_DECODED_Q8_0, POLY_DECODED_Q6_K};
  bool rejected = true;
  for (int i = 0; i < 4; i++) {
    PolyDecodedTensor t = {.data = bytes, .numel = 1, .dtype = types[i]};
    float *out = poly_decoded_tensor_to_f32(&t);
    rejected = rejected && out == NULL;
    free(out);
  }
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(hf, decoded_native_accepts_unaligned_bytes) {
  uint8_t bytes[5] = {0, 0, 60, 0, 0};
  PolyDecodedTensor t = {.data = bytes + 1, .numel = 1, .dtype = POLY_DECODED_F16};
  float *out = poly_decoded_tensor_to_f32(&t);
  ASSERT_NOT_NULL(out);
  ASSERT_FLOAT_EQ(out[0], 1.0f, 0.0f);
  free(out);
  PASS();
}

TEST(hf, decoded_q4_nibbles_match_pinned_halves) {
  uint8_t bytes[20] = {0, 60, 0, 64};
  for (int kind = 0; kind < 2; kind++) {
    int offset = kind ? 4 : 2;
    for (int j = 0; j < 16; j++)
      bytes[offset + j] = (uint8_t)(j | ((15 - j) << 4));
    PolyDecodedTensor t = {
        .data = bytes, .numel = 32, .dtype = kind ? POLY_DECODED_Q4_1 : POLY_DECODED_Q4_0};
    float *out = poly_decoded_tensor_to_f32(&t);
    ASSERT_NOT_NULL(out);
    bool matches = true;
    for (int j = 0; j < 16; j++) {
      matches = matches && out[j] == (float)(j + (kind ? 2 : -8));
      matches = matches && out[16 + j] == (float)(15 - j + (kind ? 2 : -8));
    }
    free(out);
    ASSERT_TRUE(matches);
    bytes[2] = 0;
    bytes[3] = 64;
  }
  PASS();
}

TEST(hf, decoded_q6_bit_planes_match_pinned_groups) {
  uint8_t bytes[210];
  for (int i = 0; i < 128; i++)
    bytes[i] = (uint8_t)(i * 13 + 7);
  for (int i = 0; i < 64; i++)
    bytes[128 + i] = (uint8_t)(i * 7 + 3);
  for (int i = 0; i < 16; i++)
    bytes[192 + i] = (uint8_t)(i + 1);
  bytes[208] = 0;
  bytes[209] = 60;
  PolyDecodedTensor t = {.data = bytes, .numel = 256, .dtype = POLY_DECODED_Q6_K};
  float *out = poly_decoded_tensor_to_f32(&t);
  ASSERT_NOT_NULL(out);
  bool matches = true;
  for (int i = 0; i < 256; i++) {
    int half = i / 128, pos = i % 128;
    int lo = (bytes[half * 64 + pos % 64] >> (4 * (pos / 64))) & 15;
    int hi = (bytes[128 + half * 32 + pos % 32] >> (2 * (pos / 32))) & 3;
    matches = matches && out[i] == (float)(((lo | (hi << 4)) - 32) * (i / 16 + 1));
  }
  free(out);
  ASSERT_TRUE(matches);
  PASS();
}

TEST(hf, decode_rejects_partial_shards_and_invalid_tables) {
  const uint8_t invalid[] = {1, 0, 0, 0, 0, 0, 0, 0, '{'};
  const uint8_t *files[] = {invalid};
  int64_t lengths[] = {sizeof(invalid)};
  PolyHfDecoded *hf = NULL;
  int rc = poly_hf_decode("{}", 2, files, lengths, 1, &hf, NULL);
  bool rejected = rc != 0 && !hf;
  poly_hf_decoded_free(hf);
  ASSERT_TRUE(rejected);
  ASSERT_TRUE(poly_hf_decode("{}", 2, files, NULL, 1, &hf, NULL) != 0);
  ASSERT_TRUE(poly_hf_decode("{}", 2, NULL, lengths, 1, &hf, NULL) != 0);
  ASSERT_TRUE(poly_hf_decode("[]", 2, NULL, NULL, 0, &hf, NULL) != 0);
  ASSERT_TRUE(poly_hf_decode("{}", 2, NULL, NULL, -1, &hf, NULL) != 0);
  ASSERT_TRUE(poly_hf_decode("{}", 2, NULL, NULL, 0, NULL, NULL) != 0);
  PASS();
}

static void gguf_test_u64(uint8_t *data, int *pos, uint64_t value, int bytes) {
  for (int i = 0; i < bytes; i++)
    data[(*pos)++] = (uint8_t)(value >> (8 * i));
}

#ifdef POLY_TESTING
extern void poly_test_hf_alloc_fail_after(int count);
TEST(hf, decode_allocation_failure_keeps_output_unpublished) {
  float value = 1;
  int64_t shape = 1;
  PolySafetensorEntry entry = {
      .name = "w", .data = &value, .shape = &shape, .ndim = 1, .dtype = POLY_ST_F32};
  int len;
  uint8_t *bytes = poly_safetensors_encode(&entry, 1, NULL, &len);
  ASSERT_NOT_NULL(bytes);
  const uint8_t *files[] = {bytes};
  int64_t lengths[] = {len};
  for (int fail = 0; fail < 2; fail++) {
    PolyHfDecoded *hf = NULL;
    poly_test_hf_alloc_fail_after(fail);
    int rc = poly_hf_decode("{}", 2, files, lengths, 1, &hf, NULL);
    poly_test_hf_alloc_fail_after(-1);
    bool rejected = rc != 0 && !hf;
    poly_hf_decoded_free(hf);
    ASSERT_TRUE(rejected);
  }
  free(bytes);
  PASS();
}
#endif

static int gguf_test_header(uint8_t *data, int tensors, int kv) {
  memcpy(data, "GGUF", 4);
  int pos = 4;
  gguf_test_u64(data, &pos, 3, 4);
  gguf_test_u64(data, &pos, tensors, 8);
  gguf_test_u64(data, &pos, kv, 8);
  return pos;
}

TEST(hf, gguf_nested_array_skip_reclaims_storage) {
  uint8_t data[128] = {0};
  int pos = gguf_test_header(data, 0, 1);
  gguf_test_u64(data, &pos, 1, 8);
  data[pos++] = 'x';
  gguf_test_u64(data, &pos, 9, 4); /* ARRAY of one ARRAY of one INT32 */
  gguf_test_u64(data, &pos, 9, 4);
  gguf_test_u64(data, &pos, 1, 8);
  gguf_test_u64(data, &pos, 5, 4);
  gguf_test_u64(data, &pos, 1, 8);
  gguf_test_u64(data, &pos, 7, 4);
  PolyGgufDecoded *g = NULL;
  int rc = poly_gguf_decode(data, (pos + 31) / 32 * 32, &g, NULL);
  poly_gguf_decoded_free(g);
  ASSERT_INT_EQ(rc, 0);
  PASS();
}

TEST(hf, gguf_rejects_truncated_metadata) {
  uint8_t data[64] = {0};
  int pos = gguf_test_header(data, 0, 1);
  gguf_test_u64(data, &pos, 1, 8);
  data[pos++] = 'x';
  gguf_test_u64(data, &pos, 9, 4);
  gguf_test_u64(data, &pos, 5, 4);
  gguf_test_u64(data, &pos, 1, 8); /* missing INT32 */
  PolyGgufDecoded *g = NULL;
  int rc = poly_gguf_decode(data, pos, &g, NULL);
  bool rejected = rc != 0 && !g;
  poly_gguf_decoded_free(g);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(hf, gguf_rejects_overflowing_string_length) {
  uint8_t data[32] = {0};
  int pos = gguf_test_header(data, 0, 1);
  gguf_test_u64(data, &pos, UINT64_MAX, 8);
  PolyGgufDecoded *g = NULL;
  int rc = poly_gguf_decode(data, pos, &g, NULL);
  poly_gguf_decoded_free(g);
  ASSERT_TRUE(rc != 0);
  PASS();
}

TEST(hf, gguf_rejects_truncated_tensor_payload) {
  uint8_t data[128] = {0};
  int pos = gguf_test_header(data, 1, 0);
  gguf_test_u64(data, &pos, 1, 8);
  data[pos++] = 'x';
  gguf_test_u64(data, &pos, 1, 4);
  gguf_test_u64(data, &pos, 2, 8); /* two float32 elements */
  gguf_test_u64(data, &pos, 0, 4);
  gguf_test_u64(data, &pos, 0, 8);
  PolyGgufDecoded *g = NULL;
  int rc = poly_gguf_decode(data, (pos + 31) / 32 * 32 + 4, &g, NULL);
  bool rejected = rc != 0 && !g;
  poly_gguf_decoded_free(g);
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(hf, gguf_layout_bounds_and_truncation) {
  uint8_t data[128] = {0};
  int pos = gguf_test_header(data, 1, 0);
  gguf_test_u64(data, &pos, 1, 8);
  data[pos++] = 'x';
  int rank_pos = pos;
  gguf_test_u64(data, &pos, 1, 4);
  int dim_pos = pos;
  gguf_test_u64(data, &pos, 2, 8);
  gguf_test_u64(data, &pos, 0, 4);
  int offset_pos = pos;
  gguf_test_u64(data, &pos, 0, 8);
  int start = (pos + 31) / 32 * 32;
  float values[] = {1, 2};
  memcpy(data + start, values, sizeof(values));
  int len = start + sizeof(values);
  PolyGgufDecoded *g = NULL;
  ASSERT_INT_EQ(poly_gguf_decode(data, len, &g, NULL), 0);
  ASSERT_INT_EQ(g->n_tensors, 1);
  ASSERT_INT_EQ(g->tensors[0].numel, 2);
  ASSERT_PTR_EQ(g->tensors[0].data, data + start);
  ASSERT_INT_EQ(g->tensors[0].shape[0], 2);
  poly_gguf_decoded_free(g);
  for (int size = 0; size < len; size++) {
    g = NULL;
    ASSERT_TRUE(poly_gguf_decode(data, size, &g, NULL) != 0);
    ASSERT_TRUE(g == NULL);
  }
  int positions[] = {8, 16, rank_pos, dim_pos, offset_pos};
  for (int i = 0; i < 5; i++) {
    uint8_t malformed[128];
    memcpy(malformed, data, sizeof(data));
    int at = positions[i];
    gguf_test_u64(malformed, &at, UINT64_MAX, i == 2 ? 4 : 8);
    ASSERT_TRUE(poly_gguf_decode(malformed, len, &g, NULL) != 0);
    ASSERT_TRUE(g == NULL);
  }
  ASSERT_TRUE(poly_gguf_decode(data, len, NULL, NULL) != 0);
  PASS();
}

static int gguf_test_tensor(uint8_t *data, int type, int numel, int nbytes) {
  int pos = gguf_test_header(data, 1, 0);
  gguf_test_u64(data, &pos, 1, 8);
  data[pos++] = 'x';
  gguf_test_u64(data, &pos, 1, 4);
  gguf_test_u64(data, &pos, numel, 8);
  gguf_test_u64(data, &pos, type, 4);
  gguf_test_u64(data, &pos, 0, 8);
  return (pos + 31) / 32 * 32 + nbytes;
}

TEST(hf, gguf_native_type_ids_match_pinned_metadata) {
  int types[] = {24, 25, 26};
  int dtypes[] = {POLY_DECODED_I8, POLY_DECODED_I16, POLY_DECODED_I32};
  for (int i = 0; i < 3; i++) {
    uint8_t data[128] = {0};
    int len = gguf_test_tensor(data, types[i], 1, 1 << i);
    memset(data + len - (1 << i), 255, 1 << i);
    data[len - (1 << i)] = 254;
    PolyGgufDecoded *g = NULL;
    ASSERT_INT_EQ(poly_gguf_decode(data, len, &g, NULL), 0);
    ASSERT_INT_EQ(g->tensors[0].dtype, dtypes[i]);
    float *values = poly_decoded_tensor_to_f32(&g->tensors[0]);
    ASSERT_NOT_NULL(values);
    ASSERT_FLOAT_EQ(values[0], -2, 0);
    free(values);
    poly_gguf_decoded_free(g);
    len = gguf_test_tensor(data, 16 + i, 1, 1 << i);
    ASSERT_TRUE(poly_gguf_decode(data, len, &g, NULL) != 0);
    ASSERT_TRUE(g == NULL);
  }
  PASS();
}

TEST(hf, gguf_quantization_requires_complete_blocks) {
  uint8_t data[128] = {0};
  PolyGgufDecoded *g = NULL;
  int len = gguf_test_tensor(data, 8, 1, 34);
  int rc = poly_gguf_decode(data, len, &g, NULL);
  bool rejected = rc != 0 && !g;
  poly_gguf_decoded_free(g);
  ASSERT_TRUE(rejected);
  len = gguf_test_tensor(data, 8, 32, 34);
  ASSERT_INT_EQ(poly_gguf_decode(data, len, &g, NULL), 0);
  ASSERT_INT_EQ(g->tensors[0].dtype, POLY_DECODED_Q8_0);
  float *values = poly_decoded_tensor_to_f32(&g->tensors[0]);
  ASSERT_NOT_NULL(values);
  for (int i = 0; i < 32; i++)
    ASSERT_FLOAT_EQ(values[i], 0, 0);
  free(values);
  poly_gguf_decoded_free(g);
  PASS();
}

TEST(hf, decode_shards_publish_together_and_borrow_bytes) {
  float value = 3;
  int64_t shape = 1;
  PolySafetensorEntry entry = {
      .name = "w", .data = &value, .shape = &shape, .ndim = 1, .dtype = POLY_ST_F32};
  int len, empty_len;
  uint8_t *bytes = poly_safetensors_encode(&entry, 1, NULL, &len);
  uint8_t *empty = poly_safetensors_encode(NULL, 0, NULL, &empty_len);
  const uint8_t invalid[] = {1, 0, 0, 0, 0, 0, 0, 0, '{'};
  const uint8_t *files[] = {empty, bytes, invalid};
  int64_t lengths[] = {empty_len, len, sizeof(invalid)};
  PolyHfDecoded *hf = NULL;
  ASSERT_INT_EQ(poly_hf_decode("{}", 2, files, lengths, 2, &hf, NULL), 0);
  ASSERT_INT_EQ(hf->n_tensors, 1);
  ASSERT_PTR_EQ(hf->tensors[0].data, bytes + len - sizeof(float));
  poly_hf_decoded_free(hf);
  ASSERT_TRUE(poly_hf_decode("{}", 2, files, lengths, 3, &hf, NULL) != 0);
  ASSERT_TRUE(hf == NULL);
  free(bytes);
  free(empty);
  PASS();
}

/* Helper: create a minimal safetensors file with given dtype string */
static uint8_t *make_st_file(
    const char *name,
    const char *dtype_str,
    const void *data,
    int64_t nbytes,
    const int64_t *shape,
    int ndim,
    int64_t *out_len
) {
  /* Build JSON header manually */
  char header[512];
  char shape_str[128] = "[";
  for (int i = 0; i < ndim; i++) {
    char dim[32];
    snprintf(dim, sizeof(dim), "%s%lld", i > 0 ? "," : "", (long long)shape[i]);
    strcat(shape_str, dim);
  }
  strcat(shape_str, "]");

  snprintf(
      header, sizeof(header), "{\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[0,%lld]}}",
      name, dtype_str, shape_str, (long long)nbytes
  );

  uint64_t header_size = strlen(header);
  uint64_t total = 8 + header_size + (uint64_t)nbytes;

  uint8_t *buf = malloc((size_t)total);
  /* Write header size LE */
  for (int i = 0; i < 8; i++)
    buf[i] = (uint8_t)(header_size >> (i * 8));
  memcpy(buf + 8, header, header_size);
  memcpy(buf + 8 + header_size, data, nbytes);

  *out_len = (int64_t)total;
  return buf;
}

TEST(hf, safetensors_decode_ex_f32) {
  float data[] = {1.0f, 2.0f, 3.0f};
  int64_t shape[] = {3};
  int64_t file_len;
  uint8_t *file = make_st_file("w", "F32", data, sizeof(data), shape, 1, &file_len);

  int n = 0;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(file, file_len, &n, NULL);
  ASSERT_NOT_NULL(views);
  ASSERT_INT_EQ(n, 1);
  ASSERT_INT_EQ(views[0].dtype, POLY_ST_F32);
  ASSERT_INT_EQ(views[0].numel, 3);

  float *f32 = poly_safetensors_to_f32(&views[0]);
  ASSERT_NOT_NULL(f32);
  ASSERT_FLOAT_EQ(f32[0], 1.0f, 0.0f);
  ASSERT_FLOAT_EQ(f32[1], 2.0f, 0.0f);
  ASSERT_FLOAT_EQ(f32[2], 3.0f, 0.0f);

  free(f32);
  free(views[0].name);
  free(views);
  free(file);
  PASS();
}

TEST(hf, safetensors_decode_ex_f16) {
  /* F16 encoding: 1.0 = 0x3C00, 0.5 = 0x3800, -1.0 = 0xBC00 */
  uint16_t data[] = {0x3C00, 0x3800, 0xBC00};
  int64_t shape[] = {3};
  int64_t file_len;
  uint8_t *file = make_st_file("w", "F16", data, sizeof(data), shape, 1, &file_len);

  int n = 0;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(file, file_len, &n, NULL);
  ASSERT_NOT_NULL(views);
  ASSERT_INT_EQ(views[0].dtype, POLY_ST_F16);

  float *f32 = poly_safetensors_to_f32(&views[0]);
  ASSERT_NOT_NULL(f32);
  ASSERT_FLOAT_EQ(f32[0], 1.0f, 1e-6f);
  ASSERT_FLOAT_EQ(f32[1], 0.5f, 1e-6f);
  ASSERT_FLOAT_EQ(f32[2], -1.0f, 1e-6f);

  free(f32);
  free(views[0].name);
  free(views);
  free(file);
  PASS();
}

TEST(hf, safetensors_decode_ex_bf16) {
  /* BF16 encoding: upper 16 bits of float32 */
  /* 1.0f = 0x3F800000 -> BF16 = 0x3F80 */
  /* -2.0f = 0xC0000000 -> BF16 = 0xC000 */
  uint16_t data[] = {0x3F80, 0xC000};
  int64_t shape[] = {2};
  int64_t file_len;
  uint8_t *file = make_st_file("w", "BF16", data, sizeof(data), shape, 1, &file_len);

  int n = 0;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(file, file_len, &n, NULL);
  ASSERT_NOT_NULL(views);
  ASSERT_INT_EQ(views[0].dtype, POLY_ST_BF16);

  float *f32 = poly_safetensors_to_f32(&views[0]);
  ASSERT_NOT_NULL(f32);
  ASSERT_FLOAT_EQ(f32[0], 1.0f, 1e-6f);
  ASSERT_FLOAT_EQ(f32[1], -2.0f, 1e-6f);

  free(f32);
  free(views[0].name);
  free(views);
  free(file);
  PASS();
}

TEST(hf, safetensors_decode_ex_i32) {
  int32_t data[] = {42, -7, 0, 100};
  int64_t shape[] = {4};
  int64_t file_len;
  uint8_t *file = make_st_file("idx", "I32", data, sizeof(data), shape, 1, &file_len);

  int n = 0;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(file, file_len, &n, NULL);
  ASSERT_NOT_NULL(views);
  ASSERT_INT_EQ(views[0].dtype, POLY_ST_I32);

  float *f32 = poly_safetensors_to_f32(&views[0]);
  ASSERT_NOT_NULL(f32);
  ASSERT_FLOAT_EQ(f32[0], 42.0f, 0.0f);
  ASSERT_FLOAT_EQ(f32[1], -7.0f, 0.0f);
  ASSERT_FLOAT_EQ(f32[2], 0.0f, 0.0f);
  ASSERT_FLOAT_EQ(f32[3], 100.0f, 0.0f);

  free(f32);
  free(views[0].name);
  free(views);
  free(file);
  PASS();
}

TEST(hf, safetensors_header_padding) {
  /* Test that trailing spaces in JSON header are tolerated */
  float data[] = {1.0f};
  /* Manually build with trailing spaces */
  const char *header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}   ";
  uint64_t header_size = strlen(header);
  uint64_t total = 8 + header_size + 4;
  uint8_t *buf = malloc((size_t)total);
  for (int i = 0; i < 8; i++)
    buf[i] = (uint8_t)(header_size >> (i * 8));
  memcpy(buf + 8, header, header_size);
  memcpy(buf + 8 + header_size, data, 4);

  int n = 0;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(buf, (int64_t)total, &n, NULL);
  ASSERT_NOT_NULL(views);
  ASSERT_INT_EQ(n, 1);

  float *f32 = poly_safetensors_to_f32(&views[0]);
  ASSERT_FLOAT_EQ(f32[0], 1.0f, 0.0f);

  free(f32);
  free(views[0].name);
  free(views);
  free(buf);
  PASS();
}

/* PolyModelConfig */

TEST(hf, config_parse) {
  const char *json = "{\"model_type\":\"gpt2\",\"vocab_size\":50257,"
                     "\"n_embd\":768,\"n_head\":12,\"n_layer\":12,"
                     "\"n_positions\":1024,\"layer_norm_epsilon\":1e-5}";
  PolyModelConfig *cfg = poly_model_config_from_json(json, (int)strlen(json));
  ASSERT_NOT_NULL(cfg);

  ASSERT_INT_EQ(poly_model_config_get_int(cfg, "vocab_size", 0), 50257);
  ASSERT_INT_EQ(poly_model_config_get_int(cfg, "n_embd", 0), 768);
  ASSERT_INT_EQ(poly_model_config_get_int(cfg, "n_head", 0), 12);
  ASSERT_INT_EQ(poly_model_config_get_int(cfg, "n_layer", 0), 12);
  ASSERT_INT_EQ(poly_model_config_get_int(cfg, "n_positions", 0), 1024);

  const char *mt = poly_model_config_get_string(cfg, "model_type", "");
  ASSERT_STR_EQ(mt, "gpt2");

  /* Default values for missing keys */
  ASSERT_INT_EQ(poly_model_config_get_int(cfg, "missing", 42), 42);

  poly_model_config_free(cfg);
  PASS();
}

/* GPT-2 builder */

TEST(hf, gpt2_build_tiny) {
  GPT2Config cfg = {
      .vocab_size = 32,
      .n_embd = 16,
      .n_head = 2,
      .n_layer = 1,
      .max_seq_len = 8,
      .batch_size = 1,
      .norm_eps = 1e-5f};

  PolyModel *inst = poly_gpt2_into(NULL, &cfg, POLY_DEVICE_AUTO);
  ASSERT_NOT_NULL(inst);

  /* Check param count: wte + wpe + 1 layer (12 params) + ln_f (2) = 16 */
  int n_params = poly_model_param_count(inst);
  ASSERT_INT_EQ(n_params, 16);

  /* Check wte.weight shape */
  int64_t shape[8];
  for (int i = 0; i < n_params; i++) {
    const char *name = poly_model_param_name(inst, i);
    if (strcmp(name, "wte.weight") == 0) {
      int ndim = poly_model_param_shape(inst, i, shape, 8);
      ASSERT_INT_EQ(ndim, 2);
      ASSERT_INT_EQ(shape[0], 32); /* vocab_size */
      ASSERT_INT_EQ(shape[1], 16); /* n_embd */
    }
  }

  /* Check we have the expected buffer names */
  int n_bufs = poly_model_buf_count(inst);
  ASSERT_TRUE(n_bufs >= 16 + 4); /* params + x + output + positions + arange */

  int found_x = 0, found_output = 0;
  for (int i = 0; i < n_bufs; i++) {
    const char *name = poly_model_buf_name(inst, i);
    if (strcmp(name, "x") == 0) found_x = 1;
    if (strcmp(name, "output") == 0) found_output = 1;
  }
  ASSERT_TRUE(found_x);
  ASSERT_TRUE(found_output);

  poly_model_free(inst);
  PASS();
}

TEST(hf, gpt2_build_multi_layer) {
  GPT2Config cfg = {
      .vocab_size = 64,
      .n_embd = 32,
      .n_head = 4,
      .n_layer = 3,
      .max_seq_len = 16,
      .batch_size = 2,
      .norm_eps = 1e-5f};

  PolyModel *inst = poly_gpt2_into(NULL, &cfg, POLY_DEVICE_AUTO);
  ASSERT_NOT_NULL(inst);

  /* 2 (wte+wpe) + 3*12 (layers) + 2 (ln_f) = 40 params */
  ASSERT_INT_EQ(poly_model_param_count(inst), 40);

  /* Verify a deep layer param exists */
  int found = 0;
  int n_params = poly_model_param_count(inst);
  for (int i = 0; i < n_params; i++) {
    if (strcmp(poly_model_param_name(inst, i), "h.2.mlp.c_proj.weight") == 0) found = 1;
  }
  ASSERT_TRUE(found);

  poly_model_free(inst);
  PASS();
}

/* HF loader */

TEST(hf, qwen3_build_tiny_staged) {
  Qwen3Config cfg = poly_qwen3_config_default();
  cfg.vocab_size = 32;
  cfg.dim = 16;
  cfg.n_heads = 2;
  cfg.n_kv_heads = 1;
  cfg.n_layers = 1;
  cfg.hidden_dim = 32;
  cfg.head_dim = 8;
  cfg.max_seq_len = 4;
  cfg.batch_size = 1;
  cfg.qk_norm = 0;

  PolyModel *inst = poly_qwen3_into(NULL, &cfg, POLY_DEVICE_AUTO);
  ASSERT_NOT_NULL(inst);

  ASSERT_INT_EQ(poly_model_param_count(inst), 11);
  ASSERT_INT_EQ(poly_model_entrypoint_input_count(inst, "forward"), 1);
  ASSERT_STR_EQ(poly_model_entrypoint_input_name(inst, "forward", 0), "x");
  ASSERT_STR_EQ(poly_model_param_name(inst, 0), "token_embd.weight");
  ASSERT_STR_EQ(poly_model_param_name(inst, 1), "blk.0.attn_norm.weight");
  ASSERT_STR_EQ(poly_model_param_name(inst, 2), "blk.0.attn_q.weight");

  int64_t numel = 0;
  int x_idx = -1;
  for (int i = 0; i < poly_model_buf_count(inst); i++)
    if (strcmp(poly_model_buf_name(inst, i), "x") == 0) x_idx = i;
  ASSERT_TRUE(x_idx >= 0);
  ASSERT_INT_EQ(poly_model_buf_dtype_id(inst, x_idx), poly_dtype_id_by_name("int32"));
  ASSERT_NOT_NULL(poly_model_buf_data_raw(inst, x_idx, &numel));
  ASSERT_INT_EQ(numel, 4);
  ASSERT_NOT_NULL(poly_model_buf_data_named(inst, "rope_cos", &numel));
  ASSERT_INT_EQ(numel, 16);
  ASSERT_NOT_NULL(poly_model_buf_data_named(inst, "rope_sin", &numel));
  ASSERT_INT_EQ(numel, 16);
  for (int i = 0; i < poly_model_buf_count(inst); i++) {
    const char *name = poly_model_buf_name(inst, i);
    if (!strcmp(name, "rope_cos") || !strcmp(name, "rope_sin")) {
      ASSERT_INT_EQ(poly_model_buf_role(inst, i), POLY_ROLE_AUX);
      float *values = poly_model_buf_data(inst, i, NULL);
      ASSERT_NOT_NULL(values);
      for (int t = 0; t < 4; t++)
        for (int j = 0; j < 4; j++) {
          double angle = t / pow(cfg.rope_theta, (double)j / 4);
          ASSERT_TRUE(isfinite(values[t * 4 + j]));
          ASSERT_FLOAT_EQ(
              values[t * 4 + j], !strcmp(name, "rope_cos") ? cos(angle) : sin(angle), 1e-6
          );
        }
    }
  }
  ASSERT_NOT_NULL(poly_model_buf_data_named(inst, "output", &numel));
  ASSERT_INT_EQ(numel, 4 * 32);

  poly_model_free(inst);
  PASS();
}

extern void poly_test_bind_alloc_fail_after(int count);

static bool bind_allocation_rejected(int after) {
  GPT2Config cfg = poly_gpt2_config_default();
  cfg.n_embd = 8;
  cfg.n_head = 2;
  cfg.n_layer = 1;
  cfg.vocab_size = 4;
  cfg.max_seq_len = 2;
  cfg.batch_size = 1;
  PolyModel *model = poly_gpt2_into(NULL, &cfg, POLY_DEVICE_CPU);
  if (!model) return false;
  poly_test_bind_alloc_fail_after(after);
  PolyBindIndex *idx = poly_bind_index_create(model, NULL);
  poly_test_bind_alloc_fail_after(-1);
  bool rejected = idx == NULL;
  poly_bind_index_destroy(idx);
  idx = poly_bind_index_create(model, NULL);
  bool retried = idx != NULL;
  poly_bind_index_destroy(idx);
  poly_model_free(model);
  return rejected && retried;
}

TEST(hf, bind_index_candidate_allocation_failure) {
  ASSERT_TRUE(bind_allocation_rejected(0));
  PASS();
}

TEST(hf, bind_index_table_allocation_failure) {
  ASSERT_TRUE(bind_allocation_rejected(1));
  PASS();
}

TEST(hf, qwen3_gguf_zero_heads_rejects_before_division) {
  PolyDiagnostic diagnostic = {0};
  PolyGgufKV kv = {.key = "qwen3.attention.head_count", .type = 4, .val.u64 = 0};
  PolyGgufDecoded g = {.kv = &kv, .n_kv = 1, .arch = "qwen3"};
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyGenericImportOpts opts = {
      .ctx = ctx, .device = POLY_DEVICE_INTERP, .diagnostic = &diagnostic};
  const PolyModelType *desc = model_type_find(g.arch);
  diagnostic.severity = 0;
  ASSERT_TRUE(desc->from_gguf_decoded(&g, &opts) == NULL);
  ASSERT_STR_EQ(diagnostic.code, "IMPORT_PARSE");
  ASSERT_TRUE(strstr(diagnostic.message, "attention.head_count must be positive"));
  ASSERT_NOT_NULL(poly_uop_const_int(ctx, 42));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, gguf_families_reject_failed_weights_and_bindings) {
  const char *suffix[] = {"embedding_length",        "attention.head_count", "block_count",
                          "attention.head_count_kv", "feed_forward_length",  "context_length"};
  int config[] = {8, 2, 1, 2, 16, 2};
  for (int family = 0; family < 2; family++) {
    char keys[6][64];
    PolyGgufKV kv[6] = {0};
    for (int i = 0; i < 6; i++) {
      snprintf(keys[i], sizeof(keys[i]), "%s.%s", family ? "qwen3" : "gpt2", suffix[i]);
      kv[i] = (PolyGgufKV){.key = keys[i], .type = 4, .val.u64 = (uint64_t)config[i]};
    }
    float data[16] = {0};
    for (int mode = 0; mode < 4; mode++) {
      PolyDecodedTensor t = {
          .name = "token_embd.weight",
          .data = data,
          .shape = {2, mode == 1 ? 4 : 8},
          .ndim = 2,
          .numel = mode == 1 ? 8 : 16,
          .dtype = mode == 0 ? POLY_DECODED_Q4_K : POLY_DECODED_F32};
      PolyGgufDecoded g = {
          .kv = kv, .n_kv = 6, .arch = family ? "qwen3" : "gpt2", .tensors = &t, .n_tensors = 1};
      if (mode == 2) poly_test_bind_alloc_fail_after(1);
      const PolyModelType *desc = model_type_find(g.arch);
      PolyGenericImportOpts opts = {.max_batch = 1, .max_seq_len = 2, .device = POLY_DEVICE_CPU};
      PolyModel *model = desc->from_gguf_decoded(&g, &opts);
      poly_test_bind_alloc_fail_after(-1);
      bool correct = (model != NULL) == (mode == 3);
      poly_model_free(model);
      ASSERT_TRUE(correct);
    }
  }
  PASS();
}

TEST(hf, gguf_import_rejects_duplicate_binding) {
  PolyDiagnostic diagnostic = {0};
  const char *suffix[] = {"embedding_length",        "attention.head_count", "block_count",
                          "attention.head_count_kv", "feed_forward_length",  "context_length"};
  int config[] = {8, 2, 1, 2, 16, 2};
  bool rejected = true;
  for (int family = 0; family < 2; family++) {
    char keys[6][64];
    PolyGgufKV kv[6] = {0};
    const char *arch = family ? "qwen3" : "gpt2";
    for (int i = 0; i < 6; i++) {
      snprintf(keys[i], sizeof(keys[i]), "%s.%s", arch, suffix[i]);
      kv[i] = (PolyGgufKV){.key = keys[i], .type = 4, .val.u64 = (uint64_t)config[i]};
    }
    float data[16] = {0};
    PolyDecodedTensor tensors[2] = {
        {.name = "token_embd.weight",
         .data = data,
         .shape = {2, 8},
         .ndim = 2,
         .numel = 16,
         .dtype = POLY_DECODED_F32}};
    tensors[1] = tensors[0];
    PolyGgufDecoded g = {.kv = kv, .n_kv = 6, .arch = arch, .tensors = tensors, .n_tensors = 2};
    PolyCtx *ctx = poly_ctx_new();
    PolyGenericImportOpts opts = {
        .ctx = ctx,
        .max_batch = 1,
        .max_seq_len = 2,
        .device = POLY_DEVICE_INTERP,
        .diagnostic = &diagnostic};
    diagnostic.severity = 0;
    PolyModel *model = model_type_find(arch)->from_gguf_decoded(&g, &opts);
    rejected &= !model && strcmp(diagnostic.code, "IMPORT_WEIGHT_MISMATCH") == 0 &&
                strstr(diagnostic.message, "duplicate") != NULL;
    poly_model_free(model);
    poly_ctx_destroy(ctx);
  }
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(hf, model_import_rejects_failed_weight_conversion_or_copy) {
  const char *config = "{\"model_type\":\"gpt2\",\"vocab_size\":32,\"n_embd\":16,"
                       "\"n_head\":2,\"n_layer\":1,\"n_positions\":8}";
  double payload[512] = {0};
  bool rejected = true;
  for (int kind = 0; kind < 2; kind++) {
    int64_t shape[] = {kind ? 32 : 1, kind ? 16 : 1}, len = 0;
    uint8_t *file = make_st_file(
        "transformer.wte.weight", kind ? "F64" : "F32", payload, kind ? sizeof(payload) : 4, shape,
        2, &len
    );
    const uint8_t *files[] = {file};
    PolyModel *model =
        poly_hf_load(config, (int)strlen(config), files, &len, 1, 1, 2, POLY_DEVICE_CPU, NULL);
    rejected = rejected && model == NULL;
    poly_model_free(model);
    free(file);
  }
  ASSERT_TRUE(rejected);
  PASS();
}

TEST(hf, gpt2_decoded_without_options_owns_context) {
  PolyHfDecoded hf = {0};
  hf.config =
      cJSON_Parse("{\"vocab_size\":32,\"n_embd\":16,\"n_head\":2,\"n_layer\":1,\"n_positions\":8}");
  ASSERT_NOT_NULL(hf.config);
  PolyModel *model = model_gpt2_from_hf_decoded(&hf, NULL);
  bool valid = model && poly_model_ctx(model);
  poly_model_free(model);
  cJSON_Delete(hf.config);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(hf, hf_load_tiny_gpt2) {
  const char *config = "{\"model_type\":\"gpt2\",\"vocab_size\":32,"
                       "\"n_embd\":16,\"n_head\":2,\"n_layer\":1,"
                       "\"n_positions\":8,\"layer_norm_epsilon\":1e-5}";

  /* Create a safetensors file with a few test weights */
  float wte_data[32 * 16];
  for (int i = 0; i < 32 * 16; i++)
    wte_data[i] = (float)i * 0.001f;

  int64_t wte_shape[] = {32, 16};
  int64_t file_len;
  uint8_t *file = make_st_file(
      "transformer.wte.weight", "F32", wte_data, sizeof(wte_data), wte_shape, 2, &file_len
  );

  const uint8_t *files[] = {file};
  int64_t lens[] = {file_len};

  PolyModel *inst =
      poly_hf_load(config, (int)strlen(config), files, lens, 1, 1, 8, POLY_DEVICE_AUTO, NULL);
  ASSERT_NOT_NULL(inst);

  /* Verify wte.weight was loaded */
  int n_params = poly_model_param_count(inst);
  for (int i = 0; i < n_params; i++) {
    if (strcmp(poly_model_param_name(inst, i), "wte.weight") == 0) {
      int64_t numel;
      float *data = poly_model_param_data(inst, i, &numel);
      ASSERT_INT_EQ(numel, 32 * 16);
      ASSERT_FLOAT_EQ(data[0], 0.0f, 1e-6f);
      ASSERT_FLOAT_EQ(data[1], 0.001f, 1e-6f);
      break;
    }
  }

  poly_model_free(inst);
  free(file);
  PASS();
}

TEST(hf, hf_load_ignores_attn_bias) {
  const char *config = "{\"model_type\":\"gpt2\",\"vocab_size\":32,"
                       "\"n_embd\":16,\"n_head\":2,\"n_layer\":1,"
                       "\"n_positions\":8,\"layer_norm_epsilon\":1e-5}";

  /* Create a safetensors file with attn.bias (should be ignored) */
  float bias_data[8 * 8];
  memset(bias_data, 0, sizeof(bias_data));
  int64_t bias_shape[] = {1, 1, 8, 8};
  int64_t file_len;
  uint8_t *file = make_st_file(
      "transformer.h.0.attn.bias", "F32", bias_data, sizeof(bias_data), bias_shape, 4, &file_len
  );

  const uint8_t *files[] = {file};
  int64_t lens[] = {file_len};

  /* Should not crash */
  PolyModel *inst =
      poly_hf_load(config, (int)strlen(config), files, lens, 1, 1, 8, POLY_DEVICE_AUTO, NULL);
  ASSERT_NOT_NULL(inst);

  poly_model_free(inst);
  free(file);
  PASS();
}

/* Frontend ops */

TEST(hf, poly_gather_basic) {
  PolyCtx *ctx = poly_ctx_new();

  /* table: (4, 3) weight matrix -- reshape buffer to give it a shape */
  int64_t table_shape[] = {4, 3};
  PolyUOp *table = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 12), table_shape, 2);

  /* indices: (2,) -- reshape buffer to give it a shape */
  int64_t idx_shape[] = {2};
  PolyUOp *indices = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_INT32, 2), idx_shape, 1);

  PolyUOp *result = poly_uop_gather(ctx, table, indices);
  ASSERT_NOT_NULL(result);
  PolyShape s = poly_uop_max_shape(ctx, result);
  ASSERT_INT_EQ(s.ndim, 2);
  ASSERT_INT_EQ(s.dims[0], 2); /* num indices */
  ASSERT_INT_EQ(s.dims[1], 3); /* embedding dim */
  if (s.dims) free(s.dims);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, poly_gather_2d_indices) {
  PolyCtx *ctx = poly_ctx_new();

  /* table: (10, 4) -- reshape buffer to give it a shape */
  int64_t table_shape[] = {10, 4};
  PolyUOp *table = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 40), table_shape, 2);

  /* indices: (2, 3) -- batch of indices, reshape buffer to give it a shape */
  int64_t idx_shape[] = {2, 3};
  PolyUOp *indices = poly_uop_reshape(ctx, poly_test_buffer(ctx, POLY_INT32, 6), idx_shape, 2);

  PolyUOp *result = poly_uop_gather(ctx, table, indices);
  ASSERT_NOT_NULL(result);
  PolyShape s = poly_uop_max_shape(ctx, result);
  ASSERT_INT_EQ(s.ndim, 3);
  ASSERT_INT_EQ(s.dims[0], 2); /* batch */
  ASSERT_INT_EQ(s.dims[1], 3); /* seq_len */
  ASSERT_INT_EQ(s.dims[2], 4); /* embed_dim */
  if (s.dims) free(s.dims);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, poly_layernorm_shape) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *x = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 24), (int64_t[]){2, 3, 4}, 3);

  PolyUOp *result = poly_uop_layernorm_apply(ctx, x, NULL, NULL, -1, 1e-5);
  ASSERT_NOT_NULL(result);
  PolyShape s = poly_uop_max_shape(ctx, result);
  ASSERT_INT_EQ(s.ndim, 3);
  ASSERT_INT_EQ(s.dims[0], 2);
  ASSERT_INT_EQ(s.dims[1], 3);
  ASSERT_INT_EQ(s.dims[2], 4);
  if (s.dims) free(s.dims);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, poly_linear_shape) {
  PolyCtx *ctx = poly_ctx_new();

  /* x: (2, 3, 4), weight: (8, 4), bias: (8,) */
  PolyUOp *x = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 24), (int64_t[]){2, 3, 4}, 3);
  PolyUOp *w = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 32), (int64_t[]){8, 4}, 2);
  PolyUOp *b = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 8), (int64_t[]){8}, 1);

  PolyUOp *result = poly_uop_linear_apply(ctx, x, w, b);
  ASSERT_NOT_NULL(result);

  PolyShape s = poly_uop_max_shape(ctx, result);
  ASSERT_INT_EQ(s.ndim, 3);
  ASSERT_INT_EQ(s.dims[0], 2);
  ASSERT_INT_EQ(s.dims[1], 3);
  ASSERT_INT_EQ(s.dims[2], 8);
  if (s.dims) free(s.dims);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, poly_linear_no_bias) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *x = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 32), (int64_t[]){4, 8}, 2);
  PolyUOp *w = poly_uop_reshape(ctx, poly_uop_buffer_f32(ctx, 128), (int64_t[]){16, 8}, 2);

  PolyUOp *result = poly_uop_linear_apply(ctx, x, w, NULL);
  ASSERT_NOT_NULL(result);

  PolyShape s = poly_uop_max_shape(ctx, result);
  ASSERT_INT_EQ(s.ndim, 2);
  ASSERT_INT_EQ(s.dims[0], 4);
  ASSERT_INT_EQ(s.dims[1], 16);
  if (s.dims) free(s.dims);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(hf, poly_causal_mask_shape) {
  PolyCtx *ctx = poly_ctx_new();

  PolyUOp *mask = poly_uop_causal_mask(ctx, 5);
  ASSERT_NOT_NULL(mask);
  PolyShape s = poly_uop_max_shape(ctx, mask);
  ASSERT_INT_EQ(s.ndim, 2);
  ASSERT_INT_EQ(s.dims[0], 5);
  ASSERT_INT_EQ(s.dims[1], 5);
  if (s.dims) free(s.dims);

  poly_ctx_destroy(ctx);
  PASS();
}

/* GPT-2 forward pass e2e */

TEST(hf, gpt2_forward_e2e) {
  GPT2Config cfg = {
      .vocab_size = 32,
      .n_embd = 16,
      .n_head = 2,
      .n_layer = 1,
      .max_seq_len = 8,
      .batch_size = 1,
      .norm_eps = 1e-5f};

  PolyModel *inst = poly_gpt2_into(NULL, &cfg, POLY_DEVICE_AUTO);
  ASSERT_NOT_NULL(inst);

  /* Initialize weights with small random values */
  int np = poly_model_param_count(inst);
  for (int i = 0; i < np; i++) {
    const char *name = poly_model_param_name(inst, i);
    int64_t numel = poly_model_buf_numel_named(inst, name);
    float *data = calloc((size_t)numel, sizeof(float));
    ASSERT_NOT_NULL(data);
    /* LayerNorm weights init to 1, biases to 0 */
    if (strstr(name, "ln_") && strstr(name, "weight")) {
      for (int64_t j = 0; j < numel; j++)
        data[j] = 1.0f;
    } else if (strstr(name, "bias")) {
      for (int64_t j = 0; j < numel; j++)
        data[j] = 0.0f;
    } else {
      for (int64_t j = 0; j < numel; j++)
        data[j] = 0.02f * ((float)(j % 100) / 100.0f - 0.5f);
    }
    ASSERT_INT_EQ(poly_model_upload_param(inst, i, data, (size_t)numel * sizeof(float)), 0);
    free(data);
  }

  /* Pinned GPT-style embedding inputs are integer token/position indices.
   * Use the typed byte API instead of the float-only convenience view. */
  int32_t token_data[8], position_data[8];
  for (int j = 0; j < 8; j++) {
    token_data[j] = j % 4;
    position_data[j] = j;
  }
  PolyIOBinding forward_io[] = {
      POLY_IO_BINDING_ARRAY("x", token_data, POLY_INT32),
      POLY_IO_BINDING_ARRAY("positions", position_data, POLY_INT32),
  };

  /* Run forward pass */
  int ret = poly_model_forward(inst, forward_io, 2);
  ASSERT_INT_EQ(ret, 0);

  /* Check output: (1, 8, 32) logits */
  int nb = poly_model_buf_count(inst);
  int out_idx = -1;
  for (int i = 0; i < nb; i++) {
    if (strcmp(poly_model_buf_name(inst, i), "output") == 0) {
      out_idx = i;
      break;
    }
  }
  ASSERT_TRUE(out_idx >= 0);

  int64_t numel;
  float *out = poly_model_buf_data(inst, out_idx, &numel);
  ASSERT_INT_EQ(numel, 1 * 8 * 32);

  /* Verify output is finite and not all zero */
  int all_zero = 1;
  for (int64_t i = 0; i < numel; i++) {
    ASSERT_TRUE(isfinite(out[i]));
    if (fabsf(out[i]) > 1e-10f) all_zero = 0;
  }
  ASSERT_FALSE(all_zero);

  float *baseline = malloc((size_t)numel * sizeof(*baseline));
  ASSERT_NOT_NULL(baseline);
  memcpy(baseline, out, (size_t)numel * sizeof(*baseline));

  int ir_len = 0, weights_len = 0;
  uint8_t *ir = poly_model_export_ir(inst, &ir_len);
  uint8_t *weights = poly_model_export_weights_ex(inst, &weights_len, POLY_EXPORT_WEIGHTS_PARAMS);
  ASSERT_NOT_NULL(ir);
  ASSERT_NOT_NULL(weights);

  PolyDevice place_devices[3] = {POLY_DEVICE_CPU, POLY_DEVICE_INTERP, POLY_DEVICE_AUTO};
  int n_place_devices = 2;
#ifdef POLY_HAS_CUDA
  if (poly_cuda_available()) place_devices[n_place_devices++] = POLY_DEVICE_CUDA;
#endif
  for (int d = 0; d < n_place_devices; d++) {
    PolyModel *placed = poly_model_from_ir(ir, ir_len, weights, weights_len, NULL);
    ASSERT_NOT_NULL(placed);
    ASSERT_INT_EQ(poly_model_set_device(placed, place_devices[d]), 0);
    ASSERT_INT_EQ(poly_model_forward(placed, forward_io, 2), 0);
    int64_t placed_numel = 0;
    float *placed_out = poly_model_buf_data_named(placed, "output", &placed_numel);
    ASSERT_NOT_NULL(placed_out);
    ASSERT_INT_EQ(placed_numel, numel);
    for (int64_t i = 0; i < numel; i++)
      ASSERT_FLOAT_EQ(placed_out[i], baseline[i], 2e-5f);
    poly_model_free(placed);
  }

  free(weights);
  free(ir);
  free(baseline);

  poly_model_free(inst);
  PASS();
}

/* GPT-2 training: loss decreases */

TEST(hf, gpt2_training_loss_decreases) {
  GPT2Config cfg = {
      .vocab_size = 32,
      .n_embd = 16,
      .n_head = 2,
      .n_layer = 1,
      .max_seq_len = 8,
      .batch_size = 1,
      .norm_eps = 1e-5f};

  PolyModel *inst = poly_gpt2_into(NULL, &cfg, POLY_DEVICE_AUTO);
  ASSERT_NOT_NULL(inst);

  /* Initialize weights with small random values */
  int np = poly_model_param_count(inst);
  for (int i = 0; i < np; i++) {
    const char *name = poly_model_param_name(inst, i);
    int64_t numel = poly_model_buf_numel_named(inst, name);
    float *data = calloc((size_t)numel, sizeof(float));
    ASSERT_NOT_NULL(data);
    if (strstr(name, "ln_") && strstr(name, "weight")) {
      for (int64_t j = 0; j < numel; j++)
        data[j] = 1.0f;
    } else if (strstr(name, "bias")) {
      for (int64_t j = 0; j < numel; j++)
        data[j] = 0.0f;
    } else {
      for (int64_t j = 0; j < numel; j++)
        data[j] = 0.02f * ((float)((j * 7 + 13) % 100) / 100.0f - 0.5f);
    }
    ASSERT_INT_EQ(poly_model_upload_param(inst, i, data, (size_t)numel * sizeof(float)), 0);
    free(data);
  }

  int32_t token_data[8], position_data[8];
  for (int j = 0; j < 8; j++) {
    token_data[j] = j % 4;
    position_data[j] = j;
  }
  PolyIOBinding train_io[] = {
      POLY_IO_BINDING_ARRAY("x", token_data, POLY_INT32),
      POLY_IO_BINDING_ARRAY("positions", position_data, POLY_INT32),
  };

  /* Configure Adam optimizer */
  int ret = poly_model_set_optimizer(inst, POLY_OPTIM_ADAM, 0.001f, 0.9f, 0.999f, 1e-8f, 0.0f);
  ASSERT_INT_EQ(ret, 0);

  /* Train for 5 steps */
  float losses[5];
  for (int step = 0; step < 5; step++) {
    ret = poly_model_train_step(inst, NULL, train_io, 2, &losses[step]);
    ASSERT_INT_EQ(ret, 0);
    ASSERT_TRUE(isfinite(losses[step]));
  }

  /* Loss should decrease */
  ASSERT_TRUE(losses[4] < losses[0]);

  /* All losses should be finite and positive (sum of squares) */
  for (int i = 0; i < 5; i++) {
    ASSERT_TRUE(losses[i] >= 0.0f);
    ASSERT_TRUE(isfinite(losses[i]));
  }

  poly_model_free(inst);
  PASS();
}

/* Unsupported model type */

TEST(hf, hf_load_unsupported_type) {
  const char *config = "{\"model_type\":\"llama\",\"vocab_size\":100}";
  PolyModel *inst =
      poly_hf_load(config, (int)strlen(config), NULL, NULL, 0, 1, 64, POLY_DEVICE_AUTO, NULL);
  ASSERT_TRUE(inst == NULL);
  PASS();
}
