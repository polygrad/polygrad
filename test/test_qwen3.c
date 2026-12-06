/*
 * test_qwen3.c -- Qwen3 0.6B GGUF end-to-end tests
 *
 * Optional: requires GGUF model file. Set POLY_QWEN3_GGUF env var.
 *
 * Run: POLY_QWEN3_GGUF=/path/to/Qwen3-0.6B-Q8_0.gguf ./build/polygrad_test qwen3
 */

#include "test_harness.h"
#include "../src/codegen/codegen.h"
#include "../src/loaders/gguf_decode.h"
#include "../src/loaders/gguf_loader.h"
#include "../src/core.h"
#include "../src/model.h"
#include "../src/engine/schedule.h"
#include "../src/tokenizer.h"
#include "../vendor/cjson/cJSON.h"
#include <string.h>

/* GGUF file loading */
TEST(qwen3, invalid_cache_options) {
  PolyDiagnostic diagnostic = {0};
  ASSERT_EQ(poly_gguf_load(NULL, 0, 1, 0, 4, 5, POLY_DEVICE_CPU, &diagnostic), NULL);
  ASSERT_STR_EQ(diagnostic.code, "IMPORT_INVALID_ARGUMENT");
  PASS();
}

#define QWEN3_GGUF_EXPECTED_LEN 639447744LL
#define QWEN3_GGUF_EXPECTED_CRC32 0xa014a8efu

static const char *find_gguf_path(void) {
  const char *env = getenv("POLY_QWEN3_GGUF");
  if (env && env[0]) return env;
  return NULL;
}

static uint8_t *g_gguf_data = NULL;
static int64_t g_gguf_len = 0;
static PolyGgufDecoded *g_gguf = NULL;
static int g_gguf_state = 0; /* 0 unknown, 1 ok, 2 skip, 3 error */
static char g_gguf_error[256];

static uint32_t crc32_bytes(const uint8_t *data, int64_t len) {
  static uint32_t table[256];
  static int table_ready = 0;
  if (!table_ready) {
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t c = i;
      for (int j = 0; j < 8; j++)
        c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
      table[i] = c;
    }
    table_ready = 1;
  }

  uint32_t crc = 0xffffffffu;
  for (int64_t i = 0; i < len; i++)
    crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
  return crc ^ 0xffffffffu;
}

static int ensure_gguf(void) {
  if (g_gguf) return 1;
  if (g_gguf_state == 2) return 0;
  if (g_gguf_state == 3) return -1;

  const char *path = find_gguf_path();
  if (!path) {
    g_gguf_state = 2;
    return 0;
  }

  FILE *f = fopen(path, "rb");
  if (!f) {
    snprintf(g_gguf_error, sizeof(g_gguf_error), "failed to open %s", path);
    g_gguf_state = 3;
    return -1;
  }

  fseek(f, 0, SEEK_END);
  g_gguf_len = ftell(f);
  fseek(f, 0, SEEK_SET);
  g_gguf_data = malloc(g_gguf_len);
  if (fread(g_gguf_data, 1, g_gguf_len, f) != (size_t)g_gguf_len) {
    free(g_gguf_data);
    fclose(f);
    snprintf(g_gguf_error, sizeof(g_gguf_error), "failed to read %s", path);
    g_gguf_state = 3;
    return -1;
  }
  fclose(f);

  uint32_t crc = crc32_bytes(g_gguf_data, g_gguf_len);
  if (g_gguf_len != QWEN3_GGUF_EXPECTED_LEN || crc != QWEN3_GGUF_EXPECTED_CRC32) {
    snprintf(
        g_gguf_error, sizeof(g_gguf_error), "unexpected GGUF fixture len=%lld crc32=0x%08x",
        (long long)g_gguf_len, crc
    );
    free(g_gguf_data);
    g_gguf_data = NULL;
    g_gguf_state = 3;
    return -1;
  }

  if (poly_gguf_decode(g_gguf_data, g_gguf_len, &g_gguf, NULL) != 0 || !g_gguf) {
    free(g_gguf_data);
    g_gguf_data = NULL;
    snprintf(g_gguf_error, sizeof(g_gguf_error), "GGUF decode failed");
    g_gguf_state = 3;
    return -1;
  }
  g_gguf_state = 1;
  return 1;
}

#define SKIP_IF_NO_GGUF()                                                                          \
  do {                                                                                             \
    int _gguf_ok = ensure_gguf();                                                                  \
    if (_gguf_ok < 0) FAIL("%s", g_gguf_error);                                                    \
    if (!_gguf_ok) SKIP("POLY_QWEN3_GGUF not set");                                                \
  } while (0)

/* Helper: find I/O buffers */

static float *find_buf(PolyModel *inst, const char *name, int64_t *numel) {
  int nb = poly_model_buf_count(inst);
  for (int b = 0; b < nb; b++) {
    if (strcmp(poly_model_buf_name(inst, b), name) == 0) return poly_model_buf_data(inst, b, numel);
  }
  return NULL;
}

static int find_buf_index(PolyModel *inst, const char *name) {
  int nb = poly_model_buf_count(inst);
  for (int b = 0; b < nb; b++)
    if (strcmp(poly_model_buf_name(inst, b), name) == 0) return b;
  return -1;
}

static int argmax_f32(const float *data, int n) {
  int best = 0;
  float best_val = data[0];
  for (int i = 1; i < n; i++)
    if (data[i] > best_val) {
      best_val = data[i];
      best = i;
    }
  return best;
}

/* Tests */

TEST(qwen3, gguf_decode) {
  SKIP_IF_NO_GGUF();
  ASSERT_NOT_NULL(g_gguf);
  ASSERT_TRUE(g_gguf->n_tensors > 300);
  ASSERT_NOT_NULL(g_gguf->arch);
  ASSERT_STR_EQ(g_gguf->arch, "qwen3");
  PASS();
}

TEST(qwen3, config_from_gguf) {
  SKIP_IF_NO_GGUF();
  int dim = poly_gguf_kv_int(g_gguf, "qwen3.embedding_length", -1);
  int heads = poly_gguf_kv_int(g_gguf, "qwen3.attention.head_count", -1);
  int layers = poly_gguf_kv_int(g_gguf, "qwen3.block_count", -1);
  ASSERT_INT_EQ(dim, 1024);
  ASSERT_INT_EQ(heads, 16);
  ASSERT_INT_EQ(layers, 28);
  PASS();
}

TEST(qwen3, model_build_and_load) {
  SKIP_IF_NO_GGUF();
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyModel *inst =
      poly_gguf_load_into(ctx, g_gguf_data, g_gguf_len, 1, 25, 0, 0, POLY_DEVICE_AUTO, NULL);
  ASSERT_NOT_NULL(inst);
  ASSERT_TRUE(poly_model_ctx(inst) == ctx);

  /* Two I/O, two rotary AUX buffers, and checkpoint parameters. */
  int nb = poly_model_buf_count(inst);
  ASSERT_TRUE(nb >= 310);

  /* Check I/O buffers exist */
  int64_t numel;
  int x_idx = find_buf_index(inst, "x");
  ASSERT_TRUE(x_idx >= 0);
  int64_t x_shape[2] = {0};
  ASSERT_INT_EQ(poly_model_buf_shape(inst, x_idx, x_shape, 2), 2);
  ASSERT_INT_EQ(x_shape[0] * x_shape[1], 25); /* batch=1 * seq_len=25 */
  ASSERT_NOT_NULL(find_buf(inst, "output", &numel));
  ASSERT_INT_EQ(numel, 25 * 151936); /* batch * seq_len * vocab */

  poly_model_free(inst);
  /* The generic loader borrows the caller's context, even after model disposal. */
  ASSERT_NOT_NULL(poly_uop_const_int(ctx, 42));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(qwen3, forward_cpu) {
  SKIP_IF_NO_GGUF();
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyModel *inst =
      poly_gguf_load_into(ctx, g_gguf_data, g_gguf_len, 1, 25, 0, 0, POLY_DEVICE_AUTO, NULL);
  ASSERT_NOT_NULL(inst);

  /* Fill input with prompt "The capital of France is" */
  int32_t input_ids[25] = {785, 6722, 315, 9625, 374};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", input_ids, POLY_INT32)};
  int rc = poly_model_forward(inst, io, 1);
  ASSERT_INT_EQ(rc, 0);

  int64_t numel;
  float *out = find_buf(inst, "output", &numel);
  ASSERT_NOT_NULL(out);

  /* Check logits at last prompt position (pos 4) are finite */
  int V = 151936;
  float *logits = out + 4 * V;
  int n_nan = 0, n_inf = 0;
  for (int i = 0; i < V; i++) {
    if (isnan(logits[i])) n_nan++;
    if (isinf(logits[i])) n_inf++;
  }
  ASSERT_INT_EQ(n_nan, 0);
  ASSERT_INT_EQ(n_inf, 0);

  /* Greedy argmax should be "Paris" (id=12095) */
  int next_id = argmax_f32(logits, V);
  ASSERT_INT_EQ(next_id, 12095);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}

#ifdef POLY_HAS_CUDA
TEST(qwen3, forward_cuda) {
  if (!poly_cuda_available()) SKIP("no CUDA GPU");
  SKIP_IF_NO_GGUF();

  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyModel *inst =
      poly_gguf_load_into(ctx, g_gguf_data, g_gguf_len, 1, 25, 0, 0, POLY_DEVICE_AUTO, NULL);
  ASSERT_NOT_NULL(inst);
  poly_model_set_device(inst, POLY_DEVICE_CUDA);

  int32_t input_ids[25] = {785, 6722, 315, 9625, 374};
  PolyIOBinding io[] = {POLY_IO_BINDING_ARRAY("x", input_ids, POLY_INT32)};
  int rc = poly_model_forward(inst, io, 1);
  ASSERT_INT_EQ(rc, 0);

  int64_t numel;
  float *out = find_buf(inst, "output", &numel);
  ASSERT_NOT_NULL(out);

  /* Check logits at last prompt position are finite */
  int V = 151936;
  float *logits = out + 4 * V;
  int n_nan = 0;
  for (int i = 0; i < V; i++)
    if (isnan(logits[i])) n_nan++;
  ASSERT_INT_EQ(n_nan, 0);

  /* Same greedy argmax as CPU */
  int next_id = argmax_f32(logits, V);
  ASSERT_INT_EQ(next_id, 12095);

  poly_model_free(inst);
  poly_ctx_destroy(ctx);
  PASS();
}
#endif /* POLY_HAS_CUDA */

TEST(qwen3, tokenizer_json_rejected) {
  const char *json[] = {
      "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0}}}",
      "{\"model\":{\"type\":\"WordPiece\",\"vocab\":{\"a\":0}}}",
      "{\"model\":{\"type\":\"Unigram\",\"vocab\":[[\"a\",0]]}}",
      "{}",
      "invalid",
      ""};
  bool ok = true;
  for (size_t i = 0; i < sizeof(json) / sizeof(*json); i++) {
    PolyTokenizer *tok = poly_tokenizer_from_json(json[i], (int)strlen(json[i]));
    ok &= tok == NULL;
    poly_tokenizer_free(tok);
  }
  ASSERT_TRUE(ok);
  ASSERT_EQ(poly_tokenizer_from_json(NULL, 0), NULL);
  PASS();
}

TEST(qwen3, tokenizer_json_byte_bpe) {
  FILE *f = fopen("test/fixtures/tokenizer_byte_bpe.json", "rb");
  ASSERT_NOT_NULL(f);
  char raw[8192], diagnostic[256];
  size_t n = fread(raw, 1, sizeof(raw), f);
  fclose(f);
  ASSERT_TRUE(n > 0 && n < sizeof(raw));
  PolyTokenizer *tok = poly_tokenizer_from_json_ex(raw, (int)n, 1, diagnostic, sizeof(diagnostic));
  ASSERT_NOT_NULL(tok);
  int ids[8];
  int count = poly_tokenize(tok, "abc<end>ab", ids, 8);
  bool ok = count == 4 && ids[0] == 97 && ids[1] == 257 && ids[2] == 259 && ids[3] == 256 &&
            diagnostic[0] == '\0' && poly_tokenizer_bos_id(tok) == -1;
  char text[32];
  ok &= poly_detokenize(tok, ids, count, text, sizeof(text)) == 10 && !strcmp(text, "abc<end>ab");
  /* A byte span need not end in NUL; the legacy ABI still stops at the first NUL. */
  const char span[] = {'A', 0, 'B'};
  ok &= poly_tokenize_utf8(tok, span, sizeof(span), NULL, 8) == 3;
  ok &= poly_tokenize_utf8(tok, span, sizeof(span), ids, 8) == 3 && ids[0] == 65 && ids[1] == 0 &&
        ids[2] == 66;
  ok &= poly_detokenize(tok, ids, 3, text, sizeof(text)) == 3 && !memcmp(text, span, 3);
  ok &= poly_tokenize_utf8(tok, span, sizeof(span), ids, 2) == 2 && ids[1] == 0;
  ok &= poly_tokenize(tok, span, ids, 8) == 1 && ids[0] == 65;
  ok &= poly_tokenize_utf8(tok, NULL, 0, NULL, 8) == 0;
  ok &= poly_tokenize_utf8(tok, NULL, 1, NULL, 8) == -1;
  ok &= poly_tokenize_utf8(tok, span, SIZE_MAX, NULL, 8) == -1;
  ok &= poly_tokenize_utf8(tok, "A\0\xff", 3, NULL, 8) == -1;
  poly_tokenizer_free(tok);
  ASSERT_TRUE(ok);
  cJSON *config = cJSON_ParseWithLength(raw, n);
  ASSERT_NOT_NULL(config);
  cJSON_ReplaceItemInObjectCaseSensitive(config, "normalizer", cJSON_Parse("{\"type\":\"NFC\"}"));
  char *json = cJSON_PrintUnformatted(config);
  tok = poly_tokenizer_from_json_ex(json, (int)strlen(json), 1, diagnostic, sizeof(diagnostic));
  ok = !tok && strstr(diagnostic, "NFC") != NULL;
  poly_tokenizer_free(tok);
  tok = poly_tokenizer_from_json_ex(json, (int)strlen(json), 0, diagnostic, sizeof(diagnostic));
  ok &= tok && strstr(diagnostic, "NFC normalization skipped") != NULL;
  poly_tokenizer_free(tok);
  free(json);
  /* HF handles these tokens in two phases, which our single pass cannot do. */
  cJSON *added = cJSON_GetObjectItemCaseSensitive(config, "added_tokens");
  cJSON_AddItemToArray(
      added, cJSON_Parse("{\"id\":256,\"content\":\"ab\",\"special\":true,\"normalized\":true,"
                         "\"single_word\":false,\"lstrip\":false,\"rstrip\":false}")
  );
  json = cJSON_PrintUnformatted(config);
  tok = poly_tokenizer_from_json_ex(json, (int)strlen(json), 0, diagnostic, sizeof(diagnostic));
  ok &= !tok && strstr(diagnostic, "matching phases") != NULL;
  poly_tokenizer_free(tok);
  free(json);
  cJSON_Delete(config);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(qwen3, tokenizer_from_gguf) {
  SKIP_IF_NO_GGUF();
  PolyTokenizer *tok = poly_tokenizer_from_gguf(g_gguf);
  ASSERT_NOT_NULL(tok);
  ASSERT_INT_EQ(poly_tokenizer_vocab_size(tok), 151936);

  /* Encode "The capital of France is" */
  int ids[64];
  int n = poly_tokenize(tok, "The capital of France is", ids, 64);
  ASSERT_INT_EQ(n, 5);
  ASSERT_INT_EQ(ids[0], 785);
  ASSERT_INT_EQ(ids[1], 6722);
  ASSERT_INT_EQ(ids[2], 315);
  ASSERT_INT_EQ(ids[3], 9625);
  ASSERT_INT_EQ(ids[4], 374);

  /* Decode round-trip */
  char text[256];
  poly_detokenize(tok, ids, n, text, sizeof(text));
  ASSERT_STR_EQ(text, "The capital of France is");

  poly_tokenizer_free(tok);
  PASS();
}
