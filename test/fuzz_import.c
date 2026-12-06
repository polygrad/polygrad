/* Decode public file formats, including successful-result ownership, without
 * executing imported entrypoints. Run each grammar in a separate corpus. */
#include "../src/bundle.h"
#include "../src/ctx.h"
#include "../src/ir.h"
#include "../src/safetensors.h"
#include "../src/loaders/gguf_decode.h"
#include "../src/loaders/onnx_loader.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *format;

int LLVMFuzzerInitialize(int *argc, char ***argv) {
  (void)argc;
  (void)argv;
  format = getenv("POLY_FUZZ_FORMAT");
  if (!format || (strcmp(format, "ir") && strcmp(format, "bundle") && strcmp(format, "gguf") &&
                  strcmp(format, "safetensors") && strcmp(format, "onnx"))) {
    fprintf(stderr, "Set POLY_FUZZ_FORMAT=ir|bundle|gguf|safetensors|onnx\n");
    exit(2);
  }
  /* Use the real encoder to seed the current IR version, alongside the frozen
   * older-format corpus. No hand-maintained copy of the wire schema. */
  const char *dir = getenv("POLY_FUZZ_SEED_DIR");
  if (dir && (!strcmp(format, "ir") || !strcmp(format, "bundle"))) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *value = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(2));
    PolyIrEntrypoint entry = {.name = "forward", .sink = poly_uop_sink1(ctx, value)};
    PolyIrSpec spec = {.ctx = ctx, .entrypoints = &entry, .n_entrypoints = 1};
    int len = 0;
    uint8_t *data = poly_ir_export(&spec, &len);
    assert(data);
    if (!strcmp(format, "bundle")) {
      int n = 0;
      uint8_t *bundle = poly_bundle_encode(data, len, NULL, 0, "{}", &n);
      free(data);
      data = bundle;
      len = n;
      assert(data);
    }
    char name[4096];
    int n = snprintf(name, sizeof(name), "%s/current", dir);
    assert(n > 0 && (size_t)n < sizeof(name));
    /* Keep the I/O outside assert() so NDEBUG builds still write the seed. */
    FILE *f = fopen(name, "wb");
    bool written = f && fwrite(data, 1, (size_t)len, f) == (size_t)len;
    if (f && fclose(f) != 0) written = false;
    assert(written);
    free(data);
    poly_ctx_destroy(ctx);
  }
  return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  if (size > INT_MAX) return 0;
  if (!strcmp(format, "gguf")) {
    PolyGgufDecoded *g = NULL;
    if (poly_gguf_decode(data, (int64_t)size, &g, NULL) == 0) {
      for (int i = 0; i < g->n_tensors; i++)
        free(poly_decoded_tensor_to_f32(&g->tensors[i]));
      poly_gguf_decoded_free(g);
    }
  } else if (!strcmp(format, "safetensors")) {
    int n = 0;
    char *metadata = NULL;
    PolySafetensorViewEx *views = poly_safetensors_decode_ex(data, (int64_t)size, &n, &metadata);
    for (int i = 0; i < n; i++) {
      free(poly_safetensors_to_f32(&views[i]));
      free(views[i].name);
    }
    free(views);
    free(metadata);
    PolySafetensorView *old = poly_safetensors_decode(data, (int)size, &n, &metadata);
    for (int i = 0; i < n; i++)
      free(old[i].name);
    free(old);
    free(metadata);
    uint64_t *offsets = NULL;
    views = poly_safetensors_index(data, (int64_t)size, (int64_t)size, &n, &offsets);
    for (int i = 0; i < n; i++)
      free(views[i].name);
    free(views);
    free(offsets);
  } else {
    PolyCtx *ctx = poly_ctx_new();
    assert(ctx);
    if (!strcmp(format, "ir")) {
      PolyIrSpec spec = {0};
      if (poly_ir_import_into(ctx, data, (int)size, &spec) == 0) poly_ir_spec_free(&spec);
    } else if (!strcmp(format, "bundle")) {
      PolyBundleSections sections;
      (void)poly_bundle_decode(data, (int)size, &sections);
      poly_model_free(poly_model_from_bundle_into(ctx, data, (int)size, POLY_DEVICE_INTERP, NULL));
    } else {
      poly_model_free(poly_onnx_load_into(ctx, data, (int64_t)size, NULL, POLY_DEVICE_INTERP, NULL)
      );
    }
    assert(ctx->n_tensors == 0);
    poly_ctx_destroy(ctx);
  }
  return 0;
}
