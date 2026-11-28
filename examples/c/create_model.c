/* Create model.pgb for run_model.c: float32 x=[a,b] -> result=[2*a,2*b].
 * Build with the installed SDK, or make build/examples/c/create_model.
 * Usage: create_model model.pgb [inputs.safetensors]
 */
#include <bundle.h>
#include <model.h>
#include <safetensors.h>
#include <stdio.h>
#include <stdlib.h>

static int write_bytes(const char *path, const void *bytes, int length) {
  FILE *file = fopen(path, "wb");
  if (!file) {
    perror(path);
    return 1;
  }
  int result = fwrite(bytes, 1, (size_t)length, file) == (size_t)length ? 0 : 1;
  if (fclose(file)) result = 1;
  return result;
}

int main(int argc, char **argv) {
  if ((argc != 2 && argc != 3) || poly_abi_version() != POLYGRAD_ABI_VERSION) return 1;
  PolyCtx *ctx = poly_ctx_new();
  if (!ctx) return 1;
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyModel *model = poly_model_new(ctx, NULL);
  PolyTensor *x = model ? poly_model_input(model, "x", POLY_FLOAT32, (int64_t[]){2}, 1) : NULL;
  PolyTensor *y = x ? poly_tensor_alu2(ctx, POLY_OP_ADD, x, x) : NULL;
  int result = 1, length = 0;
  uint8_t *bytes = NULL;
  PolyModelError error = {0};
  if (!y || poly_model_output(model, "result", y) ||
      poly_model_entrypoint(
          model, "forward", (const char *[]){"x"}, 1, (const char *[]){"result"}, 1, NULL
      ) ||
      poly_model_build(model, &error) || !(bytes = poly_model_save_bundle(model, &length)))
    goto cleanup;
  result = write_bytes(argv[1], bytes, length);
  if (!result && argc == 3) {
    free(bytes);
    float values[] = {1, 2};
    PolySafetensorEntry input = {"x", values, (int64_t[]){2}, 1, POLY_ST_F32};
    bytes = poly_safetensors_encode(&input, 1, NULL, &length);
    result = bytes ? write_bytes(argv[2], bytes, length) : 1;
  }
cleanup:
  free(bytes);
  poly_tensor_release(y);
  /* Input Tensor handles belong to the Model. */
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  return result;
}
