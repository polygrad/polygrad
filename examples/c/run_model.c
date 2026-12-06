/* Load a bundle with one float32 input "x" and one float32 "forward" output.
 * This example binds x=[1,2]; the model owns its shape and validates these bytes.
 * Build using the installed SDK:
 *   cc run_model.c $(pkg-config --cflags --libs polygrad) -o run_model
 * Run: ./run_model model.pgb X86
 * X86 and INTERP need no runtime compiler; CPU compiles kernels at runtime.
 */
#include <bundle.h>
#include <model.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

static uint8_t *read_model(const char *path, int *length) {
  FILE *file = fopen(path, "rb");
  if (!file) {
    perror(path);
    return NULL;
  }
  long size;
  uint8_t *bytes = NULL;
  if (fseek(file, 0, SEEK_END) || (size = ftell(file)) <= 0 || size > INT_MAX ||
      fseek(file, 0, SEEK_SET)) {
    fprintf(stderr, "model must be a nonempty seekable file of at most INT_MAX bytes\n");
  } else {
    bytes = malloc((size_t)size);
    if (bytes && fread(bytes, 1, (size_t)size, file) != (size_t)size) {
      free(bytes);
      bytes = NULL;
    }
    if (bytes) *length = (int)size;
  }
  if (fclose(file)) {
    free(bytes);
    bytes = NULL;
  }
  return bytes;
}

int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s model.pgb CPU|X86|INTERP|CUDA\n", argv[0]);
    return 2;
  }
  PolyDevice device = poly_device_by_name(argv[2]);
  if (device == POLY_DEVICE_AUTO) {
    fprintf(stderr, "unknown explicit device: %s\n", argv[2]);
    return 2;
  }
  int length = 0, result = 1;
  uint8_t *bytes = read_model(argv[1], &length);
  if (!bytes) return 1;
  PolyDiagnostic diagnostic;
  PolyCtx *ctx = poly_ctx_new_checked(&diagnostic, sizeof(diagnostic));
  PolyModel *model =
      ctx ? poly_model_from_bundle_into(ctx, bytes, length, device, &diagnostic) : NULL;
  void *output = NULL;
  size_t output_size = 0;
  if (!model) {
    fprintf(stderr, "cannot load model on %s: %s\n", argv[2], diagnostic.message);
    goto cleanup;
  }
  if (poly_model_entrypoint_output_count(model, "forward") != 1) {
    fprintf(stderr, "example requires one forward output\n");
    goto cleanup;
  }
  const char *name = poly_model_entrypoint_output_name(model, "forward", 0);
  int index = poly_model_find_buf(model, name);
  if (poly_model_buf_dtype_id(model, index) != poly_dtype_id_by_name("float32")) {
    fprintf(stderr, "example requires a float32 output\n");
    goto cleanup;
  }
  float input[] = {1, 2};
  PolyIOBinding binding = POLY_IO_BINDING_ARRAY("x", input, POLY_FLOAT32);
  /* The returned snapshot is caller-owned. A failure may follow a state update,
   * so report it instead of retrying the invocation. */
  if (poly_model_call_read(model, "forward", &binding, 1, NULL, 0, &output, &output_size, 1)) {
    poly_model_error_copy(model, &diagnostic, sizeof(diagnostic));
    fprintf(stderr, "%s\n", diagnostic.message);
    goto cleanup;
  }
  printf("%s:", name);
  for (size_t i = 0; i < output_size / sizeof(float); i++)
    printf(" %g", (double)((float *)output)[i]);
  putchar('\n');
  result = 0;
cleanup:
  free(output);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  free(bytes);
  return result;
}
