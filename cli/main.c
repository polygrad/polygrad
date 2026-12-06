#define _POSIX_C_SOURCE 200809L
#include "io.h"
#include "bundle.h"
#include "ir.h"
#include "model.h"
#include "models/models.h"
#include "safetensors.h"
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef POLY_CLI_VERSION
#define POLY_CLI_VERSION "development"
#endif

static void help(void) {
  puts("Polygrad " POLY_CLI_VERSION "\n"
       "  polygrad inspect MODEL [--json]\n"
       "  polygrad run MODEL [--entry NAME] [--device DEVICE]\n"
       "      [--inputs INPUTS.safetensors] --outputs OUTPUTS.safetensors\n"
       "      [--control NAME=INTEGER ...] [--force]\n\n"
       "  polygrad build CONFIG.json [--type TYPE] [--device DEVICE]\n"
       "      [--weights WEIGHTS.safetensors] --output MODEL [--force]\n\n"
       "MODEL is a portable Polygrad bundle, regardless of filename extension.\n"
       "Inputs and outputs preserve named tensor shapes, dtypes and storage bytes.\n"
       "The default entry is forward, or the sole entrypoint. No implicit training.\n"
       "Device defaults follow POLY_DEV/DEV. CPU compiles kernels at runtime;\n"
       "X86 (x86-64) and INTERP require no compiler. CUDA needs driver/NVRTC.\n"
       "One run executes once. State changes are process-local; readback failure\n"
       "does not roll back or retry execution. Files must remain unchanged while read.\n"
       "Build uses Model's poly.modeldef@1 config; --type also accepts untagged configs.\n"
       "Required weights must be supplied before saving a constructed model.\n"
       "Existing outputs require --force. Outputs may not alias input/model files.\n"
       "Exit codes: 0 success, 1 execution/file error, 2 invalid arguments.");
}
static int error(const char *message) {
  fprintf(stderr, "polygrad: %s\n", message);
  return 1;
}
static void json_string(const char *s) {
  if (!s) {
    fputs("null", stdout);
    return;
  }
  putchar('"');
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    if (*p == '"' || *p == '\\')
      printf("\\%c", *p);
    else if (*p < 32)
      printf("\\u%04x", *p);
    else
      putchar(*p);
  }
  putchar('"');
}
static void names(const char **values, int count) {
  putchar('[');
  for (int i = 0; i < count; i++) {
    if (i) putchar(',');
    json_string(values[i]);
  }
  putchar(']');
}
static const char *role(int value) {
  switch (value) {
  case POLY_IR_ROLE_PARAM:
    return "parameter";
  case POLY_IR_ROLE_INPUT:
    return "input";
  case POLY_IR_ROLE_TARGET:
    return "target";
  case POLY_IR_ROLE_OUTPUT:
    return "output";
  case POLY_IR_ROLE_AUX:
    return "auxiliary";
  default:
    return "unknown";
  }
}
static int inspect(const InputFile *file, int json) {
  PolyBundleSections sections;
  PolyIrSpec spec = {0};
  if (poly_bundle_decode(file->bytes, (int)file->length, &sections) ||
      poly_ir_import(sections.ir_data, sections.ir_len, &spec))
    return error("cannot decode portable model");
  /* The decoder already validated this wire header. Do not report the current
   * writer's version as the version of an older file. */
  const uint8_t *v = sections.ir_data + 4;
  uint32_t version =
      (uint32_t)v[0] | (uint32_t)v[1] << 8 | (uint32_t)v[2] << 16 | (uint32_t)v[3] << 24;
  if (json)
    printf("{\"bundle_version\":%u,\"ir_version\":%u,\"entrypoints\":[", sections.version, version);
  else
    printf("Polygrad bundle %u, PGIR %u\n", sections.version, version);
  for (int i = 0; i < spec.n_entrypoints; i++) {
    PolyIrEntrypoint *ep = &spec.entrypoints[i];
    if (json) {
      if (i) putchar(',');
      fputs("{\"name\":", stdout);
      json_string(ep->name);
      fputs(",\"inputs\":", stdout);
      names(ep->inputs, ep->n_inputs);
      fputs(",\"outputs\":", stdout);
      names(ep->outputs, ep->n_outputs);
      fputs(",\"objective\":", stdout);
      json_string(ep->objective);
      printf(",\"flags\":%u,\"signature\":", ep->flags);
      json_string(ep->n_inputs || ep->n_outputs ? "stored" : "empty_or_legacy");
      putchar('}');
    } else {
      printf("entry %s: %d inputs, %d outputs", ep->name, ep->n_inputs, ep->n_outputs);
      if (ep->objective) printf(", objective=%s", ep->objective);
      if (!ep->n_inputs && !ep->n_outputs) fputs(" (empty or legacy signature)", stdout);
      putchar('\n');
    }
  }
  if (json) fputs("],\"buffers\":[", stdout);
  for (int i = 0; i < spec.n_bufs; i++) {
    PolyIrBufEntry *b = &spec.bufs[i];
    if (json) {
      if (i) putchar(',');
      fputs("{\"name\":", stdout);
      json_string(b->name);
      fputs(",\"role\":", stdout);
      json_string(role(b->role));
      fputs(",\"dtype\":", stdout);
      json_string(poly_dtype_name(b->buffer->dtype));
      printf(
          ",\"trainable\":%s,\"transient_zero\":%s,\"capacity\":[", b->trainable ? "true" : "false",
          b->transient_zero ? "true" : "false"
      );
      for (int d = 0; d < b->ndim; d++)
        printf("%s%" PRId64, d ? "," : "", b->shape[d]);
      fputs("],\"bounds\":[", stdout);
    } else
      printf("%s %s: %s [", role(b->role), b->name, poly_dtype_name(b->buffer->dtype));
    for (int d = 0; d < b->ndim; d++) {
      int64_t lo, hi;
      PolyUOp *dim = poly_ir_signature_dim(spec.ctx, b->buffer, b->shape, b->ndim, d);
      poly_uop_minmax(spec.ctx, dim, &lo, &hi);
      if (json)
        printf("%s[%" PRId64 ",%" PRId64 "]", d ? "," : "", lo, hi);
      else if (lo == hi)
        printf("%s%" PRId64, d ? "," : "", lo);
      else
        printf("%s%" PRId64 "..%" PRId64, d ? "," : "", lo, hi);
    }
    fputs(json ? "]}" : "]\n", stdout);
  }
  if (json) fputs("],\"controls\":[", stdout);
  for (int i = 0; i < spec.n_controls; i++) {
    PolyIrControl *c = &spec.controls[i];
    int64_t lo, hi;
    poly_uop_minmax(spec.ctx, c->variable, &lo, &hi);
    if (json) {
      if (i) putchar(',');
      fputs("{\"entrypoint\":", stdout);
      json_string(c->entrypoint);
      fputs(",\"name\":", stdout);
      json_string(c->name);
      printf(",\"min\":%" PRId64 ",\"max\":%" PRId64 "}", lo, hi);
    } else
      printf("control %s.%s: %" PRId64 "..%" PRId64 "\n", c->entrypoint, c->name, lo, hi);
  }
  if (json) fputs("]}\n", stdout);
  /* Inspect decodes graph/interface data only. It never constructs a live Model
   * or realizes computed state. Keep that guarantee observable. */
  PolyCtxStats stats = {0};
  poly_ctx_stats(spec.ctx, &stats);
  int rc = stats.kernel_count || stats.mem_used ? error("inspection executed model data") : 0;
  poly_ir_spec_free(&spec);
  poly_ctx_destroy(spec.ctx);
  if (fflush(stdout) || ferror(stdout)) rc = error("cannot write inspection output");
  return rc;
}
static const char *select_entry(PolyModel *model, const char *requested) {
  int n = poly_model_entrypoint_count(model);
  for (int i = 0; i < n; i++) {
    const char *name = poly_model_entrypoint_name(model, i);
    if (!strcmp(name, requested ? requested : "forward")) return name;
  }
  return !requested && n == 1 ? poly_model_entrypoint_name(model, 0) : NULL;
}
static int run(
    const InputFile *file,
    const InputFile *input,
    const char *output,
    const char *entry,
    PolyDevice device,
    PolyControlBinding *controls,
    int n_controls,
    int force
) {
  PolyDiagnostic diagnostic;
  PolyCtx *ctx = poly_ctx_new_checked(&diagnostic, sizeof(diagnostic));
  PolyModel *model =
      ctx ? poly_model_from_bundle_into(ctx, file->bytes, (int)file->length, device, &diagnostic)
          : NULL;
  PolySafetensorViewEx *views = NULL;
  PolyIOBinding *bindings = NULL;
  PolySafetensorEntry *entries = NULL;
  int64_t(*shapes)[POLY_IR_MAX_DIMS] = NULL;
  void **outputs = NULL;
  size_t *sizes = NULL;
  uint8_t *encoded = NULL;
  int n_inputs = 0, n_outputs = 0, encoded_length = 0, rc = 1;
  if (!model) {
    error(diagnostic.message[0] ? diagnostic.message : "cannot load model on the requested device");
    goto done;
  }
  entry = select_entry(model, entry);
  if (!entry) {
    error("unknown or ambiguous entrypoint; specify --entry");
    goto done;
  }
  if (input->bytes) {
    views = poly_safetensors_decode_ex(input->bytes, (int64_t)input->length, &n_inputs, NULL);
    if (!views) {
      error("cannot decode named input tensors");
      goto done;
    }
  }
  if (n_inputs) {
    bindings = calloc((size_t)n_inputs, sizeof(*bindings));
    if (!bindings) {
      error("out of memory preparing input bindings");
      goto done;
    }
  }
  for (int i = 0; i < n_inputs; i++) {
    int width = poly_safetensor_dtype_size(views[i].dtype);
    if (width <= 0 || views[i].numel < 0 || (uint64_t)views[i].numel > SIZE_MAX / (unsigned)width) {
      error("input tensor size or dtype is invalid");
      goto done;
    }
    PolyDType dtype;
    if (!poly_safetensor_to_dtype(views[i].dtype, &dtype)) {
      error("unsupported input tensor dtype");
      goto done;
    }
    bindings[i] = (PolyIOBinding
    ){.name = views[i].name,
      .data = views[i].raw_data,
      .nbytes = (size_t)views[i].numel * (unsigned)width,
      .dtype_id = poly_dtype_id_by_name(poly_dtype_name(dtype)),
      .shape = views[i].shape,
      .ndim = views[i].ndim};
  }
  n_outputs = poly_model_entrypoint_output_count(model, entry);
  if (n_outputs < 0) {
    error("cannot query entrypoint outputs");
    goto done;
  }
  if (n_outputs) {
    outputs = calloc((size_t)n_outputs, sizeof(*outputs));
    sizes = calloc((size_t)n_outputs, sizeof(*sizes));
    shapes = calloc((size_t)n_outputs, sizeof(*shapes));
    entries = calloc((size_t)n_outputs, sizeof(*entries));
    if (!outputs || !sizes || !shapes || !entries) {
      error("out of memory preparing outputs");
      goto done;
    }
  }
  for (int i = 0; i < n_outputs; i++) {
    entries[i].name = poly_model_entrypoint_output_name(model, entry, i);
    /* Model signatures can repeat a buffer, but a named tensor file cannot.
     * Reject before call_read, which may mutate state before returning outputs. */
    for (int j = 0; j < i; j++)
      if (!strcmp(entries[i].name, entries[j].name)) {
        fprintf(stderr, "polygrad: duplicate output name '%s'\n", entries[i].name);
        goto done;
      }
    int b = poly_model_find_buf(model, entries[i].name);
    PolyDType dtype;
    if (!poly_dtype_by_id(poly_model_buf_dtype_id(model, b), &dtype) ||
        !poly_safetensor_from_dtype(dtype, &entries[i].dtype) ||
        !strcmp(entries[i].name, "__metadata__")) {
      error("output name or dtype cannot be encoded as safetensors");
      goto done;
    }
  }
  /* Exactly one invocation. A transport error can follow committed state writes. */
  if (poly_model_call_read(
          model, entry, bindings, n_inputs, controls, n_controls, outputs, sizes, n_outputs
      )) {
    PolyDiagnostic diagnostic;
    poly_model_error_copy(model, &diagnostic, sizeof(diagnostic));
    error(diagnostic.message);
    goto done;
  }
  for (int i = 0; i < n_outputs; i++) {
    int b = poly_model_find_buf(model, entries[i].name);
    entries[i].ndim = poly_model_buf_current_shape(model, b, shapes[i], POLY_IR_MAX_DIMS);
    if (entries[i].ndim < 0) {
      error("cannot read output tensor shape");
      goto done;
    }
    entries[i].shape = shapes[i];
    entries[i].data = outputs[i];
  }
  encoded = poly_safetensors_encode(entries, n_outputs, NULL, &encoded_length);
  if (!encoded) {
    error("cannot encode output tensors");
    goto done;
  }
  rc = output_write(output, encoded, (size_t)encoded_length, force) ? 1 : 0;
done:
  free(encoded);
  if (outputs)
    for (int i = 0; i < n_outputs; i++)
      free(outputs[i]);
  free(outputs);
  free(sizes);
  free(entries);
  free(shapes);
  free(bindings);
  if (views)
    for (int i = 0; i < n_inputs; i++)
      free(views[i].name);
  free(views);
  poly_model_free(model);
  poly_ctx_destroy(ctx);
  return rc;
}
static int build(
    const InputFile *config,
    const InputFile *weights,
    const char *type,
    PolyDevice device,
    const char *output,
    int force
) {
  PolyDiagnostic err = {0};
  /* The registry owns parsing, family dispatch, construction and context scope.
   * Export enforces each family's readiness contract after optional loading. */
  PolyModel *model = poly_model_from_config(
      NULL, type, (const char *)config->bytes, (int)config->length, device, &err
  );
  if (!model) return error(err.message);
  int length = 0, rc = 1;
  uint8_t *bytes = NULL;
  if (weights->bytes && poly_model_import_weights(model, weights->bytes, (int)weights->length)) {
    PolyDiagnostic diagnostic;
    poly_model_error_copy(model, &diagnostic, sizeof(diagnostic));
    error(diagnostic.message);
    goto done;
  }
  bytes = poly_model_save_bundle(model, &length);
  if (!bytes) {
    PolyDiagnostic diagnostic;
    poly_model_error_copy(model, &diagnostic, sizeof(diagnostic));
    error(diagnostic.message);
    goto done;
  }
  rc = output_write(output, bytes, (size_t)length, force) ? 1 : 0;
done:
  free(bytes);
  poly_model_free(model);
  return rc;
}
int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "--help")) {
    help();
    return 0;
  }
  if (argc == 2 && !strcmp(argv[1], "--version")) {
    puts(POLY_CLI_VERSION);
    return 0;
  }
  if (argc < 3 ||
      (strcmp(argv[1], "inspect") && strcmp(argv[1], "run") && strcmp(argv[1], "build"))) {
    help();
    return 2;
  }
  int inspection = !strcmp(argv[1], "inspect"), json = 0, force = 0, n_controls = 0, rc = 2;
  int construction = !strcmp(argv[1], "build");
  const char *entry = NULL, *device_name = NULL, *input_path = NULL, *output = NULL, *type = NULL;
  PolyControlBinding *controls = calloc((size_t)argc, sizeof(*controls));
  InputFile file = {0}, input = {0};
  if (!controls) return error("out of memory parsing arguments");
  for (int i = 3; i < argc; i++) {
    const char *option = argv[i];
    if (inspection && !strcmp(option, "--json") && !json) {
      json = 1;
      continue;
    }
    if (!inspection && !strcmp(option, "--force") && !force) {
      force = 1;
      continue;
    }
    if (inspection || i + 1 == argc) goto usage;
    const char *value = argv[++i];
    if (construction && !strcmp(option, "--type") && !type)
      type = value;
    else if (!construction && !strcmp(option, "--entry") && !entry)
      entry = value;
    else if (!strcmp(option, "--device") && !device_name)
      device_name = value;
    else if (!strcmp(option, construction ? "--weights" : "--inputs") && !input_path)
      input_path = value;
    else if (!strcmp(option, construction ? "--output" : "--outputs") && !output)
      output = value;
    else if (!construction && !strcmp(option, "--control")) {
      const char *eq = strchr(value, '=');
      char *end;
      if (!eq || eq == value || !eq[1]) goto usage;
      errno = 0;
      long long number = strtoll(eq + 1, &end, 10);
      if (errno || *end) goto usage;
      char *name = strndup(value, (size_t)(eq - value));
      if (!name) {
        rc = error("out of memory parsing control");
        goto done;
      }
      for (int k = 0; k < n_controls; k++)
        if (!strcmp(controls[k].name, name)) {
          free(name);
          goto usage;
        }
      controls[n_controls++] = (PolyControlBinding){.name = name, .value = (int64_t)number};
    } else
      goto usage;
  }
  if (!inspection && !output) goto usage;
  rc = 1;
  if (file_open(argv[2], &file, INT_MAX)) goto done;
  if (inspection) {
    rc = inspect(&file, json);
    goto done;
  }
  PolyDevice device = device_name ? poly_device_by_name(device_name) : poly_device_default();
  if (!poly_device_can_execute(device)) {
    error("device is unknown or not an executable backend");
    goto done;
  }
  size_t input_limit = construction ? INT_MAX : (SIZE_MAX < INT64_MAX ? SIZE_MAX : INT64_MAX);
  if (input_path && file_open(input_path, &input, input_limit)) goto done;
  if (output_check(output, &file, &input, force)) goto done;
  rc = construction ? build(&file, &input, type, device, output, force)
                    : run(&file, &input, output, entry, device, controls, n_controls, force);
  goto done;
usage:
  error("invalid or repeated option; use polygrad --help");
done:
  for (int i = 0; i < n_controls; i++)
    free((void *)controls[i].name);
  free(controls);
  file_close(&input);
  file_close(&file);
  return rc;
}
