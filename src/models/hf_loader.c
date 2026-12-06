/*
 * hf_loader.c -- HuggingFace model loader (thin auto-dispatch wrapper)
 *
 * Decodes config.json + safetensors, looks up model by model_type,
 * dispatches to model-owned import function. Zero model-specific logic.
 */

#define _POSIX_C_SOURCE 200809L
#include "hf_loader.h"
#include "registry.h"
#include "../error.h"
#include <stdio.h>

static PolyModel *hf_load(
    PolyCtx *ctx,
    const char *config_json,
    int config_len,
    const uint8_t **weight_files,
    const int64_t *weight_lens,
    int n_weight_files,
    int max_batch,
    int max_seq_len,
    PolyDevice device,
    PolyDiagnostic *diagnostic
) {
  if (diagnostic) poly_diagnostic_init(diagnostic, __func__);

  /* 1. Generic decode */
  PolyHfDecoded *hf = NULL;
  if (poly_hf_decode(
          config_json, config_len, weight_files, weight_lens, n_weight_files, &hf, diagnostic
      ) != 0 ||
      !hf)
    return NULL;

  /* 2. Lookup model descriptor */
  const PolyModelType *desc = model_type_find(hf->model_type);
  if (!desc || !desc->from_hf_decoded) {
    poly_diagnostic_setf(
        diagnostic, __func__, "IMPORT_UNSUPPORTED_MODEL", "import.hf",
        desc ? "%s does not support HF import" : "unsupported model_type '%s'",
        desc ? desc->name : hf->model_type
    );
    poly_hf_decoded_free(hf);
    return NULL;
  }

  /* 3. Dispatch to model-owned importer */
  PolyGenericImportOpts opts = {
      .ctx = ctx,
      .diagnostic = diagnostic,
      .max_batch = max_batch,
      .max_seq_len = max_seq_len,
      .device = device,
  };
  PolyModel *inst = desc->from_hf_decoded(hf, &opts);

  if (!inst)
    poly_diagnostic_setf(
        diagnostic, __func__, "IMPORT_INTERNAL", "import.hf", "model import failed"
    );

  /* 4. Cleanup */
  poly_hf_decoded_free(hf);
  return inst;
}

PolyModel *poly_hf_load(
    const char *config_json,
    int config_len,
    const uint8_t **weight_files,
    const int64_t *weight_lens,
    int n_weight_files,
    int max_batch,
    int max_seq_len,
    PolyDevice device,
    PolyDiagnostic *diagnostic
) {
  return hf_load(
      NULL, config_json, config_len, weight_files, weight_lens, n_weight_files, max_batch,
      max_seq_len, device, diagnostic
  );
}

PolyModel *poly_hf_load_into(
    PolyCtx *ctx,
    const char *config_json,
    int config_len,
    const uint8_t **weight_files,
    const int64_t *weight_lens,
    int n_weight_files,
    int max_batch,
    int max_seq_len,
    PolyDevice device,
    PolyDiagnostic *diagnostic
) {
  if (!ctx) {
    if (diagnostic) poly_diagnostic_init(diagnostic, __func__);
    poly_diagnostic_setf(
        diagnostic, __func__, "IMPORT_INVALID_ARGUMENT", "import.hf", "context is required"
    );
    return NULL;
  }
  return hf_load(
      ctx, config_json, config_len, weight_files, weight_lens, n_weight_files, max_batch,
      max_seq_len, device, diagnostic
  );
}
