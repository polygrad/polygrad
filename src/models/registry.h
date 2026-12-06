#ifndef POLY_MODEL_REGISTRY_H
#define POLY_MODEL_REGISTRY_H

#include "../model.h"
#include "../loaders/hf_decode.h"
#include "../loaders/gguf_decode.h"
#include "../../vendor/cjson/cJSON.h"

typedef struct PolyImportPlan PolyImportPlan;

typedef struct {
  PolyCtx *ctx; /* NULL requests a standalone owning Model. */
  int max_batch, max_seq_len;
  int cache_capacity, prefill_chunk_size;
  PolyDevice device;
  PolyDiagnostic *diagnostic; /* Borrowed by this synchronous import. */
  PolyImportPlan *plan; /* Optional deferred weight delivery; library-internal. */
} PolyGenericImportOpts;

/* One static descriptor for config construction and decoded imports. A missing
 * callback is an unsupported capability, not a fallback to another model. */
typedef struct {
  const char *name, *tag;
  PolyModel *(*build)(PolyCtx *, const cJSON *, PolyDiagnostic *);
  PolyModel *(*from_hf_decoded)(const PolyHfDecoded *, const PolyGenericImportOpts *);
  PolyModel *(*from_gguf_decoded)(const PolyGgufDecoded *, const PolyGenericImportOpts *);
} PolyModelType;

const PolyModelType *model_type_find(const char *name);

/* Registry callbacks are library-internal, not independently callable ABI.
 * Private headers alone do not hide symbols in native shared-library builds. */
#if defined(__GNUC__)
#define MODEL_IMPORT_INTERNAL __attribute__((visibility("hidden")))
#else
#define MODEL_IMPORT_INTERNAL
#endif
/* Private dense topology shared by registry adapters. Defaults and checkpoint
 * naming/layout conversion belong to those adapters, not the public runtime. */
typedef struct {
  int dim, hidden_dim, heads, kv_heads, layers, vocab, batch, length;
  int head_dim, qk_norm, cache_capacity, prefill_chunk;
  double eps, theta, factor, low_freq, high_freq, original_context;
  bool tied;
  /* Existing Qwen execution boundaries; remove only with checkpoint/backend evidence. */
  bool materialize_intermediates;
} ModelTransformerConfig;

typedef struct {
  const char *label, *input, *output, *cos, *sin;
  const char *embedding, *norm, *head;
  const char *block, *attn_norm, *qkv[3], *qk_norm[2], *out, *ffn_norm;
  const char *gate, *up, *down;
} ModelTransformerNames;

MODEL_IMPORT_INTERNAL PolyModel *
model_transformer_build(PolyCtx *, const ModelTransformerConfig *, const ModelTransformerNames *, PolyDiagnostic *);

/* Shared cached-decoder entrypoint convention: tokens_decode, start_pos and
 * sampling.temperature. Sampling state is checkpointed AUX, never host RNG. */
MODEL_IMPORT_INTERNAL int model_decoder_sampler(PolyModel *, int, PolyTensor *, PolyUOp *);
MODEL_IMPORT_INTERNAL PolyModel *
model_whisper_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_qwen35_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);

MODEL_IMPORT_INTERNAL PolyModel *
model_gpt2_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_gpt2_from_gguf_decoded(const PolyGgufDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_llama_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_embeddinggemma2_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_qwen3_from_gguf_decoded(const PolyGgufDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_clip_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_vit_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_dinov2_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
MODEL_IMPORT_INTERNAL PolyModel *
model_dinov3_from_hf_decoded(const PolyHfDecoded *, const PolyGenericImportOpts *);
#undef MODEL_IMPORT_INTERNAL

#endif
