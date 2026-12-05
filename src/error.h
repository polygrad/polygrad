/* Internal operation ownership. Public calls start independent scopes; known
 * internal calls explicitly share their parent's scope. No TLS/current-context
 * inference, allocation, or host callback is used on the diagnostic path. */
#ifndef POLY_ERROR_H
#define POLY_ERROR_H
#include "core.h"

typedef struct PolyErrorScope {
  struct PolyErrorScope *previous;
  const char *operation; /* Internal operation names have static storage. */
  uint32_t operation_id;
  uint32_t outcome;
  bool has_error;
  /* Initialized only when recording a failure, never read on ordinary success. */
  PolyDiagnostic diagnostic;
} PolyErrorScope;

void poly_diagnostic_init(PolyDiagnostic *out, const char *operation);
void poly_diagnostic_text(PolyDiagnostic *out, char *dst, size_t size, const char *text);
void poly_diagnostic_copy(const PolyDiagnostic *src, PolyDiagnostic *out, size_t size);
void poly_error_begin(PolyCtx *ctx, PolyErrorScope *scope, const char *operation);
void poly_error_end(PolyCtx *ctx, PolyErrorScope *scope, int status);
PolyDiagnostic *poly_error_set(
    PolyCtx *ctx,
    const char *code,
    const char *phase,
    const char *message
);
void poly_error_outcome(PolyCtx *ctx, uint32_t outcome);

/* Internal Tensor.read -> realization route: keeps the read operation's cause.
 * This is not a public admission point and must have an active error scope. */
int poly_realize_tensors_in_scope(
    PolyCtx *ctx,
    PolyTensor **inputs,
    int n,
    PolyTensor **outputs,
    bool update_stats
);
bool poly_verify_kernel_graph_in_scope(PolyCtx *ctx, PolyUOp *root);
#endif
