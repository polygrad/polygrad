/* Internal operation ownership. Public calls start independent scopes; known
 * internal calls explicitly share their parent's scope. No TLS/current-context
 * inference, allocation, or host callback is used on the diagnostic path. */
#ifndef POLY_ERROR_H
#define POLY_ERROR_H
#include "ctx.h"
#include <stdarg.h>

/* Internal runner outcomes, distinct from preparation failure (-2). They carry
 * known causes to the owning caller without writing a shared record in workers. */
enum { POLY_EXEC_ARITHMETIC = -3, POLY_EXEC_WASM_TRAP = -4 };

typedef struct PolyErrorScope {
  struct PolyErrorScope *previous;
  const char *operation; /* Internal operation names have static storage. */
  uint32_t operation_id;
  uint32_t outcome;
  bool has_error;
  /* Keep a private payload even for nested failures under allocation pressure.
   * Reserving stack space does not initialize/copy these bytes on success. */
  PolyDiagnostic diagnostic;
} PolyErrorScope;

void poly_diagnostic_init(PolyDiagnostic *out, const char *operation);
void poly_diagnostic_text(PolyDiagnostic *out, char *dst, size_t size, const char *text);
void poly_diagnostic_copy(const PolyDiagnostic *src, PolyDiagnostic *out, size_t size);
/* A borrowed backend record starts with severity=0. Initialize its payload only
 * on failure, preserving the first cause across cleanup and nested helpers. */
void poly_diagnostic_failure(
    PolyDiagnostic *out,
    const char *code,
    const char *phase,
    const char *device,
    const char *domain,
    int native_code,
    bool has_native,
    const char *message
);
/* Format only the first failure into caller-owned storage. The caller initializes
 * severity before sharing a record; nested helpers never reset that record. */
void poly_diagnostic_vsetf(
    PolyDiagnostic *out,
    const char *operation,
    const char *code,
    const char *phase,
    const char *fmt,
    va_list ap
);
void poly_diagnostic_setf(
    PolyDiagnostic *out,
    const char *operation,
    const char *code,
    const char *phase,
    const char *fmt,
    ...
);
/* Propagate a borrowed cause into another explicit owner, first failure wins. */
void poly_diagnostic_propagate(PolyDiagnostic *out, const PolyDiagnostic *cause);
/* Internal bookkeeping is inline so successful public calls do not cross ELF
 * PLT boundaries. Only failed completion touches the full owned record. */
static inline void poly_error_begin(PolyCtx *ctx, PolyErrorScope *scope, const char *operation) {
  scope->previous = ctx->error_scope;
  scope->operation = operation;
  scope->operation_id = ++ctx->next_operation_id;
  scope->outcome = 1;
  scope->has_error = false;
  ctx->error_scope = scope;
}
void poly_error_end_failed(PolyCtx *ctx, PolyErrorScope *scope);
static inline void poly_error_end(PolyCtx *ctx, PolyErrorScope *scope, int status) {
  if (status) {
    poly_error_end_failed(ctx, scope);
    return;
  }
  ctx->last_error_severity = 0;
  ctx->last_error_outcome = 3;
  ctx->last_error_operation_id = scope->operation_id;
  ctx->last_error_operation = scope->operation;
  ctx->error_scope = scope->previous;
}
PolyDiagnostic *poly_error_set(
    PolyCtx *ctx,
    const char *code,
    const char *phase,
    const char *message
);
static inline void poly_error_outcome(PolyCtx *ctx, uint32_t outcome) {
  if (!ctx || !ctx->error_scope) return;
  /* A later admission failure cannot undo an earlier attempted transfer. */
  if (outcome == 1 && ctx->error_scope->outcome == 2) return;
  ctx->error_scope->outcome = outcome;
}
void poly_error_import(PolyCtx *ctx, const PolyDiagnostic *cause);
/* End a speculative child without publishing a completed public operation.
 * Propagate only if its caller will fail, never for a rejected search candidate. */
void poly_error_finish_attempt(PolyCtx *ctx, PolyErrorScope *scope, bool propagate);

/* Internal Tensor.read -> realization route: keeps the read operation's cause.
 * This is not a public admission point and must have an active error scope. */
int poly_realize_tensors_in_scope(
    PolyCtx *ctx,
    PolyTensor **inputs,
    int n,
    PolyTensor **outputs,
    bool update_stats
);
int poly_buffer_read_in_scope(PolyCtx *ctx, PolyUOp *buf, void *dst, size_t nbytes);
int poly_buffer_write_in_scope(PolyCtx *ctx, PolyUOp *buf, const void *src, size_t nbytes);
int poly_buffer_ensure_allocated_in_scope(PolyCtx *ctx, PolyUOp *buf, PolyDevice device);
bool poly_verify_kernel_graph_in_scope(PolyCtx *ctx, PolyUOp *root);
#endif
