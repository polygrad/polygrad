/*
 * poly_ir.h -- Binary IR codec for tensor-level UOp graphs
 *
 * Current portable format: poly.ir.uops@23 (reads @19 and @22).
 * Scope: tensor-level graphs only (pre-scheduling).
 *        Pointer dtypes are rejected. UOp shape carries storage extent.
 *
 * Used by PolyModel for portable graph serialization.
 */

#ifndef POLY_IR_H
#define POLY_IR_H

#include "polygrad.h"
#include <stdint.h>

#define POLY_IR_VERSION 23
#define POLY_PROGRAM_VERSION 10
#define POLY_PROGRAM_GUARDED_DIVISION 11

#ifdef __cplusplus
extern "C" {
#endif

/* Buffer roles */

#define POLY_IR_ROLE_PARAM 0
#define POLY_IR_ROLE_INPUT 1
#define POLY_IR_ROLE_TARGET 2
#define POLY_IR_ROLE_OUTPUT 3
#define POLY_IR_ROLE_AUX 4
#define POLY_IR_MAX_DIMS 8

/* IR spec: graph + metadata */

/* Named interface/state entry. PARAM/AUX rows may name any exact logical
 * value UOp; INPUT/TARGET/OUTPUT rows normally name their logical storage.
 * The binary table has always stored a node index, so this does not add a new
 * wire representation. */
typedef struct {
  const char *name; /* e.g. "layers.0.weight", "x", "output" */
  uint8_t role; /* POLY_IR_ROLE_* */
  PolyUOp *buffer; /* exact named logical UOp (legacy field name) */
  int64_t shape[POLY_IR_MAX_DIMS]; /* capacity; see poly_ir_signature_dim */
  int ndim;
  bool trainable; /* PARAM default when absent in old IR payloads */
  bool trainable_set;
  bool transient_zero; /* AUX: allocate zero, omit live bytes from checkpoints */
} PolyIrBufEntry;

/* Resolve an axis in a validated named interface. Original C builders name
 * flat storage and put its fixed shape in the table; shaped UOps carry the
 * exact (possibly bounded) signature. Inspection and live Models share this. */
PolyUOp *poly_ir_signature_dim(
    PolyCtx *ctx,
    PolyUOp *value,
    const int64_t *capacity,
    int ndim,
    int axis
);

/* Named entrypoint (SINK) */
typedef struct {
  const char *name; /* e.g. "forward", "loss" */
  PolyUOp *sink; /* SINK UOp */
  const char **inputs; /* nullable explicit ABI input binding names */
  int n_inputs;
  const char **outputs; /* nullable explicit ABI output binding names */
  int n_outputs;
  const char *objective; /* nullable; must name one output when present */
  uint32_t flags;
} PolyIrEntrypoint;

/* Exact named logical boundary used by explicit non-uniform placement. The
 * portable program retains the boundary; a device assignment remains a
 * separate policy input. */
typedef struct {
  const char *name;
  PolyUOp **inputs;
  int n_inputs;
  PolyUOp *output;
} PolyIrModule;

/* Entrypoint-local external name for an existing bounded integer variable. */
typedef struct {
  const char *entrypoint;
  const char *name;
  PolyUOp *variable;
} PolyIrControl;

/* Input-only predicate Model, evaluated on host data before its target runs.
 * Nested predicates are forbidden. The embedded bytes use the ordinary IR
 * codec; no second expression language or executor is introduced. */
typedef struct {
  const char *entrypoint;
  const char *message;
  const uint8_t *ir;
  int ir_len;
} PolyIrRequirement;

/* Full IR spec: graph context + named buffers + named entrypoints */
typedef struct {
  PolyCtx *ctx; /* UOp context (not owned, caller manages) */
  PolyIrBufEntry *bufs; /* named buffer entries */
  int n_bufs;
  PolyIrEntrypoint *entrypoints;
  int n_entrypoints;
  PolyIrModule *modules;
  int n_modules;
  /* Import-owned graph references, released by poly_ir_spec_free. Zero for
   * caller-assembled export specs. Keep the context alive until spec_free. */
  PolyUOp **import_roots;
  int n_import_roots;
  PolyIrControl *controls;
  int n_controls;
  PolyIrRequirement *requirements;
  int n_requirements;
} PolyIrSpec;

/* Export */

/* Export a tensor-level IR spec to binary format.
 * Caller frees returned bytes.
 * Returns NULL on error (unsupported dtypes, etc). */
uint8_t *poly_ir_export(const PolyIrSpec *spec, int *out_len);

/* Import */

/* Import binary IR into a fresh PolyIrSpec.
 * Creates a new PolyCtx and reconstructs the UOp graph.
 * Caller must eventually:
 *   - free spec->bufs (and each name string)
 *   - free spec->entrypoints (and each name string)
 *   - free spec->modules (and each name/input array)
 *   - poly_ctx_destroy(spec->ctx)
 * Returns 0 on success, -1 on error. */
int poly_ir_import(const uint8_t *data, int len, PolyIrSpec *out);

/* Reconstruct fresh storage identities in a borrowed idle context. Failure
 * releases only import ownership; collect can reclaim abandoned nodes. */
int poly_ir_import_into(PolyCtx *ctx, const uint8_t *data, int len, PolyIrSpec *out);

/* Free an imported PolyIrSpec (frees names, arrays; does NOT destroy ctx). */
void poly_ir_spec_free(PolyIrSpec *spec);

/* Internal executable-graph codec used by Model program export.  It shares
 * the graph/interface tables above, but uses a distinct ABI-bound format that
 * permits lowered pointer dtypes, PROGRAM metadata, SOURCE and BINARY nodes.
 * It is not portable PGIR and must never be used as a placement source. */
uint8_t *poly_program_graph_export(const PolyIrSpec *spec, int *out_len);
int poly_program_graph_import(const uint8_t *data, int len, PolyIrSpec *out);

#ifdef __cplusplus
}
#endif

#endif /* POLY_IR_H */
