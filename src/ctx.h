/* ctx.h -- PolyCtx struct definition (internal)
 *
 * Only files that need to access ctx fields directly include this.
 * Public API (poly_ctx_new, poly_ctx_destroy) is declared in polygrad.h.
 */

#ifndef POLY_CTX_H
#define POLY_CTX_H

#include "polygrad.h"
#include "arena.h"
#include "compiler_query.h"

/* Minimum allocation budget between automatic IR sweeps; large retained
 * graphs use a proportional budget so tracing cost is amortized. */
#define POLY_IR_COLLECTION_MIN_GROWTH ((size_t)1 << 20)

/* Internal cached UOp.key. Borrowed digest dies with its node. These storage
 * helpers require an owned UOp; keeping the cache outside public PolyUOp
 * preserves its ABI. Unsupported host metadata returns NULL from digest. */
const uint8_t *poly_uop_digest(PolyCtx *ctx, PolyUOp *root);
const uint8_t *poly_uop_cached_digest(const PolyUOp *u);
const uint8_t *poly_uop_cache_digest(PolyCtx *ctx, PolyUOp *u, const uint8_t digest[32]);

struct PolyCtx {
  struct PolyErrorScope *error_scope;
  /* Completed-result metadata stays hot; the owned failure payload is cold. */
  uint32_t last_error_severity;
  uint32_t last_error_outcome;
  uint32_t last_error_operation_id;
  const char *last_error_operation; /* Static operation name for clean snapshots. */
  uint32_t next_operation_id;
  /* Fits the existing native padding. Only private contexts consult the TLS
   * query owner; ordinary compiler paths need no TLS lookup or shifted caches. */
  bool compiler_query_active;
  PolyArena *arena;
  PolyArena *scratch;
  PolyMap *cse;
  /* C storage mechanics for Tinygrad's weak UOp objects. This registry is not
   * an owner; the IR mark/sweep decides which records survive. */
  PolyMap *uop_storage;
  size_t uop_storage_bytes;
  size_t uop_storage_high_water;
  /* Current Tinygrad schedule/__init__.py:schedule_cache. */
  PolyMap *schedule_cache;
  PolyMap *to_program_cache;
  PolyMap *runtime_cache;
  PolyMap *local_size_cache;
  /* Current Tinygrad engine/realize.py:graph_cache. */
  PolyMap *graph_cache;
  size_t runtime_artifact_entries;
  size_t runtime_artifact_live_bytes;
  size_t launch_count;
  size_t runtime_cache_hits;
  size_t runtime_cache_misses;
  size_t buffer_read_count;
  size_t buffer_read_bytes;
  size_t buffer_write_count;
  size_t buffer_write_bytes;
  size_t buffer_copy_count;
  size_t buffer_copy_bytes;
  uint64_t global_ops;
  uint64_t global_mem;
  double time_sum_s;
  uint64_t kernel_count;
  uint64_t mem_used;
  uint64_t mem_used_per_device[POLY_DEVICE_DISK + 1];
  PolyMap *mem_used_by_device;
  int stats_suppression_depth;
  PolyMap *shape_cache;
  PolyMap *buffers;
  /* C analogue of Tinygrad's weak UOp/Buffer ownership. Values are positive
   * retain counts encoded as uintptr_t. */
  PolyMap *retained_uops;
  /* Incremental physical reachability: direct owners plus edges from live
   * parents. Not IR ownership: logical roots and PROGRAM bodies are excluded. */
  PolyMap *residency_refs;
  PolyMap *residency_candidates;
  PolyMap *buffer_records; /* BUFFER key -> storage dependency record */
  PolyMap *buffer_owners; /* owned metadata (including children) -> record */
  bool residency_refs_valid;
  bool check_residency; /* POLY_CHECK_RESIDENCY: compare against declared owners before sweeping */
  bool gc_stress; /* Exercise allocation safe points even without a preceding release. */
#ifdef POLY_TESTING
  size_t residency_walk_count;
  size_t residency_sweep_count;
  size_t realize_scope_walk_count;
  bool residency_fail_stack_growth;
  int test_linear_limit; /* Zero uses the actual UOp source limit. */
#endif
  bool collection_requested;
  bool collection_dirty; /* runtime residency may have lost an owner */
  bool ir_collection_dirty; /* weak CSE/shape rows may have lost an owner */
  size_t ir_collection_baseline_bytes; /* UOp bytes after the last full IR sweep */
  bool collecting;
  int execution_depth;
  uint64_t execution_write_epoch; /* application writes attempted, excluding preparation failures */
  /* Pinned Tensor._device_seeds/_device_rng_counters, keyed by the exact
   * canonical DEVICE UOp. The state objects themselves are arena-owned. */
  PolyMap *rng_states;
  uint64_t rng_seed;
  uint32_t rng_device_count;
  PolyTensor **tensors;
  int n_tensors;
  int tensors_cap;
  uint64_t next_tensor_order;
  PolyJit *active_jit_capture, *jit_effects;
  struct PolyTensorCapture *tensor_capture, *optim_step;
  int32_t next_buf_tag;
  int64_t next_unique_id;
  PolyDevice preferred_device;
  PolyLogicalPolicy logical_policy;
  int kernel_policy; /* -1 Wasm GEMM only, 0 off, 1 all; environment sampled at creation */
  bool kernel_policy_locked;
  const struct PolyCompilePolicy *compile_policy; /* borrowed during a synchronous rewrite */
  bool cost_partition; /* Fixed with kernel selection at the first lowering. */
  bool partition_vectorize_map;
  size_t partition_max_bytes;
  bool gather_collapse; /* Fixed for the lifetime of the context's schedule cache. */
  PolyFrontendBufferReleaseFn frontend_buffer_release;
  PolyDiagnostic last_error; /* Read only when last_error_severity == 2. */
  PolyUOp *axis_literals[POLY_MAX_DIMS]; /* Weak, invalidated with CSE before each sweep. */
};

typedef PolyArenaMark PolyScratchMark;

PolyScratchMark poly_ctx_scratch_mark(PolyCtx *ctx);
void poly_ctx_scratch_rewind(PolyCtx *ctx, PolyScratchMark mark);
void *poly_ctx_scratch_alloc(PolyCtx *ctx, size_t size, size_t align);

/* Visit each node once across all roots in source order. The callback
 * returns the first source to visit, n_src for a leaf, or -1 on failure. */
bool poly_uop_walk(PolyUOp *const *roots, int n, int (*enter)(PolyUOp *, void *), void *data);

/* Visit admitted nodes once in source order, after their dependencies.
 * The returned set borrows the graph until the next collection. NULL means
 * traversal failed. A visitor may memoize immutable facts before a failure. */
typedef struct PolyUOpSet PolyUOpSet;
PolyUOpSet *poly_uop_visit(
    PolyCtx *ctx,
    PolyUOp *root,
    bool (*gate)(PolyUOp *),
    bool (*visit)(PolyCtx *, PolyUOp *)
);
static inline PolyUOpSet *poly_uop_reachable_set(PolyUOp *root) {
  return poly_uop_visit(NULL, root, NULL, NULL);
}
PolyUOpSet *poly_uop_reachable_devices(PolyUOp *root);
bool poly_uop_set_contains(const PolyUOpSet *set, const PolyUOp *node);
void poly_uop_set_free(PolyUOpSet *set);

PolyUOp **poly_toposort_scratch(PolyCtx *ctx, PolyUOp *root, int *n_out);
PolyUOp **poly_toposort_ex_user_scratch(
    PolyCtx *ctx,
    PolyUOp *root,
    int *n_out,
    bool (*gate)(PolyUOp *, void *),
    void *user_data,
    bool enter_calls
);

int64_t poly_ctx_next_unique_id(PolyCtx *ctx);
/* Borrowed cached shape only: never computes, allocates, or changes the cache. */
PolyShape poly_ctx_peek_shape(PolyCtx *ctx, const PolyUOp *u);
void poly_ctx_record_memory_alloc_exact(
    PolyCtx *ctx,
    PolyUOp *device_uop,
    PolyDevice backend,
    size_t nbytes
);
void poly_ctx_record_memory_free_exact(
    PolyCtx *ctx,
    PolyUOp *device_uop,
    PolyDevice backend,
    size_t nbytes
);
uint64_t poly_ctx_mem_used_for_device_uop(PolyCtx *ctx, PolyUOp *device_uop);
int poly_ctx_collect_before_allocation(PolyCtx *ctx, PolyUOp *transient_root);
bool poly_ctx_ir_collection_due(const PolyCtx *ctx);
void poly_ctx_root_acquired(PolyCtx *ctx, PolyUOp *root);
void poly_ctx_root_released(PolyCtx *ctx, PolyUOp *root);
void poly_ctx_buffer_changed(PolyCtx *ctx, PolyUOp *key);
bool poly_ctx_try_remove_buffer_record(PolyCtx *ctx, PolyUOp *key);
struct PolyBuffer;
void poly_ctx_buffer_handle_changed(PolyCtx *ctx, struct PolyBuffer *buffer);
int poly_ctx_collect_at_safe_point(PolyCtx *ctx);
void poly_ctx_reserve_unique_id(PolyCtx *ctx, int64_t id);
void poly_ctx_reserve_buf_tag(PolyCtx *ctx, int32_t tag);

#endif /* POLY_CTX_H */
