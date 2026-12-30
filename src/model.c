/*
 * poly_model.c -- Runtime for portable tensor-level models
 *
 * Product layer above the tinygrad-aligned compiler core.
 * Owns ABI names, binding metadata, entrypoints, and optimizer state.
 * Buffer residency is owned by PolyCtx through ctx->buffers.
 */

#define _POSIX_C_SOURCE 200809L
#include "model.h"
#include "error.h"
#include "runtime/checked.h"
#include "model_internal.h"
#include "model_metadata.h"
#include "../vendor/cjson/cJSON.h"
#include "ctx.h"
#include "uop/ops.h"
#include "uop/upat.h"
#include "placer.h"
#include "utils.h"
#include "ir.h"
#include "safetensors.h"
#include "tensor_internal.h"
#include "nn/optim.h"
#include "engine/jit.h"
#include "engine/realize.h"
#include "engine/schedule.h"
#include "device.h"
#include "runtime_webgpu.h"
#include "codegen/codegen.h" /* poly_cuda_available (POLY_HAS_CUDA) */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>
#include <limits.h>
#include <math.h>
#include <float.h>

/* Internal types */

typedef struct {
  char *name;
  uint8_t role;
  uint32_t flags;
  PolyUOp *buffer; /* mutable current runtime physical identity */
  PolyUOp *logical_value; /* exact named node in the immutable portable program */
  PolyUOp *logical_buffer; /* Model runtime storage identity */
  PolyUOp *capture_buffer; /* immutable pre-policy physical identity; may alias logical */
  int64_t shape[POLY_IR_MAX_DIMS];
  int64_t current_shape[POLY_IR_MAX_DIMS]; /* last successful invocation, not capacity */
  bool dynamic;
  int dynamic_axis;
  int ndim;
  int64_t numel;
  bool trainable; /* PARAMs can be frozen while still saved as weights */
  bool needs_weights;
} NamedBuf;

/* Model inputs may use CreationMixin.empty's zero-origin bounded view.
 * This is not a full-storage identity: keep the core identity predicate strict
 * and preserve the SHRINK in the executable when substituting its backing. */
static const PolyUOp *model_storage_identity(PolyCtx *ctx, PolyUOp *value) {
  const PolyUOp *identity = poly_uop_get_buffer_identity(value);
  if (identity) return identity;
  if (!value || value->op != POLY_OP_SHRINK || value->n_src != 3) return NULL;
  int ndim = poly_uop_ndim(ctx, value);
  if (ndim < 1 || ndim > POLY_IR_MAX_DIMS) return NULL;
  identity = poly_uop_get_buffer_identity(value->src[0]);
  if (!identity) return NULL;
  for (int d = 0; d < ndim; d++) {
    PolyUOp *start = ndim == 1 ? value->src[1] : value->src[1]->src[d];
    int64_t offset;
    if (poly_uop_const_i64(start, &offset) != 0 || offset != 0) return NULL;
    PolyUOp *dim = poly_uop_shape_dim(ctx, value, d);
    PolyUOp *capacity = poly_uop_shape_dim(ctx, value->src[0], d);
    if (dim && dim->op != POLY_OP_CONST) {
      int64_t lo, hi, extent;
      if (poly_uop_const_i64(capacity, &extent) != 0) return NULL;
      poly_uop_minmax(ctx, dim, &lo, &hi);
      if (lo < 0 || hi != extent) return NULL;
    } else {
      int64_t extent;
      if (dim != capacity || poly_uop_const_i64(dim, &extent) != 0) return NULL;
    }
  }
  return identity;
}

static PolyUOp *model_signature_dim(PolyCtx *ctx, const NamedBuf *b, int axis) {
  return poly_ir_signature_dim(ctx, b->logical_value, b->shape, b->ndim, axis);
}

/* CreationMixin.empty: capacity at vmax, then shrink_to the declared shape.
 * Inner bounded axes retain capacity strides, including on host transfers. */
static PolyUOp *model_storage_view(
    PolyCtx *ctx,
    PolyUOp *buffer,
    const int64_t *capacity,
    PolyUOp **dims,
    int ndim
) {
  PolyUOp *view = poly_uop_reshape(ctx, buffer, (int64_t *)capacity, ndim);
  PolyUOp *starts[POLY_IR_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    starts[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  return view ? poly_uop_shrink_symbolic(ctx, view, starts, dims, ndim) : NULL;
}

static PolyUOp *model_concrete_view(PolyCtx *ctx, const NamedBuf *b, const int64_t *shape) {
  PolyUOp *dims[POLY_IR_MAX_DIMS];
  for (int d = 0; d < b->ndim; d++)
    dims[d] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(shape[d]));
  return model_storage_view(ctx, b->buffer, b->shape, dims, b->ndim);
}

/* Only packed prefixes can use raw byte transfers. Other bounded views need
 * a graph copy that respects the capacity strides, not a second host layout. */
static bool model_view_is_prefix(const NamedBuf *b, const int64_t *shape) {
  bool singleton_prefix = true;
  for (int d = 0; d < b->ndim; d++) {
    if (shape[d] != b->shape[d] && !singleton_prefix) return false;
    singleton_prefix &= shape[d] == 1;
  }
  return true;
}

static PolyTensor *model_result_storage(PolyCtx *, const NamedBuf *, const int64_t *);
static int model_run_copies(PolyCtx *, PolyUOp **, int);

static bool named_buf_nbytes_checked(const NamedBuf *b, size_t *out) {
  if (out) *out = 0;
  if (!b || !out || !b->buffer || b->numel < 0) return false;
  size_t itemsize = poly_dtype_itemsize(b->buffer->dtype);
  if (itemsize == 0 || (uint64_t)b->numel > (uint64_t)SIZE_MAX / itemsize) return false;
  *out = (size_t)b->numel * itemsize;
  return true;
}

static size_t named_buf_nbytes(const NamedBuf *b) {
  size_t out = 0;
  return named_buf_nbytes_checked(b, &out) ? out : 0;
}

/* Model's zero-initialized ABI storage is an extension. Allocate it on the
 * physical device (Tinygrad Buffer.allocate), without a permanent CPU shadow.
 * Existing captured storage must neither be zeroed nor read back here. */
static int model_allocate_binding(PolyCtx *ctx, PolyUOp *buffer, size_t nbytes, bool zero) {
  if (!nbytes) return 0;
  PolyBuffer *existing = poly_buffer_get(ctx, buffer);
  if (existing) return existing->nbytes >= nbytes ? 0 : -1;
  PolyDevice device = poly_uop_device(buffer);
  if (poly_buffer_ensure_device_allocated(ctx, buffer, device) != 0) return -1;
  /* Host-addressable does not imply the host-staging allocator: INTERP and
   * WASM can use distinct allocators. Initialize the physical residency itself
   * so later placement cannot retain a second full-size host allocation. */
  if (poly_device_is_host_addressable(device)) {
    PolyBuffer *storage = poly_buffer_get(ctx, buffer);
    if (!storage || !storage->ptr || storage->nbytes < nbytes) return -1;
    if (zero) memset(storage->ptr, 0, nbytes);
    return poly_buffer_mark_residency_written(ctx, buffer, device);
  }
  if (!zero) return 0;
  void *initial = calloc(1, nbytes);
  if (!initial) return -1;
  int rc = poly_buffer_write_in_scope(ctx, buffer, initial, nbytes);
  free(initial);
  return rc;
}

/* Staging belongs to this copy, not either binding. In particular, copying
 * into a placement candidate must not attach a host mirror to the old owner. */
static int model_copy_binding(PolyCtx *ctx, PolyUOp *dst, PolyUOp *src, size_t nbytes) {
  if (!nbytes || dst == src) return 0;
  void *data = malloc(nbytes);
  if (!data) return -1;
  int rc = poly_buffer_read_in_scope(ctx, src, data, nbytes);
  if (rc == 0) rc = poly_buffer_write_in_scope(ctx, dst, data, nbytes);
  free(data);
  return rc;
}

typedef struct {
  int kind;
  float lr, beta1, beta2, eps, weight_decay;
  float momentum;
  bool nesterov;
  bool classic;
  int step;
  int n_groups;
  float *group_values; /* [lr, decay] per parameter; one atomic storage write */
} OptimState;

/* C-owned form of Tinygrad's `(LINEAR, var_vals)` execution tuple. */
typedef struct {
  PolyUOp *linear;
  PolyVarBinding *var_bindings;
  int n_var_bindings;
} PolyLinearEntry;

/* Value-and-grad metadata (built lazily on first train call) */

typedef struct {
  PolyUOp *combined_sink; /* combined fwd+bwd SINK */
  int entrypoint_index; /* topology is sealed; state writes do not change this key */
  int objective_buffer_index;
  PolyLinearEntry executable;
  PolyUOp *loss_out_buf; /* BUFFER UOp for loss output */
  PolyUOp **grad_out_bufs; /* [n_params] gradient BUFFER UOps */
  float **grad_datas; /* [n_params] gradient host data */
  PolyUOp **grad_uops; /* [n_params] raw gradient UOp expressions */
  PolyUOp *loss_value; /* loss value UOp (pre-store) */
  float loss_data; /* scalar loss value */
} VagState;

/* Training state (optimizer graph, built lazily) */

typedef struct {
  PolyUOp *combined_sink; /* fwd+bwd+optimizer SINK */
  PolyLinearEntry executable;
  PolyUOp *loss_out_buf; /* BUFFER UOp for loss scalar output */
  float loss_data; /* scalar loss value after step */

  /* Momentum/first-moment buffers. For SGD this is tinygrad's b[] state; for
   * Adam/AdamW this is m[]. */
  PolyUOp **m_bufs; /* [n_params] momentum/first moment BUFFER UOps */
  PolyUOp **v_bufs; /* [n_params] second moment BUFFER UOps */
  int n_moment_bufs;

  /* Adam beta-power scalar buffers (tinygrad b1_t/b2_t). */
  PolyUOp *bc1_buf;
  PolyUOp *bc2_buf;
  float bc1_data;
  float bc2_data;
} TrainState;

/* One public Model owns training. The small configuration is inline; expensive
 * graphs are optional and allocated on first use. Candidate Model copies keep
 * replacement transactional without a second public handle or rebind protocol. */
typedef struct {
  VagState *vag;
  TrainState *train;
  OptimState optim;
} PolyTrainState;

typedef struct {
  char *name;
  uint8_t role;
  uint32_t flags;
  PolyTensor *tensor;
  PolyUOp *buffer; /* portable logical binding identity */
  PolyUOp *physical_buffer; /* exact default runtime identity, when constructed */
  PolyUOp *initial_data_buffer; /* exact capture-time residency source */
  bool snapshot_residency_retained; /* owns fresh snapshot bytes until build adopts them */
  PolyUOp *declared_logical_value; /* exact source Tensor root named by this binding */
  PolyUOp *declared_physical_value; /* exact current value to snapshot, never rewritten */
  bool needs_snapshot;
  bool trainable;
  int64_t shape[POLY_IR_MAX_DIMS];
  int ndim;
} BuildBinding;

typedef struct {
  PolyUOp **keys;
  PolyBuffer **heads;
  PolyBuffer *saved_heads;
  int n;
  int n_retained;
} BuildBufferTransaction;

typedef struct {
  char *name;
  char **inputs;
  int n_inputs;
  char **outputs;
  int n_outputs;
  char *objective;
  uint32_t flags;
} BuildEntrypoint;

typedef struct {
  char *name;
  PolyUOp *sink; /* mutable current runtime physical root */
  PolyUOp *logical_sink; /* portable IR/inlining entrypoint */
  PolyUOp *capture_sink; /* immutable pre-policy physical root; may alias logical */
  bool writes_state, writes_transient; /* Derived from named STORE destinations. */
  PolyUOp *view_bounds; /* Derived from read/write views, never serialized. */
  char **inputs;
  int n_inputs;
  char **outputs;
  int n_outputs;
  char *objective;
  uint32_t flags;
} RuntimeEntrypoint;

typedef struct {
  char *name;
  PolyUOp **logical_inputs;
  int n_inputs;
  PolyUOp *logical_output;
} RuntimeModule;

typedef struct {
  PolyModelOptions opts;

  BuildBinding *bindings;
  int n_bindings;
  int bindings_cap;

  BuildEntrypoint *entrypoints;
  int n_entrypoints;
  int entrypoints_cap;

  char **scopes;
  int n_scopes;
  int scopes_cap;
} PolyModelBuildState;

/* Internal calls share the owning public Model operation. */
static PolyStatus poly_model_control_impl(
    PolyModel *inst,
    const char *entrypoint,
    const char *name,
    PolyUOp *variable
);
static PolyStatus poly_model_scope_pop_impl(PolyModel *inst);
static PolyTensor *poly_model_input_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
);
static PolyTensor *poly_model_target_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
);
static PolyTensor *poly_model_param_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
);
static PolyTensor *poly_model_input_uop_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    PolyUOp **shape,
    int ndim
);
static PolyTensor *poly_model_target_uop_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    PolyUOp **shape,
    int ndim
);
static PolyStatus poly_model_state_impl(
    PolyModel *inst,
    const char *name,
    PolyTensor *tensor,
    uint32_t flags
);
static PolyStatus poly_model_output_impl(PolyModel *inst, const char *name, PolyTensor *tensor);
static PolyStatus poly_model_aux_impl(
    PolyModel *inst,
    const char *name,
    PolyTensor *tensor,
    uint32_t flags
);
static PolyStatus poly_model_entrypoint_impl(
    PolyModel *inst,
    const char *name,
    const char **inputs,
    int n_inputs,
    const char **outputs,
    int n_outputs,
    const PolyEntrypointOptions *opts
);
static PolyStatus poly_model_build_impl(PolyModel *inst, PolyDiagnostic *err);
static int poly_model_define_modules_impl(
    PolyModel *inst,
    const PolyModelModuleSpec *modules,
    int n_modules
);
static int poly_model_define_module_arrays_impl(
    PolyModel *inst,
    const char **names,
    PolyTensor **inputs,
    const int *input_counts,
    PolyTensor **outputs,
    int n_modules
);
static int poly_model_set_buf_trainable_impl(PolyModel *inst, int i, bool trainable);
static int poly_model_set_bufs_trainable_impl(
    PolyModel *inst,
    const int *indices,
    int count,
    bool trainable
);
static int poly_model_set_param_trainable_impl(PolyModel *inst, int i, bool trainable);
static int poly_model_require_weights_impl(PolyModel *inst);
static int poly_model_read_buf_impl(PolyModel *inst, int i, void *host_dst, size_t dst_len);
static int poly_model_read_bufs_impl(
    PolyModel *inst,
    const int *indices,
    void **dsts,
    const size_t *sizes,
    int n
);
static int poly_model_write_buf_impl(PolyModel *inst, int i, const void *host_src, size_t src_len);
static int poly_model_read_buf_named_impl(
    PolyModel *inst,
    const char *name,
    void *host_dst,
    size_t dst_len
);
static int poly_model_write_buf_named_impl(
    PolyModel *inst,
    const char *name,
    const void *host_src,
    size_t src_len
);
static int poly_model_readback_buf_impl(PolyModel *inst, int i, void *host_dst, size_t dst_len);
static int poly_model_upload_buf_impl(PolyModel *inst, int i, const void *host_src, size_t src_len);
static int poly_model_readback_param_impl(PolyModel *inst, int i, void *host_dst, size_t dst_len);
static int poly_model_upload_param_impl(
    PolyModel *inst,
    int i,
    const void *host_src,
    size_t src_len
);
static uint8_t *poly_model_export_weights_ex_impl(PolyModel *inst, int *out_len, uint32_t flags);
static uint8_t *poly_model_export_weights_impl(PolyModel *inst, int *out_len);
static int poly_model_import_weights_impl(PolyModel *inst, const uint8_t *data, int len);
static PolyStatus poly_model_require_impl(
    PolyModel *inst,
    const char *entrypoint,
    const char *message,
    PolyModel *predicate
);
static uint8_t *poly_model_export_ir_impl(PolyModel *inst, int *out_len);
static uint8_t *poly_model_export_program_impl(PolyModel *inst, int *out_len);
static int poly_model_set_device_map_impl(
    PolyModel *inst,
    const PolyModelDeviceMapEntry *entries,
    int n_entries
);
static int poly_model_set_device_map_arrays_impl(
    PolyModel *inst,
    const char **modules,
    const char **devices,
    int n_entries
);
static int poly_model_set_device_impl(PolyModel *inst, PolyDevice device);
static int poly_model_set_device_name_impl(PolyModel *inst, const char *device);
static int poly_model_call_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io
);
static int poly_model_call_with_controls_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls
);
static int poly_model_call_read_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    void **outputs,
    size_t *sizes,
    int n_outputs
);
static int poly_model_call_tensors_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    PolyTensor **outputs,
    int n_outputs
);
static int poly_model_call_tensors_with_controls_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    PolyTensor **outputs,
    int n_outputs
);
static int poly_model_check_ready_impl(PolyModel *inst);
static int poly_model_set_metadata_impl(PolyModel *inst, const char *json);
static int poly_model_set_metadata_key_impl(PolyModel *inst, const char *key, const char *json);
static int poly_model_reset_transient_impl(PolyModel *inst);
static int poly_model_forward_impl(PolyModel *inst, PolyIOBinding *inputs, int n_inputs);
static int poly_model_set_optimizer_impl(
    PolyModel *inst,
    int kind,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay
);
static int poly_model_set_learning_rate_impl(PolyModel *inst, float lr);
static int poly_model_set_optimizer_groups_impl(PolyModel *inst, const char *json);
static int poly_model_set_optimizer_ex_impl(
    PolyModel *inst,
    int kind,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float momentum,
    bool nesterov,
    bool classic
);
static int poly_model_value_and_grad_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    float *loss_out
);
static int poly_model_train_step_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    float *loss_out
);
static int poly_model_inline_entrypoint_impl(
    PolyModel *parent,
    const PolyModel *child,
    const char *entrypoint,
    const char *prefix,
    const PolyModelInlineBinding *bindings,
    int n_bindings,
    bool trainable,
    PolyModelInlineOutput *outputs,
    int max_outputs,
    int *out_n_outputs
);
static int poly_model_copy_prefixed_weights_impl(
    PolyModel *dst,
    PolyModel *src,
    const char *prefix
);

struct PolyModel {
  PolyCtx *ctx;
  bool owns_ctx; /* true: poly_model_free destroys ctx */
  bool has_portable_source; /* false for bound compiled-program imports */
  PolyModelStage stage;
  PolyModelBuildState *build;
  NamedBuf *bufs;
  int n_bufs;
  bool has_physical_capture;

  /* Param subset (indices into bufs[]) */
  int *param_indices;
  int n_params;
  int n_uninitialized;
  int *trainable_param_indices;
  int n_trainable_params;

  /* Entrypoints */
  RuntimeEntrypoint *entrypoints;
  int n_entrypoints;
  PolyLinearEntry *entry_executables; /* lazy compiled LINEAR per entrypoint */
  PolyIrControl *controls;
  int n_controls;
  PolyIrRequirement *requirements;
  PolyModel **predicates; /* Independent host-placed Models, borrowing this ctx. */
  int n_requirements;

  PolyModelStateVersion version;
  char *metadata;

  /* Explicit product-layer regions used only by non-uniform place(). */
  RuntimeModule *modules;
  int n_modules;

  PolyTrainState training;

  /* C mechanics for Model-owned UOps. Physical roots also own residency;
   * portable roots own their producer DAG across IR collection. */
  PolyUOp **residency_roots;
  int n_residency_roots;
  /* Failure text must not separate the frequently used Model metadata. */
  PolyDiagnostic last_error;
};

static void runtime_modules_free(RuntimeModule *modules, int n_modules);
static int model_place_uniform_device(PolyModel *inst, PolyUOp *device, bool set_preferred);
static int build_trainable_param_indices(const PolyModel *inst, int **indices_out, int *count_out);
static PolyUOp *entrypoint_store_value(PolyCtx *ctx, PolyUOp *sink, PolyUOp *buffer);
static int model_classify_effects(PolyModel *inst);
static void model_mutated(PolyModel *inst, bool transient) {
  if (!inst) return;
  inst->version.mutation++;
  if (transient) inst->version.transient = inst->version.mutation;
}

#ifdef POLY_TESTING
static int test_residency_root_fail_after = -1;
static size_t test_residency_root_checks;

size_t poly_model_test_residency_root_checks(void) {
  return test_residency_root_checks;
}

void poly_model_test_fail_residency_roots_after(int additions) {
  test_residency_root_fail_after = additions;
}

bool poly_model_test_has_vag(const PolyModel *inst) {
  return inst && inst->training.vag;
}

bool poly_model_test_has_train(const PolyModel *inst) {
  return inst && inst->training.train;
}

int poly_model_test_optimizer_kind(const PolyModel *inst) {
  return inst ? inst->training.optim.kind : -1;
}

PolyUOp *poly_model_test_execution(const PolyModel *inst, bool training, bool compiled) {
  if (!inst) return NULL;
  if (training) {
    const TrainState *state = inst->training.train;
    return state ? (compiled ? state->executable.linear : state->combined_sink) : NULL;
  }
  const VagState *state = inst->training.vag;
  return state ? (compiled ? state->executable.linear : state->combined_sink) : NULL;
}
#endif

static bool model_append_residency_root(
    PolyUOp ***roots,
    int *count,
    int *capacity,
    PolyMap *seen,
    PolyUOp *root
) {
  if (!root) return true;
#ifdef POLY_TESTING
  if (test_residency_root_fail_after == 0) {
    test_residency_root_fail_after = -1;
    return false;
  }
  if (test_residency_root_fail_after > 0) test_residency_root_fail_after--;
#endif
#ifdef POLY_TESTING
  test_residency_root_checks++;
#endif
  if (poly_map_get(seen, poly_ptr_hash(root), root, poly_ptr_eq)) return true;
  if (*count >= *capacity) {
    int new_capacity = *capacity ? *capacity * 2 : 16;
    PolyUOp **new_roots = realloc(*roots, (size_t)new_capacity * sizeof(*new_roots));
    if (!new_roots) return false;
    *roots = new_roots;
    *capacity = new_capacity;
  }
  (*roots)[(*count)++] = root;
  poly_map_set(seen, poly_ptr_hash(root), root, root, poly_ptr_eq);
  return true;
}

typedef struct {
  PolyUOp **items;
  int count;
} ModelResidencyRoots;

static bool build_publish_roots(
    const PolyModelBuildState *build,
    PolyUOp ***roots,
    int *count,
    int *capacity,
    PolyMap *seen
) {
#define PUBLISH_ROOT(root)                                                                         \
  do {                                                                                             \
    if (!model_append_residency_root(roots, count, capacity, seen, (root))) return false;          \
  } while (0)
  if (build) {
    for (int i = 0; i < build->n_bindings; i++) {
      const BuildBinding *binding = &build->bindings[i];
      PUBLISH_ROOT(binding->buffer);
      PUBLISH_ROOT(binding->physical_buffer);
      PUBLISH_ROOT(binding->initial_data_buffer);
      PUBLISH_ROOT(binding->declared_logical_value);
      PUBLISH_ROOT(binding->declared_physical_value);
    }
  }

#undef PUBLISH_ROOT
  return true;
}

static bool training_publish_roots(
    const PolyTrainState *training,
    int n_params,
    PolyUOp ***roots,
    int *count,
    int *capacity,
    PolyMap *seen
) {
#define PUBLISH_ROOT(root)                                                                         \
  do {                                                                                             \
    if (!model_append_residency_root(roots, count, capacity, seen, (root))) return false;          \
  } while (0)
  if (training->vag) {
    PUBLISH_ROOT(training->vag->combined_sink);
    PUBLISH_ROOT(training->vag->executable.linear);
    PUBLISH_ROOT(training->vag->loss_out_buf);
    PUBLISH_ROOT(training->vag->loss_value);
    for (int i = 0; i < n_params; i++) {
      PUBLISH_ROOT(training->vag->grad_out_bufs[i]);
      PUBLISH_ROOT(training->vag->grad_uops[i]);
    }
  }
  if (training->train) {
    PUBLISH_ROOT(training->train->combined_sink);
    PUBLISH_ROOT(training->train->executable.linear);
    PUBLISH_ROOT(training->train->loss_out_buf);
    PUBLISH_ROOT(training->train->bc1_buf);
    PUBLISH_ROOT(training->train->bc2_buf);
    for (int i = 0; i < training->train->n_moment_bufs; i++) {
      if (training->train->m_bufs) PUBLISH_ROOT(training->train->m_bufs[i]);
      if (training->train->v_bufs) PUBLISH_ROOT(training->train->v_bufs[i]);
    }
  }

#undef PUBLISH_ROOT
  return true;
}

/* PolyModel-only C ownership mechanics: prepare every portable, executable,
 * and residency root before callers publish the state that refers to it. */
static int model_prepare_residency_roots(const PolyModel *state, ModelResidencyRoots *prepared) {
  if (!state || !state->ctx || !prepared) return -1;
  *prepared = (ModelResidencyRoots){0};
  PolyUOp **roots = NULL;
  int count = 0, capacity = 0;
  /* The vector preserves first-encounter publication order. Membership must
   * not compare each field with every root already collected. */
  PolyMap *seen = poly_map_new(64);
#define ADD_MODEL_ROOT(root)                                                                       \
  do {                                                                                             \
    if (!model_append_residency_root(&roots, &count, &capacity, seen, (root))) goto fail;          \
  } while (0)
  if (!build_publish_roots(state->build, &roots, &count, &capacity, seen)) goto fail;
  for (int i = 0; i < state->n_controls; i++)
    ADD_MODEL_ROOT(state->controls[i].variable);
  for (int i = 0; i < state->n_bufs; i++) {
    ADD_MODEL_ROOT(state->bufs[i].buffer);
    ADD_MODEL_ROOT(state->bufs[i].logical_value);
    ADD_MODEL_ROOT(state->bufs[i].logical_buffer);
    ADD_MODEL_ROOT(state->bufs[i].capture_buffer);
  }
  for (int i = 0; i < state->n_entrypoints; i++) {
    ADD_MODEL_ROOT(state->entrypoints[i].sink);
    ADD_MODEL_ROOT(state->entrypoints[i].logical_sink);
    ADD_MODEL_ROOT(state->entrypoints[i].capture_sink);
    ADD_MODEL_ROOT(state->entrypoints[i].view_bounds);
    if (state->entry_executables) ADD_MODEL_ROOT(state->entry_executables[i].linear);
  }
  for (int i = 0; i < state->n_modules; i++) {
    ADD_MODEL_ROOT(state->modules[i].logical_output);
    for (int j = 0; j < state->modules[i].n_inputs; j++)
      ADD_MODEL_ROOT(state->modules[i].logical_inputs[j]);
  }
  if (!training_publish_roots(&state->training, state->n_params, &roots, &count, &capacity, seen))
    goto fail;
#undef ADD_MODEL_ROOT
  for (int i = 0; i < count; i++)
    if (poly_uop_retain(state->ctx, roots[i]) != 0) {
      for (int j = 0; j < i; j++)
        poly_uop_release(state->ctx, roots[j]);
      goto fail;
    }
  prepared->items = roots;
  prepared->count = count;
  poly_map_destroy(seen);
  return 0;

fail:
  poly_map_destroy(seen);
  free(roots);
  return -1;
}

static void model_discard_prepared_residency_roots(PolyCtx *ctx, ModelResidencyRoots *prepared) {
  if (!prepared) return;
  for (int i = 0; i < prepared->count; i++)
    poly_uop_release(ctx, prepared->items[i]);
  free(prepared->items);
  *prepared = (ModelResidencyRoots){0};
}

static void model_publish_residency_roots(PolyModel *inst, ModelResidencyRoots *prepared) {
  for (int i = 0; i < inst->n_residency_roots; i++)
    poly_uop_release(inst->ctx, inst->residency_roots[i]);
  free(inst->residency_roots);
  inst->residency_roots = prepared->items;
  inst->n_residency_roots = prepared->count;
  *prepared = (ModelResidencyRoots){0};
}

static int model_refresh_residency_roots(PolyModel *inst) {
  ModelResidencyRoots prepared = {0};
  if (model_prepare_residency_roots(inst, &prepared) != 0) return -1;
  model_publish_residency_roots(inst, &prepared);
  return 0;
}

/* Approved logical/physical boundary: portable BUFFERs use deviceless
 * BUFFER(UNIQUE, size); executable Tinygrad-shaped BUFFERs use ParamArg(device). */
static bool model_is_portable_buffer(const PolyUOp *u) {
  return u && u->op == POLY_OP_BUFFER && u->n_src == 1 && u->src[0] &&
         u->src[0]->op == POLY_OP_UNIQUE && u->arg.kind == POLY_ARG_INT;
}

/* Helpers */

static int64_t compute_numel(const int64_t *shape, int ndim) {
  if (ndim < 0 || ndim > POLY_IR_MAX_DIMS || (ndim > 0 && !shape)) return -1;
  int64_t n = 1;
  for (int i = 0; i < ndim; i++) {
    if (shape[i] < 0 || (shape[i] != 0 && n > INT64_MAX / shape[i])) return -1;
    n *= shape[i];
  }
  return n;
}

static int find_entrypoint(const PolyModel *inst, const char *name) {
  for (int i = 0; i < inst->n_entrypoints; i++)
    if (strcmp(inst->entrypoints[i].name, name) == 0) return i;
  return -1;
}

static int find_buf_by_name(const PolyModel *inst, const char *name) {
  for (int i = 0; i < inst->n_bufs; i++)
    if (strcmp(inst->bufs[i].name, name) == 0) return i;
  return -1;
}

static bool is_optimizer_binding_name(const char *name) {
  return name && strncmp(name, "optim.", 6) == 0;
}

static bool is_optimizer_binding(const NamedBuf *b) {
  return b && ((b->flags & POLY_BIND_F_OPTIM) || is_optimizer_binding_name(b->name));
}

static bool should_export_weight_buf_flags(const NamedBuf *b, uint32_t flags) {
  if (!b || (b->flags & (POLY_BIND_F_NO_SAVE | POLY_BIND_F_TRANSIENT_ZERO))) return false;
  if (is_optimizer_binding(b)) return (flags & POLY_EXPORT_WEIGHTS_OPTIMIZER) != 0;
  /* Like tinygrad's model state_dict, persistent state includes non-parameters.
   * Optimizer AUX rows belong only to the explicitly selected optimizer set. */
  return (flags & POLY_EXPORT_WEIGHTS_PARAMS) &&
         (b->role == POLY_ROLE_PARAM || b->role == POLY_ROLE_AUX);
}

static PolyModel *model_from_spec(
    PolyIrSpec *spec,
    PolyUOp **physical_buffers,
    PolyUOp **physical_sinks,
    PolyDevice initial_device,
    bool owns_ctx,
    bool free_spec,
    const BuildBinding *author_bindings,
    PolyDiagnostic *diagnostic
);
static PolyUOp *model_binding_on_device(PolyCtx *ctx, PolyUOp *logical, PolyDevice device);

static int model_add_requirement(PolyModel *inst, const PolyIrRequirement *requirement);
static int model_capture_call(
    PolyModel *inst,
    int ep,
    PolyIOBinding *io,
    int n_io,
    int n_controls,
    PolyTensor **outputs,
    int n_outputs
);

static const char *model_stage_name(PolyModelStage stage) {
  switch (stage) {
  case POLY_MODEL_BUILDING:
    return "BUILDING";
  case POLY_MODEL_BUILT:
    return "BUILT";
  case POLY_MODEL_FAILED:
    return "FAILED";
  }
  return "UNKNOWN";
}

static const char *model_error_code(int status) {
  switch (status) {
  case POLY_STATUS_INVALID:
    return "INVALID_ARGUMENT";
  case POLY_STATUS_BAD_STAGE:
    return "BAD_STAGE";
  case POLY_STATUS_NOMEM:
    return "OUT_OF_MEMORY";
  default:
    return "MODEL_FAILED";
  }
}

static void poly_model_set_error(
    PolyModel *inst,
    int code,
    const char *func,
    const char *fmt,
    ...
) {
  if (!inst) return;
  if (code == POLY_STATUS_OK) {
    inst->last_error.severity = 0;
    return;
  }
  /* A backend/compiler cause already recorded by the owning operation wins
   * over a Model fallback. No completed error from an unrelated call is read. */
  PolyErrorScope *scope = inst->ctx ? inst->ctx->error_scope : NULL;
  if (scope && scope->has_error) {
    /* Preserve the cause and append caller context separately. In particular,
     * a failed input predicate is not a predicate that evaluated to false. */
    PolyDiagnostic *d = &scope->diagnostic;
    size_t used = strlen(d->details);
    if (fmt && used + 1 < sizeof(d->details)) {
      int n =
          snprintf(d->details + used, sizeof(d->details) - used, "%s%s: ", used ? "\n" : "", func);
      if (n < 0 || (size_t)n >= sizeof(d->details) - used)
        d->truncated = 1;
      else {
        used += (size_t)n;
        va_list ap;
        va_start(ap, fmt);
        n = vsnprintf(d->details + used, sizeof(d->details) - used, fmt, ap);
        va_end(ap);
        if (n < 0 || (size_t)n >= sizeof(d->details) - used) d->truncated = 1;
      }
    } else if (fmt)
      d->truncated = 1;
    inst->last_error = *d;
    return;
  }
  va_list ap;
  va_start(ap, fmt);
  poly_diagnostic_vsetf(
      &inst->last_error, func, model_error_code(code), "model",
      fmt ? fmt : "Model operation failed", ap
  );
  va_end(ap);
  poly_error_import(inst->ctx, &inst->last_error);
}

static void poly_model_copy_error(PolyModel *inst, PolyDiagnostic *err) {
  if (inst && err) poly_model_error_copy(inst, err, sizeof(*err));
}

static PolyStatus require_stage(PolyModel *inst, PolyModelStage want, const char *func) {
  if (!inst) return POLY_STATUS_INVALID;
  if (inst->stage == want) return POLY_STATUS_OK;
  poly_model_set_error(
      inst, POLY_STATUS_BAD_STAGE, func, "expected %s, got %s", model_stage_name(want),
      model_stage_name(inst->stage)
  );
  return POLY_STATUS_BAD_STAGE;
}

static int grow_array(void **ptr, int *cap, int n, size_t elem_size) {
  if (n <= *cap) return 0;
  int new_cap = *cap ? *cap * 2 : 8;
  while (new_cap < n)
    new_cap *= 2;
  void *new_ptr = realloc(*ptr, (size_t)new_cap * elem_size);
  if (!new_ptr) return -1;
  *ptr = new_ptr;
  *cap = new_cap;
  return 0;
}

static void build_entrypoint_free(BuildEntrypoint *ep) {
  if (!ep) return;
  free(ep->name);
  /* The declared counts can precede a failed array allocation. */
  for (int i = 0; ep->inputs && i < ep->n_inputs; i++)
    free(ep->inputs[i]);
  free(ep->inputs);
  for (int i = 0; ep->outputs && i < ep->n_outputs; i++)
    free(ep->outputs[i]);
  free(ep->outputs);
  free(ep->objective);
}

static void build_state_free(PolyModelBuildState *build) {
  if (!build) return;
  for (int i = 0; i < build->n_bindings; i++)
    free(build->bindings[i].name);
  free(build->bindings);
  for (int i = 0; i < build->n_entrypoints; i++)
    build_entrypoint_free(&build->entrypoints[i]);
  free(build->entrypoints);
  for (int i = 0; i < build->n_scopes; i++)
    free(build->scopes[i]);
  free(build->scopes);
  free(build);
}

static char *dup_cstr(const char *s) {
  if (!s) return NULL;
  size_t len = strlen(s);
  char *out = malloc(len + 1);
  if (!out) return NULL;
  memcpy(out, s, len + 1);
  return out;
}

static char *vformat_cstr(const char *fmt, va_list ap) {
  if (!fmt) return NULL;
  va_list cp;
  va_copy(cp, ap);
  int n = vsnprintf(NULL, 0, fmt, cp);
  va_end(cp);
  if (n < 0) return NULL;
  char *out = malloc((size_t)n + 1);
  if (!out) return NULL;
  vsnprintf(out, (size_t)n + 1, fmt, ap);
  return out;
}

static bool valid_binding_name(const char *name) {
  if (!name || !name[0]) return false;
  if (name[0] == '.') return false;
  char prev = 0;
  for (const char *p = name; *p; p++) {
    unsigned char c = (unsigned char)*p;
    if (c < 32) return false;
    if (*p == '.') {
      if (prev == 0 || prev == '.') return false;
      if (!p[1]) return false;
    }
    prev = *p;
  }
  return true;
}

static void model_controls_free(PolyModel *inst) {
  for (int i = 0; i < inst->n_controls; i++) {
    free((char *)inst->controls[i].entrypoint);
    free((char *)inst->controls[i].name);
  }
  free(inst->controls);
  inst->controls = NULL;
  inst->n_controls = 0;
}

/* Control declarations describe the sealed entrypoint, not an independent
 * argument list. Validate staged declarations once their portable SINK exists;
 * use the same check for imports and post-build frontend declarations. */
static PolyStatus model_validate_control(
    PolyModel *inst,
    const char *entrypoint,
    const char *objective,
    PolyUOp *sink,
    const char *name,
    PolyUOp *variable
) {
  if (objective) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__,
        "training entrypoint '%s' does not support integer controls", entrypoint
    );
    return POLY_STATUS_INVALID;
  }
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(inst->ctx, sink, &n);
  if (!topo) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "cannot inspect control graph");
    return POLY_STATUS_NOMEM;
  }
  bool found = false;
  for (int i = 0; i < n && !found; i++)
    found = topo[i] == variable;
  poly_uop_toposort_free(topo);
  if (!found) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "control '%s' is not used by entrypoint '%s'", name,
        entrypoint
    );
    return POLY_STATUS_INVALID;
  }
  return POLY_STATUS_OK;
}

static PolyStatus poly_model_control_impl(
    PolyModel *inst,
    const char *entrypoint,
    const char *name,
    PolyUOp *variable
) {
  if (!inst || inst->stage == POLY_MODEL_FAILED || !valid_binding_name(entrypoint) ||
      !valid_binding_name(name) || !poly_ctx_owns_ptr(inst->ctx, variable) ||
      !poly_uop_is_variable(variable) || !poly_dtype_is_int(variable->dtype))
    return POLY_STATUS_INVALID;
  if (inst->ctx->execution_depth || inst->ctx->collecting || inst->ctx->active_jit_capture)
    return POLY_STATUS_BAD_STAGE;
  if (inst->stage == POLY_MODEL_BUILT) {
    int ep = find_entrypoint(inst, entrypoint);
    if (ep < 0) return POLY_STATUS_INVALID;
    RuntimeEntrypoint *e = &inst->entrypoints[ep];
    PolyStatus status =
        model_validate_control(inst, entrypoint, e->objective, e->logical_sink, name, variable);
    if (status != POLY_STATUS_OK) return status;
  }
  for (int i = 0; i < inst->n_controls; i++) {
    PolyIrControl *c = &inst->controls[i];
    if (!strcmp(c->entrypoint, entrypoint) &&
        (!strcmp(c->name, name) || c->variable == variable ||
         (poly_uop_expr(c->variable) && poly_uop_expr(variable) &&
          !strcmp(poly_uop_expr(c->variable), poly_uop_expr(variable)))))
      return POLY_STATUS_INVALID;
  }
  PolyIrControl *next = calloc((size_t)inst->n_controls + 1, sizeof(*next));
  if (!next) return POLY_STATUS_NOMEM;
  if (inst->n_controls) memcpy(next, inst->controls, (size_t)inst->n_controls * sizeof(*next));
  next[inst->n_controls] = (PolyIrControl){dup_cstr(entrypoint), dup_cstr(name), variable};
  PolyModel candidate = *inst;
  candidate.controls = next;
  candidate.n_controls++;
  ModelResidencyRoots roots = {0};
  if (!next[inst->n_controls].entrypoint || !next[inst->n_controls].name ||
      model_prepare_residency_roots(&candidate, &roots) != 0) {
    free((char *)next[inst->n_controls].entrypoint);
    free((char *)next[inst->n_controls].name);
    free(next);
    return POLY_STATUS_NOMEM;
  }
  free(inst->controls);
  inst->controls = next;
  inst->n_controls++;
  model_publish_residency_roots(inst, &roots);
  return POLY_STATUS_OK;
}

static char *scoped_name(PolyModel *inst, const char *name) {
  PolyModelBuildState *build = inst ? inst->build : NULL;
  if (!build || build->n_scopes == 0) return dup_cstr(name);
  size_t len = strlen(name);
  for (int i = 0; i < build->n_scopes; i++)
    len += strlen(build->scopes[i]) + 1;
  char *out = malloc(len + 1);
  if (!out) return NULL;
  out[0] = '\0';
  for (int i = 0; i < build->n_scopes; i++) {
    if (i > 0) strcat(out, ".");
    strcat(out, build->scopes[i]);
  }
  strcat(out, ".");
  strcat(out, name);
  return out;
}

static int copy_tensor_shape(
    PolyCtx *ctx,
    PolyTensor *tensor,
    int64_t shape[POLY_IR_MAX_DIMS],
    int *ndim
) {
  if (!ctx || !tensor || !ndim) return -1;
  PolyUOp *u = poly_tensor_uop_logical(tensor);
  if (!u) return -1;
  PolyShape s = poly_uop_max_shape_cached(ctx, u);
  if (s.ndim < 0 || s.ndim > POLY_IR_MAX_DIMS) return -1;
  *ndim = s.ndim;
  if (s.ndim > 0) memcpy(shape, s.dims, (size_t)s.ndim * sizeof(int64_t));
  return 0;
}

static BuildBinding *find_build_binding(PolyModelBuildState *build, const char *name) {
  if (!build || !name) return NULL;
  for (int i = 0; i < build->n_bindings; i++)
    if (strcmp(build->bindings[i].name, name) == 0) return &build->bindings[i];
  return NULL;
}

static bool set_build_binding_trainable(PolyModel *inst, const char *name, bool trainable) {
  BuildBinding *binding = inst ? find_build_binding(inst->build, name) : NULL;
  if (!binding || binding->role != POLY_ROLE_PARAM) return false;
  binding->trainable = trainable;
  return true;
}

static PolyStatus append_build_binding(
    PolyModel *inst,
    const char *name,
    uint8_t role,
    uint32_t flags,
    PolyTensor *tensor,
    PolyUOp *buffer,
    PolyUOp *physical_buffer,
    PolyUOp *initial_data_buffer,
    const int64_t *shape,
    int ndim,
    bool trainable,
    PolyTensorProvenance provenance
) {
  if (!inst || !inst->build || !name || !tensor) return POLY_STATUS_INVALID;
  char *full_name = scoped_name(inst, name);
  if (!full_name) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    return POLY_STATUS_NOMEM;
  }
  if (!valid_binding_name(full_name)) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "invalid binding name '%s'", full_name
    );
    free(full_name);
    return POLY_STATUS_INVALID;
  }
  if (find_build_binding(inst->build, full_name)) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "duplicate binding '%s'", full_name);
    free(full_name);
    return POLY_STATUS_INVALID;
  }
  if (ndim < 0 || ndim > POLY_IR_MAX_DIMS || poly_shape_numel_checked(shape, ndim) < 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "invalid shape for '%s'", full_name);
    free(full_name);
    return POLY_STATUS_INVALID;
  }
  if (grow_array(
          (void **)&inst->build->bindings, &inst->build->bindings_cap, inst->build->n_bindings + 1,
          sizeof(BuildBinding)
      ) != 0) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    free(full_name);
    return POLY_STATUS_NOMEM;
  }
  BuildBinding *b = &inst->build->bindings[inst->build->n_bindings++];
  *b = (BuildBinding){0};
  b->name = full_name;
  b->role = role;
  b->flags = flags;
  b->tensor = tensor;
  b->buffer = buffer;
  b->physical_buffer = physical_buffer;
  b->initial_data_buffer = initial_data_buffer;
  b->declared_logical_value = poly_tensor_uop_logical(tensor);
  b->declared_physical_value = poly_tensor_uop_physical(tensor);
  b->trainable = role == POLY_ROLE_PARAM && trainable;
  b->ndim = ndim;
  if (ndim > 0) memcpy(b->shape, shape, (size_t)ndim * sizeof(int64_t));
  /* Model capture owns immutable build-stage roots immediately. The source
   * Tensor may later realize and retire its wrapper-local logical producer. */
  if (model_refresh_residency_roots(inst) != 0) {
    free(b->name);
    *b = (BuildBinding){0};
    inst->build->n_bindings--;
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "failed to retain binding roots");
    return POLY_STATUS_NOMEM;
  }
  if (role == POLY_ROLE_OUTPUT) {
    if (poly_tensor_provenance(tensor) == POLY_TENSOR_PROVENANCE_UNKNOWN)
      poly_tensor_set_provenance(tensor, provenance);
  } else {
    poly_tensor_set_provenance(tensor, provenance);
  }
  return POLY_STATUS_OK;
}

static PolyTensor *make_bound_storage_tensor(
    PolyModel *inst,
    const char *name,
    uint8_t role,
    PolyDType dt,
    const int64_t *shape,
    int ndim,
    bool trainable,
    PolyTensorProvenance provenance
) {
  if (require_stage(inst, POLY_MODEL_BUILDING, __func__) != POLY_STATUS_OK) return NULL;
  if (!inst->ctx || (ndim > 0 && !shape) || ndim < 0 || ndim > POLY_IR_MAX_DIMS) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "invalid tensor shape");
    return NULL;
  }
  /* Model currently builds a portable package. Physical-only tensors can
   * execute and JIT, but cannot declare portable named storage. */
  if (poly_ctx_get_logical_policy(inst->ctx) == POLY_LOGICAL_NEVER) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "portable Model requires logical construction"
    );
    return NULL;
  }
  int64_t numel = poly_shape_numel_checked(shape, ndim);
  if (numel < 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "invalid tensor shape");
    return NULL;
  }
  PolyDType scalar = dt;
  PolyDevice device = poly_ctx_get_preferred_device(inst->ctx);
  if (!poly_device_can_execute(device)) device = poly_device_default();
  /* Pinned UOp.empty/new_buffer constructs BUFFER(shape, ParamArg(device))
   * before ordinary Tensor composition (uop/ops.py:733-746). Model also
   * retains the paired device-free BUFFER for portable IR; poly_tensor_empty
   * gives both roots one numeric slot without placement or correspondence. */
  PolyTensor *tensor = poly_tensor_empty(inst->ctx, scalar, shape, ndim, device);
  if (!tensor) {
    poly_model_set_error(inst, POLY_STATUS_ERROR, __func__, "failed to create tensor");
    return NULL;
  }
  PolyUOp *buf = (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_logical(tensor));
  PolyUOp *physical_buf = (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop_physical(tensor));
  if (!buf || !physical_buf) {
    poly_model_set_error(inst, POLY_STATUS_ERROR, __func__, "failed to create storage buffer");
    return NULL;
  }
  if (append_build_binding(
          inst, name, role, 0, tensor, buf, physical_buf, buf, shape, ndim, trainable, provenance
      ) != POLY_STATUS_OK)
    return NULL;
  return tensor;
}

static PolyStatus append_existing_tensor_binding(
    PolyModel *inst,
    const char *name,
    uint8_t role,
    PolyTensor *tensor,
    uint32_t flags,
    bool require_buffer,
    bool trainable,
    PolyTensorProvenance provenance
) {
  if (require_stage(inst, POLY_MODEL_BUILDING, __func__) != POLY_STATUS_OK)
    return POLY_STATUS_BAD_STAGE;
  if (!inst->ctx || !tensor) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "null tensor binding");
    return POLY_STATUS_INVALID;
  }
  PolyUOp *logical_value = poly_tensor_uop_logical(tensor);
  if (!logical_value) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "binding '%s' has no logical source", name
    );
    return POLY_STATUS_INVALID;
  }
  int64_t shape[POLY_IR_MAX_DIMS] = {0};
  int ndim = 0;
  if (copy_tensor_shape(inst->ctx, tensor, shape, &ndim) != 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "could not infer binding shape");
    return POLY_STATUS_INVALID;
  }
  PolyUOp *buffer = NULL;
  PolyUOp *physical_value = poly_tensor_uop_physical(tensor);
  const PolyUOp *identity = model_storage_identity(inst->ctx, logical_value);
  if (identity) buffer = (PolyUOp *)identity;
  bool may_snapshot = role == POLY_ROLE_PARAM || role == POLY_ROLE_AUX;
  if ((flags & POLY_BIND_F_SNAPSHOT) && !may_snapshot) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "snapshot requires PARAM or AUX");
    return POLY_STATUS_INVALID;
  }
  if (require_buffer && !buffer &&
      (!may_snapshot || !logical_value || !physical_value ||
       poly_tensor_root_has_unplaced_buffer(inst->ctx, physical_value))) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "binding '%s' has no buffer identity", name
    );
    return POLY_STATUS_INVALID;
  }
  PolyUOp *initial_data_buffer = NULL;
  PolyUOp *physical_buffer = NULL;
  if (role != POLY_ROLE_OUTPUT) {
    const PolyUOp *current_identity = model_storage_identity(inst->ctx, poly_tensor_uop(tensor));
    if (require_buffer && buffer && !current_identity) {
      if (!may_snapshot || !physical_value ||
          poly_tensor_root_has_unplaced_buffer(inst->ctx, physical_value)) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "binding '%s' has no current buffer identity", name
        );
        return POLY_STATUS_INVALID;
      }
    }
    physical_buffer = initial_data_buffer = (PolyUOp *)current_identity;
  }
  PolyStatus st = append_build_binding(
      inst, name, role, flags, tensor, buffer, physical_buffer, initial_data_buffer, shape, ndim,
      trainable, provenance
  );
  if (st == POLY_STATUS_OK && require_buffer && (!buffer || !initial_data_buffer))
    inst->build->bindings[inst->build->n_bindings - 1].needs_snapshot = true;
  return st;
}

static char **dup_string_array(const char **items, int n) {
  if (n <= 0) return NULL;
  if (!items) return NULL;
  char **out = calloc((size_t)n, sizeof(char *));
  if (!out) return NULL;
  for (int i = 0; i < n; i++) {
    out[i] = dup_cstr(items[i]);
    if (!out[i]) {
      for (int j = 0; j < i; j++)
        free(out[j]);
      free(out);
      return NULL;
    }
  }
  return out;
}

static int copy_initial_buffer_data(
    PolyModel *inst,
    PolyCtx *ctx,
    const PolyModelBuildState *build
) {
  if (!inst || !ctx || !build || build->n_bindings != inst->n_bufs) return -1;
  for (int i = 0; i < inst->n_bufs; i++) {
    const BuildBinding *binding = &build->bindings[i];
    if (binding->flags & POLY_BIND_F_TRANSIENT_ZERO) continue;
    PolyUOp *source = binding->initial_data_buffer;
    PolyBuffer *physical =
        binding->physical_buffer ? poly_buffer_get(ctx, binding->physical_buffer) : NULL;
    if (physical && (physical->valid || (physical->src && physical->src->valid)))
      source = binding->physical_buffer;
    if (!source) continue;
    PolyBuffer *src = poly_buffer_get(ctx, source);
    size_t nbytes = named_buf_nbytes(&inst->bufs[i]);
    if (!src || !src->ptr || src->nbytes < nbytes || nbytes == 0) continue;
    if (model_copy_binding(ctx, inst->bufs[i].buffer, source, nbytes) != 0) return -1;
  }
  return 0;
}

PolyModel *poly_model_new(PolyCtx *ctx, const PolyModelOptions *opts) {
  if (!ctx) return NULL;
  PolyModel *inst = calloc(1, sizeof(PolyModel));
  if (!inst) return NULL;
  PolyModelBuildState *build = calloc(1, sizeof(PolyModelBuildState));
  if (!build) {
    free(inst);
    return NULL;
  }
  if (opts) build->opts = *opts;
  inst->ctx = ctx;
  inst->owns_ctx = false;
  inst->stage = POLY_MODEL_BUILDING;
  inst->build = build;
  inst->training.optim.kind = POLY_OPTIM_NONE;
  return inst;
}

PolyModelStage poly_model_stage(const PolyModel *inst) {
  return inst ? inst->stage : POLY_MODEL_FAILED;
}

int poly_model_error_copy(const PolyModel *inst, PolyDiagnostic *out, size_t out_size) {
  if (!inst || !out || !out_size) return -1;
  if (inst->last_error.severity == 2) {
    poly_diagnostic_copy(&inst->last_error, out, out_size);
    return 1;
  }
  PolyDiagnostic clean;
  poly_diagnostic_init(&clean, NULL);
  clean.outcome = 3;
  poly_diagnostic_copy(&clean, out, out_size);
  return 0;
}

static PolyStatus model_scope_vpush(PolyModel *inst, const char *fmt, va_list ap) {
  if (require_stage(inst, POLY_MODEL_BUILDING, __func__) != POLY_STATUS_OK)
    return POLY_STATUS_BAD_STAGE;
  char *scope = vformat_cstr(fmt, ap);
  if (!scope) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    return POLY_STATUS_NOMEM;
  }
  if (!valid_binding_name(scope)) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "invalid scope '%s'", scope);
    free(scope);
    return POLY_STATUS_INVALID;
  }
  if (grow_array(
          (void **)&inst->build->scopes, &inst->build->scopes_cap, inst->build->n_scopes + 1,
          sizeof(char *)
      ) != 0) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    free(scope);
    return POLY_STATUS_NOMEM;
  }
  inst->build->scopes[inst->build->n_scopes++] = scope;
  return POLY_STATUS_OK;
}

static PolyStatus poly_model_scope_pop_impl(PolyModel *inst) {
  if (require_stage(inst, POLY_MODEL_BUILDING, __func__) != POLY_STATUS_OK)
    return POLY_STATUS_BAD_STAGE;
  if (inst->build->n_scopes <= 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "scope stack is empty");
    return POLY_STATUS_INVALID;
  }
  free(inst->build->scopes[--inst->build->n_scopes]);
  inst->build->scopes[inst->build->n_scopes] = NULL;
  return POLY_STATUS_OK;
}

PolyStatus model_scope_pop_cleanup(PolyModel *inst) {
  return poly_model_scope_pop_impl(inst);
}

static PolyTensor *poly_model_input_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
) {
  return make_bound_storage_tensor(
      inst, name, POLY_ROLE_INPUT, dt, shape, ndim, false, POLY_TENSOR_PROVENANCE_USER_INPUT
  );
}

static PolyTensor *poly_model_target_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
) {
  return make_bound_storage_tensor(
      inst, name, POLY_ROLE_TARGET, dt, shape, ndim, false, POLY_TENSOR_PROVENANCE_USER_INPUT
  );
}

static PolyTensor *poly_model_param_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
) {
  return make_bound_storage_tensor(
      inst, name, POLY_ROLE_PARAM, dt, shape, ndim, true, POLY_TENSOR_PROVENANCE_PARAM_INIT
  );
}

static PolyTensor *model_input_uop(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    PolyUOp **shape,
    int ndim,
    uint8_t role
) {
  if (require_stage(inst, POLY_MODEL_BUILDING, __func__) != POLY_STATUS_OK) return NULL;
  PolyTensor *t =
      poly_tensor_empty_uop(inst->ctx, dt, shape, ndim, poly_ctx_get_preferred_device(inst->ctx));
  if (!t) return NULL;
  if (append_existing_tensor_binding(
          inst, name, role, t, 0, true, false, POLY_TENSOR_PROVENANCE_USER_INPUT
      ) != POLY_STATUS_OK) {
    poly_tensor_release(t);
    return NULL;
  }
  return t;
}

static PolyTensor *poly_model_input_uop_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    PolyUOp **shape,
    int ndim
) {
  return model_input_uop(inst, name, dt, shape, ndim, POLY_ROLE_INPUT);
}

static PolyTensor *poly_model_target_uop_impl(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    PolyUOp **shape,
    int ndim
) {
  return model_input_uop(inst, name, dt, shape, ndim, POLY_ROLE_TARGET);
}

static PolyStatus poly_model_state_impl(
    PolyModel *inst,
    const char *name,
    PolyTensor *tensor,
    uint32_t flags
) {
  return append_existing_tensor_binding(
      inst, name, POLY_ROLE_PARAM, tensor, flags, true, true, POLY_TENSOR_PROVENANCE_STATE_LOADED
  );
}

static PolyStatus poly_model_output_impl(PolyModel *inst, const char *name, PolyTensor *tensor) {
  return append_existing_tensor_binding(
      inst, name, POLY_ROLE_OUTPUT, tensor, 0, false, false, POLY_TENSOR_PROVENANCE_COMPUTED
  );
}

static PolyStatus poly_model_aux_impl(
    PolyModel *inst,
    const char *name,
    PolyTensor *tensor,
    uint32_t flags
) {
  return append_existing_tensor_binding(
      inst, name, POLY_ROLE_AUX, tensor, flags, true, false, POLY_TENSOR_PROVENANCE_STATE_LOADED
  );
}

static PolyStatus poly_model_entrypoint_impl(
    PolyModel *inst,
    const char *name,
    const char **inputs,
    int n_inputs,
    const char **outputs,
    int n_outputs,
    const PolyEntrypointOptions *opts
) {
  if (require_stage(inst, POLY_MODEL_BUILDING, __func__) != POLY_STATUS_OK)
    return POLY_STATUS_BAD_STAGE;
  if (!valid_binding_name(name) || n_inputs < 0 || n_outputs <= 0 || (n_inputs > 0 && !inputs) ||
      !outputs) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "invalid entrypoint '%s'", name ? name : "?"
    );
    return POLY_STATUS_INVALID;
  }
  if (grow_array(
          (void **)&inst->build->entrypoints, &inst->build->entrypoints_cap,
          inst->build->n_entrypoints + 1, sizeof(BuildEntrypoint)
      ) != 0) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    return POLY_STATUS_NOMEM;
  }
  BuildEntrypoint *ep = &inst->build->entrypoints[inst->build->n_entrypoints++];
  *ep = (BuildEntrypoint){0};
  ep->name = dup_cstr(name);
  ep->inputs = dup_string_array(inputs, n_inputs);
  ep->n_inputs = n_inputs;
  ep->outputs = dup_string_array(outputs, n_outputs);
  ep->n_outputs = n_outputs;
  ep->objective = opts && opts->objective ? dup_cstr(opts->objective) : NULL;
  ep->flags = opts ? opts->flags : 0;
  if (!ep->name || (n_inputs > 0 && !ep->inputs) || !ep->outputs ||
      (opts && opts->objective && !ep->objective)) {
    build_entrypoint_free(ep);
    inst->build->n_entrypoints--;
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    return POLY_STATUS_NOMEM;
  }
  return POLY_STATUS_OK;
}

static BuildBinding *find_build_storage_binding(
    PolyModelBuildState *build,
    const PolyUOp *storage
) {
  if (!build || !storage) return NULL;
  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *b = &build->bindings[i];
    if (b->role == POLY_ROLE_OUTPUT) continue;
    if (b->buffer == storage) return b;
  }
  return NULL;
}

static bool build_snapshot_bindings_are_one_alias(const BuildBinding *a, const BuildBinding *b) {
  if (!a || !b) return false;
  if (a->tensor == b->tensor) return true;
  const PolyUOp *a_storage = poly_uop_get_buffer_identity(a->declared_physical_value);
  const PolyUOp *b_storage = poly_uop_get_buffer_identity(b->declared_physical_value);
  return a_storage && a_storage == b_storage;
}

/* Tinygrad's UOp.base follows movement src[0] to the underlying storage
 * lineage. Model does not yet serialize offset/stride-aware named view
 * resources, so two named state values related only by such a view must fail
 * closed instead of being snapshotted as independent parameters. */
static bool model_value_is_movement_view_of(const PolyUOp *view, const PolyUOp *base) {
  if (!view || !base || view == base) return false;
  while (view && view != base && view->n_src > 0 && poly_opset_has(POLY_GROUP_MOVEMENT, view->op))
    view = view->src[0];
  return view == base;
}

static bool model_role_is_state(uint8_t role) {
  return role == POLY_ROLE_PARAM || role == POLY_ROLE_AUX;
}

static bool model_role_is_abi_input(uint8_t role) {
  return role == POLY_ROLE_INPUT || role == POLY_ROLE_TARGET;
}

static bool build_snapshot_depends_on_abi_input(PolyModel *inst, const BuildBinding *state) {
  if (!inst || !inst->ctx || !inst->build || !state || !state->declared_logical_value) return true;
  for (int i = 0; i < inst->build->n_bindings; i++) {
    const BuildBinding *abi = &inst->build->bindings[i];
    if (!model_role_is_abi_input(abi->role)) continue;
    if ((abi->declared_logical_value &&
         poly_uop_reachable(inst->ctx, state->declared_logical_value, abi->declared_logical_value)
        ) ||
        (abi->buffer && poly_uop_reachable(inst->ctx, state->declared_logical_value, abi->buffer)))
      return true;
  }
  return false;
}

static bool make_build_snapshot_buffers(
    PolyCtx *ctx,
    PolyDType dtype,
    int64_t numel,
    PolyDevice device,
    PolyUOp **logical_out,
    PolyUOp **physical_out
) {
  if (logical_out) *logical_out = NULL;
  if (physical_out) *physical_out = NULL;
  if (!ctx || !logical_out || !physical_out || numel < 0 || !poly_device_can_execute(device))
    return false;

  /* Polygrad's portable resource identity and current UOp.new_buffer physical
   * form share one numeric slot. Snapshot plumbing is not a live Tensor. */
  int64_t slot = poly_ctx_next_unique_id(ctx);
  PolyUOp *device_uop = poly_device_uop(ctx, device);
  PolyUOp *logical = poly_uop_new_logical_buffer_with_slot(ctx, dtype, numel, slot);
  PolyUOp *physical =
      logical && device_uop ? poly_uop_new_buffer(ctx, device_uop, numel, dtype, slot) : NULL;
  if (!logical || !physical) return false;
  *logical_out = logical;
  *physical_out = physical;
  return true;
}

/* C argument adaptation for current Tinygrad UOp.new_buffer. */
static PolyUOp *model_new_buffer(PolyCtx *ctx, PolyDType dtype, int64_t numel, PolyUOp *like) {
  /* Training storage follows the placed graph, not the frontend's default. */
  const char *device = poly_uop_device_name(ctx, like);
  PolyUOp *device_uop = device ? poly_device_uop_from_name(ctx, device) : NULL;
  return device_uop
             ? poly_uop_new_buffer(ctx, device_uop, numel, dtype, poly_ctx_next_unique_id(ctx))
             : NULL;
}

typedef struct {
  BuildBufferTransaction *transaction;
  int cap;
} BuildBufferTransactionCapture;

static void capture_build_buffer_binding(const void *key, void *value, void *userdata) {
  BuildBufferTransactionCapture *capture = userdata;
  if (!capture || !capture->transaction || capture->transaction->n >= capture->cap) return;
  int i = capture->transaction->n++;
  capture->transaction->keys[i] = (PolyUOp *)key;
  capture->transaction->heads[i] = (PolyBuffer *)value;
  capture->transaction->saved_heads[i] = *(PolyBuffer *)value;
}

static void build_buffer_transaction_discard(PolyCtx *ctx, BuildBufferTransaction *transaction);

static bool build_buffer_transaction_begin(PolyCtx *ctx, BuildBufferTransaction *transaction) {
  if (!ctx || !transaction) return false;
  memset(transaction, 0, sizeof(*transaction));
  size_t cap_size = poly_map_len(ctx->buffers);
  if (cap_size > INT_MAX) return false;
  int cap = (int)cap_size;
  if (cap == 0) return true;
  transaction->keys = calloc((size_t)cap, sizeof(*transaction->keys));
  transaction->heads = calloc((size_t)cap, sizeof(*transaction->heads));
  transaction->saved_heads = calloc((size_t)cap, sizeof(*transaction->saved_heads));
  if (!transaction->keys || !transaction->heads || !transaction->saved_heads) {
    free(transaction->keys);
    free(transaction->heads);
    free(transaction->saved_heads);
    memset(transaction, 0, sizeof(*transaction));
    return false;
  }
  BuildBufferTransactionCapture capture = {.transaction = transaction, .cap = cap};
  poly_map_foreach(ctx->buffers, capture_build_buffer_binding, &capture);
  if (transaction->n != cap) {
    build_buffer_transaction_discard(ctx, transaction);
    return false;
  }
  /* Polygrad's C-only Model transaction replaces Tinygrad's live Tensor
   * ownership (2026-08-22/a9069c177a9d tensor.py:247-262).  Keep captured
   * residency alive across allocation safe points until commit or rollback. */
  for (int i = 0; i < transaction->n; i++) {
    if (poly_uop_retain(ctx, transaction->keys[i]) != 0) {
      build_buffer_transaction_discard(ctx, transaction);
      return false;
    }
    transaction->n_retained++;
  }
  return true;
}

static void build_buffer_transaction_discard(PolyCtx *ctx, BuildBufferTransaction *transaction) {
  if (!transaction) return;
  for (int i = 0; i < transaction->n_retained; i++)
    poly_uop_release(ctx, transaction->keys[i]);
  free(transaction->keys);
  free(transaction->heads);
  free(transaction->saved_heads);
  memset(transaction, 0, sizeof(*transaction));
}

static int build_buffer_transaction_find(
    const BuildBufferTransaction *transaction,
    const PolyUOp *key
) {
  if (!transaction || !key) return -1;
  for (int i = 0; i < transaction->n; i++)
    if (transaction->keys[i] == key) return i;
  return -1;
}

typedef struct {
  PolyUOp **keys;
  int cap;
  int n;
} BuildBufferCurrentKeys;

static void capture_current_buffer_key(const void *key, void *value, void *userdata) {
  (void)value;
  BuildBufferCurrentKeys *capture = userdata;
  if (!capture || capture->n >= capture->cap) return;
  capture->keys[capture->n++] = (PolyUOp *)key;
}

static bool build_buffer_transaction_rollback(
    PolyCtx *ctx,
    const BuildBufferTransaction *transaction
) {
  if (!ctx || !transaction) return false;
  size_t current_cap_size = poly_map_len(ctx->buffers);
  if (current_cap_size > INT_MAX) return false;
  int current_cap = (int)current_cap_size;
  PolyUOp **current_keys =
      current_cap > 0 ? calloc((size_t)current_cap, sizeof(*current_keys)) : NULL;
  if (current_cap > 0 && !current_keys) return false;
  BuildBufferCurrentKeys current = {
      .keys = current_keys,
      .cap = current_cap,
      .n = 0,
  };
  poly_map_foreach(ctx->buffers, capture_current_buffer_key, &current);
  if (current.n != current_cap) {
    free(current_keys);
    return false;
  }

  bool ok = true;
  int added = 0;
  for (int i = 0; i < current.n; i++) {
    PolyUOp *key = current.keys[i];
    int prior = build_buffer_transaction_find(transaction, key);
    if (prior < 0) {
      current.keys[added++] = key;
      continue;
    }
    PolyBuffer *saved_head = transaction->heads[prior];
    PolyBuffer *head = poly_buffer_get(ctx, key);
    if (head != saved_head) {
      PolyBuffer *cursor = head;
      while (cursor && cursor != saved_head)
        cursor = cursor->src;
      if (cursor != saved_head) {
        ok = false;
        continue;
      }
      cursor = head;
      while (cursor && cursor != saved_head) {
        PolyBuffer *next = cursor->src;
        cursor->src = NULL;
        poly_buffer_free_chain(ctx, cursor);
        cursor = next;
      }
    }
    *saved_head = transaction->saved_heads[prior];
    poly_buffer_publish_metadata(ctx, key, saved_head);
  }
  /* The hash walk can list a temporary base before its views. Restore
   * caller edges first, then drain only the transaction's additions. */
  while (added > 0) {
    int pending = 0;
    for (int i = 0; i < added; i++) {
      PolyUOp *key = current.keys[i];
      poly_buffer_remove(ctx, key);
      if (poly_buffer_get(ctx, key)) current.keys[pending++] = key;
    }
    if (pending == added) {
      ok = false;
      break;
    }
    added = pending;
  }
  free(current_keys);

  for (int i = 0; i < transaction->n; i++) {
    PolyUOp *key = transaction->keys[i];
    if (poly_buffer_get(ctx, key)) continue;
    *transaction->heads[i] = transaction->saved_heads[i];
    poly_buffer_publish_metadata(ctx, key, transaction->heads[i]);
  }
  return ok;
}

static void release_build_named_value_snapshots(PolyCtx *ctx, PolyModelBuildState *build) {
  if (!ctx || !build) return;
  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *binding = &build->bindings[i];
    if (!binding->needs_snapshot) continue;
    /* Before evaluation physical_buffer can still be the caller's residency.
     * Only the binding that acquired a fresh snapshot owns its removal.
     * Aliases borrow that snapshot and never acquire its retain. */
    if (binding->snapshot_residency_retained) {
      poly_buffer_remove(ctx, binding->physical_buffer);
      poly_uop_release(ctx, binding->physical_buffer);
    }
    binding->buffer = NULL;
    binding->physical_buffer = NULL;
    binding->initial_data_buffer = NULL;
    binding->snapshot_residency_retained = false;
  }
}

static PolyStatus snapshot_build_named_value(PolyModel *inst, BuildBinding *binding) {
  if (!inst || !inst->ctx || !binding || !binding->declared_logical_value ||
      !binding->declared_physical_value)
    return POLY_STATUS_INVALID;
  int64_t numel = poly_shape_numel_checked(binding->shape, binding->ndim);
  PolyDevice device = poly_uop_device(binding->declared_physical_value);
  if (!poly_device_can_execute(device)) device = poly_ctx_get_preferred_device(inst->ctx);
  if (!poly_device_can_execute(device)) device = poly_device_default();
  if (numel < 0 || !poly_device_can_execute(device)) return POLY_STATUS_INVALID;

  PolyUOp *logical_buffer = NULL;
  PolyUOp *physical_buffer = NULL;
  /* Tinygrad 2026-08-22/a9069c177a9d UOp.new_buffer forbids weak storage;
   * UOp.empty_like commits inferred values with strong_dtype
   * (uop/ops.py:814-827). A named initializer crosses the same persistent
   * storage boundary while its preserved logical value remains weak. */
  PolyDType storage_dtype = poly_dtype_strong(binding->declared_logical_value->dtype);
  if (!make_build_snapshot_buffers(
          inst->ctx, storage_dtype, numel, device, &logical_buffer, &physical_buffer
      ))
    return POLY_STATUS_ERROR;

  binding->buffer = logical_buffer;
  binding->physical_buffer = physical_buffer;
  /* Tinygrad keeps a realized named Tensor's UOp live until its bytes are
   * consumed. Model's C-only build adapter needs the equivalent explicit
   * owner across allocation safe points before the built Model exists. */
  if (poly_uop_retain(inst->ctx, physical_buffer) != 0) return POLY_STATUS_ERROR;
  binding->snapshot_residency_retained = true;

  /* A current BUFFER/view already owns the requested bytes.  Otherwise
   * evaluate the exact eager physical value into the fresh resource without
   * publishing callify's becomes-map to any live Tensor. */
  if (!binding->initial_data_buffer && numel > 0) {
    int64_t flat[] = {numel};
    PolyUOp *flat_value = poly_uop_reshape(inst->ctx, binding->declared_physical_value, flat, 1);
    PolyUOp *store = flat_value ? poly_uop_store_val(inst->ctx, physical_buffer, flat_value) : NULL;
    PolyUOp *sink = store ? poly_uop_sink1(inst->ctx, store) : NULL;
    if (!sink || poly_realize_sink(inst->ctx, sink) != 0) return POLY_STATUS_ERROR;
    binding->initial_data_buffer = physical_buffer;
  }
  return POLY_STATUS_OK;
}

static PolyStatus prepare_build_named_value_snapshots(PolyModel *inst) {
  PolyModelBuildState *build = inst ? inst->build : NULL;
  if (!inst || !build || !inst->ctx) return POLY_STATUS_INVALID;

  /* A named initializer is evaluated only while packaging. If it depends on
   * an ABI input/target, substituting the named value with persistent storage
   * would erase a per-call dependency/effect. Reject before evaluating it. */
  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *binding = &build->bindings[i];
    if (!binding->needs_snapshot || !model_role_is_state(binding->role)) continue;
    if (build_snapshot_depends_on_abi_input(inst, binding)) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "named state '%s' depends on an input or target",
          binding->name
      );
      return POLY_STATUS_INVALID;
    }
  }

  /* Full storage aliases already share one logical buffer identity. A named
   * partial/lazy movement view has different value identity but the same
   * physical lineage; until named view resources carry offsets/strides, it
   * must not silently become independent storage. */
  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *a = &build->bindings[i];
    if (!model_role_is_state(a->role)) continue;
    for (int j = 0; j < i; j++) {
      BuildBinding *b = &build->bindings[j];
      if (!model_role_is_state(b->role) || a->declared_logical_value == b->declared_logical_value ||
          (a->buffer && a->buffer == b->buffer))
        continue;
      if (model_value_is_movement_view_of(a->declared_physical_value, b->declared_physical_value) ||
          model_value_is_movement_view_of(b->declared_physical_value, a->declared_physical_value)) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "unsupported named view state for '%s' and '%s'",
            b->name, a->name
        );
        return POLY_STATUS_INVALID;
      }
    }
  }

  /* Validate occurrence injectivity before evaluating any initializer. */
  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *a = &build->bindings[i];
    if (!a->needs_snapshot) continue;
    for (int j = 0; j < i; j++) {
      BuildBinding *b = &build->bindings[j];
      if (!b->needs_snapshot) continue;
      const bool same_logical = a->declared_logical_value == b->declared_logical_value;
      const bool same_alias = build_snapshot_bindings_are_one_alias(a, b);
      if (same_logical && !same_alias) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "ambiguous state occurrence for '%s' and '%s'",
            b->name, a->name
        );
        return POLY_STATUS_INVALID;
      }
      if (!same_logical && same_alias) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "unsupported named view state for '%s' and '%s'",
            b->name, a->name
        );
        return POLY_STATUS_INVALID;
      }
    }
  }

  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *binding = &build->bindings[i];
    if (!binding->needs_snapshot) continue;
    int alias = -1;
    for (int j = 0; j < i; j++) {
      BuildBinding *prior = &build->bindings[j];
      if (prior->needs_snapshot &&
          prior->declared_logical_value == binding->declared_logical_value &&
          build_snapshot_bindings_are_one_alias(prior, binding)) {
        alias = j;
        break;
      }
    }
    if (alias >= 0) {
      BuildBinding *prior = &build->bindings[alias];
      binding->buffer = prior->buffer;
      binding->physical_buffer = prior->physical_buffer;
      binding->initial_data_buffer = prior->initial_data_buffer;
      continue;
    }
    PolyStatus st = snapshot_build_named_value(inst, binding);
    if (st != POLY_STATUS_OK) {
      release_build_named_value_snapshots(inst->ctx, build);
      poly_model_set_error(
          inst, st, __func__, "failed to snapshot named state '%s'", binding->name
      );
      return st;
    }
  }
  return POLY_STATUS_OK;
}

typedef struct {
  const PolyModelBuildState *build;
} BuildNamedValueGate;

static bool build_named_value_gate(PolyUOp *u, void *user_data) {
  const BuildNamedValueGate *gate = user_data;
  if (!u || !gate || !gate->build) return false;
  for (int i = 0; i < gate->build->n_bindings; i++) {
    const BuildBinding *binding = &gate->build->bindings[i];
    if (binding->role != POLY_ROLE_OUTPUT && binding->declared_logical_value == u) return false;
  }
  return true;
}

static PolyStatus validate_build_reachable_storage(PolyModel *inst) {
  PolyModelBuildState *build = inst ? inst->build : NULL;
  if (!inst || !build || !inst->ctx) return POLY_STATUS_INVALID;

  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *out = &build->bindings[i];
    if (out->role != POLY_ROLE_OUTPUT) continue;

    PolyUOp *root = out->declared_logical_value;
    if (!root) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "output '%s' has no tensor root", out->name
      );
      return POLY_STATUS_INVALID;
    }

    BuildNamedValueGate gate = {build};
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort_ex_user_alloc(
        inst->ctx, root, &n_topo, build_named_value_gate, &gate, false
    );
    if (!topo && n_topo != 0) {
      poly_model_set_error(
          inst, POLY_STATUS_ERROR, __func__, "failed to walk output '%s' graph", out->name
      );
      return POLY_STATUS_ERROR;
    }

    for (int j = 0; j < n_topo; j++) {
      PolyUOp *u = topo[j];
      if (!u || (u->op != POLY_OP_BUFFER && u->op != POLY_OP_PARAM)) continue;
      /* UOp.variable is an ALU BUFFER, not an unbound tensor allocation. */
      if (poly_uop_is_variable(u) || poly_uop_is_alu_param(u)) continue;
      if (find_build_storage_binding(build, u)) continue;
      PolyTensor *leaf_tensor = poly_tensor_find_storage_identity(inst->ctx, u);
      if (leaf_tensor && poly_tensor_provenance(leaf_tensor) != POLY_TENSOR_PROVENANCE_UNKNOWN &&
          poly_tensor_provenance(leaf_tensor) != POLY_TENSOR_PROVENANCE_CONST_INIT) {
        poly_uop_toposort_free(topo);
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "output '%s' references unbound %s storage %s",
            out->name,
            poly_tensor_provenance(leaf_tensor) == POLY_TENSOR_PROVENANCE_USER_INPUT ? "input"
                                                                                     : "state",
            poly_op_name(u->op)
        );
        return POLY_STATUS_INVALID;
      }
      poly_uop_toposort_free(topo);
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "output '%s' references unbound storage %s",
          out->name, poly_op_name(u->op)
      );
      return POLY_STATUS_INVALID;
    }
    poly_uop_toposort_free(topo);
  }
  return POLY_STATUS_OK;
}

static PolyStatus validate_build_entrypoints(PolyModel *inst) {
  PolyModelBuildState *build = inst->build;
  if (build->n_entrypoints <= 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "model has no entrypoints");
    return POLY_STATUS_INVALID;
  }
  for (int i = 0; i < build->n_entrypoints; i++) {
    BuildEntrypoint *ep = &build->entrypoints[i];
    for (int j = 0; j < ep->n_inputs; j++) {
      BuildBinding *b = find_build_binding(build, ep->inputs[j]);
      if (!b || !(b->role == POLY_ROLE_INPUT || b->role == POLY_ROLE_TARGET ||
                  b->role == POLY_ROLE_PARAM || b->role == POLY_ROLE_AUX)) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "entrypoint '%s' references unknown input '%s'",
            ep->name, ep->inputs[j]
        );
        return POLY_STATUS_INVALID;
      }
    }
    for (int j = 0; j < ep->n_outputs; j++) {
      BuildBinding *b = find_build_binding(build, ep->outputs[j]);
      if (!b || b->role != POLY_ROLE_OUTPUT) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "entrypoint '%s' references unknown output '%s'",
            ep->name, ep->outputs[j]
        );
        return POLY_STATUS_INVALID;
      }
    }
    if (ep->objective) {
      BuildBinding *objective = NULL;
      for (int j = 0; j < ep->n_outputs; j++) {
        if (strcmp(ep->objective, ep->outputs[j]) == 0) {
          objective = find_build_binding(build, ep->outputs[j]);
          break;
        }
      }
      if (!objective) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "entrypoint '%s' objective '%s' is not an output",
            ep->name, ep->objective
        );
        return POLY_STATUS_INVALID;
      }
      int64_t numel = poly_shape_numel_checked(objective->shape, objective->ndim);
      if (numel != 1) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "entrypoint '%s' objective '%s' must be scalar or one element", ep->name, ep->objective
        );
        return POLY_STATUS_INVALID;
      }
    }
  }
  return POLY_STATUS_OK;
}

/* Tensor.assign embeds view writes as AFTER(base, AFTER(view, STORE(...))).
 * Capture adds that storage value beside its output. Unwrap only the effect
 * chain; STORE's target/value retain earlier dependencies and write ordering. */
static PolyUOp *model_capture_store(PolyUOp *effect) {
  if (!effect || effect->op != POLY_OP_AFTER) return NULL;
  while (effect->op == POLY_OP_AFTER && effect->n_src == 2)
    effect = effect->src[1];
  return effect->op == POLY_OP_STORE ? effect : NULL;
}

static PolyStatus poly_model_build_impl(PolyModel *inst, PolyDiagnostic *err) {
  if (require_stage(inst, POLY_MODEL_BUILDING, __func__) != POLY_STATUS_OK) {
    poly_model_copy_error(inst, err);
    return POLY_STATUS_BAD_STAGE;
  }
  PolyModelBuildState *build = inst->build;
  BuildBufferTransaction buffer_transaction = {0};
  bool buffer_transaction_active = false;
  PolyStatus st = validate_build_entrypoints(inst);
  if (st != POLY_STATUS_OK) goto fail;
  st = validate_build_reachable_storage(inst);
  if (st != POLY_STATUS_OK) goto fail;
  /* All graph/name/role checks must precede evaluation of a lazy named value.
   * A rejected from_bindings adapter must not realize into its caller's ctx. */
  if (!build_buffer_transaction_begin(inst->ctx, &buffer_transaction)) {
    poly_model_set_error(
        inst, POLY_STATUS_NOMEM, __func__, "failed to snapshot caller buffer residency"
    );
    st = POLY_STATUS_NOMEM;
    goto fail;
  }
  buffer_transaction_active = true;
  st = prepare_build_named_value_snapshots(inst);
  if (st != POLY_STATUS_OK) goto fail;
  if (build->n_bindings <= 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "model has no bindings");
    st = POLY_STATUS_INVALID;
    goto fail;
  }

  PolyIrBufEntry *bufs = calloc((size_t)build->n_bindings, sizeof(*bufs));
  PolyIrEntrypoint *eps = calloc((size_t)build->n_entrypoints, sizeof(*eps));
  if (!bufs || !eps) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    st = POLY_STATUS_NOMEM;
    goto pack_fail;
  }

  for (int i = 0; i < build->n_bindings; i++) {
    BuildBinding *b = &build->bindings[i];
    if (b->role == POLY_ROLE_OUTPUT) {
      PolyUOp *value = b->declared_logical_value;
      int64_t numel = poly_shape_numel_checked(b->shape, b->ndim);
      b->buffer = poly_uop_new_logical_buffer(inst->ctx, poly_dtype_strong(value->dtype), numel);
      bool dynamic = false;
      PolyUOp *dims[POLY_IR_MAX_DIMS];
      for (int d = 0; d < b->ndim; d++) {
        dims[d] = poly_uop_shape_dim(inst->ctx, value, d);
        dynamic |= dims[d] && dims[d]->op != POLY_OP_CONST;
      }
      if (b->buffer && dynamic)
        b->buffer = model_storage_view(inst->ctx, b->buffer, b->shape, dims, b->ndim);
      if (!b->buffer) {
        poly_model_set_error(
            inst, POLY_STATUS_ERROR, __func__, "failed to create output buffer '%s'", b->name
        );
        st = POLY_STATUS_ERROR;
        goto pack_fail;
      }
    }
    if (b->role == POLY_ROLE_OUTPUT && !b->buffer) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "binding '%s' has no buffer", b->name
      );
      st = POLY_STATUS_INVALID;
      goto pack_fail;
    }
    bufs[i] = (PolyIrBufEntry){
        .name = b->name,
        .role = b->role,
        .buffer = b->role == POLY_ROLE_OUTPUT ? b->buffer : b->declared_logical_value,
        .ndim = b->ndim,
        .trainable = b->trainable,
        .trainable_set = true,
        .transient_zero = (b->flags & POLY_BIND_F_TRANSIENT_ZERO) != 0,
    };
    if (b->ndim > 0) memcpy(bufs[i].shape, b->shape, (size_t)b->ndim * sizeof(int64_t));
  }

  for (int i = 0; i < build->n_entrypoints; i++) {
    BuildEntrypoint *ep = &build->entrypoints[i];
    size_t capacity = (size_t)ep->n_outputs;
    for (int j = 0; j < ep->n_outputs; j++) {
      PolyUOp *value = find_build_binding(build, ep->outputs[j])->declared_logical_value;
      if (value->op == POLY_OP_AFTER) capacity += value->n_src - 1;
    }
    if (capacity > UINT16_MAX) {
      st = POLY_STATUS_INVALID;
      goto pack_fail;
    }
    PolyUOp **logical_stores = calloc(capacity, sizeof(*logical_stores));
    if (!logical_stores) {
      free(logical_stores);
      poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
      st = POLY_STATUS_NOMEM;
      goto pack_fail;
    }
    int n_stores = ep->n_outputs;
    for (int j = 0; j < ep->n_outputs; j++) {
      BuildBinding *out = find_build_binding(build, ep->outputs[j]);
      PolyUOp *logical_value = out->declared_logical_value;
      /* Capture packages auxiliary effects beside a result. Seal them as
       * sibling SINK stores, keeping result arithmetic outside storage AFTER
       * chains. Assignment and CALL results stay intact. */
      bool capture_effects = logical_value->op == POLY_OP_AFTER && logical_value->n_src > 1;
      for (int k = 1; capture_effects && k < logical_value->n_src; k++) {
        capture_effects = model_capture_store(logical_value->src[k]) != NULL;
      }
      if (capture_effects) {
        for (int k = 1; k < logical_value->n_src; k++) {
          PolyUOp *store = model_capture_store(logical_value->src[k]);
          bool duplicate = false;
          for (int e = ep->n_outputs; e < n_stores; e++)
            duplicate |= logical_stores[e] == store;
          if (!duplicate) logical_stores[n_stores++] = store;
        }
        logical_value = logical_value->src[0];
      }
      int64_t numel = poly_shape_numel_checked(out->shape, out->ndim);
      if (out->buffer->op == POLY_OP_BUFFER && !(out->ndim == 1 && out->shape[0] == numel)) {
        int64_t flat[] = {numel};
        logical_value = poly_uop_reshape(inst->ctx, logical_value, flat, 1);
      }
      logical_stores[j] = poly_uop_store_val(inst->ctx, out->buffer, logical_value);
    }
    eps[i].name = ep->name;
    eps[i].sink = poly_uop_sink_n(inst->ctx, logical_stores, n_stores);
    eps[i].inputs = (const char **)ep->inputs;
    eps[i].n_inputs = ep->n_inputs;
    eps[i].outputs = (const char **)ep->outputs;
    eps[i].n_outputs = ep->n_outputs;
    eps[i].objective = ep->objective;
    eps[i].flags = ep->flags;
    free(logical_stores);
    if (!eps[i].sink) {
      poly_model_set_error(
          inst, POLY_STATUS_ERROR, __func__, "failed to build entrypoint '%s'", ep->name
      );
      st = POLY_STATUS_ERROR;
      goto pack_fail;
    }
  }

  for (int i = 0; i < inst->n_controls; i++) {
    PolyIrControl *control = &inst->controls[i];
    int ep = 0;
    while (ep < build->n_entrypoints && strcmp(eps[ep].name, control->entrypoint))
      ep++;
    if (ep == build->n_entrypoints) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "control '%s' references unknown entrypoint '%s'",
          control->name, control->entrypoint
      );
      st = POLY_STATUS_INVALID;
      goto pack_fail;
    }
    st = model_validate_control(
        inst, eps[ep].name, eps[ep].objective, eps[ep].sink, control->name, control->variable
    );
    if (st != POLY_STATUS_OK) goto pack_fail;
  }

  PolyIrSpec spec = {
      .ctx = inst->ctx,
      .bufs = bufs,
      .n_bufs = build->n_bindings,
      .entrypoints = eps,
      .n_entrypoints = build->n_entrypoints,
      .controls = inst->controls,
      .n_controls = inst->n_controls,
  };
  PolyDevice default_device = poly_ctx_get_preferred_device(inst->ctx);
  if (!poly_device_can_execute(default_device)) default_device = poly_device_default();
  PolyModel *built = model_from_spec(
      &spec, NULL, NULL, default_device, false, false, build->bindings, &inst->last_error
  );
  free(bufs);
  free(eps);
  if (!built) {
    poly_model_set_error(inst, POLY_STATUS_ERROR, __func__, "failed to pack runtime model");
    st = POLY_STATUS_ERROR;
    goto fail;
  }
  if (copy_initial_buffer_data(built, inst->ctx, build) != 0) {
    poly_model_free(built);
    poly_model_set_error(inst, POLY_STATUS_ERROR, __func__, "failed to snapshot initial state");
    st = POLY_STATUS_ERROR;
    goto fail;
  }
  release_build_named_value_snapshots(inst->ctx, build);
  if (poly_model_set_device_impl(built, default_device) != 0) {
    poly_model_free(built);
    poly_model_set_error(inst, POLY_STATUS_ERROR, __func__, "default placement failed");
    st = POLY_STATUS_ERROR;
    goto fail;
  }
  PolyModelOptions opts = build->opts;
  build_buffer_transaction_discard(inst->ctx, &buffer_transaction);
  build_state_free(build);
  for (int i = 0; i < inst->n_residency_roots; i++)
    poly_uop_release(inst->ctx, inst->residency_roots[i]);
  free(inst->residency_roots);
  model_controls_free(inst);
  built->metadata = inst->metadata;
  *inst = *built;
  free(built);
  inst->stage = POLY_MODEL_BUILT;
  inst->build = NULL;
  inst->owns_ctx = opts.own_ctx_on_success;
  memset(&inst->last_error, 0, sizeof(inst->last_error));
  if (err) memset(err, 0, sizeof(*err));
  return POLY_STATUS_OK;

pack_fail:
  free(bufs);
  free(eps);

fail:
  if (build) release_build_named_value_snapshots(inst->ctx, build);
  if (buffer_transaction_active) {
    if (!build_buffer_transaction_rollback(inst->ctx, &buffer_transaction)) {
      poly_model_set_error(
          inst, POLY_STATUS_ERROR, __func__, "failed to restore caller buffer residency"
      );
      st = POLY_STATUS_ERROR;
    }
    build_buffer_transaction_discard(inst->ctx, &buffer_transaction);
  }
  inst->stage = POLY_MODEL_FAILED;
  if (build && build->opts.own_ctx_on_failure) inst->owns_ctx = true;
  poly_model_copy_error(inst, err);
  return st;
}

static bool runtime_module_has_input(const RuntimeModule *module, PolyUOp *u) {
  if (!module || !u) return false;
  for (int i = 0; i < module->n_inputs; i++)
    if (module->logical_inputs[i] == u) return true;
  return false;
}

static bool runtime_modules_valid(
    const PolyModel *inst,
    const RuntimeModule *modules,
    int n_modules
) {
  if (!inst || !modules || n_modules <= 0) return false;
  for (int i = 0; i < n_modules; i++) {
    const RuntimeModule *module = &modules[i];
    if (!valid_binding_name(module->name) || module->n_inputs < 0 ||
        (module->n_inputs > 0 && !module->logical_inputs) || !module->logical_output ||
        !poly_ctx_owns_ptr(inst->ctx, module->logical_output))
      return false;
    for (int j = 0; j < i; j++)
      if (strcmp(modules[j].name, module->name) == 0 ||
          modules[j].logical_output == module->logical_output)
        return false;
    for (int j = 0; j < module->n_inputs; j++) {
      PolyUOp *input = module->logical_inputs[j];
      if (!input || !poly_ctx_owns_ptr(inst->ctx, input) || input == module->logical_output ||
          !poly_uop_reachable(inst->ctx, module->logical_output, input))
        return false;
      for (int k = 0; k < j; k++)
        if (module->logical_inputs[k] == input) return false;
    }

    bool entry_reachable = false;
    for (int j = 0; j < inst->n_entrypoints && !entry_reachable; j++)
      entry_reachable =
          poly_uop_reachable(inst->ctx, inst->entrypoints[j].logical_sink, module->logical_output);
    if (!entry_reachable) return false;

    for (int j = 0; j < n_modules; j++) {
      if (i == j ||
          !poly_uop_reachable(inst->ctx, module->logical_output, modules[j].logical_output))
        continue;
      if (j >= i || !runtime_module_has_input(module, modules[j].logical_output)) return false;
    }
  }
  return true;
}

static int poly_model_define_modules_impl(
    PolyModel *inst,
    const PolyModelModuleSpec *modules,
    int n_modules
) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !inst->ctx || !modules || n_modules <= 0)
    return -1;

  RuntimeModule *candidate = calloc((size_t)n_modules, sizeof(*candidate));
  if (!candidate) return -1;
  int rc = -1;

  for (int i = 0; i < n_modules; i++) {
    const PolyModelModuleSpec *src = &modules[i];
    PolyUOp *output = src->output ? poly_tensor_uop_logical(src->output) : NULL;
    if (!valid_binding_name(src->name) || src->n_inputs < 0 ||
        (src->n_inputs > 0 && !src->inputs) || !output || !poly_ctx_owns_ptr(inst->ctx, output))
      goto cleanup;
    candidate[i].name = dup_cstr(src->name);
    candidate[i].logical_output = output;
    candidate[i].n_inputs = src->n_inputs;
    candidate[i].logical_inputs =
        src->n_inputs > 0 ? calloc((size_t)src->n_inputs, sizeof(PolyUOp *)) : NULL;
    if (!candidate[i].name || (src->n_inputs > 0 && !candidate[i].logical_inputs)) goto cleanup;
    for (int j = 0; j < src->n_inputs; j++) {
      PolyUOp *input = src->inputs[j] ? poly_tensor_uop_logical(src->inputs[j]) : NULL;
      if (!input || !poly_ctx_owns_ptr(inst->ctx, input) || input == output ||
          !poly_uop_reachable(inst->ctx, output, input))
        goto cleanup;
      candidate[i].logical_inputs[j] = input;
    }
  }

  if (!runtime_modules_valid(inst, candidate, n_modules)) goto cleanup;

  runtime_modules_free(inst->modules, inst->n_modules);
  inst->modules = candidate;
  inst->n_modules = n_modules;
  candidate = NULL;
  rc = 0;

cleanup:
  runtime_modules_free(candidate, n_modules);
  return rc;
}

static int poly_model_define_module_arrays_impl(
    PolyModel *inst,
    const char **names,
    PolyTensor **inputs,
    const int *input_counts,
    PolyTensor **outputs,
    int n_modules
) {
  if (!inst || !names || !input_counts || !outputs || n_modules <= 0) return -1;
  PolyModelModuleSpec *modules = calloc((size_t)n_modules, sizeof(PolyModelModuleSpec));
  if (!modules) return -1;
  int input_off = 0;
  int rc = -1;
  for (int i = 0; i < n_modules; i++) {
    if (input_counts[i] < 0 || (input_counts[i] > 0 && !inputs)) goto cleanup;
    modules[i] = (PolyModelModuleSpec){
        .name = names[i],
        .inputs = input_counts[i] > 0 ? &inputs[input_off] : NULL,
        .n_inputs = input_counts[i],
        .output = outputs[i],
    };
    input_off += input_counts[i];
  }
  rc = poly_model_define_modules_impl(inst, modules, n_modules);

cleanup:
  free(modules);
  return rc;
}

PolyModel *poly_model_from_bindings(
    PolyCtx *ctx,
    const PolyBindingSpec *bindings,
    int n_bindings,
    const PolyEntrypointSpec *entrypoints,
    int n_entrypoints,
    const PolyModelOptions *opts,
    PolyDiagnostic *err
) {
  if (err) poly_diagnostic_init(err, __func__);
  if (!ctx || !bindings || n_bindings <= 0 || !entrypoints || n_entrypoints <= 0) {
    poly_diagnostic_setf(
        err, __func__, "INVALID_ARGUMENT", "model.construct",
        "context, bindings and entrypoints are required"
    );
    return NULL;
  }
  PolyModel *inst = poly_model_new(ctx, opts);
  if (!inst) {
    poly_diagnostic_setf(
        err, __func__, "OUT_OF_MEMORY", "model.construct", "failed to allocate Model builder"
    );
    return NULL;
  }

  /* The one-shot constructor owns all internal build/snapshot work, including
   * failures before a public Model handle exists. End before failure cleanup,
   * which may destroy an owned context. */
  PolyErrorScope scope;
  uint64_t epoch = ctx->execution_write_epoch;
  poly_error_begin(ctx, &scope, __func__);

  typedef struct {
    PolyTensor *tensor;
    PolyTensorProvenance provenance;
  } TensorMetadataSnapshot;
  TensorMetadataSnapshot *metadata = calloc((size_t)n_bindings, sizeof(*metadata));
  int n_metadata = 0;
  if (!metadata) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "out of memory");
    goto fail;
  }
  /* append_build_binding publishes role metadata immediately for the staged
   * builder API.  The one-shot adapter is transactional: capture every unique
   * caller Tensor before the first append and restore it if any later graph,
   * snapshot, packing or placement step rejects the Model. */
  for (int i = 0; i < n_bindings; i++) {
    PolyTensor *tensor = bindings[i].tensor;
    if (!tensor) continue;
    bool seen = false;
    for (int j = 0; j < n_metadata; j++)
      if (metadata[j].tensor == tensor) {
        seen = true;
        break;
      }
    if (seen) continue;
    metadata[n_metadata++] = (TensorMetadataSnapshot){
        .tensor = tensor,
        .provenance = tensor->provenance,
    };
  }
  for (int i = 0; i < n_bindings; i++) {
    const PolyBindingSpec *b = &bindings[i];
    bool output = b->role == POLY_ROLE_OUTPUT;
    bool trainable = b->role == POLY_ROLE_PARAM && !(b->flags & POLY_BIND_F_FROZEN);
    PolyTensorProvenance provenance = POLY_TENSOR_PROVENANCE_UNKNOWN;
    switch (b->role) {
    case POLY_ROLE_INPUT:
    case POLY_ROLE_TARGET:
      provenance = POLY_TENSOR_PROVENANCE_USER_INPUT;
      break;
    case POLY_ROLE_PARAM:
    case POLY_ROLE_AUX:
      provenance = POLY_TENSOR_PROVENANCE_STATE_LOADED;
      break;
    case POLY_ROLE_OUTPUT:
      provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
      break;
    default:
      break;
    }
    PolyStatus st = append_existing_tensor_binding(
        inst, b->name, (uint8_t)b->role, b->tensor, b->flags, !output, trainable, provenance
    );
    if (st != POLY_STATUS_OK) {
      goto fail;
    }
  }
  for (int i = 0; i < n_entrypoints; i++) {
    const PolyEntrypointSpec *ep = &entrypoints[i];
    PolyEntrypointOptions ep_opts = {.objective = ep->objective, .flags = ep->flags};
    PolyStatus st = poly_model_entrypoint_impl(
        inst, ep->name, ep->inputs, ep->n_inputs, ep->outputs, ep->n_outputs, &ep_opts
    );
    if (st != POLY_STATUS_OK) {
      goto fail;
    }
  }
  if (poly_model_build_impl(inst, err) != POLY_STATUS_OK) {
    goto fail;
  }
  free(metadata);
  poly_error_end(ctx, &scope, 0);
  return inst;

fail:
  for (int i = 0; i < n_metadata; i++) {
    metadata[i].tensor->provenance = metadata[i].provenance;
  }
  free(metadata);
  poly_error_import(ctx, &inst->last_error);
  poly_error_outcome(ctx, ctx->execution_write_epoch != epoch ? 2 : 1);
  poly_error_end(ctx, &scope, -1);
  if (err) *err = scope.diagnostic;
  poly_model_free(inst);
  return NULL;
}

static void set_plain_model_error(
    PolyDiagnostic *err,
    int code,
    const char *func,
    const char *msg
) {
  if (!err) return;
  poly_diagnostic_setf(err, func, model_error_code(code), "model", "%s", msg ? msg : "error");
}

PolyModel *poly_model_from_binding_arrays(
    PolyCtx *ctx,
    const char **binding_names,
    const int *binding_roles,
    PolyTensor **binding_tensors,
    const uint32_t *binding_flags,
    int n_bindings,
    const char **entry_names,
    const char **entry_inputs,
    const int *entry_input_counts,
    const char **entry_outputs,
    const int *entry_output_counts,
    const char **entry_objectives,
    const uint32_t *entry_flags,
    int n_entrypoints,
    const PolyModelOptions *opts,
    PolyDiagnostic *err
) {
  if (err) poly_diagnostic_init(err, __func__);
  if (!ctx || !binding_names || !binding_roles || !binding_tensors || n_bindings <= 0 ||
      !entry_names || !entry_input_counts || !entry_output_counts || n_entrypoints <= 0) {
    set_plain_model_error(err, POLY_STATUS_INVALID, __func__, "invalid binding array inputs");
    return NULL;
  }

  PolyBindingSpec *bindings = calloc((size_t)n_bindings, sizeof(PolyBindingSpec));
  PolyEntrypointSpec *entrypoints = calloc((size_t)n_entrypoints, sizeof(PolyEntrypointSpec));
  if (!bindings || !entrypoints) {
    free(bindings);
    free(entrypoints);
    set_plain_model_error(err, POLY_STATUS_NOMEM, __func__, "out of memory");
    return NULL;
  }

  for (int i = 0; i < n_bindings; i++) {
    bindings[i].name = binding_names[i];
    bindings[i].role = binding_roles[i];
    bindings[i].tensor = binding_tensors[i];
    bindings[i].flags = binding_flags ? binding_flags[i] : 0;
  }

  int input_off = 0;
  int output_off = 0;
  for (int i = 0; i < n_entrypoints; i++) {
    int n_inputs = entry_input_counts[i];
    int n_outputs = entry_output_counts[i];
    if (n_inputs < 0 || n_outputs < 0 || (n_inputs > 0 && !entry_inputs) ||
        (n_outputs > 0 && !entry_outputs)) {
      free(bindings);
      free(entrypoints);
      set_plain_model_error(err, POLY_STATUS_INVALID, __func__, "invalid entrypoint arrays");
      return NULL;
    }
    entrypoints[i].name = entry_names[i];
    entrypoints[i].inputs = n_inputs ? &entry_inputs[input_off] : NULL;
    entrypoints[i].n_inputs = n_inputs;
    entrypoints[i].outputs = n_outputs ? &entry_outputs[output_off] : NULL;
    entrypoints[i].n_outputs = n_outputs;
    entrypoints[i].objective = entry_objectives ? entry_objectives[i] : NULL;
    entrypoints[i].flags = entry_flags ? entry_flags[i] : 0;
    input_off += n_inputs;
    output_off += n_outputs;
  }

  PolyModel *inst =
      poly_model_from_bindings(ctx, bindings, n_bindings, entrypoints, n_entrypoints, opts, err);
  free(bindings);
  free(entrypoints);
  return inst;
}

/* Lifecycle */

/* Build a PolyModel from a PolyIrSpec.
 * owns_ctx: if true, the model takes ownership of spec->ctx.
 * free_spec: if true, calls poly_ir_spec_free after building.
 * Handles alias data sharing: entries with the same buffer UOp share one allocation. */
static PolyModel *model_from_spec(
    PolyIrSpec *spec,
    PolyUOp **physical_buffers,
    PolyUOp **physical_sinks,
    PolyDevice initial_device,
    bool owns_ctx,
    bool free_spec,
    const BuildBinding *author_bindings,
    PolyDiagnostic *diagnostic
) {
  PolyCtx *ctx = spec->ctx;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "model.construct");
  PolyModel *inst = calloc(1, sizeof(PolyModel));
  if (!inst) {
    poly_error_set(ctx, "OUT_OF_MEMORY", "model.construct", "failed to allocate Model");
    if (diagnostic && diagnostic->severity != 2) *diagnostic = scope.diagnostic;
    poly_error_finish_attempt(ctx, &scope, scope.previous != NULL);
    if (free_spec) poly_ir_spec_free(spec);
    if (owns_ctx) poly_ctx_destroy(ctx);
    return NULL;
  }
  inst->ctx = spec->ctx;
  inst->owns_ctx = owns_ctx;
  inst->has_portable_source = true;
  inst->stage = POLY_MODEL_BUILT;
  inst->has_physical_capture = physical_buffers && physical_sinks;
  if ((physical_buffers != NULL) != (physical_sinks != NULL)) goto fail;
  if (initial_device == POLY_DEVICE_AUTO) initial_device = poly_ctx_get_preferred_device(spec->ctx);
  if (initial_device == POLY_DEVICE_AUTO) initial_device = poly_device_default();
  if (inst->has_physical_capture) {
    for (int i = 0; i < spec->n_bufs; i++)
      if (!physical_buffers[i]) goto fail;
    for (int i = 0; i < spec->n_entrypoints; i++)
      if (!physical_sinks[i]) goto fail;
  }

  /* Copy buffers with alias data sharing */
  inst->n_bufs = spec->n_bufs;
  inst->bufs = calloc(spec->n_bufs, sizeof(NamedBuf));
  if (spec->n_bufs && !inst->bufs) {
    inst->n_bufs = 0;
    goto fail;
  }
  int n_params = 0;
  for (int i = 0; i < spec->n_bufs; i++) {
    PolyUOp *logical_value = spec->bufs[i].buffer;
    int64_t numel = compute_numel(spec->bufs[i].shape, spec->bufs[i].ndim);
    PolyDType value_dtype = logical_value ? logical_value->dtype : POLY_VOID;
    /* Model keeps the exact logical initializer but allocates persistent
     * storage at Tinygrad's UOp.empty_like strong_dtype boundary. */
    PolyDType storage_dtype = poly_dtype_strong(value_dtype);
    if (!logical_value || !poly_ctx_owns_ptr(spec->ctx, logical_value) || numel < 0 ||
        poly_dtype_eq(value_dtype, POLY_VOID))
      goto fail;
    PolyShape actual_shape = poly_uop_max_shape_cached(spec->ctx, logical_value);
    int64_t actual_numel = poly_shape_numel_checked(actual_shape.dims, actual_shape.ndim);
    if (actual_numel < 0 || actual_numel != numel) goto fail;
    const PolyUOp *value_identity = model_storage_identity(spec->ctx, logical_value);
    PolyUOp *resource_key = value_identity ? (PolyUOp *)value_identity : logical_value;
    const bool snapshot_state =
        author_bindings && (author_bindings[i].flags & POLY_BIND_F_SNAPSHOT);

    if (model_role_is_state(spec->bufs[i].role)) {
      for (int j = 0; j < i; j++) {
        if (!model_role_is_state(inst->bufs[j].role) ||
            logical_value == inst->bufs[j].logical_value)
          continue;
        const PolyUOp *prior_identity = poly_uop_get_buffer_identity(inst->bufs[j].logical_value);
        if (value_identity && prior_identity == value_identity) continue;
        if (model_value_is_movement_view_of(logical_value, inst->bufs[j].logical_value) ||
            model_value_is_movement_view_of(inst->bufs[j].logical_value, logical_value))
          goto fail;
      }
    }

    int alias = -1;
    for (int j = 0; j < i; j++) {
      const PolyUOp *prior_identity =
          model_storage_identity(spec->ctx, inst->bufs[j].logical_value);
      PolyUOp *prior_key = prior_identity ? (PolyUOp *)prior_identity : inst->bufs[j].logical_value;
      if (prior_key == resource_key) {
        alias = j;
        break;
      }
    }
    if (alias >= 0) {
      const bool current_abi = model_role_is_abi_input(spec->bufs[i].role);
      const bool prior_abi = model_role_is_abi_input(inst->bufs[alias].role);
      const bool current_state = model_role_is_state(spec->bufs[i].role);
      const bool prior_state = model_role_is_state(inst->bufs[alias].role);
      if ((current_abi && (prior_abi || prior_state)) || (prior_abi && current_state)) goto fail;
    }
    if (alias >= 0 && (inst->bufs[alias].numel != numel ||
                       !poly_dtype_eq(inst->bufs[alias].logical_value->dtype, value_dtype)))
      goto fail;
    if (alias >= 0 && author_bindings &&
        ((author_bindings[i].flags ^ author_bindings[alias].flags) & POLY_BIND_F_SNAPSHOT))
      goto fail;
    inst->bufs[i].name = strdup(spec->bufs[i].name);
    if (!inst->bufs[i].name) goto fail;
    inst->bufs[i].role = spec->bufs[i].role;
    /* These policies belong to the live Model, not the portable IR table.
     * SNAPSHOT is construction-only; trainability has its own serialized bit. */
    if (author_bindings)
      inst->bufs[i].flags = author_bindings[i].flags & (POLY_BIND_F_NO_SAVE | POLY_BIND_F_OPTIM);
    if (spec->bufs[i].transient_zero) {
      if (spec->bufs[i].role != POLY_ROLE_AUX || !value_identity || spec->bufs[i].trainable)
        goto fail;
      inst->bufs[i].flags |= POLY_BIND_F_TRANSIENT_ZERO;
    }
    if (alias >= 0 &&
        ((inst->bufs[alias].flags ^ inst->bufs[i].flags) & POLY_BIND_F_TRANSIENT_ZERO))
      goto fail;
    inst->bufs[i].trainable = spec->bufs[i].trainable_set ? spec->bufs[i].trainable
                                                          : (spec->bufs[i].role == POLY_ROLE_PARAM);
    inst->bufs[i].logical_value = logical_value;
    /* Frontend capture requests independent state even for an existing
     * portable BUFFER. Explicit borrowed bindings and physical captures retain
     * their storage contract. Alias names share one snapshot inside the Model. */
    inst->bufs[i].logical_buffer =
        alias >= 0 ? inst->bufs[alias].logical_buffer
                   : (model_is_portable_buffer(value_identity) && !snapshot_state
                          ? (PolyUOp *)value_identity
                          : poly_uop_new_logical_buffer(spec->ctx, storage_dtype, numel));
    if (!inst->bufs[i].logical_buffer) goto fail;
    inst->bufs[i].capture_buffer =
        inst->has_physical_capture
            ? physical_buffers[i]
            : (alias >= 0 ? inst->bufs[alias].capture_buffer : inst->bufs[i].logical_buffer);
    /* Portable identities describe placement substitutions, not a second copy
     * of state. Allocate initial bytes on the eventual physical binding; the
     * caller still places the logical entrypoints before exposing this Model.
     * Bound captures keep their exact original storage and graphs. */
    inst->bufs[i].buffer =
        inst->has_physical_capture
            ? inst->bufs[i].capture_buffer
            : model_binding_on_device(spec->ctx, inst->bufs[i].logical_buffer, initial_device);
    if (!inst->bufs[i].buffer) goto fail;
    inst->bufs[i].ndim = spec->bufs[i].ndim;
    memcpy(inst->bufs[i].shape, spec->bufs[i].shape, spec->bufs[i].ndim * sizeof(int64_t));
    inst->bufs[i].numel = numel;
    memcpy(inst->bufs[i].current_shape, inst->bufs[i].shape, sizeof(inst->bufs[i].shape));
    for (int d = 0; d < inst->bufs[i].ndim; d++) {
      PolyUOp *dim = model_signature_dim(spec->ctx, &inst->bufs[i], d);
      if (!dim) goto fail;
      if (dim->op == POLY_OP_CONST) continue;
      if (model_role_is_state(inst->bufs[i].role) ||
          (model_role_is_abi_input(inst->bufs[i].role) && !poly_uop_unbind_var(dim))) {
        fprintf(
            stderr, "poly_model: '%s' requires fixed state and directly bound input dimensions\n",
            inst->bufs[i].name
        );
        goto fail;
      }
      inst->bufs[i].dynamic_axis = inst->bufs[i].dynamic ? -1 : d;
      inst->bufs[i].dynamic = true;
    }

    if (spec->bufs[i].role == POLY_ROLE_PARAM) {
      n_params++;
    }
  }

  /* A computed named state value is an initializer, not a per-call program
   * effect. Binding it to persistent storage must not erase a dependency on
   * an ABI input or target, even when checkpoint bytes are supplied. */
  for (int i = 0; i < inst->n_bufs; i++) {
    NamedBuf *state = &inst->bufs[i];
    if (!model_role_is_state(state->role) || poly_uop_get_buffer_identity(state->logical_value))
      continue;
    for (int j = 0; j < inst->n_bufs; j++) {
      NamedBuf *abi = &inst->bufs[j];
      if (!model_role_is_abi_input(abi->role)) continue;
      if ((abi->logical_value &&
           poly_uop_reachable(spec->ctx, state->logical_value, abi->logical_value)) ||
          (abi->logical_buffer &&
           poly_uop_reachable(spec->ctx, state->logical_value, abi->logical_buffer)))
        goto fail;
    }
  }

  /* Keep one ABI row per named PARAM, but match tinygrad Optimizer.__init__'s
   * dedup(params) at the optimizer boundary: aliases sharing one Model
   * storage identity receive one update and one optimizer-state family. */
  inst->n_params = n_params;
  inst->param_indices = n_params ? malloc((size_t)n_params * sizeof(int)) : NULL;
  if (n_params && !inst->param_indices) goto fail;
  int pi = 0;
  for (int i = 0; i < spec->n_bufs; i++) {
    if (spec->bufs[i].role != POLY_ROLE_PARAM) continue;
    inst->param_indices[pi++] = i;
  }
  if (build_trainable_param_indices(
          inst, &inst->trainable_param_indices, &inst->n_trainable_params
      ) != 0)
    goto fail;

  /* Copy entrypoints */
  inst->n_entrypoints = spec->n_entrypoints;
  inst->entrypoints = calloc(spec->n_entrypoints, sizeof(*inst->entrypoints));
  if (spec->n_entrypoints && !inst->entrypoints) {
    inst->n_entrypoints = 0;
    goto fail;
  }
  inst->entry_executables = calloc(spec->n_entrypoints, sizeof(*inst->entry_executables));
  if (!inst->entry_executables && spec->n_entrypoints > 0) goto fail;
  for (int i = 0; i < spec->n_entrypoints; i++) {
    inst->entrypoints[i].name = strdup(spec->entrypoints[i].name);
    if (!inst->entrypoints[i].name) goto fail;
    inst->entrypoints[i].logical_sink = spec->entrypoints[i].sink;
    inst->entrypoints[i].capture_sink =
        inst->has_physical_capture ? physical_sinks[i] : spec->entrypoints[i].sink;
    inst->entrypoints[i].sink = inst->entrypoints[i].capture_sink;
    inst->entrypoints[i].inputs =
        dup_string_array(spec->entrypoints[i].inputs, spec->entrypoints[i].n_inputs);
    if (spec->entrypoints[i].n_inputs && !inst->entrypoints[i].inputs) goto fail;
    inst->entrypoints[i].n_inputs = spec->entrypoints[i].n_inputs;
    inst->entrypoints[i].outputs =
        dup_string_array(spec->entrypoints[i].outputs, spec->entrypoints[i].n_outputs);
    if (spec->entrypoints[i].n_outputs && !inst->entrypoints[i].outputs) goto fail;
    inst->entrypoints[i].n_outputs = spec->entrypoints[i].n_outputs;
    inst->entrypoints[i].objective = dup_cstr(spec->entrypoints[i].objective);
    if (spec->entrypoints[i].objective && !inst->entrypoints[i].objective) goto fail;
    inst->entrypoints[i].flags = spec->entrypoints[i].flags;
  }

  /* Portable PGIR v10 retains the same exact logical module boundaries used
   * by live Model construction. Device assignments remain external policy
   * and are deliberately not restored here. */
  inst->n_modules = spec->n_modules;
  inst->modules =
      spec->n_modules > 0 ? calloc((size_t)spec->n_modules, sizeof(*inst->modules)) : NULL;
  if (spec->n_modules > 0 && !inst->modules) goto fail;
  for (int i = 0; i < spec->n_modules; i++) {
    inst->modules[i].name = dup_cstr(spec->modules[i].name);
    inst->modules[i].n_inputs = spec->modules[i].n_inputs;
    inst->modules[i].logical_output = spec->modules[i].output;
    inst->modules[i].logical_inputs =
        spec->modules[i].n_inputs > 0 ? calloc((size_t)spec->modules[i].n_inputs, sizeof(PolyUOp *))
                                      : NULL;
    if (!inst->modules[i].name ||
        (spec->modules[i].n_inputs > 0 && !inst->modules[i].logical_inputs))
      goto fail;
    if (spec->modules[i].n_inputs > 0)
      memcpy(
          inst->modules[i].logical_inputs, spec->modules[i].inputs,
          (size_t)spec->modules[i].n_inputs * sizeof(PolyUOp *)
      );
  }
  if (spec->n_modules > 0 && !runtime_modules_valid(inst, inst->modules, inst->n_modules))
    goto fail;
  for (int i = 0; i < spec->n_controls; i++) {
    PolyIrControl *c = &spec->controls[i];
    if (poly_model_control_impl(inst, c->entrypoint, c->name, c->variable) != POLY_STATUS_OK)
      goto fail;
  }
  if (model_classify_effects(inst) != 0) goto fail;

  for (int i = 0; i < spec->n_requirements; i++)
    if (model_add_requirement(inst, &spec->requirements[i]) != 0) goto fail;

  /* Default optimizer: none */
  inst->training.optim.kind = POLY_OPTIM_NONE;

  if (model_refresh_residency_roots(inst) != 0) goto fail;
  /* Allocation may collect the previous binding, even before the parser
   * releases its logical roots. Own all physical bindings first. Aliases
   * find the same initialized allocation through model_allocate_binding. */
  for (int i = 0; i < inst->n_bufs; i++) {
    NamedBuf *b = &inst->bufs[i];
    size_t nbytes;
    if (!named_buf_nbytes_checked(b, &nbytes)) goto fail;
    if (model_allocate_binding(ctx, b->buffer, nbytes, true) != 0) {
      poly_model_set_error(
          inst, POLY_STATUS_ERROR, __func__, "failed to allocate '%s' (%zu bytes)", b->name, nbytes
      );
      goto fail;
    }
  }
  /* Publish Model ownership before dropping the parser's temporary roots. */
  if (free_spec) poly_ir_spec_free(spec);
  poly_error_finish_attempt(ctx, &scope, false);
  return inst;

fail:
  poly_error_import(ctx, &inst->last_error);
  poly_error_set(
      ctx, "MODEL_LOAD_FAILED", "model.construct",
      "failed to construct Model from graph and named state"
  );
  if (diagnostic && diagnostic->severity != 2) *diagnostic = scope.diagnostic;
  poly_error_finish_attempt(ctx, &scope, scope.previous != NULL);
  if (free_spec) poly_ir_spec_free(spec);
  poly_model_free(inst);
  return NULL;
}

static void model_free_safetensor_views(PolySafetensorViewEx *views, int n_views) {
  if (views)
    for (int i = 0; i < n_views; i++)
      free(views[i].name);
  free(views);
}

static bool model_checkpoint_row_matches(
    const NamedBuf *binding,
    const PolySafetensorViewEx *view
) {
  if (!binding || !view || !binding->buffer || view->ndim != binding->ndim ||
      view->numel != binding->numel)
    return false;
  PolySafetensorDType expected;
  size_t nbytes = 0;
  if (!poly_safetensor_from_dtype(binding->buffer->dtype, &expected) || expected != view->dtype ||
      !named_buf_nbytes_checked(binding, &nbytes) || poly_safetensor_dtype_size(view->dtype) <= 0 ||
      (uint64_t)view->numel > SIZE_MAX / (size_t)poly_safetensor_dtype_size(view->dtype) ||
      nbytes != (size_t)view->numel * (size_t)poly_safetensor_dtype_size(view->dtype))
    return false;
  for (int d = 0; d < binding->ndim; d++)
    if (view->shape[d] != binding->shape[d]) return false;
  return true;
}

static bool model_checkpoint_binding_required(const NamedBuf *binding, bool complete_state) {
  if (!binding) return false;
  if (complete_state) return should_export_weight_buf_flags(binding, POLY_EXPORT_WEIGHTS_DEFAULT);
  /* Older artifacts may omit storage-backed AUX state. Keep that load contract
   * separate from explicit replacement of an existing Model's checkpoint. */
  if (binding->role == POLY_ROLE_PARAM) return true;
  return binding->role == POLY_ROLE_AUX && !poly_uop_get_buffer_identity(binding->logical_value);
}

static int model_validate_checkpoint_views(
    PolyModel *inst,
    const PolySafetensorViewEx *views,
    int n_views,
    bool complete_state
) {
  if (!inst || n_views < 0 || (n_views > 0 && !views)) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "invalid checkpoint entries");
    return -1;
  }
  for (int i = 0; i < n_views; i++) {
    if (!views[i].name) {
      poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "checkpoint tensor has no name");
      return -1;
    }
    for (int j = 0; j < i; j++)
      if (strcmp(views[i].name, views[j].name) == 0) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "duplicate checkpoint tensor '%s'", views[i].name
        );
        return -1;
      }
    int bi = find_buf_by_name(inst, views[i].name);
    if (bi < 0) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "unknown checkpoint tensor '%s'", views[i].name
      );
      return -1;
    }
    if (inst->bufs[bi].flags & POLY_BIND_F_TRANSIENT_ZERO) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "checkpoint tensor '%s' is transient", views[i].name
      );
      return -1;
    }
    if (!model_checkpoint_row_matches(&inst->bufs[bi], &views[i])) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          "checkpoint tensor '%s' has incompatible dtype or shape", views[i].name
      );
      return -1;
    }
  }
  for (int i = 0; i < inst->n_bufs; i++) {
    const NamedBuf *binding = &inst->bufs[i];
    if (!model_checkpoint_binding_required(binding, complete_state)) continue;
    bool found = false;
    for (int j = 0; j < n_views; j++)
      if (strcmp(binding->name, views[j].name) == 0) {
        found = true;
        break;
      }
    if (!found) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "checkpoint is missing required tensor '%s'",
          binding->name
      );
      return -1;
    }
  }
  return 0;
}

static int model_validate_checkpoint(
    PolyModel *inst,
    const uint8_t *weights_data,
    int weights_len,
    bool complete_state
) {
  if (!weights_data || weights_len <= 0) return -1;
  int n_views = 0;
  PolySafetensorViewEx *views =
      poly_safetensors_decode_ex(weights_data, weights_len, &n_views, NULL);
  if (!views) return -1;
  int rc = model_validate_checkpoint_views(inst, views, n_views, complete_state);
  model_free_safetensor_views(views, n_views);
  return rc;
}

static bool model_is_computed_state(const NamedBuf *binding) {
  return binding && (binding->role == POLY_ROLE_PARAM || binding->role == POLY_ROLE_AUX) &&
         !poly_uop_get_buffer_identity(binding->logical_value);
}

static int model_import_weights(PolyModel *inst, const uint8_t *data, int len, bool complete_state);

static bool model_closed_initializer_op(PolyOps op) {
  return op == POLY_OP_CONST || op == POLY_OP_STACK || op == POLY_OP_CONTIGUOUS ||
         op == POLY_OP_DETACH || op == POLY_OP_REDUCE ||
         poly_opset_has(POLY_GROUP_ELEMENTWISE, op) || poly_opset_has(POLY_GROUP_MOVEMENT, op);
}

static bool model_closed_initializer_graph(PolyCtx *ctx, PolyUOp *root) {
  if (!ctx || !root) return false;
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_user_alloc(ctx, root, &n_topo, NULL, NULL, false);
  if (!topo || n_topo <= 0) {
    poly_uop_toposort_free(topo);
    return false;
  }
  bool valid = true;
  for (int i = 0; i < n_topo; i++)
    if (!topo[i] || !model_closed_initializer_op(topo[i]->op)) {
      valid = false;
      break;
    }
  poly_uop_toposort_free(topo);
  return valid;
}

void model_set_serialization_error(PolyModel *inst, const char *message) {
  if (!inst || inst->last_error.severity == 2) return;
  PolyErrorScope scope;
  poly_error_begin(inst->ctx, &scope, "poly_model_save_bundle_ex");
  poly_error_set(inst->ctx, "MODEL_EXPORT_FAILED", "model.export.bundle", message);
  poly_error_end(inst->ctx, &scope, -1);
  inst->last_error = scope.diagnostic;
}

static int model_validate_bundle_export_impl(PolyModel *inst, uint32_t weight_flags) {
  if (require_stage(inst, POLY_MODEL_BUILT, __func__) != POLY_STATUS_OK) return -1;
  bool has_weights = false;
  for (int i = 0; i < inst->n_bufs; i++)
    has_weights |= should_export_weight_buf_flags(&inst->bufs[i], weight_flags);
  for (int i = 0; i < inst->n_bufs; i++) {
    const NamedBuf *b = &inst->bufs[i];
    /* Match model_import_ir: a supplied checkpoint must include every PARAM
     * and computed AUX. Without one, only closed computed initializers can
     * be recreated. Local export flags are deliberately not PGIR semantics. */
    bool missing = has_weights ? model_checkpoint_binding_required(b, false) &&
                                     !should_export_weight_buf_flags(b, weight_flags)
                               : model_is_computed_state(b) &&
                                     !model_closed_initializer_graph(inst->ctx, b->logical_value);
    if (missing) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          "bundle selection omits required state '%s'; export weights separately for partial state",
          b->name
      );
      return -1;
    }
  }
  return 0;
}

/* Fresh import may evaluate a named value exactly once only when the existing
 * aggregate placer proves the entire graph is pure and storage-free.  BUFFER,
 * COPY, STORE/AFTER, CALL/FUNCTION, UNSHARD and lowered graphs are rejected by
 * poly_place_roots; this deliberately excludes RNG and external state. */
static int model_initialize_closed_computed_state(PolyModel *inst, PolyDevice device) {
  if (!inst || !inst->ctx) return -1;
  size_t cap = (size_t)(unsigned)inst->n_bufs;
  PolyUOp **roots = calloc(cap, sizeof(*roots));
  PolyUOp **placed = calloc(cap, sizeof(*placed));
  PolyUOp **realized = calloc(cap, sizeof(*realized));
  int *binding_indices = calloc(cap, sizeof(*binding_indices));
  int n_init = 0;
  int rc = -1;
  if (cap > 0 && (!roots || !placed || !realized || !binding_indices)) goto cleanup;

  for (int i = 0; i < inst->n_bufs; i++) {
    NamedBuf *binding = &inst->bufs[i];
    if (!model_is_computed_state(binding)) continue;
    bool duplicate = false;
    for (int j = 0; j < n_init; j++)
      if (inst->bufs[binding_indices[j]].logical_buffer == binding->logical_buffer) {
        duplicate = true;
        break;
      }
    if (duplicate) continue;

    if (!model_closed_initializer_graph(inst->ctx, binding->logical_value)) goto cleanup;
    PolyShape actual = poly_uop_max_shape_cached(inst->ctx, binding->logical_value);
    PolyShape declared = {(int64_t *)binding->shape, binding->ndim};
    if (!poly_shape_eq(actual, declared) ||
        !poly_dtype_eq(
            poly_dtype_strong(binding->logical_value->dtype), binding->logical_buffer->dtype
        ))
      goto cleanup;
    roots[n_init] = binding->logical_value;
    binding_indices[n_init++] = i;
  }
  if (n_init == 0) {
    rc = 0;
    goto cleanup;
  }

  /* No binding substitutions are supplied here on purpose: any reachable
   * storage makes the initializer incomplete and poly_place_roots rejects the
   * entire aggregate before execution. */
  if (poly_place_roots(inst->ctx, roots, n_init, NULL, NULL, 0, placed) != 0) goto cleanup;

  /* Pinned UOp.empty_like + STORE: virtual values do not request storage.
   * Like build snapshots, import explicitly materializes persistent state;
   * retain every temporary destination across execution/collection. */
  int n_stores = 0;
  for (int i = 0; i < n_init; i++) {
    NamedBuf *binding = &inst->bufs[binding_indices[i]];
    if (named_buf_nbytes(binding) == 0) continue;
    int64_t flat[] = {poly_shape_numel_checked(binding->shape, binding->ndim)};
    PolyUOp *device_uop = poly_device_uop(inst->ctx, device);
    PolyUOp *buffer = device_uop
                          ? poly_uop_new_buffer(
                                inst->ctx, device_uop, flat[0], binding->logical_buffer->dtype,
                                poly_ctx_next_unique_id(inst->ctx)
                            )
                          : NULL;
    if (!buffer || poly_uop_retain(inst->ctx, buffer) != 0) goto cleanup;
    realized[i] = buffer;
    PolyUOp *value = poly_uop_reshape(inst->ctx, placed[i], flat, 1);
    PolyUOp *store = value ? poly_uop_store_val(inst->ctx, buffer, value) : NULL;
    if (!store) goto cleanup;
    roots[n_stores++] = store;
  }
  if (n_stores > 0) {
    PolyUOp *sink = poly_uop_sink_n(inst->ctx, roots, n_stores);
    if (!sink || poly_realize_sink(inst->ctx, sink) != 0) goto cleanup;
  }

  for (int i = 0; i < n_init; i++) {
    NamedBuf *binding = &inst->bufs[binding_indices[i]];
    size_t nbytes = named_buf_nbytes(binding);
    if (model_copy_binding(inst->ctx, binding->buffer, realized[i], nbytes) != 0) goto cleanup;
  }
  rc = 0;

cleanup:
  if (realized)
    for (int i = 0; i < n_init; i++)
      if (realized[i]) {
        poly_uop_release(inst->ctx, realized[i]);
        poly_buffer_remove(inst->ctx, realized[i]);
      }
  free(binding_indices);
  free(realized);
  free(placed);
  free(roots);
  return rc;
}

/* Snapshot before freeing an imported Model: its context may be owned by it.
 * A driver/compiler cause recorded in the scope takes precedence over the
 * construction fallback and survives all cleanup. */
static PolyModel *model_import_fail(
    PolyModel *inst,
    PolyErrorScope *scope,
    PolyDiagnostic *diagnostic,
    const char *phase,
    const char *message
) {
  poly_error_import(inst->ctx, &inst->last_error);
  poly_error_set(inst->ctx, "MODEL_LOAD_FAILED", phase, message);
  poly_error_end(inst->ctx, scope, -1);
  if (diagnostic && diagnostic->severity != 2) *diagnostic = scope->diagnostic;
  poly_model_free(inst);
  return NULL;
}

static PolyModel *model_import_ir(
    PolyCtx *ctx,
    const uint8_t *ir_data,
    int ir_len,
    const uint8_t *weights_data,
    int weights_len,
    PolyDevice device,
    PolyDiagnostic *diagnostic
) {
  if (diagnostic) diagnostic->severity = 0;
  /* Import IR */
  if (weights_len < 0 || (weights_len > 0 && !weights_data)) {
    poly_diagnostic_setf(
        diagnostic, "poly_model_from_ir", "INVALID_ARGUMENT", "model.import.ir",
        "invalid checkpoint byte range"
    );
    return NULL;
  }
  PolyIrSpec spec;
  if ((ctx ? poly_ir_import_into(ctx, ir_data, ir_len, &spec)
           : poly_ir_import(ir_data, ir_len, &spec)) != 0) {
    poly_diagnostic_setf(
        diagnostic, "poly_model_from_ir", "MODEL_LOAD_FAILED", "model.import.ir",
        "invalid or unallocatable portable IR"
    );
    return NULL;
  }

  PolyModel *inst = model_from_spec(&spec, NULL, NULL, device, ctx == NULL, true, NULL, diagnostic);
  if (!inst) return NULL;
  PolyErrorScope scope;
  poly_error_begin(inst->ctx, &scope, "poly_model_from_ir");
  if (device == POLY_DEVICE_AUTO) device = poly_ctx_get_preferred_device(inst->ctx);

  if (weights_data && weights_len > 0) {
    /* Checkpoint import remains strict for computed state. A supplied partial
     * archive never silently falls back to initializers for missing names. */
    if (model_validate_checkpoint(inst, weights_data, weights_len, false) != 0) {
      return model_import_fail(
          inst, &scope, diagnostic, "model.import.weights",
          "checkpoint does not match required named state"
      );
    }
  } else if (model_initialize_closed_computed_state(inst, device) != 0) {
    return model_import_fail(
        inst, &scope, diagnostic, "model.import.initialize",
        "computed named state is not a closed initializer"
    );
  }

  /* Cross the explicit named-value binding and placement boundary before
   * exposing a runnable Model; default Tensor realization remains
   * placement-free. */
  if (model_place_uniform_device(inst, poly_device_uop(inst->ctx, device), false) != 0) {
    return model_import_fail(
        inst, &scope, diagnostic, "model.import.place", "default placement failed"
    );
  }

  /* Import weights if provided */
  if (weights_data && weights_len > 0) {
    if (model_import_weights(inst, weights_data, weights_len, false) != 0) {
      return model_import_fail(
          inst, &scope, diagnostic, "model.import.weights", "weight import failed"
      );
    }
  }

  poly_error_end(inst->ctx, &scope, 0);
  return inst;
}

PolyModel *poly_model_from_ir(
    const uint8_t *ir_data,
    int ir_len,
    const uint8_t *weights_data,
    int weights_len,
    PolyDiagnostic *diagnostic
) {
  return model_import_ir(
      NULL, ir_data, ir_len, weights_data, weights_len, POLY_DEVICE_AUTO, diagnostic
  );
}

PolyModel *poly_model_from_ir_into(
    PolyCtx *ctx,
    const uint8_t *ir_data,
    int ir_len,
    const uint8_t *weights_data,
    int weights_len,
    PolyDevice device,
    PolyDiagnostic *diagnostic
) {
  if (!ctx) {
    if (diagnostic) diagnostic->severity = 0;
    poly_diagnostic_setf(
        diagnostic, __func__, "INVALID_ARGUMENT", "model.import.ir", "context is required"
    );
    return NULL;
  }
  /* The caller can omit the output record and still query its own context.
   * Keep the first cause across parser, construction and weight failures. */
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, __func__);
  PolyDiagnostic cause;
  PolyModel *inst = model_import_ir(
      ctx, ir_data, ir_len, weights_data, weights_len, device, diagnostic ? diagnostic : &cause
  );
  if (!inst) poly_error_import(ctx, diagnostic ? diagnostic : &cause);
  poly_error_end(ctx, &scope, inst ? 0 : -1);
  return inst;
}

static void cached_executable_clear(PolyLinearEntry *executable);

static void vag_free(VagState *vag, int n_params) {
  if (!vag) return;
  cached_executable_clear(&vag->executable);
  if (vag->grad_datas) {
    for (int i = 0; i < n_params; i++)
      free(vag->grad_datas[i]);
    free(vag->grad_datas);
  }
  free(vag->grad_out_bufs);
  free(vag->grad_uops);
  free(vag);
}

static void cached_executable_clear(PolyLinearEntry *executable) {
  if (!executable) return;
  free(executable->var_bindings);
  memset(executable, 0, sizeof(*executable));
}

static void train_plan_clear(TrainState *ts) {
  if (!ts) return;
  cached_executable_clear(&ts->executable);
}

static void entry_executables_clear(PolyModel *inst) {
  if (!inst || !inst->entry_executables) return;
  for (int i = 0; i < inst->n_entrypoints; i++)
    cached_executable_clear(&inst->entry_executables[i]);
}

static void train_free(TrainState *ts, int n_params) {
  if (!ts) return;
  train_plan_clear(ts);
  free(ts->m_bufs);
  free(ts->v_bufs);
  free(ts);
}

static void runtime_modules_free(RuntimeModule *modules, int n_modules) {
  if (!modules) return;
  for (int i = 0; i < n_modules; i++) {
    free(modules[i].name);
    free(modules[i].logical_inputs);
  }
  free(modules);
}

void poly_model_free(PolyModel *inst) {
  if (!inst) return;
  for (int i = 0; i < inst->n_requirements; i++) {
    poly_model_free(inst->predicates[i]);
    free((void *)inst->requirements[i].entrypoint);
    free((void *)inst->requirements[i].message);
    free((void *)inst->requirements[i].ir);
  }
  free(inst->predicates);
  free(inst->requirements);
  free(inst->metadata);

  for (int i = 0; i < inst->n_residency_roots; i++)
    poly_uop_release(inst->ctx, inst->residency_roots[i]);
  free(inst->residency_roots);
  inst->residency_roots = NULL;
  inst->n_residency_roots = 0;

  build_state_free(inst->build);
  inst->build = NULL;
  model_controls_free(inst);

  /* Free named buffers */
  for (int i = 0; i < inst->n_bufs; i++) {
    free(inst->bufs[i].name);
  }
  free(inst->bufs);
  free(inst->param_indices);
  free(inst->trainable_param_indices);

  /* Free entrypoints */
  if (inst->entry_executables) {
    entry_executables_clear(inst);
    free(inst->entry_executables);
  }
  for (int i = 0; i < inst->n_entrypoints; i++) {
    free(inst->entrypoints[i].name);
    for (int j = 0; j < inst->entrypoints[i].n_inputs; j++)
      free(inst->entrypoints[i].inputs[j]);
    free(inst->entrypoints[i].inputs);
    for (int j = 0; j < inst->entrypoints[i].n_outputs; j++)
      free(inst->entrypoints[i].outputs[j]);
    free(inst->entrypoints[i].outputs);
    free(inst->entrypoints[i].objective);
  }
  free(inst->entrypoints);

  runtime_modules_free(inst->modules, inst->n_modules);
  inst->modules = NULL;
  inst->n_modules = 0;

  /* Free execution caches.
   * Order: exec cache first (holds pointers into prepared steps),
   * then context (arena-frees all UOps). */

  /* Free value-and-grad state */
  vag_free(inst->training.vag, inst->n_params);

  /* Free training state */
  train_free(inst->training.train, inst->n_params);

  free(inst->training.optim.group_values);

  /* Free context (arena-frees all UOps) -- only if we own it */
  if (inst->owns_ctx && inst->ctx) poly_ctx_destroy(inst->ctx);

  free(inst);
}

/* Param Enumeration */

int poly_model_param_count(const PolyModel *inst) {
  return inst ? inst->n_params : 0;
}

const char *poly_model_param_name(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_params) return NULL;
  return inst->bufs[inst->param_indices[i]].name;
}

int poly_model_param_shape(const PolyModel *inst, int i, int64_t *shape_out, int max_dims) {
  if (!inst || i < 0 || i >= inst->n_params) return 0;
  NamedBuf *b = &inst->bufs[inst->param_indices[i]];
  int n = b->ndim < max_dims ? b->ndim : max_dims;
  memcpy(shape_out, b->shape, n * sizeof(int64_t));
  return b->ndim;
}

/* Only explicit raw-pointer access requests a persistent host shadow.
 * Callers must reacquire borrowed pointers after execution or placement. */
static void *model_host_data(PolyModel *inst, int bi) {
  if (!inst || bi < 0 || bi >= inst->n_bufs) return NULL;
  PolyBuffer *host = NULL;
  if (poly_buffer_ensure_host_current(inst->ctx, inst->bufs[bi].buffer, &host) != 0 || !host ||
      !host->ptr)
    return NULL;
  if (poly_buffer_mark_host_written(inst->ctx, inst->bufs[bi].buffer) != 0) return NULL;
  return host->ptr;
}

#ifdef POLY_TESTING
static bool test_named_logical_failure = false;
void poly_test_model_fail_named_logical(void) {
  test_named_logical_failure = true;
}
#endif

static int append_runtime_named_buffer(
    PolyModel *inst,
    const char *name,
    uint8_t role,
    uint32_t flags,
    PolyUOp *buffer,
    const int64_t *shape,
    int ndim,
    bool trainable,
    bool zero,
    int *out_index
) {
  if (out_index) *out_index = -1;
  if (!inst || !name || !buffer || ndim < 0 || ndim > POLY_IR_MAX_DIMS || (ndim > 0 && !shape))
    return -1;
  if (!valid_binding_name(name) || find_buf_by_name(inst, name) >= 0) return -1;

  int64_t numel = poly_shape_numel_checked(shape, ndim);
  if (numel < 0) return -1;
  if (buffer->op != POLY_OP_BUFFER || buffer->arg.kind != POLY_ARG_PARAM || !buffer->arg.param)
    return -1;

  NamedBuf *next = realloc(inst->bufs, (size_t)(inst->n_bufs + 1) * sizeof(NamedBuf));
  if (!next) return -1;
  inst->bufs = next;

  NamedBuf nb = {0};
  nb.name = strdup(name);
  if (!nb.name) return -1;
  nb.role = role;
  nb.flags = flags;
  PolyUOp *logical = poly_uop_new_logical_buffer_with_slot(
      inst->ctx, buffer->dtype, numel, buffer->arg.param->slot
  );
#ifdef POLY_TESTING
  if (test_named_logical_failure) {
    test_named_logical_failure = false;
    logical = NULL;
  }
#endif
  if (!logical) {
    free(nb.name);
    return -1;
  }
  nb.buffer = buffer;
  nb.logical_value = logical;
  nb.logical_buffer = logical;
  nb.capture_buffer = buffer;
  nb.ndim = ndim;
  if (ndim > 0) memcpy(nb.shape, shape, (size_t)ndim * sizeof(int64_t));
  nb.numel = numel;
  nb.trainable = trainable;

  size_t nbytes = named_buf_nbytes(&nb);
  /* The training candidate is private until all optimizer state has been
   * built. Keep previous slots live across the next slot's allocation. */
  if (poly_uop_retain(inst->ctx, buffer) != 0) {
    free(nb.name);
    return -1;
  }
  if (model_allocate_binding(inst->ctx, buffer, nbytes, zero) != 0) {
    poly_buffer_remove(inst->ctx, buffer);
    poly_uop_release(inst->ctx, buffer);
    free(nb.name);
    return -1;
  }

  int idx = inst->n_bufs++;
  inst->bufs[idx] = nb;
  if (out_index) *out_index = idx;
  return 0;
}

static char *optimizer_param_state_name(
    const char *optimizer,
    const char *kind,
    const char *param_name
) {
  if (!optimizer || !kind || !param_name) return NULL;
  const char *prefix = "optim.";
  size_t lp = strlen(prefix), lo = strlen(optimizer), lk = strlen(kind), ln = strlen(param_name);
  char *out = malloc(lp + lo + 1 + lk + 1 + ln + 1);
  if (!out) return NULL;
  memcpy(out, prefix, lp);
  memcpy(out + lp, optimizer, lo);
  out[lp + lo] = '.';
  memcpy(out + lp + lo + 1, kind, lk);
  out[lp + lo + 1 + lk] = '.';
  memcpy(out + lp + lo + 1 + lk + 1, param_name, ln + 1);
  return out;
}

static int ensure_optimizer_state_buffer(
    PolyModel *inst,
    const char *name,
    const int64_t *shape,
    int ndim,
    bool init_scalar,
    float scalar_value,
    PolyUOp *like,
    PolyUOp **out
) {
  if (out) *out = NULL;
  if (!inst || !name || !shape || ndim <= 0 || ndim > POLY_IR_MAX_DIMS) return -1;
  int64_t numel = poly_shape_numel_checked(shape, ndim);
  if (numel <= 0) return -1;

  int bi = find_buf_by_name(inst, name);
  if (bi >= 0) {
    NamedBuf *b = &inst->bufs[bi];
    if (!b->buffer || b->role != POLY_ROLE_AUX || !poly_dtype_eq(b->buffer->dtype, POLY_FLOAT32) ||
        b->numel != numel)
      return -1;
    b->flags |= POLY_BIND_F_OPTIM;
    if (out) *out = b->buffer;
    return 0;
  }

  PolyUOp *buf = model_new_buffer(inst->ctx, POLY_FLOAT32, numel, like);
  if (!buf) return -1;
  if (append_runtime_named_buffer(
          inst, name, POLY_ROLE_AUX, POLY_BIND_F_OPTIM, buf, shape, ndim, false, true, &bi
      ) != 0)
    return -1;
  if (init_scalar) {
    if (numel != 1 || poly_buffer_write_in_scope(inst->ctx, buf, &scalar_value, sizeof(float)) != 0)
      return -1;
  }
  if (out) *out = buf;
  return 0;
}

static void discard_appended_named_buffers(PolyCtx *ctx, NamedBuf *bufs, int first, int count) {
  if (!ctx || !bufs) return;
  for (int i = first; i < count; i++) {
    poly_buffer_remove(ctx, bufs[i].buffer);
    poly_uop_release(ctx, bufs[i].buffer);
    free(bufs[i].name);
  }
}

void *poly_model_param_data_raw(PolyModel *inst, int i, int64_t *numel_out) {
  if (!inst || i < 0 || i >= inst->n_params) return NULL;
  int bi = inst->param_indices[i];
  if (numel_out) *numel_out = inst->bufs[bi].numel;
  return model_host_data(inst, bi);
}

float *poly_model_param_data(PolyModel *inst, int i, int64_t *numel_out) {
  if (poly_model_param_dtype_id(inst, i) != poly_dtype_id_by_name("float32")) return NULL;
  return poly_model_param_data_raw(inst, i, numel_out);
}

int poly_model_param_dtype_id(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_params) return -1;
  const NamedBuf *b = &inst->bufs[inst->param_indices[i]];
  return b->buffer ? poly_dtype_id_by_name(poly_dtype_name(b->buffer->dtype)) : -1;
}

size_t poly_model_param_nbytes(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_params) return 0;
  return named_buf_nbytes(&inst->bufs[inst->param_indices[i]]);
}

/* Buffer Enumeration */

int poly_model_buf_count(const PolyModel *inst) {
  return inst ? inst->n_bufs : 0;
}

const char *poly_model_buf_name(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_bufs) return NULL;
  return inst->bufs[i].name;
}

int poly_model_find_buf(const PolyModel *inst, const char *name) {
  return inst && name ? find_buf_by_name(inst, name) : -1;
}

int poly_model_buf_role(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_bufs) return -1;
  return inst->bufs[i].role;
}

bool poly_model_buf_trainable(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_bufs) return false;
  return inst->bufs[i].trainable;
}

bool poly_model_param_trainable(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_params) return false;
  return inst->bufs[inst->param_indices[i]].trainable;
}

static int build_trainable_param_indices(const PolyModel *inst, int **indices_out, int *count_out) {
  if (!inst || !indices_out || !count_out) return -1;
  *indices_out = NULL;
  *count_out = 0;
  int *indices = inst->n_params > 0 ? malloc((size_t)inst->n_params * sizeof(int)) : NULL;
  if (inst->n_params > 0 && !indices) return -1;
  int n = 0;
  for (int i = 0; i < inst->n_params; i++) {
    int bi = inst->param_indices[i];
    if (!inst->bufs[bi].trainable) continue;
    /* Tinygrad Optimizer dedup: ABI aliases are names, not extra updates. */
    bool duplicate = false;
    for (int j = 0; j < n; j++)
      if (inst->bufs[indices[j]].logical_buffer == inst->bufs[bi].logical_buffer) duplicate = true;
    if (!duplicate) indices[n++] = bi;
  }
  *indices_out = indices;
  *count_out = n;
  return 0;
}

static int poly_model_set_buf_trainable_impl(PolyModel *inst, int i, bool trainable) {
  return poly_model_set_bufs_trainable_impl(inst, &i, 1, trainable);
}

static int poly_model_set_bufs_trainable_impl(
    PolyModel *inst,
    const int *indices,
    int count,
    bool trainable
) {
  if (!inst || count < 0 || (count && !indices)) return -1;
  for (int i = 0; i < count; i++)
    if (indices[i] < 0 || indices[i] >= inst->n_bufs) return -1;
  if (!count) return 0;
  NamedBuf *candidate_bufs = malloc((size_t)inst->n_bufs * sizeof(*candidate_bufs));
  if (!candidate_bufs) return -1;
  memcpy(candidate_bufs, inst->bufs, (size_t)inst->n_bufs * sizeof(*candidate_bufs));

  PolyMap *selected = poly_map_new((size_t)count);
  for (int i = 0; i < count; i++) {
    PolyUOp *buffer = candidate_bufs[indices[i]].buffer;
    poly_map_set(selected, poly_ptr_hash(buffer), buffer, buffer, poly_ptr_eq);
  }
  /* Trainability belongs to shared parameter storage, not an alias name. */
  for (int j = 0; j < inst->n_bufs; j++)
    if (poly_map_get(
            selected, poly_ptr_hash(candidate_bufs[j].buffer), candidate_bufs[j].buffer, poly_ptr_eq
        ))
      candidate_bufs[j].trainable = trainable;
  poly_map_destroy(selected);
  PolyModel candidate = *inst;
  candidate.bufs = candidate_bufs;
  candidate.training.train = NULL;
  candidate.training.vag = NULL;
  int *candidate_indices = NULL;
  int n_candidate_indices = 0;
  if (build_trainable_param_indices(&candidate, &candidate_indices, &n_candidate_indices) != 0) {
    free(candidate_bufs);
    return -1;
  }
  candidate.trainable_param_indices = candidate_indices;
  candidate.n_trainable_params = n_candidate_indices;
  ModelResidencyRoots prepared_roots = {0};
  if (model_prepare_residency_roots(&candidate, &prepared_roots) != 0) {
    free(candidate_indices);
    free(candidate_bufs);
    return -1;
  }

  NamedBuf *old_bufs = inst->bufs;
  int *old_indices = inst->trainable_param_indices;
  VagState *old_vag = inst->training.vag;
  TrainState *old_train = inst->training.train;
  inst->bufs = candidate_bufs;
  inst->trainable_param_indices = candidate_indices;
  inst->n_trainable_params = n_candidate_indices;
  inst->training.vag = NULL;
  inst->training.train = NULL;
  model_publish_residency_roots(inst, &prepared_roots);
  free(old_bufs);
  free(old_indices);
  vag_free(old_vag, inst->n_params);
  train_free(old_train, inst->n_params);
  return 0;
}

static int poly_model_set_param_trainable_impl(PolyModel *inst, int i, bool trainable) {
  if (!inst || i < 0 || i >= inst->n_params) return -1;
  return poly_model_set_buf_trainable_impl(inst, inst->param_indices[i], trainable);
}

int poly_model_buf_shape(const PolyModel *inst, int i, int64_t *shape_out, int max_dims) {
  if (!inst || i < 0 || i >= inst->n_bufs) return 0;
  int n = inst->bufs[i].ndim < max_dims ? inst->bufs[i].ndim : max_dims;
  memcpy(shape_out, inst->bufs[i].shape, n * sizeof(int64_t));
  return inst->bufs[i].ndim;
}

int poly_model_buf_current_shape(const PolyModel *inst, int i, int64_t *out, int max_dims) {
  if (!inst || i < 0 || i >= inst->n_bufs || max_dims < inst->bufs[i].ndim || !out) return -1;
  const NamedBuf *b = &inst->bufs[i];
  memcpy(out, b->dynamic ? b->current_shape : b->shape, (size_t)b->ndim * sizeof(*out));
  return b->ndim;
}

int poly_model_buf_shape_bounds(
    const PolyModel *inst,
    int i,
    int64_t *lower,
    int64_t *upper,
    int max_dims
) {
  if (!inst || i < 0 || i >= inst->n_bufs || max_dims < inst->bufs[i].ndim || !lower || !upper)
    return -1;
  const NamedBuf *b = &inst->bufs[i];
  for (int d = 0; d < b->ndim; d++)
    poly_uop_minmax(inst->ctx, model_signature_dim(inst->ctx, b, d), &lower[d], &upper[d]);
  return b->ndim;
}

void *poly_model_buf_data_raw(PolyModel *inst, int i, int64_t *numel_out) {
  if (!inst || i < 0 || i >= inst->n_bufs) return NULL;
  if (numel_out) *numel_out = inst->bufs[i].numel;
  return model_host_data(inst, i);
}

float *poly_model_buf_data(PolyModel *inst, int i, int64_t *numel_out) {
  if (poly_model_buf_dtype_id(inst, i) != poly_dtype_id_by_name("float32")) return NULL;
  return poly_model_buf_data_raw(inst, i, numel_out);
}

int poly_model_buf_dtype_id(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_bufs) return -1;
  const NamedBuf *b = &inst->bufs[i];
  return b->buffer ? poly_dtype_id_by_name(poly_dtype_name(b->buffer->dtype)) : -1;
}

size_t poly_model_buf_nbytes(const PolyModel *inst, int i) {
  if (!inst || i < 0 || i >= inst->n_bufs) return 0;
  return named_buf_nbytes(&inst->bufs[i]);
}

/* Read / Write */

static int poly_model_require_weights_impl(PolyModel *inst) {
  if (!inst || inst->stage != POLY_MODEL_BUILT) return -1;
  inst->n_uninitialized = 0;
  for (int i = 0; i < inst->n_bufs; i++) {
    inst->bufs[i].needs_weights = inst->bufs[i].role == POLY_ROLE_PARAM;
    inst->n_uninitialized += inst->bufs[i].needs_weights;
  }
  return 0;
}

bool model_weights_ready(PolyModel *inst) {
  if (!inst) return false;
  if (!inst->n_uninitialized) return true;
  for (int i = 0; i < inst->n_bufs; i++)
    if (inst->bufs[i].needs_weights) {
      poly_model_set_error(
          inst, POLY_STATUS_BAD_STAGE, __func__,
          "weight '%s' is not initialized; load a checkpoint or write all required weights",
          inst->bufs[i].name
      );
      return false;
    }
  return false;
}

static void model_weight_written(PolyModel *inst, int index) {
  if (!inst->n_uninitialized) return;
  /* Tied names refer to one logical storage identity, even after placement. */
  for (int i = 0; i < inst->n_bufs; i++)
    if (inst->bufs[i].needs_weights &&
        inst->bufs[i].logical_buffer == inst->bufs[index].logical_buffer) {
      inst->bufs[i].needs_weights = false;
      inst->n_uninitialized--;
    }
}

static PolyUOp *model_read_storage(PolyModel *inst, int i, PolyTensor **packed) {
  NamedBuf *b = &inst->bufs[i];
  if (!b->dynamic || model_view_is_prefix(b, b->current_shape)) return b->buffer;
  *packed = model_result_storage(inst->ctx, b, b->current_shape);
  if (!*packed) return NULL;
  PolyUOp *store = poly_uop_store_val(
      inst->ctx, (*packed)->uop_physical, model_concrete_view(inst->ctx, b, b->current_shape)
  );
  if (!store || model_run_copies(inst->ctx, &store, 1)) return NULL;
  return (PolyUOp *)poly_uop_get_buffer_identity((*packed)->uop_physical);
}

static int poly_model_read_buf_impl(PolyModel *inst, int i, void *host_dst, size_t dst_len) {
  if (!inst || i < 0 || i >= inst->n_bufs || !host_dst || !dst_len) return -1;
  PolyTensor *packed = NULL;
  PolyUOp *buffer = model_read_storage(inst, i, &packed);
  int rc = buffer ? poly_buffer_read_in_scope(inst->ctx, buffer, host_dst, dst_len) : -1;
  if (packed) poly_tensor_release(packed);
  return rc;
}

static int poly_model_read_bufs_impl(
    PolyModel *inst,
    const int *indices,
    void **dsts,
    const size_t *sizes,
    int n
) {
  if (!inst || n < 0 || (n && (!indices || !dsts || !sizes))) return -1;
  if (!n) return 0;
  if ((size_t)n > SIZE_MAX / sizeof(PolyTensor *)) return -1;
  for (int j = 0; j < n; j++)
    if (indices[j] < 0 || indices[j] >= inst->n_bufs || (sizes[j] && !dsts[j])) return -1;
  PolyUOp **buffers = calloc((size_t)n, sizeof(*buffers));
  PolyTensor **packed = calloc((size_t)n, sizeof(*packed));
  int rc = -1;
  if (!buffers || !packed) goto done;
  for (int j = 0; j < n; j++) {
    if (!sizes[j]) continue;
    /* Retain each packed Tensor across the eventual device wait. Keep the
     * existing per-view copy schedule; transport batching is not graph fusion. */
    buffers[j] = model_read_storage(inst, indices[j], &packed[j]);
    if (!buffers[j]) goto done;
  }
  rc = poly_buffer_read_many(inst->ctx, buffers, dsts, sizes, n);
done:
  if (packed)
    for (int j = 0; j < n; j++)
      if (packed[j]) poly_tensor_release(packed[j]);
  free(packed);
  free(buffers);
  return rc;
}

static int poly_model_write_buf_impl(PolyModel *inst, int i, const void *host_src, size_t src_len) {
  if (!inst || i < 0 || i >= inst->n_bufs) return -1;
  if (src_len > named_buf_nbytes(&inst->bufs[i])) return -1;
  if (inst->bufs[i].role == POLY_ROLE_PARAM || inst->bufs[i].role == POLY_ROLE_AUX)
    model_mutated(inst, (inst->bufs[i].flags & POLY_BIND_F_TRANSIENT_ZERO) != 0);
  int rc = poly_buffer_write_in_scope(inst->ctx, inst->bufs[i].buffer, host_src, src_len);
  if (!rc && src_len == named_buf_nbytes(&inst->bufs[i])) model_weight_written(inst, i);
  return rc;
}

static int poly_model_read_buf_named_impl(
    PolyModel *inst,
    const char *name,
    void *host_dst,
    size_t dst_len
) {
  int idx = find_buf_by_name(inst, name);
  if (idx < 0) return -1;
  return poly_model_read_buf_impl(inst, idx, host_dst, dst_len);
}

static int poly_model_write_buf_named_impl(
    PolyModel *inst,
    const char *name,
    const void *host_src,
    size_t src_len
) {
  int idx = find_buf_by_name(inst, name);
  if (idx < 0) return -1;
  return poly_model_write_buf_impl(inst, idx, host_src, src_len);
}

static int poly_model_readback_buf_impl(PolyModel *inst, int i, void *host_dst, size_t dst_len) {
  return poly_model_read_buf_impl(inst, i, host_dst, dst_len);
}

static int poly_model_upload_buf_impl(
    PolyModel *inst,
    int i,
    const void *host_src,
    size_t src_len
) {
  if (!inst || i < 0 || i >= inst->n_bufs || !host_src ||
      src_len > named_buf_nbytes(&inst->bufs[i]))
    return -1;
  PolyUOp *buffer = inst->bufs[i].buffer;
  PolyDevice device = poly_uop_device(buffer);
  /* Allocate the placed destination first so an upload does not create a
   * checkpoint-sized retained host mirror before the first device execution. */
  if (!poly_device_is_host_addressable(device) &&
      poly_buffer_ensure_device_allocated(inst->ctx, buffer, device))
    return -1;
  return poly_model_write_buf_impl(inst, i, host_src, src_len);
}

static int poly_model_readback_param_impl(PolyModel *inst, int i, void *host_dst, size_t dst_len) {
  if (!inst || i < 0 || i >= inst->n_params) return -1;
  return poly_model_read_buf_impl(inst, inst->param_indices[i], host_dst, dst_len);
}

static int poly_model_upload_param_impl(
    PolyModel *inst,
    int i,
    const void *host_src,
    size_t src_len
) {
  if (!inst || i < 0 || i >= inst->n_params) return -1;
  return poly_model_write_buf_impl(inst, inst->param_indices[i], host_src, src_len);
}

/* Weight I/O */

static uint8_t *poly_model_export_weights_ex_impl(PolyModel *inst, int *out_len, uint32_t flags) {
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
  if (out_len) *out_len = 0;
  if (require_stage(inst, POLY_MODEL_BUILT, __func__) != POLY_STATUS_OK ||
      !model_weights_ready(inst)) {
    return NULL;
  }

  int n_export = 0;
  for (int i = 0; i < inst->n_bufs; i++)
    if (should_export_weight_buf_flags(&inst->bufs[i], flags)) {
      if (!strcmp(inst->bufs[i].name, "__metadata__")) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "reserved safetensors tensor name '__metadata__'"
        );
        return NULL;
      }
      n_export++;
    }
  if (n_export == 0) return NULL;

  PolySafetensorEntry *entries = calloc((size_t)n_export, sizeof(PolySafetensorEntry));
  if (!entries) {
    poly_model_set_error(
        inst, POLY_STATUS_NOMEM, __func__, "cannot allocate weight export entries"
    );
    return NULL;
  }
  void **staging = calloc((size_t)n_export, sizeof(*staging));
  if (!staging) {
    free(entries);
    poly_model_set_error(
        inst, POLY_STATUS_NOMEM, __func__, "cannot allocate weight export staging"
    );
    return NULL;
  }
  uint8_t *bytes = NULL;
  int ei = 0;
  for (int i = 0; i < inst->n_bufs; i++) {
    NamedBuf *b = &inst->bufs[i];
    if (!should_export_weight_buf_flags(b, flags)) continue;
    entries[ei].name = b->name;
    PolySafetensorDType dtype;
    if (!b->buffer || !poly_safetensor_from_dtype(b->buffer->dtype, &dtype)) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "weight '%s' has unsupported safetensors dtype '%s'",
          b->name, b->buffer ? poly_dtype_name(b->buffer->dtype) : "missing buffer"
      );
      goto cleanup;
    }
    size_t nbytes = named_buf_nbytes(b);
    PolyBuffer *storage = poly_buffer_get(inst->ctx, b->buffer);
    /* Encoding is synchronous and the Model retains these buffers. Borrow
     * already-current host storage; only device readback needs staging. This
     * avoids adding a whole-model copy to CPU checkpoint export. */
    if (storage && !storage->base && storage->valid && storage->ptr && storage->nbytes >= nbytes &&
        poly_device_is_host_addressable(storage->device)) {
      entries[ei].data = storage->ptr;
    } else {
      staging[ei] = malloc(nbytes ? nbytes : 1);
      if (!staging[ei]) {
        poly_model_set_error(
            inst, POLY_STATUS_NOMEM, __func__, "cannot allocate readback for weight '%s'", b->name
        );
        goto cleanup;
      }
      entries[ei].data = staging[ei];
      if (nbytes && poly_buffer_read_in_scope(inst->ctx, b->buffer, staging[ei], nbytes) != 0) {
        poly_model_set_error(
            inst, POLY_STATUS_ERROR, __func__, "cannot read weight '%s' for export", b->name
        );
        goto cleanup;
      }
    }
    entries[ei].shape = b->shape;
    entries[ei].ndim = b->ndim;
    entries[ei].dtype = dtype;
    ei++;
  }

  bytes = poly_safetensors_encode(entries, n_export, NULL, out_len);
  if (!bytes)
    poly_model_set_error(inst, POLY_STATUS_ERROR, __func__, "cannot encode exported weights");
cleanup:
  for (int i = 0; i < n_export; i++)
    free(staging[i]);
  free(staging);
  free(entries);
  return bytes;
}

static uint8_t *poly_model_export_weights_impl(PolyModel *inst, int *out_len) {
  return poly_model_export_weights_ex_impl(inst, out_len, POLY_EXPORT_WEIGHTS_DEFAULT);
}

static int model_import_weights(
    PolyModel *inst,
    const uint8_t *data,
    int len,
    bool complete_state
) {
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
  if (require_stage(inst, POLY_MODEL_BUILT, __func__) != POLY_STATUS_OK) return -1;

  int n_views = 0;
  char *metadata = NULL;
  PolySafetensorViewEx *views = poly_safetensors_decode_ex(data, len, &n_views, &metadata);
  if (!views) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "cannot decode checkpoint");
    return -1;
  }
  if (model_validate_checkpoint_views(inst, views, n_views, complete_state) != 0) {
    model_free_safetensor_views(views, n_views);
    free(metadata);
    return -1;
  }
  /* Admission is complete before invalidating training state or writing any
   * buffer. Partial updates use the explicit named-buffer API instead. */
  model_mutated(inst, false);

  typedef struct {
    int bi;
    size_t nbytes;
    uint8_t *before;
  } ImportUndo;
  ImportUndo *undo = n_views > 0 ? calloc((size_t)n_views, sizeof(*undo)) : NULL;
  if (n_views > 0 && !undo) {
    poly_model_set_error(inst, POLY_STATUS_NOMEM, __func__, "cannot allocate checkpoint rollback");
    model_free_safetensor_views(views, n_views);
    free(metadata);
    return -1;
  }
  int n_undo = 0;

  /* Snapshot each distinct target residency before the first write. Alias
   * names intentionally apply in archive order, matching tinygrad's
   * load_state_dict last-writer behavior, but any failure restores the whole
   * pre-import state. */
  for (int i = 0; i < n_views; i++) {
    int bi = find_buf_by_name(inst, views[i].name);
    if (bi < 0) continue;
    bool seen = false;
    for (int j = 0; j < n_undo; j++)
      if (inst->bufs[undo[j].bi].buffer == inst->bufs[bi].buffer) {
        seen = true;
        break;
      }
    if (seen) continue;
    size_t nbytes = named_buf_nbytes(&inst->bufs[bi]);
    uint8_t *before = nbytes > 0 ? malloc(nbytes) : NULL;
    if ((nbytes > 0 &&
         (!before ||
          poly_buffer_read_in_scope(inst->ctx, inst->bufs[bi].buffer, before, nbytes) != 0))) {
      poly_model_set_error(
          inst, before ? POLY_STATUS_ERROR : POLY_STATUS_NOMEM, __func__,
          "cannot snapshot checkpoint tensor '%s'", views[i].name
      );
      free(before);
      for (int j = 0; j < n_undo; j++)
        free(undo[j].before);
      free(undo);
      model_free_safetensor_views(views, n_views);
      free(metadata);
      return -1;
    }
    undo[n_undo++] = (ImportUndo){bi, nbytes, before};
  }

  int rc = 0;
  for (int i = 0; i < n_views; i++) {
    int bi = find_buf_by_name(inst, views[i].name);
    size_t nbytes = named_buf_nbytes(&inst->bufs[bi]);
    if (nbytes > 0 &&
        poly_buffer_write_in_scope(inst->ctx, inst->bufs[bi].buffer, views[i].raw_data, nbytes) !=
            0) {
      poly_model_set_error(
          inst, POLY_STATUS_ERROR, __func__, "cannot write checkpoint tensor '%s'", views[i].name
      );
      rc = -1;
      break;
    }
  }

  if (rc != 0) {
    for (int i = 0; i < n_undo; i++)
      if (undo[i].nbytes > 0)
        (void)poly_buffer_write_in_scope(
            inst->ctx, inst->bufs[undo[i].bi].buffer, undo[i].before, undo[i].nbytes
        );
  }
  for (int i = 0; i < n_undo; i++) {
    /* Publish readiness only after the complete transaction succeeds. */
    if (!rc) model_weight_written(inst, undo[i].bi);
    free(undo[i].before);
  }
  free(undo);
  model_free_safetensor_views(views, n_views);
  free(metadata);
  return rc;
}

static int poly_model_import_weights_impl(PolyModel *inst, const uint8_t *data, int len) {
  return model_import_weights(inst, data, len, true);
}

/* IR Export */

static int model_add_requirement(PolyModel *inst, const PolyIrRequirement *r) {
  if (!inst || !r || !r->entrypoint || !r->message || !r->message[0] || !r->ir || r->ir_len <= 0)
    return -1;
  int ep = find_entrypoint(inst, r->entrypoint);
  if (ep < 0) return -1;
  PolyIrSpec spec = {0};
  if (poly_ir_import_into(inst->ctx, r->ir, r->ir_len, &spec) != 0) return -1;
  /* Reject nesting before constructing anything: untrusted IR must not cause
   * recursive Model imports. Predicates have only copied inputs and one bool. */
  bool valid = spec.n_requirements == 0 && spec.n_controls == 0 && spec.n_entrypoints == 1 &&
               spec.entrypoints[0].n_outputs == 1 && !spec.entrypoints[0].objective;
  for (int i = 0; valid && i < spec.n_bufs; i++)
    valid = spec.bufs[i].role == POLY_ROLE_INPUT || spec.bufs[i].role == POLY_ROLE_OUTPUT;
  if (!valid) {
    poly_ir_spec_free(&spec);
    return -1;
  }
  /* Admission must not require a C compiler or a browser kernel compiler,
   * regardless of the parent's execution device. */
  PolyDevice host = POLY_DEVICE_INTERP;
  PolyModel *check = model_from_spec(&spec, NULL, NULL, host, false, true, NULL, NULL);
  if (!check) return -1;
  RuntimeEntrypoint *ce = &check->entrypoints[0];
  int out = find_buf_by_name(check, ce->outputs[0]);
  valid = out >= 0 && check->bufs[out].ndim == 0 &&
          poly_dtype_eq(check->bufs[out].buffer->dtype, POLY_BOOL);
  for (int i = 0; valid && i < ce->n_inputs; i++) {
    const char *name = ce->inputs[i];
    int a = find_buf_by_name(inst, name), b = find_buf_by_name(check, name);
    bool admitted = false;
    for (int j = 0; j < inst->entrypoints[ep].n_inputs; j++)
      if (!strcmp(name, inst->entrypoints[ep].inputs[j])) admitted = true;
    valid =
        admitted && a >= 0 && b >= 0 && !inst->bufs[a].dynamic && !check->bufs[b].dynamic &&
        inst->bufs[a].ndim == check->bufs[b].ndim &&
        poly_dtype_eq(inst->bufs[a].buffer->dtype, check->bufs[b].buffer->dtype) &&
        !memcmp(
            inst->bufs[a].shape, check->bufs[b].shape, (size_t)inst->bufs[a].ndim * sizeof(int64_t)
        );
  }
  /* A private host check must not change the caller's default Tensor device. */
  if (!valid || model_place_uniform_device(check, poly_device_uop(inst->ctx, host), false) != 0) {
    poly_model_free(check);
    return -1;
  }
  int n = inst->n_requirements;
  PolyIrRequirement *rows = calloc((size_t)n + 1, sizeof(*rows));
  PolyModel **checks = calloc((size_t)n + 1, sizeof(*checks));
  uint8_t *bytes = malloc((size_t)r->ir_len);
  char *entry = dup_cstr(r->entrypoint), *message = dup_cstr(r->message);
  if (!rows || !checks || !bytes || !entry || !message) {
    free(rows);
    free(checks);
    free(bytes);
    free(entry);
    free(message);
    poly_model_free(check);
    return -1;
  }
  memcpy(bytes, r->ir, (size_t)r->ir_len);
  if (n) {
    memcpy(rows, inst->requirements, (size_t)n * sizeof(*rows));
    memcpy(checks, inst->predicates, (size_t)n * sizeof(*checks));
  }
  rows[n] = (PolyIrRequirement){entry, message, bytes, r->ir_len};
  checks[n] = check;
  free(inst->requirements);
  free(inst->predicates);
  inst->requirements = rows;
  inst->predicates = checks;
  inst->n_requirements++;
  return 0;
}

static PolyStatus poly_model_require_impl(
    PolyModel *inst,
    const char *entrypoint,
    const char *message,
    PolyModel *predicate
) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !predicate || predicate == inst ||
      predicate->n_requirements)
    return POLY_STATUS_INVALID;
  int len = 0;
  uint8_t *ir = poly_model_export_ir_impl(predicate, &len);
  PolyIrRequirement row = {entrypoint, message, ir, len};
  int rc = ir ? model_add_requirement(inst, &row) : -1;
  free(ir);
  if (rc)
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "invalid input predicate Model");
  return rc ? POLY_STATUS_INVALID : POLY_STATUS_OK;
}

static uint8_t *poly_model_export_ir_impl(PolyModel *inst, int *out_len) {
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
  if (!out_len) return NULL;
  if (!inst || inst->stage != POLY_MODEL_BUILT || !inst->has_portable_source ||
      !model_weights_ready(inst)) {
    *out_len = 0;
    return NULL;
  }

  /* Build PolyIrSpec from model state */
  PolyIrBufEntry *bufs = inst->n_bufs > 0 ? malloc((size_t)inst->n_bufs * sizeof(*bufs)) : NULL;
  PolyIrEntrypoint *eps =
      inst->n_entrypoints > 0 ? malloc((size_t)inst->n_entrypoints * sizeof(*eps)) : NULL;
  if ((inst->n_bufs > 0 && !bufs) || (inst->n_entrypoints > 0 && !eps)) {
    free(bufs);
    free(eps);
    *out_len = 0;
    return NULL;
  }
  for (int i = 0; i < inst->n_bufs; i++) {
    bufs[i].name = inst->bufs[i].name;
    bufs[i].role = inst->bufs[i].role;
    bufs[i].buffer = inst->bufs[i].logical_value;
    bufs[i].ndim = inst->bufs[i].ndim;
    bufs[i].trainable = inst->bufs[i].trainable;
    bufs[i].trainable_set = true;
    bufs[i].transient_zero = (inst->bufs[i].flags & POLY_BIND_F_TRANSIENT_ZERO) != 0;
    memcpy(bufs[i].shape, inst->bufs[i].shape, (size_t)inst->bufs[i].ndim * sizeof(int64_t));
  }

  for (int i = 0; i < inst->n_entrypoints; i++) {
    eps[i].name = inst->entrypoints[i].name;
    eps[i].sink = inst->entrypoints[i].logical_sink;
    eps[i].inputs = (const char **)inst->entrypoints[i].inputs;
    eps[i].n_inputs = inst->entrypoints[i].n_inputs;
    eps[i].outputs = (const char **)inst->entrypoints[i].outputs;
    eps[i].n_outputs = inst->entrypoints[i].n_outputs;
    eps[i].objective = inst->entrypoints[i].objective;
    eps[i].flags = inst->entrypoints[i].flags;
  }

  PolyIrModule *modules =
      inst->n_modules > 0 ? calloc((size_t)inst->n_modules, sizeof(*modules)) : NULL;
  if (inst->n_modules > 0 && !modules) {
    free(bufs);
    free(eps);
    *out_len = 0;
    return NULL;
  }
  for (int i = 0; i < inst->n_modules; i++) {
    modules[i].name = inst->modules[i].name;
    modules[i].inputs = inst->modules[i].logical_inputs;
    modules[i].n_inputs = inst->modules[i].n_inputs;
    modules[i].output = inst->modules[i].logical_output;
  }

  PolyIrSpec spec = {
      .ctx = inst->ctx,
      .bufs = bufs,
      .n_bufs = inst->n_bufs,
      .entrypoints = eps,
      .n_entrypoints = inst->n_entrypoints,
      .modules = modules,
      .n_modules = inst->n_modules,
      .controls = inst->controls,
      .n_controls = inst->n_controls,
      .requirements = inst->requirements,
      .n_requirements = inst->n_requirements,
  };
  uint8_t *bytes = poly_ir_export(&spec, out_len);
  free(bufs);
  free(eps);
  free(modules);
  return bytes;
}

static int model_publish_cached_executable(
    PolyModel *inst,
    PolyLinearEntry *slot,
    PolyLinearEntry *built
) {
  if (!inst || !slot || !built || !built->linear) return -1;

  PolyModel candidate = *inst;
  PolyLinearEntry *candidate_entries = NULL;
  VagState candidate_vag = {0};
  TrainState candidate_train = {0};
  bool found = false;
  if (inst->entry_executables) {
    for (int i = 0; i < inst->n_entrypoints; i++) {
      if (slot != &inst->entry_executables[i]) continue;
      candidate_entries = malloc((size_t)inst->n_entrypoints * sizeof(*candidate_entries));
      if (!candidate_entries) return -1;
      memcpy(
          candidate_entries, inst->entry_executables,
          (size_t)inst->n_entrypoints * sizeof(*candidate_entries)
      );
      candidate_entries[i] = *built;
      candidate.entry_executables = candidate_entries;
      found = true;
      break;
    }
  }
  if (!found && inst->training.vag && slot == &inst->training.vag->executable) {
    candidate_vag = *inst->training.vag;
    candidate_vag.executable = *built;
    candidate.training.vag = &candidate_vag;
    found = true;
  }
  if (!found && inst->training.train && slot == &inst->training.train->executable) {
    candidate_train = *inst->training.train;
    candidate_train.executable = *built;
    candidate.training.train = &candidate_train;
    found = true;
  }
  if (!found) {
    free(candidate_entries);
    return -1;
  }

  ModelResidencyRoots prepared_roots = {0};
  int rc = model_prepare_residency_roots(&candidate, &prepared_roots);
  free(candidate_entries);
  if (rc != 0) return -1;
  *slot = *built;
  *built = (PolyLinearEntry){0};
  model_publish_residency_roots(inst, &prepared_roots);
  return 0;
}

static PolyLinearEntry *model_ensure_entry_executable(PolyModel *inst, int entrypoint_index) {
  if (!inst || !inst->ctx || !inst->entry_executables || entrypoint_index < 0 ||
      entrypoint_index >= inst->n_entrypoints)
    return NULL;
  PolyLinearEntry *entry = &inst->entry_executables[entrypoint_index];
  if (entry->linear) return entry;

  PolyUOp *root = inst->entrypoints[entrypoint_index].sink;
  PolyVarBinding *var_bindings = NULL;
  int n_var_bindings = 0;
  PolyUOp *linear = root && root->op == POLY_OP_LINEAR
                        ? root
                        : poly_linear_effect_sink(inst->ctx, root, &var_bindings, &n_var_bindings);
  PolyUOp *compiled = linear ? poly_compile_linear(inst->ctx, linear, -1) : NULL;
  if (!compiled) {
    free(var_bindings);
    return NULL;
  }
  PolyLinearEntry built = {compiled, var_bindings, n_var_bindings};
  if (model_publish_cached_executable(inst, entry, &built) != 0) {
    cached_executable_clear(&built);
    return NULL;
  }
  return entry;
}

static uint8_t *poly_model_export_program_impl(PolyModel *inst, int *out_len) {
  if (!out_len) return NULL;
  *out_len = 0;
  if (inst && (inst->n_controls || inst->n_requirements)) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__,
        "bound-program export does not support controls or input requirements"
    );
    return NULL;
  }
  if (inst)
    for (int i = 0; i < inst->n_bufs; i++)
      if (inst->bufs[i].flags & POLY_BIND_F_TRANSIENT_ZERO) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "bound-program export does not support transient state"
        );
        return NULL;
      }
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
  if (!inst || inst->stage != POLY_MODEL_BUILT || inst->n_entrypoints <= 0 || !inst->entrypoints ||
      !inst->entry_executables || !model_weights_ready(inst))
    return NULL;
  for (int i = 0; i < inst->n_bufs; i++)
    if (inst->bufs[i].dynamic) {
      fprintf(
          stderr, "poly_model_export_program_impl: variable signatures require portable export\n"
      );
      return NULL;
    }

  PolyIrBufEntry *bufs = inst->n_bufs > 0 ? calloc((size_t)inst->n_bufs, sizeof(*bufs)) : NULL;
  PolyIrEntrypoint *eps = calloc((size_t)inst->n_entrypoints, sizeof(*eps));
  if ((inst->n_bufs > 0 && !bufs) || !eps) {
    free(bufs);
    free(eps);
    return NULL;
  }

  for (int i = 0; i < inst->n_bufs; i++) {
    bufs[i].name = inst->bufs[i].name;
    bufs[i].role = inst->bufs[i].role;
    bufs[i].buffer = inst->bufs[i].buffer;
    bufs[i].ndim = inst->bufs[i].ndim;
    bufs[i].trainable = inst->bufs[i].trainable;
    bufs[i].trainable_set = true;
    memcpy(bufs[i].shape, inst->bufs[i].shape, (size_t)inst->bufs[i].ndim * sizeof(*bufs[i].shape));
  }
  for (int i = 0; i < inst->n_entrypoints; i++) {
    PolyLinearEntry *compiled = model_ensure_entry_executable(inst, i);
    if (!compiled || !compiled->linear || compiled->linear->op != POLY_OP_LINEAR) {
      free(bufs);
      free(eps);
      return NULL;
    }
    eps[i] = (PolyIrEntrypoint){
        .name = inst->entrypoints[i].name,
        .sink = compiled->linear,
        .inputs = (const char **)inst->entrypoints[i].inputs,
        .n_inputs = inst->entrypoints[i].n_inputs,
        .outputs = (const char **)inst->entrypoints[i].outputs,
        .n_outputs = inst->entrypoints[i].n_outputs,
        .objective = inst->entrypoints[i].objective,
        .flags = inst->entrypoints[i].flags,
    };
  }

  PolyIrSpec spec = {
      .ctx = inst->ctx,
      .bufs = bufs,
      .n_bufs = inst->n_bufs,
      .entrypoints = eps,
      .n_entrypoints = inst->n_entrypoints,
  };
  uint8_t *bytes = poly_program_graph_export(&spec, out_len);
  free(bufs);
  free(eps);
  return bytes;
}

PolyModel *poly_model_from_program(
    const uint8_t *program_data,
    int program_len,
    const uint8_t *weights_data,
    int weights_len,
    PolyDiagnostic *diagnostic
) {
  if (diagnostic) diagnostic->severity = 0;
  PolyIrSpec spec = {0};
  if (poly_program_graph_import(program_data, program_len, &spec) != 0) {
    poly_diagnostic_setf(
        diagnostic, __func__, "MODEL_LOAD_FAILED", "model.import.program",
        "invalid or unallocatable bound program"
    );
    return NULL;
  }
  PolyUOp **physical_buffers =
      spec.n_bufs > 0 ? malloc((size_t)spec.n_bufs * sizeof(*physical_buffers)) : NULL;
  PolyUOp **physical_sinks =
      spec.n_entrypoints > 0 ? malloc((size_t)spec.n_entrypoints * sizeof(*physical_sinks)) : NULL;
  if ((spec.n_bufs > 0 && !physical_buffers) || (spec.n_entrypoints > 0 && !physical_sinks)) {
    poly_diagnostic_setf(
        diagnostic, __func__, "OUT_OF_MEMORY", "model.import.program",
        "failed to allocate bound program tables"
    );
    PolyCtx *owned_ctx = spec.ctx;
    free(physical_buffers);
    free(physical_sinks);
    poly_ir_spec_free(&spec);
    poly_ctx_destroy(owned_ctx);
    return NULL;
  }
  for (int i = 0; i < spec.n_bufs; i++)
    physical_buffers[i] = spec.bufs[i].buffer;
  for (int i = 0; i < spec.n_entrypoints; i++)
    physical_sinks[i] = spec.entrypoints[i].sink;
  /* Bound import is Polygrad's approved export boundary. As current Tinygrad
   * PROGRAM replay does, retain the exact LINEAR buffer operands
   * (engine/realize.py:263-319); portable placement never consumes them. */
  PolyModel *inst = model_from_spec(
      &spec, physical_buffers, physical_sinks, POLY_DEVICE_AUTO, true, true, NULL, diagnostic
  );
  free(physical_buffers);
  free(physical_sinks);
  if (!inst) return NULL;
  PolyErrorScope scope;
  poly_error_begin(inst->ctx, &scope, __func__);
  inst->has_portable_source = false;

  bool has_state = false;
  for (int i = 0; i < inst->n_bufs; i++)
    if (model_role_is_state(inst->bufs[i].role)) {
      has_state = true;
      break;
    }
  if (has_state && (!weights_data || weights_len <= 0)) {
    return model_import_fail(
        inst, &scope, diagnostic, "model.import.weights", "bound state requires weights"
    );
  }
  if (weights_data && weights_len > 0) {
    if (model_validate_checkpoint(inst, weights_data, weights_len, false) != 0 ||
        model_import_weights(inst, weights_data, weights_len, false) != 0) {
      return model_import_fail(
          inst, &scope, diagnostic, "model.import.weights", "weight import failed"
      );
    }
  }

  for (int i = 0; i < inst->n_entrypoints; i++)
    if (!model_ensure_entry_executable(inst, i)) {
      return model_import_fail(
          inst, &scope, diagnostic, "model.import.program", "executable reconstruction failed"
      );
    }
  poly_error_end(inst->ctx, &scope, 0);
  return inst;
}

/* Device configuration */

static PolyUOp *model_binding_source(PolyCtx *ctx, const NamedBuf *binding) {
  if (!binding || !binding->logical_value) return NULL;
  const PolyUOp *identity = model_storage_identity(ctx, binding->logical_value);
  return identity ? (PolyUOp *)identity : binding->logical_value;
}

static PolyUOp *model_shaped_storage(PolyCtx *ctx, const NamedBuf *binding, PolyUOp *buffer) {
  if (!ctx || !binding || !buffer) return NULL;
  if (binding->ndim == 1 && binding->shape[0] == binding->numel) return buffer;
  return poly_uop_reshape(ctx, buffer, (int64_t *)binding->shape, binding->ndim);
}

static bool model_effect_gate(PolyUOp *u) {
  return !poly_uop_is_bound_var(u);
}

static bool model_portable_effects_valid(PolyModel *inst, PolyUOp *root) {
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(inst->ctx, root, &n, model_effect_gate, false);
  if (!topo) return false;
  bool valid = true;
  for (int i = 0; i < n && valid; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_STORE) continue;
    PolyUOp *target = u->n_src == 2 ? poly_uop_buf_uop(inst->ctx, u->src[0]) : NULL;
    valid = false;
    for (int j = 0; target && j < inst->n_bufs; j++)
      if (target == inst->bufs[j].logical_buffer &&
          (inst->bufs[j].role == POLY_ROLE_AUX || inst->bufs[j].role == POLY_ROLE_OUTPUT)) {
        valid = true;
        break;
      }
  }
  free(topo);
  return valid;
}

/* Placement and composition bind named initializers through the same shaped
 * storage slots. This transient graph never replaces the immutable entrypoint
 * or becomes a second retained logical program. */
static int model_bind_named_values(
    PolyModel *inst,
    PolyUOp **roots,
    int n_roots,
    PolyUOp **out_roots
) {
  if (!inst || !inst->ctx || n_roots < 0 || (n_roots > 0 && (!roots || !out_roots))) return -1;
  PolyUOp **from = calloc((size_t)inst->n_bufs, sizeof(*from));
  PolyUOp **to = calloc((size_t)inst->n_bufs, sizeof(*to));
  if (inst->n_bufs > 0 && (!from || !to)) {
    free(to);
    free(from);
    return -1;
  }
  int n_subs = 0;
  for (int i = 0; i < inst->n_bufs; i++) {
    NamedBuf *binding = &inst->bufs[i];
    if (binding->role == POLY_ROLE_OUTPUT) continue;
    PolyUOp *source = model_binding_source(inst->ctx, binding);
    if (!source || source == binding->logical_buffer) continue;
    /* A full-storage alias may have several declared shapes. Substitute the
     * flat identity once; the authored movement nodes retain each view. */
    PolyUOp *storage = source->op == POLY_OP_BUFFER
                           ? binding->logical_buffer
                           : model_shaped_storage(inst->ctx, binding, binding->logical_buffer);
    if (!storage) goto fail;
    int duplicate = -1;
    for (int j = 0; j < n_subs; j++)
      if (from[j] == source) {
        duplicate = j;
        break;
      }
    if (duplicate >= 0) {
      if (to[duplicate] != storage) goto fail;
      continue;
    }
    from[n_subs] = source;
    to[n_subs++] = storage;
  }
  int rc = 0;
  if (n_subs == 0) {
    if (n_roots > 0) memcpy(out_roots, roots, (size_t)n_roots * sizeof(*out_roots));
  } else {
    rc = poly_uop_substitute_many(inst->ctx, roots, n_roots, from, to, n_subs, out_roots);
  }
  /* Authored effects may update AUX, never inputs/targets or parameters.
   * Optimizer PARAM writes are constructed later by the training owner. This
   * also keeps moved-input mutation from acquiring a false portable identity. */
  for (int i = 0; !rc && i < n_roots; i++)
    if (!model_portable_effects_valid(inst, out_roots[i])) rc = -1;
  free(to);
  free(from);
  return rc;

fail:
  free(to);
  free(from);
  return -1;
}

static PolyUOp *model_binding_on_device_uop(PolyCtx *ctx, PolyUOp *logical, PolyUOp *device_uop) {
  if (!ctx || !model_is_portable_buffer(logical) ||
      !poly_device_can_execute(poly_uop_device_from_device_uop(device_uop)))
    return NULL;
  /* Polygrad's portable binding owns the slot. Current UOp.new_buffer creates
   * the physical one-source BUFFER (uop/ops.py:811-817). */
  int64_t size = logical->arg.kind == POLY_ARG_INT ? logical->arg.i : -1;
  int64_t slot = logical->src[0]->arg.kind == POLY_ARG_INT ? logical->src[0]->arg.i : -1;
  PolyUOp *physical =
      device_uop ? poly_uop_new_buffer(ctx, device_uop, size, logical->dtype, slot) : NULL;
  if (!physical) return NULL;
  return (logical->tag != 0 || logical->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(
                   ctx, POLY_OP_BUFFER, physical->dtype, physical->src, physical->n_src,
                   physical->arg, logical->tag, logical->tag_arg
               )
             : physical;
}

static PolyUOp *model_binding_on_device(PolyCtx *ctx, PolyUOp *logical, PolyDevice device) {
  return model_binding_on_device_uop(ctx, logical, poly_device_uop(ctx, device));
}

static void model_discard_candidate_residencies(
    PolyModel *inst,
    PolyUOp **targets,
    const uint8_t *existed,
    int n
) {
  if (!inst || !targets || !existed) return;
  for (int i = 0; i < n; i++) {
    if (existed[i] || !targets[i]) continue;
    bool duplicate = false;
    for (int j = 0; j < i; j++)
      if (targets[j] == targets[i]) duplicate = true;
    if (duplicate) continue;
    PolyBuffer *candidate = poly_buffer_get(inst->ctx, targets[i]);
    if (!candidate) continue;
    poly_buffer_remove(inst->ctx, targets[i]);
  }
}

static bool model_backend_available(PolyDevice device) {
  if (!poly_device_can_execute(device) || !poly_backend_get(device)) return false;
#ifdef POLY_HAS_CUDA
  if (device == POLY_DEVICE_CUDA && !poly_cuda_available()) return false;
#endif
#ifdef POLY_HAS_HIP
  if (device == POLY_DEVICE_HIP && !poly_hip_available()) return false;
#endif
  return true;
}

static int model_publish_placement(
    PolyModel *inst,
    PolyUOp **target_bindings,
    PolyUOp **placed_roots,
    bool set_preferred,
    PolyDevice preferred
) {
  if (!inst || !target_bindings || !placed_roots) return -1;
  model_mutated(inst, false);
  size_t nb = (size_t)(unsigned)inst->n_bufs;
  size_t ne = (size_t)(unsigned)inst->n_entrypoints;
  uint8_t *target_existed = calloc(nb, sizeof(*target_existed));
  NamedBuf *candidate_bufs = malloc(nb * sizeof(*candidate_bufs));
  RuntimeEntrypoint *candidate_entrypoints = malloc(ne * sizeof(*candidate_entrypoints));
  ModelResidencyRoots prepared_roots = {0};
  int rc = -1;
  if (!target_existed || !candidate_bufs || !candidate_entrypoints) goto cleanup;

  for (int i = 0; i < inst->n_bufs; i++) {
    PolyUOp *device_uop = poly_uop_device_uop_cached(inst->ctx, target_bindings[i], NULL);
    PolyDevice backend = poly_uop_device_from_device_uop(device_uop);
    if (!device_uop || device_uop->arg.kind != POLY_ARG_STRING || !model_backend_available(backend))
      goto cleanup;
    target_existed[i] = poly_buffer_get(inst->ctx, target_bindings[i]) != NULL;
  }

  memcpy(candidate_bufs, inst->bufs, nb * sizeof(*candidate_bufs));
  memcpy(candidate_entrypoints, inst->entrypoints, ne * sizeof(*candidate_entrypoints));
  for (int i = 0; i < inst->n_bufs; i++)
    candidate_bufs[i].buffer = target_bindings[i];
  for (int i = 0; i < inst->n_entrypoints; i++)
    candidate_entrypoints[i].sink = placed_roots[i];
  PolyModel candidate = *inst;
  candidate.bufs = candidate_bufs;
  candidate.entrypoints = candidate_entrypoints;
  candidate.entry_executables = NULL;
  candidate.training.vag = NULL;
  candidate.training.train = NULL;
  if (model_prepare_residency_roots(&candidate, &prepared_roots) != 0) goto cleanup;

  /* Prepare every target residency before publishing a new binding/root set.
   * Aliases share one target UOp and are migrated exactly once. */
  for (int i = 0; i < inst->n_bufs; i++) {
    int alias = -1;
    for (int j = 0; j < i; j++)
      if (target_bindings[j] == target_bindings[i]) {
        alias = j;
        break;
      }
    if (alias >= 0) continue;

    PolyUOp *old = inst->bufs[i].buffer;
    PolyUOp *target = target_bindings[i];
    PolyUOp *device_uop = poly_uop_device_uop_cached(inst->ctx, target, NULL);
    PolyDevice backend = poly_uop_device_from_device_uop(device_uop);
    size_t nbytes = named_buf_nbytes(&inst->bufs[i]);
    if (nbytes > 0 && target != old) {
      if (poly_buffer_ensure_device_allocated(inst->ctx, target, backend) != 0 ||
          model_copy_binding(inst->ctx, target, old, nbytes) != 0)
        goto cleanup_residencies;
    }
    if (nbytes > 0 && inst->bufs[i].role != POLY_ROLE_OUTPUT &&
        poly_buffer_ensure_device_current(inst->ctx, target, backend) != 0)
      goto cleanup_residencies;
  }

  for (int i = 0; i < inst->n_bufs; i++) {
    inst->bufs[i].buffer = target_bindings[i];
  }
  for (int i = 0; i < inst->n_entrypoints; i++)
    inst->entrypoints[i].sink = placed_roots[i];
  if (set_preferred) poly_ctx_set_preferred_device(inst->ctx, preferred);

  entry_executables_clear(inst);
  vag_free(inst->training.vag, inst->n_params);
  inst->training.vag = NULL;
  train_free(inst->training.train, inst->n_params);
  inst->training.train = NULL;
  model_publish_residency_roots(inst, &prepared_roots);
  rc = 0;
  goto cleanup;

cleanup_residencies:
  model_discard_candidate_residencies(inst, target_bindings, target_existed, inst->n_bufs);
cleanup:
  model_discard_prepared_residency_roots(inst->ctx, &prepared_roots);
  free(candidate_entrypoints);
  free(candidate_bufs);
  free(target_existed);
  return rc;
}

static int model_place_uniform_device(PolyModel *inst, PolyUOp *device_uop, bool set_preferred) {
  PolyDevice device = poly_uop_device_from_device_uop(device_uop);
  if (!inst || !inst->ctx || inst->n_bufs <= 0 || inst->n_entrypoints <= 0 ||
      !poly_device_can_execute(device))
    return -1;

  size_t nb = (size_t)(unsigned)inst->n_bufs;
  size_t ne = (size_t)(unsigned)inst->n_entrypoints;
  PolyUOp **logical_roots = calloc(ne, sizeof(*logical_roots));
  PolyUOp **bound_roots = calloc(ne, sizeof(*bound_roots));
  PolyUOp **placed_roots = calloc(ne, sizeof(*placed_roots));
  PolyUOp **logical_bindings = calloc(nb, sizeof(*logical_bindings));
  PolyUOp **target_bindings = calloc(nb, sizeof(*target_bindings));
  int rc = -1;
  if (!logical_roots || !bound_roots || !placed_roots || !logical_bindings || !target_bindings)
    goto cleanup;

  for (int i = 0; i < inst->n_entrypoints; i++)
    logical_roots[i] = inst->entrypoints[i].logical_sink;
  if (model_bind_named_values(inst, logical_roots, inst->n_entrypoints, bound_roots) != 0)
    goto cleanup;
  for (int i = 0; i < inst->n_bufs; i++) {
    logical_bindings[i] = inst->bufs[i].logical_buffer;
    target_bindings[i] = model_binding_on_device_uop(inst->ctx, logical_bindings[i], device_uop);
    if (!target_bindings[i]) goto cleanup;
  }

  if (poly_place_roots(
          inst->ctx, bound_roots, inst->n_entrypoints, logical_bindings, target_bindings,
          inst->n_bufs, placed_roots
      ) != 0)
    goto cleanup;

  rc = model_publish_placement(inst, target_bindings, placed_roots, set_preferred, device);
cleanup:
  free(target_bindings);
  free(logical_bindings);
  free(placed_roots);
  free(bound_roots);
  free(logical_roots);
  return rc;
}

static int poly_model_set_device_map_impl(
    PolyModel *inst,
    const PolyModelDeviceMapEntry *entries,
    int n_entries
) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !inst->has_portable_source || !inst->ctx ||
      !entries || n_entries <= 0 || n_entries != inst->n_modules || !inst->modules)
    return -1;

  size_t nb = (size_t)(unsigned)inst->n_bufs;
  size_t ne = (size_t)(unsigned)inst->n_entrypoints;
  size_t nm = (size_t)(unsigned)inst->n_modules;
  int n_place_nodes = inst->n_entrypoints;
  for (int i = 0; i < inst->n_modules; i++)
    n_place_nodes += 1 + inst->modules[i].n_inputs;
  PolyUOp **placement_inputs = calloc((size_t)n_place_nodes, sizeof(*placement_inputs));
  PolyUOp **placement_values = calloc((size_t)n_place_nodes, sizeof(*placement_values));
  PolyUOp **logical_roots = calloc(ne, sizeof(*logical_roots));
  PolyUOp **placed_roots = calloc(ne, sizeof(*placed_roots));
  PolyUOp **logical_bindings = calloc(nb, sizeof(*logical_bindings));
  PolyUOp **target_bindings = calloc(nb, sizeof(*target_bindings));
  PolyPlaceModule *modules = calloc(nm, sizeof(*modules));
  uint8_t *entry_used = calloc(nm, sizeof(*entry_used));
  int rc = -1;
  if (!placement_inputs || !placement_values || !logical_roots || !placed_roots ||
      !logical_bindings || !target_bindings || !modules || !entry_used)
    goto cleanup;

  int place_off = 0;
  for (int i = 0; i < inst->n_entrypoints; i++)
    placement_inputs[place_off++] = inst->entrypoints[i].logical_sink;
  for (int i = 0; i < inst->n_modules; i++) {
    placement_inputs[place_off++] = inst->modules[i].logical_output;
    for (int j = 0; j < inst->modules[i].n_inputs; j++)
      placement_inputs[place_off++] = inst->modules[i].logical_inputs[j];
  }
  if (model_bind_named_values(inst, placement_inputs, n_place_nodes, placement_values) != 0)
    goto cleanup;
  place_off = 0;
  for (int i = 0; i < inst->n_entrypoints; i++)
    logical_roots[i] = placement_values[place_off++];
  for (int i = 0; i < inst->n_bufs; i++)
    logical_bindings[i] = inst->bufs[i].logical_buffer;

  for (int i = 0; i < inst->n_modules; i++) {
    int found = -1;
    for (int j = 0; j < n_entries; j++) {
      if (!entries[j].module || !entries[j].device ||
          strcmp(entries[j].module, inst->modules[i].name) != 0)
        continue;
      if (found >= 0 || entry_used[j]) goto cleanup;
      found = j;
    }
    if (found < 0) goto cleanup;
    entry_used[found] = 1;
    PolyUOp *module_output = placement_values[place_off++];
    PolyUOp **module_inputs = &placement_values[place_off];
    place_off += inst->modules[i].n_inputs;
    modules[i] = (PolyPlaceModule){
        .name = inst->modules[i].name,
        .output = module_output,
        .inputs = module_inputs,
        .n_inputs = inst->modules[i].n_inputs,
        .device = poly_device_uop_from_name(inst->ctx, entries[found].device),
    };
    if (!modules[i].device) goto cleanup;
  }
  for (int i = 0; i < n_entries; i++)
    if (!entry_used[i]) goto cleanup;

  if (poly_place_module_map(
          inst->ctx, logical_roots, inst->n_entrypoints, logical_bindings, inst->n_bufs, modules,
          inst->n_modules, target_bindings, placed_roots
      ) != 0)
    goto cleanup;

  rc = model_publish_placement(inst, target_bindings, placed_roots, false, POLY_DEVICE_AUTO);

cleanup:
  free(placement_values);
  free(placement_inputs);
  free(entry_used);
  free(modules);
  free(target_bindings);
  free(logical_bindings);
  free(placed_roots);
  free(logical_roots);
  return rc;
}

static int poly_model_set_device_map_arrays_impl(
    PolyModel *inst,
    const char **modules,
    const char **devices,
    int n_entries
) {
  if (!inst || !modules || !devices || n_entries <= 0) return -1;
  PolyModelDeviceMapEntry *entries = calloc((size_t)n_entries, sizeof(PolyModelDeviceMapEntry));
  if (!entries) return -1;
  for (int i = 0; i < n_entries; i++)
    entries[i] = (PolyModelDeviceMapEntry){.module = modules[i], .device = devices[i]};
  int rc = poly_model_set_device_map_impl(inst, entries, n_entries);
  free(entries);
  return rc;
}

static int model_set_device_uop(PolyModel *inst, PolyUOp *device) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !inst->has_portable_source) return -1;
  if (!device || !poly_uop_explicit_devices_supported(inst->ctx, device)) return -1;
  PolyDevice resolved = poly_uop_device_from_device_uop(device);

  /* Validate: backend must exist for this build */
  const PolyBackendDesc *backend = poly_backend_get(resolved);
  if (!backend || !poly_device_can_execute(resolved)) {
    fprintf(stderr, "poly_model_set_device_impl: unsupported device %d\n", resolved);
    return -1;
  }

#ifdef POLY_HAS_CUDA
  if (resolved == POLY_DEVICE_CUDA && !poly_cuda_available()) {
    fprintf(stderr, "poly_model_set_device_impl: CUDA not available\n");
    return -1;
  }
#endif
#ifdef POLY_HAS_HIP
  if (resolved == POLY_DEVICE_HIP && !poly_hip_available()) {
    fprintf(stderr, "poly_model_set_device_impl: HIP not available\n");
    return -1;
  }
#endif

  if (model_place_uniform_device(inst, device, true) != 0) {
    fprintf(stderr, "poly_model_set_device_impl: placement failed for device %d\n", resolved);
    return -1;
  }
  return 0;
}

static int poly_model_set_device_impl(PolyModel *inst, PolyDevice device) {
  if (!inst || !inst->ctx) return -1;
  /* AUTO uses the validated Tensor default, not a parsed environment identity. */
  if (device == POLY_DEVICE_AUTO) device = poly_ctx_get_preferred_device(inst->ctx);
  if (device == POLY_DEVICE_AUTO) device = poly_device_default();
  return model_set_device_uop(inst, poly_device_uop(inst->ctx, device));
}

static int poly_model_set_device_name_impl(PolyModel *inst, const char *device) {
  if (!inst || !inst->ctx || !device || !device[0]) return -1;
  /* Match module-map identity/admission; never erase ordinals into backend IDs. */
  return model_set_device_uop(inst, poly_device_uop_from_name(inst->ctx, device));
}

/* Generic entrypoint execution */

static bool entrypoint_accepts_input(
    const PolyModel *inst,
    const RuntimeEntrypoint *entry,
    const char *name
) {
  if (!inst || !entry || !name) return false;
  for (int i = 0; i < entry->n_inputs; i++)
    if (entry->inputs[i] && strcmp(entry->inputs[i], name) == 0) return true;
  if (entry->n_inputs > 0) return false;

  /* Legacy ctx-built models sometimes carry no per-entrypoint input list.
   * Keep the boundary strict by falling back only to binding roles, never to
   * arbitrary name acceptance. */
  int bi = find_buf_by_name(inst, name);
  return bi >= 0 &&
         (inst->bufs[bi].role == POLY_ROLE_INPUT || inst->bufs[bi].role == POLY_ROLE_TARGET);
}

/* Model's approved opaque invocation boundary: fresh BUFFER owners, not lazy
 * edges back into mutable Model state. Copy STOREs use the same operation as
 * pinned UOp.clone (uop/ops.py:841-845) and the existing LINEAR executor. */
static PolyTensor *model_result_storage(
    PolyCtx *ctx,
    const NamedBuf *binding,
    const int64_t *shape
) {
  PolyTensor *t = poly_tensor_empty(
      ctx, binding->buffer->dtype, shape, binding->ndim, poly_uop_device(binding->buffer)
  );
  if (t && poly_tensor_set_logical_policy(ctx, t, POLY_LOGICAL_NEVER) != 0) {
    poly_tensor_release(t);
    return NULL;
  }
  return t;
}

static int model_run_copies(PolyCtx *ctx, PolyUOp **stores, int n) {
  if (!n) return 0;
  PolyUOp *sink = poly_uop_sink_n(ctx, stores, n);
  return sink ? poly_realize_sink(ctx, sink) : -1;
}

typedef struct {
  int64_t (*shapes)[POLY_IR_MAX_DIMS];
  PolyVarBinding *vars;
  int n_vars;
} ModelInvocation;

static bool model_same_var(PolyUOp *a, PolyUOp *b) {
  const char *an = poly_uop_expr(a), *bn = poly_uop_expr(b);
  return a == b || (an && bn && strcmp(an, bn) == 0);
}

static bool model_bound_dim(
    PolyCtx *ctx,
    PolyUOp *dim,
    const ModelInvocation *inv,
    int64_t *value
) {
  if (poly_uop_const_i64(dim, value) == 0) return true;
  int n = 0, count = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, dim, &n);
  PolyUOp **from = n > 0 ? calloc((size_t)n, sizeof(*from)) : NULL;
  PolyUOp **to = n > 0 ? calloc((size_t)n, sizeof(*to)) : NULL;
  bool ok = topo && from && to;
  for (int i = 0; ok && i < n; i++) {
    PolyUOp *var = poly_uop_unbind_var(topo[i]);
    if (!var) continue;
    int found = -1;
    for (int j = 0; j < inv->n_vars; j++)
      if (model_same_var(var, inv->vars[j].var)) found = j;
    if (found < 0) {
      ok = false;
      break;
    }
    from[count] = topo[i];
    to[count] = poly_uop0(ctx, POLY_OP_CONST, topo[i]->dtype, poly_arg_int(inv->vars[found].value));
    if (!to[count++]) ok = false;
  }
  PolyUOp *bound = NULL;
  if (ok) ok = poly_uop_substitute_many(ctx, &dim, 1, from, to, count, &bound) == 0;
  if (ok) {
    /* Use the core's symbolic constant folding, not a Model expression evaluator. */
    bound = poly_graph_rewrite(ctx, bound, poly_symbolic());
    if (bound && bound->op == POLY_OP_CONST && bound->arg.kind == POLY_ARG_BOOL) {
      *value = bound->arg.b;
      ok = true;
    } else
      ok = poly_uop_const_i64(bound, value) == 0;
  }
  free(to);
  free(from);
  poly_uop_toposort_free(topo);
  return ok;
}

static void model_invocation_free(ModelInvocation *inv) {
  free(inv->shapes);
  free(inv->vars);
}

static void model_admission_error(
    PolyModel *inst,
    const RuntimeEntrypoint *entry,
    const ModelInvocation *inv,
    const char *reason
) {
  char values[192] = {0};
  size_t used = 0;
  for (int i = 0; i < inst->n_controls; i++) {
    const PolyIrControl *c = &inst->controls[i];
    if (strcmp(c->entrypoint, entry->name)) continue;
    for (int j = 0; j < inv->n_vars && used < sizeof(values) - 1; j++)
      if (model_same_var(c->variable, inv->vars[j].var)) {
        int n = snprintf(
            values + used, sizeof(values) - used, "%s%s=%lld", used ? ", " : "", c->name,
            (long long)inv->vars[j].value
        );
        if (n > 0)
          used += (size_t)n < sizeof(values) - used ? (size_t)n : sizeof(values) - used - 1;
      }
  }
  for (int i = 0; i < entry->n_inputs && used < sizeof(values) - 1; i++) {
    int bi = find_buf_by_name(inst, entry->inputs[i]);
    if (bi < 0 || !inst->bufs[bi].dynamic) continue;
    for (int axis = 0; axis < inst->bufs[bi].ndim && used < sizeof(values) - 1; axis++) {
      if (model_signature_dim(inst->ctx, &inst->bufs[bi], axis)->op == POLY_OP_CONST) continue;
      int n = snprintf(
          values + used, sizeof(values) - used, "%s%s[%d]=%lld", used ? ", " : "", entry->inputs[i],
          axis, (long long)inv->shapes[bi][axis]
      );
      if (n > 0) used += (size_t)n < sizeof(values) - used ? (size_t)n : sizeof(values) - used - 1;
    }
  }
  poly_model_set_error(
      inst, POLY_STATUS_INVALID, __func__, "entrypoint '%s': %s (%s)", entry->name, reason, values
  );
}

static void model_publish_invocation(PolyModel *inst, const ModelInvocation *inv) {
  for (int i = 0; i < inst->n_bufs; i++)
    if (inst->bufs[i].dynamic)
      memcpy(inst->bufs[i].current_shape, inv->shapes[i], sizeof(inst->bufs[i].current_shape));
}

/* DType.name is a renderer spelling (float/long), not the binding vocabulary. */
static const char *model_dtype_name(PolyDType dtype, char *name) {
  if (poly_dtype_eq(dtype, POLY_BFLOAT16)) return "bfloat16";
  if (poly_dtype_is_weak(dtype) || poly_dtype_is_fp8(dtype) || poly_dtype_is_bool(dtype))
    return poly_dtype_name(dtype);
  if (!poly_dtype_is_int(dtype) && !poly_dtype_is_float(dtype)) return poly_dtype_name(dtype);
  snprintf(
      name, 32, "%s%d",
      poly_dtype_is_float(dtype)      ? "float"
      : poly_dtype_is_unsigned(dtype) ? "uint"
                                      : "int",
      dtype.bitsize
  );
  return name;
}

static int model_check_requirements(
    PolyModel *inst,
    const RuntimeEntrypoint *entry,
    PolyIOBinding *io,
    int n_io
) {
  for (int i = 0; i < inst->n_requirements; i++) {
    if (strcmp(entry->name, inst->requirements[i].entrypoint)) continue;
    PolyModel *check = inst->predicates[i];
    RuntimeEntrypoint *ce = &check->entrypoints[0];
    PolyIOBinding *inputs = calloc((size_t)(ce->n_inputs ? ce->n_inputs : 1), sizeof(*inputs));
    if (!inputs) return -1;
    for (int j = 0; j < ce->n_inputs; j++) {
      for (int k = 0; k < n_io; k++)
        if (!strcmp(ce->inputs[j], io[k].name)) inputs[j] = io[k];
      /* Processor metadata is already on the host. Do not silently add a GPU
       * readback to the admission path for a device-resident Tensor binding. */
      if (!inputs[j].data || inputs[j].tensor) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "checked input '%s' requires host data, not a Tensor binding", ce->inputs[j]
        );
        free(inputs);
        return -1;
      }
    }
    int rc = poly_model_call_impl(check, ce->name, inputs, ce->n_inputs);
    free(inputs);
    bool accepted = false;
    const char *operation = "predicate call failed";
    if (!rc) {
      operation = "predicate output readback failed";
      rc = poly_model_read_buf_impl(
          check, find_buf_by_name(check, ce->outputs[0]), &accepted, sizeof(accepted)
      );
    }
    if (rc) {
      PolyDiagnostic error_record;
      const PolyDiagnostic *error =
          poly_model_error_copy(check, &error_record, sizeof(error_record)) >= 0 ? &error_record
                                                                                 : NULL;
      poly_model_set_error(
          inst, POLY_STATUS_ERROR, __func__, "input check execution failed for '%s': %s",
          entry->name, error->message[0] ? error->message : operation
      );
      return -1;
    }
    if (!accepted) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "%s", inst->requirements[i].message
      );
      return -1;
    }
  }
  return 0;
}

static int bind_model_io(
    PolyModel *inst,
    const RuntimeEntrypoint *entry,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    ModelInvocation *inv
) {
  if (!inst || !inst->ctx || !entry || n_io < 0 || (n_io > 0 && !io)) return -1;
  if (inst->ctx->tensor_capture) return -1;
  inv->shapes = calloc((size_t)(inst->n_bufs ? inst->n_bufs : 1), sizeof(*inv->shapes));
  if (n_controls < 0 || (n_controls && !controls)) return -1;
  inv->vars = calloc((size_t)n_io * POLY_IR_MAX_DIMS + (size_t)n_controls + 1, sizeof(*inv->vars));
  if (!inv->shapes || !inv->vars) return -1;
  /* Validate controls before any input upload or state write. BIND samples
   * are not substituted into the graph: these values feed PolyVarBinding. */
  for (int i = 0; i < inst->n_controls; i++) {
    const PolyIrControl *c = &inst->controls[i];
    if (strcmp(c->entrypoint, entry->name)) continue;
    int found = -1;
    for (int j = 0; j < n_controls; j++) {
      if (!controls[j].name || strcmp(c->name, controls[j].name)) continue;
      if (found >= 0) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "duplicate control '%s'", c->name
        );
        return -1;
      }
      found = j;
    }
    if (found < 0) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "missing control '%s' for '%s'", c->name, entry->name
      );
      return -1;
    }
    int64_t lo, hi, value = controls[found].value;
    poly_uop_minmax(inst->ctx, c->variable, &lo, &hi);
    const PolyParamArg *arg = c->variable->arg.param;
    if (value < lo || value > hi ||
        (arg->has_multiple_of && (arg->multiple_of <= 0 || value % arg->multiple_of != 0))) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__, "control '%s' is outside its declared bounds",
          c->name
      );
      return -1;
    }
    inv->vars[inv->n_vars++] = (PolyVarBinding){c->variable, value};
  }
  if (inv->n_vars != n_controls) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "unknown control for '%s'", entry->name
    );
    return -1;
  }
  for (int i = 0; i < inst->n_bufs; i++)
    memcpy(
        inv->shapes[i], inst->bufs[i].dynamic ? inst->bufs[i].current_shape : inst->bufs[i].shape,
        sizeof(*inv->shapes)
    );

  /* Pinned TinyJit records an exact ordered input signature and rejects a
   * replay whose names or input graph/shape differs (engine/jit.py:228-246,
   * 303-309).  Validate the complete Model signature before any write so
   * omitted or duplicate rows cannot reuse stale bytes. */
  if (entry->n_inputs > 0) {
    for (int required = 0; required < entry->n_inputs; required++) {
      int seen = 0;
      for (int i = 0; i < n_io; i++)
        if (io[i].name && strcmp(io[i].name, entry->inputs[required]) == 0 &&
            (io[i].data || io[i].tensor))
          seen++;
      if (seen != 1) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "poly_model_call_impl: entrypoint '%s' requires input '%s' exactly once\n", entry->name,
            entry->inputs[required]
        );
        return -1;
      }
    }
  }

  /* Validate the complete call before mutating any Model input. A rejected
   * dtype/length in one row must not leave earlier named inputs partially
   * updated. */
  for (int i = 0; i < n_io; i++) {
    if (!!io[i].data == !!io[i].tensor) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          "poly_model_call_impl: input row %d requires exactly one data/Tensor value\n", i
      );
      return -1;
    }
    if (!io[i].name || !entrypoint_accepts_input(inst, entry, io[i].name)) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          "poly_model_call_impl: '%s' is not an input of entrypoint '%s'\n",
          io[i].name ? io[i].name : "(null)", entry && entry->name ? entry->name : "(null)"
      );
      return -1;
    }
    for (int prior = 0; prior < i; prior++) {
      if (io[prior].name && strcmp(io[prior].name, io[i].name) == 0) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "poly_model_call_impl: duplicate input '%s'\n",
            io[i].name
        );
        return -1;
      }
    }

    int bi = find_buf_by_name(inst, io[i].name);
    if (bi < 0) return -1;
    NamedBuf *b = &inst->bufs[bi];
    if (!io[i].tensor) {
      PolyDType supplied;
      bool valid = poly_dtype_by_id(io[i].dtype_id, &supplied);
      if (!valid || !poly_dtype_eq(supplied, b->buffer->dtype)) {
        char expected[32], received[32];
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "input '%s': expected %s, received %s (dtype id %d)", io[i].name,
            model_dtype_name(b->buffer->dtype, expected),
            valid ? model_dtype_name(supplied, received) : "unknown", io[i].dtype_id
        );
        return -1;
      }
    }
    if ((io[i].tensor && (io[i].shape || io[i].ndim)) || (!io[i].shape && io[i].ndim) ||
        (io[i].shape && (io[i].ndim < 0 || io[i].ndim != b->ndim))) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          "input '%s': expected rank %d; received rank %d or conflicting shape metadata",
          io[i].name, b->ndim, io[i].ndim
      );
      return -1;
    }
    int64_t *shape = inv->shapes[bi];
    memcpy(shape, b->shape, sizeof(b->shape));
    if (io[i].shape) memcpy(shape, io[i].shape, (size_t)b->ndim * sizeof(*shape));
    if (io[i].tensor) {
      PolyTensor *t = io[i].tensor;
      if (t->uop_physical && !poly_dtype_eq(t->uop_physical->dtype, b->buffer->dtype)) {
        char expected[32], received[32];
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "input '%s': expected %s, received %s", io[i].name,
            model_dtype_name(b->buffer->dtype, expected),
            model_dtype_name(t->uop_physical->dtype, received)
        );
        return -1;
      }
      if (inst->ctx->execution_depth || inst->ctx->collecting || inst->ctx->active_jit_capture ||
          t->owner_ctx != inst->ctx || !t->uop_physical ||
          poly_uop_device(t->uop_physical) != poly_uop_device(b->buffer) ||
          !poly_dtype_eq(t->uop_physical->dtype, b->buffer->dtype)) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "input '%s': Tensor belongs to another runtime/device, has no physical root, or "
            "runtime is busy",
            io[i].name
        );
        return -1;
      }
      int rank = poly_uop_ndim(inst->ctx, t->uop_physical);
      if (rank != b->ndim) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "input '%s': expected rank %d, received %d",
            io[i].name, b->ndim, rank
        );
        return -1;
      }
      for (int dim = 0; dim < b->ndim; dim++) {
        PolyUOp *extent = poly_uop_shape_dim(inst->ctx, t->uop_physical, dim);
        if (!extent || extent->op != POLY_OP_CONST || extent->arg.kind != POLY_ARG_INT ||
            extent->arg.i < 0) {
          poly_model_set_error(
              inst, POLY_STATUS_INVALID, __func__,
              "poly_model_call_impl: Tensor '%s' requires the declared fixed shape\n", io[i].name
          );
          return -1;
        }
        shape[dim] = extent->arg.i;
      }
    }
    if (!io[i].tensor && !io[i].shape && b->dynamic) {
      int axis = b->dynamic_axis;
      if (axis < 0) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "input '%s': supply explicit shape for multiple variable axes", io[i].name
        );
        return -1;
      }
      int64_t other_dims[POLY_IR_MAX_DIMS];
      memcpy(other_dims, b->shape, sizeof(other_dims));
      other_dims[axis] = 1;
      int64_t width = poly_shape_numel_checked(other_dims, b->ndim);
      size_t itemsize = poly_dtype_itemsize(b->buffer->dtype);
      if (width <= 0 || !itemsize || (uint64_t)width > SIZE_MAX / itemsize) return -1;
      size_t stride = (size_t)width * itemsize;
      if (io[i].nbytes % stride || io[i].nbytes / stride > INT64_MAX) return -1;
      shape[axis] = (int64_t)(io[i].nbytes / stride);
    }
    for (int d = 0; d < b->ndim; d++) {
      PolyUOp *dim = model_signature_dim(inst->ctx, b, d);
      PolyUOp *var = poly_uop_unbind_var(dim);
      if (!var) {
        if (shape[d] != b->shape[d]) {
          poly_model_set_error(
              inst, POLY_STATUS_INVALID, __func__,
              "input '%s': expected shape[%d]=%lld, received %lld", io[i].name, d,
              (long long)b->shape[d], (long long)shape[d]
          );
          return -1;
        }
        continue;
      }
      if (!poly_uop_bind(inst->ctx, var, shape[d])) {
        int64_t lo, hi;
        poly_uop_minmax(inst->ctx, var, &lo, &hi);
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__,
            "input '%s': shape[%d] must satisfy variable bounds [%lld,%lld], received %lld",
            io[i].name, d, (long long)lo, (long long)hi, (long long)shape[d]
        );
        return -1;
      }
      int found = -1;
      for (int j = 0; j < inv->n_vars; j++)
        if (model_same_var(var, inv->vars[j].var)) found = j;
      if (found >= 0) {
        if (inv->vars[found].var != var || inv->vars[found].value != shape[d]) {
          poly_model_set_error(
              inst, POLY_STATUS_INVALID, __func__,
              "input '%s': shape[%d]=%lld conflicts with shared binding %lld", io[i].name, d,
              (long long)shape[d], (long long)inv->vars[found].value
          );
          return -1;
        }
      } else
        inv->vars[inv->n_vars++] = (PolyVarBinding){var, shape[d]};
    }
    int64_t numel = poly_shape_numel_checked(shape, b->ndim);
    /* Model's current storage/copy path cannot execute empty bindings. Admit
     * this capability before writes, not after earlier inputs were changed. */
    if (numel <= 0) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          "poly_model_call_impl: input '%s' requires nonempty storage\n", io[i].name
      );
      return -1;
    }
    if (io[i].tensor) continue;
    size_t itemsize = poly_dtype_itemsize(b->buffer->dtype);
    if (!itemsize || (uint64_t)numel > SIZE_MAX / itemsize) return -1;
    size_t nbytes = (size_t)numel * itemsize;
    if (io[i].nbytes != nbytes) {
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          "poly_model_call_impl: input '%s' has %zu bytes, expected %zu\n", io[i].name,
          io[i].nbytes, nbytes
      );
      return -1;
    }
  }

  if (entry->view_bounds) {
    int64_t admitted;
    if (!model_bound_dim(inst->ctx, entry->view_bounds, inv, &admitted) || !admitted) {
      model_admission_error(inst, entry, inv, "view bounds failed");
      return -1;
    }
  }
  for (int i = 0; i < entry->n_outputs; i++) {
    int bi = find_buf_by_name(inst, entry->outputs[i]);
    if (bi < 0) return -1;
    NamedBuf *b = &inst->bufs[bi];
    if (!b->dynamic) continue;
    for (int d = 0; d < b->ndim; d++) {
      if (!model_bound_dim(
              inst->ctx, model_signature_dim(inst->ctx, b, d), inv, &inv->shapes[bi][d]
          ) ||
          inv->shapes[bi][d] < 0 || inv->shapes[bi][d] > b->shape[d])
        return -1;
    }
  }
  return model_check_requirements(inst, entry, io, n_io);
}

static bool model_input_needs_snapshot(
    PolyModel *inst,
    PolyTensor *source,
    PolyIOBinding *io,
    int n_io
) {
  PolyUOp *identity = NULL;
  PolyUOp *root = source->uop_physical;
  while (root && root->op == POLY_OP_RESHAPE)
    root = root->src[0];
  if (root && poly_uop_has_buffer_identity(root)) {
    identity = (PolyUOp *)poly_uop_get_buffer_identity(root);
  } else {
    PolyShape shape;
    int64_t numel;
    size_t offset;
    if (!poly_uop_contiguous_view_info(inst->ctx, root, &identity, &shape, &numel, &offset))
      return true;
  }
  PolyBuffer *buffer = poly_buffer_get(inst->ctx, identity);
  if (!buffer || !buffer->valid) return true;
  /* Resolve conflicts against every destination before any host or Tensor
   * input is written. Cross-input swaps and views must see the old values. */
  for (int i = 0; i < n_io; i++) {
    int bi = find_buf_by_name(inst, io[i].name);
    if (poly_buffer_may_alias(buffer, poly_buffer_get(inst->ctx, inst->bufs[bi].buffer)))
      return true;
  }
  return false;
}

static int prepare_model_io(
    PolyModel *inst,
    PolyIOBinding *io,
    int n_io,
    const ModelInvocation *inv
) {
  if (n_io < 0 || (n_io && !io)) return -1;

  /* Snapshot conflicting Tensor inputs before touching any named input,
   * including host rows. Copy disjoint realized inputs straight to their
   * destinations, without an intermediate snapshot. */
  int n_tensors = 0, ret = -1;
  for (int i = 0; i < n_io; i++)
    n_tensors += io[i].tensor != NULL;
  PolyTensor **snapshots = n_io ? calloc((size_t)n_io, sizeof(*snapshots)) : NULL;
  PolyUOp **stores = n_io ? calloc((size_t)n_io, sizeof(*stores)) : NULL;
  PolyTensor **sources = n_tensors ? calloc((size_t)n_tensors, 2 * sizeof(*sources)) : NULL;
  if ((n_io && (!snapshots || !stores)) || (n_tensors && !sources)) goto cleanup;
  int ti = 0;
  for (int i = 0; i < n_io; i++)
    if (io[i].tensor) sources[ti++] = io[i].tensor;
  /* Publish normal Tensor realization replacements first. Feeding pending
   * AFTER effects straight into an effect SINK would replay them on a later
   * call/read of the same input (Tensor.realize, tensor.py:419-424). */
  if (n_tensors && poly_realize_tensors(inst->ctx, sources, n_tensors, sources + n_tensors) != 0)
    goto cleanup;
  ti = 0;
  for (int i = 0; i < n_io; i++) {
    if (!io[i].tensor) continue;
    if (!model_input_needs_snapshot(inst, io[i].tensor, io, n_io)) continue;
    int bi = find_buf_by_name(inst, io[i].name);
    NamedBuf *b = &inst->bufs[bi];
    snapshots[i] = model_result_storage(inst->ctx, b, inv->shapes[bi]);
    if (!snapshots[i]) goto cleanup;
    stores[ti] =
        poly_uop_store_val(inst->ctx, snapshots[i]->uop_physical, io[i].tensor->uop_physical);
    if (!stores[ti++]) goto cleanup;
  }
  if (model_run_copies(inst->ctx, stores, ti) != 0) goto cleanup;
  ti = 0;
  for (int i = 0; i < n_io; i++) {
    if (!io[i].tensor) continue;
    int bi = find_buf_by_name(inst, io[i].name);
    NamedBuf *b = &inst->bufs[bi];
    stores[ti] = poly_uop_store_val(
        inst->ctx, model_concrete_view(inst->ctx, b, inv->shapes[bi]),
        snapshots[i] ? snapshots[i]->uop_physical : io[i].tensor->uop_physical
    );
    if (!stores[ti++]) goto cleanup;
  }
  for (int i = 0; i < n_io; i++) {
    if (!io[i].data) continue;
    int bi = find_buf_by_name(inst, io[i].name);
    NamedBuf *b = &inst->bufs[bi];
    if (model_view_is_prefix(b, inv->shapes[bi])) continue;
    snapshots[i] = model_result_storage(inst->ctx, b, inv->shapes[bi]);
    if (!snapshots[i]) goto cleanup;
    const PolyUOp *buffer = poly_uop_get_buffer_identity(snapshots[i]->uop_physical);
    if (!buffer ||
        poly_buffer_write_in_scope(inst->ctx, (PolyUOp *)buffer, io[i].data, io[i].nbytes))
      goto cleanup;
    stores[ti] = poly_uop_store_val(
        inst->ctx, model_concrete_view(inst->ctx, b, inv->shapes[bi]), snapshots[i]->uop_physical
    );
    if (!stores[ti++]) goto cleanup;
  }
  for (int i = 0; i < n_io; i++) {
    if (!io[i].data) continue;
    int bi = find_buf_by_name(inst, io[i].name);
    if (!model_view_is_prefix(&inst->bufs[bi], inv->shapes[bi])) continue;
    size_t nbytes = io[i].nbytes;
    if (poly_buffer_write_in_scope(inst->ctx, inst->bufs[bi].buffer, io[i].data, nbytes) != 0)
      goto cleanup;
  }
  ret = model_run_copies(inst->ctx, stores, ti);
cleanup:
  if (snapshots)
    for (int i = 0; i < n_io; i++)
      poly_tensor_release(snapshots[i]);
  free(snapshots);
  free(stores);
  free(sources);
  return ret;
}

static void model_fail_invocation(PolyModel *inst, PolyUOp *linear, PolyIOBinding *io, int n_io) {
  for (int i = 0; i < n_io; i++) {
    int bi = find_buf_by_name(inst, io[i].name);
    if (bi >= 0) poly_buffer_fail(poly_buffer_get(inst->ctx, inst->bufs[bi].buffer));
  }
  if (linear) poly_fail_linear_outputs(inst->ctx, linear, linear->n_src, NULL, 0);
}

static int model_end_webgpu_batch(
    PolyModel *inst,
    PolyUOp *linear,
    PolyIOBinding *io,
    int n_io,
    int status
) {
#ifdef __EMSCRIPTEN__
  int rc = poly_webgpu_batch_end_in_scope(inst->ctx, status == 0);
  if (status == 0 && rc != 0) {
    /* Delayed validation covers input copies as well as the entrypoint.
     * Do not publish result Tensors or leave potentially unwritten storage
     * readable. Earlier synchronous failures already mark their own prefix. */
    model_fail_invocation(inst, linear, io, n_io);
    return -1;
  }
#else
  (void)inst;
  (void)linear;
  (void)io;
  (void)n_io;
#endif
  return status;
}

static int run_model_sink_bound(
    PolyModel *inst,
    const RuntimeEntrypoint *entry,
    PolyUOp *sink,
    PolyIOBinding *io,
    int n_io,
    PolyLinearEntry *cached_executable,
    const ModelInvocation *inv
) {
  bool timing = poly_debug_at_least(2);
  double t0 = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:model] enter sink=%p n_io=%d device=%s\n", (void *)sink, n_io,
        poly_device_name(poly_ctx_get_preferred_device(inst->ctx))
    );
    fflush(stderr);
  }
#ifdef __EMSCRIPTEN__
  poly_webgpu_batch_begin();
#endif
  if (prepare_model_io(inst, io, n_io, inv) != 0)
    return model_end_webgpu_batch(inst, NULL, io, n_io, -1);
  double t_attach = timing ? poly_now_ms() : 0.0;
  /* Model entrypoints and train/value-grad combined graphs already own
   * their output/effect storage. Skip tensor output allocation, but retain the
   * shared tinygrad-style concrete-buffer -> shaped-PARAM call boundary before
   * rangeify. */
  PolyLinearEntry local = {0};
  PolyLinearEntry *executable =
      cached_executable && cached_executable->linear ? cached_executable : &local;
  if (!executable->linear) {
    PolyVarBinding *var_bindings = NULL;
    int n_var_bindings = 0;
    PolyUOp *linear = poly_linear_effect_sink(inst->ctx, sink, &var_bindings, &n_var_bindings);
    PolyUOp *compiled = linear ? poly_compile_linear(inst->ctx, linear, -1) : NULL;
    if (compiled) {
      PolyLinearEntry built = {compiled, var_bindings, n_var_bindings};
      if (cached_executable) {
        if (model_publish_cached_executable(inst, cached_executable, &built) != 0) {
          cached_executable_clear(&built);
          return model_end_webgpu_batch(inst, NULL, io, n_io, -1);
        }
        executable = cached_executable;
      } else {
        local = built;
      }
    } else {
      free(var_bindings);
    }
  }
  double t_sched = timing ? poly_now_ms() : 0.0;
  int ret = -1;
  int n_effective = executable->n_var_bindings;
  PolyVarBinding *effective = calloc((size_t)(n_effective + inv->n_vars + 1), sizeof(*effective));
  if (effective && n_effective)
    memcpy(effective, executable->var_bindings, (size_t)n_effective * sizeof(*effective));
  for (int i = 0; effective && i < inv->n_vars; i++) {
    int j = 0;
    for (; j < n_effective; j++)
      if (model_same_var(effective[j].var, inv->vars[i].var)) break;
    if (j == n_effective) n_effective++;
    effective[j] = inv->vars[i];
  }
  if (executable->linear && effective)
    ret = poly_run_linear(
        inst->ctx, executable->linear, effective, n_effective, NULL, 0, true, true, false
    );
  free(effective);
  ret = model_end_webgpu_batch(inst, executable->linear, io, n_io, ret);
  if (!cached_executable) cached_executable_clear(&local);
  /* Match Tensor's already-backed realization boundary: replay alone does
   * not justify a scan, but a retired storage owner must be reclaimed even
   * when a steady-state Model never allocates again. */
  if (ret == 0 && (inst->ctx->collection_requested || poly_ctx_ir_collection_due(inst->ctx)) &&
      poly_ctx_collect_at_safe_point(inst->ctx) != 0)
    ret = -1;
  if (timing) {
    double t_done = poly_now_ms();
    fprintf(
        stderr,
        "[polygrad:model] input=%.3fms schedule=%.3fms run=%.3fms total=%.3fms "
        "ret=%d cached=%d\n",
        t_attach - t0, t_sched - t_attach, t_done - t_sched, t_done - t0, ret,
        cached_executable && cached_executable->linear
    );
  }
  return ret;
}

static int run_model_sink(
    PolyModel *inst,
    const RuntimeEntrypoint *entry,
    PolyUOp *sink,
    PolyIOBinding *io,
    int n_io,
    PolyLinearEntry *cached_executable
) {
  ModelInvocation inv = {0};
  int ret = bind_model_io(inst, entry, io, n_io, NULL, 0, &inv);
  if (ret == 0) ret = run_model_sink_bound(inst, entry, sink, io, n_io, cached_executable, &inv);
  if (ret == 0) model_publish_invocation(inst, &inv);
  model_invocation_free(&inv);
  return ret;
}

static int poly_model_call_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io
) {
  return poly_model_call_with_controls_impl(inst, entrypoint, io, n_io, NULL, 0);
}

static int model_call_collect(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    void **outputs,
    size_t *sizes,
    int n_outputs
) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !entrypoint || inst->ctx->execution_depth ||
      inst->ctx->collecting || inst->ctx->active_jit_capture)
    return -1;
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
  if (!model_weights_ready(inst)) return -1;

  int ep_idx = find_entrypoint(inst, entrypoint);
  if (ep_idx < 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "no '%s' entrypoint", entrypoint);
    return -1;
  }

  PolyUOp *sink = inst->entrypoints[ep_idx].sink;
  PolyLinearEntry *cached_executable =
      inst->entry_executables ? &inst->entry_executables[ep_idx] : NULL;
  ModelInvocation inv = {0};
  const RuntimeEntrypoint *entry = &inst->entrypoints[ep_idx];
  if (outputs && entry->n_outputs != n_outputs) return -1;
  int *indices = NULL;
  PolyUOp **buffers = NULL;
  bool prefix = true;
  bool executed = false;
  int rc = bind_model_io(inst, entry, io, n_io, controls, n_controls, &inv);
  if (rc == 0 && outputs) {
    indices = calloc((size_t)(n_outputs ? n_outputs : 1), sizeof(*indices));
    buffers = calloc((size_t)(n_outputs ? n_outputs : 1), sizeof(*buffers));
    if (!indices || !buffers) rc = -1;
    for (int i = 0; !rc && i < n_outputs; i++) {
      int bi = find_buf_by_name(inst, entry->outputs[i]);
      if (bi < 0) {
        rc = -1;
        break;
      }
      NamedBuf *b = &inst->bufs[bi];
      size_t bytes = poly_dtype_itemsize(b->buffer->dtype);
      if (!bytes) {
        rc = -1;
        break;
      }
      for (int d = 0; d < b->ndim; d++) {
        int64_t dim = inv.shapes[bi][d];
        if (dim < 0 || (dim && bytes > SIZE_MAX / (uint64_t)dim)) {
          rc = -1;
          break;
        }
        bytes *= (size_t)dim;
      }
      if (rc) break;
      sizes[i] = bytes;
      outputs[i] = malloc(bytes ? bytes : 1);
      if (!outputs[i]) {
        rc = -1;
        break;
      }
      indices[i] = bi;
      buffers[i] = b->buffer;
      if (b->dynamic && !model_view_is_prefix(b, inv.shapes[bi])) prefix = false;
    }
  }
  if (rc == 0) {
    if (entry->writes_state) model_mutated(inst, entry->writes_transient);
#ifdef __EMSCRIPTEN__
    if (outputs && prefix) poly_webgpu_batch_begin();
#endif
    rc = run_model_sink_bound(inst, entry, sink, io, n_io, cached_executable, &inv);
    if (outputs && prefix) {
      int execution = rc;
      if (!rc) {
        rc = poly_buffer_read_many_checked(
            inst->ctx, buffers, outputs, sizes, n_outputs, &execution
        );
        if (execution) {
          model_fail_invocation(
              inst, cached_executable ? cached_executable->linear : NULL, io, n_io
          );
          rc = -1;
        }
      } else {
        model_end_webgpu_batch(
            inst, cached_executable ? cached_executable->linear : NULL, io, n_io, rc
        );
      }
      if (!execution) {
        model_publish_invocation(inst, &inv);
        executed = true;
      }
    } else if (!rc) {
      model_publish_invocation(inst, &inv);
      executed = true;
      // Non-prefix dynamic views need the existing packing schedule. Finish
      // execution first so packing/transport failures cannot undo its commit.
      if (outputs) rc = poly_model_read_bufs_impl(inst, indices, outputs, sizes, n_outputs);
    }
  }
  free(buffers);
  free(indices);
  model_invocation_free(&inv);
  if (rc) {
    /* A committed invocation stays completed even if later packing/readback
     * fails. Publish this after collection: WebGPU joins deferred execution
     * there, and packing may itself execute a separate copy schedule. */
    if (executed) poly_error_outcome(inst->ctx, 3);
    if (inst->last_error.severity != 2)
      poly_model_set_error(
          inst, POLY_STATUS_INVALID, __func__,
          executed ? "entrypoint '%s' output read failed after successful execution"
                   : "entrypoint '%s' execution failed",
          entrypoint
      );
  }
  return rc;
}

static int poly_model_call_with_controls_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls
) {
  return model_call_collect(inst, entrypoint, io, n_io, controls, n_controls, NULL, NULL, 0);
}

static int poly_model_call_read_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    void **outputs,
    size_t *sizes,
    int n_outputs
) {
  if (n_outputs < 0 || !outputs || !sizes) return -1;
  for (int i = 0; i < n_outputs; i++) {
    outputs[i] = NULL;
    sizes[i] = 0;
  }
  int rc = model_call_collect(
      inst, entrypoint, io, n_io, controls, n_controls, outputs, sizes, n_outputs
  );
  if (rc)
    for (int i = 0; i < n_outputs; i++) {
      free(outputs[i]);
      outputs[i] = NULL;
      sizes[i] = 0;
    }
  return rc;
}

static int poly_model_call_tensors_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    PolyTensor **outputs,
    int n_outputs
) {
  return poly_model_call_tensors_with_controls_impl(
      inst, entrypoint, io, n_io, NULL, 0, outputs, n_outputs
  );
}

static int poly_model_call_tensors_with_controls_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    PolyTensor **outputs,
    int n_outputs
) {
  if (n_outputs < 0 || (n_outputs && !outputs)) return -1;
  for (int i = 0; i < n_outputs; i++)
    outputs[i] = NULL;
  if (!inst || inst->stage != POLY_MODEL_BUILT || !entrypoint || inst->ctx->execution_depth ||
      inst->ctx->collecting || inst->ctx->active_jit_capture)
    return -1;
  int ep = find_entrypoint(inst, entrypoint);
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
  if (!model_weights_ready(inst)) return -1;
  if (ep < 0 || inst->entrypoints[ep].n_outputs != n_outputs) return -1;
  if (inst->ctx->tensor_capture)
    return model_capture_call(inst, ep, io, n_io, n_controls, outputs, n_outputs);
  ModelInvocation inv = {0};
  if (bind_model_io(inst, &inst->entrypoints[ep], io, n_io, controls, n_controls, &inv) != 0) {
    model_invocation_free(&inv);
    return -1;
  }
  PolyTensor **result = calloc((size_t)(n_outputs ? n_outputs : 1), sizeof(*result));
  PolyUOp **stores = calloc((size_t)(n_outputs ? n_outputs : 1), sizeof(*stores));
  int ret = -1;
  if (!result || !stores) goto cleanup;
  /* Allocate and root every result before execution. Nothing is published to
   * the caller until execution and every output copy have completed. */
  for (int i = 0; i < n_outputs; i++) {
    int bi = find_buf_by_name(inst, inst->entrypoints[ep].outputs[i]);
    if (bi < 0) goto cleanup;
    NamedBuf *b = &inst->bufs[bi];
    result[i] = model_result_storage(inst->ctx, b, inv.shapes[bi]);
    if (!result[i]) goto cleanup;
    stores[i] = poly_uop_store_val(
        inst->ctx, result[i]->uop_physical, model_concrete_view(inst->ctx, b, inv.shapes[bi])
    );
    if (!stores[i]) goto cleanup;
    poly_uop_retain(inst->ctx, stores[i]);
  }
  if (inst->entrypoints[ep].writes_state)
    model_mutated(inst, inst->entrypoints[ep].writes_transient);
#ifdef __EMSCRIPTEN__
  /* One invocation includes binding, compute and owned-result publication. */
  poly_webgpu_batch_begin();
#endif
  int call_status = run_model_sink_bound(
      inst, &inst->entrypoints[ep], inst->entrypoints[ep].sink, io, n_io,
      &inst->entry_executables[ep], &inv
  );
  if (call_status == 0) call_status = model_run_copies(inst->ctx, stores, n_outputs);
  call_status =
      model_end_webgpu_batch(inst, inst->entry_executables[ep].linear, io, n_io, call_status);
  if (call_status != 0) goto cleanup;
  for (int i = 0; i < n_outputs; i++) {
    outputs[i] = result[i];
    result[i] = NULL;
  }
  ret = 0;
  model_publish_invocation(inst, &inv);
cleanup:
  for (int i = 0; i < n_outputs; i++) {
    if (stores && stores[i]) poly_uop_release(inst->ctx, stores[i]);
    if (result) poly_tensor_release(result[i]);
  }
  free(stores);
  free(result);
  model_invocation_free(&inv);
  return ret;
}

int poly_model_entrypoint_count(const PolyModel *inst) {
  return inst && inst->stage == POLY_MODEL_BUILT ? inst->n_entrypoints : 0;
}

const char *poly_model_entrypoint_name(const PolyModel *inst, int entrypoint_index) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || entrypoint_index < 0 ||
      entrypoint_index >= inst->n_entrypoints)
    return NULL;
  return inst->entrypoints[entrypoint_index].name;
}

int poly_model_entrypoint_input_count(const PolyModel *inst, const char *entrypoint) {
  int idx = inst && entrypoint ? find_entrypoint(inst, entrypoint) : -1;
  return idx >= 0 ? inst->entrypoints[idx].n_inputs : -1;
}

const char *poly_model_entrypoint_objective(const PolyModel *model, const char *entrypoint) {
  int idx = model && entrypoint ? find_entrypoint(model, entrypoint) : -1;
  return idx >= 0 ? model->entrypoints[idx].objective : NULL;
}

const char *poly_model_entrypoint_input_name(
    const PolyModel *inst,
    const char *entrypoint,
    int input_index
) {
  int idx = inst && entrypoint ? find_entrypoint(inst, entrypoint) : -1;
  if (idx < 0 || input_index < 0 || input_index >= inst->entrypoints[idx].n_inputs) return NULL;
  return inst->entrypoints[idx].inputs[input_index];
}

int poly_model_entrypoint_output_count(const PolyModel *inst, const char *entrypoint) {
  int idx = inst && entrypoint ? find_entrypoint(inst, entrypoint) : -1;
  return idx >= 0 ? inst->entrypoints[idx].n_outputs : -1;
}

const char *poly_model_entrypoint_output_name(
    const PolyModel *inst,
    const char *entrypoint,
    int output_index
) {
  int idx = inst && entrypoint ? find_entrypoint(inst, entrypoint) : -1;
  if (idx < 0 || output_index < 0 || output_index >= inst->entrypoints[idx].n_outputs) return NULL;
  return inst->entrypoints[idx].outputs[output_index];
}

/* Convenience wrapper */

static int model_classify_effects(PolyModel *inst) {
  /* Inspect portable STORE destinations once; placement does not change the
   * named state identities. Read-only calls do not advance the mutation epoch. */
  for (int i = 0; i < inst->n_entrypoints; i++) {
    RuntimeEntrypoint *e = &inst->entrypoints[i];
    int n = 0;
    PolyUOp **topo =
        poly_uop_toposort_ex_alloc(inst->ctx, e->logical_sink, &n, model_effect_gate, false);
    if (!topo) return -1;
    e->writes_state = e->writes_transient = false;
    e->view_bounds = NULL;
    for (int j = 0; j < n; j++) {
      /* SHRINK records start and size, not an end index. Validate each view
       * against its immediate source shape, including nested movement views.
       * Independent variable bounds cannot prove start+size <= extent. Derive
       * this once on import/build for reads AND writes. Admission precedes any
       * call-side mutation; producer metadata is not a bounds guarantee. */
      PolyUOp *v = topo[j];
      if (v->op == POLY_OP_SHRINK) {
        /* Named binding ranks use the file-format limit; internal tensor
         * views (e.g. bitonic sort stages) use the core's full rank limit. */
        PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
        int rank = v->n_src == 3 ? poly_uop_ndim(inst->ctx, v->src[0]) : -1;
        if (rank < 0 || rank > POLY_MAX_DIMS ||
            poly_uop_as_shape(inst->ctx, v->src[1], starts, POLY_MAX_DIMS) != rank ||
            poly_uop_as_shape(inst->ctx, v->src[2], sizes, POLY_MAX_DIMS) != rank) {
          free(topo);
          return -1;
        }
        PolyUOp *zero = poly_uop_const_int(inst->ctx, 0);
        for (int d = 0; d < rank; d++) {
          PolyUOp *extent = poly_uop_shape_dim(inst->ctx, v->src[0], d);
          PolyUOp *checks[] = {
              poly_uop_ge(inst->ctx, starts[d], zero), poly_uop_ge(inst->ctx, sizes[d], zero),
              poly_uop_le(inst->ctx, starts[d], extent),
              poly_uop_le(inst->ctx, sizes[d], poly_uop_sub(inst->ctx, extent, starts[d]))};
          for (int k = 0; k < 4; k++) {
            if (!checks[k]) {
              free(topo);
              return -1;
            }
            e->view_bounds = e->view_bounds ? poly_uop2(
                                                  inst->ctx, POLY_OP_AND, POLY_BOOL, e->view_bounds,
                                                  checks[k], poly_arg_none()
                                              )
                                            : checks[k];
            if (!e->view_bounds) {
              free(topo);
              return -1;
            }
          }
        }
      }
      if (v->op != POLY_OP_STORE || v->n_src != 2) continue;
      PolyUOp *target = poly_uop_buf_uop(inst->ctx, v->src[0]);
      for (int k = 0; k < inst->n_bufs; k++) {
        NamedBuf *b = &inst->bufs[k];
        if (target != b->logical_buffer) continue;
        e->writes_state |= b->role == POLY_ROLE_PARAM || b->role == POLY_ROLE_AUX;
        e->writes_transient |= (b->flags & POLY_BIND_F_TRANSIENT_ZERO) != 0;
      }
    }
    if (e->view_bounds) {
      e->view_bounds = poly_graph_rewrite(inst->ctx, e->view_bounds, poly_symbolic());
      if (!e->view_bounds) {
        free(topo);
        return -1;
      }
      if (e->view_bounds->op == POLY_OP_CONST && e->view_bounds->arg.kind == POLY_ARG_BOOL &&
          e->view_bounds->arg.b)
        e->view_bounds = NULL;
    }
    free(topo);
  }
  return 0;
}

PolyModelStateVersion poly_model_state_version(const PolyModel *inst) {
  return inst->version;
}
bool poly_model_has_transient(const PolyModel *inst) {
  for (int i = 0; i < inst->n_bufs; i++)
    if (inst->bufs[i].flags & POLY_BIND_F_TRANSIENT_ZERO) return true;
  return false;
}
bool poly_model_is_busy(const PolyModel *inst) {
  return !inst || inst->stage != POLY_MODEL_BUILT || inst->ctx->execution_depth ||
         inst->ctx->collecting || inst->ctx->active_jit_capture;
}
static int poly_model_check_ready_impl(PolyModel *inst) {
  return inst && inst->stage == POLY_MODEL_BUILT && model_weights_ready(inst) ? 0 : -1;
}
int poly_model_control_count(const PolyModel *inst, const char *entrypoint) {
  if (!inst || !entrypoint || find_entrypoint(inst, entrypoint) < 0) return -1;
  int n = 0;
  for (int i = 0; i < inst->n_controls; i++)
    n += !strcmp(inst->controls[i].entrypoint, entrypoint);
  return n;
}
static const PolyIrControl *model_control_at(
    const PolyModel *inst,
    const char *entrypoint,
    int index
) {
  if (!inst || !entrypoint || index < 0) return NULL;
  for (int i = 0; i < inst->n_controls; i++)
    if (!strcmp(inst->controls[i].entrypoint, entrypoint) && index-- == 0)
      return &inst->controls[i];
  return NULL;
}
const char *poly_model_control_name(const PolyModel *inst, const char *entrypoint, int index) {
  const PolyIrControl *c = model_control_at(inst, entrypoint, index);
  return c ? c->name : NULL;
}
int poly_model_control_bounds(
    const PolyModel *inst,
    const char *entrypoint,
    int index,
    int64_t *lower,
    int64_t *upper
) {
  const PolyIrControl *c = model_control_at(inst, entrypoint, index);
  if (!c || !lower || !upper) return -1;
  poly_uop_minmax(inst->ctx, c->variable, lower, upper);
  return 0;
}
static int poly_model_set_metadata_impl(PolyModel *inst, const char *json) {
  if (!inst || (inst->stage != POLY_MODEL_BUILDING && poly_model_is_busy(inst))) return -1;
  cJSON *object = json ? model_parse_metadata_json(json, strlen(json)) : NULL;
  if (json && !cJSON_IsObject(object)) {
    cJSON_Delete(object);
    return -1;
  }
  char *copy = object ? cJSON_PrintUnformatted(object) : NULL;
  cJSON_Delete(object);
  if (json && !copy) return -1;
  free(inst->metadata);
  inst->metadata = copy;
  model_mutated(inst, false);
  return 0;
}
const char *poly_model_metadata(const PolyModel *inst) {
  return inst ? inst->metadata : NULL;
}

/* cJSON stores strings as C strings: reject escaped NUL before decoding, but
 * allow a literal escaped backslash followed by u0000. */
static bool metadata_json_valid(const char *json, size_t length) {
  if (memchr(json, '\0', length)) return false;
  const char *end = json + length;
  for (const char *p = json; p < end; p++) {
    if (*p != '\\') continue;
    p++;
    if (p == end) return false;
    if (*p == 'u' && end - p >= 5 && memcmp(p + 1, "0000", 4) == 0) return false;
  }
  return true;
}

static bool metadata_tree_valid(const cJSON *value) {
  if (cJSON_IsNumber(value) && !isfinite(value->valuedouble)) return false;
  for (const cJSON *child = value->child; child; child = child->next) {
    /* cJSON takes the first duplicate; Python/JS take the last. Compare decoded
     * keys so escaped spellings cannot change an artifact's meaning. */
    if (cJSON_IsObject(value))
      for (const cJSON *other = child->next; other; other = other->next)
        if (!strcmp(child->string, other->string)) return false;
    if (!metadata_tree_valid(child)) return false;
  }
  return true;
}

cJSON *model_parse_metadata_json(const char *json, size_t length) {
  if (!json || !length || !metadata_json_valid(json, length)) return NULL;
  const char *end = NULL;
  cJSON *value = cJSON_ParseWithLengthOpts(json, length, &end, false);
  if (value) {
    while (end < json + length && (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r'))
      end++;
    if (end == json + length && metadata_tree_valid(value)) return value;
  }
  cJSON_Delete(value);
  return NULL;
}

static int poly_model_set_metadata_key_impl(PolyModel *inst, const char *key, const char *json) {
  if (!inst || !key || !*key || (inst->stage != POLY_MODEL_BUILDING && poly_model_is_busy(inst)) ||
      !strcmp(key, "transformer") || !strcmp(key, "polygrad") || !strncmp(key, "polygrad.", 9))
    return -1;
  cJSON *value = json ? model_parse_metadata_json(json, strlen(json)) : NULL;
  if (json && !value) return -1;
  cJSON *object = inst->metadata ? cJSON_Parse(inst->metadata) : cJSON_CreateObject();
  if (!object) {
    cJSON_Delete(value);
    return -1;
  }
  cJSON_DeleteItemFromObjectCaseSensitive(object, key);
  if (value && !cJSON_AddItemToObject(object, key, value)) {
    cJSON_Delete(value);
    cJSON_Delete(object);
    return -1;
  }
  char *copy = cJSON_PrintUnformatted(object);
  cJSON_Delete(object);
  if (!copy) return -1;
  free(inst->metadata);
  inst->metadata = copy;
  return 0;
}

int poly_model_delete_metadata_key(PolyModel *inst, const char *key) {
  return poly_model_set_metadata_key_impl(inst, key, NULL);
}

char *poly_model_get_metadata_key(PolyModel *inst, const char *key) {
  if (!inst || !key || !inst->metadata) return NULL;
  cJSON *object = cJSON_Parse(inst->metadata);
  const cJSON *value = cJSON_GetObjectItemCaseSensitive(object, key);
  char *copy = value ? cJSON_PrintUnformatted(value) : NULL;
  cJSON_Delete(object);
  return copy;
}

static int poly_model_reset_transient_impl(PolyModel *inst) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || inst->ctx->execution_depth ||
      inst->ctx->collecting || inst->ctx->active_jit_capture)
    return -1;
  model_mutated(inst, true);
  for (int i = 0; i < inst->n_bufs; i++) {
    NamedBuf *b = &inst->bufs[i];
    if (!(b->flags & POLY_BIND_F_TRANSIENT_ZERO)) continue;
    size_t bytes = named_buf_nbytes(b);
    void *zero = calloc(1, bytes ? bytes : 1);
    if (!zero) return -1;
    int rc = poly_buffer_write_in_scope(inst->ctx, b->buffer, zero, bytes);
    free(zero);
    if (rc != 0) return rc;
  }
  inst->version.reset = inst->version.transient;
  return 0;
}

static int poly_model_forward_impl(PolyModel *inst, PolyIOBinding *inputs, int n_inputs) {
  return poly_model_call_impl(inst, "forward", inputs, n_inputs);
}

/* Optimizer */

static int poly_model_set_optimizer_impl(
    PolyModel *inst,
    int kind,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay
) {
  return poly_model_set_optimizer_ex_impl(
      inst, kind, lr, beta1, beta2, eps, weight_decay, 0.0f, false, false
  );
}

static int poly_model_set_learning_rate_impl(PolyModel *inst, float lr) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || inst->ctx->execution_depth ||
      inst->ctx->collecting || inst->training.optim.kind == POLY_OPTIM_NONE || !isfinite(lr) ||
      lr < 0 || inst->training.optim.n_groups)
    return -1;
  int bi = find_buf_by_name(inst, "optim.lr");
  if (bi >= 0 && poly_model_write_buf_impl(inst, bi, &lr, sizeof(lr)) != 0) return -1;
  inst->training.optim.lr = lr;
  return 0;
}

static int poly_model_set_optimizer_groups_impl(PolyModel *inst, const char *json) {
  const char *invalid =
      "optimizer groups require a configured optimizer, complete unique parameter membership, "
      "and finite nonnegative rates";
  if (!inst || inst->stage != POLY_MODEL_BUILT || poly_model_is_busy(inst) ||
      inst->training.optim.kind == POLY_OPTIM_NONE || !json || inst->n_params <= 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "%s", invalid);
    return -1;
  }
  OptimState *o = &inst->training.optim;
  cJSON *groups = cJSON_Parse(json);
  int ng = cJSON_GetArraySize(groups), rc = -1;
  int *membership = NULL;
  float *values = NULL;
  if (!cJSON_IsArray(groups) || ng < 1 || ng > inst->n_params) goto done;
  membership = malloc((size_t)inst->n_params * sizeof(*membership));
  values = malloc((size_t)inst->n_params * 2 * sizeof(*values));
  if (!membership || !values) goto done;
  for (int p = 0; p < inst->n_params; p++)
    membership[p] = -1;
  for (int g = 0; g < ng; g++) {
    const cJSON *group = cJSON_GetArrayItem(groups, g);
    if (!cJSON_IsObject(group)) goto done;
    unsigned seen = 0;
    for (const cJSON *f = group->child; f; f = f->next) {
      unsigned bit = !strcmp(f->string, "params")         ? 1
                     : !strcmp(f->string, "lr")           ? 2
                     : !strcmp(f->string, "weight_decay") ? 4
                                                          : 0;
      if (!bit || (seen & bit)) goto done;
      seen |= bit;
    }
    const cJSON *names = cJSON_GetObjectItemCaseSensitive(group, "params");
    if (!cJSON_IsArray(names) || cJSON_GetArraySize(names) < 1) goto done;
    const char *keys[] = {"lr", "weight_decay"};
    float scalar[2];
    for (int j = 0; j < 2; j++) {
      const cJSON *v = cJSON_GetObjectItemCaseSensitive(group, keys[j]);
      double value = v ? v->valuedouble : j ? o->weight_decay : o->lr;
      if ((v && !cJSON_IsNumber(v)) || !isfinite(value) || value < 0 || value > FLT_MAX) goto done;
      scalar[j] = (float)value;
    }
    for (const cJSON *name = names->child; name; name = name->next) {
      if (!cJSON_IsString(name)) goto done;
      int bi = find_buf_by_name(inst, name->valuestring);
      if (bi < 0 || inst->bufs[bi].role != POLY_ROLE_PARAM) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "unknown parameter '%.128s'", name->valuestring
        );
        goto done;
      }
      bool found = false;
      for (int p = 0; p < inst->n_params; p++) {
        if (inst->bufs[inst->param_indices[p]].logical_buffer != inst->bufs[bi].logical_buffer)
          continue;
        if (membership[p] != -1) goto done;
        membership[p] = g;
        values[2 * p] = scalar[0];
        values[2 * p + 1] = scalar[1];
        found = true;
      }
      if (!found) goto done;
    }
  }
  for (int p = 0; p < inst->n_params; p++)
    if (membership[p] < 0) goto done;
  /* Lower group declarations to parameter scalars, not separate optimizers.
   * Regrouping and schedules then leave moments and execution topology intact. */
  if (!o->n_groups && inst->training.train) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__, "enable optimizer groups before training"
    );
    goto done;
  }
  int bi = find_buf_by_name(inst, "optim.groups");
  if (bi >= 0 &&
      poly_model_write_buf_impl(inst, bi, values, (size_t)inst->n_params * 2 * sizeof(*values)) !=
          0)
    goto done;
  free(o->group_values);
  o->group_values = values;
  o->n_groups = ng;
  values = NULL;
  rc = 0;
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
done:
  free(membership);
  free(values);
  cJSON_Delete(groups);
  /* Do not pre-record a fallback: it would hide a later specific validation or
   * driver failure under the first-cause rule. */
  if (rc && inst->last_error.severity != 2)
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "%s", invalid);
  return rc;
}

static int poly_model_set_optimizer_ex_impl(
    PolyModel *inst,
    int kind,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float momentum,
    bool nesterov,
    bool classic
) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !inst->has_portable_source) return -1;
  /* Model's persisted optimizer configuration/state currently represents
   * SGD/Adam/AdamW only. Reject other nn.optim kinds before replacing it. */
  if (kind != POLY_OPTIM_SGD && kind != POLY_OPTIM_ADAM && kind != POLY_OPTIM_ADAMW) return -1;
  if (momentum < 0.0f || !isfinite(lr) || lr < 0) return -1;
  if (kind != POLY_OPTIM_SGD && !poly_optim_validate_betas(inst->ctx, beta1, beta2)) return -1;

  OptimState next = {
      .kind = kind,
      .lr = lr,
      .beta1 = beta1,
      .beta2 = beta2,
      .eps = eps,
      .weight_decay = weight_decay,
      .momentum = momentum,
      .nesterov = nesterov,
      .classic = classic,
      .step = 0,
  };
  PolyModel candidate = *inst;
  candidate.training.optim = next;
  candidate.training.train = NULL;
  ModelResidencyRoots prepared_roots = {0};
  if (model_prepare_residency_roots(&candidate, &prepared_roots) != 0) return -1;

  int lr_index = find_buf_by_name(inst, "optim.lr");
  if (lr_index >= 0 && poly_model_write_buf_impl(inst, lr_index, &lr, sizeof(lr)) != 0) {
    model_discard_prepared_residency_roots(inst->ctx, &prepared_roots);
    return -1;
  }
  TrainState *old_train = inst->training.train;
  free(inst->training.optim.group_values);
  inst->training.optim = next;
  inst->training.train = NULL;
  model_publish_residency_roots(inst, &prepared_roots);
  train_free(old_train, inst->n_params);

  return 0;
}

/* Value and Grad */

/* Compute numel from shape inference. Returns -1 on failure. */
static int64_t uop_numel(PolyCtx *ctx, PolyUOp *u) {
  PolyShape s = poly_uop_max_shape(ctx, u);
  if (s.ndim < 0) {
    if (s.dims) free(s.dims);
    return -1;
  }
  int64_t n = poly_shape_numel(s);
  if (s.dims) free(s.dims);
  return n;
}

/* Build the combined fwd+bwd SINK for value_and_grad (lazy, once). */
/* Autograd differentiates the objective; authored AUX updates remain sibling
 * effects when assembling value/gradient or optimizer execution. */
static PolyUOp *model_sink_with_effects(PolyModel *inst, int ep_index, PolyUOp **stores, int n) {
  PolyUOp *entry = inst->entrypoints[ep_index].sink;
  if (n < 0 || n > UINT16_MAX - entry->n_src) return NULL;
  PolyUOp **roots = calloc((size_t)n + entry->n_src, sizeof(*roots));
  if (!roots) return NULL;
  memcpy(roots, stores, (size_t)n * sizeof(*roots));
  for (int i = 0; i < entry->n_src; i++) {
    PolyUOp *store = entry->src[i];
    if (store->op != POLY_OP_STORE || store->n_src != 2) continue;
    const PolyUOp *target = poly_uop_buf_uop(inst->ctx, store->src[0]);
    for (int j = 0; j < inst->n_bufs; j++)
      if (inst->bufs[j].role == POLY_ROLE_AUX && inst->bufs[j].buffer == target) {
        roots[n++] = store;
        break;
      }
  }
  PolyUOp *sink = poly_uop_sink_n(inst->ctx, roots, n);
  free(roots);
  return sink;
}

static int ensure_vag_graph(PolyModel *inst, int loss_ep_idx) {
  if (inst->training.vag && inst->training.vag->entrypoint_index == loss_ep_idx) return 0;

  RuntimeEntrypoint *ep = &inst->entrypoints[loss_ep_idx];
  const char *objective = ep->objective;
  if (!objective && ep->n_outputs == 1) objective = ep->outputs[0];
  int objective_idx = objective ? find_buf_by_name(inst, objective) : -1;
  /* Low-level IR entrypoints may omit signature rows. Only a single named
   * output STORE is unambiguous; never select the first of several stores. */
  if (!objective && ep->n_outputs == 0 && ep->sink && ep->sink->n_src == 1) {
    PolyUOp *store = ep->sink->src[0];
    const PolyUOp *buffer = store && store->op == POLY_OP_STORE && store->n_src == 2
                                ? poly_uop_get_buffer_identity(store->src[0])
                                : NULL;
    for (int i = 0; buffer && i < inst->n_bufs; i++)
      if (inst->bufs[i].role == POLY_ROLE_OUTPUT && inst->bufs[i].buffer == buffer)
        objective_idx = i;
  }
  PolyUOp *loss_value =
      objective_idx >= 0
          ? entrypoint_store_value(inst->ctx, ep->sink, inst->bufs[objective_idx].buffer)
          : NULL;
  if (!loss_value || uop_numel(inst->ctx, loss_value) != 1 ||
      !poly_dtype_is_float(loss_value->dtype)) {
    fprintf(stderr, "poly_model: entrypoint '%s' needs one declared scalar objective\n", ep->name);
    return -1;
  }

  /* Build param target array: use shaped views (RESHAPE) from the loss graph,
   * not raw BUFFERs. Autograd needs the shaped view to produce correct
   * gradient kernels. Raw BUFFER(N) is flat -- differentiating w.r.t. it
   * loses shape context and produces wrong kernel fusion.
   * Mirrors nn.c:490 pattern (param_bufs vs param_uops). */
  PolyUOp **param_bufs = malloc((size_t)inst->n_params * sizeof(PolyUOp *));
  if (!param_bufs) return -1;

  PolyScratchMark scratch = poly_ctx_scratch_mark(inst->ctx);
  int n_topo = 0;
  PolyUOp **topo = poly_toposort_scratch(inst->ctx, loss_value, &n_topo);
  if (!topo && n_topo != 0) {
    poly_ctx_scratch_rewind(inst->ctx, scratch);
    free(param_bufs);
    return -1;
  }

  for (int i = 0; i < inst->n_params; i++) {
    NamedBuf *pb = &inst->bufs[inst->param_indices[i]];
    PolyUOp *raw_buf = pb->buffer;
    PolyUOp *shaped = NULL;

    /* Find the RESHAPE in the loss graph whose src[0] is this raw buffer
     * and whose shape matches the declared param shape. */
    for (int j = 0; j < n_topo; j++) {
      if (topo[j]->op != POLY_OP_RESHAPE || topo[j]->n_src < 1 || topo[j]->src[0] != raw_buf)
        continue;
      PolyShape rs = poly_uop_max_shape(inst->ctx, topo[j]);
      bool match = (rs.ndim == pb->ndim);
      if (match) {
        for (int d = 0; d < rs.ndim; d++) {
          if (rs.dims[d] != pb->shape[d]) {
            match = false;
            break;
          }
        }
      }
      if (rs.ndim > 0 && rs.dims) free(rs.dims);
      if (match) {
        shaped = topo[j];
        break;
      }
    }
    param_bufs[i] = shaped ? shaped : raw_buf;
  }
  poly_ctx_scratch_rewind(inst->ctx, scratch);

  /* Compute gradients */
  PolyUOp **grads = calloc((size_t)inst->n_params, sizeof(PolyUOp *));
  if (!grads) {
    free(param_bufs);
    return -1;
  }
  if (poly_uop_grad_many(inst->ctx, loss_value, NULL, param_bufs, inst->n_params, grads) != 0) {
    fprintf(stderr, "poly_model: value_and_grad: autograd failed\n");
    free(grads);
    free(param_bufs);
    return -1;
  }

  /* Allocate VagState */
  VagState *vag = calloc(1, sizeof(VagState));
  if (!vag) {
    free(grads);
    free(param_bufs);
    return -1;
  }
  vag->entrypoint_index = loss_ep_idx;
  vag->objective_buffer_index = objective_idx;
  vag->grad_out_bufs = calloc((size_t)inst->n_params, sizeof(PolyUOp *));
  vag->grad_datas = calloc((size_t)inst->n_params, sizeof(float *));
  vag->grad_uops = calloc((size_t)inst->n_params, sizeof(PolyUOp *));
  vag->loss_value = loss_value;

  /* Build output stores: loss + per-param gradients */
  int n_stores = inst->n_params + 1;
  PolyUOp **stores = calloc((size_t)n_stores, sizeof(PolyUOp *));
  if (!stores || (inst->n_params && (!vag->grad_out_bufs || !vag->grad_datas || !vag->grad_uops))) {
    free(stores);
    free(grads);
    free(param_bufs);
    vag_free(vag, inst->n_params);
    return -1;
  }

  /* The C diagnostic ABI returns floats. Cast diagnostics in the core graph;
   * never reinterpret narrower/wider loss or gradient storage as host F32. */
  vag->loss_out_buf = model_new_buffer(inst->ctx, POLY_FLOAT32, 1, loss_value);

  PolyUOp *loss_flat = loss_value;
  if (uop_numel(inst->ctx, loss_value) != 1) {
    int64_t one_shape[1] = {1};
    loss_flat = poly_uop_reshape(inst->ctx, loss_value, one_shape, 1);
  }
  stores[0] = poly_uop_store_val(
      inst->ctx, vag->loss_out_buf, poly_uop_cast(inst->ctx, loss_flat, POLY_FLOAT32)
  );

  /* Save raw gradient UOps for optimizer graph construction */
  for (int i = 0; i < inst->n_params; i++)
    vag->grad_uops[i] = grads[i];

  /* Gradient output buffers */
  for (int i = 0; i < inst->n_params; i++) {
    int64_t numel = uop_numel(inst->ctx, grads[i]);
    if (numel <= 0) {
      fprintf(stderr, "poly_model: value_and_grad: grad[%d] has unknown shape\n", i);
      free(stores);
      free(grads);
      free(param_bufs);
      vag_free(vag, inst->n_params);
      return -1;
    }
    PolyUOp *gbuf = model_new_buffer(inst->ctx, POLY_FLOAT32, numel, param_bufs[i]);
    vag->grad_out_bufs[i] = gbuf;

    /* Flatten gradient if needed */
    PolyUOp *gflat = grads[i];
    PolyShape gs = poly_uop_max_shape(inst->ctx, grads[i]);
    if (gs.ndim != 1 || (gs.ndim == 1 && gs.dims[0] != numel)) {
      int64_t flat_shape[1] = {numel};
      gflat = poly_uop_reshape(inst->ctx, grads[i], flat_shape, 1);
    }
    if (gs.dims) free(gs.dims);
    stores[i + 1] =
        poly_uop_store_val(inst->ctx, gbuf, poly_uop_cast(inst->ctx, gflat, POLY_FLOAT32));

    /* Allocate host storage for gradient data */
    NamedBuf *pb = &inst->bufs[inst->param_indices[i]];
    vag->grad_datas[i] = calloc((size_t)pb->numel, sizeof(float));
  }

  vag->combined_sink = model_sink_with_effects(inst, loss_ep_idx, stores, n_stores);

  free(stores);
  free(grads);
  free(param_bufs);
  if (!vag->combined_sink) {
    vag_free(vag, inst->n_params);
    return -1;
  }

  PolyModel candidate = *inst;
  candidate.training.vag = vag;
  candidate.training.train = NULL;
  ModelResidencyRoots prepared_roots = {0};
  if (model_prepare_residency_roots(&candidate, &prepared_roots) != 0) {
    vag_free(vag, inst->n_params);
    return -1;
  }
  VagState *old_vag = inst->training.vag;
  TrainState *old_train = inst->training.train;
  inst->training.vag = vag;
  inst->training.train = NULL;
  model_publish_residency_roots(inst, &prepared_roots);
  vag_free(old_vag, inst->n_params);
  train_free(old_train, inst->n_params);
  return 0;
}

static bool model_training_controls_valid(PolyModel *inst, const char *entrypoint) {
  for (int i = 0; i < inst->n_controls; i++) {
    if (strcmp(inst->controls[i].entrypoint, entrypoint)) continue;
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__,
        "training entrypoint '%s' does not support integer controls", entrypoint
    );
    return false;
  }
  return true;
}

static int poly_model_value_and_grad_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    float *loss_out
) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !inst->has_portable_source || !entrypoint)
    return -1;
  if (!model_training_controls_valid(inst, entrypoint)) return -1;
  model_mutated(inst, false);
  if (!model_weights_ready(inst)) return -1;

  int ep_idx = find_entrypoint(inst, entrypoint);
  if (ep_idx < 0) {
    fprintf(stderr, "poly_model_value_and_grad_impl: no '%s' entrypoint\n", entrypoint);
    return -1;
  }

  /* Build combined fwd+bwd graph lazily */
  if (ensure_vag_graph(inst, ep_idx) != 0) return -1;
  VagState *vag = inst->training.vag;

  int ret = run_model_sink(
      inst, &inst->entrypoints[ep_idx], vag->combined_sink, io, n_io, &vag->executable
  );

  if (ret == 0) {
    if (poly_buffer_read_in_scope(inst->ctx, vag->loss_out_buf, &vag->loss_data, sizeof(float)) !=
        0)
      ret = -1;
    for (int i = 0; i < inst->n_params; i++) {
      NamedBuf *pb = &inst->bufs[inst->param_indices[i]];
      if (poly_buffer_read_in_scope(
              inst->ctx, vag->grad_out_bufs[i], vag->grad_datas[i],
              (size_t)pb->numel * sizeof(float)
          ) != 0)
        ret = -1;
    }
  }

  if (ret != 0) return ret;
  if (loss_out) *loss_out = vag->loss_data;
  return 0;
}

/* Optimizer Graph Builder */

static int param_ordinal_for_buf(const PolyModel *inst, int buf_idx) {
  if (!inst) return -1;
  for (int i = 0; i < inst->n_params; i++)
    if (inst->param_indices[i] == buf_idx) return i;
  return -1;
}

/* Build optimizer UOp graph (fwd+bwd+optimizer as a single combined SINK).
 * Gradients are consumed directly by AFTER/STORE update effects, not
 * materialized to separate output buffers (D1: no grad stores in optimizer
 * SINK). */
static int build_train_graph(PolyModel *inst, TrainState **out) {
  if (!inst || !out || !inst->training.vag) return -1;
  *out = NULL;
  VagState *vag = inst->training.vag;

  PolyCtx *ctx = inst->ctx;
  OptimState *o = &inst->training.optim;
  int np = inst->n_trainable_params;
  if (np <= 0) {
    fprintf(stderr, "ensure_train_graph: no trainable parameters\n");
    return -1;
  }

  TrainState *ts = calloc(1, sizeof(TrainState));
  if (!ts) return -1;

  /* Publish the exact named objective in the training graph. Only a non-F32
   * objective needs an additional F32 diagnostic buffer for the C return ABI. */
  PolyUOp *named_loss = inst->bufs[vag->objective_buffer_index].buffer;
  bool cast_loss = !poly_dtype_eq(named_loss->dtype, POLY_FLOAT32);
  ts->loss_out_buf = cast_loss ? model_new_buffer(ctx, POLY_FLOAT32, 1, named_loss) : named_loss;

  if (!ts->loss_out_buf) {
    train_free(ts, np);
    return -1;
  }

  /* Count SINK sources: loss_store + param assigns + optimizer state assigns. */
  bool is_adam = (o->kind == POLY_OPTIM_ADAM || o->kind == POLY_OPTIM_ADAMW);
  bool sgd_momentum = (o->kind == POLY_OPTIM_SGD && o->momentum > 0.0f);
  bool has_m_bufs = is_adam || sgd_momentum;
  int n_sink_srcs = 1 + np; /* loss_store + param assigns */
  if (is_adam)
    n_sink_srcs += 2 * np + 2; /* + m/v assigns + b1_t/b2_t assigns */
  else if (sgd_momentum)
    n_sink_srcs += np; /* + momentum assigns */
  if (cast_loss) n_sink_srcs++;

  PolyUOp **sink_srcs = calloc((size_t)n_sink_srcs, sizeof(PolyUOp *));
  if (!sink_srcs) {
    train_free(ts, np);
    return -1;
  }

  /* Loss store */
  PolyUOp *loss_flat = vag->loss_value;
  if (uop_numel(ctx, vag->loss_value) != 1) {
    int64_t one_shape[1] = {1};
    loss_flat = poly_uop_reshape(ctx, vag->loss_value, one_shape, 1);
  }
  sink_srcs[0] = poly_uop_store_val(ctx, named_loss, loss_flat);
  if (cast_loss)
    sink_srcs[n_sink_srcs - 1] =
        poly_uop_store_val(ctx, ts->loss_out_buf, poly_uop_cast(ctx, loss_flat, POLY_FLOAT32));

  /* Allocate optimizer state buffers. */
  if (has_m_bufs) {
    ts->m_bufs = calloc((size_t)np, sizeof(PolyUOp *));
    if (is_adam) ts->v_bufs = calloc((size_t)np, sizeof(PolyUOp *));
    if (!ts->m_bufs || (is_adam && !ts->v_bufs)) {
      free(sink_srcs);
      train_free(ts, np);
      return -1;
    }
    ts->n_moment_bufs = np;
  }

  if (is_adam) {
    /* Bias correction scalar buffers */
    int64_t scalar_shape[1] = {1};
    /* tinygrad stores beta powers as state tensors initialized to 1, then
     * schedule_step multiplies them by beta each step before computing
     * 1/(1-beta_t). */
    ts->bc1_data = 1.0f;
    ts->bc2_data = 1.0f;
    if (ensure_optimizer_state_buffer(
            inst, "optim.adam.b1_t", scalar_shape, 1, true, ts->bc1_data, named_loss, &ts->bc1_buf
        ) != 0 ||
        ensure_optimizer_state_buffer(
            inst, "optim.adam.b2_t", scalar_shape, 1, true, ts->bc2_data, named_loss, &ts->bc2_buf
        ) != 0) {
      free(sink_srcs);
      train_free(ts, np);
      return -1;
    }

    for (int i = 0; i < np; i++) {
      NamedBuf *pb = &inst->bufs[inst->trainable_param_indices[i]];
      int64_t opt_shape[POLY_IR_MAX_DIMS] = {0};
      int opt_ndim = pb->ndim;
      if (opt_ndim > 0) memcpy(opt_shape, pb->shape, (size_t)opt_ndim * sizeof(int64_t));
      char *m_name = optimizer_param_state_name("adam", "m", pb->name);
      char *v_name = optimizer_param_state_name("adam", "v", pb->name);
      PolyUOp *param_buffer = pb->buffer;
      if (!m_name || !v_name ||
          ensure_optimizer_state_buffer(
              inst, m_name, opt_shape, opt_ndim, false, 0.0f, param_buffer, &ts->m_bufs[i]
          ) != 0 ||
          ensure_optimizer_state_buffer(
              inst, v_name, opt_shape, opt_ndim, false, 0.0f, param_buffer, &ts->v_bufs[i]
          ) != 0) {
        free(m_name);
        free(v_name);
        free(sink_srcs);
        train_free(ts, np);
        return -1;
      }
      free(m_name);
      free(v_name);
    }
  } else if (sgd_momentum) {
    for (int i = 0; i < np; i++) {
      NamedBuf *pb = &inst->bufs[inst->trainable_param_indices[i]];
      int64_t opt_shape[POLY_IR_MAX_DIMS] = {0};
      int opt_ndim = pb->ndim;
      if (opt_ndim > 0) memcpy(opt_shape, pb->shape, (size_t)opt_ndim * sizeof(int64_t));
      char *b_name = optimizer_param_state_name("sgd", "b", pb->name);
      if (!b_name || ensure_optimizer_state_buffer(
                         inst, b_name, opt_shape, opt_ndim, false, 0.0f, pb->buffer, &ts->m_bufs[i]
                     ) != 0) {
        free(b_name);
        free(sink_srcs);
        train_free(ts, np);
        return -1;
      }
      free(b_name);
    }
  }

  /* Build optimizer update graph for each trainable parameter. Keep the loss
   * output first, then tinygrad's optimizer order: state effects, parameters. */
  int m_base = -1;
  int v_base = -1;
  int param_base = 1;
  if (is_adam) {
    m_base = 3;
    v_base = 3 + np;
    param_base = 3 + 2 * np;
  } else if (sgd_momentum) {
    m_base = 1;
    param_base = 1 + np;
  }
  /* The existing optimizer consumes a scalar Tensor, as nn.optim does. A
   * schedule changes its storage value without rebuilding or resetting state. */
  PolyUOp *lr = NULL, *group_values = NULL;
  int64_t lr_shape[] = {1};
  if (ensure_optimizer_state_buffer(inst, "optim.lr", lr_shape, 1, true, o->lr, named_loss, &lr) !=
      0) {
    free(sink_srcs);
    train_free(ts, np);
    return -1;
  }
  if (o->n_groups) {
    int64_t shape[] = {2 * (int64_t)inst->n_params};
    if (ensure_optimizer_state_buffer(
            inst, "optim.groups", shape, 1, false, 0, named_loss, &group_values
        ) != 0 ||
        poly_buffer_write_in_scope(
            ctx, group_values, o->group_values, (size_t)shape[0] * sizeof(float)
        ) != 0) {
      free(sink_srcs);
      train_free(ts, np);
      return -1;
    }
  }

  for (int i = 0; i < np; i++) {
    int buf_idx = inst->trainable_param_indices[i];
    int param_ord = param_ordinal_for_buf(inst, buf_idx);
    if (param_ord < 0) {
      free(sink_srcs);
      train_free(ts, np);
      return -1;
    }
    PolyUOp *param_buf = inst->bufs[buf_idx].buffer;
    NamedBuf *pb_opt = &inst->bufs[buf_idx];

    /* Flatten gradient to 1D to match the flat param buffer.
     * The grad UOp may be shaped (e.g. [3,2]) because autograd now
     * differentiates w.r.t. the shaped view, not the raw buffer. */
    PolyUOp *grad = vag->grad_uops[param_ord];
    {
      PolyShape gs = poly_uop_max_shape(ctx, grad);
      if (gs.ndim > 1 || (gs.ndim == 1 && gs.dims && gs.dims[0] != pb_opt->numel)) {
        int64_t flat[1] = {pb_opt->numel};
        grad = poly_uop_reshape(ctx, grad, flat, 1);
      }
      if (gs.dims) free(gs.dims);
    }

    PolyOptimConfig cfg = {
        .kind = o->kind,
        .beta1 = o->beta1,
        .beta2 = o->beta2,
        .eps = o->eps,
        .weight_decay = o->weight_decay,
        .momentum = o->momentum,
        .nesterov = o->nesterov,
        .classic = o->classic,
    };
    PolyOptimUpdate upd;
    PolyUOp *param_lr = lr, *param_decay = NULL;
    if (group_values) {
      int64_t offset = 2 * (int64_t)param_ord;
      int64_t span[][2] = {{offset, offset + 1}};
      param_lr = poly_uop_shrink(ctx, group_values, span, 1);
      span[0][0]++;
      span[0][1]++;
      param_decay = poly_uop_shrink(ctx, group_values, span, 1);
    }
    PolyUOp *m_buf = has_m_bufs ? ts->m_bufs[i] : NULL;
    PolyUOp *v_buf = is_adam ? ts->v_bufs[i] : NULL;
    if (poly_optim_build_update_ex(
            ctx, &cfg, param_lr, param_decay, param_buf, grad, m_buf, v_buf, ts->bc1_buf,
            ts->bc2_buf, pb_opt->numel, &upd
        ) != 0) {
      fprintf(stderr, "ensure_train_graph: unsupported optimizer %d\n", o->kind);
      free(sink_srcs);
      train_free(ts, np);
      return -1;
    }
    sink_srcs[param_base + i] = poly_uop_store_buffer_update(ctx, param_buf, upd.param_new);
    if (sgd_momentum) {
      sink_srcs[m_base + i] = upd.m_new;
    } else if (is_adam) {
      if (i == 0) {
        sink_srcs[1] = upd.bc1_new;
        sink_srcs[2] = upd.bc2_new;
      } else if (sink_srcs[1] != upd.bc1_new || sink_srcs[2] != upd.bc2_new) {
        free(sink_srcs);
        train_free(ts, np);
        return -1;
      }
      sink_srcs[m_base + i] = upd.m_new;
      sink_srcs[v_base + i] = upd.v_new;
    }
  }

  for (int i = 0; i < n_sink_srcs; i++)
    if (!sink_srcs[i]) {
      free(sink_srcs);
      train_free(ts, np);
      return -1;
    }

  ts->combined_sink = model_sink_with_effects(inst, vag->entrypoint_index, sink_srcs, n_sink_srcs);
  free(sink_srcs);
  if (!ts->combined_sink) {
    train_free(ts, np);
    return -1;
  }

  *out = ts;
  return 0;
}

static int ensure_train_graph(PolyModel *inst, int loss_ep_idx) {
  /* A checkpoint keeps per-parameter rates as AUX storage, while optimizer
   * configuration is caller-owned. Never ignore that storage after reload or
   * reconfiguration and silently train with the global defaults. */
  if (!inst->training.optim.n_groups && find_buf_by_name(inst, "optim.groups") >= 0) {
    poly_model_set_error(
        inst, POLY_STATUS_INVALID, __func__,
        "reapply optimizer groups before training this checkpoint"
    );
    return -1;
  }
  if (ensure_vag_graph(inst, loss_ep_idx) != 0) return -1;
  if (inst->training.train) return 0;

  int old_n_bufs = inst->n_bufs;
  NamedBuf *candidate_bufs =
      old_n_bufs > 0 ? malloc((size_t)old_n_bufs * sizeof(*candidate_bufs)) : NULL;
  if (old_n_bufs > 0 && !candidate_bufs) return -1;
  if (old_n_bufs > 0)
    memcpy(candidate_bufs, inst->bufs, (size_t)old_n_bufs * sizeof(*candidate_bufs));

  PolyModel candidate = *inst;
  candidate.bufs = candidate_bufs;
  candidate.training.train = NULL;
  TrainState *train = NULL;
  ModelResidencyRoots prepared_roots = {0};
  if (build_train_graph(&candidate, &train) != 0) goto fail;
  candidate.training.train = train;
  if (model_prepare_residency_roots(&candidate, &prepared_roots) != 0) goto fail;

  NamedBuf *old_bufs = inst->bufs;
  inst->bufs = candidate.bufs;
  inst->n_bufs = candidate.n_bufs;
  inst->training.train = train;
  model_publish_residency_roots(inst, &prepared_roots);
  for (int i = old_n_bufs; i < inst->n_bufs; i++)
    poly_uop_release(inst->ctx, inst->bufs[i].buffer);
  free(old_bufs);
  return 0;

fail:
  model_discard_prepared_residency_roots(inst->ctx, &prepared_roots);
  if (candidate.bufs)
    discard_appended_named_buffers(inst->ctx, candidate.bufs, old_n_bufs, candidate.n_bufs);
  free(candidate.bufs);
  train_free(train, inst->n_params);
  return -1;
}

/* Train Step */

static int poly_model_train_step_impl(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    float *loss_out
) {
  if (!inst || inst->stage != POLY_MODEL_BUILT || !inst->has_portable_source) return -1;
  poly_model_set_error(inst, POLY_STATUS_OK, __func__, NULL);
  if (!model_weights_ready(inst)) return -1;

  /* Default to the sole declared objective. A conventional 'loss' entrypoint
   * remains usable for low-level IR with omitted signatures, not as priority
   * over two explicit objectives. Multiple objectives require a name. */
  int ep_idx = entrypoint ? find_entrypoint(inst, entrypoint) : -1;
  if (!entrypoint) {
    for (int i = 0; i < inst->n_entrypoints; i++) {
      if (!inst->entrypoints[i].objective) continue;
      if (ep_idx >= 0) {
        poly_model_set_error(
            inst, POLY_STATUS_INVALID, __func__, "multiple objectives; select an entrypoint"
        );
        return -1;
      }
      ep_idx = i;
    }
    if (ep_idx < 0) ep_idx = find_entrypoint(inst, "loss");
  }
  if (ep_idx < 0) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "no selected objective entrypoint");
    return -1;
  }
  if (!model_training_controls_valid(inst, inst->entrypoints[ep_idx].name)) return -1;
  model_mutated(inst, false);
  if (inst->training.optim.kind == POLY_OPTIM_NONE) {
    poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "no optimizer configured");
    return -1;
  }

  /* Build combined fwd+bwd+optimizer graph lazily */
  if (ensure_train_graph(inst, ep_idx) != 0) return -1;
  TrainState *ts = inst->training.train;
  OptimState *o = &inst->training.optim;

  /* tinygrad updates Adam beta-power state inside the scheduled optimizer
   * graph. Keep step only as bookkeeping for public state/checkpoints. */
  o->step++;

  int ret = run_model_sink(
      inst, &inst->entrypoints[ep_idx], ts->combined_sink, io, n_io, &ts->executable
  );
  if (ret != 0) {
    o->step--;
    return ret;
  }

  if (poly_buffer_read_in_scope(inst->ctx, ts->loss_out_buf, &ts->loss_data, sizeof(float)) != 0) {
    o->step--;
    return -1;
  }
  if (loss_out) *loss_out = ts->loss_data;

  return 0;
}

/* Imported-model composition */

static char *prefixed_name(const char *prefix, const char *name) {
  const char *p = prefix ? prefix : "";
  const char *n = name ? name : "";
  size_t lp = strlen(p), ln = strlen(n);
  char *out = malloc(lp + ln + 1);
  if (!out) return NULL;
  memcpy(out, p, lp);
  memcpy(out + lp, n, ln + 1);
  return out;
}

static const PolyModelInlineBinding *find_inline_binding(
    const PolyModelInlineBinding *bindings,
    int n_bindings,
    const char *name
) {
  if (!bindings || !name) return NULL;
  for (int i = 0; i < n_bindings; i++)
    if (bindings[i].name && strcmp(bindings[i].name, name) == 0) return &bindings[i];
  return NULL;
}

static const NamedBuf *model_buf_for_uop(const PolyModel *inst, PolyUOp *uop) {
  if (!inst || !uop) return NULL;
  for (int i = 0; i < inst->n_bufs; i++)
    if (inst->bufs[i].logical_buffer == uop) return &inst->bufs[i];
  return NULL;
}

typedef struct {
  PolyUOp *child_buf;
  PolyTensor *parent_tensor;
} InlineAlias;

static PolyTensor *register_inline_tensor(
    PolyModel *parent,
    const NamedBuf *b,
    const char *prefix,
    bool trainable,
    InlineAlias *aliases,
    int *n_aliases,
    int max_aliases
) {
  if (!parent || !parent->ctx || !b) return NULL;

  char *full = prefixed_name(prefix, b->name);
  if (!full) return NULL;

  for (int i = 0; i < *n_aliases; i++) {
    if (aliases[i].child_buf != b->logical_buffer) continue;
    PolyTensor *aliased = aliases[i].parent_tensor;
    int rc = b->role == POLY_ROLE_PARAM ? poly_model_state_impl(parent, full, aliased, b->flags)
             : b->role == POLY_ROLE_AUX ? poly_model_aux_impl(parent, full, aliased, b->flags)
                                        : POLY_STATUS_OK;
    bool ok = rc == POLY_STATUS_OK &&
              (b->role != POLY_ROLE_PARAM || set_build_binding_trainable(parent, full, trainable));
    free(full);
    return ok ? aliased : NULL;
  }

  PolyTensor *ret = NULL;
  PolyDevice device = poly_ctx_get_preferred_device(parent->ctx);
  if (!poly_device_can_execute(device)) device = poly_device_default();
  switch (b->role) {
  case POLY_ROLE_PARAM:
    ret = poly_model_param_impl(parent, full, b->logical_value->dtype, b->shape, b->ndim);
    if (ret) {
      BuildBinding *binding = find_build_binding(parent->build, full);
      if (binding) binding->flags = b->flags;
      if (!binding || !set_build_binding_trainable(parent, full, trainable)) ret = NULL;
    }
    break;
  case POLY_ROLE_INPUT:
  case POLY_ROLE_TARGET:
    /* Parent inputs/targets must be explicit bindings; silently declaring a
     * second ABI input would make the composed entrypoint incomplete. */
    break;
  case POLY_ROLE_OUTPUT:
    ret = poly_tensor_empty(parent->ctx, b->logical_value->dtype, b->shape, b->ndim, device);
    break;
  case POLY_ROLE_AUX:
  default:
    ret = poly_tensor_empty(parent->ctx, b->logical_value->dtype, b->shape, b->ndim, device);
    if (ret && poly_model_aux_impl(parent, full, ret, b->flags) != POLY_STATUS_OK) ret = NULL;
    break;
  }

  if (ret && *n_aliases < max_aliases) {
    aliases[*n_aliases] = (InlineAlias){b->logical_buffer, ret};
    (*n_aliases)++;
  }
  free(full);
  return ret;
}

static PolyUOp *clone_uop_into_ctx(PolyCtx *dst_ctx, PolyMap *memo, PolyUOp *u) {
  if (!dst_ctx || !memo || !u) return NULL;

  PolyUOp *cached = poly_map_get(memo, poly_ptr_hash(u), u, poly_ptr_eq);
  if (cached) return cached;
  /* A child dimension may be bound in its physical capture and unbound in
   * its portable graph. Both denote the substituted parent's dimension. */
  if (poly_uop_is_bound_var(u)) {
    PolyUOp *var = poly_uop_unbind_var(u);
    cached = poly_map_get(memo, poly_ptr_hash(var), var, poly_ptr_eq);
    if (cached) return cached;
  }

  PolyUOp *stack_src[16];
  PolyUOp **src = u->n_src > (int)(sizeof(stack_src) / sizeof(stack_src[0]))
                      ? malloc((size_t)u->n_src * sizeof(PolyUOp *))
                      : stack_src;
  if (u->n_src > 0 && !src) return NULL;

  for (int i = 0; i < u->n_src; i++) {
    src[i] = clone_uop_into_ctx(dst_ctx, memo, u->src[i]);
    if (!src[i]) {
      if (src != stack_src) free(src);
      return NULL;
    }
  }

  /* Preserve nonzero tags when cloning cross-ctx UOps so BUFFER uniqueness and
   * imported UNIQUE-like identities remain stable inside the destination ctx. */
  PolyUOp *cloned =
      (u->tag || u->tag_arg.kind != POLY_ARG_NONE)
          ? poly_uop_tagged_arg(dst_ctx, u->op, u->dtype, src, u->n_src, u->arg, u->tag, u->tag_arg)
          : poly_uop(dst_ctx, u->op, u->dtype, src, u->n_src, u->arg);
  if (src != stack_src) free(src);
  if (cloned) poly_map_set(memo, poly_ptr_hash(u), u, cloned, poly_ptr_eq);
  return cloned;
}

static PolyUOp *entrypoint_store_value(PolyCtx *ctx, PolyUOp *sink, PolyUOp *buffer) {
  if (!sink || sink->op != POLY_OP_SINK || !buffer) return NULL;
  for (int i = 0; i < sink->n_src; i++) {
    PolyUOp *store = sink->src[i];
    if (!store || store->op != POLY_OP_STORE || store->n_src < 2) continue;
    if (model_storage_identity(ctx, store->src[0]) == buffer) return store->src[1];
  }
  return NULL;
}

static int inline_dynamic_input(
    const PolyModel *child,
    const NamedBuf *binding,
    PolyTensor *replacement,
    PolyUOp *sink,
    PolyUOp *buffer,
    PolyMap *memo,
    bool physical
) {
  PolyUOp *root = physical ? replacement->uop_physical : replacement->uop_logical;
  PolyCtx *dst = replacement->owner_ctx;
  if (poly_uop_ndim(dst, root) != binding->ndim) return -1;
  for (int axis = 0; axis < binding->ndim; axis++) {
    PolyUOp *declared = model_signature_dim(child->ctx, binding, axis);
    PolyUOp *actual = poly_uop_shape_dim(dst, root, axis);
    PolyUOp *var = poly_uop_unbind_var(declared);
    int64_t lo, hi, alo, ahi;
    poly_uop_minmax(child->ctx, var ? var : declared, &lo, &hi);
    PolyUOp *actual_var = poly_uop_unbind_var(actual);
    poly_uop_minmax(dst, actual_var ? actual_var : actual, &alo, &ahi);
    if (lo != alo || hi != ahi) return -1;
    if (!var) continue;
    PolyUOp *prior = poly_map_get(memo, poly_ptr_hash(var), var, poly_ptr_eq);
    if (prior && prior != actual) return -1;
    poly_map_set(memo, poly_ptr_hash(var), var, actual, poly_ptr_eq);
  }
  int count = 0, found = 0;
  PolyUOp **nodes = poly_uop_toposort_ex_alloc(child->ctx, sink, &count, model_effect_gate, false);
  if (!nodes) return -1;
  for (int i = 0; i < count; i++) {
    PolyUOp *view = nodes[i];
    if (view->op != POLY_OP_SHRINK || model_storage_identity(child->ctx, view) != buffer ||
        poly_uop_ndim(child->ctx, view) != binding->ndim)
      continue;
    bool matches = true;
    for (int axis = 0; axis < binding->ndim; axis++) {
      PolyUOp *dim = poly_uop_shape_dim(child->ctx, view, axis);
      PolyUOp *declared = model_signature_dim(child->ctx, binding, axis);
      PolyUOp *v = poly_uop_unbind_var(dim), *d = poly_uop_unbind_var(declared);
      if ((v ? v : dim) != (d ? d : declared)) matches = false;
    }
    if (matches) {
      poly_map_set(memo, poly_ptr_hash(view), view, root, poly_ptr_eq);
      found++;
    }
  }
  poly_uop_toposort_free(nodes);
  return found ? 0 : -1;
}

/* Register only reachable state for snapshotting at seal time. Output
 * buffers are substitution targets, never parent parameters. */
static PolyTensor *capture_inline_tensor(PolyCtx *ctx, const NamedBuf *b) {
  if (b->role == POLY_ROLE_INPUT || b->role == POLY_ROLE_TARGET) return NULL;
  PolyTensor *tensor = poly_tensor_create_with_roots(
      ctx, b->logical_buffer, b->buffer, POLY_TENSOR_VALUE, poly_uop_device(b->buffer)
  );
  if (!tensor || b->role == POLY_ROLE_OUTPUT) return tensor;
  PolyTensor *bound = poly_tensor_capture_bind(ctx->tensor_capture, tensor);
  poly_tensor_release(tensor);
  return bound;
}

static int model_inline_entrypoint(
    PolyModel *parent,
    const PolyModel *child,
    const char *entrypoint,
    const char *prefix,
    const PolyModelInlineBinding *bindings,
    int n_bindings,
    bool trainable,
    PolyModelInlineOutput *outputs,
    int max_outputs,
    int *out_n_outputs
) {
  if (out_n_outputs) *out_n_outputs = 0;
  if ((parent && (parent->stage != POLY_MODEL_BUILDING || !parent->ctx)) || !child || !entrypoint ||
      !outputs || max_outputs < 0)
    return -1;
  if (child->n_requirements) {
    poly_model_set_error(
        parent ? parent : (PolyModel *)child, POLY_STATUS_INVALID, __func__,
        "cannot inline a Model with input requirements"
    );
    return -1;
  }
  PolyCtx *dst_ctx = parent ? parent->ctx : child->ctx;
  int ep_idx = find_entrypoint(child, entrypoint);
  if (ep_idx < 0) return -1;
  PolyUOp *logical_sink = child->entrypoints[ep_idx].logical_sink;
  /* A Tensor-built child may retain an exact bound pre-policy snapshot.  A
   * portable IR import has no such product and must inline its current root,
   * which has already crossed explicit placement.  Never substitute the
   * unplaced logical root as executable state merely because capture is absent. */
  bool use_capture = parent && child->has_physical_capture;
  PolyUOp *physical_sink =
      use_capture ? child->entrypoints[ep_idx].capture_sink : child->entrypoints[ep_idx].sink;
  if (!logical_sink || logical_sink->op != POLY_OP_SINK || !physical_sink ||
      physical_sink->op != POLY_OP_SINK)
    return -1;
  /* Normalize before substitution: a computed matrix initializer is not a flat
   * storage slot. Its declared shape must survive replacing the slot below. */
  if (model_bind_named_values((PolyModel *)child, &logical_sink, 1, &logical_sink) != 0) return -1;

  PolyMap *logical_memo = poly_map_new(64);
  PolyMap *physical_memo = poly_map_new(64);
  if (!logical_memo || !physical_memo) {
    poly_map_destroy(logical_memo);
    poly_map_destroy(physical_memo);
    return -1;
  }

  PolyUOpSet *logical_nodes = poly_uop_reachable_set(logical_sink);
  PolyUOpSet *physical_nodes = poly_uop_reachable_set(physical_sink);
  InlineAlias *aliases = calloc((size_t)child->n_bufs, sizeof(InlineAlias));
  int n_aliases = 0;
  int rc = -1;
  int n_outputs = 0;
  if (!logical_nodes || !physical_nodes || (child->n_bufs && !aliases)) goto done;

  for (int i = 0; i < child->n_bufs; i++) {
    const NamedBuf *b = &child->bufs[i];
    PolyUOp *physical_buffer = use_capture ? b->capture_buffer : b->buffer;
    PolyUOp *logical_source = b->logical_buffer;
    bool logical_reachable = poly_uop_set_contains(logical_nodes, logical_source);
    bool physical_reachable = poly_uop_set_contains(physical_nodes, physical_buffer);
    if (!logical_reachable && !physical_reachable) continue;
    const PolyModelInlineBinding *binding = find_inline_binding(bindings, n_bindings, b->name);
    PolyTensor *replacement = binding ? binding->tensor : NULL;
    if (!replacement && parent)
      replacement =
          register_inline_tensor(parent, b, prefix, trainable, aliases, &n_aliases, child->n_bufs);
    if (!replacement && !parent) {
      if (b->dynamic && b->role != POLY_ROLE_OUTPUT) {
        poly_model_set_error(
            (PolyModel *)child, POLY_STATUS_INVALID, __func__,
            "Model composition requires static state shapes"
        );
        goto done;
      }
      replacement = capture_inline_tensor(dst_ctx, b);
      if (replacement) aliases[n_aliases++] = (InlineAlias){b->logical_buffer, replacement};
    }
    if (!replacement || !replacement->uop_logical || !replacement->uop_physical) goto done;
    PolyUOp *replacement_roots[] = {replacement->uop_logical, replacement->uop_physical};
    for (int r = 0; r < 2; r++) {
      PolyShape shape = poly_uop_max_shape_cached(dst_ctx, replacement_roots[r]);
      if (replacement->owner_ctx != dst_ctx ||
          !poly_dtype_eq(poly_dtype_strong(replacement_roots[r]->dtype), b->buffer->dtype) ||
          (!b->dynamic && poly_shape_numel_checked(shape.dims, shape.ndim) != b->numel)) {
        poly_model_set_error(
            parent ? parent : (PolyModel *)child, POLY_STATUS_INVALID, __func__,
            "Model composition binding '%s' dtype/element count mismatch or foreign context",
            b->name
        );
        goto done;
      }
    }
    if (b->dynamic && (b->role == POLY_ROLE_INPUT || b->role == POLY_ROLE_TARGET)) {
      if ((logical_reachable &&
           inline_dynamic_input(
               child, b, replacement, logical_sink, logical_source, logical_memo, false
           )) ||
          (physical_reachable &&
           inline_dynamic_input(
               child, b, replacement, physical_sink, physical_buffer, physical_memo, true
           ))) {
        poly_model_set_error(
            parent ? parent : (PolyModel *)child, POLY_STATUS_INVALID, __func__,
            "Model composition symbolic input bounds or shared dimensions mismatch"
        );
        goto done;
      }
      continue;
    }
    poly_map_set(
        logical_memo, poly_ptr_hash(logical_source), logical_source, replacement->uop_logical,
        poly_ptr_eq
    );
    poly_map_set(
        physical_memo, poly_ptr_hash(physical_buffer), physical_buffer, replacement->uop_physical,
        poly_ptr_eq
    );
  }

  for (int i = 0; i < logical_sink->n_src; i++) {
    PolyUOp *store = logical_sink->src[i];
    if (!store || store->op != POLY_OP_STORE || store->n_src < 2) continue;
    const PolyUOp *identity = model_storage_identity(child->ctx, store->src[0]);
    const NamedBuf *out_buf = model_buf_for_uop(child, (PolyUOp *)identity);
    if (!out_buf || out_buf->role != POLY_ROLE_OUTPUT) continue;
    if (n_outputs >= max_outputs) goto done;
    PolyUOp *physical_output = use_capture ? out_buf->capture_buffer : out_buf->buffer;
    PolyUOp *physical_value_src =
        entrypoint_store_value(child->ctx, physical_sink, physical_output);
    PolyUOp *logical_value = clone_uop_into_ctx(dst_ctx, logical_memo, store->src[1]);
    PolyUOp *physical_value = clone_uop_into_ctx(dst_ctx, physical_memo, physical_value_src);
    if (!logical_value || !physical_value) goto done;
    /* Entrypoint STOREs use flat storage; composition returns the declared
     * Tensor shape, including scalar and symbolic dimensions, not that ABI view. */
    PolyUOp *logical_dims[POLY_IR_MAX_DIMS], *physical_dims[POLY_IR_MAX_DIMS];
    for (int d = 0; d < out_buf->ndim; d++) {
      PolyUOp *dim = model_signature_dim(child->ctx, out_buf, d);
      logical_dims[d] = clone_uop_into_ctx(dst_ctx, logical_memo, dim);
      physical_dims[d] = clone_uop_into_ctx(dst_ctx, physical_memo, dim);
      if (!logical_dims[d] || !physical_dims[d]) goto done;
    }
    logical_value = poly_uop_reshape_symbolic(dst_ctx, logical_value, logical_dims, out_buf->ndim);
    physical_value =
        poly_uop_reshape_symbolic(dst_ctx, physical_value, physical_dims, out_buf->ndim);
    if (!logical_value || !physical_value) goto done;
    /* Follow the substituted graph, not a default changed by another Model.
     * Tensor operations such as sampling allocate state using this label. */
    PolyDevice device = poly_uop_device(physical_value);
    if (device == POLY_DEVICE_AUTO) device = poly_ctx_get_preferred_device(dst_ctx);
    if (!poly_device_can_execute(device)) device = poly_device_default();
    PolyTensor *value = poly_tensor_create_with_roots(
        dst_ctx, logical_value, physical_value, POLY_TENSOR_VALUE, device
    );
    if (!value) goto done;
    value->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
    outputs[n_outputs++] = (PolyModelInlineOutput){out_buf->name, value};
  }

  if (out_n_outputs) *out_n_outputs = n_outputs;
  rc = 0;

done:
  if (rc) {
    for (int i = 0; i < n_outputs; i++) {
      poly_tensor_release(outputs[i].tensor);
      outputs[i].tensor = NULL;
    }
  }
  /* A Model parent owns its registered aliases. Tensor capture returns a
   * retained handle even for previously bound storage. */
  if (!parent)
    for (int i = 0; i < n_aliases; i++)
      poly_tensor_release(aliases[i].parent_tensor);
  free(aliases);
  poly_uop_set_free(logical_nodes);
  poly_uop_set_free(physical_nodes);
  poly_map_destroy(logical_memo);
  poly_map_destroy(physical_memo);
  return rc;
}

static int poly_model_inline_entrypoint_impl(
    PolyModel *parent,
    const PolyModel *child,
    const char *entrypoint,
    const char *prefix,
    const PolyModelInlineBinding *bindings,
    int n_bindings,
    bool trainable,
    PolyModelInlineOutput *outputs,
    int max_outputs,
    int *out_n_outputs
) {
  if (!parent) return -1;
  return model_inline_entrypoint(
      parent, child, entrypoint, prefix, bindings, n_bindings, trainable, outputs, max_outputs,
      out_n_outputs
  );
}

static int model_capture_call(
    PolyModel *inst,
    int ep,
    PolyIOBinding *io,
    int n_io,
    int n_controls,
    PolyTensor **outputs,
    int n_outputs
) {
  RuntimeEntrypoint *entry = &inst->entrypoints[ep];
  const char *error = NULL;
  if (inst->n_requirements)
    error = "Model composition does not yet support input requirements";
  else if (entry->writes_state)
    error = "Model composition requires explicit state inputs/outputs, not internal writes";
  else if (inst->n_controls || n_controls)
    error = "Model composition does not yet support integer controls";
  else if (n_io < 0 || n_io != entry->n_inputs || (n_io && !io))
    error = "Model composition requires every declared input exactly once";
  if (error) goto invalid;
  /* Named-state classification alone is insufficient for a captured lazy
   * initializer: its assignment may still target the producer's storage.
   * Value inlining must not retain hidden writes or discard sibling effects. */
  int n_nodes = 0;
  PolyUOp **nodes =
      poly_uop_toposort_ex_alloc(inst->ctx, entry->sink, &n_nodes, model_effect_gate, false);
  if (!nodes) return -1;
  for (int i = 0; i < n_nodes; i++) {
    PolyUOp *node = nodes[i];
    if (node->op != POLY_OP_STORE) continue;
    const PolyUOp *identity =
        node->n_src == 2 ? model_storage_identity(inst->ctx, node->src[0]) : NULL;
    const NamedBuf *target = NULL;
    for (int j = 0; j < inst->n_bufs; j++)
      if (identity == inst->bufs[j].buffer) target = &inst->bufs[j];
    bool output = false;
    for (int j = 0; j < entry->sink->n_src; j++)
      output |= node == entry->sink->src[j];
    if (!output || !target || target->role != POLY_ROLE_OUTPUT) {
      error = "Model composition requires explicit state inputs/outputs, not internal writes";
      break;
    }
  }
  poly_uop_toposort_free(nodes);
  if (error) goto invalid;
  for (int i = 0; i < n_io; i++) {
    int bi = io[i].name ? find_buf_by_name(inst, io[i].name) : -1;
    bool declared = false;
    for (int j = 0; j < entry->n_inputs; j++)
      declared |= io[i].name && !strcmp(entry->inputs[j], io[i].name);
    for (int j = 0; j < i; j++)
      if (io[i].name && io[j].name && !strcmp(io[i].name, io[j].name)) declared = false;
    PolyTensor *t = io[i].tensor;
    if (bi < 0 || !declared || !t || t->owner_ctx != inst->ctx || !t->uop_logical ||
        !t->uop_physical) {
      error = "Model composition requires live Tensor inputs from the same Runtime";
      goto invalid;
    }
    NamedBuf *b = &inst->bufs[bi];
    PolyDevice device = poly_uop_device(t->uop_physical);
    /* Device-free constant expressions can inline without placement. A
     * missing device on actual storage is still an admission failure. */
    if ((device != POLY_DEVICE_AUTO && device != poly_uop_device(b->buffer)) ||
        poly_tensor_root_has_unplaced_buffer(inst->ctx, t->uop_physical)) {
      error =
          "Model composition requires inputs and child on the same device; place the child first";
      goto invalid;
    }
    PolyShape shape = poly_uop_max_shape_cached(inst->ctx, t->uop_physical);
    if (shape.ndim != b->ndim || !poly_dtype_eq(t->uop_physical->dtype, b->buffer->dtype)) {
      error = "Model composition input dtype/shape mismatch or unsupported symbolic shape";
      goto invalid;
    }
    for (int d = 0; !b->dynamic && d < b->ndim; d++) {
      PolyUOp *extent = poly_uop_shape_dim(inst->ctx, t->uop_physical, d);
      if (!extent || extent->op != POLY_OP_CONST || extent->arg.kind != POLY_ARG_INT) {
        error = "Model composition does not yet support symbolic shape inputs";
        goto invalid;
      }
      if (shape.dims[d] != b->shape[d]) {
        error = "Model composition input shape mismatch";
        goto invalid;
      }
    }
  }
  PolyModelInlineBinding *bindings = calloc((size_t)n_io, sizeof(*bindings));
  PolyModelInlineOutput *result = calloc((size_t)n_outputs, sizeof(*result));
  if ((n_io && !bindings) || !result) {
    free(bindings);
    free(result);
    return -1;
  }
  for (int i = 0; i < n_io; i++)
    bindings[i] = (PolyModelInlineBinding){io[i].name, io[i].tensor};
  PolyTensorCapture *capture = inst->ctx->tensor_capture;
  int prior = poly_tensor_capture_binding_count(capture);
  int count = 0;
  int rc = model_inline_entrypoint(
      NULL, inst, entry->name, NULL, bindings, n_io, false, result, n_outputs, &count
  );
  if (!rc && count != n_outputs) rc = -1;
  if (rc) poly_tensor_capture_rollback(capture, prior);
  if (!rc)
    for (int i = 0; i < n_outputs; i++) {
      for (int j = 0; j < count; j++)
        if (!strcmp(entry->outputs[i], result[j].name)) {
          outputs[i] = result[j].tensor;
          result[j].tensor = NULL;
          break;
        }
    }
  for (int i = 0; i < n_outputs; i++)
    poly_tensor_release(result[i].tensor);
  free(bindings);
  free(result);
  return rc;
invalid:
  poly_model_set_error(inst, POLY_STATUS_INVALID, __func__, "%s", error);
  return -1;
}

static int poly_model_copy_prefixed_weights_impl(
    PolyModel *dst,
    PolyModel *src,
    const char *prefix
) {
  if (!dst || !src) return -1;
  if (!model_weights_ready(src)) return -1;
  for (int i = 0; i < src->n_params; i++) {
    int sbi = src->param_indices[i];
    const NamedBuf *sb = &src->bufs[sbi];
    char *dst_name = prefixed_name(prefix, sb->name);
    if (!dst_name) return -1;
    int dbi = find_buf_by_name(dst, dst_name);
    free(dst_name);
    if (dbi < 0) return -1;
    NamedBuf *db = &dst->bufs[dbi];
    size_t nbytes = named_buf_nbytes(sb);
    if (db->numel != sb->numel || named_buf_nbytes(db) != nbytes || nbytes == 0) return -1;
    uint8_t *tmp = malloc(nbytes);
    if (!tmp) return -1;
    /* Source and destination may have independent contexts. Snapshot the source
     * read before returning its failure through the destination operation. */
    int rc = poly_buffer_read(src->ctx, sb->buffer, tmp, nbytes);
    if (rc) {
      PolyDiagnostic diagnostic;
      if (poly_ctx_error_copy(src->ctx, &diagnostic, sizeof(diagnostic)) == 1)
        poly_error_import(dst->ctx, &diagnostic);
    }
    if (rc == 0) rc = poly_model_write_buf_impl(dst, dbi, tmp, nbytes);
    free(tmp);
    if (rc != 0) return -1;
  }
  return 0;
}

/* Named accessor helpers */

PolyCtx *poly_model_ctx(const PolyModel *inst) {
  return inst ? inst->ctx : NULL;
}

void poly_model_own_ctx(PolyModel *inst) {
  if (inst) inst->owns_ctx = true;
}

PolyUOp *poly_model_get_buffer(const PolyModel *inst, const char *name) {
  if (!inst || !name) return NULL;
  int idx = find_buf_by_name(inst, name);
  return (idx >= 0) ? inst->bufs[idx].buffer : NULL;
}

PolyUOp *poly_model_get_sink(const PolyModel *inst, const char *name) {
  if (!inst || !name) return NULL;
  int idx = find_entrypoint(inst, name);
  return (idx >= 0) ? inst->entrypoints[idx].sink : NULL;
}

float *poly_model_buf_data_named(PolyModel *inst, const char *name, int64_t *numel_out) {
  if (!inst || !name) return NULL;
  int idx = find_buf_by_name(inst, name);
  if (idx < 0) return NULL;
  return poly_model_buf_data(inst, idx, numel_out);
}

int64_t poly_model_buf_numel_named(const PolyModel *inst, const char *name) {
  if (!inst || !name) return 0;
  int idx = find_buf_by_name(inst, name);
  return (idx >= 0) ? inst->bufs[idx].numel : 0;
}

/* Each public mutation/read owns one result. Internal calls above use the
 * implementation directly so a successful helper cannot erase its caller's
 * primary failure. The payload is copied only on failure. A non-NULL opaque
 * Model always has the context installed by its constructor. */
static void model_operation_begin(PolyModel *m, PolyErrorScope *scope, const char *operation) {
  m->last_error.severity = 0;
  poly_error_begin(m->ctx, scope, operation);
}
static void model_operation_end(PolyModel *m, PolyErrorScope *scope, uint64_t epoch, int status) {
  if (status && m->last_error.severity == 2) poly_error_import(m->ctx, &m->last_error);
  /* The epoch is a fallback for unknown execution progress, not evidence that
   * can downgrade a known commit followed by a readback failure. New writes
   * may still set MAY_HAVE_WRITTEN through poly_error_outcome normally. */
  if (status && scope->outcome != 3)
    poly_error_outcome(m->ctx, m->ctx->execution_write_epoch != epoch ? 2 : 1);
  poly_error_end(m->ctx, scope, status);
  if (status)
    m->last_error = scope->diagnostic;
  else
    m->last_error.severity = 0;
}

int model_validate_bundle_export(PolyModel *inst, uint32_t weight_flags) {
  if (!inst) return -1;
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_save_bundle_ex");
  int status = model_validate_bundle_export_impl(inst, weight_flags);
  model_operation_end(inst, &scope, epoch, status);
  return status;
}

PolyStatus poly_model_scope_push(PolyModel *inst, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  PolyStatus result;
  if (inst) {
    PolyErrorScope scope;
    uint64_t epoch = inst->ctx->execution_write_epoch;
    model_operation_begin(inst, &scope, "poly_model_scope_push");
    result = model_scope_vpush(inst, fmt, ap);
    model_operation_end(inst, &scope, epoch, result);
  } else
    result = POLY_STATUS_INVALID;
  va_end(ap);
  return result;
}

PolyStatus poly_model_control(
    PolyModel *inst,
    const char *entrypoint,
    const char *name,
    PolyUOp *variable
) {
  if (!inst) return poly_model_control_impl(inst, entrypoint, name, variable);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_control");
  PolyStatus result = poly_model_control_impl(inst, entrypoint, name, variable);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

PolyStatus poly_model_scope_pop(PolyModel *inst) {
  if (!inst) return poly_model_scope_pop_impl(inst);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_scope_pop");
  PolyStatus result = poly_model_scope_pop_impl(inst);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

PolyTensor *poly_model_input(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
) {
  if (!inst) return poly_model_input_impl(inst, name, dt, shape, ndim);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_input");
  PolyTensor *result = poly_model_input_impl(inst, name, dt, shape, ndim);
  model_operation_end(inst, &scope, epoch, result ? 0 : -1);
  return result;
}

PolyTensor *poly_model_target(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
) {
  if (!inst) return poly_model_target_impl(inst, name, dt, shape, ndim);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_target");
  PolyTensor *result = poly_model_target_impl(inst, name, dt, shape, ndim);
  model_operation_end(inst, &scope, epoch, result ? 0 : -1);
  return result;
}

PolyTensor *poly_model_param(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    const int64_t *shape,
    int ndim
) {
  if (!inst) return poly_model_param_impl(inst, name, dt, shape, ndim);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_param");
  PolyTensor *result = poly_model_param_impl(inst, name, dt, shape, ndim);
  model_operation_end(inst, &scope, epoch, result ? 0 : -1);
  return result;
}

PolyTensor *poly_model_input_uop(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    PolyUOp **shape,
    int ndim
) {
  if (!inst) return poly_model_input_uop_impl(inst, name, dt, shape, ndim);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_input_uop");
  PolyTensor *result = poly_model_input_uop_impl(inst, name, dt, shape, ndim);
  model_operation_end(inst, &scope, epoch, result ? 0 : -1);
  return result;
}

PolyTensor *poly_model_target_uop(
    PolyModel *inst,
    const char *name,
    PolyDType dt,
    PolyUOp **shape,
    int ndim
) {
  if (!inst) return poly_model_target_uop_impl(inst, name, dt, shape, ndim);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_target_uop");
  PolyTensor *result = poly_model_target_uop_impl(inst, name, dt, shape, ndim);
  model_operation_end(inst, &scope, epoch, result ? 0 : -1);
  return result;
}

PolyStatus poly_model_state(PolyModel *inst, const char *name, PolyTensor *tensor, uint32_t flags) {
  if (!inst) return poly_model_state_impl(inst, name, tensor, flags);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_state");
  PolyStatus result = poly_model_state_impl(inst, name, tensor, flags);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

PolyStatus poly_model_output(PolyModel *inst, const char *name, PolyTensor *tensor) {
  if (!inst) return poly_model_output_impl(inst, name, tensor);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_output");
  PolyStatus result = poly_model_output_impl(inst, name, tensor);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

PolyStatus poly_model_aux(PolyModel *inst, const char *name, PolyTensor *tensor, uint32_t flags) {
  if (!inst) return poly_model_aux_impl(inst, name, tensor, flags);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_aux");
  PolyStatus result = poly_model_aux_impl(inst, name, tensor, flags);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

PolyStatus poly_model_entrypoint(
    PolyModel *inst,
    const char *name,
    const char **inputs,
    int n_inputs,
    const char **outputs,
    int n_outputs,
    const PolyEntrypointOptions *opts
) {
  if (!inst)
    return poly_model_entrypoint_impl(inst, name, inputs, n_inputs, outputs, n_outputs, opts);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_entrypoint");
  PolyStatus result =
      poly_model_entrypoint_impl(inst, name, inputs, n_inputs, outputs, n_outputs, opts);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

PolyStatus poly_model_build(PolyModel *inst, PolyDiagnostic *err) {
  if (!inst) {
    if (err) poly_diagnostic_init(err, __func__);
    poly_diagnostic_setf(
        err, __func__, "INVALID_ARGUMENT", "model.build", "a live Model is required"
    );
    return POLY_STATUS_INVALID;
  }
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_build");
  PolyStatus result = poly_model_build_impl(inst, err);
  model_operation_end(inst, &scope, epoch, result);
  if (err) poly_model_error_copy(inst, err, sizeof(*err));
  return result;
}

int poly_model_define_modules(PolyModel *inst, const PolyModelModuleSpec *modules, int n_modules) {
  if (!inst) return poly_model_define_modules_impl(inst, modules, n_modules);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_define_modules");
  int result = poly_model_define_modules_impl(inst, modules, n_modules);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_define_module_arrays(
    PolyModel *inst,
    const char **names,
    PolyTensor **inputs,
    const int *input_counts,
    PolyTensor **outputs,
    int n_modules
) {
  if (!inst)
    return poly_model_define_module_arrays_impl(
        inst, names, inputs, input_counts, outputs, n_modules
    );
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_define_module_arrays");
  int result =
      poly_model_define_module_arrays_impl(inst, names, inputs, input_counts, outputs, n_modules);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_buf_trainable(PolyModel *inst, int i, bool trainable) {
  if (!inst) return poly_model_set_buf_trainable_impl(inst, i, trainable);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_buf_trainable");
  int result = poly_model_set_buf_trainable_impl(inst, i, trainable);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_bufs_trainable(PolyModel *inst, const int *indices, int count, bool trainable) {
  if (!inst) return poly_model_set_bufs_trainable_impl(inst, indices, count, trainable);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_bufs_trainable");
  int result = poly_model_set_bufs_trainable_impl(inst, indices, count, trainable);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_param_trainable(PolyModel *inst, int i, bool trainable) {
  if (!inst) return poly_model_set_param_trainable_impl(inst, i, trainable);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_param_trainable");
  int result = poly_model_set_param_trainable_impl(inst, i, trainable);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_require_weights(PolyModel *inst) {
  if (!inst) return poly_model_require_weights_impl(inst);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_require_weights");
  int result = poly_model_require_weights_impl(inst);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_read_buf(PolyModel *inst, int i, void *host_dst, size_t dst_len) {
  if (!inst) return poly_model_read_buf_impl(inst, i, host_dst, dst_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_read_buf");
  int result = poly_model_read_buf_impl(inst, i, host_dst, dst_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_read_bufs(
    PolyModel *inst,
    const int *indices,
    void **dsts,
    const size_t *sizes,
    int n
) {
  if (!inst) return poly_model_read_bufs_impl(inst, indices, dsts, sizes, n);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_read_bufs");
  int result = poly_model_read_bufs_impl(inst, indices, dsts, sizes, n);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_write_buf(PolyModel *inst, int i, const void *host_src, size_t src_len) {
  if (!inst) return poly_model_write_buf_impl(inst, i, host_src, src_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_write_buf");
  int result = poly_model_write_buf_impl(inst, i, host_src, src_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_read_buf_named(PolyModel *inst, const char *name, void *host_dst, size_t dst_len) {
  if (!inst) return poly_model_read_buf_named_impl(inst, name, host_dst, dst_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_read_buf_named");
  int result = poly_model_read_buf_named_impl(inst, name, host_dst, dst_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_write_buf_named(
    PolyModel *inst,
    const char *name,
    const void *host_src,
    size_t src_len
) {
  if (!inst) return poly_model_write_buf_named_impl(inst, name, host_src, src_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_write_buf_named");
  int result = poly_model_write_buf_named_impl(inst, name, host_src, src_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_readback_buf(PolyModel *inst, int i, void *host_dst, size_t dst_len) {
  if (!inst) return poly_model_readback_buf_impl(inst, i, host_dst, dst_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_readback_buf");
  int result = poly_model_readback_buf_impl(inst, i, host_dst, dst_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_upload_buf(PolyModel *inst, int i, const void *host_src, size_t src_len) {
  if (!inst) return poly_model_upload_buf_impl(inst, i, host_src, src_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_upload_buf");
  int result = poly_model_upload_buf_impl(inst, i, host_src, src_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_readback_param(PolyModel *inst, int i, void *host_dst, size_t dst_len) {
  if (!inst) return poly_model_readback_param_impl(inst, i, host_dst, dst_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_readback_param");
  int result = poly_model_readback_param_impl(inst, i, host_dst, dst_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_upload_param(PolyModel *inst, int i, const void *host_src, size_t src_len) {
  if (!inst) return poly_model_upload_param_impl(inst, i, host_src, src_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_upload_param");
  int result = poly_model_upload_param_impl(inst, i, host_src, src_len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

uint8_t *poly_model_export_weights_ex(PolyModel *inst, int *out_len, uint32_t flags) {
  if (!inst) return poly_model_export_weights_ex_impl(inst, out_len, flags);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_export_weights_ex");
  uint8_t *result = poly_model_export_weights_ex_impl(inst, out_len, flags);
  /* A zero-weight selection is a successful empty export. */
  model_operation_end(
      inst, &scope, epoch, inst->last_error.severity == 2 || scope.has_error ? -1 : 0
  );
  return result;
}

uint8_t *poly_model_export_weights(PolyModel *inst, int *out_len) {
  if (!inst) return poly_model_export_weights_impl(inst, out_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_export_weights");
  uint8_t *result = poly_model_export_weights_impl(inst, out_len);
  /* A zero-weight selection is a successful empty export. */
  model_operation_end(
      inst, &scope, epoch, inst->last_error.severity == 2 || scope.has_error ? -1 : 0
  );
  return result;
}

int poly_model_import_weights(PolyModel *inst, const uint8_t *data, int len) {
  if (!inst) return poly_model_import_weights_impl(inst, data, len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_import_weights");
  int result = poly_model_import_weights_impl(inst, data, len);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

PolyStatus poly_model_require(
    PolyModel *inst,
    const char *entrypoint,
    const char *message,
    PolyModel *predicate
) {
  if (!inst) return poly_model_require_impl(inst, entrypoint, message, predicate);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_require");
  PolyStatus result = poly_model_require_impl(inst, entrypoint, message, predicate);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

uint8_t *poly_model_export_ir(PolyModel *inst, int *out_len) {
  if (!inst) return poly_model_export_ir_impl(inst, out_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_export_ir");
  uint8_t *result = poly_model_export_ir_impl(inst, out_len);
  /* Bound programs intentionally have no portable IR to export. */
  bool absent = inst->stage == POLY_MODEL_BUILT && !inst->has_portable_source;
  model_operation_end(inst, &scope, epoch, result || absent ? 0 : -1);
  return result;
}

uint8_t *poly_model_export_program(PolyModel *inst, int *out_len) {
  if (!inst) return poly_model_export_program_impl(inst, out_len);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_export_program");
  uint8_t *result = poly_model_export_program_impl(inst, out_len);
  model_operation_end(inst, &scope, epoch, result ? 0 : -1);
  return result;
}

int poly_model_set_device_map(
    PolyModel *inst,
    const PolyModelDeviceMapEntry *entries,
    int n_entries
) {
  if (!inst) return poly_model_set_device_map_impl(inst, entries, n_entries);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_device_map");
  int result = poly_model_set_device_map_impl(inst, entries, n_entries);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_device_map_arrays(
    PolyModel *inst,
    const char **modules,
    const char **devices,
    int n_entries
) {
  if (!inst) return poly_model_set_device_map_arrays_impl(inst, modules, devices, n_entries);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_device_map_arrays");
  int result = poly_model_set_device_map_arrays_impl(inst, modules, devices, n_entries);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_device(PolyModel *inst, PolyDevice device) {
  if (!inst) return poly_model_set_device_impl(inst, device);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_device");
  int result = poly_model_set_device_impl(inst, device);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_device_name(PolyModel *inst, const char *device) {
  if (!inst) return poly_model_set_device_name_impl(inst, device);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_device_name");
  int result = poly_model_set_device_name_impl(inst, device);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_call(PolyModel *inst, const char *entrypoint, PolyIOBinding *io, int n_io) {
  if (!inst) return poly_model_call_impl(inst, entrypoint, io, n_io);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_call");
  int result = poly_model_call_impl(inst, entrypoint, io, n_io);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_call_with_controls(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls
) {
  if (!inst)
    return poly_model_call_with_controls_impl(inst, entrypoint, io, n_io, controls, n_controls);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_call_with_controls");
  int result = poly_model_call_with_controls_impl(inst, entrypoint, io, n_io, controls, n_controls);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_call_read(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    void **outputs,
    size_t *sizes,
    int n_outputs
) {
  if (!inst)
    return poly_model_call_read_impl(
        inst, entrypoint, io, n_io, controls, n_controls, outputs, sizes, n_outputs
    );
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_call_read");
  int result = poly_model_call_read_impl(
      inst, entrypoint, io, n_io, controls, n_controls, outputs, sizes, n_outputs
  );
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_call_tensors(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    PolyTensor **outputs,
    int n_outputs
) {
  if (!inst) return poly_model_call_tensors_impl(inst, entrypoint, io, n_io, outputs, n_outputs);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_call_tensors");
  int result = poly_model_call_tensors_impl(inst, entrypoint, io, n_io, outputs, n_outputs);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_call_tensors_with_controls(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    const PolyControlBinding *controls,
    int n_controls,
    PolyTensor **outputs,
    int n_outputs
) {
  if (!inst)
    return poly_model_call_tensors_with_controls_impl(
        inst, entrypoint, io, n_io, controls, n_controls, outputs, n_outputs
    );
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_call_tensors_with_controls");
  int result = poly_model_call_tensors_with_controls_impl(
      inst, entrypoint, io, n_io, controls, n_controls, outputs, n_outputs
  );
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_check_ready(PolyModel *inst) {
  if (!inst) return poly_model_check_ready_impl(inst);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_check_ready");
  int result = poly_model_check_ready_impl(inst);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_metadata(PolyModel *inst, const char *json) {
  if (!inst) return poly_model_set_metadata_impl(inst, json);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_metadata");
  int result = poly_model_set_metadata_impl(inst, json);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_metadata_key(PolyModel *inst, const char *key, const char *json) {
  if (!inst) return poly_model_set_metadata_key_impl(inst, key, json);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_metadata_key");
  int result = poly_model_set_metadata_key_impl(inst, key, json);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_reset_transient(PolyModel *inst) {
  if (!inst) return poly_model_reset_transient_impl(inst);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_reset_transient");
  int result = poly_model_reset_transient_impl(inst);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_forward(PolyModel *inst, PolyIOBinding *inputs, int n_inputs) {
  if (!inst) return poly_model_forward_impl(inst, inputs, n_inputs);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_forward");
  int result = poly_model_forward_impl(inst, inputs, n_inputs);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_optimizer(
    PolyModel *inst,
    int kind,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay
) {
  if (!inst) return poly_model_set_optimizer_impl(inst, kind, lr, beta1, beta2, eps, weight_decay);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_optimizer");
  int result = poly_model_set_optimizer_impl(inst, kind, lr, beta1, beta2, eps, weight_decay);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_learning_rate(PolyModel *inst, float lr) {
  if (!inst) return poly_model_set_learning_rate_impl(inst, lr);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_learning_rate");
  int result = poly_model_set_learning_rate_impl(inst, lr);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_optimizer_groups(PolyModel *inst, const char *json) {
  if (!inst) return poly_model_set_optimizer_groups_impl(inst, json);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_optimizer_groups");
  int result = poly_model_set_optimizer_groups_impl(inst, json);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_set_optimizer_ex(
    PolyModel *inst,
    int kind,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float momentum,
    bool nesterov,
    bool classic
) {
  if (!inst)
    return poly_model_set_optimizer_ex_impl(
        inst, kind, lr, beta1, beta2, eps, weight_decay, momentum, nesterov, classic
    );
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_set_optimizer_ex");
  int result = poly_model_set_optimizer_ex_impl(
      inst, kind, lr, beta1, beta2, eps, weight_decay, momentum, nesterov, classic
  );
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_value_and_grad(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    float *loss_out
) {
  if (!inst) return poly_model_value_and_grad_impl(inst, entrypoint, io, n_io, loss_out);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_value_and_grad");
  int result = poly_model_value_and_grad_impl(inst, entrypoint, io, n_io, loss_out);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_train_step(
    PolyModel *inst,
    const char *entrypoint,
    PolyIOBinding *io,
    int n_io,
    float *loss_out
) {
  if (!inst) return poly_model_train_step_impl(inst, entrypoint, io, n_io, loss_out);
  PolyErrorScope scope;
  uint64_t epoch = inst->ctx->execution_write_epoch;
  model_operation_begin(inst, &scope, "poly_model_train_step");
  int result = poly_model_train_step_impl(inst, entrypoint, io, n_io, loss_out);
  model_operation_end(inst, &scope, epoch, result);
  return result;
}

int poly_model_inline_entrypoint(
    PolyModel *parent,
    const PolyModel *child,
    const char *entrypoint,
    const char *prefix,
    const PolyModelInlineBinding *bindings,
    int n_bindings,
    bool trainable,
    PolyModelInlineOutput *outputs,
    int max_outputs,
    int *out_n_outputs
) {
  if (!parent)
    return poly_model_inline_entrypoint_impl(
        parent, child, entrypoint, prefix, bindings, n_bindings, trainable, outputs, max_outputs,
        out_n_outputs
    );
  PolyErrorScope scope;
  uint64_t epoch = parent->ctx->execution_write_epoch;
  model_operation_begin(parent, &scope, "poly_model_inline_entrypoint");
  int result = poly_model_inline_entrypoint_impl(
      parent, child, entrypoint, prefix, bindings, n_bindings, trainable, outputs, max_outputs,
      out_n_outputs
  );
  model_operation_end(parent, &scope, epoch, result);
  return result;
}

int poly_model_copy_prefixed_weights(PolyModel *dst, PolyModel *src, const char *prefix) {
  if (!dst) return poly_model_copy_prefixed_weights_impl(dst, src, prefix);
  PolyErrorScope scope;
  uint64_t epoch = dst->ctx->execution_write_epoch;
  model_operation_begin(dst, &scope, "poly_model_copy_prefixed_weights");
  int result = poly_model_copy_prefixed_weights_impl(dst, src, prefix);
  model_operation_end(dst, &scope, epoch, result);
  return result;
}
