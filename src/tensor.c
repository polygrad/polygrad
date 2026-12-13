#include "error.h"
/*
 * tensor.c -- Composed tensor ops (elementwise, reduction, creation, etc.)
 *
 * These are higher-level ops built from the core UOp primitives.
 */

#define _GNU_SOURCE
#include "tensor.h"
#include "mixin/elementwise.h"
#include "mixin/movement.h"
#include "mixin/gradient.h"
#include "bigint.h"
#include "ctx.h"
#include "device.h"
#include "uop/ops.h"
#include "uop/symbolic.h"
#include "uop/upat.h"
#include "utils.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <limits.h>
#include <string.h>
#include <math.h>

static PolyUOp *pointwise_loss_reduce(PolyCtx *, PolyUOp *, int);
static PolyUOp *cross_entropy(PolyCtx *, PolyUOp *, PolyUOp *, int, int, double);

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static PolyUOp *arange_default_int(PolyCtx *ctx, int64_t start, int64_t stop, int64_t step);

/* C argument adaptation for current Tinygrad UOp.new_buffer with the context's
 * canonical default device. */
static PolyUOp *tensor_new_buffer(PolyCtx *ctx, PolyDType dtype, int64_t size) {
  PolyDevice device = poly_ctx_get_preferred_device(ctx);
  if (!poly_device_can_execute(device)) device = poly_device_default();
  PolyUOp *device_uop = poly_device_uop(ctx, device);
  return device_uop
             ? poly_uop_new_buffer(ctx, device_uop, size, dtype, poly_ctx_next_unique_id(ctx))
             : NULL;
}

PolyUOp *poly_uop_store_buffer_update(PolyCtx *ctx, PolyUOp *target, PolyUOp *value) {
  /* Full-buffer assignment only. Movement views are normalized to their base
   * BUFFER for optimizer/direct core paths that update whole storage objects. */
  PolyUOp *base = target;
  while (poly_opset_has(POLY_GROUP_MOVEMENT, base->op) && base->n_src > 0)
    base = base->src[0];

  if (base != target && base->op == POLY_OP_BUFFER) {
    int64_t numel = (base->arg.kind == POLY_ARG_INT) ? base->arg.i : 0;
    if (numel > 0) {
      int64_t flat_shape[1] = {numel};
      value = poly_uop_reshape(ctx, value, flat_shape, 1);
    }
    target = base;
  }

  return poly_uop_store_val(ctx, target, value);
}

/* Core PolyTensor handles */

static PolyUOp *tensor_current_uop(PolyTensor *tensor) {
  return tensor ? tensor->uop_physical : NULL;
}

/* C backend-preference transport for Tensor._apply_uop/UOp.device. Mixed
 * wrapper defaults are not a device conflict when an operand is deviceless.
 * Keep the common equal-label path free of graph walks; only a prospective
 * rejection needs exact physical metadata. Never inspect the logical twin. */
static bool tensor_operand_device(PolyCtx *ctx, PolyTensor **inputs, int n, PolyDevice *out) {
  PolyDevice hint = POLY_DEVICE_AUTO;
  bool mixed = false;
  for (int i = 0; i < n; i++) {
    if (!inputs[i] || inputs[i]->device == POLY_DEVICE_AUTO) continue;
    if (hint == POLY_DEVICE_AUTO)
      hint = inputs[i]->device;
    else if (hint != inputs[i]->device)
      mixed = true;
  }
  *out = hint;
  if (!mixed) return true;
  PolyMap *cache = poly_map_new(64);
  if (!cache) return false;
  PolyUOp *selected = NULL;
  bool compatible = true;
  for (int i = 0; i < n; i++) {
    if (!inputs[i]) continue;
    PolyUOp *device = poly_uop_device_uop_cached(ctx, inputs[i]->uop_physical, cache);
    if (device && selected && device != selected) {
      compatible = false;
      break;
    }
    if (device) selected = device;
  }
  if (selected) *out = poly_uop_device_from_device_uop(selected);
  poly_map_destroy(cache);
  return compatible;
}

/* C-only Tensor-wrapper filter for Tinygrad's live-Tensor becomes-map update.
 * Execution device identity remains encoded in the eager physical UOp. */
static PolyDevice tensor_resolved_device(PolyCtx *ctx, PolyTensor *tensor) {
  PolyDevice device = tensor ? tensor->device : POLY_DEVICE_AUTO;
  if (device == POLY_DEVICE_AUTO) device = poly_ctx_get_preferred_device(ctx);
  return device == POLY_DEVICE_AUTO ? poly_device_default() : device;
}

static bool tensor_logical_requested(const PolyCtx *ctx) {
  return ctx && ctx->logical_policy != POLY_LOGICAL_NEVER;
}

static bool tensor_physical_owned_by_ctx(PolyCtx *ctx, const PolyTensor *tensor) {
  return ctx && tensor && tensor->uop_physical && poly_ctx_owns_ptr(ctx, tensor->uop_physical);
}

/* Polygrad logical-lifetime boundary. Tinygrad always composes the current
 * Tensor.uop (tensor.py:334-342); this decision only controls whether the
 * independent portable twin can be composed from the same ordered operands. */
static int tensor_result_logical_state(PolyCtx *ctx, PolyTensor *const *inputs, int n_inputs) {
  if (!ctx || n_inputs < 0 || (n_inputs > 0 && !inputs)) return -1;
  bool has_never = ctx->logical_policy == POLY_LOGICAL_NEVER;
  bool has_unsupported = false;
  for (int i = 0; i < n_inputs; i++) {
    PolyTensor *input = inputs[i];
    if (!input) continue;
    if (!tensor_physical_owned_by_ctx(ctx, input)) return -1;
    if (input->uop_logical && !poly_ctx_owns_ptr(ctx, input->uop_logical)) return -1;
    if (input->logical_state == POLY_LOGICAL_NEVER_CONSTRUCTED ||
        input->logical_policy == POLY_LOGICAL_NEVER) {
      if (input->uop_logical) return -1;
      has_never = true;
    } else if (input->logical_state == POLY_LOGICAL_UNSUPPORTED_RESOURCE) {
      if (input->uop_logical) return -1;
      has_unsupported = true;
    } else if (!input->uop_logical) {
      return -1;
    }
  }
  if (has_never) return POLY_LOGICAL_NEVER_CONSTRUCTED;
  if (has_unsupported) return POLY_LOGICAL_UNSUPPORTED_RESOURCE;
  return POLY_LOGICAL_AVAILABLE;
}

int poly_tensor_result_builds_logical(PolyCtx *ctx, PolyTensor *const *inputs, int n_inputs) {
  int state = tensor_result_logical_state(ctx, inputs, n_inputs);
  return state < 0 ? -1 : state == POLY_LOGICAL_AVAILABLE;
}

static int tensor_unary_builds_logical(PolyCtx *ctx, PolyTensor *src) {
  PolyTensor *inputs[1] = {src};
  return poly_tensor_result_builds_logical(ctx, inputs, 1);
}

static PolyUOp *broadcast_to_exact(PolyCtx *ctx, PolyUOp *x, PolyUOp **target_dims, int ndim);
static PolyTensor *tensor_composite_result(
    PolyCtx *ctx,
    PolyUOp *logical,
    PolyUOp *physical,
    PolyTensor **inputs,
    int n_inputs
);
static PolyUOp *pad_value_arg(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t (*pads)[2],
    int ndim,
    PolyArg value
);
static PolyUOp *reduce_last(PolyCtx *ctx, PolyOps op, PolyUOp *x);
static int tensor_static_shape(PolyCtx *ctx, PolyUOp *u, int64_t *shape);
static PolyUOp *diagonal_root(PolyCtx *ctx, PolyUOp *x, int64_t offset, int dim1, int dim2);
static PolyUOp *sum_axes_root_dtype(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    const PolyDType *dtype
);
static PolyUOp *max_axes_root(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim);

static bool tensor_roots_owned_by_ctx(PolyCtx *ctx, const PolyTensor *tensor) {
  /* Never intern a destination DAG whose sources belong to another context.
   * Logical availability is operand state, not an ambient-context condition. */
  return tensor_physical_owned_by_ctx(ctx, tensor) &&
         (!tensor->uop_logical || poly_ctx_owns_ptr(ctx, tensor->uop_logical));
}

typedef struct {
  PolyTensor *tensor;
  PolyTensor *source;
  PolyUOp *logical, *physical;
  PolyLogicalState logical_state;
  PolyTensorRole role;
  PolyDevice device;
} TensorCaptureRoot;

struct PolyTensorCapture {
  PolyCtx *ctx;
  TensorCaptureRoot *roots;
  int n_roots, cap_roots;
  PolyMap *indices, *saved_rng;
  struct {
    PolyTensor *source, *bound;
  } * bindings;
  int n_bindings;
  uint64_t saved_seed;
  uint32_t saved_device_count;
  bool failed;
};

/* Weak Tensor identities, strongly retained old roots: retaining all temporary
 * Tensor handles would interfere with composite-call temporary retirement. */
static int tensor_capture_record(PolyCtx *ctx) {
  PolyTensorCapture *capture = ctx->tensor_capture;
  if (!capture) return 0;
  if (capture->failed) return -1;
  for (int i = 0; i < ctx->n_tensors; i++) {
    PolyTensor *tensor = ctx->tensors[i];
    if (poly_map_get(capture->indices, poly_ptr_hash(tensor), tensor, poly_ptr_eq)) continue;
    if (capture->n_roots == capture->cap_roots) {
      if (capture->cap_roots > INT_MAX / 2) goto fail;
      int capacity = capture->cap_roots ? capture->cap_roots * 2 : 64;
      TensorCaptureRoot *roots = realloc(capture->roots, (size_t)capacity * sizeof(*roots));
      if (!roots) goto fail;
      capture->roots = roots;
      capture->cap_roots = capacity;
    }
    if (tensor->uop_logical && poly_uop_retain(ctx, tensor->uop_logical) != 0) goto fail;
    if (tensor->uop_physical && poly_uop_retain(ctx, tensor->uop_physical) != 0) {
      poly_uop_release(ctx, tensor->uop_logical);
      goto fail;
    }
    PolyTensor *source = poly_tensor_retain(tensor->source);
    if (tensor->source && !source) {
      poly_uop_release(ctx, tensor->uop_logical);
      poly_uop_release(ctx, tensor->uop_physical);
      goto fail;
    }
    int index = capture->n_roots++;
    capture->roots[index] = (TensorCaptureRoot
    ){tensor,       source,        tensor->uop_logical, tensor->uop_physical, tensor->logical_state,
      tensor->role, tensor->device};
    poly_map_set(
        capture->indices, poly_ptr_hash(tensor), tensor, (void *)(uintptr_t)(index + 1), poly_ptr_eq
    );
    if ((uintptr_t)poly_map_get(capture->indices, poly_ptr_hash(tensor), tensor, poly_ptr_eq) !=
        (uintptr_t)(index + 1)) {
      capture->roots[index].tensor = NULL;
      goto fail;
    }
  }
  return 0;
fail:
  capture->failed = true;
  return -1;
}

static void tensor_capture_forget(PolyCtx *ctx, PolyTensor *tensor) {
  PolyTensorCapture *capture = ctx->tensor_capture;
  if (!capture) return;
  uintptr_t index =
      (uintptr_t)poly_map_get(capture->indices, poly_ptr_hash(tensor), tensor, poly_ptr_eq);
  if (index) capture->roots[index - 1].tensor = NULL;
  poly_map_remove(capture->indices, poly_ptr_hash(tensor), tensor, poly_ptr_eq);
}

static void tensor_capture_restore(PolyTensorCapture *capture) {
  for (int i = 0; i < capture->n_roots; i++) {
    TensorCaptureRoot *root = &capture->roots[i];
    if (!root->tensor) continue;
    if (root->tensor->uop_physical != root->physical) {
      poly_ctx_root_acquired(capture->ctx, root->physical);
      poly_ctx_root_released(capture->ctx, root->tensor->uop_physical);
    }
    root->tensor->uop_logical = root->logical;
    root->tensor->uop_physical = root->physical;
    root->tensor->logical_state = root->logical_state;
    root->tensor->role = root->role;
    root->tensor->device = root->device;
    if (root->tensor->source != root->source) {
      PolyTensor *previous = root->tensor->source;
      root->tensor->source = poly_tensor_retain(root->source);
      poly_tensor_release(previous);
    }
  }
  capture->ctx->collection_dirty = capture->ctx->ir_collection_dirty = true;
}

static void tensor_replace_roots_commit(
    PolyTensor *tensor,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
) {
  PolyTensor *source = role != POLY_TENSOR_PLACE ? tensor->source : NULL;
  /* Tinygrad 2026-08-22 tensor.py:195-203 replaces Tensor.uop through the
   * becomes-map. A changed physical root invalidates the last residency mark
   * set even when no Tensor owner was released. */
  if (tensor->owner_ctx) {
    if (tensor->uop_physical != uop_physical) {
      poly_ctx_root_acquired(tensor->owner_ctx, uop_physical);
      poly_ctx_root_released(tensor->owner_ctx, tensor->uop_physical);
    }
    if (tensor->uop_physical != uop_physical) tensor->owner_ctx->collection_dirty = true;
    if (tensor->uop_physical != uop_physical || tensor->uop_logical != uop_logical)
      tensor->owner_ctx->ir_collection_dirty = true;
  }
  tensor->uop_logical = uop_logical;
  tensor->uop_physical = uop_physical;
  tensor->role = role;
  if (device != POLY_DEVICE_AUTO) tensor->device = device;
  if (source) {
    tensor->source = NULL;
    poly_tensor_release(source);
  }
}

static bool tensor_assign_anchor_op(PolyOps op) {
  /* Tensor.assign walks through DETACH too: it stops gradients, not writes. */
  return poly_opset_has(POLY_GROUP_MOVEMENT, op) || op == POLY_OP_BITCAST || op == POLY_OP_DETACH;
}

static bool tensor_holds_root(PolyCtx *ctx, PolyUOp *root, bool logical) {
  for (int i = 0; i < ctx->n_tensors; i++) {
    PolyTensor *t = ctx->tensors[i];
    if (t && (logical ? t->uop_logical : t->uop_physical) == root) return true;
  }
  return false;
}

/* Upstream storage_base strips views and pending writes, not computations. */
static PolyUOp *tensor_storage_base(PolyUOp *u) {
  while (u && u->n_src &&
         (tensor_assign_anchor_op(u->op) || u->op == POLY_OP_AFTER || u->op == POLY_OP_UNSHARD))
    u = u->src[0];
  return u;
}

static bool tensor_assign_has_view_owner(PolyCtx *ctx, PolyUOp *u) {
  while (u && u->n_src && tensor_assign_anchor_op(u->op)) {
    u = u->src[0];
    if (tensor_holds_root(ctx, u, false)) return true;
  }
  return false;
}

static PolyUOp *tensor_assign_view_anchor(PolyCtx *ctx, PolyUOp *u, bool logical) {
  PolyUOp *cur = u, *anchor = NULL;
  while (cur) {
    if (poly_uop_has_buffer_identity(cur) && (cur == u || tensor_holds_root(ctx, cur, logical)))
      anchor = cur;
    /* A retained portable CONTIGUOUS is the twin of physical storage after
     * realization. Do not walk into the initializer when retargeting it. */
    if (logical && (cur->op == POLY_OP_AFTER || cur->op == POLY_OP_CONTIGUOUS)) return cur;
    if (!tensor_assign_anchor_op(cur->op) || cur->n_src < 1) break;
    cur = cur->src[0];
  }
  return anchor ? anchor : cur;
}

static PolyUOp *tensor_substitute_once(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyUOp *from,
    PolyUOp *to,
    PolyMap *memo
) {
  if (!ctx || !u) return NULL;
  if (u == from) return to;

  PolyUOp *cached = poly_map_get(memo, poly_ptr_hash(u), u, poly_ptr_eq);
  if (cached) return cached;

  PolyUOp *stack_src[16];
  PolyUOp **new_src = (u->n_src > (int)(sizeof(stack_src) / sizeof(stack_src[0])))
                          ? malloc((size_t)u->n_src * sizeof(PolyUOp *))
                          : stack_src;
  if (!new_src) return NULL;

  bool changed = false;
  for (int i = 0; i < u->n_src; i++) {
    new_src[i] = tensor_substitute_once(ctx, u->src[i], from, to, memo);
    if (!new_src[i]) {
      if (new_src != stack_src) free(new_src);
      return NULL;
    }
    if (new_src[i] != u->src[i]) changed = true;
  }

  PolyUOp *result = changed ? poly_uop(ctx, u->op, u->dtype, new_src, u->n_src, u->arg) : u;
  poly_map_set(memo, poly_ptr_hash(u), u, result, poly_ptr_eq);
  if (new_src != stack_src) free(new_src);
  return result;
}

static int tensor_retarget_view_assign_roots(
    PolyCtx *ctx,
    PolyUOp *logical_from,
    PolyUOp *logical_to,
    PolyUOp *physical_from,
    PolyUOp *physical_to,
    PolyUOp *assigned_to,
    PolyDevice device
) {
  if (!ctx || !physical_from || !physical_to || (!!logical_from != !!logical_to)) return -1;

  PolyMap *logical_memo = logical_from ? poly_map_new(64) : NULL;
  PolyMap *physical_memo = poly_map_new(64);
  if ((logical_from && !logical_memo) || !physical_memo) {
    poly_map_destroy(physical_memo);
    poly_map_destroy(logical_memo);
    return -1;
  }

  for (int i = 0; i < ctx->n_tensors; i++) {
    PolyTensor *t = ctx->tensors[i];
    if (!t) continue;
    if (device != POLY_DEVICE_AUTO && t->device != POLY_DEVICE_AUTO &&
        !poly_devices_share_storage(t->device, device))
      continue;

    /* View-assign replacements are intentionally self-containing
     * (BUFFER -> AFTER(BUFFER, STORE(...))). Do not recurse into the
     * replacement itself. Upstream 42ff8242e limits publication to aliases of
     * the assigned storage; pre-existing computations retain their old roots.
     * The physical map is mandatory; target-local NEVER
     * deliberately supplies no logical map. */
    if (!t->uop_physical || tensor_storage_base(t->uop_physical) != assigned_to) continue;
    PolyUOp *new_logical = t->uop_logical;
    if (new_logical && logical_from)
      new_logical =
          tensor_substitute_once(ctx, new_logical, logical_from, logical_to, logical_memo);
    PolyUOp *new_physical =
        tensor_substitute_once(ctx, t->uop_physical, physical_from, physical_to, physical_memo);
    if ((t->uop_logical && !new_logical) || !new_physical) {
      poly_map_destroy(physical_memo);
      poly_map_destroy(logical_memo);
      return -1;
    }
    if (new_logical == t->uop_logical && new_physical == t->uop_physical) continue;
    if (poly_tensor_replace_roots(ctx, t, new_logical, new_physical, t->role, t->device) != 0) {
      poly_map_destroy(physical_memo);
      poly_map_destroy(logical_memo);
      return -1;
    }
  }
  poly_map_destroy(physical_memo);
  poly_map_destroy(logical_memo);
  return 0;
}

static bool tensor_map_scope_node(PolyUOp *u, PolyMap *exact) {
  return u && exact && poly_map_get(exact, poly_ptr_hash(u), u, poly_ptr_eq) != NULL;
}

typedef struct {
  PolyMap *scope;
} TensorMapScopeGate;

static bool tensor_map_scope_unseen(PolyUOp *u, void *user_data) {
  TensorMapScopeGate *gate = user_data;
  return u && gate && gate->scope && !poly_map_get(gate->scope, poly_ptr_hash(u), u, poly_ptr_eq);
}

static bool tensor_map_scope_visit(
    PolyCtx *ctx,
    PolyUOp *root,
    PolyMap *exact,
    PolyMap *scope_map
) {
  if (!ctx || !root || !exact || !scope_map) return false;
  /* Tinygrad topovisit caches both booleans. NULL means unvisited, so encode
   * false as 1 and true as 2; unrelated shared subgraphs must be pruned too. */
  void *cached = poly_map_get(scope_map, poly_ptr_hash(root), root, poly_ptr_eq);
  if (cached) return cached == (void *)(uintptr_t)2;

  int n_topo = 0;
  PolyScratchMark scratch = poly_ctx_scratch_mark(ctx);
  TensorMapScopeGate gate = {.scope = scope_map};
  PolyUOp **topo =
      poly_toposort_ex_user_scratch(ctx, root, &n_topo, tensor_map_scope_unseen, &gate, true);
  if (!topo || n_topo <= 0) {
    poly_ctx_scratch_rewind(ctx, scratch);
    return false;
  }
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
#ifdef POLY_TESTING
    ctx->realize_scope_walk_count++;
#endif
    bool scope = tensor_map_scope_node(u, exact);
    for (int j = 0; j < u->n_src; j++) {
      void *child = poly_map_get(scope_map, poly_ptr_hash(u->src[j]), u->src[j], poly_ptr_eq);
      scope |= child == (void *)(uintptr_t)2;
    }
    poly_map_set(scope_map, poly_ptr_hash(u), u, (void *)(uintptr_t)(scope ? 2 : 1), poly_ptr_eq);
  }
  poly_ctx_scratch_rewind(ctx, scratch);
  return poly_map_get(scope_map, poly_ptr_hash(root), root, poly_ptr_eq) == (void *)(uintptr_t)2;
}

static PolyUOp *tensor_exact_logical_resource(PolyCtx *ctx, const PolyTensor *tensor);

int poly_tensor_apply_realize_map_tracked(
    PolyCtx *ctx,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    PolyDevice device,
    PolyTensorRealizeSnapshot **snapshots,
    int *n_snapshots
) {
  if (!!snapshots != !!n_snapshots) return -1;
  if (snapshots) {
    *snapshots = NULL;
    *n_snapshots = 0;
  }
  if (!ctx || n < 0 || (n > 0 && (!from || !to))) return -1;
  if (n == 0) return 0;

  /* Pinned _apply_map_to_tensors filters live roots through one shared scope
   * cache, substitutes one temporary aggregate with one rewrite memo, and only
   * then mutates the Tensor wrappers. Polygrad's ctx-lifetime UOp arena cannot
   * intern that temporary SINK without retaining all of its roots, so use one
   * private multi-root substitution memo instead. */
  int n_tensors = ctx->n_tensors;
  if (n_tensors <= 0) return 0;
  size_t n_slots = (size_t)n_tensors;

  PolyUOp **updates = calloc((size_t)n_tensors, sizeof(*updates));
  PolyTensor **snapshot_tensors = calloc(n_slots, sizeof(*snapshot_tensors));
  PolyUOp **snapshot_roots = calloc(n_slots, sizeof(*snapshot_roots));
  int *snapshot_indices = calloc(n_slots, sizeof(*snapshot_indices));
  PolyUOp **rewrite_roots = calloc(n_slots, sizeof(*rewrite_roots));
  PolyUOp **rewrite_results = calloc(n_slots, sizeof(*rewrite_results));
  int *rewrite_slots = calloc(n_slots, sizeof(*rewrite_slots));

  int rc = -1;
  PolyMap *exact = NULL;
  PolyMap *scope_map = NULL;
  if (!updates || !snapshot_tensors || !snapshot_roots || !snapshot_indices || !rewrite_roots ||
      !rewrite_results || !rewrite_slots)
    goto cleanup;

  int n_snapshot = 0;
  for (int i = 0; i < n_tensors; i++) {
    PolyTensor *tensor = ctx->tensors[i];
    if (!tensor) continue;
    PolyUOp *current = tensor_current_uop(tensor);
    if (!current) continue;
    PolyDevice resolved_device = tensor_resolved_device(ctx, tensor);
    if (resolved_device <= POLY_DEVICE_AUTO || resolved_device > POLY_DEVICE_DISK) goto cleanup;
    if (device != POLY_DEVICE_AUTO && resolved_device != device) continue;
    snapshot_tensors[n_snapshot] = tensor;
    snapshot_roots[n_snapshot] = current;
    snapshot_indices[n_snapshot++] = i;
  }

  if (n_snapshot == 0) {
    rc = 0;
    goto cleanup;
  }
  exact = poly_map_new((size_t)n * 2 + 16);
  if (!exact) goto cleanup;
  for (int i = 0; i < n; i++) {
    if (!from[i] || !to[i] || from[i] == to[i]) continue;
    poly_map_set(exact, poly_ptr_hash(from[i]), from[i], (void *)(uintptr_t)1, poly_ptr_eq);
  }
  if (poly_map_len(exact) == 0) {
    rc = 0;
    goto cleanup;
  }
  scope_map = poly_map_new((size_t)n_snapshot * 2 + 16);
  if (!scope_map) goto cleanup;

  int n_rewrite = 0;
  for (int slot = 0; slot < n_snapshot; slot++) {
    PolyUOp *current = snapshot_roots[slot];
    if (!tensor_map_scope_visit(ctx, current, exact, scope_map)) continue;
    rewrite_roots[n_rewrite] = current;
    rewrite_slots[n_rewrite++] = slot;
  }

  if (n_rewrite == 0) {
    rc = 0;
    goto cleanup;
  }
  /* Pinned tensor.py:257 _apply_map_to_tensors uses substitute(..., walk=True):
   * single-pass substitution without re-matching rebuilt parents (otherwise
   * sequential realization of lazy RNG counters collapses independent tensors
   * onto the same buffer). */
  if (poly_uop_substitute_many_walk(ctx, rewrite_roots, n_rewrite, from, to, n, rewrite_results) !=
      0)
    goto cleanup;

  for (int rewrite = 0; rewrite < n_rewrite; rewrite++) {
    int slot = rewrite_slots[rewrite];
    if (rewrite_results[rewrite] != snapshot_roots[slot])
      updates[snapshot_indices[slot]] = rewrite_results[rewrite];
  }

  if (snapshots) {
    *snapshots = calloc((size_t)n_rewrite, sizeof(**snapshots));
    if (!*snapshots) goto cleanup;
    for (int rewrite = 0; rewrite < n_rewrite; rewrite++) {
      int slot = rewrite_slots[rewrite];
      PolyTensor *tensor = snapshot_tensors[slot];
      if (!updates[snapshot_indices[slot]]) continue;
      if (poly_uop_retain(ctx, snapshot_roots[slot]) != 0) {
        poly_tensor_finish_realize_map(ctx, *snapshots, *n_snapshots, false);
        *snapshots = NULL;
        *n_snapshots = 0;
        goto cleanup;
      }
      (*snapshots)[(*n_snapshots)++] = (PolyTensorRealizeSnapshot
      ){poly_tensor_retain(tensor), snapshot_roots[slot], tensor->role, tensor->device};
    }
  }
  for (int i = 0; i < n_tensors; i++) {
    PolyTensor *tensor = ctx->tensors[i];
    PolyUOp *realized = updates[i];
    if (!tensor || !realized) continue;
    /* Pinned tinygrad applies transform_to_call's becomes_map to every live
     * current Tensor.uop before schedule creation (tensor.py:195-206).
     * Polygrad installs the same rewrite only in its current physical root;
     * the portable logical root stays intact until successful execution. */
    PolyTensorRole role = tensor->role;
    PolyDevice tensor_device = tensor->device;
    if (role == POLY_TENSOR_PLACE && poly_uop_has_buffer_identity(realized)) {
      PolyDevice requested = tensor_resolved_device(ctx, tensor);
      if (poly_uop_device(realized) == requested) {
        role = POLY_TENSOR_VALUE;
        tensor_device = requested;
      }
    }
    tensor_replace_roots_commit(tensor, tensor->uop_logical, realized, role, tensor_device);
  }
  rc = 0;

cleanup:
  poly_map_destroy(scope_map);
  poly_map_destroy(exact);
  free(rewrite_slots);
  free(rewrite_results);
  free(rewrite_roots);
  free(snapshot_indices);
  free(snapshot_roots);
  free(snapshot_tensors);
  free(updates);
  return rc;
}

int poly_tensor_finish_realize_map(
    PolyCtx *ctx,
    PolyTensorRealizeSnapshot *snapshots,
    int n,
    bool success
) {
  int rc = 0;
  for (int i = 0; i < n; i++) {
    PolyTensorRealizeSnapshot *s = &snapshots[i];
    if (!success)
      tensor_replace_roots_commit(
          s->tensor, s->tensor->uop_logical, s->physical, s->role, s->device
      );
    else if (s->tensor->logical_policy == POLY_LOGICAL_UNTIL_REALIZE && s->tensor->logical_state == POLY_LOGICAL_AVAILABLE && tensor_exact_logical_resource(ctx, s->tensor) && poly_tensor_retire_logical_resources(ctx, &s->tensor, 1) != 0)
      rc = -1;
    poly_uop_release(ctx, s->physical);
    poly_tensor_release(s->tensor);
  }
  free(snapshots);
  return rc;
}

int poly_tensor_apply_realize_map(
    PolyCtx *ctx,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    PolyDevice device
) {
  return poly_tensor_apply_realize_map_tracked(ctx, from, to, n, device, NULL, NULL);
}

PolyTensor *poly_tensor_find_storage_identity(PolyCtx *ctx, const PolyUOp *storage) {
  if (!ctx || !storage) return NULL;
  PolyTensor *best = NULL;
  int best_score = -1;
  for (int i = 0; i < ctx->n_tensors; i++) {
    PolyTensor *t = ctx->tensors[i];
    if (!t) continue;
    const PolyUOp *logical_identity = poly_uop_get_buffer_identity(t->uop_logical);
    const PolyUOp *physical_identity = poly_uop_get_buffer_identity(t->uop_physical);
    if (logical_identity != storage && physical_identity != storage) continue;
    int score = 0;
    if (t->provenance != POLY_TENSOR_PROVENANCE_UNKNOWN &&
        t->provenance != POLY_TENSOR_PROVENANCE_CONST_INIT)
      score = 1;
    if (score > best_score || (score == best_score && (!best || t->order > best->order))) {
      best = t;
      best_score = score;
    }
  }
  return best;
}

void poly_tensor_ctx_cleanup(PolyCtx *ctx) {
  if (!ctx) return;
  if (ctx->tensors) {
    for (int i = 0; i < ctx->n_tensors; i++)
      free(ctx->tensors[i]);
  }
}

PolyTensor *poly_tensor_retain(PolyTensor *tensor) {
  if (!tensor || !tensor->owner_ctx || tensor->owner_refs == UINT32_MAX) return NULL;
  tensor->owner_refs++;
  return tensor;
}

void poly_tensor_release(PolyTensor *tensor) {
  if (!tensor || !tensor->owner_ctx || tensor->owner_refs == 0) return;
  if (--tensor->owner_refs > 0) return;
  PolyCtx *ctx = tensor->owner_ctx;
  poly_ctx_root_released(ctx, tensor->uop_physical);
  tensor_capture_forget(ctx, tensor);
  PolyTensor *source = tensor->source;
  tensor->source = NULL;
  int slot = tensor->owner_slot;
  if (slot < 0 || slot >= ctx->n_tensors || ctx->tensors[slot] != tensor) {
    slot = -1;
    for (int i = 0; i < ctx->n_tensors; i++)
      if (ctx->tensors[i] == tensor) {
        slot = i;
        break;
      }
  }
  if (slot >= 0) {
    PolyTensor *last = ctx->tensors[--ctx->n_tensors];
    if (slot < ctx->n_tensors) {
      ctx->tensors[slot] = last;
      last->owner_slot = slot;
    }
  }
  tensor->owner_ctx = NULL;
  tensor->owner_slot = -1;
  free(tensor);
  ctx->collection_dirty = true;
  ctx->ir_collection_dirty = true;
  if (source) poly_tensor_release(source);
}

static int tensor_order_cmp(const void *a, const void *b) {
  const PolyTensor *ta = *(PolyTensor *const *)a;
  const PolyTensor *tb = *(PolyTensor *const *)b;
  return ta->order < tb->order ? -1 : ta->order > tb->order;
}

/* C ownership mechanics for Tinygrad call-local Tensor wrappers. Only handles
 * created by this composite call lose their local owner, in creation order so
 * retained `.to()` source edges stay valid. Core reachability separately owns
 * their stable UOp rows. */
static void tensor_release_temporaries(
    PolyCtx *ctx,
    uint64_t first_order,
    PolyTensor **keep,
    int n_keep
) {
  if (!ctx) return;
  int count = 0;
  for (int i = 0; i < ctx->n_tensors; i++)
    if (ctx->tensors[i] && ctx->tensors[i]->order >= first_order) count++;
  if (count == 0) return;
  PolyTensor **created = malloc((size_t)count * sizeof(*created));
  if (!created) return;
  int n_created = 0;
  for (int i = 0; i < ctx->n_tensors; i++)
    if (ctx->tensors[i] && ctx->tensors[i]->order >= first_order)
      created[n_created++] = ctx->tensors[i];
  qsort(created, (size_t)n_created, sizeof(*created), tensor_order_cmp);
  for (int i = 0; i < n_created; i++) {
    bool retained = false;
    for (int j = 0; j < n_keep; j++)
      if (created[i] == keep[j]) {
        retained = true;
        break;
      }
    if (!retained) poly_tensor_release(created[i]);
  }
  free(created);
}

#ifdef POLY_TESTING
static int tensor_alloc_fail_after = -1;
void poly_test_tensor_alloc_fail_after(int count) {
  tensor_alloc_fail_after = count;
}
#endif

PolyTensor *poly_tensor_create_with_roots(
    PolyCtx *ctx,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
) {
  /* Raw logical import may omit physical until explicit placement. A complete
   * physical root may also lack a portable twin after NEVER/unsupported input
   * propagation; default execution remains valid in that state. */
  if (!ctx || (!uop_logical && !uop_physical) ||
      (ctx->logical_policy == POLY_LOGICAL_NEVER && !uop_physical))
    return NULL;

  if (ctx->n_tensors >= ctx->tensors_cap) {
    int new_cap = ctx->tensors_cap ? ctx->tensors_cap * 2 : 64;
    PolyTensor **new_tensors = realloc(ctx->tensors, (size_t)new_cap * sizeof(PolyTensor *));
    if (!new_tensors) return NULL;
    ctx->tensors = new_tensors;
    ctx->tensors_cap = new_cap;
  }

#ifdef POLY_TESTING
  if (tensor_alloc_fail_after == 0) return NULL;
  if (tensor_alloc_fail_after > 0) tensor_alloc_fail_after--;
#endif
  PolyTensor *tensor = calloc(1, sizeof(PolyTensor));
  if (!tensor) return NULL;
  tensor->uop_logical = ctx->logical_policy == POLY_LOGICAL_NEVER ? NULL : uop_logical;
  tensor->uop_physical = uop_physical;
  /* Polygrad logical/placement boundary. The handle snapshots the context
   * policy; changing the context never mutates an existing Tensor contract. */
  tensor->logical_policy = ctx->logical_policy;
  tensor->logical_state = tensor->uop_logical ? POLY_LOGICAL_AVAILABLE
                          : ctx->logical_policy == POLY_LOGICAL_NEVER
                              ? POLY_LOGICAL_NEVER_CONSTRUCTED
                              : POLY_LOGICAL_UNSUPPORTED_RESOURCE;
  tensor->role = role;
  tensor->device = device;
  tensor->order = ctx->next_tensor_order++;
  tensor->provenance = POLY_TENSOR_PROVENANCE_UNKNOWN;
  tensor->owner_ctx = ctx;
  tensor->owner_refs = 1;
  tensor->owner_slot = ctx->n_tensors;

  ctx->tensors[ctx->n_tensors++] = tensor;
  poly_ctx_root_acquired(ctx, uop_physical);
  return tensor;
}

PolyTensor *poly_tensor_create_result(
    PolyCtx *ctx,
    PolyTensor *const *inputs,
    int n_inputs,
    PolyUOp *logical,
    PolyUOp *physical,
    PolyTensorRole role,
    PolyDevice device
) {
  int state = tensor_result_logical_state(ctx, inputs, n_inputs);
  if (state < 0 || !physical || (state == POLY_LOGICAL_AVAILABLE && !logical) ||
      (state != POLY_LOGICAL_AVAILABLE && logical))
    return NULL;
  PolyTensor *out = poly_tensor_create_with_roots(ctx, logical, physical, role, device);
  if (!out) return NULL;
  out->logical_state = (PolyLogicalState)state;
  out->logical_policy =
      state == POLY_LOGICAL_NEVER_CONSTRUCTED ? POLY_LOGICAL_NEVER : ctx->logical_policy;
  return out;
}

PolyTensor *poly_tensor_create_result_like(
    PolyCtx *ctx,
    PolyTensor *input,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
) {
  PolyTensor *inputs[1] = {input};
  return poly_tensor_create_result(ctx, inputs, 1, uop_logical, uop_physical, role, device);
}

PolyUOp *poly_tensor_gradient_target(PolyCtx *ctx, PolyTensor *loss, PolyTensor *candidate) {
  if (!ctx || !loss || !candidate || loss->owner_ctx != ctx || candidate->owner_ctx != ctx)
    return NULL;
  PolyUOp *root = tensor_current_uop(loss), *target = tensor_current_uop(candidate);
  return root && target && poly_dtype_is_float(target->dtype) &&
                 poly_uop_device(target) != POLY_DEVICE_AUTO &&
                 poly_uop_reachable(ctx, root, target)
             ? target
             : NULL;
}

PolyTensor *poly_tensor_gradient(PolyCtx *ctx, PolyTensor *loss, PolyTensor *target) {
  PolyTensor *inputs[] = {loss, target};
  int portable = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (portable < 0 || !tensor_roots_owned_by_ctx(ctx, loss) ||
      !tensor_roots_owned_by_ctx(ctx, target) || poly_uop_ndim(ctx, loss->uop_physical) != 0 ||
      !poly_dtype_is_float(loss->uop_physical->dtype) ||
      !poly_dtype_is_float(target->uop_physical->dtype))
    return NULL;
  /* This native helper cannot invoke a host custom-gradient callback. Do not
   * silently differentiate only AFTER's direct data edge. */
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, loss->uop_physical, &n);
  if (!topo) return NULL;
  for (int i = 0; i < n; i++)
    if (topo[i]->op == POLY_OP_CALL && topo[i]->arg.kind == POLY_ARG_CALL_INFO &&
        topo[i]->arg.call_info && topo[i]->arg.call_info->grad_fxn_key) {
      free(topo);
      return NULL;
    }
  free(topo);
  PolyUOp *physical = poly_uop_grad(ctx, loss->uop_physical, target->uop_physical);
  PolyUOp *logical = portable ? poly_uop_grad(ctx, loss->uop_logical, target->uop_logical) : NULL;
  if (!physical || (portable && !logical)) return NULL;
  PolyTensor *out = poly_tensor_create_result(
      ctx, inputs, 2, logical, physical, POLY_TENSOR_VALUE, target->device
  );
  if (out && poly_uop_device(physical) == POLY_DEVICE_AUTO) {
    PolyTensor *placed = poly_tensor_clone(ctx, out, target->device);
    PolyTensor *paired = placed ? poly_tensor_create_result(
                                      ctx, inputs, 2, logical, placed->uop_physical,
                                      POLY_TENSOR_VALUE, target->device
                                  )
                                : NULL;
    poly_tensor_release(placed);
    poly_tensor_release(out);
    out = paired;
  }
  return out;
}

static PolyUOp *custom_kernel_replace_param(PolyCtx *ctx, PolyUOp *param, const PolyBindings *b) {
  (void)ctx;
  (void)b;
  return poly_map_get(poly_graph_rewrite_userctx(), poly_ptr_hash(param), param, poly_ptr_eq);
}

/* Custom kernels start with positional buffer placeholders. Scalar bindings
 * keep their names/bounds in ALU PARAMs; buffer slots remain dense after them.
 * This conversion belongs to the shared constructor, not language callbacks. */
static PolyUOp *custom_kernel_scalar_params(
    PolyCtx *ctx,
    PolyUOp *body,
    PolyTensor **inputs,
    int n_inputs
) {
  bool has_scalars = false;
  for (int i = 0; i < n_inputs; i++)
    has_scalars |= poly_uop_is_bound_var(inputs[i]->uop_physical);
  if (!has_scalars) return body;
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, body, &n_topo, NULL, false);
  PolyMap *replacements = poly_map_new((size_t)n_topo + 1);
  PolyUPat *pattern = NULL;
  PolyPatternMatcher *matcher = NULL;
  PolyUOp *out = NULL;
  if (!topo || !replacements) goto done;
  for (int j = 0; j < n_topo; j++) {
    PolyUOp *p = topo[j];
    if (p->op != POLY_OP_PARAM || p->arg.kind != POLY_ARG_PARAM || !p->arg.param ||
        poly_uop_is_alu_param(p))
      continue;
    int64_t slot = p->arg.param->slot;
    if (slot < 0 || slot >= n_inputs) continue; /* boundary verifier rejects it */
    PolyUOp *arg = inputs[slot]->uop_physical;
    PolyUOp *replacement = NULL;
    if (poly_uop_is_bound_var(arg)) {
      PolyUOp *variable = arg->src[0];
      if (!poly_dtype_eq(p->dtype, variable->dtype)) goto done;
      PolyParamArg info = *variable->arg.param;
      info.slot = -1;
      replacement = poly_uop(
          ctx, POLY_OP_PARAM, variable->dtype, variable->src, variable->n_src, poly_arg_param(&info)
      );
    } else {
      PolyParamArg info = *p->arg.param;
      for (int i = 0; i < slot; i++)
        info.slot -= poly_uop_is_bound_var(inputs[i]->uop_physical);
      replacement = poly_uop_tagged_arg(
          ctx, p->op, p->dtype, p->src, p->n_src, poly_arg_param(&info), p->tag, p->tag_arg
      );
    }
    if (!replacement) goto done;
    poly_map_set(replacements, poly_ptr_hash(p), p, replacement, poly_ptr_eq);
    if (poly_map_get(replacements, poly_ptr_hash(p), p, poly_ptr_eq) != replacement) goto done;
  }
  /* Renumber simultaneously. A replacement slot may equal another original
   * PARAM; recursive substitution would then alias distinct argument buffers. */
  pattern = poly_upat_allow_any_len(poly_upat_op(POLY_OP_PARAM, NULL, 0, NULL));
  if (!pattern) goto done;
  PolyRule rule = {pattern, custom_kernel_replace_param};
  matcher = poly_pm_new(&rule, 1);
  if (matcher) out = poly_graph_walk_rewrite(ctx, body, NULL, matcher, replacements, false);
done:
  poly_pm_destroy(matcher);
  poly_upat_free(pattern);
  poly_map_destroy(replacements);
  poly_uop_toposort_free(topo);
  return out;
}

int poly_tensor_custom_kernel(
    PolyCtx *ctx,
    PolyUOp *body,
    PolyTensor **inputs,
    int n_inputs,
    uint32_t grad_fxn_key,
    PolyTensor **outputs
) {
  if (!ctx || !body || !poly_ctx_owns_ptr(ctx, body) || n_inputs <= 0 || !inputs || !outputs)
    return -1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return -1;
  PolyUOp **logical_src =
      build_logical ? malloc((size_t)(n_inputs + 1) * sizeof(*logical_src)) : NULL;
  PolyUOp **physical_src = malloc((size_t)(n_inputs + 1) * sizeof(*physical_src));
  if ((build_logical && !logical_src) || !physical_src) {
    free(logical_src);
    free(physical_src);
    return -1;
  }
  if (build_logical) logical_src[0] = body;
  physical_src[0] = body;
  for (int i = 0; i < n_inputs; i++) {
    outputs[i] = NULL;
    if (!tensor_roots_owned_by_ctx(ctx, inputs[i])) {
      free(logical_src);
      free(physical_src);
      return -1;
    }
    if (build_logical) logical_src[i + 1] = inputs[i]->uop_logical;
    physical_src[i + 1] = inputs[i]->uop_physical;
  }

  body = custom_kernel_scalar_params(ctx, body, inputs, n_inputs);
  if (!body) {
    free(logical_src);
    free(physical_src);
    return -1;
  }
  physical_src[0] = body;
  if (build_logical) logical_src[0] = body;

  /* Tinygrad 2026-08-22/a9069c177a9d UOp.custom_kernel creates one opaque
   * CALL over the exact ordered sources, then returns AFTER(source, same_call)
   * for every source (uop/ops.py:1178-1192). Build that topology separately
   * for retained logical and mandatory physical occurrences. */
  PolyCallInfo call_info = {
      .name = NULL,
      .precompile = false,
      .precompile_backward = false,
      .has_grad_fxn = grad_fxn_key != 0,
      .grad_fxn_key = grad_fxn_key,
      .has_aux = false,
  };
  PolyUOp *physical_call = poly_uop(
      ctx, POLY_OP_CALL, POLY_VOID, physical_src, n_inputs + 1, poly_arg_call_info(&call_info)
  );
  PolyUOp *logical_call = build_logical ? poly_uop(
                                              ctx, POLY_OP_CALL, POLY_VOID, logical_src,
                                              n_inputs + 1, poly_arg_call_info(&call_info)
                                          )
                                        : NULL;
  if (!physical_call || (build_logical && !logical_call)) {
    free(logical_src);
    free(physical_src);
    return -1;
  }

  int rc = 0;
  for (int i = 0; i < n_inputs; i++) {
    PolyUOp *physical_after_src[2] = {physical_src[i + 1], physical_call};
    PolyUOp *physical_after = poly_uop(
        ctx, POLY_OP_AFTER, physical_src[i + 1]->dtype, physical_after_src, 2, poly_arg_none()
    );
    PolyUOp *logical_after = NULL;
    if (build_logical) {
      PolyUOp *logical_after_src[2] = {logical_src[i + 1], logical_call};
      logical_after = poly_uop(
          ctx, POLY_OP_AFTER, logical_src[i + 1]->dtype, logical_after_src, 2, poly_arg_none()
      );
    }
    if (!physical_after || (build_logical && !logical_after) ||
        !(outputs[i] = poly_tensor_create_result(
              ctx, inputs, n_inputs, logical_after, physical_after, POLY_TENSOR_VALUE,
              inputs[i]->device
          ))) {
      rc = -1;
      break;
    }
    outputs[i]->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  }

  free(logical_src);
  free(physical_src);
  return rc;
}

typedef struct {
  PolyCtx *ctx;
  PolyUOp **call_uops;
  PolyUOp **params;
  int n_call_uops;
  int cap_call_uops;
  int cap_params;
  PolyMap *memo;
  PolyMap *invalid_outputs;
  bool failed;
} PolyTensorFunctionCapture;

typedef struct {
  PolyUOp *u;
  int stage;
} PolyTensorFunctionFrame;

static bool tensor_function_vec_push(PolyUOp ***items, int *n, int *cap, PolyUOp *item) {
  if (!items || !n || !cap || !item) return false;
  if (*n >= *cap) {
    int next = *cap ? *cap * 2 : 16;
    PolyUOp **grown = realloc(*items, (size_t)next * sizeof(*grown));
    if (!grown) return false;
    *items = grown;
    *cap = next;
  }
  (*items)[(*n)++] = item;
  return true;
}

static bool tensor_function_frame_push(
    PolyTensorFunctionFrame **items,
    int *n,
    int *cap,
    PolyTensorFunctionFrame item
) {
  if (!items || !n || !cap) return false;
  if (*n >= *cap) {
    int next = *cap ? *cap * 2 : 256;
    PolyTensorFunctionFrame *grown = realloc(*items, (size_t)next * sizeof(*grown));
    if (!grown) return false;
    *items = grown;
    *cap = next;
  }
  (*items)[(*n)++] = item;
  return true;
}

static bool tensor_function_contains_op(PolyUOp *root, PolyOps op) {
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(NULL, root, &n);
  if (!topo) return false;
  bool found = false;
  for (int i = 0; i < n; i++)
    if (topo[i] && topo[i]->op == op) {
      found = true;
      break;
    }
  poly_uop_toposort_free(topo);
  return found;
}

/* Pinned UOp.buf_uop for the FUNCTION capture patterns used by function.py.
 * Movement and MULTI are views, AFTER exposes its value storage, and
 * CONTIGUOUS walks the first-source chain to the first storage definition. */
static PolyUOp *tensor_function_buf_uop(PolyUOp *u) {
  if (!u) return NULL;
  if (u->op == POLY_OP_BUFFER || u->op == POLY_OP_PARAM) return u;
  if (u->op == POLY_OP_AFTER && u->n_src > 0) return tensor_function_buf_uop(u->src[0]);
  while (u && u->n_src > 0 && u->op != POLY_OP_BUFFER && u->op != POLY_OP_PARAM &&
         u->op != POLY_OP_STAGE && u->op != POLY_OP_MSTACK) {
    if (u->op == POLY_OP_FUNCTION || u->op == POLY_OP_CALL) return NULL;
    u = u->src[0];
  }
  return u;
}

static PolyUOp *tensor_function_param_like(PolyCtx *ctx, int slot, PolyUOp *like) {
  /* The current public FUNCTION slice is scalar-device. Axis-bearing PARAMs
   * already have a separate pinned multi lowering; fail closed here until the
   * decorator's sharded construction gate is added. */
  int axis = -1;
  if (poly_uop_axis(ctx, like, &axis)) return NULL;
  return poly_uop_param(ctx, slot, like);
}

static int tensor_function_find_call_uop(PolyTensorFunctionCapture *capture, PolyUOp *u) {
  if (!capture || !u) return -1;
  for (int i = 0; i < capture->n_call_uops; i++)
    if (capture->call_uops[i] == u) return i;
  return -1;
}

static bool tensor_function_add_call_uop(
    PolyTensorFunctionCapture *capture,
    PolyUOp *call_uop,
    PolyUOp *param_like
) {
  if (!capture || !call_uop || !param_like) return false;
  if (tensor_function_find_call_uop(capture, call_uop) >= 0) return true;
  PolyUOp *param = tensor_function_param_like(capture->ctx, capture->n_call_uops, param_like);
  if (!param) return false;
  if (!tensor_function_vec_push(
          &capture->call_uops, &capture->n_call_uops, &capture->cap_call_uops, call_uop
      ))
    return false;
  int n_params = capture->n_call_uops - 1;
  if (!tensor_function_vec_push(&capture->params, &n_params, &capture->cap_params, param))
    return false;
  return true;
}

static bool tensor_function_is_invalid_output(PolyTensorFunctionCapture *capture, PolyUOp *buf) {
  return capture && capture->invalid_outputs && buf &&
         poly_map_get(capture->invalid_outputs, poly_ptr_hash(buf), buf, poly_ptr_eq) != NULL;
}

static PolyUOp *tensor_function_capture_match(PolyTensorFunctionCapture *capture, PolyUOp *u) {
  if (!capture || !u) return NULL;
  bool direct = u->op == POLY_OP_BUFFER;
  bool boundary = (u->op == POLY_OP_AFTER || u->op == POLY_OP_CONTIGUOUS) &&
                  !tensor_function_contains_op(u, POLY_OP_PARAM) &&
                  tensor_function_contains_op(u, POLY_OP_BUFFER);
  if (!direct && !boundary) return NULL;
  PolyUOp *buf = tensor_function_buf_uop(u);
  if (!buf || tensor_function_is_invalid_output(capture, buf)) return NULL;
  /* Pinned function.py:add_to_ctx appends the matched occurrence `x`; its
   * buf_uop is consulted only for invalid-output exclusion. Distinct views or
   * CONTIGUOUS values over one storage remain distinct ordered inputs. */
  if (tensor_function_find_call_uop(capture, u) >= 0) return NULL;
  if (!tensor_function_add_call_uop(capture, u, u)) {
    capture->failed = true;
    return NULL;
  }
  return capture->params[capture->n_call_uops - 1];
}

static PolyUOp *tensor_function_capture_implicit(
    PolyTensorFunctionCapture *capture,
    PolyUOp *root
) {
  if (!capture || !root || !capture->memo) return NULL;
  PolyTensorFunctionFrame *stack = NULL;
  int n_stack = 0, cap_stack = 0;
  if (!tensor_function_frame_push(
          &stack, &n_stack, &cap_stack, (PolyTensorFunctionFrame){.u = root, .stage = 0}
      ))
    return NULL;

  while (!capture->failed && n_stack > 0) {
    PolyTensorFunctionFrame frame = stack[--n_stack];
    PolyUOp *u = frame.u;
    if (poly_map_get(capture->memo, poly_ptr_hash(u), u, poly_ptr_eq)) continue;
    if (frame.stage == 0) {
      PolyUOp *matched = tensor_function_capture_match(capture, u);
      if (capture->failed) break;
      if (matched) {
        poly_map_set(capture->memo, poly_ptr_hash(u), u, matched, poly_ptr_eq);
        continue;
      }
      if ((u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION) && u->n_src > 0)
        poly_map_set(capture->memo, poly_ptr_hash(u->src[0]), u->src[0], u->src[0], poly_ptr_eq);
      if (!tensor_function_frame_push(
              &stack, &n_stack, &cap_stack, (PolyTensorFunctionFrame){.u = u, .stage = 1}
          )) {
        capture->failed = true;
        break;
      }
      int first = (u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION) ? 1 : 0;
      for (int i = u->n_src - 1; i >= first; i--)
        if (!poly_map_get(capture->memo, poly_ptr_hash(u->src[i]), u->src[i], poly_ptr_eq) &&
            !tensor_function_frame_push(
                &stack, &n_stack, &cap_stack, (PolyTensorFunctionFrame){.u = u->src[i], .stage = 0}
            )) {
          capture->failed = true;
          break;
        }
    } else {
      PolyUOp *src_stack[16];
      PolyUOp **src = u->n_src > 16 ? malloc((size_t)u->n_src * sizeof(*src)) : src_stack;
      if (!src) {
        capture->failed = true;
        break;
      }
      bool changed = false;
      for (int i = 0; i < u->n_src; i++) {
        PolyUOp *mapped =
            poly_map_get(capture->memo, poly_ptr_hash(u->src[i]), u->src[i], poly_ptr_eq);
        src[i] = mapped ? mapped : u->src[i];
        if (src[i] != u->src[i]) changed = true;
      }
      PolyUOp *result = u;
      if (changed)
        result = (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
                     ? poly_uop_tagged_arg(
                           capture->ctx, u->op, u->dtype, src, u->n_src, u->arg, u->tag, u->tag_arg
                       )
                     : poly_uop(capture->ctx, u->op, u->dtype, src, u->n_src, u->arg);
      if (src != src_stack) free(src);
      if (!result) {
        capture->failed = true;
        break;
      }
      poly_map_set(capture->memo, poly_ptr_hash(u), u, result, poly_ptr_eq);
    }
  }
  free(stack);
  return capture->failed ? NULL
                         : poly_map_get(capture->memo, poly_ptr_hash(root), root, poly_ptr_eq);
}

static void tensor_function_collect_invalid_outputs(
    PolyTensorFunctionCapture *capture,
    PolyUOp **roots,
    int n_roots
) {
  if (!capture || !roots || n_roots <= 0) return;
  for (int r = 0; r < n_roots; r++) {
    int n = 0;
    PolyUOp **topo = poly_uop_toposort_alloc(capture->ctx, roots[r], &n);
    if (!topo) {
      capture->failed = true;
      return;
    }
    for (int i = 0; i < n; i++) {
      PolyUOp *u = topo[i];
      if (!u || u->op != POLY_OP_STORE || u->n_src != 2) continue;
      PolyUOp *value = u->src[1];
      while (value &&
             (poly_opset_has(POLY_GROUP_MOVEMENT, value->op) || value->op == POLY_OP_UNSHARD ||
              value->op == POLY_OP_DETACH) &&
             value->n_src > 0)
        value = value->src[0];
      PolyUOp *buf = tensor_function_buf_uop(u->src[0]);
      if (value && value->op == POLY_OP_CONST && value->arg.kind == POLY_ARG_INVALID && buf &&
          !poly_buffer_is_allocated(capture->ctx, buf))
        poly_map_set(capture->invalid_outputs, poly_ptr_hash(buf), buf, buf, poly_ptr_eq);
    }
    poly_uop_toposort_free(topo);
  }
}

static int tensor_function_build_surface(
    PolyCtx *ctx,
    PolyUOp **roots,
    int n_roots,
    PolyUOp **ordered_inputs,
    int n_inputs,
    const char *name,
    bool allow_implicit,
    bool precompile,
    bool precompile_backward,
    PolyUOp **out_roots
) {
  if (!ctx || !roots || n_roots <= 0 || !out_roots || n_inputs < 0 ||
      (n_inputs > 0 && !ordered_inputs))
    return -1;
  PolyTensorFunctionCapture capture = {
      .ctx = ctx,
      .memo = poly_map_new(256),
      .invalid_outputs = poly_map_new(32),
  };
  PolyUOp **from = NULL, **subbed = NULL;
  int from_n = 0, from_cap = 0;
  int rc = -1;
  if (!capture.memo || !capture.invalid_outputs) goto done;

  for (int i = 0; i < n_inputs; i++) {
    PolyUOp *input = ordered_inputs[i];
    if (!input || tensor_function_find_call_uop(&capture, input) >= 0) continue;
    if (!tensor_function_add_call_uop(&capture, input, input) ||
        !tensor_function_vec_push(&from, &from_n, &from_cap, input))
      goto done;
  }
  int n_explicit = capture.n_call_uops;
  subbed = malloc((size_t)n_roots * sizeof(*subbed));
  if (!subbed) goto done;
  if (from_n > 0 &&
      poly_uop_substitute_many(ctx, roots, n_roots, from, capture.params, from_n, subbed) != 0)
    goto done;
  if (from_n == 0)
    for (int i = 0; i < n_roots; i++)
      subbed[i] = roots[i];

  tensor_function_collect_invalid_outputs(&capture, subbed, n_roots);
  if (capture.failed) goto done;
  for (int i = 0; i < n_roots; i++) {
    PolyUOp *rewritten = tensor_function_capture_implicit(&capture, subbed[i]);
    if (!rewritten) goto done;
    subbed[i] = rewritten;
  }
  if (!allow_implicit && capture.n_call_uops > n_explicit) {
    rc = -2;
    goto done;
  }

  PolyUOp *body = poly_uop(ctx, POLY_OP_TUPLE, POLY_VOID, subbed, n_roots, poly_arg_none());
  PolyUOp **function_src = malloc((size_t)(capture.n_call_uops + 1) * sizeof(*function_src));
  if (!body || !function_src) {
    free(function_src);
    goto done;
  }
  function_src[0] = body;
  for (int i = 0; i < capture.n_call_uops; i++)
    function_src[i + 1] = capture.call_uops[i];
  PolyCallInfo call_info = {
      .name = name && name[0] ? name : NULL,
      .precompile = precompile,
      .precompile_backward = precompile_backward,
      .has_grad_fxn = false,
      .grad_fxn_key = 0,
      .has_aux = false,
  };
  PolyUOp *function = poly_uop(
      ctx, POLY_OP_FUNCTION, POLY_VOID, function_src, capture.n_call_uops + 1,
      poly_arg_call_info(&call_info)
  );
  free(function_src);
  if (!function) goto done;
  for (int i = 0; i < n_roots; i++) {
    out_roots[i] = poly_uop1(ctx, POLY_OP_GETTUPLE, subbed[i]->dtype, function, poly_arg_int(i));
    if (!out_roots[i]) goto done;
  }
  rc = 0;

done:
  free(from);
  free(subbed);
  free(capture.call_uops);
  free(capture.params);
  if (capture.memo) poly_map_destroy(capture.memo);
  if (capture.invalid_outputs) poly_map_destroy(capture.invalid_outputs);
  return rc;
}

int poly_tensor_function(
    PolyCtx *ctx,
    PolyTensor **results,
    int n_results,
    PolyUOp **input_logical_roots,
    PolyUOp **input_physical_roots,
    int n_inputs,
    const char *name,
    bool allow_implicit,
    bool precompile,
    bool precompile_backward,
    PolyTensor **outputs
) {
  if (!ctx || !results || n_results <= 0 || !outputs || n_inputs < 0) return -1;
  int build_logical = poly_tensor_result_builds_logical(ctx, results, n_results);
  if (build_logical < 0 ||
      (n_inputs > 0 && (!input_physical_roots || (build_logical && !input_logical_roots))))
    return -1;
  PolyUOp **logical_roots =
      build_logical ? calloc((size_t)n_results, sizeof(*logical_roots)) : NULL;
  PolyUOp **physical_roots = calloc((size_t)n_results, sizeof(*physical_roots));
  PolyUOp **logical_inputs =
      build_logical && n_inputs > 0 ? calloc((size_t)n_inputs, sizeof(*logical_inputs)) : NULL;
  PolyUOp **physical_inputs =
      n_inputs > 0 ? calloc((size_t)n_inputs, sizeof(*physical_inputs)) : NULL;
  PolyUOp **logical_out = build_logical ? calloc((size_t)n_results, sizeof(*logical_out)) : NULL;
  PolyUOp **physical_out = calloc((size_t)n_results, sizeof(*physical_out));
  int rc = -1;
  if ((build_logical && (!logical_roots || !logical_out)) || !physical_roots || !physical_out ||
      (n_inputs > 0 && (!physical_inputs || (build_logical && !logical_inputs))))
    goto done;
  for (int i = 0; i < n_results; i++) {
    outputs[i] = NULL;
    if (!tensor_roots_owned_by_ctx(ctx, results[i])) goto done;
    if (build_logical) logical_roots[i] = results[i]->uop_logical;
    physical_roots[i] = results[i]->uop_physical;
  }
  int selected = 0;
  for (int i = 0; i < n_inputs; i++) {
    PolyUOp *logical = build_logical ? input_logical_roots[i] : NULL;
    PolyUOp *physical = input_physical_roots[i];
    if (!physical || !poly_ctx_owns_ptr(ctx, physical) ||
        (build_logical && (!logical || !poly_ctx_owns_ptr(ctx, logical))))
      goto done;
    if (!poly_uop_device_uop_cached(ctx, physical, NULL)) continue;
    if (build_logical) logical_inputs[selected] = logical;
    physical_inputs[selected] = physical;
    selected++;
  }
  rc = tensor_function_build_surface(
      ctx, physical_roots, n_results, physical_inputs, selected, name, allow_implicit, precompile,
      precompile_backward, physical_out
  );
  if (rc != 0) goto done;
  if (build_logical) {
    rc = tensor_function_build_surface(
        ctx, logical_roots, n_results, logical_inputs, selected, name, true, precompile,
        precompile_backward, logical_out
    );
    if (rc != 0) goto done;
  }
  for (int i = 0; i < n_results; i++) {
    outputs[i] = poly_tensor_create_result(
        ctx, results, n_results, build_logical ? logical_out[i] : NULL, physical_out[i],
        POLY_TENSOR_VALUE, poly_uop_device(physical_out[i])
    );
    if (!outputs[i]) {
      rc = -1;
      goto done;
    }
    outputs[i]->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  }
  rc = 0;

done:
  free(logical_roots);
  free(physical_roots);
  free(logical_inputs);
  free(physical_inputs);
  free(logical_out);
  free(physical_out);
  return rc;
}

static PolyTensor *tensor_empty_uop_result(
    PolyCtx *ctx,
    PolyDType scalar_dtype,
    PolyUOp **dims,
    int ndim,
    PolyUOp *device_uop,
    PolyTensor *const *inputs,
    int n_inputs
) {
  /* tinygrad@2026-08-22/a9069c177a9d CreationMixin.empty uses every symbolic
   * dimension's vmax for storage, then RESHAPE(max_shape).shrink_to(shape)
   * (mixin/creation.py:23-40, uop/ops.py:1752). Polygrad constructs that exact
   * physical graph and its approved deviceless logical peer with one slot. */
  /* Backend extraction permits symbolic accelerator ordinals for placement;
   * construction admission must use the strict supported-name lookup. */
  PolyDevice device = device_uop && device_uop->arg.kind == POLY_ARG_STRING
                          ? poly_device_by_name(device_uop->arg.str)
                          : POLY_DEVICE_AUTO;
  bool disk = device == POLY_DEVICE_DISK && device_uop && device_uop->arg.kind == POLY_ARG_STRING &&
              strlen(device_uop->arg.str) > 5;
  int logical_state = tensor_result_logical_state(ctx, inputs, n_inputs);
  if (logical_state < 0 || ndim < 0 || ndim > POLY_MAX_DIMS || (ndim > 0 && !dims) ||
      (!disk && !poly_device_can_execute(device)) || poly_dtype_is_weak(scalar_dtype))
    return NULL;
  bool build_logical = logical_state == POLY_LOGICAL_AVAILABLE;

  int64_t max_shape[POLY_MAX_DIMS];
  int64_t numel = 1;
  for (int i = 0; i < ndim; i++) {
    if (!dims[i] || !poly_ctx_owns_ptr(ctx, dims[i])) return NULL;
    int64_t lo = 0, hi = 0;
    poly_uop_minmax(ctx, dims[i], &lo, &hi);
    if (lo < 0 || hi < 0 || (hi != 0 && numel > INT64_MAX / hi)) return NULL;
    max_shape[i] = hi;
    numel *= hi;
  }

  int64_t slot = poly_ctx_next_unique_id(ctx);
  PolyUOp *physical = poly_uop_new_buffer(ctx, device_uop, numel, scalar_dtype, slot);
  if (!physical) return NULL;

  if (ndim != 1 || max_shape[0] != numel) {
    physical = poly_uop_reshape(ctx, physical, max_shape, ndim);
    if (!physical) return NULL;
  }

  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *starts[POLY_MAX_DIMS];
  if (!zero) return NULL;
  for (int i = 0; i < ndim; i++)
    starts[i] = zero;
  physical = poly_uop_shrink_symbolic(ctx, physical, starts, dims, ndim);
  if (!physical) return NULL;

  PolyUOp *logical = NULL;
  if (build_logical) {
    logical = poly_uop_new_logical_buffer_with_slot(ctx, scalar_dtype, numel, slot);
    if (!logical) return NULL;
    if (ndim != 1 || max_shape[0] != numel)
      logical = poly_uop_reshape(ctx, logical, max_shape, ndim);
    if (logical) logical = poly_uop_shrink_symbolic(ctx, logical, starts, dims, ndim);
    if (!logical) return NULL;
  }
  return poly_tensor_create_result(
      ctx, inputs, n_inputs, logical, physical, POLY_TENSOR_VALUE, device
  );
}

PolyTensor *poly_tensor_empty_uop(
    PolyCtx *ctx,
    PolyDType scalar_dtype,
    PolyUOp **dims,
    int ndim,
    PolyDevice device
) {
  return tensor_empty_uop_result(
      ctx, scalar_dtype, dims, ndim, poly_device_uop(ctx, device), NULL, 0
  );
}

PolyTensor *poly_tensor_empty(
    PolyCtx *ctx,
    PolyDType scalar_dtype,
    const int64_t *dims,
    int ndim,
    PolyDevice device
) {
  if (!ctx || ndim < 0 || ndim > POLY_MAX_DIMS || (ndim > 0 && !dims)) return NULL;
  PolyUOp *shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    shape[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(dims[i]));
    if (!shape[i]) return NULL;
  }
  return poly_tensor_empty_uop(ctx, scalar_dtype, shape, ndim, device);
}

PolyTensor *poly_tensor_empty_uop_name(
    PolyCtx *ctx,
    PolyDType scalar_dtype,
    PolyUOp **dims,
    int ndim,
    const char *device
) {
  /* CreationMixin.empty constructs storage, not a kernel: DISK is admitted
   * without opening a file. Retain the path in BUFFER's DEVICE identity;
   * never manufacture a CPU buffer and COPY it to make empty storage. */
  return tensor_empty_uop_result(
      ctx, scalar_dtype, dims, ndim, poly_device_uop_from_name(ctx, device), NULL, 0
  );
}

PolyTensor *poly_tensor_from_host(
    PolyCtx *ctx,
    void *ptr,
    size_t nbytes,
    PolyDType scalar_dtype,
    const int64_t *dims,
    int ndim
) {
  /* tinygrad@2026-08-22/a9069c177a9d UOp._frompy creates a PYTHON
   * BUFFER(shape, ParamArg), then COPY(value, arg=device) when needed
   * (uop/ops.py:828-839). Polygrad keeps a device-free logical twin but
   * attaches bytes only to the physical source. */
  if (!ctx || ndim < 1 || ndim > POLY_MAX_DIMS || !dims) return NULL;
  bool build_logical = tensor_logical_requested(ctx);

  int64_t numel = 1;
  for (int i = 0; i < ndim; i++) {
    if (dims[i] < 0 || (dims[i] != 0 && numel > INT64_MAX / dims[i])) return NULL;
    numel *= dims[i];
  }
  int itemsize = poly_dtype_itemsize(scalar_dtype);
  if (itemsize <= 0 || (uint64_t)numel > SIZE_MAX / (size_t)itemsize ||
      nbytes != (size_t)numel * (size_t)itemsize)
    return NULL;

  PolyUOp *unique =
      poly_uop0(ctx, POLY_OP_UNIQUE, POLY_VOID, poly_arg_int(poly_ctx_next_unique_id(ctx)));
  PolyDevice source_device = POLY_DEVICE_AUTO;
  PolyUOp *physical = unique ? poly_buffer_from_host_unique(
                                   ctx, unique, scalar_dtype, numel, ptr, nbytes, &source_device
                               )
                             : NULL;
  PolyUOp *logical = build_logical && unique
                         ? poly_uop1(ctx, POLY_OP_BUFFER, scalar_dtype, unique, poly_arg_int(numel))
                         : NULL;
  if (!physical || (build_logical && !logical)) return NULL;

  if (ndim != 1 || dims[0] != numel) {
    physical = poly_uop_reshape(ctx, physical, (int64_t *)dims, ndim);
    if (build_logical) logical = poly_uop_reshape(ctx, logical, (int64_t *)dims, ndim);
    if (!physical || (build_logical && !logical)) return NULL;
  }
  /* Tinygrad 2026-08-22/a9069c177a9d UOp._frompy creates and shapes the
   * PYTHON source before any dtype cast or requested-device COPY
   * (uop/ops.py:828-839). This primitive owns only that source stage; Tensor
   * constructors compose cast then poly_tensor_to_device in the same order. */
  PolyTensor *tensor =
      poly_tensor_create_with_roots(ctx, logical, physical, POLY_TENSOR_VALUE, source_device);
  if (tensor) tensor->provenance = POLY_TENSOR_PROVENANCE_CONST_INIT;
  return tensor;
}

int poly_tensor_replace_roots(
    PolyCtx *ctx,
    PolyTensor *tensor,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
) {
  bool has_logical = tensor && (tensor->logical_state == POLY_LOGICAL_AVAILABLE ||
                                tensor->logical_state == POLY_LOGICAL_RETIRED);
  if (!tensor_roots_owned_by_ctx(ctx, tensor) || !poly_ctx_owns_ptr(ctx, uop_physical) ||
      (uop_logical && !poly_ctx_owns_ptr(ctx, uop_logical)) || has_logical != (uop_logical != NULL))
    return -1;
  /* Retirement describes the current producer, not the wrapper's lifetime.
   * Mutation installs a new expression over the retired storage leaf; it does
   * not recover history discarded by earlier materialization. */
  if (uop_logical && uop_logical != tensor->uop_logical)
    tensor->logical_state = POLY_LOGICAL_AVAILABLE;
  tensor_replace_roots_commit(tensor, uop_logical, uop_physical, role, device);
  return 0;
}

int poly_tensor_set_physical(
    PolyCtx *ctx,
    PolyTensor *tensor,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
) {
  bool has_logical = tensor && (tensor->logical_state == POLY_LOGICAL_AVAILABLE ||
                                tensor->logical_state == POLY_LOGICAL_RETIRED);
  if (!tensor_roots_owned_by_ctx(ctx, tensor) || !poly_ctx_owns_ptr(ctx, uop_physical) ||
      has_logical != (tensor->uop_logical != NULL))
    return -1;
  tensor_replace_roots_commit(tensor, tensor->uop_logical, uop_physical, role, device);
  return 0;
}

static bool tensor_promote(PolyCtx *ctx, PolyUOp **value, PolyDType common) {
  if (!ctx || !value || !*value) return false;
  *value = poly_uop_elementwise_promote(ctx, *value, common);
  return *value != NULL;
}

static PolyUOp *tensor_sub_promoted(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  if (!ctx || !a || !b) return NULL;
  PolyUOp *neg_b = NULL;
  if (poly_dtype_is_bool(b->dtype)) {
    PolyUOp *truth = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
    neg_b = truth ? poly_uop_alu2(ctx, POLY_OP_CMPNE, b, truth) : NULL;
  } else {
    PolyUOp *minus_one =
        poly_dtype_is_float(b->dtype)
            ? poly_uop0(ctx, POLY_OP_CONST, poly_dtype_weak(b->dtype), poly_arg_float(-1.0))
            : poly_uop0(ctx, POLY_OP_CONST, poly_dtype_weak(b->dtype), poly_arg_int(-1));
    neg_b = minus_one ? poly_uop_alu2(ctx, POLY_OP_MUL, b, minus_one) : NULL;
  }
  return neg_b ? poly_uop_alu2(ctx, POLY_OP_ADD, a, neg_b) : NULL;
}

/* Current tinygrad Tensor._apply_uop/Tensor.alu builds an operation directly
 * from the ordered current Tensor.uop operands (tensor.py:128-140). Keep the
 * active retained logical twin independent, but never derive the executable
 * result by substituting logical pointers: two ordered occurrences may share
 * one logical UOp and still have different current physical roots. */
static PolyTensor *tensor_alu(PolyCtx *ctx, PolyOps op, PolyTensor **inputs, int n) {
  if (!ctx || !inputs || n < 1 || n > 3) return NULL;
  PolyOpSet expected_group = n == 1   ? POLY_GROUP_UNARY
                             : n == 2 ? POLY_GROUP_BINARY
                                      : POLY_GROUP_TERNARY;
  if (!poly_opset_has(expected_group, op)) return NULL;
  PolyUOp *logical_src[3] = {0};
  PolyUOp *physical_src[3] = {0};
  int logical_state = tensor_result_logical_state(ctx, inputs, n);
  if (logical_state < 0) return NULL;
  bool build_logical = logical_state == POLY_LOGICAL_AVAILABLE;
  PolyDevice device = POLY_DEVICE_AUTO;
  if (!tensor_operand_device(ctx, inputs, n, &device)) return NULL;
  for (int i = 0; i < n; i++) {
    PolyTensor *input = inputs[i];
    if (!input) return NULL;
    logical_src[i] = build_logical ? input->uop_logical : NULL;
    physical_src[i] = tensor_current_uop(input);
    if (!physical_src[i]) return NULL;
    if (op == POLY_OP_AND || op == POLY_OP_OR || op == POLY_OP_XOR || op == POLY_OP_SHL ||
        op == POLY_OP_SHR) {
      /* Reject invalid typed graphs at the common Tensor boundary, including
       * a float RHS that frontend checks of only the receiver would miss. */
      PolyDType dt = physical_src[i]->dtype;
      if (!poly_dtype_is_int(dt) && !poly_dtype_is_bool(dt)) return NULL;
      if (build_logical) {
        dt = logical_src[i]->dtype;
        if (!poly_dtype_is_int(dt) && !poly_dtype_is_bool(dt)) return NULL;
      }
    }
  }

  int promote_from = 0;
  if (op == POLY_OP_WHERE) {
    if (!poly_dtype_is_bool(physical_src[0]->dtype) ||
        (build_logical && !poly_dtype_is_bool(logical_src[0]->dtype)))
      return NULL;
    promote_from = 1;
  }
  if (n - promote_from >= 2) {
    PolyDType common = physical_src[promote_from]->dtype;
    for (int i = promote_from + 1; i < n; i++)
      if (!poly_dtype_least_upper(common, physical_src[i]->dtype, &common)) return NULL;
    for (int i = promote_from; i < n; i++)
      if (!tensor_promote(ctx, &physical_src[i], common)) return NULL;
    if (build_logical)
      for (int i = promote_from; i < n; i++)
        if (!tensor_promote(ctx, &logical_src[i], common)) return NULL;
  }

  PolyUOp *logical = NULL;
  PolyUOp *physical = NULL;
  switch (n) {
  case 1:
    physical = poly_uop_alu1(ctx, op, physical_src[0]);
    if (build_logical) logical = poly_uop_alu1(ctx, op, logical_src[0]);
    break;
  case 2:
    /* Current Tensor.sub is composed ADD/MUL after one promotion pass
     * (mixin/elementwise.py:108-119). Keep raw SUB for imported IR. */
    physical = op == POLY_OP_SUB ? tensor_sub_promoted(ctx, physical_src[0], physical_src[1])
                                 : poly_uop_alu2(ctx, op, physical_src[0], physical_src[1]);
    if (build_logical)
      logical = op == POLY_OP_SUB ? tensor_sub_promoted(ctx, logical_src[0], logical_src[1])
                                  : poly_uop_alu2(ctx, op, logical_src[0], logical_src[1]);
    break;
  case 3:
    physical = poly_uop_alu3(ctx, op, physical_src[0], physical_src[1], physical_src[2]);
    if (build_logical)
      logical = poly_uop_alu3(ctx, op, logical_src[0], logical_src[1], logical_src[2]);
    break;
  }
  if (!physical || (build_logical && !logical)) return NULL;

  PolyTensor *out =
      poly_tensor_create_result(ctx, inputs, n, logical, physical, POLY_TENSOR_VALUE, device);
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

PolyTensor *poly_tensor_alu1(PolyCtx *ctx, PolyOps op, PolyTensor *src) {
  PolyTensor *inputs[1] = {src};
  return tensor_alu(ctx, op, inputs, 1);
}

PolyTensor *poly_tensor_alu2(PolyCtx *ctx, PolyOps op, PolyTensor *a, PolyTensor *b) {
  PolyTensor *inputs[2] = {a, b};
  return tensor_alu(ctx, op, inputs, 2);
}

PolyTensor *poly_tensor_alu3(
    PolyCtx *ctx,
    PolyOps op,
    PolyTensor *a,
    PolyTensor *b,
    PolyTensor *c
) {
  PolyTensor *inputs[3] = {a, b, c};
  return tensor_alu(ctx, op, inputs, 3);
}

static int uop_shape(PolyCtx *ctx, PolyUOp *u, int64_t *out_shape);

/* Pinned tinygrad Tensor.cast/bitcast applies UOp.cast/bitcast directly to the
 * one current Tensor.uop (tensor.py:862-904, uop/ops.py:513-521). Polygrad keeps
 * its retained logical twin, but the executable operation is built directly
 * from the exact current physical occurrence and stored even when CSE makes
 * both results pointer-identical. */
static PolyTensor *tensor_dtype_result(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyDType target,
    bool bitcast
) {
  PolyTensor *inputs[1] = {src};
  int logical_state = tensor_result_logical_state(ctx, inputs, 1);
  if (logical_state < 0) return NULL;
  bool build_logical = logical_state == POLY_LOGICAL_AVAILABLE;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *physical =
      bitcast ? poly_uop_bitcast(ctx, current, target) : poly_uop_cast(ctx, current, target);
  PolyUOp *logical = build_logical ? (bitcast ? poly_uop_bitcast(ctx, src->uop_logical, target)
                                              : poly_uop_cast(ctx, src->uop_logical, target))
                                   : NULL;
  if (!physical || (build_logical && !logical)) return NULL;
  /* Current UOp._shape raises on a statically non-divisible final byte
   * extent while DTypeMixin._wrap_uop constructs the Tensor
   * (uop/ops.py:404-411, mixin/dtype.py:35-50). Keep that validation in the
   * shared C Tensor boundary so Python, JavaScript, and direct C agree. */
  if (bitcast &&
      (poly_uop_ndim(ctx, physical) < 0 || (build_logical && poly_uop_ndim(ctx, logical) < 0)))
    return NULL;
  PolyTensor *out =
      poly_tensor_create_result(ctx, inputs, 1, logical, physical, POLY_TENSOR_VALUE, src->device);
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

PolyTensor *poly_tensor_cast(PolyCtx *ctx, PolyTensor *src, PolyDType dtype) {
  return tensor_dtype_result(ctx, src, dtype, false);
}

PolyTensor *poly_tensor_bitcast(PolyCtx *ctx, PolyTensor *src, PolyDType target) {
  PolyUOp *current = tensor_current_uop(src);
  if (!ctx || !src || !current) return NULL;
  PolyDType source_dtype = current->dtype;
  PolyDType target_dtype = target;
  /* Current DTypeMixin.bitcast is one raw UOp for every concrete non-identity
   * dtype pair.  Unequal item sizes are represented by BITCAST shape
   * inference, not Tensor-level lane decomposition (mixin/dtype.py:35-50,
   * uop/ops.py:404-411). */
  if (poly_dtype_is_weak(source_dtype) || poly_dtype_is_weak(target_dtype)) return NULL;
  if (poly_dtype_eq(source_dtype, target_dtype)) return poly_tensor_retain(src);
  return tensor_dtype_result(ctx, src, target, true);
}

/* Pinned tinygrad Tensor._apply_uop (tensor.py:128-140) applies movement
 * directly to the current Tensor.uop. The Tensor boundary applies the same raw movement
 * independently to the retained logical root and exact physical occurrence;
 * neither root is derived by substituting logical identities. */
static PolyTensor *tensor_unary_result(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyUOp *logical,
    PolyUOp *physical
) {
  PolyTensor *inputs[1] = {src};
  PolyTensor *out = poly_tensor_create_result(
      ctx, inputs, 1, logical, physical, POLY_TENSOR_VALUE, src ? src->device : POLY_DEVICE_AUTO
  );
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

static PolyTensor *tensor_const_like(PolyCtx *ctx, PolyTensor *ref, PolyArg value) {
  PolyTensor *inputs[1] = {ref};
  int logical_state = tensor_result_logical_state(ctx, inputs, 1);
  if (logical_state < 0) return NULL;
  bool build_logical = logical_state == POLY_LOGICAL_AVAILABLE;
  /* Current UOp.const_like is one typed scalar CONST broadcast to the exact
   * reference shape (uop/ops.py:581-583). Build it independently from the
   * retained logical and mandatory physical occurrences; unlike a unary
   * value op this constant does not inherit gradient metadata. */
  PolyUOp *physical = poly_uop_const_like(ctx, ref->uop_physical, value);
  PolyUOp *logical = build_logical ? poly_uop_const_like(ctx, ref->uop_logical, value) : NULL;
  if (!physical || (build_logical && !logical)) return NULL;
  PolyTensor *out =
      poly_tensor_create_result(ctx, inputs, 1, logical, physical, POLY_TENSOR_VALUE, ref->device);
  if (out) out->provenance = POLY_TENSOR_PROVENANCE_CONST_INIT;
  return out;
}

PolyTensor *poly_tensor_const_like_int(PolyCtx *ctx, PolyTensor *ref, int64_t value) {
  return tensor_const_like(ctx, ref, poly_arg_int(value));
}

PolyTensor *poly_tensor_const_like_float(PolyCtx *ctx, PolyTensor *ref, double value) {
  return tensor_const_like(ctx, ref, poly_arg_float(value));
}

PolyTensor *poly_tensor_contiguous(PolyCtx *ctx, PolyTensor *src) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  /* Tinygrad 2026-08-22/a9069c177a9d mixin/elementwise.py:55-61 applies
   * UOp.contiguous directly; the shared helper below owns every fold. */
  PolyUOp *physical = poly_uop_contiguous(ctx, current);
  /* Realization retains the authoring expression but already supplies storage.
   * A no-op on that storage must not add a new barrier to the retained graph. */
  PolyUOp *logical = build_logical ? (poly_uop_has_buffer_identity(current)
                                          ? src->uop_logical
                                          : poly_uop_contiguous(ctx, src->uop_logical))
                                   : NULL;
  if (!physical || (build_logical && !logical)) return NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

static int tensor_read_impl(PolyCtx *ctx, PolyTensor *tensor, void *dst, size_t nbytes) {
  if (!ctx || !tensor || tensor->owner_ctx != ctx || !tensor->uop_physical) return -1;
  PolyUOp *root = tensor->uop_physical;
  if (poly_dtype_is_weak(root->dtype)) return -1;
  int ndim = poly_uop_ndim(ctx, root);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return -1;
  size_t elements = 1, itemsize = poly_dtype_itemsize(root->dtype);
  for (int i = 0; i < ndim; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, root, i);
    if (!dim || dim->op != POLY_OP_CONST || dim->arg.kind != POLY_ARG_INT || dim->arg.i < 0 ||
        (dim->arg.i && elements > SIZE_MAX / (uint64_t)dim->arg.i))
      return -1;
    elements *= (size_t)dim->arg.i;
  }
  if (!itemsize || elements > SIZE_MAX / itemsize || nbytes != elements * itemsize) return -1;
  if (!nbytes) return 0;
  if (!dst) return -1;

  /* Keep the prepared Tensor alive across realization/collection and device
   * readback. In particular, UOp.buffer alone can walk through an unexecuted
   * AFTER and must never stand in for realization of pending assignments. */
  PolyTensor *prepared = tensor->device == POLY_DEVICE_DISK ? poly_tensor_retain(tensor)
                                                            : poly_tensor_contiguous(ctx, tensor);
  if (!prepared) return -1;
  PolyUOp *device = poly_uop_device_uop_cached(ctx, root, NULL);
  if (!device || device->arg.kind == POLY_ARG_STRING_TUPLE) {
    PolyTensor *host = poly_tensor_clone(ctx, prepared, POLY_DEVICE_CPU);
    poly_tensor_release(prepared);
    prepared = host;
    if (!prepared) return -1;
  }
  PolyTensor *realized = NULL;
  int rc = poly_realize_tensors_in_scope(ctx, &prepared, 1, &realized, true);
  if (!rc) poly_error_outcome(ctx, 3);
  PolyUOp *buffer = !rc && realized ? poly_uop_buffer(ctx, realized->uop_physical) : NULL;
  if (!buffer || poly_buffer_ensure_allocated_in_scope(ctx, buffer, prepared->device) != 0)
    rc = -1;
  else
    rc = poly_buffer_read_in_scope(ctx, buffer, dst, nbytes);
  poly_tensor_release(prepared);
  return rc;
}

int poly_tensor_read(PolyCtx *ctx, PolyTensor *tensor, void *dst, size_t nbytes) {
  if (!ctx) return -1;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "poly_tensor_read");
  int rc = tensor_read_impl(ctx, tensor, dst, nbytes);
  poly_error_end(ctx, &scope, rc);
  return rc;
}

PolyTensor *poly_tensor_reshape(PolyCtx *ctx, PolyTensor *src, const int64_t *dims, int ndim) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *physical = poly_uop_reshape(ctx, current, dims, ndim);
  PolyUOp *logical = build_logical ? poly_uop_reshape(ctx, src->uop_logical, dims, ndim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_reshape_uop(PolyCtx *ctx, PolyTensor *src, PolyUOp **dims, int ndim) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  /* Pinned MovementMixin.reshape constructs
   * RESHAPE(value, shape_to_shape_arg(new_shape)) and lets UOp shape
   * inference prove exact symbolic cardinality (mixin/movement.py:145-164,
   * uop/ops.py:697-722,318-336). Apply that constructor independently to
   * the retained logical root and exact current physical occurrence. */
  PolyUOp *physical = poly_uop_reshape_symbolic(ctx, current, dims, ndim);
  PolyUOp *logical =
      build_logical ? poly_uop_reshape_symbolic(ctx, src->uop_logical, dims, ndim) : NULL;
  if (!physical || poly_uop_ndim(ctx, physical) != ndim ||
      (build_logical && (!logical || poly_uop_ndim(ctx, logical) != ndim)))
    return NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_expand(PolyCtx *ctx, PolyTensor *src, int64_t *dims, int ndim) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *physical = poly_uop_expand(ctx, current, dims, ndim);
  PolyUOp *logical = build_logical ? poly_uop_expand(ctx, src->uop_logical, dims, ndim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_expand_uop(PolyCtx *ctx, PolyTensor *src, PolyUOp **dims, int ndim) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  /* Pinned tinygrad _broadcast_to/_mop constructs
   * EXPAND(value, shape_to_shape_arg(new_shape)) directly from Tensor.uop
   * (mixin/movement.py:116-143, uop/ops.py:710-722). */
  PolyUOp *physical = poly_uop_expand_symbolic(ctx, current, dims, ndim);
  PolyUOp *logical =
      build_logical ? poly_uop_expand_symbolic(ctx, src->uop_logical, dims, ndim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_permute(PolyCtx *ctx, PolyTensor *src, int64_t *perm, int ndim) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *physical = poly_uop_permute(ctx, current, perm, ndim);
  PolyUOp *logical = build_logical ? poly_uop_permute(ctx, src->uop_logical, perm, ndim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_shrink(PolyCtx *ctx, PolyTensor *src, int64_t (*pairs)[2], int ndim) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *physical = poly_uop_shrink(ctx, current, pairs, ndim);
  PolyUOp *logical = build_logical ? poly_uop_shrink(ctx, src->uop_logical, pairs, ndim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_shrink_uop(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyUOp **starts,
    PolyUOp **sizes,
    int ndim
) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  /* Pinned tinygrad movement._mop builds
   * SHRINK(value, shape_to_shape_arg(starts), shape_to_shape_arg(sizes))
   * directly from Tensor.uop (mixin/movement.py:173-193,
   * uop/ops.py:710-722). The Tensor boundary applies that same raw constructor to the
   * exact ordered logical and physical occurrences. */
  PolyUOp *physical = poly_uop_shrink_symbolic(ctx, current, starts, sizes, ndim);
  PolyUOp *logical =
      build_logical ? poly_uop_shrink_symbolic(ctx, src->uop_logical, starts, sizes, ndim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_flip(PolyCtx *ctx, PolyTensor *src, int64_t *axes, int n_axes) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *physical = poly_uop_flip(ctx, current, axes, n_axes);
  PolyUOp *logical = build_logical ? poly_uop_flip(ctx, src->uop_logical, axes, n_axes) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

static PolyTensor *tensor_pad_value_arg(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t (*pairs)[2],
    int ndim,
    PolyArg value
) {
  PolyTensor *inputs[1] = {src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *physical = pad_value_arg(ctx, current, pairs, ndim, value);
  PolyUOp *logical =
      build_logical ? pad_value_arg(ctx, src->uop_logical, pairs, ndim, value) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_pad_value_bool(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t (*pairs)[2],
    int ndim,
    bool value
) {
  return tensor_pad_value_arg(ctx, src, pairs, ndim, poly_arg_bool(value));
}

PolyTensor *poly_tensor_pad_value_int(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t (*pairs)[2],
    int ndim,
    int64_t value
) {
  return tensor_pad_value_arg(ctx, src, pairs, ndim, poly_arg_int(value));
}

PolyTensor *poly_tensor_pad_value_float(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t (*pairs)[2],
    int ndim,
    double value
) {
  return tensor_pad_value_arg(ctx, src, pairs, ndim, poly_arg_float(value));
}

static PolyTensor *tensor_to_device_uop(PolyCtx *ctx, PolyTensor *tensor, PolyUOp *target_device) {
  if (!ctx || !tensor || !target_device) return NULL;
  PolyDevice device = poly_uop_device_from_device_uop(target_device);
  PolyTensor *inputs[1] = {tensor};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  if (poly_uop_device_uop_cached(ctx, tensor->uop_physical, NULL) == target_device)
    return poly_tensor_retain(tensor);
  /* Pinned Tensor.to returns self when Tensor.uop has no device
   * (tensor.py:327-335). Pure CONST/arange graphs are device-free values, not
   * storage that requires a COPY or late placement. */
  if (poly_uop_device(tensor->uop_physical) == POLY_DEVICE_AUTO) return poly_tensor_retain(tensor);
  /* Pinned tinygrad Tensor.to (tensor.py:327-335) stores
   * self.uop.copy_to_device(device) immediately. Consume the exact stored
   * physical occurrence directly; explicit re-placement is a separate API. */
  PolyUOp *source_physical = tensor->uop_physical;
  PolyUOp *physical = poly_uop_copy_to_device(ctx, source_physical, target_device);
  if (!physical) return NULL;
  PolyTensor *placed = poly_tensor_create_result(
      ctx, inputs, 1, build_logical ? tensor->uop_logical : NULL, physical, POLY_TENSOR_PLACE,
      device
  );
  if (placed) {
    placed->source = poly_tensor_retain(tensor);
    placed->provenance = tensor->provenance;
  }
  return placed;
}

PolyTensor *poly_tensor_to_device(PolyCtx *ctx, PolyTensor *tensor, PolyDevice device) {
  return tensor_to_device_uop(ctx, tensor, ctx ? poly_device_uop(ctx, device) : NULL);
}

PolyTensor *poly_tensor_to_device_name(PolyCtx *ctx, PolyTensor *tensor, const char *device) {
  /* Tensor.to preserves the whole identity, not merely its backend enum.
   * DISK paths and accelerator ordinals must survive into COPY and caches. */
  return tensor_to_device_uop(ctx, tensor, ctx ? poly_device_uop_from_name(ctx, device) : NULL);
}

PolyTensor *poly_tensor_assign(PolyCtx *ctx, PolyTensor *target, PolyTensor *value) {
  /* Tinygrad's STORE/AFTER semantics apply inside one C owner. Check before
   * broadcasting: even a rejected write must not intern foreign graph edges. */
  if (!tensor_roots_owned_by_ctx(ctx, target) || !tensor_roots_owned_by_ctx(ctx, value))
    return NULL;
  const bool build_logical = target->logical_policy != POLY_LOGICAL_NEVER;
  PolyUOp *target_logical = target->uop_logical;
  PolyUOp *value_logical = value->uop_logical;
  PolyUOp *target_physical = target->uop_physical;
  PolyUOp *value_physical = value->uop_physical;
  if (!target_physical || !value_physical || (build_logical && (!target_logical || !value_logical)))
    return NULL;

  /* Tinygrad 2026-08-22/a9069c177a9d Tensor.assign broadcasts the RHS before
   * constructing AFTER(target, STORE(target, value)) (tensor.py:436-463).
   * Build that mandatory parity graph first; NEVER only omits its portable
   * twin, so a moved RHS keeps the same COPY chain. */
  int physical_ndim = poly_uop_ndim(ctx, target_physical);
  if (physical_ndim < 0 || physical_ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *physical_dims[POLY_MAX_DIMS];
  for (int i = 0; i < physical_ndim; i++) {
    physical_dims[i] = poly_uop_shape_dim(ctx, target_physical, i);
    if (!physical_dims[i]) return NULL;
  }
  value_physical = broadcast_to_exact(ctx, value_physical, physical_dims, physical_ndim);
  if (!value_physical) return NULL;

  /* Tensor.assign (tinygrad/tensor.py:445-446) compares concrete graph devices,
   * not wrapper backend defaults. A deviceless value needs no COPY, even when
   * its wrapper was constructed with another backend preference. */
  if (target->device != POLY_DEVICE_DISK) {
    PolyMap *devices = poly_map_new(64);
    if (!devices) return NULL;
    PolyUOp *target_device = poly_uop_device_uop_cached(ctx, target_physical, devices);
    PolyUOp *value_device = poly_uop_device_uop_cached(ctx, value_physical, devices);
    bool mismatch = target_device && value_device && target_device != value_device;
    poly_map_destroy(devices);
    if (mismatch) return NULL;
  }
  if (!poly_dtype_eq(target_physical->dtype, value_physical->dtype)) return NULL;

  PolyUOp *physical_store = poly_uop_store_val(ctx, target_physical, value_physical);
  PolyUOp *physical_src[2] = {target_physical, physical_store};
  PolyUOp *physical_after =
      physical_store
          ? poly_uop(ctx, POLY_OP_AFTER, target_physical->dtype, physical_src, 2, poly_arg_none())
          : NULL;
  if (!physical_after) return NULL;

  PolyUOp *logical_after = NULL;
  if (build_logical) {
    int logical_ndim = poly_uop_ndim(ctx, target_logical);
    if (logical_ndim < 0 || logical_ndim > POLY_MAX_DIMS) return NULL;
    PolyUOp *logical_dims[POLY_MAX_DIMS];
    for (int i = 0; i < logical_ndim; i++) {
      logical_dims[i] = poly_uop_shape_dim(ctx, target_logical, i);
      if (!logical_dims[i]) return NULL;
    }
    value_logical = broadcast_to_exact(ctx, value_logical, logical_dims, logical_ndim);
    if (!value_logical || !poly_dtype_eq(target_logical->dtype, value_logical->dtype)) return NULL;
    PolyUOp *logical_store = poly_uop_store_val(ctx, target_logical, value_logical);
    PolyUOp *logical_src[2] = {target_logical, logical_store};
    logical_after =
        logical_store
            ? poly_uop(ctx, POLY_OP_AFTER, target_logical->dtype, logical_src, 2, poly_arg_none())
            : NULL;
    if (!logical_after) return NULL;
  }

  return poly_tensor_assign_after(ctx, target, logical_after, physical_after);
}

/* Clone a pending assignment value with the existing empty/STORE primitives.
 * One Tensor owns both new roots until publication, including failure paths. */
static PolyTensor *tensor_assign_clone(
    PolyCtx *ctx,
    PolyTensor *owner,
    PolyUOp *logical,
    PolyUOp *physical
) {
  int ndim = poly_uop_ndim(ctx, physical);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *dims[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    dims[i] = poly_uop_shape_dim(ctx, physical, i);
  PolyUOp *device = poly_uop_device_uop_cached(ctx, physical, NULL);
  if (!device) device = poly_device_uop(ctx, owner->device);
  PolyTensor *inputs[] = {owner};
  PolyTensor *out = tensor_empty_uop_result(
      ctx, poly_dtype_strong(physical->dtype), dims, ndim, device, inputs, 1
  );
  if (!out) return NULL;
  PolyUOp *p =
      poly_uop_after(ctx, out->uop_physical, poly_uop_store_val(ctx, out->uop_physical, physical));
  PolyUOp *l = logical
                   ? poly_uop_after(
                         ctx, out->uop_logical, poly_uop_store_val(ctx, out->uop_logical, logical)
                     )
                   : NULL;
  if (!p || (logical && !l) ||
      poly_tensor_replace_roots(ctx, out, l, p, POLY_TENSOR_VALUE, out->device) != 0) {
    poly_tensor_release(out);
    return NULL;
  }
  return out;
}

/* Tensor.assign's publication is shared with nn.optim.Optimizer.schedule_step.
 * A view write must advance live aliases at its storage anchor, not merely
 * replace the selected wrapper with AFTER(view, STORE(view, value)). */
PolyTensor *poly_tensor_assign_after(
    PolyCtx *ctx,
    PolyTensor *target,
    PolyUOp *logical_after,
    PolyUOp *physical_after
) {
  if (!tensor_roots_owned_by_ctx(ctx, target) || !poly_ctx_owns_ptr(ctx, physical_after) ||
      (logical_after && !poly_ctx_owns_ptr(ctx, logical_after)) ||
      physical_after->op != POLY_OP_AFTER || physical_after->n_src != 2 ||
      physical_after->src[0] != target->uop_physical ||
      physical_after->src[1]->op != POLY_OP_STORE || physical_after->src[1]->n_src != 2)
    return NULL;
  bool build_logical = logical_after != NULL;
  PolyUOp *target_physical = target->uop_physical, *target_logical = target->uop_logical;
  if (build_logical &&
      (logical_after->op != POLY_OP_AFTER || logical_after->n_src != 2 ||
       logical_after->src[0] != target_logical || logical_after->src[1]->op != POLY_OP_STORE ||
       logical_after->src[1]->n_src != 2))
    return NULL;
  if (tensor_capture_record(ctx) != 0) return NULL;
  PolyUOp *assigned_to = tensor_storage_base(target_physical);
  /* Keep the pin's full-value assignment and portable state identity. The
   * backport only materializes pending values when a live ancestor is viewed. */
  if (!poly_uop_has_buffer_identity(assigned_to) &&
      !tensor_assign_has_view_owner(ctx, target_physical))
    return poly_tensor_replace_roots(
               ctx, target, logical_after, physical_after, target->role, target->device
           ) == 0
               ? target
               : NULL;
  PolyUOp *physical_view_anchor = tensor_assign_view_anchor(ctx, target_physical, false);
  PolyUOp *logical_view_anchor =
      build_logical ? tensor_assign_view_anchor(ctx, target_logical, true) : NULL;
  if (physical_view_anchor != target_physical) {
    if (!physical_view_anchor || (build_logical && !logical_view_anchor)) return NULL;
    PolyUOp *p = physical_view_anchor, *l = logical_view_anchor;
    PolyUOp *identity = p;
    while (identity->op == POLY_OP_AFTER && identity->n_src)
      identity = identity->src[0];
    PolyTensor *copy = NULL;
    if (!poly_uop_has_buffer_identity(identity)) {
      copy = tensor_assign_clone(ctx, target, l, p);
      if (!copy) return NULL;
      p = copy->uop_physical;
      l = copy->uop_logical;
    }
    /* Substitute only the destination view. The RHS can read pending writes
     * to another value and must retain their original dependencies. */
    PolyMap *memo = poly_map_new(16);
    if (!memo) {
      poly_tensor_release(copy);
      return NULL;
    }
    PolyUOp *view = tensor_substitute_once(ctx, target_physical, physical_view_anchor, p, memo);
    PolyUOp *store = view ? poly_uop_store_val(ctx, view, physical_after->src[1]->src[1]) : NULL;
    PolyUOp *physical_assigned_anchor = store ? poly_uop_after(ctx, p, store) : NULL;
    PolyUOp *logical_assigned_anchor = NULL;
    if (build_logical) {
      poly_map_clear(memo);
      view = tensor_substitute_once(ctx, target_logical, logical_view_anchor, l, memo);
      store = view ? poly_uop_store_val(ctx, view, logical_after->src[1]->src[1]) : NULL;
      logical_assigned_anchor = store ? poly_uop_after(ctx, l, store) : NULL;
    }
    poly_map_destroy(memo);
    int rc = physical_assigned_anchor && (!build_logical || logical_assigned_anchor)
                 ? tensor_retarget_view_assign_roots(
                       ctx, logical_view_anchor, logical_assigned_anchor, physical_view_anchor,
                       physical_assigned_anchor, assigned_to, target->device
                   )
                 : -1;
    poly_tensor_release(copy);
    return rc == 0 ? target : NULL;
  }

  /* Polygrad keeps portable provenance and placed execution as separate roots.
   * tinygrad has one UOp, so its second assign naturally chains from the first
   * AFTER. Preserve that same value-version chain independently in both roots
   * instead of leaking target_current into uop_logical. */
  if (poly_tensor_replace_roots(
          ctx, target, logical_after, physical_after, target->role, target->device
      ) != 0)
    return NULL;
  return target;
}

PolyTensor *poly_tensor_clone_into(PolyCtx *ctx, PolyTensor *target, PolyTensor *source) {
  if (!tensor_roots_owned_by_ctx(ctx, target) || !tensor_roots_owned_by_ctx(ctx, source) ||
      target == source)
    return NULL;
  if (target->device == POLY_DEVICE_AUTO) return NULL;

  const bool build_logical = target->logical_state == POLY_LOGICAL_AVAILABLE ||
                             target->logical_state == POLY_LOGICAL_RETIRED;
  PolyUOp *target_logical = target->uop_logical;
  PolyUOp *target_physical = target->uop_physical;
  PolyUOp *source_logical = source->uop_logical;
  if (source_logical && source_logical->op == POLY_OP_AFTER && source->uop_physical)
    source_logical = source->uop_physical;
  /* Tinygrad 2026-08-22/a9069c177a9d UOp.clone (uop/ops.py:841-845) decides
   * from self.device and stores the current UOp directly. Wrapper metadata
   * must not synthesize placement. */
  PolyUOp *source_physical = source->uop_physical;
  if (!target_physical || !source_physical ||
      (build_logical && (!target_logical || !source_logical)))
    return NULL;

  PolyUOp *placed_source = source_physical;
  PolyDevice source_device = poly_uop_device(source_physical);
  if (source_device != POLY_DEVICE_AUTO && source_device != target->device) {
    PolyUOp *device = poly_device_uop(ctx, target->device);
    placed_source = poly_uop_copy_to_device(ctx, source_physical, device);
  }

  /* UOp.clone stores src.cast(ret.dtype), after any device copy. empty_like
   * strengthens weak values because weak dtypes cannot own storage. */
  placed_source = placed_source ? poly_uop_cast(ctx, placed_source, target_physical->dtype) : NULL;

  PolyUOp *physical_store =
      placed_source ? poly_uop_store_val(ctx, target_physical, placed_source) : NULL;
  PolyUOp *physical_src[2] = {target_physical, physical_store};
  PolyUOp *physical_after =
      physical_store
          ? poly_uop(ctx, POLY_OP_AFTER, target_physical->dtype, physical_src, 2, poly_arg_none())
          : NULL;
  if (!physical_after) return NULL;

  PolyUOp *logical_after = NULL;
  if (build_logical) {
    source_logical = poly_uop_cast(ctx, source_logical, target_logical->dtype);
    if (!source_logical) return NULL;
    PolyUOp *logical_store = poly_uop_store_val(ctx, target_logical, source_logical);
    PolyUOp *logical_src[2] = {target_logical, logical_store};
    logical_after =
        logical_store
            ? poly_uop(ctx, POLY_OP_AFTER, target_logical->dtype, logical_src, 2, poly_arg_none())
            : NULL;
    if (!logical_after) return NULL;
  }

  if (poly_tensor_replace_roots(
          ctx, target, logical_after, physical_after, POLY_TENSOR_VALUE, target->device
      ) != 0)
    return NULL;
  return target;
}

PolyTensor *poly_tensor_clone(PolyCtx *ctx, PolyTensor *source, PolyDevice device) {
  if (!ctx || !source || !tensor_physical_owned_by_ctx(ctx, source)) return NULL;
  if (device == POLY_DEVICE_AUTO) device = source->device;
  if (!poly_device_can_execute(device)) return NULL;

  /* Tinygrad 2026-08-22/a9069c177a9d UOp.clone creates empty_like from the
   * source shape, then AFTER(new_buffer, STORE(new_buffer, source))
   * (uop/ops.py:841-845). Polygrad applies that exact operation to the eager
   * physical root; portable availability propagates from the source. */
  int ndim = poly_uop_ndim(ctx, source->uop_physical);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *dims[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    dims[i] = poly_uop_shape_dim(ctx, source->uop_physical, i);
    if (!dims[i]) return NULL;
  }
  PolyTensor *inputs[1] = {source};
  PolyTensor *target = tensor_empty_uop_result(
      ctx, poly_dtype_strong(source->uop_physical->dtype), dims, ndim, poly_device_uop(ctx, device),
      inputs, 1
  );
  if (!target) return NULL;
  if (!poly_tensor_clone_into(ctx, target, source)) {
    poly_tensor_release(target);
    return NULL;
  }
  return target;
}

PolyUOp *poly_tensor_uop(PolyTensor *tensor) {
  return tensor_current_uop(tensor);
}

PolyUOp *poly_tensor_uop_logical(PolyTensor *tensor) {
  return tensor ? tensor->uop_logical : NULL;
}

PolyUOp *poly_tensor_uop_physical(PolyTensor *tensor) {
  return tensor ? tensor->uop_physical : NULL;
}

PolyLogicalPolicy poly_tensor_logical_policy(const PolyTensor *tensor) {
  return tensor ? tensor->logical_policy : POLY_LOGICAL_ALWAYS;
}

PolyLogicalState poly_tensor_logical_state(const PolyTensor *tensor) {
  return tensor ? tensor->logical_state : POLY_LOGICAL_NEVER_CONSTRUCTED;
}

static PolyUOp *tensor_exact_logical_resource_from_physical(PolyCtx *ctx, PolyUOp *physical) {
  if (!ctx || !physical) return NULL;
  if (physical->op == POLY_OP_BUFFER && physical->n_src == 1 && physical->src[0] &&
      physical->arg.kind == POLY_ARG_PARAM && physical->arg.param) {
    int64_t size = 0;
    if (poly_uop_const_i64(physical->src[0], &size) != 0 || size < 0) return NULL;
    return poly_uop_new_logical_buffer_with_slot(
        ctx, physical->dtype, size, physical->arg.param->slot
    );
  }
  if (!poly_opset_has(POLY_GROUP_MOVEMENT, physical->op) || physical->n_src < 1) return NULL;

  /* Approved logical-lifetime boundary: preserve an exact movement program
   * over the materialized slot. No physical DEVICE/COPY node is inferred or
   * stripped, and the mandatory physical graph remains unchanged. */
  PolyUOp **src = malloc((size_t)physical->n_src * sizeof(*src));
  if (!src) return NULL;
  src[0] = tensor_exact_logical_resource_from_physical(ctx, physical->src[0]);
  for (int i = 1; src[0] && i < physical->n_src; i++) {
    if (poly_uop_device_uop_cached(ctx, physical->src[i], NULL)) src[0] = NULL;
    src[i] = physical->src[i];
  }
  PolyUOp *resource =
      src[0] ? poly_uop(ctx, physical->op, physical->dtype, src, physical->n_src, physical->arg)
             : NULL;
  free(src);
  return resource;
}

static PolyUOp *tensor_exact_logical_resource(PolyCtx *ctx, const PolyTensor *tensor) {
  return tensor ? tensor_exact_logical_resource_from_physical(ctx, tensor->uop_physical) : NULL;
}

int poly_tensor_set_logical_policy(PolyCtx *ctx, PolyTensor *tensor, PolyLogicalPolicy policy) {
  if (!ctx || !tensor || tensor->owner_ctx != ctx || policy < POLY_LOGICAL_NEVER ||
      policy > POLY_LOGICAL_UNTIL_REALIZE)
    return -1;
  if (tensor->logical_policy == policy) return 0;

  /* Polygrad's wrapper-local lifetime boundary. Dropping ownership is
   * irreversible; physical construction and execution remain unchanged. */
  if (policy == POLY_LOGICAL_NEVER) {
    tensor_replace_roots_commit(tensor, NULL, tensor->uop_physical, tensor->role, tensor->device);
    tensor->logical_policy = policy;
    tensor->logical_state = POLY_LOGICAL_NEVER_CONSTRUCTED;
    return 0;
  }
  if (tensor->logical_state != POLY_LOGICAL_AVAILABLE || !tensor->uop_logical) return -1;

  tensor->logical_policy = policy;
  if (policy == POLY_LOGICAL_ALWAYS) return 0;

  /* A computed physical root has no exact resource until realization replaces
   * it. Existing BUFFER/proven-view roots can adopt that resource immediately. */
  PolyUOp *resource = tensor_exact_logical_resource(ctx, tensor);
  if (resource) {
    tensor_replace_roots_commit(
        tensor, resource, tensor->uop_physical, tensor->role, tensor->device
    );
    tensor->logical_state = POLY_LOGICAL_RETIRED;
  }
  return 0;
}

int poly_tensor_retire_logical_resources(PolyCtx *ctx, PolyTensor **tensors, int n_tensors) {
  if (!ctx || n_tensors < 0 || (n_tensors > 0 && !tensors)) return -1;
  PolyUOp **resources = calloc((size_t)n_tensors, sizeof(*resources));
  PolyLogicalState *states = calloc((size_t)n_tensors, sizeof(*states));
  if (n_tensors > 0 && (!resources || !states)) {
    free(resources);
    free(states);
    return -1;
  }

  /* Prepare every result before changing a wrapper. Tinygrad 2026-08-22
   * Tensor.realize replaces the current root even for UNSHARD(BUFFER, RANGE).
   * Polygrad retires that wrapper's portable producer too, but marks physical
   * forms without a proved logical resource as unavailable instead of
   * inventing a lossy multi-device representation. */
  for (int i = 0; i < n_tensors; i++) {
    PolyTensor *tensor = tensors[i];
    if (!tensor || tensor->logical_policy != POLY_LOGICAL_UNTIL_REALIZE ||
        tensor->logical_state != POLY_LOGICAL_AVAILABLE || !tensor->uop_logical)
      continue;
    resources[i] = tensor_exact_logical_resource(ctx, tensor);
    states[i] = resources[i] ? POLY_LOGICAL_RETIRED : POLY_LOGICAL_UNSUPPORTED_RESOURCE;
  }

  for (int i = 0; i < n_tensors; i++) {
    PolyTensor *tensor = tensors[i];
    if (!tensor || states[i] == POLY_LOGICAL_AVAILABLE) continue;
    tensor_replace_roots_commit(
        tensor, resources[i], tensor->uop_physical, tensor->role, tensor->device
    );
    tensor->logical_state = states[i];
  }
  free(resources);
  free(states);
  return 0;
}

PolyDevice poly_tensor_device(PolyTensor *tensor) {
  return tensor ? tensor->device : POLY_DEVICE_AUTO;
}

PolyTensorProvenance poly_tensor_provenance(PolyTensor *tensor) {
  return tensor ? tensor->provenance : POLY_TENSOR_PROVENANCE_UNKNOWN;
}

void poly_tensor_set_provenance(PolyTensor *tensor, PolyTensorProvenance provenance) {
  if (!tensor) return;
  if (provenance < POLY_TENSOR_PROVENANCE_UNKNOWN || provenance > POLY_TENSOR_PROVENANCE_COMPUTED)
    provenance = POLY_TENSOR_PROVENANCE_UNKNOWN;
  tensor->provenance = provenance;
}

/* Internal helpers */

static PolyUOp *poly_empty_shaped(PolyCtx *ctx, PolyDType dt, const int64_t *shape, int ndim) {
  PolyUOp *buf = tensor_new_buffer(ctx, dt, 0);
  if (!buf || ndim <= 1) return buf;
  return poly_uop_reshape(ctx, buf, (int64_t *)shape, ndim);
}

static PolyUOp *poly_full_from_scalar(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    PolyUOp *scalar
) {
  if (!scalar || ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  if (ndim == 0) return scalar;
  if (!shape) return NULL;

  bool has_zero = false;
  for (int i = 0; i < ndim; i++) {
    if (shape[i] < 0) return NULL;
    if (shape[i] == 0) has_zero = true;
  }
  /* Pinned full(buffer=False) always builds CONST -> RESHAPE -> EXPAND,
   * including zero-sized output shapes (mixin/__init__.py:55-77). A zero
   * extent is valid here and must not introduce anonymous BUFFER identity. */
  if (!has_zero && poly_shape_numel_checked(shape, ndim) < 0) return NULL;

  int64_t ones[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    ones[i] = 1;
  PolyUOp *r = poly_uop_reshape(ctx, scalar, ones, ndim);
  bool already_expanded = true;
  for (int i = 0; i < ndim; i++)
    if (shape[i] != 1) {
      already_expanded = false;
      break;
    }
  if (already_expanded) return r;
  return poly_uop_expand(ctx, r, (int64_t *)shape, ndim);
}

/* CONST -> RESHAPE((1,)*ndim) -> EXPAND(dims). Same construction as concrete
 * full(buffer=False), with UOp extents so a Variable length stays symbolic. */
static PolyUOp *poly_full_from_scalar_uop(PolyCtx *ctx, PolyUOp **dims, int ndim, PolyUOp *scalar) {
  if (!scalar || ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  if (ndim == 0) return scalar;
  if (!dims) return NULL;
  PolyUOp *ones[POLY_MAX_DIMS];
  bool already_expanded = true;
  for (int i = 0; i < ndim; i++) {
    if (!dims[i]) return NULL;
    int64_t d = 0;
    if (poly_uop_const_i64(dims[i], &d) == 0) {
      if (d < 0) return NULL;
      if (d != 1) already_expanded = false;
    } else {
      already_expanded = false;
    }
    ones[i] = poly_uop_const_int(ctx, 1);
    if (!ones[i]) return NULL;
  }
  PolyUOp *r = poly_uop_reshape_symbolic(ctx, scalar, ones, ndim);
  if (!r) return NULL;
  if (already_expanded) return r;
  return poly_uop_expand_symbolic(ctx, r, dims, ndim);
}

static int64_t poly_arange_len(long double start, long double stop, long double step) {
  if (step == 0.0L) return -1;
  if ((step > 0.0L && start < stop) || (step < 0.0L && start > stop)) {
    long double span = (stop - start) / step;
    long double n = ceill(span - 1e-12L);
    if (n < 0.0L) return 0;
    if (n > (long double)INT64_MAX) return -1;
    return (int64_t)n;
  }
  return 0;
}

static bool shape_equal_except_axis(
    const int64_t *full,
    int full_ndim,
    const int64_t *reduced,
    int reduced_ndim,
    int axis
) {
  if (!full || !reduced || full_ndim != reduced_ndim + 1) return false;
  if (axis < 0) axis += full_ndim;
  if (axis < 0 || axis >= full_ndim) return false;
  for (int i = 0, j = 0; i < full_ndim; i++) {
    if (i == axis) continue;
    if (full[i] != reduced[j++]) return false;
  }
  return true;
}

/* Internal: compute output shape for a single-axis reduction */

static void reduce_output_shape(
    const int64_t *shape,
    int ndim,
    int axis,
    int keepdim,
    int64_t *out_shape,
    int *out_ndim
) {
  if (axis < 0) axis += ndim;
  int on = 0;
  for (int i = 0; i < ndim; i++) {
    if (i == axis) {
      if (keepdim) out_shape[on++] = 1;
    } else {
      out_shape[on++] = shape[i];
    }
  }
  *out_ndim = on;
}

/* Internal: current _rop removes the axis; keepdim alone adds it back. */
static PolyUOp *do_reduce(
    PolyCtx *ctx,
    PolyOps reduce_op,
    PolyUOp *x,
    const int64_t *shape,
    int ndim,
    int axis,
    int keepdim,
    int64_t *out_shape,
    int *out_ndim
) {
  if (axis < 0) axis += ndim;
  int64_t axes[] = {axis};
  PolyUOp *r = poly_uop_reduce_axis(ctx, reduce_op, x, axes, 1);
  reduce_output_shape(shape, ndim, axis, keepdim, out_shape, out_ndim);
  if (keepdim) {
    r = poly_uop_reshape(ctx, r, out_shape, *out_ndim);
  }
  return r;
}

static PolyUOp *reshape_logical_input(PolyCtx *ctx, PolyUOp *x, const int64_t *shape, int ndim) {
  if (!ctx || !x || (ndim > 0 && !shape)) return NULL;
  if (ndim == 0) return poly_uop_reshape(ctx, x, NULL, 0);
  return poly_uop_reshape(ctx, x, (int64_t *)shape, ndim);
}

/* Internal: read shape from UOp into local arrays */
static int uop_shape(PolyCtx *ctx, PolyUOp *u, int64_t *out_shape) {
  PolyShape shape = poly_uop_max_shape_cached(ctx, u);
  if (shape.ndim > 0) {
    /* A positive return promises every dimension was copied. Shape-cache
     * allocation failure must not expose uninitialized caller storage. */
    if (!shape.dims || !out_shape || shape.ndim > POLY_MAX_DIMS) return -1;
    memcpy(out_shape, shape.dims, shape.ndim * sizeof(int64_t));
  }
  return shape.ndim;
}

/* ══════════════════════════════════════════════════════════════════════ */
/*  Public functions                                                     */
/* ══════════════════════════════════════════════════════════════════════ */

/* Broadcasting (tinygrad _broadcasted / _broadcast_to) */

PolyUOp *poly_uop_broadcast_to(PolyCtx *ctx, PolyUOp *x, const int64_t *shape, int ndim) {
  return poly_uop_expand(ctx, x, (int64_t *)shape, ndim);
}

static bool broadcast_dim_const(PolyUOp *u, int64_t *value) {
  return u && poly_uop_const_i64(u, value) == 0;
}

/* Pinned shape_to_shape_arg turns Python integer dimensions into weakint
 * CONSTs (uop/ops.py:85-89). These are shape values, not int32 Tensor
 * literals. */
static PolyUOp *broadcast_shape_const(PolyCtx *ctx, int64_t value) {
  return poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(value));
}

static bool broadcast_dim_equal(PolyUOp *a, PolyUOp *b) {
  if (a == b) return true;
  int64_t av = 0, bv = 0;
  return broadcast_dim_const(a, &av) && broadcast_dim_const(b, &bv) && av == bv;
}

/* Pinned MovementMixin._broadcast_to keeps symbolic dimensions in the
 * RESHAPE/EXPAND shape arguments (mixin/movement.py:116-127). */
static PolyUOp *broadcast_to_exact(PolyCtx *ctx, PolyUOp *x, PolyUOp **target_dims, int ndim) {
  return poly_uop_expand_symbolic(ctx, x, target_dims, ndim);
}

bool poly_uop_broadcast_pair(
    PolyCtx *ctx,
    PolyUOp **a,
    PolyUOp **b,
    int64_t *out_shape,
    int *out_ndim
) {
  if (!ctx || !a || !b || !*a || !*b || !out_shape || !out_ndim) return false;
  int64_t sa[POLY_MAX_DIMS], sb[POLY_MAX_DIMS];
  int na = uop_shape(ctx, *a, sa);
  int nb = uop_shape(ctx, *b, sb);

  /* Scalars or shapeless -- no broadcast needed */
  if (na <= 0 && nb <= 0) {
    *out_ndim = 0;
    return true;
  }
  if (na <= 0) {
    na = 0;
  }
  if (nb <= 0) {
    nb = 0;
  }

  /* Compute broadcast shape (tinygrad _broadcast_shape) */
  int nd = na > nb ? na : nb;
  if (nd > POLY_MAX_DIMS) {
    *out_ndim = 0;
    return false;
  }
  int pa = nd - na, pb = nd - nb;
  PolyUOp *exact_shape[POLY_MAX_DIMS];
  for (int i = 0; i < nd; i++) {
    int64_t da = (i >= pa) ? sa[i - pa] : 1;
    int64_t db = (i >= pb) ? sb[i - pb] : 1;
    PolyUOp *dua = i >= pa ? poly_uop_shape_dim(ctx, *a, i - pa) : broadcast_shape_const(ctx, 1);
    PolyUOp *dub = i >= pb ? poly_uop_shape_dim(ctx, *b, i - pb) : broadcast_shape_const(ctx, 1);
    if (!dua || !dub) return false;
    int64_t dua_value = 0, dub_value = 0;
    bool dua_const = broadcast_dim_const(dua, &dua_value);
    bool dub_const = broadcast_dim_const(dub, &dub_value);
    if (dua_const && dub_const && dua_value != dub_value && dua_value != 1 && dub_value != 1) {
      fprintf(
          stderr, "poly_uop_broadcast_pair: incompatible shapes at dim %d: %lld vs %lld\n", i,
          (long long)dua_value, (long long)dub_value
      );
      *out_ndim = 0;
      return false;
    }
    if ((dua_const && dua_value == 0) || (dub_const && dub_value == 0)) {
      exact_shape[i] = broadcast_shape_const(ctx, 0);
      out_shape[i] = 0;
    } else if (broadcast_dim_equal(dua, dub) || (dub_const && dub_value == 1)) {
      exact_shape[i] = dua;
      out_shape[i] = da;
    } else if (dua_const && dua_value == 1) {
      exact_shape[i] = dub;
      out_shape[i] = db;
    } else {
      exact_shape[i] =
          poly_graph_rewrite(ctx, poly_uop_alu2(ctx, POLY_OP_MAX, dua, dub), poly_symbolic());
      if (!exact_shape[i]) return false;
      out_shape[i] = da > db ? da : db;
    }
  }
  *out_ndim = nd;

  *a = broadcast_to_exact(ctx, *a, exact_shape, nd);
  *b = broadcast_to_exact(ctx, *b, exact_shape, nd);
  return *a != NULL && *b != NULL;
}

/* Current true division promotes the pair, applies reciprocal to the divisor,
 * then multiplies (mixin/elementwise.py:19-29,225-252).
 * Build that exact graph independently from ordered retained/current roots;
 * tensor-stage FDIV remains available only as raw/imported IR vocabulary. */
PolyTensor *poly_tensor_div(PolyCtx *ctx, PolyTensor *dividend, PolyTensor *divisor, int rounding) {
  if (rounding < 0 || rounding > 2) return NULL;
  PolyTensor *inputs[2] = {dividend, divisor};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *logical_a = build_logical ? dividend->uop_logical : NULL;
  PolyUOp *logical_b = build_logical ? divisor->uop_logical : NULL;
  PolyUOp *physical_a = tensor_current_uop(dividend);
  PolyUOp *physical_b = tensor_current_uop(divisor);
  if (!physical_a || !physical_b) return NULL;

  PolyDType common;
  if (!poly_dtype_least_upper(physical_a->dtype, physical_b->dtype, &common)) return NULL;
  /* ElementwiseMixin._broadcasted does not insert movement nodes. It rebuilds
   * weak CONST-backed operands with const_like and leaves broadcastable shape
   * inference to UOp._shape (mixin/elementwise.py:19-29,
   * uop/ops.py:456-461). */
  if (!tensor_promote(ctx, &physical_a, common) || !tensor_promote(ctx, &physical_b, common) ||
      (build_logical &&
       (!tensor_promote(ctx, &logical_a, common) || !tensor_promote(ctx, &logical_b, common))))
    return NULL;

  /* ElementwiseMixin.div selects integer division only after promotion. */
  if (rounding && poly_dtype_is_int(physical_a->dtype) && poly_dtype_is_int(physical_b->dtype)) {
    PolyOps op = rounding == 1 ? POLY_OP_CDIV : POLY_OP_FLOORDIV;
    PolyUOp *p = poly_uop_alu2(ctx, op, physical_a, physical_b);
    PolyUOp *l = build_logical ? poly_uop_alu2(ctx, op, logical_a, logical_b) : NULL;
    return tensor_composite_result(ctx, l, p, inputs, 2);
  }

  /* Current div casts only the integer/bool dividend. The divisor remains a
   * weak scalar when promotion produced one, so reciprocal owns its weakfloat
   * result (mixin/elementwise.py:243-246). */
  if (poly_dtype_is_int(physical_a->dtype) || poly_dtype_is_bool(physical_a->dtype)) {
    physical_a = poly_uop_cast(ctx, physical_a, poly_dtype_strong(POLY_WEAKFLOAT));
    if (build_logical) logical_a = poly_uop_cast(ctx, logical_a, poly_dtype_strong(POLY_WEAKFLOAT));
  }
  if (!physical_a || !physical_b || (build_logical && (!logical_a || !logical_b))) return NULL;

  PolyUOp *physical = poly_uop_alu2(
      ctx, POLY_OP_MUL, physical_a, poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, physical_b)
  );
  PolyUOp *logical = build_logical ? poly_uop_alu2(
                                         ctx, POLY_OP_MUL, logical_a,
                                         poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, logical_b)
                                     )
                                   : NULL;
  if (!physical || (build_logical && !logical)) return NULL;

  if (rounding) {
    PolyUOp **roots[] = {&physical, &logical};
    for (int i = 0; i < (build_logical ? 2 : 1); i++) {
      PolyUOp *value = *roots[i], *b = poly_uop_alu1(ctx, POLY_OP_TRUNC, value);
      *roots[i] = rounding == 1 ? b
                                : poly_uop_where(
                                      ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, value, b),
                                      poly_uop_sub(ctx, b, poly_uop_const_int(ctx, 1)), b
                                  );
      if (!*roots[i]) return NULL;
    }
  }

  PolyDevice device = dividend->device;
  if (device == POLY_DEVICE_AUTO) device = divisor->device;
  if (divisor->device != POLY_DEVICE_AUTO && device != divisor->device) return NULL;
  PolyTensor *out =
      poly_tensor_create_result(ctx, inputs, 2, logical, physical, POLY_TENSOR_VALUE, device);
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

/* ══════════════════════════════════════════════════════════════════════ */
/*  Movement-op helpers (port of tinygrad mixin/movement.py)             */
/*                                                                       */
/*  Pure tensor-level helpers built from existing primitives. Static     */
/*  int64_t shapes only -- polygrad does not yet match tinygrad's        */
/*  symbolic-shape movement args.                                        */
/* ══════════════════════════════════════════════════════════════════════ */

/* Tensor.repeat -- movement.py:465 */
PolyUOp *poly_uop_repeat(PolyCtx *ctx, PolyUOp *x, const int64_t *repeats, int n_repeats) {
  int in_ndim = x ? poly_uop_ndim(ctx, x) : -1;
  if (in_ndim < 0 || n_repeats < 0 || n_repeats > POLY_MAX_DIMS || (n_repeats && !repeats))
    return NULL;
  /* zip(repeats, shape) may omit trailing unit axes, but must not discard
   * elements. UOp reshape itself is a graph primitive, not this validation. */
  if (n_repeats < in_ndim) {
    bool kept_zero = false;
    for (int i = 0; i < n_repeats; i++) {
      int64_t size;
      kept_zero |= poly_uop_const_i64(poly_uop_shape_dim(ctx, x, i), &size) == 0 && size == 0;
    }
    for (int i = n_repeats; !kept_zero && i < in_ndim; i++) {
      int64_t lo = 0, hi = 0;
      poly_uop_minmax(ctx, poly_uop_shape_dim(ctx, x, i), &lo, &hi);
      if (lo != 1 || hi != 1) return NULL;
    }
  }
  PolyUOp *one = poly_uop_const_int(ctx, 1);
  PolyUOp *unsq[POLY_MAX_DIMS], *expanded[POLY_MAX_DIMS], *final[POLY_MAX_DIMS];
  int pad = n_repeats > in_ndim ? n_repeats - in_ndim : 0, n = 0;
  /* Keep repeat-one axes unsplit, including symbolic dimensions. */
  for (int i = 0; i < n_repeats; i++) {
    int64_t r = repeats[i];
    if (r < 0 || n + (r == 1 ? 1 : 2) > POLY_MAX_DIMS) return NULL;
    PolyUOp *s = i < pad ? one : poly_uop_shape_dim(ctx, x, i - pad);
    PolyUOp *factor = poly_uop_const_int(ctx, r);
    if (!s || !factor) return NULL;
    int64_t size;
    if (poly_uop_const_i64(s, &size) == 0 && r && size > INT64_MAX / r) return NULL;
    if (r != 1) {
      unsq[n] = one;
      expanded[n++] = factor;
    }
    unsq[n] = expanded[n] = s;
    n++;
    final[i] = poly_uop_mul(ctx, factor, s);
  }
  PolyUOp *reshaped = poly_uop_reshape_symbolic(ctx, x, unsq, n);
  PolyUOp *broadcast = reshaped ? poly_uop_expand_symbolic(ctx, reshaped, expanded, n) : NULL;
  return broadcast ? poly_uop_reshape_symbolic(ctx, broadcast, final, n_repeats) : NULL;
}

/* Tensor.shrink_to -- movement.py:168. ends[i] == -1 means no-op (keep dim). */
PolyUOp *poly_uop_shrink_to(PolyCtx *ctx, PolyUOp *x, const int64_t *ends, int n_ends) {
  int64_t in_shape[POLY_MAX_DIMS];
  int in_ndim = uop_shape(ctx, x, in_shape);
  if (in_ndim != n_ends) return NULL;

  int64_t pairs[POLY_MAX_DIMS][2];
  bool any = false;
  for (int i = 0; i < n_ends; i++) {
    int64_t e = (ends[i] == -1) ? in_shape[i] : ends[i];
    pairs[i][0] = 0;
    pairs[i][1] = e;
    if (e != in_shape[i]) any = true;
  }
  return any ? poly_uop_shrink(ctx, x, pairs, n_ends) : x;
}

/* MovementMixin._pool (movement.py:598-620). Checked host shape arithmetic
 * implements Python's integer/exception behavior without C overflow or SIGFPE. */
PolyUOp *poly_uop_pool(
    PolyCtx *ctx,
    PolyUOp *x,
    const int64_t *k_,
    int nk,
    const int64_t *stride_,
    const int64_t *dilation_
) {
  if (!ctx || !x || nk < 0 || nk > POLY_MAX_DIMS || (nk && !k_)) return NULL;
  int64_t sh[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, sh);
  if (ndim < nk) return NULL;
  int noop = ndim - nk;
  if (noop + 3 * nk > POLY_MAX_DIMS) return NULL;

  int64_t s_[POLY_MAX_DIMS], d_[POLY_MAX_DIMS], i_[POLY_MAX_DIMS];
  int64_t o_[POLY_MAX_DIMS], span[POLY_MAX_DIMS], extent[POLY_MAX_DIMS], stepped[POLY_MAX_DIMS];
  for (int j = 0; j < nk; j++) {
    s_[j] = stride_ ? stride_[j] : 1;
    d_[j] = dilation_ ? dilation_[j] : 1;
    i_[j] = sh[noop + j];
    int64_t kernel, numerator, fn, f;
    if (s_[j] <= 0 || d_[j] < 0 || k_[j] < 0 || i_[j] <= 0 ||
        __builtin_mul_overflow(d_[j], k_[j] - 1, &kernel) || kernel >= i_[j] ||
        __builtin_sub_overflow(i_[j], kernel, &numerator))
      return NULL;
    o_[j] = numerator / s_[j] + (numerator % s_[j] != 0);
    if (__builtin_mul_overflow(o_[j], s_[j], &stepped[j]) ||
        __builtin_sub_overflow(stepped[j], d_[j], &fn))
      return NULL;
    f = fn <= 0 ? 1 : fn / i_[j] + (fn % i_[j] != 0);
    if (__builtin_mul_overflow(i_[j], f, &span[j]) ||
        __builtin_add_overflow(span[j], d_[j], &span[j]) ||
        __builtin_mul_overflow(k_[j], span[j], &extent[j]))
      return NULL;
  }

  /* x = repeat([1]*noop + [ceildiv(k*(i*f+d), i) for ...]) */
  int64_t rep[POLY_MAX_DIMS];
  for (int j = 0; j < noop; j++)
    rep[j] = 1;
  for (int j = 0; j < nk; j++) {
    rep[noop + j] = extent[j] / i_[j] + (extent[j] % i_[j] != 0);
    if (rep[noop + j] > INT64_MAX / i_[j]) return NULL;
  }
  PolyUOp *r = poly_uop_repeat(ctx, x, rep, ndim);

  /* shrink_to(noop + [k*(i*f+d) for ...]) */
  int64_t e1[POLY_MAX_DIMS];
  for (int j = 0; j < noop; j++)
    e1[j] = -1;
  for (int j = 0; j < nk; j++)
    e1[noop + j] = extent[j];
  r = poly_uop_shrink_to(ctx, r, e1, ndim);

  /* reshape(noop + flatten((k, i*f+d) for ...)) */
  int64_t s1[POLY_MAX_DIMS];
  for (int j = 0; j < noop; j++)
    s1[j] = sh[j];
  for (int j = 0; j < nk; j++) {
    s1[noop + 2 * j] = k_[j];
    s1[noop + 2 * j + 1] = span[j];
  }
  r = poly_uop_reshape(ctx, r, s1, noop + 2 * nk);

  /* shrink_to(noop + flatten((k, o*s) for ...)).reshape(noop + flatten((k, o, s) for ...)) */
  int64_t e2[POLY_MAX_DIMS], s2[POLY_MAX_DIMS];
  for (int j = 0; j < noop; j++) {
    e2[j] = -1;
    s2[j] = sh[j];
  }
  for (int j = 0; j < nk; j++) {
    e2[noop + 2 * j] = k_[j];
    e2[noop + 2 * j + 1] = stepped[j];
    s2[noop + 3 * j] = k_[j];
    s2[noop + 3 * j + 1] = o_[j];
    s2[noop + 3 * j + 2] = s_[j];
  }
  r = poly_uop_reshape(ctx, poly_uop_shrink_to(ctx, r, e2, noop + 2 * nk), s2, noop + 3 * nk);

  /* shrink_to(noop + flatten((k, o, 1) for ...)).reshape(noop + flatten((k, o) for ...)) */
  int64_t e3[POLY_MAX_DIMS], s3[POLY_MAX_DIMS];
  for (int j = 0; j < noop; j++) {
    e3[j] = -1;
    s3[j] = sh[j];
  }
  for (int j = 0; j < nk; j++) {
    e3[noop + 3 * j] = k_[j];
    e3[noop + 3 * j + 1] = o_[j];
    e3[noop + 3 * j + 2] = 1;
    s3[noop + 2 * j] = k_[j];
    s3[noop + 2 * j + 1] = o_[j];
  }
  r = poly_uop_reshape(ctx, poly_uop_shrink_to(ctx, r, e3, noop + 3 * nk), s3, noop + 2 * nk);

  /* permute(*range(noop), *[noop + i*2 + 1 for i in range(nk)],
   *[noop + i*2     for i in range(nk)]) */
  int64_t perm[POLY_MAX_DIMS];
  for (int j = 0; j < noop; j++)
    perm[j] = j;
  for (int j = 0; j < nk; j++)
    perm[noop + j] = noop + 2 * j + 1;
  for (int j = 0; j < nk; j++)
    perm[noop + nk + j] = noop + 2 * j;
  return poly_uop_permute(ctx, r, perm, noop + 2 * nk);
}

static bool resolve_pool_padding(const int64_t *padding, int n_padding, int nk, int64_t *out) {
  if (nk < 0 || nk > POLY_MAX_DIMS || !out) return false;
  if (!padding || n_padding == 0) {
    for (int i = 0; i < 2 * nk; i++)
      out[i] = 0;
    return true;
  }
  if (n_padding == 1) {
    for (int i = 0; i < 2 * nk; i++)
      out[i] = padding[0];
    return true;
  }
  if (n_padding == nk) {
    for (int i = 0; i < nk; i++) {
      out[2 * (nk - 1 - i)] = padding[i];
      out[2 * (nk - 1 - i) + 1] = padding[i];
    }
    return true;
  }
  if (n_padding == 2 * nk) {
    for (int i = 0; i < 2 * nk; i++)
      out[i] = padding[i];
    return true;
  }
  return false;
}

static void flat_padding_to_pairs(const int64_t *padding, int nk, int ndim, int64_t (*pairs)[2]) {
  int noop = ndim - nk;
  for (int i = 0; i < noop; i++) {
    pairs[i][0] = 0;
    pairs[i][1] = 0;
  }
  for (int j = 0; j < nk; j++) {
    int pi = 2 * (nk - 1 - j);
    pairs[noop + j][0] = padding[pi];
    pairs[noop + j][1] = padding[pi + 1];
  }
}

/* OpMixin._apply_ceil_mode (mixin/op.py:1274-1287). Shape arithmetic is
 * construction-time only; reject overflow rather than using allocation maxima. */
static bool apply_ceil_mode(
    const int64_t *shape,
    int ndim,
    const int64_t *k,
    const int64_t *s,
    const int64_t *d,
    int nk,
    int64_t *pads
) {
  for (int i = 0; i < nk; i++) {
    int p = 2 * (nk - 1 - i);
    int64_t input = shape[ndim - nk + i], before = pads[p], after = pads[p + 1];
    int64_t kernel, delta, windows, last, end, boundary, excess;
    if (__builtin_mul_overflow(d[i], k[i] - 1, &kernel) ||
        __builtin_add_overflow(kernel, (int64_t)1, &kernel) ||
        __builtin_add_overflow(input, before, &boundary) || boundary == INT64_MIN ||
        __builtin_add_overflow(boundary, after, &delta) ||
        __builtin_sub_overflow(delta, kernel, &delta))
      return false;
    windows = delta / s[i] + (delta > 0 && delta % s[i] != 0);
    if (__builtin_mul_overflow(s[i], windows, &last) ||
        __builtin_sub_overflow(last, boundary - 1, &excess) ||
        __builtin_add_overflow(last, kernel, &end) || __builtin_sub_overflow(end, boundary, &end) ||
        __builtin_sub_overflow(end, excess > 0 ? excess : 0, &end))
      return false;
    pads[p + 1] = end;
  }
  return true;
}

static PolyUOp *pool_padded(
    PolyCtx *ctx,
    PolyUOp *x,
    const int64_t *k,
    int nk,
    const int64_t *s,
    const int64_t *d,
    const int64_t *pads,
    PolyArg fill
) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < nk || ndim > POLY_MAX_DIMS) return NULL;
  int64_t pairs[POLY_MAX_DIMS][2];
  flat_padding_to_pairs(pads, nk, ndim, pairs);
  PolyUOp *padded = pad_value_arg(ctx, x, pairs, ndim, fill);
  return padded ? poly_uop_pool(ctx, padded, k, nk, s, d) : NULL;
}

/* OpMixin.avg_pool2d/max_pool2d share only padding/window construction.
 * Mean's accumulation and max's tie handling stay with existing reductions. */
static PolyUOp *pool2d_root(
    PolyCtx *ctx,
    PolyUOp *x,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    bool ceil_mode,
    bool average,
    bool count_include_pad,
    PolyUOp **indices
) {
  if (indices) *indices = NULL;
  if (!ctx || !x) return NULL;
  int nk = n_kernel == 0 ? 2 : n_kernel;
  if (nk <= 0 || nk > POLY_MAX_DIMS) return NULL;
  int64_t k[POLY_MAX_DIMS], s[POLY_MAX_DIMS], d[POLY_MAX_DIMS], pads[2 * POLY_MAX_DIMS];
  for (int i = 0; i < nk; i++) {
    k[i] = kernel ? kernel[i] : 2;
    s[i] = stride ? stride[i] : k[i];
    d[i] = dilation ? dilation[i] : 1;
    if (k[i] <= 0 || s[i] <= 0 || d[i] <= 0) return NULL;
  }
  if (!resolve_pool_padding(padding, n_padding, nk, pads)) return NULL;

  int64_t shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < nk) return NULL;
  int64_t reg_pads[2 * POLY_MAX_DIMS];
  memcpy(reg_pads, pads, 2 * nk * sizeof(int64_t));
  if (ceil_mode && !apply_ceil_mode(shape, ndim, k, s, d, nk, pads)) return NULL;
  PolyUOp *minimum = NULL;
  if (!average && !poly_dtype_bound_const(ctx, x->dtype, true, &minimum)) return NULL;
  PolyUOp *pooled =
      pool_padded(ctx, x, k, nk, s, d, pads, average ? poly_arg_float(0) : minimum->arg);
  if (!pooled) return NULL;
  int64_t axes[POLY_MAX_DIMS];
  for (int i = 0; i < nk; i++)
    axes[i] = ndim + i;
  if (average) {
    if (!ceil_mode && count_include_pad) {
      PolyDType acc;
      if (!poly_sum_acc_dtype(pooled->dtype, &acc)) return NULL;
      PolyUOp *sum =
          sum_axes_root_dtype(ctx, poly_uop_cast(ctx, pooled, acc), axes, nk, false, NULL);
      int64_t count = poly_shape_numel_checked(k, nk);
      if (count <= 0) return NULL;
      PolyUOp *out =
          sum ? poly_uop_div(ctx, sum, poly_uop_const_exact_int(ctx, POLY_WEAKINT, count)) : NULL;
      return out ? poly_uop_cast(ctx, out, poly_dtype_is_float(x->dtype) ? x->dtype : POLY_FLOAT32)
                 : NULL;
    }
    PolyUOp *ones = x;
    int64_t denominator_pads[2 * POLY_MAX_DIMS];
    memcpy(denominator_pads, pads, 2 * nk * sizeof(int64_t));
    if (count_include_pad) {
      int64_t pairs[POLY_MAX_DIMS][2];
      flat_padding_to_pairs(reg_pads, nk, ndim, pairs);
      ones = pad_value_arg(ctx, x, pairs, ndim, poly_arg_float(0));
      for (int i = 0; i < 2 * nk; i++)
        denominator_pads[i] -= reg_pads[i];
    }
    ones = ones ? poly_uop_const_like_int(ctx, ones, 1) : NULL;
    PolyUOp *counts =
        ones ? pool_padded(ctx, ones, k, nk, s, d, denominator_pads, poly_arg_float(0)) : NULL;
    PolyUOp *sum = sum_axes_root_dtype(ctx, pooled, axes, nk, false, NULL);
    counts = counts ? sum_axes_root_dtype(ctx, counts, axes, nk, false, NULL) : NULL;
    return sum && counts ? poly_uop_div(ctx, sum, counts) : NULL;
  }
  PolyUOp *values = max_axes_root(ctx, pooled, axes, nk, false);
  if (!indices || !values) return values;
  int64_t spatial = poly_shape_numel_checked(shape + ndim - nk, nk);
  if (spatial < 0) return NULL;
  PolyUOp *idx = arange_default_int(ctx, spatial, 0, -1);
  idx = idx ? poly_uop_reshape(ctx, idx, shape + ndim - nk, nk) : NULL;
  PolyUOp *idx_min = NULL;
  if (!idx || !poly_dtype_bound_const(ctx, idx->dtype, true, &idx_min)) return NULL;
  idx = pool_padded(ctx, idx, k, nk, s, d, pads, idx_min->arg);
  PolyUOp *maximum = max_axes_root(ctx, pooled, axes, nk, true);
  PolyUOp *mask = maximum ? poly_uop_eq(ctx, pooled, maximum) : NULL;
  idx = idx && mask ? poly_uop_mul(ctx, mask, idx) : NULL;
  idx = idx ? max_axes_root(ctx, idx, axes, nk, false) : NULL;
  *indices = idx ? poly_uop_elementwise_scalar_binop(
                       ctx, POLY_OP_SUB, idx, POLY_INT32, (double)spatial, true
                   )
                 : NULL;
  return *indices ? values : NULL;
}

PolyUOp *poly_uop_max_pool2d(
    PolyCtx *ctx,
    PolyUOp *x,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding
) {
  return pool2d_root(
      ctx, x, kernel, n_kernel, stride, dilation, padding, n_padding, false, false, true, NULL
  );
}

static PolyUOp *sum_axes_root_dtype(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    const PolyDType *dtype
);

/* Pinned conv2d is ordinary promoted multiplication followed by the shared
 * sum accumulation/cast-back contract and ordinary promoted bias addition
 * (mixin/__init__.py:439-449,1493-1507; mixin/reduce.py:13-17,19-44). */
static PolyUOp *poly_conv2d_dtype_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *weight,
    PolyUOp *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const PolyDType *dtype
) {
  if (!ctx || !x || !weight || groups <= 0) return NULL;
  int64_t x_shape[POLY_MAX_DIMS], w_shape[POLY_MAX_DIMS];
  int x_ndim = uop_shape(ctx, x, x_shape);
  int w_ndim = uop_shape(ctx, weight, w_shape);
  if (x_ndim < 3 || w_ndim != x_ndim) return NULL;
  int hw_ndim = x_ndim - 2;
  if (hw_ndim <= 0 || hw_ndim > POLY_MAX_DIMS) return NULL;
  int64_t bs = x_shape[0], cin_total = x_shape[1];
  int64_t cout = w_shape[0], cin = w_shape[1];
  if (groups * cin != cin_total || cout % groups != 0) return NULL;

  int64_t s[POLY_MAX_DIMS], d[POLY_MAX_DIMS], pads[2 * POLY_MAX_DIMS];
  for (int i = 0; i < hw_ndim; i++) {
    s[i] = stride ? stride[i] : 1;
    d[i] = dilation ? dilation[i] : 1;
    if (s[i] <= 0 || d[i] <= 0) return NULL;
  }
  if (!resolve_pool_padding(padding, n_padding, hw_ndim, pads)) return NULL;
  int64_t pad_pairs[POLY_MAX_DIMS][2];
  flat_padding_to_pairs(pads, hw_ndim, x_ndim, pad_pairs);
  PolyUOp *xp = poly_uop_pad_value(ctx, x, pad_pairs, x_ndim, 0.0);
  PolyUOp *pooled = poly_uop_pool(ctx, xp, &w_shape[2], hw_ndim, s, d);
  if (!pooled) return NULL;

  int64_t pshape[POLY_MAX_DIMS];
  int pndim = uop_shape(ctx, pooled, pshape);
  if (pndim != x_ndim + hw_ndim) return NULL;
  int64_t rcout = cout / groups;
  int oyx_ndim = hw_ndim;

  int xrw_ndim = 4 + 2 * hw_ndim;
  if (xrw_ndim > POLY_MAX_DIMS) return NULL;
  int64_t xr_shape[POLY_MAX_DIMS], xe_shape[POLY_MAX_DIMS], perm[POLY_MAX_DIMS];
  int pos = 0;
  xr_shape[pos++] = bs;
  xr_shape[pos++] = groups;
  xr_shape[pos++] = cin;
  xr_shape[pos++] = 1;
  for (int i = 0; i < oyx_ndim; i++)
    xr_shape[pos++] = pshape[2 + i];
  for (int i = 0; i < hw_ndim; i++)
    xr_shape[pos++] = w_shape[2 + i];
  PolyUOp *xr = poly_uop_reshape(ctx, pooled, xr_shape, xrw_ndim);
  memcpy(xe_shape, xr_shape, sizeof(int64_t) * xrw_ndim);
  xe_shape[3] = rcout;
  /* Pinned _broadcast_to returns self when the requested shape is unchanged
   * (mixin/movement.py:116-128). This occurs for one output channel and must
   * not leave a high-level no-op EXPAND in the Tensor graph. */
  PolyUOp *xe = poly_shape_equal(xr_shape, xrw_ndim, xe_shape, xrw_ndim)
                    ? xr
                    : poly_uop_expand(ctx, xr, xe_shape, xrw_ndim);

  pos = 0;
  perm[pos++] = 0;
  perm[pos++] = 1;
  perm[pos++] = 3;
  for (int i = 0; i < oyx_ndim; i++)
    perm[pos++] = 4 + i;
  perm[pos++] = 2;
  for (int i = 0; i < hw_ndim; i++)
    perm[pos++] = 4 + oyx_ndim + i;
  xe = poly_uop_permute(ctx, xe, perm, xrw_ndim);

  int64_t wr_shape[POLY_MAX_DIMS];
  pos = 0;
  wr_shape[pos++] = 1;
  wr_shape[pos++] = groups;
  wr_shape[pos++] = rcout;
  for (int i = 0; i < oyx_ndim; i++)
    wr_shape[pos++] = 1;
  wr_shape[pos++] = cin;
  for (int i = 0; i < hw_ndim; i++)
    wr_shape[pos++] = w_shape[2 + i];
  PolyUOp *wr = poly_uop_reshape(ctx, weight, wr_shape, xrw_ndim);

  if (!poly_uop_broadcasted_pair(ctx, &xe, &wr)) return NULL;
  PolyUOp *mul = poly_uop_alu2(ctx, POLY_OP_MUL, xe, wr);
  if (!mul) return NULL;
  int64_t sum_axes[POLY_MAX_DIMS];
  int n_sum = 1 + oyx_ndim;
  for (int i = 0; i < n_sum; i++)
    sum_axes[i] = xrw_ndim - 1 - i;
  PolyUOp *reduced = sum_axes_root_dtype(ctx, mul, sum_axes, n_sum, true, dtype);
  if (!reduced) return NULL;
  int64_t out_shape[POLY_MAX_DIMS];
  int out_ndim = 2 + oyx_ndim;
  out_shape[0] = bs;
  out_shape[1] = cout;
  for (int i = 0; i < oyx_ndim; i++)
    out_shape[2 + i] = pshape[2 + i];
  PolyUOp *ret = poly_uop_reshape(ctx, reduced, out_shape, out_ndim);
  if (bias) {
    int64_t bshape[POLY_MAX_DIMS];
    bshape[0] = 1;
    bshape[1] = cout;
    for (int i = 0; i < hw_ndim; i++)
      bshape[2 + i] = 1;
    PolyUOp *br = poly_uop_reshape(ctx, bias, bshape, out_ndim);
    if (!br || !poly_uop_broadcasted_pair(ctx, &ret, &br)) return NULL;
    ret = poly_uop_alu2(ctx, POLY_OP_ADD, ret, br);
  }
  return ret;
}

PolyUOp *poly_uop_conv2d(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *weight,
    PolyUOp *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding
) {
  return poly_conv2d_dtype_root(
      ctx, x, weight, bias, groups, stride, dilation, padding, n_padding, NULL
  );
}

/* OpMixin.conv_transpose2d: this is ordinary convolution after grouped
 * weight movement and input stride insertion, not another convolution kernel. */
static PolyUOp *conv_transpose2d_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *weight,
    PolyUOp *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const int64_t *output_padding,
    int n_output_padding
) {
  int64_t xs[POLY_MAX_DIMS], ws[POLY_MAX_DIMS], shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, xs), wn = tensor_static_shape(ctx, weight, ws);
  if (ndim < 3 || ndim != wn || ndim + 1 > POLY_MAX_DIMS || groups <= 0 || ws[0] % groups)
    return NULL;
  int nk = ndim - 2;
  if (2 + 2 * nk > POLY_MAX_DIMS) return NULL;
  int64_t pads[2 * POLY_MAX_DIMS], strides[POLY_MAX_DIMS], dilations[POLY_MAX_DIMS];
  if (!resolve_pool_padding(padding, n_padding, nk, pads)) return NULL;
  int np = output_padding ? (n_output_padding < nk ? n_output_padding : nk) : nk;
  if (np <= 0) return NULL;
  int64_t effective_pads[2 * POLY_MAX_DIMS];
  bool insert = false;
  for (int i = 0; i < nk; i++) {
    strides[i] = stride ? stride[i] : 1;
    dilations[i] = dilation ? dilation[i] : 1;
    if (strides[i] <= 0 || dilations[i] <= 0 || ws[i + 2] <= 0) return NULL;
    insert |= strides[i] > 1;
    if (i >= np) continue;
    int64_t op = output_padding ? output_padding[i] : 0;
    int p = 2 * (nk - 1 - i);
    int64_t full, before, after;
    if (__builtin_mul_overflow(ws[i + 2] - 1, dilations[i], &full) ||
        __builtin_sub_overflow(full, pads[p], &before) ||
        __builtin_sub_overflow(full, pads[p + 1], &after) ||
        __builtin_add_overflow(after, op, &after))
      return NULL;
    effective_pads[2 * (np - 1 - i)] = before;
    effective_pads[2 * (np - 1 - i) + 1] = after;
  }
  /* The pin zips output_padding, then conv2d resolves that resulting padding.
   * Keep its short/extra tuple behavior without reading past a C array. */
  if (!resolve_pool_padding(effective_pads, 2 * np, nk, pads)) return NULL;
  shape[0] = groups;
  shape[1] = ws[0] / groups;
  for (int i = 1; i < ndim; i++)
    shape[i + 1] = ws[i];
  PolyUOp *w = poly_uop_reshape(ctx, weight, shape, ndim + 1);
  int64_t perm[POLY_MAX_DIMS], flip[POLY_MAX_DIMS];
  for (int i = 0; i <= ndim; i++)
    perm[i] = i;
  perm[1] = 2;
  perm[2] = 1;
  w = w ? poly_uop_permute(ctx, w, perm, ndim + 1) : NULL;
  for (int i = 0; i < nk; i++)
    flip[i] = i + 3;
  w = w ? poly_uop_flip(ctx, w, flip, nk) : NULL;
  if (insert) {
    shape[0] = xs[0];
    shape[1] = xs[1];
    int64_t pairs[POLY_MAX_DIMS][2] = {{0}};
    for (int i = 0; i < nk; i++) {
      shape[2 + 2 * i] = xs[2 + i];
      shape[3 + 2 * i] = 1;
      pairs[3 + 2 * i][1] = strides[i] - 1;
    }
    x = poly_uop_reshape(ctx, x, shape, 2 + 2 * nk);
    x = x ? pad_value_arg(ctx, x, pairs, 2 + 2 * nk, poly_arg_int(0)) : NULL;
    for (int i = 0; i < nk; i++) {
      if (xs[2 + i] > INT64_MAX / strides[i]) return NULL;
      shape[2 + i] = xs[2 + i] * strides[i];
    }
    x = x ? poly_uop_reshape(ctx, x, shape, ndim) : NULL;
    int64_t ends[POLY_MAX_DIMS];
    ends[0] = ends[1] = -1;
    for (int i = 0; i < nk; i++)
      ends[2 + i] = shape[2 + i] - (strides[i] - 1);
    x = x ? poly_uop_shrink_to(ctx, x, ends, ndim) : NULL;
  }
  if (ws[1] > INT64_MAX / groups) return NULL;
  shape[0] = groups * ws[1];
  shape[1] = ws[0] / groups;
  for (int i = 2; i < ndim; i++)
    shape[i] = ws[i];
  w = w ? poly_uop_reshape(ctx, w, shape, ndim) : NULL;
  return x && w ? poly_uop_conv2d(ctx, x, w, bias, groups, NULL, dilations, pads, 2 * nk) : NULL;
}

PolyUOp *poly_uop_batchnorm(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *weight,
    PolyUOp *bias,
    PolyUOp *mean,
    PolyUOp *invstd,
    const int64_t *axes,
    int n_axes
) {
  if (!ctx || !x || !mean || !invstd) return NULL;
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 0 || n_axes <= 0 || n_axes > ndim) return NULL;
  bool keep[POLY_MAX_DIMS] = {false};
  for (int i = 0; i < n_axes; i++) {
    int ax = (int)axes[i];
    if (ax < 0) ax += ndim;
    if (ax < 0 || ax >= ndim) return NULL;
    keep[ax] = true;
  }
  int64_t rshape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    rshape[i] = keep[i] ? shape[i] : 1;
  PolyUOp *m = poly_uop_reshape(ctx, mean, rshape, ndim);
  PolyUOp *centered = poly_uop_sub(ctx, x, m);
  if (weight) centered = poly_uop_mul(ctx, centered, poly_uop_reshape(ctx, weight, rshape, ndim));
  PolyUOp *inv =
      (poly_uop_ndim(ctx, invstd) == n_axes) ? poly_uop_reshape(ctx, invstd, rshape, ndim) : invstd;
  PolyUOp *ret = poly_uop_mul(ctx, centered, inv);
  if (bias) ret = poly_uop_add(ctx, ret, poly_uop_reshape(ctx, bias, rshape, ndim));
  return ret;
}

/* The Tensor boundary applies pinned composite programs independently to the
 * retained logical roots and exact ordered current occurrences. The physical
 * result is never reconstructed by substituting logical identities. */
static PolyTensor *tensor_composite_result(
    PolyCtx *ctx,
    PolyUOp *logical,
    PolyUOp *physical,
    PolyTensor **inputs,
    int n_inputs
) {
  if (!ctx || !physical || !inputs || n_inputs <= 0) return NULL;
  PolyDevice device = POLY_DEVICE_AUTO;
  if (!tensor_operand_device(ctx, inputs, n_inputs, &device)) return NULL;
  PolyTensor *out = poly_tensor_create_result(
      ctx, inputs, n_inputs, logical, physical, POLY_TENSOR_VALUE, device
  );
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

PolyTensor *poly_tensor_pool(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation
) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  return tensor_unary_result(
      ctx, src,
      build_logical ? poly_uop_pool(ctx, src->uop_logical, kernel, n_kernel, stride, dilation)
                    : NULL,
      poly_uop_pool(ctx, current, kernel, n_kernel, stride, dilation)
  );
}

PolyTensor *poly_tensor_max_pool2d(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    bool ceil_mode,
    PolyTensor **indices
) {
  if (indices) *indices = NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *pi = NULL, *li = NULL;
  PolyUOp *p = pool2d_root(
      ctx, current, kernel, n_kernel, stride, dilation, padding, n_padding, ceil_mode, false, true,
      indices ? &pi : NULL
  );
  PolyUOp *l = build_logical ? pool2d_root(
                                   ctx, src->uop_logical, kernel, n_kernel, stride, dilation,
                                   padding, n_padding, ceil_mode, false, true, indices ? &li : NULL
                               )
                             : NULL;
  PolyTensor *out = tensor_unary_result(ctx, src, l, p);
  if (out && indices) {
    *indices = tensor_unary_result(ctx, src, li, pi);
    if (!*indices) {
      poly_tensor_release(out);
      return NULL;
    }
  }
  return out;
}

PolyTensor *poly_tensor_avg_pool2d(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    bool ceil_mode,
    bool count_include_pad
) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  PolyUOp *p = pool2d_root(
      ctx, src->uop_physical, kernel, n_kernel, stride, dilation, padding, n_padding, ceil_mode,
      true, count_include_pad, NULL
  );
  PolyUOp *l = logical ? pool2d_root(
                             ctx, src->uop_logical, kernel, n_kernel, stride, dilation, padding,
                             n_padding, ceil_mode, true, count_include_pad, NULL
                         )
                       : NULL;
  return tensor_unary_result(ctx, src, l, p);
}

PolyTensor *poly_tensor_conv_transpose2d(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const int64_t *output_padding,
    int n_output_padding
) {
  PolyTensor *inputs[3] = {src, weight, bias};
  int n = bias ? 3 : 2;
  int logical = poly_tensor_result_builds_logical(ctx, inputs, n);
  if (logical < 0) return NULL;
  PolyUOp *p = conv_transpose2d_root(
      ctx, src->uop_physical, weight->uop_physical, bias ? bias->uop_physical : NULL, groups,
      stride, dilation, padding, n_padding, output_padding, n_output_padding
  );
  PolyUOp *l =
      logical ? conv_transpose2d_root(
                    ctx, src->uop_logical, weight->uop_logical, bias ? bias->uop_logical : NULL,
                    groups, stride, dilation, padding, n_padding, output_padding, n_output_padding
                )
              : NULL;
  return tensor_composite_result(ctx, l, p, inputs, n);
}

PolyTensor *poly_tensor_conv2d_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const PolyDType *dtype
) {
  PolyTensor *inputs[3] = {src, weight, bias};
  int n_inputs = bias ? 3 : 2;
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *src_current = tensor_current_uop(src);
  PolyUOp *weight_current = tensor_current_uop(weight);
  PolyUOp *bias_current = tensor_current_uop(bias);
  if (!src_current || !weight_current || (bias && !bias_current)) return NULL;
  PolyUOp *physical = poly_conv2d_dtype_root(
      ctx, src_current, weight_current, bias_current, groups, stride, dilation, padding, n_padding,
      dtype
  );
  PolyUOp *logical = build_logical ? poly_conv2d_dtype_root(
                                         ctx, src->uop_logical, weight->uop_logical,
                                         bias ? bias->uop_logical : NULL, groups, stride, dilation,
                                         padding, n_padding, dtype
                                     )
                                   : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_conv2d(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding
) {
  return poly_tensor_conv2d_dtype(
      ctx, src, weight, bias, groups, stride, dilation, padding, n_padding, NULL
  );
}

PolyTensor *poly_tensor_batchnorm(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    PolyTensor *mean,
    PolyTensor *invstd,
    const int64_t *axes,
    int n_axes
) {
  PolyTensor *inputs[5] = {src, mean, invstd, weight, bias};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 5);
  if (build_logical < 0) return NULL;
  PolyUOp *src_current = tensor_current_uop(src);
  PolyUOp *weight_current = tensor_current_uop(weight);
  PolyUOp *bias_current = tensor_current_uop(bias);
  PolyUOp *mean_current = tensor_current_uop(mean);
  PolyUOp *invstd_current = tensor_current_uop(invstd);
  if (!src_current || !mean_current || !invstd_current || (weight && !weight_current) ||
      (bias && !bias_current))
    return NULL;
  PolyUOp *physical = poly_uop_batchnorm(
      ctx, src_current, weight_current, bias_current, mean_current, invstd_current, axes, n_axes
  );
  PolyUOp *logical = build_logical ? poly_uop_batchnorm(
                                         ctx, src->uop_logical, weight ? weight->uop_logical : NULL,
                                         bias ? bias->uop_logical : NULL, mean->uop_logical,
                                         invstd->uop_logical, axes, n_axes
                                     )
                                   : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 5);
}

static PolyUOp *poly_unsqueeze_axis(PolyCtx *ctx, PolyUOp *x, int axis);

/* Current `_one_hot_along_dim` compares the integer index directly with a
 * right-aligned arange (mixin/op.py:1008-1012). Keep this helper as the
 * shared graph spelling for one_hot, gather, and single-Tensor indexing. */
static PolyUOp *one_hot_along_dim(PolyCtx *ctx, PolyUOp *index, int64_t num_classes, int dim) {
  if (!ctx || !index || num_classes < 0 || !poly_dtype_is_int(index->dtype)) return NULL;
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, index, shape);
  if (ndim <= 0) return NULL;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) return NULL;
  int offset = ndim - dim - 1;
  PolyUOp *classes = arange_default_int(ctx, 0, num_classes, 1);
  if (!classes) return NULL;
  int64_t class_shape[POLY_MAX_DIMS];
  class_shape[0] = num_classes;
  for (int i = 0; i < offset; i++)
    class_shape[i + 1] = 1;
  /* `_broadcast_to` returns self for the unchanged one-dimensional arange.
   * Avoid an extra no-op RESHAPE when offset is zero. */
  if (offset > 0) classes = poly_uop_reshape(ctx, classes, class_shape, offset + 1);
  return classes ? poly_uop_eq(ctx, index, classes) : NULL;
}

/* Pinned `.sum(axis, dtype=x.dtype)` does not apply default accumulator
 * promotion (mixin/__init__.py:180 and reduce.py:_reduce). */
static PolyUOp *sum_axis_keep_dtype(PolyCtx *ctx, PolyUOp *x, int axis) {
  if (!ctx || !x) return NULL;
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim <= 0) return NULL;
  if (axis < 0) axis += ndim;
  if (axis < 0 || axis >= ndim) return NULL;
  int64_t reduce_axis[1] = {axis};
  return poly_uop_reduce_axis(ctx, POLY_OP_ADD, x, reduce_axis, 1);
}

/* OpMixin.max_unpool2d (op.py:1391-1427). WHERE rather than multiplication
 * keeps unselected infinities/NaNs out of the reduction. */
static PolyUOp *max_unpool2d_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *indices,
    const int64_t *kernel,
    int nk,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const int64_t *output_size,
    int n_output
) {
  int64_t shape[POLY_MAX_DIMS], out[POLY_MAX_DIMS], pads[2 * POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 3 || nk != ndim - 2 || n_output < 0 || n_output > POLY_MAX_DIMS ||
      (n_output && (!output_size || n_output < nk)) ||
      !resolve_pool_padding(padding, n_padding, nk, pads))
    return NULL;
  out[0] = shape[0];
  out[1] = shape[1];
  for (int i = 0; i < nk; i++) {
    if (n_output) {
      out[i + 2] = output_size[n_output - nk + i];
      continue;
    }
    int64_t k = kernel ? kernel[i] : 2, s = stride ? stride[i] : k, d = dilation ? dilation[i] : 1;
    int64_t result, extent;
    if (k <= 0 || s <= 0 || d <= 0 || __builtin_mul_overflow(shape[i + 2] - 1, s, &result) ||
        __builtin_mul_overflow(k - 1, d, &extent) ||
        __builtin_sub_overflow(result, pads[2 * (nk - i - 1)], &result) ||
        __builtin_sub_overflow(result, pads[2 * (nk - i - 1) + 1], &result) ||
        __builtin_add_overflow(result, extent, &result) ||
        __builtin_add_overflow(result, (int64_t)1, &result))
      return NULL;
    out[i + 2] = result;
  }
  int64_t spatial = poly_shape_numel_checked(out + 2, nk);
  int64_t count = poly_shape_numel_checked(shape + 2, nk);
  if (spatial < 0 || count < 0) return NULL;
  int64_t view[] = {shape[0], shape[1], 1, count};
  PolyUOp *idx = poly_uop_reshape(ctx, indices, view, 4);
  PolyUOp *values = poly_uop_reshape(ctx, x, view, 4);
  PolyUOp *mask = idx ? one_hot_along_dim(ctx, idx, spatial, 2) : NULL;
  PolyUOp *selected =
      mask && values
          ? poly_uop_where(ctx, mask, values, poly_uop_const_exact_int(ctx, POLY_WEAKINT, 0))
          : NULL;
  int64_t axis = 3;
  PolyUOp *ret = selected ? sum_axes_root_dtype(ctx, selected, &axis, 1, false, NULL) : NULL;
  return ret ? poly_uop_reshape(ctx, ret, out, ndim) : NULL;
}

PolyTensor *poly_tensor_max_unpool2d(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *indices,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const int64_t *output_size,
    int n_output
) {
  PolyTensor *inputs[] = {src, indices};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p = max_unpool2d_root(
      ctx, src->uop_physical, indices->uop_physical, kernel, n_kernel, stride, dilation, padding,
      n_padding, output_size, n_output
  );
  PolyUOp *l = logical ? max_unpool2d_root(
                             ctx, src->uop_logical, indices->uop_logical, kernel, n_kernel, stride,
                             dilation, padding, n_padding, output_size, n_output
                         )
                       : NULL;
  return tensor_composite_result(ctx, l, p, inputs, 2);
}

PolyUOp *poly_uop_one_hot(PolyCtx *ctx, PolyUOp *x, int64_t num_classes) {
  if (!ctx || !x || num_classes < 0 || !poly_dtype_is_int(x->dtype)) return NULL;
  PolyUOp *index = poly_unsqueeze_axis(ctx, x, -1);
  PolyUOp *mask = index ? one_hot_along_dim(ctx, index, num_classes, -1) : NULL;
  if (!mask) return NULL;
  /* Current one_hot is comparison.where(1, 0). Python literals enter as weak
   * constants, so the result remains weakint (mixin/op.py:1013-1024). */
  return poly_uop_where(
      ctx, mask, poly_uop_const_exact_int(ctx, POLY_WEAKINT, 1),
      poly_uop_const_exact_int(ctx, POLY_WEAKINT, 0)
  );
}

PolyTensor *poly_tensor_one_hot(PolyCtx *ctx, PolyTensor *x, int64_t num_classes) {
  int build_logical = tensor_unary_builds_logical(ctx, x);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(x);
  if (!current) return NULL;
  PolyUOp *physical = poly_uop_one_hot(ctx, current, num_classes);
  PolyUOp *logical = build_logical ? poly_uop_one_hot(ctx, x->uop_logical, num_classes) : NULL;
  PolyTensor *inputs[1] = {x};
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

/* Parsed index arrays implement OpMixin._getitem, not a new graph dialect.
 * Frontends only normalize language syntax/bounds; C owns both graph domains. */
static int tensor_static_shape(PolyCtx *ctx, PolyUOp *u, int64_t *shape) {
  int n = u ? poly_uop_ndim(ctx, u) : -1;
  if (n < 0 || n > POLY_MAX_DIMS) return -1;
  for (int d = 0; d < n; d++)
    if (poly_uop_const_i64(poly_uop_shape_dim(ctx, u, d), &shape[d]) != 0 || shape[d] < 0)
      return -1;
  return n;
}

/* Evaluate all four polynomials on the same fractional coordinate. Expanding
 * distances 1+t and 2-t later can contract coordinate arithmetic differently
 * across samples at integer boundaries. */
static PolyUOp *cubic_weight(PolyCtx *ctx, PolyUOp *t, double a, double b, double c, double d) {
  PolyUOp *v = poly_uop_mul(ctx, t, poly_uop_const_typed(ctx, t->dtype, a));
  v = poly_uop_add(ctx, v, poly_uop_const_typed(ctx, t->dtype, b));
  v = poly_uop_add(ctx, poly_uop_mul(ctx, v, t), poly_uop_const_typed(ctx, t->dtype, c));
  return poly_uop_add(ctx, poly_uop_mul(ctx, v, t), poly_uop_const_typed(ctx, t->dtype, d));
}

static PolyUOp *cubic_sample_axis_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *p,
    int axis,
    double a,
    bool exclude_outside
) {
  int64_t expand[POLY_MAX_DIMS], reshape[POLY_MAX_DIMS], ps[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, expand);
  if (ndim < 1 || axis < 0 || axis >= ndim || tensor_static_shape(ctx, p, ps) != 1 ||
      expand[axis] <= 0 || !isfinite(a) || !poly_dtype_is_float(x->dtype))
    return NULL;
  int64_t in = expand[axis];
  for (int d = 0; d < ndim; d++)
    reshape[d] = 1;
  reshape[axis] = expand[axis] = ps[0];
  PolyDType calc = poly_dtype_eq(x->dtype, POLY_FLOAT64) ? POLY_FLOAT64 : POLY_FLOAT32;
  p = poly_uop_cast(ctx, p, calc);
  PolyUOp *base = poly_uop_floor(ctx, p);
  PolyUOp *t = poly_uop_sub(ctx, p, base);
  PolyUOp *weights[4] = {
      cubic_weight(ctx, t, a, -2 * a, a, 0),
      cubic_weight(ctx, t, a + 2, -(a + 3), 0, 1),
      cubic_weight(ctx, t, -(a + 2), 2 * a + 3, -a, 0),
      cubic_weight(ctx, t, -a, a, 0, 0),
  };
  PolyUOp *indices[4], *total = NULL;
  base = poly_uop_cast(ctx, base, POLY_INT64);
  for (int k = 0; k < 4; k++) {
    PolyUOp *index = poly_uop_add(ctx, base, poly_uop_const_exact_int(ctx, POLY_INT64, k - 1));
    PolyUOp *weight = weights[k];
    if (exclude_outside) {
      PolyUOp *outside = poly_uop_binop(
          ctx, POLY_OP_OR,
          poly_uop_binop(ctx, POLY_OP_CMPLT, index, poly_uop_const_exact_int(ctx, POLY_INT64, 0)),
          poly_uop_binop(
              ctx, POLY_OP_CMPLT, poly_uop_const_exact_int(ctx, POLY_INT64, in - 1), index
          )
      );
      weight = poly_uop_where(ctx, outside, poly_uop_const_typed(ctx, calc, 0), weight);
    }
    weights[k] = weight;
    total = total ? poly_uop_add(ctx, total, weight) : weight;
    indices[k] = index;
  }
  if (exclude_outside) total = poly_uop_add(ctx, total, poly_uop_const_typed(ctx, calc, 1e-9));
  PolyUOp *sum = NULL;
  for (int k = 0; k < 4; k++) {
    PolyUOp *index = indices[k];
    /* Clamp samples, not coordinates: negative half-pixels affect weights. */
    PolyUOp *lo = poly_uop_const_exact_int(ctx, POLY_INT64, 0);
    PolyUOp *hi = poly_uop_const_exact_int(ctx, POLY_INT64, in - 1);
    index = poly_uop_where(ctx, poly_uop_binop(ctx, POLY_OP_CMPLT, index, lo), lo, index);
    index = poly_uop_where(ctx, poly_uop_binop(ctx, POLY_OP_CMPLT, hi, index), hi, index);
    index = poly_uop_expand(ctx, poly_uop_reshape(ctx, index, reshape, ndim), expand, ndim);
    PolyUOp *weight = exclude_outside ? poly_uop_div(ctx, weights[k], total) : weights[k];
    weight = poly_uop_expand(ctx, poly_uop_reshape(ctx, weight, reshape, ndim), expand, ndim);
    PolyUOp *term = poly_uop_mul(
        ctx, poly_uop_cast(ctx, poly_uop_gather_dim(ctx, x, axis, index), calc), weight
    );
    sum = sum ? poly_uop_add(ctx, sum, term) : term;
  }
  return sum;
}

PolyTensor *poly_tensor_cubic_sample_axis(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *coordinates,
    int axis,
    double a,
    bool exclude_outside
) {
  PolyTensor *inputs[] = {x, coordinates};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p = cubic_sample_axis_root(
      ctx, x->uop_physical, coordinates->uop_physical, axis, a, exclude_outside
  );
  PolyUOp *l = logical ? cubic_sample_axis_root(
                             ctx, x->uop_logical, coordinates->uop_logical, axis, a, exclude_outside
                         )
                       : NULL;
  return tensor_composite_result(ctx, l, p, inputs, 2);
}

/* OpMixin.interpolate (mixin/op.py:1046-1085): coordinates stay integer until
 * the linear fraction; never read host indices or substitute max dimensions. */
static PolyUOp *interpolate_root(
    PolyCtx *ctx,
    PolyUOp *x,
    const int64_t *size,
    int n_size,
    const char *mode,
    bool align_corners
) {
  int64_t shape[POLY_MAX_DIMS], expand[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (!size || !mode || n_size <= 0 || n_size > ndim) return NULL;
  bool linear = strcmp(mode, "linear") == 0, exact = strcmp(mode, "nearest-exact") == 0;
  bool cubic = strcmp(mode, "bicubic") == 0;
  if ((!linear && !exact && !cubic && strcmp(mode, "nearest")) ||
      (align_corners && !linear && !cubic) ||
      (cubic && (n_size != 2 || !poly_dtype_is_float(x->dtype))))
    return NULL;
  memcpy(expand, shape, ndim * sizeof(int64_t));
  PolyDType dtype = x->dtype;
  for (int j = n_size - 1; j >= 0; j--) {
    int axis = ndim - n_size + j;
    int64_t in = shape[axis], out = size[j], reshape[POLY_MAX_DIMS];
    if (in <= 0 || out < 0 || (!linear && out == 0) || out > INT64_MAX / 2) return NULL;
    for (int i = 0; i < ndim; i++)
      reshape[i] = 1;
    reshape[axis] = expand[axis] = out;
    if (cubic) {
      PolyDType calc = poly_dtype_eq(x->dtype, POLY_FLOAT64) ? POLY_FLOAT64 : POLY_FLOAT32;
      double scale =
          align_corners ? (out > 1 ? (double)(in - 1) / (out - 1) : 0) : (double)in / out;
      PolyUOp *p = poly_uop_arange_float_dtype(ctx, 0, (double)out, 1, calc);
      if (!align_corners) p = poly_uop_add(ctx, p, poly_uop_const_typed(ctx, calc, 0.5));
      p = poly_uop_mul(ctx, p, poly_uop_const_typed(ctx, calc, scale));
      if (!align_corners) p = poly_uop_sub(ctx, p, poly_uop_const_typed(ctx, calc, 0.5));
      x = cubic_sample_axis_root(ctx, x, p, axis, -.75, false);
    } else if (linear) {
      int64_t den = align_corners ? (out > 1 ? out - 1 : 1) : out * 2;
      int64_t upper_value;
      if (__builtin_mul_overflow(in - 1, den, &upper_value)) return NULL;
      PolyUOp *arr = arange_default_int(ctx, 0, out, 1);
      PolyUOp *num = align_corners ? poly_uop_elementwise_scalar_binop(
                                         ctx, POLY_OP_MUL, arr, POLY_INT32, (double)(in - 1), false
                                     )
                                   : poly_uop_sub(
                                         ctx,
                                         poly_uop_mul(
                                             ctx,
                                             poly_uop_add(
                                                 ctx,
                                                 poly_uop_elementwise_scalar_binop(
                                                     ctx, POLY_OP_MUL, arr, POLY_INT32, 2, false
                                                 ),
                                                 poly_uop_const_exact_int(ctx, POLY_WEAKINT, 1)
                                             ),
                                             poly_uop_const_exact_int(ctx, POLY_WEAKINT, in)
                                         ),
                                         poly_uop_const_exact_int(ctx, POLY_WEAKINT, out)
                                     );
      PolyUOp *lower = poly_uop_const_exact_int(ctx, POLY_WEAKINT, 0);
      PolyUOp *upper = poly_uop_const_exact_int(ctx, POLY_WEAKINT, upper_value);
      /* clamp uses comparisons/WHERE, not minimum/maximum's integer bit ops. */
      num = poly_uop_where(ctx, poly_uop_binop(ctx, POLY_OP_CMPLT, num, lower), lower, num);
      num = poly_uop_where(ctx, poly_uop_binop(ctx, POLY_OP_CMPLT, upper, num), upper, num);
      PolyUOp *denom = poly_uop_const_exact_int(ctx, POLY_WEAKINT, den);
      PolyUOp *low = poly_uop_binop(ctx, POLY_OP_FLOORDIV, num, denom);
      PolyUOp *high = poly_uop_binop(
          ctx, POLY_OP_FLOORDIV,
          poly_uop_sub(
              ctx, poly_uop_add(ctx, num, denom), poly_uop_const_exact_int(ctx, POLY_WEAKINT, 1)
          ),
          denom
      );
      PolyUOp *fraction = poly_uop_div(
          ctx, poly_uop_cast(ctx, poly_uop_binop(ctx, POLY_OP_FLOORMOD, num, denom), POLY_FLOAT32),
          denom
      );
      low = low ? poly_uop_expand(ctx, poly_uop_reshape(ctx, low, reshape, ndim), expand, ndim)
                : NULL;
      high = high ? poly_uop_expand(ctx, poly_uop_reshape(ctx, high, reshape, ndim), expand, ndim)
                  : NULL;
      fraction =
          fraction
              ? poly_uop_expand(ctx, poly_uop_reshape(ctx, fraction, reshape, ndim), expand, ndim)
              : NULL;
      PolyUOp *a = low ? poly_uop_gather_dim(ctx, x, axis, low) : NULL;
      PolyUOp *b = high ? poly_uop_gather_dim(ctx, x, axis, high) : NULL;
      x = a && b && fraction ? poly_uop_lerp(ctx, a, b, fraction, false) : NULL;
    } else {
      PolyUOp *arr = poly_uop_arange_float_dtype(ctx, 0, (double)out, 1, POLY_FLOAT32);
      if (exact)
        arr = poly_uop_elementwise_scalar_binop(ctx, POLY_OP_ADD, arr, POLY_FLOAT32, 0.5, false);
      PolyUOp *index = poly_uop_elementwise_scalar_binop(
          ctx, POLY_OP_MUL, arr, POLY_FLOAT32, (double)in / out, true
      );
      index = poly_uop_cast(ctx, index, POLY_INT32);
      index = index
                  ? poly_uop_expand(ctx, poly_uop_reshape(ctx, index, reshape, ndim), expand, ndim)
                  : NULL;
      x = index ? poly_uop_gather_dim(ctx, x, axis, index) : NULL;
    }
    if (!x) return NULL;
  }
  return poly_uop_cast(ctx, x, dtype);
}

PolyTensor *poly_tensor_interpolate(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *size,
    int n_size,
    const char *mode,
    bool align_corners
) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  PolyUOp *p = interpolate_root(ctx, src->uop_physical, size, n_size, mode, align_corners);
  PolyUOp *l =
      logical ? interpolate_root(ctx, src->uop_logical, size, n_size, mode, align_corners) : NULL;
  return tensor_unary_result(ctx, src, l, p);
}

/* OpMixin._masked_merge: fold each duplicate axis in reverse order, preserving
 * the last indexed value even when it is zero. Shared by scatter and setitem. */
static PolyUOp *masked_merge(
    PolyCtx *ctx,
    PolyUOp *self,
    PolyUOp *values,
    PolyUOp *mask,
    const int64_t *axes,
    int n_axes
) {
  for (int a = n_axes - 1; a >= 0; a--) {
    int64_t ms[POLY_MAX_DIMS], vs[POLY_MAX_DIMS];
    int mn = tensor_static_shape(ctx, mask, ms), vn = tensor_static_shape(ctx, values, vs);
    int d = (int)axes[a];
    if (mn < 0 || vn != mn || d < 0 || d >= mn || ms[d] != vs[d] || ms[d] == 0) return NULL;
    PolyUOp *am = NULL, *av = NULL;
    for (int64_t k = 0; k < ms[d]; k++) {
      int64_t mp[POLY_MAX_DIMS][2], vp[POLY_MAX_DIMS][2];
      for (int j = 0; j < mn; j++) {
        mp[j][0] = vp[j][0] = j == d ? k : 0;
        mp[j][1] = j == d ? k + 1 : ms[j];
        vp[j][1] = j == d ? k + 1 : vs[j];
      }
      PolyUOp *m = poly_uop_shrink(ctx, mask, mp, mn), *v = poly_uop_shrink(ctx, values, vp, vn);
      if (!m || !v) return NULL;
      av = av ? poly_uop_where(ctx, m, v, av) : v;
      am = am ? poly_uop_alu2(ctx, POLY_OP_OR, am, m) : m;
      if (!av || !am) return NULL;
    }
    mask = am;
    values = av;
  }
  for (int a = n_axes - 1; a >= 0; a--) {
    int64_t ms[POLY_MAX_DIMS], vs[POLY_MAX_DIMS];
    int n = tensor_static_shape(ctx, mask, ms), vn = tensor_static_shape(ctx, values, vs);
    int d = (int)axes[a];
    if (n < 0 || vn != n || ms[d] != 1 || vs[d] != 1) return NULL;
    for (int j = d; j < n - 1; j++) {
      ms[j] = ms[j + 1];
      vs[j] = vs[j + 1];
    }
    mask = poly_uop_reshape(ctx, mask, ms, n - 1);
    values = poly_uop_reshape(ctx, values, vs, n - 1);
  }
  return mask && values ? poly_uop_where(ctx, mask, values, self) : NULL;
}

static PolyUOp *index_normalize_tensor(PolyCtx *ctx, PolyUOp *index, int64_t size) {
  PolyUOp *zero = broadcast_shape_const(ctx, 0), *bound = broadcast_shape_const(ctx, size);
  return poly_uop_where(
      ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, index, zero), poly_uop_add(ctx, index, bound), index
  );
}

/* OpMixin._getitem advanced branch, after one aggregate view transformation. */
static PolyUOp *index_advanced(
    PolyCtx *ctx,
    PolyUOp *x,
    const int *dims,
    PolyUOp **indices,
    int nt,
    PolyUOp *value
) {
  int64_t shape[POLY_MAX_DIMS], big[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 0 || nt <= 0 || nt > ndim) return NULL;
  PolyUOp *big_dims[POLY_MAX_DIMS];
  int bn = poly_uop_broadcast_shape(ctx, indices, nt, big_dims, POLY_MAX_DIMS);
  if (bn < 0 || ndim + bn > POLY_MAX_DIMS) return NULL;
  for (int i = 0; i < bn; i++)
    if (poly_uop_const_i64(big_dims[i], &big[i]) != 0) return NULL;
  bool consecutive = true;
  for (int i = 0; i < nt; i++)
    consecutive &= dims[i] == dims[0] + i;
  if (!value && nt > 1 && consecutive) {
    int64_t strides[POLY_MAX_DIMS], total = 1;
    for (int i = nt - 1; i >= 0; i--) {
      strides[i] = total;
      if (shape[dims[i]] != 0 && total > INT64_MAX / shape[dims[i]]) return NULL;
      total *= shape[dims[i]];
    }
    PolyUOp *linear = NULL, *valid = NULL;
    for (int i = 0; i < nt; i++) {
      PolyUOp *term = poly_uop_mul(ctx, indices[i], broadcast_shape_const(ctx, strides[i]));
      PolyUOp *ok = poly_uop_alu2(
          ctx, POLY_OP_AND, poly_uop_ge(ctx, indices[i], broadcast_shape_const(ctx, 0)),
          poly_uop_alu2(ctx, POLY_OP_CMPLT, indices[i], broadcast_shape_const(ctx, shape[dims[i]]))
      );
      linear = linear ? poly_uop_add(ctx, linear, term) : term;
      /* ElementwiseMixin.uprod uses AND, not MUL, for boolean masks. */
      valid = valid ? poly_uop_alu2(ctx, POLY_OP_AND, valid, ok) : ok;
      if (!linear || !valid) return NULL;
    }
    int64_t flattened[POLY_MAX_DIMS], valid_shape[POLY_MAX_DIMS];
    int fn = 0, vn = 0;
    for (int i = 0; i < dims[0]; i++) {
      flattened[fn++] = shape[i];
      valid_shape[vn++] = 1;
    }
    flattened[fn++] = total;
    for (int i = 0; i < bn; i++)
      valid_shape[vn++] = big[i];
    for (int i = dims[nt - 1] + 1; i < ndim; i++) {
      flattened[fn++] = shape[i];
      valid_shape[vn++] = 1;
    }
    PolyUOp *flat = poly_uop_reshape(ctx, x, flattened, fn);
    PolyUOp *idx = poly_uop_where(ctx, valid, linear, broadcast_shape_const(ctx, 0));
    /* Recursive single-Tensor indexing normalizes the constructed index too. */
    idx = idx ? index_normalize_tensor(ctx, idx, total) : NULL;
    PolyUOp *out = flat && idx ? index_advanced(ctx, flat, dims, &idx, 1, NULL) : NULL;
    valid = poly_uop_reshape(ctx, valid, valid_shape, vn);
    return out && valid ? poly_uop_where(ctx, valid, out, broadcast_shape_const(ctx, 0)) : NULL;
  }

  int64_t pre[POLY_MAX_DIMS], xr[POLY_MAX_DIMS], sum_axes[POLY_MAX_DIMS];
  int pn = 0;
  for (int d = 0; d < dims[0]; d++)
    pre[pn++] = shape[d];
  for (int d = 0; d < bn; d++)
    pre[pn++] = big[d];
  for (int d = dims[0]; d < ndim; d++)
    pre[pn++] = shape[d];
  PolyUOp *mask = NULL;
  for (int i = 0; i < nt; i++) {
    int64_t is[POLY_MAX_DIMS];
    int in = tensor_static_shape(ctx, indices[i], is);
    if (in < 0 || in + ndim - dims[0] > POLY_MAX_DIMS) return NULL;
    for (int d = 0; d < ndim - dims[0]; d++)
      is[in + d] = 1;
    PolyUOp *idx = poly_uop_reshape(ctx, indices[i], is, in + ndim - dims[0]);
    idx = idx ? poly_uop_expand(ctx, idx, pre, pn) : NULL;
    PolyUOp *m = idx ? one_hot_along_dim(ctx, idx, shape[dims[i]], dims[i] - ndim) : NULL;
    mask = mask ? poly_uop_alu2(ctx, POLY_OP_AND, mask, m) : m;
    if (!mask) return NULL;
    sum_axes[i] = dims[i] + bn;
  }
  int xn = 0;
  for (int d = 0; d < dims[0]; d++)
    xr[xn++] = shape[d];
  for (int d = 0; d < bn; d++)
    xr[xn++] = 1;
  for (int d = dims[0]; d < ndim; d++)
    xr[xn++] = shape[d];
  PolyUOp *reshaped = poly_uop_reshape(ctx, x, xr, xn);
  PolyUOp *selected =
      reshaped ? poly_uop_where(ctx, mask, reshaped, broadcast_shape_const(ctx, 0)) : NULL;
  PolyUOp *out = selected ? poly_uop_reduce_axis(ctx, POLY_OP_ADD, selected, sum_axes, nt) : NULL;
  if (!out) return NULL;
  bool permuted = dims[0] != 0 && nt != 1 && !consecutive;
  if (permuted) {
    PolyUOp **objects[] = {&mask, &out};
    for (int o = 0; o < 2; o++) {
      int n = poly_uop_ndim(ctx, *objects[o]), an = 0;
      int64_t axes[POLY_MAX_DIMS];
      for (int d = dims[0]; d < dims[0] + bn; d++)
        axes[an++] = d;
      for (int d = 0; d < dims[0]; d++)
        axes[an++] = d;
      for (int d = dims[0] + bn; d < n; d++)
        axes[an++] = d;
      *objects[o] = poly_uop_permute(ctx, *objects[o], axes, n);
      if (!*objects[o]) return NULL;
    }
  }
  if (!value) return out;
  PolyUOp *pair[] = {out, value}, *vd[POLY_MAX_DIMS];
  int vn = poly_uop_broadcast_shape(ctx, pair, 2, vd, POLY_MAX_DIMS);
  PolyUOp *vb = vn >= 0 ? broadcast_to_exact(ctx, value, vd, vn) : NULL;
  for (int i = 0; vb && i < nt; i++)
    vb = poly_unsqueeze_axis(ctx, vb, (int)sum_axes[i]);
  int start = permuted ? 0 : dims[0];
  int64_t axes[POLY_MAX_DIMS];
  for (int i = 0; i < bn; i++)
    axes[i] = start + i;
  return vb ? masked_merge(ctx, x, vb, mask, axes, bn) : NULL;
}

static PolyUOp *index_view(
    PolyCtx *ctx,
    PolyUOp *x,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    int n
) {
  PolyUOp *ss[POLY_MAX_DIMS], *sz[POLY_MAX_DIMS], *final[POLY_MAX_DIMS];
  int64_t flip[POLY_MAX_DIMS], stride[POLY_MAX_DIMS];
  int ndim = poly_uop_ndim(ctx, x), m = 0, nf = 0;
  bool strided = false;
  for (int i = 0; i < n; i++) {
    if (kinds[i] == POLY_INDEX_NONE) continue;
    if (m >= ndim || !starts[i] || !sizes[i] || steps[i] == 0 || steps[i] == INT64_MIN) return NULL;
    if (!poly_ctx_owns_ptr(ctx, starts[i]) || !poly_ctx_owns_ptr(ctx, sizes[i])) return NULL;
    ss[m] = starts[i];
    sz[m] = sizes[i];
    stride[m] = steps[i] < 0 ? -steps[i] : steps[i];
    strided |= stride[m] != 1;
    if (steps[i] < 0) flip[nf++] = m;
    m++;
  }
  if (m != ndim) return NULL;
  PolyUOp *out = poly_uop_shrink_symbolic(ctx, x, ss, sz, ndim);
  out = out ? poly_uop_flip(ctx, out, flip, nf) : NULL;
  if (!out) return NULL;
  if (strided) {
    int64_t shape[POLY_MAX_DIMS], pad[POLY_MAX_DIMS][2], split[POLY_MAX_DIMS];
    if (ndim * 2 > POLY_MAX_DIMS || tensor_static_shape(ctx, out, shape) != ndim) return NULL;
    for (int d = 0; d < ndim; d++) {
      int64_t rem = shape[d] % stride[d], extra = rem ? stride[d] - rem : 0;
      if (shape[d] > INT64_MAX - extra) return NULL;
      pad[d][0] = 0;
      pad[d][1] = extra;
      shape[d] += extra;
      split[2 * d] = shape[d] / stride[d];
      split[2 * d + 1] = stride[d];
    }
    out = poly_uop_pad(ctx, out, pad, ndim);
    out = out ? poly_uop_reshape(ctx, out, split, ndim * 2) : NULL;
    int64_t pairs[POLY_MAX_DIMS][2];
    for (int d = 0; d < ndim * 2; d++) {
      pairs[d][0] = 0;
      pairs[d][1] = d % 2 ? 1 : split[d];
    }
    out = out ? poly_uop_shrink(ctx, out, pairs, ndim * 2) : NULL;
    for (int d = 0; d < ndim; d++)
      shape[d] = split[2 * d];
    out = out ? poly_uop_reshape(ctx, out, shape, ndim) : NULL;
    if (!out) return NULL;
  }
  int d = 0, fn = 0;
  for (int i = 0; i < n; i++) {
    if (kinds[i] == POLY_INDEX_NONE)
      final[fn++] = broadcast_shape_const(ctx, 1);
    else {
      if (kinds[i] != POLY_INDEX_INT) final[fn++] = poly_uop_shape_dim(ctx, out, d);
      d++;
    }
  }
  return poly_uop_reshape_symbolic(ctx, out, final, fn);
}

static PolyUOp *getitem_root(
    PolyCtx *ctx,
    PolyUOp *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyUOp **indices,
    int n,
    PolyUOp *value
) {
  PolyUOp *x = index_view(ctx, self, kinds, starts, sizes, steps, n);
  if (!x) return NULL;
  PolyUOp *tensors[POLY_MAX_DIMS];
  int dims[POLY_MAX_DIMS], nt = 0, d = 0;
  for (int i = 0; i < n; i++) {
    if (kinds[i] >= POLY_INDEX_TENSOR) {
      PolyUOp *t = indices[i];
      int64_t size;
      if (!t || !poly_dtype_is_int(t->dtype) ||
          poly_uop_const_i64(poly_uop_shape_dim(ctx, x, d), &size) != 0)
        return NULL;
      dims[nt] = d;
      tensors[nt++] = kinds[i] == POLY_INDEX_TENSOR ? index_normalize_tensor(ctx, t, size) : t;
    }
    if (kinds[i] != POLY_INDEX_INT) d++;
  }
  if (nt) {
    x = index_advanced(ctx, x, dims, tensors, nt, value);
    if (!value || !x) return x;
  } else if (!value)
    return x;
  else {
    PolyUOp *shape[POLY_MAX_DIMS];
    int nd = poly_uop_ndim(ctx, x);
    for (int i = 0; i < nd; i++)
      shape[i] = poly_uop_shape_dim(ctx, x, i);
    x = broadcast_to_exact(ctx, value, shape, nd);
    if (!x) return NULL;
  }

  /* Undo view operations on the assigned value and construct the same
   * per-dimension mask as _getitem's basic write path. No CPU index readback. */
  int64_t self_shape[POLY_MAX_DIMS], reshape[POLY_MAX_DIMS], begin[POLY_MAX_DIMS],
      extent[POLY_MAX_DIMS];
  int64_t stride[POLY_MAX_DIMS], flip[POLY_MAX_DIMS], padding[POLY_MAX_DIMS][2];
  int ndim = tensor_static_shape(ctx, self, self_shape), m = 0, nf = 0;
  if (ndim < 0) return NULL;
  for (int i = 0; i < n; i++) {
    if (kinds[i] == POLY_INDEX_NONE) continue;
    if (m >= ndim) return NULL;
    if (poly_uop_const_i64(starts[i], &begin[m]) != 0 ||
        poly_uop_const_i64(sizes[i], &extent[m]) != 0)
      return NULL;
    stride[m] = steps[i] < 0 ? -steps[i] : steps[i];
    reshape[m] =
        kinds[i] == POLY_INDEX_INT ? 1 : extent[m] / stride[m] + (extent[m] % stride[m] != 0);
    if (steps[i] < 0) flip[nf++] = m;
    padding[m][0] = begin[m];
    padding[m][1] = self_shape[m] - begin[m] - extent[m];
    m++;
  }
  if (m != ndim) return NULL;
  PolyUOp *vb = poly_uop_reshape(ctx, x, reshape, ndim), *mask = NULL;
  for (int i = 0; vb && i < ndim; i++) {
    int64_t shape[POLY_MAX_DIMS];
    if (tensor_static_shape(ctx, vb, shape) != ndim) return NULL;
    if (stride[i] != 1) {
      if (ndim + 1 > POLY_MAX_DIMS || shape[i] > INT64_MAX / stride[i]) return NULL;
      vb = poly_unsqueeze_axis(ctx, vb, i + 1);
      int64_t pad[POLY_MAX_DIMS][2] = {{0}};
      pad[i + 1][1] = stride[i] - 1;
      vb = vb ? poly_uop_pad(ctx, vb, pad, ndim + 1) : NULL;
      shape[i] *= stride[i];
      vb = vb ? poly_uop_reshape(ctx, vb, shape, ndim) : NULL;
      int64_t shrink[POLY_MAX_DIMS][2];
      for (int j = 0; j < ndim; j++) {
        shrink[j][0] = 0;
        shrink[j][1] = j == i ? extent[i] : shape[j];
      }
      vb = vb ? poly_uop_shrink(ctx, vb, shrink, ndim) : NULL;
    }
    PolyUOp *idx = arange_default_int(ctx, 0, self_shape[i], 1);
    for (int j = 0; j < ndim; j++)
      shape[j] = j == i ? self_shape[i] : 1;
    idx = idx ? poly_uop_reshape(ctx, idx, shape, ndim) : NULL;
    PolyUOp *s = broadcast_shape_const(ctx, begin[i]),
            *e = broadcast_shape_const(ctx, begin[i] + extent[i]);
    PolyUOp *st = broadcast_shape_const(ctx, stride[i]);
    /* Determine reversal in source-dimension space, not including None axes. */
    bool reverse = false;
    for (int f = 0; f < nf; f++)
      reverse |= flip[f] == i;
    PolyUOp *offset =
        reverse ? poly_uop_sub(ctx, broadcast_shape_const(ctx, begin[i] + extent[i] - 1), idx)
                : poly_uop_sub(ctx, idx, s);
    /* ElementwiseMixin.mod emits FLOORMOD directly for integer operands. */
    PolyUOp *mod = poly_uop_binop(ctx, POLY_OP_FLOORMOD, offset, st);
    PolyUOp *part = poly_uop_alu2(
        ctx, POLY_OP_AND,
        poly_uop_alu2(
            ctx, POLY_OP_AND, poly_uop_ge(ctx, idx, s), poly_uop_alu2(ctx, POLY_OP_CMPLT, idx, e)
        ),
        poly_uop_eq(ctx, mod, broadcast_shape_const(ctx, 0))
    );
    mask = mask ? poly_uop_alu2(ctx, POLY_OP_AND, mask, part) : part;
    if (!mask) return NULL;
  }
  vb = vb ? poly_uop_flip(ctx, vb, flip, nf) : NULL;
  vb = vb ? poly_uop_pad(ctx, vb, padding, ndim) : NULL;
  if (!mask) mask = poly_uop0(ctx, POLY_OP_CONST, POLY_BOOL, poly_arg_bool(true));
  return vb ? poly_uop_where(ctx, mask, vb, self) : NULL;
}

static PolyTensor *tensor_getitem_impl(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n,
    PolyTensor *value
) {
  if (!ctx || !self || n < 0 || n > POLY_MAX_DIMS ||
      (n && (!kinds || !starts || !sizes || !steps || !indices)))
    return NULL;
  PolyTensor *inputs[POLY_MAX_DIMS + 2] = {self};
  PolyUOp *pidx[POLY_MAX_DIMS] = {0}, *lidx[POLY_MAX_DIMS] = {0};
  int ni = 1;
  if (value) inputs[ni++] = value;
  for (int i = 0; i < n; i++) {
    if (kinds[i] < POLY_INDEX_NONE || kinds[i] > POLY_INDEX_NORMALIZED) return NULL;
    if (kinds[i] >= POLY_INDEX_TENSOR) {
      if (!indices[i]) return NULL;
      inputs[ni++] = indices[i];
      pidx[i] = indices[i]->uop_physical;
      lidx[i] = indices[i]->uop_logical;
    }
  }
  int logical = poly_tensor_result_builds_logical(ctx, inputs, ni);
  if (logical < 0) return NULL;
  PolyUOp *p = getitem_root(
      ctx, self->uop_physical, kinds, starts, sizes, steps, pidx, n,
      value ? value->uop_physical : NULL
  );
  PolyUOp *l = logical ? getitem_root(
                             ctx, self->uop_logical, kinds, starts, sizes, steps, lidx, n,
                             value ? value->uop_logical : NULL
                         )
                       : NULL;
  if (!value && p && p == self->uop_physical && l == self->uop_logical)
    return poly_tensor_retain(self);
  return tensor_composite_result(ctx, l, p, inputs, ni);
}

PolyTensor *poly_tensor_getitem(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n
) {
  return tensor_getitem_impl(ctx, self, kinds, starts, sizes, steps, indices, n, NULL);
}

PolyTensor *poly_tensor_indexed_update(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n,
    PolyTensor *value
) {
  if (!tensor_roots_owned_by_ctx(ctx, self) || !tensor_roots_owned_by_ctx(ctx, value) ||
      !poly_dtype_eq(self->uop_physical->dtype, value->uop_physical->dtype))
    return NULL;
  return tensor_getitem_impl(ctx, self, kinds, starts, sizes, steps, indices, n, value);
}

/* Tensor.__setitem__ admission is a live-owner property, not a renderer fix. */
static int tensor_setitem(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n,
    PolyTensor *value
) {
  if (!tensor_roots_owned_by_ctx(ctx, self) || !tensor_roots_owned_by_ctx(ctx, value)) return -1;
  PolyUOp *u = self->uop_physical, *v = value->uop_physical;
  if (poly_dtype_is_weak(u->dtype)) return -4;
  if (!poly_dtype_eq(u->dtype, v->dtype)) return -3;
  PolyUOp *base = poly_uop_base(u);
  bool base_realized = base && base->op == POLY_OP_BUFFER && poly_buffer_is_allocated(ctx, base);
  if (poly_uop_op_in_backward_slice_with_self(ctx, u, POLY_OP_BUFFER)) {
    PolyUOp *shared = base_realized ? base : NULL;
    for (int i = 0; i < ctx->n_tensors; i++) {
      PolyTensor *t = ctx->tensors[i];
      if (!t || t == self || !t->uop_physical || t->uop_physical == v) continue;
      if (poly_uop_base(t->uop_physical) != shared && poly_uop_reachable(ctx, t->uop_physical, u) &&
          !poly_uop_reachable(ctx, v, t->uop_physical))
        return -2;
    }
  }
  if (n < 0 || n > POLY_MAX_DIMS || (n && !kinds)) return -1;
  PolyUOp *index_roots[POLY_MAX_DIMS], *index_shape[POLY_MAX_DIMS];
  int nt = 0;
  bool advanced = false;
  for (int i = 0; i < n; i++) {
    if (kinds[i] < POLY_INDEX_TENSOR) continue;
    if (!indices || !tensor_roots_owned_by_ctx(ctx, indices[i])) return -1;
    index_roots[nt++] = indices[i]->uop_physical;
    advanced = true;
  }
  /* _getitem distinguishes incompatible index shapes from RHS broadcast errors. */
  if (nt && poly_uop_broadcast_shape(ctx, index_roots, nt, index_shape, POLY_MAX_DIMS) < 0)
    return -6;
  PolyUOp *storage_base = base;
  while (storage_base && storage_base->op == POLY_OP_AFTER && storage_base->n_src)
    storage_base = poly_uop_base(storage_base->src[0]);
  bool realized = self->device == POLY_DEVICE_DISK || (base && base->op == POLY_OP_BUFFER) ||
                  (storage_base && storage_base->op == POLY_OP_BUFFER &&
                   poly_buffer_is_allocated(ctx, storage_base));
  bool replace = (!base_realized && poly_dtype_is_float(u->dtype)) || !(advanced || realized);
  if (self->device == POLY_DEVICE_DISK && advanced) return -5;
  PolyTensor *computed = NULL;
  if (replace && v->op == POLY_OP_AFTER && v->n_src >= 2 && v->src[1]->op == POLY_OP_STORE &&
      v->src[1]->n_src == 2) {
    /* Tensor.__setitem__ unwraps the pending +=/-= write before functional
     * replacement. Embedding its STORE would assign through the old slice
     * again and disconnect the computed value's gradient. */
    PolyUOp *logical = value->uop_logical;
    if (logical) {
      if (logical->op != POLY_OP_AFTER || logical->n_src < 2 ||
          logical->src[1]->op != POLY_OP_STORE || logical->src[1]->n_src != 2)
        return -1;
      logical = logical->src[1]->src[1];
    }
    computed = poly_tensor_create_result(
        ctx, &value, 1, logical, v->src[1]->src[1], POLY_TENSOR_VALUE, value->device
    );
    if (!computed) return -1;
    value = computed;
  }
  PolyTensor *out = tensor_getitem_impl(
      ctx, self, kinds, starts, sizes, steps, indices, n, (replace || advanced) ? value : NULL
  );
  if (computed) poly_tensor_release(computed);
  if (!out) return -1;
  int result = -1;
  if (replace)
    result = poly_tensor_replace_roots(
        ctx, self, out->uop_logical, out->uop_physical, self->role, self->device
    );
  else if (advanced)
    result = poly_tensor_assign(ctx, self, out) ? 0 : -1;
  else
    result = poly_tensor_assign(ctx, out, value) ? 0 : -1;
  poly_tensor_release(out);
  return result;
}

int poly_tensor_setitem(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n,
    PolyTensor *value
) {
  if (!tensor_roots_owned_by_ctx(ctx, self) || !tensor_roots_owned_by_ctx(ctx, value)) return -1;
  if (poly_dtype_is_weak(self->uop_physical->dtype)) return -4;
  if (!poly_dtype_is_weak(value->uop_physical->dtype))
    return tensor_setitem(ctx, self, kinds, starts, sizes, steps, indices, n, value);
  /* Tensor.__setitem__ casts weak RHS through least_upper_dtype, never by
   * truncating an incompatible weak float to integer destination storage. */
  PolyDType dtype;
  if (!poly_dtype_least_upper(self->uop_physical->dtype, value->uop_physical->dtype, &dtype) ||
      !poly_dtype_eq(dtype, self->uop_physical->dtype))
    return -3;
  PolyTensor *cast = poly_tensor_cast(ctx, value, dtype);
  if (!cast) return -1;
  int rc = tensor_setitem(ctx, self, kinds, starts, sizes, steps, indices, n, cast);
  poly_tensor_release(cast);
  return rc;
}

PolyUOp *poly_uop_index_select(PolyCtx *ctx, PolyUOp *x, int dim, PolyUOp *index) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim <= 0 || !index || !poly_dtype_is_int(index->dtype)) return NULL;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) return NULL;
  index = index_normalize_tensor(ctx, index, shape[dim]);
  return index ? index_advanced(ctx, x, &dim, &index, 1, NULL) : NULL;
}

PolyTensor *poly_tensor_index_select(PolyCtx *ctx, PolyTensor *x, int dim, PolyTensor *index) {
  PolyTensor *inputs[] = {x, index};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p = poly_uop_index_select(ctx, x->uop_physical, dim, index->uop_physical);
  PolyUOp *l = logical ? poly_uop_index_select(ctx, x->uop_logical, dim, index->uop_logical) : NULL;
  return tensor_composite_result(ctx, l, p, inputs, 2);
}

/* Pad with arbitrary value / circular / reflect / replicate */

/* Current Tensor.cat -- mixin/op.py:734-753. */
PolyUOp *poly_uop_cat(PolyCtx *ctx, PolyUOp **tensors, int n_tensors, int dim) {
  if (!ctx || !tensors || n_tensors <= 0) return NULL;

  PolyUOp *sh0[POLY_MAX_DIMS];
  int ndim = poly_uop_ndim(ctx, tensors[0]);
  if (ndim < 0) return NULL;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) return NULL;

  /* All tensors must match shape except along dim */
  for (int j = 0; j < ndim; j++)
    if (!(sh0[j] = poly_uop_shape_dim(ctx, tensors[0], j))) return NULL;
  PolyUOp **cum = malloc(((size_t)n_tensors + 1) * sizeof(*cum));
  if (!cum) return NULL;
  cum[0] = poly_uop_const_int(ctx, 0);
  bool equal_width = true;
  for (int i = 0; i < n_tensors; i++) {
    int ni = poly_uop_ndim(ctx, tensors[i]);
    if (ni != ndim) {
      fprintf(stderr, "poly_uop_cat: ndim mismatch at tensor %d: %d vs %d\n", i, ni, ndim);
      free(cum);
      return NULL;
    }
    PolyUOp *width = NULL;
    for (int j = 0; j < ndim; j++) {
      PolyUOp *size = poly_uop_shape_dim(ctx, tensors[i], j);
      int64_t a, b;
      bool equal = size == sh0[j] || (poly_uop_const_i64(size, &a) == 0 &&
                                      poly_uop_const_i64(sh0[j], &b) == 0 && a == b);
      if (j == dim) {
        width = size;
        equal_width &= equal;
      } else if (!equal) {
        fprintf(stderr, "poly_uop_cat: shape mismatch at tensor %d dim %d\n", i, j);
        free(cum);
        return NULL;
      }
    }
    if (!width) {
      free(cum);
      return NULL;
    }
    cum[i + 1] = poly_graph_rewrite(ctx, poly_uop_add(ctx, cum[i], width), poly_symbolic());
  }
  PolyUOp *total = cum[n_tensors];

  /* Current cat uses stack(..., dim).flatten(dim, dim+1) when every source
   * has the same concatenated-axis extent. Sort's bitonic half merges all
   * cross this general branch (mixin/op.py:750). */
  if (equal_width) {
    PolyUOp *stacked = poly_uop_stack_axis(ctx, tensors, n_tensors, dim);
    free(cum);
    if (!stacked) return NULL;
    sh0[dim] = total;
    return poly_uop_reshape_symbolic(ctx, stacked, sh0, ndim);
  }

  /* Select ADD/OR only after promotion: bool + float must not choose OR. */
  PolyDType common = tensors[0]->dtype;
  for (int i = 1; i < n_tensors; i++) {
    if (!poly_dtype_least_upper(common, tensors[i]->dtype, &common)) {
      free(cum);
      return NULL;
    }
  }
  PolyUOp *acc = NULL;
  for (int i = 0; i < n_tensors; i++) {
    PolyUOp *offsets[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
    for (int j = 0; j < ndim; j++) {
      offsets[j] = j == dim ? cum[i] : cum[0];
      sizes[j] = j == dim ? total : sh0[j];
    }
    PolyUOp *padded =
        poly_uop_pad_symbolic(ctx, poly_uop_cast(ctx, tensors[i], common), offsets, sizes, ndim);
    if (!padded) {
      free(cum);
      return NULL;
    }
    acc = (i == 0) ? padded : poly_uop_alu2(ctx, POLY_OP_ADD, acc, padded);
    if (!acc) {
      free(cum);
      return NULL;
    }
  }
  free(cum);
  return acc;
}

static bool pad_value_is_zero(PolyArg value) {
  return (value.kind == POLY_ARG_BOOL && !value.b) ||
         (value.kind == POLY_ARG_INT && value.i == 0) ||
         (value.kind == POLY_ARG_BIGINT && value.bigint.n_limbs == 0) ||
         (value.kind == POLY_ARG_FLOAT && value.f == 0.0);
}

/* Current Tensor._pad_constant -- mixin/op.py:282-290. */
static PolyUOp *pad_value_arg(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t (*pads)[2],
    int ndim,
    PolyArg value
) {
  if (!ctx || !x || ndim < 0 || (ndim > 0 && !pads)) return NULL;
  /* MovementMixin.pad returns a scalar unchanged for an empty movement
   * argument. _pad_constant returns that base directly only for zero fill
   * (mixin/movement.py:187-191, mixin/op.py:282-289). */
  if (ndim == 0 && pad_value_is_zero(value)) return x;

  int64_t sh[POLY_MAX_DIMS];
  int xnd = uop_shape(ctx, x, sh);
  if (xnd != ndim) {
    fprintf(stderr, "poly_uop_pad_value: ndim mismatch %d vs %d\n", xnd, ndim);
    return NULL;
  }

  /* has_neg = not all(p >= 0) */
  bool has_neg = false;
  for (int i = 0; i < ndim; i++)
    if (pads[i][0] < 0 || pads[i][1] < 0) {
      has_neg = true;
      break;
    }

  PolyUOp *X = x;
  int64_t nn_pads[POLY_MAX_DIMS][2];
  if (has_neg) {
    /* Shrink first for the negative parts:
     * shrink_pair = (-min(pB,0), min(pA + s, s)) */
    int64_t shr[POLY_MAX_DIMS][2];
    for (int i = 0; i < ndim; i++) {
      int64_t pB = pads[i][0], pA = pads[i][1], s = sh[i];
      shr[i][0] = -(pB < 0 ? pB : 0); /* -min(pB, 0) */
      int64_t end = pA + s;
      shr[i][1] = end < s ? end : s; /*  min(pA + s, s) */
    }
    X = poly_uop_shrink(ctx, X, shr, ndim);
    /* Then pad with only the non-negative parts */
    for (int i = 0; i < ndim; i++) {
      nn_pads[i][0] = pads[i][0] > 0 ? pads[i][0] : 0;
      nn_pads[i][1] = pads[i][1] > 0 ? pads[i][1] : 0;
    }
  } else {
    for (int i = 0; i < ndim; i++) {
      nn_pads[i][0] = pads[i][0];
      nn_pads[i][1] = pads[i][1];
    }
  }

  /* Fast path: zero pad */
  PolyUOp *padded_X = poly_uop_pad(ctx, X, nn_pads, ndim);
  if (pad_value_is_zero(value)) return padded_X;

  /* Exact current source:
   *   MovementMixin.pad(X.const_like(True, dtypes.bool), pads).where(base, value)
   * Preserve the caller's scalar kind as bool/weakint/weakfloat; ordinary
   * elementwise promotion then owns casts and the result dtype. */
  PolyUOp *mask = poly_uop_const_like_dtype(ctx, X, poly_arg_bool(true), POLY_BOOL);
  PolyUOp *padded_mask = mask ? poly_uop_pad(ctx, mask, nn_pads, ndim) : NULL;
  PolyDType value_dtype;
  if (value.kind == POLY_ARG_BOOL)
    value_dtype = POLY_BOOL;
  else if (value.kind == POLY_ARG_INT || value.kind == POLY_ARG_BIGINT)
    value_dtype = POLY_WEAKINT;
  else if (value.kind == POLY_ARG_FLOAT)
    value_dtype = POLY_WEAKFLOAT;
  else
    return NULL;
  PolyUOp *value_c = poly_uop0(ctx, POLY_OP_CONST, value_dtype, value);
  return padded_mask && padded_X && value_c ? poly_uop_where(ctx, padded_mask, padded_X, value_c)
                                            : NULL;
}

PolyUOp *poly_uop_pad_value(PolyCtx *ctx, PolyUOp *x, int64_t (*pads)[2], int ndim, double value) {
  return pad_value_arg(ctx, x, pads, ndim, poly_arg_float(value));
}

/* Pinned OpMixin._pad_circular (mixin/op.py): crop negative padding before
 * validating and wrapping the remaining positive padding. */
PolyUOp *poly_uop_pad_circular(PolyCtx *ctx, PolyUOp *x, int64_t (*pads)[2], int ndim) {
  if (!ctx || !x || !pads || ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;

  int64_t sh[POLY_MAX_DIMS];
  int xnd = uop_shape(ctx, x, sh);
  if (xnd != ndim) {
    fprintf(stderr, "poly_uop_pad_circular: ndim mismatch %d vs %d\n", xnd, ndim);
    return NULL;
  }

  int64_t crop[POLY_MAX_DIMS][2], positive[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    if (pads[i][0] == INT64_MIN) return NULL;
    crop[i][0] = pads[i][0] < 0 ? -pads[i][0] : 0;
    crop[i][1] = pads[i][1] < 0 ? sh[i] + pads[i][1] : sh[i];
    positive[i][0] = pads[i][0] > 0 ? pads[i][0] : 0;
    positive[i][1] = pads[i][1] > 0 ? pads[i][1] : 0;
  }
  x = poly_uop_shrink(ctx, x, crop, ndim);
  if (!x || uop_shape(ctx, x, sh) != ndim) return NULL;
  pads = positive;
  for (int i = 0; i < ndim; i++) {
    if (pads[i][0] > sh[i] || pads[i][1] > sh[i]) {
      fprintf(
          stderr, "poly_uop_pad_circular: pad %lld/%lld exceeds dim %lld (would wrap >1x)\n",
          (long long)pads[i][0], (long long)pads[i][1], (long long)sh[i]
      );
      return NULL;
    }
  }

  /* repeats = [1 + (pB!=0) + (pA!=0) for ...] */
  int64_t reps[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    reps[i] = 1 + (pads[i][0] != 0 ? 1 : 0) + (pads[i][1] != 0 ? 1 : 0);
  PolyUOp *X = poly_uop_repeat(ctx, x, reps, ndim);
  if (!X) return NULL;

  /* Compute the new (post-repeat) shape so we can shrink correctly */
  int64_t xsh[POLY_MAX_DIMS];
  if (uop_shape(ctx, X, xsh) != ndim) return NULL;

  int64_t shr[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    int64_t pB = pads[i][0], pA = pads[i][1];
    int64_t osh = sh[i], xs = xsh[i];
    shr[i][0] = (pB == 0) ? 0 : (osh - pB);
    shr[i][1] = (pA == 0) ? xs : (xs - osh + pA);
  }
  return poly_uop_shrink(ctx, X, shr, ndim);
}

/* Common impl for reflect/replicate. mode_reflect=true means "reflect"
 * (skip the boundary element), false means "replicate" (repeat the boundary).
 * tensor.py:1081. */
static PolyUOp *poly_pad_reflect_replicate(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t (*pads)[2],
    int ndim,
    bool mode_reflect
) {
  if (!ctx || !x || !pads || ndim <= 0) return NULL;
  int64_t sh[POLY_MAX_DIMS];
  int xnd = uop_shape(ctx, x, sh);
  if (xnd != ndim) {
    fprintf(
        stderr, "poly_pad_%s: ndim mismatch %d vs %d\n", mode_reflect ? "reflect" : "replicate",
        xnd, ndim
    );
    return NULL;
  }

  /* tinygrad: pads = ((max(pB,0), max(pA,0)) for (pB,pA) in pX) -- positive only first */
  int64_t pos_pads[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    pos_pads[i][0] = pads[i][0] > 0 ? pads[i][0] : 0;
    pos_pads[i][1] = pads[i][1] > 0 ? pads[i][1] : 0;
  }

  PolyUOp *X = x;
  for (int d = 0; d < ndim; d++) {
    int64_t pB = pos_pads[d][0], pA = pos_pads[d][1];
    if (pB == 0 && pA == 0) continue;

    int64_t cur_sh[POLY_MAX_DIMS];
    int cur_nd = uop_shape(ctx, X, cur_sh);
    if (cur_nd != ndim) return NULL;
    int64_t s = cur_sh[d];

    if (mode_reflect && (pB >= s || pA >= s)) {
      fprintf(
          stderr, "poly_uop_pad_reflect: pad (%lld,%lld) >= dim size %lld at dim %d\n",
          (long long)pB, (long long)pA, (long long)s, d
      );
      return NULL;
    }

    PolyUOp *xB = NULL, *xA = NULL;
    if (mode_reflect) {
      /* slcB = slice(pB, 0, -1) -> indices [pB, pB-1, ..., 1]
       * That's elements at index 1..pB+1, then flipped. */
      if (pB > 0) {
        int64_t shr[POLY_MAX_DIMS][2];
        for (int j = 0; j < ndim; j++) {
          shr[j][0] = 0;
          shr[j][1] = cur_sh[j];
        }
        shr[d][0] = 1;
        shr[d][1] = pB + 1;
        PolyUOp *sl = poly_uop_shrink(ctx, X, shr, ndim);
        int64_t flip_axes[1] = {d};
        xB = poly_uop_flip(ctx, sl, flip_axes, 1);
      }
      /* slcA = slice(s-2, s-2-pA, -1) -> indices [s-2, s-3, ..., s-1-pA]
       * That's elements at index s-1-pA..s-1 (exclusive s-1), then flipped. */
      if (pA > 0) {
        int64_t shr[POLY_MAX_DIMS][2];
        for (int j = 0; j < ndim; j++) {
          shr[j][0] = 0;
          shr[j][1] = cur_sh[j];
        }
        shr[d][0] = s - 1 - pA;
        shr[d][1] = s - 1;
        PolyUOp *sl = poly_uop_shrink(ctx, X, shr, ndim);
        int64_t flip_axes[1] = {d};
        xA = poly_uop_flip(ctx, sl, flip_axes, 1);
      }
    } else {
      /* replicate: shrink to (0,1) and expand to (pB,) on dim d */
      if (pB > 0) {
        int64_t shr[POLY_MAX_DIMS][2];
        for (int j = 0; j < ndim; j++) {
          shr[j][0] = 0;
          shr[j][1] = cur_sh[j];
        }
        shr[d][0] = 0;
        shr[d][1] = 1;
        int64_t exp_sh[POLY_MAX_DIMS];
        for (int j = 0; j < ndim; j++)
          exp_sh[j] = cur_sh[j];
        exp_sh[d] = pB;
        xB = poly_uop_expand(ctx, poly_uop_shrink(ctx, X, shr, ndim), exp_sh, ndim);
      }
      if (pA > 0) {
        int64_t shr[POLY_MAX_DIMS][2];
        for (int j = 0; j < ndim; j++) {
          shr[j][0] = 0;
          shr[j][1] = cur_sh[j];
        }
        shr[d][0] = s - 1;
        shr[d][1] = s;
        int64_t exp_sh[POLY_MAX_DIMS];
        for (int j = 0; j < ndim; j++)
          exp_sh[j] = cur_sh[j];
        exp_sh[d] = pA;
        xA = poly_uop_expand(ctx, poly_uop_shrink(ctx, X, shr, ndim), exp_sh, ndim);
      }
    }

    /* cat([xB, X, xA] for those that exist) */
    PolyUOp *parts[3];
    int n_parts = 0;
    if (xB) parts[n_parts++] = xB;
    parts[n_parts++] = X;
    if (xA) parts[n_parts++] = xA;
    X = poly_uop_cat(ctx, parts, n_parts, d);
    if (!X) return NULL;
  }

  /* shrink after for negative pads (reflect/replicate must see full data first):
   * shrink = ((-min(pB,0), min(pA+s, s)) for ((pB,pA), s) in zip(pX, X.shape)) */
  bool has_neg = false;
  for (int i = 0; i < ndim; i++)
    if (pads[i][0] < 0 || pads[i][1] < 0) {
      has_neg = true;
      break;
    }
  if (has_neg) {
    int64_t cur_sh[POLY_MAX_DIMS];
    if (uop_shape(ctx, X, cur_sh) != ndim) return NULL;
    int64_t shr[POLY_MAX_DIMS][2];
    for (int i = 0; i < ndim; i++) {
      int64_t pB = pads[i][0], pA = pads[i][1], s = cur_sh[i];
      shr[i][0] = -(pB < 0 ? pB : 0);
      int64_t end = pA + s;
      shr[i][1] = end < s ? end : s;
    }
    X = poly_uop_shrink(ctx, X, shr, ndim);
  }
  return X;
}

PolyUOp *poly_uop_pad_reflect(PolyCtx *ctx, PolyUOp *x, int64_t (*pads)[2], int ndim) {
  return poly_pad_reflect_replicate(ctx, x, pads, ndim, true);
}

PolyUOp *poly_uop_pad_replicate(PolyCtx *ctx, PolyUOp *x, int64_t (*pads)[2], int ndim) {
  return poly_pad_reflect_replicate(ctx, x, pads, ndim, false);
}

/* MovementMixin.transpose(axis, -1), shared by the scan constructions. */
static PolyUOp *scan_transpose(PolyCtx *ctx, PolyUOp *x, int axis) {
  int ndim = poly_uop_ndim(ctx, x);
  if (axis < 0) axis += ndim;
  if (axis < 0 || axis >= ndim) return NULL;
  if (axis == ndim - 1) return x;
  int64_t perm[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    perm[i] = i;
  perm[axis] = ndim - 1;
  perm[ndim - 1] = axis;
  return poly_uop_permute(ctx, x, perm, ndim);
}

/* OpMixin._cumalu (mixin/op.py:755-759). The reduction must go through
 * sum/max/prod, including sum accumulation and cast-back, not raw _rop. */
PolyUOp *poly_uop_cumalu(PolyCtx *ctx, PolyUOp *x, int axis, PolyOps op) {
  if (!ctx || !x || (op != POLY_OP_ADD && op != POLY_OP_MAX && op != POLY_OP_MUL)) return NULL;
  int64_t sh[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, sh);
  if (axis < 0) axis += ndim;
  if (ndim <= 0 || axis < 0 || axis >= ndim || sh[axis] <= 0) return NULL;
  PolyUOp *identity = poly_uop_identity_element(ctx, op, x->dtype);
  if (!identity) return NULL;
  int64_t pads[POLY_MAX_DIMS][2] = {{0}};
  pads[ndim - 1][0] = sh[axis] - 1;
  PolyUOp *r = scan_transpose(ctx, x, axis);
  r = r ? pad_value_arg(ctx, r, pads, ndim, identity->arg) : NULL;
  r = r ? poly_uop_pool(ctx, r, &sh[axis], 1, NULL, NULL) : NULL;
  r = r ? reduce_last(ctx, op, r) : NULL;
  return r ? scan_transpose(ctx, r, axis) : NULL;
}

/* OpMixin._split_cumalu (mixin/op.py:761-771). Preserve its two-stage
 * 256-lane construction: long scans must not become a quadratic window. */
PolyUOp *poly_uop_split_cumalu(PolyCtx *ctx, PolyUOp *x, int axis, PolyOps op) {
  if (!ctx || !x || (op != POLY_OP_ADD && op != POLY_OP_MAX && op != POLY_OP_MUL)) return NULL;
  int64_t sh[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, sh);
  int rank = ndim > 0 ? ndim : 1;
  if (ndim < 0 || axis < -rank || axis >= rank) return NULL;
  if (axis < 0) axis += ndim;
  bool empty = ndim == 0;
  for (int i = 0; i < ndim; i++) {
    empty |= sh[i] == 0;
    /* The existing pool builder needs concrete window dimensions. Never
     * substitute allocation maxima for a live symbolic shape. */
    int64_t dim;
    if (poly_uop_const_i64(poly_uop_shape_dim(ctx, x, i), &dim) != 0) return NULL;
  }
  if (empty) {
    PolyDType dtype;
    if (op != POLY_OP_ADD) return x;
    if (!poly_sum_acc_dtype(x->dtype, &dtype)) return NULL;
    if (poly_dtype_is_float(x->dtype)) dtype = x->dtype;
    return poly_uop_cast(ctx, x, dtype);
  }
  if (sh[axis] <= 512) return poly_uop_cumalu(ctx, x, axis, op);
  if (ndim == POLY_MAX_DIMS || sh[axis] > INT64_MAX - 255) return NULL;
  int64_t n = sh[axis], rounded = ((n + 255) / 256) * 256;
  PolyUOp *identity = poly_uop_identity_element(ctx, op, x->dtype);
  if (!identity) return NULL;
  int64_t pads[POLY_MAX_DIMS][2] = {{0}};
  pads[ndim - 1][0] = rounded - n;
  PolyUOp *chunks = scan_transpose(ctx, x, axis);
  chunks = chunks ? pad_value_arg(ctx, chunks, pads, ndim, identity->arg) : NULL;
  int64_t shape[POLY_MAX_DIMS];
  if (!chunks || uop_shape(ctx, chunks, shape) != ndim) return NULL;
  shape[ndim - 1] = rounded / 256;
  shape[ndim] = 256;
  chunks = poly_uop_reshape(ctx, chunks, shape, ndim + 1);
  chunks = chunks ? poly_uop_cumalu(ctx, chunks, -1, op) : NULL;
  int64_t slice[POLY_MAX_DIMS][2];
  for (int i = 0; i <= ndim; i++) {
    slice[i][0] = 0;
    slice[i][1] = shape[i];
  }
  slice[ndim][0] = 255;
  PolyUOp *base = chunks ? poly_uop_shrink(ctx, chunks, slice, ndim + 1) : NULL;
  base = base ? poly_uop_reshape(ctx, base, shape, ndim) : NULL;
  base = base ? poly_uop_cumalu(ctx, base, -1, op) : NULL;
  pads[ndim - 1][0] = 1;
  pads[ndim - 1][1] = -1;
  base = base ? pad_value_arg(ctx, base, pads, ndim, identity->arg) : NULL;
  shape[ndim] = 1;
  base = base ? poly_uop_reshape(ctx, base, shape, ndim + 1) : NULL;
  PolyUOp *result = base ? poly_uop_alu2(ctx, op, chunks, base) : NULL;
  shape[ndim - 1] = rounded;
  result = result ? poly_uop_reshape(ctx, result, shape, ndim) : NULL;
  for (int i = 0; i < ndim; i++) {
    slice[i][0] = 0;
    slice[i][1] = shape[i];
  }
  slice[ndim - 1][0] = rounded - n;
  result = result ? poly_uop_shrink(ctx, result, slice, ndim) : NULL;
  return result ? scan_transpose(ctx, result, axis) : NULL;
}

/* Creation */

/* Pinned tinygrad full(buffer=False) -- mixin/__init__.py:55-77:
 *   const(fill_value).reshape((1,)*ndim).expand(shape)
 *
 * Pure UOp graph -- no const-registry, host malloc, or artificial identity.
 * Storage uniqueness belongs to the later clone when buffer=True. */
PolyUOp *poly_uop_const_int_dtype(PolyCtx *ctx, int64_t value, PolyDType supplied_dtype) {
  PolyDType dt = supplied_dtype;
  if (poly_dtype_is_float(dt)) return poly_uop_const_exact_float(ctx, dt, (double)value);
  return (poly_dtype_is_int(dt) || poly_dtype_is_bool(dt))
             ? poly_uop_const_exact_int(ctx, dt, value)
             : NULL;
}

PolyUOp *poly_uop_const_uint_dtype(PolyCtx *ctx, uint64_t value, PolyDType supplied_dtype) {
  /* C ABI mechanics for a positive Python int/JS BigInt, not a signed
   * bit-pattern substitution: the interned CONST keeps its exact argument. */
  PolyDType dtype = supplied_dtype;
  uint32_t limbs[] = {(uint32_t)value, (uint32_t)(value >> 32)};
  PolyArg arg = value <= INT64_MAX ? poly_arg_int((int64_t)value) : poly_arg_bigint(1, limbs, 2);
  return poly_uop_const(ctx, arg, dtype);
}

PolyUOp *poly_uop_full_uint_dtype(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    uint64_t value,
    PolyDType supplied_dtype
) {
  return poly_full_from_scalar(
      ctx, shape, ndim, poly_uop_const_uint_dtype(ctx, value, supplied_dtype)
  );
}

PolyUOp *poly_uop_const_float_dtype(PolyCtx *ctx, double value, PolyDType supplied_dtype) {
  PolyDType dt = supplied_dtype;
  if (poly_dtype_is_float(dt)) return poly_uop_const_exact_float(ctx, dt, value);
  if (poly_dtype_is_bool(dt)) return poly_uop_const_exact_int(ctx, dt, value != 0.0);
  /* Keep DType.const's exact integer conversion in the UOp owner, including
   * values beyond int64; casting here would overflow before interning. */
  return poly_dtype_is_int(dt) ? poly_uop_const(ctx, poly_arg_float(value), dt) : NULL;
}

PolyUOp *poly_uop_full_int_dtype(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    int64_t fill_value,
    PolyDType supplied_dtype
) {
  PolyDType dt = supplied_dtype;
  if (!poly_dtype_is_int(dt) && !poly_dtype_is_bool(dt)) return NULL;
  PolyUOp *scalar = poly_uop_const_exact_int(ctx, dt, fill_value);
  return poly_full_from_scalar(ctx, shape, ndim, scalar);
}

/* CreationMixin.invalids delegates to full with the existing Invalid sentinel. */
PolyUOp *poly_uop_full_invalid_dtype(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    PolyDType supplied_dtype
) {
  PolyDType dtype = supplied_dtype;
  return poly_full_from_scalar(ctx, shape, ndim, poly_uop_const(ctx, poly_arg_invalid(), dtype));
}

PolyUOp *poly_uop_full_float_dtype(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    double fill_value,
    PolyDType supplied_dtype
) {
  PolyDType dt = supplied_dtype;
  if (!poly_dtype_is_float(dt)) return NULL;
  PolyUOp *scalar = poly_uop_const_exact_float(ctx, dt, fill_value);
  return poly_full_from_scalar(ctx, shape, ndim, scalar);
}

PolyUOp *poly_uop_full(PolyCtx *ctx, const int64_t *shape, int ndim, double fill_value) {
  return poly_uop_full_float_dtype(ctx, shape, ndim, fill_value, POLY_FLOAT32);
}

PolyUOp *poly_uop_full_float_uop(
    PolyCtx *ctx,
    PolyUOp **dims,
    int ndim,
    double fill_value,
    PolyDType supplied_dtype
) {
  PolyDType dt = supplied_dtype;
  if (!poly_dtype_is_float(dt)) return NULL;
  PolyUOp *scalar = poly_uop_const_exact_float(ctx, dt, fill_value);
  return poly_full_from_scalar_uop(ctx, dims, ndim, scalar);
}

/* Current tinygrad arange -- mixin/op.py:165-195:
 *   Tensor.full((output_len,), step)._cumalu(0, Ops.ADD) + (start - step)
 *
 * Construction uses _cumalu; later range/reduction rewrites simplify it. */
/* mixin/op.py:arange checks mathematical start and stop-step, not wrapped C
 * endpoints. Reuse PolyInt so this check and the start-step bias cannot invoke
 * signed overflow at the int64 boundary, including on Wasm. */
static bool arange_int_bounds(PolyDType dt, int64_t start, int64_t stop, int64_t step) {
  PolyInt a = {0}, b = {0}, s = {0}, end = {0}, narrowed_lo = {0}, narrowed_hi = {0};
  bool ok = poly_int_from_i64(&a, start) && poly_int_from_i64(&b, stop) &&
            poly_int_from_i64(&s, step) && poly_int_sub(&end, &b, &s);
  if (ok && !poly_dtype_is_weak(dt)) {
    const PolyInt *lo = step > 0 ? &a : &end, *hi = step > 0 ? &end : &a;
    /* Only the lower bound of lo and upper bound of hi are constrained:
     * a reversed/empty range need not have two representable endpoints. */
    ok = poly_int_truncate(&narrowed_lo, lo, dt.bitsize, poly_dtype_is_unsigned(dt)) &&
         poly_int_cmp(lo, &narrowed_lo) >= 0 &&
         poly_int_truncate(&narrowed_hi, hi, dt.bitsize, poly_dtype_is_unsigned(dt)) &&
         poly_int_cmp(hi, &narrowed_hi) <= 0;
  }
  poly_int_free(&a);
  poly_int_free(&b);
  poly_int_free(&s);
  poly_int_free(&end);
  poly_int_free(&narrowed_lo);
  poly_int_free(&narrowed_hi);
  return ok;
}

PolyUOp *poly_uop_arange_int_dtype(
    PolyCtx *ctx,
    int64_t start,
    int64_t stop,
    int64_t step,
    PolyDType supplied_dtype
) {
  PolyDType dt = supplied_dtype;
  if (!poly_dtype_is_int(dt)) return NULL;
  if (step == 0) {
    fprintf(stderr, "polygrad: arange: step must be non-zero\n");
    return NULL;
  }
  if (!arange_int_bounds(dt, start, stop, step)) return NULL;

  int64_t n = poly_arange_len((long double)start, (long double)stop, (long double)step);
  if (n < 0) return NULL;
  if (n == 0) {
    int64_t empty_shape[1] = {0};
    return poly_uop_full_int_dtype(ctx, empty_shape, 1, 0, supplied_dtype);
  }

  int64_t shape[1] = {n};
  PolyUOp *base = poly_uop_full_int_dtype(ctx, shape, 1, step, supplied_dtype);
  PolyUOp *cumsum = poly_uop_cumalu(ctx, base, 0, POLY_OP_ADD);
  PolyInt a = {0}, s = {0}, difference = {0};
  bool ok = poly_int_from_i64(&a, start) && poly_int_from_i64(&s, step) &&
            poly_int_sub(&difference, &a, &s);
  PolyUOp *bias =
      ok ? poly_uop_const(ctx, poly_int_as_arg(&difference), poly_dtype_weak(dt)) : NULL;
  poly_int_free(&a);
  poly_int_free(&s);
  poly_int_free(&difference);
  PolyUOp *result = cumsum && bias ? poly_uop_add(ctx, cumsum, bias) : NULL;
  return result ? poly_uop_cast(ctx, result, dt) : NULL;
}

PolyUOp *poly_uop_arange_float_dtype(
    PolyCtx *ctx,
    double start,
    double stop,
    double step,
    PolyDType supplied_dtype
) {
  PolyDType dt = supplied_dtype;
  if (!poly_dtype_is_float(dt)) return NULL;
  if (step == 0.0) {
    fprintf(stderr, "polygrad: arange: step must be non-zero\n");
    return NULL;
  }

  int64_t n = poly_arange_len((long double)start, (long double)stop, (long double)step);
  if (n < 0) return NULL;
  if (n == 0) {
    int64_t empty_shape[1] = {0};
    return poly_uop_full_float_dtype(ctx, empty_shape, 1, 0.0, supplied_dtype);
  }

  int64_t shape[1] = {n};
  /* Upstream 6de721f1e: do not round each cumulative step to FP8/half. */
  PolyDType acc_dtype;
  if (!poly_dtype_least_upper(dt, POLY_FLOAT32, &acc_dtype)) return NULL;
  PolyUOp *base = poly_uop_full_float_dtype(ctx, shape, 1, step, acc_dtype);
  PolyUOp *cumsum = poly_uop_cumalu(ctx, base, 0, POLY_OP_ADD);
  PolyUOp *bias = poly_uop_const_exact_float(ctx, poly_dtype_weak(dt), start - step);
  PolyUOp *result = cumsum && bias ? poly_uop_add(ctx, cumsum, bias) : NULL;
  return result ? poly_uop_cast(ctx, result, dt) : NULL;
}

PolyUOp *poly_uop_arange(PolyCtx *ctx, double start, double stop, double step) {
  return poly_uop_arange_float_dtype(ctx, start, stop, step, poly_dtype_strong(POLY_WEAKFLOAT));
}

/* Current tinygrad linspace -- mixin/op.py:198-214
 *   (start + Tensor.arange(steps) * ((stop - start) / (steps - 1))).cast(dtype) */
PolyUOp *poly_uop_linspace_dtype(
    PolyCtx *ctx,
    double start,
    double stop,
    int64_t steps,
    PolyDType supplied_dtype
) {
  PolyDType out = supplied_dtype;
  PolyDType out_dt = out;
  if (poly_dtype_is_bool(out_dt) || poly_dtype_eq(out_dt, POLY_VOID)) {
    fprintf(stderr, "polygrad: linspace: bool/void dtypes are not supported\n");
    return NULL;
  }
  if (steps < 0) {
    fprintf(stderr, "polygrad: linspace: number of steps must be non-negative\n");
    return NULL;
  }
  if (steps == 0) return tensor_new_buffer(ctx, out_dt, 0);

  if (steps == 1) {
    int64_t shape[1] = {1};
    return poly_full_from_scalar(
        ctx, shape, 1, poly_uop_const_float_dtype(ctx, start, supplied_dtype)
    );
  }

  PolyDType compute_dt = poly_dtype_strong(POLY_WEAKFLOAT);

  double scale = (stop - start) / (double)(steps - 1);
  PolyUOp *ar = poly_uop_arange_float_dtype(ctx, 0.0, (double)steps, 1.0, compute_dt);
  PolyUOp *s_c = poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, scale);
  PolyUOp *start_c = poly_uop_const_exact_float(ctx, POLY_WEAKFLOAT, start);
  PolyUOp *result = poly_uop_add(ctx, start_c, poly_uop_mul(ctx, ar, s_c));
  return poly_dtype_eq(out_dt, compute_dt) ? result : poly_uop_cast(ctx, result, out_dt);
}

PolyUOp *poly_uop_linspace(PolyCtx *ctx, double start, double stop, int64_t steps) {
  return poly_uop_linspace_dtype(ctx, start, stop, steps, poly_dtype_strong(POLY_WEAKFLOAT));
}

/* Untyped integer OpMixin.arange used by composite Tensor helpers. Explicit
 * RNG/storage widths continue to use typed constructors. */
static PolyUOp *arange_default_int(PolyCtx *ctx, int64_t start, int64_t stop, int64_t step) {
  PolyDType dt = poly_dtype_strong(POLY_WEAKINT);
  PolyDType dtype = arange_int_bounds(dt, start, stop, step) ? dt : POLY_INT64;
  return poly_uop_arange_int_dtype(ctx, start, stop, step, dtype);
}

/* 0..n-1. A constant n uses the existing arange. A symbolic n
 * materializes 0..vmax-1 then shrinks to n so the live length stays a UOp
 * without a symbolic pool window. */
PolyUOp *poly_uop_arange_extent(PolyCtx *ctx, PolyUOp *n) {
  if (!ctx || !n) return NULL;
  int64_t bound = 0;
  /* A BIND is a sample for capture, not a constant: dropping it here freezes
   * the length of every later replay. Keep it in the prefix view. */
  if (poly_uop_const_i64(n, &bound) == 0) {
    if (bound < 0) return NULL;
    return arange_default_int(ctx, 0, bound, 1);
  }
  int64_t vmin = 0, vmax = 0;
  poly_uop_minmax(ctx, n, &vmin, &vmax);
  if (vmax < 0) return NULL;
  if (vmax == 0) {
    int64_t empty_shape[1] = {0};
    return poly_uop_full_int_dtype(ctx, empty_shape, 1, 0, poly_dtype_strong(POLY_WEAKINT));
  }
  PolyUOp *full = arange_default_int(ctx, 0, vmax, 1);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  if (!full || !zero) return NULL;
  PolyUOp *starts[1] = {zero};
  PolyUOp *sizes[1] = {n};
  return poly_uop_shrink_symbolic(ctx, full, starts, sizes, 1);
}

/* Current tinygrad eye -- mixin/op.py:215-231
 *   (arange(n).unsqueeze(-1) == arange(m)).cast(dtype) */
PolyUOp *poly_uop_eye_dtype(PolyCtx *ctx, int64_t n, int64_t m, PolyDType supplied_dtype) {
  PolyDType out = supplied_dtype;
  PolyDType out_dt = out;
  if (poly_dtype_eq(out_dt, POLY_VOID) || n < 0 || m < 0) return NULL;
  if (n == 0 || m == 0) {
    int64_t shape[2] = {n, m};
    return poly_empty_shaped(ctx, out_dt, shape, 2);
  }

  PolyUOp *rows = poly_uop_reshape(ctx, arange_default_int(ctx, 0, n, 1), (int64_t[]){n, 1}, 2);
  PolyUOp *cols = arange_default_int(ctx, 0, m, 1);
  PolyUOp *eq_bool = poly_uop_eq(ctx, rows, cols);
  return poly_dtype_is_bool(out_dt) ? eq_bool : poly_uop_cast(ctx, eq_bool, out_dt);
}

PolyUOp *poly_uop_eye(PolyCtx *ctx, int64_t n) {
  return poly_uop_eye_dtype(ctx, n, n, poly_dtype_strong(POLY_WEAKFLOAT));
}

/* Triangular offsets are mathematical indices. Keep the pinned graph when
 * adding any row is representable, but do not rely on signed overflow to
 * simplify an out-of-range diagonal. Endpoint arithmetic stays exact. */
static bool tri_offset_fits(PolyCtx *ctx, PolyUOp *diagonal, int64_t rows, PolyDType dtype) {
  if (poly_dtype_is_weak(dtype) || rows == 0) return true;
  if (poly_uop_overflows(ctx, diagonal, dtype)) return false;
  PolyUOp *last = poly_uop_const_int(ctx, rows - 1);
  PolyUOp *end = poly_uop_add(ctx, poly_uop_cast(ctx, diagonal, POLY_WEAKINT), last);
  return end && !poly_uop_overflows(ctx, end, dtype);
}

static PolyUOp *tri_compare(
    PolyCtx *ctx,
    PolyUOp *rows,
    PolyUOp *cols,
    PolyUOp *diagonal,
    int64_t row_count,
    bool strict
) {
  if (!rows || !cols || !diagonal) return NULL;
  PolyUOp *shifted = poly_uop_add(ctx, rows, diagonal);
  if (!shifted) return NULL;
  if (!strict && (!poly_dtype_is_int(shifted->dtype) ||
                  tri_offset_fits(ctx, diagonal, row_count, shifted->dtype)))
    return poly_uop_le(ctx, shifted, cols);
  /* column-row is bounded by the dimensions. Comparing it directly with the
   * offset avoids overflowing row+offset, including offsets beyond int64. */
  PolyUOp *difference = poly_uop_sub(
      ctx, poly_uop_cast(ctx, cols, POLY_WEAKINT), poly_uop_cast(ctx, rows, POLY_WEAKINT)
  );
  PolyUOp *offset = poly_uop_cast(ctx, diagonal, POLY_WEAKINT);
  return strict ? poly_uop_binop(ctx, POLY_OP_CMPLT, offset, difference)
                : poly_uop_le(ctx, offset, difference);
}

/* tinygrad Tensor._tri -- mixin/op.py:233-234
 *   arange(r).unsqueeze(-1) + diagonal <= arange(c)
 *   Returns a bool mask of shape (r, c). */
static PolyUOp *poly_tri_mask(PolyCtx *ctx, int64_t r, int64_t c, PolyUOp *diagonal, bool strict) {
  PolyUOp *rows = poly_uop_reshape(ctx, arange_default_int(ctx, 0, r, 1), (int64_t[]){r, 1}, 2);
  /* Current _tri leaves the column arange rank one. UOp elementwise shape
   * inference broadcasts it against only the row arange's unsqueeze
   * (mixin/op.py:233-234). */
  PolyUOp *cols = arange_default_int(ctx, 0, c, 1);
  /* Even diagonal zero is an ADD at construction, not an eager rewrite. */
  return tri_compare(ctx, rows, cols, diagonal, r, strict);
}

static bool uop_extent_concrete(PolyUOp *u, int64_t *out) {
  return u && poly_uop_const_i64(u, out) == 0;
}

/* mixin/op.py:233-234 with sint r, c, and diagonal. Unbound extents use a
 * concrete vmax arange, then shrink the compared mask so scheduling does not
 * have to pool a symbolic window. */
static PolyUOp *poly_tri_mask_uop(
    PolyCtx *ctx,
    PolyUOp *r,
    PolyUOp *c,
    PolyUOp *diagonal,
    bool strict
) {
  if (!ctx || !r || !c || !diagonal) return NULL;
  int64_t r_bound = 0, c_bound = 0;
  if (uop_extent_concrete(r, &r_bound) && uop_extent_concrete(c, &c_bound)) {
    if (r_bound < 0 || c_bound < 0) return NULL;
    return poly_tri_mask(ctx, r_bound, c_bound, diagonal, strict);
  }
  int64_t rmin = 0, rmax = 0, cmin = 0, cmax = 0;
  poly_uop_minmax(ctx, r, &rmin, &rmax);
  poly_uop_minmax(ctx, c, &cmin, &cmax);
  if (rmax < 0 || cmax < 0) return NULL;
  PolyUOp *rows = arange_default_int(ctx, 0, rmax, 1);
  PolyUOp *cols = arange_default_int(ctx, 0, cmax, 1);
  if (!rows || !cols) return NULL;
  rows = poly_uop_reshape(ctx, rows, (int64_t[]){rmax, 1}, 2);
  if (!rows) return NULL;
  PolyUOp *mask = tri_compare(ctx, rows, cols, diagonal, rmax, strict);
  if (!mask) return NULL;
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  if (!zero) return NULL;
  PolyUOp *starts[2] = {zero, zero};
  PolyUOp *sizes[2] = {r, c};
  return poly_uop_shrink_symbolic(ctx, mask, starts, sizes, 2);
}

/* Current Tensor.tril -- mixin/op.py:279-280
 *   _tri(rows, cols, diagonal+1).where(self.const_like(0), self) */
PolyUOp *poly_uop_tril(PolyCtx *ctx, PolyUOp *x, int diagonal) {
  if (!ctx || !x) return NULL;
  return poly_uop_tril_uop(ctx, x, poly_uop_const_int(ctx, diagonal));
}

/* Current Tensor.triu -- mixin/op.py:263-264
 *   _tri(rows, cols, diagonal).where(self, self.const_like(0)) */
PolyUOp *poly_uop_triu(PolyCtx *ctx, PolyUOp *x, int diagonal) {
  if (!ctx || !x) return NULL;
  return poly_uop_triu_uop(ctx, x, poly_uop_const_int(ctx, diagonal));
}

PolyUOp *poly_uop_tril_uop(PolyCtx *ctx, PolyUOp *x, PolyUOp *diagonal) {
  if (!ctx || !x || !diagonal) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 2) return NULL;
  PolyUOp *r = poly_uop_shape_dim(ctx, x, ndim - 2);
  PolyUOp *c = poly_uop_shape_dim(ctx, x, ndim - 1);
  PolyUOp *one = poly_uop_const_int(ctx, 1);
  if (!r || !c || !one) return NULL;
  PolyUOp *diag1 = poly_uop_add(ctx, diagonal, one);
  /* Host scalar diagonal+1 is evaluated before _tri in the pin. Tensor
   * diagonals keep their ADD; weak constants retain arbitrary integer width. */
  if (diag1 && diagonal->op == POLY_OP_CONST && poly_dtype_is_weak(diagonal->dtype))
    diag1 = poly_graph_rewrite_ex(ctx, diag1, poly_symbolic_simple(), false);
  bool strict =
      diag1 && poly_dtype_is_int(diag1->dtype) && !tri_offset_fits(ctx, diagonal, 2, diag1->dtype);
  PolyUOp *mask = diag1 ? poly_tri_mask_uop(ctx, r, c, strict ? diagonal : diag1, strict) : NULL;
  PolyUOp *zero = poly_uop_const_like(ctx, x, poly_arg_int(0));
  return (mask && zero) ? poly_uop_where(ctx, mask, zero, x) : NULL;
}

PolyUOp *poly_uop_triu_uop(PolyCtx *ctx, PolyUOp *x, PolyUOp *diagonal) {
  if (!ctx || !x || !diagonal) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 2) return NULL;
  PolyUOp *r = poly_uop_shape_dim(ctx, x, ndim - 2);
  PolyUOp *c = poly_uop_shape_dim(ctx, x, ndim - 1);
  PolyUOp *mask = poly_tri_mask_uop(ctx, r, c, diagonal, false);
  PolyUOp *zero = poly_uop_const_like(ctx, x, poly_arg_int(0));
  return (mask && zero) ? poly_uop_where(ctx, mask, x, zero) : NULL;
}

typedef struct {
  PolyUOp *device_uop;
  PolyTensor *seed;
  PolyTensor *counter;
} PolyRngDeviceState;

static void release_rng_state(const void *key, void *value, void *userdata) {
  (void)key;
  (void)userdata;
  PolyRngDeviceState *state = value;
  if (!state) return;
  poly_tensor_release(state->seed);
  poly_tensor_release(state->counter);
}

/* Pinned Tensor._next_counter hashes the four-byte big-endian first-use
 * device ordinal and then stores the digest in a uint32 Tensor
 * (tensor.py:493-497). Only the low word survives that cast, but computing it
 * still requires the complete one-block SHA-256 compression. */
static uint32_t rng_rotr32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static uint32_t rng_device_seed_low32(uint32_t ordinal) {
  static const uint32_t k[64] = {
      UINT32_C(0x428a2f98), UINT32_C(0x71374491), UINT32_C(0xb5c0fbcf), UINT32_C(0xe9b5dba5),
      UINT32_C(0x3956c25b), UINT32_C(0x59f111f1), UINT32_C(0x923f82a4), UINT32_C(0xab1c5ed5),
      UINT32_C(0xd807aa98), UINT32_C(0x12835b01), UINT32_C(0x243185be), UINT32_C(0x550c7dc3),
      UINT32_C(0x72be5d74), UINT32_C(0x80deb1fe), UINT32_C(0x9bdc06a7), UINT32_C(0xc19bf174),
      UINT32_C(0xe49b69c1), UINT32_C(0xefbe4786), UINT32_C(0x0fc19dc6), UINT32_C(0x240ca1cc),
      UINT32_C(0x2de92c6f), UINT32_C(0x4a7484aa), UINT32_C(0x5cb0a9dc), UINT32_C(0x76f988da),
      UINT32_C(0x983e5152), UINT32_C(0xa831c66d), UINT32_C(0xb00327c8), UINT32_C(0xbf597fc7),
      UINT32_C(0xc6e00bf3), UINT32_C(0xd5a79147), UINT32_C(0x06ca6351), UINT32_C(0x14292967),
      UINT32_C(0x27b70a85), UINT32_C(0x2e1b2138), UINT32_C(0x4d2c6dfc), UINT32_C(0x53380d13),
      UINT32_C(0x650a7354), UINT32_C(0x766a0abb), UINT32_C(0x81c2c92e), UINT32_C(0x92722c85),
      UINT32_C(0xa2bfe8a1), UINT32_C(0xa81a664b), UINT32_C(0xc24b8b70), UINT32_C(0xc76c51a3),
      UINT32_C(0xd192e819), UINT32_C(0xd6990624), UINT32_C(0xf40e3585), UINT32_C(0x106aa070),
      UINT32_C(0x19a4c116), UINT32_C(0x1e376c08), UINT32_C(0x2748774c), UINT32_C(0x34b0bcb5),
      UINT32_C(0x391c0cb3), UINT32_C(0x4ed8aa4a), UINT32_C(0x5b9cca4f), UINT32_C(0x682e6ff3),
      UINT32_C(0x748f82ee), UINT32_C(0x78a5636f), UINT32_C(0x84c87814), UINT32_C(0x8cc70208),
      UINT32_C(0x90befffa), UINT32_C(0xa4506ceb), UINT32_C(0xbef9a3f7), UINT32_C(0xc67178f2),
  };
  uint32_t w[64] = {ordinal, UINT32_C(0x80000000)};
  w[15] = 32;
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = rng_rotr32(w[i - 15], 7) ^ rng_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rng_rotr32(w[i - 2], 17) ^ rng_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = UINT32_C(0x6a09e667), b = UINT32_C(0xbb67ae85);
  uint32_t c = UINT32_C(0x3c6ef372), d = UINT32_C(0xa54ff53a);
  uint32_t e = UINT32_C(0x510e527f), f = UINT32_C(0x9b05688c);
  uint32_t g = UINT32_C(0x1f83d9ab), h = UINT32_C(0x5be0cd19);
  for (int i = 0; i < 64; i++) {
    uint32_t s1 = rng_rotr32(e, 6) ^ rng_rotr32(e, 11) ^ rng_rotr32(e, 25);
    uint32_t ch = (e & f) ^ (~e & g);
    uint32_t t1 = h + s1 + ch + k[i] + w[i];
    uint32_t s0 = rng_rotr32(a, 2) ^ rng_rotr32(a, 13) ^ rng_rotr32(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = s0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  return UINT32_C(0x5be0cd19) + h;
}

static PolyTensor *rng_tensor_result(
    PolyCtx *ctx,
    PolyUOp *logical,
    PolyUOp *physical,
    PolyDevice device
) {
  PolyTensor *out =
      poly_tensor_create_with_roots(ctx, logical, physical, POLY_TENSOR_VALUE, device);
  if (out) out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

/* Core-owned storage for the two uint32 seed/counter words. The backing bytes
 * live in the context arena, while the ordinary HOST BUFFER -> COPY(device)
 * topology stays identical to Tensor([..], device=.., dtype=uint32). */
static PolyTensor *rng_tensor_from_words(
    PolyCtx *ctx,
    uint32_t word0,
    uint32_t word1,
    PolyDevice device
) {
  uint32_t *data = poly_arena_alloc(ctx->arena, 2 * sizeof(*data), _Alignof(uint32_t));
  if (!data) return NULL;
  data[0] = word0;
  data[1] = word1;
  int64_t shape[1] = {2};
  PolyTensor *source = poly_tensor_from_host(ctx, data, 2 * sizeof(*data), POLY_UINT32, shape, 1);
  PolyTensor *out = source ? poly_tensor_to_device(ctx, source, device) : NULL;
  /* Identity to_device adds the returned owner to the same wrapper. Transfer
   * the input owner now; distinct results keep it for call-local cleanup. */
  if (out == source) poly_tensor_release(source);
  return out;
}

/* Current RandMixin literals enter through UOp.ufix as weak Python scalars;
 * the ordinary Tensor ALU path owns their later promotion (uop/ops.py:587-590,
 * mixin/elementwise.py:19-29). */
static PolyTensor *rng_weakint(PolyCtx *ctx, int64_t value) {
  PolyUOp *u = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(value));
  return u ? rng_tensor_result(ctx, u, u, POLY_DEVICE_AUTO) : NULL;
}

static PolyTensor *rng_weakfloat(PolyCtx *ctx, double value) {
  PolyUOp *u = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(value));
  return u ? rng_tensor_result(ctx, u, u, POLY_DEVICE_AUTO) : NULL;
}

/* Pinned Tensor.reshape returns the original Tensor when the requested shape
 * is already current (mixin/movement.py:145-164). Internal C composition must
 * preserve that wrapper-level no-op rather than manufacture a RESHAPE. */
static PolyTensor *rng_reshape_if_needed(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *shape,
    int ndim
) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  int64_t logical_shape[POLY_MAX_DIMS], physical_shape[POLY_MAX_DIMS];
  int physical_ndim = uop_shape(ctx, src ? src->uop_physical : NULL, physical_shape);
  int logical_ndim =
      build_logical ? uop_shape(ctx, src ? src->uop_logical : NULL, logical_shape) : -1;
  if (!src || physical_ndim < 0 || (build_logical && logical_ndim < 0)) return NULL;
  bool same = physical_ndim == ndim && (!build_logical || logical_ndim == ndim);
  for (int i = 0; same && i < ndim; i++)
    same = physical_shape[i] == shape[i] && (!build_logical || logical_shape[i] == shape[i]);
  return same ? src : poly_tensor_reshape(ctx, src, (int64_t *)shape, ndim);
}

/* Pinned basic indexing applies one SHRINK and then the final reshape that
 * retains a slice dimension or collapses an integer index
 * (mixin/movement.py:63-113, mixin/__init__.py:121-146). */
static PolyTensor *rng_getitem_1d(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t start,
    int64_t stop,
    bool collapse
) {
  int64_t pairs[1][2] = {{start, stop}};
  PolyTensor *shrunk = poly_tensor_shrink(ctx, src, pairs, 1);
  int64_t shape[1] = {stop - start};
  return shrunk ? rng_reshape_if_needed(ctx, shrunk, shape, collapse ? 0 : 1) : NULL;
}

PolyTensor *poly_tensor_cat(PolyCtx *ctx, PolyTensor **tensors, int n_tensors, int dim) {
  if (!ctx || !tensors || n_tensors <= 0) return NULL;
  int build_logical = poly_tensor_result_builds_logical(ctx, tensors, n_tensors);
  if (build_logical < 0) return NULL;
  PolyUOp **logical = build_logical ? malloc((size_t)n_tensors * sizeof(*logical)) : NULL;
  PolyUOp **physical = malloc((size_t)n_tensors * sizeof(*physical));
  if ((build_logical && !logical) || !physical) {
    free(logical);
    free(physical);
    return NULL;
  }
  PolyDevice device = POLY_DEVICE_AUTO;
  for (int i = 0; i < n_tensors; i++) {
    if (!tensors[i] || !tensors[i]->uop_physical) {
      free(logical);
      free(physical);
      return NULL;
    }
    if (build_logical) logical[i] = tensors[i]->uop_logical;
    physical[i] = tensors[i]->uop_physical;
    if (tensors[i]->device != POLY_DEVICE_AUTO) device = tensors[i]->device;
  }
  PolyUOp *physical_out = poly_uop_cat(ctx, physical, n_tensors, dim);
  PolyUOp *logical_out = build_logical ? poly_uop_cat(ctx, logical, n_tensors, dim) : NULL;
  free(logical);
  free(physical);
  return physical_out && (!build_logical || logical_out)
             ? poly_tensor_create_result(
                   ctx, tensors, n_tensors, logical_out, physical_out, POLY_TENSOR_VALUE, device
               )
             : NULL;
}

static PolyTensor *rng_cat2(PolyCtx *ctx, PolyTensor *a, PolyTensor *b) {
  PolyTensor *src[2] = {a, b};
  return poly_tensor_cat(ctx, src, 2, 0);
}

static PolyTensor *rng_arange_u32(PolyCtx *ctx, uint64_t stop, PolyDevice device) {
  if (stop > INT64_MAX) return NULL;
  PolyUOp *u = poly_uop_arange_int_dtype(ctx, 0, (int64_t)stop, 1, POLY_UINT32);
  return u ? rng_tensor_result(ctx, u, u, device) : NULL;
}

static PolyTensor *rng_threefry_random_bits(
    PolyCtx *ctx,
    PolyTensor *key,
    PolyTensor *counts0,
    PolyTensor *counts1
) {
  PolyTensor *shift32 = rng_weakint(ctx, 32);
  PolyTensor *c1_u64 = poly_tensor_cast(ctx, counts1, POLY_UINT64);
  PolyTensor *c0_u64 = poly_tensor_cast(ctx, counts0, POLY_UINT64);
  PolyTensor *x_hi = c1_u64 && shift32 ? poly_tensor_alu2(ctx, POLY_OP_SHL, c1_u64, shift32) : NULL;
  PolyTensor *x = x_hi && c0_u64 ? poly_tensor_alu2(ctx, POLY_OP_OR, x_hi, c0_u64) : NULL;
  PolyTensor *key0 = rng_getitem_1d(ctx, key, 0, 1, true);
  PolyTensor *key1 = rng_getitem_1d(ctx, key, 1, 2, true);
  key0 = key0 ? poly_tensor_cast(ctx, key0, POLY_UINT64) : NULL;
  key1 = key1 ? poly_tensor_cast(ctx, key1, POLY_UINT64) : NULL;
  PolyTensor *key_hi = key1 && shift32 ? poly_tensor_alu2(ctx, POLY_OP_SHL, key1, shift32) : NULL;
  PolyTensor *packed_key = key_hi && key0 ? poly_tensor_alu2(ctx, POLY_OP_OR, key_hi, key0) : NULL;
  PolyTensor *bits =
      x && packed_key ? poly_tensor_alu2(ctx, POLY_OP_THREEFRY, x, packed_key) : NULL;
  PolyTensor *low = bits ? poly_tensor_cast(ctx, bits, POLY_UINT32) : NULL;
  PolyTensor *high = bits && shift32 ? poly_tensor_alu2(ctx, POLY_OP_SHR, bits, shift32) : NULL;
  high = high ? poly_tensor_cast(ctx, high, POLY_UINT32) : NULL;
  return low && high ? rng_cat2(ctx, low, high) : NULL;
}

static PolyTensor *rng_random_bits(
    PolyCtx *ctx,
    PolyTensor *key,
    PolyTensor *counter,
    uint64_t num
) {
  PolyTensor *low = rng_getitem_1d(ctx, counter, 0, 1, false);
  PolyTensor *high = rng_getitem_1d(ctx, counter, 1, 2, false);
  if (!low || !high) return NULL;
  if (num == 0) return rng_getitem_1d(ctx, counter, 0, 0, false);

  const uint64_t chunk_max = UINT32_MAX;
  PolyTensor **chunks = NULL;
  int n_chunks = 0, chunks_cap = 0;
  for (uint64_t i = 0; i < num;) {
    uint64_t chunk_num = num - i < chunk_max ? num - i : chunk_max;
    PolyTensor *low_add = rng_weakint(ctx, (int64_t)(i & UINT32_MAX));
    PolyTensor *high_add = rng_weakint(ctx, (int64_t)(i >> 32));
    PolyTensor *c_low = poly_tensor_alu2(ctx, POLY_OP_ADD, low, low_add);
    PolyTensor *carry = c_low ? poly_tensor_alu2(ctx, POLY_OP_CMPLT, c_low, low) : NULL;
    carry = carry ? poly_tensor_cast(ctx, carry, POLY_UINT32) : NULL;
    PolyTensor *c_high = poly_tensor_alu2(ctx, POLY_OP_ADD, high, high_add);
    c_high = c_high && carry ? poly_tensor_alu2(ctx, POLY_OP_ADD, c_high, carry) : NULL;
    PolyTensor *new_key =
        c_low && c_high ? rng_threefry_random_bits(ctx, key, c_low, c_high) : NULL;
    uint64_t half = (chunk_num + 1) / 2;
    PolyTensor *counts0 = rng_arange_u32(ctx, half, key->device);
    PolyTensor *half_t = rng_weakint(ctx, (int64_t)half);
    PolyTensor *counts1 =
        counts0 && half_t ? poly_tensor_alu2(ctx, POLY_OP_ADD, counts0, half_t) : NULL;
    PolyTensor *chunk = new_key && counts0 && counts1
                            ? rng_threefry_random_bits(ctx, new_key, counts0, counts1)
                            : NULL;
    chunk = chunk ? rng_getitem_1d(ctx, chunk, 0, (int64_t)chunk_num, false) : NULL;
    if (!chunk) {
      free(chunks);
      return NULL;
    }
    if (n_chunks == chunks_cap) {
      int new_cap = chunks_cap ? chunks_cap * 2 : 4;
      PolyTensor **new_chunks = realloc(chunks, (size_t)new_cap * sizeof(*new_chunks));
      if (!new_chunks) {
        free(chunks);
        return NULL;
      }
      chunks = new_chunks;
      chunks_cap = new_cap;
    }
    chunks[n_chunks++] = chunk;
    i += chunk_num;
  }
  PolyTensor *out = poly_tensor_cat(ctx, chunks, n_chunks, 0);
  free(chunks);
  return out;
}

static PolyTensor *rng_bits_to_one_two(PolyCtx *ctx, PolyTensor *bits, PolyDType dtype) {
  int itemsize = poly_dtype_itemsize(dtype);
  int nmant = poly_dtype_eq(dtype, POLY_FLOAT16)    ? 10
              : poly_dtype_eq(dtype, POLY_BFLOAT16) ? 7
              : poly_dtype_eq(dtype, POLY_FLOAT32)  ? 23
              : poly_dtype_eq(dtype, POLY_FLOAT64)  ? 52
                                                    : 0;
  PolyDType uint_dtype = itemsize == 1   ? POLY_UINT8
                         : itemsize == 2 ? POLY_UINT16
                         : itemsize == 4 ? POLY_UINT32
                         : itemsize == 8 ? POLY_UINT64
                                         : POLY_VOID;
  if (!bits || nmant == 0 || poly_dtype_eq(uint_dtype, POLY_VOID)) return NULL;

  PolyTensor *uint_bits = poly_tensor_bitcast(ctx, bits, uint_dtype);
  PolyArg float_one_arg = poly_arg_none();
  bool have_float_one =
      poly_dtype_eq(dtype, POLY_BFLOAT16)
          ? (float_one_arg = poly_arg_int(INT64_C(0x3f80)), true)
          : poly_exec_bitcast_const(dtype, uint_dtype, poly_arg_float(1.0), &float_one_arg);
  PolyTensor *float_one_bits = have_float_one && float_one_arg.kind == POLY_ARG_INT
                                   ? rng_weakint(ctx, float_one_arg.i)
                                   : NULL;
  PolyTensor *shift = rng_weakint(ctx, dtype.bitsize - nmant);
  PolyTensor *mantissa =
      uint_bits && shift ? poly_tensor_alu2(ctx, POLY_OP_SHR, uint_bits, shift) : NULL;
  /* Identity bitcast returns a second owned reference to `bits`; its only
   * consumer is now built, so balance that C-local alias. */
  if (uint_bits == bits) poly_tensor_release(uint_bits);
  PolyTensor *one_to_two = mantissa && float_one_bits
                               ? poly_tensor_alu2(ctx, POLY_OP_OR, mantissa, float_one_bits)
                               : NULL;
  one_to_two = one_to_two ? poly_tensor_bitcast(ctx, one_to_two, dtype) : NULL;
  return one_to_two;
}

static PolyTensor *rng_bits_to_rand(
    PolyCtx *ctx,
    PolyTensor *bits,
    const int64_t *shape,
    int ndim,
    PolyDType dtype
) {
  PolyTensor *one_to_two = rng_bits_to_one_two(ctx, bits, dtype);
  int64_t numel = poly_shape_numel_checked(shape, ndim);
  PolyTensor *selected =
      numel >= 0 && one_to_two ? rng_getitem_1d(ctx, one_to_two, 0, numel, false) : NULL;
  PolyTensor *minus_one = rng_weakint(ctx, 1);
  PolyTensor *zero_to_one =
      selected && minus_one ? poly_tensor_alu2(ctx, POLY_OP_SUB, selected, minus_one) : NULL;
  return zero_to_one ? rng_reshape_if_needed(ctx, zero_to_one, shape, ndim) : NULL;
}

static PolyTensor *rng_advance_counter_parts(
    PolyCtx *ctx,
    PolyTensor *counter,
    PolyTensor *low_add,
    PolyTensor *high_add
) {
  PolyTensor *low0 = rng_getitem_1d(ctx, counter, 0, 1, false);
  PolyTensor *high0 = rng_getitem_1d(ctx, counter, 1, 2, false);
  PolyTensor *new_low = low0 && low_add ? poly_tensor_alu2(ctx, POLY_OP_ADD, low0, low_add) : NULL;
  PolyTensor *counter0 = rng_getitem_1d(ctx, counter, 0, 1, true);
  PolyTensor *carry =
      new_low && counter0 ? poly_tensor_alu2(ctx, POLY_OP_CMPLT, new_low, counter0) : NULL;
  PolyTensor *new_high =
      high0 && high_add ? poly_tensor_alu2(ctx, POLY_OP_ADD, high0, high_add) : NULL;
  new_high = new_high && carry ? poly_tensor_alu2(ctx, POLY_OP_ADD, new_high, carry) : NULL;
  PolyTensor *new_counter = new_low && new_high ? rng_cat2(ctx, new_low, new_high) : NULL;
  if (!new_counter || !poly_tensor_assign(ctx, counter, new_counter)) return NULL;

  PolyTensor *low = rng_getitem_1d(ctx, counter, 0, 1, false);
  low = low && low_add ? poly_tensor_alu2(ctx, POLY_OP_SUB, low, low_add) : NULL;
  PolyTensor *high = rng_getitem_1d(ctx, counter, 1, 2, false);
  high = high && high_add ? poly_tensor_alu2(ctx, POLY_OP_SUB, high, high_add) : NULL;
  counter0 = rng_getitem_1d(ctx, counter, 0, 1, true);
  carry = counter0 && low_add ? poly_tensor_alu2(ctx, POLY_OP_CMPLT, counter0, low_add) : NULL;
  high = high && carry ? poly_tensor_alu2(ctx, POLY_OP_SUB, high, carry) : NULL;
  return low && high ? rng_cat2(ctx, low, high) : NULL;
}

static PolyTensor *rng_advance_counter(PolyCtx *ctx, PolyTensor *counter, uint64_t num) {
  /* The persistent counter keeps its wrapper-local retention contract across
   * caller policy changes. Its assignment needs a matching logical RHS; the
   * random result is constructed later under the caller's policy. Never
   * reconstruct a logical graph for a counter created under NEVER. */
  PolyLogicalPolicy policy = ctx->logical_policy;
  ctx->logical_policy = counter->logical_policy;
  PolyTensor *out = rng_advance_counter_parts(
      ctx, counter, rng_weakint(ctx, (int64_t)(num & UINT32_MAX)),
      rng_weakint(ctx, (int64_t)(num >> 32))
  );
  ctx->logical_policy = policy;
  return out;
}

static PolyRngDeviceState *rng_device_state(PolyCtx *ctx, PolyDevice device) {
  if (!ctx || !ctx->rng_states || !poly_device_can_execute(device)) return NULL;
  PolyUOp *device_uop = poly_device_uop(ctx, device);
  if (!device_uop) return NULL;
  PolyRngDeviceState *state =
      poly_map_get(ctx->rng_states, poly_ptr_hash(device_uop), device_uop, poly_ptr_eq);
  if (state) return state;
  uint32_t ordinal = ctx->rng_device_count;
  state = poly_arena_alloc(ctx->arena, sizeof(*state), _Alignof(PolyRngDeviceState));
  if (!state) return NULL;
  *state = (PolyRngDeviceState){
      .device_uop = device_uop,
      .seed = rng_tensor_from_words(
          ctx, rng_device_seed_low32(ordinal), (uint32_t)ctx->rng_seed, device
      ),
      .counter = rng_tensor_from_words(ctx, 0, 0, device),
  };
  if (!state->seed || !state->counter) return NULL;
  poly_map_set(ctx->rng_states, poly_ptr_hash(device_uop), device_uop, state, poly_ptr_eq);
  ctx->rng_device_count++;
  return state;
}

void poly_tensor_manual_seed(PolyCtx *ctx, int64_t seed) {
  if (!ctx || !ctx->rng_states) return;
  if (ctx->tensor_capture) {
    ctx->tensor_capture->failed = true;
    fprintf(stderr, "Model capture: set the RNG seed before authoring\n");
    return;
  }
  poly_map_foreach(ctx->rng_states, release_rng_state, NULL);
  ctx->rng_seed = (uint64_t)seed;
  ctx->rng_device_count = 0;
  poly_map_clear(ctx->rng_states);
}

PolyTensorCapture *poly_tensor_capture_begin(PolyCtx *ctx) {
  return poly_tensor_capture_begin_seeded(ctx, ctx ? (int64_t)ctx->rng_seed : 0);
}

PolyTensorCapture *poly_tensor_capture_begin_seeded(PolyCtx *ctx, int64_t seed) {
  if (!ctx || ctx->tensor_capture || ctx->active_jit_capture || ctx->execution_depth ||
      ctx->collecting)
    return NULL;
  PolyTensorCapture *capture = calloc(1, sizeof(*capture));
  PolyMap *rng = poly_map_new(8);
  if (!capture || !rng) {
    free(capture);
    poly_map_destroy(rng);
    return NULL;
  }
  capture->ctx = ctx;
  capture->indices = poly_map_new(64);
  capture->saved_rng = ctx->rng_states;
  capture->saved_seed = ctx->rng_seed;
  capture->saved_device_count = ctx->rng_device_count;
  ctx->rng_states = rng;
  ctx->rng_seed = (uint64_t)seed;
  ctx->rng_device_count = 0;
  ctx->tensor_capture = capture;
  if (!capture->indices || tensor_capture_record(ctx) != 0) {
    poly_tensor_capture_end(capture);
    return NULL;
  }
  return capture;
}

static void capture_rng_by_device(const void *key, void *value, void *userdata) {
  (void)key;
  PolyRngDeviceState *state = value;
  PolyRngDeviceState **states = userdata;
  if (state && state->seed && state->seed->device >= 0 && state->seed->device <= POLY_DEVICE_DISK)
    states[state->seed->device] = state;
}

PolyTensor *poly_tensor_capture_bind(PolyTensorCapture *capture, PolyTensor *tensor) {
  if (!capture || capture->failed || !tensor || tensor->owner_ctx != capture->ctx ||
      !tensor->uop_logical || !tensor->uop_physical)
    return NULL;
  for (int i = 0; i < capture->n_bindings; i++) {
    PolyTensor *source = capture->bindings[i].source;
    if (source->uop_logical == tensor->uop_logical && source->uop_physical == tensor->uop_physical)
      return poly_tensor_retain(capture->bindings[i].bound);
  }
  void *bindings =
      realloc(capture->bindings, ((size_t)capture->n_bindings + 1) * sizeof(*capture->bindings));
  if (!bindings) {
    capture->failed = true;
    return NULL;
  }
  capture->bindings = bindings;
  /* A fresh portable identity makes sealing snapshot the child's current
   * storage once. Reusing its identity would also reuse its placed buffer,
   * coupling later parent and child writes. No bytes are copied during capture. */
  PolyShape shape = poly_uop_max_shape_cached(capture->ctx, tensor->uop_physical);
  int64_t numel = poly_shape_numel_checked(shape.dims, shape.ndim);
  PolyUOp *logical =
      numel < 0 ? NULL
                : poly_uop_new_logical_buffer(capture->ctx, tensor->uop_physical->dtype, numel);
  if (logical) logical = poly_uop_reshape(capture->ctx, logical, shape.dims, shape.ndim);
  PolyTensor *bound =
      logical ? poly_tensor_create_with_roots(
                    capture->ctx, logical, tensor->uop_physical, POLY_TENSOR_VALUE, tensor->device
                )
              : NULL;
  if (!bound) {
    capture->failed = true;
    return NULL;
  }
  capture->bindings[capture->n_bindings].source = poly_tensor_retain(tensor);
  capture->bindings[capture->n_bindings++].bound = bound;
  return poly_tensor_retain(bound);
}

PolyTensor *poly_tensor_capture_binding(PolyTensorCapture *capture, int index) {
  return capture && index >= 0 && index < capture->n_bindings
             ? poly_tensor_retain(capture->bindings[index].bound)
             : NULL;
}

int poly_tensor_capture_rng(
    PolyTensorCapture *capture,
    int index,
    PolyTensor **seed,
    PolyTensor **counter
) {
  if (!capture || index < 0 || !seed || !counter) return -1;
  *seed = *counter = NULL;
  PolyRngDeviceState *states[POLY_DEVICE_DISK + 1] = {0};
  poly_map_foreach(capture->ctx->rng_states, capture_rng_by_device, states);
  for (int i = 0; i <= POLY_DEVICE_DISK; i++) {
    if (!states[i] || index--) continue;
    *seed = poly_tensor_retain(states[i]->seed);
    *counter = poly_tensor_retain(states[i]->counter);
    if (!*seed || !*counter) {
      poly_tensor_release(*seed);
      poly_tensor_release(*counter);
      *seed = *counter = NULL;
      capture->failed = true;
      return -1;
    }
    return i;
  }
  return -1;
}

static bool capture_effect_gate(PolyUOp *u) {
  return !poly_uop_is_bound_var(u);
}

static bool capture_has_store(PolyCtx *ctx, PolyUOp *root) {
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, root, &n, capture_effect_gate, false);
  if (!topo) return true; /* Allocation failure cannot authorize execution. */
  bool effects = false;
  for (int i = 0; i < n; i++)
    if (topo[i]->op == POLY_OP_STORE) {
      effects = true;
      break;
    }
  poly_uop_toposort_free(topo);
  return effects;
}

bool poly_tensor_capture_allows_realize(PolyCtx *ctx, PolyTensor **inputs, int n) {
  if (!ctx || !ctx->tensor_capture) return true;
  if (ctx->tensor_capture->failed) return false;
  for (int i = 0; i < n; i++)
    if (!inputs[i] || capture_has_store(ctx, inputs[i]->uop_physical)) {
      ctx->tensor_capture->failed = true;
      fprintf(stderr, "Model capture: effectful materialization is not supported\n");
      return false;
    }
  return true;
}

int poly_tensor_capture_wrap(
    PolyTensorCapture *capture,
    PolyTensor **states,
    const int *mutable_state,
    int n_states,
    PolyTensor **outputs,
    int n_outputs,
    PolyTensor **wrapped
) {
  if (!capture || n_states < 0 || (n_states && (!states || !mutable_state)) || n_outputs <= 0 ||
      n_outputs > UINT16_MAX || !outputs || !wrapped || n_states >= UINT16_MAX)
    return -1;
  PolyCtx *ctx = capture->ctx;
  int rc = -1;
  PolyUOp **logical = calloc((size_t)n_states + 1, sizeof(*logical));
  PolyUOp **physical = calloc((size_t)n_states + 1, sizeof(*physical));
  memset(wrapped, 0, (size_t)n_outputs * sizeof(*wrapped));
  if (!logical || !physical || capture->failed) goto done;
  for (int i = 0; i < n_states; i++)
    if (!states[i] || states[i]->owner_ctx != ctx) goto done;
  for (int i = 0; i < capture->n_roots; i++) {
    TensorCaptureRoot *root = &capture->roots[i];
    if (!root->tensor || root->physical == root->tensor->uop_physical ||
        !capture_has_store(ctx, root->tensor->uop_physical))
      continue;
    bool allowed = false;
    PolyUOp *base = poly_uop_base(root->physical);
    for (int j = 0; j < n_states && !allowed; j++) {
      if (!mutable_state[j]) continue;
      uintptr_t k = (uintptr_t
      )poly_map_get(capture->indices, poly_ptr_hash(states[j]), states[j], poly_ptr_eq);
      PolyUOp *original = k ? capture->roots[k - 1].physical : states[j]->uop_physical;
      allowed = root->tensor == states[j] ||
                (base && base->op == POLY_OP_BUFFER && base == poly_uop_base(original));
    }
    if (!allowed) {
      fprintf(stderr, "Model capture: assignment requires declared auxiliary state\n");
      goto done;
    }
  }
  PolyRngDeviceState *rng[POLY_DEVICE_DISK + 1] = {0};
  poly_map_foreach(ctx->rng_states, capture_rng_by_device, rng);
  int n_effects = 0;
  for (int i = 0; i < n_states; i++) {
    uintptr_t k =
        (uintptr_t)poly_map_get(capture->indices, poly_ptr_hash(states[i]), states[i], poly_ptr_eq);
    if (!mutable_state[i] || !k || capture->roots[k - 1].physical == states[i]->uop_physical)
      continue;
    /* RandMixin already connects counter updates to random values. Forcing
     * them into the entrypoint would replay lazy parameter initialization
     * after Model binding has cut that initializer out of the executable. */
    bool rng_counter = false;
    for (int d = 0; d <= POLY_DEVICE_DISK; d++)
      rng_counter |= rng[d] && rng[d]->counter == states[i];
    if (rng_counter) continue;
    logical[++n_effects] = states[i]->uop_logical;
    physical[n_effects] = states[i]->uop_physical;
    if (!logical[n_effects] || !physical[n_effects]) goto done;
  }
  for (int i = 0; i < n_outputs; i++) {
    if (!outputs[i] || outputs[i]->owner_ctx != ctx || !outputs[i]->uop_logical ||
        !outputs[i]->uop_physical)
      goto done;
    logical[0] = outputs[i]->uop_logical;
    physical[0] = outputs[i]->uop_physical;
    PolyUOp *l = n_effects ? poly_uop(
                                 ctx, POLY_OP_AFTER, logical[0]->dtype, logical, n_effects + 1,
                                 poly_arg_none()
                             )
                           : logical[0];
    PolyUOp *p = n_effects ? poly_uop(
                                 ctx, POLY_OP_AFTER, physical[0]->dtype, physical, n_effects + 1,
                                 poly_arg_none()
                             )
                           : physical[0];
    wrapped[i] =
        l && p ? poly_tensor_create_with_roots(ctx, l, p, POLY_TENSOR_VALUE, outputs[i]->device)
               : NULL;
    if (!wrapped[i]) goto done;
  }
  rc = 0;
done:
  if (rc) {
    capture->failed = true;
    for (int i = 0; i < n_outputs; i++) {
      poly_tensor_release(wrapped[i]);
      wrapped[i] = NULL;
    }
  }
  tensor_capture_restore(capture);
  free(logical);
  free(physical);
  return rc;
}

void poly_tensor_capture_end(PolyTensorCapture *capture) {
  if (!capture) return;
  PolyCtx *ctx = capture->ctx;
  tensor_capture_restore(capture);
  /* Stop journaling before releasing private RNG owners and saved roots. */
  ctx->tensor_capture = NULL;
  for (int i = 0; i < capture->n_bindings; i++) {
    poly_tensor_release(capture->bindings[i].source);
    poly_tensor_release(capture->bindings[i].bound);
  }
  free(capture->bindings);
  poly_tensor_manual_seed(ctx, (int64_t)capture->saved_seed);
  poly_map_destroy(ctx->rng_states);
  ctx->rng_states = capture->saved_rng;
  ctx->rng_device_count = capture->saved_device_count;
  for (int i = 0; i < capture->n_roots; i++) {
    poly_uop_release(ctx, capture->roots[i].logical);
    poly_uop_release(ctx, capture->roots[i].physical);
    poly_tensor_release(capture->roots[i].source);
  }
  poly_map_destroy(capture->indices);
  free(capture->roots);
  free(capture);
}

/* C argument validation for current RandMixin._rand
 * (mixin/rand.py:35-39, 48-59). */
static bool rng_rand_num(const int64_t *dims, int ndim, PolyDType dtype, uint64_t *num) {
  if (!poly_dtype_is_float(dtype) || ndim < 0 || ndim > POLY_MAX_DIMS || (ndim > 0 && !dims))
    return false;
  int64_t numel = poly_shape_numel_checked(dims, ndim);
  int itemsize = poly_dtype_itemsize(dtype);
  if (numel < 0 || itemsize <= 0 || (uint64_t)numel > (UINT64_MAX - 3) / (uint64_t)itemsize)
    return false;
  *num = ((uint64_t)numel * (uint64_t)itemsize + 3) / 4;
  return true;
}

/* Current RandMixin._rand: random_bits -> _bits_to_rand -> contiguous
 * (mixin/rand.py:35-39). */
static PolyTensor *rng_rand(
    PolyCtx *ctx,
    PolyTensor *key,
    PolyTensor *counter,
    const int64_t *dims,
    int ndim,
    PolyDType dtype,
    uint64_t num,
    int contiguous
) {
  PolyTensor *bits = rng_random_bits(ctx, key, counter, num);
  PolyTensor *out = bits ? rng_bits_to_rand(ctx, bits, dims, ndim, dtype) : NULL;
  return out && contiguous ? poly_tensor_contiguous(ctx, out) : out;
}

/* Current Tensor.rand combines Tensor._next_counter with RandMixin._rand
 * (tensor.py:643-653, mixin/rand.py:48-59). */
static PolyTensor *rng_tensor_rand_from_state(
    PolyCtx *ctx,
    PolyTensor *key,
    PolyTensor *counter_state,
    const int64_t *dims,
    int ndim,
    PolyDType dtype,
    int contiguous
) {
  uint64_t num = 0;
  if (!ctx || !key || !counter_state || !rng_rand_num(dims, ndim, dtype, &num)) return NULL;
  PolyTensor *counter = rng_advance_counter(ctx, counter_state, num);
  return counter ? rng_rand(ctx, key, counter, dims, ndim, dtype, num, contiguous) : NULL;
}

static PolyTensor *tensor_rand(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    PolyDType dtype,
    PolyDevice device,
    int contiguous,
    PolyRngDeviceState **out_state
) {
  if (out_state) *out_state = NULL;
  if (!ctx || !poly_device_can_execute(device)) return NULL;
  PolyRngDeviceState *state = rng_device_state(ctx, device);
  if (out_state) *out_state = state;
  return state ? rng_tensor_rand_from_state(
                     ctx, state->seed, state->counter, dims, ndim, dtype, contiguous
                 )
               : NULL;
}

PolyTensor *poly_tensor_rand(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    PolyDType dtype,
    PolyDevice device,
    int contiguous
) {
  uint64_t first_order = ctx ? ctx->next_tensor_order : 0;
  PolyRngDeviceState *state = NULL;
  PolyTensor *out = tensor_rand(ctx, dims, ndim, dtype, device, contiguous, &state);
  PolyTensor *keep[] = {
      out,
      state ? state->seed : NULL,
      state ? state->counter : NULL,
  };
  tensor_release_temporaries(ctx, first_order, keep, 3);
  return out;
}

/* Model capture extends RandMixin's concrete-size program to bounded shapes.
 * Counts, the Threefry split point and the counter increment all use the live
 * size, not its allocation capacity. One draw is limited to a uint32 chunk;
 * ordinary eager rand keeps the pinned concrete/multi-chunk implementation. */
PolyTensor *poly_tensor_rand_like_dtype(
    PolyCtx *ctx,
    PolyTensor *like,
    PolyDType dtype,
    int contiguous
) {
  if (!ctx || !like || like->owner_ctx != ctx || !like->uop_physical) return NULL;
  int ndim = poly_uop_ndim(ctx, like->uop_physical);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *dims[POLY_MAX_DIMS], *numel = poly_uop_const_int(ctx, 1);
  int64_t concrete[POLY_MAX_DIMS];
  bool symbolic = false;
  for (int i = 0; i < ndim; i++) {
    dims[i] = poly_uop_shape_dim(ctx, like->uop_physical, i);
    if (!dims[i]) return NULL;
    symbolic |= poly_uop_const_i64(dims[i], &concrete[i]) != 0;
    numel = poly_uop_mul(ctx, numel, dims[i]);
  }
  PolyDevice device = like->device;
  if (device == POLY_DEVICE_AUTO) device = poly_ctx_get_preferred_device(ctx);
  if (device == POLY_DEVICE_AUTO) device = poly_device_default();
  if (!symbolic) return poly_tensor_rand(ctx, concrete, ndim, dtype, device, contiguous);
  if (!ctx->tensor_capture) {
    fprintf(stderr, "poly_tensor_rand_like_dtype: symbolic random shapes require Model capture\n");
    return NULL;
  }
  if (!poly_dtype_is_float(dtype)) {
    fprintf(
        stderr, "poly_tensor_rand_like_dtype: random generation requires a floating-point dtype\n"
    );
    return NULL;
  }
  int itemsize = poly_dtype_itemsize(dtype);
  int64_t lo, hi;
  poly_uop_minmax(ctx, numel, &lo, &hi);
  if (lo < 1) {
    fprintf(stderr, "poly_tensor_rand_like_dtype: symbolic random extents must be positive\n");
    return NULL;
  }
  if (itemsize <= 0 || hi > (int64_t)UINT32_MAX * 4 / itemsize) {
    fprintf(stderr, "poly_tensor_rand_like_dtype: symbolic random draw exceeds one uint32 chunk\n");
    return NULL;
  }
  /* Shape expressions use index floor division, as Python's ceildiv does.
   * Integer ALU division hides divisibility from unequal-width bitcast views. */
  PolyUOp *num = poly_uop_alu2(
      ctx, POLY_OP_FLOORDIV,
      poly_uop_add(
          ctx, poly_uop_mul(ctx, numel, poly_uop_const_int(ctx, itemsize)),
          poly_uop_const_int(ctx, 3)
      ),
      poly_uop_const_int(ctx, 4)
  );
  PolyUOp *half = poly_uop_alu2(
      ctx, POLY_OP_FLOORDIV, poly_uop_add(ctx, num, poly_uop_const_int(ctx, 1)),
      poly_uop_const_int(ctx, 2)
  );
  uint64_t first_order = ctx->next_tensor_order;
  PolyRngDeviceState *state = rng_device_state(ctx, device);
  PolyTensor *out = NULL;
  if (!state) goto done;
  PolyTensor *increment = rng_tensor_result(ctx, num, num, device);
  PolyTensor *counter =
      increment ? rng_advance_counter_parts(ctx, state->counter, increment, rng_weakint(ctx, 0))
                : NULL;
  PolyTensor *low = counter ? rng_getitem_1d(ctx, counter, 0, 1, false) : NULL;
  PolyTensor *high = counter ? rng_getitem_1d(ctx, counter, 1, 2, false) : NULL;
  PolyTensor *key = low && high ? rng_threefry_random_bits(ctx, state->seed, low, high) : NULL;
  int64_t half_lo, half_hi;
  poly_uop_minmax(ctx, half, &half_lo, &half_hi);
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *range = poly_uop_arange_int_dtype(ctx, 0, half_hi, 1, POLY_UINT32);
  range = range ? poly_uop_shrink_symbolic(ctx, range, &zero, &half, 1) : NULL;
  PolyTensor *counts0 = range ? rng_tensor_result(ctx, range, range, device) : NULL;
  PolyTensor *split = rng_tensor_result(ctx, half, half, device);
  PolyTensor *counts1 =
      counts0 && split ? poly_tensor_alu2(ctx, POLY_OP_ADD, counts0, split) : NULL;
  PolyTensor *bits = key && counts1 ? rng_threefry_random_bits(ctx, key, counts0, counts1) : NULL;
  bits = bits ? poly_tensor_shrink_uop(ctx, bits, &zero, &num, 1) : NULL;
  PolyTensor *values = bits ? rng_bits_to_one_two(ctx, bits, dtype) : NULL;
  values = values ? poly_tensor_shrink_uop(ctx, values, &zero, &numel, 1) : NULL;
  values = values ? poly_tensor_alu2(ctx, POLY_OP_SUB, values, rng_weakint(ctx, 1)) : NULL;
  out = values ? poly_tensor_reshape_uop(ctx, values, dims, ndim) : NULL;
  if (out && contiguous) out = poly_tensor_contiguous(ctx, out);
done:;
  PolyTensor *keep[] = {out, state ? state->seed : NULL, state ? state->counter : NULL};
  tensor_release_temporaries(ctx, first_order, keep, 3);
  return out;
}

/* Current RandMixin.randn_like Box-Muller composition
 * (mixin/rand.py:81-93). `src` has shape `(2, *dims)`. */
static PolyTensor *rng_randn_like(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *dims,
    int ndim,
    PolyDType dtype
) {
  if (!src) return NULL;
  int64_t pairs[POLY_MAX_DIMS][2];
  pairs[0][0] = 0;
  pairs[0][1] = 1;
  for (int i = 0; i < ndim; i++) {
    pairs[i + 1][0] = 0;
    pairs[i + 1][1] = dims[i];
  }
  PolyTensor *src0 = poly_tensor_shrink(ctx, src, pairs, ndim + 1);
  src0 = src0 ? poly_tensor_reshape(ctx, src0, (int64_t *)dims, ndim) : NULL;
  pairs[0][0] = 1;
  pairs[0][1] = 2;
  PolyTensor *src1 = poly_tensor_shrink(ctx, src, pairs, ndim + 1);
  src1 = src1 ? poly_tensor_reshape(ctx, src1, (int64_t *)dims, ndim) : NULL;
  PolyTensor *two_pi = rng_weakfloat(ctx, 2.0 * M_PI);
  PolyTensor *angle = src0 && two_pi ? poly_tensor_alu2(ctx, POLY_OP_MUL, src0, two_pi) : NULL;
  PolyTensor *cosine = angle ? poly_tensor_cos(ctx, angle) : NULL;
  PolyTensor *one = rng_weakfloat(ctx, 1.0);
  PolyTensor *one_minus = one && src1 ? poly_tensor_alu2(ctx, POLY_OP_SUB, one, src1) : NULL;
  PolyTensor *logged = one_minus ? poly_tensor_log(ctx, one_minus) : NULL;
  PolyTensor *minus_two = rng_weakint(ctx, -2);
  PolyTensor *scaled =
      logged && minus_two ? poly_tensor_alu2(ctx, POLY_OP_MUL, logged, minus_two) : NULL;
  PolyTensor *radius = scaled ? poly_tensor_alu1(ctx, POLY_OP_SQRT, scaled) : NULL;
  PolyTensor *normal = cosine && radius ? poly_tensor_alu2(ctx, POLY_OP_MUL, cosine, radius) : NULL;
  return normal ? poly_tensor_cast(ctx, normal, dtype) : NULL;
}

PolyTensor *poly_tensor_randn(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    PolyDType dtype,
    PolyDevice device
) {
  if (!ctx || poly_dtype_eq(dtype, POLY_VOID) || ndim < 0 || ndim >= POLY_MAX_DIMS ||
      (ndim > 0 && !dims))
    return NULL;
  uint64_t first_order = ctx->next_tensor_order;
  int64_t stacked_shape[POLY_MAX_DIMS];
  stacked_shape[0] = 2;
  for (int i = 0; i < ndim; i++)
    stacked_shape[i + 1] = dims[i];
  /* Current randn_like composes one rand graph in the same Python call scope.
   * Retire that complete scope below; invoking the public owner-closing rand
   * wrapper here would release nested source owners twice. */
  PolyTensor *src = tensor_rand(ctx, stacked_shape, ndim + 1, POLY_FLOAT32, device, 1, NULL);
  PolyTensor *out = src ? rng_randn_like(ctx, src, dims, ndim, dtype) : NULL;
  PolyRngDeviceState *state = rng_device_state(ctx, device);
  PolyTensor *keep[] = {
      out,
      state ? state->seed : NULL,
      state ? state->counter : NULL,
  };
  tensor_release_temporaries(ctx, first_order, keep, 3);
  return out;
}

/* Explicit-seed C adaptation of Tensor._next_counter. The local key/counter
 * are storage-backed, but are not registered in ctx's advancing RNG stream. */
static PolyTensor *rng_tensor_rand_from_seed(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    uint64_t seed,
    PolyDType dtype,
    int contiguous
) {
  if (!ctx) return NULL;
  PolyDevice device = poly_ctx_get_preferred_device(ctx);
  if (!poly_device_can_execute(device)) device = poly_device_default();
  PolyTensor *key = rng_tensor_from_words(ctx, rng_device_seed_low32(0), (uint32_t)seed, device);
  PolyTensor *counter = rng_tensor_from_words(ctx, 0, 0, device);
  return key && counter
             ? rng_tensor_rand_from_state(ctx, key, counter, shape, ndim, dtype, contiguous)
             : NULL;
}

PolyUOp *poly_uop_rand_dtype(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    uint64_t seed,
    PolyDType supplied_dtype
) {
  PolyDType dtype = supplied_dtype;
  if (!poly_dtype_is_float(dtype)) return NULL;
  uint64_t first_order = ctx ? ctx->next_tensor_order : 0;
  PolyTensor *out = rng_tensor_rand_from_seed(ctx, shape, ndim, seed, dtype, 1);
  PolyUOp *root = out ? out->uop_physical : NULL;
  tensor_release_temporaries(ctx, first_order, NULL, 0);
  return root;
}

PolyUOp *poly_uop_rand(PolyCtx *ctx, const int64_t *shape, int ndim, uint64_t seed) {
  return poly_uop_rand_dtype(ctx, shape, ndim, seed, poly_dtype_strong(POLY_WEAKFLOAT));
}

PolyUOp *poly_uop_randn_dtype(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    uint64_t seed,
    PolyDType supplied_dtype
) {
  PolyDType dtype = supplied_dtype;
  if (poly_dtype_eq(dtype, POLY_VOID) || ndim < 0 || ndim >= POLY_MAX_DIMS || (ndim > 0 && !shape))
    return NULL;
  uint64_t first_order = ctx ? ctx->next_tensor_order : 0;
  int64_t stacked_shape[POLY_MAX_DIMS];
  stacked_shape[0] = 2;
  for (int i = 0; i < ndim; i++)
    stacked_shape[i + 1] = shape[i];
  PolyTensor *src = rng_tensor_rand_from_seed(ctx, stacked_shape, ndim + 1, seed, POLY_FLOAT32, 1);
  PolyTensor *out = src ? rng_randn_like(ctx, src, shape, ndim, dtype) : NULL;
  PolyUOp *root = out ? out->uop_physical : NULL;
  tensor_release_temporaries(ctx, first_order, NULL, 0);
  return root;
}

PolyUOp *poly_uop_randn(PolyCtx *ctx, const int64_t *shape, int ndim, uint64_t seed) {
  return poly_uop_randn_dtype(ctx, shape, ndim, seed, poly_dtype_strong(POLY_WEAKFLOAT));
}

static PolyUOp *poly_transpose_last2(PolyCtx *ctx, PolyUOp *x);

static PolyDType poly_linalg_compute_dtype(PolyUOp *a, PolyUOp *b) {
  /* Existing solve/Cholesky/least-squares precision policy, not an untyped
   * factory default. These extensions have no OpMixin counterpart; QR below
   * follows the pinned composition and does not use this compute policy. */
  PolyDType adt = a ? a->dtype : POLY_FLOAT32;
  PolyDType bdt = b ? b->dtype : POLY_FLOAT32;
  return (poly_dtype_eq(adt, POLY_FLOAT64) || poly_dtype_eq(bdt, POLY_FLOAT64)) ? POLY_FLOAT64
                                                                                : POLY_FLOAT32;
}

static PolyUOp *poly_linalg_cast_compute(PolyCtx *ctx, PolyUOp *x, PolyDType compute_dt) {
  if (!x) return NULL;
  PolyDType dt = x->dtype;
  if (poly_dtype_eq(dt, compute_dt)) return x;
  return poly_uop_cast(ctx, x, compute_dt);
}

static PolyUOp *poly_linalg_full(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    PolyDType dt,
    double value
) {
  return poly_full_from_scalar(ctx, shape, ndim, poly_uop_const_typed(ctx, dt, value));
}

static PolyUOp *poly_linalg_row_mask(PolyCtx *ctx, int ndim, int64_t n, int row_axis, int64_t row) {
  if (!ctx || ndim < 1 || ndim > POLY_MAX_DIMS || row_axis < 0 || row_axis >= ndim) return NULL;
  int64_t mask_shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    mask_shape[i] = 1;
  mask_shape[row_axis] = n;
  PolyUOp *idx = poly_uop_arange_int_dtype(ctx, 0, n, 1, POLY_INT32);
  if (!idx) return NULL;
  idx = poly_uop_reshape(ctx, idx, mask_shape, ndim);
  return poly_uop_eq(ctx, idx, poly_uop_const_exact_int(ctx, POLY_INT32, row));
}

static PolyUOp *poly_linalg_col_mask(PolyCtx *ctx, int ndim, int64_t n, int col_axis, int64_t col) {
  return poly_linalg_row_mask(ctx, ndim, n, col_axis, col);
}

static PolyUOp *poly_linalg_slice_last2(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t row0,
    int64_t row1,
    int64_t col0,
    int64_t col1
);

static PolyUOp *poly_linalg_slice_last2(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t row0,
    int64_t row1,
    int64_t col0,
    int64_t col1
) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2) return NULL;
  if (row0 < 0 || row1 < row0 || row1 > shape[ndim - 2]) return NULL;
  if (col0 < 0 || col1 < col0 || col1 > shape[ndim - 1]) return NULL;
  PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    starts[i] = broadcast_shape_const(ctx, 0);
    sizes[i] = poly_uop_shape_dim(ctx, x, i);
  }
  starts[ndim - 2] = broadcast_shape_const(ctx, row0);
  sizes[ndim - 2] = broadcast_shape_const(ctx, row1 - row0);
  starts[ndim - 1] = broadcast_shape_const(ctx, col0);
  sizes[ndim - 1] = broadcast_shape_const(ctx, col1 - col0);
  return poly_uop_shrink_symbolic(ctx, x, starts, sizes, ndim);
}

/* Batch dimensions and RHS columns may be symbolic. Matrix orders remain
 * static because the substitution/elimination algorithms unroll their rows. */
static PolyUOp *poly_linalg_broadcast_last(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp **batch,
    int batch_ndim,
    int tail_ndim
) {
  int ndim = poly_uop_ndim(ctx, x), out_ndim = batch_ndim + tail_ndim;
  if (ndim < tail_ndim || ndim > out_ndim || out_ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *view[POLY_MAX_DIMS], *out[POLY_MAX_DIMS];
  for (int i = 0; i < out_ndim; i++) {
    view[i] = i < out_ndim - ndim ? broadcast_shape_const(ctx, 1)
                                  : poly_uop_shape_dim(ctx, x, i - (out_ndim - ndim));
    out[i] = i < batch_ndim ? batch[i] : view[i];
  }
  PolyUOp *r = ndim == out_ndim ? x : poly_uop_reshape_symbolic(ctx, x, view, out_ndim);
  return r ? poly_uop_expand_symbolic(ctx, r, out, out_ndim) : NULL;
}

static bool poly_linalg_prepare_system_inputs(
    PolyCtx *ctx,
    PolyUOp **a_io,
    PolyUOp **b_io,
    int64_t rhs_rows,
    int64_t solution_rows,
    bool *vector_rhs,
    PolyUOp **vector_out_shape,
    int *vector_out_ndim
) {
  if (!ctx || !a_io || !b_io || !*a_io || !*b_io || !vector_rhs || !vector_out_shape ||
      !vector_out_ndim)
    return false;
  int an = poly_uop_ndim(ctx, *a_io), bn = poly_uop_ndim(ctx, *b_io);
  if (an < 2 || bn < 1 || an > POLY_MAX_DIMS || bn > POLY_MAX_DIMS) return false;
  PolyUOp *rows = broadcast_shape_const(ctx, rhs_rows);
  PolyUOp *cols = broadcast_shape_const(ctx, solution_rows);
  PolyUOp *one = broadcast_shape_const(ctx, 1);
  if (!broadcast_dim_equal(poly_uop_shape_dim(ctx, *a_io, an - 2), rows) ||
      !broadcast_dim_equal(poly_uop_shape_dim(ctx, *a_io, an - 1), cols))
    return false;
  bool can_vector = broadcast_dim_equal(poly_uop_shape_dim(ctx, *b_io, bn - 1), rows);
  int64_t lo, hi;
  poly_uop_minmax(ctx, poly_uop_shape_dim(ctx, *b_io, bn - 1), &lo, &hi);
  bool can_matrix =
      bn >= 2 && lo > 0 && broadcast_dim_equal(poly_uop_shape_dim(ctx, *b_io, bn - 2), rows);
  bool as_vector = can_vector && !(can_matrix && bn >= an);
  if (!as_vector && !can_matrix) return false;
  int ab = an - 2, bb = bn - (as_vector ? 1 : 2), nb = ab > bb ? ab : bb;
  if (nb + 2 > POLY_MAX_DIMS) return false;
  PolyUOp *batch[POLY_MAX_DIMS];
  for (int i = 0; i < nb; i++) {
    PolyUOp *ad = i < nb - ab ? one : poly_uop_shape_dim(ctx, *a_io, i - (nb - ab));
    PolyUOp *bd = i < nb - bb ? one : poly_uop_shape_dim(ctx, *b_io, i - (nb - bb));
    if (broadcast_dim_equal(ad, bd) || broadcast_dim_equal(bd, one))
      batch[i] = ad;
    else if (broadcast_dim_equal(ad, one))
      batch[i] = bd;
    else
      return false;
  }
  PolyUOp *a = poly_linalg_broadcast_last(ctx, *a_io, batch, nb, 2);
  PolyUOp *b = poly_linalg_broadcast_last(ctx, *b_io, batch, nb, as_vector ? 1 : 2);
  if (as_vector && b) b = poly_unsqueeze_axis(ctx, b, -1);
  if (!a || !b) return false;
  *vector_rhs = as_vector;
  *vector_out_ndim = as_vector ? nb + 1 : 0;
  if (as_vector) {
    for (int i = 0; i < nb; i++)
      vector_out_shape[i] = batch[i];
    vector_out_shape[nb] = cols;
  }
  *a_io = a;
  *b_io = b;
  return true;
}

PolyUOp *poly_uop_triangular_solve(
    PolyCtx *ctx,
    PolyUOp *a,
    PolyUOp *b,
    int upper,
    int transpose_a,
    int unit_diagonal
) {
  if (!ctx || !a || !b) return NULL;

  int64_t a_shape[POLY_MAX_DIMS], b_shape[POLY_MAX_DIMS];
  int a_ndim = uop_shape(ctx, a, a_shape);
  int b_ndim = uop_shape(ctx, b, b_shape);
  if (a_ndim < 2 || b_ndim < 1 || a_ndim > POLY_MAX_DIMS || b_ndim > POLY_MAX_DIMS) return NULL;
  int64_t n = a_shape[a_ndim - 1];
  if (n <= 0 || a_shape[a_ndim - 2] != n) return NULL;

  bool vector_rhs = false;
  PolyUOp *vector_out_shape[POLY_MAX_DIMS];
  int vector_out_ndim = 0;
  if (!poly_linalg_prepare_system_inputs(
          ctx, &a, &b, n, n, &vector_rhs, vector_out_shape, &vector_out_ndim
      ))
    return NULL;
  int solve_ndim = poly_uop_ndim(ctx, b);
  if (solve_ndim < 2) return NULL;

  PolyDType compute_dt = poly_linalg_compute_dtype(a, b);
  a = poly_linalg_cast_compute(ctx, a, compute_dt);
  b = poly_linalg_cast_compute(ctx, b, compute_dt);
  if (!a || !b) return NULL;

  if (transpose_a) {
    a = poly_transpose_last2(ctx, a);
    upper = !upper;
    if (!a) return NULL;
  }

  PolyUOp *zero = poly_uop_const_typed(ctx, compute_dt, 0.0);
  PolyUOp *solve_shape[POLY_MAX_DIMS], *ones[POLY_MAX_DIMS];
  for (int i = 0; i < solve_ndim; i++) {
    solve_shape[i] = poly_uop_shape_dim(ctx, b, i);
    ones[i] = broadcast_shape_const(ctx, 1);
  }
  PolyUOp *x = poly_uop_expand_symbolic(
      ctx, poly_uop_reshape_symbolic(ctx, zero, ones, solve_ndim), solve_shape, solve_ndim
  );
  if (!x || !zero) return NULL;

  int row_axis = solve_ndim - 2;
  for (int64_t step = 0; step < n; step++) {
    int64_t i = upper ? (n - 1 - step) : step;
    PolyUOp *row_mask = poly_linalg_row_mask(ctx, solve_ndim, n, row_axis, i);
    PolyUOp *b_row_full = poly_uop_where(ctx, row_mask, b, zero);
    PolyUOp *b_i = poly_uop_sum_reduce(ctx, b_row_full, row_axis, 1);
    PolyUOp *a_row = poly_linalg_slice_last2(ctx, a, i, i + 1, 0, n);
    PolyUOp *a_row_t = poly_transpose_last2(ctx, a_row);
    PolyUOp *known = poly_uop_sum_reduce(ctx, poly_uop_mul(ctx, a_row_t, x), row_axis, 1);
    PolyUOp *xi = poly_uop_sub(ctx, b_i, known);
    if (!unit_diagonal) {
      PolyUOp *diag = poly_linalg_slice_last2(ctx, a, i, i + 1, i, i + 1);
      xi = poly_uop_div(ctx, xi, diag);
    }
    x = poly_uop_where(ctx, row_mask, xi, x);
    if (!x) return NULL;
  }

  if (vector_rhs) return poly_uop_reshape_symbolic(ctx, x, vector_out_shape, vector_out_ndim);
  return x;
}

PolyUOp *poly_uop_cholesky(PolyCtx *ctx, PolyUOp *x, int upper) {
  if (!ctx || !x) return NULL;
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2 || ndim > POLY_MAX_DIMS) return NULL;
  int64_t n = shape[ndim - 1];
  if (n <= 0 || shape[ndim - 2] != n) return NULL;

  PolyDType compute_dt = poly_linalg_compute_dtype(x, NULL);
  x = poly_linalg_cast_compute(ctx, x, compute_dt);
  if (!x) return NULL;

  PolyUOp *l = poly_linalg_full(ctx, shape, ndim, compute_dt, 0.0);
  PolyUOp *zero = poly_uop_const_typed(ctx, compute_dt, 0.0);
  int64_t index_shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    index_shape[i] = 1;
  index_shape[ndim - 2] = n;
  PolyUOp *rows =
      poly_uop_reshape(ctx, poly_uop_arange_int_dtype(ctx, 0, n, 1, POLY_INT32), index_shape, ndim);
  if (!l || !zero || !rows) return NULL;

  /* All rows in a column share one dot-product reduction. Only the lower
   * triangle is authoritative, including when the unused upper input is NaN. */
  for (int64_t j = 0; j < n; j++) {
    PolyUOp *index = poly_uop_const_exact_int(ctx, POLY_INT32, j);
    PolyUOp *active = poly_uop_ge(ctx, rows, index);
    PolyUOp *diagonal = poly_uop_eq(ctx, rows, index);
    PolyUOp *column_mask = poly_linalg_col_mask(ctx, ndim, n, ndim - 1, j);
    PolyUOp *column = poly_linalg_slice_last2(ctx, x, 0, n, j, j + 1);
    column = poly_uop_where(ctx, active, column, zero);
    PolyUOp *row = poly_linalg_slice_last2(ctx, l, j, j + 1, 0, n);
    PolyUOp *known = poly_uop_sum_reduce(ctx, poly_uop_mul(ctx, l, row), ndim - 1, 1);
    PolyUOp *residual = poly_uop_sub(ctx, column, known);
    PolyUOp *diag = poly_linalg_slice_last2(ctx, residual, j, j + 1, 0, 1);
    diag = poly_uop_alu1(ctx, POLY_OP_SQRT, diag);
    PolyUOp *value = poly_uop_where(ctx, diagonal, diag, poly_uop_div(ctx, residual, diag));
    value = poly_uop_where(ctx, active, value, zero);
    l = poly_uop_where(ctx, column_mask, value, l);
    if (!l) return NULL;
  }
  return upper ? poly_transpose_last2(ctx, l) : l;
}

PolyUOp *poly_uop_cholesky_solve(PolyCtx *ctx, PolyUOp *chol, PolyUOp *b, int upper) {
  if (!ctx || !chol || !b) return NULL;
  if (upper) {
    PolyUOp *y = poly_uop_triangular_solve(ctx, chol, b, 1, 1, 0);
    if (!y) return NULL;
    y = poly_uop_contiguous(ctx, y);
    if (!y) return NULL;
    return poly_uop_triangular_solve(ctx, chol, y, 1, 0, 0);
  }
  PolyUOp *y = poly_uop_triangular_solve(ctx, chol, b, 0, 0, 0);
  if (!y) return NULL;
  y = poly_uop_contiguous(ctx, y);
  if (!y) return NULL;
  return poly_uop_triangular_solve(ctx, chol, y, 0, 1, 0);
}

/* Reductions */

static PolyUOp *reduce_axes_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyOps op,
    int64_t *axes,
    int n_axes,
    bool keepdim
);

/* Current ReduceMixin.sum casts to sum_acc_dtype, lets UOp._rop remove the
 * reduced prefix, reshapes to singleton dimensions only for keepdim, then
 * casts half/bfloat results back (mixin/reduce.py:13-23,
 * dtype.py:274-278). Keep this root-level spelling reusable by the raw
 * one-axis API and the Tensor-handle boundary. */
static PolyUOp *sum_axes_root_dtype(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    const PolyDType *dtype
) {
  if (!ctx || !x || n_axes < 0 || n_axes > POLY_MAX_DIMS || (n_axes > 0 && !axes)) return NULL;
  PolyDType input_dt = x->dtype;
  PolyDType acc_dt;
  if (dtype) {
    acc_dt = *dtype;
  } else if (!poly_sum_acc_dtype(input_dt, &acc_dt))
    return NULL;
  PolyUOp *acc_x = poly_dtype_eq(input_dt, acc_dt) ? x : poly_uop_cast(ctx, x, acc_dt);
  if (!acc_x) return NULL;

  PolyUOp *reduced = reduce_axes_root(ctx, acc_x, POLY_OP_ADD, axes, n_axes, keepdim);
  if (!dtype && reduced && poly_dtype_is_float(input_dt) && !poly_dtype_eq(input_dt, acc_dt))
    reduced = poly_uop_cast(ctx, reduced, input_dt);
  return reduced;
}

static PolyUOp *sum_axes_root(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim) {
  return sum_axes_root_dtype(ctx, x, axes, n_axes, keepdim, NULL);
}

/* Current ReduceMixin._reduce adds the public keepdim reshape after UOp._rop
 * has removed the actual reduced prefix (mixin/reduce.py:13-17). */
static PolyUOp *reduce_axes_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyOps op,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  if (!ctx || !x || n_axes < 0 || n_axes > POLY_MAX_DIMS || (n_axes > 0 && !axes)) return NULL;
  int64_t normalized[POLY_MAX_DIMS];
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 0) return NULL;
  int rank = ndim > 0 ? ndim : 1;
  for (int i = 0; i < n_axes; i++) {
    int64_t axis = axes[i] < 0 ? axes[i] + rank : axes[i];
    if (axis < 0 || axis >= rank) return NULL;
    normalized[i] = axis;
  }
  if (ndim == 0) n_axes = 0;

  PolyUOp *reduced = poly_uop_reduce_axis(ctx, op, x, normalized, n_axes);
  if (!reduced) return NULL;
  if (keepdim && n_axes > 0) {
    PolyUOp *out_shape[POLY_MAX_DIMS];
    for (int i = 0; i < ndim; i++) {
      bool reduced_axis = false;
      for (int j = 0; j < n_axes; j++)
        if (normalized[j] == i) {
          reduced_axis = true;
          break;
        }
      out_shape[i] = reduced_axis ? poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1))
                                  : poly_uop_shape_dim(ctx, x, i);
      if (!out_shape[i]) return NULL;
    }
    reduced = poly_uop_reshape_symbolic(ctx, reduced, out_shape, ndim);
  }
  return reduced;
}

static PolyUOp *max_axes_root(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim) {
  return reduce_axes_root(ctx, x, POLY_OP_MAX, axes, n_axes, keepdim);
}

PolyUOp *poly_uop_sum_reduce(PolyCtx *ctx, PolyUOp *x, int axis, int keepdim) {
  int64_t axis64 = axis;
  return sum_axes_root(ctx, x, &axis64, 1, keepdim != 0);
}

PolyUOp *poly_uop_max_reduce(PolyCtx *ctx, PolyUOp *x, int axis, int keepdim) {
  int64_t axis64 = axis;
  return max_axes_root(ctx, x, &axis64, 1, keepdim != 0);
}

/* Tensor.mean (mixin/op.py): sum in the accumulator dtype, true division,
 * then cast back to the public dtype. Used by raw C composites too. */
PolyUOp *poly_uop_mean_axes(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim) {
  if (!ctx || !x || n_axes < 0 || n_axes > POLY_MAX_DIMS || (n_axes && !axes)) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 0) return NULL;
  PolyUOp *count = poly_uop_const_int(ctx, 1);
  for (int i = 0; i < n_axes; i++) {
    int64_t axis = axes[i] < 0 ? axes[i] + ndim : axes[i];
    if (axis < 0 || axis >= ndim) return NULL;
    PolyUOp *dim = poly_uop_shape_dim(ctx, x, (int)axis);
    if (!count || !dim) return NULL;
    int64_t n, d;
    if (poly_uop_const_i64(count, &n) == 0 && poly_uop_const_i64(dim, &d) == 0) {
      if (n < 0 || d < 0 || (d && n > INT64_MAX / d)) return NULL;
      count = poly_uop_const_int(ctx, n * d);
    } else {
      /* Tensor.mean divides by the actual reduced extents, not the
       * maximum storage allocation of a bound dimension. */
      count = poly_uop_mul(ctx, count, dim);
    }
  }
  if (!count) return NULL;
  PolyDType acc;
  if (!poly_sum_acc_dtype(x->dtype, &acc)) return NULL;
  PolyUOp *sum = sum_axes_root(ctx, poly_uop_cast(ctx, x, acc), axes, n_axes, keepdim);
  PolyUOp *mean = poly_uop_div(ctx, sum, count);
  /* Pinned mean's integer output is explicitly float32, unlike sqrt/div's
   * configured least_upper_float intermediate. */
  return poly_uop_cast(ctx, mean, poly_dtype_is_float(x->dtype) ? x->dtype : POLY_FLOAT32);
}

PolyUOp *poly_uop_mean_reduce(PolyCtx *ctx, PolyUOp *x, int axis, int keepdim) {
  int64_t a = axis;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim == 0 && (axis == 0 || axis == -1))
    return poly_uop_mean_axes(ctx, x, NULL, 0, keepdim != 0);
  return poly_uop_mean_axes(ctx, x, &a, 1, keepdim != 0);
}

PolyUOp *poly_uop_var_axes(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    PolyUOp *correction
) {
  if (!ctx || !x || !correction || n_axes < 0 || n_axes > POLY_MAX_DIMS || (n_axes && !axes))
    return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 0) return NULL;
  PolyUOp *count = poly_uop_const_int(ctx, 1);
  bool seen[POLY_MAX_DIMS] = {false};
  for (int i = 0; i < n_axes; i++) {
    int64_t axis = axes[i] < 0 ? axes[i] + ndim : axes[i];
    if (axis < 0 || axis >= ndim || seen[axis]) return NULL;
    seen[axis] = true;
    PolyUOp *dim = poly_uop_shape_dim(ctx, x, (int)axis);
    int64_t n, d;
    if (!count || !dim) return NULL;
    if (poly_uop_const_i64(count, &n) == 0 && poly_uop_const_i64(dim, &d) == 0) {
      if (n < 0 || d < 0 || (d && n > INT64_MAX / d)) return NULL;
      count = poly_uop_const_int(ctx, n * d);
    } else
      count = poly_uop_mul(ctx, count, dim);
  }
  /* Upstream #18150: integer inputs produce floating squared deviations.
   * Keep the scalar denominator scalar, including zero for excessive correction. */
  PolyUOp *diff = poly_uop_sub(ctx, x, poly_uop_mean_axes(ctx, x, axes, n_axes, true));
  PolyUOp *squares = diff ? poly_uop_mul(ctx, diff, diff) : NULL;
  PolyDType acc;
  if (!squares || !poly_sum_acc_dtype(squares->dtype, &acc)) return NULL;
  PolyUOp *numerator = sum_axes_root(ctx, poly_uop_cast(ctx, squares, acc), axes, n_axes, keepdim);
  PolyUOp *denominator;
  int64_t n;
  if (poly_uop_const_i64(count, &n) == 0 && correction->op == POLY_OP_CONST &&
      poly_dtype_is_weak(correction->dtype) && correction->arg.kind == POLY_ARG_INT) {
    int64_t c = correction->arg.i;
    if (c < 0 && n > INT64_MAX + c) return NULL;
    denominator = poly_uop_const_int(ctx, c >= n ? 0 : n - c);
  } else if (poly_uop_const_i64(count, &n) == 0 && correction->op == POLY_OP_CONST &&
             poly_dtype_is_weak(correction->dtype) && correction->arg.kind == POLY_ARG_FLOAT) {
    double value = (double)n - correction->arg.f;
    denominator = poly_uop_const_float(ctx, value < 0 ? 0 : value);
  } else {
    denominator =
        poly_uop_maximum(ctx, poly_uop_sub(ctx, count, correction), poly_uop_const_int(ctx, 0));
    /* smax simplifies shape arithmetic in the pin; Tensor-valued corrections
     * retain ordinary Tensor composition instead. */
    if (poly_dtype_is_weak(correction->dtype))
      denominator = poly_graph_rewrite(ctx, denominator, poly_symbolic());
  }
  PolyUOp *result = poly_uop_div(ctx, numerator, denominator);
  return result
             ? poly_uop_cast(ctx, result, poly_dtype_is_float(x->dtype) ? x->dtype : POLY_FLOAT32)
             : NULL;
}

PolyUOp *poly_uop_var_reduce(PolyCtx *ctx, PolyUOp *x, int axis, int keepdim, int correction) {
  int64_t a = axis;
  int ndim = poly_uop_ndim(ctx, x);
  int n_axes = ndim == 0 && (axis == 0 || axis == -1) ? 0 : 1;
  return poly_uop_var_axes(ctx, x, &a, n_axes, keepdim != 0, poly_uop_const_int(ctx, correction));
}

PolyUOp *poly_uop_logsumexp(PolyCtx *ctx, PolyUOp *x, int axis, int keepdim) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim;
  ndim = uop_shape(ctx, x, shape);
  if (ndim < 0) return NULL;
  if (axis < 0) axis += ndim;
  PolyUOp *x_view = reshape_logical_input(ctx, x, shape, ndim);
  if (!x_view) return NULL;
  int64_t keep_shape[POLY_MAX_DIMS];
  int keep_ndim = 0;
  PolyUOp *m = do_reduce(ctx, POLY_OP_MAX, x_view, shape, ndim, axis, 1, keep_shape, &keep_ndim);
  PolyUOp *shifted = poly_uop_sub(ctx, x_view, m);
  PolyUOp *e = poly_uop_exp(ctx, shifted);
  PolyUOp *s = do_reduce(ctx, POLY_OP_ADD, e, shape, ndim, axis, 1, keep_shape, &keep_ndim);
  PolyUOp *lse_keep = poly_uop_add(ctx, poly_uop_log(ctx, s), m);
  if (keepdim) return lse_keep;

  int64_t final_shape[POLY_MAX_DIMS];
  int fn = 0;
  for (int i = 0; i < ndim; i++) {
    if (i == axis) continue;
    final_shape[fn++] = shape[i];
  }
  if (fn == 0) return poly_uop_reshape(ctx, lse_keep, NULL, 0);
  return poly_uop_reshape(ctx, lse_keep, final_shape, fn);
}

/* Matmul */

PolyUOp *poly_uop_dot_dtype(PolyCtx *ctx, PolyUOp *x, PolyUOp *w, const PolyDType *dtype) {
  if (!ctx || !x || !w) return NULL;
  int x_ndim = poly_uop_ndim(ctx, x);
  int w_ndim = poly_uop_ndim(ctx, w);
  if (x_ndim < 1 || w_ndim < 1 || x_ndim > POLY_MAX_DIMS || w_ndim > POLY_MAX_DIMS) return NULL;

  PolyUOp *x_shape[POLY_MAX_DIMS], *w_shape[POLY_MAX_DIMS];
  for (int i = 0; i < x_ndim; i++) {
    x_shape[i] = poly_uop_shape_dim(ctx, x, i);
    if (!x_shape[i]) return NULL;
  }
  for (int i = 0; i < w_ndim; i++) {
    w_shape[i] = poly_uop_shape_dim(ctx, w, i);
    if (!w_shape[i]) return NULL;
  }

  int axis_w = w_ndim - (w_ndim >= 2 ? 2 : 1);
  PolyUOp *K = x_shape[x_ndim - 1];
  if (!broadcast_dim_equal(K, w_shape[axis_w])) return NULL;

  /* Literal pinned dot construction: exact symbolic shape entries flow
   * through the operand reshapes, transpose, broadcasted multiply, and sum
   * (mixin/__init__.py:451-475). */
  PolyUOp *xs[POLY_MAX_DIMS];
  int xn = 0;
  for (int i = 0; i < x_ndim - 1; i++)
    xs[xn++] = x_shape[i];
  int n_ones_x;
  {
    int a = x_ndim - 1, b = w_ndim - 1;
    n_ones_x = a < b ? a : b;
    if (n_ones_x > 1) n_ones_x = 1;
  }
  if (x_ndim + n_ones_x > POLY_MAX_DIMS || w_ndim + n_ones_x > POLY_MAX_DIMS) return NULL;
  for (int i = 0; i < n_ones_x; i++)
    xs[xn++] = broadcast_shape_const(ctx, 1);
  xs[xn++] = K;
  PolyUOp *xr = poly_uop_reshape_symbolic(ctx, x, xs, xn);
  if (!xr) return NULL;

  PolyUOp *ws[POLY_MAX_DIMS];
  int wn = 0;
  for (int i = 0; i < w_ndim - 2; i++)
    ws[wn++] = w_shape[i];
  for (int i = 0; i < n_ones_x; i++)
    ws[wn++] = broadcast_shape_const(ctx, 1);
  for (int i = axis_w; i < w_ndim; i++)
    ws[wn++] = w_shape[i];
  PolyUOp *wr = poly_uop_reshape_symbolic(ctx, w, ws, wn);
  if (!wr) return NULL;

  int new_axis_w = wn - 2;
  if (new_axis_w < 0) new_axis_w = 0;
  int64_t perm[POLY_MAX_DIMS];
  for (int i = 0; i < wn; i++)
    perm[i] = i;
  perm[wn - 1] = new_axis_w;
  perm[new_axis_w] = wn - 1;
  PolyUOp *wt = poly_uop_permute(ctx, wr, perm, wn);
  if (!wt) return NULL;

  /* Current dot uses ordinary ElementwiseMixin multiplication after the two
   * operand views.  _broadcasted promotes dtypes only; UOp._shape owns the
   * implicit broadcast, so no explicit RESHAPE/EXPAND pair belongs here
   * (mixin/op.py:367-392; mixin/elementwise.py:19-29). */
  PolyUOp *mul = poly_uop_mul(ctx, xr, wt);
  int mul_ndim = mul ? poly_uop_ndim(ctx, mul) : -1;
  if (!mul || mul_ndim < 1) return NULL;
  int64_t sum_axis[] = {mul_ndim - 1};
  PolyUOp *sum = sum_axes_root_dtype(ctx, mul, sum_axis, 1, false, dtype);
  /* dot restores its output type after sum widens integer accumulators;
   * an explicit dtype selects both accumulation and output (pinned op.py). */
  return sum ? poly_uop_cast(ctx, sum, dtype ? *dtype : mul->dtype) : NULL;
}

PolyUOp *poly_uop_dot(PolyCtx *ctx, PolyUOp *x, PolyUOp *w) {
  return poly_uop_dot_dtype(ctx, x, w, NULL);
}

static PolyUOp *poly_transpose_last2(PolyCtx *ctx, PolyUOp *x) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2) return NULL;
  int64_t perm[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    perm[i] = i;
  perm[ndim - 2] = ndim - 1;
  perm[ndim - 1] = ndim - 2;
  return poly_uop_permute(ctx, x, perm, ndim);
}

/* OpMixin.newton_schulz: normalize once; each polynomial term uses the same
 * iteration input. Preserve the ordered products/sum rather than Hornerizing. */
PolyUOp *poly_uop_newton_schulz(
    PolyCtx *ctx,
    PolyUOp *x,
    int steps,
    const double *coefficients,
    int n_coefficients,
    double eps
) {
  int64_t shape[POLY_MAX_DIMS];
  if (!ctx || !x || n_coefficients < 0 || (steps > 0 && (!n_coefficients || !coefficients)))
    return NULL;
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2) return NULL;
  if (shape[ndim - 2] > shape[ndim - 1]) {
    PolyUOp *t = poly_uop_newton_schulz(
        ctx, poly_transpose_last2(ctx, x), steps, coefficients, n_coefficients, eps
    );
    return t ? poly_transpose_last2(ctx, t) : NULL;
  }
  int64_t axes[] = {ndim - 2, ndim - 1};
  PolyUOp *square_sum = sum_axes_root_dtype(ctx, poly_uop_mul(ctx, x, x), axes, 2, true, NULL);
  PolyUOp *norm = poly_uop_add(
      ctx, poly_uop_alu1(ctx, POLY_OP_SQRT, square_sum),
      poly_uop_const_typed(ctx, POLY_WEAKFLOAT, eps)
  );
  PolyUOp *g = poly_uop_div(ctx, x, norm);
  for (int step = 0; step < steps && g; step++) {
    PolyUOp *sum = NULL;
    PolyUOp *power = g;
    PolyUOp *gram = n_coefficients > 1 ? poly_uop_dot(ctx, g, poly_transpose_last2(ctx, g)) : NULL;
    if (n_coefficients > 1 && !gram) return NULL;
    for (int i = 0; i < n_coefficients; i++) {
      if (i) power = poly_uop_dot(ctx, gram, power);
      PolyUOp *term =
          poly_uop_mul(ctx, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, coefficients[i]), power);
      sum = i ? poly_uop_add(ctx, sum, term) : term;
      if (!sum) return NULL;
    }
    g = sum;
  }
  return g;
}

PolyTensor *poly_tensor_newton_schulz(
    PolyCtx *ctx,
    PolyTensor *src,
    int steps,
    const double *coefficients,
    int n_coefficients,
    double eps
) {
  if (!src) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical =
      poly_uop_newton_schulz(ctx, src->uop_physical, steps, coefficients, n_coefficients, eps);
  if (!physical) return NULL;
  PolyUOp *logical =
      build_logical
          ? poly_uop_newton_schulz(ctx, src->uop_logical, steps, coefficients, n_coefficients, eps)
          : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

static PolyUOp *poly_qr_column(PolyCtx *ctx, PolyUOp *r, int64_t col, bool symbolic_rows) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, r, shape);
  if (ndim < 2 || col < 0 || col >= shape[ndim - 1]) return NULL;
  if (symbolic_rows) {
    PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
    for (int d = 0; d < ndim; d++) {
      starts[d] = poly_uop_const_int(ctx, 0);
      sizes[d] = poly_uop_shape_dim(ctx, r, d);
    }
    starts[ndim - 1] = poly_uop_const_int(ctx, col);
    sizes[ndim - 1] = poly_uop_const_int(ctx, 1);
    PolyUOp *column = poly_uop_shrink_symbolic(ctx, r, starts, sizes, ndim);
    return column ? poly_uop_reshape_symbolic(ctx, column, sizes, ndim - 1) : NULL;
  }
  int64_t pairs[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    pairs[i][0] = 0;
    pairs[i][1] = shape[i];
  }
  pairs[ndim - 1][0] = col;
  pairs[ndim - 1][1] = col + 1;
  PolyUOp *s = poly_uop_shrink(ctx, r, pairs, ndim);
  int64_t out_shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim - 1; i++)
    out_shape[i] = shape[i];
  return poly_uop_reshape(ctx, s, out_shape, ndim - 1);
}

static int qr_householder(
    PolyCtx *ctx,
    PolyUOp *col_i,
    PolyUOp *active_rows,
    PolyUOp *at_i,
    int ndim,
    PolyUOp **out_v,
    PolyUOp **out_w
) {
  if (!col_i || !active_rows || !at_i) return -1;
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *one = poly_uop_const_int(ctx, 1);

  PolyUOp *x_vec = poly_uop_where(ctx, active_rows, col_i, zero);
  PolyUOp *norm = poly_uop_alu1(
      ctx, POLY_OP_SQRT, poly_uop_sum_reduce(ctx, poly_uop_square(ctx, x_vec), ndim - 2, 1)
  );
  PolyUOp *x0 = poly_uop_sum_reduce(ctx, poly_uop_where(ctx, at_i, x_vec, zero), ndim - 2, 1);
  PolyUOp *active = poly_uop_ne(ctx, norm, zero);
  PolyUOp *sgn = poly_uop_where(ctx, poly_uop_ne(ctx, x0, zero), poly_uop_sign(ctx, x0), one);
  PolyUOp *u0 = poly_uop_add(ctx, x0, poly_uop_mul(ctx, sgn, norm));

  PolyUOp *safe_u0 = poly_uop_where(ctx, active, u0, one);
  PolyUOp *v_num = poly_uop_where(ctx, at_i, u0, x_vec);
  if (!v_num || !safe_u0) return -1;
  PolyUOp *v_vec = poly_uop_div(ctx, v_num, safe_u0);
  PolyUOp *v = poly_unsqueeze_axis(ctx, v_vec, -1);

  PolyUOp *safe_norm = poly_uop_where(ctx, active, norm, one);
  PolyUOp *w_scale = poly_uop_div(ctx, poly_uop_mul(ctx, sgn, u0), safe_norm);
  PolyUOp *w = poly_uop_mul(
      ctx, poly_unsqueeze_axis(ctx, poly_uop_where(ctx, active, w_scale, zero), -1), v
  );
  *out_v = v;
  *out_w = w;
  return v && w ? 0 : -1;
}

/* Tensor.qr, mixin/op.py:1803-1821. Keep integer inputs intact until the
 * ordinary sqrt/div promotion; eager casts change both rounding and topology. */
static int poly_qr_build(
    PolyCtx *ctx,
    PolyUOp *x,
    bool symbolic_rows,
    PolyUOp **out_q,
    PolyUOp **out_r
) {
  if (!ctx || !x || !out_q || !out_r) return -1;
  *out_q = NULL;
  *out_r = NULL;

  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2) return -1;
  int64_t m = shape[ndim - 2], n = shape[ndim - 1];
  if (m < 0 || n < 0) return -1;

  PolyDType dt = x->dtype;

  int64_t q_shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim - 2; i++)
    q_shape[i] = shape[i];
  q_shape[ndim - 2] = m;
  q_shape[ndim - 1] = m;

  PolyUOp *q = symbolic_rows ? NULL : poly_uop_eye_dtype(ctx, m, m, dt);
  if (!symbolic_rows && ndim > 2) {
    int64_t q_view[POLY_MAX_DIMS];
    for (int i = 0; i < ndim - 2; i++)
      q_view[i] = 1;
    q_view[ndim - 2] = m;
    q_view[ndim - 1] = m;
    q = poly_uop_expand(ctx, poly_uop_reshape(ctx, q, q_view, ndim), q_shape, ndim);
  }

  PolyUOp *r = x;
  /* PG-DIV-045: only R is needed for bounded tall matrices. Keep the live
   * row expression (including M + batch), never capture's bound sample. */
  PolyUOp *idx = symbolic_rows ? poly_uop_arange_extent(ctx, poly_uop_shape_dim(ctx, x, ndim - 2))
                               : arange_default_int(ctx, 0, m, 1);
  int64_t steps = symbolic_rows ? n : (m < n ? m : n);
  for (int64_t i = 0; i < steps; i++) {
    PolyUOp *i_c = poly_uop_const_int(ctx, i);
    PolyUOp *at_i = poly_uop_eq(ctx, idx, i_c);
    PolyUOp *active_rows = poly_uop_ge(ctx, idx, i_c);
    PolyUOp *col_i = poly_qr_column(ctx, r, i, symbolic_rows);
    if (!col_i) return -1;

    PolyUOp *v, *w;
    if (qr_householder(ctx, col_i, active_rows, at_i, ndim, &v, &w) != 0) return -1;
    PolyUOp *v_t = poly_transpose_last2(ctx, v);
    PolyUOp *w_t = symbolic_rows ? NULL : poly_transpose_last2(ctx, w);
    if (!v_t || (!symbolic_rows && !w_t)) return -1;
    r = poly_uop_sub(ctx, r, poly_uop_dot(ctx, w, poly_uop_dot(ctx, v_t, r)));
    if (!symbolic_rows) q = poly_uop_sub(ctx, q, poly_uop_dot(ctx, poly_uop_dot(ctx, q, v), w_t));
    if (!r || (!symbolic_rows && !q)) return -1;
  }

  *out_q = q;
  *out_r = r;
  return 0;
}

int poly_uop_qr_ex(PolyCtx *ctx, PolyUOp *x, int mode, PolyUOp **out_q, PolyUOp **out_r) {
  if (!ctx || !x || !out_r) return -1;
  if (mode != POLY_QR_COMPLETE && mode != POLY_QR_REDUCED && mode != POLY_QR_R_ONLY) return -1;
  if (mode != POLY_QR_R_ONLY && !out_q) return -1;
  if (out_q) *out_q = NULL;
  *out_r = NULL;

  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 2 || ndim > POLY_MAX_DIMS) return -1;
  int64_t row_min = 0, row_max = 0, columns = 0;
  for (int d = 0; d < ndim; d++) {
    PolyUOp *extent = poly_uop_shape_dim(ctx, x, d);
    if (!extent) return -1;
    int64_t lo = 0, hi = 0;
    poly_uop_minmax(ctx, extent, &lo, &hi);
    if (lo < 0 || hi < lo) return -1;
    if (d == ndim - 2) {
      row_min = lo;
      row_max = hi;
    } else if (lo != hi)
      return -1;
    if (d == ndim - 1) columns = lo;
  }
  bool symbolic_rows = row_min != row_max;
  /* Fixed n makes the reflector count and reduced R shape independent of m.
   * A sample m >= n is insufficient when another admitted m could be smaller. */
  if (symbolic_rows && (mode != POLY_QR_R_ONLY || row_min < columns)) return -1;
  PolyUOp *q = NULL, *r = NULL;
  if (poly_qr_build(ctx, x, symbolic_rows, &q, &r) != 0 || !r || (!symbolic_rows && !q)) return -1;
  if (mode == POLY_QR_COMPLETE) {
    if (out_q) *out_q = q;
    *out_r = r;
    return 0;
  }

  int64_t shape[POLY_MAX_DIMS];
  ndim = uop_shape(ctx, x, shape);
  if (ndim < 2) return -1;
  int64_t m = shape[ndim - 2], n = shape[ndim - 1];
  int64_t k = m < n ? m : n;
  PolyUOp *r_reduced = poly_linalg_slice_last2(ctx, r, 0, k, 0, n);
  if (!r_reduced) return -1;
  if (mode == POLY_QR_R_ONLY) {
    *out_r = r_reduced;
    return 0;
  }
  PolyUOp *q_reduced = poly_linalg_slice_last2(ctx, q, 0, m, 0, k);
  if (!q_reduced) return -1;
  *out_q = q_reduced;
  *out_r = r_reduced;
  return 0;
}

int poly_uop_qr(PolyCtx *ctx, PolyUOp *x, PolyUOp **out_q, PolyUOp **out_r) {
  return poly_uop_qr_ex(ctx, x, POLY_QR_COMPLETE, out_q, out_r);
}

/* Bound the squared Frobenius norm with room for a Jacobi rotation.
 * Scaling all the way to unit magnitude can underflow small, otherwise
 * representable directions. Keep as much exponent range as possible. */
static PolyUOp *linalg_downscale(PolyCtx *ctx, PolyUOp *peak, int64_t rows, int64_t cols) {
  double limit = peak->dtype.bitsize == 64 ? DBL_MAX : FLT_MAX;
  double target = 0.25 * sqrt(limit / (double)rows / (double)cols);
  return poly_uop_div(ctx, peak, poly_uop_const_typed(ctx, peak->dtype, target));
}

/* Equilibrate a matrix before Householder steps. QR permits a different
 * positive scale per column (A D^-1 = Q R' implies A = Q (R' D)). SVD
 * requires one scale for the entire matrix to preserve the right basis.
 * Hold the scale fixed during differentiation, since the rescaled result
 * is independent of it. Keep the reciprocal finite even for subnormals. */
static PolyUOp *linalg_scaled_input(
    PolyCtx *ctx,
    PolyUOp *x,
    bool per_column,
    PolyDType *dtype,
    PolyUOp **scale
) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2) return NULL;
  *dtype = poly_dtype_is_float(x->dtype) ? x->dtype : poly_dtype_strong(POLY_WEAKFLOAT);
  PolyDType compute = dtype->bitsize < 32 ? POLY_FLOAT32 : *dtype;
  x = poly_linalg_cast_compute(ctx, x, compute);
  *scale = NULL;
  if (!x || !shape[ndim - 2] || !shape[ndim - 1]) return x;
  int64_t axes[] = {ndim - 2, ndim - 1};
  PolyUOp *max = max_axes_root(ctx, poly_uop_abs(ctx, x), axes, per_column ? 1 : 2, true);
  if (!max) return NULL;
  PolyUOp *floor = poly_uop_const_typed(ctx, compute, compute.bitsize == 64 ? DBL_MIN : FLT_MIN);
  if (!per_column) {
    PolyUOp *down = linalg_downscale(ctx, max, shape[ndim - 2], shape[ndim - 1]);
    PolyUOp *up = poly_uop_minimum(ctx, max, poly_uop_const_typed(ctx, compute, 1));
    max = poly_uop_maximum(ctx, down, up);
  }
  *scale = poly_uop_detach(ctx, poly_uop_maximum(ctx, max, floor));
  if (!*scale) return NULL;
  /* Materialize before squaring. Moving the reciprocal outside the sum
   * of squares would bring back overflow in the unscaled input. */
  return poly_uop_contiguous(ctx, poly_uop_div(ctx, x, *scale));
}

static int qr_scaled(PolyCtx *ctx, PolyUOp *x, int mode, PolyUOp **out_q, PolyUOp **out_r) {
  PolyDType dtype;
  PolyUOp *scale, *q = NULL, *r = NULL;
  x = linalg_scaled_input(ctx, x, true, &dtype, &scale);
  if (!x || poly_uop_qr_ex(ctx, x, mode, &q, &r) != 0) return -1;
  if (scale) r = poly_uop_mul(ctx, r, scale);
  *out_r = r ? poly_uop_cast(ctx, r, dtype) : NULL;
  *out_q = q ? poly_uop_cast(ctx, q, dtype) : NULL;
  return *out_r && (mode == POLY_QR_R_ONLY || *out_q) ? 0 : -1;
}

/* Apply disjoint plane rotations on the right, then cycle the partners
 * for the next round. The left and reversed right halves are views. */
static PolyUOp *jacobi_rotate(
    PolyCtx *ctx,
    PolyUOp *uv,
    PolyUOp *c,
    PolyUOp *s,
    PolyUOp *tau,
    int64_t rows,
    int64_t k,
    int ndim
) {
  int64_t h = k / 2, axis = ndim - 1;
  PolyUOp *left = poly_linalg_slice_last2(ctx, uv, 0, rows, 0, h);
  PolyUOp *right = poly_linalg_slice_last2(ctx, uv, 0, rows, k - h, k);
  right = poly_uop_flip(ctx, right, &axis, 1);
  if (!left || !right) return NULL;
  PolyUOp *x, *y;
  if (tau) {
    /* c = 1 - s*tau. Form the correction before adding it to the column
     * so a rounded cosine of one doesn't lose the quadratic term. */
    PolyUOp *dx = poly_uop_add(ctx, right, poly_uop_mul(ctx, tau, left));
    PolyUOp *dy = poly_uop_sub(ctx, left, poly_uop_mul(ctx, tau, right));
    if (!dx || !dy) return NULL;
    x = poly_uop_sub(ctx, left, poly_uop_mul(ctx, s, dx));
    y = poly_uop_add(ctx, right, poly_uop_mul(ctx, s, dy));
  } else {
    x = poly_uop_sub(ctx, poly_uop_mul(ctx, c, left), poly_uop_mul(ctx, s, right));
    y = poly_uop_add(ctx, poly_uop_mul(ctx, s, left), poly_uop_mul(ctx, c, right));
  }
  if (!x || !y) return NULL;

  /* In the pin, every column index decreases modulo the period. Moving
   * the data right by one gives the same partners. Pin column 0 for even
   * orders, and carry the unpaired middle column through for odd orders. */
  int fixed = k % 2 == 0, count = 0;
  PolyUOp *parts[4];
  if (fixed) parts[count++] = poly_linalg_slice_last2(ctx, x, 0, rows, 0, 1);
  parts[count++] = poly_linalg_slice_last2(ctx, y, 0, rows, 0, 1);
  if (h > fixed) parts[count++] = poly_linalg_slice_last2(ctx, x, 0, rows, fixed, h);
  if (!fixed) parts[count++] = poly_linalg_slice_last2(ctx, uv, 0, rows, h, h + 1);
  if (h > 1)
    parts[count++] = poly_uop_flip(ctx, poly_linalg_slice_last2(ctx, y, 0, rows, 1, h), &axis, 1);
  for (int i = 0; i < count; i++)
    if (!parts[i]) return NULL;
  return poly_uop_contiguous(ctx, poly_uop_cat(ctx, parts, count, -1));
}

typedef enum { JACOBI_SVD, JACOBI_EIGH } JacobiMode;

/* One-sided SVD follows OpMixin.svd (tinygrad v0.14.0, mixin/op.py:1821–1875).
 * Symmetric eigenproblems use the same rotations on both sides of A.
 * Stack A over V so each pair updates both matrices with the same angle. */
static PolyUOp *jacobi_round(
    PolyCtx *ctx,
    PolyUOp *uv,
    int64_t m,
    int64_t k,
    int ndim,
    JacobiMode mode
) {
  bool symmetric = mode == JACOBI_EIGH;
  int64_t h = k / 2, axis = ndim - 1;
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *one = poly_uop_const_int(ctx, 1);
  PolyUOp *a = poly_linalg_slice_last2(ctx, uv, 0, m, 0, h);
  PolyUOp *b = poly_linalg_slice_last2(ctx, uv, 0, m, k - h, k);
  b = poly_uop_flip(ctx, b, &axis, 1);
  if (!a || !b) return NULL;
  PolyUOp *alpha, *beta, *gamma, *threshold = NULL;
  if (symmetric) {
    /* The paired diagonal and off-diagonal entries of A itself, rather
     * than inner products of columns. Keep one row for broadcasting. */
    int64_t row = ndim - 2;
    PolyUOp *reversed = poly_uop_flip(ctx, b, &row, 1);
    alpha = poly_unsqueeze_axis(ctx, diagonal_root(ctx, a, 0, -2, -1), -2);
    beta = poly_unsqueeze_axis(ctx, diagonal_root(ctx, reversed, 0, -2, -1), -2);
    gamma = poly_unsqueeze_axis(ctx, diagonal_root(ctx, b, 0, -2, -1), -2);
    if (k > 2) {
      /* Near a multiple eigenvalue, a tiny pivot can cause a large
       * rotation that redistributes the remaining off-diagonal entries.
       * Defer the pair while both its gap and twice its pivot are small
       * compared with the largest coupling in either column. Reversing
       * the second column aligns both diagonals for a single reduction. */
      PolyUOp *pair = poly_uop_maximum(ctx, poly_uop_abs(ctx, a), poly_uop_abs(ctx, reversed));
      PolyUOp *diag = poly_uop_eye_dtype(ctx, k, h, POLY_BOOL);
      PolyUOp *off = poly_uop_where(ctx, diag, zero, pair);
      PolyUOp *residual = poly_uop_max_reduce(ctx, off, -2, 1);
      threshold = poly_uop_mul(ctx, residual, poly_uop_const_typed(ctx, uv->dtype, 0.125));
      if (!threshold) return NULL;
    }
  } else {
    alpha = poly_uop_sum_reduce(ctx, poly_uop_square(ctx, a), -2, 1);
    beta = poly_uop_sum_reduce(ctx, poly_uop_square(ctx, b), -2, 1);
    gamma = poly_uop_sum_reduce(ctx, poly_uop_mul(ctx, a, b), -2, 1);
  }
  if (!alpha || !beta || !gamma) return NULL;

  /* Rationalize the pin's tangent in terms of d = beta-alpha, g = 2*gamma.
   * t = g / (d + copysign(hypot(d,g), d)) preserves dt/dg = 1/(2*d)
   * at orthogonal columns. Branching on gamma == 0 would lose that
   * derivative. Scale both terms together before squaring and choose
   * t = 1 at equal norms with nonzero correlation, as in the pin. */
  PolyUOp *d = poly_uop_sub(ctx, beta, alpha);
  PolyUOp *g = poly_uop_mul(ctx, poly_uop_const_int(ctx, 2), gamma);
  PolyUOp *size = poly_uop_maximum(ctx, poly_uop_abs(ctx, d), poly_uop_abs(ctx, g));
  if (!size) return NULL;
  PolyUOp *active = threshold ? poly_uop_gt(ctx, size, threshold) : poly_uop_ne(ctx, size, zero);
  PolyUOp *floor =
      poly_uop_const_typed(ctx, uv->dtype, uv->dtype.bitsize == 64 ? DBL_MIN : FLT_MIN);
  PolyUOp *scale = poly_uop_detach(ctx, poly_uop_maximum(ctx, size, floor));
  d = poly_uop_where(ctx, active, poly_uop_div(ctx, d, scale), one);
  g = poly_uop_where(ctx, active, poly_uop_div(ctx, g, scale), zero);
  PolyUOp *hyp = poly_uop_alu1(
      ctx, POLY_OP_SQRT, poly_uop_add(ctx, poly_uop_square(ctx, d), poly_uop_square(ctx, g))
  );
  PolyUOp *sign = poly_uop_where(ctx, poly_uop_ne(ctx, d, zero), d, g);
  hyp = poly_uop_where(ctx, poly_uop_gt(ctx, zero, sign), poly_uop_elementwise_neg(ctx, hyp), hyp);
  PolyUOp *t = poly_uop_div(ctx, g, poly_uop_add(ctx, d, hyp));
  /* One-sided Jacobi differentiates the converged subspaces below.
   * Individual rotation derivatives are singular at repeated values. */
  if (!symmetric) t = poly_uop_detach(ctx, t);
  PolyUOp *c = poly_uop_div(
      ctx, one, poly_uop_alu1(ctx, POLY_OP_SQRT, poly_uop_add(ctx, one, poly_uop_square(ctx, t)))
  );
  PolyUOp *s = poly_uop_mul(ctx, c, t);
  if (!c || !s) return NULL;
  /* The two-sided similarity applies each angle twice. Use the same
   * half-angle correction on both sides (Numerical Recipes, §11.1).
   * One-sided Jacobi retains its direct rotation of column pairs. */
  PolyUOp *tau = symmetric ? poly_uop_div(ctx, s, poly_uop_add(ctx, one, c)) : NULL;
  if (symmetric && !tau) return NULL;
  PolyUOp *next = jacobi_rotate(ctx, uv, c, s, tau, m + k, k, ndim);
  if (!next || !symmetric) return next;

  /* J includes the partner permutation. Complete A <- J^T A J while
   * keeping V <- V J. Never construct a dense rotation matrix. */
  PolyUOp *at = poly_transpose_last2(ctx, poly_linalg_slice_last2(ctx, next, 0, k, 0, k));
  PolyUOp *v = poly_linalg_slice_last2(ctx, next, k, 2 * k, 0, k);
  if (!at || !v) return NULL;
  at = jacobi_rotate(ctx, at, c, s, tau, k, k, ndim);
  PolyUOp *parts[] = {poly_transpose_last2(ctx, at), v};
  return parts[0] ? poly_uop_contiguous(ctx, poly_uop_cat(ctx, parts, 2, -2)) : NULL;
}

/* A repeated value FUNCTION keeps one copy of the round in the graph.
 * Both eager and placed Model execution schedule the step independently
 * of its callers. Only the state changes from one call to the next. */
static PolyUOp *linalg_iterate(
    PolyCtx *ctx,
    const char *name,
    PolyUOp *state,
    PolyUOp *step,
    int64_t count
) {
  if (!state || !step) return NULL;
  PolyUOp *body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, step, poly_arg_none());
  if (!body) return NULL;
  PolyCallInfo info = {.name = name, .precompile = true, .precompile_backward = true};
  for (int64_t i = 0; i < count; i++) {
    PolyUOp *fn =
        poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, state, poly_arg_call_info(&info));
    if (!fn) return NULL;
    state = poly_uop1(ctx, POLY_OP_GETTUPLE, step->dtype, fn, poly_arg_int(0));
    if (!state) return NULL;
  }
  return state;
}

/* Jacobi on m by k columns stacked above the k by k right
 * basis. SVD starts from a square R. Least squares can start directly
 * from the taller operand without ever forming a square left basis. */
static int linalg_jacobi(
    PolyCtx *ctx,
    int64_t m,
    int64_t k,
    int ndim,
    JacobiMode mode,
    PolyUOp **left,
    PolyUOp **right
) {
  bool symmetric = mode == JACOBI_EIGH;
  PolyUOp *u = *left, *v = *right;
  if (!u || !v || (symmetric && m != k) || m < k || k < 0 || k > INT32_MAX || m > INT64_MAX - k)
    return -1;
  if (k > 1) {
    PolyUOp *uv = poly_uop_contiguous(ctx, poly_uop_cat(ctx, (PolyUOp *[]){u, v}, 2, -2));
    if (!uv) return -1;
    /* Complete sweeps restore the original column order. Keep at least
     * the pin's 4*k rounds, with an extra sweep per doubling of k for
     * ill-conditioned inputs. No data-dependent host reads. */
    int64_t period = k % 2 ? k : k - 1;
    int64_t levels = 0;
    for (int64_t span = 1; span < k; span *= 2)
      levels++;
    /* A graded spectrum can expose successively smaller clusters as
     * the residual falls. Allow two sweeps per doubling and a final
     * refinement to resolve those clusters at double precision. */
    int64_t sweeps = symmetric && uv->dtype.bitsize == 64 ? 5 + 2 * levels : 4 + levels;
    if (sweeps * period < 4 * k) sweeps = (4 * k + period - 1) / period;
    PolyUOp *param = poly_uop_param(ctx, 0, uv);
    PolyUOp *step = param ? jacobi_round(ctx, param, m, k, ndim, mode) : NULL;
    /* Order two has only one pair. For the one-sided problem, refine
     * the residual correlation after cancellation in a weak column. */
    int64_t rounds = k == 2 ? (symmetric ? 1 : 2) : sweeps * period;
    uv = linalg_iterate(ctx, symmetric ? "eigh_jacobi" : "svd_jacobi", uv, step, rounds);
    if (!uv) return -1;
    u = poly_linalg_slice_last2(ctx, uv, 0, m, 0, k);
    v = poly_linalg_slice_last2(ctx, uv, m, m + k, 0, k);
    if (!u || !v) return -1;
  }

  *left = u;
  *right = v;
  return 0;
}

/* QR of a tall or square matrix inside SVD. Each Householder reflector
 * acts on [R | Q^T] from the left. Cycle the processed column to the end
 * so the next column is always first. Shift the active-row mask down one
 * row per call. After n iterations the columns are [Q^T | R]. */
static int svd_qr(PolyCtx *ctx, PolyUOp *x, PolyUOp **out_q, PolyUOp **out_r) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2) return -1;
  int64_t m = shape[ndim - 2], n = shape[ndim - 1];
  if (n < 2) {
    PolyUOp *unused;
    return out_q ? poly_uop_qr(ctx, x, out_q, out_r)
                 : poly_uop_qr_ex(ctx, x, POLY_QR_R_ONLY, &unused, out_r);
  }
  if (m < n || m > INT64_MAX - n - 1) return -1;
  /* Singular values need only R. Avoid a square identity for tall inputs. */
  int64_t q_width = out_q ? m : 0, width = q_width + n;
  shape[ndim - 1] = 1;
  PolyUOp *ones = poly_uop_full_float_dtype(ctx, shape, ndim, 1, x->dtype);
  PolyUOp *parts[] = {ones, x, NULL};
  if (!ones) return -1;
  if (out_q) {
    shape[ndim - 1] = m;
    parts[2] = poly_uop_expand(ctx, poly_uop_eye_dtype(ctx, m, m, x->dtype), shape, ndim);
    if (!parts[2]) return -1;
  }
  PolyUOp *state = poly_uop_cat(ctx, parts, out_q ? 3 : 2, -1);
  PolyUOp *p = state ? poly_uop_param(ctx, 0, state) : NULL;
  if (!p) return -1;
  PolyUOp *mask = poly_qr_column(ctx, p, 0, false);
  int64_t pad[POLY_MAX_DIMS][2] = {{0}};
  pad[ndim - 2][0] = 1;
  PolyUOp *next = poly_uop_pad(ctx, poly_linalg_slice_last2(ctx, p, 0, m - 1, 0, 1), pad, ndim);
  if (!next || !mask) return -1;
  PolyUOp *pivot = poly_uop_ne(ctx, mask, poly_qr_column(ctx, next, 0, false));
  PolyUOp *active = poly_uop_ne(ctx, mask, poly_uop_const_int(ctx, 0));
  PolyUOp *v, *w;
  if (qr_householder(ctx, poly_qr_column(ctx, p, 1, false), active, pivot, ndim, &v, &w) != 0)
    return -1;
  PolyUOp *a = poly_linalg_slice_last2(ctx, p, 0, m, 1, width + 1);
  PolyUOp *coeff = poly_uop_dot(ctx, poly_transpose_last2(ctx, v), a);
  PolyUOp *updated = poly_uop_sub(ctx, a, poly_uop_dot(ctx, w, coeff));
  if (!updated) return -1;
  PolyUOp *rest = poly_linalg_slice_last2(ctx, updated, 0, m, 1, width);
  PolyUOp *first = poly_linalg_slice_last2(ctx, updated, 0, m, 0, 1);
  if (!first || !rest) return -1;
  PolyUOp *step = poly_uop_cat(ctx, (PolyUOp *[]){next, rest, first}, 3, -1);
  if (!step) return -1;
  state = linalg_iterate(ctx, "svd_qr", state, poly_uop_contiguous(ctx, step), n);
  if (!state) return -1;
  if (out_q)
    *out_q = poly_transpose_last2(ctx, poly_linalg_slice_last2(ctx, state, 0, m, 1, m + 1));
  *out_r = poly_linalg_slice_last2(ctx, state, 0, n, q_width + 1, width + 1);
  return (!out_q || *out_q) && *out_r ? 0 : -1;
}

static PolyUOp *vector_norm_root(PolyCtx *, PolyUOp *, double, int64_t *, int, bool);

/* Differentiate the square R = U diag(s) V^T after convergence. For
 * M = U^T dR V and skew rotations L = U^T dU and H = V^T dV,
 *   Mij + Mji = (sj - si) (Lij + Hij)
 *   Mij - Mji = (sj + si) (Lij - Hij).
 * At a tie the common rotation is arbitrary. Keep the relative rotation
 * so U V^T still has its unique derivative at a nonsingular R. The zero
 * displacement carries the first derivative without changing the factors. */
static int svd_basis_tangent(
    PolyCtx *ctx,
    PolyUOp *r,
    PolyUOp *s,
    PolyUOp **left,
    PolyUOp **right
) {
  PolyUOp *u = poly_uop_detach(ctx, *left), *v = poly_uop_detach(ctx, *right);
  PolyUOp *delta = poly_uop_sub(ctx, r, poly_uop_detach(ctx, r));
  if (!u || !v || !delta) return -1;
  PolyUOp *m = poly_uop_dot(ctx, poly_transpose_last2(ctx, u), poly_uop_dot(ctx, delta, v));
  PolyUOp *mt = poly_transpose_last2(ctx, m);
  PolyUOp *sj = poly_unsqueeze_axis(ctx, poly_uop_detach(ctx, s), -2);
  PolyUOp *si = poly_transpose_last2(ctx, sj);
  if (!m || !mt || !si || !sj) return -1;
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *one = poly_uop_const_int(ctx, 1);
  PolyUOp *gap = poly_uop_sub(ctx, sj, si), *sum = poly_uop_add(ctx, sj, si);
  double eps = r->dtype.bitsize == 64 ? DBL_EPSILON : FLT_EPSILON;
  PolyUOp *tol = poly_uop_mul(ctx, sum, poly_uop_const_typed(ctx, r->dtype, sqrt(eps)));
  PolyUOp *separate = poly_uop_gt(ctx, poly_uop_abs(ctx, gap), tol);
  PolyUOp *positive = poly_uop_gt(ctx, sum, zero);
  if (!separate || !positive) return -1;
  PolyUOp *common = poly_uop_div(
      ctx, poly_uop_where(ctx, separate, poly_uop_add(ctx, m, mt), zero),
      poly_uop_where(ctx, separate, gap, one)
  );
  PolyUOp *relative = poly_uop_div(
      ctx, poly_uop_where(ctx, positive, poly_uop_sub(ctx, m, mt), zero),
      poly_uop_where(ctx, positive, sum, one)
  );
  if (!common || !relative) return -1;
  PolyUOp *half = poly_uop_const_typed(ctx, r->dtype, 0.5);
  PolyUOp *l = poly_uop_mul(ctx, half, poly_uop_add(ctx, common, relative));
  PolyUOp *h = poly_uop_mul(ctx, half, poly_uop_sub(ctx, common, relative));
  *left = poly_uop_add(ctx, u, poly_uop_dot(ctx, u, l));
  *right = poly_uop_add(ctx, v, poly_uop_dot(ctx, v, h));
  return *left && *right ? 0 : -1;
}

static int svd_components(
    PolyCtx *ctx,
    PolyUOp *x,
    bool full_matrices,
    bool values_only,
    PolyUOp *out[3]
) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 2 || ndim >= POLY_MAX_DIMS) return -1;
  int64_t m = shape[ndim - 2], n = shape[ndim - 1];
  bool wide = m < n;
  int64_t k = wide ? m : n, rows = wide ? n : m;
  if (k < 0 || k > INT32_MAX) return -1;
  PolyDType dtype;
  PolyUOp *magnitude;
  x = linalg_scaled_input(ctx, x, false, &dtype, &magnitude);
  if (!x) return -1;
  PolyUOp *q, *r;
  if (svd_qr(ctx, wide ? poly_transpose_last2(ctx, x) : x, values_only ? NULL : &q, &r) != 0)
    return -1;

  shape[ndim - 2] = shape[ndim - 1] = k;
  PolyUOp *u = poly_linalg_slice_last2(ctx, r, 0, k, 0, k);
  PolyUOp *v = poly_uop_expand(ctx, poly_uop_eye_dtype(ctx, k, k, x->dtype), shape, ndim);
  if (!u || !v) return -1;

  if (linalg_jacobi(ctx, k, k, ndim, JACOBI_SVD, &u, &v) != 0) return -1;

  /* A weak direction can still be representable when its square is not. */
  PolyUOp *sigma = vector_norm_root(ctx, u, 2, (int64_t[]){-2}, 1, false);
  if (!sigma) return -1;
  PolyUOp *s, *indices;
  if (poly_uop_sort(ctx, sigma, -1, 1, &s, &indices) != 0) return -1;
  PolyUOp *values = s;
  if (k) {
    shape[ndim - 2] = 1;
    values = poly_uop_mul(ctx, s, poly_uop_reshape(ctx, magnitude, shape, ndim - 1));
    shape[ndim - 2] = k;
  }
  out[1] = values ? poly_uop_cast(ctx, values, dtype) : NULL;
  if (!out[1] || values_only) return out[1] ? 0 : -1;
  indices = poly_uop_expand(ctx, poly_unsqueeze_axis(ctx, indices, -2), shape, ndim);
  PolyUOp *nonzero = poly_uop_ne(ctx, s, poly_uop_const_int(ctx, 0));
  PolyUOp *scale = poly_uop_where(ctx, nonzero, s, poly_uop_const_int(ctx, 1));
  u = poly_uop_div(
      ctx, poly_uop_gather_dim(ctx, u, -1, indices), poly_unsqueeze_axis(ctx, scale, -2)
  );
  v = poly_uop_gather_dim(ctx, v, -1, indices);
  if (!u || !v) return -1;

  if (k) {
    /* Even nonzero roundoff residuals can be nearly parallel after
     * normalization. Reorthogonalize in descending order so the dominant
     * directions come first and QR completes any null space. Align the
     * signs with the sorted Jacobi columns to preserve their pairing with V. */
    PolyUOp *basis, *unused;
    if (svd_qr(ctx, u, &basis, &unused) != 0) return -1;
    PolyUOp *alignment = poly_uop_sum_reduce(ctx, poly_uop_mul(ctx, basis, u), -2, 1);
    PolyUOp *flip = poly_uop_gt(ctx, poly_uop_const_int(ctx, 0), alignment);
    u = poly_uop_where(ctx, flip, poly_uop_elementwise_neg(ctx, basis), basis);
    if (!u || (k > 1 && svd_basis_tangent(ctx, r, s, &u, &v) != 0)) return -1;
  }
  /* Q @ block_diag(U, I) only rotates the leading k columns. Avoid a
   * rows-by-rows product and cancellation from adding/subtracting identity. */
  PolyUOp *head = poly_linalg_slice_last2(ctx, q, 0, rows, 0, k);
  u = poly_uop_dot(ctx, head, u);
  if (!u) return -1;
  if (full_matrices && rows > k) {
    PolyUOp *tail = poly_linalg_slice_last2(ctx, q, 0, rows, k, rows);
    u = poly_uop_cat(ctx, (PolyUOp *[]){u, tail}, 2, -1);
    if (!u) return -1;
  }
  out[0] = poly_uop_cast(ctx, wide ? v : u, dtype);
  out[2] = poly_uop_cast(ctx, poly_transpose_last2(ctx, wide ? u : v), dtype);
  return out[0] && out[1] && out[2] ? 0 : -1;
}

static int svd_build(PolyCtx *ctx, PolyUOp *x, bool full_matrices, PolyUOp *out[3]) {
  return svd_components(ctx, x, full_matrices, false, out);
}

static PolyUOp *svdvals_root(PolyCtx *ctx, PolyUOp *x) {
  PolyUOp *out[3];
  return svd_components(ctx, x, false, true, out) == 0 ? out[1] : NULL;
}

/* Diagonalize a real symmetric matrix by two-sided Jacobi rotations.
 * See Dongarra et al., The Singular Value Decomposition, section 12. */
static int eigh_components(
    PolyCtx *ctx,
    PolyUOp *x,
    bool upper,
    bool values_only,
    PolyUOp *out[2]
) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 2 || ndim >= POLY_MAX_DIMS) return -1;
  int64_t n = shape[ndim - 1];
  if (n != shape[ndim - 2] || n < 0 || n > INT32_MAX) return -1;
  PolyDType dtype = poly_linalg_compute_dtype(x, NULL);
  x = poly_linalg_cast_compute(ctx, x, dtype);
  if (!x) return -1;
  if (!n) {
    out[0] = poly_uop_reshape(ctx, x, shape, ndim - 1);
    out[1] = x;
    return out[0] ? 0 : -1;
  }
  /* Reflect the selected triangle before scaling. NaNs or arbitrary
   * values in the unused triangle must never enter a reduction. */
  PolyUOp *mask = poly_tri_mask(ctx, n, n, poly_uop_const_int(ctx, 0), false);
  PolyUOp *xt = poly_transpose_last2(ctx, x);
  if (!mask || !xt) return -1;
  x = poly_uop_where(ctx, mask, upper ? x : xt, upper ? xt : x);
  if (!x) return -1;
  PolyUOp *scale;
  x = linalg_scaled_input(ctx, x, false, &dtype, &scale);
  PolyUOp *v = poly_uop_expand(ctx, poly_uop_eye_dtype(ctx, n, n, dtype), shape, ndim);
  if (!scale || linalg_jacobi(ctx, n, n, ndim, JACOBI_EIGH, &x, &v) != 0) return -1;
  PolyUOp *diag = diagonal_root(ctx, x, 0, -2, -1), *w, *indices;
  if (!diag || poly_uop_sort(ctx, diag, -1, 0, &w, &indices) != 0) return -1;
  if (!values_only) {
    indices = poly_uop_expand(ctx, poly_unsqueeze_axis(ctx, indices, -2), shape, ndim);
    out[1] = poly_uop_gather_dim(ctx, v, -1, indices);
    if (!out[1]) return -1;
  }
  shape[ndim - 2] = 1;
  out[0] = poly_uop_mul(ctx, w, poly_uop_reshape(ctx, scale, shape, ndim - 1));
  return out[0] ? 0 : -1;
}

static int eigh_build(PolyCtx *ctx, PolyUOp *x, bool upper, PolyUOp *out[3]) {
  return eigh_components(ctx, x, upper, false, out);
}

static PolyUOp *eigvalsh_root(PolyCtx *ctx, PolyUOp *x, bool upper) {
  PolyUOp *out[3];
  return eigh_components(ctx, x, upper, true, out) == 0 ? out[0] : NULL;
}

PolyTensor *poly_tensor_eigvalsh(PolyCtx *ctx, PolyTensor *src, bool upper) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, logical ? eigvalsh_root(ctx, src->uop_logical, upper) : NULL,
      eigvalsh_root(ctx, src->uop_physical, upper)
  );
}

/* Publish all handles together, with the same logical policy on each. */
static int tensor_decomposition(
    PolyCtx *ctx,
    PolyTensor *src,
    bool option,
    int (*build)(PolyCtx *, PolyUOp *, bool, PolyUOp **),
    PolyTensor **out0,
    PolyTensor **out1,
    PolyTensor **out2
) {
  if (!out0 || !out1) return -1;
  *out0 = *out1 = NULL;
  if (out2) *out2 = NULL;
  if (!src || out0 == out1 || out1 == out2 || out0 == out2) return -1;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return -1;
  PolyUOp *physical[3], *logical[3] = {0};
  if (build(ctx, src->uop_physical, option, physical) != 0 ||
      (build_logical && build(ctx, src->uop_logical, option, logical) != 0))
    return -1;

  PolyTensor *result[3];
  for (int i = 0; i < (out2 ? 3 : 2); i++) {
    result[i] = tensor_unary_result(ctx, src, logical[i], physical[i]);
    if (!result[i]) {
      for (int j = 0; j < i; j++)
        poly_tensor_release(result[j]);
      return -1;
    }
  }
  *out0 = result[0];
  *out1 = result[1];
  if (out2) *out2 = result[2];
  return 0;
}

int poly_tensor_eigh(
    PolyCtx *ctx,
    PolyTensor *src,
    bool upper,
    PolyTensor **out_w,
    PolyTensor **out_v
) {
  return tensor_decomposition(ctx, src, upper, eigh_build, out_w, out_v, NULL);
}

int poly_tensor_svd(
    PolyCtx *ctx,
    PolyTensor *src,
    bool full_matrices,
    PolyTensor **out_u,
    PolyTensor **out_s,
    PolyTensor **out_vh
) {
  if (!out_vh) return -1;
  return tensor_decomposition(ctx, src, full_matrices, svd_build, out_u, out_s, out_vh);
}

/* Select a fixed row without specializing the batch or the RHS width. */
static PolyUOp *lu_row(PolyCtx *ctx, PolyUOp *x, int64_t k) {
  int ndim = x ? poly_uop_ndim(ctx, x) : -1;
  if (ndim < 2 || ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    starts[i] = broadcast_shape_const(ctx, i == ndim - 2 ? k : 0);
    sizes[i] = i == ndim - 2 ? broadcast_shape_const(ctx, 1) : poly_uop_shape_dim(ctx, x, i);
  }
  return poly_uop_shrink_symbolic(ctx, x, starts, sizes, ndim);
}

/* Swap complete rows, including multipliers stored in earlier columns.
 * Only the data-dependent pivot needs a masked reduction. */
static PolyUOp *lu_swap(PolyCtx *ctx, PolyUOp *x, int64_t k, PolyUOp *row, PolyUOp *pivot) {
  if (!x || !row || !pivot) return NULL;
  PolyUOp *zero = poly_uop_const_typed(ctx, x->dtype, 0);
  PolyUOp *a = lu_row(ctx, x, k);
  PolyUOp *b = poly_uop_sum_reduce(ctx, poly_uop_where(ctx, pivot, x, zero), -2, 1);
  return a && b ? poly_uop_where(ctx, row, b, poly_uop_where(ctx, pivot, a, x)) : NULL;
}

/* Partial pivoting for rectangular batches. Pack L below U. The optional
 * RHS is eliminated alongside A, so solve never materializes P or L. */
static PolyUOp *lu_factor(
    PolyCtx *ctx,
    PolyUOp *a,
    int64_t m,
    int64_t n,
    PolyUOp **rhs,
    PolyUOp **permutation,
    PolyUOp **parity,
    bool preserve_cofactors
) {
  if (!a || m < 0 || n < 0 || m > INT32_MAX || n > INT32_MAX) return NULL;
  if (preserve_cofactors && (m != n || !parity)) return NULL;
  if (!m || !n) return a;
  PolyUOp *rows = poly_uop_reshape(ctx, arange_default_int(ctx, 0, m, 1), (int64_t[]){m, 1}, 2);
  PolyUOp *cols = arange_default_int(ctx, 0, n, 1);
  PolyUOp *zero = poly_uop_const_typed(ctx, a->dtype, 0);
  PolyUOp *one = poly_uop_const_typed(ctx, a->dtype, 1);
  if (!rows || !cols || !zero || !one) return NULL;
  for (int64_t k = 0; k < m && k < n; k++) {
    PolyUOp *index = poly_uop_const_exact_int(ctx, POLY_INT32, k);
    PolyUOp *row = poly_uop_eq(ctx, rows, index);
    if (k + 1 == m) break;
    PolyUOp *column = poly_linalg_slice_last2(ctx, a, 0, m, k, k + 1);
    if (preserve_cofactors) {
      /* In a rank n-1 determinant, a vanishing pivot column can still
       * have nonzero cofactors. The remaining columns must be independent,
       * so swapping with the next column suffices to move the zero to
       * the last diagonal. At lower rank every cofactor is already zero.
       * The log determinant has no derivative at a singular matrix. */
      PolyUOp *rest =
          poly_uop_where(ctx, poly_uop_ge(ctx, rows, index), poly_uop_abs(ctx, column), zero);
      PolyUOp *swap = poly_uop_eq(ctx, poly_uop_max_reduce(ctx, rest, -2, 1), zero);
      PolyUOp *next = poly_linalg_slice_last2(ctx, a, 0, m, k + 1, k + 2);
      PolyUOp *j = poly_uop_const_exact_int(ctx, POLY_INT32, k + 1);
      if (!swap || !next || !j) return NULL;
      PolyUOp *moved = poly_uop_where(
          ctx, poly_uop_eq(ctx, cols, index), next,
          poly_uop_where(ctx, poly_uop_eq(ctx, cols, j), column, a)
      );
      a = poly_uop_where(ctx, swap, moved, a);
      column = poly_uop_where(ctx, swap, next, column);
      *parity = poly_uop_where(ctx, swap, poly_uop_elementwise_neg(ctx, *parity), *parity);
      if (!a || !column || !*parity) return NULL;
    }
    /* argmax selects the first tie. Exclude processed rows even when the
     * entire remaining column is zero. */
    PolyUOp *scores = poly_uop_where(
        ctx, poly_uop_ge(ctx, rows, index), poly_uop_abs(ctx, column),
        poly_uop_const_typed(ctx, a->dtype, -1)
    );
    PolyUOp *which = poly_uop_argmax(ctx, scores, -2, 1);
    PolyUOp *pivot = which ? poly_uop_eq(ctx, rows, which) : NULL;
    if (!pivot || !row) return NULL;
    if (parity) {
      *parity = poly_uop_where(
          ctx, poly_uop_eq(ctx, which, index), *parity, poly_uop_elementwise_neg(ctx, *parity)
      );
      if (!*parity) return NULL;
    }
    if (permutation && !(*permutation = lu_swap(ctx, *permutation, k, row, pivot))) return NULL;
    a = lu_swap(ctx, a, k, row, pivot);
    if (!a) return NULL;
    PolyUOp *diag = poly_linalg_slice_last2(ctx, a, k, k + 1, k, k + 1);
    column = poly_linalg_slice_last2(ctx, a, 0, m, k, k + 1);
    /* A zero pivot after pivoting means every multiplier is zero. This
     * keeps the trailing submatrix valid even for singular matrices. */
    PolyUOp *below = poly_uop_gt(ctx, rows, index);
    PolyUOp *safe = poly_uop_where(ctx, poly_uop_ne(ctx, diag, zero), diag, one);
    PolyUOp *factor = poly_uop_div(ctx, poly_uop_where(ctx, below, column, zero), safe);
    if (!factor) return NULL;
    if (rhs) {
      PolyUOp *b = lu_swap(ctx, *rhs, k, row, pivot);
      PolyUOp *bk = lu_row(ctx, b, k);
      *rhs = poly_uop_sub(ctx, b, poly_uop_mul(ctx, factor, bk));
      if (!*rhs) return NULL;
    }
    PolyUOp *ak = poly_linalg_slice_last2(ctx, a, k, k + 1, 0, n);
    PolyUOp *trailing = poly_uop_sub(ctx, a, poly_uop_mul(ctx, factor, ak));
    PolyUOp *packed = poly_uop_where(
        ctx, poly_uop_eq(ctx, cols, index), factor,
        poly_uop_where(ctx, poly_uop_gt(ctx, cols, index), trailing, a)
    );
    a = poly_uop_contiguous(ctx, poly_uop_where(ctx, below, packed, a));
    if (!a) return NULL;
  }
  return a;
}

static PolyUOp *poly_lu_solve_prepared(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  int64_t n;
  int ndim = poly_uop_ndim(ctx, a);
  if (ndim < 2 || !uop_extent_concrete(poly_uop_shape_dim(ctx, a, ndim - 1), &n) || n <= 0)
    return NULL;
  PolyDType dtype = poly_linalg_compute_dtype(a, b);
  PolyUOp *rhs = poly_linalg_cast_compute(ctx, b, dtype);
  if (!rhs) return NULL;
  PolyUOp *lu =
      lu_factor(ctx, poly_linalg_cast_compute(ctx, a, dtype), n, n, &rhs, NULL, NULL, false);
  return lu ? poly_uop_triangular_solve(ctx, lu, poly_uop_contiguous(ctx, rhs), 1, 0, 0) : NULL;
}

static int lu_build(PolyCtx *ctx, PolyUOp *x, bool option, PolyUOp *out[3]) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 2) return -1;
  int64_t m = shape[ndim - 2], n = shape[ndim - 1], k = m < n ? m : n;
  PolyDType dt = poly_linalg_compute_dtype(x, NULL);
  shape[ndim - 1] = m;
  PolyUOp *p = poly_uop_expand(ctx, poly_uop_eye_dtype(ctx, m, m, dt), shape, ndim);
  PolyUOp *lu = lu_factor(ctx, poly_linalg_cast_compute(ctx, x, dt), m, n, NULL, &p, NULL, false);
  if (!p || !lu) return -1;
  /* Row operations give P^T A = L U. Publish A = P L U. */
  out[0] = poly_transpose_last2(ctx, p);
  PolyUOp *left = poly_linalg_slice_last2(ctx, lu, 0, m, 0, k);
  PolyUOp *right = poly_linalg_slice_last2(ctx, lu, 0, k, 0, n);
  out[1] = poly_uop_add(ctx, poly_uop_tril(ctx, left, -1), poly_uop_eye_dtype(ctx, m, k, dt));
  out[2] = poly_uop_triu(ctx, right, 0);
  return out[0] && out[1] && out[2] ? 0 : -1;
}

int poly_tensor_lu(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor **out_p,
    PolyTensor **out_l,
    PolyTensor **out_u
) {
  if (!out_u) return -1;
  return tensor_decomposition(ctx, src, false, lu_build, out_p, out_l, out_u);
}

static PolyUOp *inverse_root(PolyCtx *ctx, PolyUOp *x) {
  int ndim = poly_uop_ndim(ctx, x);
  int64_t m, n;
  if (ndim < 2 || ndim > POLY_MAX_DIMS ||
      !uop_extent_concrete(poly_uop_shape_dim(ctx, x, ndim - 2), &m) ||
      !uop_extent_concrete(poly_uop_shape_dim(ctx, x, ndim - 1), &n) || m != n)
    return NULL;
  PolyDType dt = poly_linalg_compute_dtype(x, NULL);
  if (!n) return poly_linalg_cast_compute(ctx, x, dt);
  PolyUOp *eye = poly_uop_eye_dtype(ctx, n, n, dt);
  /* Give the identity the same batch rank as A so the system solver
   * unambiguously interprets it as n right-hand sides. */
  PolyUOp *shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    shape[i] = poly_uop_shape_dim(ctx, x, i);
  return poly_uop_solve(ctx, x, poly_linalg_broadcast_last(ctx, eye, shape, ndim - 2, 2));
}

static int determinant_build(PolyCtx *ctx, PolyUOp *x, bool logarithmic, PolyUOp *out[3]) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 2 || shape[ndim - 1] != shape[ndim - 2]) return -1;
  int64_t n = shape[ndim - 1], axis = ndim - 2;
  PolyDType dt = poly_linalg_compute_dtype(x, NULL);
  PolyUOp *parity = poly_linalg_full(ctx, shape, ndim - 2, dt, 1);
  if (!n) {
    out[0] = parity;
    out[1] = poly_linalg_full(ctx, shape, ndim - 2, dt, 0);
    return out[0] && out[1] ? 0 : -1;
  }
  shape[ndim - 2] = shape[ndim - 1] = 1;
  parity = poly_uop_reshape(ctx, parity, shape, ndim);
  PolyUOp *lu =
      lu_factor(ctx, poly_linalg_cast_compute(ctx, x, dt), n, n, NULL, NULL, &parity, !logarithmic);
  if (!lu) return -1;
  parity = poly_uop_reshape(ctx, parity, shape, ndim - 2);
  PolyUOp *d = diagonal_root(ctx, lu, 0, -2, -1);
  if (!d || !parity) return -1;
  PolyUOp *sign = reduce_axes_root(ctx, poly_uop_sign(ctx, d), POLY_OP_MUL, &axis, 1, false);
  PolyUOp *zero = poly_uop_const_typed(ctx, dt, 0);
  PolyUOp *one = poly_uop_const_typed(ctx, dt, 1);
  PolyUOp *nonzero = poly_uop_ne(ctx, sign, zero);
  /* Keep log(0) out of the backward graph even for the unselected branch. */
  PolyUOp *abs_d = poly_uop_where(ctx, poly_uop_ne(ctx, d, zero), poly_uop_abs(ctx, d), one);
  PolyUOp *logabs = sum_axes_root(ctx, poly_uop_log(ctx, abs_d), &axis, 1, false);
  if (!nonzero || !logabs) return -1;
  if (logarithmic) {
    out[0] = poly_uop_mul(ctx, parity, sign);
    out[1] = poly_uop_where(ctx, nonzero, logabs, poly_uop_const_typed(ctx, dt, -INFINITY));
    return out[0] && out[1] ? 0 : -1;
  }
  /* Prefer direct multiplication for ordinary inputs and zero pivots.
   * Recover when intermediate products overflow or underflow, even if
   * the final determinant is representable. */
  PolyUOp *product = reduce_axes_root(ctx, d, POLY_OP_MUL, &axis, 1, false);
  PolyUOp *stable =
      poly_uop_where(ctx, nonzero, poly_uop_mul(ctx, sign, poly_uop_exp(ctx, logabs)), zero);
  PolyUOp *lost = poly_uop_binop(ctx, POLY_OP_AND, nonzero, poly_uop_eq(ctx, product, zero));
  PolyUOp *use_direct = poly_uop_binop(
      ctx, POLY_OP_AND, poly_uop_isfinite(ctx, product), poly_uop_logical_not(ctx, lost)
  );
  out[0] = poly_uop_mul(ctx, parity, poly_uop_where(ctx, use_direct, product, stable));
  return out[0] ? 0 : -1;
}

static PolyUOp *determinant_root(PolyCtx *ctx, PolyUOp *x) {
  PolyUOp *out[3];
  return determinant_build(ctx, x, false, out) == 0 ? out[0] : NULL;
}

int poly_tensor_slogdet(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor **out_sign,
    PolyTensor **out_logabsdet
) {
  return tensor_decomposition(ctx, src, true, determinant_build, out_sign, out_logabsdet, NULL);
}

PolyUOp *poly_uop_solve(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  if (!ctx || !a || !b) return NULL;

  int64_t a_shape[POLY_MAX_DIMS];
  int a_ndim = uop_shape(ctx, a, a_shape);
  if (a_ndim < 2 || a_ndim > POLY_MAX_DIMS) return NULL;
  int64_t n = a_shape[a_ndim - 1];
  if (n <= 0 || a_shape[a_ndim - 2] != n) return NULL;

  bool vector_rhs = false;
  PolyUOp *vector_out_shape[POLY_MAX_DIMS];
  int vector_out_ndim = 0;
  if (!poly_linalg_prepare_system_inputs(
          ctx, &a, &b, n, n, &vector_rhs, vector_out_shape, &vector_out_ndim
      ))
    return NULL;

  PolyUOp *x = poly_lu_solve_prepared(ctx, a, b);
  if (!x) return NULL;
  return vector_rhs ? poly_uop_reshape_symbolic(ctx, x, vector_out_shape, vector_out_ndim) : x;
}

/* The rank test uses the working precision, including for integer inputs.
 * An explicit positive absolute tolerance disables the automatic relative one. */
static PolyUOp *matrix_rank_root(
    PolyCtx *ctx,
    PolyUOp *x,
    double atol,
    double rtol,
    bool hermitian
) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 2 || !isfinite(atol) || atol < 0 || !isfinite(rtol) || (rtol < 0 && rtol != -1))
    return NULL;
  int64_t m = shape[ndim - 2], n = shape[ndim - 1];
  if (hermitian && m != n) return NULL;
  if (!m || !n) return poly_linalg_full(ctx, shape, ndim - 2, POLY_INT64, 0);
  PolyDType dt = poly_linalg_compute_dtype(x, NULL);
  if (rtol == -1)
    rtol = atol > 0 ? 0 : (double)(m > n ? m : n) * (dt.bitsize == 64 ? DBL_EPSILON : FLT_EPSILON);
  x = poly_linalg_cast_compute(ctx, x, dt);
  PolyUOp *s = hermitian ? poly_uop_abs(ctx, eigvalsh_root(ctx, x, false)) : svdvals_root(ctx, x);
  if (!s) return NULL;
  PolyUOp *peak = poly_uop_max_reduce(ctx, s, -1, 1);
  PolyUOp *tol = poly_uop_maximum(
      ctx, poly_uop_const_typed(ctx, dt, atol),
      poly_uop_mul(ctx, peak, poly_uop_const_typed(ctx, dt, rtol))
  );
  return poly_uop_sum_reduce(ctx, poly_uop_cast(ctx, poly_uop_gt(ctx, s, tol), POLY_INT64), -1, 0);
}

PolyTensor *poly_tensor_matrix_rank(
    PolyCtx *ctx,
    PolyTensor *src,
    double atol,
    double rtol,
    bool hermitian
) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, logical ? matrix_rank_root(ctx, src->uop_logical, atol, rtol, hermitian) : NULL,
      matrix_rank_root(ctx, src->uop_physical, atol, rtol, hermitian)
  );
}

static PolyUOp *norm_extreme(
    PolyCtx *ctx,
    PolyUOp *x,
    bool smallest,
    int64_t *axes,
    int count,
    bool keep
) {
  if (!x) return NULL;
  PolyUOp *v =
      max_axes_root(ctx, smallest ? poly_uop_elementwise_neg(ctx, x) : x, axes, count, keep);
  if (!v) return NULL;
  if (smallest) v = poly_uop_elementwise_neg(ctx, v);
  /* Hardware max may discard a NaN depending on operand order. */
  PolyUOp *nan = max_axes_root(ctx, poly_uop_isnan(ctx, x), axes, count, keep);
  return poly_uop_where(ctx, nan, poly_uop_const_typed(ctx, x->dtype, NAN), v);
}

/* Scale independently over each reduction group. For negative orders use
 * min(|x|)/|x| so no power sees an argument larger than one. */
static PolyUOp *vector_norm_root(
    PolyCtx *ctx,
    PolyUOp *x,
    double p,
    int64_t *axes,
    int count,
    bool keep
) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 0 || ndim > POLY_MAX_DIMS || isnan(p) || count < 0 || count > POLY_MAX_DIMS ||
      (count && !axes))
    return NULL;
  bool seen[POLY_MAX_DIMS] = {0}, empty = false;
  for (int i = 0; i < count; i++) {
    int rank = ndim ? ndim : 1;
    int64_t ax = axes[i] < 0 ? axes[i] + rank : axes[i];
    if (ax < 0 || ax >= rank || seen[ax]) return NULL;
    seen[ax] = true;
    int64_t size;
    if (ndim && uop_extent_concrete(poly_uop_shape_dim(ctx, x, ax), &size) && !size) empty = true;
  }
  PolyDType dt = poly_linalg_compute_dtype(x, NULL);
  PolyUOp *a = poly_uop_abs(ctx, poly_linalg_cast_compute(ctx, x, dt));
  PolyUOp *zero = poly_uop_const_typed(ctx, dt, 0);
  PolyUOp *one = poly_uop_const_typed(ctx, dt, 1);
  if (!a || !zero || !one) return NULL;
  if (p == 0)
    return sum_axes_root(ctx, poly_uop_cast(ctx, poly_uop_ne(ctx, a, zero), dt), axes, count, keep);
  if (empty && (p < 0 || isinf(p))) return NULL;
  if (empty || p == 1) return sum_axes_root(ctx, a, axes, count, keep);
  if (isinf(p)) return norm_extreme(ctx, a, p < 0, axes, count, keep);
  if (!ndim || !count) return a;

  PolyUOp *scale = poly_uop_detach(ctx, norm_extreme(ctx, a, p < 0, axes, count, true));
  PolyUOp *valid = poly_uop_where(
      ctx, poly_uop_isfinite(ctx, scale), poly_uop_ne(ctx, scale, zero),
      poly_uop_const_typed(ctx, POLY_BOOL, 0)
  );
  PolyUOp *safe = poly_uop_where(ctx, valid, scale, one);
  PolyUOp *values = poly_uop_where(ctx, valid, a, one);
  PolyUOp *unit = poly_uop_contiguous(
      ctx, p < 0 ? poly_uop_div(ctx, safe, values) : poly_uop_div(ctx, values, safe)
  );
  if (!unit) return NULL;
  double power = fabs(p);
  PolyUOp *terms =
      power == 2 ? poly_uop_square(ctx, unit)
                 : poly_uop_elementwise_scalar_binop(ctx, POLY_OP_POW, unit, dt, power, false);
  PolyUOp *sum = sum_axes_root(ctx, terms, axes, count, true);
  PolyUOp *length =
      power == 2 ? poly_uop_alu1(ctx, POLY_OP_SQRT, sum)
                 : poly_uop_elementwise_scalar_binop(ctx, POLY_OP_POW, sum, dt, 1 / power, false);
  PolyUOp *value = p < 0 ? poly_uop_div(ctx, safe, length) : poly_uop_mul(ctx, safe, length);
  PolyUOp *result = poly_uop_where(ctx, valid, value, scale);
  if (!result || keep) return result;
  PolyUOp *shape[POLY_MAX_DIMS];
  int rank = 0;
  for (int i = 0; i < ndim; i++)
    if (!seen[i]) shape[rank++] = poly_uop_shape_dim(ctx, x, i);
  return poly_uop_reshape_symbolic(ctx, result, shape, rank);
}

PolyTensor *poly_tensor_vector_norm(
    PolyCtx *ctx,
    PolyTensor *src,
    double order,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src,
      logical ? vector_norm_root(ctx, src->uop_logical, order, axes, n_axes, keepdim) : NULL,
      vector_norm_root(ctx, src->uop_physical, order, axes, n_axes, keepdim)
  );
}

/* The unreduced axes keep their input order, including for reversed axes. */
static PolyUOp *matrix_norm_root(PolyCtx *ctx, PolyUOp *x, int order, int row, int col, bool keep) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 2 || ndim > POLY_MAX_DIMS) return NULL;
  if (row < 0) row += ndim;
  if (col < 0) col += ndim;
  if (row < 0 || row >= ndim || col < 0 || col >= ndim || row == col) return NULL;
  int64_t axes[] = {row, col};
  if (order == POLY_NORM_FRO) return vector_norm_root(ctx, x, 2, axes, 2, keep);
  int64_t perm[POLY_MAX_DIMS];
  int count = 0;
  for (int i = 0; i < ndim; i++)
    if (i != row && i != col) perm[count++] = i;
  perm[count++] = row;
  perm[count++] = col;
  PolyUOp *a = poly_linalg_cast_compute(ctx, x, poly_linalg_compute_dtype(x, NULL));
  if (row != ndim - 2 || col != ndim - 1) a = poly_uop_permute(ctx, a, perm, ndim);
  if (!a) return NULL;
  int64_t axis = -1, m, n;
  bool empty_m = uop_extent_concrete(poly_uop_shape_dim(ctx, a, ndim - 2), &m) && m == 0;
  bool empty_n = uop_extent_concrete(poly_uop_shape_dim(ctx, a, ndim - 1), &n) && n == 0;
  PolyUOp *result;
  if (order == 1 || order == -1 || order == POLY_NORM_INF || order == -POLY_NORM_INF) {
    bool columns = order == 1 || order == -1;
    if (columns ? empty_n : empty_m) return NULL;
    PolyUOp *sums = poly_uop_sum_reduce(ctx, poly_uop_abs(ctx, a), columns ? -2 : -1, 0);
    result = norm_extreme(ctx, sums, order < 0, &axis, 1, false);
  } else if (order == 2 || order == -2 || order == POLY_NORM_NUC) {
    if ((empty_m || empty_n) && order != POLY_NORM_NUC) return NULL;
    PolyUOp *s = svdvals_root(ctx, a);
    if (!s) return NULL;
    result = order == POLY_NORM_NUC ? poly_uop_sum_reduce(ctx, s, -1, 0)
                                    : norm_extreme(ctx, s, order < 0, &axis, 1, false);
  } else
    return NULL;
  if (!keep || !result) return result;
  PolyUOp *shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    shape[i] = i == row || i == col ? broadcast_shape_const(ctx, 1) : poly_uop_shape_dim(ctx, x, i);
  return poly_uop_reshape_symbolic(ctx, result, shape, ndim);
}

PolyTensor *poly_tensor_matrix_norm(
    PolyCtx *ctx,
    PolyTensor *src,
    int order,
    int row_axis,
    int col_axis,
    bool keepdim
) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src,
      logical ? matrix_norm_root(ctx, src->uop_logical, order, row_axis, col_axis, keepdim) : NULL,
      matrix_norm_root(ctx, src->uop_physical, order, row_axis, col_axis, keepdim)
  );
}

static PolyUOp *cond_root(PolyCtx *ctx, PolyUOp *x, int order) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 2 || !shape[ndim - 1] || !shape[ndim - 2]) return NULL;
  PolyDType dt = poly_linalg_compute_dtype(x, NULL);
  PolyUOp *a = poly_linalg_cast_compute(ctx, x, dt);
  PolyUOp *inf = poly_uop_const_typed(ctx, dt, INFINITY);
  if (order == 2 || order == -2) {
    PolyUOp *s = svdvals_root(ctx, a);
    int64_t axis = -1;
    if (!s) return NULL;
    PolyUOp *high = poly_uop_max_reduce(ctx, s, -1, 0);
    PolyUOp *low = norm_extreme(ctx, s, true, &axis, 1, false);
    PolyUOp *den = order == 2 ? low : high;
    return poly_uop_where(
        ctx, poly_uop_ne(ctx, den, poly_uop_const_int(ctx, 0)),
        poly_uop_div(ctx, order == 2 ? high : low, den), inf
    );
  }
  if (shape[ndim - 1] != shape[ndim - 2]) return NULL;
  PolyUOp *norm = matrix_norm_root(ctx, a, order, -2, -1, false);
  PolyUOp *inv = inverse_root(ctx, a);
  if (!norm || !inv) return NULL;
  PolyUOp *value = poly_uop_mul(ctx, norm, matrix_norm_root(ctx, inv, order, -2, -1, false));
  return value ? poly_uop_where(ctx, poly_uop_isnan(ctx, value), inf, value) : NULL;
}

PolyTensor *poly_tensor_cond(PolyCtx *ctx, PolyTensor *src, int order) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, logical ? cond_root(ctx, src->uop_logical, order) : NULL,
      cond_root(ctx, src->uop_physical, order)
  );
}

/* Differentiate the truncated inverse in the converged Jacobi coordinates.
 * B = A V. W contains normalized retained columns and raw discarded ones.
 * Inside the retained space, U^T U = I + E gives dual U (I - E) to first
 * order. Between discarded i and retained j, differentiating the invariant
 * subspace of B^T B gives the change of right basis
 *
 *   T_ij = (B_i^T B_j) / (s_j^2 - s_i^2)
 *        = (W_i^T W_j) / (s_j - s_i) / (1 + s_i / s_j).
 *
 * Correct V by V T and W by W T / s_j. This uses only gaps across the
 * cutoff, never between retained singular values. Both corrections vanish
 * at exact convergence and retain the first derivative for fixed rank. */
static int linalg_dual_basis(
    PolyCtx *ctx,
    int64_t k,
    PolyUOp *keep,
    PolyUOp *sigma,
    PolyUOp *s,
    PolyUOp **left,
    PolyUOp **right
) {
  PolyUOp *w = *left, *v = *right;
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *one = poly_uop_const_int(ctx, 1);
  PolyUOp *gram = poly_uop_dot(ctx, poly_transpose_last2(ctx, w), w);
  PolyUOp *rows = poly_transpose_last2(ctx, keep);
  PolyUOp *cross = poly_uop_alu2(ctx, POLY_OP_AND, poly_uop_logical_not(ctx, rows), keep);
  if (!gram || !cross) return -1;
  PolyUOp *si = poly_uop_where(ctx, cross, poly_transpose_last2(ctx, sigma), zero);
  PolyUOp *sj = poly_uop_where(ctx, cross, sigma, one);
  PolyUOp *gap = poly_uop_sub(ctx, sj, si);
  PolyUOp *ratio = poly_uop_div(ctx, si, sj);
  PolyUOp *t = poly_uop_div(
      ctx, poly_uop_div(ctx, poly_uop_where(ctx, cross, gram, zero), gap),
      poly_uop_add(ctx, one, ratio)
  );
  if (!t) return -1;
  PolyUOp *offdiag = poly_uop_where(ctx, poly_uop_eye_dtype(ctx, k, k, POLY_BOOL), zero, gram);
  PolyUOp *within = poly_uop_where(ctx, poly_uop_alu2(ctx, POLY_OP_AND, rows, keep), offdiag, zero);
  PolyUOp *update = poly_uop_sub(ctx, poly_uop_div(ctx, t, s), within);
  if (!update) return -1;
  *left = poly_uop_add(ctx, w, poly_uop_dot(ctx, w, update));
  *right = poly_uop_add(ctx, v, poly_uop_dot(ctx, v, t));
  return *left && *right ? 0 : -1;
}

/* Compute A^+ b or, with no right-hand side, A^+ itself. In the latter
 * case skip the product with an identity of order m. */
static PolyUOp *linalg_min_norm(PolyCtx *ctx, PolyUOp *a, PolyUOp *b, const double *rcond) {
  if (!ctx || !a || (rcond && (!isfinite(*rcond) || *rcond < 0))) return NULL;
  int64_t m, n;
  int a_ndim = poly_uop_ndim(ctx, a);
  if (a_ndim < 2 || a_ndim >= POLY_MAX_DIMS ||
      !uop_extent_concrete(poly_uop_shape_dim(ctx, a, a_ndim - 2), &m) ||
      !uop_extent_concrete(poly_uop_shape_dim(ctx, a, a_ndim - 1), &n) || m < 0 || n < 0)
    return NULL;

  bool vector_rhs = false;
  PolyUOp *vector_out_shape[POLY_MAX_DIMS];
  int vector_out_ndim = 0;
  if (b && !poly_linalg_prepare_system_inputs(
               ctx, &a, &b, m, n, &vector_rhs, vector_out_shape, &vector_out_ndim
           ))
    return NULL;

  PolyDType compute_dt = poly_linalg_compute_dtype(a, b);
  a = poly_linalg_cast_compute(ctx, a, compute_dt);
  if (!a) return NULL;
  if (b) {
    b = poly_linalg_cast_compute(ctx, b, compute_dt);
    if (!b || !m || !n) return NULL;
  } else if (!m || !n)
    return poly_transpose_last2(ctx, a);

  /* Work on the columns of the scaled taller orientation A or A^T.
   * Applying a cutoff to eigenvalues of the Gram matrix would square
   * the singular values and lose recoverable directions. */
  int ndim = poly_uop_ndim(ctx, a);
  if (ndim < 2 || ndim >= POLY_MAX_DIMS) return NULL;
  int64_t k = m < n ? m : n;
  if (k > INT32_MAX || m > INT64_MAX - n) return NULL;
  PolyUOp *magnitude;
  PolyUOp *u = linalg_scaled_input(ctx, a, false, &compute_dt, &magnitude);
  if (!u || !magnitude) return NULL;
  if (m < n) u = poly_transpose_last2(ctx, u);
  PolyUOp *batch[POLY_MAX_DIMS];
  for (int i = 0; i < ndim - 2; i++)
    batch[i] = poly_uop_shape_dim(ctx, a, i);
  PolyUOp *v = poly_uop_eye_dtype(ctx, k, k, compute_dt);
  if (!v) return NULL;
  v = poly_linalg_broadcast_last(ctx, v, batch, ndim - 2, 2);
  if (linalg_jacobi(ctx, m < n ? n : m, k, ndim, JACOBI_SVD, &u, &v) != 0) return NULL;

  /* A relative threshold at or above one rejects every direction. Clamp
   * before narrowing to the compute dtype. Compare in singular-value
   * units and give discarded columns a finite norm derivative. */
  double tol = rcond ? fmin(*rcond, 1.0) : (compute_dt.bitsize == 64 ? 1e-12 : 1e-5);
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *one = poly_uop_const_int(ctx, 1);
  PolyUOp *column_scale = NULL;
  if (tol < sqrt(compute_dt.bitsize == 64 ? DBL_MIN : FLT_MIN)) {
    /* With very small cutoffs a retained column's square may underflow. */
    u = linalg_scaled_input(ctx, u, true, &compute_dt, &column_scale);
    if (!u || !column_scale) return NULL;
  }
  PolyUOp *s2 = poly_uop_sum_reduce(ctx, poly_uop_square(ctx, u), -2, 1);
  if (!s2) return NULL;
  PolyUOp *sigma = poly_uop_alu1(ctx, POLY_OP_SQRT, poly_uop_detach(ctx, s2));
  if (column_scale) sigma = poly_uop_mul(ctx, sigma, column_scale);
  if (!sigma) return NULL;
  PolyUOp *peak = max_axes_root(ctx, sigma, (int64_t[]){ndim - 1}, 1, true);
  if (!peak) return NULL;
  PolyUOp *cutoff = poly_uop_mul(ctx, peak, poly_uop_const_typed(ctx, compute_dt, tol));
  PolyUOp *keep = poly_uop_gt(ctx, sigma, cutoff);
  PolyUOp *norm = poly_uop_alu1(ctx, POLY_OP_SQRT, poly_uop_where(ctx, keep, s2, one));
  if (!norm) return NULL;
  u = poly_uop_div(ctx, u, norm);
  PolyUOp *s = norm;
  if (column_scale) {
    u = poly_uop_mul(ctx, u, poly_uop_where(ctx, keep, one, column_scale));
    s = poly_uop_mul(ctx, norm, poly_uop_where(ctx, keep, column_scale, one));
  }
  if (!u || !s) return NULL;
  /* With a single direction the optimizer can pull the normalization
   * out of the projection, yielding dot(A, b) / (norm * norm * scale).
   * Both parts can overflow even when the answer is one. */
  if (k == 1 && b) u = poly_uop_contiguous(ctx, u);
  if (!u) return NULL;
  if (k > 1 && linalg_dual_basis(ctx, k, keep, sigma, s, &u, &v) != 0) return NULL;

  /* Apply V diag(1/s) U^T to b without sorting or completing a null
   * space. Swap the bases back for underdetermined systems. */
  PolyUOp *unpacked[POLY_MAX_DIMS];
  PolyUOp *projected = poly_transpose_last2(ctx, m < n ? v : u);
  if (b) {
    /* Leave room for sqrt(m) growth of the projection and sqrt(m*n)
     * growth of a singular value. A column can have a huge orthogonal
     * component and a subnormal projection. Separate the entries that
     * would become subnormal after shrinking. Multiplying them by
     * 2^(precision-1) lifts even the smallest one into the normal range. */
    int exponent;
    frexp(sqrt((double)m * (double)n), &exponent);
    bool fp64 = compute_dt.bitsize == 64;
    PolyUOp *shrink = poly_uop_const_typed(ctx, compute_dt, ldexp(1.0, -exponent));
    double cutoff_b = ldexp(fp64 ? DBL_MIN : FLT_MIN, exponent);
    PolyUOp *small =
        poly_uop_gt(ctx, poly_uop_const_typed(ctx, compute_dt, cutoff_b), poly_uop_abs(ctx, b));
    int shift = (fp64 ? DBL_MANT_DIG : FLT_MANT_DIG) - 1;
    PolyUOp *boost = poly_uop_const_typed(ctx, compute_dt, ldexp(1.0, shift));
    PolyUOp *lift = poly_uop_const_typed(ctx, compute_dt, ldexp(1.0, shift + exponent));
    if (!small || !boost || !shrink || !lift) return NULL;
    /* Interleave the ordinary and lifted values in pairs. Keeping the same
     * rank leaves room for the reduction axis of both matrix products. */
    PolyUOp *lo = poly_uop_cast(ctx, arange_default_int(ctx, 0, 2, 1), POLY_BOOL);
    PolyUOp *pick = poly_uop_eq(ctx, lo, poly_unsqueeze_axis(ctx, small, -1));
    PolyUOp *value = poly_uop_where(ctx, pick, poly_unsqueeze_axis(ctx, b, -1), zero);
    PolyUOp *rhs = poly_uop_mul(ctx, value, poly_uop_where(ctx, lo, boost, shrink));
    PolyUOp *packed[POLY_MAX_DIMS];
    for (int i = 0; i < ndim - 2; i++)
      packed[i] = unpacked[i] = batch[i];
    packed[ndim - 2] = broadcast_shape_const(ctx, m);
    unpacked[ndim - 2] = broadcast_shape_const(ctx, n);
    unpacked[ndim - 1] = poly_uop_shape_dim(ctx, b, ndim - 1);
    unpacked[ndim] = broadcast_shape_const(ctx, 2);
    packed[ndim - 1] = poly_uop_mul(ctx, unpacked[ndim - 1], unpacked[ndim]);
    rhs = poly_uop_reshape_symbolic(ctx, rhs, packed, ndim);
    projected = poly_uop_dot(ctx, projected, poly_uop_contiguous(ctx, rhs));
    if (!projected) return NULL;
    /* The maximum must enclose the scaled magnitude. Pulling shrink
     * outside it lets reciprocal folding form s*magnitude first, which
     * can overflow even when the solution is finite. */
    PolyUOp *denom_scale = poly_uop_maximum(ctx, poly_uop_mul(ctx, magnitude, shrink), shrink);
    s = poly_uop_mul(ctx, s, denom_scale);
    /* Both columns share the shrunken denominator. Undo boost/shrink
     * before combining them, after the second projection. */
    magnitude = poly_uop_mul(
        ctx, poly_unsqueeze_axis(ctx, poly_uop_minimum(ctx, magnitude, one), -1),
        poly_uop_where(ctx, lo, lift, one)
    );
  }
  PolyUOp *weights = poly_uop_div(ctx, projected, poly_transpose_last2(ctx, s));
  weights = poly_uop_where(ctx, poly_transpose_last2(ctx, keep), weights, zero);
  PolyUOp *x = poly_uop_dot(ctx, m < n ? u : v, weights);
  if (b) x = poly_uop_reshape_symbolic(ctx, x, unpacked, ndim + 1);
  x = poly_uop_div(ctx, x, magnitude);
  if (b) x = poly_uop_sum_reduce(ctx, x, -1, 0);
  /* Finish both scales before a consumer can factor them out of a
   * reduction. Squaring either scale separately can turn a finite
   * squared norm into inf or NaN. */
  x = poly_uop_contiguous(ctx, x);
  if (!x) return NULL;
  return vector_rhs ? poly_uop_reshape_symbolic(ctx, x, vector_out_shape, vector_out_ndim) : x;
}

PolyUOp *poly_uop_lstsq(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  return b ? linalg_min_norm(ctx, a, b, NULL) : NULL;
}

static int tensor_qr(
    PolyCtx *ctx,
    PolyTensor *src,
    int mode,
    bool stable,
    PolyTensor **out_q,
    PolyTensor **out_r
) {
  if (!out_r || (mode != POLY_QR_R_ONLY && !out_q)) return -1;
  if (out_q) *out_q = NULL;
  *out_r = NULL;
  if (out_q == out_r || !tensor_roots_owned_by_ctx(ctx, src)) return -1;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return -1;

  /* The default preserves the pinned Householder graph on both roots. */
  int (*build)(PolyCtx *, PolyUOp *, int, PolyUOp **, PolyUOp **) =
      stable ? qr_scaled : poly_uop_qr_ex;
  PolyUOp *logical_q = NULL, *logical_r = NULL;
  PolyUOp *physical_q = NULL, *physical_r = NULL;
  if (build(ctx, src->uop_physical, mode, &physical_q, &physical_r) != 0 ||
      (build_logical && build(ctx, src->uop_logical, mode, &logical_q, &logical_r) != 0))
    return -1;

  PolyTensor *r = tensor_unary_result(ctx, src, logical_r, physical_r);
  if (!r) return -1;
  if (mode == POLY_QR_R_ONLY) {
    *out_r = r;
    return 0;
  }
  PolyTensor *q = tensor_unary_result(ctx, src, logical_q, physical_q);
  if (!q) {
    poly_tensor_release(r);
    return -1;
  }
  *out_q = q;
  *out_r = r;
  return 0;
}

int poly_tensor_qr_ex(
    PolyCtx *ctx,
    PolyTensor *src,
    int mode,
    PolyTensor **out_q,
    PolyTensor **out_r
) {
  return tensor_qr(ctx, src, mode, false, out_q, out_r);
}

int poly_tensor_qr_stable(
    PolyCtx *ctx,
    PolyTensor *src,
    int mode,
    PolyTensor **out_q,
    PolyTensor **out_r
) {
  return tensor_qr(ctx, src, mode, true, out_q, out_r);
}

PolyTensor *poly_tensor_triangular_solve(
    PolyCtx *ctx,
    PolyTensor *a,
    PolyTensor *b,
    int upper,
    int transpose_a,
    int unit_diagonal
) {
  if (!tensor_roots_owned_by_ctx(ctx, a) || !tensor_roots_owned_by_ctx(ctx, b)) return NULL;
  PolyTensor *inputs[2] = {a, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_triangular_solve(
      ctx, a->uop_physical, b->uop_physical, upper, transpose_a, unit_diagonal
  );
  PolyUOp *logical =
      build_logical ? poly_uop_triangular_solve(
                          ctx, a->uop_logical, b->uop_logical, upper, transpose_a, unit_diagonal
                      )
                    : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 2);
}

PolyTensor *poly_tensor_cholesky(PolyCtx *ctx, PolyTensor *src, int upper) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_cholesky(ctx, src->uop_physical, upper);
  PolyUOp *logical = build_logical ? poly_uop_cholesky(ctx, src->uop_logical, upper) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_cholesky_solve(PolyCtx *ctx, PolyTensor *chol, PolyTensor *b, int upper) {
  if (!tensor_roots_owned_by_ctx(ctx, chol) || !tensor_roots_owned_by_ctx(ctx, b)) return NULL;
  PolyTensor *inputs[2] = {chol, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_cholesky_solve(ctx, chol->uop_physical, b->uop_physical, upper);
  PolyUOp *logical =
      build_logical ? poly_uop_cholesky_solve(ctx, chol->uop_logical, b->uop_logical, upper) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 2);
}

PolyTensor *poly_tensor_solve(PolyCtx *ctx, PolyTensor *a, PolyTensor *b) {
  if (!tensor_roots_owned_by_ctx(ctx, a) || !tensor_roots_owned_by_ctx(ctx, b)) return NULL;
  PolyTensor *inputs[2] = {a, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_solve(ctx, a->uop_physical, b->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_solve(ctx, a->uop_logical, b->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 2);
}

static PolyTensor *tensor_min_norm(
    PolyCtx *ctx,
    PolyTensor *a,
    PolyTensor *b,
    const double *rcond
) {
  if (!tensor_roots_owned_by_ctx(ctx, a) || (b && !tensor_roots_owned_by_ctx(ctx, b))) return NULL;
  PolyTensor *inputs[2] = {a, b};
  int count = b ? 2 : 1;
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, count);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = linalg_min_norm(ctx, a->uop_physical, b ? b->uop_physical : NULL, rcond);
  PolyUOp *logical =
      build_logical ? linalg_min_norm(ctx, a->uop_logical, b ? b->uop_logical : NULL, rcond) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, count);
}

PolyTensor *poly_tensor_lstsq(PolyCtx *ctx, PolyTensor *a, PolyTensor *b) {
  return b ? tensor_min_norm(ctx, a, b, NULL) : NULL;
}

PolyTensor *poly_tensor_lstsq_rcond(PolyCtx *ctx, PolyTensor *a, PolyTensor *b, double rcond) {
  return b ? tensor_min_norm(ctx, a, b, &rcond) : NULL;
}

PolyTensor *poly_tensor_pinv(PolyCtx *ctx, PolyTensor *a) {
  return tensor_min_norm(ctx, a, NULL, NULL);
}

PolyTensor *poly_tensor_pinv_rcond(PolyCtx *ctx, PolyTensor *a, double rcond) {
  return tensor_min_norm(ctx, a, NULL, &rcond);
}

/* Softmax */

static PolyUOp *softmax_root(
    PolyCtx *ctx,
    PolyUOp *x,
    int axis,
    const PolyDType *dtype,
    bool logarithmic
) {
  if (!ctx || !x) return NULL;
  int64_t axis64 = axis;
  /* Pinned mixin/op.py:_softmax shifts in the input dtype. Casting before
   * subtraction can round distinct large logits to the same value. Keep
   * ordinary keepdim broadcasting to retain exact symbolic dimensions. */
  PolyUOp *m = max_axes_root(ctx, x, &axis64, 1, true);
  m = m ? poly_uop_detach(ctx, m) : NULL;
  PolyUOp *shifted = m ? poly_uop_sub(ctx, x, m) : NULL;
  if (shifted && dtype) shifted = poly_uop_cast(ctx, shifted, *dtype);
  PolyUOp *e = shifted ? poly_uop_exp(ctx, shifted) : NULL;
  PolyUOp *sum = e ? sum_axes_root(ctx, e, &axis64, 1, true) : NULL;
  if (!sum) return NULL;
  if (logarithmic) {
    PolyUOp *log_sum = poly_uop_log(ctx, sum);
    return log_sum ? poly_uop_sub(ctx, shifted, log_sum) : NULL;
  }
  PolyUOp *reciprocal = poly_uop_alu1(ctx, POLY_OP_RECIPROCAL, sum);
  return reciprocal ? poly_uop_mul(ctx, e, reciprocal) : NULL;
}

PolyUOp *poly_uop_softmax(PolyCtx *ctx, PolyUOp *x, int axis) {
  return softmax_root(ctx, x, axis, NULL, false);
}

PolyUOp *poly_uop_log_softmax(PolyCtx *ctx, PolyUOp *x, int axis) {
  return softmax_root(ctx, x, axis, NULL, true);
}

/* The Tensor boundary applies composed Tensor methods independently to the retained logical
 * root and exact current physical occurrence. This is the same ordered
 * Tensor.uop construction as tinygrad's _apply_uop (tensor.py:128-140);
 * frontends receive a complete PolyTensor and perform no identity
 * substitution. */
PolyTensor *poly_tensor_exp(PolyCtx *ctx, PolyTensor *src) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *logical = build_logical ? poly_uop_exp(ctx, src->uop_logical) : NULL;
  PolyUOp *physical = poly_uop_exp(ctx, current);
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_log(PolyCtx *ctx, PolyTensor *src) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *logical = build_logical ? poly_uop_log(ctx, src->uop_logical) : NULL;
  PolyUOp *physical = poly_uop_log(ctx, current);
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_cos(PolyCtx *ctx, PolyTensor *src) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_cos(ctx, src->uop_logical) : NULL,
      poly_uop_cos(ctx, current)
  );
}

PolyTensor *poly_tensor_tan(PolyCtx *ctx, PolyTensor *src) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_tan(ctx, src->uop_logical) : NULL,
      poly_uop_tan(ctx, current)
  );
}

/* Tensor._apply_uop: paired ownership for existing ElementwiseMixin programs. */
#define TENSOR_UNARY_COMPOSITION(name, build)                                                      \
  PolyTensor *poly_tensor_##name(PolyCtx *ctx, PolyTensor *src) {                                  \
    int logical = tensor_unary_builds_logical(ctx, src);                                           \
    if (logical < 0 || !tensor_current_uop(src)) return NULL;                                      \
    return tensor_unary_result(                                                                    \
        ctx, src, logical ? build(ctx, src->uop_logical) : NULL, build(ctx, src->uop_physical)     \
    );                                                                                             \
  }
TENSOR_UNARY_COMPOSITION(svdvals, svdvals_root)
TENSOR_UNARY_COMPOSITION(det, determinant_root)
TENSOR_UNARY_COMPOSITION(inv, inverse_root)
TENSOR_UNARY_COMPOSITION(abs, poly_uop_abs)
TENSOR_UNARY_COMPOSITION(sign, poly_uop_sign)
TENSOR_UNARY_COMPOSITION(floor, poly_uop_floor)
TENSOR_UNARY_COMPOSITION(ceil, poly_uop_ceil)
TENSOR_UNARY_COMPOSITION(round, poly_uop_round)
TENSOR_UNARY_COMPOSITION(isnan, poly_uop_isnan)
TENSOR_UNARY_COMPOSITION(isinf, poly_uop_isinf)
TENSOR_UNARY_COMPOSITION(mish, poly_uop_mish)
TENSOR_UNARY_COMPOSITION(hardswish, poly_uop_hardswish)
TENSOR_UNARY_COMPOSITION(square, poly_uop_square)
TENSOR_UNARY_COMPOSITION(rsqrt, poly_uop_rsqrt)
TENSOR_UNARY_COMPOSITION(relu6, poly_uop_relu6)
TENSOR_UNARY_COMPOSITION(logical_not, poly_uop_logical_not)
TENSOR_UNARY_COMPOSITION(neg, poly_uop_elementwise_neg)
#undef TENSOR_UNARY_COMPOSITION

PolyTensor *poly_tensor_reciprocal(PolyCtx *ctx, PolyTensor *src) {
  return poly_tensor_alu1(ctx, POLY_OP_RECIPROCAL, src);
}

PolyTensor *poly_tensor_arange_int(
    PolyCtx *ctx,
    int64_t start,
    int64_t stop,
    int64_t step,
    PolyDType dtype,
    PolyDevice device
) {
  PolyUOp *value = poly_uop_arange_int_dtype(ctx, start, stop, step, dtype);
  return value ? poly_tensor_create_with_roots(ctx, value, value, POLY_TENSOR_VALUE, device) : NULL;
}

PolyTensor *poly_tensor_arange_float(
    PolyCtx *ctx,
    double start,
    double stop,
    double step,
    PolyDType dtype,
    PolyDevice device
) {
  PolyUOp *value = poly_uop_arange_float_dtype(ctx, start, stop, step, dtype);
  return value ? poly_tensor_create_with_roots(ctx, value, value, POLY_TENSOR_VALUE, device) : NULL;
}

#define TENSOR_TRIANGULAR(name)                                                                    \
  PolyTensor *poly_tensor_##name(PolyCtx *ctx, PolyTensor *src, int diagonal) {                    \
    int logical = tensor_unary_builds_logical(ctx, src);                                           \
    if (logical < 0 || !tensor_current_uop(src)) return NULL;                                      \
    return tensor_unary_result(                                                                    \
        ctx, src, logical ? poly_uop_##name(ctx, src->uop_logical, diagonal) : NULL,               \
        poly_uop_##name(ctx, src->uop_physical, diagonal)                                          \
    );                                                                                             \
  }
TENSOR_TRIANGULAR(triu)
TENSOR_TRIANGULAR(tril)
#undef TENSOR_TRIANGULAR

#define TENSOR_SCALAR_COMPOSITION(name, build)                                                     \
  PolyTensor *poly_tensor_##name(PolyCtx *ctx, PolyTensor *src, double value) {                    \
    int logical = tensor_unary_builds_logical(ctx, src);                                           \
    if (logical < 0 || !tensor_current_uop(src)) return NULL;                                      \
    return tensor_unary_result(                                                                    \
        ctx, src, logical ? build(ctx, src->uop_logical, value) : NULL,                            \
        build(ctx, src->uop_physical, value)                                                       \
    );                                                                                             \
  }
TENSOR_SCALAR_COMPOSITION(softplus, poly_uop_softplus)
TENSOR_SCALAR_COMPOSITION(elu, poly_uop_elu)
TENSOR_SCALAR_COMPOSITION(leaky_relu, poly_uop_leaky_relu)
#undef TENSOR_SCALAR_COMPOSITION

#define TENSOR_BINARY_COMPOSITION(name, build)                                                     \
  PolyTensor *poly_tensor_##name(PolyCtx *ctx, PolyTensor *a, PolyTensor *b) {                     \
    if (!tensor_roots_owned_by_ctx(ctx, a) || !tensor_roots_owned_by_ctx(ctx, b)) return NULL;     \
    PolyTensor *inputs[] = {a, b};                                                                 \
    int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);                               \
    if (logical < 0) return NULL;                                                                  \
    return tensor_composite_result(                                                                \
        ctx, logical ? build(ctx, a->uop_logical, b->uop_logical) : NULL,                          \
        build(ctx, a->uop_physical, b->uop_physical), inputs, 2                                    \
    );                                                                                             \
  }
TENSOR_BINARY_COMPOSITION(leaky_relu_tensor, poly_uop_leaky_relu_tensor)
TENSOR_BINARY_COMPOSITION(elu_tensor, poly_uop_elu_tensor)
TENSOR_BINARY_COMPOSITION(logaddexp, poly_uop_logaddexp)
TENSOR_BINARY_COMPOSITION(eq, poly_uop_eq)
TENSOR_BINARY_COMPOSITION(ge, poly_uop_ge)
TENSOR_BINARY_COMPOSITION(le, poly_uop_le)
TENSOR_BINARY_COMPOSITION(triu_tensor, poly_uop_triu_uop)
TENSOR_BINARY_COMPOSITION(tril_tensor, poly_uop_tril_uop)
#undef TENSOR_BINARY_COMPOSITION

/* Optional parameters stay absent in both graphs; never substitute infinities
 * for omitted clamp bounds or a stored scalar for a Tensor reciprocal. */
#define TENSOR_TERNARY_COMPOSITION(name, build, valid)                                             \
  PolyTensor *poly_tensor_##name(PolyCtx *ctx, PolyTensor *x, PolyTensor *a, PolyTensor *b) {      \
    if (!tensor_roots_owned_by_ctx(ctx, x) || !(valid) ||                                          \
        (a && !tensor_roots_owned_by_ctx(ctx, a)) || (b && !tensor_roots_owned_by_ctx(ctx, b)))    \
      return NULL;                                                                                 \
    PolyTensor *inputs[] = {x, a, b};                                                              \
    int logical = poly_tensor_result_builds_logical(ctx, inputs, 3);                               \
    if (logical < 0) return NULL;                                                                  \
    return tensor_composite_result(                                                                \
        ctx,                                                                                       \
        logical ? build(ctx, x->uop_logical, a ? a->uop_logical : NULL, b ? b->uop_logical : NULL) \
                : NULL,                                                                            \
        build(ctx, x->uop_physical, a ? a->uop_physical : NULL, b ? b->uop_physical : NULL),       \
        inputs, 3                                                                                  \
    );                                                                                             \
  }
TENSOR_TERNARY_COMPOSITION(softplus_tensor, poly_uop_softplus_tensor, a)
TENSOR_TERNARY_COMPOSITION(clamp, poly_uop_clamp_tensor, a || b)
TENSOR_TERNARY_COMPOSITION(hardsigmoid, poly_uop_hardsigmoid_tensor, a &&b)
#undef TENSOR_TERNARY_COMPOSITION

PolyTensor *poly_tensor_isinf_flags(PolyCtx *ctx, PolyTensor *src, bool positive, bool negative) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0 || !tensor_current_uop(src)) return NULL;
  return tensor_unary_result(
      ctx, src, logical ? poly_uop_isinf_flags(ctx, src->uop_logical, positive, negative) : NULL,
      poly_uop_isinf_flags(ctx, src->uop_physical, positive, negative)
  );
}

PolyTensor *poly_tensor_repeat(PolyCtx *ctx, PolyTensor *src, const int64_t *repeats, int count) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0 || !tensor_current_uop(src) || (count && !repeats)) return NULL;
  return tensor_unary_result(
      ctx, src, logical ? poly_uop_repeat(ctx, src->uop_logical, repeats, count) : NULL,
      poly_uop_repeat(ctx, src->uop_physical, repeats, count)
  );
}

PolyTensor *poly_tensor_repeat_interleave(PolyCtx *ctx, PolyTensor *src, int repeats, int dim) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0 || !tensor_current_uop(src)) return NULL;
  return tensor_unary_result(
      ctx, src, logical ? poly_uop_repeat_interleave(ctx, src->uop_logical, repeats, dim) : NULL,
      poly_uop_repeat_interleave(ctx, src->uop_physical, repeats, dim)
  );
}

PolyTensor *poly_tensor_log10(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_log10(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_log10(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_atanh(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_atanh(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_atanh(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_asinh(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_asinh(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_asinh(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_acosh(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_acosh(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_acosh(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_asin(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_asin(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_asin(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_acos(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_acos(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_acos(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_atan(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_atan(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_atan(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_logsigmoid(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_logsigmoid(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_logsigmoid(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_sinh(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_sinh(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_sinh(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_cosh(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_cosh(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_cosh(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_erf(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_erf(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_erf(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_erfc(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_erfc(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_erfc(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_erfinv(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_erfinv(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_erfinv(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_ndtri(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_ndtri(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_ndtri(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_ndtri_exp(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_ndtri_exp(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_ndtri_exp(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_log_erfcx(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_log_erfcx(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_log_erfcx(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_log_ndtr(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_log_ndtr(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_log_ndtr(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_digamma(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_digamma(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_digamma(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_lgamma(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_lgamma(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_lgamma(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 1);
}

PolyTensor *poly_tensor_softsign(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_softsign(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_softsign(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_isfinite(PolyCtx *ctx, PolyTensor *x) {
  PolyTensor *inputs[1] = {x};
  int n_inputs = 1;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_isfinite(ctx, x->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_isfinite(ctx, x->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_celu(PolyCtx *ctx, PolyTensor *x, PolyTensor *alpha) {
  PolyTensor *inputs[2] = {x, alpha};
  int n_inputs = 2;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_celu(ctx, x->uop_physical, alpha->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_celu(ctx, x->uop_logical, alpha->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_selu(PolyCtx *ctx, PolyTensor *x, PolyTensor *alpha, PolyTensor *gamma) {
  PolyTensor *inputs[3] = {x, alpha, gamma};
  int n_inputs = 3;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_selu(ctx, x->uop_physical, alpha->uop_physical, gamma->uop_physical);
  PolyUOp *logical =
      build_logical ? poly_uop_selu(ctx, x->uop_logical, alpha->uop_logical, gamma->uop_logical)
                    : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_copysign(PolyCtx *ctx, PolyTensor *x, PolyTensor *other) {
  PolyTensor *inputs[2] = {x, other};
  int n_inputs = 2;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_copysign(ctx, x->uop_physical, other->uop_physical);
  PolyUOp *logical =
      build_logical ? poly_uop_copysign(ctx, x->uop_logical, other->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_lerp(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *end,
    PolyTensor *weight,
    bool scalar_weight
) {
  PolyTensor *inputs[3] = {x, end, weight};
  int n_inputs = 3;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical =
      poly_uop_lerp(ctx, x->uop_physical, end->uop_physical, weight->uop_physical, scalar_weight);
  PolyUOp *logical =
      build_logical
          ? poly_uop_lerp(ctx, x->uop_logical, end->uop_logical, weight->uop_logical, scalar_weight)
          : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_isclose(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *other,
    PolyTensor *rtol,
    PolyTensor *atol,
    bool equal_nan
) {
  PolyTensor *inputs[4] = {x, other, rtol, atol};
  int n_inputs = 4;

  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_isclose(
      ctx, x->uop_physical, other->uop_physical, rtol->uop_physical, atol->uop_physical, equal_nan
  );
  PolyUOp *logical = build_logical ? poly_uop_isclose(
                                         ctx, x->uop_logical, other->uop_logical, rtol->uop_logical,
                                         atol->uop_logical, equal_nan
                                     )
                                   : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_binary_crossentropy(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    int reduction
) {
  PolyTensor *inputs[] = {x, target};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p = poly_uop_binary_crossentropy(ctx, x->uop_physical, target->uop_physical, reduction);
  PolyUOp *l =
      logical ? poly_uop_binary_crossentropy(ctx, x->uop_logical, target->uop_logical, reduction)
              : NULL;
  return tensor_composite_result(ctx, l, p, inputs, 2);
}

/* Tensor wrappers own runtime admission and both graph roots; model builders
 * and frontends must not reconstruct one side of these loss programs. */
PolyTensor *poly_tensor_cross_entropy(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    int axis,
    int reduction,
    double smoothing
) {
  PolyTensor *inputs[] = {x, target};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p =
      cross_entropy(ctx, x->uop_physical, target->uop_physical, axis, reduction, smoothing);
  PolyUOp *l =
      logical ? cross_entropy(ctx, x->uop_logical, target->uop_logical, axis, reduction, smoothing)
              : NULL;
  return tensor_composite_result(ctx, l, p, inputs, 2);
}

PolyTensor *poly_tensor_mse_loss(PolyCtx *ctx, PolyTensor *x, PolyTensor *target) {
  PolyTensor *inputs[] = {x, target};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p = poly_uop_mse_loss(ctx, x->uop_physical, target->uop_physical);
  PolyUOp *l = logical ? poly_uop_mse_loss(ctx, x->uop_logical, target->uop_logical) : NULL;
  return tensor_composite_result(ctx, l, p, inputs, 2);
}

PolyTensor *poly_tensor_binary_crossentropy_logits(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    PolyTensor *weight,
    int reduction
) {
  PolyTensor *inputs[3] = {x, target};
  int n_inputs = 2;
  if (weight) inputs[n_inputs++] = weight;
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_binary_crossentropy_logits(
      ctx, x->uop_physical, target->uop_physical, weight ? weight->uop_physical : NULL, reduction
  );
  PolyUOp *logical = build_logical ? poly_uop_binary_crossentropy_logits(
                                         ctx, x->uop_logical, target->uop_logical,
                                         weight ? weight->uop_logical : NULL, reduction
                                     )
                                   : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_nll_loss(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    PolyTensor *weight,
    PolyTensor *ignore_index,
    int reduction
) {
  PolyTensor *inputs[4] = {x, target};
  int n_inputs = 2;
  if (weight) inputs[n_inputs++] = weight;
  if (ignore_index) inputs[n_inputs++] = ignore_index;
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_nll_loss(
      ctx, x->uop_physical, target->uop_physical, weight ? weight->uop_physical : NULL,
      ignore_index ? ignore_index->uop_physical : NULL, reduction
  );
  PolyUOp *logical = build_logical ? poly_uop_nll_loss(
                                         ctx, x->uop_logical, target->uop_logical,
                                         weight ? weight->uop_logical : NULL,
                                         ignore_index ? ignore_index->uop_logical : NULL, reduction
                                     )
                                   : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, n_inputs);
}

PolyTensor *poly_tensor_log1p(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_log1p(ctx, src->uop_logical) : NULL,
      poly_uop_log1p(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_expm1(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_expm1(ctx, src->uop_logical) : NULL,
      poly_uop_expm1(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_gelu(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_gelu(ctx, src->uop_logical) : NULL,
      poly_uop_gelu(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_relu(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  /* Pinned relu is `(self > 0).where(self, 0)`
   * (mixin/elementwise.py:656-665). */
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_relu(ctx, src->uop_logical) : NULL,
      poly_uop_relu(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_sigmoid(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  /* Pinned sigmoid uses reciprocal(1 + exp2(x * -1/log(2)))
   * (mixin/elementwise.py:667-677). */
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_sigmoid(ctx, src->uop_logical) : NULL,
      poly_uop_sigmoid(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_tanh(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  /* Shared cancellation-free composition (PG-DIV-018). */
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_tanh(ctx, src->uop_logical) : NULL,
      poly_uop_tanh(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_silu(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  /* Pinned silu/swish is self*self.sigmoid()
   * (mixin/elementwise.py:780-800). */
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_silu(ctx, src->uop_logical) : NULL,
      poly_uop_silu(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_quick_gelu(PolyCtx *ctx, PolyTensor *src) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, build_logical ? poly_uop_quick_gelu(ctx, src->uop_logical) : NULL,
      poly_uop_quick_gelu(ctx, src->uop_physical)
  );
}

PolyTensor *poly_tensor_detach(PolyCtx *ctx, PolyTensor *src) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyTensor *out = tensor_unary_result(
      ctx, src, build_logical ? poly_uop_detach(ctx, src->uop_logical) : NULL,
      poly_uop_detach(ctx, current)
  );
  if (!out) return NULL;
  return out;
}

PolyTensor *poly_tensor_contiguous_backward(PolyCtx *ctx, PolyTensor *src) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  /* Pinned ElementwiseMixin.contiguous_backward is exactly one
   * alu(Ops.CONTIGUOUS_BACKWARD) (mixin/elementwise.py:64-68). Apply the
   * same unary UOp independently to Polygrad's retained and executable roots. */
  PolyUOp *physical =
      poly_uop1(ctx, POLY_OP_CONTIGUOUS_BACKWARD, current->dtype, current, poly_arg_none());
  PolyUOp *logical = build_logical ? poly_uop1(
                                         ctx, POLY_OP_CONTIGUOUS_BACKWARD, src->uop_logical->dtype,
                                         src->uop_logical, poly_arg_none()
                                     )
                                   : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_sum_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    const PolyDType *dtype
) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *logical = build_logical
                         ? sum_axes_root_dtype(ctx, src->uop_logical, axes, n_axes, keepdim, dtype)
                         : NULL;
  PolyUOp *physical = sum_axes_root_dtype(ctx, current, axes, n_axes, keepdim, dtype);
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_sum(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  return poly_tensor_sum_dtype(ctx, src, axes, n_axes, keepdim, NULL);
}

PolyTensor *poly_tensor_mean(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  /* OpMixin.mean uses exact reduced extents, including runtime Variables.
   * Frontend max-shape metadata must not become the divisor. */
  return tensor_unary_result(
      ctx, src,
      build_logical ? poly_uop_mean_axes(ctx, src->uop_logical, axes, n_axes, keepdim) : NULL,
      poly_uop_mean_axes(ctx, current, axes, n_axes, keepdim)
  );
}

PolyTensor *poly_tensor_var_axes(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    PolyTensor *correction
) {
  if (!tensor_roots_owned_by_ctx(ctx, src) || !tensor_roots_owned_by_ctx(ctx, correction))
    return NULL;
  PolyTensor *inputs[] = {src, correction};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  return tensor_composite_result(
      ctx,
      logical
          ? poly_uop_var_axes(ctx, src->uop_logical, axes, n_axes, keepdim, correction->uop_logical)
          : NULL,
      poly_uop_var_axes(ctx, src->uop_physical, axes, n_axes, keepdim, correction->uop_physical),
      inputs, 2
  );
}

static PolyTensor *tensor_extremum(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    bool minimum
) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  /* Pinned OpMixin.min is _inverse().max(...)._inverse(). Integer inverse
   * is bitwise, not negation: zero unsigned and signed minima cannot negate. */
  PolyUOp *logical = build_logical ? src->uop_logical : NULL;
  if (minimum) {
    if (build_logical) logical = poly_uop_elementwise_inverse(ctx, logical);
    current = poly_uop_elementwise_inverse(ctx, current);
  }
  logical = build_logical ? max_axes_root(ctx, logical, axes, n_axes, keepdim) : NULL;
  PolyUOp *physical = max_axes_root(ctx, current, axes, n_axes, keepdim);
  if (minimum) {
    if (build_logical) logical = poly_uop_elementwise_inverse(ctx, logical);
    physical = poly_uop_elementwise_inverse(ctx, physical);
  }
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_max(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  return tensor_extremum(ctx, src, axes, n_axes, keepdim, false);
}

PolyTensor *poly_tensor_min(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  return tensor_extremum(ctx, src, axes, n_axes, keepdim, true);
}

/* ReduceMixin.any/all: convert values to bool, then ordinary MAX/MUL. */
static PolyTensor *tensor_boolean_reduce(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    PolyOps op
) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  PolyUOp *physical = poly_uop_cast(ctx, src->uop_physical, POLY_BOOL);
  PolyUOp *portable = logical ? poly_uop_cast(ctx, src->uop_logical, POLY_BOOL) : NULL;
  physical = physical ? reduce_axes_root(ctx, physical, op, axes, n_axes, keepdim) : NULL;
  portable = portable ? reduce_axes_root(ctx, portable, op, axes, n_axes, keepdim) : NULL;
  return tensor_unary_result(ctx, src, portable, physical);
}

PolyTensor *poly_tensor_all(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  return tensor_boolean_reduce(ctx, src, axes, n_axes, keepdim, POLY_OP_MUL);
}

PolyTensor *poly_tensor_any(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  return tensor_boolean_reduce(ctx, src, axes, n_axes, keepdim, POLY_OP_MAX);
}

static PolyTensor *tensor_scan(PolyCtx *ctx, PolyTensor *src, int axis, PolyOps op) {
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return tensor_unary_result(
      ctx, src, logical ? poly_uop_split_cumalu(ctx, src->uop_logical, axis, op) : NULL,
      poly_uop_split_cumalu(ctx, src->uop_physical, axis, op)
  );
}

PolyTensor *poly_tensor_cumsum(PolyCtx *ctx, PolyTensor *src, int axis) {
  return tensor_scan(ctx, src, axis, POLY_OP_ADD);
}

PolyTensor *poly_tensor_cumprod(PolyCtx *ctx, PolyTensor *src, int axis) {
  return tensor_scan(ctx, src, axis, POLY_OP_MUL);
}

/* OpMixin.cummax/cummin (op.py:801-835). Descending positions select the
 * first matching occurrence, including ties; indices aren't a second scan
 * algorithm and values remain built by _split_cumalu. */
static int cum_extremum(
    PolyCtx *ctx,
    PolyUOp *x,
    int axis,
    bool minimum,
    PolyUOp **values,
    PolyUOp **indices
) {
  if (minimum) x = poly_uop_elementwise_inverse(ctx, x);
  if (!x) return -1;
  PolyUOp *v = poly_uop_split_cumalu(ctx, x, axis, POLY_OP_MAX);
  if (!v) return -1;
  int ndim = poly_uop_ndim(ctx, x);
  PolyUOp *idx;
  if (ndim < 0) return -1;
  if (ndim == 0) {
    idx = poly_uop_const_typed(ctx, POLY_INT32, 0);
  } else {
    if (axis < 0) axis += ndim;
    if (ndim >= POLY_MAX_DIMS) return -1;
    PolyUOp *xt = scan_transpose(ctx, x, axis), *vt = scan_transpose(ctx, v, axis);
    int64_t shape[POLY_MAX_DIMS];
    if (!xt || !vt || uop_shape(ctx, xt, shape) != ndim) return -1;
    int64_t n = shape[ndim - 1];
    shape[ndim] = 1;
    PolyUOp *lhs = poly_uop_reshape(ctx, xt, shape, ndim + 1);
    shape[ndim - 1] = 1;
    shape[ndim] = n;
    PolyUOp *rhs = poly_uop_reshape(ctx, vt, shape, ndim + 1);
    PolyUOp *ones = poly_uop_full_int_dtype(ctx, (int64_t[]){n, n}, 2, 1, POLY_BOOL);
    PolyUOp *triangle = ones ? poly_uop_triu(ctx, ones, 0) : NULL;
    PolyUOp *match = lhs && rhs ? poly_uop_eq(ctx, lhs, rhs) : NULL;
    match = match && triangle ? poly_uop_mul(ctx, match, triangle) : NULL;
    PolyUOp *pos = arange_default_int(ctx, n, 0, -1);
    pos = pos ? poly_uop_reshape(ctx, pos, (int64_t[]){n, 1}, 2) : NULL;
    idx = match && pos ? poly_uop_mul(ctx, match, pos) : NULL;
    int64_t reduce_axis = ndim - 1;
    idx = idx ? max_axes_root(ctx, idx, &reduce_axis, 1, false) : NULL;
    idx = idx ? poly_uop_mul(ctx, idx, poly_uop_const_int(ctx, -1)) : NULL;
    idx = idx ? poly_uop_add(ctx, idx, poly_uop_const_int(ctx, n)) : NULL;
    idx = idx ? poly_uop_cast(ctx, idx, POLY_INT32) : NULL;
    idx = idx ? scan_transpose(ctx, idx, axis) : NULL;
  }
  if (minimum) v = poly_uop_elementwise_inverse(ctx, v);
  if (!v || !idx) return -1;
  *values = v;
  *indices = idx;
  return 0;
}

static int tensor_cum_extremum(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    bool minimum,
    PolyTensor **out_values,
    PolyTensor **out_indices
) {
  if (!out_values || !out_indices || out_values == out_indices) return -1;
  *out_values = NULL;
  *out_indices = NULL;
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return -1;
  PolyUOp *lv = NULL, *li = NULL, *pv = NULL, *pi = NULL;
  if (cum_extremum(ctx, src->uop_physical, axis, minimum, &pv, &pi) != 0 ||
      (logical && cum_extremum(ctx, src->uop_logical, axis, minimum, &lv, &li) != 0))
    return -1;
  PolyTensor *v = tensor_unary_result(ctx, src, lv, pv);
  PolyTensor *i = v ? tensor_unary_result(ctx, src, li, pi) : NULL;
  /* Publish the pair only after both handles exist; failure owns no output. */
  if (!v || !i) {
    poly_tensor_release(v);
    return -1;
  }
  *out_values = v;
  *out_indices = i;
  return 0;
}

int poly_tensor_cummax(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    PolyTensor **values,
    PolyTensor **indices
) {
  return tensor_cum_extremum(ctx, src, axis, false, values, indices);
}

int poly_tensor_cummin(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    PolyTensor **values,
    PolyTensor **indices
) {
  return tensor_cum_extremum(ctx, src, axis, true, values, indices);
}

PolyTensor *poly_tensor_minimum(PolyCtx *ctx, PolyTensor *a, PolyTensor *b) {
  PolyTensor *inputs[2] = {a, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *a_current = tensor_current_uop(a);
  PolyUOp *b_current = tensor_current_uop(b);
  if (!a_current || !b_current) return NULL;
  /* Pinned Tensor._apply_uop consumes ordered current Tensor.uop operands and
   * minimum is inverse -> maximum -> inverse
   * (tensor.py:128-140; mixin/elementwise.py:366-393). The Tensor boundary builds that
   * program independently for each retained/executable root. */
  PolyUOp *logical = build_logical ? poly_uop_minimum(ctx, a->uop_logical, b->uop_logical) : NULL;
  PolyUOp *physical = poly_uop_minimum(ctx, a_current, b_current);
  if (!physical || (build_logical && !logical)) return NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 2);
}

PolyTensor *poly_tensor_dot_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    const PolyDType *dtype
) {
  PolyTensor *inputs[2] = {src, weight};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  PolyUOp *weight_current = tensor_current_uop(weight);
  if (!current || !weight_current) return NULL;
  PolyUOp *logical =
      build_logical ? poly_uop_dot_dtype(ctx, src->uop_logical, weight->uop_logical, dtype) : NULL;
  PolyUOp *physical = poly_uop_dot_dtype(ctx, current, weight_current, dtype);
  return tensor_composite_result(ctx, logical, physical, inputs, 2);
}

PolyTensor *poly_tensor_dot(PolyCtx *ctx, PolyTensor *src, PolyTensor *weight) {
  return poly_tensor_dot_dtype(ctx, src, weight, NULL);
}

PolyTensor *poly_tensor_softmax_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    const PolyDType *dtype,
    bool logarithmic
) {
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *current = tensor_current_uop(src);
  if (!current) return NULL;
  PolyUOp *logical =
      build_logical ? softmax_root(ctx, src->uop_logical, axis, dtype, logarithmic) : NULL;
  PolyUOp *physical = softmax_root(ctx, current, axis, dtype, logarithmic);
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_softmax(PolyCtx *ctx, PolyTensor *src, int axis) {
  return poly_tensor_softmax_dtype(ctx, src, axis, NULL, false);
}

PolyTensor *poly_tensor_log_softmax(PolyCtx *ctx, PolyTensor *src, int axis) {
  return poly_tensor_softmax_dtype(ctx, src, axis, NULL, true);
}

static PolyUOp *cross_entropy(
    PolyCtx *ctx,
    PolyUOp *logits,
    PolyUOp *target,
    int axis,
    int reduction,
    double smoothing
) {
  if (!ctx || !logits || !target || reduction < 0 || reduction > 2 || !isfinite(smoothing) ||
      smoothing < 0 || smoothing > 1)
    return NULL;
  int64_t logits_shape[POLY_MAX_DIMS], target_shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, logits, logits_shape),
      target_ndim = uop_shape(ctx, target, target_shape);
  if (ndim < 1 || target_ndim < 0) return NULL;
  if (axis < 0) axis += ndim;
  if (axis < 0 || axis >= ndim) return NULL;
  /* Tinygrad rejects the smoothing division when there are no classes. */
  if (logits_shape[axis] == 0) return NULL;
  bool dense = poly_shape_equal(logits_shape, ndim, target_shape, target_ndim);
  if (!dense && !shape_equal_except_axis(logits_shape, ndim, target_shape, target_ndim, axis))
    return NULL;
  /* Tensor.cross_entropy (mixin/op.py:1771-1776), with the existing C class-axis
   * argument. Zero smoothing still promotes bool labels through weak float
   * arithmetic; do not replace this with a float32 mask or raw ALU multiply. */
  PolyUOp *weights = dense
                         ? target
                         : one_hot_along_dim(
                               ctx, poly_unsqueeze_axis(ctx, target, axis), logits_shape[axis], axis
                           );
  weights = poly_uop_mul(ctx, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 1.0 - smoothing), weights);
  weights = poly_uop_add(
      ctx, weights,
      poly_uop_const_typed(ctx, POLY_WEAKFLOAT, smoothing / (double)logits_shape[axis])
  );
  PolyUOp *weighted = poly_uop_mul(ctx, poly_uop_log_softmax(ctx, logits, axis), weights);
  PolyUOp *per_sample = poly_uop_sum_reduce(ctx, weighted, axis, 0);
  return poly_uop_elementwise_neg(ctx, pointwise_loss_reduce(ctx, per_sample, reduction));
}

PolyUOp *poly_uop_cross_entropy(PolyCtx *ctx, PolyUOp *logits, PolyUOp *target, int axis) {
  return cross_entropy(ctx, logits, target, axis, 2, 0);
}

static PolyUOp *poly_unsqueeze_axis(PolyCtx *ctx, PolyUOp *x, int axis) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 0 || ndim >= POLY_MAX_DIMS) return NULL;
  if (axis < 0) axis += ndim + 1;
  if (axis < 0 || axis > ndim) return NULL;
  /* MovementMixin.unsqueeze inserts one, preserving symbolic shape expressions. */
  PolyUOp *out[POLY_MAX_DIMS];
  for (int i = 0, j = 0; i < ndim + 1; i++) {
    out[i] = (i == axis) ? poly_uop_const_int(ctx, 1) : poly_uop_shape_dim(ctx, x, j++);
  }
  return poly_uop_reshape_symbolic(ctx, x, out, ndim + 1);
}

PolyTensor *poly_tensor_unsqueeze(PolyCtx *ctx, PolyTensor *src, int axis) {
  if (!ctx || !src || src->owner_ctx != ctx) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_unsqueeze_axis(ctx, src->uop_physical, axis);
  PolyUOp *logical = build_logical ? poly_unsqueeze_axis(ctx, src->uop_logical, axis) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

static PolyUOp *poly_flatten_axes(PolyCtx *ctx, PolyUOp *x, int start_dim, int end_dim) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 0) return NULL;
  if (start_dim < 0) start_dim += ndim;
  if (end_dim < 0) end_dim += ndim;
  if (start_dim < 0 || end_dim < start_dim || end_dim >= ndim) return NULL;
  int64_t out[POLY_MAX_DIMS];
  int on = 0;
  for (int i = 0; i < start_dim; i++)
    out[on++] = shape[i];
  int64_t prod = 1;
  for (int i = start_dim; i <= end_dim; i++) {
    if (shape[i] < 0 || prod > INT64_MAX / shape[i]) return NULL;
    prod *= shape[i];
  }
  out[on++] = prod;
  for (int i = end_dim + 1; i < ndim; i++)
    out[on++] = shape[i];
  return poly_uop_reshape(ctx, x, out, on);
}

static bool poly_split_two_ones(PolyCtx *ctx, PolyUOp *x, int axis, PolyUOp **a, PolyUOp **b) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 0) return false;
  if (axis < 0) axis += ndim;
  if (axis < 0 || axis >= ndim || shape[axis] != 2) return false;
  int64_t pairs[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    pairs[i][0] = 0;
    pairs[i][1] = shape[i];
  }
  pairs[axis][0] = 0;
  pairs[axis][1] = 1;
  *a = poly_uop_shrink(ctx, x, pairs, ndim);
  pairs[axis][0] = 1;
  pairs[axis][1] = 2;
  *b = poly_uop_shrink(ctx, x, pairs, ndim);
  return *a && *b;
}

static int poly_resolve_sort_flip_axes(int64_t *axes, int n_axes, int ndim) {
  if (!axes || n_axes < 0 || ndim < 0) return -1;
  for (int i = 0; i < n_axes; i++) {
    if (axes[i] < 0) axes[i] += ndim;
    if (axes[i] < 0 || axes[i] >= ndim) return -1;
    for (int j = 0; j < i; j++)
      if (axes[j] == axes[i]) return -1;
  }
  return 0;
}

static bool poly_sort_bound_arg(PolyDType dt, bool use_min, PolyArg *out) {
  if (!out) return false;
  if (poly_dtype_is_float(dt)) {
    double bound = poly_dtype_float_max(dt);
    *out = poly_arg_float(use_min ? -bound : bound);
    return true;
  }
  if (poly_dtype_is_bool(dt)) {
    *out = poly_arg_bool(!use_min);
    return true;
  }
  if (!poly_dtype_is_int(dt)) return false;

  int bits = poly_dtype_itemsize(dt) * 8;
  if (bits <= 0 || bits > 64) return false;
  if (poly_dtype_is_unsigned(dt)) {
    if (use_min) {
      *out = poly_arg_int(0);
      return true;
    }
    if (bits == 64) {
      uint32_t limbs[2] = {UINT32_MAX, UINT32_MAX};
      *out = poly_arg_bigint(1, limbs, 2);
      return true;
    }
    *out = poly_arg_int((int64_t)((UINT64_C(1) << bits) - 1));
    return true;
  }
  *out = poly_arg_int(
      use_min ? (bits == 64 ? INT64_MIN : -((int64_t)1 << (bits - 1)))
              : (bits == 64 ? INT64_MAX : (((int64_t)1 << (bits - 1)) - 1))
  );
  return true;
}

/* Value network from the pinned Tensor.sort. Stable rank records reuse it
 * directly without constructing the integer sort's occurrence-count graph. */
static PolyUOp *bitonic_values(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t *orig_shape,
    int orig_ndim,
    int dim,
    bool descending,
    int n_stages,
    int64_t padded_len,
    bool packed_float_records
) {
  if (!x) return NULL;
  int64_t orig_len = orig_shape[dim];
  if (orig_ndim + n_stages - 1 > POLY_MAX_DIMS) return NULL;

  PolyArg pad_value;
  if (!poly_sort_bound_arg(x->dtype, descending != 0, &pad_value)) return NULL;

  int64_t pads[POLY_MAX_DIMS][2];
  for (int i = 0; i < orig_ndim; i++) {
    pads[i][0] = 0;
    pads[i][1] = (i == dim) ? (padded_len - orig_len) : 0;
  }
  PolyUOp *cur = pad_value_arg(ctx, x, pads, orig_ndim, pad_value);
  if (!cur) return NULL;

  int64_t unflat_shape[POLY_MAX_DIMS];
  int un = 0;
  for (int i = 0; i < dim; i++)
    unflat_shape[un++] = orig_shape[i];
  for (int i = 0; i < n_stages; i++)
    unflat_shape[un++] = 2;
  for (int i = dim + 1; i < orig_ndim; i++)
    unflat_shape[un++] = orig_shape[i];
  cur = poly_uop_reshape(ctx, cur, unflat_shape, un);
  if (!cur) return NULL;

  for (int stage = 1; stage <= n_stages; stage++) {
    int crossover_dim = dim + n_stages - stage - 1;
    int64_t flip_axes[POLY_MAX_DIMS];
    int n_flip_axes = 0;
    if (stage != n_stages) {
      PolyUOp *blue = NULL, *green = NULL;
      if (!poly_split_two_ones(ctx, cur, crossover_dim, &blue, &green)) return NULL;
      for (int i = 1; i < stage + 1 + (orig_ndim - dim); i++)
        flip_axes[n_flip_axes++] = -i;
      if (poly_resolve_sort_flip_axes(flip_axes, n_flip_axes, un) != 0) return NULL;
      PolyUOp *flipped = poly_uop_flip(ctx, green, flip_axes, n_flip_axes);
      PolyUOp *parts[2] = {blue, flipped};
      cur = poly_uop_cat(ctx, parts, 2, crossover_dim);
      /* Packed records can read this permutation in the next compare-exchange.
       * The integer value network retains the pinned materialization points. */
      if (!packed_float_records) cur = poly_uop_contiguous(ctx, cur);
      if (!cur) return NULL;
    }

    for (int substage = stage - 1; substage >= 0; substage--) {
      int partner_dim = dim + n_stages - substage - 1;
      PolyUOp *top = NULL, *bottom = NULL;
      if (!poly_split_two_ones(ctx, cur, partner_dim, &top, &bottom)) return NULL;
      PolyUOp *larger = poly_uop_maximum(ctx, top, bottom);
      PolyUOp *smaller = poly_uop_minimum(ctx, top, bottom);
      PolyUOp *parts[2] = {descending ? larger : smaller, descending ? smaller : larger};
      cur = poly_uop_cat(ctx, parts, 2, partner_dim);
      /* The last two substages of a merge operate on independent groups of
       * four records. Materialize after both to avoid an intermediate write. */
      if (!packed_float_records || substage != 1) cur = poly_uop_contiguous(ctx, cur);
      if (!cur) return NULL;
    }

    if (stage != n_stages) {
      PolyUOp *blue = NULL, *flipped_green = NULL;
      if (!poly_split_two_ones(ctx, cur, crossover_dim, &blue, &flipped_green)) return NULL;
      PolyUOp *green = poly_uop_flip(ctx, flipped_green, flip_axes, n_flip_axes);
      PolyUOp *parts[2] = {blue, green};
      cur = poly_uop_cat(ctx, parts, 2, crossover_dim);
      if (!cur) return NULL;
    }
  }

  cur = poly_flatten_axes(ctx, cur, dim, dim + n_stages - 1);
  if (!cur) return NULL;
  return poly_uop_shrink_to(ctx, cur, orig_shape, orig_ndim);
}

/* Signed keys order finite values monotonically, give both zeros the same
 * rank, and place every NaN above +inf, including on finite-math shaders. */
static PolyUOp *float_order_key(PolyCtx *ctx, PolyUOp *x, PolyUOp **sign) {
  if (!x) return NULL;
  bool wide = poly_dtype_eq(x->dtype, POLY_FLOAT64);
  PolyDType it = wide ? POLY_INT64 : POLY_INT32;
  PolyUOp *bits = poly_uop_bitcast(ctx, wide ? x : poly_uop_cast(ctx, x, POLY_FLOAT32), it);
  PolyUOp *highest = poly_uop_const(ctx, poly_arg_int(wide ? INT64_MAX : INT32_MAX), it);
  PolyUOp *inf =
      poly_uop_const(ctx, poly_arg_int(wide ? INT64_C(0x7ff0000000000000) : 0x7f800000), it);
  PolyUOp *zero = poly_uop_const(ctx, poly_arg_int(0), it);
  PolyUOp *mag = poly_uop_alu2(ctx, POLY_OP_AND, bits, highest);
  PolyUOp *negative = poly_uop_alu2(ctx, POLY_OP_CMPLT, bits, zero);
  if (sign) *sign = negative;
  PolyUOp *value = poly_uop_where(ctx, negative, poly_uop_elementwise_neg(ctx, mag), mag);
  return poly_uop_where(ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, inf, mag), highest, value);
}

/* Small rows obtain their stable permutation directly: rank each element by
 * (value key, source position), then invert that permutation. */
static PolyUOp *sort_short_indices(PolyCtx *ctx, PolyUOp *key, PolyUOp *slots) {
  PolyUOp *i = poly_unsqueeze_axis(ctx, slots, 1);
  PolyUOp *a = poly_unsqueeze_axis(ctx, key, 2), *b = poly_unsqueeze_axis(ctx, key, 1);
  PolyUOp *before = poly_uop_alu2(ctx, POLY_OP_CMPLT, a, b);
  PolyUOp *tie = poly_uop_alu2(
      ctx, POLY_OP_AND, poly_uop_eq(ctx, a, b), poly_uop_alu2(ctx, POLY_OP_CMPLT, i, slots)
  );
  PolyUOp *rank = poly_uop_sum_reduce(
      ctx, poly_uop_cast(ctx, poly_uop_alu2(ctx, POLY_OP_OR, before, tie), slots->dtype), 1, 0
  );
  PolyUOp *match = poly_uop_eq(ctx, poly_unsqueeze_axis(ctx, rank, 2), slots);
  return poly_uop_sum_reduce(ctx, poly_uop_mul(ctx, match, i), 1, 0);
}

static int sort_floating(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t *shape,
    int ndim,
    int dim,
    int shift,
    bool descending,
    PolyUOp **values,
    PolyUOp **indices
) {
  int64_t n = shape[dim], rows = 1, perm[POLY_MAX_DIMS], moved[POLY_MAX_DIMS];
  for (int d = 0; d < ndim; d++) {
    perm[d] = d == dim ? ndim - 1 : d == ndim - 1 ? dim : d;
    moved[d] = shape[perm[d]];
    if (d != dim && __builtin_mul_overflow(rows, shape[d], &rows)) return -1;
  }
  PolyUOp *v = poly_uop_reshape(ctx, poly_uop_permute(ctx, x, perm, ndim), (int64_t[]){rows, n}, 2);
  PolyUOp *negative = NULL;
  PolyUOp *key = float_order_key(ctx, v, &negative), *slots = arange_default_int(ctx, 0, n, 1);
  if (!v || !key || !slots) return -1;
  if (descending) key = poly_uop_elementwise_inverse(ctx, key);
  if (!key) return -1;
  PolyUOp *pos = NULL;
  if (n <= 64) {
    pos = sort_short_indices(ctx, key, slots);
  } else {
    /* Sort signed integer records (digit, slot) on the existing bitonic
     * network. The original slot makes every pass stable. Wide float keys
     * use least-significant-digit passes so the records always fit in int64. */
    int width = 63 - shift, bits = key->dtype.bitsize;
    int64_t radix = INT64_C(1) << shift;
    PolyUOp *scale = poly_uop_const(ctx, poly_arg_int(radix), POLY_INT64);
    PolyUOp *mask = poly_uop_const(ctx, poly_arg_int(radix - 1), POLY_INT64);
    PolyUOp *offset = poly_uop_cast(ctx, slots, POLY_INT64);
    for (int start = 0; start < bits; start += width) {
      PolyUOp *digit = poly_uop_cast(ctx, key, POLY_INT64);
      if (start)
        digit = poly_uop_alu2(
            ctx, POLY_OP_SHR, digit, poly_uop_const(ctx, poly_arg_int(start), POLY_INT64)
        );
      if (start + width < bits)
        digit = poly_uop_alu2(
            ctx, POLY_OP_AND, digit,
            poly_uop_const(ctx, poly_arg_int((INT64_C(1) << width) - 1), POLY_INT64)
        );
      if (pos) digit = poly_uop_gather_dim(ctx, digit, 1, pos);
      PolyUOp *packed = poly_uop_add(ctx, poly_uop_mul(ctx, digit, scale), offset);
      PolyUOp *sorted =
          bitonic_values(ctx, packed, (int64_t[]){rows, n}, 2, 1, false, shift, radix, true);
      if (!sorted) return -1;
      PolyUOp *p = poly_uop_cast(ctx, poly_uop_alu2(ctx, POLY_OP_AND, sorted, mask), slots->dtype);
      pos = pos ? poly_uop_gather_dim(ctx, pos, 1, p) : p;
      if (!pos) return -1;
    }
  }
  if (!pos) return -1;
  /* Gather uses a masked sum. Carry the sign independently so its additive
   * identity preserves signed zero. Both conditional negations cancel in
   * the backward pass, including at a selected zero. */
  PolyUOp *mag = poly_uop_where(ctx, negative, poly_uop_elementwise_neg(ctx, v), v);
  mag = poly_uop_gather_dim(ctx, mag, 1, pos);
  negative = poly_uop_cast(
      ctx, poly_uop_gather_dim(ctx, poly_uop_cast(ctx, negative, POLY_INT32), 1, pos), POLY_BOOL
  );
  v = poly_uop_where(ctx, negative, poly_uop_elementwise_neg(ctx, mag), mag);
  *values = poly_uop_permute(ctx, poly_uop_reshape(ctx, v, moved, ndim), perm, ndim);
  *indices = poly_uop_permute(ctx, poly_uop_reshape(ctx, pos, moved, ndim), perm, ndim);
  return *values && *indices ? 0 : -1;
}

static PolyUOp *poly_sort_count_equal_before(PolyCtx *ctx, PolyUOp *mask, PolyUOp *t, int dim) {
  PolyUOp *lhs = poly_unsqueeze_axis(ctx, t, dim);
  PolyUOp *rhs = poly_unsqueeze_axis(ctx, t, dim + 1);
  if (!lhs || !rhs) return NULL;
  PolyUOp *eq = poly_uop_eq(ctx, lhs, rhs);
  if (!eq) return NULL;
  PolyUOp *m = poly_uop_alu2(ctx, POLY_OP_AND, mask, eq);
  PolyUOp *mi = poly_uop_cast(ctx, m, POLY_INT32);
  return poly_uop_sum_reduce(ctx, mi, dim + 1, 0);
}

int poly_uop_sort(
    PolyCtx *ctx,
    PolyUOp *x,
    int dim,
    int descending,
    PolyUOp **out_values,
    PolyUOp **out_indices
) {
  if (!ctx || !x || !out_values || !out_indices) return -1;
  *out_values = NULL;
  *out_indices = NULL;

  int64_t orig_shape[POLY_MAX_DIMS];
  int orig_ndim = uop_shape(ctx, x, orig_shape);
  if (orig_ndim < 1) return -1;
  if (dim < 0) dim += orig_ndim;
  if (dim < 0 || dim >= orig_ndim) return -1;
  int64_t orig_len = orig_shape[dim];
  if (orig_len <= 1) {
    *out_values = x;
    *out_indices =
        poly_uop_const_like_dtype(ctx, x, poly_arg_int(0), poly_dtype_strong(POLY_WEAKINT));
    return *out_indices ? 0 : -1;
  }

  int n_stages = 0;
  int64_t padded_len = 1;
  while (padded_len < orig_len) {
    if (padded_len > INT64_MAX / 2) return -1;
    padded_len *= 2;
    n_stages++;
  }
  if (poly_dtype_is_float(x->dtype))
    return sort_floating(
        ctx, x, orig_shape, orig_ndim, dim, n_stages, descending != 0, out_values, out_indices
    );
  /* The pinned occurrence count unsqueezes one additional axis. */
  if (orig_ndim == POLY_MAX_DIMS) return -1;
  PolyUOp *cur =
      bitonic_values(ctx, x, orig_shape, orig_ndim, dim, descending, n_stages, padded_len, false);
  if (!cur) return -1;

  int64_t mask_shape[POLY_MAX_DIMS];
  int mask_ndim = 0;
  mask_shape[mask_ndim++] = orig_len;
  mask_shape[mask_ndim++] = orig_len;
  for (int i = 0; i < orig_ndim - dim - 1; i++)
    mask_shape[mask_ndim++] = 1;
  PolyUOp *mask = poly_uop_full_int_dtype(ctx, mask_shape, 2, 1, POLY_BOOL);
  if (!mask) return -1;
  mask = poly_uop_tril(ctx, mask, 0);
  if (mask_ndim > 2) mask = poly_uop_reshape(ctx, mask, mask_shape, mask_ndim);
  if (!mask) return -1;

  PolyUOp *count_orig = poly_sort_count_equal_before(ctx, mask, x, dim);
  PolyUOp *count_sorted = poly_sort_count_equal_before(ctx, mask, cur, dim);
  if (!count_orig || !count_sorted) return -1;

  PolyUOp *orig_us = poly_unsqueeze_axis(ctx, x, dim + 1);
  PolyUOp *sorted_us = poly_unsqueeze_axis(ctx, cur, dim);
  if (!orig_us || !sorted_us) return -1;
  PolyUOp *value_eq = poly_uop_eq(ctx, orig_us, sorted_us);
  PolyUOp *count_eq = poly_uop_eq(
      ctx, poly_unsqueeze_axis(ctx, count_orig, dim + 1),
      poly_unsqueeze_axis(ctx, count_sorted, dim)
  );
  if (!value_eq || !count_eq) return -1;
  PolyUOp *cond = poly_uop_alu2(ctx, POLY_OP_AND, value_eq, count_eq);

  PolyUOp *idx = arange_default_int(ctx, 0, orig_len, 1);
  if (!idx) return -1;
  int64_t idx_shape[POLY_MAX_DIMS];
  for (int i = 0; i < orig_ndim; i++)
    idx_shape[i] = (i == dim) ? orig_len : 1;
  /* tinygrad/mixin/movement.py:145-165: Tensor.reshape returns the input when
   * the requested shape is unchanged. */
  int64_t current_idx_shape[POLY_MAX_DIMS];
  int current_idx_ndim = uop_shape(ctx, idx, current_idx_shape);
  bool idx_shape_matches = current_idx_ndim == orig_ndim;
  for (int i = 0; idx_shape_matches && i < orig_ndim; i++)
    idx_shape_matches = current_idx_shape[i] == idx_shape[i];
  if (!idx_shape_matches) idx = poly_uop_reshape(ctx, idx, idx_shape, orig_ndim);
  idx = poly_unsqueeze_axis(ctx, idx, dim + 1);
  if (!idx) return -1;

  PolyUOp *idx_masked = poly_uop_mul(ctx, cond, idx);
  PolyUOp *idx_sum = poly_uop_sum_reduce(ctx, idx_masked, dim, 0);
  if (!idx_sum) return -1;

  *out_values = cur;
  *out_indices = idx_sum;
  return 0;
}

int poly_tensor_sort(
    PolyCtx *ctx,
    PolyTensor *src,
    int dim,
    int descending,
    PolyTensor **out_values,
    PolyTensor **out_indices
) {
  if (!out_values || !out_indices) return -1;
  *out_values = NULL;
  *out_indices = NULL;
  if (!tensor_roots_owned_by_ctx(ctx, src)) return -1;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return -1;

  /* tinygrad/mixin/__init__.py:994-1044 constructs both sort results from
   * the exact input Tensor.uop. The Tensor boundary applies that program independently to
   * the retained logical root and mandatory physical occurrence. */
  PolyUOp *logical_values = NULL, *logical_indices = NULL;
  PolyUOp *physical_values = NULL, *physical_indices = NULL;
  if (poly_uop_sort(ctx, src->uop_physical, dim, descending, &physical_values, &physical_indices) !=
          0 ||
      (build_logical &&
       poly_uop_sort(ctx, src->uop_logical, dim, descending, &logical_values, &logical_indices) != 0
      ))
    return -1;

  PolyTensor *values = tensor_unary_result(ctx, src, logical_values, physical_values);
  PolyTensor *inputs[1] = {src};
  PolyTensor *indices = poly_tensor_create_result(
      ctx, inputs, 1, logical_indices, physical_indices, POLY_TENSOR_VALUE, src->device
  );
  if (!values || !indices) return -1;
  indices->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  *out_values = values;
  *out_indices = indices;
  return 0;
}

PolyUOp *poly_uop_argsort(PolyCtx *ctx, PolyUOp *x, int dim, int descending) {
  PolyUOp *values = NULL, *indices = NULL;
  if (poly_uop_sort(ctx, x, dim, descending, &values, &indices) != 0) return NULL;
  (void)values;
  return indices;
}

int poly_uop_topk(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t k,
    int dim,
    int largest,
    int sorted,
    PolyUOp **out_values,
    PolyUOp **out_indices
) {
  if (!ctx || !x || !out_values || !out_indices) return -1;
  if (!sorted) return -1;
  int64_t shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  if (ndim < 1) return -1;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) return -1;
  if (k > shape[dim]) return -1;

  PolyUOp *values = NULL, *indices = NULL;
  if (poly_uop_sort(ctx, x, dim, largest, &values, &indices) != 0) return -1;
  int64_t ends[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    ends[i] = (i == dim) ? k : -1;
  *out_values = poly_uop_shrink_to(ctx, values, ends, ndim);
  *out_indices = poly_uop_shrink_to(ctx, indices, ends, ndim);
  return (*out_values && *out_indices) ? 0 : -1;
}

int poly_tensor_topk(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t k,
    int dim,
    int largest,
    int sorted,
    PolyTensor **out_values,
    PolyTensor **out_indices
) {
  if (!out_values || !out_indices) return -1;
  *out_values = NULL;
  *out_indices = NULL;
  if (!tensor_roots_owned_by_ctx(ctx, src)) return -1;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return -1;

  /* Pinned tinygrad/mixin/__init__.py:1057-1077 applies sort+shrink_to to the
   * exact current Tensor.uop. The Tensor boundary applies that unchanged program
   * independently to the retained logical root and mandatory physical
   * occurrence, exactly like poly_tensor_sort above. */
  PolyUOp *logical_values = NULL, *logical_indices = NULL;
  PolyUOp *physical_values = NULL, *physical_indices = NULL;
  if (poly_uop_topk(
          ctx, src->uop_physical, k, dim, largest, sorted, &physical_values, &physical_indices
      ) != 0 ||
      (build_logical &&
       poly_uop_topk(
           ctx, src->uop_logical, k, dim, largest, sorted, &logical_values, &logical_indices
       ) != 0))
    return -1;

  PolyTensor *values = tensor_unary_result(ctx, src, logical_values, physical_values);
  PolyTensor *inputs[1] = {src};
  PolyTensor *indices = poly_tensor_create_result(
      ctx, inputs, 1, logical_indices, physical_indices, POLY_TENSOR_VALUE, src->device
  );
  if (!values || !indices) return -1;
  indices->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  *out_values = values;
  *out_indices = indices;
  return 0;
}

/* Einsum */

#define MAX_EINSUM_TENSORS 8

static const char einsum_letters[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
static int einsum_letter(char c) {
  const char *p = c ? strchr(einsum_letters, c) : NULL;
  return p ? (int)(p - einsum_letters) : -1;
}

/* OpMixin.einsum expands ellipses with unused ascii_letters, right-aligned
 * across operands. This is formula normalization only; all math stays in UOps. */
static bool einsum_expand_ellipsis(char *formula, size_t capacity, const int *ranks, int count) {
  if (!strstr(formula, "...")) return true;
  char unused[53], input[256], expanded[256];
  int nu = 0;
  const char *ascii_letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  for (const char *p = ascii_letters; *p; p++)
    if (!strchr(formula, *p)) unused[nu++] = *p;
  unused[nu] = 0;
  size_t formula_len = strlen(formula);
  if (formula_len >= sizeof(input)) return false;
  memcpy(input, formula, formula_len + 1);
  char *arrow = strstr(input, "->"), *rhs = arrow ? arrow + 2 : NULL;
  if (arrow) *arrow = 0;
  char *specs[MAX_EINSUM_TENSORS];
  int widths[MAX_EINSUM_TENSORS], n = 0, max_width = 0;
  char *part = input;
  for (;;) {
    if (n >= count) return false;
    char *comma = strchr(part, ',');
    if (comma) *comma = 0;
    specs[n] = part;
    char *ell = strstr(part, "...");
    if (ell && strstr(ell + 3, "...")) return false;
    int width = ell ? ranks[n] - (int)strlen(part) + 3 : 0;
    if (width < 0 || width > nu) return false;
    widths[n++] = width;
    if (width > max_width) max_width = width;
    if (!comma) break;
    part = comma + 1;
  }
  if (n != count) return false;
  int used[52] = {0};
  size_t pos = 0;
#define EINSUM_CHAR(c)                                                                             \
  do {                                                                                             \
    if (pos + 1 >= sizeof(expanded)) return false;                                                 \
    expanded[pos++] = (c);                                                                         \
  } while (0)
  for (int i = 0; i < count; i++) {
    if (i) EINSUM_CHAR(',');
    for (char *p = specs[i]; *p;) {
      if (strncmp(p, "...", 3) == 0) {
        for (int j = max_width - widths[i]; j < max_width; j++)
          EINSUM_CHAR(unused[j]);
        p += 3;
      } else {
        int letter = einsum_letter(*p);
        if (letter < 0) return false;
        used[letter]++;
        EINSUM_CHAR(*p++);
      }
    }
  }
  EINSUM_CHAR('-');
  EINSUM_CHAR('>');
  if (rhs) {
    for (char *p = rhs; *p;) {
      if (strncmp(p, "...", 3) == 0) {
        for (int j = 0; j < max_width; j++)
          EINSUM_CHAR(unused[j]);
        p += 3;
      } else {
        EINSUM_CHAR(*p++);
      }
    }
  } else {
    for (int j = 0; j < max_width; j++)
      EINSUM_CHAR(unused[j]);
    for (int j = 0; j < 52; j++)
      if (used[j] == 1) EINSUM_CHAR(einsum_letters[j]);
  }
#undef EINSUM_CHAR
  if (pos >= capacity) return false;
  expanded[pos] = 0;
  memcpy(formula, expanded, pos + 1);
  return true;
}

PolyUOp *poly_uop_einsum(PolyCtx *ctx, const char *formula, PolyUOp **tensors, int n_tensors) {
  if (!ctx || !formula || !tensors || n_tensors <= 0 || n_tensors > MAX_EINSUM_TENSORS) return NULL;

  /* Read shapes from UOps */
  int64_t shape_store[MAX_EINSUM_TENSORS][POLY_MAX_DIMS];
  const int64_t *shapes[MAX_EINSUM_TENSORS];
  int ndims[MAX_EINSUM_TENSORS];
  for (int t = 0; t < n_tensors; t++) {
    if (!tensors[t] || !poly_ctx_owns_ptr(ctx, tensors[t])) return NULL;
    ndims[t] = uop_shape(ctx, tensors[t], shape_store[t]);
    shapes[t] = shape_store[t];
    if (ndims[t] < 0) return NULL;
  }

  char clean[256];
  int ci = 0;
  for (const char *p = formula; *p; p++) {
    if (*p == ' ') continue;
    if (ci >= (int)sizeof(clean) - 1) return NULL;
    clean[ci++] = *p;
  }
  clean[ci] = '\0';
  if (!einsum_expand_ellipsis(clean, sizeof(clean), ndims, n_tensors)) return NULL;

  char lhs_buf[256], rhs_buf[POLY_MAX_DIMS + 1];
  char *arrow = strstr(clean, "->");
  if (arrow) {
    int lhs_len = (int)(arrow - clean);
    size_t rhs_len = strlen(arrow + 2);
    if (lhs_len >= (int)sizeof(lhs_buf) || rhs_len >= sizeof(rhs_buf)) return NULL;
    memcpy(lhs_buf, clean, lhs_len);
    lhs_buf[lhs_len] = '\0';
    memcpy(rhs_buf, arrow + 2, rhs_len + 1);
  } else {
    if (strlen(clean) >= sizeof(lhs_buf)) return NULL;
    memcpy(lhs_buf, clean, strlen(clean) + 1);
    int count[52] = {0};
    for (char *p2 = lhs_buf; *p2; p2++) {
      int letter = einsum_letter(*p2);
      if (letter >= 0) count[letter]++;
    }
    int ri = 0;
    for (int i = 0; i < 52; i++)
      if (count[i] == 1) rhs_buf[ri++] = einsum_letters[i];
    rhs_buf[ri] = '\0';
  }

  char *input_specs[MAX_EINSUM_TENSORS];
  int n_inputs = 0;
  char *pp = lhs_buf;
  for (;;) {
    if (n_inputs >= MAX_EINSUM_TENSORS) return NULL;
    input_specs[n_inputs++] = pp;
    while (*pp && *pp != ',')
      pp++;
    if (!*pp) break;
    *pp++ = '\0';
  }
  if (n_inputs != n_tensors) return NULL;

  int64_t sz[52];
  bool has_letter[52];
  memset(has_letter, 0, sizeof(has_letter));
  for (int t = 0; t < n_tensors; t++) {
    const char *spec = input_specs[t];
    int spec_len = (int)strlen(spec);
    if (spec_len != ndims[t]) return NULL;
    for (int d = 0; d < spec_len; d++) {
      int li = einsum_letter(spec[d]);
      if (li < 0) return NULL;
      if (has_letter[li]) {
        if (sz[li] != shapes[t][d]) return NULL;
      } else {
        sz[li] = shapes[t][d];
        has_letter[li] = true;
      }
    }
  }

  /* Trace: extract diagonal when a letter repeats in a single input. */
  char trace_specs[MAX_EINSUM_TENSORS][POLY_MAX_DIMS + 1];
  PolyUOp *trace_tensors[MAX_EINSUM_TENSORS];
  int trace_ndims[MAX_EINSUM_TENSORS];
  int64_t trace_shapes[MAX_EINSUM_TENSORS][POLY_MAX_DIMS];

  for (int t = 0; t < n_tensors; t++) {
    size_t spec_len = strlen(input_specs[t]);
    if (spec_len > POLY_MAX_DIMS) return NULL;
    memcpy(trace_specs[t], input_specs[t], spec_len + 1);
    trace_tensors[t] = tensors[t];
    trace_ndims[t] = ndims[t];
    for (int d = 0; d < ndims[t]; d++)
      trace_shapes[t][d] = shapes[t][d];
  }

  for (int t = 0; t < n_tensors; t++) {
    char *s = trace_specs[t];
    int slen = (int)strlen(s);
    PolyUOp *x = trace_tensors[t];
    int x_ndim = trace_ndims[t];
    int64_t *x_shape = trace_shapes[t];

    for (int ci2 = 0; ci2 < slen; ci2++) {
      char c = s[ci2];
      int ki = -1;
      for (int k = ci2 + 1; k < slen; k++)
        if (s[k] == c) {
          ki = k;
          break;
        }
      if (ki < 0) continue;

      int64_t n = x_shape[ci2];
      if (n == INT64_MAX || (n > 0 && n > INT64_MAX / (n + 1))) return NULL;

      if (x_ndim == 2) {
        x = diagonal_root(ctx, x, 0, 0, 1);
        if (!x) return NULL;
        memmove(s + ki, s + ki + 1, (size_t)(slen - ki));
        slen--;
        x_ndim = 1;
        x_shape[0] = n;
        ci2--;
        continue;
      }

      int64_t perm[POLY_MAX_DIMS];
      int pi = 0;
      for (int d = 0; d < x_ndim; d++)
        if (d != ci2 && d != ki) perm[pi++] = d;
      perm[pi++] = ci2;
      perm[pi++] = ki;
      x = poly_uop_permute(ctx, x, perm, x_ndim);

      int64_t pshape[POLY_MAX_DIMS];
      for (int d = 0; d < x_ndim; d++)
        pshape[d] = x_shape[perm[d]];
      memcpy(x_shape, pshape, x_ndim * sizeof(int64_t));

      int64_t flat_shape[POLY_MAX_DIMS];
      int flat_ndim = x_ndim - 1;
      for (int d = 0; d < flat_ndim - 1; d++)
        flat_shape[d] = x_shape[d];
      flat_shape[flat_ndim - 1] = n * n;
      x = poly_uop_reshape(ctx, x, flat_shape, flat_ndim);

      int64_t pad_pairs[POLY_MAX_DIMS][2];
      for (int d = 0; d < flat_ndim; d++) {
        pad_pairs[d][0] = 0;
        pad_pairs[d][1] = 0;
      }
      pad_pairs[flat_ndim - 1][1] = n;
      x = poly_uop_pad(ctx, x, pad_pairs, flat_ndim);

      int64_t uf_shape[POLY_MAX_DIMS];
      int uf_ndim = flat_ndim + 1;
      for (int d = 0; d < flat_ndim - 1; d++)
        uf_shape[d] = flat_shape[d];
      uf_shape[flat_ndim - 1] = n;
      uf_shape[flat_ndim] = n + 1;
      x = poly_uop_reshape(ctx, x, uf_shape, uf_ndim);

      int64_t shrink_pairs[POLY_MAX_DIMS][2];
      for (int d = 0; d < uf_ndim; d++) {
        shrink_pairs[d][0] = 0;
        shrink_pairs[d][1] = uf_shape[d];
      }
      shrink_pairs[uf_ndim - 1][0] = 0;
      shrink_pairs[uf_ndim - 1][1] = 1;
      x = poly_uop_shrink(ctx, x, shrink_pairs, uf_ndim);

      int64_t final_shape[POLY_MAX_DIMS];
      int final_ndim = uf_ndim - 1;
      for (int d = 0; d < final_ndim; d++)
        final_shape[d] = uf_shape[d];
      x = poly_uop_reshape(ctx, x, final_shape, final_ndim);

      /* Diagonal extraction moves the surviving repeated axis to the end. */
      int dst = 0;
      for (int k = 0; k < slen; k++)
        if (k != ci2 && k != ki) s[dst++] = s[k];
      s[dst++] = c;
      s[dst] = '\0';
      slen = dst;

      x_ndim = final_ndim;
      memcpy(x_shape, final_shape, final_ndim * sizeof(int64_t));

      ci2 = -1;
    }

    trace_tensors[t] = x;
    trace_ndims[t] = x_ndim;
    input_specs[t] = trace_specs[t];
  }

  /* Rebuild size dict after trace reduction */
  memset(has_letter, 0, sizeof(has_letter));
  for (int t = 0; t < n_tensors; t++) {
    const char *spec = input_specs[t];
    int spec_len = (int)strlen(spec);
    for (int d = 0; d < spec_len; d++) {
      int li = einsum_letter(spec[d]);
      if (!has_letter[li]) {
        sz[li] = trace_shapes[t][d];
        has_letter[li] = true;
      }
    }
  }

  char alpha[52];
  int n_alpha = 0;
  for (int i = 0; i < 52; i++)
    if (has_letter[i]) alpha[n_alpha++] = einsum_letters[i];
  if (n_alpha > POLY_MAX_DIMS) return NULL;

  PolyUOp *aligned[MAX_EINSUM_TENSORS];
  for (int t = 0; t < n_tensors; t++) {
    const char *spec = input_specs[t];
    int spec_len = (int)strlen(spec);
    PolyUOp *x = trace_tensors[t];
    if (spec_len == 0) {
      aligned[t] = x;
      continue;
    }

    char sorted_spec[POLY_MAX_DIMS + 1];
    memcpy(sorted_spec, spec, spec_len);
    sorted_spec[spec_len] = '\0';
    for (int i = 0; i < spec_len - 1; i++)
      for (int j = i + 1; j < spec_len; j++)
        if (sorted_spec[i] > sorted_spec[j]) {
          char tmp = sorted_spec[i];
          sorted_spec[i] = sorted_spec[j];
          sorted_spec[j] = tmp;
        }

    int64_t perm[POLY_MAX_DIMS];
    bool needs_perm = false;
    for (int i = 0; i < spec_len; i++) {
      for (int j = 0; j < spec_len; j++)
        if (spec[j] == sorted_spec[i]) {
          perm[i] = j;
          break;
        }
      if (perm[i] != i) needs_perm = true;
    }
    if (needs_perm) x = poly_uop_permute(ctx, x, perm, spec_len);

    int64_t rshape[POLY_MAX_DIMS];
    for (int i = 0; i < n_alpha; i++) {
      bool found = false;
      for (int j = 0; j < spec_len; j++)
        if (sorted_spec[j] == alpha[i]) {
          found = true;
          break;
        }
      rshape[i] = found ? sz[einsum_letter(alpha[i])] : 1;
    }
    x = poly_uop_reshape(ctx, x, rshape, n_alpha);

    aligned[t] = x;
  }

  PolyUOp *result = aligned[0];
  for (int t = 1; t < n_tensors; t++)
    result = poly_uop_mul(ctx, result, aligned[t]);

  int64_t sum_axes[POLY_MAX_DIMS];
  int n_sum = 0;
  for (int i = 0; i < n_alpha; i++) {
    bool in_rhs = false;
    for (const char *r = rhs_buf; *r; r++)
      if (*r == alpha[i]) {
        in_rhs = true;
        break;
      }
    if (!in_rhs) sum_axes[n_sum++] = i;
  }
  /* OpMixin.einsum always calls Tensor.sum, including a scalar or no axes:
   * accumulation dtype and weak commitment still apply in those cases. */
  result = sum_axes_root(ctx, result, sum_axes, n_sum, false);

  char remaining[52];
  int n_remaining = 0;
  for (int i = 0; i < n_alpha; i++) {
    bool summed = false;
    for (int j = 0; j < n_sum; j++)
      if (sum_axes[j] == i) {
        summed = true;
        break;
      }
    if (!summed) remaining[n_remaining++] = alpha[i];
  }

  int rhs_len = (int)strlen(rhs_buf);
  if (rhs_len != n_remaining) return NULL;

  int64_t out_perm[POLY_MAX_DIMS];
  bool needs_final_perm = false;
  bool output_seen[52] = {0};
  for (int i = 0; i < rhs_len; i++) {
    int letter = einsum_letter(rhs_buf[i]);
    if (letter < 0 || !has_letter[letter] || output_seen[letter]) return NULL;
    output_seen[letter] = true;
    for (int j = 0; j < n_remaining; j++)
      if (remaining[j] == rhs_buf[i]) {
        out_perm[i] = j;
        if (j != i) needs_final_perm = true;
        break;
      }
  }
  if (needs_final_perm) result = poly_uop_permute(ctx, result, out_perm, rhs_len);

  return result;
}

PolyTensor *poly_tensor_einsum(
    PolyCtx *ctx,
    const char *formula,
    PolyTensor **tensors,
    int n_tensors
) {
  if (!ctx || !formula || !tensors || n_tensors <= 0 || n_tensors > MAX_EINSUM_TENSORS) return NULL;

  int build_logical = poly_tensor_result_builds_logical(ctx, tensors, n_tensors);
  if (build_logical < 0) return NULL;
  PolyUOp *logical[MAX_EINSUM_TENSORS];
  PolyUOp *physical[MAX_EINSUM_TENSORS];
  for (int i = 0; i < n_tensors; i++) {
    if (!tensor_roots_owned_by_ctx(ctx, tensors[i])) return NULL;
    if (build_logical) logical[i] = tensors[i]->uop_logical;
    physical[i] = tensors[i]->uop_physical;
  }

  /* Pinned Tensor.einsum applies one formula to its ordered Tensor.uop
   * operands (mixin/__init__.py:496-535). The Tensor boundary applies the unchanged raw
   * program independently to retained logical roots and mandatory physical
   * occurrences; it never recovers physical output by logical substitution. */
  PolyUOp *physical_result = poly_uop_einsum(ctx, formula, physical, n_tensors);
  PolyUOp *logical_result =
      build_logical ? poly_uop_einsum(ctx, formula, logical, n_tensors) : NULL;
  return tensor_composite_result(ctx, logical_result, physical_result, tensors, n_tensors);
}

/* Rearrange (einops) */

#define MAX_REARRANGE_TOKENS POLY_MAX_DIMS
#define MAX_REARRANGE_TOKEN_BYTES 256

static int parse_rearrange_side(
    const char *s,
    char tokens[][MAX_REARRANGE_TOKEN_BYTES],
    int *n_tokens,
    int groups[][2],
    int *n_groups
) {
  if (!s || !tokens || !n_tokens || !groups || !n_groups) return -1;
  *n_tokens = 0;
  *n_groups = 0;
  int paren_start = -1;

  const char *p = s;
  while (*p) {
    while (*p == ' ' || *p == '\t')
      p++;
    if (!*p) break;

    if (*p == '(') {
      if (paren_start >= 0) return -1;
      paren_start = *n_tokens;
      p++;
      continue;
    }
    if (*p == ')') {
      if (paren_start < 0 || *n_groups >= MAX_REARRANGE_TOKENS) return -1;
      groups[*n_groups][0] = paren_start;
      groups[*n_groups][1] = *n_tokens;
      (*n_groups)++;
      paren_start = -1;
      p++;
      continue;
    }

    if (*n_tokens >= MAX_REARRANGE_TOKENS) return -1;
    size_t ti = 0;
    while (*p && *p != ' ' && *p != '\t' && *p != '(' && *p != ')') {
      if (ti + 1 >= MAX_REARRANGE_TOKEN_BYTES) return -1;
      tokens[*n_tokens][ti++] = *p++;
    }
    tokens[*n_tokens][ti] = '\0';
    (*n_tokens)++;
  }
  if (paren_start >= 0) return -1;
  return *n_tokens;
}

static int64_t find_axis_size(
    const char *name,
    const char *axis_names,
    const int64_t *axis_values,
    int n_axis_sizes
) {
  if (!axis_names || n_axis_sizes <= 0) return -1;
  const char *p = axis_names;
  int idx = 0;
  while (*p && idx < n_axis_sizes) {
    while (*p == ' ')
      p++;
    if (!*p) break;
    const char *start = p;
    while (*p && *p != ' ')
      p++;
    int len = (int)(p - start);
    if ((int)strlen(name) == len && memcmp(start, name, len) == 0) return axis_values[idx];
    idx++;
  }
  return -1;
}

PolyUOp *poly_uop_rearrange(
    PolyCtx *ctx,
    const char *formula,
    PolyUOp *x,
    const char *axis_names,
    const int64_t *axis_values,
    int n_axis_sizes
) {
  if (!ctx || !formula || !x || !poly_ctx_owns_ptr(ctx, x) || n_axis_sizes < 0 ||
      n_axis_sizes > POLY_MAX_DIMS || (n_axis_sizes > 0 && (!axis_names || !axis_values)))
    return NULL;
  for (int i = 0; i < n_axis_sizes; i++)
    if (axis_values[i] <= 0) return NULL;
  int64_t shape[POLY_MAX_DIMS];
  int ndim;
  ndim = uop_shape(ctx, x, shape);
  if (ndim < 0) return NULL;

  const char *arrow_pos = strstr(formula, "->");
  if (!arrow_pos || strstr(arrow_pos + 2, "->")) return NULL;

  char lhs_str[256], rhs_str[256];
  size_t lhs_len = (size_t)(arrow_pos - formula);
  size_t rhs_len = strlen(arrow_pos + 2);
  if (lhs_len >= sizeof(lhs_str) || rhs_len >= sizeof(rhs_str)) return NULL;
  memcpy(lhs_str, formula, lhs_len);
  lhs_str[lhs_len] = '\0';
  memcpy(rhs_str, arrow_pos + 2, rhs_len + 1);

  char lhs_tok[MAX_REARRANGE_TOKENS][MAX_REARRANGE_TOKEN_BYTES];
  char rhs_tok[MAX_REARRANGE_TOKENS][MAX_REARRANGE_TOKEN_BYTES];
  int lhs_grp[MAX_REARRANGE_TOKENS][2], rhs_grp[MAX_REARRANGE_TOKENS][2];
  int n_lt = 0, n_rt = 0, n_lg = 0, n_rg = 0;

  if (parse_rearrange_side(lhs_str, lhs_tok, &n_lt, lhs_grp, &n_lg) < 0 ||
      parse_rearrange_side(rhs_str, rhs_tok, &n_rt, rhs_grp, &n_rg) < 0)
    return NULL;
  if (n_lt != n_rt) return NULL;
  bool used_lhs[MAX_REARRANGE_TOKENS] = {0};
  for (int i = 0; i < n_rt; i++) {
    int match = -1;
    for (int j = 0; j < n_lt; j++) {
      if (strcmp(rhs_tok[i], lhs_tok[j]) != 0) continue;
      if (match >= 0 || used_lhs[j]) return NULL;
      match = j;
    }
    if (match < 0) return NULL;
    used_lhs[match] = true;
  }

  PolyUOp *result = x;
  int64_t cur_shape[POLY_MAX_DIMS];
  int cur_ndim = ndim;
  memcpy(cur_shape, shape, ndim * sizeof(int64_t));

  /* Phase 1: Unflatten (lhs groups) */
  if (n_lg > 0) {
    bool in_group[MAX_REARRANGE_TOKENS];
    int g_id[MAX_REARRANGE_TOKENS];
    memset(in_group, 0, sizeof(in_group));
    for (int i = 0; i < MAX_REARRANGE_TOKENS; i++)
      g_id[i] = -1;
    for (int g = 0; g < n_lg; g++)
      for (int i = lhs_grp[g][0]; i < lhs_grp[g][1]; i++) {
        in_group[i] = true;
        g_id[i] = g;
      }

    int64_t new_shape[POLY_MAX_DIMS];
    int new_ndim = 0, input_dim = 0, ti = 0;

    while (ti < n_lt) {
      if (in_group[ti]) {
        int g = g_id[ti];
        int gs = lhs_grp[g][0], ge = lhs_grp[g][1];
        int gc = ge - gs;
        int64_t sub[POLY_MAX_DIMS];
        int64_t known = 1;
        int unk = -1;
        for (int i = 0; i < gc; i++) {
          const char *nm = lhs_tok[gs + i];
          if (strcmp(nm, "1") == 0) {
            sub[i] = 1;
          } else {
            int64_t v = find_axis_size(nm, axis_names, axis_values, n_axis_sizes);
            if (v > 0)
              sub[i] = v;
            else {
              if (unk >= 0) return NULL;
              unk = i;
              sub[i] = -1;
            }
          }
          if (sub[i] > 0 && __builtin_mul_overflow(known, sub[i], &known)) return NULL;
        }
        if (unk >= 0) {
          if (input_dim >= cur_ndim || known <= 0 || cur_shape[input_dim] < 0 ||
              cur_shape[input_dim] % known != 0)
            return NULL;
          sub[unk] = cur_shape[input_dim] / known;
        }
        if (new_ndim > POLY_MAX_DIMS - gc) return NULL;
        for (int i = 0; i < gc; i++)
          new_shape[new_ndim++] = sub[i];
        input_dim++;
        ti = ge;
      } else {
        if (strcmp(lhs_tok[ti], "1") == 0)
          new_shape[new_ndim++] = 1;
        else {
          if (input_dim >= cur_ndim) return NULL;
          new_shape[new_ndim++] = cur_shape[input_dim];
        }
        input_dim++;
        ti++;
      }
    }
    if (input_dim != cur_ndim || new_ndim != n_lt) return NULL;

    if (new_ndim != cur_ndim || memcmp(new_shape, cur_shape, cur_ndim * sizeof(int64_t)) != 0) {
      result = poly_uop_reshape(ctx, result, new_shape, new_ndim);
      if (!result) return NULL;
      memcpy(cur_shape, new_shape, new_ndim * sizeof(int64_t));
      cur_ndim = new_ndim;
    }
  }

  /* Phase 2: Permute (lhs order -> rhs order) */
  if (cur_ndim != n_lt) return NULL;
  int64_t perm[POLY_MAX_DIMS];
  bool need_perm = false;
  for (int i = 0; i < n_rt; i++) {
    perm[i] = -1;
    for (int j = 0; j < n_lt; j++)
      if (strcmp(rhs_tok[i], lhs_tok[j]) == 0) {
        perm[i] = j;
        break;
      }
    if (perm[i] < 0) return NULL;
    if (perm[i] != i) need_perm = true;
  }
  if (need_perm) {
    result = poly_uop_permute(ctx, result, perm, n_rt);
    if (!result) return NULL;
    int64_t ps[POLY_MAX_DIMS];
    for (int i = 0; i < n_rt; i++)
      ps[i] = cur_shape[perm[i]];
    memcpy(cur_shape, ps, n_rt * sizeof(int64_t));
    cur_ndim = n_rt;
  }

  /* Phase 3: Flatten (rhs groups, process right to left) */
  for (int g = n_rg - 1; g >= 0; g--) {
    int gs = rhs_grp[g][0], ge = rhs_grp[g][1];
    if (ge - gs <= 1) continue;
    int64_t flat = 1;
    if (gs < 0 || ge > cur_ndim) return NULL;
    for (int i = gs; i < ge; i++)
      if (cur_shape[i] < 0 || __builtin_mul_overflow(flat, cur_shape[i], &flat)) return NULL;
    int64_t ns[POLY_MAX_DIMS];
    int nn = 0;
    for (int i = 0; i < gs; i++)
      ns[nn++] = cur_shape[i];
    ns[nn++] = flat;
    for (int i = ge; i < cur_ndim; i++)
      ns[nn++] = cur_shape[i];
    result = poly_uop_reshape(ctx, result, ns, nn);
    if (!result) return NULL;
    memcpy(cur_shape, ns, nn * sizeof(int64_t));
    cur_ndim = nn;
  }

  return result;
}

PolyTensor *poly_tensor_rearrange(
    PolyCtx *ctx,
    const char *formula,
    PolyTensor *tensor,
    const char *axis_names,
    const int64_t *axis_values,
    int n_axis_sizes
) {
  if (!tensor_roots_owned_by_ctx(ctx, tensor)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, tensor);
  if (build_logical < 0) return NULL;
  /* Pinned rearrange is unflatten -> permute -> flatten on Tensor.uop
   * (mixin/movement.py:340-383). The Tensor boundary runs that unchanged raw program on
   * each exact root; frontends never reconstruct the physical occurrence. */
  PolyUOp *physical =
      poly_uop_rearrange(ctx, formula, tensor->uop_physical, axis_names, axis_values, n_axis_sizes);
  PolyUOp *logical =
      build_logical ? poly_uop_rearrange(
                          ctx, formula, tensor->uop_logical, axis_names, axis_values, n_axis_sizes
                      )
                    : NULL;
  return tensor_unary_result(ctx, tensor, logical, physical);
}

/* Gather (embedding lookup) */

PolyUOp *poly_uop_gather_dim(PolyCtx *ctx, PolyUOp *x, int dim, PolyUOp *index) {
  if (!ctx || !x || !index) return NULL;
  int64_t shape[POLY_MAX_DIMS], index_shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, x, shape);
  int index_ndim = uop_shape(ctx, index, index_shape);
  if (ndim < 0 || index_ndim < 0 || ndim != index_ndim) return NULL;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) return NULL;
  for (int d = 0; d < ndim; d++)
    if (d != dim && shape[d] < index_shape[d]) return NULL;

  int64_t ends[POLY_MAX_DIMS];
  for (int d = 0; d < ndim; d++)
    ends[d] = (d == dim) ? -1 : index_shape[d];
  PolyUOp *xs = poly_uop_shrink_to(ctx, x, ends, ndim);
  if (!xs) return NULL;

  PolyUOp *xu = poly_unsqueeze_axis(ctx, xs, -1);
  if (!xu) return NULL;
  int xu_ndim = ndim + 1;
  int64_t perm[POLY_MAX_DIMS];
  for (int i = 0; i < xu_ndim; i++)
    perm[i] = i;
  perm[dim] = xu_ndim - 1;
  perm[xu_ndim - 1] = dim;
  PolyUOp *xg = poly_uop_permute(ctx, xu, perm, xu_ndim);
  if (!xg) return NULL;

  PolyUOp *index_u = poly_unsqueeze_axis(ctx, index, -1);
  if (!index_u) return NULL;
  PolyUOp *mask = one_hot_along_dim(ctx, index_u, shape[dim], -1);
  if (!mask) return NULL;
  /* Current gather spells this as `mask.where(x, 0)` with a scalar weakint
   * literal and explicitly retains x.dtype through the reduction
   * (mixin/op.py:1026-1044). */
  PolyUOp *selected = poly_uop_where(ctx, mask, xg, poly_uop_const_exact_int(ctx, POLY_WEAKINT, 0));
  if (!selected) return NULL;
  return sum_axis_keep_dtype(ctx, selected, -1);
}

/* _do_reduction and mean from mixin/op.py. Shapes remain exact: never use
 * allocation maxima as a loss denominator or gather dimension. */
static PolyUOp *pointwise_numel(PolyCtx *ctx, PolyUOp *x) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 0) return NULL;
  PolyUOp *count = poly_uop_const_exact_int(ctx, POLY_WEAKINT, 1);
  for (int i = 0; count && i < ndim; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, x, i);
    int64_t n, d;
    if (poly_uop_const_i64(count, &n) == 0 && poly_uop_const_i64(dim, &d) == 0) {
      if (n < 0 || d < 0 || (d != 0 && n > INT64_MAX / d)) return NULL;
      count = poly_uop_const_exact_int(ctx, POLY_WEAKINT, n * d);
    } else
      count = dim ? poly_uop_mul(ctx, count, dim) : NULL;
  }
  return count;
}

static PolyUOp *pointwise_sum(PolyCtx *ctx, PolyUOp *x) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  int64_t axes[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    axes[i] = i;
  return sum_axes_root(ctx, x, axes, ndim, false);
}

static PolyUOp *pointwise_loss_reduce(PolyCtx *ctx, PolyUOp *x, int reduction) {
  if (!ctx || !x) return NULL;
  if (reduction == 0) return x;
  if (reduction == 1) return pointwise_sum(ctx, x);
  if (reduction != 2) return NULL;
  PolyDType acc;
  if (!poly_sum_acc_dtype(x->dtype, &acc)) return NULL;
  PolyUOp *numerator = pointwise_sum(ctx, poly_uop_cast(ctx, x, acc));
  PolyUOp *out = poly_uop_div(ctx, numerator, pointwise_numel(ctx, x));
  return out ? poly_uop_cast(ctx, out, poly_dtype_is_float(x->dtype) ? x->dtype : POLY_FLOAT32)
             : NULL;
}

/* Pinned mixin/op.py:1696-1708: negation is on Y before multiplication;
 * moving it outside the final sum changes the physical graph and rounding.
 * Integral/boolean operands promote to the common floating dtype before
 * negation/subtraction so unsigned/boolean targets do not wrap or invert. */
PolyUOp *poly_uop_binary_crossentropy(PolyCtx *ctx, PolyUOp *x, PolyUOp *target, int reduction) {
  if (!ctx || !x || !target || reduction < 0 || reduction > 2) return NULL;
  PolyDType common;
  if (!poly_dtype_least_upper(x->dtype, target->dtype, &common) ||
      !poly_dtype_least_upper_float(common, &common))
    return NULL;
  if (!poly_dtype_is_float(x->dtype)) {
    x = poly_uop_elementwise_promote(ctx, x, common);
    if (!x) return NULL;
  }
  if (!poly_dtype_is_float(target->dtype)) {
    target = poly_uop_elementwise_promote(ctx, target, common);
    if (!target) return NULL;
  }
  PolyUOp *positive =
      poly_uop_mul(ctx, poly_uop_elementwise_neg(ctx, target), poly_uop_log(ctx, x));
  PolyUOp *negative = poly_uop_mul(
      ctx, poly_uop_elementwise_scalar_binop(ctx, POLY_OP_SUB, target, POLY_INT32, 1, true),
      poly_uop_log(ctx, poly_uop_elementwise_scalar_binop(ctx, POLY_OP_SUB, x, POLY_INT32, 1, true))
  );
  return pointwise_loss_reduce(ctx, poly_uop_sub(ctx, positive, negative), reduction);
}

PolyUOp *poly_uop_binary_crossentropy_logits(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *target,
    PolyUOp *weight,
    int reduction
) {
  if (!ctx || !x || !target || reduction < 0 || reduction > 2) return NULL;
  /* Both log-probabilities require floating negation. Promoting only inside
   * logsigmoid is too late for the negative-logit branch (bool/unsigned/minimum). */
  PolyDType compute_dtype;
  if (!poly_dtype_least_upper_float(x->dtype, &compute_dtype)) return NULL;
  x = poly_uop_elementwise_promote(ctx, x, compute_dtype);
  if (!x) return NULL;
  PolyUOp *weighted_target =
      weight ? poly_uop_mul(ctx, weight, target)
             : poly_uop_elementwise_scalar_binop(ctx, POLY_OP_MUL, target, POLY_INT32, 1, true);
  PolyUOp *positive = poly_uop_mul(ctx, weighted_target, poly_uop_logsigmoid(ctx, x));
  PolyUOp *negative = poly_uop_mul(
      ctx, poly_uop_elementwise_scalar_binop(ctx, POLY_OP_SUB, target, POLY_INT32, 1, true),
      poly_uop_logsigmoid(ctx, poly_uop_elementwise_neg(ctx, x))
  );
  return pointwise_loss_reduce(
      ctx, poly_uop_elementwise_neg(ctx, poly_uop_add(ctx, positive, negative)), reduction
  );
}

PolyUOp *poly_uop_nll_loss(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *target,
    PolyUOp *weight,
    PolyUOp *ignore_index,
    int reduction
) {
  if (!ctx || !x || !target || reduction < 0 || reduction > 2) return NULL;
  int ndim = poly_uop_ndim(ctx, target);
  if (ndim < 1 || ndim + 1 >= POLY_MAX_DIMS || poly_uop_ndim(ctx, x) != ndim + 1) return NULL;
  PolyUOp *shape[POLY_MAX_DIMS], *index_shape[POLY_MAX_DIMS];
  /* The existing gather owner is concrete-shape only. Reject symbolic shapes
   * here instead of silently capturing its allocation maxima. */
  for (int i = 0; i <= ndim; i++) {
    int64_t dim;
    if (poly_uop_const_i64(poly_uop_shape_dim(ctx, x, i), &dim) != 0) return NULL;
  }
  for (int i = 0; i < ndim; i++) {
    int64_t dim;
    shape[i] = poly_uop_shape_dim(ctx, target, i);
    if (poly_uop_const_i64(shape[i], &dim) != 0) return NULL;
  }
  index_shape[0] = shape[0];
  index_shape[1] = poly_uop_const_exact_int(ctx, POLY_WEAKINT, 1);
  for (int i = 1; i < ndim; i++)
    index_shape[i + 1] = shape[i];
  if (weight) {
    PolyUOp *count = pointwise_numel(ctx, target);
    PolyUOp *flat = count ? poly_uop_reshape_symbolic(ctx, target, &count, 1) : NULL;
    weight = flat ? poly_uop_gather_dim(ctx, weight, 0, flat) : NULL;
    weight = weight ? poly_uop_reshape_symbolic(ctx, weight, shape, ndim) : NULL;
  } else
    weight = poly_uop_const_like(ctx, target, poly_arg_int(1));
  if (!weight) return NULL;
  PolyUOp *masked =
      ignore_index ? poly_uop_mul(ctx, weight, poly_uop_ne(ctx, target, ignore_index)) : weight;
  PolyUOp *index = poly_uop_reshape_symbolic(ctx, target, index_shape, ndim + 1);
  PolyUOp *selected = index ? poly_uop_gather_dim(ctx, x, 1, index) : NULL;
  selected = selected ? poly_uop_reshape_symbolic(ctx, selected, shape, ndim) : NULL;
  PolyUOp *nll =
      selected ? poly_uop_mul(ctx, poly_uop_elementwise_neg(ctx, selected), masked) : NULL;
  if (!nll) return NULL;
  return reduction == 2 ? poly_uop_div(ctx, pointwise_sum(ctx, nll), pointwise_sum(ctx, masked))
                        : pointwise_loss_reduce(ctx, nll, reduction);
}

PolyTensor *poly_tensor_gather_dim(PolyCtx *ctx, PolyTensor *x, int dim, PolyTensor *index) {
  PolyTensor *inputs[2] = {x, index};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *x_current = tensor_current_uop(x);
  PolyUOp *index_current = tensor_current_uop(index);
  if (!x_current || !index_current) return NULL;
  PolyUOp *physical = poly_uop_gather_dim(ctx, x_current, dim, index_current);
  PolyUOp *logical =
      build_logical ? poly_uop_gather_dim(ctx, x->uop_logical, dim, index->uop_logical) : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 2);
}

typedef struct {
  PolyUOp *src;
  PolyUOp *mask;
  int64_t self_shape[POLY_MAX_DIMS];
  int ndim;
} PolyScatterPrepared;

static PolyUOp *poly_pad_to_scatter_self(
    PolyCtx *ctx,
    PolyUOp *x,
    const int64_t *self_shape,
    int ndim
) {
  if (!ctx || !x || !self_shape || ndim < 0 || ndim >= POLY_MAX_DIMS) return NULL;
  int64_t cur_shape[POLY_MAX_DIMS];
  int cur_ndim = uop_shape(ctx, x, cur_shape);
  if (cur_ndim != ndim + 1) return NULL;
  int64_t pads[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    if (cur_shape[i] > self_shape[i]) return NULL;
    pads[i][0] = 0;
    pads[i][1] = self_shape[i] - cur_shape[i];
  }
  pads[ndim][0] = 0;
  pads[ndim][1] = 0;
  return poly_uop_pad(ctx, x, pads, ndim + 1);
}

static bool poly_prepare_scatter(
    PolyCtx *ctx,
    PolyUOp *self,
    int dim,
    PolyUOp *index,
    PolyUOp *src,
    PolyScatterPrepared *out
) {
  if (!ctx || !self || !index || !src || !out) return false;
  int64_t self_shape[POLY_MAX_DIMS], index_shape[POLY_MAX_DIMS], src_shape[POLY_MAX_DIMS];
  int ndim = uop_shape(ctx, self, self_shape);
  int index_ndim = uop_shape(ctx, index, index_shape);
  int src_ndim = uop_shape(ctx, src, src_shape);
  if (ndim < 0 || index_ndim != ndim || src_ndim != ndim || ndim + 1 > POLY_MAX_DIMS) return false;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) return false;
  if (!poly_dtype_eq(self->dtype, src->dtype)) return false;

  for (int d = 0; d < ndim; d++) {
    if (d != dim && self_shape[d] < index_shape[d]) return false;
    if (src_shape[d] < index_shape[d]) return false;
  }

  int64_t ends[POLY_MAX_DIMS];
  for (int d = 0; d < ndim; d++)
    ends[d] = index_shape[d];
  PolyUOp *src_s = poly_uop_shrink_to(ctx, src, ends, ndim);
  if (!src_s) return false;

  PolyUOp *src_u = poly_unsqueeze_axis(ctx, src_s, -1);
  if (!src_u) return false;
  int64_t src_exp_shape[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    src_exp_shape[i] = index_shape[i];
  src_exp_shape[ndim] = self_shape[dim];
  src_u = poly_uop_expand(ctx, src_u, src_exp_shape, ndim + 1);
  if (!src_u) return false;

  int64_t perm[POLY_MAX_DIMS];
  for (int i = 0; i < ndim + 1; i++)
    perm[i] = i;
  perm[dim] = ndim;
  perm[ndim] = dim;
  PolyUOp *src_t = poly_uop_permute(ctx, src_u, perm, ndim + 1);
  if (!src_t) return false;
  src_t = poly_pad_to_scatter_self(ctx, src_t, self_shape, ndim);
  if (!src_t) return false;

  /* Tinygrad 2026-08-22/a9069c177a9d mixin/op.py:1093 constructs
   * index.unsqueeze(-1)._one_hot_along_dim(...).transpose(-1, dim). */
  PolyUOp *index_u = poly_unsqueeze_axis(ctx, index, -1);
  PolyUOp *mask = index_u ? one_hot_along_dim(ctx, index_u, self_shape[dim], -1) : NULL;
  if (mask) mask = poly_uop_permute(ctx, mask, perm, ndim + 1);
  if (!mask) return false;
  mask = poly_pad_to_scatter_self(ctx, mask, self_shape, ndim);
  if (!mask) return false;

  memcpy(out->self_shape, self_shape, sizeof(int64_t) * (size_t)ndim);
  out->ndim = ndim;
  out->src = src_t;
  out->mask = mask;
  return true;
}

/* C spelling of current Tinygrad 2026-08-22/a9069c177a9d public
 * `.sum/.max/.prod(-1)` reduction boundary (mixin/reduce.py:13-71). */
static PolyUOp *reduce_last(PolyCtx *ctx, PolyOps op, PolyUOp *x) {
  if (!ctx || !x) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim <= 0) return NULL;
  int64_t axes[1] = {ndim - 1};
  if (op == POLY_OP_ADD) return sum_axes_root(ctx, x, axes, 1, false);
  PolyDType strong = poly_dtype_strong(x->dtype);
  PolyUOp *src = poly_dtype_eq(x->dtype, strong) ? x : poly_uop_cast(ctx, x, strong);
  return src ? poly_uop_reduce_axis(ctx, op, src, axes, 1) : NULL;
}

/* Tinygrad 2026-08-22/a9069c177a9d mixin/op.py:1129 `_inv_mask`. */
static PolyUOp *scatter_inv_mask(PolyCtx *ctx, PolyUOp *mask, PolyUOp *a, PolyUOp *b) {
  PolyUOp *any = reduce_last(ctx, POLY_OP_MAX, mask);
  PolyUOp *inv = any ? poly_uop_logical_not(ctx, any) : NULL;
  return inv ? poly_uop_where(ctx, inv, a, b) : NULL;
}

PolyUOp *poly_uop_scatter_reduce(
    PolyCtx *ctx,
    PolyUOp *self,
    int dim,
    PolyUOp *index,
    PolyUOp *src,
    const char *reduce,
    int include_self
) {
  if (!reduce) return NULL;
  PolyScatterPrepared p = {0};
  if (!poly_prepare_scatter(ctx, self, dim, index, src, &p)) return NULL;

  PolyDType dt = src->dtype;
  /* Tinygrad mixin/op.py:1129-1132 passes Python 0/1 through _broadcasted;
   * the literals remain weak but adopt the result kind. */
  PolyDType weak_dt = poly_dtype_weak(dt);
  PolyUOp *zero = poly_uop_const(ctx, poly_arg_int(0), weak_dt);
  PolyUOp *one = poly_uop_const(ctx, poly_arg_int(1), weak_dt);
  if (!zero || !one) return NULL;

  if (strcmp(reduce, "sum") == 0 || strcmp(reduce, "mean") == 0) {
    PolyUOp *selected = poly_uop_where(ctx, p.mask, p.src, zero);
    PolyUOp *sum = reduce_last(ctx, POLY_OP_ADD, selected);
    if (!sum) return NULL;
    PolyUOp *base = include_self ? self : scatter_inv_mask(ctx, p.mask, self, zero);
    PolyUOp *total = poly_uop_add(ctx, sum, base);
    if (strcmp(reduce, "sum") == 0) return total;

    PolyUOp *weak_one = poly_uop_const_exact_int(ctx, POLY_WEAKINT, 1);
    PolyUOp *weak_zero = poly_uop_const_exact_int(ctx, POLY_WEAKINT, 0);
    PolyUOp *mask_i = poly_uop_where(ctx, p.mask, weak_one, weak_zero);
    PolyUOp *count = reduce_last(ctx, POLY_OP_ADD, mask_i);
    PolyUOp *inc = include_self ? weak_one : scatter_inv_mask(ctx, p.mask, weak_one, weak_zero);
    if (!count || !inc) return NULL;
    PolyUOp *den = poly_uop_add(ctx, count, inc);
    return poly_uop_div(ctx, total, den);
  }

  if (strcmp(reduce, "prod") == 0) {
    PolyUOp *selected = poly_uop_where(ctx, p.mask, p.src, one);
    PolyUOp *prod = reduce_last(ctx, POLY_OP_MUL, selected);
    if (!prod) return NULL;
    PolyUOp *base = include_self ? self : scatter_inv_mask(ctx, p.mask, self, one);
    return poly_uop_mul(ctx, prod, base);
  }

  if (strcmp(reduce, "amax") == 0 || strcmp(reduce, "amin") == 0) {
    bool is_min = strcmp(reduce, "amin") == 0;
    PolyUOp *typed_fill = NULL;
    if (!poly_dtype_bound_const(ctx, dt, !is_min, &typed_fill)) return NULL;
    /* `src.dtype.min/max` is a Python scalar at mixin/op.py:1133-1134.
     * Preserve bool, weakint, or weakfloat until _broadcasted promotes it. */
    PolyDType py_dt = poly_dtype_is_bool(dt) ? POLY_BOOL : poly_dtype_weak(dt);
    PolyUOp *fill = poly_uop_const(ctx, typed_fill->arg, py_dt);
    if (!fill) return NULL;
    PolyUOp *selected = poly_uop_where(ctx, p.mask, p.src, fill);
    PolyUOp *reduced = NULL;
    if (is_min) {
      /* Pinned scatter amin calls Tensor.min, whose integer path is
       * inverse/MAX/inverse (mixin/op.py:1134,
       * mixin/elementwise.py:379-393). */
      PolyUOp *inverse = poly_uop_elementwise_inverse(ctx, selected);
      PolyUOp *max_inverse = inverse ? reduce_last(ctx, POLY_OP_MAX, inverse) : NULL;
      reduced = max_inverse ? poly_uop_elementwise_inverse(ctx, max_inverse) : NULL;
    } else
      reduced = reduce_last(ctx, POLY_OP_MAX, selected);
    if (!reduced) return NULL;

    PolyUOp *base = include_self ? self : scatter_inv_mask(ctx, p.mask, self, fill);
    return is_min ? poly_uop_minimum(ctx, reduced, base) : poly_uop_maximum(ctx, reduced, base);
  }

  return NULL;
}

PolyUOp *poly_uop_scatter(
    PolyCtx *ctx,
    PolyUOp *self,
    int dim,
    PolyUOp *index,
    PolyUOp *src,
    const char *reduce
) {
  if (reduce && strcmp(reduce, "add") == 0)
    return poly_uop_scatter_reduce(ctx, self, dim, index, src, "sum", 1);
  if (reduce && strcmp(reduce, "multiply") == 0)
    return poly_uop_scatter_reduce(ctx, self, dim, index, src, "prod", 1);
  if (reduce && reduce[0]) return NULL;

  PolyScatterPrepared p = {0};
  if (!poly_prepare_scatter(ctx, self, dim, index, src, &p)) return NULL;
  int64_t axis = p.ndim;
  return masked_merge(ctx, self, p.src, p.mask, &axis, 1);
}

PolyTensor *poly_tensor_scatter(
    PolyCtx *ctx,
    PolyTensor *self,
    int dim,
    PolyTensor *index,
    PolyTensor *src,
    const char *reduce
) {
  if (!tensor_roots_owned_by_ctx(ctx, self) || !tensor_roots_owned_by_ctx(ctx, index) ||
      !tensor_roots_owned_by_ctx(ctx, src))
    return NULL;
  PolyTensor *inputs[3] = {self, index, src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 3);
  if (build_logical < 0) return NULL;
  /* Pinned scatter composes _pre_scatter + _masked_merge directly from the
   * ordered Tensor.uop inputs (mixin/__init__.py:1158-1174,1217-1258).
   * The Tensor boundary applies the unchanged raw program independently to both roots. */
  PolyUOp *physical = poly_uop_scatter(
      ctx, self->uop_physical, dim, index->uop_physical, src->uop_physical, reduce
  );
  PolyUOp *logical =
      build_logical ? poly_uop_scatter(
                          ctx, self->uop_logical, dim, index->uop_logical, src->uop_logical, reduce
                      )
                    : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 3);
}

PolyTensor *poly_tensor_scatter_reduce(
    PolyCtx *ctx,
    PolyTensor *self,
    int dim,
    PolyTensor *index,
    PolyTensor *src,
    const char *reduce,
    int include_self
) {
  if (!tensor_roots_owned_by_ctx(ctx, self) || !tensor_roots_owned_by_ctx(ctx, index) ||
      !tensor_roots_owned_by_ctx(ctx, src))
    return NULL;
  PolyTensor *inputs[3] = {self, index, src};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 3);
  if (build_logical < 0) return NULL;
  /* Pinned scatter_reduce runs the same reducer over exact ordered Tensor.uop
   * inputs (mixin/__init__.py:1176-1215). Keep the raw program identical. */
  PolyUOp *physical = poly_uop_scatter_reduce(
      ctx, self->uop_physical, dim, index->uop_physical, src->uop_physical, reduce, include_self
  );
  PolyUOp *logical = build_logical ? poly_uop_scatter_reduce(
                                         ctx, self->uop_logical, dim, index->uop_logical,
                                         src->uop_logical, reduce, include_self
                                     )
                                   : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 3);
}

PolyUOp *poly_uop_gather(PolyCtx *ctx, PolyUOp *table, PolyUOp *indices) {
  if (!ctx || !table || !indices || !poly_dtype_is_int(indices->dtype)) return NULL;
  int64_t table_shape[POLY_MAX_DIMS];
  int table_ndim = uop_shape(ctx, table, table_shape);
  int idx_ndim = poly_uop_ndim(ctx, indices);
  if (table_ndim != 2 || idx_ndim < 0 || idx_ndim > POLY_MAX_DIMS - 2) return NULL;

  /* nn._embedding_fwd: implicit broadcasting belongs to UOp._shape; the
   * explicit weight dtype preserves half accumulation and integer tables. */
  PolyUOp *range = arange_default_int(ctx, 0, table_shape[0], 1);
  PolyUOp *mask = poly_uop_eq(ctx, range, poly_unsqueeze_axis(ctx, indices, -1));
  PolyUOp *selected =
      poly_uop_where(ctx, poly_unsqueeze_axis(ctx, mask, -1), table, poly_uop_const_int(ctx, 0));
  int64_t axis = idx_ndim;
  return sum_axes_root_dtype(ctx, selected, &axis, 1, false, &table->dtype);
}

/* Additional composed ops */

PolyUOp *poly_uop_rope(PolyCtx *ctx, PolyUOp *x, PolyUOp *freqs_cos, PolyUOp *freqs_sin) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 1) return NULL;
  PolyUOp *width = poly_uop_shape_dim(ctx, x, ndim - 1);
  if (!width || width->op != POLY_OP_CONST || width->arg.i <= 0 || width->arg.i % 2) return NULL;
  int64_t half_dim = width->arg.i / 2;

  /* Split-half rotary layout: chunk(-1), rotate, concatenate. Only the head
   * width is fixed; batch/sequence extents must retain their bound expressions. */
  PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  for (int i = 0; i < ndim - 1; i++) {
    starts[i] = zero;
    sizes[i] = poly_uop_shape_dim(ctx, x, i);
  }
  starts[ndim - 1] = zero;
  sizes[ndim - 1] = poly_uop_const_int(ctx, half_dim);
  PolyUOp *x1 = poly_uop_shrink_symbolic(ctx, x, starts, sizes, ndim);
  starts[ndim - 1] = sizes[ndim - 1];
  PolyUOp *x2 = poly_uop_shrink_symbolic(ctx, x, starts, sizes, ndim);

  PolyUOp *r1 = poly_uop_alu2(
      ctx, POLY_OP_SUB, poly_uop_alu2(ctx, POLY_OP_MUL, x1, freqs_cos),
      poly_uop_alu2(ctx, POLY_OP_MUL, x2, freqs_sin)
  );
  PolyUOp *r2 = poly_uop_alu2(
      ctx, POLY_OP_ADD, poly_uop_alu2(ctx, POLY_OP_MUL, x2, freqs_cos),
      poly_uop_alu2(ctx, POLY_OP_MUL, x1, freqs_sin)
  );

  int64_t pad1[POLY_MAX_DIMS][2], pad2[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    pad1[i][0] = 0;
    pad1[i][1] = 0;
    pad2[i][0] = 0;
    pad2[i][1] = 0;
  }
  pad1[ndim - 1][1] = half_dim;
  pad2[ndim - 1][0] = half_dim;

  return poly_uop_alu2(
      ctx, POLY_OP_ADD, poly_uop_pad(ctx, r1, pad1, ndim), poly_uop_pad(ctx, r2, pad2, ndim)
  );
}

PolyTensor *poly_tensor_rope(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *freqs_cos,
    PolyTensor *freqs_sin
) {
  if (!tensor_roots_owned_by_ctx(ctx, x) || !tensor_roots_owned_by_ctx(ctx, freqs_cos) ||
      !tensor_roots_owned_by_ctx(ctx, freqs_sin))
    return NULL;
  PolyTensor *inputs[3] = {x, freqs_cos, freqs_sin};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 3);
  if (build_logical < 0) return NULL;
  PolyUOp *physical =
      poly_uop_rope(ctx, x->uop_physical, freqs_cos->uop_physical, freqs_sin->uop_physical);
  PolyUOp *logical =
      build_logical
          ? poly_uop_rope(ctx, x->uop_logical, freqs_cos->uop_logical, freqs_sin->uop_logical)
          : NULL;
  return tensor_composite_result(ctx, logical, physical, inputs, 3);
}

PolyUOp *poly_uop_repeat_interleave(PolyCtx *ctx, PolyUOp *x, int repeats, int dim) {
  if (!ctx || !x || repeats < 0) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 1 || ndim >= POLY_MAX_DIMS) return NULL;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) return NULL;

  PolyUOp *dims[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    dims[i] = poly_uop_shape_dim(ctx, x, i);
    if (!dims[i]) return NULL;
  }

  PolyUOp *ins[POLY_MAX_DIMS];
  int ins_ndim = ndim + 1;
  for (int i = 0; i <= dim; i++)
    ins[i] = dims[i];
  ins[dim + 1] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  if (!ins[dim + 1]) return NULL;
  for (int i = dim + 1; i < ndim; i++)
    ins[i + 1] = dims[i];
  PolyUOp *r = poly_uop_reshape_symbolic(ctx, x, ins, ins_ndim);
  if (!r) return NULL;

  PolyUOp *exp[POLY_MAX_DIMS];
  memcpy(exp, ins, (size_t)ins_ndim * sizeof(*exp));
  exp[dim + 1] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(repeats));
  if (!exp[dim + 1]) return NULL;
  r = poly_uop_expand_symbolic(ctx, r, exp, ins_ndim);
  if (!r) return NULL;

  PolyUOp *flat[POLY_MAX_DIMS];
  for (int i = 0; i < dim; i++)
    flat[i] = dims[i];
  PolyUOp *factor = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(repeats));
  flat[dim] = factor ? poly_uop_mul(ctx, dims[dim], factor) : NULL;
  if (!flat[dim]) return NULL;
  for (int i = dim + 1; i < ndim; i++)
    flat[i] = dims[i];
  return poly_uop_reshape_symbolic(ctx, r, flat, ndim);
}

PolyUOp *poly_uop_argmax(PolyCtx *ctx, PolyUOp *x, int axis, int keepdim) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim;
  ndim = uop_shape(ctx, x, shape);
  if (ndim < 1) return NULL;
  if (axis < 0) axis += ndim;
  if (axis < 0 || axis >= ndim) return NULL;

  if (poly_dtype_is_float(x->dtype) && shape[axis] > 0) x = float_order_key(ctx, x, NULL);
  int64_t N = shape[axis];

  /* A static reduction length does not imply static batch dimensions. */
  int64_t ax = axis;
  PolyUOp *x_max = max_axes_root(ctx, x, &ax, 1, true);
  if (!x_max) return NULL;
  /* Pinned `self.eq(self.max(..., keepdim=True))` delegates broadcast to
   * `_broadcast_to`, which returns the reduced root unchanged when a
   * singleton axis already gives the input shape (mixin/__init__.py:959,
   * mixin/movement.py:116-128). */
  PolyUOp *m = poly_uop_eq(ctx, x, x_max);

  /* Pinned tinygrad/mixin/__init__.py:944-963:
   *   m = self.eq(self.max(axis=axis, keepdim=True))
   *   idx = m * arange(N, 0, -1).reshape(N, *[1] * trailing)
   *   (N - idx.max(axis=axis, keepdim=keepdim)).cast(int32)
   * `arange` is default_int and Tensor promotion casts the bool mask to it. */
  PolyUOp *desc = arange_default_int(ctx, N, 0, -1);
  int desc_ndim = ndim - axis;
  int64_t desc_shape[POLY_MAX_DIMS];
  desc_shape[0] = N;
  for (int i = 1; i < desc_ndim; i++)
    desc_shape[i] = 1;
  /* Tensor.reshape returns self when the requested shape is unchanged
   * (mixin/movement.py:145-161). arange already has shape (N,). */
  if (desc_ndim != 1) desc = poly_uop_reshape(ctx, desc, desc_shape, desc_ndim);
  PolyUOp *idx = poly_uop_mul(ctx, m, desc);
  if (!idx) return NULL;

  PolyUOp *idx_max = max_axes_root(ctx, idx, &ax, 1, keepdim != 0);
  if (!idx_max) return NULL;
  PolyUOp *result =
      poly_uop_sub(ctx, poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(N)), idx_max);
  return poly_uop_cast(ctx, result, POLY_INT32);
}

PolyTensor *poly_tensor_argmax(PolyCtx *ctx, PolyTensor *src, int axis, bool keepdim) {
  if (!tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_argmax(ctx, src->uop_physical, axis, keepdim);
  PolyUOp *logical = build_logical ? poly_uop_argmax(ctx, src->uop_logical, axis, keepdim) : NULL;
  if (!physical || (build_logical && !logical)) return NULL;
  PolyTensor *out = tensor_unary_result(ctx, src, logical, physical);
  if (!out) return NULL;
  return out;
}

/* Pinned ReduceMixin.prod: unlike sum, product has no accumulation promotion. */
static PolyUOp *prod_root(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim) {
  return reduce_axes_root(ctx, x, POLY_OP_MUL, axes, n_axes, keepdim);
}

/* Pinned OpMixin.logsumexp: detach only the stabilizing maximum. */
static PolyUOp *logsumexp_root(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim) {
  PolyUOp *m = max_axes_root(ctx, x, axes, n_axes, true);
  if (poly_uop_ndim(ctx, x) == 0) n_axes = 0;
  m = m ? poly_uop_detach(ctx, m) : NULL;
  m = m ? poly_uop_where(ctx, poly_uop_isfinite(ctx, m), m, poly_uop_const_int(ctx, 0)) : NULL;
  PolyUOp *e = m ? poly_uop_exp(ctx, poly_uop_sub(ctx, x, m)) : NULL;
  PolyUOp *s = e ? sum_axes_root(ctx, e, axes, n_axes, keepdim) : NULL;
  if (!s) return NULL;
  if (!keepdim) {
    PolyUOp *shape[POLY_MAX_DIMS];
    int ndim = poly_uop_ndim(ctx, x), n = 0;
    for (int i = 0; i < ndim; i++) {
      bool reduced = false;
      for (int j = 0; j < n_axes; j++)
        reduced |= (axes[j] < 0 ? axes[j] + ndim : axes[j]) == i;
      if (!reduced) shape[n++] = poly_uop_shape_dim(ctx, m, i);
    }
    m = poly_uop_reshape_symbolic(ctx, m, shape, n);
  }
  return m ? poly_uop_add(ctx, poly_uop_log(ctx, s), m) : NULL;
}

/* Pinned OpMixin.normalize: p=0 counts nonzeros; eps clamps the norm. */
static PolyUOp *normalize_root(PolyCtx *ctx, PolyUOp *x, double p, int axis, double eps) {
  int64_t a = axis;
  PolyUOp *value = p == 0 ? poly_uop_ne(ctx, x, poly_uop_const_int(ctx, 0))
                          : poly_uop_elementwise_scalar_binop(
                                ctx, POLY_OP_POW, poly_uop_abs(ctx, x), POLY_FLOAT32, p, false
                            );
  PolyUOp *den = value ? sum_axes_root(ctx, value, &a, 1, true) : NULL;
  if (p != 0 && den)
    den = poly_uop_elementwise_scalar_binop(ctx, POLY_OP_POW, den, POLY_FLOAT32, 1 / p, false);
  den = den ? poly_uop_maximum(ctx, den, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, eps)) : NULL;
  return den ? poly_uop_div(ctx, x, den) : NULL;
}

/* Pinned OpMixin.logcumsumexp: cumulative maxima and a triangular broadcast,
 * not log(cumsum(exp(x))), which overflows before taking the logarithm. */
static PolyUOp *logcumsumexp_root(PolyCtx *ctx, PolyUOp *x, int axis) {
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim == 0) return x;
  if (ndim < 0 || ndim >= POLY_MAX_DIMS) return NULL;
  PolyUOp *xt = scan_transpose(ctx, x, axis);
  int64_t sh[POLY_MAX_DIMS];
  if (!xt || tensor_static_shape(ctx, xt, sh) < 0) return NULL;
  int64_t n = sh[ndim - 1], a = -1;
  PolyUOp *m = poly_uop_split_cumalu(ctx, xt, -1, POLY_OP_MAX);
  m = m ? poly_uop_detach(ctx, m) : NULL;
  m = m ? poly_uop_where(ctx, poly_uop_isfinite(ctx, m), m, poly_uop_const_int(ctx, 0)) : NULL;
  PolyUOp *xu = poly_unsqueeze_axis(ctx, xt, ndim - 1);
  PolyUOp *mu = m ? poly_unsqueeze_axis(ctx, m, ndim) : NULL;
  PolyUOp *ones = poly_uop_full_int_dtype(ctx, (int64_t[]){n, n}, 2, 1, POLY_BOOL);
  PolyUOp *mask = ones ? poly_uop_tril(ctx, ones, 0) : NULL;
  PolyUOp *lower = NULL;
  if (!poly_dtype_bound_const(ctx, xt->dtype, true, &lower)) return NULL;
  lower = poly_uop_const(
      ctx, lower->arg, poly_dtype_is_float(xt->dtype) ? POLY_WEAKFLOAT : POLY_WEAKINT
  );
  PolyUOp *delta = xu && mu ? poly_uop_sub(ctx, xu, mu) : NULL;
  PolyUOp *selected = mask && delta ? poly_uop_where(ctx, mask, delta, lower) : NULL;
  PolyUOp *s = selected ? sum_axes_root(ctx, poly_uop_exp(ctx, selected), &a, 1, false) : NULL;
  return s ? scan_transpose(ctx, poly_uop_add(ctx, poly_uop_log(ctx, s), m), axis) : NULL;
}

/* Pinned ElementwiseMixin.gelu(approximate="none"). The tanh owner is unchanged. */
static PolyUOp *gelu_exact_root(PolyCtx *ctx, PolyUOp *x) {
  PolyUOp *scaled = poly_uop_div(ctx, x, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, sqrt(2)));
  PolyUOp *e = scaled ? poly_uop_erf(ctx, scaled) : NULL;
  PolyUOp *half = poly_uop_elementwise_scalar_binop(ctx, POLY_OP_MUL, x, POLY_FLOAT32, 0.5, false);
  return e && half
             ? poly_uop_mul(
                   ctx, half,
                   poly_uop_elementwise_scalar_binop(ctx, POLY_OP_ADD, e, POLY_FLOAT32, 1., true)
               )
             : NULL;
}

/* MovementMixin.diag: pad/flatten/crop, including the empty vector. */
static PolyUOp *diag_root(PolyCtx *ctx, PolyUOp *x) {
  int64_t sh[POLY_MAX_DIMS];
  int ndim;
  ndim = tensor_static_shape(ctx, x, sh);
  if (ndim != 1 || (sh[0] && sh[0] > INT64_MAX / sh[0])) return NULL;
  int64_t n = sh[0];
  if (n == INT64_MAX) return NULL;
  PolyUOp *r = poly_uop_reshape(ctx, x, (int64_t[]){n, 1}, 2);
  r = r ? poly_uop_pad(ctx, r, (int64_t[][2]){{0, 0}, {0, n}}, 2) : NULL;
  if (n && n + 1 > INT64_MAX / n) return NULL;
  r = r ? poly_uop_reshape(ctx, r, (int64_t[]){n * (n + 1)}, 1) : NULL;
  r = r ? poly_uop_shrink(ctx, r, (int64_t[][2]){{0, n * n}}, 1) : NULL;
  return r ? poly_uop_reshape(ctx, r, (int64_t[]){n, n}, 2) : NULL;
}

/* MovementMixin.diagonal moves the selected axes last, then strides the
 * square by d+1 via reshape/pad/shrink. No gather or new indexing dialect. */
static PolyUOp *diagonal_root(PolyCtx *ctx, PolyUOp *x, int64_t offset, int dim1, int dim2) {
  int64_t sh[POLY_MAX_DIMS], perm[POLY_MAX_DIMS], crop[POLY_MAX_DIMS][2];
  int ndim;
  ndim = tensor_static_shape(ctx, x, sh);
  if (ndim < 2 || offset == INT64_MIN) return NULL;
  if (dim1 < 0) dim1 += ndim;
  if (dim2 < 0) dim2 += ndim;
  if (dim1 < 0 || dim2 < 0 || dim1 >= ndim || dim2 >= ndim || dim1 == dim2) return NULL;
  int j = 0;
  for (int i = 0; i < ndim; i++)
    if (i != dim1 && i != dim2) perm[j++] = i;
  perm[j++] = dim1;
  perm[j] = dim2;
  x = poly_uop_permute(ctx, x, perm, ndim);
  if (!x || tensor_static_shape(ctx, x, sh) < 0) return NULL;
  for (int i = 0; i < ndim; i++) {
    crop[i][0] = 0;
    crop[i][1] = sh[i];
  }
  crop[offset >= 0 ? ndim - 1 : ndim - 2][0] = offset >= 0 ? offset : -(int64_t)offset;
  x = poly_uop_shrink(ctx, x, crop, ndim);
  if (!x || tensor_static_shape(ctx, x, sh) < 0) return NULL;
  int64_t d = sh[ndim - 1] < sh[ndim - 2] ? sh[ndim - 1] : sh[ndim - 2];
  if (!d) {
    sh[ndim - 2] = 0;
    return poly_uop_reshape(ctx, x, sh, ndim - 1);
  }
  if (d == INT64_MAX || d > INT64_MAX / (d + 1)) return NULL;
  for (int i = 0; i < ndim; i++) {
    crop[i][0] = 0;
    crop[i][1] = i >= ndim - 2 ? d : sh[i];
  }
  x = poly_uop_shrink(ctx, x, crop, ndim);
  sh[ndim - 2] = d * d;
  x = x ? poly_uop_reshape(ctx, x, sh, ndim - 1) : NULL;
  int64_t pads[POLY_MAX_DIMS][2] = {{0}};
  pads[ndim - 2][1] = d;
  x = x ? poly_uop_pad(ctx, x, pads, ndim - 1) : NULL;
  sh[ndim - 2] = d;
  sh[ndim - 1] = d + 1;
  x = x ? poly_uop_reshape(ctx, x, sh, ndim) : NULL;
  crop[ndim - 1][1] = 1;
  x = x ? poly_uop_shrink(ctx, x, crop, ndim) : NULL;
  return x ? poly_uop_reshape(ctx, x, sh, ndim - 1) : NULL;
}

/* MovementMixin.unfold delegates window construction to the existing _pool. */
static PolyUOp *unfold_root(PolyCtx *ctx, PolyUOp *x, int dim, int64_t size, int64_t step) {
  int64_t sh[POLY_MAX_DIMS], perm[POLY_MAX_DIMS], inverse[POLY_MAX_DIMS];
  int ndim;
  ndim = tensor_static_shape(ctx, x, sh);
  if (ndim < 1 || ndim >= POLY_MAX_DIMS || size < 0 || step <= 0) return NULL;
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim || size > sh[dim]) return NULL;
  /* Upstream f565371: an empty axis has one zero-width window. Pooling's
   * general construction divides by the input extent and cannot express it. */
  if (sh[dim] == 0) {
    sh[dim] = 1;
    sh[ndim] = 0;
    return poly_uop_reshape(ctx, x, sh, ndim + 1);
  }
  int j = 0;
  for (int i = 0; i < ndim; i++)
    if (i != dim) perm[j++] = i;
  perm[j] = dim;
  for (int i = 0; i < ndim; i++)
    inverse[perm[i]] = i;
  inverse[ndim] = ndim;
  x = poly_uop_permute(ctx, x, perm, ndim);
  int64_t k = size, s = step, dilation = 1;
  x = x ? poly_uop_pool(ctx, x, &k, 1, &s, &dilation) : NULL;
  return x ? poly_uop_permute(ctx, x, inverse, ndim + 1) : NULL;
}

static PolyUOp *argmin_root(PolyCtx *ctx, PolyUOp *x, int axis, bool keepdim) {
  /* OpMixin.argmin uses _inverse, preserving unsigned and signed extrema. */
  x = poly_uop_elementwise_inverse(ctx, x);
  return x ? poly_uop_argmax(ctx, x, axis, keepdim) : NULL;
}

static PolyUOp *pad_mode_root(PolyCtx *ctx, PolyUOp *x, int64_t *pairs, int ndim, int mode) {
  /* OpMixin.pad's nonconstant branches. Mode is an ABI tag, not a new op. */
  if (mode == 1) return poly_uop_pad_circular(ctx, x, (int64_t(*)[2])pairs, ndim);
  if (mode == 2) return poly_uop_pad_reflect(ctx, x, (int64_t(*)[2])pairs, ndim);
  if (mode == 3) return poly_uop_pad_replicate(ctx, x, (int64_t(*)[2])pairs, ndim);
  return NULL;
}

PolyTensor *poly_tensor_prod(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = prod_root(ctx, src->uop_physical, axes, n_axes, keepdim);
  PolyUOp *logical = build_logical ? prod_root(ctx, src->uop_logical, axes, n_axes, keepdim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_logsumexp(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = logsumexp_root(ctx, src->uop_physical, axes, n_axes, keepdim);
  PolyUOp *logical =
      build_logical ? logsumexp_root(ctx, src->uop_logical, axes, n_axes, keepdim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_normalize(PolyCtx *ctx, PolyTensor *src, double p, int axis, double eps) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = normalize_root(ctx, src->uop_physical, p, axis, eps);
  PolyUOp *logical = build_logical ? normalize_root(ctx, src->uop_logical, p, axis, eps) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_logcumsumexp(PolyCtx *ctx, PolyTensor *src, int axis) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = logcumsumexp_root(ctx, src->uop_physical, axis);
  PolyUOp *logical = build_logical ? logcumsumexp_root(ctx, src->uop_logical, axis) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_gelu_exact(PolyCtx *ctx, PolyTensor *src) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = gelu_exact_root(ctx, src->uop_physical);
  PolyUOp *logical = build_logical ? gelu_exact_root(ctx, src->uop_logical) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_diag(PolyCtx *ctx, PolyTensor *src) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = diag_root(ctx, src->uop_physical);
  PolyUOp *logical = build_logical ? diag_root(ctx, src->uop_logical) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_diagonal(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t offset,
    int dim1,
    int dim2
) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = diagonal_root(ctx, src->uop_physical, offset, dim1, dim2);
  PolyUOp *logical =
      build_logical ? diagonal_root(ctx, src->uop_logical, offset, dim1, dim2) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_unfold(PolyCtx *ctx, PolyTensor *src, int dim, int64_t size, int64_t step) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = unfold_root(ctx, src->uop_physical, dim, size, step);
  PolyUOp *logical = build_logical ? unfold_root(ctx, src->uop_logical, dim, size, step) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_argmin(PolyCtx *ctx, PolyTensor *src, int axis, bool keepdim) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = argmin_root(ctx, src->uop_physical, axis, keepdim);
  PolyUOp *logical = build_logical ? argmin_root(ctx, src->uop_logical, axis, keepdim) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_pad_mode(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *pairs,
    int ndim,
    int mode
) {
  /* Tensor._apply_uop: build the same composition for each owned domain. */
  int build_logical = tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = pad_mode_root(ctx, src->uop_physical, pairs, ndim, mode);
  PolyUOp *logical = build_logical ? pad_mode_root(ctx, src->uop_logical, pairs, ndim, mode) : NULL;
  return tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_stack(PolyCtx *ctx, PolyTensor **inputs, int n_inputs, int dim) {
  /* MovementMixin.stack plus Tensor._apply_uop's ordered domain ownership.
   * Temporary pointer arrays own no roots; input handles stay live throughout. */
  if (n_inputs <= 0 || n_inputs > UINT16_MAX || !inputs) return NULL;
  int logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (logical < 0) return NULL;
  PolyUOp **roots = malloc((size_t)n_inputs * sizeof(*roots));
  if (!roots) return NULL;
  for (int i = 0; i < n_inputs; i++)
    roots[i] = inputs[i]->uop_physical;
  PolyUOp *p = poly_uop_stack_axis(ctx, roots, n_inputs, dim), *l = NULL;
  if (logical && p) {
    for (int i = 0; i < n_inputs; i++)
      roots[i] = inputs[i]->uop_logical;
    l = poly_uop_stack_axis(ctx, roots, n_inputs, dim);
  }
  free(roots);
  return tensor_composite_result(ctx, l, p, inputs, n_inputs);
}

static PolyUOp *sparse_categorical_crossentropy_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *target,
    int64_t ignore_index,
    double smoothing,
    int reduction
) {
  /* Pinned OpMixin.sparse_categorical_crossentropy: classes are last, and
   * ignore_index=-1 means no mask, not "ignore negative labels". */
  int64_t shape[POLY_MAX_DIMS], axes[POLY_MAX_DIMS], last = -1;
  int ndim = tensor_static_shape(ctx, x, shape);
  if (ndim < 1 || smoothing < 0 || smoothing > 1 || reduction < 0 || reduction > 2) return NULL;
  PolyUOp *lp = poly_uop_log_softmax(ctx, x, -1);
  PolyUOp *mask =
      ignore_index == -1
          ? poly_uop_const_like_dtype(ctx, target, poly_arg_bool(true), POLY_BOOL)
          : poly_uop_ne(ctx, target, poly_uop_const_exact_int(ctx, POLY_WEAKINT, ignore_index));
  PolyUOp *index = poly_unsqueeze_axis(ctx, target, -1);
  PolyUOp *y = index ? one_hot_along_dim(ctx, index, shape[ndim - 1], -1) : NULL;
  y = mask && y ? poly_uop_mul(ctx, y, poly_unsqueeze_axis(ctx, mask, -1)) : NULL;
  if (!lp || !y) return NULL;
  PolyDType acc;
  if (!poly_sum_acc_dtype(lp->dtype, &acc)) return NULL;
  PolyUOp *mean = sum_axes_root(ctx, poly_uop_cast(ctx, lp, acc), &last, 1, false);
  mean = mean
             ? poly_uop_div(ctx, mean, poly_uop_const_exact_int(ctx, POLY_WEAKINT, shape[ndim - 1]))
             : NULL;
  mean = mean ? poly_uop_cast(ctx, mean, poly_dtype_is_float(lp->dtype) ? lp->dtype : POLY_FLOAT32)
              : NULL;
  PolyUOp *smooth =
      mean ? poly_uop_elementwise_scalar_binop(
                 ctx, POLY_OP_MUL, poly_uop_mul(ctx, mean, mask), POLY_FLOAT32, smoothing, true
             )
           : NULL;
  PolyUOp *loss = sum_axes_root(ctx, poly_uop_mul(ctx, lp, y), &last, 1, false);
  loss = loss ? poly_uop_elementwise_scalar_binop(
                    ctx, POLY_OP_MUL, loss, POLY_FLOAT32, 1 - smoothing, true
                )
              : NULL;
  loss = loss && smooth ? poly_uop_add(ctx, loss, smooth) : NULL;
  if (!loss) return NULL;
  if (reduction == 0) return poly_uop_elementwise_neg(ctx, loss);
  int rank = poly_uop_ndim(ctx, loss);
  for (int i = 0; i < rank; i++)
    axes[i] = i;
  loss = poly_uop_elementwise_neg(ctx, sum_axes_root(ctx, loss, axes, rank, false));
  if (reduction == 1) return loss;
  int mask_rank = poly_uop_ndim(ctx, mask);
  for (int i = 0; i < mask_rank; i++)
    axes[i] = i;
  PolyUOp *count = sum_axes_root(ctx, mask, axes, mask_rank, false);
  return loss && count ? poly_uop_div(ctx, loss, count) : NULL;
}

PolyTensor *poly_tensor_sparse_categorical_crossentropy(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    int64_t ignore_index,
    double smoothing,
    int reduction
) {
  PolyTensor *inputs[] = {x, target};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p = sparse_categorical_crossentropy_root(
      ctx, x->uop_physical, target->uop_physical, ignore_index, smoothing, reduction
  );
  PolyUOp *l =
      logical ? sparse_categorical_crossentropy_root(
                    ctx, x->uop_logical, target->uop_logical, ignore_index, smoothing, reduction
                )
              : NULL;
  return tensor_composite_result(ctx, l, p, inputs, 2);
}

PolyTensor *poly_tensor_bitwise_not(PolyCtx *ctx, PolyTensor *src) {
  /* ElementwiseMixin.bitwise_not: use the dtype bound, including uint64. */
  int logical = tensor_unary_builds_logical(ctx, src);
  if (logical < 0 || (!poly_dtype_is_int(src->uop_physical->dtype) &&
                      !poly_dtype_is_bool(src->uop_physical->dtype)))
    return NULL;
  PolyUOp *p = poly_uop_elementwise_inverse(ctx, src->uop_physical);
  PolyUOp *l = logical ? poly_uop_elementwise_inverse(ctx, src->uop_logical) : NULL;
  return tensor_unary_result(ctx, src, l, p);
}

PolyUOp *poly_uop_mse_loss(PolyCtx *ctx, PolyUOp *pred, PolyUOp *target) {
  /* Tensor expression (pred-target).square().mean(), including broadcast
   * shape and invocation-bound symbolic extents rather than allocation size. */
  if (!ctx || !pred || !target) return NULL;
  PolyUOp *diff = poly_uop_sub(ctx, pred, target);
  return diff ? pointwise_loss_reduce(ctx, poly_uop_mul(ctx, diff, diff), 2) : NULL;
}

/* Current CreationMixin.full keeps its value expression unchanged and makes
 * buffering an explicit final step.  Keep that one construction rule in C so
 * every frontend gets identical weak-value/strong-storage topology. */
PolyTensor *poly_tensor_full_from_value(
    PolyCtx *ctx,
    PolyUOp *value_uop,
    const int64_t *dims,
    int ndim,
    PolyDevice device,
    PolyDType dtype,
    bool dtype_explicit,
    bool buffer
) {
  if (!value_uop) return NULL;
  if (!buffer)
    return poly_tensor_create_with_roots(ctx, value_uop, value_uop, POLY_TENSOR_VALUE, device);

  /* Storage dtype is distinct from the value's dtype (Invalid is always bool).
   * Inferred weak values cross empty_like(None) and commit a width. An
   * explicitly requested weak dtype crosses UOp.new_buffer and fails instead
   * (tinygrad/mixin/creation.py:61-85, tinygrad/uop/ops.py:814-827). */
  PolyDType storage_dtype = dtype_explicit ? dtype : poly_dtype_strong(dtype);
  PolyTensor *out = poly_tensor_empty(ctx, storage_dtype, dims, ndim, device);
  if (!out) return NULL;
  bool build_logical = poly_ctx_get_logical_policy(ctx) != POLY_LOGICAL_NEVER;
  PolyUOp *physical_store = poly_uop_store_val(ctx, out->uop_physical, value_uop);
  PolyUOp *physical_src[2] = {out->uop_physical, physical_store};
  PolyUOp *physical =
      physical_store ? poly_uop(ctx, POLY_OP_AFTER, storage_dtype, physical_src, 2, poly_arg_none())
                     : NULL;
  PolyUOp *logical_store =
      build_logical ? poly_uop_store_val(ctx, out->uop_logical, value_uop) : NULL;
  PolyUOp *logical_src[2] = {out->uop_logical, logical_store};
  PolyUOp *logical =
      build_logical && logical_store
          ? poly_uop(ctx, POLY_OP_AFTER, storage_dtype, logical_src, 2, poly_arg_none())
          : NULL;
  if (!physical || (build_logical && !logical) ||
      poly_tensor_replace_roots(ctx, out, logical, physical, POLY_TENSOR_VALUE, device) != 0)
    return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_CONST_INIT;
  return out;
}

PolyUOp *poly_uop_mae_loss(PolyCtx *ctx, PolyUOp *pred, PolyUOp *target) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim;
  ndim = uop_shape(ctx, pred, shape);
  if (ndim < 0) return NULL;
  PolyUOp *diff = poly_uop_alu2(ctx, POLY_OP_SUB, pred, target);
  PolyUOp *absdiff = poly_uop_abs(ctx, diff);
  int64_t out_shape[POLY_MAX_DIMS];
  int out_ndim;
  PolyUOp *r = absdiff;
  for (int i = ndim - 1; i >= 0; i--) {
    int64_t s[POLY_MAX_DIMS];
    int sn;
    sn = uop_shape(ctx, r, s);
    r = do_reduce(ctx, POLY_OP_ADD, r, s, sn, i, 0, out_shape, &out_ndim);
  }
  int64_t numel = 1;
  for (int i = 0; i < ndim; i++)
    numel *= shape[i];
  return poly_uop_alu2(ctx, POLY_OP_FDIV, r, poly_uop_const_float(ctx, (double)numel));
}
