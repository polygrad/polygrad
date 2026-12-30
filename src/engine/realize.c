/* realize.c -- graph-driven realize: reads buffers from ctx->buffers
 * side table (managed via device.h), no external bindings needed. */

#include "../error.h"
#include "engine/realize.h"
#include "device.h"
#include "hashmap.h"
#include "ctx.h"
#include "compiler_query.h"
#include "engine/jit.h"
#include "engine/schedule.h"
#include "kernels/kernels.h"
#include "uop/ops.h"
#include "placer.h"
#include "uop/upat.h"
#include "schedule/rangeify.h"
#include "schedule/schedule.h"
#include "tensor_internal.h"
#include "utils.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CALLIFY_INLINE_UOPS 16
#define POLY_CALLIFY_TAG_MARKER INT32_MIN

static bool poly_transform_to_call_view_op(PolyOps op) {
  /* Pinned UOp.base and callify's buffer_map preserve the complete
   * GroupOp.Movement set (uop/ops.py:758-762). POLY_GROUP_MOVEMENT is the
   * exact existing six-op counterpart; using a subset rematerializes requested
   * PERMUTE/SHRINK/FLIP views after their base was already materialized. */
  return poly_opset_has(POLY_GROUP_MOVEMENT, op);
}

static bool poly_transform_to_call_after_result_view_op(const PolyUOp *u) {
  /* tensor.finalize_after restores BITCAST along with movement views. Missing
   * it also makes replace_store_after_with_contig mistake typed storage for
   * a computed destination, replacing an in-place write with a fresh buffer. */
  return poly_transform_to_call_view_op(u->op) || u->op == POLY_OP_BITCAST ||
         poly_uop_is_contiguous(u);
}

typedef struct {
  PolyUOp **items;
  int n;
  int cap;
  PolyUOp *stack[CALLIFY_INLINE_UOPS];
} CallifyUOps;

typedef struct {
  CallifyUOps stores;
  PolyMap *store_index;
  PolyMap *cached;
  PolyMap *public_index;
  PolyUOp **public_orig;
  PolyUOp **public_repl;
  int n_public;
  int public_cap;
  CallifyUOps tag_orig;
  PolyMap *requested_bases;
  PolyMap *original_uops;
  PolyMap *axis_memo;
  PolyMap *precompiled_sinks;
  PolyUOp *requested_sink; /* Borrowed during callify. */
  bool effect_sink; /* Existing STORE targets. Only lower precompiled functions. */
  bool publication_phase;
  bool failed;
} PolyTransformToCallCtx;

static void callify_uops_free(CallifyUOps *views) {
  if (!views) return;
  if (views->items != views->stack) free(views->items);
  views->items = NULL;
  views->n = 0;
  views->cap = 0;
}

static bool callify_uops_push(CallifyUOps *views, PolyUOp *u) {
  if (!views || !u) return false;
  if (!views->items) {
    views->items = views->stack;
    views->cap = (int)(sizeof(views->stack) / sizeof(views->stack[0]));
  }
  if (views->n >= views->cap) {
    if (views->cap > INT_MAX / 2 || (size_t)views->cap > SIZE_MAX / 2 / sizeof(*views->items))
      return false;
    int new_cap = views->cap ? views->cap * 2 : CALLIFY_INLINE_UOPS;
    PolyUOp **new_items = NULL;
    if (views->items == views->stack) {
      new_items = poly_compiler_malloc((size_t)new_cap * sizeof(PolyUOp *));
      if (new_items) memcpy(new_items, views->stack, (size_t)views->n * sizeof(PolyUOp *));
    } else {
      new_items = poly_compiler_realloc(views->items, (size_t)new_cap * sizeof(PolyUOp *));
    }
    if (!new_items) return false;
    views->items = new_items;
    views->cap = new_cap;
  }
  views->items[views->n++] = u;
  return true;
}

static PolyUOp *poly_transform_to_call_root(PolyUOp *u, CallifyUOps *views) {
  PolyUOp *root = u;
  if (views) views->n = 0;
  while (root && root->n_src >= 1 && !poly_uop_has_buffer_identity(root) &&
         poly_transform_to_call_view_op(root->op)) {
    if (!callify_uops_push(views, root)) return NULL;
    root = root->src[0];
  }
  return root ? root : u;
}

/* Pinned UOp.is_virtual. A device tuple needs storage even when it has no
 * single backend. ALU address space does not make a Tensor result virtual. */
static bool callify_check_virtual(PolyCtx *ctx, PolyUOp *u, bool *is_virtual) {
  PolyUOp *device = NULL;
  if (!u || (!poly_dtype_is_weak(u->dtype) && !poly_uop_try_device(ctx, u, &device))) return false;
  *is_virtual = !device;
  return true;
}

static PolyUOp *poly_transform_to_call_after_result_root(PolyUOp *u, CallifyUOps *views) {
  PolyUOp *root = u;
  if (views) views->n = 0;
  while (root && root->n_src >= 1 && !poly_uop_has_buffer_identity(root) &&
         poly_transform_to_call_after_result_view_op(root)) {
    if (!callify_uops_push(views, root)) return NULL;
    root = root->src[0];
  }
  return root ? root : u;
}

static PolyUOp *poly_transform_to_call_canonical_shape_dim(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyShape shape,
    int dim
) {
  if (!ctx || !u || dim < 0 || dim >= shape.ndim) return NULL;
  PolyUOp *value = poly_uop_shape_dim(ctx, u, dim);
  if (!value) value = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(shape.dims[dim]));
  if (value && !poly_dtype_eq(value->dtype, POLY_WEAKINT))
    value = poly_uop1(ctx, POLY_OP_CAST, POLY_WEAKINT, value, poly_arg_none());
  return poly_uop_ssimplify(ctx, value);
}

static bool poly_transform_to_call_same_exact_shape(
    PolyCtx *ctx,
    PolyUOp *a,
    PolyShape a_shape,
    PolyUOp *b,
    PolyShape b_shape
) {
  if (!ctx || !a || !b || a_shape.ndim != b_shape.ndim || a_shape.ndim < 0) return false;
  for (int i = 0; i < a_shape.ndim; i++) {
    PolyUOp *a_dim = poly_transform_to_call_canonical_shape_dim(ctx, a, a_shape, i);
    PolyUOp *b_dim = poly_transform_to_call_canonical_shape_dim(ctx, b, b_shape, i);
    if (!a_dim || !b_dim || a_dim != b_dim) return false;
  }
  return true;
}

static bool poly_transform_to_call_is_static_max_shape(PolyCtx *ctx, PolyUOp *u, PolyShape shape) {
  if (!ctx || !u || shape.ndim < 0) return false;
  for (int i = 0; i < shape.ndim; i++) {
    PolyUOp *dim = poly_transform_to_call_canonical_shape_dim(ctx, u, shape, i);
    int64_t value = 0;
    if (!dim || poly_uop_const_i64(dim, &value) != 0 || value != shape.dims[i]) return false;
  }
  return true;
}

static PolyUOp *poly_transform_to_call_rebuild_view(
    PolyCtx *ctx,
    PolyUOp *buf,
    PolyUOp *root,
    const CallifyUOps *views
) {
  if (!ctx || !buf || !root) return NULL;
  PolyShape root_shape = poly_uop_max_shape_cached(ctx, root);
  if (root_shape.ndim < 0) return NULL;

  /* Pinned callify.py:180 maps the materialized maximum-size buffer through
   * shrink_to(original_uop.shape) before rebuilding outer views. Pinned
   * movement.py:173-194 returns the input unchanged when it already has that
   * exact shape; only raw/static-max allocation storage is normalized here. */
  PolyUOp *view = buf;
  PolyShape view_shape = poly_uop_max_shape_cached(ctx, view);
  if (view_shape.ndim < 0) return NULL;
  if (!poly_transform_to_call_same_exact_shape(ctx, view, view_shape, root, root_shape)) {
    bool at_static_max = poly_shape_eq(view_shape, root_shape) &&
                         poly_transform_to_call_is_static_max_shape(ctx, view, view_shape);
    if (!at_static_max) {
      int64_t root_numel = poly_shape_numel(root_shape);
      if (view_shape.ndim != 1 || root_numel < 0 || view_shape.dims[0] != root_numel) return NULL;
      view = poly_uop_reshape(ctx, view, root_shape.dims, root_shape.ndim);
      if (!view) return NULL;
    }

    PolyUOp *starts[POLY_MAX_DIMS];
    PolyUOp *sizes[POLY_MAX_DIMS];
    PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
    for (int i = 0; i < root_shape.ndim; i++) {
      starts[i] = zero;
      sizes[i] = poly_uop_shape_dim(ctx, root, i);
      if (!sizes[i])
        sizes[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(root_shape.dims[i]));
      if (!starts[i] || !sizes[i]) return NULL;
    }
    if (!poly_transform_to_call_is_static_max_shape(ctx, root, root_shape)) {
      view = poly_uop_shrink_symbolic(ctx, view, starts, sizes, root_shape.ndim);
      if (!view) return NULL;
    }
  }
  /* finalize_after replaces only src[0]. The original dtype, symbolic
   * bounds and remaining operands already describe the view exactly. */
  for (int i = views ? views->n : 0; i && view;) {
    PolyUOp *step = views->items[--i];
    if (poly_uop_is_contiguous(step)) continue;
    view = poly_uop_replace_src0(ctx, step, view);
  }
  return view;
}

static PolyUOp *poly_transform_to_call_after_result_buffer(PolyCtx *ctx, PolyUOp *u) {
  if (poly_uop_is_bound_var(u)) return NULL;
  CallifyUOps views = {0};
  PolyUOp *root = poly_transform_to_call_after_result_root(u, &views);
  if (!root || root->op != POLY_OP_AFTER || root->n_src < 1) {
    callify_uops_free(&views);
    return NULL;
  }

  /* tensor.finalize_after strips AFTER throughout the movement chain, then
   * rebuilds every view. Leaving a nested creation AFTER inside a view would
   * publish a buffer_map value that still contains an original COPY key. */
  PolyUOp *base = root;
  while (base && base->n_src >= 1 &&
         (base->op == POLY_OP_AFTER || poly_transform_to_call_after_result_view_op(base))) {
    if (base->op != POLY_OP_AFTER && !callify_uops_push(&views, base)) {
      callify_uops_free(&views);
      return NULL;
    }
    base = base->src[0];
  }
  if (!base || !poly_uop_has_buffer_identity(base)) {
    callify_uops_free(&views);
    return NULL;
  }

  PolyUOp *ret = poly_transform_to_call_rebuild_view(ctx, base, base, &views);
  callify_uops_free(&views);
  return ret;
}

/* A generated function input can have no device. Its temporary outputs
 * still share kernels with the caller's stores. Use a scalar destination
 * only when all requested roots agree, independent of their order. */
static bool precompiled_destination(PolyCtx *ctx, PolyTransformToCallCtx *tctx, PolyUOp **out) {
  PolyUOp *sink = tctx ? tctx->requested_sink : NULL;
  *out = NULL;
  if (!sink) return true;
  PolyUOp *device = NULL;
  for (int i = 0; i < sink->n_src; i++) {
    PolyUOp *next;
    if (!poly_uop_try_device(ctx, sink->src[i], &next)) return false;
    if (!next || next->arg.kind != POLY_ARG_STRING || (device && device != next)) return true;
    device = next;
  }
  *out = device;
  return true;
}

/* Pinned callify's UOp.empty_like creates only a BUFFER identity. Physical
 * allocation belongs to exec_copy/exec_kernel, where CALL output slots are
 * prepared. Keeping construction lazy also lets a LINEAR be inspected or
 * cached without opening its eventual backend. */
static PolyUOp *poly_transform_to_call_empty_buffer_like(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyDType dtype,
    PolyShape shape,
    PolyUOp *like
) {
  /* Pinned UOp.empty_like forwards the exact self.device into new_buffer
   * (uop/ops.py:733-750). Keep the canonical DEVICE UOp already present in
   * the physical graph; reducing CPU:1 to the CPU backend here aliases the
   * result before ParamArg/Bufferize can preserve it. */
  PolyUOp *device;
  if (!poly_uop_try_device(ctx, like, &device)) return NULL;
  if (!device && like->op == POLY_OP_GETTUPLE && !precompiled_destination(ctx, tctx, &device))
    return NULL;
  if (!device) device = poly_device_uop(ctx, poly_device_default());
  if (!device || shape.ndim < 0 || shape.ndim > POLY_MAX_DIMS) return NULL;

  /* Pinned UOp.empty_like uses self.axis and shard_shape before UOp.empty
   * (uop/ops.py:742-750). UOp.axis is the source-backed proof that a wrapper
   * such as CONTIGUOUS still carries the same shard axis; descendant search is
   * not equivalent because COPY and partial SHRINK deliberately clear it. */
  int multi_axis = -1;
  int tuple_count = 0;
  if (device->arg.kind == POLY_ARG_STRING_TUPLE) {
    tuple_count = device->arg.string_tuple.n;
    if (tuple_count <= 0) return NULL;
    int axis = -1;
    if (tctx && !tctx->axis_memo && !(tctx->axis_memo = poly_map_try_new(64))) return NULL;
    if (poly_uop_axis_cached(ctx, like, tctx ? tctx->axis_memo : NULL, &axis)) {
      if (axis < 0 || axis >= shape.ndim) return NULL;
      multi_axis = axis;
    }
  }

  int64_t buffer_shape[POLY_MAX_DIMS];
  for (int i = 0; i < shape.ndim; i++)
    buffer_shape[i] = shape.dims[i];
  if (multi_axis >= 0) {
    if (buffer_shape[multi_axis] < 0 || buffer_shape[multi_axis] % tuple_count != 0) return NULL;
    buffer_shape[multi_axis] /= tuple_count;
  }
  PolyShape allocation_shape = {.dims = buffer_shape, .ndim = shape.ndim};
  int64_t numel = poly_shape_numel(allocation_shape);
  if (numel < 0) return NULL;
  PolyDType storage_dtype =
      poly_dtype_is_weak(dtype) ? poly_uop_commit_dtype(ctx, like, POLY_VOID) : dtype;
  PolyUOp *buffer =
      poly_uop_new_buffer(ctx, device, numel, storage_dtype, poly_ctx_next_unique_id(ctx));
  if (!buffer) return NULL;
  /* Pinned UOp.empty is BUFFER(prod(max_shape)).reshape(max_shape) before
   * symbolic shrink_to (uop/ops.py:742-750), while MovementMixin.reshape
   * returns self for an unchanged shape (mixin/movement.py:145-165).  Preserve
   * the natural flat BUFFER for rank-1 and shape only scalar/rank>1 outputs. */
  PolyShape natural_shape = poly_uop_max_shape_cached(ctx, buffer);
  PolyUOp *local = poly_shape_eq(natural_shape, allocation_shape)
                       ? buffer
                       : poly_uop_reshape(ctx, buffer, buffer_shape, shape.ndim);
  if (!local || multi_axis < 0) return local;
  PolyUOp *device_range = poly_uop_range(ctx, tuple_count, -1, POLY_AXIS_DEVICE);
  int64_t axis = multi_axis;
  PolyUOp *ranges[] = {device_range};
  return device_range ? poly_uop_unshard(ctx, local, &axis, ranges, 1) : NULL;
}

/* The order of writes and public mappings is observable. Keep short lists
 * linear, then index by exact UOp identity without changing their order.
 * The caller appends on slot == n. Map values are one-based. */
static int callify_slot(PolyMap **index, PolyUOp **keys, int n, PolyUOp *key) {
  if (!*index) {
    if (n < CALLIFY_INLINE_UOPS) {
      for (int i = 0; i < n; i++)
        if (keys[i] == key) return i;
      return n;
    }
    *index = poly_map_try_new((size_t)n * 2);
    if (!*index) return -1;
    for (int i = 0; i < n; i++)
      if (!poly_map_try_set(
              *index, poly_ptr_hash(keys[i]), keys[i], (void *)(uintptr_t)(i + 1), poly_ptr_eq
          ))
        return -1;
  }
  uintptr_t pos = (uintptr_t)poly_map_get(*index, poly_ptr_hash(key), key, poly_ptr_eq);
  if (pos) return (int)(pos - 1);
  if (!poly_map_try_set(*index, poly_ptr_hash(key), key, (void *)((uintptr_t)n + 1), poly_ptr_eq))
    return -1;
  return n;
}

static bool poly_transform_to_call_append_store(PolyTransformToCallCtx *tctx, PolyUOp *store) {
  if (!tctx || !store) return false;
  CallifyUOps *stores = &tctx->stores;
  int i = callify_slot(&tctx->store_index, stores->items, stores->n, store);
  return i >= 0 && (i < stores->n || callify_uops_push(stores, store));
}

static void free_precompiled_sink(const void *key, void *value, void *data) {
  (void)key;
  (void)data;
  free(value);
}

static void callify_free_workspace(PolyTransformToCallCtx *tctx) {
  if (!tctx) return;
  callify_uops_free(&tctx->stores);
  callify_uops_free(&tctx->tag_orig);
  poly_map_destroy(tctx->store_index);
  poly_map_destroy(tctx->public_index);
  poly_map_destroy(tctx->cached);
  poly_map_destroy(tctx->requested_bases);
  poly_map_destroy(tctx->original_uops);
  poly_map_destroy(tctx->axis_memo);
  poly_map_foreach(tctx->precompiled_sinks, free_precompiled_sink, NULL);
  poly_map_destroy(tctx->precompiled_sinks);
}

static void poly_transform_to_call_ctx_free(PolyTransformToCallCtx *tctx) {
  callify_free_workspace(tctx);
  free(tctx->public_orig);
  free(tctx->public_repl);
}

/* Pinned RewriteContext rebuilds a source-changing UOp with the original
 * op/dtype/arg/tag. Polygrad's tag is split into tag/tag_arg, so both fields
 * are part of the same reconstruction identity. */
static PolyUOp *poly_rebuild_with_sources(PolyCtx *ctx, PolyUOp *u, PolyUOp **src) {
  if (!ctx || !u || (u->n_src > 0 && !src)) return NULL;
  return (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(ctx, u->op, u->dtype, src, u->n_src, u->arg, u->tag, u->tag_arg)
             : poly_uop(ctx, u->op, u->dtype, src, u->n_src, u->arg);
}

static PolyUOp *poly_uop_with_metadata_from(
    PolyCtx *ctx,
    PolyUOp *prototype,
    PolyOps op,
    PolyDType dtype,
    PolyUOp **src,
    int n_src,
    PolyArg arg
) {
  if (!ctx || !prototype || (n_src > 0 && !src)) return NULL;
  return (prototype->tag != 0 || prototype->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(
                   ctx, op, dtype, src, n_src, arg, prototype->tag, prototype->tag_arg
               )
             : poly_uop(ctx, op, dtype, src, n_src, arg);
}

static PolyUOp *poly_transform_to_call_fail(
    PolyTransformToCallCtx *tctx,
    PolyUOp **out_uops,
    int n
) {
  if (out_uops)
    for (int i = 0; i < n; i++)
      out_uops[i] = NULL;
  poly_transform_to_call_ctx_free(tctx);
  return NULL;
}

/* Only AFTER(target, STORE(target, ...)) is a single assignment. */
static PolyUOp *callify_assignment(PolyUOp *u) {
  if (u->op != POLY_OP_AFTER || u->n_src != 2 || poly_uop_is_bound_var(u)) return NULL;
  PolyUOp *store = u->src[1];
  return store && u->src[0] && store->op == POLY_OP_STORE && store->n_src >= 2 &&
                 store->src[0] == u->src[0]
             ? store
             : NULL;
}

static bool collect_ordered_buffers(
    PolyCtx *ctx,
    PolyUOp *sink,
    CallifyUOps *ordered,
    CallifyUOps *stage_views,
    bool exporting
);

static PolyUOp *as_extern(PolyCtx *ctx, PolyUOp *u, int slot) {
  if (poly_uop_is_bound_var(u))
    u = poly_uop_unbind_var(u);
  else if (!poly_uop_is_buffer(u))
    return NULL;
  if (!u || u->arg.kind != POLY_ARG_PARAM || !u->arg.param) return NULL;
  PolyParamArg arg = *u->arg.param;
  arg.slot = slot;
  arg.name = NULL;
  arg.binding = NULL;
  return poly_uop(ctx, POLY_OP_EXTERN, u->dtype, u->src, u->n_src, poly_arg_param(&arg));
}

/* Realization can bind storage directly to the outer CALL. Tensor.export
 * leaves the same argument slots unbound until link. */
static PolyUOp *split_storage(PolyCtx *ctx, PolyUOp *sink, PolyOps slot_op) {
  bool exporting = slot_op == POLY_OP_EXTERN;
  if (!ctx || !sink || sink->op != POLY_OP_SINK) return sink;

  CallifyUOps buffers = {0}, stage_views = {0};
  PolyUOp *call = NULL, **effects = NULL;
  PolyUOp *local[CALLIFY_INLINE_UOPS + 1], **src = local;
  if (!collect_ordered_buffers(ctx, sink, &buffers, &stage_views, exporting) ||
      buffers.n == INT_MAX)
    goto done;
  int n_src = 1 + buffers.n;
  if (buffers.n > CALLIFY_INLINE_UOPS) {
    src = poly_compiler_malloc((size_t)n_src * sizeof(*src));
    if (!src) goto done;
  }
  /* Use the argument slots for temporary parameters. As in v0.15 create_linear,
   * static PARAM views are final replacements. A symbolic SHRINK can refer
   * to another argument in its upper bounds and needs recursive substitution. */
  bool walk = !exporting;
  int locals = 0;
  for (int i = 0; i < buffers.n; i++) {
    PolyUOp *u = buffers.items[i];
    if (!exporting)
      src[1 + i] = poly_uop_param(ctx, i, u);
    else if (u->op == POLY_OP_ALLOC && !poly_buffer_is_allocated(ctx, u)) {
      PolyParamArg a = *u->arg.param;
      if (a.slot >= 0) a.slot = -1 - locals;
      locals++;
      src[1 + i] = poly_uop(ctx, POLY_OP_ALLOC, u->dtype, u->src, u->n_src, poly_arg_param(&a));
    } else {
      if (poly_uop_is_bound_var(u)) {
        const char *name = poly_uop_expr(u);
        if (!name) goto done;
        for (int j = 0; j < i; j++)
          if (poly_uop_is_bound_var(buffers.items[j]) &&
              !strcmp(poly_uop_expr(buffers.items[j]), name))
            goto done;
      }
      src[1 + i] = as_extern(ctx, u, i - locals);
    }
    if (!src[1 + i]) goto done;
    if (src[1 + i]->op != POLY_OP_PARAM && src[1 + i]->op != POLY_OP_RESHAPE) walk = false;
  }
  PolyUOp *function = sink;
  if (buffers.n && poly_uop_substitute_many_ex(
                       ctx, &sink, 1, buffers.items, src + 1, buffers.n, walk, exporting, &function
                   ) != 0)
    goto done;

  if (exporting) {
    src[0] = function;
    int j = 1;
    for (int i = 0; i < buffers.n; i++)
      if (src[i + 1]->op == POLY_OP_EXTERN) src[j++] = buffers.items[i];
    call = poly_uop(ctx, POLY_OP_TUPLE, POLY_VOID, src, j, poly_arg_none());
    goto done;
  }

  /* Tinygrad tensor.py:224-242 records every callified write as
   * AFTER(target, STORE(target, value)).  Raw C/Model effect sinks already
   * own storage, so add only that missing state edge before scheduling. */
  for (int i = 0; i < function->n_src; i++) {
    PolyUOp *effect = function->src[i];
    if (!effect || effect->op != POLY_OP_STORE || effect->n_src < 1) continue;
    if (!effects) {
      size_t size = (size_t)function->n_src * sizeof(*effects);
      effects = poly_compiler_malloc(size);
      if (!effects) goto done;
      memcpy(effects, function->src, size);
    }
    /* Keep an earlier write beneath a view. Stripping its AFTER would
     * make the same STORE a sibling write on the output and effect paths. */
    PolyUOp *target = poly_uop_base(effect->src[0]);
    if (target->op != POLY_OP_AFTER) target = poly_uop_buf_uop(ctx, effect->src[0]);
    if (!target) goto done;
    PolyUOp *after_src[] = {target, effect};
    effects[i] = poly_uop(ctx, POLY_OP_AFTER, target->dtype, after_src, 2, poly_arg_none());
    if (!effects[i]) goto done;
  }
  src[0] = effects ? poly_uop_sink_n(ctx, effects, function->n_src) : function;
  if (!src[0]) goto done;
  /* The substitution uses each shaped STAGE. The CALL arguments carry its
   * flat storage view, in the same traversal order. */
  int next_view = 0;
  for (int i = 0; i < buffers.n; i++) {
    PolyUOp *u = buffers.items[i];
    src[i + 1] = u->op == POLY_OP_STAGE ? stage_views.items[next_view++] : u;
  }

  PolyCallInfo info = {0};
  call = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, src, n_src, poly_arg_call_info(&info));
done:
  if (src != local) free(src);
  free(effects);
  callify_uops_free(&stage_views);
  callify_uops_free(&buffers);
  return call;
}

static PolyUOp *poly_transform_to_call_cached_replacement(
    PolyTransformToCallCtx *tctx,
    PolyUOp *orig
) {
  return poly_map_get(tctx->cached, poly_ptr_hash(orig), orig, poly_ptr_eq);
}

static bool poly_transform_to_call_publish_replacement(
    PolyTransformToCallCtx *tctx,
    PolyUOp *orig,
    PolyUOp *repl
) {
  if (!tctx || !orig || !repl) return false;
  int i = callify_slot(&tctx->public_index, tctx->public_orig, tctx->n_public, orig);
  if (i < 0) return false;
  if (i < tctx->n_public) {
    tctx->public_repl[i] = repl;
    return true;
  }
  if (tctx->n_public >= tctx->public_cap) {
    if (tctx->public_cap > INT_MAX / 2 ||
        (size_t)tctx->public_cap > SIZE_MAX / 2 / sizeof(*tctx->public_orig))
      return false;
    int new_cap = tctx->public_cap ? tctx->public_cap * 2 : CALLIFY_INLINE_UOPS;
    PolyUOp **new_orig = realloc(tctx->public_orig, (size_t)new_cap * sizeof(*new_orig));
    if (!new_orig) return false;
    tctx->public_orig = new_orig;
    PolyUOp **new_repl = realloc(tctx->public_repl, (size_t)new_cap * sizeof(*new_repl));
    if (!new_repl) return false;
    tctx->public_repl = new_repl;
    tctx->public_cap = new_cap;
  }
  tctx->public_orig[tctx->n_public] = orig;
  tctx->public_repl[tctx->n_public] = repl;
  tctx->n_public++;
  return true;
}

static bool poly_transform_to_call_cache_replacement(
    PolyTransformToCallCtx *tctx,
    PolyUOp *orig,
    PolyUOp *repl
) {
  if (!tctx || !orig || !repl) return false;
  if (!tctx->cached) tctx->cached = poly_map_try_new(16);
  if (!poly_map_try_set(tctx->cached, poly_ptr_hash(orig), orig, repl, poly_ptr_eq)) return false;
  return !tctx->publication_phase ||
         !poly_map_get(tctx->original_uops, poly_ptr_hash(orig), orig, poly_ptr_eq) ||
         poly_transform_to_call_publish_replacement(tctx, orig, repl);
}

static bool poly_callify_tag_ids(PolyUOp *u, const int64_t **out_ids, int *out_n) {
  if (out_ids) *out_ids = NULL;
  if (out_n) *out_n = 0;
  if (!u || u->tag != POLY_CALLIFY_TAG_MARKER || u->tag_arg.kind != POLY_ARG_INT_TUPLE ||
      u->tag_arg.int_tuple.n <= 0 || !u->tag_arg.int_tuple.vals)
    return false;
  if (out_ids) *out_ids = u->tag_arg.int_tuple.vals;
  if (out_n) *out_n = u->tag_arg.int_tuple.n;
  return true;
}

static PolyArg poly_callify_tag_arg(int64_t *ids, int n) {
  PolyArg arg = poly_arg_none();
  arg.kind = POLY_ARG_INT_TUPLE;
  arg.int_tuple.vals = ids;
  arg.int_tuple.n = n;
  return arg;
}

static PolyUOp *poly_callify_rebuild_with_tag_ids(
    PolyCtx *ctx,
    PolyUOp *prototype,
    PolyUOp **src,
    int64_t *ids,
    int n_ids
) {
  if (!ctx || !prototype || n_ids < 0 || (n_ids > 0 && !ids)) return NULL;
  return poly_uop_tagged_arg(
      ctx, prototype->op, prototype->dtype, src ? src : prototype->src, prototype->n_src,
      prototype->arg, POLY_CALLIFY_TAG_MARKER, poly_callify_tag_arg(ids, n_ids)
  );
}

static PolyUOp *poly_callify_rebuild_without_tag(PolyCtx *ctx, PolyUOp *u, PolyUOp **src) {
  if (!ctx || !u) return NULL;
  return poly_uop(ctx, u->op, u->dtype, src ? src : u->src, u->n_src, u->arg);
}

static bool poly_callify_publish_tagged_originals(
    PolyTransformToCallCtx *tctx,
    PolyUOp *tagged,
    PolyUOp *replacement
) {
  if (!tctx || !tagged || !replacement) return false;
  const int64_t *ids = NULL;
  int n_ids = 0;
  if (!poly_callify_tag_ids(tagged, &ids, &n_ids)) return true;
  for (int i = 0; i < n_ids; i++) {
    if (ids[i] < 0 || ids[i] >= tctx->tag_orig.n ||
        !poly_transform_to_call_publish_replacement(
            tctx, tctx->tag_orig.items[ids[i]], replacement
        ))
      return false;
  }
  return true;
}

static PolyUOp *poly_callify_merge_tagged_uops(
    PolyCtx *ctx,
    PolyUOp *prototype,
    PolyUOp **src,
    PolyUOp *first,
    PolyUOp *second
) {
  const int64_t *first_ids = NULL, *second_ids = NULL;
  int n_first = 0, n_second = 0;
  if (!poly_callify_tag_ids(first, &first_ids, &n_first) ||
      !poly_callify_tag_ids(second, &second_ids, &n_second))
    return NULL;
  int n_ids = n_first + n_second;
  int64_t stack_ids[16];
  int64_t *ids = stack_ids;
  if (n_ids > (int)(sizeof(stack_ids) / sizeof(stack_ids[0]))) {
    ids = malloc((size_t)n_ids * sizeof(*ids));
    if (!ids) return NULL;
  }
  memcpy(ids, first_ids, (size_t)n_first * sizeof(*ids));
  memcpy(ids + n_first, second_ids, (size_t)n_second * sizeof(*ids));
  PolyUOp *ret = poly_callify_rebuild_with_tag_ids(ctx, prototype, src, ids, n_ids);
  if (ids != stack_ids) free(ids);
  return ret;
}

/* A single live edge from this parent excludes a retained Tensor or
 * another reader which needs its own storage published. */
static bool private_input(PolyCtx *ctx, PolyUOp *u, PolyUOp *parent) {
  return parent && ctx->residency_refs_valid &&
         poly_map_get(ctx->residency_refs, poly_ptr_hash(parent), parent, poly_ptr_eq) &&
         (uintptr_t)poly_map_get(ctx->residency_refs, poly_ptr_hash(u), u, poly_ptr_eq) == 1;
}

static bool callify_needs_tag(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyUOp *u,
    PolyUOp *parent
) {
  if (u->tag || u->tag_arg.kind != POLY_ARG_NONE) return false;
  if (u->op == POLY_OP_COPY && u->n_src) {
    /* Publish a transfer used as a destination to its existing readers
     * even if its own source is another device transfer. */
    if (parent && parent->op == POLY_OP_AFTER && parent->src[0] == u) return true;
    PolyDevice source = poly_uop_device(u->src[0]);
    if (source == POLY_DEVICE_DISK) return true;
    if (source == POLY_DEVICE_HOST) {
      /* v0.15 prepare.py lowers STORE(dst, COPY(src)) directly. A single
       * live edge from that STORE proves no tensor or view needs its own
       * transfer. Retained raw graphs and requested outputs keep their tags. */
      if (!parent || parent->op != POLY_OP_STORE || parent->n_src != 2 || parent->src[1] != u ||
          !private_input(ctx, u, parent))
        return true;
    }
  }
  return (poly_uop_is_contiguous(u) && (u->op != POLY_OP_STAGE || !private_input(ctx, u, parent))
         ) ||
         callify_assignment(u) ||
         poly_map_get(tctx->requested_bases, poly_ptr_hash(u), u, poly_ptr_eq);
}

/* add_tags changes only metadata. Rebuild the parent with its new sources
 * and tag together so a nested write never interns a throwaway parent. */
static PolyUOp *callify_tag(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyUOp *u,
    PolyUOp **src,
    PolyUOp *parent
) {
  PolyUOp *ret;
  /* Tensor.export binds one ALLOC per declaration in the shared postorder.
   * Publish through the same map as stores, so live views follow the binding
   * and failed realization can undo it. */
  if (u->op == POLY_OP_ALLOC && u->arg.param->bind_on_realize &&
      !poly_buffer_is_allocated(ctx, u)) {
    ret = poly_uop(ctx, POLY_OP_BUFFER, u->dtype, src ? src : u->src, u->n_src, u->arg);
    return ret && poly_transform_to_call_publish_replacement(tctx, u, ret) ? ret : NULL;
  }
  if (callify_needs_tag(ctx, tctx, u, parent)) {
    int64_t id = tctx->tag_orig.n;
    if (!callify_uops_push(&tctx->tag_orig, u)) return NULL;
    ret = poly_callify_rebuild_with_tag_ids(ctx, u, src, &id, 1);
  } else {
    ret = src ? poly_rebuild_with_sources(ctx, u, src) : u;
  }
  if (!ret) return NULL;

  /* Untagged AFTERs publish immediately. Tagged writes publish only if
   * they survive the early rewrite and reach finalize_after. */
  if (ret->op == POLY_OP_AFTER && !poly_uop_is_bound_var(ret)) {
    PolyUOp *base = ret->n_src >= 1 ? ret->src[0] : NULL;
    while (base && base->op == POLY_OP_AFTER && base->n_src >= 1)
      base = base->src[0];
    if (!base) return NULL;
    if (poly_callify_tag_ids(ret, NULL, NULL)) {
      if (!poly_transform_to_call_cache_replacement(tctx, ret, base)) return NULL;
    } else if (!poly_transform_to_call_publish_replacement(tctx, u, base)) {
      return NULL;
    }
  }

  return ret;
}

/* Collect only effects reachable in the rewritten SINK. The shared postorder
 * already visits arguments before callers and skips CALL/FUNCTION bodies.
 * Keep whole AFTERs, deduplicating identities that coincide after untagging
 * (tinygrad tensor.py:178-207). */
static PolyUOp *callify_finalize(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyUOp *u,
    PolyUOp **src
) {
  bool after = u->op == POLY_OP_AFTER && !poly_uop_is_bound_var(u);
  PolyUOp *ret;
  if (after && poly_callify_tag_ids(u, NULL, NULL)) {
    ret = poly_callify_rebuild_without_tag(ctx, u, src);
    PolyUOp *replacement = ret ? poly_transform_to_call_after_result_buffer(ctx, ret) : NULL;
    if (!replacement || !poly_callify_publish_tagged_originals(tctx, u, replacement)) return NULL;
  } else {
    ret = src ? poly_rebuild_with_sources(ctx, u, src) : u;
    if (!after || !ret) return ret;
  }
  return poly_transform_to_call_append_store(tctx, ret) ? ret : NULL;
}

/* Tinygrad 2026-08-22/a9069c177a9d tensor.py:_make_buffer_view. Build the
 * canonical SHRINK/BITCAST storage argument and attach Buffer.view metadata
 * to that exact UOp. */
static PolyUOp *make_buffer_view(PolyCtx *ctx, PolyUOp *value) {
  if (!ctx || !value) return NULL;
  PolyUOp *view_key = poly_uop_buffer(ctx, value);
  if (!view_key || poly_uop_has_buffer_identity(view_key)) return NULL;
  PolyBuffer *view_storage = poly_buffer_get(ctx, view_key);
  PolyUOp *base = value;
  while (base && base->n_src > 0 && !poly_uop_has_buffer_identity(base) &&
         (poly_opset_has(POLY_GROUP_MOVEMENT, base->op) || base->op == POLY_OP_BITCAST))
    base = base->src[0];
  base = (PolyUOp *)poly_uop_get_buffer_identity(base);
  PolyBuffer *base_storage = base ? poly_buffer_get(ctx, base) : NULL;
  if (!base || !view_storage || !base_storage) return NULL;

  PolyShape base_shape = poly_uop_max_shape_cached(ctx, base);
  size_t base_itemsize = poly_dtype_itemsize(base->dtype);
  if (base_shape.ndim != 1 || base_itemsize == 0 || view_storage->offset % base_itemsize != 0 ||
      view_storage->nbytes % base_itemsize != 0)
    return NULL;
  uint64_t begin = view_storage->offset / base_itemsize;
  uint64_t length = view_storage->nbytes / base_itemsize;
  if (begin > INT64_MAX || length > INT64_MAX - begin) return NULL;
  int64_t bounds[1][2] = {{(int64_t)begin, (int64_t)(begin + length)}};
  PolyUOp *view = poly_uop_shrink(ctx, base, bounds, 1);
  if (view && !poly_dtype_eq(view->dtype, value->dtype))
    view = poly_uop1(ctx, POLY_OP_BITCAST, value->dtype, view, poly_arg_none());
  return view && poly_uop_buffer(ctx, view) == view ? view : NULL;
}

static PolyUOp *poly_transform_to_call_materialize_view_copy(
    PolyCtx *ctx,
    PolyUOp *copy,
    PolyTransformToCallCtx *tctx
) {
  if (!ctx || !copy || !tctx || copy->op != POLY_OP_COPY || copy->n_src < 1) return NULL;

  PolyUOp *view = make_buffer_view(ctx, copy->src[0]);
  PolyUOp *copy_value =
      view ? poly_transform_to_call_rebuild_view(ctx, view, copy->src[0], NULL) : NULL;
  if (!copy_value) return NULL;
  PolyUOp **copy_src = malloc((size_t)copy->n_src * sizeof(*copy_src));
  if (!copy_src) return NULL;
  memcpy(copy_src, copy->src, (size_t)copy->n_src * sizeof(*copy_src));
  copy_src[0] = copy_value;
  PolyUOp *copy_body = poly_callify_tag_ids(copy, NULL, NULL)
                           ? poly_callify_rebuild_without_tag(ctx, copy, copy_src)
                           : poly_rebuild_with_sources(ctx, copy, copy_src);
  free(copy_src);
  if (!copy_body) return NULL;

  /* Current contiguous_mops_to_view only rewrites the COPY source when the
   * COPY is not a tagged requested/creation value (tinygrad/tensor.py:69-88,
   * 145-173). The enclosing tagged value owns materialization. */
  if (!poly_callify_tag_ids(copy, NULL, NULL)) return copy_body;

  PolyShape shape = poly_uop_max_shape_cached(ctx, copy);
  PolyUOp *buf = poly_transform_to_call_empty_buffer_like(ctx, tctx, copy->dtype, shape, copy);
  if (!buf) {
    fprintf(stderr, "poly_realize: output buffer creation failed\n");
    tctx->failed = true;
    return NULL;
  }

  PolyUOp *replacement = poly_transform_to_call_rebuild_view(ctx, buf, copy, NULL);
  PolyUOp *store = replacement ? poly_uop_store_val(ctx, replacement, copy_body) : NULL;
  PolyUOp *after_src[2] = {replacement, store};
  PolyUOp *after = replacement && store ? poly_uop_with_metadata_from(
                                              ctx, copy, POLY_OP_AFTER, replacement->dtype,
                                              after_src, 2, poly_arg_none()
                                          )
                                        : NULL;
  /* Current callify keeps COPY in AFTER(buffer, STORE(buffer, COPY));
   * create_linear_with_vars later extracts the COPY CALL
   * (tinygrad/tensor.py:54-62,178-240; schedule/rangeify.py:565-590). */
  if (!replacement || !store || !after ||
      !poly_transform_to_call_cache_replacement(tctx, copy, replacement)) {
    tctx->failed = true;
    return NULL;
  }
  return after;
}

/* Pinned UOp.shrink_to for callify's precompiled FUNCTION boundary
 * (tinygrad/callify.py:117-142).  Read the exact symbolic dimensions from
 * `like`; max-shape allocation and the caller-visible symbolic view are
 * separate, just as UOp.empty(...).shrink_to(shape) is in tinygrad. */
static PolyUOp *poly_callify_shrink_to_like(PolyCtx *ctx, PolyUOp *value, PolyUOp *like) {
  if (!ctx || !value || !like) return NULL;
  int ndim = poly_uop_ndim(ctx, like);
  if (ndim < 0 || ndim > POLY_MAX_DIMS || poly_uop_ndim(ctx, value) != ndim) return NULL;
  PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    starts[i] = poly_uop_const_int(ctx, 0);
    sizes[i] = poly_uop_shape_dim(ctx, like, i);
    if (!starts[i] || !sizes[i]) return NULL;
  }
  return poly_uop_shrink_symbolic(ctx, value, starts, sizes, ndim);
}

/* Only the TUPLE body and the ordered, exact output PARAM views determine
 * the rewritten SINK. Remember one target signature per body for this pass.
 * Buffers, input bindings, call metadata and AFTER edges remain per invocation. */
typedef struct {
  PolyUOp *sink;
  PolyUOp *targets[];
} PrecompiledSink;

static PolyUOp *precompiled_output_sink(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyUOp *body,
    PolyUOp **targets
) {
  int n_outputs = body->n_src;
  if (!tctx->precompiled_sinks) tctx->precompiled_sinks = poly_map_try_new(16);
  if (!tctx->precompiled_sinks) return NULL;
  uint32_t hash = poly_ptr_hash(body);
  PrecompiledSink *cached = poly_map_get(tctx->precompiled_sinks, hash, body, poly_ptr_eq);
  size_t bytes = (size_t)n_outputs * sizeof(*targets);
  if (cached && memcmp(cached->targets, targets, bytes) == 0) return cached->sink;

  PolyUOp **items = malloc(4 * bytes);
  if (!items) return NULL;
  PolyUOp **from = items + n_outputs, **to = from + n_outputs, **rewritten = to + n_outputs;
  bool ok = true;
  int n_sub = 0;
  for (int i = 0; ok && i < n_outputs; i++) {
    PolyUOp *source = body->src[i];
    int n_deps = 0;
    for (PolyUOp *cur = source; cur && cur->op == POLY_OP_AFTER && cur->n_src >= 1;
         cur = cur->src[0]) {
      /* AFTER needs one value source in addition to the flattened effects.
       * Respect the existing C arity ceiling before summing or allocating. */
      if (cur->n_src - 1 > UINT16_MAX - 1 - n_deps) {
        ok = false;
        break;
      }
      n_deps += cur->n_src - 1;
    }
    if (!ok) break;
    PolyUOp **deps = n_deps > 0 ? malloc((size_t)n_deps * sizeof(*deps)) : NULL;
    if (n_deps > 0 && !deps) {
      ok = false;
      break;
    }
    int dep_i = 0;
    while (source && source->op == POLY_OP_AFTER && source->n_src >= 1) {
      for (int j = 1; j < source->n_src; j++)
        deps[dep_i++] = source->src[j];
      source = source->src[0];
    }
    PolyUOp *placed = NULL;
    if (source && poly_uop_is_contiguous(source) && source->n_src == 1) {
      PolyUOp *store = poly_uop_store_val(ctx, targets[i], source->src[0]);
      PolyUOp *after_src[2] = {targets[i], store};
      placed = store
                   ? poly_uop(ctx, POLY_OP_AFTER, targets[i]->dtype, after_src, 2, poly_arg_none())
                   : NULL;
    } else if (source && (source->op == POLY_OP_BUFFER || source->op == POLY_OP_UNSHARD) && poly_uop_has_buffer_identity(source)) {
      placed = targets[i];
    }

    bool already_subbed = false;
    if (placed)
      for (int j = 0; j < n_sub; j++)
        if (from[j] == source) already_subbed = true;
    if (placed && !already_subbed) {
      from[n_sub] = source;
      to[n_sub] = placed;
      n_sub++;
      if (n_deps == 0) {
        items[i] = source;
      } else {
        PolyUOp **after_src = malloc((size_t)(1 + n_deps) * sizeof(*after_src));
        if (!after_src) {
          free(deps);
          ok = false;
          break;
        }
        after_src[0] = source;
        memcpy(after_src + 1, deps, (size_t)n_deps * sizeof(*deps));
        items[i] =
            poly_uop(ctx, POLY_OP_AFTER, source->dtype, after_src, 1 + n_deps, poly_arg_none());
        free(after_src);
      }
    } else {
      /* Pinned s.after(*after_deps) is the STORE value: sibling effects on
       * AFTER(target, STORE, ...) do not establish that dependency. */
      PolyUOp *value = source;
      if (n_deps > 0) {
        PolyUOp **value_src = malloc((size_t)(1 + n_deps) * sizeof(*value_src));
        if (!value_src) {
          free(deps);
          ok = false;
          break;
        }
        value_src[0] = source;
        memcpy(value_src + 1, deps, (size_t)n_deps * sizeof(*deps));
        value = poly_uop(ctx, POLY_OP_AFTER, source->dtype, value_src, 1 + n_deps, poly_arg_none());
        free(value_src);
      }
      PolyUOp *store = value ? poly_uop_store_val(ctx, targets[i], value) : NULL;
      items[i] =
          store
              ? poly_uop2(ctx, POLY_OP_AFTER, targets[i]->dtype, targets[i], store, poly_arg_none())
              : NULL;
    }
    free(deps);
    ok = items[i] != NULL;
  }

  if (ok && n_sub > 0 &&
      poly_uop_substitute_many(ctx, items, n_outputs, from, to, n_sub, rewritten) != 0)
    ok = false;
  if (ok && n_sub == 0) memcpy(rewritten, items, (size_t)n_outputs * sizeof(*rewritten));

  PolyUOp *sink = ok ? poly_uop_sink_n(ctx, rewritten, n_outputs) : NULL;
  free(items);
  if (!sink) return NULL;
  if (!cached) {
    cached = malloc(sizeof(*cached) + bytes);
    if (!cached || !poly_map_try_set(tctx->precompiled_sinks, hash, body, cached, poly_ptr_eq)) {
      free(cached);
      return NULL;
    }
  }
  cached->sink = sink;
  memcpy(cached->targets, targets, bytes);
  return sink;
}

/* Pinned Tensor.transform_precompiled_call (tinygrad/tensor.py:109-141):
 * allocate explicit outputs, redirect the
 * TUPLE body into output PARAMs, turn FUNCTION into opaque CALL, and expose
 * each result as AFTER(output, CALL). */
static PolyUOp *poly_transform_precompiled_call(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyUOp *function
) {
  if (!ctx || !tctx || !function || function->op != POLY_OP_FUNCTION || function->n_src < 1 ||
      function->arg.kind != POLY_ARG_CALL_INFO || !function->arg.call_info ||
      !function->arg.call_info->precompile)
    return NULL;
  PolyUOp *body = function->src[0];
  if (!body || body->op != POLY_OP_TUPLE || body->n_src <= 0) return NULL;

  int n_inputs = function->n_src - 1;
  int n_outputs = body->n_src;
  /* CALL sources followed by three temporary output lists. Source counts
   * are bounded by the uint16_t arity of FUNCTION and TUPLE. */
  int n_call = 1 + n_inputs + n_outputs;
  if (n_call > UINT16_MAX) return NULL;
  PolyUOp **call_src = malloc((size_t)(n_call + 3 * n_outputs) * sizeof(*call_src));
  if (!call_src) return NULL;
  PolyUOp **inputs = call_src + 1, **outputs = inputs + n_inputs;
  PolyUOp **resolved = call_src + n_call, **targets = resolved + n_outputs;
  PolyUOp **tuple_src = targets + n_outputs;

  bool ok = true;
  for (int i = 0; ok && i < n_inputs; i++) {
    PolyUOp *input = function->src[i + 1];
    inputs[i] = input && input->op != POLY_OP_AFTER ? poly_uop_contiguous(ctx, input) : input;
    ok = inputs[i] != NULL;
  }
  for (int i = 0; ok && i < n_outputs; i++) {
    resolved[i] = poly_uop1(ctx, POLY_OP_GETTUPLE, body->src[i]->dtype, function, poly_arg_int(i));
    PolyShape shape =
        resolved[i] ? poly_uop_max_shape_cached(ctx, resolved[i]) : (PolyShape){.ndim = -1};
    PolyUOp *allocated = resolved[i] ? poly_transform_to_call_empty_buffer_like(
                                           ctx, tctx, resolved[i]->dtype, shape, resolved[i]
                                       )
                                     : NULL;
    outputs[i] = allocated ? poly_callify_shrink_to_like(ctx, allocated, resolved[i]) : NULL;
    PolyUOp *param = outputs[i] ? poly_uop_param(ctx, n_inputs + i, outputs[i]) : NULL;
    targets[i] = param ? poly_callify_shrink_to_like(ctx, param, body->src[i]) : NULL;
    ok = resolved[i] && outputs[i] && targets[i];
  }

  call_src[0] = ok ? precompiled_output_sink(ctx, tctx, body, targets) : NULL;
  PolyUOp *call =
      call_src[0] ? poly_uop(ctx, POLY_OP_CALL, function->dtype, call_src, n_call, function->arg)
                  : NULL;
  ok = call != NULL;
  for (int i = 0; ok && i < n_outputs; i++) {
    PolyUOp *after_src[2] = {outputs[i], call};
    PolyUOp *after = poly_uop(ctx, POLY_OP_AFTER, outputs[i]->dtype, after_src, 2, poly_arg_none());
    tuple_src[i] = after ? poly_callify_shrink_to_like(ctx, after, resolved[i]) : NULL;
    ok = tuple_src[i] != NULL;
  }
  PolyUOp *ret =
      ok ? poly_uop(ctx, POLY_OP_TUPLE, POLY_VOID, tuple_src, n_outputs, poly_arg_none()) : NULL;

  free(call_src);
  return ret;
}

/* A nested function is first visible when its caller's PARAMs are bound.
 * Its output buffers are local schedule templates, never public replacements. */
PolyUOp *poly_tensor_lower_precompiled(PolyCtx *ctx, PolyUOp *function) {
  PolyTransformToCallCtx scope = {0};
  PolyUOp *out = poly_transform_precompiled_call(ctx, &scope, function);
  poly_transform_to_call_ctx_free(&scope);
  return out;
}

static PolyUOp *poly_transform_to_call_materialize_contiguous(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyTransformToCallCtx *tctx,
    PolyUOp **out_replacement
) {
  if (out_replacement) *out_replacement = NULL;
  if (!ctx || !u || !tctx || !poly_uop_is_contiguous(u) || u->n_src != 1 || !out_replacement)
    return NULL;

  PolyShape shape = poly_uop_max_shape_cached(ctx, u);
  if (shape.ndim < 0) return NULL;
  if (poly_shape_numel(shape) == 0) {
    PolyUOp *replacement = poly_transform_to_call_cached_replacement(tctx, u);
    if (!replacement) {
      replacement = u->src[0];
      if (!poly_transform_to_call_cache_replacement(tctx, u, replacement)) {
        tctx->failed = true;
        return NULL;
      }
    }
    *out_replacement = replacement;
    return u->src[0];
  }

  PolyUOp *cached = poly_transform_to_call_cached_replacement(tctx, u);
  if (cached) {
    const PolyUOp *identity = poly_uop_get_buffer_identity(cached);
    PolyUOp *store = identity ? poly_uop_store_val(ctx, cached, u->src[0]) : NULL;
    PolyUOp *after_src[2] = {cached, store};
    PolyUOp *after = (identity && store)
                         ? poly_uop_with_metadata_from(
                               ctx, u, POLY_OP_AFTER, cached->dtype, after_src, 2, poly_arg_none()
                           )
                         : NULL;
    if (!after) {
      tctx->failed = true;
      return NULL;
    }
    *out_replacement = cached;
    return after;
  }

  PolyUOp *buf = poly_transform_to_call_empty_buffer_like(ctx, tctx, u->dtype, shape, u);
  PolyUOp *replacement = poly_transform_to_call_rebuild_view(ctx, buf, u, NULL);
  PolyUOp *store = replacement ? poly_uop_store_val(ctx, replacement, u->src[0]) : NULL;
  PolyUOp *after_src[2] = {replacement, store};
  PolyUOp *after = (replacement && store) ? poly_uop_with_metadata_from(
                                                ctx, u, POLY_OP_AFTER, replacement->dtype,
                                                after_src, 2, poly_arg_none()
                                            )
                                          : NULL;
  if (!buf || !replacement || !store || !after ||
      !poly_transform_to_call_cache_replacement(tctx, u, replacement)) {
    tctx->failed = true;
    return NULL;
  }
  *out_replacement = replacement;
  return after;
}

static PolyUOp *contiguous_mops_to_view(PolyCtx *ctx, PolyUOp *c) {
  if (!ctx || !c || c->n_src < 1) return NULL;
  PolyUOp *src = c->src[0];
  bool store = c->op == POLY_OP_STORE && c->n_src >= 2 && src->op == POLY_OP_BITCAST;
  bool contig = poly_uop_is_contiguous(c) && c->n_src == 1 &&
                (poly_opset_has(POLY_GROUP_MOVEMENT, src->op) || src->op == POLY_OP_BITCAST);
  if (!store && !contig) return NULL;

  PolyShape shape = poly_uop_max_shape_cached(ctx, c);
  /* Pinned contiguous_mops_to_view accepts only static movement graphs whose
   * flattened index is one contiguous range (callify.py:59-89).  Polygrad's
   * existing proof returns that same base/range for realized storage. */
  if (shape.ndim < 0 || !poly_transform_to_call_is_static_max_shape(ctx, c, shape)) return NULL;

  PolyUOp *view = make_buffer_view(ctx, src);
  PolyUOp *shaped = view ? poly_transform_to_call_rebuild_view(ctx, view, src, NULL) : NULL;
  if (!shaped || !poly_uop_buffer(ctx, shaped)) return NULL;
  if (!store) return shaped;
  /* tensor.pm_early_transform_tensor_graph also applies this rule to a
   * BITCAST STORE destination. Register the typed offset view before call
   * argument replacement; scalar index lowering must not reconstruct it.
   * COPY uses the same view proof in materialize_view_copy. */
  PolyUOp **store_src = malloc((size_t)c->n_src * sizeof(*store_src));
  if (!store_src) return NULL;
  memcpy(store_src, c->src, (size_t)c->n_src * sizeof(*store_src));
  store_src[0] = shaped;
  PolyUOp *ret = poly_rebuild_with_sources(ctx, c, store_src);
  free(store_src);
  return ret;
}

/* PG-DIV-079, tinygrad pm_disk_copy. Try a contiguous storage view first
 * so slicing a mapped file can still transfer just the requested range.
 * A DISK temporary would allocate against the input filename and could
 * extend it before a kernel fails. Only the receiving device can compute. */
static PolyUOp *unsupported_disk_compute(PolyCtx *ctx) {
  poly_error_set(
      ctx, "TRANSFER_UNSUPPORTED", "buffer.copy",
      "DISK cannot execute this operation. Copy the source to a compute device first."
  );
  return NULL;
}

static PolyUOp *copy_disk_view(PolyCtx *ctx, PolyUOp *copy, PolyDevice target) {
  PolyUOp *view = copy->src[0];
  while (poly_uop_is_contiguous(view) && view->n_src == 1)
    view = view->src[0];
  if (poly_uop_has_buffer_identity(view) || view->op == POLY_OP_AFTER || view->op == POLY_OP_COPY)
    return copy;

  if (!poly_device_can_execute(target) || !poly_transform_to_call_after_result_view_op(view))
    return unsupported_disk_compute(ctx);

  /* Replace only the data operand. PAD and SHRINK have two additional
   * shape operands. A BITCAST can change item size, so copy its input dtype.
   * The original COPY tag must not publish the untransformed storage. */
  if (copy->n_src != 1 || !view->n_src) return NULL;
  PolyUOp *base = poly_uop1(ctx, POLY_OP_COPY, view->src[0]->dtype, view->src[0], copy->arg);
  return poly_uop_replace_src0(ctx, view, base);
}

typedef enum { CALLIFY_TAG, CALLIFY_EARLY, CALLIFY_FINALIZE } CallifyPass;
typedef enum { COMPLETE, REVISIT, MATERIALIZE } CallifyAction;

/* Rewrite one node after its inputs. Generated subgraphs run through the
 * same pass and memo before the original node is considered complete. */
static PolyUOp *callify_early(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyUOp *u,
    PolyUOp *ret,
    CallifyAction *action
) {
  /* Select before materialization: otherwise callify allocates a destination
   * and the provider allocates another, leaving a STORE that only copies.
   * Carry the original tag onto the shaped AFTER so ordinary finalize_after
   * publishes the provider's fresh storage. Explicit assignment destinations
   * still go through their existing STORE/hazard rules. */
  /* CONTIGUOUS already requires storage, including a shared probability
   * table introduced by AV selection. Leave interior products fusible. */
  if (!tctx->effect_sink && ctx->kernel_policy != 0 &&
      (ret->op == POLY_OP_REDUCE || poly_uop_is_contiguous(ret) ||
       (ret->op == POLY_OP_MUL && poly_callify_tag_ids(ret, NULL, NULL)))) {
    PolyUOp *selected = poly_kernel_select_node(ctx, ret);
    if (!selected) return NULL;
    if (selected != ret) {
      PolyUOp *after = poly_uop_base(selected);
      PolyUOp *shaped;
      if (after && after->op == POLY_OP_AFTER && after->n_src == 2) {
        PolyUOp *value = NULL;
        if (poly_uop_substitute_many(ctx, &selected, 1, &after, &after->src[0], 1, &value) != 0)
          return NULL;
        PolyUOp *src[] = {value, after->src[1]};
        shaped = value ? poly_uop_with_metadata_from(
                             ctx, ret, POLY_OP_AFTER, selected->dtype, src, 2, poly_arg_none()
                         )
                       : NULL;
      } else {
        /* Some providers insert a materialization boundary rather than CALL. */
        shaped = poly_uop_with_metadata_from(
            ctx, ret, selected->op, selected->dtype, selected->src, selected->n_src, selected->arg
        );
      }
      *action = REVISIT;
      return shaped;
    }
  }

  /* Pinned pm_early_transform_tensor_graph transforms precompiled FUNCTIONs
   * before resolving their enclosing GETTUPLE(TUPLE(...)) selectors
   * (tinygrad/callify.py:146-151).  CALL bodies stay opaque to this outer
   * traversal; they are scheduled independently downstream. */
  if (ret->op == POLY_OP_FUNCTION && ret->arg.kind == POLY_ARG_CALL_INFO && ret->arg.call_info &&
      ret->arg.call_info->precompile) {
    PolyUOp *precompiled = poly_transform_precompiled_call(ctx, tctx, ret);
    if (!precompiled) {
      tctx->failed = true;
      return NULL;
    }
    return precompiled;
  }
  if (ret->op == POLY_OP_GETTUPLE && ret->n_src == 1 && ret->src[0] &&
      ret->src[0]->op == POLY_OP_TUPLE && ret->arg.kind == POLY_ARG_INT && ret->arg.i >= 0 &&
      ret->arg.i < ret->src[0]->n_src) {
    PolyUOp *selected = ret->src[0]->src[ret->arg.i];
    return selected;
  }

  if (tctx->effect_sink) {
    return ret;
  }

  /* A named DISK file is not a workspace for evaluating its source. Use
   * the same contiguous range proof as COPY, including the byte offset. */
  if (ret->op == POLY_OP_STORE && ret->n_src == 2 &&
      poly_uop_device(ret->src[0]) == POLY_DEVICE_DISK) {
    PolyUOp *rhs = ret->src[1];
    if (!poly_uop_has_buffer_identity(rhs) && rhs->op != POLY_OP_AFTER && rhs->op != POLY_OP_COPY) {
      PolyUOp *view = make_buffer_view(ctx, rhs);
      if (view)
        return poly_uop_store_val(
            ctx, ret->src[0], poly_transform_to_call_rebuild_view(ctx, view, rhs, NULL)
        );
      if (poly_uop_device(rhs) == POLY_DEVICE_DISK) return unsupported_disk_compute(ctx);
    }
  }

  /* Private stages belong to the exported program. Stages introduced by
   * lowering supply a CALL argument and must become actual storage. */
  if (ret->op == POLY_OP_STAGE && !poly_callify_tag_ids(ret, NULL, NULL) &&
      poly_map_get(tctx->original_uops, poly_ptr_hash(u), u, poly_ptr_eq))
    return ret;

  PolyUOp *movement_view = contiguous_mops_to_view(ctx, ret);
  if (movement_view) return movement_view;

  /* Tinygrad 2026-08-22/a9069c177a9d callify keeps a contiguous movement view
   * as the COPY argument and attaches Buffer.view storage outside IR. */
  if (ret->op == POLY_OP_COPY) {
    PolyUOp *view_rewrite = poly_transform_to_call_materialize_view_copy(ctx, ret, tctx);
    if (view_rewrite) {
      return view_rewrite;
    }
    if (tctx->failed) return NULL;
  }

  /* Pinned callify tags COPYs from creation devices and rewrites the COPY
   * itself to AFTER(buffer, STORE(buffer, COPY)) before rewriting its parent.
   * Match callify.py:19-25 by reading COPY.src[0].device through movement
   * nodes. Requiring buffer identity here misses
   * COPY(RESHAPE(SHRINK(BUFFER@DISK)), arg=device), leaking placement into ordinary
   * scalar codegen. HOST/DISK are Polygrad's creation-device counterparts to
   * tinygrad's PYTHON/NPY/DISK/TINYFS set. */
  if (ret->op == POLY_OP_COPY && ret->n_src >= 1) {
    PolyDevice source_device = poly_uop_device(ret->src[0]);
    PolyDevice copy_device = poly_uop_device(ret);
    if (source_device == POLY_DEVICE_DISK) {
      PolyUOp *moved = copy_disk_view(ctx, ret, copy_device);
      if (moved != ret) {
        /* Re-enter through the shared memo so nested movements reuse the
         * same transfer and a newly exposed file slice can become a view. */
        *action = REVISIT;
        return moved;
      }
    }
    bool from_creation =
        source_device == POLY_DEVICE_DISK ||
        (source_device == POLY_DEVICE_HOST && poly_callify_tag_ids(ret, NULL, NULL));
    if (from_creation && copy_device != POLY_DEVICE_AUTO && copy_device != POLY_DEVICE_HOST &&
        copy_device != POLY_DEVICE_DISK) {
      PolyUOp *untagged_ret = poly_callify_tag_ids(ret, NULL, NULL)
                                  ? poly_callify_rebuild_without_tag(ctx, ret, NULL)
                                  : ret;
      PolyUOp *contiguous_src[1] = {untagged_ret};
      PolyUOp *contiguous = untagged_ret ? poly_uop_with_metadata_from(
                                               ctx, ret, POLY_OP_CONTIGUOUS, ret->dtype,
                                               contiguous_src, 1, poly_arg_none()
                                           )
                                         : NULL;
      PolyUOp *replacement = NULL;
      PolyUOp *executable =
          contiguous
              ? poly_transform_to_call_materialize_contiguous(ctx, contiguous, tctx, &replacement)
              : NULL;
      if (!executable || !replacement ||
          !poly_transform_to_call_cache_replacement(tctx, u, replacement)) {
        tctx->failed = true;
        return NULL;
      }
      return executable;
    }
  }

  /* Pinned callify.replace_store_after_with_contig turns
   * AFTER(non-storage, STORE(non-storage, value)) into a materialized
   * CONTIGUOUS(value). finalize_after then maps the original AFTER directly
   * to that final buffer. This is required for placement targets such as a
   * creation-device COPY: leaving AFTER -> COPY in the live-Tensor map keeps
   * the old imported bytes current after the assignment has executed. */
  PolyUOp *assign_store = callify_assignment(ret);
  if (assign_store && assign_store->n_src == 2 &&
      !poly_transform_to_call_after_result_buffer(ctx, ret)) {
    /* PG-DIV-023: a realized RHS still needs independent destination storage
     * and publication of the assignment's tag. Eliding this materialization
     * loses the tag in the pin and leaves the unrealized target unreadable.
     * Pinned tensor.py carries the assignment AFTER's provenance tuple
     * onto this synthetic CONTIGUOUS. Distinct originals may share the exact
     * STORE value; preserving the tag keeps their rewrite occurrences
     * distinct until finalize consumes the surviving provenance. */
    PolyUOp *contiguous_src[1] = {assign_store->src[1]};
    PolyUOp *contiguous = poly_uop_with_metadata_from(
        ctx, ret, POLY_OP_CONTIGUOUS, assign_store->src[1]->dtype, contiguous_src, 1,
        poly_arg_none()
    );
    PolyUOp *replacement = NULL;
    PolyUOp *executable =
        contiguous
            ? poly_transform_to_call_materialize_contiguous(ctx, contiguous, tctx, &replacement)
            : NULL;
    if (!executable || !replacement ||
        !poly_transform_to_call_cache_replacement(tctx, u, replacement)) {
      tctx->failed = true;
      return NULL;
    }

    return executable;
  }

  /* Pinned callify.finalize_after maps each tagged AFTER to the final storage
   * left after its complete version chain is stripped. Keep the executable
   * effects in ret, while exposing that same final value to live tensors. */
  if (ret->op == POLY_OP_AFTER && !poly_uop_is_bound_var(ret)) {
    PolyUOp *result = poly_transform_to_call_after_result_buffer(ctx, ret);
    if (result && !poly_transform_to_call_cache_replacement(tctx, u, result)) {
      tctx->failed = true;
      return NULL;
    }
  }

  /* Pinned add_tags tags every requested base during the one shared
   * bottom-up rewrite. Its early transform then inserts CONTIGUOUS and lowers
   * it to AFTER(buffer, STORE(buffer, value)) before rebuilding any descendant
   * (tensor.py:add_tags,pm_early_transform_tensor_graph). Use the same pass-local
   * AllocCtx.bases representation; the resulting executable UOps are identical. */
  bool tagged_value = poly_callify_tag_ids(ret, NULL, NULL);
  if (tagged_value && !poly_uop_is_contiguous(ret) && ret->op != POLY_OP_AFTER &&
      ret->op != POLY_OP_STORE && !poly_uop_has_buffer_identity(ret)) {
    PolyUOp *untagged_ret = poly_callify_tag_ids(ret, NULL, NULL)
                                ? poly_callify_rebuild_without_tag(ctx, ret, NULL)
                                : ret;
    PolyUOp *contiguous_src[1] = {untagged_ret};
    PolyUOp *contiguous = untagged_ret ? poly_uop_with_metadata_from(
                                             ctx, ret, POLY_OP_CONTIGUOUS, ret->dtype,
                                             contiguous_src, 1, poly_arg_none()
                                         )
                                       : NULL;
    /* Pinned replace_contig_with_store_after leaves DISK/TINYFS CONTIGUOUS
     * unmaterialized (callify.py:44-53). The underlying allocator exposes a
     * zero-copy Buffer.view, so allocating and scalar-bitcasting into a fresh
     * buffer would be both slower and wrong for unequal item sizes. */
    if (contiguous && poly_uop_device(contiguous) == POLY_DEVICE_DISK) {
      return contiguous;
    }
    /* Run the generated CONTIGUOUS through the same early rules. In
     * particular, marker removal can expose an existing AFTER: its tag must
     * merge there instead of allocating a second output buffer. */
    *action = MATERIALIZE;
    return contiguous;
  }

  /* add_tags in pinned tinygrad is bottom-up: every inner CONTIGUOUS must be
   * replaced before an enclosing CONTIGUOUS store captures its source. A
   * preorder replacement leaves those inner buffers allocated but unwritten,
   * so the enclosing kernel can observe an invalid input residency. */
  if (poly_uop_is_contiguous(ret) && ret->n_src == 1) {
    /* replace_contig_with_store_after cannot allocate virtual values. */
    bool is_virtual;
    if (!callify_check_virtual(ctx, ret, &is_virtual)) return NULL;
    if (is_virtual) return ret;
    /* Same pinned DISK/TINYFS exception for an explicit CONTIGUOUS already in
     * the graph. Strip callify's pass-local tag, but keep the operation and do
     * not publish a realized replacement. */
    if (poly_uop_device(ret) == POLY_DEVICE_DISK) {
      PolyUOp *unmaterialized = poly_callify_tag_ids(ret, NULL, NULL)
                                    ? poly_callify_rebuild_without_tag(ctx, ret, NULL)
                                    : ret;
      if (!unmaterialized) {
        tctx->failed = true;
        return NULL;
      }
      return unmaterialized;
    }
    /* Pinned pm_early_transform_tensor_graph removes an extra CONTIGUOUS on
     * AFTER when the AFTER target already has buffer identity. Preserve the
     * AFTER in the executable graph so its producer remains a dependency, but
     * map the original CONTIGUOUS to the producer's final storage for live
     * tensors. This is what keeps custom producer -> CONTIGUOUS -> COPY at two
     * calls instead of inserting an unnecessary materialization kernel. */
    PolyUOp *after = ret->src[0];
    if (after && after->op == POLY_OP_AFTER && after->n_src >= 1 &&
        poly_uop_has_buffer_identity(after->src[0])) {
      PolyUOp *merged_after = NULL;
      if (poly_callify_tag_ids(after, NULL, NULL) && poly_callify_tag_ids(ret, NULL, NULL))
        merged_after = poly_callify_merge_tagged_uops(ctx, after, NULL, after, ret);
      else if (poly_callify_tag_ids(ret, NULL, NULL))
        merged_after = poly_uop_with_metadata_from(
            ctx, ret, POLY_OP_AFTER, after->dtype, after->src, after->n_src, after->arg
        );
      if (merged_after) after = merged_after;
      PolyUOp *result = poly_transform_to_call_after_result_buffer(ctx, after);
      if (!result || !poly_transform_to_call_cache_replacement(tctx, u, result)) {
        tctx->failed = true;
        return NULL;
      }
      return after;
    }

    PolyUOp *replacement = NULL;
    PolyUOp *executable = NULL;
    if (poly_uop_has_buffer_identity(ret->src[0])) {
      replacement = ret->src[0];
      executable = replacement;
    } else {
      executable = poly_transform_to_call_materialize_contiguous(ctx, ret, tctx, &replacement);
    }
    if (executable && replacement) {
      if (!poly_transform_to_call_cache_replacement(tctx, u, replacement)) {
        tctx->failed = true;
        return NULL;
      }
      return executable;
    }
    if (tctx->failed) return NULL;
  }

  /* Final pm_early_transform_tensor_graph rule (tensor.py:174): these are
   * autograd markers, not executable storage or computation boundaries. */
  if (ret->n_src == 1 && (ret->op == POLY_OP_DETACH || ret->op == POLY_OP_CONTIGUOUS_BACKWARD))
    ret = ret->src[0];
  return ret;
}

/* Shape literals have no device, storage bindings or effects. */
static bool literal_shape(const PolyUOp *u) {
  return (u->op == POLY_OP_CONST && !u->n_src) ||
         (poly_dtype_is_weak(u->dtype) && poly_uop_literal_stack(u));
}

/* One postorder walk for the three transform_to_call passes. Store only
 * suspended parents and completed siblings. Even a generated CONTIGUOUS or
 * DISK view is a continuation, never a recursive traversal on the C stack. */
static PolyUOp *callify_rewrite(
    PolyCtx *ctx,
    PolyTransformToCallCtx *tctx,
    PolyUOp *u,
    PolyMap *memo,
    CallifyPass pass
) {
  typedef struct {
    PolyUOp *node;
    unsigned next;
    bool changed;
    CallifyAction action;
  } Frame;
  Frame local[32], *stack = local;
  size_t depth = 0, cap = sizeof(local) / sizeof(*local);
  CallifyUOps args = {0};
  PolyUOp *ret = NULL;
  for (;;) {
    if (!u) goto fail;
    ret = literal_shape(u) ? u : poly_map_get(memo, poly_ptr_hash(u), u, poly_ptr_eq);
    /* Do not stop at AFTER. Its STORE can share inputs with another root. */
    if (!ret && pass == CALLIFY_EARLY &&
        (!u->n_src || poly_uop_has_buffer_identity(u) || u->op == POLY_OP_PROGRAM ||
         u->op == POLY_OP_LINEAR || u->op == POLY_OP_SOURCE || u->op == POLY_OP_BINARY)) {
      if (!poly_map_try_set(memo, poly_ptr_hash(u), u, u, poly_ptr_eq)) goto fail;
      ret = u;
    }
    if (!ret) {
      if (depth == cap) {
        if (cap > SIZE_MAX / 2 / sizeof(*stack)) goto fail;
        cap *= 2;
        Frame *grown = poly_compiler_realloc(stack == local ? NULL : stack, cap * sizeof(*stack));
        if (!grown) goto fail;
        if (stack == local) memcpy(grown, local, sizeof(local));
        stack = grown;
      }
      Frame *f = &stack[depth++];
      *f = (Frame){.node = u};
      if (u->n_src && (u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION)) {
        /* Only the arguments are in the outer graph. */
        if (!callify_uops_push(&args, u->src[0])) goto fail;
        f->next = 1;
      }
    }
    while (depth) {
      Frame *f = &stack[depth - 1];
      PolyUOp *node = f->node;
      if (f->action != COMPLETE) {
        /* A view can erase CONTIGUOUS without a new storage identity. */
        if (f->action == MATERIALIZE) {
          PolyUOp *storage = poly_transform_to_call_cached_replacement(tctx, u);
          if (storage && !poly_transform_to_call_cache_replacement(tctx, node, storage)) goto fail;
        }
      } else {
        if (ret) {
          if (ret != u) {
            f->changed = true;
            /* A generated parent may reuse an already materialized child. */
            if (pass == CALLIFY_EARLY &&
                !poly_map_try_set(memo, poly_ptr_hash(ret), ret, ret, poly_ptr_eq))
              goto fail;
          }
          if (!callify_uops_push(&args, ret)) goto fail;
        }
        if (f->next < node->n_src) {
          u = node->src[f->next++];
          break;
        }
        args.n -= node->n_src;
        PolyUOp **src = f->changed ? args.items + args.n : NULL;
        if (pass == CALLIFY_TAG)
          ret = callify_tag(ctx, tctx, node, src, depth > 1 ? stack[depth - 2].node : NULL);
        else if (pass == CALLIFY_FINALIZE)
          ret = callify_finalize(ctx, tctx, node, src);
        else {
          ret = src ? poly_rebuild_with_sources(ctx, node, src) : node;
          if (!ret) goto fail;
          ret = callify_early(ctx, tctx, node, ret, &f->action);
        }
        if (!ret) goto fail;
        if (f->action != COMPLETE) {
          u = ret;
          break;
        }
      }
      if (!poly_map_try_set(memo, poly_ptr_hash(node), node, ret, poly_ptr_eq)) goto fail;
      u = node;
      depth--;
    }
    if (!depth) break;
  }
  goto done;
fail:
  ret = NULL;
done:
  callify_uops_free(&args);
  if (stack != local) free(stack);
  return ret;
}

/* Partial C analogue of tinygrad's transform_to_call(UOp.sink(...)).
 * Current scope:
 * - batch requested unrealized values into a SINK before CALL parameterization
 * - preserve already-realized values and ASSIGN targets in out_uops
 * - return the complete physical original-to-result map to the caller */
static PolyUOp *callify_sink(
    PolyCtx *ctx,
    PolyUOp **uops,
    int n,
    PolyUOp **out_uops,
    PolyUOp ***out_map_orig,
    PolyUOp ***out_map_repl,
    int *out_map_n
) {
  if (out_map_orig) *out_map_orig = NULL;
  if (out_map_repl) *out_map_repl = NULL;
  if (out_map_n) *out_map_n = 0;
  if (!ctx || !uops || !out_uops || n < 0) return NULL;
  if ((out_map_orig || out_map_repl || out_map_n) && (!out_map_orig || !out_map_repl || !out_map_n))
    return NULL;
  if (n == 0) return NULL;
  for (int i = 0; i < n; i++)
    out_uops[i] = NULL;

  PolyTransformToCallCtx tctx = {
      .requested_bases = poly_map_try_new((size_t)n * 2 + 16),
      .original_uops = poly_map_try_new((size_t)n * 2 + 32),
  };
  if (!tctx.requested_bases || !tctx.original_uops)
    return poly_transform_to_call_fail(&tctx, out_uops, n);
  for (int i = 0; i < n; i++) {
    PolyUOp *base = poly_uop_base(uops[i]);
    bool is_virtual;
    if (!callify_check_virtual(ctx, base, &is_virtual))
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    if (is_virtual || base->op == POLY_OP_AFTER || poly_uop_has_buffer_identity(base)) continue;
    if (!poly_map_try_set(tctx.requested_bases, poly_ptr_hash(base), base, base, poly_ptr_eq))
      return poly_transform_to_call_fail(&tctx, out_uops, n);
  }

  /* Pinned transform_to_call rewrites one shared big_sink before
   * pm_finalize_call collects any assignment. Do the same here so a creation
   * COPY shared by state and consumer roots is materialized once throughout
   * the batched graph; collecting an original direct AFTER first would freeze
   * one stale COPY consumer before a later root sees the rewrite. */
  PolyUOp *big_sink = poly_uop_sink_n(ctx, uops, n);
  if (!big_sink) return poly_transform_to_call_fail(&tctx, out_uops, n);
  big_sink = callify_rewrite(ctx, &tctx, big_sink, tctx.original_uops, CALLIFY_TAG);
  if (!big_sink) return poly_transform_to_call_fail(&tctx, out_uops, n);
  /* The requested bases are dead after tagging. Reuse their table for
   * each remaining pass, keeping original_uops for publication. */
  PolyMap *memo = tctx.requested_bases;
  tctx.requested_bases = NULL;
  poly_map_clear(memo);
  tctx.requested_sink = big_sink;
  big_sink = callify_rewrite(ctx, &tctx, big_sink, memo, CALLIFY_EARLY);
  if (!big_sink || big_sink->op != POLY_OP_SINK || big_sink->n_src != n) {
    poly_map_destroy(memo);
    return poly_transform_to_call_fail(&tctx, out_uops, n);
  }
  poly_map_clear(memo);
  big_sink = callify_rewrite(ctx, &tctx, big_sink, memo, CALLIFY_FINALIZE);
  if (!big_sink || big_sink->op != POLY_OP_SINK || big_sink->n_src != n) {
    poly_map_destroy(memo);
    return poly_transform_to_call_fail(&tctx, out_uops, n);
  }

  poly_map_destroy(memo);
  tctx.publication_phase = true;

  for (int i = 0; i < n; i++) {
    PolyUOp *u = big_sink->src[i];
    if (!u) {
      out_uops[i] = NULL;
      continue;
    }
    bool is_virtual;
    if (!callify_check_virtual(ctx, u, &is_virtual))
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    if (is_virtual) {
      out_uops[i] = u;
      continue;
    }
    if (poly_uop_has_buffer_identity(u)) {
      out_uops[i] = u;
      continue;
    }

    /* Pinned callify leaves a requested DISK/TINYFS CONTIGUOUS with no
     * assignment and returns an empty CALL (callify.py:44-53,204-222). Keep
     * the caller's original typed view root; its runtime Buffer.view is
     * resolved lazily by poly_uop_buffer. */
    PolyUOp *disk_contiguous = u;
    while (disk_contiguous && disk_contiguous->n_src >= 1 &&
           poly_opset_has(POLY_GROUP_MOVEMENT, disk_contiguous->op))
      disk_contiguous = disk_contiguous->src[0];
    if (disk_contiguous && poly_uop_is_contiguous(disk_contiguous) && disk_contiguous->n_src == 1 &&
        poly_uop_device(disk_contiguous) == POLY_DEVICE_DISK) {
      out_uops[i] = uops[i];
      continue;
    }

    /* tinygrad tensor.transform_to_call does not tag a requested movement
     * chain whose base already has buffer identity. Tensor.realize is
     * therefore a zero-CALL operation for pure views; a later contiguous/data
     * request performs any required materialization. Keep the placed view as
     * the physical root without changing its logical provenance. */
    PolyUOp *pure_view_base = u;
    while (pure_view_base && pure_view_base->n_src >= 1 &&
           (poly_opset_has(POLY_GROUP_MOVEMENT, pure_view_base->op) ||
            pure_view_base->op == POLY_OP_BITCAST))
      pure_view_base = pure_view_base->src[0];
    if (pure_view_base != u && poly_uop_has_buffer_identity(pure_view_base)) {
      /* View canonicalization is internal to early rewriting. With no
       * producer to finalize, Tinygrad publishes no map and preserves the
       * original Tensor view, even if nested SHRINK/RESHAPE collapsed. */
      PolyUOp *original_base = uops[i];
      while (original_base && original_base->n_src >= 1 &&
             (poly_opset_has(POLY_GROUP_MOVEMENT, original_base->op) ||
              original_base->op == POLY_OP_BITCAST))
        original_base = original_base->src[0];
      out_uops[i] = original_base == pure_view_base ? uops[i] : u;
      continue;
    }

    /* Finalization already recorded the assignment and all its dependencies.
     * Only the caller-visible view needs the stripped storage identity. */
    PolyUOp *after_result = poly_transform_to_call_after_result_buffer(ctx, u);
    if (after_result) {
      out_uops[i] = after_result;
      continue;
    }

    CallifyUOps target_views = {0};
    PolyUOp *target_root = poly_transform_to_call_root(u, &target_views);
    if (!target_root) {
      callify_uops_free(&target_views);
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    }

    PolyUOp *outer_contiguous = poly_uop_is_contiguous(target_root) ? target_root : NULL;
    if (outer_contiguous) {
      PolyUOp *cached = poly_transform_to_call_cached_replacement(&tctx, outer_contiguous);
      const PolyUOp *cached_identity = poly_uop_get_buffer_identity(cached);
      if (cached_identity) {
        /* Another target already materialized this exact CONTIGUOUS. Rebuild
         * only this target's outer movement views from the shared realized
         * identity, making batched callification independent of target order. */
        out_uops[i] = poly_transform_to_call_rebuild_view(
            ctx, (PolyUOp *)cached_identity, outer_contiguous, &target_views
        );
        callify_uops_free(&target_views);
        if (!out_uops[i]) return poly_transform_to_call_fail(&tctx, out_uops, n);
        continue;
      }
    }
    callify_uops_free(&target_views);

    /* Pinned callify.py:222-241 keeps nested AFTER values in ctx.assigns;
     * rangeify.py:497-514 later rewrites them to buffers while retaining the
     * exact producer version as the CALL dependency. Keep the same graph here:
     * stripping now would make COPY consumers read storage before its creator. */

    PolyShape output_shape = poly_uop_max_shape_cached(ctx, u);
    int64_t output_numel = (output_shape.ndim >= 0) ? poly_shape_numel(output_shape) : -1;
    if (output_numel == 0) {
      /* tinygrad callify removes size-zero CONTIGUOUS work and retargets the
       * Tensor to an unallocated BUFFER. Keep the distinct placed identity and
       * any producer effects collected above, but do not invent a residency:
       * there is no CALL whose execution could allocate or write one. */
      PolyUOp *buf =
          poly_transform_to_call_empty_buffer_like(ctx, &tctx, u->dtype, output_shape, u);
      if (!buf) return poly_transform_to_call_fail(&tctx, out_uops, n);
      PolyUOp *result = (output_shape.ndim == 1 && output_shape.dims[0] == 0)
                            ? buf
                            : poly_uop_reshape(ctx, buf, output_shape.dims, output_shape.ndim);
      if (!result) return poly_transform_to_call_fail(&tctx, out_uops, n);
      out_uops[i] = result;
      if (outer_contiguous &&
          !poly_transform_to_call_cache_replacement(&tctx, outer_contiguous, result)) {
        return poly_transform_to_call_fail(&tctx, out_uops, n);
      }
      continue;
    }

    CallifyUOps views = {0};
    PolyUOp *materialized = poly_transform_to_call_root(u, &views);
    if (!materialized) {
      callify_uops_free(&views);
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    }
    PolyShape root_shape = poly_uop_max_shape_cached(ctx, materialized);
    if (poly_uop_is_contiguous(materialized) && materialized->n_src >= 1 &&
        !poly_uop_has_buffer_identity(materialized->src[0])) {
      /* tinygrad engine/allocations.py pm_early_transform_tensor_graph:
       * CONTIGUOUS(src) -> buffer.after(buffer.store(src)).
       * Mirror that boundary here so top-level scalar/materialization paths
       * store the source compute directly into the final buffer instead of
       * scheduling an extra copy kernel for CONTIGUOUS itself. */
      materialized = materialized->src[0];
    }
    PolyUOp *buf =
        poly_transform_to_call_empty_buffer_like(ctx, &tctx, u->dtype, root_shape, materialized);
    if (!buf) {
      fprintf(stderr, "poly_realize: output buffer creation failed\n");
      callify_uops_free(&views);
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    }

    /* Pinned callify tags every requested base, adds CONTIGUOUS, then lowers
     * it to AFTER(buffer, STORE(buffer, source)). The caller-visible physical
     * result remains the stripped buffer below. */
    PolyUOp *output_store = poly_uop_store_val(ctx, buf, materialized);
    PolyUOp *after_src[2] = {buf, output_store};
    PolyUOp *output_effect =
        output_store ? poly_uop(ctx, POLY_OP_AFTER, buf->dtype, after_src, 2, poly_arg_none())
                     : NULL;
    if (!output_effect || !poly_transform_to_call_append_store(&tctx, output_effect)) {
      callify_uops_free(&views);
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    }
    out_uops[i] = poly_transform_to_call_rebuild_view(ctx, buf, materialized, &views);
    if (!out_uops[i] ||
        (outer_contiguous &&
         !poly_transform_to_call_cache_replacement(&tctx, outer_contiguous, out_uops[i]))) {
      callify_uops_free(&views);
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    }
    callify_uops_free(&views);
  }

  /* Pinned add_tags tags each requested base and finalize_after returns a
   * buffer_map entry for it. Preserve the same complete physical map even when
   * the requested root is an ordinary ADD/MUL rather than an explicitly cached
   * CONTIGUOUS/AFTER. Without this entry a live dependent recomputes the just-
   * realized value from its inputs instead of consuming the final BUFFER. */
  for (int i = 0; i < n; i++) {
    if (uops[i] && out_uops[i] && uops[i] != out_uops[i] &&
        !poly_transform_to_call_cache_replacement(&tctx, uops[i], out_uops[i])) {
      return poly_transform_to_call_fail(&tctx, out_uops, n);
    }
  }

  /* Current tinygrad Tensor.transform_to_call returns one outer CALL over all
   * immutable effects (tensor.py:224-242). Kernel splitting, dependency
   * ordering, held-buffer selection, and memory planning belong exclusively
   * to create_linear_with_vars; callify must not construct LINEAR itself. */
  int n_effects = tctx.stores.n;
  PolyUOp **effects = tctx.stores.items;
  if (poly_debug_at_least(7)) {
    fprintf(stderr, "[polygrad:transform_to_call] stores=%d effects=", tctx.stores.n);
    for (int i = 0; i < n_effects; i++)
      fprintf(
          stderr, "%s%s%s", i ? "," : "", poly_op_name(effects[i]->op),
          effects[i]->op == POLY_OP_CALL && effects[i]->n_src ? poly_op_name(effects[i]->src[0]->op)
                                                              : ""
      );
    fputc('\n', stderr);
  }
  PolyUOp *sink_body = poly_uop_sink_n(ctx, effects, n_effects);
  /* Only the two public arrays are needed while constructing the CALL.
   * In particular, drop all per-node maps before PARAM substitution. */
  callify_free_workspace(&tctx);
  if (!sink_body)
    for (int i = 0; i < n; i++)
      out_uops[i] = NULL;
  if (sink_body && out_map_orig) {
    *out_map_orig = tctx.public_orig;
    *out_map_repl = tctx.public_repl;
    *out_map_n = tctx.n_public;
  } else {
    free(tctx.public_orig);
    free(tctx.public_repl);
  }
  return sink_body;
}

PolyUOp *poly_transform_to_call_with_map(
    PolyCtx *ctx,
    PolyUOp **uops,
    int n,
    PolyUOp **out_uops,
    PolyUOp ***out_map_orig,
    PolyUOp ***out_map_repl,
    int *out_map_n
) {
  PolyUOp *body = callify_sink(ctx, uops, n, out_uops, out_map_orig, out_map_repl, out_map_n);
  if (!body) return NULL;
  PolyUOp *call = split_storage(ctx, body, POLY_OP_PARAM);
  if (!call) {
    for (int i = 0; i < n; i++)
      out_uops[i] = NULL;
    if (out_map_orig) {
      free(*out_map_orig);
      free(*out_map_repl);
      *out_map_orig = *out_map_repl = NULL;
      *out_map_n = 0;
    }
  }
  return call;
}

static bool poly_roots_explicit_devices_supported(PolyCtx *ctx, PolyUOp **roots, int n) {
  if (!ctx || !roots || n < 0) return false;
  for (int i = 0; i < n; i++)
    if (!poly_uop_explicit_devices_supported(ctx, roots[i])) return false;
  return true;
}

PolyUOp *poly_linear_effect_sink(
    PolyCtx *ctx,
    PolyUOp *sink,
    PolyVarBinding **var_bindings_out,
    int *n_var_bindings_out
) {
  if (!ctx || !sink || sink->op != POLY_OP_SINK) {
    fprintf(stderr, "poly_realize: expected effect SINK\n");
    return NULL;
  }
  if (!poly_uop_explicit_devices_supported(ctx, sink)) {
    fprintf(stderr, "poly_realize: unsupported explicit device identity\n");
    return NULL;
  }
  if (poly_tensor_root_has_unplaced_buffer(ctx, sink)) {
    fprintf(stderr, "poly_realize: physical effect root contains device-free BUFFER\n");
    return NULL;
  }

  /* Imported/Model graphs already own their output/effect storage, so they
   * skip tensor output allocation. They do not skip tinygrad's input-buffer
   * normalization: rangeify must see a shaped-PARAM function body, with exact
   * BUFFER/SHRINK/BITCAST storage occurrences as outer CALL arguments. */
  bool timing = poly_debug_at_least(2);
  double t0 = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(stderr, "[polygrad:linear_effect] begin sink=%p n_src=%d\n", (void *)sink, sink->n_src);
    fflush(stderr);
  }
  /* A placed Model already owns its outputs. Lower its precompiled value
   * calls before wrapping the SINK, retaining the original STORE targets.
   * Reuse the same bottom-up pass as Tensor.realize for shared selectors. */
  if (sink->has_precompiled_function) {
    PolyTransformToCallCtx tctx = {.requested_sink = sink, .effect_sink = true};
    PolyMap *memo = poly_map_try_new(256);
    if (!memo) return NULL;
    sink = callify_rewrite(ctx, &tctx, sink, memo, CALLIFY_EARLY);
    poly_map_destroy(memo);
    poly_transform_to_call_ctx_free(&tctx);
    if (!sink || tctx.failed) return NULL;
  }
  PolyUOp *outer_call = split_storage(ctx, sink, POLY_OP_PARAM);
  PolyUOp *linear =
      outer_call
          ? poly_create_linear_with_vars(ctx, outer_call, var_bindings_out, n_var_bindings_out)
          : NULL;
  if (!linear) fprintf(stderr, "poly_realize: scheduling failed\n");
  if (timing) {
    double t1 = poly_now_ms();
    fprintf(
        stderr, "[polygrad:linear_effect] done schedule=%.3fms calls=%d vars=%d\n", t1 - t0,
        linear ? linear->n_src : -1, linear ? *n_var_bindings_out : -1
    );
    fflush(stderr);
  }
  return linear;
}

/* Raw physical-UOp analogue of Tensor.linear_with_vars. Default Tensor
 * execution requires a complete eagerly constructed physical root; explicit
 * logical-to-physical compilation stays outside both scheduling entrypoints. */
static bool exportable_dtype(PolyCtx *ctx, PolyUOp *u) {
  if (!u) return false;
  if (!poly_dtype_is_weak(u->dtype)) return true;
  PolyUOp *device;
  if (!poly_uop_try_device(ctx, u, &device)) return false;
  if (!device) return true;
  if (ctx->error_scope)
    poly_error_set(
        ctx, "WEAK_DTYPE", "tensor.export",
        "cannot realize a weak dtype; cast to a concrete dtype first"
    );
  return false;
}

PolyUOp *poly_transform_to_call(PolyCtx *ctx, PolyUOp **uops, int n, PolyUOp **out_uops) {
  if (!ctx || !uops || !out_uops || n <= 0) return NULL;
  for (int i = 0; i < n; i++)
    out_uops[i] = NULL;
  if (!poly_roots_explicit_devices_supported(ctx, uops, n)) {
    fprintf(stderr, "poly_realize: unsupported explicit device identity\n");
    return NULL;
  }
  /* A deferred gradient and an immediately scheduled tensor must both
   * have a concrete storage dtype and a fully placed physical graph. */
  for (int i = 0; i < n; i++) {
    if (!exportable_dtype(ctx, uops[i])) return NULL;
    if (poly_tensor_root_has_unplaced_buffer(ctx, uops[i])) {
      fprintf(stderr, "poly_realize: physical root %d contains device-free BUFFER\n", i);
      return NULL;
    }
  }
  return poly_transform_to_call_with_map(ctx, uops, n, out_uops, NULL, NULL, NULL);
}

PolyUOp *poly_linear_with_vars(
    PolyCtx *ctx,
    PolyUOp **uops,
    int n,
    PolyUOp **out_uops,
    PolyVarBinding **var_bindings_out,
    int *n_var_bindings_out
) {
  if (!var_bindings_out || !n_var_bindings_out) return NULL;
  PolyUOp *big_call = poly_transform_to_call(ctx, uops, n, out_uops);
  if (!big_call) return NULL;
  PolyUOp *linear =
      poly_create_linear_with_vars(ctx, big_call, var_bindings_out, n_var_bindings_out);
  if (!linear)
    for (int i = 0; i < n; i++)
      out_uops[i] = NULL;
  return linear;
}

static PolyDevice poly_realize_tensor_requested_device(PolyCtx *ctx, PolyTensor *tensor) {
  PolyDevice device = tensor ? tensor->device : POLY_DEVICE_AUTO;
  if (device == POLY_DEVICE_AUTO) device = poly_ctx_get_preferred_device(ctx);
  if (device == POLY_DEVICE_AUTO) device = poly_device_default();
  return device;
}

int poly_realize_sink(PolyCtx *ctx, PolyUOp *sink) {
  bool timing = poly_debug_at_least(2);
  double t0 = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(stderr, "[polygrad:realize_sink] begin sink=%p\n", (void *)sink);
    fflush(stderr);
  }
  PolyVarBinding *var_bindings = NULL;
  int n_var_bindings = 0;
  PolyUOp *linear = poly_linear_effect_sink(ctx, sink, &var_bindings, &n_var_bindings);
  double t_sched = timing ? poly_now_ms() : 0.0;
  if (!linear) return -1;
  if (timing) {
    fprintf(stderr, "[polygrad:realize_sink] run begin calls=%d\n", linear->n_src);
    fflush(stderr);
  }
  int ret = poly_run_linear(ctx, linear, var_bindings, n_var_bindings, NULL, 0, true, false, false);
  double t_run = timing ? poly_now_ms() : 0.0;
  free(var_bindings);
  if (timing) {
    fprintf(
        stderr, "[polygrad:realize_sink] schedule=%.3fms run=%.3fms total=%.3fms ret=%d\n",
        t_sched - t0, t_run - t_sched, t_run - t0, ret
    );
  }
  return ret;
}

/* Current Tinygrad Tensor realization always runs the returned LINEAR;
 * create_linear_with_vars already replaced captured work with LINEAR(). */
static int poly_realize_linear(
    PolyCtx *ctx,
    PolyUOp *linear,
    PolyVarBinding *var_bindings,
    int n_var_bindings
) {
  if (!ctx || !linear || linear->op != POLY_OP_LINEAR) return -1;
  return poly_run_linear(ctx, linear, var_bindings, n_var_bindings, NULL, 0, true, false, false);
}

#ifdef POLY_TESTING
static _Thread_local int placement_query_count;
int poly_test_placement_query_count(bool reset) {
  int count = placement_query_count;
  if (reset) placement_query_count = 0;
  return count;
}
#endif

static bool placement_pending(PolyUOp *u, void *unused) {
  return !u->placement_admission;
}

bool poly_tensor_root_has_unplaced_buffer(PolyCtx *ctx, PolyUOp *root) {
  if (!ctx || !root) return true;
  if (root->placement_admission) return root->placement_admission == 2;
#ifdef POLY_TESTING
  placement_query_count++;
#endif
  PolyScratchMark scratch = poly_ctx_scratch_mark(ctx);
  int n = 0;
  /* A batch can share most of its dependency graph. Prove each immutable
   * subtree once. CALL/FUNCTION bodies are opaque, including on cache hits. */
  PolyUOp **topo = poly_toposort_ex_user_scratch(ctx, root, &n, placement_pending, NULL, false);
  for (int i = 0; topo && i < n; i++) {
    PolyUOp *u = topo[i];
    bool unplaced =
        poly_uop_is_buffer(u) && !poly_uop_is_variable(u) && poly_uop_device(u) == POLY_DEVICE_AUTO;
    bool precompiled = u->op == POLY_OP_FUNCTION && u->arg.kind == POLY_ARG_CALL_INFO &&
                       u->arg.call_info && u->arg.call_info->precompile;
    int first = u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION;
    for (int j = first; j < u->n_src; j++) {
      unplaced |= u->src[j]->placement_admission == 2;
      precompiled |= u->src[j]->has_precompiled_function;
    }
    u->has_precompiled_function = precompiled;
    u->placement_admission = unplaced ? 2 : 1;
  }
  poly_ctx_scratch_rewind(ctx, scratch);
  return root->placement_admission != 1;
}

int poly_realize_uops(PolyCtx *ctx, PolyUOp **uops, int n, PolyUOp **out_uops) {
  if (!ctx || !uops || !out_uops || n < 0) return -1;
  if (n == 0) return 0;
  PolyVarBinding *var_bindings = NULL;
  int n_var_bindings = 0;
  PolyUOp *linear = poly_linear_with_vars(ctx, uops, n, out_uops, &var_bindings, &n_var_bindings);
  int ret = linear ? poly_realize_linear(ctx, linear, var_bindings, n_var_bindings) : -1;
  free(var_bindings);
  return ret;
}

typedef struct {
  PolyUOp *buffer;
  uint64_t origin;
} ResultKey;

static bool same_result(const void *a, const void *b) {
  const ResultKey *x = a, *y = b;
  return x->buffer == y->buffer && x->origin == y->origin;
}

/* The complete rewrite includes intermediates, even when only their consumer
 * was requested. Keep one producer and order a copy after its write for each
 * equal result. The existing snapshots own every changed root until commit. */
static PolyUOp *separate_results(
    PolyCtx *ctx,
    PolyUOp *sink,
    PolyTensorRealizeSnapshot *snap,
    int n
) {
  if (n < 2) return sink;
  PolyMap *seen = NULL, *copies = NULL;
  ResultKey *keys = NULL;
  CallifyUOps effects = {0};
  PolyUOp *result = NULL;
  for (int i = 0; i < n; i++) {
    PolyUOp *old = snap[i].physical, *base = poly_tensor_view_base(old);
    if (!base || base->op == POLY_OP_AFTER || base->op == POLY_OP_COPY ||
        poly_uop_has_buffer_identity(base))
      continue;
    PolyTensor *t = snap[i].tensor;
    PolyUOp *u = t->uop_physical, *buf = poly_tensor_view_base(u);
    /* A pending dense stage follows its input when only the input ran. */
    if (t->view_origin && poly_uop_is_contiguous(buf) && buf->n_src == 1)
      buf = poly_tensor_view_base(buf->src[0]);
    if (!buf || buf->op != POLY_OP_BUFFER) continue;
    if (!seen && !(seen = poly_map_try_new((size_t)n * 2))) goto done;
    uint32_t h = poly_ptr_hash(buf);
    PolyTensor *first = poly_map_get(seen, h, buf, poly_ptr_eq);
    if (!first) {
      if (!poly_map_try_set(seen, h, buf, t, poly_ptr_eq)) goto done;
      continue;
    }
    PolyUOp *dst = NULL;
    if (t->view_origin) {
      if (first->view_origin == t->view_origin) continue;
      /* Only a result with views can need the same copy again. */
      if (!copies && (!(copies = poly_map_try_new(8)) || !(keys = malloc(n * sizeof(*keys)))))
        goto done;
      keys[i] = (ResultKey){buf, t->view_origin};
      h ^= (uint32_t)t->view_origin;
      dst = poly_map_get(copies, h, &keys[i], same_result);
    }
    if (!dst) {
      /* A precompiled body writes through CALL. A contiguous subrange of
       * existing storage has no producer and must remain a view. */
      PolyUOp *producer = NULL;
      for (int j = 0; j < sink->n_src; j++) {
        PolyUOp *e = sink->src[j];
        if (e->op == POLY_OP_AFTER && e->n_src == 2 &&
            (e->src[1]->op == POLY_OP_STORE || e->src[1]->op == POLY_OP_CALL) &&
            poly_tensor_view_base(e->src[0]) == buf)
          producer = e->src[1];
      }
      if (!producer) continue;
      if (!effects.n)
        for (int j = 0; j < sink->n_src; j++)
          if (!callify_uops_push(&effects, sink->src[j])) goto done;
      dst = poly_transform_to_call_empty_buffer_like(
          ctx, NULL, buf->dtype, poly_uop_max_shape_cached(ctx, buf), buf
      );
      PolyUOp *src = poly_uop_after(ctx, buf, producer);
      PolyUOp *store = dst && src ? poly_uop_store_val(ctx, dst, src) : NULL;
      if (!store || !callify_uops_push(&effects, store) ||
          (t->view_origin && !poly_map_try_set(copies, h, &keys[i], dst, same_result)))
        goto done;
    }
    /* The unchecked substitution helper returns the old alias on failure. */
    PolyUOp *view = dst;
    if (u != buf && poly_uop_substitute_many_walk(ctx, &u, 1, &buf, &dst, 1, &view)) goto done;
    if (poly_tensor_set_physical(ctx, t, view, t->role, t->device)) goto done;
  }
  result = effects.n ? poly_uop_sink_n(ctx, effects.items, effects.n) : sink;
done:
  callify_uops_free(&effects);
  poly_map_destroy(seen);
  poly_map_destroy(copies);
  free(keys);
  return result;
}

static int poly_realize_tensors_impl(
    PolyCtx *ctx,
    PolyTensor **inputs,
    int n,
    PolyTensor **outputs,
    PolyUOp **exported
) {
  if (!ctx || !inputs || (!outputs && !exported) || n < 0) return -1;
  if (n == 0) return 0;
  PolyTensor **pending_tensors = calloc((size_t)n, sizeof(PolyTensor *));
  PolyUOp **pending_roots = calloc((size_t)n, sizeof(PolyUOp *));
  PolyUOp **pending_out = calloc((size_t)n, sizeof(PolyUOp *));
  PolyUOp **map_orig = NULL;
  PolyUOp **map_repl = NULL;
  int map_n = 0;
  PolyTensorRealizeSnapshot *snapshots = NULL;
  int n_snapshots = 0;
  PolyUOp *linear = NULL;
  PolyVarBinding *var_bindings = NULL;
  int n_var_bindings = 0;
  int rc = -1;
  int n_pending = 0;
  bool execution_succeeded = false;
  if (!pending_tensors || !pending_roots || !pending_out) goto cleanup;

  for (int i = 0; i < n; i++) {
    if (!inputs[i]) goto cleanup;
    if (inputs[i]->owner_ctx != ctx) {
      fprintf(stderr, "poly_realize_tensors: tensor %d belongs to another Runtime\n", i);
      goto cleanup;
    }
    if (exported && !exportable_dtype(ctx, inputs[i]->uop_physical)) goto cleanup;
    if (!inputs[i]->uop_physical ||
        poly_tensor_root_has_unplaced_buffer(ctx, inputs[i]->uop_physical)) {
      fprintf(stderr, "poly_realize_tensors: tensor %d has no complete physical root\n", i);
      goto cleanup;
    }
  }

  for (int i = 0; i < n; i++) {
    PolyUOp *physical = inputs[i]->uop_physical;
    bool is_virtual;
    if (!callify_check_virtual(ctx, physical, &is_virtual)) goto cleanup;
    if (is_virtual) continue;
    /* Pinned callify.py:60-95 keeps only a provable contiguous movement view
     * over already-valid storage as a zero-CALL Buffer.view. Do not use the
     * recursive UOp.buffer accessor as the proof: it also walks through
     * AFTER, whose STORE effects must first run through callify. */
    if (poly_uop_is_contiguous(physical) && physical->n_src == 1) {
      PolyUOp *view_identity = NULL;
      PolyShape view_shape = {.ndim = -1};
      int64_t view_numel = -1;
      size_t view_byte_offset = 0;
      if (poly_uop_contiguous_view_info(
              ctx, physical->src[0], &view_identity, &view_shape, &view_numel, &view_byte_offset
          ) &&
          poly_uop_buffer(ctx, physical))
        continue;
    }
    const PolyUOp *identity = poly_uop_get_buffer_identity(physical);
    if (identity &&
        (identity->op != POLY_OP_ALLOC || poly_buffer_is_allocated(ctx, (PolyUOp *)identity))) {
      /* tinygrad uop/ops.py:825-829 passes BUFFER/SLICE/PARAM identities
       * through without callify. Reconcile only an existing valid Polygrad
       * residency: creating a valid row for an absent mapped BUFFER would
       * falsely execute capture-time state. */
      PolyBuffer *storage = poly_buffer_get(ctx, (PolyUOp *)identity);
      if (poly_buffer_failed(storage)) {
        fprintf(
            stderr,
            "poly_realize_tensors: storage may contain partial writes from a failed execution\n"
        );
        goto cleanup;
      }
      PolyDevice requested = poly_realize_tensor_requested_device(ctx, inputs[i]);
      if (storage && (storage->valid || (storage->src && storage->src->valid)) &&
          poly_buffer_ensure_device_current(ctx, (PolyUOp *)identity, requested) != 0)
        goto cleanup;
      if (poly_tensor_set_physical(ctx, inputs[i], physical, inputs[i]->role, inputs[i]->device) !=
          0)
        goto cleanup;
      continue;
    }
    pending_tensors[n_pending] = inputs[i];
    pending_roots[n_pending++] = physical;
  }

  if (n_pending == 0) {
    if (exported &&
        !(*exported = split_storage(ctx, poly_uop_sink_n(ctx, NULL, 0), POLY_OP_EXTERN)))
      goto cleanup;
    rc = 0;
    goto cleanup;
  }

  /* Pinned Tensor.linear_with_vars publishes transform_to_call's complete map
   * to live current Tensor.uop roots before create_linear_with_vars
   * (tensor.py:195-206). Polygrad's current parity surface is uop_physical. */
  PolyUOp *body =
      callify_sink(ctx, pending_roots, n_pending, pending_out, &map_orig, &map_repl, &map_n);
  if (!body) goto cleanup;
  if (map_n > 0 && poly_tensor_apply_realize_map_tracked(
                       ctx, map_orig, map_repl, map_n, POLY_DEVICE_AUTO, &snapshots, &n_snapshots
                   ) != 0)
    goto cleanup;

  for (int pending = 0; pending < n_pending; pending++) {
    PolyUOp *out = pending_out[pending];
    PolyUOp *current = poly_tensor_uop(pending_tensors[pending]);
    if (!out) goto cleanup;
    /* A pure movement root can pass through callify unchanged, so it has no
     * becomes-map row. tinygrad already stores that physical root in
     * Tensor.uop; publish the exact requested physical counterpart here. A
     * changed output must still have reached the wrapper through the complete
     * becomes-map above, preserving the live-dependent correctness check. */
    if (current != out && out != pending_roots[pending]) goto cleanup;
    if (poly_tensor_uop_physical(pending_tensors[pending]) != out &&
        poly_tensor_set_physical(
            ctx, pending_tensors[pending], out, pending_tensors[pending]->role,
            pending_tensors[pending]->device
        ) != 0)
      goto cleanup;
  }

  body = separate_results(ctx, body, snapshots, n_snapshots);
  if (exported) {
    *exported = split_storage(ctx, body, POLY_OP_EXTERN);
    execution_succeeded = *exported != NULL;
    rc = execution_succeeded ? 0 : -1;
    goto cleanup;
  }
  PolyUOp *big_call = body ? split_storage(ctx, body, POLY_OP_PARAM) : NULL;
  if (!big_call) goto cleanup;
  linear = poly_create_linear_with_vars(ctx, big_call, &var_bindings, &n_var_bindings);
  if (!linear) goto cleanup;
  /* Use the same attempted-write epoch as LINEAR's poisoning contract. A
   * compile failure before any dispatch differs from failure after an update. */
  uint64_t before_execution = ctx->execution_write_epoch;
  rc = poly_realize_linear(ctx, linear, var_bindings, n_var_bindings);
  if (rc != 0) {
    poly_error_outcome(ctx, ctx->execution_write_epoch == before_execution ? 1 : 2);
    goto cleanup;
  }
  poly_error_outcome(ctx, 3);
  execution_succeeded = true;
  int n_materialized = 0;
  for (int pending = 0; pending < n_pending; pending++) {
    /* Tinygrad 2026-08-22 leaves a zero-CALL movement root unchanged. The
     * approved Polygrad lifetime boundary retires only a result that callify
     * replaced with a materialized current resource. */
    if (pending_out[pending] != pending_roots[pending])
      pending_tensors[n_materialized++] = pending_tensors[pending];
  }
  if (poly_tensor_retire_logical_resources(ctx, pending_tensors, n_materialized) != 0) {
    rc = -1;
    goto cleanup;
  }

cleanup:
  /* A retirement allocation error after execution must not restore an update
   * expression and replay a STORE that already completed. */
  if (poly_tensor_finish_realize_map(ctx, snapshots, n_snapshots, execution_succeeded) != 0)
    rc = -1;
  free(var_bindings);
  free(map_repl);
  free(map_orig);
  free(pending_out);
  free(pending_roots);
  free(pending_tensors);
  if (exported) return rc; /* caller must root the returned UOps before collection */
  /* Pinned Tensor.realize does no scheduling for already-backed/virtual
   * roots. Do not scan residency on that path just because a wrapper died;
   * losing a covering owner or allocating storage requests a new scan.
   * Unlike Python's weak UOps, C IR still needs its growth-budgeted sweep,
   * including loops creating empty tensors without any storage allocation.
   * Genuine materialization and allocation retain their collection boundaries. */
  if (rc == 0 && (n_pending > 0 || ctx->collection_requested || poly_ctx_ir_collection_due(ctx)) &&
      poly_ctx_collect_at_safe_point(ctx) != 0)
    rc = -1;
  /* Realization updates wrappers in place. Publish the entire batch together,
   * including virtual and already-backed inputs, only after successful cleanup. */
  for (int i = 0; i < n; i++)
    outputs[i] = rc == 0 ? inputs[i] : NULL;
  return rc;
}

PolyUOp *poly_tensor_export(PolyCtx *ctx, PolyTensor **inputs, int n) {
  if (!ctx) return NULL;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, __func__);
  PolyUOp *out = NULL;
  int rc = n <= 0 || ctx->active_jit_capture || ctx->tensor_capture
               ? -1
               : poly_realize_tensors_impl(ctx, inputs, n, NULL, &out);
  poly_error_end(ctx, &scope, rc);
  return rc ? NULL : out;
}

/* The planner returns storage identities. Keep scratch as canonical
 * declarations on an unlinked LINEAR (n < 0) and allocate it afresh per link. */
static PolyUOp *linear_storage(PolyCtx *ctx, PolyUOp *linear, PolyUOp **externs, int n);
PolyUOp *poly_tensor_schedule_linear(PolyCtx *ctx, PolyUOp *fn) {
  if (!ctx || !fn || !poly_ctx_owns_ptr(ctx, fn) || fn->op != POLY_OP_SINK ||
      ctx->active_jit_capture || ctx->tensor_capture)
    return NULL;
  PolyUOp *call = split_storage(ctx, fn, POLY_OP_PARAM);
  if (!call) return NULL;
  /* Otherwise a caller's live BUFFER would become local scratch. */
  for (int i = 1; i < call->n_src; i++) {
    PolyUOp *base = poly_call_storage_base(call->src[i]);
    if (base->op != POLY_OP_EXTERN && base->op != POLY_OP_ALLOC) return NULL;
  }
  PolyVarBinding *vars = NULL;
  int n = 0;
  PolyUOp *linear = poly_create_linear_with_vars(ctx, call, &vars, &n);
  free(vars);
  return linear ? linear_storage(ctx, linear, NULL, -1) : NULL;
}

PolyUOp *poly_tensor_compile(PolyCtx *ctx, PolyUOp *fn) {
  return poly_compile_linear(ctx, poly_tensor_schedule_linear(ctx, fn), -1);
}

static PolyUOp *linear_storage(PolyCtx *ctx, PolyUOp *linear, PolyUOp **externs, int n) {
  int total = 0, count = 0;
  PolyUOp **nodes = poly_uop_toposort_ex_alloc(ctx, linear, &total, NULL, false);
  if (!nodes) return NULL;
  CallifyUOps args = {0};
  PolyUOp *out = NULL;
  for (int i = 0; i < total; i++) {
    PolyUOp *e = nodes[i];
    PolyUOp *v;
    if (e->op == POLY_OP_EXTERN && n >= 0) {
      if (e->arg.kind != POLY_ARG_PARAM || !e->arg.param) goto done;
      int64_t slot = e->arg.param->slot;
      v = slot >= 0 && slot < n ? externs[slot] : NULL;
      if (!v || !poly_ctx_owns_ptr(ctx, v) || as_extern(ctx, v, slot) != e) {
        char msg[128];
        snprintf(
            msg, sizeof(msg), "extern %lld must match its EXTERN%s", (long long)slot,
            v ? "" : ", got nothing"
        );
        poly_error_set(ctx, "EXTERN_MISMATCH", "tensor.link", msg);
        goto done;
      }
      if (poly_uop_is_bound_var(v)) {
        int64_t value;
        if (poly_uop_bind_value(v, &value)) goto done;
        v = poly_uop_const(ctx, poly_arg_int(value), e->dtype);
      }
    } else if (e->op == (n < 0 ? POLY_OP_BUFFER : POLY_OP_ALLOC)) {
      if (e->arg.kind != POLY_ARG_PARAM || !e->arg.param) goto done;
      PolyParamArg arg = *e->arg.param;
      arg.slot = n < 0 ? -1 - count : poly_ctx_next_unique_id(ctx);
      v = poly_uop(
          ctx, n < 0 ? POLY_OP_ALLOC : POLY_OP_BUFFER, e->dtype, e->src, e->n_src,
          poly_arg_param(&arg)
      );
    } else
      continue;
    if (!callify_uops_push(&args, v)) goto done;
    nodes[count++] = e;
  }
  if (poly_uop_substitute_many(ctx, &linear, 1, nodes, args.items, count, &out)) out = NULL;
done:
  callify_uops_free(&args);
  poly_uop_toposort_free(nodes);
  return out;
}

PolyUOp *poly_tensor_link(PolyCtx *ctx, PolyUOp *linear, PolyUOp **externs, int n) {
  if (!ctx) return NULL;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, __func__);
  PolyUOp *out = NULL;
  if (linear && poly_ctx_owns_ptr(ctx, linear) && linear->op == POLY_OP_LINEAR && n >= 0 &&
      (!n || externs))
    out = linear_storage(ctx, linear, externs, n);
  poly_error_end(ctx, &scope, !out);
  return out;
}

int poly_tensor_run(PolyCtx *ctx, PolyUOp *linear, PolyUOp **externs, int n, bool update_stats) {
  if (!ctx || ctx->active_jit_capture || ctx->tensor_capture) return -1;
  PolyUOp *linked = poly_tensor_link(ctx, linear, externs, n);
  if (!linked) return -1;
  PolyVarBinding *vars = NULL;
  int count = 0, rc = -1;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = externs[i];
    if (!u || !poly_ctx_owns_ptr(ctx, u)) goto done;
    if (!poly_uop_is_bound_var(u)) continue;
    if (!vars && !(vars = calloc(n, sizeof(*vars)))) goto done;
    vars[count].var = poly_uop_param(ctx, i, u);
    if (!vars[count].var || poly_uop_bind_value(u, &vars[count].value)) goto done;
    count++;
  }
  /* Tensor.compile already prepared PROGRAMs. The same API accepts
   * an uncompiled schedule from linear_with_externs, which still needs lowering. */
  bool compiled = true;
  for (int i = 0; i < linked->n_src; i++) {
    PolyUOp *call = linked->src[i];
    if (!call || call->op != POLY_OP_CALL || !call->n_src || !call->src[0] ||
        call->src[0]->op != POLY_OP_PROGRAM) {
      compiled = false;
      break;
    }
  }
  rc = poly_run_linear(ctx, linked, vars, count, externs, n, update_stats, compiled, false);
done:
  free(vars);
  return rc;
}

int poly_realize_tensors_in_scope(
    PolyCtx *ctx,
    PolyTensor **inputs,
    int n,
    PolyTensor **outputs,
    bool update_stats
) {
  if (!ctx) return -1;
  if (!poly_tensor_capture_allows_realize(ctx, inputs, n)) return -1;
  if (!update_stats) ctx->stats_suppression_depth++;
  /* Capture the optimizer's gradients together with its effects. This
   * keeps them observable without recomputing them after the update. */
  int rc;
  if (ctx->jit_effects && ctx->optim_step && n > 0 && inputs && outputs) {
    PolyTensor **batch = calloc((size_t)n, 4 * sizeof(*batch));
    if (!batch)
      rc = -1;
    else {
      int count = n;
      memcpy(batch, inputs, (size_t)n * sizeof(*batch));
      for (int i = 0; i < n; ++i)
        if (inputs[i] && inputs[i]->grad) batch[count++] = inputs[i]->grad;
      rc = poly_realize_tensors_impl(ctx, batch, count, batch + count, NULL);
      if (!rc) memcpy(outputs, batch + count, (size_t)n * sizeof(*batch));
      free(batch);
    }
  } else
    rc = poly_realize_tensors_impl(ctx, inputs, n, outputs, NULL);
  if (!update_stats) ctx->stats_suppression_depth--;
  return rc;
}

int poly_realize_tensors_ex(
    PolyCtx *ctx,
    PolyTensor **inputs,
    int n,
    PolyTensor **outputs,
    bool update_stats
) {
  if (!ctx) return -1;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "poly_realize_tensors");
  int rc = poly_realize_tensors_in_scope(ctx, inputs, n, outputs, update_stats);
  poly_error_end(ctx, &scope, rc);
  return rc;
}

int poly_realize_tensors(PolyCtx *ctx, PolyTensor **inputs, int n, PolyTensor **outputs) {
  return poly_realize_tensors_ex(ctx, inputs, n, outputs, true);
}

typedef struct {
  PolyCtx *ctx;
  CallifyUOps *ordered, *stage_views;
  PolyUOp *sink;
  PolyMap *written;
  bool exporting;
} BufferCollector;

static int collect_written(PolyUOp *u, void *data) {
  if (u->op == POLY_OP_STORE && u->n_src) {
    PolyUOp *dest = u->src[0], *base = poly_uop_storage_base(dest);
    if (!base) return -1;
    uint32_t hash = poly_ptr_hash(base);
    PolyUOp *prev = poly_map_get(data, hash, base, poly_ptr_eq);
    if (!poly_map_try_set(data, hash, base, prev && prev != dest ? base : dest, poly_ptr_eq))
      return -1;
  }
  return u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION;
}

/* v0.15 pm_contiguous_views. Keep STAGE in the exported function and
 * turn only a static, contiguous read into a flat argument when scheduling. */
static PolyUOp *stage_view(PolyCtx *ctx, PolyUOp *src) {
  if (!poly_opset_has(POLY_GROUP_MOVEMENT, src->op) && src->op != POLY_OP_BITCAST) return NULL;
  PolyUOp *base = poly_uop_base(src);
  if (!base ||
      (!poly_uop_is_buffer(base) && base->op != POLY_OP_EXTERN && base->op != POLY_OP_BITCAST))
    return NULL;
  PolyShape shape = poly_uop_max_shape_cached(ctx, src);
  if (shape.ndim < 0 || !poly_transform_to_call_is_static_max_shape(ctx, src, shape)) return NULL;
  if (poly_uop_is_buffer(base)) return make_buffer_view(ctx, src);
  int64_t offset, end, size = poly_shape_numel(shape);
  if (size <= 0 || poly_uop_contiguous_view_offset(ctx, src, &offset) || offset < 0 ||
      __builtin_add_overflow(offset, size, &end))
    return NULL;
  /* A slice of a bitcast is a view only at whole-element boundaries. */
  if (base->op == POLY_OP_BITCAST && base->n_src == 1) {
    int64_t os = poly_dtype_itemsize(base->dtype), is = poly_dtype_itemsize(base->src[0]->dtype);
    if (!is || !os || end > INT64_MAX / os || offset * os % is || end * os % is) return NULL;
    PolyUOp *flat = poly_uop_flatten(ctx, base->src[0]);
    PolyUOp *slice =
        flat ? poly_uop_shrink(ctx, flat, (int64_t[][2]){{offset * os / is, end * os / is}}, 1)
             : NULL;
    if (!slice) return NULL;
    base = poly_uop_base(slice);
    if (base->op != POLY_OP_EXTERN && !poly_uop_is_buffer(base)) return NULL;
    PolyUOp *view = slice == base ? base : stage_view(ctx, slice);
    return view ? poly_uop1(ctx, POLY_OP_BITCAST, src->dtype, view, poly_arg_none()) : NULL;
  }
  return poly_uop_shrink(ctx, base, (int64_t[][2]){{offset, end}}, 1);
}

static int collect_buffer(PolyUOp *u, void *data) {
  if (literal_shape(u)) return u->n_src;
  BufferCollector *collector = data;
  if (collector->exporting) {
    /* Export keeps views in the graph even if a previous schedule cached
     * an offset argument for the same storage. */
    if (!poly_uop_is_buffer(u) && !poly_uop_is_bound_var(u)) return 0;
    return callify_uops_push(collector->ordered, u) ? u->n_src : -1;
  }
  if (u->op == POLY_OP_EXTERN) return callify_uops_push(collector->ordered, u) ? u->n_src : -1;
  /* A contiguous-view proof may also cache SHRINK(RESHAPE(BUFFER)).
   * That indexing expression must stay inside the call. */
  PolyUOp *span = collector->stage_views && u->op == POLY_OP_STAGE && u->n_src == 1
                      ? stage_view(collector->ctx, u->src[0])
                      : NULL;
  PolyUOp *base = poly_call_storage_base(span ? span : u);
  bool view = span || (base != u && poly_uop_is_buffer(base) && poly_buffer_get(collector->ctx, u));
  if (!span && base != u && base->op == POLY_OP_EXTERN) {
    /* At compile time the storage isn't bound yet. Only a fixed contiguous
     * offset can be lifted as a view of the caller's eventual buffer. */
    PolyUOp *slice = u->op == POLY_OP_BITCAST ? u->src[0] : u;
    int64_t offset;
    view = slice == base ||
           (poly_transform_to_call_is_static_max_shape(
                collector->ctx, slice, poly_uop_max_shape_cached(collector->ctx, slice)
            ) &&
            poly_uop_contiguous_view_offset(collector->ctx, slice, &offset) == 0);
  }
  if (view) {
    /* As in v0.15 contiguous_mops_to_view, a separate argument hides writes
     * to the same storage from the scheduler. Check even previously cached
     * views. A typed STORE destination still needs its exact storage view. */
    if (!collector->written) {
      collector->written = poly_map_try_new(16);
      if (!collector->written ||
          !poly_uop_walk(&collector->sink, 1, collect_written, collector->written))
        return -1;
    }
    PolyUOp *dest = poly_map_get(collector->written, poly_ptr_hash(base), base, poly_ptr_eq);
    if (dest && dest != u) return 0;
    if (span && !callify_uops_push(collector->stage_views, span)) return -1;
  }
  if (!poly_uop_is_buffer(u) && !view && !poly_uop_is_bound_var(u)) return 0;
  if ((u->op != POLY_OP_BUFFER || !poly_uop_is_variable(u)) &&
      !callify_uops_push(collector->ordered, u))
    return -1;
  return u->n_src;
}

static bool collect_ordered_buffers(
    PolyCtx *ctx,
    PolyUOp *sink,
    CallifyUOps *ordered,
    CallifyUOps *stage_views,
    bool exporting
) {
  /* Visit explicit STORE destinations first, then the whole graph. Sharing
   * one visited set preserves first occurrence even beyond caller capacity. */
  CallifyUOps roots = {0};
  bool ok = true;
  for (int i = 0; i < sink->n_src && ok; i++) {
    PolyUOp *store = sink->src[i];
    if (store && store->op == POLY_OP_STORE && store->n_src && poly_uop_is_buffer(store->src[0]))
      ok = callify_uops_push(&roots, store->src[0]);
  }
  BufferCollector collector = {
      .ctx = ctx,
      .ordered = ordered,
      .stage_views = stage_views,
      .sink = sink,
      .exporting = exporting};
  ok = ok && callify_uops_push(&roots, sink) &&
       poly_uop_walk(roots.items, roots.n, collect_buffer, &collector);
  poly_map_destroy(collector.written);
  callify_uops_free(&roots);
  return ok;
}

bool poly_collect_ordered_buffers_alloc(
    PolyCtx *ctx,
    PolyUOp *tensor_sink,
    PolyUOp ***out_ordered,
    int *out_n_ordered
) {
  if (!ctx || !tensor_sink || !out_ordered || !out_n_ordered) return false;
  *out_ordered = NULL;
  *out_n_ordered = 0;
  CallifyUOps buffers = {0};
  if (!collect_ordered_buffers(ctx, tensor_sink, &buffers, NULL, false)) {
    callify_uops_free(&buffers);
    return false;
  }
  if (buffers.items == buffers.stack) {
    buffers.items = poly_compiler_malloc((size_t)buffers.n * sizeof(*buffers.items));
    if (!buffers.items) return false;
    memcpy(buffers.items, buffers.stack, (size_t)buffers.n * sizeof(*buffers.items));
  }
  *out_ordered = buffers.items;
  *out_n_ordered = buffers.n;
  return true;
}

int poly_collect_ordered_buffers(
    PolyCtx *ctx,
    PolyUOp *tensor_sink,
    PolyUOp **ordered,
    int max_bufs
) {
  if (!ctx || !tensor_sink || !ordered || max_bufs <= 0) return 0;
  CallifyUOps buffers = {0};
  int n = collect_ordered_buffers(ctx, tensor_sink, &buffers, NULL, false) ? buffers.n : 0;
  if (n) memcpy(ordered, buffers.items, (size_t)(n < max_bufs ? n : max_bufs) * sizeof(*ordered));
  callify_uops_free(&buffers);
  return n;
}
