/* C implementation of tinygrad schedule/rangeify.py. */
#define _POSIX_C_SOURCE 200809L
#include "compiler_query.h"
#include "../error.h"
#include "schedule/rangeify.h"
#include "schedule/allreduce.h"
#include "schedule/indexing.h"
#include "schedule/partition.h"
#include "schedule/multi.h"
#include "ctx.h"
#include "hashmap.h"
#include "device.h"
#include "codegen/simplify.h"
#include "mixin/movement.h"
#include "uop/movement.h"
#include "uop/spec.h"
#include "uop/symbolic.h"
#include "tensor.h"
#include "kernels/kernels.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "uop/ops.h"
#include "utils.h"

#ifndef POLY_RANGEIFY_DEBUG
#define POLY_RANGEIFY_DEBUG 0
#endif

#define RDBG(...)                                                                                  \
  do {                                                                                             \
    if (POLY_RANGEIFY_DEBUG) fprintf(stderr, __VA_ARGS__);                                         \
  } while (0)

#define POLY_RANGEIFY_RANGE_TAG 0x5247 /* 'RG': tinygrad RANGE.rtag(()) marker */
#define POLY_RANGEIFY_PARAM_TAG 0x5047 /* 'PG': tinygrad PARAM.rtag(()) marker */

static PolyUOp *rangeify_index_const(PolyCtx *ctx, int64_t value) {
  return poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(value));
}

static PolyUOp *rmap_get(PolyMap *map, PolyUOp *key) {
  return poly_map_get(map, poly_ptr_hash(key), key, poly_ptr_eq);
}

static void rmap_set(PolyMap *map, PolyUOp *key, PolyUOp *value) {
  poly_map_set(map, poly_ptr_hash(key), key, value, poly_ptr_eq);
}

static PolyUOp *flatten_bufferize(PolyCtx *ctx, PolyUOp *stage) {
  if (!stage || stage->op != POLY_OP_STAGE || stage->n_src == 2) return NULL;
  const int ndim = stage->n_src - 1;
  if (ndim > POLY_MAX_DIMS) return NULL;

  PolyUOp *shape[POLY_MAX_DIMS];
  PolyUOp *flat_shape = rangeify_index_const(ctx, 1);
  for (int i = 0; i < ndim; i++) {
    shape[i] = poly_uop_shape_dim(ctx, stage, i);
    flat_shape = shape[i] ? poly_uop_binop(ctx, POLY_OP_MUL, flat_shape, shape[i]) : NULL;
    if (!shape[i] || !flat_shape) return NULL;
  }
  flat_shape = poly_graph_rewrite(ctx, flat_shape, poly_symbolic());
  PolyUOp *flat_idx[POLY_MAX_DIMS];
  int n_flat = 0;
  if (!flat_shape ||
      !poly_apply_reshape(
          ctx, &flat_shape, 1, shape, ndim, stage->src + 1, ndim, flat_idx, &n_flat
      ) ||
      n_flat != 1)
    return NULL;

  PolyUOp *stage_src[2] = {stage->src[0], flat_idx[0]};
  PolyUOp *flat_stage = poly_uop_tagged_arg(
      ctx, POLY_OP_STAGE, stage->dtype, stage_src, 2, stage->arg, stage->tag, stage->tag_arg
  );
  PolyUOp *ret = flat_stage ? poly_uop_reshape_symbolic(ctx, flat_stage, shape, ndim) : NULL;
  if (!ret) return NULL;

  bool symbolic = false;
  PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    PolyUOp *r = stage->src[i + 1];
    starts[i] = rangeify_index_const(ctx, 0);
    sizes[i] =
        r->op == POLY_OP_CONST ? rangeify_index_const(ctx, 1) : (r->n_src > 0 ? r->src[0] : NULL);
    if (!sizes[i]) return NULL;
    symbolic |= r->op == POLY_OP_RANGE && r->n_src > 0 && r->src[0]->op != POLY_OP_CONST;
  }
  return symbolic ? poly_uop_shrink_symbolic(ctx, ret, starts, sizes, ndim) : ret;
}

/* bufferize_to_store's sorted union of active ranges is not bounded by
 * Tensor rank: one flattened coordinate may depend on many split ranges. */
static PolyUOp *end_store_ranges(PolyCtx *ctx, PolyUOp *store, PolyUOp *index, bool merge_target) {
  if (!store || !index) return NULL;
  int n_index = 0, n_target = 0;
  PolyUOp *const *index_ranges = poly_uop_ranges_view(ctx, index, &n_index);
  PolyUOp *const *target_ranges =
      merge_target ? poly_uop_ranges_view(ctx, store->src[0], &n_target) : NULL;
  if (!index_ranges || (merge_target && !target_ranges) || n_index > INT_MAX - n_target - 1)
    return NULL;
  int capacity = n_index + n_target;
  if (!capacity) return store;
  if ((size_t)capacity + 1 > SIZE_MAX / sizeof(PolyUOp *)) return NULL;
  PolyUOp **src = poly_compiler_malloc(((size_t)capacity + 1) * sizeof(*src));
  if (!src) return NULL;
  src[0] = store;
  int n = 1;
  for (int i = 0; i < n_target; i++)
    src[n++] = target_ranges[i];
  for (int i = 0; i < n_index; i++) {
    bool seen = false;
    for (int j = 1; j < n; j++)
      seen |= src[j] == index_ranges[i];
    if (!seen) src[n++] = index_ranges[i];
  }
  for (int i = 2; i < n; i++) {
    PolyUOp *range = src[i];
    int j = i;
    while (j > 1 && poly_uop_range_arg_cmp(src[j - 1]->arg, range->arg) > 0) {
      src[j] = src[j - 1];
      j--;
    }
    src[j] = range;
  }
  PolyUOp *ret = poly_uop(ctx, POLY_OP_END, POLY_VOID, src, n, poly_arg_none());
  free(src);
  return ret;
}

/* Current Tinygrad schedule/rangeify.py:392-424. */
static PolyUOp *bufferize_to_store(PolyCtx *ctx, int *slot_counter, PolyUOp *stage) {
  if (!stage || stage->op != POLY_OP_STAGE || stage->n_src != 2 ||
      stage->arg.kind != POLY_ARG_BUFFERIZE_OPTS ||
      poly_bufferize_arg_addrspace(stage->arg) != POLY_ADDR_GLOBAL)
    return NULL;
  PolyUOp *value = stage->src[0], *flat_idx = stage->src[1];

  if (value->op == POLY_OP_AFTER) {
    PolyUOp *buf = poly_uop_buf_uop(ctx, value);
    if (!buf) return NULL;
    PolyUOp **after_src = poly_compiler_malloc((size_t)value->n_src * sizeof(*after_src));
    if (!after_src) return NULL;
    int n_after = 1;
    after_src[0] = buf;
    for (int i = 1; i < value->n_src; i++) {
      PolyUOp *store = value->src[i];
      if (!store || store->op != POLY_OP_STORE || store->n_src != 2 ||
          store->src[0]->op != POLY_OP_INDEX)
        continue;
      PolyUOp *target = store->src[0];
      if (target->src[0]->op == POLY_OP_STAGE && target->src[0]->n_src > 0 &&
          target->src[0]->src[0]->op == POLY_OP_INDEX)
        target = target->src[0]->src[0];
      if (store->src[1] == target) continue;

      PolyUOp *ended = poly_uop_store_val(ctx, target, store->src[1]);
      ended = end_store_ranges(ctx, ended, flat_idx, true);
      if (!ended) {
        free(after_src);
        return NULL;
      }
      after_src[n_after++] = ended;
    }
    PolyUOp *ret =
        n_after == 1
            ? buf
            : poly_uop(ctx, POLY_OP_AFTER, buf->dtype, after_src, n_after, poly_arg_none());
    free(after_src);
    return ret;
  }

  PolyDType storage_dtype = poly_uop_commit_dtype(ctx, stage, POLY_VOID);
  int64_t size = poly_uop_max_numel(ctx, stage);
  if (size <= 0) return NULL;
  PolyUOp *device = poly_bufferize_arg_device_is_tuple(stage->arg)
                        ? poly_device_uop_from_names(
                              ctx, poly_bufferize_arg_devices(stage->arg),
                              poly_bufferize_arg_n_devices(stage->arg)
                          )
                        : poly_device_uop_from_name(ctx, poly_bufferize_arg_device(stage->arg));
  PolyUOp *buf =
      device ? poly_uop_new_buffer(ctx, device, size, storage_dtype, (*slot_counter)++) : NULL;
  PolyUOp *idx =
      buf ? poly_uop2(ctx, POLY_OP_INDEX, storage_dtype, buf, flat_idx, poly_arg_none()) : NULL;
  PolyUOp *stored = poly_dtype_eq(value->dtype, storage_dtype)
                        ? value
                        : poly_uop1(ctx, POLY_OP_CAST, storage_dtype, value, poly_arg_none());
  PolyUOp *store = idx ? poly_uop_store_val(ctx, idx, stored) : NULL;
  if (!store) return NULL;
  store = end_store_ranges(ctx, store, flat_idx, false);
  if (!store) return NULL;
  PolyUOp *after = poly_uop2(ctx, POLY_OP_AFTER, storage_dtype, buf, store, poly_arg_none());
  return poly_dtype_eq(storage_dtype, stage->dtype)
             ? after
             : poly_uop1(ctx, POLY_OP_CAST, stage->dtype, after, poly_arg_none());
}

static PolyUOp *rangeify_clone_preserving_metadata(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyUOp **src,
    int n_src
);

/* Pinned `is_noop_after_dep` recognizes only a zero-source NOOP, optionally
 * wrapped by END nodes. Value-carrying NOOP(source) remains a real source
 * boundary (schedule/rangeify.py:459-461). */
static bool rangeify_is_noop_after_dep(PolyUOp *u) {
  if (!u) return false;
  if (u->op == POLY_OP_NOOP) return u->n_src == 0;
  return u->op == POLY_OP_END && u->n_src >= 1 && rangeify_is_noop_after_dep(u->src[0]);
}

static PolyUOp *flatten_bufferize_match(
    PolyCtx *ctx,
    PolyUOp *stage,
    const PolyBindings *bindings
) {
  (void)bindings;
  return flatten_bufferize(ctx, stage);
}

static PolyUOp *bufferize_to_store_match(
    PolyCtx *ctx,
    PolyUOp *stage,
    const PolyBindings *bindings
) {
  (void)bindings;
  int *slot_counter = poly_graph_rewrite_userctx();
  return slot_counter ? bufferize_to_store(ctx, slot_counter, stage) : NULL;
}

static PolyUOp *index_weak_buffer(PolyCtx *ctx, PolyUOp *index, const PolyBindings *bindings) {
  (void)bindings;
  if (!index || index->op != POLY_OP_INDEX || index->n_src < 1 ||
      index->src[0]->op != POLY_OP_CAST || index->src[0]->n_src != 1 ||
      !poly_dtype_is_weak(index->src[0]->dtype))
    return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)index->n_src * sizeof(*src));
  if (!src) return NULL;
  src[0] = index->src[0]->src[0];
  for (int i = 1; i < index->n_src; i++)
    src[i] = index->src[i];
  /* Tinygrad 2026-08-22/a9069c177a9d rangeify.py:449-451 uses
   * `replace(dtype=None, ...)`: INDEX re-derives the strong storage dtype. */
  PolyDType dtype = index->dtype;
  PolyUOp *unwrapped =
      poly_dtype_from_uop(index->op, src, index->n_src, index->arg, index->dtype, &dtype)
          ? (index->tag != 0 || index->tag_arg.kind != POLY_ARG_NONE)
                ? poly_uop_tagged_arg(
                      ctx, index->op, dtype, src, index->n_src, index->arg, index->tag,
                      index->tag_arg
                  )
                : poly_uop(ctx, index->op, dtype, src, index->n_src, index->arg)
          : NULL;
  free(src);
  return unwrapped
             ? poly_uop1(ctx, POLY_OP_CAST, index->dtype, unwrapped, poly_arg_dtype(index->dtype))
             : NULL;
}

static PolyUOp *move_reshape_through_multi(
    PolyCtx *ctx,
    PolyUOp *multi,
    const PolyBindings *bindings
) {
  (void)bindings;
  if (!multi || (multi->op != POLY_OP_MSELECT && multi->op != POLY_OP_MSTACK) || multi->n_src < 1)
    return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)multi->n_src * sizeof(*src));
  if (!src) return NULL;
  bool ok = true;
  for (int i = 0; i < multi->n_src; i++) {
    if (!multi->src[i] || multi->src[i]->op != POLY_OP_RESHAPE || multi->src[i]->n_src < 1) {
      ok = false;
      break;
    }
    src[i] = poly_uop_unsharded_base(multi->src[i]->src[0]);
  }
  PolyUOp *base = ok ? rangeify_clone_preserving_metadata(ctx, multi, src, multi->n_src) : NULL;
  free(src);
  PolyShape shape = poly_uop_max_shape_cached(ctx, multi);
  return base && shape.ndim >= 0 ? poly_uop_reshape(ctx, base, shape.dims, shape.ndim) : NULL;
}

static PolyUOp *remove_call_reshapes(PolyCtx *ctx, PolyUOp *call, const PolyBindings *bindings) {
  (void)bindings;
  if (!call || call->op != POLY_OP_CALL) return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)call->n_src * sizeof(*src));
  if (!src) return NULL;
  bool changed = false;
  for (int i = 0; i < call->n_src; i++) {
    src[i] = call->src[i] && call->src[i]->op == POLY_OP_RESHAPE && call->src[i]->n_src > 0
                 ? call->src[i]->src[0]
                 : call->src[i];
    changed |= src[i] != call->src[i];
  }
  PolyUOp *ret = changed ? rangeify_clone_preserving_metadata(ctx, call, src, call->n_src) : NULL;
  free(src);
  return ret;
}

static PolyUOp *remove_invalid_store(PolyCtx *ctx, PolyUOp *store, const PolyBindings *bindings) {
  (void)bindings;
  if (!store || store->op != POLY_OP_STORE || store->n_src != 2) return NULL;
  PolyUOp *value = store->src[1];
  bool invalid = value && value->op == POLY_OP_CONST && value->arg.kind == POLY_ARG_INVALID;
  invalid |= value && poly_uop_is_contiguous(value) && value->n_src == 1 &&
             value->src[0]->op == POLY_OP_CONST && value->src[0]->arg.kind == POLY_ARG_INVALID;
  return invalid ? poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none()) : NULL;
}

static PolyUOp *remove_noop_afters(PolyCtx *ctx, PolyUOp *after, const PolyBindings *bindings) {
  (void)bindings;
  if (!after || after->op != POLY_OP_AFTER || after->n_src < 1) return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)after->n_src * sizeof(*src));
  if (!src) return NULL;
  int n_src = 1;
  src[0] = after->src[0];
  for (int i = 1; i < after->n_src; i++)
    if (!rangeify_is_noop_after_dep(after->src[i])) src[n_src++] = after->src[i];
  PolyUOp *ret = n_src == after->n_src ? NULL
                 : n_src == 1          ? src[0]
                                       : rangeify_clone_preserving_metadata(ctx, after, src, n_src);
  free(src);
  return ret;
}

PolyPatternMatcher *poly_pm_add_buffers(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyRule rules[] = {
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STAGE, NULL, 0, "x")), flatten_bufferize_match},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STAGE, NULL, 0, "x")),
       bufferize_to_store_match},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_INDEX, NULL, 0, "u")), index_weak_buffer},
      {poly_upat_allow_any_len(poly_upat_ops(
           poly_opset_add(poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_MSELECT), POLY_OP_MSTACK),
           NULL, 0, "m"
       )),
       move_reshape_through_multi},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_CALL, NULL, 0, "k")), remove_call_reshapes},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STORE, NULL, 0, "st")), remove_invalid_store},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_AFTER, NULL, 0, "x")), remove_noop_afters},
  };
  PolyPatternMatcher *rules_pm = poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0])));
  PolyPatternMatcher *with_flatten = poly_pm_concat(poly_pm_mops(), rules_pm);
  pm = poly_pm_thread_cache_scoped(&pm, with_flatten);
  poly_pm_destroy(rules_pm);
  return pm;
}

/* Current Tinygrad schedule/rangeify.py:LocalAddBufferContext. */

typedef struct {
  PolyCtx *ctx;
  int dg;
  int range;
  PolyUOp **map_keys;
  PolyUOp **map_values;
  int map_count;
  int map_cap;
  bool failed;
} PolyLocalAddBufferContext;

#ifdef POLY_TESTING
static _Thread_local int kernel_split_fail_after = -1;
#endif

static void *kernel_split_alloc(size_t size) {
#ifdef POLY_TESTING
  if (kernel_split_fail_after >= 0 && kernel_split_fail_after-- == 0) return NULL;
#endif
  return poly_compiler_malloc(size);
}

/* C storage for current Tinygrad LocalAddBufferContext.map. */
static void local_add_buffer_map_setdefault(
    PolyLocalAddBufferContext *lctx,
    PolyUOp *key,
    PolyUOp *value
) {
  if (lctx->failed) return;
  for (int i = 0; i < lctx->map_count; i++)
    if (lctx->map_keys[i] == key) return;
  if (lctx->map_count >= lctx->map_cap) {
    if (lctx->map_cap > INT_MAX / 2) {
      lctx->failed = true;
      return;
    }
    int cap = lctx->map_cap ? lctx->map_cap * 2 : 8;
    if ((size_t)cap > SIZE_MAX / sizeof(PolyUOp *)) {
      lctx->failed = true;
      return;
    }
    /* Python dict insertion raises on failure. Keep both C columns intact
     * until the complete replacement exists; never publish a partial CALL. */
    PolyUOp **keys = kernel_split_alloc((size_t)cap * sizeof(*keys));
    PolyUOp **values = kernel_split_alloc((size_t)cap * sizeof(*values));
    if (!keys || !values) {
      free(keys);
      free(values);
      lctx->failed = true;
      return;
    }
    if (lctx->map_count) {
      memcpy(keys, lctx->map_keys, (size_t)lctx->map_count * sizeof(*keys));
      memcpy(values, lctx->map_values, (size_t)lctx->map_count * sizeof(*values));
    }
    free(lctx->map_keys);
    free(lctx->map_values);
    lctx->map_keys = keys;
    lctx->map_values = values;
    lctx->map_cap = cap;
  }
  lctx->map_keys[lctx->map_count] = key;
  lctx->map_values[lctx->map_count++] = value;
}

static PolyUOp *debuf(
    PolyCtx *ctx,
    PolyLocalAddBufferContext *lctx,
    PolyUOp *root,
    PolyUOp *binding
) {
  if (!lctx || lctx->failed || !root) return NULL;
  if (root->op == POLY_OP_BUFFER && poly_uop_is_variable(root)) {
    return poly_uop(ctx, POLY_OP_PARAM, root->dtype, root->src, root->n_src, root->arg);
  }
  bool shaped_param = poly_uop_is_shaped_value_param(root);
  /* Tinygrad 2026-08-22/a9069c177a9d schedule/rangeify.py:497-503 debufs
   * BUFFER, MSTACK, MSELECT, and callified shaped PARAMs. Exact runtime views
   * are outer CALL arguments and have already become PARAMs in the body. */
  bool aggregate = root->op == POLY_OP_MSTACK || root->op == POLY_OP_MSELECT;
  if (root->op != POLY_OP_BUFFER && !aggregate &&
      !(shaped_param && root->tag == POLY_RANGEIFY_PARAM_TAG))
    return NULL;

  PolyDType scalar = root->dtype;
  PolyShape max_shape = poly_uop_max_shape_cached(ctx, root);
  int64_t max_numel = max_shape.ndim >= 0 ? poly_shape_numel(max_shape) : -1;
  if (max_numel <= 0 || max_shape.ndim > POLY_MAX_DIMS) return NULL;

  PolyAddrSpace addrspace = POLY_ADDR_GLOBAL;
  (void)poly_uop_addrspace(root, &addrspace);
  PolyUOp *device;
  if (!poly_uop_try_device(ctx, root, &device)) {
    lctx->failed = true;
    return NULL;
  }
  PolyParamArg param_arg = {
      .slot = lctx->dg,
      .addrspace = addrspace,
      .device = device && device->arg.kind == POLY_ARG_STRING ? device->arg.str : NULL,
      .devices = device && device->arg.kind == POLY_ARG_STRING_TUPLE ? device->arg.string_tuple.vals
                                                                     : NULL,
      .n_devices =
          device && device->arg.kind == POLY_ARG_STRING_TUPLE ? device->arg.string_tuple.n : 0,
      .device_is_tuple = device && device->arg.kind == POLY_ARG_STRING_TUPLE,
  };
  PolyUOp *flat_shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(max_numel));
  PolyUOp *param =
      flat_shape ? poly_uop1(ctx, POLY_OP_PARAM, scalar, flat_shape, poly_arg_param(&param_arg))
                 : NULL;
  if (!param) return NULL;

  PolyUOp *ret = poly_uop_reshape(ctx, param, max_shape.dims, max_shape.ndim);
  if (!ret) return NULL;
  bool needs_shrink = false;
  PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
  for (int i = 0; i < max_shape.ndim; i++) {
    starts[i] = rangeify_index_const(ctx, 0);
    sizes[i] = poly_uop_shape_dim(ctx, root, i);
    int64_t actual = -1;
    if (!starts[i] || !sizes[i]) return NULL;
    if (poly_uop_const_i64(sizes[i], &actual) != 0 || actual != max_shape.dims[i])
      needs_shrink = true;
  }
  if (needs_shrink) {
    ret = poly_uop_shrink_symbolic(ctx, ret, starts, sizes, max_shape.ndim);
    if (!ret) return NULL;
  }
  local_add_buffer_map_setdefault(lctx, root, binding);
  if (lctx->failed) return NULL;
  lctx->dg++;
  return ret;
}

static PolyUOp *to_define_global_debuf(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  PolyLocalAddBufferContext *lctx = (PolyLocalAddBufferContext *)poly_graph_rewrite_userctx();
  return debuf(ctx, lctx, root, root);
}

/* Current tinygrad schedule/rangeify.py:to_define_global removes the
 * call-argument slot from named symbolic PARAMs. codegen pm_number_params
 * assigns their final ABI slots after global buffers. */
static PolyUOp *reset_named_param_slot(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  if (!poly_uop_is_alu_param(root) || !root->arg.param->name || !root->arg.param->has_minmax ||
      root->arg.param->slot == -1)
    return NULL;
  PolyParamArg arg = *root->arg.param;
  arg.slot = -1;
  return poly_uop_tagged_arg(
      ctx, root->op, root->dtype, root->src, root->n_src, poly_arg_param(&arg), root->tag,
      root->tag_arg
  );
}

static PolyUOp *index_alu_param(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)ctx;
  (void)b;
  if (!root || root->op != POLY_OP_INDEX || root->n_src != 1 || !root->src[0] ||
      root->src[0]->op != POLY_OP_PARAM || root->src[0]->arg.kind != POLY_ARG_PARAM ||
      !root->src[0]->arg.param || root->src[0]->arg.param->addrspace != POLY_ADDR_ALU)
    return NULL;
  return root->src[0];
}

static PolyUOp *strip_bound_variable(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)ctx;
  (void)b;
  return poly_uop_is_bound_var(root) ? poly_uop_unbind_var(root) : NULL;
}

static PolyUOp *handle_after(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  if (!root || root->op != POLY_OP_AFTER || root->n_src < 1) return NULL;
  PolyLocalAddBufferContext *lctx = (PolyLocalAddBufferContext *)poly_graph_rewrite_userctx();
  PolyUOp *buf = poly_uop_buf_uop(ctx, root);
  if (!lctx || lctx->failed || !buf) return NULL;

  const PolyUOp *identity = poly_uop_get_buffer_identity(buf);
  if (identity && identity->arg.kind == POLY_ARG_PARAM && identity->arg.param &&
      identity->arg.param->addrspace == POLY_ADDR_LOCAL)
    return NULL;

  /* Current Tinygrad schedule/rangeify.py:handle_after records the producer
   * version as the CALL binding, then lets ordinary debuf number `buf`. */
  local_add_buffer_map_setdefault(lctx, buf, root);
  return lctx->failed ? NULL : buf;
}

static PolyUOp *remove_bufferize_device(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  if (!root || root->op != POLY_OP_STAGE || root->arg.kind != POLY_ARG_BUFFERIZE_OPTS) return NULL;
  PolyArg arg = poly_arg_bufferize_opts(
      NULL, root->arg.bufferize_opts.addrspace, root->arg.bufferize_opts.removable
  );
  if (poly_arg_eq(arg, root->arg)) return NULL;
  return poly_uop(ctx, root->op, root->dtype, root->src, root->n_src, arg);
}

static PolyUOp *renumber_range(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  PolyLocalAddBufferContext *lctx = (PolyLocalAddBufferContext *)poly_graph_rewrite_userctx();
  if (!lctx || !root || root->op != POLY_OP_RANGE || root->tag != POLY_RANGEIFY_RANGE_TAG)
    return NULL;

  /* renumber_range changes only arg[0] and clears the temporary tag. Split
   * path and dependency sources remain part of the extracted kernel. */
  PolyArg new_arg = poly_arg_range_ex(
      lctx->range++, poly_range_axis_type(root->arg), root->arg.range.extra,
      poly_range_n_extra(root->arg)
  );
  return poly_uop(ctx, POLY_OP_RANGE, root->dtype, root->src, root->n_src, new_arg);
}

static PolyUOp *get_contiguous(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)ctx;
  (void)b;
  if (!root || root->n_src < 1 || root->op != POLY_OP_CONTIGUOUS) return NULL;
  return root->src[0];
}

static PolyUOp *remove_noop(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)ctx;
  (void)b;
  if (!root || root->op != POLY_OP_NOOP || root->n_src < 1) return NULL;
  return root->src[0];
}

static bool find_bufs_gate(PolyUOp *u) {
  return u && u->op != POLY_OP_AFTER;
}

/* Current Tinygrad schedule/rangeify.py:find_bufs. */
bool poly_find_bufs(PolyCtx *ctx, PolyUOp *store) {
  if (!ctx || !store || store->op != POLY_OP_STORE) return false;
  int n_topo = 0;
  /* tinygrad@2026-08-22/a9069c177a9d schedule/rangeify.py:501-505 uses
   * UOp.toposort's default enter_calls=False. Each opaque CALL body is a
   * separate kernel and cannot participate in this STORE's index-cycle test. */
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, store, &n_topo, find_bufs_gate, false);
  PolyMap *read_from = poly_map_new(n_topo > 16 ? (uint32_t)n_topo : 16);
  if (!topo || !read_from) {
    poly_uop_toposort_free(topo);
    if (read_from) poly_map_destroy(read_from);
    return false;
  }

  bool valid = true;
  for (int i = 0; i < n_topo && valid; i++) {
    PolyUOp *idx = topo[i];
    if (!idx || idx->op != POLY_OP_INDEX || idx->n_src < 1 || !idx->src[0]) continue;
    PolyUOp *buf = poly_uop_buf_uop(ctx, idx);
    if (!buf || (buf->op != POLY_OP_BUFFER && buf->op != POLY_OP_PARAM)) continue;
    PolyUOp *mode = idx->src[0];
    PolyUOp *seen = poly_map_get(read_from, poly_ptr_hash(buf), buf, poly_ptr_eq);
    if (seen && (seen->op != mode->op || (mode->op == POLY_OP_AFTER && seen != mode))) {
      if (ctx->error_scope)
        poly_error_set(
            ctx, "ASSIGN_CYCLE", "schedule.index", "cycle detected while indexing assigned buffer"
        );
      valid = false;
    } else if (!seen) {
      poly_map_set(read_from, poly_ptr_hash(buf), buf, mode, poly_ptr_eq);
    }
  }
  poly_map_destroy(read_from);
  poly_uop_toposort_free(topo);
  return valid;
}

static PolyUOp *validate_find_bufs(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  PolyLocalAddBufferContext *lctx = (PolyLocalAddBufferContext *)poly_graph_rewrite_userctx();
  if (!lctx || !poly_find_bufs(ctx, root)) {
    if (lctx) lctx->failed = true;
  }
  return NULL;
}

static PolyPatternMatcher *poly_to_define_global(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyOpSet storage_set = poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_BUFFER);
  storage_set = poly_opset_add(storage_set, POLY_OP_MSTACK);
  storage_set = poly_opset_add(storage_set, POLY_OP_MSELECT);
  PolyRule rules[] = {
      {poly_upat_op(POLY_OP_STORE, NULL, 0, "x"), validate_find_bufs},
      {poly_upat_ops(storage_set, NULL, 0, "buf"), to_define_global_debuf},
      {poly_upat_op(POLY_OP_PARAM, NULL, 0, "v"), strip_bound_variable},
      {poly_upat_op(POLY_OP_PARAM, NULL, 0, "v"), reset_named_param_slot},
      {poly_upat_op(POLY_OP_PARAM, NULL, 0, "buf"), to_define_global_debuf},
      {poly_upat_op(POLY_OP_INDEX, NULL, 0, "idx"), index_alu_param},
      {poly_upat_op(POLY_OP_AFTER, NULL, 0, "bound"), strip_bound_variable},
      {poly_upat_op(POLY_OP_AFTER, NULL, 0, "after"), handle_after},
      {poly_upat_op(POLY_OP_STAGE, NULL, 0, "b"), remove_bufferize_device},
      {poly_upat_op(POLY_OP_RANGE, NULL, 0, "r"), renumber_range},
  };
  pm =
      poly_pm_thread_cache_scoped(&pm, poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return pm;
}

static PolyPatternMatcher *poly_rangeify_codegen(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyRule rules[] = {
      {poly_upat_op(POLY_OP_CONTIGUOUS, NULL, 0, "x"), get_contiguous},
      {poly_upat_op(POLY_OP_NOOP, NULL, 0, "x"), remove_noop},
  };
  pm =
      poly_pm_thread_cache_scoped(&pm, poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return pm;
}

static PolyPatternMatcher *poly_kernel_split(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyPatternMatcher *to_define_and_flatten =
      poly_pm_concat(poly_to_define_global(), poly_pm_flatten_range());
  PolyPatternMatcher *all = poly_pm_concat(to_define_and_flatten, poly_rangeify_codegen());
  poly_pm_destroy(to_define_and_flatten);
  pm = poly_pm_thread_cache_scoped(&pm, all);
  return pm;
}

/* C traversal for Tinygrad's `graph_rewrite(..., name="kernel split")`. */
static PolyUOp *rewrite_kernel_split(PolyLocalAddBufferContext *lctx, PolyUOp *u) {
  /* tinygrad@2026-08-22/a9069c177a9d schedule/rangeify.py:546-563 keeps
   * opaque CALL/FUNCTION bodies for their recursive scheduling boundary. */
  return poly_graph_rewrite_ctx_ex2(lctx->ctx, u, poly_kernel_split(), lctx, true, false);
}

#ifdef POLY_TESTING
PolyUOp *poly_test_kernel_split(PolyCtx *ctx, PolyUOp *root) {
  PolyLocalAddBufferContext lctx = {.ctx = ctx};
  PolyUOp *ret = rewrite_kernel_split(&lctx, root);
  free(lctx.map_values);
  free(lctx.map_keys);
  return lctx.failed ? NULL : ret;
}

PolyUOp *poly_test_kernel_split_fail_after(PolyCtx *ctx, PolyUOp *root, int count) {
  kernel_split_fail_after = count;
  PolyUOp *ret = poly_test_kernel_split(ctx, root);
  kernel_split_fail_after = -1;
  return ret;
}
#endif

typedef struct {
  bool failed;
} PolySplitKernelsContext;

/* Current tinygrad schedule/rangeify.py:547-563.  Kernel splitting owns one
 * fresh LocalAddBufferContext per closed STORE/END occurrence. */
static PolyUOp *split_store(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  if (!ctx || !root || (root->op != POLY_OP_STORE && root->op != POLY_OP_END)) return NULL;
  PolySplitKernelsContext *split_ctx = (PolySplitKernelsContext *)poly_graph_rewrite_userctx();

  int n_ranges = 0;
  PolyUOp *const *ranges = poly_uop_ranges_view(ctx, root, &n_ranges);
  if (!ranges) {
    if (split_ctx) split_ctx->failed = true;
    return NULL;
  }
  bool closed = true;
  for (int i = 0; i < n_ranges; i++) {
    if (poly_range_axis_type(ranges[i]->arg) != POLY_AXIS_DEVICE) {
      closed = false;
      break;
    }
  }
  if (!closed) return NULL;

  PolyUOp *store = root->op == POLY_OP_END && root->n_src > 0 ? root->src[0] : root;
  if (store && store->op == POLY_OP_STORE && store->n_src > 0 &&
      poly_uop_is_variable(store->src[0]))
    return NULL;

  PolyLocalAddBufferContext lctx = {.ctx = ctx};
  PolyUOp *ret = NULL;

  PolyUOp *body_root = rewrite_kernel_split(&lctx, root);
  if (lctx.failed) {
    if (split_ctx) split_ctx->failed = true;
    free(lctx.map_values);
    free(lctx.map_keys);
    return NULL;
  }
  PolyKernelInfo kernel_info = {.name = "test"};
  PolyUOp *body = body_root ? poly_uop(
                                  ctx, POLY_OP_SINK, POLY_VOID, &body_root, 1,
                                  poly_arg_kernel_info(&kernel_info)
                              )
                            : NULL;
  if (body) {
    PolyUOp **call_src = kernel_split_alloc((size_t)(lctx.map_count + 1) * sizeof(*call_src));
    if (call_src) {
      call_src[0] = body;
      for (int i = 0; i < lctx.map_count; i++)
        call_src[i + 1] = lctx.map_values[i];
      ret = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, call_src, lctx.map_count + 1, poly_arg_none());
      free(call_src);
    }
  }

  free(lctx.map_values);
  free(lctx.map_keys);
  /* Once a closed STORE qualifies, failure is not a matcher no-op. Python
   * raises during body/CALL construction; C must reject the whole pass. */
  if (!ret && split_ctx) split_ctx->failed = true;
  return ret;
}

static PolyPatternMatcher *poly_split_kernels(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyOpSet ops = poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_STORE);
  ops = poly_opset_add(ops, POLY_OP_END);
  PolyRule rules[] = {{poly_upat_ops(ops, NULL, 0, "x"), split_store}};
  pm = poly_pm_thread_cache_scoped(&pm, poly_pm_new(rules, 1));
  return pm;
}

#ifdef POLY_TESTING
PolyUOp *poly_test_split_kernels(PolyCtx *ctx, PolyUOp *root, int fail_after) {
  PolySplitKernelsContext split_ctx = {0};
  kernel_split_fail_after = fail_after;
  PolyUOp *ret =
      poly_graph_rewrite_ctx_ex2(ctx, root, poly_split_kernels(), &split_ctx, true, false);
  kernel_split_fail_after = -1;
  return split_ctx.failed ? NULL : ret;
}
#endif

static bool shrink_has_zero_offset(PolyUOp *shrink) {
  if (!shrink || shrink->op != POLY_OP_SHRINK) return false;
  if (shrink->arg.kind == POLY_ARG_NONE && shrink->n_src >= 3) {
    PolyUOp *starts = shrink->src[1];
    if (!starts) return false;
    if (starts->op != POLY_OP_STACK) {
      int64_t value = 0;
      return poly_uop_const_i64(starts, &value) == 0 && value == 0;
    }
    for (int i = 0; i < starts->n_src; i++) {
      int64_t value = 0;
      if (poly_uop_const_i64(starts->src[i], &value) != 0 || value != 0) return false;
    }
    return true;
  }
  return false;
}

static PolyUOp *strip_zero_offset_shrink(PolyUOp *u) {
  return shrink_has_zero_offset(u) && u->n_src > 0 ? u->src[0] : u;
}

/* Current tinygrad schedule/rangeify.py:330-352 removes caller-side indexing
 * only after kernel splitting; the compiler body remains opaque. */
static PolyUOp *no_indexing_calls(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  if (!root || root->op != POLY_OP_CALL || root->n_src < 1) return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)root->n_src * sizeof(*src));
  if (!src) return NULL;
  bool changed = false;
  for (int i = 0; i < root->n_src; i++) {
    PolyUOp *arg = root->src[i];
    if (arg && arg->op == POLY_OP_INDEX && arg->n_src > 0) {
      src[i] = arg->src[0];
    } else if (arg && arg->op == POLY_OP_SHRINK) {
      src[i] = strip_zero_offset_shrink(arg);
    } else if (arg && arg->op == POLY_OP_MSTACK) {
      PolyUOp **members = poly_compiler_malloc((size_t)arg->n_src * sizeof(*members));
      if (!members) {
        free(src);
        return NULL;
      }
      bool member_changed = false;
      for (int j = 0; j < arg->n_src; j++) {
        members[j] = strip_zero_offset_shrink(arg->src[j]);
        member_changed |= members[j] != arg->src[j];
      }
      src[i] = member_changed
                   ? poly_uop(ctx, POLY_OP_MSTACK, arg->dtype, members, arg->n_src, arg->arg)
                   : arg;
      free(members);
    } else {
      src[i] = arg;
    }
    changed |= src[i] != root->src[i];
  }
  PolyUOp *ret = changed ? poly_uop(ctx, root->op, root->dtype, src, root->n_src, root->arg) : NULL;
  free(src);
  return ret;
}

static PolyPatternMatcher *poly_pm_no_indexing_calls(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyRule rules[] = {{poly_upat_op(POLY_OP_CALL, NULL, 0, "u"), no_indexing_calls}};
  pm = poly_pm_thread_cache_scoped(&pm, poly_pm_new(rules, 1));
  return pm;
}

static PolyUOp *rangeify_clone_preserving_metadata(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyUOp **src,
    int n_src
) {
  if (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
    return poly_uop_tagged_arg(ctx, u->op, u->dtype, src, n_src, u->arg, u->tag, u->tag_arg);
  return poly_uop(ctx, u->op, u->dtype, src, n_src, u->arg);
}

static bool mops_shape_equal(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  int a_ndim = poly_uop_ndim(ctx, a), b_ndim = poly_uop_ndim(ctx, b);
  if (a_ndim < 0 || a_ndim != b_ndim) return false;
  for (int axis = 0; axis < a_ndim; axis++) {
    PolyUOp *ad = poly_uop_shape_dim(ctx, a, axis);
    PolyUOp *bd = poly_uop_shape_dim(ctx, b, axis);
    if (ad == bd) continue;
    int64_t av = 0, bv = 0;
    if (!ad || !bd || poly_uop_const_i64(ad, &av) != 0 || poly_uop_const_i64(bd, &bv) != 0 ||
        av != bv)
      return false;
  }
  return true;
}

/* Normalize gates buried in index arithmetic before comparing validity
 * clauses. Only Invalid-bearing arithmetic needs a symbolic rewrite. */
static PolyUOp *mops_valid(PolyCtx *ctx, PolyUOp *index) {
  PolyUOp *value = poly_uop_get_idx(ctx, index);
  int n = 0;
  PolyUOp **topo = value ? poly_uop_toposort_alloc(ctx, value, &n) : NULL;
  if (!topo) return NULL;
  bool invalid = false;
  for (int i = 0; i < n; i++)
    invalid |= topo[i]->op == POLY_OP_CONST && topo[i]->arg.kind == POLY_ARG_INVALID;
  poly_uop_toposort_free(topo);
  if (invalid) index = poly_graph_rewrite(ctx, index, poly_symbolic());
  return index ? poly_uop_get_valid(ctx, index) : NULL;
}

static PolyUOp *mops_keep_dropped_valid(
    PolyCtx *ctx,
    PolyUOp *value,
    PolyUOp **before,
    int n_before,
    PolyUOp **after,
    int n_after
) {
  PolyMap *kept = poly_map_new(16);
  if (!kept) return NULL;
  PolyUOp *truth = poly_uop_const(ctx, poly_arg_bool(true), POLY_BOOL), *dropped = NULL;
  poly_map_set(kept, poly_ptr_hash(truth), truth, truth, poly_ptr_eq);
  for (int pass = 0; pass < 2; pass++) {
    PolyUOp **indices = pass ? before : after;
    int count = pass ? n_before : n_after;
    for (int i = 0; i < count; i++) {
      PolyUOp *valid = mops_valid(ctx, indices[i]);
      int n = 0;
      PolyUOp **clauses = valid ? poly_uop_split(valid, POLY_OP_AND, &n) : NULL;
      if (!clauses) {
        poly_map_destroy(kept);
        return NULL;
      }
      for (int j = 0; j < n; j++) {
        PolyUOp *clause = clauses[j];
        if (pass && !poly_map_get(kept, poly_ptr_hash(clause), clause, poly_ptr_eq))
          dropped = dropped ? poly_uop_alu2(ctx, POLY_OP_AND, dropped, clause) : clause;
        poly_map_set(kept, poly_ptr_hash(clause), clause, clause, poly_ptr_eq);
      }
      free(clauses);
    }
  }
  poly_map_destroy(kept);
  /* EXPAND can drop an entire coordinate, and RESHAPE can remove individual
   * clauses. They still gate the value (tinygrad 4b662e7f8). */
  return dropped ? poly_uop_where(ctx, dropped, value, poly_uop_const_like_int(ctx, value, 0))
                 : value;
}

/* Current tinygrad schedule/rangeify.py::_mop_index. */
static PolyUOp *mop_index(PolyCtx *ctx, PolyUOp *idx, const PolyBindings *bindings) {
  (void)bindings;
  if (!ctx || !idx || idx->op != POLY_OP_INDEX || idx->n_src < 2) return NULL;
  PolyUOp *movement = idx->src[0];
  if (!movement || !poly_opset_has(POLY_GROUP_MOVEMENT, movement->op) || movement->n_src < 1)
    return NULL;

  int n_idx = idx->n_src - 1;
  int movement_ndim = poly_uop_ndim(ctx, movement);
  if (movement_ndim < 0 || n_idx > POLY_MAX_DIMS) return NULL;
  PolyShape source_shape = poly_uop_max_shape_cached(ctx, movement->src[0]);
  if (source_shape.ndim < 0 || source_shape.ndim > POLY_MAX_DIMS) return NULL;

  PolyUOp *transformed[POLY_MAX_DIMS];
  PolyUOp *valid = NULL;
  int n_transformed = 0;
  if (n_idx == movement_ndim) {
    if (!poly_apply_movement_op(
            ctx, movement, movement->op, source_shape, movement->arg, idx->src + 1, n_idx,
            transformed, &n_transformed, &valid
        ))
      return NULL;
  } else {
    if (movement->op != POLY_OP_RESHAPE ||
        !poly_reshape_indices(ctx, movement, idx->src + 1, n_idx, transformed, &n_transformed))
      return NULL;
  }
  if (n_transformed < 0 || n_transformed > POLY_MAX_DIMS) return NULL;

  PolyUOp *src[POLY_MAX_DIMS + 1];
  src[0] = movement->src[0];
  for (int i = 0; i < n_transformed; i++)
    src[i + 1] = transformed[i];
  PolyUOp *ret = poly_uop(ctx, POLY_OP_INDEX, idx->dtype, src, n_transformed + 1, idx->arg);
  if (!ret) return NULL;
  if (n_idx != movement_ndim && !mops_shape_equal(ctx, ret, idx)) return NULL;
  return mops_keep_dropped_valid(ctx, ret, idx->src + 1, n_idx, transformed, n_transformed);
}

/* A masked storage view gates writes at the address, not at a loaded value. */
static PolyUOp *mops_masked_store(PolyCtx *ctx, PolyUOp *store, const PolyBindings *bindings) {
  (void)bindings;
  if (store->n_src != 2 || store->src[0]->op != POLY_OP_WHERE) return NULL;
  PolyUOp *where = store->src[0];
  if (where->n_src != 3) return NULL;
  PolyUOp *cond = where->src[0], *dst = where->src[1], *pad = where->src[2];
  if (pad->op == POLY_OP_CONST && pad->arg.kind == POLY_ARG_INVALID && dst->op == POLY_OP_WHERE &&
      dst->n_src == 3) {
    if (dst->src[2]->op != POLY_OP_CONST ||
        dst->src[2] != poly_uop_const_like_int(ctx, dst->src[2], 0))
      return NULL;
    cond = poly_uop_alu2(ctx, POLY_OP_AND, cond, dst->src[0]);
    pad = dst->src[2];
    dst = dst->src[1];
  }
  /* Typed zero may be integer, float or bool. Invalid is not zero. */
  if (pad->op != POLY_OP_CONST || pad != poly_uop_const_like_int(ctx, pad, 0) ||
      dst->op != POLY_OP_INDEX || dst->n_src != 2)
    return NULL;
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *coord = poly_uop_where(ctx, cond, dst->src[1], invalid);
  PolyUOp *address = coord ? poly_uop_index(ctx, dst->src[0], &coord, 1) : NULL;
  return address ? poly_uop_store_val(ctx, address, store->src[1]) : NULL;
}

/* Pinned tinygrad schedule/rangeify.py::pm_mops:
 *
 *   AFTER(MOVEMENT_OR_INDEX(x, ...), effects...)
 *     -> MOVEMENT_OR_INDEX(AFTER(x, effects...), ...)
 *
 * The fresh outer movement/INDEX intentionally has no tag, matching tinygrad's
 * direct UOp(...) constructor. AFTER metadata and every effect source are
 * preserved by the inner replacement. */
static PolyUOp *mops_move_after(PolyCtx *ctx, PolyUOp *after, const PolyBindings *bindings) {
  PolyUOp *moved = poly_bind(bindings, "moved");
  if (!ctx || !after || after->op != POLY_OP_AFTER || after->n_src < 1 || !moved ||
      moved != after->src[0] || moved->n_src < 1)
    return NULL;

  PolyAddrSpace space;
  if (poly_uop_addrspace(moved, &space) && space == POLY_ADDR_ALU) return NULL;

  PolyUOp *after_inline[16];
  PolyUOp **after_src = after->n_src <= 16
                            ? after_inline
                            : poly_compiler_malloc((size_t)after->n_src * sizeof(*after_src));
  if (!after_src) return NULL;
  after_src[0] = moved->src[0];
  for (int i = 1; i < after->n_src; i++)
    after_src[i] = after->src[i];
  PolyUOp *inner_after = rangeify_clone_preserving_metadata(ctx, after, after_src, after->n_src);
  if (after_src != after_inline) free(after_src);
  if (!inner_after) return NULL;

  PolyUOp *moved_inline[16];
  PolyUOp **moved_src = moved->n_src <= 16
                            ? moved_inline
                            : poly_compiler_malloc((size_t)moved->n_src * sizeof(*moved_src));
  if (!moved_src) return NULL;
  moved_src[0] = inner_after;
  for (int i = 1; i < moved->n_src; i++)
    moved_src[i] = moved->src[i];
  PolyUOp *result = poly_uop(ctx, moved->op, moved->dtype, moved_src, moved->n_src, moved->arg);
  if (moved_src != moved_inline) free(moved_src);
  return result;
}

static PolyUOp *mops_index_value_after(PolyCtx *ctx, PolyUOp *index, const PolyBindings *bindings) {
  (void)bindings;
  if (index->n_src < 1 || index->src[0]->op != POLY_OP_AFTER) return NULL;
  PolyUOp *after = index->src[0];
  PolyAddrSpace space;
  if (!poly_uop_addrspace(after, &space) || space != POLY_ADDR_ALU || after->n_src < 1) return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)after->n_src * sizeof(*src));
  if (!src) return NULL;
  memcpy(src, after->src, (size_t)after->n_src * sizeof(*src));
  src[0] = poly_uop_index(ctx, src[0], index->src + 1, index->n_src - 1);
  PolyUOp *out =
      src[0] ? poly_uop(ctx, POLY_OP_AFTER, index->dtype, src, after->n_src, poly_arg_none())
             : NULL;
  free(src);
  return out;
}

/* Pinned tinygrad schedule/rangeify.py::pm_mops:
 * END(MOVEMENT(x, ...), ranges...) -> END(x, ranges...). */
static PolyUOp *mops_end_movement(PolyCtx *ctx, PolyUOp *end, const PolyBindings *bindings) {
  PolyUOp *movement = poly_bind(bindings, "movement");
  if (!ctx || !end || end->op != POLY_OP_END || end->n_src < 1 || !movement ||
      movement != end->src[0] || movement->n_src < 1)
    return NULL;

  PolyUOp *inline_src[16];
  PolyUOp **src =
      end->n_src <= 16 ? inline_src : poly_compiler_malloc((size_t)end->n_src * sizeof(*src));
  if (!src) return NULL;
  src[0] = movement->src[0];
  for (int i = 1; i < end->n_src; i++)
    src[i] = end->src[i];
  PolyUOp *result = rangeify_clone_preserving_metadata(ctx, end, src, end->n_src);
  if (src != inline_src) free(src);
  return result;
}

static _Thread_local PolyPatternMatcher *g_pm_mops = NULL;
PolyPatternMatcher *poly_pm_mops(void) {
  if (g_pm_mops) return g_pm_mops;
  PolyOpSet movement_or_index = poly_opset_add(POLY_GROUP_MOVEMENT, POLY_OP_INDEX);

  PolyUPat *after_child = poly_upat_ops(movement_or_index, NULL, 0, "moved");
  PolyUPat *after_src[] = {after_child};
  PolyUPat *end_child = poly_upat_ops(POLY_GROUP_MOVEMENT, NULL, 0, "movement");
  PolyUPat *end_src[] = {end_child};
  PolyRule rules[] = {
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_INDEX, NULL, 0, "idx")), mop_index},
      {poly_upat_op(POLY_OP_STORE, NULL, 0, NULL), mops_masked_store},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_INDEX, NULL, 0, NULL)), mops_index_value_after},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_AFTER, after_src, 1, "after")),
       mops_move_after},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_END, end_src, 1, "end")), mops_end_movement},
  };
  g_pm_mops = poly_pm_thread_cache_scoped(
      &g_pm_mops, poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0])))
  );
  return g_pm_mops;
}

/* Pinned tinygrad schedule/rangeify.py:102-123 split_reduceop.
 *
 * Static shape extraction deliberately requires literal CONST dimensions,
 * matching tinygrad's all_int(x.shape) gate rather than accepting bound
 * symbolic maxima. */
static bool split_reduceop_static_shape(
    PolyCtx *ctx,
    PolyUOp *u,
    int64_t dims[POLY_MAX_DIMS],
    int *ndim_out
) {
  int ndim = poly_uop_ndim(ctx, u);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return false;
  for (int i = 0; i < ndim; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, u, i);
    if (poly_uop_const_i64(dim, &dims[i]) != 0 || dims[i] < 0) return false;
  }
  *ndim_out = ndim;
  return true;
}

static bool split_reduceop_shape_product(const int64_t *dims, int ndim, int64_t *out) {
  int64_t product = 1;
  for (int i = 0; i < ndim; i++) {
    if (dims[i] == 0) {
      *out = 0;
      return true;
    }
    if (__builtin_mul_overflow(product, dims[i], &product)) return false;
  }
  *out = product;
  return true;
}

static PolyUOp *split_reduceop_range(PolyCtx *ctx, int64_t bound, int axis) {
  PolyUOp *bound_uop = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(bound));
  return bound_uop
             ? poly_uop1(
                   ctx, POLY_OP_RANGE, POLY_INT32, bound_uop, poly_arg_range(axis, POLY_AXIS_WEAK)
               )
             : NULL;
}

/* Match split_reduceop's INDEX(...).substitute({x.base:NOOP}, pm_mops).ranges
 * test. Only a top-level movement chain can remove one of x's own range
 * markers: for an ALU/value base tinygrad substitutes x itself with NOOP, so
 * every non-singleton output marker remains. */
static bool split_reduceop_expanded_axes(
    PolyCtx *ctx,
    PolyUOp *x,
    const int64_t *x_dims,
    int x_ndim,
    bool expanded[POLY_MAX_DIMS]
) {
  PolyUOp *markers[POLY_MAX_DIMS] = {0};
  PolyUOp *ranges[POLY_MAX_DIMS] = {0};
  for (int i = 0; i < x_ndim; i++) {
    if (x_dims[i] > 1) {
      markers[i] = split_reduceop_range(ctx, x_dims[i], i);
      if (!markers[i]) return false;
      ranges[i] = markers[i];
    } else {
      ranges[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(0));
      if (!ranges[i]) return false;
    }
  }

  PolyUOp *current = x;
  int n_ranges = x_ndim;
  while (current && current->n_src > 0 && poly_opset_has(POLY_GROUP_MOVEMENT, current->op)) {
    int64_t source_dims[POLY_MAX_DIMS];
    int source_ndim = 0;
    if (!split_reduceop_static_shape(ctx, current->src[0], source_dims, &source_ndim)) return false;
    PolyShape source_shape = {.dims = source_dims, .ndim = source_ndim};
    PolyUOp *transformed[POLY_MAX_DIMS] = {0};
    PolyUOp *valid = NULL;
    int n_transformed = 0;
    if (!poly_apply_movement_op(
            ctx, current, current->op, source_shape, current->arg, ranges, n_ranges, transformed,
            &n_transformed, &valid
        ) ||
        n_transformed < 0 || n_transformed > POLY_MAX_DIMS)
      return false;
    memcpy(ranges, transformed, (size_t)n_transformed * sizeof(*ranges));
    n_ranges = n_transformed;
    current = current->src[0];
  }

  for (int axis = 0; axis < x_ndim; axis++) {
    expanded[axis] = true;
    for (int i = 0; markers[axis] && i < n_ranges; i++) {
      if (poly_uop_reachable(ctx, ranges[i], markers[axis])) {
        expanded[axis] = false;
        break;
      }
    }
  }
  return true;
}

/* Proof budgets apply only after the pinned split policy finds a candidate. */
#define GATHER_QUERY_NODES 4096
#define GATHER_QUERY_STEPS 100000

typedef struct {
  bool defer, pending;
  PolyPartitionState *partition;
} EarlyReductions;

static bool gather_candidate(PolyCtx *owner, PolyUOp *reduce);

static PolyUOp *split_reduceop(PolyCtx *ctx, PolyUOp *reduce, PolyUOp *x) {
  if (!ctx || !(reduce->op == POLY_OP_REDUCE && reduce->arg.kind == POLY_ARG_REDUCE) || !x ||
      !poly_getenv_flag_default("SPLIT_REDUCEOP", true))
    return NULL;

  int64_t x_dims[POLY_MAX_DIMS], out_dims[POLY_MAX_DIMS];
  int x_ndim = 0, out_ndim = 0;
  if (!split_reduceop_static_shape(ctx, x, x_dims, &x_ndim) ||
      !split_reduceop_static_shape(ctx, reduce, out_dims, &out_ndim) || x_ndim >= POLY_MAX_DIMS ||
      out_ndim != x_ndim - reduce->arg.reduce.num_axes)
    return NULL;

  int64_t x_product = 0, out_product = 0;
  if (!split_reduceop_shape_product(x_dims, x_ndim, &x_product) ||
      !split_reduceop_shape_product(out_dims, out_ndim, &out_product) || out_product <= 0)
    return NULL;
  int64_t extent = x_product / out_product;
  bool ordinary = extent >= poly_getenv_int("REDUCEOP_SPLIT_THRESHOLD", 32768);
  EarlyReductions *state = poly_graph_rewrite_userctx();
  bool cost = state && state->partition->remaining && !getenv("REDUCEOP_SPLIT_THRESHOLD");
  if (!ordinary && !cost) return NULL;

  int split_size = poly_getenv_int("REDUCEOP_SPLIT_SIZE", 22);
  int64_t split_budget = split_size < 0     ? 0
                         : split_size >= 62 ? INT64_MAX
                                            : ((int64_t)1 << split_size);
  int64_t max_divisor = split_budget / out_product;
  if (max_divisor > 256) max_divisor = 256;
  bool expanded[POLY_MAX_DIMS] = {false};
  int split_axis = -1;
  int64_t divisor = 0;
  if (ordinary) {
    if (!split_reduceop_expanded_axes(ctx, x, x_dims, x_ndim, expanded)) return NULL;
    for (int axis = 0; axis < reduce->arg.reduce.num_axes && split_axis < 0; axis++) {
      for (int64_t candidate = max_divisor; candidate >= 8; candidate--) {
        if (x_dims[axis] % candidate == 0 && !expanded[axis]) {
          split_axis = axis;
          divisor = candidate;
          break;
        }
      }
    }
  }
  /* The threshold admits the pinned search but does not guarantee a divisor.
   * Preserve any exact split it found. Only the single-axis cost rule pads. */
  PolyReductionSplit split = {0};
  if (split_axis < 0) {
    if (!cost) return NULL;
    split = poly_partition_reduce(ctx, reduce, extent, out_product, max_divisor, state->partition);
    if (!split.parts || split.padding > (INT64_MAX - x_product) / out_product) return NULL;
    if (!ordinary && !split_reduceop_expanded_axes(ctx, x, x_dims, x_ndim, expanded)) return NULL;
    if (expanded[0]) return NULL;
    split_axis = 0;
    divisor = split.parts;
  }
  if (state && state->defer) {
    if (gather_candidate(ctx, reduce)) {
      state->pending = true;
      return NULL;
    }
  } else if (poly_gather_collapse_proven(ctx, reduce, GATHER_QUERY_NODES, GATHER_QUERY_STEPS)) {
    return NULL;
  }

  if (split.padding) {
    /* Pad the summand, not its inputs. exp(0) would bias the tail. PAD
     * becomes an index validity condition, with no padded allocation. */
    int64_t pads[POLY_MAX_DIMS][2] = {{0}};
    pads[split_axis][1] = split.padding;
    x = poly_uop_pad(ctx, x, pads, x_ndim);
    if (!x) return NULL;
    x_dims[split_axis] += split.padding;
  }
  int64_t split_shape[POLY_MAX_DIMS];
  int split_ndim = x_ndim + 1;
  int write = 0;
  for (int i = 0; i < x_ndim; i++) {
    if (i == split_axis) {
      split_shape[write++] = divisor;
      split_shape[write++] = x_dims[i] / divisor;
    } else {
      split_shape[write++] = x_dims[i];
    }
  }

  int64_t permutation[POLY_MAX_DIMS];
  write = 0;
  for (int i = 0; i < split_ndim; i++)
    if (i != split_axis) permutation[write++] = i;
  permutation[write++] = split_axis;

  PolyUOp *reshaped = poly_uop_reshape(ctx, x, split_shape, split_ndim);
  PolyUOp *permuted = reshaped ? poly_uop_permute(ctx, reshaped, permutation, split_ndim) : NULL;
  int64_t first_axes[POLY_MAX_DIMS];
  for (int i = 0; i < reduce->arg.reduce.num_axes; i++)
    first_axes[i] = i;
  PolyUOp *first =
      permuted ? poly_uop_reduce_axis(
                     ctx, reduce->arg.reduce.op, permuted, first_axes, reduce->arg.reduce.num_axes
                 )
               : NULL;
  PolyUOp *contiguous =
      first ? poly_uop1(ctx, POLY_OP_CONTIGUOUS, first->dtype, first, poly_arg_none()) : NULL;
  int64_t second_axis[] = {out_ndim};
  PolyUOp *second =
      contiguous ? poly_uop_reduce_axis(ctx, reduce->arg.reduce.op, contiguous, second_axis, 1)
                 : NULL;
  PolyUOp *result = second ? poly_uop_reshape(ctx, second, out_dims, out_ndim) : NULL;

  if (result && split.parts)
    state->partition->remaining -= (size_t)out_product * divisor * (reduce->dtype.bitsize / 8);
  if (result && poly_debug_at_least(3)) {
    fprintf(
        stderr, "split %lld: axis=%d input=%lld output=%lld\n", (long long)divisor, split_axis,
        (long long)x_product, (long long)out_product
    );
  }
  return result;
}

/* Pinned schedule/allreduce.py:6-18 chooses the naive branch for every
 * two-device collective unless RING/ALL2ALL is explicitly forced, and for
 * small collectives on any device count. Keep the unported ring/all-to-all
 * branches fail-closed instead of allowing raw ALLREDUCE to reach codegen. */
static PolyUOp *rangeify_resolve_function(PolyCtx *ctx, PolyUOp *call) {
  if (!ctx || !call || call->op != POLY_OP_FUNCTION || call->n_src < 1 || !call->src[0] ||
      call->src[0]->op != POLY_OP_TUPLE)
    return NULL;
  PolyUOp *body = call->src[0];
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, body, &n_topo, NULL, false);
  if (!topo) return NULL;

  PolyMap *sub_map = poly_map_new(n_topo < 16 ? 16 : (uint32_t)n_topo);
  PolyMap *memo = poly_map_new(n_topo < 16 ? 16 : (uint32_t)n_topo);
  if (!sub_map || !memo) {
    if (sub_map) poly_map_destroy(sub_map);
    if (memo) poly_map_destroy(memo);
    poly_uop_toposort_free(topo);
    return NULL;
  }

  bool ok = true;
  for (int i = 0; ok && i < n_topo; i++) {
    PolyUOp *param = topo[i];
    if (!param || param->op != POLY_OP_PARAM) continue;
    int64_t slot = -1;
    if (param->arg.kind == POLY_ARG_PARAM && param->arg.param)
      slot = param->arg.param->slot;
    else if (param->arg.kind == POLY_ARG_INT)
      slot = param->arg.i;
    if (slot < 0) continue;
    if (slot >= call->n_src - 1) {
      ok = false;
      break;
    }
    PolyUOp *arg = call->src[1 + slot];
    int param_axis = -1, arg_axis = -1;
    bool param_has_axis = poly_uop_axis(ctx, param, &param_axis);
    bool arg_has_axis = poly_uop_axis(ctx, arg, &arg_axis);
    if (param_has_axis != arg_has_axis || (param_has_axis && param_axis != arg_axis) ||
        !(arg = poly_uop_param_argument(ctx, param, arg))) {
      ok = false;
      break;
    }
    poly_map_set(sub_map, poly_ptr_hash(param), param, arg, poly_ptr_eq);
  }

  for (int i = 0; ok && i < n_topo; i++) {
    PolyUOp *u = topo[i];
    PolyUOp *result = poly_map_get(sub_map, poly_ptr_hash(u), u, poly_ptr_eq);
    if (!result) {
      PolyUOp *src_stack[16];
      PolyUOp **src =
          u->n_src > 16 ? poly_compiler_malloc((size_t)u->n_src * sizeof(*src)) : src_stack;
      if (!src) {
        ok = false;
        break;
      }
      bool changed = false;
      for (int s = 0; s < u->n_src; s++) {
        PolyUOp *mapped = poly_map_get(memo, poly_ptr_hash(u->src[s]), u->src[s], poly_ptr_eq);
        src[s] = mapped ? mapped : u->src[s];
        if (src[s] != u->src[s]) changed = true;
      }
      result = changed ? rangeify_clone_preserving_metadata(ctx, u, src, u->n_src) : u;
      if (src != src_stack) free(src);
    }
    if (!result) {
      ok = false;
      break;
    }
    if (result != u) poly_map_set(memo, poly_ptr_hash(u), u, result, poly_ptr_eq);
  }

  PolyUOp *ret = ok ? poly_map_get(memo, poly_ptr_hash(body), body, poly_ptr_eq) : NULL;
  if (ok && !ret) ret = body;
  poly_map_destroy(sub_map);
  poly_map_destroy(memo);
  poly_uop_toposort_free(topo);
  return ret;
}

/* Pinned schedule/rangeify.py:150-164 runs FUNCTION resolution and DETACH
 * removal through the same bottom-up graph_rewrite.  The generic C driver
 * already has the corresponding fixed-point/replacement traversal: after a
 * FUNCTION becomes its substituted TUPLE body, it descends into that body.
 * Select opt-in kernels on the resolved body before the existing earliest
 * pass applies the remaining ordered rules to the exposed graph. */
static PolyUOp *resolve_function_match(PolyCtx *ctx, PolyUOp *call, const PolyBindings *bindings) {
  (void)bindings;
  if (!ctx || !call || call->op != POLY_OP_FUNCTION) return NULL;
  if (call->arg.kind == POLY_ARG_CALL_INFO && call->arg.call_info &&
      call->arg.call_info->precompile)
    return NULL;
  PolyUOp *body = rangeify_resolve_function(ctx, call);
  /* Arguments now give PARAMs concrete devices/views. Select before the
   * earliest pass decomposes the exposed contractions. Default-off is a no-op. */
  return body ? poly_kernel_select(ctx, body) : NULL;
}

static PolyDType bitcast_uint_dtype(int itemsize) {
  switch (itemsize) {
  case 1:
    return POLY_UINT8;
  case 2:
    return POLY_UINT16;
  case 4:
    return POLY_UINT32;
  case 8:
    return POLY_UINT64;
  default:
    return POLY_VOID;
  }
}

/* Exact C port of current schedule/rangeify.py:111-125 expand_bitcast.
 * Tensor construction deliberately retains one raw unequal-width BITCAST;
 * this earliest scheduler rule exposes its byte lanes for ordinary devices.
 * DISK/TINYFS remain typed storage views and are not expanded. */
PolyUOp *poly_expand_bitcast(PolyCtx *ctx, PolyUOp *bc) {
  if (!ctx || !bc || bc->op != POLY_OP_BITCAST || bc->n_src != 1) return NULL;
  PolyUOp *x = bc->src[0];
  int ns = poly_dtype_itemsize(bc->dtype);
  int os = poly_dtype_itemsize(x->dtype);
  if (ns <= 0 || os <= 0 || ns == os) return NULL;
  const char *device = poly_uop_device_name(ctx, x);
  if (device && (strncmp(device, "DISK", 4) == 0 || strncmp(device, "TINYFS", 6) == 0)) return NULL;

  PolyDType old_uint = bitcast_uint_dtype(os);
  PolyDType new_uint = bitcast_uint_dtype(ns);
  if (poly_dtype_eq(old_uint, POLY_VOID) || poly_dtype_eq(new_uint, POLY_VOID)) return NULL;
  PolyUOp *tmp = poly_dtype_eq(x->dtype, old_uint)
                     ? x
                     : poly_uop1(ctx, POLY_OP_BITCAST, old_uint, x, poly_arg_none());
  int ndim = poly_uop_ndim(ctx, x);
  if (!tmp || ndim <= 0 || ndim > POLY_MAX_DIMS) return NULL;

  if (ns > os) {
    if (ns % os != 0 || ndim >= POLY_MAX_DIMS) return NULL;
    int rate = ns / os;
    PolyUOp *reshape_shape[POLY_MAX_DIMS];
    for (int axis = 0; axis < ndim - 1; axis++)
      reshape_shape[axis] = poly_uop_shape_dim(ctx, x, axis);
    PolyUOp *last = poly_uop_shape_dim(ctx, x, ndim - 1);
    PolyUOp *rate_uop = rangeify_index_const(ctx, rate);
    reshape_shape[ndim - 1] =
        last && rate_uop
            ? poly_uop2(ctx, POLY_OP_FLOORDIV, POLY_WEAKINT, last, rate_uop, poly_arg_none())
            : NULL;
    reshape_shape[ndim - 1] =
        reshape_shape[ndim - 1] ? poly_graph_rewrite(ctx, reshape_shape[ndim - 1], poly_symbolic())
                                : NULL;
    reshape_shape[ndim] = rate_uop;
    for (int axis = 0; axis <= ndim; axis++)
      if (!reshape_shape[axis]) return NULL;
    tmp = poly_uop_reshape_symbolic(ctx, tmp, reshape_shape, ndim + 1);
    if (!tmp) return NULL;

    PolyUOp *sum = NULL;
    for (int lane = 0; lane < rate; lane++) {
      PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
      for (int axis = 0; axis <= ndim; axis++) {
        starts[axis] = rangeify_index_const(ctx, 0);
        sizes[axis] = poly_uop_shape_dim(ctx, tmp, axis);
      }
      starts[ndim] = rangeify_index_const(ctx, lane);
      sizes[ndim] = rangeify_index_const(ctx, 1);
      PolyUOp *part = poly_uop_shrink_symbolic(ctx, tmp, starts, sizes, ndim + 1);
      part = part ? poly_uop_cast(ctx, part, new_uint) : NULL;
      PolyUOp *shift = rangeify_index_const(ctx, 8LL * lane * os);
      part = part && shift ? poly_uop_alu2(ctx, POLY_OP_SHL, part, shift) : NULL;
      sum = !part ? NULL : sum ? poly_uop_alu2(ctx, POLY_OP_ADD, sum, part) : part;
      if (!sum) return NULL;
    }
    PolyUOp *squeezed_shape[POLY_MAX_DIMS];
    for (int axis = 0; axis < ndim; axis++)
      squeezed_shape[axis] = poly_uop_shape_dim(ctx, sum, axis);
    sum = poly_uop_reshape_symbolic(ctx, sum, squeezed_shape, ndim);
    return sum ? poly_uop1(ctx, POLY_OP_BITCAST, bc->dtype, sum, poly_arg_none()) : NULL;
  }

  if (os % ns != 0) return NULL;
  int rate = os / ns;
  PolyUOp *parts[8];
  if (rate <= 0 || rate > (int)(sizeof(parts) / sizeof(parts[0]))) return NULL;
  for (int lane = 0; lane < rate; lane++) {
    PolyUOp *shift = rangeify_index_const(ctx, 8LL * lane * ns);
    parts[lane] = shift ? poly_uop_alu2(ctx, POLY_OP_SHR, tmp, shift) : NULL;
    if (!parts[lane]) return NULL;
  }
  PolyUOp *stacked = poly_uop_stack_axis(ctx, parts, rate, -1);
  if (!stacked || poly_uop_ndim(ctx, stacked) != ndim + 1) return NULL;
  PolyUOp *flattened_shape[POLY_MAX_DIMS];
  for (int axis = 0; axis < ndim - 1; axis++)
    flattened_shape[axis] = poly_uop_shape_dim(ctx, stacked, axis);
  PolyUOp *left = poly_uop_shape_dim(ctx, stacked, ndim - 1);
  PolyUOp *right = poly_uop_shape_dim(ctx, stacked, ndim);
  flattened_shape[ndim - 1] =
      left && right ? poly_uop2(ctx, POLY_OP_MUL, POLY_WEAKINT, left, right, poly_arg_none())
                    : NULL;
  flattened_shape[ndim - 1] =
      flattened_shape[ndim - 1]
          ? poly_graph_rewrite(ctx, flattened_shape[ndim - 1], poly_symbolic())
          : NULL;
  if (!flattened_shape[ndim - 1]) return NULL;
  PolyUOp *flattened = poly_uop_reshape_symbolic(ctx, stacked, flattened_shape, ndim);
  flattened = flattened ? poly_uop_cast(ctx, flattened, new_uint) : NULL;
  return flattened ? poly_uop1(ctx, POLY_OP_BITCAST, bc->dtype, flattened, poly_arg_none()) : NULL;
}

/* Current Tinygrad schedule/rangeify.py:earliest_rewrites. */
static PolyUOp *earliest_gettuple(PolyCtx *ctx, PolyUOp *g, const PolyBindings *bindings) {
  (void)ctx;
  (void)bindings;
  if (!g || g->op != POLY_OP_GETTUPLE || g->n_src != 1 || g->src[0]->op != POLY_OP_TUPLE ||
      g->arg.kind != POLY_ARG_INT || g->arg.i < 0 || g->arg.i >= g->src[0]->n_src)
    return NULL;
  return g->src[0]->src[g->arg.i];
}

static PolyUOp *earliest_allreduce(PolyCtx *ctx, PolyUOp *red, const PolyBindings *bindings) {
  (void)bindings;
  return poly_create_allreduce_function(ctx, red);
}

static PolyUOp *earliest_split_reduceop(
    PolyCtx *ctx,
    PolyUOp *reduce,
    const PolyBindings *bindings
) {
  (void)bindings;
  return reduce && reduce->n_src == 1 ? split_reduceop(ctx, reduce, reduce->src[0]) : NULL;
}

static PolyUOp *earliest_remove_passthrough(
    PolyCtx *ctx,
    PolyUOp *x,
    const PolyBindings *bindings
) {
  (void)ctx;
  (void)bindings;
  return x && x->n_src == 1 ? x->src[0] : NULL;
}

static PolyUOp *earliest_sink_bases(PolyCtx *ctx, PolyUOp *sink, const PolyBindings *bindings) {
  (void)bindings;
  if (!sink || sink->op != POLY_OP_SINK) return NULL;
  PolyUOp *inline_src[16];
  PolyUOp **src =
      sink->n_src <= 16 ? inline_src : poly_compiler_malloc((size_t)sink->n_src * sizeof(*src));
  if (!src) return NULL;
  bool changed = false;
  for (int i = 0; i < sink->n_src; i++) {
    src[i] = poly_uop_unsharded_base(sink->src[i]);
    changed |= src[i] != sink->src[i];
  }
  PolyUOp *ret = changed ? rangeify_clone_preserving_metadata(ctx, sink, src, sink->n_src) : NULL;
  if (src != inline_src) free(src);
  return ret;
}

static PolyUOp *copy_target_device(PolyCtx *ctx, PolyUOp *copy) {
  if (!copy || copy->op != POLY_OP_COPY || copy->n_src != 1) return NULL;
  if (copy->arg.kind == POLY_ARG_STRING) return poly_device_uop_from_name(ctx, copy->arg.str);
  if (copy->arg.kind == POLY_ARG_STRING_TUPLE)
    return poly_device_uop_from_names(ctx, copy->arg.string_tuple.vals, copy->arg.string_tuple.n);
  return NULL;
}

static PolyUOp *earliest_copy_movement(PolyCtx *ctx, PolyUOp *copy, const PolyBindings *bindings) {
  (void)bindings;
  if (!copy || copy->op != POLY_OP_COPY || copy->n_src != 1 ||
      !poly_opset_has(POLY_GROUP_MOVEMENT, copy->src[0]->op))
    return NULL;
  PolyUOp *movement = copy->src[0];
  PolyUOp *base = poly_uop_unsharded_base(movement);
  PolyShape shape = poly_uop_max_shape_cached(ctx, movement);
  PolyShape base_shape = poly_uop_max_shape_cached(ctx, base);
  int64_t numel = shape.ndim >= 0 ? poly_shape_numel(shape) : -1;
  int64_t base_numel = base_shape.ndim >= 0 ? poly_shape_numel(base_shape) : -1;
  int64_t view_offset = 0;
  bool contiguous_view = poly_uop_contiguous_view_offset(ctx, movement, &view_offset) == 0;
  if (numel < 0 || base_numel < 0 || (numel == base_numel && contiguous_view)) return NULL;
  PolyUOp *contiguous = poly_uop_contiguous(ctx, movement);
  PolyUOp *src[] = {contiguous};
  return contiguous ? rangeify_clone_preserving_metadata(ctx, copy, src, 1) : NULL;
}

static PolyUOp *earliest_copy_same_device(
    PolyCtx *ctx,
    PolyUOp *copy,
    const PolyBindings *bindings
) {
  (void)bindings;
  PolyUOp *device = copy_target_device(ctx, copy);
  PolyUOp *source_device =
      copy && copy->n_src == 1 ? poly_uop_device_uop_cached(ctx, copy->src[0], NULL) : NULL;
  return device && source_device == device ? copy->src[0] : NULL;
}

static PolyUOp *earliest_copy_reshape(PolyCtx *ctx, PolyUOp *copy, const PolyBindings *bindings) {
  (void)bindings;
  if (!copy || copy->op != POLY_OP_COPY || copy->n_src != 1 ||
      copy->src[0]->op != POLY_OP_RESHAPE || copy->src[0]->n_src < 2)
    return NULL;
  PolyUOp *reshape = copy->src[0];
  PolyUOp *device = copy_target_device(ctx, copy);
  PolyUOp *inner = device ? poly_uop_copy_to_device(ctx, reshape->src[0], device) : NULL;
  PolyUOp *src[] = {inner, reshape->src[1]};
  return inner ? rangeify_clone_preserving_metadata(ctx, reshape, src, 2) : NULL;
}

static PolyUOp *earliest_store_reshape(PolyCtx *ctx, PolyUOp *store, const PolyBindings *bindings) {
  (void)bindings;
  if (!store || store->op != POLY_OP_STORE || store->n_src != 2 ||
      store->src[0]->op != POLY_OP_RESHAPE || store->src[1]->op != POLY_OP_RESHAPE ||
      store->src[0]->n_src < 1 || store->src[1]->n_src < 1)
    return NULL;
  PolyShape dst = poly_uop_max_shape_cached(ctx, store->src[0]->src[0]);
  PolyShape src = poly_uop_max_shape_cached(ctx, store->src[1]->src[0]);
  return dst.ndim >= 0 && poly_shape_eq(dst, src)
             ? poly_uop_store_val(ctx, store->src[0]->src[0], store->src[1]->src[0])
             : NULL;
}

static PolyUOp *earliest_dedup_store(PolyCtx *ctx, PolyUOp *outer, const PolyBindings *bindings) {
  (void)ctx;
  (void)bindings;
  if (!outer || outer->op != POLY_OP_AFTER || outer->n_src != 2 ||
      outer->src[0]->op != POLY_OP_AFTER || outer->src[0]->n_src != 2 ||
      outer->src[1]->op != POLY_OP_STORE || outer->src[1]->n_src != 2)
    return NULL;
  PolyUOp *inner = outer->src[0];
  PolyUOp *first = inner->src[1];
  PolyUOp *second = outer->src[1];
  if (first->op != POLY_OP_STORE || first->n_src != 2 || inner->src[0] != first->src[0] ||
      inner != second->src[0] || first->src[1] != second->src[1])
    return NULL;
  return inner;
}

static PolyUOp *earliest_remove_nested_store(
    PolyCtx *ctx,
    PolyUOp *after,
    const PolyBindings *bindings
) {
  (void)ctx;
  (void)bindings;
  if (!after || after->op != POLY_OP_AFTER || after->n_src != 2 ||
      after->src[1]->op != POLY_OP_STORE || after->src[1]->n_src != 2 ||
      after->src[1]->src[1]->op != POLY_OP_AFTER || after->src[1]->src[1]->n_src != 2)
    return NULL;
  PolyUOp *buf = after->src[0];
  PolyUOp *outer_store = after->src[1];
  PolyUOp *inner = outer_store->src[1];
  PolyUOp *inner_store = inner->src[1];
  return inner_store->op == POLY_OP_STORE && inner_store->n_src == 2 &&
                 outer_store->src[0] == buf && inner->src[0] == buf && inner_store->src[0] == buf
             ? inner
             : NULL;
}

static PolyUOp *reshape_like(PolyCtx *ctx, PolyUOp *u, PolyUOp *source) {
  int ndim = poly_uop_ndim(ctx, source);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  PolyShape target = poly_uop_max_shape_cached(ctx, source);
  PolyUOp *dims[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    dims[i] = poly_uop_shape_dim(ctx, source, i);
    if (!dims[i] && target.dims)
      dims[i] = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(target.dims[i]));
    if (!dims[i]) return NULL;
  }
  return poly_uop_reshape_symbolic(ctx, u, dims, ndim);
}

/* v0.15 prepare.py moves the reshape before the inverse bitcast. Otherwise
 * indexing a shape-changing BITCAST as a destination loses the byte lanes. */
static PolyUOp *earliest_reshape_bitcast(
    PolyCtx *ctx,
    PolyUOp *store,
    const PolyBindings *bindings
) {
  (void)bindings;
  PolyUOp *dst = store->src[0];
  if (!dst->n_src || poly_uop_base(dst)->op != POLY_OP_BITCAST) return NULL;
  PolyUOp *value = reshape_like(ctx, store->src[1], dst->src[0]);
  return value ? poly_uop_store_val(ctx, dst->src[0], value) : NULL;
}

static PolyUOp *earliest_store_bitcast(PolyCtx *ctx, PolyUOp *store, const PolyBindings *bindings) {
  (void)bindings;
  if (!store || store->op != POLY_OP_STORE || store->n_src != 2 ||
      store->src[0]->op != POLY_OP_BITCAST || store->src[0]->n_src != 1)
    return NULL;
  PolyUOp *target = store->src[0]->src[0];
  PolyUOp *value =
      poly_uop1(ctx, POLY_OP_BITCAST, target->dtype, store->src[1], poly_arg_dtype(target->dtype));
  return value ? poly_uop_store_val(ctx, target, value) : NULL;
}

static PolyUOp *earliest_expand_bitcast(PolyCtx *ctx, PolyUOp *bc, const PolyBindings *bindings) {
  (void)bindings;
  return poly_expand_bitcast(ctx, bc);
}

static PolyUOp *earliest_zero_reduce(PolyCtx *ctx, PolyUOp *reduce, const PolyBindings *bindings) {
  (void)bindings;
  if (!reduce || reduce->op != POLY_OP_REDUCE || reduce->n_src != 1 ||
      reduce->arg.kind != POLY_ARG_REDUCE)
    return NULL;
  PolyShape input = poly_uop_max_shape_cached(ctx, reduce->src[0]);
  PolyShape output = poly_uop_max_shape_cached(ctx, reduce);
  bool input_zero = false, output_zero = false;
  for (int i = 0; i < input.ndim; i++)
    input_zero |= input.dims[i] == 0;
  for (int i = 0; i < output.ndim; i++)
    output_zero |= output.dims[i] == 0;
  if (!input_zero || output_zero) return NULL;
  PolyUOp *identity = poly_uop_identity_element(ctx, reduce->arg.reduce.op, reduce->dtype);
  return identity ? poly_uop_const_like(ctx, reduce, identity->arg) : NULL;
}

static PolyUOp *earliest_zero_shape(PolyCtx *ctx, PolyUOp *x, const PolyBindings *bindings) {
  (void)bindings;
  if (!x || x->op == POLY_OP_SINK) return NULL;
  PolyShape shape = poly_uop_max_shape_cached(ctx, x);
  bool has_zero = false;
  for (int i = 0; i < shape.ndim; i++)
    has_zero |= shape.dims[i] == 0;
  if (!has_zero) return NULL;
  PolyArg zero = poly_dtype_is_float(x->dtype)  ? poly_arg_float(0.0)
                 : poly_dtype_is_bool(x->dtype) ? poly_arg_bool(false)
                                                : poly_arg_int(0);
  PolyUOp *ret = poly_uop_const_like(ctx, x, zero);
  return ret && (x->tag != 0 || x->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(
                   ctx, ret->op, ret->dtype, ret->src, ret->n_src, ret->arg, x->tag, x->tag_arg
               )
             : ret;
}

static _Thread_local PolyPatternMatcher *g_earliest_rewrites = NULL;
static PolyPatternMatcher *earliest_rewrites(void) {
  if (g_earliest_rewrites) return g_earliest_rewrites;
  PolyOpSet passthrough = poly_opset_add(
      poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_DETACH), POLY_OP_CONTIGUOUS_BACKWARD
  );
  PolyNamedRule rules[] = {
      POLY_RULE(poly_upat_op(POLY_OP_FUNCTION, NULL, 0, "c"), resolve_function_match),
      POLY_RULE(poly_upat_op(POLY_OP_GETTUPLE, NULL, 0, "g"), earliest_gettuple),
      POLY_RULE(poly_upat_op(POLY_OP_ALLREDUCE, NULL, 0, "red"), earliest_allreduce),
      POLY_RULE(poly_upat_op(POLY_OP_REDUCE, NULL, 0, "reduce"), earliest_split_reduceop),
      POLY_RULE(poly_upat_ops(passthrough, NULL, 0, "x"), earliest_remove_passthrough),
      POLY_RULE(
          poly_upat_allow_any_len(poly_upat_op(POLY_OP_SINK, NULL, 0, "x")), earliest_sink_bases
      ),
      POLY_RULE(poly_upat_op(POLY_OP_COPY, NULL, 0, "copy"), earliest_copy_movement),
      POLY_RULE(poly_upat_op(POLY_OP_COPY, NULL, 0, "copy"), earliest_copy_same_device),
      POLY_RULE(poly_upat_op(POLY_OP_COPY, NULL, 0, "copy"), earliest_copy_reshape),
      POLY_RULE(poly_upat_op(POLY_OP_STORE, NULL, 0, "store"), earliest_store_reshape),
      POLY_RULE(poly_upat_op(POLY_OP_AFTER, NULL, 0, "after"), earliest_dedup_store),
      POLY_RULE(poly_upat_op(POLY_OP_AFTER, NULL, 0, "after"), earliest_remove_nested_store),
      POLY_RULE(poly_upat_op(POLY_OP_STORE, NULL, 0, "store"), earliest_store_bitcast),
      POLY_RULE(
          poly_upat_op(
              POLY_OP_STORE,
              (PolyUPat *[]){poly_upat_op(POLY_OP_RESHAPE, NULL, 0, NULL), poly_upat_any("value")},
              2, NULL
          ),
          earliest_reshape_bitcast
      ),
      POLY_RULE(poly_upat_op(POLY_OP_BITCAST, NULL, 0, "bc"), earliest_expand_bitcast),
      POLY_RULE(poly_upat_op(POLY_OP_REDUCE, NULL, 0, "reduce"), earliest_zero_reduce),
      POLY_RULE(poly_upat_any("x"), earliest_zero_shape),
  };
  PolyPatternMatcher *specific = poly_pm_new_named(rules, (int)(sizeof(rules) / sizeof(rules[0])));
  PolyPatternMatcher *mops_cleanup = poly_pm_concat(poly_pm_mops(), poly_mop_cleanup());
  PolyPatternMatcher *combined = poly_pm_concat(mops_cleanup, specific);
  g_earliest_rewrites = poly_pm_thread_cache_scoped(&g_earliest_rewrites, combined);
  poly_pm_destroy(mops_cleanup);
  poly_pm_destroy(specific);
  return g_earliest_rewrites;
}

/* Current tinygrad schedule/rangeify.py:earliest_rewrites. */
static PolyUOp *apply_earliest_rewrites(
    PolyCtx *ctx,
    PolyUOp *sink,
    PolyPartitionState *partition
) {
  /* Bottom-up matching sees a reduction again when its sources change.
   * Defer the private proof until that rewrite has stabilized. Resolve
   * each surviving reduction independently, before assigning any ranges. */
  EarlyReductions state = {.defer = true, .partition = partition};
  PolyPatternMatcher *pm = earliest_rewrites();
  PolyUOp *normalized = poly_graph_rewrite_ctx_ex2(ctx, sink, pm, &state, true, false);
  if (!normalized || !state.pending) return normalized;
  state.defer = false;
  return poly_graph_rewrite_ctx_ex2(ctx, normalized, pm, &state, true, false);
}

PolyUOp *poly_apply_earliest_rewrites(PolyCtx *ctx, PolyUOp *sink) {
  PolyPartitionState partition = poly_partition_state(ctx);
  return apply_earliest_rewrites(ctx, sink, &partition);
}

static bool rangeify_always_run(PolyUOp *u) {
  return u && (poly_uop_is_contiguous(u) || u->op == POLY_OP_NOOP);
}

/* Current Tinygrad schedule/rangeify.py:cleanup_dead_axes. */
static PolyUOp *cleanup_dead_axes(PolyCtx *ctx, PolyUOp *stage, const PolyBindings *bindings) {
  (void)bindings;
  if (!stage || stage->op != POLY_OP_STAGE || stage->n_src < 1 ||
      !poly_bufferize_arg_removable(stage->arg) || rangeify_always_run(stage->src[0]) ||
      stage->src[0]->op == POLY_OP_AFTER)
    return NULL;
  int n_axes = stage->n_src - 1;
  PolyShape shape = poly_uop_max_shape_cached(ctx, stage);
  if (n_axes < 0 || n_axes > POLY_MAX_DIMS || shape.ndim != n_axes) return NULL;

  PolyUOp *src[POLY_MAX_DIMS + 1];
  int64_t reshape[POLY_MAX_DIMS];
  int n_live = 0;
  bool hit = false;
  src[0] = stage->src[0];
  for (int i = 0; i < n_axes; i++) {
    PolyUOp *range = stage->src[i + 1];
    if (range->op == POLY_OP_RANGE && (range->n_src != 1 || range->src[0]->op != POLY_OP_CONST))
      return NULL;
    bool dead = range->op == POLY_OP_CONST ||
                (range->op == POLY_OP_RANGE && !poly_uop_in_ranges(ctx, stage->src[0], range));
    reshape[i] = dead ? 1 : shape.dims[i];
    if (dead)
      hit = true;
    else
      src[++n_live] = range;
  }
  if (!hit) return NULL;
  PolyUOp *trimmed = poly_uop_tagged_arg(
      ctx, stage->op, stage->dtype, src, n_live + 1, stage->arg, stage->tag, stage->tag_arg
  );
  PolyUOp *reshaped = trimmed ? poly_uop_reshape(ctx, trimmed, reshape, n_axes) : NULL;
  return reshaped ? poly_uop_expand(ctx, reshaped, shape.dims, shape.ndim) : NULL;
}

/* Current Tinygrad schedule/rangeify.py:remove_noop_bufferize. */
static PolyUOp *remove_noop_bufferize(PolyCtx *ctx, PolyUOp *stage, const PolyBindings *bindings) {
  (void)bindings;
  if (!stage || stage->op != POLY_OP_STAGE || stage->n_src < 1) return NULL;
  PolyUOp *index = stage->src[0];
  if (index && index->op == POLY_OP_NOOP && index->n_src == 1) index = index->src[0];
  if (!index || index->op != POLY_OP_INDEX || index->n_src != stage->n_src) return NULL;
  for (int i = 1; i < stage->n_src; i++)
    if (index->src[i] != stage->src[i]) return NULL;
  PolyShape shape = poly_uop_max_shape_cached(ctx, stage);
  if (shape.ndim == 0) return index->src[0];
  if (shape.ndim < 0 || shape.ndim > POLY_MAX_DIMS) return NULL;
  /* A required STAGE feeds a dense argument. Equal indices can still
   * select disjoint rows, e.g. (B, T, D)[:, :1, :] for B > 1. */
  int64_t bounds[POLY_MAX_DIMS][2];
  bool rows = false;
  for (int i = 0; i < shape.ndim; i++) {
    if (rows && !poly_bufferize_arg_removable(stage->arg) &&
        poly_uop_shape_dim(ctx, stage, i) != poly_uop_shape_dim(ctx, index->src[0], i))
      return NULL;
    rows |= shape.dims[i] > 1;
    bounds[i][0] = 0;
    bounds[i][1] = shape.dims[i];
  }
  return poly_uop_shrink(ctx, index->src[0], bounds, shape.ndim);
}

static PolyUOp *fold_const_buffer(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  if (root->op == POLY_OP_STAGE && root->n_src > 0 && root->src[0]->op == POLY_OP_CONST)
    return poly_uop_const_like(ctx, root, root->src[0]->arg);
  if (root->op == POLY_OP_INDEX && root->n_src > 0 && root->src[0]->op == POLY_OP_CONST)
    return root->src[0];
  if (root->op == POLY_OP_NOOP && root->n_src == 1 && root->src[0]->op == POLY_OP_CONST)
    return root->src[0];
  return NULL;
}

/* Current Tinygrad schedule/rangeify.py:after_all_invalid.  INDEX(AFTER)
 * is invalid only when every effect stores Invalid across the whole same
 * buffer; partial, padded, expanded, or foreign-buffer stores stay explicit. */
static bool after_all_invalid(PolyCtx *ctx, PolyUOp *after) {
  if (!ctx || !after || after->op != POLY_OP_AFTER || after->n_src < 1) return false;
  PolyUOp *buf = poly_uop_buf_uop(ctx, after->src[0]);
  if (!buf) return false;

  for (int i = 1; i < after->n_src; i++) {
    PolyUOp *end = after->src[i];
    if (!end || end->op != POLY_OP_END || end->n_src < 1) return false;
    PolyUOp *store = end->src[0];
    PolyUOp *value_base = store && store->n_src == 2 ? poly_uop_base(store->src[1]) : NULL;
    if (!store || store->op != POLY_OP_STORE || store->n_src != 2 || !value_base ||
        value_base->op != POLY_OP_CONST || value_base->arg.kind != POLY_ARG_INVALID ||
        poly_uop_buf_uop(ctx, store->src[0]) != buf)
      return false;

    PolyUOp *ended_numel = rangeify_index_const(ctx, 1);
    for (int r = 1; r < end->n_src; r++) {
      PolyUOp *range = end->src[r];
      if (!range || range->op != POLY_OP_RANGE || range->n_src < 1 ||
          !poly_uop_in_ranges(ctx, store->src[0], range))
        return false;
      ended_numel = poly_uop_binop(ctx, POLY_OP_MUL, ended_numel, range->src[0]);
      if (!ended_numel) return false;
    }

    int ndim = poly_uop_ndim(ctx, buf);
    if (ndim < 0 || ndim > POLY_MAX_DIMS) return false;
    PolyUOp *buf_numel = rangeify_index_const(ctx, 1);
    for (int axis = 0; axis < ndim; axis++) {
      PolyUOp *dim = poly_uop_shape_dim(ctx, buf, axis);
      buf_numel = dim ? poly_uop_binop(ctx, POLY_OP_MUL, buf_numel, dim) : NULL;
      if (!buf_numel) return false;
    }
    PolyUOp *same_numel = poly_uop_binop(ctx, POLY_OP_CMPEQ, ended_numel, buf_numel);
    if (!same_numel || poly_uop_resolve(ctx, same_numel, 0) != 1) return false;
  }
  return true;
}

static PolyUOp *index_after_all_invalid(
    PolyCtx *ctx,
    PolyUOp *index,
    const PolyBindings *bindings
) {
  (void)bindings;
  if (!index || index->op != POLY_OP_INDEX || index->n_src < 1 || !index->src[0] ||
      index->src[0]->op != POLY_OP_AFTER || !after_all_invalid(ctx, index->src[0]))
    return NULL;
  return poly_uop_const_like(ctx, index, poly_arg_invalid());
}

/* Current pm_const_buffer_folding removes a deviceless replicated MSTACK
 * from INDEX because every device lane contains the same value. */
static PolyUOp *index_deviceless_mstack(
    PolyCtx *ctx,
    PolyUOp *index,
    const PolyBindings *bindings
) {
  (void)bindings;
  if (!index || index->op != POLY_OP_INDEX || index->n_src < 1 || !index->src[0] ||
      index->src[0]->op != POLY_OP_MSTACK || index->src[0]->n_src < 1)
    return NULL;
  PolyUOp *stack = index->src[0];
  PolyUOp *value = stack->src[0];
  for (int i = 1; i < stack->n_src; i++)
    if (stack->src[i] != value) return NULL;
  PolyUOp *device;
  if (!poly_uop_try_device(ctx, value, &device) || device) return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)index->n_src * sizeof(*src));
  if (!src) return NULL;
  src[0] = value;
  for (int i = 1; i < index->n_src; i++)
    src[i] = index->src[i];
  PolyUOp *ret = poly_uop_replace_src(ctx, index, src);
  free(src);
  return ret;
}

static _Thread_local PolyPatternMatcher *g_pm_const_buffer_folding = NULL;
PolyPatternMatcher *poly_pm_const_buffer_folding(void) {
  if (g_pm_const_buffer_folding) return g_pm_const_buffer_folding;
  PolyRule rules[] = {
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STAGE, NULL, 0, "stage")), cleanup_dead_axes},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STAGE, NULL, 0, "stage")),
       remove_noop_bufferize},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STAGE, NULL, 0, "stage")), fold_const_buffer},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_INDEX, NULL, 0, "index")), fold_const_buffer},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_INDEX, NULL, 0, "index")),
       index_after_all_invalid},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_NOOP, NULL, 0, "noop")), fold_const_buffer},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_INDEX, NULL, 0, "index")),
       index_deviceless_mstack},
  };
  PolyPatternMatcher *local = poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0])));
  g_pm_const_buffer_folding = poly_pm_thread_cache_scoped(
      &g_pm_const_buffer_folding, poly_pm_concat(poly_pm_mops(), local)
  );
  poly_pm_destroy(local);
  return g_pm_const_buffer_folding;
}

/* pm_remove_bufferize helpers */

/* Current Tinygrad rangeify.py:remove_bufferize uses these three lists while
 * its nested red_gate walks the candidate value graph. */
enum { REMOVE_BUFFERIZE_MAX_ACCESSED = 3 };

typedef struct {
  PolyUOp **accessed_buffers;
  int n_accessed_buffers;
  int accessed_buffers_cap;
  PolyUOp **indexes;
  int n_indexes;
  int indexes_cap;
  PolyUOp **reduces;
  int n_reduces;
  int reduces_cap;
} RemoveBufferizeInfo;

static void remove_bufferize_info_destroy(RemoveBufferizeInfo *info) {
  free(info->accessed_buffers);
  free(info->indexes);
  free(info->reduces);
  memset(info, 0, sizeof(*info));
}

static bool remove_bufferize_info_add(
    PolyUOp ***items,
    int *count,
    int *cap,
    PolyUOp *u,
    bool dedup
) {
  if (dedup)
    for (int i = 0; i < *count; i++)
      if ((*items)[i] == u) return true;
  if (*count == *cap) {
    int next_cap = *cap ? *cap * 2 : 16;
    PolyUOp **next = poly_compiler_realloc(*items, (size_t)next_cap * sizeof(*next));
    if (!next) return false;
    *items = next;
    *cap = next_cap;
  }
  (*items)[(*count)++] = u;
  return true;
}

/* C traversal for Tinygrad 2026-08-22/a9069c177a9d
 * schedule/rangeify.py:remove_bufferize.red_gate. */
static bool remove_bufferize_collect(PolyCtx *ctx, PolyUOp *root, RemoveBufferizeInfo *info) {
  memset(info, 0, sizeof(*info));

  int cap = 64;
  PolyUOp **stack = poly_compiler_malloc(cap * sizeof(PolyUOp *));
  if (!stack) return false;
  int top = 0;

  PolyMap *visited = poly_map_new(64);
  if (!visited) {
    if (visited) poly_map_destroy(visited);
    free(stack);
    return false;
  }

  stack[top++] = root;
  while (top > 0) {
    PolyUOp *u = stack[--top];
    if (rmap_get(visited, u)) continue;
    rmap_set(visited, u, u);

    PolyUOp *access_identity = NULL;
    if (u->op == POLY_OP_AFTER) {
      access_identity = poly_uop_buf_uop(ctx, u);
      if (access_identity && !remove_bufferize_info_add(
                                 &info->accessed_buffers, &info->n_accessed_buffers,
                                 &info->accessed_buffers_cap, access_identity, true
                             ))
        goto fail;
      continue;
    }
    if ((u->op == POLY_OP_STAGE && poly_bufferize_arg_addrspace(u->arg) == POLY_ADDR_GLOBAL) ||
        u->op == POLY_OP_MSTACK) {
      access_identity = u;
      if (!remove_bufferize_info_add(
              &info->accessed_buffers, &info->n_accessed_buffers, &info->accessed_buffers_cap,
              access_identity, true
          ))
        goto fail;
      continue;
    }
    if (u->op == POLY_OP_STORE) continue;
    if (u->op == POLY_OP_PARAM) {
      if (!remove_bufferize_info_add(
              &info->accessed_buffers, &info->n_accessed_buffers, &info->accessed_buffers_cap, u,
              true
          ))
        goto fail;
    }
    if (u->op == POLY_OP_INDEX &&
        !remove_bufferize_info_add(&info->indexes, &info->n_indexes, &info->indexes_cap, u, false))
      goto fail;
    if (u->op == POLY_OP_REDUCE &&
        !remove_bufferize_info_add(&info->reduces, &info->n_reduces, &info->reduces_cap, u, false))
      goto fail;

    /* Push sources in reverse order for consistent DFS ordering. */
    for (int i = u->n_src - 1; i >= 0; i--) {
      PolyUOp *src = u->src[i];
      if (!rmap_get(visited, src)) {
        if (top >= cap) {
          cap *= 2;
          void *tmp = poly_compiler_realloc(stack, cap * sizeof(PolyUOp *));
          if (!tmp) goto fail;
          stack = tmp;
        }
        stack[top++] = src;
      }
    }
  }

  free(stack);
  poly_map_destroy(visited);
  return true;

fail:
  free(stack);
  poly_map_destroy(visited);
  remove_bufferize_info_destroy(info);
  return false;
}

/* C loop for Tinygrad 2026-08-22/a9069c177a9d rangeify.py:275:
 * any(r.arg[-1] == AxisType.REDUCE for r in replacement.ranges). */
static bool has_reduce_range(PolyCtx *ctx, PolyUOp *replacement) {
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, replacement, &n_topo);
  if (!topo) return false;
  bool found = false;
  for (int i = 0; i < n_topo && !found; i++)
    found = topo[i]->op == POLY_OP_RANGE &&
            poly_range_axis_type(topo[i]->arg) == POLY_AXIS_REDUCE &&
            poly_uop_in_ranges(ctx, replacement, topo[i]);
  poly_uop_toposort_free(topo);
  return found;
}

static bool range_is_local_index_dependency(
    PolyCtx *ctx,
    PolyUOp *range,
    const RemoveBufferizeInfo *info
) {
  for (int i = 0; i < info->n_indexes; i++) {
    PolyUOp *index = info->indexes[i];
    if (index->n_src < 2 || index->src[0]->op != POLY_OP_STAGE ||
        poly_bufferize_arg_addrspace(index->src[0]->arg) != POLY_ADDR_LOCAL)
      continue;
    for (int j = 1; j < index->n_src; j++)
      if (poly_uop_in_ranges(ctx, index->src[j], range)) return true;
  }
  return false;
}

/* C mechanics for Tinygrad 2026-08-22/a9069c177a9d rangeify.py:216-218 and
 * UOp.substitute(..., extra_pm=pm_gate_substitute): rebuild only nodes whose
 * active ranges contain a substitution key. Closed END/effect regions remain
 * byte-for-byte unchanged. */
static bool substitute_active_ranges(
    PolyCtx *ctx,
    PolyUOp *root,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    PolyUOp **out
) {
  if (!ctx || !root || !from || !to || n <= 0 || !out) return false;
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, root, &n_topo, NULL, false);
  PolyMap *memo = poly_map_new(n_topo < 16 ? 16 : (uint32_t)n_topo);
  if (!topo || !memo) {
    poly_uop_toposort_free(topo);
    if (memo) poly_map_destroy(memo);
    return false;
  }

  bool ok = true;
  for (int i = 0; i < n_topo && ok; i++) {
    PolyUOp *u = topo[i];
    PolyUOp *result = NULL;
    for (int j = 0; j < n; j++)
      if (u == from[j]) {
        result = to[j];
        break;
      }

    bool active = result != NULL;
    for (int j = 0; j < n && !active; j++)
      active = poly_uop_in_ranges(ctx, u, from[j]);
    if (!active) {
      rmap_set(memo, u, u);
      continue;
    }
    if (!result) {
      PolyUOp *src_stack[16];
      PolyUOp **src =
          u->n_src > 16 ? poly_compiler_malloc((size_t)u->n_src * sizeof(*src)) : src_stack;
      if (!src) {
        ok = false;
        break;
      }
      bool changed = false;
      for (int j = 0; j < u->n_src; j++) {
        /* UOp.substitute defaults enter_calls=False. */
        bool opaque_body = j == 0 && (u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION);
        PolyUOp *mapped = opaque_body ? u->src[j] : rmap_get(memo, u->src[j]);
        src[j] = mapped ? mapped : u->src[j];
        changed |= src[j] != u->src[j];
      }
      if (changed) {
        /* PG-DIV-010: fusion can substitute padded indexes into an operation
         * that originally had only valid ranges. Guard before discarding STAGE. */
        if (u->n_src == 2 && poly_dtype_is_int(u->dtype) &&
            (u->op == POLY_OP_IDIV || u->op == POLY_OP_MOD || u->op == POLY_OP_FLOORDIV ||
             u->op == POLY_OP_FLOORMOD)) {
          for (int j = 0; j < n; j++) {
            if (!poly_uop_in_ranges(ctx, u, from[j])) continue;
            src[1] = poly_guard_padded_divisor(ctx, src[1], &to[j], 1);
            if (!src[1]) break;
          }
          if (!src[1]) {
            if (src != src_stack) free(src);
            ok = false;
            break;
          }
        }
        PolyDType dtype = poly_uop_rebuild_dtype(u, src);
        PolyArg arg =
            (u->op == POLY_OP_CAST || u->op == POLY_OP_BITCAST) ? poly_arg_dtype(dtype) : u->arg;
        result =
            (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
                ? poly_uop_tagged_arg(ctx, u->op, dtype, src, u->n_src, arg, u->tag, u->tag_arg)
                : poly_uop(ctx, u->op, dtype, src, u->n_src, arg);
      } else {
        result = u;
      }
      if (src != src_stack) free(src);
    }
    if (!result) {
      ok = false;
      break;
    }
    rmap_set(memo, u, result);
  }

  *out = ok ? rmap_get(memo, root) : NULL;
  ok = ok && *out;
  poly_map_destroy(memo);
  poly_uop_toposort_free(topo);
  return ok;
}

typedef struct {
  PolyUOp *after;
  bool safe;
} DeadStageRead;

/* A dead read need not evaluate pure values, but AFTER owns effects that may
 * not have been hoisted. Stop at that boundary, preserving its exact identity.
 * Unknown operations retain STAGE rather than being assumed effect-free. */
static bool dead_stage_read_gate(PolyUOp *u, void *opaque) {
  DeadStageRead *info = opaque;
  if (u->op == POLY_OP_AFTER) {
    if (info->after && info->after != u) info->safe = false;
    info->after = u;
    return false;
  }
  if (poly_opset_has(POLY_GROUP_ALU, u->op) || poly_opset_has(POLY_GROUP_MOVEMENT, u->op))
    return true;
  switch (u->op) {
  case POLY_OP_CONST:
  case POLY_OP_RANGE:
  case POLY_OP_PARAM:
  case POLY_OP_BUFFER:
  case POLY_OP_DEVICE:
  case POLY_OP_UNIQUE:
  case POLY_OP_INDEX:
  case POLY_OP_LOAD:
  case POLY_OP_CAST:
  case POLY_OP_BITCAST:
  case POLY_OP_REDUCE:
  case POLY_OP_STACK:
    return true;
  default:
    info->safe = false;
    return false;
  }
}

static bool dead_stage_coordinate_is_invalid(PolyUOp *u) {
  /* These views preserve every value. PAD can introduce valid zero indices,
   * so peeling arbitrary movement ops with poly_uop_base is not sufficient. */
  while (u && u->n_src > 0 &&
         (u->op == POLY_OP_RESHAPE || u->op == POLY_OP_EXPAND || u->op == POLY_OP_PERMUTE ||
          u->op == POLY_OP_FLIP || u->op == POLY_OP_SHRINK))
    u = u->src[0];
  return u && u->op == POLY_OP_CONST && u->arg.kind == POLY_ARG_INVALID;
}

/* PG-DIV-074: Invalid is a coordinate, not the value of a masked read. Bare
 * Invalid can erase STORE or contaminate enclosing ALU; a dead read yields
 * typed zero. Preserve a supported closed AFTER through an invalid load so
 * scheduling still sees its effects and codegen supplies the zero value. */
static PolyUOp *remove_dead_stage_read(PolyCtx *ctx, PolyUOp *index) {
  PolyUOp *stage = index->src[0];
  DeadStageRead info = {.safe = true};
  /* The replacement discards coordinates too. Their AFTER dependencies have
   * the same ownership as those in the staged value, even on a dead read. */
  for (int root = 0; root < index->n_src; root++) {
    PolyUOp *value = root ? index->src[root] : stage->src[0];
    int n = 0;
    PolyUOp **topo =
        poly_uop_toposort_ex_user_alloc(ctx, value, &n, dead_stage_read_gate, &info, false);
    if (!topo) return NULL;
    poly_uop_toposort_free(topo);
    if (!info.safe) return NULL;
  }

  PolyUOp *ret;
  if (!info.after) {
    ret = poly_uop_const_like_int(ctx, index, 0);
  } else {
    PolyUOp *after = info.after;
    if (after->n_src < 2 ||
        (after->src[0]->op != POLY_OP_PARAM && after->src[0]->op != POLY_OP_BUFFER) ||
        poly_uop_ndim(ctx, after) != 1 || after_all_invalid(ctx, after))
      return NULL;
    PolyUOp *invalid = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_invalid());
    ret = invalid ? poly_uop_index(ctx, after, &invalid, 1) : NULL;
    ret = ret ? poly_uop_cast(ctx, ret, index->dtype) : NULL;
    int ndim = poly_uop_ndim(ctx, index);
    if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
    PolyUOp *dims[POLY_MAX_DIMS];
    for (int i = 0; i < ndim; i++)
      if (!(dims[i] = poly_uop_shape_dim(ctx, index, i))) return NULL;
    if (ret && ndim) ret = poly_uop_expand_symbolic(ctx, ret, dims, ndim);
  }
  /* Removing a binder must not expose any of its private active ranges,
   * including ranges used by an incompletely closed effect or result shape. */
  if (!ret) return NULL;
  int n_active = 0;
  PolyUOp *const *active = poly_uop_ranges_view(ctx, ret, &n_active);
  if (n_active < 0) return NULL;
  for (int i = 1; i < stage->n_src; i++)
    for (int j = 0; j < n_active; j++)
      if (stage->src[i] == active[j]) return NULL;
  return ret;
}

/* Current Tinygrad 2026-08-22/a9069c177a9d
 * schedule/rangeify.py:remove_bufferize. */
static PolyUOp *remove_bufferize(PolyCtx *ctx, PolyUOp *index, const PolyBindings *bindings) {
  (void)bindings;
  if (!index || index->op != POLY_OP_INDEX || index->n_src < 1 || !index->src[0] ||
      index->src[0]->op != POLY_OP_STAGE)
    return NULL;
  PolyUOp *stage = index->src[0];
  if (stage->n_src != index->n_src) return NULL;
  for (int i = 1; i < stage->n_src; i++)
    if (stage->src[i]->op != POLY_OP_RANGE && stage->src[i]->op != POLY_OP_CONST) return NULL;
  PolyUOp *value = stage->src[0];
  if (rangeify_always_run(value) || !poly_bufferize_arg_removable(stage->arg)) return NULL;

  /* Check every coordinate, even a size-one CONST axis, before either PCONTIG
   * substitution path. Skipping Invalid while removing STAGE leaks its range. */
  for (int i = 1; i < index->n_src; i++)
    if (dead_stage_coordinate_is_invalid(index->src[i])) return remove_dead_stage_read(ctx, index);

  int pcontig = poly_getenv_int("PCONTIG", 0);
  RemoveBufferizeInfo info;
  if (!remove_bufferize_collect(ctx, value, &info)) return NULL;
  if (info.n_accessed_buffers > REMOVE_BUFFERIZE_MAX_ACCESSED && pcontig <= 2) {
    remove_bufferize_info_destroy(&info);
    return NULL;
  }

  bool buffer_in_reduce = false;
  for (int i = 0; i < info.n_reduces && !buffer_in_reduce; i++) {
    if (!info.reduces[i] || info.reduces[i]->n_src < 1) continue;
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort_alloc(ctx, info.reduces[i]->src[0], &n_topo);
    for (int j = 0; j < n_topo; j++) {
      PolyOps op = topo[j]->op;
      if (op == POLY_OP_PARAM || op == POLY_OP_STAGE || op == POLY_OP_AFTER) {
        buffer_in_reduce = true;
        break;
      }
    }
    poly_uop_toposort_free(topo);
  }

  int n_ranges = stage->n_src - 1;
  PolyUOp **from = n_ranges ? poly_compiler_malloc((size_t)n_ranges * sizeof(*from)) : NULL;
  PolyUOp **to = n_ranges ? poly_compiler_malloc((size_t)n_ranges * sizeof(*to)) : NULL;
  PolyUOp **pcontig_from =
      n_ranges ? poly_compiler_malloc((size_t)n_ranges * sizeof(*pcontig_from)) : NULL;
  PolyUOp **pcontig_to =
      n_ranges ? poly_compiler_malloc((size_t)n_ranges * sizeof(*pcontig_to)) : NULL;
  if (n_ranges && (!from || !to || !pcontig_from || !pcontig_to)) {
    free(from);
    free(to);
    free(pcontig_from);
    free(pcontig_to);
    remove_bufferize_info_destroy(&info);
    return NULL;
  }
  int n_sub = 0;
  int n_pcontig = 0;

  if (buffer_in_reduce) {
    if (pcontig <= 2) goto keep_bufferize;
    int64_t output_numel = poly_uop_max_numel(ctx, stage);
    int64_t input_numel = 0;
    if (output_numel < 0) goto keep_bufferize;
    for (int i = 0; i < info.n_accessed_buffers; i++) {
      int64_t n = poly_uop_max_numel(ctx, info.accessed_buffers[i]);
      if (n < 0 || input_numel > INT64_MAX - n) goto keep_bufferize;
      input_numel += n;
    }
    if (((double)output_numel + 1.0) / ((double)input_numel + 1.0) < 10.0) goto keep_bufferize;

    for (int i = 0; i < n_ranges; i++) {
      PolyUOp *source_range = stage->src[i + 1];
      PolyUOp *replacement = index->src[i + 1];
      if (source_range->op == POLY_OP_CONST) continue;
      if (range_is_local_index_dependency(ctx, source_range, &info) ||
          has_reduce_range(ctx, replacement)) {
        pcontig_from[n_pcontig] = source_range;
        pcontig_to[n_pcontig++] = replacement;
      } else {
        from[n_sub] = source_range;
        to[n_sub++] = replacement;
      }
    }
    if (n_sub == 0) goto keep_bufferize;
  } else {
    for (int i = 0; i < n_ranges; i++) {
      PolyUOp *replacement = index->src[i + 1];
      if (stage->src[i + 1]->op == POLY_OP_CONST) continue;
      from[n_sub] = stage->src[i + 1];
      to[n_sub++] = replacement;
    }
  }

  PolyUOp *ret = value;
  if (n_sub && !(n_sub == 1 && from[0] == to[0]) &&
      !substitute_active_ranges(ctx, value, from, to, n_sub, &ret))
    goto keep_bufferize;
  if (n_pcontig > 0) {
    PolyUOp **stage_src = poly_compiler_malloc((size_t)(n_pcontig + 1) * sizeof(*stage_src));
    PolyUOp **index_src = poly_compiler_malloc((size_t)(n_pcontig + 1) * sizeof(*index_src));
    if (!stage_src || !index_src) {
      free(stage_src);
      free(index_src);
      goto keep_bufferize;
    }
    stage_src[0] = ret;
    index_src[0] = NULL;
    for (int i = 0; i < n_pcontig; i++) {
      stage_src[i + 1] = pcontig_from[i];
      index_src[i + 1] = pcontig_to[i];
    }
    index_src[0] = poly_uop(
        ctx, POLY_OP_STAGE, ret->dtype, stage_src, n_pcontig + 1,
        poly_arg_bufferize_opts(NULL, POLY_ADDR_LOCAL, true)
    );
    ret = index_src[0]
              ? poly_uop(ctx, POLY_OP_INDEX, ret->dtype, index_src, n_pcontig + 1, poly_arg_none())
              : NULL;
    free(stage_src);
    free(index_src);
  }
  free(from);
  free(to);
  free(pcontig_from);
  free(pcontig_to);
  remove_bufferize_info_destroy(&info);
  return ret;

keep_bufferize:
  free(from);
  free(to);
  free(pcontig_from);
  free(pcontig_to);
  remove_bufferize_info_destroy(&info);
  return NULL;
}

static PolyUOp *store_self_noop(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  if (root->op == POLY_OP_STORE && root->n_src == 2 && root->src[0] == root->src[1])
    return poly_uop0(ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  if (root->op == POLY_OP_END && root->n_src >= 1 && root->src[0]->op == POLY_OP_NOOP)
    return root->src[0];
  return NULL;
}

static _Thread_local PolyPatternMatcher *g_pm_remove_bufferize = NULL;
PolyPatternMatcher *poly_pm_remove_bufferize(void) {
  if (g_pm_remove_bufferize) return g_pm_remove_bufferize;
  PolyRule rules[] = {
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_INDEX, NULL, 0, "index")), remove_bufferize},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STORE, NULL, 0, "store")), store_self_noop},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_END, NULL, 0, "end")), store_self_noop},
  };
  g_pm_remove_bufferize = poly_pm_thread_cache_scoped(
      &g_pm_remove_bufferize, poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0])))
  );
  return g_pm_remove_bufferize;
}

static _Thread_local PolyPatternMatcher *g_pm_rangeify_cleanup = NULL;
static PolyPatternMatcher *poly_pm_rangeify_cleanup(void) {
  if (g_pm_rangeify_cleanup) return g_pm_rangeify_cleanup;
  PolyPatternMatcher *symbolic_reduce = poly_pm_concat(poly_symbolic(), poly_pm_reduce_simplify());
  PolyPatternMatcher *with_const = poly_pm_concat(symbolic_reduce, poly_pm_const_buffer_folding());
  g_pm_rangeify_cleanup = poly_pm_thread_cache_scoped(
      &g_pm_rangeify_cleanup, poly_pm_concat(with_const, poly_pm_remove_bufferize())
  );
  poly_pm_destroy(symbolic_reduce);
  poly_pm_destroy(with_const);
  return g_pm_rangeify_cleanup;
}

/* remove_bufferize copies the entire inlined prefix when it changes the
 * coordinate of a pointwise chain. A private STAGE axis is a bound name.
 * Share that name across closed, removable producers with the same domain.
 * The ordinary cleanup still decides every fold, mask and stage removal. */
typedef struct {
  PolyUOp *axis, *inputs[REMOVE_BUFFERIZE_MAX_ACCESSED];
  int n_inputs;
  bool exposed;
  PolyUOp *representative;
} PointwiseScope;

static PointwiseScope *pointwise_scope(PolyMap *map, PolyUOp *u) {
  return poly_map_get(map, poly_ptr_hash(u), u, poly_ptr_eq);
}

static bool pointwise_producer(PolyUOp *u, PolyMap *map, PointwiseScope *scope) {
  if (u->tag || u->tag_arg.kind != POLY_ARG_NONE) return false;
  switch (u->op) {
  case POLY_OP_CONST:
    return u->n_src == 0;
  case POLY_OP_PARAM:
    scope->inputs[scope->n_inputs++] = u;
    return u->n_src == 1 && u->src[0]->op == POLY_OP_CONST;
  case POLY_OP_RANGE:
    scope->axis = u;
    return u->n_src == 1 && u->src[0]->op == POLY_OP_CONST && pointwise_scope(map, u->src[0]) &&
           poly_dtype_eq(u->dtype, POLY_WEAKINT) &&
           poly_range_axis_type(u->arg) == POLY_AXIS_WEAK && !poly_range_n_extra(u->arg);
  case POLY_OP_STAGE: {
    if (u->n_src != 2 || u->src[1]->op != POLY_OP_RANGE || !poly_bufferize_arg_removable(u->arg) ||
        poly_bufferize_arg_addrspace(u->arg) != POLY_ADDR_GLOBAL)
      return false;
    PointwiseScope *value = pointwise_scope(map, u->src[0]);
    /* Constant stages fold independently of the read coordinate. */
    if (!value || !pointwise_scope(map, u->src[1]) ||
        (value->axis != u->src[1] && u->src[0]->op != POLY_OP_CONST))
      return false;
    *scope = *value;
    scope->axis = NULL;
    return true;
  }
  case POLY_OP_INDEX:
    if (u->n_src != 2) return false;
    if (u->src[0]->op == POLY_OP_STAGE) {
      if (!pointwise_scope(map, u->src[0]) || u->src[1]->op != POLY_OP_RANGE ||
          !pointwise_scope(map, u->src[1]) || u->src[0]->src[1]->src[0] != u->src[1]->src[0])
        return false;
    } else if (u->src[0]->op != POLY_OP_PARAM)
      return false;
    break;
  default:
    if (!poly_opset_has(POLY_GROUP_ELEMENTWISE, u->op) || u->op == POLY_OP_IDIV ||
        u->op == POLY_OP_MOD || u->op == POLY_OP_FLOORDIV || u->op == POLY_OP_FLOORMOD)
      return false;
  }
  for (int j = 0; j < u->n_src; j++) {
    PointwiseScope *src = pointwise_scope(map, u->src[j]);
    if (!src) return false;
    if (src->axis) {
      if (scope->axis && scope->axis != src->axis) return false;
      scope->axis = src->axis;
    }
    for (int k = 0; k < src->n_inputs; k++) {
      int l = 0;
      while (l < scope->n_inputs && scope->inputs[l] != src->inputs[k])
        l++;
      if (l == scope->n_inputs) {
        if (l == REMOVE_BUFFERIZE_MAX_ACCESSED) return false;
        scope->inputs[scope->n_inputs++] = src->inputs[k];
      }
    }
  }
  return true;
}

static bool pointwise_budget(PolyUOp *u, void *data) {
  int *left = data;
  if (*left <= u->n_src || u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION) {
    *left = 0;
    return false;
  }
  *left -= 1 + u->n_src;
  return true;
}

static PolyUOp *share_stage_axes(PolyCtx *ctx, PolyUOp *root) {
  /* Bound the extra walk by nodes plus edges. An incomplete walk cannot
   * prove that a bound name has no other users. */
  int n = 0, left = 1 << 20;
  PolyUOp **topo = poly_uop_toposort_ex_user_alloc(ctx, root, &n, pointwise_budget, &left, false);
  if (!topo || !left) {
    poly_uop_toposort_free(topo);
    return root;
  }
  PointwiseScope *rows = calloc(n, sizeof(*rows));
  PolyMap *map = poly_map_try_new(n);
  PolyUOp **axes = calloc((size_t)n * 2, sizeof(*axes));
  if (!rows || !map || !axes) goto done;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    bool ok = u != root && pointwise_producer(u, map, rows + i);
    if (ok && !poly_map_try_set(map, poly_ptr_hash(u), u, rows + i, poly_ptr_eq)) goto done;
    /* A free use outside the proof forbids renaming that axis everywhere.
     * A closed stage can escape only as the base of a scalar read. */
    for (int j = 0; j < u->n_src; j++) {
      PolyUOp *v = u->src[j];
      PointwiseScope *src = pointwise_scope(map, v);
      if (!src) continue;
      if (!ok && src->axis) pointwise_scope(map, src->axis)->exposed = true;
      if (v->op == POLY_OP_STAGE &&
          (u->op != POLY_OP_INDEX || u->n_src != 2 || j || u->tag ||
           u->tag_arg.kind != POLY_ARG_NONE || !pointwise_scope(map, u->src[1])))
        pointwise_scope(map, v->src[1])->exposed = true;
    }
  }

  int count = 0;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_STAGE || !pointwise_scope(map, u) || u->src[0]->op == POLY_OP_CONST)
      continue;
    PolyUOp *axis = u->src[1];
    PointwiseScope *s = pointwise_scope(map, axis);
    if (s->exposed) continue;
    s->exposed = true;
    PointwiseScope *bound = pointwise_scope(map, axis->src[0]);
    if (!bound->representative)
      bound->representative = axis;
    else {
      axes[count] = axis;
      axes[n + count++] = bound->representative;
    }
  }
  if (count) {
    PolyUOp *out = NULL;
    if (!poly_uop_substitute_many(ctx, &root, 1, axes, axes + n, count, &out) && out) root = out;
  }
done:
  poly_map_destroy(map);
  free(axes);
  free(rows);
  poly_uop_toposort_free(topo);
  return root;
}

static PolyUOp *rangeify_cleanup(PolyCtx *ctx, PolyUOp *root, int ranges) {
  /* Skip the extra traversal on small graphs. The count is available
   * from indexing and is only an upper bound on shareable axes. */
  if (ranges >= 128) root = share_stage_axes(ctx, root);
  return poly_graph_rewrite_ctx_ex2(ctx, root, poly_pm_rangeify_cleanup(), NULL, false, false);
}

#ifdef POLY_TESTING
PolyUOp *poly_test_rangeify_cleanup(PolyCtx *ctx, PolyUOp *root, int ranges) {
  return rangeify_cleanup(ctx, root, ranges);
}
#endif

/* An optional proof, never a graph rewrite in the caller's context. The input
 * walk is deliberately bounded before allocating a context. Buffer/AFTER
 * identities become private parameters; scalar index arithmetic is retained. */
#define GATHER_QUERY_INPUTS 256

/* Axes count from the right so implicit broadcasts and EXPAND align.
 * Follow only the selection predicate. A generated coordinate repeated along
 * the reduced axis cannot collapse the sum, regardless of its total size.
 * Admission never proves injectivity or substitutes an index. */
enum { GATHER_VALUE, GATHER_MASK, GATHER_INDEX, GATHER_UNIFORM };

/* Integer arange uses a scan over a broadcast constant. A PAD or REDUCE
 * over runtime input is not evidence that the predicate has an axis
 * coordinate. Walk the data operand through views, ignoring shape metadata.
 * The private collapse still has to prove single-hit selection. */
static bool gather_constant_source(PolyUOp *u, int *budget) {
  while (u && --*budget >= 0) {
    if (u->op == POLY_OP_CONST) return true;
    if (!u->n_src || !(poly_opset_has(POLY_GROUP_MOVEMENT, u->op) || u->op == POLY_OP_CAST ||
                       u->op == POLY_OP_REDUCE))
      return false;
    u = u->src[0];
  }
  return false;
}

/* Admission only. A comparison against the coordinate is useful when the
 * nonzero value is on the equality arm. Reject unrecognized predicates. */
static PolyUOp *gather_literal(PolyUOp *u, int *left) {
  while (u && --*left >= 0) {
    if (u->op == POLY_OP_CONST) return u;
    if (!u->n_src || (u->op != POLY_OP_EXPAND && u->op != POLY_OP_RESHAPE && u->op != POLY_OP_CAST))
      return NULL;
    u = u->src[0];
  }
  return NULL;
}

static bool gather_value_candidate(PolyUOp *u, int *left, int depth) {
  if (!u || --*left < 0 || depth > 64) return false;
  switch (u->op) {
  case POLY_OP_CONST:
  case POLY_OP_BUFFER:
  case POLY_OP_PARAM:
  case POLY_OP_AFTER:
    return true;
  case POLY_OP_CDIV:
  case POLY_OP_CMOD:
  case POLY_OP_FLOORDIV:
  case POLY_OP_FLOORMOD: {
    /* An early rejection only. Casts, padding and signed overflow still
     * require the actual scalar arithmetic check after rangeification. */
    if (u->n_src != 2) return false;
    PolyUOp *den = gather_literal(u->src[1], left);
    if (!den || den->arg.kind != POLY_ARG_INT || den->arg.i <= 0) return false;
    break;
  }
  default:
    break;
  }
  if (u->op == POLY_OP_CAST || poly_opset_has(POLY_GROUP_MOVEMENT, u->op))
    return u->n_src && gather_value_candidate(u->src[0], left, depth + 1);
  if (!poly_opset_has(POLY_GROUP_ALU, u->op)) return false;
  for (int i = 0; i < u->n_src; i++)
    if (!gather_value_candidate(u->src[i], left, depth + 1)) return false;
  return true;
}

static bool gather_selection_candidate(PolyUOp *u, int *left) {
  if (u->n_src != 3) return false;
  PolyUOp *cond = u->src[0];
  if ((cond->op != POLY_OP_CMPEQ && cond->op != POLY_OP_CMPNE) || cond->n_src != 2) return false;
  bool inverted = cond->op == POLY_OP_CMPEQ;
  if (poly_dtype_is_bool(cond->src[0]->dtype)) {
    PolyUOp *t = gather_literal(cond->src[1], left);
    if (!t || t->arg.kind != POLY_ARG_BOOL) return false;
    bool negate = t->arg.b != inverted;
    if (cond->src[0]->op != POLY_OP_CMPEQ && cond->src[0]->op != POLY_OP_CMPNE) return false;
    inverted = (cond->src[0]->op == POLY_OP_CMPEQ) != negate;
  }
  PolyUOp *z = gather_literal(u->src[inverted ? 2 : 1], left);
  if (!z || !((z->arg.kind == POLY_ARG_INT && z->arg.i == 0) ||
              (z->arg.kind == POLY_ARG_FLOAT && z->arg.f == 0) ||
              (z->arg.kind == POLY_ARG_BOOL && !z->arg.b)))
    return false;
  return gather_value_candidate(u->src[inverted ? 1 : 2], left, 0);
}

static bool gather_axis_candidate(
    PolyCtx *ctx,
    PolyUOp *u,
    int trailing,
    int stage,
    int *budget,
    int depth
) {
  if (!u || depth > 64 || --*budget < 0 || u->n_src > POLY_MAX_DIMS + 1) return false;
  if (stage == GATHER_UNIFORM && u->op == POLY_OP_CONST) return true;
  if (!u->n_src) return false;
  /* A freshly constructed permutation can precede shape caching. Its
   * order already describes the rank and the source axis exactly. */
  if (u->op == POLY_OP_PERMUTE) {
    int64_t order[POLY_MAX_DIMS];
    int rank = poly_uop_permute_order(u, order, NULL);
    if (trailing < 0 || trailing >= rank) return false;
    int64_t mapped = order[rank - 1 - trailing];
    return mapped >= 0 && mapped < rank &&
           gather_axis_candidate(ctx, u->src[0], rank - 1 - (int)mapped, stage, budget, depth + 1);
  }
  PolyShape s = poly_ctx_peek_shape(ctx, u);
  /* A leading axis introduced by broadcasting is as invariant as
   * an explicit singleton. A missing shape (ndim = -1) proves nothing. */
  if (stage == GATHER_UNIFORM && s.ndim >= 0 && trailing >= s.ndim) return true;
  if (trailing < 0 || trailing >= s.ndim || s.ndim > POLY_MAX_DIMS) return false;
  int axis = s.ndim - trailing - 1;
  if (s.dims[axis] <= 1) return stage == GATHER_UNIFORM && s.dims[axis] == 1;
  int n = 1;
  switch (u->op) {
  case POLY_OP_RESHAPE: {
    /* Require the same axis extent and row-major stride. Decline mixed axes. */
    PolyShape in = poly_ctx_peek_shape(ctx, u->src[0]);
    int64_t stride, before = 1;
    if (in.ndim <= 0 || in.ndim > POLY_MAX_DIMS ||
        !split_reduceop_shape_product(s.dims + axis + 1, trailing, &stride) || stride <= 0)
      return false;
    int j = in.ndim - 1;
    for (; j >= 0; j--) {
      if (before == stride && in.dims[j] == s.dims[axis]) break;
      if (in.dims[j] <= 0 || before > stride / in.dims[j]) return false;
      before *= in.dims[j];
    }
    if (j < 0) return false;
    trailing = in.ndim - j - 1;
    break;
  }
  case POLY_OP_CAST:
    if (stage == GATHER_INDEX && poly_dtype_is_int(u->dtype) && !poly_dtype_is_weak(u->dtype)) {
      int width = (int)u->dtype.bitsize - !poly_dtype_is_unsigned(u->dtype);
      if (width <= 0 || (width < 63 && (uint64_t)s.dims[axis] > (UINT64_C(1) << width)))
        return false;
    }
    break;
  case POLY_OP_EXPAND:
  case POLY_OP_SHRINK:
  case POLY_OP_FLIP:
    break;
  case POLY_OP_WHERE:
    if (stage != GATHER_VALUE || !gather_selection_candidate(u, budget)) return false;
    stage = GATHER_MASK;
    break;
  case POLY_OP_CMPEQ:
  case POLY_OP_CMPNE:
    if (stage != GATHER_MASK || u->n_src != 2) return false;
    if (poly_dtype_is_int(u->src[0]->dtype)) {
      /* A direct index has to be constant along this reduction. An
       * elementwise comparison to another vector may have many hits. */
      for (int i = 0; i < 2; ++i)
        if (gather_axis_candidate(ctx, u->src[i], trailing, GATHER_INDEX, budget, depth + 1) &&
            gather_axis_candidate(ctx, u->src[1 - i], trailing, GATHER_UNIFORM, budget, depth + 1))
          return true;
      return false;
    }
    n = 2;
    break;
  case POLY_OP_REDUCE:
  case POLY_OP_PAD:
    return stage == GATHER_INDEX && gather_constant_source(u, budget);
  default:
    /* Admit the ADD bias in the integer scan construction. Arbitrary
     * arithmetic on a coordinate can repeat or discard positions. */
    if (stage != GATHER_INDEX || u->op != POLY_OP_ADD) return false;
    n = u->n_src;
  }
  for (int i = 0; i < n; i++)
    if (gather_axis_candidate(ctx, u->src[i], trailing, stage, budget, depth + 1)) return true;
  return false;
}

typedef struct {
  PolyUOp *original[GATHER_QUERY_INPUTS];
  PolyUOp *copy[GATHER_QUERY_INPUTS];
  int count;
  int edges_left;
} GatherQueryGraph;

static bool gather_query_collect(GatherQueryGraph *g, PolyUOp *u, int depth) {
  if (!u || depth > 64 || --g->edges_left < 0 || u->n_src > POLY_MAX_DIMS + 1 || u->tag ||
      u->tag_arg.kind != POLY_ARG_NONE)
    return false;
  for (int i = 0; i < g->count; i++) {
    if (g->original[i] == u) return true;
  }
  bool boundary = u->op == POLY_OP_AFTER;
  if (boundary && u->n_src < 1) return false;
  if (!(poly_opset_has(POLY_GROUP_ALU, u->op) || poly_opset_has(POLY_GROUP_MOVEMENT, u->op) ||
        u->op == POLY_OP_REDUCE || u->op == POLY_OP_CONST || u->op == POLY_OP_BUFFER ||
        u->op == POLY_OP_PARAM || u->op == POLY_OP_DEVICE || u->op == POLY_OP_UNIQUE ||
        u->op == POLY_OP_STACK || u->op == POLY_OP_CAST || boundary))
    return false;
  /* Do not copy graph-valued/custom metadata across contexts. */
  switch (u->arg.kind) {
  case POLY_ARG_NONE:
  case POLY_ARG_INT:
  case POLY_ARG_FLOAT:
  case POLY_ARG_BOOL:
  case POLY_ARG_DTYPE:
    break;
  case POLY_ARG_STRING:
    if (!u->arg.str || strnlen(u->arg.str, 128) == 128) return false;
    break;
  case POLY_ARG_INT_TUPLE:
    if (u->arg.int_tuple.n < 0 || u->arg.int_tuple.n > POLY_MAX_DIMS) return false;
    break;
  case POLY_ARG_REDUCE:
    if (u->arg.reduce.num_axes < 0 || u->arg.reduce.num_axes > POLY_MAX_DIMS) return false;
    break;
  case POLY_ARG_PARAM: {
    const PolyParamArg *p = u->arg.param;
    if (!p || p->device_is_tuple || (p->name && strnlen(p->name, 128) == 128) ||
        (p->device && strnlen(p->device, 128) == 128) ||
        (p->has_minmax && (p->min_val.kind == POLY_ARG_BIGINT || p->max_val.kind == POLY_ARG_BIGINT)
        ))
      return false;
    break;
  }
  default:
    return false;
  }
  int n_src = boundary ? 1 : u->n_src;
  for (int i = 0; i < n_src; i++)
    if (!gather_query_collect(g, u->src[i], depth + 1)) return false;
  if (g->count == GATHER_QUERY_INPUTS) return false;
  g->original[g->count++] = u;
  return true;
}

static PolyUOp *gather_query_clone(PolyCtx *ctx, GatherQueryGraph *g) {
  for (int i = 0; i < g->count; i++) {
    PolyUOp *u = g->original[i], *src[POLY_MAX_DIMS + 1];
    int n = u->op == POLY_OP_AFTER ? 1 : u->n_src;
    for (int j = 0; j < n; j++) {
      src[j] = NULL;
      for (int k = 0; k < i; k++)
        if (g->original[k] == u->src[j]) src[j] = g->copy[k];
      if (!src[j]) return NULL;
    }
    PolyUOp *copy =
        u->op == POLY_OP_AFTER ? src[0] : poly_uop(ctx, u->op, u->dtype, src, n, u->arg);
    if (!copy) return NULL;
    if (u->op == POLY_OP_BUFFER || u->op == POLY_OP_AFTER || u->op == POLY_OP_PARAM)
      copy = poly_uop_param(ctx, i, copy);
    if (!copy) return NULL;
    g->copy[i] = copy;
  }
  return g->copy[g->count - 1];
}

static bool gather_query_arithmetic_safe(PolyCtx *ctx, PolyUOp *root) {
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, root, &n);
  if (!topo) return false;
  bool safe = true;
  /* Removing partial sums can stop evaluating unselected source positions.
   * Check after indexing exposes scalar operands (a broadcast constant is not
   * a scalar interval), before cleanup/collapse can discard those positions.
   * Reuse the runtime's domain proof entirely inside the private context. */
  for (int i = 0; i < n; i++) {
    if (poly_uop_integer_division_may_fault(ctx, topo[i])) {
      safe = false;
      break;
    }
  }
  poly_uop_toposort_free(topo);
  return safe;
}

/* Before collapse the sole reduction must own the cloned target's range.
 * Afterwards neither that range nor any reduction may remain reachable. */
static bool gather_query_structure(PolyCtx *ctx, PolyUOp *root, PolyUOp *range, bool collapsed) {
  if (!range || range->op != POLY_OP_RANGE) return false;
  int n = 0, reductions = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, root, &n);
  if (!topo) return false;
  bool valid = true;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_REDUCE) {
      if (collapsed || ++reductions > 1 || u->n_src != 2 || u->src[1] != range) {
        valid = false;
        break;
      }
    }
    /* A proof of one direct read may not hide another materialization. */
    if ((collapsed && u == range) || u->op == POLY_OP_STAGE || u->op == POLY_OP_CONTIGUOUS ||
        u->op == POLY_OP_AFTER || u->op == POLY_OP_CALL || u->op == POLY_OP_COPY) {
      valid = false;
      break;
    }
  }
  poly_uop_toposort_free(topo);
  return valid && (collapsed || reductions == 1);
}

static bool gather_candidate(PolyCtx *owner, PolyUOp *reduce) {
  if (!owner || !owner->gather_collapse || poly_active_compiler_query) return false;
  if (!reduce || reduce->op != POLY_OP_REDUCE || reduce->n_src != 1 ||
      reduce->arg.kind != POLY_ARG_REDUCE || reduce->arg.reduce.op != POLY_OP_ADD ||
      reduce->arg.reduce.num_axes != 1)
    return false;
  /* Tensor REDUCE has already moved its reduced axes to the front. */
  int budget = GATHER_QUERY_INPUTS;
  PolyUOp *body = reduce->src[0];
  if (!body) return false;
  int rank = body->op == POLY_OP_PERMUTE ? poly_uop_permute_order(body, NULL, NULL)
                                         : poly_ctx_peek_shape(owner, body).ndim;
  return rank > 0 && gather_axis_candidate(owner, body, rank - 1, GATHER_VALUE, &budget, 0);
}

bool poly_gather_collapse_proven(PolyCtx *owner, PolyUOp *reduce, size_t nodes, size_t steps) {
  if (!gather_candidate(owner, reduce) || !nodes || !steps) return false;
  GatherQueryGraph graph;
  graph.count = 0;
  graph.edges_left = GATHER_QUERY_INPUTS * 4;
  if (!gather_query_collect(&graph, reduce, 0)) return false;

  PolyCompilerQuery query = {.nodes_left = nodes, .steps_left = steps};
  PolyCompilerQuery *previous = poly_active_compiler_query;
  poly_active_compiler_query = &query;
  PolyCtx *scratch = poly_ctx_new();
  bool proven = false;
  if (!scratch) goto done;
  scratch->compiler_query_active = true;
  PolyUOp *copy = gather_query_clone(scratch, &graph);
  query.target = copy;
  PolyUOp *output = copy ? poly_uop_param(scratch, GATHER_QUERY_INPUTS, copy) : NULL;
  PolyUOp *store = output ? poly_uop_store_val(scratch, output, copy) : NULL;
  PolyUOp *sink = store ? poly_uop_sink1(scratch, store) : NULL;
  PolyUOp *lowered = sink && !query.failed ? poly_run_rangeify(scratch, sink, false) : NULL;
  if (!lowered || query.failed || !gather_query_arithmetic_safe(scratch, lowered)) goto done;
  PolyUOp *simple = poly_graph_rewrite(scratch, lowered, poly_pm_rangeify_cleanup());
  if (!simple || query.failed || !gather_query_structure(scratch, simple, query.range, false))
    goto done;
  /* Counting zero remaining REDUCEs alone would also accept unrelated
   * constant folds. Require the exact bounds/overflow-checked single-hit rule
   * to fire, and reject any materialization left by the rangeification probe. */
  PolyUOp *collapsed = poly_graph_rewrite(scratch, simple, poly_pm_load_collapse());
  proven = collapsed && !query.failed && query.single_hit_collapses == 1 &&
           gather_query_structure(scratch, collapsed, query.range, true);
done:
  poly_ctx_destroy(scratch);
  poly_pm_query_cleanup();
  poly_active_compiler_query = previous;
  return proven && !query.failed;
}

#ifdef POLY_TESTING
static _Thread_local int limit_bufs_fail_after = -1;
#endif

static void *limit_bufs_realloc(void *ptr, size_t size) {
#ifdef POLY_TESTING
  if (limit_bufs_fail_after >= 0 && limit_bufs_fail_after-- == 0) return NULL;
#endif
  return poly_compiler_realloc(ptr, size);
}

/* Current Tinygrad schedule/rangeify.py:_limit_bufs visitor.  STAGE, AFTER,
 * PARAM, MSELECT, and MSTACK are distinct kernel arguments; their sources are
 * intentionally not traversed. */
static bool limit_bufs_boundary(const PolyUOp *u) {
  return u->op == POLY_OP_STAGE || u->op == POLY_OP_AFTER || u->op == POLY_OP_PARAM ||
         u->op == POLY_OP_MSELECT || u->op == POLY_OP_MSTACK;
}

/* On WebGPU also reserve the private status binding for checked arithmetic. */
static int poly_limit_bufs_count(
    PolyCtx *ctx,
    PolyUOp *root,
    bool check_webgpu_arith,
    bool *has_checked_div
) {
  if (has_checked_div) *has_checked_div = false;
  int cap = 32;
  PolyUOp **stack = limit_bufs_realloc(NULL, (size_t)cap * sizeof(*stack));
  PolyMap *visited = poly_map_new(64);
  if (!stack || !visited) {
    free(stack);
    if (visited) poly_map_destroy(visited);
    return -1;
  }
  int top = 0;
  int count = 0;

  stack[top++] = root;
  while (top > 0) {
    PolyUOp *u = stack[--top];
    if (rmap_get(visited, u)) continue;
    rmap_set(visited, u, u);

    if (limit_bufs_boundary(u)) {
      count++;
      continue;
    }

    if (check_webgpu_arith && has_checked_div && !*has_checked_div &&
        poly_uop_integer_division_may_fault(ctx, u))
      *has_checked_div = true;

    for (int i = u->n_src - 1; i >= 0; i--) {
      if (!rmap_get(visited, u->src[i])) {
        if (top >= cap) {
          if (cap > INT_MAX / 2 || (size_t)cap > SIZE_MAX / sizeof(*stack) / 2) {
            free(stack);
            poly_map_destroy(visited);
            return -1;
          }
          cap *= 2;
          PolyUOp **grown = limit_bufs_realloc(stack, (size_t)cap * sizeof(*stack));
          if (!grown) {
            free(stack);
            poly_map_destroy(visited);
            return -1;
          }
          stack = grown;
        }
        stack[top++] = u->src[i];
      }
    }
  }

  free(stack);
  poly_map_destroy(visited);
  return count;
}

static const char *limit_bufs_device_name(PolyUOp *device) {
  if (!device || device->op != POLY_OP_DEVICE) return NULL;
  return device->arg.kind == POLY_ARG_STRING ? device->arg.str
         : device->arg.kind == POLY_ARG_STRING_TUPLE && device->arg.string_tuple.n > 0
             ? device->arg.string_tuple.vals[0]
             : NULL;
}

static bool limit_bufs_is_webgpu(PolyUOp *device) {
  const char *name = limit_bufs_device_name(device);
  return name && strncmp(name, "WEBGPU", 6) == 0 && (name[6] == '\0' || name[6] == ':');
}

static PolyIntSetting max_kernel_buffers;

int poly_get_max_kernel_buffers(void) {
  const char *name =
      getenv("POLY_MAX_KERNEL_BUFFERS") != NULL ? "POLY_MAX_KERNEL_BUFFERS" : "MAX_KERNEL_BUFFERS";
  return poly_int_setting_get(&max_kernel_buffers, name, 0, false);
}

int poly_set_max_kernel_buffers(int value) {
  poly_int_setting_set(&max_kernel_buffers, value);
  return 0;
}

/* Pinned DEVICE_MAX_BUFS with a shared scoped override. */
static int poly_limit_bufs_max_for_device(PolyUOp *device) {
  int configured = poly_get_max_kernel_buffers();
  if (configured != 0) return configured;
  const char *name = limit_bufs_device_name(device);
  if (!name) return 0;
  /* tinygrad@2026-08-22/a9069c177a9d keeps CPU renderer selections such as
   * CPU:X86 on device CPU. Polygrad exposes those renderers as C devices. */
  if ((strncmp(name, "CPU", 3) == 0 && (name[3] == '\0' || name[3] == ':')) ||
      strcmp(name, "X86") == 0 || strcmp(name, "INTERP") == 0 || strcmp(name, "WASM") == 0)
    return 31;
  if (limit_bufs_is_webgpu(device)) return 8;
  if (strncmp(name, "METAL", 5) == 0 && (name[5] == '\0' || name[5] == ':')) return 31;
  return 0;
}

static bool partial_stage(PolyUOp *u) {
  return u->op == POLY_OP_STAGE && poly_bufferize_arg_addrspace(u->arg) == POLY_ADDR_LOCAL;
}

/* Upstream f0abe5fa7 uses the same stage() for argument limits and aliased
 * stores. Snapshot the value with fresh WEAK ranges, retaining DEVICE axes. */
static PolyUOp *global_stage(
    PolyCtx *ctx,
    PolyUOp *value,
    PolyUOp *device,
    int64_t *next_range,
    PolyUOp **orig_rngs,
    int n_rngs,
    PolyUOp **inner,
    int n_inner
) {
  /* Unlike a flattened END, this STAGE introduces one shape axis per range. */
  if (n_rngs < 0 || n_inner > POLY_MAX_DIMS - n_rngs) return NULL;
  PolyUOp *end_rngs[POLY_MAX_DIMS];
  for (int d = 0; d < n_rngs; d++) {
    PolyUOp *r = orig_rngs[d];
    if (poly_range_axis_type(r->arg) == POLY_AXIS_DEVICE) {
      end_rngs[d] = r;
      continue;
    }
    /* Python's itertools.count is unbounded; C range IDs are int64.
     * Do not wrap the counter or publish a partial replacement. */
    if (*next_range == INT64_MAX) return NULL;
    end_rngs[d] = poly_uop_tagged_arg(
        ctx, r->op, r->dtype, r->src, r->n_src, poly_arg_range((*next_range)++, POLY_AXIS_WEAK),
        r->tag, r->tag_arg
    );
    if (!end_rngs[d]) return NULL;
  }

  PolyUOp *buf_src[POLY_MAX_DIMS + 1];
  buf_src[0] = value;
  if (n_rngs && poly_uop_substitute_many(ctx, &value, 1, orig_rngs, end_rngs, n_rngs, buf_src) != 0)
    return NULL;
  for (int d = 0; d < n_rngs; d++)
    buf_src[1 + d] = end_rngs[d];
  for (int d = 0; d < n_inner; d++)
    buf_src[1 + n_rngs + d] = inner[d];
  return poly_uop(
      ctx, POLY_OP_STAGE, value->dtype, buf_src, n_rngs + n_inner + 1,
      poly_bufferize_opts_for_device(device, POLY_ADDR_GLOBAL, false)
  );
}

static PolyUOp *limit_bufs_stage(PolyCtx *ctx, PolyUOp *s, PolyUOp *device, int64_t *next_range) {
  PolyUOp *orig_rngs[POLY_MAX_DIMS];
  int n_rngs = poly_uop_ranges(ctx, s, orig_rngs, POLY_MAX_DIMS);
  PolyUOp *bufferize = global_stage(ctx, s, device, next_range, orig_rngs, n_rngs, NULL, 0);
  if (!bufferize) return NULL;

  PolyUOp *idx_src[POLY_MAX_DIMS + 1];
  idx_src[0] = bufferize;
  for (int d = 0; d < n_rngs; d++)
    idx_src[1 + d] = orig_rngs[d];
  PolyUOp *result = poly_uop(ctx, POLY_OP_INDEX, s->dtype, idx_src, n_rngs + 1, poly_arg_none());
  return result;
}

static bool store_hazard_gate(PolyUOp *u) {
  return u->op != POLY_OP_STAGE && u->op != POLY_OP_AFTER;
}

/* Return -1 on failure: an incomplete alias check must not admit a store. */
static int indexed_store_hazard(PolyCtx *ctx, PolyUOp *dst, PolyUOp *src) {
  PolyUOp *buffer = poly_uop_buf_uop(ctx, dst);
  PolyUOp *index = poly_uop_get_idx(ctx, dst->src[1]);
  if (!buffer || !index) return -1;
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, src, &n, store_hazard_gate, false);
  if (!topo) return -1;
  int hazard = 0;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = topo[i];
    if (u->op != POLY_OP_INDEX || u->n_src < 2 || poly_uop_buf_uop(ctx, u) != buffer) continue;
    PolyUOp *read_index = poly_uop_get_idx(ctx, u->src[1]);
    if (!read_index || read_index != index) {
      hazard = read_index ? 1 : -1;
      break;
    }
  }
  poly_uop_toposort_free(topo);
  return hazard;
}

/* Current Tinygrad schedule/rangeify.py:pm_limit_bufs. */
static PolyUOp *poly_limit_bufs(PolyCtx *ctx, PolyUOp *sink) {
  int n_topo;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, sink, &n_topo, NULL, false);
  if (!topo) return NULL;
  PolyMap *rmap = poly_map_new(n_topo < 16 ? 16 : (uint32_t)n_topo);
  if (!rmap) {
    poly_uop_toposort_free(topo);
    return NULL;
  }
  /* The complete graph bounds every subtree until we insert a new STAGE.
   * The topological walk skips CALL bodies, so use the exact count there.
   * Keep small graphs on the existing path. On large shared graphs a full
   * traversal at each binary or ternary node can take quadratic time. */
  int64_t boundaries = 0;
  int64_t next_range = 0;
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION) boundaries = INT_MAX;
    boundaries += limit_bufs_boundary(u);
    if (u->op == POLY_OP_RANGE && u->arg.kind == POLY_ARG_RANGE &&
        poly_range_axis_id(u->arg) >= next_range) {
      if (poly_range_axis_id(u->arg) == INT64_MAX) {
        poly_map_destroy(rmap);
        poly_uop_toposort_free(topo);
        return NULL;
      }
      next_range = poly_range_axis_id(u->arg) + 1;
    }
  }

  for (int t = 0; t < n_topo; t++) {
    PolyUOp *u = topo[t];
    int n_src = u->n_src;

    bool src_changed = false;
    PolyUOp *ns_buf[POLY_MAX_DIMS + 4];
    PolyUOp **ns = ((uint32_t)n_src > (uint32_t)(sizeof ns_buf / sizeof *ns_buf))
                       ? limit_bufs_realloc(NULL, n_src * sizeof(PolyUOp *))
                       : ns_buf;
    if (!ns) goto fail;
    for (int i = 0; i < n_src; i++) {
      PolyUOp *m = rmap_get(rmap, u->src[i]);
      ns[i] = m ? m : u->src[i];
      if (ns[i] != u->src[i]) src_changed = true;
    }

    if (u->op == POLY_OP_INDEX && n_src && partial_stage(u->src[0])) {
      /* All readers of the same tile share its promoted producer. */
      if (n_src != u->src[0]->n_src || n_src > POLY_MAX_DIMS + 1) goto fail_node;
      PolyUOp *outer[POLY_MAX_DIMS];
      int n = poly_uop_ranges(ctx, u->src[0], outer, POLY_MAX_DIMS + 1 - n_src);
      if (n < 0 || ns[0]->n_src != n_src + n) goto fail_node;
      memmove(ns + 1 + n, ns + 1, (n_src - 1) * sizeof(*ns));
      memcpy(ns + 1, outer, n * sizeof(*ns));
      n_src += n;
      u = rangeify_clone_preserving_metadata(ctx, u, ns, n_src);
      if (!u) goto fail_node;
    }

    PolyUOp *result = NULL;
    if (partial_stage(u)) {
      /* PG-DIV-089. A local STAGE left after fusion has no ordering barrier
       * between the producer and consumer loops. Close its free outer axes
       * in a separate kernel, preserving the original tile and masks. */
      PolyUOp *device, *outer[POLY_MAX_DIMS];
      if (!n_src || !poly_try_bufferize_device_hint(ctx, ns[0], &device)) goto fail_node;
      int n = poly_uop_ranges(ctx, u, outer, POLY_MAX_DIMS);
      result = global_stage(ctx, ns[0], device, &next_range, outer, n, ns + 1, n_src - 1);
      if (!result) goto fail_node;
    }

    if (poly_opset_has(POLY_GROUP_BINARY, u->op) || poly_opset_has(POLY_GROUP_TERNARY, u->op) ||
        (u->op == POLY_OP_INDEX && n_src >= 2)) {
      PolyUOp *check_node = src_changed ? poly_uop_replace_src(ctx, u, ns) : u;
      if (!check_node) goto fail_node;
      PolyUOp *root_device;
      if (!poly_try_bufferize_device_hint(ctx, check_node, &root_device)) goto fail_node;
      bool is_webgpu = limit_bufs_is_webgpu(root_device);
      int max_bufs = poly_limit_bufs_max_for_device(root_device);
      if (!max_bufs || (u->op == POLY_OP_INDEX && !is_webgpu) ||
          (n_topo >= 128 && boundaries + (is_webgpu ? 1 : 0) < max_bufs)) {
        if (src_changed) rmap_set(rmap, topo[t], check_node);
        if (ns != ns_buf) free(ns);
        continue;
      }
      bool has_checked_div = false;
      int buf_count = poly_limit_bufs_count(ctx, check_node, is_webgpu, &has_checked_div);
      /* Python raises on failed traversal/allocation. An unknown count is
       * not evidence that this kernel satisfies the device argument limit. */
      if (buf_count < 0) goto fail_node;

      int reserved = (is_webgpu && has_checked_div) ? 1 : 0;
      /* Policy accepts the full int range. Widen before reserving output/status
       * slots so INT_MIN - 1 and count + 1 cannot overflow. */
      if ((u->op != POLY_OP_INDEX || reserved > 0) &&
          (int64_t)buf_count + reserved > (int64_t)max_bufs - 1) {
        int start_i = u->op == POLY_OP_INDEX ? 1 : 0;
        bool any_wrapped = false;
        for (int i = start_i; i < n_src; i++) {
          PolyUOp *s = ns[i];
          if (!poly_opset_has(POLY_GROUP_ELEMENTWISE, s->op)) continue;
          PolyUOp *source_device;
          if (!poly_try_bufferize_device_hint(ctx, s, &source_device)) goto fail_node;
          if (!source_device) continue;

          ns[i] = limit_bufs_stage(ctx, s, source_device, &next_range);
          if (!ns[i]) goto fail_node;
          any_wrapped = true;
        }

        if (any_wrapped) {
          result = poly_uop_replace_src(ctx, u, ns);
          if (!result) goto fail_node;
        }
        /* WebGPU checked-division kernels may carry a REDUCE operand (not in
         * POLY_GROUP_ELEMENTWISE) that still pushes bindings past max_bufs. */
        if (reserved > 0) {
          PolyUOp *post_node = result ? result : check_node;
          bool post_checked = false;
          int post_count = poly_limit_bufs_count(ctx, post_node, true, &post_checked);
          if (post_count < 0) goto fail_node;
          if ((int64_t)post_count + (post_checked ? 1 : 0) > (int64_t)max_bufs - 1) {
            bool wrapped_reduce = false;
            for (int i = start_i; i < n_src; i++) {
              PolyUOp *s = ns[i];
              if (s->op != POLY_OP_REDUCE) continue;
              PolyUOp *source_device;
              if (!poly_try_bufferize_device_hint(ctx, s, &source_device)) goto fail_node;
              if (!source_device) continue;
              ns[i] = limit_bufs_stage(ctx, s, source_device, &next_range);
              if (!ns[i]) goto fail_node;
              wrapped_reduce = true;
            }
            if (wrapped_reduce) {
              result = poly_uop_replace_src(ctx, u, ns);
              if (!result) goto fail_node;
            }
          }
        }
      }
    }

    if (u->op == POLY_OP_STORE && n_src == 2 && ns[0]->op == POLY_OP_INDEX && ns[0]->n_src >= 2) {
      int hazard = indexed_store_hazard(ctx, ns[0], ns[1]);
      if (hazard < 0) goto fail_node;
      if (hazard) {
        PolyUOp *device;
        if (!poly_try_bufferize_device_hint(ctx, ns[1], &device)) goto fail_node;
        if (!device) goto fail_node;
        ns[1] = limit_bufs_stage(ctx, ns[1], device, &next_range);
        if (!ns[1]) goto fail_node;
        result = poly_uop_replace_src(ctx, u, ns);
        if (!result) goto fail_node;
      } else {
        PolyUOp *store_node = src_changed ? poly_uop_replace_src(ctx, u, ns) : u;
        if (!store_node) goto fail_node;
        PolyUOp *store_device;
        if (!poly_try_bufferize_device_hint(ctx, ns[0], &store_device)) goto fail_node;
        int max_bufs =
            limit_bufs_is_webgpu(store_device) ? poly_limit_bufs_max_for_device(store_device) : 0;
        if (max_bufs > 0 &&
            (poly_opset_has(POLY_GROUP_ELEMENTWISE, ns[1]->op) || ns[1]->op == POLY_OP_REDUCE)) {
          bool has_checked_div = false;
          int buf_count = poly_limit_bufs_count(ctx, store_node, true, &has_checked_div);
          if (buf_count < 0) goto fail_node;
          /* STORE already counts its output buffer in ns[0]; reserve +1 for status. */
          if (has_checked_div && (int64_t)buf_count + 1 > max_bufs) {
            PolyUOp *val_device;
            if (!poly_try_bufferize_device_hint(ctx, ns[1], &val_device)) goto fail_node;
            if (!val_device) val_device = store_device;
            ns[1] = limit_bufs_stage(ctx, ns[1], val_device, &next_range);
            if (!ns[1]) goto fail_node;
            result = poly_uop_replace_src(ctx, u, ns);
            if (!result) goto fail_node;
          }
        }
      }
    }

    if (!result && src_changed) {
      result = poly_uop_replace_src(ctx, u, ns);
      if (!result) goto fail_node;
    }
    if (result && result != topo[t]) {
      boundaries = INT_MAX;
      rmap_set(rmap, topo[t], result);
    }
    if (ns != ns_buf) free(ns);
    continue;

  fail_node:
    if (ns != ns_buf) free(ns);
    goto fail;
  }

  PolyUOp *new_sink = rmap_get(rmap, sink);
  poly_map_destroy(rmap);
  poly_uop_toposort_free(topo);
  return new_sink ? new_sink : sink;

fail:
  poly_map_destroy(rmap);
  poly_uop_toposort_free(topo);
  return NULL;
}

#ifdef POLY_TESTING
PolyUOp *poly_test_limit_bufs(PolyCtx *ctx, PolyUOp *sink, int fail_after) {
  limit_bufs_fail_after = fail_after;
  PolyUOp *ret = poly_limit_bufs(ctx, sink);
  limit_bufs_fail_after = -1;
  return ret;
}
#endif

typedef struct {
  int64_t next_slot;
} CopyToStoreContext;

/* A transfer can already read a whole staged buffer through the flat
 * reshape created by convert_copy_to_store. Slices still need packing. */
static bool copy_is_whole_buffer(PolyUOp *u) {
  while (u) {
    if (u->op == POLY_OP_RESHAPE || u->op == POLY_OP_UNSHARD || u->op == POLY_OP_MSELECT ||
        u->op == POLY_OP_AFTER) {
      if (u->n_src < 1) return false;
      u = u->src[0];
      continue;
    }
    return u->op == POLY_OP_BUFFER || u->op == POLY_OP_PARAM || poly_uop_is_contiguous(u);
  }
  return false;
}

static PolyUOp *copy_flatten(PolyCtx *ctx, PolyUOp *u) {
  PolyShape shape = poly_uop_max_shape_cached(ctx, u);
  int64_t numel = shape.ndim >= 0 ? poly_shape_numel(shape) : -1;
  if (numel < 0) return NULL;
  if (shape.ndim == 1 && shape.dims[0] == numel) return u;
  return poly_uop_reshape(ctx, u, &numel, 1);
}

/* Current tinygrad schedule/rangeify.py:565-581. COPY is Tensor IR only: it
 * becomes a destination BUFFER plus a plain STORE before rangeification.  A
 * later schedule pass can then identify exact parameter-to-parameter stores
 * as runtime copies without allowing COPY to enter shared codegen. */
static PolyUOp *convert_copy_to_store(
    PolyCtx *ctx,
    CopyToStoreContext *cctx,
    PolyUOp *copy,
    PolyUOp *existing_buf
) {
  if (!ctx || !cctx || !copy || copy->op != POLY_OP_COPY || copy->n_src != 1 ||
      (copy->arg.kind != POLY_ARG_STRING && copy->arg.kind != POLY_ARG_STRING_TUPLE))
    return NULL;

  PolyUOp *input_src = copy->src[0];
  if (!copy_is_whole_buffer(input_src)) input_src = poly_uop_contiguous(ctx, input_src);
  input_src = input_src ? copy_flatten(ctx, input_src) : NULL;
  if (!input_src) return NULL;

  if (existing_buf) {
    if (!copy_is_whole_buffer(existing_buf)) return NULL;
    PolyUOp *flat_buf = copy_flatten(ctx, existing_buf);
    return flat_buf ? poly_uop_store_val(ctx, flat_buf, input_src) : NULL;
  }

  int64_t size = poly_uop_max_numel(ctx, input_src);
  if (size < 0) return NULL;
  PolyUOp *device =
      copy->arg.kind == POLY_ARG_STRING
          ? poly_device_uop_from_name(ctx, copy->arg.str)
          : poly_device_uop_from_names(ctx, copy->arg.string_tuple.vals, copy->arg.string_tuple.n);
  PolyUOp *buf =
      device ? poly_uop_new_buffer(ctx, device, size, copy->dtype, cctx->next_slot++) : NULL;
  PolyUOp *store = buf ? poly_uop_store_val(ctx, buf, input_src) : NULL;
  PolyUOp *after =
      store ? poly_uop2(ctx, POLY_OP_AFTER, copy->dtype, buf, store, poly_arg_none()) : NULL;
  /* COPY transfers the whole maximum allocation. A symbolic length bounds
   * the consumer, not a reshape of that flat allocation to a smaller size. */
  if (!after ||
      poly_shape_eq(poly_uop_max_shape_cached(ctx, after), poly_uop_max_shape_cached(ctx, copy)))
    return after;
  return reshape_like(ctx, after, copy);
}

static PolyUOp *convert_store_copy(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  if (!root || root->op != POLY_OP_STORE || root->n_src != 2) return NULL;
  PolyUOp *dst = root->src[0], *src = root->src[1];
  if (src->op == POLY_OP_COPY)
    return convert_copy_to_store(ctx, (CopyToStoreContext *)poly_graph_rewrite_userctx(), src, dst);
  /* v0.15 prepare.materialize_cross_device_src: stage computation on
   * the source device. Indexed stores already belong to a kernel. */
  if (!copy_is_whole_buffer(dst) || copy_is_whole_buffer(src)) return NULL;
  PolyUOp *from, *to;
  if (!poly_uop_try_device(ctx, src, &from) || !from || !poly_uop_try_device(ctx, dst, &to) ||
      from == to)
    return NULL;
  PolyUOp *staged = poly_uop_contiguous(ctx, src);
  return staged && staged != src ? poly_uop_store_val(ctx, dst, staged) : NULL;
}

static PolyUOp *convert_copy(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  if (!root || root->op != POLY_OP_COPY) return NULL;
  return convert_copy_to_store(ctx, (CopyToStoreContext *)poly_graph_rewrite_userctx(), root, NULL);
}

static PolyPatternMatcher *poly_pm_copy_to_store(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyRule rules[] = {
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_STORE, NULL, 0, "store")), convert_store_copy},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_COPY, NULL, 0, "copy")), convert_copy},
  };
  pm =
      poly_pm_thread_cache_scoped(&pm, poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return pm;
}

static PolyUOp *poly_apply_copy_to_store(PolyCtx *ctx, PolyUOp *sink) {
  CopyToStoreContext cctx = {0};
  return poly_graph_rewrite_ctx_ex2(ctx, sink, poly_pm_copy_to_store(), &cctx, true, false);
}

static PolyUOp *add_param_range_tag(PolyCtx *ctx, PolyUOp *root, const PolyBindings *b) {
  (void)b;
  if (!root || (root->op != POLY_OP_RANGE && root->op != POLY_OP_PARAM)) return NULL;
  int32_t tag = root->op == POLY_OP_RANGE ? POLY_RANGEIFY_RANGE_TAG : POLY_RANGEIFY_PARAM_TAG;
  if (root->tag == tag) return NULL;
  /* Current tinygrad rangeify.py:pm_add_param_range_tags marks every
   * pre-split PARAM and RANGE with tag=(). The split pass rewrites only those
   * tagged occurrences and creates untagged replacements, preventing a
   * bottom-up fixed point from debuffering or renumbering them again. */
  return poly_uop_tagged(ctx, root->op, root->dtype, root->src, root->n_src, root->arg, tag);
}

static PolyPatternMatcher *poly_pm_add_param_range_tags(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyOpSet ops = poly_opset_add(poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_PARAM), POLY_OP_RANGE);
  PolyRule rules[] = {
      {poly_upat_ops(ops, NULL, 0, "x"), add_param_range_tag},
  };
  pm =
      poly_pm_thread_cache_scoped(&pm, poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return pm;
}

PolyUOp *poly_get_kernel_graph(PolyCtx *ctx, PolyUOp *tensor_sink) {
  if (!ctx || !tensor_sink || tensor_sink->op != POLY_OP_SINK) {
    fprintf(stderr, "polygrad: poly_get_kernel_graph: expected SINK\n");
    return NULL;
  }

  bool timing = poly_debug_at_least(5);
  double t0 = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:get_kernel_graph] begin sink=%p n_src=%d\n", (void *)tensor_sink,
        tensor_sink->n_src
    );
    fflush(stderr);
  }

  /* Current Tinygrad schedule/rangeify.py:get_kernel_graph. */
  tensor_sink = poly_apply_multi_pm(ctx, tensor_sink);
  if (!tensor_sink) return NULL;
  tensor_sink = poly_kernel_select(ctx, tensor_sink);
  if (!tensor_sink) return NULL;
  if (timing) {
    fprintf(stderr, "[polygrad:get_kernel_graph] stage earliest_rewrites begin\n");
    fflush(stderr);
  }
  PolyPartitionState partition = poly_partition_state(ctx);
  tensor_sink = apply_earliest_rewrites(ctx, tensor_sink, &partition);
  if (!tensor_sink) return NULL;
  tensor_sink = poly_apply_copy_to_store(ctx, tensor_sink);
  double t_earliest = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:get_kernel_graph] stage earliest_rewrites done %.3fms\n", t_earliest - t0
    );
    fflush(stderr);
  }

  if (timing) {
    fprintf(stderr, "[polygrad:get_kernel_graph] stage run_rangeify begin\n");
    fflush(stderr);
  }
  int range_count = 0;
  PolyUOp *rangeified = poly_run_rangeify_partitioned(
      ctx, tensor_sink, poly_debug_at_least(5), &range_count, &partition
  );
  if (!rangeified) return NULL;
  double t_rangeify = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:get_kernel_graph] stage run_rangeify done %.3fms\n",
        t_rangeify - t_earliest
    );
    fflush(stderr);
  }
  if (timing) {
    fprintf(stderr, "[polygrad:get_kernel_graph] stage symbolic+reduce_collapse+debuf begin\n");
    fflush(stderr);
  }
  PolyUOp *cleaned = rangeify_cleanup(ctx, rangeified, range_count);
  if (!cleaned) return NULL;
  double t_cleanup = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:get_kernel_graph] stage symbolic+reduce_collapse+debuf done %.3fms\n",
        t_cleanup - t_rangeify
    );
    fflush(stderr);
  }
  if (timing) {
    fprintf(stderr, "[polygrad:get_kernel_graph] stage limit_bufs begin\n");
    fflush(stderr);
  }
  PolyUOp *limited = poly_limit_bufs(ctx, cleaned);
  if (!limited) return NULL;
  double t_limit = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:get_kernel_graph] stage limit_bufs done %.3fms\n", t_limit - t_cleanup
    );
    fflush(stderr);
  }
  if (timing) {
    fprintf(stderr, "[polygrad:get_kernel_graph] stage stage_to_store begin\n");
    fflush(stderr);
  }
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, limited, &n_topo, NULL, false);
  if (!topo && n_topo != 0) return NULL;
  int slot_counter = 0;
  /* Current get_kernel_graph starts temporary slots after existing global
   * BUFFER ParamArg slots (schedule/rangeify.py:603-606). */
  for (int i = 0; i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (!u || u->op != POLY_OP_BUFFER || u->arg.kind != POLY_ARG_PARAM || !u->arg.param ||
        u->arg.param->addrspace != POLY_ADDR_GLOBAL)
      continue;
    if (u->arg.param->slot >= slot_counter && u->arg.param->slot < INT_MAX)
      slot_counter = (int)u->arg.param->slot + 1;
  }
  poly_uop_toposort_free(topo);
  PolyPatternMatcher *stage_to_store =
      poly_pm_concat(poly_pm_add_buffers(), poly_pm_add_param_range_tags());
  PolyUOp *kernel_graph =
      stage_to_store
          ? poly_graph_rewrite_ctx_ex2(ctx, limited, stage_to_store, &slot_counter, true, false)
          : NULL;
  poly_pm_destroy(stage_to_store);
  double t_stage_to_store = timing ? poly_now_ms() : 0.0;
  if (timing) {
    fprintf(
        stderr, "[polygrad:get_kernel_graph] stage stage_to_store done %.3fms\n",
        t_stage_to_store - t_limit
    );
    fflush(stderr);
  }
  if (timing) {
    fprintf(stderr, "[polygrad:get_kernel_graph] stage split_kernels begin\n");
    fflush(stderr);
  }
  PolySplitKernelsContext split_ctx = {0};
  kernel_graph =
      poly_graph_rewrite_ctx_ex2(ctx, kernel_graph, poly_split_kernels(), &split_ctx, true, false);
  double t_split = timing ? poly_now_ms() : 0.0;
  if (!kernel_graph || split_ctx.failed) return NULL;
  if (timing) {
    fprintf(
        stderr, "[polygrad:get_kernel_graph] stage split_kernels done %.3fms\n",
        t_split - t_stage_to_store
    );
    fflush(stderr);
  }
  kernel_graph = poly_graph_rewrite_ctx_ex2(
      ctx, kernel_graph, poly_pm_no_indexing_calls(), NULL, false, false
  );
  double t_no_index = timing ? poly_now_ms() : 0.0;
  if (!kernel_graph || !poly_verify_kernel_graph_in_scope(ctx, kernel_graph)) return NULL;
  if (timing) {
    int n_topo = 0;
    PolyUOp **topo_dbg = poly_uop_toposort_alloc(ctx, kernel_graph, &n_topo);
    poly_uop_toposort_free(topo_dbg);
    fprintf(
        stderr,
        "[polygrad:get_kernel_graph] done earliest=%.3fms rangeify=%.3fms "
        "symbolic_reduce_debuf=%.3fms limit=%.3fms "
        "stage_to_store=%.3fms split=%.3fms no_index=%.3fms "
        "total=%.3fms topo=%d\n",
        t_earliest - t0, t_rangeify - t_earliest, t_cleanup - t_rangeify, t_limit - t_cleanup,
        t_stage_to_store - t_limit, t_split - t_stage_to_store, t_no_index - t_split,
        t_no_index - t0, n_topo
    );
    fflush(stderr);
  }
  return kernel_graph;
}
