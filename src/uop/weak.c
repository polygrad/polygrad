/*
 * uop/weak.c — weak dtype commit and lowering
 *
 * Mirrors v0.15 uop/weak.py. A typed compiler literal and an explicit
 * CAST of a weak literal must reach the renderer at the same width.
 */

#include "compiler_query.h"
#include "uop/weak.h"
#include "utils.h"
#include <stdlib.h>
#include <string.h>

static PolyUOp *replace_uop(PolyCtx *ctx, PolyUOp *u, PolyDType dtype, PolyUOp **src, int n_src) {
  PolyArg arg =
      (u->op == POLY_OP_CAST || u->op == POLY_OP_BITCAST) ? poly_arg_dtype(dtype) : u->arg;
  return (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(ctx, u->op, dtype, src, n_src, arg, u->tag, u->tag_arg)
             : poly_uop(ctx, u->op, dtype, src, n_src, arg);
}

static bool has_weak_src(PolyUOp *u) {
  if (!u) return false;
  for (int i = 0; i < u->n_src; i++)
    if (poly_dtype_is_weak(u->src[i]->dtype)) return true;
  return false;
}

static PolyDType default_dtype(PolyCtx *ctx, PolyUOp *u) {
  return poly_uop_commit_dtype(ctx, u, POLY_INT32);
}

/* Commit a scalar or operation at the width required by its consumer. */
PolyUOp *poly_commit_weak(PolyCtx *ctx, PolyUOp *u, PolyDType dtype) {
  if (poly_dtype_eq(u->dtype, dtype)) return u;
  if (u->op == POLY_OP_CONST) return poly_uop_const(ctx, u->arg, dtype);
  return poly_uop1(ctx, POLY_OP_CAST, dtype, u, poly_arg_none());
}

/* Current Polygrad equivalent of tinygrad/uop/ops.py:dtype_from_uop for the
 * broadcastable subset reachable from weak lowering. */
static PolyDType dtype_from_uop(PolyUOp *u, PolyUOp **src, int n_src) {
  PolyDType dtype = u->dtype;
  return poly_dtype_from_uop(u->op, src, n_src, u->arg, u->dtype, &dtype) ? dtype : u->dtype;
}

/* tinygrad/uop/weak.py:commit_srcs_at. */
static PolyUOp *commit_srcs_at(PolyCtx *ctx, PolyUOp *u, PolyDType dtype) {
  PolyUOp *src_inline[16];
  PolyUOp **src = u->n_src > (int)(sizeof(src_inline) / sizeof(src_inline[0]))
                      ? poly_compiler_malloc((size_t)u->n_src * sizeof(*src))
                      : src_inline;
  if (!src) return NULL;
  bool changed = false;
  for (int i = 0; i < u->n_src; i++) {
    src[i] =
        poly_dtype_is_weak(u->src[i]->dtype) ? poly_commit_weak(ctx, u->src[i], dtype) : u->src[i];
    changed |= src[i] != u->src[i];
  }
  PolyUOp *result =
      changed ? replace_uop(ctx, u, dtype_from_uop(u, src, u->n_src), src, u->n_src) : NULL;
  if (src != src_inline) free(src);
  return result;
}

/* A weak cast can drop a width, but float/bool -> weakint converts
 * the value. Preserve that conversion before every consumer. */
static PolyUOp *absorb_weak_src(PolyCtx *ctx, PolyUOp *u) {
  if (!u || u->op != POLY_OP_CAST || !u->n_src || !poly_dtype_is_weak(u->dtype)) return u;
  PolyUOp *x = u->src[0];
  return poly_dtype_eq(u->dtype, POLY_WEAKINT) && !poly_dtype_is_int(x->dtype)
             ? poly_uop_cast(ctx, x, default_dtype(ctx, u))
             : x;
}

static PolyUOp *commit_weak_srcs(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  if (!u || !has_weak_src(u)) return NULL;
  PolyDType dtype;
  if (!poly_uop_promo_dtype(u->src, u->n_src, &dtype) || poly_dtype_is_weak(dtype)) return NULL;
  return commit_srcs_at(ctx, u, dtype);
}

static PolyUOp *commit_weak_store(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  PolyUOp *src_inline[16];
  PolyUOp **src = u->n_src > (int)(sizeof(src_inline) / sizeof(src_inline[0]))
                      ? poly_compiler_malloc((size_t)u->n_src * sizeof(*src))
                      : src_inline;
  if (!src) return NULL;
  memcpy(src, u->src, (size_t)u->n_src * sizeof(*src));
  src[1] = poly_commit_weak(ctx, src[1], src[0]->dtype);
  PolyUOp *ret = replace_uop(ctx, u, u->dtype, src, u->n_src);
  if (src != src_inline) free(src);
  return ret;
}

/* tinygrad/uop/weak.py:cast_weak_srcs. */
static PolyUOp *cast_weak_srcs(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  if (!u || u->op != POLY_OP_CAST || u->n_src != 1 || poly_dtype_is_weak(u->dtype) ||
      !poly_dtype_is_weak(u->src[0]->dtype))
    return NULL;

  PolyUOp *weak = u->src[0];
  if (!poly_dtype_eq(poly_dtype_weak(u->dtype), weak->dtype)) return NULL;

  PolyDType dtype = u->dtype, def = default_dtype(ctx, weak);
  if (!poly_dtype_least_upper(dtype, def, &dtype)) return NULL;
  /* The result may fit int32 even when a source does not (0bd725376).
   * Commit the operation at a common source width, then narrow its result. */
  for (int i = 0; i < weak->n_src; i++)
    if (poly_dtype_is_weak(weak->src[i]->dtype) &&
        !poly_dtype_least_upper(dtype, default_dtype(ctx, weak->src[i]), &dtype))
      return NULL;
  PolyUOp *committed = commit_srcs_at(ctx, weak, dtype);
  return poly_uop_cast(ctx, committed, u->dtype);
}

static _Thread_local PolyPatternMatcher *g_pm_commit_weak = NULL;
PolyPatternMatcher *poly_pm_commit_weak(void) {
  if (g_pm_commit_weak) return g_pm_commit_weak;
  PolyDType weaks[] = {POLY_WEAKINT, POLY_WEAKFLOAT};
  PolyNamedRule rules[] = {
      POLY_RULE(poly_upat_ops(POLY_GROUP_BROADCASTABLE, NULL, 0, "u"), commit_weak_srcs),
      POLY_RULE(
          poly_upat_allow_any_len(poly_upat_op2(
              POLY_OP_STORE, poly_upat_any(NULL), poly_upat_dtype(NULL, weaks, 2), "u"
          )),
          commit_weak_store
      ),
      POLY_RULE(
          poly_upat_op1(
              POLY_OP_CAST,
              poly_upat_set_dtype(poly_upat_ops(POLY_GROUP_ALU, NULL, 0, "u"), weaks, 2), "c"
          ),
          cast_weak_srcs
      ),
  };
  g_pm_commit_weak =
      poly_pm_thread_cache(poly_pm_new_named(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return g_pm_commit_weak;
}

/* Narrow image coordinates and proven small masked offsets without
 * narrowing the validity check. */
static PolyUOp *narrow_coord(PolyCtx *ctx, PolyUOp *coord) {
  PolyUOp *idx = poly_uop_get_idx(ctx, coord);
  if (!idx) return NULL;
  if (!poly_dtype_eq(idx->dtype, POLY_INT64)) return coord;
  PolyUOp *narrow = poly_uop_cast(ctx, idx, POLY_INT32);
  if (!narrow || idx == coord) return narrow;
  PolyUOp *gate = poly_uop_get_valid(ctx, coord);
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  return gate && invalid
             ? poly_uop3(ctx, POLY_OP_WHERE, POLY_INT32, gate, narrow, invalid, poly_arg_none())
             : NULL;
}

static PolyUOp *narrow_image_index(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  if (!poly_uop_is_image_shape(ctx, u->src[0])) return NULL;
  PolyUOp *src[] = {u->src[0], narrow_coord(ctx, u->src[1]), narrow_coord(ctx, u->src[2])};
  if (!src[1] || !src[2] || (u->src[1] == src[1] && u->src[2] == src[2])) return NULL;
  return poly_uop_replace_src(ctx, u, src);
}

static PolyUOp *narrow_gated_long_index(PolyCtx *ctx, PolyUOp *idx, const PolyBindings *b) {
  (void)b;
  PolyUOp *coord = idx->src[1];
  int64_t max_numel = poly_uop_max_numel(ctx, idx->src[0]);
  if (max_numel < 0 || max_numel - 1 > INT32_MAX) return NULL;

  PolyUOp *valid = narrow_coord(ctx, coord);
  if (!valid || valid == coord) return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)idx->n_src * sizeof(*src));
  if (!src) return NULL;
  memcpy(src, idx->src, (size_t)idx->n_src * sizeof(*src));
  src[1] = valid;
  PolyUOp *ret = poly_uop_replace_src(ctx, idx, src);
  free(src);
  return ret;
}

static PolyUOp *lower_stacked_weak_casts(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  PolyUOp *x = u->src[0]->src[0];
  if (poly_dtype_is_weak(x->dtype)) return NULL;
  PolyDType inner_default = default_dtype(ctx, u->src[0]);
  PolyDType outer_default = default_dtype(ctx, u);
  PolyUOp *first = poly_uop1(ctx, POLY_OP_CAST, inner_default, x, poly_arg_none());
  PolyUOp *second = poly_uop1(ctx, POLY_OP_CAST, outer_default, first, poly_arg_none());
  return poly_uop1(ctx, POLY_OP_CAST, u->dtype, second, poly_arg_none());
}

static PolyUOp *lower_weak_alu_resource(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  if (u->arg.kind != POLY_ARG_PARAM || !u->arg.param || u->arg.param->addrspace != POLY_ADDR_ALU)
    return NULL;
  PolyDType dtype = default_dtype(ctx, u);
  PolyParamArg arg = *u->arg.param;
  arg.dtype = dtype;
  /* UOp.replace(arg=...) preserves the resource's identity tag. */
  PolyUOp *concrete = poly_uop_tagged_arg(
      ctx, u->op, dtype, u->src, u->n_src, poly_arg_param(&arg), u->tag, u->tag_arg
  );
  return concrete ? poly_uop1(ctx, POLY_OP_CAST, u->dtype, concrete, poly_arg_none()) : NULL;
}

/* Visit a shared expression once. Weak literals take their width from
 * the consuming edge. Storage extents are metadata, not ALU inputs. */
static PolyUOp *lower_weak_node(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  if (!has_weak_src(u) || (u->op == POLY_OP_CAST && u->src[0]->op == POLY_OP_CONST)) return NULL;
  PolyUOp *local[16],
      **src = u->n_src > 16 ? poly_compiler_malloc((size_t)u->n_src * sizeof(*src)) : local;
  if (!src) return NULL;
  PolyUOp *out = NULL;
  bool changed = false;
  bool whole = poly_opset_has(POLY_GROUP_BINARY, u->op) ||
               poly_opset_has(POLY_GROUP_UNARY, u->op) || u->op == POLY_OP_WHERE ||
               u->op == POLY_OP_RANGE || u->op == POLY_OP_STACK || u->op == POLY_OP_SPECIAL;
  for (int i = 0; i < u->n_src; i++) {
    PolyUOp *x = absorb_weak_src(ctx, u->src[i]);
    if (!x) goto done;
    if (poly_dtype_is_weak(x->dtype)) {
      if (x->op == POLY_OP_CONST && !poly_opset_has(POLY_GROUP_DEFINES, u->op))
        x = poly_commit_weak(ctx, x, default_dtype(ctx, x));
      else
        whole = false;
    }
    if (!x) goto done;
    src[i] = x;
    changed |= x != u->src[i];
  }
  if (!changed) goto done;
  if (!whole) {
    out = replace_uop(ctx, u, u->op == POLY_OP_AFTER ? src[0]->dtype : u->dtype, src, u->n_src);
    goto done;
  }
  PolyDType dtype = dtype_from_uop(u, src, u->n_src);
  if (poly_opset_has(POLY_GROUP_BINARY, u->op) &&
      (!poly_uop_promo_dtype(src, u->n_src, &dtype) ||
       !poly_dtype_least_upper(default_dtype(ctx, u), dtype, &dtype)))
    goto done;
  dtype = poly_dtype_strong(dtype);
  for (int i = u->op == POLY_OP_WHERE ? 1 : 0; i < u->n_src; i++) {
    PolyUOp *base = poly_uop_base(src[i]);
    if (base->op == POLY_OP_CONST && base->arg.kind == POLY_ARG_INVALID) continue;
    src[i] = poly_commit_weak(ctx, src[i], dtype);
    if (!src[i]) goto done;
  }
  out = poly_uop_cast(
      ctx, replace_uop(ctx, u, dtype_from_uop(u, src, u->n_src), src, u->n_src), u->dtype
  );
done:
  if (src != local) free(src);
  return out;
}

static _Thread_local PolyPatternMatcher *g_pm_lower_weak = NULL;
PolyPatternMatcher *poly_pm_lower_weak(void) {
  if (g_pm_lower_weak) return g_pm_lower_weak;
  PolyDType weaks[] = {POLY_WEAKINT, POLY_WEAKFLOAT};
  PolyDType weakint[] = {POLY_WEAKINT};
  PolyDType int64_dtype[] = {POLY_INT64};
  PolyOpSet index_shrink =
      poly_opset_add(poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_INDEX), POLY_OP_SHRINK);
  PolyNamedRule rules[] = {
      POLY_RULE(
          poly_upat_op3(
              POLY_OP_INDEX, poly_upat_any("buf"), poly_upat_any("y"), poly_upat_any("x"), "u"
          ),
          narrow_image_index
      ),
      POLY_RULE(
          poly_upat_allow_any_len(poly_upat_ops2(
              index_shrink, poly_upat_any("buf"),
              poly_upat_op3(
                  POLY_OP_WHERE, poly_upat_any("gate"), poly_upat_dtype("idx", int64_dtype, 1),
                  poly_upat_const_val(poly_arg_invalid()), NULL
              ),
              "u"
          )),
          narrow_gated_long_index
      ),
      POLY_RULE(
          poly_upat_set_dtype(
              poly_upat_op1(
                  POLY_OP_CAST,
                  poly_upat_set_dtype(
                      poly_upat_op1(POLY_OP_CAST, poly_upat_any("x"), NULL), weaks, 2
                  ),
                  "u"
              ),
              weaks, 2
          ),
          lower_stacked_weak_casts
      ),
      POLY_RULE(
          poly_upat_set_dtype(poly_upat_ops(POLY_GROUP_DEFINES, NULL, 0, "u"), weakint, 1),
          lower_weak_alu_resource
      ),
      POLY_RULE(poly_upat_any("u"), lower_weak_node),
  };
  g_pm_lower_weak =
      poly_pm_thread_cache(poly_pm_new_named(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return g_pm_lower_weak;
}

/* A literal can be bare only if a concrete sibling still determines
 * the operands' common dtype and the result remains concrete. */
static bool derived_dtype(PolyUOp *u, PolyUOp **src, PolyDType *meet) {
  return poly_opset_has(POLY_GROUP_BROADCASTABLE, u->op) && u->n_src &&
         poly_uop_promo_dtype(src, u->n_src, meet) && !poly_dtype_is_weak(*meet) &&
         !poly_dtype_is_weak(dtype_from_uop(u, src, u->n_src));
}

static PolyUOp *uncast_const(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  PolyUOp *src[3];
  if (u->n_src > 3) return NULL;
  bool changed = false;
  for (int i = 0; i < u->n_src; i++) {
    PolyUOp *s = src[i] = u->src[i];
    if (poly_dtype_is_weak(s->dtype)) continue;
    if (s->op == POLY_OP_CAST && s->n_src == 1 && s->src[0]->op == POLY_OP_CONST &&
        poly_dtype_is_weak(s->src[0]->dtype))
      src[i] = s->src[0];
    changed |= src[i] != s;
  }
  PolyDType dt, before;
  if (!changed || !derived_dtype(u, src, &dt) || !poly_uop_promo_dtype(u->src, u->n_src, &before) ||
      !poly_dtype_eq(dt, before))
    return NULL;
  return poly_uop_replace_src(ctx, u, src);
}

PolyPatternMatcher *poly_pm_uncast_const(void) {
  static _Thread_local PolyPatternMatcher *pm;
  if (pm) return pm;
  PolyUPat *p = poly_upat_ops(POLY_GROUP_BROADCASTABLE, NULL, 0, "u");
  if (p) p->early_reject = poly_opset_add(p->early_reject, POLY_OP_CAST);
  PolyNamedRule rules[] = {POLY_RULE(p, uncast_const)};
  pm = poly_pm_thread_cache_scoped(&pm, poly_pm_new_named(rules, 1));
  return pm;
}

/* One literal may feed consumers at different widths in the same graph.
 * Finalize each edge once, after all decompositions. */
static PolyUOp *cast_consts(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  if (poly_opset_has(POLY_GROUP_DEFINES, u->op)) return NULL;
  PolyDType dt;
  bool derived = derived_dtype(u, u->src, &dt);
  PolyUOp *local[16], **src = u->n_src > 16 ? poly_compiler_malloc(u->n_src * sizeof(*src)) : local;
  if (!src) return NULL;
  bool changed = false;
  for (int i = 0; i < u->n_src; i++) {
    PolyUOp *c = src[i] = u->src[i];
    if (c->op != POLY_OP_CONST || c->arg.kind == POLY_ARG_INVALID) continue;
    if (poly_dtype_is_weak(c->dtype)) {
      if (u->op == POLY_OP_CAST) continue;
      src[i] =
          derived ? poly_uop_ccast(ctx, c, dt) : poly_uop_cconst(ctx, c, default_dtype(ctx, c));
    } else {
      PolyUOp *weak = poly_uop0(ctx, POLY_OP_CONST, poly_dtype_weak(c->dtype), c->arg);
      src[i] = weak ? poly_uop_cconst(ctx, weak, c->dtype) : NULL;
    }
    if (!src[i]) {
      changed = false;
      break;
    }
    changed |= src[i] != c;
  }
  PolyUOp *out = changed ? poly_uop_replace_src(ctx, u, src) : NULL;
  if (src != local) free(src);
  return out;
}

PolyPatternMatcher *poly_pm_cast_const(void) {
  static _Thread_local PolyPatternMatcher *pm;
  if (pm) return pm;
  PolyUPat *p = poly_upat_any("u");
  if (p) p->early_reject = poly_opset_add(p->early_reject, POLY_OP_CONST);
  PolyNamedRule rules[] = {POLY_RULE(p, cast_consts)};
  pm = poly_pm_thread_cache_scoped(&pm, poly_pm_new_named(rules, 1));
  return pm;
}
