#include "codegen/late/gater.h"
#include "uop/ops.h"

#include "uop/symbolic.h"
#include "compiler_query.h"
#include <stdlib.h>

/* Preserves Polygrad's C-only metadata while applying Tinygrad UOp.replace. */
static PolyUOp *gater_rebuild(PolyCtx *ctx, PolyUOp *u, PolyUOp **src, int n_src) {
  return (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(ctx, u->op, u->dtype, src, n_src, u->arg, u->tag, u->tag_arg)
             : poly_uop(ctx, u->op, u->dtype, src, n_src, u->arg);
}

/* Tinygrad v0.15 codegen/late/gater.py. */
static bool invalid_gate(PolyUOp *u) {
  return u->op == POLY_OP_WHERE && u->n_src == 3 && u->src[2]->op == POLY_OP_CONST &&
         u->src[2]->arg.kind == POLY_ARG_INVALID;
}

static PolyUOp *move_after_gate(PolyCtx *ctx, PolyUOp *after, const PolyBindings *b) {
  (void)b;
  if (after->n_src < 2 || !invalid_gate(after->src[0])) return NULL;
  PolyUOp *w = after->src[0], *local[4];
  PolyUOp **src =
      after->n_src <= 4 ? local : poly_compiler_malloc((size_t)after->n_src * sizeof(*src));
  if (!src) return NULL;
  for (int i = 0; i < after->n_src; i++)
    src[i] = i == 0 ? w->src[1] : after->src[i];
  PolyUOp *value = poly_uop_replace_src(ctx, after, src);
  if (src != local) free(src);
  return value ? poly_uop_replace_src(ctx, w, (PolyUOp *[]){w->src[0], value, w->src[2]}) : NULL;
}

static PolyUOp *merge_invalid_gates(PolyCtx *ctx, PolyUOp *w, const PolyBindings *b) {
  (void)b;
  if (!invalid_gate(w) || !invalid_gate(w->src[1])) return NULL;
  PolyUOp *inner = w->src[1];
  PolyUOp *gate = poly_uop_alu2(ctx, POLY_OP_AND, w->src[0], inner->src[0]);
  return gate ? poly_uop_replace_src0(ctx, inner, gate) : NULL;
}

/* Once the memory operation checks a predicate, every coordinate guarded by
 * that same predicate is valid. Other predicates stay on their coordinates. */
static PolyUOp *move_index_gate(PolyCtx *ctx, PolyUOp *u, const PolyBindings *b) {
  (void)b;
  PolyUOp *mop = u->src[0];
  if ((mop->op != POLY_OP_INDEX && mop->op != POLY_OP_SHRINK) || mop->n_src < 2 ||
      !invalid_gate(mop->src[1]))
    return NULL;
  PolyUOp *gate = mop->src[1]->src[0], *local[4];
  PolyUOp **src = mop->n_src <= 4 ? local : poly_compiler_malloc((size_t)mop->n_src * sizeof(*src));
  if (!src) return NULL;
  src[0] = mop->src[0];
  for (int i = 1; i < mop->n_src; i++) {
    PolyUOp *coord = mop->src[i];
    src[i] = invalid_gate(coord) && coord->src[0] == gate ? coord->src[1] : coord;
  }
  PolyUOp *address = poly_uop_replace_src(ctx, mop, src);
  if (src != local) free(src);
  PolyUOp *value =
      u->op == POLY_OP_STORE ? u->src[1] : poly_uop_vconst_like(ctx, u, poly_arg_int(0));
  return address && value ? gater_rebuild(ctx, u, (PolyUOp *[]){address, value, gate}, 3) : NULL;
}

/* Moving an alternative through CAST(LOAD) would narrow the alternative. */
static PolyUOp *move_where_load(PolyCtx *ctx, PolyUOp *where, const PolyBindings *b) {
  (void)b;
  PolyUOp *load = where->src[1], *alt = where->src[2];
  if (load->op != POLY_OP_LOAD || load->n_src != 3 || load->src[2] != where->src[0] ||
      invalid_gate(where))
    return NULL;
  PolyUOp *fallback = alt->op == POLY_OP_CONST ? poly_uop_vconst_like(ctx, load, alt->arg)
                                               : poly_uop_cast(ctx, alt, load->dtype);
  return fallback
             ? poly_uop_replace_src(ctx, load, (PolyUOp *[]){load->src[0], fallback, load->src[2]})
             : NULL;
}

static _Thread_local PolyPatternMatcher *g_pm_move_gates_from_index = NULL;
PolyPatternMatcher *poly_pm_move_gates_from_index(void) {
  if (g_pm_move_gates_from_index) return g_pm_move_gates_from_index;
  PolyRule rules[] = {
      {poly_upat_allow_any_len(
           poly_upat_op1(POLY_OP_AFTER, poly_upat_op(POLY_OP_WHERE, NULL, 0, NULL), NULL)
       ),
       move_after_gate},
      {poly_upat_op(POLY_OP_WHERE, NULL, 0, NULL), merge_invalid_gates},
      {poly_upat_op1(POLY_OP_LOAD, poly_upat_any(NULL), NULL), move_index_gate},
      {poly_upat_op2(POLY_OP_STORE, poly_upat_any(NULL), poly_upat_any(NULL), NULL),
       move_index_gate},
      {poly_upat_op3(
           POLY_OP_WHERE, poly_upat_any(NULL), poly_upat_op(POLY_OP_LOAD, NULL, 0, NULL),
           poly_upat_any(NULL), NULL
       ),
       move_where_load},
  };
  PolyPatternMatcher *local = poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0])));
  g_pm_move_gates_from_index = poly_pm_thread_cache_scoped(
      &g_pm_move_gates_from_index, poly_pm_concat(poly_pm_data_invalid(), local)
  );
  poly_pm_destroy(local);
  return g_pm_move_gates_from_index;
}
