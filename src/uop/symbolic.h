#ifndef POLY_UOP_SYMBOLIC_H
#define POLY_UOP_SYMBOLIC_H

#include "uop/upat.h"

PolyPatternMatcher *poly_pm_data_invalid(void);

/* Tinygrad 2026-08-22/a9069c177a9d uop/symbolic.py:parse_valid. */
bool poly_parse_valid(
    PolyCtx *ctx,
    PolyUOp *clause,
    PolyUOp **expr,
    bool *is_upper,
    int64_t *bound
);

/* Tinygrad 2026-08-22/a9069c177a9d
 * uop/symbolic.py:pm_move_where_on_load. */
PolyPatternMatcher *poly_pm_move_where_on_load(void);

/* UOp.variable(name, source.vmin, source.vmax, source.dtype, param=True).
 * The new PARAM owns copies of both typed endpoints. */
PolyUOp *poly_uop_variable_like_bounds(PolyCtx *ctx, const char *name, PolyUOp *source);

/* UOp.overflows(dtype): conservative exact-integer representability query.
 * Unknown bounds (including allocation failure) never authorize a rewrite. */
bool poly_uop_overflows(PolyCtx *ctx, PolyUOp *u, PolyDType dtype);

/* Reassociating scales must not introduce overflow or subnormal rounding. */
bool poly_scale_is_normal(PolyDType dt, double value);

/* Whether signed ADD/SUB/MUL or an in-width constant SHL result fits its dtype, using
 * already-typed child values. Unsupported signed roots and unknown bounds
 * cannot authorize rewrites. Weak/unsigned arithmetic is exempt. */
bool poly_uop_signed_arithmetic_fits(PolyCtx *ctx, PolyUOp *u);

/* Typed values only. A missing proof or a raw leaf outside its dtype
 * keeps the execution guard. */
bool poly_uop_integer_may_equal(PolyCtx *ctx, PolyUOp *u, int64_t value);
bool poly_uop_division_may_overflow(PolyCtx *ctx, PolyUOp *u);

#ifdef POLY_TESTING
void poly_test_exact_int_range_alloc_fail(bool fail);
#endif

#endif
