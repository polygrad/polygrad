#include "error.h"
#include "tensor_internal.h"
#include "mixin/elementwise.h"
#include "mixin/movement.h"
#include "ctx.h"
#include "uop/ops.h"
#include "uop/symbolic.h"
#include "utils.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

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
  int ndim = poly_uop_shape(ctx, x, shape);
  if (ndim < 2) return NULL;
  if (row0 < 0 || row1 < row0 || row1 > shape[ndim - 2]) return NULL;
  if (col0 < 0 || col1 < col0 || col1 > shape[ndim - 1]) return NULL;
  PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++) {
    starts[i] = poly_broadcast_shape_const(ctx, 0);
    sizes[i] = poly_uop_shape_dim(ctx, x, i);
  }
  starts[ndim - 2] = poly_broadcast_shape_const(ctx, row0);
  sizes[ndim - 2] = poly_broadcast_shape_const(ctx, row1 - row0);
  starts[ndim - 1] = poly_broadcast_shape_const(ctx, col0);
  sizes[ndim - 1] = poly_broadcast_shape_const(ctx, col1 - col0);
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
    view[i] = i < out_ndim - ndim ? poly_broadcast_shape_const(ctx, 1)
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
  PolyUOp *rows = poly_broadcast_shape_const(ctx, rhs_rows);
  PolyUOp *cols = poly_broadcast_shape_const(ctx, solution_rows);
  PolyUOp *one = poly_broadcast_shape_const(ctx, 1);
  if (!poly_broadcast_dim_equal(poly_uop_shape_dim(ctx, *a_io, an - 2), rows) ||
      !poly_broadcast_dim_equal(poly_uop_shape_dim(ctx, *a_io, an - 1), cols))
    return false;
  bool can_vector = poly_broadcast_dim_equal(poly_uop_shape_dim(ctx, *b_io, bn - 1), rows);
  int64_t lo, hi;
  poly_uop_minmax(ctx, poly_uop_shape_dim(ctx, *b_io, bn - 1), &lo, &hi);
  bool can_matrix =
      bn >= 2 && lo > 0 && poly_broadcast_dim_equal(poly_uop_shape_dim(ctx, *b_io, bn - 2), rows);
  bool as_vector = can_vector && !(can_matrix && bn >= an);
  if (!as_vector && !can_matrix) return false;
  int ab = an - 2, bb = bn - (as_vector ? 1 : 2), nb = ab > bb ? ab : bb;
  if (nb + 2 > POLY_MAX_DIMS) return false;
  PolyUOp *batch[POLY_MAX_DIMS];
  for (int i = 0; i < nb; i++) {
    PolyUOp *ad = i < nb - ab ? one : poly_uop_shape_dim(ctx, *a_io, i - (nb - ab));
    PolyUOp *bd = i < nb - bb ? one : poly_uop_shape_dim(ctx, *b_io, i - (nb - bb));
    if (poly_broadcast_dim_equal(ad, bd) || poly_broadcast_dim_equal(bd, one))
      batch[i] = ad;
    else if (poly_broadcast_dim_equal(ad, one))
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
  int a_ndim = poly_uop_shape(ctx, a, a_shape);
  int b_ndim = poly_uop_shape(ctx, b, b_shape);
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
    ones[i] = poly_broadcast_shape_const(ctx, 1);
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
  int ndim = poly_uop_shape(ctx, x, shape);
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

static PolyUOp *poly_transpose_last2(PolyCtx *ctx, PolyUOp *x) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = poly_uop_shape(ctx, x, shape);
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
  int ndim = poly_uop_shape(ctx, x, shape);
  if (ndim < 2) return NULL;
  if (shape[ndim - 2] > shape[ndim - 1]) {
    PolyUOp *t = poly_uop_newton_schulz(
        ctx, poly_transpose_last2(ctx, x), steps, coefficients, n_coefficients, eps
    );
    return t ? poly_transpose_last2(ctx, t) : NULL;
  }
  int64_t axes[] = {ndim - 2, ndim - 1};
  PolyUOp *square_sum = poly_sum_axes_root_dtype(ctx, poly_uop_mul(ctx, x, x), axes, 2, true, NULL);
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
  int build_logical = poly_tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical =
      poly_uop_newton_schulz(ctx, src->uop_physical, steps, coefficients, n_coefficients, eps);
  if (!physical) return NULL;
  PolyUOp *logical =
      build_logical
          ? poly_uop_newton_schulz(ctx, src->uop_logical, steps, coefficients, n_coefficients, eps)
          : NULL;
  return poly_tensor_unary_result(ctx, src, logical, physical);
}

static PolyUOp *poly_qr_column(PolyCtx *ctx, PolyUOp *r, int64_t col, bool symbolic_rows) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = poly_uop_shape(ctx, r, shape);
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
  int ndim = poly_uop_shape(ctx, x, shape);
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
                               : poly_arange_default_int(ctx, 0, m, 1);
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
  ndim = poly_uop_shape(ctx, x, shape);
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
  int ndim = poly_uop_shape(ctx, x, shape);
  if (ndim < 2) return NULL;
  *dtype = poly_dtype_is_float(x->dtype) ? x->dtype : poly_dtype_strong(POLY_WEAKFLOAT);
  PolyDType compute = dtype->bitsize < 32 ? POLY_FLOAT32 : *dtype;
  x = poly_linalg_cast_compute(ctx, x, compute);
  *scale = NULL;
  if (!x || !shape[ndim - 2] || !shape[ndim - 1]) return x;
  int64_t axes[] = {ndim - 2, ndim - 1};
  PolyUOp *max = poly_max_axes_root(ctx, poly_uop_abs(ctx, x), axes, per_column ? 1 : 2, true);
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
    alpha = poly_unsqueeze_axis(ctx, poly_diagonal_root(ctx, a, 0, -2, -1), -2);
    beta = poly_unsqueeze_axis(ctx, poly_diagonal_root(ctx, reversed, 0, -2, -1), -2);
    gamma = poly_unsqueeze_axis(ctx, poly_diagonal_root(ctx, b, 0, -2, -1), -2);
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
  /* A packed state like cat(eye, eye) has no backing storage. The usual
   * contiguous() call then returns its input unchanged, but the first
   * precompiled step needs a buffer even for generated data. */
  if (state->op != POLY_OP_CONTIGUOUS && poly_uop_device(state) == POLY_DEVICE_AUTO) {
    state = poly_uop1(ctx, POLY_OP_CONTIGUOUS, state->dtype, state, poly_arg_none());
    if (!state) return NULL;
  }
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
  int ndim = poly_uop_shape(ctx, x, shape);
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
  int ndim = poly_uop_shape(ctx, x, shape);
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
  int ndim = poly_tensor_static_shape(ctx, x, shape);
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
  PolyUOp *diag = poly_diagonal_root(ctx, x, 0, -2, -1), *w, *indices;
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
  int logical = poly_tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return poly_tensor_unary_result(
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
  int build_logical = poly_tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return -1;
  PolyUOp *physical[3], *logical[3] = {0};
  if (build(ctx, src->uop_physical, option, physical) != 0 ||
      (build_logical && build(ctx, src->uop_logical, option, logical) != 0))
    return -1;

  PolyTensor *result[3];
  for (int i = 0; i < (out2 ? 3 : 2); i++) {
    result[i] = poly_tensor_unary_result(ctx, src, logical[i], physical[i]);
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
    starts[i] = poly_broadcast_shape_const(ctx, i == ndim - 2 ? k : 0);
    sizes[i] = i == ndim - 2 ? poly_broadcast_shape_const(ctx, 1) : poly_uop_shape_dim(ctx, x, i);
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
  PolyUOp *rows =
      poly_uop_reshape(ctx, poly_arange_default_int(ctx, 0, m, 1), (int64_t[]){m, 1}, 2);
  PolyUOp *cols = poly_arange_default_int(ctx, 0, n, 1);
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
  if (ndim < 2 || !poly_uop_extent_concrete(poly_uop_shape_dim(ctx, a, ndim - 1), &n) || n <= 0)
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
  int ndim = poly_tensor_static_shape(ctx, x, shape);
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
      !poly_uop_extent_concrete(poly_uop_shape_dim(ctx, x, ndim - 2), &m) ||
      !poly_uop_extent_concrete(poly_uop_shape_dim(ctx, x, ndim - 1), &n) || m != n)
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
  int ndim = poly_tensor_static_shape(ctx, x, shape);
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
  PolyUOp *d = poly_diagonal_root(ctx, lu, 0, -2, -1);
  if (!d || !parity) return -1;
  PolyUOp *sign = poly_reduce_axes_root(ctx, poly_uop_sign(ctx, d), POLY_OP_MUL, &axis, 1, false);
  PolyUOp *zero = poly_uop_const_typed(ctx, dt, 0);
  PolyUOp *one = poly_uop_const_typed(ctx, dt, 1);
  PolyUOp *nonzero = poly_uop_ne(ctx, sign, zero);
  /* Keep log(0) out of the backward graph even for the unselected branch. */
  PolyUOp *abs_d = poly_uop_where(ctx, poly_uop_ne(ctx, d, zero), poly_uop_abs(ctx, d), one);
  PolyUOp *logabs = poly_sum_axes_root(ctx, poly_uop_log(ctx, abs_d), &axis, 1, false);
  if (!nonzero || !logabs) return -1;
  if (logarithmic) {
    out[0] = poly_uop_mul(ctx, parity, sign);
    out[1] = poly_uop_where(ctx, nonzero, logabs, poly_uop_const_typed(ctx, dt, -INFINITY));
    return out[0] && out[1] ? 0 : -1;
  }
  /* Prefer direct multiplication for ordinary inputs and zero pivots.
   * Recover when intermediate products overflow or underflow, even if
   * the final determinant is representable. */
  PolyUOp *product = poly_reduce_axes_root(ctx, d, POLY_OP_MUL, &axis, 1, false);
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
  int a_ndim = poly_uop_shape(ctx, a, a_shape);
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
  int ndim = poly_tensor_static_shape(ctx, x, shape);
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
  int logical = poly_tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return poly_tensor_unary_result(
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
      poly_max_axes_root(ctx, smallest ? poly_uop_elementwise_neg(ctx, x) : x, axes, count, keep);
  if (!v) return NULL;
  if (smallest) v = poly_uop_elementwise_neg(ctx, v);
  /* Hardware max may discard a NaN depending on operand order. */
  PolyUOp *nan = poly_max_axes_root(ctx, poly_uop_isnan(ctx, x), axes, count, keep);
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
    if (ndim && poly_uop_extent_concrete(poly_uop_shape_dim(ctx, x, ax), &size) && !size)
      empty = true;
  }
  PolyDType dt = poly_linalg_compute_dtype(x, NULL);
  PolyUOp *a = poly_uop_abs(ctx, poly_linalg_cast_compute(ctx, x, dt));
  PolyUOp *zero = poly_uop_const_typed(ctx, dt, 0);
  PolyUOp *one = poly_uop_const_typed(ctx, dt, 1);
  if (!a || !zero || !one) return NULL;
  if (p == 0)
    return poly_sum_axes_root(
        ctx, poly_uop_cast(ctx, poly_uop_ne(ctx, a, zero), dt), axes, count, keep
    );
  if (empty && (p < 0 || isinf(p))) return NULL;
  if (empty || p == 1) return poly_sum_axes_root(ctx, a, axes, count, keep);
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
  PolyUOp *sum = poly_sum_axes_root(ctx, terms, axes, count, true);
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
  int logical = poly_tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return poly_tensor_unary_result(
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
  bool empty_m = poly_uop_extent_concrete(poly_uop_shape_dim(ctx, a, ndim - 2), &m) && m == 0;
  bool empty_n = poly_uop_extent_concrete(poly_uop_shape_dim(ctx, a, ndim - 1), &n) && n == 0;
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
    shape[i] =
        i == row || i == col ? poly_broadcast_shape_const(ctx, 1) : poly_uop_shape_dim(ctx, x, i);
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
  int logical = poly_tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return poly_tensor_unary_result(
      ctx, src,
      logical ? matrix_norm_root(ctx, src->uop_logical, order, row_axis, col_axis, keepdim) : NULL,
      matrix_norm_root(ctx, src->uop_physical, order, row_axis, col_axis, keepdim)
  );
}

static PolyUOp *cond_root(PolyCtx *ctx, PolyUOp *x, int order) {
  int64_t shape[POLY_MAX_DIMS];
  int ndim = poly_tensor_static_shape(ctx, x, shape);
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
  int logical = poly_tensor_unary_builds_logical(ctx, src);
  if (logical < 0) return NULL;
  return poly_tensor_unary_result(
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
      !poly_uop_extent_concrete(poly_uop_shape_dim(ctx, a, a_ndim - 2), &m) ||
      !poly_uop_extent_concrete(poly_uop_shape_dim(ctx, a, a_ndim - 1), &n) || m < 0 || n < 0)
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
  PolyUOp *peak = poly_max_axes_root(ctx, sigma, (int64_t[]){ndim - 1}, 1, true);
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
    PolyUOp *lo = poly_uop_cast(ctx, poly_arange_default_int(ctx, 0, 2, 1), POLY_BOOL);
    PolyUOp *pick = poly_uop_eq(ctx, lo, poly_unsqueeze_axis(ctx, small, -1));
    PolyUOp *value = poly_uop_where(ctx, pick, poly_unsqueeze_axis(ctx, b, -1), zero);
    PolyUOp *rhs = poly_uop_mul(ctx, value, poly_uop_where(ctx, lo, boost, shrink));
    PolyUOp *packed[POLY_MAX_DIMS];
    for (int i = 0; i < ndim - 2; i++)
      packed[i] = unpacked[i] = batch[i];
    packed[ndim - 2] = poly_broadcast_shape_const(ctx, m);
    unpacked[ndim - 2] = poly_broadcast_shape_const(ctx, n);
    unpacked[ndim - 1] = poly_uop_shape_dim(ctx, b, ndim - 1);
    unpacked[ndim] = poly_broadcast_shape_const(ctx, 2);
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
  if (out_q == out_r || !poly_tensor_roots_owned_by_ctx(ctx, src)) return -1;
  int build_logical = poly_tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return -1;

  /* The default preserves the pinned Householder graph on both roots. */
  int (*build)(PolyCtx *, PolyUOp *, int, PolyUOp **, PolyUOp **) =
      stable ? qr_scaled : poly_uop_qr_ex;
  PolyUOp *logical_q = NULL, *logical_r = NULL;
  PolyUOp *physical_q = NULL, *physical_r = NULL;
  if (build(ctx, src->uop_physical, mode, &physical_q, &physical_r) != 0 ||
      (build_logical && build(ctx, src->uop_logical, mode, &logical_q, &logical_r) != 0))
    return -1;

  PolyTensor *r = poly_tensor_unary_result(ctx, src, logical_r, physical_r);
  if (!r) return -1;
  if (mode == POLY_QR_R_ONLY) {
    *out_r = r;
    return 0;
  }
  PolyTensor *q = poly_tensor_unary_result(ctx, src, logical_q, physical_q);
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
  if (!poly_tensor_roots_owned_by_ctx(ctx, a) || !poly_tensor_roots_owned_by_ctx(ctx, b))
    return NULL;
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
  return poly_tensor_composite_result(ctx, logical, physical, inputs, 2);
}

PolyTensor *poly_tensor_cholesky(PolyCtx *ctx, PolyTensor *src, int upper) {
  if (!poly_tensor_roots_owned_by_ctx(ctx, src)) return NULL;
  int build_logical = poly_tensor_unary_builds_logical(ctx, src);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_cholesky(ctx, src->uop_physical, upper);
  PolyUOp *logical = build_logical ? poly_uop_cholesky(ctx, src->uop_logical, upper) : NULL;
  return poly_tensor_unary_result(ctx, src, logical, physical);
}

PolyTensor *poly_tensor_cholesky_solve(PolyCtx *ctx, PolyTensor *chol, PolyTensor *b, int upper) {
  if (!poly_tensor_roots_owned_by_ctx(ctx, chol) || !poly_tensor_roots_owned_by_ctx(ctx, b))
    return NULL;
  PolyTensor *inputs[2] = {chol, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_cholesky_solve(ctx, chol->uop_physical, b->uop_physical, upper);
  PolyUOp *logical =
      build_logical ? poly_uop_cholesky_solve(ctx, chol->uop_logical, b->uop_logical, upper) : NULL;
  return poly_tensor_composite_result(ctx, logical, physical, inputs, 2);
}

PolyTensor *poly_tensor_solve(PolyCtx *ctx, PolyTensor *a, PolyTensor *b) {
  if (!poly_tensor_roots_owned_by_ctx(ctx, a) || !poly_tensor_roots_owned_by_ctx(ctx, b))
    return NULL;
  PolyTensor *inputs[2] = {a, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = poly_uop_solve(ctx, a->uop_physical, b->uop_physical);
  PolyUOp *logical = build_logical ? poly_uop_solve(ctx, a->uop_logical, b->uop_logical) : NULL;
  return poly_tensor_composite_result(ctx, logical, physical, inputs, 2);
}

static PolyTensor *tensor_min_norm(
    PolyCtx *ctx,
    PolyTensor *a,
    PolyTensor *b,
    const double *rcond
) {
  if (!poly_tensor_roots_owned_by_ctx(ctx, a) || (b && !poly_tensor_roots_owned_by_ctx(ctx, b)))
    return NULL;
  PolyTensor *inputs[2] = {a, b};
  int count = b ? 2 : 1;
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, count);
  if (build_logical < 0) return NULL;
  PolyUOp *physical = linalg_min_norm(ctx, a->uop_physical, b ? b->uop_physical : NULL, rcond);
  PolyUOp *logical =
      build_logical ? linalg_min_norm(ctx, a->uop_logical, b ? b->uop_logical : NULL, rcond) : NULL;
  return poly_tensor_composite_result(ctx, logical, physical, inputs, count);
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

TENSOR_UNARY_COMPOSITION(svdvals, svdvals_root)
TENSOR_UNARY_COMPOSITION(det, determinant_root)
TENSOR_UNARY_COMPOSITION(inv, inverse_root)
#undef TENSOR_UNARY_COMPOSITION
