#include "tensor_internal.h"
#include "mixin/creation.h"
#include "mixin/composite.h"
#include "mixin/elementwise.h"
#include "mixin/movement.h"
#include "uop/ops.h"
#include <limits.h>

/* OpMixin.masked_select. The prefix histogram counts how far to advance
 * between hits. Its cumulative sum indexes the original flattened input.
 * Only the dynamic-size frontend reads the count back before this call. */
static PolyUOp *masked_select_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *mask,
    int64_t size,
    bool fixed,
    PolyArg fill
) {
  int64_t shape[POLY_MAX_DIMS];
  int rank = poly_tensor_static_shape(ctx, x, shape);
  if (rank < 0 || !mask || !poly_dtype_is_bool(mask->dtype) || size < 0) return NULL;
  mask = poly_uop_broadcast_to(ctx, mask, shape, rank);
  if (!mask) return NULL;
  mask = poly_uop_flatten(ctx, mask);
  x = poly_uop_flatten(ctx, x);
  if (!x || !mask) return NULL;
  PolyUOp *prefix = poly_uop_split_cumalu(ctx, mask, 0, POLY_OP_ADD);
  PolyUOp *counts = poly_uop_full_int_dtype(ctx, &size, 1, 0, POLY_INT32);
  int64_t n = poly_uop_numel(ctx, mask);
  PolyUOp *one = poly_uop_full_int_dtype(ctx, &n, 1, 1, POLY_INT32);
  if (!prefix || !counts || !one) return NULL;
  counts = poly_uop_scatter(ctx, counts, 0, prefix, one, "add");
  PolyUOp *indices = poly_uop_split_cumalu(ctx, counts, 0, POLY_OP_ADD);
  PolyUOp *out = indices ? poly_uop_index_select(ctx, x, 0, indices) : NULL;
  if (!fixed || !out) return out;
  PolyUOp *length = poly_uop_sum_reduce(ctx, mask, 0, 0);
  PolyUOp *positions = poly_arange_default_int(ctx, 0, size, 1);
  PolyUOp *valid = poly_uop_gt(ctx, length, positions);
  /* Cast only the fill. Promoting selected integers to float loses low bits. */
  PolyUOp *padding = poly_uop_const_dtype(ctx, fill, x->dtype);
  return padding ? poly_uop_where(ctx, valid, out, padding) : NULL;
}

PolyTensor *poly_tensor_masked_select(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *mask,
    int64_t size,
    bool fixed,
    PolyArg fill
) {
  PolyTensor *inputs[] = {x, mask};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (logical < 0) return NULL;
  PolyUOp *p = masked_select_root(ctx, x->uop_physical, mask->uop_physical, size, fixed, fill);
  PolyUOp *l = logical
                   ? masked_select_root(ctx, x->uop_logical, mask->uop_logical, size, fixed, fill)
                   : NULL;
  return poly_tensor_composite_result(ctx, l, p, inputs, 2);
}

static PolyUOp *nonzero_root(PolyCtx *ctx, PolyUOp *x, int64_t size, bool fixed, PolyArg fill) {
  int64_t shape[POLY_MAX_DIMS], dims[POLY_MAX_DIMS];
  int rank = poly_tensor_static_shape(ctx, x, shape);
  if (rank < 0 || size < 0 || (rank && size > INT64_MAX / rank)) return NULL;
  int64_t result[] = {size, rank};
  if (!rank) return poly_uop_full_int_dtype(ctx, result, 2, 0, POLY_INT32);
  PolyUOp *mask = poly_uop_ne(ctx, x, poly_uop_const(ctx, poly_arg_int(0), POLY_WEAKINT));
  mask = poly_uop_flatten(ctx, mask);
  if (!mask) return NULL;
  int64_t expanded[] = {poly_uop_numel(ctx, mask), rank};
  if (expanded[0] < 0 || expanded[0] > INT64_MAX / rank) return NULL;
  PolyUOp *coords[POLY_MAX_DIMS];
  for (int i = 0; i < rank; i++)
    dims[i] = 1;
  for (int i = 0; i < rank; i++) {
    dims[i] = shape[i];
    PolyUOp *v = poly_arange_default_int(ctx, 0, shape[i], 1);
    v = poly_uop_reshape(ctx, v, dims, rank);
    coords[i] = poly_uop_flatten(ctx, poly_uop_expand(ctx, v, shape, rank));
    if (!coords[i]) return NULL;
    dims[i] = 1;
  }
  PolyUOp *indices = poly_uop_stack_axis(ctx, coords, rank, 1);
  mask = poly_uop_expand(ctx, poly_unsqueeze_axis(ctx, mask, 1), expanded, 2);
  PolyUOp *out = masked_select_root(ctx, indices, mask, size * rank, fixed, fill);
  return out ? poly_uop_reshape(ctx, out, result, 2) : NULL;
}

PolyTensor *poly_tensor_nonzero(
    PolyCtx *ctx,
    PolyTensor *x,
    int64_t size,
    bool fixed,
    PolyArg fill
) {
  int logical = poly_tensor_unary_builds_logical(ctx, x);
  if (logical < 0) return NULL;
  PolyUOp *p = nonzero_root(ctx, x->uop_physical, size, fixed, fill);
  PolyUOp *l = logical ? nonzero_root(ctx, x->uop_logical, size, fixed, fill) : NULL;
  return poly_tensor_unary_result(ctx, x, l, p);
}

/* RandMixin.multinomial draws once for both roots. Replacement uses inverse
 * CDF sampling. Without replacement each category gets one exponential key. */
static PolyUOp *multinomial_root(
    PolyCtx *ctx,
    PolyUOp *w,
    PolyUOp *uniform,
    int64_t samples,
    bool cdf,
    bool vector
) {
  if (vector) w = poly_unsqueeze_axis(ctx, w, 0);
  if (!w || !uniform) return NULL;
  PolyUOp *indices = NULL;
  if (cdf) {
    int64_t dims[2];
    if (poly_uop_shape(ctx, w, dims) != 2 || !dims[1]) return NULL;
    PolyUOp *cw = poly_uop_cast(ctx, poly_uop_split_cumalu(ctx, w, 1, POLY_OP_ADD), POLY_FLOAT32);
    int64_t last[2][2] = {{0, dims[0]}, {dims[1] - 1, dims[1]}};
    PolyUOp *last_column = poly_uop_shrink(ctx, cw, last, 2);
    PolyUOp *total = poly_unsqueeze_axis(ctx, poly_uop_reshape(ctx, last_column, dims, 1), 1);
    PolyUOp *hits = poly_uop_ge(ctx, uniform, poly_uop_div(ctx, cw, total));
    indices = poly_uop_sum_reduce(ctx, hits, 2, 0);
    indices = poly_uop_permute(ctx, indices, (int64_t[]){1, 0}, 2);
  } else {
    PolyUOp *scores = poly_uop_div(ctx, poly_uop_alu1(ctx, POLY_OP_LOG2, uniform), w);
    PolyUOp *values;
    if (poly_uop_topk(ctx, scores, samples, 1, 1, 1, &values, &indices)) return NULL;
  }
  if (vector) indices = poly_uop_reshape(ctx, indices, &samples, 1);
  return poly_uop_cast(ctx, indices, POLY_INT32);
}

PolyTensor *poly_tensor_multinomial(
    PolyCtx *ctx,
    PolyTensor *x,
    int64_t samples,
    bool replacement
) {
  int64_t shape[POLY_MAX_DIMS];
  if (poly_tensor_unary_builds_logical(ctx, x) < 0 || samples <= 0) return NULL;
  int rank = poly_tensor_static_shape(ctx, x->uop_physical, shape);
  if (rank < 1 || rank > 2 || !shape[rank - 1] || (!replacement && samples > shape[rank - 1]))
    return NULL;
  bool vector = rank == 1, cdf = replacement || samples == 1;
  int64_t rows = vector ? 1 : shape[0];
  int64_t draw[] = {samples, rows, 1};
  int64_t keys[] = {rows, shape[rank - 1]};
  PolyTensor *uniform =
      poly_tensor_rand(ctx, cdf ? draw : keys, cdf ? 3 : 2, POLY_FLOAT32, x->device, 1);
  if (!uniform) return NULL;
  PolyTensor *inputs[] = {x, uniform};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  PolyTensor *out = NULL;
  if (logical >= 0) {
    PolyUOp *p =
        multinomial_root(ctx, x->uop_physical, uniform->uop_physical, samples, cdf, vector);
    PolyUOp *l =
        logical ? multinomial_root(ctx, x->uop_logical, uniform->uop_logical, samples, cdf, vector)
                : NULL;
    out = poly_tensor_composite_result(ctx, l, p, inputs, 2);
  }
  poly_tensor_release(uniform);
  return out;
}
