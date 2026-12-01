/* nn.c — Reusable raw-UOp and paired-Tensor layer programs. */

#include "nn/nn.h"
#include "tensor.h" /* poly_uop_mean_reduce */
#include "engine/schedule.h" /* poly_uop_reshape, poly_uop_permute, poly_uop_expand */
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Polygrad retains a portable logical twin, but default execution follows the
 * same ordered Tensor.uop construction as pinned Tensor._apply_uop
 * (tinygrad/tensor.py:128-140). Layer programs therefore run independently
 * over the exact logical and physical occurrences; neither root is recovered
 * from the other. */
static PolyTensor *nn_tensor_result(
    PolyCtx *ctx,
    PolyUOp *logical,
    PolyUOp *physical,
    PolyTensor **inputs,
    int n_inputs
) {
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, n_inputs);
  if (build_logical < 0 || !physical || (build_logical && !logical) ||
      (logical && !poly_ctx_owns_ptr(ctx, logical)) || !poly_ctx_owns_ptr(ctx, physical))
    return NULL;
  PolyDevice device = POLY_DEVICE_AUTO;
  for (int i = 0; i < n_inputs; i++) {
    PolyTensor *input = inputs[i];
    if (!input) continue;
    if (input->device != POLY_DEVICE_AUTO) {
      if (device != POLY_DEVICE_AUTO && device != input->device) return NULL;
      device = input->device;
    }
  }
  PolyTensor *out = poly_tensor_create_result(
      ctx, inputs, n_inputs, logical, physical, POLY_TENSOR_VALUE, device
  );
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

/* nn.LSTMCell: gate order is input, forget, candidate, output. There is no
 * recurrent executor: callers connect the returned state into the next call. */
int poly_uop_lstm_cell(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *h,
    PolyUOp *c,
    PolyUOp *weight_ih,
    PolyUOp *weight_hh,
    PolyUOp *bias_ih,
    PolyUOp *bias_hh,
    PolyUOp **new_h,
    PolyUOp **new_c
) {
  if (!new_h || !new_c || new_h == new_c) return -1;
  *new_h = *new_c = NULL;
  if (!ctx || !x || !weight_ih || !weight_hh || (!!h != !!c)) return -1;
  if (poly_uop_ndim(ctx, x) != 2 || poly_uop_ndim(ctx, weight_hh) != 2) return -1;
  const int64_t *xs = poly_uop_max_shape_dims(ctx, x),
                *ws = poly_uop_max_shape_dims(ctx, weight_hh);
  if (!xs || !ws || ws[1] <= 0 || ws[1] > INT64_MAX / 4 || ws[0] != 4 * ws[1]) return -1;
  int64_t batch = xs[0], hidden = ws[1];
  if (!h) {
    PolyUOp *zero = poly_uop_const_typed(ctx, x->dtype, 0);
    h = poly_uop_expand(
        ctx, poly_uop_reshape(ctx, zero, (int64_t[]){1, 1}, 2), (int64_t[]){batch, hidden}, 2
    );
    c = h;
  }
  PolyUOp *gates = poly_uop_add(
      ctx, poly_uop_linear_apply(ctx, x, weight_ih, bias_ih),
      poly_uop_linear_apply(ctx, h, weight_hh, bias_hh)
  );
  if (!gates) return -1;
  PolyUOp *parts[4];
  for (int i = 0; i < 4; i++) {
    parts[i] =
        poly_uop_shrink(ctx, gates, (int64_t[][2]){{0, batch}, {i * hidden, (i + 1) * hidden}}, 2);
    parts[i] = i == 2 ? poly_uop_tanh(ctx, parts[i]) : poly_uop_sigmoid(ctx, parts[i]);
    if (!parts[i]) return -1;
  }
  PolyUOp *nc =
      poly_uop_add(ctx, poly_uop_mul(ctx, parts[1], c), poly_uop_mul(ctx, parts[0], parts[2]));
  PolyUOp *nh = poly_uop_mul(ctx, parts[3], poly_uop_tanh(ctx, nc));
  if (!nc || !nh) return -1;
  *new_h = nh;
  *new_c = nc;
  return 0;
}

int poly_tensor_lstm_cell(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *h,
    PolyTensor *c,
    PolyTensor *weight_ih,
    PolyTensor *weight_hh,
    PolyTensor *bias_ih,
    PolyTensor *bias_hh,
    PolyTensor **new_h,
    PolyTensor **new_c
) {
  if (!new_h || !new_c || new_h == new_c) return -1;
  *new_h = *new_c = NULL;
  if (!ctx || !x || !weight_ih || !weight_hh || (!!h != !!c)) return -1;
  PolyTensor *inputs[] = {x, weight_ih, weight_hh, h, c, bias_ih, bias_hh};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 7);
  if (logical < 0) return -1;
  PolyUOp *hp = NULL, *cp = NULL, *hl = NULL, *cl = NULL;
  if (poly_uop_lstm_cell(
          ctx, x->uop_physical, h ? h->uop_physical : NULL, c ? c->uop_physical : NULL,
          weight_ih->uop_physical, weight_hh->uop_physical, bias_ih ? bias_ih->uop_physical : NULL,
          bias_hh ? bias_hh->uop_physical : NULL, &hp, &cp
      ) != 0)
    return -1;
  if (logical &&
      poly_uop_lstm_cell(
          ctx, x->uop_logical, h ? h->uop_logical : NULL, c ? c->uop_logical : NULL,
          weight_ih->uop_logical, weight_hh->uop_logical, bias_ih ? bias_ih->uop_logical : NULL,
          bias_hh ? bias_hh->uop_logical : NULL, &hl, &cl
      ) != 0)
    return -1;
  PolyTensor *ht = nn_tensor_result(ctx, hl, hp, inputs, 7);
  PolyTensor *ct = ht ? nn_tensor_result(ctx, cl, cp, inputs, 7) : NULL;
  if (!ct) {
    poly_tensor_release(ht);
    return -1;
  }
  *new_h = ht;
  *new_c = ct;
  return 0;
}

/* Linear */

/* Gated delta rule: HF's chunked equations, using block triangular inversion.
 * The finite geometric series is algebraically exact but unstable in F32:
 * normalized, correlated keys can make powers of the lower triangle enormous.
 * [[A,0],[C,D]]^-1 = [[A^-1,0],[-D^-1 C A^-1,D^-1]] avoids those powers.
 * Independent diagonal blocks are batched at each level, not solved rowwise. */
static PolyUOp *delta_slice(PolyCtx *ctx, PolyUOp *x, int axis, int64_t lo, int64_t hi) {
  if (!x) return NULL;
  int n = poly_uop_ndim(ctx, x);
  const int64_t *shape = poly_uop_max_shape_dims(ctx, x);
  int64_t bounds[POLY_MAX_DIMS][2];
  if (!shape || axis < 0 || axis >= n) return NULL;
  for (int i = 0; i < n; i++) {
    bounds[i][0] = 0;
    bounds[i][1] = shape[i];
  }
  bounds[axis][0] = lo;
  bounds[axis][1] = hi;
  return poly_uop_shrink(ctx, x, bounds, n);
}

static PolyUOp *delta_transpose(PolyCtx *ctx, PolyUOp *x) {
  if (!x) return NULL;
  int n = poly_uop_ndim(ctx, x);
  int64_t order[POLY_MAX_DIMS];
  if (n < 2) return NULL;
  for (int i = 0; i < n; i++)
    order[i] = i;
  order[n - 1] = n - 2;
  order[n - 2] = n - 1;
  return poly_uop_permute(ctx, x, order, n);
}

static PolyUOp *delta_inverse(PolyCtx *ctx, PolyUOp *lower, int64_t batches, int n) {
  PolyUOp *inv = poly_uop_full(ctx, (int64_t[]){batches, n, 1, 1}, 4, 1);
  for (int w = 1; w < n; w *= 2) {
    int count = n / (2 * w);
    PolyUOp *as[32], *ds[32], *cs[32];
    for (int j = 0; j < count; j++) {
      as[j] = poly_uop_reshape(
          ctx, delta_slice(ctx, inv, 1, 2 * j, 2 * j + 1), (int64_t[]){batches, w, w}, 3
      );
      ds[j] = poly_uop_reshape(
          ctx, delta_slice(ctx, inv, 1, 2 * j + 1, 2 * j + 2), (int64_t[]){batches, w, w}, 3
      );
      cs[j] = delta_slice(
          ctx, delta_slice(ctx, lower, 1, (2 * j + 1) * w, (2 * j + 2) * w), 2, 2 * j * w,
          (2 * j + 1) * w
      );
    }
    PolyUOp *a = poly_uop_stack_axis(ctx, as, count, 1);
    PolyUOp *d = poly_uop_stack_axis(ctx, ds, count, 1);
    PolyUOp *c = poly_uop_stack_axis(ctx, cs, count, 1);
    if (w > 1) c = poly_uop_dot(ctx, poly_uop_dot(ctx, d, c), a);
    c = poly_uop_mul(ctx, c, poly_uop_const_typed(ctx, POLY_FLOAT32, -1));
    PolyUOp *zero = poly_uop_full(ctx, (int64_t[]){batches, count, w, w}, 4, 0);
    PolyUOp *top = poly_uop_cat(ctx, (PolyUOp *[]){a, zero}, 2, 3);
    PolyUOp *bottom = poly_uop_cat(ctx, (PolyUOp *[]){c, d}, 2, 3);
    /* Store each level once: reusing its slices must not duplicate its solves. */
    inv = poly_uop_contiguous(ctx, poly_uop_cat(ctx, (PolyUOp *[]){top, bottom}, 2, 2));
    if (!inv) return NULL;
  }
  return poly_uop_reshape(ctx, inv, (int64_t[]){batches, n, n}, 3);
}

static PolyUOp *delta_normalize(PolyCtx *ctx, PolyUOp *x) {
  PolyUOp *sq = poly_uop_sum_reduce(ctx, poly_uop_mul(ctx, x, x), 3, true);
  return poly_uop_mul(
      ctx, x,
      poly_uop_rsqrt(ctx, poly_uop_add(ctx, sq, poly_uop_const_typed(ctx, POLY_FLOAT32, 1e-6)))
  );
}

static int delta_roots(
    PolyCtx *ctx,
    PolyUOp **x,
    int chunk,
    bool normalize,
    const int64_t *dims,
    int64_t width,
    PolyUOp **out,
    PolyUOp **final
) {
  int64_t b = dims[0], t = dims[1], h = dims[2], kdim = dims[3];
  int64_t chunks = (t + chunk - 1) / chunk, length = chunks * chunk, groups;
  if (__builtin_mul_overflow(b, h, &groups) || __builtin_mul_overflow(groups, chunks, &groups))
    return -1;
  PolyUOp *q = poly_uop_cast(ctx, x[0], POLY_FLOAT32), *k = poly_uop_cast(ctx, x[1], POLY_FLOAT32);
  if (normalize) {
    q = delta_normalize(ctx, q);
    k = delta_normalize(ctx, k);
  }
  q = poly_uop_mul(ctx, q, poly_uop_const_typed(ctx, POLY_FLOAT32, 1.0 / sqrt((double)kdim)));
  PolyUOp *src[] = {
      q, k, poly_uop_cast(ctx, x[2], POLY_FLOAT32), poly_uop_cast(ctx, x[3], POLY_FLOAT32),
      poly_uop_cast(ctx, x[4], POLY_FLOAT32)};
  for (int i = 0; i < 5; i++) {
    int rank = i < 3 ? 4 : 3;
    int64_t order[] = {0, 2, 1, 3}, pads[][2] = {{0, 0}, {0, 0}, {0, length - t}, {0, 0}};
    src[i] = poly_uop_pad(ctx, poly_uop_permute(ctx, src[i], order, rank), pads, rank);
    if (i < 3)
      src[i] = poly_uop_reshape(ctx, src[i], (int64_t[]){groups, chunk, i == 2 ? width : kdim}, 3);
    else
      src[i] = poly_uop_reshape(ctx, src[i], (int64_t[]){groups, chunk}, 2);
  }
  q = src[0];
  k = src[1];
  PolyUOp *g = poly_uop_cumalu(ctx, src[3], 1, POLY_OP_ADD);
  PolyUOp *beta = poly_uop_reshape(ctx, src[4], (int64_t[]){groups, chunk, 1}, 3);
  PolyUOp *kb = poly_uop_mul(ctx, k, beta), *vb = poly_uop_mul(ctx, src[2], beta);
  PolyUOp *gx = poly_uop_reshape(ctx, g, (int64_t[]){groups, chunk, 1}, 3);
  PolyUOp *gy = poly_uop_reshape(ctx, g, (int64_t[]){groups, 1, chunk}, 3);
  /* Mask before exp: upper-triangle decay differences can overflow. */
  PolyUOp *mask = poly_uop_tril(ctx, poly_uop_full(ctx, (int64_t[]){chunk, chunk}, 2, 1), 0);
  mask = poly_uop_cast(ctx, mask, POLY_BOOL);
  PolyUOp *decay = poly_uop_exp(
      ctx,
      poly_uop_where(
          ctx, mask, poly_uop_sub(ctx, gx, gy), poly_uop_const_typed(ctx, POLY_FLOAT32, -INFINITY)
      )
  );
  PolyUOp *lower = poly_uop_tril(
      ctx, poly_uop_mul(ctx, poly_uop_dot(ctx, kb, delta_transpose(ctx, k)), decay), -1
  );
  PolyUOp *inverse = delta_inverse(ctx, lower, groups, chunk);
  PolyUOp *values = poly_uop_contiguous(ctx, poly_uop_dot(ctx, inverse, vb));
  PolyUOp *keys = poly_uop_contiguous(
      ctx, poly_uop_dot(ctx, inverse, poly_uop_mul(ctx, kb, poly_uop_exp(ctx, gx)))
  );
  PolyUOp *attn = poly_uop_contiguous(
      ctx, poly_uop_mul(ctx, poly_uop_dot(ctx, q, delta_transpose(ctx, k)), decay)
  );
  q = poly_uop_mul(ctx, q, poly_uop_exp(ctx, gx));
  PolyUOp *last = delta_slice(ctx, g, 1, chunk - 1, chunk);
  k = poly_uop_mul(
      ctx, k,
      poly_uop_reshape(
          ctx, poly_uop_exp(ctx, poly_uop_sub(ctx, last, g)), (int64_t[]){groups, chunk, 1}, 3
      )
  );
  PolyUOp *state = x[5] ? poly_uop_cast(ctx, x[5], POLY_FLOAT32)
                        : poly_uop_full(ctx, (int64_t[]){b, h, kdim, width}, 4, 0);
  PolyUOp *parts[5] = {q, k, values, keys, attn};
  for (int i = 0; i < 5; i++)
    parts[i] = poly_uop_reshape(
        ctx, parts[i], (int64_t[]){b, h, chunks, chunk, i == 4 ? chunk : (i == 2 ? width : kdim)}, 5
    );
  last = poly_uop_reshape(ctx, poly_uop_exp(ctx, last), (int64_t[]){b, h, chunks, 1, 1}, 5);
  PolyUOp **outputs = calloc((size_t)chunks, sizeof(*outputs));
  if (!outputs) return -1;
  for (int64_t j = 0; j < chunks; j++) {
    PolyUOp *p[5];
    for (int i = 0; i < 5; i++)
      p[i] = poly_uop_reshape(
          ctx, delta_slice(ctx, parts[i], 2, j, j + 1),
          (int64_t[]){b, h, chunk, i == 4 ? chunk : (i == 2 ? width : kdim)}, 4
      );
    PolyUOp *v = poly_uop_contiguous(ctx, poly_uop_sub(ctx, p[2], poly_uop_dot(ctx, p[3], state)));
    outputs[j] = poly_uop_contiguous(
        ctx, poly_uop_add(ctx, poly_uop_dot(ctx, p[0], state), poly_uop_dot(ctx, p[4], v))
    );
    PolyUOp *d =
        poly_uop_reshape(ctx, delta_slice(ctx, last, 2, j, j + 1), (int64_t[]){b, h, 1, 1}, 4);
    state = poly_uop_contiguous(
        ctx, poly_uop_add(
                 ctx, poly_uop_mul(ctx, state, d), poly_uop_dot(ctx, delta_transpose(ctx, p[1]), v)
             )
    );
    if (!outputs[j] || !state) {
      free(outputs);
      return -1;
    }
  }
  PolyUOp *result = poly_uop_cat(ctx, outputs, (int)chunks, 2);
  free(outputs);
  result = delta_slice(ctx, result, 2, 0, t);
  result = poly_uop_permute(ctx, result, (int64_t[]){0, 2, 1, 3}, 4);
  *out = poly_uop_cast(ctx, result, x[0]->dtype);
  *final = state;
  return *out && *final ? 0 : -1;
}

int poly_tensor_gated_delta_rule(
    PolyCtx *ctx,
    PolyTensor *q,
    PolyTensor *k,
    PolyTensor *v,
    PolyTensor *g,
    PolyTensor *beta,
    PolyTensor *state,
    int chunk,
    bool normalize,
    PolyTensor **output,
    PolyTensor **final_state
) {
  if (!output || !final_state || output == final_state) return -1;
  *output = *final_state = NULL;
  if (!ctx || !q || !k || !v || !g || !beta || chunk < 1 || chunk > 64 || (chunk & (chunk - 1)))
    return -1;
  PolyTensor *inputs[] = {q, k, v, g, beta, state};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 6);
  if (logical < 0) return -1;
  int64_t shapes[6][4] = {{0}};
  for (int i = 0; i < 6; i++) {
    if (!inputs[i]) continue;
    PolyUOp *u = inputs[i]->uop_physical;
    int rank = i == 3 || i == 4 ? 3 : 4;
    if (!u || !poly_dtype_is_float(u->dtype) || poly_uop_ndim(ctx, u) != rank) return -1;
    for (int j = 0; j < rank; j++) {
      PolyUOp *d = poly_uop_shape_dim(ctx, u, j);
      if (!d || d->op != POLY_OP_CONST || d->arg.i <= 0) return -1;
      shapes[i][j] = d->arg.i;
    }
  }
  for (int i = 1; i < 5; i++)
    for (int j = 0; j < 3; j++)
      if (shapes[i][j] != shapes[0][j]) return -1;
  if (shapes[0][3] != shapes[1][3] || shapes[0][1] > INT_MAX - 64) return -1;
  int64_t ss[] = {shapes[0][0], shapes[0][2], shapes[0][3], shapes[2][3]};
  if (state && memcmp(ss, shapes[5], sizeof(ss))) return -1;
  PolyUOp *roots[6], *op = NULL, *sp = NULL, *ol = NULL, *sl = NULL;
  for (int i = 0; i < 6; i++)
    roots[i] = inputs[i] ? inputs[i]->uop_physical : NULL;
  if (delta_roots(ctx, roots, chunk, normalize, shapes[0], shapes[2][3], &op, &sp)) return -1;
  if (logical) {
    for (int i = 0; i < 6; i++)
      roots[i] = inputs[i] ? inputs[i]->uop_logical : NULL;
    if (delta_roots(ctx, roots, chunk, normalize, shapes[0], shapes[2][3], &ol, &sl)) return -1;
  }
  PolyTensor *o = nn_tensor_result(ctx, ol, op, inputs, 6),
             *s = o ? nn_tensor_result(ctx, sl, sp, inputs, 6) : NULL;
  if (!s) {
    poly_tensor_release(o);
    return -1;
  }
  *output = o;
  *final_state = s;
  return 0;
}

PolyUOp *poly_uop_linear_apply(PolyCtx *ctx, PolyUOp *x, PolyUOp *w, PolyUOp *b) {
  if (!ctx || !x || !w) return NULL;
  int64_t perm[] = {1, 0};
  PolyUOp *out = poly_uop_dot(ctx, x, poly_uop_permute(ctx, w, perm, 2));
  if (!out) return NULL;
  if (b) out = poly_uop_add(ctx, out, b);
  return out;
}

PolyTensor *poly_tensor_linear_apply(PolyCtx *ctx, PolyTensor *x, PolyTensor *w, PolyTensor *b) {
  if (!ctx || !x || !w) return NULL;
  PolyTensor *inputs[3] = {x, w, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, b ? 3 : 2);
  if (build_logical < 0) return NULL;
  /* Pinned nn.Linear stores (out,in), transposes it, then calls Tensor.linear;
   * Tensor.linear is dot followed by optional add
   * (nn/__init__.py:156-177; mixin/__init__.py:1335-1350). */
  PolyUOp *physical =
      poly_uop_linear_apply(ctx, x->uop_physical, w->uop_physical, b ? b->uop_physical : NULL);
  PolyUOp *logical =
      build_logical
          ? poly_uop_linear_apply(ctx, x->uop_logical, w->uop_logical, b ? b->uop_logical : NULL)
          : NULL;
  return nn_tensor_result(ctx, logical, physical, inputs, b ? 3 : 2);
}

/* LayerNorm */

PolyUOp *poly_uop_layernorm_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    int axis,
    double eps
) {
  int64_t a = axis;
  return poly_uop_layernorm_axes_apply(ctx, x, w, b, &a, 1, eps);
}

PolyUOp *poly_uop_layernorm_axes_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    const int64_t *axes,
    int n_axes,
    double eps
) {
  if (!ctx || !x || n_axes < 0 || n_axes > POLY_MAX_DIMS || (n_axes && !axes)) return NULL;
  int64_t reduce_axes[POLY_MAX_DIMS];
  if (n_axes) memcpy(reduce_axes, axes, (size_t)n_axes * sizeof(int64_t));
  /* nn.LayerNorm / Tensor.layernorm: reduce the declared axes together,
   * preserving the centered value and the input accumulation/cast rules. */
  PolyUOp *mean = poly_uop_mean_axes(ctx, x, reduce_axes, n_axes, true);
  PolyUOp *centered = poly_uop_sub(ctx, x, mean);
  PolyUOp *sq = poly_uop_alu2(ctx, POLY_OP_MUL, centered, centered);
  PolyUOp *var = poly_uop_mean_axes(ctx, sq, reduce_axes, n_axes, true);
  PolyUOp *normed = poly_uop_mul(
      ctx, centered,
      poly_uop_rsqrt(ctx, poly_uop_add(ctx, var, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, eps)))
  );

  if (w) normed = poly_uop_mul(ctx, normed, w);
  if (b) normed = poly_uop_add(ctx, normed, b);

  return normed;
}

PolyTensor *poly_tensor_layernorm_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    int axis,
    double eps
) {
  int64_t a = axis;
  return poly_tensor_layernorm_axes_apply(ctx, x, w, b, &a, 1, eps);
}

PolyTensor *poly_tensor_layernorm_axes_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    const int64_t *axes,
    int n_axes,
    double eps
) {
  if (!ctx || !x || (!!w != !!b)) return NULL;
  PolyTensor *inputs[3] = {x, w, b};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, w ? 3 : 1);
  if (build_logical < 0) return NULL;
  /* Pinned LayerNorm first runs Tensor.layernorm, then applies the affine
   * weight and bias (nn/__init__.py:235-261; mixin/__init__.py:1548-1564). */
  PolyUOp *physical = poly_uop_layernorm_axes_apply(
      ctx, x->uop_physical, w ? w->uop_physical : NULL, b ? b->uop_physical : NULL, axes, n_axes,
      eps
  );
  PolyUOp *logical = build_logical ? poly_uop_layernorm_axes_apply(
                                         ctx, x->uop_logical, w ? w->uop_logical : NULL,
                                         b ? b->uop_logical : NULL, axes, n_axes, eps
                                     )
                                   : NULL;
  return nn_tensor_result(ctx, logical, physical, inputs, w ? 3 : 1);
}

/* RMSNorm */

PolyUOp *poly_uop_groupnorm_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    int groups,
    double eps
) {
  if (!ctx || !x || groups <= 0) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  int64_t shape[POLY_MAX_DIMS], affine[POLY_MAX_DIMS];
  PolyUOp *dims[POLY_MAX_DIMS];
  if (ndim < 2 || ndim > POLY_MAX_DIMS) return NULL;
  for (int i = 0; i < ndim; i++) {
    dims[i] = poly_uop_shape_dim(ctx, x, i);
    if (!dims[i] || (i && poly_uop_const_i64(dims[i], &shape[i]) != 0)) return NULL;
    affine[i] = i == 1 ? shape[i] : 1;
  }
  int64_t count = poly_shape_numel_checked(shape + 1, ndim - 1);
  if (count < 0 || shape[1] % groups || count % groups) return NULL;
  /* nn.GroupNorm reshapes channels/spatial dimensions into groups, then
   * invokes the same LayerNorm program. Affine parameters remain per-channel. */
  /* The batch is not reduced or folded into a group. Preserve its actual
   * shape expression, as GroupNorm.reshape(x.shape[0], groups, -1) does. */
  PolyUOp *group_shape[] = {
      dims[0], poly_uop_const_int(ctx, groups), poly_uop_const_int(ctx, count / groups)};
  PolyUOp *flat = poly_uop_reshape_symbolic(ctx, x, group_shape, 3);
  PolyUOp *out = poly_uop_reshape_symbolic(
      ctx, poly_uop_layernorm_apply(ctx, flat, NULL, NULL, -1, eps), dims, ndim
  );
  if (!w || !b) return out;
  return poly_uop_add(
      ctx, poly_uop_mul(ctx, out, poly_uop_reshape(ctx, w, affine, ndim)),
      poly_uop_reshape(ctx, b, affine, ndim)
  );
}

PolyTensor *poly_tensor_groupnorm_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    int groups,
    double eps
) {
  if (!ctx || !x) return NULL;
  PolyTensor *inputs[] = {x, w, b};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 3);
  if (logical < 0) return NULL;
  PolyUOp *p = poly_uop_groupnorm_apply(
      ctx, x->uop_physical, w ? w->uop_physical : NULL, b ? b->uop_physical : NULL, groups, eps
  );
  PolyUOp *l = logical ? poly_uop_groupnorm_apply(
                             ctx, x->uop_logical, w ? w->uop_logical : NULL,
                             b ? b->uop_logical : NULL, groups, eps
                         )
                       : NULL;
  return nn_tensor_result(ctx, l, p, inputs, 3);
}

/* nn.BatchNorm.calc_stats: variance uses a detached mean, not a detached x.
 * Inference broadcasts running variance while leaving the mean channel-shaped. */
static int batchnorm_stats(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *running_mean,
    PolyUOp *running_var,
    bool training,
    PolyUOp **mean,
    PolyUOp **var
) {
  if (!ctx || !x || (!!running_mean != !!running_var)) return -1;
  int ndim = poly_uop_ndim(ctx, x);
  if (ndim < 2 || ndim > POLY_MAX_DIMS) return -1;
  PolyUOp *shape[POLY_MAX_DIMS];
  int64_t axes[POLY_MAX_DIMS];
  int n_axes = 0;
  for (int i = 0; i < ndim; i++) {
    shape[i] = i == 1 ? poly_uop_shape_dim(ctx, x, 1) : poly_uop_const_int(ctx, 1);
    if (i != 1) axes[n_axes++] = i;
  }
  if (running_mean && !training) {
    *mean = running_mean;
    *var = poly_uop_reshape_symbolic(ctx, running_var, shape, ndim);
  } else {
    *mean = poly_uop_mean_axes(ctx, x, axes, n_axes, false);
    PolyUOp *centered = poly_uop_sub(
        ctx, x, poly_uop_reshape_symbolic(ctx, poly_uop_detach(ctx, *mean), shape, ndim)
    );
    *var = poly_uop_mean_axes(ctx, poly_uop_mul(ctx, centered, centered), axes, n_axes, false);
  }
  return *mean && *var ? 0 : -1;
}

int poly_tensor_batchnorm_stats(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *running_mean,
    PolyTensor *running_var,
    bool training,
    PolyTensor **mean,
    PolyTensor **var
) {
  if (!mean || !var || mean == var) return -1;
  *mean = *var = NULL;
  if (!ctx || !x || (!!running_mean != !!running_var)) return -1;
  PolyTensor *inputs[] = {x, running_mean, running_var};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 3);
  if (logical < 0) return -1;
  PolyUOp *p[2] = {0}, *l[2] = {0};
  if (batchnorm_stats(
          ctx, x->uop_physical, running_mean ? running_mean->uop_physical : NULL,
          running_var ? running_var->uop_physical : NULL, training, &p[0], &p[1]
      ) != 0 ||
      (logical && batchnorm_stats(
                      ctx, x->uop_logical, running_mean ? running_mean->uop_logical : NULL,
                      running_var ? running_var->uop_logical : NULL, training, &l[0], &l[1]
                  ) != 0))
    return -1;
  PolyTensor *m = nn_tensor_result(ctx, l[0], p[0], inputs, 3);
  PolyTensor *v = m ? nn_tensor_result(ctx, l[1], p[1], inputs, 3) : NULL;
  if (!v) {
    if (m) poly_tensor_release(m);
    return -1;
  }
  *mean = m;
  *var = v;
  return 0;
}

PolyTensor *poly_tensor_batchnorm_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    PolyTensor *running_mean,
    PolyTensor *running_var,
    PolyTensor *num_batches,
    bool training,
    double eps,
    double momentum
) {
  if (!ctx || !x || (!!running_mean != !!running_var) || (running_mean && !num_batches))
    return NULL;
  PolyTensor *inputs[] = {x, w, b, running_mean, running_var, num_batches};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 6);
  if (logical < 0) return NULL;
  PolyTensor *mean = NULL, *var = NULL, *out = NULL, *updates[3] = {0};
  if (poly_tensor_batchnorm_stats(ctx, x, running_mean, running_var, training, &mean, &var) != 0)
    return NULL;
  PolyUOp *p[4] = {0}, *l[4] = {0};
  bool update = training && running_mean;
  for (int domain = 0; domain < 1 + logical; domain++) {
    PolyUOp *roots[6];
    for (int i = 0; i < 6; i++)
      roots[i] = inputs[i] ? (domain ? inputs[i]->uop_logical : inputs[i]->uop_physical) : NULL;
    PolyUOp **r = domain ? l : p;
    PolyUOp *m = domain ? mean->uop_logical : mean->uop_physical;
    PolyUOp *v = domain ? var->uop_logical : var->uop_physical;
    int64_t channel = 1;
    r[0] = poly_uop_batchnorm(
        ctx, roots[0], roots[1], roots[2], m,
        poly_uop_rsqrt(ctx, poly_uop_add(ctx, v, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, eps))),
        &channel, 1
    );
    if (update) {
      int ndim = poly_uop_ndim(ctx, roots[0]);
      int64_t shape[POLY_MAX_DIMS];
      for (int i = 0; i < ndim; i++)
        if (poly_uop_const_i64(poly_uop_shape_dim(ctx, roots[0], i), &shape[i]) != 0) goto done;
      int64_t count = poly_shape_numel_checked(shape, ndim);
      if (count <= shape[1]) goto done;
      PolyUOp *remain = poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 1 - momentum);
      r[1] = poly_uop_add(
          ctx, poly_uop_mul(ctx, remain, roots[3]),
          poly_uop_mul(
              ctx, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, momentum), poly_uop_detach(ctx, m)
          )
      );
      r[2] = poly_uop_add(
          ctx, poly_uop_mul(ctx, remain, roots[4]),
          poly_uop_mul(
              ctx, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, momentum * count / (count - shape[1])),
              poly_uop_detach(ctx, v)
          )
      );
      r[3] = poly_uop_add(ctx, roots[5], poly_uop_const_int(ctx, 1));
    }
  }
  /* Prepare every result before the pinned ordered Tensor.assign calls.
   * Assignment/view alias publication remains owned by Tensor, not NN. */
  out = nn_tensor_result(ctx, l[0], p[0], inputs, 6);
  if (!out) goto done;
  if (update) {
    for (int i = 0; i < 3; i++) {
      updates[i] = nn_tensor_result(ctx, l[i + 1], p[i + 1], inputs, 6);
      if (!updates[i] || !poly_dtype_eq(p[i + 1]->dtype, inputs[i + 3]->uop_physical->dtype))
        goto fail;
    }
    for (int i = 0; i < 3; i++)
      if (!poly_tensor_assign(ctx, inputs[i + 3], updates[i])) goto fail;
  }
  goto done;
fail:
  poly_tensor_release(out);
  out = NULL;
done:
  for (int i = 0; i < 3; i++)
    if (updates[i]) poly_tensor_release(updates[i]);
  poly_tensor_release(mean);
  poly_tensor_release(var);
  return out;
}

PolyUOp *poly_uop_rmsnorm_apply(PolyCtx *ctx, PolyUOp *x, PolyUOp *w, double eps) {
  if (!ctx || !x) return NULL;
  /* nn.RMSNorm._norm/__call__: normalize in float32 even for half/double,
   * cast back before affine multiplication, and let UOp infer broadcasting. */
  PolyUOp *xf = poly_uop_cast(ctx, x, POLY_FLOAT32);
  PolyUOp *mean = poly_uop_mean_reduce(ctx, poly_uop_mul(ctx, xf, xf), -1, 1);
  PolyUOp *scale =
      poly_uop_rsqrt(ctx, poly_uop_add(ctx, mean, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, eps)));
  PolyUOp *normed = poly_uop_cast(ctx, poly_uop_mul(ctx, xf, scale), x->dtype);
  return w ? poly_uop_mul(ctx, normed, w) : normed;
}

PolyTensor *poly_tensor_rmsnorm_apply(PolyCtx *ctx, PolyTensor *x, PolyTensor *w, double eps) {
  if (!ctx || !x) return NULL;
  PolyTensor *inputs[2] = {x, w};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, w ? 2 : 1);
  if (build_logical < 0) return NULL;
  /* Pinned RMSNorm normalizes x.float(), casts back, and applies the optional
   * affine weight (nn/__init__.py:281-304). The existing raw program is run
   * over both retained occurrences without correspondence. */
  PolyUOp *physical = poly_uop_rmsnorm_apply(ctx, x->uop_physical, w ? w->uop_physical : NULL, eps);
  PolyUOp *logical =
      build_logical ? poly_uop_rmsnorm_apply(ctx, x->uop_logical, w ? w->uop_logical : NULL, eps)
                    : NULL;
  return nn_tensor_result(ctx, logical, physical, inputs, w ? 2 : 1);
}

/* SB3-Contrib BatchRenorm1d@a8af6368 uses sample variance and switches only
 * after steps > warmup. Keep that branch on device so JIT replay sees steps. */
static PolyUOp *batchrenorm_train(
    PolyCtx *ctx,
    PolyUOp **roots,
    int warmup,
    double eps,
    PolyUOp **stats
) {
  PolyUOp *x = roots[0], *mean = poly_uop_mean_reduce(ctx, x, 0, false);
  PolyUOp *var = poly_uop_var_reduce(ctx, x, 0, false, 1);
  if (!mean || !var) return NULL;
  PolyUOp *epsilon = poly_uop_const_typed(ctx, POLY_WEAKFLOAT, eps);
  PolyUOp *active = poly_uop_gt(ctx, roots[5], poly_uop_const_int(ctx, warmup));
  PolyUOp *inv = poly_uop_rsqrt(ctx, poly_uop_add(ctx, roots[4], epsilon));
  PolyUOp *std = poly_uop_alu1(ctx, POLY_OP_SQRT, poly_uop_add(ctx, var, epsilon));
  PolyUOp *r =
      poly_uop_clamp(ctx, poly_uop_detach(ctx, poly_uop_mul(ctx, std, inv)), 1.0 / 3.0, 3.0);
  PolyUOp *d = poly_uop_clamp(
      ctx, poly_uop_detach(ctx, poly_uop_mul(ctx, poly_uop_sub(ctx, mean, roots[3]), inv)), -5.0,
      5.0
  );
  /* sqrt(var) belongs only to the corrected branch. At zero variance the
   * inactive branch must not introduce 0/0 into the warmup gradient. */
  PolyUOp *safe = poly_uop_where(ctx, active, var, poly_uop_const_typed(ctx, var->dtype, 1.0));
  PolyUOp *shift =
      poly_uop_div(ctx, poly_uop_mul(ctx, d, poly_uop_alu1(ctx, POLY_OP_SQRT, safe)), r);
  PolyUOp *center = poly_uop_where(ctx, active, poly_uop_sub(ctx, mean, shift), mean);
  PolyUOp *adjusted =
      poly_uop_where(ctx, active, poly_uop_div(ctx, var, poly_uop_mul(ctx, r, r)), var);
  PolyUOp *moments[] = {poly_uop_detach(ctx, mean), poly_uop_detach(ctx, var)};
  *stats = poly_uop_stack_axis(ctx, moments, 2, 0);
  int64_t feature = 1;
  return poly_uop_batchnorm(
      ctx, x, roots[1], roots[2], center, poly_uop_rsqrt(ctx, poly_uop_add(ctx, adjusted, epsilon)),
      &feature, 1
  );
}

int poly_tensor_batchrenorm_prepare(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *scale,
    PolyTensor *bias,
    PolyTensor *mean,
    PolyTensor *var,
    PolyTensor *steps,
    int warmup_steps,
    double eps,
    PolyTensor **output,
    PolyTensor **stats
) {
  if (!output || !stats || output == stats) return -1;
  *output = *stats = NULL;
  if (!ctx || !x || !mean || !var || !steps || (!!scale != !!bias) || warmup_steps < 0 ||
      !isfinite(eps) || eps <= 0.)
    return -1;
  PolyTensor *inputs[] = {x, scale, bias, mean, var, steps};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 6);
  if (logical < 0 || poly_uop_ndim(ctx, x->uop_physical) != 2 ||
      poly_uop_ndim(ctx, steps->uop_physical) != 0 ||
      !poly_dtype_eq(steps->uop_physical->dtype, POLY_INT64))
    return -1;
  const int64_t *sizes = poly_uop_max_shape_dims(ctx, x->uop_physical);
  PolyUOp *batch = poly_uop_shape_dim(ctx, x->uop_physical, 0);
  int64_t lower, upper;
  if (!batch) return -1;
  /* Sample variance divides by batch - 1. Export can rebind the training batch. */
  poly_uop_minmax(ctx, batch, &lower, &upper);
  if (!sizes || lower < 2 || sizes[1] < 1 || !poly_dtype_eq(x->uop_physical->dtype, POLY_FLOAT32))
    return -1;
  for (int i = 1; i < 5; i++) {
    if (!inputs[i]) continue;
    PolyUOp *u = inputs[i]->uop_physical;
    if (poly_uop_ndim(ctx, u) != 1 || !poly_dtype_eq(u->dtype, POLY_FLOAT32) ||
        poly_uop_shape_dim(ctx, x->uop_physical, 1) != poly_uop_shape_dim(ctx, u, 0))
      return -1;
  }
  PolyUOp *y[2] = {0}, *moments[2] = {0};
  for (int i = 0; i <= logical; i++) {
    PolyUOp *roots[6];
    for (int j = 0; j < 6; j++)
      roots[j] = !inputs[j] ? NULL : i ? inputs[j]->uop_logical : inputs[j]->uop_physical;
    y[i] = batchrenorm_train(ctx, roots, warmup_steps, eps, &moments[i]);
    if (!y[i] || !moments[i]) return -1;
  }
  PolyTensor *out = nn_tensor_result(ctx, y[1], y[0], inputs, 6);
  if (!out) return -1;
  *stats = nn_tensor_result(ctx, moments[1], moments[0], inputs, 6);
  if (!*stats) {
    poly_tensor_release(out);
    return -1;
  }
  *output = out;
  return 0;
}

int poly_tensor_batchrenorm_commit(
    PolyCtx *ctx,
    PolyTensor *mean,
    PolyTensor *var,
    PolyTensor *steps,
    PolyTensor *stats,
    double momentum
) {
  PolyTensor *inputs[] = {mean, var, steps, stats};
  if (!mean || !var || !steps || !stats || mean == var || !isfinite(momentum) || momentum < 0 ||
      momentum > 1)
    return -1;
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 4);
  if (logical < 0) return -1;
  PolyUOp *m = mean->uop_physical, *v = var->uop_physical, *s = stats->uop_physical;
  if (poly_uop_ndim(ctx, m) != 1 || poly_uop_ndim(ctx, v) != 1 || poly_uop_ndim(ctx, s) != 2 ||
      poly_uop_ndim(ctx, steps->uop_physical) != 0 || !poly_dtype_eq(m->dtype, POLY_FLOAT32) ||
      !poly_dtype_eq(v->dtype, POLY_FLOAT32) || !poly_dtype_eq(s->dtype, POLY_FLOAT32) ||
      !poly_dtype_eq(steps->uop_physical->dtype, POLY_INT64))
    return -1;
  int64_t width, rows;
  if (poly_uop_const_i64(poly_uop_shape_dim(ctx, s, 0), &rows) || rows != 2 ||
      poly_uop_const_i64(poly_uop_shape_dim(ctx, s, 1), &width) || width <= 0 ||
      poly_uop_shape_dim(ctx, m, 0) != poly_uop_shape_dim(ctx, s, 1) ||
      poly_uop_shape_dim(ctx, v, 0) != poly_uop_shape_dim(ctx, s, 1))
    return -1;
  PolyUOp *next[2][3] = {0};
  for (int domain = 0; domain <= logical; domain++) {
    PolyUOp *roots[4];
    for (int i = 0; i < 4; i++)
      roots[i] = domain ? inputs[i]->uop_logical : inputs[i]->uop_physical;
    for (int i = 0; i < 2; i++) {
      int64_t bounds[2][2] = {{i, i + 1}, {0, width}};
      PolyUOp *row = poly_uop_reshape(ctx, poly_uop_shrink(ctx, roots[3], bounds, 2), &width, 1);
      PolyUOp *delta = poly_uop_sub(ctx, poly_uop_detach(ctx, row), roots[i]);
      next[domain][i] = poly_uop_add(
          ctx, roots[i],
          poly_uop_mul(ctx, delta, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, momentum))
      );
    }
    next[domain][2] = poly_uop_add(ctx, roots[2], poly_uop_const_int(ctx, 1));
  }
  /* Validate and own all three candidates before publishing any assignment. */
  PolyTensor *updates[3] = {0};
  int rc = -1;
  for (int i = 0; i < 3; i++) {
    updates[i] = nn_tensor_result(ctx, next[1][i], next[0][i], inputs, 4);
    if (!updates[i]) goto done;
  }
  rc = poly_tensor_assign_many(ctx, inputs, updates, 3);
done:
  for (int i = 0; i < 3; i++)
    poly_tensor_release(updates[i]);
  return rc;
}

/* Embedding */

/* nn.InstanceNorm reshapes spatial dimensions into one normalization axis.
 * Affine state remains caller-owned, so C models and frontends share this graph. */
PolyUOp *poly_uop_instancenorm_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    int num_features,
    double eps
) {
  if (!ctx || !x || num_features <= 0) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  const int64_t *dims = poly_uop_max_shape_dims(ctx, x);
  if (ndim < 2 || ndim > POLY_MAX_DIMS || !dims) return NULL;
  int64_t shape[POLY_MAX_DIMS], affine[POLY_MAX_DIMS];
  memcpy(shape, dims, (size_t)ndim * sizeof(int64_t));
  int64_t count = poly_shape_numel_checked(shape + 1, ndim - 1);
  if (count < 0 || count % num_features) return NULL;
  PolyUOp *flat =
      poly_uop_reshape(ctx, x, (int64_t[]){shape[0], num_features, count / num_features}, 3);
  PolyUOp *result =
      poly_uop_reshape(ctx, poly_uop_layernorm_apply(ctx, flat, NULL, NULL, -1, eps), shape, ndim);
  if (!w || !b) return result;
  for (int i = 0; i < ndim; i++)
    affine[i] = i == 1 ? num_features : 1;
  return poly_uop_add(
      ctx, poly_uop_mul(ctx, result, poly_uop_reshape(ctx, w, affine, ndim)),
      poly_uop_reshape(ctx, b, affine, ndim)
  );
}

PolyTensor *poly_tensor_instancenorm_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    int num_features,
    double eps
) {
  if (!ctx || !x) return NULL;
  PolyTensor *inputs[] = {x, w, b};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 3);
  if (logical < 0) return NULL;
  PolyUOp *p = poly_uop_instancenorm_apply(
      ctx, x->uop_physical, w ? w->uop_physical : NULL, b ? b->uop_physical : NULL, num_features,
      eps
  );
  PolyUOp *l = logical ? poly_uop_instancenorm_apply(
                             ctx, x->uop_logical, w ? w->uop_logical : NULL,
                             b ? b->uop_logical : NULL, num_features, eps
                         )
                       : NULL;
  return nn_tensor_result(ctx, l, p, inputs, 3);
}

PolyUOp *poly_uop_embedding_apply(PolyCtx *ctx, PolyUOp *tokens, PolyUOp *table) {
  return poly_uop_gather(ctx, table, tokens);
}

PolyTensor *poly_tensor_embedding_apply(PolyCtx *ctx, PolyTensor *tokens, PolyTensor *table) {
  if (!ctx || !tokens || !table) return NULL;
  PolyTensor *inputs[2] = {tokens, table};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0) return NULL;
  /* Pinned Embedding is its one-hot WHERE/SUM program over the ordered weight
   * and index Tensor.uops (nn/__init__.py:368-391). */
  PolyUOp *physical = poly_uop_embedding_apply(ctx, tokens->uop_physical, table->uop_physical);
  PolyUOp *logical =
      build_logical ? poly_uop_embedding_apply(ctx, tokens->uop_logical, table->uop_logical) : NULL;
  return nn_tensor_result(ctx, logical, physical, inputs, 2);
}

/* Causal attention mask */

PolyUOp *poly_uop_causal_mask(PolyCtx *ctx, int64_t T) {
  if (!ctx || T <= 0) return NULL;

  PolyUOp *arange_buf = poly_uop_arange(ctx, 0.0, (double)T, 1.0);
  int64_t row_shape[] = {T, 1};
  PolyUOp *row =
      poly_uop_expand(ctx, poly_uop_reshape(ctx, arange_buf, row_shape, 2), (int64_t[]){T, T}, 2);
  int64_t col_shape[] = {1, T};
  PolyUOp *col =
      poly_uop_expand(ctx, poly_uop_reshape(ctx, arange_buf, col_shape, 2), (int64_t[]){T, T}, 2);

  PolyUOp *mask = poly_uop_alu2(ctx, POLY_OP_CMPLT, row, col);
  return poly_uop_where(ctx, mask, poly_uop_const_float(ctx, -1e9), poly_uop_const_float(ctx, 0.0));
}

PolyTensor *poly_tensor_causal_mask(PolyCtx *ctx, int64_t T) {
  if (!ctx || T <= 0) return NULL;
  bool build_logical = poly_ctx_get_logical_policy(ctx) != POLY_LOGICAL_NEVER;
  /* Pinned GPT-2/LLaMA mask construction is a pure Tensor graph. With no
   * BUFFER occurrence, retained and executable roots may CSE to the same
   * node, but both approved roots are stored explicitly. */
  PolyUOp *physical = poly_uop_causal_mask(ctx, T);
  PolyUOp *logical = build_logical ? poly_uop_causal_mask(ctx, T) : NULL;
  if (!physical || (build_logical && !logical)) return NULL;
  PolyTensor *out = poly_tensor_create_with_roots(
      ctx, logical, physical, POLY_TENSOR_VALUE, poly_ctx_get_preferred_device(ctx)
  );
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

/* tinygrad llm/model.py: full((1,1,T,start_pos+T), -inf, buffer=False).triu(start_pos+1) */
PolyUOp *poly_uop_causal_mask_offset(PolyCtx *ctx, PolyUOp *n, PolyUOp *p) {
  if (!ctx || !n || !p) return NULL;
  PolyUOp *one = poly_uop_const_int(ctx, 1);
  PolyUOp *pn = poly_uop_add(ctx, p, n);
  if (!one || !pn) return NULL;
  PolyUOp *dims[4] = {one, one, n, pn};
  PolyUOp *fill = poly_uop_full_float_uop(ctx, dims, 4, -INFINITY, POLY_FLOAT32);
  PolyUOp *diag = poly_uop_add(ctx, p, one);
  return (fill && diag) ? poly_uop_triu_uop(ctx, fill, diag) : NULL;
}

PolyTensor *poly_tensor_causal_mask_offset(PolyCtx *ctx, PolyUOp *n, PolyUOp *p) {
  if (!ctx || !n || !p) return NULL;
  bool build_logical = poly_ctx_get_logical_policy(ctx) != POLY_LOGICAL_NEVER;
  PolyUOp *physical = poly_uop_causal_mask_offset(ctx, n, p);
  PolyUOp *logical = build_logical ? poly_uop_causal_mask_offset(ctx, n, p) : NULL;
  if (!physical || (build_logical && !logical)) return NULL;
  PolyTensor *out = poly_tensor_create_with_roots(
      ctx, logical, physical, POLY_TENSOR_VALUE, poly_ctx_get_preferred_device(ctx)
  );
  if (!out) return NULL;
  out->provenance = POLY_TENSOR_PROVENANCE_COMPUTED;
  return out;
}

/* Scaled Dot-Product Attention */

/* RandMixin.scaled_dot_product_attention: return probabilities and the
 * optionally repeated V. Both public boundaries use this exact program. */
static PolyUOp *sdpa_weights(
    PolyCtx *ctx,
    PolyUOp *q,
    PolyUOp *k,
    PolyUOp **value,
    PolyUOp *mask,
    int is_causal,
    int enable_gqa
) {
  PolyUOp *v = *value;
  if (!ctx || !q || !k || !v || (is_causal && mask)) return NULL;
  int q_ndim = poly_uop_ndim(ctx, q);
  int k_ndim = poly_uop_ndim(ctx, k);
  int v_ndim = poly_uop_ndim(ctx, v);
  if (q_ndim < 2 || k_ndim < 2 || v_ndim < 2) return NULL;
  const int64_t *q_dims = poly_uop_max_shape_dims(ctx, q);
  if (!q_dims) return NULL;

  if (enable_gqa) {
    if (q_ndim < 3 || k_ndim < 3 || v_ndim < 3) return NULL;
    int64_t heads = q_dims[q_ndim - 3];
    PolyUOp **kv[] = {&k, &v};
    for (int i = 0; i < 2; i++) {
      int ndim = poly_uop_ndim(ctx, *kv[i]);
      const int64_t *dims = poly_uop_max_shape_dims(ctx, *kv[i]);
      if (!dims || dims[ndim - 3] <= 0 || heads / dims[ndim - 3] > INT_MAX) return NULL;
      *kv[i] = poly_uop_repeat_interleave(ctx, *kv[i], (int)(heads / dims[ndim - 3]), -3);
      if (!*kv[i]) return NULL;
    }
  }
  *value = v;

  int64_t d_k = q_dims[q_ndim - 1];
  /* Tinygrad permits zero-width heads: dot / sqrt(0) propagates NaNs. */
  if (d_k < 0) return NULL;

  int64_t k_perm[POLY_MAX_DIMS];
  for (int i = 0; i < k_ndim; i++)
    k_perm[i] = i;
  k_perm[k_ndim - 2] = k_ndim - 1;
  k_perm[k_ndim - 1] = k_ndim - 2;
  PolyUOp *k_t = poly_uop_permute(ctx, k, k_perm, k_ndim);

  /* RandMixin.scaled_dot_product_attention: dot in at least float32, divide
   * by weak sqrt(head_dim), then cast scores back before softmax. */
  PolyDType acc;
  if (!poly_dtype_least_upper(q->dtype, k->dtype, &acc) ||
      !poly_dtype_least_upper(acc, POLY_FLOAT32, &acc))
    return NULL;
  PolyUOp *scores = poly_uop_dot_dtype(ctx, q, k_t, &acc);
  scores = poly_uop_div(ctx, scores, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, sqrt((double)d_k)));

  if (is_causal) {
    /* const_like preserves the score dtype unless explicitly overridden. */
    mask = poly_uop_tril(
        ctx, poly_uop_const_like_dtype(ctx, scores, poly_arg_bool(true), POLY_BOOL), 0
    );
    if (!mask) return NULL;
  }

  if (mask && poly_dtype_eq(mask->dtype, POLY_BOOL)) {
    mask = poly_uop_where(
        ctx, mask, poly_uop_const_int(ctx, 0), poly_uop_const_typed(ctx, POLY_WEAKFLOAT, -INFINITY)
    );
    if (!mask) return NULL;
  }
  if (mask) scores = poly_uop_add(ctx, scores, mask);

  return poly_uop_softmax(ctx, poly_uop_cast(ctx, scores, q->dtype), -1);
}

PolyUOp *poly_uop_sdpa(
    PolyCtx *ctx,
    PolyUOp *q,
    PolyUOp *k,
    PolyUOp *v,
    PolyUOp *mask,
    int is_causal,
    int enable_gqa
) {
  PolyUOp *weights = sdpa_weights(ctx, q, k, &v, mask, is_causal, enable_gqa);
  return weights ? poly_uop_dot(ctx, weights, v) : NULL;
}

/* tinygrad llm/model.py:TransformerBlock._attention, from the packed cache
 * STORE through full-base AFTER and active-prefix SDPA. Projection and RoPE
 * stay with the caller; this composition is shared by decoder topologies. */
static PolyUOp *cached_sdpa(
    PolyCtx *ctx,
    PolyUOp *q,
    PolyUOp *k,
    PolyUOp *v,
    PolyUOp *cache,
    PolyUOp *position
) {
  if (!q || !k || !v || !cache || !poly_ctx_owns_ptr(ctx, position) || poly_uop_ndim(ctx, q) != 4 ||
      poly_uop_ndim(ctx, k) != 4 || poly_uop_ndim(ctx, v) != 4 || poly_uop_ndim(ctx, cache) != 5 ||
      !poly_dtype_is_float(q->dtype) || !poly_dtype_is_float(cache->dtype))
    return NULL;
  int64_t c[5], kd[4], qd[4];
  PolyUOp *n = poly_uop_shape_dim(ctx, k, 2);
  int64_t n_lo, n_hi;
  poly_uop_minmax(ctx, n, &n_lo, &n_hi);
  if (n_lo < 1) return NULL;
  for (int d = 0; d < 5; d++)
    if (poly_uop_const_i64(poly_uop_shape_dim(ctx, cache, d), &c[d]) != 0 || c[d] <= 0) return NULL;
  for (int d = 0; d < 4; d++) {
    if (d == 2) {
      if (poly_uop_shape_dim(ctx, q, d) != n || poly_uop_shape_dim(ctx, v, d) != n) return NULL;
      kd[d] = qd[d] = n_hi;
      continue;
    }
    int64_t vd;
    if (poly_uop_const_i64(poly_uop_shape_dim(ctx, k, d), &kd[d]) != 0 ||
        poly_uop_const_i64(poly_uop_shape_dim(ctx, v, d), &vd) != 0 || vd != kd[d] ||
        poly_uop_const_i64(poly_uop_shape_dim(ctx, q, d), &qd[d]) != 0 || qd[d] <= 0)
      return NULL;
  }
  int64_t lo, hi;
  poly_uop_minmax(ctx, position, &lo, &hi);
  if (c[0] != 2 || c[1] != kd[0] || c[2] != kd[1] || c[4] != kd[3] || qd[0] != kd[0] ||
      qd[2] != kd[2] || qd[3] != kd[3] || qd[1] % c[2] || kd[2] <= 0 || kd[2] > c[3] || lo < 0 ||
      hi > c[3] - (n->op == POLY_OP_CONST ? kd[2] : 1))
    return NULL;
  /* llm/model.py uses independent start_pos/toks bounds. For variable width,
   * callers must admit position + actual width <= capacity before execution;
   * Model enforces this on both direct and checked decoder calls. */
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *one = poly_uop_const_int(ctx, 1);
  PolyUOp *end = poly_uop_add(ctx, position, n);
  PolyUOp *starts[] = {zero, zero, zero, position, zero};
  PolyUOp *sizes[] = {
      poly_uop_const_int(ctx, 2), poly_uop_const_int(ctx, c[1]), poly_uop_const_int(ctx, c[2]), n,
      poly_uop_const_int(ctx, c[4])};
  PolyUOp *view = poly_uop_shrink_symbolic(ctx, cache, starts, sizes, 5);
  PolyUOp *packed = poly_uop_stack_axis(ctx, (PolyUOp *[]){k, v}, 2, 0);
  PolyUOp *store = view && packed
                       ? poly_uop_store_val(ctx, view, poly_uop_cast(ctx, packed, cache->dtype))
                       : NULL;
  PolyUOp *assigned =
      store ? poly_uop2(ctx, POLY_OP_AFTER, cache->dtype, cache, store, poly_arg_none()) : NULL;
  if (!assigned) return NULL;
  starts[3] = zero;
  sizes[0] = one;
  sizes[3] = end;
  PolyUOp *prefix[2];
  for (int i = 0; i < 2; i++) {
    starts[0] = poly_uop_const_int(ctx, i);
    PolyUOp *plane = poly_uop_shrink_symbolic(ctx, assigned, starts, sizes, 5);
    prefix[i] = plane ? poly_uop_reshape_symbolic(ctx, plane, sizes + 1, 4) : NULL;
  }
  PolyUOp *mask = kd[2] == 1 ? NULL : poly_uop_causal_mask_offset(ctx, n, position);
  if (!prefix[0] || !prefix[1] || (kd[2] != 1 && !mask)) return NULL;
  return poly_uop_sdpa(ctx, q, prefix[0], prefix[1], mask, 0, 1);
}

PolyTensor *poly_tensor_cached_sdpa(
    PolyCtx *ctx,
    PolyTensor *q,
    PolyTensor *k,
    PolyTensor *v,
    PolyTensor *cache,
    PolyUOp *position
) {
  if (!ctx || !q || !k || !v || !cache || !position || !poly_dtype_is_int(position->dtype))
    return NULL;
  PolyTensor *inputs[] = {q, k, v, cache};
  int logical = poly_tensor_result_builds_logical(ctx, inputs, 4);
  if (logical < 0) return NULL;
  /* The pinned cache is allocated storage, never an arithmetic expression.
   * Decide writability from the physical root; logical roots record provenance. */
  if (!poly_uop_get_buffer_identity(cache->uop_physical)) return NULL;
  PolyUOp *p = cached_sdpa(
      ctx, q->uop_physical, k->uop_physical, v->uop_physical, cache->uop_physical, position
  );
  PolyUOp *l = logical ? cached_sdpa(
                             ctx, q->uop_logical, k->uop_logical, v->uop_logical,
                             cache->uop_logical, position
                         )
                       : NULL;
  return nn_tensor_result(ctx, l, p, inputs, 4);
}

static PolyUOp *dropout(PolyCtx *ctx, PolyUOp *x, PolyUOp *noise, double p) {
  /* Upstream ce93168: retain the input edge so backward produces a zero
   * gradient. This boundary consumes no random values. */
  if (p == 1) return poly_uop_mul(ctx, x, poly_uop_const_int(ctx, 0));
  PolyUOp *keep = poly_uop_contiguous(
      ctx, poly_uop_ge(ctx, noise, poly_uop_const_typed(ctx, POLY_WEAKFLOAT, p))
  );
  return poly_uop_div(
      ctx, poly_uop_where(ctx, keep, x, poly_uop_const_int(ctx, 0)),
      poly_uop_const_typed(ctx, POLY_WEAKFLOAT, 1 - p)
  );
}

PolyTensor *poly_tensor_dropout(PolyCtx *ctx, PolyTensor *x, double p, int training) {
  if (!ctx || !x) return NULL;
  PolyTensor *inputs[] = {x};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 1);
  if (build_logical < 0 || !(p >= 0 && p <= 1)) return NULL;
  if (!training || p == 0) return poly_tensor_retain(x);
  PolyTensor *noise = NULL;
  if (p != 1) {
    /* One RNG draw owns both graph occurrences; do not advance twice for
     * logical retention. The existing RNG owner retains seed/counter state. */
    PolyDType dtype;
    if (!poly_dtype_by_id(poly_get_default_float(), &dtype)) return NULL;
    noise = poly_tensor_rand_like_dtype(ctx, x, dtype, 0);
    if (!noise || (build_logical && !noise->uop_logical)) {
      poly_tensor_release(noise);
      return NULL;
    }
  }
  PolyUOp *physical = dropout(ctx, x->uop_physical, noise ? noise->uop_physical : NULL, p);
  PolyUOp *logical =
      build_logical ? dropout(ctx, x->uop_logical, noise ? noise->uop_logical : NULL, p) : NULL;
  PolyTensor *out = nn_tensor_result(ctx, logical, physical, inputs, 1);
  poly_tensor_release(noise);
  return out;
}

static PolyUOp *sample_topk_values(PolyCtx *ctx, PolyUOp *x, int k) {
  int ndim = poly_uop_ndim(ctx, x);
  int64_t shape[POLY_MAX_DIMS];
  memcpy(shape, poly_uop_max_shape_dims(ctx, x), (size_t)ndim * sizeof(*shape));
  int64_t width = shape[ndim - 1];
  /* Any global top-k value occurs among its block's top-k. Retain only those
   * candidates, recursively, then find the threshold. Apply the final mask to
   * the original logits: tied values discarded locally remain eligible. */
  /* Below this crossover, merging block candidates adds more dispatches than
   * it saves. Keep ordinary top-k for medium vocabularies and large k. */
  if (width > 65536 && k < 256 && ndim < POLY_MAX_DIMS) {
    int64_t blocks = (width + 4095) / 4096;
    int64_t pads[POLY_MAX_DIMS][2] = {{0}};
    pads[ndim - 1][1] = blocks * 4096 - width;
    x = poly_uop_pad_value(ctx, x, pads, ndim, -INFINITY);
    shape[ndim - 1] = blocks;
    shape[ndim] = 4096;
    x = poly_uop_reshape(ctx, x, shape, ndim + 1);
    PolyUOp *values = NULL, *indices = NULL;
    if (poly_uop_topk(ctx, x, k, -1, 1, 1, &values, &indices)) return NULL;
    shape[ndim - 1] = blocks * k;
    x = poly_uop_reshape(ctx, values, shape, ndim);
    return sample_topk_values(ctx, x, k);
  }
  PolyUOp *values = NULL, *indices = NULL;
  return poly_uop_topk(ctx, x, k, -1, 1, 1, &values, &indices) ? NULL : values;
}

static PolyUOp *sample_topk_mask(PolyCtx *ctx, PolyUOp *x, int k) {
  int ndim = poly_uop_ndim(ctx, x);
  int64_t shape[POLY_MAX_DIMS];
  memcpy(shape, poly_uop_max_shape_dims(ctx, x), (size_t)ndim * sizeof(*shape));
  int64_t width = shape[ndim - 1];
  if (width <= 1024 && ndim < POLY_MAX_DIMS) {
    /* Strictly greater counts implement the inclusive kth threshold even at
     * ties. Bound the quadratic comparison axis; never use it for LLM vocabularies. */
    shape[ndim] = 1;
    PolyUOp *left = poly_uop_reshape(ctx, x, shape, ndim + 1);
    shape[ndim - 1] = 1;
    shape[ndim] = width;
    PolyUOp *right = poly_uop_reshape(ctx, x, shape, ndim + 1);
    PolyUOp *rank = poly_uop_sum_reduce(
        ctx, poly_uop_cast(ctx, poly_uop_gt(ctx, right, left), POLY_INT32), -1, 0
    );
    return poly_uop_gt(ctx, poly_uop_const_int(ctx, k), rank);
  }
  PolyUOp *values = sample_topk_values(ctx, x, k);
  if (!values) return NULL;
  int64_t pairs[POLY_MAX_DIMS][2];
  for (int i = 0; i < ndim; i++) {
    pairs[i][0] = i == ndim - 1 ? k - 1 : 0;
    pairs[i][1] = i == ndim - 1 ? k : shape[i];
  }
  return poly_uop_ge(ctx, x, poly_uop_shrink(ctx, values, pairs, ndim));
}

static PolyUOp *sample_logits(
    PolyCtx *ctx,
    PolyUOp *logits,
    PolyUOp *temperature,
    PolyUOp *uniform,
    int top_k,
    int keepdim
) {
  logits = poly_uop_cast(ctx, logits, POLY_FLOAT32);
  temperature = poly_uop_cast(ctx, temperature, POLY_FLOAT32);
  PolyUOp *epsilon = poly_uop_const_typed(ctx, POLY_FLOAT32, 1e-12);
  PolyUOp *u = poly_uop_maximum(ctx, uniform, epsilon);
  PolyUOp *noise =
      poly_uop_log(ctx, poly_uop_mul(ctx, poly_uop_log(ctx, u), poly_uop_const_int(ctx, -1)));
  PolyUOp *scores = poly_uop_sub(
      ctx, poly_uop_div(ctx, logits, poly_uop_maximum(ctx, temperature, epsilon)), noise
  );
  int ndim = poly_uop_ndim(ctx, logits);
  const int64_t *dims = poly_uop_max_shape_dims(ctx, logits);
  if (top_k && top_k < dims[ndim - 1]) {
    PolyUOp *mask = sample_topk_mask(ctx, logits, top_k);
    if (!mask) return NULL;
    scores = poly_uop_where(ctx, mask, scores, poly_uop_const_typed(ctx, POLY_FLOAT32, -INFINITY));
  }
  return poly_uop_cast(ctx, poly_uop_argmax(ctx, scores, -1, keepdim), POLY_INT32);
}

PolyTensor *poly_tensor_sample_logits(
    PolyCtx *ctx,
    PolyTensor *logits,
    PolyTensor *temperature,
    int top_k,
    int keepdim
) {
  PolyTensor *inputs[] = {logits, temperature};
  if (!ctx || !logits || !temperature) return NULL;
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, 2);
  if (build_logical < 0 || !poly_dtype_is_float(logits->uop_physical->dtype) || top_k < 0)
    return NULL;
  int ndim = poly_uop_ndim(ctx, logits->uop_physical);
  int64_t dims[POLY_MAX_DIMS];
  if (ndim < 1 || ndim > POLY_MAX_DIMS) return NULL;
  for (int i = 0; i < ndim; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, logits->uop_physical, i);
    if (!dim || dim->op != POLY_OP_CONST || dim->arg.kind != POLY_ARG_INT || dim->arg.i <= 0)
      return NULL;
    dims[i] = dim->arg.i;
  }
  if (top_k > dims[ndim - 1]) return NULL;
  int tn = poly_uop_ndim(ctx, temperature->uop_physical);
  if (tn < 0 || tn > ndim) return NULL;
  for (int i = 0; i < tn; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, temperature->uop_physical, i);
    if (!dim || dim->op != POLY_OP_CONST || dim->arg.kind != POLY_ARG_INT || dim->arg.i != 1)
      return NULL;
  }
  PolyDevice device = logits->device;
  if (device == POLY_DEVICE_AUTO) device = poly_ctx_get_preferred_device(ctx);
  if (device == POLY_DEVICE_AUTO) device = poly_device_default();
  /* Exactly one draw supplies both graphs, including Model RNG capture. */
  PolyTensor *uniform = poly_tensor_rand(ctx, dims, ndim, POLY_FLOAT32, device, 1);
  if (!uniform) return NULL;
  PolyUOp *physical = sample_logits(
      ctx, logits->uop_physical, temperature->uop_physical, uniform->uop_physical, top_k, keepdim
  );
  PolyUOp *logical = build_logical ? sample_logits(
                                         ctx, logits->uop_logical, temperature->uop_logical,
                                         uniform->uop_logical, top_k, keepdim
                                     )
                                   : NULL;
  PolyTensor *out = nn_tensor_result(ctx, logical, physical, inputs, 2);
  poly_tensor_release(uniform);
  return out;
}

PolyTensor *poly_tensor_sdpa(
    PolyCtx *ctx,
    PolyTensor *q,
    PolyTensor *k,
    PolyTensor *v,
    PolyTensor *mask,
    double dropout_p,
    int is_causal,
    int enable_gqa,
    int training
) {
  if (!ctx || !q || !k || !v) return NULL;
  PolyTensor *inputs[4] = {q, k, v, mask};
  int build_logical = poly_tensor_result_builds_logical(ctx, inputs, mask ? 4 : 3);
  if (build_logical < 0 || !(dropout_p >= 0 && dropout_p <= 1)) return NULL;
  PolyUOp *vp = v->uop_physical, *vl = v->uop_logical;
  PolyUOp *physical = sdpa_weights(
      ctx, q->uop_physical, k->uop_physical, &vp, mask ? mask->uop_physical : NULL, is_causal,
      enable_gqa
  );
  PolyUOp *logical = build_logical ? sdpa_weights(
                                         ctx, q->uop_logical, k->uop_logical, &vl,
                                         mask ? mask->uop_logical : NULL, is_causal, enable_gqa
                                     )
                                   : NULL;
  PolyTensor *weights = nn_tensor_result(ctx, logical, physical, inputs, mask ? 4 : 3);
  if (!weights) return NULL;
  PolyTensor *dropped = poly_tensor_dropout(ctx, weights, dropout_p, training);
  PolyTensor *out =
      dropped ? nn_tensor_result(
                    ctx, build_logical ? poly_uop_dot(ctx, dropped->uop_logical, vl) : NULL,
                    poly_uop_dot(ctx, dropped->uop_physical, vp), inputs, mask ? 4 : 3
                )
              : NULL;
  poly_tensor_release(dropped);
  poly_tensor_release(weights);
  return out;
}
