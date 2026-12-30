/*
 * optim.c -- Open optimizer graph helpers.
 */

#include "nn/optim.h"
#include "tensor_internal.h"
#include "error.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int64_t optim_uop_numel(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u) return -1;
  int ndim = poly_uop_ndim(ctx, u);
  if (ndim < 0) return -1;
  if (ndim == 0) return 1;
  const int64_t *dims = poly_uop_max_shape_dims(ctx, u);
  return poly_shape_numel_checked(dims, ndim);
}

static PolyUOp *optim_lr_uop(PolyCtx *ctx, PolyUOp *lr) {
  PolyDType dtype;
  if (!ctx || !lr || !poly_ctx_owns_ptr(ctx, lr)) return NULL;
  dtype = lr->dtype;
  if (!poly_dtype_is_float(dtype) || dtype.bitsize < 32) return NULL;
  int ndim = poly_uop_ndim(ctx, lr);
  if (ndim == 0) return lr;
  if (ndim != 1) return NULL;
  const int64_t *dims = poly_uop_max_shape_dims(ctx, lr);
  if (!dims || dims[0] != 1) return NULL;
  PolyUOp *dim = poly_uop_shape_dim(ctx, lr, 0);
  int64_t static_dim = 0;
  if (!dim || poly_uop_const_i64(dim, &static_dim) != 0 || static_dim != 1) return NULL;
  return lr;
}

/* Current nn/optim.py uses Python float operands. ElementwiseMixin.ufix keeps
 * them weak and UOp shape inference owns broadcasting (elementwise.py:19-34). */
static PolyUOp *optim_float(PolyCtx *ctx, double value) {
  return ctx ? poly_uop_const_typed(ctx, POLY_WEAKFLOAT, value) : NULL;
}

/* Pinned ElementwiseMixin.sub (mixin/elementwise.py:90-109) is
 * `a + (-b)`, and negation is `b * -1` (elementwise.py:57-67). */
static PolyUOp *optim_sub(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  return poly_uop_sub(ctx, a, b);
}

/* Pinned ElementwiseMixin.div performs `a * b.reciprocal()` after
 * broadcasting (mixin/elementwise.py:206-231). */
static PolyUOp *optim_div(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  return poly_uop_div(ctx, a, b);
}

static PolyUOp *optim_assign_uop_target(PolyCtx *ctx, PolyUOp *target_uop, PolyUOp *value) {
  if (!ctx || !target_uop || !value) return NULL;
  if (!poly_dtype_eq(target_uop->dtype, value->dtype)) return NULL;

  /* Share Tensor.assign's exact shape-normalization rule before constructing
   * STORE so optimizer updates can never emit shape-mismatched STOREs, and
   * reject invalid updates without mutating any target Tensor. */
  int target_ndim = poly_uop_ndim(ctx, target_uop);
  if (target_ndim < 0 || target_ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *target_dims[POLY_MAX_DIMS];
  for (int i = 0; i < target_ndim; i++) {
    target_dims[i] = poly_uop_shape_dim(ctx, target_uop, i);
    if (!target_dims[i]) return NULL;
  }
  value = poly_uop_expand_symbolic(ctx, value, target_dims, target_ndim);
  if (!value) return NULL;

  /* Build the same tinygrad effect shape as Tensor.assign without mutating the
   * target yet: AFTER(target, STORE(target, next_value)). */
  PolyUOp *store = poly_uop_store_val(ctx, target_uop, value);
  if (!store) return NULL;
  PolyUOp *src[2] = {target_uop, store};
  PolyUOp *after = poly_uop(ctx, POLY_OP_AFTER, target_uop->dtype, src, 2, poly_arg_none());
  return after;
}

static bool optim_tensor_has_logical(const PolyTensor *tensor) {
  /* Polygrad logical-lifetime boundary: a mutation target with an exact
   * portable root keeps that effect graph; physical-only targets do not gain
   * one from another target in the same optimizer batch. */
  PolyLogicalState state = poly_tensor_logical_state(tensor);
  return state == POLY_LOGICAL_AVAILABLE || state == POLY_LOGICAL_RETIRED;
}

static PolyUOp *optim_adam_bias_update(PolyCtx *ctx, PolyUOp *target, double beta) {
  /* Tinygrad 2026-08-22/a9069c177a9d LAMB._step updates each bias counter as
   * `self.b*_t *= self.b*` independently of parameter order
   * (nn/optim.py:166-168). */
  PolyUOp *scale = optim_float(ctx, beta);
  PolyUOp *value = scale ? poly_uop_mul(ctx, target, scale) : NULL;
  return value ? optim_assign_uop_target(ctx, target, value) : NULL;
}

bool poly_optim_validate_betas(PolyCtx *ctx, double beta1, double beta2) {
  if (!ctx) return false;
  for (int i = 1; i <= 2; i++) {
    double beta = i == 1 ? beta1 : beta2;
    /* Rounding the power multiplier to one makes 1 - beta^t zero. */
    if (isfinite(beta) && beta >= 0 && beta < 1 && (float)beta < 1) continue;
    char message[128];
    snprintf(
        message, sizeof(message), "beta%d=%.15g must be finite and in [0, 1) after FP32 conversion",
        i, beta
    );
    PolyErrorScope scope;
    bool direct = !ctx->error_scope;
    if (direct) poly_error_begin(ctx, &scope, "poly_optim_build_update");
    poly_error_set(ctx, "OPTIMIZER_GRAPH_INVALID", "optimizer.build", message);
    if (direct) poly_error_end(ctx, &scope, -1);
    return false;
  }
  return true;
}

/* nn.optim.LARS/LAMB use a scalar L2 norm and a nested positive-norm guard.
 * Keep the guards in the graph, including the zero-gradient branch. */
static PolyUOp *optim_norm(PolyCtx *ctx, PolyUOp *x) {
  /* Both a single square and the sum of 256 x 256 unit squares can overflow half. */
  if (x && poly_dtype_eq(x->dtype, POLY_FLOAT16)) x = poly_uop_cast(ctx, x, POLY_FLOAT32);
  if (!x) return NULL;
  int ndim = poly_uop_ndim(ctx, x);
  int64_t axes[POLY_MAX_DIMS];
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  for (int i = 0; i < ndim; i++)
    axes[i] = i;
  PolyUOp *sum = poly_sum_axes_root(ctx, poly_uop_square(ctx, x), axes, ndim, false);
  return sum ? poly_uop_alu1(ctx, POLY_OP_SQRT, sum) : NULL;
}

static PolyUOp *optim_trust_ratio(PolyCtx *ctx, PolyUOp *r1, PolyUOp *r2, PolyUOp *ratio) {
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *one = optim_float(ctx, 1.0);
  return poly_uop_where(
      ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, zero, r1),
      poly_uop_where(ctx, poly_uop_alu2(ctx, POLY_OP_CMPLT, zero, r2), ratio, one), one
  );
}

int poly_optim_build_update(
    PolyCtx *ctx,
    const PolyOptimConfig *cfg,
    PolyUOp *lr,
    PolyUOp *param,
    PolyUOp *grad,
    PolyUOp *m_buf,
    PolyUOp *v_buf,
    PolyUOp *bc1_buf,
    PolyUOp *bc2_buf,
    int64_t numel,
    PolyOptimUpdate *out
) {
  return poly_optim_build_update_ex(
      ctx, cfg, lr, NULL, param, grad, m_buf, v_buf, bc1_buf, bc2_buf, numel, out
  );
}

static int optim_update(
    PolyCtx *ctx,
    const PolyOptimConfig *cfg,
    PolyUOp *lr,
    PolyUOp *weight_decay,
    PolyUOp *param,
    PolyUOp *grad,
    PolyUOp *m_buf,
    PolyUOp *v_buf,
    PolyUOp *bc1_buf,
    PolyUOp *bc2_buf,
    int64_t numel,
    bool split,
    PolyOptimUpdate *out
) {
  if (!ctx || !cfg || !param || !grad || !out || numel <= 0) return -1;
  memset(out, 0, sizeof(*out));

  PolyUOp *param_value = param;
  PolyUOp *grad_value = grad;
  PolyUOp *lr_value = optim_lr_uop(ctx, lr);
  PolyUOp *decay =
      weight_decay ? optim_lr_uop(ctx, weight_decay) : optim_float(ctx, cfg->weight_decay);
  if (!grad_value || !lr_value || !decay) return -1;

  switch (cfg->kind) {
  case POLY_OPTIM_RMSPROP: {
    if (!v_buf || !isfinite(cfg->beta2) || cfg->beta2 < 0 || cfg->beta2 > 1 ||
        !isfinite(cfg->eps) || cfg->eps < 0 || !isfinite(cfg->momentum) || cfg->momentum < 0 ||
        !isfinite(cfg->weight_decay) || cfg->weight_decay < 0 || (cfg->momentum > 0 && !m_buf))
      return -1;
    PolyUOp *base = poly_uop_detach(ctx, param_value);
    PolyUOp *g = grad_value;
    if (weight_decay || cfg->weight_decay > 0)
      g = poly_uop_add(ctx, g, poly_uop_mul(ctx, decay, base));
    g = poly_uop_cast(ctx, g, v_buf->dtype);
    PolyUOp *square = poly_uop_add(
        ctx, poly_uop_mul(ctx, optim_float(ctx, cfg->beta2), v_buf),
        poly_uop_mul(ctx, optim_float(ctx, 1 - cfg->beta2), poly_uop_mul(ctx, g, g))
    );
    out->v_new = optim_assign_uop_target(ctx, v_buf, square);
    /* Consume the assigned current average, not the previous buffer value. */
    PolyUOp *denom =
        poly_uop_add(ctx, poly_uop_alu1(ctx, POLY_OP_SQRT, out->v_new), optim_float(ctx, cfg->eps));
    PolyUOp *direction = optim_div(ctx, g, denom);
    if (cfg->momentum > 0) {
      PolyUOp *velocity =
          poly_uop_add(ctx, poly_uop_mul(ctx, optim_float(ctx, cfg->momentum), m_buf), direction);
      out->m_new = optim_assign_uop_target(ctx, m_buf, velocity);
      direction = out->m_new;
    }
    out->param_new = optim_sub(
        ctx, base, poly_uop_cast(ctx, poly_uop_mul(ctx, lr_value, direction), param->dtype)
    );
    return out->param_new && out->v_new && (cfg->momentum == 0 || out->m_new) ? 0 : -1;
  }
  case POLY_OPTIM_SGD:
  case POLY_OPTIM_LARS: {
    PolyUOp *base = poly_uop_detach(ctx, param_value);
    PolyUOp *g = grad_value;
    if (!base) return -1;
    bool pre_wd = cfg->kind == POLY_OPTIM_SGD || cfg->pre_wd;
    PolyUOp *r = optim_float(ctx, 1.0);
    if (cfg->kind == POLY_OPTIM_LARS && cfg->tcoef != 0) {
      PolyUOp *r1 = optim_norm(ctx, base), *r2 = optim_norm(ctx, g);
      PolyUOp *ratio = poly_uop_div(
          ctx, poly_uop_mul(ctx, optim_float(ctx, cfg->tcoef), r1),
          poly_uop_add(ctx, r2, poly_uop_mul(ctx, decay, r1))
      );
      r = optim_trust_ratio(ctx, r1, r2, ratio);
      /* Reusing the scalar avoids two reductions per CUDA update group.
       * On small parameters the extra launch costs more than recomputing. */
      if (numel > 256 && poly_dtype_eq(param->dtype, POLY_FLOAT16) &&
          poly_uop_device(param) == POLY_DEVICE_CUDA)
        r = poly_uop_contiguous(ctx, r);
    }
    if (pre_wd && (weight_decay || cfg->weight_decay > 0.0f)) {
      g = poly_uop_add(ctx, g, poly_uop_mul(ctx, decay, base));
    }
    if (cfg->classic) {
      g = r ? poly_uop_mul(ctx, g, r) : NULL;
      g = g ? poly_uop_mul(ctx, g, lr_value) : NULL;
    }
    if (cfg->momentum > 0.0f) {
      if (!m_buf) return -1;
      PolyUOp *m_value_root = m_buf;
      PolyUOp *mom = optim_float(ctx, cfg->momentum);
      if (!m_value_root || !mom) return -1;
      PolyUOp *m_value = poly_uop_add(ctx, poly_uop_mul(ctx, mom, m_value_root), g);
      out->m_new = optim_assign_uop_target(ctx, m_buf, m_value);
      PolyUOp *m_current = out->m_new;
      if (!m_value || !out->m_new || !m_current) return -1;
      g = cfg->nesterov ? poly_uop_add(ctx, g, poly_uop_mul(ctx, mom, m_current)) : m_current;
    }
    if (cfg->kind == POLY_OPTIM_LARS && cfg->n_ns_coefficients) {
      int ndim = poly_uop_ndim(ctx, g);
      const int64_t *dims = poly_uop_max_shape_dims(ctx, g);
      if (ndim < 1 || !dims || dims[0] <= 0) return -1;
      int64_t original[POLY_MAX_DIMS];
      memcpy(original, dims, (size_t)ndim * sizeof(int64_t));
      int64_t matrix[] = {dims[0], numel / dims[0]};
      g = poly_uop_newton_schulz(
          ctx, poly_uop_reshape(ctx, g, matrix, 2), cfg->ns_steps, cfg->ns_coefficients,
          cfg->n_ns_coefficients, 1e-7
      );
      g = g ? poly_uop_reshape(ctx, g, original, ndim) : NULL;
    }
    if (!cfg->classic) {
      g = r ? poly_uop_mul(ctx, g, r) : NULL;
      g = g ? poly_uop_mul(ctx, g, lr_value) : NULL;
    }
    if (!pre_wd && (weight_decay || cfg->weight_decay > 0))
      g = poly_uop_add(ctx, g, poly_uop_mul(ctx, poly_uop_mul(ctx, decay, lr_value), base));
    PolyUOp *delta = g ? poly_uop_cast(ctx, g, param->dtype) : NULL;
    out->param_new = split ? delta : optim_sub(ctx, base, delta);
    return (out->param_new && (cfg->momentum <= 0.0f || out->m_new)) ? 0 : -1;
  }
  case POLY_OPTIM_ADAM:
  case POLY_OPTIM_LAMB:
  case POLY_OPTIM_ADAMW: {
    if (!m_buf || !v_buf || !bc1_buf || !bc2_buf ||
        !poly_optim_validate_betas(ctx, cfg->beta1, cfg->beta2))
      return -1;
    /* (1 - beta2) * g^2 can underflow in half before it reaches the moment. */
    if (poly_dtype_eq(grad_value->dtype, POLY_FLOAT16) &&
        poly_dtype_eq(v_buf->dtype, POLY_FLOAT32)) {
      grad_value = poly_uop_cast(ctx, grad_value, v_buf->dtype);
      if (!grad_value) return -1;
    }

    PolyUOp *b1 = optim_float(ctx, cfg->beta1);
    PolyUOp *b2 = optim_float(ctx, cfg->beta2);
    PolyUOp *one_minus_b1 = optim_float(ctx, 1.0 - cfg->beta1);
    PolyUOp *one_minus_b2 = optim_float(ctx, 1.0 - cfg->beta2);
    if (!b1 || !b2 || !one_minus_b1 || !one_minus_b2) return -1;

    PolyUOp *m_value = poly_uop_add(
        ctx, poly_uop_mul(ctx, b1, m_buf), poly_uop_mul(ctx, one_minus_b1, grad_value)
    );
    PolyUOp *g_sq = poly_uop_mul(ctx, grad_value, grad_value);
    PolyUOp *v_value =
        poly_uop_add(ctx, poly_uop_mul(ctx, b2, v_buf), poly_uop_mul(ctx, one_minus_b2, g_sq));

    PolyUOp *bc1_value = poly_uop_mul(ctx, bc1_buf, b1);
    PolyUOp *bc2_value = poly_uop_mul(ctx, bc2_buf, b2);
    out->m_new = optim_assign_uop_target(ctx, m_buf, poly_uop_cast(ctx, m_value, m_buf->dtype));
    out->v_new = optim_assign_uop_target(ctx, v_buf, poly_uop_cast(ctx, v_value, v_buf->dtype));
    out->bc1_new = optim_assign_uop_target(ctx, bc1_buf, bc1_value);
    out->bc2_new = optim_assign_uop_target(ctx, bc2_buf, bc2_value);
    if (!out->m_new || !out->v_new || !out->bc1_new || !out->bc2_new) return -1;

    PolyUOp *one = optim_float(ctx, 1.0);
    PolyUOp *bc1_denom = optim_sub(ctx, one, out->bc1_new);
    PolyUOp *bc2_denom = optim_sub(ctx, one, out->bc2_new);
    PolyUOp *numerator = out->m_new;
    PolyUOp *v_hat = optim_div(ctx, out->v_new, bc2_denom);
    PolyUOp *eps = optim_float(ctx, cfg->eps);
    PolyUOp *denom =
        (v_hat && eps) ? poly_uop_add(ctx, poly_uop_alu1(ctx, POLY_OP_SQRT, v_hat), eps) : NULL;
    if (!bc1_denom || !denom) return -1;
    /* For a valid FP32 beta power below one, the smallest correction is
     * 2^-24. Keep the two divisions if its product with eps can be subnormal. */
    if (cfg->eps >= 0x1p-102 && cfg->beta1 >= 0. && cfg->beta1 < 1. &&
        poly_dtype_eq(numerator->dtype, POLY_FLOAT32) &&
        poly_dtype_eq(bc1_denom->dtype, POLY_FLOAT32) && poly_dtype_eq(denom->dtype, POLY_FLOAT32))
      denom = poly_uop_mul(ctx, bc1_denom, denom);
    else
      numerator = optim_div(ctx, numerator, bc1_denom);
    PolyUOp *up = numerator && denom ? optim_div(ctx, numerator, denom) : NULL;
    PolyUOp *base = poly_uop_detach(ctx, param_value);
    up = up ? poly_uop_add(ctx, up, poly_uop_mul(ctx, decay, base)) : NULL;
    /* Current LAMB returns `self.lr * r * up` and leaves `[1]`/parameter
     * broadcasting to UOp shape inference (nn/optim.py:168-178). */
    PolyUOp *r = optim_float(ctx, 1.0);
    if (cfg->kind == POLY_OPTIM_LAMB) {
      PolyUOp *r1 = optim_norm(ctx, base), *r2 = optim_norm(ctx, up);
      r = optim_trust_ratio(ctx, r1, r2, poly_uop_div(ctx, r1, r2));
    }
    PolyUOp *lr_scaled = r ? poly_uop_mul(ctx, lr_value, r) : NULL;
    PolyUOp *step = lr_scaled ? poly_uop_mul(ctx, lr_scaled, up) : NULL;
    PolyUOp *delta = step ? poly_uop_cast(ctx, step, param->dtype) : NULL;
    out->param_new = split ? delta : optim_sub(ctx, base, delta);
    return out->param_new ? 0 : -1;
  }
  default:
    return -1;
  }
}

int poly_optim_build_update_ex(
    PolyCtx *ctx,
    const PolyOptimConfig *cfg,
    PolyUOp *lr,
    PolyUOp *weight_decay,
    PolyUOp *param,
    PolyUOp *grad,
    PolyUOp *m_buf,
    PolyUOp *v_buf,
    PolyUOp *bc1_buf,
    PolyUOp *bc2_buf,
    int64_t numel,
    PolyOptimUpdate *out
) {
  return optim_update(
      ctx, cfg, lr, weight_decay, param, grad, m_buf, v_buf, bc1_buf, bc2_buf, numel, false, out
  );
}

/* Optimizer.schedule_step concatenates values and contiguous gradients.
 * Each device-free root is packed separately from the executable graph. */
static PolyUOp *optim_pack(PolyCtx *ctx, PolyTensor **tensors, int n, bool logical, bool gradient) {
  PolyUOp **parts = calloc((size_t)n, sizeof(*parts));
  if (!parts) return NULL;
  PolyUOp *out = NULL;
  for (int i = 0; i < n; i++) {
    PolyUOp *u =
        logical ? poly_tensor_uop_logical(tensors[i]) : poly_tensor_uop_physical(tensors[i]);
    if (!u || !poly_ctx_owns_ptr(ctx, u)) goto done;
    if (gradient) u = poly_uop_contiguous(ctx, u);
    if (!(parts[i] = poly_uop_flatten(ctx, u))) goto done;
  }
  out = poly_uop_cat(ctx, parts, n, 0);
done:
  free(parts);
  return out;
}

/* Split the update before subtracting so each original parameter retains its
 * own detach, shape and assignment target. */
static PolyUOp *optim_apply_slice(
    PolyCtx *ctx,
    PolyUOp *target,
    PolyUOp *step,
    int64_t lo,
    int64_t hi
) {
  int ndim = poly_uop_ndim(ctx, target);
  const int64_t *dims = poly_uop_max_shape_dims(ctx, target);
  if (ndim < 0 || (ndim && !dims) || !step) return NULL;
  int64_t bounds[1][2] = {{lo, hi}};
  PolyUOp *part = poly_uop_shrink(ctx, step, bounds, 1);
  if (part) part = poly_uop_reshape(ctx, part, dims, ndim);
  return part ? optim_sub(ctx, poly_uop_detach(ctx, target), part) : NULL;
}

static int optim_build_step(
    bool fused,
    PolyCtx *ctx,
    const PolyOptimConfig *cfg,
    PolyTensor *lr,
    PolyTensor **params,
    PolyTensor **grads,
    int n_params,
    PolyTensor **m_tensors,
    PolyTensor **v_tensors,
    PolyTensor *bc1_tensor,
    PolyTensor *bc2_tensor,
    PolyTensor **out_tensors,
    int out_cap
) {
  if (!ctx || !cfg || !lr || !params || !grads || n_params <= 0) return -1;
  bool adam =
      (cfg->kind == POLY_OPTIM_ADAM || cfg->kind == POLY_OPTIM_ADAMW || cfg->kind == POLY_OPTIM_LAMB
      );
  bool sgd_momentum =
      ((cfg->kind == POLY_OPTIM_SGD || cfg->kind == POLY_OPTIM_LARS) && cfg->momentum > 0.0f);
  bool rmsprop = cfg->kind == POLY_OPTIM_RMSPROP;
  bool has_m = adam || sgd_momentum || (rmsprop && cfg->momentum > 0);
  bool has_v = adam || rmsprop;
  PolyUOp *lr_physical = optim_lr_uop(ctx, poly_tensor_uop_physical(lr));
  PolyUOp *lr_logical = optim_lr_uop(ctx, poly_tensor_uop_logical(lr));
  if (!lr_physical) return -1;
  if (fused && rmsprop) return -1;
  int groups = fused ? 1 : n_params;
  if (n_params > (INT32_MAX - 2) / 3) return -1;
  int needed = n_params + groups * ((int)has_m + (int)has_v) + (adam ? 2 : 0);
  if (!out_tensors || out_cap < needed) return needed;

  if (has_m && !m_tensors) return -1;
  if (has_v && !v_tensors) return -1;
  if (adam && (!bc1_tensor || !bc2_tensor)) return -1;

  PolyUOp *bc1_logical = adam ? poly_tensor_uop_logical(bc1_tensor) : NULL;
  PolyUOp *bc2_logical = adam ? poly_tensor_uop_logical(bc2_tensor) : NULL;
  PolyUOp *bc1_physical = adam ? poly_tensor_uop_physical(bc1_tensor) : NULL;
  PolyUOp *bc2_physical = adam ? poly_tensor_uop_physical(bc2_tensor) : NULL;
  if (adam && (!bc1_physical || !bc2_physical || !poly_ctx_owns_ptr(ctx, bc1_physical) ||
               !poly_ctx_owns_ptr(ctx, bc2_physical) || optim_uop_numel(ctx, bc1_physical) != 1 ||
               optim_uop_numel(ctx, bc2_physical) != 1 ||
               poly_tensor_device(bc1_tensor) != poly_tensor_device(lr) ||
               poly_tensor_device(bc2_tensor) != poly_tensor_device(lr)))
    return -1;

  int64_t total = 0;
  bool any_logical = false;
  /* Validate the complete batch before constructing any assignment effects. */
  for (int i = 0; i < n_params; i++) {
    if (!params[i] || !grads[i] || poly_tensor_device(lr) != poly_tensor_device(params[i]))
      return -1;
    PolyUOp *param_physical = poly_tensor_uop_physical(params[i]);
    PolyUOp *grad_physical = poly_tensor_uop_physical(grads[i]);
    if (!param_physical || !grad_physical || !poly_ctx_owns_ptr(ctx, param_physical) ||
        !poly_ctx_owns_ptr(ctx, grad_physical))
      return -1;
    int64_t numel = optim_uop_numel(ctx, param_physical);
    if (numel <= 0 || optim_uop_numel(ctx, grad_physical) != numel) return -1;
    if (fused) {
      if (numel > INT64_MAX - total ||
          poly_tensor_device(params[i]) != poly_tensor_device(grads[i]))
        return -1;
      total += numel;
      any_logical |= optim_tensor_has_logical(params[i]);
      if (i + 1 < n_params) continue;
      numel = total;
    }
    int group = fused ? 0 : i;

    if (has_m) {
      if (!m_tensors[group] ||
          poly_tensor_device(m_tensors[group]) != poly_tensor_device(params[i]))
        return -1;
      PolyUOp *m_physical = poly_tensor_uop_physical(m_tensors[group]);
      if (!m_physical || !poly_ctx_owns_ptr(ctx, m_physical) ||
          optim_uop_numel(ctx, m_physical) != numel)
        return -1;
    }
    if (has_v) {
      if (!v_tensors[group] ||
          poly_tensor_device(v_tensors[group]) != poly_tensor_device(params[i]))
        return -1;
      PolyUOp *v_physical = poly_tensor_uop_physical(v_tensors[group]);
      if (!v_physical || !poly_ctx_owns_ptr(ctx, v_physical) ||
          optim_uop_numel(ctx, v_physical) != numel)
        return -1;
    }
  }

  PolyTensor **targets = calloc((size_t)needed, sizeof(PolyTensor *));
  PolyUOp **logical_effects = calloc((size_t)needed, sizeof(PolyUOp *));
  PolyUOp **physical_effects = calloc((size_t)needed, sizeof(PolyUOp *));
  if (!targets || !logical_effects || !physical_effects) {
    free(targets);
    free(logical_effects);
    free(physical_effects);
    return -1;
  }

  int rc = -1;
  int m_base = adam ? 2 : 0;
  int v_base = m_base + (has_m ? groups : 0);
  int param_base = v_base + (has_v ? groups : 0);

  for (int i = 0; i < groups; i++) {
    bool param_has_logical = fused ? any_logical : optim_tensor_has_logical(params[i]);
    bool m_has_logical = has_m && optim_tensor_has_logical(m_tensors[i]);
    bool v_has_logical = has_v && optim_tensor_has_logical(v_tensors[i]);
    bool build_logical = param_has_logical || m_has_logical || v_has_logical;
    PolyUOp *param_physical = fused ? optim_pack(ctx, params, n_params, false, false)
                                    : poly_tensor_uop_physical(params[i]);
    PolyUOp *grad_physical =
        fused ? optim_pack(ctx, grads, n_params, false, true) : poly_tensor_uop_physical(grads[i]);
    PolyUOp *param_logical = build_logical && fused ? optim_pack(ctx, params, n_params, true, false)
                                                    : poly_tensor_uop_logical(params[i]);
    PolyUOp *grad_logical = build_logical && fused ? optim_pack(ctx, grads, n_params, true, true)
                                                   : poly_tensor_uop_logical(grads[i]);
    if (fused && (optim_uop_numel(ctx, param_physical) != total ||
                  optim_uop_numel(ctx, grad_physical) != total))
      goto done;
    int64_t numel = optim_uop_numel(ctx, param_physical);
    PolyOptimUpdate logical_update = {0}, physical_update = {0};
    if (build_logical &&
        (!lr_logical || !param_logical || !grad_logical || !poly_ctx_owns_ptr(ctx, lr_logical) ||
         !poly_ctx_owns_ptr(ctx, param_logical) || !poly_ctx_owns_ptr(ctx, grad_logical) ||
         optim_uop_numel(ctx, param_logical) != numel ||
         optim_uop_numel(ctx, grad_logical) != numel ||
         (has_m && (!poly_tensor_uop_logical(m_tensors[i]) ||
                    !poly_ctx_owns_ptr(ctx, poly_tensor_uop_logical(m_tensors[i])) ||
                    optim_uop_numel(ctx, poly_tensor_uop_logical(m_tensors[i])) != numel)) ||
         (has_v && (!poly_tensor_uop_logical(v_tensors[i]) ||
                    !poly_ctx_owns_ptr(ctx, poly_tensor_uop_logical(v_tensors[i])) ||
                    optim_uop_numel(ctx, poly_tensor_uop_logical(v_tensors[i])) != numel)) ||
         (adam && (!bc1_logical || !bc2_logical || !poly_ctx_owns_ptr(ctx, bc1_logical) ||
                   !poly_ctx_owns_ptr(ctx, bc2_logical)))))
      goto done;
    if (optim_update(
            ctx, cfg, lr_physical, NULL, param_physical, grad_physical,
            has_m ? poly_tensor_uop_physical(m_tensors[i]) : NULL,
            has_v ? poly_tensor_uop_physical(v_tensors[i]) : NULL, bc1_physical, bc2_physical,
            numel, fused, &physical_update
        ) != 0 ||
        (build_logical && optim_update(
                              ctx, cfg, lr_logical, NULL, param_logical, grad_logical,
                              has_m ? poly_tensor_uop_logical(m_tensors[i]) : NULL,
                              has_v ? poly_tensor_uop_logical(v_tensors[i]) : NULL, bc1_logical,
                              bc2_logical, numel, fused, &logical_update
                          ) != 0))
      goto done;

    int64_t offset = 0;
    for (int j = i; j < (fused ? n_params : i + 1); j++) {
      PolyUOp *param = poly_tensor_uop_physical(params[j]);
      int64_t end = fused ? offset + optim_uop_numel(ctx, param) : numel;
      PolyUOp *value = fused ? optim_apply_slice(ctx, param, physical_update.param_new, offset, end)
                             : physical_update.param_new;
      if (!value ||
          !(physical_effects[param_base + j] = optim_assign_uop_target(ctx, param, value)))
        goto done;
      if (optim_tensor_has_logical(params[j])) {
        PolyUOp *target = poly_tensor_uop_logical(params[j]);
        PolyUOp *next = fused
                            ? optim_apply_slice(ctx, target, logical_update.param_new, offset, end)
                            : logical_update.param_new;
        if (!next ||
            !(logical_effects[param_base + j] = optim_assign_uop_target(ctx, target, next)))
          goto done;
      }
      targets[param_base + j] = params[j];
      offset = end;
    }

    if (has_m) {
      if (!physical_update.m_new || (build_logical && !logical_update.m_new)) goto done;
      targets[m_base + i] = m_tensors[i];
      if (m_has_logical) logical_effects[m_base + i] = logical_update.m_new;
      physical_effects[m_base + i] = physical_update.m_new;
    }
    if (has_v) {
      if (!physical_update.v_new || (build_logical && !logical_update.v_new)) goto done;
      targets[v_base + i] = v_tensors[i];
      if (v_has_logical) logical_effects[v_base + i] = logical_update.v_new;
      physical_effects[v_base + i] = physical_update.v_new;
    }
    if (adam) {
      if (!physical_update.bc1_new || !physical_update.bc2_new ||
          (build_logical && (!logical_update.bc1_new || !logical_update.bc2_new)))
        goto done;
      if (i == 0) {
        targets[0] = bc1_tensor;
        physical_effects[0] = physical_update.bc1_new;
        targets[1] = bc2_tensor;
        physical_effects[1] = physical_update.bc2_new;
      } else if (physical_effects[0] != physical_update.bc1_new ||
                 physical_effects[1] != physical_update.bc2_new) {
        goto done;
      }
    }
  }

  if (adam) {
    if (optim_tensor_has_logical(bc1_tensor))
      logical_effects[0] = optim_adam_bias_update(ctx, bc1_logical, cfg->beta1);
    if (optim_tensor_has_logical(bc2_tensor))
      logical_effects[1] = optim_adam_bias_update(ctx, bc2_logical, cfg->beta2);
  }

  for (int i = 0; i < needed; i++)
    if (!targets[i] || !physical_effects[i] ||
        (optim_tensor_has_logical(targets[i]) && !logical_effects[i]))
      goto done;

  /* Pinned Optimizer.schedule_step advances every current Tensor.uop with
   * assign (nn/optim.py:41-57; tensor.py:230-257). Preserve that exact program
   * on the executable side, and apply it independently to the retained
   * logical operands so export/re-placement never inherits physical storage. */
  bool standalone = !ctx->optim_step;
  if (standalone && poly_optim_begin_step(ctx) != 0) goto done;
  for (int i = 0; i < needed; i++) {
    PolyUOp *logical_effect = optim_tensor_has_logical(targets[i]) ? logical_effects[i] : NULL;
    if (!poly_tensor_assign_after(ctx, targets[i], logical_effect, physical_effects[i])) {
      if (standalone) poly_optim_end_step(ctx, false);
      goto done;
    }
  }
  if (standalone) poly_optim_end_step(ctx, true);
  memcpy(out_tensors, targets, (size_t)needed * sizeof(PolyTensor *));
  rc = needed;

done:
  free(logical_effects);
  free(physical_effects);
  free(targets);
  return rc;
}

int poly_optim_build_step_ex(
    PolyCtx *ctx,
    bool fused,
    const PolyOptimConfig *cfg,
    PolyTensor *lr,
    PolyTensor **params,
    PolyTensor **grads,
    int n_params,
    PolyTensor **m_tensors,
    PolyTensor **v_tensors,
    PolyTensor *bc1_tensor,
    PolyTensor *bc2_tensor,
    PolyTensor **out_tensors,
    int out_cap
) {
  if (!ctx) return -1;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "poly_optim_build_step");
  int result = optim_build_step(
      fused, ctx, cfg, lr, params, grads, n_params, m_tensors, v_tensors, bc1_tensor, bc2_tensor,
      out_tensors, out_cap
  );
  if (result < 0)
    poly_error_set(
        ctx, "OPTIMIZER_GRAPH_INVALID", "optimizer.build",
        "optimizer update graph could not be built"
    );
  poly_error_end(ctx, &scope, result < 0 ? -1 : 0);
  return result;
}

int poly_optim_build_step(
    PolyCtx *ctx,
    const PolyOptimConfig *cfg,
    PolyTensor *lr,
    PolyTensor **params,
    PolyTensor **grads,
    int n_params,
    PolyTensor **m_tensors,
    PolyTensor **v_tensors,
    PolyTensor *bc1_tensor,
    PolyTensor *bc2_tensor,
    PolyTensor **out_tensors,
    int out_cap
) {
  return poly_optim_build_step_ex(
      ctx, false, cfg, lr, params, grads, n_params, m_tensors, v_tensors, bc1_tensor, bc2_tensor,
      out_tensors, out_cap
  );
}
