#ifndef POLY_TENSOR_INTERNAL_H
#define POLY_TENSOR_INTERNAL_H

#include "tensor.h"

/* Keep these implementation details outside the installed Tensor API. */
#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

int poly_tensor_add_grad(PolyTensor *tensor, PolyTensor *term);
int poly_jit_grad_event(PolyTensor *tensor, PolyTensor *value, bool replace);

void poly_tensor_fail_step(PolyCtx *ctx, PolyUOp *linear, int first);
PolyUOp *poly_tensor_lower_precompiled(PolyCtx *ctx, PolyUOp *function);

/* A failed inline call can only undo bindings appended by that call. */
int poly_tensor_capture_binding_count(const PolyTensorCapture *capture);
void poly_tensor_capture_rollback(PolyTensorCapture *capture, int count);

/* Movement, detach and bitcast preserve bytes. AFTER still orders a write. */
PolyUOp *poly_tensor_view_base(PolyUOp *u);
PolyUOp *poly_arange_default_int(PolyCtx *ctx, int64_t start, int64_t stop, int64_t step);
bool poly_broadcast_dim_equal(PolyUOp *a, PolyUOp *b);
PolyUOp *poly_diagonal_root(PolyCtx *ctx, PolyUOp *x, int64_t offset, int dim1, int dim2);
PolyUOp *poly_max_axes_root(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim);
PolyUOp *poly_full_from_scalar(PolyCtx *ctx, const int64_t *shape, int ndim, PolyUOp *scalar);
PolyUOp *poly_tri_mask(PolyCtx *ctx, int64_t r, int64_t c, PolyUOp *diagonal, bool strict);
PolyUOp *poly_unsqueeze_axis(PolyCtx *ctx, PolyUOp *x, int axis);
PolyUOp *poly_reduce_axes_root(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyOps op,
    int64_t *axes,
    int n_axes,
    bool keepdim
);
PolyUOp *poly_sum_axes_root(PolyCtx *ctx, PolyUOp *x, int64_t *axes, int n_axes, bool keepdim);
PolyUOp *poly_sum_axes_root_dtype(
    PolyCtx *ctx,
    PolyUOp *x,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    const PolyDType *dtype
);
PolyTensor *poly_tensor_composite_result(
    PolyCtx *ctx,
    PolyUOp *logical,
    PolyUOp *physical,
    PolyTensor **inputs,
    int n_inputs
);
bool poly_tensor_roots_owned_by_ctx(PolyCtx *ctx, const PolyTensor *tensor);
int poly_tensor_static_shape(PolyCtx *ctx, PolyUOp *u, int64_t *shape);
int poly_tensor_unary_builds_logical(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_unary_result(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyUOp *logical,
    PolyUOp *physical
);
bool poly_uop_extent_concrete(PolyUOp *u, int64_t *out);
int poly_uop_shape(PolyCtx *ctx, PolyUOp *u, int64_t *out_shape);

static inline PolyUOp *tensor_current_uop(PolyTensor *tensor) {
  return tensor ? tensor->uop_physical : NULL;
}

/* Tensor._apply_uop: paired ownership for existing ElementwiseMixin programs. */
#define TENSOR_UNARY_COMPOSITION(name, build)                                                      \
  PolyTensor *poly_tensor_##name(PolyCtx *ctx, PolyTensor *src) {                                  \
    int logical = poly_tensor_unary_builds_logical(ctx, src);                                      \
    if (logical < 0 || !tensor_current_uop(src)) return NULL;                                      \
    return poly_tensor_unary_result(                                                               \
        ctx, src, logical ? build(ctx, src->uop_logical) : NULL, build(ctx, src->uop_physical)     \
    );                                                                                             \
  }

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#endif
