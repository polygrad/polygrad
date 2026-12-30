/* tensor.h -- Tensor ownership and paired physical/logical operations. */
#ifndef POLY_TENSOR_H
#define POLY_TENSOR_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Core frontend tensor handle.
 *
 * PolyUOp stays the pure logical value graph. PolyTensor is the C-side value
 * reference used by frontends. The tensor carries two roots: logical is the
 * exportable/re-placement expression, while physical is the mandatory current
 * tinygrad-shaped execution/readback root. poly_tensor_uop() returns physical;
 * portable export/provenance uses uop_logical explicitly.
 */

typedef enum {
  POLY_TENSOR_VALUE = 0,
  POLY_TENSOR_PLACE = 1,
  POLY_TENSOR_BARRIER = 2,
} PolyTensorRole;

typedef enum {
  POLY_TENSOR_PROVENANCE_UNKNOWN = 0,
  POLY_TENSOR_PROVENANCE_USER_INPUT = 1,
  POLY_TENSOR_PROVENANCE_PARAM_INIT = 2,
  POLY_TENSOR_PROVENANCE_STATE_LOADED = 3,
  POLY_TENSOR_PROVENANCE_CONST_INIT = 4,
  POLY_TENSOR_PROVENANCE_COMPUTED = 5,
} PolyTensorProvenance;

enum { POLY_GRAD_AUTO, POLY_GRAD_SUPPLIED, POLY_GRAD_INCOMPLETE };

struct PolyTensor {
  PolyUOp *uop_logical;
  PolyUOp *uop_physical;
  PolyLogicalPolicy logical_policy;
  PolyLogicalState logical_state;
  PolyTensorRole role;
  PolyDevice device;
  uint64_t order;
  PolyTensor *source;
  PolyTensorProvenance provenance;
  bool is_param;
  /* A replacement initializer must be checked again for shared graph roots. */
  bool initializer_registered;
  uint8_t grad_state;
  /* C mechanics for Tinygrad's weak live-Tensor registry. */
  PolyCtx *owner_ctx;
  uint32_t owner_refs;
  int owner_slot;
  /* Tensor.grad owns a handle independently of any language wrapper. */
  PolyTensor *grad;
  /* Before storage exists, distinguish views of equal computations.
   * A view is newer than its origin. An owner starts at its own order
   * or gets a newer origin on replacement. Zero means no views yet. */
  uint64_t view_origin;
};

PolyTensor *poly_tensor_create_with_roots(
    PolyCtx *ctx,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
);

/* FFI adaptation for one-operand results whose portable availability follows
 * the source Tensor independently of the ambient context policy. */
PolyTensor *poly_tensor_create_result_like(
    PolyCtx *ctx,
    PolyTensor *input,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
);

/* Tensor constructors return one owned handle, including identity returns.
 * Internal accessors and same-object mutators are borrowed. */
PolyTensor *poly_tensor_retain(PolyTensor *tensor);

void poly_tensor_release(PolyTensor *tensor);

PolyTensor *poly_tensor_arange_int(
    PolyCtx *ctx,
    int64_t start,
    int64_t stop,
    int64_t step,
    PolyDType dtype,
    PolyDevice device
);
PolyTensor *poly_tensor_arange_float(
    PolyCtx *ctx,
    double start,
    double stop,
    double step,
    PolyDType dtype,
    PolyDevice device
);
PolyTensor *poly_tensor_triu(PolyCtx *ctx, PolyTensor *src, int diagonal);
PolyTensor *poly_tensor_tril(PolyCtx *ctx, PolyTensor *src, int diagonal);

/* Borrow CPU storage. The caller must keep the bytes alive through the last
 * use of all views, lazy computations and captured programs. */
PolyTensor *poly_tensor_from_blob(
    PolyCtx *ctx,
    void *ptr,
    PolyDType dtype,
    const int64_t *dims,
    int ndim
);

/* Tensor.empty declares an ALLOC and binds it on export. */
PolyTensor *poly_tensor_alloc(
    PolyCtx *ctx,
    PolyDType dtype,
    const int64_t *dims,
    int ndim,
    PolyDevice device
);

/* Low-level C users attach memory and capture calls with a stable BUFFER. */
PolyTensor *poly_tensor_empty(
    PolyCtx *ctx,
    PolyDType scalar_dtype,
    const int64_t *dims,
    int ndim,
    PolyDevice device
);

PolyTensor *poly_tensor_empty_uop(
    PolyCtx *ctx,
    PolyDType scalar_dtype,
    PolyUOp **dims,
    int ndim,
    PolyDevice device
);

/* CreationMixin.empty preserves the complete device identity (e.g. DISK:path). */
PolyTensor *poly_tensor_empty_uop_name(
    PolyCtx *ctx,
    PolyDType scalar_dtype,
    PolyUOp **dims,
    int ndim,
    const char *device
);

/* Requires ndim >= 1 and non-NULL dims; for a scalar, import shape [1] then reshape to []. */
PolyTensor *poly_tensor_from_host(
    PolyCtx *ctx,
    void *ptr,
    size_t nbytes,
    PolyDType scalar_dtype,
    const int64_t *dims,
    int ndim
);

/* Pinned Tensor.manual_seed/Tensor.rand stateful RNG surface. RNG state is
 * owned by ctx and separated by exact device identity. */
void poly_tensor_manual_seed(PolyCtx *ctx, int64_t seed);

/* Tensor.replace leaves existing views attached to the previous value. */
int poly_tensor_replace_roots(
    PolyCtx *ctx,
    PolyTensor *tensor,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
);

/* Internal graph rewrites and symbolic JIT rebinding keep the same views. */
int poly_tensor_set_roots(
    PolyCtx *ctx,
    PolyTensor *tensor,
    PolyUOp *uop_logical,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
);

PolyTensor *poly_tensor_to(PolyCtx *ctx, PolyTensor *tensor, const char *device, bool force);
int poly_tensor_to_inplace(PolyCtx *ctx, PolyTensor *tensor, const char *device);
PolyTensor *poly_tensor_to_device(PolyCtx *ctx, PolyTensor *tensor, PolyDevice device);

PolyTensor *poly_tensor_to_device_name(PolyCtx *ctx, PolyTensor *tensor, const char *device);

PolyTensor *poly_tensor_assign(PolyCtx *ctx, PolyTensor *target, PolyTensor *value);

/* Declare independent gradient targets before constructing the loss. */
int poly_tensor_prepare_parameters(PolyCtx *ctx, PolyTensor **params, int n);

PolyTensor *poly_tensor_clone_into(PolyCtx *ctx, PolyTensor *target, PolyTensor *source);

PolyTensor *poly_tensor_clone(PolyCtx *ctx, PolyTensor *source, PolyDevice device);
PolyTensor *poly_tensor_clone_name(PolyCtx *ctx, PolyTensor *source, const char *device);

int poly_tensor_custom_kernel(
    PolyCtx *ctx,
    PolyUOp *body,
    PolyTensor **inputs,
    int n_inputs,
    uint32_t grad_fxn_key,
    PolyTensor **outputs
);

/* Build value-producing FUNCTION roots from result Tensors and ordered input
 * UOps captured before body execution (tinygrad/function.py:43-79). */
int poly_tensor_function(
    PolyCtx *ctx,
    PolyTensor **results,
    int n_results,
    PolyUOp **logical_inputs,
    PolyUOp **physical_inputs,
    int n_inputs,
    const char *name,
    bool allow_implicit,
    bool precompile,
    bool precompile_backward,
    PolyTensor **outputs
);

/* Take the allocation boundary before running a function body. Pass it
 * to _at so caller-owned empty tensors and local temporaries stay distinct. */
int64_t poly_tensor_function_begin(PolyCtx *ctx);
int poly_tensor_function_at(
    PolyCtx *ctx,
    int64_t start,
    PolyTensor **results,
    int n_results,
    PolyUOp **logical_inputs,
    PolyUOp **physical_inputs,
    int n_inputs,
    const char *name,
    bool allow_implicit,
    bool precompile,
    bool precompile_backward,
    PolyTensor **outputs
);

PolyTensor *poly_tensor_alu1(PolyCtx *ctx, PolyOps op, PolyTensor *src);

PolyTensor *poly_tensor_alu2(PolyCtx *ctx, PolyOps op, PolyTensor *a, PolyTensor *b);

PolyTensor *poly_tensor_alu3(PolyCtx *ctx, PolyOps op, PolyTensor *a, PolyTensor *b, PolyTensor *c);

/* rounding: 0 true division, 1 truncate, 2 floor; selected after promotion. */
PolyTensor *poly_tensor_div(PolyCtx *ctx, PolyTensor *dividend, PolyTensor *divisor, int rounding);

PolyTensor *poly_tensor_exp(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_log(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_abs(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_sign(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_floor(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_ceil(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_round(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_isnan(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_isinf(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_reciprocal(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_mish(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_hardswish(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_softplus(PolyCtx *ctx, PolyTensor *src, double beta);
PolyTensor *poly_tensor_elu(PolyCtx *ctx, PolyTensor *src, double alpha);
PolyTensor *poly_tensor_leaky_relu(PolyCtx *ctx, PolyTensor *src, double slope);
/* Preserve scalar dtype (including integer slopes) or a Tensor slope. */
PolyTensor *poly_tensor_leaky_relu_tensor(PolyCtx *ctx, PolyTensor *src, PolyTensor *slope);
PolyTensor *poly_tensor_elu_tensor(PolyCtx *ctx, PolyTensor *src, PolyTensor *alpha);
/* inverse is optional: NULL builds Tensor 1/beta; host scalar beta supplies its
 * already evaluated reciprocal to preserve scalar constant folding. */
PolyTensor *poly_tensor_softplus_tensor(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *beta,
    PolyTensor *inverse
);
PolyTensor *poly_tensor_logaddexp(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);
PolyTensor *poly_tensor_hardsigmoid(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *alpha,
    PolyTensor *beta
);
/* At least one bound must be non-NULL. */
PolyTensor *poly_tensor_clamp(PolyCtx *ctx, PolyTensor *src, PolyTensor *lo, PolyTensor *hi);
PolyTensor *poly_tensor_isinf_flags(PolyCtx *ctx, PolyTensor *src, bool positive, bool negative);
PolyTensor *poly_tensor_square(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_rsqrt(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_relu6(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_logical_not(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_eq(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);
PolyTensor *poly_tensor_ne(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);
PolyTensor *poly_tensor_ge(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);
PolyTensor *poly_tensor_le(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);
PolyTensor *poly_tensor_neg(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_repeat(PolyCtx *ctx, PolyTensor *src, const int64_t *repeats, int count);
PolyTensor *poly_tensor_repeat_interleave(PolyCtx *ctx, PolyTensor *src, int repeats, int dim);
PolyTensor *poly_tensor_triu_tensor(PolyCtx *ctx, PolyTensor *src, PolyTensor *diagonal);
PolyTensor *poly_tensor_tril_tensor(PolyCtx *ctx, PolyTensor *src, PolyTensor *diagonal);

PolyTensor *poly_tensor_cos(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_tan(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_log1p(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_expm1(PolyCtx *ctx, PolyTensor *src);

/* Composed pointwise/loss methods; reduction: 0=none, 1=sum, 2=mean.
 * Optional weights/ignore_index may be NULL. Scalar arguments are Tensor
 * handles to preserve their original weak dtype through promotion. */
PolyTensor *poly_tensor_log10(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_atanh(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_asinh(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_acosh(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_asin(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_acos(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_atan(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_logsigmoid(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_sinh(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_cosh(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_erf(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_erfc(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_erfinv(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_ndtri(PolyCtx *ctx, PolyTensor *x);
/* Inverse log Normal CDF. */
PolyTensor *poly_tensor_ndtri_exp(PolyCtx *ctx, PolyTensor *x);

/* Log scaled complementary error function. */
PolyTensor *poly_tensor_log_erfcx(PolyCtx *ctx, PolyTensor *x);
PolyTensor *poly_tensor_log_ndtr(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_digamma(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_lgamma(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_softsign(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_isfinite(PolyCtx *ctx, PolyTensor *x);

PolyTensor *poly_tensor_celu(PolyCtx *ctx, PolyTensor *x, PolyTensor *alpha);

PolyTensor *poly_tensor_selu(PolyCtx *ctx, PolyTensor *x, PolyTensor *alpha, PolyTensor *gamma);

PolyTensor *poly_tensor_copysign(PolyCtx *ctx, PolyTensor *x, PolyTensor *other);

PolyTensor *poly_tensor_lerp(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *end,
    PolyTensor *weight,
    bool scalar_weight
);

PolyTensor *poly_tensor_isclose(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *other,
    PolyTensor *rtol,
    PolyTensor *atol,
    bool equal_nan
);

PolyTensor *poly_tensor_binary_crossentropy(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    int reduction
);

/* Cross-entropy follows Tensor.cross_entropy; class axis is explicit in C.
 * Reduction: 0=none, 1=sum, 2=mean. Weight/ignore_index belong to nll_loss. */
PolyTensor *poly_tensor_cross_entropy(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    int axis,
    int reduction,
    double smoothing
);

PolyTensor *poly_tensor_mse_loss(PolyCtx *ctx, PolyTensor *x, PolyTensor *target);

PolyTensor *poly_tensor_binary_crossentropy_logits(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    PolyTensor *weight,
    int reduction
);

PolyTensor *poly_tensor_nll_loss(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    PolyTensor *weight,
    PolyTensor *ignore_index,
    int reduction
);

PolyTensor *poly_tensor_prod(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
);

PolyTensor *poly_tensor_logsumexp(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
);

PolyTensor *poly_tensor_normalize(PolyCtx *ctx, PolyTensor *src, double p, int axis, double eps);

PolyTensor *poly_tensor_logcumsumexp(PolyCtx *ctx, PolyTensor *src, int axis);

PolyTensor *poly_tensor_gelu_exact(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_diag(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_diagonal(PolyCtx *ctx, PolyTensor *src, int64_t offset, int dim1, int dim2);

PolyTensor *poly_tensor_unfold(PolyCtx *ctx, PolyTensor *src, int dim, int64_t size, int64_t step);

PolyTensor *poly_tensor_argmin(PolyCtx *ctx, PolyTensor *src, int axis, bool keepdim);

PolyTensor *poly_tensor_pad_mode(PolyCtx *ctx, PolyTensor *src, int64_t *pairs, int ndim, int mode);

PolyTensor *poly_tensor_gelu(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_stack(PolyCtx *ctx, PolyTensor **inputs, int n_inputs, int dim);

PolyTensor *poly_tensor_bitwise_not(PolyCtx *ctx, PolyTensor *src);

/* reduction: 0 none, 1 sum, 2 mean, shared with the other loss boundaries. */
PolyTensor *poly_tensor_sparse_categorical_crossentropy(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *target,
    int64_t ignore_index,
    double smoothing,
    int reduction
);

PolyTensor *poly_tensor_quick_gelu(PolyCtx *ctx, PolyTensor *src);

/* Borrow the storage root of a realized JIT input or output. */
PolyUOp *poly_tensor_jit_view_base(PolyTensor *tensor);
/* Rebase a captured movement view after JIT input validation. The returned
 * Tensor owns its own roots, so prior calls retain their original inputs. */
PolyTensor *poly_tensor_rebind_jit_view(PolyCtx *ctx, PolyTensor *view, PolyTensor *input);

PolyTensor *poly_tensor_detach(PolyCtx *ctx, PolyTensor *src);

bool poly_tensor_is_param(PolyTensor *tensor);
int poly_tensor_set_is_param(PolyTensor *tensor, bool is_param);
/* The gradient is borrowed until replacement. Retain to keep it across reset. */
PolyTensor *poly_tensor_grad(PolyTensor *tensor);
int poly_tensor_grad_matches(PolyTensor *tensor, PolyTensor *cached);
int poly_tensor_set_grad(PolyTensor *tensor, PolyTensor *grad);
int poly_tensor_accumulate_grad(PolyTensor *tensor, PolyTensor *contribution);
/* The candidate snapshot is borrowed. Return 1 when a host CALL needs the
 * language callback, before publishing any result. Other errors return -1. */
int poly_tensor_backward(
    PolyCtx *ctx,
    PolyTensor *loss,
    PolyTensor *seed,
    PolyTensor **candidates,
    int n
);

/* Scalar-output gradient. Both root domains are differentiated independently;
 * host-language custom gradient callbacks must be handled by their frontend. */
PolyTensor *poly_tensor_gradient(PolyCtx *ctx, PolyTensor *loss, PolyTensor *target);
/* Adopt independently differentiated roots. Seed may be NULL. If the physical
 * callback sequence has no portable counterpart, pass NULL for logical to mark
 * the result unsupported for export. Never pass a failed differentiation. */
PolyTensor *poly_tensor_gradient_result(
    PolyCtx *ctx,
    PolyTensor *loss,
    PolyTensor *seed,
    PolyTensor *target,
    PolyUOp *logical,
    PolyUOp *physical
);
/* Borrowed current root if this live frontend Tensor is an eligible backward
 * target. Frontends own their weak wrapper registries; C owns graph admission. */
PolyUOp *poly_tensor_gradient_target(PolyCtx *ctx, PolyTensor *loss, PolyTensor *candidate);
/* One loss traversal for a frontend registry snapshot. Each candidate gets a
 * byte (0 or 1) in registry order, including repeated aliases. On failure
 * return -1 without publishing a partial selection. All handles are borrowed. */
int poly_tensor_gradient_targets(
    PolyCtx *ctx,
    PolyTensor *loss,
    PolyTensor **candidates,
    int n,
    uint8_t *selected
);

PolyTensor *poly_tensor_contiguous_backward(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_sum(PolyCtx *ctx, PolyTensor *src, int64_t *axes, int n_axes, bool keepdim);

PolyTensor *poly_tensor_mean(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim
);

PolyTensor *poly_tensor_max(PolyCtx *ctx, PolyTensor *src, int64_t *axes, int n_axes, bool keepdim);
PolyTensor *poly_tensor_var_axes(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    PolyTensor *correction
);

PolyTensor *poly_tensor_min(PolyCtx *ctx, PolyTensor *src, int64_t *axes, int n_axes, bool keepdim);

PolyTensor *poly_tensor_all(PolyCtx *ctx, PolyTensor *src, int64_t *axes, int n_axes, bool keepdim);

PolyTensor *poly_tensor_any(PolyCtx *ctx, PolyTensor *src, int64_t *axes, int n_axes, bool keepdim);

PolyTensor *poly_tensor_cumsum(PolyCtx *ctx, PolyTensor *src, int axis);

PolyTensor *poly_tensor_cumprod(PolyCtx *ctx, PolyTensor *src, int axis);

int poly_tensor_cummax(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    PolyTensor **values,
    PolyTensor **indices
);

int poly_tensor_cummin(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    PolyTensor **values,
    PolyTensor **indices
);

PolyTensor *poly_tensor_argmax(PolyCtx *ctx, PolyTensor *src, int axis, bool keepdim);

PolyTensor *poly_tensor_minimum(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);

PolyTensor *poly_tensor_dot(PolyCtx *ctx, PolyTensor *src, PolyTensor *weight);

/* Normalize each matrix once, then apply the odd polynomial for each step.
 * Coefficients are borrowed only during graph construction. */
PolyTensor *poly_tensor_newton_schulz(
    PolyCtx *ctx,
    PolyTensor *src,
    int steps,
    const double *coefficients,
    int n_coefficients,
    double eps
);

/* QR uses fixed matrix dimensions except R-only mode, which also accepts
 * bounded rows with minimum >= the fixed column count and fixed batch axes.
 * Outputs are owned; out_q may be NULL in R-only mode. Failure publishes none. */
int poly_tensor_qr_ex(
    PolyCtx *ctx,
    PolyTensor *src,
    int mode,
    PolyTensor **out_q,
    PolyTensor **out_r
);

/* Same modes and ownership as poly_tensor_qr_ex. Equilibrate columns
 * before QR at float32 or higher precision and restore the scales in R. */
int poly_tensor_qr_stable(
    PolyCtx *ctx,
    PolyTensor *src,
    int mode,
    PolyTensor **out_q,
    PolyTensor **out_r
);

/* Fixed-shape QR/Jacobi decomposition. Returns three owned tensors U, S, Vh
 * in distinct slots, or -1 without publishing partial results. */
int poly_tensor_svd(
    PolyCtx *ctx,
    PolyTensor *src,
    bool full_matrices,
    PolyTensor **out_u,
    PolyTensor **out_s,
    PolyTensor **out_vh
);

PolyTensor *poly_tensor_triangular_solve(
    PolyCtx *ctx,
    PolyTensor *a,
    PolyTensor *b,
    int upper,
    int transpose_a,
    int unit_diagonal
);

PolyTensor *poly_tensor_cholesky(PolyCtx *ctx, PolyTensor *src, int upper);

PolyTensor *poly_tensor_cholesky_solve(PolyCtx *ctx, PolyTensor *chol, PolyTensor *b, int upper);

PolyTensor *poly_tensor_solve(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);

/* Minimum-norm solutions and Moore-Penrose inverse. A finite rcond >= 0
 * retains singular values strictly above rcond * max(s). Default relative
 * cutoffs are 1e-5 for float32 and 1e-12 for float64 computation. */
PolyTensor *poly_tensor_lstsq(PolyCtx *ctx, PolyTensor *a, PolyTensor *b);
PolyTensor *poly_tensor_lstsq_rcond(PolyCtx *ctx, PolyTensor *a, PolyTensor *b, double rcond);
PolyTensor *poly_tensor_pinv(PolyCtx *ctx, PolyTensor *a);
PolyTensor *poly_tensor_pinv_rcond(PolyCtx *ctx, PolyTensor *a, double rcond);

/* Real symmetric, fixed-shape. Read only the chosen triangle. Return owned
 * ascending eigenvalues and corresponding eigenvector columns. */
int poly_tensor_eigh(
    PolyCtx *ctx,
    PolyTensor *src,
    bool upper,
    PolyTensor **out_w,
    PolyTensor **out_v
);

/* Value-only spectral operations use the same ordering as svd and eigh.
 * Rank uses max(atol, rtol * largest). Pass -1 for automatic rtol. */
PolyTensor *poly_tensor_svdvals(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_eigvalsh(PolyCtx *ctx, PolyTensor *src, bool upper);
PolyTensor *poly_tensor_matrix_rank(
    PolyCtx *ctx,
    PolyTensor *src,
    double atol,
    double rtol,
    bool hermitian
);
PolyTensor *poly_tensor_vector_norm(
    PolyCtx *ctx,
    PolyTensor *src,
    double order,
    int64_t *axes,
    int n_axes,
    bool keepdim
);
/* Matrix orders ±1 and ±2 use their numerical values. */
enum { POLY_NORM_FRO = 0, POLY_NORM_NUC = 3, POLY_NORM_INF = 4 };
PolyTensor *poly_tensor_matrix_norm(
    PolyCtx *ctx,
    PolyTensor *src,
    int order,
    int row_axis,
    int col_axis,
    bool keepdim
);
PolyTensor *poly_tensor_cond(PolyCtx *ctx, PolyTensor *src, int order);

/* Partial pivoting, A = P @ L @ U. P is m by m, L is m by min(m,n)
 * and U is min(m,n) by n. All output slots are distinct and owned. */
int poly_tensor_lu(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor **out_p,
    PolyTensor **out_l,
    PolyTensor **out_u
);
PolyTensor *poly_tensor_inv(PolyCtx *ctx, PolyTensor *src);
PolyTensor *poly_tensor_det(PolyCtx *ctx, PolyTensor *src);
int poly_tensor_slogdet(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor **out_sign,
    PolyTensor **out_logabsdet
);

int poly_tensor_sort(
    PolyCtx *ctx,
    PolyTensor *src,
    int dim,
    int descending,
    PolyTensor **out_values,
    PolyTensor **out_indices
);

int poly_tensor_topk(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t k,
    int dim,
    int largest,
    int sorted,
    PolyTensor **out_values,
    PolyTensor **out_indices
);

PolyTensor *poly_tensor_softmax_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    const PolyDType *dtype,
    bool logarithmic
);

PolyTensor *poly_tensor_softmax(PolyCtx *ctx, PolyTensor *src, int axis);

PolyTensor *poly_tensor_log_softmax(PolyCtx *ctx, PolyTensor *src, int axis);

PolyTensor *poly_tensor_rope(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *freqs_cos,
    PolyTensor *freqs_sin
);

PolyTensor *poly_tensor_const_like_dtype(
    PolyCtx *ctx,
    PolyTensor *ref,
    PolyArg value,
    const PolyDType *dtype
);

PolyTensor *poly_tensor_const_like_int(PolyCtx *ctx, PolyTensor *ref, int64_t value);

PolyTensor *poly_tensor_const_like_float(PolyCtx *ctx, PolyTensor *ref, double value);

PolyTensor *poly_tensor_contiguous(PolyCtx *ctx, PolyTensor *src);

/* Tensor.cat: shared logical/physical construction and runtime-owner validation. */
PolyTensor *poly_tensor_cat(PolyCtx *ctx, PolyTensor **tensors, int n_tensors, int dim);

PolyTensor *poly_tensor_reshape(PolyCtx *ctx, PolyTensor *src, const int64_t *dims, int ndim);

PolyTensor *poly_tensor_reshape_uop(PolyCtx *ctx, PolyTensor *src, PolyUOp **dims, int ndim);

/* Insert a singleton axis without resolving symbolic extents to integers. */
PolyTensor *poly_tensor_squeeze(PolyCtx *ctx, PolyTensor *src, const int64_t *axes, int n_axes);
/* Each pair contains (axis, shift). Repeated axes contribute to one offset. */
PolyTensor *poly_tensor_roll(PolyCtx *ctx, PolyTensor *src, int64_t (*pairs)[2], int count);
PolyTensor *poly_tensor_unsqueeze(PolyCtx *ctx, PolyTensor *src, int axis);

PolyTensor *poly_tensor_expand(PolyCtx *ctx, PolyTensor *src, int64_t *dims, int ndim);

PolyTensor *poly_tensor_expand_uop(PolyCtx *ctx, PolyTensor *src, PolyUOp **dims, int ndim);

PolyTensor *poly_tensor_permute(PolyCtx *ctx, PolyTensor *src, int64_t *perm, int ndim);

PolyTensor *poly_tensor_shrink(PolyCtx *ctx, PolyTensor *src, int64_t (*pairs)[2], int ndim);

PolyTensor *poly_tensor_shrink_uop(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyUOp **starts,
    PolyUOp **sizes,
    int ndim
);

PolyTensor *poly_tensor_flip(PolyCtx *ctx, PolyTensor *src, int64_t *axes, int n_axes);

PolyTensor *poly_tensor_pad_uop(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyUOp **before,
    PolyUOp **after,
    int ndim,
    PolyUOp *value
);

PolyTensor *poly_tensor_pad_value_bool(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t (*pairs)[2],
    int ndim,
    bool value
);

PolyTensor *poly_tensor_pad_value_int(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t (*pairs)[2],
    int ndim,
    int64_t value
);

PolyTensor *poly_tensor_pad_value_float(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t (*pairs)[2],
    int ndim,
    double value
);

PolyTensor *poly_tensor_pool(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation
);

/* Optional indices receives a separately owned Tensor handle. Failure leaves
 * it NULL; values and indices follow the input's logical-retention policy. */
PolyTensor *poly_tensor_max_pool2d(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    bool ceil_mode,
    PolyTensor **indices
);

PolyTensor *poly_tensor_avg_pool2d(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    bool ceil_mode,
    bool count_include_pad
);

/* Sample one axis at 1-D coordinates, using ONNX cubic_coeff_a and optional
 * outside-sample exclusion. Accumulates in at least float32, without antialiasing. */
PolyTensor *poly_tensor_cubic_sample_axis(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *coordinates,
    int axis,
    double a,
    bool exclude_outside
);
/* linear/nearest/nearest-exact follow Tinygrad. bicubic accepts two spatial
 * dimensions and floating inputs, with a=-0.75 and no antialiasing. */
PolyTensor *poly_tensor_interpolate(
    PolyCtx *ctx,
    PolyTensor *src,
    const int64_t *size,
    int n_size,
    const char *mode,
    bool align_corners
);

PolyTensor *poly_tensor_max_unpool2d(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *indices,
    const int64_t *kernel,
    int n_kernel,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const int64_t *output_size,
    int n_output
);

PolyTensor *poly_tensor_conv_transpose2d(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const int64_t *output_padding,
    int n_output_padding
);

PolyTensor *poly_tensor_conv2d(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding
);

PolyTensor *poly_tensor_batchnorm(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    PolyTensor *mean,
    PolyTensor *invstd,
    const int64_t *axes,
    int n_axes
);

PolyTensor *poly_tensor_one_hot(PolyCtx *ctx, PolyTensor *x, int64_t num_classes);

PolyTensor *poly_tensor_gather_dim(PolyCtx *ctx, PolyTensor *x, int dim, PolyTensor *index);

/* For data-dependent selections the caller reads the length first, outside
 * JIT capture. With fixed=true no host read is required. */
PolyTensor *poly_tensor_masked_select(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *mask,
    int64_t size,
    bool fixed,
    PolyArg fill
);
PolyTensor *poly_tensor_nonzero(
    PolyCtx *ctx,
    PolyTensor *x,
    int64_t size,
    bool fixed,
    PolyArg fill
);
PolyTensor *poly_tensor_multinomial(PolyCtx *ctx, PolyTensor *x, int64_t samples, bool replacement);

PolyTensor *poly_tensor_index_select(PolyCtx *ctx, PolyTensor *x, int dim, PolyTensor *index);

/* OpMixin._getitem's normalized syntax: one row per index, including new
 * axes; starts/sizes are scalar shape UOps before striding. NORMALIZED means
 * a host-list index whose negative entries were adjusted before _frompy.
 * These borrowed call arguments are not retained as another graph format. */
typedef enum {
  POLY_INDEX_NONE = 0,
  POLY_INDEX_INT = 1,
  POLY_INDEX_SLICE = 2,
  POLY_INDEX_TENSOR = 3,
  POLY_INDEX_NORMALIZED = 4
} PolyIndexKind;

PolyTensor *poly_tensor_getitem(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n
);

/* Functional Tensor._getitem(indices, value): returns the updated value without
 * mutating self or introducing storage. Uses the same normalized indices. */
PolyTensor *poly_tensor_indexed_update(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n,
    PolyTensor *value
);

/* Same normalized arguments; success0, invalid-1, conflicting live uses-2,
 * dtype mismatch-3, weak target-4, unsupported advanced DISK write-5,
 * incompatible index broadcast-6. */
int poly_tensor_setitem(
    PolyCtx *ctx,
    PolyTensor *self,
    const int *kinds,
    PolyUOp **starts,
    PolyUOp **sizes,
    const int64_t *steps,
    PolyTensor **indices,
    int n,
    PolyTensor *value
);

PolyTensor *poly_tensor_scatter(
    PolyCtx *ctx,
    PolyTensor *self,
    int dim,
    PolyTensor *index,
    PolyTensor *src,
    const char *reduce
);

PolyTensor *poly_tensor_scatter_reduce(
    PolyCtx *ctx,
    PolyTensor *self,
    int dim,
    PolyTensor *index,
    PolyTensor *src,
    const char *reduce,
    int include_self
);

PolyTensor *poly_tensor_einsum(
    PolyCtx *ctx,
    const char *formula,
    PolyTensor **tensors,
    int n_tensors
);

/* Like Tensor.sum, dtype applies after the product, even with no reduced axes. */
PolyTensor *poly_tensor_einsum_dtype(
    PolyCtx *ctx,
    const char *formula,
    PolyTensor **tensors,
    int n_tensors,
    const PolyDType *dtype
);

PolyTensor *poly_tensor_rearrange(
    PolyCtx *ctx,
    const char *formula,
    PolyTensor *tensor,
    const char *axis_names,
    const int64_t *axis_values,
    int n_axis_sizes
);

PolyUOp *poly_tensor_uop(PolyTensor *tensor);

PolyUOp *poly_tensor_uop_logical(PolyTensor *tensor);

PolyUOp *poly_tensor_uop_physical(PolyTensor *tensor);

/* Copy one complete, statically shaped, strong-dtype Tensor into caller-owned
 * host storage. nbytes must match exactly; an empty Tensor permits dst=NULL.
 * Preparation follows Tensor._buffer (contiguous, device-free/MULTI clone,
 * realize). No borrowed storage escapes. Frontends retain their capture guard. */
int poly_tensor_read(PolyCtx *ctx, PolyTensor *tensor, void *dst, size_t nbytes);

PolyLogicalPolicy poly_tensor_logical_policy(const PolyTensor *tensor);

PolyLogicalState poly_tensor_logical_state(const PolyTensor *tensor);

int poly_tensor_set_logical_policy(PolyCtx *ctx, PolyTensor *tensor, PolyLogicalPolicy policy);

PolyDevice poly_tensor_device(PolyTensor *tensor);

PolyTensorProvenance poly_tensor_provenance(PolyTensor *tensor);

void poly_tensor_set_provenance(PolyTensor *tensor, PolyTensorProvenance provenance);

/* Borrowed TUPLE(SINK, extern0, ...). Export gives the Tensors storage
 * without running the stores. Retain the tuple across collection points. */
PolyUOp *poly_tensor_export(PolyCtx *ctx, PolyTensor **inputs, int n);

/* The exported SINK can be scheduled and compiled without its bindings.
 * Link checks each used slot before any execution. */
PolyUOp *poly_tensor_schedule_linear(PolyCtx *ctx, PolyUOp *fn);
PolyUOp *poly_tensor_compile(PolyCtx *ctx, PolyUOp *fn);
PolyUOp *poly_tensor_link(PolyCtx *ctx, PolyUOp *linear, PolyUOp **externs, int n);
int poly_tensor_run(PolyCtx *ctx, PolyUOp *linear, PolyUOp **externs, int n, bool update_stats);

int poly_realize_tensors(PolyCtx *ctx, PolyTensor **inputs, int n, PolyTensor **outputs);

int poly_realize_tensors_ex(
    PolyCtx *ctx,
    PolyTensor **inputs,
    int n,
    PolyTensor **outputs,
    bool update_stats
);

/* C-only publication of already-built Tensor.assign effects. Shares view
 * alias retargeting with optimizer batches; does not realize or place roots. */
PolyTensor *poly_tensor_assign_after(
    PolyCtx *ctx,
    PolyTensor *target,
    PolyUOp *logical_after,
    PolyUOp *physical_after
);

/* Polygrad logical-lifetime boundary for composed Tensor operations. Physical
 * operands remain mandatory; this controls only the independent portable
 * result and propagates NEVER/UNSUPPORTED operand state. */
int poly_tensor_result_builds_logical(PolyCtx *ctx, PolyTensor *const *inputs, int n_inputs);

PolyTensor *poly_tensor_create_result(
    PolyCtx *ctx,
    PolyTensor *const *inputs,
    int n_inputs,
    PolyUOp *logical,
    PolyUOp *physical,
    PolyTensorRole role,
    PolyDevice device
);

/* Publish an exact executable root while preserving the Tensor's retained
 * logical root. Frontend graph construction replaces both roots explicitly
 * through poly_tensor_replace_roots. */
int poly_tensor_set_physical(
    PolyCtx *ctx,
    PolyTensor *tensor,
    PolyUOp *uop_physical,
    PolyTensorRole role,
    PolyDevice device
);

/* Apply realized replacements to live executable PolyTensor roots, preserving
 * logical roots. POLY_DEVICE_AUTO applies the map globally. */
int poly_tensor_apply_realize_map(
    PolyCtx *ctx,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    PolyDevice device
);

typedef struct {
  PolyTensor *tensor;
  PolyUOp *physical;
  PolyTensorRole role;
  PolyDevice device;
} PolyTensorRealizeSnapshot;

/* Internal realization bookkeeping. Retain exact old roots, not an inverse
 * substitution: distinct expressions can map to the same storage. */
int poly_tensor_apply_realize_map_tracked(
    PolyCtx *ctx,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    PolyDevice device,
    PolyTensorRealizeSnapshot **snapshots,
    int *n_snapshots
);
int poly_tensor_finish_realize_map(
    PolyCtx *ctx,
    PolyTensorRealizeSnapshot *snapshots,
    int n,
    bool success
);

/* Approved logical/physical boundary: after successful own materialization,
 * replace an UNTIL_REALIZE producer with an exact device-free current
 * resource, or mark unsupported forms unavailable without altering physical. */
int poly_tensor_retire_logical_resources(PolyCtx *ctx, PolyTensor **tensors, int n_tensors);

/* Construction-only ownership for Model train/eval capture. The caller keeps
 * ctx alive and ends every successful begin, including after an error. Wrap
 * returns owned Tensors and restores authoring roots between passes; sealing
 * turns their auxiliary dependencies into ordinary SINK stores. RNG returns
 * two owned handles and a device, or -1 at end (failure poisons the capture).
 * No materialization of STORE effects, nested capture or seed reset is allowed. */
typedef struct PolyTensorCapture PolyTensorCapture;

PolyTensorCapture *poly_tensor_capture_begin(PolyCtx *ctx);
/* Override only the capture-private RNG, leaving the caller's stream intact. */
PolyTensorCapture *poly_tensor_capture_begin_seeded(PolyCtx *ctx, int64_t seed);

int poly_tensor_capture_wrap(
    PolyTensorCapture *capture,
    PolyTensor **states,
    const int *mutable_state,
    int n_states,
    PolyTensor **outputs,
    int n_outputs,
    PolyTensor **wrapped
);

int poly_tensor_capture_rng(
    PolyTensorCapture *capture,
    int index,
    PolyTensor **seed,
    PolyTensor **counter
);

void poly_tensor_capture_end(PolyTensorCapture *capture);

/* Capture-owned immutable bindings. Repeated occurrences of the same pair of
 * roots share one owner. Before wrapping, binding enumerates registered state.
 * After wrapping, it enumerates only state reachable from wrapped outputs and
 * effects across all passes. Assign names after the last wrap, since indices
 * can change. Both functions return owned handles without executing the graph. */
PolyTensor *poly_tensor_capture_bind(PolyTensorCapture *capture, PolyTensor *tensor);
PolyTensor *poly_tensor_capture_binding(PolyTensorCapture *capture, int index);

bool poly_tensor_capture_allows_realize(PolyCtx *ctx, PolyTensor **inputs, int n);

/* Find a live PolyTensor representative for this storage identity, preferring
 * trainable/state metadata over anonymous aliases. This is for instance/export
 * validation, not placement decisions. */
PolyTensor *poly_tensor_find_storage_identity(PolyCtx *ctx, const PolyUOp *storage);

/* CreationMixin.full: optional storage materialization of a captured value. */
PolyTensor *poly_tensor_full_from_value(
    PolyCtx *ctx,
    PolyUOp *value_uop,
    const int64_t *dims,
    int ndim,
    PolyDevice device,
    PolyDType dtype,
    bool dtype_explicit,
    bool buffer
);

/* Paired Tensor boundaries for composed activations. These apply the exact
 * raw tinygrad-shaped program independently to retained logical and current
 * physical roots. */
PolyTensor *poly_tensor_relu(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_sigmoid(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_tanh(PolyCtx *ctx, PolyTensor *src);

PolyTensor *poly_tensor_silu(PolyCtx *ctx, PolyTensor *src);

/* Typed dtype options; ID conversion belongs to frontend.h. */
PolyTensor *poly_tensor_sum_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    const PolyDType *dtype
);
PolyTensor *poly_tensor_dot_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    const PolyDType *dtype
);
PolyTensor *poly_tensor_conv2d_dtype(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    const PolyDType *dtype
);
PolyTensor *poly_tensor_cast(PolyCtx *ctx, PolyTensor *src, PolyDType dtype);
PolyTensor *poly_tensor_bitcast(PolyCtx *ctx, PolyTensor *src, PolyDType dtype);
/* Stateless RandMixin.random_bits. The key and counter are two uint32 words each. */
PolyTensor *poly_tensor_random_bits(
    PolyCtx *ctx,
    PolyTensor *key,
    PolyTensor *counter,
    int64_t num
);
PolyTensor *poly_tensor_rand(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    PolyDType dtype,
    PolyDevice device,
    int contiguous
);
/* Concrete shapes follow rand; bounded symbolic shapes require Model capture.
 * RNG state advances by the actual draw size, never the bound's capacity. */
PolyTensor *poly_tensor_rand_like_dtype(
    PolyCtx *ctx,
    PolyTensor *like,
    PolyDType dtype,
    int contiguous
);
PolyTensor *poly_tensor_randn(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    PolyDType dtype,
    PolyDevice device
);

#ifdef __cplusplus
}
#endif

#endif
