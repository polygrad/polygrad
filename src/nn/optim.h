/*
 * optim.h -- Open optimizer graph helpers.
 *
 * Optimizers are normal tensor graph builders. Model convenience training
 * uses these helpers, and custom loops can use the same update expressions
 * before deciding how to realize/apply them.
 */

#ifndef POLY_OPTIM_H
#define POLY_OPTIM_H

#include "polygrad.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef POLY_OPTIM_NONE
#define POLY_OPTIM_NONE 0
#define POLY_OPTIM_SGD 1
#define POLY_OPTIM_ADAM 2
#define POLY_OPTIM_ADAMW 3
#endif

/* Bracket a group of builders through one realization, or until publication
 * for schedule-only use. A successful dispatch commits even if cleanup fails. */
int poly_optim_begin_step(PolyCtx *ctx);
int poly_optim_end_step(PolyCtx *ctx, bool success);

#define POLY_OPTIM_LARS 4
#define POLY_OPTIM_LAMB 5
#define POLY_OPTIM_RMSPROP 6

typedef struct {
  int kind;
  double beta1;
  double beta2;
  double eps;
  double weight_decay;
  double momentum;
  bool nesterov;
  bool classic;
  double tcoef;
  int ns_steps;
  int n_ns_coefficients;
  const double *ns_coefficients; /* Borrowed only during graph construction. */
  bool pre_wd;
} PolyOptimConfig;

/* Bias powers are stored in FP32, even with double configuration values. */
bool poly_optim_validate_betas(PolyCtx *ctx, double beta1, double beta2);

typedef struct {
  PolyUOp *param_new;
  PolyUOp *m_new;
  PolyUOp *v_new;
  PolyUOp *bc1_new;
  PolyUOp *bc2_new;
} PolyOptimUpdate;

/* Build one parameter's tinygrad-style optimizer graph. param_new is the flat
 * next parameter value. State fields are AFTER(target, STORE(target, value))
 * assignment roots, and param_new consumes those roots exactly as tinygrad
 * Optimizer._step does. lr must be an at-least-32-bit floating static scalar
 * or static shape-[1] UOp owned by ctx. Adam/AdamW require m/v and beta-power
 * scalar state; SGD ignores those inputs unless momentum is enabled.
 * Uncentered RMSprop uses beta2 as the square-average decay, v for that
 * average and optional m for momentum. Epsilon is outside sqrt (PyTorch).
 * Its state starts at zero; it does not use beta-power correction. */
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
);

/* As above, with a mutable decay scalar. NULL keeps cfg->weight_decay and
 * its existing graph topology. This does not own either scalar's storage. */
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
);

/* Tensor-level optimizer step builder shared by frontends and Model-like
 * callers. This is the C-side graph-construction part of tinygrad's
 * Optimizer.schedule_step(), not the engine scheduler. It owns no state:
 * lr, params, grads, and optional optimizer-state tensors are supplied by the
 * caller. lr must be an at-least-32-bit floating static scalar or static
 * shape-[1] Tensor in the same ctx and on the same device as the params. The
 * function validates and builds the complete batch before mutating target
 * tensors into assignment-effect roots, then writes those tensors into
 * out_tensors in tinygrad schedule order (optimizer state, parameters) so
 * callers can realize the whole optimizer step as one batch. If out_tensors is
 * NULL or out_cap is too small, returns the number of output tensors required
 * without mutating anything. */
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
);

/* Fused steps take one flat m and/or v tensor of combined parameter length.
 * Parameter targets remain separate. The original entry point is unfused. */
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
);

#ifdef __cplusplus
}
#endif

#endif /* POLY_OPTIM_H */
