/* nn.h — Reusable layer programs with caller-owned parameters.
 * Model parameter construction belongs to models/layers.h. */

#ifndef POLY_NN_H
#define POLY_NN_H

#include "polygrad.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Linear: x @ w.T + b */

PolyUOp *poly_uop_linear_apply(PolyCtx *ctx, PolyUOp *x, PolyUOp *w, PolyUOp *b);
PolyTensor *poly_tensor_linear_apply(PolyCtx *ctx, PolyTensor *x, PolyTensor *w, PolyTensor *b);

/* LayerNorm: (x - mean) / sqrt(var + eps), optionally * w + b */

PolyUOp *poly_uop_layernorm_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    int axis,
    double eps
);
PolyTensor *poly_tensor_layernorm_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    int axis,
    double eps
);
PolyUOp *poly_uop_layernorm_axes_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    const int64_t *axes,
    int n_axes,
    double eps
);
PolyTensor *poly_tensor_layernorm_axes_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    const int64_t *axes,
    int n_axes,
    double eps
);
PolyUOp *poly_uop_groupnorm_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    int groups,
    double eps
);
PolyTensor *poly_tensor_groupnorm_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    int groups,
    double eps
);
/* nn.BatchNorm owns no hidden state: running buffers are supplied by the
 * frontend or Model builder. NULL mean/variance select untracked statistics. */
int poly_tensor_batchnorm_stats(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *running_mean,
    PolyTensor *running_var,
    bool training,
    PolyTensor **mean,
    PolyTensor **var
);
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
);

/* Pure training forward for FP32 [batch, features]. Both outputs are owned.
 * stats contains detached [mean, sample variance] rows; preparing never writes state. */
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
);

/* Apply accepted moments to the three caller-owned state tensors with Tensor.assign. */
int poly_tensor_batchrenorm_commit(
    PolyCtx *ctx,
    PolyTensor *mean,
    PolyTensor *var,
    PolyTensor *steps,
    PolyTensor *stats,
    double momentum
);

/* RMSNorm: x * rsqrt(mean(x^2) + eps) * w */

PolyUOp *poly_uop_rmsnorm_apply(PolyCtx *ctx, PolyUOp *x, PolyUOp *w, double eps);
PolyTensor *poly_tensor_rmsnorm_apply(PolyCtx *ctx, PolyTensor *x, PolyTensor *w, double eps);
PolyUOp *poly_uop_instancenorm_apply(
    PolyCtx *ctx,
    PolyUOp *x,
    PolyUOp *w,
    PolyUOp *b,
    int num_features,
    double eps
);
PolyTensor *poly_tensor_instancenorm_apply(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *w,
    PolyTensor *b,
    int num_features,
    double eps
);

/* Embedding: gather(table, tokens) */

PolyUOp *poly_uop_embedding_apply(PolyCtx *ctx, PolyUOp *tokens, PolyUOp *table);
PolyTensor *poly_tensor_embedding_apply(PolyCtx *ctx, PolyTensor *tokens, PolyTensor *table);

/* Transformer building blocks */

/* Causal gated delta rule (Qwen3.5/DeltaNet), with explicit non-mutated state.
 * q,k: [B,T,H,K], v: [B,T,H,V], log_decay,beta: [B,T,H], state: [B,H,K,V].
 * Concrete positive shapes, floating inputs; log_decay <= 0, beta in [0,1].
 * A NULL state starts at zero. chunk_size is a power of two in [1,64].
 * normalize_qk uses rsqrt(sum(x*x)+1e-6), not Tensor.normalize's clamp.
 * Accumulation/state are F32; output uses q's dtype. Both outputs are owned.
 * This layer stays causal independently of a model's full-attention mask. */
int poly_tensor_gated_delta_rule(
    PolyCtx *ctx,
    PolyTensor *q,
    PolyTensor *k,
    PolyTensor *v,
    PolyTensor *log_decay,
    PolyTensor *beta,
    PolyTensor *state,
    int chunk_size,
    bool normalize_qk,
    PolyTensor **output,
    PolyTensor **final_state
);

/* nn.LSTMCell: explicit caller-owned weights/state; both state inputs may be
 * NULL for a zero initial state. Successful outputs are caller-owned handles. */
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
);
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
);

/* Causal attention mask: (T, T), 0 where allowed, -1e9 where masked. */
PolyUOp *poly_uop_causal_mask(PolyCtx *ctx, int64_t T);
PolyTensor *poly_tensor_causal_mask(PolyCtx *ctx, int64_t T);

/* Offset causal additive mask, shape [1, 1, n, p+n]: 0 where j <= p+i. */
PolyUOp *poly_uop_causal_mask_offset(PolyCtx *ctx, PolyUOp *n, PolyUOp *p);
PolyTensor *poly_tensor_causal_mask_offset(PolyCtx *ctx, PolyUOp *n, PolyUOp *p);

/* Append rotated K/V and attend to the active prefix. Cache is fixed storage
 * [2,B,Hkv,C,D], Q/K/V are [B,H,T,D]; T and position may be bounded variables.
 * With independent bounds the caller must validate position + T <= C before
 * execution; checked Model decoder entrypoints perform this admission.
 * Builds STORE/AFTER, not a cache executor. Does not retarget caller handles. */
PolyTensor *poly_tensor_cached_sdpa(
    PolyCtx *ctx,
    PolyTensor *q,
    PolyTensor *k,
    PolyTensor *v,
    PolyTensor *cache,
    PolyUOp *position
);

/* Multi-Head Attention */

/* RandMixin.dropout. Returns an owned reference, including identity results. */
PolyTensor *poly_tensor_dropout(PolyCtx *ctx, PolyTensor *x, double p, int training);

/* Last-axis Gumbel-max sampling of finite logits, with shared captured RNG.
 * top_k=0 admits every logit; otherwise include all ties at the kth value.
 * Temperature is scalar and clamped to 1e-12, as in transformer sampling.
 * Returns owned int32 indices; concrete nonempty shapes are required. */
PolyTensor *poly_tensor_sample_logits(
    PolyCtx *ctx,
    PolyTensor *logits,
    PolyTensor *temperature,
    int top_k,
    int keepdim
);
/* Inference SDPA; Tensor SDPA additionally owns training dropout/RNG. */
PolyUOp *poly_uop_sdpa(
    PolyCtx *ctx,
    PolyUOp *q,
    PolyUOp *k,
    PolyUOp *v,
    PolyUOp *mask,
    int is_causal,
    int enable_gqa
);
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
);

#ifdef __cplusplus
}
#endif

#endif /* POLY_NN_H */
