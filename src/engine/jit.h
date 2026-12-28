/* jit.h -- Tensor JIT capture/replay and engine hooks. */

#ifndef POLYGRAD_ENGINE_JIT_H
#define POLYGRAD_ENGINE_JIT_H

#include "../core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Tinygrad-style raw Tensor JIT capture/replay.
 *
 * This is deliberately a tensor/schedule-layer object, not an Model
 * entrypoint plan. Capture records the LINEAR schedules produced by normal
 * poly_realize_tensors calls. The retained physical LINEAR substitutes only
 * JIT input BUFFERs with shaped PARAMs and replays the same compiled plan with
 * current input identities, matching tinygrad's CapturedJit input_uops
 * substitution boundary. Input
 * compatibility and runtime variable values follow
 * tinygrad/engine/jit.py:_prepare_jit_inputs: the physical base is replaced by
 * NOOP, the remaining view is unbound, and current AFTER/STORE values override the
 * captured schedule defaults. Polygrad's logical provenance root is not part
 * of this execution-layer signature.
 */
PolyJit *poly_jit_new(PolyCtx *ctx);
void poly_jit_free(PolyJit *jit);
int poly_jit_set_prune(PolyJit *jit, bool prune);
/* Frontends additionally require the captured Tensor shape. Raw capture/replay
 * keeps Tinygrad's normalized-view contract, including bare BUFFER resizing. */
int poly_jit_set_strict_shapes(PolyJit *jit, bool strict);
/* Shared warmup/capture input preparation. Replay performs this internally.
 * Status -2 denotes duplicate input storage; -3 denotes a replay signature
 * mismatch. With realize=false this cannot wait or execute: it returns 1 when
 * realization is needed. Other failures return -1. No captured writes run on
 * rejection. This permits JS to preserve capture admission before yielding. */
int poly_jit_prepare_inputs(PolyCtx *ctx, PolyTensor **inputs, int n_inputs, bool realize);
/* Start warmup tracking, or close the synchronous author scope before
 * suspension. poly_jit_end_capture flushes the writes in either mode. */
int poly_jit_set_author(PolyJit *jit, bool active);
/* Record a persistent write during authoring. Returns 1 for persistent
 * owners, 0 for local temporaries, -1 on failure. */
int poly_jit_record_effect(PolyCtx *ctx, PolyTensor *owner, PolyTensor *value);
int poly_jit_begin_capture(PolyJit *jit, PolyTensor **inputs, int n_inputs);
int poly_jit_end_capture(PolyJit *jit, PolyTensor **live_tensors, int n_live_tensors);
void poly_jit_cancel_capture(PolyJit *jit);
/* Resolve an output view of an implicit argument. The handle is borrowed
 * until the next successful invocation or reset. */
PolyTensor *poly_jit_bound_input(PolyJit *jit, PolyTensor *view);
/* Return an owned view relative to the current gradient accumulator. */
PolyTensor *poly_jit_rebind_grad_view(PolyJit *jit, PolyTensor *view);
bool poly_jit_is_captured(PolyJit *jit);
/* Check an old binding on replacement, before changing the Tensor roots. */
bool poly_jit_uses_tensor(PolyJit *jit, PolyTensor *tensor);
int poly_jit_schedule_count(PolyJit *jit);
int poly_jit_run(PolyJit *jit, PolyTensor **inputs, int n_inputs);
int poly_jit_run_with_vars(
    PolyJit *jit,
    PolyTensor **inputs,
    int n_inputs,
    PolyVarBinding *var_bindings,
    int n_var_bindings
);
/* Bound UOp arguments share the normal shape and duplicate-binding checks. */
int poly_jit_run_bound(PolyJit *jit, PolyTensor **inputs, int n_inputs, PolyUOp **bound, int count);

bool poly_jit_is_capturing(PolyJit *jit);
/* Current Tinygrad engine/jit.py:create_graph_call. */
PolyUOp *poly_create_graph_call(PolyCtx *ctx, PolyUOp **calls, int n_calls);
int poly_jit_record_linear(
    PolyJit *jit,
    PolyUOp *linear,
    PolyVarBinding *var_bindings,
    int n_var_bindings
);
/* Pinned CapturedJit.linear analogue for topology tests and graph lowering. */
PolyUOp *poly_jit_captured_linear(PolyJit *jit);
/* C mechanics for Tinygrad engine/jit.py's buffers|all_tensors held set. */
int poly_jit_collect_held_bufs(
    PolyCtx *ctx,
    PolyTensor **live_tensors,
    int n_live_tensors,
    PolyUOp ***held_out,
    int *n_held_out
);
/* Current Tinygrad engine/jit.py:jit_lower. */
PolyUOp *poly_jit_lower(
    PolyCtx *ctx,
    PolyUOp *linear,
    PolyUOp **held_bufs,
    int n_held_bufs,
    PolyUOp **input_uops,
    int n_input_uops
);

#ifdef __cplusplus
}
#endif

#endif /* POLYGRAD_ENGINE_JIT_H */
