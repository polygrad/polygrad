#include "kernels/kernels.h"
#include "utils.h"
#include "ctx.h"
#include <stdio.h>
#include <string.h>

typedef struct {
  bool failed, debug;
} KernelSelection;

static PolyUOp *select_node(PolyCtx *ctx, PolyUOp *u, KernelSelection *s) {
  if (s->failed) return NULL;
  /* PG-DIV-122. Select at the shared materialization, once for all of
   * its consumers. Lowering inside each dot would allocate one output
   * per use. Do not select arbitrary interior MULs during graph traversal. */
  if (poly_uop_is_contiguous(u)) {
    if (u->n_src != 1 || u->src[0]->op != POLY_OP_MUL) return NULL;
    u = u->src[0];
  }
  if (u->op == POLY_OP_MUL) {
    PolySoftmaxDesc d;
    if (!poly_kernel_match_softmax(ctx, u, &d) || strcmp(d.device, "WASM")) return NULL;
    const char *reason = poly_kernel_wasm_softmax_supported(&d);
    if (s->debug)
      fprintf(
          stderr, "polygrad: kernel WASM elements=%lld width=%lld softmax_simd128: %s\n",
          (long long)d.elements, (long long)d.shape[d.ndim - 1], reason ? reason : "selected"
      );
    if (reason) return NULL;
    PolyUOp *result = poly_kernel_wasm_softmax_lower(ctx, &d);
    if (!result) s->failed = true;
    return result;
  }
  PolySegmentDesc segment;
  if (ctx->kernel_policy == 1 && poly_kernel_match_segment(ctx, u, &segment)) {
    const char *dev = segment.device;
    bool supported = !strcmp(dev, "CPU") || !strncmp(dev, "CPU:", 4) || !strcmp(dev, "X86") ||
                     !strcmp(dev, "INTERP") || !strcmp(dev, "WASM") || !strcmp(dev, "CUDA") ||
                     !strcmp(dev, "WEBGPU");
    if (s->debug)
      fprintf(
          stderr, "polygrad: kernel %s N=%lld S=%lld W=%lld segment_sum: %s\n", dev,
          (long long)segment.rows, (long long)segment.segments, (long long)segment.width,
          supported ? "selected" : "unsupported target"
      );
    if (supported) {
      PolyUOp *result = poly_kernel_segment_lower(ctx, &segment);
      if (!result) s->failed = true;
      return result;
    }
  }
  PolyGemmDesc d;
  if (!poly_kernel_match_gemm(ctx, u, &d)) return NULL;
  if (ctx->kernel_policy != 1 && strcmp(d.device, "WASM")) return NULL;
  int count = 0;
  const PolyKernelImpl *impls = poly_portable_kernel_impls(d.device, &count);
  if (!count) impls = poly_cpu_kernel_impls(&count);
  for (int i = 0; i < count; i++) {
    const PolyKernelImpl *impl = &impls[i];
    const char *reason = impl->supports(ctx, &d);
    if (s->debug)
      fprintf(
          stderr, "polygrad: kernel %s M=%lld N=%lld K=%lld %s: %s\n", d.device, (long long)d.M,
          (long long)d.N, (long long)d.K, impl->name, reason ? reason : "selected"
      );
    if (reason) continue;
    PolyUOp *result = impl->lower(ctx, &d);
    if (!result) s->failed = true;
    return result;
  }
  return NULL;
}

static PolyUOp *select_match(PolyCtx *ctx, PolyUOp *u, const PolyBindings *bindings) {
  (void)bindings;
  return select_node(ctx, u, poly_graph_rewrite_userctx());
}

PolyUOp *poly_kernel_select_node(PolyCtx *ctx, PolyUOp *u) {
  ctx->kernel_policy_locked = true;
  if (ctx->kernel_policy == 0) return u;
  KernelSelection s = {.debug = poly_getenv_int("POLY_DEBUG_KERNELS", 0) != 0};
  PolyUOp *result = select_node(ctx, u, &s);
  return s.failed ? NULL : result ? result : u;
}

PolyUOp *poly_kernel_select(PolyCtx *ctx, PolyUOp *sink) {
  ctx->kernel_policy_locked = true;
  if (ctx->kernel_policy == 0) return sink;
  KernelSelection s = {.debug = poly_getenv_int("POLY_DEBUG_KERNELS", 0) != 0};
  static _Thread_local PolyPatternMatcher *pm;
  if (!pm) {
    PolyRule rules[] = {
        {poly_upat_op(POLY_OP_REDUCE, NULL, 0, "x"), select_match},
        {poly_upat_op(POLY_OP_STAGE, NULL, 0, "x"), select_match},
        {poly_upat_op(POLY_OP_CONTIGUOUS, NULL, 0, "x"), select_match}};
    pm = poly_pm_thread_cache(poly_pm_new(rules, sizeof(rules) / sizeof(*rules)));
  }
  /* Authored/precompiled CALL bodies are opaque. Ordinary FUNCTION bodies
   * are selected after argument substitution by the existing resolver. */
  PolyUOp *result = poly_graph_rewrite_ctx_ex2(ctx, sink, pm, &s, false, false);
  return s.failed ? NULL : result;
}
