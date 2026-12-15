#ifndef POLY_RENDERER_CSTYLE_H
#define POLY_RENDERER_CSTYLE_H

#include "polygrad.h"
#include "renderer/renderer.h"
#include "uop/upat.h"

/* Current Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py:ClangRenderer. */
PolyRendererCaps poly_c_renderer_caps(void);
PolyPatternMatcher *poly_clang_renderer_extra_matcher(void);
PolyPatternMatcher *poly_cuda_renderer_extra_matcher(void);
PolyPatternMatcher *poly_hip_renderer_extra_matcher(void);
PolyPatternMatcher *poly_pm_manual_bf16_cast(void);
PolyPatternMatcher *poly_pm_narrow_uint(void);
bool poly_wmma_name(const PolyUOp *uop, char *out, size_t out_size);
bool poly_render_param_name(PolyCtx *ctx, PolyUOp *uop, char *out, size_t out_size);
/* Owned replacement if the outer pair can be omitted, NULL to keep the operand. */
char *poly_render_flatten_operand(const PolyUOp *alu, int index, const char *expr);
/* Keep deeply nested floating arithmetic within the native parser budget. */
bool poly_render_alu_needs_temp(const PolyUOp *alu, const char *expr);
/* Direct source-use counts; caller owns the returned array. */
int *poly_render_child_counts(PolyUOp **uops, int n);
/* Positional CUSTOM formatting; caller owns the returned expression. */
char *poly_render_custom(const PolyUOp *uop, const char *const *sources);
#ifdef POLY_HAS_CUDA
/* Direct global vectors require the returned byte alignment at every binding.
 * Pass NULL for a standalone kernel accepting arbitrary scalar-aligned views. */
char *poly_render_cuda_for_runner(
    PolyCtx *ctx,
    PolyUOp **uops,
    int n,
    const char *name,
    int bounds,
    int *alignment
);
#endif
char *poly_render_c(PolyCtx *ctx, PolyUOp **uops, int n, const char *fn_name);

#endif
