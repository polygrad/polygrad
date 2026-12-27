#ifndef POLY_CODEGEN_DECOMP_DTYPE_H
#define POLY_CODEGEN_DECOMP_DTYPE_H

#include "renderer/renderer.h"
#include "uop/upat.h"

typedef struct {
  PolyDType from;
  PolyDType to;
  bool may_reassociate;
} PolyFloatDecompContext;

typedef struct {
  PolyRendererCaps caps;
  int emulated_mask;
} PolyDTypeDecompsContext;

/* Tinygrad v0.15 codegen/decomp/dtype.py. */
PolyPatternMatcher *poly_pm_float_decomp(void);
PolyPatternMatcher *poly_pm_long_decomp(void);
PolyPatternMatcher *poly_pm_dtype_decomps(void);
PolyUOp *poly_reindex(PolyCtx *ctx, PolyUOp *idx, int off, int mul);

#endif
