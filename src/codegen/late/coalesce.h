#ifndef POLY_CODEGEN_LATE_COALESCE_H
#define POLY_CODEGEN_LATE_COALESCE_H

#include "uop/upat.h"
#include "renderer/renderer.h"

/* Tinygrad v0.15 codegen/late/coalesce.py. */
PolyPatternMatcher *poly_indexing_simplify(void);
PolyPatternMatcher *poly_pm_simplify_add_image(void);
PolyUOp *poly_memory_coalescing(PolyCtx *ctx, PolyUOp *sink, PolyRendererCaps caps);

/* coalesce.image_valid_dims is shared with the early image heuristic.
 * The caller frees the returned candidate dimensions. */
typedef struct {
  int64_t height;
  int64_t width;
} PolyImageDim;
PolyImageDim *poly_image_valid_dims(PolyDType base, int64_t size, const char *arch, int *count);

PolyUOp *poly_add_images(PolyCtx *ctx, PolyUOp *sink, PolyRendererCaps caps);

#endif
