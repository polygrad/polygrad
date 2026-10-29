#include "polygrad.h"
#include "frontend.h"
#define OP(fn, x) fn(ctx, x)
static PolyTensor *helper(PolyCtx *ctx, PolyTensor *x) {
  return OP(poly_tensor_exp, x);
}
/* Uncalled definitions must not enlarge the required extension imports. */
static PolyTensor *unused(PolyCtx *ctx, PolyTensor *x) {
  return poly_tensor_log(ctx, x);
}
int macro_build(PolyCtx *ctx, PolyTensor **inputs, PolyTensor **outputs) {
  if (poly_tensor_static_dim(ctx, inputs[0], 1) >= 0)
    return poly_tensor_qr_ex(ctx, inputs[0], POLY_QR_R_ONLY, NULL, outputs) == 0;
  outputs[0] = helper(ctx, inputs[0]);
  return outputs[0] != 0;
}
