/*
 * rangeify.h -- Tinygrad-aligned kernel graph construction.
 *
 * Mirrors tinygrad schedule/rangeify.py.
 */

#ifndef POLY_SCHEDULE_RANGEIFY_H
#define POLY_SCHEDULE_RANGEIFY_H

#include "uop/upat.h"
#include "polygrad.h"
#include "schedule/indexing.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Internal stage helpers kept visible for parity probes and focused tests. */
/* Library-wide MAX_KERNEL_BUFFERS; zero selects the device limit. */
int poly_get_max_kernel_buffers(void);
int poly_set_max_kernel_buffers(int value);
PolyPatternMatcher *poly_pm_mops(void);
/* Shared byte-lane expansion for scheduled tensors and custom-kernel values. */
PolyUOp *poly_expand_bitcast(PolyCtx *ctx, PolyUOp *bc);
/* Read-only bounded proof for the optional split bypass. */
bool poly_gather_collapse_proven(PolyCtx *owner, PolyUOp *reduce, size_t nodes, size_t steps);
PolyUOp *poly_apply_earliest_rewrites(PolyCtx *ctx, PolyUOp *sink);
PolyPatternMatcher *poly_pm_const_buffer_folding(void);
PolyPatternMatcher *poly_pm_remove_bufferize(void);
PolyPatternMatcher *poly_pm_add_buffers(void);
bool poly_find_bufs(PolyCtx *ctx, PolyUOp *store);

/* Tinygrad schedule/rangeify.py analogue: build the kernel graph for a sink. */
PolyUOp *poly_get_kernel_graph(PolyCtx *ctx, PolyUOp *sink);

#ifdef POLY_TESTING
PolyUOp *poly_test_rangeify_cleanup(PolyCtx *ctx, PolyUOp *root, int ranges);
/* Apply the production kernel-body rewrite without scheduling/execution. */
PolyUOp *poly_test_kernel_split(PolyCtx *ctx, PolyUOp *root);
PolyUOp *poly_test_kernel_split_fail_after(PolyCtx *ctx, PolyUOp *root, int count);
/* Complete extraction, including final CALL publication and failure status. */
PolyUOp *poly_test_split_kernels(PolyCtx *ctx, PolyUOp *root, int fail_after);
#endif

#ifdef __cplusplus
}
#endif

#endif /* POLY_SCHEDULE_RANGEIFY_H */
