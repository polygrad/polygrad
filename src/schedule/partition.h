#ifndef POLY_SCHEDULE_PARTITION_H
#define POLY_SCHEDULE_PARTITION_H

#include "runtime/target.h"
#include "schedule/indexing.h"

typedef struct {
  size_t remaining;
  PolyTargetInfo cpu, cuda, wasm;
} PolyPartitionState;

PolyPartitionState poly_partition_state(PolyCtx *ctx);

PolyUOp *poly_run_rangeify_partitioned(
    PolyCtx *ctx,
    PolyUOp *sink,
    bool debug,
    int *range_count,
    PolyPartitionState *partition
);

typedef struct {
  int64_t parts, padding;
} PolyReductionSplit;

/* Choose partial sums for an additional two-pass reduction. Existing split
 * decisions and explicit threshold overrides take precedence. */
PolyReductionSplit poly_partition_reduce(
    PolyCtx *ctx,
    PolyUOp *reduce,
    int64_t extent,
    int64_t outputs,
    int64_t max_parts,
    PolyPartitionState *state
);

bool poly_partition_map(
    PolyIndexingCtx *ictx,
    PolyUOp *value,
    int rank,
    PolyUOp *(*axes)[POLY_MAX_DIMS],
    const int *lengths,
    int consumers,
    PolyPartitionState *state
);

typedef struct {
  bool stage;
  /* Zero keeps the logical length. An aligned last axis belongs only to
   * the new temporary. Its producer must guard the extra coordinates. */
  int64_t trailing_extent;
} PolyStageCut;

/* A successful decision charges the temporary against this rangeify pass.
 * The caller uses the ordinary full-axis STAGE and its memory planner. */
PolyStageCut poly_partition_reuse(
    PolyIndexingCtx *ictx,
    PolyUOp *value,
    PolyUOp *const *axes,
    int rank,
    PolyUOp *const *ended,
    int n_ended,
    PolyPartitionState *state
);

#endif
