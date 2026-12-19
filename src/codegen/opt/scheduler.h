#ifndef POLY_CODEGEN_OPT_SCHEDULER_H
#define POLY_CODEGEN_OPT_SCHEDULER_H

#include "codegen/opt/tc.h"

/* Schedule and immutable loop metadata shared by the kernel optimizers.
 * Matches tinygrad's Scheduler class (postrange.py:17-331). */
typedef struct {
  PolyCtx *ctx;
  PolyUOp *ast; /* current kernel SINK */
  int64_t opt_range_next; /* counter for new axis IDs */

  /* Sorted RANGE list (by axis_to_pos then axis_id) */
  PolyUOp **rngs;
  int n_rngs;

  /* Shape (bound of each range) */
  int64_t *shape;

  /* Axis types */
  PolyAxisType *types;

  /* INDEX ops (tinygrad k.bufs) - reversed toposort order */
  PolyUOp **bufs;
  int n_bufs;

  /* Immutable metadata shared by Scheduler.copy; refresh publishes a new
   * snapshot. This owns C scratch, not UOps or residency. */
  size_t *references;
  size_t reach_words;
  uint64_t *buf_reach;
  bool has_reach;

  /* Has reduce op */
  bool has_reduce;

  /* Failed metadata construction must never expose a partial scheduler view. */
  bool failed;
  const PolyTensorCore *tensor_core;
} OptScheduler;

static inline bool sched_buf_reaches(const OptScheduler *s, int bi, int ri) {
  return s->has_reach &&
         (s->buf_reach[(size_t)bi * s->reach_words + (size_t)ri / 64] & (UINT64_C(1) << (ri % 64)));
}

#endif
