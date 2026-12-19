#ifndef POLY_CODEGEN_OPT_TUNE_H
#define POLY_CODEGEN_OPT_TUNE_H

#include "codegen/opt/scheduler.h"

/* Complete sequences of ordinary Scheduler.apply_opt actions. */
typedef enum {
  POLY_TUNE_GENERIC,
  POLY_TUNE_VECTOR_LOOP,
  POLY_TUNE_MAP,
  POLY_TUNE_SUM,
  POLY_TUNE_SUM_F64,
  POLY_TUNE_MATMUL,
  POLY_TUNE_MATMUL_F64
} PolyTunePattern;

/* Static predictions can specialize the final lowering of a known schedule.
 * Timed alternatives and BEAM cache only ordinary Opt sequences. */
typedef enum {
  POLY_TUNE_DEFAULT_LOWERING,
  POLY_TUNE_COMPACT_WORKER,
  POLY_TUNE_WARP_SUM
} PolyTuneLowering;

typedef struct {
  PolyOpt opts[3];
  int count;
  PolyTuneLowering lowering;
} PolyTuneChoice;

bool poly_tune_supported(PolyDevice device, bool predict_only);
PolyTunePattern poly_tune_pattern(const OptScheduler *s, PolyDevice device);

int poly_tune_choices(
    PolyDevice device,
    const int64_t *sizes,
    const PolyAxisType *types,
    int n,
    PolyTunePattern pattern,
    bool predict_only,
    PolyTuneChoice choices[POLY_TUNE_MAX]
);

#endif
