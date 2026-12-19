#ifndef POLY_SCHEDULE_REDUCTION_H
#define POLY_SCHEDULE_REDUCTION_H

#include "utils.h"

/* A split's partial sums must still fit the heuristic's GROUPTOP schedule. */
enum { POLY_REDUCE_GROUP_SIZE = 16 };

static inline int poly_group_reduce_max_outputs(void) {
  return poly_getenv_flag("NOLOCALS") ? 240 : 2048;
}

#endif
