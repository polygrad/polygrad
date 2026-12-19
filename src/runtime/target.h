#ifndef POLY_RUNTIME_TARGET_H
#define POLY_RUNTIME_TARGET_H

#include "core.h"

/* Static execution properties. Unknown capacity is SIZE_MAX. A query may
 * probe the driver but must not create an execution context or allocate. */
typedef struct {
  size_t cache_bytes, total_bytes;
  int processors, warp_size, fp32_per_fp64;
} PolyTargetInfo;

PolyTargetInfo poly_target_info(PolyDevice device);
bool poly_cpu_clang_loops(void);
#ifdef POLY_HAS_CUDA
PolyTargetInfo poly_cuda_target_info(void);
#endif

#endif
