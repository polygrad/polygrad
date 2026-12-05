/* Test-only access to KernelInfo: its diagnostic repr omits semantic fields.
 * This scalar fixture rejects nonempty optimization metadata instead of
 * silently dropping fields that the existing graph serializer cannot read. */
#include "uop/ops.h"
#include "engine/schedule.h"

int test_debug_kernel_info(PolyUOp *sink, int64_t fields[7]) {
  if (!sink || sink->arg.kind != POLY_ARG_KERNEL_INFO || !sink->arg.kernel_info) return -1;
  const PolyKernelInfo *info = sink->arg.kernel_info;
  if (info->n_axis_types || info->n_applied_opts || info->n_opts_to_apply) return -1;
  fields[0] = info->dont_use_locals;
  fields[1] = info->has_opts_to_apply;
  fields[2] = info->beam;
  fields[3] = info->estimates != NULL;
  if (info->estimates) {
    uint64_t ops, lds, mem;
    if (poly_estimates_infer(info->estimates, NULL, 0, &ops, &lds, &mem) != 0) return -1;
    if (ops > INT64_MAX || lds > INT64_MAX || mem > INT64_MAX) return -1;
    fields[4] = (int64_t)ops;
    fields[5] = (int64_t)lds;
    fields[6] = (int64_t)mem;
  }
  return 0;
}
