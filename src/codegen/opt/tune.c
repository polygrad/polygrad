/* A bounded alternative to searching one action at a time. */
#include "codegen/opt/tune.h"
#include "runtime/target.h"
#include "schedule/reduction.h"
#include "uop/ops.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static PolyIntSetting tune;

int poly_get_tune(void) {
  int value;
  if (poly_int_setting_peek(&tune, &value)) return value;
  const char *mode = getenv("POLY_TUNE");
  if (mode && !strcmp(mode, "static"))
    value = POLY_TUNE_STATIC;
  else if (!mode || !strcmp(mode, "heuristic"))
    value = POLY_TUNE_HEURISTIC;
  else
    value = poly_getenv_int("POLY_TUNE", POLY_TUNE_HEURISTIC);
  if (value < POLY_TUNE_STATIC) {
    fprintf(stderr, "polygrad: invalid POLY_TUNE budget, using heuristic\n");
    value = POLY_TUNE_HEURISTIC;
  }
  /* Recheck for concurrent setters under the lock before caching. */
  return poly_int_setting_get(&tune, NULL, value > POLY_TUNE_MAX ? POLY_TUNE_MAX : value, true);
}

int poly_set_tune(int value) {
  if (value < POLY_TUNE_STATIC) return -1;
  poly_int_setting_set(&tune, value > POLY_TUNE_MAX ? POLY_TUNE_MAX : value);
  return 0;
}

bool poly_tune_supported(PolyDevice device, bool predict_only) {
  return device == POLY_DEVICE_CPU || device == POLY_DEVICE_CUDA || device == POLY_DEVICE_WEBGPU ||
         (device == POLY_DEVICE_WASM && !predict_only);
}

/* A contiguous axis occurs exactly once as a bare index addend. */
static bool sched_unit_stride(const OptScheduler *s, PolyUOp *buf, PolyUOp *axis) {
  if (buf->n_src < 2) return false;
  PolyUOp *index = poly_uop_get_idx(s->ctx, buf->src[1]);
  int n = 0, count = 0;
  PolyUOp **terms = index ? poly_uop_split(index, POLY_OP_ADD, &n) : NULL;
  if (!terms) return false;
  for (int j = 0; j < n; j++) {
    if (terms[j] == axis)
      count++;
    else if (poly_uop_in_ranges(s->ctx, terms[j], axis)) {
      count = 0;
      break;
    }
  }
  free(terms);
  return count == 1;
}

/* Adjacent lanes must load consecutive elements or share a scalar.
 * Test the bare index before consulting reach, which excludes its root.
 * A third axis needs a broadcast operand to distinguish these rows from
 * projections with two independent inputs along the reduction. */
static bool sched_dense_lanes(const OptScheduler *s, PolyUOp *out, PolyDevice device) {
  int last = s->n_rngs - 1;
  bool dense = false, broadcast = false;
  for (int i = 0; i < s->n_bufs; i++) {
    if (s->bufs[i] == out) continue;
    if (sched_unit_stride(s, s->bufs[i], s->rngs[last]))
      dense = true;
    else if (device == POLY_DEVICE_CUDA && !sched_buf_reaches(s, i, last))
      broadcast = true;
    else
      return false;
  }
  return dense && (s->n_rngs < 3 || broadcast);
}

static bool sched_vector_loop(const OptScheduler *s, PolyUOp *store) {
  int last = s->n_rngs - 1;
  if (last < 0 || last > 1 || s->shape[last] < 256) return false;
  if (s->has_reduce) {
    if (!poly_getenv_flag("POLY_CPU_ORDERED_REDUCTIONS")) return false;
  } else if (last != 1 || !poly_dtype_eq(store->src[1]->dtype, POLY_FLOAT32))
    return false;
  PolyUOp *axis = s->rngs[last];
  for (int i = 0; i < s->n_bufs; i++) {
    if (s->has_reduce && s->bufs[i] == store->src[0]) continue;
    if (!sched_unit_stride(s, s->bufs[i], axis)) return false;
  }
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(s->ctx, store->src[1], &n);
  if (!topo) return false;
  bool transform = false;
  for (int i = 0; i < n && !transform; i++)
    if (topo[i]->op == POLY_OP_EXP2 || topo[i]->op == POLY_OP_LOG2 || topo[i]->op == POLY_OP_POW)
      transform = poly_uop_in_ranges(s->ctx, topo[i], axis);
  poly_uop_toposort_free(topo);
  return transform;
}

PolyTunePattern poly_tune_pattern(const OptScheduler *s, PolyDevice device) {
  if (!s->has_reach || s->n_rngs < 1 || s->n_rngs > 3 || s->ast->n_src != 1 ||
      (device == POLY_DEVICE_CPU && !poly_cpu_clang_loops()))
    return POLY_TUNE_GENERIC;
  PolyUOp *store = s->ast->src[0];
  while (store->op == POLY_OP_END && store->n_src)
    store = store->src[0];
  if (store->op != POLY_OP_STORE || store->n_src != 2) return POLY_TUNE_GENERIC;
  if (!s->has_reduce) {
    if (device == POLY_DEVICE_CPU && sched_vector_loop(s, store)) return POLY_TUNE_VECTOR_LOOP;
    if (device != POLY_DEVICE_CUDA || s->n_rngs > 2 || s->n_bufs < 2 ||
        (!poly_dtype_eq(store->src[1]->dtype, POLY_FLOAT32) &&
         !poly_dtype_eq(store->src[1]->dtype, POLY_FLOAT64)))
      return POLY_TUNE_GENERIC;
    return sched_unit_stride(s, store->src[0], s->rngs[s->n_rngs - 1]) &&
                   sched_dense_lanes(s, store->src[0], device)
               ? POLY_TUNE_MAP
               : POLY_TUNE_GENERIC;
  }
  PolyUOp *sum = store->src[1];
  /* Simplification can pull a scalar factor out of the reduction, e.g.
   * log(x).sum() becomes sum(log2(x)) * ln(2). Its loop is unchanged. */
  if (s->n_rngs <= 2 && sum->op == POLY_OP_MUL && sum->n_src == 2) {
    if (sum->src[0]->op == POLY_OP_CONST)
      sum = sum->src[1];
    else if (sum->src[1]->op == POLY_OP_CONST)
      sum = sum->src[0];
  }
  /* A bias, scale or ReLU still leaves the dot product as the hot loop.
   * Don't replicate a second reduction or a transcendental over the tile. */
  if (s->n_rngs == 3 && device == POLY_DEVICE_CPU) {
    while (sum->n_src == 2 && (sum->op == POLY_OP_ADD || sum->op == POLY_OP_SUB ||
                               sum->op == POLY_OP_MUL || sum->op == POLY_OP_MAX)) {
      if (sum->src[0]->op == POLY_OP_CONST || sum->src[0]->op == POLY_OP_INDEX)
        sum = sum->src[1];
      else if (sum->src[1]->op == POLY_OP_CONST || sum->src[1]->op == POLY_OP_INDEX)
        sum = sum->src[0];
      else
        return POLY_TUNE_GENERIC;
    }
  }
  if (sum->op != POLY_OP_REDUCE || sum->arg.kind != POLY_ARG_REDUCE ||
      sum->arg.reduce.op != POLY_OP_ADD || sum->n_src != 2 || sum->src[1] != s->rngs[s->n_rngs - 1])
    return POLY_TUNE_GENERIC;
  bool fp64 = poly_dtype_eq(sum->dtype, POLY_FLOAT64);
  if (!fp64 && !poly_dtype_eq(sum->dtype, POLY_FLOAT32)) return POLY_TUNE_GENERIC;
  if (s->n_rngs < 3 || device == POLY_DEVICE_CUDA) {
    if (device == POLY_DEVICE_CPU)
      return sched_vector_loop(s, store) ? POLY_TUNE_VECTOR_LOOP : POLY_TUNE_SUM;
    if (sched_dense_lanes(s, store->src[0], device))
      return fp64 ? POLY_TUNE_SUM_F64 : POLY_TUNE_SUM;
    if (s->n_rngs < 3) return POLY_TUNE_GENERIC;
  }
  /* A tile that reuses both operands requires complementary projections.
   * Two output axes and a reduction also match unrelated row sums. */
  PolyUOp *mul = sum->src[0];
  if (mul->op != POLY_OP_MUL || mul->n_src != 2 || mul->src[0]->op != POLY_OP_INDEX ||
      mul->src[1]->op != POLY_OP_INDEX)
    return POLY_TUNE_GENERIC;
  bool projections[8] = {false}, contiguous_tile = false;
  for (int i = 0; i < s->n_bufs; i++) {
    if (s->bufs[i] != store->src[0] && s->bufs[i] != mul->src[0] && s->bufs[i] != mul->src[1]) {
      if (sum == store->src[1] || sched_buf_reaches(s, i, 2)) return POLY_TUNE_GENERIC;
      continue;
    }
    unsigned mask = 0;
    for (int j = 0; j < 3; j++)
      if (sched_buf_reaches(s, i, j)) mask |= 1u << j;
    projections[mask] = true;
    /* When both operands are dense only along K, the dot-product loop
     * has contiguous loads but spreading the work across outputs does not. */
    if (device == POLY_DEVICE_CPU && (mask == 5 || mask == 6) &&
        sched_unit_stride(s, s->bufs[i], s->rngs[mask == 5 ? 0 : 1]))
      contiguous_tile = true;
    /* Adjacent columns in the FP64 tile should share cache lines. A
     * transposed input can otherwise stride by a whole page per lane. */
    if (fp64 && (mask & 2) && !sched_unit_stride(s, s->bufs[i], s->rngs[1]))
      return POLY_TUNE_GENERIC;
  }
  /* The output uses i,j, and the two inputs use i,k and j,k. */
  if (!projections[3] || !projections[5] || !projections[6]) return POLY_TUNE_GENERIC;
  if (device == POLY_DEVICE_CPU && !contiguous_tile) return POLY_TUNE_GENERIC;
  return fp64 ? POLY_TUNE_MATMUL_F64 : POLY_TUNE_MATMUL;
}

static PolyOpt action(PolyOptOps op, int axis, int size) {
  return (PolyOpt
  ){.op = op, .axis = axis, .has_axis = true, .arg_kind = POLY_OPT_ARG_INT, .arg = size};
}

static PolyOpt tile(PolyOptOps op, int axis, int64_t extent, int limit) {
  int size = limit;
  while (size > 1 && extent % size)
    size /= 2;
  return action(op, axis, size);
}

/* Divisibility can collapse different trial sizes to the same sequence. */
static void propose(PolyTuneChoice *choices, int *n, PolyOpt a, PolyOpt b, PolyOpt c) {
  PolyTuneChoice next = {0};
  if (a.arg > 1) next.opts[next.count++] = a;
  if (b.arg > 1) next.opts[next.count++] = b;
  if (c.arg > 1) next.opts[next.count++] = c;
  if (!next.count || *n >= POLY_TUNE_MAX) return;
  for (int i = 0; i < *n; i++) {
    PolyTuneChoice *old = &choices[i];
    if (old->count != next.count) continue;
    int j = 0;
    for (; j < next.count; j++)
      if (old->opts[j].op != next.opts[j].op || old->opts[j].axis != next.opts[j].axis ||
          old->opts[j].arg != next.opts[j].arg)
        break;
    if (j == next.count) return;
  }
  choices[(*n)++] = next;
}

int poly_tune_choices(
    PolyDevice device,
    const int64_t *sizes,
    const PolyAxisType *types,
    int n,
    PolyTunePattern pattern,
    bool predict_only,
    PolyTuneChoice choices[POLY_TUNE_MAX]
) {
  bool host = device == POLY_DEVICE_CPU || device == POLY_DEVICE_WASM;
  if (!poly_tune_supported(device, predict_only)) return 0;
  int outer = -1, inner = -1, reduce = -1;
  double outputs = 1, work = 1;
  for (int i = 0; i < n; i++) {
    if (sizes[i] <= 0) return 0;
    work *= sizes[i];
    if (types[i] == POLY_AXIS_REDUCE) {
      if (reduce < 0) reduce = i;
    } else if (types[i] == POLY_AXIS_WEAK || types[i] == POLY_AXIS_GLOBAL) {
      outputs *= sizes[i];
      outer = inner;
      inner = i;
    } else
      return 0;
  }
  if (work < 1024) return 0;
  int count = 0;
  int64_t x = inner < 0 ? 1 : sizes[inner], y = outer < 0 ? 1 : sizes[outer];
  int64_t r = reduce < 0 ? 1 : sizes[reduce];
  bool row_sum = (pattern == POLY_TUNE_SUM || pattern == POLY_TUNE_SUM_F64) &&
                 n <= (device == POLY_DEVICE_CUDA ? 3 : 2) && reduce == n - 1;
  bool irregular = r >= 1024 && r % POLY_REDUCE_GROUP_SIZE;
  /* At small sizes query and submission costs dominate browser replay.
   * Timing those dispatches also adds hundreds of milliseconds to capture.
   * Restrict browser choices to large row reductions and contractions. */
  if (device == POLY_DEVICE_WEBGPU) {
    /* A serial or very long row needs more parallelism even when the
     * total number of elements is modest. */
    bool rows = row_sum && (irregular || (r >= 2048 && r % 64 == 0)) &&
                work >= (irregular || r >= 8192 ? 2 : 4) * 1024 * 1024;
    bool matrix = pattern == POLY_TUNE_MATMUL && n == 3 && reduce == 2 && work >= 16 * 1024 * 1024;
    if (!rows && !matrix) return 0;
  }
  PolyOpt none = {0};
  /* The static policy and the first measured alternative share a prediction.
   * Never round a prediction down to a different tile on an uneven extent. */
  if (device == POLY_DEVICE_CPU && pattern == POLY_TUNE_VECTOR_LOOP) {
    /* A scalar loop lets Clang form SIMD groups across iterations. Explicit
     * vector loads in an upcast can prevent that transformation. */
    choices[count++] = (PolyTuneChoice){0};
  } else if ((pattern == POLY_TUNE_MATMUL || pattern == POLY_TUNE_MATMUL_F64) && n == 3 && reduce == 2 && r >= 16 && x >= 16 && y >= 8) {
    /* Skip short dot products that barely amortize initializing and
     * writing the 32 accumulators of a full tile. */
    if (device == POLY_DEVICE_CPU && r >= 32 && x % 8 == 0 && y % 4 == 0) {
      propose(
          choices, &count, tile(POLY_OPT_UPCAST, inner, x, 8), tile(POLY_OPT_UPCAST, outer, y, 4),
          none
      );
      if (count && predict_only) choices[0].lowering = POLY_TUNE_COMPACT_WORKER;
    }
    if (device == POLY_DEVICE_CUDA && pattern == POLY_TUNE_MATMUL_F64 &&
        outputs > poly_group_reduce_max_outputs() && x % 16 == 0 && y % 8 == 0)
      propose(
          choices, &count, tile(POLY_OPT_LOCAL, inner, x, 16), tile(POLY_OPT_LOCAL, outer, y, 8),
          none
      );
  } else if (device == POLY_DEVICE_CUDA && pattern == POLY_TUNE_MAP && n <= 2 && reduce < 0 && x >= 256 && work >= 4096 && x % 32) {
    /* LOCAL requires an exact divisor. An irregular dense map can otherwise
     * launch one thread per block. PADTO masks the tail store and its loads. */
    propose(
        choices, &count, action(POLY_OPT_PADTO, inner, 128), action(POLY_OPT_LOCAL, inner, 128),
        none
    );
  } else if (row_sum && (device == POLY_DEVICE_WEBGPU || (device == POLY_DEVICE_CUDA && (r >= 1024 || (r >= 256 && work >= 1024 * 1024))))) {
    /* Consecutive lanes read consecutive elements. A long FP64 row with
     * abundant independent outputs can use one warp and skip the barrier.
     * With few outputs, use more warps to expose enough parallel work. */
    int lanes = 64;
    if (device == POLY_DEVICE_CUDA) {
      if (outputs <= 64 && r >= 1024 && !(r % 128))
        lanes = 128;
      else if (pattern == POLY_TUNE_SUM_F64 && outputs > 64 && !(r % 32))
        lanes = 32;
    }
    PolyOpt pad = r % lanes ? action(POLY_OPT_PADTO, reduce, lanes) : none;
    propose(choices, &count, pad, action(POLY_OPT_GROUP, 0, lanes), none);
    if (count && device == POLY_DEVICE_CUDA && predict_only)
      choices[0].lowering = POLY_TUNE_WARP_SUM;
  }
  if (predict_only) return count;
  if (host) {
    /* Keep multiple independent outputs in registers along one or two
     * dimensions. Split the inner axis first to preserve outer axis IDs. */
    PolyOpt u4 = tile(POLY_OPT_UPCAST, inner, x, 4);
    PolyOpt u8 = tile(POLY_OPT_UPCAST, inner, x, 8);
    PolyOpt r4 = tile(POLY_OPT_UNROLL, 0, r, 4);
    if (reduce >= 0) {
      propose(choices, &count, tile(POLY_OPT_UPCAST, inner, x, 16), none, none);
      propose(choices, &count, u8, tile(POLY_OPT_UPCAST, outer, y, 4), none);
      propose(choices, &count, u4, tile(POLY_OPT_UPCAST, outer, y, 8), none);
      propose(choices, &count, r4, none, none);
      propose(choices, &count, u4, r4, none);
      propose(choices, &count, tile(POLY_OPT_UNROLL, 0, r, 8), none, none);
    }
    propose(choices, &count, tile(POLY_OPT_UPCAST, inner, x, 2), none, none);
    propose(choices, &count, u8, none, none);
  } else {
    /* Small output grids need parallel work within a reduction. GROUP
     * puts the parallel lanes at the bottom, GROUPTOP at the top. After
     * grouping, UNROLL axis 1 addresses the remaining reduction. */
    PolyOpt local = tile(POLY_OPT_LOCAL, inner, x, 16);
    PolyOpt rows = tile(POLY_OPT_LOCAL, outer, y, 8);
    if (reduce >= 0 && (outer < 0 || outputs <= 256)) {
      PolyOpt g = tile(POLY_OPT_GROUP, 0, r, 32);
      PolyOpt top = tile(POLY_OPT_GROUPTOP, 0, r, r >= 2048 ? 128 : 32);
      propose(choices, &count, g, none, none);
      propose(choices, &count, top, tile(POLY_OPT_UNROLL, 1, r / top.arg, 4), none);
      propose(choices, &count, tile(POLY_OPT_GROUP, 0, r, 8), none, none);
      propose(choices, &count, tile(POLY_OPT_GROUPTOP, 0, r, 64), none, none);
      propose(choices, &count, tile(POLY_OPT_GROUP, 0, r, 256), none, none);
    }
    propose(choices, &count, local, rows, none);
    if (reduce >= 0) {
      propose(choices, &count, local, tile(POLY_OPT_GROUP, 0, r, 8), none);
      propose(choices, &count, local, rows, tile(POLY_OPT_UNROLL, 0, r, 4));
    }
    propose(choices, &count, tile(POLY_OPT_LOCAL, inner, x, 128), none, none);
    propose(choices, &count, tile(POLY_OPT_LOCAL, inner, x, 32), none, none);
    propose(choices, &count, local, none, none);
  }
  return count;
}
