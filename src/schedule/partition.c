/* Cost of keeping a broadcast producer across repeated uses. */
#include "schedule/partition.h"
#include "compiler_query.h"
#include "schedule/reduction.h"
#include "ctx.h"
#include "device.h"
#include "uop/ops.h"
#include "utils.h"
#include <stdio.h>

enum { MAX_COST_NODES = 512 };

typedef struct {
  int visits, inputs, exp_log, powers, sine, alu;
  bool allow_predicates, masked;
} ProducerCost;

PolyPartitionState poly_partition_state(PolyCtx *ctx) {
  /* Partial-axis scheduling and private compiler proofs keep their existing
   * realization rules. Both passes charge the same per-graph budget. */
  if (!ctx || poly_active_compiler_query) return (PolyPartitionState){0};
  /* Lower-level callers may enter the range pass without kernel_select. */
  ctx->kernel_policy_locked = true;
  if (!ctx->cost_partition || poly_getenv_int("PCONTIG", 0)) return (PolyPartitionState){0};
  return (PolyPartitionState){.remaining = ctx->partition_max_bytes};
}

/* Count a shared expression once. Existing materializations and reductions
 * have independent schedules. Never charge their internal work to this cut. */
static int producer_cost(PolyUOp *u, void *data) {
  ProducerCost *c = data;
  if (++c->visits > MAX_COST_NODES || u->tag || u->tag_arg.kind != POLY_ARG_NONE) return -1;
  /* Grouped sums can compare labels or cast a group index to a threshold.
   * Walk those pure expressions too, without admitting integer division,
   * indirect memory operations or effects into the cost model. */
  if (c->allow_predicates && u->op == POLY_OP_WHERE) c->masked = true;
  if (c->masked && (u->op == POLY_OP_CAST ||
                    (poly_dtype_is_int(u->dtype) &&
                     (u->op == POLY_OP_ADD || u->op == POLY_OP_SUB || u->op == POLY_OP_MUL))))
    return 0;
  switch (u->op) {
  case POLY_OP_PARAM:
  case POLY_OP_BUFFER:
    c->inputs++;
    return u->n_src;
  case POLY_OP_CONST:
  case POLY_OP_REDUCE:
  case POLY_OP_STAGE:
  case POLY_OP_CONTIGUOUS:
    return u->n_src;
  case POLY_OP_RESHAPE:
  case POLY_OP_PERMUTE:
  case POLY_OP_EXPAND:
  case POLY_OP_STACK:
    return 0;
  case POLY_OP_EXP2:
  case POLY_OP_LOG2:
    c->exp_log++;
    return 0;
  case POLY_OP_SIN:
    c->sine++;
    return 0;
  case POLY_OP_POW:
    c->powers++;
    return 0;
  /* Sign tests in floating-point functions can use integer bit operations. */
  case POLY_OP_BITCAST:
  case POLY_OP_AND:
  case POLY_OP_OR:
  case POLY_OP_XOR:
    break;
  default:
    if (!poly_opset_has(POLY_GROUP_ALU, u->op) ||
        !(poly_dtype_is_float(u->dtype) || poly_dtype_eq(u->dtype, POLY_BOOL)))
      return -1;
  }
  c->alu++;
  return 0;
}

typedef struct {
  ProducerCost cost;
  PolyMap *consumers;
  PolyCtx *ctx;
  int64_t elements;
  int64_t external;
} MapCost;

/* Walk each node once. Count all uses of internal arithmetic results, then
 * subtract the edges inside this expression. The consumer map treats p*p
 * as one use of p. Local sharing (e.g. tanh) cancels, but in sum(p), sum(p*p)
 * the extra use prevents charging p to p*p before p itself is considered. */
static int map_cost(PolyUOp *u, void *data) {
  MapCost *map = data;
  int step = producer_cost(u, &map->cost);
  if (step < 0 || step == u->n_src || u->op == POLY_OP_STACK) return step;
  /* Do not store a broadcast product when the expensive part can be
   * materialized before it expands, e.g. exp(x[i]) * weights[i, j]. */
  if ((u->op == POLY_OP_EXP2 || u->op == POLY_OP_LOG2 || u->op == POLY_OP_POW) &&
      poly_uop_max_numel(map->ctx, u) != map->elements)
    return -1;
  if (map->cost.visits > 1 && poly_opset_has(POLY_GROUP_ALU, u->op)) {
    PolyConsumerList *uses = poly_consumer_map_get(map->consumers, u);
    if (!uses) return -1;
    map->external += uses->count;
  }
  int n = poly_opset_has(POLY_GROUP_MOVEMENT, u->op) ? 1 : u->n_src;
  for (int i = 0; i < n; i++) {
    if (!poly_opset_has(POLY_GROUP_ALU, u->src[i]->op)) continue;
    bool seen = false;
    for (int j = 0; j < i; j++)
      seen |= u->src[j] == u->src[i];
    if (!seen) map->external--;
  }
  return step;
}

static int64_t fixed_range(PolyUOp *r) {
  int64_t size;
  if (!r || r->op != POLY_OP_RANGE || r->n_src != 1 || poly_uop_const_i64(r->src[0], &size))
    return 0;
  return size;
}

/* A right PAD may leave the subtraction of the zero left pad in the index.
 * The predicate must accept exactly the prefix at the original coordinates. */
static PolyUOp *padded_prefix(PolyCtx *ctx, PolyUOp *a, int64_t dim) {
  PolyUOp *idx = poly_uop_get_idx(ctx, a), *guard = a->src[0];
  int64_t bound;
  if (!idx || idx == a || guard->op != POLY_OP_CMPLT || guard->n_src != 2 ||
      poly_uop_const_i64(guard->src[1], &bound) || bound != dim)
    return NULL;
  PolyUOp *coord = guard->src[0];
  if (idx == coord) return coord;
  if (idx->op != POLY_OP_ADD || idx->n_src != 2 || idx->src[0] != coord) return NULL;
  int64_t lo, hi;
  poly_uop_minmax(ctx, idx->src[1], &lo, &hi);
  return lo == 0 && hi == 0 ? coord : NULL;
}

/* split_reduceop can turn i into block * width + lane. Require an exact
 * partition of [0, dim) before counting it as one dense producer axis. */
static int dense_axis(PolyCtx *ctx, PolyUOp *a, int64_t dim, PolyUOp **ranges) {
  if (fixed_range(a) == dim) {
    ranges[0] = a;
    return 1;
  }
  bool padded = a->op == POLY_OP_WHERE && a->n_src == 3;
  if (padded) a = padded_prefix(ctx, a, dim);
  if (!a || a->op != POLY_OP_ADD || a->n_src != 2) return 0;
  PolyUOp *mul = a->src[0], *lane = a->src[1];
  if (mul->op != POLY_OP_MUL || mul->n_src != 2) return 0;
  int64_t width = fixed_range(lane), stride;
  int64_t blocks = fixed_range(mul->src[0]);
  if (width <= 1 || poly_uop_const_i64(mul->src[1], &stride) || width != stride || blocks <= 0 ||
      blocks > INT64_MAX / width)
    return 0;
  int64_t tail = blocks * width - dim;
  if (padded) {
    if (width % POLY_REDUCE_GROUP_SIZE || tail <= 0 || tail >= blocks * POLY_REDUCE_GROUP_SIZE)
      return 0;
  } else if (tail)
    return 0;
  ranges[0] = mul->src[0];
  ranges[1] = lane;
  return 2;
}

static PolyTargetInfo *partition_target(PolyPartitionState *state, PolyDevice device) {
  PolyTargetInfo *target = device == POLY_DEVICE_CPU    ? &state->cpu
                           : device == POLY_DEVICE_WASM ? &state->wasm
                                                        : &state->cuda;
  bool sample = target->processors == 0;
  if (sample) *target = poly_target_info(device);
  /* The memory planner may overlap lifetimes or round allocations up. Charge
   * every cut against fixed capacities. Live allocation pressure must not
   * change reduction order or invalidate cached schedules. */
  size_t limit = target->cache_bytes && target->cache_bytes <= SIZE_MAX / 4
                     ? 4 * target->cache_bytes
                     : 8 * 1024 * 1024;
  if (target->total_bytes / 32 < limit) limit = target->total_bytes / 32;
  if (state->remaining > limit) state->remaining = limit;
  if (sample && poly_debug_at_least(3))
    fprintf(
        stderr,
        "polygrad: partition target %s processors=%d warp=%d fp32/fp64=%d cache=%zu "
        "capacity=%zu budget=%zu\n",
        poly_device_name(device), target->processors, target->warp_size, target->fp32_per_fp64,
        target->cache_bytes, target->total_bytes, state->remaining
    );
  return target;
}

PolyReductionSplit poly_partition_reduce(
    PolyCtx *ctx,
    PolyUOp *reduce,
    int64_t extent,
    int64_t outputs,
    int64_t max_parts,
    PolyPartitionState *state
) {
  PolyReductionSplit none = {0};
  if (!state->remaining || extent < 1024 || outputs < 1 || reduce->arg.reduce.num_axes != 1 ||
      reduce->arg.reduce.op != POLY_OP_ADD ||
      !(poly_dtype_eq(reduce->dtype, POLY_FLOAT32) || poly_dtype_eq(reduce->dtype, POLY_FLOAT64)))
    return none;
  PolyUOp *x = reduce->src[0], *device;
  if (!poly_uop_try_device(ctx, x, &device) || !device ||
      poly_uop_device_from_device_uop(device) != POLY_DEVICE_CUDA)
    return none;
  int64_t groups = poly_group_reduce_max_outputs() / outputs;
  if (groups < 8 || max_parts < 8) return none;
  bool tail = extent % POLY_REDUCE_GROUP_SIZE != 0;
  ProducerCost cost = {.allow_predicates = tail};
  if (!poly_uop_walk(&x, 1, producer_cost, &cost)) return none;
  PolyTargetInfo *target = partition_target(state, POLY_DEVICE_CUDA);
  /* Ordinary rows can use one workgroup per output. A conditional summand
   * may hide the lane mask applied by PADTO. For these irregular rows only,
   * pad the completed summand up to the grouped partial-output limit. */
  if (!target->warp_size || !target->processors ||
      (!cost.masked && outputs > 2LL * target->processors))
    return none;
  /* A small output leaves few independent groups for a long reduction.
   * Leave at least four warps of work per partial. Shorter reductions
   * need an expensive unary transform to amortize the extra dispatch. */
  bool heavy = cost.inputs == 1 && (cost.exp_log || cost.powers || cost.sine) &&
               reduce->dtype.bitsize == 64 && target->fp32_per_fp64 >= 8;
  int64_t width = 4LL * target->warp_size;
  int64_t chunks = extent / width;
  /* A non-divisible reduction misses GROUPTOP entirely, so each output
   * can be serial even at FP32. Padding only pays for this case. */
  if (chunks < (tail || heavy ? 8 : target->warp_size)) return none;
  /* At FP32 throughput a load or multiply and add per element often finishes
   * before a second launch pays off. Give the same weight to a sum and dot,
   * and admit shorter extents when arithmetic dominates the input load. */
  if (!tail && reduce->dtype.bitsize == 32) {
    int work = (cost.alu > 0 ? cost.alu : 1) + cost.exp_log + 2 * (cost.powers + cost.sine);
    if (chunks < (3LL * target->warp_size + work - 1) / work) return none;
  }
  size_t partials = state->remaining / (reduce->dtype.bitsize / 8) / (size_t)outputs;
  /* Beyond the heuristic's output limit, irregular partial counts can turn
   * a grouped reduction into a serial loop with one thread per workgroup. */
  if (max_parts > chunks) max_parts = chunks;
  if (max_parts > groups) max_parts = groups;
  if ((uint64_t)max_parts > partials) max_parts = (int64_t)partials;
  if (max_parts < 8) return none;
  if (tail) {
    int64_t multiple = max_parts * POLY_REDUCE_GROUP_SIZE;
    return (PolyReductionSplit){max_parts, multiple - extent % multiple};
  }
  for (int64_t parts = max_parts; parts >= 8; parts--)
    if (extent % (parts * POLY_REDUCE_GROUP_SIZE) == 0) return (PolyReductionSplit){parts, 0};
  return none;
}

typedef struct {
  PolyUOp *ranges[2 * POLY_MAX_DIMS];
  int n;
  bool reduction, split, padded;
  size_t bytes;
} Access;

/* A partial, diagonal or symbolic access cannot justify materializing the
 * entire producer. Check the exact range cover, including split axes. */
static bool dense_access(
    PolyCtx *ctx,
    PolyUOp *value,
    PolyUOp *const *axes,
    int rank,
    size_t remaining,
    Access *access
) {
  if (rank <= 0 || rank > POLY_MAX_DIMS || !poly_opset_has(POLY_GROUP_ALU, value->op) ||
      !(poly_dtype_eq(value->dtype, POLY_FLOAT32) || poly_dtype_eq(value->dtype, POLY_FLOAT64)))
    return false;

  bool reduction = false, split = false, padded = false;
  size_t bytes = value->dtype.bitsize / 8;
  PolyUOp **ranges = access->ranges;
  int n = 0;
  for (int i = 0; i < rank; i++) {
    int64_t dim, idx;
    if (!axes[i] || poly_uop_const_i64(poly_uop_shape_dim(ctx, value, i), &dim)) return false;
    if (dim == 1 && !poly_uop_const_i64(axes[i], &idx) && idx == 0) continue;
    if (dim <= 1 || (uint64_t)dim > remaining / bytes) return false;
    int count = dense_axis(ctx, axes[i], dim, ranges + n);
    if (!count) return false;
    padded |= axes[i]->op == POLY_OP_WHERE;
    split |= count > 1;
    bytes *= (size_t)dim;
    for (int k = 0; k < count; k++, n++) {
      for (int j = 0; j < n; j++)
        if (ranges[n] == ranges[j]) return false;
      PolyAxisType type = poly_range_axis_type(ranges[n]->arg);
      if (type == POLY_AXIS_REDUCE)
        reduction = true;
      else if (type != POLY_AXIS_WEAK)
        return false;
    }
  }
  access->n = n;
  access->bytes = bytes;
  access->reduction = reduction;
  access->split = split;
  access->padded = padded;
  return n > 0;
}

static PolyUOp *single_consumer(PolyIndexingCtx *ictx, PolyUOp *value) {
  PolyConsumerList *uses = poly_consumer_map_get(ictx->consumer_map, value);
  return uses && uses->count == 1 ? uses->items[0] : NULL;
}

/* A sum of a pointwise transform often has a PERMUTE between the ALU and
 * the reduction. Stop at any other computation or shared view. */
static bool feeds_sum(PolyIndexingCtx *ictx, PolyUOp *value) {
  for (int i = 0; i < MAX_COST_NODES; i++) {
    value = single_consumer(ictx, value);
    if (!value) return false;
    if (value->op == POLY_OP_REDUCE)
      return value->arg.kind == POLY_ARG_REDUCE && value->arg.reduce.op == POLY_OP_ADD;
    if (value->op != POLY_OP_PERMUTE && value->op != POLY_OP_RESHAPE) return false;
  }
  return false;
}

bool poly_partition_map(
    PolyIndexingCtx *ictx,
    PolyUOp *value,
    int rank,
    PolyUOp *(*axes)[POLY_MAX_DIMS],
    const int *lengths,
    int consumers,
    PolyPartitionState *state
) {
  if (consumers < 1 || !poly_opset_has(POLY_GROUP_ALU, value->op) ||
      (consumers == 1 && !feeds_sum(ictx, value)))
    return false;
  PolyCtx *ctx = ictx->ctx;
  bool shared = consumers > 1;
  int64_t trailing = 0;
  Access access;
  for (int i = 0; i < consumers; i++) {
    if (lengths[i] != rank || !dense_access(ctx, value, axes[i], rank, state->remaining, &access) ||
        access.split)
      return false;
    PolyUOp *last = access.ranges[access.n - 1];
    if (poly_range_axis_type(last->arg) == POLY_AXIS_REDUCE && fixed_range(last) > trailing)
      trailing = fixed_range(last);
  }
  if (trailing < (shared ? 128 : 512)) return false;
  size_t elements = access.bytes / (value->dtype.bitsize / 8);
  if (elements < (shared ? 1024 : 4096)) return false;
  PolyUOp *device;
  if (!poly_uop_try_device(ctx, value, &device) || !device) return false;
  PolyDevice backend = poly_uop_device_from_device_uop(device);
  if (backend != POLY_DEVICE_CPU &&
      !(shared && backend == POLY_DEVICE_CUDA && value->dtype.bitsize == 64))
    return false;
  /* With ordered reductions Clang can vectorize the map inside the sum.
   * Sharing can pay off independently on any compiler. */
  if (!shared && !ctx->partition_vectorize_map) return false;

  /* A separate elementwise loop lets Clang vectorize polynomial exp/log
   * without a loop-carried accumulator. A shared producer can additionally
   * avoid evaluating the transform again after debuffering. */
  MapCost map = {.consumers = ictx->consumer_map, .ctx = ctx, .elements = (int64_t)elements};
  if (!poly_uop_walk(&value, 1, map_cost, &map) || map.external || !map.cost.inputs ||
      map.cost.sine || !(map.cost.exp_log || map.cost.powers))
    return false;
  if (backend == POLY_DEVICE_CUDA && (map.cost.inputs != 1 || map.cost.powers)) return false;
  PolyTargetInfo *target = partition_target(state, backend);
  /* Assume one full read per distinct input. This overestimates broadcast
   * reads but avoids forcing a separate pass over a large working set. */
  if (!target->processors || access.bytes > state->remaining ||
      (target->cache_bytes && access.bytes > target->cache_bytes / (size_t)map.cost.inputs))
    return false;
  if (backend == POLY_DEVICE_CUDA && (target->fp32_per_fp64 < 8 || trailing < 512 ||
                                      elements < 4ULL * target->processors * target->warp_size))
    return false;
  if (poly_debug_at_least(3))
    fprintf(
        stderr, "polygrad: partition %s %s map bytes=%zu consumers=%d reduce=%lld store\n",
        device->arg.str, poly_op_name(value->op), access.bytes, consumers, (long long)trailing
    );
  state->remaining -= access.bytes;
  return true;
}

/* Use the materialized output's coordinates after view propagation. A
 * trailing broadcast can be hoisted out of the inner loop. An outer one
 * traverses the whole producer again. Range IDs alone prove neither. */
static const PolyRangeEntry *output_layout(PolyIndexingCtx *ictx, PolyUOp *value) {
  for (int i = 0; value && i < MAX_COST_NODES; i++) {
    if (poly_is_realized(ictx, value)) return poly_range_map_get(ictx, value);
    value = single_consumer(ictx, value);
  }
  return NULL;
}

/* An equality filter can make a broadcast inexpensive. Follow the producer
 * to its first conditional. Equality can be the false arm of != or the
 * true arm of its negation. A range comparison gives no such estimate. */
static bool equality_filtered(PolyIndexingCtx *ictx, PolyUOp *value) {
  for (int i = 0; i < MAX_COST_NODES; i++) {
    PolyUOp *next = single_consumer(ictx, value);
    if (!next) return false;
    if (next->op == POLY_OP_WHERE && next->n_src == 3) {
      PolyUOp *cond = next->src[0];
      if (cond->n_src != 2 || (cond->op != POLY_OP_CMPEQ && cond->op != POLY_OP_CMPNE))
        return false;
      PolyUOp *inner = poly_uop_logical_not_input(cond);
      PolyUOp *test = inner ? inner : cond;
      if (test->op != POLY_OP_CMPEQ && test->op != POLY_OP_CMPNE) return false;
      return next->src[(test->op == POLY_OP_CMPEQ) != (inner != NULL) ? 1 : 2] == value;
    }
    if (!poly_opset_has(POLY_GROUP_ALU, next->op) && !poly_opset_has(POLY_GROUP_MOVEMENT, next->op))
      return false;
    value = next;
  }
  return false;
}

static bool outer_broadcast(const PolyRangeEntry *layout, PolyUOp *axis, const Access *access) {
  if (!layout) return false;
  int outer = 0;
  while (outer < layout->n_out && layout->out_rngs[outer] != axis)
    outer++;
  if (outer == layout->n_out) return false;
  for (int j = 0; j < access->n; j++) {
    int i = 0;
    while (i < layout->n_out && layout->out_rngs[i] != access->ranges[j])
      i++;
    if (i <= outer || i == layout->n_out) return false;
  }
  return true;
}

/* The fallback producer has an irregular extent. Estimate active lanes
 * after the heuristic's three- or four-way upcast. Credit at most two
 * operations per lane, and charge a full warp for a one-thread block. */
static double cuda_producer_passes(size_t elements, int warp) {
  int upcast = elements % 3 == 0 ? 3 : elements % 4 == 0 ? 4 : 1;
  int width = warp;
  while (width > 1 && (elements / upcast) % width)
    width /= 2;
  if (upcast > 1 && width > 1 && width < warp) width *= 2;
  return (double)warp / width;
}

/* Align only the materialized row of an already padded split. A contiguous
 * range of four warps leaves room for a four-way upcast. Charge the full
 * allocation, including unused tail elements. */
static int64_t cuda_stage_extent(int64_t extent, int warp, size_t remaining, size_t *bytes) {
  int64_t tile = 4LL * warp;
  if (extent < tile || !(extent % tile) || extent > INT64_MAX - tile) return 0;
  int64_t pad = tile - extent % tile;
  /* pad < extent and bytes is an exact multiple of extent. */
  size_t extra = (*bytes / extent) * pad;
  if (extra > remaining - *bytes) return 0;
  *bytes += extra;
  return extent + pad;
}

PolyStageCut poly_partition_reuse(
    PolyIndexingCtx *ictx,
    PolyUOp *value,
    PolyUOp *const *axes,
    int rank,
    PolyUOp *const *ended,
    int n_ended,
    PolyPartitionState *state
) {
  PolyStageCut none = {0};
  PolyCtx *ctx = ictx->ctx;
  Access access;
  if (!n_ended || !dense_access(ctx, value, axes, rank, state->remaining, &access)) return none;
  PolyUOp **ranges = access.ranges;
  int n = access.n;
  bool split = access.split, reduction = access.reduction;
  size_t bytes = access.bytes;

  /* Propagation may merge ending ranges from different paths. The largest
   * missing axis is a conservative estimate. Multiplying them assumes the
   * consumer iterates the Cartesian product. */
  const PolyRangeEntry *layout =
      reduction ? NULL : output_layout(ictx, single_consumer(ictx, value));
  int64_t reuse = 1;
  for (int i = 0; i < n_ended; i++) {
    int64_t extent = fixed_range(ended[i]);
    if (extent <= reuse || poly_range_axis_type(ended[i]->arg) != POLY_AXIS_WEAK) continue;
    if (!reduction && !outer_broadcast(layout, ended[i], &access)) continue;
    bool shared = false;
    for (int j = 0; j < n; j++)
      shared |= ended[i] == ranges[j];
    if (!shared) reuse = extent;
  }
  if (reuse < 2) return none;
  PolyUOp *device;
  if (!poly_uop_try_device(ctx, value, &device) || !device || device->arg.kind != POLY_ARG_STRING)
    return none;
  PolyDevice backend = poly_uop_device_from_device_uop(device);
  if (access.padded && backend != POLY_DEVICE_CUDA) return none;
  if (backend != POLY_DEVICE_CPU &&
      (!reduction || (backend != POLY_DEVICE_CUDA && backend != POLY_DEVICE_WASM)))
    return none;
  ProducerCost cost = {0};
  if (!poly_uop_walk(&value, 1, producer_cost, &cost) ||
      !(cost.exp_log || cost.sine || cost.powers))
    return none;

  PolyTargetInfo *target = partition_target(state, backend);
  if (!target->processors || bytes > state->remaining) return none;
  /* Relative weights, not cycle counts. A larger target needs more work to
   * amortize a new dispatch. CUDA FP32 exp/log are cheap, and blocking a
   * reduction already exposes parallelism. */
  size_t elements = bytes / (value->dtype.bitsize / 8);
  int64_t trailing_extent = 0;
  double producer_passes = 1, evaluations = reuse;
  double work = cost.alu + 32 * (cost.exp_log + cost.sine + cost.powers);
  double launch = 4096 + 512.0 * (target->processors - 1);
  if (!reduction) launch *= 4;
  if (backend == POLY_DEVICE_CUDA) {
    if (!target->warp_size || (split && value->dtype.bitsize == 32)) return none;
    double lanes = (double)target->processors * target->warp_size;
    if (access.padded) {
      /* Small split sums are dispatch-bound. Require enough avoided
       * producer evaluations to cover 32 warps per multiprocessor. */
      if (elements * (double)(reuse - 1) < 32 * lanes) return none;
      if (axes[rank - 1]->op == POLY_OP_WHERE) {
        int64_t extent;
        if (poly_uop_const_i64(poly_uop_shape_dim(ctx, value, rank - 1), &extent)) return none;
        trailing_extent = cuda_stage_extent(extent, target->warp_size, state->remaining, &bytes);
      }
      if (!trailing_extent) producer_passes = cuda_producer_passes(elements, target->warp_size);
    }
    /* A grouped row can skip the expensive arm when no lane matches.
     * With many groups, estimate at most a warp's worth of evaluations
     * per element. A separate buffer still incurs traffic for every use. */
    int64_t row = poly_range_axis_type(ranges[n - 1]->arg) == POLY_AXIS_REDUCE
                      ? fixed_range(ranges[n - 1])
                      : 0;
    if (!split && reuse >= target->warp_size && row > 0 && row % POLY_REDUCE_GROUP_SIZE == 0 &&
        elements / row <= (size_t)(poly_group_reduce_max_outputs() / reuse) &&
        equality_filtered(ictx, value)) {
      if (value->dtype.bitsize == 32) return none;
      evaluations = target->warp_size;
    }
    if (value->dtype.bitsize == 32) {
      work = cost.alu * 0.25 + 2 * cost.exp_log + 16 * (cost.sine + cost.powers);
      launch = 64 * lanes;
    } else {
      work += 0.5 * target->fp32_per_fp64 * (cost.exp_log + cost.sine + cost.powers);
      launch = 16 * lanes;
    }
  }
  double saved = elements * (evaluations - producer_passes) * work;
  double traffic = bytes * ((double)reuse + 1);
  if (target->cache_bytes && bytes > target->cache_bytes) traffic *= 2;
  double extra = traffic + launch;
  if (poly_debug_at_least(3))
    fprintf(
        stderr, "polygrad: partition %s %s %s bytes=%zu reuse=%lld saved=%.0f cost=%.0f %s\n",
        device->arg.str, poly_op_name(value->op), reduction ? "reduce" : "outer", bytes,
        (long long)reuse, saved, extra, saved > extra ? "store" : "inline"
    );
  if (saved <= extra) return none;
  state->remaining -= bytes;
  return (PolyStageCut){.stage = true, .trailing_extent = trailing_extent};
}
