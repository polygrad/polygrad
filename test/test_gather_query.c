/* Optional compiler analysis must never turn allocation failure into a crash,
 * a partial proof, a caller-state change, or a leaked private context. Linker
 * wrappers inject in that private scope or a selected device walk during
 * realization, never in the caller's graph construction. */
#include "polygrad.h"
#include "ctx.h"
#include "device.h"
#include "engine/realize.h"
#include "mixin/movement.h"
#include "mixin/gradient.h"
#include "bigint.h"
#include "error.h"
#include "uop/ops.h"
#include "uop/spec.h"
#include "uop/upat.h"
#include "codegen/simplify.h"
#include <unistd.h>
#include <sys/stat.h>
#include "schedule/multi.h"
#include "schedule/indexing.h"
#include "schedule/rangeify.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *__real_malloc(size_t size);
void *__real_calloc(size_t count, size_t size);
void *__real_realloc(void *ptr, size_t size);
char *__real_strdup(const char *text);
static int fail_at = -1, allocations;
static PolyOps fail_device_walk = POLY_OP_COUNT;
static bool fail_walk_calloc;

/* Target the visited set by walk and root, independent of how many allocations
 * the caller made before requesting exact placement. */
typedef bool (*Gate)(PolyUOp *);
typedef bool (*Visitor)(PolyCtx *, PolyUOp *);
PolyUOpSet *__real_poly_uop_visit(PolyCtx *, PolyUOp *, Gate, Visitor);
PolyUOpSet *__wrap_poly_uop_visit(PolyCtx *ctx, PolyUOp *root, Gate gate, Visitor visit) {
  if (ctx && gate && visit && root && root->op == fail_device_walk) {
    fail_device_walk = POLY_OP_COUNT;
    fail_walk_calloc = true;
  }
  PolyUOpSet *seen = __real_poly_uop_visit(ctx, root, gate, visit);
  assert(!fail_walk_calloc);
  return seen;
}

static bool fail_allocation(void) {
  return poly_active_compiler_query && allocations++ == fail_at;
}
void *__wrap_malloc(size_t size) {
  return fail_allocation() ? NULL : __real_malloc(size);
}
void *__wrap_calloc(size_t count, size_t size) {
  if (fail_walk_calloc) {
    fail_walk_calloc = false;
    return NULL;
  }
  return fail_allocation() ? NULL : __real_calloc(count, size);
}
void *__wrap_realloc(void *ptr, size_t size) {
  return fail_allocation() ? NULL : __real_realloc(ptr, size);
}
char *__wrap_strdup(const char *text) {
  return fail_allocation() ? NULL : __real_strdup(text);
}

static PolyUOp *find_reduction(PolyCtx *ctx, PolyUOp *root) {
  int count = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, root, &count), *red = NULL;
  assert(topo);
  for (int i = 0; i < count; i++)
    if (topo[i]->op == POLY_OP_REDUCE) red = topo[i];
  poly_uop_toposort_free(topo);
  assert(red);
  return red;
}

static void check_query(PolyCtx *ctx, PolyUOp *red, bool expected) {
  PolyDiagnostic before, after;
  int before_status = poly_ctx_error_copy(ctx, &before, sizeof(before));
  size_t cse = poly_map_len(ctx->cse), shapes = poly_map_len(ctx->shape_cache);
  size_t bytes = ctx->uop_storage_bytes;
  uint64_t operation = ctx->next_operation_id;
  assert(poly_gather_collapse_proven(ctx, red, 4096, 100000) == expected);
  assert(!poly_active_compiler_query);
  assert(poly_ctx_error_copy(ctx, &after, sizeof(after)) == before_status);
  assert(memcmp(&before, &after, sizeof(before)) == 0);
  assert(poly_map_len(ctx->cse) == cse && poly_map_len(ctx->shape_cache) == shapes);
  assert(ctx->uop_storage_bytes == bytes && ctx->next_operation_id == operation);
}

static void check_borrowed_instrumentation(void) {
  char path[] = "/tmp/polygrad-gather-query-trace-XXXXXX";
  int fd = mkstemp(path);
  assert(fd >= 0);
  close(fd);
  setenv("POLY_TRACK_MATCH_STATS", "1", 1);
  setenv("POLY_REWRITE_TRACE_JSON", path, 1);
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_uop(ctx, POLY_OP_DEVICE, POLY_VOID, NULL, 0, poly_arg_str("CPU"));
  PolyUOp *data = poly_uop_new_buffer(ctx, device, 38178, POLY_FLOAT64, 0);
  PolyUOp *indices = poly_uop_new_buffer(ctx, device, 38178, POLY_INT64, 1);
  PolyUOp *red = find_reduction(ctx, poly_uop_gather_dim(ctx, data, 0, indices));
  PolyPatternMatcher *matchers[] = {poly_symbolic(), poly_pm_load_collapse()};
  PolyRuleStats *before[2];
  int counts[2];
  for (int m = 0; m < 2; m++) {
    counts[m] = poly_pm_rule_count(matchers[m]);
    before[m] = calloc((size_t)counts[m], sizeof(PolyRuleStats));
    assert(before[m]);
    for (int i = 0; i < counts[m]; i++)
      assert(poly_pm_get_rule_stats(matchers[m], i, &before[m][i]) == 0);
  }
  struct stat old_file, new_file;
  assert(stat(path, &old_file) == 0);
  check_query(ctx, red, true);
  assert(stat(path, &new_file) == 0 && new_file.st_size == old_file.st_size);
  for (int m = 0; m < 2; m++) {
    for (int i = 0; i < counts[m]; i++) {
      PolyRuleStats after;
      assert(poly_pm_get_rule_stats(matchers[m], i, &after) == 0);
      assert(memcmp(&after, &before[m][i], sizeof(after)) == 0);
    }
    free(before[m]);
  }
  poly_ctx_destroy(ctx);
  unlink(path);
  puts("gather query: borrowed matcher statistics and traces unchanged");
}

static int count_partials(PolyCtx *ctx, PolyUOp *root) {
  int n = 0, partials = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, root, &n);
  assert(topo);
  for (int i = 0; i < n; ++i)
    partials += topo[i]->op == POLY_OP_CONTIGUOUS;
  poly_uop_toposort_free(topo);
  return partials;
}

static void check_disabled(void) {
  setenv("POLY_GATHER_COLLAPSE", "0", 1);
  PolyCtx *ctx = poly_ctx_new();
  unsetenv("POLY_GATHER_COLLAPSE");
  assert(ctx);
  PolyUOp *device = poly_device_uop(ctx, POLY_DEVICE_CPU);
  PolyUOp *data = poly_uop_new_buffer(ctx, device, 38178, POLY_FLOAT64, 0);
  PolyUOp *ids = poly_uop_new_buffer(ctx, device, 4, POLY_INT32, 1);
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_gather_dim(ctx, data, 0, ids));
  allocations = 0;
  PolyUOp *graph = poly_apply_earliest_rewrites(ctx, sink);
  assert(graph && allocations == 0 && count_partials(ctx, graph) == 1);
  poly_ctx_destroy(ctx);
}

static void check_independent_fallback(void) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_device_uop(ctx, POLY_DEVICE_CPU);
  PolyUOp *data = poly_uop_new_buffer(ctx, device, 38178, POLY_FLOAT64, 0);
  PolyUOp *roots[2];
  for (int i = 0; i < 2; i++) {
    PolyUOp *ids = poly_uop_new_buffer(ctx, device, 4, POLY_INT32, i + 1);
    roots[i] = poly_uop_gather_dim(ctx, data, 0, ids);
  }
  PolyUOp *sink = poly_uop_sink(ctx, roots, 2);
  for (int fail = 1; fail >= 0; fail--) {
    fail_at = fail ? 0 : -1;
    allocations = 0;
    PolyUOp *graph = poly_apply_earliest_rewrites(ctx, sink);
    fail_at = -1;
    /* The failed query neither disables its sibling nor poisons a retry. */
    assert(graph && allocations > 1 && !poly_active_compiler_query);
    assert(count_partials(ctx, graph) == fail);
  }
  poly_ctx_destroy(ctx);
}

static void check_mask_admission(void) {
  PolyCtx *ctx = poly_ctx_new();
  assert(ctx);
  PolyUOp *device = poly_device_uop(ctx, POLY_DEVICE_CPU);
  PolyUOp *data = poly_uop_new_buffer(ctx, device, 38178, POLY_FLOAT32, 0);
  for (int integer = 0; integer < 2; integer++) {
    PolyUOp *mask = poly_uop_new_buffer(ctx, device, 38178, integer ? POLY_INT32 : POLY_FLOAT32, 1);
    PolyUOp *condition = poly_uop2(
        ctx, POLY_OP_CMPNE, POLY_BOOL, mask, poly_uop_const_like_int(ctx, mask, 0), poly_arg_none()
    );
    PolyUOp *value = poly_uop_where(ctx, condition, data, poly_uop_const_like_int(ctx, data, 0));
    PolyUOp *red = poly_uop_reduce_axis(ctx, POLY_OP_ADD, value, (int64_t[]){0}, 1);
    allocations = 0;
    check_query(ctx, red, false);
    /* A data mask has no generated coordinate to collapse. Reject it before
     * allocating a context, regardless of floating-point or integer dtype. */
    assert(allocations == 0);
  }
  /* Even an actual coordinate can match multiple times when the other
   * comparison operand varies along the same axis. */
  PolyUOp *ids = poly_uop_new_buffer(ctx, device, 38178, POLY_INT32, 2);
  PolyUOp *r = poly_uop_arange_int_dtype(ctx, 0, 38178, 1, POLY_INT32);
  PolyUOp *cond = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, r, ids, poly_arg_none());
  PolyUOp *v = poly_uop_where(ctx, cond, poly_uop_const_like_int(ctx, data, 0), data);
  PolyUOp *red = poly_uop_reduce_axis(ctx, POLY_OP_ADD, v, (int64_t[]){0}, 1);
  allocations = 0;
  check_query(ctx, red, false);
  PolyUOp *graph = poly_apply_earliest_rewrites(ctx, poly_uop_sink1(ctx, red));
  assert(graph && count_partials(ctx, graph) == 1 && allocations == 0);
  poly_ctx_destroy(ctx);
  puts("gather query: ordinary data masks rejected without private allocations");
}

static void check_scatter_width(int width) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_device_uop(ctx, POLY_DEVICE_CPU);
  PolyUOp *ids = poly_uop_new_buffer(ctx, device, 38178, POLY_INT32, 0);
  PolyUOp *values = poly_uop_new_buffer(ctx, device, 38178, POLY_FLOAT32, 1);
  PolyUOp *r = poly_uop_cast(ctx, poly_uop_arange(ctx, 0, width, 1), POLY_INT32);
  ids = poly_uop_expand(
      ctx, poly_uop_reshape(ctx, ids, (int64_t[]){38178, 1}, 2), (int64_t[]){38178, width}, 2
  );
  values = poly_uop_expand(
      ctx, poly_uop_reshape(ctx, values, (int64_t[]){38178, 1}, 2), (int64_t[]){38178, width}, 2
  );
  r = poly_uop_expand(
      ctx, poly_uop_reshape(ctx, r, (int64_t[]){1, width}, 2), (int64_t[]){38178, width}, 2
  );
  PolyUOp *condition = poly_uop2(ctx, POLY_OP_CMPNE, POLY_BOOL, ids, r, poly_arg_none());
  PolyUOp *masked = poly_uop_where(ctx, condition, poly_uop_const_like_int(ctx, values, 0), values);
  PolyUOp *reduce = poly_uop_reduce_axis(ctx, POLY_OP_ADD, masked, (int64_t[]){0}, 1);
  allocations = 0;
  check_query(ctx, reduce, false);
  assert(allocations == 0);
  allocations = 0;
  PolyUOp *rewritten = poly_apply_earliest_rewrites(ctx, poly_uop_sink1(ctx, reduce));
  assert(rewritten);
  assert(count_partials(ctx, rewritten) == 1 && allocations == 0);
  poly_ctx_destroy(ctx);
}

static void check_data_generated_masks(void) {
  for (int kind = 0; kind < 3; kind++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *device = poly_device_uop(ctx, POLY_DEVICE_CPU);
    int64_t n = 38178;
    PolyUOp *data = poly_uop_new_buffer(ctx, device, n, POLY_FLOAT32, 0);
    PolyUOp *mask = poly_uop_new_buffer(ctx, device, kind ? 2 * n : n - 2, POLY_INT32, 1);
    if (!kind)
      mask = poly_uop_pad(ctx, mask, (int64_t[][2]){{1, 1}}, 1);
    else {
      mask = poly_uop_reshape(ctx, mask, (int64_t[]){2, n}, 2);
      mask = poly_uop_reduce_axis(ctx, POLY_OP_ADD, mask, (int64_t[]){0}, 1);
      if (kind == 2) mask = poly_uop_add(ctx, mask, poly_uop_const_like_int(ctx, mask, 1));
    }
    assert(mask);
    PolyUOp *pred = poly_uop2(
        ctx, POLY_OP_CMPNE, POLY_BOOL, mask, poly_uop_const_like_int(ctx, mask, 0), poly_arg_none()
    );
    PolyUOp *val = poly_uop_where(ctx, pred, poly_uop_const_like_int(ctx, data, 0), data);
    PolyUOp *red = poly_uop_reduce_axis(ctx, POLY_OP_ADD, val, (int64_t[]){0}, 1);
    assert(red);
    allocations = 0;
    check_query(ctx, red, false);
    int count = allocations;
    allocations = 0;
    PolyUOp *rewritten = poly_apply_earliest_rewrites(ctx, poly_uop_sink1(ctx, red));
    assert(rewritten);
    int partial = count_partials(ctx, rewritten);
    printf(
        "mask=%s private=%d earliest=%d partials=%d\n",
        kind == 0   ? "pad"
        : kind == 1 ? "reduce"
                    : "reduce_plus",
        count, allocations, partial
    );
    assert(partial == 1 && count == 0 && allocations == 0);
    poly_ctx_destroy(ctx);
  }
}

/* The generated coordinate varies between output columns and is constant
 * on the reduced axis, even at and beyond the index count. */
static void check_scatter_admission(void) {
  const int widths[] = {16, 38177, 38178, 65536};
  for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
    check_scatter_width(widths[i]);
}

static void check_views(void) {
  for (int kind = 0; kind < 5; kind++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyUOp *dev = poly_device_uop(ctx, POLY_DEVICE_CPU);
    int64_t n = 38178, m = 4;
    PolyUOp *x = poly_uop_new_buffer(ctx, dev, n, POLY_FLOAT64, 0);
    PolyUOp *idx = poly_uop_new_buffer(ctx, dev, m, POLY_INT32, 1);
    PolyUOp *red = find_reduction(ctx, poly_uop_gather_dim(ctx, x, 0, idx));
    PolyUOp *body = red->src[0];
    /* Freshly constructed reductions need not have populated the permutation shape cache. */
    assert(body->op == POLY_OP_PERMUTE);
    int uncached = poly_ctx_peek_shape(ctx, body).ndim < 0;
    if (kind) {
      assert(poly_uop_ndim(ctx, body) == 2);
      if (kind == 1) body = poly_uop_reshape(ctx, body, (int64_t[]){n, 1, m, 1}, 4);
      if (kind == 2) {
        body = poly_uop_reshape(ctx, body, (int64_t[]){n, 1, m}, 3);
        body = poly_uop_reshape(ctx, body, (int64_t[]){n, m}, 2);
      }
      if (kind == 3) {
        body = poly_uop_reshape(ctx, body, (int64_t[]){n, 1, m}, 3);
        body = poly_uop_permute(ctx, body, (int64_t[]){1, 2, 0}, 3);
      }
      /* Combining two input axes is outside the read-only stride proof. */
      if (kind == 4) {
        PolyUOp *r = poly_uop_arange_int_dtype(ctx, 0, n, 1, POLY_INT32);
        r = poly_uop_reshape(ctx, r, (int64_t[]){n / 2, 2}, 2);
        PolyUOp *v = poly_uop_reshape(ctx, x, (int64_t[]){n / 2, 2}, 2);
        PolyUOp *cond = poly_uop2(
            ctx, POLY_OP_CMPNE, POLY_BOOL, r, poly_uop_const_like_int(ctx, r, 4), poly_arg_none()
        );
        body = poly_uop_where(ctx, cond, poly_uop_const_like_int(ctx, v, 0), v);
        body = poly_uop_reshape(ctx, body, (int64_t[]){n}, 1);
      }
      red = poly_uop_reduce_axis(ctx, POLY_OP_ADD, body, (int64_t[]){kind == 3 ? 2 : 0}, 1);
      assert(red);
    }
    allocations = 0;
    check_query(ctx, red, kind != 4);
    printf("view=%d initial_permute_uncached=%d private=%d\n", kind, uncached, allocations);
    assert(uncached && (kind == 4 ? allocations == 0 : allocations > 0));
    poly_ctx_destroy(ctx);
  }
}

/* Selecting -0 exposes whether a failed private query actually executed
 * the split, including its extra +0 additions, through a fused consumer. */
static void check_execution_fallback(void) {
  for (int fail = 0; fail <= 1; fail++) {
    PolyCtx *ctx = poly_ctx_new();
    double *data = calloc(38178, sizeof(*data));
    assert(ctx && data);
    data[2] = -0.0;
    data[3] = 4;
    int32_t ids[] = {2, 3};
    PolyTensor *x = poly_tensor_from_host(
        ctx, data, 38178 * sizeof(*data), POLY_FLOAT64, (int64_t[]){38178}, 1
    );
    PolyTensor *idx = poly_tensor_from_host(ctx, ids, sizeof(ids), POLY_INT32, (int64_t[]){2}, 1);
    PolyTensor *cpu_x = poly_tensor_to_device(ctx, x, POLY_DEVICE_CPU);
    PolyTensor *cpu_idx = poly_tensor_to_device(ctx, idx, POLY_DEVICE_CPU);
    PolyTensor *selected = poly_tensor_gather_dim(ctx, cpu_x, 0, cpu_idx);
    PolyTensor *inv = poly_tensor_reciprocal(ctx, selected);
    assert(inv);
    double out[2];
    allocations = 0;
    fail_at = fail ? 0 : -1;
    assert(poly_tensor_read(ctx, inv, out, sizeof(out)) == 0);
    fail_at = -1;
    printf(
        "private failure=%d allocations=%d reciprocal=%g,%g\n", fail, allocations, out[0], out[1]
    );
    assert(allocations > 0 && !poly_active_compiler_query);
    assert(out[0] == (fail ? INFINITY : -INFINITY) && out[1] == 0.25);
    poly_tensor_release(inv);
    poly_tensor_release(selected);
    poly_tensor_release(cpu_idx);
    poly_tensor_release(cpu_x);
    poly_tensor_release(idx);
    poly_tensor_release(x);
    poly_ctx_destroy(ctx);
    free(data);
  }
}

/* A failed visited-set growth must not return a partial ordering as proof.
 * The first child keeps the DFS deep while its sibling repeats shared work. */
static void check_traversal_allocations(void) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *leaf = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(1));
  PolyUOp *edges[4096];
  for (int i = 0; i < 4096; i++)
    edges[i] = leaf;
  /* Repeating an edge changes neither the depth nor the number of nodes. */
  int narrow = 0;
  for (int width = 1; width <= 4096; width *= 4096) {
    PolyUOp *sink = poly_uop_sink(ctx, edges, width);
    int n = 0;
    PolyCompilerQuery query = {0};
    allocations = 0;
    poly_active_compiler_query = &query;
    PolyUOp **nodes = poly_uop_toposort_alloc(ctx, sink, &n);
    poly_active_compiler_query = NULL;
    assert(!query.failed && n == 2 && nodes[0] == leaf && nodes[1] == sink);
    if (width == 1) narrow = allocations;
    assert(allocations == narrow);
    poly_uop_toposort_free(nodes);
  }
  PolyUOp *root = leaf;
  for (int i = 0; i < 512; i++)
    root = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, root, root, poly_arg_none());
  int count = 0;
  for (int i = -1; i <= count; i++) {
    PolyCompilerQuery query = {0};
    poly_active_compiler_query = &query;
    allocations = 0;
    fail_at = i;
    int n = -1;
    PolyUOp **nodes = poly_uop_toposort_alloc(ctx, root, &n);
    poly_active_compiler_query = NULL;
    if (i == -1) count = allocations;
    if (i >= 0 && i < count) {
      assert(query.failed && !nodes && n == 0);
    } else {
      assert(!query.failed && nodes && n == 513 && nodes[n - 1] == root);
      for (int j = 1; j < n; j++)
        assert(nodes[j]->src[0] == nodes[j - 1]);
    }
    poly_uop_toposort_free(nodes);
  }
  fail_at = -1;
  poly_ctx_destroy(ctx);
}

/* The first concrete source wins. Failure to allocate its DEVICE must
 * neither select the second source nor poison a subsequent query. */
static void check_device_query_allocations(void) {
  int count = 0;
  for (int i = -1; i <= count; i++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyParamArg arg = {.slot = 0, .addrspace = POLY_ADDR_GLOBAL, .device = "CPU:1"};
    PolyUOp *first = poly_uop0(ctx, POLY_OP_PARAM, POLY_FLOAT32, poly_arg_param(&arg));
    PolyUOp *second = poly_device_uop(ctx, POLY_DEVICE_CPU);
    PolyUOp *sources[] = {first, second};
    PolyUOp *root = poly_uop_sink(ctx, sources, 2);
    PolyCompilerQuery query = {0};
    const char **names = NULL;
    bool tuple = false;
    allocations = 0;
    fail_at = i;
    poly_active_compiler_query = &query;
    int n = poly_uop_device_names(ctx, root, &names, &tuple);
    poly_active_compiler_query = NULL;
    if (i == -1) count = allocations;
    if (i >= 0 && i < count) {
      assert(query.failed && n == -1 && !names);
    } else {
      assert(!query.failed && n == 1 && !tuple && !strcmp(names[0], "CPU:1"));
    }
    const char *name = poly_uop_device_name(ctx, root);
    assert(name && !strcmp(name, "CPU:1"));
    poly_ctx_destroy(ctx);
  }
  fail_at = -1;
}

/* An imported BUFFER can name a device not yet interned in this context.
 * Fail the DEVICE allocation after the candidate handle, before publication. */
static void check_residency_device_failure(void) {
  PolyCtx *ctx = poly_ctx_new();
  PolyParamArg arg = {
      .slot = 0, .addrspace = POLY_ADDR_GLOBAL, .dtype = POLY_FLOAT32, .device = "CPU:1"};
  PolyUOp *buf = poly_uop1(
      ctx, POLY_OP_BUFFER, POLY_FLOAT32, poly_uop_const_int(ctx, 1), poly_arg_param(&arg)
  );
  float data = 3, replacement = 5;
  PolyBuffer candidate = {
      .ptr = &replacement, .nbytes = sizeof(replacement), .device = POLY_DEVICE_INTERP};
  PolyBuffer *old = NULL;
  for (int i = 0; i < 5; i++) {
    PolyCompilerQuery query = {0};
    allocations = 0;
    fail_at = i < 3 ? 1 : 0;
    poly_active_compiler_query = &query;
    int rc = i == 0   ? poly_buffer_set(ctx, buf, &data, sizeof(data), POLY_DEVICE_CPU)
             : i == 1 ? poly_buffer_attach(ctx, buf, &candidate)
             : i == 2 ? poly_buffer_adopt(ctx, buf, &candidate)
             : i == 3 ? poly_buffer_ensure_device_allocated(ctx, buf, POLY_DEVICE_INTERP)
                      : poly_buffer_ensure_device_current(ctx, buf, POLY_DEVICE_INTERP);
    poly_active_compiler_query = NULL;
    fail_at = -1;
    assert(query.failed && rc == -1 && poly_buffer_get(ctx, buf) == old);
    if (!old) {
      assert(!poly_buffer_set(ctx, buf, &data, sizeof(data), POLY_DEVICE_CPU));
      old = poly_buffer_get(ctx, buf);
    }
    assert(old && old->ptr == &data && old->device == POLY_DEVICE_CPU && old->device_uop);
    assert(!strcmp(old->device_uop->arg.str, "CPU:1"));
  }
  assert(!poly_buffer_ensure_device_current(ctx, buf, POLY_DEVICE_INTERP));
  assert(old->device == POLY_DEVICE_INTERP && old->device_uop == poly_device_uop(ctx, old->device));
  poly_ctx_destroy(ctx);
}

/* NEG is checked when filtering virtual roots, AFTER when publishing storage.
 * Neither failure may leave a "realized" expression that rereads mutable x. */
static void check_realize_device_failure(PolyOps op) {
  PolyCtx *ctx = poly_ctx_new();
  float initial = 2, actual = 0;
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1}, 1, POLY_DEVICE_INTERP);
  assert(x && !poly_buffer_write(ctx, poly_tensor_uop_physical(x), &initial, sizeof(initial)));
  PolyTensor *y = poly_tensor_alu1(ctx, POLY_OP_NEG, x);
  assert(y);
  PolyUOp *root = poly_tensor_uop_physical(y);
  PolyUOp *constant = poly_uop_const_double(ctx, 3);
  PolyTensor *scalar =
      poly_tensor_create_with_roots(ctx, constant, constant, POLY_TENSOR_VALUE, POLY_DEVICE_INTERP);
  assert(scalar);
  PolyTensor *inputs[] = {scalar, y}, *outputs[2];
  uint64_t writes = ctx->execution_write_epoch;
  fail_device_walk = op;
  int rc = poly_realize_tensors(ctx, inputs, 2, outputs);
  assert(fail_device_walk == POLY_OP_COUNT);
  assert(rc != 0);
  assert(!outputs[0] && !outputs[1]);
  assert(ctx->execution_write_epoch == writes && poly_tensor_uop_physical(y) == root);
  assert(!poly_realize_tensors(ctx, inputs, 2, outputs));
  assert(outputs[0] == scalar && outputs[1] == y);
  assert(poly_tensor_uop_physical(scalar) == constant && constant->device_absent);
  assert(poly_tensor_uop_physical(y)->op == POLY_OP_BUFFER);

  PolyTensor *seven = poly_tensor_const_like_float(ctx, x, 7);
  assert(seven && poly_tensor_assign(ctx, x, seven) == x);
  assert(!poly_realize_tensors(ctx, &x, 1, outputs));
  assert(!poly_tensor_read(ctx, x, &actual, sizeof(actual)) && actual == 7);
  assert(!poly_tensor_read(ctx, y, &actual, sizeof(actual)) && actual == -2);
  poly_tensor_release(seven);
  poly_tensor_release(scalar);
  poly_tensor_release(y);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
}

static void check_callify_device_failure(PolyOps op) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_device_uop_from_name(ctx, "CPU:1");
  /* Reserve the input slot so callify creates a distinct, uncached output. */
  PolyUOp *buf = poly_uop_new_buffer(ctx, device, 4, POLY_FLOAT32, poly_ctx_next_unique_id(ctx));
  PolyUOp *value = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, buf, poly_arg_none());
  PolyUOp *roots[] = {value, value}, *out[2], **orig, **repl;
  int n;
  fail_device_walk = op;
  assert(!poly_transform_to_call_with_map(ctx, roots, 2, out, &orig, &repl, &n));
  assert(fail_device_walk == POLY_OP_COUNT);
  assert(!out[0] && !out[1] && !orig && !repl && !n);
  assert(poly_transform_to_call_with_map(ctx, roots, 2, out, &orig, &repl, &n));
  assert(out[0] == out[1] && out[0]->op == POLY_OP_BUFFER);
  assert(poly_uop_device_uop_cached(ctx, out[0], NULL) == device);
  assert(n == 1 && orig[0] == value && repl[0] == out[0]);
  free(orig);
  free(repl);
  poly_ctx_destroy(ctx);
}

static void check_stack_device_failure(void) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *value = poly_uop1(
      ctx, POLY_OP_BITCAST, POLY_FLOAT32, poly_uop_const_typed(ctx, POLY_INT32, 1), poly_arg_none()
  );
  PolyUOp *stack = poly_uop2(ctx, POLY_OP_MSTACK, value->dtype, value, value, poly_arg_none());
  fail_device_walk = POLY_OP_BITCAST;
  assert(!poly_type_verify_kernel_graph(ctx, stack));
  assert(fail_device_walk == POLY_OP_COUNT);
  assert(poly_type_verify_kernel_graph(ctx, stack));
  poly_ctx_destroy(ctx);
}

static void check_index_device_failure(void) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *buf = poly_uop_new_buffer(ctx, device, 4, POLY_FLOAT32, 0);
  PolyUOp *value = poly_uop1(ctx, POLY_OP_NEG, buf->dtype, buf, poly_arg_none());
  PolyUOp *stack = poly_uop2(ctx, POLY_OP_MSTACK, value->dtype, value, value, poly_arg_none());
  PolyUOp *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *index = poly_uop_index(ctx, stack, &zero, 1);
  fail_device_walk = POLY_OP_NEG;
  assert(!poly_pm_rewrite(poly_pm_const_buffer_folding(), ctx, index));
  assert(fail_device_walk == POLY_OP_COUNT);
  assert(!poly_pm_rewrite(poly_pm_const_buffer_folding(), ctx, index));
  assert(value->device_cache == device);
  poly_ctx_destroy(ctx);
}

static void check_gradient_device_failure(PolyOps op) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *device = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *buf = poly_uop_new_buffer(ctx, device, 4, POLY_FLOAT32, 0);
  PolyUOp *value = poly_uop1(ctx, POLY_OP_NEG, buf->dtype, buf, poly_arg_none());
  PolyUOp *other = poly_device_uop(ctx, POLY_DEVICE_INTERP);
  PolyUOp *x = poly_uop_new_buffer(ctx, device, 4, POLY_FLOAT32, 2), *seed = value, *out = NULL;
  if (op == POLY_OP_PARAM) {
    fail_device_walk = POLY_OP_NEG;
    assert(!poly_uop_param(ctx, 0, value));
    assert(fail_device_walk == POLY_OP_COUNT);
    assert(poly_uop_device_uop_cached(ctx, poly_uop_param(ctx, 0, value), NULL) == device);
    poly_ctx_destroy(ctx);
    return;
  }
  if (op == POLY_OP_COPY) {
    x = value;
    seed = poly_uop_new_buffer(ctx, other, 4, POLY_FLOAT32, 1);
    out = poly_uop_copy_to_device(ctx, x, other);
  } else {
    PolyUOp *param = poly_uop_param(ctx, 0, x);
    PolyUOp *body =
        poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, poly_uop_mul(ctx, param, param), poly_arg_none());
    PolyCallInfo info = {.name = "square"};
    PolyUOp *fn = poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, x, poly_arg_call_info(&info));
    out = poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, fn, poly_arg_int(0));
  }
  PolyUOp *grad = seed;
  uint8_t present = 7;
  fail_device_walk = POLY_OP_NEG;
  int rc = poly_uop_grad_many_ex(ctx, out, seed, &x, 1, &grad, &present);
  assert(fail_device_walk == POLY_OP_COUNT);
  assert(rc == -1 && grad == seed && present == 7);
  assert(!poly_uop_grad_many_ex(ctx, out, seed, &x, 1, &grad, &present) && present == 1);
  if (op == POLY_OP_COPY) {
    assert(grad->op == POLY_OP_COPY && grad->src[0] == seed);
    assert(poly_uop_device_uop_cached(ctx, grad, NULL) == device);
  } else {
    assert(grad->op == POLY_OP_GETTUPLE && grad->src[0]->op == POLY_OP_FUNCTION);
    assert(grad->src[0]->n_src == 3 && grad->src[0]->src[2] == seed);
  }
  poly_ctx_destroy(ctx);
}

static void check_rangeify_device_failure(PolyOps op) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *dev = poly_device_uop_from_name(ctx, "CPU:1");
  PolyUOp *buf = poly_uop_new_buffer(ctx, dev, 4, POLY_FLOAT32, 0);
  PolyUOp *shared = poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, buf, poly_arg_none());
  PolyUOp *stores[2];
  for (int i = 0; i < 2; i++) {
    PolyUOp *out = poly_uop_new_buffer(ctx, dev, 4, POLY_FLOAT32, i + 1);
    PolyUOp *value = poly_uop_alu2(ctx, i ? POLY_OP_ADD : POLY_OP_MUL, shared, buf);
    stores[i] = poly_uop_store_val(ctx, out, value);
  }
  PolyUOp *sink = poly_uop(ctx, POLY_OP_SINK, POLY_VOID, stores, 2, poly_arg_none());
  fail_device_walk = op;
  PolyUOp *result = poly_run_rangeify(ctx, sink, false);
  assert(fail_device_walk == POLY_OP_COUNT);
  assert(!result);
  assert(poly_run_rangeify(ctx, sink, false));
  poly_ctx_destroy(ctx);
}

static void check_tensor_device_failure(PolyOps op) {
  PolyCtx *ctx = poly_ctx_new();
  float initial = 2, actual = 0;
  PolyTensor *x = poly_tensor_empty(ctx, POLY_FLOAT32, (int64_t[]){1}, 1, POLY_DEVICE_INTERP);
  assert(x && !poly_buffer_write(ctx, poly_tensor_uop_physical(x), &initial, sizeof(initial)));
  PolyTensor *y = poly_tensor_alu1(ctx, POLY_OP_NEG, x);
  assert(y);
  PolyUOp *root = poly_tensor_uop_physical(y), *logical = poly_tensor_uop_logical(y);
  fail_device_walk = POLY_OP_NEG;
  if (op == POLY_OP_FUNCTION) {
    PolyTensor *out;
    int rc = poly_tensor_function(ctx, &y, 1, &logical, &root, 1, "id", true, false, false, &out);
    assert(rc == -1 && !out);
    assert(!poly_tensor_function(ctx, &y, 1, &logical, &root, 1, "id", true, false, false, &out));
    assert(poly_tensor_uop_physical(out)->src[0]->src[1] == root);
    poly_tensor_release(out);
  } else if (op == POLY_OP_COPY) {
    assert(!poly_tensor_to_device(ctx, y, POLY_DEVICE_INTERP));
    PolyTensor *same = poly_tensor_to_device(ctx, y, POLY_DEVICE_INTERP);
    assert(same == y);
    poly_tensor_release(same);
  } else if (op == POLY_OP_MSTACK) {
    const char *names[] = {"CPU", "CPU:1"};
    PolyUOp *device = poly_device_uop_from_names(ctx, names, 2);
    PolyUOp *copy = poly_uop_copy_to_device(ctx, root, device);
    assert(!poly_apply_multi_pm(ctx, copy));
    PolyUOp *stack = poly_apply_multi_pm(ctx, copy);
    assert(stack && stack->op == POLY_OP_MSTACK && stack->n_src == 2);
    assert(poly_uop_device_uop_cached(ctx, stack, NULL) == device);
  } else {
    assert(poly_tensor_read(ctx, y, &actual, sizeof(actual)) == -1 && actual == 0);
    assert(!poly_tensor_read(ctx, y, &actual, sizeof(actual)) && actual == -2);
  }
  assert(fail_device_walk == POLY_OP_COUNT);
  poly_tensor_release(y);
  poly_tensor_release(x);
  poly_ctx_destroy(ctx);
}

int main(int argc, char **argv) {
  if (argc > 1 && strcmp(argv[1], "--fallback") == 0) {
    check_disabled();
    check_independent_fallback();
    check_execution_fallback();
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "--scatter-admission") == 0) {
    check_scatter_admission();
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "--admission") == 0) {
    check_mask_admission();
    check_data_generated_masks();
    check_views();
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "--instrumentation") == 0) {
    check_borrowed_instrumentation();
    return 0;
  }
  check_traversal_allocations();
  check_device_query_allocations();
  check_residency_device_failure();
  check_stack_device_failure();
  check_index_device_failure();
  check_rangeify_device_failure(POLY_OP_NEG);
  check_rangeify_device_failure(POLY_OP_SINK);
  check_gradient_device_failure(POLY_OP_PARAM);
  check_gradient_device_failure(POLY_OP_FUNCTION);
  check_gradient_device_failure(POLY_OP_COPY);
  check_tensor_device_failure(POLY_OP_FUNCTION);
  check_tensor_device_failure(POLY_OP_COPY);
  check_tensor_device_failure(POLY_OP_MSTACK);
  check_tensor_device_failure(POLY_OP_BUFFER);
  check_realize_device_failure(POLY_OP_NEG);
  check_realize_device_failure(POLY_OP_AFTER);
  check_callify_device_failure(POLY_OP_NEG);
  check_callify_device_failure(POLY_OP_AFTER);
  /* Optional proof limits do not constrain ordinary arbitrary-precision math. */
  PolyInt one = {0}, large = {0}, rejected = {0};
  assert(poly_int_from_i64(&one, 1));
  assert(poly_int_shl(&large, &one, 2048) && large.n_limbs == 65);
  PolyCompilerQuery bounded = {0};
  poly_active_compiler_query = &bounded;
  assert(!poly_int_shl(&rejected, &one, 2048) && bounded.failed);
  poly_active_compiler_query = NULL;
  poly_int_free(&rejected);
  poly_int_free(&large);
  poly_int_free(&one);
  int failures = 0;
  for (int computed = 0; computed < 3; computed++) {
    PolyCtx *ctx = poly_ctx_new();
    assert(ctx);
    PolyUOp *device = poly_uop(ctx, POLY_OP_DEVICE, POLY_VOID, NULL, 0, poly_arg_str("CPU"));
    PolyUOp *data =
        poly_uop_new_buffer(ctx, device, 38178, computed == 2 ? POLY_INT32 : POLY_FLOAT64, 0);
    PolyUOp *indices = poly_uop_new_buffer(ctx, device, 38178, POLY_INT64, 1);
    if (computed == 1) data = poly_uop_add(ctx, data, poly_uop_const_like_int(ctx, data, 3));
    if (computed == 2)
      data = poly_uop2(
          ctx, POLY_OP_CDIV, POLY_INT32, data, poly_uop_const_like_int(ctx, data, 2),
          poly_arg_none()
      );
    PolyUOp *gather = poly_uop_gather_dim(ctx, data, 0, indices);
    PolyUOp *red = find_reduction(ctx, gather);
    PolyErrorScope scope;
    poly_error_begin(ctx, &scope, "caller");
    poly_error_set(ctx, "CALLER_ERROR", "test", "private proof must preserve this");
    poly_error_end(ctx, &scope, -1);

    fail_at = -1;
    allocations = 0;
    check_query(ctx, red, true);
    int count = allocations;
    assert(count > 37);
    PolyCompilerQuery outer = {.steps_left = 17, .nodes_left = 7};
    poly_active_compiler_query = &outer;
    assert(!poly_gather_collapse_proven(ctx, red, 4096, 100000));
    assert(poly_active_compiler_query == &outer && !outer.failed);
    assert(allocations == count && outer.steps_left == 17 && outer.nodes_left == 7);
    poly_active_compiler_query = NULL;
    for (int i = 0; i < count; i++) {
      fail_at = i;
      allocations = 0;
      check_query(ctx, red, false);
      assert(allocations > i);
    }
    failures += count;
    fail_at = -1;
    allocations = 0;
    check_query(ctx, red, true);
    /* Cold matcher slots and partially built descriptors are rolled back too. */
    assert(allocations == count);

    if (!computed) {
      bool proved = false;
      size_t budget;
      for (budget = 0; budget <= 4096; budget++) {
        proved = poly_gather_collapse_proven(ctx, red, budget, 100000);
        assert(!poly_active_compiler_query);
        if (proved) break;
      }
      assert(proved && budget > 0);
      printf("gather query: node budget needs %zu\n", budget);
      for (budget = 0; budget <= 100000; budget++) {
        proved = poly_gather_collapse_proven(ctx, red, 4096, budget);
        assert(!poly_active_compiler_query);
        if (proved) break;
      }
      assert(proved && budget > 0);
      printf("gather query: rewrite budget needs %zu\n", budget);
    }
    /* Failure in the optional proof must leave the scheduler's old split,
     * not fail the live compilation or partially publish the unsplit graph. */
    fail_at = 0;
    allocations = 0;
    PolyUOp *fallback = poly_apply_earliest_rewrites(ctx, poly_uop_sink1(ctx, gather));
    assert(fallback && allocations > 0);
    fail_at = -1;
    assert(count_partials(ctx, fallback) == 1);
    poly_ctx_destroy(ctx);
    printf("gather query: %d allocation failures, computed=%d, retry passed\n", count, computed);
    fflush(stdout);
  }
  /* Schedule live admission cases only after fault injection, so the first
   * private proof also exercises construction of cold matcher caches. */
  check_mask_admission();
  check_data_generated_masks();
  check_views();
  check_scatter_admission();
  check_disabled();
  check_independent_fallback();
  check_execution_fallback();
  printf("gather query: %d allocation failures rejected with caller state preserved\n", failures);
  return 0;
}
