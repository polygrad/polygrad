/* Current Tinygrad CALL/END/AFTER schedule linearizer. */

#include "schedule/schedule.h"
#include "codegen/simplify.h"
#include "ctx.h"
#include "error.h"
#include "device.h"
#include "engine/jit.h"
#include "hashmap.h"
#include "mixin/elementwise.h"
#include "mixin/movement.h"
#include "uop/upat.h"
#include "uop/ops.h"
#include "schedule/memory.h"
#include "schedule/rangeify.h"
#include "utils.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Tinygrad codegen.create_schedule. CALLs execute. AFTER states participate
 * in dependency ordering but are never emitted to LINEAR. */
typedef struct {
  PolyUOp *uop;
  int in_degree;
  int *children;
  int n_children, cap_children;
  int first_writer, n_writers;
} ScheduleNode;

typedef struct {
  PolyUOp *after, *kernel, *state;
} ScheduleRead;

typedef struct {
  PolyCtx *ctx;
  ScheduleNode *nodes;
  int n_nodes, cap_nodes;
  PolyMap *index, *writes; /* Node indices by UOp and by superseded state. */
  PolyUOp **writers;
  int n_writers, cap_writers;
  ScheduleRead *reads;
  int n_reads, cap_reads;
} ScheduleContext;

static PolyUOp *unwrap_src(PolyUOp *u) {
  while (u && u->n_src > 0 && u->op != POLY_OP_AFTER && u->op != POLY_OP_BUFFER &&
         u->op != POLY_OP_PARAM && u->op != POLY_OP_MSELECT && u->op != POLY_OP_MSTACK)
    u = u->src[0];
  return u;
}

/* C vector growth for the temporary Python lists in create_schedule. */
static bool append_uop(PolyUOp ***items, int *count, int *cap, PolyUOp *u) {
  if (*count >= *cap) {
    int next = *cap ? *cap * 2 : 4;
    PolyUOp **grown = realloc(*items, (size_t)next * sizeof(*grown));
    if (!grown) return false;
    *items = grown;
    *cap = next;
  }
  (*items)[(*count)++] = u;
  return true;
}

/* C index for current Tinygrad create_schedule's UOp-keyed maps. */
static int node_index(ScheduleContext *sctx, PolyUOp *kernel) {
  void *found = poly_map_get(sctx->index, poly_ptr_hash(kernel), kernel, poly_ptr_eq);
  if (found) return (int)((intptr_t)found - 1);
  if (sctx->n_nodes >= sctx->cap_nodes) {
    int next = sctx->cap_nodes ? sctx->cap_nodes * 2 : 8;
    ScheduleNode *grown = realloc(sctx->nodes, (size_t)next * sizeof(*grown));
    if (!grown) return -1;
    sctx->nodes = grown;
    sctx->cap_nodes = next;
  }
  int idx = sctx->n_nodes++;
  sctx->nodes[idx] = (ScheduleNode){.uop = kernel};
  if (!poly_map_try_set(
          sctx->index, poly_ptr_hash(kernel), kernel, (void *)(intptr_t)(idx + 1), poly_ptr_eq
      ))
    return -1;
  return idx;
}

/* C implementation of children[from].append(to) and in_degree[to] += 1. */
static bool add_edge(ScheduleContext *sctx, PolyUOp *from, PolyUOp *to) {
  int from_idx = node_index(sctx, from), to_idx = node_index(sctx, to);
  if (from_idx < 0 || to_idx < 0) return false;
  ScheduleNode *producer = &sctx->nodes[from_idx];
  if (producer->n_children >= producer->cap_children) {
    int next = producer->cap_children ? producer->cap_children * 2 : 4;
    int *grown = realloc(producer->children, (size_t)next * sizeof(*grown));
    if (!grown) return false;
    producer->children = grown;
    producer->cap_children = next;
  }
  producer->children[producer->n_children++] = to_idx;
  sctx->nodes[to_idx].in_degree++;
  return true;
}

/* Append one temporary reads tuple during create_schedule. */
static bool append_read(ScheduleContext *sctx, ScheduleRead read) {
  if (sctx->n_reads >= sctx->cap_reads) {
    int next = sctx->cap_reads ? sctx->cap_reads * 2 : 16;
    ScheduleRead *grown = realloc(sctx->reads, (size_t)next * sizeof(*grown));
    if (!grown) return false;
    sctx->reads = grown;
    sctx->cap_reads = next;
  }
  sctx->reads[sctx->n_reads++] = read;
  return true;
}

static bool read_states(ScheduleContext *s, PolyUOp *after, PolyUOp *kernel, PolyUOp *arg) {
  PolyUOp *u = unwrap_src(arg);
  if (!u) return false;
  if (u->op == POLY_OP_CONST || poly_uop_is_bound_var(u)) return true;
  if (u->op == POLY_OP_MSELECT || u->op == POLY_OP_MSTACK) {
    for (int i = 0; i < u->n_src; i++)
      if (!read_states(s, after, kernel, u->src[i])) return false;
    return true;
  }
  if (u->op != POLY_OP_AFTER && u->op != POLY_OP_BUFFER && u->op != POLY_OP_PARAM) return false;
  return append_read(s, (ScheduleRead){after, kernel, u});
}

/* Exactly one AFTER may supersede a given state. A later write can also
 * name its predecessor in a same-buffer CALL argument. */
static int successor(ScheduleContext *s, PolyUOp *state) {
  return (int)(intptr_t)poly_map_get(s->writes, poly_ptr_hash(state), state, poly_ptr_eq) - 1;
}

static bool collect_after(ScheduleContext *s, PolyUOp *after) {
  if (!after->n_src || poly_uop_is_bound_var(after)) return true;
  int first = s->n_reads, idx = node_index(s, after);
  if (idx < 0) return false;
  for (int i = 1; i < after->n_src; i++) {
    PolyUOp *k = after->src[i];
    if (k->op == POLY_OP_AFTER || k->op == POLY_OP_STORE) continue;
    PolyUOp *call = k->op == POLY_OP_END && k->n_src ? k->src[0] : k;
    if (call->op != POLY_OP_CALL) return false;
    for (int j = 1; j < call->n_src; j++)
      if (!read_states(s, after, k, call->src[j])) return false;
  }

  PolyUOp *prev = unwrap_src(after->src[0]), *base = poly_uop_storage_base(after);
  if (!prev || !base) return false;
  if (successor(s, prev) >= 0) {
    for (int i = first; i < s->n_reads; i++) {
      PolyUOp *st = s->reads[i].state;
      if (poly_uop_storage_base(st) == base && successor(s, st) < 0) {
        prev = st;
        break;
      }
    }
    if (successor(s, prev) >= 0) {
      if (s->ctx->error_scope)
        poly_error_set(
            s->ctx, "ASSIGN_CONFLICT", "schedule", "sibling AFTERs detected in assign graph"
        );
      return false;
    }
  }
  if (!poly_map_try_set(
          s->writes, poly_ptr_hash(prev), prev, (void *)(intptr_t)(idx + 1), poly_ptr_eq
      ))
    return false;
  if (prev->op == POLY_OP_AFTER && !add_edge(s, prev, after)) return false;
  for (int i = 1; i < after->n_src; i++)
    if (after->src[i]->op == POLY_OP_AFTER && !add_edge(s, after->src[i], after)) return false;

  /* A kernel already contributing to an earlier state on this storage is
   * an ordering dependency, not a second write. */
  s->nodes[idx].first_writer = s->n_writers;
  for (int i = 1; i < after->n_src; i++) {
    PolyUOp *k = after->src[i];
    if (k->op != POLY_OP_CALL && k->op != POLY_OP_END) continue;
    int ki = node_index(s, k);
    if (ki < 0) return false;
    ScheduleNode *kernel = &s->nodes[ki];
    bool writes = true;
    for (int j = 0; j < kernel->n_children; j++)
      if (poly_uop_storage_base(s->nodes[kernel->children[j]].uop) == base) writes = false;
    if (writes && !append_uop(&s->writers, &s->n_writers, &s->cap_writers, k)) return false;
    if (!add_edge(s, k, after)) return false;
    for (int j = 1; j < after->n_src; j++)
      if (after->src[j]->op == POLY_OP_AFTER && !add_edge(s, after->src[j], k)) return false;
  }
  s->nodes[idx].n_writers = s->n_writers - s->nodes[idx].first_writer;
  for (int i = first; i < s->n_reads; i++) {
    ScheduleRead *r = &s->reads[i];
    if (r->state->op == POLY_OP_AFTER && !add_edge(s, r->state, r->kernel)) return false;
  }
  return true;
}

/* Every reader of S precedes the kernels that supersede S. If the reader
 * also needs the new value, dropping this edge would silently read it twice. */
static bool add_war_edges(ScheduleContext *s) {
  for (int i = 0; i < s->n_reads; i++) {
    ScheduleRead *r = &s->reads[i];
    int idx = successor(s, r->state);
    if (idx < 0 || s->nodes[idx].uop == r->after) continue;
    int first = s->nodes[idx].first_writer, end = first + s->nodes[idx].n_writers;
    for (int j = first; j < end; j++)
      if (s->writers[j] != r->kernel && !add_edge(s, r->kernel, s->writers[j])) return false;
  }
  return true;
}

/* Current Tinygrad create_schedule linearization: normalize one queued kernel
 * into its resolved CALL occurrence and append it to LINEAR.src. */
static bool append_linear_call(
    PolyCtx *ctx,
    PolyUOp *kernel,
    PolyUOp ***calls,
    int *n_calls,
    int *cap_calls
) {
  if (kernel->op == POLY_OP_LINEAR) {
    for (int i = 0; i < kernel->n_src; i++)
      if (!append_uop(calls, n_calls, cap_calls, kernel->src[i])) return false;
    return true;
  }
  PolyUOp *call = kernel->op == POLY_OP_END && kernel->n_src > 0 ? kernel->src[0] : kernel;
  if (!call || call->op != POLY_OP_CALL || call->n_src < 1) return false;

  PolyUOp **src = malloc((size_t)call->n_src * sizeof(*src));
  if (!src) return false;
  int n_src = 1;
  src[0] = call->src[0];
  for (int i = 1; i < call->n_src; i++) {
    if (poly_uop_is_bound_var(call->src[i])) continue;
    src[n_src] = poly_uop_buf_uop(ctx, unwrap_src(call->src[i]));
    if (!src[n_src]) {
      free(src);
      return false;
    }
    n_src++;
  }
  PolyUOp *resolved = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, src, n_src, poly_arg_none());
  free(src);
  return resolved && append_uop(calls, n_calls, cap_calls, resolved);
}

/* Free only create_schedule's temporary C collections. */
static void schedule_context_destroy(ScheduleContext *sctx) {
  for (int i = 0; i < sctx->n_nodes; i++)
    free(sctx->nodes[i].children);
  free(sctx->nodes);
  free(sctx->writers);
  if (sctx->writes) poly_map_destroy(sctx->writes);
  free(sctx->reads);
  if (sctx->index) poly_map_destroy(sctx->index);
}

/* Tinygrad codegen/__init__.py:create_schedule. */
PolyUOp *poly_create_schedule(PolyCtx *ctx, PolyUOp *kernel_graph) {
  if (!ctx || !kernel_graph || kernel_graph->op != POLY_OP_SINK) return NULL;
  ScheduleContext sctx = {
      .ctx = ctx, .index = poly_map_try_new(64), .writes = poly_map_try_new(32)};
  if (!sctx.index || !sctx.writes) {
    schedule_context_destroy(&sctx);
    return NULL;
  }

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, kernel_graph, &n_topo, NULL, false);
  if (!topo) goto fail;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op == POLY_OP_AFTER && !collect_after(&sctx, topo[i])) goto fail;
  }
  if (!add_war_edges(&sctx)) goto fail;

  int *queue = sctx.n_nodes > 0 ? malloc((size_t)sctx.n_nodes * sizeof(*queue)) : NULL;
  if (sctx.n_nodes > 0 && !queue) goto fail;
  int qhead = 0, qtail = 0;
  for (int i = 0; i < sctx.n_nodes; i++)
    if (sctx.nodes[i].in_degree == 0) queue[qtail++] = i;

  PolyUOp **calls = NULL;
  int n_calls = 0, cap_calls = 0, n_ordered = 0;
  while (qhead < qtail) {
    int idx = queue[qhead++];
    ScheduleNode *kernel = &sctx.nodes[idx];
    n_ordered++;
    if (kernel->uop->op != POLY_OP_AFTER &&
        !append_linear_call(ctx, kernel->uop, &calls, &n_calls, &cap_calls)) {
      free(queue);
      free(calls);
      goto fail;
    }
    for (int i = 0; i < kernel->n_children; i++) {
      int child = kernel->children[i];
      if (--sctx.nodes[child].in_degree == 0) queue[qtail++] = child;
    }
  }
  free(queue);
  if (n_ordered != sctx.n_nodes) {
    if (ctx->error_scope)
      poly_error_set(ctx, "ASSIGN_CYCLE", "schedule", "cycle detected in assign graph");
    free(calls);
    goto fail;
  }

  PolyUOp *linear = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, n_calls, poly_arg_none());
  free(calls);
  poly_uop_toposort_free(topo);
  schedule_context_destroy(&sctx);
  return linear;

fail:
  poly_uop_toposort_free(topo);
  schedule_context_destroy(&sctx);
  return NULL;
}

typedef struct {
  uint8_t digest[32];
  /* Host callbacks/auxiliary objects have no portable content identity. */
  PolyUOp *fallback;
} ScheduleKey;

static bool schedule_key_equal(const void *a, const void *b) {
  const ScheduleKey *x = a, *y = b;
  return x->fallback || y->fallback ? x->fallback == y->fallback
                                    : !memcmp(x->digest, y->digest, sizeof(x->digest));
}

/* Rectangles in the same dense coordinates are disjoint if one
 * axis separates them. A view with repeated elements is not a proof. */
static bool disjoint_slice(PolyCtx *ctx, PolyUOp *read, PolyUOp *write) {
  if (read->op != POLY_OP_SHRINK || read->n_src != 3 || write->n_src != 2 ||
      write->src[1]->op != POLY_OP_STORE || write->src[1]->n_src < 2)
    return false;
  PolyUOp *dst = write->src[1]->src[0], *base = read->src[0];
  if (dst->op != POLY_OP_SHRINK || dst->n_src != 3 || dst->src[0] != base || base != write->src[0])
    return false;
  while (base->op == POLY_OP_RESHAPE)
    base = base->src[0];
  if (base->op != POLY_OP_PARAM && base->op != POLY_OP_BUFFER) return false;
  PolyUOp *a[POLY_MAX_DIMS], *b[POLY_MAX_DIMS], *na[POLY_MAX_DIMS], *nb[POLY_MAX_DIMS];
  int n = poly_uop_as_shape(ctx, read->src[1], a, POLY_MAX_DIMS);
  if (n <= 0 || poly_uop_as_shape(ctx, dst->src[1], b, POLY_MAX_DIMS) != n ||
      poly_uop_as_shape(ctx, read->src[2], na, POLY_MAX_DIMS) != n ||
      poly_uop_as_shape(ctx, dst->src[2], nb, POLY_MAX_DIMS) != n)
    return false;
  for (int i = 0; i < n; i++) {
    int64_t x, y, w, h;
    if (!poly_uop_const_i64(a[i], &x) && !poly_uop_const_i64(b[i], &y) &&
        !poly_uop_const_i64(na[i], &w) && !poly_uop_const_i64(nb[i], &h) && x >= 0 && y >= 0 &&
        w >= 0 && h >= 0 && (x - y >= h || y - x >= w))
      return true;
  }
  return false;
}

/* PG-DIV-125: a fused consumer can need both sides of one assignment.
 * On a cycle only, cut its old operand at the join and let ordinary
 * rangeification put that read before the write. Never stage a target. */
static PolyUOp *stage_crossing_reads(PolyCtx *ctx, PolyUOp *sink) {
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, sink, &n, NULL, false);
  if (!topo) return NULL;
  PolyUOp *out = NULL;
  PolyUOp **cuts = calloc((size_t)n, sizeof(*cuts));
  PolyMap *path = poly_map_try_new((size_t)n);
  if (!cuts || !path) goto done;
  for (int i = 0; i < n; i++) {
    PolyUOp *write = topo[i];
    if (write->op != POLY_OP_AFTER || write->n_src < 2 || poly_uop_is_bound_var(write)) continue;
    PolyUOp *prev = poly_uop_base(write->src[0]);
    /* One forward pass per write. A completed effect is a new state,
     * so its own reads of the old value need no further staging. */
    poly_map_clear(path);
    enum { OLD = 1, NEW = 2, SEPARATE = 4 };
    for (int j = 0; j < n; j++) {
      PolyUOp *u = topo[j];
      uintptr_t states = 0;
      uintptr_t input[3] = {0};
      for (int k = u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION; k < u->n_src; k++) {
        PolyUOp *src = u->src[k];
        uintptr_t state = (uintptr_t)poly_map_get(path, poly_ptr_hash(src), src, poly_ptr_eq);
        if (k < 3) input[k] = state;
        states |= state;
      }
      if (u == prev)
        states = OLD;
      else if (u == write)
        states = NEW;
      else if (u->op == POLY_OP_AFTER)
        states &= NEW;
      else if (states == OLD && disjoint_slice(ctx, u, write))
        states = SEPARATE;
      else if ((states & NEW) && states != NEW && poly_opset_has(POLY_GROUP_ALU, u->op)) {
        PolyUOp *arg[3], *op = cuts[j] ? cuts[j] : u;
        if (op->n_src > 3) goto done;
        for (int k = 0; k < op->n_src; k++) {
          PolyUOp *s = arg[k] = op->src[k];
          if (input[k] & NEW) continue;
          /* A disjoint read may name the new state without another kernel. */
          if (input[k] == SEPARATE) {
            if (poly_uop_substitute_many_walk(ctx, &s, 1, write->src, &write, 1, &arg[k]))
              goto done;
          } else if (input[k] & OLD)
            arg[k] = poly_uop1(ctx, POLY_OP_CONTIGUOUS, s->dtype, s, poly_arg_none());
          if (!arg[k]) goto done;
        }
        if (!(cuts[j] = poly_uop_replace_src(ctx, op, arg))) goto done;
        states = NEW;
      }
      if (states && !poly_map_try_set(path, poly_ptr_hash(u), u, (void *)states, poly_ptr_eq))
        goto done;
    }
  }
  /* Rebuild parents before their inputs, including nested joins. */
  out = sink;
  for (int i = n - 1; i >= 0; i--)
    if (cuts[i] && poly_uop_substitute_many(ctx, &out, 1, &topo[i], &cuts[i], 1, &out)) {
      out = NULL;
      break;
    }
done:
  free(cuts);
  if (path) poly_map_destroy(path);
  poly_uop_toposort_free(topo);
  return out != sink ? out : NULL;
}

/* Current Tinygrad schedule/__init__.py:116-145. KernelInfo-backed SINKs are
 * already compiler kernels; every other SINK is recursively scheduled. */
static PolyUOp *lower_sink_to_linear(
    PolyCtx *ctx,
    PolyUOp *function,
    const PolyBindings *bindings
) {
  (void)bindings;
  if (!ctx || !function || function->op != POLY_OP_SINK ||
      function->arg.kind == POLY_ARG_KERNEL_INFO)
    return NULL;
  bool use_cache = poly_getenv_flag_default("SCACHE", true);
  ScheduleKey key = {0};
  uint32_t hash = 0;
  if (use_cache) {
    const uint8_t *digest = poly_uop_digest(ctx, function);
    if (digest) {
      memcpy(key.digest, digest, sizeof(key.digest));
      memcpy(&hash, digest, sizeof(hash));
    } else {
      key.fallback = function;
      hash = poly_ptr_hash(function);
    }
  }
  PolyUOp *linear =
      use_cache ? poly_map_get(ctx->schedule_cache, hash, &key, schedule_key_equal) : NULL;
  if (linear) return linear;
  PolyErrorScope attempt;
  poly_error_begin(ctx, &attempt, "schedule");
  PolyUOp *kernel_graph = poly_get_kernel_graph(ctx, function);
  linear = kernel_graph ? poly_create_schedule(ctx, kernel_graph) : NULL;
  if (!linear && attempt.has_error && !strcmp(attempt.diagnostic.code, "ASSIGN_CYCLE")) {
    PolyUOp *staged = stage_crossing_reads(ctx, function);
    if (staged && (kernel_graph = poly_get_kernel_graph(ctx, staged)))
      linear = poly_create_schedule(ctx, kernel_graph);
  }
  poly_error_finish_attempt(ctx, &attempt, !linear && attempt.previous);
  if (linear && use_cache) {
    ScheduleKey *owned = malloc(sizeof(*owned));
    if (owned) {
      *owned = key;
      if (key.fallback && poly_uop_retain(ctx, key.fallback) != 0)
        free(owned);
      else if (poly_uop_retain(ctx, linear) != 0) {
        if (key.fallback) poly_uop_release(ctx, key.fallback);
        free(owned);
      } else
        poly_map_set(ctx->schedule_cache, hash, owned, linear, schedule_key_equal);
    }
  }
  return linear;
}

/* Current Tinygrad schedule/__init__.py:143-145 pm_schedule. */
static PolyPatternMatcher *pm_schedule(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyRule rules[] = {{poly_upat_op(POLY_OP_SINK, NULL, 0, "function"), lower_sink_to_linear}};
  pm = poly_pm_thread_cache(poly_pm_new(rules, 1));
  return pm;
}

/* C rebuild mechanics for current graph_rewrite/substitute operations. */
static PolyUOp *rebuild_uop(PolyCtx *ctx, PolyUOp *u, PolyUOp **src) {
  if (u->tag || u->tag_arg.kind != POLY_ARG_NONE)
    return poly_uop_tagged_arg(
        ctx, u->op, poly_uop_rebuild_dtype(u, src), src, u->n_src, u->arg, u->tag, u->tag_arg
    );
  return poly_uop(ctx, u->op, poly_uop_rebuild_dtype(u, src), src, u->n_src, u->arg);
}

/* Current Tinygrad schedule/__init__.py:create_new_buffer. */
static PolyUOp *create_new_buffer(PolyCtx *ctx, PolyUOp *buffer) {
  if (!ctx || !buffer || buffer->op != POLY_OP_BUFFER || buffer->n_src != 1 ||
      buffer->arg.kind != POLY_ARG_PARAM || !buffer->arg.param ||
      buffer->arg.param->addrspace != POLY_ADDR_GLOBAL)
    return NULL;
  int64_t size = poly_uop_max_numel(ctx, buffer);
  if (size < 0) return NULL;
  PolyUOp *device = poly_uop_device_uop_cached(ctx, buffer, NULL);
  return device
             ? poly_uop_new_buffer(ctx, device, size, buffer->dtype, poly_ctx_next_unique_id(ctx))
             : NULL;
}

static bool is_buffer_template(PolyUOp *u) {
  return u && u->op == POLY_OP_BUFFER && u->n_src == 1 && u->arg.kind == POLY_ARG_PARAM &&
         u->arg.param && u->arg.param->addrspace == POLY_ADDR_GLOBAL;
}

static bool param_slot(PolyUOp *u, int64_t *slot) {
  if (!u || u->op != POLY_OP_PARAM) return false;
  if (u->arg.kind == POLY_ARG_PARAM && u->arg.param && u->arg.param->slot >= 0) {
    *slot = u->arg.param->slot;
    return true;
  }
  if (u->arg.kind == POLY_ARG_INT && u->arg.i >= 0) {
    *slot = u->arg.i;
    return true;
  }
  return false;
}

/* Current pm_post_sched_cache: resolve positional PARAMs and allocate one
 * concrete BUFFER per template BUFFER across the complete inner LINEAR. */
static PolyUOp *resolve_schedule_arg(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyUOp **args,
    int n_args,
    PolyMap *buffers,
    PolyMap *memo
) {
  PolyUOp *cached = poly_map_get(memo, poly_ptr_hash(u), u, poly_ptr_eq);
  if (cached) return cached;

  PolyUOp *ret = u;
  /* Keep Python's full slot value until bounds checking; narrowing first
   * can turn an invalid slot into a valid argument or a negative index. */
  int64_t slot = -1;
  if (param_slot(u, &slot)) {
    ret = slot < n_args ? args[slot] : NULL;
  } else if (is_buffer_template(u)) {
    ret = poly_map_get(buffers, poly_ptr_hash(u), u, poly_ptr_eq);
    if (!ret) {
      ret = create_new_buffer(ctx, u);
      if (ret) poly_map_set(buffers, poly_ptr_hash(u), u, ret, poly_ptr_eq);
    }
  } else if (u->n_src > 0) {
    PolyUOp *src_stack[16];
    PolyUOp **src = u->n_src > 16 ? malloc((size_t)u->n_src * sizeof(*src)) : src_stack;
    if (!src) return NULL;
    bool changed = false;
    int first = (u->op == POLY_OP_CALL || u->op == POLY_OP_FUNCTION) ? 1 : 0;
    if (first) src[0] = u->src[0];
    for (int i = first; i < u->n_src; i++) {
      src[i] = resolve_schedule_arg(ctx, u->src[i], args, n_args, buffers, memo);
      if (!src[i]) {
        if (src != src_stack) free(src);
        return NULL;
      }
      changed |= src[i] != u->src[i];
    }
    if (changed) ret = rebuild_uop(ctx, u, src);
    if (src != src_stack) free(src);
  }
  if (ret) poly_map_set(memo, poly_ptr_hash(u), u, ret, poly_ptr_eq);
  return ret;
}

typedef struct {
  int slot;
  PolyUOp *value;
} LinearBind;

static bool append_bind(LinearBind **binds, int *count, int *capacity, int slot, PolyUOp *value) {
  for (int i = 0; i < *count; i++) {
    if ((*binds)[i].slot != slot) continue;
    (*binds)[i].value = value;
    return true;
  }
  if (*count >= *capacity) {
    int next = *capacity ? *capacity * 2 : 8;
    LinearBind *grown = realloc(*binds, (size_t)next * sizeof(*grown));
    if (!grown) return false;
    *binds = grown;
    *capacity = next;
  }
  (*binds)[(*count)++] = (LinearBind){slot, value};
  return true;
}

static PolyUOp *bind_value(PolyCtx *ctx, PolyUOp *bound) {
  if (bound && bound->op == POLY_OP_EXTERN && poly_uop_is_variable(bound)) return bound;
  if (!poly_uop_is_bound_var(bound)) return NULL;
  PolyUOp *variable = poly_uop_unbind_var(bound);
  if (variable->op == POLY_OP_PARAM) return variable;
  return poly_uop(
      ctx, POLY_OP_PARAM, variable->dtype, variable->src, variable->n_src, variable->arg
  );
}

static int bind_slot(PolyUOp *u, LinearBind *binds, int n_binds) {
  const char *expr = poly_uop_is_alu_param(u) ? poly_uop_expr(u) : NULL;
  if (!expr) return -1;
  for (int i = 0; i < n_binds; i++) {
    char expected[32];
    snprintf(expected, sizeof(expected), "p%d", binds[i].slot);
    if (strcmp(expr, expected) == 0) return i;
  }
  return -1;
}

/* Current resolve_linear_call.apply_binds substitutes scalar PARAMs inside
 * each non-nested CALL source while CALL bodies remain lexical scopes. */
static PolyUOp *apply_binds(PolyCtx *ctx, PolyUOp *call, LinearBind *binds, int n_binds) {
  if (n_binds == 0) return call;
  PolyUOp **from = NULL, **to = NULL;
  int n_sub = 0, cap = 0;
  for (int i = 0; i < call->n_src; i++) {
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, call->src[i], &n_topo, NULL, false);
    if (!topo) goto fail;
    for (int j = 0; j < n_topo; j++) {
      int found = bind_slot(topo[j], binds, n_binds);
      if (found < 0) continue;
      bool present = false;
      for (int k = 0; k < n_sub; k++)
        present |= from[k] == topo[j];
      if (present) continue;
      if (n_sub >= cap) {
        int next = cap ? cap * 2 : 8;
        PolyUOp **grown_from = realloc(from, (size_t)next * sizeof(*grown_from));
        if (!grown_from) {
          poly_uop_toposort_free(topo);
          goto fail;
        }
        from = grown_from;
        PolyUOp **grown_to = realloc(to, (size_t)next * sizeof(*grown_to));
        if (!grown_to) {
          poly_uop_toposort_free(topo);
          goto fail;
        }
        to = grown_to;
        cap = next;
      }
      from[n_sub] = topo[j];
      to[n_sub++] = binds[found].value;
    }
    poly_uop_toposort_free(topo);
  }
  PolyUOp *ret = call;
  if (n_sub) {
    PolyUOp **src = malloc(((size_t)call->n_src + n_sub) * sizeof(*src));
    if (!src) goto fail;
    int count = call->n_src;
    /* In an unlinked graph the caller provides these scalars at run time.
     * Keep each EXTERN on the CALL, outside its kernel's lexical scope. */
    for (int j = 0; j < n_sub; j++)
      if (to[j]->op == POLY_OP_EXTERN) {
        src[count++] = to[j];
        to[j] = poly_uop_param(ctx, to[j]->arg.param->slot, to[j]);
        if (!to[j]) {
          free(src);
          goto fail;
        }
      }
    for (int i = 0; i < call->n_src; i++) {
      if (poly_uop_substitute_many(ctx, &call->src[i], 1, from, to, n_sub, &src[i])) {
        free(src);
        goto fail;
      }
    }
    ret = poly_uop_tagged_arg(
        ctx, call->op, call->dtype, src, count, call->arg, call->tag, call->tag_arg
    );
    free(src);
  }
  free(from);
  free(to);
  return ret;

fail:
  free(from);
  free(to);
  return NULL;
}

/* Current Tinygrad schedule/__init__.py:100-110 resolve_linear_call. */
static PolyUOp *resolve_linear_call(
    PolyCtx *ctx,
    PolyUOp *linear_call,
    LinearBind *outer_binds,
    int n_outer_binds
) {
  if (!ctx || !linear_call || linear_call->op != POLY_OP_CALL || linear_call->n_src < 1 ||
      linear_call->src[0]->op != POLY_OP_LINEAR)
    return NULL;

  PolyMap *buffers = poly_map_new(32), *memo = poly_map_new(128);
  if (!buffers || !memo) {
    if (buffers) poly_map_destroy(buffers);
    if (memo) poly_map_destroy(memo);
    return NULL;
  }
  PolyUOp *linear = resolve_schedule_arg(
      ctx, linear_call->src[0], linear_call->n_src > 1 ? &linear_call->src[1] : NULL,
      linear_call->n_src - 1, buffers, memo
  );
  poly_map_destroy(buffers);
  poly_map_destroy(memo);
  if (!linear || linear->op != POLY_OP_LINEAR) return NULL;

  LinearBind *binds = NULL;
  int n_binds = 0, cap_binds = 0;
  for (int i = 0; i < n_outer_binds; i++)
    if (!append_bind(&binds, &n_binds, &cap_binds, outer_binds[i].slot, outer_binds[i].value))
      goto fail;
  for (int i = 1; i < linear_call->n_src; i++) {
    PolyUOp *value = bind_value(ctx, linear_call->src[i]);
    if (value && !append_bind(&binds, &n_binds, &cap_binds, i - 1, value)) goto fail;
  }

  PolyUOp **calls = NULL;
  int n_calls = 0, cap_calls = 0;
  for (int i = 0; i < linear->n_src; i++) {
    PolyUOp *call = linear->src[i];
    if (!call) goto fail_calls;
    if (call->op == POLY_OP_CALL && call->n_src > 0 && call->src[0]->op == POLY_OP_LINEAR) {
      PolyUOp *nested = resolve_linear_call(ctx, call, binds, n_binds);
      if (!nested) goto fail_calls;
      for (int j = 0; j < nested->n_src; j++)
        if (!append_uop(&calls, &n_calls, &cap_calls, nested->src[j])) goto fail_calls;
    } else {
      PolyUOp *resolved = apply_binds(ctx, call, binds, n_binds);
      if (!resolved || !append_uop(&calls, &n_calls, &cap_calls, resolved)) goto fail_calls;
    }
  }
  PolyUOp *ret = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, n_calls, linear->arg);
  free(calls);
  free(binds);
  return ret;

fail_calls:
  free(calls);
fail:
  free(binds);
  return NULL;
}

static bool linear_var_eq(PolyUOp *a, PolyUOp *b) {
  const char *an = poly_uop_expr(a), *bn = poly_uop_expr(b);
  return a == b || (an && bn && strcmp(an, bn) == 0);
}

static bool append_var(PolyUOp ***vars, int *count, int *capacity, PolyUOp *var) {
  for (int i = 0; i < *count; i++)
    if (linear_var_eq((*vars)[i], var)) return true;
  if (*count >= *capacity) {
    int next = *capacity ? *capacity * 2 : 8;
    PolyUOp **grown = realloc(*vars, (size_t)next * sizeof(*grown));
    if (!grown) return false;
    *vars = grown;
    *capacity = next;
  }
  (*vars)[(*count)++] = var;
  return true;
}

static bool collect_used_vars(PolyCtx *ctx, PolyUOp *linear, PolyUOp ***vars_out, int *count_out) {
  PolyUOp **vars = NULL;
  int count = 0, capacity = 0;
  /* The union depends only on each immutable AST. Preserve the first
   * occurrence order for expressions shared by different kernels. */
  PolyMap *seen = linear->n_src > 1 ? poly_map_try_new(16) : NULL;
  if (linear->n_src > 1 && !seen) return false;
  for (int i = 0; i < linear->n_src; i++) {
    PolyUOp *call = linear->src[i];
    PolyUOp *ast = call->src[0];
    if (seen) {
      uint32_t hash = poly_ptr_hash(ast);
      if (poly_map_get(seen, hash, ast, poly_ptr_eq)) continue;
      if (!poly_map_try_set(seen, hash, ast, ast, poly_ptr_eq)) goto fail;
    }
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort_alloc(ctx, ast, &n_topo);
    if (!topo) goto fail;
    bool ok = true;
    for (int j = 0; j < n_topo; j++)
      if (poly_uop_is_alu_param(topo[j]) && !append_var(&vars, &count, &capacity, topo[j])) {
        ok = false;
        break;
      }
    poly_uop_toposort_free(topo);
    if (!ok) goto fail;
  }
  poly_map_destroy(seen);
  *vars_out = vars;
  *count_out = count;
  return true;
fail:
  poly_map_destroy(seen);
  free(vars);
  return false;
}

static bool collect_bindings(
    PolyCtx *ctx,
    PolyUOp *big_call,
    PolyUOp *linear,
    PolyVarBinding **bindings_out,
    int *count_out
) {
  /* EXTERNs are bound at link time. Only a bound scalar in this CALL
   * needs a search for the PARAMs left after scheduling. */
  int first = 1;
  while (first < big_call->n_src && !poly_uop_is_bound_var(big_call->src[first]))
    first++;
  if (first >= big_call->n_src) return true;
  PolyUOp **used_vars = NULL;
  int n_used_vars = 0;
  if (!collect_used_vars(ctx, linear, &used_vars, &n_used_vars)) return false;
  PolyVarBinding *bindings = n_used_vars ? calloc((size_t)n_used_vars, sizeof(*bindings)) : NULL;
  if (n_used_vars && !bindings) goto fail;
  int count = 0;
  for (int i = first; i < big_call->n_src; i++) {
    PolyUOp *bound = big_call->src[i];
    if (!poly_uop_is_bound_var(bound)) continue;
    PolyUOp *var = poly_uop_unbind_var(bound), *used = NULL;
    int64_t value;
    if (poly_uop_bind_value(bound, &value)) goto fail;
    for (int j = 0; j < n_used_vars; j++)
      if (linear_var_eq(used_vars[j], var)) {
        used = used_vars[j];
        break;
      }
    if (!used) continue;
    /* create_linear_with_vars preserves the value admitted by poly_uop_bind.
     * BIGINT remains outside the signed64 C binding API (PG-PARITY-028). */
    int existing = -1;
    for (int j = 0; j < count; j++)
      if (linear_var_eq(bindings[j].var, used)) existing = j;
    if (existing >= 0) {
      if (bindings[existing].value != value) goto fail;
    } else {
      bindings[count++] = (PolyVarBinding){used, value};
    }
  }
  free(used_vars);
  *bindings_out = bindings;
  *count_out = count;
  return true;
fail:
  free(used_vars);
  free(bindings);
  return false;
}

/* Current Tinygrad schedule/__init__.py:create_linear_with_vars. */
PolyUOp *poly_create_linear_with_vars(
    PolyCtx *ctx,
    PolyUOp *big_call,
    PolyVarBinding **var_bindings_out,
    int *n_var_bindings_out
) {
  if (!ctx || !big_call || !var_bindings_out || !n_var_bindings_out) return NULL;
  *var_bindings_out = NULL;
  *n_var_bindings_out = 0;

  /* tinygrad@2026-08-22/a9069c177a9d schedule/__init__.py:183-186 keeps
   * linear_call for held-buffer discovery after resolving its LINEAR body. */
  PolyUOp *linear_call =
      poly_graph_rewrite_ctx_ex2(ctx, big_call, pm_schedule(), NULL, false, true);
  if (!linear_call) return NULL;
  PolyUOp *linear = NULL;
  if (linear_call->op == POLY_OP_LINEAR)
    linear = linear_call;
  else if (linear_call->op == POLY_OP_CALL && linear_call->n_src >= 1 && linear_call->src[0]->op == POLY_OP_LINEAR)
    linear = resolve_linear_call(ctx, linear_call, NULL, 0);
  if (!linear || linear->op != POLY_OP_LINEAR) return NULL;
  linear = poly_copy_from_store(ctx, linear);
  if (!linear) return NULL;

  PolyVarBinding *bindings = NULL;
  int n_bindings = 0;
  if (!collect_bindings(ctx, big_call, linear, &bindings, &n_bindings)) return NULL;

  /* Current Tinygrad schedule/__init__.py:create_linear_with_vars records the
   * resolved LINEAR and returns LINEAR(), so capture never executes it. */
  if (ctx->active_jit_capture) {
    if (poly_jit_record_linear(ctx->active_jit_capture, linear, bindings, n_bindings) != 0) {
      free(bindings);
      return NULL;
    }
    *var_bindings_out = bindings;
    *n_var_bindings_out = n_bindings;
    return poly_uop0(ctx, POLY_OP_LINEAR, POLY_VOID, poly_arg_none());
  }

  PolyUOp **held = NULL;
  int n_held = 0;
  if (linear_call->op == POLY_OP_CALL && linear_call->n_src > 1) {
    held = malloc((size_t)(linear_call->n_src - 1) * sizeof(*held));
    if (!held) {
      free(bindings);
      return NULL;
    }
    for (int i = 1; i < linear_call->n_src; i++)
      if (linear_call->src[i] && linear_call->src[i]->op == POLY_OP_BUFFER)
        held[n_held++] = linear_call->src[i];
  }
  PolyUOp *planned = poly_memory_plan_rewrite(ctx, linear, held, n_held);
  free(held);
  if (!planned) {
    free(bindings);
    return NULL;
  }
  *var_bindings_out = bindings;
  *n_var_bindings_out = n_bindings;
  return planned;
}

/* v0.15 copy_kernel_to_store. Each side of dst[r+a] = src[r+b] must
 * cover one fixed interval. A one-element copy has no RANGE. */
static PolyUOp *copy_slice(PolyCtx *ctx, PolyUOp *arg, PolyUOp *index, PolyUOp *range, int64_t n) {
  int64_t start = 0, size = poly_uop_max_numel(ctx, arg);
  if (index != range) {
    if (range) index = poly_uop_ssimplify(ctx, poly_uop_sub(ctx, index, range));
    if (poly_uop_const_i64(index, &start) != 0) return NULL;
  }
  if (start < 0 || size < n || start > size - n) return NULL;
  if (size == n) return arg;
  int64_t offset;
  PolyUOp *view = poly_uop_shrink(ctx, arg, (int64_t[][2]){{start, start + n}}, 1);
  return view && poly_uop_contiguous_view_offset(ctx, view, &offset) == 0 ? view : NULL;
}

/* Current Tinygrad schedule/__init__.py:assert_all_same_devices. */
static bool assert_all_same_devices(PolyCtx *ctx, PolyUOp *ast, PolyMap *validated) {
  /* PARAM devices are properties of the AST. COPY eligibility still depends
   * on each CALL's concrete arguments and must be checked before this. */
  uint32_t hash = poly_ptr_hash(ast);
  if (validated && poly_map_get(validated, hash, ast, poly_ptr_eq)) return true;
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, ast, &n_topo);
  if (!topo) return false;
  PolyUOp *device = NULL;
  bool ok = true;
  for (int i = 0; i < n_topo; i++) {
    if (topo[i]->op != POLY_OP_PARAM) continue;
    PolyUOp *current;
    if (!poly_uop_try_device(ctx, topo[i], &current)) {
      ok = false;
      break;
    }
    if (!current) continue;
    if (!device)
      device = current;
    else if (device != current) {
      fprintf(stderr, "polygrad: all buffers must be on the same device\n");
      ok = false;
      break;
    }
  }
  poly_uop_toposort_free(topo);
  return ok && (!validated || poly_map_try_set(validated, hash, ast, ast, poly_ptr_eq));
}

/* Current tinygrad schedule/__init__.py:simplify_copy_kernel. */
static PolyUOp *simplify_copy_kernel(PolyCtx *ctx, PolyUOp *sink) {
  PolyPatternMatcher *symbolic_mops = poly_pm_concat(poly_symbolic(), poly_pm_mops());
  PolyPatternMatcher *with_flatten =
      symbolic_mops ? poly_pm_concat(symbolic_mops, poly_pm_flatten_range()) : NULL;
  PolyPatternMatcher *copy_simplify =
      with_flatten ? poly_pm_concat(with_flatten, poly_pm_simplify_ranges()) : NULL;
  poly_pm_destroy(symbolic_mops);
  poly_pm_destroy(with_flatten);
  if (!copy_simplify) return NULL;
  PolyMap *range_ctx = poly_map_new(16);
  PolyUOp *ret = poly_graph_rewrite_ctx(ctx, sink, copy_simplify, range_ctx);
  poly_map_destroy(range_ctx);
  poly_pm_destroy(copy_simplify);
  return ret;
}

/* v0.15 codegen.simplify_copy_kernel. */
static PolyUOp *copy_kernel_to_copy_uop(PolyCtx *ctx, PolyUOp *call, PolyMap *validated) {
  if (!ctx || !call || call->op != POLY_OP_CALL || call->n_src < 1 || !call->src[0]) return NULL;
  if (call->n_src < 3 || call->src[0]->op != POLY_OP_SINK) return call;
  PolyUOp *dst_uop = call->src[1], *src_uop = call->src[2];
  PolyUOp *dst_device = poly_uop_device_uop_cached(ctx, dst_uop, NULL);
  PolyUOp *src_device = poly_uop_device_uop_cached(ctx, src_uop, NULL);
  bool same_device = dst_device == src_device;
  bool disk = dst_device && dst_device->arg.kind == POLY_ARG_STRING &&
              strncmp(dst_device->arg.str, "DISK", 4) == 0;
  if (same_device && !disk)
    return assert_all_same_devices(ctx, call->src[0], validated) ? call : NULL;

  PolyUOp *sink = simplify_copy_kernel(ctx, call->src[0]);
  if (!sink || sink->op != POLY_OP_SINK || sink->n_src != 1)
    return assert_all_same_devices(ctx, call->src[0], validated) ? call : NULL;
  PolyUOp *effect = sink->src[0], *range = NULL;
  if (effect->op == POLY_OP_END) {
    if (effect->n_src != 2 || !effect->src[0] || !effect->src[1] ||
        effect->src[1]->op != POLY_OP_RANGE)
      return assert_all_same_devices(ctx, sink, validated) ? call : NULL;
    range = effect->src[1];
    effect = effect->src[0];
  }
  if (!effect || effect->op != POLY_OP_STORE || effect->n_src != 2)
    return assert_all_same_devices(ctx, sink, validated) ? call : NULL;
  PolyUOp *dst = effect->src[0], *src = effect->src[1];
  int64_t n = 1;
  if (!dst || !src || dst->op != POLY_OP_INDEX || src->op != POLY_OP_INDEX || dst->n_src != 2 ||
      src->n_src != 2 || !dst->src[0] || !src->src[0] || dst->src[0]->op != POLY_OP_PARAM ||
      src->src[0]->op != POLY_OP_PARAM ||
      (range && (!range->n_src || poly_uop_const_i64(range->src[0], &n) != 0 || n <= 0)))
    return assert_all_same_devices(ctx, sink, validated) ? call : NULL;
  PolyUOp *dst_param = dst->src[0], *src_param = src->src[0];
  if (dst_param->arg.kind != POLY_ARG_PARAM || !dst_param->arg.param ||
      src_param->arg.kind != POLY_ARG_PARAM || !src_param->arg.param ||
      dst_param->arg.param->slot != 0 || src_param->arg.param->slot != 1 || !dst_device)
    return assert_all_same_devices(ctx, sink, validated) ? call : NULL;
  dst_uop =
      copy_slice(ctx, poly_uop_bitcast(ctx, dst_uop, dst_param->dtype), dst->src[1], range, n);
  src_uop =
      copy_slice(ctx, poly_uop_bitcast(ctx, src_uop, src_param->dtype), src->src[1], range, n);
  if (!dst_uop || !src_uop) return assert_all_same_devices(ctx, sink, validated) ? call : NULL;

  /* LINEAR already has an explicit destination. Its transfer command does
   * not request new storage, including when that destination is a file. */
  PolyUOp *copy = poly_uop1(ctx, POLY_OP_COPY, src_param->dtype, src_param, dst_device->arg);
  if (!copy) return NULL;
  PolyUOp **call_src = malloc((size_t)call->n_src * sizeof(*call_src));
  if (!call_src) return NULL;
  memcpy(call_src, call->src, (size_t)call->n_src * sizeof(*call_src));
  call_src[0] = copy;
  call_src[1] = dst_uop;
  call_src[2] = src_uop;
  PolyUOp *ret = poly_uop(ctx, POLY_OP_CALL, call->dtype, call_src, call->n_src, call->arg);
  free(call_src);
  return ret;
}

/* v0.15 pm_copy_from_store rejects other cross-device kernels before codegen. */
PolyUOp *poly_copy_from_store(PolyCtx *ctx, PolyUOp *linear) {
  if (!ctx || !linear || linear->op != POLY_OP_LINEAR) return NULL;
  PolyUOp **calls = linear->n_src > 0 ? malloc((size_t)linear->n_src * sizeof(*calls)) : NULL;
  if (linear->n_src > 0 && !calls) return NULL;
  PolyMap *validated = linear->n_src > 1 ? poly_map_try_new(16) : NULL;
  if (linear->n_src > 1 && !validated) {
    free(calls);
    return NULL;
  }
  bool changed = false;
  for (int i = 0; i < linear->n_src; i++) {
    calls[i] = copy_kernel_to_copy_uop(ctx, linear->src[i], validated);
    if (!calls[i]) {
      poly_map_destroy(validated);
      free(calls);
      return NULL;
    }
    changed |= calls[i] != linear->src[i];
  }
  poly_map_destroy(validated);
  PolyUOp *ret = changed
                     ? poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, linear->n_src, linear->arg)
                     : linear;
  free(calls);
  return ret;
}

size_t poly_schedule_cache_len(PolyCtx *ctx) {
  return ctx && ctx->schedule_cache ? poly_map_len(ctx->schedule_cache) : 0;
}

static void schedule_cache_release(const void *key, void *value, void *userdata) {
  PolyCtx *ctx = userdata;
  const ScheduleKey *owned = key;
  if (owned->fallback) poly_uop_release(ctx, owned->fallback);
  poly_uop_release(ctx, value);
  free((void *)owned);
}

void poly_schedule_ctx_cleanup(PolyCtx *ctx) {
  poly_map_foreach(ctx->schedule_cache, schedule_cache_release, ctx);
  poly_map_clear(ctx->schedule_cache);
}

/* Tinygrad schedule.schedule_cache.clear(), with C safe-point admission.
 * Releasing roots marks collection dirty but never runs it: remove every key
 * before a later collection can reclaim the graph used for pointer lookup. */
int poly_schedule_cache_clear(PolyCtx *ctx) {
  if (!ctx || ctx->execution_depth || ctx->collecting || ctx->active_jit_capture) return -1;
  poly_schedule_ctx_cleanup(ctx);
  return 0;
}
