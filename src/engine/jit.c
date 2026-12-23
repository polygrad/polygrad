/* jit.c -- tinygrad-style JIT capture/replay for raw Tensor realizes. */

#include "../error.h"
#include "engine/jit.h"
#include "engine/realize.h"
#include "engine/schedule.h"
#include "uop/ops.h"
#include "codegen/codegen.h"
#include "ctx.h"
#include "device.h"
#include "uop/upat.h"
#include "schedule/memory.h"
#include "tensor.h"
#include "tensor_internal.h"
#include "utils.h"

#include <limits.h>
#include <stdlib.h>

typedef struct {
  PolyUOp *physical, *logical;
  PolyUOp **bound; /* Borrowed descendants of retained output expressions. */
  int n_bound, slot;
  PolyTensor *target, *pending;
  PolyLogicalPolicy policy;
  PolyLogicalState state;
} JitOutput;

typedef struct {
  PolyTensor *tensor;
  PolyUOp *root;
} JitWrite;

struct PolyJit {
  JitOutput *outputs;
  int n_outputs;
  /* Weak during authoring. Replay holds only pre-existing destinations
   * outside the input signature and their original physical roots. */
  PolyMap *write_index;
  uint64_t first_local_order;
  JitWrite *writes;
  int n_writes, cap_writes;
  PolyUOp **logical_inputs;
  PolyCtx *ctx;
  PolyUOp **input_buffers;
  PolyUOp **input_views;
  PolyUOp **validated_static_roots;
  PolyDType *input_dtypes;
  PolyUOp **input_devices;
  PolyShape *input_shapes;
  int n_inputs;
  PolyUOp **linears;
  int n_linears;
  int linears_cap;
  int n_recorded_linears;
  PolyVarBinding *var_bindings;
  int n_var_bindings;
  int var_bindings_cap;
  PolyUOp *captured_linear;
  PolyMap *written_uops; /* Borrowed descendants of the retained captured LINEAR. */
  bool captured_root_retained;
  bool prune;
  bool strict_shapes;
  enum { CAPTURE_OFF, CAPTURE_AUTHORING, CAPTURE_DRAINING } capturing;
  bool captured;
};

static int poly_jit_run_captured_linear(
    PolyJit *jit,
    PolyUOp **current_inputs,
    PolyTensor **inputs,
    PolyVarBinding *var_bindings,
    int n_var_bindings
);

int poly_jit_record_write(PolyJit *jit, PolyTensor *tensor) {
  /* A suspended author has no claim on unrelated lazy assignments, but
   * changing one of its pending destinations would change the program. */
  if (jit->capturing == CAPTURE_DRAINING)
    return jit->write_index &&
                   poly_map_get(jit->write_index, poly_ptr_hash(tensor), tensor, poly_ptr_eq)
               ? -1
               : 0;
  if (!jit->write_index && !(jit->write_index = poly_map_new(16))) return -1;
  if (poly_map_get(jit->write_index, poly_ptr_hash(tensor), tensor, poly_ptr_eq)) return 0;
  if (jit->n_writes == jit->cap_writes) {
    if (jit->cap_writes > INT_MAX / 2) return -1;
    int cap = jit->cap_writes ? 2 * jit->cap_writes : 16;
    JitWrite *writes = realloc(jit->writes, (size_t)cap * sizeof(*writes));
    if (!writes) return -1;
    jit->writes = writes;
    jit->cap_writes = cap;
  }
  jit->writes[jit->n_writes++] = (JitWrite){.tensor = tensor};
  poly_map_set(
      jit->write_index, poly_ptr_hash(tensor), tensor, (void *)(uintptr_t)jit->n_writes, poly_ptr_eq
  );
  if (poly_map_get(jit->write_index, poly_ptr_hash(tensor), tensor, poly_ptr_eq)) return 0;
  jit->n_writes--;
  return -1;
}

void poly_jit_forget_write(PolyJit *jit, PolyTensor *tensor) {
  if (!jit->write_index) return;
  uintptr_t pos =
      (uintptr_t)poly_map_get(jit->write_index, poly_ptr_hash(tensor), tensor, poly_ptr_eq);
  if (pos) {
    jit->writes[pos - 1].tensor = NULL;
    poly_map_remove(jit->write_index, poly_ptr_hash(tensor), tensor, poly_ptr_eq);
  }
}

static void jit_clear_writes(PolyJit *jit) {
  poly_map_destroy(jit->write_index);
  jit->write_index = NULL;
  for (int i = 0; i < jit->n_writes; i++) {
    JitWrite *w = &jit->writes[i];
    if (!w->root) continue;
    poly_uop_release(jit->ctx, w->root);
    poly_tensor_release(w->tensor);
  }
  free(jit->writes);
  jit->writes = NULL;
  jit->n_writes = jit->cap_writes = 0;
}

static void poly_jit_clear(PolyJit *jit) {
  if (!jit) return;
  jit_clear_writes(jit);
  if (jit->written_uops) poly_map_destroy(jit->written_uops);
  jit->written_uops = NULL;
  if (jit->captured_root_retained && jit->ctx && jit->captured_linear)
    poly_uop_release(jit->ctx, jit->captured_linear);
  for (int i = 0; jit->ctx && i < jit->n_linears; i++)
    poly_uop_release(jit->ctx, jit->linears[i]);
  for (int i = 0; jit->ctx && i < jit->n_inputs; i++) {
    if (jit->logical_inputs[i]) poly_uop_release(jit->ctx, jit->logical_inputs[i]);
    if (jit->input_buffers[i]) poly_uop_release(jit->ctx, jit->input_buffers[i]);
    if (jit->input_views[i]) poly_uop_release(jit->ctx, jit->input_views[i]);
    if (jit->validated_static_roots[i]) poly_uop_release(jit->ctx, jit->validated_static_roots[i]);
    if (jit->input_devices[i]) poly_uop_release(jit->ctx, jit->input_devices[i]);
    if (jit->input_shapes) free(jit->input_shapes[i].dims);
  }
  for (int i = 0; jit->ctx && i < jit->n_var_bindings; i++)
    poly_uop_release(jit->ctx, jit->var_bindings[i].var);
  free(jit->linears);
  free(jit->var_bindings);
  for (int i = 0; i < jit->n_outputs; i++) {
    JitOutput *out = &jit->outputs[i];
    poly_uop_release(jit->ctx, out->physical);
    poly_uop_release(jit->ctx, out->logical);
    poly_tensor_release(out->target);
    poly_tensor_release(out->pending);
    free(out->bound);
  }
  free(jit->outputs);
  jit->outputs = NULL;
  jit->n_outputs = 0;
  free(jit->logical_inputs);
  jit->logical_inputs = NULL;
  free(jit->input_buffers);
  free(jit->input_views);
  free(jit->validated_static_roots);
  free(jit->input_dtypes);
  free(jit->input_devices);
  free(jit->input_shapes);
  jit->linears = NULL;
  jit->var_bindings = NULL;
  jit->captured_linear = NULL;
  jit->captured_root_retained = false;
  jit->input_buffers = NULL;
  jit->input_views = NULL;
  jit->validated_static_roots = NULL;
  jit->input_dtypes = NULL;
  jit->input_devices = NULL;
  jit->input_shapes = NULL;
  jit->n_linears = 0;
  jit->linears_cap = 0;
  jit->n_recorded_linears = 0;
  jit->n_var_bindings = 0;
  jit->var_bindings_cap = 0;
  jit->n_inputs = 0;
  jit->captured = false;
}

static PolyUOp *poly_jit_tensor_base(PolyTensor *tensor) {
  PolyUOp *current = poly_tensor_uop(tensor);
  /* Pinned tinygrad prepares JIT inputs with u.base, where base traverses
   * movement views, MULTI, and DETACH. Keep this local to JIT: global
   * has_buffer_identity intentionally does not make SHRINK/PERMUTE/etc.
   * storage identities. */
  while (current && current->n_src >= 1 &&
         (poly_opset_has(POLY_GROUP_MOVEMENT, current->op) || current->op == POLY_OP_UNSHARD ||
          current->op == POLY_OP_DETACH))
    current = current->src[0];
  return current;
}

static PolyUOp *poly_jit_tensor_buffer(PolyTensor *tensor) {
  PolyUOp *base = poly_jit_tensor_base(tensor);
  /* Only resolve this alias after input realization. A pending
   * CONTIGUOUS may still need a copy, and must pass the readiness check. */
  if (base && (base->op == POLY_OP_CONTIGUOUS || base->op == POLY_OP_BITCAST))
    base = poly_tensor_jit_view_base(tensor);
  return (PolyUOp *)poly_uop_get_buffer_identity(base);
}

static int poly_jit_prepare_inputs_impl(
    PolyCtx *ctx,
    PolyTensor **inputs,
    int n_inputs,
    bool realize,
    PolyUOp **buffers
) {
  if (!ctx || n_inputs < 0 || (n_inputs && !inputs)) return -1;
  /* Check ownership before any realization can enter a foreign context. */
  for (int i = 0; i < n_inputs; i++)
    if (!inputs[i] || inputs[i]->owner_ctx != ctx || !poly_tensor_uop(inputs[i])) return -1;
  int n_pending = 0;
  for (int i = 0; i < n_inputs; i++) {
    PolyUOp *base = poly_jit_tensor_base(inputs[i]);
    /* AFTER may have allocated storage and still owe an assignment. Only a
     * recursive BUFFER base proves that realization is unnecessary. */
    if (!base || base->op != POLY_OP_BUFFER || !poly_buffer_is_allocated(ctx, base)) {
      if (!realize) return 1;
      n_pending++;
    }
  }
  if (n_pending) {
    PolyTensor *inline_pending[16], *inline_outputs[16];
    PolyTensor **pending =
        n_pending <= 16 ? inline_pending : malloc((size_t)n_pending * 2 * sizeof(*pending));
    if (!pending) return -1;
    PolyTensor **outputs = n_pending <= 16 ? inline_outputs : pending + n_pending;
    int n = 0;
    for (int i = 0; i < n_inputs; i++) {
      PolyUOp *base = poly_jit_tensor_base(inputs[i]);
      if (!base || base->op != POLY_OP_BUFFER || !poly_buffer_is_allocated(ctx, base))
        pending[n++] = inputs[i];
    }
    /* Pinned Tensor.realize(*unrealized) schedules shared work and mutations
     * together. Input and output arrays must be distinct: realization clears
     * output slots before inspecting inputs. Already-ready replay allocates nothing. */
    int rc = poly_realize_tensors_in_scope(ctx, pending, n, outputs, true);
    if (pending != inline_pending) free(pending);
    if (rc != 0) return -1;
  }
  for (int i = 0; i < n_inputs; i++) {
    PolyUOp *buf = poly_jit_tensor_buffer(inputs[i]);
    if (!buf) return -1;
    for (int j = 0; j < i; j++)
      if (buf == (buffers ? buffers[j] : poly_jit_tensor_buffer(inputs[j]))) return -2;
    if (buffers) buffers[i] = buf;
  }
  return 0;
}

/* Pinned _prepare_jit_inputs applies rangeify.mop_cleanup after replacing the
 * physical input base with NOOP. Its only current rule merges adjacent
 * RESHAPEs (tinygrad/engine/jit.py:227-245 and schedule/rangeify.py:125-128). */
static PolyUOp *rule_jit_merge_adjacent_reshapes(
    PolyCtx *ctx,
    PolyUOp *root,
    const PolyBindings *bindings
) {
  PolyUOp *inner = poly_bind(bindings, "inner");
  if (!root || !inner || inner->n_src < 1 || root->n_src < 1) return NULL;
  PolyUOp *inline_src[16];
  PolyUOp **src = root->n_src <= 16 ? inline_src : malloc((size_t)root->n_src * sizeof(*src));
  if (!src) return NULL;
  for (int i = 0; i < root->n_src; i++)
    src[i] = root->src[i];
  src[0] = inner->src[0];
  PolyUOp *result = poly_uop_tagged_arg(
      ctx, root->op, root->dtype, src, root->n_src, root->arg, root->tag, root->tag_arg
  );
  if (src != inline_src) free(src);
  return result;
}

static _Thread_local PolyPatternMatcher *g_pm_jit_mop_cleanup = NULL;
static PolyPatternMatcher *poly_pm_jit_mop_cleanup(void) {
  if (g_pm_jit_mop_cleanup) return g_pm_jit_mop_cleanup;
  PolyUPat *inner = poly_upat_op(POLY_OP_RESHAPE, NULL, 0, "inner");
  PolyUPat *src[] = {inner};
  PolyRule rules[] = {{
      poly_upat_allow_any_len(poly_upat_op(POLY_OP_RESHAPE, src, 1, NULL)),
      rule_jit_merge_adjacent_reshapes,
  }};
  g_pm_jit_mop_cleanup = poly_pm_thread_cache(poly_pm_new(rules, 1));
  return g_pm_jit_mop_cleanup;
}

/* Current _prepare_jit_inputs publishes var_vals as dict[str, int]. */
static bool poly_jit_same_var(PolyUOp *left, PolyUOp *right) {
  if (left == right) return true;
  const char *left_expr = poly_uop_expr(left), *right_expr = poly_uop_expr(right);
  return left_expr && right_expr && strcmp(left_expr, right_expr) == 0;
}

static int poly_jit_append_var_binding(
    PolyVarBinding **items,
    int *n_items,
    int *cap_items,
    PolyUOp *var,
    int64_t value
) {
  if (!items || !n_items || !cap_items || !var) return -1;
  for (int i = 0; i < *n_items; i++) {
    if (!poly_jit_same_var((*items)[i].var, var)) continue;
    return (*items)[i].value == value ? 0 : -1;
  }
  if (*n_items >= *cap_items) {
    int new_cap = *cap_items ? *cap_items * 2 : 8;
    PolyVarBinding *tmp = realloc(*items, (size_t)new_cap * sizeof(*tmp));
    if (!tmp) return -1;
    *items = tmp;
    *cap_items = new_cap;
  }
  (*items)[*n_items] = (PolyVarBinding){.var = var, .value = value};
  (*n_items)++;
  return 0;
}

static int append_unique_uop(PolyUOp ***items, int *n_items, int *capacity, PolyUOp *item) {
  for (int i = 0; i < *n_items; i++)
    if ((*items)[i] == item) return 0;
  if (*n_items >= *capacity) {
    int next = *capacity ? *capacity * 2 : 8;
    PolyUOp **grown = realloc(*items, (size_t)next * sizeof(*grown));
    if (!grown) return -1;
    *items = grown;
    *capacity = next;
  }
  (*items)[(*n_items)++] = item;
  return 0;
}

/* Current Tinygrad engine/jit.py:create_graph_call. */
PolyUOp *poly_create_graph_call(PolyCtx *ctx, PolyUOp **calls, int n_calls) {
  if (!ctx || !calls || n_calls <= 0) return NULL;
  PolyUOp **params = NULL;
  int n_params = 0, params_capacity = 0;
  for (int i = 0; i < n_calls; i++) {
    PolyUOp *call = calls[i];
    if (!call || call->op != POLY_OP_CALL || call->n_src < 1) goto fail;
    for (int j = 1; j < call->n_src; j++) {
      int n_topo = 0;
      PolyUOp **topo = poly_uop_toposort_alloc(ctx, call->src[j], &n_topo);
      if (!topo) goto fail;
      bool ok = true;
      for (int k = 0; k < n_topo; k++)
        if (topo[k]->op == POLY_OP_PARAM &&
            append_unique_uop(&params, &n_params, &params_capacity, topo[k]) != 0) {
          ok = false;
          break;
        }
      poly_uop_toposort_free(topo);
      if (!ok) goto fail;
    }
  }

  PolyUOp *nested = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, calls, n_calls, poly_arg_none());
  PolyUOp *function =
      nested ? poly_uop1(ctx, POLY_OP_CUSTOM_FUNCTION, POLY_VOID, nested, poly_arg_str("graph"))
             : NULL;
  PolyUOp **src = function ? malloc((size_t)(n_params + 1) * sizeof(*src)) : NULL;
  if (!src) goto fail;
  src[0] = function;
  for (int i = 0; i < n_params; i++)
    src[i + 1] = params[i];
  PolyUOp *ret = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, src, n_params + 1, poly_arg_none());
  free(src);
  free(params);
  return ret;

fail:
  free(params);
  return NULL;
}

static bool graph_cuda_device(PolyUOp *device) {
  if (!device || device->op != POLY_OP_DEVICE) return false;
  if (device->arg.kind == POLY_ARG_STRING)
    return device->arg.str && strncmp(device->arg.str, "CUDA", 4) == 0;
  if (device->arg.kind != POLY_ARG_STRING_TUPLE || device->arg.string_tuple.n <= 0 ||
      !device->arg.string_tuple.vals)
    return false;
  for (int i = 0; i < device->arg.string_tuple.n; i++)
    if (!device->arg.string_tuple.vals[i] ||
        strncmp(device->arg.string_tuple.vals[i], "CUDA", 4) != 0)
      return false;
  return true;
}

/* Current CUDAGraph is a MultiGraphRunner: PROGRAM and same-runtime COPY
 * calls are graphable when every concrete argument belongs to CUDA. */
static bool graph_cuda_supports_call(PolyCtx *ctx, PolyUOp *call) {
  if (!ctx || !call || call->op != POLY_OP_CALL || call->n_src < 2 || !call->src[0] ||
      (call->src[0]->op != POLY_OP_PROGRAM && call->src[0]->op != POLY_OP_COPY))
    return false;
  /* Checked integer kernels must report their status before a dependent
   * launch. Keep ordinary PROGRAMs in the existing CUDA graph batches. */
  if (call->src[0]->op == POLY_OP_PROGRAM && poly_program_checks_arithmetic(ctx, call->src[0]))
    return false;
  bool saw_device = false;
  for (int i = 1; i < call->n_src; i++) {
    if (poly_uop_is_bound_var(call->src[i])) continue;
    PolyUOp *device = poly_uop_device_uop_cached(ctx, call->src[i], NULL);
    if (!graph_cuda_device(device)) return false;
    saw_device = true;
  }
  return saw_device;
}

static int flush_graph_batch(
    PolyCtx *ctx,
    PolyUOp **batch,
    int n_batch,
    PolyUOp **out,
    int *n_out,
    int *max_batch_size
) {
  if (n_batch == 1 && !poly_getenv_flag("GRAPH_ONE_KERNEL")) {
    out[(*n_out)++] = batch[0];
    return 0;
  }
  PolyUOp *graph = poly_create_graph_call(ctx, batch, n_batch);
  if (!graph) return -1;
  out[(*n_out)++] = graph;
  if (*max_batch_size > 0 && *max_batch_size <= INT_MAX / 2) *max_batch_size *= 2;
  return 0;
}

/* Current Tinygrad engine/jit.py:graph_split_rewrite for the implemented
 * CUDAGraph runtime. */
static PolyUOp *poly_graph_split_rewrite(PolyCtx *ctx, PolyUOp *linear, int max_batch_size) {
  if (!ctx || !linear || linear->op != POLY_OP_LINEAR) return NULL;
#ifdef POLY_HAS_CUDA
  /* Probe only a backend used by this schedule. Availability initializes its
   * driver/context, which CPU-only capture must never require. */
  bool has_cuda_call = false;
  for (int i = 0; i < linear->n_src && !has_cuda_call; i++)
    has_cuda_call = graph_cuda_supports_call(ctx, linear->src[i]);
  if (!has_cuda_call || !poly_cuda_graph_available()) return linear;
#else
  return linear;
#endif
  PolyUOp **out = malloc((size_t)(linear->n_src > 0 ? linear->n_src : 1) * sizeof(*out));
  PolyUOp **batch = malloc((size_t)(linear->n_src > 0 ? linear->n_src : 1) * sizeof(*batch));
  if (!out || !batch) {
    free(out);
    free(batch);
    return NULL;
  }
  int n_out = 0, n_batch = 0;
  for (int i = 0; i < linear->n_src; i++) {
    PolyUOp *call = linear->src[i];
    bool graphable = graph_cuda_supports_call(ctx, call);
    bool extend = graphable && (max_batch_size == 0 || n_batch < max_batch_size);
    if (!extend && n_batch > 0) {
      if (flush_graph_batch(ctx, batch, n_batch, out, &n_out, &max_batch_size) != 0) goto fail;
      n_batch = 0;
    }
    if (graphable)
      batch[n_batch++] = call;
    else
      out[n_out++] = call;
  }
  if (n_batch > 0 && flush_graph_batch(ctx, batch, n_batch, out, &n_out, &max_batch_size) != 0)
    goto fail;
  PolyUOp *ret = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, out, n_out, linear->arg);
  free(out);
  free(batch);
  return ret;

fail:
  free(out);
  free(batch);
  return NULL;
}

/* Mirror tinygrad's
 *   u.substitute({u.base:NOOP}, extra_pm=mop_cleanup).unbind_all()
 * for Polygrad's current physical input view. The returned view is a
 * hash-consed signature UOp; bindings are pass-local replay values. Logical
 * tensor provenance is intentionally outside this execution-layer boundary. */
static int poly_jit_prepare_input_view(
    PolyJit *jit,
    PolyTensor *tensor,
    PolyUOp *buf,
    PolyUOp **view_out,
    PolyVarBinding **bindings_out,
    int *n_bindings_out
) {
  if (!jit || !jit->ctx || !tensor || !buf || !view_out || !bindings_out || !n_bindings_out)
    return -1;
  *view_out = NULL;
  *bindings_out = NULL;
  *n_bindings_out = 0;

  PolyUOp *root = poly_tensor_uop(tensor);
  if (!root) return -1;
  PolyUOp *noop = poly_uop0(jit->ctx, POLY_OP_NOOP, POLY_VOID, poly_arg_none());
  if (!noop) return -1;
  PolyUOp *base_free = NULL;
  if (poly_uop_substitute_many(jit->ctx, &root, 1, &buf, &noop, 1, &base_free) != 0) return -1;

  /* No unbinding or mop_cleanup work remains on a literal movement chain
   * without adjacent reshapes. The ordinary view check and retain still run. */
  PolyUOp *base = base_free;
  while (poly_uop_literal_movement(base)) {
    if (base->op == POLY_OP_RESHAPE && base->src[0]->op == POLY_OP_RESHAPE) break;
    base = base->src[0];
  }
  if (base == noop) {
    *view_out = base_free;
    return 0;
  }

  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(NULL, base_free, &n_topo);
  if (!topo) return -1;
  PolyUOp **from = malloc((size_t)(n_topo ? n_topo : 1) * sizeof(*from));
  PolyUOp **to = malloc((size_t)(n_topo ? n_topo : 1) * sizeof(*to));
  PolyVarBinding *bindings = NULL;
  int n_sub = 0, n_bindings = 0, cap_bindings = 0;
  int rc = 0;
  if (!from || !to) rc = -1;

  /* Current UOp.unbind_all records AFTER(var, STORE(var, CONST)) and rewrites
   * each bound occurrence to its immutable ALU BUFFER variable. */
  for (int i = 0; rc == 0 && i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (!poly_uop_is_bound_var(u)) continue;
    PolyUOp *var = u->src[0];
    PolyUOp *value_uop = u->src[1]->src[1];
    int64_t value = 0;
    if (poly_uop_const_i64(value_uop, &value) != 0 ||
        poly_jit_append_var_binding(&bindings, &n_bindings, &cap_bindings, var, value) != 0) {
      rc = -1;
      break;
    }
    from[n_sub] = u;
    to[n_sub] = var;
    n_sub++;
  }

  PolyUOp *unbound = base_free;
  if (rc == 0 && n_sub > 0)
    rc = poly_uop_substitute_many(jit->ctx, &base_free, 1, from, to, n_sub, &unbound);
  if (rc == 0 && unbound)
    unbound = poly_graph_rewrite(jit->ctx, unbound, poly_pm_jit_mop_cleanup());
  if (rc == 0 && !unbound) rc = -1;

  poly_uop_toposort_free(topo);
  free(from);
  free(to);
  if (rc != 0) {
    free(bindings);
    return -1;
  }
  *view_out = unbound;
  *bindings_out = bindings;
  *n_bindings_out = n_bindings;
  return 0;
}

static int poly_jit_input_index(PolyJit *jit, PolyUOp *buf) {
  if (!jit || !buf) return -1;
  for (int i = 0; i < jit->n_inputs; i++)
    if (jit->input_buffers[i] == buf) return i;
  return -1;
}

static bool poly_jit_capture_input_spec(PolyJit *jit, int index, PolyTensor *tensor, PolyUOp *buf) {
  if (!jit || index < 0 || index >= jit->n_inputs || !tensor || !buf) return false;
  PolyUOp *root = poly_tensor_uop(tensor);
  if (!root) return false;
  PolyVarBinding *bindings = NULL;
  int n_bindings = 0;
  PolyUOp *view = NULL;
  if (poly_jit_prepare_input_view(jit, tensor, buf, &view, &bindings, &n_bindings) != 0)
    return false;
  free(bindings);
  PolyUOp *device = poly_uop_device_uop_cached(jit->ctx, buf, NULL);
  if (!device || poly_uop_retain(jit->ctx, buf) != 0) return false;
  if (poly_uop_retain(jit->ctx, view) != 0) {
    poly_uop_release(jit->ctx, buf);
    return false;
  }
  if (poly_uop_retain(jit->ctx, device) != 0) {
    poly_uop_release(jit->ctx, view);
    poly_uop_release(jit->ctx, buf);
    return false;
  }
  /* Tinygrad CapturedJit owns input buffers/views/devices and variable UOps
   * (engine/jit.py:250-281). These retains are the C ownership mechanics for
   * inputs removed from the captured LINEAR by PARAM substitution. */
  jit->input_buffers[index] = buf;
  jit->input_views[index] = view;
  jit->input_dtypes[index] = root->dtype;
  jit->input_devices[index] = device;
  if (jit->strict_shapes) {
    PolyShape shape = {
        (int64_t *)poly_uop_max_shape_dims(jit->ctx, root), poly_uop_ndim(jit->ctx, root)};
    if (shape.ndim < 0) return false;
    jit->input_shapes[index].ndim = shape.ndim;
    if (shape.ndim) {
      jit->input_shapes[index].dims = malloc((size_t)shape.ndim * sizeof(int64_t));
      if (!jit->input_shapes[index].dims) return false;
      memcpy(jit->input_shapes[index].dims, shape.dims, (size_t)shape.ndim * sizeof(int64_t));
    }
  }
  return true;
}

static bool poly_jit_input_matches_spec(
    PolyJit *jit,
    int index,
    PolyTensor *tensor,
    PolyUOp *buf,
    PolyVarBinding **bindings,
    int *n_bindings,
    int *cap_bindings
) {
  if (!jit || index < 0 || index >= jit->n_inputs || !tensor || !buf) return false;
  PolyUOp *root = poly_tensor_uop(tensor);
  if (!root) return false;
  if (!poly_dtype_eq(root->dtype, jit->input_dtypes[index])) return false;
  if (poly_uop_device_uop_cached(jit->ctx, buf, NULL) != jit->input_devices[index]) return false;
  /* A retained immutable root has the same normalized view. Cache only proofs
   * with no input bindings: bound-symbolic inputs must still supply their
   * current values on every replay. Buffer contents/residency are not cached. */
  if (root == jit->validated_static_roots[index]) return true;
  /* Symbolic identities and current bindings are checked by the normalized
   * view below; maximum extents also cover a bare BUFFER's missing view shape. */
  if (jit->strict_shapes) {
    PolyShape shape = {
        (int64_t *)poly_uop_max_shape_dims(jit->ctx, root), poly_uop_ndim(jit->ctx, root)};
    if (!poly_shape_eq(jit->input_shapes[index], shape)) return false;
  }
  PolyUOp *view = NULL;
  PolyVarBinding *input_bindings = NULL;
  int n_input_bindings = 0;
  if (poly_jit_prepare_input_view(jit, tensor, buf, &view, &input_bindings, &n_input_bindings) != 0)
    return false;
  if (view != jit->input_views[index]) {
    free(input_bindings);
    return false;
  }
  for (int i = 0; i < n_input_bindings; i++) {
    if (poly_jit_append_var_binding(
            bindings, n_bindings, cap_bindings, input_bindings[i].var, input_bindings[i].value
        ) != 0) {
      free(input_bindings);
      return false;
    }
  }
  if (n_input_bindings == 0) {
    if (poly_uop_retain(jit->ctx, root) != 0) {
      free(input_bindings);
      return false;
    }
    /* One successful proof per input, bounded by the JIT's lifetime. Retain
     * before replacing it so collection cannot recycle a cached identity. */
    PolyUOp *old = jit->validated_static_roots[index];
    jit->validated_static_roots[index] = root;
    if (old) poly_uop_release(jit->ctx, old);
  }
  free(input_bindings);
  return true;
}

static int poly_jit_append_unique_buffer(
    PolyUOp ***items,
    int *n_items,
    int *cap_items,
    PolyUOp *buf
) {
  if (!items || !n_items || !cap_items || !buf) return -1;
  for (int i = 0; i < *n_items; i++)
    if ((*items)[i] == buf) return i;
  if (*n_items >= *cap_items) {
    int new_cap = *cap_items ? *cap_items * 2 : 8;
    PolyUOp **tmp = realloc(*items, (size_t)new_cap * sizeof(*tmp));
    if (!tmp) return -1;
    *items = tmp;
    *cap_items = new_cap;
  }
  (*items)[*n_items] = buf;
  return (*n_items)++;
}

static bool poly_buffer_list_contains(PolyUOp **buffers, int count, PolyUOp *buffer) {
  for (int i = 0; i < count; i++)
    if (buffers[i] == buffer) return true;
  return false;
}

static bool poly_call_collect_bufs(PolyUOp *call, PolyUOp ***buffers, int *count, int *capacity) {
  if (!call || call->op != POLY_OP_CALL || call->n_src < 1) return false;
  for (int i = 1; i < call->n_src; i++)
    if (!poly_collect_bufs(call->src[i], buffers, count, capacity)) return false;
  return true;
}

/* Current Tinygrad engine/jit.py:prune_linear. */
static int poly_prune_linear(
    PolyCtx *ctx,
    PolyUOp *linear,
    PolyUOp **needed,
    int n_needed,
    PolyUOp **kept_out,
    PolyUOp **onetime_out
) {
  if (!ctx || !linear || linear->op != POLY_OP_LINEAR || n_needed < 0 ||
      (n_needed > 0 && !needed) || !kept_out || !onetime_out)
    return -1;
  PolyUOp **live = NULL, **kept = NULL, **onetime = NULL;
  int n_live = 0, cap_live = 0, n_kept = 0, n_onetime = 0;
  for (int i = 0; i < n_needed; i++)
    if (poly_jit_append_unique_buffer(&live, &n_live, &cap_live, needed[i]) < 0) goto fail;
  kept = linear->n_src > 0 ? malloc((size_t)linear->n_src * sizeof(*kept)) : NULL;
  onetime = linear->n_src > 0 ? malloc((size_t)linear->n_src * sizeof(*onetime)) : NULL;
  if (linear->n_src > 0 && (!kept || !onetime)) goto fail;

  for (int i = 0; i < linear->n_src; i++) {
    PolyUOp **call_bufs = NULL;
    int n_call_bufs = 0, cap_call_bufs = 0;
    if (!poly_call_collect_bufs(linear->src[i], &call_bufs, &n_call_bufs, &cap_call_bufs)) {
      free(call_bufs);
      goto fail;
    }
    bool keep = false;
    for (int j = 0; j < n_call_bufs && !keep; j++)
      keep = poly_buffer_list_contains(live, n_live, call_bufs[j]);
    if (keep) {
      kept[n_kept++] = linear->src[i];
      for (int j = 0; j < n_call_bufs; j++)
        if (poly_jit_append_unique_buffer(&live, &n_live, &cap_live, call_bufs[j]) < 0) {
          free(call_bufs);
          goto fail;
        }
    } else {
      onetime[n_onetime++] = linear->src[i];
    }
    free(call_bufs);
  }
  *kept_out = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, kept, n_kept, linear->arg);
  *onetime_out = poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, onetime, n_onetime, linear->arg);
  free(live);
  free(kept);
  free(onetime);
  return *kept_out && *onetime_out ? 0 : -1;

fail:
  free(live);
  free(kept);
  free(onetime);
  return -1;
}

typedef struct {
  PolyUOp **items;
  int count;
  int capacity;
  bool failed;
} HeldBuffers;

static void collect_runtime_buffer(const void *key, void *value, void *userdata) {
  (void)value;
  HeldBuffers *held = userdata;
  if (!held || held->failed || !key) return;
  if (poly_jit_append_unique_buffer(&held->items, &held->count, &held->capacity, (PolyUOp *)key) <
      0)
    held->failed = true;
}

/* Current Tinygrad engine/jit.py:275 holds existing runtime buffers and
 * BUFFERs reachable from live Tensor.uop roots before arena planning. */
int poly_jit_collect_held_bufs(
    PolyCtx *ctx,
    PolyTensor **live_tensors,
    int n_live_tensors,
    PolyUOp ***held_out,
    int *n_held_out
) {
  if (!ctx || n_live_tensors < 0 || (n_live_tensors > 0 && !live_tensors) || !held_out ||
      !n_held_out)
    return -1;
  HeldBuffers held = {0};
  poly_map_foreach(ctx->buffers, collect_runtime_buffer, &held);
  for (int i = 0; i < n_live_tensors && !held.failed; i++) {
    PolyUOp *root = live_tensors[i] ? poly_tensor_uop(live_tensors[i]) : NULL;
    if (!root) continue;
    int n_topo = 0;
    PolyUOp **topo = poly_uop_toposort_alloc(ctx, root, &n_topo);
    if (!topo) {
      held.failed = true;
      break;
    }
    for (int j = 0; j < n_topo; j++)
      if (topo[j]->op == POLY_OP_BUFFER &&
          poly_jit_append_unique_buffer(&held.items, &held.count, &held.capacity, topo[j]) < 0) {
        held.failed = true;
        break;
      }
    poly_uop_toposort_free(topo);
  }
  if (held.failed) {
    free(held.items);
    return -1;
  }
  *held_out = held.items;
  *n_held_out = held.count;
  return 0;
}

/* Current Tinygrad engine/jit.py:jit_lower. */
PolyUOp *poly_jit_lower(
    PolyCtx *ctx,
    PolyUOp *linear,
    PolyUOp **held_bufs,
    int n_held_bufs,
    PolyUOp **input_uops,
    int n_input_uops
) {
  if (!ctx || !linear || linear->op != POLY_OP_LINEAR || n_held_bufs < 0 || n_input_uops < 0 ||
      (n_held_bufs > 0 && !held_bufs) || (n_input_uops > 0 && !input_uops))
    return NULL;
  PolyUOp **params = n_input_uops > 0 ? malloc((size_t)n_input_uops * sizeof(*params)) : NULL;
  if (n_input_uops > 0 && !params) return NULL;
  for (int i = 0; i < n_input_uops; i++) {
    params[i] = poly_uop_param(ctx, i, input_uops[i]);
    if (!params[i]) {
      free(params);
      return NULL;
    }
  }
  PolyUOp *parameterized = linear;
  /* jit_lower must not compile captured storage when input parameterization
   * failed: that would silently replay against the original inputs.
   * Matches pinned engine/jit.py:70 walk=True. */
  int rc = poly_uop_substitute_many_walk(
      ctx, &linear, 1, input_uops, params, n_input_uops, &parameterized
  );
  free(params);
  if (rc != 0) return NULL;
  PolyUOp *planned = poly_memory_plan_rewrite(ctx, parameterized, held_bufs, n_held_bufs);
  int beam = poly_getenv_int("JITBEAM", poly_get_beam());
  PolyUOp *compiled = planned ? poly_compile_linear(ctx, planned, beam) : NULL;
  if (!compiled || poly_getenv_int("JIT", 1) >= 2) return compiled;
  return poly_graph_split_rewrite(ctx, compiled, poly_getenv_int("JIT_BATCH_SIZE", 32));
}

static int poly_jit_build_captured_linear(
    PolyJit *jit,
    PolyTensor **live_tensors,
    int n_live_tensors
) {
  if (!jit || !jit->ctx || jit->n_linears <= 0) return -1;
  int n_calls = 0;
  for (int i = 0; i < jit->n_linears; i++) {
    if (!jit->linears[i] || jit->linears[i]->op != POLY_OP_LINEAR ||
        jit->linears[i]->n_src > INT_MAX - n_calls)
      return -1;
    n_calls += jit->linears[i]->n_src;
  }
  PolyUOp **calls = n_calls > 0 ? malloc((size_t)n_calls * sizeof(*calls)) : NULL;
  if (n_calls > 0 && !calls) return -1;
  int at = 0;
  for (int i = 0; i < jit->n_linears; i++) {
    if (jit->linears[i]->n_src > 0)
      memcpy(&calls[at], jit->linears[i]->src, (size_t)jit->linears[i]->n_src * sizeof(*calls));
    at += jit->linears[i]->n_src;
  }
  PolyUOp *big_linear =
      poly_uop(jit->ctx, POLY_OP_LINEAR, POLY_VOID, calls, n_calls, poly_arg_none());
  free(calls);
  if (!big_linear) return -1;

  if (jit->prune) {
    PolyUOp *kept = NULL, *onetime = NULL;
    if (poly_prune_linear(
            jit->ctx, big_linear, jit->input_buffers, jit->n_inputs, &kept, &onetime
        ) != 0)
      return -1;
    if (poly_run_linear(
            jit->ctx, onetime, jit->var_bindings, jit->n_var_bindings, NULL, 0, true, false, false
        ) != 0)
      return -1;
    big_linear = kept;
  }

  PolyUOp **held = NULL;
  int n_held = 0;
  if (poly_jit_collect_held_bufs(jit->ctx, live_tensors, n_live_tensors, &held, &n_held) != 0)
    return -1;
  jit->captured_linear =
      poly_jit_lower(jit->ctx, big_linear, held, n_held, jit->input_buffers, jit->n_inputs);
  free(held);
  if (!jit->captured_linear) return -1;
  if (poly_uop_retain(jit->ctx, jit->captured_linear) != 0) return -1;
  jit->captured_root_retained = true;
  jit->n_recorded_linears = jit->n_linears;
  for (int i = 0; i < jit->n_linears; i++)
    poly_uop_release(jit->ctx, jit->linears[i]);
  free(jit->linears);
  jit->linears = NULL;
  jit->n_linears = 0;
  jit->linears_cap = 0;
  return 0;
}

PolyJit *poly_jit_new(PolyCtx *ctx) {
  if (!ctx) return NULL;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, __func__);
  PolyJit *jit = calloc(1, sizeof(*jit));
  if (!jit)
    poly_error_set(ctx, "OUT_OF_MEMORY", "jit.create", "failed to allocate JIT");
  else
    jit->ctx = ctx;
  poly_error_end(ctx, &scope, jit ? 0 : -1);
  return jit;
}

void poly_jit_free(PolyJit *jit) {
  if (!jit) return;
  if (jit->capturing && jit->ctx && jit->ctx->active_jit_capture == jit)
    jit->ctx->active_jit_capture = NULL;
  poly_jit_clear(jit);
  free(jit);
}

static int jit_set_option(PolyJit *jit, bool *option, bool value, const char *operation) {
  if (!jit) return -1;
  PolyErrorScope scope;
  poly_error_begin(jit->ctx, &scope, operation);
  int status = jit->capturing || jit->captured ? -1 : 0;
  if (status)
    poly_error_set(
        jit->ctx, "BAD_STAGE", "jit.configure", "JIT options must be set before capture"
    );
  else
    *option = value;
  poly_error_end(jit->ctx, &scope, status);
  return status;
}

int poly_jit_set_prune(PolyJit *jit, bool prune) {
  return jit_set_option(jit, jit ? &jit->prune : NULL, prune, __func__);
}

int poly_jit_set_strict_shapes(PolyJit *jit, bool strict) {
  return jit_set_option(jit, jit ? &jit->strict_shapes : NULL, strict, __func__);
}

static int poly_jit_begin_capture_impl(PolyJit *jit, PolyTensor **inputs, int n_inputs) {
  if (!jit || !jit->ctx || n_inputs < 0 || (n_inputs > 0 && !inputs)) return -1;
  /* Pinned TinyJit rejects any nested capture before replacing capture state
   * (tinygrad/engine/jit.py:278-284). A raw same-object C re-entry has no
   * frontend finally block, so abort that partial capture before rejecting. */
  if (jit->ctx->active_jit_capture) {
    if (jit->ctx->active_jit_capture == jit) poly_jit_cancel_capture(jit);
    return -1;
  }

  poly_jit_clear(jit);
  if (n_inputs > 0) {
    jit->logical_inputs = calloc((size_t)n_inputs, sizeof(*jit->logical_inputs));
    jit->input_buffers = calloc((size_t)n_inputs, sizeof(*jit->input_buffers));
    jit->input_views = calloc((size_t)n_inputs, sizeof(*jit->input_views));
    jit->validated_static_roots = calloc((size_t)n_inputs, sizeof(*jit->validated_static_roots));
    jit->input_dtypes = calloc((size_t)n_inputs, sizeof(*jit->input_dtypes));
    jit->input_devices = calloc((size_t)n_inputs, sizeof(*jit->input_devices));
    jit->input_shapes = calloc((size_t)n_inputs, sizeof(*jit->input_shapes));
    if (!jit->logical_inputs || !jit->input_buffers || !jit->input_views ||
        !jit->validated_static_roots || !jit->input_dtypes || !jit->input_devices ||
        !jit->input_shapes) {
      poly_jit_clear(jit);
      return -1;
    }
  }
  jit->n_inputs = n_inputs;
  for (int i = 0; i < n_inputs; i++) {
    if (!inputs[i] || inputs[i]->owner_ctx != jit->ctx) {
      poly_jit_clear(jit);
      return -1;
    }
    PolyUOp *buf = poly_jit_tensor_buffer(inputs[i]);
    if (!buf) {
      poly_jit_clear(jit);
      return -1;
    }
    if (poly_jit_input_index(jit, buf) >= 0) {
      poly_jit_clear(jit);
      return -1;
    }
    PolyUOp *logical = inputs[i]->uop_logical;
    if (!poly_jit_capture_input_spec(jit, i, inputs[i], buf) ||
        (logical && poly_uop_retain(jit->ctx, logical) != 0)) {
      poly_jit_clear(jit);
      return -1;
    }
    jit->logical_inputs[i] = logical;
  }
  jit->first_local_order = jit->ctx->next_tensor_order;
  jit->capturing = CAPTURE_AUTHORING;
  jit->ctx->active_jit_capture = jit;
  return 0;
}

int poly_jit_finish_authoring(PolyJit *jit) {
  if (!jit || jit->capturing != CAPTURE_AUTHORING) return -1;
  jit->capturing = CAPTURE_DRAINING;
  return 0;
}

/* Capture immutable expressions, never mutable view handles. Every returned
 * alias gets a new owner on replay. Computed outputs keep their handles and
 * the compiled storage, even when their portable expressions must change. */
int poly_jit_register_output(PolyJit *jit, PolyTensor *tensor, int slot) {
  if (!jit || !jit->capturing || !poly_tensor_roots_owned_by_ctx(jit->ctx, tensor) || slot < -1 ||
      slot >= jit->n_inputs || jit->n_outputs == INT_MAX)
    return -1;
  PolyCtx *ctx = jit->ctx;
  if (slot >= 0 && poly_tensor_jit_view_base(tensor) != jit->input_buffers[slot]) return -1;
  PolyUOp *physical = tensor->uop_physical, *logical = tensor->uop_logical;
  PolyUOp *roots[] = {physical, logical};
  PolyUOp **bound = NULL;
  int n_bound = 0;
  for (int j = 0; j < 2; j++) {
    if (!roots[j] || (j && roots[j] == physical)) continue;
    int count = 0;
    PolyUOp **nodes = poly_uop_toposort_alloc(NULL, roots[j], &count);
    if (!nodes) goto fail;
    for (int i = 0; i < count; i++) {
      if (!poly_uop_is_bound_var(nodes[i])) continue;
      PolyUOp **more =
          n_bound < INT_MAX ? realloc(bound, (size_t)(n_bound + 1) * sizeof(*more)) : NULL;
      if (!more) {
        poly_uop_toposort_free(nodes);
        goto fail;
      }
      bound = more;
      bound[n_bound++] = nodes[i];
    }
    poly_uop_toposort_free(nodes);
  }
  /* Most outputs are static buffers with retired (or absent) history. */
  if (slot < 0 && !n_bound && (!logical || tensor->logical_policy != POLY_LOGICAL_ALWAYS)) return 0;
  JitOutput *outputs = realloc(jit->outputs, (size_t)(jit->n_outputs + 1) * sizeof(*outputs));
  if (!outputs) goto fail;
  jit->outputs = outputs;
  if (poly_uop_retain(ctx, physical) != 0) goto fail;
  if (logical && poly_uop_retain(ctx, logical) != 0) {
    poly_uop_release(ctx, physical);
    goto fail;
  }
  PolyTensor *target = slot < 0 ? poly_tensor_retain(tensor) : NULL;
  if (slot < 0 && !target) {
    poly_uop_release(ctx, physical);
    poly_uop_release(ctx, logical);
    goto fail;
  }
  outputs[jit->n_outputs++] = (JitOutput
  ){physical,
    logical,
    bound,
    n_bound,
    slot,
    target,
    NULL,
    tensor->logical_policy,
    tensor->logical_state};
  return jit->n_outputs;
fail:
  free(bound);
  return -1;
}

PolyTensor *poly_jit_take_output(PolyJit *jit, int index) {
  if (!jit || !jit->captured || index <= 0 || index > jit->n_outputs) return NULL;
  JitOutput *out = &jit->outputs[index - 1];
  if (out->slot < 0) return NULL;
  PolyTensor *result = out->pending;
  out->pending = NULL;
  return result;
}

static int jit_prepare_output(
    PolyJit *jit,
    JitOutput *out,
    PolyTensor **inputs,
    PolyUOp **buffers,
    PolyVarBinding *bindings,
    int n_bindings
) {
  PolyCtx *ctx = jit->ctx;
  int slot = out->slot;
  if (out->n_bound > INT_MAX - jit->n_inputs) return -1;
  size_t cap = (size_t)out->n_bound + jit->n_inputs;
  PolyUOp *local[32];
  PolyUOp **from = cap <= 16 ? local : malloc(2 * cap * sizeof(*from));
  if (!from) return -1;
  PolyUOp **to = from + cap;
  int n = 0, rc = -1;
  for (int i = 0; i < out->n_bound; i++) {
    PolyUOp *u = out->bound[i];
    for (int j = 0; j < n_bindings; j++) {
      if (!poly_jit_same_var(u->src[0], bindings[j].var)) continue;
      PolyUOp *now = poly_uop_bind(ctx, u->src[0], bindings[j].value);
      if (!now) goto done;
      if (now != u) {
        from[n] = u;
        to[n++] = now;
      }
      break;
    }
  }
  int variables = n;
  if (slot >= 0) {
    PolyUOp *old = jit->input_buffers[slot], *now = buffers[slot];
    if (!poly_dtype_eq(old->dtype, now->dtype) ||
        poly_uop_numel(ctx, old) != poly_uop_numel(ctx, now))
      goto done;
    from[n] = old;
    to[n++] = now;
  }
  PolyUOp *physical = NULL, *logical = NULL;
  if (poly_uop_substitute_many_walk(ctx, &out->physical, 1, from, to, n, &physical)) goto done;
  if (out->logical) {
    /* Substitute whole logical arguments, including computed inputs. Never
     * replace a logical root with its materialized physical buffer. */
    n = variables;
    for (int i = 0; i < jit->n_inputs; i++) {
      if (slot >= 0 && slot != i) continue;
      PolyUOp *old = jit->logical_inputs[i];
      if (!old) continue;
      if (!inputs[i]->uop_logical) goto done;
      from[n] = old;
      to[n++] = inputs[i]->uop_logical;
    }
    if (poly_uop_substitute_many_walk(ctx, &out->logical, 1, from, to, n, &logical)) goto done;
  }
  PolyTensor *owner = slot >= 0 ? inputs[slot] : out->target;
  /* A realized bitcast can be physically usable without an exact portable
   * resource. Its state belongs to the result, independently of the input. */
  if (logical && ctx->logical_policy == POLY_LOGICAL_NEVER) goto done;
  if (out->target && (out->target->uop_logical != NULL) != (logical != NULL)) goto done;
  out->pending =
      poly_tensor_create_with_roots(ctx, logical, physical, POLY_TENSOR_VALUE, owner->device);
  if (!out->pending) goto done;
  if (slot >= 0) poly_tensor_inherit_view(out->pending, owner);
  out->pending->logical_policy = out->policy;
  out->pending->logical_state = out->state;
  rc = 0;
done:
  if (from != local) free(from);
  return rc;
}

static int jit_bind_writes(PolyJit *jit) {
  poly_map_destroy(jit->write_index);
  jit->write_index = NULL;
  int count = 0;
  for (int i = 0; i < jit->n_writes; i++) {
    PolyTensor *t = jit->writes[i].tensor;
    if (!t || t->order >= jit->first_local_order ||
        poly_jit_input_index(jit, poly_tensor_jit_view_base(t)) >= 0)
      continue;
    PolyUOp *root = t->uop_physical;
    if (!root || poly_uop_retain(jit->ctx, root)) return -1;
    if (!poly_tensor_retain(t)) {
      poly_uop_release(jit->ctx, root);
      return -1;
    }
    jit->writes[count++] = (JitWrite){t, root};
  }
  jit->n_writes = count;
  return 0;
}

static int poly_jit_end_capture_impl(PolyJit *jit, PolyTensor **live_tensors, int n_live_tensors) {
  if (!jit || !jit->ctx || !jit->capturing || n_live_tensors < 0 ||
      (n_live_tensors > 0 && !live_tensors))
    return -1;
  /* A returned value need not depend on state updates (e.g. BatchNorm).
   * Include only live writes issued by this capture that still need a schedule. */
  if (jit->n_writes) {
    PolyTensor **writes = malloc((size_t)jit->n_writes * 2 * sizeof(*writes));
    if (!writes) {
      poly_jit_cancel_capture(jit);
      return -1;
    }
    int n = 0;
    for (int i = 0; i < jit->n_writes; i++) {
      PolyTensor *t = jit->writes[i].tensor;
      if (t && t->uop_physical && poly_uop_base(t->uop_physical)->op == POLY_OP_AFTER)
        writes[n++] = t;
    }
    int rc = n ? poly_realize_tensors_in_scope(jit->ctx, writes, n, writes + n, true) : 0;
    free(writes);
    if (rc != 0) {
      poly_jit_cancel_capture(jit);
      return -1;
    }
  }
  if (jit->ctx->active_jit_capture == jit) jit->ctx->active_jit_capture = NULL;
  jit->capturing = CAPTURE_OFF;
  /* TinyJit checks for empty capture before lowering and the first execution.
   * Each fallback leaves a more specific diagnostic from that stage intact. */
  if (!jit->n_linears) {
    poly_error_set(jit->ctx, "JIT_CAPTURE_FAILED", "jit.capture", "didn't JIT anything");
  } else if (jit_bind_writes(jit) != 0) {
    poly_error_set(jit->ctx, "JIT_CAPTURE_FAILED", "jit.capture", "cannot retain captured state");
  } else if (poly_jit_build_captured_linear(jit, live_tensors, n_live_tensors) != 0) {
    poly_error_set(
        jit->ctx, "JIT_CAPTURE_FAILED", "jit.lower", "failed to prepare captured JIT schedule"
    );
  } else if (poly_jit_run_captured_linear(jit, jit->input_buffers, NULL, NULL, 0) != 0) {
    poly_error_set(
        jit->ctx, "JIT_CAPTURE_FAILED", "jit.execute",
        "first execution of captured JIT schedule failed"
    );
  } else {
    jit->captured = true;
    return 0;
  }
  poly_jit_clear(jit);
  return -1;
}

void poly_jit_cancel_capture(PolyJit *jit) {
  if (!jit || !jit->capturing) return;
  if (jit->ctx && jit->ctx->active_jit_capture == jit) jit->ctx->active_jit_capture = NULL;
  jit->capturing = CAPTURE_OFF;
  poly_jit_clear(jit);
}

bool poly_jit_is_captured(PolyJit *jit) {
  return jit && jit->captured;
}

bool poly_jit_is_capturing(PolyJit *jit) {
  return jit && jit->capturing;
}

int poly_jit_schedule_count(PolyJit *jit) {
  if (!jit) return 0;
  return jit->captured ? jit->n_recorded_linears : jit->n_linears;
}

PolyUOp *poly_jit_captured_linear(PolyJit *jit) {
  return jit ? jit->captured_linear : NULL;
}

/* Current Tinygrad _TinyJit.add_linear. */
int poly_jit_record_linear(
    PolyJit *jit,
    PolyUOp *linear,
    PolyVarBinding *var_bindings,
    int n_var_bindings
) {
  if (!jit || !jit->capturing || !linear || linear->op != POLY_OP_LINEAR || n_var_bindings < 0 ||
      (n_var_bindings > 0 && !var_bindings))
    return -1;
  if (jit->n_linears >= jit->linears_cap) {
    int new_cap = jit->linears_cap ? jit->linears_cap * 2 : 4;
    PolyUOp **new_linears = realloc(jit->linears, (size_t)new_cap * sizeof(*new_linears));
    if (!new_linears) return -1;
    jit->linears = new_linears;
    jit->linears_cap = new_cap;
  }
  for (int i = 0; i < n_var_bindings; i++) {
    int before = jit->n_var_bindings;
    if (poly_jit_append_var_binding(
            &jit->var_bindings, &jit->n_var_bindings, &jit->var_bindings_cap, var_bindings[i].var,
            var_bindings[i].value
        ) != 0)
      return -1;
    if (jit->n_var_bindings != before && poly_uop_retain(jit->ctx, var_bindings[i].var) != 0) {
      jit->n_var_bindings--;
      return -1;
    }
  }
  /* Current _TinyJit.add_linear keeps every LINEAR live until capture creates
   * CapturedJit (engine/jit.py:193-209,250-281). This retain is C ownership
   * mechanics for the same interval. */
  if (poly_uop_retain(jit->ctx, linear) != 0) return -1;
  jit->linears[jit->n_linears++] = linear;
  return 0;
}

static int poly_jit_override_var_binding(
    PolyVarBinding **items,
    int *n_items,
    int *cap_items,
    PolyUOp *var,
    int64_t value
) {
  for (int i = 0; i < *n_items; i++) {
    if (!poly_jit_same_var((*items)[i].var, var)) continue;
    (*items)[i].value = value;
    return 0;
  }
  return poly_jit_append_var_binding(items, n_items, cap_items, var, value);
}

/* Pinned CapturedJit._written_uops: exclude read/write arguments and PARAMs.
 * Build once, so ordinary replay only performs identity-set lookups. */
static int poly_jit_written_uops(PolyJit *jit) {
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(jit->ctx, jit->captured_linear, &n);
  if (!topo) return -1;
  jit->written_uops = poly_map_new(16);
  int rc = -1;
  for (int i = 0; i < n; i++) {
    PolyUOp *call = topo[i];
    if (call->op != POLY_OP_CALL) continue;
    int argc = poly_call_n_buffer_args(call);
    if (argc <= 0) continue;
    bool *roles = calloc((size_t)argc, 2 * sizeof(*roles));
    if (!roles) goto done;
    if (poly_call_get_outs_ins(jit->ctx, call, roles, roles + argc, argc) != 0) {
      free(roles);
      goto done;
    }
    for (int k = 0; k < argc; k++) {
      if (!roles[k] || roles[argc + k]) continue;
      PolyUOp *u = poly_call_buffer_arg(call, k), *base;
      PolyShape shape;
      int64_t numel;
      size_t offset;
      if (poly_uop_contiguous_view_info(jit->ctx, u, &base, &shape, &numel, &offset)) u = base;
      if (u && u->op == POLY_OP_BUFFER)
        poly_map_set(jit->written_uops, poly_ptr_hash(u), u, u, poly_ptr_eq);
    }
    free(roles);
  }
  rc = 0;
done:
  poly_uop_toposort_free(topo);
  return rc;
}

/* Pinned engine/jit.py _copy_input emits a same-device COPY CALL. The returned
 * buffer owns a retain until the enclosing replay finishes, including errors. */
static PolyUOp *poly_jit_copy_input(PolyJit *jit, PolyUOp *u) {
  PolyCtx *ctx = jit->ctx;
  PolyUOp *device = poly_uop_device_uop_cached(ctx, u, NULL);
  if (!device) return NULL;
  PolyUOp *copy = poly_uop_new_buffer(
      ctx, device, poly_uop_numel(ctx, u), u->dtype, poly_ctx_next_unique_id(ctx)
  );
  if (!copy || poly_uop_retain(ctx, copy) != 0) return NULL;
  PolyUOp *body = poly_uop_copy_to_device(ctx, u, device);
  PolyUOp *args[] = {copy, u};
  PolyUOp *call = body ? poly_uop_call(ctx, body, args, 2) : NULL;
  PolyUOp *linear =
      call ? poly_uop(ctx, POLY_OP_LINEAR, POLY_VOID, &call, 1, poly_arg_none()) : NULL;
  if (!linear || poly_run_linear(ctx, linear, NULL, 0, NULL, 0, true, false, false) != 0) {
    poly_uop_release(ctx, copy);
    return NULL;
  }
  return copy;
}

static int poly_jit_run_captured_linear(
    PolyJit *jit,
    PolyUOp **current_inputs,
    PolyTensor **inputs,
    PolyVarBinding *var_bindings,
    int n_var_bindings
) {
  if (!jit || !jit->captured_linear || (jit->n_inputs > 0 && !current_inputs)) return -1;
  PolyVarBinding *effective = NULL;
  PolyUOp **concrete = NULL;
  int rc = -1;
  int n_effective = 0, cap_effective = 0;
  for (int i = 0; i < jit->n_var_bindings; i++)
    if (poly_jit_override_var_binding(
            &effective, &n_effective, &cap_effective, jit->var_bindings[i].var,
            jit->var_bindings[i].value
        ) != 0)
      goto fail;
  for (int i = 0; i < n_var_bindings; i++)
    if (poly_jit_override_var_binding(
            &effective, &n_effective, &cap_effective, var_bindings[i].var, var_bindings[i].value
        ) != 0)
      goto fail;
  /* A variable-only replay can pass a null Tensor array. Capture itself
   * runs the original outputs before the captured flag is set. */
  if (jit->captured) {
    for (int i = 0; i < jit->n_outputs; i++) {
      JitOutput *out = &jit->outputs[i];
      poly_tensor_release(out->pending);
      out->pending = NULL;
      if (jit_prepare_output(jit, out, inputs, current_inputs, effective, n_effective)) goto fail;
    }
  }
  if (!jit->written_uops && poly_jit_written_uops(jit) != 0) goto fail;
  for (int i = 0; i < jit->n_inputs; i++) {
    PolyUOp *u = current_inputs[i];
    if (!poly_map_get(jit->written_uops, poly_ptr_hash(u), u, poly_ptr_eq)) continue;
    if (!concrete) {
      concrete = malloc((size_t)jit->n_inputs * sizeof(*concrete));
      if (!concrete) goto fail;
      memcpy(concrete, current_inputs, (size_t)jit->n_inputs * sizeof(*concrete));
    }
    PolyUOp *copy = poly_jit_copy_input(jit, u);
    if (!copy) goto fail;
    concrete[i] = copy;
  }
  rc = poly_run_linear(
      jit->ctx, jit->captured_linear, effective, n_effective, concrete ? concrete : current_inputs,
      jit->n_inputs, true, true, false
  );
fail:
  for (int i = 0; jit->captured && i < jit->n_outputs; i++) {
    JitOutput *out = &jit->outputs[i];
    if (rc == 0 && out->slot >= 0) continue;
    if (rc == 0 && poly_tensor_replace_roots(
                       jit->ctx, out->target, out->pending->uop_logical, out->pending->uop_physical,
                       out->target->role, out->target->device
                   ))
      rc = -1;
    poly_tensor_release(out->pending);
    out->pending = NULL;
  }
  if (concrete) {
    for (int i = 0; i < jit->n_inputs; i++)
      if (concrete[i] != current_inputs[i]) poly_uop_release(jit->ctx, concrete[i]);
    free(concrete);
  }
  free(effective);
  return rc;
}

static int poly_jit_run_with_vars_impl(
    PolyJit *jit,
    PolyTensor **inputs,
    int n_inputs,
    PolyVarBinding *var_bindings,
    int n_var_bindings
) {
  if (!jit || !jit->captured || !jit->ctx || (n_inputs > 0 && !inputs) || n_var_bindings < 0 ||
      (n_var_bindings > 0 && !var_bindings))
    return -1;
  if (n_inputs != jit->n_inputs) return jit->strict_shapes ? -3 : -1;
  for (int i = 0; i < jit->n_writes; i++) {
    JitWrite *w = &jit->writes[i];
    if (w->tensor->uop_physical != w->root) {
      poly_error_set(
          jit->ctx, "JIT_STATE_CHANGED", "jit.replay",
          "captured state changed storage or has a pending write. Reset the JIT"
      );
      return -1;
    }
  }
  bool timing = poly_debug_at_least(7);
  double t0 = timing ? poly_now_ms() : 0.0;
  int ret = -1;
  PolyVarBinding *effective_bindings = NULL;
  int n_effective_bindings = 0, cap_effective_bindings = 0;
  PolyUOp *current_inputs_stack[16];
  PolyUOp **current_inputs = current_inputs_stack;
  if (n_inputs > (int)(sizeof(current_inputs_stack) / sizeof(current_inputs_stack[0]))) {
    current_inputs = calloc((size_t)n_inputs, sizeof(*current_inputs));
    if (!current_inputs) return -1;
  }

  /* Keep the buffer identities from duplicate admission. Input tensors own
   * these roots throughout validation and execution. */
  ret = poly_jit_prepare_inputs_impl(jit->ctx, inputs, n_inputs, true, current_inputs);
  if (ret != 0) goto cleanup;
  ret = -1;
  for (int i = 0; i < n_inputs; i++) {
    if (!poly_jit_input_matches_spec(
            jit, i, inputs[i], current_inputs[i], &effective_bindings, &n_effective_bindings,
            &cap_effective_bindings
        )) {
      ret = jit->strict_shapes ? -3 : -1;
      goto cleanup;
    }
  }
  for (int i = 0; i < n_var_bindings; i++) {
    if (poly_jit_append_var_binding(
            &effective_bindings, &n_effective_bindings, &cap_effective_bindings,
            var_bindings[i].var, var_bindings[i].value
        ) != 0)
      goto cleanup;
  }
  double t_inputs = timing ? poly_now_ms() : 0.0;

  ret = poly_jit_run_captured_linear(
      jit, current_inputs, inputs, effective_bindings, n_effective_bindings
  );
  if (timing) {
    double t_done = poly_now_ms();
    fprintf(
        stderr,
        "[polygrad:jit_run] path=retained inputs=%d input_check=%.3fms run=%.3fms "
        "total=%.3fms ret=%d\n",
        n_inputs, t_inputs - t0, t_done - t_inputs, t_done - t0, ret
    );
    fflush(stderr);
  }

cleanup:
  free(effective_bindings);
  if (current_inputs != current_inputs_stack) free(current_inputs);
  return ret;
}

int poly_jit_run(PolyJit *jit, PolyTensor **inputs, int n_inputs) {
  return poly_jit_run_with_vars(jit, inputs, n_inputs, NULL, 0);
}

/* Admission, execution outcome and first-cause ownership are shared by capture
 * and replay. Non-executing input probes remain side-effect-free while another
 * Wasm call is suspended. */
static void jit_operation_end(PolyCtx *ctx, PolyErrorScope *scope, uint64_t epoch, int status) {
  if (status) {
    poly_error_set(
        ctx,
        status == -2   ? "JIT_DUPLICATE_INPUT"
        : status == -3 ? "JIT_ARGUMENT_MISMATCH"
                       : "JIT_OPERATION_FAILED",
        "jit",
        status == -2   ? "duplicate inputs to JIT"
        : status == -3 ? "args mismatch in JIT"
                       : "JIT input preparation or replay failed"
    );
    poly_error_outcome(ctx, ctx->execution_write_epoch != epoch ? 2 : 1);
  }
  poly_error_end(ctx, scope, status);
}

int poly_jit_prepare_inputs(PolyCtx *ctx, PolyTensor **inputs, int n_inputs, bool realize) {
  if (!ctx) return -1;
  if (!realize) return poly_jit_prepare_inputs_impl(ctx, inputs, n_inputs, realize, NULL);
  PolyCtx *owner = ctx;
  PolyErrorScope scope;
  uint64_t epoch = owner->execution_write_epoch;
  poly_error_begin(owner, &scope, "poly_jit_prepare_inputs");
  int result = poly_jit_prepare_inputs_impl(ctx, inputs, n_inputs, realize, NULL);
  jit_operation_end(owner, &scope, epoch, result);
  return result;
}
int poly_jit_begin_capture(PolyJit *jit, PolyTensor **inputs, int n_inputs) {
  if (!jit || !jit->ctx) return -1;
  PolyCtx *owner = jit->ctx;
  PolyErrorScope scope;
  uint64_t epoch = owner->execution_write_epoch;
  poly_error_begin(owner, &scope, "poly_jit_begin_capture");
  int result = poly_jit_begin_capture_impl(jit, inputs, n_inputs);
  jit_operation_end(owner, &scope, epoch, result);
  return result;
}
int poly_jit_end_capture(PolyJit *jit, PolyTensor **live_tensors, int n_live_tensors) {
  if (!jit || !jit->ctx) return -1;
  PolyCtx *owner = jit->ctx;
  PolyErrorScope scope;
  uint64_t epoch = owner->execution_write_epoch;
  poly_error_begin(owner, &scope, "poly_jit_end_capture");
  int result = poly_jit_end_capture_impl(jit, live_tensors, n_live_tensors);
  jit_operation_end(owner, &scope, epoch, result);
  return result;
}
int poly_jit_run_with_vars(
    PolyJit *jit,
    PolyTensor **inputs,
    int n_inputs,
    PolyVarBinding *var_bindings,
    int n_var_bindings
) {
  if (!jit || !jit->ctx) return -1;
  PolyCtx *owner = jit->ctx;
  PolyErrorScope scope;
  uint64_t epoch = owner->execution_write_epoch;
  poly_error_begin(owner, &scope, "poly_jit_run_with_vars");
  int result = poly_jit_run_with_vars_impl(jit, inputs, n_inputs, var_bindings, n_var_bindings);
  jit_operation_end(owner, &scope, epoch, result);
  return result;
}
