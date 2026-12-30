/* jit.c -- tinygrad-style JIT capture/replay for raw Tensor realizes. */

#include "../error.h"
#include "engine/jit.h"
#include "engine/realize.h"
#include "engine/schedule.h"
#include "uop/ops.h"
#include "codegen/codegen.h"
#include "ctx.h"
#include "device.h"
#include "mixin/elementwise.h"
#include "uop/upat.h"
#include "schedule/memory.h"
#include "schedule/schedule.h"
#include "tensor_internal.h"
#include "utils.h"

#include <limits.h>
#include <stdlib.h>

/* A gradient read before reset is an input. An assignment or reset defines
 * an output. A pure accumulation uses the same slot for both. Keep these
 * bindings only on the captured program. */
typedef struct {
  PolyTensor *owner, *input, *output, **terms;
  PolyUOp *from[2], *result[2], *initial_call;
  int arg, index, n_terms;
  bool reset, add, omit;
} JitGrad;

struct PolyJit {
  PolyCtx *ctx;
  PolyUOp **input_buffers;
  PolyUOp **input_views;
  PolyUOp **validated_static_roots;
  PolyDType *input_dtypes;
  PolyUOp **input_devices;
  PolyShape *input_shapes;
  int n_inputs, n_args;
  uint64_t *arg_orders;
  JitGrad *grads;
  int n_grads, grad_cap;
  bool reads_grad;
  uint64_t first_local;
  PolyTensor **writes;
  int n_writes, writes_cap;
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
  bool capturing;
  bool captured;
};

static int poly_jit_run_captured_linear(
    PolyJit *jit,
    PolyUOp **current_inputs,
    PolyVarBinding *var_bindings,
    int n_var_bindings
);

/* A pending reduction can write the final accumulator layout directly.
 * A realized gradient keeps its storage, including caller-supplied views. */
static int jit_grad_layout(PolyTensor *grad) {
  PolyUOp *u = grad->uop_physical, *base = u ? poly_uop_base(u) : NULL;
  if (!base || base == u || base->op != POLY_OP_REDUCE) return 0;
  PolyCtx *ctx = grad->owner_ctx;
  return poly_tensor_set_physical(ctx, grad, poly_uop_contiguous(ctx, u), grad->role, grad->device);
}

/* Only tensors visible on entry can carry state to the next call. Keep
 * their handles through realization, then let LINEAR own the buffers. */
int poly_jit_record_effect(PolyCtx *ctx, PolyTensor *owner, PolyTensor *value) {
  if (!ctx || !owner || !value || owner->owner_ctx != ctx || value->owner_ctx != ctx) return -1;
  PolyJit *jit = ctx->jit_effects;
  if (!jit) return 0;
  if (owner == value && owner->order >= jit->first_local) return 0;
  if (jit->n_writes && jit->writes[jit->n_writes - 1] == value) return 1;
  if (jit->n_writes == jit->writes_cap) {
    int cap = jit->writes_cap ? 2 * jit->writes_cap : 8;
    PolyTensor **writes = realloc(jit->writes, (size_t)cap * sizeof(*writes));
    if (!writes) return -1;
    jit->writes = writes;
    jit->writes_cap = cap;
  }
  if (owner != value && value->order >= jit->first_local && jit_grad_layout(value)) return -1;
  jit->writes[jit->n_writes++] = poly_tensor_retain(value);
  return 1;
}

static void poly_jit_drop_writes(PolyJit *jit) {
  if (jit->ctx->jit_effects == jit) jit->ctx->jit_effects = NULL;
  for (int i = 0; i < jit->n_writes; i++)
    poly_tensor_release(jit->writes[i]);
  free(jit->writes);
  jit->writes = NULL;
  jit->n_writes = jit->writes_cap = 0;
}

static void jit_drop_terms(JitGrad *g) {
  for (int i = 0; i < g->n_terms; ++i)
    poly_tensor_release(g->terms[i]);
  free(g->terms);
  g->terms = NULL;
  g->n_terms = 0;
}

static void poly_jit_clear(PolyJit *jit) {
  if (!jit) return;
  poly_jit_drop_writes(jit);
  for (int i = 0; i < jit->n_grads; ++i) {
    JitGrad *g = jit->grads + i;
    if (g->initial_call) {
      /* Capture was cancelled before the caller's gradient was initialized. */
      poly_tensor_replace_roots(
          jit->ctx, g->input, g->from[1], g->from[0], g->input->role, g->input->device
      );
      poly_uop_release(jit->ctx, g->initial_call);
    }
    poly_tensor_release(g->owner);
    jit_drop_terms(g);
    poly_tensor_release(g->input);
    poly_tensor_release(g->output);
    for (int j = 0; j < 2; ++j) {
      poly_uop_release(jit->ctx, g->from[j]);
      poly_uop_release(jit->ctx, g->result[j]);
    }
  }
  free(jit->grads);
  free(jit->arg_orders);
  jit->grads = NULL;
  jit->arg_orders = NULL;
  jit->n_args = jit->n_grads = jit->grad_cap = 0;
  jit->reads_grad = false;
  if (jit->written_uops) poly_map_destroy(jit->written_uops);
  jit->written_uops = NULL;
  if (jit->captured_root_retained && jit->ctx && jit->captured_linear)
    poly_uop_release(jit->ctx, jit->captured_linear);
  for (int i = 0; jit->ctx && i < jit->n_linears; i++)
    poly_uop_release(jit->ctx, jit->linears[i]);
  for (int i = 0; jit->ctx && i < jit->n_inputs; i++) {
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
  PolyUOp *current = poly_tensor_view_base(poly_tensor_uop(tensor));
  while (current && current->n_src && current->op == POLY_OP_UNSHARD)
    current = poly_tensor_view_base(current->src[0]);
  return current;
}

static PolyUOp *poly_jit_tensor_buffer(PolyTensor *tensor) {
  PolyUOp *base = poly_jit_tensor_base(tensor);
  /* Only resolve this alias after input realization. A pending
   * STAGE may still need a copy, and must pass the readiness check. */
  if (base && poly_uop_is_contiguous(base)) base = poly_tensor_jit_view_base(tensor);
  return (PolyUOp *)poly_uop_get_buffer_identity(base);
}

static int poly_jit_realize_pending(PolyCtx *ctx, PolyTensor **inputs, int n_inputs, bool realize) {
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
  return 0;
}

static JitGrad *jit_grad(PolyJit *jit, PolyTensor *owner) {
  for (int i = 0; i < jit->n_grads; ++i)
    if (jit->grads[i].owner == owner) return jit->grads + i;
  if (jit->n_grads == jit->grad_cap) {
    int cap = jit->grad_cap ? 2 * jit->grad_cap : 8;
    JitGrad *slots = realloc(jit->grads, (size_t)cap * sizeof(*slots));
    if (!slots) return NULL;
    jit->grads = slots;
    jit->grad_cap = cap;
  }
  JitGrad *g = jit->grads + jit->n_grads++;
  *g = (JitGrad){.owner = poly_tensor_retain(owner), .arg = -1, .index = -1};
  for (int i = 0; i < jit->n_args; ++i)
    if (owner->order == jit->arg_orders[i]) g->arg = i;
  return g;
}

/* A new accumulator is a replay input even when its first value is zero.
 * Initializing its storage must never record a zeroing kernel in LINEAR. */
static PolyTensor *jit_zero_grad(PolyTensor *t) {
  PolyCtx *ctx = t->owner_ctx;
  PolyShape sh = poly_uop_max_shape_cached(ctx, t->uop_physical);
  PolyDType dtype = t->uop_physical->dtype;
  PolyTensor *zero = poly_tensor_empty(ctx, dtype, sh.dims, sh.ndim, poly_tensor_device(t));
  PolyUOp *buf = zero ? poly_jit_tensor_buffer(zero) : NULL;
  int64_t n = poly_shape_numel(sh);
  int size = poly_dtype_itemsize(dtype);
  if (!buf || n < 0 || size <= 0 || (uint64_t)n > SIZE_MAX / size ||
      poly_buffer_ensure_allocated(ctx, buf, poly_tensor_device(t)))
    goto fail;
  if (n) {
    void *zeros = calloc(n, size);
    int rc = zeros ? poly_buffer_copyin(ctx, buf, zeros, (size_t)n * size) : -1;
    free(zeros);
    if (rc) goto fail;
  }
  return zero;
fail:
  poly_tensor_release(zero);
  return NULL;
}

static int jit_keep_grad(PolyUOp **roots, PolyTensor *t) {
  if (poly_uop_retain(t->owner_ctx, t->uop_physical)) return -1;
  roots[0] = t->uop_physical;
  if (t->uop_logical && poly_uop_retain(t->owner_ctx, t->uop_logical)) return -1;
  roots[1] = t->uop_logical;
  return 0;
}

static int jit_resolve_grad(PolyJit *jit, JitGrad *g, bool read) {
  PolyTensor *t = g->owner;
  if (!g->reset && !g->input && (g->n_terms || t->grad)) {
    if (!t->grad) {
      t->grad = jit_zero_grad(t);
      if (!t->grad) return -1;
    }
    PolyTensor *grad = t->grad;
    g->input = poly_tensor_retain(grad);
    if (jit->capturing && poly_jit_realize_pending(jit->ctx, &grad, 1, false)) {
      /* A synchronous .grad read can bind storage, but cannot wait for WebGPU.
       * Keep its producer separate from the step and run it once at capture end. */
      if (jit_keep_grad(g->from, grad) || jit_grad_layout(grad)) return -1;
      PolyUOp *out, *call = poly_transform_to_call(jit->ctx, &grad->uop_physical, 1, &out);
      if (!call || poly_uop_retain(jit->ctx, call)) return -1;
      g->initial_call = call;
      if (poly_tensor_set_physical(jit->ctx, grad, out, grad->role, grad->device)) return -1;
    }
    g->add = g->n_terms != 0;
  }
  if (!g->n_terms) return 0;
  /* Reading a backward result selects the requested derivatives. Flushing
   * an old slot on reset or at capture end must not select anything. */
  if (read) jit->reads_grad = true;
  for (int i = 0; i < g->n_terms; ++i)
    if (poly_tensor_add_grad(t, g->terms[i])) return -1;
  jit_drop_terms(g);
  return poly_jit_record_effect(jit->ctx, t, t->grad) < 0 ? -1 : 0;
}

int poly_jit_grad_event(PolyTensor *owner, PolyTensor *term, bool replace) {
  PolyJit *jit = owner->owner_ctx->jit_effects;
  if (!jit) return 0;
  if (owner->order >= jit->first_local) {
    /* An async callback may return a gradient after awaiting its step.
     * Resolve only slots authored on the initial stack. */
    if (!jit->first_local && !term && !replace)
      for (int i = 0; i < jit->n_grads; ++i)
        if (jit->grads[i].owner == owner) return jit_resolve_grad(jit, jit->grads + i, true);
    return 0;
  }
  JitGrad *g = jit_grad(jit, owner);
  if (!g) return -1;
  if (term && !replace) {
    /* Another backward is not a read. Delay the additions until the slot
     * is consumed, preserving (old + first) + second and its rounding. */
    PolyTensor **terms = realloc(g->terms, ((size_t)g->n_terms + 1) * sizeof(*terms));
    if (!terms) return -1;
    g->terms = terms;
    g->terms[g->n_terms++] = poly_tensor_retain(term);
    return 1;
  }
  if (replace) {
    if (g->n_terms && jit_resolve_grad(jit, g, false)) return -1;
    /* An augmented assignment can write the same accumulator back. It
     * still consumes the current slot, even if a later call starts empty. */
    if (term && term == owner->grad) return 0;
    g->reset = true;
    return term && poly_jit_record_effect(jit->ctx, owner, term) < 0 ? -1 : 0;
  }
  return jit_resolve_grad(jit, g, true);
}

static int jit_finish_grads(PolyJit *jit) {
  for (int i = 0; i < jit->n_grads; ++i) {
    JitGrad *g = jit->grads + i;
    PolyTensor *t = g->owner;
    if (g->n_terms && (t->grad_state == POLY_GRAD_INCOMPLETE ||
                       (jit->reads_grad && t->grad_state != POLY_GRAD_SUPPLIED))) {
      g->omit = true;
      jit_drop_terms(g);
      t->grad_state = POLY_GRAD_INCOMPLETE;
    } else if (g->n_terms && jit_resolve_grad(jit, g, false))
      return -1;
    if (g->initial_call) {
      PolyCtx *ctx = jit->ctx;
      PolyVarBinding *vars = NULL;
      int n = 0;
      ctx->active_jit_capture = NULL;
      PolyUOp *linear = poly_create_linear_with_vars(ctx, g->initial_call, &vars, &n);
      int rc = !linear || poly_run_linear(ctx, linear, vars, n, NULL, 0, true, false, false);
      ctx->active_jit_capture = jit;
      free(vars);
      if (rc) return -1;
      poly_uop_release(ctx, g->initial_call);
      g->initial_call = NULL;
      for (int j = 0; j < 2; j++) {
        poly_uop_release(ctx, g->from[j]);
        g->from[j] = NULL;
      }
    }
    if (g->reset && !g->omit) g->output = poly_tensor_retain(t->grad);
  }
  return 0;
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
  int status = poly_jit_realize_pending(ctx, inputs, n_inputs, realize);
  if (status) return status;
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

  /* v0.15 UOp.unbind_all splits the runtime value from the graph key. */
  for (int i = 0; rc == 0 && i < n_topo; i++) {
    PolyUOp *u = topo[i];
    if (!poly_uop_is_bound_var(u)) continue;
    PolyUOp *var = poly_uop_unbind_var(u);
    int64_t value;
    if (poly_uop_bind_value(u, &value) != 0 ||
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

static bool jit_static_view(PolyUOp *u) {
  for (; u && u->op != POLY_OP_BUFFER; u = u->src[0]) {
    if (!u->n_src || u->op == POLY_OP_EXPAND || u->op == POLY_OP_PAD) return false;
    if (poly_uop_literal_movement(u) || u->op == POLY_OP_DETACH) continue;
    if (u->op != POLY_OP_SHRINK) return false;
    for (int i = 1; i < u->n_src; ++i)
      for (int j = 0; j < u->src[i]->n_src; ++j)
        if (u->src[i]->src[j]->op != POLY_OP_CONST) return false;
  }
  return u != NULL;
}

/* Captured kernels index a particular view. An eager backward may instead
 * supply a transpose or slice. Stage only that implicit input and write
 * the result back through the caller's view after a successful replay. */
static bool jit_stage_grad(PolyJit *jit, int i, PolyTensor **arg, PolyUOp **storage) {
  PolyTensor *input = *arg;
  PolyCtx *ctx = jit->ctx;
  PolyUOp *view = jit->input_views[i], *buf = jit->input_buffers[i];
  PolyUOp *root = input->uop_physical;
  PolyUOp *base = poly_tensor_view_base(view);
  if (!base || base->op != POLY_OP_NOOP || !jit_static_view(root)) return false;
  int64_t n = poly_uop_numel(ctx, buf);
  PolyTensor *tmp = poly_tensor_empty(ctx, buf->dtype, &n, 1, input->device);
  if (!tmp) return false;
  PolyUOp *p = NULL, *l = NULL;
  if (poly_uop_substitute_many(ctx, &view, 1, &base, &tmp->uop_physical, 1, &p) ||
      !jit_static_view(p) ||
      (tmp->uop_logical && poly_uop_substitute_many(ctx, &view, 1, &base, &tmp->uop_logical, 1, &l)
      ) ||
      !poly_shape_eq(poly_uop_max_shape_cached(ctx, root), poly_uop_max_shape_cached(ctx, p)) ||
      poly_tensor_replace_roots(ctx, tmp, l, p, tmp->role, tmp->device) ||
      !poly_tensor_assign(ctx, tmp, input) || poly_jit_realize_pending(ctx, &tmp, 1, true)) {
    poly_tensor_release(tmp);
    return false;
  }
  *storage = poly_jit_tensor_buffer(tmp);
  poly_tensor_release(input);
  *arg = tmp;
  return *storage != NULL;
}

static bool poly_jit_input_matches_spec(
    PolyJit *jit,
    int index,
    PolyTensor **arg,
    PolyUOp **storage,
    PolyVarBinding **bindings,
    int *n_bindings,
    int *cap_bindings
) {
  PolyTensor *tensor = *arg;
  PolyUOp *buf = *storage;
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
    return index >= jit->n_args && !n_input_bindings && jit_stage_grad(jit, index, arg, storage);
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

/* Pinned _written_uops excludes read/write arguments. The same CALL
 * analysis distinguishes a recurrence from a one-time fill during pruning. */
static PolyMap *jit_buffers(PolyCtx *ctx, PolyUOp *linear, bool reads) {
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, linear, &n);
  if (!topo) return NULL;
  PolyMap *buffers = poly_map_new(16);
  for (int i = 0; i < n; i++) {
    PolyUOp *call = topo[i];
    if (call->op != POLY_OP_CALL) continue;
    int argc = poly_call_n_buffer_args(call);
    if (argc <= 0) continue;
    bool *roles = calloc((size_t)argc, 2 * sizeof(*roles));
    if (!roles) goto fail;
    if (poly_call_get_outs_ins(ctx, call, roles, roles + argc, argc) != 0) {
      free(roles);
      goto fail;
    }
    for (int k = 0; k < argc; k++) {
      if (reads ? !roles[argc + k] : (!roles[k] || roles[argc + k])) continue;
      PolyUOp *u = poly_call_buffer_arg(call, k), *base;
      PolyShape shape;
      int64_t numel;
      size_t offset;
      if (poly_uop_contiguous_view_info(ctx, u, &base, &shape, &numel, &offset)) u = base;
      if (u && u->op == POLY_OP_BUFFER) poly_map_set(buffers, poly_ptr_hash(u), u, u, poly_ptr_eq);
    }
    free(roles);
  }
  poly_uop_toposort_free(topo);
  return buffers;
fail:
  poly_uop_toposort_free(topo);
  poly_map_destroy(buffers);
  return NULL;
}

/* Current Tinygrad engine/jit.py:prune_linear. */
static int poly_prune_linear(
    PolyJit *jit,
    PolyUOp *linear,
    PolyUOp **kept_out,
    PolyUOp **onetime_out
) {
  PolyCtx *ctx = jit->ctx;
  PolyMap *reads = jit->n_writes ? jit_buffers(ctx, linear, true) : NULL;
  if (jit->n_writes && !reads) return -1;
  PolyUOp **live = NULL, **kept = NULL, **onetime = NULL;
  int n_live = 0, cap_live = 0, n_kept = 0, n_onetime = 0;
  /* A recurrence also consumes the previous invocation's state, even
   * when it is independent of every explicit argument. */
  for (int i = 0; i < jit->n_inputs; i++)
    if (poly_jit_append_unique_buffer(&live, &n_live, &cap_live, jit->input_buffers[i]) < 0)
      goto fail;
  for (int i = 0; i < jit->n_writes; i++) {
    PolyUOp *buf = poly_jit_tensor_buffer(jit->writes[i]);
    if (buf && poly_map_get(reads, poly_ptr_hash(buf), buf, poly_ptr_eq) &&
        poly_jit_append_unique_buffer(&live, &n_live, &cap_live, buf) < 0)
      goto fail;
  }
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
  if (reads) poly_map_destroy(reads);
  free(live);
  free(kept);
  free(onetime);
  return *kept_out && *onetime_out ? 0 : -1;

fail:
  if (reads) poly_map_destroy(reads);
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
    if (poly_prune_linear(jit, big_linear, &kept, &onetime)) return -1;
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
  /* The binding's live wrapper list need not expose C-owned gradients. */
  int cap = n_held;
  for (int i = 0; i < jit->n_writes; ++i) {
    PolyUOp *buf = poly_jit_tensor_buffer(jit->writes[i]);
    if (buf && poly_jit_append_unique_buffer(&held, &n_held, &cap, buf) < 0) {
      free(held);
      return -1;
    }
  }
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

int poly_jit_set_author(PolyJit *jit, bool active) {
  if (!jit || !jit->ctx) return -1;
  if (!active) {
    if (jit->ctx->jit_effects != jit) return -1;
    /* Dispatch may still be recording. No tensor written outside the
     * callback belongs to this invocation. */
    jit->first_local = 0;
    return 0;
  }
  if (jit->captured || jit->capturing || jit->ctx->jit_effects) return -1;
  jit->first_local = jit->ctx->next_tensor_order;
  jit->ctx->jit_effects = jit;
  return 0;
}

/* Gradient buffers use the same PARAM substitution and view checks as
 * ordinary arguments. The public signature still counts only explicit inputs. */
static int jit_reserve_inputs(PolyJit *jit, int n) {
  if (n <= jit->n_inputs) return 0;
#define GROW(field)                                                                                \
  do {                                                                                             \
    void *p = realloc(jit->field, (size_t)n * sizeof(*jit->field));                                \
    if (!p) return -1;                                                                             \
    jit->field = p;                                                                                \
    memset(jit->field + jit->n_inputs, 0, (size_t)(n - jit->n_inputs) * sizeof(*jit->field));      \
  } while (0)
  GROW(input_buffers);
  GROW(input_views);
  GROW(validated_static_roots);
  GROW(input_dtypes);
  GROW(input_devices);
  GROW(input_shapes);
#undef GROW
  return 0;
}

/* Capture immutable roots, not the pending STOREs a caller may later add
 * to a published gradient. The two entries follow the tensor's root policy. */
static int jit_capture_grads(PolyJit *jit) {
  int n = 0;
  for (int i = 0; i < jit->n_grads; ++i)
    if (jit->grads[i].input || (jit->grads[i].arg >= 0 && jit->grads[i].output)) ++n;
  if (n > INT_MAX - jit->n_inputs || jit_reserve_inputs(jit, jit->n_inputs + n)) return -1;
  for (int i = 0; i < jit->n_grads; ++i) {
    JitGrad *g = jit->grads + i;
    PolyTensor *t = g->input ? g->input : g->arg >= 0 ? g->output : NULL;
    if (t) {
      PolyUOp *buf = poly_jit_tensor_buffer(t);
      g->index = poly_jit_input_index(jit, buf);
      if (g->index < 0) {
        g->index = jit->n_inputs++;
        if (!poly_jit_capture_input_spec(jit, g->index, t, buf)) return -1;
      }
    }
    if (g->input && g->index >= jit->n_args && jit_keep_grad(g->from, g->input)) return -1;
    if (g->output && (g->input || g->index < 0) && jit_keep_grad(g->result, g->output)) return -1;
    if (g->arg >= 0) {
      poly_tensor_release(g->owner);
      g->owner = NULL;
    }
  }
  return 0;
}

/* Prepare every argument before dispatch. Missing accumulators are local
 * until the replay succeeds, so a failed shape check cannot publish them. */
static int jit_bind_grads(PolyJit *jit, PolyTensor **args) {
  for (int i = 0; i < jit->n_grads; ++i) {
    JitGrad *g = jit->grads + i;
    if (g->index < 0) continue;
    PolyTensor *t = g->arg < 0 ? g->owner : args[g->arg];
    if (!t || t->owner_ctx != jit->ctx) return -1;
    PolyTensor *input = g->input ? t->grad : NULL;
    if (g->input && (t->grad_state == POLY_GRAD_INCOMPLETE || (!input && !g->add))) return -1;
    if (args[g->index]) {
      if (!input || poly_jit_tensor_buffer(input) != poly_jit_tensor_buffer(args[g->index]))
        return -1;
    } else {
      if (input && jit_grad_layout(input)) return -1;
      args[g->index] = input ? poly_tensor_retain(input) : jit_zero_grad(t);
      if (!args[g->index]) return -1;
    }
  }
  return 0;
}

static int jit_publish_grads(PolyJit *jit, PolyTensor **args) {
  for (int i = 0; i < jit->n_grads; ++i) {
    JitGrad *g = jit->grads + i;
    PolyTensor *t = g->arg < 0 ? g->owner : args[g->arg];
    if (g->index >= 0) {
      PolyTensor *bound = args[g->index];
      if (g->from[0] && t->grad && t->grad != bound) {
        if (poly_jit_tensor_buffer(t->grad) != poly_jit_tensor_buffer(bound) &&
            (!poly_tensor_assign(jit->ctx, t->grad, bound) ||
             poly_jit_realize_pending(jit->ctx, &t->grad, 1, true)))
          return -1;
        bound = t->grad;
      }
      PolyTensor **current = g->input ? &g->input : &g->output;
      if (*current != bound) {
        poly_tensor_release(*current);
        *current = poly_tensor_retain(bound);
      }
    }
    if (g->omit) {
      t->grad_state = POLY_GRAD_INCOMPLETE;
    } else if (g->reset || (g->add && !t->grad)) {
      PolyTensor *out = g->reset ? g->output : args[g->index];
      if (!g->input && g->index >= 0) out = args[g->index];
      if (g->result[0] && out->uop_physical != g->result[0] &&
          poly_tensor_replace_roots(
              jit->ctx, out, g->result[1], g->result[0], out->role, out->device
          ))
        return -1;
      if (t->grad != out) {
        PolyTensor *old = t->grad;
        t->grad = poly_tensor_retain(out);
        poly_tensor_release(old);
      }
      t->grad_state = POLY_GRAD_AUTO;
    }
  }
  return 0;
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
  if (n_inputs && (!(jit->arg_orders = malloc((size_t)n_inputs * sizeof(*jit->arg_orders))) ||
                   jit_reserve_inputs(jit, n_inputs))) {
    poly_jit_clear(jit);
    return -1;
  }
  jit->n_args = jit->n_inputs = n_inputs;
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
    jit->arg_orders[i] = inputs[i]->order;
    if (!poly_jit_capture_input_spec(jit, i, inputs[i], buf)) {
      poly_jit_clear(jit);
      return -1;
    }
  }
  if (poly_jit_set_author(jit, true)) return -1;
  jit->capturing = true;
  jit->ctx->active_jit_capture = jit;
  return 0;
}

static int poly_jit_end_capture_impl(PolyJit *jit, PolyTensor **live_tensors, int n_live_tensors) {
  if (!jit || !jit->ctx || jit->ctx->jit_effects != jit || n_live_tensors < 0 ||
      (n_live_tensors > 0 && !live_tensors))
    return -1;
  int rc = jit_finish_grads(jit);
  jit->ctx->jit_effects = NULL;
  if (!rc) rc = poly_jit_realize_pending(jit->ctx, jit->writes, jit->n_writes, true);
  if (!rc && jit->capturing) rc = jit_capture_grads(jit);
  if (jit->ctx->active_jit_capture == jit) jit->ctx->active_jit_capture = NULL;
  if (!jit->capturing || rc) {
    jit->capturing = false;
    poly_jit_clear(jit);
    return rc;
  }
  jit->capturing = false;
  /* TinyJit checks for empty capture before lowering and the first execution.
   * Each fallback leaves a more specific diagnostic from that stage intact. */
  if (!jit->n_linears) {
    poly_error_set(jit->ctx, "JIT_CAPTURE_FAILED", "jit.capture", "didn't JIT anything");
  } else if (poly_jit_build_captured_linear(jit, live_tensors, n_live_tensors) != 0) {
    poly_error_set(
        jit->ctx, "JIT_CAPTURE_FAILED", "jit.lower", "failed to prepare captured JIT schedule"
    );
  } else if (poly_jit_run_captured_linear(jit, jit->input_buffers, NULL, 0) != 0) {
    poly_error_set(
        jit->ctx, "JIT_CAPTURE_FAILED", "jit.execute",
        "first execution of captured JIT schedule failed"
    );
  } else {
    poly_jit_drop_writes(jit);
    jit->captured = true;
    return 0;
  }
  poly_jit_clear(jit);
  return -1;
}

void poly_jit_cancel_capture(PolyJit *jit) {
  if (!jit || jit->ctx->jit_effects != jit) return;
  if (jit->ctx && jit->ctx->active_jit_capture == jit) jit->ctx->active_jit_capture = NULL;
  jit->capturing = false;
  poly_jit_clear(jit);
}

static JitGrad *jit_bound_grad(PolyJit *jit, PolyTensor *view) {
  if (!jit || !jit->captured || !view || view->owner_ctx != jit->ctx) return NULL;
  int index = poly_jit_input_index(jit, poly_tensor_jit_view_base(view));
  if (index < jit->n_args) return NULL;
  for (int i = 0; i < jit->n_grads; ++i) {
    JitGrad *g = jit->grads + i;
    if (g->index == index) return g;
  }
  return NULL;
}

PolyTensor *poly_jit_bound_input(PolyJit *jit, PolyTensor *view) {
  JitGrad *g = jit_bound_grad(jit, view);
  return g ? (g->input ? g->input : g->output) : NULL;
}

PolyTensor *poly_jit_rebind_grad_view(PolyJit *jit, PolyTensor *view) {
  JitGrad *g = jit_bound_grad(jit, view);
  if (!g) return NULL;
  /* A slice is relative to the accumulator, whose offset or strides can
   * change. Replacing just its BUFFER would expose the staging layout. */
  PolyTensor *input = g->input ? g->input : g->output;
  PolyUOp *roots[] = {view->uop_physical, view->uop_logical};
  if (!g->from[0] || !poly_uop_reachable(jit->ctx, roots[0], g->from[0]))
    return poly_tensor_rebind_jit_view(jit->ctx, view, input);
  PolyUOp *to[] = {input->uop_physical, input->uop_logical};
  int n = roots[1] && g->from[1] && to[1] && jit->ctx->logical_policy != POLY_LOGICAL_NEVER ? 2 : 1;
  for (int i = 0; i < n; ++i) {
    if (roots[i] == g->from[i])
      roots[i] = to[i];
    else if (poly_uop_substitute_many_walk(
                 jit->ctx, roots + i, 1, g->from + i, to + i, 1, roots + i
             ))
      return NULL;
  }
  return poly_tensor_create_result(
      jit->ctx, (PolyTensor *[]){view, input}, 2, n == 2 ? roots[1] : NULL, roots[0],
      POLY_TENSOR_VALUE, input->device
  );
}

bool poly_jit_uses_tensor(PolyJit *jit, PolyTensor *tensor) {
  if (!jit || !jit->captured || !tensor || tensor->owner_ctx != jit->ctx) return false;
  PolyUOp *buf = poly_tensor_jit_view_base(tensor);
  while (buf && buf->op == POLY_OP_AFTER && buf->n_src)
    buf = poly_tensor_view_base(buf->src[0]);
  /* A fused initializer can disappear into a kernel. Only an existing
   * storage identity lets us rule out a dependency after lowering. */
  return !buf || buf->op != POLY_OP_BUFFER ||
         poly_uop_reachable(jit->ctx, jit->captured_linear, buf);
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
  if (!jit->written_uops) jit->written_uops = jit_buffers(jit->ctx, jit->captured_linear, false);
  if (!jit->written_uops) goto fail;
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
  if (n_inputs != jit->n_args) return jit->strict_shapes ? -3 : -1;
  PolyTensor *local[16], **args = inputs;
  if (jit->n_inputs > n_inputs) {
    args = jit->n_inputs <= 16 ? local : malloc((size_t)jit->n_inputs * sizeof(*args));
    if (!args) return -1;
    if (n_inputs) memcpy(args, inputs, (size_t)n_inputs * sizeof(*args));
    memset(args + n_inputs, 0, (size_t)(jit->n_inputs - n_inputs) * sizeof(*args));
  }
  n_inputs = jit->n_inputs;
  bool timing = poly_debug_at_least(7);
  double t0 = timing ? poly_now_ms() : 0.0;
  int ret = -1;
  PolyVarBinding *effective_bindings = NULL;
  int n_effective_bindings = 0, cap_effective_bindings = 0;
  PolyUOp *current_inputs_stack[16];
  PolyUOp **current_inputs = current_inputs_stack;
  if (n_inputs > (int)(sizeof(current_inputs_stack) / sizeof(current_inputs_stack[0]))) {
    current_inputs = calloc((size_t)n_inputs, sizeof(*current_inputs));
    if (!current_inputs) goto cleanup;
  }

  /* Keep the buffer identities from duplicate admission. Input tensors own
   * these roots throughout validation and execution. */
  if (jit->n_grads && jit_bind_grads(jit, args)) goto cleanup;
  ret = poly_jit_prepare_inputs_impl(jit->ctx, args, n_inputs, true, current_inputs);
  if (ret != 0) goto cleanup;
  ret = -1;
  for (int i = 0; i < n_inputs; i++) {
    if (!poly_jit_input_matches_spec(
            jit, i, &args[i], &current_inputs[i], &effective_bindings, &n_effective_bindings,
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

  ret = poly_jit_run_captured_linear(jit, current_inputs, effective_bindings, n_effective_bindings);
  if (!ret && jit->n_grads) ret = jit_publish_grads(jit, args);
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
  for (int i = jit->n_args; i < n_inputs; ++i)
    poly_tensor_release(args[i]);
  if (args != inputs && args != local) free(args);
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

int poly_jit_run_bound(
    PolyJit *jit,
    PolyTensor **inputs,
    int n_inputs,
    PolyUOp **bound,
    int count
) {
  if (!jit || count < 0 || (count && !bound)) return -1;
  PolyVarBinding local[8], *vars = count <= 8 ? local : calloc((size_t)count, sizeof(*vars));
  if (!vars) return -1;
  int rc = -1;
  for (int i = 0; i < count; i++) {
    PolyUOp *u = bound[i];
    if (!poly_ctx_owns_ptr(jit->ctx, u) || !poly_uop_is_bound_var(u) ||
        poly_uop_bind_value(u, &vars[i].value) != 0)
      goto done;
    vars[i].var = poly_uop_unbind_var(u);
  }
  rc = poly_jit_run_with_vars(jit, inputs, n_inputs, vars, count);
done:
  if (vars != local) free(vars);
  return rc;
}
