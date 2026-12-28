/*
 * uop/ops.c — UOp creation with CSE, toposort, pretty-print
 *
 * Mirrors tinygrad's UOp class and UOpMetaClass hash-consing cache.
 * C owns weak UOp records and their immutable argument payloads.
 */

#include "compiler_query.h"
#include "hashmap.h"
#include "polygrad.h"
#include "bigint.h"
#include "utils.h"
#include "ctx.h"
#include "device.h"
#include "uop/upat.h"
#include "schedule/rangeify.h"
#include "uop/ops.h"
#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>

static bool uop_invalid_gate(PolyUOp *u) {
  return u && u->op == POLY_OP_WHERE && u->n_src == 3 && u->src[2] &&
         u->src[2]->op == POLY_OP_CONST && u->src[2]->arg.kind == POLY_ARG_INVALID;
}

bool poly_uop_addrspace(const PolyUOp *u, PolyAddrSpace *out) {
  if (!u || !out || !u->addrspace_cached) return false;
  *out = u->addrspace_cache;
  return true;
}

/* v0.15 UOp.addrspace. A void effect has no storage of its own.
 * Cache the recursive property once per immutable node. */
static void cache_uop_addrspace(PolyUOp *u) {
  u->addrspace_cached = true;
  if (!u->dtype.bitsize || u->op == POLY_OP_SPECIAL || u->op == POLY_OP_RANGE ||
      u->op == POLY_OP_LOAD || u->op == POLY_OP_CONST) {
    u->addrspace_cache = POLY_ADDR_ALU;
    return;
  }
  if (u->op == POLY_OP_BINARY) {
    u->addrspace_cache = POLY_ADDR_GLOBAL;
    return;
  }
  u->addrspace_cached = false;
  if (poly_opset_has(POLY_GROUP_DEFINES, u->op)) {
    if (u->arg.kind != POLY_ARG_PARAM || !u->arg.param) return;
    u->addrspace_cache = u->arg.param->addrspace;
    u->addrspace_cached = true;
    return;
  }
  if (u->op == POLY_OP_INDEX || u->op == POLY_OP_CAST || u->op == POLY_OP_AFTER ||
      u->op == POLY_OP_REDUCE || u->op == POLY_OP_MSTACK || u->op == POLY_OP_MSELECT ||
      u->op == POLY_OP_END || u->op == POLY_OP_UNSHARD ||
      poly_opset_has(POLY_GROUP_MOVEMENT, u->op)) {
    if (u->n_src > 0 && u->src[0]->addrspace_cached) {
      u->addrspace_cache = u->src[0]->addrspace_cache;
      u->addrspace_cached = true;
    }
    return;
  }
  if (u->op == POLY_OP_STACK || u->op == POLY_OP_WMMA ||
      poly_opset_has(POLY_GROUP_ELEMENTWISE, u->op)) {
    bool found = false;
    PolyAddrSpace common = POLY_ADDR_GLOBAL;
    for (int i = 0; i < u->n_src; i++) {
      if (!u->src[i]->addrspace_cached) continue;
      PolyAddrSpace candidate = u->src[i]->addrspace_cache;
      if (found && candidate != common) return;
      common = candidate;
      found = true;
    }
    if (!found) return;
    u->addrspace_cache = common;
    u->addrspace_cached = true;
  }
}

/* Tinygrad 2026-08-22/a9069c177a9d uop/ops.py:UOp.get_idx. */
PolyUOp *poly_uop_get_idx(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u) return NULL;
  if (u->op == POLY_OP_STACK) {
    PolyUOp *stack_src[16];
    PolyUOp **src = u->n_src <= (int)(sizeof(stack_src) / sizeof(stack_src[0]))
                        ? stack_src
                        : poly_compiler_malloc((size_t)u->n_src * sizeof(*src));
    if (!src) return NULL;
    for (int i = 0; i < u->n_src; i++) {
      src[i] = poly_uop_get_idx(ctx, u->src[i]);
      if (!src[i]) {
        if (src != stack_src) free(src);
        return NULL;
      }
    }
    PolyUOp *ret = poly_uop(ctx, POLY_OP_STACK, u->dtype, src, u->n_src, poly_arg_none());
    if (src != stack_src) free(src);
    return ret;
  }
  return uop_invalid_gate(u) ? u->src[1] : u;
}

/* Tinygrad 2026-08-22/a9069c177a9d uop/ops.py:UOp.get_valid. */
PolyUOp *poly_uop_get_valid(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u) return NULL;
  if (u->op == POLY_OP_STACK) {
    PolyUOp *stack_src[16];
    PolyUOp **src = u->n_src <= (int)(sizeof(stack_src) / sizeof(stack_src[0]))
                        ? stack_src
                        : poly_compiler_malloc((size_t)u->n_src * sizeof(*src));
    if (!src) return NULL;
    for (int i = 0; i < u->n_src; i++) {
      src[i] = poly_uop_get_valid(ctx, u->src[i]);
      if (!src[i]) {
        if (src != stack_src) free(src);
        return NULL;
      }
    }
    PolyUOp *ret = poly_uop_stack(ctx, src, u->n_src);
    if (src != stack_src) free(src);
    return ret;
  }
  if (uop_invalid_gate(u)) return u->src[0];
  return poly_uop0(
      ctx, POLY_OP_CONST, POLY_BOOL,
      poly_arg_bool(!(u->op == POLY_OP_CONST && u->arg.kind == POLY_ARG_INVALID))
  );
}

char poly_uop_axis_letter(PolyArg arg) {
  static const char letters[] = {
      [POLY_AXIS_DEVICE] = 'd', [POLY_AXIS_GLOBAL] = 'g',       [POLY_AXIS_WARP] = 'w',
      [POLY_AXIS_LOCAL] = 'l',  [POLY_AXIS_WEAK] = 'L',         [POLY_AXIS_GROUP_REDUCE] = 'G',
      [POLY_AXIS_REDUCE] = 'R', [POLY_AXIS_UPCAST] = 'u',       [POLY_AXIS_UNROLL] = 'r',
      [POLY_AXIS_THREAD] = 't', [POLY_AXIS_PLACEHOLDER] = '\0', [POLY_AXIS_LOOP] = 'L',
  };
  PolyAxisType axis_type = poly_range_axis_type(arg);
  if (axis_type < 0 || axis_type >= (int)(sizeof(letters) / sizeof(letters[0])) ||
      !letters[axis_type])
    return '\0';
  return letters[axis_type];
}

char *poly_uop_range_str(PolyArg arg) {
  int n_extra = poly_range_n_extra(arg);
  size_t cap = 24 + (size_t)n_extra * 24;
  char *name = poly_compiler_malloc(cap);
  if (!name) return NULL;
  int used = 0;
  for (int i = -1; i < n_extra; i++) {
    int64_t value = i < 0 ? poly_range_axis_id(arg) : poly_range_extra(arg)[i];
    uint64_t magnitude = value < 0 ? (uint64_t)(-(value + 1)) + 1 : (uint64_t)value;
    used += snprintf(
        name + used, cap - (size_t)used, "%s%s%llu", i < 0 ? "" : "_", value < 0 ? "m" : "",
        (unsigned long long)magnitude
    );
  }
  return name;
}

typedef struct {
  PolyUOp **items;
  int count;
  int capacity;
} SplitUOps;

static bool split_uops_append(SplitUOps *out, PolyUOp *u) {
  if (out->count == out->capacity) {
    if (out->capacity > INT_MAX / 2) return false;
    int capacity = out->capacity ? out->capacity * 2 : 16;
    PolyUOp **items = poly_compiler_realloc(out->items, (size_t)capacity * sizeof(*items));
    if (!items) return false;
    out->items = items;
    out->capacity = capacity;
  }
  out->items[out->count++] = u;
  return true;
}

static bool split_uops_collect(PolyUOp *u, PolyOps sep, SplitUOps *out) {
  if (u->op != sep) return split_uops_append(out, u);
  for (int i = 0; i < u->n_src; i++)
    if (!split_uops_collect(u->src[i], sep, out)) return false;
  return true;
}

PolyUOp **poly_uop_split(PolyUOp *u, PolyOps sep, int *n_out) {
  if (n_out) *n_out = 0;
  if (!u || !n_out) return NULL;
  SplitUOps out = {0};
  if (!split_uops_collect(u, sep, &out)) {
    free(out.items);
    return NULL;
  }
  *n_out = out.count;
  return out.items;
}

int poly_uop_eval_bool(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u || !poly_dtype_eq(u->dtype, POLY_BOOL)) return -1;
  PolyUOp *simplified = poly_graph_rewrite(ctx, u, poly_symbolic());
  if (!simplified) return -1;
  int64_t vmin = 0, vmax = 0;
  poly_uop_minmax(ctx, simplified, &vmin, &vmax);
  return vmin == vmax ? (vmin != 0) : -2;
}

int poly_uop_resolve(PolyCtx *ctx, PolyUOp *u, int default_value) {
  int value = poly_uop_eval_bool(ctx, u);
  return value == -2 ? (default_value != 0) : value;
}

/* Current tinygrad UOp.contiguous_view_offset rewrites
 * flatten().index(RANGE) through pm_mops+symbolic, then accepts only a unit
 * range plus a constant offset. */
int poly_uop_contiguous_view_offset(PolyCtx *ctx, PolyUOp *u, int64_t *out) {
  if (!ctx || !u || !out) return -1;
  const char *device = poly_uop_device_name(ctx, u);
  if (device && (!strncmp(device, "WEBGPU", 6) || !strncmp(device, "CL", 2))) return -1;

  int ndim = poly_uop_ndim(ctx, u);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return -1;
  PolyUOp *numel = poly_uop_const_int(ctx, 1);
  for (int i = 0; i < ndim; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, u, i);
    if (!dim || !(numel = poly_uop2(ctx, POLY_OP_MUL, POLY_WEAKINT, numel, dim, poly_arg_none())))
      return -1;
  }
  numel = poly_graph_rewrite(ctx, numel, poly_symbolic());
  if (!numel) return -1;

  PolyUOp *flat = poly_uop_reshape_symbolic(ctx, u, &numel, 1);
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, numel, poly_arg_range(0, POLY_AXIS_WEAK));
  PolyUOp *indexed = range ? poly_uop_index(ctx, flat, &range, 1) : NULL;
  PolyPatternMatcher *pm = poly_pm_concat(poly_pm_mops(), poly_symbolic());
  PolyUOp *rewritten = indexed && pm ? poly_graph_rewrite(ctx, indexed, pm) : NULL;
  poly_pm_destroy(pm);
  if (!rewritten || rewritten->op != POLY_OP_INDEX || rewritten->n_src < 2 ||
      poly_opset_has(POLY_GROUP_MOVEMENT, rewritten->src[0]->op))
    return -1;

  /* v0.15 contiguous_view. A BITCAST can leave an index per axis.
   * Check the linear address, not the individual coordinates. */
  PolyUOp *index = rewritten->src[1];
  if (rewritten->n_src > 2) {
    PolyUOp *base = rewritten->src[0];
    if (poly_uop_ndim(ctx, base) != rewritten->n_src - 1) return -1;
    for (int i = 2; i < rewritten->n_src; i++) {
      PolyUOp *dim = poly_uop_shape_dim(ctx, base, i - 1);
      if (!dim || !(index = poly_uop_mul(ctx, index, dim)) ||
          !(index = poly_uop_add(ctx, index, rewritten->src[i])))
        return -1;
    }
    index = poly_graph_rewrite(ctx, index, poly_symbolic());
    if (!index) return -1;
  }
  if (index->op == POLY_OP_RANGE) {
    *out = 0;
    return 0;
  }
  if (index->op == POLY_OP_ADD && index->n_src == 2) {
    PolyUOp *constant = NULL;
    if (index->src[0]->op == POLY_OP_RANGE) constant = index->src[1];
    if (index->src[1]->op == POLY_OP_RANGE) constant = index->src[0];
    if (constant && poly_uop_bind_value(constant, out) == 0) return 0;
  }

  int64_t concrete_numel = 0;
  return poly_uop_bind_value(numel, &concrete_numel) == 0 && concrete_numel == 1
             ? poly_uop_bind_value(index, out)
             : -1;
}

/* PolyArg equality and hashing */

/* Argument identity is graph construction, not execution. Keeping these
 * helpers here allows PGIR producers to link without the engine/backend table. */
static bool str_eq(const char *a, const char *b) {
  return a == b || (a && b && strcmp(a, b) == 0);
}

static bool int_arr_eq(const int *a, int na, const int *b, int nb) {
  if (na != nb) return false;
  if (na == 0) return true;
  return a && b && memcmp(a, b, (size_t)na * sizeof(int)) == 0;
}

static uint32_t program_info_hash_mix(uint32_t h, uint32_t v) {
  h ^= v;
  h *= 0x9e3779b9;
  h ^= h >> 16;
  return h;
}

static uint32_t program_info_hash_ptr(uint32_t h, const void *p) {
  uintptr_t v = (uintptr_t)p;
  uint32_t folded = (uint32_t)v;
  if (sizeof(v) > 4) folded ^= (uint32_t)(v >> 32);
  h = program_info_hash_mix(h, folded);
  return h;
}

bool poly_program_info_eq(const PolyProgramInfo *a, const PolyProgramInfo *b) {
  if (a == b) return true;
  if (!a || !b) return false;
  if (!str_eq(a->name, b->name)) return false;
  if (!str_eq(a->target, b->target)) return false;
  if (memcmp(a->global_size, b->global_size, sizeof(a->global_size)) != 0) return false;
  if (memcmp(a->local_size, b->local_size, sizeof(a->local_size)) != 0) return false;
  if (a->has_local_size != b->has_local_size) return false;
  if (a->n_vars != b->n_vars || a->n_globals != b->n_globals || a->n_outs != b->n_outs ||
      a->n_ins != b->n_ins)
    return false;
  for (int i = 0; i < 3; i++) {
    if (a->global_exprs[i] != b->global_exprs[i]) return false;
    if (a->local_exprs[i] != b->local_exprs[i]) return false;
  }
  for (int i = 0; i < a->n_vars; i++)
    if (a->vars[i] != b->vars[i]) return false;
  return int_arr_eq(a->globals, a->n_globals, b->globals, b->n_globals) &&
         int_arr_eq(a->outs, a->n_outs, b->outs, b->n_outs) &&
         int_arr_eq(a->ins, a->n_ins, b->ins, b->n_ins);
}

uint32_t poly_program_info_hash(const PolyProgramInfo *info) {
  uint32_t h = 0x811c9dc5u;
  if (!info) return h;
  if (info->name) {
    for (const unsigned char *p = (const unsigned char *)info->name; *p; p++)
      h = program_info_hash_mix(h, (uint32_t)*p);
  }
  if (info->target) {
    for (const unsigned char *p = (const unsigned char *)info->target; *p; p++)
      h = program_info_hash_mix(h, (uint32_t)*p);
  }
  for (int i = 0; i < 3; i++) {
    h = program_info_hash_mix(h, (uint32_t)info->global_size[i]);
    h = program_info_hash_mix(h, (uint32_t)info->local_size[i]);
    h = program_info_hash_ptr(h, info->global_exprs[i]);
    h = program_info_hash_ptr(h, info->local_exprs[i]);
  }
  h = program_info_hash_mix(h, info->has_local_size ? 1u : 0u);
  h = program_info_hash_mix(h, (uint32_t)info->n_vars);
  for (int i = 0; i < info->n_vars; i++)
    h = program_info_hash_ptr(h, info->vars[i]);
  h = program_info_hash_mix(h, (uint32_t)info->n_globals);
  for (int i = 0; i < info->n_globals; i++)
    h = program_info_hash_mix(h, (uint32_t)info->globals[i]);
  h = program_info_hash_mix(h, (uint32_t)info->n_outs);
  for (int i = 0; i < info->n_outs; i++)
    h = program_info_hash_mix(h, (uint32_t)info->outs[i]);
  h = program_info_hash_mix(h, (uint32_t)info->n_ins);
  for (int i = 0; i < info->n_ins; i++)
    h = program_info_hash_mix(h, (uint32_t)info->ins[i]);
  return h;
}

static uint32_t hash_mix(uint32_t h, uint32_t v);

static bool poly_opt_eq(const PolyOpt *a, const PolyOpt *b) {
  if (a->op != b->op || a->has_axis != b->has_axis || (a->has_axis && a->axis != b->axis) ||
      a->arg_kind != b->arg_kind)
    return false;
  if (a->arg_kind == POLY_OPT_ARG_INT) return a->arg == b->arg;
  if (a->arg_kind != POLY_OPT_ARG_INT_TUPLE) return true;
  return a->n_arg_tuple == b->n_arg_tuple &&
         (a->n_arg_tuple == 0 ||
          (a->arg_tuple && b->arg_tuple &&
           memcmp(a->arg_tuple, b->arg_tuple, (size_t)a->n_arg_tuple * sizeof(*a->arg_tuple)) == 0)
         );
}

static bool poly_opts_eq(const PolyOpt *a, int na, const PolyOpt *b, int nb) {
  if (na != nb || (na > 0 && (!a || !b))) return false;
  for (int i = 0; i < na; i++)
    if (!poly_opt_eq(&a[i], &b[i])) return false;
  return true;
}

bool poly_kernel_info_eq(const PolyKernelInfo *a, const PolyKernelInfo *b) {
  if (a == b) return true;
  if (!a || !b || a->dont_use_locals != b->dont_use_locals || a->n_axis_types != b->n_axis_types ||
      a->has_opts_to_apply != b->has_opts_to_apply || a->beam != b->beam ||
      (a->name != b->name && (!a->name || !b->name || strcmp(a->name, b->name) != 0)))
    return false;
  if (a->n_axis_types > 0 &&
      (!a->axis_types || !b->axis_types ||
       memcmp(a->axis_types, b->axis_types, (size_t)a->n_axis_types * sizeof(*a->axis_types)) != 0))
    return false;
  if (!poly_opts_eq(a->applied_opts, a->n_applied_opts, b->applied_opts, b->n_applied_opts) ||
      !poly_opts_eq(a->opts_to_apply, a->n_opts_to_apply, b->opts_to_apply, b->n_opts_to_apply))
    return false;
  if (a->estimates == b->estimates) return true;
  return a->estimates && b->estimates && a->estimates->ops == b->estimates->ops &&
         a->estimates->lds == b->estimates->lds && a->estimates->mem == b->estimates->mem;
}

static uint32_t poly_opt_hash(uint32_t h, const PolyOpt *opt) {
  h = hash_mix(h, (uint32_t)opt->op);
  h = hash_mix(h, opt->has_axis ? (uint32_t)opt->axis + 1u : 0u);
  h = hash_mix(h, (uint32_t)opt->arg_kind);
  if (opt->arg_kind == POLY_OPT_ARG_INT)
    h = hash_mix(h, (uint32_t)(opt->arg ^ (opt->arg >> 32)));
  else if (opt->arg_kind == POLY_OPT_ARG_INT_TUPLE) {
    h = hash_mix(h, (uint32_t)opt->n_arg_tuple);
    for (int i = 0; i < opt->n_arg_tuple; i++)
      h = hash_mix(h, (uint32_t)(opt->arg_tuple[i] ^ (opt->arg_tuple[i] >> 32)));
  }
  return h;
}

uint32_t poly_kernel_info_hash(const PolyKernelInfo *info) {
  if (!info) return 0;
  uint32_t h = UINT32_C(2166136261);
  if (info->name)
    for (const char *p = info->name; *p; p++)
      h = hash_mix(h, (uint32_t)*p);
  h = hash_mix(h, info->dont_use_locals ? 1u : 0u);
  h = hash_mix(h, (uint32_t)info->n_axis_types);
  for (int i = 0; i < info->n_axis_types; i++)
    h = hash_mix(h, (uint32_t)info->axis_types[i]);
  h = hash_mix(h, (uint32_t)info->n_applied_opts);
  for (int i = 0; i < info->n_applied_opts; i++)
    h = poly_opt_hash(h, &info->applied_opts[i]);
  h = hash_mix(h, info->has_opts_to_apply ? 1u : 0u);
  h = hash_mix(h, (uint32_t)info->n_opts_to_apply);
  for (int i = 0; i < info->n_opts_to_apply; i++)
    h = poly_opt_hash(h, &info->opts_to_apply[i]);
  /* Kernel names must survive program export. Estimate pointers are local
   * to the context and affect equality, but never the generated code. */
  return hash_mix(h, (uint32_t)info->beam);
}

bool poly_arg_is_positive_zero(PolyDType dtype, PolyArg value) {
  if (value.kind == POLY_ARG_BOOL) return !value.b;
  if (value.kind == POLY_ARG_INT) return value.i == 0;
  if (value.kind == POLY_ARG_BIGINT) return value.bigint.n_limbs == 0;
  if (value.kind != POLY_ARG_FLOAT || value.f != 0.0) return false;
  /* Integers and FNUZ formats have only one representation of zero. */
  return !signbit(value.f) || !poly_dtype_is_float(dtype) || poly_dtype_is_fp8_fnuz(dtype);
}

bool poly_arg_eq(PolyArg a, PolyArg b) {
  if (a.kind != b.kind) return false;
  switch (a.kind) {
  case POLY_ARG_NONE:
    return true;
  case POLY_ARG_INVALID:
    return true;
  case POLY_ARG_INT:
    return a.i == b.i;
  case POLY_ARG_BIGINT:
    return a.bigint.sign == b.bigint.sign && a.bigint.n_limbs == b.bigint.n_limbs &&
           (a.bigint.n_limbs == 0 ||
            (a.bigint.limbs && b.bigint.limbs &&
             memcmp(a.bigint.limbs, b.bigint.limbs, (size_t)a.bigint.n_limbs * sizeof(uint32_t)) ==
                 0));
  case POLY_ARG_FLOAT: /* bitwise compare to distinguish -0.0 from 0.0 */
  {
    uint64_t ba, bb;
    memcpy(&ba, &a.f, 8);
    memcpy(&bb, &b.f, 8);
    return ba == bb;
  }
  case POLY_ARG_BOOL:
    return a.b == b.b;
  case POLY_ARG_STRING:
    return a.str == b.str || (a.str && b.str && strcmp(a.str, b.str) == 0);
  case POLY_ARG_STRING_TUPLE:
    if (a.string_tuple.n != b.string_tuple.n) return false;
    for (int i = 0; i < a.string_tuple.n; i++) {
      const char *av = a.string_tuple.vals ? a.string_tuple.vals[i] : NULL;
      const char *bv = b.string_tuple.vals ? b.string_tuple.vals[i] : NULL;
      if (av != bv && (!av || !bv || strcmp(av, bv) != 0)) return false;
    }
    return true;
  case POLY_ARG_OPS:
    return a.ops == b.ops;
  case POLY_ARG_REDUCE:
    return a.reduce.op == b.reduce.op && a.reduce.num_axes == b.reduce.num_axes;
  case POLY_ARG_ALLREDUCE:
    if (a.allreduce.op != b.allreduce.op ||
        a.allreduce.device_is_tuple != b.allreduce.device_is_tuple)
      return false;
    if (a.allreduce.device_is_tuple) {
      if (a.allreduce.n_devices != b.allreduce.n_devices) return false;
      for (int i = 0; i < a.allreduce.n_devices; i++) {
        const char *av = a.allreduce.devices ? a.allreduce.devices[i] : NULL;
        const char *bv = b.allreduce.devices ? b.allreduce.devices[i] : NULL;
        if (av != bv && (!av || !bv || strcmp(av, bv) != 0)) return false;
      }
      return true;
    }
    return a.allreduce.device == b.allreduce.device ||
           (a.allreduce.device && b.allreduce.device &&
            strcmp(a.allreduce.device, b.allreduce.device) == 0);
  case POLY_ARG_INT_TUPLE:
    if (a.int_tuple.n != b.int_tuple.n) return false;
    if (a.int_tuple.n == 0) return true;
    return memcmp(a.int_tuple.vals, b.int_tuple.vals, a.int_tuple.n * sizeof(int64_t)) == 0;
  case POLY_ARG_RANGE:
    if (a.range.axis_id != b.range.axis_id) return false;
    if (a.range.axis_type != b.range.axis_type) return false;
    if (a.range.n_extra != b.range.n_extra) return false;
    if (a.range.n_extra == 0) return true;
    return memcmp(a.range.extra, b.range.extra, (size_t)a.range.n_extra * sizeof(int64_t)) == 0;
  case POLY_ARG_BUFFERIZE_OPTS:
    if (a.bufferize_opts.device_is_tuple != b.bufferize_opts.device_is_tuple ||
        a.bufferize_opts.device_is_int != b.bufferize_opts.device_is_int ||
        a.bufferize_opts.addrspace != b.bufferize_opts.addrspace ||
        a.bufferize_opts.removable != b.bufferize_opts.removable)
      return false;
    if (a.bufferize_opts.device_is_int)
      return a.bufferize_opts.device_int == b.bufferize_opts.device_int;
    if (a.bufferize_opts.device_is_tuple) {
      if (a.bufferize_opts.n_devices != b.bufferize_opts.n_devices) return false;
      for (int i = 0; i < a.bufferize_opts.n_devices; i++) {
        const char *av = a.bufferize_opts.devices ? a.bufferize_opts.devices[i] : NULL;
        const char *bv = b.bufferize_opts.devices ? b.bufferize_opts.devices[i] : NULL;
        if (av != bv && (!av || !bv || strcmp(av, bv) != 0)) return false;
      }
      return true;
    }
    return a.bufferize_opts.device == b.bufferize_opts.device ||
           (a.bufferize_opts.device && b.bufferize_opts.device &&
            strcmp(a.bufferize_opts.device, b.bufferize_opts.device) == 0);
  case POLY_ARG_TENSOR_CORE:
    if (a.tensor_core.threads != b.tensor_core.threads ||
        a.tensor_core.has_upcast_axes != b.tensor_core.has_upcast_axes ||
        !poly_dtype_eq(a.tensor_core.dtype_in, b.tensor_core.dtype_in) ||
        memcmp(a.tensor_core.dims, b.tensor_core.dims, sizeof(a.tensor_core.dims)) != 0)
      return false;
    if (a.tensor_core.device != b.tensor_core.device &&
        (!a.tensor_core.device || !b.tensor_core.device ||
         strcmp(a.tensor_core.device, b.tensor_core.device) != 0))
      return false;
    for (int d = 0; d < 3; d++) {
      if (a.tensor_core.n_upcast_axes[d] != b.tensor_core.n_upcast_axes[d]) return false;
      if (a.tensor_core.n_upcast_axes[d] > 0 &&
          (!a.tensor_core.upcast_axes[d] || !b.tensor_core.upcast_axes[d] ||
           memcmp(
               a.tensor_core.upcast_axes[d], b.tensor_core.upcast_axes[d],
               (size_t)a.tensor_core.n_upcast_axes[d] * sizeof(*a.tensor_core.upcast_axes[d])
           ) != 0))
        return false;
    }
    return true;
  case POLY_ARG_PROGRAM_INFO:
    return poly_program_info_eq(a.program_info, b.program_info);
  case POLY_ARG_KERNEL_INFO:
    return poly_kernel_info_eq(a.kernel_info, b.kernel_info);
  case POLY_ARG_BYTES:
    if (a.bytes.n != b.bytes.n) return false;
    if (a.bytes.n == 0) return true;
    if (!a.bytes.data || !b.bytes.data) return false;
    return memcmp(a.bytes.data, b.bytes.data, (size_t)a.bytes.n) == 0;
  case POLY_ARG_PARAM:
    if (a.param == b.param) return true;
    if (!a.param || !b.param) return false;
    if (a.param->slot != b.param->slot || !poly_dtype_eq(a.param->dtype, b.param->dtype) ||
        (a.param->has_minmax && (!poly_arg_python_numeric_eq(a.param->min_val, b.param->min_val) ||
                                 !poly_arg_python_numeric_eq(a.param->max_val, b.param->max_val))
        ) ||
        a.param->has_minmax != b.param->has_minmax ||
        a.param->multiple_of != b.param->multiple_of ||
        a.param->has_multiple_of != b.param->has_multiple_of ||
        a.param->addrspace != b.param->addrspace || a.param->axis != b.param->axis ||
        a.param->has_axis != b.param->has_axis ||
        a.param->device_is_tuple != b.param->device_is_tuple ||
        a.param->n_devices != b.param->n_devices || a.param->volatile_ != b.param->volatile_ ||
        a.param->bind_on_realize != b.param->bind_on_realize ||
        poly_param_value_cmp(a.param, b.param))
      return false;
    if (a.param->device != b.param->device &&
        (!a.param->device || !b.param->device || strcmp(a.param->device, b.param->device) != 0))
      return false;
    for (int i = 0; i < a.param->n_devices; i++) {
      const char *av = a.param->devices ? a.param->devices[i] : NULL;
      const char *bv = b.param->devices ? b.param->devices[i] : NULL;
      if (av != bv && (!av || !bv || strcmp(av, bv) != 0)) return false;
    }
    if (a.param->name == b.param->name) return true;
    return a.param->name && b.param->name && strcmp(a.param->name, b.param->name) == 0;
  case POLY_ARG_CALL_INFO:
    if (a.call_info == b.call_info) return true;
    if (!a.call_info || !b.call_info) return false;
    if (a.call_info->precompile != b.call_info->precompile ||
        a.call_info->precompile_backward != b.call_info->precompile_backward ||
        a.call_info->has_grad_fxn != b.call_info->has_grad_fxn ||
        a.call_info->grad_fxn_key != b.call_info->grad_fxn_key ||
        a.call_info->has_aux != b.call_info->has_aux)
      return false;
    return a.call_info->name == b.call_info->name ||
           (a.call_info->name && b.call_info->name &&
            strcmp(a.call_info->name, b.call_info->name) == 0);
  case POLY_ARG_DTYPE:
    return poly_dtype_eq(a.dtype, b.dtype);
  }
  return false;
}

static uint32_t hash_mix(uint32_t h, uint32_t v) {
  h ^= v;
  h *= 0x9e3779b9;
  h ^= h >> 16;
  return h;
}

uint32_t poly_arg_hash(PolyArg a) {
  uint32_t h = (uint32_t)a.kind;
  switch (a.kind) {
  case POLY_ARG_NONE:
  case POLY_ARG_INVALID:
    break;
  case POLY_ARG_INT:
    h = hash_mix(h, (uint32_t)(a.i ^ (a.i >> 32)));
    break;
  case POLY_ARG_BIGINT:
    h = hash_mix(h, (uint32_t)(int32_t)a.bigint.sign);
    h = hash_mix(h, a.bigint.n_limbs);
    for (uint32_t i = 0; i < a.bigint.n_limbs; i++)
      h = hash_mix(h, a.bigint.limbs ? a.bigint.limbs[i] : 0);
    break;
  case POLY_ARG_FLOAT: {
    uint64_t bits;
    memcpy(&bits, &a.f, 8);
    h = hash_mix(h, (uint32_t)(bits ^ (bits >> 32)));
  } break;
  case POLY_ARG_BOOL:
    h = hash_mix(h, a.b ? 1 : 0);
    break;
  case POLY_ARG_STRING:
    if (a.str) {
      for (const char *p = a.str; *p; p++)
        h = hash_mix(h, (uint32_t)*p);
    }
    break;
  case POLY_ARG_STRING_TUPLE:
    h = hash_mix(h, (uint32_t)a.string_tuple.n);
    for (int i = 0; i < a.string_tuple.n; i++) {
      const char *value = a.string_tuple.vals ? a.string_tuple.vals[i] : NULL;
      if (value)
        for (const char *p = value; *p; p++)
          h = hash_mix(h, (uint32_t)*p);
      h = hash_mix(h, UINT32_C(0xff));
    }
    break;
  case POLY_ARG_OPS:
    h = hash_mix(h, (uint32_t)a.ops);
    break;
  case POLY_ARG_REDUCE:
    h = hash_mix(h, (uint32_t)a.reduce.op);
    h = hash_mix(h, (uint32_t)a.reduce.num_axes);
    break;
  case POLY_ARG_ALLREDUCE:
    h = hash_mix(h, (uint32_t)a.allreduce.op);
    h = hash_mix(h, a.allreduce.device_is_tuple ? 2u : 1u);
    if (a.allreduce.device_is_tuple) {
      h = hash_mix(h, (uint32_t)a.allreduce.n_devices);
      for (int i = 0; i < a.allreduce.n_devices; i++) {
        const char *value = a.allreduce.devices ? a.allreduce.devices[i] : NULL;
        if (value)
          for (const char *p = value; *p; p++)
            h = hash_mix(h, (uint32_t)*p);
        h = hash_mix(h, UINT32_C(0xff));
      }
    } else if (a.allreduce.device) {
      for (const char *p = a.allreduce.device; *p; p++)
        h = hash_mix(h, (uint32_t)*p);
    }
    break;
  case POLY_ARG_INT_TUPLE:
    for (int i = 0; i < a.int_tuple.n; i++)
      h = hash_mix(h, (uint32_t)(a.int_tuple.vals[i] ^ (a.int_tuple.vals[i] >> 32)));
    break;
  case POLY_ARG_RANGE:
    h = hash_mix(h, (uint32_t)(a.range.axis_id ^ (a.range.axis_id >> 32)));
    h = hash_mix(h, (uint32_t)a.range.axis_type);
    for (int i = 0; i < a.range.n_extra; i++)
      h = hash_mix(h, (uint32_t)(a.range.extra[i] ^ (a.range.extra[i] >> 32)));
    break;
  case POLY_ARG_BUFFERIZE_OPTS:
    h = hash_mix(
        h, a.bufferize_opts.device_is_int     ? 3u
           : a.bufferize_opts.device_is_tuple ? 2u
                                              : 1u
    );
    if (a.bufferize_opts.device_is_int) {
      uint64_t id = (uint64_t)a.bufferize_opts.device_int;
      h = hash_mix(h, (uint32_t)id);
      h = hash_mix(h, (uint32_t)(id >> 32));
    } else if (a.bufferize_opts.device_is_tuple) {
      h = hash_mix(h, (uint32_t)a.bufferize_opts.n_devices);
      for (int i = 0; i < a.bufferize_opts.n_devices; i++) {
        const char *value = a.bufferize_opts.devices ? a.bufferize_opts.devices[i] : NULL;
        if (value)
          for (const char *p = value; *p; p++)
            h = hash_mix(h, (uint32_t)*p);
        h = hash_mix(h, UINT32_C(0xff));
      }
    } else if (a.bufferize_opts.device) {
      for (const char *p = a.bufferize_opts.device; *p; p++)
        h = hash_mix(h, (uint32_t)*p);
    }
    h = hash_mix(h, (uint32_t)a.bufferize_opts.addrspace);
    h = hash_mix(h, a.bufferize_opts.removable ? 1u : 0u);
    break;
  case POLY_ARG_TENSOR_CORE:
    if (a.tensor_core.device) {
      for (const char *p = a.tensor_core.device; *p; p++)
        h = hash_mix(h, (uint32_t)*p);
    }
    for (int i = 0; i < 3; i++)
      h = hash_mix(h, (uint32_t)a.tensor_core.dims[i]);
    h = hash_mix(h, (uint32_t)a.tensor_core.dtype_in.priority);
    h = hash_mix(h, (uint32_t)a.tensor_core.dtype_in.bitsize);
    h = hash_mix(h, (uint32_t)a.tensor_core.threads);
    h = hash_mix(h, a.tensor_core.has_upcast_axes ? 1u : 0u);
    for (int d = 0; d < 3; d++) {
      h = hash_mix(h, (uint32_t)a.tensor_core.n_upcast_axes[d]);
      for (int i = 0; i < a.tensor_core.n_upcast_axes[d]; i++) {
        h = hash_mix(h, (uint32_t)a.tensor_core.upcast_axes[d][i][0]);
        h = hash_mix(h, (uint32_t)a.tensor_core.upcast_axes[d][i][1]);
      }
    }
    break;
  case POLY_ARG_PROGRAM_INFO:
    h = hash_mix(h, poly_program_info_hash(a.program_info));
    break;
  case POLY_ARG_KERNEL_INFO:
    h = hash_mix(h, poly_kernel_info_hash(a.kernel_info));
    break;
  case POLY_ARG_BYTES:
    for (int i = 0; i < a.bytes.n; i++)
      h = hash_mix(h, a.bytes.data ? a.bytes.data[i] : 0);
    break;
  case POLY_ARG_PARAM:
    if (a.param) {
      h = hash_mix(h, (uint32_t)(a.param->slot ^ (a.param->slot >> 32)));
      h = hash_mix(h, (uint32_t)a.param->dtype.priority);
      h = hash_mix(h, (uint32_t)a.param->dtype.bitsize);
      if (a.param->device)
        for (const char *p = a.param->device; *p; p++)
          h = hash_mix(h, (uint32_t)*p);
      h = hash_mix(h, a.param->device_is_tuple ? 1u : 0u);
      h = hash_mix(h, (uint32_t)a.param->n_devices);
      for (int i = 0; i < a.param->n_devices; i++) {
        const char *device = a.param->devices ? a.param->devices[i] : NULL;
        if (device)
          for (const char *p = device; *p; p++)
            h = hash_mix(h, (uint32_t)*p);
        h = hash_mix(h, UINT32_C(0xff));
      }
      h = hash_mix(h, (uint32_t)a.param->addrspace);
      h = hash_mix(h, (uint32_t)a.param->axis);
      h = hash_mix(h, a.param->has_axis ? 1u : 0u);
      h = hash_mix(h, a.param->has_minmax ? 1u : 0u);
      if (a.param->has_minmax) {
        /* Python numeric equality crosses int/float/bool. A double projection
         * gives equal values equal hashes; exact equality resolves collisions. */
        PolyArg bounds[] = {a.param->min_val, a.param->max_val};
        for (int i = 0; i < 2; i++) {
          double value = bounds[i].kind == POLY_ARG_FLOAT ? bounds[i].f
                                                          : poly_arg_integer_to_double(bounds[i]);
          h = hash_mix(h, poly_arg_hash(poly_arg_float(value == 0 ? 0.0 : value)));
        }
      }
      h = hash_mix(h, a.param->has_multiple_of ? 1u : 0u);
      h = hash_mix(h, (uint32_t)(a.param->multiple_of ^ (a.param->multiple_of >> 32)));
      const PolyVarBinding *binding = poly_param_binding(a.param);
      if (binding) {
        h = hash_mix(h, (uint32_t)binding->value);
        h = hash_mix(h, (uint32_t)((uint64_t)binding->value >> 32));
      }
      h = hash_mix(h, a.param->volatile_ + 2u * a.param->bind_on_realize);
      if (a.param->name) {
        for (const char *p = a.param->name; *p; p++)
          h = hash_mix(h, (uint32_t)*p);
      }
    }
    break;
  case POLY_ARG_CALL_INFO:
    if (a.call_info) {
      if (a.call_info->name)
        for (const char *p = a.call_info->name; *p; p++)
          h = hash_mix(h, (uint32_t)*p);
      h = hash_mix(h, a.call_info->precompile ? 1u : 0u);
      h = hash_mix(h, a.call_info->precompile_backward ? 1u : 0u);
      h = hash_mix(h, a.call_info->has_grad_fxn ? 1u : 0u);
      h = hash_mix(h, a.call_info->grad_fxn_key);
      h = hash_mix(h, a.call_info->has_aux ? 1u : 0u);
    }
    break;
  case POLY_ARG_DTYPE:
    h = hash_mix(h, (uint32_t)a.dtype.priority);
    h = hash_mix(h, (uint32_t)a.dtype.bitsize);
    if (a.dtype.name)
      for (const char *p = a.dtype.name; *p; p++)
        h = hash_mix(h, (uint32_t)*p);
    break;
  }
  return h;
}

typedef struct PolyUOpOwnedAllocation {
  struct PolyUOpOwnedAllocation *next;
  size_t bytes;
  max_align_t alignment;
  unsigned char data[];
} PolyUOpOwnedAllocation;

typedef struct {
  PolyUOp uop;
  PolyUOpOwnedAllocation *allocations;
  size_t owned_bytes;
  uint8_t *digest;
  PolyUOp *src[];
} PolyUOpStorage;

static PolyUOpStorage *uop_storage_get(PolyCtx *ctx, const PolyUOp *uop) {
  return ctx && uop ? poly_map_get(ctx->uop_storage, poly_ptr_hash(uop), uop, poly_ptr_eq) : NULL;
}

bool poly_uop_storage_contains(PolyCtx *ctx, const void *ptr) {
  return uop_storage_get(ctx, ptr) != NULL;
}

static PolyUOpStorage *uop_storage_new(const PolyUOp *key, uint32_t hash) {
  size_t n = key->n_src;
  if (n > (SIZE_MAX - sizeof(PolyUOpStorage)) / sizeof(PolyUOp *)) return NULL;
  PolyUOpStorage *storage = poly_compiler_malloc(sizeof(*storage) + n * sizeof(*storage->src));
  if (!storage) return NULL;
  /* The lookup key already contains the initial cache state. Initialize
   * the header once and copy the ordered sources into the trailing array. */
  *storage = (PolyUOpStorage){.uop = *key};
  storage->uop.hash = hash;
  storage->uop.src = n ? storage->src : NULL;
  if (n) memcpy(storage->src, key->src, n * sizeof(*storage->src));
  return storage;
}

static size_t uop_storage_size(const PolyUOpStorage *storage) {
  return storage ? sizeof(*storage) + (size_t)storage->uop.n_src * sizeof(PolyUOp *) +
                       storage->owned_bytes + (storage->digest ? 32 : 0)
                 : 0;
}

const uint8_t *poly_uop_cached_digest(const PolyUOp *u) {
  return ((const PolyUOpStorage *)u)->digest;
}

const uint8_t *poly_uop_cache_digest(PolyCtx *ctx, PolyUOp *u, const uint8_t digest[32]) {
  PolyUOpStorage *storage = uop_storage_get(ctx, u);
  if (!storage) return NULL;
  if (!storage->digest) {
    storage->digest = poly_compiler_malloc(32);
    if (!storage->digest) return NULL;
    memcpy(storage->digest, digest, 32);
    ctx->uop_storage_bytes += 32;
    if (ctx->uop_storage_bytes > ctx->uop_storage_high_water)
      ctx->uop_storage_high_water = ctx->uop_storage_bytes;
  }
  return storage->digest;
}

static void *uop_storage_alloc(PolyUOpStorage *storage, size_t size, size_t align) {
  if (!storage || align > _Alignof(max_align_t) || size > SIZE_MAX - sizeof(PolyUOpOwnedAllocation))
    return NULL;
  size_t bytes = sizeof(PolyUOpOwnedAllocation) + size;
  PolyUOpOwnedAllocation *allocation = poly_compiler_malloc(bytes);
  if (!allocation) return NULL;
  allocation->next = storage->allocations;
  allocation->bytes = bytes;
  storage->allocations = allocation;
  storage->owned_bytes += bytes;
  return allocation->data;
}

#ifdef POLY_TESTING
static _Thread_local int range_alloc_fail_after = -1;
void poly_test_range_alloc_fail_after(int count) {
  range_alloc_fail_after = count;
}
#endif

static void *uop_storage_alloc_live(
    PolyCtx *ctx,
    PolyUOpStorage *storage,
    size_t size,
    size_t align
) {
#ifdef POLY_TESTING
  if (range_alloc_fail_after == 0) return NULL;
  if (range_alloc_fail_after > 0) range_alloc_fail_after--;
#endif
  if (!storage) return NULL;
  size_t before = storage->owned_bytes;
  void *data = uop_storage_alloc(storage, size, align);
  if (!data || !ctx || uop_storage_get(ctx, &storage->uop) != storage) return data;
  ctx->uop_storage_bytes += storage->owned_bytes - before;
  if (ctx->uop_storage_bytes > ctx->uop_storage_high_water)
    ctx->uop_storage_high_water = ctx->uop_storage_bytes;
  return data;
}

static void uop_storage_dispose(PolyUOpStorage *storage) {
  if (!storage) return;
  free(storage->digest);
  PolyUOpOwnedAllocation *allocation = storage->allocations;
  while (allocation) {
    PolyUOpOwnedAllocation *next = allocation->next;
    free(allocation);
    allocation = next;
  }
  free(storage);
}

static bool uop_storage_register(PolyCtx *ctx, PolyUOpStorage *storage) {
  PolyUOp *uop = &storage->uop;
  if (!poly_map_try_set(ctx->uop_storage, poly_ptr_hash(uop), uop, storage, poly_ptr_eq))
    return false;
  ctx->uop_storage_bytes += uop_storage_size(storage);
  if (ctx->uop_storage_bytes > ctx->uop_storage_high_water)
    ctx->uop_storage_high_water = ctx->uop_storage_bytes;
  return true;
}

static void uop_storage_free(PolyCtx *ctx, PolyUOp *uop) {
  PolyUOpStorage *storage = uop_storage_get(ctx, uop);
  if (!storage) return;
  size_t size = uop_storage_size(storage);
  poly_map_remove(ctx->uop_storage, poly_ptr_hash(uop), uop, poly_ptr_eq);
  ctx->uop_storage_bytes -= size;
  uop_storage_dispose(storage);
}

static void dispose_uop_storage_entry(const void *key, void *value, void *userdata) {
  (void)key;
  (void)userdata;
  uop_storage_dispose(value);
}

void poly_uop_storage_destroy_all(PolyCtx *ctx) {
  if (!ctx || !ctx->uop_storage) return;
  poly_map_foreach(ctx->uop_storage, dispose_uop_storage_entry, NULL);
  poly_map_clear(ctx->uop_storage);
  ctx->uop_storage_bytes = 0;
}

static uint32_t cse_hash(const PolyUOp *k) {
  uint32_t h = (uint32_t)k->op;
  h = hash_mix(h, (uint32_t)k->dtype.priority);
  h = hash_mix(h, (uint32_t)k->dtype.bitsize);
  if (k->dtype.name) {
    const unsigned char *p = (const unsigned char *)k->dtype.name;
    while (*p)
      h = hash_mix(h, (uint32_t)*p++);
  }
  for (int i = 0; i < k->n_src; i++) {
    /* hash pointer as integer — identity-based like tinygrad */
    uintptr_t p = (uintptr_t)k->src[i];
    h = hash_mix(h, (uint32_t)(p ^ (sizeof(p) > 4 ? (uint32_t)(p >> 32) : 0)));
  }
  /* Most shape nodes have neither payload nor tag. NONE hashes to zero. */
  h = hash_mix(h, k->arg.kind == POLY_ARG_NONE ? 0 : poly_arg_hash(k->arg));
  h = hash_mix(h, (uint32_t)k->tag);
  return hash_mix(h, k->tag_arg.kind == POLY_ARG_NONE ? 0 : poly_arg_hash(k->tag_arg));
}

static bool cse_eq(const void *a, const void *b) {
  const PolyUOp *ka = a, *kb = b;
  if (ka->op != kb->op) return false;
  if (!poly_dtype_eq(ka->dtype, kb->dtype)) return false;
  if (ka->n_src != kb->n_src) return false;
  for (int i = 0; i < ka->n_src; i++)
    if (ka->src[i] != kb->src[i]) return false;
  if (ka->arg.kind != kb->arg.kind || ka->tag_arg.kind != kb->tag_arg.kind || ka->tag != kb->tag)
    return false;
  return (ka->arg.kind == POLY_ARG_NONE || poly_arg_eq(ka->arg, kb->arg)) &&
         (ka->tag_arg.kind == POLY_ARG_NONE || poly_arg_eq(ka->tag_arg, kb->tag_arg));
}

static bool keep_live_cse(const void *key, void *value, void *data) {
  (void)key;
  return poly_map_get(data, poly_ptr_hash(value), value, poly_ptr_eq) != NULL;
}

typedef struct {
  PolyCtx *ctx;
  PolyMap *live;
} UOpSweep;

static bool keep_live_storage(const void *key, void *value, void *data) {
  UOpSweep *sweep = data;
  if (poly_map_get(sweep->live, poly_ptr_hash(key), key, poly_ptr_eq)) return true;
  sweep->ctx->uop_storage_bytes -= uop_storage_size(value);
  uop_storage_dispose(value);
  return false;
}

int poly_uop_cse_evict_unmarked(PolyCtx *ctx, PolyMap *live) {
  /* Tinygrad 2026-08-22/a9069c177a9d UOpMetaClass.ucache weakly interns
   * UOps (uop/ops.py:186-202,238-245). Remove each dead weak row and its
   * non-moving C record at the same outer safe point. */
  if (!ctx || !ctx->cse || !live) return -1;
  /* The storage record owns the CSE key. Drop every weak reference before
   * disposing any records, without hashing dead nodes or allocating rows. */
  memset(ctx->axis_literals, 0, sizeof(ctx->axis_literals));
  poly_map_retain(ctx->cse, keep_live_cse, live);
  UOpSweep sweep = {ctx, live};
  poly_map_retain(ctx->uop_storage, keep_live_storage, &sweep);
  return 0;
}

/* struct PolyCtx and lifecycle are in ctx.h / ctx.c */

/* UOp creation with CSE */

static bool rank_tuple_valid(const void *data, int n) {
  return n >= 0 && n <= POLY_MAX_DIMS && (n == 0 || data != NULL);
}

static bool shape_value_rank_valid(PolyUOp *shape) {
  if (!shape) return false;
  int rank = shape->op == POLY_OP_STACK ? shape->n_src : 1;
  return rank >= 0 && rank <= POLY_MAX_DIMS;
}

static bool string_tuple_valid(const char **vals, int n) {
  if (n < 0 || n > UINT16_MAX || (n > 0 && !vals)) return false;
  for (int i = 0; i < n; i++)
    if (!vals[i] || !vals[i][0]) return false;
  return true;
}

static bool opt_valid(const PolyOpt *opt) {
  if (!opt || opt->op < POLY_OPT_TC || opt->op > POLY_OPT_SWAP ||
      opt->arg_kind < POLY_OPT_ARG_NONE || opt->arg_kind > POLY_OPT_ARG_INT_TUPLE)
    return false;
  return opt->arg_kind != POLY_OPT_ARG_INT_TUPLE ||
         (opt->n_arg_tuple >= 0 && (opt->n_arg_tuple == 0 || opt->arg_tuple));
}

static bool kernel_info_valid(const PolyKernelInfo *info) {
  if (!info || !info->name || !info->name[0] || info->beam < 0 || info->n_axis_types < 0 ||
      info->n_applied_opts < 0 || info->n_opts_to_apply < 0 ||
      (info->n_axis_types > 0 && !info->axis_types) ||
      (info->n_applied_opts > 0 && !info->applied_opts) ||
      (info->n_opts_to_apply > 0 && !info->opts_to_apply) ||
      (!info->has_opts_to_apply && info->n_opts_to_apply != 0))
    return false;
  for (int i = 0; i < info->n_axis_types; i++)
    if (info->axis_types[i] < POLY_AXIS_DEVICE || info->axis_types[i] > POLY_AXIS_LOOP)
      return false;
  for (int i = 0; i < info->n_applied_opts; i++)
    if (!opt_valid(&info->applied_opts[i])) return false;
  for (int i = 0; i < info->n_opts_to_apply; i++)
    if (!opt_valid(&info->opts_to_apply[i])) return false;
  return true;
}

static bool uop_rank_arg_valid(PolyOps op, PolyUOp **src, int n_src, PolyArg arg) {
  switch (op) {
  case POLY_OP_SINK:
    return arg.kind == POLY_ARG_NONE ||
           (arg.kind == POLY_ARG_KERNEL_INFO && kernel_info_valid(arg.kernel_info));
  case POLY_OP_DEVICE:
    return arg.kind == POLY_ARG_NONE || (arg.kind == POLY_ARG_STRING && arg.str && arg.str[0]) ||
           (arg.kind == POLY_ARG_STRING_TUPLE &&
            string_tuple_valid(arg.string_tuple.vals, arg.string_tuple.n));
  case POLY_OP_BUFFER:
    /* Portable BUFFER(UNIQUE) is the device-free logical form. */
    if (arg.kind != POLY_ARG_PARAM) return n_src == 1 && src;
    /* fall through */
  case POLY_OP_ALLOC:
  case POLY_OP_EXTERN:
    if (arg.kind != POLY_ARG_PARAM) return false;
    if (!arg.param || n_src != 1 || !src || arg.param->n_devices < 0) return false;
    if (arg.param->device_is_tuple)
      return !arg.param->device && string_tuple_valid(arg.param->devices, arg.param->n_devices);
    return arg.param->n_devices == 0 && !arg.param->devices;
  case POLY_OP_COPY:
    return n_src == 1 && src &&
           (arg.kind == POLY_ARG_STRING ||
            (arg.kind == POLY_ARG_STRING_TUPLE &&
             string_tuple_valid(arg.string_tuple.vals, arg.string_tuple.n)));
  case POLY_OP_RESHAPE:
  case POLY_OP_EXPAND:
  case POLY_OP_PERMUTE:
    return arg.kind == POLY_ARG_NONE && n_src == 2 && src && shape_value_rank_valid(src[1]);
  case POLY_OP_FLIP:
    if (arg.kind != POLY_ARG_INT_TUPLE || !rank_tuple_valid(arg.int_tuple.vals, arg.int_tuple.n))
      return false;
    for (int i = 0; i < arg.int_tuple.n; i++)
      if (arg.int_tuple.vals[i] != 0 && arg.int_tuple.vals[i] != 1) return false;
    return true;
  case POLY_OP_SHRINK:
    return arg.kind == POLY_ARG_NONE && n_src == 3 && src && shape_value_rank_valid(src[1]) &&
           shape_value_rank_valid(src[2]);
  case POLY_OP_PAD:
    return arg.kind == POLY_ARG_NONE && n_src == 3 && src && shape_value_rank_valid(src[1]) &&
           shape_value_rank_valid(src[2]);
  case POLY_OP_UNSHARD:
    /* tinygrad@2026-08-22/a9069c177a9d uop/spec.py:180-182 requires integer
     * axis labels, but does not require nonnegative or sorted labels. */
    if (arg.kind != POLY_ARG_INT_TUPLE || arg.int_tuple.n <= 0 ||
        !rank_tuple_valid(arg.int_tuple.vals, arg.int_tuple.n) || n_src != arg.int_tuple.n + 1 ||
        !src)
      return false;
    for (int i = 0; i < arg.int_tuple.n; i++) {
      if (!src[i + 1] || !poly_dtype_is_int(src[i + 1]->dtype)) return false;
    }
    return true;
  case POLY_OP_REDUCE:
    return arg.kind == POLY_ARG_REDUCE && arg.reduce.num_axes >= 0 && n_src >= 1;
  case POLY_OP_ALLREDUCE:
    if (arg.kind != POLY_ARG_ALLREDUCE || n_src != 1 || !src) return false;
    if (arg.allreduce.device_is_tuple)
      return !arg.allreduce.device &&
             string_tuple_valid(arg.allreduce.devices, arg.allreduce.n_devices);
    return arg.allreduce.device && arg.allreduce.device[0] && !arg.allreduce.devices &&
           arg.allreduce.n_devices == 0;
  case POLY_OP_PARAM:
    if (arg.kind != POLY_ARG_PARAM) return true;
    if (!arg.param || arg.param->n_devices < 0) return false;
    if (arg.param->device_is_tuple)
      return !arg.param->device && string_tuple_valid(arg.param->devices, arg.param->n_devices);
    return arg.param->n_devices == 0 &&
           (!arg.param->devices || (poly_param_binding(arg.param) && !arg.param->device &&
                                    n_src == 1 && src[0]->op == POLY_OP_STACK && !src[0]->n_src));
  default:
    return true;
  }
}

static bool poly_arg_canonicalize_bigint(PolyArg *arg) {
  if (!arg || arg->kind != POLY_ARG_BIGINT) return true;
  if (arg->bigint.n_limbs > 0 && !arg->bigint.limbs) return false;
  while (arg->bigint.n_limbs > 0 && arg->bigint.limbs[arg->bigint.n_limbs - 1] == 0)
    arg->bigint.n_limbs--;
  if (arg->bigint.n_limbs == 0) {
    *arg = poly_arg_int(0);
    return true;
  }
  arg->bigint.sign = arg->bigint.sign < 0 ? -1 : 1;
  if (arg->bigint.n_limbs > 2) return true;
  uint64_t magnitude = arg->bigint.limbs[0];
  if (arg->bigint.n_limbs == 2) magnitude |= (uint64_t)arg->bigint.limbs[1] << 32;
  if (arg->bigint.sign > 0 && magnitude <= INT64_MAX) {
    *arg = poly_arg_int((int64_t)magnitude);
  } else if (arg->bigint.sign < 0 && magnitude <= (UINT64_C(1) << 63)) {
    *arg = poly_arg_int(magnitude == (UINT64_C(1) << 63) ? INT64_MIN : -(int64_t)magnitude);
  }
  return true;
}

static bool poly_arg_copy_to_storage(PolyUOpStorage *storage, PolyArg *dst) {
  if (!storage || !dst) return false;
  if (dst->kind == POLY_ARG_INT_TUPLE && dst->int_tuple.n > 0) {
    int64_t *vals =
        uop_storage_alloc(storage, dst->int_tuple.n * sizeof(int64_t), _Alignof(int64_t));
    if (!vals) return false;
    memcpy(vals, dst->int_tuple.vals, dst->int_tuple.n * sizeof(int64_t));
    dst->int_tuple.vals = vals;
  } else if (dst->kind == POLY_ARG_BIGINT && dst->bigint.n_limbs > 0 && dst->bigint.limbs) {
    uint32_t *limbs = uop_storage_alloc(
        storage, (size_t)dst->bigint.n_limbs * sizeof(uint32_t), _Alignof(uint32_t)
    );
    if (!limbs) return false;
    memcpy(limbs, dst->bigint.limbs, (size_t)dst->bigint.n_limbs * sizeof(uint32_t));
    dst->bigint.limbs = limbs;
  } else if (dst->kind == POLY_ARG_RANGE && dst->range.n_extra > 0) {
    int64_t *extra =
        uop_storage_alloc(storage, (size_t)dst->range.n_extra * sizeof(int64_t), _Alignof(int64_t));
    if (!extra) return false;
    memcpy(extra, dst->range.extra, (size_t)dst->range.n_extra * sizeof(int64_t));
    dst->range.extra = extra;
  } else if (dst->kind == POLY_ARG_STRING && dst->str) {
    size_t len = strlen(dst->str);
    char *s = uop_storage_alloc(storage, len + 1, 1);
    if (!s) return false;
    memcpy(s, dst->str, len + 1);
    dst->str = s;
  } else if (dst->kind == POLY_ARG_STRING_TUPLE && dst->string_tuple.n > 0) {
    const char **vals = uop_storage_alloc(
        storage, (size_t)dst->string_tuple.n * sizeof(*vals), _Alignof(const char *)
    );
    if (!vals) return false;
    for (int i = 0; i < dst->string_tuple.n; i++) {
      size_t len = strlen(dst->string_tuple.vals[i]);
      char *value = uop_storage_alloc(storage, len + 1, 1);
      if (!value) return false;
      memcpy(value, dst->string_tuple.vals[i], len + 1);
      vals[i] = value;
    }
    dst->string_tuple.vals = vals;
  } else if (dst->kind == POLY_ARG_ALLREDUCE && dst->allreduce.device_is_tuple && dst->allreduce.n_devices > 0) {
    const char **vals = uop_storage_alloc(
        storage, (size_t)dst->allreduce.n_devices * sizeof(*vals), _Alignof(const char *)
    );
    if (!vals) return false;
    for (int i = 0; i < dst->allreduce.n_devices; i++) {
      size_t len = strlen(dst->allreduce.devices[i]);
      char *value = uop_storage_alloc(storage, len + 1, 1);
      if (!value) return false;
      memcpy(value, dst->allreduce.devices[i], len + 1);
      vals[i] = value;
    }
    dst->allreduce.devices = vals;
  } else if (dst->kind == POLY_ARG_ALLREDUCE && dst->allreduce.device) {
    size_t len = strlen(dst->allreduce.device);
    char *value = uop_storage_alloc(storage, len + 1, 1);
    if (!value) return false;
    memcpy(value, dst->allreduce.device, len + 1);
    dst->allreduce.device = value;
  } else if (dst->kind == POLY_ARG_BUFFERIZE_OPTS &&
             dst->bufferize_opts.device_is_tuple && dst->bufferize_opts.n_devices > 0) {
    const char **vals = uop_storage_alloc(
        storage, (size_t)dst->bufferize_opts.n_devices * sizeof(*vals), _Alignof(const char *)
    );
    if (!vals) return false;
    for (int i = 0; i < dst->bufferize_opts.n_devices; i++) {
      size_t len = strlen(dst->bufferize_opts.devices[i]);
      char *value = uop_storage_alloc(storage, len + 1, 1);
      if (!value) return false;
      memcpy(value, dst->bufferize_opts.devices[i], len + 1);
      vals[i] = value;
    }
    dst->bufferize_opts.devices = vals;
  } else if (dst->kind == POLY_ARG_BUFFERIZE_OPTS && dst->bufferize_opts.device) {
    size_t len = strlen(dst->bufferize_opts.device);
    char *s = uop_storage_alloc(storage, len + 1, 1);
    if (!s) return false;
    memcpy(s, dst->bufferize_opts.device, len + 1);
    dst->bufferize_opts.device = s;
  } else if (dst->kind == POLY_ARG_TENSOR_CORE) {
    if (dst->tensor_core.device) {
      size_t len = strlen(dst->tensor_core.device);
      char *s = uop_storage_alloc(storage, len + 1, 1);
      if (!s) return false;
      memcpy(s, dst->tensor_core.device, len + 1);
      dst->tensor_core.device = s;
    }
    for (int d = 0; d < 3; d++) {
      int n = dst->tensor_core.n_upcast_axes[d];
      if (n <= 0) continue;
      int64_t(*pairs)[2] =
          uop_storage_alloc(storage, (size_t)n * sizeof(*pairs), _Alignof(int64_t));
      if (!pairs) return false;
      memcpy(pairs, dst->tensor_core.upcast_axes[d], (size_t)n * sizeof(*pairs));
      dst->tensor_core.upcast_axes[d] = pairs;
    }
  } else if (dst->kind == POLY_ARG_BYTES && dst->bytes.n > 0 && dst->bytes.data) {
    uint8_t *data = uop_storage_alloc(storage, (size_t)dst->bytes.n, 1);
    if (!data) return false;
    memcpy(data, dst->bytes.data, (size_t)dst->bytes.n);
    dst->bytes.data = data;
  } else if (dst->kind == POLY_ARG_PARAM && dst->param) {
    PolyParamArg *param = uop_storage_alloc(storage, sizeof(*param), _Alignof(PolyParamArg));
    if (!param) return false;
    *param = *dst->param;
    if (!poly_arg_copy_to_storage(storage, &param->min_val) ||
        !poly_arg_copy_to_storage(storage, &param->max_val))
      return false;
    if (param->name) {
      size_t len = strlen(param->name);
      char *name = uop_storage_alloc(storage, len + 1, 1);
      if (!name) return false;
      memcpy(name, param->name, len + 1);
      param->name = name;
    }
    if (param->device) {
      size_t len = strlen(param->device);
      char *device = uop_storage_alloc(storage, len + 1, 1);
      if (!device) return false;
      memcpy(device, param->device, len + 1);
      param->device = device;
    }
    if (poly_param_binding(param)) {
      PolyVarBinding *binding =
          uop_storage_alloc(storage, sizeof(*binding), _Alignof(PolyVarBinding));
      if (!binding) return false;
      *binding = *param->binding;
      param->binding = binding;
    } else if (param->n_devices > 0) {
      const char **devices = uop_storage_alloc(
          storage, (size_t)param->n_devices * sizeof(*devices), _Alignof(const char *)
      );
      if (!devices) return false;
      for (int i = 0; i < param->n_devices; i++) {
        size_t len = strlen(param->devices[i]);
        char *device = uop_storage_alloc(storage, len + 1, 1);
        if (!device) return false;
        memcpy(device, param->devices[i], len + 1);
        devices[i] = device;
      }
      param->devices = devices;
    }
    dst->param = param;
  } else if (dst->kind == POLY_ARG_CALL_INFO && dst->call_info) {
    PolyCallInfo *info = uop_storage_alloc(storage, sizeof(*info), _Alignof(PolyCallInfo));
    if (!info) return false;
    *info = *dst->call_info;
    if (info->name) {
      size_t len = strlen(info->name);
      char *name = uop_storage_alloc(storage, len + 1, 1);
      if (!name) return false;
      memcpy(name, info->name, len + 1);
      info->name = name;
    }
    dst->call_info = info;
  } else if (dst->kind == POLY_ARG_PROGRAM_INFO && dst->program_info) {
    const PolyProgramInfo *src = dst->program_info;
    if (src->n_vars < 0 || src->n_globals < 0 || src->n_outs < 0 || src->n_ins < 0 ||
        (src->n_vars > 0 && !src->vars) || (src->n_globals > 0 && !src->globals) ||
        (src->n_outs > 0 && !src->outs) || (src->n_ins > 0 && !src->ins))
      return false;
    PolyProgramInfo *info = uop_storage_alloc(storage, sizeof(*info), _Alignof(PolyProgramInfo));
    if (!info) return false;
    *info = *src;
    if (src->name) {
      size_t len = strlen(src->name);
      char *name = uop_storage_alloc(storage, len + 1, 1);
      if (!name) return false;
      memcpy(name, src->name, len + 1);
      info->name = name;
    }
    if (src->target) {
      size_t len = strlen(src->target);
      char *target = uop_storage_alloc(storage, len + 1, 1);
      if (!target) return false;
      memcpy(target, src->target, len + 1);
      info->target = target;
    }
    if (src->n_vars > 0) {
      info->vars = uop_storage_alloc(
          storage, (size_t)src->n_vars * sizeof(*info->vars), _Alignof(PolyUOp *)
      );
      if (!info->vars) return false;
      memcpy(info->vars, src->vars, (size_t)src->n_vars * sizeof(*info->vars));
    }
    const int *source_arrays[3] = {src->globals, src->outs, src->ins};
    int counts[3] = {src->n_globals, src->n_outs, src->n_ins};
    int **target_arrays[3] = {&info->globals, &info->outs, &info->ins};
    for (int field = 0; field < 3; field++) {
      if (counts[field] <= 0) continue;
      *target_arrays[field] =
          uop_storage_alloc(storage, (size_t)counts[field] * sizeof(int), _Alignof(int));
      if (!*target_arrays[field]) return false;
      memcpy(*target_arrays[field], source_arrays[field], (size_t)counts[field] * sizeof(int));
    }
    dst->program_info = info;
  } else if (dst->kind == POLY_ARG_KERNEL_INFO && dst->kernel_info) {
    const PolyKernelInfo *src = dst->kernel_info;
    PolyKernelInfo *info = uop_storage_alloc(storage, sizeof(*info), _Alignof(PolyKernelInfo));
    if (!info) return false;
    *info = *src;
    if (src->name) {
      size_t len = strlen(src->name);
      char *name = uop_storage_alloc(storage, len + 1, 1);
      if (!name) return false;
      memcpy(name, src->name, len + 1);
      info->name = name;
    }
    if (src->n_axis_types > 0) {
      PolyAxisType *axis_types = uop_storage_alloc(
          storage, (size_t)src->n_axis_types * sizeof(*axis_types), _Alignof(PolyAxisType)
      );
      if (!axis_types) return false;
      memcpy(axis_types, src->axis_types, (size_t)src->n_axis_types * sizeof(*axis_types));
      info->axis_types = axis_types;
    }
    const PolyOpt *option_sets[2] = {src->applied_opts, src->opts_to_apply};
    int option_counts[2] = {src->n_applied_opts, src->n_opts_to_apply};
    const PolyOpt **destinations[2] = {&info->applied_opts, &info->opts_to_apply};
    for (int set = 0; set < 2; set++) {
      if (option_counts[set] <= 0) continue;
      PolyOpt *opts =
          uop_storage_alloc(storage, (size_t)option_counts[set] * sizeof(*opts), _Alignof(PolyOpt));
      if (!opts) return false;
      memcpy(opts, option_sets[set], (size_t)option_counts[set] * sizeof(*opts));
      for (int i = 0; i < option_counts[set]; i++) {
        if (opts[i].arg_kind != POLY_OPT_ARG_INT_TUPLE || opts[i].n_arg_tuple <= 0) continue;
        int64_t *tuple = uop_storage_alloc(
            storage, (size_t)opts[i].n_arg_tuple * sizeof(*tuple), _Alignof(int64_t)
        );
        if (!tuple) return false;
        memcpy(tuple, opts[i].arg_tuple, (size_t)opts[i].n_arg_tuple * sizeof(*tuple));
        opts[i].arg_tuple = tuple;
      }
      *destinations[set] = opts;
    }
    if (src->estimates) {
      PolyEstimates *estimates =
          uop_storage_alloc(storage, sizeof(*estimates), _Alignof(PolyEstimates));
      if (!estimates) return false;
      *estimates = *src->estimates;
      info->estimates = estimates;
    }
    dst->kernel_info = info;
  }
  return true;
}

static PolyUOp *poly_uop_internal(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dtype,
    PolyUOp **src,
    int n_src,
    PolyArg arg,
    int32_t tag,
    PolyArg tag_arg
) {
  if (!ctx || n_src < 0) return NULL;
  if (n_src > UINT16_MAX) {
    fprintf(
        stderr, "polygrad: %s requires %d sources; limit is %u\n", poly_op_name(op), n_src,
        (unsigned)UINT16_MAX
    );
    return NULL;
  }
  if (n_src > 0 && !src) return NULL;
  for (int i = 0; i < n_src; i++)
    if (!src[i]) return NULL;
  /* Python ints have one value identity regardless of construction history.
   * Canonicalize the C carrier before hashing so signed-64 values cannot
   * acquire a second BIGINT CSE identity. */
  if (!poly_arg_canonicalize_bigint(&arg) || !poly_arg_canonicalize_bigint(&tag_arg)) return NULL;
  /* The integer arm owns no string/tuple storage. Reject ambiguous C carriers
   * before hashing or copying; Python's union value cannot represent them. */
  if (arg.kind == POLY_ARG_BUFFERIZE_OPTS && arg.bufferize_opts.device_is_int &&
      (arg.bufferize_opts.device_is_tuple || arg.bufferize_opts.device ||
       arg.bufferize_opts.devices || arg.bufferize_opts.n_devices))
    return NULL;
  /* Current tinygrad stores the target DType as CAST/BITCAST.arg and derives
   * the node dtype from it (uop/ops.py:169-172, mixin/dtype.py:16-50).
   * Keep accepting the old internal NONE spelling only at this constructor
   * boundary so every newly interned UOp has the current exact identity. */
  if (op == POLY_OP_CAST || op == POLY_OP_BITCAST) {
    if (arg.kind == POLY_ARG_NONE) arg = poly_arg_dtype(dtype);
    if (n_src != 1 || arg.kind != POLY_ARG_DTYPE || !poly_dtype_eq(arg.dtype, dtype)) return NULL;
  }

  PolyParamArg normalized_param;
  if (arg.kind == POLY_ARG_PARAM && arg.param) {
    normalized_param = *arg.param;
    if (op != POLY_OP_ALLOC) normalized_param.bind_on_realize = false;
    if (normalized_param.dtype.bitsize == 0) normalized_param.dtype = dtype;
    if (normalized_param.has_minmax) {
      if (!poly_arg_canonicalize_bigint(&normalized_param.min_val) ||
          !poly_arg_canonicalize_bigint(&normalized_param.max_val))
        return NULL;
      bool ordered = false;
      int cmp =
          poly_arg_python_numeric_cmp(normalized_param.min_val, normalized_param.max_val, &ordered);
      if (!ordered || cmp > 0) return NULL;
    } else {
      normalized_param.min_val = normalized_param.max_val = poly_arg_none();
    }
    arg.param = &normalized_param;
  }

  if (!uop_rank_arg_valid(op, src, n_src, arg)) return NULL;

  /* Only the immutable fields participate in CSE. Use the resident node
   * itself as the map key so each record owns just one copy of both args. */
  PolyUOp key = {
      .op = op,
      .dtype = dtype,
      .src = src,
      .n_src = (uint16_t)n_src,
      .arg = arg,
      .tag = tag,
      .tag_arg = tag_arg};
  uint32_t h = cse_hash(&key);

  /* tinygrad@2026-08-22/a9069c177a9d uop/ops.py:186-202 interns every
   * (op,dtype,src,arg,tag), including INS. Tags distinguish occurrences. */
  PolyUOp *existing = poly_map_get(ctx->cse, h, &key, cse_eq);
  if (existing) return existing;
  if (ctx->compiler_query_active) {
    if (poly_active_compiler_query->failed || !poly_active_compiler_query->nodes_left) {
      poly_active_compiler_query->failed = true;
      return NULL;
    }
    poly_active_compiler_query->nodes_left--;
  }

  /* unbind() returns a borrowed pointer without a context argument. Keep
   * the canonical unbound PARAM alive, including on import and dtype rewrites.
   * Only val participates in arg identity. Never trust a foreign var pointer. */
  PolyVarBinding bound;
  if (arg.kind == POLY_ARG_PARAM && poly_param_binding(arg.param)) {
    if (op != POLY_OP_PARAM) return NULL;
    bound.value = arg.param->binding->value;
    bool lo_ok = false, hi_ok = false;
    int lower = poly_arg_python_numeric_cmp(poly_arg_int(bound.value), arg.param->min_val, &lo_ok);
    int upper = poly_arg_python_numeric_cmp(poly_arg_int(bound.value), arg.param->max_val, &hi_ok);
    if (!lo_ok || !hi_ok || lower < 0 || upper > 0 ||
        (arg.param->has_multiple_of &&
         (arg.param->multiple_of <= 0 || bound.value % arg.param->multiple_of)))
      return NULL;
    PolyParamArg base = *arg.param;
    base.binding = NULL;
    bound.var = poly_uop_internal(ctx, op, dtype, src, n_src, poly_arg_param(&base), tag, tag_arg);
    if (!bound.var) return NULL;
    normalized_param.binding = &bound;
  }

  /* C ownership mechanics for Tinygrad's weak UOp objects: one non-moving
   * record owns the node and ordered sources. */
  PolyUOpStorage *storage = uop_storage_new(&key, h);
  if (!storage) return NULL;
  PolyUOp *u = &storage->uop;

  /* Tinygrad UOps own immutable arg/tag objects. Keep their C payloads in the
   * same weak record so the mark/sweep lifetime is identical. */
  if (!poly_arg_copy_to_storage(storage, &u->arg) ||
      !poly_arg_copy_to_storage(storage, &u->tag_arg)) {
    uop_storage_dispose(storage);
    return NULL;
  }
  cache_uop_addrspace(u);

  if (!uop_storage_register(ctx, storage)) {
    uop_storage_dispose(storage);
    return NULL;
  }
  if (!poly_map_try_set(ctx->cse, h, u, u, cse_eq)) {
    uop_storage_free(ctx, u);
    return NULL;
  }
  return u;
}

PolyUOp *poly_uop(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dtype,
    PolyUOp **src,
    int n_src,
    PolyArg arg
) {
  return poly_uop_internal(ctx, op, dtype, src, n_src, arg, 0, poly_arg_none());
}

/* Current tinygrad UOp.unshard (`tinygrad/uop/ops.py:667-681`). C callers
 * pass sorted axes explicitly; each axis keeps its sharding expression. */
PolyUOp *poly_uop_unshard(
    PolyCtx *ctx,
    PolyUOp *value,
    const int64_t *axes,
    PolyUOp **ranges,
    int n_axes
) {
  if (!ctx || !value || !axes || !ranges || n_axes <= 0 || n_axes > POLY_MAX_DIMS) return NULL;
  PolyUOp *src[POLY_MAX_DIMS + 1];
  int64_t sorted_axes[POLY_MAX_DIMS];
  PolyUOp *sorted_ranges[POLY_MAX_DIMS];
  for (int i = 0; i < n_axes; i++) {
    if (axes[i] < 0 || axes[i] >= POLY_MAX_DIMS || !ranges[i] ||
        !poly_dtype_is_int(ranges[i]->dtype))
      return NULL;
    int pos = i;
    while (pos > 0 && sorted_axes[pos - 1] > axes[i]) {
      sorted_axes[pos] = sorted_axes[pos - 1];
      sorted_ranges[pos] = sorted_ranges[pos - 1];
      pos--;
    }
    if (pos > 0 && sorted_axes[pos - 1] == axes[i]) return NULL;
    sorted_axes[pos] = axes[i];
    sorted_ranges[pos] = ranges[i];
  }
  src[0] = value;
  for (int i = 0; i < n_axes; i++)
    src[i + 1] = sorted_ranges[i];
  return poly_uop(
      ctx, POLY_OP_UNSHARD, value->dtype, src, n_axes + 1, poly_arg_int_tuple(sorted_axes, n_axes)
  );
}

/* Current tinygrad UOp.allreduce (`tinygrad/uop/ops.py:654-656`). */
PolyUOp *poly_uop_allreduce(PolyCtx *ctx, PolyUOp *value, PolyOps op, PolyUOp *device) {
  if (!ctx || !value || !device || device->op != POLY_OP_DEVICE) return NULL;
  PolyArg arg;
  if (device->arg.kind == POLY_ARG_STRING_TUPLE)
    arg = poly_arg_allreduce(op, NULL, device->arg.string_tuple.vals, device->arg.string_tuple.n);
  else if (device->arg.kind == POLY_ARG_STRING)
    arg = poly_arg_allreduce(op, device->arg.str, NULL, 0);
  else
    return NULL;
  return poly_uop1(ctx, POLY_OP_ALLREDUCE, value->dtype, value, arg);
}

/* Current tinygrad UOp.range (`tinygrad/uop/ops.py:563-565`). */
PolyUOp *poly_uop_range_expr(
    PolyCtx *ctx,
    PolyUOp *bound,
    int64_t axis_id,
    PolyAxisType axis_type
) {
  if (!ctx || !bound || !poly_dtype_is_int(bound->dtype) || axis_type < POLY_AXIS_DEVICE ||
      axis_type > POLY_AXIS_LOOP)
    return NULL;
  PolyUOp *end = poly_uop_cast(ctx, bound, POLY_WEAKINT);
  return end ? poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, end, poly_arg_range(axis_id, axis_type))
             : NULL;
}

PolyUOp *poly_uop_range(PolyCtx *ctx, int64_t bound, int64_t axis_id, PolyAxisType axis_type) {
  return bound >= 0 ? poly_uop_range_expr(ctx, poly_uop_const_int(ctx, bound), axis_id, axis_type)
                    : NULL;
}

PolyUOp *poly_uop_tagged(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dtype,
    PolyUOp **src,
    int n_src,
    PolyArg arg,
    int32_t tag
) {
  return poly_uop_internal(ctx, op, dtype, src, n_src, arg, tag, poly_arg_none());
}

PolyUOp *poly_uop_tagged_arg(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dtype,
    PolyUOp **src,
    int n_src,
    PolyArg arg,
    int32_t tag,
    PolyArg tag_arg
) {
  return poly_uop_internal(ctx, op, dtype, src, n_src, arg, tag, tag_arg);
}

/* Current Tinygrad uop/ops.py:UOp.replace(src=...). */
PolyUOp *poly_uop_replace_src(PolyCtx *ctx, PolyUOp *u, PolyUOp **src) {
  if (!ctx || !u || (u->n_src > 0 && !src)) return NULL;
  return (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(ctx, u->op, u->dtype, src, u->n_src, u->arg, u->tag, u->tag_arg)
             : poly_uop(ctx, u->op, u->dtype, src, u->n_src, u->arg);
}

PolyUOp *poly_uop0(PolyCtx *ctx, PolyOps op, PolyDType dtype, PolyArg arg) {
  return poly_uop(ctx, op, dtype, NULL, 0, arg);
}

PolyUOp *poly_uop1(PolyCtx *ctx, PolyOps op, PolyDType dtype, PolyUOp *s0, PolyArg arg) {
  PolyUOp *src[] = {s0};
  return poly_uop(ctx, op, dtype, src, 1, arg);
}

PolyUOp *poly_shape_to_shape_arg(PolyCtx *ctx, PolyUOp **items, int n_items) {
  /* Exact C port of current tinygrad uop/ops.py:shape_to_shape_arg: a sole
   * dimension is the shape argument itself; all other ranks use STACK. */
  if (!ctx || !rank_tuple_valid(items, n_items)) return NULL;
  for (int i = 0; i < n_items; i++)
    if (!items[i] || !poly_dtype_is_int(items[i]->dtype)) return NULL;
  if (n_items == 1) return items[0];
  return poly_uop(
      ctx, POLY_OP_STACK, n_items == 0 ? POLY_VOID : POLY_WEAKINT, items, n_items, poly_arg_none()
  );
}

PolyUOp *poly_uop_static_shape_arg(PolyCtx *ctx, const int64_t *dims, int ndim) {
  if (!ctx || !rank_tuple_valid(dims, ndim)) return NULL;
  PolyUOp *vals[POLY_MAX_DIMS];
  for (int i = 0; i < ndim; i++)
    vals[i] = poly_uop_const_int(ctx, dims[i]);
  return poly_shape_to_shape_arg(ctx, vals, ndim);
}

/* Every nontrivial order is a STACK of constant weak integers. Shape,
 * indexing and the gradient must agree on the same bijection. */
int poly_uop_permute_order(const PolyUOp *u, int64_t *order, int64_t *inverse) {
  if (!u || u->op != POLY_OP_PERMUTE || u->n_src != 2 || u->arg.kind != POLY_ARG_NONE) return -1;
  PolyUOp *axes = u->src[1];
  if (axes->op != POLY_OP_STACK || axes->n_src > POLY_MAX_DIMS) return -1;
  bool seen[POLY_MAX_DIMS] = {false};
  for (int i = 0; i < axes->n_src; i++) {
    PolyUOp *a = axes->src[i];
    if (a->op != POLY_OP_CONST || a->arg.kind != POLY_ARG_INT ||
        !poly_dtype_eq(a->dtype, POLY_WEAKINT))
      return -1;
    int64_t k = a->arg.i;
    if (k < 0 || k >= axes->n_src || seen[k]) return -1;
    seen[k] = true;
    if (order) order[i] = k;
    if (inverse) inverse[k] = i;
  }
  return axes->n_src;
}

int poly_uop_broadcast_shape(
    PolyCtx *ctx,
    PolyUOp **src,
    int n_src,
    PolyUOp **out_dims,
    int max_dims
) {
  if (!ctx || !src || n_src <= 0 || !out_dims || max_dims < 0) return -1;
  int ndim = 0;
  for (int i = 0; i < n_src; i++) {
    if (!src[i]) return -1;
    int source_ndim = poly_uop_ndim(ctx, src[i]);
    if (source_ndim < 0 || source_ndim > max_dims) return -1;
    if (source_ndim > ndim) ndim = source_ndim;
  }

  for (int axis = 0; axis < ndim; axis++) {
    PolyUOp *selected = NULL;
    int64_t selected_value = 0;
    bool selected_is_const = false;
    for (int i = 0; i < n_src; i++) {
      int source_ndim = poly_uop_ndim(ctx, src[i]);
      int source_axis = axis - (ndim - source_ndim);
      PolyUOp *dim = source_axis >= 0 ? poly_uop_shape_dim(ctx, src[i], source_axis)
                                      : poly_uop_const_int(ctx, 1);
      int64_t value = 0;
      bool is_const = dim && poly_uop_const_i64(dim, &value) == 0;
      if (!dim) return -1;
      if (is_const && value == 1) continue;
      if (!selected) {
        selected = dim;
        selected_value = value;
        selected_is_const = is_const;
      } else if (selected != dim && !(selected_is_const && is_const && selected_value == value)) {
        return -1;
      }
    }
    out_dims[axis] = selected ? selected : poly_uop_const_int(ctx, 1);
  }
  return ndim;
}

/* v0.15 UOp.ssimplify returns a host scalar for CAST(CONST).
 * Keep dynamic expressions intact. The matcher has already committed
 * concrete literals, but a cast to weakint can still change the value. */
PolyUOp *poly_uop_ssimplify(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u || !poly_ctx_owns_ptr(ctx, u)) return NULL;
  if (u->op == POLY_OP_CONST) return u;
  u = poly_graph_rewrite(ctx, u, poly_symbolic());
  if (u && u->op == POLY_OP_CAST && u->n_src == 1 && u->src[0]->op == POLY_OP_CONST)
    return poly_dtype_is_weak(u->dtype) ? poly_uop_const(ctx, u->src[0]->arg, u->dtype) : u->src[0];
  return u;
}

int poly_uop_as_shape(PolyCtx *ctx, PolyUOp *shape_arg, PolyUOp **items, int max_items) {
  if (!ctx || !shape_arg || max_items < 0) return -1;
  int n = shape_arg->op == POLY_OP_STACK ? shape_arg->n_src : 1;
  if (n < 0 || n > max_items || (n > 0 && !items)) return -1;
  for (int i = 0; i < n; i++) {
    PolyUOp *item = shape_arg->op == POLY_OP_STACK ? shape_arg->src[i] : shape_arg;
    if (!item || !poly_dtype_is_int(item->dtype)) return -1;
    items[i] = poly_uop_ssimplify(ctx, item);
    if (!items[i]) return -1;
  }
  return n;
}

PolyUOp *poly_uop2(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dtype,
    PolyUOp *s0,
    PolyUOp *s1,
    PolyArg arg
) {
  PolyUOp *src[] = {s0, s1};
  return poly_uop(ctx, op, dtype, src, 2, arg);
}

PolyUOp *poly_uop3(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dtype,
    PolyUOp *s0,
    PolyUOp *s1,
    PolyUOp *s2,
    PolyArg arg
) {
  PolyUOp *src[] = {s0, s1, s2};
  return poly_uop(ctx, op, dtype, src, 3, arg);
}

/* Exact C port of current UOp._rop (tinygrad/uop/ops.py:630-638).
 * Public reduction axes are sorted, proved-singleton axes are skipped, actual
 * reduction axes are moved to the prefix, and REDUCE stores only their count. */
PolyUOp *poly_uop_reduce_axis(
    PolyCtx *ctx,
    PolyOps reduce_op,
    PolyUOp *src,
    int64_t *axes,
    int n_axes
) {
  if (!ctx || !src || !rank_tuple_valid(axes, n_axes)) return NULL;
  if (n_axes == 0) return src;

  int ndim = poly_uop_ndim(ctx, src);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  int64_t requested[POLY_MAX_DIMS];
  for (int i = 0; i < n_axes; i++) {
    int64_t axis = axes[i] < 0 ? axes[i] + ndim : axes[i];
    if (axis < 0 || axis >= ndim) return NULL;
    requested[i] = axis;
  }
  for (int i = 1; i < n_axes; i++) {
    int64_t axis = requested[i];
    int j = i - 1;
    while (j >= 0 && requested[j] > axis) {
      requested[j + 1] = requested[j];
      j--;
    }
    requested[j + 1] = axis;
  }
  for (int i = 1; i < n_axes; i++)
    if (requested[i] == requested[i - 1]) return NULL;

  int64_t reduced[POLY_MAX_DIMS];
  int n_reduced = 0;
  for (int i = 0; i < n_axes; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, src, (int)requested[i]);
    int64_t vmin = 0, vmax = 0;
    if (!dim) return NULL;
    poly_uop_minmax(ctx, dim, &vmin, &vmax);
    if (vmin == 1 && vmax == 1) continue;
    reduced[n_reduced++] = requested[i];
  }

  PolyUOp *ret = src;
  if (n_reduced > 0) {
    int64_t perm[POLY_MAX_DIMS];
    int n_perm = 0;
    for (int i = 0; i < n_reduced; i++)
      perm[n_perm++] = reduced[i];
    for (int axis = 0; axis < ndim; axis++) {
      bool is_reduced = false;
      for (int i = 0; i < n_reduced; i++)
        if (reduced[i] == axis) {
          is_reduced = true;
          break;
        }
      if (!is_reduced) perm[n_perm++] = axis;
    }
    bool identity = n_perm == ndim;
    for (int i = 0; identity && i < ndim; i++)
      identity = perm[i] == i;
    PolyUOp *ordered = identity ? src : poly_uop_permute(ctx, src, perm, ndim);
    ret = ordered
              ? poly_uop1(
                    ctx, POLY_OP_REDUCE, src->dtype, ordered, poly_arg_reduce(reduce_op, n_reduced)
                )
              : NULL;
    if (!ret) return NULL;
  }

  if (n_reduced != n_axes) {
    PolyUOp *shape[POLY_MAX_DIMS];
    int n_shape = 0;
    for (int axis = 0; axis < ndim; axis++) {
      bool requested_axis = false;
      for (int i = 0; i < n_axes; i++)
        if (requested[i] == axis) {
          requested_axis = true;
          break;
        }
      if (!requested_axis) {
        shape[n_shape] = poly_uop_shape_dim(ctx, src, axis);
        if (!shape[n_shape++]) return NULL;
      }
    }
    ret = poly_uop_reshape_symbolic(ctx, ret, shape, n_shape);
  }
  return ret;
}

/* Toposort (iterative DFS, mirrors tinygrad's toposort) */

typedef enum {
  POLY_TOPO_RESULT_ARENA,
  POLY_TOPO_RESULT_OWNED,
  POLY_TOPO_RESULT_SCRATCH,
} PolyTopoResultStorage;

static PolyUOp **toposort_result_alloc(PolyCtx *ctx, int cap, PolyTopoResultStorage storage) {
  size_t nbytes = (size_t)cap * sizeof(PolyUOp *);
  switch (storage) {
  case POLY_TOPO_RESULT_OWNED:
    return poly_compiler_malloc(nbytes);
  case POLY_TOPO_RESULT_SCRATCH:
    return ctx ? poly_ctx_scratch_alloc(ctx, nbytes, _Alignof(PolyUOp *)) : NULL;
  case POLY_TOPO_RESULT_ARENA:
  default:
    return ctx ? poly_arena_alloc(ctx->arena, nbytes, _Alignof(PolyUOp *)) : NULL;
  }
}

/* Only pointer membership is needed here. Keep the common small graph local
 * and use one pointer per slot, with NULL reserved for an empty slot. */
struct PolyUOpSet {
  PolyUOp **slots;
  size_t cap, len;
  PolyUOp *small[64];
};

static inline PolyUOp **uop_slot(const PolyUOpSet *set, const PolyUOp *node) {
  size_t i = poly_ptr_hash_inline(node) & (set->cap - 1);
  while (set->slots[i] && set->slots[i] != node)
    i = (i + 1) & (set->cap - 1);
  return set->slots + i;
}

static bool uop_set_grow(PolyUOpSet *set) {
  size_t cap = set->cap;
  if (cap > SIZE_MAX / 2 / sizeof(*set->slots)) return false;
  PolyUOp **slots = poly_compiler_calloc(cap * 2, sizeof(*slots));
  if (!slots) return false;
  PolyUOp **old = set->slots;
  set->slots = slots;
  set->cap = cap * 2;
  for (size_t i = 0; i < cap; i++)
    if (old[i]) *uop_slot(set, old[i]) = old[i];
  if (old != set->small) free(old);
  return true;
}

static void uop_set_clear(PolyUOpSet *set) {
  if (set->slots != set->small) free(set->slots);
}

/* A frame holds only the next unvisited edge. Pushing all siblings can
 * require space proportional to the edge count on a deep, wide DAG.
 * Immutable UOps cannot cycle, so an admitted node cannot be encountered
 * again until after emission. A rejected gate stays eligible on later edges. */
static bool topo_walk(
    PolyCtx *ctx,
    PolyUOp *root,
    bool (*gate_simple)(PolyUOp *),
    bool (*gate_user)(PolyUOp *, void *),
    void *user_data,
    bool enter_calls,
    PolyUOpSet *seen,
    PolyTopoResultStorage storage,
    PolyUOp ***out,
    bool (*visit)(PolyCtx *, PolyUOp *)
) {
  typedef struct {
    PolyUOp *node;
    unsigned next;
  } Frame;
  Frame local[32], *stack = local;
  size_t depth = 0, stack_cap = sizeof(local) / sizeof(*local);
  seen->slots = seen->small;
  seen->cap = sizeof(seen->small) / sizeof(*seen->small);
  size_t n = 0, cap = 64;
  PolyUOp **result = out ? toposort_result_alloc(ctx, cap, storage) : NULL;
  if (out && !result) goto fail;

  PolyUOp *node = root;
  for (;;) {
    PolyUOp **slot = uop_slot(seen, node);
    if (!*slot && (!gate_simple || gate_simple(node)) &&
        (!gate_user || gate_user(node, user_data))) {
      if (seen->len == INT_MAX) goto fail;
      if (seen->len >= seen->cap / 4 * 3) {
        if (!uop_set_grow(seen)) goto fail;
        slot = uop_slot(seen, node);
      }
      *slot = node;
      seen->len++;
      if (depth == stack_cap) {
        if (stack_cap > SIZE_MAX / 2 / sizeof(*stack)) goto fail;
        stack_cap *= 2;
        Frame *grown =
            poly_compiler_realloc(stack == local ? NULL : stack, stack_cap * sizeof(*stack));
        if (!grown) goto fail;
        if (stack == local) memcpy(grown, local, sizeof(local));
        stack = grown;
      }
      bool opaque = !enter_calls && (node->op == POLY_OP_CALL || node->op == POLY_OP_FUNCTION);
      stack[depth++] = (Frame){node, opaque ? 1u : 0u};
    }
    while (depth) {
      Frame *frame = &stack[depth - 1];
      if (frame->next < frame->node->n_src) break;
      depth--;
      if (!out) {
        if (visit && !visit(ctx, frame->node)) goto fail;
        continue;
      }
      if (n == cap) {
        if (cap > SIZE_MAX / 2 / sizeof(*result) || cap > INT_MAX / 2) goto fail;
        cap *= 2;
        PolyUOp **grown = storage == POLY_TOPO_RESULT_OWNED
                              ? poly_compiler_realloc(result, cap * sizeof(*result))
                              : toposort_result_alloc(ctx, cap, storage);
        if (!grown) goto fail;
        if (storage != POLY_TOPO_RESULT_OWNED) memcpy(grown, result, n * sizeof(*result));
        result = grown;
      }
      result[n++] = frame->node;
    }
    if (!depth) break;
    Frame *parent = &stack[depth - 1];
    node = parent->node->src[parent->next++];
  }
  if (stack != local) free(stack);
  if (out) *out = result;
  return true;
fail:
  poly_compiler_query_fail();
  if (stack != local) free(stack);
  if (storage == POLY_TOPO_RESULT_OWNED) free(result);
  return false;
}

static PolyUOp **toposort_worker(
    PolyCtx *ctx,
    PolyUOp *root,
    int *n_out,
    bool (*gate_simple)(PolyUOp *),
    bool (*gate_user)(PolyUOp *, void *),
    void *user_data,
    bool enter_calls,
    PolyTopoResultStorage storage
) {
  if (n_out) *n_out = 0;
  if (!root || !n_out || (!ctx && storage != POLY_TOPO_RESULT_OWNED)) return NULL;
  if (!root->n_src && !gate_simple && !gate_user) {
    PolyUOp **leaf = toposort_result_alloc(ctx, 1, storage);
    if (!leaf) return NULL;
    leaf[0] = root;
    *n_out = 1;
    return leaf;
  }
  PolyUOpSet seen = {0};
  PolyUOp **result = NULL;
  if (topo_walk(
          ctx, root, gate_simple, gate_user, user_data, enter_calls, &seen, storage, &result, NULL
      ))
    *n_out = (int)seen.len;
  uop_set_clear(&seen);
  return result;
}

PolyUOpSet *poly_uop_visit(
    PolyCtx *ctx,
    PolyUOp *root,
    bool (*gate)(PolyUOp *),
    bool (*visit)(PolyCtx *, PolyUOp *)
) {
  if (!root) return NULL;
  PolyUOpSet *seen = poly_compiler_calloc(1, sizeof(*seen));
  if (!seen) return NULL;
  if (topo_walk(ctx, root, gate, NULL, NULL, true, seen, POLY_TOPO_RESULT_OWNED, NULL, visit))
    return seen;
  poly_uop_set_free(seen);
  return NULL;
}

/* A preorder walk can tail-follow the last source. Save only sibling
 * ranges still to visit, so a unary chain needs no stack growth. */
bool poly_uop_walk(PolyUOp *const *roots, int n, int (*enter)(PolyUOp *, void *), void *data) {
  if (!roots || n < 1 || !enter) return false;
  typedef struct {
    PolyUOp *const *next, *const *end;
  } Range;
  Range local[32], *stack = local;
  size_t depth = 1, cap = sizeof(local) / sizeof(*local);
  stack[0] = (Range){roots, roots + n};
  PolyUOpSet seen = {0};
  seen.slots = seen.small;
  seen.cap = sizeof(seen.small) / sizeof(*seen.small);
  bool ok = false;
  while (depth) {
    Range *range = &stack[depth - 1];
    PolyUOp *u = *range->next++;
    if (range->next == range->end) depth--;
    if (!u) goto done;
    PolyUOp **slot = uop_slot(&seen, u);
    if (*slot) continue;
    if (seen.len >= seen.cap / 4 * 3) {
      if (!uop_set_grow(&seen)) goto done;
      slot = uop_slot(&seen, u);
    }
    *slot = u;
    seen.len++;
    int first = enter(u, data);
    if (first < 0) goto done;
    if ((unsigned)first >= u->n_src) continue;
    if (depth == cap) {
      if (cap > SIZE_MAX / 2 / sizeof(*stack)) goto done;
      cap *= 2;
      Range *grown = poly_compiler_realloc(stack == local ? NULL : stack, cap * sizeof(*stack));
      if (!grown) goto done;
      if (stack == local) memcpy(grown, local, sizeof(local));
      stack = grown;
    }
    stack[depth++] = (Range){u->src + first, u->src + u->n_src};
  }
  ok = true;
done:
  if (stack != local) free(stack);
  uop_set_clear(&seen);
  return ok;
}

bool poly_uop_set_contains(const PolyUOpSet *set, const PolyUOp *node) {
  return node && *uop_slot(set, node);
}

void poly_uop_set_free(PolyUOpSet *set) {
  if (!set) return;
  uop_set_clear(set);
  free(set);
}

PolyUOp **poly_uop_toposort_ex(
    PolyCtx *ctx,
    PolyUOp *root,
    int *n_out,
    bool (*gate)(PolyUOp *),
    bool enter_calls
) {
  return toposort_worker(ctx, root, n_out, gate, NULL, NULL, enter_calls, POLY_TOPO_RESULT_ARENA);
}

PolyUOp **poly_uop_toposort_ex_user(
    PolyCtx *ctx,
    PolyUOp *root,
    int *n_out,
    bool (*gate)(PolyUOp *, void *),
    void *user_data,
    bool enter_calls
) {
  return toposort_worker(
      ctx, root, n_out, NULL, gate, user_data, enter_calls, POLY_TOPO_RESULT_ARENA
  );
}

PolyUOp **poly_uop_toposort(PolyCtx *ctx, PolyUOp *root, int *n_out) {
  return toposort_worker(ctx, root, n_out, NULL, NULL, NULL, true, POLY_TOPO_RESULT_ARENA);
}

PolyUOp **poly_uop_toposort_ex_alloc(
    PolyCtx *ctx,
    PolyUOp *root,
    int *n_out,
    bool (*gate)(PolyUOp *),
    bool enter_calls
) {
  return toposort_worker(ctx, root, n_out, gate, NULL, NULL, enter_calls, POLY_TOPO_RESULT_OWNED);
}

PolyUOp **poly_uop_toposort_ex_user_alloc(
    PolyCtx *ctx,
    PolyUOp *root,
    int *n_out,
    bool (*gate)(PolyUOp *, void *),
    void *user_data,
    bool enter_calls
) {
  return toposort_worker(
      ctx, root, n_out, NULL, gate, user_data, enter_calls, POLY_TOPO_RESULT_OWNED
  );
}

PolyUOp **poly_uop_toposort_alloc(PolyCtx *ctx, PolyUOp *root, int *n_out) {
  return toposort_worker(ctx, root, n_out, NULL, NULL, NULL, true, POLY_TOPO_RESULT_OWNED);
}

PolyUOp **poly_toposort_scratch(PolyCtx *ctx, PolyUOp *root, int *n_out) {
  return toposort_worker(ctx, root, n_out, NULL, NULL, NULL, true, POLY_TOPO_RESULT_SCRATCH);
}

PolyUOp **poly_toposort_ex_user_scratch(
    PolyCtx *ctx,
    PolyUOp *root,
    int *n_out,
    bool (*gate)(PolyUOp *, void *),
    void *user_data,
    bool enter_calls
) {
  return toposort_worker(
      ctx, root, n_out, NULL, gate, user_data, enter_calls, POLY_TOPO_RESULT_SCRATCH
  );
}

void poly_uop_toposort_free(PolyUOp **topo) {
  free(topo);
}

/* Current tinygrad uop/ops.py:range_start. */
int poly_range_start(PolyOps op) {
  switch (op) {
  case POLY_OP_STAGE:
    return 1;
  case POLY_OP_REDUCE:
    return 1;
  case POLY_OP_WMMA:
    return 3;
  case POLY_OP_END:
    return 1;
  case POLY_OP_CALL:
    return 1;
  case POLY_OP_FUNCTION:
    return 1;
  case POLY_OP_LINEAR:
    return 0;
  default:
    return -1;
  }
}

/* Range helpers *
 * Ports tinygrad's `no_range` (codegen/simplify.py:75) and the
 * `_ranges`/`ranges`/`ended_ranges` triple (uop/ops.py:351-378).
 *
 * `poly_uop_no_range(u)` = not any RANGE in u's backward slice (simple, exact).
 *
 * `poly_uop_ranges(u)` = the set of *active* RANGE UOps at u's position:
 *   ranges(u) = union(ranges(src) for src in u.src)
 *               minus ended_ranges(u)
 *               plus ({u} if u.op == RANGE else {})
 *
 * `ended_ranges(u)` follows tinygrad's semantics:
 *   - Ops in current tinygrad `range_start`: trailing sources past the
 *     recorded position are ended ranges.
 *   - AFTER: flatten(ended_ranges(src) for src in u.src[1:]) — recursive.
 *   - otherwise: empty.
 *
 * When an ended entry is not itself a RANGE (e.g. a bound expression like
 * ALU BUFFER variable, a symbolic bound, an AFTER value), tinygrad's `_ranges`
 * removes every range in that entry's `ranges` set from the result — not
 * just the entry itself. We mirror that exactly.
 *
 * Sets are represented as UOp-owned PolyUOp* arrays with linear-time
 * dedup. Typical range set sizes in realistic kernels are 0-8 elements, so
 * linear ops beat a hashmap. Computation is memoized per-UOp in a PolyMap
 * cache so a single pass-wide walk is O(N * avg_set_size). */

typedef struct PolyRangeSet {
  PolyUOpStorage *storage;
  PolyUOp **items;
  int n;
  int cap;
} PolyRangeSet;

int poly_uop_range_arg_cmp(PolyArg a, PolyArg b) {
  int64_t aid = poly_range_axis_id(a), bid = poly_range_axis_id(b);
  if (aid != bid) return aid < bid ? -1 : 1;
  int an = poly_range_n_extra(a), bn = poly_range_n_extra(b);
  int n = an < bn ? an : bn;
  const int64_t *ae = poly_range_extra(a), *be = poly_range_extra(b);
  for (int i = 0; i < n; i++) {
    if (ae[i] != be[i]) return ae[i] < be[i] ? -1 : 1;
  }
  if (an != bn) return an < bn ? -1 : 1;
  PolyAxisType at = poly_range_axis_type(a), bt = poly_range_axis_type(b);
  return at == bt ? 0 : at < bt ? -1 : 1;
}

/* These count/bool queries have no recoverable error channel. Match their
 * PolyMap's fatal allocation policy instead of returning a false empty set
 * that can silently remove reduction loops from the compiled graph. A private
 * query has an explicit failed flag: none of its provisional answers can escape. */
static void range_cache_failed(void) {
  if (poly_compiler_query_fail()) return;
  fprintf(stderr, "polygrad: range cache computation failed\n");
  abort();
}

static PolyRangeSet *range_set_new(PolyCtx *ctx, PolyUOp *owner, int cap) {
  PolyUOpStorage *storage = uop_storage_get(ctx, owner);
  if (!storage) return NULL;
  PolyRangeSet *s =
      uop_storage_alloc_live(ctx, storage, sizeof(PolyRangeSet), _Alignof(PolyRangeSet));
  if (!s) return NULL;
  if (cap < 4) cap = 4;
  s->items =
      uop_storage_alloc_live(ctx, storage, (size_t)cap * sizeof(PolyUOp *), _Alignof(PolyUOp *));
  if (!s->items) return NULL;
  s->storage = storage;
  s->n = 0;
  s->cap = cap;
  return s;
}

static bool range_set_grow(PolyCtx *ctx, PolyRangeSet *s, int need) {
  if (need <= s->cap) return true;
  int new_cap = s->cap;
  while (new_cap < need)
    new_cap = new_cap > INT_MAX / 2 ? INT_MAX : new_cap * 2;
  if ((size_t)new_cap > SIZE_MAX / sizeof(PolyUOp *)) {
    range_cache_failed();
    return false;
  }
  PolyUOp **new_items = uop_storage_alloc_live(
      ctx, s->storage, (size_t)new_cap * sizeof(PolyUOp *), _Alignof(PolyUOp *)
  );
  if (!new_items) {
    range_cache_failed();
    return false;
  }
  memcpy(new_items, s->items, (size_t)s->n * sizeof(PolyUOp *));
  s->items = new_items;
  s->cap = new_cap;
  return true;
}

static bool range_set_contains(const PolyRangeSet *s, PolyUOp *r) {
  for (int i = 0; i < s->n; i++)
    if (s->items[i] == r) return true;
  return false;
}

static void range_set_add(PolyCtx *ctx, PolyRangeSet *s, PolyUOp *r) {
  if (range_set_contains(s, r)) return;
  if (s->n == INT_MAX) {
    range_cache_failed();
    return;
  }
  if (!range_set_grow(ctx, s, s->n + 1)) return;
  s->items[s->n++] = r;
}

static void range_set_remove(PolyRangeSet *s, PolyUOp *r) {
  for (int i = 0; i < s->n; i++) {
    if (s->items[i] == r) {
      /* UOp._ranges removes dictionary keys without reordering survivors. */
      memmove(s->items + i, s->items + i + 1, (size_t)(s->n - i - 1) * sizeof(*s->items));
      s->n--;
      return;
    }
  }
}

static void range_set_union(PolyCtx *ctx, PolyRangeSet *dst, const PolyRangeSet *src) {
  for (int i = 0; i < src->n; i++)
    range_set_add(ctx, dst, src->items[i]);
}

static void range_set_subtract(PolyRangeSet *dst, const PolyRangeSet *src) {
  for (int i = 0; i < src->n; i++)
    range_set_remove(dst, src->items[i]);
}

static const PolyRangeSet *ranges_memo_get(PolyMap *memo, PolyUOp *u) {
  if (!u) return NULL;
  if (u->ranges_cache) return (const PolyRangeSet *)u->ranges_cache;
  return memo ? (const PolyRangeSet *)poly_map_get(memo, poly_ptr_hash(u), u, poly_ptr_eq) : NULL;
}

static const PolyRangeSet *ended_memo_get(PolyMap *memo, PolyUOp *u) {
  if (!u) return NULL;
  if (u->ended_ranges_cache) return (const PolyRangeSet *)u->ended_ranges_cache;
  return memo ? (const PolyRangeSet *)poly_map_get(memo, poly_ptr_hash(u), u, poly_ptr_eq) : NULL;
}

static void ranges_memo_set(PolyMap *memo, PolyUOp *u, PolyRangeSet *ranges) {
  if (!u || !ranges) return;
  u->ranges_cache = ranges;
  if (memo) poly_map_set(memo, poly_ptr_hash(u), u, ranges, poly_ptr_eq);
}

static void ended_memo_set(PolyMap *memo, PolyUOp *u, PolyRangeSet *ranges) {
  if (!u || !ranges) return;
  u->ended_ranges_cache = ranges;
  if (memo) poly_map_set(memo, poly_ptr_hash(u), u, ranges, poly_ptr_eq);
}

/* ended_ranges per tinygrad ops.py:351-358. Writes into `out` (caller-owned).
 * For entries that are themselves RANGE nodes we just add them; for non-RANGE
 * entries we union in their full ranges set so the caller's subtract does the
 * right thing regardless of entry shape.
 *
 * This helper assumes `ranges_memo` and `ended_memo` already contain every
 * source node, which is true because compute_ranges() processes topological
 * order. */
static bool compute_ended_ranges_node(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyRangeSet *out,
    PolyMap *ranges_memo,
    PolyMap *ended_memo
) {
  int rs = poly_range_start(u->op);
  if (rs >= 0) {
    if (rs > u->n_src) rs = u->n_src;
    for (int i = rs; i < u->n_src; i++) {
      PolyUOp *er = u->src[i];
      if (er->op == POLY_OP_RANGE) {
        range_set_add(ctx, out, er);
      } else {
        const PolyRangeSet *er_r = ranges_memo_get(ranges_memo, er);
        if (!er_r) return false;
        range_set_union(ctx, out, er_r);
      }
    }
    return true;
  }
  if (u->op == POLY_OP_AFTER) {
    /* flatten(ended_ranges(x) for x in src[1:]) */
    for (int i = 1; i < u->n_src; i++) {
      const PolyRangeSet *src_ended = ended_memo_get(ended_memo, u->src[i]);
      if (!src_ended) return false;
      range_set_union(ctx, out, src_ended);
    }
    return true;
  }
  /* No ended ranges for other ops. */
  return true;
}

typedef struct {
  PolyMap *ranges;
  PolyMap *ended;
} RangeComputeGateCtx;

static bool range_compute_gate(PolyUOp *u, void *user_data) {
  RangeComputeGateCtx *g = (RangeComputeGateCtx *)user_data;
  if (!g || !u) return false;
  return !ranges_memo_get(g->ranges, u) || !ended_memo_get(g->ended, u);
}

static PolyRangeSet *compute_ranges_with_ended(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyMap *ranges_memo,
    PolyMap *ended_memo
) {
  PolyRangeSet *cached = (PolyRangeSet *)ranges_memo_get(ranges_memo, u);
  if (cached) return cached;

  bool own_ended = false;
  if (!ended_memo) {
    ended_memo = poly_map_new(64);
    if (!ended_memo) return NULL;
    own_ended = true;
  }

  int n_topo = 0;
  RangeComputeGateCtx gate = {ranges_memo, ended_memo};
  PolyScratchMark scratch = poly_ctx_scratch_mark(ctx);
  PolyUOp **topo = poly_toposort_ex_user_scratch(ctx, u, &n_topo, range_compute_gate, &gate, true);
  if (!topo) {
    poly_ctx_scratch_rewind(ctx, scratch);
    if (own_ended) poly_map_destroy(ended_memo);
    return NULL;
  }

  bool ok = true;
  for (int ti = 0; ok && ti < n_topo; ti++) {
    PolyUOp *cur = topo[ti];

    PolyRangeSet *ended = (PolyRangeSet *)ended_memo_get(ended_memo, cur);
    if (!ended) {
      ended = range_set_new(ctx, cur, 4);
      if (!ended) {
        ok = false;
        break;
      }
      ok = compute_ended_ranges_node(ctx, cur, ended, ranges_memo, ended_memo);
      if (!ok) break;
      ended_memo_set(ended_memo, cur, ended);
    }

    if (ranges_memo_get(ranges_memo, cur)) continue;

    PolyRangeSet *ret = range_set_new(ctx, cur, 4);
    if (!ret) {
      ok = false;
      break;
    }
    /* UOp.ranges prepends self to _ranges for RANGE nodes. */
    if (cur->op == POLY_OP_RANGE) range_set_add(ctx, ret, cur);
    for (int i = 0; i < cur->n_src; i++) {
      const PolyRangeSet *src_ranges = ranges_memo_get(ranges_memo, cur->src[i]);
      if (!src_ranges) {
        ok = false;
        break;
      }
      range_set_union(ctx, ret, src_ranges);
    }
    if (!ok) break;

    range_set_subtract(ret, ended);
    ranges_memo_set(ranges_memo, cur, ret);
  }

  cached = ok ? (PolyRangeSet *)ranges_memo_get(ranges_memo, u) : NULL;
  poly_ctx_scratch_rewind(ctx, scratch);
  if (own_ended) poly_map_destroy(ended_memo);
  return cached;
}

/* PolyUOpCache: per-pass query maps for minmax + ranges *
 * Owns PolyMaps keyed by PolyUOp*. The struct is opaque in the public
 * header; callers get it via poly_uop_cache_new and pass it to any `_ex`
 * query. Range-set values share the weak UOp record lifetime. Minmax
 * values live inline on the UOp. Destroying the cache only tears down the map
 * wrappers. */

struct PolyUOpCache {
  PolyMap *ranges; /* PolyUOp* -> PolyRangeSet* */
  PolyMap *ended; /* PolyUOp* -> PolyRangeSet* for ended_ranges */
};

PolyUOpCache *poly_uop_cache_new(void) {
  PolyUOpCache *c = poly_compiler_malloc(sizeof(PolyUOpCache));
  if (!c) return NULL;
  c->ranges = poly_map_new(64);
  c->ended = poly_map_new(64);
  if (!c->ranges || !c->ended) {
    if (c->ranges) poly_map_destroy(c->ranges);
    if (c->ended) poly_map_destroy(c->ended);
    free(c);
    return NULL;
  }
  return c;
}

void poly_uop_cache_destroy(PolyUOpCache *c) {
  if (!c) return;
  if (c->ranges) poly_map_destroy(c->ranges);
  if (c->ended) poly_map_destroy(c->ended);
  free(c);
}

/* C-only extraction of a single BUFFER/PARAM identity for residency keys.
 * Unlike has_buffer_identity, this must not erase an MSELECT lane. */
const PolyUOp *poly_uop_get_buffer_identity(const PolyUOp *u) {
  while (u) {
    if (u->op == POLY_OP_RESHAPE || u->op == POLY_OP_UNSHARD) {
      if (u->n_src < 1) return NULL;
      u = u->src[0];
      continue;
    }
    if (poly_opset_has(POLY_GROUP_DEFINES, u->op)) return u;
    return NULL;
  }
  return NULL;
}

/* Current Tinygrad uop/ops.py:UOp.base. */
PolyUOp *poly_uop_base(PolyUOp *u) {
  while (u && u->n_src > 0 &&
         (poly_opset_has(POLY_GROUP_MOVEMENT, u->op) || u->op == POLY_OP_DETACH))
    u = u->src[0];
  return u;
}

/* Upstream storage_base strips views and pending writes, not computations. */
PolyUOp *poly_uop_storage_base(PolyUOp *u) {
  while (u && u->n_src &&
         (poly_opset_has(POLY_GROUP_MOVEMENT, u->op) || u->op == POLY_OP_DETACH ||
          u->op == POLY_OP_BITCAST || u->op == POLY_OP_AFTER || u->op == POLY_OP_UNSHARD))
    u = u->src[0];
  return u;
}

/* Current Tinygrad uop/ops.py:UOp.unsharded_base. */
PolyUOp *poly_uop_unsharded_base(PolyUOp *u) {
  if (u && u->n_src > 0 &&
      (poly_opset_has(POLY_GROUP_MOVEMENT, u->op) || u->op == POLY_OP_DETACH ||
       u->op == POLY_OP_UNSHARD))
    return poly_uop_base(u->src[0]);
  return u;
}

/* Current Tinygrad uop/ops.py:UOp.op_in_backward_slice_with_self. */
bool poly_uop_op_in_backward_slice_with_self(PolyCtx *ctx, PolyUOp *u, PolyOps op) {
  if (!ctx || !u) return false;
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, u, &n);
  bool found = false;
  for (int i = 0; i < n && !found; i++)
    found = topo[i]->op == op;
  poly_uop_toposort_free(topo);
  return found;
}

/* Current Tinygrad uop/ops.py:UOp.buf_uop. */
PolyUOp *poly_uop_buf_uop(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u) return NULL;
  if (poly_opset_has(POLY_GROUP_DEFINES, u->op)) return u;
  if (u->op == POLY_OP_MSELECT) {
    PolyUOp *src = u->n_src == 1 ? poly_uop_buf_uop(ctx, u->src[0]) : NULL;
    return src ? poly_uop1(ctx, POLY_OP_MSELECT, u->dtype, src, u->arg) : NULL;
  }
  if (u->op == POLY_OP_MSTACK) {
    PolyUOp **src = u->n_src > 0 ? poly_compiler_malloc((size_t)u->n_src * sizeof(*src)) : NULL;
    if (u->n_src > 0 && !src) return NULL;
    bool ok = true;
    for (int i = 0; i < u->n_src; i++) {
      src[i] = poly_uop_buf_uop(ctx, u->src[i]);
      if (!src[i]) ok = false;
    }
    PolyUOp *ret =
        ok ? poly_uop(ctx, POLY_OP_MSTACK, u->dtype, src, u->n_src, poly_arg_none()) : NULL;
    free(src);
    return ret;
  }

  PolyUOp *base = poly_uop_base(u);
  if (base && base->op == POLY_OP_AFTER && base->n_src > 0) {
    PolyUOp *target = poly_uop_buf_uop(ctx, base->src[0]);
    return poly_uop_base(target);
  }
  PolyUOp *s = u;
  while (s && s->n_src > 0 && !poly_opset_has(POLY_GROUP_DEFINES, s->op) &&
         s->op != POLY_OP_STAGE && s->op != POLY_OP_MSTACK)
    s = s->src[0];
  return s;
}

/* Current Tinygrad UOp.has_buffer_identity; aggregate selection uses the
 * existing MSELECT/UNSHARD wrappers rather than a synthetic storage-view op. */
bool poly_uop_has_buffer_identity(const PolyUOp *u) {
  while (u && u->n_src > 0 &&
         (u->op == POLY_OP_RESHAPE || u->op == POLY_OP_UNSHARD || u->op == POLY_OP_MSELECT))
    u = u->src[0];
  return u && poly_opset_has(POLY_GROUP_DEFINES, u->op) &&
         !(u->arg.kind == POLY_ARG_PARAM && u->arg.param && u->arg.param->addrspace == POLY_ADDR_ALU
         );
}

bool poly_uop_reachable(PolyCtx *ctx, PolyUOp *root, PolyUOp *target) {
  if (!ctx || !root || !target) return false;
  if (root == target) return true;
  PolyUOpSet seen = {0};
  bool found =
      topo_walk(ctx, root, NULL, NULL, NULL, true, &seen, POLY_TOPO_RESULT_OWNED, NULL, NULL) &&
      poly_uop_set_contains(&seen, target);
  uop_set_clear(&seen);
  return found;
}

bool poly_uop_no_range(PolyCtx *ctx, PolyUOp *u) {
  return poly_uop_no_range_ex(ctx, u, NULL);
}

bool poly_uop_no_range_ex(PolyCtx *ctx, PolyUOp *u, PolyUOpCache *cache) {
  (void)cache; /* no_range is a single backward-slice walk; caching wouldn't
                * help because we short-circuit on the first RANGE hit. */
  if (!u) return true;
  if (u->op == POLY_OP_RANGE) return false;
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, u, &n);
  if (!topo) return false;
  bool no_range = true;
  for (int i = 0; i < n; i++) {
    if (topo[i]->op == POLY_OP_RANGE) {
      no_range = false;
      break;
    }
  }
  poly_uop_toposort_free(topo);
  return no_range;
}

bool poly_uop_in_ranges(PolyCtx *ctx, PolyUOp *u, PolyUOp *r) {
  return poly_uop_in_ranges_ex(ctx, u, r, NULL);
}

bool poly_uop_in_ranges_ex(PolyCtx *ctx, PolyUOp *u, PolyUOp *r, PolyUOpCache *cache) {
  if (!ctx || !u || !r || r->op != POLY_OP_RANGE) return false;
  if (!cache && u->ranges_cache)
    return range_set_contains((const PolyRangeSet *)u->ranges_cache, r);
  PolyMap *memo = cache ? cache->ranges : poly_map_new(64);
  PolyMap *ended = cache ? cache->ended : poly_map_new(64);
  if (!memo) {
    if (!cache) poly_map_destroy(ended);
    return false;
  }
  if (!ended) {
    if (!cache) poly_map_destroy(memo);
    return false;
  }
  const PolyRangeSet *s = compute_ranges_with_ended(ctx, u, memo, ended);
  if (!s) range_cache_failed();
  bool found = s && range_set_contains(s, r);
  if (!cache) {
    poly_map_destroy(memo);
    poly_map_destroy(ended);
  }
  return found;
}

int poly_uop_ranges(PolyCtx *ctx, PolyUOp *u, PolyUOp **out, int max_out) {
  return poly_uop_ranges_ex(ctx, u, out, max_out, NULL);
}

static const PolyRangeSet *uop_ranges_set(PolyCtx *ctx, PolyUOp *u, PolyUOpCache *cache) {
  if (!ctx || !u) return NULL;
  if (u->ranges_cache) return u->ranges_cache;
  PolyMap *memo = cache ? cache->ranges : poly_map_new(64);
  PolyMap *ended = cache ? cache->ended : poly_map_new(64);
  const PolyRangeSet *s = memo && ended ? compute_ranges_with_ended(ctx, u, memo, ended) : NULL;
  if (!s) range_cache_failed();
  if (!cache) {
    poly_map_destroy(memo);
    poly_map_destroy(ended);
  }
  return s;
}

PolyUOp *const *poly_uop_ranges_view(PolyCtx *ctx, PolyUOp *u, int *n_out) {
  if (!n_out) return NULL;
  const PolyRangeSet *s = uop_ranges_set(ctx, u, NULL);
  *n_out = s ? s->n : -1;
  return s ? s->items : NULL;
}

int poly_uop_ranges_ex(PolyCtx *ctx, PolyUOp *u, PolyUOp **out, int max_out, PolyUOpCache *cache) {
  if (!out || max_out < 0) return -1;
  const PolyRangeSet *s = uop_ranges_set(ctx, u, cache);
  if (!s || s->n > max_out) return -1;
  memcpy(out, s->items, (size_t)s->n * sizeof(PolyUOp *));
  return s->n;
}

/* Pretty-print */

/* DType.__repr__ uses the public dtypes attribute name, which intentionally
 * differs from several renderer/C names (tinygrad/dtype.py:44-67). */
static char *param_bound_string(PolyArg arg) {
  if (arg.kind != POLY_ARG_FLOAT && arg.kind != POLY_ARG_BOOL)
    return poly_arg_integer_to_decimal(arg);
  char text[32];
  if (arg.kind == POLY_ARG_BOOL)
    snprintf(text, sizeof(text), "%s", arg.b ? "True" : "False");
  else
    snprintf(text, sizeof(text), "%.17g", arg.f);
  size_t size = strlen(text) + 1;
  char *copy = poly_compiler_malloc(size);
  if (copy) memcpy(copy, text, size);
  return copy;
}

/* UOp.argstr/pretty_print may contain arbitrarily large scalar payloads.
 * Count the full length even after the destination is exhausted, without
 * forming a pointer outside it. The second pass allocates that exact length. */
static int uop_snprintf(char *buf, size_t pos, size_t cap, const char *format, ...) {
  va_list args;
  va_start(args, format);
  int written = vsnprintf(pos < cap ? buf + pos : NULL, pos < cap ? cap - pos : 0, format, args);
  va_end(args);
  if (written < 0 || (size_t)written >= SIZE_MAX - pos) return -1;
  return written;
}

static bool uop_print_one(PolyUOp *u, char *buf, size_t *pos, size_t cap) {
  int written = uop_snprintf(buf, *pos, cap, "UOp(%s", poly_op_name(u->op));
  if (written < 0) return false;
  *pos += (size_t)written;

  /* dtype */
  if (!poly_dtype_eq(u->dtype, POLY_VOID)) {
    written = uop_snprintf(buf, *pos, cap, ", %s", poly_dtype_name(u->dtype));
    if (written < 0) return false;
    *pos += (size_t)written;
  }

  /* arg */
  switch (u->arg.kind) {
  case POLY_ARG_NONE:
    break;
  case POLY_ARG_INT:
    written = uop_snprintf(buf, *pos, cap, ", %lld", (long long)u->arg.i);
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_ALLREDUCE:
    written = uop_snprintf(buf, *pos, cap, ", (%s,", poly_op_name(u->arg.allreduce.op));
    if (written < 0) return false;
    *pos += (size_t)written;
    if (u->arg.allreduce.device_is_tuple) {
      written = uop_snprintf(buf, *pos, cap, "(");
      if (written < 0) return false;
      *pos += (size_t)written;
      for (int i = 0; i < u->arg.allreduce.n_devices; i++) {
        written = uop_snprintf(buf, *pos, cap, "%s'%s'", i ? "," : "", u->arg.allreduce.devices[i]);
        if (written < 0) return false;
        *pos += (size_t)written;
      }
      written = uop_snprintf(buf, *pos, cap, "))");
    } else {
      written = uop_snprintf(buf, *pos, cap, "'%s')", u->arg.allreduce.device);
    }
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_BIGINT: {
    char *decimal = poly_arg_integer_to_decimal(u->arg);
    written = uop_snprintf(buf, *pos, cap, ", %s", decimal ? decimal : "0");
    free(decimal);
    if (written < 0) return false;
    *pos += (size_t)written;
  } break;
  case POLY_ARG_REDUCE:
    written = uop_snprintf(
        buf, *pos, cap, ", (%s,%d)", poly_op_name(u->arg.reduce.op), u->arg.reduce.num_axes
    );
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_FLOAT:
    /* Pinned UOp.argstr uses Python's round-trippable float repr
     * (uop/ops.py:166-171). Seventeen significant decimal digits preserve a
     * C double exactly for graph diagnostics and parity tooling. */
    written = uop_snprintf(buf, *pos, cap, ", %.17g", u->arg.f);
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_BOOL:
    written = uop_snprintf(buf, *pos, cap, ", %s", u->arg.b ? "True" : "False");
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_STRING:
    written = uop_snprintf(buf, *pos, cap, ", \"%s\"", u->arg.str ? u->arg.str : "");
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_STRING_TUPLE:
    written = uop_snprintf(buf, *pos, cap, ", (");
    if (written < 0) return false;
    *pos += (size_t)written;
    for (int i = 0; i < u->arg.string_tuple.n; i++) {
      written = uop_snprintf(buf, *pos, cap, "%s\"%s\"", i ? "," : "", u->arg.string_tuple.vals[i]);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    written = uop_snprintf(buf, *pos, cap, ")");
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_OPS:
    written = uop_snprintf(buf, *pos, cap, ", %s", poly_op_name(u->arg.ops));
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_INVALID:
    written = uop_snprintf(buf, *pos, cap, ", Invalid");
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_INT_TUPLE:
    written = uop_snprintf(buf, *pos, cap, ", (");
    if (written < 0) return false;
    *pos += (size_t)written;
    for (int i = 0; i < u->arg.int_tuple.n; i++) {
      if (u->op == POLY_OP_FLIP)
        written = uop_snprintf(
            buf, *pos, cap, "%s%s", i ? "," : "", u->arg.int_tuple.vals[i] ? "True" : "False"
        );
      else
        written = uop_snprintf(
            buf, *pos, cap, "%s%lld", i ? "," : "", (long long)u->arg.int_tuple.vals[i]
        );
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    written = uop_snprintf(buf, *pos, cap, ")");
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_RANGE:
    written = uop_snprintf(
        buf, *pos, cap, ", (%lld,%d", (long long)u->arg.range.axis_id, (int)u->arg.range.axis_type
    );
    if (written < 0) return false;
    *pos += (size_t)written;
    for (int i = 0; i < u->arg.range.n_extra; i++) {
      written = uop_snprintf(buf, *pos, cap, ",%lld", (long long)u->arg.range.extra[i]);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    written = uop_snprintf(buf, *pos, cap, ")");
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_BUFFERIZE_OPTS:
    written = uop_snprintf(buf, *pos, cap, ", StageOpts(device=");
    if (written < 0) return false;
    *pos += (size_t)written;
    if (u->arg.bufferize_opts.device_is_int) {
      written = uop_snprintf(buf, *pos, cap, "%lld", (long long)u->arg.bufferize_opts.device_int);
    } else if (u->arg.bufferize_opts.device_is_tuple) {
      written = uop_snprintf(buf, *pos, cap, "(");
      if (written < 0) return false;
      *pos += (size_t)written;
      for (int i = 0; i < u->arg.bufferize_opts.n_devices; i++) {
        written =
            uop_snprintf(buf, *pos, cap, "%s'%s'", i ? "," : "", u->arg.bufferize_opts.devices[i]);
        if (written < 0) return false;
        *pos += (size_t)written;
      }
      written = uop_snprintf(buf, *pos, cap, u->arg.bufferize_opts.n_devices == 1 ? ",)" : ")");
    } else {
      written = uop_snprintf(
          buf, *pos, cap, u->arg.bufferize_opts.device ? "'%s'" : "%s",
          u->arg.bufferize_opts.device ? u->arg.bufferize_opts.device : "None"
      );
    }
    if (written < 0) return false;
    *pos += (size_t)written;
    written = uop_snprintf(
        buf, *pos, cap, ", addrspace=AddrSpace.%s, removable=%s)",
        u->arg.bufferize_opts.addrspace == POLY_ADDR_REG     ? "REG"
        : u->arg.bufferize_opts.addrspace == POLY_ADDR_ALU   ? "ALU"
        : u->arg.bufferize_opts.addrspace == POLY_ADDR_LOCAL ? "LOCAL"
                                                             : "GLOBAL",
        u->arg.bufferize_opts.removable ? "True" : "False"
    );
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_TENSOR_CORE:
    written = uop_snprintf(
        buf, *pos, cap, ", WMMA((%d,%d,%d),%s,%s,threads=%d,axes=%s)", u->arg.tensor_core.dims[0],
        u->arg.tensor_core.dims[1], u->arg.tensor_core.dims[2],
        poly_dtype_name(u->arg.tensor_core.dtype_in),
        u->arg.tensor_core.device ? u->arg.tensor_core.device : "?", u->arg.tensor_core.threads,
        u->arg.tensor_core.has_upcast_axes ? "set" : "None"
    );
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_PARAM:
    if (!u->arg.param) {
      written = uop_snprintf(buf, *pos, cap, ", ParamArg(-1)");
      if (written < 0) return false;
      *pos += (size_t)written;
      break;
    }
    written = uop_snprintf(
        buf, *pos, cap, ", ParamArg(%lld, dtypes.%s", (long long)u->arg.param->slot,
        poly_dtype_repr_name(u->arg.param->dtype)
    );
    if (written < 0) return false;
    *pos += (size_t)written;
    if (u->arg.param->has_minmax) {
      char *lo = param_bound_string(u->arg.param->min_val);
      char *hi = param_bound_string(u->arg.param->max_val);
      written = uop_snprintf(buf, *pos, cap, ", vmin_vmax=(%s, %s)", lo ? lo : "?", hi ? hi : "?");
      free(lo);
      free(hi);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    if (u->arg.param->has_multiple_of) {
      written =
          uop_snprintf(buf, *pos, cap, ", multiple_of=%lld", (long long)u->arg.param->multiple_of);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    if (u->arg.param->name) {
      written = uop_snprintf(buf, *pos, cap, ", name='%s'", u->arg.param->name);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    if (u->arg.param->addrspace != POLY_ADDR_GLOBAL) {
      const char *addrspace = u->arg.param->addrspace == POLY_ADDR_LOCAL ? "AddrSpace.LOCAL"
                              : u->arg.param->addrspace == POLY_ADDR_REG ? "AddrSpace.REG"
                              : u->arg.param->addrspace == POLY_ADDR_ALU ? "AddrSpace.ALU"
                                                                         : "AddrSpace.UNKNOWN";
      written = uop_snprintf(buf, *pos, cap, ", addrspace=%s", addrspace);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    if (u->arg.param->has_axis) {
      written = uop_snprintf(buf, *pos, cap, ", axis=%d", u->arg.param->axis);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    if (u->arg.param->device_is_tuple) {
      written = uop_snprintf(buf, *pos, cap, ", device=(");
      if (written < 0) return false;
      *pos += (size_t)written;
      for (int i = 0; i < u->arg.param->n_devices; i++) {
        written = uop_snprintf(
            buf, *pos, cap, "%s'%s'%s", i ? ", " : "", u->arg.param->devices[i],
            u->arg.param->n_devices == 1 ? "," : ""
        );
        if (written < 0) return false;
        *pos += (size_t)written;
      }
      written = uop_snprintf(buf, *pos, cap, ")");
      if (written < 0) return false;
      *pos += (size_t)written;
    } else if (u->arg.param->device) {
      written = uop_snprintf(buf, *pos, cap, ", device='%s'", u->arg.param->device);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    if (u->arg.param->volatile_) {
      written = uop_snprintf(buf, *pos, cap, ", volatile=True");
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    const PolyVarBinding *binding = poly_param_binding(u->arg.param);
    if (binding) {
      written = uop_snprintf(buf, *pos, cap, ", val=%lld", (long long)binding->value);
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    if (u->arg.param->bind_on_realize) {
      written = uop_snprintf(buf, *pos, cap, ", bind_on_realize=True");
      if (written < 0) return false;
      *pos += (size_t)written;
    }
    written = uop_snprintf(buf, *pos, cap, ")");
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_CALL_INFO:
    if (!u->arg.call_info) {
      written = uop_snprintf(buf, *pos, cap, ", CallInfo(None,None,False,False)");
    } else {
      const PolyCallInfo *info = u->arg.call_info;
      written = uop_snprintf(
          buf, *pos, cap, ", CallInfo(%s,%s%s%s,%s,%s)", info->has_grad_fxn ? "<callback>" : "None",
          info->name ? "'" : "", info->name ? info->name : "None", info->name ? "'" : "",
          info->precompile ? "True" : "False", info->precompile_backward ? "True" : "False"
      );
    }
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_KERNEL_INFO:
    written = uop_snprintf(
        buf, *pos, cap, ", KernelInfo(name='%s', beam=%d)",
        u->arg.kernel_info && u->arg.kernel_info->name ? u->arg.kernel_info->name : "test",
        u->arg.kernel_info ? u->arg.kernel_info->beam : 0
    );
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  case POLY_ARG_DTYPE:
    written = uop_snprintf(buf, *pos, cap, ", dtypes.%s", poly_dtype_repr_name(u->arg.dtype));
    if (written < 0) return false;
    *pos += (size_t)written;
    break;
  default:
    break;
  }

  /* n_src */
  if (u->n_src > 0) {
    written = uop_snprintf(buf, *pos, cap, ", src=%d", u->n_src);
    if (written < 0) return false;
    *pos += (size_t)written;
  }

  written = uop_snprintf(buf, *pos, cap, ")");
  if (written < 0) return false;
  *pos += (size_t)written;
  return true;
}

char *poly_uop_str(PolyUOp *u) {
  size_t length = 0;
  if (!u || !uop_print_one(u, NULL, &length, 0)) return NULL;
  char *buf = poly_compiler_malloc(length + 1);
  if (!buf) return NULL;
  size_t pos = 0;
  if (!uop_print_one(u, buf, &pos, length + 1) || pos != length) {
    free(buf);
    return NULL;
  }
  buf[pos] = '\0';
  return buf;
}

char *poly_uop_graph_str(PolyUOp *root) {
  int count = 0;
  PolyUOp **nodes = poly_uop_toposort_alloc(NULL, root, &count);
  if (!nodes) return NULL;
  char *text = NULL;
  size_t capacity = 0;
  /* The owned toposort needs no arena. Print shared subgraphs once, with
   * addresses connecting sources to their definitions in this diagnostic. */
  for (int pass = 0; pass < 2; pass++) {
    size_t pos = 0;
    for (int i = 0; i < count; i++) {
      int written = uop_snprintf(text, pos, capacity, "%p: ", (void *)nodes[i]);
      if (written < 0) goto fail;
      pos += (size_t)written;
      if (!uop_print_one(nodes[i], text, &pos, capacity)) goto fail;
      for (int j = 0; j < nodes[i]->n_src; j++) {
        written =
            uop_snprintf(text, pos, capacity, "%s%p", j ? ", " : " <- ", (void *)nodes[i]->src[j]);
        if (written < 0) goto fail;
        pos += (size_t)written;
      }
      written = uop_snprintf(text, pos, capacity, "\n");
      if (written < 0 || pos > SIZE_MAX - (size_t)written - 1) goto fail;
      pos += (size_t)written;
    }
    if (pass == 0) {
      capacity = pos + 1;
      text = poly_compiler_malloc(capacity);
      if (!text) goto fail;
    } else
      text[pos] = '\0';
  }
  free(nodes);
  return text;
fail:
  free(nodes);
  free(text);
  return NULL;
}

/* Recursive indented tree dump to a FILE*. Used by debug paths in
 * reduce_simplify.c, codegen.c, and any future pass that needs to inspect
 * IR shape. Caps recursion at max_depth to keep output bounded on cyclic
 * or very deep graphs (though hash-consed UOps cannot actually cycle). */
void poly_uop_dump_tree(FILE *fp, PolyUOp *u, int depth, int max_depth) {
  if (!u || !fp) return;
  for (int i = 0; i < depth; i++)
    fputc(' ', fp);
  fprintf(
      fp, "%s dt=%s n_src=%d", poly_op_name(u->op), u->dtype.name ? u->dtype.name : "?",
      (int)u->n_src
  );
  switch (u->arg.kind) {
  case POLY_ARG_INT:
    fprintf(fp, " i=%lld", (long long)u->arg.i);
    break;
  case POLY_ARG_BIGINT: {
    char *decimal = poly_arg_integer_to_decimal(u->arg);
    fprintf(fp, " i=%s", decimal ? decimal : "0");
    free(decimal);
  } break;
  case POLY_ARG_FLOAT:
    fprintf(fp, " f=%g", u->arg.f);
    break;
  case POLY_ARG_BOOL:
    fprintf(fp, " b=%d", (int)u->arg.b);
    break;
  case POLY_ARG_OPS:
    fprintf(fp, " op=%s", poly_op_name(u->arg.ops));
    break;
  case POLY_ARG_REDUCE:
    fprintf(fp, " reduce=(%s,%d)", poly_op_name(u->arg.reduce.op), u->arg.reduce.num_axes);
    break;
  case POLY_ARG_ALLREDUCE:
    fprintf(fp, " allreduce=(%s,", poly_op_name(u->arg.allreduce.op));
    if (u->arg.allreduce.device_is_tuple) {
      fprintf(fp, "(");
      for (int i = 0; i < u->arg.allreduce.n_devices; i++)
        fprintf(fp, "%s\"%s\"", i ? "," : "", u->arg.allreduce.devices[i]);
      fprintf(fp, "))");
    } else {
      fprintf(fp, "%s)", u->arg.allreduce.device);
    }
    break;
  case POLY_ARG_STRING_TUPLE:
    fprintf(fp, " strings=(");
    for (int i = 0; i < u->arg.string_tuple.n; i++)
      fprintf(fp, "%s\"%s\"", i ? "," : "", u->arg.string_tuple.vals[i]);
    fprintf(fp, ")");
    break;
  case POLY_ARG_RANGE:
    fprintf(fp, " axis=%lld", (long long)u->arg.range.axis_id);
    break;
  case POLY_ARG_BUFFERIZE_OPTS:
    fprintf(fp, " bufferize_opts=(device=");
    if (u->arg.bufferize_opts.device_is_int) {
      fprintf(fp, "%lld", (long long)u->arg.bufferize_opts.device_int);
    } else if (u->arg.bufferize_opts.device_is_tuple) {
      fprintf(fp, "(");
      for (int i = 0; i < u->arg.bufferize_opts.n_devices; i++)
        fprintf(fp, "%s\"%s\"", i ? "," : "", u->arg.bufferize_opts.devices[i]);
      fprintf(fp, ")");
    } else {
      fprintf(fp, "%s", u->arg.bufferize_opts.device ? u->arg.bufferize_opts.device : "None");
    }
    fprintf(
        fp, ",addrspace=%d,removable=%d)", (int)u->arg.bufferize_opts.addrspace,
        (int)u->arg.bufferize_opts.removable
    );
    break;
  case POLY_ARG_TENSOR_CORE:
    fprintf(
        fp, " wmma=((%d,%d,%d),%s,%s,threads=%d,axes=%s)", u->arg.tensor_core.dims[0],
        u->arg.tensor_core.dims[1], u->arg.tensor_core.dims[2],
        poly_dtype_name(u->arg.tensor_core.dtype_in),
        u->arg.tensor_core.device ? u->arg.tensor_core.device : "?", u->arg.tensor_core.threads,
        u->arg.tensor_core.has_upcast_axes ? "set" : "None"
    );
    break;
  case POLY_ARG_PARAM:
    fprintf(
        fp, " param=(slot=%lld,device=%s,addrspace=%d%s%s)",
        u->arg.param ? (long long)u->arg.param->slot : -1LL,
        u->arg.param && u->arg.param->device ? u->arg.param->device : "None",
        u->arg.param ? (int)u->arg.param->addrspace : 0,
        u->arg.param && u->arg.param->has_axis ? ",axis" : "",
        u->arg.param && u->arg.param->name ? ",name" : ""
    );
    break;
  case POLY_ARG_CALL_INFO:
    fprintf(
        fp, " call_info=(name=%s,precompile=%d,precompile_backward=%d%s%s)",
        u->arg.call_info && u->arg.call_info->name ? u->arg.call_info->name : "None",
        u->arg.call_info ? (int)u->arg.call_info->precompile : 0,
        u->arg.call_info ? (int)u->arg.call_info->precompile_backward : 0,
        u->arg.call_info && u->arg.call_info->has_grad_fxn ? ",grad_fxn" : "",
        u->arg.call_info && u->arg.call_info->has_aux ? ",aux" : ""
    );
    break;
  case POLY_ARG_KERNEL_INFO:
    fprintf(
        fp, " kernel_info=(name=%s,beam=%d)",
        u->arg.kernel_info && u->arg.kernel_info->name ? u->arg.kernel_info->name : "test",
        u->arg.kernel_info ? u->arg.kernel_info->beam : 0
    );
    break;
  case POLY_ARG_DTYPE:
    fprintf(fp, " dtype=dtypes.%s", poly_dtype_repr_name(u->arg.dtype));
    break;
  default:
    break;
  }
  fputc('\n', fp);
  if (depth >= max_depth) return;
  for (uint16_t i = 0; i < u->n_src; i++)
    poly_uop_dump_tree(fp, u->src[i], depth + 2, max_depth);
}

/* UOp construction helpers (moved from frontend.c) */

int poly_op_count(void) {
  return (int)POLY_OP_COUNT;
}

PolyUOp *poly_uop_const_float(PolyCtx *ctx, double value) {
  return poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(value));
}

PolyUOp *poly_uop_const_double(PolyCtx *ctx, double value) {
  return poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT64, poly_arg_float(value));
}

PolyUOp *poly_uop_const_int(PolyCtx *ctx, int64_t value) {
  /* v0.15 represents each permutation as a STACK of axis constants. */
  if (!ctx || (uint64_t)value >= POLY_MAX_DIMS)
    return poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(value));
  PolyUOp **slot = &ctx->axis_literals[value];
  if (!*slot) *slot = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(value));
  return *slot;
}

static bool uop_base_is_invalid(PolyUOp *u) {
  while (u && u->n_src > 0 &&
         (poly_opset_has(POLY_GROUP_MOVEMENT, u->op) || u->op == POLY_OP_DETACH))
    u = u->src[0];
  return u && u->op == POLY_OP_CONST && u->arg.kind == POLY_ARG_INVALID;
}

bool poly_uop_promo_dtype(PolyUOp **src, int n_src, PolyDType *out) {
  if (!src || n_src <= 0 || !src[0] || !out) return false;
  PolyDType dtype = src[0]->dtype;
  for (int i = 1; i < n_src; i++)
    if (!src[i] || !poly_dtype_least_upper(dtype, src[i]->dtype, &dtype)) return false;
  *out = dtype;
  return true;
}

static bool param_is_image_shape(const PolyUOp *u) {
  if (!u || u->op != POLY_OP_PARAM || u->n_src != 1 || !u->src[0] ||
      u->src[0]->op != POLY_OP_STACK || u->src[0]->n_src != 3)
    return false;
  int64_t channels = 0;
  return poly_uop_const_i64(u->src[0]->src[2], &channels) == 0 && channels == 4;
}

bool poly_uop_is_image_shape(PolyCtx *ctx, const PolyUOp *u) {
  if (!ctx || !u) return false;
  PolyShape shape = poly_uop_max_shape_cached(ctx, u);
  return shape.ndim == 3 && shape.dims && shape.dims[2] == 4;
}

bool poly_dtype_from_uop(
    PolyOps op,
    PolyUOp **src,
    int n_src,
    PolyArg arg,
    PolyDType current_dtype,
    PolyDType *out
) {
  /* Direct C port of current tinygrad uop/ops.py:dtype_from_uop.  Polygrad's
   * retained compatibility ops have no upstream production rule and return
   * false, which makes _rebuild_dtype preserve their explicit dtype. */
  if (!out || n_src < 0 || (n_src > 0 && !src)) return false;
  switch (op) {
  case POLY_OP_STORE:
  case POLY_OP_LINEAR:
  case POLY_OP_SINK:
  case POLY_OP_PROGRAM:
  case POLY_OP_SOURCE:
  case POLY_OP_END:
  case POLY_OP_BARRIER:
  case POLY_OP_GROUP:
  case POLY_OP_IF:
  case POLY_OP_ENDIF:
  case POLY_OP_TUPLE:
  case POLY_OP_FUNCTION:
  case POLY_OP_CUSTOM_FUNCTION:
  case POLY_OP_REWRITE_ERROR:
    *out = POLY_VOID;
    return true;
  case POLY_OP_CALL:
    if (n_src > 0 && poly_dtype_eq(src[0]->dtype, POLY_VOID)) {
      *out = POLY_VOID;
      return true;
    }
    return false;
  case POLY_OP_CUSTOM:
  case POLY_OP_CUSTOMI:
  case POLY_OP_INS:
  case POLY_OP_NOOP:
    return false;
  case POLY_OP_INDEX:
    if (n_src <= 0) return false;
    *out = param_is_image_shape(src[0]) ? POLY_FLOAT32 : src[0]->dtype;
    return true;
  case POLY_OP_LOAD:
  case POLY_OP_AFTER:
  case POLY_OP_UNSHARD:
  case POLY_OP_RANGE:
  case POLY_OP_CONTIGUOUS:
  case POLY_OP_CONTIGUOUS_BACKWARD:
  case POLY_OP_COPY:
  case POLY_OP_STAGE:
  case POLY_OP_DETACH:
  case POLY_OP_MSTACK:
  case POLY_OP_MSELECT:
  case POLY_OP_ALLREDUCE:
  case POLY_OP_SPECIAL:
  case POLY_OP_REDUCE:
    if (n_src <= 0) return false;
    *out = src[0]->dtype;
    return true;
  case POLY_OP_CMPLT:
  case POLY_OP_CMPNE:
  case POLY_OP_CMPEQ:
    *out = POLY_BOOL;
    return true;
  case POLY_OP_SIN:
  case POLY_OP_LOG2:
  case POLY_OP_EXP2:
  case POLY_OP_SQRT:
  case POLY_OP_RECIPROCAL:
    if (n_src <= 0) return false;
    if (uop_base_is_invalid(src[0])) {
      *out = POLY_BOOL;
      return true;
    }
    return poly_dtype_least_upper_float(src[0]->dtype, out);
  case POLY_OP_WHERE:
    if (n_src != 3 || !poly_dtype_is_bool(src[0]->dtype)) return false;
    return poly_uop_promo_dtype(src + 1, 2, out);
  case POLY_OP_STACK:
    if (n_src == 0) {
      *out = POLY_VOID;
      return true;
    }
    return poly_uop_promo_dtype(src, n_src, out);
  case POLY_OP_WMMA:
    if (n_src < 3) return false;
    *out = src[2]->dtype;
    return true;
  case POLY_OP_GETTUPLE: {
    if (n_src != 1 || arg.kind != POLY_ARG_INT || arg.i < 0) return false;
    PolyUOp *tuple = src[0];
    if (tuple->op == POLY_OP_FUNCTION && tuple->n_src > 0) tuple = tuple->src[0];
    if (tuple->op != POLY_OP_TUPLE || arg.i >= tuple->n_src) return false;
    *out = tuple->src[arg.i]->dtype;
    return true;
  }
  case POLY_OP_SHL:
  case POLY_OP_SHR:
    if (n_src <= 0) return false;
    for (int i = 0; i < n_src; i++)
      if (!src[i] || (!poly_dtype_is_int(src[i]->dtype) && !uop_base_is_invalid(src[i])))
        return false;
    *out = src[0]->dtype;
    return true;
  case POLY_OP_BINARY:
    *out = POLY_UINT8;
    return true;
  case POLY_OP_CAST:
  case POLY_OP_BITCAST:
    if (arg.kind != POLY_ARG_DTYPE) return false;
    *out = arg.dtype;
    return true;
  default:
    break;
  }

  if (poly_opset_has(POLY_GROUP_UNARY, op)) {
    if (n_src <= 0) return false;
    *out = src[0]->dtype;
    return true;
  }
  if (poly_opset_has(POLY_GROUP_BROADCASTABLE, op)) return poly_uop_promo_dtype(src, n_src, out);
  if (poly_opset_has(POLY_GROUP_MOVEMENT, op)) {
    if (n_src <= 0) return false;
    *out = src[0]->dtype;
    return true;
  }
  return false;
}

PolyDType poly_uop_rebuild_dtype(PolyUOp *u, PolyUOp **new_src) {
  if (!u || (u->n_src > 0 && !new_src)) return u ? u->dtype : POLY_VOID;
  bool same = true;
  for (int i = 0; i < u->n_src; i++)
    if (!poly_dtype_eq(u->src[i]->dtype, new_src[i]->dtype)) {
      same = false;
      break;
    }
  if (same) return u->dtype;
  PolyDType dtype = u->dtype;
  return poly_dtype_from_uop(u->op, new_src, u->n_src, u->arg, u->dtype, &dtype) ? dtype : u->dtype;
}

/* Current UOp.const(b, dtype) routes the Python value through DType.const
 * before hash-consing the CONST (uop/ops.py:609-615, dtype.py:77-82).
 * Keep this scalar-only C carrier shared by const_like's optional dtype and
 * Tensor weak-CONST promotion so changing a weak dtype cannot retain the old
 * integer/float argument representation. */
PolyUOp *poly_uop_const(PolyCtx *ctx, PolyArg val, PolyDType dtype) {
  if (!ctx) return NULL;
  /* Current UOp.const ignores an explicit dtype for Invalid because Invalid
   * is the promotion-lattice bottom represented by a bool CONST. */
  if (val.kind == POLY_ARG_INVALID) dtype = POLY_BOOL;
  if (val.kind == POLY_ARG_INT || val.kind == POLY_ARG_BIGINT || val.kind == POLY_ARG_FLOAT ||
      val.kind == POLY_ARG_BOOL) {
    if (poly_dtype_is_float(dtype)) {
      double dval = (val.kind == POLY_ARG_BIGINT) ? poly_arg_integer_to_double(val)
                    : (val.kind == POLY_ARG_INT)  ? (double)val.i
                    : (val.kind == POLY_ARG_BOOL) ? (val.b ? 1.0 : 0.0)
                                                  : val.f;
      /* Current DType.const rounds concrete floats before UOp CSE
       * (tinygrad/dtype.py:77-82). Weakfloat remains mathematical. */
      PolyArg typed = poly_arg_float(dval);
      if (!poly_dtype_is_weak(dtype)) typed = poly_exec_alu(POLY_OP_CAST, dtype, &typed, 1, true);
      return poly_uop0(ctx, POLY_OP_CONST, dtype, typed);
    } else if (poly_dtype_is_bool(dtype)) {
      bool bval = (val.kind == POLY_ARG_BIGINT)
                      ? poly_arg_integer_to_u64_mod(val) != 0 || val.bigint.n_limbs > 2
                  : (val.kind == POLY_ARG_INT)  ? val.i != 0
                  : (val.kind == POLY_ARG_BOOL) ? val.b
                                                : val.f != 0.0;
      return poly_uop0(ctx, POLY_OP_CONST, dtype, poly_arg_bool(bval));
    } else {
      /* Direct construction fails here; CAST rewriting propagates the same
       * error through REWRITE_ERROR instead of emitting an undefined C cast. */
      if (val.kind == POLY_ARG_FLOAT && !isfinite(val.f)) return NULL;
      if (val.kind == POLY_ARG_FLOAT && (val.f >= 0x1p63 || val.f < -0x1p63)) {
        /* DType.const uses Python int, even beyond the target dtype's range.
         * Split the binary float into exact base-2**32 limbs instead of an
         * overflowing int64 cast. poly_uop0 copies this temporary payload. */
        uint32_t limbs[(DBL_MAX_EXP + 31) / 32];
        size_t n = 0;
        for (double magnitude = trunc(fabs(val.f)); magnitude >= 1;
             magnitude = floor(magnitude / 0x1p32))
          limbs[n++] = (uint32_t)fmod(magnitude, 0x1p32);
        return poly_uop0(ctx, POLY_OP_CONST, dtype, poly_arg_bigint(val.f < 0 ? -1 : 1, limbs, n));
      }
      PolyArg ival = val.kind == POLY_ARG_BIGINT ? val
                                                 : poly_arg_int(
                                                       val.kind == POLY_ARG_INT    ? val.i
                                                       : val.kind == POLY_ARG_BOOL ? (val.b ? 1 : 0)
                                                                                   : (int64_t)val.f
                                                   );
      return poly_uop0(ctx, POLY_OP_CONST, dtype, ival);
    }
  }
  return poly_uop0(ctx, POLY_OP_CONST, dtype, val);
}

PolyUOp *poly_uop_const_typed(PolyCtx *ctx, PolyDType dt, double value) {
  return poly_uop_const(ctx, poly_arg_float(value), dt);
}

/* v0.15 UOp.const: round the argument before interning it. Width
 * belongs to the CAST, so e.g. i8(257) and i32(1) share weakint(1).
 * Compiler folds use poly_uop_const to produce an already typed leaf. */
PolyUOp *poly_uop_const_dtype(PolyCtx *ctx, PolyArg val, PolyDType dt) {
  if (!ctx) return NULL;
  if (poly_dtype_is_weak(dt) || poly_dtype_is_bool(dt) || val.kind == POLY_ARG_INVALID)
    return poly_uop_const(ctx, val, dt);
  if (!poly_dtype_is_int(dt) && !poly_dtype_is_float(dt)) return NULL;
  if (poly_dtype_is_int(dt) && val.kind == POLY_ARG_FLOAT && !isfinite(val.f)) {
    if (isnan(val.f))
      val = poly_arg_int(0);
    else {
      PolyUOp *bound;
      if (!poly_dtype_bound_const(ctx, dt, val.f < 0, &bound)) return NULL;
      val = bound->arg;
    }
  }
  PolyArg converted = poly_exec_alu(POLY_OP_CAST, dt, &val, 1, true);
  uint32_t limbs[2];
  if (poly_dtype_eq(dt, POLY_UINT64) && converted.i < 0) {
    limbs[0] = (uint32_t)converted.i;
    limbs[1] = (uint32_t)((uint64_t)converted.i >> 32);
    converted = poly_arg_bigint(1, limbs, 2);
  }
  PolyUOp *scalar = poly_uop0(ctx, POLY_OP_CONST, poly_dtype_weak(dt), converted);
  return scalar ? poly_uop_cast(ctx, scalar, dt) : NULL;
}

PolyUOp *poly_uop_ccast(PolyCtx *ctx, PolyUOp *x, PolyDType target) {
  return x && x->op == POLY_OP_CONST ? poly_uop_const_dtype(ctx, x->arg, target)
                                     : poly_uop_cast(ctx, x, target);
}

/* v0.15 cconst records a requested width even when cast(bool) would fold. */
PolyUOp *poly_uop_cconst(PolyCtx *ctx, PolyUOp *x, PolyDType target) {
  return ctx && x ? poly_uop1(ctx, POLY_OP_CAST, target, x, poly_arg_none()) : NULL;
}

PolyUOp *poly_uop_const_int_dtype(PolyCtx *ctx, int64_t value, PolyDType dt) {
  return poly_uop_const_dtype(ctx, poly_arg_int(value), dt);
}

PolyUOp *poly_uop_const_uint_dtype(PolyCtx *ctx, uint64_t value, PolyDType dt) {
  if (value <= INT64_MAX) return poly_uop_const_int_dtype(ctx, (int64_t)value, dt);
  uint32_t limbs[] = {(uint32_t)value, (uint32_t)(value >> 32)};
  return poly_uop_const_dtype(ctx, poly_arg_bigint(1, limbs, 2), dt);
}

PolyUOp *poly_uop_const_float_dtype(PolyCtx *ctx, double value, PolyDType dt) {
  return poly_uop_const_dtype(ctx, poly_arg_float(value), dt);
}

static PolyUOp *expand_like(PolyCtx *ctx, PolyUOp *ref, PolyUOp *scalar) {
  if (!scalar || !ref) return NULL;
  int ref_ndim = poly_uop_ndim(ctx, ref);
  if (ref_ndim <= 0) return scalar;
  if (ref_ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *dims[POLY_MAX_DIMS];
  for (int i = 0; i < ref_ndim; i++) {
    dims[i] = poly_uop_shape_dim(ctx, ref, i);
    if (!dims[i]) return NULL;
  }
  return poly_uop_expand_symbolic(ctx, scalar, dims, ref_ndim);
}

PolyUOp *poly_uop_const_like_dtype(PolyCtx *ctx, PolyUOp *ref, PolyArg val, PolyDType dtype) {
  return ref ? expand_like(ctx, ref, poly_uop_const_dtype(ctx, val, dtype)) : NULL;
}

/* Rewriting CAST(CONST) needs the folded leaf. Reconstructing the
 * source expression here would reintroduce the cast being folded. */
PolyUOp *poly_uop_const_like(PolyCtx *ctx, PolyUOp *ref, PolyArg val) {
  return ref ? expand_like(ctx, ref, poly_uop_const(ctx, val, ref->dtype)) : NULL;
}

PolyUOp *poly_uop_const_like_int(PolyCtx *ctx, PolyUOp *ref, int64_t val) {
  return poly_uop_const_like(ctx, ref, poly_arg_int(val));
}

PolyUOp *poly_uop_vconst_like(PolyCtx *ctx, PolyUOp *ref, PolyArg val) {
  if (!ctx || !ref) return NULL;
  int64_t count = poly_uop_max_numel(ctx, ref);
  /* v0.14 UOp.vconst_like/broadcast uses flat repeated values, not EXPAND.
   * Reject widths exceeding the existing C UOp source-count limit. */
  if (count < 0 || count > UINT16_MAX) return NULL;
  PolyUOp *scalar = poly_uop_const(ctx, val, ref->dtype);
  if (!scalar || count == 1) return scalar;
  if (count == 0) return poly_uop_stack(ctx, NULL, 0);
  PolyUOp *inline_src[16];
  PolyUOp **src = count > 16 ? poly_compiler_malloc((size_t)count * sizeof(*src)) : inline_src;
  if (!src) return NULL;
  for (int64_t i = 0; i < count; i++)
    src[i] = scalar;
  PolyUOp *ret = poly_uop_stack(ctx, src, (int)count);
  if (src != inline_src) free(src);
  return ret;
}

PolyUOp *poly_uop_const_like_float(PolyCtx *ctx, PolyUOp *ref, double val) {
  return poly_uop_const_like(ctx, ref, poly_arg_float(val));
}

PolyUOp *poly_uop_const_like_bool(PolyCtx *ctx, PolyUOp *ref, bool val) {
  return poly_uop_const_like(ctx, ref, poly_arg_bool(val));
}

PolyUOp *poly_uop_identity_element(PolyCtx *ctx, PolyOps op, PolyDType dtype) {
  /* Pinned identity_element returns dtype.const({ADD:0, MUL:1,
   * MAX:dtype.min}) (uop/ops.py:47, dtype.py:82-92). Keep the identity typed;
   * routing floating -infinity through an integer cast is not equivalent. */
  if (!ctx || (op != POLY_OP_ADD && op != POLY_OP_MUL && op != POLY_OP_MAX)) return NULL;
  PolyDType scalar = dtype;
  if (poly_dtype_is_float(scalar)) {
    double value = op == POLY_OP_ADD   ? 0.0
                   : op == POLY_OP_MUL ? 1.0
                                       : -poly_dtype_float_max(scalar);
    return poly_uop0(ctx, POLY_OP_CONST, dtype, poly_arg_float(value));
  }
  if (poly_dtype_is_bool(scalar)) {
    bool value = op == POLY_OP_MUL;
    return poly_uop0(ctx, POLY_OP_CONST, dtype, poly_arg_bool(value));
  }
  if (!poly_dtype_is_int(scalar)) return NULL;
  int64_t value = op == POLY_OP_MUL ? 1 : 0;
  if (op == POLY_OP_MAX && !poly_dtype_is_unsigned(scalar)) {
    int bits = (int)scalar.bitsize;
    value = bits >= 64 ? INT64_MIN : -(INT64_C(1) << (bits - 1));
  }
  return poly_uop0(ctx, POLY_OP_CONST, dtype, poly_arg_int(value));
}

PolyUOp *poly_uop_stack(PolyCtx *ctx, PolyUOp **src, int n_src) {
  if (!ctx || n_src < 0 || n_src > UINT16_MAX || (n_src > 0 && !src)) return NULL;
  if (n_src == 0) return poly_uop(ctx, POLY_OP_STACK, POLY_VOID, NULL, 0, poly_arg_none());
  if (!src[0]) return NULL;

  /* Current UOp._mop(Ops.STACK) derives promo_dtype(src), converts scalar
   * CONST arguments directly to that dtype, and casts other non-invalid
   * values before constructing STACK (uop/ops.py:793-800). */
  PolyDType dtype = src[0]->dtype;
  for (int i = 1; i < n_src; i++)
    if (!src[i] || !poly_dtype_least_upper(dtype, src[i]->dtype, &dtype)) return NULL;

  PolyUOp *inline_src[16];
  PolyUOp **promoted = n_src > (int)(sizeof(inline_src) / sizeof(inline_src[0]))
                           ? poly_compiler_malloc((size_t)n_src * sizeof(*promoted))
                           : inline_src;
  if (!promoted) return NULL;
  for (int i = 0; i < n_src; i++) {
    PolyUOp *u = src[i];
    promoted[i] = poly_dtype_eq(u->dtype, dtype) || uop_base_is_invalid(u)
                      ? u
                      : poly_uop_ccast(ctx, u, dtype);
    if (!promoted[i]) {
      if (promoted != inline_src) free(promoted);
      return NULL;
    }
  }
  PolyUOp *ret = poly_uop(ctx, POLY_OP_STACK, dtype, promoted, n_src, poly_arg_none());
  if (promoted != inline_src) free(promoted);
  return ret;
}

PolyUOp *poly_uop_index(PolyCtx *ctx, PolyUOp *base, PolyUOp **indices, int n_indices) {
  if (!ctx || !base || n_indices < 0 || n_indices > POLY_MAX_DIMS || (n_indices > 0 && !indices))
    return NULL;

  /* Only weak literals choose a lane here. After folding a typed CAST,
   * codegen still needs the effects of all data lanes. */
  if (n_indices == 1 && base->op == POLY_OP_STACK && indices[0] &&
      indices[0]->op == POLY_OP_CONST && poly_dtype_is_weak(indices[0]->dtype)) {
    int64_t lane = 0;
    if (poly_uop_const_i64(indices[0], &lane) != 0) return NULL;
    if (lane < 0) lane += base->n_src;
    return lane >= 0 && lane < base->n_src ? base->src[lane] : NULL;
  }

  PolyUOp *src[POLY_MAX_DIMS + 1];
  src[0] = base;
  for (int i = 0; i < n_indices; i++) {
    if (!indices[i]) return NULL;
    src[1 + i] = indices[i];
  }
  PolyDType out_dt = base->dtype;
  if (!poly_dtype_from_uop(POLY_OP_INDEX, src, n_indices + 1, poly_arg_none(), out_dt, &out_dt))
    return NULL;
  return poly_uop(ctx, POLY_OP_INDEX, out_dt, src, n_indices + 1, poly_arg_none());
}

PolyUOp *poly_uop_placeholder(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    PolyDType dtype,
    int64_t slot,
    PolyAddrSpace addrspace,
    const char *device,
    bool volatile_
) {
  if (!ctx || ndim < 0 || ndim > POLY_MAX_DIMS || (ndim > 0 && !shape) ||
      (addrspace != POLY_ADDR_GLOBAL && addrspace != POLY_ADDR_LOCAL && addrspace != POLY_ADDR_REG
      ) ||
      (addrspace != POLY_ADDR_GLOBAL && device))
    return NULL;

  int64_t numel = 1;
  for (int i = 0; i < ndim; i++) {
    if (shape[i] < 0 || __builtin_mul_overflow(numel, shape[i], &numel)) return NULL;
  }

  /* Current tinygrad uop/ops.py:UOp.placeholder commits a strong value dtype,
   * stores prod(shape), then restores rank above the storage UOp. */
  dtype = poly_dtype_strong(dtype);
  PolyUOp *extent = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(numel));
  PolyParamArg param = {
      .slot = slot,
      .dtype = dtype,
      .addrspace = addrspace,
      .device = device,
      .volatile_ = volatile_,
  };
  PolyOps op = addrspace == POLY_ADDR_GLOBAL ? POLY_OP_PARAM : POLY_OP_BUFFER;
  PolyUOp *storage = extent ? poly_uop1(ctx, op, dtype, extent, poly_arg_param(&param)) : NULL;
  if (!storage || ndim <= 1) return storage;
  return poly_uop_reshape(ctx, storage, (int64_t *)shape, ndim);
}

PolyUOp *poly_uop_alu1(PolyCtx *ctx, PolyOps op, PolyUOp *src) {
  if (!ctx || !src) return NULL;
  PolyDType dtype = src->dtype;
  if (op == POLY_OP_SIN || op == POLY_OP_LOG2 || op == POLY_OP_EXP2 || op == POLY_OP_SQRT ||
      op == POLY_OP_RECIPROCAL) {
    /* Current UOp dtype inference keeps the operand graph intact and derives
     * the result type here (uop/ops.py:144-145,758-761; dtype.py:187-188). */
    if (uop_base_is_invalid(src)) {
      dtype = POLY_BOOL;
    } else if (!poly_dtype_least_upper_float(src->dtype, &dtype)) {
      return NULL;
    }
  }
  return poly_uop1(ctx, op, dtype, src, poly_arg_none());
}

PolyUOp *poly_uop_alu2(PolyCtx *ctx, PolyOps op, PolyUOp *a, PolyUOp *b) {
  if (!ctx || !a || !b) return NULL;
  PolyDType dt;
  if (op == POLY_OP_SHL || op == POLY_OP_SHR) {
    PolyUOp *src[] = {a, b};
    if (!poly_dtype_from_uop(op, src, 2, poly_arg_none(), POLY_VOID, &dt)) return NULL;
  } else if (op == POLY_OP_CMPLT || op == POLY_OP_CMPNE || op == POLY_OP_CMPEQ) {
    dt = POLY_BOOL;
  } else {
    dt = a->dtype;
    if (!poly_dtype_eq(a->dtype, b->dtype) && !poly_dtype_least_upper(a->dtype, b->dtype, &dt))
      return NULL;
  }
  return poly_uop2(ctx, op, dt, a, b, poly_arg_none());
}

PolyUOp *poly_uop_alu3(PolyCtx *ctx, PolyOps op, PolyUOp *a, PolyUOp *b, PolyUOp *c) {
  if (!ctx || !a || !b || !c) return NULL;
  PolyDType dt = a->dtype;
  if (op == POLY_OP_WHERE) {
    if (!poly_dtype_is_bool(a->dtype)) return NULL;
    dt = b->dtype;
    if (!poly_dtype_eq(b->dtype, c->dtype) && !poly_dtype_least_upper(b->dtype, c->dtype, &dt))
      return NULL;
  }
  return poly_uop3(ctx, op, dt, a, b, c, poly_arg_none());
}

/* Tinygrad 2026-08-22/a9069c177a9d UOp.cast keeps lanes in UOp shape, not
 * DType, and returns self on exact scalar dtype identity (uop/ops.py:787). */
PolyUOp *poly_uop_cast(PolyCtx *ctx, PolyUOp *x, PolyDType target) {
  if (!ctx || !x) return NULL;
  if (poly_dtype_eq(x->dtype, target)) return x;
  return poly_uop1(ctx, POLY_OP_CAST, target, x, poly_arg_none());
}

/* Current Tinygrad UOp.param/param_like (tinygrad/uop/ops.py:1158-1162). */
/* Params and empty tensors share v0.15 UOp.view_as: shape maximum
 * storage first, then shrink to the runtime extents. */
PolyUOp *poly_uop_view_as(
    PolyCtx *ctx,
    PolyUOp *storage,
    const int64_t *maximum,
    PolyUOp **dims,
    int ndim
) {
  if (!storage || ndim < 0 || ndim > POLY_MAX_DIMS || (ndim && !maximum)) return NULL;
  PolyUOp *view = ndim == 1 ? storage : poly_uop_reshape(ctx, storage, maximum, ndim);
  if (!view || !dims) return view;
  PolyUOp *zero = poly_uop_const_int(ctx, 0), *starts[POLY_MAX_DIMS];
  if (!zero) return NULL;
  for (int i = 0; i < ndim; i++)
    starts[i] = zero;
  return poly_uop_shrink_symbolic(ctx, view, starts, dims, ndim);
}

PolyUOp *poly_uop_view_like(PolyCtx *ctx, PolyUOp *storage, PolyUOp *like) {
  PolyShape max = poly_uop_max_shape_cached(ctx, like);
  if (!storage || max.ndim < 0 || max.ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *dims[POLY_MAX_DIMS];
  bool symbolic = false;
  for (int i = 0; i < max.ndim; i++) {
    dims[i] = poly_uop_shape_dim(ctx, like, i);
    if (!dims[i]) return NULL;
    symbolic |= dims[i]->op != POLY_OP_CONST;
  }
  return poly_uop_view_as(ctx, storage, max.dims, symbolic ? dims : NULL, max.ndim);
}

/* Bind the storage underneath a function's PARAM views. Symbolic axes
 * have maximum-size strides even when the argument is a compact expression. */
PolyUOp *poly_uop_param_argument(PolyCtx *ctx, PolyUOp *param, PolyUOp *arg) {
  if (!ctx || !param || !arg || !poly_dtype_eq(param->dtype, arg->dtype)) return NULL;
  PolyShape p = poly_uop_max_shape_cached(ctx, param), a = poly_uop_max_shape_cached(ctx, arg);
  if (p.ndim < 0 || a.ndim < 0 || a.ndim > POLY_MAX_DIMS) return NULL;
  if (p.ndim != 1 || !a.ndim) return poly_shape_eq(p, a) ? arg : NULL;
  if (p.dims[0] != poly_shape_numel(a)) return NULL;
  PolyUOp *offset[POLY_MAX_DIMS], *size[POLY_MAX_DIMS];
  for (int d = 0; d < a.ndim; d++) {
    offset[d] = poly_uop_const_int(ctx, 0);
    size[d] = poly_uop_const_int(ctx, a.dims[d]);
  }
  return poly_uop_flatten(ctx, poly_uop_pad_symbolic(ctx, arg, offset, size, a.ndim));
}

PolyUOp *poly_uop_resolve_function(PolyCtx *ctx, PolyUOp *call) {
  if (!ctx || !call || call->op != POLY_OP_FUNCTION || call->n_src < 1 || !call->src[0] ||
      call->src[0]->op != POLY_OP_TUPLE)
    return NULL;
  PolyUOp *body = call->src[0];
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, body, &n_topo, NULL, false);
  if (!topo) return NULL;

  PolyUOp **args = malloc((size_t)n_topo * sizeof(*args)), *resolved = NULL;
  int n = 0;
  bool ok = args != NULL;
  for (int i = 0; ok && i < n_topo; i++) {
    PolyUOp *param = topo[i];
    if (!param || param->op != POLY_OP_PARAM) continue;
    int64_t slot = -1;
    if (param->arg.kind == POLY_ARG_PARAM && param->arg.param)
      slot = param->arg.param->slot;
    else if (param->arg.kind == POLY_ARG_INT)
      slot = param->arg.i;
    if (slot < 0) continue;
    if (slot >= call->n_src - 1) {
      ok = false;
      break;
    }
    PolyUOp *arg = call->src[1 + slot];
    int param_axis = -1, arg_axis = -1;
    bool param_has_axis = poly_uop_axis(ctx, param, &param_axis);
    bool arg_has_axis = poly_uop_axis(ctx, arg, &arg_axis);
    if (param_has_axis != arg_has_axis || (param_has_axis && param_axis != arg_axis) ||
        !(arg = poly_uop_param_argument(ctx, param, arg))) {
      ok = false;
      break;
    }
    topo[n] = param;
    args[n++] = arg;
  }
  /* Simultaneous substitution leaves nested function and kernel bodies
   * in their own PARAM scope, even when they share a slot with this one. */
  if (ok && !n)
    resolved = body;
  else if (ok && poly_uop_substitute_many_walk(ctx, &body, 1, topo, args, n, &resolved))
    resolved = NULL;
  free(args);
  poly_uop_toposort_free(topo);
  return resolved;
}

PolyUOp *poly_uop_param(PolyCtx *ctx, int slot, PolyUOp *like) {
  return poly_uop_param_like(ctx, slot, like, NULL);
}

PolyUOp *poly_uop_param_like(PolyCtx *ctx, int slot, PolyUOp *like, const char *name) {
  PolyUOp *variable = poly_uop_is_bound_var(like) ? poly_uop_unbind_var(like) : like;
  if (ctx && slot >= 0 && (poly_uop_is_variable(variable) || poly_uop_is_alu_param(variable))) {
    PolyParamArg param_arg = *variable->arg.param;
    /* Lowering uses the scalar PARAM's expression, which defaults to p<slot>. */
    char expr[32];
    snprintf(expr, sizeof(expr), "p%d", slot);
    param_arg.slot = slot;
    param_arg.name = name && *name ? name : expr;
    return poly_uop(
        ctx, POLY_OP_PARAM, variable->dtype, variable->src, variable->n_src,
        poly_arg_param(&param_arg)
    );
  }
  if (!ctx || slot < 0 || !like || poly_dtype_is_weak(like->dtype)) return NULL;

  PolyShape max = poly_uop_max_shape_cached(ctx, like);
  int64_t size = poly_shape_numel(max);
  if (size < 0 || max.ndim < 0 || max.ndim > POLY_MAX_DIMS) return NULL;
  PolyUOp *shape = poly_uop_static_shape_arg(ctx, &size, max.ndim != 0);
  if (!shape) return NULL;
  PolyUOp *device;
  if (!poly_uop_try_device(ctx, like, &device)) return NULL;
  PolyParamArg param_arg = {
      .slot = slot,
      .name = name && *name ? name : NULL,
      .min_val = {.kind = POLY_ARG_NONE},
      .max_val = {.kind = POLY_ARG_NONE},
      .has_minmax = false,
      .addrspace = POLY_ADDR_GLOBAL,
      .axis = 0,
      .has_axis = false,
      .device = device && device->arg.kind == POLY_ARG_STRING ? device->arg.str : NULL,
      .devices = device && device->arg.kind == POLY_ARG_STRING_TUPLE ? device->arg.string_tuple.vals
                                                                     : NULL,
      .n_devices =
          device && device->arg.kind == POLY_ARG_STRING_TUPLE ? device->arg.string_tuple.n : 0,
      .device_is_tuple = device && device->arg.kind == POLY_ARG_STRING_TUPLE,
  };
  PolyUOp *p = poly_uop1(ctx, POLY_OP_PARAM, like->dtype, shape, poly_arg_param(&param_arg));
  return max.ndim ? poly_uop_view_like(ctx, p, like) : p;
}

PolyUOp *poly_uop_variable(
    PolyCtx *ctx,
    const char *name,
    PolyArg min_val,
    PolyArg max_val,
    PolyDType dtype,
    int64_t multiple_of,
    bool param
) {
  bool ordered = false;
  int cmp = poly_arg_python_numeric_cmp(min_val, max_val, &ordered);
  if (!ctx || !name || !ordered || cmp > 0 || multiple_of <= 0) return NULL;
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_STACK, POLY_VOID, poly_arg_none());
  PolyParamArg arg = {
      .slot = -1,
      .dtype = dtype,
      .name = name,
      .min_val = min_val,
      .max_val = max_val,
      .has_minmax = true,
      .multiple_of = multiple_of > 1 ? multiple_of : 0,
      .has_multiple_of = multiple_of > 1,
      .addrspace = POLY_ADDR_ALU,
  };
  (void)param; /* ABI 109 predates v0.15's single variable representation. */
  return shape ? poly_uop1(ctx, POLY_OP_PARAM, dtype, shape, poly_arg_param(&arg)) : NULL;
}

bool poly_uop_is_variable(const PolyUOp *u) {
  /* BUFFER is the scalar carrier in legacy PGIR. */
  return u && (u->op == POLY_OP_PARAM || u->op == POLY_OP_EXTERN || u->op == POLY_OP_BUFFER) &&
         u->n_src == 1 && u->src[0] && u->src[0]->op == POLY_OP_STACK && u->src[0]->n_src == 0 &&
         u->arg.kind == POLY_ARG_PARAM && u->arg.param && u->arg.param->has_minmax &&
         u->arg.param->addrspace == POLY_ADDR_ALU;
}

bool poly_uop_is_bound_var(const PolyUOp *u) {
  if (u && u->op == POLY_OP_PARAM && u->arg.kind == POLY_ARG_PARAM)
    return poly_param_binding(u->arg.param) != NULL;
  return u && u->op == POLY_OP_AFTER && u->n_src == 2 && poly_uop_is_variable(u->src[0]) &&
         u->src[1] && u->src[1]->op == POLY_OP_STORE && u->src[1]->n_src == 2 &&
         u->src[1]->src[0] == u->src[0] && u->src[1]->src[1] &&
         u->src[1]->src[1]->op == POLY_OP_CONST;
}

bool poly_uop_is_alu_param(const PolyUOp *u) {
  return u && u->op == POLY_OP_PARAM && u->arg.kind == POLY_ARG_PARAM && u->arg.param &&
         u->arg.param->addrspace == POLY_ADDR_ALU;
}

/* Approved Polygrad logical/placement boundary. Physical execution must use
 * current Tinygrad UOp.new_buffer below, never this deviceless representation. */
PolyUOp *poly_uop_new_logical_buffer_with_slot(
    PolyCtx *ctx,
    PolyDType dtype,
    int64_t size,
    int64_t slot
) {
  if (!ctx || size < 0 || poly_dtype_is_weak(dtype)) return NULL;
  PolyUOp *unique = poly_uop0(ctx, POLY_OP_UNIQUE, POLY_VOID, poly_arg_int(slot));
  return unique ? poly_uop1(ctx, POLY_OP_BUFFER, dtype, unique, poly_arg_int(size)) : NULL;
}

PolyArg poly_bufferize_opts_for_device(PolyUOp *device, PolyAddrSpace addrspace, bool removable) {
  if (device && device->op == POLY_OP_DEVICE && device->arg.kind == POLY_ARG_STRING_TUPLE)
    return poly_arg_bufferize_opts_tuple(
        device->arg.string_tuple.vals, device->arg.string_tuple.n, addrspace, removable
    );
  return poly_arg_bufferize_opts(
      device && device->op == POLY_OP_DEVICE && device->arg.kind == POLY_ARG_STRING
          ? device->arg.str
          : NULL,
      addrspace, removable
  );
}

PolyUOp *poly_uop_new_logical_buffer(PolyCtx *ctx, PolyDType dtype, int64_t size) {
  return ctx ? poly_uop_new_logical_buffer_with_slot(ctx, dtype, size, poly_ctx_next_unique_id(ctx))
             : NULL;
}

/* BUFFER has bound storage. Tensor.empty and clone declare ALLOC with
 * the same flat shape and device but defer binding until export. */
static PolyUOp *storage(
    PolyCtx *ctx,
    PolyOps op,
    PolyUOp *device,
    int64_t size,
    PolyDType dtype,
    int64_t slot
) {
  if (!ctx || !device || device->op != POLY_OP_DEVICE || size < 0 || poly_dtype_is_weak(dtype) ||
      (device->arg.kind != POLY_ARG_STRING && device->arg.kind != POLY_ARG_STRING_TUPLE) ||
      (device->arg.kind == POLY_ARG_STRING_TUPLE && device->arg.string_tuple.n <= 0))
    return NULL;
  PolyUOp *shape = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(size));
  PolyParamArg param = {
      .slot = slot,
      .dtype = dtype,
      .addrspace = POLY_ADDR_GLOBAL,
      .device = device->arg.kind == POLY_ARG_STRING ? device->arg.str : NULL,
      .devices = device->arg.kind == POLY_ARG_STRING_TUPLE ? device->arg.string_tuple.vals : NULL,
      .n_devices = device->arg.kind == POLY_ARG_STRING_TUPLE ? device->arg.string_tuple.n : 0,
      .device_is_tuple = device->arg.kind == POLY_ARG_STRING_TUPLE,
  };
  param.bind_on_realize = op == POLY_OP_ALLOC;
  return shape ? poly_uop1(ctx, op, dtype, shape, poly_arg_param(&param)) : NULL;
}

PolyUOp *poly_uop_new_buffer(
    PolyCtx *ctx,
    PolyUOp *device,
    int64_t size,
    PolyDType dtype,
    int64_t slot
) {
  return storage(ctx, POLY_OP_BUFFER, device, size, dtype, slot);
}

PolyUOp *poly_uop_alloc(
    PolyCtx *ctx,
    PolyUOp *device,
    int64_t size,
    PolyDType dtype,
    int64_t slot
) {
  return storage(ctx, POLY_OP_ALLOC, device, size, dtype, slot);
}

static int variable_order(const void *a, const void *b) {
  const PolyParamArg *x = (*(PolyUOp *const *)a)->arg.param;
  const PolyParamArg *y = (*(PolyUOp *const *)b)->arg.param;
  int cmp = strcmp(x->name ? x->name : "", y->name ? y->name : "");
  return cmp ? cmp : (x->slot > y->slot) - (x->slot < y->slot);
}

PolyUOp *poly_uop_variables(PolyCtx *ctx, PolyUOp *root) {
  if (!ctx || !root || !poly_ctx_owns_ptr(ctx, root)) return NULL;
  int n = 0, count = 0;
  PolyUOp **nodes = poly_uop_toposort_ex_alloc(ctx, root, &n, NULL, false);
  if (!nodes) return NULL;
  PolyUOp *out = NULL;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = nodes[i];
    if (poly_uop_is_variable(u))
      u = poly_uop_unbind_var(u);
    else if (u->op == POLY_OP_RANGE && poly_range_axis_type(u->arg) == POLY_AXIS_DEVICE) {
      int64_t lo, hi;
      poly_uop_minmax(ctx, u, &lo, &hi);
      u = poly_uop_variable(
          ctx, "_device_num", poly_arg_int(0), poly_arg_int(hi), u->dtype, 1, false
      );
      if (!u) goto done;
    } else if (!poly_uop_is_alu_param(u))
      continue;
    nodes[count++] = u;
  }
  /* Distinct bindings can normalize to the same symbol. Equal names
   * alone do not establish equal bounds or identity. */
  if (count > 1) qsort(nodes, count, sizeof(*nodes), variable_order);
  int unique = 0, group = 0;
  for (int i = 0; i < count; i++) {
    if (unique && variable_order(nodes + unique - 1, nodes + i)) group = unique;
    int j = group;
    while (j < unique && nodes[j] != nodes[i])
      j++;
    if (j == unique) nodes[unique++] = nodes[i];
  }
  out = poly_uop(ctx, POLY_OP_TUPLE, POLY_VOID, nodes, unique, poly_arg_none());
done:
  poly_uop_toposort_free(nodes);
  return out;
}

const char *poly_uop_expr(const PolyUOp *u) {
  if (u && u->op == POLY_OP_AFTER) u = poly_uop_unbind_var((PolyUOp *)u);
  if (!u || (u->op != POLY_OP_PARAM && u->op != POLY_OP_BUFFER) || u->arg.kind != POLY_ARG_PARAM ||
      !u->arg.param)
    return NULL;
  return u->arg.param->name;
}

PolyUOp *poly_uop_bind(PolyCtx *ctx, PolyUOp *var, int64_t value) {
  if (!ctx || !poly_uop_is_variable(var) || var->op == POLY_OP_EXTERN || poly_uop_is_bound_var(var))
    return NULL;
  PolyParamArg arg = *var->arg.param;
  arg.binding = &(PolyVarBinding){var, value};
  return poly_uop_tagged_arg(
      ctx, POLY_OP_PARAM, var->dtype, var->src, var->n_src, poly_arg_param(&arg), var->tag,
      var->tag_arg
  );
}

PolyUOp *poly_uop_store_val(PolyCtx *ctx, PolyUOp *buf, PolyUOp *value) {
  return poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, buf, value, poly_arg_none());
}

PolyUOp *poly_uop_sink1(PolyCtx *ctx, PolyUOp *store) {
  return poly_uop(ctx, POLY_OP_SINK, POLY_VOID, &store, 1, poly_arg_none());
}

PolyUOp *poly_uop_sink_n(PolyCtx *ctx, PolyUOp **stores, int n) {
  return poly_uop(ctx, POLY_OP_SINK, POLY_VOID, stores, n, poly_arg_none());
}

PolyUOp *poly_uop_bitcast(PolyCtx *ctx, PolyUOp *x, PolyDType target) {
  if (!ctx || !x) return NULL;
  /* Pinned uop/ops.py:UOp.bitcast. Unequal widths remain raw BITCAST;
   * UOp shape inference owns the final-dimension byte calculation. */
  if (poly_dtype_eq(x->dtype, target)) return x;
  return poly_uop1(ctx, POLY_OP_BITCAST, target, x, poly_arg_none());
}

PolyUOp *poly_uop_placeholder_like(PolyCtx *ctx, PolyUOp *like, int slot) {
  if (!ctx || !like || slot < 0) return NULL;
  int ndim = poly_uop_ndim(ctx, like);
  if (ndim < 0 || ndim > POLY_MAX_DIMS) return NULL;
  const int64_t *dims = poly_uop_max_shape_dims(ctx, like);
  if (ndim > 0 && !dims) return NULL;
  return poly_uop_placeholder(ctx, dims, ndim, like->dtype, slot, POLY_ADDR_GLOBAL, NULL, false);
}

PolyUOp *poly_uop_load(PolyCtx *ctx, PolyUOp *addr) {
  if (!ctx || !addr) return NULL;
  return poly_uop1(ctx, POLY_OP_LOAD, addr->dtype, addr, poly_arg_none());
}

PolyUOp *poly_uop_store(PolyCtx *ctx, PolyUOp *addr, PolyUOp *value) {
  if (!ctx || !addr || !value) return NULL;
  return poly_uop_store_val(ctx, addr, value);
}

PolyUOp *poly_uop_set(PolyCtx *ctx, PolyUOp *addr, PolyUOp *value, PolyUOp **ranges, int n_ranges) {
  if (!ctx || !addr || !value || n_ranges < 0 || (n_ranges > 0 && !ranges)) return NULL;
  if (addr->op != POLY_OP_INDEX || addr->n_src < 1 || !addr->src[0]) return NULL;
  PolyUOp *store = poly_uop_store(ctx, addr, value);
  if (!store) return NULL;
  PolyUOp *effect = store;
  if (n_ranges > 0) {
    effect = poly_uop_end(ctx, store, ranges, n_ranges);
    if (!effect) return NULL;
  }
  return poly_uop_after(ctx, addr->src[0], effect);
}

static PolyUOp *effect_with_body(PolyCtx *ctx, PolyOps op, PolyUOp *body, PolyUOp **args, int n) {
  if (!ctx || !body || n < 0 || n >= UINT16_MAX || (n && !args)) return NULL;
  PolyUOp *local[16], **src = n < 16 ? local : poly_compiler_malloc((n + 1) * sizeof(*src));
  if (!src) return NULL;
  src[0] = body;
  for (int i = 0; i < n; i++)
    src[i + 1] = args[i];
  PolyUOp *out = poly_uop(ctx, op, POLY_VOID, src, n + 1, poly_arg_none());
  if (src != local) free(src);
  return out;
}

/* v0.15 UOp.group orders effects on an empty STACK. No value or storage
 * is introduced, including when a masked STORE reduces to AFTER(NOOP,...). */
PolyUOp *poly_uop_group(PolyCtx *ctx, PolyUOp **srcs, int n_src) {
  if (!ctx || n_src < 0 || n_src >= UINT16_MAX || (n_src && !srcs)) return NULL;
  if (n_src == 1) return srcs[0];
  PolyUOp *empty = poly_uop_stack(ctx, NULL, 0);
  return n_src ? effect_with_body(ctx, POLY_OP_AFTER, empty, srcs, n_src) : empty;
}

PolyUOp *poly_uop_end(PolyCtx *ctx, PolyUOp *body, PolyUOp **ranges, int n_ranges) {
  return effect_with_body(ctx, POLY_OP_END, body, ranges, n_ranges);
}

PolyUOp *poly_uop_sink(PolyCtx *ctx, PolyUOp **srcs, int n_src) {
  if (!ctx || n_src < 0 || (n_src > 0 && !srcs)) return NULL;
  return poly_uop(ctx, POLY_OP_SINK, POLY_VOID, srcs, n_src, poly_arg_none());
}

PolyUOp *poly_uop_sink_ex(PolyCtx *ctx, PolyUOp **srcs, int n_src, const char *name, int optimize) {
  if (!ctx || n_src < 0 || (n_src > 0 && !srcs)) return NULL;
  /* Current Tinygrad UOp.sink(KernelInfo): tag=1 disables ordinary codegen
   * optimization while preserving the same compiler-kernel vocabulary. */
  PolyKernelInfo info = {.name = (name && name[0]) ? name : "test"};
  PolyArg arg = poly_arg_kernel_info(&info);
  if (optimize) return poly_uop(ctx, POLY_OP_SINK, POLY_VOID, srcs, n_src, arg);
  return poly_uop_tagged_arg(ctx, POLY_OP_SINK, POLY_VOID, srcs, n_src, arg, 1, poly_arg_none());
}

PolyUOp *poly_uop_call(PolyCtx *ctx, PolyUOp *body, PolyUOp **args, int n_args) {
  if (!ctx || !body || n_args < 0 || (n_args > 0 && !args)) return NULL;
  PolyUOp **src = poly_compiler_malloc((size_t)(n_args + 1) * sizeof(PolyUOp *));
  if (!src) return NULL;
  src[0] = body;
  for (int i = 0; i < n_args; i++) {
    if (!args[i]) {
      free(src);
      return NULL;
    }
    src[1 + i] = args[i];
  }
  PolyUOp *ret = poly_uop(ctx, POLY_OP_CALL, POLY_VOID, src, n_args + 1, poly_arg_none());
  free(src);
  return ret;
}

PolyUOp *poly_uop_after(PolyCtx *ctx, PolyUOp *target, PolyUOp *effect) {
  if (!ctx || !target || !effect) return NULL;
  PolyUOp *src[2] = {target, effect};
  return poly_uop(ctx, POLY_OP_AFTER, target->dtype, src, 2, poly_arg_none());
}

PolyUOp *poly_uop_reduce(
    PolyCtx *ctx,
    PolyOps reduce_op,
    PolyUOp *expr,
    PolyUOp **ranges,
    int n_ranges
) {
  if (!ctx || !expr || n_ranges < 0 || (n_ranges > 0 && !ranges)) return NULL;
  switch (reduce_op) {
  case POLY_OP_ADD:
  case POLY_OP_MUL:
  case POLY_OP_MAX:
  case POLY_OP_AND:
  case POLY_OP_OR:
    break;
  default:
    return NULL;
  }
  if (n_ranges == 0) return expr;
  PolyUOp **src = poly_compiler_malloc((size_t)(n_ranges + 1) * sizeof(PolyUOp *));
  if (!src) return NULL;
  PolyUOp **from = poly_compiler_malloc((size_t)n_ranges * sizeof(PolyUOp *));
  PolyUOp **to = poly_compiler_malloc((size_t)n_ranges * sizeof(PolyUOp *));
  if (!from || !to) {
    free(src);
    free(from);
    free(to);
    return NULL;
  }
  int n_subs = 0;
  src[0] = expr;
  for (int i = 0; i < n_ranges; i++) {
    if (!ranges[i] || ranges[i]->op != POLY_OP_RANGE) {
      free(src);
      free(from);
      free(to);
      return NULL;
    }
    PolyAxisType axis_type = poly_range_axis_type(ranges[i]->arg);
    if (axis_type == POLY_AXIS_WEAK) {
      PolyArg range_arg = ranges[i]->arg;
      PolyArg new_arg = poly_arg_range(poly_range_axis_id(range_arg), POLY_AXIS_REDUCE);
      if (poly_range_n_extra(range_arg) > 0) {
        new_arg = poly_arg_range_ex(
            poly_range_axis_id(range_arg), POLY_AXIS_REDUCE, poly_range_extra(range_arg),
            poly_range_n_extra(range_arg)
        );
      }
      PolyUOp *rr =
          poly_uop(ctx, POLY_OP_RANGE, ranges[i]->dtype, ranges[i]->src, ranges[i]->n_src, new_arg);
      if (!rr) {
        free(src);
        free(from);
        free(to);
        return NULL;
      }
      from[n_subs] = ranges[i];
      to[n_subs] = rr;
      n_subs++;
      src[i + 1] = rr;
    } else if (axis_type == POLY_AXIS_LOOP || axis_type == POLY_AXIS_REDUCE || axis_type == POLY_AXIS_GROUP_REDUCE || axis_type == POLY_AXIS_UNROLL) {
      src[i + 1] = ranges[i];
    } else {
      free(src);
      free(from);
      free(to);
      return NULL;
    }
  }
  if (n_subs > 0) src[0] = poly_uop_substitute(ctx, expr, from, to, n_subs);
  PolyUOp *ret =
      poly_uop(ctx, POLY_OP_REDUCE, expr->dtype, src, n_ranges + 1, poly_arg_reduce(reduce_op, 0));
  free(src);
  free(from);
  free(to);
  return ret;
}

/* UOp.substitute / RewriteContext (tinygrad/uop/ops.py). C uses an explicit
 * stack and shared memo to preserve ordered opaque-body identity without
 * depending on gradient construction. */

typedef struct {
  PolyUOp *u;
  PolyUOp *link;
  int stage;
} SubFrame;

static bool sub_stack_push(SubFrame **stack, int *n, int *cap, SubFrame f) {
  if (*n >= *cap) {
    int new_cap = (*cap > 0) ? (*cap * 2) : 256;
    SubFrame *new_stack = poly_compiler_realloc(*stack, (size_t)new_cap * sizeof(SubFrame));
    if (!new_stack) return false;
    *stack = new_stack;
    *cap = new_cap;
  }
  (*stack)[(*n)++] = f;
  return true;
}

/* Pinned uop/ops.py:1179,1662,1704: FUNCTION bodies and opaque CALL bodies
 * stay pinned when enter_calls is false; a CALL of an address/dataflow node is
 * not an opaque body. */
static bool substitute_is_opaque_call_body(PolyOps op) {
  return op == POLY_OP_SINK || op == POLY_OP_PROGRAM || op == POLY_OP_LINEAR ||
         op == POLY_OP_COPY || op == POLY_OP_CUSTOM_FUNCTION;
}

static bool substitute_has_opaque_body(const PolyUOp *u) {
  if (!u || u->n_src <= 0 || !u->src[0]) return false;
  if (u->op == POLY_OP_FUNCTION) return true;
  return u->op == POLY_OP_CALL && substitute_is_opaque_call_body(u->src[0]->op);
}

static bool substitute_iter(
    PolyCtx *ctx,
    PolyUOp *root,
    PolyMap *sub_map,
    PolyMap *memo,
    bool enter_calls
) {
  SubFrame *stack = NULL;
  int n_stack = 0, cap_stack = 0;
  /* A pending key detects cycles in recursive substitutions. Only this
   * traversal can see the marker. Failure discards the entire memo. */
  void *const pending = &stack;
  bool ok = sub_stack_push(&stack, &n_stack, &cap_stack, (SubFrame){root, NULL, 0});

  while (ok && n_stack > 0) {
    SubFrame f = stack[--n_stack];
    PolyUOp *u = f.u;
    if (!u) {
      ok = false;
      break;
    }
    uint32_t h = poly_ptr_hash(u);

    if (f.stage == 0) {
      void *entry = poly_map_get(memo, h, u, poly_ptr_eq);
      if (entry) {
        ok = entry != pending;
        continue;
      }
      if (sub_map && !poly_map_try_set(memo, h, u, pending, poly_ptr_eq)) {
        ok = false;
        break;
      }

      PolyUOp *sub = sub_map ? poly_map_get(sub_map, h, u, poly_ptr_eq) : NULL;
      if (sub) {
        PolyUOp *cached = poly_map_get(memo, poly_ptr_hash(sub), sub, poly_ptr_eq);
        if (cached) {
          ok = cached != pending && poly_map_try_set(memo, h, u, cached, poly_ptr_eq);
          continue;
        }
        ok = sub_stack_push(&stack, &n_stack, &cap_stack, (SubFrame){u, sub, 2}) &&
             sub_stack_push(&stack, &n_stack, &cap_stack, (SubFrame){sub, NULL, 0});
        continue;
      }

      ok = sub_stack_push(&stack, &n_stack, &cap_stack, (SubFrame){u, NULL, 1});
      int first_src = 0;
      if (!enter_calls && substitute_has_opaque_body(u)) {
        /* Pinned graph_rewrite installs replace[body] = body only when visiting
         * the CALL/FUNCTION node itself (not in a pre-pass), so an earlier
         * direct consumer of body still rewrites its own view while the body
         * inside CALL/FUNCTION and any later reads remain pinned. */
        PolyUOp *body = u->src[0];
        if (!poly_map_try_set(memo, poly_ptr_hash(body), body, body, poly_ptr_eq)) {
          ok = false;
          break;
        }
        first_src = 1;
      }
      for (int i = u->n_src - 1; ok && i >= first_src; i--) {
        PolyUOp *src = u->src[i];
        if (!src || poly_map_get(memo, poly_ptr_hash(src), src, poly_ptr_eq)) continue;
        ok = sub_stack_push(&stack, &n_stack, &cap_stack, (SubFrame){src, NULL, 0});
      }
      continue;
    }

    if (f.stage == 2) {
      PolyUOp *mapped =
          f.link ? poly_map_get(memo, poly_ptr_hash(f.link), f.link, poly_ptr_eq) : NULL;
      ok = mapped && mapped != pending && poly_map_try_set(memo, h, u, mapped, poly_ptr_eq);
      continue;
    }

    PolyUOp *src_buf[POLY_MAX_DIMS + 2];
    PolyUOp **new_srcs = src_buf;
    if ((size_t)u->n_src > sizeof(src_buf) / sizeof(src_buf[0])) {
      new_srcs = poly_compiler_malloc((size_t)u->n_src * sizeof(PolyUOp *));
      if (!new_srcs) {
        ok = false;
        break;
      }
    }

    bool changed = false;
    for (int i = 0; i < u->n_src; i++) {
      PolyUOp *src = u->src[i];
      PolyUOp *mapped = src ? poly_map_get(memo, poly_ptr_hash(src), src, poly_ptr_eq) : NULL;
      if (!mapped || mapped == pending) {
        if (new_srcs != src_buf) free(new_srcs);
        ok = false;
        break;
      }
      new_srcs[i] = mapped;
      if (mapped != src) changed = true;
    }
    if (!ok) break;

    PolyUOp *result = changed ? poly_uop_replace_src(ctx, u, new_srcs) : u;
    if (new_srcs != src_buf) free(new_srcs);
    if (!result) {
      ok = false;
      break;
    }
    /* Pinned unified_rewrite (walk=False) also matches the rebuilt parent. In
     * particular, restoring a child RANGE can restore a placeholder parent's
     * identity; walk_rewrite (walk=True) is strictly single-pass and must not
     * re-match rebuilt nodes against sub_map. */
    if (sub_map && result != u &&
        poly_map_get(sub_map, poly_ptr_hash(result), result, poly_ptr_eq)) {
      ok = sub_stack_push(&stack, &n_stack, &cap_stack, (SubFrame){u, result, 2}) &&
           sub_stack_push(&stack, &n_stack, &cap_stack, (SubFrame){result, NULL, 0});
      continue;
    }
    ok = poly_map_try_set(memo, h, u, result, poly_ptr_eq);
  }

  free(stack);
  return ok;
}

#ifdef POLY_TESTING
static _Thread_local int substitute_fail_after = -1;

void poly_uop_test_substitute_fail_after(int count) {
  substitute_fail_after = count;
}
#endif

int poly_uop_substitute_many_ex(
    PolyCtx *ctx,
    PolyUOp **roots,
    int n_roots,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    bool walk,
    bool enter_calls,
    PolyUOp **out
) {
  if (!ctx || n_roots < 0 || n < 0 || (n_roots > 0 && (!roots || !out)) ||
      (n > 0 && (!from || !to)))
    return -1;
  if (n_roots == 0) return 0;
  if (n == 0) {
    for (int i = 0; i < n_roots; i++) {
      if (!roots[i]) return -1;
      out[i] = roots[i];
    }
    return 0;
  }

#ifdef POLY_TESTING
  /* Exercise callers' error publication without exhausting the process heap. */
  if (substitute_fail_after >= 0 && substitute_fail_after-- == 0) return -1;
#endif
  /* A single BUFFER replaced by a leaf cannot recur in the replacement,
   * a literal shape or a rebuilt movement op. Rebuild short view chains
   * directly. Longer or branching graphs use the normal shared memo. */
  if (n_roots == 1 && n == 1 && from[0] && from[0]->op == POLY_OP_BUFFER && to[0] &&
      !to[0]->n_src && from[0] != to[0]) {
    PolyUOp *chain[8], *u = roots[0];
    int depth = 0;
    while (depth < 8 && poly_uop_literal_movement(u)) {
      chain[depth++] = u;
      u = u->src[0];
    }
    if (u == from[0]) {
      u = to[0];
      while (depth) {
        PolyUOp *view = chain[--depth];
        PolyUOp *src[] = {u, view->n_src > 1 ? view->src[1] : NULL};
        u = poly_uop_replace_src(ctx, view, src);
        if (!u) return -1;
      }
      out[0] = u;
      return 0;
    }
  }
  /* walk=True replacements are final. Seed the rewrite memo directly
   * so an exact match needs neither a traversal nor a second table. */
  PolyMap *sub_map = walk ? NULL : poly_map_try_new((size_t)n * 2 + 16);
  PolyMap *memo = poly_map_try_new((size_t)n * 2 + 32);
  PolyMap *bindings = walk ? memo : sub_map;
  int rc = -1;
  if (!bindings || !memo) goto cleanup;
  for (int i = 0; i < n; i++) {
    if (!from[i] || !to[i] || from[i] == to[i]) continue;
    if (!poly_map_try_set(bindings, poly_ptr_hash(from[i]), from[i], to[i], poly_ptr_eq))
      goto cleanup;
  }
  bool empty = poly_map_len(bindings) == 0;
  for (int i = 0; i < n_roots; i++) {
    PolyUOp *root = roots[i];
    if (!root) goto cleanup;
    if (!empty && !poly_map_get(memo, poly_ptr_hash(root), root, poly_ptr_eq) &&
        !substitute_iter(ctx, root, sub_map, memo, enter_calls))
      goto cleanup;
  }
  /* UOp.sink(*roots).substitute reads all sources after the ordered traversal.
   * A later opaque CALL can pin its body even if an earlier parent changed. */
  for (int i = 0; i < n_roots; i++) {
    out[i] = empty ? roots[i] : poly_map_get(memo, poly_ptr_hash(roots[i]), roots[i], poly_ptr_eq);
    if (!out[i]) goto cleanup;
  }
  rc = 0;
cleanup:
  poly_map_destroy(sub_map);
  poly_map_destroy(memo);
  return rc;
}

int poly_uop_substitute_many(
    PolyCtx *ctx,
    PolyUOp **roots,
    int n_roots,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    PolyUOp **out
) {
  return poly_uop_substitute_many_ex(ctx, roots, n_roots, from, to, n, false, false, out);
}

int poly_uop_substitute_many_walk(
    PolyCtx *ctx,
    PolyUOp **roots,
    int n_roots,
    PolyUOp **from,
    PolyUOp **to,
    int n,
    PolyUOp **out
) {
  return poly_uop_substitute_many_ex(ctx, roots, n_roots, from, to, n, true, false, out);
}

PolyUOp *poly_uop_substitute(PolyCtx *ctx, PolyUOp *root, PolyUOp **from, PolyUOp **to, int n) {
  if (!ctx || !root || n <= 0) return root;
  PolyUOp *result = root;
  if (poly_uop_substitute_many(ctx, &root, 1, from, to, n, &result) != 0) return root;
  return result;
}
