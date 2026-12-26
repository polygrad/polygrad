/*
 * frontend.c — FFI-friendly helpers for language bindings
 *
 * Thin wrappers around the core API that avoid passing PolyArg/PolyDType
 * across FFI boundaries. Execution uses graph/schedule entrypoints backed by
 * ctx->buffers; there is no separate runtime buffer-binding graph.
 */

#define _GNU_SOURCE
#include "frontend.h"
#include "uop/upat.h"
#include "bigint.h"
#include "ctx.h"
#include "engine/realize.h"
#include "nn/nn.h"
#include "model.h"
#include "tensor.h"
#include <string.h>
#include <limits.h>
#include <stdlib.h>

/* Like the optional context cleanup hooks, product exports do not force Model
 * into core-only links. Full builds resolve these to the linked definitions. */
#define POLY_EXTENSION_DECLARE_OPTIONAL
#include "frontend_exports.h"
#undef POLY_EXTENSION_DECLARE_OPTIONAL

PolyUOp *poly_uop_kernel_info(PolyCtx *ctx, PolyUOp *sink, bool has_opts) {
  if (!ctx || !sink || sink->op != POLY_OP_SINK) return NULL;
  PolyKernelInfo info = sink->arg.kind == POLY_ARG_KERNEL_INFO && sink->arg.kernel_info
                            ? *sink->arg.kernel_info
                            : (PolyKernelInfo){.name = "test"};
  info.has_opts_to_apply = has_opts;
  info.opts_to_apply = NULL;
  info.n_opts_to_apply = 0;
  return poly_uop_tagged_arg(
      ctx, sink->op, sink->dtype, sink->src, sink->n_src, poly_arg_kernel_info(&info), sink->tag,
      sink->tag_arg
  );
}

PolyUOp *poly_uop_kernel_opt(
    PolyCtx *ctx,
    PolyUOp *sink,
    int op,
    bool has_axis,
    int axis,
    int arg_kind,
    const int64_t *args,
    int n_args
) {
  if (!ctx || !sink || sink->op != POLY_OP_SINK || sink->arg.kind != POLY_ARG_KERNEL_INFO ||
      !sink->arg.kernel_info || op < POLY_OPT_TC || op > POLY_OPT_SWAP ||
      arg_kind < POLY_OPT_ARG_NONE || arg_kind > POLY_OPT_ARG_INT_TUPLE || n_args < 0 ||
      (n_args && !args) || (arg_kind == POLY_OPT_ARG_NONE && n_args) ||
      (arg_kind == POLY_OPT_ARG_INT && n_args != 1))
    return NULL;
  PolyKernelInfo info = *sink->arg.kernel_info;
  if (info.n_opts_to_apply < 0 || info.n_opts_to_apply == INT_MAX) return NULL;
  PolyOpt *opts = malloc(((size_t)info.n_opts_to_apply + 1) * sizeof(*opts));
  if (!opts) return NULL;
  if (info.n_opts_to_apply)
    memcpy(opts, info.opts_to_apply, (size_t)info.n_opts_to_apply * sizeof(*opts));
  opts[info.n_opts_to_apply++] = (PolyOpt
  ){.op = (PolyOptOps)op,
    .has_axis = has_axis,
    .axis = axis,
    .arg_kind = (PolyOptArgKind)arg_kind,
    .arg = n_args ? args[0] : 0,
    .arg_tuple = arg_kind == POLY_OPT_ARG_INT_TUPLE ? args : NULL,
    .n_arg_tuple = arg_kind == POLY_OPT_ARG_INT_TUPLE ? n_args : 0};
  info.opts_to_apply = opts;
  info.has_opts_to_apply = true;
  PolyUOp *out = poly_uop_tagged_arg(
      ctx, sink->op, sink->dtype, sink->src, sink->n_src, poly_arg_kernel_info(&info), sink->tag,
      sink->tag_arg
  );
  free(opts);
  return out;
}

int poly_extension_abi_version(void) {
  return POLYGRAD_EXTENSION_ABI_VERSION;
}
int poly_extension_supports_abi(int version) {
  return version == 1 || version == 2;
}

PolyProc poly_get_proc_address(const char *name) {
  if (!name) return NULL;
#define POLY_EXTENSION_SYMBOL(symbol)                                                              \
  if (!strcmp(name, #symbol)) return (PolyProc)symbol;
#include "frontend_exports.h"
#undef POLY_EXTENSION_SYMBOL
  return NULL;
}

/* Current Tinygrad UOp.new_buffer always records a concrete device.  FFI
 * constructors without a device argument use the context/default device. */
static PolyDevice frontend_buffer_device(PolyCtx *ctx) {
  PolyDevice device = poly_ctx_get_preferred_device(ctx);
  return poly_device_can_execute(device) ? device : poly_device_default();
}

/* C argument adaptation for current Tinygrad UOp.new_buffer. */
static PolyUOp *frontend_new_buffer(
    PolyCtx *ctx,
    PolyDType dtype,
    int64_t size,
    PolyDevice device
) {
  if (device == POLY_DEVICE_AUTO) device = frontend_buffer_device(ctx);
  PolyUOp *device_uop = poly_device_uop(ctx, device);
  return device_uop
             ? poly_uop_new_buffer(ctx, device_uop, size, dtype, poly_ctx_next_unique_id(ctx))
             : NULL;
}

PolyUOp *poly_uop_buffer_by_id(PolyCtx *ctx, int dtype_id, int64_t size) {
  PolyDType dt;
  if (!poly_dtype_by_id(dtype_id, &dt)) return NULL;
  return frontend_new_buffer(ctx, dt, size, POLY_DEVICE_AUTO);
}

PolyUOp *poly_uop_buffer_on_device_by_id(PolyCtx *ctx, int dtype_id, int64_t size, int device_id) {
  PolyDType dt;
  if (!poly_dtype_by_id(dtype_id, &dt)) return NULL;
  PolyDevice device = (PolyDevice)device_id;
  if (!poly_device_can_execute(device)) return NULL;
  return frontend_new_buffer(ctx, dt, size, device);
}

PolyUOp *poly_uop_buffer_f32(PolyCtx *ctx, int64_t size) {
  return frontend_new_buffer(ctx, POLY_FLOAT32, size, POLY_DEVICE_AUTO);
}

PolyUOp *poly_uop_buffer_f64(PolyCtx *ctx, int64_t size) {
  return frontend_new_buffer(ctx, POLY_FLOAT64, size, POLY_DEVICE_AUTO);
}

PolyUOp *poly_uop_const_int_decimal(PolyCtx *ctx, const char *value) {
  PolyInt integer = {0};
  if (!ctx || !value || !poly_int_from_decimal(&integer, value)) {
    poly_int_free(&integer);
    return NULL;
  }
  PolyUOp *out = poly_uop(ctx, POLY_OP_CONST, POLY_WEAKINT, NULL, 0, poly_int_as_arg(&integer));
  poly_int_free(&integer);
  return out;
}

PolyUOp *poly_uop_variable_by_id(
    PolyCtx *ctx,
    const char *name,
    PolyUOp *min_val,
    PolyUOp *max_val,
    int dtype_id,
    int64_t multiple_of,
    bool param
) {
  PolyDType dtype;
  if (!min_val || !max_val || min_val->op != POLY_OP_CONST || max_val->op != POLY_OP_CONST ||
      !poly_dtype_by_id(dtype_id, &dtype))
    return NULL;
  return poly_uop_variable(ctx, name, min_val->arg, max_val->arg, dtype, multiple_of, param);
}

int64_t poly_tensor_static_dim(PolyCtx *ctx, PolyTensor *tensor, int axis) {
  if (!ctx || !tensor || tensor->owner_ctx != ctx || axis < 0) return -1;
  PolyUOp *u = poly_tensor_uop_physical(tensor);
  if (!u || axis >= poly_uop_ndim(ctx, u)) return -1;
  PolyUOp *dim = poly_uop_shape_dim(ctx, u, axis);
  if (!dim) return -1;
  int64_t lo, hi;
  poly_uop_minmax(ctx, dim, &lo, &hi);
  return lo >= 0 && lo == hi ? lo : -1;
}

PolyTensor *poly_tensor_masked_select_int(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *mask,
    int64_t size,
    bool fixed,
    int64_t fill
) {
  return poly_tensor_masked_select(ctx, x, mask, size, fixed, poly_arg_int(fill));
}

PolyTensor *poly_tensor_masked_select_float(
    PolyCtx *ctx,
    PolyTensor *x,
    PolyTensor *mask,
    int64_t size,
    bool fixed,
    double fill
) {
  return poly_tensor_masked_select(ctx, x, mask, size, fixed, poly_arg_float(fill));
}

PolyTensor *poly_tensor_nonzero_int(
    PolyCtx *ctx,
    PolyTensor *x,
    int64_t size,
    bool fixed,
    int64_t fill
) {
  return poly_tensor_nonzero(ctx, x, size, fixed, poly_arg_int(fill));
}

PolyTensor *poly_tensor_nonzero_float(
    PolyCtx *ctx,
    PolyTensor *x,
    int64_t size,
    bool fixed,
    double fill
) {
  return poly_tensor_nonzero(ctx, x, size, fixed, poly_arg_float(fill));
}

PolyTensor *poly_tensor_from_blob_by_id(
    PolyCtx *ctx,
    void *ptr,
    int dtype_id,
    const int64_t *dims,
    int ndim
) {
  PolyDType dt;
  if (!poly_dtype_by_id(dtype_id, &dt)) return NULL;
  return poly_tensor_from_blob(ctx, ptr, dt, dims, ndim);
}

PolyTensor *poly_tensor_empty_by_id(
    PolyCtx *ctx,
    int dtype_id,
    const int64_t *dims,
    int ndim,
    int device_id
) {
  PolyDType dt;
  if (!poly_dtype_by_id(dtype_id, &dt)) return NULL;
  return poly_tensor_alloc(ctx, dt, dims, ndim, (PolyDevice)device_id);
}

PolyTensor *poly_tensor_empty_uop_by_id(
    PolyCtx *ctx,
    int dtype_id,
    PolyUOp **dims,
    int ndim,
    int device_id
) {
  PolyDType dt;
  if (!poly_dtype_by_id(dtype_id, &dt)) return NULL;
  return poly_tensor_empty_uop(ctx, dt, dims, ndim, (PolyDevice)device_id);
}

PolyTensor *poly_tensor_empty_uop_name_by_id(
    PolyCtx *ctx,
    int dtype_id,
    PolyUOp **dims,
    int ndim,
    const char *device
) {
  PolyDType dt;
  if (!poly_dtype_by_id(dtype_id, &dt)) return NULL;
  return poly_tensor_empty_uop_name(ctx, dt, dims, ndim, device);
}

PolyTensor *poly_tensor_from_host_by_id(
    PolyCtx *ctx,
    void *ptr,
    size_t nbytes,
    int dtype_id,
    const int64_t *dims,
    int ndim
) {
  PolyDType dt;
  if (!poly_dtype_by_id(dtype_id, &dt)) return NULL;
  return poly_tensor_from_host(ctx, ptr, nbytes, dt, dims, ndim);
}

PolyTensor *poly_tensor_const_int_by_id(PolyCtx *ctx, int64_t value, int dtype_id, int device_id) {
  PolyUOp *value_uop = poly_uop_const_int_by_id(ctx, value, dtype_id);
  if (!value_uop) return NULL;
  return poly_tensor_create_with_roots(
      ctx, value_uop, value_uop, POLY_TENSOR_VALUE, (PolyDevice)device_id
  );
}

PolyTensor *poly_tensor_const_uint_by_id(
    PolyCtx *ctx,
    uint64_t value,
    int dtype_id,
    int device_id
) {
  PolyUOp *uop = poly_uop_const_uint_by_id(ctx, value, dtype_id);
  return uop ? poly_tensor_create_with_roots(
                   ctx, uop, uop, POLY_TENSOR_VALUE, (PolyDevice)device_id
               )
             : NULL;
}

PolyTensor *poly_tensor_const_float_by_id(PolyCtx *ctx, double value, int dtype_id, int device_id) {
  PolyUOp *value_uop = poly_uop_const_float_by_id(ctx, value, dtype_id);
  if (!value_uop) return NULL;
  return poly_tensor_create_with_roots(
      ctx, value_uop, value_uop, POLY_TENSOR_VALUE, (PolyDevice)device_id
  );
}

PolyTensor *poly_tensor_full_int_by_id(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    int64_t value,
    int dtype_id,
    int device_id,
    bool dtype_explicit,
    bool buffer
) {
  PolyUOp *value_uop = poly_uop_full_int_by_id(ctx, dims, ndim, value, dtype_id);
  return poly_tensor_full_from_value(
      ctx, value_uop, dims, ndim, (PolyDevice)device_id, value_uop ? value_uop->dtype : POLY_VOID,
      dtype_explicit, buffer
  );
}

PolyTensor *poly_tensor_full_uint_by_id(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    uint64_t value,
    int dtype_id,
    int device_id,
    bool dtype_explicit,
    bool buffer
) {
  PolyUOp *uop = poly_uop_full_uint_by_id(ctx, dims, ndim, value, dtype_id);
  return poly_tensor_full_from_value(
      ctx, uop, dims, ndim, (PolyDevice)device_id, uop ? uop->dtype : POLY_VOID, dtype_explicit,
      buffer
  );
}

PolyTensor *poly_tensor_full_invalid_by_id(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    int dtype_id,
    int device_id,
    bool buffer
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  PolyUOp *value = poly_uop_full_invalid_by_id(ctx, dims, ndim, dtype_id);
  return poly_tensor_full_from_value(
      ctx, value, dims, ndim, (PolyDevice)device_id, dtype, true, buffer
  );
}

PolyTensor *poly_tensor_full_float_by_id(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    double value,
    int dtype_id,
    int device_id,
    bool dtype_explicit,
    bool buffer
) {
  PolyUOp *value_uop = poly_uop_full_float_by_id(ctx, dims, ndim, value, dtype_id);
  return poly_tensor_full_from_value(
      ctx, value_uop, dims, ndim, (PolyDevice)device_id, value_uop ? value_uop->dtype : POLY_VOID,
      dtype_explicit, buffer
  );
}

PolyTensor *poly_tensor_arange_int_by_id(
    PolyCtx *ctx,
    int64_t start,
    int64_t stop,
    int64_t step,
    int dtype_id,
    int device_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_tensor_arange_int(ctx, start, stop, step, dtype, (PolyDevice)device_id)
             : NULL;
}

PolyTensor *poly_tensor_arange_float_by_id(
    PolyCtx *ctx,
    double start,
    double stop,
    double step,
    int dtype_id,
    int device_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_tensor_arange_float(ctx, start, stop, step, dtype, (PolyDevice)device_id)
             : NULL;
}

PolyTensor *poly_tensor_linspace_by_id(
    PolyCtx *ctx,
    double start,
    double stop,
    int64_t steps,
    int dtype_id,
    int device_id
) {
  PolyUOp *value_uop = poly_uop_linspace_by_id(ctx, start, stop, steps, dtype_id);
  if (!value_uop) return NULL;
  return poly_tensor_create_with_roots(
      ctx, value_uop, value_uop, POLY_TENSOR_VALUE, (PolyDevice)device_id
  );
}

PolyTensor *poly_tensor_eye_by_id(PolyCtx *ctx, int64_t n, int64_t m, int dtype_id, int device_id) {
  PolyUOp *value_uop = poly_uop_eye_by_id(ctx, n, m, dtype_id);
  if (!value_uop) return NULL;
  return poly_tensor_create_with_roots(
      ctx, value_uop, value_uop, POLY_TENSOR_VALUE, (PolyDevice)device_id
  );
}

/* Type-erased inspection of one immutable UOp. All pointer results are
 * borrowed from the node and must be copied before releasing its owner.
 * Fields 1 and 2 expose a variable's exact bounds through the same scalar
 * conversion as CONST. Field 3 carries the parameter storage metadata.
 * No PolyArg union layout crosses the FFI. */
const char *poly_uop_read_arg(
    PolyUOp *u,
    int field,
    int64_t *a,
    int64_t *b,
    double *f,
    const void **data
) {
  if (!u || !a || !b || !f || !data) return NULL;
  const PolyArg *arg = &u->arg;
  *a = *b = 0;
  *f = 0;
  *data = NULL;
  if (field) {
    if (arg->kind != POLY_ARG_PARAM || !arg->param || field < 1 || field > 3) return NULL;
    if (field == 3) {
      *a = arg->param->addrspace;
      *b = arg->param->has_axis ? arg->param->axis : -1;
      *data = arg->param->device;
      *f = arg->param->bind_on_realize;
      return arg->param->volatile_ ? "volatile" : "storage";
    }
    if (!arg->param->has_minmax) return "none";
    arg = field == 1 ? &arg->param->min_val : &arg->param->max_val;
  }
  switch (arg->kind) {
  case POLY_ARG_NONE:
    return "none";
  case POLY_ARG_INVALID:
    return "invalid";
  case POLY_ARG_INT:
    *a = arg->i;
    return "int";
  case POLY_ARG_BOOL:
    *a = arg->b;
    return "bool";
  case POLY_ARG_FLOAT:
    *f = arg->f;
    return "float";
  case POLY_ARG_BIGINT:
    *a = arg->bigint.n_limbs;
    *b = arg->bigint.sign;
    *data = arg->bigint.limbs;
    return "bigint";
  case POLY_ARG_STRING:
    *data = arg->str;
    return "str";
  case POLY_ARG_INT_TUPLE:
    *a = arg->int_tuple.n;
    *data = arg->int_tuple.vals;
    return "ints";
  case POLY_ARG_DTYPE:
    return "dtype";
  case POLY_ARG_OPS:
    *a = arg->ops;
    return "op";
  case POLY_ARG_REDUCE:
    *a = arg->reduce.op;
    *b = arg->reduce.num_axes;
    return "reduce";
  case POLY_ARG_RANGE:
    if (arg->range.n_extra) return NULL;
    *a = arg->range.axis_id;
    *b = arg->range.axis_type;
    return "range";
  case POLY_ARG_BUFFERIZE_OPTS:
    *a = arg->bufferize_opts.addrspace;
    *f = arg->bufferize_opts.removable;
    if (arg->bufferize_opts.device_is_tuple) {
      *b = arg->bufferize_opts.n_devices;
      *data = arg->bufferize_opts.devices;
      return "stage_tuple";
    }
    if (arg->bufferize_opts.device_is_int) {
      *b = arg->bufferize_opts.device_int;
      return "stage_int";
    }
    *data = arg->bufferize_opts.device;
    return "stage";
  case POLY_ARG_PARAM:
    if (!arg->param || arg->param->device_is_tuple) return NULL;
    *a = arg->param->slot;
    *b = arg->param->has_multiple_of ? arg->param->multiple_of : 0;
    *data = arg->param->name;
    return "param";
  default:
    return NULL;
  }
}

PolyUOp *poly_uop_simplify(PolyCtx *ctx, PolyUOp *u) {
  return ctx && u && poly_ctx_owns_ptr(ctx, u) ? poly_graph_rewrite(ctx, u, poly_symbolic()) : NULL;
}

int poly_uop_alu_arity(int op) {
  if (op < 0 || op >= POLY_OP_COUNT) return 0;
  if (op == POLY_OP_STAGE || poly_opset_has(POLY_GROUP_UNARY, op)) return 1;
  if (poly_opset_has(POLY_GROUP_BINARY, op)) return 2;
  if (poly_opset_has(POLY_GROUP_TERNARY, op)) return 3;
  return 0;
}

int poly_uop_op(PolyUOp *u) {
  return u ? (int)u->op : 0;
}

int poly_uop_dtype_id(PolyCtx *ctx, PolyUOp *u) {
  (void)ctx;
  return u ? poly_dtype_id(u->dtype) : 0;
}

int poly_uop_commit_dtype_id(PolyCtx *ctx, PolyUOp *u, int default_int_id) {
  PolyDType dt = POLY_VOID;
  if (!ctx || !u || (default_int_id >= 0 && !poly_dtype_by_id(default_int_id, &dt))) return -1;
  return poly_dtype_id(poly_uop_commit_dtype(ctx, u, dt));
}

int poly_commit_int_id(int64_t lo, int64_t hi, int default_int_id) {
  PolyDType dt = POLY_VOID;
  if (default_int_id >= 0 && !poly_dtype_by_id(default_int_id, &dt)) return -1;
  return poly_dtype_id(poly_commit_int(lo, hi, dt));
}

int poly_uop_n_src(PolyUOp *u) {
  return u ? u->n_src : 0;
}

PolyUOp *poly_uop_src(PolyUOp *u, int idx) {
  if (!u || idx < 0 || idx >= u->n_src) return NULL;
  return u->src[idx];
}

uint32_t poly_uop_call_grad_fxn_key(PolyUOp *u) {
  if (!u || (u->op != POLY_OP_CALL && u->op != POLY_OP_FUNCTION) ||
      u->arg.kind != POLY_ARG_CALL_INFO || !u->arg.call_info)
    return 0;
  return u->arg.call_info->grad_fxn_key;
}

PolyUOp *poly_uop_cast_by_id(PolyCtx *ctx, PolyUOp *x, int dtype_id) {
  PolyDType target;
  return poly_dtype_by_id(dtype_id, &target) ? poly_uop_cast(ctx, x, target) : NULL;
}

PolyUOp *poly_uop_ccast_by_id(PolyCtx *ctx, PolyUOp *x, int dtype_id) {
  PolyDType target;
  return poly_dtype_by_id(dtype_id, &target) ? poly_uop_ccast(ctx, x, target) : NULL;
}

PolyUOp *poly_uop_cconst_by_id(PolyCtx *ctx, PolyUOp *x, int dtype_id) {
  PolyDType target;
  return poly_dtype_by_id(dtype_id, &target) ? poly_uop_cconst(ctx, x, target) : NULL;
}

PolyUOp *poly_uop_bitcast_by_id(PolyCtx *ctx, PolyUOp *x, int dtype_id) {
  PolyDType target;
  if (!ctx || !x || !poly_dtype_by_id(dtype_id, &target)) return NULL;
  return poly_uop_bitcast(ctx, x, target);
}

PolyUOp *poly_uop_range_expr_by_id(PolyCtx *ctx, PolyUOp *bound, int64_t axis_id, int axis_type) {
  return poly_uop_range_expr(ctx, bound, axis_id, (PolyAxisType)axis_type);
}

PolyUOp *poly_uop_range_by_id(PolyCtx *ctx, int64_t bound, int64_t axis_id, int axis_type) {
  return axis_type >= POLY_AXIS_DEVICE && axis_type <= POLY_AXIS_LOOP
             ? poly_uop_range(ctx, bound, axis_id, (PolyAxisType)axis_type)
             : NULL;
}

/* Dtype-ID conversion only. Scalar conversion belongs to UOp.const. */
PolyUOp *poly_uop_const_int_by_id(PolyCtx *ctx, int64_t value, int dtype_id) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype) ? poly_uop_const_int_dtype(ctx, value, dtype) : NULL;
}

PolyUOp *poly_uop_const_uint_by_id(PolyCtx *ctx, uint64_t value, int dtype_id) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype) ? poly_uop_const_uint_dtype(ctx, value, dtype) : NULL;
}

PolyUOp *poly_uop_const_float_by_id(PolyCtx *ctx, double value, int dtype_id) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype) ? poly_uop_const_float_dtype(ctx, value, dtype) : NULL;
}

PolyUOp *poly_uop_full_int_by_id(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    int64_t fill_value,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_uop_full_int_dtype(ctx, shape, ndim, fill_value, dtype)
             : NULL;
}

PolyUOp *poly_uop_full_uint_by_id(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    uint64_t value,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_uop_full_uint_dtype(ctx, shape, ndim, value, dtype)
             : NULL;
}

PolyUOp *poly_uop_full_float_by_id(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    double fill_value,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_uop_full_float_dtype(ctx, shape, ndim, fill_value, dtype)
             : NULL;
}

PolyUOp *poly_uop_full_invalid_by_id(PolyCtx *ctx, const int64_t *shape, int ndim, int dtype_id) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype) ? poly_uop_full_invalid_dtype(ctx, shape, ndim, dtype)
                                            : NULL;
}

PolyUOp *poly_uop_arange_int_by_id(
    PolyCtx *ctx,
    int64_t start,
    int64_t stop,
    int64_t step,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_uop_arange_int_dtype(ctx, start, stop, step, dtype)
             : NULL;
}

PolyUOp *poly_uop_arange_float_by_id(
    PolyCtx *ctx,
    double start,
    double stop,
    double step,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_uop_arange_float_dtype(ctx, start, stop, step, dtype)
             : NULL;
}

PolyUOp *poly_uop_linspace_by_id(
    PolyCtx *ctx,
    double start,
    double stop,
    int64_t steps,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype)
             ? poly_uop_linspace_dtype(ctx, start, stop, steps, dtype)
             : NULL;
}

PolyUOp *poly_uop_eye_by_id(PolyCtx *ctx, int64_t n, int64_t m, int dtype_id) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype) ? poly_uop_eye_dtype(ctx, n, m, dtype) : NULL;
}

PolyUOp *poly_uop_rand_by_id(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    uint64_t seed,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype) ? poly_uop_rand_dtype(ctx, shape, ndim, seed, dtype)
                                            : NULL;
}

PolyUOp *poly_uop_randn_by_id(
    PolyCtx *ctx,
    const int64_t *shape,
    int ndim,
    uint64_t seed,
    int dtype_id
) {
  PolyDType dtype;
  return poly_dtype_by_id(dtype_id, &dtype) ? poly_uop_randn_dtype(ctx, shape, ndim, seed, dtype)
                                            : NULL;
}

int poly_can_run_op(
    PolyCtx *ctx,
    int device_id,
    const char *op,
    int dtype_id,
    const int64_t *shape,
    int n_shape
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return -1;
  return poly_can_compile_op(ctx, (PolyDevice)device_id, op, dtype, shape, n_shape);
}

PolyTensor *poly_tensor_const_like_int_by_id(
    PolyCtx *ctx,
    PolyTensor *ref,
    int64_t value,
    int dtype_id
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_const_like_dtype(ctx, ref, poly_arg_int(value), &dtype);
}

PolyTensor *poly_tensor_const_like_float_by_id(
    PolyCtx *ctx,
    PolyTensor *ref,
    double value,
    int dtype_id
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_const_like_dtype(ctx, ref, poly_arg_float(value), &dtype);
}

PolyTensor *poly_tensor_einsum_dtype_by_id(
    PolyCtx *ctx,
    const char *formula,
    PolyTensor **tensors,
    int n_tensors,
    int dtype_id
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_einsum_dtype(ctx, formula, tensors, n_tensors, &dtype);
}

PolyTensor *poly_tensor_sum_dtype_by_id(
    PolyCtx *ctx,
    PolyTensor *src,
    int64_t *axes,
    int n_axes,
    bool keepdim,
    int dtype_id
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_sum_dtype(ctx, src, axes, n_axes, keepdim, &dtype);
}

PolyTensor *poly_tensor_softmax_dtype_by_id(
    PolyCtx *ctx,
    PolyTensor *src,
    int axis,
    int dtype_id,
    bool logarithmic
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_softmax_dtype(ctx, src, axis, &dtype, logarithmic);
}

PolyTensor *poly_tensor_dot_dtype_by_id(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    int dtype_id
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_dot_dtype(ctx, src, weight, &dtype);
}

PolyTensor *poly_tensor_conv2d_dtype_by_id(
    PolyCtx *ctx,
    PolyTensor *src,
    PolyTensor *weight,
    PolyTensor *bias,
    int groups,
    const int64_t *stride,
    const int64_t *dilation,
    const int64_t *padding,
    int n_padding,
    int dtype_id
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_conv2d_dtype(
      ctx, src, weight, bias, groups, stride, dilation, padding, n_padding, &dtype
  );
}

PolyTensor *poly_tensor_cast_by_id(PolyCtx *ctx, PolyTensor *src, int dtype_id) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_cast(ctx, src, dtype);
}

PolyTensor *poly_tensor_bitcast_by_id(PolyCtx *ctx, PolyTensor *src, int dtype_id) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_bitcast(ctx, src, dtype);
}

PolyTensor *poly_tensor_rand_by_id(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    int dtype_id,
    PolyDevice device,
    int contiguous
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_rand(ctx, dims, ndim, dtype, device, contiguous);
}

PolyTensor *poly_tensor_randn_by_id(
    PolyCtx *ctx,
    const int64_t *dims,
    int ndim,
    int dtype_id,
    PolyDevice device
) {
  PolyDType dtype;
  if (!poly_dtype_by_id(dtype_id, &dtype)) return NULL;
  return poly_tensor_randn(ctx, dims, ndim, dtype, device);
}
