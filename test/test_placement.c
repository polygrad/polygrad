/* test_placement.c -- explicit aggregate logical placement. */

#include "test_harness.h"
#include "../src/engine/realize.h"
#include "../src/frontend.h"
#include "../src/placer.h"
#include "../src/polygrad.h"
#include "../src/tensor.h"

static PolyUOp *placement_buffer(PolyCtx *ctx, int64_t n, PolyDevice device) {
  return device == POLY_DEVICE_AUTO ? poly_test_logical_buffer(ctx, POLY_FLOAT32, n)
                                    : poly_test_buffer_on_device(ctx, POLY_FLOAT32, n, device);
}

static PolyUOp *placement_binding_on_device(PolyCtx *ctx, PolyUOp *logical, PolyDevice device) {
  if (!logical || logical->op != POLY_OP_BUFFER || logical->n_src != 1 || !logical->src[0] ||
      logical->src[0]->op != POLY_OP_UNIQUE || logical->arg.kind != POLY_ARG_INT ||
      logical->src[0]->arg.kind != POLY_ARG_INT)
    return NULL;
  return poly_uop_new_buffer(
      ctx, poly_device_uop(ctx, device), logical->arg.i, logical->dtype, logical->src[0]->arg.i
  );
}

TEST(placement, bounded_views_preserve_launch_metadata_and_store_shape) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *logical = placement_buffer(ctx, 32, POLY_DEVICE_AUTO);
  PolyUOp *physical = placement_buffer(ctx, 32, POLY_DEVICE_INTERP);
  PolyUOp *var = poly_uop_variable(
      ctx, "placement_n", poly_arg_int(1), poly_arg_int(32), POLY_WEAKINT, 1, false
  );
  PolyUOp *dim = poly_uop_bind(ctx, var, 17), *zero = poly_uop_const_int(ctx, 0);
  PolyUOp *view = poly_uop_shrink_symbolic(ctx, logical, &zero, &dim, 1);
  PolyUOp *root = poly_uop_sink1(ctx, poly_uop_store_val(ctx, view, poly_uop_add(ctx, view, view)));
  PolyUOp *placed = NULL;
  ASSERT_EQ(poly_place_roots(ctx, &root, 1, &logical, &physical, 1, &placed), 0);
  ASSERT_NOT_NULL(placed);
  ASSERT_EQ(placed->src[0]->op, POLY_OP_STORE);
  ASSERT_EQ(placed->src[0]->src[0]->op, POLY_OP_SHRINK);
  ASSERT_EQ(poly_uop_base(placed->src[0]->src[0]), physical);
  ASSERT_EQ(poly_uop_shape_dim(ctx, placed->src[0]->src[0], 0), dim);
  /* A naked scalar STORE is not a bound-variable metadata node. */
  PolyUOp *invalid = poly_uop_store_val(ctx, var, poly_uop_const_int(ctx, 3));
  PolyUOp *sentinel = placed;
  ASSERT_EQ(poly_place_roots(ctx, &invalid, 1, &logical, &physical, 1, &placed), -1);
  ASSERT_EQ(placed, sentinel);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, function_accepts_flat_storage_for_matrix_argument) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = placement_buffer(ctx, 6, POLY_DEVICE_AUTO);
  PolyUOp *device_buf = placement_buffer(ctx, 6, POLY_DEVICE_INTERP);
  PolyUOp *x = poly_uop_reshape(ctx, buf, (int64_t[]){2, 3}, 2);
  PolyUOp *param = poly_uop_param(ctx, 0, x);
  ASSERT_INT_EQ(poly_uop_ndim(ctx, poly_uop_base(param)), 1);
  PolyCallInfo info = {.name = "portable", .precompile = true};
  PolyUOp *body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, param, poly_arg_none());
  PolyUOp *fn = poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, x, poly_arg_call_info(&info));
  PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, fn, poly_arg_int(0));
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, x, out)), *placed = NULL;
  ASSERT_INT_EQ(poly_place_roots(ctx, &sink, 1, &buf, &device_buf, 1, &placed), 0);
  ASSERT_NOT_NULL(placed);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, model_function_admits_only_closed_value_bodies) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *x = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *device_x = placement_buffer(ctx, 4, POLY_DEVICE_INTERP);
  PolyUOp *other = placement_buffer(ctx, 3, POLY_DEVICE_AUTO);
  PolyUOp *param = poly_uop_param(ctx, 0, x);
  PolyCallInfo inner_info = {.name = "inner", .precompile = true};
  PolyUOp *inner_body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, param, poly_arg_none());
  PolyUOp *inner = poly_uop2(
      ctx, POLY_OP_FUNCTION, POLY_VOID, inner_body, param, poly_arg_call_info(&inner_info)
  );
  PolyUOp *cases[] = {
      poly_uop_mul(ctx, param, param),
      poly_uop_add(ctx, param, x), /* Even an outer binding cannot be captured. */
      poly_uop_param(ctx, 1, x),
      poly_uop_param(ctx, 0, device_x),
      poly_uop_param(ctx, 0, other),
      param,
      poly_uop1(ctx, POLY_OP_GETTUPLE, param->dtype, inner, poly_arg_int(0)),
      poly_uop_after(ctx, param, poly_uop_store_val(ctx, param, param))};
  for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
    ASSERT_NOT_NULL(cases[i]);
    PolyCallInfo info = {.name = "portable", .precompile = true, .has_aux = i == 5};
    PolyUOp *body = poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, cases[i], poly_arg_none());
    PolyUOp *fn = poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, x, poly_arg_call_info(&info));
    PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, x->dtype, fn, poly_arg_int(0));
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, x, out));
    PolyUOp *placed = x;
    ASSERT_INT_EQ(poly_place_roots(ctx, &sink, 1, &x, &device_x, 1, &placed), i == 0 ? 0 : -1);
    if (i != 0) ASSERT_PTR_EQ(placed, x);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, model_preserves_multiple_function_results) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *from[3], *to[3];
  for (int i = 0; i < 3; i++) {
    from[i] = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
    to[i] = placement_buffer(ctx, 4, POLY_DEVICE_INTERP);
  }
  PolyUOp *p = poly_uop_param(ctx, 0, from[0]);
  PolyUOp *body = poly_uop2(
      ctx, POLY_OP_TUPLE, POLY_VOID, poly_uop_mul(ctx, p, p), poly_uop_add(ctx, p, p),
      poly_arg_none()
  );
  PolyCallInfo info = {.name = "pair", .precompile = true};
  PolyUOp *fn =
      poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, from[0], poly_arg_call_info(&info));
  PolyUOp *stores[2];
  for (int i = 0; i < 2; i++) {
    PolyUOp *out = poly_uop1(ctx, POLY_OP_GETTUPLE, p->dtype, fn, poly_arg_int(i));
    stores[i] = poly_uop_store_val(ctx, from[1 + i], out);
  }
  PolyUOp *root = poly_uop_sink(ctx, stores, 2), *placed = NULL;
  ASSERT_INT_EQ(poly_place_roots(ctx, &root, 1, from, to, 3, &placed), 0);
  ASSERT_NOT_NULL(placed);
  for (int i = 0; i < 2; i++) {
    PolyUOp *out = placed->src[i]->src[1];
    ASSERT_INT_EQ(out->op, POLY_OP_GETTUPLE);
    ASSERT_INT_EQ(out->arg.i, i);
    ASSERT_PTR_EQ(out->src[0]->src[0], body);
    ASSERT_PTR_EQ(out->src[0]->src[1], to[0]);
  }
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, model_preserves_precompiled_function_boundaries) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *from[] = {
      placement_buffer(ctx, 4, POLY_DEVICE_AUTO), placement_buffer(ctx, 4, POLY_DEVICE_AUTO)};
  PolyUOp *to[] = {
      placement_buffer(ctx, 4, POLY_DEVICE_INTERP), placement_buffer(ctx, 4, POLY_DEVICE_INTERP)};
  PolyUOp *p = poly_uop_param(ctx, 0, from[0]);
  PolyUOp *body =
      poly_uop1(ctx, POLY_OP_TUPLE, POLY_VOID, poly_uop_mul(ctx, p, p), poly_arg_none());
  PolyCallInfo info = {.name = "square", .precompile = true};
  PolyUOp *value = from[0];
  for (int i = 0; i < 3; i++) {
    PolyUOp *fn =
        poly_uop2(ctx, POLY_OP_FUNCTION, POLY_VOID, body, value, poly_arg_call_info(&info));
    value = poly_uop1(ctx, POLY_OP_GETTUPLE, p->dtype, fn, poly_arg_int(0));
  }
  PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, from[1], value));
  PolyUOp *placed = NULL;
  ASSERT_INT_EQ(poly_place_roots(ctx, &sink, 1, from, to, 2, &placed), 0);
  PolyVarBinding *bindings = NULL;
  int n = 0;
  PolyUOp *linear = poly_linear_effect_sink(ctx, placed, &bindings, &n);
  free(bindings);
  ASSERT_NOT_NULL(linear);
  /* Inlining would fuse the three multiplications into a single kernel. */
  ASSERT_TRUE(linear->n_src >= 3);
  ASSERT_TRUE(poly_uop_reachable(ctx, linear, to[1]));
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, logical_bindings_reproduce_eager_value_and_instance_sink) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *logical_in = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *logical_out = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *physical_in = placement_buffer(ctx, 4, POLY_DEVICE_INTERP);
  PolyUOp *physical_out = placement_buffer(ctx, 4, POLY_DEVICE_INTERP);
  ASSERT_NOT_NULL(logical_in);
  ASSERT_NOT_NULL(logical_out);
  ASSERT_NOT_NULL(physical_in);
  ASSERT_NOT_NULL(physical_out);

  PolyUOp *logical_value = poly_uop_add(ctx, logical_in, logical_in);
  int64_t shape[2] = {2, 2};
  logical_value = poly_uop_reshape(ctx, logical_value, shape, 2);
  PolyUOp *eager_value =
      poly_uop_reshape(ctx, poly_uop_add(ctx, physical_in, physical_in), shape, 2);
  PolyUOp *logical_store = poly_uop_store_val(ctx, logical_out, logical_value);
  PolyUOp *logical_sink = poly_uop_sink1(ctx, logical_store);
  PolyUOp *eager_sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, physical_out, eager_value));
  ASSERT_NOT_NULL(logical_sink);
  ASSERT_NOT_NULL(eager_sink);

  PolyUOp *logical_roots[2] = {logical_value, logical_sink};
  PolyUOp *from[2] = {logical_in, logical_out};
  PolyUOp *to[2] = {physical_in, physical_out};
  PolyUOp *placed[2] = {NULL, NULL};
  ASSERT_INT_EQ(poly_place_roots(ctx, logical_roots, 2, from, to, 2, placed), 0);
  ASSERT_EQ(placed[0], eager_value);
  ASSERT_EQ(placed[1], eager_sink);
  ASSERT_FALSE(poly_tensor_root_has_unplaced_buffer(ctx, placed[0]));
  ASSERT_FALSE(poly_tensor_root_has_unplaced_buffer(ctx, placed[1]));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, logical_placement_does_not_consume_bound_copy_history) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *logical_base = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *base_cpu = placement_buffer(ctx, 4, POLY_DEVICE_CPU);
  PolyUOp *base_interp = placement_buffer(ctx, 4, POLY_DEVICE_INTERP);
  ASSERT_NOT_NULL(logical_base);
  ASSERT_NOT_NULL(base_cpu);
  ASSERT_NOT_NULL(base_interp);

  PolyUOp *cuda_device = poly_device_uop(ctx, POLY_DEVICE_CUDA);
  PolyUOp *cpu_device = poly_device_uop(ctx, POLY_DEVICE_CPU);
  PolyUOp *to_cuda = poly_uop_copy_to_device(ctx, base_cpu, cuda_device);
  PolyUOp *roundtrip = poly_uop_copy_to_device(ctx, to_cuda, cpu_device);
  PolyUOp *roundtrip_template = poly_uop_add(ctx, base_cpu, roundtrip);
  ASSERT_NOT_NULL(roundtrip_template);

  PolyUOp *logical_roots[1] = {poly_uop_add(ctx, logical_base, logical_base)};
  PolyUOp *logical_bindings[1] = {logical_base};
  PolyUOp *target_bindings[1] = {base_interp};
  PolyUOp *placed[1] = {NULL};
  ASSERT_INT_EQ(
      poly_place_roots(ctx, logical_roots, 1, logical_bindings, target_bindings, 1, placed), 0
  );

  ASSERT_EQ(placed[0]->op, POLY_OP_ADD);
  ASSERT_EQ(placed[0]->src[0], base_interp);
  ASSERT_EQ(placed[0]->src[1], base_interp);
  ASSERT_FALSE(poly_uop_reachable(ctx, placed[0], roundtrip_template));

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, logical_missing_occurrence_evidence_fails_atomically) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *logical = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *physical = placement_buffer(ctx, 4, POLY_DEVICE_INTERP);
  ASSERT_NOT_NULL(logical);
  ASSERT_NOT_NULL(physical);
  PolyUOp *effect = poly_uop_after(ctx, logical, poly_uop_store_val(ctx, logical, logical));
  PolyUOp *sentinel = poly_uop_const_int(ctx, 77);
  PolyUOp *out[1] = {sentinel};
  PolyUOp *roots[1] = {effect};
  PolyUOp *from[1] = {logical};
  PolyUOp *to[1] = {physical};
  ASSERT_INT_EQ(poly_place_roots(ctx, roots, 1, from, to, 1, out), -1);
  ASSERT_EQ(out[0], sentinel);

  roots[0] = poly_uop_copy_to_device(ctx, logical, poly_device_uop(ctx, POLY_DEVICE_CUDA));
  ASSERT_INT_EQ(poly_place_roots(ctx, roots, 1, from, to, 1, out), -1);
  ASSERT_EQ(out[0], sentinel);

  /* A second logical storage identity requires its own named binding. */
  PolyUOp *unbound = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  roots[0] = poly_uop_add(ctx, logical, unbound);
  ASSERT_NOT_NULL(unbound);
  ASSERT_NOT_NULL(roots[0]);
  ASSERT_INT_EQ(poly_place_roots(ctx, roots, 1, from, to, 1, out), -1);
  ASSERT_EQ(out[0], sentinel);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, invalid_binding_shape_or_alias_fails_atomically) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *a = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *b = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *target = placement_buffer(ctx, 4, POLY_DEVICE_INTERP);
  PolyUOp *wrong_shape = placement_buffer(ctx, 5, POLY_DEVICE_INTERP);
  ASSERT_NOT_NULL(a);
  ASSERT_NOT_NULL(b);
  ASSERT_NOT_NULL(target);
  ASSERT_NOT_NULL(wrong_shape);
  PolyUOp *root = poly_uop_add(ctx, a, b);
  PolyUOp *roots[1] = {root};
  PolyUOp *from[2] = {a, b};
  PolyUOp *sentinel = poly_uop_const_int(ctx, 99);
  PolyUOp *out[1] = {sentinel};

  PolyUOp *wrong_targets[2] = {target, wrong_shape};
  ASSERT_INT_EQ(poly_place_roots(ctx, roots, 1, from, wrong_targets, 2, out), -1);
  ASSERT_EQ(out[0], sentinel);

  PolyUOp *aliased_targets[2] = {target, target};
  ASSERT_INT_EQ(poly_place_roots(ctx, roots, 1, from, aliased_targets, 2, out), -1);
  ASSERT_EQ(out[0], sentinel);

  PolyUOp *partial_from[1] = {a};
  PolyUOp *partial_to[1] = {target};
  ASSERT_INT_EQ(poly_place_roots(ctx, roots, 1, partial_from, partial_to, 1, out), -1);
  ASSERT_EQ(out[0], sentinel);

  /* COPY is physical transport, never a portable logical binding. */
  PolyUOp *interp_device = poly_device_uop(ctx, POLY_DEVICE_INTERP);
  PolyUOp *copy = poly_uop_copy_to_device(ctx, target, interp_device);
  PolyUOp *copy_binding[1] = {copy};
  ASSERT_NOT_NULL(copy);
  PolyUOp *copy_roots[1] = {copy};
  ASSERT_INT_EQ(poly_place_roots(ctx, copy_roots, 1, copy_binding, partial_to, 1, out), -1);
  ASSERT_EQ(out[0], sentinel);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, explicit_module_map_inserts_exact_cross_device_cut) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);

  PolyUOp *lx = placement_buffer(ctx, 2, POLY_DEVICE_AUTO);
  PolyUOp *lw0 = placement_buffer(ctx, 2, POLY_DEVICE_AUTO);
  PolyUOp *lw1 = placement_buffer(ctx, 2, POLY_DEVICE_AUTO);
  PolyUOp *lout = placement_buffer(ctx, 2, POLY_DEVICE_AUTO);
  PolyUOp *module0 = poly_uop_add(ctx, lx, lw0);
  PolyUOp *module1 = poly_uop_mul(ctx, module0, lw1);
  PolyUOp *logical_sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, lout, module1));
  ASSERT_NOT_NULL(lx);
  ASSERT_NOT_NULL(lw0);
  ASSERT_NOT_NULL(lw1);
  ASSERT_NOT_NULL(lout);
  ASSERT_NOT_NULL(module0);
  ASSERT_NOT_NULL(module1);
  ASSERT_NOT_NULL(logical_sink);

  PolyUOp *logical_bindings[4] = {lx, lw0, lw1, lout};
  PolyUOp *target_bindings[4] = {NULL, NULL, NULL, NULL};
  PolyUOp *module0_inputs[1] = {lx};
  PolyUOp *module1_inputs[1] = {module0};
  PolyPlaceModule modules[2] = {
      {"layers.0", module0, module0_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_CPU)},
      {"layers.1", module1, module1_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_INTERP)},
  };
  ASSERT_NOT_NULL(modules[0].device);
  ASSERT_NOT_NULL(modules[1].device);

  /* Aggregate root order is intentionally consumer-first.  Module order is
   * the declared dataflow order and does not depend on entrypoint root order. */
  PolyUOp *roots[3] = {logical_sink, module1, module0};
  PolyUOp *placed[3] = {NULL, NULL, NULL};
  ASSERT_INT_EQ(
      poly_place_module_map(
          ctx, roots, 3, logical_bindings, 4, modules, 2, target_bindings, placed
      ),
      0
  );

  PolyUOp *px = placement_binding_on_device(ctx, lx, POLY_DEVICE_CPU);
  PolyUOp *pw0 = placement_binding_on_device(ctx, lw0, POLY_DEVICE_CPU);
  PolyUOp *pw1 = placement_binding_on_device(ctx, lw1, POLY_DEVICE_INTERP);
  PolyUOp *pout = placement_binding_on_device(ctx, lout, POLY_DEVICE_INTERP);
  ASSERT_PTR_EQ(target_bindings[0], px);
  ASSERT_PTR_EQ(target_bindings[1], pw0);
  ASSERT_PTR_EQ(target_bindings[2], pw1);
  ASSERT_PTR_EQ(target_bindings[3], pout);
  PolyUOp *expected_module0 = poly_uop_add(ctx, px, pw0);
  PolyUOp *expected_cut = poly_uop_copy_to_device(ctx, expected_module0, modules[1].device);
  PolyUOp *expected_module1 = poly_uop_mul(ctx, expected_cut, pw1);
  PolyUOp *expected_sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, pout, expected_module1));
  ASSERT_PTR_EQ(placed[0], expected_sink);
  ASSERT_PTR_EQ(placed[1], expected_module1);
  ASSERT_PTR_EQ(placed[2], expected_module0);
  ASSERT_EQ(placed[1]->op, POLY_OP_MUL);
  ASSERT_EQ(placed[1]->src[0]->op, POLY_OP_COPY);
  ASSERT_PTR_EQ(placed[1]->src[0]->src[0], placed[2]);
  ASSERT_INT_EQ(placed[1]->src[0]->arg.kind, POLY_ARG_STRING);
  ASSERT_STR_EQ(placed[1]->src[0]->arg.str, "INTERP");
  ASSERT_EQ(poly_uop_device(placed[1]), POLY_DEVICE_INTERP);

  PolyUOp *ordered_roots[3] = {module0, module1, logical_sink};
  PolyUOp *ordered_placed[3] = {NULL, NULL, NULL};
  ASSERT_INT_EQ(
      poly_place_module_map(
          ctx, ordered_roots, 3, logical_bindings, 4, modules, 2, target_bindings, ordered_placed
      ),
      0
  );
  ASSERT_PTR_EQ(ordered_placed[0], placed[2]);
  ASSERT_PTR_EQ(ordered_placed[1], placed[1]);
  ASSERT_PTR_EQ(ordered_placed[2], placed[0]);

  PolyUOp *reverse_targets[4] = {NULL, NULL, NULL, NULL};
  PolyPlaceModule reverse_devices[2] = {
      {"layers.0", module0, module0_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_INTERP)},
      {"layers.1", module1, module1_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_CPU)},
  };
  PolyUOp *reverse_placed[3] = {NULL, NULL, NULL};
  ASSERT_INT_EQ(
      poly_place_module_map(
          ctx, roots, 3, logical_bindings, 4, reverse_devices, 2, reverse_targets, reverse_placed
      ),
      0
  );
  ASSERT_EQ(reverse_placed[1]->src[0]->op, POLY_OP_COPY);
  ASSERT_INT_EQ(reverse_placed[1]->src[0]->arg.kind, POLY_ARG_STRING);
  ASSERT_STR_EQ(reverse_placed[1]->src[0]->arg.str, "CPU");
  ASSERT_EQ(poly_uop_device(reverse_placed[1]), POLY_DEVICE_CPU);
  ASSERT_EQ(poly_uop_device(reverse_targets[3]), POLY_DEVICE_CPU);

  float x_data[2] = {1.0f, 2.0f};
  float w0_data[2] = {3.0f, 4.0f};
  float w1_data[2] = {2.0f, 3.0f};
  ASSERT_INT_EQ(poly_uop_retain(ctx, placed[1]), 0);
  ASSERT_INT_EQ(poly_uop_retain(ctx, placed[2]), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, px, x_data, sizeof(x_data)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, pw0, w0_data, sizeof(w0_data)), 0);
  ASSERT_INT_EQ(poly_buffer_write(ctx, pw1, w1_data, sizeof(w1_data)), 0);
  PolyUOp *realized[2] = {NULL, NULL};
  PolyUOp *value_roots[2] = {placed[1], placed[2]};
  ASSERT_INT_EQ(poly_realize_uops(ctx, value_roots, 2, realized), 0);
  float out[2] = {0.0f, 0.0f};
  ASSERT_INT_EQ(poly_buffer_read(ctx, realized[0], out, sizeof(out)), 0);
  ASSERT_FLOAT_NEAR(out[0], 8.0f, 4, 1e-6f);
  ASSERT_FLOAT_NEAR(out[1], 18.0f, 4, 1e-6f);
  poly_uop_release(ctx, placed[2]);
  poly_uop_release(ctx, placed[1]);

  poly_ctx_destroy(ctx);
  PASS();
}

TEST(placement, explicit_module_map_preserves_reshaped_input_cut) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *input = placement_buffer(ctx, 4, POLY_DEVICE_AUTO);
  PolyUOp *x = poly_uop_reshape(ctx, input, (int64_t[]){2, 2}, 2);
  PolyUOp *h = poly_uop_add(ctx, x, poly_uop_const_like(ctx, x, poly_arg_float(3)));
  PolyUOp *y = poly_uop_mul(ctx, h, poly_uop_const_like(ctx, h, poly_arg_float(2)));
  PolyUOp *first_inputs[] = {x}, *second_inputs[] = {h};
  PolyPlaceModule modules[] = {
      {"stem", h, first_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_CPU)},
      {"head", y, second_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_INTERP)},
  };
  PolyUOp *target = NULL, *placed = NULL;
  int rc = poly_place_module_map(ctx, &y, 1, &input, 1, modules, 2, &target, &placed);
  bool correct = rc == 0;
  if (correct) {
    PolyUOp *px = poly_uop_reshape(ctx, target, (int64_t[]){2, 2}, 2);
    PolyUOp *ph = poly_uop_add(ctx, px, poly_uop_const_like(ctx, px, poly_arg_float(3)));
    PolyUOp *cut = poly_uop_copy_to_device(ctx, ph, modules[1].device);
    PolyUOp *expected = poly_uop_mul(ctx, cut, poly_uop_const_like(ctx, cut, poly_arg_float(2)));
    correct = placed == expected;
  }
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(correct);
  PASS();
}

TEST(placement, explicit_module_map_rejects_ambiguous_regions_atomically) {
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  PolyUOp *lx = placement_buffer(ctx, 2, POLY_DEVICE_AUTO);
  PolyUOp *lw0 = placement_buffer(ctx, 2, POLY_DEVICE_AUTO);
  PolyUOp *lw1 = placement_buffer(ctx, 2, POLY_DEVICE_AUTO);
  PolyUOp *module0 = poly_uop_add(ctx, lx, lw0);
  PolyUOp *module1 = poly_uop_mul(ctx, module0, lw1);
  PolyUOp *logical_bindings[3] = {lx, lw0, lw1};
  PolyUOp *target_bindings[3] = {NULL, NULL, NULL};
  PolyUOp *module0_inputs[1] = {lx};
  PolyUOp *module1_inputs[1] = {module0};
  PolyPlaceModule modules[2] = {
      {"layers.0", module0, module0_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_CPU)},
      {"layers.1", module1, module1_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_INTERP)},
  };
  PolyUOp *roots[1] = {module1};
  PolyUOp *sentinel = poly_uop_const_int(ctx, 73);
  PolyUOp *out[1] = {sentinel};

  PolyPlaceModule missing_cut[2] = {modules[0], modules[1]};
  missing_cut[1].inputs = NULL;
  missing_cut[1].n_inputs = 0;
  ASSERT_INT_EQ(
      poly_place_module_map(
          ctx, roots, 1, logical_bindings, 3, missing_cut, 2, target_bindings, out
      ),
      -1
  );
  ASSERT_PTR_EQ(out[0], sentinel);

  PolyUOp *conflict1 = poly_uop_mul(ctx, module0, lw0);
  PolyUOp *conflict1_inputs[1] = {module0};
  PolyPlaceModule conflicting_owner[2] = {
      modules[0],
      {"layers.1", conflict1, conflict1_inputs, 1, poly_device_uop(ctx, POLY_DEVICE_INTERP)},
  };
  PolyUOp *conflict_roots[1] = {conflict1};
  ASSERT_INT_EQ(
      poly_place_module_map(
          ctx, conflict_roots, 1, logical_bindings, 3, conflicting_owner, 2, target_bindings, out
      ),
      -1
  );
  ASSERT_PTR_EQ(out[0], sentinel);

  PolyPlaceModule reversed[2] = {modules[1], modules[0]};
  ASSERT_INT_EQ(
      poly_place_module_map(ctx, roots, 1, logical_bindings, 3, reversed, 2, target_bindings, out),
      -1
  );
  ASSERT_PTR_EQ(out[0], sentinel);

  poly_ctx_destroy(ctx);
  PASS();
}
