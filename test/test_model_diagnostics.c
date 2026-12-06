#include <assert.h>
#include <stdio.h>
#include "../src/device.h"
#include "../src/error.h"
#include "../src/frontend.h"
#include "../src/models/layers.h"

static int fail_read, checked_reads, packed_reads;
static int checked_read_probe(PolyCtx *, PolyUOp **, void **, const size_t *, int, int *);
static int packed_read_probe(PolyCtx *, PolyUOp **, void **, const size_t *, int);
/* Inject transport/completion failures at the Model's existing read boundary.
 * All graph construction, execution, shape publication and cleanup stay real. */
#define poly_buffer_read_many_checked checked_read_probe
#define poly_buffer_read_many packed_read_probe
#include "../src/model.c"
#undef poly_buffer_read_many_checked
#undef poly_buffer_read_many

static int read_failure(PolyCtx *ctx) {
  poly_error_set(ctx, "TRANSFER_FAILED", "buffer.test", "injected output read failure");
  return -1;
}

static int checked_read_probe(
    PolyCtx *ctx,
    PolyUOp **bufs,
    void **dsts,
    const size_t *sizes,
    int n,
    int *execution
) {
  checked_reads++;
  if (!fail_read) return poly_buffer_read_many_checked(ctx, bufs, dsts, sizes, n, execution);
  *execution = fail_read == 2 ? -1 : 0;
  return read_failure(ctx);
}

static int packed_read_probe(
    PolyCtx *ctx,
    PolyUOp **bufs,
    void **dsts,
    const size_t *sizes,
    int n
) {
  packed_reads++;
  return fail_read ? read_failure(ctx) : poly_buffer_read_many(ctx, bufs, dsts, sizes, n);
}

static void check_read_failure(bool prefix, bool execution_failed) {
  fail_read = checked_reads = packed_reads = 0;
  PolyCtx *ctx = poly_ctx_new();
  assert(ctx);
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  PolyUOp *width =
      poly_uop_variable(ctx, "width", poly_arg_int(1), poly_arg_int(4), POLY_WEAKINT, 1, false);
  PolyUOp *dims[] = {poly_uop_const_int(ctx, 2), poly_uop_bind(ctx, width, 1)};
  PolyTensor *x = poly_tensor_empty_uop_by_id(
      ctx, poly_dtype_id_by_name("float32"), dims, 2, POLY_DEVICE_INTERP
  );
  PolyTensor *y = poly_tensor_alu2(ctx, POLY_OP_ADD, x, x);
  PolyBindingSpec bindings[] = {{"x", POLY_ROLE_INPUT, x, 0}, {"y", POLY_ROLE_OUTPUT, y, 0}};
  const char *inputs[] = {"x"}, *outputs[] = {"y"};
  PolyEntrypointSpec ep = {
      .name = "forward", .inputs = inputs, .n_inputs = 1, .outputs = outputs, .n_outputs = 1};
  PolyModel *m = poly_model_from_bindings(ctx, bindings, 2, &ep, 1, NULL, NULL);
  assert(m);
  float data[] = {1, 2, 3, 4, 5, 6, 7, 8}, actual[8];
  int64_t shape[] = {2, 1};
  PolyIOBinding io = POLY_IO_BINDING_ARRAY("x", data, POLY_FLOAT32);
  io.shape = shape;
  io.ndim = 2;
  io.nbytes = 2 * sizeof(float);
  assert(poly_model_call(m, "forward", &io, 1) == 0);
  shape[1] = prefix ? 4 : 2;
  io.nbytes = (size_t)(2 * shape[1]) * sizeof(float);
  fail_read = execution_failed ? 2 : 1;
  void *host = NULL;
  size_t size = 0;
  assert(poly_model_call_read(m, "forward", &io, 1, NULL, 0, &host, &size, 1) == -1);
  assert(!host && !size);
  assert(checked_reads == (prefix ? 1 : 0));
  assert(packed_reads == (prefix ? 0 : 1));
  PolyDiagnostic d, context_error;
  assert(poly_model_error_copy(m, &d, sizeof(d)) == 1);
  assert(poly_ctx_error_copy(ctx, &context_error, sizeof(context_error)) == 1);
  assert(!strcmp(d.code, "TRANSFER_FAILED") && !strcmp(d.operation, "poly_model_call_read"));
  assert(!strcmp(d.message, "injected output read failure"));
  assert(d.outcome == (execution_failed ? 2u : 3u));
  assert(context_error.outcome == d.outcome);
  int64_t current[2];
  assert(poly_model_buf_current_shape(m, poly_model_find_buf(m, "y"), current, 2) == 2);
  assert(current[1] == (execution_failed ? 1 : shape[1]));
  fail_read = 0;
  if (!execution_failed) {
    assert(poly_model_read_buf_named(m, "y", actual, io.nbytes) == 0);
    for (int i = 0; i < 2 * shape[1]; i++)
      assert(actual[i] == 2 * data[i]);
    data[0] = 9;
    assert(poly_model_call_read(m, "forward", &io, 1, NULL, 0, &host, &size, 1) == 0);
    assert(size == io.nbytes && ((float *)host)[0] == 18);
    free(host);
    assert(poly_model_error_copy(m, &context_error, sizeof(context_error)) == 0);
    assert(context_error.outcome == 3 && !context_error.message[0]);
    assert(d.outcome == 3 && !strcmp(d.message, "injected output read failure"));
  }
  poly_model_free(m);
  poly_tensor_release(x);
  poly_tensor_release(y);
  poly_ctx_destroy(ctx);
}

static void check_parameter_cleanup(void) {
  for (int kind = 0; kind < 4; kind++) {
    PolyCtx *ctx = poly_ctx_new();
    PolyModel *m = poly_model_new(ctx, NULL);
    int64_t dims[] = {1, 4};
    PolyTensor *x = poly_model_input(m, "x", POLY_FLOAT32, dims, 2);
    const char *name = kind == 2 ? "shared.weight_ih" : kind == 3 ? "shared.bias" : "shared.weight";
    PolyTensor *existing = poly_model_param(m, name, POLY_FLOAT32, dims, 2);
    assert(existing);
    PolyTensor *w = NULL, *b = NULL;
    if (kind == 0)
      assert(!poly_model_linear(m, "shared", x, 4, 8, true));
    else if (kind == 1)
      assert(!poly_model_embedding_parameters(m, "shared", 8, 4));
    else if (kind == 2)
      assert(poly_model_lstm_cell(m, "shared", x, NULL, NULL, 4, 8, true, &w, &b) == -1);
    else
      assert(poly_model_norm_parameters(m, "shared", 4, true, &w, &b) == -1);
    assert(!w && !b);
    PolyDiagnostic d, c;
    assert(poly_model_error_copy(m, &d, sizeof(d)) == 1);
    assert(poly_ctx_error_copy(ctx, &c, sizeof(c)) == 1);
    assert(strstr(d.message, "duplicate binding") && strstr(d.message, name));
    assert(!strcmp(c.message, d.message) && !strcmp(d.operation, "poly_model_param"));
    assert(d.outcome == 1);
    PolyTensor *next = poly_model_param(m, "next", POLY_FLOAT32, dims, 2);
    assert(next && find_build_binding(m->build, "next"));
    assert(!find_build_binding(m->build, "shared.next") && m->build->n_scopes == 0);
    assert(poly_model_error_copy(m, &c, sizeof(c)) == 0);
    /* A deliberate public pop is a new operation, not failure cleanup. */
    assert(poly_model_scope_push(m, "shared") == POLY_STATUS_OK);
    assert(!poly_model_param(
        m,
        kind == 2   ? "weight_ih"
        : kind == 3 ? "bias"
                    : "weight",
        POLY_FLOAT32, dims, 2
    ));
    assert(poly_model_scope_pop(m) == POLY_STATUS_OK);
    assert(poly_model_error_copy(m, &c, sizeof(c)) == 0);
    assert(poly_ctx_error_copy(ctx, &c, sizeof(c)) == 0);
    poly_tensor_release(next);
    poly_tensor_release(existing);
    poly_tensor_release(x);
    poly_model_free(m);
    poly_ctx_destroy(ctx);
  }
}

int main(void) {
  check_read_failure(true, true);
  check_read_failure(true, false);
  check_read_failure(false, false);
  check_parameter_cleanup();
  puts("Model diagnostics: execution failure, committed prefix/packed read failures and recovery "
       "plus scoped parameter failure cleanup passed");
  return 0;
}
