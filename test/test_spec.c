#include "test_harness.h"
#include "../src/uop/spec.h"
#include "../src/error.h"

TEST(spec, diagnostics_preserve_scope_and_owned_snapshot) {
  PolyCtx *ctx = poly_ctx_new(), *other = poly_ctx_new();
  PolyUOp *bound = poly_uop_const_int(ctx, 2);
  PolyUOp *range =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_WEAKINT, bound, poly_arg_range(77, POLY_AXIS_WEAK));
  bool rejected = !poly_type_verify_kernel_graph(ctx, range);
  PolyDiagnostic d, clean;
  int found = poly_ctx_error_copy(ctx, &d, sizeof(d));
  int other_clean = poly_ctx_error_copy(other, &clean, sizeof(clean));
  bool valid = poly_type_verify_kernel_graph(ctx, bound);
  int cleared = poly_ctx_error_copy(ctx, &clean, sizeof(clean));
  /* A smaller older caller buffer must not be overwritten. */
  struct {
    uint32_t version;
    unsigned char guard[16];
  } prefix;
  memset(&prefix, 0xA5, sizeof(prefix));
  poly_ctx_error_copy(ctx, (PolyDiagnostic *)&prefix, sizeof(prefix.version));
  bool guarded = true;
  for (size_t i = 0; i < sizeof(prefix.guard); i++)
    guarded &= prefix.guard[i] == 0xA5;

  PolyErrorScope parent, child;
  poly_error_begin(ctx, &parent, "outer");
  poly_error_set(ctx, "PRIMARY", "test", "first cause");
  poly_error_begin(ctx, &child, "independent callback");
  poly_error_set(ctx, "CHILD", "test", "child cause");
  poly_error_end(ctx, &child, -1);
  PolyDiagnostic child_result;
  int child_found = poly_ctx_error_copy(ctx, &child_result, sizeof(child_result));
  poly_error_set(ctx, "CLEANUP", "test", "must not overwrite");
  poly_error_end(ctx, &parent, -1);
  PolyDiagnostic nested;
  poly_ctx_error_copy(ctx, &nested, sizeof(nested));
  poly_ctx_destroy(other);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(rejected && valid && guarded);
  ASSERT_EQ(found, 1);
  ASSERT_EQ(other_clean, 0);
  ASSERT_EQ(cleared, 0);
  ASSERT_EQ(child_found, 1);
  ASSERT_TRUE(strcmp(child_result.code, "CHILD") == 0);
  ASSERT_EQ(prefix.version, 1);
  ASSERT_EQ(d.range_id, 77);
  ASSERT_EQ(d.range_bound, 2);
  ASSERT_EQ(d.source_count, 1);
  ASSERT_TRUE(strstr(d.message, "kind=WEAK") != NULL);
  ASSERT_EQ(d.outcome, 1);
  ASSERT_TRUE(strcmp(d.code, "COMPILER_GRAPH_INVALID") == 0);
  ASSERT_TRUE(strstr(d.details, "CONST weakint arg=int:2") != NULL);
  ASSERT_TRUE(strcmp(nested.code, "PRIMARY") == 0);
  ASSERT_TRUE(strcmp(nested.operation, "outer") == 0);
  PASS();
}

TEST(spec, diagnostics_copy_all_prefixes_and_clear_recovered_error) {
  PolyCtx *ctx = poly_ctx_new();
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "copy-test");
  PolyDiagnostic *cause = poly_error_set(ctx, "TEST", "compiler", "long message for prefix test");
  cause->native_code = 127;
  cause->flags |= 2;
  strcpy(cause->native_domain, "compiler.exit");
  strcpy(cause->device, "CPU");
  strcpy(cause->details, "long details for prefix test");
  poly_error_outcome(ctx, 2);
  poly_error_end(ctx, &scope, -1);
  unsigned char bytes[sizeof(PolyDiagnostic) + 32];
  size_t fields[] = {
      offsetof(PolyDiagnostic, message), offsetof(PolyDiagnostic, details),
      offsetof(PolyDiagnostic, device), offsetof(PolyDiagnostic, native_domain)};
  for (size_t size = 1; size <= sizeof(bytes) - 8; size++) {
    memset(bytes, 0xA5, sizeof(bytes));
    ASSERT_EQ(poly_ctx_error_copy(ctx, (PolyDiagnostic *)bytes, size), 1);
    ASSERT_EQ(bytes[size], 0xA5);
    if (size >= offsetof(PolyDiagnostic, size) + sizeof(uint32_t)) {
      uint32_t reported;
      memcpy(&reported, bytes + offsetof(PolyDiagnostic, size), sizeof(reported));
      ASSERT_EQ(reported, size < sizeof(PolyDiagnostic) ? size : sizeof(PolyDiagnostic));
    }
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
      if (size > fields[i]) ASSERT_TRUE(memchr(bytes + fields[i], 0, size - fields[i]) != NULL);
    }
    for (size_t i = sizeof(PolyDiagnostic); i < size; i++)
      ASSERT_EQ(bytes[i], 0);
    if (size >= offsetof(PolyDiagnostic, truncated) + sizeof(uint32_t) &&
        size < sizeof(PolyDiagnostic)) {
      uint32_t truncated;
      memcpy(&truncated, bytes + offsetof(PolyDiagnostic, truncated), sizeof(truncated));
      ASSERT_EQ(truncated, 1);
    }
  }
  PolyDiagnostic d;
  poly_ctx_error_copy(ctx, &d, sizeof(d));
  ASSERT_EQ(d.native_code, 127);
  ASSERT_EQ(d.outcome, 2);
  ASSERT_TRUE(strcmp(d.native_domain, "compiler.exit") == 0);
  poly_error_begin(ctx, &scope, "recovered");
  poly_error_set(ctx, "RECOVERED", "test", "discarded attempt");
  poly_error_end(ctx, &scope, 0);
  ASSERT_EQ(poly_ctx_error_copy(ctx, &d, sizeof(d)), 0);
  ASSERT_EQ(d.outcome, 3);
  ASSERT_EQ(d.native_code, 0);
  ASSERT_EQ(d.node_index, -1);
  ASSERT_EQ(d.range_kind, -1);
  ASSERT_EQ(d.flags, 0);
  ASSERT_TRUE(!d.code[0] && !d.message[0] && !d.native_domain[0] && !d.device[0]);
  ASSERT_TRUE(strcmp(d.operation, "recovered") == 0);
  uint32_t id = d.operation_id;
  poly_error_begin(ctx, &scope, "clean-success");
  poly_error_end(ctx, &scope, 0);
  ASSERT_EQ(poly_ctx_error_copy(ctx, &d, sizeof(d)), 0);
  ASSERT_EQ(d.operation_id, id + 1);
  ASSERT_TRUE(strcmp(d.operation, "clean-success") == 0 && !d.message[0]);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(spec, diagnostics_truncate_without_allocation) {
  PolyCtx *ctx = poly_ctx_new();
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "test");
  char text[1024];
  memset(text, 'x', sizeof(text) - 1);
  text[sizeof(text) - 1] = 0;
  poly_error_set(ctx, "TEST", "test", text);
  poly_error_end(ctx, &scope, -1);
  PolyDiagnostic d;
  poly_ctx_error_copy(ctx, &d, sizeof(d));
  poly_ctx_destroy(ctx);
  ASSERT_EQ(d.truncated, 1);
  ASSERT_EQ(strlen(d.message), sizeof(d.message) - 1);
  PASS();
}

TEST(spec, index_accepts_invalid_only_before_program_lowering) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buffer = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 4, POLY_DEVICE_CPU);
  PolyUOp *param = poly_uop_param(ctx, 0, buffer);
  PolyUOp *invalid = poly_uop_const(ctx, poly_arg_invalid(), POLY_BOOL);
  PolyUOp *index = poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, invalid, poly_arg_none());
  /* Tinygrad spec_shared accepts Invalid index coordinates; spec_program must
   * still reject the sentinel, which lowering removes before execution. */
  bool accepts_invalid = poly_type_verify_tensor(ctx, index);
  bool rejects_program = !poly_type_verify_program(ctx, invalid);
  PolyUOp *ordinary_bool = poly_uop_const(ctx, poly_arg_bool(false), POLY_BOOL);
  PolyUOp *bad_index =
      poly_uop2(ctx, POLY_OP_INDEX, POLY_FLOAT32, param, ordinary_bool, poly_arg_none());
  bool rejects_bool = !poly_type_verify_tensor(ctx, bad_index);
  poly_ctx_destroy(ctx);
  ASSERT_TRUE(accepts_invalid);
  ASSERT_TRUE(rejects_program);
  ASSERT_TRUE(rejects_bool);
  PASS();
}

TEST(spec, diagnostics_public_buffer_access_owns_failures) {
  PolyCtx *ctx = poly_ctx_new();
  PolyDiagnostic d;
  float value = 1;
  ASSERT_INT_EQ(poly_buffer_read(ctx, NULL, &value, sizeof(value)), -1);
  ASSERT_INT_EQ(poly_ctx_error_copy(ctx, &d, sizeof(d)), 1);
  ASSERT_STR_EQ(d.code, "BUFFER_READ_FAILED");
  ASSERT_STR_EQ(d.operation, "poly_buffer_read");
  PolyDiagnostic snapshot = d;
  ASSERT_INT_EQ(poly_buffer_write(ctx, NULL, &value, sizeof(value)), -1);
  ASSERT_INT_EQ(poly_ctx_error_copy(ctx, &d, sizeof(d)), 1);
  ASSERT_STR_EQ(d.code, "BUFFER_WRITE_FAILED");
  ASSERT_STR_EQ(d.operation, "poly_buffer_write");
  ASSERT_TRUE(snapshot.operation_id != d.operation_id);
  ASSERT_TRUE(poly_type_verify_kernel_graph(ctx, poly_uop_const_int(ctx, 1)));
  ASSERT_INT_EQ(poly_ctx_error_copy(ctx, &d, sizeof(d)), 0);
  poly_ctx_destroy(ctx);
  ASSERT_STR_EQ(snapshot.code, "BUFFER_READ_FAILED");
  PASS();
}
