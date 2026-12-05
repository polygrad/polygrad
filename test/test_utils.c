#define _GNU_SOURCE
#include "test_harness.h"

TEST_BACKEND(harness, runtime_skip_accounting) {
  if (getenv("POLY_TEST_FORCE_RUNTIME_SKIP")) SKIP("forced runtime-skip accounting probe");
  PASS();
}
#include "../src/polygrad.h"
#include "../src/utils.h"
#include "../src/device.h"
#include "../src/ctx.h"

TEST(harness, finite_float_comparison_contract) {
  const struct {
    double a, b, tol;
    bool equal;
  } cases[] = {
      {1, 1, 0, true},
      {1, 1.01, .02, true},
      {1, 2, .01, false},
      {0, -0.0, 0, true},
      {NAN, 1, 1e-10, false},
      {1, NAN, 1e-10, false},
      {NAN, NAN, 0, false},
      {INFINITY, INFINITY, 0, false},
      {-INFINITY, -INFINITY, 0, false},
      {INFINITY, -INFINITY, 0, false},
      {1, INFINITY, 1, false},
      {1, 1, NAN, false},
      {1, 2, INFINITY, false},
      {1, 1, -1, false}};
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    ASSERT_INT_EQ(test_float_equal(cases[i].a, cases[i].b, cases[i].tol), cases[i].equal);
  PASS();
}

TEST(utils, sha256_known_vectors) {
  const char *messages[] = {"", "abc", "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"};
  const char *expected[] = {
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"};
  for (int i = 0; i < 3; i++) {
    uint8_t digest[32];
    char hex[65];
    poly_sha256(messages[i], strlen(messages[i]), digest);
    for (int j = 0; j < 32; j++)
      snprintf(hex + 2 * j, 3, "%02x", digest[j]);
    ASSERT_STR_EQ(hex, expected[i]);
  }
  char *million = malloc(1000000);
  ASSERT_NOT_NULL(million);
  memset(million, 'a', 1000000);
  uint8_t digest[32];
  char hex[65];
  poly_sha256(million, 1000000, digest);
  free(million);
  for (int j = 0; j < 32; j++)
    snprintf(hex + 2 * j, 3, "%02x", digest[j]);
  ASSERT_STR_EQ(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  PASS();
}

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <sched.h>
#endif

TEST(ctx, exact_device_counters_release_empty_entries) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *a = poly_device_uop_from_name(ctx, "CPU:0");
  PolyUOp *b = poly_device_uop_from_name(ctx, "CPU:1");
  size_t arena = poly_arena_used(poly_ctx_arena(ctx));
  for (int i = 0; i < 300; i++) {
    poly_ctx_record_memory_alloc_exact(ctx, a, POLY_DEVICE_CPU, 12);
    poly_ctx_record_memory_alloc_exact(ctx, b, POLY_DEVICE_CPU, 20);
    ASSERT_INT_EQ(poly_ctx_mem_used_for_device_uop(ctx, a), 12);
    ASSERT_INT_EQ(poly_ctx_mem_used_for_device_uop(ctx, b), 20);
    poly_ctx_record_memory_free_exact(ctx, a, POLY_DEVICE_CPU, 4);
    ASSERT_INT_EQ(poly_ctx_mem_used_for_device_uop(ctx, a), 8);
    ASSERT_INT_EQ(poly_map_len(ctx->mem_used_by_device), 2);
    poly_ctx_record_memory_free_exact(ctx, a, POLY_DEVICE_CPU, 8);
    ASSERT_INT_EQ(poly_ctx_mem_used_for_device_uop(ctx, a), 0);
    ASSERT_INT_EQ(poly_map_len(ctx->mem_used_by_device), 1);
    poly_ctx_record_memory_free_exact(ctx, b, POLY_DEVICE_CPU, 20);
    ASSERT_INT_EQ(poly_map_len(ctx->mem_used_by_device), 0);
    ASSERT_INT_EQ(poly_arena_used(poly_ctx_arena(ctx)), arena);
  }
  /* Teardown also owns records left by callers with unmatched accounting. */
  poly_ctx_record_memory_alloc_exact(ctx, a, POLY_DEVICE_CPU, 1);
  poly_ctx_destroy(ctx);
  PASS();
}

typedef struct {
  const char *key;
  char *value;
  bool had_value;
} EnvSave;

static EnvSave save_env(const char *key) {
  const char *cur = getenv(key);
  return (EnvSave){
      .key = key,
      .value = cur ? strdup(cur) : NULL,
      .had_value = cur != NULL,
  };
}

static void restore_env(EnvSave *s) {
  if (!s) return;
  if (s->had_value)
    setenv(s->key, s->value ? s->value : "", 1);
  else
    unsetenv(s->key);
  free(s->value);
  s->value = NULL;
}

#ifndef _WIN32
TEST(utils, getenv_int_reports_invalid_values_and_overflow) {
  EnvSave saved = save_env("POLY_TEST_INTEGER");
  FILE *capture = tmpfile();
  ASSERT_NOT_NULL(capture);
  fflush(stderr);
  int original = dup(fileno(stderr));
  ASSERT_TRUE(original >= 0);
  ASSERT_TRUE(dup2(fileno(capture), fileno(stderr)) >= 0);
  const char *invalid[] = {
      "", " ", "1e3", "12x", "2147483648", "-2147483649", "999999999999999999999999999999999"};
  bool correct = true;
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
    setenv(saved.key, invalid[i], 1);
    correct &= poly_getenv_int(saved.key, 17) == 17;
  }
  fflush(stderr);
  dup2(original, fileno(stderr));
  close(original);
  rewind(capture);
  char line[512];
  int diagnostics = 0;
  while (fgets(line, sizeof(line), capture)) {
    correct &= strstr(line, saved.key) && strstr(line, "using default 17");
    diagnostics++;
  }
  fclose(capture);
  restore_env(&saved);
  ASSERT_TRUE(correct);
  ASSERT_INT_EQ(diagnostics, 7);
  PASS();
}
#endif

TEST(utils, getenv_int_valid_values_and_absent_default) {
  EnvSave saved = save_env("POLY_TEST_INTEGER");
  const char *values[] = {"0", " +42 \t", "-9", "2147483647", "-2147483648"};
  const int expected[] = {0, 42, -9, INT_MAX, INT_MIN};
  bool correct = true;
  for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
    setenv(saved.key, values[i], 1);
    correct &= poly_getenv_int(saved.key, 17) == expected[i];
  }
  unsetenv(saved.key);
  correct &= poly_getenv_int(saved.key, 17) == 17;
  restore_env(&saved);
  ASSERT_TRUE(correct);
  PASS();
}

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
TEST(utils, cpu_renderer_respects_process_allowance) {
  EnvSave threads = save_env("NUM_CPU_THREADS");
  EnvSave enabled = save_env("THREADS");
  cpu_set_t original, single;
  ASSERT_INT_EQ(sched_getaffinity(0, sizeof(original), &original), 0);
  CPU_ZERO(&single);
  for (int i = 0; i < CPU_SETSIZE; i++) {
    if (CPU_ISSET(i, &original)) {
      CPU_SET(i, &single);
      break;
    }
  }
  ASSERT_INT_EQ(sched_setaffinity(0, sizeof(single), &single), 0);
  unsetenv("NUM_CPU_THREADS");
  setenv("THREADS", "1", 1);
  /* The pinned Python <=3.12 helper gives a finite cgroup-v2 quota priority
   * over affinity. Without that quota, restricting this thread must give 1. */
  int expected = 1;
  FILE *fp = fopen("/sys/fs/cgroup/cpu.max", "r");
  long long quota, period;
  if (fp) {
    if (fscanf(fp, "%lld %lld", &quota, &period) == 2 && quota > 0 && period > 0)
      expected = quota / period > 0 ? (int)(quota / period) : 1;
    fclose(fp);
  }
  PolyRendererCaps defaults = poly_c_renderer_caps();
  setenv("NUM_CPU_THREADS", "3", 1);
  PolyRendererCaps explicit = poly_c_renderer_caps();
  setenv("THREADS", "0", 1);
  PolyRendererCaps disabled = poly_c_renderer_caps();
  int restored = sched_setaffinity(0, sizeof(original), &original);
  restore_env(&threads);
  restore_env(&enabled);
  ASSERT_INT_EQ(restored, 0);
  ASSERT_INT_EQ(defaults.max_threads, expected);
  ASSERT_INT_EQ(defaults.global_max[0], expected);
  ASSERT_INT_EQ(explicit.max_threads, 3);
  ASSERT_INT_EQ(explicit.global_max[0], 3);
  ASSERT_INT_EQ(disabled.max_threads, 0);
  ASSERT_INT_EQ(disabled.global_max[0], 0);
  PASS();
}
#endif

TEST(utils, debug_level_precedence) {
  EnvSave debug = save_env("DEBUG");
  EnvSave poly_debug = save_env("POLY_DEBUG");

  unsetenv("DEBUG");
  unsetenv("POLY_DEBUG");
  ASSERT_INT_EQ(poly_debug_level(), 0);

  setenv("DEBUG", "4", 1);
  ASSERT_INT_EQ(poly_debug_level(), 4);

  setenv("POLY_DEBUG", "6", 1);
  ASSERT_INT_EQ(poly_debug_level(), 6);

  setenv("POLY_DEBUG", "0", 1);
  ASSERT_INT_EQ(poly_debug_level(), 0);

  restore_env(&poly_debug);
  restore_env(&debug);
  PASS();
}

TEST(utils, environment_device_precedence) {
  EnvSave dev = save_env("DEV"), poly_dev = save_env("POLY_DEV");
  unsetenv("POLY_DEV");
  setenv("DEV", "iNtErP", 1);
  PolyCtx *ctx = poly_ctx_new();
  bool valid = ctx && poly_ctx_get_preferred_device(ctx) == POLY_DEVICE_INTERP;
  setenv("POLY_DEV", "CPU", 1);
  valid &= poly_device_default() == POLY_DEVICE_CPU;
  setenv("POLY_DEV", "CPU:X86", 1);
  valid &= poly_device_default() == POLY_DEVICE_X86;
  const char *invalid[] = {"CUDA:0", "CUDA:1", "CPU;CUDA", "CPU:CUDA", "CPU:X86:arch", "NV+CUDA"};
  for (int i = 0; i < 6; i++) {
    setenv("POLY_DEV", invalid[i], 1);
    valid &= poly_device_default() == POLY_DEVICE_AUTO;
  }
  /* Explicit context selection must not consult an invalid ambient target. */
  poly_ctx_set_preferred_device(ctx, POLY_DEVICE_INTERP);
  valid &= poly_ctx_get_preferred_device(ctx) == POLY_DEVICE_INTERP;
  poly_ctx_destroy(ctx);
  restore_env(&poly_dev);
  restore_env(&dev);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(utils, environment_device_does_not_relabel_host_memory) {
  EnvSave dev = save_env("POLY_DEV");
  setenv("POLY_DEV", "CUDA", 1);
  float data[] = {1.0f};
  PolyBuffer view = poly_buffer_make_host_view(data, sizeof(data));
  bool valid = view.ptr == data && view.allocator && view.allocator->host_addressable &&
               view.device != POLY_DEVICE_CUDA;
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *buf = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 1, POLY_DEVICE_CPU);
  PolyBuffer *host = NULL;
  valid &=
      poly_buffer_alloc_owned_host(ctx, buf, sizeof(data), false, &host) == 0 && host && host->ptr;
  poly_ctx_destroy(ctx);
  restore_env(&dev);
  ASSERT_TRUE(valid);
  PASS();
}

TEST(utils, poly_free_releases_public_api_allocations) {
  PolyCtx *ctx = poly_ctx_new();
  PolyUOp *c = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(3.0));
  char *s = poly_uop_str(c);
  ASSERT_TRUE(s != NULL);
  ASSERT_TRUE(strstr(s, "CONST") != NULL);
  poly_free(s);
  poly_free(NULL);
  poly_ctx_destroy(ctx);
  PASS();
}

TEST(utils, getenv_flag_default_preserves_absent_default) {
  EnvSave flag = save_env("POLY_TEST_FLAG_DEFAULT");

  unsetenv("POLY_TEST_FLAG_DEFAULT");
  ASSERT_TRUE(poly_getenv_flag_default("POLY_TEST_FLAG_DEFAULT", true));
  ASSERT_FALSE(poly_getenv_flag_default("POLY_TEST_FLAG_DEFAULT", false));

  setenv("POLY_TEST_FLAG_DEFAULT", "0", 1);
  ASSERT_FALSE(poly_getenv_flag_default("POLY_TEST_FLAG_DEFAULT", true));

  setenv("POLY_TEST_FLAG_DEFAULT", "1", 1);
  ASSERT_TRUE(poly_getenv_flag_default("POLY_TEST_FLAG_DEFAULT", false));

  setenv("POLY_TEST_FLAG_DEFAULT", "no", 1);
  ASSERT_FALSE(poly_getenv_flag_default("POLY_TEST_FLAG_DEFAULT", true));

  restore_env(&flag);
  PASS();
}

TEST(utils, device_name_accepts_tinygrad_style_cpu_renderer_aliases) {
  ASSERT_INT_EQ(poly_device_by_name("cpu"), POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_device_by_name("CPU"), POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_device_by_name("CPU:0"), POLY_DEVICE_CPU);
  ASSERT_INT_EQ(poly_device_by_name("CUDA:0"), POLY_DEVICE_CUDA);
  /* Nonzero ordinals are graph identities, not aliases for ordinal zero. */
  ASSERT_INT_EQ(poly_device_by_name("CPU:1"), POLY_DEVICE_AUTO);
  ASSERT_INT_EQ(poly_device_by_name("CUDA:1"), POLY_DEVICE_AUTO);
  ASSERT_INT_EQ(poly_device_by_name("x86"), POLY_DEVICE_X86);
  ASSERT_INT_EQ(poly_device_by_name("X86"), POLY_DEVICE_X86);
  ASSERT_INT_EQ(poly_device_by_name("cpu:x86"), POLY_DEVICE_X86);
  ASSERT_INT_EQ(poly_device_by_name("CPU:X86"), POLY_DEVICE_X86);
  ASSERT_INT_EQ(poly_device_by_name("x64"), POLY_DEVICE_AUTO);
  ASSERT_INT_EQ(poly_device_by_name("CPU:X64"), POLY_DEVICE_AUTO);
  ASSERT_INT_EQ(
      poly_device_by_name(
          "DISK:/home/polygrad/a/repository/path/that/is/longer/than/the/device-parser-buffer.bin"
      ),
      POLY_DEVICE_DISK
  );
  PASS();
}

TEST(utils, ctx_uses_poly_device_env_as_preferred_device) {
  EnvSave dev = save_env("POLY_DEV");
  setenv("POLY_DEV", "CPU:X86", 1);
  PolyCtx *ctx = poly_ctx_new();
  ASSERT_NOT_NULL(ctx);
  ASSERT_INT_EQ(poly_ctx_get_preferred_device(ctx), POLY_DEVICE_X86);
  poly_ctx_destroy(ctx);
  restore_env(&dev);
  PASS();
}

TEST(utils, poly_device_env_does_not_replace_existing_context_or_tensor) {
  EnvSave dev = save_env("POLY_DEV");
  setenv("POLY_DEV", "CPU", 1);
  PolyCtx *cpu_ctx = poly_ctx_new();
  ASSERT_NOT_NULL(cpu_ctx);
  int64_t shape[] = {2};
  PolyTensor *cpu_tensor = poly_tensor_empty(cpu_ctx, POLY_FLOAT32, shape, 1, POLY_DEVICE_CPU);
  ASSERT_NOT_NULL(cpu_tensor);
  PolyUOp *cpu_root = poly_tensor_uop_physical(cpu_tensor);
  ASSERT_NOT_NULL(cpu_root);

  setenv("POLY_DEV", "INTERP", 1);
  ASSERT_INT_EQ(poly_ctx_get_preferred_device(cpu_ctx), POLY_DEVICE_CPU);
  ASSERT_PTR_EQ(poly_tensor_uop_physical(cpu_tensor), cpu_root);
  ASSERT_INT_EQ(poly_uop_device(cpu_root), POLY_DEVICE_CPU);

  PolyCtx *interp_ctx = poly_ctx_new();
  ASSERT_NOT_NULL(interp_ctx);
  ASSERT_INT_EQ(poly_ctx_get_preferred_device(interp_ctx), POLY_DEVICE_INTERP);

  poly_ctx_destroy(interp_ctx);
  poly_ctx_destroy(cpu_ctx);
  restore_env(&dev);
  PASS();
}

TEST(utils, poly_selftest_runs_portable_interp_path) {
  ASSERT_INT_EQ(poly_selftest(), 0);
  ASSERT_INT_EQ(poly_selftest_device(POLY_DEVICE_AUTO), 0);
  ASSERT_INT_EQ(poly_selftest_device(POLY_DEVICE_INTERP), 0);
  PASS();
}

TEST(utils, poly_selftest_runs_python_equivalent_host_path) {
  ASSERT_INT_EQ(poly_selftest_device(POLY_DEVICE_HOST), 0);
  PASS();
}

TEST(utils, compiler_dump_thresholds) {
  EnvSave debug = save_env("DEBUG");
  EnvSave poly_debug = save_env("POLY_DEBUG");
  EnvSave dump_k = save_env("POLY_DUMP_KERNELS");
  EnvSave dump_g = save_env("POLY_DUMP_GRAPHS");
  EnvSave dump_l = save_env("POLY_DUMP_LINEAR");
  EnvSave debug_l = save_env("DEBUG_LINEARIZE");

  unsetenv("POLY_DEBUG");
  unsetenv("POLY_DUMP_KERNELS");
  unsetenv("POLY_DUMP_GRAPHS");
  unsetenv("POLY_DUMP_LINEAR");
  unsetenv("DEBUG_LINEARIZE");

  setenv("DEBUG", "4", 1);
  ASSERT_TRUE(poly_dump_kernels_enabled());
  ASSERT_FALSE(poly_dump_graph_enabled());
  ASSERT_FALSE(poly_dump_linear_enabled());

  setenv("DEBUG", "5", 1);
  ASSERT_TRUE(poly_dump_kernels_enabled());
  ASSERT_TRUE(poly_dump_graph_enabled());
  ASSERT_FALSE(poly_dump_linear_enabled());

  setenv("DEBUG", "6", 1);
  ASSERT_TRUE(poly_dump_kernels_enabled());
  ASSERT_TRUE(poly_dump_graph_enabled());
  ASSERT_FALSE(poly_dump_linear_enabled());

  restore_env(&debug_l);
  restore_env(&dump_l);
  restore_env(&dump_g);
  restore_env(&dump_k);
  restore_env(&poly_debug);
  restore_env(&debug);
  PASS();
}

TEST(utils, dump_overrides_are_independent) {
  EnvSave debug = save_env("DEBUG");
  EnvSave poly_debug = save_env("POLY_DEBUG");
  EnvSave dump_k = save_env("POLY_DUMP_KERNELS");
  EnvSave dump_g = save_env("POLY_DUMP_GRAPHS");
  EnvSave dump_l = save_env("POLY_DUMP_LINEAR");
  EnvSave debug_l = save_env("DEBUG_LINEARIZE");

  unsetenv("DEBUG");
  unsetenv("POLY_DEBUG");
  unsetenv("POLY_DUMP_KERNELS");
  unsetenv("POLY_DUMP_GRAPHS");
  unsetenv("POLY_DUMP_LINEAR");
  unsetenv("DEBUG_LINEARIZE");

  setenv("POLY_DUMP_KERNELS", "1", 1);
  ASSERT_TRUE(poly_dump_kernels_enabled());
  ASSERT_FALSE(poly_dump_graph_enabled());
  ASSERT_FALSE(poly_dump_linear_enabled());
  unsetenv("POLY_DUMP_KERNELS");

  setenv("POLY_DUMP_GRAPHS", "1", 1);
  ASSERT_FALSE(poly_dump_kernels_enabled());
  ASSERT_TRUE(poly_dump_graph_enabled());
  ASSERT_FALSE(poly_dump_linear_enabled());
  unsetenv("POLY_DUMP_GRAPHS");

  setenv("POLY_DUMP_LINEAR", "1", 1);
  ASSERT_FALSE(poly_dump_kernels_enabled());
  ASSERT_FALSE(poly_dump_graph_enabled());
  ASSERT_TRUE(poly_dump_linear_enabled());
  unsetenv("POLY_DUMP_LINEAR");

  setenv("DEBUG_LINEARIZE", "1", 1);
  ASSERT_FALSE(poly_dump_kernels_enabled());
  ASSERT_FALSE(poly_dump_graph_enabled());
  ASSERT_FALSE(poly_dump_linear_enabled());
  ASSERT_TRUE(poly_debug_linearize_enabled());

  restore_env(&debug_l);
  restore_env(&dump_l);
  restore_env(&dump_g);
  restore_env(&dump_k);
  restore_env(&poly_debug);
  restore_env(&debug);
  PASS();
}
