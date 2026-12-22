/*
 * test_threading.c -- focused threading-contract smoke tests.
 */

#define _POSIX_C_SOURCE 200809L
#include "test_harness.h"
#include "../src/utils.h"
#include "../src/uop/upat.h"
#include "../src/schedule/rangeify.h"
#include "../src/tokenizer.h"
#include "../src/engine/schedule.h"
#include "../src/codegen/codegen.h"
#include "../src/error.h"
#include "../src/device.h"
#include <pthread.h>
#include <unistd.h>

typedef struct {
  PolyCtx *ctx;
  const char *code;
  bool ok;
} DiagnosticThread;

static void *diagnostic_worker(void *arg) {
  DiagnosticThread *worker = arg;
  worker->ok = true;
  for (int i = 0; i < 1000; i++) {
    PolyErrorScope scope;
    PolyDiagnostic result;
    poly_error_begin(worker->ctx, &scope, "thread test");
    poly_error_set(worker->ctx, worker->code, "test", worker->code);
    poly_error_end(worker->ctx, &scope, -1);
    worker->ok &= poly_ctx_error_copy(worker->ctx, &result, sizeof(result)) == 1 &&
                  strcmp(result.code, worker->code) == 0 && result.operation_id == (uint32_t)i + 1;
  }
  return NULL;
}

TEST(threading, diagnostics_belong_to_independent_contexts) {
  DiagnosticThread a = {poly_ctx_new(), "A", false}, b = {poly_ctx_new(), "B", false};
  pthread_t first, second;
  int first_status = pthread_create(&first, NULL, diagnostic_worker, &a);
  int second_status = pthread_create(&second, NULL, diagnostic_worker, &b);
  if (!first_status) pthread_join(first, NULL);
  if (!second_status) pthread_join(second, NULL);
  poly_ctx_destroy(a.ctx);
  poly_ctx_destroy(b.ctx);
  ASSERT_EQ(first_status, 0);
  ASSERT_EQ(second_status, 0);
  ASSERT_TRUE(a.ok && b.ok);
  PASS();
}

static void *threading_policy_worker(void *opaque) {
  pthread_barrier_wait(opaque);
  for (int i = 0; i < 1000; i++) {
    poly_set_noopt(i & 1);
    if ((unsigned)poly_get_noopt() > 1) return NULL;
    poly_set_beam(i & 1);
    if ((unsigned)poly_get_beam() > 1) return NULL;
    poly_set_ignore_beam_cache(i & 1);
    if ((unsigned)poly_get_ignore_beam_cache() > 1) return NULL;
    poly_set_beam_compare(i & 1);
    if ((unsigned)poly_get_beam_compare() > 1) return NULL;
    poly_set_debug_level((i & 1) ? 7 : 0);
    int debug = poly_debug_level();
    if (debug != 0 && debug != 7) return NULL;
    poly_set_transcendental(1 + (i & 1));
    int transcendental = poly_get_transcendental();
    if (transcendental != 1 && transcendental != 2) return NULL;
  }
  return (void *)(uintptr_t)1;
}

TEST(threading, compiler_policy_publication) {
  int previous[] = {poly_get_noopt(),        poly_get_beam(),    poly_get_ignore_beam_cache(),
                    poly_get_beam_compare(), poly_debug_level(), poly_get_transcendental()};
  pthread_barrier_t barrier;
  ASSERT_INT_EQ(pthread_barrier_init(&barrier, NULL, 4), 0);
  pthread_t threads[4];
  for (int i = 0; i < 4; i++)
    ASSERT_INT_EQ(pthread_create(&threads[i], NULL, threading_policy_worker, &barrier), 0);
  bool ok = true;
  for (int i = 0; i < 4; i++) {
    void *result = NULL;
    ASSERT_INT_EQ(pthread_join(threads[i], &result), 0);
    ok &= result != NULL;
  }
  pthread_barrier_destroy(&barrier);
  poly_set_noopt(previous[0]);
  poly_set_beam(previous[1]);
  poly_set_ignore_beam_cache(previous[2]);
  poly_set_beam_compare(previous[3]);
  poly_set_debug_level(previous[4]);
  poly_set_transcendental(previous[5]);
  ASSERT_TRUE(ok);
  PASS();
}

static void *threading_compile_worker(void *opaque) {
  pthread_barrier_t *barrier = opaque;
  pthread_barrier_wait(barrier);
  char source[256];
  /* Same source exercises concurrent misses, then shared-handle cache hits.
   * PID keeps previous test invocations from warming this particular entry. */
  snprintf(
      source, sizeof(source), "void threaded_call(void **args) { *(int *)args[0] = %d; }",
      (int)getpid()
  );
  for (int i = 0; i < 3; i++) {
    PolyProgram *program = poly_compile_c(source, "threaded");
    if (!program) return NULL;
    int value = 0;
    void *args[] = {&value};
    poly_program_call(program, args, 1);
    poly_program_destroy(program);
    if (value != (int)getpid()) return NULL;
  }
  return (void *)(uintptr_t)1;
}

TEST(threading, independent_cpu_compile_and_cache) {
  pthread_barrier_t barrier;
  ASSERT_INT_EQ(pthread_barrier_init(&barrier, NULL, 4), 0);
  pthread_t threads[4];
  for (int i = 0; i < 4; i++)
    ASSERT_INT_EQ(pthread_create(&threads[i], NULL, threading_compile_worker, &barrier), 0);
  bool passed = true;
  for (int i = 0; i < 4; i++) {
    void *ok = NULL;
    ASSERT_INT_EQ(pthread_join(threads[i], &ok), 0);
    passed &= (uintptr_t)ok != 0;
  }
  pthread_barrier_destroy(&barrier);
  ASSERT_TRUE(passed);
  PASS();
}

static void *threading_shared_metadata_worker(void *opaque) {
  pthread_barrier_t *barrier = opaque;
  pthread_barrier_wait(barrier);
  const char *tokens[] = {"a", "b"};
  PolyTokenizer *tokenizer = poly_tokenizer_create(tokens, NULL, 2);
  bool ok = tokenizer && poly_tokenizer_vocab_size(tokenizer) == 2;
  poly_tokenizer_free(tokenizer);
  for (int i = 0; i < 1000; i++) {
    poly_program_source_render_count_reset();
    ok &= poly_program_source_render_count() >= 0;
  }
  return (void *)(uintptr_t)ok;
}

TEST(threading, shared_metadata_initialization_and_counters) {
  pthread_barrier_t barrier;
  ASSERT_INT_EQ(pthread_barrier_init(&barrier, NULL, 4), 0);
  pthread_t threads[4];
  for (int i = 0; i < 4; i++)
    ASSERT_INT_EQ(pthread_create(&threads[i], NULL, threading_shared_metadata_worker, &barrier), 0);
  for (int i = 0; i < 4; i++) {
    void *ok = NULL;
    ASSERT_INT_EQ(pthread_join(threads[i], &ok), 0);
    ASSERT_TRUE((uintptr_t)ok != 0);
  }
  pthread_barrier_destroy(&barrier);
  PASS();
}

typedef struct {
  int tid;
  bool ok;
  int64_t min_v;
  int64_t max_v;
} ThreadingResult;

static void *threading_context_worker(void *opaque) {
  ThreadingResult *r = opaque;
  r->ok = false;

  PolyCtx *ctx = poly_ctx_new();
  if (!ctx) return NULL;

  PolyUOp *bound = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(8));
  PolyUOp *v =
      poly_uop1(ctx, POLY_OP_RANGE, POLY_INT32, bound, poly_arg_range(r->tid + 1, POLY_AXIS_LOOP));
  PolyUOp *two = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(2));
  PolyUOp *three = poly_uop0(ctx, POLY_OP_CONST, POLY_INT32, poly_arg_int(3));
  PolyUOp *mul = poly_uop2(ctx, POLY_OP_MUL, POLY_INT32, v, two, poly_arg_none());
  PolyUOp *expr = poly_uop2(ctx, POLY_OP_ADD, POLY_INT32, mul, three, poly_arg_none());

  PolyUOp *a = poly_test_buffer(ctx, POLY_FLOAT32, 16);
  PolyUOp *b = poly_test_buffer(ctx, POLY_FLOAT32, 16);
  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 16);
  PolyUOp *add = poly_uop2(ctx, POLY_OP_ADD, POLY_FLOAT32, a, b, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out, add, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());

  if (!bound || !v || !two || !three || !mul || !expr || !a || !b || !out || !add || !store ||
      !sink)
    goto done;

  poly_uop_minmax(ctx, expr, &r->min_v, &r->max_v);

  PolyUOp *rangeified = poly_run_rangeify(ctx, sink, false);
  if (!rangeified) goto done;

  r->ok = true;

done:
  poly_ctx_destroy(ctx);
  return NULL;
}

TEST(threading, independent_contexts_smoke) {
  ThreadingResult a = {.tid = 0};
  ThreadingResult b = {.tid = 1};
  pthread_t ta, tb;
  ASSERT_INT_EQ(pthread_create(&ta, NULL, threading_context_worker, &a), 0);
  ASSERT_INT_EQ(pthread_create(&tb, NULL, threading_context_worker, &b), 0);
  ASSERT_INT_EQ(pthread_join(ta, NULL), 0);
  ASSERT_INT_EQ(pthread_join(tb, NULL), 0);

  ASSERT_TRUE(a.ok);
  ASSERT_TRUE(b.ok);
  ASSERT_INT_EQ(a.min_v, 3);
  ASSERT_INT_EQ(b.min_v, 3);

  PASS();
}

static void *threading_gather_query_worker(void *opaque) {
  bool *passed = opaque;
  PolyCtx *ctx = poly_ctx_new();
  if (!ctx) return NULL;
  PolyUOp *data = poly_test_buffer_on_device(ctx, POLY_FLOAT32, 38178, POLY_DEVICE_CPU);
  PolyUOp *indices = poly_test_buffer_on_device(ctx, POLY_INT32, 16, POLY_DEVICE_CPU);
  PolyUOp *gather = poly_uop_gather_dim(ctx, data, 0, indices), *reduce = NULL;
  int n = 0;
  PolyUOp **topo = gather ? poly_uop_toposort_alloc(ctx, gather, &n) : NULL;
  for (int i = 0; i < n; i++)
    if (topo[i]->op == POLY_OP_REDUCE) reduce = topo[i];
  poly_uop_toposort_free(topo);
  bool ok = reduce != NULL;
  /* Alternate declined and successful proofs. Each thread must release its
   * private matcher slots without disturbing its live construction caches. */
  for (int i = 0; ok && i < 12; i++) {
    bool expected = i % 2 != 0;
    ok = poly_gather_collapse_proven(ctx, reduce, expected ? 4096 : 0, 100000) == expected;
  }
  poly_ctx_destroy(ctx);
  *passed = ok;
  return NULL;
}

TEST(threading, independent_gather_query_ownership) {
  pthread_t threads[4];
  bool passed[4] = {false};
  int status[4];
  for (int i = 0; i < 4; i++)
    status[i] = pthread_create(&threads[i], NULL, threading_gather_query_worker, &passed[i]);
  for (int i = 0; i < 4; i++)
    if (!status[i]) pthread_join(threads[i], NULL);
  for (int i = 0; i < 4; i++) {
    ASSERT_INT_EQ(status[i], 0);
    ASSERT_TRUE(passed[i]);
  }
  PASS();
}

typedef struct {
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  int arrived;
  int generation;
  bool stopped;
} ThreadingLowerGate;

typedef struct {
  ThreadingLowerGate *gate;
  PolyOps expected_op;
  PolyOps other_op;
  bool ok;
} ThreadingLowerResult;

static bool threading_lower_gate_wait(ThreadingLowerGate *gate) {
  if (pthread_mutex_lock(&gate->mutex) != 0) return false;
  if (gate->stopped) {
    pthread_mutex_unlock(&gate->mutex);
    return false;
  }
  int generation = gate->generation;
  gate->arrived++;
  if (gate->arrived == 2) {
    gate->arrived = 0;
    gate->generation++;
    pthread_cond_broadcast(&gate->cond);
  } else {
    while (gate->generation == generation && !gate->stopped) {
      if (pthread_cond_wait(&gate->cond, &gate->mutex) != 0) {
        pthread_mutex_unlock(&gate->mutex);
        return false;
      }
    }
  }
  bool ok = !gate->stopped;
  return pthread_mutex_unlock(&gate->mutex) == 0 && ok;
}

static bool threading_linear_has_only_expected_op(
    PolyCtx *ctx,
    PolyUOp *linear,
    PolyOps expected_op,
    PolyOps other_op
) {
  int n_topo = 0;
  PolyUOp **topo = poly_uop_toposort_ex_alloc(ctx, linear, &n_topo, NULL, true);
  if (!topo) return false;
  bool has_expected = false, has_other = false;
  for (int i = 0; i < n_topo; i++) {
    bool is_float32 = poly_dtype_eq(topo[i]->dtype, POLY_FLOAT32);
    has_expected |= is_float32 && topo[i]->op == expected_op;
    has_other |= is_float32 && topo[i]->op == other_op;
  }
  poly_uop_toposort_free(topo);
  return has_expected && !has_other;
}

static void *threading_linear_worker(void *opaque) {
  ThreadingLowerResult *r = opaque;
  r->ok = false;

  PolyCtx *ctx = poly_ctx_new();
  if (!ctx) return NULL;
  PolyUOp *a = poly_test_buffer(ctx, POLY_FLOAT32, 16);
  PolyUOp *b = poly_test_buffer(ctx, POLY_FLOAT32, 16);
  PolyUOp *out = poly_test_buffer(ctx, POLY_FLOAT32, 16);
  PolyUOp *value = poly_uop2(ctx, r->expected_op, POLY_FLOAT32, a, b, poly_arg_none());
  PolyUOp *store = poly_uop2(ctx, POLY_OP_STORE, POLY_VOID, out, value, poly_arg_none());
  PolyUOp *sink = poly_uop1(ctx, POLY_OP_SINK, POLY_VOID, store, poly_arg_none());
  if (!a || !b || !out || !value || !store || !sink) goto done;

  bool all_ok = true;
  for (int i = 0; i < 5000; i++) {
    if (!threading_lower_gate_wait(r->gate)) goto done;
    PolyUOp *linear = poly_test_create_linear(ctx, sink);
    if (!linear || linear->op != POLY_OP_LINEAR ||
        !threading_linear_has_only_expected_op(ctx, linear, r->expected_op, r->other_op))
      all_ok = false;
  }
  r->ok = all_ok;

done:
  poly_ctx_destroy(ctx);
  return NULL;
}

TEST(threading, independent_contexts_create_linear) {
  ThreadingLowerGate gate = {.arrived = 0, .generation = 0, .stopped = false};
  int mutex_rc = pthread_mutex_init(&gate.mutex, NULL);
  int cond_rc = mutex_rc == 0 ? pthread_cond_init(&gate.cond, NULL) : -1;
  ThreadingLowerResult a = {
      .gate = &gate,
      .expected_op = POLY_OP_ADD,
      .other_op = POLY_OP_MUL,
  };
  ThreadingLowerResult b = {
      .gate = &gate,
      .expected_op = POLY_OP_MUL,
      .other_op = POLY_OP_ADD,
  };
  pthread_t ta, tb;
  int create_a = cond_rc == 0 ? pthread_create(&ta, NULL, threading_linear_worker, &a) : -1;
  int create_b = create_a == 0 ? pthread_create(&tb, NULL, threading_linear_worker, &b) : -1;
  if (create_a == 0 && create_b != 0) {
    pthread_mutex_lock(&gate.mutex);
    gate.stopped = true;
    gate.arrived = 0;
    gate.generation++;
    pthread_cond_broadcast(&gate.cond);
    pthread_mutex_unlock(&gate.mutex);
  }
  int join_a = create_a == 0 ? pthread_join(ta, NULL) : -1;
  int join_b = create_b == 0 ? pthread_join(tb, NULL) : -1;
  if (cond_rc == 0) pthread_cond_destroy(&gate.cond);
  if (mutex_rc == 0) pthread_mutex_destroy(&gate.mutex);

  ASSERT_INT_EQ(mutex_rc, 0);
  ASSERT_INT_EQ(cond_rc, 0);
  ASSERT_INT_EQ(create_a, 0);
  ASSERT_INT_EQ(create_b, 0);
  ASSERT_INT_EQ(join_a, 0);
  ASSERT_INT_EQ(join_b, 0);
  ASSERT_TRUE(a.ok);
  ASSERT_TRUE(b.ok);
  PASS();
}

typedef struct {
  PolyUPat *pat;
  bool creator_ok;
  bool consumer_ok;
} ThreadingPatHandoff;

static PolyUOp *threading_upat_unwrap(
    PolyCtx *ctx,
    PolyUOp *matched,
    const PolyBindings *bindings
) {
  (void)ctx;
  (void)matched;
  return poly_bind(bindings, "x");
}

static void *threading_upat_creator(void *opaque) {
  ThreadingPatHandoff *handoff = opaque;
  handoff->pat = poly_upat_op1(POLY_OP_NEG, poly_upat_any("x"), NULL);
  handoff->creator_ok = handoff->pat != NULL;
  return NULL;
}

static void *threading_upat_consumer(void *opaque) {
  ThreadingPatHandoff *handoff = opaque;
  PolyUPat *pat = handoff->pat;
  PolyRule rule = {.pat = pat, .fn = threading_upat_unwrap};
  PolyPatternMatcher *pm = pat ? poly_pm_new(&rule, 1) : NULL;
  PolyCtx *ctx = pm ? poly_ctx_new() : NULL;
  PolyUOp *one = ctx ? poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, poly_arg_float(1.0)) : NULL;
  PolyUOp *neg = one ? poly_uop1(ctx, POLY_OP_NEG, POLY_FLOAT32, one, poly_arg_none()) : NULL;
  PolyUOp *rewritten = neg ? poly_pm_rewrite(pm, ctx, neg) : NULL;
  handoff->consumer_ok = rewritten == one;

  poly_pm_destroy(pm);
  poly_upat_free(pat);
  poly_ctx_destroy(ctx);
  return NULL;
}

TEST(threading, public_pattern_survives_creator_thread_exit) {
  ThreadingPatHandoff handoff = {0};
  pthread_t creator, consumer;
  int create_creator = pthread_create(&creator, NULL, threading_upat_creator, &handoff);
  int join_creator = create_creator == 0 ? pthread_join(creator, NULL) : -1;
  int create_consumer =
      join_creator == 0 ? pthread_create(&consumer, NULL, threading_upat_consumer, &handoff) : -1;
  int join_consumer = create_consumer == 0 ? pthread_join(consumer, NULL) : -1;

  ASSERT_INT_EQ(create_creator, 0);
  ASSERT_INT_EQ(join_creator, 0);
  ASSERT_INT_EQ(create_consumer, 0);
  ASSERT_INT_EQ(join_consumer, 0);
  ASSERT_TRUE(handoff.creator_ok);
  ASSERT_TRUE(handoff.consumer_ok);
  PASS();
}

typedef struct {
  bool ok;
} ThreadingPatCacheResult;

static void *threading_upat_cache_worker(void *opaque) {
  ThreadingPatCacheResult *result = opaque;
  PolyUPat *pat = poly_upat_op1(POLY_OP_NEG, poly_upat_any("x"), NULL);
  PolyRule rule = {.pat = pat, .fn = threading_upat_unwrap};
  PolyPatternMatcher *pm = pat ? poly_pm_new(&rule, 1) : NULL;
  if (!pm) {
    poly_upat_free(pat);
    return NULL;
  }
  result->ok = poly_pm_thread_cache(pm) == pm;
  return NULL;
}

TEST(threading, compiler_pattern_cache_releases_at_thread_exit) {
  ThreadingPatCacheResult result = {0};
  pthread_t worker;
  ASSERT_INT_EQ(pthread_create(&worker, NULL, threading_upat_cache_worker, &result), 0);
  ASSERT_INT_EQ(pthread_join(worker, NULL), 0);
  ASSERT_TRUE(result.ok);
  PASS();
}

enum { POOL_CALLERS = 4, POOL_ELEMENTS = 1 << 19 };

typedef struct {
  PolyCtx *ctx;
  PolyUOp *linear, *out;
  float *input, *result;
  pthread_barrier_t *barrier;
  int id;
} PoolCaller;

static void *threading_pool_worker(void *opaque) {
  PoolCaller *c = opaque;
  bool ok = true;
  for (int wave = 0; wave < 12; wave++) {
    float x = 1 + c->id + wave * POOL_CALLERS;
    for (int i = 0; i < POOL_ELEMENTS; i++)
      c->input[i] = x;
    pthread_barrier_wait(c->barrier);
    ok &= poly_run_linear(c->ctx, c->linear, NULL, 0, NULL, 0, true, true, false) == 0;
    ok &= poly_buffer_read(c->ctx, c->out, c->result, POOL_ELEMENTS * sizeof(float)) == 0;
    for (int i = 0; i < POOL_ELEMENTS; i++)
      ok &= c->result[i] == x * x;
  }
  return (void *)(uintptr_t)ok;
}

static bool threading_pool_contention(PolyDevice device) {
  pthread_barrier_t barrier;
  pthread_t threads[POOL_CALLERS];
  PoolCaller callers[POOL_CALLERS] = {0};
  if (pthread_barrier_init(&barrier, NULL, POOL_CALLERS)) return false;
  char *saved = getenv("NUM_CPU_THREADS") ? strdup(getenv("NUM_CPU_THREADS")) : NULL;
  char *enabled = getenv("THREADS") ? strdup(getenv("THREADS")) : NULL;
  setenv("NUM_CPU_THREADS", "2", 1);
  setenv("THREADS", "1", 1);
  bool ok = true;
  for (int i = 0; i < POOL_CALLERS && ok; i++) {
    PoolCaller *c = &callers[i];
    c->barrier = &barrier;
    c->id = i;
    c->ctx = poly_ctx_new();
    c->input = calloc(POOL_ELEMENTS, sizeof(float));
    c->result = calloc(POOL_ELEMENTS, sizeof(float));
    if (!c->ctx || !c->input || !c->result) {
      ok = false;
      break;
    }
    PolyCtx *ctx = c->ctx;
    poly_ctx_set_preferred_device(ctx, device);
    PolyUOp *a = poly_test_buffer_on_device(ctx, POLY_FLOAT32, POOL_ELEMENTS, device);
    c->out = poly_test_buffer_on_device(ctx, POLY_FLOAT32, POOL_ELEMENTS, device);
    PolyUOp *value = poly_uop_alu2(ctx, POLY_OP_MUL, a, a);
    PolyUOp *sink = poly_uop_sink1(ctx, poly_uop_store_val(ctx, c->out, value));
    c->linear = poly_compile_linear(ctx, poly_test_create_linear(ctx, sink), 0);
    PolyUOp *program = poly_test_linear_call_body(c->linear, 0);
    const PolyProgramInfo *info = program ? poly_program_info(ctx, program) : NULL;
    /* A small or serial kernel would never reach the shared pool. */
    ok = info && info->global_size[0] == 2 &&
         poly_buffer_set(ctx, a, c->input, POOL_ELEMENTS * sizeof(float), device) == 0 &&
         poly_run_linear(ctx, c->linear, NULL, 0, NULL, 0, true, true, false) == 0;
  }
  if (ok) {
    /* A stuck process-wide pool cannot be reused by subsequent tests. */
    alarm(20);
    for (int i = 0; i < POOL_CALLERS; i++)
      if (pthread_create(&threads[i], NULL, threading_pool_worker, &callers[i])) abort();
    for (int i = 0; i < POOL_CALLERS; i++) {
      void *result = NULL;
      if (pthread_join(threads[i], &result)) abort();
      ok &= (uintptr_t)result != 0;
    }
    alarm(0);
  }
  pthread_barrier_destroy(&barrier);
  for (int i = 0; i < POOL_CALLERS; i++) {
    if (callers[i].ctx) poly_ctx_destroy(callers[i].ctx);
    free(callers[i].input);
    free(callers[i].result);
  }
  if (saved)
    setenv("NUM_CPU_THREADS", saved, 1);
  else
    unsetenv("NUM_CPU_THREADS");
  free(saved);
  if (enabled)
    setenv("THREADS", enabled, 1);
  else
    unsetenv("THREADS");
  free(enabled);
  return ok;
}

TEST(threading, concurrent_cpu_pool_launches) {
  ASSERT_TRUE(threading_pool_contention(POLY_DEVICE_CPU));
  PASS();
}

#ifdef POLY_HAS_X86
TEST(threading, concurrent_x86_pool_launches) {
  ASSERT_TRUE(threading_pool_contention(POLY_DEVICE_X86));
  PASS();
}
#endif
