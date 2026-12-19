/* utils.h -- generic C utilities, no polygrad dependencies.
 *
 * Tinygrad centralizes verbosity behind a single numeric DEBUG level and
 * gates renderer/runtime dumps off DEBUG >= N. Polygrad historically used
 * scattered POLY_DEBUG_* booleans; these helpers provide the same shared
 * numeric mechanism for the core C paths.
 */

#ifndef POLY_UTILS_H
#define POLY_UTILS_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

/* SHA-256 content identity; output is 32 bytes in standard big-endian order. */
void poly_sha256(const void *data, size_t size, uint8_t out[32]);

/* Allow graph walks to mix one pointer per edge without an external call. */
static inline uint32_t poly_ptr_hash_inline(const void *p) {
  /* UOp/map caches are keyed by pointer identity. Keep the mixer width
   * explicitly 64-bit: on wasm32 `uintptr_t` is only 32-bit, and shifting it
   * by 33 is undefined C. That broke the pointer-hash distribution exactly in
   * the rewrite passes that rely on pointer-keyed PolyMaps. */
  uint64_t x = (uint64_t)(uintptr_t)p;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return (uint32_t)x;
}
bool poly_ptr_eq(const void *a, const void *b);
uint32_t poly_ptr_hash(const void *p);

/* Owned formatted string, sized from the complete output; NULL on failure. */
char *poly_strfmt(const char *format, ...) __attribute__((format(printf, 1, 2)));

/* Tinygrad-style env helpers */
/* Absent keys use the default; malformed/out-of-int-range values report to
 * stderr and use the default. This is not an exception/error-return API. */
int poly_getenv_int(const char *key, int default_value);
/* Shared CPU/X86 worker budget: explicit override, cgroup quota, affinity. */
int poly_cpu_thread_count(void);
bool poly_getenv_flag(const char *key);
bool poly_getenv_flag_default(const char *key, bool default_value);

/* Library-wide integer policy (one copy per Wasm module). Publication is
 * synchronized; overlapping scoped changes still require caller coordination.
 * A zero-initialized setting reads the environment until cached or assigned.
 * Published reads are atomic without taking the writer lock. Access these
 * fields only through the setting API after initialization. */
typedef struct {
  int value;
  bool initialized;
} PolyIntSetting;
bool poly_int_setting_peek(PolyIntSetting *setting, int *value);
int poly_int_setting_get(PolyIntSetting *setting, const char *name, int fallback, bool cache);
void poly_int_setting_set(PolyIntSetting *setting, int value);

/* Shared debug level. Fallback order:
 *   1. POLY_DEBUG
 *   2. DEBUG
 *   3. default 0
 */
int poly_debug_level(void);
int poly_set_debug_level(int value);
bool poly_debug_at_least(int level);
double poly_now_ms(void);

/* C equivalent of search._try_compile's scoped alarm. Zero disables it;
 * native driver calls are checked on return, never signal-longjmp'd. */
extern _Thread_local double poly_compile_deadline_ms;
static inline bool poly_compile_timed_out(void) {
  return poly_compile_deadline_ms > 0 && poly_now_ms() >= poly_compile_deadline_ms;
}

/* Compiler debug thresholds (levels 4/5/6 follow pinned Tinygrad):
 *   DEBUG >= 4 : rendered kernels (or POLY_DUMP_KERNELS=1)
 *   DEBUG >= 5 : input sink; POLY_DUMP_GRAPHS=1 enables every pass
 *   DEBUG >= 6 : same compiler dumps as 5; detailed traces require explicit flags
 */
bool poly_dump_kernels_enabled(void); /* POLY_DUMP_KERNELS or DEBUG >= 4 */
bool poly_dump_graph_enabled(void); /* Input at DEBUG >= 5; all passes with POLY_DUMP_GRAPHS. */
bool poly_dump_linear_enabled(void); /* Extended internal tracing: POLY_DUMP_LINEAR. */
bool poly_debug_linearize_enabled(void); /* Final linear sequence: DEBUG_LINEARIZE. */

#endif /* POLY_UTILS_H */
