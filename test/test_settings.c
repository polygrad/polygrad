#define _GNU_SOURCE
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

static int environment_reads;
static char *counted_getenv(const char *name) {
  environment_reads++;
  return getenv(name);
}

/* Instrument the owning implementation, without interposing on libc or the
 * sanitizer. Explicit policy reads must not consult the process environment. */
#define getenv counted_getenv
#include "../src/utils.c"
#undef getenv

int main(void) {
  assert(setenv("POLY_DEBUG", "4", 1) == 0);
  assert(poly_debug_level() == 4);
  assert(setenv("POLY_DEBUG", "5", 1) == 0);
  assert(poly_debug_level() == 5);
  assert(poly_set_debug_level(0) == 0);
  environment_reads = 0;
  for (int i = 0; i < 1000; i++)
    assert(!poly_debug_at_least(1));
  assert(environment_reads == 0);
  assert(poly_set_debug_level(7) == 0);
  assert(poly_debug_level() == 7);
  assert(poly_set_debug_level(0) == 0);
  assert(poly_debug_level() == 0);

  PolyIntSetting live = {0}, cached = {0};
  assert(setenv("POLY_TEST_SETTING", "12", 1) == 0);
  assert(poly_int_setting_get(&live, "POLY_TEST_SETTING", 0, false) == 12);
  assert(poly_int_setting_get(&cached, "POLY_TEST_SETTING", 0, true) == 12);
  assert(setenv("POLY_TEST_SETTING", "23", 1) == 0);
  assert(poly_int_setting_get(&live, "POLY_TEST_SETTING", 0, false) == 23);
  environment_reads = 0;
  assert(poly_int_setting_get(&cached, "POLY_TEST_SETTING", 0, true) == 12);
  poly_int_setting_set(&live, INT_MIN);
  assert(poly_int_setting_get(&live, "POLY_TEST_SETTING", 0, false) == INT_MIN);
  poly_int_setting_set(&live, INT_MAX);
  assert(poly_int_setting_get(&live, "POLY_TEST_SETTING", 0, false) == INT_MAX);
  assert(environment_reads == 0);
  puts("settings: live environment, cached values, overrides and zero environment reads passed");
  return 0;
}
