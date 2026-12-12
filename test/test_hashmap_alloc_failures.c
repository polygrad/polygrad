#include <assert.h>
#include <stdio.h>
#include "fail_allocation.h"
#include "../src/hashmap.c"

static bool same_key(const void *a, const void *b) {
  return a == b;
}

int main(void) {
  for (int i = 0; i < 2; i++) {
    fail_allocation_at(i);
    assert(poly_map_try_new(16) == NULL);
    assert(allocation_count == i + 1);
  }
  fail_allocation_at(-1);
  assert(poly_map_try_new(SIZE_MAX) == NULL);
  assert(allocation_count == 0);

  int keys[13], values[13];
  PolyMap *map = poly_map_try_new(16);
  assert(map);
  for (int i = 0; i < 12; i++) {
    values[i] = i;
    /* Deliberate collisions exercise the rehash, not just empty buckets. */
    assert(poly_map_try_set(map, 0, &keys[i], &values[i], same_key));
  }
  for (int update = 0; update < 2; update++) {
    fail_allocation_at(0);
    int key = update ? 3 : 12;
    assert(!poly_map_try_set(map, 0, &keys[key], &values[12], same_key));
    assert(allocation_count == 1 && poly_map_len(map) == 12);
    for (int i = 0; i < 12; i++)
      assert(poly_map_get(map, 0, &keys[i], same_key) == &values[i]);
    assert(poly_map_get(map, 0, &keys[12], same_key) == NULL);
  }
  fail_allocation_at(-1);
  assert(poly_map_try_set(map, 0, &keys[12], &values[12], same_key));
  assert(poly_map_len(map) == 13);
  for (int i = 0; i < 13; i++)
    assert(poly_map_get(map, 0, &keys[i], same_key) == &values[i]);
  assert(poly_map_try_set(map, 0, &keys[3], &values[12], same_key));
  assert(poly_map_len(map) == 13);
  assert(poly_map_get(map, 0, &keys[3], same_key) == &values[12]);
  poly_map_destroy(map);
  puts("hashmap: failed construction/growth preserve ownership and entries; retry passed");
  return 0;
}
