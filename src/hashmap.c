/*
 * hashmap.c — Open-addressing hash map (Robin Hood hashing)
 *
 * Used for CSE deduplication: key is (op, dtype, src[], arg),
 * value is the existing UOp pointer.
 */

#include "polygrad.h"
#include "hashmap.h"
#include "compiler_query.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  uint32_t hash;
  bool occupied;
  const void *key;
  void *value;
} PolyMapEntry;

struct PolyMap {
  PolyMapEntry *entries;
  size_t cap;
  size_t len;
};

static void poly_map_oom(void) {
  fprintf(stderr, "polygrad: hashmap allocation failed\n");
  abort();
}

static size_t probe_distance(PolyMap *m, uint32_t hash, size_t slot) {
  size_t ideal = hash & (m->cap - 1);
  return (slot + m->cap - ideal) & (m->cap - 1);
}

static PolyMap *map_try_new(size_t initial_cap) {
  if (initial_cap < 16) initial_cap = 16;
  /* round up to power of 2 */
  size_t cap = 1;
  while (cap < initial_cap) {
    if (cap > SIZE_MAX / 2) return NULL;
    cap <<= 1;
  }
  if (cap > SIZE_MAX / sizeof(PolyMapEntry)) return NULL;

  PolyMap *m = poly_compiler_malloc(sizeof(PolyMap));
  if (!m) return NULL;
  m->entries = poly_compiler_calloc(cap, sizeof(PolyMapEntry));
  if (!m->entries) {
    free(m);
    return NULL;
  }
  m->cap = cap;
  m->len = 0;
  return m;
}

PolyMap *poly_map_try_new(size_t initial_cap) {
  return map_try_new(initial_cap);
}

PolyMap *poly_map_new(size_t initial_cap) {
  PolyMap *m = map_try_new(initial_cap);
  if (!m && !poly_compiler_query_fail()) poly_map_oom();
  return m;
}

void poly_map_destroy(PolyMap *m) {
  if (!m) return;
  free(m->entries);
  free(m);
}

size_t poly_map_len(PolyMap *m) {
  return m ? m->len : 0;
}

/* Constructor/growth cap <= SIZE_MAX / sizeof(PolyMapEntry), so load-factor
 * multiplications below cannot overflow (entries are larger than four bytes). */
static bool map_try_grow(PolyMap *m);

void *poly_map_get(
    PolyMap *m,
    uint32_t hash,
    const void *key,
    bool (*eq)(const void *a, const void *b)
) {
  if (!m) return NULL;
  size_t slot = hash & (m->cap - 1);
  size_t dist = 0;
  for (;;) {
    PolyMapEntry *e = &m->entries[slot];
    if (!e->occupied) return NULL;
    if (probe_distance(m, e->hash, slot) < dist) return NULL;
    if (e->hash == hash && eq(e->key, key)) return e->value;
    slot = (slot + 1) & (m->cap - 1);
    dist++;
  }
}

/* Both checked and legacy insertion keep the original hot loop inline. An
 * out-of-line shared body adds a second register-save/call frame per insertion. */
static inline __attribute__((always_inline)) void map_insert(
    PolyMap *m,
    uint32_t hash,
    const void *key,
    void *value,
    bool (*eq)(const void *a, const void *b)
) {
  size_t slot = hash & (m->cap - 1);
  PolyMapEntry incoming = {.hash = hash, .key = key, .value = value, .occupied = true};
  size_t dist = 0;

  for (;;) {
    PolyMapEntry *e = &m->entries[slot];
    if (!e->occupied) {
      *e = incoming;
      m->len++;
      return;
    }
    /* update existing key */
    if (e->hash == hash && eq(e->key, key)) {
      e->value = value;
      return;
    }
    /* Robin Hood: swap if current entry is richer */
    size_t existing_dist = probe_distance(m, e->hash, slot);
    if (existing_dist < dist) {
      PolyMapEntry tmp = *e;
      *e = incoming;
      incoming = tmp;
      dist = existing_dist;
    }
    slot = (slot + 1) & (m->cap - 1);
    dist++;
  }
}

bool poly_map_try_set(
    PolyMap *m,
    uint32_t hash,
    const void *key,
    void *value,
    bool (*eq)(const void *a, const void *b)
) {
  if (!m || (m->len * 4 >= m->cap * 3 && !map_try_grow(m))) {
    poly_compiler_query_fail();
    return false;
  }
  map_insert(m, hash, key, value, eq);
  return true;
}

void poly_map_set(
    PolyMap *m,
    uint32_t hash,
    const void *key,
    void *value,
    bool (*eq)(const void *a, const void *b)
) {
  if (!m || (m->len * 4 >= m->cap * 3 && !map_try_grow(m))) {
    if (!poly_compiler_query_fail()) poly_map_oom();
    return;
  }
  map_insert(m, hash, key, value, eq);
}

void poly_map_remove(
    PolyMap *m,
    uint32_t hash,
    const void *key,
    bool (*eq)(const void *a, const void *b)
) {
  if (!m) return;
  size_t slot = hash & (m->cap - 1);
  size_t dist = 0;
  for (;;) {
    PolyMapEntry *e = &m->entries[slot];
    if (!e->occupied) return;
    if (probe_distance(m, e->hash, slot) < dist) return;
    if (e->hash == hash && eq(e->key, key)) {
      /* found: backward-shift delete */
      m->len--;
      for (;;) {
        size_t next = (slot + 1) & (m->cap - 1);
        PolyMapEntry *ne = &m->entries[next];
        if (!ne->occupied || probe_distance(m, ne->hash, next) == 0) {
          m->entries[slot].occupied = false;
          return;
        }
        m->entries[slot] = *ne;
        slot = next;
      }
    }
    slot = (slot + 1) & (m->cap - 1);
    dist++;
  }
}

void poly_map_retain(
    PolyMap *m,
    bool (*keep)(const void *key, void *value, void *data),
    void *data
) {
  if (!m || !m->len || !keep) return;
  /* Start after an empty slot so even a wrapping probe cluster is visited
   * once in order. The load factor guarantees at least one such slot. */
  size_t slot = 0, holes = 0;
  while (m->entries[slot].occupied)
    slot++;
  for (size_t i = 1; i < m->cap; i++) {
    slot = (slot + 1) & (m->cap - 1);
    PolyMapEntry *e = &m->entries[slot];
    if (!e->occupied) {
      holes = 0;
    } else if (!keep(e->key, e->value, data)) {
      e->occupied = false;
      m->len--;
      holes++;
    } else if (holes) {
      /* Robin Hood insertion orders home slots within a cluster. Shift
       * across the preceding holes, stopping at this entry's home. Earlier
       * holes are now unreachable by all later entries in the cluster. */
      size_t distance = probe_distance(m, e->hash, slot);
      if (holes > distance) holes = distance;
      if (holes) {
        m->entries[(slot - holes) & (m->cap - 1)] = *e;
        e->occupied = false;
      }
    }
  }
}

void poly_map_clear(PolyMap *m) {
  if (!m) return;
  memset(m->entries, 0, m->cap * sizeof(PolyMapEntry));
  m->len = 0;
}

void poly_map_foreach(PolyMap *m, PolyMapIterFn fn, void *userdata) {
  if (!m || !fn) return;
  for (size_t i = 0; i < m->cap; i++) {
    if (m->entries[i].occupied) fn(m->entries[i].key, m->entries[i].value, userdata);
  }
}

static bool map_try_grow(PolyMap *m) {
  size_t old_cap = m->cap;
  PolyMapEntry *old = m->entries;
  size_t new_cap = old_cap * 2;
  if (new_cap <= old_cap || new_cap > SIZE_MAX / sizeof(PolyMapEntry)) return false;

  PolyMapEntry *entries = poly_compiler_calloc(new_cap, sizeof(PolyMapEntry));
  if (!entries) return false;
  m->entries = entries;
  m->cap = new_cap;
  m->len = 0;

  for (size_t i = 0; i < old_cap; i++) {
    if (old[i].occupied) {
      /* re-insert with identity equality (key pointer comparison) */
      size_t slot = old[i].hash & (new_cap - 1);
      PolyMapEntry incoming = old[i];
      size_t dist = 0;
      for (;;) {
        PolyMapEntry *e = &m->entries[slot];
        if (!e->occupied) {
          *e = incoming;
          m->len++;
          break;
        }
        size_t existing_dist = (slot + new_cap - (e->hash & (new_cap - 1))) & (new_cap - 1);
        if (existing_dist < dist) {
          PolyMapEntry tmp = *e;
          *e = incoming;
          incoming = tmp;
          dist = existing_dist;
        }
        slot = (slot + 1) & (new_cap - 1);
        dist++;
      }
    }
  }
  free(old);
  return true;
}
