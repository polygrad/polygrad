/* Internal checked map operations for callers with an explicit unwind path. */
#ifndef POLY_HASHMAP_H
#define POLY_HASHMAP_H

#include "core.h"

/* NULL/false means allocation or size failure. A failed insertion leaves all
 * existing entries and the map's length unchanged. The ordinary core.h map
 * entrypoints retain their fatal allocation policy. */
PolyMap *poly_map_try_new(size_t initial_cap);
bool poly_map_try_set(
    PolyMap *m,
    uint32_t hash,
    const void *key,
    void *value,
    bool (*eq)(const void *a, const void *b)
);

/* Filter in place. The predicate may dispose rejected entries but must
 * neither inspect nor mutate this map during the sweep. */
void poly_map_retain(
    PolyMap *m,
    bool (*keep)(const void *key, void *value, void *data),
    void *data
);

#endif
