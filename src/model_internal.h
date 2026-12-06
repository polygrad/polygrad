#ifndef POLY_MODEL_INTERNAL_H
#define POLY_MODEL_INTERNAL_H

#include "model.h"

/* Unwind a naming scope after a builder has already failed. Unlike the public
 * pop operation, cleanup must not publish success over that failure. */
PolyStatus model_scope_pop_cleanup(PolyModel *inst);

/* Check bundle selection against the portable loader without executing any
 * initializer. Standalone weight exports may still select partial state. */
/* Bundle packaging runs after the Model export operations. Record packaging
 * failures on that same Model, without replacing an earlier export cause. */
void model_set_serialization_error(PolyModel *inst, const char *message);
int model_validate_bundle_export(PolyModel *inst, uint32_t weight_flags);

#endif
