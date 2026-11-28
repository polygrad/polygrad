#ifndef POLY_MODEL_INTERNAL_H
#define POLY_MODEL_INTERNAL_H

#include "model.h"

/* Check bundle selection against the portable loader without executing any
 * initializer. Standalone weight exports may still select partial state. */
int model_validate_bundle_export(PolyModel *inst, uint32_t weight_flags);

#endif
