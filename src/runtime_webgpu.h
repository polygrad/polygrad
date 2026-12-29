#ifndef POLY_RUNTIME_WEBGPU_H
#define POLY_RUNTIME_WEBGPU_H

#include "polygrad.h"
#include "device.h"
#include "engine/schedule.h"

#ifdef __cplusplus
extern "C" {
#endif

/* C equivalent of Tinygrad Target.arch membership for shader-f16. */
bool poly_webgpu_supports_float16(void);
bool poly_webgpu_supports_timing(void);
int poly_webgpu_storage_buffer_limit(void);

#ifdef __EMSCRIPTEN__
/* Nested scopes share an encoder. The outer end submits or discards pending
 * commands and reports validation errors before callers publish results. */
void poly_webgpu_batch_begin(void);
int poly_webgpu_batch_end(int success);
int poly_webgpu_memset_zero(uintptr_t handle, size_t nbytes);
/* Optional execution_status closes the caller's outer batch and joins its
 * validation with mapping. Transport failure does not change that status. */
int poly_webgpu_read_buffers(
    const PolyBuffer **srcs,
    void **dsts,
    const size_t *sizes,
    int n,
    int *execution_status
);
uintptr_t poly_webgpu_create_buffer_view(uintptr_t base_handle, size_t byte_offset, size_t nbytes);

int poly_webgpu_lower_item(
    PolyCtx *ctx,
    PolyUOp *scheduled_root,
    const char *fn_name,
    PolyRunner *out
);
char *poly_webgpu_render_source(PolyCtx *ctx, PolyUOp *program, const char *fn_name);
int poly_webgpu_execute(PolyRunner *runner, void **args, int n_args);
void poly_webgpu_free_runner(PolyRunner *runner);
const PolyAllocator *poly_webgpu_get_allocator(void);
#endif

#ifdef __cplusplus
}
#endif

#endif
