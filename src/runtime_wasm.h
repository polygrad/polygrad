#ifndef POLY_RUNTIME_WASM_H
#define POLY_RUNTIME_WASM_H

#include "polygrad.h"
#include "device.h"
#include "engine/schedule.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __EMSCRIPTEN__
/* Borrow for one synchronous JS copy. NULL requests the ordinary checked read. */
const void *poly_wasm_buffer_read_ptr(PolyCtx *ctx, PolyUOp *buf, size_t nbytes);
int poly_browser_host_copy_out(uintptr_t src_buffer_key, void *dst_ptr, size_t nbytes);
int poly_browser_host_copy_in(uintptr_t dst_buffer_key, const void *src_ptr, size_t nbytes);

int poly_wasm_lower_item(
    PolyCtx *ctx,
    PolyUOp *scheduled_root,
    const char *fn_name,
    PolyRunner *out
);
int poly_wasm_execute(PolyRunner *runner, void **args, int n_args);
void poly_wasm_free_runner(PolyRunner *runner);
/* Snapshot immediately after POLY_EXEC_WASM_TRAP, before releasing the runner. */
void poly_wasm_trap_copy(PolyRunner *runner, PolyDiagnostic *diagnostic);
const PolyAllocator *poly_wasm_get_allocator(void);
#endif

#ifdef __cplusplus
}
#endif

#endif
