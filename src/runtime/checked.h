/* Internal backend calls carry an explicit borrowed diagnostic. The caller
 * sets severity=0 once; nested calls preserve the first cause. Public ABI
 * callbacks/layouts stay unchanged. No current-context/TLS inference. */
#ifndef POLY_RUNTIME_CHECKED_H
#define POLY_RUNTIME_CHECKED_H
#include "codegen/codegen.h"
#include "error.h"
#include "device.h"
#include "engine/schedule.h"
int poly_backend_ensure_open_in_scope(PolyCtx *ctx, PolyDevice device);
void *poly_allocator_alloc_in_scope(
    PolyCtx *ctx,
    const PolyAllocator *allocator,
    size_t nbytes,
    void *dev_ctx
);
int poly_allocator_copy_in_scope(
    PolyCtx *ctx,
    const PolyAllocator *allocator,
    int (*copy)(const PolyBuffer *, const PolyBuffer *, size_t, void *),
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes
);
int poly_buffer_copy_in_scope(PolyCtx *ctx, PolyBuffer *dst, const PolyBuffer *src);
#ifdef POLY_HAS_CUDA
int poly_cuda_init_checked(PolyDiagnostic *diagnostic);
unsigned long long poly_cuda_alloc_checked(size_t bytes, PolyDiagnostic *diagnostic);
int poly_cuda_copy_htod_checked(
    unsigned long long dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
);
int poly_cuda_copy_dtoh_checked(
    void *dst,
    unsigned long long src,
    size_t bytes,
    PolyDiagnostic *diagnostic
);
int poly_cuda_copy_dtod_checked(
    unsigned long long dst,
    unsigned long long src,
    size_t bytes,
    PolyDiagnostic *diagnostic
);
PolyCudaProgram *poly_compile_cuda_with_binary_checked(
    const char *source,
    const char *fn_name,
    uint8_t **binary,
    int *binary_size,
    int *status,
    PolyDiagnostic *diagnostic
);
int poly_cuda_max_threads_checked(PolyCudaProgram *prog, PolyDiagnostic *diagnostic);
int poly_cuda_launch_timed_checked(
    PolyCudaProgram *prog,
    void **args,
    int n_args,
    int gx,
    int gy,
    int gz,
    int bx,
    int by,
    int bz,
    double *elapsed_us,
    PolyDiagnostic *diagnostic
);
int poly_cuda_launch_checked(
    PolyCudaProgram *prog,
    void **args,
    int n_args,
    int gx,
    int gy,
    int gz,
    int bx,
    int by,
    int bz,
    PolyDiagnostic *diagnostic
);
int poly_cuda_sync_checked(PolyDiagnostic *diagnostic);
int poly_cuda_memset_checked(
    unsigned long long ptr,
    unsigned char val,
    size_t bytes,
    PolyDiagnostic *diagnostic
);
PolyCudaGraph *poly_cuda_graph_create_checked(
    const PolyCudaGraphCallSpec *specs,
    int n_specs,
    PolyDiagnostic *diagnostic
);
int poly_cuda_graph_update_checked(
    PolyCudaGraph *graph,
    const PolyCudaGraphCallSpec *specs,
    int n_specs,
    PolyDiagnostic *diagnostic
);
int poly_cuda_graph_launch_checked(PolyCudaGraph *graph, PolyDiagnostic *diagnostic);
int poly_cuda_graph_launch_timed_checked(
    PolyCudaGraph *graph,
    double *elapsed_us,
    PolyDiagnostic *diagnostic
);
#endif
#ifdef POLY_HAS_HIP
int poly_hip_init_checked(PolyDiagnostic *diagnostic);
void *poly_hip_alloc_checked(size_t bytes, PolyDiagnostic *diagnostic);
int poly_hip_copy_htod_checked(
    void *dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
);
int poly_hip_copy_dtoh_checked(
    void *dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
);
int poly_hip_copy_dtod_checked(
    void *dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
);
PolyHipProgram *poly_compile_hip_checked(
    const char *source,
    const char *fn_name,
    PolyDiagnostic *diagnostic
);
int poly_hip_launch_checked(
    PolyHipProgram *prog,
    void **args,
    int n_args,
    int gx,
    int gy,
    int gz,
    int bx,
    int by,
    int bz,
    PolyDiagnostic *diagnostic
);
int poly_hip_sync_checked(PolyDiagnostic *diagnostic);
int poly_hip_memset_checked(void *ptr, unsigned char val, size_t bytes, PolyDiagnostic *diagnostic);
#endif
#ifdef __EMSCRIPTEN__
void *poly_webgpu_alloc_checked(size_t nbytes, PolyDiagnostic *diagnostic);
int poly_webgpu_allocator_copy_checked(
    int (*copy)(const PolyBuffer *, const PolyBuffer *, size_t, void *),
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t nbytes,
    PolyDiagnostic *diagnostic
);
int poly_webgpu_execute_checked(
    PolyRunner *runner,
    void **args,
    int n_args,
    PolyDiagnostic *diagnostic
);
int poly_webgpu_batch_end_in_scope(PolyCtx *ctx, int success);
int poly_webgpu_read_buffers_checked(
    const PolyBuffer **srcs,
    void **dsts,
    const size_t *sizes,
    int n,
    int *execution_status,
    PolyDiagnostic *diagnostic
);
#endif
#endif
