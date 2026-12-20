/*
 * runtime_cuda.c — CUDA runtime via dlopen (no link-time -lcuda or -lnvrtc)
 *
 * Lazy-loads libcuda.so and libnvrtc.so at runtime, resolves all symbols
 * via dlsym. Provides compilation (NVRTC → PTX → cuModule) and execution.
 */

#ifdef POLY_HAS_CUDA

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "codegen/codegen.h"
#include "runtime/checked.h"
#include "runtime/target.h"
#include "error.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <unistd.h>
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>

/* CUDA driver API types */

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;
typedef void *CUgraph;
typedef void *CUgraphNode;
typedef void *CUgraphExec;
typedef void *CUstream;
typedef void *CUevent;

/* Legacy CUDA driver graph ABI used by pinned tinygrad's generated bindings.
 * Keep this local so HAS_CUDA remains a dlopen-only build with no CUDA-header
 * or link-time libcuda requirement. */
typedef struct {
  CUfunction func;
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  void **kernelParams;
  void **extra;
} PolyCudaKernelNodeParams;

/* Current CUDA_MEMCPY3D_v2 layout used by runtime/graph/cuda.py. */
typedef struct {
  size_t srcXInBytes, srcY, srcZ, srcLOD;
  int srcMemoryType;
  void *srcHost;
  CUdeviceptr srcDevice;
  void *srcArray;
  void *reserved0;
  size_t srcPitch, srcHeight;
  size_t dstXInBytes, dstY, dstZ, dstLOD;
  int dstMemoryType;
  void *dstHost;
  CUdeviceptr dstDevice;
  void *dstArray;
  void *reserved1;
  size_t dstPitch, dstHeight, WidthInBytes, Height, Depth;
} PolyCudaMemcpy3D;

#define CU_MEMORYTYPE_DEVICE 2

/* CUresult codes we check */
#define CUDA_SUCCESS 0

/* cuDeviceGetAttribute IDs (used instead of deprecated cuDeviceComputeCapability) */
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_DEVICE_ATTRIBUTE_WARP_SIZE 10
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE 38
#define CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO 87
#define CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK 0

/* NVRTC types */

typedef int nvrtcResult;
typedef void *nvrtcProgram;

#define NVRTC_SUCCESS 0

/* PolyCudaProgram struct (forward-declared in codegen.h) */

struct PolyCudaProgram {
  void *module; /* CUmodule */
  void *function; /* CUfunction */
};

/* Function pointer typedefs */

/* CUDA driver */
typedef CUresult (*cuInit_fn)(unsigned int);
typedef CUresult (*cuDeviceGet_fn)(CUdevice *, int);
typedef CUresult (*cuCtxCreate_v2_fn)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*cuCtxPushCurrent_v2_fn)(CUcontext);
typedef CUresult (*cuCtxPopCurrent_v2_fn)(CUcontext *);
typedef CUresult (*cuCtxDestroy_v2_fn)(CUcontext);
typedef CUresult (*cuDeviceGetAttribute_fn)(int *, int, CUdevice);
typedef CUresult (*cuMemAlloc_v2_fn)(CUdeviceptr *, size_t);
typedef CUresult (*cuMemFree_v2_fn)(CUdeviceptr);
typedef CUresult (*cuMemcpyHtoD_v2_fn)(CUdeviceptr, const void *, size_t);
typedef CUresult (*cuMemcpyDtoH_v2_fn)(void *, CUdeviceptr, size_t);
typedef CUresult (*cuMemcpyDtoD_v2_fn)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (*cuModuleLoadData_fn)(CUmodule *, const void *);
typedef CUresult (*cuModuleGetFunction_fn)(CUfunction *, CUmodule, const char *);
typedef CUresult (*cuFuncGetAttribute_fn)(int *, int, CUfunction);
typedef CUresult (*cuLaunchKernel_fn
)(CUfunction,
  unsigned int,
  unsigned int,
  unsigned int,
  unsigned int,
  unsigned int,
  unsigned int,
  unsigned int,
  void *,
  void **,
  void **);
typedef CUresult (*cuCtxSynchronize_fn)(void);
typedef CUresult (*cuMemsetD8_v2_fn)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*cuModuleUnload_fn)(CUmodule);
typedef CUresult (*cuEventCreate_fn)(CUevent *, unsigned int);
typedef CUresult (*cuEventRecord_fn)(CUevent, CUstream);
typedef CUresult (*cuEventSynchronize_fn)(CUevent);
typedef CUresult (*cuEventElapsedTime_fn)(float *, CUevent, CUevent);
typedef CUresult (*cuEventDestroy_v2_fn)(CUevent);
typedef CUresult (*cuGraphCreate_fn)(CUgraph *, unsigned int);
typedef CUresult (*cuGraphAddKernelNode_fn
)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, const PolyCudaKernelNodeParams *);
typedef CUresult (*cuGraphAddMemcpyNode_fn
)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, const PolyCudaMemcpy3D *, CUcontext);
typedef CUresult (*cuGraphInstantiate_v2_fn)(CUgraphExec *, CUgraph, CUgraphNode *, char *, size_t);
typedef CUresult (*cuGraphExecKernelNodeSetParams_fn
)(CUgraphExec, CUgraphNode, const PolyCudaKernelNodeParams *);
typedef CUresult (*cuGraphExecMemcpyNodeSetParams_fn
)(CUgraphExec, CUgraphNode, const PolyCudaMemcpy3D *, CUcontext);
typedef CUresult (*cuGraphLaunch_fn)(CUgraphExec, CUstream);
typedef CUresult (*cuGraphDestroy_fn)(CUgraph);
typedef CUresult (*cuGraphExecDestroy_fn)(CUgraphExec);

/* NVRTC */
typedef nvrtcResult (*nvrtcVersion_fn)(int *, int *);
typedef nvrtcResult (*nvrtcCreateProgram_fn
)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
typedef nvrtcResult (*nvrtcCompileProgram_fn)(nvrtcProgram, int, const char *const *);
typedef nvrtcResult (*nvrtcGetProgramLogSize_fn)(nvrtcProgram, size_t *);
typedef nvrtcResult (*nvrtcGetProgramLog_fn)(nvrtcProgram, char *);
typedef nvrtcResult (*nvrtcGetPTXSize_fn)(nvrtcProgram, size_t *);
typedef nvrtcResult (*nvrtcGetPTX_fn)(nvrtcProgram, char *);
typedef nvrtcResult (*nvrtcDestroyProgram_fn)(nvrtcProgram *);

/* Loaded symbols */

static struct {
  void *libcuda;
  void *libnvrtc;

  /* driver */
  cuInit_fn cuInit;
  cuDeviceGet_fn cuDeviceGet;
  cuCtxCreate_v2_fn cuCtxCreate_v2;
  cuCtxPushCurrent_v2_fn cuCtxPushCurrent_v2;
  cuCtxPopCurrent_v2_fn cuCtxPopCurrent_v2;
  cuCtxDestroy_v2_fn cuCtxDestroy_v2;
  cuDeviceGetAttribute_fn cuDeviceGetAttribute;
  cuMemAlloc_v2_fn cuMemAlloc_v2;
  cuMemFree_v2_fn cuMemFree_v2;
  cuMemcpyHtoD_v2_fn cuMemcpyHtoD_v2;
  cuMemcpyDtoH_v2_fn cuMemcpyDtoH_v2;
  cuMemcpyDtoD_v2_fn cuMemcpyDtoD_v2;
  cuModuleLoadData_fn cuModuleLoadData;
  cuModuleGetFunction_fn cuModuleGetFunction;
  cuFuncGetAttribute_fn cuFuncGetAttribute;
  cuLaunchKernel_fn cuLaunchKernel;
  cuCtxSynchronize_fn cuCtxSynchronize;
  cuMemsetD8_v2_fn cuMemsetD8_v2;
  cuModuleUnload_fn cuModuleUnload;
  cuEventCreate_fn cuEventCreate;
  cuEventRecord_fn cuEventRecord;
  cuEventSynchronize_fn cuEventSynchronize;
  cuEventElapsedTime_fn cuEventElapsedTime;
  cuEventDestroy_v2_fn cuEventDestroy_v2;
  cuGraphCreate_fn cuGraphCreate;
  cuGraphAddKernelNode_fn cuGraphAddKernelNode;
  cuGraphAddMemcpyNode_fn cuGraphAddMemcpyNode;
  cuGraphInstantiate_v2_fn cuGraphInstantiate_v2;
  cuGraphExecKernelNodeSetParams_fn cuGraphExecKernelNodeSetParams;
  cuGraphExecMemcpyNodeSetParams_fn cuGraphExecMemcpyNodeSetParams;
  cuGraphLaunch_fn cuGraphLaunch;
  cuGraphDestroy_fn cuGraphDestroy;
  cuGraphExecDestroy_fn cuGraphExecDestroy;

  /* nvrtc */
  nvrtcVersion_fn nvrtcVersion;
  nvrtcCreateProgram_fn nvrtcCreateProgram;
  nvrtcCompileProgram_fn nvrtcCompileProgram;
  nvrtcGetProgramLogSize_fn nvrtcGetProgramLogSize;
  nvrtcGetProgramLog_fn nvrtcGetProgramLog;
  nvrtcGetPTXSize_fn nvrtcGetPTXSize;
  nvrtcGetPTX_fn nvrtcGetPTX;
  nvrtcDestroyProgram_fn nvrtcDestroyProgram;
} cuda_api = {0};

/* Lazy singleton state */

/* Published once with CUDA initialization; failed probes can copy it without
 * a mutable global/current-context error channel. */
static PolyDiagnostic cuda_init_error;
static int cuda_result(
    PolyDiagnostic *d,
    int result,
    const char *domain,
    const char *phase,
    const char *function
) {
  if (result != 0 && d && d->severity != 2) {
    char message[256];
    snprintf(message, sizeof(message), "%s failed (%s=%d)", function, domain, result);
    poly_diagnostic_failure(
        d, strcmp(domain, "nvrtc") == 0 ? "NVRTC_ERROR" : "CUDA_ERROR", phase, "cuda", domain,
        result, true, message
    );
  }
  return result;
}
static pthread_once_t cuda_once = PTHREAD_ONCE_INIT;
static int cuda_init_status = -1;
static pthread_once_t cuda_probe_once = PTHREAD_ONCE_INIT;
static CUdevice cuda_device = -1;
static PolyTargetInfo cuda_target = {.total_bytes = SIZE_MAX};
static CUcontext cuda_ctx = NULL;
static int cuda_arch_major = 0;
static int cuda_arch_minor = 0;

/* dlsym helper */

static void *load_sym(void *lib, const char *name) {
  PolyDiagnostic *diagnostic = &cuda_init_error;
  void *sym = dlsym(lib, name);
  if (!sym) {
    const char *cause = dlerror();
    poly_diagnostic_failure(
        diagnostic, "BACKEND_UNAVAILABLE", "device.cuda", "cuda", "dlerror", 0, false, cause
    );
    fprintf(stderr, "polygrad: cuda: dlsym(%s) failed: %s\n", name, cause);
  }
  return sym;
}

/* Load libraries + resolve all symbols */

static bool load_cuda_driver(void) {
  PolyDiagnostic *diagnostic = &cuda_init_error;
  /* Try common library names */
  cuda_api.libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
  if (!cuda_api.libcuda) cuda_api.libcuda = dlopen("libcuda.so", RTLD_LAZY);
  if (!cuda_api.libcuda) {
    const char *cause = dlerror();
    poly_diagnostic_failure(
        diagnostic, "BACKEND_UNAVAILABLE", "device.cuda", "cuda", "dlerror", 0, false, cause
    );
    fprintf(stderr, "polygrad: cuda: cannot load libcuda.so: %s\n", cause);
    return false;
  }

  /* Resolve CUDA driver symbols */
#define LOAD_CUDA(name)                                                                            \
  do {                                                                                             \
    *(void **)&cuda_api.name = load_sym(cuda_api.libcuda, #name);                                  \
    if (!cuda_api.name) return false;                                                              \
  } while (0)

  LOAD_CUDA(cuInit);
  LOAD_CUDA(cuDeviceGet);
  LOAD_CUDA(cuDeviceGetAttribute);
  return true;
}

static bool load_cuda_libs(void) {
  PolyDiagnostic *diagnostic = &cuda_init_error;
  cuda_api.libnvrtc = dlopen("libnvrtc.so.12", RTLD_LAZY);
  if (!cuda_api.libnvrtc) cuda_api.libnvrtc = dlopen("libnvrtc.so", RTLD_LAZY);
  if (!cuda_api.libnvrtc) {
    const char *cause = dlerror();
    poly_diagnostic_failure(
        diagnostic, "BACKEND_UNAVAILABLE", "device.cuda", "cuda", "dlerror", 0, false, cause
    );
    fprintf(stderr, "polygrad: cuda: cannot load libnvrtc.so: %s\n", cause);
    dlclose(cuda_api.libcuda);
    cuda_api.libcuda = NULL;
    return false;
  }

  LOAD_CUDA(cuCtxCreate_v2);
  LOAD_CUDA(cuCtxPushCurrent_v2);
  LOAD_CUDA(cuCtxPopCurrent_v2);
  LOAD_CUDA(cuCtxDestroy_v2);
  LOAD_CUDA(cuMemAlloc_v2);
  LOAD_CUDA(cuMemFree_v2);
  LOAD_CUDA(cuMemcpyHtoD_v2);
  LOAD_CUDA(cuMemcpyDtoH_v2);
  LOAD_CUDA(cuMemcpyDtoD_v2);
  LOAD_CUDA(cuModuleLoadData);
  LOAD_CUDA(cuModuleGetFunction);
  LOAD_CUDA(cuFuncGetAttribute);
  LOAD_CUDA(cuLaunchKernel);
  LOAD_CUDA(cuCtxSynchronize);
  LOAD_CUDA(cuMemsetD8_v2);
  LOAD_CUDA(cuModuleUnload);
  LOAD_CUDA(cuEventCreate);
  LOAD_CUDA(cuEventRecord);
  LOAD_CUDA(cuEventSynchronize);
  LOAD_CUDA(cuEventElapsedTime);
  LOAD_CUDA(cuEventDestroy_v2);

#undef LOAD_CUDA

  /* Pinned graph_split_rewrite only batches when the selected device exposes
   * a graph runtime. Keep these optional so a driver without graph symbols
   * still supports ordinary CUDA PROGRAM launches. */
#define LOAD_CUDA_GRAPH(name) *(void **)&cuda_api.name = dlsym(cuda_api.libcuda, #name)
  LOAD_CUDA_GRAPH(cuGraphCreate);
  LOAD_CUDA_GRAPH(cuGraphAddKernelNode);
  LOAD_CUDA_GRAPH(cuGraphAddMemcpyNode);
  LOAD_CUDA_GRAPH(cuGraphInstantiate_v2);
  LOAD_CUDA_GRAPH(cuGraphExecKernelNodeSetParams);
  LOAD_CUDA_GRAPH(cuGraphExecMemcpyNodeSetParams);
  LOAD_CUDA_GRAPH(cuGraphLaunch);
  LOAD_CUDA_GRAPH(cuGraphDestroy);
  LOAD_CUDA_GRAPH(cuGraphExecDestroy);
#undef LOAD_CUDA_GRAPH

  /* Resolve NVRTC symbols */
#define LOAD_NVRTC(name)                                                                           \
  do {                                                                                             \
    *(void **)&cuda_api.name = load_sym(cuda_api.libnvrtc, #name);                                 \
    if (!cuda_api.name) return false;                                                              \
  } while (0)

  LOAD_NVRTC(nvrtcVersion);
  LOAD_NVRTC(nvrtcCreateProgram);
  LOAD_NVRTC(nvrtcCompileProgram);
  LOAD_NVRTC(nvrtcGetProgramLogSize);
  LOAD_NVRTC(nvrtcGetProgramLog);
  LOAD_NVRTC(nvrtcGetPTXSize);
  LOAD_NVRTC(nvrtcGetPTX);
  LOAD_NVRTC(nvrtcDestroyProgram);

#undef LOAD_NVRTC

  if (poly_debug_at_least(1)) {
    int major = 0, minor = 0;
    Dl_info info = {0};
    char resolved[PATH_MAX];
    /* Report the loaded compiler, not a toolkit path that may select only headers. */
    const char *path = dladdr((void *)cuda_api.nvrtcVersion, &info) ? info.dli_fname : NULL;
    if (path && realpath(path, resolved)) path = resolved;
    if (cuda_api.nvrtcVersion(&major, &minor) == NVRTC_SUCCESS)
      fprintf(
          stderr, "polygrad: cuda: NVRTC %d.%d (%s)\n", major, minor, path ? path : "unknown path"
      );
  }

  return true;
}

static int cuda_attribute(int id) {
  int value = 0;
  if (cuda_api.cuDeviceGetAttribute(&value, id, cuda_device) != CUDA_SUCCESS || value < 0) return 0;
  return value;
}

/* A physical CUDA graph can be scheduled before any tensor is resident.
 * Probe the same device once, independently of NVRTC and context creation. */
static void cuda_probe_device(void) {
  PolyDiagnostic *diagnostic = &cuda_init_error;
  if (!load_cuda_driver()) return;

  CUresult err;

  err = cuda_result(diagnostic, cuda_api.cuInit(0), "cuda", "device.cuda", "cuInit");
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuInit failed (CUresult=%d)\n", err);
    return;
  }

  CUdevice dev;
  err =
      cuda_result(diagnostic, cuda_api.cuDeviceGet(&dev, 0), "cuda", "device.cuda", "cuDeviceGet");
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuDeviceGet failed (CUresult=%d)\n", err);
    return;
  }

  /* Query compute capability via cuDeviceGetAttribute */
  err = cuda_result(
      diagnostic,
      cuda_api.cuDeviceGetAttribute(
          &cuda_arch_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev
      ),
      "cuda", "device.cuda", "cuDeviceGetAttribute"
  );
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuDeviceGetAttribute(MAJOR) failed (CUresult=%d)\n", err);
    return;
  }
  err = cuda_result(
      diagnostic,
      cuda_api.cuDeviceGetAttribute(
          &cuda_arch_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev
      ),
      "cuda", "device.cuda", "cuDeviceGetAttribute"
  );
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuDeviceGetAttribute(MINOR) failed (CUresult=%d)\n", err);
    return;
  }

  cuda_device = dev;
  cuda_target.processors = cuda_attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
  cuda_target.warp_size = cuda_attribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE);
  cuda_target.cache_bytes = (size_t)cuda_attribute(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
  cuda_target.fp32_per_fp64 =
      cuda_attribute(CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO);
  CUresult (*total_mem)(size_t *, CUdevice);
  *(void **)&total_mem = dlsym(cuda_api.libcuda, "cuDeviceTotalMem_v2");
  size_t capacity;
  if (total_mem && total_mem(&capacity, dev) == CUDA_SUCCESS) cuda_target.total_bytes = capacity;
}

PolyTargetInfo poly_cuda_target_info(void) {
  pthread_once(&cuda_probe_once, cuda_probe_device);
  return cuda_target;
}

static void cuda_initialize(void) {
  pthread_once(&cuda_probe_once, cuda_probe_device);
  if (cuda_device < 0 || !load_cuda_libs()) return;
  PolyDiagnostic *diagnostic = &cuda_init_error;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuCtxCreate_v2(&cuda_ctx, 0, cuda_device), "cuda", "device.cuda",
      "cuCtxCreate_v2"
  );
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuCtxCreate_v2 failed (CUresult=%d)\n", err);
    return;
  }
  /* Keep the existing private, process-lifetime context. Creation pushes it
   * onto this thread's stack; detach it before publishing so init never steals
   * a caller's context. Every driver operation below balances push/pop, including
   * errors and destruction. Independent PolyCtx callers can then use any thread. */
  CUcontext popped = NULL;
  err = cuda_result(
      diagnostic, cuda_api.cuCtxPopCurrent_v2(&popped), "cuda", "device.cuda", "cuCtxPopCurrent_v2"
  );
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: initial cuCtxPopCurrent_v2 failed (CUresult=%d)\n", err);
    cuda_result(
        diagnostic, cuda_api.cuCtxDestroy_v2(cuda_ctx), "cuda", "device.cuda", "cuCtxDestroy_v2"
    );
    cuda_ctx = NULL;
    return;
  }
  cuda_init_status = 0;
}

int poly_cuda_init_checked(PolyDiagnostic *diagnostic) {
  pthread_once(&cuda_once, cuda_initialize);
  if (cuda_init_status && diagnostic && diagnostic->severity != 2) *diagnostic = cuda_init_error;
  return cuda_init_status;
}

static bool cuda_enter(PolyDiagnostic *diagnostic) {
  if (poly_cuda_init_checked(diagnostic) != 0) return false;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuCtxPushCurrent_v2(cuda_ctx), "cuda", "device.cuda",
      "cuCtxPushCurrent_v2"
  );
  if (err != CUDA_SUCCESS)
    fprintf(stderr, "polygrad: cuda: cuCtxPushCurrent_v2 failed (CUresult=%d)\n", err);
  return err == CUDA_SUCCESS;
}

static void cuda_leave(PolyDiagnostic *diagnostic) {
  CUcontext popped = NULL;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuCtxPopCurrent_v2(&popped), "cuda", "device.cuda", "cuCtxPopCurrent_v2"
  );
  if (err != CUDA_SUCCESS)
    fprintf(stderr, "polygrad: cuda: cuCtxPopCurrent_v2 failed (CUresult=%d)\n", err);
}

bool poly_cuda_available(void) {
  PolyDiagnostic *diagnostic = NULL;
  return poly_cuda_init_checked(diagnostic) == 0;
}

int poly_cuda_arch_major(void) {
  PolyDiagnostic *diagnostic = NULL;
  poly_cuda_init_checked(diagnostic);
  return cuda_arch_major;
}

int poly_cuda_arch_minor(void) {
  PolyDiagnostic *diagnostic = NULL;
  poly_cuda_init_checked(diagnostic);
  return cuda_arch_minor;
}

unsigned long long poly_cuda_alloc_checked(size_t bytes, PolyDiagnostic *diagnostic) {
  if (!cuda_enter(diagnostic)) return 0;
  CUdeviceptr ptr = 0;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuMemAlloc_v2(&ptr, bytes), "cuda", "allocate.cuda", "cuMemAlloc_v2"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuMemAlloc_v2(%zu) failed (CUresult=%d)\n", bytes, err);
    return 0;
  }
  return (unsigned long long)ptr;
}

void poly_cuda_free(unsigned long long ptr) {
  PolyDiagnostic *diagnostic = NULL;
  if (ptr == 0) return;
  if (!cuda_enter(diagnostic)) return;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuMemFree_v2((CUdeviceptr)ptr), "cuda", "device.cuda", "cuMemFree_v2"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuMemFree_v2 failed (CUresult=%d)\n", err);
  }
}

int poly_cuda_copy_htod_checked(
    unsigned long long dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  if (!cuda_enter(diagnostic)) return -1;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuMemcpyHtoD_v2((CUdeviceptr)dst, src, bytes), "cuda", "transfer.cuda",
      "cuMemcpyHtoD_v2"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuMemcpyHtoD_v2 failed (CUresult=%d)\n", err);
    return -1;
  }
  return 0;
}

int poly_cuda_copy_dtoh_checked(
    void *dst,
    unsigned long long src,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  /* Match tinygrad CUDAAllocator._copyout: readback is an explicit completion
   * boundary for all previously enqueued work in this CUDA context. */
  if (poly_cuda_sync_checked(diagnostic) != 0) return -1;
  if (!cuda_enter(diagnostic)) return -1;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, bytes), "cuda", "transfer.cuda",
      "cuMemcpyDtoH_v2"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuMemcpyDtoH_v2 failed (CUresult=%d)\n", err);
    return -1;
  }
  return 0;
}

int poly_cuda_copy_dtod_checked(
    unsigned long long dst,
    unsigned long long src,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  if (!cuda_enter(diagnostic)) return -1;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuMemcpyDtoD_v2((CUdeviceptr)dst, (CUdeviceptr)src, bytes), "cuda",
      "transfer.cuda", "cuMemcpyDtoD_v2"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuMemcpyDtoD_v2 failed (CUresult=%d)\n", err);
    return -1;
  }
  return 0;
}

PolyCudaProgram *poly_compile_cuda_with_binary_checked(
    const char *source,
    const char *fn_name,
    uint8_t **binary,
    int *binary_size,
    int *status,
    PolyDiagnostic *diagnostic
) {
  if (status) *status = -1;
  if (binary) *binary = NULL;
  if (binary_size) *binary_size = 0;
  if ((binary == NULL) != (binary_size == NULL)) return NULL;
  if (poly_cuda_init_checked(diagnostic) != 0) {
    fprintf(stderr, "polygrad: cuda: compile called but CUDA not initialized\n");
    return NULL;
  }

  nvrtcResult nv_err;
  CUresult cu_err;

  /* NVRTC: source → PTX */

  /* compiler_cuda.nvrtc_check raises CompileError, not RuntimeError. Keep
   * that distinction across the C boundary for BEAM_STRICT_MODE. */
  if (status) *status = -2;

  nvrtcProgram prog = NULL;
  nv_err = cuda_result(
      diagnostic, cuda_api.nvrtcCreateProgram(&prog, source, fn_name, 0, NULL, NULL), "nvrtc",
      "compile.cuda", "nvrtcCreateProgram"
  );
  if (nv_err != NVRTC_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: nvrtcCreateProgram failed (nvrtcResult=%d)\n", nv_err);
    return NULL;
  }

  /* Build --gpu-architecture option from detected compute capability */
  char arch_opt[64];
  snprintf(
      arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", cuda_arch_major,
      cuda_arch_minor
  );

  /* Include path for cuda_fp16.h / cuda_bf16.h.
   * NVRTC doesn't search system include dirs by default. */
  char inc_opt[256] = "";
  const char *cuda_path = getenv("CUDA_PATH");
  if (cuda_path)
    snprintf(inc_opt, sizeof(inc_opt), "-I%s/include", cuda_path);
  else if (access("/usr/local/cuda/include/cuda_fp16.h", 0) == 0)
    snprintf(inc_opt, sizeof(inc_opt), "-I/usr/local/cuda/include");
  else
    snprintf(inc_opt, sizeof(inc_opt), "-I/usr/include");

  const char *opts[] = {arch_opt, inc_opt};
  nv_err = cuda_result(
      diagnostic, cuda_api.nvrtcCompileProgram(prog, 2, opts), "nvrtc", "compile.cuda",
      "nvrtcCompileProgram"
  );
  if (nv_err != NVRTC_SUCCESS) {
    /* Print compilation log */
    size_t log_size = 0;
    cuda_result(
        diagnostic, cuda_api.nvrtcGetProgramLogSize(prog, &log_size), "nvrtc", "compile.cuda",
        "nvrtcGetProgramLogSize"
    );
    if (log_size > 1) {
      char *log = malloc(log_size);
      if (log) {
        /* Log retrieval is best-effort. Never inspect uninitialized bytes or
         * replace the compilation result when retrieval itself fails. */
        if (cuda_api.nvrtcGetProgramLog(prog, log) == NVRTC_SUCCESS) {
          log[log_size - 1] = '\0';
          if (diagnostic)
            poly_diagnostic_text(diagnostic, diagnostic->details, sizeof(diagnostic->details), log);
          fprintf(stderr, "polygrad: cuda: NVRTC compilation failed:\n%s\n", log);
        }
        free(log);
      }
    } else {
      fprintf(stderr, "polygrad: cuda: nvrtcCompileProgram failed (nvrtcResult=%d)\n", nv_err);
    }
    cuda_result(
        diagnostic, cuda_api.nvrtcDestroyProgram(&prog), "nvrtc", "compile.cuda",
        "nvrtcDestroyProgram"
    );
    return NULL;
  }

  /* Extract PTX */
  size_t ptx_size = 0;
  nv_err = cuda_result(
      diagnostic, cuda_api.nvrtcGetPTXSize(prog, &ptx_size), "nvrtc", "compile.cuda",
      "nvrtcGetPTXSize"
  );
  if (nv_err != NVRTC_SUCCESS || ptx_size == 0 || ptx_size > INT_MAX) {
    fprintf(stderr, "polygrad: cuda: nvrtcGetPTXSize failed (nvrtcResult=%d)\n", nv_err);
    cuda_result(
        diagnostic, cuda_api.nvrtcDestroyProgram(&prog), "nvrtc", "compile.cuda",
        "nvrtcDestroyProgram"
    );
    return NULL;
  }

  char *ptx = malloc(ptx_size);
  if (!ptx) {
    if (status) *status = -1;
    poly_diagnostic_failure(
        diagnostic, "OUT_OF_MEMORY", "compile.cuda", "cuda", NULL, 0, false, "PTX allocation failed"
    );
    fprintf(stderr, "polygrad: cuda: malloc(%zu) for PTX failed\n", ptx_size);
    cuda_result(
        diagnostic, cuda_api.nvrtcDestroyProgram(&prog), "nvrtc", "compile.cuda",
        "nvrtcDestroyProgram"
    );
    return NULL;
  }

  nv_err = cuda_result(
      diagnostic, cuda_api.nvrtcGetPTX(prog, ptx), "nvrtc", "compile.cuda", "nvrtcGetPTX"
  );
  cuda_result(
      diagnostic, cuda_api.nvrtcDestroyProgram(&prog), "nvrtc", "compile.cuda",
      "nvrtcDestroyProgram"
  );
  if (nv_err != NVRTC_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: nvrtcGetPTX failed (nvrtcResult=%d)\n", nv_err);
    free(ptx);
    return NULL;
  }

  /* CUDA driver: PTX → module → function */

  if (status) *status = -1;

  if (!cuda_enter(diagnostic)) {
    free(ptx);
    return NULL;
  }
  CUmodule module = NULL;
  cu_err = cuda_result(
      diagnostic, cuda_api.cuModuleLoadData(&module, ptx), "cuda", "compile.cuda",
      "cuModuleLoadData"
  );
  if (cu_err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuModuleLoadData failed (CUresult=%d)\n", cu_err);
    cuda_leave(diagnostic);
    free(ptx);
    return NULL;
  }

  CUfunction function = NULL;
  cu_err = cuda_result(
      diagnostic, cuda_api.cuModuleGetFunction(&function, module, fn_name), "cuda", "compile.cuda",
      "cuModuleGetFunction"
  );
  if (cu_err != CUDA_SUCCESS) {
    fprintf(
        stderr, "polygrad: cuda: cuModuleGetFunction(%s) failed (CUresult=%d)\n", fn_name, cu_err
    );
    cuda_result(
        diagnostic, cuda_api.cuModuleUnload(module), "cuda", "compile.cuda", "cuModuleUnload"
    );
    cuda_leave(diagnostic);
    free(ptx);
    return NULL;
  }

  /* Package result */

  PolyCudaProgram *result = malloc(sizeof(PolyCudaProgram));
  if (!result) {
    poly_diagnostic_failure(
        diagnostic, "OUT_OF_MEMORY", "compile.cuda", "cuda", NULL, 0, false,
        "CUDA program allocation failed"
    );
    cuda_result(
        diagnostic, cuda_api.cuModuleUnload(module), "cuda", "compile.cuda", "cuModuleUnload"
    );
    cuda_leave(diagnostic);
    free(ptx);
    return NULL;
  }
  result->module = module;
  result->function = function;
  cuda_leave(diagnostic);
  /* search.beam_search compares compiler output, not source or module handles.
   * Transfer the PTX only after the complete runnable candidate exists. */
  if (binary) {
    *binary = (uint8_t *)ptx;
    *binary_size = (int)ptx_size;
  } else {
    free(ptx);
  }
  if (status) *status = 0;
  return result;
}

int poly_cuda_max_threads_checked(PolyCudaProgram *prog, PolyDiagnostic *diagnostic) {
  if (!prog || !cuda_enter(diagnostic)) return -1;
  int limit = 0;
  CUresult err = cuda_result(
      diagnostic,
      cuda_api.cuFuncGetAttribute(&limit, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, prog->function),
      "cuda", "compile.cuda", "cuFuncGetAttribute"
  );
  cuda_leave(diagnostic);
  return err == CUDA_SUCCESS ? limit : -1;
}

PolyCudaProgram *poly_compile_cuda(const char *source, const char *fn_name) {
  PolyDiagnostic *diagnostic = NULL;
  return poly_compile_cuda_with_binary_checked(source, fn_name, NULL, NULL, NULL, diagnostic);
}

/* ops_cuda.cu_time_execution is shared by ordinary and graph launches.
 * Keep event lifetime and failure cleanup identical for both paths. */
typedef struct {
  CUevent start, end;
} CudaTiming;

static bool cuda_timing_start(CudaTiming *timer, PolyDiagnostic *diagnostic) {
  return cuda_result(
             diagnostic, cuda_api.cuEventCreate(&timer->start, 0), "cuda", "execute.cuda",
             "cuEventCreate"
         ) == CUDA_SUCCESS &&
         cuda_result(
             diagnostic, cuda_api.cuEventCreate(&timer->end, 0), "cuda", "execute.cuda",
             "cuEventCreate"
         ) == CUDA_SUCCESS &&
         cuda_result(
             diagnostic, cuda_api.cuEventRecord(timer->start, NULL), "cuda", "execute.cuda",
             "cuEventRecord"
         ) == CUDA_SUCCESS;
}

static int cuda_timing_finish(
    CudaTiming *timer,
    int rc,
    double *elapsed_us,
    PolyDiagnostic *diagnostic
) {
  if (rc == 0) {
    float ms = 0;
    if (cuda_result(
            diagnostic, cuda_api.cuEventRecord(timer->end, NULL), "cuda", "execute.cuda",
            "cuEventRecord"
        ) != CUDA_SUCCESS ||
        cuda_result(
            diagnostic, cuda_api.cuEventSynchronize(timer->end), "cuda", "execute.cuda",
            "cuEventSynchronize"
        ) != CUDA_SUCCESS ||
        cuda_result(
            diagnostic, cuda_api.cuEventElapsedTime(&ms, timer->start, timer->end), "cuda",
            "execute.cuda", "cuEventElapsedTime"
        ) != CUDA_SUCCESS)
      rc = -1;
    else
      *elapsed_us = (double)ms * 1000;
  }
  if (timer->end && cuda_result(
                        diagnostic, cuda_api.cuEventDestroy_v2(timer->end), "cuda", "execute.cuda",
                        "cuEventDestroy_v2"
                    ) != CUDA_SUCCESS)
    rc = -1;
  if (timer->start && cuda_result(
                          diagnostic, cuda_api.cuEventDestroy_v2(timer->start), "cuda",
                          "execute.cuda", "cuEventDestroy_v2"
                      ) != CUDA_SUCCESS)
    rc = -1;
  return rc;
}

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
) {
  if (!elapsed_us || !cuda_enter(diagnostic)) return -1;
  *elapsed_us = 0;
  CudaTiming timer = {0};
  int rc = cuda_timing_start(&timer, diagnostic)
               ? poly_cuda_launch_checked(prog, args, n_args, gx, gy, gz, bx, by, bz, diagnostic)
               : -1;
  rc = cuda_timing_finish(&timer, rc, elapsed_us, diagnostic);
  cuda_leave(diagnostic);
  return rc;
}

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
) {
  (void)n_args; /* kernel knows its own param count */

  if (!prog || !cuda_enter(diagnostic)) return -1;

  CUresult err = cuda_result(
      diagnostic,
      cuda_api.cuLaunchKernel(
          (CUfunction)prog->function, (unsigned int)gx, (unsigned int)gy,
          (unsigned int)gz, /* grid */
          (unsigned int)bx, (unsigned int)by, (unsigned int)bz, /* block */
          0, /* shared memory bytes */
          NULL, /* stream (0 = default) */
          args, /* kernel arguments */
          NULL /* extra (unused) */
      ),
      "cuda", "execute.cuda", "cuLaunchKernel"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuLaunchKernel failed (CUresult=%d)\n", err);
    return -1;
  }
  return 0;
}

int poly_cuda_sync_checked(PolyDiagnostic *diagnostic) {
  if (!cuda_enter(diagnostic)) return -1;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuCtxSynchronize(), "cuda", "execute.cuda", "cuCtxSynchronize"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuCtxSynchronize failed (CUresult=%d)\n", err);
    return -1;
  }
  return 0;
}

void poly_cuda_program_destroy(PolyCudaProgram *prog) {
  PolyDiagnostic *diagnostic = NULL;
  if (!prog) return;
  if (prog->module && cuda_enter(diagnostic)) {
    cuda_result(
        diagnostic, cuda_api.cuModuleUnload((CUmodule)prog->module), "cuda", "device.cuda",
        "cuModuleUnload"
    );
    cuda_leave(diagnostic);
  }
  free(prog);
}

typedef struct {
  CUgraphNode node;
  PolyCudaGraphCallKind kind;
  PolyCudaKernelNodeParams params;
  PolyCudaMemcpy3D copy;
  CUdeviceptr *buffer_values;
  int64_t *scalar_values;
  void **kernel_params;
  int n_buffer_args;
  int n_args;
} PolyCudaGraphNode;

struct PolyCudaGraph {
  CUgraph graph;
  CUgraphExec instance;
  PolyCudaGraphNode *nodes;
  int n_nodes;
};

bool poly_cuda_graph_available(void) {
  PolyDiagnostic *diagnostic = NULL;
  if (poly_cuda_init_checked(diagnostic) != 0) return false;
  return cuda_api.cuGraphCreate && cuda_api.cuGraphAddKernelNode && cuda_api.cuGraphAddMemcpyNode &&
         cuda_api.cuGraphInstantiate_v2 && cuda_api.cuGraphExecKernelNodeSetParams &&
         cuda_api.cuGraphExecMemcpyNodeSetParams && cuda_api.cuGraphLaunch &&
         cuda_api.cuGraphDestroy && cuda_api.cuGraphExecDestroy;
}

static int poly_cuda_graph_node_update(PolyCudaGraphNode *node, const PolyCudaGraphCallSpec *spec) {
  if (!node || !spec || node->kind != spec->kind) return -1;
  if (spec->kind == POLY_CUDA_GRAPH_COPY) {
    if (!spec->value.copy.dst || !spec->value.copy.src || spec->value.copy.nbytes == 0) return -1;
    node->copy = (PolyCudaMemcpy3D){
        .srcMemoryType = CU_MEMORYTYPE_DEVICE,
        .srcDevice = (CUdeviceptr)(uintptr_t)spec->value.copy.src,
        .srcPitch = spec->value.copy.nbytes,
        .srcHeight = 1,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE,
        .dstDevice = (CUdeviceptr)(uintptr_t)spec->value.copy.dst,
        .dstPitch = spec->value.copy.nbytes,
        .dstHeight = 1,
        .WidthInBytes = spec->value.copy.nbytes,
        .Height = 1,
        .Depth = 1,
    };
    return 0;
  }

  PolyCudaProgram *program = spec->value.program.program;
  void **args = spec->value.program.args;
  int n_buffer_args = spec->value.program.n_buffer_args;
  int n_args = spec->value.program.n_args;
  if (spec->kind != POLY_CUDA_GRAPH_PROGRAM || !program || !args || n_buffer_args < 0 ||
      n_args < n_buffer_args || node->n_buffer_args != n_buffer_args || node->n_args != n_args)
    return -1;

  for (int i = 0; i < n_buffer_args; i++) {
    node->buffer_values[i] = (CUdeviceptr)(uintptr_t)args[i];
    node->kernel_params[i] = &node->buffer_values[i];
  }
  for (int i = n_buffer_args; i < n_args; i++) {
    int scalar_idx = i - n_buffer_args;
    if (!args[i]) return -1;
    /* CUDA encode_args copies integer bits into signature-width slots.
     * Graph replay owns these slots independently of the caller's vals. */
    node->scalar_values[scalar_idx] = *(int64_t *)args[i];
    node->kernel_params[i] = &node->scalar_values[scalar_idx];
  }

  node->params.func = (CUfunction)program->function;
  node->params.gridDimX =
      (unsigned int)(spec->value.program.grid[0] > 0 ? spec->value.program.grid[0] : 1);
  node->params.gridDimY =
      (unsigned int)(spec->value.program.grid[1] > 0 ? spec->value.program.grid[1] : 1);
  node->params.gridDimZ =
      (unsigned int)(spec->value.program.grid[2] > 0 ? spec->value.program.grid[2] : 1);
  node->params.blockDimX =
      (unsigned int)(spec->value.program.block[0] > 0 ? spec->value.program.block[0] : 1);
  node->params.blockDimY =
      (unsigned int)(spec->value.program.block[1] > 0 ? spec->value.program.block[1] : 1);
  node->params.blockDimZ =
      (unsigned int)(spec->value.program.block[2] > 0 ? spec->value.program.block[2] : 1);
  node->params.sharedMemBytes = 0;
  node->params.kernelParams = node->kernel_params;
  node->params.extra = NULL;
  return 0;
}

void poly_cuda_graph_destroy(PolyCudaGraph *graph) {
  PolyDiagnostic *diagnostic = NULL;
  if (!graph) return;
  if ((graph->instance || graph->graph) && cuda_enter(diagnostic)) {
    if (graph->instance && cuda_api.cuGraphExecDestroy)
      cuda_result(
          diagnostic, cuda_api.cuGraphExecDestroy(graph->instance), "cuda", "execute.cuda",
          "cuGraphExecDestroy"
      );
    if (graph->graph && cuda_api.cuGraphDestroy)
      cuda_result(
          diagnostic, cuda_api.cuGraphDestroy(graph->graph), "cuda", "execute.cuda",
          "cuGraphDestroy"
      );
    cuda_leave(diagnostic);
  }
  for (int i = 0; graph->nodes && i < graph->n_nodes; i++) {
    free(graph->nodes[i].buffer_values);
    free(graph->nodes[i].scalar_values);
    free(graph->nodes[i].kernel_params);
  }
  free(graph->nodes);
  free(graph);
}

PolyCudaGraph *poly_cuda_graph_create_checked(
    const PolyCudaGraphCallSpec *specs,
    int n_specs,
    PolyDiagnostic *diagnostic
) {
  if (!specs || n_specs <= 0 || !poly_cuda_graph_available()) return NULL;
  PolyCudaGraph *graph = calloc(1, sizeof(*graph));
  if (!graph) return NULL;
  graph->n_nodes = n_specs;
  graph->nodes = calloc((size_t)n_specs, sizeof(*graph->nodes));
  if (!graph->nodes || !cuda_enter(diagnostic)) {
    poly_cuda_graph_destroy(graph);
    return NULL;
  }

  CUresult err = cuda_result(
      diagnostic, cuda_api.cuGraphCreate(&graph->graph, 0), "cuda", "execute.cuda", "cuGraphCreate"
  );
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuGraphCreate failed (CUresult=%d)\n", err);
    goto fail;
  }

  for (int i = 0; i < n_specs; i++) {
    const PolyCudaGraphCallSpec *spec = &specs[i];
    PolyCudaGraphNode *node = &graph->nodes[i];
    if (spec->n_dependencies < 0) goto fail;
    node->kind = spec->kind;
    if (spec->kind == POLY_CUDA_GRAPH_PROGRAM) {
      int n_buffer_args = spec->value.program.n_buffer_args;
      int n_args = spec->value.program.n_args;
      if (!spec->value.program.program || !spec->value.program.args || n_buffer_args < 0 ||
          n_args < n_buffer_args)
        goto fail;
      node->n_buffer_args = n_buffer_args;
      node->n_args = n_args;
      int n_scalars = n_args - n_buffer_args;
      node->buffer_values =
          calloc((size_t)(n_buffer_args > 0 ? n_buffer_args : 1), sizeof(*node->buffer_values));
      node->scalar_values =
          calloc((size_t)(n_scalars > 0 ? n_scalars : 1), sizeof(*node->scalar_values));
      node->kernel_params = calloc((size_t)(n_args > 0 ? n_args : 1), sizeof(*node->kernel_params));
      if (!node->buffer_values || !node->scalar_values || !node->kernel_params) goto fail;
    } else if (spec->kind != POLY_CUDA_GRAPH_COPY) {
      goto fail;
    }
    if (poly_cuda_graph_node_update(node, spec) != 0) goto fail;

    CUgraphNode deps_inline[32];
    CUgraphNode *deps = deps_inline;
    if (spec->n_dependencies > (int)(sizeof(deps_inline) / sizeof(deps_inline[0]))) {
      deps = malloc((size_t)spec->n_dependencies * sizeof(*deps));
      if (!deps) goto fail;
    }
    bool deps_ok = true;
    for (int d = 0; d < spec->n_dependencies; d++) {
      int dep = spec->dependencies ? spec->dependencies[d] : -1;
      if (dep < 0 || dep >= i || !graph->nodes[dep].node) {
        deps_ok = false;
        break;
      }
      deps[d] = graph->nodes[dep].node;
    }
    if (!deps_ok) {
      if (deps != deps_inline) free(deps);
      goto fail;
    }
    err = spec->kind == POLY_CUDA_GRAPH_PROGRAM
              ? cuda_result(
                    diagnostic,
                    cuda_api.cuGraphAddKernelNode(
                        &node->node, graph->graph, spec->n_dependencies ? deps : NULL,
                        (size_t)spec->n_dependencies, &node->params
                    ),
                    "cuda", "execute.cuda", "cuGraphAddKernelNode"
                )
              : cuda_result(
                    diagnostic,
                    cuda_api.cuGraphAddMemcpyNode(
                        &node->node, graph->graph, spec->n_dependencies ? deps : NULL,
                        (size_t)spec->n_dependencies, &node->copy, cuda_ctx
                    ),
                    "cuda", "execute.cuda", "cuGraphAddMemcpyNode"
                );
    if (deps != deps_inline) free(deps);
    if (err != CUDA_SUCCESS) {
      fprintf(stderr, "polygrad: cuda: cuGraphAddKernelNode failed (CUresult=%d)\n", err);
      goto fail;
    }
  }

  err = cuda_result(
      diagnostic, cuda_api.cuGraphInstantiate_v2(&graph->instance, graph->graph, NULL, NULL, 0),
      "cuda", "execute.cuda", "cuGraphInstantiate_v2"
  );
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuGraphInstantiate_v2 failed (CUresult=%d)\n", err);
    goto fail;
  }
  cuda_leave(diagnostic);
  return graph;

fail:
  poly_cuda_graph_destroy(graph);
  cuda_leave(diagnostic);
  return NULL;
}

int poly_cuda_graph_update_checked(
    PolyCudaGraph *graph,
    const PolyCudaGraphCallSpec *specs,
    int n_specs,
    PolyDiagnostic *diagnostic
) {
  if (!graph || !graph->instance || !specs || n_specs != graph->n_nodes) return -1;
  if (!cuda_enter(diagnostic)) return -1;
  int rc = -1;
  for (int i = 0; i < n_specs; i++) {
    PolyCudaGraphNode *node = &graph->nodes[i];
    if (poly_cuda_graph_node_update(node, &specs[i]) != 0) goto done;
    CUresult err = specs[i].kind == POLY_CUDA_GRAPH_PROGRAM
                       ? cuda_result(
                             diagnostic,
                             cuda_api.cuGraphExecKernelNodeSetParams(
                                 graph->instance, node->node, &node->params
                             ),
                             "cuda", "execute.cuda", "cuGraphExecKernelNodeSetParams"
                         )
                       : cuda_result(
                             diagnostic,
                             cuda_api.cuGraphExecMemcpyNodeSetParams(
                                 graph->instance, node->node, &node->copy, cuda_ctx
                             ),
                             "cuda", "execute.cuda", "cuGraphExecMemcpyNodeSetParams"
                         );
    if (err != CUDA_SUCCESS) {
      fprintf(stderr, "polygrad: cuda: cuGraphExecKernelNodeSetParams failed (CUresult=%d)\n", err);
      goto done;
    }
  }
  rc = 0;
done:
  cuda_leave(diagnostic);
  return rc;
}

int poly_cuda_graph_launch_checked(PolyCudaGraph *graph, PolyDiagnostic *diagnostic) {
  if (!graph || !graph->instance || !cuda_enter(diagnostic)) return -1;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuGraphLaunch(graph->instance, NULL), "cuda", "execute.cuda",
      "cuGraphLaunch"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuGraphLaunch failed (CUresult=%d)\n", err);
    return -1;
  }
  return 0;
}

int poly_cuda_graph_launch_timed_checked(
    PolyCudaGraph *graph,
    double *elapsed_us,
    PolyDiagnostic *diagnostic
) {
  if (!elapsed_us || !cuda_enter(diagnostic)) return -1;
  *elapsed_us = 0;
  CudaTiming timer = {0};
  int rc = cuda_timing_start(&timer, diagnostic) ? poly_cuda_graph_launch_checked(graph, diagnostic)
                                                 : -1;
  rc = cuda_timing_finish(&timer, rc, elapsed_us, diagnostic);
  cuda_leave(diagnostic);
  return rc;
}

int poly_cuda_memset_checked(
    unsigned long long ptr,
    unsigned char val,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  if (ptr == 0 || bytes == 0) return 0;
  if (!cuda_enter(diagnostic)) return -1;
  CUresult err = cuda_result(
      diagnostic, cuda_api.cuMemsetD8_v2((CUdeviceptr)ptr, val, bytes), "cuda", "transfer.cuda",
      "cuMemsetD8_v2"
  );
  cuda_leave(diagnostic);
  if (err != CUDA_SUCCESS) {
    fprintf(stderr, "polygrad: cuda: cuMemsetD8_v2 failed (CUresult=%d)\n", err);
    return -1;
  }
  return 0;
}

/* Keep the published status-only ABI. Internal owners use checked variants. */
int poly_cuda_init(void) {
  return poly_cuda_init_checked(NULL);
}
unsigned long long poly_cuda_alloc(size_t bytes) {
  return poly_cuda_alloc_checked(bytes, NULL);
}
int poly_cuda_copy_htod(unsigned long long dst, const void *src, size_t bytes) {
  return poly_cuda_copy_htod_checked(dst, src, bytes, NULL);
}
int poly_cuda_copy_dtoh(void *dst, unsigned long long src, size_t bytes) {
  return poly_cuda_copy_dtoh_checked(dst, src, bytes, NULL);
}
int poly_cuda_copy_dtod(unsigned long long dst, unsigned long long src, size_t bytes) {
  return poly_cuda_copy_dtod_checked(dst, src, bytes, NULL);
}
PolyCudaProgram *poly_compile_cuda_with_binary(
    const char *source,
    const char *fn_name,
    uint8_t **binary,
    int *binary_size,
    int *status
) {
  return poly_compile_cuda_with_binary_checked(source, fn_name, binary, binary_size, status, NULL);
}
int poly_cuda_launch_timed(
    PolyCudaProgram *prog,
    void **args,
    int n_args,
    int gx,
    int gy,
    int gz,
    int bx,
    int by,
    int bz,
    double *elapsed_us
) {
  return poly_cuda_launch_timed_checked(
      prog, args, n_args, gx, gy, gz, bx, by, bz, elapsed_us, NULL
  );
}
int poly_cuda_launch(
    PolyCudaProgram *prog,
    void **args,
    int n_args,
    int gx,
    int gy,
    int gz,
    int bx,
    int by,
    int bz
) {
  return poly_cuda_launch_checked(prog, args, n_args, gx, gy, gz, bx, by, bz, NULL);
}
int poly_cuda_sync(void) {
  return poly_cuda_sync_checked(NULL);
}
int poly_cuda_memset(unsigned long long ptr, unsigned char val, size_t bytes) {
  return poly_cuda_memset_checked(ptr, val, bytes, NULL);
}
PolyCudaGraph *poly_cuda_graph_create(const PolyCudaGraphCallSpec *specs, int n_specs) {
  return poly_cuda_graph_create_checked(specs, n_specs, NULL);
}
int poly_cuda_graph_update(PolyCudaGraph *graph, const PolyCudaGraphCallSpec *specs, int n_specs) {
  return poly_cuda_graph_update_checked(graph, specs, n_specs, NULL);
}
int poly_cuda_graph_launch(PolyCudaGraph *graph) {
  return poly_cuda_graph_launch_checked(graph, NULL);
}
int poly_cuda_graph_launch_timed(PolyCudaGraph *graph, double *elapsed_us) {
  return poly_cuda_graph_launch_timed_checked(graph, elapsed_us, NULL);
}

#endif /* POLY_HAS_CUDA */
