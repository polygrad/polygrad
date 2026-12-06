/*
 * runtime_hip.c -- HIP/ROCm runtime via dlopen (no link-time dependencies)
 *
 * Lazy-loads libamdhip64.so and libamd_comgr.so at runtime, resolves all
 * symbols via dlsym. Compilation uses AMD comgr (same as tinygrad) with
 * -nogpuinc so the renderer controls all device function declarations.
 *
 * Pipeline: HIP C++ source -> comgr BC -> relocatable -> executable (HSACO)
 *           -> hipModuleLoadData -> hipModuleGetFunction -> hipModuleLaunchKernel
 */

#ifdef POLY_HAS_HIP

#include "error.h"
#include "codegen/codegen.h"
#include "runtime/checked.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <dlfcn.h>

/* HIP API types */

typedef int hipError_t;
typedef void *hipModule_t;
typedef void *hipFunction_t;

#define hipSuccess 0
#define hipMemcpyHostToDevice 1
#define hipMemcpyDeviceToHost 2
#define hipMemcpyDeviceToDevice 3

/* hipDeviceProp_tR0600 layout from tinygrad autogen (ROCm 6.x):
 *   SIZE = 1472, warpSize @ 308, gcnArchName @ 1160 (char[256]) */
#define HIP_DEVICE_PROP_SIZE 1472
#define HIP_PROP_WARP_SIZE_OFFSET 308
#define HIP_PROP_GCN_ARCH_NAME_OFFSET 1160
#define HIP_PROP_GCN_ARCH_NAME_LEN 256

/* comgr types and constants (from tinygrad autogen) */
/* All handles are opaque uint64. Enum values match ROCm 6.x headers. */

typedef int amd_comgr_status_t;
typedef struct {
  uint64_t handle;
} amd_comgr_data_t;
typedef struct {
  uint64_t handle;
} amd_comgr_data_set_t;
typedef struct {
  uint64_t handle;
} amd_comgr_action_info_t;

#define AMD_COMGR_STATUS_SUCCESS 0
/* Data kind enums (same across comgr 2 and 3) */
#define AMD_COMGR_DATA_KIND_SOURCE 1
#define AMD_COMGR_DATA_KIND_LOG 5
#define AMD_COMGR_DATA_KIND_EXECUTABLE 8
/* Action/language enums differ between comgr 2 and 3.
 * Detected at runtime via amd_comgr_get_version. */
static int COMGR_LANGUAGE_HIP;
static int COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC;
static int COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE;
static int COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE;

/* PolyHipProgram struct (forward-declared in codegen.h) */

struct PolyHipProgram {
  void *module; /* hipModule_t */
  void *function; /* hipFunction_t */
};

/* Function pointer typedefs */

/* HIP runtime */
typedef hipError_t (*hipInit_fn)(unsigned int);
typedef hipError_t (*hipGetDeviceCount_fn)(int *);
typedef hipError_t (*hipSetDevice_fn)(int);
typedef hipError_t (*hipGetDeviceProperties_fn)(void *, int);
typedef hipError_t (*hipMalloc_fn)(void **, size_t);
typedef hipError_t (*hipFree_fn)(void *);
typedef hipError_t (*hipMemcpy_fn)(void *, const void *, size_t, int);
typedef hipError_t (*hipMemset_fn)(void *, int, size_t);
typedef hipError_t (*hipModuleLoadData_fn)(hipModule_t *, const void *);
typedef hipError_t (*hipModuleGetFunction_fn)(hipFunction_t *, hipModule_t, const char *);
typedef hipError_t (*hipModuleLaunchKernel_fn
)(hipFunction_t,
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
typedef hipError_t (*hipDeviceSynchronize_fn)(void);
typedef hipError_t (*hipModuleUnload_fn)(hipModule_t);

/* comgr */
typedef amd_comgr_status_t (*comgr_create_action_info_fn)(amd_comgr_action_info_t *);
typedef amd_comgr_status_t (*comgr_destroy_action_info_fn)(amd_comgr_action_info_t);
typedef amd_comgr_status_t (*comgr_set_language_fn)(amd_comgr_action_info_t, int);
typedef amd_comgr_status_t (*comgr_set_isa_name_fn)(amd_comgr_action_info_t, const char *);
typedef amd_comgr_status_t (*comgr_set_logging_fn)(amd_comgr_action_info_t, bool);
typedef amd_comgr_status_t (*comgr_set_option_list_fn
)(amd_comgr_action_info_t, const char *const *, size_t);
typedef amd_comgr_status_t (*comgr_create_data_set_fn)(amd_comgr_data_set_t *);
typedef amd_comgr_status_t (*comgr_destroy_data_set_fn)(amd_comgr_data_set_t);
typedef amd_comgr_status_t (*comgr_create_data_fn)(int kind, amd_comgr_data_t *);
typedef amd_comgr_status_t (*comgr_release_data_fn)(amd_comgr_data_t);
typedef amd_comgr_status_t (*comgr_set_data_fn)(amd_comgr_data_t, size_t, const char *);
typedef amd_comgr_status_t (*comgr_set_data_name_fn)(amd_comgr_data_t, const char *);
typedef amd_comgr_status_t (*comgr_get_data_fn)(amd_comgr_data_t, size_t *, char *);
typedef amd_comgr_status_t (*comgr_data_set_add_fn)(amd_comgr_data_set_t, amd_comgr_data_t);
typedef amd_comgr_status_t (*comgr_do_action_fn
)(int action, amd_comgr_action_info_t, amd_comgr_data_set_t, amd_comgr_data_set_t);
typedef amd_comgr_status_t (*comgr_action_data_get_data_fn
)(amd_comgr_data_set_t, int kind, size_t index, amd_comgr_data_t *);
typedef amd_comgr_status_t (*comgr_get_version_fn)(uint64_t *, uint64_t *);

/* Loaded symbols */

static struct {
  void *libhip;
  void *libcomgr;

  /* HIP runtime */
  hipInit_fn hipInit;
  hipGetDeviceCount_fn hipGetDeviceCount;
  hipSetDevice_fn hipSetDevice;
  hipGetDeviceProperties_fn hipGetDeviceProperties;
  hipMalloc_fn hipMalloc;
  hipFree_fn hipFree;
  hipMemcpy_fn hipMemcpy;
  hipMemset_fn hipMemset;
  hipModuleLoadData_fn hipModuleLoadData;
  hipModuleGetFunction_fn hipModuleGetFunction;
  hipModuleLaunchKernel_fn hipModuleLaunchKernel;
  hipDeviceSynchronize_fn hipDeviceSynchronize;
  hipModuleUnload_fn hipModuleUnload;

  /* comgr */
  comgr_create_action_info_fn create_action_info;
  comgr_destroy_action_info_fn destroy_action_info;
  comgr_set_language_fn set_language;
  comgr_set_isa_name_fn set_isa_name;
  comgr_set_logging_fn set_logging;
  comgr_set_option_list_fn set_option_list;
  comgr_create_data_set_fn create_data_set;
  comgr_destroy_data_set_fn destroy_data_set;
  comgr_create_data_fn create_data;
  comgr_release_data_fn release_data;
  comgr_set_data_fn set_data;
  comgr_set_data_name_fn set_data_name;
  comgr_get_data_fn get_data;
  comgr_data_set_add_fn data_set_add;
  comgr_do_action_fn do_action;
  comgr_action_data_get_data_fn action_data_get_data;
} hip_api = {0};

/* Lazy singleton state */

static enum { HIP_NOT_TRIED, HIP_INIT_OK, HIP_INIT_FAIL } hip_state = HIP_NOT_TRIED;
static pthread_once_t hip_once = PTHREAD_ONCE_INIT;
static PolyDiagnostic hip_init_diagnostic;
static char hip_arch_name[256] = {0};
static char hip_isa_name[320] = {0}; /* comgr ISA prefix plus detected architecture */
static int hip_warp_size = 64;

/* Initialization is immutable after pthread_once; call failures use only the
 * explicit caller-owned record. Cleanup cannot replace an originating cause. */
static void hip_failure(
    PolyDiagnostic *d,
    const char *phase,
    const char *domain,
    int code,
    const char *operation
) {
  if (!d || d->severity == 2) return;
  char message[192];
  snprintf(message, sizeof(message), "%s failed (status=%d)", operation, code);
  poly_diagnostic_failure(d, "HIP_API_FAILED", phase, "hip", domain, code, true, message);
}
static void hip_loader_failure(const char *operation) {
  const char *detail = dlerror();
  poly_diagnostic_failure(
      &hip_init_diagnostic, "BACKEND_LOAD_FAILED", "device.hip.open", "hip", "dlerror", 0, false,
      operation
  );
  if (detail)
    poly_diagnostic_text(
        &hip_init_diagnostic, hip_init_diagnostic.details, sizeof(hip_init_diagnostic.details),
        detail
    );
}

/* dlsym helper */

static void *hip_load_sym(void *lib, const char *name) {
  void *sym = dlsym(lib, name);
  /* Optional/versioned lookups must not poison successful fallback. */
  return sym;
}

/* Load libraries + resolve all symbols */

static bool load_hip_libs(void) {
  hip_api.libhip = dlopen("libamdhip64.so.6", RTLD_LAZY);
  if (!hip_api.libhip) hip_api.libhip = dlopen("libamdhip64.so", RTLD_LAZY);
  if (!hip_api.libhip) {
    hip_loader_failure("cannot load libamdhip64.so");
    return false;
  }

  hip_api.libcomgr = dlopen("libamd_comgr.so.2", RTLD_LAZY);
  if (!hip_api.libcomgr) hip_api.libcomgr = dlopen("libamd_comgr.so.3", RTLD_LAZY);
  if (!hip_api.libcomgr) hip_api.libcomgr = dlopen("libamd_comgr.so", RTLD_LAZY);
  if (!hip_api.libcomgr) {
    hip_loader_failure("cannot load libamd_comgr.so");
    dlclose(hip_api.libhip);
    hip_api.libhip = NULL;
    return false;
  }

  /* HIP runtime symbols */
#define LOAD_HIP(name)                                                                             \
  do {                                                                                             \
    *(void **)&hip_api.name = hip_load_sym(hip_api.libhip, #name);                                 \
    if (!hip_api.name) {                                                                           \
      hip_loader_failure(#name);                                                                   \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

  LOAD_HIP(hipInit);
  LOAD_HIP(hipGetDeviceCount);
  LOAD_HIP(hipSetDevice);
  /* Versioned API first (ROCm 6.x), then unversioned */
  *(void **)&hip_api.hipGetDeviceProperties =
      hip_load_sym(hip_api.libhip, "hipGetDevicePropertiesR0600");
  if (!hip_api.hipGetDeviceProperties)
    *(void **)&hip_api.hipGetDeviceProperties =
        hip_load_sym(hip_api.libhip, "hipGetDeviceProperties");
  if (!hip_api.hipGetDeviceProperties) {
    hip_loader_failure("hipGetDeviceProperties");
    return false;
  }
  LOAD_HIP(hipMalloc);
  LOAD_HIP(hipFree);
  LOAD_HIP(hipMemcpy);
  LOAD_HIP(hipMemset);
  LOAD_HIP(hipModuleLoadData);
  LOAD_HIP(hipModuleGetFunction);
  LOAD_HIP(hipModuleLaunchKernel);
  LOAD_HIP(hipDeviceSynchronize);
  LOAD_HIP(hipModuleUnload);
#undef LOAD_HIP

  /* comgr symbols */
#define LOAD_COMGR(field, sym)                                                                     \
  do {                                                                                             \
    *(void **)&hip_api.field = hip_load_sym(hip_api.libcomgr, sym);                                \
    if (!hip_api.field) {                                                                          \
      hip_loader_failure(sym);                                                                     \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

  LOAD_COMGR(create_action_info, "amd_comgr_create_action_info");
  LOAD_COMGR(destroy_action_info, "amd_comgr_destroy_action_info");
  LOAD_COMGR(set_language, "amd_comgr_action_info_set_language");
  LOAD_COMGR(set_isa_name, "amd_comgr_action_info_set_isa_name");
  LOAD_COMGR(set_logging, "amd_comgr_action_info_set_logging");
  LOAD_COMGR(set_option_list, "amd_comgr_action_info_set_option_list");
  LOAD_COMGR(create_data_set, "amd_comgr_create_data_set");
  LOAD_COMGR(destroy_data_set, "amd_comgr_destroy_data_set");
  LOAD_COMGR(create_data, "amd_comgr_create_data");
  LOAD_COMGR(release_data, "amd_comgr_release_data");
  LOAD_COMGR(set_data, "amd_comgr_set_data");
  LOAD_COMGR(set_data_name, "amd_comgr_set_data_name");
  LOAD_COMGR(get_data, "amd_comgr_get_data");
  LOAD_COMGR(data_set_add, "amd_comgr_data_set_add");
  LOAD_COMGR(do_action, "amd_comgr_do_action");
  LOAD_COMGR(action_data_get_data, "amd_comgr_action_data_get_data");
#undef LOAD_COMGR

  /* Detect comgr version and set enum values accordingly.
   * comgr 3 renumbered several enums: https://github.com/ROCm/llvm-project/issues/272 */
  {
    comgr_get_version_fn get_ver =
        (comgr_get_version_fn)hip_load_sym(hip_api.libcomgr, "amd_comgr_get_version");
    uint64_t major = 2, minor = 0;
    if (get_ver) get_ver(&major, &minor);

    if (major >= 3) {
      /* comgr 3.x enum values */
      COMGR_LANGUAGE_HIP = 3;
      COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC = 12;
      COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE = 4;
      COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = 7;
    } else {
      /* comgr 2.x enum values */
      COMGR_LANGUAGE_HIP = 4;
      COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC = 15;
      COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE = 6;
      COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = 9;
    }
  }

  return true;
}

/* comgr helpers */

/* Extract result data from a comgr data set. Returns malloc'd bytes. */
static char *comgr_get_data_bytes(amd_comgr_data_set_t ds, int kind, size_t *out_size) {
  amd_comgr_data_t data = {0};
  char *buf = NULL;
  size_t sz = 0;
  if (out_size) *out_size = 0;
  if (hip_api.action_data_get_data(ds, kind, 0, &data) != AMD_COMGR_STATUS_SUCCESS) return NULL;
  if (hip_api.get_data(data, &sz, NULL) != AMD_COMGR_STATUS_SUCCESS || sz == SIZE_MAX) goto done;
  size_t capacity = sz;
  buf = calloc(1, capacity + 1);
  if (!buf) goto done;
  if (hip_api.get_data(data, &sz, buf) != AMD_COMGR_STATUS_SUCCESS || sz > capacity) {
    free(buf);
    buf = NULL;
    goto done;
  }
  buf[sz] = '\0';
  if (out_size) *out_size = sz;
done:
  hip_api.release_data(data);
  return buf;
}

/* Public API */

static void hip_init_impl(void) {
  hip_state = HIP_INIT_FAIL;

  if (!load_hip_libs()) return;

  hipError_t err;
  err = hip_api.hipInit(0);
  if (err != hipSuccess) {
    hip_failure(&hip_init_diagnostic, "device.hip.open", "hip.runtime", err, "hipInit");
    fprintf(stderr, "polygrad: hip: hipInit failed (hipError_t=%d)\n", err);
    return;
  }

  int dev_count = 0;
  err = hip_api.hipGetDeviceCount(&dev_count);
  if (err != hipSuccess || dev_count == 0) {
    if (err != hipSuccess)
      hip_failure(&hip_init_diagnostic, "device.hip.open", "hip.runtime", err, "hipGetDeviceCount");
    else
      poly_diagnostic_failure(
          &hip_init_diagnostic, "BACKEND_UNAVAILABLE", "device.hip.open", "hip", NULL, 0, false,
          "no HIP devices found"
      );
    fprintf(
        stderr, "polygrad: hip: no HIP devices found (hipError_t=%d, count=%d)\n", err, dev_count
    );
    return;
  }

  err = hip_api.hipSetDevice(0);
  if (err != hipSuccess) {
    hip_failure(&hip_init_diagnostic, "device.hip.open", "hip.runtime", err, "hipSetDevice");
    fprintf(stderr, "polygrad: hip: hipSetDevice(0) failed (hipError_t=%d)\n", err);
    return;
  }

  /* Query device properties via raw byte buffer with known offsets
   * (from tinygrad autogen for ROCm 6.x hipDeviceProp_tR0600). */
  char props[HIP_DEVICE_PROP_SIZE];
  memset(props, 0, sizeof(props));
  err = hip_api.hipGetDeviceProperties(props, 0);
  if (err != hipSuccess) {
    hip_failure(
        &hip_init_diagnostic, "device.hip.open", "hip.runtime", err, "hipGetDeviceProperties"
    );
    fprintf(stderr, "polygrad: hip: hipGetDeviceProperties failed (hipError_t=%d)\n", err);
    return;
  }

  int warp_size_val;
  memcpy(&warp_size_val, props + HIP_PROP_WARP_SIZE_OFFSET, sizeof(int));
  hip_warp_size = warp_size_val > 0 ? warp_size_val : 64;

  memcpy(hip_arch_name, props + HIP_PROP_GCN_ARCH_NAME_OFFSET, HIP_PROP_GCN_ARCH_NAME_LEN);
  hip_arch_name[HIP_PROP_GCN_ARCH_NAME_LEN - 1] = '\0';
  char *colon = strchr(hip_arch_name, ':');
  if (colon) *colon = '\0';

  /* Build the comgr ISA name from the detected device architecture. */
  snprintf(hip_isa_name, sizeof(hip_isa_name), "amdgcn-amd-amdhsa--%s", hip_arch_name);

  hip_state = HIP_INIT_OK;
  return;
}

static void hip_init_once(void) {
  hip_init_impl();
  if (hip_state != HIP_INIT_OK) {
    if (hip_api.libcomgr) dlclose(hip_api.libcomgr);
    if (hip_api.libhip) dlclose(hip_api.libhip);
    hip_api.libcomgr = hip_api.libhip = NULL;
  }
}

int poly_hip_init_checked(PolyDiagnostic *diagnostic) {
  pthread_once(&hip_once, hip_init_once);
  if (hip_state == HIP_INIT_OK) return 0;
  if (diagnostic && diagnostic->severity != 2) *diagnostic = hip_init_diagnostic;
  return -1;
}
int poly_hip_init(void) {
  return poly_hip_init_checked(NULL);
}
bool poly_hip_available(void) {
  return poly_hip_init() == 0;
}

int poly_hip_wave_size(void) {
  return hip_warp_size;
}
const char *poly_hip_arch(void) {
  return hip_arch_name;
}

void *poly_hip_alloc_checked(size_t bytes, PolyDiagnostic *diagnostic) {
  if (poly_hip_init_checked(diagnostic) != 0) return NULL;
  void *ptr = NULL;
  hipError_t err = hip_api.hipMalloc(&ptr, bytes);
  if (err != hipSuccess) {
    hip_failure(diagnostic, "buffer.hip.allocate", "hip.runtime", err, "hipMalloc");
    fprintf(stderr, "polygrad: hip: hipMalloc(%zu) failed (hipError_t=%d)\n", bytes, err);
    return NULL;
  }
  return ptr;
}

void poly_hip_free(void *ptr) {
  if (hip_state != HIP_INIT_OK || !ptr) return;
  hipError_t err = hip_api.hipFree(ptr);
  if (err != hipSuccess) fprintf(stderr, "polygrad: hip: hipFree failed (hipError_t=%d)\n", err);
}

int poly_hip_copy_htod_checked(
    void *dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  if (poly_hip_init_checked(diagnostic) != 0) return -1;
  hipError_t err = hip_api.hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
  if (err != hipSuccess) {
    hip_failure(diagnostic, "buffer.hip.copyin", "hip.runtime", err, "hipMemcpy");
    fprintf(stderr, "polygrad: hip: hipMemcpy(HtoD) failed (hipError_t=%d)\n", err);
    return -1;
  }
  return 0;
}

int poly_hip_copy_dtoh_checked(
    void *dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  if (poly_hip_init_checked(diagnostic) != 0) return -1;
  hipError_t err = hip_api.hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
  if (err != hipSuccess) {
    hip_failure(diagnostic, "buffer.hip.copyout", "hip.runtime", err, "hipMemcpy");
    fprintf(stderr, "polygrad: hip: hipMemcpy(DtoH) failed (hipError_t=%d)\n", err);
    return -1;
  }
  return 0;
}

int poly_hip_copy_dtod_checked(
    void *dst,
    const void *src,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  if (poly_hip_init_checked(diagnostic) != 0) return -1;
  hipError_t err = hip_api.hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice);
  if (err != hipSuccess) {
    hip_failure(diagnostic, "buffer.hip.copy", "hip.runtime", err, "hipMemcpy");
    fprintf(stderr, "polygrad: hip: hipMemcpy(DtoD) failed (hipError_t=%d)\n", err);
    return -1;
  }
  return 0;
}

/* Compilation via comgr (matches tinygrad's compile_hip) */

PolyHipProgram *poly_compile_hip_checked(
    const char *source,
    const char *fn_name,
    PolyDiagnostic *diagnostic
) {
  if (poly_hip_init_checked(diagnostic) != 0) return NULL;
  if (!source || !fn_name) {
    poly_diagnostic_setf(
        diagnostic, __func__, "INVALID_ARGUMENT", "compile.hip",
        "source and entrypoint are required"
    );
    return NULL;
  }

  amd_comgr_status_t st;
  amd_comgr_action_info_t action_info = {0};
  amd_comgr_data_set_t ds_src = {0}, ds_bc = {0}, ds_reloc = {0}, ds_exec = {0};
  amd_comgr_data_t data_src = {0};
  char *hsaco = NULL;
  size_t hsaco_size = 0;

  /* Stop before consuming a failed API's output; only owned handles are cleaned up. */
#define COMGR_CHECK(call)                                                                          \
  do {                                                                                             \
    st = (call);                                                                                   \
    if (st != AMD_COMGR_STATUS_SUCCESS) {                                                          \
      hip_failure(diagnostic, "compile.hip", "amd.comgr", st, #call);                              \
      goto fail;                                                                                   \
    }                                                                                              \
  } while (0)
  COMGR_CHECK(hip_api.create_action_info(&action_info));
  COMGR_CHECK(hip_api.set_language(action_info, COMGR_LANGUAGE_HIP));
  COMGR_CHECK(hip_api.set_isa_name(action_info, hip_isa_name));
  COMGR_CHECK(hip_api.set_logging(action_info, true));
  COMGR_CHECK(hip_api.create_data_set(&ds_src));
  COMGR_CHECK(hip_api.create_data_set(&ds_bc));
  COMGR_CHECK(hip_api.create_data_set(&ds_reloc));
  COMGR_CHECK(hip_api.create_data_set(&ds_exec));
  COMGR_CHECK(hip_api.create_data(AMD_COMGR_DATA_KIND_SOURCE, &data_src));
  COMGR_CHECK(hip_api.set_data(data_src, strlen(source), source));
  COMGR_CHECK(hip_api.set_data_name(data_src, "<null>"));
  COMGR_CHECK(hip_api.data_set_add(ds_src, data_src));

  /* Step 1: source -> BC (with device libs, matching tinygrad options) */
  {
    const char *opts[] = {
        "-O3",
        "-mcumode",
        "--hip-version=6.0.32830",
        "-DHIP_VERSION_MAJOR=6",
        "-DHIP_VERSION_MINOR=0",
        "-DHIP_VERSION_PATCH=32830",
        "-D__HIPCC_RTC__",
        "-std=c++14",
        "-nogpuinc",
        "-Wno-gnu-line-marker",
        "-Wno-missing-prototypes",
        /* Match HIPCompiler: optimize the linked device IR in codegen,
         * keeping frontend LLVM passes out of the source-to-BC stage. */
        "-Xclang",
        "-disable-llvm-passes",
        "-Xclang",
        "-aux-triple",
        "-Xclang",
        "x86_64-unknown-linux-gnu",
    };
    int n_opts = (int)(sizeof(opts) / sizeof(opts[0]));

    /* Append --offload-arch=<arch> */
    char arch_opt[320];
    snprintf(arch_opt, sizeof(arch_opt), "--offload-arch=%s", hip_arch_name);
    const char *all_opts[sizeof(opts) / sizeof(opts[0]) + 1];
    for (int i = 0; i < n_opts; i++)
      all_opts[i] = opts[i];
    all_opts[n_opts] = arch_opt;
    n_opts++;

    COMGR_CHECK(hip_api.set_option_list(action_info, all_opts, n_opts));
    st = hip_api.do_action(
        COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC, action_info, ds_src, ds_bc
    );
    if (st != AMD_COMGR_STATUS_SUCCESS) {
      hip_failure(diagnostic, "compile.hip", "amd.comgr", st, "comgr compile");
      size_t log_size;
      char *log = comgr_get_data_bytes(ds_bc, AMD_COMGR_DATA_KIND_LOG, &log_size);
      fprintf(
          stderr, "polygrad: hip: comgr compile failed (status=%d):\n%s\n", st,
          log ? log : "(no log)"
      );
      if (log && diagnostic)
        poly_diagnostic_text(diagnostic, diagnostic->details, sizeof(diagnostic->details), log);
      free(log);
      goto fail;
    }
  }

  /* Step 2: BC -> relocatable */
  {
    const char *opts[] = {"-O3", "-mllvm", "-amdgpu-internalize-symbols"};
    COMGR_CHECK(hip_api.set_option_list(action_info, opts, 3));
    st = hip_api.do_action(COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE, action_info, ds_bc, ds_reloc);
    if (st != AMD_COMGR_STATUS_SUCCESS) {
      hip_failure(diagnostic, "compile.hip", "amd.comgr", st, "comgr codegen");
      goto fail;
    }
  }

  /* Step 3: relocatable -> executable (HSACO) */
  {
    const char *no_opts[] = {NULL};
    COMGR_CHECK(hip_api.set_option_list(action_info, no_opts, 0));
    st = hip_api.do_action(
        COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, action_info, ds_reloc, ds_exec
    );
    if (st != AMD_COMGR_STATUS_SUCCESS) {
      hip_failure(diagnostic, "compile.hip", "amd.comgr", st, "comgr link");
      goto fail;
    }
  }

  /* Extract HSACO */
  hsaco = comgr_get_data_bytes(ds_exec, AMD_COMGR_DATA_KIND_EXECUTABLE, &hsaco_size);
  if (!hsaco || hsaco_size == 0) {
    poly_diagnostic_failure(
        diagnostic, "COMPILER_OUTPUT_INVALID", "compile.hip", "hip", "amd.comgr", 0, false,
        "comgr produced no executable"
    );
    goto fail;
  }

  /* Cleanup comgr resources */
  hip_api.release_data(data_src);
  hip_api.destroy_data_set(ds_src);
  hip_api.destroy_data_set(ds_bc);
  hip_api.destroy_data_set(ds_reloc);
  hip_api.destroy_data_set(ds_exec);
  hip_api.destroy_action_info(action_info);

  /* Load HSACO into HIP module */
  hipModule_t module = NULL;
  hipError_t hip_err = hip_api.hipModuleLoadData(&module, hsaco);
  free(hsaco);
  if (hip_err != hipSuccess) {
    hip_failure(diagnostic, "load.hip", "hip.runtime", hip_err, "hipModuleLoadData");
    fprintf(stderr, "polygrad: hip: hipModuleLoadData failed (hipError_t=%d)\n", hip_err);
    return NULL;
  }

  hipFunction_t function = NULL;
  hip_err = hip_api.hipModuleGetFunction(&function, module, fn_name);
  if (hip_err != hipSuccess) {
    hip_failure(diagnostic, "load.hip", "hip.runtime", hip_err, "hipModuleGetFunction");
    fprintf(
        stderr,
        "polygrad: hip: hipModuleGetFunction('%s') failed (hipError_t=%d)\n"
        "  Ensure the kernel is wrapped in extern \"C\" to prevent name mangling.\n",
        fn_name, hip_err
    );
    hip_api.hipModuleUnload(module);
    return NULL;
  }

  PolyHipProgram *result = malloc(sizeof(PolyHipProgram));
  if (!result) {
    poly_diagnostic_failure(
        diagnostic, "OUT_OF_MEMORY", "load.hip", "hip", NULL, 0, false,
        "cannot allocate HIP program"
    );
    hip_api.hipModuleUnload(module);
    return NULL;
  }
  result->module = module;
  result->function = function;
  return result;

fail:
  free(hsaco);
  if (data_src.handle) hip_api.release_data(data_src);
  if (ds_src.handle) hip_api.destroy_data_set(ds_src);
  if (ds_bc.handle) hip_api.destroy_data_set(ds_bc);
  if (ds_reloc.handle) hip_api.destroy_data_set(ds_reloc);
  if (ds_exec.handle) hip_api.destroy_data_set(ds_exec);
  if (action_info.handle) hip_api.destroy_action_info(action_info);
  return NULL;
#undef COMGR_CHECK
}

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
) {
  (void)n_args;
  if (poly_hip_init_checked(diagnostic) != 0) return -1;
  if (!prog) {
    poly_diagnostic_setf(
        diagnostic, __func__, "INVALID_ARGUMENT", "execute.hip", "program is required"
    );
    return -1;
  }

  hipError_t err = hip_api.hipModuleLaunchKernel(
      (hipFunction_t)prog->function, (unsigned int)gx, (unsigned int)gy, (unsigned int)gz,
      (unsigned int)bx, (unsigned int)by, (unsigned int)bz, 0, NULL, args, NULL
  );
  if (err != hipSuccess) {
    hip_failure(diagnostic, "execute.hip", "hip.runtime", err, "hipModuleLaunchKernel");
    fprintf(stderr, "polygrad: hip: hipModuleLaunchKernel failed (hipError_t=%d)\n", err);
    return -1;
  }
  return 0;
}

int poly_hip_sync_checked(PolyDiagnostic *diagnostic) {
  if (poly_hip_init_checked(diagnostic) != 0) return -1;
  hipError_t err = hip_api.hipDeviceSynchronize();
  if (err != hipSuccess) {
    hip_failure(diagnostic, "execute.hip.sync", "hip.runtime", err, "hipDeviceSynchronize");
    fprintf(stderr, "polygrad: hip: hipDeviceSynchronize failed (hipError_t=%d)\n", err);
    return -1;
  }
  return 0;
}

void poly_hip_program_destroy(PolyHipProgram *prog) {
  if (!prog) return;
  if (prog->module && hip_state == HIP_INIT_OK) hip_api.hipModuleUnload((hipModule_t)prog->module);
  free(prog);
}

int poly_hip_memset_checked(
    void *ptr,
    unsigned char val,
    size_t bytes,
    PolyDiagnostic *diagnostic
) {
  if (poly_hip_init_checked(diagnostic) != 0) return -1;
  if (!ptr || bytes == 0) return 0;
  hipError_t err = hip_api.hipMemset(ptr, val, bytes);
  if (err != hipSuccess) {
    hip_failure(diagnostic, "buffer.hip.memset", "hip.runtime", err, "hipMemset");
    fprintf(stderr, "polygrad: hip: hipMemset failed (hipError_t=%d)\n", err);
    return -1;
  }
  return 0;
}

void *poly_hip_alloc(size_t bytes) {
  return poly_hip_alloc_checked(bytes, NULL);
}
int poly_hip_copy_htod(void *dst, const void *src, size_t bytes) {
  return poly_hip_copy_htod_checked(dst, src, bytes, NULL);
}
int poly_hip_copy_dtoh(void *dst, const void *src, size_t bytes) {
  return poly_hip_copy_dtoh_checked(dst, src, bytes, NULL);
}
int poly_hip_copy_dtod(void *dst, const void *src, size_t bytes) {
  return poly_hip_copy_dtod_checked(dst, src, bytes, NULL);
}
PolyHipProgram *poly_compile_hip(const char *source, const char *fn_name) {
  return poly_compile_hip_checked(source, fn_name, NULL);
}
int poly_hip_launch(
    PolyHipProgram *prog,
    void **args,
    int n_args,
    int gx,
    int gy,
    int gz,
    int bx,
    int by,
    int bz
) {
  return poly_hip_launch_checked(prog, args, n_args, gx, gy, gz, bx, by, bz, NULL);
}
int poly_hip_sync(void) {
  return poly_hip_sync_checked(NULL);
}
int poly_hip_memset(void *ptr, unsigned char val, size_t bytes) {
  return poly_hip_memset_checked(ptr, val, bytes, NULL);
}

#endif /* POLY_HAS_HIP */
