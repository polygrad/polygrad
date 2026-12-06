/* Exercise the HIP owner with deterministic driver results, without requiring
 * an AMD adapter. The ordinary hardware suite still tests real HIP execution. */
#define POLY_HAS_HIP 1
#include "../src/runtime_hip.c"
#include <assert.h>

static int driver_status, unloaded;
static void fake_initialize(void) {
  hip_state = HIP_INIT_OK;
}
static hipError_t fake_copy(void *dst, const void *src, size_t n, int kind) {
  (void)dst;
  (void)src;
  (void)n;
  (void)kind;
  return driver_status;
}
static hipError_t fake_malloc(void **out, size_t size) {
  (void)size;
  if (!driver_status) *out = (void *)(uintptr_t)64;
  return driver_status;
}
static hipError_t fake_sync(void) {
  return driver_status;
}
static hipError_t fake_memset(void *ptr, int value, size_t size) {
  (void)ptr;
  (void)value;
  (void)size;
  return driver_status;
}
static hipError_t fake_launch(
    hipFunction_t f,
    unsigned gx,
    unsigned gy,
    unsigned gz,
    unsigned bx,
    unsigned by,
    unsigned bz,
    unsigned shared,
    void *stream,
    void **args,
    void **extra
) {
  (void)f;
  (void)gx;
  (void)gy;
  (void)gz;
  (void)bx;
  (void)by;
  (void)bz;
  (void)shared;
  (void)stream;
  (void)args;
  (void)extra;
  return driver_status;
}
static amd_comgr_status_t fake_action(amd_comgr_action_info_t *info) {
  (void)info;
  return 73;
}
static hipError_t fake_unload(hipModule_t module) {
  (void)module;
  unloaded++;
  return 0;
}

static void check(const PolyDiagnostic *d, const char *phase, int code) {
  assert(d->severity == 2 && d->version == 1 && d->size == sizeof(*d));
  assert(!strcmp(d->code, "HIP_API_FAILED"));
  assert(!strcmp(d->phase, phase) && !strcmp(d->device, "hip"));
  assert(d->native_code == code && (d->flags & 2));
  assert(d->message[0]);
}
int main(void) {
  pthread_once(&hip_once, fake_initialize);
  hip_api.hipMemcpy = fake_copy;
  hip_api.hipMalloc = fake_malloc;
  hip_api.hipDeviceSynchronize = fake_sync;
  hip_api.hipMemset = fake_memset;
  hip_api.hipModuleLaunchKernel = fake_launch;
  hip_api.hipModuleUnload = fake_unload;
  hip_api.create_action_info = fake_action;
  PolyDiagnostic d = {0}, first;
  driver_status = 17;
  assert(!poly_hip_alloc_checked(64, &d));
  check(&d, "buffer.hip.allocate", 17);
  first = d;
  driver_status = 18;
  assert(poly_hip_copy_htod_checked((void *)1, (void *)2, 4, &d) == -1);
  assert(!memcmp(&d, &first, sizeof(d))); /* cleanup/nesting preserves first cause */
  d.severity = 0;
  assert(poly_hip_copy_dtoh_checked((void *)1, (void *)2, 4, &d) == -1);
  check(&d, "buffer.hip.copyout", 18);
  assert(!strcmp(d.native_domain, "hip.runtime"));
  d.severity = 0;
  assert(poly_hip_copy_dtod_checked((void *)1, (void *)2, 4, &d) == -1);
  check(&d, "buffer.hip.copy", 18);
  d.severity = 0;
  assert(poly_hip_memset_checked((void *)1, 0, 4, &d) == -1);
  check(&d, "buffer.hip.memset", 18);
  PolyHipProgram program = {(void *)1, (void *)2};
  d.severity = 0;
  assert(poly_hip_launch_checked(&program, NULL, 0, 1, 1, 1, 1, 1, 1, &d) == -1);
  check(&d, "execute.hip", 18);
  d.severity = 0;
  assert(poly_hip_sync_checked(&d) == -1);
  check(&d, "execute.hip.sync", 18);
  d.severity = 0;
  assert(!poly_compile_hip_checked("source", "entry", &d));
  check(&d, "compile.hip", 73);
  assert(!strcmp(d.native_domain, "amd.comgr"));
  assert(unloaded == 0); /* failed construction never owned a module */
  driver_status = 0;
  d.severity = 0;
  assert(poly_hip_copy_htod_checked((void *)1, (void *)2, 4, &d) == 0);
  assert(poly_hip_sync_checked(&d) == 0 && !d.severity);
  assert(!memcmp(&first.code, "HIP_API_FAILED", sizeof("HIP_API_FAILED")));
  puts("HIP diagnostics: 8 failure/ownership checks and recovery passed (injected driver)");
  return 0;
}
