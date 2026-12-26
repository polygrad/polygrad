#include "error.h"
/* device.c -- Buffer operations */

#include "device.h"
#include "runtime/checked.h"
#include "runtime/target.h"
#include "ctx.h"
#include "utils.h"
#include "engine/schedule.h"
#include "runtime_wasm.h"
#include "runtime_webgpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#ifndef __EMSCRIPTEN__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static _Thread_local PolyFrontendBufferReleaseFn g_frontend_buffer_release = NULL;

/* The runtime compiler can differ from the one that built Polygrad. With
 * CC unset the native renderer may fall back to GCC. Scalar loops and 2D
 * register tiles both depend on Clang's vectorizer. Ordered reductions
 * require LLVM flags and forbid the GCC fallback. */
bool poly_cpu_clang_loops(void) {
  if (poly_getenv_flag("POLY_CPU_ORDERED_REDUCTIONS")) return true;
  const char *cc = getenv("CC");
  if (!cc) return false;
  const char *base = strrchr(cc, '/');
  base = base ? base + 1 : cc;
  return !strcmp(base, "clang") ||
         (!strncmp(base, "clang-", 6) && base[6] >= '0' && base[6] <= '9');
}

PolyTargetInfo poly_target_info(PolyDevice device) {
#ifdef POLY_HAS_CUDA
  if (device == POLY_DEVICE_CUDA) return poly_cuda_target_info();
#endif
  PolyTargetInfo info = {.total_bytes = SIZE_MAX};
  /* The Wasm runner executes one work item at a time in this module. */
  if (device == POLY_DEVICE_WASM) info.processors = 1;
#ifndef __EMSCRIPTEN__
  if (device == POLY_DEVICE_CPU) {
    info.processors = poly_getenv_flag_default("THREADS", true) ? poly_cpu_thread_count() : 1;
#ifdef _SC_LEVEL3_CACHE_SIZE
    long cache = sysconf(_SC_LEVEL3_CACHE_SIZE);
    if (cache > 0) info.cache_bytes = (size_t)cache;
#endif
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    if (pages >= 0 && page > 0 && (size_t)pages <= SIZE_MAX / (size_t)page)
      info.total_bytes = (size_t)pages * (size_t)page;
#endif
  }
#else
  (void)device;
#endif
  return info;
}

#ifdef POLY_TESTING
static _Thread_local int buffer_handle_fail_after = -1;
static _Thread_local int buffer_view_proof_count;
int poly_test_buffer_view_proof_count(bool reset) {
  int count = buffer_view_proof_count;
  if (reset) buffer_view_proof_count = 0;
  return count;
}
void poly_test_buffer_handle_fail_after(int count) {
  buffer_handle_fail_after = count;
}
#endif

/* C allocation below Tinygrad 2026-08-22/a9069c177a9d Buffer refcounts.
 * MultiBuffer pointer arrays trail the handle; child handles remain explicit. */
static PolyBuffer *poly_buffer_handle_new(int n_bufs) {
#ifdef POLY_TESTING
  if (buffer_handle_fail_after == 0) {
    buffer_handle_fail_after = -1;
    return NULL;
  }
  if (buffer_handle_fail_after > 0) buffer_handle_fail_after--;
#endif
  if (n_bufs < 0 || (size_t)n_bufs > (SIZE_MAX - sizeof(PolyBuffer)) / sizeof(PolyBuffer *))
    return NULL;
  PolyBuffer *buffer = calloc(1, sizeof(*buffer) + (size_t)n_bufs * sizeof(PolyBuffer *));
  if (buffer && n_bufs > 0) buffer->bufs = (PolyBuffer **)(buffer + 1);
  return buffer;
}

void poly_set_frontend_buffer_release(PolyFrontendBufferReleaseFn fn) {
  g_frontend_buffer_release = fn;
}

void poly_frontend_buffer_release_key(uintptr_t buffer_key) {
  if (g_frontend_buffer_release) g_frontend_buffer_release(buffer_key);
}

static PolyFrontendBufferReleaseFn frontend_buffer_release_for_ctx(PolyCtx *ctx) {
  if (ctx && ctx->frontend_buffer_release) return ctx->frontend_buffer_release;
  return g_frontend_buffer_release;
}

uint64_t poly_buffer_get_key(PolyCtx *ctx, PolyUOp *buf) {
  return (uint64_t)(uintptr_t)poly_buffer_get(ctx, buf);
}

static PolyDevice host_memory_device(void) {
  /* Buffer.as_memoryview / allocator._copyout use host storage independently
   * of DEV. A compute default must never relabel a C pointer as GPU memory. */
#ifdef __EMSCRIPTEN__
  return POLY_DEVICE_WASM;
#else
  return POLY_DEVICE_CPU;
#endif
}

PolyBuffer poly_buffer_make_host_view(void *ptr, size_t nbytes) {
  PolyDevice dev = host_memory_device();
  const PolyBackendDesc *be = poly_backend_get(dev);
  return (PolyBuffer){
      .ptr = ptr,
      .nbytes = nbytes,
      .device = dev,
      .owned = false,
      .allocator = be ? be->get_allocator() : NULL,
      .src = NULL,
      .valid = true,
      .frontend_release = NULL,
      .memory_accounted = false,
      .memory_device = POLY_DEVICE_AUTO,
      .device_uop = NULL,
      .memory_device_uop = NULL,
  };
}

static void poly_ctx_record_buffer_copy(PolyCtx *ctx, size_t nbytes) {
  if (!ctx || nbytes == 0) return;
  ctx->buffer_copy_count++;
  ctx->buffer_copy_bytes += nbytes;
}

static size_t poly_buffer_copy_nbytes(const PolyBuffer *dst, const PolyBuffer *src) {
  if (!dst || !src) return 0;
  size_t nbytes = dst->nbytes;
  if (src->nbytes > 0 && (nbytes == 0 || src->nbytes < nbytes)) nbytes = src->nbytes;
  return nbytes;
}

/* Device helpers */

PolyDevice poly_device_default(void) {
  const char *target = getenv("POLY_DEV");
  if (!target || !target[0]) target = getenv("DEV");
  if (target && target[0]) {
    /* helpers.Target uses device:renderer:arch, not device ordinals. Only
     * the implemented single-target subset can select a C backend. */
    if (strchr(target, ';') || strchr(target, '+') ||
        (strchr(target, ':') && strcasecmp(target, "CPU:X86") != 0))
      return POLY_DEVICE_AUTO;
    if (strcasecmp(target, "AUTO") != 0) {
      PolyDevice device = poly_device_by_name(target);
      return poly_device_can_execute(device) ? device : POLY_DEVICE_AUTO;
    }
  }
  return host_memory_device();
}

bool poly_device_can_execute(PolyDevice dev) {
  /* Tinygrad@2026-08-22/a9069c177a9d exposes PYTHON as a compiled execution
   * device (runtime/ops_python.py:237-249). HOST is Polygrad's C spelling. */
  return dev != POLY_DEVICE_AUTO && dev != POLY_DEVICE_DISK;
}

bool poly_devices_share_storage(PolyDevice a, PolyDevice b) {
  if (a == b) return true;
  const PolyBackendDesc *ba = poly_backend_get(a);
  const PolyBackendDesc *bb = poly_backend_get(b);
  if (!ba || !bb) return false;
  const PolyAllocator *aa = ba->get_allocator();
  const PolyAllocator *ab = bb->get_allocator();
  return aa && ab && aa == ab;
}

typedef struct {
  const char *name;
  PolyDevice device;
} PolyDeviceNameEntry;

static const PolyDeviceNameEntry POLY_DEVICE_NAMES[] = {
    {"auto", POLY_DEVICE_AUTO},     {"host", POLY_DEVICE_HOST},   {"cpu", POLY_DEVICE_CPU},
    {"interp", POLY_DEVICE_INTERP}, {"wasm", POLY_DEVICE_WASM},   {"webgpu", POLY_DEVICE_WEBGPU},
    {"cuda", POLY_DEVICE_CUDA},     {"hip", POLY_DEVICE_HIP},     {"x86", POLY_DEVICE_X86},
    {"disk", POLY_DEVICE_DISK},     {"python", POLY_DEVICE_HOST},
};

PolyDevice poly_device_by_name(const char *name) {
  if (!name || !name[0]) return POLY_DEVICE_AUTO;
  /* DISK device strings carry an arbitrary filesystem path. Recognize the
   * device prefix before copying short execution-device names into the fixed
   * normalization buffer. */
  size_t input_n = strlen(name);
  if (input_n >= 5 && tolower((unsigned char)name[0]) == 'd' &&
      tolower((unsigned char)name[1]) == 'i' && tolower((unsigned char)name[2]) == 's' &&
      tolower((unsigned char)name[3]) == 'k' && name[4] == ':')
    return POLY_DEVICE_DISK;
  char buf[64];
  size_t n = input_n;
  if (n >= sizeof(buf)) return POLY_DEVICE_AUTO;
  for (size_t i = 0; i <= n; i++)
    buf[i] = (char)tolower((unsigned char)name[i]);
  name = buf;
  /* Pinned Device._canonicalize removes only a terminal ordinal zero.  Keep
   * nonzero ordinals unresolved until residency/runtime/cache identity carries
   * them; resolving CUDA:1 to the CUDA backend here would execute on GPU 0. */
  if (n >= 2 && buf[n - 2] == ':' && buf[n - 1] == '0') buf[n - 2] = '\0';
#ifdef __EMSCRIPTEN__
  if (!strcmp(name, "cpu")) return POLY_DEVICE_WASM;
#endif
  if (strncmp(name, "cpu:", 4) == 0) name += 4;
  if (strncmp(name, "disk:", 5) == 0) name = "disk";
  for (size_t i = 0; i < sizeof(POLY_DEVICE_NAMES) / sizeof(POLY_DEVICE_NAMES[0]); i++)
    if (strcmp(name, POLY_DEVICE_NAMES[i].name) == 0) return POLY_DEVICE_NAMES[i].device;
  return POLY_DEVICE_AUTO;
}

const char *poly_device_name(PolyDevice device) {
  for (size_t i = 0; i < sizeof(POLY_DEVICE_NAMES) / sizeof(POLY_DEVICE_NAMES[0]); i++)
    if (POLY_DEVICE_NAMES[i].device == device) return POLY_DEVICE_NAMES[i].name;
  return "auto";
}

static char *poly_device_canonical_name(const char *name, char *scratch, size_t capacity) {
  if (!name || !name[0]) return NULL;
#ifdef __EMSCRIPTEN__
  /* CPU is the Wasm host backend. Put that identity in DEVICE too, so
   * Tensor transfers and Model placement see the same physical graph. */
  if (poly_device_by_name(name) == POLY_DEVICE_WASM) name = "WASM";
#endif
  size_t n = strlen(name);
  char *canonical = n < capacity ? scratch : malloc(n + 1);
  if (!canonical) return NULL;
  const char *sep = strchr(name, ':');
  size_t prefix_n = sep ? (size_t)(sep - name) : n;
  for (size_t i = 0; i < prefix_n; i++)
    canonical[i] = (char)toupper((unsigned char)name[i]);
  memcpy(canonical + prefix_n, name + prefix_n, n - prefix_n + 1);
  if (n >= 2 && canonical[n - 2] == ':' && canonical[n - 1] == '0') canonical[n - 2] = '\0';
  if (strcmp(canonical, "PYTHON") == 0) memcpy(canonical, "HOST", 5);
  return canonical;
}

PolyUOp *poly_device_uop_from_name(PolyCtx *ctx, const char *name) {
  if (!ctx) return NULL;
  char scratch[128];
  char *canonical = poly_device_canonical_name(name, scratch, sizeof(scratch));
  if (!canonical) return NULL;
  PolyUOp *ret = poly_uop0(ctx, POLY_OP_DEVICE, POLY_VOID, poly_arg_str(canonical));
  /* UOp/CSE copies the argument before this scratch storage expires. Long
   * device names (notably case-sensitive DISK paths) retain the heap fallback. */
  if (canonical != scratch) free(canonical);
  return ret;
}

PolyUOp *poly_device_uop_from_names(PolyCtx *ctx, const char **names, int n) {
  if (!ctx || n < 0 || n > UINT16_MAX || (n > 0 && !names)) return NULL;
  if (n == 1) return poly_device_uop_from_name(ctx, names[0]);
  const char **canonical = n > 0 ? calloc((size_t)n, sizeof(*canonical)) : NULL;
  if (n > 0 && !canonical) return NULL;
  for (int i = 0; i < n; i++) {
    canonical[i] = poly_device_canonical_name(names[i], NULL, 0);
    if (!canonical[i]) {
      for (int j = 0; j < i; j++)
        free((void *)canonical[j]);
      free(canonical);
      return NULL;
    }
  }
  PolyUOp *ret = poly_uop0(ctx, POLY_OP_DEVICE, POLY_VOID, poly_arg_string_tuple(canonical, n));
  for (int i = 0; i < n; i++)
    free((void *)canonical[i]);
  free(canonical);
  return ret;
}

PolyUOp *poly_device_uop(PolyCtx *ctx, PolyDevice device) {
  if (!ctx) return NULL;
  if (device == POLY_DEVICE_AUTO) return poly_uop0(ctx, POLY_OP_DEVICE, POLY_VOID, poly_arg_none());
  return poly_device_uop_from_name(ctx, poly_device_name(device));
}

static bool buffer_try_device(PolyCtx *ctx, PolyUOp *buf, PolyDevice backend, PolyUOp **device) {
  if (!poly_uop_try_device(ctx, buf, device)) return false;
  /* A host mirror can intentionally use another backend. Never lose an
   * exact ordinal just because resolving the graph identity failed. */
  if (backend == POLY_DEVICE_AUTO || poly_uop_device_from_device_uop(*device) == backend)
    return true;
  *device = poly_device_uop(ctx, backend);
  return *device != NULL;
}

static void *disk_alloc(size_t nbytes, void *dev_ctx) {
  /* DiskAllocator._alloc/_might_open: the full DEVICE identity supplies the
   * path. Shared mappings preserve aliases across independently owned buffers;
   * growing a file never truncates existing trailing data. */
#ifndef __EMSCRIPTEN__
  const PolyUOp *device = dev_ctx;
  if (!device || device->arg.kind != POLY_ARG_STRING || !device->arg.str ||
      strlen(device->arg.str) <= 5 || nbytes == 0 || nbytes > INT64_MAX)
    return NULL;
  int fd = open(device->arg.str + 5, O_RDWR | O_CREAT, 0600);
  if (fd < 0) return NULL;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 0 ||
      (S_ISREG(st.st_mode) && (uint64_t)st.st_size < nbytes && ftruncate(fd, (off_t)nbytes) != 0)) {
    close(fd);
    return NULL;
  }
  void *ptr = mmap(NULL, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  return ptr == MAP_FAILED ? NULL : ptr;
#else
  (void)nbytes;
  (void)dev_ctx;
  return NULL;
#endif
}

static void *buffer_allocate_storage(
    PolyCtx *ctx,
    const PolyAllocator *allocator,
    PolyUOp *device,
    size_t nbytes
) {
  if (!allocator || !allocator->alloc) return NULL;
  return poly_allocator_alloc_in_scope(
      ctx, allocator, nbytes, allocator->alloc == disk_alloc ? device : allocator->dev_ctx
  );
}

static void disk_free_alloc(const PolyBuffer *buffer, void *dev_ctx) {
  (void)dev_ctx;
#ifndef __EMSCRIPTEN__
  if (buffer && buffer->ptr && buffer->nbytes) munmap(buffer->ptr, buffer->nbytes);
#else
  (void)buffer;
#endif
}

static int disk_copy_in(const PolyBuffer *dst, const PolyBuffer *src, size_t n, void *dev_ctx) {
  (void)dev_ctx;
  if (!dst || !dst->ptr || !src || !src->ptr) return -1;
  memcpy(dst->ptr, src->ptr, n);
  return 0;
}

static int disk_copy_out(const PolyBuffer *dst, const PolyBuffer *src, size_t n, void *dev_ctx) {
  (void)dev_ctx;
  if (!dst || !dst->ptr || !src || !src->ptr) return -1;
  memcpy(dst->ptr, src->ptr, n);
  return 0;
}

static int disk_copy_between(
    const PolyBuffer *dst,
    const PolyBuffer *src,
    size_t n,
    void *dev_ctx
) {
  return disk_copy_in(dst, src, n, dev_ctx);
}

static const PolyAllocator POLY_DISK_ALLOCATOR = {
    .alloc = disk_alloc,
    .free = disk_free_alloc,
    .copy_in = disk_copy_in,
    .copy_out = disk_copy_out,
    .copy_between = disk_copy_between,
    .host_addressable = true,
    .dev_ctx = NULL,
};

const PolyAllocator *poly_disk_get_allocator(void) {
  return &POLY_DISK_ALLOCATOR;
}

PolyUOp *poly_buffer_from_file(PolyCtx *ctx, const char *path, int dtype_id) {
  if (!ctx || !path || !path[0]) return NULL;
#ifdef __EMSCRIPTEN__
  (void)dtype_id;
  return NULL;
#else
  PolyDType scalar;
  if (!poly_dtype_by_id(dtype_id, &scalar)) return NULL;
  int itemsize = poly_dtype_itemsize(scalar);
  if (itemsize <= 0) return NULL;

  bool shared = true;
  int fd = open(path, O_RDWR);
  if (fd < 0) {
    shared = false;
    fd = open(path, O_RDONLY);
  }
  if (fd < 0) return NULL;

  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 0) {
    close(fd);
    return NULL;
  }
  uint64_t file_bytes = (uint64_t)st.st_size;
  uint64_t mapped_bytes = file_bytes - (file_bytes % (uint64_t)itemsize);
  if (mapped_bytes > SIZE_MAX || mapped_bytes / (uint64_t)itemsize > INT64_MAX) {
    close(fd);
    return NULL;
  }

  void *ptr = NULL;
  if (mapped_bytes > 0) {
    int flags = shared ? MAP_SHARED : MAP_PRIVATE;
    ptr = mmap(NULL, (size_t)mapped_bytes, PROT_READ | PROT_WRITE, flags, fd, 0);
    if (ptr == MAP_FAILED) {
      close(fd);
      return NULL;
    }
  }
  close(fd);

  int64_t numel = (int64_t)(mapped_bytes / (uint64_t)itemsize);
  /* Pinned Tensor(Path) keeps the complete DISK:path identity in the BUFFER's
   * DEVICE source (device.py file-backed allocator, tensor.py constructor).
   * Backend selection remains POLY_DEVICE_DISK, but graph/cache identity must
   * not discard the path. */
  char *disk_name = malloc(strlen(path) + 6);
  if (!disk_name) {
    if (ptr) munmap(ptr, (size_t)mapped_bytes);
    return NULL;
  }
  sprintf(disk_name, "DISK:%s", path);
  PolyUOp *device_uop = poly_device_uop_from_name(ctx, disk_name);
  /* Current Tensor(Path) uses UOp.new_buffer with the complete DISK:path
   * identity (tensor.py:311-320; uop/ops.py:811-817). */
  PolyUOp *buf =
      device_uop ? poly_uop_new_buffer(ctx, device_uop, numel, scalar, poly_ctx_next_unique_id(ctx))
                 : NULL;
  free(disk_name);
  if (!buf) {
    if (ptr) munmap(ptr, (size_t)mapped_bytes);
    return NULL;
  }
  PolyBuffer mapped = {
      .ptr = ptr,
      .nbytes = (size_t)mapped_bytes,
      .device = POLY_DEVICE_DISK,
      .owned = mapped_bytes > 0,
      .allocator = &POLY_DISK_ALLOCATOR,
      .src = NULL,
      .valid = true,
      .frontend_release = NULL,
      .memory_accounted = false,
      .memory_device = POLY_DEVICE_DISK,
      .device_uop = device_uop,
      .memory_device_uop = device_uop,
  };
  if (poly_buffer_adopt(ctx, buf, &mapped) != 0) {
    if (ptr) munmap(ptr, (size_t)mapped_bytes);
    return NULL;
  }
  return buf;
#endif
}

/* Create a BUFFER UOp and attach frontend-owned host bytes in ctx->buffers.
 * Wraps in RESHAPE(BUFFER) when ndim > 1. Frontends must keep ptr alive
 * for as long as the buffer is reachable. */
PolyUOp *poly_buffer_from_host(
    PolyCtx *ctx,
    void *ptr,
    size_t nbytes,
    int dtype_id,
    int64_t *dims,
    int ndim
) {
  if (!ctx) return NULL;
  if (ndim < 0 || ndim > POLY_MAX_DIMS || (ndim > 0 && !dims)) return NULL;
  PolyDType scalar;
  if (!poly_dtype_by_id(dtype_id, &scalar)) return NULL;
  /* Infer numel from shape when provided; fall back to nbytes / itemsize. */
  int64_t numel = 1;
  if (dims && ndim > 0) {
    for (int i = 0; i < ndim; i++) {
      if (dims[i] < 0) return NULL;
      if (dims[i] != 0 && numel > INT64_MAX / dims[i]) return NULL;
      numel *= dims[i];
    }
  } else {
    int isize = poly_dtype_itemsize(scalar);
    numel = (isize > 0) ? (int64_t)(nbytes / (size_t)isize) : 0;
    if (numel < 1) numel = 1;
  }
  /* Tinygrad 2026-08-22/a9069c177a9d uop/ops.py:828-839 always creates the
   * imported BUFFER on PYTHON before the target-device COPY. */
  PolyDevice source_device = POLY_DEVICE_HOST;
  PolyUOp *source_device_uop = poly_device_uop(ctx, source_device);
  PolyUOp *buf =
      source_device_uop
          ? poly_uop_new_buffer(ctx, source_device_uop, numel, scalar, poly_ctx_next_unique_id(ctx))
          : NULL;
  if (!buf) return NULL;
  /* Register imported source data in ctx->buffers so graph-driven realize can
   * materialize it through the creation COPY. */
  if (poly_buffer_set(ctx, buf, ptr, nbytes, (int)POLY_DEVICE_HOST) != 0) return NULL;
  /* BUFFER is 1D; a multi-dim tensor needs RESHAPE on top so the scheduler
   * sees the intended shape. */
  if (ndim > 1) return poly_uop_reshape(ctx, buf, dims, ndim);
  return buf;
}

PolyUOp *poly_buffer_from_host_unique(
    PolyCtx *ctx,
    PolyUOp *unique,
    PolyDType scalar_dtype,
    int64_t numel,
    void *ptr,
    size_t nbytes,
    PolyDevice *out_source_device
) {
  if (!ctx || !unique || unique->op != POLY_OP_UNIQUE || numel < 0) return NULL;
  PolyDevice source_device = POLY_DEVICE_HOST;
  PolyUOp *device = poly_device_uop(ctx, source_device);
  PolyUOp *buffer = device && unique->arg.kind == POLY_ARG_INT
                        ? poly_uop_new_buffer(ctx, device, numel, scalar_dtype, unique->arg.i)
                        : NULL;
  if (!buffer) return NULL;

  if (poly_buffer_set(ctx, buffer, ptr, nbytes, (int)POLY_DEVICE_HOST) != 0) return NULL;
  if (out_source_device) *out_source_device = source_device;
  return buffer;
}

void poly_buffer_free(PolyCtx *ctx, PolyBuffer *b) {
  if (!b) return;
  if (poly_buffer_is_multi(b)) {
    if (b->owns_bufs) {
      for (int i = 0; i < b->n_bufs; i++)
        if (b->bufs[i]) poly_buffer_free_chain(ctx, b->bufs[i]);
    }
    b->bufs = NULL;
    b->n_bufs = 0;
    b->owns_bufs = false;
  }
  if (b->owned && b->allocator && b->allocator->free) b->allocator->free(b, b->allocator->dev_ctx);
  if (b->memory_accounted)
    poly_ctx_record_memory_free_exact(ctx, b->memory_device_uop, b->memory_device, b->nbytes);
  b->ptr = NULL;
  b->base = NULL;
  b->offset = 0;
  b->owned = false;
  b->valid = false;
  b->memory_accounted = false;
  b->memory_device = POLY_DEVICE_AUTO;
  b->device_uop = NULL;
  b->memory_device_uop = NULL;
}

/* Free current residency + retained src. Assumes the no-chains invariant
 * (b->src is a root, never another current). Breaks the link before freeing
 * to avoid recursion surprises, and clears ownership to guard against double-
 * free if `src` is somehow shared (which the design forbids, but defense). */
void poly_buffer_free_chain(PolyCtx *ctx, PolyBuffer *b) {
  if (!b) return;
  PolyBuffer *src = b->src;
  b->src = NULL;
  poly_buffer_free(ctx, b);
  free(b);
  if (src) poly_buffer_free_chain(ctx, src);
}

/* C residency replacement below Tinygrad Buffer.allocate/deallocate and
 * Buffer.view. Existing cached aliases borrow metadata, so they cannot survive
 * retirement of their owner. Reject that operation instead of adding a second
 * retention/lifetime mechanism. base is borrowed; src/owned children retire. */
static bool buffer_retirement_contains(const PolyBuffer *retired, const PolyBuffer *needle) {
  if (!retired || !needle) return false;
  if (retired == needle || buffer_retirement_contains(retired->src, needle)) return true;
  if (retired->owns_bufs)
    for (int i = 0; i < retired->n_bufs; i++)
      if (buffer_retirement_contains(retired->bufs[i], needle)) return true;
  return false;
}

static bool buffer_storage_overlaps(const PolyBuffer *retired, const PolyBuffer *value) {
  if (!retired) return false;
  if (retired->owned && retired->ptr && value->ptr) {
    if (retired->device == value->device && retired->ptr == value->ptr) return true;
    if (retired->allocator && retired->allocator->host_addressable && value->allocator &&
        value->allocator->host_addressable) {
      uintptr_t a = (uintptr_t)retired->ptr, b = (uintptr_t)value->ptr;
      if (b >= a ? b - a < retired->nbytes : a - b < value->nbytes) return true;
    }
  }
  if (buffer_storage_overlaps(retired->src, value)) return true;
  if (retired->owns_bufs)
    for (int i = 0; i < retired->n_bufs; i++)
      if (buffer_storage_overlaps(retired->bufs[i], value)) return true;
  return false;
}

static bool buffer_depends_on_retirement(const PolyBuffer *value, const PolyBuffer *retired) {
  if (!value) return false;
  if (buffer_retirement_contains(retired, value) || buffer_storage_overlaps(retired, value) ||
      buffer_depends_on_retirement(value->base, retired) ||
      buffer_depends_on_retirement(value->src, retired))
    return true;
  for (int i = 0; i < value->n_bufs; i++)
    if (buffer_depends_on_retirement(value->bufs[i], retired)) return true;
  return false;
}

bool poly_buffer_may_alias(const PolyBuffer *a, const PolyBuffer *b) {
  if (!a || !b) return false;
  if (a == b) return true;
  if (a->base && poly_buffer_may_alias(a->base, b)) return true;
  if (b->base && poly_buffer_may_alias(a, b->base)) return true;
  if (a->src && poly_buffer_may_alias(a->src, b)) return true;
  if (b->src && poly_buffer_may_alias(a, b->src)) return true;
  for (int i = 0; i < a->n_bufs; i++)
    if (poly_buffer_may_alias(a->bufs[i], b)) return true;
  for (int i = 0; i < b->n_bufs; i++)
    if (poly_buffer_may_alias(a, b->bufs[i])) return true;
  if (!a->ptr || !b->ptr) return a->frontend_release || b->frontend_release;
  if (a->allocator && a->allocator->host_addressable && b->allocator &&
      b->allocator->host_addressable) {
    uintptr_t x = (uintptr_t)a->ptr, y = (uintptr_t)b->ptr;
    return x <= y ? y - x < a->nbytes : x - y < b->nbytes;
  }
  if (a->device != b->device) return false;
  if (a->ptr == b->ptr) return true;
  /* Views with known bases were handled above. Other borrowed GPU handles
   * may refer to suballocations whose address ranges are not observable. */
  return (!a->owned && !a->base) || (!b->owned && !b->base);
}

typedef struct {
  const PolyUOp *key;
  const PolyBuffer *retired;
  bool aliased;
} BufferReplacementCheck;

static void buffer_replacement_check(const void *key, void *value, void *arg) {
  BufferReplacementCheck *check = arg;
  if (key != check->key && !check->aliased)
    check->aliased = buffer_depends_on_retirement(value, check->retired);
}

static int buffer_publish_replacement(PolyCtx *ctx, PolyUOp *buf, PolyBuffer *candidate) {
  if (!buffer_try_device(ctx, buf, candidate->device, &candidate->device_uop) ||
      (candidate->memory_accounted &&
       !buffer_try_device(ctx, buf, candidate->memory_device, &candidate->memory_device_uop))) {
    free(candidate);
    return -1;
  }
  PolyBuffer *old = poly_buffer_get(ctx, buf);
  if (old) {
    BufferReplacementCheck check = {buf, old, buffer_depends_on_retirement(candidate, old)};
    if (!check.aliased) poly_map_foreach(ctx->buffers, buffer_replacement_check, &check);
    if (check.aliased) {
      /* Ownership transfers only on success; never release candidate bytes. */
      free(candidate);
      return -1;
    }
  }
  /* The map retains its existing fatal-OOM policy. Publish before invoking
   * old allocator/frontend callbacks, which may inspect the current binding. */
  poly_buffer_publish_metadata(ctx, buf, candidate);
  ctx->collection_requested = true;
  if (old) poly_buffer_free_chain(ctx, old);
  return 0;
}

int poly_buffer_set(PolyCtx *ctx, PolyUOp *buf, void *ptr, size_t nbytes, int device) {
  if (!ctx || !buf) return -1;

  const PolyBackendDesc *be = poly_backend_get((PolyDevice)device);
  if (!be) return -1;
  PolyBuffer *h = poly_buffer_handle_new(0);
  if (!h) return -1;
  *h = (PolyBuffer){
      .ptr = ptr,
      .nbytes = nbytes,
      .device = (PolyDevice)device,
      .owned = ((PolyDevice)device == POLY_DEVICE_HOST),
      .allocator = be ? be->get_allocator() : NULL,
      .src = NULL,
      .valid = true, /* frontend just gave us valid data */
      .frontend_release =
          ((PolyDevice)device == POLY_DEVICE_HOST) ? frontend_buffer_release_for_ctx(ctx) : NULL,
      .memory_accounted = false,
      .memory_device = POLY_DEVICE_AUTO,
  };
  /* A nonempty HOST key with no C address publishes bytes already copied by
   * the frontend (cold WebGPU). Count that write only after publication; plain
   * pointer attachment and empty metadata are not host-data writes. */
  bool frontend_snapshot =
      !ptr && nbytes && (PolyDevice)device == POLY_DEVICE_HOST && h->frontend_release;
  int rc = buffer_publish_replacement(ctx, buf, h);
  if (rc == 0 && frontend_snapshot) {
    ctx->buffer_write_count++;
    ctx->buffer_write_bytes += nbytes;
  }
  return rc;
}

int poly_buffer_attach(PolyCtx *ctx, PolyUOp *buf, const PolyBuffer *handle) {
  if (!ctx || !buf || !handle) return -1;
  PolyBuffer *h = poly_buffer_handle_new(0);
  if (!h) return -1;
  *h = *handle;
  h->owned = false;
  /* Borrowed MultiBuffer attachments share the child array; only adopt owns it. */
  h->owns_bufs = false;
  h->src = NULL;
  h->valid = h->base ? h->base->valid : true;
  h->frontend_release = NULL;
  h->memory_accounted = false;
  h->memory_device = POLY_DEVICE_AUTO;
  h->memory_device_uop = NULL;
  if (!h->allocator) {
    const PolyBackendDesc *be = poly_backend_get(h->device);
    h->allocator = be ? be->get_allocator() : NULL;
  }
  return buffer_publish_replacement(ctx, buf, h);
}

int poly_buffer_adopt(PolyCtx *ctx, PolyUOp *buf, const PolyBuffer *handle) {
  if (!ctx || !buf || !handle) return -1;
  PolyBuffer *h = poly_buffer_handle_new(0);
  if (!h) return -1;
  *h = *handle;
  h->frontend_release = NULL;
  h->memory_device_uop = NULL;
  if (!h->allocator) {
    const PolyBackendDesc *be = poly_backend_get(h->device);
    h->allocator = be ? be->get_allocator() : NULL;
  }
  return buffer_publish_replacement(ctx, buf, h);
}

void *poly_buffer_get_ptr(PolyCtx *ctx, PolyUOp *buf) {
  PolyBuffer *b = poly_buffer_get(ctx, buf);
  return b && !poly_buffer_failed(b) && !poly_buffer_is_multi(b) ? b->ptr : NULL;
}

bool poly_buffer_failed(const PolyBuffer *buffer) {
  if (!buffer) return false;
  if (buffer->failed || (buffer->base && poly_buffer_failed(buffer->base)) ||
      (buffer->src && poly_buffer_failed(buffer->src)))
    return true;
  for (int i = 0; i < buffer->n_bufs; i++)
    if (poly_buffer_failed(buffer->bufs[i])) return true;
  return false;
}

void poly_buffer_fail(PolyBuffer *buffer) {
  if (!buffer || buffer->failed) return;
  buffer->failed = true;
  buffer->valid = false;
  /* Writes through a view can damage its base; stale host mirrors must not
   * recover pre-write values either. Failure is not transaction rollback. */
  poly_buffer_fail(buffer->base);
  poly_buffer_fail(buffer->src);
  for (int i = 0; i < buffer->n_bufs; i++)
    poly_buffer_fail(buffer->bufs[i]);
}

PolyBuffer *poly_buffer_get(PolyCtx *ctx, PolyUOp *buf) {
  if (!ctx || !buf) return NULL;
  return poly_map_get(ctx->buffers, poly_ptr_hash(buf), buf, poly_ptr_eq);
}

void poly_buffer_publish_metadata(PolyCtx *ctx, PolyUOp *key, PolyBuffer *buffer) {
  poly_map_set(ctx->buffers, poly_ptr_hash(key), key, buffer, poly_ptr_eq);
  poly_ctx_buffer_changed(ctx, key);
}

int poly_buffer_copy(PolyBuffer *dst, const PolyBuffer *src) {
  return poly_buffer_copy_in_scope(NULL, dst, src);
}

static size_t poly_buffer_nbytes_for_uop(PolyUOp *buf);

/* Current tinygrad UOp.buffer creates an unallocated Buffer object on first
 * access (uop/ops.py:922-947). C keeps the equivalent metadata in ctx. */
static PolyBuffer *poly_buffer_metadata(PolyCtx *ctx, PolyUOp *buffer) {
  PolyBuffer *cached = poly_buffer_get(ctx, buffer);
  if (cached || !ctx || !buffer || !poly_uop_is_buffer(buffer)) return cached;
  PolyUOp *device_uop = poly_uop_device_uop_cached(ctx, buffer, NULL);
  PolyDevice device = poly_uop_device_from_device_uop(device_uop);
  if (!device_uop || device == POLY_DEVICE_AUTO || device_uop->arg.kind == POLY_ARG_STRING_TUPLE)
    return NULL;
  const PolyBackendDesc *backend = poly_backend_get(device);
  PolyBuffer *metadata = poly_buffer_handle_new(0);
  if (!metadata) return NULL;
  *metadata = (PolyBuffer){
      .nbytes = poly_buffer_nbytes_for_uop(buffer),
      .device = device,
      .allocator = backend ? backend->get_allocator() : NULL,
      .valid = false,
      .device_uop = device_uop,
  };
  poly_buffer_publish_metadata(ctx, buffer, metadata);
  return metadata;
}

static int poly_buffer_refresh_view(PolyCtx *ctx, PolyBuffer *view) {
  if (!ctx || !view || !view->base) return -1;
  PolyBuffer *base = view->base;
  if (poly_buffer_handle_ensure_allocated(ctx, base) != 0 || !base->ptr ||
      view->offset > base->nbytes || view->nbytes > base->nbytes - view->offset)
    return -1;
  view->device = base->device;
  view->allocator = base->allocator;
  view->device_uop = base->device_uop;
  view->valid = base->valid;
  if (base->device == POLY_DEVICE_WEBGPU && view->offset != 0) {
#ifdef __EMSCRIPTEN__
    if (!view->ptr) {
      uintptr_t handle =
          poly_webgpu_create_buffer_view((uintptr_t)base->ptr, view->offset, view->nbytes);
      if (!handle) return -1;
      view->ptr = (void *)handle;
      view->owned = true;
    }
#else
    return -1;
#endif
  } else {
    view->ptr = (void *)((char *)base->ptr + view->offset);
  }
  return 0;
}

bool poly_buffer_is_multi(const PolyBuffer *buffer) {
  return buffer && buffer->n_bufs > 0 && buffer->bufs;
}

PolyBuffer *poly_buffer_multi_child(PolyBuffer *buffer, int index) {
  if (!poly_buffer_is_multi(buffer) || index < 0 || index >= buffer->n_bufs) return NULL;
  return buffer->bufs[index];
}

int poly_buffer_handle_ensure_allocated(PolyCtx *ctx, PolyBuffer *buffer) {
  if (!ctx || !buffer || poly_buffer_failed(buffer) || poly_buffer_is_multi(buffer) ||
      buffer->device == POLY_DEVICE_AUTO)
    return -1;

  if (buffer->base) return poly_buffer_refresh_view(ctx, buffer);

  /* Tinygrad@2026-08-22/a9069c177a9d Buffer.ensure_allocated preserves an
   * initialized PYTHON buffer and allocates an uninitialized one
   * (device.py:139-145). HOST is Polygrad's equivalent storage domain. */
  if (buffer->device == POLY_DEVICE_HOST && buffer->valid) return 0;

  if (!buffer->allocator) {
    const PolyBackendDesc *backend = poly_backend_get(buffer->device);
    buffer->allocator = backend ? backend->get_allocator() : NULL;
  }
  if (!buffer->allocator || !buffer->allocator->alloc) return -1;
  if (poly_backend_ensure_open_in_scope(ctx, buffer->device) != 0) return -1;

  if (!buffer->ptr) {
    if (buffer->nbytes == 0) return -1;
    buffer->ptr =
        buffer_allocate_storage(ctx, buffer->allocator, buffer->device_uop, buffer->nbytes);
    if (!buffer->ptr) return -1;
    /* DISK storage is the mapped file itself, including writes performed
     * through another BUFFER identity for this same path. */
    if (buffer->device == POLY_DEVICE_DISK) buffer->valid = true;
    buffer->owned = true;
    buffer->memory_accounted = true;
    buffer->memory_device = buffer->device;
    buffer->memory_device_uop =
        buffer->device_uop ? buffer->device_uop : poly_device_uop(ctx, buffer->device);
    poly_ctx_record_memory_alloc_exact(
        ctx, buffer->memory_device_uop, buffer->memory_device, buffer->nbytes
    );
  }

  /* Pinned Buffer.ensure_allocated preserves an initialized base. MultiBuffer
   * children normally have no src, but retaining the scalar rule here keeps
   * this handle-level helper exact rather than output-only. */
  if (!buffer->valid && buffer->src && buffer->src->valid) {
    size_t copied = poly_buffer_copy_nbytes(buffer, buffer->src);
    if (poly_buffer_copy_in_scope(ctx, buffer, buffer->src) != 0) return -1;
    poly_ctx_record_buffer_copy(ctx, copied);
  }
  return 0;
}

int poly_buffer_handle_get_buf(PolyCtx *ctx, PolyBuffer *buffer, PolyDevice device, void **out) {
  if (out) *out = NULL;
  if (!ctx || !buffer || !out || poly_buffer_is_multi(buffer) ||
      !poly_devices_share_storage(buffer->device, device) ||
      poly_buffer_handle_ensure_allocated(ctx, buffer) != 0)
    return -1;
  if (buffer->ptr) {
    *out = buffer->ptr;
    return 0;
  }

#ifdef __EMSCRIPTEN__
  /* Tinygrad 2026-08-22 a9069c17 Buffer.get_buf returns the allocated PYTHON
   * object used by exec_kernel. A browser HOST import instead starts as a
   * JS-owned key, so materialize it only when compiled HOST execution needs a
   * Wasm address; direct HOST-key to WebGPU copies remain unchanged. */
  if (device == POLY_DEVICE_HOST && buffer->device == POLY_DEVICE_HOST && buffer->valid &&
      !buffer->base && !buffer->src && buffer->frontend_release && buffer->allocator &&
      buffer->allocator->alloc && buffer->allocator->free) {
    size_t alloc_nbytes = buffer->nbytes ? buffer->nbytes : 1;
    void *ptr = poly_allocator_alloc_in_scope(
        ctx, buffer->allocator, alloc_nbytes, buffer->allocator->dev_ctx
    );
    if (!ptr) return -1;
    if (buffer->nbytes > 0 &&
        poly_browser_host_copy_out((uintptr_t)buffer, ptr, buffer->nbytes) != 0) {
      PolyBuffer tmp = {
          .ptr = ptr,
          .owned = true,
          .allocator = buffer->allocator,
          .memory_accounted = true,
      };
      buffer->allocator->free(&tmp, buffer->allocator->dev_ctx);
      return -1;
    }
    buffer->frontend_release((uintptr_t)buffer);
    buffer->frontend_release = NULL;
    buffer->ptr = ptr;
    buffer->owned = true;
    buffer->memory_accounted = true;
    buffer->memory_device = buffer->device;
    buffer->memory_device_uop =
        buffer->device_uop ? buffer->device_uop : poly_device_uop(ctx, buffer->device);
    poly_ctx_record_memory_alloc_exact(
        ctx, buffer->memory_device_uop, buffer->memory_device, buffer->nbytes
    );
    *out = ptr;
    return 0;
  }
#endif
  return -1;
}

void poly_buffer_remove(PolyCtx *ctx, PolyUOp *buf) {
  if (!ctx || !buf) return;
  /* Fully discarding this logical buffer: free current + src chain. */
  PolyBuffer *b = poly_buffer_get(ctx, buf);
  if (!poly_ctx_try_remove_buffer_record(ctx, buf)) return;
  if (b) poly_buffer_free_chain(ctx, b);
  poly_map_remove(ctx->buffers, poly_ptr_hash(buf), buf, poly_ptr_eq);
}

bool poly_buffer_is_allocated(PolyCtx *ctx, PolyUOp *buf) {
  PolyBuffer *b = poly_buffer_get(ctx, buf);
  if (poly_buffer_is_multi(b)) {
    for (int i = 0; i < b->n_bufs; i++) {
      PolyBuffer *child = b->bufs[i];
      if (!child || (!child->ptr && child->nbytes != 0 &&
                     !(child->device == POLY_DEVICE_HOST && child->valid)))
        return false;
    }
    return true;
  }
  return b != NULL &&
         (b->ptr != NULL || b->nbytes == 0 || (b->device == POLY_DEVICE_HOST && b->valid));
}

static bool contiguous_view_shape_numel(PolyShape shape, uint64_t *out) {
  if (!out || shape.ndim < 0) return false;
  uint64_t numel = 1;
  for (int d = 0; d < shape.ndim; d++) {
    if (shape.dims[d] < 0 || (shape.dims[d] != 0 && numel > UINT64_MAX / (uint64_t)shape.dims[d]))
      return false;
    numel *= (uint64_t)shape.dims[d];
  }
  /* UOp.contiguous_view does not match an empty movement graph. In
   * particular, its zero strides cannot define a storage-view offset. */
  if (numel == 0) return false;
  *out = numel;
  return true;
}

bool poly_uop_contiguous_view_info(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyUOp **out_identity,
    PolyShape *out_shape,
    int64_t *out_numel,
    size_t *out_byte_offset
) {
  if (!ctx || !u || !out_identity || !out_shape || !out_numel || !out_byte_offset) return false;
#ifdef POLY_TESTING
  buffer_view_proof_count++;
#endif
  *out_identity = NULL;
  *out_shape = (PolyShape){.ndim = -1};
  *out_numel = -1;
  *out_byte_offset = 0;

  const char *device = poly_uop_device_name(ctx, u);
  if (device && !strncmp(device, "CL", 2)) return false;

  int n_steps = 0;
  bool has_shrink = false;
  PolyUOp *base = u;
  while (base && base->n_src >= 1 && (base->op == POLY_OP_RESHAPE || base->op == POLY_OP_SHRINK)) {
    if (base->op == POLY_OP_SHRINK) {
      PolyUOp *starts[POLY_MAX_DIMS], *sizes[POLY_MAX_DIMS];
      int n_starts = base->arg.kind == POLY_ARG_NONE && base->n_src >= 3
                         ? poly_uop_as_shape(ctx, base->src[1], starts, POLY_MAX_DIMS)
                         : -1;
      int n_sizes = base->arg.kind == POLY_ARG_NONE && base->n_src >= 3
                        ? poly_uop_as_shape(ctx, base->src[2], sizes, POLY_MAX_DIMS)
                        : -1;
      bool canonical = n_starts >= 0 && n_starts == n_sizes;
      if (!canonical) return false;
      has_shrink = true;
    }
    n_steps++;
    base = base->src[0];
  }
  if (!has_shrink || !base || !poly_uop_has_buffer_identity(base)) return false;
  PolyUOp *identity = (PolyUOp *)poly_uop_get_buffer_identity(base);
  /* Tinygrad 2026-08-22 a9069c17 UOp.buffer resolves either Buffer or
   * MultiBuffer before computing a contiguous view (uop/ops.py:922-946). */
  PolyBuffer *storage = poly_uop_buffer_handle(ctx, identity);
  if (!storage) return false;

  PolyUOp **steps = malloc((size_t)n_steps * sizeof(*steps));
  if (!steps) return false;
  PolyUOp *cur = u;
  for (int i = 0; i < n_steps; i++, cur = cur->src[0])
    steps[i] = cur;

  PolyShape shape = poly_uop_max_shape_cached(ctx, base);
  uint64_t base_numel = 0;
  if (!contiguous_view_shape_numel(shape, &base_numel)) {
    free(steps);
    return false;
  }
  uint64_t element_offset = 0;
  for (int i = n_steps - 1; i >= 0; i--) {
    PolyUOp *step = steps[i];
    PolyShape next = poly_uop_max_shape_cached(ctx, step);
    uint64_t current_numel = 0, next_numel = 0;
    if (!contiguous_view_shape_numel(shape, &current_numel) ||
        !contiguous_view_shape_numel(next, &next_numel)) {
      free(steps);
      return false;
    }
    if (step->op == POLY_OP_RESHAPE) {
      if (current_numel != next_numel) {
        free(steps);
        return false;
      }
      shape = next;
      continue;
    }

    PolyUOp *start_items[POLY_MAX_DIMS], *size_items[POLY_MAX_DIMS];
    int n_starts = step->arg.kind == POLY_ARG_NONE && step->n_src >= 3
                       ? poly_uop_as_shape(ctx, step->src[1], start_items, POLY_MAX_DIMS)
                       : -1;
    int n_sizes = step->arg.kind == POLY_ARG_NONE && step->n_src >= 3
                      ? poly_uop_as_shape(ctx, step->src[2], size_items, POLY_MAX_DIMS)
                      : -1;
    bool canonical = n_starts == shape.ndim && n_sizes == shape.ndim;
    if (!canonical || next.ndim != shape.ndim) {
      free(steps);
      return false;
    }
    uint64_t stride = 1, start = 0, last = 0, selected = 1;
    bool empty = false, ok = true;
    for (int d = shape.ndim - 1; d >= 0; d--) {
      int64_t begin = 0, end = 0;
      int64_t bound_length = 0;
      /* UOp.contiguous_view requires a constant offset. A BIND sample must
       * not turn a symbolic view into a fixed residency alias. */
      if (poly_uop_const_i64(start_items[d], &begin) != 0 ||
          poly_uop_const_i64(size_items[d], &bound_length) != 0 ||
          __builtin_add_overflow(begin, bound_length, &end)) {
        ok = false;
        break;
      }
      int64_t dim = shape.dims[d];
      if (dim < 0 || begin < 0 || end < begin || end > dim) {
        ok = false;
        break;
      }
      uint64_t selected_length = (uint64_t)(end - begin);
      uint64_t offset;
      if (__builtin_mul_overflow((uint64_t)begin, stride, &offset) ||
          __builtin_add_overflow(start, offset, &start)) {
        ok = false;
        break;
      }
      if (selected_length == 0) {
        empty = true;
      } else {
        uint64_t tail = (uint64_t)(end - 1);
        if (__builtin_mul_overflow(tail, stride, &offset) ||
            __builtin_add_overflow(last, offset, &last) ||
            __builtin_mul_overflow(selected, selected_length, &selected)) {
          ok = false;
          break;
        }
      }
      if (__builtin_mul_overflow(stride, (uint64_t)dim, &stride)) {
        ok = false;
        break;
      }
    }
    if (!ok || (!empty && (last < start || last - start + 1 != selected)) ||
        element_offset > UINT64_MAX - start) {
      free(steps);
      return false;
    }
    element_offset += start;
    shape = next;
  }
  free(steps);

  uint64_t numel = 0;
  size_t itemsize = poly_dtype_itemsize(identity->dtype);
  if (!contiguous_view_shape_numel(shape, &numel) || numel > INT64_MAX || itemsize == 0 ||
      element_offset > SIZE_MAX / itemsize)
    return false;
  size_t byte_offset = (size_t)element_offset * itemsize;
  if (byte_offset > storage->nbytes || numel > SIZE_MAX / itemsize ||
      (size_t)numel * itemsize > storage->nbytes - byte_offset)
    return false;

  /* Unlike pinned WebGPU's no-view policy, our runtime supports aligned views
   * for writes through aliases. Never advertise an unbindable view as realized:
   * keep that movement in the graph so readback and later kernels materialize it.
   * Match js_webgpu_create_buffer_view's storage-binding alignment. */
  size_t storage_offset = storage->base ? storage->offset : 0;
  if (device && !strncmp(device, "WEBGPU", 6) &&
      (byte_offset > SIZE_MAX - storage_offset || (storage_offset + byte_offset) % 256 != 0))
    return false;

  *out_identity = identity;
  *out_shape = shape;
  *out_numel = (int64_t)numel;
  *out_byte_offset = byte_offset;
  return true;
}

static PolyBuffer *poly_buffer_view_metadata(
    PolyCtx *ctx,
    PolyUOp *key,
    PolyBuffer *parent,
    size_t nbytes,
    size_t byte_offset
);

static PolyBuffer *poly_multi_buffer_for_tuple_buffer(PolyCtx *ctx, PolyUOp *buffer) {
  if (!ctx || !buffer || buffer->op != POLY_OP_BUFFER) return NULL;
  PolyUOp *device = poly_uop_device_uop_cached(ctx, buffer, NULL);
  if (!device || device->arg.kind != POLY_ARG_STRING_TUPLE || device->arg.string_tuple.n <= 0 ||
      !device->arg.string_tuple.vals)
    return NULL;

  PolyBuffer *cached = poly_buffer_get(ctx, buffer);
  if (cached) {
    return poly_buffer_is_multi(cached) && cached->n_bufs == device->arg.string_tuple.n &&
                   cached->device_uop == device
               ? cached
               : NULL;
  }

  int n = device->arg.string_tuple.n;
  size_t nbytes = poly_buffer_nbytes_for_uop(buffer);
  PolyBuffer *multi = poly_buffer_handle_new(n);
  if (!multi) return NULL;
  PolyBuffer **children = multi->bufs;
  *multi = (PolyBuffer){.bufs = children, .n_bufs = n, .owns_bufs = true};

  for (int i = 0; i < n; i++) {
    PolyUOp *child_device = poly_device_uop_from_name(ctx, device->arg.string_tuple.vals[i]);
    PolyDevice backend = poly_uop_device_from_device_uop(child_device);
    if (!child_device || backend == POLY_DEVICE_AUTO) {
      poly_buffer_free_chain(ctx, multi);
      return NULL;
    }
    const PolyBackendDesc *be = poly_backend_get(backend);
    PolyBuffer *child = poly_buffer_handle_new(0);
    if (!child) {
      poly_buffer_free_chain(ctx, multi);
      return NULL;
    }
    *child = (PolyBuffer){
        .nbytes = nbytes,
        .device = backend,
        .allocator = be ? be->get_allocator() : NULL,
        .valid = false,
        .device_uop = child_device,
    };
    children[i] = child;
  }

  *multi = (PolyBuffer){
      .nbytes = nbytes,
      .device = POLY_DEVICE_AUTO,
      .valid = false,
      .device_uop = device,
      .bufs = children,
      .n_bufs = n,
      .owns_bufs = true,
  };
  poly_buffer_publish_metadata(ctx, buffer, multi);
  return multi;
}

static PolyBuffer *poly_multi_buffer_for_mstack(PolyCtx *ctx, PolyUOp *mstack) {
  if (!ctx || !mstack || mstack->op != POLY_OP_MSTACK || mstack->n_src == 0) return NULL;
  PolyBuffer *cached = poly_buffer_get(ctx, mstack);
  if (cached &&
      (!poly_buffer_is_multi(cached) || cached->owns_bufs || cached->n_bufs != mstack->n_src))
    return NULL;

  PolyBuffer *created = NULL;
  PolyBuffer **children = cached ? cached->bufs : NULL;
  if (!cached) {
    created = poly_buffer_handle_new(mstack->n_src);
    if (!created) return NULL;
    children = created->bufs;
  }
  size_t nbytes = 0;
  bool valid = true;
  for (int i = 0; i < mstack->n_src; i++) {
    PolyBuffer *child = poly_uop_buffer_handle(ctx, mstack->src[i]);
    if (!child || poly_buffer_is_multi(child) || (i > 0 && child->nbytes != nbytes)) {
      free(created);
      return NULL;
    }
    children[i] = child;
    nbytes = child->nbytes;
    valid = valid && child->valid;
  }

  PolyUOp *device = poly_uop_device_uop_cached(ctx, mstack, NULL);
  if (!device || device->arg.kind != POLY_ARG_STRING_TUPLE ||
      device->arg.string_tuple.n != mstack->n_src) {
    free(created);
    return NULL;
  }
  if (!cached) {
    cached = created;
    *cached = (PolyBuffer){
        .nbytes = nbytes,
        .device = POLY_DEVICE_AUTO,
        .valid = valid,
        .device_uop = device,
        .bufs = children,
        .n_bufs = mstack->n_src,
        .owns_bufs = false,
    };
  } else {
    cached->nbytes = nbytes;
    cached->valid = valid;
    cached->device_uop = device;
  }
  poly_buffer_publish_metadata(ctx, mstack, cached);
  return cached;
}

/* C storage mechanics for Tinygrad 2026-08-22 a9069c17 Buffer.view and the
 * MultiBuffer child mapping in UOp.buffer (uop/ops.py:922-946). */
static PolyBuffer *poly_buffer_view_metadata(
    PolyCtx *ctx,
    PolyUOp *key,
    PolyBuffer *parent,
    size_t nbytes,
    size_t byte_offset
) {
  if (!ctx || !key || !parent) return NULL;
  PolyBuffer *cached = poly_buffer_get(ctx, key);
  if (cached) return cached;

  if (poly_buffer_is_multi(parent)) {
    if (parent->n_bufs <= 0 || !parent->bufs) return NULL;
    cached = poly_buffer_handle_new(parent->n_bufs);
    if (!cached) return NULL;
    PolyBuffer **children = cached->bufs;
    bool valid = true;
    for (int i = 0; i < parent->n_bufs; i++) {
      PolyBuffer *source = parent->bufs[i];
      if (!source || byte_offset > source->nbytes || nbytes > source->nbytes - byte_offset)
        goto multi_view_fail;
      PolyBuffer *child = poly_buffer_handle_new(0);
      if (!child) goto multi_view_fail;
      PolyBuffer *root = source->base ? source->base : source;
      *child = *source;
      child->ptr = NULL;
      child->nbytes = nbytes;
      child->base = root;
      child->offset = (source->base ? source->offset : 0) + byte_offset;
      child->owned = false;
      child->src = NULL;
      child->frontend_release = NULL;
      child->memory_accounted = false;
      child->memory_device = POLY_DEVICE_AUTO;
      child->memory_device_uop = NULL;
      child->bufs = NULL;
      child->n_bufs = 0;
      child->owns_bufs = false;
      valid = valid && source->valid;
      children[i] = child;
    }
    PolyBuffer view = {
        .nbytes = nbytes,
        .device = POLY_DEVICE_AUTO,
        .valid = valid,
        .device_uop = parent->device_uop,
        .bufs = children,
        .n_bufs = parent->n_bufs,
        .owns_bufs = true,
    };
    *cached = view;
    poly_buffer_publish_metadata(ctx, key, cached);
    return cached;

  multi_view_fail:
    *cached = (PolyBuffer){.bufs = children, .n_bufs = parent->n_bufs, .owns_bufs = true};
    poly_buffer_free_chain(ctx, cached);
    return NULL;
  }

  if (byte_offset > parent->nbytes || nbytes > parent->nbytes - byte_offset) return NULL;
  PolyBuffer *root = parent->base ? parent->base : parent;
  PolyBuffer view = *parent;
  view.ptr = NULL;
  view.nbytes = nbytes;
  view.base = root;
  view.offset = (parent->base ? parent->offset : 0) + byte_offset;
  view.owned = false;
  view.src = NULL;
  view.frontend_release = NULL;
  view.memory_accounted = false;
  view.memory_device = POLY_DEVICE_AUTO;
  view.memory_device_uop = NULL;
  cached = poly_buffer_handle_new(0);
  if (!cached) return NULL;
  *cached = view;
  poly_buffer_publish_metadata(ctx, key, cached);
  return cached;
}

PolyBuffer *poly_uop_buffer_handle(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u) return NULL;
  if ((poly_uop_is_contiguous(u) || u->op == POLY_OP_RESHAPE || u->op == POLY_OP_DETACH ||
       u->op == POLY_OP_AFTER) &&
      u->n_src >= 1)
    return poly_uop_buffer_handle(ctx, u->src[0]);
  if (u->op == POLY_OP_MSTACK) return poly_multi_buffer_for_mstack(ctx, u);
  if (u->op == POLY_OP_MSELECT && u->n_src == 1 && u->arg.kind == POLY_ARG_INT) {
    PolyBuffer *source = poly_uop_buffer_handle(ctx, u->src[0]);
    return poly_buffer_multi_child(source, (int)u->arg.i);
  }

  const PolyUOp *identity = poly_uop_get_buffer_identity(u);
  if (identity) {
    PolyUOp *device = poly_uop_device_uop_cached(ctx, (PolyUOp *)identity, NULL);
    if (device && device->arg.kind == POLY_ARG_STRING_TUPLE)
      return poly_multi_buffer_for_tuple_buffer(ctx, (PolyUOp *)identity);
    return poly_buffer_metadata(ctx, (PolyUOp *)identity);
  }

  PolyUOp *key = poly_uop_buffer(ctx, u);
  return key ? poly_buffer_get(ctx, key) : NULL;
}

PolyUOp *poly_uop_buffer(PolyCtx *ctx, PolyUOp *u) {
  if (!ctx || !u) return NULL;
  if ((poly_uop_is_contiguous(u) || u->op == POLY_OP_RESHAPE || u->op == POLY_OP_DETACH ||
       u->op == POLY_OP_AFTER) &&
      u->n_src >= 1)
    return poly_uop_buffer(ctx, u->src[0]);
  /* Pinned UOp.buffer checks buffers before contiguous_view (ops.py:926).
   * Geometry is immutable; context borrower records protect the cached base.
   * Allocation/validity still refresh at use time, not at this lookup. */
  if ((u->op == POLY_OP_SHRINK || u->op == POLY_OP_BITCAST) && poly_buffer_get(ctx, u)) return u;
  /* Pinned UOp.buffer creates a typed Buffer.view for BITCAST after resolving
   * the source Buffer/view (uop/ops.py:838-856). This is what makes an
   * unequal-width DISK BITCAST a zero-copy typed file view instead of a
   * scalar reinterpretation kernel. Attach the non-owning runtime alias to
   * the immutable BITCAST node; graph topology stays unchanged. */
  if (u->op == POLY_OP_BITCAST && u->n_src == 1) {
#ifdef POLY_TESTING
    buffer_view_proof_count++;
#endif
    PolyBuffer *source = poly_uop_buffer_handle(ctx, u->src[0]);
    PolyShape shape = poly_uop_max_shape_cached(ctx, u);
    uint64_t numel = 0;
    size_t itemsize = poly_dtype_itemsize(u->dtype);
    if (!source || !contiguous_view_shape_numel(shape, &numel) || itemsize == 0 ||
        numel > SIZE_MAX / itemsize || (size_t)numel * itemsize != source->nbytes)
      return NULL;

    return poly_buffer_view_metadata(ctx, u, source, (size_t)numel * itemsize, 0) ? u : NULL;
  }
  if (u->op == POLY_OP_MSTACK) return poly_multi_buffer_for_mstack(ctx, u) ? u : NULL;
  if (u->op == POLY_OP_MSELECT && u->n_src == 1 && u->arg.kind == POLY_ARG_INT) {
    if (u->src[0] && u->src[0]->op == POLY_OP_MSTACK && u->arg.i >= 0 &&
        u->arg.i < u->src[0]->n_src)
      return poly_uop_buffer(ctx, u->src[0]->src[(int)u->arg.i]);
    return NULL;
  }
  const PolyUOp *identity = poly_uop_get_buffer_identity(u);
  if (identity) {
    PolyUOp *device = poly_uop_device_uop_cached(ctx, (PolyUOp *)identity, NULL);
    if (device && device->arg.kind == POLY_ARG_STRING_TUPLE &&
        !poly_multi_buffer_for_tuple_buffer(ctx, (PolyUOp *)identity))
      return NULL;
    return (PolyUOp *)identity;
  }

  PolyUOp *view_base = NULL;
  PolyShape view_shape = {.ndim = -1};
  int64_t view_numel = -1;
  size_t byte_offset = 0;
  if (!poly_uop_contiguous_view_info(ctx, u, &view_base, &view_shape, &view_numel, &byte_offset))
    return NULL;
  PolyBuffer *parent = poly_buffer_get(ctx, view_base);
  size_t itemsize = poly_dtype_itemsize(view_base->dtype);
  if (!parent || itemsize == 0 || view_numel < 0 || (uint64_t)view_numel > SIZE_MAX / itemsize)
    return NULL;
  size_t nbytes = (size_t)view_numel * itemsize;

  return poly_buffer_view_metadata(ctx, u, parent, nbytes, byte_offset) ? u : NULL;
}

static const PolyAllocator *buffer_allocator(const PolyBuffer *b) {
  if (!b) return NULL;
  if (b->allocator) return b->allocator;
  const PolyBackendDesc *be = poly_backend_get(b->device);
  return be ? be->get_allocator() : NULL;
}

int poly_buffer_copy_in_scope(PolyCtx *ctx, PolyBuffer *dst, const PolyBuffer *src) {
  if (poly_buffer_failed(dst) || poly_buffer_failed(src)) return -1;
  if (!dst || !src) return -1;

  const PolyAllocator *dst_alloc = buffer_allocator(dst);
  const PolyAllocator *src_alloc = buffer_allocator(src);
  if (!dst_alloc || !src_alloc) return -1;

  size_t nbytes = poly_buffer_copy_nbytes(dst, src);
  if (nbytes == 0) return 0;

  int rc = -1;
  bool dst_host_addressable = dst_alloc->host_addressable;
  bool src_host_addressable = src_alloc->host_addressable;
  if (dst_alloc == src_alloc && dst_alloc->copy_between) {
    rc = poly_allocator_copy_in_scope(ctx, dst_alloc, dst_alloc->copy_between, dst, src, nbytes);
  } else if (dst_host_addressable && src_alloc->copy_out) {
    rc = poly_allocator_copy_in_scope(ctx, src_alloc, src_alloc->copy_out, dst, src, nbytes);
  } else if (src_host_addressable && dst_alloc->copy_in) {
    rc = poly_allocator_copy_in_scope(ctx, dst_alloc, dst_alloc->copy_in, dst, src, nbytes);
  } else {
    /* Allocator's missing transfer operations fail before staging or writes
     * (tinygrad device.py:_copyin/_copyout raise NotImplementedError). */
    if (!src_alloc->copy_out || !dst_alloc->copy_in) return -1;
    void *tmp = malloc(nbytes);
    if (!tmp) return -1;
    PolyBuffer tmp_view = poly_buffer_make_host_view(tmp, nbytes);
    rc = poly_allocator_copy_in_scope(ctx, src_alloc, src_alloc->copy_out, &tmp_view, src, nbytes);
    if (rc == 0)
      rc = poly_allocator_copy_in_scope(ctx, dst_alloc, dst_alloc->copy_in, dst, &tmp_view, nbytes);
    free(tmp);
  }

  if (rc == 0) dst->valid = true;
  return rc;
}

static size_t poly_buffer_nbytes_for_uop(PolyUOp *buf) {
  if (!buf) return 0;
  int64_t numel = 0;
  if (buf->arg.kind == POLY_ARG_INT)
    numel = buf->arg.i;
  else if (poly_uop_is_buffer(buf) && buf->arg.kind == POLY_ARG_PARAM &&
           buf->n_src == 1 && buf->src[0] && buf->src[0]->op == POLY_OP_CONST &&
           buf->src[0]->arg.kind == POLY_ARG_INT)
    numel = buf->src[0]->arg.i;
  size_t itemsize = poly_dtype_itemsize(buf->dtype);
  size_t nbytes = (numel > 0) ? (size_t)numel * itemsize : 0;
  return nbytes ? nbytes : sizeof(float);
}

static int poly_buffer_alloc_residency(
    PolyCtx *ctx,
    PolyUOp *buf,
    PolyDevice device,
    size_t nbytes,
    bool valid,
    PolyBuffer *src,
    PolyBuffer **out
) {
  if (!ctx || !buf || !out || device == POLY_DEVICE_AUTO) return -1;
  const PolyBackendDesc *be = poly_backend_get(device);
  if (!be) {
    fprintf(stderr, "poly_buffer_allocate: no backend for device %d\n", device);
    return -1;
  }
  if (poly_backend_ensure_open_in_scope(ctx, device) != 0) {
    fprintf(stderr, "poly_buffer_allocate: backend '%s' failed to open\n", be->name);
    return -1;
  }
  const PolyAllocator *alloc = be->get_allocator();
  if (!alloc) return -1;
  if (poly_ctx_collect_before_allocation(ctx, buf) != 0) return -1;
  PolyUOp *identity;
  if (!buffer_try_device(ctx, buf, device, &identity)) return -1;
  void *ptr = buffer_allocate_storage(ctx, alloc, identity, nbytes);
  if (!ptr) {
    fprintf(stderr, "poly_buffer_allocate: alloc(%zu) failed\n", nbytes);
    return -1;
  }

  PolyBuffer *h = poly_buffer_handle_new(0);
  if (!h) {
    PolyBuffer tmp = {
        .ptr = ptr, .nbytes = nbytes, .device = device, .owned = true, .allocator = alloc};
    alloc->free(&tmp, alloc->dev_ctx);
    return -1;
  }
  *h = (PolyBuffer){
      .ptr = ptr,
      .nbytes = nbytes,
      .device = device,
      .owned = true,
      .allocator = alloc,
      .src = src,
      /* DiskAllocator._alloc maps authoritative file bytes, not anonymous
       * uninitialized storage. This path must agree with handle allocation. */
      .valid = valid || device == POLY_DEVICE_DISK,
      .frontend_release = NULL,
      .memory_accounted = true,
      .memory_device = device,
      .device_uop = identity,
      .memory_device_uop = identity,
  };
  poly_ctx_record_memory_alloc_exact(ctx, h->memory_device_uop, device, nbytes);
  *out = h;
  return 0;
}

static int poly_buffer_alloc_host_root(
    PolyCtx *ctx,
    PolyUOp *owner,
    size_t nbytes,
    bool valid,
    PolyBuffer **out
) {
  if (!ctx || !owner || !out) return -1;
  PolyDevice device = host_memory_device();
  const PolyBackendDesc *be = poly_backend_get(device);
  const PolyAllocator *alloc = be ? be->get_allocator() : NULL;
  if (!alloc || !alloc->host_addressable || !alloc->alloc) return -1;
  if (poly_ctx_collect_before_allocation(ctx, owner) != 0) return -1;
  void *ptr = poly_allocator_alloc_in_scope(ctx, alloc, nbytes, alloc->dev_ctx);
  if (!ptr) return -1;
  PolyBuffer *h = poly_buffer_handle_new(0);
  if (!h) {
    PolyBuffer tmp = {
        .ptr = ptr, .nbytes = nbytes, .device = device, .owned = true, .allocator = alloc};
    alloc->free(&tmp, alloc->dev_ctx);
    return -1;
  }
  *h = (PolyBuffer){
      .ptr = ptr,
      .nbytes = nbytes,
      .device = device,
      .owned = true,
      .allocator = alloc,
      .src = NULL,
      .valid = valid,
      .frontend_release = NULL,
      .memory_accounted = true,
      .memory_device = device,
      .device_uop = poly_device_uop(ctx, device),
      .memory_device_uop = poly_device_uop(ctx, device),
  };
  poly_ctx_record_memory_alloc_exact(ctx, h->memory_device_uop, device, nbytes);
  *out = h;
  return 0;
}

static bool poly_buffer_is_host_root(const PolyBuffer *b) {
  return b && !b->src && (b->ptr || (b->nbytes == 0 && b->valid)) &&
         poly_device_is_host_addressable(b->device);
}

static PolyBuffer *poly_buffer_retained_root(PolyBuffer *b) {
  if (!b) return NULL;
  PolyBuffer *root = b;
  while (root->src)
    root = root->src;
  /* Unallocated Buffer metadata is not a byte source. Tinygrad 2026-08-22
   * a9069c17 device.py:137-143 retains only an allocated Buffer here. */
  return (root->ptr || (root->nbytes == 0 && root->valid)) &&
                 poly_device_is_host_addressable(root->device)
             ? root
             : NULL;
}

static void poly_buffer_free_except_root(PolyCtx *ctx, PolyBuffer *b, PolyBuffer *root) {
  while (b && b != root) {
    PolyBuffer *next = b->src;
    b->src = NULL;
    poly_buffer_free_chain(ctx, b);
    b = next;
  }
}

int poly_buffer_ensure_host_current(PolyCtx *ctx, PolyUOp *buf, PolyBuffer **host_out) {
  if (host_out) *host_out = NULL;
  if (!ctx || !buf) return -1;
  PolyBuffer *cur = poly_uop_buffer_handle(ctx, buf);
  if (!cur || poly_buffer_failed(cur)) return -1;
  /* Tinygrad Buffer.view derives its device handle from base+offset before
   * readback (device.py:120-155,193-205). */
  if (cur->base && poly_buffer_refresh_view(ctx, cur) != 0) return -1;
  if (cur->device == POLY_DEVICE_DISK && !cur->ptr &&
      poly_buffer_handle_ensure_allocated(ctx, cur) != 0)
    return -1;

  if (poly_buffer_is_host_root(cur)) {
    if (host_out) *host_out = cur;
    return cur->valid ? 0 : -1;
  }

  PolyBuffer *root = cur->src;
  if (root && poly_device_is_host_addressable(root->device)) {
    if (!root->valid) {
      size_t copied = poly_buffer_copy_nbytes(root, cur);
      if (!cur->valid || poly_buffer_copy_in_scope(ctx, root, cur) != 0) return -1;
      poly_ctx_record_buffer_copy(ctx, copied);
    }
    if (host_out) *host_out = root;
    return 0;
  }

  size_t nbytes = cur->nbytes ? cur->nbytes : poly_buffer_nbytes_for_uop(buf);
  if (poly_buffer_alloc_host_root(ctx, buf, nbytes, false, &root) != 0) return -1;
  if (cur->valid) {
    size_t copied = poly_buffer_copy_nbytes(root, cur);
    if (poly_buffer_copy_in_scope(ctx, root, cur) != 0) {
      poly_buffer_free_chain(ctx, root);
      return -1;
    }
    poly_ctx_record_buffer_copy(ctx, copied);
  }
  cur->src = root;
  poly_ctx_buffer_handle_changed(ctx, cur);
  if (host_out) *host_out = root;
  return root->valid ? 0 : -1;
}

int poly_buffer_alloc_owned_host(
    PolyCtx *ctx,
    PolyUOp *buf,
    size_t nbytes,
    bool zero,
    PolyBuffer **host_out
) {
  if (host_out) *host_out = NULL;
  if (!ctx || !buf || nbytes == 0) return -1;

  PolyBuffer *existing = poly_buffer_get(ctx, buf);
  if (existing) {
    PolyBuffer *host = NULL;
    if (poly_buffer_ensure_host_current(ctx, buf, &host) != 0 || !host || host->nbytes < nbytes)
      return -1;
    if (host_out) *host_out = host;
    return 0;
  }

  PolyBuffer *host = NULL;
  if (poly_buffer_alloc_host_root(ctx, buf, nbytes, true, &host) != 0) return -1;
  if (zero && host->ptr) memset(host->ptr, 0, nbytes);
  poly_buffer_publish_metadata(ctx, buf, host);
  if (host_out) *host_out = host;
  return 0;
}

static int poly_buffer_ensure_host_root_for_write(
    PolyCtx *ctx,
    PolyUOp *buf,
    PolyBuffer **host_out
) {
  if (host_out) *host_out = NULL;
  if (!ctx || !buf) return -1;
  PolyBuffer *cur = poly_buffer_get(ctx, buf);
  if (!cur) {
    size_t nbytes = poly_buffer_nbytes_for_uop(buf);
    PolyBuffer *root = NULL;
    /* Tinygrad@2026-08-22/a9069c177a9d Buffer.copyin allocates on the
     * BUFFER's declared device (device.py:143-160). Keep HOST/PYTHON writes
     * on HOST instead of silently creating a CPU residency. */
    PolyDevice declared = poly_uop_device(buf);
    int alloc_rc = declared == POLY_DEVICE_HOST
                       ? poly_buffer_alloc_residency(ctx, buf, declared, nbytes, false, NULL, &root)
                       : poly_buffer_alloc_host_root(ctx, buf, nbytes, false, &root);
    if (alloc_rc != 0) return -1;
    poly_buffer_publish_metadata(ctx, buf, root);
    if (host_out) *host_out = root;
    return 0;
  }
  if (poly_buffer_is_host_root(cur)) {
    if (host_out) *host_out = cur;
    return 0;
  }
  if (cur->src && poly_device_is_host_addressable(cur->src->device)) {
    if (host_out) *host_out = cur->src;
    return 0;
  }
  PolyBuffer *root = NULL;
  size_t nbytes = cur->nbytes ? cur->nbytes : poly_buffer_nbytes_for_uop(buf);
  if (poly_buffer_alloc_host_root(ctx, buf, nbytes, false, &root) != 0) return -1;
  cur->src = root;
  poly_ctx_buffer_handle_changed(ctx, cur);
  if (host_out) *host_out = root;
  return 0;
}

int poly_buffer_mark_host_written(PolyCtx *ctx, PolyUOp *buf) {
  PolyBuffer *root = NULL;
  if (poly_buffer_ensure_host_root_for_write(ctx, buf, &root) != 0 || !root) return -1;
  root->valid = true;
  PolyBuffer *cur = poly_buffer_get(ctx, buf);
  if (cur && cur != root && cur->src == root) cur->valid = false;
  return 0;
}

int poly_buffer_write_in_scope(PolyCtx *ctx, PolyUOp *buf, const void *src, size_t nbytes) {
  if (!ctx || !buf || !src) return -1;
  PolyBuffer *cur = poly_buffer_get(ctx, buf);
  if (cur && cur->ptr && cur->allocator && !poly_device_is_host_addressable(cur->device)) {
    if (poly_buffer_copyin(ctx, buf, src, nbytes) != 0) return -1;
    ctx->buffer_write_count++;
    ctx->buffer_write_bytes += nbytes;
    return 0;
  }
  PolyBuffer *root = NULL;
  if (poly_buffer_ensure_host_root_for_write(ctx, buf, &root) != 0 || !root || !root->ptr)
    return -1;
  if (nbytes == 0 || root->nbytes < nbytes) return -1;
  poly_error_outcome(ctx, 2);
  memcpy(root->ptr, src, nbytes);
  root->valid = true;
  ctx->buffer_write_count++;
  ctx->buffer_write_bytes += nbytes;
  cur = poly_buffer_get(ctx, buf);
  if (cur && cur != root && cur->src == root) cur->valid = false;
  return 0;
}

int poly_buffer_ensure_device_allocated(PolyCtx *ctx, PolyUOp *buf, PolyDevice device) {
  if (!ctx || !buf) return -1;
  if (device == POLY_DEVICE_AUTO) device = poly_device_default();
  PolyBuffer *existing = poly_buffer_get(ctx, buf);
  if (poly_buffer_failed(existing)) return -1;
  if (existing && existing->base) return poly_buffer_refresh_view(ctx, existing);
  if (existing && poly_devices_share_storage(existing->device, device) && existing->ptr) {
    PolyUOp *identity;
    if (!buffer_try_device(ctx, buf, device, &identity)) return -1;
    existing->device = device;
    existing->device_uop = identity;
    return 0;
  }

  size_t nbytes = existing && existing->nbytes ? existing->nbytes : poly_buffer_nbytes_for_uop(buf);
  PolyBuffer *src = poly_buffer_retained_root(existing);
  PolyBuffer *dst = NULL;
  if (poly_buffer_alloc_residency(ctx, buf, device, nbytes, false, src, &dst) != 0) return -1;
  poly_buffer_free_except_root(ctx, existing, src);
  poly_buffer_publish_metadata(ctx, buf, dst);
  return 0;
}

static const PolyBuffer *poly_buffer_valid_source(PolyBuffer *cur) {
  if (!cur || poly_buffer_failed(cur)) return NULL;
  /* Browser HOST residencies can be frontend keys with ptr=NULL.  If a concrete
   * valid mirror is attached, generic migration must copy from that mirror. */
  if (cur->device == POLY_DEVICE_HOST && !cur->ptr && cur->src && cur->src->valid) return cur->src;
  if (cur->valid) return cur;
  if (cur->src && cur->src->valid) return cur->src;
  return NULL;
}

PolyUOp *poly_buffer_snapshot(PolyCtx *ctx, PolyUOp *buffer) {
  if (!ctx || !buffer || buffer->op != POLY_OP_BUFFER || !buffer->n_src ||
      buffer->src[0]->arg.kind != POLY_ARG_INT)
    return NULL;
  const PolyBuffer *source = poly_buffer_valid_source(poly_buffer_get(ctx, buffer));
  PolyUOp *device;
  if (!source || !poly_uop_try_device(ctx, buffer, &device) || !device) return NULL;
  PolyUOp *copy = poly_uop_new_buffer(
      ctx, device, buffer->src[0]->arg.i, buffer->dtype, poly_ctx_next_unique_id(ctx)
  );
  if (!copy || poly_buffer_ensure_device_allocated(ctx, copy, source->device)) return NULL;
  PolyBuffer *out = poly_buffer_get(ctx, copy);
  if (!out || out->nbytes != source->nbytes || poly_buffer_copy_in_scope(ctx, out, source)) {
    poly_buffer_remove(ctx, copy);
    return NULL;
  }
  return copy;
}

int poly_buffer_ensure_device_current(PolyCtx *ctx, PolyUOp *buf, PolyDevice device) {
  if (!ctx || !buf) return -1;
  if (device == POLY_DEVICE_AUTO) device = poly_device_default();

  PolyBuffer *cur = poly_buffer_get(ctx, buf);
  if (poly_buffer_failed(cur)) return -1;
  /* A callify-published DISK BUFFER may not have mapped the file yet. Its
   * producer wrote through another mapping; resolve storage before testing
   * the host/device validity bookkeeping. */
  if (cur && cur->device == POLY_DEVICE_DISK && !cur->ptr &&
      poly_buffer_handle_ensure_allocated(ctx, cur) != 0)
    return -1;
  if (cur && cur->base) {
    if (poly_buffer_refresh_view(ctx, cur) != 0) return -1;
    return cur->valid ? 0 : -1;
  }
  if (!cur) {
    size_t nbytes = poly_buffer_nbytes_for_uop(buf);
    PolyBuffer *dst = NULL;
    if (poly_buffer_alloc_residency(ctx, buf, device, nbytes, true, NULL, &dst) != 0) return -1;
    poly_buffer_publish_metadata(ctx, buf, dst);
    return 0;
  }
  if (cur && poly_devices_share_storage(cur->device, device)) {
    PolyUOp *identity;
    if (!buffer_try_device(ctx, buf, device, &identity)) return -1;
    cur->device = device;
    cur->device_uop = identity;
    if (cur->valid) return 0;
    if (!cur->src || !cur->src->valid) return -1;
    size_t copied = poly_buffer_copy_nbytes(cur, cur->src);
    int rc = poly_buffer_copy_in_scope(ctx, cur, cur->src);
    if (rc == 0) poly_ctx_record_buffer_copy(ctx, copied);
    return rc;
  }

  const PolyBuffer *source = poly_buffer_valid_source(cur);
  if (!source) return -1;

  size_t nbytes = cur && cur->nbytes ? cur->nbytes : poly_buffer_nbytes_for_uop(buf);
  PolyBuffer *src_root = poly_buffer_retained_root(cur);
  PolyBuffer *dst = NULL;
  if (poly_buffer_alloc_residency(ctx, buf, device, nbytes, false, src_root, &dst) != 0) return -1;
  size_t copied = poly_buffer_copy_nbytes(dst, source);
  if (poly_buffer_copy_in_scope(ctx, dst, source) != 0) {
    poly_buffer_free_chain(ctx, dst);
    return -1;
  }
  poly_ctx_record_buffer_copy(ctx, copied);
  poly_buffer_free_except_root(ctx, cur, src_root);
  poly_buffer_publish_metadata(ctx, buf, dst);
  return 0;
}

int poly_buffer_mark_residency_written(PolyCtx *ctx, PolyUOp *buf, PolyDevice device) {
  if (!ctx || !buf) return -1;
  PolyBuffer *cur = poly_buffer_get(ctx, buf);
  if (!cur || poly_buffer_failed(cur)) return -1;
  if (!poly_devices_share_storage(cur->device, device) &&
      !(poly_device_is_host_addressable(cur->device) && poly_device_is_host_addressable(device)))
    return -1;
  cur->valid = true;
  if (cur->src) cur->src->valid = false;
  return 0;
}

int poly_buffer_allocate(PolyCtx *ctx, PolyUOp *buf, PolyDevice device) {
  PolyBuffer *cur = poly_buffer_get(ctx, buf);
  if (cur && (cur->valid || (cur->src && cur->src->valid)))
    return poly_buffer_ensure_device_current(ctx, buf, device);
  return poly_buffer_ensure_device_allocated(ctx, buf, device);
}

int poly_buffer_ensure_allocated_in_scope(PolyCtx *ctx, PolyUOp *buf, PolyDevice device) {
  if (!ctx || !buf) return -1;
  PolyBuffer *b = poly_buffer_get(ctx, buf);
  if (poly_buffer_failed(b)) return -1;
  if (b && b->base) {
    if (poly_buffer_handle_ensure_allocated(ctx, b->base) != 0) return -1;
    if (!b->base->src) b->base->valid = true;
    return poly_buffer_refresh_view(ctx, b);
  }
  if (b && (b->valid || (b->src && b->src->valid)))
    return poly_buffer_ensure_device_current(ctx, buf, device);
  if (!b || !poly_devices_share_storage(b->device, device) || !b->ptr) {
    if (poly_buffer_ensure_device_allocated(ctx, buf, device) != 0) return -1;
    b = poly_buffer_get(ctx, buf);
  }
  /* Tensor._buffer -> Buffer.ensure_allocated permits reading Tensor.empty.
   * With no initialized source, the allocated bytes are the (unspecified)
   * value. Output-only allocation remains separate and does not publish it. */
  if (b && !b->src) b->valid = true;
  return b && b->valid ? 0 : -1;
}

int poly_buffer_copyin(PolyCtx *ctx, PolyUOp *buf, const void *src, size_t nbytes) {
  if (!ctx || !buf || !src) return -1;
  PolyBuffer *b = poly_buffer_get(ctx, buf);
  if (poly_buffer_failed(b)) return -1;
  if (!b || !b->ptr || !b->allocator || !b->allocator->copy_in || nbytes == 0 || b->nbytes < nbytes)
    return -1;
  PolyBuffer src_view = poly_buffer_make_host_view((void *)src, nbytes);
  /* A driver may fail after touching the destination. This diagnostic fact is
   * separate from LINEAR's execution/poisoning epoch and must survive fallback. */
  poly_error_outcome(ctx, 2);
  int rc =
      poly_allocator_copy_in_scope(ctx, b->allocator, b->allocator->copy_in, b, &src_view, nbytes);
  if (rc == 0) {
    b->valid = true;
    if (b->src) b->src->valid = false;
  }
  return rc;
}

int poly_buffer_copyout(PolyCtx *ctx, PolyUOp *buf, void *dst, size_t nbytes) {
  if (!ctx || !buf || !dst) return -1;
  PolyBuffer *b = poly_buffer_get(ctx, buf);
  if (poly_buffer_failed(b)) return -1;
  if (!b || !b->ptr || !b->allocator || !b->allocator->copy_out || nbytes == 0 ||
      b->nbytes < nbytes)
    return -1;
  PolyBuffer dst_view = poly_buffer_make_host_view(dst, nbytes);
  int rc =
      poly_allocator_copy_in_scope(ctx, b->allocator, b->allocator->copy_out, &dst_view, b, nbytes);
  if (rc == 0 && b->src && dst == b->src->ptr) b->src->valid = true;
  return rc;
}

static const PolyBuffer *buffer_read_source(PolyCtx *ctx, PolyUOp *buf, size_t nbytes) {
  PolyBuffer *cur = poly_uop_buffer_handle(ctx, buf);
  if (!cur || cur->nbytes < nbytes) return NULL;
  if (cur->base && poly_buffer_refresh_view(ctx, cur) != 0) return NULL;
  if (cur->device == POLY_DEVICE_DISK && !cur->ptr &&
      poly_buffer_handle_ensure_allocated(ctx, cur) != 0)
    return NULL;
  const PolyBuffer *source = poly_buffer_valid_source(cur);
  return source && source->nbytes >= nbytes ? source : NULL;
}

static void buffer_record_read(PolyCtx *ctx, size_t nbytes) {
  ctx->buffer_read_count++;
  ctx->buffer_read_bytes += nbytes;
}

#ifdef __EMSCRIPTEN__
/* Buffer.as_memoryview copies directly from accessible storage. JS takes
 * the owned slice immediately, before any other call into the runtime. */
const void *poly_wasm_buffer_read_ptr(PolyCtx *ctx, PolyUOp *buf, size_t nbytes) {
  if (!ctx || !buf || !nbytes) return NULL;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "poly_buffer_read");
  const PolyBuffer *source = buffer_read_source(ctx, buf, nbytes);
  if (!source || !source->ptr || !poly_device_is_host_addressable(source->device)) {
    poly_error_finish_attempt(ctx, &scope, false);
    return NULL;
  }
  buffer_record_read(ctx, nbytes);
  poly_error_end(ctx, &scope, 0);
  return source->ptr;
}
#endif

static int buffer_read_source_into(
    PolyCtx *ctx,
    const PolyBuffer *source,
    void *dst,
    size_t nbytes
) {
  /* Buffer.as_memoryview copies into caller-owned storage. A read must not
   * publish a persistent CPU mirror; explicit host-pointer access still uses
   * ensure_host_current. Browser HOST keys go through their allocator. */
  if (source->ptr && poly_device_is_host_addressable(source->device)) {
    memmove(dst, source->ptr, nbytes);
  } else {
    PolyBuffer output = poly_buffer_make_host_view(dst, nbytes);
    if (poly_buffer_copy_in_scope(ctx, &output, source) != 0) return -1;
    poly_ctx_record_buffer_copy(ctx, nbytes);
  }
  buffer_record_read(ctx, nbytes);
  return 0;
}

int poly_buffer_read_in_scope(PolyCtx *ctx, PolyUOp *buf, void *dst, size_t nbytes) {
  if (!ctx || !buf || !dst || !nbytes) return -1;
  const PolyBuffer *source = buffer_read_source(ctx, buf, nbytes);
  return source ? buffer_read_source_into(ctx, source, dst, nbytes) : -1;
}

int poly_buffer_read_many_checked(
    PolyCtx *ctx,
    PolyUOp **bufs,
    void **dsts,
    const size_t *sizes,
    int n,
    int *execution_status
) {
  bool end_batch = execution_status != NULL;
  const PolyBuffer *sources_stack[16];
  const PolyBuffer **sources = NULL;
  int rc = -1;
  if (execution_status) *execution_status = 0;
  if (!ctx || n < 0 || (n && (!bufs || !dsts || !sizes))) goto done;
  if ((size_t)n > SIZE_MAX / sizeof(PolyBuffer *)) goto done;
  /* Small read batches need no heap scratch. This frame is Asyncify-admitted,
   * so its source array remains live across the WebGPU readback wait. */
  sources = n <= 16 ? sources_stack : calloc((size_t)n, sizeof(*sources));
  if (!sources) goto done;
  int active = 0;
  for (int i = 0; i < n; i++) {
    sources[i] = NULL;
    if (!sizes[i]) continue;
    active++;
    if (!bufs[i] || !dsts[i]) goto done;
    sources[i] = buffer_read_source(ctx, bufs[i], sizes[i]);
    if (!sources[i]) goto done;
  }
  if (!active) {
    rc = 0;
    goto done;
  }
#ifdef __EMSCRIPTEN__
  bool webgpu = true;
  for (int i = 0; i < n; i++)
    if (sizes[i] && sources[i]->device != POLY_DEVICE_WEBGPU) webgpu = false;
  if (webgpu) {
    PolyDiagnostic diagnostic;
    diagnostic.severity = 0;
    rc = poly_webgpu_read_buffers_checked(sources, dsts, sizes, n, execution_status, &diagnostic);
    if (rc) poly_error_import(ctx, &diagnostic);
    end_batch = false;
    if (!rc)
      for (int i = 0; i < n; i++)
        if (sizes[i]) {
          poly_ctx_record_buffer_copy(ctx, sizes[i]);
          buffer_record_read(ctx, sizes[i]);
        }
    goto done;
  }
#endif
#ifdef __EMSCRIPTEN__
  if (end_batch) {
    *execution_status = poly_webgpu_batch_end_in_scope(ctx, 1);
    end_batch = false;
    if (*execution_status) goto done;
  }
#endif
  rc = 0;
  for (int i = 0; i < n && !rc; i++)
    if (sizes[i]) rc = buffer_read_source_into(ctx, sources[i], dsts[i], sizes[i]);
done:
#ifdef __EMSCRIPTEN__
  if (end_batch) *execution_status = poly_webgpu_batch_end_in_scope(ctx, 1);
#else
  (void)end_batch;
#endif
  if (sources != sources_stack) free(sources);
  return rc;
}

int poly_buffer_read_many(PolyCtx *ctx, PolyUOp **bufs, void **dsts, const size_t *sizes, int n) {
  return poly_buffer_read_many_checked(ctx, bufs, dsts, sizes, n, NULL);
}

/* Public buffer access is also used directly by JS Tensor materialization.
 * Internal Tensor/Model execution uses the explicit in-scope variants above. */
int poly_buffer_read(PolyCtx *ctx, PolyUOp *buf, void *dst, size_t nbytes) {
  if (!ctx) return -1;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, __func__);
  int rc = poly_buffer_read_in_scope(ctx, buf, dst, nbytes);
  if (rc) poly_error_set(ctx, "BUFFER_READ_FAILED", "buffer.read", "buffer read failed");
  poly_error_end(ctx, &scope, rc);
  return rc;
}
int poly_buffer_write(PolyCtx *ctx, PolyUOp *buf, const void *src, size_t nbytes) {
  if (!ctx) return -1;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, __func__);
  int rc = poly_buffer_write_in_scope(ctx, buf, src, nbytes);
  if (rc) {
    poly_error_set(ctx, "BUFFER_WRITE_FAILED", "buffer.write", "buffer write failed");
  }
  poly_error_end(ctx, &scope, rc);
  return rc;
}
int poly_buffer_ensure_allocated(PolyCtx *ctx, PolyUOp *buf, PolyDevice device) {
  if (!ctx) return -1;
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, __func__);
  int rc = poly_buffer_ensure_allocated_in_scope(ctx, buf, device);
  if (rc)
    poly_error_set(ctx, "BUFFER_ALLOCATION_FAILED", "buffer.allocate", "buffer allocation failed");
  poly_error_end(ctx, &scope, rc);
  return rc;
}
