/*
 * runtime_cpu.c — Compile C source, load with dlopen, execute
 *
 * Pipeline: C source → content hash → disk cache check → (compile if miss) → dlopen → call
 *
 * Disk cache: ~/.cache/polygrad/<hash>.so persists compiled kernels across restarts.
 * Source-keyed: identical C source = identical .so, regardless of tensor graph.
 * Control:
 *   POLY_CACHE=0    disable disk cache (always recompile)
 *   POLY_OPT=0      use -O0 (fast compile, ~5x faster than -O2)
 *   POLY_OPT=1      use -O1
 *   POLY_OPT=2      use -O2 (default, matches tinygrad)
 *   POLY_CPU_ORDERED_REDUCTIONS=1 enable Clang in-order FP reduction vectorization
 *   POLY_CPU_ARCH=0 disable host CPU targeting
 *   POLY_CPU_ARCH=x compile with -march=x (default: native)
 */

#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "codegen/codegen.h"
#include "utils.h"
#include "error.h"
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <stdatomic.h>

struct PolyProgram {
  void *handle; /* dlopen handle */
  void (*call_fn)(void **args); /* fn_name_call wrapper */
  void (*call_core_fn)(void **args, int core_id); /* fn_name_call_core wrapper */
  char so_path[512]; /* kept alive until destroy */
  int cached; /* 1 if loaded from disk cache (don't remove on destroy) */
  bool owns_handle; /* cache publication can fail independently of the file */
};

static atomic_uint poly_compile_id = 0;

typedef struct CachedSoHandle {
  char path[512];
  void *handle;
  struct CachedSoHandle *next;
} CachedSoHandle;

static CachedSoHandle *g_cached_so_handles;
static pthread_mutex_t g_cached_so_mutex = PTHREAD_MUTEX_INITIALIZER;

#ifdef POLY_TESTING
static _Thread_local int test_loader_alloc_fail_after = -1;
static _Thread_local int test_loader_cache = -1;
void poly_test_cpu_loader_cache(int enabled) {
  test_loader_cache = enabled;
}
void poly_test_cpu_loader_alloc_fail_after(int count) {
  test_loader_alloc_fail_after = count;
}
#endif

static void *loader_malloc(size_t size) {
#ifdef POLY_TESTING
  if (test_loader_alloc_fail_after == 0) {
    test_loader_alloc_fail_after = -1;
    return NULL;
  }
  if (test_loader_alloc_fail_after > 0) test_loader_alloc_fail_after--;
#endif
  return malloc(size);
}

static void *cached_so_handle_get(const char *so_path) {
  for (CachedSoHandle *e = g_cached_so_handles; e; e = e->next)
    if (strcmp(e->path, so_path) == 0) return e->handle;
  return NULL;
}

static bool cached_so_handle_put(const char *so_path, void *handle) {
  CachedSoHandle *e = loader_malloc(sizeof(*e));
  if (!e) return false;
  strncpy(e->path, so_path, sizeof(e->path) - 1);
  e->path[sizeof(e->path) - 1] = '\0';
  e->handle = handle;
  e->next = g_cached_so_handles;
  g_cached_so_handles = e;
  return true;
}

/* Content hash (FNV-1a 64-bit) */

static uint64_t source_hash(const char *s) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (; *s; s++) {
    h ^= (uint64_t)(unsigned char)*s;
    h *= 0x100000001b3ULL;
  }
  return h;
}

/* Disk cache directory */

static int ensure_cache_dir(char *dir, int cap) {
  const char *xdg = getenv("XDG_CACHE_HOME");
  const char *home = getenv("HOME");
  int n = -1;
  if (xdg && xdg[0])
    n = snprintf(dir, cap, "%s/polygrad", xdg);
  else if (home && home[0])
    n = snprintf(dir, cap, "%s/.cache/polygrad", home);
  else
    return -1;
  if (n < 0 || n >= cap) {
    dir[0] = '\0';
    return -1;
  }

  /* mkdir -p (two levels: ~/.cache, ~/.cache/polygrad) */
  char parent[512];
  int parent_len = snprintf(parent, sizeof(parent), "%s", dir);
  if (parent_len < 0 || parent_len >= (int)sizeof(parent)) return -1;
  char *last_slash = strrchr(parent, '/');
  if (last_slash) {
    *last_slash = '\0';
    mkdir(parent, 0755); /* ignore error if exists */
  }
  if (mkdir(dir, 0755) == -1 && errno != EEXIST) return -1;
  return 0;
}

/* Optimization level */

static const char *opt_flag(void) {
  const char *v = getenv("POLY_OPT");
  if (!v) return "-O2";
  if (v[0] == '0') return "-O0";
  if (v[0] == '1') return "-O1";
  return "-O2";
}

/* CPU target flag.
 * tinygrad's CPU compiler always passes the selected host arch to clang.
 * Polygrad's native JIT also needs that: without F16C/AVX feature selection,
 * clang may lower __fp16 casts into unresolved compiler-rt libcalls. */
static const char *cpu_arch_flag(char *buf, size_t cap) {
  const char *v = getenv("POLY_CPU_ARCH");
  if (!v || !v[0]) v = "native";
  if (strcmp(v, "0") == 0 || strcmp(v, "none") == 0 || strcmp(v, "baseline") == 0) return NULL;
  if (v[0] == '-') return v;
  snprintf(buf, cap, "-march=%s", v);
  return buf;
}

static bool jit_asan_enabled(void) {
#if defined(__SANITIZE_ADDRESS__)
  return true;
#else
  return false;
#endif
}

static const char *compile_tmp_dir(void) {
  const char *dir = getenv("POLY_TMPDIR");
  if (dir && dir[0]) return dir;
  dir = getenv("TMPDIR");
  if (dir && dir[0]) return dir;
  return "/tmp";
}

static int compile_tmp_path(char *out, size_t cap, const char *suffix, unsigned int id) {
  const char *dir = compile_tmp_dir();
  int n = snprintf(out, cap, "%s/polygrad_%d_%u.%s", dir, (int)getpid(), id, suffix);
  if (n < 0 || n >= (int)cap) {
    if (cap) out[0] = '\0';
    return -1;
  }
  return 0;
}

/* Runtime helpers own caller-provided records; they do not infer a current
 * context. Optional cache/fallback attempts are discarded by their caller. */
static void cpu_failure(
    PolyDiagnostic *d,
    const char *code,
    const char *phase,
    const char *domain,
    int native_code,
    bool has_native,
    const char *format,
    ...
) {
  if (!d) return;
  poly_diagnostic_init(d, "poly_compile_c");
  d->severity = 2;
  d->outcome = 1;
  d->native_code = native_code;
  if (has_native) d->flags |= 2;
  poly_diagnostic_text(d, d->code, sizeof(d->code), code);
  poly_diagnostic_text(d, d->phase, sizeof(d->phase), phase);
  poly_diagnostic_text(d, d->device, sizeof(d->device), poly_device_name(POLY_DEVICE_CPU));
  poly_diagnostic_text(d, d->native_domain, sizeof(d->native_domain), domain);
  va_list ap;
  va_start(ap, format);
  int n = vsnprintf(d->message, sizeof(d->message), format, ap);
  va_end(ap);
  if (n < 0 || (size_t)n >= sizeof(d->message)) d->truncated = 1;
}

/* Load a .so and resolve the _call wrapper */

static PolyProgram *load_so_unlocked(
    const char *so_path,
    const char *fn_name,
    int cached,
    bool *resource_failure,
    PolyDiagnostic *diagnostic
) {
  if (resource_failure) *resource_failure = false;
  void *handle = cached ? cached_so_handle_get(so_path) : NULL;
  bool borrowed = handle != NULL;
  if (!handle) {
    /* Resolve JIT module relocations during dlopen. Lazy binding can defer a
     * bad cached shared-object dependency until the first kernel call, which
     * turns a corrupt/stale cache entry into a crash instead of a load failure
     * that the cache path can delete and rebuild.
     *
     * tinygrad's ClangJIT path uses a freestanding object plus jit_loader, so a
     * cached CPU program is executable bytes kept resident by the runtime. The
     * Polygrad C backend still uses dlopen for ABI simplicity; keeping disk
     * cache hits resident gives it the same lifetime shape and avoids repeated
     * dlopen/dlclose cycles for one cached kernel. */
    /* Published handles stay open. Do not use RTLD_NODELETE: a rejected image
     * must unload so replacing a corrupt cache file actually repairs the entry. */
    handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const char *cause = dlerror();
      cpu_failure(
          diagnostic, "PROGRAM_LOAD_FAILED", "load.cpu", "dlerror", 0, false, "cannot load %s",
          so_path
      );
      if (diagnostic)
        poly_diagnostic_text(diagnostic, diagnostic->details, sizeof(diagnostic->details), cause);
      if (!cached)
        fprintf(stderr, "polygrad: dlopen: %s\n", cause ? cause : "unknown loader error");
      return NULL;
    }
  }

  char call_name[256];
  snprintf(call_name, sizeof(call_name), "%s_call", fn_name);
  dlerror(); /* Clear a prior optional lookup before capturing this required symbol. */
  void *sym = dlsym(handle, call_name);
  void (*call_fn)(void **);
  memcpy(&call_fn, &sym, sizeof(sym));
  if (!call_fn) {
    const char *cause = dlerror();
    cpu_failure(
        diagnostic, "PROGRAM_SYMBOL_MISSING", "load.cpu.symbol", "dlerror", 0, false,
        "cannot resolve required symbol %s", call_name
    );
    if (diagnostic)
      poly_diagnostic_text(diagnostic, diagnostic->details, sizeof(diagnostic->details), cause);
    if (!cached)
      fprintf(stderr, "polygrad: dlsym(%s): %s\n", call_name, cause ? cause : "null symbol");
    if (!borrowed) dlclose(handle);
    return NULL;
  }

  char call_core_name[256];
  snprintf(call_core_name, sizeof(call_core_name), "%s_call_core", fn_name);
  void *core_sym = dlsym(handle, call_core_name);
  void (*call_core_fn)(void **, int) = NULL;
  memcpy(&call_core_fn, &core_sym, sizeof(core_sym));

  PolyProgram *prog = loader_malloc(sizeof(PolyProgram));
  if (!prog) {
    if (resource_failure) *resource_failure = true;
    cpu_failure(
        diagnostic, "OUT_OF_MEMORY", "load.cpu", NULL, 0, false, "CPU program allocation failed"
    );
    if (!borrowed) dlclose(handle);
    return NULL;
  }
  /* Publish only a validated module and keep ownership if caching runs out of
   * memory. A failed lookup/allocation must never close a borrowed cache handle. */
  bool published = !borrowed && cached && cached_so_handle_put(so_path, handle);
  prog->handle = handle;
  prog->owns_handle = !borrowed && !published;
  prog->call_fn = call_fn;
  prog->call_core_fn = call_core_fn;
  strncpy(prog->so_path, so_path, sizeof(prog->so_path) - 1);
  prog->so_path[sizeof(prog->so_path) - 1] = '\0';
  prog->cached = cached;
  return prog;
}

static PolyProgram *load_so(
    const char *so_path,
    const char *fn_name,
    int cached,
    bool *resource_failure,
    PolyDiagnostic *diagnostic
) {
  /* The process-wide dlopen cache is shared across contexts. Serialize lookup
   * and publication, not compilation or kernel execution. */
  if (cached) pthread_mutex_lock(&g_cached_so_mutex);
  PolyProgram *program = load_so_unlocked(so_path, fn_name, cached, resource_failure, diagnostic);
  if (cached) pthread_mutex_unlock(&g_cached_so_mutex);
  return program;
}

#ifdef POLY_TESTING
PolyProgram *poly_test_cpu_load_so(const char *path, const char *name, int cached) {
  return load_so(path, name, cached, NULL, NULL);
}

int poly_test_cpu_cached_handle_count(void) {
  int count = 0;
  pthread_mutex_lock(&g_cached_so_mutex);
  for (CachedSoHandle *e = g_cached_so_handles; e; e = e->next)
    count++;
  pthread_mutex_unlock(&g_cached_so_mutex);
  return count;
}
#endif

/* Compile C source to .so */

/* CLOEXEC prevents concurrent contexts from retaining each other's pipe
 * writers. Keep pipe descriptors above stderr even with closed standard FDs. */
static int compiler_pipe(int fds[2]) {
  if (pipe2(fds, O_CLOEXEC) != 0) return -1;
  for (int i = 0; i < 2; i++) {
    if (fds[i] >= 3) continue;
    int fd = fcntl(fds[i], F_DUPFD_CLOEXEC, 3);
    if (fd < 0) {
      int saved = errno;
      close(fds[0]);
      close(fds[1]);
      errno = saved;
      return -1;
    }
    close(fds[i]);
    fds[i] = fd;
  }
  if (fcntl(fds[0], F_SETFL, O_NONBLOCK) != 0) {
    int saved = errno;
    close(fds[0]);
    close(fds[1]);
    errno = saved;
    return -1;
  }
  return 0;
}

typedef struct {
  int error, fallback, setup;
} CompilerLaunchFailure;

/* Called only in the fork child. Report errno separately from exit 127, which
 * a successfully launched compiler can also legitimately return. */
static void compiler_child_failure(int fd, int error, bool fallback, bool setup) {
  CompilerLaunchFailure failure = {error, fallback, setup};
  ssize_t n;
  do {
    n = write(fd, &failure, sizeof(failure));
  } while (n < 0 && errno == EINTR);
  _exit(127);
}

static int compile_to_so_with_flag(
    const char *source,
    const char *c_path,
    const char *so_path,
    const char *cpu_flag,
    PolyDiagnostic *diagnostic
) {
  if (poly_compile_timed_out()) {
    cpu_failure(
        diagnostic, "COMPILER_TIMEOUT", "compile.cpu", NULL, 0, false,
        "CPU compilation deadline expired before launch"
    );
    return -1;
  }
  bool timed = poly_compile_deadline_ms > 0;
  bool ordered = poly_getenv_flag("POLY_CPU_ORDERED_REDUCTIONS");
  FILE *f = fopen(c_path, "w");
  int io_error = 0;
  if (!f)
    io_error = errno;
  else {
    if (fputs(source, f) == EOF) io_error = errno;
    if (fclose(f) != 0 && !io_error) io_error = errno;
  }
  if (io_error) {
    cpu_failure(
        diagnostic, "COMPILER_IO", "compile.cpu.source", "errno", io_error, true,
        "cannot write compiler input %s", c_path
    );
    fprintf(stderr, "polygrad: cannot write %s\n", c_path);
    remove(c_path);
    return -1;
  }
  int output[2], launch[2];
  if (compiler_pipe(output) != 0) {
    int saved = errno;
    cpu_failure(
        diagnostic, "COMPILER_LAUNCH_FAILED", "compile.cpu.launch", "errno", saved, true,
        "cannot create compiler output pipe"
    );
    remove(c_path);
    return -1;
  }
  if (compiler_pipe(launch) != 0) {
    int saved = errno;
    close(output[0]);
    close(output[1]);
    remove(c_path);
    cpu_failure(
        diagnostic, "COMPILER_LAUNCH_FAILED", "compile.cpu.launch", "errno", saved, true,
        "cannot create compiler launch-status pipe"
    );
    return -1;
  }
  /* Resolve policy in the parent; the fork child only redirects and execs. */
  const char *cc_env = getenv("CC");
  const char *cc = cc_env ? cc_env : "clang";
  bool fallback = !cc_env && !ordered;
  char *args[16];
  int n = 0;
  args[n++] = (char *)cc;
  args[n++] = (char *)opt_flag();
  if (cpu_flag) args[n++] = (char *)cpu_flag;
  args[n++] = "-shared";
  args[n++] = "-fPIC";
  args[n++] = "-fno-math-errno";
  if (ordered) {
    args[n++] = "-mllvm";
    args[n++] = "-force-ordered-reductions";
  }
  args[n++] = "-o";
  args[n++] = (char *)so_path;
  args[n++] = "-x";
  args[n++] = "c";
  args[n++] = "-";
  args[n++] = "-lm";
  args[n] = NULL;
  pid_t pid = fork();
  if (pid == -1) {
    int saved = errno;
    close(output[0]);
    close(output[1]);
    close(launch[0]);
    close(launch[1]);
    remove(c_path);
    cpu_failure(
        diagnostic, "COMPILER_LAUNCH_FAILED", "compile.cpu.launch", "errno", saved, true,
        "cannot fork compiler %s", cc
    );
    return -1;
  }
  if (pid == 0) {
    close(output[0]);
    close(launch[0]);
    if (timed && setpgid(0, 0) != 0) compiler_child_failure(launch[1], errno, false, true);
    int input = open(c_path, O_RDONLY);
    if (input < 0) compiler_child_failure(launch[1], errno, false, true);
    if (dup2(input, STDIN_FILENO) < 0) compiler_child_failure(launch[1], errno, false, true);
    if (input != STDIN_FILENO) close(input);
    if (dup2(output[1], STDERR_FILENO) < 0) compiler_child_failure(launch[1], errno, false, true);
    close(output[1]);
    execvp(cc, args);
    if (fallback) {
      args[0] = "gcc";
      execvp("gcc", args);
    }
    compiler_child_failure(launch[1], errno, fallback, false);
  }
  close(output[1]);
  close(launch[1]);
  if (timed) (void)setpgid(pid, pid);
  int status = 0, wait_error = 0;
  bool done = false, eof = false, timed_out = false, truncated = false;
  char excerpt[sizeof(((PolyDiagnostic *)0)->details)] = {0};
  size_t used = 0;
  for (;;) {
    /* Drain while the compiler runs, retaining a bounded prefix. Do not wait
     * for EOF from descendants after the owned child has exited. Bounded reads
     * per iteration ensure verbose tools cannot starve the deadline check. */
    for (int reads = 0; reads < 16; reads++) {
      char buf[4096];
      ssize_t got = read(output[0], buf, sizeof(buf));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) {
        if (!got) eof = true;
        break;
      }
      (void)fwrite(buf, 1, (size_t)got, stderr);
      size_t copy = (size_t)got;
      if (copy > sizeof(excerpt) - 1 - used) {
        copy = sizeof(excerpt) - 1 - used;
        truncated = true;
      }
      memcpy(excerpt + used, buf, copy);
      used += copy;
    }
    if (done) break;
    /* With EOF, an untimed compiler needs only the original blocking wait.
     * Otherwise bound the wakeup so an inherited descendant pipe cannot keep
     * us waiting after the owned child exits. Quiet tools need no 1ms polling. */
    pid_t waited = waitpid(pid, &status, eof && !timed ? 0 : WNOHANG);
    if (waited == pid) {
      done = true;
      continue;
    }
    if (waited < 0 && errno != EINTR) {
      wait_error = errno;
      break;
    }
    if (poly_compile_timed_out()) {
      (void)kill(-pid, SIGKILL);
      (void)kill(pid, SIGKILL);
      while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
      }
      timed_out = true;
      done = true;
      continue;
    }
    struct pollfd ready = {.fd = eof ? -1 : output[0], .events = POLLIN};
    int pause_ms = eof ? 1 : 25;
    if (timed) {
      double remaining = poly_compile_deadline_ms - poly_now_ms();
      if (remaining < pause_ms) pause_ms = remaining > 0 ? (int)remaining + 1 : 0;
    }
    (void)poll(&ready, 1, pause_ms);
  }
  CompilerLaunchFailure failure = {0};
  ssize_t got;
  do {
    got = read(launch[0], &failure, sizeof(failure));
  } while (got < 0 && errno == EINTR);
  close(output[0]);
  close(launch[0]);
  remove(c_path);
  int ret = !wait_error && !timed_out && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  if (timed_out)
    cpu_failure(
        diagnostic, "COMPILER_TIMEOUT", "compile.cpu", NULL, 0, false,
        "CPU compilation deadline expired for %s", cc
    );
  else if (wait_error)
    cpu_failure(
        diagnostic, "COMPILER_WAIT_FAILED", "compile.cpu.wait", "errno", wait_error, true,
        "cannot wait for compiler %s", cc
    );
  else if (got == sizeof(failure))
    cpu_failure(
        diagnostic, "COMPILER_LAUNCH_FAILED", "compile.cpu.launch", "errno", failure.error, true,
        "cannot %s compiler %s", failure.setup ? "prepare" : "execute",
        failure.fallback ? "gcc (fallback from clang)" : cc
    );
  else if (WIFSIGNALED(status))
    cpu_failure(
        diagnostic, "COMPILER_TERMINATED", "compile.cpu", "compiler.signal", WTERMSIG(status), true,
        "compiler %s terminated by signal %d", cc, WTERMSIG(status)
    );
  else if (ret != 0)
    cpu_failure(
        diagnostic, "COMPILER_FAILED", "compile.cpu", "compiler.exit", ret, true,
        "compiler %s exited with status %d", cc, ret
    );
  if (ret != 0 && diagnostic) {
    poly_diagnostic_text(diagnostic, diagnostic->details, sizeof(diagnostic->details), excerpt);
    diagnostic->truncated |= truncated;
  }
  if (ret != 0 && ordered)
    fprintf(
        stderr, "polygrad: POLY_CPU_ORDERED_REDUCTIONS requires a compiler accepting "
                "-mllvm -force-ordered-reductions; compilation failed\n"
    );
  return ret;
}

PolyProgram *poly_compile_c_checked(
    const char *source,
    const char *fn_name,
    PolyDiagnostic *diagnostic
) {
  if (diagnostic) poly_diagnostic_init(diagnostic, "poly_compile_c");
  if (poly_dump_kernels_enabled()) {
    fprintf(stderr, "=== KERNEL %s ===\n%s\n=== END ===\n", fn_name, source);
  }

  /* Disk cache: check if we already compiled this exact source */
  /* ASAN-instrumented test binaries are unstable when repeatedly loading
   * uninstrumented cached JIT DSOs. tinygrad's CPU JIT maps freestanding object
   * bytes, not dlopen'ed shared libraries, so this is a Polygrad C-backend
   * loader constraint. Keep release disk caching enabled, but make sanitizer
   * runs compile temporary kernels instead of reusing cached .so files. */
  const char *cache_env = getenv("POLY_CACHE");
  int use_cache = (!cache_env || cache_env[0] != '0') && !jit_asan_enabled();
#ifdef POLY_TESTING
  if (test_loader_cache >= 0) use_cache = test_loader_cache;
#endif
  char cache_dir[512] = {0};
  char cache_path[512] = {0};
  uint64_t h = 0;
  char cpu_flag_buf[128] = {0};
  const char *cpu_flag = cpu_arch_flag(cpu_flag_buf, sizeof(cpu_flag_buf));

  if (use_cache) {
    h = source_hash(source);
    /* Include opt level and compiler name in hash so caches are separate */
    const char *of = opt_flag();
    for (; *of; of++) {
      h ^= (uint64_t)(unsigned char)*of;
      h *= 0x100000001b3ULL;
    }
    const char *cc_env = getenv("CC");
    if (cc_env) {
      for (const char *p = cc_env; *p; p++) {
        h ^= (uint64_t)(unsigned char)*p;
        h *= 0x100000001b3ULL;
      }
    }
    /* Preserve existing default cache keys; opt-in binaries must never reuse
     * a source-identical kernel built under the ordinary compiler policy. */
    if (poly_getenv_flag("POLY_CPU_ORDERED_REDUCTIONS")) {
      for (const char *p = "ordered-reductions-v1"; *p; p++) {
        h ^= (uint64_t)(unsigned char)*p;
        h *= 0x100000001b3ULL;
      }
    }
    if (cpu_flag) {
      for (const char *p = cpu_flag; *p; p++) {
        h ^= (uint64_t)(unsigned char)*p;
        h *= 0x100000001b3ULL;
      }
    }

    if (ensure_cache_dir(cache_dir, sizeof(cache_dir)) == 0) {
      int path_len = snprintf(
          cache_path, sizeof(cache_path), "%s/%016llx.so", cache_dir, (unsigned long long)h
      );
      if (path_len < 0 || path_len >= (int)sizeof(cache_path)) {
        cache_path[0] = '\0'; /* path too long: fall through without disk cache */
      }

      /* Try loading cached .so */
      if (cache_path[0] && access(cache_path, F_OK) == 0) {
        bool resource_failure = false;
        PolyProgram *prog = load_so(cache_path, fn_name, 1, &resource_failure, diagnostic);
        if (prog) return prog;
        /* Wrapper allocation says nothing about the cached binary's validity.
         * Recompiling would discard good code and add work under memory pressure. */
        if (resource_failure) return NULL;
        /* Cache entry corrupt — remove and recompile */
        remove(cache_path);
        if (diagnostic) poly_diagnostic_init(diagnostic, "poly_compile_c");
      }
    } else {
      cache_path[0] = '\0'; /* can't create cache dir, fall through */
    }
  }

  /* Cache miss: compile to temp .so */
  char c_path[512], so_path[512];
  unsigned int compile_id = atomic_fetch_add_explicit(&poly_compile_id, 1, memory_order_relaxed);
  if (compile_tmp_path(c_path, sizeof(c_path), "c", compile_id) != 0 ||
      compile_tmp_path(so_path, sizeof(so_path), "so", compile_id) != 0) {
    cpu_failure(
        diagnostic, "COMPILER_IO", "compile.cpu.source", "errno", ENAMETOOLONG, true,
        "temporary compile path is too long"
    );
    fprintf(stderr, "polygrad: temporary compile path is too long\n");
    return NULL;
  }

  int ret = compile_to_so_with_flag(source, c_path, so_path, cpu_flag, diagnostic);
  if (ret != 0) {
    /* DEBUG: dump failed kernel source */
    fprintf(stderr, "polygrad: C compiler failed (exit %d)\n", ret);
    fprintf(stderr, "%s\n", source);
    remove(so_path);
    return NULL;
  }

  /* If disk cache enabled, copy .so to cache for future runs */
  if (use_cache && cache_path[0]) {
    /* Independent threads/processes may compile the same key concurrently.
     * Each writer needs its own staging file before atomic publication. */
    char tmp_path[560];
    int tmp_len =
        snprintf(tmp_path, sizeof(tmp_path), "%s.%d.%u.tmp", cache_path, (int)getpid(), compile_id);

    /* Read compiled .so */
    if (tmp_len >= 0 && tmp_len < (int)sizeof(tmp_path)) {
      FILE *src_f = fopen(so_path, "rb");
      if (src_f) {
        FILE *dst_f = fopen(tmp_path, "wb");
        if (dst_f) {
          char buf[8192];
          size_t n;
          bool copied = true;
          while ((n = fread(buf, 1, sizeof(buf), src_f)) > 0)
            if (fwrite(buf, 1, n, dst_f) != n) {
              copied = false;
              break;
            }
          copied &= !ferror(src_f);
          if (fclose(dst_f) != 0) copied = false;
          if (!copied || rename(tmp_path, cache_path) != 0) remove(tmp_path);
        }
        fclose(src_f);
      }
    }
  }

  /* Load the compiled .so */
  PolyProgram *prog = load_so(so_path, fn_name, 0, NULL, diagnostic);
  if (!prog) {
    remove(so_path);
  }
  return prog;
}

PolyProgram *poly_compile_c(const char *source, const char *fn_name) {
  return poly_compile_c_checked(source, fn_name, NULL);
}

void poly_program_call(PolyProgram *prog, void **args, int n_args) {
  (void)n_args;
  prog->call_fn(args);
}

typedef struct {
  int core_id;
  bool live;
  pthread_t thread;
} PolyThreadCall;

typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t start_cv;
  pthread_cond_t done_cv;
  PolyThreadCall workers[64];
  PolyProgram *prog;
  void **args;
  int requested_threads;
  int active_workers;
  uint64_t generation;
  bool running;
  bool stop;
} PolyCPUThreadPool;

static PolyCPUThreadPool g_cpu_thread_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .start_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
};
static pthread_once_t g_cpu_thread_pool_once = PTHREAD_ONCE_INIT;

static void poly_cpu_thread_pool_shutdown(void);

static void poly_cpu_thread_pool_once(void) {
  atexit(poly_cpu_thread_pool_shutdown);
}

static void *poly_thread_call_main(void *opaque) {
  PolyThreadCall *tc = (PolyThreadCall *)opaque;
  PolyCPUThreadPool *p = &g_cpu_thread_pool;
  uint64_t seen_generation = 0;

  pthread_mutex_lock(&p->mu);
  for (;;) {
    while (!p->stop && (!p->running || p->generation == seen_generation ||
                        tc->core_id >= p->requested_threads)) {
      pthread_cond_wait(&p->start_cv, &p->mu);
    }
    if (p->stop) break;

    PolyProgram *prog = p->prog;
    void **args = p->args;
    int core_id = tc->core_id;
    seen_generation = p->generation;
    pthread_mutex_unlock(&p->mu);

    prog->call_core_fn(args, core_id);

    pthread_mutex_lock(&p->mu);
    p->active_workers--;
    /* Competing submitters wait for !running on the same condition. A single
     * wake can miss the owner, the only caller that can clear running. */
    if (p->active_workers == 0) pthread_cond_broadcast(&p->done_cv);
  }
  pthread_mutex_unlock(&p->mu);
  return NULL;
}

static int poly_cpu_thread_cap(int threads) {
  int max_threads = (int)(sizeof(g_cpu_thread_pool.workers) / sizeof(g_cpu_thread_pool.workers[0]));
  if (threads < 1) return 1;
  if (threads > max_threads) return max_threads;
  return threads;
}

static void poly_cpu_thread_pool_ensure_locked(PolyCPUThreadPool *p, int threads) {
  for (int t = 1; t < threads; t++) {
    PolyThreadCall *tc = &p->workers[t];
    if (tc->live) continue;
    tc->core_id = t;
    if (pthread_create(&tc->thread, NULL, poly_thread_call_main, tc) == 0) tc->live = true;
  }
}

static void poly_cpu_thread_pool_shutdown(void) {
  PolyCPUThreadPool *p = &g_cpu_thread_pool;
  pthread_mutex_lock(&p->mu);
  p->stop = true;
  pthread_cond_broadcast(&p->start_cv);
  pthread_mutex_unlock(&p->mu);

  int max_threads = (int)(sizeof(p->workers) / sizeof(p->workers[0]));
  for (int t = 1; t < max_threads; t++) {
    if (!p->workers[t].live) continue;
    pthread_join(p->workers[t].thread, NULL);
    p->workers[t].live = false;
  }
}

void poly_program_call_serial(PolyProgram *prog, void **args, int n_args, int shares) {
  if (!prog) return;
  if (shares <= 1 || !prog->call_core_fn) {
    poly_program_call(prog, args, n_args);
    return;
  }
  /* core_id partitions the output. Serial execution must visit every share,
   * not call the ordinary wrapper (which executes only core_id zero). */
  for (int t = 0; t < shares; t++)
    prog->call_core_fn(args, t);
}

void poly_program_call_threaded(PolyProgram *prog, void **args, int n_args, int threads) {
  (void)n_args;
  if (!prog) return;
  if (threads <= 1 || !prog->call_core_fn) {
    prog->call_fn(args);
    return;
  }

  pthread_once(&g_cpu_thread_pool_once, poly_cpu_thread_pool_once);
  threads = poly_cpu_thread_cap(threads);

  PolyCPUThreadPool *p = &g_cpu_thread_pool;
  pthread_mutex_lock(&p->mu);
  while (p->running)
    pthread_cond_wait(&p->done_cv, &p->mu);

  poly_cpu_thread_pool_ensure_locked(p, threads);

  p->prog = prog;
  p->args = args;
  p->requested_threads = threads;
  p->active_workers = 0;
  for (int t = 1; t < threads; t++)
    if (p->workers[t].live) p->active_workers++;
  p->running = true;
  p->generation++;
  pthread_cond_broadcast(&p->start_cv);
  pthread_mutex_unlock(&p->mu);

  prog->call_core_fn(args, 0);

  pthread_mutex_lock(&p->mu);
  for (int t = 1; t < threads; t++) {
    if (p->workers[t].live) continue;
    pthread_mutex_unlock(&p->mu);
    prog->call_core_fn(args, t);
    pthread_mutex_lock(&p->mu);
  }
  while (p->active_workers > 0)
    pthread_cond_wait(&p->done_cv, &p->mu);
  p->running = false;
  p->prog = NULL;
  p->args = NULL;
  pthread_cond_broadcast(&p->done_cv);
  pthread_mutex_unlock(&p->mu);
}

size_t poly_program_estimated_size(const PolyProgram *prog) {
  if (!prog) return 0;
  size_t nbytes = sizeof(*prog);
  struct stat st;
  if (prog->so_path[0] && stat(prog->so_path, &st) == 0 && st.st_size > 0)
    nbytes += (size_t)st.st_size;
  return nbytes;
}

uint8_t *poly_program_read_binary(const PolyProgram *prog, int *size) {
  if (!size) return NULL;
  *size = 0;
  if (!prog) return NULL;
  FILE *f = fopen(prog->so_path, "rb");
  if (!f) return NULL;
  uint8_t *bytes = NULL;
  if (fseek(f, 0, SEEK_END) != 0) goto done;
  long length = ftell(f);
  if (length <= 0 || length > INT_MAX || fseek(f, 0, SEEK_SET) != 0) goto done;
  bytes = malloc((size_t)length);
  if (!bytes) goto done;
  if (fread(bytes, (size_t)length, 1, f) != 1) {
    free(bytes);
    bytes = NULL;
    goto done;
  }
  *size = (int)length;
done:
  fclose(f);
  return bytes;
}

void poly_program_destroy(PolyProgram *prog) {
  if (!prog) return;
  if (prog->owns_handle) dlclose(prog->handle);
  if (!prog->cached) remove(prog->so_path);
  free(prog);
}
