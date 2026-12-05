/* CPU loader ownership and failure recovery, including the disk-cache path
 * deliberately bypassed by ordinary sanitizer compilation. */
#define _GNU_SOURCE
#include "test_harness.h"
#include "../src/codegen/codegen.h"
#include "../src/error.h"
#include "../src/utils.h"
#include <errno.h>
#include <unistd.h>
#include <dlfcn.h>
#include <glob.h>
#include <sys/stat.h>

#ifdef POLY_TESTING

extern void poly_test_cpu_loader_alloc_fail_after(int count);
extern PolyProgram *poly_test_cpu_load_so(const char *, const char *, int);
extern int poly_test_cpu_cached_handle_count(void);
extern void poly_test_cpu_loader_cache(int enabled);

TEST(codegen, cpu_loader_allocation_failure_preserves_disk_cache) {
  char dir[] = "temp/cpu-cache-XXXXXX";
  ASSERT_NOT_NULL(mkdtemp(dir));
  const char *old = getenv("XDG_CACHE_HOME");
  char *saved = old ? strdup(old) : NULL;
  ASSERT_TRUE(!old || saved);
  ASSERT_INT_EQ(setenv("XDG_CACHE_HOME", dir, 1), 0);
  /* Exercise cache admission even when the sanitizer build normally bypasses it. */
  poly_test_cpu_loader_cache(1);
  const char *source = "void cache_oom_call(void **a) { *(int *)a[0] = 42; }";
  PolyProgram *p = poly_compile_c(source, "cache_oom");
  bool ok = p != NULL;
  poly_program_destroy(p);
  char pattern[128];
  snprintf(pattern, sizeof(pattern), "%s/polygrad/*.so", dir);
  glob_t files = {0};
  ok &= glob(pattern, 0, NULL, &files) == 0 && files.gl_pathc == 1;
  if (files.gl_pathc == 1) {
    struct stat before = {0}, after = {0};
    ok &= stat(files.gl_pathv[0], &before) == 0;
    poly_test_cpu_loader_alloc_fail_after(0);
    PolyDiagnostic diagnostic;
    p = poly_compile_c_checked(source, "cache_oom", &diagnostic);
    ok &= diagnostic.severity == 2 && strcmp(diagnostic.code, "OUT_OF_MEMORY") == 0;
    poly_test_cpu_loader_alloc_fail_after(-1);
    ok &= p == NULL;
    poly_program_destroy(p);
    ok &= stat(files.gl_pathv[0], &after) == 0 && before.st_ino == after.st_ino;
    p = poly_compile_c(source, "cache_oom");
    int value = 0;
    void *args[] = {&value};
    if (p) poly_program_call(p, args, 1);
    ok &= p && value == 42;
    poly_program_destroy(p);
    remove(files.gl_pathv[0]);
  }
  globfree(&files);
  poly_test_cpu_loader_cache(-1);
  if (saved)
    setenv("XDG_CACHE_HOME", saved, 1);
  else
    unsetenv("XDG_CACHE_HOME");
  free(saved);
  snprintf(pattern, sizeof(pattern), "%s/polygrad", dir);
  rmdir(pattern);
  rmdir(dir);
  ASSERT_TRUE(ok);
  PASS();
}

static bool loader_fixture(char *path) {
  PolyProgram *p = poly_compile_c("void owned_call(void **a) { *(int *)a[0] = 42; }", "owned");
  if (!p) return false;
  int n = 0;
  uint8_t *bytes = poly_program_read_binary(p, &n);
  int fd = mkstemp(path);
  FILE *f = fd < 0 ? NULL : fdopen(fd, "wb");
  bool ok = bytes && f && fwrite(bytes, (size_t)n, 1, f) == 1;
  if (f)
    ok &= fclose(f) == 0;
  else if (fd >= 0)
    close(fd);
  free(bytes);
  poly_program_destroy(p);
  return ok;
}

TEST(codegen, cpu_loader_missing_symbol_does_not_publish_handle) {
  char path[] = "temp/cpu-loader-XXXXXX";
  ASSERT_TRUE(loader_fixture(path));
  int count = poly_test_cpu_cached_handle_count();
  PolyProgram *bad = poly_test_cpu_load_so(path, "missing", 1);
  bool ok = bad == NULL && poly_test_cpu_cached_handle_count() == count;
  poly_program_destroy(bad);
  /* Reopening the same entry must work after failed admission. */
  PolyProgram *p = poly_test_cpu_load_so(path, "owned", 1);
  ok &= p != NULL;
  int value = 0;
  void *args[] = {&value};
  if (p) {
    /* A failed lookup on a borrowed handle must not close the live program. */
    bad = poly_test_cpu_load_so(path, "missing", 1);
    ok &= bad == NULL;
    poly_program_destroy(bad);
    poly_test_cpu_loader_alloc_fail_after(0);
    bad = poly_test_cpu_load_so(path, "owned", 1);
    poly_test_cpu_loader_alloc_fail_after(-1);
    ok &= bad == NULL;
    poly_program_destroy(bad);
    poly_program_call(p, args, 1);
  }
  poly_program_destroy(p);
  remove(path);
  ASSERT_TRUE(ok);
  ASSERT_INT_EQ(value, 42);
  PASS();
}

TEST(codegen, cpu_loader_program_allocation_failure) {
  char path[] = "temp/cpu-loader-XXXXXX";
  ASSERT_TRUE(loader_fixture(path));
  poly_test_cpu_loader_alloc_fail_after(0);
  PolyProgram *p = poly_test_cpu_load_so(path, "owned", 0);
  poly_test_cpu_loader_alloc_fail_after(-1);
  bool ok = p == NULL;
  poly_program_destroy(p);
  void *loaded = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
  ok &= loaded == NULL;
  if (loaded) dlclose(loaded);
  remove(path);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, cpu_loader_cache_allocation_failure_keeps_program_ownership) {
  char path[] = "temp/cpu-loader-XXXXXX";
  ASSERT_TRUE(loader_fixture(path));
  int count = poly_test_cpu_cached_handle_count();
  /* Program allocation succeeds; the optional cache publication fails. */
  poly_test_cpu_loader_alloc_fail_after(1);
  PolyProgram *p = poly_test_cpu_load_so(path, "owned", 1);
  poly_test_cpu_loader_alloc_fail_after(-1);
  bool ok = p != NULL && poly_test_cpu_cached_handle_count() == count;
  int value = 0;
  void *args[] = {&value};
  if (p) poly_program_call(p, args, 1);
  poly_program_destroy(p);
  /* Destroy owns the handle, but the persistent file belongs to the cache. */
  ok &= access(path, F_OK) == 0;
  void *loaded = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
  ok &= loaded == NULL;
  if (loaded) dlclose(loaded);
  remove(path);
  ASSERT_TRUE(ok);
  ASSERT_INT_EQ(value, 42);
  PASS();
}

TEST(codegen, cpu_compiler_diagnostics_syntax_symbol_and_deadline) {
  const char *cache = getenv("POLY_CACHE");
  char *saved = cache ? strdup(cache) : NULL;
  setenv("POLY_CACHE", "0", 1);
  PolyDiagnostic syntax, symbol, timeout, recovered;
  PolyProgram *p = poly_compile_c_checked("this is not valid C", "bad", &syntax);
  bool ok = !p && syntax.severity == 2 && strcmp(syntax.code, "COMPILER_FAILED") == 0 &&
            strcmp(syntax.native_domain, "compiler.exit") == 0 && (syntax.flags & 2) &&
            syntax.native_code != 0 && strstr(syntax.details, "error:");
  poly_program_destroy(p);
  p = poly_compile_c_checked("void actual_call(void **args) {}", "missing", &symbol);
  ok &= !p && strcmp(symbol.code, "PROGRAM_SYMBOL_MISSING") == 0 &&
        strcmp(symbol.native_domain, "dlerror") == 0 && strstr(symbol.details, "missing_call");
  poly_program_destroy(p);
  poly_compile_deadline_ms = poly_now_ms() - 1;
  p = poly_compile_c_checked("void ok_call(void **args) {}", "ok", &timeout);
  poly_compile_deadline_ms = 0;
  ok &= !p && strcmp(timeout.code, "COMPILER_TIMEOUT") == 0 && timeout.outcome == 1;
  poly_program_destroy(p);
  p = poly_compile_c_checked("void ok_call(void **args) {}", "ok", &recovered);
  ok &= p && recovered.severity == 0 && !recovered.native_domain[0];
  poly_program_destroy(p);
  if (saved)
    setenv("POLY_CACHE", saved, 1);
  else
    unsetenv("POLY_CACHE");
  free(saved);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, cpu_compiler_diagnostics_source_io) {
  char dir[] = "temp/compiler-io-XXXXXX";
  ASSERT_NOT_NULL(mkdtemp(dir));
  char absent[128];
  snprintf(absent, sizeof(absent), "%s/absent", dir);
  const char *old = getenv("POLY_TMPDIR"), *cache = getenv("POLY_CACHE");
  char *saved = old ? strdup(old) : NULL, *saved_cache = cache ? strdup(cache) : NULL;
  setenv("POLY_TMPDIR", absent, 1);
  setenv("POLY_CACHE", "0", 1);
  PolyDiagnostic d;
  PolyProgram *p = poly_compile_c_checked("void test_call(void **a) {}", "test", &d);
  bool ok = !p && strcmp(d.code, "COMPILER_IO") == 0 && strcmp(d.native_domain, "errno") == 0 &&
            (d.flags & 2) && d.native_code == ENOENT && d.outcome == 1;
  poly_program_destroy(p);
  if (saved)
    setenv("POLY_TMPDIR", saved, 1);
  else
    unsetenv("POLY_TMPDIR");
  if (saved_cache)
    setenv("POLY_CACHE", saved_cache, 1);
  else
    unsetenv("POLY_CACHE");
  free(saved);
  free(saved_cache);
  rmdir(dir);
  ASSERT_TRUE(ok);
  PASS();
}

TEST(codegen, cpu_compiler_diagnostics_discard_repaired_cache_error) {
  char dir[] = "temp/compiler-repair-XXXXXX";
  ASSERT_NOT_NULL(mkdtemp(dir));
  const char *old = getenv("XDG_CACHE_HOME");
  char *saved = old ? strdup(old) : NULL;
  setenv("XDG_CACHE_HOME", dir, 1);
  poly_test_cpu_loader_cache(1);
  const char *source = "void repair_call(void **a) { *(int *)a[0] = 42; }";
  PolyDiagnostic d;
  PolyProgram *p = poly_compile_c_checked(source, "repair", &d);
  bool ok = p != NULL;
  poly_program_destroy(p);
  char pattern[128];
  snprintf(pattern, sizeof(pattern), "%s/polygrad/*.so", dir);
  glob_t files = {0};
  ok &= glob(pattern, 0, NULL, &files) == 0 && files.gl_pathc == 1;
  if (files.gl_pathc == 1) {
    FILE *f = fopen(files.gl_pathv[0], "wb");
    ok &= f != NULL;
    if (f) {
      fputs("invalid cached shared library", f);
      fclose(f);
    }
    p = poly_compile_c_checked(source, "repair", &d);
    int result = 0;
    void *args[] = {&result};
    if (p) poly_program_call(p, args, 1);
    ok &= p && result == 42 && d.severity == 0 && !d.code[0] && !d.details[0];
    poly_program_destroy(p);
    remove(files.gl_pathv[0]);
  }
  globfree(&files);
  poly_test_cpu_loader_cache(-1);
  if (saved)
    setenv("XDG_CACHE_HOME", saved, 1);
  else
    unsetenv("XDG_CACHE_HOME");
  free(saved);
  snprintf(pattern, sizeof(pattern), "%s/polygrad", dir);
  rmdir(pattern);
  rmdir(dir);
  ASSERT_TRUE(ok);
  PASS();
}

#endif
