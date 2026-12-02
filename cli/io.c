#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "io.h"
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int file_open(const char *path, InputFile *file, size_t limit) {
  /* A FIFO must reach fstat without waiting for a writer. Regular-file reads
   * are unaffected by O_NONBLOCK; all other file kinds are rejected below. */
  int fd = open(path, O_RDONLY | O_NONBLOCK);
  if (fd < 0) {
    perror(path);
    return -1;
  }
  int rc = -1;
  if (fstat(fd, &file->stat))
    perror(path);
  else if (!S_ISREG(file->stat.st_mode) || file->stat.st_size <= 0 || (uintmax_t)file->stat.st_size > limit) {
    fprintf(stderr, "%s: expected a nonempty regular file of at most %zu bytes\n", path, limit);
  } else {
    size_t length = (size_t)file->stat.st_size;
    void *bytes = mmap(NULL, length, PROT_READ, MAP_PRIVATE, fd, 0);
    if (bytes == MAP_FAILED)
      perror(path);
    else {
      file->bytes = bytes;
      file->length = length;
      rc = 0;
    }
  }
  close(fd);
  return rc;
}
void file_close(InputFile *file) {
  if (file->bytes) munmap((void *)file->bytes, file->length);
  file->bytes = NULL;
}
static int aliases(const struct stat *output, const InputFile *input) {
  return input->bytes && output->st_dev == input->stat.st_dev &&
         output->st_ino == input->stat.st_ino;
}
int output_check(const char *path, const InputFile *model, const InputFile *inputs, int force) {
  struct stat st;
  if (!stat(path, &st) && (aliases(&st, model) || aliases(&st, inputs))) {
    fprintf(stderr, "%s: output aliases a model or input file\n", path);
    return -1;
  }
  if (!lstat(path, &st)) {
    if (!force || !S_ISREG(st.st_mode)) {
      fprintf(stderr, "%s: output exists (use --force to replace a regular file)\n", path);
      return -1;
    }
  } else if (errno != ENOENT) {
    perror(path);
    return -1;
  }
  return 0;
}
int output_write(const char *path, const void *bytes, size_t length, int force) {
  size_t n = strlen(path);
  if (n > SIZE_MAX - 16) return -1;
  char *temporary = malloc(n + 16);
  if (!temporary) return -1;
  snprintf(temporary, n + 16, "%s.tmp.XXXXXX", path);
  int fd = mkstemp(temporary), rc = -1;
  if (fd < 0) {
    perror(path);
    free(temporary);
    return -1;
  }
  const uint8_t *p = bytes;
  while (length) {
    ssize_t written = write(fd, p, length);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) goto done;
    p += written;
    length -= (size_t)written;
  }
  if (fsync(fd)) goto done;
  /* mkstemp creates mode 0600. Match ordinary file creation (0666 & ~umask)
   * for both new outputs and --force replacements before publishing. */
  mode_t mask = umask(0);
  umask(mask);
  if (fchmod(fd, (mode_t)(0666 & ~mask))) goto done;
  if (close(fd)) {
    fd = -1;
    goto done;
  }
  fd = -1;
  /* Publish atomically on the destination filesystem with no partial writes.
   * Without --force, prefer renameat2(RENAME_NOREPLACE) (works on filesystems
   * without hard links, such as vfat) and fall back to link() only when the
   * kernel/filesystem does not support RENAME_NOREPLACE. */
  bool used_link = false;
  if (force) {
    rc = rename(temporary, path);
  } else {
#if defined(__linux__) && defined(RENAME_NOREPLACE)
    rc = renameat2(AT_FDCWD, temporary, AT_FDCWD, path, RENAME_NOREPLACE);
    if (rc && (errno == ENOSYS || errno == EINVAL || errno == EOPNOTSUPP)) {
      used_link = true;
      rc = link(temporary, path);
    }
#else
    used_link = true;
    rc = link(temporary, path);
#endif
  }
done:
  if (rc) perror(path);
  if (fd >= 0) close(fd);
  if (rc || used_link) unlink(temporary);
  free(temporary);
  return rc;
}
