#ifndef POLY_CLI_IO_H
#define POLY_CLI_IO_H
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

typedef struct {
  const uint8_t *bytes;
  size_t length;
  struct stat stat;
} InputFile;
int file_open(const char *path, InputFile *file, size_t limit);
void file_close(InputFile *file);
int output_check(const char *path, const InputFile *model, const InputFile *inputs, int force);
int output_write(const char *path, const void *bytes, size_t length, int force);
#endif
