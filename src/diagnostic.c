/* Owned diagnostic values have no context, runtime, allocation or TLS dependency.
 * Standalone format decoders use the same record as the execution core. Context
 * operation scopes and completed-operation storage remain in ctx.c. */
#include "error.h"
#include "diagnostic_layout.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>

int poly_diagnostics_version(void) {
  return 1;
}

void poly_diagnostic_text(PolyDiagnostic *out, char *dst, size_t size, const char *text) {
  if (!size) return;
  size_t n = text ? strlen(text) : 0;
  if (n >= size) {
    n = size - 1;
    out->truncated = 1;
  }
  if (n) memcpy(dst, text, n);
  dst[n] = '\0';
}

void poly_diagnostic_init(PolyDiagnostic *out, const char *operation) {
  memset(out, 0, sizeof(*out));
  out->version = 1;
  out->size = sizeof(*out);
  out->node_index = -1;
  out->range_kind = -1;
  poly_diagnostic_text(out, out->operation, sizeof(out->operation), operation);
}

void poly_diagnostic_copy(const PolyDiagnostic *src, PolyDiagnostic *out, size_t size) {
  if (!out || !size) return;
  size_t copied = size < sizeof(*src) ? size : sizeof(*src);
  unsigned char *bytes = (unsigned char *)out;
  memcpy(bytes, src, copied);
  if (size > copied) memset(bytes + copied, 0, size - copied);
  /* Layout metadata is generated from every inline char[] in the C record.
   * Never leave a partial string unterminated or touch the caller's canary. */
  for (size_t i = 0;
       i < sizeof(poly_diagnostic_text_fields) / sizeof(poly_diagnostic_text_fields[0]); i++) {
    size_t offset = poly_diagnostic_text_fields[i].offset;
    if (copied <= offset) continue;
    size_t n = copied - offset;
    if (n > poly_diagnostic_text_fields[i].size) n = poly_diagnostic_text_fields[i].size;
    bytes[offset + n - 1] = 0;
  }
  if (copied >= offsetof(PolyDiagnostic, size) + sizeof(out->size)) {
    uint32_t valid_size = (uint32_t)copied;
    memcpy(bytes + offsetof(PolyDiagnostic, size), &valid_size, sizeof(valid_size));
  }
  if (copied < sizeof(*src) &&
      copied >= offsetof(PolyDiagnostic, truncated) + sizeof(out->truncated)) {
    uint32_t truncated = 1;
    memcpy(bytes + offsetof(PolyDiagnostic, truncated), &truncated, sizeof(truncated));
  }
}

void poly_diagnostic_failure(
    PolyDiagnostic *out,
    const char *code,
    const char *phase,
    const char *device,
    const char *domain,
    int native_code,
    bool has_native,
    const char *message
) {
  if (!out || out->severity == 2) return;
  poly_diagnostic_init(out, NULL);
  out->severity = 2;
  out->native_code = native_code;
  if (has_native) out->flags |= 2;
  poly_diagnostic_text(out, out->code, sizeof(out->code), code);
  poly_diagnostic_text(out, out->phase, sizeof(out->phase), phase);
  poly_diagnostic_text(out, out->device, sizeof(out->device), device);
  poly_diagnostic_text(out, out->native_domain, sizeof(out->native_domain), domain);
  poly_diagnostic_text(out, out->message, sizeof(out->message), message);
}

void poly_diagnostic_propagate(PolyDiagnostic *out, const PolyDiagnostic *cause) {
  if (out && out->severity != 2 && cause && cause->severity == 2) *out = *cause;
}

void poly_diagnostic_vsetf(
    PolyDiagnostic *out,
    const char *operation,
    const char *code,
    const char *phase,
    const char *fmt,
    va_list ap
) {
  if (!out || out->severity == 2) return;
  poly_diagnostic_failure(out, code, phase, NULL, NULL, 0, false, NULL);
  poly_diagnostic_text(out, out->operation, sizeof(out->operation), operation);
  int n = vsnprintf(out->message, sizeof(out->message), fmt, ap);
  if (n < 0 || (size_t)n >= sizeof(out->message)) out->truncated = 1;
}

void poly_diagnostic_setf(
    PolyDiagnostic *out,
    const char *operation,
    const char *code,
    const char *phase,
    const char *fmt,
    ...
) {
  va_list ap;
  va_start(ap, fmt);
  poly_diagnostic_vsetf(out, operation, code, phase, fmt, ap);
  va_end(ap);
}
