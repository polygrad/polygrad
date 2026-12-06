/*
 * bind.c -- Bind index and tensor copy helper
 */

#define _POSIX_C_SOURCE 200809L
#include "bind.h"
#include "../error.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>

#ifdef POLY_TESTING
static int bind_alloc_fail_after = -1;
void poly_test_bind_alloc_fail_after(int count) {
  bind_alloc_fail_after = count;
}
#endif

static void *bind_calloc(size_t count, size_t size) {
#ifdef POLY_TESTING
  if (bind_alloc_fail_after == 0) {
    bind_alloc_fail_after = -1;
    return NULL;
  }
  if (bind_alloc_fail_after > 0) bind_alloc_fail_after--;
#endif
  return calloc(count, size);
}

typedef struct {
  const char *name;
  int buf_idx;
  bool bound;
} BindEntry;

struct PolyBindIndex {
  PolyModel *inst;
  PolyDiagnostic *diagnostic;
  BindEntry *entries;
  int capacity;
  PolyImportPlan *plan;
};

PolyBindIndex *poly_bind_index_create_planned(
    PolyModel *inst,
    PolyImportPlan *plan,
    PolyDiagnostic *diagnostic
) {
  PolyBindIndex *idx = poly_bind_index_create(inst, diagnostic);
  if (idx) idx->plan = plan;
  return idx;
}

int poly_import_tensors_equal(
    PolyBindIndex *idx,
    const PolyDecodedTensor *a,
    const PolyDecodedTensor *b,
    bool as_f32
) {
  if (!a || !b || a->ndim < 0 || a->ndim > 8 || a->ndim != b->ndim || a->numel < 0 ||
      a->numel != b->numel || memcmp(a->shape, b->shape, a->ndim * sizeof(int64_t)))
    return 0;
  if (idx && idx->plan) return idx->plan->equal(idx->plan->user, a, b, as_f32);
  if (!a->data || !b->data) return 0;
  if (as_f32) {
    float *x = poly_decoded_tensor_to_f32(a), *y = poly_decoded_tensor_to_f32(b);
    bool equal = x && y && (uint64_t)a->numel <= SIZE_MAX / sizeof(float) &&
                 !memcmp(x, y, (size_t)a->numel * sizeof(float));
    free(x);
    free(y);
    return equal;
  }
  int width = a->dtype == POLY_DECODED_F32                                    ? 4
              : a->dtype == POLY_DECODED_F64                                  ? 8
              : a->dtype == POLY_DECODED_F16 || a->dtype == POLY_DECODED_BF16 ? 2
                                                                              : 0;
  return width && a->dtype == b->dtype && (uint64_t)a->numel <= SIZE_MAX / (size_t)width &&
         !memcmp(a->data, b->data, (size_t)a->numel * (size_t)width);
}

static unsigned int hash_name(const char *s, int cap) {
  unsigned int h = 2166136261u;
  for (; *s; s++)
    h = (h ^ (unsigned char)*s) * 16777619u;
  return h % (unsigned int)cap;
}

PolyBindIndex *poly_bind_index_create(PolyModel *inst, PolyDiagnostic *diagnostic) {
  if (!inst) return NULL;
  int n = poly_model_buf_count(inst);
  if (n < 0 || n > INT_MAX / 2) return NULL;
  int cap = n < 8 ? 16 : n * 2;
  if ((size_t)cap > SIZE_MAX / sizeof(BindEntry)) return NULL;

  PolyBindIndex *idx = bind_calloc(1, sizeof(PolyBindIndex));
  if (!idx) {
    poly_diagnostic_setf(
        diagnostic, __func__, "IMPORT_INTERNAL", "import.bind", "binding index allocation failed"
    );
    return NULL;
  }
  idx->inst = inst;
  idx->diagnostic = diagnostic;
  idx->capacity = cap;
  idx->entries = bind_calloc((size_t)cap, sizeof(BindEntry));
  if (!idx->entries) {
    poly_bind_index_destroy(idx);
    poly_diagnostic_setf(
        diagnostic, __func__, "IMPORT_INTERNAL", "import.bind", "binding table allocation failed"
    );
    return NULL;
  }

  for (int i = 0; i < n; i++) {
    const char *name = poly_model_buf_name(inst, i);
    if (!name) continue;
    unsigned int h = hash_name(name, cap);
    while (idx->entries[h].name != NULL)
      h = (h + 1) % (unsigned int)cap;
    idx->entries[h].name = name;
    idx->entries[h].buf_idx = i;
  }

  return idx;
}

void poly_bind_index_destroy(PolyBindIndex *idx) {
  if (!idx) return;
  free(idx->entries);
  free(idx);
}

static BindEntry *bind_index_lookup(const PolyBindIndex *idx, const char *name) {
  if (!idx || !name) return NULL;
  unsigned int h = hash_name(name, idx->capacity);
  for (int probe = 0; probe < idx->capacity; probe++) {
    BindEntry *e = &idx->entries[h];
    if (e->name == NULL) return NULL;
    if (strcmp(e->name, name) == 0) return e;
    h = (h + 1) % (unsigned int)idx->capacity;
  }
  return NULL;
}

int poly_bind_index_find(const PolyBindIndex *idx, const char *name) {
  const BindEntry *entry = bind_index_lookup(idx, name);
  return entry ? entry->buf_idx : -1;
}

int poly_bind_index_dst_shape(
    const PolyBindIndex *idx,
    const char *name,
    int64_t *shape_out,
    int max_dims
) {
  int bi = poly_bind_index_find(idx, name);
  if (bi < 0) return 0;
  return poly_model_buf_shape(idx->inst, bi, shape_out, max_dims);
}

static bool weight_dtype(int decoded, PolyDType *dtype) {
  switch (decoded) {
  case POLY_DECODED_F32:
    *dtype = POLY_FLOAT32;
    return true;
  case POLY_DECODED_F16:
    *dtype = POLY_FLOAT16;
    return true;
  case POLY_DECODED_BF16:
    *dtype = POLY_BFLOAT16;
    return true;
  default:
    return false;
  }
}

PolyTensor *poly_import_parameter(
    PolyModel *model,
    const PolyDecodedTensor *source,
    int count,
    const char *name,
    const int64_t *shape,
    int ndim,
    PolyDiagnostic *diagnostic
) {
  if (!model || !name || !shape || ndim < 1 || ndim > 8 || count < 0) return NULL;
  PolyDType dtype = POLY_FLOAT32;
  if (source) {
    const PolyDecodedTensor *found = NULL;
    for (int i = 0; i < count; i++)
      if (source[i].name && !strcmp(source[i].name, name)) {
        if (found) goto invalid;
        found = &source[i];
      }
    if (!found || found->ndim != ndim || memcmp(shape, found->shape, ndim * sizeof(*shape)) ||
        !weight_dtype(found->dtype, &dtype))
      goto invalid;
  }
  return poly_model_param(model, name, dtype, shape, ndim);
invalid:
  poly_diagnostic_setf(
      diagnostic, __func__, "IMPORT_WEIGHT_MISMATCH", "import.bind",
      "missing, duplicate, unsupported dtype or wrong shape for weight '%s'", name
  );
  return NULL;
}

int poly_import_bind_tensor(
    PolyBindIndex *idx,
    const char *name,
    const PolyDecodedTensor *tensor,
    int transpose_2d,
    int crop_axis
) {
  BindEntry *entry = bind_index_lookup(idx, name);
  if (!entry) return 0;
  /* Different source names can map to one binding after prefix removal. Reject
   * before writing; failed candidates never become the caller's Model. */
  if (entry->bound) {
    poly_diagnostic_setf(
        idx ? idx->diagnostic : NULL, __func__, "IMPORT_WEIGHT_MISMATCH", "import.bind",
        "duplicate weight binding '%s'", name
    );
    return -1;
  }
  if (!tensor) return -1;
  if (idx->plan) {
    int rc = idx->plan->bind(idx->plan->user, name, tensor, transpose_2d, crop_axis);
    if (rc == 1) entry->bound = true;
    return rc;
  }
  PolyDType dtype;
  if (!transpose_2d && crop_axis == -1 && weight_dtype(tensor->dtype, &dtype) &&
      poly_model_buf_dtype_id(idx->inst, entry->buf_idx) ==
          poly_dtype_id_by_name(poly_dtype_name(dtype))) {
    int64_t shape[POLY_MAX_DIMS];
    int ndim = poly_model_buf_shape(idx->inst, entry->buf_idx, shape, POLY_MAX_DIMS);
    size_t bytes = poly_model_buf_nbytes(idx->inst, entry->buf_idx);
    size_t width = (size_t)poly_dtype_itemsize(dtype);
    if (tensor->ndim < 0 || tensor->ndim > 8 || ndim != tensor->ndim ||
        memcmp(shape, tensor->shape, ndim * sizeof(*shape))) {
      poly_diagnostic_setf(
          idx ? idx->diagnostic : NULL, __func__, "IMPORT_SHAPE_MISMATCH", "import.bind",
          "shape mismatch for '%s'", name
      );
      return -1;
    }
    if (tensor->numel < 0 || (uint64_t)tensor->numel > SIZE_MAX / width ||
        bytes != (size_t)tensor->numel * width || (bytes && !tensor->data)) {
      poly_diagnostic_setf(
          idx ? idx->diagnostic : NULL, __func__, "IMPORT_SHAPE_MISMATCH", "import.bind",
          "invalid raw weight '%s'", name
      );
      return -1;
    }
    /* BF16 range is preserved; unsupported arithmetic is decomposed by the
     * backend, never by silently narrowing stored weights to F16. */
    if (bytes && poly_model_upload_buf(idx->inst, entry->buf_idx, tensor->data, bytes)) {
      if (idx->diagnostic && idx->diagnostic->severity != 2)
        poly_model_error_copy(idx->inst, idx->diagnostic, sizeof(*idx->diagnostic));
      poly_diagnostic_setf(
          idx ? idx->diagnostic : NULL, __func__, "IMPORT_INTERNAL", "import.bind",
          "buffer write failed for '%s'", name
      );
      return -1;
    }
    entry->bound = true;
    return 1;
  }
  float *data = poly_decoded_tensor_to_f32(tensor);
  if (!data) {
    poly_diagnostic_setf(
        idx ? idx->diagnostic : NULL, __func__, "IMPORT_WEIGHT_MISMATCH", "import.bind",
        "failed to convert weight '%s' (dtype=%d)", tensor->name, tensor->dtype
    );
    return -1;
  }
  int rc = poly_import_copy_named_tensor(
      idx, name, data, tensor->shape, tensor->ndim, transpose_2d, crop_axis
  );
  free(data);
  if (rc == 1) entry->bound = true;
  return rc;
}

int poly_import_copy_named_tensor(
    PolyBindIndex *idx,
    const char *dst_name,
    const float *src_data,
    const int64_t *src_shape,
    int src_ndim,
    int transpose_2d,
    int crop_axis
) {
  int bi = poly_bind_index_find(idx, dst_name);
  if (bi < 0) return 0; /* not found */

  size_t dst_bytes = poly_model_buf_nbytes(idx->inst, bi);
  if (poly_model_buf_dtype_id(idx->inst, bi) != poly_dtype_id_by_name("float32") || !src_data ||
      !src_shape || src_ndim < 0 || src_ndim > POLY_MAX_DIMS) {
    poly_diagnostic_setf(
        idx ? idx->diagnostic : NULL, __func__, "IMPORT_INTERNAL", "import.bind",
        "invalid F32 binding data for '%s'", dst_name
    );
    return -1;
  }
  int64_t dst_numel = (int64_t)(dst_bytes / sizeof(float));

  int64_t src_numel = 1;
  for (int d = 0; d < src_ndim; d++) {
    if (src_shape[d] < 0 || (src_shape[d] && src_numel > INT64_MAX / src_shape[d])) {
      poly_diagnostic_setf(
          idx ? idx->diagnostic : NULL, __func__, "IMPORT_SHAPE_MISMATCH", "import.bind",
          "invalid shape for '%s'", dst_name
      );
      return -1;
    }
    src_numel *= src_shape[d];
  }

  int64_t dst_shape[POLY_MAX_DIMS];
  int dst_ndim = poly_model_buf_shape(idx->inst, bi, dst_shape, POLY_MAX_DIMS);
  /* nn.state.load_state_dict checks shapes, not only storage size. Cropping
   * is a model-adapter decision: never infer it from an oversized source. */
  bool valid = src_ndim == dst_ndim && crop_axis >= -1 && crop_axis <= 0 &&
               !(transpose_2d && (src_ndim != 2 || crop_axis != -1));
  for (int d = 0; valid && d < dst_ndim; d++) {
    int64_t extent = src_shape[transpose_2d ? 1 - d : d];
    valid = d == crop_axis ? extent >= dst_shape[d] : extent == dst_shape[d];
  }
  if (!valid) {
    poly_diagnostic_setf(
        idx ? idx->diagnostic : NULL, __func__, "IMPORT_SHAPE_MISMATCH", "import.bind",
        "shape mismatch for '%s' (transpose=%d, crop_axis=%d)", dst_name, transpose_2d, crop_axis
    );
    return -1;
  }

  if (transpose_2d) {
    if (src_ndim != 2 || dst_ndim != 2) {
      poly_diagnostic_setf(
          idx ? idx->diagnostic : NULL, __func__, "IMPORT_SHAPE_MISMATCH", "import.bind",
          "transpose requires 2D tensors, got src=%dD dst=%dD for '%s'", src_ndim, dst_ndim,
          dst_name
      );
      return -1;
    }
    if (src_numel != dst_numel) {
      poly_diagnostic_setf(
          idx ? idx->diagnostic : NULL, __func__, "IMPORT_SHAPE_MISMATCH", "import.bind",
          "numel mismatch for '%s': src=%lld dst=%lld", dst_name, (long long)src_numel,
          (long long)dst_numel
      );
      return -1;
    }
    float *dst_data = malloc(dst_bytes ? dst_bytes : 1);
    if (!dst_data) {
      poly_diagnostic_setf(
          idx ? idx->diagnostic : NULL, __func__, "IMPORT_INTERNAL", "import.bind",
          "transpose allocation failed for '%s'", dst_name
      );
      return -1;
    }
    int64_t R = src_shape[0], C = src_shape[1];
    for (int64_t r = 0; r < R; r++)
      for (int64_t c = 0; c < C; c++)
        dst_data[c * R + r] = src_data[r * C + c];
    int rc = dst_bytes ? poly_model_upload_buf(idx->inst, bi, dst_data, dst_bytes) : 0;
    free(dst_data);
    if (rc == 0) return 1;
    if (idx->diagnostic && idx->diagnostic->severity != 2)
      poly_model_error_copy(idx->inst, idx->diagnostic, sizeof(*idx->diagnostic));
    poly_diagnostic_setf(
        idx ? idx->diagnostic : NULL, __func__, "IMPORT_INTERNAL", "import.bind",
        "buffer write failed for '%s'", dst_name
    );
    return -1;
  }

  if (dst_numel <= src_numel) {
    /* Only a validated leading-axis crop is contiguous in source storage. */
    if (!dst_bytes || poly_model_upload_buf(idx->inst, bi, src_data, dst_bytes) == 0) return 1;
    if (idx->diagnostic && idx->diagnostic->severity != 2)
      poly_model_error_copy(idx->inst, idx->diagnostic, sizeof(*idx->diagnostic));
    poly_diagnostic_setf(
        idx ? idx->diagnostic : NULL, __func__, "IMPORT_INTERNAL", "import.bind",
        "buffer write failed for '%s'", dst_name
    );
    return -1;
  }

  poly_diagnostic_setf(
      idx ? idx->diagnostic : NULL, __func__, "IMPORT_SHAPE_MISMATCH", "import.bind",
      "numel mismatch for '%s': src=%lld < dst=%lld", dst_name, (long long)src_numel,
      (long long)dst_numel
  );
  return -1;
}
