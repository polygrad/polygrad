/* Internal method wire adapter. Generated C performs typed calls; JS owns
 * runtime/object admission. Native pointers cross N-API only as externals. */
#include <string.h>
#include <stdio.h>
#ifdef POLY_EXTENSION_SPANS
static const char *extension_span_type(napi_typedarray_type type, size_t *width) {
  switch (type) {
  case napi_int8_array: *width = 1; return "int8";
  case napi_uint8_array: *width = 1; return "uint8";
  case napi_int16_array: *width = 2; return "int16";
  case napi_uint16_array: *width = 2; return "uint16";
  case napi_int32_array: *width = 4; return "int32";
  case napi_uint32_array: *width = 4; return "uint32";
  case napi_bigint64_array: *width = 8; return "int64";
  case napi_biguint64_array: *width = 8; return "uint64";
  case napi_float32_array: *width = 4; return "float32";
  case napi_float64_array: *width = 8; return "float64";
  default: return NULL;
  }
}
#endif
static napi_value extension_invoke(napi_env env, napi_callback_info info) {
  napi_value args[5], v, result = NULL;
  size_t argc = 5;
  int32_t method = -1;
  PolyCtx *ctx = NULL;
  uint32_t n = 0, ns = 0, nv = 0;
  void *handles[64] = {0}, *out = NULL;
  char *strings[64] = {0}, *text = NULL;
  double values[64] = {0}, value = 0;
  int rc = 0;
#ifdef POLY_EXTENSION_SPANS
  size_t span_bytes[64] = {0};
  int span_writable[64] = {0};
  napi_value span_views[64] = {0};
#endif
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 5 ||
      napi_get_value_external(env, args[0], (void **)&ctx) != napi_ok || !ctx ||
      napi_get_value_int32(env, args[1], &method) != napi_ok ||
      napi_get_array_length(env, args[2], &n) != napi_ok || n > 64 ||
      napi_get_array_length(env, args[3], &ns) != napi_ok || ns != n ||
      napi_get_array_length(env, args[4], &nv) != napi_ok || nv != n)
    goto failed;
#ifdef POLY_EXTENSION_SPANS
  if (poly_extension_method_arity(method) != (int)n) goto failed;
#endif
  for (uint32_t i = 0; i < n; i++) {
    napi_valuetype type;
    if (napi_get_element(env, args[2], i, &v) != napi_ok || napi_typeof(env, v, &type) != napi_ok)
      goto failed;
#ifdef POLY_EXTENSION_SPANS
    const char *expected = poly_extension_span_dtype(method, (int)i);
    if (expected) {
      span_views[i] = v;
    } else
#endif
    if (type != napi_null && napi_get_value_external(env, v, &handles[i]) != napi_ok) goto failed;
    if (napi_get_element(env, args[3], i, &v) != napi_ok || napi_typeof(env, v, &type) != napi_ok)
      goto failed;
    if (type != napi_null) {
      size_t len;
      if (napi_get_value_string_utf8(env, v, NULL, 0, &len) != napi_ok ||
          !(strings[i] = malloc(len + 1)) ||
          napi_get_value_string_utf8(env, v, strings[i], len + 1, NULL) != napi_ok ||
          strlen(strings[i]) != len)
        goto failed;
    }
    if (napi_get_element(env, args[4], i, &v) != napi_ok ||
        napi_get_value_double(env, v, &values[i]) != napi_ok)
      goto failed;
  }
#ifdef POLY_EXTENSION_SPANS
  /* Borrow only after all property reads: an array-element getter can detach
   * a previously supplied buffer. No JS accessors run after this point. */
  for (uint32_t i = 0; i < n; i++) if (span_views[i]) {
    napi_typedarray_type array_type;
    napi_value buffer;
    size_t count, offset, width = 0;
    bool ordinary = false, detached = false;
    if (napi_get_typedarray_info(env, span_views[i], &array_type, &count, &handles[i], &buffer, &offset) != napi_ok ||
        napi_is_arraybuffer(env, buffer, &ordinary) != napi_ok || !ordinary ||
        napi_is_detached_arraybuffer(env, buffer, &detached) != napi_ok || detached)
      goto failed;
    const char *actual = extension_span_type(array_type, &width);
    if (!actual || strcmp(actual, poly_extension_span_dtype(method, (int)i)) || count > 2147483647u / width)
      goto failed;
    span_bytes[i] = count * width;
    span_writable[i] = poly_extension_span_writable(method, (int)i);
    values[i] = (double)count;
  }
  for (uint32_t i = 0; i < n; i++) for (uint32_t j = 0; j < i; j++) {
    if (!span_bytes[i] || !span_bytes[j] || (!span_writable[i] && !span_writable[j])) continue;
    uintptr_t a = (uintptr_t)handles[i], b = (uintptr_t)handles[j];
    if (a < b + span_bytes[j] && b < a + span_bytes[i]) goto failed;
  }
#endif
  rc = poly_extension_invoke(
      method, ctx, handles, (const char *const *)strings, values, &out, &text, &value
  );
  if (rc) goto failed;
  if (napi_create_object(env, &result) != napi_ok) goto failed;
  if (out) {
    if (napi_create_external(env, out, NULL, NULL, &v) != napi_ok ||
        napi_set_named_property(env, result, "handle", v) != napi_ok)
      goto failed;
  }
  if (text) {
    if (napi_create_string_utf8(env, text, NAPI_AUTO_LENGTH, &v) != napi_ok ||
        napi_set_named_property(env, result, "text", v) != napi_ok)
      goto failed;
  }
  if (napi_create_double(env, value, &v) != napi_ok ||
      napi_set_named_property(env, result, "value", v) != napi_ok)
    goto failed;
  out = NULL;
  goto cleanup;
failed:
  if (out) poly_extension_release(method, out);
  {
    char message[80];
    snprintf(message, sizeof(message), "extension method %d failed (%d)", method, rc);
    napi_throw_error(env, NULL, message);
  }
  result = NULL;
cleanup:
  for (uint32_t i = 0; i < 64; i++)
    free(strings[i]);
  free(text);
  return result;
}

static napi_value extension_release(napi_env env, napi_callback_info info) {
  napi_value args[2], result;
  size_t argc = 2;
  int32_t method;
  void *handle = NULL;
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 2 ||
      napi_get_value_int32(env, args[0], &method) != napi_ok ||
      napi_get_value_external(env, args[1], &handle) != napi_ok) {
    napi_throw_type_error(env, NULL, "invalid extension object");
    return NULL;
  }
  poly_extension_release(method, handle);
  napi_get_undefined(env, &result);
  return result;
}
