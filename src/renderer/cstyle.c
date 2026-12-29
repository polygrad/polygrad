/*
 * Current Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py ClangRenderer.
 */

#define _POSIX_C_SOURCE 200809L

#include "renderer/cstyle.h"
#include "codegen/codegen.h"
#include "bigint.h"
#include "ctx.h"
#include "utils.h"
#include "uop/upat.h"
#include "uop/ops.h"
#include "uop/symbolic.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <assert.h>
#include <limits.h>
#include <unistd.h>

/* Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py:_wmma_name. */
bool poly_wmma_name(const PolyUOp *uop, char *out, size_t out_size) {
  if (!uop || !out || out_size == 0 || uop->op != POLY_OP_WMMA ||
      uop->arg.kind != POLY_ARG_TENSOR_CORE)
    return false;
  const char *dtype_in = poly_dtype_eq(uop->arg.tensor_core.dtype_in, POLY_FLOAT16)
                             ? "half"
                             : poly_dtype_name(uop->arg.tensor_core.dtype_in);
  const char *dtype_out =
      poly_dtype_eq(uop->dtype, POLY_FLOAT16) ? "half" : poly_dtype_name(uop->dtype);
  int written = snprintf(
      out, out_size, "WMMA_%d_%d_%d_%s_%s", uop->arg.tensor_core.dims[0],
      uop->arg.tensor_core.dims[1], uop->arg.tensor_core.dims[2], dtype_in, dtype_out
  );
  if (written < 0 || (size_t)written >= out_size) return false;
  for (char *p = out; *p; p++)
    if (*p == ' ') *p = '_';
  return true;
}

/* String builder */

typedef struct {
  char *buf;
  int len;
  int cap;
} StrBuf;

static void sb_init(StrBuf *sb) {
  sb->cap = 512;
  sb->buf = malloc(sb->cap);
  sb->buf[0] = '\0';
  sb->len = 0;
}

static void sb_printf(StrBuf *sb, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int need = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);

  while (sb->len + need + 1 > sb->cap) {
    sb->cap *= 2;
    sb->buf = realloc(sb->buf, sb->cap);
  }

  va_start(ap, fmt);
  sb->len += vsnprintf(sb->buf + sb->len, sb->cap - sb->len, fmt, ap);
  va_end(ap);
}

static void sb_puts(StrBuf *sb, const char *s) {
  sb_printf(sb, "%s", s);
}

/* Per-kernel names for vector types and UOp expressions. */
typedef struct CVector {
  struct CVector *next;
  PolyDType dtype;
  int lanes;
  char name[64], memory[68];
} CVector;

typedef struct {
  CVector *vectors;
  PolyUOp **keys;
  char **vals;
  int cap;
  bool failed;
} StrMap;

static void smap_init(StrMap *m, int n) {
  m->vectors = NULL;
  m->failed = false;
  m->cap = (n < 4) ? 16 : n * 3;
  m->keys = calloc(m->cap, sizeof(PolyUOp *));
  m->vals = calloc(m->cap, sizeof(char *));
}

static void smap_set(StrMap *m, PolyUOp *key, char *val) {
  uint32_t h = poly_ptr_hash(key) % m->cap;
  while (m->keys[h] && m->keys[h] != key)
    h = (h + 1) % m->cap;
  if (m->keys[h] == key) free(m->vals[h]); /* replace existing */
  m->keys[h] = key;
  m->vals[h] = val;
  if (!val) m->failed = true;
}

static char *smap_get(StrMap *m, PolyUOp *key) {
  uint32_t h = poly_ptr_hash(key) % m->cap;
  while (m->keys[h]) {
    if (m->keys[h] == key && m->vals[h]) return m->vals[h];
    if (m->keys[h] == key) break;
    h = (h + 1) % m->cap;
  }
  if (!m->failed)
    fprintf(stderr, "polygrad: renderer operand has no expression (%s)\n", poly_op_name(key->op));
  m->failed = true;
  /* Keep formatting safe while unwinding; failed maps can never publish source.
   * Unlike a zero fallback, this sentinel is not a rendered value. */
  return "";
}

static void smap_destroy(StrMap *m) {
  for (int i = 0; i < m->cap; i++)
    if (m->vals[i]) free(m->vals[i]);
  while (m->vectors) {
    CVector *type = m->vectors;
    m->vectors = type->next;
    free(type);
  }
  free(m->keys);
  free(m->vals);
}

PolyRendererCaps poly_c_renderer_caps(void) {
  bool has_threads = poly_getenv_flag_default("THREADS", true);
  int threads = has_threads ? poly_cpu_thread_count() : 0;
#if defined(__x86_64__) || defined(__i386__) || defined(__aarch64__) || defined(__arm__)
  bool has_bf16 = true;
#else
  bool has_bf16 = false;
#endif
  return (PolyRendererCaps){
      .device = "CPU",
      .has_mulacc = false,
      .has_threefry = false,
      /* Pinned ClangRenderer removes EXP2, LOG2, and SIN from code_for_op;
       * the shared codegen decomposition handles them before C rendering
       * (tinygrad/renderer/cstyle.py:246-269). */
      .has_exp2 = false,
      .has_log2 = false,
      .has_sin = false,
      .has_fdiv = true,
      .supports_float16 = true,
      /* Keep BF16 until the Clang matcher rounds each operation. Storage is
       * unsigned short, so this does not require the compiler's __bf16 type. */
      .supports_bfloat16 = has_bf16,
      .has_int64 = true,
      .has_local = false,
      .has_threads = has_threads,
      /* Clang/C rendering follows tinygrad's CStyle pm_render path, which
       * inserts masked-load alt values and scalarizes vector comparisons.
       * Direct ISA backends that keep packed integer masks set this capability
       * themselves. */
      .has_simd_int = false,
      .max_vec_width = 4,
      .max_threads = threads,
      .global_max = {threads, 0, 0},
  };
}

static PolyUOp *replace_dtype_src(PolyCtx *ctx, PolyUOp *u, PolyDType dtype, PolyUOp **src) {
  /* C construction mechanics for Tinygrad UOp.replace(dtype=..., src=...). */
  PolyArg arg =
      (u->op == POLY_OP_CAST || u->op == POLY_OP_BITCAST) ? poly_arg_dtype(dtype) : u->arg;
  return (u->tag != 0 || u->tag_arg.kind != POLY_ARG_NONE)
             ? poly_uop_tagged_arg(ctx, u->op, dtype, src, u->n_src, arg, u->tag, u->tag_arg)
             : poly_uop(ctx, u->op, dtype, src, u->n_src, arg);
}

/* Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py:76-89. */
static PolyUOp *non_native_float_where(PolyCtx *ctx, PolyUOp *w, const PolyBindings *bindings) {
  (void)bindings;
  PolyUOp *src[] = {
      w->src[0],
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, w->src[1], poly_arg_none()),
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, w->src[2], poly_arg_none()),
  };
  PolyUOp *where = replace_dtype_src(ctx, w, POLY_FLOAT32, src);
  return where ? poly_uop1(ctx, POLY_OP_CAST, w->dtype, where, poly_arg_none()) : NULL;
}

static PolyUOp *non_native_float_alu(PolyCtx *ctx, PolyUOp *u, const PolyBindings *bindings) {
  (void)bindings;
  PolyUOp **src = malloc((size_t)u->n_src * sizeof(*src));
  if (u->n_src > 0 && !src) return NULL;
  for (int i = 0; i < u->n_src; i++)
    src[i] = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, u->src[i], poly_arg_none());
  PolyUOp *alu = replace_dtype_src(ctx, u, POLY_FLOAT32, src);
  free(src);
  return alu ? poly_uop1(ctx, POLY_OP_CAST, u->dtype, alu, poly_arg_none()) : NULL;
}

static PolyUOp *non_native_float_comparison(
    PolyCtx *ctx,
    PolyUOp *alu,
    const PolyBindings *bindings
) {
  (void)bindings;
  PolyUOp *src[] = {
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, alu->src[0], poly_arg_none()),
      poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, alu->src[1], poly_arg_none()),
  };
  return replace_dtype_src(ctx, alu, alu->dtype, src);
}

static PolyUOp *non_native_float_cast_to(PolyCtx *ctx, PolyUOp *y, const PolyBindings *bindings) {
  (void)bindings;
  PolyUOp *x = y->src[0];
  if (poly_dtype_eq(x->dtype, POLY_FLOAT32) || x->op == POLY_OP_CONST) return NULL;
  PolyUOp *f32 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, x, poly_arg_none());
  return poly_uop1(ctx, POLY_OP_CAST, y->dtype, f32, poly_arg_none());
}

static PolyUOp *non_native_float_cast_from(PolyCtx *ctx, PolyUOp *x, const PolyBindings *bindings) {
  (void)bindings;
  if (poly_dtype_eq(x->dtype, POLY_FLOAT32)) return NULL;
  PolyUOp *f32 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, x->src[0], poly_arg_none());
  return poly_uop1(ctx, POLY_OP_CAST, x->dtype, f32, poly_arg_none());
}

static PolyPatternMatcher *create_non_native_float_pats(
    const PolyDType *dtypes,
    int n_dtypes,
    bool casting
) {
  if (!dtypes || n_dtypes <= 0) return NULL;
  PolyOpSet alu_without_where = POLY_GROUP_ALU;
  alu_without_where.bits[POLY_OP_WHERE / 64] &= ~(UINT64_C(1) << (POLY_OP_WHERE % 64));

  PolyUPat *where_src[] = {
      poly_upat_any("b"),
      poly_upat_dtype("x", (PolyDType *)dtypes, n_dtypes),
      poly_upat_dtype("y", (PolyDType *)dtypes, n_dtypes),
  };
  PolyUPat *where =
      poly_upat_set_dtype(poly_upat_op(POLY_OP_WHERE, where_src, 3, "w"), dtypes, n_dtypes);
  PolyUPat *alu =
      poly_upat_set_dtype(poly_upat_ops(alu_without_where, NULL, 0, "x"), dtypes, n_dtypes);
  PolyDType bool_dtype = POLY_BOOL;
  PolyUPat *comparison = poly_upat_set_dtype(
      poly_upat_ops2(
          POLY_GROUP_ALU, poly_upat_dtype("x", (PolyDType *)dtypes, n_dtypes),
          poly_upat_dtype("y", (PolyDType *)dtypes, n_dtypes), "alu"
      ),
      &bool_dtype, 1
  );

  PolyNamedRule rules[5] = {
      POLY_RULE(where, non_native_float_where),
      POLY_RULE(alu, non_native_float_alu),
      POLY_RULE(comparison, non_native_float_comparison),
  };
  int n_rules = 3;
  if (casting) {
    rules[n_rules++] = POLY_RULE(
        poly_upat_set_dtype(poly_upat_op1(POLY_OP_CAST, poly_upat_any("x"), "y"), dtypes, n_dtypes),
        non_native_float_cast_to
    );
    rules[n_rules++] = POLY_RULE(
        poly_upat_op1(POLY_OP_CAST, poly_upat_dtype("y", (PolyDType *)dtypes, n_dtypes), "x"),
        non_native_float_cast_from
    );
  }
  return poly_pm_new_named(rules, n_rules);
}

/* Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py:91-102. */
static PolyUOp *cast_float_to_bf16(PolyCtx *ctx, PolyUOp *x, PolyDType bf16_dtype) {
  PolyUOp *bits = poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT32, x, poly_arg_none());
  PolyUOp *zero = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0));
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *minus_one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(-1));
  PolyUOp *c16 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  PolyUOp *c7fff = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0x7fff));
  PolyUOp *cffff = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0xffff));
  PolyUOp *c10000 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0x10000));
  PolyUOp *c7f800000 = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(0x7f800000));
  PolyUOp *neg_bits = poly_uop2(ctx, POLY_OP_MUL, POLY_UINT32, bits, minus_one, poly_arg_none());
  PolyUOp *is_finite = poly_uop2(
      ctx, POLY_OP_CMPNE, POLY_BOOL,
      poly_uop2(ctx, POLY_OP_AND, POLY_UINT32, neg_bits, c7f800000, poly_arg_none()), zero,
      poly_arg_none()
  );
  PolyUOp *rounded = poly_uop2(
      ctx, POLY_OP_ADD, POLY_UINT32,
      poly_uop2(
          ctx, POLY_OP_ADD, POLY_UINT32, bits,
          poly_uop2(
              ctx, POLY_OP_AND, POLY_UINT32,
              poly_uop2(ctx, POLY_OP_SHR, POLY_UINT32, bits, c16, poly_arg_none()), one,
              poly_arg_none()
          ),
          poly_arg_none()
      ),
      c7fff, poly_arg_none()
  );
  PolyUOp *low_nonzero = poly_uop2(
      ctx, POLY_OP_CMPNE, POLY_BOOL,
      poly_uop2(ctx, POLY_OP_AND, POLY_UINT32, bits, cffff, poly_arg_none()), zero, poly_arg_none()
  );
  PolyUOp *nan_adjusted = poly_uop3(
      ctx, POLY_OP_WHERE, POLY_UINT32, low_nonzero,
      poly_uop2(ctx, POLY_OP_OR, POLY_UINT32, bits, c10000, poly_arg_none()), bits, poly_arg_none()
  );
  PolyUOp *selected =
      poly_uop3(ctx, POLY_OP_WHERE, POLY_UINT32, is_finite, rounded, nan_adjusted, poly_arg_none());
  PolyUOp *raw = poly_uop1(
      ctx, POLY_OP_CAST, POLY_UINT16,
      poly_uop2(ctx, POLY_OP_SHR, POLY_UINT32, selected, c16, poly_arg_none()), poly_arg_none()
  );
  return poly_uop1(ctx, POLY_OP_BITCAST, bf16_dtype, raw, poly_arg_none());
}

static PolyUOp *manual_bf16_to_float(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  PolyUOp *raw = poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT16, root->src[0], poly_arg_none());
  PolyUOp *wide = poly_uop1(ctx, POLY_OP_CAST, POLY_UINT32, raw, poly_arg_none());
  PolyUOp *shift = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(16));
  return poly_uop1(
      ctx, POLY_OP_BITCAST, POLY_FLOAT32,
      poly_uop2(ctx, POLY_OP_SHL, POLY_UINT32, wide, shift, poly_arg_none()), poly_arg_none()
  );
}

static PolyUOp *manual_float_to_bf16(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  return cast_float_to_bf16(ctx, root->src[0], root->dtype);
}

static _Thread_local PolyPatternMatcher *g_pm_manual_bf16_cast = NULL;

/* Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py:103-109. */
PolyPatternMatcher *poly_pm_manual_bf16_cast(void) {
  if (g_pm_manual_bf16_cast) return g_pm_manual_bf16_cast;
  PolyDType bf16 = POLY_BFLOAT16, f32 = POLY_FLOAT32;
  PolyNamedRule rules[] = {
      POLY_RULE(
          poly_upat_set_dtype(
              poly_upat_op1(POLY_OP_CAST, poly_upat_dtype("x", &bf16, 1), NULL), &f32, 1
          ),
          manual_bf16_to_float
      ),
      POLY_RULE(
          poly_upat_set_dtype(
              poly_upat_op1(POLY_OP_CAST, poly_upat_dtype("x", &f32, 1), NULL), &bf16, 1
          ),
          manual_float_to_bf16
      ),
  };
  g_pm_manual_bf16_cast =
      poly_pm_thread_cache(poly_pm_new_named(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return g_pm_manual_bf16_cast;
}

static PolyUOp *cast_via_float(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  PolyUOp *f32 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, root->src[0], poly_arg_none());
  return poly_uop1(ctx, POLY_OP_CAST, root->dtype, f32, poly_arg_none());
}

/* Upstream 51f657643: C integer promotions and WGSL's u32 arithmetic
 * must not erase uint8/uint16 overflow between operations. */
static PolyUOp *wrapping_integer_alu(PolyCtx *ctx, PolyUOp *u, const PolyBindings *bindings) {
  (void)bindings;
  /* Preserve proven-safe index arithmetic. A fitting signed SHL also needs
   * a nonnegative lhs; the root proof rejects unknown/out-of-width shifts.
   * NEG and MULACC retain wrapping, since a fitting fallback bound cannot
   * establish NEG's domain or MULACC's intermediate product. */
  bool direct_signed = u->op == POLY_OP_ADD || u->op == POLY_OP_SUB || u->op == POLY_OP_MUL;
  if (u->op == POLY_OP_SHL && u->n_src == 2) {
    int64_t lo, hi;
    poly_uop_minmax(ctx, u->src[0], &lo, &hi);
    direct_signed = lo >= 0;
  }
  if (!poly_dtype_is_unsigned(u->dtype) && direct_signed && poly_uop_signed_arithmetic_fits(ctx, u))
    return NULL;
  PolyUOp *src[3];
  PolyDType wide_dtype = u->dtype.bitsize == 64 ? POLY_UINT64 : POLY_UINT32;
  if (u->n_src < 1 || u->n_src > 3) return NULL;
  for (int i = 0; i < u->n_src; i++) {
    src[i] = poly_uop_cast(ctx, u->src[i], wide_dtype);
    if (!src[i]) return NULL;
  }
  PolyUOp *wide = poly_uop(ctx, u->op, wide_dtype, src, u->n_src, u->arg);
  return wide ? poly_uop_cast(ctx, wide, u->dtype) : NULL;
}

PolyPatternMatcher *poly_pm_narrow_uint(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyOpSet ops = {{0, 0}};
  const PolyOps list[] = {POLY_OP_ADD, POLY_OP_SUB, POLY_OP_MUL,
                          POLY_OP_NEG, POLY_OP_SHL, POLY_OP_MULACC};
  for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); i++)
    ops = poly_opset_add(ops, list[i]);
  const PolyDType types[] = {POLY_UINT8, POLY_UINT16};
  PolyNamedRule rule = POLY_RULE(
      poly_upat_set_dtype(poly_upat_ops(ops, NULL, 0, "x"), types, 2), wrapping_integer_alu
  );
  pm = poly_pm_thread_cache(poly_pm_new_named(&rule, 1));
  return pm;
}

/* C promotes narrow scalar arithmetic to int and permits signed overflow
 * optimizations at full width. Perform the ring operation unsigned, then
 * restore its dtype before any consumer. The graph casts also cover vectors
 * and the CUDA/HIP renderers; source-expression casts alone would not. */
static PolyPatternMatcher *c_wrapping_integer_matcher(void) {
  static _Thread_local PolyPatternMatcher *pm = NULL;
  if (pm) return pm;
  PolyOpSet ops = {{0, 0}};
  const PolyOps list[] = {POLY_OP_ADD, POLY_OP_SUB, POLY_OP_MUL,
                          POLY_OP_NEG, POLY_OP_SHL, POLY_OP_MULACC};
  for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); i++)
    ops = poly_opset_add(ops, list[i]);
  const PolyDType types[] = {POLY_INT8, POLY_INT16, POLY_INT32, POLY_INT64};
  PolyNamedRule rule = POLY_RULE(
      poly_upat_set_dtype(poly_upat_ops(ops, NULL, 0, "x"), types, 4), wrapping_integer_alu
  );
  PolyPatternMatcher *signed_alu = poly_pm_new_named(&rule, 1);
  pm = poly_pm_thread_cache(poly_pm_concat(poly_pm_narrow_uint(), signed_alu));
  poly_pm_destroy(signed_alu);
  return pm;
}

static _Thread_local PolyPatternMatcher *g_clang_renderer_extra = NULL;

PolyPatternMatcher *poly_clang_renderer_extra_matcher(void) {
  if (g_clang_renderer_extra) return g_clang_renderer_extra;
  PolyDType f64 = POLY_FLOAT64, f16 = POLY_FLOAT16, bf16 = POLY_BFLOAT16;
  PolyNamedRule cast_rules[] = {
      POLY_RULE(
          poly_upat_set_dtype(
              poly_upat_op1(POLY_OP_CAST, poly_upat_dtype("x", &f64, 1), NULL), &f16, 1
          ),
          cast_via_float
      ),
      POLY_RULE(
          poly_upat_set_dtype(
              poly_upat_op1(POLY_OP_CAST, poly_upat_dtype("x", &f64, 1), NULL), &bf16, 1
          ),
          cast_via_float
      ),
      POLY_RULE(
          poly_upat_set_dtype(
              poly_upat_op1(POLY_OP_CAST, poly_upat_dtype("x", &bf16, 1), NULL), &f16, 1
          ),
          cast_via_float
      ),
  };
  PolyPatternMatcher *casts =
      poly_pm_new_named(cast_rules, (int)(sizeof(cast_rules) / sizeof(cast_rules[0])));
  PolyPatternMatcher *non_native = create_non_native_float_pats(&bf16, 1, true);
  PolyPatternMatcher *with_non_native = poly_pm_concat(casts, non_native);
  PolyPatternMatcher *complete =
      with_non_native ? poly_pm_concat(with_non_native, poly_pm_manual_bf16_cast()) : NULL;
  poly_pm_destroy(casts);
  poly_pm_destroy(non_native);
  poly_pm_destroy(with_non_native);
  g_clang_renderer_extra =
      poly_pm_thread_cache(poly_pm_concat(c_wrapping_integer_matcher(), complete));
  poly_pm_destroy(complete);
  return g_clang_renderer_extra;
}

static PolyUOp *hip_bf16_const(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  PolyUOp *f32 = poly_uop0(ctx, POLY_OP_CONST, POLY_FLOAT32, root->arg);
  return cast_float_to_bf16(ctx, f32, root->dtype);
}

static PolyUOp *fp8_cast_via_float(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  if (!root || root->n_src != 1 || !poly_dtype_is_fp8(root->dtype) ||
      !poly_dtype_is_fp8(root->src[0]->dtype) || poly_dtype_eq(root->dtype, root->src[0]->dtype))
    return NULL;
  PolyUOp *f32 = poly_uop1(ctx, POLY_OP_CAST, POLY_FLOAT32, root->src[0], poly_arg_none());
  return poly_uop1(ctx, POLY_OP_CAST, root->dtype, f32, poly_arg_none());
}

static PolyUOp *hip_fp8_wmma_bitcast(PolyCtx *ctx, PolyUOp *root, const PolyBindings *bindings) {
  (void)bindings;
  bool ocp_input = root && root->n_src > 0 &&
                   (poly_dtype_eq(root->src[0]->dtype, POLY_FP8E4M3) ||
                    poly_dtype_eq(root->src[0]->dtype, POLY_FP8E5M2));
  if (!root || root->op != POLY_OP_WMMA || root->n_src != 3 ||
      !poly_dtype_eq(root->dtype, POLY_FLOAT32) || !ocp_input ||
      poly_uop_max_numel(ctx, root->src[0]) != 8)
    return NULL;
  PolyUOp *src[] = {
      poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT64, root->src[0], poly_arg_none()),
      poly_uop1(ctx, POLY_OP_BITCAST, POLY_UINT64, root->src[1], poly_arg_none()),
      root->src[2],
  };
  return poly_uop(ctx, POLY_OP_WMMA, root->dtype, src, 3, root->arg);
}

static _Thread_local PolyPatternMatcher *g_cuda_renderer_extra = NULL;

/* Tinygrad 2026-08-22/a9069c177a9d CUDARenderer.extra_matcher. */
PolyPatternMatcher *poly_cuda_renderer_extra_matcher(void) {
  if (g_cuda_renderer_extra) return g_cuda_renderer_extra;
  PolyDType fp8s[] = {
      POLY_FP8E4M3,
      POLY_FP8E5M2,
      POLY_FP8E4M3FNUZ,
      POLY_FP8E5M2FNUZ,
  };
  PolyPatternMatcher *non_native = create_non_native_float_pats(fp8s, 4, false);
  PolyUPat *cross_src = poly_upat_dtype("x", fp8s, 4);
  PolyUPat *cross = poly_upat_set_dtype(poly_upat_op1(POLY_OP_CAST, cross_src, "y"), fp8s, 4);
  PolyNamedRule cast_rules[] = {POLY_RULE(cross, fp8_cast_via_float)};
  PolyPatternMatcher *casts = poly_pm_new_named(cast_rules, 1);
  PolyPatternMatcher *complete = poly_pm_concat(non_native, casts);
  poly_pm_destroy(non_native);
  poly_pm_destroy(casts);
  g_cuda_renderer_extra =
      poly_pm_thread_cache(poly_pm_concat(c_wrapping_integer_matcher(), complete));
  poly_pm_destroy(complete);
  return g_cuda_renderer_extra;
}

static _Thread_local PolyPatternMatcher *g_hip_renderer_extra = NULL;

/* Tinygrad 2026-08-22/a9069c177a9d HIPRenderer.extra_matcher class rows. */
PolyPatternMatcher *poly_hip_renderer_extra_matcher(void) {
  if (g_hip_renderer_extra) return g_hip_renderer_extra;
  PolyDType non_native_dtypes[] = {
      POLY_BFLOAT16, POLY_FP8E4M3, POLY_FP8E5M2, POLY_FP8E4M3FNUZ, POLY_FP8E5M2FNUZ,
  };
  PolyDType bf16 = POLY_BFLOAT16, f32 = POLY_FLOAT32;
  PolyPatternMatcher *non_native = create_non_native_float_pats(non_native_dtypes, 5, true);
  PolyNamedRule hip_rules[] = {
      POLY_RULE(
          poly_upat_set_dtype(poly_upat_op(POLY_OP_WMMA, NULL, 0, "x"), &f32, 1),
          hip_fp8_wmma_bitcast
      ),
      POLY_RULE(poly_upat_set_dtype(poly_upat_cvar("x"), &bf16, 1), hip_bf16_const),
  };
  PolyPatternMatcher *hip =
      poly_pm_new_named(hip_rules, (int)(sizeof(hip_rules) / sizeof(hip_rules[0])));
  PolyPatternMatcher *complete = poly_pm_concat(non_native, hip);
  poly_pm_destroy(non_native);
  poly_pm_destroy(hip);
  g_hip_renderer_extra =
      poly_pm_thread_cache(poly_pm_concat(c_wrapping_integer_matcher(), complete));
  poly_pm_destroy(complete);
  return g_hip_renderer_extra;
}

/* Render helpers */

/* Render INT64_MIN without spelling an out-of-range positive literal followed
 * by unary minus. */
static char *render_int64_const(int64_t v, char *buf, int cap) {
  if (v == INT64_MIN)
    snprintf(buf, cap, "(-9223372036854775807ll - 1ll)");
  else
    snprintf(buf, cap, "%lldll", (long long)v);
  return buf;
}

/* Render a float constant, dtype-aware. Pinned cstyle.py:40-43 renders half
 * constants through a larger float literal and explicitly casts to half. */
static char *render_float_const(double v, PolyDType dt, char *buf, int cap) {
  PolyDType scalar = dt;
  bool is_f64 = poly_dtype_eq(scalar, POLY_FLOAT64);
  bool is_f16 = poly_dtype_eq(scalar, POLY_FLOAT16);
  char literal[96];
  if (isinf(v)) {
    if (is_f64)
      snprintf(buf, cap, v > 0 ? "__builtin_inf()" : "(-__builtin_inf())");
    else if (is_f16)
      snprintf(buf, cap, v > 0 ? "((__fp16)(__builtin_inff()))" : "((__fp16)(-__builtin_inff()))");
    else
      snprintf(buf, cap, v > 0 ? "__builtin_inff()" : "(-__builtin_inff())");
    return buf;
  }
  if (isnan(v)) {
    if (is_f64)
      snprintf(buf, cap, "__builtin_nan(\"\")");
    else if (is_f16)
      snprintf(buf, cap, "((__fp16)(__builtin_nanf(\"\")))");
    else
      snprintf(buf, cap, "__builtin_nanf(\"\")");
    return buf;
  }
  if (is_f64) {
    /* Full precision double literal: enough digits to round-trip, no suffix. */
    snprintf(buf, cap, "%.17g", v);
    if (!strchr(buf, '.') && !strchr(buf, 'e') && !strchr(buf, 'E')) {
      int len = (int)strlen(buf);
      if (len + 2 < cap) {
        buf[len] = '.';
        buf[len + 1] = '0';
        buf[len + 2] = '\0';
      }
    }
    return buf;
  }
  if (is_f16) {
    /* A double round-trip literal is harmlessly rounded to f32 by the suffix,
     * then to f16 by the explicit cast, matching tinygrad's emitted C type
     * boundary without pre-rounding the argument in the renderer. */
    snprintf(literal, sizeof(literal), "%.17g", v);
    if (!strchr(literal, '.') && !strchr(literal, 'e') && !strchr(literal, 'E')) {
      int len = (int)strlen(literal);
      if (len + 2 < (int)sizeof(literal)) {
        literal[len] = '.';
        literal[len + 1] = '0';
        literal[len + 2] = '\0';
      }
    }
    snprintf(buf, cap, "((__fp16)(%sf))", literal);
    return buf;
  }
  /* Float32: truncate to float32, add the 'f' suffix. */
  snprintf(literal, sizeof(literal), "%.9g", (double)(float)v);
  if (!strchr(literal, '.') && !strchr(literal, 'e') && !strchr(literal, 'E')) {
    int len = (int)strlen(literal);
    if (len + 2 < (int)sizeof(literal)) {
      literal[len] = '.';
      literal[len + 1] = '0';
      literal[len + 2] = '\0';
    }
  }
  int len = (int)strlen(literal);
  if (len + 1 < cap) {
    snprintf(buf, cap, "%sf", literal);
  }
  return buf;
}

/* Current tinygrad renderer/cstyle.py:26-47 renders both a direct CONST and
 * CAST(strong, CONST(weak/bool)) from the value using the destination dtype.
 * Return one owned scalar literal so the CONST and CAST paths cannot drift. */
static char *render_const_literal(PolyUOp *c, PolyDType dtype, bool vector_bool) {
  if (!c || c->op != POLY_OP_CONST) return NULL;
  PolyDType scalar = dtype;
  char val[192];
  if (poly_dtype_eq(scalar, POLY_BFLOAT16)) {
    /* BF16 registers use raw unsigned-short storage, including accumulator
     * initializers and vector constants. A numeric C cast would corrupt bits. */
    double value = c->arg.kind == POLY_ARG_FLOAT  ? c->arg.f
                   : c->arg.kind == POLY_ARG_BOOL ? c->arg.b
                                                  : poly_arg_integer_to_double(c->arg);
    snprintf(val, sizeof(val), "((unsigned short)0x%04xu)", poly_float_to_bf16((float)value));
  } else if (poly_dtype_is_float(scalar)) {
    render_float_const(c->arg.f, scalar, val, sizeof(val));
  } else if (poly_dtype_is_bool(scalar)) {
    snprintf(val, sizeof(val), "%d", c->arg.b ? (vector_bool ? -1 : 1) : 0);
  } else if (poly_dtype_eq(scalar, POLY_INT64)) {
    if (c->arg.kind == POLY_ARG_BIGINT) {
      char *decimal = poly_arg_integer_to_decimal(c->arg);
      if (!decimal) return NULL;
      size_t n = strlen(decimal) + 3;
      char *ret = malloc(n);
      if (ret) snprintf(ret, n, "%sll", decimal);
      free(decimal);
      return ret;
    }
    render_int64_const(c->arg.i, val, sizeof(val));
  } else if (poly_dtype_eq(scalar, POLY_UINT64)) {
    snprintf(val, sizeof(val), "%lluull", (unsigned long long)poly_arg_integer_to_u64_mod(c->arg));
  } else if (poly_dtype_eq(scalar, POLY_UINT32)) {
    snprintf(val, sizeof(val), "%uu", (unsigned)(uint32_t)poly_arg_integer_to_u64_mod(c->arg));
  } else if (poly_dtype_eq(scalar, POLY_UINT8) || poly_dtype_eq(scalar, POLY_UINT16)) {
    const char *type = scalar.name;
    snprintf(
        val, sizeof(val), "((%s)(%uu))", type,
        (unsigned)(uint32_t)poly_arg_integer_to_u64_mod(c->arg)
    );
  } else if (poly_dtype_eq(scalar, POLY_INT8) || poly_dtype_eq(scalar, POLY_INT16)) {
    const char *type = scalar.name;
    if (c->arg.kind == POLY_ARG_BIGINT) {
      char *decimal = poly_arg_integer_to_decimal(c->arg);
      if (!decimal) return NULL;
      size_t n = strlen(type) + strlen(decimal) + 7;
      char *ret = malloc(n);
      if (ret) snprintf(ret, n, "((%s)(%s))", type, decimal);
      free(decimal);
      return ret;
    }
    snprintf(val, sizeof(val), "((%s)(%lld))", type, (long long)c->arg.i);
  } else if (c->arg.kind == POLY_ARG_BIGINT) {
    return poly_arg_integer_to_decimal(c->arg);
  } else {
    snprintf(val, sizeof(val), "%lld", (long long)c->arg.i);
  }
  return strdup(val);
}

char *poly_render_flatten_operand(const PolyUOp *alu, int index, const char *expr) {
  if (!expr || expr[0] != '(' || alu->src[index]->op != alu->op) return NULL;
  /* PG-DIV-084: a*(b*c) can be finite when (a*b)*c overflows. Left
   * children already group correctly by the target languages' associativity. */
  if (alu->op == POLY_OP_ADD || alu->op == POLY_OP_MUL) {
    if (index == 1 && poly_dtype_is_float(alu->dtype)) return NULL;
  } else if (alu->op != POLY_OP_XOR && alu->op != POLY_OP_OR && alu->op != POLY_OP_AND) {
    return NULL;
  }

  /* As in tinygrad.helpers.strip_parens, the pair must enclose the entire operand. */
  size_t len = strlen(expr);
  if (len < 2 || expr[len - 1] != ')') return NULL;
  int depth = 0;
  for (size_t i = 1; i + 1 < len; i++) {
    if (expr[i] == '(')
      depth++;
    else if (expr[i] == ')' && --depth < 0)
      return NULL;
  }
  if (depth != 0) return NULL;
  char *stripped = malloc(len - 1);
  if (!stripped) return NULL;
  memcpy(stripped, expr + 1, len - 2);
  stripped[len - 2] = '\0';
  return stripped;
}

bool poly_render_alu_needs_temp(const PolyUOp *alu, const char *expr) {
  /* Right-associated chains now retain their parentheses. Clang defaults
   * to 256 levels. Reserve space for the enclosing store, casts and loops.
   * Check actual nesting so wide, shallow expressions stay inline. */
  enum { MAX_DEPTH = 224 };
  if ((alu->op != POLY_OP_ADD && alu->op != POLY_OP_MUL) || strlen(expr) < 2 * MAX_DEPTH ||
      !poly_dtype_is_float(alu->dtype))
    return false;
  int depth = 0;
  for (const char *c = expr; *c; c++) {
    if (*c == '(' && ++depth == MAX_DEPTH) return true;
    if (*c == ')') depth--;
  }
  return false;
}

/* Tinygrad 2026-08-22/a9069c177a9d CStyleLanguage._render_dtype receives
 * scalar DType and UOp.max_numel() as separate arguments. */
static bool render_is_bf16(PolyDType dt) {
  PolyDType s = dt;
  return s.priority == POLY_BFLOAT16.priority && s.bitsize == 16;
}

static const char *scalar_ctype(PolyDType dt) {
  return render_is_bf16(dt) ? "unsigned short" : dt.name;
}

/* ClangRenderer._render_defines collects one typedef per dtype and width.
 * Include vector types introduced by the C renderer itself, e.g. comparison masks. */
static const char *render_ctype(StrMap *names, PolyDType dt, int lanes, bool memory) {
  if (lanes <= 1) return scalar_ctype(dt);
  CVector *v = names->vectors;
  while (v && !(v->lanes == lanes && poly_dtype_eq(v->dtype, dt)))
    v = v->next;
  if (!v) {
    v = calloc(1, sizeof(*v));
    if (!v) {
      names->failed = true;
      return "";
    }
    v->next = names->vectors;
    names->vectors = v;
    v->dtype = dt;
    v->lanes = lanes;
    int n = snprintf(v->name, sizeof(v->name), "v%s%d", dt.name, lanes);
    if (n < 0 || (size_t)n >= sizeof(v->name)) names->failed = true;
    for (char *p = v->name; *p; p++)
      if (*p == ' ') *p = '_';
  }
  if (!memory) return v->name;
  if (!v->memory[0]) snprintf(v->memory, sizeof(v->memory), "mem_%s", v->name);
  return v->memory;
}

static void render_memory_ctype(StrBuf *out, CVector *v) {
  /* Bool masks use int lanes, BF16 storage uses raw unsigned shorts. */
  PolyDType dt = poly_dtype_is_bool(v->dtype) ? POLY_INT32 : v->dtype;
  sb_printf(
      out, "  typedef %s %s __attribute__((vector_size(%d)));\n", scalar_ctype(dt), v->name,
      poly_dtype_itemsize(dt) * v->lanes
  );
  /* PG-DIV-042. Clang needs a named type for scalar-aligned memory casts.
   * GCC 11 needs alignment on a separate typedef from vector_size. */
  if (v->memory[0])
    sb_printf(
        out, "  typedef %s %s __attribute__((aligned(%d)));\n", v->name, v->memory,
        poly_dtype_itemsize(v->dtype)
    );
}

/* Tinygrad 2026-08-22/a9069c177a9d renderer/cstyle.py:187 render_type uses
 * UOp.max_numel(); DType never carries lanes. */
static int render_uop_lanes(PolyCtx *ctx, const PolyUOp *u) {
  if (!u) return 1;
  int64_t max_numel = poly_uop_max_numel(ctx, u);
  if (max_numel > 1 && max_numel <= INT_MAX) return (int)max_numel;
  return 1;
}

static bool c_lane_const(PolyUOp *u, int64_t *value) {
  /* Late codegen represents typed lane indices as CAST(int, CONST(weakint)). */
  if (u->op == POLY_OP_CAST && u->n_src == 1 && poly_dtype_eq(u->dtype, POLY_INT32)) u = u->src[0];
  return poly_uop_const_i64(u, value) == 0;
}

static bool c_lane_slice(PolyUOp *addr) {
  if (!addr || addr->op != POLY_OP_SHRINK || addr->n_src != 3) return false;
  PolyUOp *buf = addr->src[0];
  int64_t width;
  return buf->op == POLY_OP_PARAM && buf->arg.kind == POLY_ARG_PARAM && buf->arg.param &&
         buf->arg.param->addrspace == POLY_ADDR_GLOBAL && !buf->arg.param->volatile_ &&
         poly_dtype_eq(buf->dtype, POLY_FLOAT32) && poly_dtype_eq(addr->dtype, buf->dtype) &&
         c_lane_const(addr->src[2], &width) && width == 4;
}

/* Explicit vector memory operations block Clang's loop vectorizer. Scalar
 * accesses help mixed FP32/integer polynomials, but hurt simple arithmetic,
 * wider range reduction and GCC. Select the compiler at kernel compile time. */
static const char lane_guard[] = "#if defined(__clang__) && defined(__AVX2__)\n";

static bool c_scalar_lane_memory(PolyCtx *ctx, PolyUOp **uops, int n) {
  bool load = false, store = false, convert = false;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = uops[i];
    if (u->op == POLY_OP_IF || u->op == POLY_OP_CUSTOM || u->op == POLY_OP_CUSTOMI ||
        (u->op != POLY_OP_CONST && u->dtype.bitsize > 32))
      return false;
    if (u->op == POLY_OP_CAST && u->n_src == 1 && u->dtype.bitsize == 32 &&
        u->src[0]->dtype.bitsize == 32 &&
        (poly_dtype_is_float(u->src[0]->dtype) != poly_dtype_is_float(u->dtype)))
      convert = true;
    if (u->op == POLY_OP_STORE) {
      if (store || u->n_src != 2 || !c_lane_slice(u->src[0])) return false;
      PolyUOp *value = u->src[1];
      if (value->op != POLY_OP_STACK || value->n_src != 4) return false;
      for (int j = 0; j < 4; j++)
        if (render_uop_lanes(ctx, value->src[j]) != 1) return false;
      store = true;
    }
    if (u->op == POLY_OP_LOAD) {
      if (u->n_src != 1) return false;
      if (u->src[0]->op == POLY_OP_SHRINK) {
        if (!c_lane_slice(u->src[0]) || !poly_dtype_eq(u->dtype, POLY_FLOAT32)) return false;
        load = true;
      } else if (render_uop_lanes(ctx, u) != 1)
        return false;
    }
    for (int j = 0; j < u->n_src; j++) {
      PolyUOp *src = u->src[j];
      if (src->op != POLY_OP_LOAD || src->n_src != 1 || src->src[0]->op != POLY_OP_SHRINK) continue;
      if (u->op != POLY_OP_INDEX || u->n_src != 2 || j != 0) return false;
      int64_t lane;
      if (!c_lane_const(u->src[1], &lane) || lane < 0 || lane >= 4) return false;
    }
  }
  return store && load && convert;
}

/* Render an ALU expression.
 * For vec4 types, GCC vector extensions handle +, -, *, /, <<, >>, &, |, ^,
 * <, !=, == natively. WHERE/MAX need special handling. */
static char *render_alu(
    StrMap *names,
    bool *use_rem64,
    PolyCtx *ctx,
    PolyUOp *u,
    int lanes,
    const char *s0,
    const char *s1,
    const char *s2
) {
  PolyOps op = u->op;
  PolyDType dtype = u->dtype;
  bool is_vec = lanes > 1;
  PolyDType sdt = dtype;
  switch (op) {
  /* unary */
  case POLY_OP_NEG:
    /* Pinned CStyleLanguage.code_for_op renders every NEG as arithmetic -x
     * (renderer/cstyle.py:128-130). Assignment to bool normalizes the result. */
    return poly_strfmt("(-%s)", s0); /* works on vectors */
  case POLY_OP_SQRT:
    if (is_vec) {
      /* Vec SQRT: per-element via initializer (no vec builtin) */
      const char *vt = render_ctype(names, dtype, lanes, false);
      const char *fn = poly_dtype_eq(sdt, POLY_FLOAT64) ? "__builtin_sqrt" : "__builtin_sqrtf";
      return poly_strfmt(
          "((%s){%s(%s[0]),%s(%s[1]),%s(%s[2]),%s(%s[3])})", vt, fn, s0, fn, s0, fn, s0, fn, s0
      );
    } else {
      return poly_strfmt(
          poly_dtype_eq(sdt, POLY_FLOAT64) ? "__builtin_sqrt(%s)" : "__builtin_sqrtf(%s)", s0
      );
    }
  case POLY_OP_TRUNC:
    return poly_strfmt(
        poly_dtype_eq(sdt, POLY_FLOAT64) ? "__builtin_trunc(%s)" : "__builtin_truncf(%s)", s0
    );
  case POLY_OP_EXP2:
    return poly_strfmt(poly_dtype_eq(sdt, POLY_FLOAT64) ? "exp2(%s)" : "exp2f(%s)", s0);
  case POLY_OP_LOG2:
    return poly_strfmt(poly_dtype_eq(sdt, POLY_FLOAT64) ? "log2(%s)" : "log2f(%s)", s0);
  case POLY_OP_SIN:
    return poly_strfmt(poly_dtype_eq(sdt, POLY_FLOAT64) ? "sin(%s)" : "sinf(%s)", s0);
  case POLY_OP_RECIPROCAL:
    if (is_vec) {
      /* Vec RECIPROCAL: (type){1.0f,...} / x */
      const char *vt = render_ctype(names, dtype, lanes, false);
      return poly_strfmt("((%s){1.0f,1.0f,1.0f,1.0f}/%s)", vt, s0);
    } else {
      return poly_strfmt("(1/%s)", s0);
    }
  /* binary — +, -, *, /, <<, >>, &, |, ^, <, !=, == all work on GCC vectors */
  case POLY_OP_ADD:
    return poly_strfmt("(%s+%s)", s0, s1);
  case POLY_OP_SUB:
    return poly_strfmt("(%s-%s)", s0, s1);
  case POLY_OP_MUL:
    return poly_strfmt("(%s*%s)", s0, s1);
  case POLY_OP_FDIV:
    return poly_strfmt("(%s/%s)", s0, s1);
  case POLY_OP_IDIV:
  case POLY_OP_MOD: {
    bool rem = u->op == POLY_OP_MOD;
    char opchar = rem ? '%' : '/';
    bool zero = !is_vec && poly_uop_integer_may_equal(ctx, u->src[1], 0);
    bool wrap = !is_vec && dtype.bitsize >= 32 && poly_uop_division_may_overflow(ctx, u);
    if (zero && wrap) {
      if (dtype.bitsize == 64) {
        if (rem) {
          *use_rem64 = true;
          return poly_strfmt("pg_rem64(%s,%s)", s0, s1);
        }
        return poly_strfmt("(%s==0?0:(%s==-1?(int64_t)(0ull-%s):(%s/%s)))", s1, s1, s0, s0, s1);
      }
      /* For b in {-1,0}, b is a mask. Unsigned subtraction wraps MIN. */
      if (rem) return poly_strfmt("(((unsigned)%s+1<2)?(%s&~%s):(%s%%%s))", s1, s0, s1, s0, s1);
      return poly_strfmt("(((unsigned)%s+1<2)?(int)(0u-(%s&%s)):(%s/%s))", s1, s0, s1, s0, s1);
    }
    if (zero) return poly_strfmt("(%s==0?%s:(%s%c%s))", s1, rem ? s0 : "0", s0, opchar, s1);
    if (wrap) {
      if (rem) return poly_strfmt("(%s==-1?0:(%s%%%s))", s1, s0, s1);
      return poly_strfmt(
          "(%s==-1?(%s)(0ull-%s):(%s/%s))", s1, render_ctype(names, dtype, lanes, false), s0, s0, s1
      );
    }
    return poly_strfmt("(%s%c%s)", s0, opchar, s1);
  }
  case POLY_OP_SHL:
    return poly_strfmt("(%s<<%s)", s0, s1);
  case POLY_OP_SHR:
    return poly_strfmt("(%s>>%s)", s0, s1);
  case POLY_OP_AND:
    return poly_strfmt("(%s&%s)", s0, s1);
  case POLY_OP_OR:
    return poly_strfmt("(%s|%s)", s0, s1);
  case POLY_OP_XOR:
    return poly_strfmt("(%s^%s)", s0, s1);
  case POLY_OP_CMPLT:
    return poly_strfmt("(%s<%s)", s0, s1);
  case POLY_OP_CMPNE:
    return poly_strfmt("(%s!=%s)", s0, s1);
  case POLY_OP_CMPEQ:
    return poly_strfmt("(%s==%s)", s0, s1);
  case POLY_OP_MAX:
    if (is_vec) {
      /* vec MAX: bitwise select using comparison mask.
       * GCC vec comparison returns -1 (all bits set) or 0 per lane. */
      PolyDType idt = poly_dtype_is_float(sdt) ? POLY_INT32 : sdt;
      const char *int_type = render_ctype(names, idt, lanes, false);
      const char *dst_type = render_ctype(names, dtype, lanes, false);
      return poly_strfmt(
          "((%s)(((%s)(%s>%s) & (%s)%s) | (~(%s)(%s>%s) & (%s)%s)))", dst_type, int_type, s0, s1,
          int_type, s0, int_type, s0, s1, int_type, s1
      );
    } else {
      return poly_strfmt("((%s>%s)?%s:%s)", s0, s1, s0, s1);
    }
  case POLY_OP_POW:
    return poly_strfmt(poly_dtype_eq(sdt, POLY_FLOAT64) ? "pow(%s, %s)" : "powf(%s, %s)", s0, s1);
  /* ternary */
  case POLY_OP_WHERE:
    if (is_vec) {
      /* vec WHERE(mask, a, b): bitwise select.
       * mask is int-typed (from CMPLT: -1 or 0 per lane). */
      PolyDType idt = poly_dtype_is_float(sdt) ? POLY_INT32 : sdt;
      const char *int_type = render_ctype(names, idt, lanes, false);
      const char *dst_type = render_ctype(names, dtype, lanes, false);
      return poly_strfmt(
          "((%s)((%s & (%s)%s) | (~%s & (%s)%s)))", dst_type, s0, int_type, s1, s0, int_type, s2
      );
    } else {
      return poly_strfmt("(%s?%s:%s)", s0, s1, s2);
    }
  case POLY_OP_MULACC:
    return poly_strfmt("((%s*%s)+%s)", s0, s1, s2);
  default:
    return NULL;
  }
}

static int range_slot(PolyUOp **ranges, int *n_ranges, PolyUOp *r, bool create) {
  if (!r) return -1;
  for (int i = 0; i < *n_ranges; i++) {
    if (ranges[i] == r) return i;
  }
  if (!create || *n_ranges >= 128) return -1;
  ranges[*n_ranges] = r;
  (*n_ranges)++;
  return *n_ranges - 1;
}

/* Pinned cstyle.py base_rewrite formats CUSTOM/CUSTOMI with positional source
 * expressions. Reject malformed fields rather than emitting a zero value. */
char *poly_render_custom(const PolyUOp *u, const char *const *sources) {
  if (!u) return NULL;
  if (u->arg.kind != POLY_ARG_STRING || !u->arg.str) return NULL;
  StrBuf out;
  sb_init(&out);
  int automatic = 0, mode = 0;
  const char *p = u->arg.str;
  while (*p) {
    if ((*p == '{' || *p == '}') && p[1] == *p) {
      sb_printf(&out, "%c", *p);
      p += 2;
    } else if (*p == '{') {
      p++;
      int slot = 0;
      if (*p == '}') {
        if (mode == 2) goto invalid;
        mode = 1;
        slot = automatic++;
      } else {
        if (mode == 1 || *p < '0' || *p > '9') goto invalid;
        mode = 2;
        while (*p >= '0' && *p <= '9') {
          if (slot > INT_MAX / 10 || (slot == INT_MAX / 10 && *p - '0' > INT_MAX % 10))
            goto invalid;
          slot = slot * 10 + *p++ - '0';
        }
      }
      if (*p++ != '}' || !sources || slot >= u->n_src) goto invalid;
      const char *source = sources[slot];
      if (!source) goto invalid;
      sb_puts(&out, source);
    } else if (*p == '}') {
      goto invalid;
    } else {
      sb_printf(&out, "%c", *p++);
    }
  }
  return out.buf;
invalid:
  free(out.buf);
  return NULL;
}

static char *render_custom(const PolyUOp *u, StrMap *names) {
  const char **sources = u->n_src ? malloc((size_t)u->n_src * sizeof(*sources)) : NULL;
  if (u->n_src && !sources) return NULL;
  for (int i = 0; i < u->n_src; i++)
    sources[i] = smap_get(names, u->src[i]);
  char *result = poly_render_custom(u, sources);
  free(sources);
  return result;
}

/* Count source occurrences, including repeated edges from one consumer. */
int *poly_render_child_counts(PolyUOp **uops, int n) {
  PolyMap *map = poly_map_new((size_t)(n > 0 ? n * 2 : 16));
  int *indices = malloc((size_t)(n > 0 ? n : 1) * sizeof(*indices));
  int *counts = calloc((size_t)(n > 0 ? n : 1), sizeof(*counts));
  if (!indices || !counts) {
    free(indices);
    free(counts);
    poly_map_destroy(map);
    return NULL;
  }
  for (int i = 0; i < n; i++) {
    indices[i] = i;
    poly_map_set(map, poly_ptr_hash(uops[i]), uops[i], &indices[i], poly_ptr_eq);
  }
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < uops[i]->n_src; j++) {
      int *index = poly_map_get(map, poly_ptr_hash(uops[i]->src[j]), uops[i]->src[j], poly_ptr_eq);
      if (index) counts[*index]++;
    }
  }
  free(indices);
  poly_map_destroy(map);
  return counts;
}

/* C Renderer */

bool poly_render_param_name(PolyCtx *ctx, PolyUOp *uop, char *out, size_t out_size) {
  int64_t slot = poly_program_buffer_slot(uop);
  int rank = poly_uop_ndim(ctx, uop);
  if (slot < 0 || !out_size) return false;
  /* Pinned CStyleLanguage qualifies slots by shape. Sparse buffer slots may
   * overlap the late-numbered scalar slots; this must not alter the call ABI. */
  /* Raw renderer callers may omit shape sources. Keep their buffer namespace
   * distinct from scalar parameters too. Compiled programs carry shapes. */
  bool scalar = uop->arg.kind == POLY_ARG_PARAM && uop->arg.param &&
                uop->arg.param->addrspace == POLY_ADDR_ALU;
  int n = snprintf(out, out_size, "data%lld_%s", (long long)slot, rank < 0 && !scalar ? "buf" : "");
  if (n < 0 || (size_t)n >= out_size) return false;
  size_t used = (size_t)n;
  for (int i = 0; i < rank; i++) {
    PolyUOp *dim = poly_uop_shape_dim(ctx, uop, i);
    int64_t extent;
    if (!dim || poly_uop_const_i64(dim, &extent) != 0 || extent < 0) return false;
    n = snprintf(out + used, out_size - used, "%s%lld", i ? "_" : "", (long long)extent);
    if (n < 0 || (size_t)n >= out_size - used) return false;
    used += (size_t)n;
  }
  return true;
}

typedef struct {
  char type[256];
  char name[1024];
  int order; /* compact C runtime args[] position */
  int sort_key; /* numbered PARAM slot */
  bool is_alu;
  bool runtime_core_id; /* tinygrad CPU THREAD runtime variable */
} RenderParam;

/* C promotes __fp16 to float for scalar arithmetic. Keep the original load
 * for bitcasts, copies and any other use that observes the stored bits. */
static bool c_float_lanes(PolyUOp *u) {
  if (u->op == POLY_OP_CAST) return poly_dtype_eq(u->dtype, POLY_FLOAT32);
  return u->dtype.bitsize == 16 && (u->op == POLY_OP_ADD || u->op == POLY_OP_SUB ||
                                    u->op == POLY_OP_MUL || u->op == POLY_OP_FDIV);
}

static char *c_promoted_lane(StrMap *names, PolyMap *promote, PolyUOp *u, int i) {
  if (!promote || !c_float_lanes(u)) return NULL;
  PolyUOp *x = u->src[i];
  PolyUOp *load = x->op == POLY_OP_INDEX && x->n_src == 2 ? x->src[0] : NULL;
  if (!load || poly_map_get(promote, poly_ptr_hash(load), load, poly_ptr_eq) != load) return NULL;
  return poly_strfmt("(f%s[%s])", smap_get(names, load), smap_get(names, x->src[1]));
}

char *poly_render_c(PolyCtx *ctx, PolyUOp **uops, int n, const char *fn_name) {
  if (!ctx || n < 0 || (n && !uops)) return NULL;
  /* Raw BF16 storage is not a C arithmetic type. All arithmetic and numeric
   * casts must have passed through the Clang BF16 lowering before rendering. */
  for (int i = 0; i < n; i++) {
    PolyUOp *u = uops[i];
    if (u->op != POLY_OP_CAST && !poly_opset_has(POLY_GROUP_ALU, u->op)) continue;
    /* CAST of a weak/bool scalar literal is encoded by render_const_literal,
     * not emitted as a numeric C cast of raw BF16 storage. */
    if (u->op == POLY_OP_CAST && u->n_src == 1 && u->src[0]->op == POLY_OP_CONST &&
        (poly_dtype_is_weak(u->src[0]->dtype) || poly_dtype_is_bool(u->src[0]->dtype)) &&
        render_uop_lanes(ctx, u) == 1)
      continue;
    bool bf16 = render_is_bf16(u->dtype);
    for (int j = 0; j < u->n_src; j++)
      bf16 |= render_is_bf16(u->src[j]->dtype);
    if (bf16) {
      fprintf(stderr, "polygrad: C renderer received unlowered BF16 %s\n", poly_op_name(u->op));
      return NULL;
    }
  }
  StrBuf decls; /* variable declarations at function scope */
  StrBuf body; /* function body with assignments */
  sb_init(&decls);
  sb_init(&body);

  StrMap names;
  smap_init(&names, n);

  /* Tinygrad 2026-08-22/a9069c177a9d cstyle.py:194,232-237 counts direct
   * consumers, then inlines single-consumer expressions unless EXPAND_SSA.
   */
  int *child_count = poly_render_child_counts(uops, n);
  RenderParam *params = NULL;
  PolyMap *promote = NULL;
  int param_capacity = 0;
  if (!child_count) goto fail;
  bool bitcast = false, use_rem64 = false;
  for (int i = 0; i < n; i++) {
    PolyUOp *u = uops[i];
    if (u->op == POLY_OP_PARAM) param_capacity++;
    if (u->op == POLY_OP_BITCAST && u->dtype.bitsize == 32) bitcast = true;
    if (u->n_src != 2 && u->op != POLY_OP_CAST) continue;
    /* A widened half square needs at most 22 bits. Name it only when
     * added directly to a register accumulator. This shortens Clang's
     * dependency chain without inhibiting FMA in the summand itself. */
    if (u->op == POLY_OP_ADD && poly_dtype_eq(u->dtype, POLY_FLOAT32)) {
      int j = u->src[0]->op == POLY_OP_LOAD ? 0 : 1;
      PolyUOp *acc = u->src[j], *sq = u->src[1 - j];
      PolyUOp *x = sq->op == POLY_OP_MUL && sq->src[0] == sq->src[1] ? sq->src[0] : NULL;
      PolyAddrSpace space;
      if (x && x->op == POLY_OP_CAST && poly_dtype_eq(x->dtype, POLY_FLOAT32) &&
          x->src[0]->op == POLY_OP_LOAD && poly_dtype_eq(x->src[0]->dtype, POLY_FLOAT16) &&
          acc->op == POLY_OP_LOAD && poly_uop_addrspace(acc->src[0], &space) &&
          space == POLY_ADDR_REG) {
        if (!promote && !(promote = poly_map_new(16))) goto fail;
        poly_map_set(promote, poly_ptr_hash(sq), sq, sq, poly_ptr_eq);
      }
    }
    bool cmp = poly_opset_has(POLY_GROUP_COMPARISON, u->op);
    if (!cmp && !c_float_lanes(u)) continue;
    for (int j = 0; j < u->n_src; j++) {
      PolyUOp *x = u->src[j];
      if (x->op != POLY_OP_INDEX || x->n_src != 2 || x->src[0]->op != POLY_OP_LOAD ||
          !poly_dtype_eq(x->dtype, POLY_FLOAT16))
        continue;
      PolyUOp *load = x->src[0];
      if (render_uop_lanes(ctx, load) <= 1) continue;
      if (!promote && !(promote = poly_map_new(16))) goto fail;
      /* Mixed scalar comparisons and vector arithmetic duplicate conversions
       * on Clang 14. A comparison takes precedence regardless of use order. */
      uint32_t hash = poly_ptr_hash(load);
      if (cmp || !poly_map_get(promote, hash, load, poly_ptr_eq))
        poly_map_set(promote, hash, load, cmp ? u : load, poly_ptr_eq);
    }
  }
  /* Match CStyleLanguage's parameter dict without allocating by kernel size. */
  params = calloc((size_t)param_capacity, sizeof(*params));
  if (param_capacity && !params) goto fail;
  bool expand_ssa = poly_getenv_flag("EXPAND_SSA") || poly_getenv_flag("POLY_EXPAND_SSA");
  bool lane_memory = bitcast && c_scalar_lane_memory(ctx, uops, n);
  int n_dots = 0;

  /* function parameter entries: (type_str, name_str, sort_key) */
  int n_params = 0;
  int n_buffer_params = 0;

  /* prefix counters */
  int c_val = 0, c_alu = 0, c_cast = 0;
  int depth = 1;

  /* Range liveness tracking: emit END only after last non-END use. */
  PolyUOp *live_ranges[128];
  int live_remaining[128];
  int n_live_ranges = 0;
  memset(live_ranges, 0, sizeof(live_ranges));
  memset(live_remaining, 0, sizeof(live_remaining));

  PolyUOp *open_ranges[128];
  int n_open_ranges = 0;
  memset(open_ranges, 0, sizeof(open_ranges));

  for (int i = 0; i < n; i++) {
    PolyUOp *u = uops[i];
    if (u->op == POLY_OP_RANGE) (void)range_slot(live_ranges, &n_live_ranges, u, true);
    if (u->op == POLY_OP_END) continue;
    for (int j = 0; j < u->n_src; j++) {
      if (u->src[j] && u->src[j]->op == POLY_OP_RANGE) {
        int ri = range_slot(live_ranges, &n_live_ranges, u->src[j], true);
        if (ri >= 0) live_remaining[ri]++;
      }
    }
  }

  for (int i = 0; i < n; i++) {
    if (names.failed) goto fail;
    PolyUOp *u = uops[i];

    /* --- SINK: skip ------------------------------------------------- */
    if (u->op == POLY_OP_SINK || u->op == POLY_OP_NOOP || u->op == POLY_OP_GROUP) continue;

    if (u->op != POLY_OP_END) {
      for (int j = 0; j < u->n_src; j++) {
        if (u->src[j] && u->src[j]->op == POLY_OP_RANGE) {
          int ri = range_slot(live_ranges, &n_live_ranges, u->src[j], false);
          if (ri >= 0 && live_remaining[ri] > 0) live_remaining[ri]--;
        }
      }
    }

    /* ParamArg.addrspace selects pointer storage or an ALU scalar, as in
     * current tinygrad cstyle.py:151-155,207-211. */
    if (u->op == POLY_OP_PARAM) {
      int64_t slot = poly_program_buffer_slot(u);
      if (slot < 0) goto fail;
      bool is_alu = poly_uop_is_alu_param(u);
      char name[1024];
      if (!poly_render_param_name(ctx, u, name, sizeof(name))) goto fail;
      smap_set(&names, u, strdup(name));

      PolyDType base = u->dtype;
      const char *base_type = scalar_ctype(base);
      snprintf(
          params[n_params].type, sizeof(params[n_params].type),
          is_alu ? "const %s" : "%s* restrict", base_type
      );
      snprintf(params[n_params].name, sizeof(params[n_params].name), "%s", name);
      params[n_params].sort_key = (int)slot;
      params[n_params].is_alu = is_alu;
      const char *expr = poly_uop_expr(u);
      params[n_params].runtime_core_id = is_alu && expr && strcmp(expr, "core_id") == 0;
      params[n_params].order = -1;
      if (!is_alu) n_buffer_params++;
      n_params++;
      continue;
    }

    /* --- CONST: inline literal -------------------------------------- */
    if (u->op == POLY_OP_CONST) {
      PolyDType sdt = u->dtype;
      /* Current cstyle render_type uses max_numel, so a shaped scalar CONST
       * broadcasts using its shape-derived register width. */
      int lanes = render_uop_lanes(ctx, u);
      char *literal = render_const_literal(u, sdt, lanes > 1);
      if (!literal) goto fail;
      if (lanes > 1) {
        const char *dtype_s = render_ctype(&names, u->dtype, lanes, false);
        StrBuf vexpr;
        sb_init(&vexpr);
        sb_printf(&vexpr, "((%s){", dtype_s);
        for (int j = 0; j < lanes; j++)
          sb_printf(&vexpr, "%s%s", j > 0 ? "," : "", literal);
        sb_puts(&vexpr, "})");
        smap_set(&names, u, vexpr.buf);
      } else {
        smap_set(&names, u, strdup(literal));
      }
      free(literal);
      continue;
    }

    /* --- STACK: current shaped register literal -------------------- */
    if (u->op == POLY_OP_STACK) {
      if (u->n_src == 1) {
        char *s = smap_get(&names, u->src[0]);
        smap_set(&names, u, strdup(s));
        continue;
      }
      const char *dtype_s = render_ctype(&names, u->dtype, render_uop_lanes(ctx, u), false);
      StrBuf vexpr;
      sb_init(&vexpr);
      sb_printf(&vexpr, "((%s){", dtype_s);
      /* Independent dot products can vectorize together before their stores.
       * Keep inline stores for GCC, where the temporaries increase spills. */
      bool dots = u->n_src > 1 && poly_dtype_eq(u->dtype, POLY_FLOAT32);
      if (u->n_src > 0) {
        for (int j = 0; j < u->n_src; j++) {
          if (j) sb_puts(&vexpr, ",");
          PolyUOp *x = u->src[j];
          dots = dots && x->op == POLY_OP_ADD && x->n_src == 2 && x->src[1]->op == POLY_OP_MUL &&
                 (x->src[0]->op == POLY_OP_ADD || x->src[0]->op == POLY_OP_MUL);
          sb_puts(&vexpr, smap_get(&names, x));
        }
      } else if (u->arg.kind == POLY_ARG_INT_TUPLE) {
        for (int j = 0; j < u->arg.int_tuple.n; j++) {
          if (j) sb_puts(&vexpr, ",");
          sb_printf(&vexpr, "%lld", (long long)u->arg.int_tuple.vals[j]);
        }
      }
      sb_puts(&vexpr, "})");
      if (dots) {
        char name[32];
        snprintf(name, sizeof(name), "dot%d", n_dots++);
        /* CC may be unset or a wrapper. Let the compiler that sees the
         * kernel choose, including the native driver's GCC fallback. */
        sb_printf(
            &decls,
            "#define %s_expr %s\n#ifdef __clang__\n  %s %s;\n"
            "#else\n#define %s %s_expr\n#endif\n",
            name, vexpr.buf, dtype_s, name, name, name
        );
        sb_printf(&body, "#ifdef __clang__\n%*s%s = %s_expr;\n#endif\n", depth * 2, "", name, name);
        free(vexpr.buf);
        smap_set(&names, u, strdup(name));
      } else {
        smap_set(&names, u, vexpr.buf); /* takes ownership */
      }
      continue;
    }

    /* --- INDEX: pointer arithmetic or vector lane extract ------------ */
    if (u->op == POLY_OP_INDEX) {
      char *buf_s = smap_get(&names, u->src[0]);
      char *idx_s = smap_get(&names, u->src[1]);
      StrBuf expr;
      sb_init(&expr);
      if (poly_is_program_memory_base(u->src[0]))
        sb_printf(&expr, "(%s+%s)", buf_s, idx_s);
      else
        sb_printf(&expr, "(%s[%s])", buf_s, idx_s);
      smap_set(&names, u, expr.buf);
      continue;
    }

    /* --- SHRINK: late codegen memory slice -------------------------- */
    if (u->op == POLY_OP_SHRINK) {
      char *buf_s = smap_get(&names, u->src[0]);
      char *idx_s = smap_get(&names, u->src[1]);
      StrBuf expr;
      sb_init(&expr);
      sb_printf(&expr, "(%s+%s)", buf_s, idx_s);
      smap_set(&names, u, expr.buf);
      continue;
    }

    /* --- RANGE: for loop -------------------------------------------- */
    if (u->op == POLY_OP_RANGE) {
      char *range = poly_uop_range_str(u->arg);
      char *name = malloc(strlen(range) + 6);
      snprintf(name, strlen(range) + 6, "%cidx%s", poly_uop_axis_letter(u->arg), range);
      free(range);
      smap_set(&names, u, name);

      char *bound = smap_get(&names, u->src[0]);
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");
      sb_printf(&body, "for (int %s = 0; %s < %s; %s++) {\n", name, name, bound, name);
      depth++;
      if (n_open_ranges < 128) open_ranges[n_open_ranges++] = u;
      continue;
    }

    /* --- END / ENDIF: close brace ----------------------------------- */
    if (u->op == POLY_OP_END || u->op == POLY_OP_ENDIF) {
      if (u->op == POLY_OP_END && u->n_src > 1 && u->src[1]->op == POLY_OP_RANGE) {
        PolyUOp *want = u->src[1];
        int wi = range_slot(live_ranges, &n_live_ranges, want, false);
        if (wi >= 0 && live_remaining[wi] > 0) continue; /* too early */

        int pos = -1;
        for (int p = n_open_ranges - 1; p >= 0; p--) {
          if (open_ranges[p] == want) {
            pos = p;
            break;
          }
        }
        if (pos < 0) continue; /* duplicate/stale END */

        bool can_close = true;
        for (int p = n_open_ranges - 1; p >= pos; p--) {
          int oi = range_slot(live_ranges, &n_live_ranges, open_ranges[p], false);
          if (oi >= 0 && live_remaining[oi] > 0 && open_ranges[p] != want) {
            can_close = false;
            break;
          }
        }
        if (!can_close) continue;

        while (n_open_ranges > pos) {
          depth--;
          for (int d = 0; d < depth; d++)
            sb_puts(&body, "  ");
          sb_puts(&body, "}\n");
          n_open_ranges--;
        }
        continue;
      }

      /* Defensive: END with non-RANGE source is a structural violation.
       * Upstream invariant (rangeify/codegen) should prevent this.
       * Debug: abort loudly.  Release: skip silently as safety belt. */
      if (u->op == POLY_OP_END && u->n_src > 1 && u->src[1]->op != POLY_OP_RANGE) {
#ifndef NDEBUG
        fprintf(
            stderr,
            "polygrad: render_c: END node references non-RANGE source "
            "(op=%s) -- structural invariant violation\n",
            poly_op_name(u->src[1]->op)
        );
        assert(0 && "END source must be RANGE");
#endif
        continue;
      }

      depth--;
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");
      sb_puts(&body, "}\n");
      if (u->op == POLY_OP_END && n_open_ranges > 0) n_open_ranges--;
      continue;
    }

    /* Pinned tinygrad renderer/cstyle.py:13,161-164 renders final new-style
     * LOCAL BUFFER(dtype, CONST<int>(size), ParamArg(slot, LOCAL)) storage. */
    if (u->op == POLY_OP_BUFFER && poly_program_memory_is(u, POLY_ADDR_LOCAL)) {
      char name[32];
      snprintf(name, sizeof(name), "smem%lld", (long long)poly_program_buffer_slot(u));
      smap_set(&names, u, strdup(name));
      const char *dtype_s = scalar_ctype(poly_program_buffer_dtype(u));
      sb_printf(&decls, "  %s %s[%lld];\n", dtype_s, name, (long long)poly_program_buffer_size(u));
      continue;
    }

    /* --- register accumulator (float r0[1];) ------------------------ */
    if (u->op == POLY_OP_BUFFER && poly_program_memory_is(u, POLY_ADDR_REG)) {
      char name[32];
      snprintf(name, sizeof(name), "r%lld", (long long)poly_program_buffer_slot(u));
      smap_set(&names, u, strdup(name));

      /* Tinygrad CStyleLanguage.render_buffer emits scalar storage arrays;
       * UOp shape determines their length (renderer/cstyle.py:169-173). */
      PolyDType base = poly_program_buffer_dtype(u);
      int64_t reg_size = poly_program_buffer_size(u);
      const char *base_type = scalar_ctype(base);
      sb_printf(&decls, "  %s %s[%lld];\n", base_type, name, (long long)reg_size);
      continue;
    }

    /* --- AFTER: pass-through (use src[0]'s name) -------------------- */
    if (u->op == POLY_OP_AFTER) {
      /* Void AFTER carries ordering only, including an unused reduction. */
      if (poly_dtype_eq(u->dtype, POLY_VOID)) continue;
      char *src_name = smap_get(&names, u->src[0]);
      if (src_name) smap_set(&names, u, strdup(src_name));
      continue;
    }

    /* --- LOAD: dereference indexed pointer -------------------------- */
    if (u->op == POLY_OP_LOAD) {
      char name[32];
      snprintf(name, sizeof(name), "val%d", c_val++);
      smap_set(&names, u, strdup(name));

      char *bidx = smap_get(&names, u->src[0]);
      bool scalar = lane_memory && u->src[0]->op == POLY_OP_SHRINK;
      if (scalar) {
        sb_puts(&decls, lane_guard);
        sb_puts(&body, lane_guard);
        /* Snapshot the full input at LOAD, including for in-place shuffles. */
        sb_printf(&decls, "  float %s[4];\n", name);
        for (int j = 0; j < 4; j++) {
          for (int d = 0; d < depth; d++)
            sb_puts(&body, "  ");
          sb_printf(&body, "%s[%d] = %s[%d];\n", name, j, bidx, j);
        }
        sb_puts(&decls, "#else\n");
        sb_puts(&body, "#else\n");
      }
      int lanes = render_uop_lanes(ctx, u);
      const char *dtype_s = render_ctype(&names, u->dtype, lanes, false);
      sb_printf(&decls, "  %s %s;\n", dtype_s, name);
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");

      /* Pinned tinygrad final IR: LOAD(INDEX(buf, idx), alt, gate). */
      PolyUOp *idx_uop = poly_as_index(u->src[0]);
      bool is_lane_load =
          idx_uop && idx_uop->n_src >= 1 && !poly_is_program_memory_base(idx_uop->src[0]);
      if (!is_lane_load && lanes > 1) dtype_s = render_ctype(&names, u->dtype, lanes, true);
      PolyUOp *gate_uop =
          (u->n_src >= 3 && poly_dtype_is_bool(u->src[2]->dtype)) ? u->src[2] : NULL;
      if (gate_uop && u->n_src >= 2) {
        char *gate_s = smap_get(&names, gate_uop);
        char *alt_s = smap_get(&names, u->src[1]);
        if (is_lane_load) {
          sb_printf(&body, "%s = (%s?%s:%s);\n", name, gate_s, bidx, alt_s);
        } else if (lanes > 1) {
          sb_printf(&body, "if (%s) %s = ", gate_s, name);
          if (poly_as_memory_slice(u->src[0]))
            sb_printf(&body, "(*((%s*)(%s)))", dtype_s, bidx);
          else
            goto fail; /* No addressable vector slice: never invent zero lanes. */
          sb_printf(&body, "; else %s = %s;\n", name, alt_s);
        } else {
          sb_printf(&body, "%s = (%s?(*%s):%s);\n", name, gate_s, bidx, alt_s);
        }
      } else if (gate_uop) {
        char *gate_s = smap_get(&names, gate_uop);
        if (is_lane_load) {
          sb_printf(&body, "%s = (%s?%s:(%s)0);\n", name, gate_s, bidx, dtype_s);
        } else if (lanes > 1) {
          sb_printf(&body, "if (%s) %s = ", gate_s, name);
          if (poly_as_memory_slice(u->src[0]))
            sb_printf(&body, "(*((%s*)(%s)))", dtype_s, bidx);
          else
            goto fail; /* No addressable vector slice: never invent zero lanes. */
          sb_printf(&body, "; else memset(&%s, 0, sizeof(%s));\n", name, name);
        } else {
          sb_printf(&body, "%s = (%s?(*%s):(%s)0);\n", name, gate_s, bidx, dtype_s);
        }
      } else {
        if (is_lane_load) {
          sb_printf(&body, "%s = %s;\n", name, bidx);
        } else if (lanes > 1 && poly_as_memory_slice(u->src[0])) {
          sb_printf(&body, "%s = (*((%s*)(%s)));\n", name, dtype_s, bidx);
        } else {
          sb_printf(&body, "%s = (*%s);\n", name, bidx);
        }
      }
      if (promote && poly_map_get(promote, poly_ptr_hash(u), u, poly_ptr_eq) == u) {
        const char *ft = render_ctype(&names, POLY_FLOAT32, lanes, false);
        sb_printf(&decls, "  %s f%s;\n", ft, name);
        sb_printf(
            &body, "%*sf%s = __builtin_convertvector(%s, %s);\n", 2 * depth, "", name, name, ft
        );
      }
      if (scalar) {
        sb_puts(&decls, "#endif\n");
        sb_puts(&body, "#endif\n");
      }
      continue;
    }

    /* --- STORE: write to indexed pointer or accumulator ------------- */
    if (u->op == POLY_OP_STORE) {
      char *target = smap_get(&names, u->src[0]);
      char *val = smap_get(&names, u->src[1]);
      int lanes = render_uop_lanes(ctx, u->src[0]);
      /* CStyleLanguage.render_access uses the destination type/extent.
       * Unlike tinygrad's ext_vector_type, Clang permits implicit bitcasts
       * between our equal-size vector_size types. Require an explicit CAST
       * rather than silently storing integer bits into floating storage.
       * Scalar C assignments still perform ordinary numeric conversion. */
      if ((lanes > 1 || render_uop_lanes(ctx, u->src[1]) > 1) &&
          !poly_dtype_eq(u->src[0]->dtype, u->src[1]->dtype)) {
        fprintf(
            stderr,
            "polygrad: vector STORE dtype mismatch; cast the value to the destination dtype\n"
        );
        goto fail;
      }
      if (lane_memory) {
        sb_puts(&body, lane_guard);
        for (int j = 0; j < 4; j++) {
          for (int d = 0; d < depth; d++)
            sb_puts(&body, "  ");
          sb_printf(&body, "%s[%d] = %s;\n", target, j, smap_get(&names, u->src[1]->src[j]));
        }
        sb_puts(&body, "#else\n");
      }
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");
      /* Guard: STORE src[0] is always set by construction, but null-check
       * satisfies the analyzer's path-sensitive null-deref tracking. */
      if (u->src[0] && poly_program_memory_is(u->src[0], POLY_ADDR_LOCAL))
        sb_printf(&body, "%s = %s;\n", target, val);
      else if (poly_as_memory_slice(u->src[0]) &&
               (lanes > 1 || (u->src[0]->n_src > 0 &&
                              !poly_dtype_eq(u->src[0]->dtype, u->src[0]->src[0]->dtype)))) {
        const char *dtype_s = render_ctype(&names, u->src[0]->dtype, lanes, true);
        sb_printf(&body, "*((%s*)(%s)) = %s;\n", dtype_s, target, val);
      } else
        sb_printf(&body, "*%s = %s;\n", target, val);
      if (lane_memory) sb_puts(&body, "#endif\n");
      continue;
    }

    /* --- CAST: type conversion -------------------------------------- */
    if (u->op == POLY_OP_CAST) {
      /* Current CStyleLanguage._render always inlines CAST(CONST), and
       * base_rewrite formats the value using the strong destination dtype. */
      if (u->n_src == 1 && u->src[0] && u->src[0]->op == POLY_OP_CONST &&
          (poly_dtype_is_weak(u->src[0]->dtype) || poly_dtype_is_bool(u->src[0]->dtype)) &&
          render_uop_lanes(ctx, u) == 1) {
        char *literal = render_const_literal(u->src[0], u->dtype, false);
        if (!literal) goto fail;
        smap_set(&names, u, literal);
        continue;
      }
      char name[32];
      snprintf(name, sizeof(name), "cast%d", c_cast++);
      smap_set(&names, u, strdup(name));

      char *src_s = smap_get(&names, u->src[0]);
      int lanes = render_uop_lanes(ctx, u);
      int src_lanes = render_uop_lanes(ctx, u->src[0]);
      const char *dtype_s = render_ctype(&names, u->dtype, lanes, false);
      sb_printf(&decls, "  %s %s;\n", dtype_s, name);
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");

      /* Vector → vector CAST: __builtin_convertvector (tinygrad cstyle.py:24) */
      if (lanes > 1 && src_lanes > 1) {
        sb_printf(&body, "%s = __builtin_convertvector(%s, %s);\n", name, src_s, dtype_s);
      }
      /* Scalar → vector CAST (non-pointer): broadcast via initializer */
      else if (lanes > 1 && src_lanes <= 1) {
        const char *scalar_type = scalar_ctype(u->dtype);
        sb_printf(&body, "{ %s _sc = (%s)(%s); ", scalar_type, scalar_type, src_s);
        sb_printf(&body, "%s = (%s){", name, dtype_s);
        for (int vi = 0; vi < lanes; vi++)
          sb_printf(&body, "%s_sc", vi > 0 ? "," : "");
        sb_printf(&body, "}; }\n");
      }
      /* Vector → scalar: extract element 0, then cast */
      else if (lanes <= 1 && src_lanes > 1) {
        sb_printf(&body, "%s = (%s)((%s)[0]);\n", name, dtype_s, src_s);
      } else {
        char *lane = c_promoted_lane(&names, promote, u, 0);
        sb_printf(&body, "%s = (%s)(%s);\n", name, dtype_s, lane ? lane : src_s);
        free(lane);
      }
      continue;
    }

    /* --- BITCAST: reinterpret bits (union punning, C11-legal) ------- */
    if (u->op == POLY_OP_BITCAST) {
      char name[32];
      snprintf(name, sizeof(name), "cast%d", c_cast++);
      smap_set(&names, u, strdup(name));

      char *src_s = smap_get(&names, u->src[0]);
      int lanes = render_uop_lanes(ctx, u);
      int src_lanes = render_uop_lanes(ctx, u->src[0]);
      const char *src_type = render_ctype(&names, u->src[0]->dtype, src_lanes, false);
      const char *dst_type = render_ctype(&names, u->dtype, lanes, false);
      sb_printf(&decls, "  %s %s;\n", dst_type, name);
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");
      /* Vector → scalar bitcast: extract element 0, then reinterpret */
      if (lanes <= 1 && src_lanes > 1) {
        const char *elem_type = scalar_ctype(u->src[0]->dtype);
        sb_printf(
            &body, "{ %s _bc = (%s)[0]; memcpy(&%s, &_bc, sizeof(%s)); }\n", elem_type, src_s, name,
            name
        );
      } else {
        sb_printf(
            &body, "{ %s _bc = %s; memcpy(&%s, &_bc, sizeof(%s)); }\n", src_type, src_s, name, name
        );
      }
      continue;
    }

    if (u->op == POLY_OP_CUSTOM || u->op == POLY_OP_CUSTOMI) {
      char *expr = render_custom(u, &names);
      if (!expr) goto fail;
      if (u->op == POLY_OP_CUSTOMI) {
        smap_set(&names, u, expr);
      } else {
        for (int d = 0; d < depth; d++)
          sb_puts(&body, "  ");
        if (poly_dtype_eq(u->dtype, POLY_VOID)) {
          sb_printf(&body, "%s\n", expr);
        } else {
          char name[32];
          snprintf(name, sizeof(name), "alu%d", c_alu++);
          const char *dtype_s = render_ctype(&names, u->dtype, render_uop_lanes(ctx, u), false);
          sb_printf(&decls, "  %s %s;\n", dtype_s, name);
          sb_printf(&body, "%s = %s;\n", name, expr);
          smap_set(&names, u, strdup(name));
        }
        free(expr);
      }
      continue;
    }

    /* --- ALU ops: arithmetic expressions ---------------------------- */
    if (poly_opset_has(POLY_GROUP_ALU, u->op)) {
      char *stripped[3] = {NULL, NULL, NULL};
      const char *sources[3] = {"", "", ""};
      for (int j = 0; j < u->n_src && j < 3; j++) {
        const char *source = smap_get(&names, u->src[j]);
        stripped[j] = c_promoted_lane(&names, promote, u, j);
        if (!stripped[j]) stripped[j] = poly_render_flatten_operand(u, j, source);
        sources[j] = stripped[j] ? stripped[j] : source;
      }
      const char *s0 = sources[0], *s1 = sources[1], *s2 = sources[2];
      char *expr = render_alu(&names, &use_rem64, ctx, u, render_uop_lanes(ctx, u), s0, s1, s2);
      for (int j = 0; j < 3; j++)
        free(stripped[j]);
      if (!expr) goto fail;

      /* A guarded divide is also a conditional. Inlining nested guards
       * duplicates each operand at every level. */
      bool guarded = (u->op == POLY_OP_CDIV || u->op == POLY_OP_CMOD) && strchr(expr, '?');
      bool square = u->op == POLY_OP_MUL && u->src[0] == u->src[1] && promote &&
                    poly_map_get(promote, poly_ptr_hash(u), u, poly_ptr_eq);
      if (!guarded && !square && u->op != POLY_OP_WHERE && child_count[i] == 1 && !expand_ssa &&
          !poly_render_alu_needs_temp(u, expr)) {
        smap_set(&names, u, expr);
        continue;
      }

      char name[32];
      snprintf(name, sizeof(name), "alu%d", c_alu++);
      smap_set(&names, u, strdup(name));

      const char *dtype_s = render_ctype(&names, u->dtype, render_uop_lanes(ctx, u), false);
      sb_printf(&decls, "  %s %s;\n", dtype_s, name);
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");
      sb_printf(&body, "%s = %s;\n", name, expr);
      free(expr);
      continue;
    }

    /* --- IF: conditional -------------------------------------------- */
    if (u->op == POLY_OP_IF) {
      char *cond_s = smap_get(&names, u->src[0]);
      for (int d = 0; d < depth; d++)
        sb_puts(&body, "  ");
      sb_printf(&body, "if (%s) {\n", cond_s);
      depth++;
      continue;
    }
  }

  /* Debug: check depth balance */
  if (depth != 1) {
    int n_ranges = 0, n_ends = 0, n_ends_norange = 0;
    PolyUOp *range_ptrs[64];
    int64_t range_sizes[64];
    int range_end_count[64];
    for (int i = 0; i < n; i++) {
      if (uops[i]->op == POLY_OP_RANGE && n_ranges < 64) {
        range_ptrs[n_ranges] = uops[i];
        range_sizes[n_ranges] = (uops[i]->n_src > 0 && uops[i]->src[0]->op == POLY_OP_CONST)
                                    ? uops[i]->src[0]->arg.i
                                    : -1;
        range_end_count[n_ranges] = 0;
        n_ranges++;
      }
      if (uops[i]->op == POLY_OP_END) {
        n_ends++;
        if (uops[i]->n_src > 1 && uops[i]->src[1]->op == POLY_OP_RANGE) {
          for (int r = 0; r < n_ranges; r++) {
            if (range_ptrs[r] == uops[i]->src[1]) range_end_count[r]++;
          }
        } else {
          n_ends_norange++;
        }
      }
    }
    fprintf(
        stderr,
        "polygrad render_c: DEPTH MISMATCH: depth=%d (expected 1) "
        "%d RANGEs, %d ENDs (%d without RANGE ref)\n",
        depth, n_ranges, n_ends, n_ends_norange
    );
    for (int r = 0; r < n_ranges; r++) {
      fprintf(
          stderr, "  RANGE[%d] %p size=%lld %s\n", r, (void *)range_ptrs[r],
          (long long)range_sizes[r], (range_end_count[r] > 0) ? "HAS_END" : "ORPHAN"
      );
      fprintf(stderr, "    END count: %d\n", range_end_count[r]);
    }
  }

  /* Sort params by arg index (PARAM 0, 1, 2, ...) */
  for (int i = 1; i < n_params; i++) {
    RenderParam kp = params[i];
    int j = i - 1;
    while (j >= 0 && params[j].sort_key > kp.sort_key) {
      params[j + 1] = params[j];
      j--;
    }
    params[j + 1] = kp;
  }

  /* tinygrad@2026-08-22/a9069c177a9d ProgramInfo.globals keeps sparse
   * PARAM identities, while CPUProgram passes selected buffers positionally.
   * This wrapper is the C-only adapter from those names to compact args[]. */
  int buffer_arg = 0, var_arg = 0;
  for (int i = 0; i < n_params; i++) {
    if (params[i].runtime_core_id) continue;
    params[i].order = params[i].is_alu ? n_buffer_params + var_arg++ : buffer_arg++;
  }

  /* Build complete source */
  if (names.failed) goto fail;
  StrBuf out;
  sb_init(&out);
  sb_puts(&out, "#include <math.h>\n");
  sb_puts(&out, "#include <stdint.h>\n");
  sb_puts(&out, "#include <stdbool.h>\n");
  sb_puts(&out, "#include <string.h>\n");

  /* PG-DIV-131. Clang spills vector masks for the combined 64-bit test.
   * GCC does better with one branch in mixed float/integer kernels. */
  if (use_rem64)
    sb_puts(
        &out, "static inline int64_t pg_rem64(int64_t a, int64_t b) {\n"
              "#ifdef __clang__\n"
              "  return b == 0 ? a : b == -1 ? 0 : a % b;\n"
              "#else\n"
              "  return (uint64_t)b+1 < 2 ? a & ~b : a % b;\n"
              "#endif\n}\n"
    );

  /* PG-DIV-120. Polygrad's two ABI wrappers share this typed kernel.
   * Inlining can duplicate its loop and turn strided scalar loads into
   * expensive gathers in the copies. Keep one body on x86-64 Clang. */
  sb_puts(
      &out, "#if defined(__clang__) && defined(__x86_64__)\n"
            "__attribute__((noinline))\n"
            "#endif\n"
  );
  sb_printf(&out, "void %s(", fn_name);
  for (int i = 0; i < n_params; i++) {
    if (i > 0) sb_puts(&out, ", ");
    sb_printf(&out, "%s %s", params[i].type, params[i].name);
  }
  sb_puts(&out, ") {\n");
  for (CVector *v = names.vectors; v; v = v->next)
    render_memory_ctype(&out, v);
  if (decls.len > 0) sb_puts(&out, decls.buf);
  sb_puts(&out, body.buf);
  for (int i = 0; i < n_dots; i++)
    sb_printf(&out, "#undef dot%d_expr\n#undef dot%d\n", i, i);
  sb_puts(&out, "}\n");

  /* _call wrapper: takes void** and dispatches to the typed function */
  sb_printf(&out, "void %s_call(void **args) {\n", fn_name);
  sb_printf(&out, "  %s(", fn_name);
  for (int i = 0; i < n_params; i++) {
    if (i > 0) sb_puts(&out, ", ");
    int arg_idx = params[i].order;
    if (params[i].runtime_core_id) {
      sb_puts(&out, "0");
      continue;
    }
    /* CPUProgram numeric vals use the signed64 C transport before the
     * ordinary typed function conversion; buffers remain addresses. */
    if (strchr(params[i].type, '*')) {
      /* extract base type (before '* restrict') */
      char base[128];
      const char *star = strchr(params[i].type, '*');
      int blen = (int)(star - params[i].type);
      if (blen >= (int)sizeof(base)) blen = (int)sizeof(base) - 1;
      memcpy(base, params[i].type, blen);
      base[blen] = '\0';
      sb_printf(&out, "(%s*)args[%d]", base, arg_idx);
    } else {
      sb_printf(&out, "*(int64_t*)args[%d]", arg_idx);
    }
  }
  sb_puts(&out, ");\n}\n");

  /* _call_core wrapper: same ABI as tinygrad's CPU runtimevars path. The
   * runtime calls the same compiled kernel once per worker with a different
   * core_id, while non-threaded kernels ignore the second argument. */
  sb_printf(&out, "void %s_call_core(void **args, int core_id) {\n", fn_name);
  sb_printf(&out, "  %s(", fn_name);
  for (int i = 0; i < n_params; i++) {
    if (i > 0) sb_puts(&out, ", ");
    int arg_idx = params[i].order;
    if (params[i].runtime_core_id) {
      sb_puts(&out, "core_id");
      continue;
    }
    if (strchr(params[i].type, '*')) {
      char base[128];
      const char *star = strchr(params[i].type, '*');
      int blen = (int)(star - params[i].type);
      if (blen >= (int)sizeof(base)) blen = (int)sizeof(base) - 1;
      memcpy(base, params[i].type, blen);
      base[blen] = '\0';
      sb_printf(&out, "(%s*)args[%d]", base, arg_idx);
    } else {
      sb_printf(&out, "*(int64_t*)args[%d]", arg_idx);
    }
  }
  sb_puts(&out, ");\n}\n");

  /* cleanup */
  free(params);
  free(decls.buf);
  free(body.buf);
  poly_map_destroy(promote);
  free(child_count);
  smap_destroy(&names);

  return out.buf;

fail:
  free(params);
  free(decls.buf);
  free(body.buf);
  poly_map_destroy(promote);
  free(child_count);
  smap_destroy(&names);
  return NULL;
}
