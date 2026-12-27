/* Tinygrad v0.15 codegen/decomp/dtype.py. */

#include "codegen/decomp/dtype.h"
#include "bigint.h"
#include "compiler_query.h"
#include "uop/ops.h"
#include "uop/weak.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ***** long as two ints *****
 * Tinygrad v0.15 codegen/decomp/dtype.py:l2i, pm_long_decomp. */

typedef struct {
  PolyUOp *lo;
  PolyUOp *hi;
} L2IPair;

static bool l2i_is_long(PolyDType dt) {
  return poly_dtype_eq(dt, POLY_INT64) || poly_dtype_eq(dt, POLY_UINT64);
}

static PolyDType l2i_dt(PolyDType dt) {
  return poly_dtype_eq(dt, POLY_UINT64) ? POLY_UINT32 : POLY_INT32;
}

static PolyUOp *l2i_const(PolyCtx *ctx, PolyDType dt, uint32_t bits) {
  int64_t value = poly_dtype_is_unsigned(dt) ? (int64_t)bits : (int64_t)(int32_t)bits;
  return poly_uop0(ctx, POLY_OP_CONST, dt, poly_arg_int(value));
}

static PolyUOp *l2i_cast(PolyCtx *ctx, PolyUOp *u, PolyDType dt) {
  if (!u) return NULL;
  return poly_dtype_eq(u->dtype, dt) ? u : poly_uop1(ctx, POLY_OP_CAST, dt, u, poly_arg_none());
}

static PolyUOp *l2i_bitcast(PolyCtx *ctx, PolyUOp *u, PolyDType dt) {
  if (!u) return NULL;
  return poly_dtype_eq(u->dtype, dt) ? u : poly_uop1(ctx, POLY_OP_BITCAST, dt, u, poly_arg_none());
}

static PolyUOp *l2i_binary(PolyCtx *ctx, PolyOps op, PolyDType dt, PolyUOp *a, PolyUOp *b) {
  if (!a || !b) return NULL;
  return poly_uop2(ctx, op, dt, a, b, poly_arg_none());
}

static PolyUOp *l2i_cmp(PolyCtx *ctx, PolyOps op, PolyUOp *a, PolyUOp *b) {
  if (!a || !b) return NULL;
  return poly_uop2(ctx, op, POLY_BOOL, a, b, poly_arg_none());
}

static PolyUOp *l2i_not(PolyCtx *ctx, PolyUOp *u) {
  return l2i_cmp(ctx, POLY_OP_CMPEQ, u, poly_uop_const_typed(ctx, POLY_BOOL, false));
}

static PolyUOp *l2i_eq(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  return l2i_cmp(ctx, POLY_OP_CMPEQ, a, b);
}

static PolyUOp *l2i_where(PolyCtx *ctx, PolyDType dt, PolyUOp *cond, PolyUOp *t, PolyUOp *f) {
  if (!cond || !t || !f) return NULL;
  return poly_uop3(ctx, POLY_OP_WHERE, dt, cond, t, f, poly_arg_none());
}

static L2IPair l2i_add(
    PolyCtx *ctx,
    PolyDType dt,
    PolyUOp *a0,
    PolyUOp *a1,
    PolyUOp *b0,
    PolyUOp *b1
) {
  PolyUOp *low = l2i_binary(ctx, POLY_OP_ADD, dt, a0, b0);
  PolyUOp *carry = l2i_cmp(
      ctx, POLY_OP_CMPLT, l2i_bitcast(ctx, low, POLY_UINT32), l2i_bitcast(ctx, a0, POLY_UINT32)
  );
  PolyUOp *high = l2i_binary(
      ctx, POLY_OP_ADD, dt, l2i_binary(ctx, POLY_OP_ADD, dt, a1, b1), l2i_cast(ctx, carry, dt)
  );
  return (L2IPair){low, high};
}

static L2IPair l2i_sub(
    PolyCtx *ctx,
    PolyDType dt,
    PolyUOp *a0,
    PolyUOp *a1,
    PolyUOp *b0,
    PolyUOp *b1
) {
  PolyUOp *low = l2i_binary(ctx, POLY_OP_SUB, dt, a0, b0);
  PolyUOp *borrow = l2i_cmp(
      ctx, POLY_OP_CMPLT, l2i_bitcast(ctx, a0, POLY_UINT32), l2i_bitcast(ctx, b0, POLY_UINT32)
  );
  PolyUOp *high = l2i_binary(
      ctx, POLY_OP_SUB, dt, l2i_binary(ctx, POLY_OP_SUB, dt, a1, b1), l2i_cast(ctx, borrow, dt)
  );
  return (L2IPair){low, high};
}

static L2IPair l2i_shift(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dt,
    PolyUOp *a0,
    PolyUOp *a1,
    PolyUOp *b0
) {
  PolyUOp *zero = l2i_const(ctx, dt, 0);
  PolyUOp *one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(1));
  PolyUOp *thirty_one = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(31));
  PolyUOp *thirty_two = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(32));
  PolyUOp *bmod = l2i_binary(ctx, POLY_OP_AND, b0->dtype, b0, thirty_one);
  PolyUOp *n = l2i_cast(ctx, bmod, POLY_UINT32);
  PolyUOp *inv = l2i_binary(ctx, POLY_OP_SUB, n->dtype, thirty_one, n);
  PolyUOp *wide = l2i_not(ctx, l2i_cmp(ctx, POLY_OP_CMPLT, b0, thirty_two));
  PolyUOp *a0u = l2i_bitcast(ctx, a0, POLY_UINT32);
  PolyUOp *a1u = l2i_bitcast(ctx, a1, POLY_UINT32);

  if (op == POLY_OP_SHL) {
    PolyUOp *low = l2i_bitcast(ctx, l2i_binary(ctx, POLY_OP_SHL, POLY_UINT32, a0u, n), dt);
    PolyUOp *carry = l2i_binary(
        ctx, POLY_OP_SHR, POLY_UINT32, l2i_binary(ctx, POLY_OP_SHR, POLY_UINT32, a0u, one), inv
    );
    PolyUOp *high = l2i_bitcast(
        ctx,
        l2i_binary(
            ctx, POLY_OP_OR, POLY_UINT32, l2i_binary(ctx, POLY_OP_SHL, POLY_UINT32, a1u, n), carry
        ),
        dt
    );
    return (L2IPair){l2i_where(ctx, dt, wide, zero, low), l2i_where(ctx, dt, wide, low, high)};
  }

  PolyUOp *carry = l2i_binary(
      ctx, POLY_OP_SHL, POLY_UINT32, l2i_binary(ctx, POLY_OP_SHL, POLY_UINT32, a1u, one), inv
  );
  PolyUOp *low = l2i_bitcast(
      ctx,
      l2i_binary(
          ctx, POLY_OP_OR, POLY_UINT32, l2i_binary(ctx, POLY_OP_SHR, POLY_UINT32, a0u, n), carry
      ),
      dt
  );
  PolyUOp *high = l2i_binary(ctx, POLY_OP_SHR, dt, a1, bmod);
  PolyUOp *sign =
      poly_dtype_is_unsigned(dt) ? zero : l2i_binary(ctx, POLY_OP_SHR, dt, a1, thirty_one);
  return (L2IPair){l2i_where(ctx, dt, wide, high, low), l2i_where(ctx, dt, wide, sign, high)};
}

static void l2i_unpack16(PolyCtx *ctx, PolyUOp *u, PolyUOp **lo, PolyUOp **hi) {
  PolyUOp *v = l2i_bitcast(ctx, u, POLY_UINT32);
  *lo = l2i_binary(ctx, POLY_OP_AND, POLY_UINT32, v, l2i_const(ctx, POLY_UINT32, 0xffff));
  *hi = l2i_binary(ctx, POLY_OP_SHR, POLY_UINT32, v, l2i_const(ctx, POLY_UINT32, 16));
}

static L2IPair l2i_mul(
    PolyCtx *ctx,
    PolyDType dt,
    PolyUOp *a0,
    PolyUOp *a1,
    PolyUOp *b0,
    PolyUOp *b1
) {
  PolyUOp *a00 = NULL, *a01 = NULL, *b00 = NULL, *b01 = NULL;
  l2i_unpack16(ctx, a0, &a00, &a01);
  l2i_unpack16(ctx, b0, &b00, &b01);
  PolyUOp *sixteen = l2i_const(ctx, POLY_UINT32, 16);
  PolyUOp *p01 = l2i_binary(ctx, POLY_OP_MUL, POLY_UINT32, a00, b01);
  PolyUOp *p10 = l2i_binary(ctx, POLY_OP_MUL, POLY_UINT32, a01, b00);
  L2IPair mid = l2i_add(
      ctx, dt, l2i_bitcast(ctx, l2i_binary(ctx, POLY_OP_SHL, POLY_UINT32, p01, sixteen), dt),
      l2i_bitcast(ctx, l2i_binary(ctx, POLY_OP_SHR, POLY_UINT32, p01, sixteen), dt),
      l2i_bitcast(ctx, l2i_binary(ctx, POLY_OP_SHL, POLY_UINT32, p10, sixteen), dt),
      l2i_bitcast(ctx, l2i_binary(ctx, POLY_OP_SHR, POLY_UINT32, p10, sixteen), dt)
  );
  PolyUOp *low_product = l2i_bitcast(ctx, l2i_binary(ctx, POLY_OP_MUL, POLY_UINT32, a00, b00), dt);
  PolyUOp *high_product = l2i_binary(
      ctx, POLY_OP_ADD, dt,
      l2i_binary(
          ctx, POLY_OP_ADD, dt,
          l2i_bitcast(ctx, l2i_binary(ctx, POLY_OP_MUL, POLY_UINT32, a01, b01), dt),
          l2i_binary(ctx, POLY_OP_MUL, dt, a0, b1)
      ),
      l2i_binary(ctx, POLY_OP_MUL, dt, a1, b0)
  );
  return l2i_add(ctx, dt, mid.lo, mid.hi, low_product, high_product);
}

static PolyUOp *l2i_compare(
    PolyCtx *ctx,
    PolyOps op,
    PolyUOp *a0,
    PolyUOp *a1,
    PolyUOp *b0,
    PolyUOp *b1
) {
  if (op == POLY_OP_CMPEQ) {
    return l2i_binary(ctx, POLY_OP_AND, POLY_BOOL, l2i_eq(ctx, a0, b0), l2i_eq(ctx, a1, b1));
  }
  if (op == POLY_OP_CMPNE) {
    return l2i_binary(
        ctx, POLY_OP_OR, POLY_BOOL, l2i_cmp(ctx, POLY_OP_CMPNE, a0, b0),
        l2i_cmp(ctx, POLY_OP_CMPNE, a1, b1)
    );
  }
  if (op != POLY_OP_CMPLT) return NULL;
  PolyUOp *high_lt = l2i_cmp(ctx, POLY_OP_CMPLT, a1, b1);
  PolyUOp *high_eq = l2i_eq(ctx, a1, b1);
  PolyUOp *low_lt = l2i_cmp(
      ctx, POLY_OP_CMPLT, l2i_bitcast(ctx, a0, POLY_UINT32), l2i_bitcast(ctx, b0, POLY_UINT32)
  );
  return l2i_binary(
      ctx, POLY_OP_OR, POLY_BOOL, high_lt, l2i_binary(ctx, POLY_OP_AND, POLY_BOOL, high_eq, low_lt)
  );
}

static L2IPair l2i_divmod(
    PolyCtx *ctx,
    PolyOps op,
    PolyDType dt,
    PolyUOp *a0,
    PolyUOp *a1,
    PolyUOp *b0,
    PolyUOp *b1
) {
  bool is_signed = !poly_dtype_is_unsigned(dt);
  PolyUOp *a_negative = NULL, *b_negative = NULL;
  if (is_signed) {
    PolyUOp *zero = l2i_const(ctx, dt, 0);
    a_negative = l2i_cmp(ctx, POLY_OP_CMPLT, a1, zero);
    b_negative = l2i_cmp(ctx, POLY_OP_CMPLT, b1, zero);
    a0 = l2i_bitcast(ctx, a0, POLY_UINT32);
    a1 = l2i_bitcast(ctx, a1, POLY_UINT32);
    b0 = l2i_bitcast(ctx, b0, POLY_UINT32);
    b1 = l2i_bitcast(ctx, b1, POLY_UINT32);
    L2IPair an = l2i_sub(
        ctx, POLY_UINT32, l2i_const(ctx, POLY_UINT32, 0), l2i_const(ctx, POLY_UINT32, 0), a0, a1
    );
    L2IPair bn = l2i_sub(
        ctx, POLY_UINT32, l2i_const(ctx, POLY_UINT32, 0), l2i_const(ctx, POLY_UINT32, 0), b0, b1
    );
    a0 = l2i_where(ctx, POLY_UINT32, a_negative, an.lo, a0);
    a1 = l2i_where(ctx, POLY_UINT32, a_negative, an.hi, a1);
    b0 = l2i_where(ctx, POLY_UINT32, b_negative, bn.lo, b0);
    b1 = l2i_where(ctx, POLY_UINT32, b_negative, bn.hi, b1);
  }

  PolyUOp *zero = l2i_const(ctx, POLY_UINT32, 0);
  PolyUOp *one = l2i_const(ctx, POLY_UINT32, 1);
  L2IPair q = {zero, zero}, r = {zero, zero};
  for (int i = 63; i >= 0; i--) {
    r = l2i_shift(ctx, POLY_OP_SHL, POLY_UINT32, r.lo, r.hi, one);
    L2IPair shifted =
        l2i_shift(ctx, POLY_OP_SHR, POLY_UINT32, a0, a1, l2i_const(ctx, POLY_UINT32, (uint32_t)i));
    PolyUOp *incoming = l2i_binary(ctx, POLY_OP_AND, POLY_UINT32, shifted.lo, one);
    r.lo = l2i_binary(ctx, POLY_OP_OR, POLY_UINT32, r.lo, incoming);
    PolyUOp *take = l2i_not(ctx, l2i_compare(ctx, POLY_OP_CMPLT, r.lo, r.hi, b0, b1));
    L2IPair diff = l2i_sub(ctx, POLY_UINT32, r.lo, r.hi, b0, b1);
    PolyUOp *qbit = l2i_binary(
        ctx, POLY_OP_SHL, POLY_UINT32, l2i_cast(ctx, take, POLY_UINT32),
        l2i_const(ctx, POLY_UINT32, (uint32_t)(i % 32))
    );
    if (i < 32)
      q.lo = l2i_binary(ctx, POLY_OP_OR, POLY_UINT32, q.lo, qbit);
    else
      q.hi = l2i_binary(ctx, POLY_OP_OR, POLY_UINT32, q.hi, qbit);
    r.lo = l2i_where(ctx, POLY_UINT32, take, diff.lo, r.lo);
    r.hi = l2i_where(ctx, POLY_UINT32, take, diff.hi, r.hi);
  }

  if (!is_signed) {
    L2IPair ret = op == POLY_OP_CMOD ? r : q;
    return (L2IPair){l2i_bitcast(ctx, ret.lo, dt), l2i_bitcast(ctx, ret.hi, dt)};
  }

  L2IPair nq = l2i_sub(ctx, POLY_UINT32, zero, zero, q.lo, q.hi);
  L2IPair nr = l2i_sub(ctx, POLY_UINT32, zero, zero, r.lo, r.hi);
  q = (L2IPair){l2i_bitcast(ctx, q.lo, dt), l2i_bitcast(ctx, q.hi, dt)};
  r = (L2IPair){l2i_bitcast(ctx, r.lo, dt), l2i_bitcast(ctx, r.hi, dt)};
  nq = (L2IPair){l2i_bitcast(ctx, nq.lo, dt), l2i_bitcast(ctx, nq.hi, dt)};
  nr = (L2IPair){l2i_bitcast(ctx, nr.lo, dt), l2i_bitcast(ctx, nr.hi, dt)};
  if (op == POLY_OP_CMOD)
    return (L2IPair
    ){l2i_where(ctx, dt, a_negative, nr.lo, r.lo), l2i_where(ctx, dt, a_negative, nr.hi, r.hi)};
  PolyUOp *quotient_negative = l2i_binary(ctx, POLY_OP_XOR, POLY_BOOL, a_negative, b_negative);
  return (L2IPair
  ){l2i_where(ctx, dt, quotient_negative, nq.lo, q.lo),
    l2i_where(ctx, dt, quotient_negative, nq.hi, q.hi)};
}

static L2IPair l2i_alu(PolyCtx *ctx, PolyOps op, PolyDType dt, PolyUOp **u, int n) {
  PolyUOp *zero = l2i_const(ctx, dt, 0);
  if (op == POLY_OP_NEG && n == 2) return l2i_sub(ctx, dt, zero, zero, u[0], u[1]);
  if (op == POLY_OP_SHL || op == POLY_OP_SHR) {
    if (n < 3) return (L2IPair){NULL, NULL};
    return l2i_shift(ctx, op, dt, u[0], u[1], u[2]);
  }
  if (op == POLY_OP_ADD && n == 4) return l2i_add(ctx, dt, u[0], u[1], u[2], u[3]);
  if (op == POLY_OP_SUB && n == 4) return l2i_sub(ctx, dt, u[0], u[1], u[2], u[3]);
  if (op == POLY_OP_MUL && n == 4) return l2i_mul(ctx, dt, u[0], u[1], u[2], u[3]);
  if ((op == POLY_OP_CDIV || op == POLY_OP_CMOD) && n == 4)
    return l2i_divmod(ctx, op, dt, u[0], u[1], u[2], u[3]);
  if ((op == POLY_OP_XOR || op == POLY_OP_OR || op == POLY_OP_AND) && n == 4) {
    return (L2IPair){l2i_binary(ctx, op, dt, u[0], u[2]), l2i_binary(ctx, op, dt, u[1], u[3])};
  }
  if (op == POLY_OP_WHERE && n == 5) {
    return (L2IPair){l2i_where(ctx, dt, u[0], u[1], u[3]), l2i_where(ctx, dt, u[0], u[2], u[4])};
  }
  if (op == POLY_OP_MAX && n == 4) {
    PolyUOp *cond = l2i_compare(ctx, POLY_OP_CMPLT, u[0], u[1], u[2], u[3]);
    return (L2IPair){l2i_where(ctx, dt, cond, u[2], u[0]), l2i_where(ctx, dt, cond, u[3], u[1])};
  }
  if (op == POLY_OP_BITCAST && n == 2) {
    return (L2IPair){l2i_bitcast(ctx, u[0], dt), l2i_bitcast(ctx, u[1], dt)};
  }
  return (L2IPair){NULL, NULL};
}

static L2IPair l2i_cast_to_long(PolyCtx *ctx, PolyDType target, PolyUOp *src) {
  PolyDType dt = l2i_dt(target);
  PolyUOp *lo = l2i_cast(ctx, src, dt);
  PolyUOp *zero_src = poly_dtype_is_float(src->dtype)
                          ? poly_uop0(ctx, POLY_OP_CONST, src->dtype, poly_arg_float(0.0))
                          : poly_uop0(ctx, POLY_OP_CONST, src->dtype, poly_arg_int(0));
  PolyUOp *negative = l2i_cmp(ctx, POLY_OP_CMPLT, src, zero_src);
  if (!poly_dtype_is_float(src->dtype)) {
    if (poly_dtype_is_bool(src->dtype) || poly_dtype_is_unsigned(src->dtype))
      return (L2IPair){lo, l2i_const(ctx, dt, 0)};
    return (L2IPair
    ){lo, l2i_where(ctx, dt, negative, l2i_const(ctx, dt, UINT32_MAX), l2i_const(ctx, dt, 0))};
  }

  PolyUOp *scale = poly_uop0(ctx, POLY_OP_CONST, src->dtype, poly_arg_float(4294967296.0));
  PolyUOp *high_float = l2i_binary(ctx, POLY_OP_FDIV, src->dtype, src, scale);
  PolyUOp *lo_nonzero = l2i_cmp(ctx, POLY_OP_CMPNE, lo, l2i_const(ctx, dt, 0));
  PolyUOp *adjust =
      l2i_cast(ctx, l2i_binary(ctx, POLY_OP_AND, POLY_BOOL, negative, lo_nonzero), dt);
  return (L2IPair){lo, l2i_binary(ctx, POLY_OP_SUB, dt, l2i_cast(ctx, high_float, dt), adjust)};
}

static PolyUOp *l2i_cast_from_long(PolyCtx *ctx, PolyDType target, PolyUOp *a0, PolyUOp *a1) {
  if (!a0 || !a1) return NULL;
  if (!poly_dtype_is_float(target)) return l2i_cast(ctx, l2i_bitcast(ctx, a0, POLY_UINT32), target);

  if (poly_dtype_eq(target, POLY_FLOAT64)) {
    /* Both 32-bit words are exact in binary64. */
    PolyUOp *scale = poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(4294967296.0));
    return l2i_binary(
        ctx, POLY_OP_ADD, target,
        l2i_binary(ctx, POLY_OP_MUL, target, l2i_cast(ctx, a1, target), scale),
        l2i_cast(ctx, l2i_bitcast(ctx, a0, POLY_UINT32), target)
    );
  }

  /* Tinygrad 55fbd3af1. Convert two exact 24-bit chunks so only the add
   * rounds. For |x| >= 2^47 keep the top 48 bits and OR a sticky bit into
   * the low chunk to distinguish a tie from a value just above it. */
  PolyDType word = a0->dtype;
  PolyUOp *small = poly_dtype_is_unsigned(word)
                       ? l2i_cmp(ctx, POLY_OP_CMPLT, a1, l2i_const(ctx, word, 1u << 15))
                       : l2i_eq(
                             ctx, l2i_binary(ctx, POLY_OP_SHR, word, a1, l2i_const(ctx, word, 15)),
                             l2i_binary(ctx, POLY_OP_SHR, word, a1, l2i_const(ctx, word, 31))
                         );
  PolyUOp *large_hi = l2i_binary(ctx, POLY_OP_SHR, word, a1, l2i_const(ctx, word, 8));
  /* Only the high-word shifts need the input's signedness. Both selected
   * chunks fit int32, which has a packed conversion to float32 on AVX2. */
  PolyDType dt = POLY_INT32;
  a0 = l2i_bitcast(ctx, a0, dt);
  a1 = l2i_bitcast(ctx, a1, dt);
  PolyUOp *hi = l2i_where(
      ctx, dt, small, l2i_shift(ctx, POLY_OP_SHR, dt, a0, a1, l2i_const(ctx, dt, 24)).lo,
      l2i_bitcast(ctx, large_hi, dt)
  );
  PolyUOp *tail = l2i_binary(ctx, POLY_OP_AND, dt, a0, l2i_const(ctx, dt, 0xffff));
  PolyUOp *sticky = l2i_cast(ctx, l2i_cmp(ctx, POLY_OP_CMPNE, tail, l2i_const(ctx, dt, 0)), dt);
  PolyUOp *shifted = l2i_shift(ctx, POLY_OP_SHR, dt, a0, a1, l2i_const(ctx, dt, 16)).lo;
  PolyUOp *lo = l2i_where(ctx, dt, small, a0, l2i_binary(ctx, POLY_OP_OR, dt, shifted, sticky));
  lo = l2i_binary(ctx, POLY_OP_AND, dt, lo, l2i_const(ctx, dt, 0xffffff));
  PolyUOp *base = poly_uop_const_float(ctx, 0x1p24);
  PolyUOp *sum = l2i_binary(
      ctx, POLY_OP_ADD, POLY_FLOAT32,
      l2i_binary(ctx, POLY_OP_MUL, POLY_FLOAT32, l2i_cast(ctx, hi, POLY_FLOAT32), base),
      l2i_cast(ctx, lo, POLY_FLOAT32)
  );
  PolyUOp *scale = l2i_where(
      ctx, POLY_WEAKFLOAT, small, poly_uop_const_float(ctx, 1.0), poly_uop_const_float(ctx, 0x1p16)
  );
  return l2i_cast(ctx, l2i_binary(ctx, POLY_OP_MUL, POLY_FLOAT32, sum, scale), target);
}

/* Tinygrad v0.15 l2i_words. A single BITCAST(STACK(x)) represents both
 * halves. The enclosing graph rewrite shares this node across consumers. */
static L2IPair l2i_words(PolyCtx *ctx, PolyUOp *x) {
  if (!l2i_is_long(x->dtype)) return (L2IPair){x, NULL};
  PolyUOp *p = l2i_bitcast(ctx, poly_uop_stack(ctx, &x, 1), l2i_dt(x->dtype));
  if (!p) return (L2IPair){0};
  PolyUOp *lo = poly_uop_const_int(ctx, 0), *hi = poly_uop_const_int(ctx, 1);
  return (L2IPair){poly_uop_index(ctx, p, &lo, 1), poly_uop_index(ctx, p, &hi, 1)};
}

static PolyUOp *l2i_stack(PolyCtx *ctx, L2IPair words) {
  return words.lo && words.hi ? poly_uop_stack(ctx, (PolyUOp *[]){words.lo, words.hi}, 2) : NULL;
}

static PolyUOp *long_commit_weak(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  if (x->n_src < 2) return NULL;
  PolyUOp *wide = NULL;
  for (int i = 0; i < x->n_src; i++)
    if (l2i_is_long(x->src[i]->dtype)) {
      wide = x->src[i];
      break;
    }
  if (!wide) return NULL;
  PolyUOp *local[3],
      **src = x->n_src <= 3 ? local : poly_compiler_malloc((size_t)x->n_src * sizeof(*src));
  if (!src) return NULL;
  bool changed = false;
  for (int i = 0; i < x->n_src; i++) {
    PolyUOp *s = x->src[i];
    src[i] = s->op == POLY_OP_CONST && poly_dtype_is_weak(s->dtype)
                 ? poly_commit_weak(ctx, s, wide->dtype)
                 : s;
    changed |= src[i] != s;
  }
  PolyUOp *ret = changed ? poly_uop_replace_src(ctx, x, src) : NULL;
  if (src != local) free(src);
  return ret;
}

static PolyUOp *l2i_address(PolyCtx *ctx, PolyUOp *idx, int lane) {
  PolyUOp *i = poly_reindex(ctx, idx, lane, 2);
  return i ? poly_uop_tagged_arg(
                 ctx, i->op, l2i_dt(idx->dtype), i->src, i->n_src, i->arg, i->tag, i->tag_arg
             )
           : NULL;
}

static PolyUOp *long_define(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  PolyUOp *sz = poly_bind(b, "sz");
  if (!sz || !l2i_is_long(x->dtype) || x->arg.kind != POLY_ARG_PARAM || !x->arg.param) return NULL;
  PolyUOp *shape =
      l2i_binary(ctx, POLY_OP_MUL, sz->dtype, sz, poly_uop_const_like(ctx, sz, poly_arg_int(2)));
  if (!shape) return NULL;
  PolyParamArg arg = *x->arg.param;
  arg.dtype = l2i_dt(x->dtype);
  PolyUOp *src[] = {shape};
  return poly_uop_tagged_arg(
      ctx, x->op, arg.dtype, src, 1, poly_arg_param(&arg), x->tag, x->tag_arg
  );
}

static PolyUOp *long_index(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  /* A masked 64-bit coordinate can survive bounds-based elimination of an
   * int32 cast. Split its producer before rewriting the buffer definitions:
   * every bit selected by this mask belongs to the low word. Keep the wide
   * path intact if the sign bit or any high word can affect the address. */
  PolyUOp *coord = x->n_src >= 2 ? x->src[1] : NULL;
  if (coord && coord->op == POLY_OP_AND && coord->n_src == 2 && l2i_is_long(coord->dtype)) {
    for (int i = 0; i < 2; i++) {
      PolyUOp *mask = coord->src[i];
      if (mask->op != POLY_OP_CONST || mask->arg.kind != POLY_ARG_INT || mask->arg.i < 0 ||
          mask->arg.i > INT32_MAX || !poly_dtype_eq(mask->dtype, coord->dtype) ||
          !poly_dtype_eq(coord->src[1 - i]->dtype, coord->dtype))
        continue;
      PolyUOp *low = l2i_cast(ctx, coord->src[1 - i], POLY_INT32);
      PolyUOp *offset = l2i_binary(
          ctx, POLY_OP_AND, POLY_INT32, low, l2i_const(ctx, POLY_INT32, (uint32_t)mask->arg.i)
      );
      if (!offset) return NULL;
      PolyUOp **src = malloc((size_t)x->n_src * sizeof(*src));
      if (!src) return NULL;
      memcpy(src, x->src, (size_t)x->n_src * sizeof(*src));
      src[1] = offset;
      PolyUOp *index = poly_uop_replace_src(ctx, x, src);
      free(src);
      return index;
    }
  }
  return NULL;
}

static PolyUOp *long_store(PolyCtx *ctx, PolyUOp *st, const PolyBindings *b) {
  (void)b;
  PolyUOp *idx = st->src[0];
  L2IPair pair = l2i_words(ctx, st->src[1]);
  PolyUOp *lo = l2i_address(ctx, idx, 0), *hi = l2i_address(ctx, idx, 1);
  if (!lo || !hi || !pair.lo || !pair.hi) return NULL;
  PolyUOp *stores[] = {
      poly_uop_replace_src(ctx, st, (PolyUOp *[]){lo, pair.lo}),
      poly_uop_replace_src(ctx, st, (PolyUOp *[]){hi, pair.hi})};
  return poly_uop_group(ctx, stores, 2);
}

static PolyUOp *long_comparison(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  L2IPair a = l2i_words(ctx, x->src[0]), d = l2i_words(ctx, x->src[1]);
  return a.hi && d.hi ? l2i_compare(ctx, x->op, a.lo, a.hi, d.lo, d.hi) : NULL;
}

static PolyUOp *long_cast_from(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  if (l2i_is_long(x->dtype)) return NULL;
  L2IPair pair = l2i_words(ctx, x->src[0]);
  return pair.hi ? l2i_cast_from_long(ctx, x->dtype, pair.lo, pair.hi) : NULL;
}

static PolyUOp *long_load(PolyCtx *ctx, PolyUOp *p, const PolyBindings *b) {
  PolyUOp *idx = poly_bind(b, "idx");
  PolyUOp *lo = l2i_address(ctx, idx, 0), *hi = l2i_address(ctx, idx, 1);
  if (!lo || !hi) return NULL;
  L2IPair pair = {
      poly_uop1(ctx, POLY_OP_LOAD, p->dtype, lo, poly_arg_none()),
      poly_uop1(ctx, POLY_OP_LOAD, p->dtype, hi, poly_arg_none())};
  return l2i_stack(ctx, pair);
}

static PolyUOp *long_const(PolyCtx *ctx, PolyUOp *p, const PolyBindings *b) {
  (void)b;
  PolyUOp *c = p->src[0]->src[0];
  if (c->op == POLY_OP_CAST && c->n_src == 1) c = c->src[0];
  if (c->op != POLY_OP_CONST || (c->arg.kind != POLY_ARG_INT && c->arg.kind != POLY_ARG_BIGINT))
    return NULL;
  uint64_t bits = poly_arg_integer_to_u64_mod(c->arg);
  L2IPair pair = {
      l2i_const(ctx, p->dtype, (uint32_t)bits), l2i_const(ctx, p->dtype, (uint32_t)(bits >> 32))};
  return l2i_stack(ctx, pair);
}

static PolyUOp *long_cast_to(PolyCtx *ctx, PolyUOp *p, const PolyBindings *b) {
  PolyUOp *x = poly_bind(b, "x");
  if (l2i_is_long(x->src[0]->dtype)) return NULL;
  return l2i_stack(ctx, l2i_cast_to_long(ctx, x->dtype, x->src[0]));
}

static PolyUOp *long_alu(PolyCtx *ctx, PolyUOp *p, const PolyBindings *b) {
  PolyUOp *x = poly_bind(b, "x");
  if (x->n_src > 3) return NULL;
  PolyUOp *words[6];
  int n = 0;
  for (int i = 0; i < x->n_src; i++) {
    PolyUOp *a = x->src[i];
    if (a->op == POLY_OP_CONST && poly_dtype_is_weak(a->dtype))
      a = poly_commit_weak(ctx, a, x->dtype);
    if (!a) return NULL;
    L2IPair w = l2i_words(ctx, a);
    if (!w.lo) return NULL;
    words[n++] = w.lo;
    if (w.hi) words[n++] = w.hi;
  }
  return l2i_stack(
      ctx, l2i_alu(ctx, x->op == POLY_OP_CAST ? POLY_OP_BITCAST : x->op, p->dtype, words, n)
  );
}

static PolyUPat *l2i_pair(PolyUPat *x) {
  PolyDType longs[] = {POLY_INT64, POLY_UINT64}, words[] = {POLY_INT32, POLY_UINT32};
  PolyUPat *stack = poly_upat_op1(POLY_OP_STACK, poly_upat_set_dtype(x, longs, 2), NULL);
  return poly_upat_set_dtype(poly_upat_op1(POLY_OP_BITCAST, stack, "p"), words, 2);
}

PolyPatternMatcher *poly_pm_long_decomp(void) {
  static _Thread_local PolyPatternMatcher *pm;
  if (pm) return pm;
  PolyDType longs[] = {POLY_INT64, POLY_UINT64};
  PolyOpSet literals =
      poly_opset_add(poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_CONST), POLY_OP_CAST);
  PolyNamedRule rules[] = {
      POLY_RULE(poly_upat_any("u"), long_commit_weak),
      POLY_RULE(
          poly_upat_set_dtype(
              poly_upat_ops1(POLY_GROUP_DEFINES, poly_upat_any("sz"), "x"), longs, 2
          ),
          long_define
      ),
      POLY_RULE(poly_upat_op(POLY_OP_INDEX, NULL, 0, "x"), long_index),
      POLY_RULE(
          poly_upat_op2(
              POLY_OP_STORE, poly_upat_dtype("idx", longs, 2), poly_upat_dtype("val", longs, 2),
              "st"
          ),
          long_store
      ),
      POLY_RULE(
          poly_upat_ops2(
              POLY_GROUP_COMPARISON, poly_upat_dtype("a", longs, 2), poly_upat_any(NULL), "x"
          ),
          long_comparison
      ),
      POLY_RULE(poly_upat_op1(POLY_OP_CAST, poly_upat_dtype("a", longs, 2), "x"), long_cast_from),
      POLY_RULE(l2i_pair(poly_upat_op1(POLY_OP_LOAD, poly_upat_any("idx"), NULL)), long_load),
      POLY_RULE(l2i_pair(poly_upat_ops(literals, NULL, 0, NULL)), long_const),
      POLY_RULE(l2i_pair(poly_upat_op1(POLY_OP_CAST, poly_upat_any("a"), "x")), long_cast_to),
      POLY_RULE(l2i_pair(poly_upat_ops(POLY_GROUP_ELEMENTWISE, NULL, 0, "x")), long_alu),
  };
  pm = poly_pm_thread_cache_scoped(
      &pm, poly_pm_new_named(rules, (int)(sizeof(rules) / sizeof(*rules)))
  );
  return pm;
}

static PolyFloatDecompContext *float_ctx(void) {
  return poly_graph_rewrite_userctx();
}

static bool dtype_is(PolyDType a, PolyDType b) {
  return poly_dtype_eq(a, b);
}

static PolyDType f2f_dt(PolyDType dt) {
  if (dt.bitsize == 8) return POLY_UINT8;
  if (dt.bitsize == 16) return POLY_UINT16;
  if (dt.bitsize == 32) return POLY_UINT32;
  return POLY_UINT64;
}

static int exponent_bias(PolyDType dt) {
  int exponent = 0, mantissa = 0;
  if (!poly_dtype_finfo(dt, &exponent, &mantissa)) return 0;
  return (1 << (exponent - 1)) - 1 + (poly_dtype_is_fp8_fnuz(dt) ? 1 : 0);
}

static PolyUOp *weakint(PolyCtx *ctx, int64_t value) {
  return poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKINT, poly_arg_int(value));
}

static PolyUOp *weakfloat(PolyCtx *ctx, double value) {
  return poly_uop0(ctx, POLY_OP_CONST, POLY_WEAKFLOAT, poly_arg_float(value));
}

static PolyUOp *cast(PolyCtx *ctx, PolyUOp *x, PolyDType dtype) {
  return x && dtype_is(x->dtype, dtype) ? x
         : x ? poly_uop1(ctx, POLY_OP_CAST, dtype, x, poly_arg_dtype(dtype))
             : NULL;
}

static PolyUOp *bitcast(PolyCtx *ctx, PolyUOp *x, PolyDType dtype) {
  return x && dtype_is(x->dtype, dtype) ? x
         : x ? poly_uop1(ctx, POLY_OP_BITCAST, dtype, x, poly_arg_dtype(dtype))
             : NULL;
}

static PolyUOp *binary(PolyCtx *ctx, PolyOps op, PolyDType dtype, PolyUOp *a, PolyUOp *b) {
  return a && b ? poly_uop2(ctx, op, dtype, a, b, poly_arg_none()) : NULL;
}

static PolyUOp *cmp(PolyCtx *ctx, PolyOps op, PolyUOp *a, PolyUOp *b) {
  return binary(ctx, op, POLY_BOOL, a, b);
}

static PolyUOp *ne(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  return cmp(ctx, POLY_OP_CMPNE, a, b);
}

static PolyUOp *eq(PolyCtx *ctx, PolyUOp *a, PolyUOp *b) {
  return cmp(ctx, POLY_OP_CMPEQ, a, b);
}

static PolyUOp *where(
    PolyCtx *ctx,
    PolyDType dtype,
    PolyUOp *condition,
    PolyUOp *yes,
    PolyUOp *no
) {
  return condition && yes && no
             ? poly_uop3(ctx, POLY_OP_WHERE, dtype, condition, yes, no, poly_arg_none())
             : NULL;
}

/* Tinygrad codegen/decomp/transcendental.py:19-20. */
static PolyUOp *shr(PolyCtx *ctx, PolyUOp *x, int amount) {
  return binary(ctx, POLY_OP_FLOORDIV, x->dtype, x, weakint(ctx, INT64_C(1) << amount));
}

static PolyUOp *shl(PolyCtx *ctx, PolyUOp *x, int amount) {
  return binary(ctx, POLY_OP_MUL, x->dtype, x, weakint(ctx, INT64_C(1) << amount));
}

static PolyUOp *clone_n(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyOps op,
    PolyDType dtype,
    PolyUOp **src,
    int n_src,
    PolyArg arg,
    int32_t tag,
    PolyArg tag_arg
) {
  PolyUOp **use_src = src ? src : u->src;
  return tag != 0 || tag_arg.kind != POLY_ARG_NONE
             ? poly_uop_tagged_arg(ctx, op, dtype, use_src, n_src, arg, tag, tag_arg)
             : poly_uop(ctx, op, dtype, use_src, n_src, arg);
}

static PolyUOp *clone(
    PolyCtx *ctx,
    PolyUOp *u,
    PolyDType dtype,
    PolyUOp **src,
    PolyArg arg,
    int32_t tag,
    PolyArg tag_arg
) {
  return clone_n(ctx, u, u->op, dtype, src, u->n_src, arg, tag, tag_arg);
}

static PolyUOp *replace(PolyCtx *ctx, PolyUOp *u, PolyDType dtype, PolyUOp **src) {
  PolyArg arg =
      (u->op == POLY_OP_CAST || u->op == POLY_OP_BITCAST) ? poly_arg_dtype(dtype) : u->arg;
  return clone(ctx, u, dtype, src, arg, u->tag, u->tag_arg);
}

PolyUOp *poly_reindex(PolyCtx *ctx, PolyUOp *idx, int off, int mul) {
  if (!idx || (idx->op != POLY_OP_INDEX && idx->op != POLY_OP_SHRINK) || idx->n_src < 2 ||
      (idx->op == POLY_OP_SHRINK && mul != 1))
    return NULL;
  PolyUOp *offset = idx->src[1];
  if (!offset) return NULL;
  PolyUOp *next = binary(
      ctx, POLY_OP_ADD, offset->dtype,
      idx->op == POLY_OP_SHRINK
          ? offset
          : binary(ctx, POLY_OP_MUL, offset->dtype, offset, weakint(ctx, mul)),
      weakint(ctx, off)
  );
  if (!next) return NULL;
  if (idx->op == POLY_OP_SHRINK) {
    PolyUOp *src[] = {idx->src[0], next};
    return clone_n(ctx, idx, POLY_OP_INDEX, idx->dtype, src, 2, idx->arg, idx->tag, idx->tag_arg);
  }
  PolyUOp **src = malloc((size_t)idx->n_src * sizeof(*src));
  if (!src) return NULL;
  memcpy(src, idx->src, (size_t)idx->n_src * sizeof(*src));
  src[1] = next;
  PolyUOp *ret = clone(ctx, idx, idx->dtype, src, idx->arg, idx->tag, idx->tag_arg);
  free(src);
  return ret;
}

static PolyUOp *rne(PolyCtx *ctx, PolyUOp *v, int shift) {
  PolyUOp *q = shr(ctx, v, shift);
  PolyUOp *round = binary(ctx, POLY_OP_AND, v->dtype, shr(ctx, v, shift - 1), weakint(ctx, 1));
  PolyUOp *tail =
      ne(ctx, binary(ctx, POLY_OP_AND, v->dtype, v, weakint(ctx, (INT64_C(1) << (shift - 1)) - 1)),
         weakint(ctx, 0));
  PolyUOp *sticky = binary(
      ctx, POLY_OP_OR, v->dtype, cast(ctx, tail, v->dtype),
      binary(ctx, POLY_OP_AND, v->dtype, q, weakint(ctx, 1))
  );
  return binary(ctx, POLY_OP_ADD, v->dtype, q, binary(ctx, POLY_OP_AND, v->dtype, round, sticky));
}

static PolyUOp *f2f_clamp(PolyCtx *ctx, PolyUOp *val, PolyDType dtype) {
  int exponent = 0, mantissa = 0;
  if (!poly_dtype_finfo(dtype, &exponent, &mantissa)) return NULL;
  int max_exp, max_man;
  if (poly_dtype_is_fp8_fnuz(dtype)) {
    max_exp = (1 << exponent) - 1;
    max_man = (1 << mantissa) - 1;
  } else if (dtype_is(dtype, POLY_FP8E4M3)) {
    max_exp = (1 << exponent) - 1;
    max_man = (1 << mantissa) - 2;
  } else {
    max_exp = (1 << exponent) - 2;
    max_man = (1 << mantissa) - 1;
  }
  double mxv = ldexp(
      1.0 + (double)max_man / (double)(INT64_C(1) << mantissa), max_exp - exponent_bias(dtype)
  );
  PolyUOp *mx = poly_uop0(ctx, POLY_OP_CONST, val->dtype, poly_arg_float(mxv));
  PolyUOp *minus_one = weakfloat(ctx, -1.0);
  PolyUOp *neg_mx = binary(ctx, POLY_OP_MUL, val->dtype, mx, minus_one);
  PolyUOp *sat = poly_dtype_is_fp8(dtype)
                     ? mx
                     : poly_uop0(ctx, POLY_OP_CONST, val->dtype, poly_arg_float(INFINITY));
  PolyUOp *neg_sat = binary(ctx, POLY_OP_MUL, val->dtype, sat, minus_one);
  return where(
      ctx, val->dtype, ne(ctx, val, val), val,
      where(
          ctx, val->dtype, cmp(ctx, POLY_OP_CMPLT, val, neg_mx), neg_sat,
          where(ctx, val->dtype, cmp(ctx, POLY_OP_CMPLT, mx, val), sat, val)
      )
  );
}

/* Round FP32 to binary16 once, producing either packed storage or the
 * corresponding FP32 value for a fused consumer. All integer work is on
 * magnitudes, keeping the sign (including negative zero) independent. */
static PolyUOp *round_half(PolyCtx *ctx, PolyUOp *bits, bool pack) {
  if (!bits) return NULL;
  PolyDType u = POLY_UINT32;
  PolyUOp *mag = binary(ctx, POLY_OP_AND, u, bits, weakint(ctx, 0x7fffffff));
  PolyUOp *sign = pack ? binary(ctx, POLY_OP_AND, u, shr(ctx, bits, 16), weakint(ctx, 0x8000))
                       : binary(ctx, POLY_OP_XOR, u, bits, mag);
  /* To round once, add a power of two whose FP32 spacing is one FP16
   * ulp. A normal exponent e needs e+13. For half subnormals clamp e to
   * -14 (113 biased) to give a spacing of 2^-24. */
  PolyUOp *exp = binary(ctx, POLY_OP_MAX, u, shr(ctx, mag, 23), weakint(ctx, 113));
  PolyUOp *offset = shl(ctx, binary(ctx, POLY_OP_ADD, u, exp, weakint(ctx, 13)), 23);
  PolyUOp *bias = bitcast(ctx, offset, POLY_FLOAT32);
  PolyUOp *shift = binary(ctx, POLY_OP_ADD, POLY_FLOAT32, bitcast(ctx, mag, POLY_FLOAT32), bias);
  PolyUOp *finite;
  if (pack) {
    /* The low bits count 0..2048 units. Adding to the exponent propagates a carry. */
    PolyUOp *units = binary(ctx, POLY_OP_AND, u, bitcast(ctx, shift, u), weakint(ctx, 4095));
    PolyUOp *base = shl(ctx, binary(ctx, POLY_OP_SUB, u, exp, weakint(ctx, 113)), 10);
    finite = binary(ctx, POLY_OP_ADD, u, units, base);
  } else {
    if (float_ctx()->may_reassociate) {
      /* WGSL can cancel (x+b)-b. The rounded sum still has the bias
       * exponent, so recover b from that sum to keep the rounding. */
      PolyUOp *exp_bits = binary(ctx, POLY_OP_AND, u, bitcast(ctx, shift, u), weakint(ctx, 0x7f800000));
      bias = bitcast(ctx, exp_bits, POLY_FLOAT32);
    }
    finite = bitcast(ctx, binary(ctx, POLY_OP_SUB, POLY_FLOAT32, shift, bias), u);
  }

  /* 65520 rounds to infinity. A quiet bit preserves NaNs whose entire
   * payload would be discarded. */
  PolyUOp *payload = binary(
      ctx, POLY_OP_AND, u, pack ? shr(ctx, mag, 13) : mag, weakint(ctx, pack ? 0x1ff : 0x3fe000)
  );
  PolyUOp *nan = binary(ctx, POLY_OP_OR, u, payload, weakint(ctx, pack ? 0x7e00 : 0x7fc00000));
  PolyUOp *special = where(
      ctx, u, cmp(ctx, POLY_OP_CMPLT, weakint(ctx, 0x7f800000), mag), nan,
      weakint(ctx, pack ? 0x7c00 : 0x7f800000)
  );
  PolyDType out = pack ? POLY_UINT16 : u;
  PolyUOp *val = where(
      ctx, out, cmp(ctx, POLY_OP_CMPLT, mag, weakint(ctx, 0x477ff000)), cast(ctx, finite, out),
      cast(ctx, special, out)
  );
  PolyUOp *signed_val = binary(ctx, POLY_OP_OR, out, cast(ctx, sign, out), val);
  return pack ? signed_val : bitcast(ctx, signed_val, POLY_FLOAT32);
}

/* Tinygrad 2026-08-22/a9069c177a9d codegen/decomp/dtype.py:f2f. */
static PolyUOp *f2f(PolyCtx *ctx, PolyUOp *v, PolyDType from, PolyDType to) {
  int fe = 0, fm = 0, te = 0, tm = 0;
  if (!poly_dtype_finfo(from, &fe, &fm) || !poly_dtype_finfo(to, &te, &tm)) return NULL;
  int fs = from.bitsize, ts = to.bitsize;
  int fb = exponent_bias(from), tb = exponent_bias(to);
  PolyDType from_uint = f2f_dt(from), to_uint = f2f_dt(to);

  if (fs < ts && fe <= te && fm < tm) {
    PolyUOp *sign =
        shl(ctx,
            cast(
                ctx, binary(ctx, POLY_OP_AND, from_uint, v, weakint(ctx, INT64_C(1) << (fs - 1))),
                to_uint
            ),
            ts - fs);
    PolyUOp *nosign = cast(
        ctx,
        binary(
            ctx, POLY_OP_AND, from_uint, v, weakint(ctx, (int64_t)((UINT64_C(1) << (fs - 1)) - 1))
        ),
        to_uint
    );
    PolyUOp *exp = shr(ctx, nosign, fm);
    PolyUOp *shifted = shl(ctx, nosign, tm - fm);
    PolyUOp *norm = binary(ctx, POLY_OP_ADD, to_uint, shifted, shl(ctx, weakint(ctx, tb - fb), tm));
    PolyUOp *nan = binary(
        ctx, POLY_OP_OR, to_uint, shifted, shl(ctx, weakint(ctx, (INT64_C(1) << te) - 1), tm)
    );
    if (poly_dtype_is_fp8_fnuz(from)) {
      PolyUOp *fnuz_nan = binary(
          ctx, POLY_OP_AND, POLY_BOOL, ne(ctx, sign, weakint(ctx, 0)),
          eq(ctx, nosign, weakint(ctx, 0))
      );
      PolyUOp *qnan = binary(
          ctx, POLY_OP_OR, to_uint, shl(ctx, weakint(ctx, (INT64_C(1) << te) - 1), tm),
          shl(ctx, weakint(ctx, 1), tm - 1)
      );
      PolyUOp *magnitude =
          where(ctx, to_uint, eq(ctx, exp, weakint(ctx, 0)), weakint(ctx, 0), norm);
      return bitcast(
          ctx,
          where(ctx, to_uint, fnuz_nan, qnan, binary(ctx, POLY_OP_OR, to_uint, sign, magnitude)), to
      );
    }
    PolyUOp *is_nan = dtype_is(from, POLY_FP8E4M3)
                          ? eq(ctx, nosign, weakint(ctx, (INT64_C(1) << (fm + fe)) - 1))
                          : eq(ctx, exp, weakint(ctx, (INT64_C(1) << fe) - 1));
    PolyUOp *tiny = weakint(ctx, 0);
    if (dtype_is(from, POLY_FLOAT16) && dtype_is(to, POLY_FLOAT32)) {
      /* Every half subnormal is an exact integer multiple of 2^-24. */
      tiny = bitcast(
          ctx, binary(ctx, POLY_OP_MUL, to, cast(ctx, nosign, to), weakfloat(ctx, 0x1p-24)), to_uint
      );
    }
    PolyUOp *magnitude = where(
        ctx, to_uint, eq(ctx, exp, weakint(ctx, 0)), tiny, where(ctx, to_uint, is_nan, nan, norm)
    );
    return bitcast(ctx, binary(ctx, POLY_OP_OR, to_uint, sign, magnitude), to);
  }

  if (dtype_is(to, POLY_FLOAT16) && dtype_is(from, POLY_FLOAT32)) return round_half(ctx, v, true);
  if (fs > ts && fe >= te && fm > tm) {
    PolyUOp *bits = bitcast(ctx, f2f_clamp(ctx, bitcast(ctx, v, from), to), from_uint);
    PolyUOp *sign = binary(
        ctx, POLY_OP_AND, from_uint, shr(ctx, bits, fs - ts), weakint(ctx, INT64_C(1) << (ts - 1))
    );
    /* Python's signless mask is representable even for f64; construct it
     * unsigned so the intermediate 1<<63 never overflows signed C arithmetic. */
    PolyUOp *nosign = binary(
        ctx, POLY_OP_AND, from_uint, bits, weakint(ctx, (int64_t)((UINT64_C(1) << (fs - 1)) - 1))
    );
    PolyUOp *norm = cast(
        ctx,
        binary(
            ctx, POLY_OP_SUB, from_uint, rne(ctx, nosign, fm - tm),
            /* FNUZ can have the larger bias (f16 -> e5m2fnuz: -1 * 4).
             * finfo bounds keep this product representable; negative shifts
             * of signed values are undefined in C, unlike Python integers. */
            weakint(ctx, (int64_t)(fb - tb) * (INT64_C(1) << tm))
        ),
        to_uint
    );
    PolyUOp *exp = binary(
        ctx, POLY_OP_AND, from_uint, shr(ctx, bits, fm), weakint(ctx, (INT64_C(1) << fe) - 1)
    );
    PolyUOp *underflow = cmp(ctx, POLY_OP_CMPLT, exp, weakint(ctx, 1 + fb - tb));
    PolyUOp *nan_mantissa = dtype_is(to, POLY_FP8E4M3)
                                ? weakint(ctx, (INT64_C(1) << tm) - 1)
                                : binary(
                                      ctx, POLY_OP_AND, from_uint, shr(ctx, nosign, fm - tm),
                                      weakint(ctx, (INT64_C(1) << tm) - 1)
                                  );
    PolyUOp *nan = cast(
        ctx,
        binary(
            ctx, POLY_OP_OR, from_uint, binary(ctx, POLY_OP_OR, from_uint, sign, nan_mantissa),
            shl(ctx, weakint(ctx, (INT64_C(1) << te) - 1), tm)
        ),
        to_uint
    );
    bool fnuz = poly_dtype_is_fp8_fnuz(to);
    PolyUOp *finite = binary(
        ctx, POLY_OP_OR, to_uint, cast(ctx, sign, to_uint),
        fnuz ? norm : where(ctx, to_uint, underflow, weakint(ctx, 0), norm)
    );
    PolyUOp *is_nan = eq(ctx, exp, weakint(ctx, (INT64_C(1) << fe) - 1));
    return fnuz
               /* FNUZ has no signed zero: bit 7 alone encodes NaN. */
               ? where(
                     ctx, to_uint, is_nan, shl(ctx, weakint(ctx, 1), ts - 1),
                     where(ctx, to_uint, underflow, weakint(ctx, 0), finite)
                 )
               : where(ctx, to_uint, is_nan, nan, finite);
  }
  return NULL;
}

static PolyUOp *rewrite_index(PolyCtx *ctx, PolyUOp *idx, PolyFloatDecompContext *fctx) {
  return poly_graph_rewrite_ctx_ex(ctx, idx, poly_pm_float_decomp(), fctx, true);
}

static PolyUOp *f2f_load(PolyCtx *ctx, PolyUOp *load, PolyDType from, PolyDType to) {
  PolyFloatDecompContext fctx = {.from = from, .to = to};
  PolyUOp *idx = rewrite_index(ctx, load->src[0], &fctx);
  int64_t lanes = poly_uop_max_numel(ctx, load);
  if (!idx || lanes < 1 || lanes > INT32_MAX) return NULL;
  if (lanes == 1) {
    PolyUOp **src = malloc((size_t)load->n_src * sizeof(*src));
    if (!src) return NULL;
    memcpy(src, load->src, (size_t)load->n_src * sizeof(*src));
    src[0] = idx;
    PolyUOp *raw = replace(ctx, load, f2f_dt(from), src);
    free(src);
    return f2f(ctx, raw, from, to);
  }
  PolyUOp **values = malloc((size_t)lanes * sizeof(*values));
  PolyUOp **src = malloc((size_t)load->n_src * sizeof(*src));
  if (!values || !src) {
    free(values);
    free(src);
    return NULL;
  }
  memcpy(src, load->src, (size_t)load->n_src * sizeof(*src));
  for (int64_t i = 0; i < lanes; i++) {
    src[0] = poly_reindex(ctx, idx, (int)i, 1);
    PolyUOp *raw = src[0] ? replace(ctx, load, f2f_dt(from), src) : NULL;
    values[i] = raw ? f2f(ctx, raw, from, to) : NULL;
    if (!values[i]) {
      free(values);
      free(src);
      return NULL;
    }
  }
  PolyUOp *ret = poly_uop_stack(ctx, values, (int)lanes);
  free(values);
  free(src);
  return ret;
}

static PolyUOp *f2f_store(
    PolyCtx *ctx,
    PolyUOp *store,
    PolyUOp *idx,
    PolyUOp *val,
    PolyDType from,
    PolyDType to
) {
  int64_t lanes = poly_uop_max_numel(ctx, val);
  if (store->n_src != 2 || lanes < 1 || lanes > UINT16_MAX) return NULL;
  PolyUOp *single = NULL;
  PolyUOp **stores = lanes == 1 ? &single : malloc((size_t)lanes * sizeof(*stores));
  if (!stores) return NULL;
  PolyUOp *ret = NULL;
  for (int i = 0; i < lanes; i++) {
    PolyUOp *v = val, *address = idx;
    if (lanes > 1) {
      PolyUOp *lane = weakint(ctx, i);
      v = poly_uop_index(ctx, val, &lane, 1);
      address = poly_reindex(ctx, idx, i, 1);
    }
    if (!v || !address) goto done;
    /* A terminal CAST, including a lane of a STACK, rounds once here.
     * Other consumers of that same CAST still need the rounded value. */
    if (dtype_is(v->dtype, from)) {
      if (v->op != POLY_OP_CAST || v->n_src != 1) goto done;
      v = cast(ctx, v->src[0], to);
    }
    PolyUOp *bits = v ? bitcast(ctx, v, f2f_dt(to)) : NULL;
    PolyUOp *value = bits ? f2f(ctx, bits, to, from) : NULL;
    if (!value || !(stores[i] = replace(ctx, store, store->dtype, (PolyUOp *[]){address, value})))
      goto done;
  }
  ret = poly_uop_group(ctx, stores, (int)lanes);
done:
  if (stores != &single) free(stores);
  return ret;
}

static PolyUOp *float_define(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  PolyFloatDecompContext *fctx = float_ctx();
  if (!fctx || !dtype_is(x->dtype, fctx->from)) return NULL;
  PolyArg arg = x->arg;
  PolyParamArg param;
  if (arg.kind == POLY_ARG_PARAM && arg.param) {
    param = *arg.param;
    param.dtype = f2f_dt(fctx->from);
    arg = poly_arg_param(&param);
  }
  return clone(ctx, x, f2f_dt(fctx->from), NULL, arg, x->tag, poly_arg_dtype(fctx->from));
}

static PolyUOp *float_index(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  PolyFloatDecompContext *fctx = float_ctx();
  /* v0.14.0 pm_float_decomp: slices of LOAD/STACK are value selection,
   * not storage views. The value-conversion rules own both operations. */
  if (!fctx || !dtype_is(x->dtype, fctx->from) || x->n_src < 1 || x->src[0]->op == POLY_OP_LOAD ||
      x->src[0]->op == POLY_OP_STACK)
    return NULL;
  PolyUOp **src = malloc((size_t)x->n_src * sizeof(*src));
  if (!src) return NULL;
  memcpy(src, x->src, (size_t)x->n_src * sizeof(*src));
  src[0] = rewrite_index(ctx, x->src[0], fctx);
  PolyUOp *ret =
      src[0] ? clone(ctx, x, f2f_dt(fctx->from), src, x->arg, x->tag, poly_arg_dtype(fctx->from))
             : NULL;
  free(src);
  return ret;
}

static PolyUOp *float_load(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  PolyFloatDecompContext *fctx = float_ctx();
  return fctx && dtype_is(x->dtype, fctx->from) && x->n_src >= 1
             ? f2f_load(ctx, x, fctx->from, fctx->to)
             : NULL;
}

static PolyUOp *float_bitcast_load(PolyCtx *ctx, PolyUOp *bc, const PolyBindings *b) {
  PolyFloatDecompContext *fctx = float_ctx();
  PolyUOp *load = poly_bind(b, "ld");
  if (!fctx || !load || !dtype_is(load->dtype, fctx->from) || load->n_src < 1) return NULL;
  PolyUOp *idx = rewrite_index(ctx, load->src[0], fctx);
  PolyUOp **src = malloc((size_t)load->n_src * sizeof(*src));
  if (!idx || !src) {
    free(src);
    return NULL;
  }
  memcpy(src, load->src, (size_t)load->n_src * sizeof(*src));
  src[0] = idx;
  PolyUOp *raw = replace(ctx, load, f2f_dt(fctx->from), src);
  free(src);
  return raw ? bitcast(ctx, raw, bc->dtype) : NULL;
}

static PolyUOp *float_bitcast_from(PolyCtx *ctx, PolyUOp *bc, const PolyBindings *b) {
  PolyFloatDecompContext *fctx = float_ctx();
  PolyUOp *x = poly_bind(b, "x");
  if (!fctx || !x || !dtype_is(x->dtype, fctx->to) || bc->dtype.bitsize != fctx->from.bitsize)
    return NULL;
  PolyUOp *converted = f2f(ctx, bitcast(ctx, x, f2f_dt(fctx->to)), fctx->to, fctx->from);
  if (!converted) return NULL;
  PolyUOp *src[] = {converted};
  return replace(ctx, bc, bc->dtype, src);
}

static PolyUOp *float_bitcast_to(PolyCtx *ctx, PolyUOp *bc, const PolyBindings *b) {
  PolyFloatDecompContext *fctx = float_ctx();
  PolyUOp *x = poly_bind(b, "x");
  return fctx && x && dtype_is(bc->dtype, fctx->from)
             ? f2f(ctx, bitcast(ctx, x, f2f_dt(fctx->from)), fctx->from, fctx->to)
             : NULL;
}

static PolyUOp *float_cast(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  PolyFloatDecompContext *fctx = float_ctx();
  PolyUOp *val = poly_bind(b, "val");
  if (!fctx || !val || !dtype_is(x->dtype, fctx->from)) return NULL;
  PolyUOp *wide = cast(ctx, val, fctx->to);
  return dtype_is(fctx->from, POLY_FLOAT16)
             ? round_half(ctx, bitcast(ctx, wide, POLY_UINT32), false)
             : f2f_clamp(ctx, wide, fctx->from);
}

static PolyUOp *float_op(PolyCtx *ctx, PolyUOp *x, const PolyBindings *b) {
  (void)b;
  PolyFloatDecompContext *fctx = float_ctx();
  if (!fctx || !dtype_is(x->dtype, fctx->from)) return NULL;
  PolyUOp **src = x->n_src ? malloc((size_t)x->n_src * sizeof(*src)) : NULL;
  if (x->n_src && !src) return NULL;
  for (int i = 0; i < x->n_src; i++)
    src[i] = dtype_is(x->src[i]->dtype, fctx->from) ? cast(ctx, x->src[i], fctx->to) : x->src[i];
  PolyUOp *ret = replace(ctx, x, fctx->to, src);
  free(src);
  return ret;
}

static bool tagged_float(PolyUOp *idx, PolyDType dtype) {
  return idx && idx->tag_arg.kind == POLY_ARG_DTYPE && dtype_is(idx->tag_arg.dtype, dtype);
}

static PolyUOp *float_store(PolyCtx *ctx, PolyUOp *st, const PolyBindings *b) {
  PolyFloatDecompContext *fctx = float_ctx();
  PolyUOp *idx = poly_bind(b, "idx"), *val = poly_bind(b, "val");
  if (!fctx || !idx || !val) return NULL;
  /* A bitcast already provides the stored bits, including NaN payloads. */
  if (val->op == POLY_OP_BITCAST && val->n_src == 1 && dtype_is(val->dtype, fctx->from) &&
      tagged_float(idx, fctx->from)) {
    PolyUOp *bits = bitcast(ctx, val->src[0], f2f_dt(fctx->from));
    return bits ? poly_uop_replace_src(ctx, st, (PolyUOp *[]){idx, bits}) : NULL;
  }
  if (idx->op == POLY_OP_CAST && idx->n_src == 1) idx = idx->src[0];
  if (dtype_is(fctx->from, POLY_FLOAT16) && dtype_is(idx->dtype, fctx->from) &&
      dtype_is(val->dtype, fctx->from) && (val->op == POLY_OP_CAST || val->op == POLY_OP_STACK))
    idx = rewrite_index(ctx, idx, fctx);
  else if (!dtype_is(val->dtype, fctx->to))
    return NULL;
  return tagged_float(idx, fctx->from) ? f2f_store(ctx, st, idx, val, fctx->from, fctx->to) : NULL;
}

static _Thread_local PolyPatternMatcher *g_pm_float_decomp = NULL;

PolyPatternMatcher *poly_pm_float_decomp(void) {
  if (g_pm_float_decomp) return g_pm_float_decomp;
  PolyDType floats[] = {
      POLY_FP8E4M3, POLY_FP8E5M2,  POLY_FP8E4M3FNUZ, POLY_FP8E5M2FNUZ,
      POLY_FLOAT16, POLY_BFLOAT16, POLY_FLOAT32,     POLY_FLOAT64,
  };
  /* Backport tinygrad 6dfca0b79e (#18278): AFTER carries storage, not an
   * arithmetic value. Casting its first source destroys accumulator identity. */
  PolyOpSet float_ops = poly_opset_add(POLY_GROUP_ALU, POLY_OP_STACK);
  /* C stores the result dtype on literals as well as derived operations. */
  float_ops = poly_opset_add(poly_opset_add(float_ops, POLY_OP_INDEX), POLY_OP_CONST);
  PolyUPat *load = poly_upat_allow_any_len(poly_upat_op(POLY_OP_LOAD, NULL, 0, "ld"));
  PolyUPat *bitcast_load_src[] = {load};
  PolyUPat *float_src = poly_upat_dtype("x", floats, 8);
  PolyUPat *any_src = poly_upat_any("x");
  PolyUPat *cast_src[] = {poly_upat_any("val")};
  PolyUPat *store_src[] = {poly_upat_any("idx"), poly_upat_dtype("val", floats, 8)};
  PolyOpSet index_ops = poly_opset_add((PolyOpSet){{0, 0}}, POLY_OP_INDEX);
  index_ops = poly_opset_add(index_ops, POLY_OP_SHRINK);
  PolyRule rules[] = {
      {poly_upat_allow_any_len(poly_upat_ops(POLY_GROUP_DEFINES, NULL, 0, "x")), float_define},
      {poly_upat_allow_any_len(poly_upat_ops(index_ops, NULL, 0, "x")), float_index},
      {poly_upat_allow_any_len(poly_upat_op(POLY_OP_LOAD, NULL, 0, "x")), float_load},
      {poly_upat_op(POLY_OP_BITCAST, bitcast_load_src, 1, "bc"), float_bitcast_load},
      {poly_upat_op1(POLY_OP_BITCAST, float_src, "bc"), float_bitcast_from},
      {poly_upat_op1(POLY_OP_BITCAST, any_src, "bc"), float_bitcast_to},
      {poly_upat_op(POLY_OP_CAST, cast_src, 1, "x"), float_cast},
      {poly_upat_allow_any_len(poly_upat_ops(float_ops, NULL, 0, "x")), float_op},
      {poly_upat_op(POLY_OP_STORE, store_src, 2, "st"), float_store},
  };
  g_pm_float_decomp =
      poly_pm_thread_cache(poly_pm_new(rules, (int)(sizeof(rules) / sizeof(rules[0]))));
  return g_pm_float_decomp;
}

static bool dtype_needs_emulation(const PolyDTypeDecompsContext *dctx, PolyDType dtype) {
  int id = poly_dtype_id_by_name(dtype.name);
  return (id >= 0 && id < 31 && (dctx->emulated_mask & (1 << id))) ||
         !poly_renderer_supports_dtype(dctx->caps, dtype);
}

static PolyUOp *do_dtype_decomps(PolyCtx *ctx, PolyUOp *sink, const PolyBindings *b) {
  (void)b;
  PolyDTypeDecompsContext *dctx = poly_graph_rewrite_userctx();
  if (!dctx || !sink || sink->op != POLY_OP_SINK) return NULL;
  /* Match the SINK as a whole. A shared producer can occur under more
   * than one SINK and may already have been visited in this rewrite. */
  const PolyDType ordered[] = {POLY_INT64,       POLY_FP8E4M3, POLY_FP8E4M3FNUZ, POLY_FP8E5M2,
                               POLY_FP8E5M2FNUZ, POLY_FLOAT16, POLY_BFLOAT16};
  enum { N = sizeof(ordered) / sizeof(*ordered) };
  bool present[N] = {false};
  int n = 0;
  PolyUOp **topo = poly_uop_toposort_alloc(ctx, sink, &n);
  if (!topo) return NULL;
  for (int i = 0; i < n; i++) {
    PolyDType d = topo[i]->dtype;
    if (d.bitsize == 64)
      present[0] |= l2i_is_long(d);
    else if (d.bitsize == 8 || d.bitsize == 16)
      for (int j = 1; j < N; j++)
        if (d.priority == ordered[j].priority && dtype_is(d, ordered[j])) present[j] = true;
  }
  poly_uop_toposort_free(topo);

  PolyUOp *ret = sink;
  for (int j = 0; ret && j < N; j++) {
    if (!present[j] || !dtype_needs_emulation(dctx, ordered[j])) continue;
    PolyFloatDecompContext target = {
        .from = ordered[j], .to = POLY_FLOAT32,
        .may_reassociate = dctx->caps.device && !strcmp(dctx->caps.device, "WEBGPU")};
    PolyPatternMatcher *pm = j == 0 ? poly_pm_long_decomp() : poly_pm_float_decomp();
    ret = poly_graph_rewrite_ctx_ex(ctx, ret, pm, &target, true);
  }
  return ret != sink ? ret : NULL;
}

PolyPatternMatcher *poly_pm_dtype_decomps(void) {
  static _Thread_local PolyPatternMatcher *pm;
  if (pm) return pm;
  PolyNamedRule rules[] = {
      POLY_RULE(
          poly_upat_allow_any_len(poly_upat_op(POLY_OP_SINK, NULL, 0, "sink")), do_dtype_decomps
      ),
  };
  pm = poly_pm_thread_cache_scoped(&pm, poly_pm_new_named(rules, 1));
  return pm;
}
