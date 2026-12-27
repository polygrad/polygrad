/*
 * ops.c — Ops enum helpers and GroupOp bitmask sets
 *
 * Mirrors tinygrad's Ops enum and GroupOp class from uop/__init__.py
 */

#include "polygrad.h"

/* Keep C and PGIR IDs stable. Tinygrad v0.15's names and sort keys are
 * independent of those IDs. Local ops follow the shared sort keys. */
static const struct {
  const char *name;
  int value;
} ops[POLY_OP_COUNT] = {
    [POLY_OP_SPECIAL] = {"SPECIAL", 1},
    [POLY_OP_BUFFER] = {"BUFFER", 2},
    [POLY_OP_ALLOC] = {"ALLOC", 3},
    [POLY_OP_EXTERN] = {"EXTERN", 4},
    [POLY_OP_NOOP] = {"NOOP", 5},
    [POLY_OP_REWRITE_ERROR] = {"REWRITE_ERROR", 6},
    [POLY_OP_PARAM] = {"PARAM", 7},
    [POLY_OP_CALL] = {"CALL", 9},
    [POLY_OP_PROGRAM] = {"PROGRAM", 10},
    [POLY_OP_LINEAR] = {"LINEAR", 11},
    [POLY_OP_SOURCE] = {"SOURCE", 12},
    [POLY_OP_BINARY] = {"BINARY", 13},
    [POLY_OP_SINK] = {"SINK", 14},
    [POLY_OP_AFTER] = {"AFTER", 15},
    [POLY_OP_STACK] = {"STACK", 16},
    [POLY_OP_INDEX] = {"INDEX", 18},
    [POLY_OP_SHRINK] = {"SHRINK", 19},
    [POLY_OP_LOAD] = {"LOAD", 20},
    [POLY_OP_STORE] = {"STORE", 21},
    [POLY_OP_WMMA] = {"WMMA", 22},
    [POLY_OP_CAST] = {"CAST", 23},
    [POLY_OP_BITCAST] = {"BITCAST", 24},
    [POLY_OP_EXP2] = {"EXP2", 25},
    [POLY_OP_LOG2] = {"LOG2", 26},
    [POLY_OP_SIN] = {"SIN", 27},
    [POLY_OP_SQRT] = {"SQRT", 28},
    [POLY_OP_RECIPROCAL] = {"RECIP", 29},
    [POLY_OP_NEG] = {"NEG", 30},
    [POLY_OP_TRUNC] = {"TRUNC", 31},
    [POLY_OP_ADD] = {"ADD", 32},
    [POLY_OP_MUL] = {"MUL", 33},
    [POLY_OP_SHL] = {"SHL", 34},
    [POLY_OP_SHR] = {"SHR", 35},
    [POLY_OP_CDIV] = {"TRUNCDIV", 36},
    [POLY_OP_MAX] = {"MAX", 37},
    [POLY_OP_CMOD] = {"TRUNCMOD", 38},
    [POLY_OP_CMPLT] = {"CMPLT", 39},
    [POLY_OP_CMPNE] = {"CMPNE", 40},
    [POLY_OP_CMPEQ] = {"CMPEQ", 41},
    [POLY_OP_XOR] = {"XOR", 42},
    [POLY_OP_OR] = {"OR", 43},
    [POLY_OP_AND] = {"AND", 44},
    [POLY_OP_THREEFRY] = {"THREEFRY", 45},
    [POLY_OP_SUB] = {"SUB", 46},
    [POLY_OP_FDIV] = {"FDIV", 47},
    [POLY_OP_POW] = {"POW", 48},
    [POLY_OP_FLOORDIV] = {"DIV", 49},
    [POLY_OP_FLOORMOD] = {"MOD", 50},
    [POLY_OP_WHERE] = {"WHERE", 51},
    [POLY_OP_MULACC] = {"MULACC", 52},
    [POLY_OP_BARRIER] = {"BARRIER", 53},
    [POLY_OP_RANGE] = {"RANGE", 54},
    [POLY_OP_IF] = {"IF", 55},
    [POLY_OP_END] = {"END", 56},
    [POLY_OP_ENDIF] = {"ENDIF", 57},
    [POLY_OP_CONST] = {"CONST", 59},
    [POLY_OP_CONTIGUOUS_BACKWARD] = {"CONTIGUOUS_BACKWARD", 60},
    [POLY_OP_DETACH] = {"DETACH", 61},
    [POLY_OP_STAGE] = {"STAGE", 62},
    [POLY_OP_COPY] = {"COPY", 63},
    [POLY_OP_MSELECT] = {"MSELECT", 64},
    [POLY_OP_MSTACK] = {"MSTACK", 65},
    [POLY_OP_RESHAPE] = {"RESHAPE", 67},
    [POLY_OP_PERMUTE] = {"PERMUTE", 68},
    [POLY_OP_EXPAND] = {"EXPAND", 69},
    [POLY_OP_PAD] = {"PAD", 70},
    [POLY_OP_REDUCE] = {"REDUCE", 72},
    [POLY_OP_ALLREDUCE] = {"ALLREDUCE", 73},
    [POLY_OP_FUNCTION] = {"FUNCTION", 75},
    [POLY_OP_GROUP] = {"GROUP", 76},
    [POLY_OP_TUPLE] = {"TUPLE", 77},
    [POLY_OP_GETTUPLE] = {"GETTUPLE", 78},
    [POLY_OP_CUSTOM] = {"CUSTOM", 79},
    [POLY_OP_CUSTOMI] = {"CUSTOMI", 80},
    [POLY_OP_INS] = {"INS", 81},
    [POLY_OP_CONTIGUOUS] = {"CONTIGUOUS", 82},
    [POLY_OP_CUSTOM_FUNCTION] = {"CUSTOM_FUNCTION", 83},
    [POLY_OP_FLIP] = {"FLIP", 84},
    [POLY_OP_UNSHARD] = {"UNSHARD", 85},
    [POLY_OP_UNIQUE] = {"UNIQUE", 86},
    [POLY_OP_DEVICE] = {"DEVICE", 87},
};

const char *poly_op_name(PolyOps op) {
  return op > 0 && op < POLY_OP_COUNT ? ops[op].name : NULL;
}

int poly_op_value(PolyOps op) {
  return op > 0 && op < POLY_OP_COUNT ? ops[op].value : (int)op;
}

/* GroupOp bitmask construction helper */

#define OPSET(...)                                                                                 \
  opset_build((PolyOps[]){__VA_ARGS__}, sizeof((PolyOps[]){__VA_ARGS__}) / sizeof(PolyOps))

static PolyOpSet opset_build(const PolyOps *ops, int n) {
  PolyOpSet s = {{0, 0}};
  for (int i = 0; i < n; i++) {
    s.bits[ops[i] / 64] |= (uint64_t)1 << (ops[i] % 64);
  }
  return s;
}

/* GroupOp sets (mirrors tinygrad GroupOp from uop/__init__.py) */

PolyOpSet POLY_GROUP_UNARY = {{0, 0}};
PolyOpSet POLY_GROUP_BINARY = {{0, 0}};
PolyOpSet POLY_GROUP_TERNARY = {{0, 0}};
PolyOpSet POLY_GROUP_BROADCASTABLE = {{0, 0}};
PolyOpSet POLY_GROUP_ALU = {{0, 0}};
PolyOpSet POLY_GROUP_ELEMENTWISE = {{0, 0}};
PolyOpSet POLY_GROUP_MOVEMENT = {{0, 0}};
PolyOpSet POLY_GROUP_COMMUTATIVE = {{0, 0}};
PolyOpSet POLY_GROUP_ASSOCIATIVE = {{0, 0}};
PolyOpSet POLY_GROUP_IDEMPOTENT = {{0, 0}};
PolyOpSet POLY_GROUP_COMPARISON = {{0, 0}};
PolyOpSet POLY_GROUP_UNSAFEPAD = {{0, 0}};
PolyOpSet POLY_GROUP_DEFINES = {{0, 0}};
PolyOpSet POLY_GROUP_IRREDUCIBLE = {{0, 0}};

static bool g_group_ops_initialized = false;

void poly_init_group_ops(void);

__attribute__((constructor)) void poly_init_group_ops(void) {
  if (g_group_ops_initialized) return;
  g_group_ops_initialized = true;
#define SET(name, ...) name = OPSET(__VA_ARGS__)

  SET(POLY_GROUP_UNARY, POLY_OP_EXP2, POLY_OP_LOG2, POLY_OP_SIN, POLY_OP_SQRT, POLY_OP_RECIPROCAL,
      POLY_OP_NEG, POLY_OP_TRUNC);

  SET(POLY_GROUP_BINARY, POLY_OP_ADD, POLY_OP_MUL, POLY_OP_IDIV, POLY_OP_MAX, POLY_OP_MOD,
      POLY_OP_CMPLT, POLY_OP_CMPNE, POLY_OP_CMPEQ, POLY_OP_XOR, POLY_OP_SHL, POLY_OP_SHR,
      POLY_OP_OR, POLY_OP_AND, POLY_OP_THREEFRY, POLY_OP_SUB, POLY_OP_FDIV, POLY_OP_POW,
      POLY_OP_FLOORDIV, POLY_OP_FLOORMOD);

  SET(POLY_GROUP_TERNARY, POLY_OP_WHERE, POLY_OP_MULACC);

  POLY_GROUP_BROADCASTABLE = poly_opset_union(POLY_GROUP_BINARY, POLY_GROUP_TERNARY);

  POLY_GROUP_ALU =
      poly_opset_union(poly_opset_union(POLY_GROUP_UNARY, POLY_GROUP_BINARY), POLY_GROUP_TERNARY);

  POLY_GROUP_ELEMENTWISE = poly_opset_union(POLY_GROUP_ALU, OPSET(POLY_OP_CAST, POLY_OP_BITCAST));

  SET(POLY_GROUP_MOVEMENT, POLY_OP_RESHAPE, POLY_OP_EXPAND, POLY_OP_PERMUTE, POLY_OP_PAD,
      POLY_OP_SHRINK, POLY_OP_FLIP);

  SET(POLY_GROUP_COMMUTATIVE, POLY_OP_ADD, POLY_OP_MUL, POLY_OP_MAX, POLY_OP_CMPNE, POLY_OP_CMPEQ,
      POLY_OP_XOR, POLY_OP_AND, POLY_OP_OR);

  SET(POLY_GROUP_ASSOCIATIVE, POLY_OP_ADD, POLY_OP_MUL, POLY_OP_XOR, POLY_OP_AND, POLY_OP_OR,
      POLY_OP_MAX);

  SET(POLY_GROUP_IDEMPOTENT, POLY_OP_OR, POLY_OP_AND, POLY_OP_MAX);

  SET(POLY_GROUP_COMPARISON, POLY_OP_CMPLT, POLY_OP_CMPNE, POLY_OP_CMPEQ);

  SET(POLY_GROUP_UNSAFEPAD, POLY_OP_RECIPROCAL, POLY_OP_LOG2, POLY_OP_EXP2, POLY_OP_IDIV,
      POLY_OP_MOD, POLY_OP_FLOORDIV, POLY_OP_FLOORMOD, POLY_OP_POW);

  SET(POLY_GROUP_DEFINES, POLY_OP_PARAM, POLY_OP_BUFFER, POLY_OP_ALLOC, POLY_OP_EXTERN);

  SET(POLY_GROUP_IRREDUCIBLE, POLY_OP_CONST, POLY_OP_SPECIAL, POLY_OP_RANGE, POLY_OP_PARAM);

#undef SET
}
