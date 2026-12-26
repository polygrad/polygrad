"""dtypes -- port of tinygrad's dtype.py for polygrad."""

from __future__ import annotations
from typing import Final, ClassVar, Callable, Literal, Union
import math
import struct
import ctypes
import functools
from dataclasses import dataclass, fields
from enum import Enum, auto


from . import _ffi
from .helpers import DEFAULT_FLOAT, DEFAULT_INT


class ConstFloat(float):
    """Float subclass that distinguishes -0.0 from 0.0 and where nan == nan."""
    __slots__ = ('bits',)
    bits: int

    def __new__(cls, v: float):
        obj = super().__new__(cls, v)
        obj.bits = struct.unpack('<Q', struct.pack('<d', v))[0]
        return obj

    def __eq__(self, other):
        if self is other:
            return True
        if isinstance(other, float) and math.isnan(self) and math.isnan(other):
            return True
        return float.__eq__(self, other)

    def __hash__(self):
        return hash(self.bits)

    def __repr__(self):
        return f"ConstFloat({float.__repr__(self)})"

    def __str__(self):
        return float.__repr__(self)


class InvalidType:
    _instance: ClassVar['InvalidType | None'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = object.__new__(cls)
        return cls._instance

    def __eq__(self, other):
        return self is other

    def __lt__(self, other):
        return self is not other

    def __gt__(self, other):
        return self is not other

    def __hash__(self):
        return id(self)

    def __repr__(self):
        return "Invalid"

    def __reduce__(self):
        return (InvalidType, ())

    def __format__(self, spec):
        return "Invalid"


Invalid = InvalidType()

PyConst = Union[float, int, bool]
ConstType = Union[PyConst, InvalidType]

FmtStr = Literal['?', 'b', 'B', 'h', 'H', 'i', 'I', 'q', 'Q', 'e', 'f', 'd']


class DTypeMetaClass(type):
    dcache: dict = {}

    def __call__(cls, *args, **kwargs):
        ret = DTypeMetaClass.dcache.get(args, None)
        if ret is not None:
            return ret
        DTypeMetaClass.dcache[args] = ret = super().__call__(*args)
        return ret


class AddrSpace(Enum):
    def __repr__(self):
        return str(self)
    GLOBAL = auto()
    LOCAL = auto()
    REG = auto()
    ALU = auto()


@dataclass(frozen=True, eq=False)
class DType(metaclass=DTypeMetaClass):
    priority: int
    bitsize: int
    name: str
    fmt: FmtStr | None

    @property
    def itemsize(self) -> int:
        return (self.bitsize + 7) // 8

    @staticmethod
    def new(priority: int, bitsize: int, name: str, fmt):
        return DType(priority, bitsize, name, fmt)

    def __reduce__(self):
        return type(self), tuple(getattr(self, f.name) for f in fields(self))

    def __repr__(self):
        return f"dtypes.{self.name}"

    def __lt__(self, o):
        return (self.priority, self.bitsize, self.name, self.fmt) < \
               (o.priority, o.bitsize, o.name, o.fmt)

    @functools.cached_property
    def min(self):
        if dtypes.is_int(self):
            return 0 if dtypes.is_unsigned(self) else -2 ** (self.bitsize - 1)
        return -self.max if dtypes.is_float(self) else False

    @functools.cached_property
    def max(self):
        if dtypes.is_int(self):
            return 2 ** self.bitsize - 1 + self.min
        if self in (dtypes.fp8e4m3, dtypes.fp8e4m3fnuz, dtypes.fp8e5m2fnuz):
            return {dtypes.fp8e4m3: 448., dtypes.fp8e4m3fnuz: 240., dtypes.fp8e5m2fnuz: 57344.}[self]
        return float("inf") if dtypes.is_float(self) else True

    def const(self, val):
        if isinstance(val, tuple):
            return tuple(map(self.const, val))
        if isinstance(val, InvalidType):
            return val
        if self in dtypes.ints:
            if isinstance(val, float) and not math.isfinite(val):
                return 0 if math.isnan(val) else self.max if val > 0 else self.min
            return truncate[self](int(val))
        if dtypes.is_float(self):
            if isinstance(val, float) and math.isnan(val):
                val = math.nan
            return ConstFloat(truncate.get(self, float)(float(val)))
        return bool(val) if dtypes.is_bool(self) else int(val)


class DTypes:
    @staticmethod
    @functools.cache
    def is_float(x) -> bool:
        if isinstance(x, str):
            return x in _FLOAT_NAMES
        return x in (dtypes.floats + (dtypes.weakfloat,))

    @staticmethod
    @functools.cache
    def is_int(x) -> bool:
        if isinstance(x, str):
            return x in _INT_NAMES
        return x in dtypes.wints

    @staticmethod
    @functools.cache
    def is_unsigned(x) -> bool:
        if isinstance(x, str):
            return x in _UINT_NAMES
        return x in dtypes.uints

    @staticmethod
    def is_bool(x) -> bool:
        if isinstance(x, str):
            return x == 'bool'
        return x == dtypes.bool

    @staticmethod
    def from_py(x):
        if isinstance(x, (bool, InvalidType)):
            return dtypes.bool
        if isinstance(x, float):
            return dtypes.weakfloat
        if isinstance(x, int):
            return dtypes.weakint
        if isinstance(x, (list, tuple)):
            dt = max((dtypes.from_py(v) for v in x), default=dtypes.weakfloat)
            if dt is not dtypes.weakint:
                return strong_dtype(dt)
            ints = [v for v in x if isinstance(v, int)]
            return commit_int(min(ints), max(ints))
        raise RuntimeError(f"Could not infer dtype of {x} with type {type(x)}")

    @staticmethod
    def finfo(dtype):
        if not dtypes.is_float(dtype):
            raise ValueError(f"{dtype} is not a floating point type")
        return {dtypes.float16: (5, 10), dtypes.bfloat16: (8, 7),
                dtypes.float32: (8, 23), dtypes.float64: (11, 52),
                dtypes.fp8e4m3: (4, 3), dtypes.fp8e5m2: (5, 2),
                dtypes.fp8e4m3fnuz: (4, 3), dtypes.fp8e5m2fnuz: (5, 2)}[dtype]

    void: Final[DType] = DType.new(-1, 0, "void", None)
    weakint: Final[DType] = DType.new(0, 800, "weakint", None)
    bool: Final[DType] = DType.new(0, 1, "bool", '?')
    int8: Final[DType] = DType.new(1, 8, "i8", 'b')
    uint8: Final[DType] = DType.new(2, 8, "u8", 'B')
    int16: Final[DType] = DType.new(3, 16, "i16", 'h')
    uint16: Final[DType] = DType.new(4, 16, "u16", 'H')
    int32: Final[DType] = DType.new(5, 32, "i32", 'i')
    uint32: Final[DType] = DType.new(6, 32, "u32", 'I')
    int64: Final[DType] = DType.new(7, 64, "i64", 'q')
    uint64: Final[DType] = DType.new(8, 64, "u64", 'Q')
    weakfloat: Final[DType] = DType.new(9, 800, "weakfloat", None)
    fp8e4m3: Final[DType] = DType.new(10, 8, "fp8e4m3", None)
    fp8e5m2: Final[DType] = DType.new(11, 8, "fp8e5m2", None)
    fp8e4m3fnuz: Final[DType] = DType.new(10, 8, "fp8e4m3fnuz", None)
    fp8e5m2fnuz: Final[DType] = DType.new(11, 8, "fp8e5m2fnuz", None)
    float16: Final[DType] = DType.new(12, 16, "f16", 'e')
    bfloat16: Final[DType] = DType.new(13, 16, "bf16", None)
    float32: Final[DType] = DType.new(14, 32, "f32", 'f')
    float64: Final[DType] = DType.new(15, 64, "f64", 'd')

    f16 = half = float16
    bf16 = bfloat16
    f32 = float = float32
    f64 = double = float64
    u8 = uchar = uint8
    u16 = ushort = uint16
    u32 = uint = uint32
    u64 = ulong = uint64
    i8 = char = int8
    i16 = short = int16
    i32 = int = int32
    i64 = long = int64

    @property
    def default_float(self): return to_dtype(DEFAULT_FLOAT.value)

    @property
    def default_int(self): return to_dtype(DEFAULT_INT.value)

    fp8_ocp = (fp8e4m3, fp8e5m2)
    fp8_fnuz = (fp8e4m3fnuz, fp8e5m2fnuz)
    fp8s = fp8_ocp + fp8_fnuz
    floats = fp8s + (float16, bfloat16, float32, float64)
    int8s = (uint8, int8)
    int16s = (uint16, int16)
    int32s = (uint32, int32)
    int64s = (uint64, int64)
    uints = (uint8, uint16, uint32, uint64)
    sints = (int8, int16, int32, int64)
    ints = uints + sints
    wints = ints + (weakint,)
    weaks = (weakint, weakfloat)
    all = floats + ints + (bool,)


dtypes = DTypes()

DTypeLike = Union[str, DType]


def to_dtype(dtype):
    return dtype if isinstance(dtype, DType) else getattr(dtypes, dtype.lower())


def strong_dtype(dtype):
    return {dtypes.weakint: dtypes.default_int,
            dtypes.weakfloat: dtypes.default_float}.get(dtype, dtype)


def commit_int(lo, hi, default_int=None):
    if lo < -(1 << 63) or hi >= (1 << 64):
        raise OverflowError(f'integer interval [{lo}, {hi}] exceeds storage width')
    if hi >= 1 << 63:
        return dtypes.uint64 if lo >= 0 else dtypes.int64
    default = -1 if default_int is None else _DTYPE_IDS[INVERSE_DTYPES_DICT[to_dtype(default_int).name]]
    return getattr(dtypes, _DTYPE_NAMES[_ffi._lib.poly_commit_int_id(lo, hi, default)])


def weak_dtype(dtype):
    return dtypes.weakfloat if dtypes.is_float(dtype) else \
           dtypes.weakint if dtypes.is_int(dtype) else dtype


# Current tinygrad dtype.py:171-188 promotion lattice.
promo_lattice = {
    dtypes.bool: [dtypes.weakint],
    dtypes.weakint: [dtypes.int8, dtypes.uint8],
    dtypes.int8: [dtypes.int16],
    dtypes.int16: [dtypes.int32],
    dtypes.int32: [dtypes.int64],
    dtypes.int64: [dtypes.weakfloat],
    dtypes.uint8: [dtypes.int16, dtypes.uint16],
    dtypes.uint16: [dtypes.int32, dtypes.uint32],
    dtypes.uint32: [dtypes.int64, dtypes.uint64],
    dtypes.uint64: [dtypes.weakfloat],
    dtypes.weakfloat: [dtypes.fp8e4m3, dtypes.fp8e5m2,
                       dtypes.fp8e4m3fnuz, dtypes.fp8e5m2fnuz],
    dtypes.fp8e4m3: [dtypes.float16, dtypes.bfloat16],
    dtypes.fp8e5m2: [dtypes.float16, dtypes.bfloat16],
    dtypes.fp8e4m3fnuz: [dtypes.float16, dtypes.bfloat16],
    dtypes.fp8e5m2fnuz: [dtypes.float16, dtypes.bfloat16],
    dtypes.float16: [dtypes.float32],
    dtypes.bfloat16: [dtypes.float32],
    dtypes.float32: [dtypes.float64],
}


@functools.cache
def _get_recursive_parents(dtype):
    if dtype == dtypes.float64:
        return {dtypes.float64}
    return set.union(*[_get_recursive_parents(d) for d in promo_lattice.get(dtype, [])], {dtype})


@functools.cache
def least_upper_dtype(*ds):
    return min(set.intersection(*[_get_recursive_parents(d) for d in ds]))


def least_upper_float(dt):
    return dtypes.weakfloat if dt is dtypes.weakint else \
           dt if dtypes.is_float(dt) else least_upper_dtype(dt, dtypes.default_float)


DTYPES_DICT = {k: v for k, v in DTypes.__dict__.items()
               if isinstance(v, DType) and not k.startswith(("default", "void", "weak", "_"))}
# First declaration is the stable storage name used by the C API and NumPy.
INVERSE_DTYPES_DICT = {**{v.name: k for k, v in reversed(DTYPES_DICT.items())},
                       "void": "void", "weakint": "weakint", "weakfloat": "weakfloat"}
_DTYPE_IDS = {name: _ffi._lib.poly_dtype_id_by_name(name.encode()) for name in INVERSE_DTYPES_DICT.values()}
_DTYPE_NAMES = {i: name for name, i in _DTYPE_IDS.items()}

assert dtypes.is_float(dtypes.default_float), f'{DEFAULT_FLOAT.value} is not a float dtype'
assert dtypes.is_int(dtypes.default_int), f'{DEFAULT_INT.value} is not an int dtype'


@functools.cache
def _c_dtype(dtype: DType):
    # The C struct carries the renderer spelling. Custom types keep their own metadata.
    if dtype in dtypes.all + dtypes.weaks + (dtypes.void,):
        result = _ffi.PolyDType()
        if _ffi._lib.poly_dtype_by_id(_DTYPE_IDS[INVERSE_DTYPES_DICT[dtype.name]], ctypes.byref(result)):
            return result
    return _ffi.PolyDType(dtype.priority, dtype.bitsize, dtype.name.encode(),
                          dtype.fmt.encode() if dtype.fmt is not None else b'\0')


@functools.cache
def can_lossless_cast(dt0: DType, dt1: DType) -> bool:
    return _ffi._lib.poly_dtype_can_lossless_cast(_c_dtype(dt0), _c_dtype(dt1))


_FLOAT_NAMES = {k for k, v in DTYPES_DICT.items() if v in dtypes.floats} | {'weakfloat', '__bf16'}
_UINT_NAMES = {k for k, v in DTYPES_DICT.items() if v in dtypes.uints} | {'unsigned char', 'unsigned short', 'unsigned int', 'unsigned long'}
_INT_NAMES = _UINT_NAMES | {k for k, v in DTYPES_DICT.items() if v in dtypes.sints} | {'weakint', 'signed char'}


def float_to_fp8(x, dtype):
    assert dtype in dtypes.fp8s, "Only for fp8s"
    return _ffi._lib.poly_float_to_fp8(float(x), _c_dtype(dtype))


def fp8_to_float(x, dtype):
    assert dtype in dtypes.fp8s, "Only for fp8s"
    return _ffi._lib.poly_fp8_to_float(int(x), _c_dtype(dtype))


def float_to_fp16(x):
    # Python scalars are binary64. Passing through C float first would round twice.
    try:
        return struct.unpack('e', struct.pack('e', float(x)))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def float_to_bf16(x):
    return _ffi._lib.poly_bf16_to_float(_ffi._lib.poly_float_to_bf16(x))


def storage_fmt_for_dtype(dtype):
    if dtype == dtypes.bf16:
        return 'H'
    return 'B' if dtype in dtypes.fp8s + (dtypes.bool,) else dtype.fmt


def to_storage_scalar(x, dtype):
    if dtype == dtypes.bf16:
        return _ffi._lib.poly_float_to_bf16(x)
    if dtype == dtypes.f16:
        return float_to_fp16(x)
    return float_to_fp8(x, dtype) if dtype in dtypes.fp8s else x


def from_storage_scalar(x, dtype):
    if dtype == dtypes.bf16:
        return _ffi._lib.poly_bf16_to_float(int(x))
    if dtype == dtypes.bool:
        return bool(x)
    return fp8_to_float(x, dtype) if dtype in dtypes.fp8s else x


def bitcast(x, in_dtype, out_dtype):
    assert in_dtype.itemsize == out_dtype.itemsize, "bitcast itemsize mismatch"
    raw = struct.pack(storage_fmt_for_dtype(in_dtype), to_storage_scalar(x, in_dtype))
    return from_storage_scalar(struct.unpack(storage_fmt_for_dtype(out_dtype), raw)[0], out_dtype)


truncate = {
    dtypes.bool: bool, dtypes.f16: float_to_fp16, dtypes.bf16: float_to_bf16,
    **{t: (lambda x, dt=t: fp8_to_float(float_to_fp8(x, dt), dt)) for t in dtypes.fp8s},
    **{getattr(dtypes, n): (lambda x, c=getattr(ctypes, 'c_' + n): c(x).value)
       for n in ('float', 'double', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64')},
}


# --- numpy interop (used by Tensor.numpy) ---

def _to_np_dtype(dtype):
    """Map a DType (or polygrad legacy dtype string) to a NumPy dtype class.
    bfloat16 and fp8s widen to float32 for NumPy interop (tinygrad does the
    same -- Tensor.numpy calls .float().numpy() for those paths)."""
    import numpy as np
    if isinstance(dtype, str):
        dtype = DTYPES_DICT.get(dtype, dtypes.float32)
    if dtype == dtypes.bfloat16 or dtype in dtypes.fp8s:
        return np.float32
    return np.dtype(dtype.fmt).type if dtype.fmt is not None else None


def _from_np_dtype(npdtype):
    import numpy as np
    return DTYPES_DICT[np.dtype(npdtype).name]


# Literal pinned tinygrad/dtype.py:367-378 Torch dtype interop. Torch remains
# an optional import and is loaded only when this boundary is called.
@functools.cache
def _to_torch_dtype(dtype):
    import numpy as np
    import torch

    if dtype == dtypes.uint64:
        return torch.uint64
    if dtype == dtypes.bfloat16:
        return torch.bfloat16
    if dtype in dtypes.fp8s:
        return torch.uint8
    try:
        return torch.from_numpy(np.array([], dtype=_to_np_dtype(dtype))).dtype
    except TypeError:
        return None


@functools.cache
def _from_torch_dtype(torchdtype):
    return {
        torch_value: dtype
        for dtype in DTYPES_DICT.values()
        if (torch_value := _to_torch_dtype(dtype)) is not None
    }[torchdtype]
