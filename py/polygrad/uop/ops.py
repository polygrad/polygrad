"""Thin Python wrapper around polygrad's C UOp nodes.

Each wrapper retains its C node. Hash-consing makes pointer equality
semantic equality within one live context. The ctypes hook below borrows
the pointer for calls that accept a PolyUOp* argument.
"""

from __future__ import annotations

import ctypes
import functools
import operator
import hashlib
import math
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
import weakref

from .. import _ffi
from ..helpers import _required_arg
from ..dtype import AddrSpace, ConstFloat, Invalid, _DTYPE_IDS, _DTYPE_NAMES, INVERSE_DTYPES_DICT, dtypes, to_dtype


class _OpName(IntEnum):
    def __repr__(self):
        return f'{type(self).__name__}.{self.name}'


Ops = _OpName('Ops', _ffi.OPS)
_kernel_context = ContextVar('polygrad_kernel_context', default=None)


def _factory_context(ctx):
    if ctx is not None:
        return ctx
    from .. import _default_ctx
    return _kernel_context.get() or _default_ctx


@dataclass(frozen=True)
class StageOpts:
    device: str | tuple[str, ...] | int | None
    addrspace: AddrSpace = AddrSpace.GLOBAL
    removable: bool = False


@dataclass(frozen=True)
class ParamArg:
    slot: int
    dtype: object
    vmin_vmax: tuple | None = None
    multiple_of: int | None = None
    name: str | None = None
    addrspace: AddrSpace = AddrSpace.GLOBAL
    axis: int | None = None
    device: str | None = None
    volatile: bool = False
    bind_on_realize: bool = False
    val: int | None = None

    def __repr__(self):
        args = [repr(self.slot), repr(self.dtype)]
        for field in ('vmin_vmax', 'multiple_of', 'name', 'addrspace', 'axis', 'device', 'volatile', 'bind_on_realize', 'val'):
            if (value := getattr(self, field)) != getattr(type(self), field):
                args.append(f'{field}={value!r}')
        return f"ParamArg({', '.join(args)})"


class AxisType(_OpName):
    DEVICE = 0
    GLOBAL = 1
    WARP = 2
    LOCAL = 3
    WEAK = 4
    GROUP_REDUCE = 5
    REDUCE = 6
    UPCAST = 7
    UNROLL = 8
    THREAD = 9
    PLACEHOLDER = 10
    LOOP = 11


POLY_AXIS_DEVICE = int(AxisType.DEVICE)
POLY_AXIS_GLOBAL = int(AxisType.GLOBAL)
POLY_AXIS_WARP = int(AxisType.WARP)
POLY_AXIS_LOCAL = int(AxisType.LOCAL)
POLY_AXIS_WEAK = int(AxisType.WEAK)
POLY_AXIS_LOOP = int(AxisType.LOOP)
POLY_AXIS_GROUP_REDUCE = int(AxisType.GROUP_REDUCE)
POLY_AXIS_REDUCE = int(AxisType.REDUCE)
POLY_AXIS_UPCAST = int(AxisType.UPCAST)
POLY_AXIS_UNROLL = int(AxisType.UNROLL)
POLY_AXIS_THREAD = int(AxisType.THREAD)
POLY_AXIS_PLACEHOLDER = int(AxisType.PLACEHOLDER)

_DIRECT_REALIZED_OPS = frozenset((_ffi.OPS['BUFFER'],))


def resolve(x, default=True):
    """Return a proven symbolic boolean, otherwise ``default``.

    Mirrors pinned tinygrad ``uop/ops.py:50-54``: symbolic simplification
    precedes the vmin/vmax proof rather than querying raw intervals.
    """
    if isinstance(x, bool):
        return x
    assert isinstance(x, UOp) and x.dtype == dtypes.bool, 'UOp in resolve must be bool'
    value = _ffi._lib.poly_uop_resolve(x.ctx, x.raw, int(bool(default)))
    if value < 0:
        raise RuntimeError('poly_uop_resolve failed')
    return bool(value)


class KernelInfo:
    """Minimal tinygrad KernelInfo carrier for custom-kernel SINK metadata."""

    __slots__ = ('name', 'opts_to_apply')

    def __init__(self, name='test', opts_to_apply=None):
        self.name = name
        self.opts_to_apply = opts_to_apply


all_uops: dict[int, weakref.ReferenceType] = {}


def _remove_uop_ref(identity, ref):
    if all_uops.get(identity) is ref:
        all_uops.pop(identity, None)


def _int64_array(vals):
    """Convert a Python sequence to a ctypes int64 array."""
    n = len(vals)
    arr = (ctypes.c_int64 * n)(*vals)
    return arr, n


def _argfix(*args):
    # Pinned helpers.argfix: a sequence and positional dimensions cannot mix.
    if args and args[0].__class__ in (tuple, list):
        if len(args) != 1:
            raise ValueError(f'bad arg {args}')
        return tuple(args[0])
    return args


def _dtype_id(dtype):
    name = to_dtype(dtype).name
    return _DTYPE_IDS[INVERSE_DTYPES_DICT.get(name, name)]


def _pair_array(pairs):
    """Convert a sequence of (a, b) pairs to a contiguous int64 array."""
    n = len(pairs)
    flat = (ctypes.c_int64 * (n * 2))()
    for i, (a, b) in enumerate(pairs):
        flat[i * 2] = a
        flat[i * 2 + 1] = b
    return flat, n


def _shape_from_uop(ctx, uop):
    """Each axis has an exact UOp, including constants. NULL ends the shape."""
    out = []
    value = ctypes.c_int64()
    while dim := _ffi._lib.poly_uop_shape_dim(ctx, uop, len(out)):
        if _ffi._lib.poly_uop_const_i64(dim, ctypes.byref(value)) == 0:
            out.append(value.value)
        else:
            out.append(UOp(ctx, dim))
    return tuple(out)


def _normalize_expand_shape(current_shape, requested_shape):
    ndim = max(len(current_shape), len(requested_shape))
    cur = (1,) * (ndim - len(current_shape)) + tuple(current_shape)
    req = (1,) * (ndim - len(requested_shape)) + tuple(requested_shape)
    return tuple(c if r == -1 or r is None else r for c, r in zip(cur, req))


def _device_from_uop(ctx, raw):
    if ctx is None or not raw:
        raise RuntimeError('polygrad UOp has been disposed')
    names = ctypes.POINTER(ctypes.c_char_p)()
    is_tuple = ctypes.c_bool()
    count = _ffi._lib.poly_uop_device_names(ctx, raw, ctypes.byref(names), ctypes.byref(is_tuple))
    if count < 0:
        raise RuntimeError('poly_uop_device_names failed')
    # Copy borrowed metadata before any collection safe point.
    values = tuple(names[i].decode('utf-8') for i in range(count))
    return values if is_tuple.value else values[0] if count else None


def _ptr_value(ptr):
    if isinstance(ptr, ctypes.c_void_p):
        return 0 if ptr.value is None else int(ptr.value)
    return int(ptr) if ptr else 0


def _dispose_uops_for_ctx(ctx):
    ctx_key = _ptr_value(ctx)
    for identity, ref in list(all_uops.items()):
        uop = ref()
        if uop is None:
            all_uops.pop(identity, None)
        elif _ptr_value(uop.ctx) == ctx_key:
            uop._dispose()


class UOp:
    __slots__ = ('ctx', 'raw', '_owned', '__weakref__')

    def __init__(self, ctx, raw):
        # raw: int returned by ctypes for a c_void_p restype (or None).
        # ctypes returns 0/None interchangeably; normalize to None for falsy.
        self.ctx = ctx
        self.raw = raw if raw else None
        self._owned = False
        if self.raw is not None:
            if _ffi._lib.poly_uop_retain(self.ctx, self.raw) != 0:
                self.raw = None
                raise RuntimeError('poly_uop_retain failed')
            self._owned = True
        identity = id(self)
        ref = weakref.ref(self, lambda dead, identity=identity: _remove_uop_ref(identity, dead))
        all_uops[identity] = ref

    def _dispose(self):
        raw = getattr(self, 'raw', None)
        ctx = getattr(self, 'ctx', None)
        owned = getattr(self, '_owned', False)
        self.raw = None
        self._owned = False
        self.ctx = None
        if raw is not None and owned and ctx is not None:
            _ffi._lib.poly_uop_release(ctx, raw)

    def __del__(self):
        try:
            self._dispose()
        except Exception:
            pass

    # ctypes hook: when a UOp instance is passed as an argument to a ctypes
    # function declared with argtype c_void_p, ctypes looks up
    # `_as_parameter_` and passes that instead. This lets us drop raw
    # pointers into FFI without changing the call sites.
    @property
    def _as_parameter_(self):
        return self.raw

    def __bool__(self):
        assert self.dtype == dtypes.bool, 'eval with wrong dtype: UOp must be bool'
        value = _ffi._lib.poly_uop_eval_bool(self.ctx, self.raw)
        if value == -2:
            raise ValueError('eval failed to be a single number: symbolic boolean is unresolved')
        if value < 0:
            raise RuntimeError('poly_uop_eval_bool failed')
        return bool(value)

    def __eq__(self, other):
        return isinstance(other, UOp) and self.raw == other.raw

    def __hash__(self):
        return hash(self.raw) if self.raw is not None else 0

    def __repr__(self):
        return f"UOp(0x{self.raw:x})" if self.raw else "UOp(null)"

    @property
    def op(self):
        """Integer Ops value, mirroring tinygrad's UOp.op."""
        if self.ctx is None:
            raise RuntimeError('polygrad runtime has been disposed')
        return Ops(_ffi._lib.poly_uop_op(self.raw)) if self.raw is not None else 0

    @property
    def op_name(self):
        name = _ffi._lib.poly_op_name(self.op)
        return name.decode('utf-8') if name else 'UNKNOWN'

    @property
    def dtype(self):
        if self.ctx is None:
            raise RuntimeError('polygrad runtime has been disposed')
        dtype_id = _ffi._lib.poly_uop_dtype_id(self.ctx, self.raw) if self.raw is not None else -1
        if dtype_id in _DTYPE_NAMES:
            return getattr(dtypes, _DTYPE_NAMES[dtype_id])
        raise RuntimeError(f'unknown UOp dtype id {dtype_id}')

    def commit_dtype(self, default_int=None):
        self._checked()
        default = -1 if default_int is None else _DTYPE_IDS[INVERSE_DTYPES_DICT[to_dtype(default_int).name]]
        dt = _ffi._lib.poly_uop_commit_dtype_id(self.ctx, self.raw, default)
        return getattr(dtypes, _DTYPE_NAMES[dt])

    @property
    def vmin(self):
        return self._wrap(_ffi._lib.poly_uop_bound(self.ctx, self.raw, False)).val

    @property
    def vmax(self):
        return self._wrap(_ffi._lib.poly_uop_bound(self.ctx, self.raw, True)).val

    @property
    def is_virtual(self):
        return self.dtype in dtypes.weaks or self.device is None

    @property
    def nbytes(self):
        return self.numel() * self.dtype.itemsize

    def stage(self):
        return self.alu(Ops.STAGE)

    @property
    def src(self):
        if self.ctx is None:
            raise RuntimeError('polygrad runtime has been disposed')
        if self.raw is None:
            return ()
        n = _ffi._lib.poly_uop_n_src(self.raw)
        return tuple(UOp(self.ctx, _ffi._lib.poly_uop_src(self.raw, i)) for i in range(n))

    def _checked(self, *nodes):
        if not self.ctx or not self.raw:
            raise RuntimeError('polygrad runtime has been disposed')
        for node in nodes:
            if not isinstance(node, UOp):
                raise TypeError('expected a UOp')
            if not node.raw or _ptr_value(node.ctx) != _ptr_value(self.ctx):
                raise ValueError('UOps must share a live context')

    def _input_array(self, nodes):
        self._checked(*nodes)
        return (_ffi._ptr * len(nodes))(*(u.raw for u in nodes)) if nodes else None

    def _wrap(self, raw):
        if not raw:
            raise ValueError('invalid UOp construction')
        return self if raw == self.raw else UOp(self.ctx, raw)

    @property
    def shape(self):
        self._checked()
        return _shape_from_uop(self.ctx, self.raw)

    @property
    def as_shape(self):
        lanes = self.src if self.op == Ops.STACK else (self,)
        return tuple(v.val if v.op == Ops.CONST else v.ssimplify() for v in lanes)

    @property
    def marg(self):
        if self.op in (Ops.RESHAPE, Ops.EXPAND, Ops.PERMUTE):
            return self.src[1].as_shape
        if self.op in (Ops.PAD, Ops.SHRINK):
            _, offsets, sizes = self.src
            return tuple(zip(offsets.as_shape, sizes.as_shape))
        raise RuntimeError(f'{self.op} is not a MovementOp')

    @property
    def ndim(self):
        return len(self.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    @property
    def max_shape(self):
        self._checked()
        dims = _ffi._lib.poly_uop_max_shape_dims(self.ctx, self.raw)
        return tuple(dims[i] for i in range(self.ndim))

    def _read_arg(self, field=0):
        self._checked()
        a, b = ctypes.c_int64(), ctypes.c_int64()
        f, data = ctypes.c_double(), ctypes.c_void_p()
        kind = _ffi._lib.poly_uop_read_arg(self.raw, field, ctypes.byref(a), ctypes.byref(b),
                                           ctypes.byref(f), ctypes.byref(data))
        a, b = a.value, b.value
        if kind == b'none': return None
        if kind == b'int': return a
        if kind == b'float': return ConstFloat(f.value)
        if kind == b'bool': return bool(a)
        if kind == b'bigint':
            limbs = ctypes.cast(data, ctypes.POINTER(ctypes.c_uint32))
            return b * sum(int(limbs[i]) << (32*i) for i in range(a))
        if kind == b'invalid': return Invalid
        if kind == b'str': return ctypes.string_at(data).decode() if data.value else ''
        if kind == b'ints':
            values = ctypes.cast(data, ctypes.POINTER(ctypes.c_int64))
            return tuple(bool(values[i]) if self.op == Ops.FLIP else values[i] for i in range(a))
        if kind == b'dtype': return self.dtype
        if kind == b'op': return Ops(a)
        if kind == b'reduce': return Ops(a), b
        if kind == b'range': return a, AxisType(b)
        if kind in (b'storage', b'volatile'):
            return AddrSpace(a + 1), None if b == -1 else b, ctypes.string_at(data).decode() if data.value else None, kind == b'volatile', bool(f.value)
        if kind in (b'stage', b'stage_tuple', b'stage_int'):
            if kind == b'stage_tuple':
                names = ctypes.cast(data, ctypes.POINTER(ctypes.c_char_p))
                device = tuple(names[i].decode() for i in range(b))
            elif kind == b'stage_int':
                device = b
            else:
                device = ctypes.string_at(data).decode() if data.value else None
            return StageOpts(device, AddrSpace(a + 1), bool(f.value))
        if kind == b'param':
            minimum, maximum = self._read_arg(1), self._read_arg(2)
            bounds = None if minimum is None else (minimum, maximum)
            name = ctypes.string_at(data).decode() if data.value else None
            val = self._bound_value() if bounds is not None and self.is_bound_var else None
            return ParamArg(a, self.dtype, bounds, b or None, name, *self._read_arg(3), val)
        raise NotImplementedError(f'argument inspection for {self.op_name} metadata')

    @property
    def arg(self):
        return self._read_arg()

    @property
    def val(self):
        if self.op == Ops.CONST:
            return self.arg
        assert self.op == Ops.CAST and self.src[0].op == Ops.CONST, 'val is only for constants'
        return self.src[0].arg

    @property
    def is_invalid(self):
        return self.op == Ops.CONST and self.val is Invalid

    def toposort(self, gate=None, enter_calls=True):
        self._checked()
        if gate is None and enter_calls:
            n = ctypes.c_int()
            raw = _ffi._lib.poly_uop_toposort_alloc(self.ctx, self.raw, ctypes.byref(n))
            if not raw:
                raise MemoryError('UOp traversal failed')
            try:
                return {self._wrap(raw[i]): None for i in range(n.value)}
            finally:
                _ffi._lib.poly_uop_toposort_free(raw)
        # A Python predicate must run before descent, including at a call boundary.
        order, stack = {}, [(self, False)]
        while stack:
            node, visited = stack.pop()
            if node in order:
                continue
            if visited:
                order[node] = None
            elif gate is None or gate(node):
                stack.append((node, True))
                start = int(not enter_calls and node.op in (Ops.CALL, Ops.FUNCTION))
                stack.extend((child, False) for child in reversed(node.src[start:]))
        return order

    @property
    def key(self):
        # The public Tinygrad digest uses Python's tuple representation. It
        # is independent of the C schedule cache's binary field encoding.
        keys = {}
        for u in self.toposort():
            fields = str((u.op, u.dtype, u.arg)).encode()
            keys[u] = hashlib.sha256(fields + b''.join(keys[v] for v in u.src)).digest()
        return keys[self]

    def alu(self, op, *src, **kwargs):
        self._checked(*src)
        op = Ops[op] if isinstance(op, str) else Ops(op)
        if kwargs or _ffi._lib.poly_uop_alu_arity(op) != 1 + len(src):
            raise ValueError(f'unsupported arguments for {op!r}')
        fn = (_ffi._lib.poly_uop_alu1, _ffi._lib.poly_uop_alu2, _ffi._lib.poly_uop_alu3)[len(src)]
        return self._wrap(fn(self.ctx, op, self.raw, *(u.raw for u in src)))

    def replace(self, **kwargs):
        self._checked()
        if not kwargs:
            return self
        if self.op == Ops.CONST and kwargs.keys() <= {'arg', 'dtype'}:
            return UOp.const(kwargs.get('arg', self.arg), kwargs.get('dtype', self.dtype), ctx=self.ctx)
        nodes = tuple(kwargs.pop('src', self.src))
        self._checked(*nodes)
        op = kwargs.pop('op', self.op)
        if kwargs:
            raise NotImplementedError(f'unsupported replacement fields {list(kwargs)}')
        if op != self.op and nodes:
            return nodes[0].alu(op, *nodes[1:])
        if op != self.op or len(nodes) != len(self.src):
            raise ValueError('replacement must preserve source count')
        arr = (_ffi._ptr * len(nodes))(*(u.raw for u in nodes))
        return self._wrap(_ffi._lib.poly_uop_replace_src(self.ctx, self.raw, arr))

    def substitute(self, dvars, name=None, extra_pm=None, walk=False, enter_calls=False):
        if extra_pm is not None:
            raise NotImplementedError('custom substitution matchers are unsupported')
        self._checked(*dvars, *dvars.values())
        items = [(k.raw, v.raw) for k, v in dvars.items() if k != v]
        if not items:
            return self
        n = len(items)
        src, dst = ((_ffi._ptr * n)(*column) for column in zip(*items))
        roots, out = (_ffi._ptr * 1)(self.raw), (_ffi._ptr * 1)()
        if _ffi._lib.poly_uop_substitute_many_ex(self.ctx, roots, 1, src, dst, n, walk, enter_calls, out):
            raise RuntimeError('UOp substitution failed')
        return self._wrap(out[0])

    def simplify(self, tracked=False):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_simplify(self.ctx, self.raw))

    def ssimplify(self):
        result = self.simplify()
        if result.op == Ops.CAST and result.src[0].op == Ops.CONST:
            return result.dtype.const(result.src[0].val)
        return result.val if result.op == Ops.CONST else result

    def unbound(self):
        if not self.is_variable:
            raise AssertionError('expected a symbolic variable')
        return self._wrap(_ffi._lib.poly_uop_unbind_var(self.raw))

    def _bound_value(self):
        value = ctypes.c_int64()
        if _ffi._lib.poly_uop_bind_value(self.raw, ctypes.byref(value)):
            raise ValueError('bound value does not fit int64')
        return value.value

    def unbind(self):
        if not self.is_bound_var:
            raise ValueError('expected a bound variable')
        return self.unbound(), self._bound_value()

    @property
    def expr(self):
        if self.op not in (Ops.PARAM, Ops.BUFFER, Ops.EXTERN):
            raise AssertionError('expected a parameter, buffer or external binding')
        arg = self.arg
        return f'e{arg.slot}' if self.op == Ops.EXTERN else arg.name or f'p{arg.slot}'

    def variables(self):
        self._checked()
        return list(self._wrap(_ffi._lib.poly_uop_variables(self.ctx, self.raw)).src)

    @property
    def is_variable(self):
        return bool(self.raw and _ffi._lib.poly_uop_is_variable(self.raw))

    @property
    def is_bound_var(self):
        return bool(self.raw and _ffi._lib.poly_uop_is_bound_var(self.raw))

    @property
    def device(self):
        return _device_from_uop(self.ctx, self.raw)

    # --- Factories ---

    @staticmethod
    def from_host(ctx, ptr, nbytes, dtype_id, dims, ndim):
        """Polygrad equivalent of tinygrad's _fromnp: create a BUFFER UOp
        wrapping frontend-owned host bytes, with RESHAPE on top if ndim>1.
        Caller must keep the host memory alive."""
        raw = _ffi._lib.poly_buffer_from_host(ctx, ptr, nbytes, dtype_id, dims, ndim)
        return UOp(ctx, raw) if raw else None

    @staticmethod
    def variable(name, min_val, max_val, dtype=dtypes.weakint, multiple_of=1, param=False, *, ctx=None):
        """Create a scalar ALU PARAM with a symbolic range."""
        ctx = _factory_context(ctx)
        dtype_id = _dtype_id(dtype)
        # Endpoint types are independent of the variable dtype (ParamArg's PyConst).
        bounds = [UOp.const(v, ctx=ctx) for v in (min_val, max_val)]
        raw = _ffi._lib.poly_uop_variable_by_id(
            ctx, name.encode() if isinstance(name, str) else name,
            bounds[0].raw, bounds[1].raw, dtype_id, multiple_of, param,
        )
        return UOp(ctx, raw) if raw else None

    def bind(self, value):
        """Return the same scalar PARAM with an integer value attached."""
        if isinstance(value, UOp):
            self._checked(value)
            if value.op != Ops.CONST:
                raise AssertionError('bind value must be a CONST')
            value = value.val
        raw = self._bind_raw(value)
        if not raw:
            raise AssertionError(f'cannot bind {value} to {self.arg}')
        return self._wrap(raw)

    def _bind_raw(self, value):
        if not isinstance(value, int):
            raise TypeError('binding value must be an integer')
        if not -(1 << 63) <= value < (1 << 63):
            raise OverflowError('binding value exceeds the signed64 C runtime domain')
        return _ffi._lib.poly_uop_bind(self.ctx, self.raw, value)

    # --- UOp-level op constructors (mirror tinygrad's UOp.contiguous / etc.) ---

    def contiguous(self):
        raw = _ffi._lib.poly_uop_contiguous(self.ctx, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def param_like(self, slot, name=None):
        self._checked()
        raw = _ffi._lib.poly_uop_param_like(self.ctx, int(slot), self.raw, None if name is None else name.encode())
        if not raw:
            raise RuntimeError(f'cannot create parameter for {self.dtype}')
        return self._wrap(raw)

    @staticmethod
    def placeholder_like(uop, slot=0):
        """Mirrors tinygrad's UOp.placeholder_like for custom-kernel bodies."""
        if not isinstance(uop, UOp):
            raise TypeError('placeholder_like expects a UOp')
        raw = _ffi._lib.poly_uop_placeholder_like(uop.ctx, uop.raw, int(slot))
        return UOp(uop.ctx, raw) if raw else None

    @staticmethod
    def range(*args, ctx=None, **kwargs):
        # Peel off a pre-0.8 positional context before Python binds axis_id
        # and axis_type, including when either is supplied by keyword.
        if args and isinstance(args[0], _ffi._ContextHandle):
            if ctx is not None:
                raise TypeError('multiple contexts supplied')
            ctx, args = args[0], args[1:]
        return UOp._range(*args, ctx=ctx, **kwargs)

    @staticmethod
    def _range(end=..., axis_id=0, axis_type=AxisType.WEAK, *arg, dtype=dtypes.weakint, src=(), ctx=None, bound=...):
        if arg or src or dtype != dtypes.weakint:
            raise NotImplementedError('extended range arguments require a typed RANGE builder')
        bound = _required_arg(end, bound, "end", "bound")
        ctx = _factory_context(bound.ctx if ctx is None and isinstance(bound, UOp) else ctx)
        if isinstance(bound, UOp):
            if _ptr_value(bound.ctx) != _ptr_value(ctx):
                raise ValueError('UOp.range context mismatch')
            raw = _ffi._lib.poly_uop_range_expr_by_id(ctx, bound.raw, int(axis_id), int(axis_type))
        else:
            raw = _ffi._lib.poly_uop_range_by_id(ctx, int(bound), int(axis_id), int(axis_type))
        return UOp(ctx, raw) if raw else None

    def numel(self):
        n = _ffi._lib.poly_uop_numel(self.ctx, self.raw)
        if n < 0:
            raise RuntimeError('poly_uop_numel failed')
        return int(n)

    def _movement(self, fn, dims):
        self._checked()
        return self._wrap(fn(self.ctx, self.raw, *_int64_array(dims)))

    def reshape(self, shape, *args):
        dims = tuple(self.shape[i] if d is None else d for i, d in enumerate(_argfix(shape, *args)))
        if dims.count(-1) > 1:
            raise RuntimeError('only one dimension can be inferred')
        if -1 in dims:
            dims = tuple(-self.numel() // math.prod(dims) if d == -1 else d for d in dims)
        if any(d < 0 for d in dims) or math.prod(dims) != self.numel():
            raise ValueError(f'cannot reshape {self.shape} to {dims}')
        return self._movement(_ffi._lib.poly_uop_reshape, dims)

    def expand(self, shape, *args):
        dims = _normalize_expand_shape(self.shape, _argfix(shape, *args))
        return self._movement(_ffi._lib.poly_uop_expand, dims)

    def permute(self, order, *args):
        return self._movement(_ffi._lib.poly_uop_permute, _argfix(order, *args))

    def flip(self, axis, *args):
        axes = _argfix(axis, *args)
        if any(i < -self.ndim or i >= self.ndim for i in axes):
            raise IndexError('flip dimension out of range')
        return self._movement(_ffi._lib.poly_uop_flip, [i % self.ndim for i in axes])

    def shrink(self, arg):
        self._checked()
        dims = tuple((0, self.shape[i]) if pair is None else pair for i, pair in enumerate(arg))
        return self._wrap(_ffi._lib.poly_uop_shrink(self.ctx, self.raw, *_pair_array(dims)))

    def pad(self, arg):
        self._checked()
        dims = tuple((0, 0) if pair is None else pair for pair in arg)
        return self._wrap(_ffi._lib.poly_uop_pad(self.ctx, self.raw, *_pair_array(dims)))

    def bitcast(self, dtype):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_bitcast_by_id(self.ctx, self.raw, _dtype_id(dtype)))

    def const_like(self, b, dtype=None):
        value = UOp.const(b, self.dtype if dtype is None else dtype, ctx=self.ctx)
        return value.expand(self.shape) if self.ndim else value

    def add(self, x, reverse=False):
        return self.__radd__(x) if reverse else self + x

    def sub(self, x, reverse=False):
        return self.__rsub__(x) if reverse else self - x

    def mul(self, x, reverse=False):
        return self.__rmul__(x) if reverse else self * x

    def div(self, x, reverse=False, rounding_mode=None):
        a, b = (self._coerce(x), self) if reverse else (self, self._coerce(x))
        if rounding_mode == 'trunc': return a.cdiv(b)
        if rounding_mode == 'floor': return a.floordiv(b)
        if rounding_mode is not None: raise ValueError(f'invalid rounding mode {rounding_mode}')
        return a / b

    def minimum(self, x):
        other = self._coerce(x)
        return self._wrap(_ffi._lib.poly_uop_minimum(self.ctx, self.raw, other.raw))

    def neg(self):
        return -self

    def __lt__(self, x):
        return self.lt(x)

    def __gt__(self, x):
        return self._coerce(x).lt(self)

    def __le__(self, x):
        return (self > x).logical_not()

    def __ge__(self, x):
        return self.lt(x).logical_not()

    def flatten(self):
        raw = _ffi._lib.poly_uop_flatten(self.ctx, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def get_idx(self):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_get_idx(self.ctx, self.raw))

    def get_valid(self):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_get_valid(self.ctx, self.raw))

    def index(self, *idx):
        if len(idx) == 1 and isinstance(idx[0], (tuple, list)):
            idx = tuple(idx[0])
        indices = []
        for x in idx:
            if isinstance(x, UOp):
                self._checked(x)
                indices.append(x.raw)
            elif isinstance(x, int):
                indices.append(_ffi._lib.poly_uop_const_int(self.ctx, int(x)))
            else:
                raise TypeError(f'unsupported index type {type(x).__name__}')
        arr = (_ffi._ptr * len(indices))(*indices) if indices else None
        raw = _ffi._lib.poly_uop_index(self.ctx, self.raw, arr, len(indices))
        return UOp(self.ctx, raw) if raw else None

    def __getitem__(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        return self.index(*idx)

    def load(self):
        raw = _ffi._lib.poly_uop_load(self.ctx, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def store(self, value):
        value = self._coerce(value)
        raw = _ffi._lib.poly_uop_store(self.ctx, self.raw, value.raw)
        return UOp(self.ctx, raw) if raw else None

    def set(self, value, end=()):
        """Mirrors tinygrad's UOp.set: store value and return AFTER(base, effect)."""
        value = self._coerce(value)
        if isinstance(end, UOp):
            ranges = (end,)
        elif end is None:
            ranges = ()
        else:
            ranges = tuple(end)
        arr = self._input_array(ranges)
        raw = _ffi._lib.poly_uop_set(self.ctx, self.raw, value.raw, arr, len(ranges))
        return UOp(self.ctx, raw) if raw else None

    def group(*srcs):
        nodes = tuple(s for s in srcs if s is not None)
        ctx = nodes[0].ctx if nodes else _factory_context(None)
        arr = nodes[0]._input_array(nodes) if nodes else None
        # The singleton shortcut in UOp.group precedes filtering None.
        if len(srcs) > 1 and len(nodes) == 1:
            return UOp(ctx, _ffi._lib.poly_uop_group(ctx, None, 0)).after(*nodes)
        raw = _ffi._lib.poly_uop_group(ctx, arr, len(nodes))
        return nodes[0]._wrap(raw) if nodes else UOp(ctx, raw)

    def end(self, *ranges):
        arr = self._input_array(ranges)
        raw = _ffi._lib.poly_uop_end(self.ctx, self.raw, arr, len(ranges))
        return UOp(self.ctx, raw) if raw else None

    def sink(self, *srcs, arg=None):
        all_srcs = (self,) + tuple(s for s in srcs if s is not None)
        arr = self._input_array(all_srcs)
        if isinstance(arg, KernelInfo):
            name = arg.name.encode('utf-8') if arg.name else None
            raw = _ffi._lib.poly_uop_sink_ex(self.ctx, arr, len(all_srcs), name, 1)
            raw = _ffi._lib.poly_uop_kernel_info(self.ctx, raw, arg.opts_to_apply is not None)
            for opt in arg.opts_to_apply or ():
                value = opt.arg
                kind = 0 if value is None else 2 if isinstance(value, (tuple, list)) else 1
                values = () if value is None else value if kind == 2 else (value,)
                data = (ctypes.c_int64 * len(values))(*values)
                raw = _ffi._lib.poly_uop_kernel_opt(self.ctx, raw, int(getattr(opt.op, 'value', opt.op)),
                    opt.axis is not None, opt.axis or 0, kind, data, len(values))
                if not raw:
                    raise ValueError('invalid KernelInfo option')
        elif arg is None:
            raw = _ffi._lib.poly_uop_sink(self.ctx, arr, len(all_srcs))
        else:
            raise TypeError('sink arg must be KernelInfo or None')
        return UOp(self.ctx, raw) if raw else None

    def call(self, *srcs):
        arr = self._input_array(srcs)
        raw = _ffi._lib.poly_uop_call(self.ctx, self.raw, arr, len(srcs))
        return UOp(self.ctx, raw) if raw else None

    def after(self, *effects):
        self._checked(*effects)
        out = self
        for effect in effects:
            raw = _ffi._lib.poly_uop_after(self.ctx, out.raw, effect.raw)
            out = UOp(self.ctx, raw) if raw else None
            if out is None:
                return None
        return out

    def _coerce(self, value):
        if isinstance(value, UOp):
            self._checked(value)
            return value
        self._checked()
        return UOp.const(value, ctx=self.ctx)

    def _coerce_like(self, value, ref):
        if isinstance(value, UOp):
            self._checked(value)
            return value
        if not isinstance(value, (int, float)):
            raise TypeError(f'cannot convert {type(value).__name__} to UOp')
        dtype_id = _ffi._lib.poly_uop_dtype_id(ref.ctx, ref.raw) if ref is not None and ref.raw else -1
        if dtype_id >= 0:
            raw = _ffi._lib.poly_uop_const_float_by_id(self.ctx, float(value), dtype_id)
            if raw:
                return UOp(self.ctx, raw)
            if isinstance(value, int):
                raw = _ffi._lib.poly_uop_const_int_by_id(self.ctx, value, dtype_id)
                if raw:
                    return UOp(self.ctx, raw)
        return self._coerce(value)

    def ufix(self, x):
        from ..tensor import Tensor
        return x if isinstance(x, Tensor) else self._coerce(x)

    def usum(self, *uops): return functools.reduce(operator.add, _argfix(*uops), self)
    def uprod(self, *uops): return functools.reduce(operator.mul, _argfix(*uops), self)
    def uand(self, *uops): return functools.reduce(operator.and_, _argfix(*uops), self)

    def ccast(self, dtype):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_ccast_by_id(self.ctx, self.raw, _dtype_id(dtype)))

    @staticmethod
    def cconst(b, dtype):
        u = UOp.const(b)
        return u._wrap(_ffi._lib.poly_uop_cconst_by_id(u.ctx, u.raw, _dtype_id(dtype)))

    @staticmethod
    def const(b=..., dtype=None, *, value=..., ctx=None):
        """Create a scalar in Tensor's default context, or the explicit owner."""
        value = _required_arg(b, value, 'b', 'value')
        if isinstance(value, UOp):
            if ctx is not None and _ptr_value(ctx) != _ptr_value(value.ctx):
                raise ValueError('UOp.const context mismatch')
            return value if dtype is None else value.cast(dtype)
        ctx = _factory_context(ctx)
        if dtype is not None:
            dtype = to_dtype(dtype)
            dtype_id = _dtype_id(dtype)
            # ctypes silently narrows Python integers before entering C.
            if isinstance(value, int) and not -(1 << 63) <= value < (1 << 63):
                if dtype == dtypes.weakint:
                    return UOp.const(value, ctx=ctx)
                value = dtype.const(value)
                if isinstance(value, int) and value >= 1 << 63:
                    return UOp(ctx, _ffi._lib.poly_uop_const_uint_by_id(ctx, value, dtype_id))
            raw = (_ffi._lib.poly_uop_const_int_by_id(ctx, value, dtype_id)
                   if isinstance(value, int)
                   else _ffi._lib.poly_uop_const_float_by_id(ctx, float(value), dtype_id))
            return UOp(ctx, raw) if raw else None
        if isinstance(value, bool):
            dtype_id = _DTYPE_IDS['bool']
            return UOp(ctx, _ffi._lib.poly_uop_const_int_by_id(ctx, int(value), dtype_id))
        if isinstance(value, int):
            raw = (_ffi._lib.poly_uop_const_int(ctx, value) if -(1 << 63) <= value < (1 << 63)
                   else _ffi._lib.poly_uop_const_int_decimal(ctx, str(value).encode()))
            return UOp(ctx, raw) if raw else None
        if isinstance(value, float):
            return UOp(ctx, _ffi._lib.poly_uop_const_float(ctx, value))
        raise TypeError(f'cannot convert {type(value).__name__} to UOp')

    def _alu1(self, op_name):
        raw = _ffi._lib.poly_uop_alu1(self.ctx, _ffi.OPS[op_name], self.raw)
        return UOp(self.ctx, raw) if raw else None

    def _alu2(self, op_name, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_binop(self.ctx, _ffi.OPS[op_name], self.raw, other.raw)
        return UOp(self.ctx, raw) if raw else None

    def _alu3(self, op_name, b, c):
        b = self._coerce_like(b, self)
        c = self._coerce_like(c, self)
        raw = _ffi._lib.poly_uop_alu3(self.ctx, _ffi.OPS[op_name], self.raw, b.raw, c.raw)
        return UOp(self.ctx, raw) if raw else None

    def cast(self, dtype):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_cast_by_id(self.ctx, self.raw, _dtype_id(dtype)))

    def __add__(self, other):
        return self._alu2('ADD', other)

    def __radd__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_binop(self.ctx, _ffi.OPS['ADD'], other.raw, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def __sub__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_sub(self.ctx, self.raw, other.raw)
        return UOp(self.ctx, raw) if raw else None

    def __rsub__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_sub(self.ctx, other.raw, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def __mul__(self, other):
        return self._alu2('MUL', other)

    def __rmul__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_binop(self.ctx, _ffi.OPS['MUL'], other.raw, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def __truediv__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_div(self.ctx, self.raw, other.raw)
        return UOp(self.ctx, raw) if raw else None

    def __rtruediv__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_div(self.ctx, other.raw, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def __neg__(self):
        raw = _ffi._lib.poly_uop_elementwise_neg(self.ctx, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def cdiv(self, other):
        return self._alu2('TRUNCDIV', other)

    def cmod(self, other):
        return self._alu2('TRUNCMOD', other)

    def floordiv(self, other):
        return self._alu2('DIV', other)

    def __floordiv__(self, other):
        return self.floordiv(other)

    def __rfloordiv__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_binop(self.ctx, _ffi.OPS['DIV'], other.raw, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def floormod(self, other):
        return self._alu2('MOD', other)

    def __mod__(self, other):
        return self.floormod(other)

    def __rmod__(self, other):
        other = self._coerce(other)
        raw = _ffi._lib.poly_uop_binop(self.ctx, _ffi.OPS['MOD'], other.raw, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def mod(self, other):
        return self.floormod(other)

    def maximum(self, other):
        return self._alu2('MAX', other)

    def max(self, other):
        return self.maximum(other)

    def bitwise_and(self, other):
        return self._alu2('AND', other)

    __and__ = bitwise_and

    def __rand__(self, other):
        return self._coerce(other).bitwise_and(self)

    def bitwise_or(self, other):
        return self._alu2('OR', other)

    def bitwise_xor(self, other):
        return self._alu2('XOR', other)

    def shl(self, other):
        return self._alu2('SHL', other)

    def shr(self, other):
        return self._alu2('SHR', other)

    def pow(self, other):
        return self._alu2('POW', other)

    def lt(self, other):
        return self._alu2('CMPLT', other)

    def cmplt(self, other):
        return self.lt(other)

    def eq(self, other):
        return self._alu2('CMPEQ', other)

    def cmpeq(self, other):
        return self.eq(other)

    def ne(self, other):
        other = self._coerce(other)
        return UOp(self.ctx, _ffi._lib.poly_uop_ne(self.ctx, self.raw, other.raw))

    def cmpne(self, other):
        return self.ne(other)

    def logical_not(self):
        return UOp(self.ctx, _ffi._lib.poly_uop_logical_not(self.ctx, self.raw))

    def detach(self):
        return self._wrap(_ffi._lib.poly_uop_detach(self.ctx, self.raw))

    def square(self):
        return self._wrap(_ffi._lib.poly_uop_square(self.ctx, self.raw))

    def relu(self):
        return self._wrap(_ffi._lib.poly_uop_relu(self.ctx, self.raw))

    def exp(self):
        return self._wrap(_ffi._lib.poly_uop_exp(self.ctx, self.raw))

    def log(self):
        return self._wrap(_ffi._lib.poly_uop_log(self.ctx, self.raw))

    def log10(self):
        return self._wrap(_ffi._lib.poly_uop_log10(self.ctx, self.raw))

    def abs(self):
        return self._wrap(_ffi._lib.poly_uop_abs(self.ctx, self.raw))

    def sign(self):
        return self._wrap(_ffi._lib.poly_uop_sign(self.ctx, self.raw))

    def sigmoid(self):
        return self._wrap(_ffi._lib.poly_uop_sigmoid(self.ctx, self.raw))

    def quick_gelu(self):
        return self._wrap(_ffi._lib.poly_uop_quick_gelu(self.ctx, self.raw))

    def silu(self):
        return self._wrap(_ffi._lib.poly_uop_silu(self.ctx, self.raw))

    def swish(self):
        return self.silu()

    def cos(self):
        return self._wrap(_ffi._lib.poly_uop_cos(self.ctx, self.raw))

    def tan(self):
        return self._wrap(_ffi._lib.poly_uop_tan(self.ctx, self.raw))

    def cosh(self):
        return self._wrap(_ffi._lib.poly_uop_cosh(self.ctx, self.raw))

    def sinh(self):
        return self._wrap(_ffi._lib.poly_uop_sinh(self.ctx, self.raw))

    def atanh(self):
        return self._wrap(_ffi._lib.poly_uop_atanh(self.ctx, self.raw))

    def floor(self):
        return self._wrap(_ffi._lib.poly_uop_floor(self.ctx, self.raw))

    def ceil(self):
        return self._wrap(_ffi._lib.poly_uop_ceil(self.ctx, self.raw))

    def round(self):
        return self._wrap(_ffi._lib.poly_uop_round(self.ctx, self.raw))

    def isnan(self):
        return self._wrap(_ffi._lib.poly_uop_isnan(self.ctx, self.raw))

    def isinf(self):
        return self._wrap(_ffi._lib.poly_uop_isinf(self.ctx, self.raw))

    def isfinite(self):
        return self._wrap(_ffi._lib.poly_uop_isfinite(self.ctx, self.raw))

    def rsqrt(self):
        return self._wrap(_ffi._lib.poly_uop_rsqrt(self.ctx, self.raw))

    def sqrt(self):
        return self._alu1('SQRT')

    def exp2(self):
        return self._alu1('EXP2')

    def log2(self):
        return self._alu1('LOG2')

    def sin(self):
        return self._alu1('SIN')

    def reciprocal(self):
        return self._alu1('RECIP')

    def trunc(self):
        return self._alu1('TRUNC')

    def where(self, yes, no):
        yes, no = self._coerce(yes), self._coerce(no)
        raw = _ffi._lib.poly_uop_where(self.ctx, self.raw, yes.raw, no.raw)
        return UOp(self.ctx, raw) if raw else None

    def mulacc(self, mul, acc):
        return self._alu3('MULACC', mul, acc)

    def reduce(self, *ranges, arg=..., op=...):
        """Reduce explicit ranges with Tinygrad's arg=Ops.ADD or Polygrad's op='ADD'."""
        if arg is ...:
            if op is ...:
                op = 'ADD'
            if not isinstance(op, str):
                raise TypeError('UOp.reduce expects op as a string name')
            reduce_op = Ops[op]
        else:
            if op is not ...:
                raise TypeError('specify only one of arg and op')
            # Tinygrad UOp.reduce normalizes Ops to (op, 0). The C range
            # constructor accepts only explicit ranges, with no shape axes.
            if isinstance(arg, tuple):
                if len(arg) != 2 or type(arg[1]) is not int:
                    raise TypeError('expected (Ops, axis count)')
                if arg[1] != 0:
                    raise NotImplementedError('UOp.reduce supports only explicit ranges')
                arg = arg[0]
            if not isinstance(arg, Ops):
                raise TypeError('UOp.reduce expects arg=Ops or arg=(Ops, 0)')
            if not ranges:
                raise ValueError('UOp.reduce requires an explicit range')
            reduce_op = arg
        arr = self._input_array(ranges)
        raw = _ffi._lib.poly_uop_reduce(self.ctx, reduce_op, self.raw, arr, len(ranges))
        if not raw and arg is ...:
            return None  # Preserve the original op= API for unsupported ranges.
        return self._wrap(raw)

    def sum(self, *ranges):
        return self.reduce(*ranges, op='ADD')

    def max_reduce(self, *ranges):
        return self.reduce(*ranges, op='MAX')

    # --- Buffer identity ---

    @property
    def base(self):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_base(self.raw))

    @property
    def unsharded_base(self):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_unsharded_base(self.raw))

    @property
    def storage_base(self):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_storage_base(self.raw))

    @property
    def buf_uop(self):
        self._checked()
        return self._wrap(_ffi._lib.poly_uop_buf_uop(self.ctx, self.raw))

    @property
    def buffer(self):
        """tinygrad-style runtime buffer for this UOp.

        Direct identities are returned unchanged; a statically contiguous
        movement over realized storage returns its exact movement UOp with a
        C-owned zero-copy runtime view, without rewriting graph topology.
        """
        if self.raw is None:
            return None
        raw = _ffi._lib.poly_uop_buffer(self.ctx, self.raw)
        return UOp(self.ctx, raw) if raw else None

    def has_buffer_identity(self):
        if self.raw is None:
            return False
        return bool(_ffi._lib.poly_uop_has_buffer_identity(self.raw))

    # --- Realization state ---

    @property
    def realized(self):
        """Runtime buffer for a directly realized storage UOp, otherwise None.

        Current Tinygrad restricts direct scalar storage to BUFFER; movement
        wrappers are handled only by ``is_realized`` through ``base``.
        """
        if self.op not in _DIRECT_REALIZED_OPS:
            return None
        buf = self.buffer
        if buf is None:
            return None
        if not _ffi._lib.poly_buffer_is_allocated(self.ctx, buf.raw):
            return None
        return _ffi._lib.poly_buffer_get(self.ctx, buf.raw)

    @property
    def is_realized(self):
        # tinygrad/uop/ops.py:881-891: movement views are realized when their
        # recursive base buffer is allocated.
        return self.base.realized is not None
