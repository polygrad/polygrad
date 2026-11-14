"""Custom-UOp regressions from tinygrad's range-movement and effect tests.

The ctypes helpers transport existing C constructors absent from Python's alpha
UOp surface. They do not implement graph semantics or extend that public API.
"""
import ctypes as C
import os

import numpy as np
import pytest
from polygrad import Runtime, dtypes, _ffi
from polygrad.uop.ops import UOp, AxisType, KernelInfo


class Constructors:
    def __init__(self, rt):
        self.ctx = rt._ctx
        p, v, pair = C.c_void_p, C.c_int64, C.c_int64 * 2
        signatures = {
            'poly_uop_reshape': [p, p, C.POINTER(v), C.c_int],
            'poly_uop_expand': [p, p, C.POINTER(v), C.c_int],
            'poly_uop_pad': [p, p, C.POINTER(pair), C.c_int],
            'poly_uop_stack': [p, C.POINTER(p), C.c_int],
            'poly_uop_full_invalid_by_id': [p, C.POINTER(v), C.c_int, C.c_int],
            'poly_uop_shrink_symbolic': [p, p, C.POINTER(p), C.POINTER(p), C.c_int],
        }
        for name, args in signatures.items():
            fn = getattr(_ffi._lib, name)
            fn.argtypes, fn.restype = args, p
        raw = _ffi._lib.poly_uop_full_invalid_by_id(self.ctx, None, 0, _ffi._lib.poly_dtype_id_by_name(b'weakint'))
        self.invalid = UOp(self.ctx, raw)

    def const(self, x, dtype=None):
        return UOp.const(x, dtype, ctx=self.ctx)

    def range(self, n, axis=0, kind=AxisType.LOOP):
        return UOp.range(self.ctx, n, axis, kind)

    def shape(self, name, x, dims):
        return UOp(self.ctx, getattr(_ffi._lib, 'poly_uop_' + name)(self.ctx, x.raw, (C.c_int64*len(dims))(*dims), len(dims)))

    def pad(self, x, pairs):
        pair = C.c_int64 * 2
        return UOp(self.ctx, _ffi._lib.poly_uop_pad(self.ctx, x.raw, (pair*len(pairs))(*(pair(*p) for p in pairs)), len(pairs)))

    def stack(self, *xs):
        return UOp(self.ctx, _ffi._lib.poly_uop_stack(self.ctx, (C.c_void_p*len(xs))(*(x.raw for x in xs)), len(xs)))

    def shrink(self, x, start):
        return UOp(self.ctx, _ffi._lib.poly_uop_shrink_symbolic(self.ctx, x.raw,
                    (C.c_void_p*1)(start.raw), (C.c_void_p*1)(self.const(1).raw), 1))

    def bitcast(self, x, dtype):
        return UOp(self.ctx, _ffi._lib.poly_uop_bitcast_by_id(self.ctx, x.raw, _ffi._lib.poly_dtype_id_by_name(dtype.name.encode())))

    def valid(self, index, gate):
        return gate.where(index, self.invalid)


def sink(x):
    return x.sink(arg=KernelInfo(opts_to_apply=()))


def execute(rt, tensors, kernel):
    outputs = tensors[0].custom_kernel(*tensors[1:], fxn=kernel)
    rt.Tensor.realize(*outputs)
    return [x.numpy() for x in outputs]


@pytest.fixture(params=os.environ.get('COMPILER_TEST_DEVICES', 'cpu interp').split())
def kernel_runtime(request):
    with Runtime(device=request.param) as rt:
        yield rt, Constructors(rt)


@pytest.mark.parametrize('store', [False, True])
@pytest.mark.parametrize('dtype', [dtypes.int32, dtypes.float32])
def test_custom_masked_multiaxis_access(kernel_runtime, store, dtype):
    rt, h = kernel_runtime
    def kernel(out, data):
        i, j = h.range(4), h.range(4, 1)
        masked = h.valid(i, j.eq(0))
        body = out[masked, 0].store((j+1).cast(dtype)) if store else out[i, j].store(data[masked, 0])
        return sink(body.end(i, j))
    values = execute(rt, [rt.Tensor.zeros(4, 4, dtype=dtype).contiguous(),
                          rt.Tensor(list(range(16)), dtype=dtype).reshape(4, 4).contiguous()], kernel)
    np.testing.assert_array_equal(values[0], [[1 if store else 4*i, 0, 0, 0] for i in range(4)])


@pytest.mark.parametrize('double', [False, True])
def test_custom_expand_keeps_padding(kernel_runtime, double):
    rt, h = kernel_runtime
    def kernel(out, data):
        i, j = h.range(6 if double else 5), h.range(4, 1)
        value = h.shape('expand', h.shape('reshape', data, (1, 4)), (4, 4))
        value = h.pad(h.pad(value, ((1, 0), (0, 0))), ((1, 0), (0, 0))) if double else h.pad(value, ((0, 1), (0, 0)))
        return sink(out[i, j].store(value[i, j]).end(i, j))
    values = execute(rt, [rt.Tensor.zeros(6 if double else 5, 4, dtype=dtypes.int32).contiguous(),
                          rt.Tensor([1, 2, 3, 4], dtype=dtypes.int32)], kernel)
    np.testing.assert_array_equal(values[0], [[0]*4]*2 + [[1, 2, 3, 4]]*4 if double else [[1, 2, 3, 4]]*4 + [[0]*4])


@pytest.mark.parametrize('nested', [False, True])
def test_custom_reshape_keeps_index_validity(kernel_runtime, nested):
    rt, h = kernel_runtime
    def kernel(out, data):
        i, j = h.range(3), h.range(4, 1)
        index = h.valid(i, j.eq(0)) + 1
        if nested:
            index = h.valid(index, j.lt(2))
        return sink(out[i, j].store(h.shape('reshape', data, (4, 4))[index, 0]).end(i, j))
    values = execute(rt, [rt.Tensor.zeros(3, 4, dtype=dtypes.int32).contiguous(),
                          rt.Tensor(list(range(16)), dtype=dtypes.int32)], kernel)
    np.testing.assert_array_equal(values[0], [[i, 0, 0, 0] for i in (4, 8, 12)])


def test_custom_bool_expand_keeps_invalid_zero(kernel_runtime):
    rt, h = kernel_runtime
    def kernel(out, data):
        i = h.range(3)
        value = h.shape('expand', h.shape('reshape', data, ()), (3,))
        return sink(out[i].store(value[h.valid(i, i.eq(0))].where(7, 2)).end(i))
    values = execute(rt, [rt.Tensor.zeros(3, dtype=dtypes.int32).contiguous(), rt.Tensor([True])], kernel)
    np.testing.assert_array_equal(values[0], [7, 2, 2])


def test_custom_snapshot_precedes_overwrite(kernel_runtime):
    rt, h = kernel_runtime
    def kernel(a):
        old, r = a[0].load(), h.range(2)
        return sink(a.after(a.after(old, r)[0].store(9).end(r))[1].store(old))
    np.testing.assert_array_equal(execute(rt, [rt.Tensor([5, 0], dtype=dtypes.int32).realize()], kernel)[0], [9, 5])


def test_custom_identity_shrink_keeps_offset_effect(kernel_runtime):
    rt, h = kernel_runtime
    def kernel(a, b):
        start = h.const(0).after(a[0].store(7))
        return sink(b[0].store(h.shrink(a, start)[0].load()))
    values = execute(rt, [rt.Tensor.zeros(1, dtype=dtypes.int32).contiguous() for _ in range(2)], kernel)
    np.testing.assert_array_equal(values, [[7], [7]])


@pytest.mark.parametrize('bounded', [False, True])
def test_custom_stack_selection_keeps_all_lane_effects(kernel_runtime, bounded):
    rt, h = kernel_runtime
    def kernel(a):
        lanes = [a.after(a[j].store(7+2*j))[j].load() for j in range(4 if bounded else 2)]
        i = h.range(2) if bounded else h.const(0, dtypes.int32)
        body = a[(4+i) if bounded else 2].store(h.stack(*lanes).index(i))
        return sink(body.end(i) if bounded else body)
    expected = [7, 9, 11, 13, 7, 9] if bounded else [7, 9, 7]
    result = execute(rt, [rt.Tensor.zeros(len(expected), dtype=dtypes.int32).contiguous()], kernel)
    np.testing.assert_array_equal(result[0], expected)


def test_custom_reduction_value_used_as_index(kernel_runtime):
    rt, h = kernel_runtime
    def kernel(out, data, table):
        # WEAK is accepted by Polygrad's existing reduction constructor.
        r = h.range(2, kind=AxisType.WEAK)
        index = data[r].load().reduce(r, op='ADD')
        return sink(out[0].store(table[index].load()))
    result = execute(rt, [rt.Tensor.zeros(1, dtype=dtypes.int32).contiguous(), rt.Tensor([1, 2], dtype=dtypes.int32),
                          rt.Tensor([10, 20, 30, 40], dtype=dtypes.int32)], kernel)
    np.testing.assert_array_equal(result[0], [40])


def test_custom_unused_reduction_keeps_effect_loop(kernel_runtime):
    rt, h = kernel_runtime
    def kernel(out):
        i = h.range(3, kind=AxisType.WEAK)
        cell = out.after(i)[0]
        value = h.const(2).after(cell.store(cell + 1))
        return sink(out.after(value.reduce(i, op='ADD')))
    result = execute(rt, [rt.Tensor.zeros(1, dtype=dtypes.int32).contiguous()], kernel)
    np.testing.assert_array_equal(result[0], [3])


@pytest.mark.parametrize('fold', ['zero', 'remainder'])
def test_custom_sink_keeps_explicit_writes_when_value_folds(kernel_runtime, fold):
    rt, h = kernel_runtime
    def kernel(a, b):
        if fold == 'zero':
            effects = [a[1].store(7)]
            value = (a[0] + 1).after(effects[0]) * 0
        else:
            effects = [a[0].store(a[0].load() + 1), a[1].store(8)]
            x = h.const(1, dtypes.int32).after(effects[0])
            y = h.const(2, dtypes.int32).after(effects[1])
            value = (x*x*y).cast(dtypes.bool).where(x, y) % 1
        # A value-only path can disappear during folding (upstream #19321).
        # Explicit SINK dependencies keep writes live without duplicating them.
        return b[0].store(value).sink(*effects, arg=KernelInfo(opts_to_apply=()))
    initial = [3, 0] if fold == 'zero' else [0, 0]
    values = execute(rt, [rt.Tensor(initial, dtype=dtypes.int32).contiguous(),
                          rt.Tensor([1], dtype=dtypes.int32).contiguous()], kernel)
    np.testing.assert_array_equal(values[0], [3, 7] if fold == 'zero' else [1, 8])
    np.testing.assert_array_equal(values[1], [0])


@pytest.mark.parametrize('widen', [False, True])
def test_custom_value_bitcast_preserves_all_bytes(kernel_runtime, widen):
    rt, h = kernel_runtime
    def kernel(a, b):
        value = h.bitcast(a.index().load(), dtypes.int32)[1] if widen else h.bitcast(a.index()+1, dtypes.uint16)[3]
        return sink(b[0].store(value))
    a = rt.Tensor([1, 2, -3, 4], dtype=dtypes.int16) if widen else rt.Tensor([1, 5<<16], dtype=dtypes.uint32)
    b = rt.Tensor.zeros(1, dtype=dtypes.int32 if widen else dtypes.uint16).contiguous()
    np.testing.assert_array_equal(execute(rt, [a, b], kernel)[1], [327677 if widen else 5])


def test_custom_stack_selection_uses_all_axes(kernel_runtime):
    rt, h = kernel_runtime
    def kernel(a):
        i, j = h.range(2), h.range(2, 1)
        values = h.stack(h.stack(h.const(1, dtypes.int32), h.const(2, dtypes.int32)),
                         h.stack(h.const(3, dtypes.int32), h.const(4, dtypes.int32)))
        return sink(a[i*2+j].store(values.index(i, j)).end(j, i))
    np.testing.assert_array_equal(execute(rt, [rt.Tensor.zeros(4, dtype=dtypes.int32).contiguous()], kernel)[0], [1, 2, 3, 4])
