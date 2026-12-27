"""Regressions for approved fixes newer than the v0.14 compiler reference."""
import os

import numpy as np
import pytest

from polygrad import Context, Runtime, Tensor, Variable
from polygrad.dtype import dtypes

_COMPILER_DEVICES = os.environ.get("COMPILER_TEST_DEVICES", "cpu interp").split()


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('logical', ['always', 'never'])
def test_correctness_explicit_backward_seeds(device, logical):
    with Runtime(device=device) as rt:
        x = rt.Tensor([2., -3.], logical=logical)
        seed = rt.Tensor([3., 4.], logical=logical)
        y = x.square()
        np.testing.assert_array_equal(y.gradient(x, gradient=seed)[0].numpy(), [12., -24.])
        y.backward(seed)
        np.testing.assert_array_equal(x.grad.numpy(), [12., -24.])
        x.square().backward(seed)
        np.testing.assert_array_equal(x.grad.numpy(), [24., -48.])
        scalar = rt.Tensor([2.], logical=logical).reshape(())
        scalar.square().backward(rt.Tensor(3., logical=logical))
        assert scalar.grad.item() == 12


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
def test_correctness_custom_gradient_seed_used_once(device):
    from polygrad.uop.ops import KernelInfo, UOp
    with Runtime(device=device) as rt:
        calls = []
        def copy_kernel(out, src):
            i = UOp.range(out.ctx, 2, 0)
            return out[i].store(src[i]).end(i).sink(arg=KernelInfo(name='seeded_copy'))
        def custom_gradient(grad, call):
            calls.append(call)
            return None, grad * 2
        x = rt.Tensor([2., -3.], logical='always')
        out = rt.Tensor.empty(2, logical='always')
        y = out.custom_kernel(x, fxn=copy_kernel, grad_fxn=custom_gradient)[0]
        g, = y.gradient(x, gradient=rt.Tensor([3., 4.], logical='always'))
        assert len(calls) == 1
        assert g.uop_logical is not None
        np.testing.assert_array_equal(g.numpy(), [6., 8.])


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('literal', [True, False])
def test_correctness_half_where_rounds_before_widening(device, reverse, literal):
    with Runtime(device=device) as rt:
        cond = rt.Tensor([True, False])
        zero = rt.Tensor(0.).half()
        value = 0.3 if literal else rt.Tensor(0.3).half()
        def selected():
            return cond.where(value, zero) if reverse else cond.where(zero, value)
        expected = np.array([0.300048828125, 0.] if reverse else [0., 0.300048828125], dtype=np.float32)
        np.testing.assert_array_equal(selected().float().numpy(), expected)
        np.testing.assert_array_equal(selected().realize().float().numpy(), expected)
        np.testing.assert_array_equal((selected().float() > 0.30001).numpy(), expected > 0.30001)


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('operation', ['divide', 'multiply', 'subtract', 'zero_division'])
def test_correctness_floating_identities_keep_nonfinite_data(device, operation):
    values = np.array([0., -0., 1., -2., np.inf, -np.inf, np.nan], dtype=np.float32)
    with Runtime(device=device) as rt, np.errstate(all='ignore'):
        x = rt.Tensor(values)
        if operation == 'divide':
            result, expected = (x / x).numpy(), values / values
        elif operation == 'multiply':
            result, expected = (x * 0).numpy(), values * 0
        elif operation == 'zero_division':
            result, expected = ((x * 0) / 0).numpy(), (values * 0) / 0
        else:
            result, expected = (x - x).numpy(), values - values
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(np.signbit(result[expected == 0]), np.signbit(expected[expected == 0]))


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
def test_correctness_unit_dropout_keeps_gradient_and_rng(device):
    with Runtime(device=device) as rt, Context(TRAINING=1):
        rt.Tensor.manual_seed(37)
        expected_random = rt.Tensor.rand(4).numpy()
        rt.Tensor.manual_seed(37)
        x = rt.Tensor([2., -3.])
        y = x.dropout(1.)
        y.sum().backward()
        np.testing.assert_array_equal(y.numpy(), [0., 0.])
        assert x.grad is not None
        np.testing.assert_array_equal(x.grad.numpy(), [0., 0.])
        np.testing.assert_array_equal(rt.Tensor.rand(4).numpy(), expected_random)


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
def test_correctness_unit_dropout_nonfinite_forward(device):
    values = np.array([0., -0., 2., -3., np.inf, -np.inf, np.nan], dtype=np.float32)
    with Runtime(device=device) as rt, Context(TRAINING=1), np.errstate(all='ignore'):
        x = rt.Tensor(values)
        y = x.dropout(1.)
        y.sum().backward()
        result, expected = y.numpy(), values * 0
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(np.signbit(result[:4]), np.signbit(expected[:4]))
        np.testing.assert_array_equal(x.grad.numpy(), np.zeros_like(values))


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('axis', [1, -2])
def test_correctness_unfold_empty_axis(device, axis):
    with Runtime(device=device) as rt:
        x = rt.Tensor.empty(2, 0, 3)
        y = x.unfold(axis, 0, 5)
        assert y.shape == (2, 1, 3, 0)
        y.sum().backward()
        assert x.grad is not None and x.grad.shape == x.shape
        assert x.grad.numpy().size == 0
        assert y.numpy().size == 0
        assert rt.Tensor.empty(0).unfold(0, 0, 1).shape == (1, 0)
        assert rt.Tensor.empty(2, 3).unfold(-1, 0, 5).shape == (2, 1, 0)
        with pytest.raises((ValueError, RuntimeError)):
            x.unfold(axis, 1, 5)
        with pytest.raises((ValueError, RuntimeError)):
            x.unfold(axis, 0, 0)


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('shift', [31, 32, 63])
def test_integer_narrowing_keeps_shift_width(device, shift):
    with Runtime(device=device) as rt:
        x = rt.Tensor([-1, 5], dtype=dtypes.int8).cast(dtypes.int64)
        np.testing.assert_array_equal((x >> shift).numpy(), [-1, 0])


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('bound', ['ordinary', 'minimum', 'clip'])
def test_integer_narrowing_keeps_int_min_remainder(device, bound):
    # Only the proven-negative divisor used to trigger the unsafe int32 rewrite.
    with Runtime(device=device) as rt:
        a = rt.Tensor([-2**31, 5], dtype=dtypes.int32).cast(dtypes.int64)
        b = rt.Tensor([-1, -2], dtype=dtypes.int8)
        if bound == 'minimum':
            b = b.minimum(-1)
        elif bound == 'clip':
            b = b.clip(-5, -1)
        np.testing.assert_array_equal((a % b.cast(dtypes.int64)).numpy(), [0, -1])


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
def test_integer_wrapping_bounds_and_divisor_product(device):
    with Runtime(device=device) as rt:
        x = rt.Tensor([128, 200, 5], dtype=dtypes.uint8).cast(dtypes.int8)
        np.testing.assert_array_equal((x < 0).numpy(), [True, True, False])
        np.testing.assert_array_equal((x == -56).numpy(), [False, True, False])
        y = rt.Tensor([2**31-1, -5], dtype=dtypes.int32)
        np.testing.assert_array_equal(((y // 65536) // 65536).numpy(), [0, -1])
        z = 1 ** rt.Tensor([2], dtype=dtypes.uint8)
        np.testing.assert_array_equal((z + 255).cast(dtypes.uint32).numpy(), [0])
        np.testing.assert_array_equal((1 ** rt.Tensor([2], dtype=dtypes.int8)).bitcast(dtypes.uint8).numpy(), [1])


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('name', ['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'])
def test_integer_power_decomposition_wraps_at_result_width(device, name):
    bits = int(name.removeprefix('uint').removeprefix('int'))
    modulus = 1 << bits
    bases, exponents = [0, 1, 2, 3, 7, 11, 127], [0, 31, 7, 19, 11, 13, 9]
    expected = [pow(b, e, modulus) for b, e in zip(bases, exponents)]
    if name.startswith('int'):
        expected = [x-modulus if x >= modulus//2 else x for x in expected]
    with Runtime(device=device) as rt:
        dtype = getattr(dtypes, name)
        a, b = rt.Tensor(bases, dtype=dtype), rt.Tensor(exponents, dtype=dtype)
        np.testing.assert_array_equal((a ** b).numpy(), np.array(expected, dtype=name))


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('name', ['int8', 'int32', 'int64'])
def test_integer_power_negative_exponents(device, name):
    with Runtime(device=device) as rt:
        dtype = getattr(dtypes, name)
        a = rt.Tensor([-3, 2, -1, -1, 1, 0], dtype=dtype)
        b = rt.Tensor([-1, -3, -3, -2, -1, -1], dtype=dtype)
        np.testing.assert_array_equal((a ** b).numpy(), [0, 0, -1, 1, 1, 0])


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('constant', [False, True])
def test_reduction_collapse_respects_wrapping_and_fractional_indices(device, constant):
    with Runtime(device=device) as rt:
        r = rt.Tensor.arange(300)
        np.testing.assert_array_equal((r.cast(dtypes.uint8) == 3).where(1 if constant else r, 0).sum().numpy(),
                                      2 if constant else 262)
        r = rt.Tensor.arange(5)
        np.testing.assert_array_equal((r.float() == 2.5).where(1 if constant else r, 0).sum().numpy(), 0)


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
def test_reduction_collapse_cast_and_rounding_guards(device):
    with Runtime(device=device) as rt:
        r = rt.Tensor.arange(8, dtype=dtypes.int32)
        y = rt.Tensor([254], dtype=dtypes.int32).realize()
        for dtype, index, expected in [(dtypes.uint8, 1, 4), (dtypes.int64, 2**32+254, 0)]:
            c = rt.Tensor([index], dtype=dtype).realize()
            np.testing.assert_array_equal(((r+y).cast(dtype) == c).where(r+1, 0).sum().numpy(), expected)
        np.testing.assert_array_equal(((r.float()+1e8) < 100000008.).where(1, 0).sum().numpy(), 5)
        a, b = rt.Tensor([1, 2, 3, 4]), rt.Tensor([0, 2, 2, 4])
        np.testing.assert_array_equal((a == b+1).float()[rt.Tensor([0, 2, 1])].numpy(), [1., 1., 0.])


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
@pytest.mark.parametrize('name', ['fp8e4m3', 'fp8e5m2', 'fp8e4m3fnuz', 'fp8e5m2fnuz'])
@pytest.mark.parametrize('materialize', [False, True])
def test_fp8_nan_comparison_keeps_nan_semantics(device, name, materialize):
    with Runtime(device=device) as rt:
        x = rt.Tensor([float('nan')]).cast(getattr(dtypes, name))
        if materialize:
            x.realize()
        np.testing.assert_array_equal((x.float() < 1e6).numpy(), [False])
        np.testing.assert_array_equal((x.float() != 1e6).numpy(), [True])
        np.testing.assert_array_equal(np.isnan(x.float().numpy()), [True])


@pytest.mark.parametrize('device', _COMPILER_DEVICES)
def test_ordinary_tensor_expand_pad_control(device):
    with Runtime(device=device) as rt:
        x = rt.Tensor([1, 2, 3, 4]).reshape(1, 4).expand(4, 4).pad(((0, 1), (0, 0)))
        np.testing.assert_array_equal(x.numpy(), [[1, 2, 3, 4]]*4 + [[0]*4])


def _invalid_uop(rt):
    import ctypes
    from polygrad import _ffi
    from polygrad.uop.ops import UOp
    # Index sentinel, without a materialized Tensor buffer.
    fn = _ffi._lib.poly_uop_full_invalid_by_id
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_void_p
    return UOp(rt._ctx, fn(rt._ctx, None, 0, _ffi._lib.poly_dtype_id_by_name(b'weakint')))


@pytest.mark.parametrize('device', ['cpu', 'interp'])
@pytest.mark.parametrize('case,expected', [
    (0, [True, True, False]), (1, [True, True, False]),
    (2, [False, True]), (3, [True, False]), (4, [False, True]),
])
def test_signed_intermediates_upstream_20261112(device, case, expected):
    # 6a404871b: the original intermediates fit; reassociation must not add UB.
    with Runtime(device=device) as rt:
        t = rt.Tensor.arange(3, dtype=dtypes.int32)
        c = rt.Tensor([False, True])
        a, b, x, y = (rt.Tensor(v, dtype=dtypes.int32)
                      for v in ([1, 0], [1, 1], [2, 0], [2**30, 1]))
        out = [lambda: ((t*2**29-2**30)+t*2**29) < 2**29,
               lambda: ((t-2**30)+t*(2**30-1)) < 2**29,
               lambda: ((a*2**30-2**30)+b*2**30) < 2**29,
               lambda: ((x*-1)*y) < -1,
               lambda: ((c.where(0, b*2**30)-2**30)+c.where(0, b*2**30)) < 2**29][case]()
        np.testing.assert_array_equal(out.numpy(), expected)


@pytest.mark.parametrize('device', ['cpu', 'interp'])
def test_integer_gradient_edges_upstream_20261112(device):
    with Runtime(device=device) as rt:
        x = rt.Tensor([-1.3, .4, 2.6])
        z = (x + (2*x).cast(dtypes.int32).float() +
             (2*x).cast(dtypes.bool).float() + (3*x).half().float()).sum()
        np.testing.assert_array_equal(z.gradient(x)[0].numpy(), [4., 4., 4.])


@pytest.mark.parametrize('device', ['cpu', 'interp'])
@pytest.mark.parametrize('size', [1, 2])
def test_bool_cat_promotion_upstream_20261112(device, size):
    with Runtime(device=device) as rt:
        a, b = rt.Tensor([True]), rt.Tensor([2., 3.][:size])
        for x, y, expected in ((a, b, [1.] + [2., 3.][:size]),
                               (b, a, [2., 3.][:size] + [1.])):
            out = x.cat(y)
            assert out.dtype == dtypes.float32
            assert out.uop.raw == x.cast(dtypes.float32).cat(y.cast(dtypes.float32)).uop.raw
            np.testing.assert_array_equal(out.numpy(), expected)


@pytest.mark.parametrize('device', ['cpu', 'interp'])
@pytest.mark.parametrize('other_gate', [False, True])
def test_store_effects_keep_loop_iterations_upstream_20261112(device, other_gate):
    from polygrad.uop.ops import UOp, AxisType, KernelInfo
    with Runtime(device=device) as rt:
        invalid = _invalid_uop(rt)
        def kernel(c, d):
            r = UOp.range(c.ctx, 4, 0, AxisType.LOOP)
            gate = r.lt(2)
            ci = gate.logical_not().where(r*0, invalid) if other_gate else 0
            return c[ci].store(r.cast(dtypes.int32)).group(
                d[gate.where(r, invalid)].store(1)).end(r).sink(arg=KernelInfo())
        c, d = rt.Tensor.zeros(1, dtype=dtypes.int32).contiguous().custom_kernel(
            rt.Tensor.zeros(4, dtype=dtypes.int32).contiguous(), fxn=kernel)[:2]
        rt.Tensor.realize(c, d)
        np.testing.assert_array_equal(c.numpy(), [3])
        np.testing.assert_array_equal(d.numpy(), [1, 1, 0, 0])


@pytest.mark.parametrize('device', ['cpu', 'interp'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_literal_integer_cast_raises(device, value):
    with Runtime(device=device) as rt:
        with pytest.raises(RuntimeError):
            rt.Tensor(value).cast(dtypes.int32).item()


@pytest.mark.parametrize('device', ['cpu', 'interp'])
@pytest.mark.parametrize('value', [2, 6])
@pytest.mark.parametrize('order', [(0, 1, 2), (1, 0, 2), (0, 2, 1)])
def test_symbolic_custom_kernel_keeps_bound_and_buffer_slots(device, value, order):
    from polygrad.uop.ops import UOp, AxisType, KernelInfo
    with Runtime(device=device) as rt:
        variable = UOp.variable('limit', 1, 8, dtype=dtypes.int32, ctx=rt._ctx).bind(value)
        n = rt.Tensor(variable)
        output = rt.Tensor.zeros(8, dtype=dtypes.int32).contiguous()
        data = rt.Tensor([7] * 8, dtype=dtypes.int32)
        invalid = _invalid_uop(rt)
        def kernel(*params):
            d, n, x = (params[order.index(i)] for i in range(3))
            r = UOp.range(n.ctx, n, 0, AxisType.LOOP)
            return d[r.lt(4).where(r, invalid)].store(x[r] + 1).end(r).sink(
                arg=KernelInfo(opts_to_apply=()))
        inputs = [(output, n, data)[i] for i in order]
        result = inputs[0].custom_kernel(*inputs[1:], fxn=kernel)[order.index(0)]
        np.testing.assert_array_equal(result.numpy(), [8] * min(value, 4) + [0] * (8-min(value, 4)))


@pytest.mark.parametrize('device', ['cpu', 'interp'])
def test_store_dependency_before_empty_custom_loop(device):
    from polygrad.uop.ops import UOp, AxisType, KernelInfo
    with Runtime(device=device) as rt:
        def kernel(p, q):
            r = UOp.range(p.ctx, 0, 0, AxisType.LOOP)
            return q.after(p[0].store(8.), r)[0].store(64.).end(r).sink(
                arg=KernelInfo(opts_to_apply=()))
        output = rt.Tensor.ones(1).contiguous().custom_kernel(rt.Tensor.empty(1), fxn=kernel)[0]
        np.testing.assert_array_equal(output.numpy(), [8.])


@pytest.mark.parametrize('options', [None, (), 'upcast'])
def test_kernel_info_options_preserve_semantic_passes(options):
    from types import SimpleNamespace
    from polygrad.uop.ops import AxisType, UOp, KernelInfo
    with Runtime(device='cpu') as rt:
        options = (SimpleNamespace(op=2, axis=0, arg=2),) if options == 'upcast' else options
        def kernel(out, x):
            r = UOp.range(out.ctx, 4, 0, AxisType.WEAK)
            return out[r].store(x[r] + 1.).end(r).sink(arg=KernelInfo(opts_to_apply=options))
        out = rt.Tensor.empty(4).custom_kernel(rt.Tensor([1., 2., 3., 4.]), fxn=kernel)[0]
        np.testing.assert_array_equal(out.numpy(), [2., 3., 4., 5.])


@pytest.mark.parametrize('case', ['reverse', 'row', 'roll'])
def test_indexed_self_assignment_hazards(case):
    # f0abe5fa7 checks actual read/write indices after rangeification.
    if case == 'reverse':
        x = Tensor([0, 1, 2]).realize()
        x[::-1] = x
        expected = [2, 1, 0]
    elif case == 'row':
        x = Tensor([[0, 1], [2, 3], [4, 5]]).realize()
        x += x[0]
        expected = [[0, 2], [2, 4], [4, 6]]
    else:
        x = Tensor([[0, 1], [2, 3]]).realize()
        x.assign(x.roll(1, 0))
        expected = [[2, 3], [0, 1]]
    np.testing.assert_array_equal(x.numpy(), expected)


@pytest.mark.parametrize('name,program', [
    ('elu', lambda x: (x > 0).where(x, 1.0 * ((x - x.relu()).exp() - 1))),
    ('celu', lambda x: 1.0 * (x / 1.0).elu()),
    ('selu', lambda x: 1.0507009873554805 * x.elu(1.6732632423543772)),
    ('relu6', lambda x: (x.relu() < 6).where(x.relu(), 6)),
    ('hardsigmoid', lambda x: (((1 / 6) * x + .5).relu() < 1).where(((1 / 6) * x + .5).relu(), 1)),
    ('asinh', lambda x: (x < 0).where(-1.0, 1.0) *
     (x * (x < 0).where(-1.0, 1.0) + (x.square() + 1).sqrt()).log()),
    ('logsumexp', lambda x: (x - (m := x.max(keepdim=True).detach()).isfinite().where(m, 0)).exp().sum().log() +
     m.isfinite().where(m, 0).squeeze()),
])
def test_backported_composition_graphs(name, program):
    x = Tensor([-2., 0., 3.])
    expected = program(x)
    actual = getattr(x, name)()
    assert actual.uop.raw == expected.uop.raw
    assert actual._core_uop_logical_raw(actual._tensor) == expected._core_uop_logical_raw(expected._tensor)


def test_half_roundtrip_preserves_rounding():
    x = Tensor([70000., 1.0001, -70000.])
    np.testing.assert_array_equal(x.half().float().numpy(), [np.inf, 1., -np.inf])


def test_weak_constant_promotion_preserves_padding():
    x = Tensor(5).reshape(1, 1).expand(1, 2).pad(((0, 2), (0, 0)))
    np.testing.assert_array_equal((x + Tensor([[1], [2], [3]])).numpy(), [[6, 6], [2, 2], [3, 3]])
    np.testing.assert_array_equal((Tensor(5).reshape(1).pad((1, 1)) == 5).numpy(), [False, True, False])
    np.testing.assert_array_equal(Tensor(1).expand(1).cat(Tensor(2).expand(2), Tensor(3).expand(3)).numpy(), [1, 2, 2, 3, 3, 3])


def test_weak_source_keeps_full_width():
    v = Variable('wide_backport', 0, 2**40).bind(2**35 + 7)
    for t in (Tensor(v) // 2**31, (Tensor(v) - 1) // 2**31, Tensor(v).reshape(1) // 2**31):
        assert t.item() == 16


@pytest.mark.parametrize('name', ['fp8e4m3', 'fp8e4m3fnuz', 'fp8e5m2fnuz'])
def test_fp8_pool_and_sort_padding(name):
    dt = getattr(dtypes, name)
    x = Tensor([-3., -1., -2.], dtype=dt)
    for descending in (False, True):
        values, _ = x.sort(descending=descending)
        np.testing.assert_array_equal(values.float().numpy(),
                                      [-1., -2., -3.] if descending else [-3., -2., -1.])
    pooled = x.reshape(1, 1, 1, 3).max_pool2d((1, 2), stride=1, padding=(1, 1, 0, 0))
    np.testing.assert_array_equal(pooled.float().numpy(), [[[[-3., -1., -1., -2.]]]])


def test_infinite_log_reductions():
    x = Tensor([-np.inf, -np.inf, 0.])
    np.testing.assert_array_equal(x[:2].logsumexp().numpy(), -np.inf)
    np.testing.assert_array_equal(x.logcumsumexp(0).numpy(), [-np.inf, -np.inf, 0.])
    a, b = Tensor([-np.inf, np.inf, 1., -np.inf]), Tensor([-np.inf, np.inf, -np.inf, 1.])
    np.testing.assert_array_equal(a.logaddexp(b).numpy(), [-np.inf, np.inf, 1., 1.])


@pytest.mark.parametrize('op,expected', [('elu', 1.), ('celu', 1.), ('selu', 1.0507)])
def test_exponential_activation_large_gradient(op, expected):
    x = Tensor([100., 300.])
    grad = getattr(x, op)().sum().gradient(x)[0]
    np.testing.assert_allclose(grad.numpy(), [expected, expected], rtol=1e-6)


@pytest.mark.parametrize('op,expected', [('erf', 2/np.sqrt(np.pi)), ('asin', 1.), ('asinh', 1.)])
def test_zero_activation_gradient(op, expected):
    x = Tensor([0.])
    np.testing.assert_allclose(getattr(x, op)().sum().gradient(x)[0].numpy(), [expected], rtol=2e-5)


def test_large_activation_values():
    x = Tensor([-1.e10, 0., 1.e10])
    np.testing.assert_allclose(x.asinh().numpy(), np.arcsinh([-1.e10, 0., 1.e10]), rtol=1e-6)
    np.testing.assert_array_equal(x.relu6().numpy(), [0., 0., 6.])
    np.testing.assert_array_equal(x.hardsigmoid().numpy(), [0., .5, 1.])
    boundary = Tensor([0., 6., 7.])
    np.testing.assert_array_equal(boundary.relu6().sum().gradient(boundary)[0].numpy(), [0., 0., 0.])


def test_integer_variance_accumulates_float_squares():
    np.testing.assert_allclose(Tensor([1, 2, 3, 4]).var().numpy(), 5/3, rtol=1e-6)


def test_half_max_gradient_many_ties():
    x = Tensor.ones(70000, dtype=dtypes.float16).contiguous()
    # Division is accumulated in float32, then rounded to the gradient dtype.
    expected = np.full(70000, np.float16(1 / 70000), dtype=np.float16)
    np.testing.assert_array_equal(x.max().gradient(x)[0].numpy(), expected)


@pytest.mark.parametrize('shape,index,value', [
    ((6, 6), (slice(2, 4), slice(3, 5)), [[1., 1.], [1., 1.]]),
    ((6, 6), (slice(2, 4), slice(3, 5)), [1., 2.]),
    ((6, 6), (slice(2, 4), slice(3, 5)), 1.),
    ((6, 6), (3, 4), 1.),
    ((6, 6), (3, None, 4, None), 1.),
    ((4, 4, 4, 4), (Ellipsis, slice(1, 3), slice(None)), 4.),
    ((4, 4, 4, 4), (Ellipsis, slice(1, 3)), 4),
    ((4, 4, 4, 4), (2, slice(1, 3), None, 1), 4),
    ((4, 4, 4, 4), (slice(1, 3), slice(None), slice(0, 4, 2)), 4),
    ((4, 4, 4, 4), (slice(1, 3), slice(None), slice(None), slice(0, 3)), 4),
    ((6, 6), (slice(1, 5, 2), slice(0, 5, 3)), 1.),
    ((6, 6), (slice(5, 1, -2), slice(5, 0, -3)), 1.),
    ((6, 6), (slice(None), slice(0, 6, 2)), 1.),
    ((3, 3), (slice(0, 2, 2), slice(0, 3, 3)), 1.),
    ((4,), slice(2, 0, -4), 1.),
])
@pytest.mark.parametrize('realize', [False, True])
def test_strided_assignment_updates_base(realize, shape, index, value):
    x = Tensor.zeros(shape).contiguous()
    if realize:
        x.realize()
    x[index] = Tensor(value) if isinstance(value, list) else value
    expected = np.zeros(shape)
    expected[index] = value
    np.testing.assert_array_equal(x.numpy(), expected)


def test_lazy_reshape_assignment_updates_base():
    x = Tensor([1., 2., 3., 4.]).realize()
    x.reshape(2, 2).assign(Tensor([[5., 6.], [7., 8.]]))
    np.testing.assert_array_equal(x.numpy(), [5., 6., 7., 8.])
    y = Tensor([[1., 2., 3., 4.]]).realize()
    y[0] = 7
    np.testing.assert_array_equal(y.numpy(), [[7., 7., 7., 7.]])


@pytest.mark.parametrize('shape,formula', [((3, 3, 4), 'iij->ij'), ((3, 4, 3), 'iji->ij'), ((3, 3, 2), 'iij->j')])
def test_einsum_repeated_nonfinal_axis(shape, formula):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    np.testing.assert_array_equal(Tensor.einsum(formula, Tensor(data)).numpy(), np.einsum(formula, data))


def test_interpolate_single_aligned_output():
    x = Tensor([[[1., 2., 3.]]])
    np.testing.assert_array_equal(x.interpolate((1,), mode='linear', align_corners=True).numpy(), [[[1.]]])


@pytest.mark.parametrize('dtype,op,depth', [
    (np.int32, 'ADD', 1), (np.float32, 'ADD', 1), (np.float64, 'ADD', 1),
    (np.int8, 'MUL', 1), (np.uint8, 'MUL', 1),
    (np.int32, 'ADD', 3), (np.float32, 'ADD', 3),
])
def test_x86_spilled_reduction_accumulators(dtype, op, depth):
    """PG-DIV-119. More live accumulators than registers, including nested loops."""
    from polygrad.uop.ops import AxisType, KernelInfo, Ops, UOp
    with Runtime(device='X86') as rt:
        rows, width = 25, 17
        shape = (rows, width) if depth == 1 else (rows, width, depth)
        data = np.random.default_rng(42).integers(0 if dtype == np.uint8 else -4, 5, shape).astype(dtype)
        if op == 'MUL':
            data[:, 2:] = 1  # Avoid overflow while keeping the entire loop live.

        def kernel(out, x):
            k = UOp.range(out.ctx, width, 0, AxisType.WEAK)
            if depth == 1:
                values = [x[i, k] for i in range(rows)]
            else:
                j = UOp.range(out.ctx, depth, 1, AxisType.WEAK)
                values = [x[i, k, j].reduce(j, arg=Ops.MAX) for i in range(rows)]
            stores = [out[i].store(v.reduce(k, arg=Ops[op])) for i, v in enumerate(values)]
            return stores[0].sink(*stores[1:], arg=KernelInfo(opts_to_apply=()))

        x = rt.Tensor(data)
        out = rt.Tensor.empty(rows, dtype=x.dtype).custom_kernel(x, fxn=kernel)[0]
        expected = data if depth == 1 else data.max(axis=2)
        np.testing.assert_array_equal(out.numpy(), (np.prod if op == 'MUL' else np.sum)(expected, axis=1))


@pytest.mark.parametrize('count', [1, 4, 17])
def test_x86_nan_and_mixed_width_selections(count):
    with Runtime(device='X86') as rt:
        values = np.resize(np.array([np.nan, 1., 2., -1.], dtype=np.float32), count)
        x = rt.Tensor(values)
        a, b = rt.Tensor(np.arange(count, dtype=np.int32)+10), rt.Tensor(-np.arange(count, dtype=np.int32)-1)
        for op in ['__lt__', '__gt__', '__ne__', '__eq__']:
            np.testing.assert_array_equal(getattr(x, op)(1).where(a, b).numpy(), np.where(getattr(values, op)(1), a.numpy(), b.numpy()))
        p, q = a.cast(dtypes.float64), b.cast(dtypes.float64)
        np.testing.assert_array_equal((x < 1).where(p, q).numpy(), np.where(values < 1, p.numpy(), q.numpy()))


def test_x86_uint8_index_address():
    # Previously faulted in generated machine code; kept isolated by the test runner when reproducing.
    with Runtime(device='X86') as rt:
        x = rt.Tensor([10., 20., 30., 40.])
        i = rt.Tensor([1, 2, 3, 0], dtype=dtypes.uint8)
        np.testing.assert_array_equal(x[i].numpy(), [20., 30., 40., 10.])


def test_x86_half_compare_to_const():
    with Runtime(device='X86') as rt:
        x = rt.Tensor([-1., 1.], dtype=dtypes.float16)
        yes, no = rt.Tensor.ones(2, dtype=dtypes.float16), rt.Tensor.zeros(2, dtype=dtypes.float16)
        np.testing.assert_array_equal((x > 0).where(yes, no).float().numpy(), [0., 1.])


@pytest.mark.parametrize('count', [1, 4, 17])
def test_x86_padded_bool_float_where(count):
    with Runtime(device='X86') as rt:
        data = np.resize([True, False], count)
        condition = rt.Tensor(data).pad(((1, 2),))
        yes, no = rt.Tensor.ones(count + 3), rt.Tensor.full((count + 3,), -2.)
        np.testing.assert_array_equal(condition.where(yes, no).numpy(), np.where(np.pad(data, (1, 2)), 1., -2.))
        for index in (0, 1):
            assert condition[index].where(yes[0], no[0]).item() == (1. if index else -2.)


@pytest.mark.parametrize('name,maximum', [('fp8e4m3', 448.), ('fp8e5m2', np.inf),
                                        ('fp8e4m3fnuz', 240.), ('fp8e5m2fnuz', 57344.)])
def test_fp8_extrema_and_signed_zero(name, maximum):
    dt = getattr(dtypes, name)
    zero = Tensor([0., -0.]).cast(dt).bitcast(dtypes.uint8)
    np.testing.assert_array_equal(zero.numpy(), [0, 0 if 'fnuz' in name else 128])
    x = Tensor([[-1., 0., 1.], [0., 2., 4.]]).cast(dt).contiguous()
    np.testing.assert_array_equal(x.max(axis=1).float().numpy(), [1., 4.])
    np.testing.assert_array_equal(x.min(axis=1).float().numpy(), [-1., 0.])
    # FP8 casts saturate, including e5m2; test infinity by its stored bits.
    if name == 'fp8e5m2':
        np.testing.assert_array_equal(Tensor([252, 124], dtype=dtypes.uint8).bitcast(dt).float().numpy(), [-np.inf, np.inf])
    else:
        np.testing.assert_array_equal(Tensor([-maximum, maximum]).cast(dt).float().numpy(), [-maximum, maximum])


@pytest.mark.parametrize('name,mantissa,bias', [('fp8e4m3', 3, 7), ('fp8e5m2', 2, 15),
                                            ('fp8e4m3fnuz', 3, 8), ('fp8e5m2fnuz', 2, 16)])
def test_fp8_smallest_normals(name, mantissa, bias):
    bits = list(range(1 << mantissa, 2 << mantissa))
    expected = [(1 + i / (1 << mantissa)) * 2**(1 - bias) for i in range(1 << mantissa)]
    np.testing.assert_array_equal(Tensor(bits, dtype=dtypes.uint8).bitcast(getattr(dtypes, name)).float().numpy(), expected)


@pytest.mark.parametrize('stride', [1, (1, 1)])
def test_conv2d_same_padding_with_tuple_dilation(stride):
    from polygrad.nn import Conv2d
    conv = Conv2d(1, 1, (3, 5), padding='same', stride=stride, dilation=(2, 3), bias=False)
    assert conv.padding == (6, 6, 2, 2)
    conv.weight.assign(Tensor.ones(1, 1, 3, 5)).realize()
    x = Tensor.arange(28 * 31).float().reshape(1, 1, 28, 31)
    expected = x.conv2d(conv.weight, padding=(6, 6, 2, 2), dilation=(2, 3))
    actual = conv(x)
    assert actual.shape == x.shape
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())


@pytest.mark.parametrize('name', ['float16', 'bfloat16', 'fp8e4m3', 'fp8e5m2', 'fp8e4m3fnuz', 'fp8e5m2fnuz'])
@pytest.mark.parametrize('args', [(0, 10, 3), (0, 200, 1), (5.5, 175.5, 2.5),
                                  (0., 10., .1), (-3., 3., .03), (0., 200., .3)])
def test_arange_low_precision_accumulates_before_cast(name, args):
    dt = getattr(dtypes, name)
    expected = Tensor.arange(*args).cast(dt).float().numpy()
    np.testing.assert_array_equal(Tensor.arange(*args, dtype=dt).float().numpy(), expected)


def test_repeat_rejects_negative_counts():
    with pytest.raises((ValueError, RuntimeError), match='repeat|negative'):
        Tensor.ones(2, 3).repeat(-1, 2)


def test_selu_default_constants_match_reference():
    x = Tensor([-1., 1.], dtype=dtypes.float64)
    alpha, gamma = 1.6732632423543772, 1.0507009873554805
    np.testing.assert_allclose(x.selu().numpy(), [gamma * alpha * np.expm1(-1), gamma], rtol=1e-12)


@pytest.mark.parametrize('dtype', [dtypes.uint8, dtypes.uint16])
@pytest.mark.parametrize('count', [1, 4, 257])
def test_narrow_unsigned_intermediates_wrap(dtype, count):
    # Upstream 51f657643: a later shift/comparison must see the narrow result.
    mask = dtype.max
    values = np.resize(np.array([mask, 0, 1, 3, mask // 2, mask - 1], dtype=np.uint64), count)
    x = Tensor(values.astype(np.uint8 if dtype == dtypes.uint8 else np.uint16)).realize()
    cases = [((x + 1) >> 4, ((values + 1) & mask) >> 4),
             ((x - 4) >> 4, ((values - 4) & mask) >> 4),
             ((x * 2) >> 4, ((values * 2) & mask) >> 4),
             ((-x) >> 4, ((-values) & mask) >> 4),
             ((x << 4) >> 4, ((values << 4) & mask) >> 4),
             ((x * x) >> 4, ((values * values) & mask) >> 4),
             ((x + 1) < 1, ((values + 1) & mask) < 1)]
    for actual, expected in cases:
        np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
def test_lazy_sum_between_view_writes(logical):
    with Runtime(logical=logical) as rt:
        t = rt.Tensor.zeros(6).contiguous().realize()
        s0 = t.sum()
        old_root = s0.uop.raw
        t[:3].assign(1.)
        assert s0.uop.raw == old_root
        s1 = t.sum()
        t[3:].assign(2.)
        s2 = t.sum()
        assert [s0.item(), s1.item(), s2.item()] == [0., 3., 9.]


@pytest.mark.parametrize('kind', ['alu', 'reduce', 'cast', 'contiguous', 'detach'])
def test_assign_into_unrealized_view(kind):
    a = Tensor([[1, 2], [3, 4]]).realize()
    if kind == 'alu': c = a + 1
    elif kind == 'reduce': c = a.sum(axis=0).reshape(1, 2)
    elif kind == 'cast': c = a.float()
    elif kind == 'contiguous': c = a.T.contiguous()
    else: c = (a + 1).detach()
    expected = {'alu': [[2, 99], [4, 99]], 'reduce': [[4, 99]],
                'cast': [[1, 99], [3, 99]], 'contiguous': [[1, 99], [2, 99]],
                'detach': [[2, 99], [4, 99]]}[kind]
    c[:, 1:2].assign(Tensor.full((len(expected), 1), 99, dtype=c.dtype))
    np.testing.assert_array_equal(c.numpy(), expected)
    np.testing.assert_array_equal(a.numpy(), [[1, 2], [3, 4]])


def test_assign_reading_pending_lazy_write():
    a, b = Tensor([1., 1.]).realize() + 0, Tensor([2., 2.]).realize() + 0
    b[:1].assign(b[:1] + a[:1] * 0 + 1)
    a[:1].assign(a[:1] - b[:1])
    assert a.tolist() == [-2., 1.]
    assert b.tolist() == [3., 2.]


@pytest.mark.parametrize('mode,expected', [
    ('slice', [[0, 0, 0], [1, 1, 1]]),
    ('reshape', [[1, 1, 0], [0, 0, 0]]),
    ('permute', [[1, 0, 0], [1, 0, 0]]),
    ('flip', [[1, 1, 1], [0, 0, 0]]),
])
def test_partial_store_gradients(mode, expected):
    # Upstream f07260ea1: only the written region loses its original gradient.
    x = Tensor([[1., 2., 3.], [4., 5., 6.]])
    y = x.clone()
    view = {'slice': lambda t: t[:1], 'reshape': lambda t: t.reshape(3, 2)[1:],
            'permute': lambda t: t.permute(1, 0)[1:],
            'flip': lambda t: t.flip((0, 1))[:1]}[mode](y)
    value = Tensor.full(view.shape, 7.)
    view.assign(value)
    gx, gv = y.sum().gradient(x, value)
    np.testing.assert_array_equal(gx.numpy(), expected)
    np.testing.assert_array_equal(gv.numpy(), np.ones(value.shape))

def test_x86_floating_negation_flips_both_zeros():
    from polygrad import Runtime
    with Runtime(device='X86') as rt:
        x = rt.Tensor([0., -0., 1., -1.]).realize()
        np.testing.assert_array_equal((-x).numpy().view(np.uint32),
                                      np.array([-0., 0., -1., 1.], dtype=np.float32).view(np.uint32))
