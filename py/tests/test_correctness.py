"""Cross-feature checks with independent values and explicit error controls."""
import copy
import weakref
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

from polygrad import Context, Device, Jit, Tensor, Variable, create, dtypes, nn
from polygrad.helpers import POLY_TUNE, TRAINING
from polygrad.jit import JitError
from polygrad.uop.ops import AxisType, KernelInfo, UOp


@pytest.mark.parametrize('prepare', ['list', 'array', 'realized'])
@pytest.mark.parametrize('reverse', [False, True])
def test_clone_isolation(prepare, reverse):
    values = np.arange(1, 5, dtype=np.float32)
    a = Tensor(values.copy() if prepare == 'array' else values.tolist())
    if prepare == 'realized':
        a.realize()
    view = a[1:3]
    b = a.clone().realize()
    if reverse:
        a, b = b, a
    a.assign(a * 2).realize()
    np.testing.assert_array_equal(a.numpy(), 2 * values)
    np.testing.assert_array_equal(b.numpy(), values)
    np.testing.assert_array_equal(view.numpy(), values[1:3] * (1 if reverse else 2))


def test_two_pending_clones_realized_together():
    x = Tensor([2., 3.])
    a, b = x.clone(), x.clone()
    Tensor.realize(a, b)
    a.assign(a * 2).realize()
    x.assign(x + 1).realize()
    np.testing.assert_array_equal(x.numpy(), [3, 4])
    np.testing.assert_array_equal(a.numpy(), [4, 6])
    np.testing.assert_array_equal(b.numpy(), [2, 3])


@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
@pytest.mark.parametrize('same_update', [False, True])
def test_first_assignment_owns_destination(logical, same_update):
    with create(device=Device.DEFAULT, logical=logical) as rt:
        x = rt.Tensor([1., 2.]).realize()
        a, b = x * 2, x * 2
        before = a[:1]
        calls = rt.GlobalCounters.kernel_count
        a += 1
        if same_update:
            b += 1
        assert rt.GlobalCounters.kernel_count == calls
        root = a.uop_physical
        assert root.op_name == 'AFTER' and root.src[0].has_buffer_identity()
        assert root.src[1].op_name == 'STORE' and root.src[1].src[0] == root.src[0]
        if logical != 'never':
            assert a.uop_logical.src[0].has_buffer_identity()
        after = a[:1]
        a.realize(b)
        a.assign(a + 10).realize()
        np.testing.assert_array_equal(a.numpy(), [13., 15.])
        np.testing.assert_array_equal(b.numpy(), [3., 5.] if same_update else [2., 4.])
        np.testing.assert_array_equal(before.numpy(), [2.])
        np.testing.assert_array_equal(after.numpy(), [13.])


@pytest.mark.parametrize('joint', [True, False])
@pytest.mark.parametrize('reverse', [True, False])
def test_first_write_preserves_later_reader(joint, reverse):
    with create(device=Device.DEFAULT) as rt:
        x = rt.Tensor([1., 2.]).realize()
        a = x * 2
        a += 10
        # A scan for aliases at assignment time would miss this reader.
        b = x * 2
        first, second = (b, a) if reverse else (a, b)
        if joint:
            first.realize(second)
        else:
            first.realize()
            second.realize()
        np.testing.assert_array_equal(a.numpy(), [12., 14.])
        np.testing.assert_array_equal(b.numpy(), [2., 4.])
        a.assign(a + 1).realize()
        np.testing.assert_array_equal(b.numpy(), [2., 4.])


@pytest.fixture(params=['first_write', 'realized'])
def initialized_pair(request):
    with create(device=Device.DEFAULT) as rt:
        x = rt.Tensor([1., 2.]).realize()
        if request.param == 'first_write':
            a, b = x * 3, x * 3
            a.assign(x * 2)
            b.assign(x * 2)
        else:
            a, b = x * 2, x * 2
            a.realize(b)
        yield rt, a, b


def test_equal_first_writes_backward(initialized_pair):
    _, a, b = initialized_pair
    (a + 3 * b).sum().backward()
    a.grad.realize(b.grad)
    np.testing.assert_array_equal(a.grad.numpy(), [1., 1.])
    np.testing.assert_array_equal(b.grad.numpy(), [3., 3.])


def test_equal_first_writes_replay(initialized_pair):
    rt, a, b = initialized_pair
    a.realize(b)

    @rt.jit
    def add(t):
        t.assign(t + 10)
        return t * 1.

    for _ in range(2):
        add(rt.Tensor([1., 2.]).realize()).realize()
    add(a).realize()
    np.testing.assert_array_equal(a.numpy(), [12., 14.])
    np.testing.assert_array_equal(b.numpy(), [2., 4.])


def test_equal_first_writes_model_round_trip(initialized_pair):
    rt, a, b = initialized_pair
    a.realize(b)
    model = rt.Model.from_tensors(params={'a': a, 'b': b}, outputs={'z': a + 3 * b})
    loaded = rt.Model.load(model.save())
    try:
        loaded.place(Device.DEFAULT)
        np.testing.assert_array_equal(loaded.forward()['z'], [8., 16.])
        loaded.write_buffer('a', np.array([10., 20.], np.float32))
        np.testing.assert_array_equal(loaded.forward()['z'], [16., 32.])
    finally:
        loaded.dispose()
        model.dispose()


def test_zero_scale_does_not_hide_float_overflow():
    x = Tensor(np.array([np.finfo(np.float32).max, 1.], dtype=np.float32)).realize()
    np.testing.assert_array_equal((x * 2. * 0.).numpy(), [np.nan, 0.])


@pytest.mark.parametrize('dtype,x,a,b', [
    (np.float16, 16384, 2.**-13, 2.**-13),
    (np.float16, 16384, -.7 * 2.**-12, 2.**-12),
    (np.float16, .01, 1000., 100.),
    (np.float32, 2.**100, 2.**-80, 2.**-80),
    (np.float32, 2.**100, .7 * 2.**-74, 2.**-75),
    (np.float32, 2.**-100, 2.**80, 2.**80),
])
def test_extreme_product_scales(dtype, x, a, b):
    # The intermediate and result are normal even when the combined scale is not.
    data = np.array([x, -x, 0.], dtype=dtype)

    @Jit
    def step(t, seed):
        y = t * a * b
        dx, = y.gradient(t, gradient=seed)
        return y.realize(dx), dx

    for i in range(3):
        values, seed = np.roll(data, i), np.roll(data, i + 1)
        y, dx = step(Tensor(values).realize(), Tensor(seed).realize())
        np.testing.assert_array_equal(y.numpy(), values * dtype(a) * dtype(b))
        np.testing.assert_array_equal(dx.numpy(), seed * dtype(b) * dtype(a))


@pytest.mark.parametrize('dtype', ['float16', 'float32'])
def test_square_gradient_with_existing_contribution(dtype):
    # At x=1, (-seed + seed) + seed fits. Summing the two square
    # contributions first would overflow despite a finite loss and derivative.
    seed = np.array([np.finfo(dtype).max * .75, 1, -1], dtype=dtype)
    x = Tensor(np.ones_like(seed)).realize()
    c = Tensor(-np.ones_like(seed)).realize()
    dx, = (x*x + c*x).gradient(x, gradient=Tensor(seed).realize())
    np.testing.assert_array_equal(dx.numpy(), seed)


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('dtype', ['float16', 'float32'])
def test_joint_sigmoid_prediction_and_weight_update(dtype, compiled):
    # A saturated example contributes zero. The other three determine the update.
    inputs = np.array([[-100, 1], [1, 2], [-1, .5], [2, -1]], dtype=dtype)
    targets = np.array([0, 1, 0, 1], dtype=dtype)
    data = Tensor(inputs).realize()
    target = Tensor(targets).realize()
    w = Tensor([1., .5], dtype=dtype).realize()
    opt = nn.optim.SGD([w], lr=.1)

    def step(x, t):
        opt.zero_grad()
        pred = (x * w).sum(1).sigmoid()
        loss = (pred - t).square().mean()
        loss.backward()
        return loss.realize(pred, *opt.schedule_step()), pred

    train = Jit(step) if compiled else step
    ref = np.array([1., .5])
    with Context(TRAINING=1):
        for _ in range(5):
            _, prediction = train(data, target)
            p = 1 / (1 + np.exp(-(inputs @ ref)))
            ref -= .05 * (inputs.T @ ((p - targets) * p * (1 - p)))
            tol = 2e-3 if dtype == 'float16' else 2e-7
            np.testing.assert_allclose(prediction.numpy(), p, atol=tol, rtol=0)
            np.testing.assert_allclose(w.numpy(), ref, atol=tol, rtol=0)


@Context(TRAINING=1)
def test_pending_step_reads_current_learning_rate():
    from polygrad.nn.optim import SGD
    p = Tensor([1.])
    p.grad = Tensor([1.])
    opt = SGD([p], lr=0.1)
    pending = opt.schedule_step()
    opt.lr.assign([0.2]).realize()
    Tensor.realize(*pending)
    np.testing.assert_allclose(p.numpy(), [0.8], atol=1e-6)


@pytest.mark.parametrize('dst', ['int64', 'uint64'])
@pytest.mark.parametrize('src', ['float16', 'float32', 'float64'])
def test_emulated_long_cast_splits_before_narrowing(src, dst):
    data = [0.5, 5.75, 65504]
    if src != 'float16':
        data.extend([2**31, 2**32-256, 2**33+2**12, 2**40, 2**62])
        if dst == 'uint64': data.append(2**63)
    if src == 'float64': data.extend([2**32-0.25, 2**32+1.25, 2**53-1])
    if dst == 'int64':
        data.extend([-v for v in data])
        if src != 'float16': data.append(-2**63)
    x = np.asarray(data, dtype=src)
    with Context(EMULATED_DTYPES='long'):
        np.testing.assert_array_equal(Tensor(x).cast(dst).numpy(), x.astype(dst))


@pytest.mark.parametrize('name,m,bias,top', [('fp8e4m3', 3, 7, 126), ('fp8e5m2', 2, 15, 123),
                                         ('fp8e4m3fnuz', 3, 8, 127), ('fp8e5m2fnuz', 2, 16, 127)])
def test_fp8_bytes_and_rounding(name, m, bias, top):
    # Decode each byte directly from the format, including signed zeros and subnormals.
    bits = np.arange(256, dtype=np.uint8)
    exponent, fraction = np.divmod((bits & 127).astype(np.int32), 1 << m)
    ref = np.ldexp((exponent != 0) + fraction / (1 << m), np.maximum(exponent, 1) - bias)
    ref[128:] *= -1
    ref[(bits & 127) > top] = np.nan
    if name == 'fp8e5m2': ref[[124, 252]] = [np.inf, -np.inf]
    if name.endswith('fnuz'): ref[128] = np.nan
    ref = ref.astype(np.float32)
    actual = Tensor(bits).bitcast(name).float().numpy()
    np.testing.assert_array_equal(actual, ref)
    np.testing.assert_array_equal(np.signbit(actual[ref == 0]), np.signbit(ref[ref == 0]))

    # Just below, at and just above every midpoint. Ties round to the even byte.
    lo = bits[:top]
    mid = (ref[:top] + ref[1:top+1]) * .5
    x = np.concatenate((np.nextafter(mid, -np.inf), mid, np.nextafter(mid, np.inf)))
    expected = np.concatenate((lo, lo + (lo & 1), lo + 1))
    negative = expected | 128
    if name.endswith('fnuz'): negative[expected == 0] = 0
    expected = np.concatenate((expected, negative))
    data = np.concatenate((x, -x))
    np.testing.assert_array_equal(Tensor(data).cast(name).float().numpy(), ref[expected])
    np.testing.assert_array_equal(Tensor(data).cast(name).realize().bitcast('uint8').numpy(), expected)


@pytest.mark.parametrize('dtype', [np.int64, np.uint64])
@pytest.mark.parametrize('emulate', [False, True])
@pytest.mark.parametrize('result,precision', [(np.float32, 24), (np.float64, 53)])
def test_long_to_float_rounding(dtype, emulate, result, precision):
    # Probe both sides of a halfway point and both tie parities. Round in
    # integer arithmetic so the oracle never goes through binary64 first.
    values = [0, 1, int(np.iinfo(dtype).max)]
    for bit in range(precision, 64):
        half = 1 << (bit - precision)
        for base in (1 << bit, 3 << (bit - 1)):
            for odd in (1, 3):
                values.extend(base + odd * half + delta for delta in (-1, 0, 1))
    if dtype == np.int64:
        values = [n for n in values if n < 2**63]
        values += [-n for n in values] + [-2**63]

    def rounded(n):
        step = 1 << max(0, abs(n).bit_length() - precision)
        q, r = divmod(n, step)
        return (q + (2*r > step or (2*r == step and q % 2))) * step

    expected = np.array([rounded(n) for n in values], dtype=result)
    with Context(EMULATED_DTYPES='long' if emulate else ''):
        actual = Tensor(np.array(values, dtype=dtype)).cast(np.dtype(result).name).numpy()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_negative_zero_fill(dtype):
    x = Tensor(np.array([-0., 2., 3., 4.], dtype=dtype)).realize()
    cond = Tensor.arange(4) < 2
    for result, values in ((x.pad(((1, 1),), value=-0.), [-0., -0., 2., 3., 4., -0.]),
                           (x.pad_to(5, value=-0.), [-0., 2., 3., 4., -0.]),
                           (cond.where(x, -0.), [-0., 2., -0., -0.]),
                           (cond.where(-0., x), [-0., -0., 3., 4.]),
                           (cond.where(x, 0.), [-0., 2., 0., 0.])):
        actual = result.numpy()
        np.testing.assert_array_equal(actual, values)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(values))
    integer = Tensor([1], dtype='int32')
    assert integer.pad_to(2, value=-0.).dtype == integer.dtype


def test_identity_padding_and_scalar_bitcast():
    x = Tensor.empty(3, dtype=dtypes.u16)
    assert x.pad(((0, 0),), value=-0.) is x
    for target in (dtypes.u32, dtypes.u8):
        with pytest.raises(RuntimeError, match='unsupported size in bitcast'):
            Tensor.empty((), dtype=dtypes.u16).bitcast(target)


def test_symbolic_integer_index():
    x = Tensor.arange(12).reshape(3, 4)
    for i in (-1, 0, 1):
        v = Variable('i', -1, 1).bind(i)
        np.testing.assert_array_equal(x[v, Tensor([0, 1, 2])].numpy(), np.arange(12).reshape(3, 4)[i, :3])


def test_advanced_write_broadcasts_into_selected_shape():
    x = Tensor.zeros(3, dtype=dtypes.int).contiguous()
    x[Tensor([0, 1, 2])] = Tensor([[7, 8, 9]])
    assert x.tolist() == [7, 8, 9]
    with pytest.raises(ValueError, match='broadcast'):
        x[Tensor([0])] = Tensor([1, 2])
    assert x.tolist() == [7, 8, 9]


def test_assign_broadcast_weak_value():
    rhs = (Tensor([5, 6]) + Tensor.arange(2) == 7).where(0, 1).pad(((1, 0),))
    target = Tensor.full((2, 3), 42, dtype="int32").contiguous().realize()
    target.assign(rhs)
    np.testing.assert_array_equal(target.numpy(), [[0, 1, 0]] * 2)
    with pytest.raises(RuntimeError, match="assign dtype mismatch"):
        target.assign(Tensor([1., 2., 3.]))
    with pytest.raises(RuntimeError, match="assign dtype mismatch"):
        target.assign((Tensor.arange(3) < 2).where(0.5, 1.5))


@pytest.mark.parametrize('dtype', [np.int32, np.float32])
def test_repeat_full_reduction(dtype):
    a = np.arange(1, 7, dtype=dtype).reshape(2, 3)
    x = Tensor(a)
    for y in (x.repeat(2, 1), x.reshape(1, 2, 3).expand(2, 2, 3).reshape(4, 3)):
        assert y.sum().item() == 42
        assert y.square().sum().item() == 182
        if dtype == np.float32:
            assert y.mean().item() == 3.5
            np.testing.assert_array_equal(y.square().sum().gradient(x)[0].numpy(), 4*a)


@pytest.mark.parametrize('n', [16, 64, 127])
@pytest.mark.parametrize('op', ['min', 'max'])
def test_extremum_gradient_matches_stored_winners(op, n):
    a = np.random.RandomState(0).randn(n, 48).astype(np.float32)
    # A column shift preserves every winner, including exact ties.
    a[:2, 0] = 9 if op == 'max' else -9
    x, d = Tensor(a), Tensor(np.zeros_like(a))
    h = x + x.var(0, keepdim=True) + d
    g, = getattr(h, op)(0).sum().gradient(d)
    mask = a == getattr(a, op)(axis=0)
    np.testing.assert_array_equal(g.numpy(), mask / mask.sum(0))


@pytest.mark.parametrize('pcontig', [2, 3])
def test_partial_stage_chained_matmul(pcontig, monkeypatch):
    monkeypatch.setenv('PCONTIG', str(pcontig))
    with create(device=Device.DEFAULT) as rt:
        rng = np.random.default_rng(349)
        a, b, c = rng.integers(-2, 3, (3, 16, 16)).astype(np.float32)
        np.testing.assert_array_equal((rt.Tensor(a) @ rt.Tensor(b) @ rt.Tensor(c)).numpy(), a @ b @ c)


@pytest.mark.parametrize('padding', [0, 1])
@pytest.mark.parametrize('pcontig', [0, 2, 3])
def test_pooled_sum_gradient_preserves_close_winners_and_ties(padding, pcontig, monkeypatch):
    monkeypatch.setenv('PCONTIG', str(pcontig))
    with create(device=Device.DEFAULT) as rt:
        a = np.array([[-3, -3, -4, -5], [-6, -7, -4, -4],
                      [-2, -3, -5, -4], [-3, -3, -5, -4]], dtype=np.float32)
        a[2, 1] = np.nextafter(a[2, 0], np.float32(0))
        data = np.stack((a, np.zeros_like(a)))
        x = rt.Tensor(data)
        pooled = x.sum(0).reshape(1, 1, 4, 4).max_pool2d((2, 2), stride=2, padding=padding)
        grad, = pooled.sum().gradient(x)
        side = 2 + padding
        windows = np.pad(a, padding, constant_values=-np.inf).reshape(side, 2, side, 2)
        winners = windows.max((1, 3), keepdims=True)
        mask = windows == winners
        weights = np.divide(mask, mask.sum((1, 3), keepdims=True), dtype=data.dtype)
        expected = weights.reshape(2*side, 2*side)[padding:padding+4, padding:padding+4]
        np.testing.assert_array_equal(pooled.numpy().ravel(), winners.ravel())
        np.testing.assert_array_equal(grad.numpy(), np.broadcast_to(expected, data.shape))


@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
def test_cross_device_slice_writes(logical):
    with create(device='CPU', logical=logical) as rt:
        @Jit
        def copy(a, b):
            left = a[1:3].assign(b[3:5].to(a.device))
            right = a[4:5].assign(b[1:2].to(a.device))
            Tensor.realize(left, right)
            return a

        for i in range(4):
            a = rt.Tensor([0.] * 6).realize()
            b = rt.Tensor(np.arange(6, dtype=np.float32) + i, device='INTERP').realize()
            start = rt.GlobalCounters.kernel_count
            result = copy(a, b)
            assert rt.GlobalCounters.kernel_count - start == 2
            expected = [0, i+3, i+4, 0, i+1, 0]
            assert a.tolist() == result.tolist() == expected


@pytest.mark.parametrize('source', ['contiguous', 'transfer', 'disk'])
@pytest.mark.parametrize('joint', [False, True])
def test_pending_assign_reads_previous_version(source, joint, tmp_path):
    a = np.arange(1, 5, dtype=np.float32)
    if source == 'disk':
        path = tmp_path / 'values.bin'
        a.tofile(path)
        z = Tensor(path, dtype='float32').to('CPU')
    elif source == 'transfer':
        z = (Tensor(a/2, device='INTERP')*2).to('CPU')
    else:
        z = (Tensor(a/2, device='CPU')*2).contiguous()
    x = Tensor([5., 6., 7., 8.], device='CPU')
    z.assign(z*x)
    loss = z.square().sum()
    grad, = loss.gradient(x)
    if joint:
        loss.realize(grad)
    assert loss.item() == 1634
    np.testing.assert_array_equal(grad.numpy(), [10, 48, 126, 256])
    if source == 'disk':
        np.testing.assert_array_equal(np.fromfile(path, dtype=np.float32), a)


@pytest.mark.parametrize('shape,step', [((4,), 2), ((5,), 2), ((5, 4), 3)])
@pytest.mark.parametrize('read', ['loss', 'gradient', 'joint'])
def test_strided_write_gradient(shape, step, read):
    values = np.arange(1, np.prod(shape)+1, dtype=np.float32).reshape(shape)
    view = (slice(None, None, step),) * len(shape)
    scale = np.arange(1, values[view].size+1, dtype=np.float32).reshape(values[view].shape)
    z, x = Tensor(values.tolist()).realize(), Tensor(scale.tolist()).realize()
    z[view] *= x
    assert any(u.op.name == 'PAD' for u in z.uop.toposort()) == any(n % step for n in shape)
    loss = z.square().sum()
    grad, = loss.gradient(x)
    if read == 'gradient':
        grad.realize()
    if read == 'joint':
        loss.realize(grad)
    expected = values.copy()
    expected[view] *= scale
    assert loss.item() == np.square(expected).sum()
    np.testing.assert_array_equal(grad.numpy(), 2 * np.square(values[view]) * scale)


@pytest.mark.parametrize('real', [False, True])
@pytest.mark.parametrize('kind', ['assign', 'mixed', 'overlap'])
@pytest.mark.parametrize('read', ['loss', 'gradient', 'joint'])
def test_write_chain_gradient(real, kind, read):
    z, x = Tensor([1., 2., 3., 4.]), Tensor([5., 6., 7., 8.])
    if real:
        z.realize()
    if kind == 'overlap':
        z[:2] += x[:2]
        z[1:3] *= x[1:3]
        expected = [12, 1344, 126, 0]
    else:
        z.assign(z*x)
        if kind == 'mixed':
            z[:2] += 1
        expected = [12, 52, 126, 256] if kind == 'mixed' else [10, 48, 126, 256]
    loss = z.square().sum()
    g, = loss.gradient(x)
    if read == 'gradient':
        g.realize()
    if read == 'joint':
        loss.realize(g)
    assert loss.item() == {'assign': 1634, 'mixed': 1670, 'overlap': 2797}[kind]
    np.testing.assert_array_equal(g.numpy(), expected)


@pytest.mark.parametrize('real', [False, True])
@pytest.mark.parametrize('backward', [False, True])
def test_read_written_loss_after_building_gradient(real, backward):
    z, x = Tensor([1., 2., 3., 4.]), Tensor([5., 6., 7., 8.])
    if real:
        z.realize()
    z[:2] *= x[:2]
    loss = z.square().sum()
    if backward:
        loss.backward()
        grad = x.grad
    else:
        grad, = loss.gradient(x)
    assert loss.item() == 194
    np.testing.assert_array_equal(grad.numpy(), [10., 48., 0., 0.])


@pytest.mark.parametrize('transfer, coupled', [(False, False), (False, True), (True, False)])
def test_nested_pending_write_operand(transfer, coupled):
    a = Tensor([1., 2., 3., 4.], device='INTERP' if transfer else Device.DEFAULT).realize()
    x = Tensor([5., 6., 7., 8.], device='CPU' if transfer else a.device).realize()
    a.assign(a * (x if coupled else 2.0))
    z = a.to('CPU') if transfer else a.contiguous()
    if transfer:
        a.assign(a * 10.)
    z.assign(z * x)
    loss = z.sum() + a.to('CPU').sum() if transfer else z.sum()
    gx, = loss.gradient(x)
    assert loss.item() == (340 if transfer else 500 if coupled else 140)
    np.testing.assert_array_equal(gx.numpy(), [10, 24, 42, 64] if coupled else [2, 4, 6, 8])


def test_min_gradient_reuses_stored_input():
    x = Tensor([[1., 2.], [1., -3.]]).realize()
    g, = x.min(0).sum().gradient(x)
    assert not any(u.op.name == 'CONTIGUOUS' for u in g.uop.toposort())
    np.testing.assert_array_equal(g.numpy(), [[.5, 0], [.5, 1]])


@pytest.mark.parametrize('read', ['value', 'intermediate', 'loss'])
def test_derived_loss_gradient_before_read(read):
    z, x = Tensor([1., 2., 3., 4.]).realize(), Tensor([5., 6., 7., 8.]).realize()
    z[:2] *= x[:2]
    h = z.square()
    loss = h.sum() * 1.0
    gx, = (loss + x.sum()).gradient(x)
    if read == 'value':
        z.numpy()
    elif read == 'intermediate':
        h.numpy()
    else:
        assert loss.item() == 194
    np.testing.assert_array_equal(gx.numpy(), [11., 49., 1., 1.])
    np.testing.assert_array_equal(loss.gradient(z)[0].numpy(), [10., 24., 6., 8.])
    np.testing.assert_array_equal((z.detach()*x).sum().gradient(x)[0].numpy(), [5., 12., 3., 4.])
    z.assign(Tensor([3., 4., 5., 6.])).realize()
    np.testing.assert_array_equal((z*x).sum().gradient(x)[0].numpy(), [3., 4., 5., 6.])


@pytest.mark.parametrize('read', ['realize', 'double', 'contiguous'])
def test_functional_setitem_gradient_before_read(read):
    z, x = Tensor([1., 2., 3., 4.]), Tensor([5., 6., 7., 8.])
    z[2:] = x[2:]
    if read == 'contiguous':
        z = (z * 2).contiguous()
    gx, = (z.square().sum() + x.sum()).gradient(x)
    if read == 'double':
        np.testing.assert_array_equal(z.numpy(), [1., 2., 7., 8.])
    z.realize()
    expected = [1., 1., 57., 65.] if read == 'contiguous' else [1., 1., 15., 17.]
    np.testing.assert_array_equal(gx.numpy(), expected)


def test_implicit_backward_ignores_deviceless_literal_after_write():
    # Keep an unrelated wrapper of the same interned scalar alive.
    literal = Tensor(.5)
    w = Tensor([2., 4.]).realize()
    w.assign(w * .5)
    loss = w.square().sum()
    assert loss.item() == 5
    loss.backward()
    np.testing.assert_array_equal(w.grad.numpy(), [2., 4.])
    assert literal.grad is None


@pytest.mark.parametrize('realize_view', [False, True])
def test_disjoint_slice_gradient(realize_view):
    z, x = Tensor([1., 2., 3., 4.]).realize(), Tensor([5., 6.]).realize()
    a, b = z.split(2)
    b.assign(x)
    (b if realize_view else z).realize()
    left = a.sum()
    left.backward()
    np.testing.assert_array_equal(z.grad.numpy(), [1., 1., 0., 0.])
    np.testing.assert_array_equal((left + x.sum()).gradient(x)[0].numpy(), [1., 1.])


@pytest.mark.parametrize('covered', [True, False])
def test_overwritten_slice_gradient(covered):
    z, x = Tensor([1., 2., 3., 4.]).realize(), Tensor([5., 6., 7., 8.]).realize()
    z[1:3] = x[1:3].square()
    if covered:
        z[1:3] = x[1:3] * 2
    else:
        z[1:2] = x[1:2] * 2
    loss = z.sum()
    grad, = loss.gradient(x)
    loss.item()
    np.testing.assert_array_equal(grad.numpy(), [0., 2., 2. if covered else 14., 0.])


@pytest.mark.parametrize('detach, read_first', [(False, False), (False, True), (True, True)])
def test_batch_buffer_and_live_input(detach, read_first):
    b, batch, w = (Tensor(data).realize() for data in ([0., 0.], [3., 2.], [2., 4.]))
    b.assign(batch.detach() if detach else batch)
    loss = (b * w).sum()
    if read_first:
        assert loss.item() == 14
    loss.backward()
    np.testing.assert_array_equal(w.grad.numpy(), [3., 2.])
    if detach:
        assert batch.grad is None
    elif not read_first:
        np.testing.assert_array_equal(batch.grad.numpy(), [2., 4.])


@pytest.mark.parametrize('read_grad', [False, True])
def test_read_loss_after_parameter_and_batch_updates(read_grad):
    w, b = Tensor([2., 4.]).realize(), Tensor([0., 0.]).realize()
    b.assign(Tensor([3., 2.]))
    scaled = w*.5
    w.assign(scaled)
    for expected in ([18., 16.], [9., 112./9.]):
        loss = (b*w).square().sum()
        loss.item()
        loss.backward()
        np.testing.assert_allclose(w.grad.numpy(), expected)
        if read_grad:
            w.grad.realize()
        w.assign(w - w.grad/36.)
        w.grad = None


def test_jit_live_snapshot_owns_wrappers():
    import gc
    import weakref
    from polygrad.jit import _live_tensor_array

    x = Tensor([1.]).realize()
    ref = weakref.ref(x)
    handles, _ = _live_tensor_array(x._ctx)
    assert x._tensor in handles
    del x
    gc.collect()
    assert ref() is not None
    del handles
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize('prepare', [False, True])
def test_jit_contiguous_subrange(prepare):
    @Jit
    def f(x):
        return x.contiguous(), (x*2).realize()

    results = []
    for i in range(1, 5):
        a = np.arange(6, dtype=np.float32) + i - 1
        x = Tensor(a).realize()[1:5]
        y, doubled = f(x.contiguous().realize() if prepare else x)
        np.testing.assert_array_equal(doubled.numpy(), a[1:5]*2)
        results.append(y)
    for i, y in enumerate(results, 1):
        np.testing.assert_array_equal(y.numpy(), np.arange(i, i+4))
    # Equal shapes do not make a different subrange interchangeable.
    shifted = Tensor(a).realize()[2:6]
    with pytest.raises(JitError, match='mismatch'):
        f(shifted.contiguous().realize() if prepare else shifted)


@pytest.mark.parametrize('square', [False, True])
@pytest.mark.parametrize('read', ['loss', 'gradient', 'joint'])
def test_realized_inplace_gradient(square, read):
    z = Tensor([1., 2., 3., 4.]).realize()
    x = Tensor([10., 20.])
    z[:2] *= x
    loss = (z.square() if square else z).sum()
    loss.backward()
    if read == 'joint':
        loss.realize(x.grad)
    elif read == 'gradient':
        x.grad.realize()
    assert loss.item() == (1725 if square else 57)
    assert x.grad.numpy().tolist() == ([20, 160] if square else [1, 2])


@pytest.mark.parametrize('target,seed', [('float16', 'bfloat16'), ('float32', 'int32'), ('float32', 'float32')])
@pytest.mark.parametrize('backward', [False, True])
def test_gradient_seed_readback(target, seed, backward):
    x = Tensor([1., 2.], dtype=target)
    g = Tensor([1, 2], dtype=seed)
    y = x + 1.
    if backward:
        y.backward(g)
        result = x.grad
    else:
        result, = y.gradient(x, gradient=g)
    assert result.dtype == g.dtype
    assert result[0].item() == result.numpy()[0] == 1
    assert result.numpy().tolist() == [1, 2]


def test_accumulate_into_realized_gradient_view():
    x = Tensor([1., 2.]).realize()
    y = x.square()
    y.backward(Tensor([3., 5.]).realize())
    grad = x.grad.realize()
    view = grad[:1]
    y.backward(Tensor([6., 10.]).realize())
    assert x.grad is grad
    np.testing.assert_array_equal(grad.numpy(), [18, 60])
    np.testing.assert_array_equal(view.numpy(), [18])


def test_recursive_context():
    state = Context(TRAINING=1, POLY_TUNE='static')
    with Context(TRAINING=0, POLY_TUNE=0):
        @state
        def enter(n):
            if n:
                return enter(n-1)
            raise ValueError('inner')

        with pytest.raises(ValueError, match='inner'):
            enter(2)
        assert (TRAINING.value, POLY_TUNE.value) == (0, 0)
        with state:
            with state:
                assert TRAINING.value
        assert (TRAINING.value, POLY_TUNE.value) == (0, 0)


def test_disable_jit_temporarily():
    seen = []

    @Jit
    def f(x):
        seen.append(1)
        return x + 1

    for i in range(3):
        assert f(Tensor([i])).item() == i+1
    with Context(JIT=0):
        for i in range(3, 7):
            assert f(Tensor([i])).item() == i+1
    assert len(seen) == 6
    assert f(Tensor([8])).item() == 9
    assert len(seen) == 6


@pytest.mark.parametrize('explicit,scale', [(True, 1), (False, 1), (False, 2)])
def test_jit_rebinds_downstream(explicit, scale):
    n = Variable('n_replay', 1, 8)

    @Jit
    def f(x, *args):
        y = (x.shrink(((0, args[0]),)) if explicit else x) + 1
        return y.realize(), y.sum().realize()

    for k in (3, 4, 6, 2):
        x = Tensor(np.arange(8*scale, dtype=np.float32)).realize()
        dim = n.bind(k) if scale == 1 else n.bind(k)*scale
        y, total = f(x, dim) if explicit else f(x.shrink(((0, dim),)))
        length = k*scale
        assert y.sum().item() == total.item() == length*(length+1)//2


@dataclass(frozen=True)
class State:
    x: Tensor


def test_jit_binds_paths_and_input_aliases():
    @Jit
    def f(state):
        x, y = state['a'].x, state['b'][0]['y']
        return {'x': x, 'out': (x-y).realize()}

    for v in (10, 20, 30, 40):
        x, y = Tensor([v]).realize(), Tensor([1]).realize()
        state = {'a': State(x), 'b': [{'y': y}]}
        result = f(state if v < 30 else dict(reversed(list(state.items()))))
        assert result['x'] is x
        assert result['out'].item() == v-1
    with pytest.raises(JitError, match='mismatch'):
        f({'a': State(x), 'b': [{'z': y}]})


def test_jit_reordered_dict_and_alias():
    @Jit
    def f(a):
        return a['x'], (a['x'] - a['y']).realize()

    for v in (10, 20, 30, 40):
        a = dict(x=Tensor([v]), y=Tensor([1]))
        x, y = f(a if v < 30 else dict(reversed(list(a.items()))))
        assert y.item() == v-1
        assert x is a['x']


def test_unordered_comparisons():
    a = Tensor([float('nan'), 1., 0.]).realize()
    b = Tensor([1., float('nan'), 0.]).realize()
    for out in (a <= b, a >= b, b <= a, b >= a):
        assert out.numpy().tolist() == [False, False, True]


class Opt(NamedTuple):
    op: int
    axis: int
    arg: int


@pytest.mark.parametrize('op', ['ADD', 'MUL', 'MAX'])
@pytest.mark.parametrize('size', [31, 32])
def test_pad_unroll_each_lane(op, size):
    a = -np.ones(size, np.float32)
    if op == 'MAX':
        a[-1] = 3

    def kernel(d, x):
        r = UOp.range(x.ctx, size, 0, AxisType.REDUCE)
        info = KernelInfo('masked_reduction', opts_to_apply=(Opt(9, 0, 32), Opt(3, 0, 4)))
        return d[0].store(x[r].reduce(r, op=op)).sink(arg=info)

    z = Tensor.empty(1).custom_kernel(Tensor(a).realize(), fxn=kernel)[0]
    assert z.item() == {'ADD': -size, 'MUL': (-1)**size, 'MAX': 3}[op]


@pytest.mark.parametrize('device', ['CPU', 'CUDA'])
@pytest.mark.parametrize('budget,size', [('static', 4099), (3, 4096)])
def test_integer_division_tuning(device, budget, size):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Context(POLY_TUNE=budget, BEAM=0):
        x = Tensor(np.full(size, 8, np.int32), device=device).realize()
        b = np.full(size, 2, np.int32)
        y = Tensor(b, device=device).realize()
        np.testing.assert_array_equal((x//y).cast('float32').numpy(), np.full(size, 4))
        b[-1] = 0
        result = (x//Tensor(b, device=device).realize()).cast('float32').numpy()
        expected = np.full(size, 4)
        expected[-1] = 0
        np.testing.assert_array_equal(result, expected)


def test_jit_rebinds_input_views():
    @Jit
    def f(x):
        view = x[:2]
        return view, view, x+1

    results = []
    for n in (10, 20, 30, 40):
        v, same, computed = f(Tensor([n, n+1, n+2]))
        assert v is same
        assert computed.numpy().tolist() == [n+1, n+2, n+3]
        results.append(v)
    assert [v.numpy().tolist() for v in results] == [[n, n+1] for n in (10, 20, 30, 40)]


def test_jit_aliases_outlive_released_results():
    from polygrad import _ffi

    @Jit
    def step(x):
        # Extension methods may return a retained argument as a separate owner.
        owner = x._make_result_from_core(_ffi._lib.poly_tensor_retain(x._tensor), None)
        return owner, x[:1], (x+1).realize()

    for n in (10, 20, 30, 40):
        x = Tensor([n, n+1]).realize()
        owner, view, computed = step(x)
        assert owner is not x and owner._tensor == x._tensor
        assert view.item() == n and computed.numpy().tolist() == [n+1, n+2]
        view.dispose()
        owner.dispose()
        assert x.numpy().tolist() == [n, n+1]
    step.reset()
    step(x)
    captured, _, computed = step(x)
    replayed, _, current = step(x)
    assert current is computed
    replayed.dispose()
    assert captured.numpy().tolist() == [40, 41]
    captured.dispose()
    again, _, _ = step(x)
    assert again is not x and again.numpy().tolist() == [40, 41]
    again.dispose()
    step.reset()


@pytest.mark.parametrize('physical_only', ['loss', 'seed', 'context', 'target', None])
def test_gradient_requires_all_inputs_for_portability(physical_only):
    from polygrad import Runtime

    with Runtime(device='INTERP', logical='always') as rt:
        x = rt.Tensor([1., 2.], logical=physical_only != 'target')
        w = rt.Tensor([4., 5.], logical=physical_only != 'loss')
        seed = rt.Tensor([2., 3.], logical=physical_only != 'seed')
        loss = x * w
        with rt.logical(physical_only != 'context'):
            g, = loss.gradient(x, gradient=seed)
        assert (g.uop_logical is not None) == (physical_only is None)
        assert g.numpy().tolist() == [8, 15]


def test_capture_rejects_gradient_with_prewrite_diagnostic():
    from polygrad import Runtime

    with Runtime(device='INTERP') as rt:
        @rt.jit
        def step(z, x):
            z[:2] *= x
            return z.sum().gradient(x)[0].realize()

        def run():
            return step(rt.Tensor([1., 2., 3., 4.]).realize(), rt.Tensor([10., 20.]).realize())

        assert run().numpy().tolist() == [1, 2]
        with pytest.raises(RuntimeError, match='pre-write storage') as caught:
            run()
        assert (caught.value.code, caught.value.phase) == ('GRADIENT_MUTATION', 'gradient')
        step.reset()


@pytest.mark.parametrize('logical', ['always', 'never'])
def test_gradient_callback_collection_and_exception(logical):
    import gc
    from polygrad import Runtime

    def identity(out, src):
        i = UOp.range(out.ctx, out.numel(), 0)
        return out[i].store(src[i]).end(i).sink(arg=KernelInfo(name='collected_grad'))

    def attempt(rt):
        t = rt.Tensor
        w, y = t([10., 20.]), t([3., 4.])
        a, b = t([1., 2., 3., 4.]).realize(), t([5., 6., 7., 8.]).realize()
        calls = []

        def backward(g, call):
            calls.append(1)
            rt.collect()
            if len(calls) == 1:
                raise ValueError('callback failure')
            return None, g

        x = t.empty((2,), dtype='float32').custom_kernel(w, fxn=identity, grad_fxn=backward)[0]
        a[:2] *= x
        b[:2] *= y
        loss = a.square().sum() + b.square().sum()
        with pytest.raises(ValueError, match='callback failure'):
            loss.gradient(w, y)
        rt.collect()
        dy, dw = loss.gradient(y, w)
        rt.collect()
        assert len(calls) == 2
        assert loss.item() == 2639
        assert dy.numpy().tolist() == [150, 288]
        assert dw.numpy().tolist() == [20, 160]

    with Runtime(device='INTERP', logical=logical) as rt:
        counts = ('tensor_records', 'buffer_entries', 'buffer_owned_bytes')
        before = rt.stats()
        for _ in range(3):
            attempt(rt)
            # Retire exception tracebacks before measuring C roots and snapshot storage.
            gc.collect()
            rt.clear_caches()
            rt.collect()
            after = rt.stats()
            assert {k: after[k] for k in counts} == {k: before[k] for k in counts}


@pytest.mark.parametrize('bypass', [False, True])
def test_realized_custom_gradient_uses_only_live_callbacks(bypass):
    from polygrad import Runtime

    def identity(out, src):
        i = UOp.range(out.ctx, out.numel(), 0)
        return out[i].store(src[i]).end(i).sink(arg=KernelInfo(name='retired_grad'))

    calls = []

    def backward(g, call):
        calls.append(1)
        return None, g

    with Runtime(device='INTERP', logical='always') as rt:
        x, y = rt.Tensor([2., 3.]), rt.Tensor([4., 5.])
        a, b = [rt.Tensor.empty((2,)).custom_kernel(t, fxn=identity, grad_fxn=backward)[0] for t in (x, y)]
        loss = (a + b + (x if bypass else 0)).sum()
        a.realize()
        dx, dy = loss.gradient(x, y)
        assert calls == [1]
        assert dy.uop_logical is None
        assert dx.numpy().tolist() == [int(bypass)] * 2
        assert dy.numpy().tolist() == [1, 1]


def test_overlapping_writes_use_the_correct_version():
    z = Tensor([1., 2., 3.]).realize()
    x = Tensor([10., 20., 30.])
    z[:2] *= x[:2]
    z[1:] *= x[1:]
    loss = z.square().sum()
    loss.backward()
    assert loss.item() == 648200
    assert x.grad.numpy().tolist() == [20., 128000., 540.]


@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('overlap', [False, True])
@pytest.mark.parametrize('realized', [False, True])
@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
def test_indexed_writeback_does_not_repeat_store(whole, overlap, realized, logical):
    from polygrad import Runtime
    with Runtime(device='INTERP', logical=logical) as rt:
        z = rt.Tensor(np.arange(1, 5, dtype=np.float32) / 2) * 2
        if realized:
            z.realize()
        sl = slice(None) if whole else slice(None, 2)
        x = rt.Tensor([2., 3., 4., 5.][sl])
        z[sl] *= x
        assert z.uop_physical.op.name == 'AFTER'
        if overlap:
            z[1:3] *= rt.Tensor([2., 3.])
        loss = z.square().sum()
        loss.backward()
        if overlap:
            loss.realize(x.grad)
        expected = np.array([2, 6, 12, 20] if whole else [2, 6, 3, 4])
        scale = np.array([1, 2, 3, 1]) if overlap else np.ones(4)
        expected = expected * scale
        np.testing.assert_array_equal(z.numpy(), expected)
        assert loss.item() == np.square(expected).sum()
        np.testing.assert_array_equal(x.grad.numpy(), (2*expected*scale*np.arange(1, 5))[sl])
        np.testing.assert_array_equal(z.numpy(), expected)


def test_indexed_writeback_preserves_distinct_view():
    z = Tensor([1., 2., 3., 4.]).realize()
    z[:2] *= Tensor([2., 3.])
    z[2:] = z[:2]
    np.testing.assert_array_equal(z.numpy(), [2, 6, 2, 6])


@pytest.mark.parametrize('device', ['CPU', 'CUDA'])
@pytest.mark.parametrize('remainder', [False, True])
def test_explicit_pad_integer_division(device, remainder):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    n = 4099

    def kernel(out, x, y):
        i = UOp.range(out.ctx, n, 0)
        value = x[i] % y[i] if remainder else x[i] // y[i]
        info = KernelInfo('checked_tail', opts_to_apply=(Opt(9, 0, 128),))
        return out[i].store(value.cast('float32')).end(i).sink(arg=info)

    x = Tensor(np.full(n, -7, np.int32), device=device).realize()
    b = np.full(n, 2, np.int32)

    def evaluate():
        y = Tensor(b, device=device).realize()
        return Tensor.empty(n, device=device).custom_kernel(x, y, fxn=kernel)[0].numpy()

    np.testing.assert_array_equal(evaluate(), np.full(n, 1 if remainder else -4))
    b[-1] = 0
    expected = np.full(n, 1 if remainder else -4)
    expected[-1] = -7 if remainder else 0
    np.testing.assert_array_equal(evaluate(), expected)


@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
@pytest.mark.parametrize('form', ['flat', 'reshape', 'slice', 'bitcast'])
def test_equal_computations_own_their_results(logical, form):
    with create(device=Device.DEFAULT, logical=logical) as rt:
        x = rt.Tensor([1., 2., 3., 4.]).realize()

        def value(t):
            if form == 'reshape':
                return t.reshape(2, 2)
            if form == 'slice':
                return t[1:]
            if form == 'bitcast':
                return t.bitcast('int32')
            return t

        a, b = value(x * 2), value(x * 2)
        assert a.uop == b.uop
        a.realize(a, b)
        expected = np.arange(2, 10, 2, dtype=np.float32)
        if form == 'reshape':
            expected = expected.reshape(2, 2)
        elif form == 'slice':
            expected = expected[1:]
        elif form == 'bitcast':
            expected = expected.view(np.int32)
        np.testing.assert_array_equal(b.numpy(), expected)
        alias = a.detach()
        a.assign(a + 10).realize()
        np.testing.assert_array_equal(alias.numpy(), expected + 10)
        np.testing.assert_array_equal(b.numpy(), expected)
        np.testing.assert_array_equal(x.numpy(), [1, 2, 3, 4])


@pytest.mark.parametrize('when', ['before', 'together', 'consumer', 'reverse'])
@pytest.mark.parametrize('release', [False, True])
def test_pending_view_writes_follow_only_their_source(when, release):
    x = Tensor([1., 2., 3., 4.]).realize()
    a, b = x * 2, x * 2
    left, right = a.reshape(2, 2), b.reshape(2, 2)
    tail, other = a[1:], b[1:]
    if release:
        del a, b
    if when == 'consumer':
        (left.sum() + right.sum()).realize()
    elif when == 'reverse':
        other.realize(tail, right, left)
    elif when == 'together':
        left.realize(right, tail, other)
    tail.assign(tail + 10).realize()
    np.testing.assert_array_equal(left.numpy(), [[2, 14], [16, 18]])
    np.testing.assert_array_equal(right.numpy(), [[2, 4], [6, 8]])
    right.assign(right + 1).realize()
    np.testing.assert_array_equal(other.numpy(), [5, 7, 9])
    np.testing.assert_array_equal(tail.numpy(), [14, 16, 18])


@pytest.mark.parametrize("reverse", [False, True])
def test_pending_indexed_write_rejects_raw_alias(reverse):
    value = Tensor([1., 2.]).realize() * 2
    alias = Tensor(value.uop)
    with pytest.raises(RuntimeError, match="other uses"):
        (alias if reverse else value)[0] = 9.
    np.testing.assert_array_equal(value.numpy(), [2., 4.])
    np.testing.assert_array_equal(alias.numpy(), [2., 4.])


def test_pending_indexed_write_keeps_independent_result():
    x = Tensor([1., 2., 3., 4.]).realize()
    a, b = x * 2, (x * 2).reshape(2, 2)
    a[1:3] = 7.
    a.realize(b)
    np.testing.assert_array_equal(a.numpy(), [2, 7, 7, 8])
    np.testing.assert_array_equal(b.numpy(), [[2, 4], [6, 8]])


@pytest.mark.parametrize('joint', [True, False])
def test_dense_stage_follows_its_materialized_input(joint):
    x = Tensor([1., 2., 3., 4.]).realize()
    a, b = x * 2, x * 2
    stage = b.contiguous()
    if joint:
        b.realize(stage, a)
    else:
        b.realize()
    a.assign(a + 10).realize()
    np.testing.assert_array_equal(stage.numpy(), [2, 4, 6, 8])
    b.assign(b + 1).realize()
    np.testing.assert_array_equal(stage.numpy(), [3, 5, 7, 9])


def test_gradient_view_can_outlive_its_slot():
    x = Tensor([1., 2.]).realize()
    y, other = x * 2, x * 2
    y.grad = y.detach()
    held = y.grad
    y.grad = None
    y.realize(other)
    y.assign(y + 1).realize()
    np.testing.assert_array_equal(held.numpy(), [3, 5])
    np.testing.assert_array_equal(other.numpy(), [2, 4])


def test_independent_computation_keeps_expanded_storage_small():
    x = Tensor([1., 2., 3., 4.]).realize()
    a, b = x * 2, (x * 2).reshape(1, 4).expand(100, 4)
    a.realize(b)
    assert b.uop.base.shape == (4,)
    with pytest.raises(RuntimeError, match='expanded'):
        b.assign(b + 1)
    a.assign(a + 10).realize()
    np.testing.assert_array_equal(b[1].numpy(), [2, 4, 6, 8])


@pytest.mark.parametrize('order', ['together', 'flat', 'slice'])
def test_equal_producer_keeps_independent_views(order):
    x = Tensor([1., 2., 3., 4.]).realize()
    a, b = x * 2, (x * 2)[1:]
    if order != 'together':
        (a if order == 'flat' else b).realize()
    a.realize(b)
    view = a[1:]
    a.assign(a + 10).realize()
    np.testing.assert_array_equal(view.numpy(), [14, 16, 18])
    np.testing.assert_array_equal(b.numpy(), [4, 6, 8])


@pytest.mark.parametrize('jit', [False, True])
@Context(TRAINING=1)
def test_clip_gradients_with_shared_producer(jit):
    a, b = Tensor([0.] * 4).realize(), Tensor([[1., 1.], [1., 1.]]).realize()
    opt = nn.optim.SGD([a, b], lr=.125)

    def step(x):
        opt.zero_grad()
        ((a + b.reshape(4)) * x.square()).sum().backward()
        a.grad.realize(b.grad)
        a.grad.assign(a.grad * .5).realize()
        opt.step()
        return a.realize(b)

    update = Jit(step) if jit else step
    total = np.zeros(4, np.float32)
    for i in range(5):
        x = np.roll(np.arange(2, 6, dtype=np.float32), i)
        update(Tensor(x).realize())
        total += x*x
        np.testing.assert_array_equal(a.numpy(), -.0625 * total)
        np.testing.assert_array_equal(b.numpy().reshape(-1), 1 - .125 * total)


@pytest.mark.parametrize('method', ['consumer', 'clone'])
def test_equal_contiguous_results_realized_indirectly(method):
    x = Tensor([[1., 2.], [3., 4.]]).realize()
    a, b = x.T.contiguous(), x.T.contiguous()
    (a * 3 if method == 'consumer' else a.clone()).realize()
    np.testing.assert_array_equal(b.numpy(), [[1, 3], [2, 4]])
    a.assign(a + 10).realize()
    np.testing.assert_array_equal(a.numpy(), [[11, 13], [12, 14]])
    np.testing.assert_array_equal(b.numpy(), [[1, 3], [2, 4]])


@pytest.mark.parametrize('consume', ['arithmetic', 'clone', 'joint'])
def test_indirectly_staged_results_keep_independent_views(consume):
    x = Tensor([2., 3., 4., 5.]).realize()
    a, b = (x * 2).contiguous(), (x * 2).contiguous().reshape(2, 2)
    result = a * 3 if consume == 'arithmetic' else a.clone() if consume == 'clone' else a.sum() + b.sum()
    result.realize()
    a.realize(b)
    a.assign(a + 10).realize()
    np.testing.assert_array_equal(a.numpy(), [14, 16, 18, 20])
    np.testing.assert_array_equal(b.numpy(), [[4, 6], [8, 10]])


@pytest.mark.parametrize('read', [False, True])
def test_gradient_ownership_across_realization(read):
    a, b, x = [Tensor(t).realize() for t in ([1., 2.], [3., 4.], [2., 3.])]
    ((a + b) * x.square()).sum().backward()
    if read:
        Tensor.realize(a.grad, b.grad)
    (a * x.square()).sum().backward()
    Tensor.realize(a.grad, b.grad)
    np.testing.assert_array_equal(a.grad.numpy(), [8, 18])
    a.grad.assign(a.grad * .25).realize()
    np.testing.assert_array_equal(a.grad.numpy(), [2, 4.5])
    np.testing.assert_array_equal(b.grad.numpy(), [4, 9])


@pytest.mark.parametrize('read_before', [False, True])
def test_indexed_write_after_pending_assignment(read_before):
    x = Tensor([7., 5., 2., 6.]).realize()
    before = x[2:]
    x.assign(x * 3)
    after = x[1:]
    x[2:] = 31.
    if read_before:
        # The earlier view has no dependency on the pending write.
        np.testing.assert_array_equal(before.numpy(), [2, 6])
    x.realize()
    np.testing.assert_array_equal(before.numpy(), [31, 31])
    np.testing.assert_array_equal(after.numpy(), [15, 31, 31])
    np.testing.assert_array_equal(x.numpy(), [21, 15, 31, 31])


@pytest.mark.parametrize('kind', ['detach', 'compare', 'reduce', 'slice', 'expand'])
def test_gradient_view_follows_pending_edit(kind):
    x = Tensor([[1., 2.], [3., 4.]]).realize()
    seed = Tensor([5., 7.]).realize()
    if kind in ('detach', 'compare'):
        y = x.detach() if kind == 'detach' else (x > 1).where(seed, seed * 2)
        for _ in range(2):
            (y * seed).sum().backward()
        row = [0, 0]
    else:
        y = x.sum(0) if kind == 'reduce' else x[0] if kind == 'slice' else x + 1
        y.backward(seed.expand(2, 2) if kind == 'expand' else seed)
        row = [5, 7]
    grad = x.grad
    column = grad[:, 1:]
    grad[1:] = seed + 10
    np.testing.assert_array_equal(grad.numpy(), [row, [15, 17]])
    np.testing.assert_array_equal(column.numpy(), [[row[1]], [17]])
    np.testing.assert_array_equal(seed.numpy(), [5, 7])


@pytest.mark.parametrize('stored', [False, True])
def test_deepcopy_snapshots_weights_and_preserves_ties(stored):
    w = Tensor([1., 2.])
    w.grad = Tensor([3., 4.])
    if stored:
        Tensor.realize(w, w.grad)
    twin, tied, grad = copy.deepcopy([w, w, w.grad])
    assert twin is tied and twin.grad is grad
    w.assign(w + 10).realize()
    grad.assign(grad * 2).realize()
    np.testing.assert_array_equal(twin.numpy(), [1., 2.])
    np.testing.assert_array_equal(w.grad.numpy(), [3., 4.])
    np.testing.assert_array_equal(tied.grad.numpy(), [6., 8.])
    assert w.uop.raw != twin.uop.raw


def test_jit_copied_method_and_slotted_receivers():
    class Layer:
        __slots__ = ('w', '__weakref__')
        __hash__ = None

        def __init__(self):
            self.w = Tensor([2.]).realize()

        @Jit
        def call(self, x):
            calls.append(1)
            return self.w * x

    a, calls = Layer(), []
    for i in (1., 2., 3.):
        assert a.call(Tensor([i])).item() == 2*i
    b = copy.deepcopy(a)
    b.w.assign(b.w + 1).realize()
    for i in (4., 5., 6.):
        assert b.call(Tensor([i])).item() == 3*i
        assert a.call(Tensor([i])).item() == 2*i
    assert len(calls) == 4
    assert Layer.call.cnt == 9
    ref = weakref.ref(b)
    del b
    assert ref() is None
    assert Layer.call.cnt == 9
    Layer.call.reset()
    assert Layer.call.cnt == 0


@pytest.mark.parametrize('copier', [copy.copy, copy.deepcopy])
def test_jit_copy_starts_uncaptured(copier):
    f = Jit(lambda x: x + 1)
    for i in range(3):
        assert f(Tensor([i])).item() == i + 1
    other = copier(f)
    if other._jit == f._jit:
        other._jit = None  # avoid freeing the same native capture twice on failure
        pytest.fail('copied JIT reused its native capture')
    assert not other.captured
    f.reset()
    assert other(Tensor([8])).item() == 9


@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
@pytest.mark.parametrize('length', [1, 3, 8])
def test_equal_results_keep_bound_extent(length, logical):
    with create(device=Device.DEFAULT, logical=logical) as rt:
        n = rt.Variable('length', 1, 8).bind(length)
        x = rt.Tensor(np.arange(8, dtype=np.float32)).realize().shrink(((0, n),))
        a, b = x * 2, x * 2
        a.realize(b)
        for t in (a, b):
            assert (t + 1).sum().item() == length**2
            assert t.shape == x.shape
        assert a.uop_physical.base != b.uop_physical.base
        a.assign(a + 10).realize()
        assert a.sum().item() == length*(length + 9)
        assert b.sum().item() == length*(length - 1)


@pytest.mark.parametrize('init', ['empty', 'zeros', 'contiguous_zeros'])
@pytest.mark.parametrize('via', ['direct', 'detach', 'reshape', 'slice', 'transpose'])
def test_first_indexed_write_keeps_buffer(init, via):
    x = Tensor.empty(2, 3, 2) if init == 'empty' else Tensor.zeros(2, 3, 2)
    x = (x.contiguous() if init == 'contiguous_zeros' else x).realize()
    rows = Tensor([[1., 2.], [3., 4.]]).realize()
    if via == 'direct':
        x[:, 1, :] = rows
    elif via == 'detach':
        x.detach()[:, 1, :] = rows
    elif via == 'reshape':
        x.reshape(2, 6)[:, 2:4] = rows
    elif via == 'slice':
        x[:, :2, :][:, 1, :] = rows
    else:
        x.transpose(0, 1)[1] = rows
    if via != 'direct':
        assert x.uop_physical.op_name == 'AFTER'
    np.testing.assert_array_equal(x.numpy()[:, 1, :], rows.numpy())


@pytest.mark.parametrize('width', [1, 2, 4])
def test_expanded_write_requires_distinct_destinations(width):
    data = np.arange(6, dtype='f').reshape(2, 1, 3)
    x = Tensor(data.copy()).realize()
    expanded = x.expand(2, 4, 3)
    view = expanded.permute(1, 2, 0).flip(0)[:width]
    rhs = Tensor(np.arange(width*6, dtype='f').reshape(width, 3, 2))
    if width == 1:
        view.assign(rhs).realize()
        np.testing.assert_array_equal(x.numpy(), rhs.numpy().transpose(2, 0, 1))
    else:
        root = x.uop_physical
        with pytest.raises(RuntimeError, match='expanded'):
            view.assign(rhs)
        assert x.uop_physical == root
        np.testing.assert_array_equal(x.numpy(), data)
    dest = Tensor.zeros(2, 4, 3)
    dest.assign(expanded).realize()
    np.testing.assert_array_equal(dest.numpy(), np.broadcast_to(x.numpy(), (2, 4, 3)))


@pytest.mark.parametrize('train', [0, 1])
def test_jit_rejects_mode_change_before_batchnorm_updates(train):
    layer = nn.BatchNorm(1)
    state = (layer.running_mean, layer.running_var, layer.num_batches_tracked)
    f = Jit(lambda x: layer(x).realize(*state))
    x = Tensor([[1.], [3.]]).realize()
    with Context(TRAINING=train):
        f(x)
        f(x)
        before = [t.numpy().copy() for t in state]
    with Context(TRAINING=1-train):
        with pytest.raises(JitError, match='training mode'):
            f(x)
        for t, saved in zip(state, before):
            np.testing.assert_array_equal(t.numpy(), saved)
    with Context(TRAINING=train):
        f(x)
    assert layer.num_batches_tracked.item() == 3*train


@pytest.mark.parametrize('jit', [0, 1])
def test_jit_mixed_dictionary_keys(jit):
    f = Jit(lambda d: d[0] - d['0'])
    with Context(JIT=jit):
        for i in range(1, 6):
            data = {0: Tensor([i]), '0': Tensor([2*i])}
            assert f(data if i % 2 else dict(reversed(data.items()))).item() == -i


@pytest.mark.parametrize('a,b', [(2, 3), (2., 2), (-0., 0.), (np.int64(2), np.int64(5))])
def test_jit_scalar_arguments_are_static(a, b):
    count = Tensor([0.]).realize()

    @Jit
    def run(x, scale):
        count.assign(count + 1).realize()
        return x * float(scale)

    x = Tensor([1.]).realize()
    run(x, a)
    run(x, a)
    with pytest.raises(JitError, match='args mismatch'):
        run(x, b)
    assert count.item() == 2
    with Context(JIT=0):
        assert run(x, b).item() == b


@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
@pytest.mark.parametrize('prepare', ['computed', 'plain', 'slice', 'contiguous'])
@pytest.mark.parametrize('dtype', ['int32', 'int16', 'uint8', 'uint32'])
@pytest.mark.parametrize('output', ['direct', 'slice', 'contiguous'])
def test_jit_returns_current_bitcast(logical, prepare, dtype, output):
    with create(device='cpu', logical=logical) as rt:
        @rt.jit
        def f(t):
            v = t.bitcast(getattr(dtypes, dtype))
            return (v[:1] if output == 'slice' else v.contiguous() if output == 'contiguous' else v), t+1

        for i in range(4):
            a = np.arange(12, dtype='f').reshape(3, 4) + i*100
            x = rt.Tensor(a.copy())
            if prepare == 'computed':
                x, a = (x + 1).realize(), a + 1
            if prepare in ('slice', 'contiguous'):
                x, a = x.realize()[1:], a[1:]
                if prepare == 'contiguous':
                    x = x.contiguous()
            v, y = f(x)
            if i == 1:
                state = v.logical_state
            if i > 1:
                assert v.logical_state == state
            np.testing.assert_array_equal(y.numpy(), a + 1)
            np.testing.assert_array_equal(v.numpy(), (a[:1] if output == 'slice' else a).view(dtype))
            v.dispose()


def test_jit_bitcast_input():
    f = Jit(lambda t: t + 1)
    for i in range(4):
        t = Tensor(np.arange(i, i + 2, dtype=np.int32)).realize()
        np.testing.assert_array_equal(f(t.bitcast(dtypes.uint32)).numpy(), [i+1, i+2])


def test_jit_constant_length_changing_offset():
    offset = Variable('offset', 0, 8)
    f = Jit(lambda t: (t[:1], t + 1))
    for i, start in enumerate((0, 2, 4, 8)):
        data = np.arange(24, dtype=np.float32).reshape(12, 2) + 100*i
        pos = offset.bind(start)
        x = Tensor(data.copy()).realize().shrink(((pos, pos+4), (0, 2)))
        row, out = f(x)
        np.testing.assert_array_equal(out.numpy(), data[start:start+4] + 1)
        np.testing.assert_array_equal(row.numpy(), data[start:start+1])


def test_jit_two_offsets_on_one_buffer():
    r, c = Variable('row', 0, 4), Variable('col', 0, 3)
    data = np.arange(48, dtype=np.float32).reshape(8,6)
    x = Tensor(data.copy()).realize()
    f = Jit(lambda t: (t[:1], t + 1))
    for i, j in ((0,1), (2,1), (2,3), (4,0)):
        a, b = r.bind(i), c.bind(j)
        row, out = f(x.shrink(((a, a+4), (b, b+3))))
        expected = data[i:i+4,j:j+3]
        np.testing.assert_array_equal(out.numpy(), expected + 1)
        np.testing.assert_array_equal(row.numpy(), expected[:1])


@pytest.mark.parametrize('denominator', ['max', 'square_sum', 'pointwise', 'row', 'literal', 'cross'])
def test_half_division_before_and_after_capture(denominator):
    # The unscaled derivative 1/eps does not fit in half. The seed makes dx=4096.
    eps = np.float16(1e-6)
    def step(x, y):
        if denominator == 'max':
            d = x.max(-1, keepdim=True) + 1e-6
        elif denominator == 'square_sum':
            d = x.square().sum(-1, keepdim=True) + 1e-6
        else:
            d = 1e-6 if denominator == 'literal' else y
        q = x / d
        return (q, *q.mul(float(eps)*4096).sum().gradient(*((x, y) if d is y else (x,))))

    run = Jit(step)
    for i, fn in enumerate([step, run, run, run, run]):
        units = np.roll(np.array([[0, 0, 0, 0], [1, -1, -1, 0]], dtype=np.float16), i, axis=1)
        x = units[1:] if denominator == 'cross' else units
        shape = (2, 1) if denominator in ('row', 'cross') else units.shape
        results = fn(Tensor(x * eps).realize(), Tensor(np.full(shape, eps, np.float16)).realize())
        q, dx, *dy = [t.numpy() for t in results]
        units = np.broadcast_to(x, units.shape)
        expected = np.full_like(x, 8192 if denominator == 'cross' else 4096)
        if denominator == 'max':
            expected[1] = np.where(units[1] == 1, 3072, 2048)
        np.testing.assert_array_equal(q, units / (2 if denominator == 'max' else 1))
        np.testing.assert_array_equal(dx, expected)
        assert len(dy) == int(denominator in ('pointwise', 'row', 'cross'))
        if dy:
            grad = -4096 * units
            np.testing.assert_array_equal(dy[0], grad.sum(-1, keepdims=True) if shape == (2, 1) else grad)


@pytest.mark.parametrize('divisor, value, scale', [
    (65536, 60000, 4096), (-100000., 60000, 4096), (1e10, 60000, 4096),
    (1e-8, 2**-24, 2**-16),
    (2.5272369384765625e-5, 1.6552734375, 2**-16),  # A rounded half reciprocal overflows the product.
])
def test_half_scalar_division_preserves_finite_results(divisor, value, scale):
    def step(x):
        q = x / divisor
        return q, q.mul(scale).sum().gradient(x)[0]
    run = Jit(step)
    for i, fn in enumerate([step, run, run, run]):
        v = np.array([0., value if i % 2 else -value], dtype=np.float16)
        q, dx = fn(Tensor(v).realize())
        assert q.dtype == dx.dtype == dtypes.float16
        np.testing.assert_array_equal(q.numpy(), (v.astype(np.float64) / divisor).astype(np.float16))
        np.testing.assert_array_equal(dx.numpy(), np.full_like(v, scale / divisor))


@pytest.mark.parametrize('a, b, scale, arg, expected', [
    ([1000., -1000.], [0.1], 1, 1, 0),   # Opposite terms of db exceed half before summation.
    ([0.], [1e-6, -1e-6], 1, 0, 0),       # The same applies to da.
    ([65504.], [4.], 8, 1, -32752),       # scale * (a / b) overflows before the final divide.
])
def test_half_division_rounds_after_gradient_reduction(a, b, scale, arg, expected):
    def step(x, y):
        return ((x / y) * scale).sum().gradient((x, y)[arg])[0]
    run = Jit(step)
    for fn in (step, run, run, run):
        x, y = (Tensor(v, dtype=dtypes.float16).realize() for v in (a, b))
        np.testing.assert_array_equal(fn(x, y).numpy(), [expected])


@pytest.mark.parametrize('emulate', [False, True])
def test_half_storage_and_fused_conversion(emulate):
    # All half words, then both neighbors of every rounding boundary, including
    # carry into the smallest normal and overflow to infinity.
    half = np.arange(65536, dtype=np.uint16).view(np.float16)
    positive = half[:0x7c00].astype(np.float32)
    mid = (positive + np.append(positive[1:], np.float32(65536))) / 2
    probes = np.concatenate((np.nextafter(mid, np.float32(-np.inf)), mid,
                             np.nextafter(mid, np.float32(np.inf)),
                             np.array([0., 65505., 65519., np.inf], dtype=np.float32),
                             np.array([0x7f800001], dtype=np.uint32).view(np.float32)))
    def check(actual, expected):
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0]))

    with np.errstate(over='ignore', invalid='ignore'), Context(EMULATED_DTYPES='half' if emulate else ''):
        check(Tensor(half).realize().float().numpy(), half.astype(np.float32))
        inputs = np.concatenate((probes, -probes))
        expected = inputs.astype(np.float16)
        x = Tensor(inputs).realize()
        check(x.half().float().numpy(), expected.astype(np.float32))
        check(x.half().realize().numpy(), expected)


@pytest.mark.parametrize('start', [0, 1, 2])
@pytest.mark.parametrize('reverse', [False, True])
def test_pre_write_operand_in_joint_realization(start, reverse):
    x = Tensor([1., 2., 3., 4.]).realize()
    y = Tensor([0., 0.]).realize()
    old = x[start:start+2] + 10
    x[:2].assign(Tensor([5., 6.]))
    y.assign(y + x[:2])
    z = old + y if reverse else y + old
    Tensor.realize(*((z, y, x) if reverse else (x, y, z)))
    np.testing.assert_array_equal(x.numpy(), [5, 6, 3, 4])
    np.testing.assert_array_equal(y.numpy(), [5, 6])
    np.testing.assert_array_equal(z.numpy(), [16 + start, 18 + start])


@pytest.mark.parametrize('jit', [False, True])
@pytest.mark.parametrize('matmul', [False, True])
def test_joint_updates_use_both_old_values(jit, matmul):
    a, b = np.array([1., 3.], np.float32), np.array([2., 6.], np.float32)
    w = np.array([[.5, .25], [-.25, 0.]], np.float32)
    x, y, weight = (Tensor(t.copy()).realize() for t in (a, b, w))

    def update(x, y, w):
        return (x + w @ y, y - w @ x) if matmul else (x + y.mean(), y + x.mean())

    def step(x, y):
        nx, ny = update(x, y, weight)
        x.assign(nx)
        y.assign(ny)
        return x.realize(y), y

    run = Jit(step) if jit else step
    for _ in range(4):
        a, b = update(a, b, w)
        rx, ry = run(x, y)
        for value, expected in ((x, a), (y, b), (rx, a), (ry, b)):
            np.testing.assert_array_equal(value.numpy(), expected)


def test_assign_kernel_boundaries():
    from polygrad import GlobalCounters
    x = Tensor.empty(2, 2).assign(Tensor([[1., 2.], [3., 4.]], device='PYTHON'))
    start = GlobalCounters.kernel_count
    x.realize()
    assert GlobalCounters.kernel_count - start == 1
    np.testing.assert_array_equal(x.numpy(), [[1, 2], [3, 4]])
    a, b = Tensor([1., 2.]).realize(), Tensor([0., 0.]).realize()
    b.assign(a + 1)
    a.assign(b.sum().expand(2))
    start = GlobalCounters.kernel_count
    Tensor.realize(a, b)
    assert GlobalCounters.kernel_count - start == 2
    np.testing.assert_array_equal(a.numpy(), [5, 5])
    np.testing.assert_array_equal(b.numpy(), [2, 3])
