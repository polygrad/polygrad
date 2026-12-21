"""Cross-feature checks with independent values and explicit error controls."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

from polygrad import Context, Device, Jit, Tensor, Variable
from polygrad.helpers import POLY_TUNE, TRAINING
from polygrad.jit import JitError
from polygrad.uop.ops import AxisType, KernelInfo, UOp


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
def test_checked_arithmetic_tuning(device, budget, size):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Context(POLY_TUNE=budget, BEAM=0):
        x = Tensor(np.full(size, 8, np.int32), device=device).realize()
        b = np.full(size, 2, np.int32)
        y = Tensor(b, device=device).realize()
        np.testing.assert_array_equal((x//y).cast('float32').numpy(), np.full(size, 4))
        b[-1] = 0
        with pytest.raises(RuntimeError, match='division|zero'):
            (x//Tensor(b, device=device).realize()).cast('float32').numpy()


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
def test_explicit_pad_checked_arithmetic(device, remainder):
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
    with pytest.raises(RuntimeError, match='division|zero|remainder'):
        evaluate()
