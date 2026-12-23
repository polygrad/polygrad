"""State before and after mutations, failed steps and replay, with independent oracles."""
import numpy as np
import pytest

from polygrad import Context, Jit, Tensor, Variable, create, dtypes
from polygrad.jit import JitError
from polygrad.nn.optim import SGD, Adam, OptimizerGroup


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
    x = Tensor([2.,3.])
    a, b = x.clone(), x.clone()
    Tensor.realize(a, b)
    a.assign(a * 2).realize()
    x.assign(x + 1).realize()
    np.testing.assert_array_equal(x.numpy(), [3,4])
    np.testing.assert_array_equal(a.numpy(), [4,6])
    np.testing.assert_array_equal(b.numpy(), [2,3])


@pytest.mark.parametrize('clone', [False, True])
@pytest.mark.parametrize('shape', [(4,), (5,), (3, 4), (5, 3)])
@pytest.mark.parametrize('read_grad_first', [False, True])
def test_strided_mutation(shape, clone, read_grad_first):
    original = np.arange(1, np.prod(shape)+1, dtype=np.float32).reshape(shape)
    src = Tensor(original.tolist())
    z = src.clone() if clone else src.realize()
    idx = (slice(None, None, 2),) * len(shape)
    data = np.arange(1, original[idx].size+1, dtype=np.float32).reshape(original[idx].shape)
    x = Tensor(data.copy()).realize()
    z[idx] *= x
    loss = z.square().sum()
    grad, = loss.gradient(x)
    expected = original.copy()
    expected[idx] *= data
    if read_grad_first:
        grad.realize()
    assert loss.item() == np.square(expected).sum()
    np.testing.assert_array_equal(grad.numpy(), 2 * np.square(original[idx]) * data)
    if clone:
        np.testing.assert_array_equal(src.numpy(), original)


def test_expand_destination():
    a = Tensor([[1., 2.]]).realize()
    view = a.expand(2, 2)
    with pytest.raises(RuntimeError, match='expand'):
        view.assign(Tensor([[10., 20.], [30., 40.]]))
    np.testing.assert_array_equal(a.numpy(), [[1, 2]])
    dest = Tensor.zeros(2, 2).contiguous().realize()
    dest.assign(view).realize()
    np.testing.assert_array_equal(dest.numpy(), [[1, 2], [1, 2]])
    view[:1].assign(Tensor([[3., 4.]])).realize()
    np.testing.assert_array_equal(a.numpy(), [[3, 4]])


@pytest.mark.parametrize('read', [False, True])
@pytest.mark.parametrize('view', ['plain', 'slice', 'contiguous'])
def test_seed_ownership(read, view):
    seed = Tensor([3., 5.] if view == 'plain' else [3., 5., 7.]).realize()
    g = seed if view == 'plain' else seed[:2]
    if view == 'contiguous':
        g = g.contiguous()
    x, y = Tensor([1., 2.]).realize(), Tensor([5., 4.]).realize()
    z = x + y
    for i in range(1, 4):
        z.backward(g)
        if i == 1:
            first = x.grad
        assert first is x.grad
        if read:
            np.testing.assert_array_equal(x.grad.numpy(), np.array([3,5])*i)
    for t in (x, y):
        np.testing.assert_array_equal(t.grad.numpy(), [9,15])
    np.testing.assert_array_equal(g.numpy(), [3,5])


def test_independent_accumulator_preserves_higher_derivatives():
    x = Tensor([2.,4.]).realize()
    seed = Tensor([3.,5.]).realize()
    x.square().backward(seed)
    dx, ds = x.grad.sum().gradient(x, seed)
    np.testing.assert_array_equal(x.grad.numpy(), [12,40])
    np.testing.assert_array_equal(dx.numpy(), [6,10])
    np.testing.assert_array_equal(ds.numpy(), [4,8])
    np.testing.assert_array_equal(seed.numpy(), [3,5])


@pytest.mark.parametrize('method', ['step', 'schedule_step'])
@pytest.mark.parametrize('opt', [SGD, Adam])
def test_group_rejects_before_assignment(method, opt):
    a, b = Tensor([1.,2.]).realize(), Tensor([3.,4.]).realize()
    a.grad = Tensor([3.,4.]).realize()
    with Context(TRAINING=1):
        left = opt([a], lr=.125)
        group = OptimizerGroup(left, opt([b], lr=.125))
        states = left._state_args()[4]
        before = [t.numpy().copy() for t in states]
        with pytest.raises(RuntimeError, match='no gradient'):
            getattr(group, method)()
        np.testing.assert_array_equal(a.numpy(), [1,2])
        np.testing.assert_array_equal(b.numpy(), [3,4])
        for t, expected in zip(states, before):
            np.testing.assert_array_equal(t.numpy(), expected)


@pytest.mark.parametrize('order', ['ab', 'ba', 'retry'])
def test_rejected_step(order):
    a, b = Tensor([1.,2.]).realize(), Tensor([3.,4.]).realize()
    alias = a[:1]
    with Context(TRAINING=1):
        opt = SGD([a,b], lr=.125)
        (a*b).sum().backward()
        with pytest.raises(RuntimeError, match='cycle|realize'):
            opt.step()
        if order != 'retry':
            for key in order:
                np.testing.assert_array_equal((a if key == 'a' else b).numpy(), [1,2] if key == 'a' else [3,4])
            assert alias.item() == 1
        Tensor.realize(a.grad,b.grad)
        opt.step()
        np.testing.assert_array_equal(a.numpy(), [.625,1.5])
        np.testing.assert_array_equal(b.numpy(), [2.875,3.75])


@pytest.mark.parametrize('fused', [False, True])
def test_group_rejects_after_build(monkeypatch, fused):
    def setup():
        a = Tensor([1.,2.]).realize()
        b = Tensor([3.,4.]).realize()
        a.grad, b.grad = Tensor([3.,4.]).realize(), Tensor([1.,2.]).realize()
        left = SGD([a], lr=.125, momentum=.5, fused=fused)
        right = Adam([b], lr=.125, fused=fused)
        tensors = [a, b, a[:1], *left._state_args()[4], *right._state_args()[4]]
        Tensor.realize(*tensors)
        return OptimizerGroup(left, right), tensors

    with Context(TRAINING=1):
        group, tensors = setup()
        control, expected = setup()
        original = [t.uop_physical.raw for t in tensors]

        def reject(*scheduled):
            assert set(map(id, tensors[:2])) <= set(map(id, scheduled))
            assert tensors[0].uop_physical.raw != original[0]
            raise RuntimeError('injected rejection before dispatch')

        with monkeypatch.context() as patch:
            patch.setattr(Tensor, 'realize', reject)
            with pytest.raises(RuntimeError, match='injected rejection'):
                group.step()
        assert [t.uop_physical.raw for t in tensors] == original
        for _ in range(2):
            group.step()
            control.step()
            for t, ref in zip(tensors, expected):
                np.testing.assert_array_equal(t.numpy(), ref.numpy())


def test_optimizer_failed_dispatch_invalidates_writes():
    with create(device='cpu') as rt, Context(TRAINING=1):
        a = rt.Tensor([1.,2.]).realize()
        b = rt.Tensor([3.,4.]).realize()
        alias = a[:1]
        a.grad = rt.Tensor([1.,2.]).realize()
        b.grad = (rt.Tensor([3,5]).realize() // rt.Tensor([2,0]).realize()).cast(dtypes.float32)
        opt = SGD([a,b], lr=.5)
        with pytest.raises(RuntimeError, match='division'):
            opt.step()
        # A dispatch has already written a. Restoring its old graph here
        # would expose a partial update through both the parameter and alias.
        for tensor in (a, alias, b):
            with pytest.raises(RuntimeError):
                tensor.numpy()


@pytest.mark.parametrize('mode', [0,1])
def test_mixed_keys(mode):
    @Jit
    def f(d):
        return d[0] - d['0']
    with Context(JIT=mode):
        for i in range(1,6):
            d = {0:Tensor([float(i)]), '0':Tensor([1.])}
            assert f(d if i%2 else dict(reversed(list(d.items())))).item() == i-1


def test_nested_dict_rejects_replaced_key_before_replay():
    @Jit
    def f(d):
        return d['inputs'][0][1] + 1

    for i in range(2):
        assert f({'inputs': [{1: Tensor([float(i)])}]}).item() == i+1
    with pytest.raises(JitError, match='dictionary keys'):
        f({'inputs': [{'1': Tensor([3.])}]})
    assert f({'inputs': [{1: Tensor([4.])}]}).item() == 5


def test_method_receivers():
    import gc
    import weakref
    from polygrad.nn.state import get_state_dict

    class Layer:
        def __init__(self, value):
            self.w = Tensor([float(value)]).realize()

        @Jit
        def call(self, x):
            return x*self.w

    a, b = Layer(2), Layer(3)
    assert [t.call(Tensor([float(i)])).item() for i,t in enumerate((a,a,b,b,a,b), 1)] == [2,4,9,12,10,18]
    assert list(get_state_dict(a)) == ['w']
    ref = weakref.ref(a)
    del a
    gc.collect()
    assert ref() is None


def test_dataclass_method_rebinds_fields():
    from dataclasses import dataclass

    @dataclass
    class Layer:
        w: Tensor

        @Jit
        def call(self, x):
            return x*self.w

    layer = Layer(Tensor([1.]))
    for i in range(1,5):
        layer.w = Tensor([float(i)]).realize()
        assert layer.call(Tensor([float(i)])).item() == i*i


def test_jit_scalar_change():
    @Jit
    def f(x, k):
        return x*k
    for i in (1,2):
        assert f(Tensor([float(i)]), 2).item() == 2*i
    with pytest.raises(JitError, match='mismatch'):
        f(Tensor([3.]), 3)


@pytest.mark.parametrize('logical', ['always','never','until_realize'])
def test_jit_aliases(logical):
    with create(device='cpu', logical=logical) as rt:
        @rt.jit
        def f(t):
            return t, t[:1], t.bitcast(dtypes.int32), t+1
        for i in (1,2,3,4):
            t = rt.Tensor([float(i),10.]).realize()
            direct, view, cast, out = f(t)
            assert direct is t
            assert view.item() == i
            assert out.numpy()[0] == i+1
            assert cast.numpy().view(np.float32)[0] == i
            t.assign(t+10.).realize()
            assert view.item() == i+10
            assert cast.numpy().view(np.float32)[0] == i+10


def test_jit_offset_and_buffer():
    start = Variable('offset',0,8)
    @Jit
    def f(x):
        return x[:1],x+1
    for i,j in enumerate((0,2,4,8)):
        a = np.arange(24,dtype=np.float32).reshape(12,2)+100*i
        t = Tensor(a.copy()).realize()
        s = start.bind(j)
        row, out = f(t.shrink(((s,s+4),(0,2))))
        np.testing.assert_array_equal(row.numpy(),a[j:j+1])
        np.testing.assert_array_equal(out.numpy(),a[j:j+4]+1)


def test_jit_symbolic_output_without_tensor_arguments():
    n = Variable('length',1,8)
    x = Tensor([1.,2.,3.,4.,5.,6.,7.,8.]).realize()

    @Jit
    def prefix(length):
        return (x.shrink(((0,length),))+1).realize()

    for k in (3,4,7,2):
        assert prefix(n.bind(k)).sum().item() == sum(range(2,k+2))


def test_jit_current_logical_export():
    with create(device='cpu',logical='always') as rt:
        @rt.jit
        def f(x):
            return x[:1], (x+1.).realize()
        for i in (1,2,3):
            t = rt.Tensor([float(i),float(i+1)]).realize()
            v,y = f(t)
        model = rt.Model.from_tensors(inputs={'x':t},outputs={'v':v,'y':y})
        try:
            restored = rt.Model.load(model.save())
            try:
                out = restored.call('forward',{'x':np.array([10.,20.],dtype=np.float32)})
                np.testing.assert_array_equal(out['v'], [10])
                np.testing.assert_array_equal(out['y'], [11,21])
            finally:
                restored.dispose()
        finally:
            model.dispose()


def test_jit_computed_input_with_write():
    with create(device='cpu',logical='always') as rt:
        state = rt.Tensor([0.]).realize()
        @rt.jit
        def f(t):
            state.assign(state+t[:1]).realize()
            return t[:1]
        for i,total in enumerate((11,23,36,50), 1):
            if i == 3:
                with pytest.raises(JitError, match='mismatch'):
                    f(rt.Tensor([0.,1.,2.]).realize())
                assert state.item() == 23
            t = (rt.Tensor([float(i),float(i+1)])+10.).realize()
            assert f(t).item() == i+10
            assert state.item() == total


@pytest.mark.parametrize('logical', ['always','never','until_realize'])
@pytest.mark.parametrize('prepare', ['plain','slice','contiguous','computed'])
@pytest.mark.parametrize('op', ['direct','slice','contiguous'])
@pytest.mark.parametrize('dtype', ['int32','uint32','int16','uint8'])
def test_jit_bitcast_matrix(logical, prepare, op, dtype):
    with create(device='cpu',logical=logical) as rt:
        @rt.jit
        def f(t):
            v = t.bitcast(getattr(dtypes, dtype))
            return (v[:1] if op == 'slice' else v.contiguous() if op == 'contiguous' else v), t+1

        for i in range(1,5):
            a = np.arange(12, dtype=np.float32).reshape(3,4) + i*100
            x = rt.Tensor(a.copy())
            if prepare in ('slice','contiguous'):
                x, a = x.realize()[1:], a[1:]
                if prepare == 'contiguous':
                    x = x.contiguous()
            elif prepare == 'computed':
                x, a = (x+1).realize(), a+1
            v, y = f(x)
            if i == 2:
                state = v.logical_state
            if i > 2:
                assert v.logical_state == state
            np.testing.assert_array_equal(y.numpy(), a+1)
            np.testing.assert_array_equal(v.numpy(), (a[:1] if op == 'slice' else a).view(dtype))
            v.dispose()


def test_rejected_sgd_does_not_run_on_read():
    with create(device='cpu') as rt, Context(TRAINING=1):
        a = rt.Tensor([1., 2.]).realize()
        b = rt.Tensor([3., 4.]).realize()
        alias = a[:1]
        a.grad = rt.Tensor([1., 1.]).realize()
        b.grad = (rt.Tensor([3, 5]).realize() // rt.Tensor([2, 0]).realize()).cast(dtypes.float32)
        opt = SGD([b, a], lr=.5)
        with pytest.raises(RuntimeError, match='division'):
            opt.step()
        calls = rt.GlobalCounters.kernel_count
        np.testing.assert_array_equal(alias.numpy(), [1])
        np.testing.assert_array_equal(a.numpy(), [1, 2])
        np.testing.assert_array_equal(alias.numpy(), [1])
        assert rt.GlobalCounters.kernel_count == calls
        with pytest.raises(RuntimeError):
            b.numpy()
        assert rt.GlobalCounters.kernel_count == calls


@pytest.mark.parametrize('reverse,field', [(False, 'v'), (True, 'v'), (True, 'm')])
def test_rejected_adam_cancels_pending_state(reverse, field):
    with create(device='cpu') as rt, Context(TRAINING=1):
        a = rt.Tensor([1., 2.]).realize()
        b = rt.Tensor([3., 4.]).realize()
        a.grad = rt.Tensor([1., 1.]).realize()
        b.grad = rt.Tensor([1., 1.]).realize()
        opt = Adam([b, a] if reverse else [a, b], lr=.125)
        opt.step()
        state = getattr(opt, field)[int(reverse)]
        view = state[:1]
        before = state.numpy().copy()
        a.grad = rt.Tensor([2., 2.]).realize()
        b.grad = (rt.Tensor([3, 5]).realize() // rt.Tensor([2, 0]).realize()).cast(dtypes.float32)
        with pytest.raises(RuntimeError, match='division'):
            opt.step()
        calls = rt.GlobalCounters.kernel_count
        np.testing.assert_array_equal(view.numpy(), before[:1])
        np.testing.assert_array_equal(state.numpy(), before)
        np.testing.assert_array_equal(view.numpy(), before[:1])
        assert rt.GlobalCounters.kernel_count == calls
        b.grad = rt.Tensor([1., 1.]).realize()
        with pytest.raises(RuntimeError):
            opt.step()


def test_jit_cold_copy_and_independent_native_lifetime():
    import copy

    @Jit
    def add(x):
        return x + 1

    for i in range(3):
        assert add(Tensor([float(i)])).item() == i+1
    for copier in (copy.copy, copy.deepcopy):
        new = copier(add)
        # Do not let a broken implementation destroy a second owner's C handle.
        if new._jit == add._jit:
            new._jit = None
            pytest.fail('copied JIT shares the original native capture')
        assert not new.captured and new.cnt == 0
        for i in range(3):
            assert new(Tensor([float(i)])).item() == i+1
        new.reset()
        assert add(Tensor([5.])).item() == 6


def test_jit_slotted_method_uses_receiver_identity():
    import copy
    import weakref

    class Layer:
        __slots__ = ('w', 'calls', '__weakref__')
        __hash__ = None

        def __init__(self):
            self.w, self.calls = Tensor([2.]).realize(), 0

        def __eq__(self, other):
            return True

        @Jit
        def call(self, x):
            self.calls += 1
            return self.w*x

    layer = Layer()
    for i in range(3):
        assert layer.call(Tensor([float(i)])).item() == 2*i
    assert layer.calls == 2
    other = copy.deepcopy(layer)
    other.w = Tensor([3.]).realize()
    assert other.call(Tensor([4.])).item() == 12
    ref = weakref.ref(layer)
    del layer
    assert ref() is None


@pytest.mark.parametrize('train', [0, 1])
def test_jit_mode_before_effects(train):
    from polygrad import nn
    bn = nn.BatchNorm(1)
    state = (bn.running_mean, bn.running_var, bn.num_batches_tracked)

    @Jit
    def run(x):
        return bn(x).realize(*state)

    def call():
        return run(Tensor([[1.], [3.]]))

    with Context(TRAINING=1-train):
        call()
    with Context(TRAINING=train):
        call()
        before = [t.numpy().copy() for t in state]
    with Context(TRAINING=1-train):
        with pytest.raises(JitError, match='training mode'):
            call()
        for t, saved in zip(state, before):
            np.testing.assert_array_equal(t.numpy(), saved)
        with Context(JIT=0):
            call()
    with Context(TRAINING=train):
        call()
        assert bn.num_batches_tracked.item() == 2
        run.reset()
    with Context(TRAINING=1-train):
        for _ in range(3):
            call()
        assert bn.num_batches_tracked.item() == 2 + 3 * (1-train)


@pytest.mark.parametrize('a,b', [(np.int64(1), np.int64(2)), (np.int64(1), np.int32(1)),
                                 (np.float32(0.), np.float32(-0.)), ([[]], [[], []]),
                                 ([[]], [()]), ({1: []}, {True: []})])
def test_jit_changed_static_input(a, b):
    @Jit
    def f(x, options):
        return x + 1

    for _ in range(2):
        f(Tensor([1.]), a)
    with pytest.raises(JitError, match='mismatch'):
        f(Tensor([1.]), b)


@pytest.mark.parametrize('before', ['none', 'joint', 'each', 'read'])
@pytest.mark.parametrize('after', ['none', 'joint', 'reverse', 'each', 'a', 'b', 'read'])
@pytest.mark.parametrize('direction', ['a', 'b'])
def test_accumulation_observation_independence(before, after, direction):
    def observe(mode):
        if mode == 'joint':
            Tensor.realize(a.grad, b.grad)
        elif mode == 'reverse':
            Tensor.realize(b.grad, a.grad)
        elif mode == 'read':
            a.grad.numpy()
            b.grad.numpy()
        elif mode != 'none':
            if mode != 'b':
                a.grad.realize()
            if mode != 'a':
                b.grad.realize()

    with Context(TRAINING=1):
        a, b, x = [Tensor(t).realize() for t in ([1., 2.], [3., 4.], [2., 3.])]
        opt = SGD([a, b], lr=.125)
        ((a + b) * x.square()).sum().backward()
        observe(before)
        ((a if direction == 'a' else b) * x.square()).sum().backward()
        observe(after)
        opt.step()
        np.testing.assert_array_equal(a.numpy(), [0, -.25] if direction == 'a' else [.5, .875])
        np.testing.assert_array_equal(b.numpy(), [2.5, 2.875] if direction == 'a' else [2, 1.75])


@pytest.mark.parametrize('source', ['grad', 'double', 'neutral'])
@pytest.mark.parametrize('access', ['assign', 'detach', 'copy', 'reshape', 'slice', 'host'])
def test_independent_mutable_results(source, access):
    import copy
    x = Tensor([2., 3.]).realize()
    if source == 'grad':
        p, q = Tensor([1., 2.]).realize(), Tensor([3., 4.]).realize()
        ((p+q)*x.square()).sum().backward()
        a, b, initial = p.grad, q.grad, np.array([4., 9.])
    else:
        coeff = 2 if source == 'double' else 1
        a, b, initial = x * coeff, x * coeff, np.array([2., 3.])*coeff
    Tensor.realize(a, b)
    view = a.detach()
    if access == 'host':
        a.copy_from(initial * 3)
    elif access == 'slice':
        a[:1] *= 3
        a.realize()
    else:
        handle = {'assign': a, 'copy': copy.copy(a), 'detach': view, 'reshape': a.reshape(2, 1)}[access]
        handle.assign(handle * 3).realize()
    for t in a, view:
        np.testing.assert_array_equal(t.numpy(), initial * ([3, 1] if access == 'slice' else 3))
    np.testing.assert_array_equal(b.numpy(), initial)
    np.testing.assert_array_equal(x.numpy(), [2, 3])


@pytest.mark.parametrize('width', [1, 2])
def test_expand_composed_destination(width):
    base = Tensor(np.arange(6, dtype=np.float32).reshape(2, 1, 3)).realize()
    v = base.expand(2, 4, 3).permute(1, 2, 0).flip(0)[:3][1:1+width]
    rhs = Tensor(np.full((width, 3, 2), 9, np.float32))
    if width == 1:
        v.assign(rhs).realize()
        np.testing.assert_array_equal(base.numpy(), 9)
    else:
        with pytest.raises(RuntimeError, match='expanded'):
            v.assign(rhs)
        np.testing.assert_array_equal(base.numpy().ravel(), np.arange(6))


def test_jit_pending_batchnorm_state():
    from polygrad.nn import BatchNorm
    layer = BatchNorm(1)
    call = Jit(lambda x: layer(x))
    mean = 0.
    with Context(TRAINING=1):
        for i in range(5):
            out = call(Tensor([[i+1.], [i+3.]]).realize())
            mean = .9*mean + .1*(i+2)
            np.testing.assert_allclose(out.numpy().ravel(), [-1, 1], atol=1e-5)
            assert layer.num_batches_tracked.item() == i+1
            assert layer.running_mean.item() == pytest.approx(mean)


@pytest.mark.parametrize('square', [False, True])
@pytest.mark.parametrize('read', [False, True])
def test_jit_pending_accumulators(square, read):
    a, b = Tensor([1., 2.]).realize(), Tensor([3., 4.]).realize()

    @Jit
    def step(x):
        loss = ((a+b)*(x.square() if square else x)).sum()
        loss.backward()
        if read:
            Tensor.realize(loss, a.grad, b.grad)
        return loss

    for i in range(1, 6):
        step(Tensor([float(i), float(2*i)]).realize())
    for param in (a, b):
        np.testing.assert_array_equal(param.grad.numpy(), [55, 220] if square else [15, 30])


def test_jit_held_method_new_weight():
    class M:
        def __init__(self):
            self.w = Tensor([2.]).realize()

        @Jit
        def call(self, x):
            return x*self.w

    m = M()
    call = m.call
    for i, expected in enumerate([2, 4, 9, 12, 15], 1):
        if i == 3:
            m.w = Tensor([3.]).realize()
        assert call(Tensor([float(i)])).item() == expected


def test_deepcopy_weights_are_independent():
    import copy
    w = Tensor([1., 2.]).realize()
    w2 = copy.deepcopy(w)
    w2.assign(w2 * 3).realize()
    np.testing.assert_array_equal(w.numpy(), [1., 2.])
    np.testing.assert_array_equal(w2.numpy(), [3., 6.])


@pytest.mark.parametrize("how", ["lazy", "joint", "each"])
@pytest.mark.parametrize("registration", ["explicit", "optimizer"])
@pytest.mark.parametrize("contiguous", [False, True])
def test_equal_initializers_independent_gradients(how, registration, contiguous):
    data = Tensor([1., 2.]).realize()
    a, b = data * .5, data * .5
    if contiguous:
        a, b = a.contiguous(), b.contiguous()
    if how == 'joint':
        Tensor.realize(a, b)
    if how == 'each':
        a.realize()
        b.realize()
    with Context(TRAINING=1):
        if registration == 'explicit':
            a.is_param_(True)
            b.is_param_(True)
        else:
            SGD([a, b], lr=.125)
        assert a.uop_physical.raw != b.uop_physical.raw
        (a + b*3).sum().backward()
        Tensor.realize(a.grad, b.grad)
        np.testing.assert_array_equal(a.grad.numpy(), [1., 1.])
        np.testing.assert_array_equal(b.grad.numpy(), [3., 3.])
        if how == 'lazy':
            np.testing.assert_array_equal(data.grad.numpy(), [2., 2.])


@pytest.mark.parametrize('tied', [True, False])
def test_first_step_from_equal_initializers(tied):
    s = Tensor([1., 2.]).realize()
    a = s * .5
    b = a if tied else s * .5
    Tensor.realize(a, b)
    with Context(TRAINING=1):
        opt = SGD([a, b], lr=.125)
        assert len(opt.params) == (1 if tied else 2)
        w = np.array([[.5, 1.], [.5, 1.]])
        for i in range(3):
            x = np.array([.1*(i+1), .2])
            t = Tensor(x.astype(np.float32)).realize()
            opt.zero_grad()
            (a*t + b*t*3).square().sum().backward()
            Tensor.realize(a.grad, b.grad)
            g = 2 * (w[0] + 3*w[1]) * x*x
            grads = np.stack([4*g, 4*g] if tied else [g, 3*g])
            np.testing.assert_allclose([a.grad.numpy(), b.grad.numpy()], grads, rtol=2e-6)
            opt.step()
            w -= .125 * grads
            np.testing.assert_allclose([a.numpy(), b.numpy()], w, rtol=2e-6)


def test_deepcopy_preserves_ties_and_takes_snapshot():
    import copy
    w = Tensor([1., 2.]).realize()
    first, second = copy.deepcopy([w, w])
    assert first is second and first is not w
    w.assign(w*2).realize()
    np.testing.assert_array_equal(second.numpy(), [1., 2.])


def test_pending_owner_write_retargets_only_its_views():
    x = Tensor([2., 3.]).realize()
    a, b = x * 2, x * 2
    va, vb = a[:1], b[:1]
    a.assign(a+1).realize()
    assert va.item() == 5 and vb.item() == 4
    np.testing.assert_array_equal(b.numpy(), [4., 6.])


@pytest.mark.parametrize("replace", ["none", "tensor"])
def test_jit_replaced_accumulator_never_writes_retired_gradient(replace):
    w = Tensor([2.]).realize()

    @Jit
    def step(x):
        loss = (w*x).sum()
        loss.backward()
        w.grad.realize()
        return loss

    for i in [1.,2.,3.]:
        step(Tensor([i]).realize())
    old = w.grad
    assert old.item() == 6
    w.grad = None if replace == 'none' else Tensor([100.]).realize()
    with pytest.raises(JitError, match='gradient'):
        step(Tensor([4.]).realize())
    assert old.item() == 6
    if replace == 'tensor':
        assert w.grad.item() == 100


def test_independent_parameters_declared_before_peer_created():
    x = Tensor([2., 4.]).realize()
    a = (x*.5).is_param_()
    b = (x*.5).is_param_()
    (a + 3*b).sum().backward()
    np.testing.assert_array_equal(a.grad.numpy(), [1., 1.])
    np.testing.assert_array_equal(b.grad.numpy(), [3., 3.])


@pytest.mark.parametrize("delayed_peer", [False, True])
def test_independent_parameters_in_separate_optimizers(delayed_peer):
    with create(device="cpu") as rt, Context(TRAINING=1):
        x = rt.Tensor([1., 2.]).realize()
        a = x * .5
        b = None if delayed_peer else x * .5
        first = SGD([a], lr=.125)
        if delayed_peer:
            b = x * .5
        second = SGD([b], lr=.125)
        (a + 3*b).sum().backward()
        assert a.uop_physical.raw != b.uop_physical.raw
        np.testing.assert_array_equal(a.grad.numpy(), [1., 1.])
        np.testing.assert_array_equal(b.grad.numpy(), [3., 3.])
        np.testing.assert_array_equal(x.grad.numpy(), [2., 2.])
        OptimizerGroup(first, second).step()
        np.testing.assert_array_equal(a.numpy(), [.375, .875])
        np.testing.assert_array_equal(b.numpy(), [.125, .625])


@pytest.mark.parametrize("logical", ["always", "never"])
def test_registration_only_separates_colliding_parameters(logical):
    with create(device="cpu", logical=logical) as rt, Context(TRAINING=1):
        x = rt.Tensor([1., 2.]).realize()
        a, b, d = x * .5, x * .5, x * .25
        original = d.uop_physical.raw
        SGD([a, b, d])
        assert d.uop_physical.raw == original
        # A third parameter still shares the initializer of the pending copies.
        c = x * .5
        SGD([b, c])
        assert len({p.uop_physical.raw for p in (a, b, c)}) == 3
        (a + 2*b + 3*c + 4*d).sum().backward()
        for p, expected in zip((a, b, c, d, x), (1, 2, 3, 4, 4)):
            np.testing.assert_array_equal(p.grad.numpy(), [expected, expected])


@pytest.mark.parametrize("optimizer", [SGD, Adam])
def test_optimizer_after_forward_keeps_linear_targets(optimizer):
    with create(device="cpu") as rt, Context(TRAINING=1):
        layer = rt.nn.Linear(2, 3)
        params = [layer.weight, layer.bias]
        loss = layer(rt.Tensor([[1., 2.]])).sum()
        roots = [p.uop_physical.raw for p in params]
        opt = optimizer(params, lr=.125)
        assert [p.uop_physical.raw for p in params] == roots
        loss.backward()
        assert all(p.grad is not None for p in params)
        opt.step()
        np.testing.assert_array_equal(layer.weight.grad.numpy(), [[1., 2.]] * 3)
        np.testing.assert_array_equal(layer.bias.grad.numpy(), [1.] * 3)


@pytest.mark.parametrize("tied", [False, True])
def test_optimizer_after_forward_keeps_computed_target(tied):
    with create(device="cpu") as rt, Context(TRAINING=1):
        w = rt.Tensor([1., 2.]).realize() * .5
        loss = ((w + w * 2) if tied else w * 3).sum()
        opt = SGD([w, w] if tied else [w], lr=.125)
        loss.backward()
        opt.step()
        np.testing.assert_array_equal(w.numpy(), [.125, .625])


@pytest.mark.parametrize('bound', [True, False])
def test_jit_accumulator_with_pending_warmup_write(bound):
    w = Tensor([2.]).realize()
    w.grad = Tensor([0.]).realize()

    @Jit
    def step(x, *state):
        loss = (w*x).sum()
        loss.backward()
        return loss.realize()

    for i in range(1, 6):
        step(Tensor([float(i)]).realize(), *([w.grad] if bound else []))
    assert w.grad.item() == 15


@pytest.mark.parametrize('which', ['none', 'writer', 'reader', 'released'])
@pytest.mark.parametrize('reverse', [True, False])
def test_pending_equal_expressions_share_reads_only(which, reverse):
    x = Tensor([2., 3.]).realize()
    a, b = x.square(), x.square()
    assert a.uop_physical.raw == b.uop_physical.raw
    view = None
    if which != 'none':
        view = (b if which == 'reader' else a)[:1]
    if which == 'released':
        view.dispose()
        view = None
    a.assign(a + x.square())
    Tensor.realize(*((b, a) if reverse else (a, b)))
    np.testing.assert_array_equal(a.numpy(), [8., 18.])
    np.testing.assert_array_equal(b.numpy(), [4., 9.])
    if view is not None:
        assert view.item() == (4. if which == 'reader' else 8.)


@pytest.mark.parametrize('change', ['pending', 'realize', 'dispose', 'replace_before_capture'])
def test_jit_checks_bound_gradient_before_other_writes(change):
    w = Tensor([2.]).realize()
    count = Tensor([0.]).realize()

    @Jit
    def step(x):
        count.assign(count + 1)
        loss = (w*x).sum()
        loss.backward()
        return loss

    for i in [1., 2., 3.]:
        step(Tensor([i]).realize())
        if change == 'replace_before_capture' and i == 1:
            w.grad = Tensor([10.]).realize()
    previous = w.grad
    assert count.item() == 3.
    if change == 'replace_before_capture':
        w.grad = Tensor([100.]).realize()
    elif change == 'dispose':
        w.grad.dispose()
    else:
        w.grad.assign(w.grad*0)
        if change == 'realize':
            w.grad.realize()
            step(Tensor([4.]).realize())
            assert count.item() == 4.
            assert w.grad is previous and previous.item() == 4.
            return
    with pytest.raises(JitError, match='captured (gradient|state)'):
        step(Tensor([4.]).realize())
    assert count.item() == 3.
    if change == 'replace_before_capture':
        assert previous.item() == 15
        assert w.grad.item() == 100
    elif change != 'dispose':
        assert w.grad.item() == 0.


@pytest.mark.parametrize('layout', ['plain', 'slice', 'contiguous'])
@pytest.mark.parametrize('destination', ['grad', 'seed'])
@pytest.mark.parametrize('write', ['assign', 'direct', 'view'])
def test_seed_storage_separates_on_write(layout, destination, write):
    src = Tensor([2., 3., 5.]).realize()
    seed = src if layout == 'plain' else src[:2]
    if layout == 'contiguous':
        seed = seed.contiguous()
    a, b = (Tensor([v] * seed.numel()).realize() for v in (5., 6.))
    (a + b).backward(seed)
    assert a.grad.uop_physical.raw == b.grad.uop_physical.raw == seed.uop_physical.raw
    Tensor.realize(a.grad, b.grad, seed)
    t, other = (a.grad, seed) if destination == 'grad' else (seed, a.grad)
    ref = np.array([2., 3., 5.])[:seed.numel()]
    expected = ref.copy()
    if write == 'view':
        t[:1] *= 2
        expected[:1] *= 2
    else:
        expected *= 2
        if write == 'assign':
            t.assign(t * 2)
        else:
            t.copy_from(expected)
    np.testing.assert_array_equal(t.numpy(), expected)
    np.testing.assert_array_equal(other.numpy(), ref)
    np.testing.assert_array_equal(b.grad.numpy(), ref)


@pytest.mark.parametrize('layout', ['ready', 'pending', 'transpose'])
@pytest.mark.parametrize('keep_parent', [True, False])
def test_contiguous_write_follows_storage(layout, keep_parent):
    parent = Tensor([1., 2., 3., 4.])
    t = parent.reshape(2, 2).realize()
    if not keep_parent:
        parent.dispose()
    if layout == 'pending':
        t.assign(t * 2)
    if layout == 'transpose':
        t = t.transpose(0, 1)
    v = t.contiguous().realize()
    assert (t.uop_physical.raw == v.uop_physical.raw) == (layout != 'transpose')
    v[0] *= 3
    v.realize()
    expected = {'ready': [[3, 6], [3, 4]], 'pending': [[6, 12], [6, 8]], 'transpose': [[1, 3], [2, 4]]}
    np.testing.assert_array_equal(t.numpy(), expected[layout])
    if keep_parent and layout != 'transpose':
        np.testing.assert_array_equal(parent.numpy(), np.ravel(expected[layout]))


def test_jit_capture_does_not_invoke_unrelated_descriptors():
    class M:
        @property
        def square(self):
            raise AssertionError("this method calls x.square(), never self.square")

        @Jit
        def call(self, x):
            return x.square()

    m = M()
    for i in [2., 3., 4.]:
        assert m.call(Tensor([i])).item() == i*i


@pytest.mark.parametrize('maker', [lambda: Tensor.eye(2), lambda: Tensor.linspace(0, 1, 2)])
@pytest.mark.parametrize('ready', [True, False])
def test_registered_constant_expressions_are_distinct_parameters(maker, ready):
    a, b = maker(), maker()
    if ready:
        Tensor.realize(a, b)
    for t in (a, b):
        t.is_param_(True)
    assert a.uop_physical.raw != b.uop_physical.raw
    (a + 3*b).sum().backward()
    np.testing.assert_array_equal(a.grad.numpy(), np.ones(a.shape))
    np.testing.assert_array_equal(b.grad.numpy(), np.full(b.shape, 3.))


def test_pending_transfer_with_views_preserves_declared_logical_storage():
    with create(device='cpu', logical='always') as rt:
        x = rt.Tensor([1., 2., 3., 4.])
        prefix = x[:2]
        original = x.uop_logical.raw
        assert x.uop_physical.op_name == 'COPY'
        x.assign(x * 2)
        assert [u.raw for u in x.uop_logical.toposort() if u.op_name == 'BUFFER'] == [original]
        np.testing.assert_array_equal(x.numpy(), [2, 4, 6, 8])
        np.testing.assert_array_equal(prefix.numpy(), [2, 4])


def test_sgd_consumes_the_same_accumulated_value_before_and_after_readback():
    rng = np.random.RandomState(0)
    x, y = [rng.randn(16, 8).astype(np.float32) for _ in range(2)]
    initial = (rng.randn(8, 8)*.3).astype(np.float32)

    def update(realize):
        with create(device='cpu') as rt, Context(TRAINING=1):
            a, b, w = [rt.Tensor(v.copy()).realize() for v in (x, y, initial)]
            opt = SGD([w], lr=.01)
            loss = (a @ w - b).square().mean()
            loss.backward()
            loss.backward()
            op = w.grad.uop_physical.base.op_name
            assert w.grad.uop_logical.base.op_name == op
            if realize:
                w.grad.realize()
            opt.step()
            return w.numpy().copy(), op

    lazy, op = update(False)
    observed, _ = update(True)
    expected = initial - .01 * (x.T @ (x @ initial - y)) * (4 / y.size)
    np.testing.assert_allclose(observed, expected, rtol=2e-6, atol=1e-7)
    np.testing.assert_array_equal(lazy, observed)
    assert op in ('CONTIGUOUS', 'AFTER')
