import numpy as np
import pytest

from polygrad import Context, Tensor, create, dtypes
from polygrad.nn.optim import SGD, Adam, OptimizerGroup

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


def _failed_cast(rt):
    # INTERP rejects int(inf) when the kernel runs, after dispatch.
    return rt.Tensor([3., np.inf]).realize().cast(dtypes.int32).float()


def test_optimizer_failed_dispatch_invalidates_writes():
    with create(device='interp') as rt, Context(TRAINING=1):
        a = rt.Tensor([1.,2.]).realize()
        b = rt.Tensor([3.,4.]).realize()
        alias = a[:1]
        a.grad = rt.Tensor([1.,2.]).realize()
        b.grad = _failed_cast(rt)
        opt = SGD([a,b], lr=.5)
        with pytest.raises(RuntimeError):
            opt.step()
        # A dispatch has already written a. Restoring its old graph here
        # would expose a partial update through both the parameter and alias.
        for tensor in (a, alias, b):
            with pytest.raises(RuntimeError):
                tensor.numpy()

def test_rejected_sgd_does_not_run_on_read():
    with create(device='interp') as rt, Context(TRAINING=1):
        a = rt.Tensor([1., 2.]).realize()
        b = rt.Tensor([3., 4.]).realize()
        alias = a[:1]
        a.grad = rt.Tensor([1., 1.]).realize()
        b.grad = _failed_cast(rt)
        opt = SGD([b, a], lr=.5)
        with pytest.raises(RuntimeError):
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
    with create(device='interp') as rt, Context(TRAINING=1):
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
        b.grad = _failed_cast(rt)
        with pytest.raises(RuntimeError):
            opt.step()
        calls = rt.GlobalCounters.kernel_count
        np.testing.assert_array_equal(view.numpy(), before[:1])
        np.testing.assert_array_equal(state.numpy(), before)
        np.testing.assert_array_equal(view.numpy(), before[:1])
        assert rt.GlobalCounters.kernel_count == calls
        b.grad = rt.Tensor([1., 1.]).realize()
        with pytest.raises(RuntimeError):
            opt.step()


@pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
@pytest.mark.parametrize('registration', ['joint', 'separate', 'explicit', 'tied'])
def test_equal_initializers_have_independent_gradients(logical, registration):
    with create(device='cpu', logical=logical) as rt, Context(TRAINING=1):
        x = rt.Tensor([2., 4.]).realize()
        a = x * .5
        tied = registration == 'tied'
        if registration == 'separate':
            first = SGD([a], lr=.125)
        if registration == 'explicit':
            a.is_param_()
        b = a if tied else x * .5
        if registration == 'separate':
            opt = OptimizerGroup(first, SGD([b], lr=.125))
        elif registration == 'explicit':
            b.is_param_()
        else:
            opt = SGD([a, b], lr=.125)
            assert len(opt.params) == (1 if tied else 2)
        assert (a.uop_physical.raw == b.uop_physical.raw) == tied
        (a + b*3).sum().backward()
        ga, gb = (4, 4) if tied else (1, 3)
        Tensor.realize(a.grad, b.grad, x.grad)
        np.testing.assert_array_equal(a.grad.numpy(), [ga, ga])
        np.testing.assert_array_equal(b.grad.numpy(), [gb, gb])
        np.testing.assert_array_equal(x.grad.numpy(), [2., 2.])
        if registration == 'explicit':
            opt = SGD([a, b], lr=.125)
        opt.step()
        for w, g in ((a, ga), (b, gb)):
            np.testing.assert_array_equal(w.numpy(), [1 - .125*g, 2 - .125*g])


@pytest.mark.parametrize('order', ['joint', 'view_first', 'base_first'])
@pytest.mark.parametrize('form', ['reshape', 'clone', 'contiguous', 'detach'])
@Context(TRAINING=1)
def test_parameter_view_initializers(order, form):
    x = Tensor([1., 2., 3., 4.]).realize()
    if order != 'view_first':
        a = x * 2
    b = (x * 2).reshape(2, 2)
    if form == 'clone':
        b = b.clone()
    elif form == 'contiguous':
        b = b.T.contiguous()
    elif form == 'detach':
        b = b.detach()
    if order == 'view_first':
        b.is_param_()
        a = x * 2
    elif order == 'base_first':
        a.is_param_()
    opt = SGD([a, b], lr=.125)
    (a.sum() + 3*b.sum()).backward()
    Tensor.realize(a.grad, b.grad, x.grad)
    np.testing.assert_array_equal(a.grad.numpy(), np.ones(4))
    np.testing.assert_array_equal(b.grad.numpy(), np.full((2, 2), 3))
    np.testing.assert_array_equal(x.grad.numpy(), np.full(4, 2 if form == 'detach' else 8))
    opt.step()
    np.testing.assert_array_equal(a.numpy(), [1.875, 3.875, 5.875, 7.875])
    init = np.array([[2., 4.], [6., 8.]])
    np.testing.assert_array_equal(b.numpy(), (init.T if form == 'contiguous' else init) - .375)


@Context(TRAINING=1)
def test_parameter_registration_preserves_existing_views():
    x = Tensor([1., 2., 3., 4.]).realize()
    a, b = x * 2, x * 2
    left, right = a.reshape(2, 2), b[1:]
    opt = SGD([a, b], lr=.125)
    (a.sum() + b.sum()*3).backward()
    opt.step()
    np.testing.assert_array_equal(left.numpy(), [[1.875, 3.875], [5.875, 7.875]])
    np.testing.assert_array_equal(right.numpy(), [3.625, 5.625, 7.625])


@pytest.mark.parametrize('form', ['both', 'clone', 'contiguous'])
@Context(TRAINING=1)
def test_register_replaced_initializers(form):
    x = Tensor([1., 2.]).realize()
    a, b = x * (3 if form == 'both' else 2), x * 4
    SGD([a, b])
    if form == 'both':
        a.replace(x * 2)
        b.replace(x * 2)
    else:
        b.replace(getattr(x * 2, form)())
    SGD([a, b])
    (a + b*3).sum().backward()
    np.testing.assert_array_equal(a.grad.numpy(), [1., 1.])
    np.testing.assert_array_equal(b.grad.numpy(), [3., 3.])


@pytest.mark.parametrize('form', ['slice', 'split', 'detach', 'reshape'])
@pytest.mark.parametrize('pending', [False, True])
@pytest.mark.parametrize('train', [False, True])
@Context(TRAINING=1)
def test_replace_sibling_views(form, pending, train):
    data = np.arange(3, 7, dtype=np.float32)
    base = Tensor(data).realize()
    if pending:
        base = base + 10
        data = data + 10
    if form == 'slice':
        a, b = base[:2], base[2:]
    elif form == 'split':
        a, b = base.split(2)
    elif form == 'detach':
        a, b = base, base.detach()
    else:
        a, b = base.reshape(2, 2), base.reshape(2, 2)
    old_a, old_b = a.detach(), b.detach()
    values = np.arange(1, a.numel() + 1, dtype=np.float32).reshape(a.shape)
    x = Tensor(values).realize()
    a.replace(x * 2)
    b.replace(x * 2)
    view = a.reshape(-1, 1)
    if train:
        opt = SGD([a, b], lr=.125)
        (a + b*3).sum().backward()
        np.testing.assert_array_equal(a.grad.numpy(), np.ones_like(values))
        np.testing.assert_array_equal(b.grad.numpy(), np.full_like(values, 3))
        opt.step()
    else:
        # Registration itself can allocate private destinations.
        a.realize(b)
        a.assign(a + 10).realize()
    expected = values * 2 + (-.125 if train else 10)
    np.testing.assert_array_equal(a.numpy(), expected)
    np.testing.assert_array_equal(view.numpy(), expected.reshape(-1, 1))
    np.testing.assert_array_equal(b.numpy(), values * 2 - (.375 if train else 0))
    np.testing.assert_array_equal(old_a.numpy(), data[:a.numel()].reshape(a.shape))
    np.testing.assert_array_equal(old_b.numpy(), data[-b.numel():].reshape(b.shape))


def test_register_after_forward_keeps_unique_roots():
    x = Tensor([2., 4.]).realize()
    a, b = x * .5, x * .25
    roots = [p.uop_physical.raw for p in (a, b)]
    loss = (a + 3*b).sum()
    SGD([a, b], lr=.125)
    assert [p.uop_physical.raw for p in (a, b)] == roots
    loss.backward()
    np.testing.assert_array_equal(a.grad.numpy(), [1., 1.])
    np.testing.assert_array_equal(b.grad.numpy(), [3., 3.])


def test_registration_includes_later_parameters_but_excludes_foreign_contexts():
    with create(device='cpu') as rt, create(device='cpu') as other, Context(TRAINING=1):
        x = rt.Tensor([2., 4.]).realize()
        a, b = x * .5, x * .5
        with pytest.raises(RuntimeError, match='prepare optimizer parameters'):
            SGD([a, b, other.Tensor([1., 1.])])
        assert a.uop_physical.raw == b.uop_physical.raw
        SGD([a, b])
        c = x * .5
        SGD([b, c])
        (a + 2*b + 3*c).sum().backward()
        for p, expected in zip((a, b, c, x), (1., 2., 3., 3.)):
            np.testing.assert_array_equal(p.grad.numpy(), [expected, expected])
