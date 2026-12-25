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
