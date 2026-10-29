"""Uncentered RMSprop, with epsilon outside the square root (PyTorch convention)."""
import numpy as np
import pytest
from polygrad import Runtime
from polygrad.helpers import Context


@pytest.mark.parametrize('capture', [False, True])
@pytest.mark.parametrize('momentum', [0., .7])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_rmsprop_current_gradients_state_and_learning_rate(dtype, momentum, capture):
    tol = 2e-10 if dtype == 'float64' else 2e-6
    with Runtime(device='cpu') as rt:
        initial = np.array([[.2, -.4], [1., -2.]], dtype)
        p = rt.Tensor(initial).is_param_(True).realize()
        g = rt.Tensor(np.zeros_like(initial)).realize()
        lr = rt.Tensor([.003], dtype=dtype).realize()
        opt = rt.nn.optim.RMSprop([p], lr=lr, alpha=.91, eps=.0001, momentum=momentum, weight_decay=.02)
        def step(gradient):
            p.grad = gradient
            with Context(TRAINING=1): return tuple(opt.schedule_step())
        fn = rt.jit(step) if capture else step
        expected, square, velocity = initial.copy(), np.zeros_like(initial), np.zeros_like(initial)
        for i in range(8):
            rate = .003 if i < 4 else .001
            lr.copy_from(np.array([rate], dtype))
            gradient = np.array([[i/10, -i/20], [1e-6, .3-i/10]], dtype)
            g.copy_from(gradient)
            result = fn(g)
            result[0].realize(*result[1:])
            effective = gradient+.02*expected
            square = .91*square+.09*effective**2
            direction = effective/(np.sqrt(square)+.0001)
            velocity = momentum*velocity+direction
            expected -= rate*velocity
            np.testing.assert_allclose(p.numpy(), expected, rtol=tol, atol=tol*.1)
            np.testing.assert_allclose(opt.square_avg[0].numpy(), square, rtol=tol, atol=tol*.01)
            if momentum: np.testing.assert_allclose(opt.momentum_buffer[0].numpy(), velocity, rtol=tol, atol=tol)
        if capture:
            assert fn.replay_count == 6
            fn.reset()


@pytest.mark.parametrize('options', [dict(alpha=-.1), dict(alpha=1.1), dict(eps=-1),
    dict(momentum=-.1), dict(weight_decay=-1), dict(alpha=float('nan')), dict(eps=float('inf'))])
def test_rmsprop_rejects_invalid_options(options):
    with Runtime(device='cpu') as rt:
        p = rt.Tensor([1.]).is_param_(True)
        with pytest.raises(ValueError): rt.nn.optim.RMSprop([p], **options)


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW', 'RMSprop'])
def test_optimizer_disposal_preserves_parameters_and_supplied_learning_rate(name):
    with Runtime(device='cpu') as rt:
        p = rt.Tensor([1.]).is_param_(True).realize()
        lr = rt.Tensor([.01]).realize()
        opt = getattr(rt.nn.optim, name)([p], lr=lr)
        p.grad = rt.Tensor([.5])
        with Context(TRAINING=1): opt.step()
        states = opt._state_args()[4]
        opt.dispose(); opt.dispose()
        assert np.isfinite(p.numpy()).all() and lr.item() > 0
        assert all(t._tensor is None for t in states)
        with pytest.raises(RuntimeError, match='disposed'): opt.schedule_step()


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW', 'RMSprop'])
@pytest.mark.parametrize('owned', [False, True])
def test_optimizer_disposal_preserves_replacement_learning_rate(name, owned):
    with Runtime(device='cpu') as rt:
        p = rt.Tensor([1.]).is_param_(True)
        lr = .01 if owned else rt.Tensor([.01])
        opt = getattr(rt.nn.optim, name)([p], lr=lr)
        original = opt.lr
        replacement = rt.Tensor([.02])
        opt.lr = replacement
        p.grad = rt.Tensor([.5])
        with Context(TRAINING=1): opt.step()
        opt.dispose()
        assert replacement._tensor is not None
        assert (original._tensor is None) == owned


@pytest.mark.parametrize('backward', [False, True])
def test_optimizer_disposal_preserves_shared_parameter_gradients(backward):
    with Runtime(device='cpu') as rt:
        p = rt.Tensor([1.]).is_param_(True)
        first, second = rt.nn.optim.Adam([p]), rt.nn.optim.SGD([p], lr=.01)
        loss = p.square().sum() if backward else None
        if backward:
            loss.backward()
        else:
            p.grad = rt.Tensor([.5])
        gradient = p.grad
        first.dispose()
        assert p.grad is gradient and gradient._tensor is not None
        with Context(TRAINING=1): second.step()
        np.testing.assert_allclose(p.numpy(), [.98 if backward else .995], atol=1e-7)
        second.dispose()
        assert p.grad is gradient and gradient._tensor is not None


def test_optimizer_group_disposal_closes_children_and_preserves_borrowed_tensors():
    with Runtime(device='cpu') as rt:
        p, q = rt.Tensor([1.]), rt.Tensor([2.])
        lr = rt.Tensor([.01])
        first, second = rt.nn.optim.Adam([p], lr=lr), rt.nn.optim.RMSprop([q])
        group = rt.nn.optim.OptimizerGroup(first, second, first)
        gradients = [rt.Tensor([.5]), rt.Tensor([1.])]
        p.grad, q.grad = gradients
        states = first._state_args()[4] + second._state_args()[4] + [second.lr]
        group.dispose(); group.dispose()
        assert all(t._tensor is None for t in states)
        assert p.grad is gradients[0] and q.grad is gradients[1]
        assert p.item() == 1 and q.item() == 2 and lr.item() > 0
        for opt in (first, second, group):
            with pytest.raises(RuntimeError, match='disposed'): opt.schedule_step()
        empty = rt.nn.optim.OptimizerGroup()
        empty.dispose()
        with pytest.raises(RuntimeError, match='disposed'): empty.schedule_step()


def test_optimizer_group_closes_other_children_when_one_fails():
    with Runtime(device='cpu') as rt:
        first = rt.nn.optim.SGD([rt.Tensor([1.])])
        second = rt.nn.optim.Adam([rt.Tensor([2.])])
        group = rt.nn.optim.OptimizerGroup(first, second)
        close_first = first.dispose
        failure = RuntimeError('injected child disposal failure')
        def fail():
            close_first()
            raise failure
        first.dispose = fail
        with pytest.raises(RuntimeError) as caught: group.dispose()
        assert caught.value is failure
        assert second._disposed and second.lr._tensor is None
        assert all(t._tensor is None for t in second._state_args()[4])
        group.dispose()
