"""Fused optimizer state and per-parameter updates."""
import numpy as np
import pytest

from polygrad import Context, Tensor, nn


@pytest.mark.parametrize('name', ['Adam', 'AdamW', 'LAMB'])
@pytest.mark.parametrize('fused', [False, True])
@Context(TRAINING=1)
def test_adam_rejects_invalid_betas_before_updates(name, fused):
    p, q = Tensor([1.]).realize(), Tensor([2.]).realize()
    p.grad, q.grad = Tensor([1.]).realize(), Tensor([2.]).realize()
    opt = getattr(nn.optim, name)([p], lr=.01, fused=fused)
    group = nn.optim.OptimizerGroup(nn.optim.SGD([q], lr=.125), opt)
    opt.step()
    state = [p, q, *opt.m, *opt.v, opt.b1_t, opt.b2_t]
    before = [t.numpy().copy() for t in state]
    for i, method in [(1, group.step), (2, group.schedule_step)]:
        for bad in [-.125, .99999999, 1., 1.5, np.inf, np.nan]:
            setattr(opt, f'b{i}', bad)
            with pytest.raises(RuntimeError, match=rf'beta{i}=.+\[0, 1\).*FP32'):
                method()
            for t, old in zip(state, before):
                np.testing.assert_array_equal(t.numpy(), old)
        setattr(opt, f'b{i}', 0.)
    group.step()
    assert p.item() < before[0][0] and q.item() == 1.75
    assert opt.b1_t.item() == opt.b2_t.item() == 0.


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW', 'LARS', 'LAMB'])
def test_fused_optimizers(name):
    opts = {'momentum': 0.9} if name == 'SGD' else {}
    if name == 'LARS':
        opts = {'tcoef': 1., 'momentum': 0., 'weight_decay': 0.}
    a, b = Tensor([1.]), Tensor([[10.]])
    opt = getattr(nn.optim, name)([a, b], lr=0.1, fused=True, **opts)
    assert opt.fused and opt.pos_params == [0, 1, 2]
    for attr in ('m', 'v', 'b'):
        state = getattr(opt, attr, [])
        if state:
            assert len(state) == 1 and state[0].shape == (2,)
    with Context(TRAINING=1):
        for i in range(3):
            opt.zero_grad()
            (a.sum() + b.sum()).backward()
            opt.step()
            assert a.shape == (1,) and b.shape == (1, 1)
            if i == 0:
                expected = {'SGD': [0.9, 9.9], 'Adam': [0.9, 9.9], 'AdamW': [0.899, 9.89]}
                np.testing.assert_allclose([a.item(), b.item()], expected.get(name, [0.2893664, 9.289367]), rtol=2e-5)


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW'])
def test_fused_steps_match_independent_updates(name):
    def run(fused):
        a, b = Tensor([[1., 2.], [3., 4.]]), Tensor([1., -1.])
        opts = {'momentum': 0.9, 'nesterov': True} if name == 'SGD' else {}
        opt = getattr(nn.optim, name)([a, b], lr=0.01, fused=fused, **opts)
        with Context(TRAINING=1):
            for _ in range(5):
                opt.zero_grad()
                ((a*b).sum() + (a*a).sum()).backward()
                opt.step()
        return np.concatenate([a.numpy().ravel(), b.numpy()])
    np.testing.assert_allclose(run(True), run(False), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('name', ['Adam', 'AdamW', 'LAMB'])
@pytest.mark.parametrize('fused', [False, True])
def test_half_gradients_use_moment_precision(name, fused):
    # Both g and g**2 fit in half, but (1-beta2)*g**2 does not.
    grad = np.array([2.**-8, -2.**-9, 0., 1.], dtype=np.float16)
    p = Tensor(np.zeros_like(grad)).realize()
    p.grad = Tensor(grad).realize()
    with Context(TRAINING=1):
        opt = getattr(nn.optim, name)([p], lr=.001, eps=1e-8, fused=fused)
        opt.step()
    g = grad.astype(np.float32)
    np.testing.assert_allclose(opt.m[0].numpy().ravel(), .1 * g, rtol=2e-6)
    np.testing.assert_allclose(opt.v[0].numpy().ravel(), .001 * g**2, rtol=2e-6)
    np.testing.assert_array_equal(p.numpy(), (-.001 * g / (abs(g) + 1e-8)).astype(np.float16))


@pytest.mark.parametrize('name', ['LAMB', 'LARS'])
@pytest.mark.parametrize('fused', [False, True])
def test_half_trust_ratio(name, fused):
    # Both the sum of 256**2 unit squares and a single square of 512 exceed FP16.
    kw = dict(tcoef=.5) if name == 'LARS' else {}
    for n, weight, grad in [(256, 1., .01), (2, 512., 1.), (2, 1., 512.), (2, 1., 2.**-14)]:
        p = Tensor(np.full((n, n), weight, np.float16)).realize()
        p.grad = Tensor(np.full((n, n), grad, np.float16)).realize()
        with Context(TRAINING=1):
            opt = getattr(nn.optim, name)([p], lr=.125, weight_decay=0., fused=fused, **kw)
            opt.step()
        # With uniform positive components the update direction cancels in the ratio.
        np.testing.assert_array_equal(p.numpy(), weight * (1 - .125 * kw.get('tcoef', 1.)))


@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_lars_wider_sum_keeps_momentum_dtype(monkeypatch, dtype):
    monkeypatch.setenv('SUM_DTYPE', 'float64')
    p = Tensor(np.full(4, 512, dtype)).realize()
    p.grad = Tensor(np.ones(4, dtype)).realize()
    with Context(TRAINING=1):
        nn.optim.LARS([p], lr=.125, weight_decay=0., tcoef=.5).step()
    np.testing.assert_array_equal(p.numpy(), 480.)


@pytest.mark.parametrize('name', ['Adam', 'AdamW', 'LAMB'])
def test_adam_tiny_epsilon_keeps_zero_gradient_finite(name):
    # Multiplying the smallest normal epsilon by the first correction rounds it to zero.
    p = Tensor([0., 0.]).realize()
    p.grad = Tensor([0., 1.]).realize()
    with Context(TRAINING=1):
        opt = getattr(nn.optim, name)([p], lr=.001, b1=1 - 2.**-24, eps=2.**-126)
        opt.step()
    np.testing.assert_allclose(p.numpy(), [0., -.001], rtol=1e-5)


def test_fused_adam_jit_reads_current_parameters():
    from polygrad import TinyJit
    a, b = Tensor([1.]).realize(), Tensor([10., 20.]).realize()
    opt = nn.optim.Adam([a, b], lr=0.1, fused=True)

    @TinyJit
    def step(g):
        a.grad, b.grad = g[:1], g[1:]
        return opt.schedule_step()

    with Context(TRAINING=1):
        for i in range(1, 6):
            step(Tensor([1., -1., 1.]))
            np.testing.assert_allclose([a.item(), *b.tolist()], [1-i*.1, 10+i*.1, 20-i*.1], rtol=2e-5)
