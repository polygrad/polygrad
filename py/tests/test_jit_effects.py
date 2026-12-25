"""State that must be replayed even when a step only returns its loss."""
import numpy as np
import pytest

from polygrad import Context, Jit, Tensor
from polygrad.jit import JitError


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


@pytest.mark.parametrize("bitcast", [False, True])
def test_jit_pruning_keeps_independent_recurrence(bitcast):
    state = Tensor([0.]).realize()
    view = state.bitcast('int32') if bitcast else state

    def step(x):
        state.assign(view.bitcast('float32') + 1)
        return x * 2

    call = Jit(step, prune=True)
    for i in range(1, 6):
        assert call(Tensor([float(i)])).item() == 2 * i
        assert state.item() == i
    assert call.replay_count == 3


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


@pytest.mark.parametrize('prune', [False, True])
@pytest.mark.parametrize('expose', [False, True])
def test_counter_without_intermediate_reads(prune, expose):
    count = Tensor([0.]).realize()

    def step(x):
        count.assign(count + 1)
        return (x + 1, count) if expose else x + 1

    jit = Jit(step, prune=prune)
    for i in range(5):
        jit(Tensor([float(i)]))
    assert count.item() == 5
    assert jit.replay_count == 3


def test_replayed_gradient_reset():
    w = Tensor([2.]).realize()

    @Jit
    def step(x):
        w.grad = None
        loss = (w*x).sum()
        loss.backward()
        return loss

    for i in range(1, 6):
        assert step(Tensor([float(i)])).item() == 2*i
        assert w.grad.item() == i


@pytest.mark.parametrize('warmup', [0, 1, 2])
def test_rotating_input_gradients(warmup):
    w = Tensor([4.]).realize()
    batches = [Tensor([float(i)]).realize() for i in range(1, 4)]
    held = {}

    @Jit
    def step(x):
        loss = (x*w).sum()
        loss.backward()
        return loss

    for i in [0]*warmup + [0, 1, 2]*3:
        assert step(batches[i]).item() == 4*(i+1)
        assert batches[i].grad is not None
        assert batches[i].grad is held.setdefault(i, batches[i].grad)
    assert [held[i].item() for i in range(3)] == [12 + 4*warmup, 12, 12]
    assert w.grad.item() == 18 + warmup


@pytest.mark.parametrize('load', [False, True])
def test_replacing_storage_recaptures_only_its_users(load):
    from polygrad.nn.state import load_state_dict

    class Model:
        pass

    model = Model()
    x = Tensor([1., 1.]).realize()
    model.weight = Tensor([1., 2.]).realize()
    call = Jit(lambda t: (t*model.weight).sum())
    other = Jit(lambda t: t + 1)
    for _ in range(3):
        assert call(x).item() == 3
        other(x)
    new = Tensor([10., 20.]).realize()
    if load:
        load_state_dict(model, {'weight': new}, verbose=False)
    else:
        model.weight.replace(new)
    for _ in range(3):
        assert call(x).item() == 30
        other(x)
    assert other.replay_count == 4


@pytest.mark.parametrize('clear', [True, False])
def test_input_gradients_publish_on_success(clear):
    @Jit
    def step(x):
        if clear:
            x.grad = None
        loss = x.square().sum()
        loss.backward()
        return loss

    x = Tensor([2.]).realize()
    assert step(x).item() == 4
    first = x.grad
    assert step(x).item() == 4
    y = Tensor([3.]).realize()
    assert step(y).item() == 9
    assert y.grad.item() == 6
    assert step(x).item() == 4
    assert x.grad.item() == (4 if clear else 12)
    assert first.item() == (4 if clear else 12)
    invalid = Tensor([3., 4.]).realize()
    with pytest.raises(JitError, match='mismatch'):
        step(invalid)
    assert invalid.grad is None


def test_reload_linear_with_fused_initializer():
    from polygrad import nn

    layer = nn.Linear(2, 1, bias=False)
    x = Tensor([[1., 1.]]).realize()
    step = Jit(lambda v: layer(v).realize())
    for _ in range(3):
        step(x)
    nn.state.load_state_dict(layer, {'weight': Tensor([[10., 20.]])}, verbose=False)
    assert [step(x).item() for _ in range(3)] == [30., 30., 30.]


def test_zero_grad_on_explicit_weight():
    from polygrad.nn.optim import SGD

    w = Tensor([2.]).realize()
    opt = SGD([w], lr=.125)

    @Jit
    def step(weight, batch):
        opt.zero_grad()
        loss = (weight * batch).sum()
        loss.backward()
        opt.step()
        return loss

    with Context(TRAINING=1):
        for i in range(1, 5):
            step(w, Tensor([float(i)]))
            assert w.grad.item() == i
            assert w.item() == 2 - .125 * (i * (i + 1) / 2)
    assert step.replay_count == 2


def test_zero_grad_after_update():
    from polygrad.nn.optim import SGD

    w = Tensor([2.]).realize()
    opt = SGD([w], lr=.125)

    @Jit
    def step(x):
        loss = (w*x).sum()
        loss.backward()
        opt.step()
        opt.zero_grad()
        return loss

    with Context(TRAINING=1):
        for i in range(1, 5):
            step(Tensor([float(i)]))
            assert w.grad is None
            assert w.item() == 2 - .125 * (i * (i + 1) / 2)
    assert step.replay_count == 2


def test_clear_input_after_backward():
    @Jit
    def step(x):
        loss = x.square().sum()
        loss.backward()
        x.grad = None
        return loss

    x = Tensor([2.]).realize()
    for _ in range(3):
        assert step(x).item() == 4
        assert x.grad is None
    y = Tensor([3.]).realize()
    held = y.grad = Tensor([10.]).realize()
    assert step(y).item() == 9
    assert y.grad is None and held.item() == 16


@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('mode', ['none', 'read', 'return', 'seed'])
def test_jit_step_only_retains_requested_input_gradients(manual, mode):
    from polygrad.nn.optim import SGD

    w = Tensor([2.]).realize()
    x, y = Tensor([1.]).realize(), Tensor([3.]).realize()
    opt = SGD([w], lr=.125)
    if mode == 'seed':
        x.grad = Tensor([10.]).realize()

    @Jit
    def step(v, target):
        opt.zero_grad()
        loss = (w * v + target).sum()
        loss.backward()
        if mode == 'read':
            v.grad.realize()
        if manual:
            w.assign(w - .125 * w.grad)
        else:
            opt.step()
        return (loss, v.grad) if mode == 'return' else loss

    with Context(TRAINING=1):
        expected = 10. if mode == 'seed' else 0.
        for i in range(4):
            # Like an ordinary lazy derivative, a batch gradient first read
            # after step() sees the updated weight. A pending manual assign
            # has not run yet when the JIT realizes its results.
            late = not manual and mode in ('return', 'seed')
            expected += 2 - .125*(i + late)
            result = step(x, y)
            assert w.item() == 2 - .125*(i+1)
            assert w.grad.item() == 1
            assert y.grad is None
            if mode == 'none':
                assert x.grad is None
            else:
                assert x.grad.item() == expected
                if mode == 'return':
                    assert result[1].item() == expected
        # A new accumulator cannot silently become an unbound batch slot.
        y.grad = Tensor([11.]).realize()
        with pytest.raises(JitError, match='gradient'):
            step(x, y)
        assert w.item() == 1.5 and y.grad.item() == 11.


@pytest.mark.parametrize("m,k,n", [(16, 16, 16), (32, 64, 32), (32, 128, 128)])
def test_jit_step_skips_unused_batch_derivatives(m, k, n):
    from polygrad import Runtime

    # This CPU schedule has a forward matmul, one weight gradient,
    # an update, and the loss reduction. Neither batch VJP should run.
    with Runtime(device='CPU') as rt, Context(TRAINING=1, NOOPT=0):
        rng = np.random.default_rng(42)

        def matrix(rows, cols):
            return rt.Tensor(rng.standard_normal((rows, cols)).astype(np.float32)).realize()

        x, y, w = matrix(m, k), matrix(m, n), matrix(k, n)
        opt = rt.nn.optim.SGD([w], lr=.01)

        @rt.jit
        def step(x, y):
            opt.zero_grad()
            loss = (x @ w - y).square().mean()
            loss.backward()
            opt.step()
            return loss.realize()

        step(x, y)
        step(x, y)
        for x, y in ((x, y), (matrix(m, k), matrix(m, n))):
            weight = w.numpy().copy()
            expected = x.numpy().T @ ((x.numpy() @ weight - y.numpy()) * (2. / (m * n)))
            before = rt.GlobalCounters.kernel_count
            step(x, y)
            assert rt.GlobalCounters.kernel_count - before == 4
            np.testing.assert_allclose(w.grad.numpy(), expected, rtol=2e-5, atol=1e-6)
            np.testing.assert_allclose(w.numpy(), weight - .01 * expected, rtol=2e-5, atol=1e-6)
            assert x.grad is y.grad is None
            root = w.grad.uop_physical
            while root.op_name == 'RESHAPE':
                root = root.src[0]
            assert root.op_name == 'BUFFER'


@pytest.mark.parametrize('scale', [1., .5])
def test_shared_training_steps_publish_their_final_gradient(scale):
    from polygrad.nn.optim import SGD

    w = Tensor([4.]).realize()
    opt = SGD([w], lr=.125)

    def update(x):
        opt.zero_grad()
        loss = (w*x).sum()
        loss.backward()
        if scale != 1.:
            w.grad = w.grad * scale
        opt.step()
        return loss

    full, last = Jit(update), Jit(update)
    expected = 4.
    with Context(TRAINING=1):
        for i in range(1, 5):
            for step, batch in [(full, [float(i), 2.]), (last, [float(i)])]:
                step(Tensor(batch))
                expected -= .125 * scale * sum(batch)
                assert w.item() == expected
                assert w.grad.item() == scale * sum(batch)
        # Rejected input signatures must not attach another step's output.
        held = w.grad
        with pytest.raises(JitError):
            full(Tensor([9., 8., 7.]))
        assert w.grad is held and w.item() == expected


def test_clipped_gradient_is_the_replayed_output():
    from polygrad.nn.optim import SGD

    w = Tensor([3., 1.]).realize()
    opt = SGD([w], lr=.125)

    @Jit
    def step(x):
        opt.zero_grad()
        loss = (w*x).sum()
        loss.backward()
        w.grad = w.grad.clamp(-2, 2)
        opt.step()
        return loss

    with Context(TRAINING=1):
        expected = np.array([3., 1.])
        for batch in ([4., 1.], [-1., -4.], [6., -1.], [1., 3.]):
            step(Tensor(batch))
            grad = np.clip(batch, -2, 2)
            expected -= .125 * grad
            np.testing.assert_array_equal(w.grad.numpy(), grad)
            np.testing.assert_array_equal(w.numpy(), expected)


def test_gradient_read_before_reset_is_still_an_input():
    w = Tensor([2.]).realize()
    w.grad = Tensor([1.]).realize()

    @Jit
    def step(x):
        before = w.grad
        w.grad = None
        loss = (w*x).sum()
        loss.backward()
        return before + x

    assert step(Tensor([2.])).item() == 3.
    assert step(Tensor([3.])).item() == 5.
    with pytest.raises(JitError, match='gradient'):
        step(Tensor([4.]))
    assert w.grad.item() == 3.
