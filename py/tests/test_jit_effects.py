"""State that must be replayed even when a step only returns its loss."""
import numpy as np
import pytest

from polygrad import Context, Jit, Tensor
from polygrad.jit import JitError


def test_jit_indexed_write_after_assign():
    @Jit
    def step(t):
        t += 1
        t[0] = 5
        return t

    for i in range(4):
        t = Tensor([float(i)] * 3).realize()
        out = step(t)
        expected = [5, i + 1, i + 1]
        assert t.tolist() == expected
        assert out.tolist() == expected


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


def assert_omitted(t):
    with pytest.raises(RuntimeError, match='gradient was omitted'):
        _ = t.grad


@pytest.mark.parametrize('square', [False, True])
@pytest.mark.parametrize('read', [False, True])
@pytest.mark.parametrize('param', [True, False])
def test_jit_pending_accumulators(square, read, param):
    a, b = Tensor([1., 2.]).realize(), Tensor([3., 4.]).realize()

    b.is_param_(param)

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
    replacement = w.grad
    step(Tensor([4.]).realize())
    assert old.item() == 6
    assert w.grad.item() == (4 if replace == 'none' else 104)
    if replacement is not None:
        assert w.grad is replacement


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


@pytest.mark.parametrize('operation', ['reset', 'replace', 'inplace'])
def test_jit_pending_gradient_between_steps(operation):
    from polygrad.nn.optim import SGD

    w = Tensor([1.]).realize()
    opt = SGD([w], lr=.125)

    @Jit
    def step(x):
        if operation == 'reset':
            opt.zero_grad()
        loss = (w*x).sum()
        loss.backward()
        if operation == 'replace':
            w.grad = w.grad * .5
        elif operation == 'inplace':
            w.grad *= .5
        w.grad.realize()
        return loss

    with Context(TRAINING=1):
        weight, grad = 1., 0.
        for i in range(1, 6):
            if operation != 'reset' and i % 2:
                opt.zero_grad()
                grad = 0.
            step(Tensor([float(i)]))
            grad = i if operation == 'reset' else (grad + i) * .5
            opt.step()
            weight -= grad * .125
            assert w.item() == weight
            assert w.grad.item() == grad
            if i == 2:
                (w*100.).sum().backward()


@pytest.mark.parametrize('extra', [1, 2])
def test_jit_zero_grad_after_matrix_update(extra):
    from polygrad.nn.optim import SGD

    expected = np.arange(1, 7, dtype='f').reshape(2, 3)
    w = Tensor(expected.copy()).realize()
    opt = SGD([w], lr=.125)

    @Jit
    def step(x):
        loss = (x @ w).square().sum()
        loss.backward()
        opt.step()
        opt.zero_grad()
        return loss

    x = Tensor(np.eye(2, dtype='f')).realize()
    with Context(TRAINING=1):
        for i in range(1, 5):
            step(x)
            expected *= .5 if i == extra + 1 else .75
            np.testing.assert_array_equal(w.numpy(), expected)
            assert w.grad is None
            if i == extra:
                (x @ w).square().sum().backward()


@pytest.mark.parametrize('layout', ['transpose', 'offset'])
@pytest.mark.parametrize('reverse', [False, True])
def test_jit_supplied_gradient_layout(layout, reverse):
    w, u = (Tensor(np.ones((2, 3), dtype='f')).realize() for _ in range(2))

    @Jit
    def step(x):
        loss = ((w+u)*x).sum()
        loss.backward()
        w.assign(w-w.grad).realize()
        return w.grad, w.grad[:1], u.grad

    values = np.arange(6, dtype='f').reshape(2, 3)
    base = Tensor(np.vstack([values, values])).realize()
    view = Tensor(values.T.copy()).realize().transpose() if layout == 'transpose' else base[2:]
    x = Tensor(np.full((2, 3), 3., dtype='f')).realize()
    step(x)
    w.grad = view if reverse else None
    step(x)
    held = Tensor(values.copy()).realize() if reverse else view
    before = w.numpy().copy()
    w.grad, u.grad = held, Tensor.ones(5).contiguous().realize()
    with pytest.raises(JitError):
        step(x)
    assert w.grad is held
    np.testing.assert_array_equal(held.numpy(), values)
    u.grad = None
    w.grad = Tensor([1., 2., 3.]).realize().expand(2, 3)
    with pytest.raises(JitError):
        step(x)
    np.testing.assert_array_equal(w.numpy(), before)
    assert u.grad is None
    w.grad = held
    for i in (1, 2):
        result, row, _ = step(x)
        assert w.grad is held
        np.testing.assert_array_equal(result.numpy(), values + 3*i)
        np.testing.assert_array_equal(held.numpy(), values + 3*i)
    row.assign(row + 7).realize()
    np.testing.assert_array_equal(held.numpy(), values + [[13], [6]])
    np.testing.assert_array_equal(base[:2].numpy(), values)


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


@pytest.mark.parametrize('closed', [False, True])
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('mode', ['none', 'read', 'return', 'seed'])
def test_jit_step_only_retains_requested_input_gradients(closed, manual, mode):
    from polygrad.nn.optim import SGD

    w = Tensor([2.]).realize()
    x, y = Tensor([1.]).realize(), Tensor([3.]).realize()
    opt = SGD([w], lr=.125)
    if mode == 'seed':
        x.grad = Tensor([10.]).realize()

    @Jit
    def step(*args):
        v, target = (x, y) if closed else args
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

    args = () if closed else (x, y)
    with Context(TRAINING=1):
        expected = 10. if mode == 'seed' else 0.
        for i in range(4):
            # Like an ordinary lazy derivative, a batch gradient first read
            # after step() sees the updated weight. A pending manual assign
            # has not run yet when the JIT realizes its results.
            late = not manual and mode in ('return', 'seed')
            expected += 2 - .125*(i + late)
            result = step(*args)
            assert w.item() == 2 - .125*(i+1)
            assert w.grad.item() == 1
            assert_omitted(y)
            if mode == 'none':
                assert_omitted(x)
            else:
                assert x.grad.item() == expected
                if mode == 'return':
                    assert result[1].item() == expected
        held = y.grad = Tensor([11.]).realize()
        step(*args)
        assert w.item() == 1.375 and held.item() == 11.
        assert_omitted(y)
        y.grad = None
        assert y.grad is None


@pytest.mark.parametrize('use', ['read', 'other_optimizer', 'unrequested', 'disposed', 'expired'])
def test_jit_frozen_layer_and_external_gradient(use):
    from polygrad.nn.optim import SGD

    w, y = Tensor([10.]).realize(), Tensor([1.]).realize()
    opt = SGD([w], lr=.125)
    if use == 'read':
        y.is_param_(False)
    else:
        other = SGD([y], lr=.125)
        if use == 'disposed':
            other.dispose()
        if use == 'expired':
            del other

    @Jit
    def step(x):
        opt.zero_grad()
        loss = (x * (2*w + y)).sum()
        loss.backward()
        if use == 'read' and y.grad is not None:
            w.grad = w.grad + y.grad
        elif use == 'other_optimizer':
            y.grad.realize()
        opt.step()
        return loss.realize()

    with Context(TRAINING=1):
        for i in range(1, 5):
            step(Tensor([float(i)]).realize())
        # dL/dw = 2*x. Reading the other accumulator adds 1, 3, 6, 10.
        assert w.item() == (5. if use == 'read' else 7.5)
        if use in ('disposed', 'expired', 'unrequested'):
            assert_omitted(y)
            if use == 'unrequested':
                with pytest.raises(RuntimeError, match='gradient was omitted'):
                    other.step()
                assert y.item() == 1
        else:
            assert y.grad.item() == 10.
        if use == 'other_optimizer':
            other.step()
            assert y.item() == -.25


def test_jit_only_consults_optimizers_in_its_runtime():
    from polygrad import Runtime
    from polygrad.nn.optim import SGD

    class PrivateParams(list):
        def __iter__(self):
            raise AssertionError('read parameters from another runtime')

    with Runtime(device='CPU') as a, Runtime(device='CPU') as b, Context(TRAINING=1):
        outside = SGD([a.Tensor([1.])])
        outside.params = PrivateParams(outside.params)
        w = b.Tensor([2.]).realize()
        opt = SGD([w], lr=.125)

        @b.jit
        def step(x):
            opt.zero_grad()
            loss = (w*x).sum()
            loss.backward()
            opt.step()
            return loss

        for _ in range(3):
            step(b.Tensor([1.]))
        assert w.item() == 1.625


@pytest.mark.parametrize('sample', [True, False])
@pytest.mark.parametrize('previous', [False, True])
def test_jit_skips_closed_data_derivatives(sample, previous):
    from polygrad import Runtime

    with Runtime(device='CPU') as rt, Context(TRAINING=1, NOOPT=0):
        rng = np.random.default_rng(42)

        def matrix(*shape):
            return rt.Tensor((rng.standard_normal(shape)*.1).astype('f')).realize()

        w = matrix(128, 10)
        data = [matrix(256, 128)] if sample else [matrix(128, 128) for _ in range(4)]
        x = rt.Tensor(rng.integers(0, 256, 32, dtype=np.int32)).realize() if sample else matrix(32, 128)
        opt = rt.nn.optim.SGD([w], lr=.01)

        def forward(v):
            if sample:
                v = data[0][v]
            else:
                for layer in data:
                    v = (v @ layer).tanh()
            return (v @ w).square().mean()

        if previous:
            forward(x).backward()
            assert all(t.grad is not None for t in data)

        @rt.jit
        def step(v):
            opt.zero_grad()
            loss = forward(v)
            loss.backward()
            opt.step()
            return loss.realize()

        step(x)
        step(x)
        weight = w.numpy().copy()
        before = rt.GlobalCounters.kernel_count
        step(x)
        assert rt.GlobalCounters.kernel_count - before == (6 if sample else 12)
        for t in data:
            assert_omitted(t)
        v = x.numpy()
        if sample:
            v = data[0].numpy()[v]
        else:
            for layer in data:
                v = np.tanh(v @ layer.numpy())
        expected = v.T @ ((v @ weight) * (2./320))
        np.testing.assert_allclose(w.grad.numpy(), expected, rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(w.numpy(), weight - .01 * expected, rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize('which,kernels', [('input', 16), ('weight', 9)])
def test_jit_returns_only_requested_gradient_without_update(which, kernels):
    from polygrad import Runtime

    with Runtime(device='CPU') as rt, Context(TRAINING=1, NOOPT=0):
        rng = np.random.default_rng(0)

        def matrix():
            return rt.Tensor((rng.standard_normal((64, 64)) * .2).astype('f')).realize()

        weights = [matrix() for _ in range(8)]

        @rt.jit
        def step(x):
            target = x if which == 'input' else weights[-1]
            target.grad = None
            h = x
            for w in weights:
                h = (h @ w).tanh()
            h.square().mean().backward()
            return target.grad.realize()

        step(matrix())
        step(matrix())
        x = matrix()
        before = rt.GlobalCounters.kernel_count
        result = step(x)
        assert rt.GlobalCounters.kernel_count - before == kernels
        assert_omitted(weights[0])
        activations = [x.numpy()]
        for w in weights:
            activations.append(np.tanh(activations[-1] @ w.numpy()))
        grad = activations[-1] * (2 / activations[-1].size)
        for w, y in reversed(list(zip(weights, activations[1:]))):
            grad = grad * (1 - y*y)
            if which == 'weight':
                grad = activations[-2].T @ grad
                break
            grad = grad @ w.numpy().T
        np.testing.assert_allclose(result.numpy(), grad, rtol=2e-5, atol=1e-6)


def test_jit_read_before_backward_keeps_all_results():
    w, x = Tensor([2.]).realize(), Tensor([3.]).realize()
    w.grad = Tensor([1.]).realize()

    @Jit
    def step(v):
        assert w.grad is not None
        loss = (w*v).sum()
        loss.backward()
        return loss.realize()

    with Context(TRAINING=1):
        for i in range(1, 5):
            step(x)
            assert w.grad.item() == 1 + 3*i
            assert x.grad.item() == 2*i


@pytest.mark.parametrize("m,k,n", [(16, 16, 16), (32, 64, 32), (32, 128, 128)])
@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("contributions", [1, 2])
def test_jit_step_skips_unused_batch_derivatives(m, k, n, previous, contributions):
    from polygrad import Runtime

    # This CPU schedule has a forward matmul, one weight gradient,
    # an update, and the loss reduction. Neither batch VJP should run.
    with Runtime(device='CPU') as rt, Context(TRAINING=1, NOOPT=0):
        rng = np.random.default_rng(42)

        def matrix(rows, cols):
            return rt.Tensor(rng.standard_normal((rows, cols)).astype(np.float32)).realize()

        x, y, w = matrix(m, k), matrix(m, n), matrix(k, n)
        opt = rt.nn.optim.SGD([w], lr=.01)

        if previous:
            (x @ w - y).square().mean().backward()

        @rt.jit
        def step(x, y):
            opt.zero_grad()
            loss = (x @ w - y).square().mean()
            for _ in range(contributions):
                loss.backward()
            opt.step()
            return loss.realize()

        step(x, y)
        step(x, y)
        for x, y in ((x, y), (matrix(m, k), matrix(m, n))):
            weight = w.numpy().copy()
            expected = contributions * (x.numpy().T @ ((x.numpy() @ weight - y.numpy()) * (2. / (m * n))))
            before = rt.GlobalCounters.kernel_count
            step(x, y)
            assert rt.GlobalCounters.kernel_count - before == 4
            np.testing.assert_allclose(w.grad.numpy(), expected, rtol=2e-5, atol=1e-6)
            np.testing.assert_allclose(w.numpy(), weight - .01 * expected, rtol=2e-5, atol=1e-6)
            assert_omitted(x)
            assert_omitted(y)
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


def test_jit_clipping_norm_on_warmup_and_replay():
    from polygrad.nn.optim import SGD

    rng = np.random.default_rng(42)
    weights = rng.standard_normal((3, 2)).astype(np.float32) * .5
    w = Tensor(weights.copy()).realize()
    opt = SGD([w], lr=.5)

    @Jit
    def step(x):
        opt.zero_grad()
        (x @ w).square().mean().backward()
        norm = w.grad.square().sum().sqrt()
        w.grad = w.grad * (.1 / (norm + 1e-6)).minimum(1.)
        opt.step()
        return norm.realize()

    with Context(TRAINING=1):
        for _ in range(4):
            x = rng.standard_normal((4, 3)).astype(np.float32) * .5
            grad = x.T @ (x @ weights) / 4
            norm = np.linalg.norm(grad)
            weights -= .5 * grad * min(.1 / (norm + 1e-6), 1.)
            assert step(Tensor(x)).item() == pytest.approx(norm, rel=2e-5, abs=1e-6)
            np.testing.assert_allclose(w.numpy(), weights, rtol=2e-5, atol=1e-6)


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
    assert step(Tensor([4.])).item() == 7.
    assert w.grad.item() == 4.
    w.grad = Tensor([20.]).realize()
    assert step(Tensor([5.])).item() == 25.
    assert w.grad.item() == 5.
    w.grad = None
    with pytest.raises(JitError):
        step(Tensor([6.]))
    assert w.grad is None


@pytest.mark.parametrize('alternate', ['eager', 'jit'])
def test_frozen_weight_can_change_roles_between_replays(alternate):
    from polygrad.nn.optim import SGD
    a, b = Tensor([2.]).realize(), Tensor([3.]).realize()
    first, second = SGD([a], lr=.125), SGD([b], lr=.125)

    def update(opt, x):
        opt.zero_grad()
        loss = (a*b*x).sum()
        loss.backward()
        opt.step()
        return loss.realize()

    step_a = Jit(lambda x: update(first, x))
    step_b = lambda x: update(second, x)
    if alternate == 'jit':
        step_b = Jit(step_b)

    with Context(TRAINING=1):
        wa, wb = 2., 3.
        for _ in range(5):
            step_a(Tensor([1.]))
            wa -= .125 * wb
            assert a.item() == pytest.approx(wa)
            assert_omitted(b)
            step_b(Tensor([2.]))
            wb -= .25 * wa
            assert b.item() == pytest.approx(wb)
            assert b.grad.item() == pytest.approx(2*wa)
    assert step_a.replay_count == 3


def test_jit_returned_gradients_rebind_views_and_preserve_held_storage():
    w = Tensor([2., 3.]).realize()

    @Jit
    def step(v):
        (w*v).sum().backward()
        return w.grad, w.grad[1:]

    for _ in range(2):
        step(Tensor([1., 2.]))
    old = w.grad
    w.grad = Tensor([20., 30.]).realize()
    full, view = step(Tensor([3., 4.]))
    np.testing.assert_array_equal(old.numpy(), [2., 4.])
    np.testing.assert_array_equal(full.numpy(), [23., 34.])
    np.testing.assert_array_equal(view.numpy(), [34.])
    np.testing.assert_array_equal(w.grad.numpy(), [23., 34.])


def test_late_gradient_read_requires_a_reset_before_reuse():
    from polygrad.nn.optim import SGD
    w, u = Tensor([2.]).realize(), Tensor([1.]).realize()
    opt = SGD([w], lr=.125)

    @Jit
    def step(x):
        opt.zero_grad()
        loss = ((w + u)*x).sum()
        loss.backward()
        opt.step()
        return loss

    with Context(TRAINING=1):
        for i in [1., 2., 3.]:
            step(Tensor([i]))
        u.grad = None
        (u*10).sum().backward()
        held = u.grad.realize()
        step(Tensor([4.]))
        assert w.item() == .75 and held.item() == 10.
        assert_omitted(u)
        u.grad = None
        (u*5).sum().backward()
        assert u.grad.item() == 5.


@pytest.mark.parametrize('outside_step', [False, True])
def test_accumulate_three_then_clear_outside_capture(outside_step):
    from polygrad.nn.optim import SGD
    w = Tensor([2.]).realize()
    opt = SGD([w], lr=.125)

    @Jit
    def step(v):
        loss = (w*v).sum()
        loss.backward()
        if outside_step:
            w.grad.realize()
        else:
            opt.step()
        return loss.realize()

    with Context(TRAINING=1):
        expected = 2.
        for i in range(1, 10):
            if i % 3 == 1:
                opt.zero_grad()
                total = 0
            step(Tensor([float(i)]))
            total += i
            assert w.grad.item() == total
            if outside_step and i % 3 == 0:
                opt.step()
            if not outside_step or i % 3 == 0:
                expected -= .125 * total
            assert w.item() == expected


def test_capture_treats_a_lazy_supplied_accumulator_as_an_input():
    w = Tensor([2.]).realize()

    @Jit
    def step(v):
        (w*v).sum().backward()
        return w.grad

    assert step(Tensor([1.])).item() == 1
    w.grad = Tensor([5.]) * 2.
    assert step(Tensor([2.])).item() == 12
    assert step(Tensor([3.])).item() == 15
    assert w.grad.item() == 15


@pytest.mark.parametrize('outside_step', [False, True])
def test_weight_dependent_gradient_with_external_reset_matches_numpy(outside_step):
    from polygrad.nn.optim import SGD
    rng = np.random.default_rng(3)
    sample = lambda *shape: (rng.standard_normal(shape) * .5).astype('f')
    expected = sample(4, 3)
    w = Tensor(expected.copy()).realize()
    opt = SGD([w], lr=.1)

    @Jit
    def step(v):
        loss = (v @ w).square().mean()
        loss.backward()
        if outside_step:
            w.grad.realize()
        else:
            opt.step()
        return loss.realize()

    with Context(TRAINING=1):
        for i in range(9):
            if i % 3 == 0:
                opt.zero_grad()
                total = 0.
            x = sample(8, 4)
            total = total + x.T @ ((x @ expected) * np.float32(2 / 24))
            step(Tensor(x).realize())
            np.testing.assert_allclose(w.grad.numpy(), total, rtol=2e-5, atol=1e-6)
            if outside_step and i % 3 == 2:
                opt.step()
            if not outside_step or i % 3 == 2:
                expected -= np.float32(.1) * total
            np.testing.assert_allclose(w.numpy(), expected, rtol=2e-5, atol=1e-6)
