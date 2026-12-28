"""Pinned tinygrad-compatible value-producing ``function`` tests."""

import numpy as np
import pytest

from polygrad import Tensor, TinyJit, UOp, dtypes, function
from polygrad.uop.ops import KernelInfo


def _op_counts(*roots):
    seen, counts, stack = set(), {}, [root.uop for root in roots]
    while stack:
        node = stack.pop()
        if node.raw in seen:
            continue
        seen.add(node.raw)
        counts[node.op_name] = counts.get(node.op_name, 0) + 1
        stack.extend(node.src)
    return counts


def _reachable(root, target):
    seen, stack = set(), [root]
    while stack:
        node = stack.pop()
        if node.raw in seen:
            continue
        if node.raw == target.raw:
            return True
        seen.add(node.raw)
        stack.extend(node.src)
    return False


def test_function_snapshots_explicit_inputs_before_state_mutation():
    # Tinygrad 2026-08-22/a9069c177a9d function.py:43-46 snapshots call_uops
    # before body execution, so assign() cannot retarget the captured slot.
    class Stateful:
        def __init__(self):
            self.state = Tensor([1.0], device='CPU')

        @function
        def __call__(self, x):
            self.state.assign(self.state + 1.0)
            return x + 2.0

    model = Stateful()
    before = model.state.uop
    out = model(Tensor([3.0], device='CPU'))
    after = model.state.uop
    assert _reachable(out.uop, before)
    assert not _reachable(out.uop, after)


def test_function_explicit_forward_has_pinned_value_topology():
    # Pinned tinygrad/function.py:39-94 and uop/ops.py:1083-1092 build one
    # TUPLE/FUNCTION and one GETTUPLE selector around ordered PARAM inputs.
    @function
    def explicit(a, b):
        return (a + b).relu()

    a = Tensor([[-1.0, 2.0], [3.0, -4.0]]).realize()
    b = Tensor([[0.5, 1.0], [-2.0, 6.0]]).realize()
    out = explicit(a, b)
    np.testing.assert_array_equal(out.numpy(), [[0.0, 3.0], [1.0, 2.0]])
    counts = _op_counts(out)
    assert counts['FUNCTION'] == counts['TUPLE'] == counts['GETTUPLE'] == 1
    assert counts['PARAM'] == 2


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("values", [(2,), (2, 3)])
@pytest.mark.parametrize("forward", [False, True])
@pytest.mark.parametrize("backward", [False, True])
def test_function_gradient_with_bound_variables(captured, values, forward, backward):
    variables = [Tensor(UOp.variable(name, 1, 6).bind(v)).cast(dtypes.float32)
                 for name, v in zip(("b", "a"), values)]
    x = Tensor([1., 3.]).realize()

    @function(precompile=forward, precompile_backward=backward)
    def scale(p, *args):
        first, *rest = variables if captured else args
        return p * first - p * rest[0] if rest else p * first

    y = scale(x) if captured else scale(x, *variables)
    dx, = y.sum().gradient(x)
    factor = values[0] - sum(values[1:])
    np.testing.assert_array_equal(y.numpy(), [factor, 3 * factor])
    np.testing.assert_array_equal(dx.numpy(), [factor, factor])


def test_function_tuple_outputs_share_one_function_and_backward():
    # Pinned mixin/gradient.py:18-47 accumulates selector gradients into one
    # TUPLE and emits one backward FUNCTION for the needed input PARAMs.
    @function
    def pair(a):
        return a + 1.0, a * 2.0

    x = Tensor([3.0, 4.0]).realize()
    first, second = pair(x)
    assert first.uop.src[0].raw == second.uop.src[0].raw
    counts = _op_counts(first, second)
    assert counts['FUNCTION'] == 1
    assert counts['TUPLE'] == 1
    assert counts['GETTUPLE'] == 2
    loss = (first.square().sum() + second.square().sum()).backward()
    assert loss.item() == 141.0
    np.testing.assert_array_equal(x.grad.numpy(), [32.0, 42.0])
    assert _op_counts(x.grad)['FUNCTION'] == 2


def test_function_bound_state_backward_matches_pinned_values():
    class Affine:
        def __init__(self):
            self.weight = Tensor([[2.0, -1.0], [0.5, 3.0]]).realize()
            self.bias = Tensor([0.25, -0.5]).realize()

        @function
        def __call__(self, x):
            return x @ self.weight + self.bias

    model = Affine()
    x = Tensor([[1.0, 2.0], [-3.0, 0.5]]).realize()
    out = model(x)
    np.testing.assert_array_equal(out.numpy(), [[3.25, 4.5], [-5.5, 4.0]])
    loss = out.square().mean().backward()
    assert loss.item() == 19.265625
    np.testing.assert_array_equal(x.grad.numpy(), [[1.0, 7.5625], [-7.5, 4.625]])
    np.testing.assert_array_equal(
        model.weight.grad.numpy(), [[9.875, -3.75], [1.875, 5.5]])
    np.testing.assert_array_equal(model.bias.grad.numpy(), [-1.125, 4.25])


def test_function_implicit_capture_is_explicitly_gated():
    closure = Tensor([10.0, 20.0]).realize()

    @function
    def rejected(a):
        return a + closure

    with pytest.raises(RuntimeError, match='implicit buffer'):
        rejected(Tensor([1.0, 2.0]).realize())

    @function(allow_implicit=True)
    def accepted(a):
        return a + closure

    np.testing.assert_array_equal(
        accepted(Tensor([1.0, 2.0]).realize()).numpy(), [11.0, 22.0])


@pytest.mark.parametrize("precompile", [False, True])
def test_implicit_symbolic_assign_runs_once(precompile):
    weight = Tensor([1., 2., 3.]).realize()
    weight.assign(weight + Tensor(UOp.variable("n", 1, 4).bind(2)))

    @function(allow_implicit=True, precompile=precompile)
    def add(x):
        return x + weight

    x = Tensor([10., 20., 30.]).realize()
    a, b = add(x), add(x * 2)
    a.realize(b)
    np.testing.assert_array_equal(a.numpy(), [13., 24., 35.])
    np.testing.assert_array_equal(b.numpy(), [23., 44., 65.])
    np.testing.assert_array_equal(add(x).numpy(), [13., 24., 35.])
    np.testing.assert_array_equal(weight.numpy(), [3., 4., 5.])


def test_implicit_pending_values_are_not_raw_buffers():
    a = Tensor([1, 2, 3])
    a += 1
    c = Tensor([2, 2, 2]).contiguous()
    add = function(lambda b: a + b + c)
    np.testing.assert_array_equal(add(Tensor([10, 20, 30]).realize()).numpy(), [14, 25, 36])


def test_precompiled_view_needs_only_a_physical_root():
    from polygrad import Runtime, dtypes
    with Runtime(device="CPU", logical="never") as rt:
        @function(precompile=True)
        def gray(x):
            return x ^ (x >> 1)

        x = rt.Tensor(list(range(20)), dtype=dtypes.uint8).realize()
        assert gray(x[4:]).tolist() == [i ^ (i >> 1) for i in range(4, 20)]


def test_function_precompile_executes_through_opaque_output_call():
    # Pinned callify.py:101-142 allocates explicit output buffers, rewrites the
    # TUPLE body to STORE into output PARAMs, and turns FUNCTION into an opaque
    # CALL. The public pre-call graph remains the pinned FUNCTION surface.
    weight = Tensor([3.0, 4.0])

    @function(precompile=True, allow_implicit=True)
    def add_weight(x):
        return (x + weight).relu()

    out = add_weight(Tensor([1.0, -3.0]))
    counts = _op_counts(out)
    assert counts['FUNCTION'] == counts['TUPLE'] == counts['GETTUPLE'] == 1
    assert counts['PARAM'] == 2
    np.testing.assert_array_equal(out.numpy(), [4.0, 1.0])


@pytest.mark.parametrize('precompile', [False, True])
@pytest.mark.parametrize('together', [False, True])
def test_repeated_calls_keep_independent_results(precompile, together):
    @function(precompile=precompile)
    def twice(x):
        return x * 2

    x = Tensor([1., 2.]).realize()
    a, b = twice(x), twice(x)
    if together:
        a.realize(b)
    else:
        a.realize()
        b.realize()
    a.assign(a + 10).realize()
    np.testing.assert_array_equal(a.numpy(), [12., 14.])
    np.testing.assert_array_equal(b.numpy(), [2., 4.])
    np.testing.assert_array_equal(x.numpy(), [1., 2.])


def test_repeated_precompiled_outputs_stay_independent_on_replay():
    @function(precompile=True)
    def twice(x):
        return x * 2

    @TinyJit
    def step(x):
        a, b = twice(x), twice(x)
        return a.realize(b), b

    for n in range(1, 5):
        a, b = step(Tensor([float(n)]).realize())
        if n % 2:
            a, b = b, a
        a.assign(a + 10).realize()
        np.testing.assert_array_equal(a.numpy(), [2 * n + 10])
        np.testing.assert_array_equal(b.numpy(), [2 * n])
    assert step.replay_count == 2


def test_function_precompile_executes_multiple_outputs_in_dependency_order():
    # Pinned schedule/__init__.py:21-68 emits one shared creation COPY before
    # both kernels, and callify.py:101-142 binds the two explicit outputs.
    @function(precompile=True)
    def pair(x):
        return x + 1.0, x * 2.0

    first, second = pair(Tensor([2.0, 3.0]))
    counts = _op_counts(first, second)
    assert counts['FUNCTION'] == counts['TUPLE'] == 1
    assert counts['GETTUPLE'] == 2
    np.testing.assert_array_equal(first.numpy(), [3.0, 4.0])
    first.assign(first + 5).realize()
    np.testing.assert_array_equal(second.numpy(), [4.0, 6.0])
    np.testing.assert_array_equal(first.numpy(), [8.0, 9.0])


def test_precompiled_prediction_read_keeps_loss_differentiable():
    @function(precompile=True)
    def model(w, x, y):
        prediction = x @ w
        return prediction, (prediction - y).square().mean()

    x = Tensor([[1., 2.], [3., 4.], [5., 6.]]).realize()
    y = Tensor([[1.], [2.], [3.]]).realize()
    w = Tensor([[.1], [.2]]).realize().is_param_(True)
    pred, loss = model(w, x, y)
    np.testing.assert_allclose(pred.numpy(), [[.5], [1.1], [1.7]], rtol=1e-6)
    loss.backward()
    assert w.grad is not None
    np.testing.assert_allclose(w.grad.numpy(), [[-19.4 / 3], [-24.8 / 3]], rtol=1e-6)


def test_precompiled_unread_output_remains_lazy():
    @function(precompile=True)
    def pair(x):
        return x + 3, x * 2

    x = Tensor([1., 2.]).realize()
    a, b = pair(x)
    a.realize()
    x.assign(x * 10).realize()
    np.testing.assert_array_equal(b.numpy(), [20., 40.])
    np.testing.assert_array_equal(a.numpy(), [4., 5.])


@pytest.mark.parametrize("outer_precompile", [False, True])
def test_nested_function_uses_each_precompiled_output(outer_precompile):
    @function(precompile=True)
    def pair(x):
        return x + 3, x * 2

    @function(precompile=outer_precompile)
    def combine(x):
        a, b = pair(x)
        return a * b, b - 1

    x = Tensor([1., 2.]).realize()
    a, b = combine(x)
    np.testing.assert_array_equal(a.numpy(), [8., 20.])
    a.assign(Tensor([9., 10.])).realize()
    np.testing.assert_array_equal(b.numpy(), [1., 3.])
    np.testing.assert_array_equal(a.numpy(), [9., 10.])


@pytest.mark.parametrize("precompile", [False, True])
def test_function_svd(precompile):
    @function(precompile=precompile)
    def decompose(x):
        u, s, vh = x.svd()
        return s, (u[:, :2] * s) @ vh

    data = np.array([[3., 1.], [1., 2.], [0., 1.]], dtype=np.float32)
    s, rebuilt = decompose(Tensor(data).realize())
    s.realize(rebuilt)
    np.testing.assert_allclose(s.numpy(), np.linalg.svd(data, compute_uv=False), rtol=1e-5)
    np.testing.assert_allclose(rebuilt.numpy(), data, atol=1e-5)


def test_function_nested_precompile_flattens_recursive_linear_calls():
    # Current tinygrad schedule/__init__.py:100-114,181-188 recursively
    # resolves CALL(LINEAR, ...) and flattens the resulting schedule.
    @function(precompile=True)
    def twice(x):
        return x * 2.0

    out = twice(twice(Tensor([1.0, 2.0, 3.0]))) + 1.0
    np.testing.assert_array_equal(out.numpy(), [5.0, 9.0, 13.0])


def test_function_precompile_backward_flag_does_not_change_forward():
    # Pinned function.py:31-79 carries precompile_backward independently of
    # the forward precompile flag.
    @function(precompile_backward=True)
    def doubled(x):
        return x * 2.0

    np.testing.assert_array_equal(doubled(Tensor([2.0, 3.0])).numpy(), [4.0, 6.0])


@pytest.mark.parametrize("forward", [False, True])
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("shape", [(2,), (2, 2)])
def test_function_precompile_gradients(forward, backward, shape):
    # Pinned mixin/gradient.py:23-47 may reuse materialized forward outputs.
    # The unused third output has no upstream gradient or backward argument.
    @function(precompile=forward, precompile_backward=backward)
    def pair(x):
        return x.exp(), x * x, x + 1

    a = np.resize(np.array([0.25, 0.875], dtype=np.float32), shape)
    x = Tensor(a).realize()
    p, q, _ = pair(x)
    grad, = (p + q).sum().gradient(x)
    second, = grad.sum().gradient(x)
    Tensor.realize(p, q, grad, second)
    np.testing.assert_allclose(grad.numpy(), np.exp(a) + 2 * a, rtol=1e-6)
    np.testing.assert_allclose(second.numpy(), np.exp(a) + 2, rtol=1e-6)


def test_function_keeps_distinct_implicit_occurrences_over_one_buffer():
    # function.py:pm_ctx binds each STAGE occurrence backed by external
    # storage. Two views of one buffer occupy two ordered PARAM slots.
    base = Tensor([1.0, 2.0, 3.0, 4.0]).realize()
    left, right = base[:2].contiguous(), base[2:].contiguous()

    @function(allow_implicit=True)
    def add_views(x):
        return x + left + right

    out = add_views(Tensor([10.0, 20.0]).realize())
    fn = out.uop.src[0]
    assert fn.op_name == 'FUNCTION'
    assert [u.op_name for u in fn.src[1:]] == [
        'BUFFER', 'STAGE', 'STAGE',
    ]
    np.testing.assert_array_equal(out.numpy(), [14.0, 26.0])


def test_function_rejects_unimplemented_custom_gradient():
    with pytest.raises(NotImplementedError, match='grad_fxn callbacks'):
        function(lambda x: x, grad_fxn=lambda *_: None)


@pytest.mark.parametrize('precompile', [False, True])
def test_equal_call_results_are_distinct_gradient_targets(precompile):
    twice = function(lambda x: x * 2, precompile=precompile)
    x = Tensor([1., 2.]).realize()
    a, b = twice(x), twice(x)
    for result, value in zip((a + 3 * b).sum().gradient(a, b, x), (1, 3, 8)):
        np.testing.assert_array_equal(result.numpy(), [value, value])
    np.testing.assert_array_equal((a + 3 * a).sum().gradient(a)[0].numpy(), [4, 4])


def test_custom_kernel_stops_at_discrete_or_detached_input():
    def kernel(out, a):
        return out[0].store(a[0].cast(out.dtype)).sink(arg=KernelInfo(name="copy"))

    x = Tensor([3.5])
    for v in (x < 4, x.int(), x.detach()):
        y = Tensor.empty(1).custom_kernel(v.contiguous(), fxn=kernel)[0]
        np.testing.assert_array_equal((y + x).sum().gradient(x)[0].numpy(), [1.])


@pytest.mark.parametrize('precompile', [False, True])
@pytest.mark.parametrize('n', [1, 2])
def test_function_custom_kernel_gradients(precompile, n):
    def kernel(*args):
        *outputs, x = args
        i = UOp.range(x.shape[0], 0)
        return UOp.group(*(o[i].store(x[i] * float(k + 2)) for k, o in enumerate(outputs))).end(i).sink(
            arg=KernelInfo(name='scale'))

    def grad(*grads, call=None):
        if call is None:
            grads = grads[:-1]
        dx = sum(Tensor(g) * float(k + 2) for k, g in enumerate(grads))
        return (None,) * n + (dx.uop,)

    @function(precompile=precompile, precompile_backward=True)
    def scale(x):
        outs = [Tensor.invalids(*x.shape, dtype=x.dtype) for _ in range(n)]
        return tuple(Tensor.custom_kernel(*outs, x, fxn=kernel, grad_fxn=grad)[:n])

    x = Tensor([1., 2., 3.]).realize()
    outs = scale(x)
    dx, = sum(out.sum() for out in outs).gradient(x)
    np.testing.assert_array_equal(dx.numpy(), [2 if n == 1 else 5] * 3)
    for k, out in enumerate(outs):
        np.testing.assert_array_equal(out.numpy(), np.arange(1, 4) * (k + 2))


@pytest.mark.parametrize('precompile', [False, True])
@pytest.mark.parametrize('realize', [False, True])
def test_custom_kernel_writes_caller_storage_but_keeps_local_storage_private(precompile, realize):
    def write(out, src):
        i = UOp.range(src.shape[0], 0)
        return out[i].store(src[i] * 2.).end(i).sink(arg=KernelInfo(name='write'))

    state = Tensor.empty(3)
    if realize:
        state.realize()

    @function(precompile=precompile, allow_implicit=True)
    def update(x):
        return Tensor.custom_kernel(state, x, fxn=write)[0]

    @function(precompile=precompile)
    def local(x):
        return Tensor.custom_kernel(Tensor.empty_like(x), x, fxn=write)[0]

    a, b = Tensor([1., 2., 3.]).realize(), Tensor([3., 4., 5.]).realize()
    update(a).realize()
    np.testing.assert_array_equal(state.numpy(), [2, 4, 6])
    lhs, rhs = local(a), local(b)
    Tensor.realize(lhs, rhs)
    np.testing.assert_array_equal(lhs.numpy(), [2, 4, 6])
    np.testing.assert_array_equal(rhs.numpy(), [6, 8, 10])
    update(b).realize()
    np.testing.assert_array_equal(state.numpy(), [6, 8, 10])


def test_nested_function_jit_rebinds_uop_arguments():
    @function(precompile=True)
    def inner(x, left, right):
        return x * Tensor(left) + Tensor(right)

    @function(precompile=True)
    def outer(x, left, right):
        return x * Tensor(left) + inner(x, right, left)

    step = TinyJit(lambda x, a, b: outer(x, a, b).realize())
    x = Tensor([1, 2, 3]).realize()
    a = UOp.variable('p1', 1, 8, dtype=dtypes.int32)
    b = UOp.variable('other', 1, 8, dtype=dtypes.int32)
    for left, right in ((2, 3), (5, 1), (3, 4), (1, 2)):
        result = step(x, a.bind(left), b.bind(right))
        assert result.tolist() == [i * (left + right) + left for i in (1, 2, 3)]
    assert step.replay_count == 2
