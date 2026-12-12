"""Public linalg interfaces and independent CPU references for Polygrad extensions."""
import inspect
import numpy as np
import pytest

import polygrad as pg
from polygrad import Tensor, linalg as la


def _roots(output):
    return [(v.uop_physical.raw, v.uop_logical.raw if v.uop_logical is not None else None)
            for v in (output if isinstance(output, tuple) else (output,))]


@pytest.mark.parametrize('policy', ['never', 'always', 'until_realize'])
def test_functional_linalg_graphs(policy):
    assert pg.optim is pg.nn.optim
    with pg.Runtime(logical=policy) as rt:
        assert rt.optim is rt.nn.optim
        x, b = rt.Tensor([[4., 1.], [1., 3.]]), rt.Tensor([2., 3.])
        args = {k: (b,) for k in ('solve', 'solve_triangular', 'triangular_solve', 'cholesky_solve', 'lstsq')}
        args.update(newton_schulz=(2, (1.5, -.5)), svd=(False,), qr=('r',),
                    vector_norm=(3, -1, True), matrix_norm=('nuc',), norm=(1,), cond=(-2,))
        assert set(vars(rt.linalg)) == set(la.__all__)
        before = rt.stats()['launch_count']
        for name in la.__all__:
            method = getattr(x, name)
            functional = getattr(la, name)
            def signature(f):
                return [(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values()]
            assert signature(method) == signature(functional)[1:]
            expected = method(*args.get(name, ()))
            for namespace in (la, rt.linalg):
                actual = getattr(namespace, name)(x, *args.get(name, ()))
                assert _roots(actual) == _roots(expected), name
                assert all((logical is None) == (policy == 'never') for _, logical in _roots(actual))
        assert rt.stats()['launch_count'] == before


def test_functional_linalg_ownership():
    with pg.Runtime() as a, pg.Runtime() as b:
        x = a.Tensor.eye(2)
        y = b.Tensor.eye(2)
        with pytest.raises(TypeError):
            la.det(np.eye(2))
        with pytest.raises(ValueError, match='Runtime'):
            a.linalg.det(y)
        for solve in (a.linalg.solve, la.lstsq, la.solve_triangular, la.cholesky_solve):
            with pytest.raises(ValueError, match='context'):
                solve(x, y)
    for namespace in (la, a.linalg):
        with pytest.raises(RuntimeError, match='disposed'):
            namespace.det(x)


@pytest.mark.parametrize('m,n', [(1, 1), (3, 5), (5, 3), (4, 4), (0, 3), (3, 0), (0, 0)])
def test_lu_rectangular_and_rank_deficient(m, n):
    a = np.random.default_rng(m + n).normal(size=(2, 2, m, n))
    if m and n:
        a[0, 0, :, 0] = 0
        a[0, 1] = 0
        a[1, 0, :, 0] = (-1.) ** np.arange(m)  # tied absolute values
    factors = la.lu(Tensor(a))
    Tensor.realize(*factors)
    p, lower, upper = [v.numpy() for v in factors]
    k = min(m, n)
    assert p.shape == (2, 2, m, m)
    assert lower.shape == (2, 2, m, k)
    assert upper.shape == (2, 2, k, n)
    np.testing.assert_array_equal(np.tril(lower), lower)
    np.testing.assert_array_equal(np.triu(upper), upper)
    np.testing.assert_array_equal(lower.diagonal(axis1=-2, axis2=-1), 1)
    np.testing.assert_array_equal(p @ p.swapaxes(-2, -1), np.broadcast_to(np.eye(m), p.shape))
    if k:
        assert p[1, 0, 0, 0] == 1
    np.testing.assert_allclose(p @ lower @ upper, a, rtol=2e-12, atol=2e-12)
    if m == n:
        np.testing.assert_allclose(la.det(Tensor(a)).numpy(), np.linalg.det(a), rtol=2e-12, atol=2e-12)
        for value, expected in zip(la.slogdet(Tensor(a)), np.linalg.slogdet(a)):
            np.testing.assert_allclose(value.numpy(), expected, rtol=2e-12, atol=2e-12)


def test_determinant_range_and_pivot_sign():
    a = np.stack([np.diag(d) for d in (
        [1e180, 1e180, 1e-180, -1e-180], [1e-180, 1e-180, 1e180, 1e180],
        [0., 1e180, 1e180, 1.], [1e180] * 4, [1e-180] * 4)])
    x = Tensor(a)
    for value, expected in zip(la.slogdet(x), np.linalg.slogdet(a)):
        np.testing.assert_allclose(value.numpy(), expected, atol=1e-11, rtol=1e-12)
    np.testing.assert_allclose(la.det(x).numpy(), [-1, 1, 0, np.inf, 0], atol=1e-11, rtol=1e-12)


def test_inverse_and_pivoted_broadcast_solve():
    a = np.array([[[0., -3., 1.], [2., 0., 1.], [3., 1., 0.]],
                  [[4., 1., 1.], [1., 0., 2.], [2., 2., 3.]]])
    b = np.array([[1., 3.], [2., 1.], [4., 6.]])
    x = Tensor(a)
    np.testing.assert_allclose(la.inv(x).numpy(), np.linalg.inv(a), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(la.solve(x, Tensor(b)).numpy(), np.linalg.solve(a, b), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('ord', [0, 1, 2, -2, .5, 3, -.5, np.inf, -np.inf])
def test_vector_norm_range(ord):
    scales = np.array([1., 1e180, 1e-180, 1.])
    unit = np.array([[3., -4., 1.], [1., 2., 8.], [-1., 2., 3.], [0., 0., 0.]])
    x = Tensor(unit * scales[:, None])
    with np.errstate(divide='ignore'):
        ref = np.linalg.norm(unit, ord=ord, axis=-1, keepdims=True)
    actual = la.vector_norm(x, ord, dim=-1, keepdim=True).numpy()
    if ord != 0:
        actual = actual / scales[:, None]
    np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=0)
    if ord in (2, -2, np.inf, -np.inf):
        y = Tensor(np.array([[np.inf, 0.], [2., np.nan], [np.nan, 2.]]))
        np.testing.assert_equal(la.vector_norm(y, ord, dim=1).numpy(), [np.inf if ord > 0 else 0., np.nan, np.nan])


@pytest.mark.parametrize('ord', [1, -1, 2, -2, np.inf, -np.inf, 'fro', 'nuc'])
def test_matrix_norm_and_condition_number(ord):
    a = np.random.default_rng(42).standard_normal((2, 3, 4))
    x = Tensor(a)
    np.testing.assert_allclose(la.norm(x, ord, dim=(2, 0), keepdim=True).numpy(),
                               np.linalg.norm(a, ord, axis=(2, 0), keepdims=True), rtol=1e-11)
    if ord not in (-2, 2):
        a = a[..., :3]
    np.testing.assert_allclose(la.cond(Tensor(a), ord).numpy(), np.linalg.cond(a, ord), rtol=1e-11)


def test_norm_dispatch_and_validation():
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    x = Tensor(a)
    np.testing.assert_allclose(la.norm(x).numpy(), np.linalg.norm(a))
    np.testing.assert_allclose(la.norm(x, 2, dim=-2).numpy(), np.linalg.norm(a, axis=1))
    np.testing.assert_allclose(la.vector_norm(x, 2, (1, 0)).numpy(), np.sqrt((a*a).sum((1, 0))))
    np.testing.assert_allclose(la.norm(Tensor(-3.)).numpy(), 3.)
    for op in (la.inv, la.det, la.slogdet, la.eigvalsh, lambda x: la.cond(x, 1),
               lambda x: la.matrix_rank(x, hermitian=True), lambda x: la.matrix_rank(x, rtol=-1),
               lambda x: la.vector_norm(x, dim=(0, -3)), lambda x: la.norm(x, 2),
               lambda x: la.matrix_norm(x, 3), lambda x: la.matrix_norm(x, dim=(-1, 2))):
        with pytest.raises(ValueError):
            op(x)


def test_value_only_spectra_and_rank():
    a = np.array([[[0., 2., 0.], [2., 0., 0.]], [[8., 0., 0.], [0., 0., 0.]]])
    x = Tensor(a)
    np.testing.assert_allclose(la.svdvals(x).numpy(), np.linalg.svd(a, compute_uv=False), atol=1e-12)
    rank = la.matrix_rank(x)
    assert rank.dtype == pg.dtypes.int64
    np.testing.assert_array_equal(rank.numpy(), np.linalg.matrix_rank(a))
    s = np.array([[[0., 2.], [7., 0.]], [[3., 0.], [0., -.125]]])
    np.testing.assert_allclose(la.eigvalsh(Tensor(s), UPLO='U').numpy(), np.linalg.eigvalsh(s, UPLO='U'))
    np.testing.assert_array_equal(la.matrix_rank(Tensor(s), atol=.125, hermitian=True).numpy(), [2, 1])
    z = Tensor(np.diag([1., 1e-200]))
    np.testing.assert_allclose(la.svdvals(z).numpy(), [1., 1e-200], atol=0, rtol=1e-12)
    np.testing.assert_allclose(la.cond(z).numpy(), 1e200, rtol=1e-12)
    assert la.matrix_rank(z, atol=1e-201).item() == 2
    assert la.matrix_rank(z, atol=1e-201, rtol=1e-5).item() == 1
    assert np.isinf(la.cond(Tensor.zeros(2, 2)).item())
    for m, n in [(0, 3), (3, 0), (0, 0)]:
        empty = Tensor.zeros(2, m, n)
        assert la.svdvals(empty).shape == (2, 0)
        np.testing.assert_array_equal(la.matrix_rank(empty).numpy(), [0, 0])


@pytest.mark.parametrize('op', ['det', 'slogdet', 'inv', 'solve', 'svdvals', 'vector_norm', 'cond'])
def test_functional_linalg_gradient(op):
    a = np.array([[1., 2., 3.], [2., 4., 1.], [3., 1., .5]])
    x = Tensor(a)
    b = np.array([2., -3., 4.])
    if op == 'solve':
        result, ref = la.solve(x, Tensor(b)), lambda v: np.linalg.solve(v, b)
    elif op == 'slogdet':
        result, ref = la.slogdet(x)[1], lambda v: np.linalg.slogdet(v)[1]
    elif op == 'svdvals':
        result, ref = la.svdvals(x), lambda v: np.linalg.svd(v, compute_uv=False)
    elif op == 'vector_norm':
        result, ref = la.vector_norm(x), np.linalg.norm
    else:
        result, ref = getattr(la, op)(x), getattr(np.linalg, op)
    g, = result.sum().gradient(x)
    steps = np.eye(a.size).reshape((-1, *a.shape)) * 1e-5
    expected = [(ref(a+h).sum()-ref(a-h).sum())/2e-5 for h in steps]
    np.testing.assert_allclose(g.numpy(), np.reshape(expected, a.shape), rtol=2e-7, atol=2e-8)


def test_functional_linalg_model_changes_pivots():
    with pg.Runtime(logical='always') as rt:
        def fn(x):
            p, lower, upper = rt.linalg.lu(x)
            return {'p': p, 'l': lower, 'u': upper, 'det': la.det(x), 'inv': rt.linalg.inv(x)}
        model = rt.Model(fn, inputs={'x': rt.Tensor.empty(2, 2)})
        try:
            for a in (np.array([[1., 2.], [3., 4.]], np.float32), np.array([[5., 1.], [2., 4.]], np.float32)):
                out = model.forward(x=a)
                np.testing.assert_allclose(out['p'] @ out['l'] @ out['u'], a, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(out['inv'], np.linalg.inv(a), rtol=1e-5)
                np.testing.assert_allclose(out['det'], np.linalg.det(a), rtol=1e-5)
        finally:
            model.dispose()


def test_pivoted_solve_symbolic_batch_and_rhs_gradient():
    # Keep both batch and RHS column counts symbolic through both pivot reductions.
    with pg.Runtime(logical='always') as rt:
        batch = rt.Variable('lu_batch', 1, 4).bind(1)
        columns = rt.Variable('lu_columns', 1, 7).bind(1)

        def program(a, b):
            x = rt.linalg.solve(a, b)
            ga, gb = x.square().sum().gradient(a, b)
            return {'x': x, 'inv': rt.linalg.inv(a), 'ga': ga, 'gb': gb}

        model = rt.Model(program, inputs={'a': rt.Tensor.empty(batch, 3, 3), 'b': rt.Tensor.empty(3, columns)})
        try:
            rng = np.random.default_rng(42)
            for n, c in [(1, 1), (4, 7), (2, 3), (1, 1)]:
                a = (rng.standard_normal((n, 3, 3))*.2 + np.eye(3)).astype(np.float32)[:, [1, 2, 0]]
                b = rng.standard_normal((3, c)).astype(np.float32)
                x = np.linalg.solve(a, np.broadcast_to(b, (n, 3, c)))
                gb = np.linalg.solve(a.swapaxes(-1, -2), 2*x)
                ga = -gb @ x.swapaxes(-1, -2)
                result = model.forward(a=a, b=b)
                for key, ref in [('x', x), ('inv', np.linalg.inv(a)), ('ga', ga), ('gb', gb.sum(0))]:
                    np.testing.assert_allclose(result[key], ref, rtol=3e-5, atol=3e-5)
        finally:
            model.dispose()


@pytest.mark.parametrize('batch', [
    [[[0., 2.], [0., 3.]], [[0., 0.], [0., 0.]], [[0., -1.], [2., 0.]]],
    [[[1., 2., 1.], [0., 0., 2.], [0., 0., 3.]],
     [[0., 1., 2.], [0., 2., 1.], [0., 3., 1.]],
     [[0., 1., 2.], [0., 2., 4.], [0., 3., 6.]]]])
def test_det_gradient_zero_pivot(batch):
    a = np.asarray(batch)
    x = Tensor(a)
    grad, = x.det().sum().gradient(x)
    cofactors = np.empty_like(a)
    for i, j in np.ndindex(a.shape[-2:]):
        minor = np.delete(np.delete(a, i, axis=-2), j, axis=-1)
        cofactors[:, i, j] = (-1)**(i+j) * np.linalg.det(minor)
    np.testing.assert_allclose(grad.numpy(), cofactors, atol=1e-12)


def test_solve_static_row_views():
    # Pivot selection is dynamic. The three reads of the fixed row per
    # elimination step must not materialize additional masked reductions.
    n = 4
    x = Tensor(np.eye(n)).solve(Tensor(np.ones(n)))
    pending, visited, masked = [x.uop], set(), 0
    while pending:
        u = pending.pop()
        if u.raw in visited:
            continue
        visited.add(u.raw)
        if u.op_name == 'REDUCE' and u.src[0].op_name == 'WHERE':
            masked += 1
        pending.extend(u.src)
    assert masked <= 3 * (n - 1) + n
