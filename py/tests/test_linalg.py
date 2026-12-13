"""Numerical and graph contracts for the shared C matrix decompositions."""
import numpy as np
import pytest

from polygrad import Runtime, Tensor


def _transpose(a):
    return a.swapaxes(-2, -1)


def _ns_reference(a, steps, params, eps):
    # Evaluate each odd power separately, independently of the C recurrence.
    if a.shape[-2] > a.shape[-1]:
        return _transpose(_ns_reference(_transpose(a), steps, params, eps))
    g = a / (np.linalg.norm(a, axis=(-2, -1), keepdims=True) + eps)
    for _ in range(steps):
        gram = g @ _transpose(g)
        g = sum(p * (np.linalg.matrix_power(gram, i) @ g) for i, p in enumerate(params))
    return g


@pytest.mark.parametrize('shape,steps,params,eps', [
    ((3, 2), 0, (), 0.125),
    ((2, 4), -2, (), 1e-7),
    ((2, 2, 3), 2, (0.75,), 0.0),
    ((2, 3, 2), 3, (2, -1.5, 0.5), 1e-7),
    ((2, 2, 3, 4), 2, (2., -1.4, .2, .2), 1e-4),
])
def test_newton_schulz_polynomial(shape, steps, params, eps):
    a = np.random.default_rng(42).standard_normal(shape)
    result = Tensor(a).newton_schulz(steps=steps, params=params, eps=eps)
    assert result.shape == shape
    np.testing.assert_allclose(result.numpy(), _ns_reference(a, steps, params, eps),
                               atol=1e-12, rtol=1e-12)


def test_newton_schulz_zero_and_invalid_inputs():
    z = Tensor.zeros(2, 2)
    np.testing.assert_array_equal(z.newton_schulz(3, (1.5, -.5)).numpy(), np.zeros((2, 2)))
    with pytest.raises(AssertionError):
        Tensor.ones(2).newton_schulz(1, (1.,))
    with pytest.raises(TypeError):
        z.newton_schulz(1, ())
    with pytest.raises(TypeError):
        z.newton_schulz(1.5, (1.,))
    with pytest.raises(OverflowError):
        z.newton_schulz(2**32, (1.,))


def _check_orthogonal_columns(x, tol):
    gram = _transpose(x) @ x
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(x.shape[-1]), gram.shape),
                               atol=tol, rtol=tol)


@pytest.mark.parametrize('dtype,small,big,tol', [
    ('float16', 0.125, 1e4, 3e-3),
    ('float16', 1e-4, 1e4, 3e-3),
    ('float32', 1e-22, 1e20, 3e-6),
    ('float64', 1e-200, 1e200, 1e-12),
])
@pytest.mark.parametrize('m,n,mode', [(5, 3, 'complete'), (3, 5, 'reduced')])
def test_qr_stable_mixed_columns(dtype, small, big, tol, m, n, mode):
    a = np.random.default_rng(907).uniform(-1, 1, (4, m, n))
    a[1, :, 1] = 0
    a[2, :, -1] = a[2, :, 0]
    a[3] = 0
    scales = np.resize([small, big, 1.], (4, 1, n))
    a = (a * scales).astype(dtype)
    x = Tensor(a)
    q, r = x.qr(mode, stable=True)
    only = x.qr('r', stable=True)
    Tensor.realize(q, r, only)
    q, r, only = q.numpy(), r.numpy(), only.numpy()
    k = m if mode == 'complete' else min(m, n)
    assert q.shape == (4, m, k) and r.shape == (4, k, n)
    assert q.dtype == r.dtype == only.dtype == np.dtype(dtype)
    _check_orthogonal_columns(q, tol)
    # Compare each column at its own scale so a lost small column cannot pass.
    if dtype == 'float16' and x.device == 'INTERP':
        # Pinned codegen/decomp/dtype.py:f2f flushes subnormals at both
        # storage boundaries. Check the projected R after that rounding.
        tiny = np.finfo(dtype).tiny
        stored = np.where(np.abs(a) < tiny, 0., a).astype(np.float64)
        expected = _transpose(q) @ stored
        expected = np.where(np.abs(expected) < tiny, 0., expected)
        np.testing.assert_allclose(r / scales, expected / scales, atol=tol, rtol=tol)
    else:
        np.testing.assert_allclose(q @ (r / scales), a / scales, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.tril(r / scales, -1), 0, atol=tol)
    np.testing.assert_allclose(only / scales, (r / scales)[:, :min(m, n)], atol=tol, rtol=tol)


@pytest.mark.parametrize('shape', [(0, 3), (2, 0), (1, 1), (2, 5, 2)])
def test_qr_stable_integer_and_empty(shape):
    a = np.arange(np.prod(shape), dtype=np.int32).reshape(shape) * 100000
    q, r = Tensor(a).qr(stable=True)
    Tensor.realize(q, r)
    q, r = q.numpy(), r.numpy()
    assert q.dtype == r.dtype == np.float32
    _check_orthogonal_columns(q, 4e-6)
    np.testing.assert_allclose(q @ (r / 100000), a / 100000, atol=5e-6, rtol=5e-6)


def _check_svd(a, u, s, vh, full, tol):
    *batch, m, n = a.shape
    k = min(m, n)
    assert u.shape == (*batch, m, m if full else k)
    assert s.shape == (*batch, k)
    assert vh.shape == (*batch, n if full else k, n)
    assert all(np.isfinite(t).all() for t in (u, s, vh))
    assert np.all(s >= 0) and np.all(s[..., :-1] >= s[..., 1:])
    _check_orthogonal_columns(u, tol)
    _check_orthogonal_columns(_transpose(vh), tol)
    # A per-matrix scale keeps tiny inputs meaningful in mixed-magnitude batches.
    a = a.astype(np.float64)
    scale = np.max(np.abs(a), axis=(-2, -1), keepdims=True, initial=0.)
    scale[scale == 0] = 1.
    expected = np.linalg.svd(a, compute_uv=False)
    np.testing.assert_allclose(s / scale[..., 0], expected / scale[..., 0], atol=tol, rtol=tol)
    reconstructed = (u[..., :k] * s[..., None, :]) @ vh[..., :k, :]
    np.testing.assert_allclose(reconstructed / scale, a / scale, atol=tol, rtol=tol)


@pytest.mark.parametrize('m,n,full', [(5, 3, True), (3, 5, False), (4, 4, True), (7, 5, False)])
def test_svd_and_qr_rank_deficient_batches(m, n, full):
    rng = np.random.default_rng(162)
    k = min(m, n)
    a = np.stack([rng.normal(size=(m, r)) @ rng.normal(size=(r, n)) for r in range(k + 1)])
    a = np.stack((a, np.broadcast_to(np.eye(m, n), a.shape))).astype(np.float32)
    x = Tensor(a)
    q, r = x.qr('complete' if full else 'reduced')
    Tensor.realize(q, r)
    q, r = q.numpy(), r.numpy()
    assert q.shape == (*a.shape[:-2], m, m if full else k)
    assert r.shape == (*a.shape[:-2], m if full else k, n)
    _check_orthogonal_columns(q, 4e-6)
    np.testing.assert_allclose(np.tril(r, -1), 0, atol=4e-6)
    np.testing.assert_allclose(q @ r, a, atol=5e-6, rtol=5e-6)
    factors = x.svd(full_matrices=full)
    Tensor.realize(*factors)
    _check_svd(a, *(t.numpy() for t in factors), full, 1e-5)


def _spectral_steps(factors):
    pending = [t.uop for t in factors]
    seen = set()
    while pending:
        node = pending.pop()
        if node.raw in seen:
            continue
        seen.add(node.raw)
        if node.op_name == 'FUNCTION':
            yield node
        pending.extend(node.src)


def _step_uses(factors):
    uses = {}
    for step in _spectral_steps(factors):
        body = step.src[0].raw
        uses[body] = uses.get(body, 0) + 1
    return sorted(uses.values())


@pytest.mark.parametrize('op', ['lstsq', 'pinv', 'eigh', 'svd', 'svdvals'])
def test_spectral_steps_materialize_storage_free_inputs(op):
    # eye builds its diagonal from ranges. No input buffer supplies the
    # address needed by the first invocation of the precompiled step.
    x = Tensor.eye(2)
    if op == 'lstsq':
        out, expected = x.lstsq(Tensor.ones(2, 1)), np.ones((2, 1))
    elif op == 'pinv':
        out, expected = x.pinv(), np.eye(2)
    elif op == 'svdvals':
        out, expected = x.svdvals(), np.ones(2)
    elif op == 'eigh':
        w, v = x.eigh()
        out, expected = (v * w) @ v.T, np.eye(2)
    else:
        u, s, vh = x.svd(False)
        out, expected = (u * s) @ vh, np.eye(2)

    inputs = {step.src[1].op_name for step in _spectral_steps([out])}
    assert inputs - {'GETTUPLE'} == {'CONTIGUOUS'}
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-6)


@pytest.mark.parametrize('device', ['CPU', 'INTERP'])
def test_generated_factors_follow_the_consumer_device(device):
    # A generated matrix has no input device. Its first temporary must
    # agree with the requested stores even if POLY_DEV selects another one.
    x = Tensor.eye(2).pinv()
    a, b = x.clone(device), (x + 2).clone(device)
    Tensor.realize(a, b)
    assert a.device == b.device == device
    np.testing.assert_array_equal(a.numpy(), np.eye(2))
    np.testing.assert_array_equal(b.numpy(), np.eye(2) + 2)


def test_spectral_step_reuse_and_single_pair_refinement():
    x = Tensor(np.eye(2))
    assert _step_uses(x.eigh()) == [1]
    assert _step_uses([x.pinv()]) == [2]
    assert _step_uses([x.lstsq(x)]) == [2]
    x = Tensor(np.eye(5))
    for outputs in [x.eigh(), (x.pinv(),), (x.lstsq(x),)]:
        uses = _step_uses(outputs)
        assert len(uses) == 1 and uses[0] > 1


def test_svd_reuses_step_bodies_and_converges_on_dense_batches():
    # Reconstruction alone cannot detect unconverged Jacobi columns. Check
    # both bases on a size where four sweeps can leave correlated vectors.
    a = np.random.default_rng(42).standard_normal((2, 16, 16)).astype(np.float32)
    factors = Tensor(a).svd(False)
    uses = _step_uses(factors)
    # A square input lets both QR passes share the same shaped step.
    assert len(uses) == 2 and min(uses) > 1
    Tensor.realize(*factors)
    _check_svd(a, *(t.numpy() for t in factors), False, 1e-5)


def test_svd_and_qr_clustered_spectra():
    rng = np.random.default_rng(42)
    spectra = np.array([
        [1., 1., 1. - 1e-8, .2, .002, 1e-6, 1e-10, 0.],
        np.geomspace(1., 1e-12, 8),
        np.linspace(1., .9, 8),
    ])
    left, _ = np.linalg.qr(rng.normal(size=(len(spectra), 8, 8)))
    right, _ = np.linalg.qr(rng.normal(size=(len(spectra), 8, 8)))
    a = (left * spectra[:, None, :]) @ right
    x = Tensor(a)
    q, r = x.qr()
    Tensor.realize(q, r)
    q, r = q.numpy(), r.numpy()
    _check_orthogonal_columns(q, 1e-12)
    np.testing.assert_allclose(np.tril(r, -1), 0, atol=1e-12)
    np.testing.assert_allclose(q @ r, a, atol=1e-12, rtol=1e-12)
    factors = x.svd(False)
    Tensor.realize(*factors)
    _check_svd(a, *(t.numpy() for t in factors), False, 1e-12)


@pytest.mark.parametrize('shape,full', [((1, 4), True), ((4, 1), False), ((1, 1), False),
                                        ((0, 3), True), ((2, 0), False), ((0, 0), True)])
def test_svd_zero_or_one_column(shape, full):
    a = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    _check_svd(a, *(t.numpy() for t in Tensor(a).svd(full)), full, 1e-12)


@pytest.mark.parametrize('dtype,tol', [('float16', 3e-3), ('float32', 5e-6),
                                       ('float64', 1e-12), ('int32', 5e-6)])
def test_svd_scaling_and_dtype(dtype, tol):
    base = np.array([[1., 2., 3.], [2., -1., 0.]])
    scales = {'float16': [1e-4, 1e4], 'float32': [1e-22, 1e20],
              'float64': [1e-200, 1e200], 'int32': [1, 100000]}
    a = (base * np.array(scales[dtype])[:, None, None]).astype(dtype)
    factors = Tensor(a).svd()
    Tensor.realize(*factors)
    outputs = [t.numpy() for t in factors]
    assert all(t.dtype == ('float32' if dtype == 'int32' else dtype) for t in outputs)
    _check_svd(a, *outputs, True, tol)


def test_svd_rejects_vector_and_dynamic_matrix_order():
    with pytest.raises(AssertionError):
        Tensor.ones(3).svd()
    with Runtime(logical='always') as rt:
        rows = rt.Variable('rows', 2, 8).bind(3)
        with pytest.raises(RuntimeError, match='poly_tensor_svd'):
            rt.Tensor.empty(rows, 2).svd()


@pytest.mark.parametrize('kind', ['newton_schulz', 'singular_values', 'polar_factor', 'orthogonal'])
def test_linalg_gradient(kind):
    if kind == 'orthogonal':
        a = np.diag([2., 1., 3.])
    elif kind == 'polar_factor':
        a = np.random.default_rng(42).standard_normal((3, 4))
    else:
        a = np.array([[1.1, -.3], [.2, .9], [.3, .17]])
    x = Tensor(a)
    if kind == 'newton_schulz':
        loss = x.newton_schulz(2, (1.5, -.5)).sum()
        def reference(z):
            return _ns_reference(z, 2, (1.5, -.5), 1e-7).sum()
    elif kind in ('polar_factor', 'orthogonal'):
        # U @ Vh is invariant to paired sign flips. Its gradient exercises
        # both bases, the unpaired column of each odd round and the wide path.
        weights = np.random.default_rng(43).standard_normal(a.shape)
        u, _, vh = x.svd(False)
        loss = ((u @ vh) * Tensor(weights)).sum()
        def reference(z):
            left, _, right = np.linalg.svd(z, full_matrices=False)
            return ((left @ right) * weights).sum()
    else:
        loss = x.svd(False)[1].sum()
        def reference(z):
            return np.linalg.svd(z, compute_uv=False).sum()
    grad, = loss.gradient(x)
    got = grad.numpy()
    if kind == 'singular_values':
        u, _, vh = np.linalg.svd(a, full_matrices=False)
        np.testing.assert_allclose(got, u @ vh, rtol=1e-9, atol=1e-9)
    if kind == 'orthogonal':
        # At a positive diagonal D, differentiating A = Q H with H symmetric
        # gives dA - dA.T = dQ D + D dQ, even though no rotations were needed.
        d = np.diag(a)
        analytic = (weights - weights.T) / (d[:, None] + d[None, :])
        np.testing.assert_allclose(got, analytic, rtol=1e-9, atol=1e-9)
    expected = np.empty_like(a)
    for index in np.ndindex(a.shape):
        h = np.zeros_like(a)
        h[index] = 1e-5
        expected[index] = (reference(a + h) - reference(a - h)) / 2e-5
    np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-8)


def test_svd_batched_nuclear_gradient():
    a = np.random.default_rng(99).standard_normal((2, 3, 4))
    x = Tensor(a)
    grad, = x.svd(False)[1].sum().gradient(x)
    u, _, vh = np.linalg.svd(a, full_matrices=False)
    np.testing.assert_allclose(grad.numpy(), u @ vh, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("shape", [(3, 2), (2, 4, 5)])
def test_linalg_model_roundtrip(shape):
    with Runtime(logical='always') as rt:
        def decompose(x):
            u, s, vh = x.svd(False)
            return {'u': u, 's': s, 'vh': vh, 'ns': x.newton_schulz(2, (1.5, -.5))}
        model = rt.Model(decompose, inputs={'x': rt.Tensor.empty(*shape)})
        try:
            for i in range(2):
                a = np.random.default_rng(i).standard_normal(shape).astype(np.float32)
                out = model.forward(x=a)
                _check_svd(a, out['u'], out['s'], out['vh'], False, 5e-6)
                np.testing.assert_allclose(out['ns'], _ns_reference(a, 2, (1.5, -.5), 1e-7),
                                           atol=1e-6, rtol=1e-6)
                if i == 0:
                    saved = model.save()
                    model.dispose()
                    model = rt.Model.load(saved)
        finally:
            model.dispose()


@pytest.mark.parametrize('m,n', [(6, 3), (3, 6), (3, 3)])
@pytest.mark.parametrize('dtype,weak,cutoff,tol', [
    (np.float32, 1e-3, 1e-5, 3e-4), (np.float64, 1e-7, 1e-12, 3e-8)])
def test_lstsq_weak_directions_and_rank_cutoff(m, n, dtype, weak, cutoff, tol):
    rng = np.random.default_rng(108)
    left, _ = np.linalg.qr(rng.normal(size=(m, 3)))
    right, _ = np.linalg.qr(rng.normal(size=(n, 3)))
    # The weak singular direction is resolvable even though its square is
    # below the cutoff. The following two batches should discard it.
    spectra = np.array([[1., .3, weak], [1., .3, cutoff * .1], [1., .3, 0.], [0., 0., 0.]])
    a = ((left * spectra[:, None, :]) @ right.T).astype(dtype)
    target = right[:, [2, 0]].astype(dtype)
    b = a @ target
    expected = np.stack([np.linalg.lstsq(x, y, rcond=cutoff)[0] for x, y in zip(a, b)])
    got = Tensor(a).lstsq(Tensor(b)).numpy()
    assert got.dtype == dtype
    np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(got[0], target, rtol=tol, atol=tol)
    np.testing.assert_array_equal(got[-1], 0)


@pytest.mark.parametrize('m,n', [(4, 3), (3, 4)])
def test_lstsq_full_rank_gradients(m, n):
    rng = np.random.default_rng(108)
    a, b = rng.normal(size=(m, n)), rng.normal(size=(m, 2))
    x, y = Tensor(a), Tensor(b)
    ga, gb = x.lstsq(y).square().sum().gradient(x, y)
    Tensor.realize(ga, gb)

    def loss(a, b):
        return np.square(np.linalg.lstsq(a, b, rcond=1e-12)[0]).sum()

    for i, (arg, grad) in enumerate(((a, ga), (b, gb))):
        ref = np.empty_like(arg)
        for index in np.ndindex(arg.shape):
            da, db = np.zeros_like(a), np.zeros_like(b)
            (da, db)[i][index] = 1e-5
            ref[index] = (loss(a + da, b + db) - loss(a - da, b - db)) / 2e-5
        np.testing.assert_allclose(grad.numpy(), ref, atol=2e-8, rtol=1e-7)


def test_lstsq_model_replay_preserves_subnormal_projections():
    with Runtime(logical='always') as rt:
        model = rt.Model(lambda a, b: {'x': a.lstsq(b)}, inputs={
            'a': rt.Tensor.empty(2, 1), 'b': rt.Tensor.empty(2, 2)})
        try:
            saved = model.save()
        finally:
            model.dispose()
        loaded = rt.Model.load(saved)
        try:
            for t in (np.nextafter(np.float32(0), np.float32(1)), 1., 1e37):
                a = np.array([[t], [0]], dtype=np.float32)
                b = np.array([[t, -t], [1e38, 0]], dtype=np.float32)
                np.testing.assert_allclose(loaded.forward(a=a, b=b)['x'], [[1., -1.]], rtol=2e-6)
        finally:
            loaded.dispose()


def test_lstsq_model_bounded_batch_and_rhs_columns():
    with Runtime(logical='always') as rt:
        batch = rt.Variable('ls_batch', 1, 4).bind(1)
        cols = rt.Variable('ls_cols', 1, 5).bind(1)
        model = rt.Model(lambda a, b: {'x': a.lstsq(b)}, inputs={
            'a': rt.Tensor.empty(batch, 4, 3), 'b': rt.Tensor.empty(4, cols)})
        try:
            rng = np.random.default_rng(108)
            for batch_size, ncols in [(1, 5), (4, 1), (2, 3)]:
                a = rng.normal(size=(batch_size, 4, 3)).astype(np.float32)
                b = rng.normal(size=(4, ncols)).astype(np.float32)
                ref = np.stack([np.linalg.lstsq(t, b, rcond=1e-5)[0] for t in a])
                np.testing.assert_allclose(model.forward(a=a, b=b)['x'], ref, atol=2e-5, rtol=2e-5)
        finally:
            model.dispose()


def _check_eigh(a, w, v, tol):
    assert w.shape == a.shape[:-1] and v.shape == a.shape
    assert np.isfinite(w).all() and np.isfinite(v).all()
    assert np.all(np.diff(w, axis=-1) >= 0)
    _check_orthogonal_columns(v, tol)
    scale = np.max(abs(a), axis=(-1, -2), keepdims=True, initial=0.)
    scale[scale == 0] = 1.
    unit, values = a / scale, w / scale[..., 0]
    np.testing.assert_allclose(values, np.linalg.eigvalsh(unit.astype(np.float64)), rtol=tol, atol=tol)
    np.testing.assert_allclose(unit @ v, v * values[..., None, :], rtol=tol, atol=tol)
    np.testing.assert_allclose((v * values[..., None, :]) @ _transpose(v), unit, rtol=tol, atol=tol)


@pytest.mark.parametrize('n', [2, 3, 4, 7])
@pytest.mark.parametrize('dtype,big,tol', [(np.float32, 1e25, 6e-6), (np.float64, 1e180, 2e-13)])
def test_eigh_batched_signed_repeated_and_scaled(n, dtype, big, tol):
    rng = np.random.default_rng(42)
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    # Opposite eigenvalues with the same magnitude cannot be recovered
    # by interpreting singular values as eigenvalues.
    spectra = np.stack([np.linspace(-1., 1., n), np.arange(n) % 2, np.ones(n), np.zeros(n)])
    a = (q * spectra[:, None, :]) @ q.T
    a = np.stack([a, a * big, a / big]).astype(dtype)
    w, v = Tensor(a).eigh()
    Tensor.realize(w, v)
    _check_eigh(a, w.numpy(), v.numpy(), tol)


def test_eigh_float32_accumulated_rotation_error():
    # Many small two-sided rotations can bias the diagonal and the lengths
    # of the eigenvectors even when the off-diagonal entries are tiny.
    rng = np.random.default_rng(909)
    a = rng.standard_normal((3, 32, 32)).astype(np.float32)
    a = (a + _transpose(a)) * .5
    w, v = Tensor(a).eigh()
    Tensor.realize(w, v)
    a, w, v = (t.astype(np.float64) for t in (a, w.numpy(), v.numpy()))
    scale = np.max(abs(a), axis=(-2, -1))
    assert np.max(abs(w - np.linalg.eigvalsh(a)) / scale[:, None]) < 1e-5
    assert np.max(abs(_transpose(v) @ v - np.eye(32))) < 3e-6
    assert np.max(abs(a @ v - v * w[:, None, :]) / scale[:, None, None]) < 1e-5


def test_eigh_clustered_eigenpair_residuals():
    # Within a repeated eigenspace the basis is arbitrary. Check that the
    # returned vectors solve the equation, including on the null space.
    n = 16
    i = np.arange(n)
    spectra = np.stack([(-1.)**i, i % 2, i % 2 + i * 1e-7, np.geomspace(1., 1e-10, n)])
    q, _ = np.linalg.qr(np.random.default_rng(59).normal(size=(len(spectra), n, n)))
    a = (q * spectra[:, None, :]) @ _transpose(q)
    a = (a + _transpose(a)) * .5
    w, v = Tensor(a).eigh()
    Tensor.realize(w, v)
    _check_eigh(a, w.numpy(), v.numpy(), 1e-12)


@pytest.mark.parametrize('triangle', ['L', 'U'])
def test_eigh_ignores_unused_triangle(triangle):
    a = np.array([[2., 1., -2.], [1., 2., 0.], [-2., 0., -1.]])
    source = a.copy()
    unused = np.triu_indices(3, 1) if triangle == 'L' else np.tril_indices(3, -1)
    source[unused] = np.nan
    w, v = Tensor(source).eigh(UPLO=triangle)
    _check_eigh(a, w.numpy(), v.numpy(), 1e-12)


@pytest.mark.parametrize('shape', [(0, 0), (2, 0, 0), (2, 1, 1), (0, 4), (4, 0), (1, 5), (5, 1)])
def test_spectral_empty_vector_and_integer_inputs(shape):
    a = np.arange(1, 1 + np.prod(shape), dtype=np.int32).reshape(shape)
    p = Tensor(a).pinv().numpy()
    assert p.dtype == np.float32
    np.testing.assert_allclose(p, np.linalg.pinv(a), rtol=1e-6)
    if shape[-2] == shape[-1]:
        w, v = Tensor(a).eigh()
        assert w.numpy().dtype == v.numpy().dtype == np.float32
        _check_eigh(a, w.numpy(), v.numpy(), 1e-6)


@pytest.mark.parametrize('m,n', [(2, 2), (3, 5), (6, 3), (4, 4)])
@pytest.mark.parametrize('dtype,cutoff,tol', [(np.float32, 1e-5, 2e-5), (np.float64, 1e-12, 1e-12)])
def test_pinv_penrose_conditions_and_scaling(m, n, dtype, cutoff, tol):
    rng = np.random.default_rng(107)
    k = min(m, n)
    q = np.linalg.qr(rng.normal(size=(m, k)))[0]
    v = np.linalg.qr(rng.normal(size=(n, k)))[0]
    a = np.stack([(q[:, :r] * np.linspace(.2, 1., r)) @ v[:, :r].T for r in range(k + 1)])
    scale = np.array([1., 1e-20, 1e20], dtype=dtype)[:, None, None, None]
    scaled = (a * scale).astype(dtype)
    p = Tensor(scaled).pinv().numpy()
    assert p.shape == (*scaled.shape[:-2], n, m) and p.dtype == dtype
    np.testing.assert_allclose(p * scale, np.linalg.pinv(scaled, rcond=cutoff) * scale, rtol=tol, atol=tol)
    a, p = scaled / scale, p * scale
    np.testing.assert_allclose(a @ p @ a, a, rtol=tol, atol=tol)
    np.testing.assert_allclose(p @ a @ p, p, rtol=tol, atol=tol)
    np.testing.assert_allclose(a @ p, _transpose(a @ p), rtol=tol, atol=tol)
    np.testing.assert_allclose(p @ a, _transpose(p @ a), rtol=tol, atol=tol)


@pytest.mark.parametrize('cutoff', [0., .125, 1., 1e200])
def test_pinv_and_lstsq_share_strict_relative_cutoff(cutoff):
    a = np.stack([np.diag([8., 1., 0.]), np.diag([.25, 1., .125]), np.zeros((3, 3))])
    b = np.array([1., -2., 3.])
    ref = np.linalg.pinv(a, rcond=cutoff)
    x = Tensor(a)
    np.testing.assert_allclose(x.pinv(rcond=cutoff).numpy(), ref, atol=1e-12)
    np.testing.assert_allclose(x.lstsq(Tensor(b), rcond=cutoff).numpy(), ref @ b, atol=1e-12)


@pytest.mark.parametrize('dtype,tiny', [(np.float32, 1e-25), (np.float64, 1e-180)])
def test_pinv_zero_cutoff_preserves_tiny_direction(dtype, tiny):
    x = Tensor(np.diag([1., tiny]).astype(dtype))
    np.testing.assert_allclose(x.pinv(0.).numpy(), np.diag([1., 1. / tiny]), rtol=1e-6)
    np.testing.assert_allclose(x.pinv().numpy(), np.diag([1., 0.]), rtol=1e-6)


def test_pinv_nearly_parallel_columns():
    rng = np.random.default_rng(1)
    left, right = [np.linalg.qr(rng.standard_normal((12, 2, 2)))[0] for _ in range(2)]
    a = ((left * [1., 3e-5]) @ _transpose(right)).astype(np.float32)
    inverse = Tensor(a).pinv().numpy()
    np.testing.assert_allclose(inverse @ a, np.broadcast_to(np.eye(2), a.shape), atol=.005)


def test_spectral_invalid_arguments():
    x = Tensor([[1., 2.], [0., 1.]])
    for cutoff in (-.1, np.inf, np.nan):
        with pytest.raises(ValueError, match='rcond'):
            x.pinv(cutoff)
        with pytest.raises(ValueError, match='rcond'):
            x.lstsq(x, rcond=cutoff)
    with pytest.raises(ValueError, match='UPLO'):
        x.eigh('X')
    with pytest.raises(ValueError):
        Tensor.ones(2, 3).eigh()
    with pytest.raises(ValueError):
        Tensor.ones(2).pinv()


@pytest.mark.parametrize('upper', [True, False])
def test_eigh_selected_triangle_gradients(upper):
    a = np.array([[2., 1., -.3], [1., 2., .1], [-.3, .1, -2.]])
    weight = np.array([.3, -1., 2.])
    coeff = np.random.default_rng(88).normal(size=a.shape)
    x = Tensor(a)
    uplo = 'U' if upper else 'L'
    w, v = x.eigh(uplo)
    linear = (w * Tensor(weight)).sum()
    # Realization replaces shared graph nodes with buffers. Build both
    # derivatives first, including a sign-invariant eigenvector loss.
    grad, = linear.gradient(x)
    combined, = (linear + (v.square() * Tensor(coeff)).sum()).gradient(x)
    Tensor.realize(grad, combined)
    _, basis = np.linalg.eigh(a)
    adjoint = (basis * weight) @ basis.T
    selected = np.triu(adjoint, 1) if upper else np.tril(adjoint, -1)
    np.testing.assert_allclose(grad.numpy(), np.diag(adjoint.diagonal()) + 2 * selected, atol=1e-11)

    def loss(z):
        d, q = np.linalg.eigh(z, UPLO=uplo)
        return d @ weight + (q**2 * coeff).sum()
    np.testing.assert_allclose(combined.numpy(), _central_diff(a, loss), atol=1e-8, rtol=1e-7)


def _central_diff(a, loss):
    result = np.empty_like(a)
    for i in np.ndindex(a.shape):
        h = np.zeros_like(a)
        h[i] = 1e-5
        result[i] = (loss(a + h) - loss(a - h)) / 2e-5
    return result


@pytest.mark.parametrize('m,n', [(3, 3), (4, 3), (3, 4)])
def test_pinv_gradient_repeated_singular_values(m, n):
    a = np.eye(m, n)
    weight = np.random.default_rng(7).normal(size=(n, m))
    x = Tensor(a)
    grad, = (x.pinv() * Tensor(weight)).sum().gradient(x)
    got = grad.numpy()
    if m == n:
        np.testing.assert_allclose(got, -weight, atol=1e-12)
    np.testing.assert_allclose(got, _central_diff(a, lambda z: (np.linalg.pinv(z) * weight).sum()),
                               atol=1e-8, rtol=1e-7)


def test_spectral_model_roundtrip():
    with Runtime(logical='always') as rt:
        def decompose(x):
            w, v = x.eigh()
            return {'w': w, 'v': v, 'p': x.pinv(.01)}
        model = rt.Model(decompose, inputs={'x': rt.Tensor.empty(2, 3, 3)})
        try:
            for i in range(2):
                a = np.random.default_rng(i).standard_normal((2, 3, 3)).astype(np.float32)
                a = a + _transpose(a)
                out = model.forward(x=a)
                _check_eigh(a, out['w'], out['v'], 1e-5)
                np.testing.assert_allclose(out['p'], np.linalg.pinv(a, rcond=.01), atol=2e-5, rtol=2e-5)
                if i == 0:
                    saved = model.save()
                    model.dispose()
                    model = rt.Model.load(saved)
        finally:
            model.dispose()


@pytest.mark.parametrize('dtype,tol', [(np.float32, 1e-5), (np.float64, 1e-12)])
def test_pinv_and_lstsq_gradients_rotated_clusters(dtype, tol):
    # Repeated values in an arbitrary basis exercise the Jacobi angle
    # singularity even when roundoff splits an exactly repeated spectrum.
    rng = np.random.default_rng(42)
    left, right = [np.linalg.qr(rng.standard_normal((3, 4, 4)))[0] for _ in range(2)]
    spectra = 1. + np.array([0., 1e-8, .001])[:, None] * np.arange(4)
    a = ((left * spectra[:, None, :]) @ _transpose(right)).astype(dtype)
    weight = rng.standard_normal(a.shape).astype(dtype)
    rhs = rng.standard_normal((3, 4, 2)).astype(dtype)
    x, b = Tensor(a), Tensor(rhs)
    ga, = (x.pinv() * Tensor(weight)).sum().gradient(x)
    gb, = x.lstsq(b).sum().gradient(x)
    Tensor.realize(ga, gb)
    inverse_t = _transpose(np.linalg.inv(a))
    for got, w in [(ga, weight), (gb, np.ones_like(rhs) @ _transpose(rhs))]:
        np.testing.assert_allclose(got.numpy(), -inverse_t @ w @ inverse_t, atol=tol, rtol=tol)


@pytest.mark.parametrize('m,n', [(4, 3), (3, 4)])
def test_pinv_gradient_truncated_subspace(m, n):
    rng = np.random.default_rng(42)
    left, right = [np.linalg.qr(rng.standard_normal((size, 3)))[0] for size in (m, n)]
    # Include repeated values on either side, and discarded directions
    # whose nonzero magnitude affects the retained subspace derivative.
    spectra = np.array([[1., 1., 0.], [1., .55, .18], [1., .18, .18]])
    a = (left * spectra[:, None, :]) @ right.T
    weight = rng.standard_normal((n, m))
    x = Tensor(a)
    got, = (x.pinv(.2) * Tensor(weight)).sum().gradient(x)
    ref = _central_diff(a, lambda z: (np.linalg.pinv(z, rcond=.2) * weight).sum())
    np.testing.assert_allclose(got.numpy(), ref, atol=1e-8, rtol=1e-7)


def test_pinv_truncated_derivative_matches_leading_projector():
    # A(t) = [[1,t],[0,r]], 0 < r < rcond. Only the leading singular pair
    # survives. A A^T has off-diagonal r*t, so its leading left eigenvector
    # derivative at zero has second component r/(1-r^2).
    r = .18
    x = Tensor(np.diag([1., r]))
    grad, = (x.pinv(.2) * Tensor([[0., 1.], [0., 0.]])).sum().gradient(x)
    np.testing.assert_allclose(grad.numpy()[0, 1], r / (1. - r * r), atol=1e-12)


def test_pinv_bounded_batch_and_static_matrix_order():
    with Runtime(logical='always') as rt:
        batch = rt.Variable('batch', 1, 4).bind(1)
        with pytest.raises(ValueError):
            rt.Tensor.empty(batch, 3).pinv()
        with pytest.raises(ValueError):
            rt.Tensor.empty(batch, 3, 3).eigh()
        model = rt.Model(lambda x: {'p': x.pinv(.05)}, inputs={'x': rt.Tensor.empty(batch, 3, 5)})
        try:
            rng = np.random.default_rng(7)
            for size in (1, 4, 2):
                a = rng.normal(size=(size, 3, 5)).astype(np.float32)
                out = model.forward(x=a)
                np.testing.assert_allclose(out['p'], np.linalg.pinv(a, rcond=.05), atol=1e-5, rtol=1e-5)
        finally:
            model.dispose()


@pytest.mark.parametrize('dtype,peak,small,large', [
    (np.float32, 1e38, 1e-10, 1e30), (np.float64, 1e308, 1e-20, 1e290)])
def test_lstsq_extreme_rhs_scales(dtype, peak, small, large):
    # The answer is moderate, but applying the normalized inverse to the
    # original RHS first would require an intermediate value of 8 * peak.
    a = np.diag(np.array([peak, peak / 8], dtype=dtype))
    b = np.array([[peak, 0, peak / 8], [peak, 0, peak / 4]], dtype=dtype)
    for extra_rows, extra_cols in ((0, 0), (1, 0), (0, 1)):
        inputs = np.pad(a, ((0, extra_rows), (0, extra_cols)))
        rhs = np.pad(b, ((0, extra_rows), (0, 0)))
        expected = np.pad([[1., 0, .125], [8., 0, 2.]], ((0, extra_cols), (0, 0)))
        np.testing.assert_allclose(Tensor(inputs).lstsq(Tensor(rhs)).numpy(), expected, rtol=2e-6)
    # The orthogonal component of b can dwarf A. Forming max(b) / max(A)
    # would overflow even though the retained component is exactly one.
    a = np.array([[small], [0]], dtype=dtype)
    b = np.array([small, large], dtype=dtype)
    np.testing.assert_allclose(Tensor(a).lstsq(Tensor(b)).numpy(), [1.], rtol=2e-6)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_lstsq_preserves_subnormal_projections(dtype):
    # The system is well conditioned. Shrinking before the projection can
    # still round t/4 to zero, or change the ratio for odd multiples of t.
    tiny = np.nextafter(dtype(0), dtype(1))
    scales = np.array([tiny, 2 * tiny, 3 * tiny, 7 * tiny, np.finfo(dtype).tiny, 1], dtype)
    a = scales[:, None, None] * np.eye(2, dtype=dtype)
    b = np.broadcast_to(scales[:, None], (len(scales), 2)).copy()
    np.testing.assert_allclose(Tensor(a).lstsq(Tensor(b)).numpy(), np.ones_like(b), rtol=2e-6)

    # A zero row projects out the second component. Its magnitude must
    # have no influence on the first, even within the same RHS column.
    a = a[:, :, :1].copy()
    b = np.zeros((len(scales), 2, 4), dtype)
    b[:, 0, :] = scales[:, None]
    b[:, 1, :] = [0, 1.e-5, 1, .75 * np.finfo(dtype).max]
    np.testing.assert_allclose(Tensor(a).lstsq(Tensor(b)).numpy(), np.ones_like(b[:, :1]), rtol=2e-6)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_lstsq_scale_before_projection(dtype):
    # The projection onto [1, 1] / sqrt(2) overflows if the compiler
    # moves the RHS scale outside the reduction.
    peak = np.finfo(dtype).max * .75
    a = np.array([[peak, peak / 4], [peak, -peak / 4]], dtype=dtype)
    b = np.full((2, 1), peak, dtype=dtype)
    np.testing.assert_allclose(Tensor(a).lstsq(Tensor(b)).numpy(), [[1.], [0.]], atol=2e-6)


@pytest.mark.parametrize('dtype,tiny,part,large', [
    (np.float32, 1e-30, 1e-8, 1e38), (np.float64, 1e-200, 1e-42, 1e308)])
def test_lstsq_fused_sum_preserves_scale_order(dtype, tiny, part, large):
    # The last RHS entry is orthogonal to both columns. Its magnitude
    # must not erase the first two entries or overflow a fused reduction.
    a = np.array([[tiny, 0], [0, tiny], [0, 0]], dtype=dtype)
    for value in (part, tiny):
        b = np.array([value, 2 * value, large], dtype=dtype)
        total = Tensor(a).lstsq(Tensor(b)).sum()
        np.testing.assert_allclose(total.numpy(), 3 * value / tiny, rtol=3e-6)


@pytest.mark.parametrize('dtype,tiny,peak', [(np.float32, 1e-30, 1e38), (np.float64, 1e-200, 1e308)])
def test_min_norm_squared_result(dtype, tiny, peak):
    # Squaring the scale separately overflows or underflows. Consume the
    # result immediately so a prior realization cannot mask this bug.
    a = Tensor(np.eye(3, 2, dtype=dtype) * tiny)
    b = Tensor(np.array([tiny, 2 * tiny, 0], dtype=dtype))
    np.testing.assert_allclose(a.lstsq(b).square().sum().numpy(), 5., rtol=3e-6)
    d = Tensor(np.diag(np.array([peak, .1], dtype=dtype)))
    np.testing.assert_allclose(d.pinv(0.).square().sum().numpy(), 100., rtol=3e-6)


@pytest.mark.parametrize('dtype,peak,small', [(np.float32, 1e38, 1e-12), (np.float64, 1e308, 1e-20)])
def test_spectral_extreme_separation(dtype, peak, small):
    # Both diagonal entries and both reciprocals are representable. The
    # smaller entry divided by the larger one is not.
    d = np.array([peak, small], dtype=dtype)
    x = Tensor(np.diag(d))
    np.testing.assert_allclose(x.svdvals().numpy(), d, atol=0, rtol=3e-6)
    np.testing.assert_allclose(x.eigvalsh().numpy(), d[::-1], atol=0, rtol=3e-6)
    np.testing.assert_allclose(x.pinv(0.).numpy(), np.diag(1 / d), atol=0, rtol=3e-6)
    assert x.matrix_rank(atol=0., rtol=0.).item() == 2


def test_svd_polar_gradient_repeated_spectrum():
    # The orthogonal polar factor is unique at any nonsingular matrix,
    # including repeated singular values where the two bases are not.
    a = np.array([np.eye(2), [[.6, -.8], [.8, .6]], np.diag([2., 1.])])
    x = Tensor(a)
    u, _, vh = x.svd(False)
    grad, = (u @ vh)[:, 0, 1].sum().gradient(x)
    def loss(z):
        left, _, right = np.linalg.svd(z, full_matrices=False)
        return (left @ right)[:, 0, 1].sum()
    np.testing.assert_allclose(grad.numpy(), _central_diff(a, loss), atol=1e-8, rtol=1e-7)


def test_svd_rotated_polar_gradient():
    # An intermediate Jacobi pivot can be arbitrarily close to a tie.
    # Compare against a basis-invariant loss at exact and partial repeats.
    rng = np.random.default_rng(42)
    def orthogonal():
        return np.linalg.qr(rng.normal(size=(3, 3)))[0]
    spectra = [(3., 2., 1.), (1., 1., 1.), (2., 1., 1.), (1., 1., .25)]
    a = np.stack([orthogonal() @ np.diag(d) @ orthogonal() for d in spectra for _ in range(3)])
    weight = rng.normal(size=a.shape)
    x = Tensor(a)
    u, _, vh = x.svd(False)
    grad, = ((u @ vh) * Tensor(weight)).sum().gradient(x)
    def loss(z):
        left, _, right = np.linalg.svd(z, full_matrices=False)
        return ((left @ right) * weight).sum()
    np.testing.assert_allclose(grad.numpy(), _central_diff(a, loss), atol=1e-8, rtol=1e-7)


def test_svd_basis_projector_gradients():
    a = np.array([[1., 2., 3.], [-1., .5, 1.], [1., 0., 1.], [0., 1., 0.]])
    x = Tensor(a)
    u, _, vh = x.svd(False)
    # A common rotation of both bases cancels in the polar product, so
    # check individual sign-invariant left and right projectors as well.
    grad, = (u[0, 0].square() + vh[1, 0].square()).gradient(x)
    def loss(z):
        left, _, right = np.linalg.svd(z, full_matrices=False)
        return left[0, 0]**2 + right[1, 0]**2
    np.testing.assert_allclose(grad.numpy(), _central_diff(a, loss), atol=1e-8, rtol=1e-7)
