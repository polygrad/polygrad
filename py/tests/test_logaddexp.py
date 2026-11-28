"""Tail accuracy and derivative contracts of the shared logaddexp composition."""

import numpy as np
import pytest

from polygrad import Runtime, can_run


@pytest.fixture(params=['CPU', 'INTERP', 'CUDA'])
def runtime(request):
    if not can_run(device=request.param):
        pytest.skip(f'{request.param} cannot execute')
    with Runtime(device=request.param, logical='always') as rt:
        yield rt


@pytest.fixture(params=['float32', 'float64'])
def precision(request):
    return request.param, 1e-5 if request.param == 'float32' else 3e-13


def test_logsigmoid_tail_values_and_curvature(runtime, precision):
    dtype, tol = precision
    # Include both sides of log1p's internal branch and the ordering tie at zero.
    values = np.array([-60, -30, -np.log(2)-1e-5, -np.log(2)+1e-5,
                       -np.log(16)-1e-5, -np.log(16)+1e-5, -1e-5, -0., 0., 1e-5,
                       np.log(16)-1e-5, np.log(16)+1e-5, np.log(2)-1e-5, np.log(2)+1e-5, 30, 60], dtype=dtype)
    x = runtime.Tensor(values).realize()
    y = x.logsigmoid()
    g, = y.sum().gradient(x)
    h, = g.sum().gradient(x)
    wide = values.astype(np.float64)
    e = np.exp(-np.abs(wide))
    np.testing.assert_allclose(y.numpy(), -np.logaddexp(0., -wide), rtol=tol, atol=0)
    np.testing.assert_allclose(g.numpy(), 1/(1+np.exp(wide)), rtol=tol, atol=0)
    np.testing.assert_allclose(h.numpy(), -e/(1+e)**2, rtol=tol*3, atol=0)


def test_logaddexp_broadcast_mixed_curvature(runtime, precision):
    dtype, tol = precision
    av = np.array([[0.], [2.]], dtype=dtype)
    bv = np.array([[0., -30., 30.]], dtype=dtype)
    a, b = runtime.Tensor(av).realize(), runtime.Tensor(bv).realize()
    out = a.logaddexp(b)
    ga, gb = out.sum().gradient(a, b)
    haa, hab = ga.sum().gradient(a, b)
    p = 1/(1+np.exp(bv.astype(float)-av))
    e = np.exp(-np.abs(av.astype(float)-bv))
    curvature = e/(1+e)**2
    np.testing.assert_allclose(out.numpy(), np.logaddexp(av.astype(float), bv), rtol=tol, atol=0)
    np.testing.assert_allclose(ga.numpy(), p.sum(axis=1, keepdims=True), rtol=tol, atol=0)
    np.testing.assert_allclose(gb.numpy(), (1-p).sum(axis=0, keepdims=True), rtol=tol, atol=tol)
    np.testing.assert_allclose(haa.numpy(), curvature.sum(axis=1, keepdims=True), rtol=tol*3, atol=0)
    np.testing.assert_allclose(hab.numpy(), -curvature.sum(axis=0, keepdims=True), rtol=tol*3, atol=0)


def test_softplus_scalar_and_tensor_beta(runtime, precision):
    dtype, tol = precision
    values = np.array([[-30.], [-1.], [0.], [1.], [30.]], dtype=dtype)
    x = runtime.Tensor(values).realize()
    for beta in (.5, 2., -.5, runtime.Tensor(np.array([[-.5, .5, 2.]], dtype=dtype)).realize()):
        bv = beta.numpy().astype(float) if not isinstance(beta, float) else beta
        z = values.astype(float)*bv
        expected = np.logaddexp(0., z)/bv
        y = x.softplus(beta)
        g, = y.sum().gradient(x)
        h, = g.sum().gradient(x)
        e = np.exp(-np.abs(z))
        np.testing.assert_allclose(y.numpy(), expected, rtol=tol, atol=0)
        np.testing.assert_allclose(g.numpy(), (1/(1+np.exp(-z))).sum(axis=1, keepdims=True), rtol=tol, atol=0)
        np.testing.assert_allclose(h.numpy(), (bv*e/(1+e)**2).sum(axis=1, keepdims=True), rtol=tol*3, atol=tol*1e-10)
        if not isinstance(beta, float):
            db, = y.sum().gradient(beta)
            reference = ((z/(1+np.exp(-z))-np.logaddexp(0., z))/bv**2).sum(axis=0, keepdims=True)
            np.testing.assert_allclose(db.numpy(), reference, rtol=tol*3, atol=tol)


def test_logaddexp_nonfinite_values_and_finite_operand_gradients(runtime, precision):
    dtype, tol = precision
    values = np.array([np.inf, -np.inf, np.nan, 0., 1., -60.], dtype=dtype)
    a = runtime.Tensor(values[:, None]).realize()
    b = runtime.Tensor(values[None, :]).realize()
    with np.errstate(invalid='ignore'):
        expected = np.logaddexp(values[:, None].astype(float), values[None, :])
    np.testing.assert_allclose(a.logaddexp(b).numpy(), expected, rtol=tol, atol=0)
    x = runtime.Tensor(np.array([-60., 0., 60.], dtype=dtype)).realize()
    for other, derivative in ((np.inf, 0.), (-np.inf, 1.)):
        g, = x.logaddexp(other).sum().gradient(x)
        np.testing.assert_array_equal(g.numpy(), np.full(3, derivative))


@pytest.mark.parametrize('dtype,tol', [('float16', .002), ('bfloat16', .015)])
def test_logsigmoid_low_precision_result_dtype(runtime, dtype, tol):
    values = np.array([-8., -1., 0., 1., 8.], dtype='float32')
    x = runtime.Tensor(values).cast(dtype).realize()
    y = x.logsigmoid()
    assert y.dtype == x.dtype
    np.testing.assert_allclose(y.cast('float32').numpy(), -np.logaddexp(0., -values.astype(float)), rtol=tol, atol=0)


def test_logsigmoid_portable_model_roundtrip(runtime):
    values = np.array([-30., 0., 30., 60.], dtype='float32')
    x = runtime.Tensor(values).realize()
    model = runtime.Model.from_bindings([('x', 'input', x), ('y', 'output', x.logsigmoid())],
                                       [{'name': 'forward', 'inputs': ['x'], 'outputs': ['y']}])
    restored = None
    try:
        restored = runtime.Model.load(model.save())
        for current in (model, restored):
            np.testing.assert_allclose(current.forward(x=values)['y'], -np.logaddexp(0., -values.astype(float)), rtol=1e-5, atol=0)
    finally:
        if restored is not None:
            restored.dispose()
        model.dispose()


def test_log1p_short_interval_values_and_curvature(runtime, precision):
    dtype, _ = precision
    tol = 2e-6 if dtype == 'float32' else 3e-14
    dt = np.dtype(dtype).type
    values = list(np.r_[-np.geomspace(1e-20, .99, 80),
                       np.geomspace(1e-20, 100, 80), -0., 0.])
    for boundary in (-1/16, 1/16):
        values.extend([np.nextafter(dt(boundary), dt(-np.inf)), dt(boundary),
                       np.nextafter(dt(boundary), dt(np.inf))])
    values = np.asarray(values, dtype=dtype)
    x = runtime.Tensor(values).realize()
    y = x.log1p()
    g, = y.sum().gradient(x)
    h, = g.sum().gradient(x)
    wide = values.astype(float)
    np.testing.assert_allclose(y.numpy(), np.log1p(wide), rtol=tol, atol=0)
    np.testing.assert_allclose(g.numpy(), 1/(1+wide), rtol=tol, atol=0)
    np.testing.assert_allclose(h.numpy(), -1/(1+wide)**2, rtol=tol, atol=0)
    np.testing.assert_array_equal(np.signbit(y.numpy()[values == 0]), np.signbit(values[values == 0]))


@pytest.mark.parametrize('dtype', ['bool', 'int8', 'uint8', 'int16', 'uint16',
                                  'int32', 'uint32', 'int64', 'uint64'])
def test_logaddexp_integral_inputs_promote_before_subtraction(runtime, dtype):
    if dtype == 'bool':
        av, bv = [False, False, True, True], [False, True, False, True]
    else:
        bounds = np.iinfo(dtype)
        av = [0, 1, bounds.min, bounds.max]
        bv = [1, 0, bounds.max, bounds.min]
    av, bv = np.asarray(av, dtype=dtype), np.asarray(bv, dtype=dtype)
    a, b = runtime.Tensor(av).realize(), runtime.Tensor(bv).realize()
    y = a.logaddexp(b)
    promoted = a.cast('float32').logaddexp(b.cast('float32'))
    # The subtraction must be floating in both retained roots, not merely
    # widened later at exp. Integer wrap semantics themselves stay unchanged.
    assert y.uop.raw == promoted.uop.raw
    assert y.uop_logical.raw == promoted.uop_logical.raw
    assert y.dtype == promoted.dtype
    expected = np.logaddexp(av.astype(float), bv.astype(float))
    np.testing.assert_allclose(y.numpy(), expected, rtol=2e-6, atol=0)
    np.testing.assert_allclose(a.logaddexp(1).numpy(), np.logaddexp(av.astype(float), 1), rtol=2e-6, atol=0)


@pytest.mark.parametrize('left,right,result', [
    ('int8', 'uint8', 'float32'), ('uint8', 'int64', 'float32'),
    ('uint8', 'float16', 'float16'), ('int32', 'float32', 'float32'),
    ('uint64', 'float64', 'float64'), ('float64', 'uint8', 'float64'),
])
def test_logaddexp_mixed_compute_dtype_and_broadcast(runtime, left, right, result):
    av, bv = np.array([[0], [3]], dtype=left), np.array([[1, 0, 2]], dtype=right)
    a, b = runtime.Tensor(av).realize(), runtime.Tensor(bv).realize()
    y = a.logaddexp(b)
    expected_graph = a.cast(result).logaddexp(b.cast(result))
    assert y.uop.raw == expected_graph.uop.raw
    assert y.uop_logical.raw == expected_graph.uop_logical.raw
    assert y.dtype == expected_graph.dtype
    np.testing.assert_allclose(y.numpy(), np.logaddexp(av.astype(float), bv.astype(float)),
                               rtol=.002 if result == 'float16' else 2e-6, atol=0)


@pytest.mark.parametrize('dtype', ['bool', 'int8', 'uint8', 'int16', 'uint16',
                                  'int32', 'uint32', 'int64', 'uint64'])
def test_logsigmoid_integral_inputs_promote_before_negation(runtime, dtype):
    if dtype == 'bool':
        values = [False, True]
    else:
        bounds = np.iinfo(dtype)
        values = [bounds.min, 0, 1, bounds.max]
    values = np.asarray(values, dtype=dtype)
    x = runtime.Tensor(values).realize()
    y = x.logsigmoid()
    promoted = x.cast('float32').logsigmoid()
    assert y.uop.raw == promoted.uop.raw
    assert y.uop_logical.raw == promoted.uop_logical.raw
    assert y.dtype == promoted.dtype
    expected = -np.logaddexp(0., -values.astype(float)).astype('float32')
    np.testing.assert_allclose(y.numpy(), expected, rtol=2e-6, atol=0)


@pytest.mark.parametrize('dtype', ['bool', 'int8', 'uint8', 'int16', 'uint16',
                                  'int32', 'uint32', 'int64', 'uint64'])
@pytest.mark.parametrize('weighted', [False, True])
def test_bce_logits_integral_inputs_promote_before_negation(runtime, dtype, weighted):
    values = [False, True] if dtype == 'bool' else [np.iinfo(dtype).min, 0, 1, np.iinfo(dtype).max]
    values = np.asarray(values, dtype=dtype)[:, None]
    x = runtime.Tensor(values).realize()
    labels = np.array([[0., 1.]], dtype='float32')
    target = runtime.Tensor(labels).realize()
    weight = runtime.Tensor(np.array([.5, 3.], dtype='float32')).realize() if weighted else None
    wide = values.astype(float)
    expected = (1-labels)*np.logaddexp(0., wide) + labels*np.logaddexp(0., -wide)*(3 if weighted else 1)
    for reduction in ('none', 'sum', 'mean'):
        y = x.binary_crossentropy_logits(target, reduction=reduction, pos_weight=weight)
        promoted = x.cast('float32').binary_crossentropy_logits(target, reduction=reduction, pos_weight=weight)
        assert y.uop.raw == promoted.uop.raw
        assert y.uop_logical.raw == promoted.uop_logical.raw
        result = expected if reduction == 'none' else getattr(expected, reduction)()
        np.testing.assert_allclose(y.numpy(), result.astype('float32'), rtol=2e-6, atol=0)


def test_softplus_nonfinite_limits_and_tie(runtime, precision):
    dtype, tol = precision
    values = np.array([-np.inf, -60., -0., 0., 60., np.inf, np.nan], dtype=dtype)
    x = runtime.Tensor(values).realize()
    for beta in (.5, 1., -2.):
        y = x.softplus(beta)
        g, = y.sum().gradient(x)
        h, = g.sum().gradient(x)
        z = values.astype(float)*beta
        e = np.exp(-np.abs(z))
        with np.errstate(invalid='ignore'):
            expected = np.logaddexp(0., z)/beta
            dg = np.where(z < 0, e/(1+e), 1/(1+e))
        # A beta of -2 reaches exp(-120), below even the FP32 subnormal range.
        # Round the analytic reference to the result dtype without an absolute tolerance.
        expected, dg = expected.astype(dtype), dg.astype(dtype)
        curvature = (beta*e/(1+e)**2).astype(dtype)
        actual = y.numpy()
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=0)
        np.testing.assert_array_equal(np.signbit(actual[:-1]), np.signbit(expected[:-1]))
        # NaN derivatives are unspecified. Include both infinite limits and ties.
        np.testing.assert_allclose(g.numpy()[:-1], dg[:-1], rtol=tol, atol=0)
        np.testing.assert_allclose(h.numpy()[:-1], curvature[:-1], rtol=tol*3, atol=0)
