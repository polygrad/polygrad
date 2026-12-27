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
    ties = runtime.Tensor(np.array([np.inf, -np.inf, 0.], dtype=dtype)).realize()
    other = ties.clone().realize()
    for g in ties.logaddexp(other).sum().gradient(ties, other):
        np.testing.assert_array_equal(g.numpy(), [np.nan, np.nan, 0.5])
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


@pytest.mark.parametrize('op', ['atanh', 'asinh', 'acosh', 'sinh', 'cosh', 'softsign'])
@pytest.mark.parametrize('dtype', ['bool', 'int8', 'uint8', 'int16', 'uint16',
                                   'int32', 'uint32', 'int64', 'uint64'])
def test_hyperbolic_integral_inputs_promote_before_arithmetic(runtime, op, dtype):
    if dtype == 'bool':
        values = np.array([False, True], dtype=dtype)
    elif dtype.startswith('u'):
        hi = int(np.iinfo(dtype).max)
        values = np.array([0, 1, 2, 16, 20, min(255, hi), hi], dtype=dtype)
    else:
        info = np.iinfo(dtype)
        values = np.array([info.min, -20, -2, -1, 0, 1, 2, 20, info.max], dtype=dtype)
    x = runtime.Tensor(values).realize()
    y = getattr(x, op)()
    if op not in ('asinh', 'acosh'):
        promoted = getattr(x.cast('float32'), op)()
        assert y.uop.raw == promoted.uop.raw
        assert y.uop_logical.raw == promoted.uop_logical.raw
        assert y.dtype == promoted.dtype
    wide = values.astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        if op == 'softsign':
            expected = (wide / (1.0 + np.abs(wide))).astype(np.float32)
        elif op in ('asinh', 'acosh'):
            expected = getattr(np, 'arc' + op[1:])(wide).astype(np.float32)
        else:
            expected = getattr(np, op)(values.astype(np.float32))
    actual = y.numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, equal_nan=True)


@pytest.mark.parametrize('dtype', ['bool', 'int8', 'uint8', 'int16', 'uint16',
                                   'int32', 'uint32', 'int64', 'uint64'])
def test_hardswish_integral_inputs(runtime, dtype):
    if dtype == 'bool':
        values = [False, True]
    else:
        info = np.iinfo(dtype)
        values = [v for v in (info.min, -3, -2, -1, 0, 1, 2, 3, 125, info.max)
                  if int(info.min) <= v <= int(info.max)]
    x = runtime.Tensor(np.array(values, dtype=dtype)).realize()
    y = x.hardswish()
    promoted = x.cast('float32').hardswish()
    assert y.uop.raw == promoted.uop.raw
    assert y.uop_logical.raw == promoted.uop_logical.raw
    assert y.dtype == promoted.dtype
    # Python integers keep the activation's endpoints independent of tensor overflow.
    expected = [0 if v <= -3 else v if v >= 3 else v * (v + 3) / 6 for v in values]
    np.testing.assert_allclose(y.numpy(), np.asarray(expected, dtype='float32'), rtol=2e-7, atol=0)


@pytest.mark.parametrize('dtype', ['bool', 'int8', 'uint8', 'int16', 'uint16',
                                   'int32', 'uint32', 'int64', 'uint64'])
def test_bce_integral_targets_promote_before_negation(runtime, dtype):
    labels = np.array([False, True] if dtype == 'bool' else [0, 1], dtype=dtype)
    probs = np.array([0.25, 0.5], dtype=np.float32)
    x = runtime.Tensor(probs).realize()
    target = runtime.Tensor(labels).realize()
    expected = -(labels.astype(float) * np.log(probs.astype(float)) +
                 (1.0 - labels.astype(float)) * np.log(1.0 - probs.astype(float)))
    for reduction in ('none', 'sum', 'mean'):
        y = x.binary_crossentropy(target, reduction=reduction)
        promoted = x.binary_crossentropy(target.cast('float32'), reduction=reduction)
        assert y.uop.raw == promoted.uop.raw
        assert y.uop_logical.raw == promoted.uop_logical.raw
        want = expected if reduction == 'none' else getattr(expected, reduction)()
        np.testing.assert_allclose(y.numpy(), np.asarray(want, dtype=np.float32), rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize('x_dtype,t_dtype,out_dtype', [
    ('float16', 'uint8', 'float16'),
    ('float64', 'uint8', 'float64'),
    ('uint8', 'uint8', 'float32'),
    ('bool', 'bool', 'float32'),
])
def test_bce_mixed_and_both_integral_dtypes(runtime, x_dtype, t_dtype, out_dtype):
    x_val = np.array([0.5, 0.25], dtype=x_dtype) if x_dtype.startswith('float') else np.array([1, 0], dtype=x_dtype)
    t_val = np.array([1, 0], dtype=t_dtype)
    x = runtime.Tensor(x_val).realize()
    target = runtime.Tensor(t_val).realize()
    y = x.binary_crossentropy(target, reduction='none')
    assert y.dtype == x.cast(out_dtype).dtype
    if x_dtype.startswith('float'):
        wide_x = x_val.astype(float)
        wide_t = t_val.astype(float)
        expected = -(wide_t * np.log(wide_x) + (1.0 - wide_t) * np.log(1.0 - wide_x))
        tol = 2e-3 if out_dtype == 'float16' else 1e-6
        np.testing.assert_allclose(y.cast('float64').numpy(), expected, rtol=tol, atol=tol)
    else:
        np.testing.assert_array_equal(y.numpy(), [0., 0.])


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
def test_bce_probability_limits(runtime, dtype):
    # Check both derivatives, including the finite contribution from the
    # complementary log term when the other term reaches its floor.
    p = np.array([0., 1., 0., 1., 0., 1., 2.**-15, .125, .75], dtype)
    t = np.array([0., 1., 1., 0., .25, .75, .5, .25, .75], dtype)
    x, y = runtime.Tensor(p).realize(), runtime.Tensor(t).realize()
    loss = x.binary_crossentropy(y, reduction='none')
    dx, dy = loss.sum().gradient(x, y)
    loss.realize(dx, dy)
    a, b = p.astype(float), t.astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        lp, ln = np.maximum(np.log(a), -100), np.maximum(np.log1p(-a), -100)
        slope = np.where(a == 0, 0, -b / a) + np.where(a == 1, 0, (1-b) / (1-a))
    tol = {'float16': 1e-3, 'float32': 2e-6, 'float64': 1e-12}[dtype]
    for tensor, expected in ((loss, -b*lp - (1-b)*ln), (dx, slope), (dy, ln-lp)):
        np.testing.assert_allclose(tensor.numpy(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize('dtype,prob', [('float16', 2.**-17), ('float32', 2.**-129)])
def test_bce_scaled_probability_gradient(runtime, dtype, prob):
    # 1/p overflows, but the upstream scale makes the derivative fit.
    for n, reduction in ((4, 'mean'), (64, 'mean'), (4, 'sum')):
        p = runtime.Tensor(np.full(n, prob, dtype)).realize()
        t = runtime.Tensor(np.ones(n, dtype)).realize()
        loss = p.binary_crossentropy(t, reduction=reduction)
        if reduction == 'sum':
            loss = loss / n
        grad, = loss.gradient(p)
        loss.realize(grad)
        np.testing.assert_array_equal(grad.numpy(), np.full(n, -1. / n / prob, dtype))


def test_bce_mixed_precision_gradient_range(runtime):
    p = runtime.Tensor(np.array([2.**-130, .25, 1.], 'float32')).realize()
    t = runtime.Tensor(np.array([1., .5, 1.], 'float64')).realize()
    loss = p.binary_crossentropy(t, reduction='sum')
    grad, = loss.gradient(p)
    loss.realize(grad)
    np.testing.assert_allclose(grad.numpy(), [-np.finfo('float32').max, -4./3, -1.], rtol=2e-6)


def test_bce_broadcast_gradient_before_narrowing(runtime):
    # Both terms fit in half separately. Their sum only fits in float.
    half = runtime.Tensor(np.array([2.**-16], 'float16')).realize()
    p = half.float()
    y = runtime.Tensor(np.array([[.75], [.5]], 'float16')).realize()
    total = p.binary_crossentropy(y, reduction='sum')
    wide, narrow = total.gradient(p, half)
    direct, = half.binary_crossentropy(y, reduction='sum').gradient(half)
    wide.realize(narrow, direct)
    np.testing.assert_allclose(wide.numpy(), [-81919.25], rtol=2e-6)
    np.testing.assert_array_equal(direct.numpy(), [0.])
    # Casting to float before BCE makes the later half conversion an
    # ordinary cast, with the same overflow as any other backward pass.
    np.testing.assert_array_equal(narrow.numpy(), [-np.inf])



@pytest.mark.parametrize("view", [lambda x: x, lambda x: x.T, lambda x: x.flip(1),
                                  lambda x: x.contiguous(), lambda x: x.double()])
def test_bce_explicit_float_gradient(runtime, view):
    half = runtime.Tensor(np.full((2, 2), 2.**-19, 'float16')).realize()
    p = view(half.float())
    y = runtime.Tensor([1.]).realize()
    wide, narrow = p.binary_crossentropy(y, reduction='sum').gradient(p, half)
    np.testing.assert_array_equal(wide.numpy(), np.full((2, 2), -2.**19))
    np.testing.assert_array_equal(narrow.numpy(), np.full((2, 2), -np.inf))


@pytest.mark.parametrize("wide", [False, True])
def test_bce_shared_probability_views(runtime, wide):
    T = runtime.Tensor
    x = T(np.full((2, 2), 2.**-16, "float16")).realize()
    p = x.float() if wide else x

    def loss(view, label):
        return view.binary_crossentropy(T(np.full((2, 2), label, "float16")), reduction="sum")

    for view in (p, p.T, p.flip(1)):
        # Each loss produces a representable derivative. Adding the two
        # follows ordinary half arithmetic, including overflow.
        for sign, expected in ((1, -np.inf), (-1, -16384.)):
            total = loss(p, .75) + sign * loss(view, .5)
            g, = total.gradient(x)
            assert g.dtype == x.dtype
            np.testing.assert_array_equal(g.numpy(), np.full((2, 2), expected))
        # One derivative overflows at the BCE boundary only for a half input.
        g, = (loss(p, 1.) - loss(view, .75)).gradient(x)
        np.testing.assert_array_equal(g.numpy(), np.full((2, 2), -16384. if wide else 49152.))
    # Ordinary cast gradients retain their original semantics.
    other, = (x.float() * 2.**17).sum().gradient(x)
    assert np.isposinf(other.numpy()).all()


def test_bce_float_gradient_overflow_after_broadcast(runtime):
    p = runtime.Tensor([2.**-127]).realize()
    y = runtime.Tensor(np.ones((4, 1), 'float32')).realize()
    grad, = p.binary_crossentropy(y, reduction='sum').gradient(p)
    np.testing.assert_array_equal(grad.numpy(), [-np.finfo('float32').max])


@pytest.mark.parametrize("factor", [1., -1., .25, 0., 4.])
def test_bce_half_overflow_after_scaling(runtime, factor):
    p = runtime.Tensor(np.array([2.**-19, 2.**-17, 2.**-15, 0., 1.], "float16")).realize()
    y = runtime.Tensor(np.array([1., 1., 1., 0., 1.], "float16")).realize()
    loss = p.binary_crossentropy(y, reduction="sum") * factor
    grad, = loss.gradient(p)
    loss.realize(grad)
    assert loss.item() == np.float16(51*np.log(2)*factor)
    expected = np.array([-2.**19, -2.**17, -2.**15, 1., -1.]) * factor
    expected[np.abs(expected) >= 65520.] = 0.
    np.testing.assert_array_equal(grad.numpy(), expected)


def test_bce_half_after_broadcast(runtime):
    p = runtime.Tensor(np.array([2.**-16], "float16")).realize()
    y = runtime.Tensor(np.array([[.75], [.5]], "float16")).realize()
    for reduction, expected in (("sum", 0.), ("mean", -40960.)):
        loss = p.binary_crossentropy(y, reduction=reduction)
        g, = loss.gradient(p)
        loss.realize(g)
        np.testing.assert_array_equal(g.numpy(), [expected])


def test_bce_saturated_sigmoid_half(runtime):
    x = runtime.Tensor(np.array([-16., -12., -11., 8., 17.], "float16")).realize()
    y = runtime.Tensor(np.ones(5, "float16")).realize()
    p = x.sigmoid()
    loss = p.binary_crossentropy(y, reduction="sum") / 64
    gx, gp = loss.gradient(x, p)
    loss.realize(p, gx, gp)
    probs = p.numpy().astype(float)
    expected = np.divide(-1., probs * 64, out=np.zeros_like(probs), where=probs != 0)
    expected[np.abs(expected) >= 65520.] = 0.
    np.testing.assert_allclose(gp.numpy(), expected, rtol=.002)
    np.testing.assert_allclose(gx.numpy(), expected * probs * (1.-probs), rtol=.002, atol=1e-7)
    assert np.isfinite(loss.item())


def test_bce_curvature_at_saturation(runtime):
    p = runtime.Tensor([0., 1., .25]).realize()
    t = runtime.Tensor([0., 1., .5]).realize()
    grad, = p.binary_crossentropy(t, reduction='sum').gradient(p)
    second, = grad.sum().gradient(p)
    np.testing.assert_allclose(second.numpy(), [1., 1., 80./9], rtol=2e-6)


def test_bce_broadcast_label_gradient(runtime):
    p = runtime.Tensor([0., 1., .25, .875]).realize()
    t = runtime.Tensor([[.1], [.5], [1.]]).realize()
    grad, = p.binary_crossentropy(t, reduction='sum').gradient(t)
    # Opposite saturated probabilities cancel before the broadcast reduction.
    np.testing.assert_allclose(grad.numpy(), np.full((3, 1), np.log(3./7)), atol=1e-6)


@pytest.mark.parametrize('dtype', ['float16', 'float32'])
@pytest.mark.parametrize('jit', [False, True])
def test_bce_sigmoid_training(runtime, dtype, jit):
    from polygrad import TinyJit

    # The first update saturates two predictions. The third one still trains.
    features = np.array([32., -40., 1.], dtype)
    w = runtime.Tensor(np.zeros_like(features)).realize()
    y = runtime.Tensor(np.array([1., 0., 1.], dtype)).realize()

    def step(x):
        loss = (w*x).sigmoid().binary_crossentropy(y)
        grad, = loss.gradient(w)
        loss.realize(grad)
        w.assign(w - .5*grad).realize()
        return loss

    run = TinyJit(step) if jit else step
    reference = np.zeros(3)
    for _ in range(4):
        z = reference * features
        expected = np.logaddexp(0., z * [-1., 1., -1.]).mean()
        reference -= .5 * features * (1/(1+np.exp(-z)) - [1., 0., 1.]) / 3
        loss = run(runtime.Tensor(features).realize())
        tol = 2e-3 if dtype == 'float16' else 2e-6
        np.testing.assert_allclose(loss.item(), expected, rtol=tol, atol=tol)
        np.testing.assert_allclose(w.numpy(), reference, rtol=tol, atol=tol)


def test_isclose_integral_preserves_large_integers_and_prevents_wrap(runtime):
    # Unsigned subtraction wraparound: uint8(0) vs uint8(1) with atol=2 must be True.
    a = runtime.Tensor(np.array([0, 1, 0, 255], dtype=np.uint8)).realize()
    b = runtime.Tensor(np.array([1, 0, 3, 253], dtype=np.uint8)).realize()
    np.testing.assert_array_equal(a.isclose(b, rtol=0.0, atol=2.0).numpy(), [True, True, False, True])
    np.testing.assert_array_equal(a.isclose(b, rtol=0.0, atol=0.5).numpy(), [False, False, False, False])

    # Signed extremes must not overflow in subtraction or abs(b).
    a8 = runtime.Tensor(np.array([-128, -128, 127], dtype=np.int8)).realize()
    b8 = runtime.Tensor(np.array([127, -128, -128], dtype=np.int8)).realize()
    np.testing.assert_array_equal(a8.isclose(b8, rtol=0.0, atol=254.0).numpy(), [False, True, False])
    np.testing.assert_array_equal(a8.isclose(b8, rtol=0.0, atol=255.0).numpy(), [True, True, True])

    # Large int32 values beyond float32 exact integer range remain distinguishable.
    a32 = runtime.Tensor(np.array([16777216, 16777216, 0, 0], dtype=np.int32)).realize()
    b32 = runtime.Tensor(np.array([16777217, 16777216, 16777217, 16777216], dtype=np.int32)).realize()
    np.testing.assert_array_equal(a32.isclose(b32, rtol=0.0, atol=0.0).numpy(), [False, True, False, False])
    np.testing.assert_array_equal(a32.isclose(b32, rtol=0.0, atol=16777216.0).numpy(), [True, True, False, True])

    # Large int64 / uint64 values remain distinguishable, including mixed int64/uint64.
    big = 1 << 60
    a64 = runtime.Tensor(np.array([big, big, -(1 << 63)], dtype=np.int64)).realize()
    b64 = runtime.Tensor(np.array([big + 1, big, (1 << 63) - 1], dtype=np.int64)).realize()
    np.testing.assert_array_equal(a64.isclose(b64, rtol=0.0, atol=0.0).numpy(), [False, True, False])
    np.testing.assert_array_equal(a64.isclose(b64, rtol=0.0, atol=1e20).numpy(), [True, True, True])

    s64 = runtime.Tensor(np.array([big, -1, -(1 << 63)], dtype=np.int64)).realize()
    u64 = runtime.Tensor(np.array([big + 1, 1, (1 << 64) - 1], dtype=np.uint64)).realize()
    np.testing.assert_array_equal(s64.isclose(u64, rtol=0.0, atol=0.0).numpy(), [False, False, False])
    np.testing.assert_array_equal(s64.isclose(u64, rtol=0.0, atol=2.0).numpy(), [True, True, False])
    np.testing.assert_array_equal(s64.isclose(u64, rtol=0.0, atol=1e20).numpy(), [True, True, True])

    # Narrower signed integers paired with uint64 in both operand orders.
    for s_dtype, s_vals, u_vals, want_exact in [
        (np.int32, [16777217, 16777216, -1], [16777216, 16777216, 0], [False, True, False]),
        (np.int16, [100, -1], [100, 0], [True, False]),
        (np.int8, [-128, 5], [0, 5], [False, True]),
    ]:
        st = runtime.Tensor(np.array(s_vals, dtype=s_dtype)).realize()
        ut = runtime.Tensor(np.array(u_vals, dtype=np.uint64)).realize()
        np.testing.assert_array_equal(st.isclose(ut, rtol=0.0, atol=0.0).numpy(), want_exact)
        np.testing.assert_array_equal(ut.isclose(st, rtol=0.0, atol=0.0).numpy(), want_exact)

    # Carry boundary at 2^64: -2 vs 2^64-1 is 2^64+1 apart (> 2^64), -1 vs 2^64-1 is exactly 2^64.
    carry_s = runtime.Tensor(np.array([-2, -1, -(1 << 63)], dtype=np.int64)).realize()
    carry_u = runtime.Tensor(np.array([(1 << 64) - 1, (1 << 64) - 1, (1 << 64) - 1], dtype=np.uint64)).realize()
    np.testing.assert_array_equal(carry_s.isclose(carry_u, rtol=0.0, atol=float(1 << 64)).numpy(), [False, True, False])
    # Next representable float32 above 2^64 is 2^64 + 2^41; float64 resolves 2^64 + 2^40 too.
    np.testing.assert_array_equal(carry_s.isclose(carry_u, rtol=0.0, atol=float((1 << 64) + (1 << 41))).numpy(), [True, True, False])
    atol_f64 = runtime.Tensor(np.array([(1 << 64) + (1 << 40)], dtype=np.float64)).realize()
    np.testing.assert_array_equal(carry_s.isclose(carry_u, rtol=0.0, atol=atol_f64).numpy(), [True, True, False])
    np.testing.assert_array_equal(carry_s.isclose(carry_u, rtol=0.0, atol=float(3 << 63)).numpy(), [True, True, True])

    # Mixed float / signed-min integer must not overflow abs(b) into negative tolerance.
    f32_min = runtime.Tensor(np.array([-2147483648.0, -128.0], dtype=np.float32)).realize()
    i32_min = runtime.Tensor(np.array([-2147483648, -128], dtype=np.int32)).realize()
    np.testing.assert_array_equal(f32_min.isclose(i32_min).numpy(), [True, True])
    f32_i8 = runtime.Tensor(np.array([-128.0], dtype=np.float32)).realize()
    i8_min = runtime.Tensor(np.array([-128], dtype=np.int8)).realize()
    np.testing.assert_array_equal(f32_i8.isclose(i8_min).numpy(), [True])

    # Bool and negative/NaN/Inf tolerances.
    ab = runtime.Tensor(np.array([False, True], dtype=np.bool_)).realize()
    bb = runtime.Tensor(np.array([True, True], dtype=np.bool_)).realize()
    np.testing.assert_array_equal(ab.isclose(bb, rtol=0.0, atol=0.5).numpy(), [False, True])
    np.testing.assert_array_equal(ab.isclose(bb, rtol=0.0, atol=1.0).numpy(), [True, True])
    np.testing.assert_array_equal(ab.isclose(bb, rtol=0.0, atol=-1.0).numpy(), [False, False])
    np.testing.assert_array_equal(ab.isclose(bb, rtol=0.0, atol=float('nan')).numpy(), [False, False])
    np.testing.assert_array_equal(ab.isclose(bb, rtol=0.0, atol=float('inf')).numpy(), [True, True])
