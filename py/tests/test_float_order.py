"""Public numerical contracts for floating-point evaluation and ordering."""
import numpy as np
import pytest

from polygrad import Tensor, TinyJit


@pytest.mark.parametrize('dtype,bits,exponent', [('float32', 24, 80), ('float64', 53, 600)])
def test_float_constant_stays_with_its_operand(dtype, bits, exponent):
    def filled(value):
        return Tensor(np.full(4, value, dtype=dtype)).realize()

    a, b = filled(2.**bits), filled(-2.**bits)
    for result in ((a + 1) - a, (a + 1) + b, b + (a + 1)):
        np.testing.assert_array_equal(result.numpy(), 0.)
    # Moving the constant to the end would hide the overflow.
    scale = 2.**exponent
    x, y = filled(scale), filled(1/scale)
    for result in ((x * scale) * y, y * (x * scale)):
        np.testing.assert_array_equal(result.numpy(), np.inf)


def test_fused_division_by_product_factor():
    x = Tensor([1., 2., -13., 43., 3.]).realize()
    y = Tensor([0., np.inf, -np.inf, -0., 2.]).realize()
    for stored in (False, True):
        product = (x*y).realize() if stored else x*y
        np.testing.assert_array_equal((product/y).numpy(), [np.nan, np.nan, np.nan, np.nan, 3.])


@pytest.mark.parametrize('dtype,bits', [('float16', 11), ('float32', 24), ('float64', 53)])
def test_repeated_float_add_rounds_each_sum(dtype, bits):
    # At the precision boundary, adding one twice can differ from adding two.
    a = np.array([2**bits, -(2**bits + 2)], dtype=dtype)
    y, x = Tensor(a).realize(), Tensor(np.ones_like(a)).realize()
    # Half arithmetic can run at float32 width. Compare repeated and distinct
    # inputs in the same fused expression so the backend uses the same width.
    z = Tensor(np.ones_like(a)).realize()
    expected = ((y + x) + z).numpy()
    if dtype != 'float16':
        np.testing.assert_array_equal(expected, (a + 1) + 1)
    np.testing.assert_array_equal(((y + x) + x).numpy(), expected)



@pytest.mark.parametrize('dtype,large,small', [('float32', 80, -100), ('float64', 600, -800)])
def test_floating_operand_grouping(dtype, large, small):
    # Each input is a separate buffer. Only the left-associated product overflows.
    hi, lo = 2.**large, 2.**small
    a, b, c = (Tensor(np.full(4, value, dtype=dtype)).realize() for value in (hi, hi, lo))
    np.testing.assert_array_equal((a * (b * c)).numpy(), 2.**(2*large + small))
    np.testing.assert_array_equal(((a * b) * c).numpy(), np.inf)

    neg, one = (Tensor(np.full(4, value, dtype=dtype)).realize() for value in (-hi, 1.))
    np.testing.assert_array_equal((a + (neg + one)).numpy(), 0.)
    np.testing.assert_array_equal(((a + neg) + one).numpy(), 1.)


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
@pytest.mark.parametrize('axis,descending', [(1, False), (1, True), (0, False), (0, True)])
def test_stable_float_sort_and_nan_argmax(dtype, axis, descending):
    data = np.array([[3, np.nan, -0., np.inf, -np.inf, 0., np.nan],
                     [np.nan, 3, 1, 3, -0., -0., 0.],
                     [np.nan] * 7], dtype=dtype)
    values, indices = Tensor(data).sort(dim=axis, descending=descending)
    expected = np.argsort(-data if descending else data, axis=axis, kind='stable')
    if descending:
        # Keep original order within the NaNs and within equal numeric values.
        order = np.argsort(~np.isnan(np.take_along_axis(data, expected, axis)), axis=axis, kind='stable')
        expected = np.take_along_axis(expected, order, axis)
    np.testing.assert_array_equal(indices.numpy(), expected)
    actual = values.numpy()
    wanted = np.take_along_axis(data, expected, axis)
    np.testing.assert_array_equal(actual, wanted)
    np.testing.assert_array_equal(np.signbit(actual[wanted == 0]), np.signbit(wanted[wanted == 0]))
    np.testing.assert_array_equal(Tensor(data).argmax(axis=axis).numpy(), np.argmax(data, axis=axis))


def test_nan_selection_on_jit_replay():
    select = TinyJit(lambda x: x.argmax())
    for i in [3, 1, 2, 0, 3]:
        data = np.arange(4, dtype='float32')
        data[i] = np.nan
        assert select(Tensor(data).realize()).item() == i


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
def test_floating_acosh_domain_and_extrema(dtype):
    t = np.dtype(dtype).type
    data = np.array([-np.inf, -32768., -2., 0., np.nextafter(t(1), t(0)), 1.,
                     np.nextafter(t(1), t(2)), 1.5, 2., np.finfo(t).max, np.inf, np.nan], dtype=t)
    with np.errstate(invalid='ignore'):
        expected = np.arccosh(data.astype(np.float64)).astype(t)
    np.testing.assert_allclose(Tensor(data).acosh().numpy(), expected,
                               rtol={'float16': 1e-3, 'float32': 2e-6, 'float64': 3e-14}[dtype], atol=0)
    crossover = t(1 + 2 * (2**-11 if t is np.float64 else 2**-6))
    points = np.array([1.25, np.nextafter(crossover, t(1)), crossover,
                       np.nextafter(crossover, t(2)), 2., 90., np.finfo(t).max], dtype=t)
    x = Tensor(points)
    result = x.acosh()
    np.testing.assert_allclose(result.numpy(), np.arccosh(points.astype(np.float64)).astype(t),
                               rtol={'float16': 1e-3, 'float32': 2e-6, 'float64': 3e-14}[dtype], atol=0)
    result.sum().backward()
    # Factor the denominator to keep the independent oracle finite at max.
    ref = points.astype(np.float64)
    expected_grad = (1/np.sqrt(ref-1))/np.sqrt(ref+1)
    actual_grad = x.grad.numpy()
    # Some device modes flush subnormal gradients at the dtype maximum.
    normal = expected_grad >= np.finfo(t).tiny
    np.testing.assert_allclose(actual_grad[normal], expected_grad[normal],
                               rtol=max(0.002, 8*np.finfo(t).eps), atol=0)
    assert np.all(np.isfinite(actual_grad[~normal]))


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
def test_acosh_backward_reference_on_negative_inputs(dtype):
    t = np.dtype(dtype).type
    data = np.array([-np.inf, -300., -2., np.nextafter(t(-1), t(-2)), -1., -.5, 0.,
                     np.nextafter(t(1), t(0)), 1., 2., 300., np.inf, np.nan], dtype=t)
    x = Tensor(data)
    y = x.acosh()
    y.sum().backward()
    absolute = np.abs(data.astype(np.float64))
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = (1/np.sqrt(absolute - 1))/np.sqrt(absolute + 1)
    np.testing.assert_allclose(x.grad.numpy(), expected,
                               rtol=max(.002, 8*np.finfo(t).eps), atol=0)
    assert np.isnan(y.numpy()[data < 1]).all()


def test_acosh_preserves_curvature_on_both_branches():
    data = np.array([-2., -1.25, 1.25, 2.], np.float32)
    x = Tensor(data)
    g, = x.acosh().sum().gradient(x)
    h, = g.sum().gradient(x)
    np.testing.assert_allclose(h.numpy(), -data/(data**2-1)**1.5, rtol=2e-5)


@pytest.mark.parametrize('length', [32, 63, 64, 65, 129, 256])
@pytest.mark.parametrize('descending', [False, True])
def test_sort_across_packed_record_boundary(length, descending):
    rng = np.random.default_rng(42)
    a = rng.integers(-4, 5, (length, 2)).astype('float32')
    a[::7, 0] = np.nan
    a[::5, 1] = -np.inf
    a[1::9, 0] = -0.
    key = np.where(np.isnan(a), np.inf if not descending else -np.inf, -a if descending else a)
    order = np.argsort(key, axis=0, kind='stable')
    # Distinguish infinities from NaNs even at a run/padding boundary.
    nan = np.isnan(np.take_along_axis(a, order, axis=0))
    order = np.take_along_axis(order, np.argsort(~nan if descending else nan, axis=0, kind='stable'), axis=0)
    x = Tensor(a)
    values, indices = x.sort(dim=0, descending=descending)
    np.testing.assert_array_equal(indices.numpy(), order)
    expected = np.take_along_axis(a, order, axis=0)
    actual = values.numpy()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_sort_gradient_uses_original_stable_position():
    x = Tensor([2., 0., -0., 1.])
    y = x.sort()[0]
    (y * Tensor([1., 2., 3., 4.])).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [4, 1, 2, 3])


def test_packed_sort_gradient_follows_stable_indices():
    # Cross several merge stages and padding with equal keys and distinct upstream gradients.
    a = np.resize(np.array([2., 0., -0., 1., -1.], dtype=np.float32), 129)
    weights = np.arange(1, a.size + 1, dtype=np.float32)
    order = np.argsort(a, kind='stable')
    expected_grad = np.empty_like(weights)
    expected_grad[order] = weights
    x = Tensor(a)
    values, indices = x.sort()
    (values * Tensor(weights)).sum().backward()
    np.testing.assert_array_equal(indices.numpy(), order)
    np.testing.assert_array_equal(x.grad.numpy(), expected_grad)


def test_nan_arg_extrema_singleton_and_payloads():
    a = np.array([0xffc00123, 0x7f800000, 0x7fc00876, 0x80000000, 0], np.uint32).view(np.float32)
    x = Tensor(a)
    for descending, expected in [(False, [3, 4, 1, 0, 2]), (True, [0, 2, 1, 3, 4])]:
        v, i = x.sort(descending=descending)
        np.testing.assert_array_equal(i.numpy(), expected)
        np.testing.assert_array_equal(v.numpy().view(np.uint32), a[expected].view(np.uint32))
    y = Tensor(a[:, None])
    np.testing.assert_array_equal(y.argmax(axis=1).numpy(), np.zeros(5, np.int32))
    assert x.argmin().item() == 0


@pytest.mark.parametrize('descending', [False, True])
def test_integral_sort_occurrence_count_off_last_axis(descending):
    a = np.array([[3, 0], [1, 0], [3, 1]], dtype='int32')
    expected = np.argsort(-a if descending else a, axis=0, kind='stable')
    v, i = Tensor(a).sort(dim=0, descending=descending)
    np.testing.assert_array_equal(i.numpy(), expected)
    np.testing.assert_array_equal(v.numpy(), np.take_along_axis(a, expected, axis=0))


def test_float64_sort_stays_stable_across_digit_passes():
    rng = np.random.default_rng(42)
    a = rng.permutation(np.r_[1. + np.arange(60) * np.spacing(1.), [-1., -2., 0., -0., np.inf, np.nan, np.nan]])
    for descending in (False, True):
        v, i = Tensor(a).sort(descending=descending)
        order = np.argsort(-a if descending else a, kind='stable')
        if descending:
            order = np.r_[order[np.isnan(a[order])], order[~np.isnan(a[order])]]
        np.testing.assert_array_equal(i.numpy(), order)
        np.testing.assert_array_equal(v.numpy().view('uint64'), a[order].view('uint64'))
