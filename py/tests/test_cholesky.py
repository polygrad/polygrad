"""Polygrad's lower-triangle Cholesky contract (no pinned Tinygrad counterpart)."""
import numpy as np
import pytest

from polygrad import create


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("batch,n", [((), 1), ((), 4), ((2,), 5), ((), 16)])
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_lower_triangle_values_and_derivatives(dtype, batch, n, upper):
    rng = np.random.default_rng(515)
    r = rng.normal(size=(*batch, n, n))
    a = (r @ r.swapaxes(-1, -2) + np.eye(n) * 2).astype(dtype)
    expected = np.linalg.cholesky(a)
    if upper:
        expected = expected.swapaxes(-1, -2)
    poisoned = a.copy()
    rows, columns = np.triu_indices(n, 1)
    poisoned[..., rows, columns] = np.nan
    with create(device="CPU", logical="always") as rt:
        x = rt.Tensor(poisoned, dtype=dtype)
        l = x.cholesky(upper=upper)
        np.testing.assert_allclose(l.numpy(), expected,
                                   rtol=2e-5 if dtype == "float32" else 2e-12,
                                   atol=2e-6 if dtype == "float32" else 2e-12)
        gradient, = l.sum().gradient(x)
        grad = gradient.numpy()
        assert np.isfinite(grad).all()
        assert (grad[..., rows, columns] == 0).all()
        if dtype == "float64":
            for i, j in [(0, 0), (n - 1, 0), (n - 1, n - 1)]:
                plus, minus = a.copy(), a.copy()
                plus[..., i, j] += 1e-5
                minus[..., i, j] -= 1e-5
                reference = (np.linalg.cholesky(plus).sum(axis=(-2, -1)) -
                             np.linalg.cholesky(minus).sum(axis=(-2, -1))) / 2e-5
                np.testing.assert_allclose(grad[..., i, j], reference, rtol=2e-7, atol=2e-8)


def test_cholesky_scale_second_derivative():
    # Cholesky(exp(t)*A) = exp(t/2)*Cholesky(A), including batch reductions.
    a = np.array([[[4., 1.], [1., 3.]], [[2., -.5], [-.5, 1.]]])
    with create(device="CPU", logical="always") as rt:
        t = rt.Tensor([.3], dtype="float64")
        x = rt.Tensor(a, dtype="float64") * t.exp()
        y = x.cholesky().sum()
        g, = y.gradient(t)
        h, = g.sum().gradient(t)
        expected = np.linalg.cholesky(a).sum() * np.exp(.15)
        np.testing.assert_allclose([y.item(), g.item(), h.item()],
                                   [expected, expected / 2, expected / 4], rtol=1e-12)
