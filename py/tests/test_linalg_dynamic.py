"""Bounded RHS columns and batch axes must survive triangular solve capture."""
import numpy as np
import pytest
from polygrad import create


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('upper,transpose,unit', [(False, False, False), (True, False, False), (False, True, False), (True, True, True)])
def test_triangular_solve_symbolic_shapes(dtype, batched, upper, transpose, unit):
    with create(device='cpu', logical='always') as rt:
        batch = rt.Variable('solve_batch', 1, 4).bind(1)
        columns = rt.Variable('solve_columns', 1, 7).bind(1)
        a = rt.Tensor.empty(*(([batch] if batched else []) + [3, 3]), dtype=dtype)
        b = rt.Tensor.empty(3, columns, dtype=dtype)
        def program(a, b):
            x = a.triangular_solve(b, upper=upper, transpose_a=transpose, unit_diagonal=unit)
            loss = x.square().sum()
            ga, gb = loss.gradient(a, b)
            return {'x': x, 'ga': ga, 'gb': gb}
        model = rt.Model.from_callable(program, inputs={'a': a, 'b': b})
        try:
            rng = np.random.default_rng(73)
            for n, c in [(1, 1), (4, 7), (2, 3), (1, 1)]:
                aa = rng.normal(size=([n] if batched else []) + [3, 3]).astype(dtype) * .15
                aa = np.triu(aa) if upper else np.tril(aa)
                aa[..., np.arange(3), np.arange(3)] = 2.
                bb = rng.normal(size=(3, c)).astype(dtype)
                effective = aa.copy()
                if unit: effective[..., np.arange(3), np.arange(3)] = 1.
                if transpose: effective = effective.swapaxes(-1, -2)
                expected = np.linalg.solve(effective, np.broadcast_to(bb, effective.shape[:-2]+bb.shape))
                gb = np.linalg.solve(effective.swapaxes(-1, -2), 2*expected)
                ga = -gb @ expected.swapaxes(-1, -2)
                if transpose: ga = ga.swapaxes(-1, -2)
                ga = np.triu(ga) if upper else np.tril(ga)
                if unit: ga[..., np.arange(3), np.arange(3)] = 0.
                if batched: gb = gb.sum(axis=0)
                out = model.forward(a=aa, b=bb)
                for key, value in [('x', expected), ('ga', ga), ('gb', gb)]:
                    np.testing.assert_allclose(out[key], value, rtol=3e-5 if dtype=='float32' else 3e-12, atol=3e-6 if dtype=='float32' else 3e-12)
        finally: model.dispose()
