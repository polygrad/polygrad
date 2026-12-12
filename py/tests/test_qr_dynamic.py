"""Bounded-row R-only QR through the shared C Tensor program."""
import numpy as np
import pytest
from polygrad import Runtime


def check_r(a, r, tol=3e-5):
    assert r.shape == (*a.shape[:-2], a.shape[-1], a.shape[-1])
    assert np.isfinite(r).all()
    np.testing.assert_allclose(np.tril(r, -1), 0, atol=tol)
    np.testing.assert_allclose(r.swapaxes(-1, -2) @ r, a.swapaxes(-1, -2) @ a,
                               rtol=tol, atol=tol)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('columns,batched,transpose', [(1, False, False), (3, False, False),
                                                      (3, True, False), (3, False, True)])
def test_qr_dynamic_rows_checkpoint(dtype, columns, batched, transpose):
    with Runtime(device='CPU', logical='always') as rt:
        rows = rt.Variable('rows', columns, columns + 5).bind(columns)
        prefix = (2,) if batched else ()
        shape = (*prefix, columns, rows) if transpose else (*prefix, rows, columns)
        x = rt.Tensor.empty(*shape, dtype=dtype)
        model = rt.Model(lambda x: (x.transpose(-2, -1) if transpose else x).qr('r'), inputs={'x': x})
        try:
            for i, count in enumerate([columns, columns + 5, columns + 2, columns]):
                a = np.random.default_rng(count).normal(size=(*prefix, count, columns)).astype(dtype)
                data = np.ascontiguousarray(a.swapaxes(-1, -2)) if transpose else a
                r = model.forward(x=data)['output']
                check_r(a, r)
                expected = np.linalg.qr(a, mode='r')
                # QR signs are not unique across implementations.
                normalize = lambda v: np.where(v.diagonal(axis1=-2, axis2=-1) < 0, -1, 1)[..., :, None] * v
                np.testing.assert_allclose(normalize(r), normalize(expected), rtol=3e-5, atol=3e-6)
                if i == 1:
                    saved = model.save()
                    model.dispose()
                    model = rt.Model.load(saved)
            if not transpose:
                for a in [np.zeros((*prefix, columns + 1, columns), dtype=dtype),
                          np.ones((*prefix, columns + 1, columns), dtype=dtype)]:
                    check_r(a, model.forward(x=a)['output'])
        finally:
            model.dispose()
            x.dispose()


def test_qr_dynamic_rows_streaming_state():
    with Runtime(device='CPU', logical='always') as rt:
        batch = rt.Variable('batch', 1, 7).bind(1)
        state = rt.Tensor(np.c_[np.eye(2), np.zeros(2)].astype('float32')).realize().is_param_(False)
        x = rt.Tensor.empty(batch, 3)
        def update(x):
            state.assign(state.cat(x, dim=0).qr('r')[:2])
            return state
        model = rt.Model(update, inputs={'x': x}, params={'R': state})
        expected = np.c_[np.eye(2), np.zeros(2)]
        try:
            for i, count in enumerate([1, 7, 3, 1]):
                a = np.random.default_rng(count).normal(size=(count, 3)).astype('float32')
                expected = np.linalg.qr(np.concatenate([expected, a]), mode='r')[:2]
                actual = model.forward(x=a)['output']
                np.testing.assert_allclose(actual.T @ actual, expected.T @ expected, rtol=2e-5, atol=2e-5)
                if i == 1:
                    saved_state = model.read_buffer('R').copy()
                    saved = model.save()
                    model.dispose()
                    model = rt.Model.load(saved)
                    np.testing.assert_array_equal(model.read_buffer('R'), saved_state)
        finally:
            model.dispose(); x.dispose(); state.dispose()


@pytest.mark.parametrize('case', ['wide_bound', 'columns', 'leading', 'complete', 'reduced'])
def test_qr_dynamic_rows_rejects_unsupported_contract(case):
    with Runtime(device='CPU', logical='always') as rt:
        row = rt.Variable('row', 1 if case == 'wide_bound' else 3, 7).bind(3)
        col = rt.Variable('col', 2, 3).bind(3) if case == 'columns' else 3
        prefix = (rt.Variable('batch', 1, 2).bind(2),) if case == 'leading' else ()
        x = rt.Tensor.empty(*prefix, row, col)
        mode = case if case in ('complete', 'reduced') else 'r'
        try:
            with pytest.raises(RuntimeError, match='qr'):
                x.qr(mode)
        finally:
            x.dispose()


@pytest.mark.parametrize('stable', [False, True])
def test_qr_dynamic_rows_full_rank_gradient(stable):
    with Runtime(device='CPU', logical='always') as rt:
        rows = rt.Variable('rows', 2, 5).bind(2)
        x = rt.Tensor.empty(rows, 2, dtype='float64')
        def graph(x):
            r = x.qr('r', stable=stable)
            return {'r': r, 'gradient': r.sum().gradient(x)[0]}
        model = rt.Model(graph, inputs={'x': x})
        try:
            for count in [2, 5, 3]:
                a = np.random.default_rng(count + 80).normal(size=(count, 2))
                got = model.forward(x=a)
                # NumPy leaves a length-one final reflector unchanged. Match the
                # local row signs before differencing the same scalar function.
                signs = np.sign(got['r'].diagonal()) * np.sign(np.linalg.qr(a, mode='r').diagonal())
                expected = np.empty_like(a)
                for index in np.ndindex(a.shape):
                    plus, minus = a.copy(), a.copy()
                    plus[index] += 1e-5; minus[index] -= 1e-5
                    expected[index] = ((signs[:, None] * np.linalg.qr(plus, mode='r')).sum() - (signs[:, None] * np.linalg.qr(minus, mode='r')).sum()) / 2e-5
                np.testing.assert_allclose(got['gradient'], expected, rtol=2e-5, atol=2e-5)
        finally:
            model.dispose(); x.dispose()
