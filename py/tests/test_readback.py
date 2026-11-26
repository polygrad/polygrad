"""Copied Tensor output: layout, mutation, capture and ownership contracts."""
import numpy as np
import os
import pytest
import polygrad as pg


@pytest.mark.parametrize('layout', ['ready', 'transpose', 'slice', 'expand', 'lazy', 'assign'])
def test_numpy_copied_readback(layout):
    a = np.arange(24, dtype='f4').reshape(4, 6) / 8
    with pg.Runtime(device=os.environ.get('POLY_DEV', 'CPU'), logical='always') as rt:
        x = rt.Tensor(a).realize()
        expected = a
        if layout == 'transpose':
            y, expected = x.transpose(), a.T
        elif layout == 'slice':
            y, expected = x[1:3, 2:5], a[1:3, 2:5]
        elif layout == 'expand':
            y, expected = x[:1].expand(5, 6), np.broadcast_to(a[:1], (5, 6))
        elif layout == 'lazy':
            y, expected = x.square() + 1, a * a + 1
        elif layout == 'assign':
            y, expected = x.assign(x + 2), a + 2
        else:
            y = x
        first = y.numpy()
        np.testing.assert_array_equal(first, expected)
        first.flat[0] = -99
        second = y.numpy()
        np.testing.assert_array_equal(second, expected)
        y.dispose()
        x.dispose()
        rt.collect()
    np.testing.assert_array_equal(second, expected)


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64', 'int8', 'uint8', 'int32', 'int64', 'bool'])
def test_numpy_readback_storage_dtype(dtype):
    values = np.array([0, 1, 2, 3], dtype=dtype)
    with pg.Runtime(device=os.environ.get('POLY_DEV', 'CPU')) as rt:
        actual = rt.Tensor(values).numpy()
        assert actual.dtype == values.dtype
        np.testing.assert_array_equal(actual, values)


def test_numpy_readback_virtual_and_empty():
    with pg.Runtime(device=os.environ.get('POLY_DEV', 'CPU'), logical='always') as rt:
        scalar = rt.Tensor(3.5)
        before = scalar.uop_physical.raw
        assert scalar.numpy().item() == 3.5
        assert scalar.uop_physical.raw == before
        empty = rt.Tensor.empty(2, 0, 3).numpy()
        assert empty.shape == (2, 0, 3)


def test_numpy_readback_rejects_capture():
    from polygrad.jit import JitError
    with pg.Runtime(device=os.environ.get('POLY_DEV', 'CPU')) as rt:
        x = rt.Tensor([1., 2.]).realize()
        def fn(a):
            y = (a + 1).realize()
            y.numpy()
            return y
        f = pg.Jit(fn)
        try:
            f(x)
            with pytest.raises(JitError, match='cannot access tensor data during JIT capture'):
                f(x)
        finally:
            f.reset()


def test_numpy_readback_disk(tmp_path):
    values = np.arange(8, dtype='f4')
    path = tmp_path / 'readback.bin'
    path.write_bytes(values.tobytes())
    with pg.Runtime(device='CPU') as rt:
        x = rt.Tensor.empty(8, device=f'DISK:{path}')
        np.testing.assert_array_equal(x.numpy(), values)
        np.testing.assert_array_equal(x[2:6].numpy(), values[2:6])
        assert path.read_bytes() == values.tobytes()
