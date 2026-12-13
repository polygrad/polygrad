"""Tensor storage cases shared with pinned Tinygrad."""

import numpy as np
import pytest

from polygrad import Device, Tensor, create, dtypes


def test_python_host_device_alias():
    assert Device.canonicalize('python:0') == 'HOST'
    assert Tensor([1, 2], device='PYTHON').tolist() == [1, 2]
    with pytest.raises(ValueError):
        Device.canonicalize('PYTHON:1')


def test_from_blob_borrows_cpu_storage():
    a = np.arange(4, dtype=np.float32).reshape(2, 2)
    x = Tensor.from_blob(a.ctypes.data, a.shape, device='CPU', dtype=dtypes.float32)
    assert x.tolist() == a.tolist()
    a[0, 1] = 7
    assert (x + 1).tolist() == [[1, 8], [3, 4]]
    x.assign(x + 1).realize()
    assert a.tolist() == [[1, 8], [3, 4]]
    view = x.T
    del x
    a[1, 1] = 8
    assert view.tolist() == a.T.tolist()


def test_from_blob_runtime_and_invalid_storage():
    a = np.arange(4, dtype=np.int32)
    pg = create(device='CPU')
    try:
        x = pg.Tensor.from_blob(a.ctypes.data, (), dtype=dtypes.int32)
        assert x.item() == 0
        assert pg.Tensor.from_blob(a.ctypes.data, (0,)).shape == (0,)
        for addr, shape in [(0, (1,)), (a.ctypes.data + 1, (1,)), (-4, (1,)),
                            (a.ctypes.data, (-1,)), (a.ctypes.data, (2**62, 2))]:
            with pytest.raises(ValueError):
                pg.Tensor.from_blob(addr, shape)
        with pytest.raises(ValueError):
            Tensor.from_blob(a.ctypes.data, (4,), device='INTERP')
    finally:
        pg.dispose()
