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


@pytest.mark.parametrize('dtype', ['uint8', 'float32'])
@pytest.mark.parametrize('layout', ['transpose', 'expand', 'pad', 'strided', 'reshape', 'slice'])
def test_disk_copy_moves_views_to_compute_device(tmp_path, dtype, layout):
    data = np.arange(24, dtype=dtype).reshape(4, 6)
    path = tmp_path / 'matrix.bin'
    path.write_bytes(data.tobytes())
    x = pg.Tensor(path, dtype=getattr(pg.dtypes, dtype)).reshape(4, 6)
    if layout == 'transpose':
        view, expected = x.T.contiguous(), data.T
    elif layout == 'expand':
        view, expected = x[:1].expand(5, 6), np.broadcast_to(data[:1], (5, 6))
    elif layout == 'pad':
        view, expected = x.pad(((1, 1), (0, 0))), np.pad(data, ((1, 1), (0, 0)))
    elif layout == 'strided':
        view, expected = x[:, ::2], data[:, ::2]
    elif layout == 'reshape':
        view, expected = x.T.reshape(2, 12), data.T.reshape(2, 12)
    else:
        view, expected = x.T[1:3], data.T[1:3]

    device = os.environ.get('POLY_DEV') or 'CPU'
    moved = view.to(device)
    dst = pg.Tensor.zeros(*expected.shape, dtype=view.dtype, device=device).contiguous().realize()
    dst.assign(moved).realize()
    np.testing.assert_array_equal(dst.numpy(), expected)
    a, b = moved + 1, moved + 2
    a.realize(b)
    np.testing.assert_array_equal(a.numpy(), expected + 1)
    np.testing.assert_array_equal(b.numpy(), expected + 2)
    np.testing.assert_array_equal(moved.numpy(), expected)
    assert path.read_bytes() == data.tobytes()


def test_disk_copy_bitcast_preserves_storage_dtype(tmp_path):
    data = np.arange(24, dtype='uint8').reshape(4, 6)
    path = tmp_path / 'matrix.bin'
    path.write_bytes(data.tobytes())
    x = pg.Tensor(path).reshape(4, 6)
    # BITCAST before vs after the transpose groups different adjacent bytes.
    a = x[1:3].bitcast(pg.dtypes.uint16).T
    b = x[1:3].T.bitcast(pg.dtypes.uint16)
    np.testing.assert_array_equal(a.to('CPU').numpy(), data[1:3].view('uint16').T)
    np.testing.assert_array_equal(b.to('CPU').numpy(), data[1:3].T.copy().view('uint16'))
    assert path.read_bytes() == data.tobytes()


@pytest.mark.parametrize('layout', ['pad', 'expand', 'transpose', 'cast', 'add'])
def test_disk_copy_rejects_compute_without_mutating_files(tmp_path, layout):
    src, dst = tmp_path / 'source.bin', tmp_path / 'destination.bin'
    src.write_bytes(bytes(range(24)))
    dst.write_bytes(b'unchanged')
    x = pg.Tensor(src).reshape(4, 6)
    padded = x.pad(((1, 1), (0, 0)))
    if layout == 'cast':
        bad = padded.float().to('CPU')
    elif layout == 'add':
        bad = (padded + 1).to('CPU')
    else:
        view = {'pad': padded, 'expand': x[:1].expand(6, 6), 'transpose': x.T}[layout]
        bad = view.to(f'DISK:{dst}')
    with pytest.raises(RuntimeError) as error:
        bad.realize()
    assert src.read_bytes() == bytes(range(24))
    assert dst.read_bytes() == b'unchanged'
    assert error.value.code == 'TRANSFER_UNSUPPORTED'


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize("layout", ["disk_slice", "cpu_slice", "cpu_transpose", "cpu_add"])
def test_store_named_file_preserves_source_and_tail(tmp_path, layout, export):
    src, dst = tmp_path / "Source.bin", tmp_path / "Destination.bin"
    data = np.arange(24, dtype=np.uint8)
    tail = bytes(range(32, 64))
    src.write_bytes(data.tobytes())
    dst.write_bytes(tail)
    x = pg.Tensor(src) if layout == "disk_slice" else pg.Tensor(data).realize()
    if layout == "cpu_add":
        x, expected = x + 2, data + 2
    elif layout == "cpu_transpose":
        x, expected = x.reshape(4, 6).T, data.reshape(4, 6).T
    else:
        x, expected = x[6:16], data[6:16]
    y = x.to(f"DISK:{dst}")
    if export:
        fn, args = y.export()
        linear = pg.Tensor.compile(fn)
        assert dst.read_bytes() == tail
        pg.Tensor.run(linear, args)
    else:
        y.realize()
    assert src.read_bytes() == data.tobytes()
    assert dst.read_bytes() == expected.tobytes() + tail[expected.nbytes:]


def test_disk_copy_contiguous_reshape_preserves_files(tmp_path):
    src, dst = tmp_path / 'source.bin', tmp_path / 'destination.bin'
    src.write_bytes(bytes(range(24)))
    dst.write_bytes(b'x' * 32)
    pg.Tensor(src).reshape(4, 6).to(f'DISK:{dst}').realize()
    assert src.read_bytes() == bytes(range(24))
    assert dst.read_bytes() == bytes(range(24)) + b'x' * 8


def test_disk_copy_realize_owns_storage(tmp_path):
    path = tmp_path / 'matrix.bin'
    data = np.arange(24, dtype=np.uint8).reshape(4, 6)
    path.write_bytes(data.tobytes())
    moved = pg.Tensor(path).reshape(4, 6).T.to('CPU').realize()
    # Overwrite in place so any remaining mapping sees the change.
    with path.open('r+b') as f:
        f.write(b'x' * data.size)
    np.testing.assert_array_equal(moved.numpy(), data.T)
    assert path.read_bytes() == b'x' * data.size
