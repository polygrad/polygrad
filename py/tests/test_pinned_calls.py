"""Public calls shared with the pinned Tinygrad and pre-0.8 Polygrad callers."""

import numpy as np
import pytest

from polygrad import Device, Tensor, create, dtypes, nn


def test_transpose_default_axes_and_bounds():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = Tensor(a)
    for result in (x.T, x.transpose()):
        np.testing.assert_array_equal(result.numpy(), a.swapaxes(1, 0))
    np.testing.assert_array_equal(x.transpose(2).numpy(), a.swapaxes(2, 0))
    np.testing.assert_array_equal(x.transpose(-2, -1).numpy(), a.swapaxes(-2, -1))
    for small in (Tensor(1.), Tensor([1, 2])):
        with pytest.raises(IndexError):
            small.transpose()
        with pytest.raises(IndexError):
            _ = small.T
    assert Tensor([1, 2]).transpose(0, 0).tolist() == [1, 2]
    for axis in (-4, 3):
        with pytest.raises(IndexError):
            x.transpose(axis)


def test_movement_keywords():
    x = Tensor([1, 2])
    assert x.view(shape=(2, 1)).tolist() == [[1], [2]]
    assert x.expand(shape=(3, 2)).tolist() == x.expand(3, 2).tolist() == [[1, 2]] * 3
    assert x.repeat(repeats=(1, 2)).tolist() == x.repeat(1, 2).tolist() == [[1, 2, 1, 2]]


def test_einsum_accumulation_only():
    a = Tensor([2.**24, 1., -2.**24])
    assert Tensor.einsum('i->', a, dtype=dtypes.float64).item() == 1
    assert Tensor.einsum('i->i', a, dtype=dtypes.float64).dtype == dtypes.float64
    b = Tensor([[4097.]])
    out = Tensor.einsum('ij,jk->ik', [b, b], dtype=dtypes.float64)
    assert out.dtype == dtypes.float64
    assert out.item() == 16785408  # widening before multiplication gives 16785409


def test_const_keywords_and_typed_broadcast():
    x = Tensor([1., 2.])
    y = x.const_like(b=3, dtype=dtypes.int32)
    assert y.dtype == dtypes.int32 and y.tolist() == [3, 3]
    assert x.const_like(value=0.25, dtype=dtypes.float64).tolist() == [0.25, 0.25]
    assert Tensor.const(b=1).item() == Tensor.const(value=1).item() == 1
    with pytest.raises(TypeError):
        x.const_like(1, value=2)


@pytest.mark.parametrize('name', 'add sub mul div mod pow ne eq maximum minimum bitwise_and '
                         'bitwise_or bitwise_xor lshift rshift fmod'.split())
def test_binary_keywords(name):
    op = getattr(Tensor([3], dtype=dtypes.uint32), name)
    assert op(x=1).tolist() == op(other=1).tolist() == op(1).tolist()
    with pytest.raises(TypeError):
        op(x=1, other=1)
    with pytest.raises(TypeError):
        op()


@pytest.mark.parametrize('name', ['cross_entropy', 'binary_crossentropy', 'sparse_categorical_crossentropy'])
def test_loss_keywords(name):
    op = getattr(Tensor([[0.5, 0.5]]), name)
    label = Tensor([[1., 0.]]) if name == 'binary_crossentropy' else Tensor([1])
    assert op(Y=label).item() == op(target=label).item() == pytest.approx(np.log(2))


def test_nn_keywords():
    w = nn.Embedding(vocab_size=3, embed_size=2).weight
    assert w.shape == nn.Embedding(3, embed_dim=2).weight.shape == (3, 2)
    assert nn.state.TensorIO(t=Tensor(b'abc')).read() == b'abc'
    assert nn.state.TensorIO(tensor=Tensor(b'abc')).read() == b'abc'
    assert not nn.optim.Optimizer([w], lr=0.1, fused=False).fused
    with pytest.raises(NotImplementedError):
        nn.optim.Optimizer([w], lr=0.1, fused=True)


def test_device_discovery():
    assert Device.default is Device[Device.DEFAULT]
    names = list(Device.get_available_devices())
    assert 'CPU' in names and len(names) == len(set(names))
    assert all(Device[name].device == name and name not in ('AUTO', 'DISK') for name in names)


def test_safe_save_round_trip(tmp_path):
    path = tmp_path / 'weights.safetensors'
    values = {'w': Tensor([[1, 2], [3, 4]]).T, 'bias': Tensor(-0., dtype=dtypes.float32), 'empty': Tensor.empty(0, 2)}
    nn.state.safe_save(values, path, metadata={'tag': 'α'})
    _, offset, header = nn.state.safe_load_metadata(path)
    assert offset % 8 == 0 and header['__metadata__'] == {'tag': 'α'}
    assert header['empty']['data_offsets'] == [20, 20]
    loaded = nn.state.safe_load(path)
    nn.state.safe_save(loaded, path)
    result = nn.state.safe_load(path)
    assert result['w'].numpy().tolist() == [[1, 3], [2, 4]]
    assert result['empty'].shape == (0, 2)
    assert np.signbit(result['bias'].numpy())
    original = path.read_bytes()
    with pytest.raises(ValueError):
        nn.state.safe_save({'__metadata__': Tensor(1)}, path)
    assert path.read_bytes() == original


def test_runtime_save_and_const(tmp_path):
    rt = create(device='CPU')
    try:
        path = tmp_path / 'weights.safetensors'
        rt.nn.state.safe_save({'x': rt.Tensor.const(b=2, dtype=dtypes.int32)}, path)
        assert rt.nn.state.safe_load(path)['x'].item() == 2
        with pytest.raises(ValueError, match='Runtime'):
            rt.nn.state.safe_save({'x': Tensor(0)}, path)
    finally:
        rt.dispose()


@pytest.mark.parametrize('dtype', [dtypes.float16, dtypes.bfloat16, dtypes.fp8e4m3, dtypes.fp8e5m2])
def test_safe_save_low_precision_bytes(tmp_path, dtype):
    path = tmp_path / 'low.safetensors'
    # File storage is already concrete. A lazy FP8 expression may round
    # subnormals during CPU realization, including on the pinned engine.
    payload = bytes(range(256))
    source = tmp_path / 'raw.bin'
    source.write_bytes(payload)
    nn.state.safe_save({'x': Tensor(source).bitcast(dtype)}, path)
    assert path.read_bytes().endswith(payload)
    x = nn.state.safe_load(path)['x']
    assert x.dtype == dtype and x.bitcast(dtypes.uint8).data().tobytes() == payload
    with pytest.raises(ValueError, match='concrete'):
        nn.state.safe_save({'x': Tensor(1.)}, path)
    assert path.read_bytes().endswith(payload)


def test_safe_save_keeps_existing_file_on_read_error(tmp_path, monkeypatch):
    path = tmp_path / 'weights.safetensors'
    path.write_bytes(b'old')

    def fail_read(*args):
        raise RuntimeError('read failed')

    monkeypatch.setattr(Tensor, '_read_array', fail_read)
    with pytest.raises(RuntimeError, match='read failed'):
        nn.state.safe_save({'x': Tensor([1])}, path)
    assert path.read_bytes() == b'old' and list(tmp_path.iterdir()) == [path]
