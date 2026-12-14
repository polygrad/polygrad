"""CUDA slice arguments must keep their allocation and byte range across replay."""
import numpy as np
import pytest

from polygrad import Runtime, can_run


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.int32, np.uint32])
def test_cuda_offset_siblings_rebind_and_copy(dtype):
    if not can_run(device='CUDA'):
        pytest.skip('CUDA cannot execute')
    with Runtime(device='CUDA') as rt:
        @rt.jit
        def compute(x):
            left = x[1:5].contiguous()
            right = x[2:6].contiguous()
            pair = (left + right).realize()
            return (pair + left).realize()

        for step in range(5):
            data = np.arange(8, dtype=dtype) + step * 10
            x = rt.Tensor(data.copy()).realize()
            np.testing.assert_array_equal(compute(x).numpy(), 2 * data[1:5] + data[2:6])
            np.testing.assert_array_equal(x[1:5].contiguous().to('CPU').numpy(), data[1:5])
            np.testing.assert_array_equal(x.numpy(), data)
        assert compute.replay_count == 3
        compute.reset()


def test_cuda_offset_assignment_preserves_sentinels():
    if not can_run(device='CUDA'):
        pytest.skip('CUDA cannot execute')
    with Runtime(device='CUDA') as rt:
        data = np.arange(8, dtype=np.float32)
        x = rt.Tensor(data.copy()).realize()
        x[1:5] = rt.Tensor([23., 24., 25., 26.])
        data[1:5] = [23, 24, 25, 26]
        np.testing.assert_array_equal(x.numpy(), data)
        x[1:5] += rt.Tensor([4., 3., 2., 1.])
        data[1:5] += [4, 3, 2, 1]
        np.testing.assert_array_equal(x.numpy(), data)


@pytest.mark.parametrize('first', [1, 4])
def test_cuda_offset_first_launch_compiles_only_bound_variant(first, capfd, monkeypatch):
    if not can_run(device='CUDA'):
        pytest.skip('CUDA cannot execute')
    monkeypatch.setenv('POLY_DUMP_KERNELS', '1')
    with Runtime(device='CUDA') as rt:
        data = np.arange(8, dtype=np.float32)
        x = rt.Tensor(data.copy()).realize()
        capfd.readouterr()
        # The same float4 PROGRAM must support either order of first use.
        for i, start in enumerate([first, 5 - first, first, 5 - first]):
            v = x[start:start + 4].contiguous()
            np.testing.assert_array_equal((v + v).numpy(), data[start:start + 4] * 2)
            source = capfd.readouterr().err
            assert source.count('=== CUDA ') == int(i < 2), source
            if i < 2:
                assert ('pg_load<float4>' in source) == (start == 1)
