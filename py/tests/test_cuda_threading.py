"""Independent runtimes may move between or execute on different host threads."""
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest

from polygrad import Runtime, can_run


def test_independent_cuda_runtimes_compile_capture_and_replay():
    if not can_run(device='CUDA'):
        pytest.skip('CUDA cannot execute')
    together = threading.Barrier(3)

    def worker(index):
        with Runtime(device='CUDA') as rt:
            x = rt.Tensor(np.arange(16, dtype='float32') + index).realize()

            @rt.jit
            def compute(value):
                # Two dispatches exercise CUDA graph capture and replay as well
                # as ordinary program compilation on each calling host thread.
                first = (value + 1).realize()
                return (first * 2).realize()

            together.wait(timeout=30)
            for step in range(5):
                values = np.arange(16, dtype='float32') + index + step
                x.assign(rt.Tensor(values)).realize()
                np.testing.assert_array_equal(compute(x).numpy(), (values + 1) * 2)
            compute.reset()
        return index

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sorted(pool.map(worker, range(3))) == [0, 1, 2]


def test_cuda_runtime_serialized_migration_between_threads():
    if not can_run(device='CUDA'):
        pytest.skip('CUDA cannot execute')
    rt = Runtime(device='CUDA')
    try:
        x = rt.Tensor(np.array([1., 2.], dtype='float32')).realize()
        with ThreadPoolExecutor(max_workers=1) as pool:
            np.testing.assert_array_equal(pool.submit(lambda: (x + 2).numpy()).result(), [3, 4])
            # Cleanup must bind the owning CUDA context too.
            pool.submit(rt.dispose).result()
    finally:
        rt.dispose()
