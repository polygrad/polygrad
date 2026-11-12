"""Ownership on failed capture, independent of graph/buffer collection."""
import pytest
import numpy as np
from pathlib import Path
import subprocess
import sys
from polygrad import Jit, Runtime, _ffi


@pytest.mark.skipif(not Path('/proc/self/maps').exists(), reason='Linux loaded-driver observation')
def test_cpu_jit_does_not_initialize_cuda():
    # A fresh process makes backend initialization observable even when another
    # test has already used CUDA in this process. CPU capture must stay on CPU.
    result = subprocess.run([sys.executable, '-c', '''
from pathlib import Path
from polygrad import Runtime
def drivers():
    return {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
            if any(name in line for name in ('libcuda.so', 'libnvrtc.so', '/dev/nvidia'))}
before = drivers()
with Runtime(device='CPU') as rt:
    x = rt.Tensor([1., 2.]).realize()
    fn = rt.compile(lambda value: value*2+1, [x])
    try:
        for _ in range(3):
            assert fn(x).numpy().tolist() == [3., 5.]
    finally:
        fn.dispose()
assert not drivers()-before, 'CPU JIT initialized CUDA: '+str(drivers()-before)
'''], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('return_state', [False, True])
def test_runtime_jit_state_only_updates_read_current_buffers(return_state):
    with Runtime(device='cpu') as rt:
        source = rt.Tensor([2., 4.]).realize()
        target = rt.Tensor([0., 0.]).realize()
        def update():
            target.assign(target*.5+source*.5).realize()
            return target if return_state else None
        fn = rt.jit(update)
        expected = np.zeros(2)
        try:
            for i in range(1, 7):
                value = np.array([2.*i, 4.*i], np.float32)
                source.copy_from(value)
                fn()
                expected = .5*expected+.5*value
                np.testing.assert_array_equal(target.numpy(), expected)
            assert fn.captured and fn.replay_count == 4
        finally:
            fn.reset()
        compiled = rt.compile(update, [])
        try:
            compiled()
            np.testing.assert_array_equal(target.numpy(), value+(expected-value)*.5**3)
        finally:
            compiled.dispose()


def test_runtime_jit_rejects_foreign_tensors_and_disposed_owner():
    with Runtime(device='cpu') as rt, Runtime(device='cpu') as other:
        value = other.Tensor([1.]).realize()
        fn = rt.jit(lambda x: x+1)
        with pytest.raises(RuntimeError, match='bound Runtime'): fn(value)
        assert fn.cnt == 0
        foreign = rt.jit(lambda: value+1)
        with pytest.raises(RuntimeError, match='bound Runtime'): foreign()
        assert foreign.cnt == 0
        state = rt.Tensor([1.]).realize()
        closed = rt.jit(lambda: state.assign(state+1).realize())
        rt.dispose()
        with pytest.raises(RuntimeError, match='disposed'): closed()


@pytest.mark.parametrize('failure', ['exception', 'empty'])
def test_failed_captures_release_native_handle_and_retry(monkeypatch, failure):
    new, free = _ffi._lib.poly_jit_new, _ffi._lib.poly_jit_free
    active = set()

    def counted_new(ctx):
        handle = new(ctx)
        if handle:
            active.add(handle)
        return handle

    def counted_free(handle):
        active.remove(handle)
        return free(handle)

    monkeypatch.setattr(_ffi._lib, 'poly_jit_new', counted_new)
    monkeypatch.setattr(_ffi._lib, 'poly_jit_free', counted_free)
    with Runtime(device='cpu') as rt:
        x = rt.Tensor([1., 2.]).realize()
        failing = False

        def body(value):
            if failing:
                if failure == 'empty':
                    return value
                raise ValueError('capture probe')
            return value + 3

        f = Jit(body)
        try:
            np.testing.assert_equal(f(x).numpy(), [4., 5.])
            failing = True
            for _ in range(20):
                with pytest.raises(Exception, match='capture probe|didn.t JIT anything'):
                    f(x)
                assert f.cnt == 1
                assert not active, 'cancelled capture still owns a native JIT'
            failing = False
            np.testing.assert_equal(f(x).numpy(), [4., 5.])
            np.testing.assert_equal(f(x).numpy(), [4., 5.])
            assert f.captured and f.replay_count == 1
            assert len(active) == 1
        finally:
            f.reset()
            # Keep the failing regression run leak-free too.
            for handle in list(active):
                counted_free(handle)
        assert not active
