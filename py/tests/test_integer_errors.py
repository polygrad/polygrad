"""Arithmetic failures must return through the runtime, including JIT/mutation."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

DEVICES = os.environ.get('INTEGER_ERROR_TEST_DEVICES', 'CPU INTERP X86').split()


def exercise(device, operation):
    import numpy as np
    from polygrad import Runtime

    def apply(a, b):
        if operation == 'floor': return a // b
        if operation == 'trunc': return a.div(b, rounding_mode='trunc')
        if operation == 'mod': return a % b
        return a.fmod(b)

    def rejects(fn):
        try:
            fn()
        except RuntimeError:
            return
        raise AssertionError('invalid integer arithmetic returned successfully')

    # Each failure may poison its output, but unrelated work and read-only inputs
    # remain usable in the same caller-serialized runtime.
    for dtype in ['int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64']:
        with Runtime(device=device, logical='always') as rt:
            T = rt.Tensor
            for source in ['input', 'literal', 'constant', 'computed']:
                a = T(np.array([7, 9], dtype=dtype)).realize()
                b = (0 if source == 'literal' else T.full((2,), 0, dtype=dtype)
                     if source == 'constant' else T(np.array([0, 3], dtype=dtype)).realize())
                if source == 'computed': b = b - b
                out = apply(a, b)
                rejects(out.numpy)
                rejects(out.numpy)
                np.testing.assert_array_equal(a.numpy(), [7, 9])
                np.testing.assert_array_equal((a + 1).numpy(), [8, 10])
            if dtype.startswith('int'):
                minimum = -(1 << (int(dtype[3:]) - 1))
                for literal in [False, True]:
                    a = T(np.array([minimum, 7], dtype=dtype)).realize()
                    b = -1 if literal else T(np.array([-1, 3], dtype=dtype)).realize()
                    rejects(apply(a, b).numpy)
                # An all-constant graph must retain its live error domain too.
                rejects(apply(T.full((2,), minimum, dtype=dtype), -1).numpy)
            rejects(apply(T.full((2,), 7, dtype=dtype), 0).numpy)

    with Runtime(device=device, logical='always') as rt:
        T = rt.Tensor
        a = T(np.array([7, -7, 7, -7, 7], dtype=np.int32)).realize()
        valid = T(np.array([2] * 5, dtype=np.int32)).realize()
        invalid = T(np.array([2, 2, 2, 2, 0], dtype=np.int32)).realize()
        expected = {'floor': [3, -4, 3, -4, 3], 'trunc': [3, -3, 3, -3, 3],
                    'mod': [1, 1, 1, 1, 1], 'fmod': [1, -1, 1, -1, 1]}[operation]
        fn = rt.jit(lambda x, d: apply(x, d).realize())
        for _ in range(3): np.testing.assert_array_equal(fn(a, valid).numpy(), expected)
        rejects(lambda: fn(a, invalid).numpy())
        np.testing.assert_array_equal(apply(a, valid).numpy(), expected)
        for self_op in [lambda: invalid // invalid, lambda: invalid % invalid]:
            rejects(self_op().numpy)

        out = T(np.array([99] * 5, dtype=np.int32)).realize()
        alias = out.detach().realize()
        out.assign(apply(a, invalid))
        rejects(out.realize)
        rejects(out.numpy)
        rejects(alias.numpy)
        np.testing.assert_array_equal(a.numpy(), [7, -7, 7, -7, 7])
        np.testing.assert_array_equal((a + 1).numpy(), [8, -6, 8, -6, 8])

        model = rt.Model(lambda x, d: apply(x, d), inputs={
            'x': T.empty(5, dtype='int32'), 'd': T.empty(5, dtype='int32')})
        restored = rt.Model.load(model.save())
        try:
            for current in [model, restored]:
                np.testing.assert_array_equal(current.forward(
                    x=np.array([7, -7, 7, -7, 7], dtype=np.int32),
                    d=np.array([2] * 5, dtype=np.int32))['output'], expected)
                rejects(lambda: current.forward(
                    x=np.array([7, -7, 7, -7, 7], dtype=np.int32),
                    d=np.array([2, 2, 2, 2, 0], dtype=np.int32)))
        finally:
            restored.dispose()
            model.dispose()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('operation', ['floor', 'trunc', 'mod', 'fmod'])
def test_integer_errors_preserve_process_and_failed_output_integrity(device, operation):
    # A future raw native division must fail this test rather than kill pytest.
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), device, operation],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, f'exit={result.returncode}\n{result.stdout}\n{result.stderr}'


if __name__ == '__main__':
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    exercise(*sys.argv[1:])
