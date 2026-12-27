"""Defined integer division for constants, live inputs, mutation and replay."""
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

    def expected(nums, dens, dtype):
        def div(a, b):
            if b == 0: return 0 if operation in ('floor', 'trunc') else a
            if a == np.iinfo(dtype).min and b == -1: return a if operation in ('floor', 'trunc') else 0
            if operation == 'floor': return a // b
            if operation == 'mod': return a % b
            q = abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
            return q if operation == 'trunc' else a - q * b
        return np.array([div(int(a), int(b)) for a, b in zip(nums, dens)], dtype=dtype)

    for dtype in ('int8','int16','int32','int64','uint8','uint16','uint32','uint64'):
        with Runtime(device=device, logical='always') as rt:
            T = rt.Tensor
            minimum = int(np.iinfo(dtype).min)
            maximum = int(np.iinfo(dtype).max)
            nums = [minimum, -7, 7, minimum, 0, maximum, 7, -7] if minimum else [maximum, 7, 1, 0, 0, maximum, 8, 9]
            dens = [-1, 0, 0, 1, 0, -3, -2, 2] if minimum else [0, 0, 1, 0, 1, 3, 2, maximum]
            n = len(nums)
            a = T(np.array(nums, dtype=dtype)).realize()
            b = T(np.array(dens, dtype=dtype)).realize()
            want = expected(nums, dens, dtype)
            out = apply(a, b)
            for _ in range(2): np.testing.assert_array_equal(out.numpy(), want)
            np.testing.assert_array_equal((b != 0).where(apply(a, b), 7).numpy(), np.where(np.array(dens), want, 7))
            np.testing.assert_array_equal((b // b).numpy(), np.array(dens) != 0)
            np.testing.assert_array_equal((b % b).numpy(), np.zeros(n, dtype=dtype))
            for divisor in [0, T.full((n,), 0, dtype=dtype), b-b] + ([-1] if minimum else []):
                den = divisor if isinstance(divisor, int) else 0
                np.testing.assert_array_equal(apply(a, divisor).numpy(), expected(nums, [den]*n, dtype))
                x = minimum if den else 7
                np.testing.assert_array_equal(apply(T.full((n,), x, dtype=dtype), divisor).numpy(),
                                              expected([x]*n, [den]*n, dtype))
            valid = T(np.full(n, 2, dtype=dtype)).realize()
            fn = rt.jit(lambda x, d: apply(x, d).realize())
            for divisor in (valid, valid, b, valid, b):
                np.testing.assert_array_equal(fn(a, divisor).numpy(), want if divisor is b else expected(nums, [2]*n, dtype))
            dst = T(np.full(n, 99, dtype=dtype)).realize()
            alias = dst.detach().realize()
            dst.assign(apply(a, b)).realize()
            for v in (dst, alias): np.testing.assert_array_equal(v.numpy(), want)
            np.testing.assert_array_equal(a.numpy(), nums)
            np.testing.assert_array_equal((T([7,9], dtype=dtype) + 1).numpy(), [8,10])

    with Runtime(device=device, logical='always') as rt:
        T = rt.Tensor
        model = rt.Model(lambda x, d: apply(x, d), inputs={
            'x': T.empty(5, dtype='int32'), 'd': T.empty(5, dtype='int32')})
        restored = rt.Model.load(model.save())
        try:
            for current in [model, restored]:
                np.testing.assert_array_equal(current.forward(
                    x=np.array([7, -7, 7, -7, 7], dtype=np.int32),
                    d=np.array([2] * 5, dtype=np.int32))['output'], expected([7,-7,7,-7,7],[2]*5,'int32'))
                np.testing.assert_array_equal(current.forward(
                    x=np.array([7, -7, 7, -7, 7], dtype=np.int32),
                    d=np.array([2, 2, 2, 2, 0], dtype=np.int32))['output'],
                    expected([7,-7,7,-7,7],[2,2,2,2,0],'int32'))
        finally:
            restored.dispose()
            model.dispose()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('operation', ['floor', 'trunc', 'mod', 'fmod'])
def test_integer_division_and_remainder(device, operation):
    # A future raw native division must fail this test rather than kill pytest.
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), device, operation],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, f'exit={result.returncode}\n{result.stdout}\n{result.stderr}'


@pytest.mark.parametrize("dtype,mode", [("int64", "trunc"), ("uint64", "floor")])
def test_word_division_replay_with_zero(dtype, mode):
    import numpy as np
    from polygrad import Context, Runtime

    with Runtime(device="CPU") as rt, Context(EMULATED_DTYPES="long"):
        divide = rt.jit(lambda x, d: x.div(d, rounding_mode=mode).realize())
        x = rt.Tensor([7, 13, 9, 24], dtype=dtype).realize()
        for d in (1, 2, 0, 3):
            y = rt.Tensor([d, 2, d, 3], dtype=dtype).realize()
            np.testing.assert_array_equal(divide(x, y).numpy(), [7 // d if d else 0, 6, 9 // d if d else 0, 8])


if __name__ == '__main__':
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    exercise(*sys.argv[1:])
