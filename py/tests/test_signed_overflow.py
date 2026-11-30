"""Typed integer values must survive fusion, capture and portable placement."""
import os

import numpy as np
import pytest

from polygrad import Runtime, dtypes

DEVICES = os.environ.get('OVERFLOW_TEST_DEVICES', os.environ.get('POLY_DEV', 'CPU INTERP')).split()


def wrap(value, bits):
    return (value + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', ['int8', 'int16', 'int32', 'int64'])
@pytest.mark.parametrize('operation', ['add', 'tensor_add', 'sub', 'mul', 'neg', 'shl'])
def test_signed_arithmetic_preserves_value_before_consumer(device, name, operation):
    bits = int(name[3:])
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    values = [lo, lo + 1, lo + 9, -11, -10, -1, 0, 1, hi - 10, hi - 9, hi - 1, hi]
    oracle = {'add': lambda x: x + 10, 'tensor_add': lambda x: x + 10,
              'sub': lambda x: x - 10, 'mul': lambda x: x * 2,
              'neg': lambda x: -x, 'shl': lambda x: x << 1}[operation]
    expected = np.array([wrap(oracle(x), bits) for x in values], dtype=name)
    with Runtime(device=device) as rt:
        x = rt.Tensor(np.array(values, dtype=name)).realize()
        rhs = rt.Tensor(np.full(len(values), 10, dtype=name)).realize()
        def expression():
            return {'add': lambda: x + 10, 'tensor_add': lambda: x + rhs,
                    'sub': lambda: x - 10, 'mul': lambda: x * 2,
                    'neg': lambda: -x, 'shl': lambda: x << 1}[operation]()
        np.testing.assert_array_equal((expression() < 0).numpy(), expected < 0)
        np.testing.assert_array_equal(expression().cast(dtypes.int64).numpy(), expected.astype(np.int64))
        np.testing.assert_array_equal((expression().realize() < 0).numpy(), expected < 0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('bound', ['raw', 'clip', 'where', 'nested'])
@pytest.mark.parametrize('mode', ['eager', 'jit', 'model'])
def test_signed_wrapping_bounds_survive_capture(device, bound, mode):
    values = np.array([120, 121, -20, 0], dtype=np.int8)
    expected = {'raw': [True, True, True, False], 'clip': [True] * 4,
                'where': [True] * 4, 'nested': [True, True, True, False]}[bound]
    with Runtime(device=device, logical='always') as rt:
        def function(x):
            if bound == 'clip': x = x.clip(120, 121)
            elif bound == 'where': x = (x < 0).where(120, 121).cast(dtypes.int8)
            elif bound == 'nested':
                # Wrapped child bounds must reach the next cast/comparison.
                return ((x + 10).cast(dtypes.int16) + 1 < 0)
            return x + 10 < 0
        if mode == 'model':
            model = rt.Model(function, inputs={'x': rt.Tensor.empty(4, dtype=dtypes.int8)})
            try:
                np.testing.assert_array_equal(model.forward(x=values)['output'], expected)
                restored = rt.Model.load(model.save())
                try: np.testing.assert_array_equal(restored.forward(x=values)['output'], expected)
                finally: restored.dispose()
            finally: model.dispose()
        else:
            run = rt.jit(function) if mode == 'jit' else function
            for _ in range(4 if mode == 'jit' else 1):
                np.testing.assert_array_equal(run(rt.Tensor(values).realize()).numpy(), expected)
