"""Tests for the polygrad Python Tensor class."""

import ctypes
import gc
import math
import numpy as np
import os
import pytest
import shutil
import subprocess
import sys
import weakref

from polygrad import Device, Jit, JitError, Runtime, Tensor, Variable, _ffi, can_run, compile as pg_compile, jit, stats as pg_stats
from polygrad.dtype import dtypes, least_upper_float
from polygrad.helpers import Context
from polygrad.uop.ops import AxisType, KernelInfo, UOp, _dispose_uops_for_ctx


@pytest.mark.parametrize('method', ['softmax', 'log_softmax', 'softmin'])
@pytest.mark.parametrize('device', ['CPU', 'CPU:X86', 'INTERP', 'CUDA'])
def test_typed_softmax_after_subtraction(method, device):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Runtime(device=device) as rt:
        # Casting before subtraction rounds the first two logits to the same value.
        x = rt.Tensor([[1000., 999.9, 998.], [-1000., -998.5, -999.75]])
        y = getattr(x, method)(1, dtype=dtypes.float16)
        raw = -x if method == 'softmin' else x
        shifted = (raw - raw.max(axis=1, keepdim=True).detach()).half()
        exp = shifted.exp()
        total = exp.sum(axis=1, keepdim=True)
        reference = shifted - total.log() if method == 'log_softmax' else exp * total.reciprocal()
        assert y.dtype == reference.dtype
        assert y.uop.raw == reference.uop.raw
        weights = rt.Tensor([[1., 2., 4.], [3., 2., 1.]])
        grad, = (weights * y).sum().gradient(x)
        assert np.isfinite(grad.numpy()).all()
        assert y.numpy()[0, 0] != y.numpy()[0, 1]


@pytest.mark.parametrize('device', ['CPU', 'CPU:X86', 'INTERP', 'CUDA'])
def test_half_normalization_long_row_and_gradient(device):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Runtime(device=device) as rt:
        n = 65536
        x = rt.Tensor(np.zeros(n, dtype=np.float16)).realize()
        signs = np.tile(np.array([1., -1.], dtype=np.float16), n // 2)
        seed = rt.Tensor(signs).realize()
        p, log_p = x.softmax(), x.log_softmax()
        dp, = p.gradient(x, gradient=seed)
        dl, = log_p.gradient(x, gradient=seed)
        assert p.dtype == log_p.dtype == dp.dtype == dl.dtype == dtypes.float16
        np.testing.assert_array_equal(p.numpy(), 1. / n)
        np.testing.assert_array_equal(log_p.numpy(), np.float16(-math.log(n)))
        np.testing.assert_array_equal(dp.numpy(), signs.astype(np.float32) / n)
        np.testing.assert_array_equal(dl.numpy(), signs)
        np.testing.assert_array_equal(x.softmin(dtype=dtypes.float16).numpy(), 1. / n)
        for method in ('softmax', 'log_softmax'):
            narrowed = getattr(x.float(), method)(dtype=dtypes.float16)
            assert narrowed.dtype == dtypes.float16
            np.testing.assert_array_equal(narrowed.numpy(), 1. / n if method == 'softmax' else np.float16(-math.log(n)))
        # A finite difference between half logits can exceed the range of half.
        extreme = rt.Tensor(np.array([65504., -65504.], dtype=np.float16)).realize()
        out = extreme.log_softmax(dtype=dtypes.float32)
        assert out.dtype == dtypes.float32
        np.testing.assert_array_equal(out.numpy(), [0., -131008.])


def test_shared_tensor_constructor_and_matmul():
    x = Tensor([[1., 2.]], 'CPU', dtypes.float32)
    w = Tensor([[3.], [4.]], device='CPU')
    assert x.matmul(x=w).item() == x.matmul(other=w).item() == 11.
    assert w.matmul(x=x, reverse=True).item() == 11.
    with pytest.raises(TypeError):
        x.matmul(w, other=w)
    with pytest.raises(TypeError):
        x.matmul()
    with Runtime(device='INTERP') as rt:
        assert rt.Tensor([1.], None, dtypes.float32).device.upper() == 'INTERP'
        assert rt.Tensor([1.], 'CPU', dtypes.float64).dtype == dtypes.float64


def test_shared_tensor_factories_and_like_methods():
    with Runtime(device='CPU') as rt:
        for cls in (Tensor, rt.Tensor):
            x = cls.full((2, 2), 3, dtypes.float32, 'CPU', False)
            assert x.nbytes() == 16
            assert x.allclose(cls.full((2, 2), 3.)).item()
            assert not x.allclose(cls.eye(2, None, dtypes.float32)).item()
            variance, mean = x.var_mean(axis=1)
            assert variance.tolist() == [0., 0.] and mean.tolist() == [3., 3.]
            assert cls.arange(0, 3, 1, dtypes.int32).tolist() == [0, 1, 2]
            assert cls.linspace(1, 3, 3, dtypes.float32).tolist() == [1., 2., 3.]
            for like in (x.empty_like, x.randn_like):
                y = like(dtypes.float64)
                assert y._ctx == x._ctx and y.shape == x.shape and y.dtype == dtypes.float64
            assert np.isfinite(x.randn_like().numpy()).all()


@pytest.mark.parametrize('device', ['CPU', 'CPU:X86', 'INTERP', 'CUDA'])
@pytest.mark.parametrize('operation', ['getitem', 'gather'])
@pytest.mark.parametrize('n', [32767, 32768, 32771, 38178])
def test_large_gather_single_kernel_and_signed_zero(device, operation, n):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Runtime(device=device) as rt:
        data = np.arange(n, dtype=np.float64)
        data[:5] = [-0.0, np.nan, np.inf, -np.inf, 0.0]
        indices = np.arange(n, dtype=np.int32)
        indices[-4:] = [0, 0, n - 1, 5]
        source = rt.Tensor(data).realize()
        index = rt.Tensor(indices).realize()
        output = source[index] if operation == 'getitem' else source.gather(0, index)
        before = rt.GlobalCounters.kernel_count
        actual = output.numpy()
        np.testing.assert_array_equal(actual, data[indices])
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(data[indices]))
        assert rt.GlobalCounters.kernel_count - before == 1


@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_partition_reuses_broadcast_across_reduction(device, monkeypatch):
    if device == "CUDA" and not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4096, 16))
    v = rng.normal(size=4096)
    monkeypatch.setenv("POLY_PARTITION", "cost")
    # Isolate broadcast reuse from the independent partial-reduction decision.
    monkeypatch.setenv("REDUCEOP_SPLIT_THRESHOLD", "32768")
    with Runtime(device=device) as cost, Runtime(device=device, partition="base") as base:
        for rt, expected in ((base, 1), (cost, 2)):
            w, x = rt.Tensor(a).realize(), rt.Tensor(v).realize()
            result = (x.exp().reshape(4096, 1) * w).sum(axis=0)
            before = rt.GlobalCounters.kernel_count
            actual = result.numpy()
            assert rt.GlobalCounters.kernel_count - before == expected
            np.testing.assert_allclose(actual, np.exp(v) @ a, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("rows,cols,fn,ref,expected", [
    (512, 8, Tensor.tanh, np.tanh, 2),
    (32768, 8, Tensor.exp, np.exp, 3),
    (4096, 8, Tensor.square, np.square, 1),
])
def test_cost_partition_views_and_replay(rows, cols, fn, ref, expected):
    rng = np.random.default_rng(108)
    with Runtime(device='CPU', partition='cost') as rt:
        inputs = [(rng.normal(size=rows), rng.normal(size=(rows, cols))) for _ in range(3)]
        f = rt.jit(lambda x, a: (fn(x).reshape(rows, 1) * a).sum(0))
        try:
            for i, (x, a) in enumerate(inputs):
                args = rt.Tensor(x).realize(), rt.Tensor(a).realize()
                before = rt.GlobalCounters.kernel_count
                result = f(*args).numpy()
                if i == 0:
                    assert rt.GlobalCounters.kernel_count - before == expected
                np.testing.assert_allclose(result, ref(x) @ a, rtol=1e-9, atol=1e-9)
            assert f.replay_count == 1
        finally:
            f.reset()


@pytest.mark.parametrize("budget,outer,expected", [
    (0, True, 1), (16383, True, 1), (16384, True, 2), (16384, False, 1),
])
def test_cost_partition_output_order_and_byte_limit(monkeypatch, budget, outer, expected):
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, 2048)
    w = rng.uniform(-1, 1, (16, 2048) if outer else (2048, 16))
    monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str(budget))
    with Runtime(device="CPU", partition="cost") as rt:
        monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", "0")
        u, a = rt.Tensor(x).realize(), rt.Tensor(w).realize()
        y = u.sin() * a if outer else u.sin().reshape(2048, 1) * a
        before = rt.GlobalCounters.kernel_count
        actual = y.numpy()
        assert rt.GlobalCounters.kernel_count - before == expected
        np.testing.assert_allclose(actual, w * (np.sin(x) if outer else np.sin(x)[:, None]),
                                   rtol=1e-10, atol=1e-10)


def test_large_irregular_fp32_loss_and_gradient():
    # 4099 * 8191 exceeds 2**24. Neither dimension admits an exact split.
    with Runtime(device="CPU") as rt, Context(TRAINING=1):
        a = rt.Tensor(np.ones((4099, 1), np.float32)).realize()
        b = rt.Tensor(np.ones((1, 8191), np.float32)).realize()
        w = rt.Tensor([0.5]).realize().is_param_()
        loss = (a * b * w).square().mean()
        loss.backward()
        loss.realize(w.grad)
        np.testing.assert_allclose([loss.item(), w.grad.item()], [0.25, 1.0], rtol=2e-6)


@pytest.mark.parametrize("size", [8388617, 16777213])
def test_irregular_fractional_mean_and_gradient(size):
    # Fractional terms lose precision well before a sum of ones saturates.
    with Runtime(device="CPU") as rt, Context(TRAINING=1):
        x = rt.Tensor(np.full(size, .1, np.float32)).realize()
        p = rt.Tensor([1.]).realize().is_param_()
        loss = (x * p).mean()
        loss.backward()
        loss.realize(p.grad)
        np.testing.assert_allclose([loss.item(), p.grad.item()], [.1, .1], rtol=2e-6)


def test_large_irregular_fp32_partial_overflow():
    # The last two nonzero terms share a partial. Adding them in FP32
    # overflows even though the sum of all three terms fits.
    x = np.zeros(16777259, np.float32)
    start = (x.size + 255) // 256
    x[0], x[start:start + 2] = 3e38, -2e38
    with Runtime(device="CPU") as rt:
        assert rt.Tensor(x).sum().item() == np.float32(x.sum(dtype=np.float64))


@pytest.mark.parametrize("partition,options,kernels", [
    ("base", {}, 1),
    ("cost", {}, 2),
    ("cost", {"POLY_PARTITION_MAX_BYTES": "1"}, 1),
    ("cost", {"SPLIT_REDUCEOP": "0"}, 1),
    ("cost", {"REDUCEOP_SPLIT_THRESHOLD": "32768"}, 1),
])
def test_partition_cuda_reduction_parallelism(monkeypatch, partition, options, kernels):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    for key in ("POLY_PARTITION_MAX_BYTES", "SPLIT_REDUCEOP", "REDUCEOP_SPLIT_THRESHOLD",
                "REDUCEOP_SPLIT_SIZE"):
        monkeypatch.delenv(key, raising=False)
    for key, value in options.items():
        monkeypatch.setenv(key, value)
    x = np.random.default_rng(108).normal(size=(4, 8192))
    with Runtime(device="CUDA", partition=partition) as rt:
        u = rt.Tensor(x).realize()
        y = u.square().sum(-1)
        before = rt.GlobalCounters.kernel_count
        actual = y.numpy()
        assert rt.GlobalCounters.kernel_count - before == kernels
        np.testing.assert_allclose(actual, (x * x).sum(-1), rtol=1e-10)


@pytest.mark.parametrize("dtype,cols,axis", [
    (np.float32, 4099, 1),
    (np.float64, 7842, 0),
    (np.float64, 11991, 1),
    (np.float64, 32771, 1),
    (np.float64, 65537, 1),
])
def test_partition_cuda_irregular_sum(dtype, cols, axis, monkeypatch):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    values = np.random.default_rng(42).uniform(-0.2, 0.2, (5, cols)).astype(dtype)
    if not axis:
        values = values.T.copy()
    # Padding must be neutral after the nonlinear map. exp(0) is not neutral.
    expected = np.exp(values.astype(np.float64)).sum(axis=axis)
    for policy, budget, count in (("cost", 0, 1), ("base", 65536, 1), ("cost", 65536, 2)):
        monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str(budget))
        with Runtime(device="CUDA", partition=policy) as rt:
            x = rt.Tensor(values).realize()
            y = x.exp().sum(axis=axis)
            before = rt.GlobalCounters.kernel_count
            actual = y.numpy()
            assert rt.GlobalCounters.kernel_count - before == count
            if dtype == np.float32 and count == 1:
                # The unsplit odd-length baseline adds serially, unlike NumPy sum.
                serial = np.add.accumulate(np.exp(values), axis=axis).take(-1, axis=axis)
                np.testing.assert_allclose(actual, serial, rtol=5e-7)
            else:
                np.testing.assert_allclose(actual, expected, rtol=5e-7 if dtype == np.float32 else 2e-12)
            np.testing.assert_array_equal(x.numpy(), values)


@pytest.mark.parametrize("rows,groups,cols,dtype,equality,kernels", [
    (1, 256, 4096, np.float32, True, 1),
    (1, 256, 4096, np.float32, False, 2),
    (1, 5, 1025, np.float64, True, 2),
    (8, 6, 4099, np.float64, True, 2),
    (8, 16, 4099, np.float64, True, 3),
])
def test_partition_cuda_conditional_reuse(rows, groups, cols, dtype, equality, kernels, monkeypatch):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    # Eight 4099-element rows can fit the unpadded producer and partials,
    # but not aligned storage. The small 1025-element case has spare capacity.
    monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str((rows * cols + 2048) * np.dtype(dtype).itemsize))
    rng = np.random.default_rng(180)
    a = rng.uniform(0.1, 0.9, (rows, 1, cols)).astype(dtype)
    bias = rng.uniform(0.0, 0.1, cols).astype(dtype)
    tags = rng.integers(0, groups, (1, 1, cols), dtype=np.int32)
    ids = np.arange(groups, dtype=np.int32).reshape(1, groups, 1)
    mask = tags == ids if equality else tags < ids
    expected = np.where(mask, np.sin(a.astype(np.float64) + bias), 0).sum(-1)
    with Runtime(device="CUDA", partition="cost", kernels=False) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE=0):
        x, y, labels, bins = (rt.Tensor(v).realize() for v in (a, bias, tags, ids))
        keep = labels == bins if equality else labels < bins
        before = rt.GlobalCounters.kernel_count
        actual = keep.where((x + y).sin(), 0.).sum(-1).numpy()
        np.testing.assert_allclose(actual, expected, rtol=3e-6 if dtype == np.float32 else 2e-12)
        assert rt.GlobalCounters.kernel_count - before == kernels


@pytest.mark.parametrize("spare,kernels", [(-1, 2), (0, 3)])
def test_partition_cuda_stage_tail_budget(spare, kernels, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    # The 48 output rows use 32 partials each. The 8 producer rows need
    # 125 extra elements each to fill complete 128-element tiles.
    budget = (48 * 32 + 8 * 4224) * 8
    monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str(budget + spare))
    monkeypatch.setenv("POLY_DUMP_KERNELS", "1")
    rng = np.random.default_rng(411)
    with Runtime(device="CUDA", partition="cost", kernels=False) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE=0):
        run = rt.jit(lambda x, y, labels, bins: (labels == bins).where((x + y).log(), 0.).sum(-1))
        try:
            for step in range(3):
                a = rng.uniform(1.05, 2., (8, 1, 4099))
                bias = rng.uniform(0., 0.1, a.shape[-1])
                labels = rng.integers(0, 6, a.shape[-1], dtype=np.int32)
                groups = np.arange(6, dtype=np.int32).reshape(1, 6, 1)
                inputs = [rt.Tensor(v).realize() for v in (a, bias, labels, groups)]
                capfd.readouterr()
                before = rt.GlobalCounters.kernel_count
                out = run(*inputs).numpy()
                expected = np.where(labels == groups, np.log(a + bias), 0.).sum(-1)
                np.testing.assert_allclose(out, expected, rtol=2e-12)
                if step == 0:
                    assert rt.GlobalCounters.kernel_count - before == kernels
                    assert ("data0_33792" in capfd.readouterr().err) == (kernels == 3)
                np.testing.assert_array_equal(inputs[0].numpy(), a)
            assert run.replay_count == 1
        finally:
            run.reset()


@pytest.mark.parametrize("selector", ["labels", "threshold"])
def test_partition_cuda_masked_sum(selector, monkeypatch):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    rng = np.random.default_rng(16)
    x = rng.uniform(0.1, 0.9, (8, 1, 4099))
    labels = rng.integers(0, 16, (1, 1, x.shape[-1]), dtype=np.int32)
    groups = np.arange(1, 17, dtype=np.int32).reshape(1, 16, 1)
    mask = labels + 1 == groups if selector == "labels" else x < groups / 16
    expected = np.where(mask, x, 0.).sum(-1)
    for policy, budget, count in (("base", 65536, 1), ("cost", 1, 1), ("cost", 65536, 2)):
        monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str(budget))
        with Runtime(device="CUDA", partition=policy, kernels=False) as rt:
            a, tags, bins = (rt.Tensor(v).realize() for v in (x, labels, groups))
            keep = tags + 1 == bins if selector == "labels" else a < bins.cast(dtypes.float64) / 16
            result = keep.where(a, 0.).sum(-1)
            before = rt.GlobalCounters.kernel_count
            out = result.numpy()
            assert rt.GlobalCounters.kernel_count - before == count
            np.testing.assert_allclose(out, expected, rtol=2e-12)
            np.testing.assert_array_equal(a.numpy(), x)


@pytest.mark.parametrize("spare,kernels", [(-1, 2), (0, 3)])
def test_partition_cuda_padded_reuse_and_replay(monkeypatch, spare, kernels):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    # Charge 16 partials per output and only the unpadded producer.
    budget = (8 * 16 * 16 + 8 * 4099) * 8
    monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str(budget + spare))
    rng = np.random.default_rng(16)
    with Runtime(device="CUDA", partition="cost", kernels=False) as rt:
        run = rt.jit(lambda x, labels, bins: (labels == bins).where(x.exp(), 0.).sum(-1))
        try:
            for step in range(3):
                x = rng.uniform(-0.2, 0.2, (8, 1, 4099))
                tags = rng.integers(0, 16, (1, 1, x.shape[-1]), dtype=np.int32)
                groups = np.arange(16, dtype=np.int32).reshape(1, 16, 1)
                inputs = [rt.Tensor(v).realize() for v in (x, tags, groups)]
                before = rt.GlobalCounters.kernel_count
                actual = run(*inputs).numpy()
                if step == 0:
                    assert rt.GlobalCounters.kernel_count - before == kernels
                expected = np.where(tags == groups, np.exp(x), 0.).sum(-1)
                np.testing.assert_allclose(actual, expected, rtol=2e-12)
            assert run.replay_count == 1
        finally:
            run.reset()


@pytest.mark.parametrize("operation", ["log", "reciprocal"])
def test_partition_cuda_padding_masks_domain_errors(operation):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    # Padding the input would evaluate log(0) or 1/0 in the extra lanes.
    a = np.random.default_rng(16).uniform(1.1, 3.0, size=(5, 4099))
    expected = getattr(np, operation)(a).sum(axis=-1)
    with Runtime(device="CUDA", partition="cost") as rt:
        x = rt.Tensor(a).realize()
        y = getattr(x, operation)().sum(-1)
        before = rt.GlobalCounters.kernel_count
        out = y.numpy()
        assert rt.GlobalCounters.kernel_count - before == 2
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out, expected, rtol=2e-12)
        np.testing.assert_array_equal(x.numpy(), a)


@pytest.fixture
def clang_map_partition(monkeypatch):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("splitting a single-use map for vectorization requires Clang")
    monkeypatch.setenv("CC", clang)
    monkeypatch.setenv("POLY_CPU_ORDERED_REDUCTIONS", "0")


@pytest.mark.usefixtures("clang_map_partition")
@pytest.mark.parametrize("operation,reference,base,cost", [
    (lambda x: x.exp().sum(-1), lambda x: np.exp(x).sum(-1), 1, 2),
    (lambda x: (x + 1).log().sum(-1), lambda x: np.log1p(x).sum(-1), 1, 2),
    (lambda x: x.tanh().sum(-1), lambda x: np.tanh(x).sum(-1), 1, 2),
    (lambda x: x.sin().sum(-1), lambda x: np.sin(x).sum(-1), 1, 1),
    (lambda x: x.square().sum(-1), lambda x: (x * x).sum(-1), 1, 1),
    (lambda x: x.softmax(-1), lambda x: np.exp(x) / np.exp(x).sum(-1, keepdims=True), 3, 4),
])
def test_cpu_partition_before_reduction(operation, reference, base, cost, monkeypatch):
    x = np.random.default_rng(42).uniform(-0.25, 0.25, (8, 1024))
    for policy, budget, expected in (("base", x.nbytes, base), ("cost", x.nbytes, cost),
                                     ("cost", x.nbytes - 1, base)):
        monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str(budget))
        with Runtime(device="CPU", partition=policy) as rt:
            a = rt.Tensor(x).realize()
            y = operation(a)
            before = rt.GlobalCounters.kernel_count
            actual = y.numpy()
            assert rt.GlobalCounters.kernel_count - before == expected
            np.testing.assert_allclose(actual, reference(x), rtol=1e-10, atol=1e-10)


@pytest.mark.usefixtures("clang_map_partition")
@pytest.mark.parametrize("op,ref", [
    (lambda x, b: (x - b).exp(), lambda x, b: np.exp(x - b)),
    (lambda x, b: (1 + x) ** b, lambda x, b: np.power(1 + x, b)),
])
def test_cpu_partition_multi_input_map(op, ref):
    rng = np.random.default_rng(42)
    x = rng.uniform(-0.25, 0.25, (8, 1024))
    bias = rng.uniform(-0.25, 0.25, 1024)
    for policy, kernels in (("base", 1), ("cost", 2)):
        with Runtime(device="CPU", partition=policy) as rt:
            a, b = rt.Tensor(x).realize(), rt.Tensor(bias).realize()
            y = op(a, b).sum(-1)
            before = rt.GlobalCounters.kernel_count
            actual = y.numpy()
            assert rt.GlobalCounters.kernel_count - before == kernels
            np.testing.assert_allclose(actual, ref(x, bias).sum(-1), rtol=1e-10)


@pytest.mark.parametrize("budget,kernels", [(65536, 2), (67584, 3)])
def test_partition_cuda_reuse_and_partials_share_one_budget(monkeypatch, budget, kernels):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    for key in ("SPLIT_REDUCEOP", "REDUCEOP_SPLIT_THRESHOLD", "REDUCEOP_SPLIT_SIZE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("POLY_PARTITION_MAX_BYTES", str(budget))
    rng = np.random.default_rng(108)
    x, w = rng.normal(size=8192), rng.normal(size=(4, 8192))
    with Runtime(device="CUDA", partition="cost") as rt:
        u, a = rt.Tensor(x).realize(), rt.Tensor(w).realize()
        # 64 partial sums per output take 2048 bytes, leaving space for the
        # 65536-byte transform only in the second configuration.
        y = (u.exp() * a).sum(-1)
        before = rt.GlobalCounters.kernel_count
        actual = y.numpy()
        assert rt.GlobalCounters.kernel_count - before == kernels
        np.testing.assert_allclose(actual, w @ np.exp(x), rtol=1e-10, atol=1e-10)


def test_partition_configuration(monkeypatch):
    for bad in (True, 'fast', 0):
        with pytest.raises(ValueError, match='partition'):
            Runtime(partition=bad)
    with Runtime(device='CPU', partition='cost') as rt:
        set_policy = _ffi.get_lib().poly_ctx_set_partition_policy
        assert set_policy(None, 0) == set_policy(rt._ctx, 2) == -1
        assert set_policy(rt._ctx, 0) == 0
        rt.Tensor([1., 2.]).square().realize()
        assert set_policy(rt._ctx, 0) == 0
        assert set_policy(rt._ctx, 1) == -1
    monkeypatch.setenv("POLY_PARTITION", "unknown")
    with pytest.raises(RuntimeError, match='POLY_PARTITION'):
        Runtime()


@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_bounded_tuning_keeps_inputs_and_respects_budget(device, monkeypatch, capfd, tmp_path):
    if device == "CUDA" and not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv('BEAM_DEBUG', '2')
    monkeypatch.setenv('POLY_DUMP_KERNELS', '1')
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    monkeypatch.setenv('CACHELEVEL', '2')
    rng = np.random.default_rng(42)
    a = rng.normal(size=(32, 64)).astype(np.float32)
    b = rng.normal(size=(64, 64)).astype(np.float32)
    with Runtime(device=device) as rt, Context(BEAM=0, NOOPT=0, IGNORE_BEAM_CACHE=0):
        x, y = rt.Tensor(a).realize(), rt.Tensor(b).realize()
        for budget, noopt, search in [(0, 0, False), (2, 0, True), (2, 0, False),
                                      (1, 0, True), (3, 1, False), (0, 0, False)]:
            with Context(POLY_TUNE=budget, NOOPT=noopt):
                rt.clear_caches()
                capfd.readouterr()
                out = (x @ y).numpy()
                diagnostics = capfd.readouterr().err
                assert ('TUNE_SEARCH:' in diagnostics) == search, diagnostics
                trials = diagnostics.count('uops ') if search else 0
                if search:
                    assert 0 < trials <= budget, diagnostics
                    # The heuristic and the final lowering are outside the trial budget.
                    compiled = diagnostics.count('=== KERNEL ') + diagnostics.count('=== CUDA KERNEL ')
                    assert 0 < compiled <= budget + 2, (budget, compiled)
                np.testing.assert_allclose(out, a @ b, rtol=2e-5, atol=2e-5)
                np.testing.assert_array_equal(x.numpy(), a)
                np.testing.assert_array_equal(y.numpy(), b)


@pytest.mark.parametrize("device,shape,budget", [
    ("CPU", (192, 96), 1), ("CUDA", (257, 2053), 1), ("CUDA", (512, 4096), 2),
])
def test_bounded_tuning_measures_and_restores_lowering(device, shape, budget, monkeypatch, capfd, tmp_path):
    marker = "__shfl_xor_sync" if device == "CUDA" else "const unsigned char"
    if device == "CUDA" and not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    if device == "CPU":
        import shutil
        clang = shutil.which("clang")
        if not clang:
            pytest.skip("the compact CPU tile requires Clang")
        monkeypatch.setenv("CC", clang)
        monkeypatch.setenv("NUM_CPU_THREADS", "4")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    monkeypatch.setenv("POLY_DUMP_KERNELS", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("CACHELEVEL", "2")
    rng = np.random.default_rng(42)
    a = rng.integers(-4, 5, shape).astype(np.float64)
    b = rng.integers(-4, 5, (96, 256)).astype(np.float64)
    expected = (a * a).sum(-1) if device == "CUDA" else a @ b
    with Runtime(device=device, partition="base", kernels=False) as rt, Context(
            BEAM=0, NOOPT=0, POLY_TUNE=budget, IGNORE_BEAM_CACHE=0):
        x, y = rt.Tensor(a).realize(), rt.Tensor(b).realize()

        def run():
            rt.clear_caches()
            capfd.readouterr()
            out = x.square().sum(-1) if device == "CUDA" else x @ y
            np.testing.assert_array_equal(out.numpy(), expected)
            return capfd.readouterr().err

        # No timing assumption. The trial must use the specialization even
        # when the heuristic wins, and both final kernels must match the winner.
        measured, comparison, final = run().partition("TUNE_COMPARE:")
        assert comparison and marker in measured
        if budget == 2:
            # Both GROUP(32) schedules must survive deduplication. Only the
            # first uses a warp shuffle to combine partial sums.
            assert measured.count("run opts=[Opt(GROUP,axis=0,arg=32)]") == 2
            assert sum(marker in kernel for kernel in measured.split("=== CUDA KERNEL ")) == 1
        chosen = "selected=1 " in final
        assert (marker in final) == chosen
        cached = run()
        assert "TUNE_SEARCH:" not in cached and (marker in cached) == chosen
        entry, = (tmp_path / "polygrad" / "beam").glob("*.bin")
        entry.write_bytes(entry.read_bytes()[:-1])
        assert "TUNE_SEARCH:" in run()


@pytest.mark.parametrize("device,shape,dtype,selected", [
    ("CPU", (24, 48, 80), np.float32, "UPCAST,axis=1,arg=8), Opt(UPCAST,axis=0,arg=4"),
    ("CPU", (17, 47, 33), np.float64, None),
    ("CUDA", (64, 80, 96), np.float64, "LOCAL,axis=1,arg=16), Opt(LOCAL,axis=0,arg=8"),
    ("CUDA", (64, 80, 96), np.float32, None),
    ("CUDA", (8, 4096), np.float64, "GROUP,axis=0,arg=128"),
    ("CUDA", (512, 4096), np.float64, "GROUP,axis=0,arg=32"),
    ("CUDA", (8, 4093), np.float64, "PADTO,axis=1,arg=64), Opt(GROUP,axis=0,arg=64"),
    ("CUDA", (8, 509), np.float64, None),
    ("INTERP", (24, 48, 80), np.float32, None),
])
def test_static_tuning_reuses_normal_lowering(device, shape, dtype, selected, monkeypatch, capfd):
    if device == "CPU" and selected:
        clang = shutil.which("clang")
        if clang is None:
            pytest.skip("the static CPU matrix tile requires Clang")
        monkeypatch.setenv("CC", clang)
    if device == "CUDA" and not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    monkeypatch.setenv("POLY_DUMP_KERNELS", "1")
    rng = np.random.default_rng(23)
    a = rng.normal(size=shape[:2]).astype(dtype)
    b = rng.normal(size=shape[1:]).astype(dtype) if len(shape) == 3 else None
    expected = a @ b if b is not None else a.sum(-1)
    with Runtime(device=device) as rt, Context(BEAM=0, NOOPT=0):
        x = rt.Tensor(a).realize()
        y = rt.Tensor(b).realize() if b is not None else None
        # Switch within one context without clearing the compiled program cache.
        for policy in [0, -1, 0]:
            with Context(POLY_TUNE=policy):
                capfd.readouterr()
                out = (x @ y if y is not None else x.sum(-1)).numpy()
                diagnostics = capfd.readouterr().err
                assert "TUNE_SEARCH:" not in diagnostics
                if policy == -1 and selected:
                    assert f"TUNE_STATIC: opts=[Opt({selected})" in diagnostics, diagnostics
                    assert diagnostics.count("=== KERNEL ") + diagnostics.count("=== CUDA KERNEL ") == 1
                else:
                    assert "TUNE_STATIC:" not in diagnostics
                tol = 2e-5 if dtype == np.float32 else 1e-11
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("shape,transpose,dtype,selected", [
    ((192, 96, 256), False, np.float64, True),
    ((164, 64, 128), False, np.float64, True),
    ((184, 96, 304), False, np.float32, False),  # 46 x 38 tiles leave just two workers
    ((256, 24, 96), False, np.float32, False),
    ((64, 1024, 128), True, np.float32, False),
])
def test_static_tuning_cpu_projection_workers(shape, transpose, dtype, selected, monkeypatch, capfd):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("the static CPU matrix tile requires Clang")
    monkeypatch.setenv("CC", clang)
    monkeypatch.setenv("NUM_CPU_THREADS", "4")
    monkeypatch.setenv("BEAM_DEBUG", "1")
    monkeypatch.setenv("POLY_DUMP_KERNELS", "1")
    rng = np.random.default_rng(42)
    m, k, n = shape
    # Exact products make missing or overlapping worker slices visible.
    a = rng.integers(-4, 5, (m, k)).astype(dtype)
    b = rng.integers(-4, 5, (n, k) if transpose else (k, n)).astype(dtype)
    with Runtime(device="CPU", kernels=False) as rt, Context(BEAM=0, NOOPT=0):
        x, y = rt.Tensor(a).realize(), rt.Tensor(b).realize()
        for policy in ("heuristic", "static"):
            with Context(POLY_TUNE=policy):
                capfd.readouterr()
                got = (x @ (y.T if transpose else y)).numpy()
                trace = capfd.readouterr().err
                tiled = selected and policy == "static"
                assert ("TUNE_STATIC:" in trace) == tiled
                assert ("const unsigned char" in trace) == tiled
                if tiled:
                    assert "Opt(THREAD," in trace and "_call_core(void **args, int core_id)" in trace
                np.testing.assert_array_equal(got, a @ (b.T if transpose else b))


@pytest.mark.parametrize("operation", ["bias", "affine", "scaled_add", "tanh"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_static_tuning_fused_cpu_projection(operation, dtype, monkeypatch, capfd):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("the static CPU matrix tile requires Clang")
    monkeypatch.setenv("CC", clang)
    monkeypatch.setenv("BEAM_DEBUG", "1")
    rng = np.random.default_rng(42)
    shapes = [(32, 64), (64, 96), (32, 96) if operation == "scaled_add" else (96,)]
    arrays = [rng.uniform(-0.2, 0.2, shape).astype(dtype) for shape in shapes]
    with Runtime(device="CPU", kernels=False) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x, w, b = [rt.Tensor(a).realize() for a in arrays]
        a, weight, bias = [u.astype(np.float64) for u in arrays]
        capfd.readouterr()
        before = rt.GlobalCounters.kernel_count
        out, ref = x @ w, a @ weight
        if operation == "scaled_add":
            out, ref = out * 0.125, ref * 0.125
        out, ref = out + b, ref + bias
        if operation == "affine":
            out, ref = out.relu(), np.maximum(ref, 0)
        if operation == "tanh":
            out, ref = out.tanh(), np.tanh(ref)
        actual = out.numpy()
        diagnostics = capfd.readouterr().err
        assert rt.GlobalCounters.kernel_count - before == 1
        tiled = "Opt(UPCAST,axis=1,arg=8), Opt(UPCAST,axis=0,arg=4)" in diagnostics
        assert tiled == (operation != "tanh"), diagnostics
        tol = 2e-6 if dtype == np.float32 else 2e-12
        np.testing.assert_allclose(actual, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("op", ["log", "reciprocal", "exp"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_static_tuning_cuda_guarded_row_sums(op, dtype, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    a = np.random.default_rng(42).uniform(1.05, 2.0, size=(512, 4099)).astype(dtype)
    with Runtime(device="CUDA", partition="cost") as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x = rt.Tensor(a).realize()
        capfd.readouterr()
        before = rt.GlobalCounters.kernel_count
        out = getattr(x, op)().sum(-1).numpy()
        assert rt.GlobalCounters.kernel_count - before == 1
        assert "Opt(PADTO,axis=1,arg=64), Opt(GROUP,axis=0,arg=64)" in capfd.readouterr().err
        ref = getattr(np, op)(a.astype(np.float64)).sum(axis=-1)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out, ref, rtol=3e-6 if dtype == np.float32 else 2e-12)
        np.testing.assert_array_equal(x.numpy(), a)


@pytest.mark.parametrize("partition", ["base", "cost"])
def test_cuda_local_size_respects_compiled_launch_bounds(partition, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("NOLOCALS", "1")
    monkeypatch.setenv("POLY_DUMP_KERNELS", "1")
    rng = np.random.default_rng(42)
    a, tags, bins = (rng.normal(size=s) for s in ((4, 1, 6143), (6143,), (1, 11, 1)))
    with Runtime(device="CUDA", partition=partition, kernels=False) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x, t, g = (rt.Tensor(v).realize() for v in (a, tags, bins))
        capfd.readouterr()
        out = (t < g).where(x, 0.).sum(-1).numpy()
        diag = capfd.readouterr().err
        np.testing.assert_allclose(out, np.where(tags < bins, a, 0.).sum(-1), rtol=1e-9, atol=1e-9)
        # A successful unit block can hide failures of the other timing probes.
        assert "__launch_bounds__(1)" in diag and "blockDim.x" in diag and "blockDim.y" in diag
        assert "cuLaunchKernel failed" not in diag


@pytest.mark.parametrize("selector,fill", [("eq", 0.), ("ne", 0.), ("lt", 0.), ("eq", 2.375)])
def test_static_tuning_cuda_masked_rows(selector, fill, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("POLY_DUMP_KERNELS", "1")
    monkeypatch.setenv("BEAM_DEBUG", "1")
    # The last column belongs to one group. An exceptional value there
    # must stay in the selected rows, and no padded lane may contribute.
    a = np.random.default_rng(42).integers(-7, 7, (9, 1, 4099)).astype(np.float64)
    a[:3, 0, -1] = [np.nan, np.inf, -np.inf]
    tags = np.arange(a.shape[-1], dtype=np.int32) % 17
    ids = np.arange(17, dtype=np.int32).reshape(1, 17, 1)

    def mask(x, y):
        if selector == "lt":
            return x < y
        return x == y if selector == "eq" else x != y

    expected = np.where(mask(tags, ids), a, fill).sum(-1)
    with Runtime(device="CUDA", partition="base", kernels=False) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x, labels, bins = (rt.Tensor(v).realize() for v in (a, tags, ids))
        capfd.readouterr()
        out = mask(labels, bins).where(x, fill).sum(-1).numpy()
        diag = capfd.readouterr().err
        np.testing.assert_array_equal(out, expected)
        assert ("Opt(PADTO,axis=2,arg=64)" in diag) == (fill == 0.)
        assert ("__shfl_xor_sync" in diag) == (fill == 0.)


def test_static_tuning_cuda_broadcast_tail(monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("BEAM_DEBUG", "1")
    rng = np.random.default_rng(43)
    a = rng.uniform(0.1, 0.5, (8, 4099))
    bias = rng.uniform(0.0, 0.1, a.shape[-1])
    with Runtime(device="CUDA", partition="base", kernels=False) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x, y = (rt.Tensor(v).realize() for v in (a, bias))
        capfd.readouterr()
        out = (x + y).sin().numpy()
        np.testing.assert_allclose(out, np.sin(a + bias), rtol=2e-12)
        assert "Opt(PADTO,axis=1,arg=128), Opt(LOCAL,axis=1,arg=128)" in capfd.readouterr().err


@pytest.mark.parametrize("rows,cols,lanes", [(512, 4096, 32), (9, 4099, 64), (8, 4096, 128)])
def test_static_tuning_cuda_warp_sum(rows, cols, lanes, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("POLY_DUMP_KERNELS", "1")
    # Exact sums expose any missing or duplicated partial. Distinct exceptional
    # rows also check that the final warp combine stays within one output.
    a = np.random.default_rng(42).integers(-100, 100, size=(rows, cols)).astype(np.float64)
    a[:3, -1] = [np.nan, np.inf, -np.inf]
    with Runtime(device="CUDA", partition="base", kernels=False) as rt, Context(BEAM=0, NOOPT=0):
        x = rt.Tensor(a).realize()
        for policy in ("heuristic", "static", "heuristic"):
            with Context(POLY_TUNE=policy):
                capfd.readouterr()
                got = x.sum(-1).numpy()
                source = capfd.readouterr().err
                assert ("__shfl_xor_sync" in source) == (policy == "static")
                if policy == "static":
                    assert f"__launch_bounds__({lanes})" in source
                    assert source.count("__syncthreads()") == int(lanes > 32)
                np.testing.assert_array_equal(got, a.sum(-1))


@pytest.mark.parametrize("n,padded", [(65537, True), (65536, False)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_static_tuning_cuda_pointwise_tail(n, padded, dtype, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("BEAM_DEBUG", "1")
    a = np.random.default_rng(42).uniform(0.5, 1.5, n).astype(dtype)
    with Runtime(device="CUDA", partition="base") as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x = rt.Tensor(a).realize()
        capfd.readouterr()
        out = (x.log() + x.reciprocal()).numpy()
        diag = capfd.readouterr().err
        assert ("Opt(PADTO,axis=0,arg=128), Opt(LOCAL,axis=0,arg=128)" in diag) == padded
        np.testing.assert_allclose(out, np.log(a) + 1 / a, rtol=2e-6 if dtype == np.float32 else 2e-12)
        np.testing.assert_array_equal(x.numpy(), a)


@pytest.mark.parametrize("pads,value", [((0, 7), 0), ((3, 21), -1)])
def test_static_tuning_preserves_existing_padding(pads, value, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    a = np.random.default_rng(705).uniform(0.5, 2, (17, 4099)).astype(np.float32)
    padding = ((0, 0), pads)
    with Runtime(device="CUDA", partition="base") as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x = rt.Tensor(a).realize()
        capfd.readouterr()
        actual = x.pad(padding, value=value).exp().sum(-1).numpy()
        expected = np.exp(np.pad(a.astype(np.float64), padding, constant_values=value)).sum(-1)
        np.testing.assert_allclose(actual, expected, rtol=2e-5)
        assert "Opt(PADTO" not in capfd.readouterr().err


def test_static_tuning_does_not_group_strided_cuda_loads(monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    a = np.random.default_rng(42).uniform(0.1, 1.0, size=(4099, 32))
    with Runtime(device="CUDA", partition="base") as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE="static"):
        x = rt.Tensor(a).realize()
        capfd.readouterr()
        out = x.sum(axis=0).numpy()
        assert "TUNE_STATIC:" not in capfd.readouterr().err
        np.testing.assert_allclose(out, a.sum(axis=0), rtol=2e-12)


@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_static_tuning_rejects_strided_float64_columns(device, monkeypatch, capfd):
    if device == "CUDA" and not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    rng = np.random.default_rng(829)
    a = rng.normal(size=(96, 128))
    b = rng.normal(size=(192, 128))
    with Runtime(device=device) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE=-1):
        x, y = rt.Tensor(a).realize(), rt.Tensor(b).realize()
        capfd.readouterr()
        out = (x @ y.T).numpy()
        diagnostics = capfd.readouterr().err
        assert "TUNE_STATIC:" not in diagnostics and "TUNE_SEARCH:" not in diagnostics
        np.testing.assert_allclose(out, a @ b.T, rtol=1e-10, atol=1e-10)


def test_tuning_rejected_candidates_do_not_poison_cache(monkeypatch, capfd, tmp_path):
    monkeypatch.setenv('BEAM_DEBUG', '2')
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    monkeypatch.setenv('CACHELEVEL', '2')
    monkeypatch.setenv('BEAM_UOPS_MAX', '1')
    a = np.arange(1024, dtype=np.float32).reshape(32, 32) % 7
    with Runtime(device='CPU') as rt, Context(BEAM=0, NOOPT=0, IGNORE_BEAM_CACHE=0, POLY_TUNE=2):
        x = rt.Tensor(a).realize()
        for _ in range(2):
            rt.clear_caches()
            capfd.readouterr()
            np.testing.assert_array_equal((x @ x).numpy(), a @ a)
            diagnostics = capfd.readouterr().err
            assert 'TUNE_SEARCH:' in diagnostics
            assert 'TUNE_COMPARE:' not in diagnostics


@pytest.mark.parametrize('operation', ['getitem', 'gather'])
def test_gather_collapse_policy_belongs_to_runtime(monkeypatch, operation):
    data = np.arange(38178, dtype=np.float64)
    data[0] = -0.0
    ids = np.array([4, 0, 4], dtype=np.int32)

    def check(rt, split):
        x, idx = rt.Tensor(data).realize(), rt.Tensor(ids).realize()
        before = rt.GlobalCounters.kernel_count
        out = (x[idx] if operation == 'getitem' else x.gather(0, idx)).numpy()
        np.testing.assert_array_equal(out, data[ids])
        assert rt.GlobalCounters.kernel_count - before == (2 if split else 1)
        assert np.signbit(out[1]) == (not split)

    monkeypatch.setenv('SPLIT_REDUCEOP', '1')
    monkeypatch.setenv('POLY_GATHER_COLLAPSE', '0')
    with Runtime(device='CPU') as original:
        monkeypatch.setenv('POLY_GATHER_COLLAPSE', '1')
        with Runtime(device='CPU') as optimized:
            check(original, True)
            monkeypatch.setenv('POLY_GATHER_COLLAPSE', '0')
            check(optimized, False)
            check(original, True)
    monkeypatch.setenv('SPLIT_REDUCEOP', '0')
    with Runtime(device='CPU') as unsplit:
        check(unsplit, False)


@pytest.mark.parametrize('device', ['CPU', 'CPU:X86', 'INTERP', 'CUDA'])
@pytest.mark.parametrize('operation', ['getitem', 'gather'])
@pytest.mark.parametrize('bits', [32, 64])
def test_large_gather_nan_bits_match_unsplit_read(device, operation, bits):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    patterns = ([0x7f800001, 0x7fc01234, 0xffc01234] if bits == 32 else
                [0x7ff0000000000001, 0x7ff8000000001234, 0xfff8000000001234])
    with Runtime(device=device) as rt:
        index = rt.Tensor(np.arange(len(patterns), dtype=np.int32)).realize()
        results = []
        for n in (16, 38178):
            data = np.zeros(n, dtype=f'uint{bits}')
            data[:len(patterns)] = patterns
            source = rt.Tensor(data.view(f'float{bits}')).realize()
            selected = source[index] if operation == 'getitem' else source.gather(0, index)
            # Compare through integer bitcast: Python float conversion can quiet
            # signaling NaNs. Each backend retains its existing unsplit behavior.
            results.append(selected.bitcast(getattr(dtypes, f'uint{bits}')).numpy())
        np.testing.assert_array_equal(results[1], results[0])


@pytest.mark.parametrize('device', ['CPU', 'CPU:X86', 'INTERP', 'CUDA'])
@pytest.mark.parametrize('operation', ['floor', 'trunc', 'mod', 'fmod'])
def test_large_gather_can_skip_unselected_divisions(device, operation):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Runtime(device=device) as rt:
        data = np.arange(38178, dtype=np.int32)
        denominators = np.zeros_like(data)
        denominators[[2, 7]] = 1
        source = rt.Tensor(data).realize()
        divisor = rt.Tensor(denominators).realize()
        index = rt.Tensor(np.array([2, 7], dtype=np.int32)).realize()
        value = {'floor': lambda: source // divisor,
                 'trunc': lambda: source.div(divisor, rounding_mode='trunc'),
                 'mod': lambda: source % divisor,
                 'fmod': lambda: source.fmod(divisor)}[operation]()
        expected = [2, 7] if operation in ('trunc', 'floor') else [0, 0]
        np.testing.assert_array_equal(value.gather(0, index).numpy(), expected)
        np.testing.assert_array_equal(source.numpy(), data)


@pytest.mark.parametrize('operation', ['getitem', 'gather'])
@pytest.mark.parametrize('computed', [False, True])
def test_large_gather_fusion_and_wide_bounds(operation, computed):
    with Runtime(device='CPU') as rt:
        n = 38178
        data = np.arange(n, dtype=np.float64)
        source = rt.Tensor(data).realize()
        # Equal low 32 bits must not turn either wide invalid index into 5.
        indices = np.array([5, 2**32 + 5, -2**32 + 5, n, 0, n - 1, -1, -n, -n - 1], dtype=np.int64)
        index = rt.Tensor(indices).realize()
        if computed:
            source = (source + 3) * 2
        selected = source[index] if operation == 'getitem' else source.gather(0, index)
        output = selected * 3 - 1
        normalized = np.where(indices < 0, indices + n, indices) if operation == 'getitem' else indices
        valid = (normalized >= 0) & (normalized < n)
        expected = np.zeros(len(indices), dtype=np.float64)
        expected[valid] = data[normalized[valid]]
        if computed:
            expected[valid] = (expected[valid] + 3) * 2
        before = rt.GlobalCounters.kernel_count
        np.testing.assert_array_equal(output.numpy(), expected * 3 - 1)
        assert rt.GlobalCounters.kernel_count - before == 1


@pytest.mark.parametrize('computed', [False, True])
def test_large_gather_embedding_rows(computed):
    with Runtime(device='CPU') as rt:
        data = np.arange(38178 * 4, dtype=np.float32).reshape(38178, 4)
        source = rt.Tensor(data).realize()
        index = rt.Tensor(np.array([38177, 5, 0, 5], dtype=np.int32)).realize()
        if computed:
            source = source * 2 - 3
        output = source[index]
        expected = data[[38177, 5, 0, 5]]
        if computed:
            expected = expected * 2 - 3
        before = rt.GlobalCounters.kernel_count
        np.testing.assert_array_equal(output.numpy(), expected)
        assert rt.GlobalCounters.kernel_count - before == 1


@pytest.mark.parametrize('device', ['CPU', 'CPU:X86', 'INTERP', 'CUDA'])
@pytest.mark.parametrize('n', [32768, 38178])
def test_large_gather_signed_zero_consumer(device, n):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Runtime(device=device) as rt:
        data = np.zeros(n, dtype=np.float32)
        data[1] = -0.0
        source = rt.Tensor(data).realize()
        index = rt.Tensor(np.array([1, 0, n], dtype=np.int32)).realize()
        # A fused consumer observes the selected bit pattern. An invalid
        # index must still supply positive zero.
        selected = source.gather(0, index)
        result = (selected.reciprocal() > 0).where(10, 20)
        before = rt.GlobalCounters.kernel_count
        np.testing.assert_array_equal(result.numpy(), [20, 10, 10])
        assert rt.GlobalCounters.kernel_count - before == 1


def test_large_gather_shared_producer_and_dense_sum():
    with Runtime(device='CPU') as rt:
        n = 38178
        data = np.arange(n, dtype=np.float64)
        source = rt.Tensor(data).realize()
        index = rt.Tensor(np.array([1, 6, 9], dtype=np.int32)).realize()
        other = rt.Tensor(np.array([n - 1, 5, 0], dtype=np.int32)).realize()
        source.assign(source + 7)
        index.assign(index + 1)
        shared = source * 2
        a = shared.gather(0, index) * 3 - 1
        b = shared[other]
        total = shared.sum()
        a.realize(b, total, shared)
        expected = (data + 7) * 2
        np.testing.assert_array_equal(a.numpy(), expected[[2, 7, 10]] * 3 - 1)
        np.testing.assert_array_equal(b.numpy(), expected[[-1, 5, 0]])
        np.testing.assert_array_equal(total.numpy(), expected.sum())
        np.testing.assert_array_equal(shared.numpy(), expected)
        np.testing.assert_array_equal(index.numpy(), [2, 7, 10])


def test_large_gather_keeps_pending_mutations_and_backward_sum():
    with Runtime(device='CPU') as rt:
        n = 38178
        data = np.arange(n, dtype=np.float32)
        source = rt.Tensor(data).realize()
        index = rt.Tensor(np.arange(16, dtype=np.int32)).realize()
        source.assign(source + 7)
        index.assign(index + 3)
        np.testing.assert_array_equal(source[index].numpy(), data[3:19] + 7)
        np.testing.assert_array_equal(source.numpy(), data + 7)
        np.testing.assert_array_equal(index.numpy(), np.arange(16) + 3)
        # The backward scatter-add reduces over 32768 output positions. Its
        # indexed value depends on that range, so it must retain the real sum.
        parameter = rt.Tensor(np.arange(16, dtype=np.float32)).realize()
        repeated = np.arange(32768, dtype=np.int32) % 16
        selected = parameter[rt.Tensor(repeated).realize()]
        grad = selected.sum().gradient(parameter)[0]
        np.testing.assert_array_equal(grad.numpy(), np.full(16, 2048, dtype=np.float32))


@pytest.mark.parametrize('device', ['CPU', 'CPU:X86', 'INTERP', 'CUDA'])
@pytest.mark.parametrize('dtype', [dtypes.float32, dtypes.float64])
@pytest.mark.parametrize('n,width', [(2, 8), (54, 32)])
def test_dead_stage_reservoir_preserves_values_and_fusion(device, dtype, n, width):
    if device == 'CUDA' and not Device.cuda_available():
        pytest.skip('poly_cuda_available() returned false')
    with Runtime(device=device) as rt:
        initial = np.arange(n * width, dtype=np.float64).reshape(n, 1, width)
        a = rt.Tensor(initial, dtype=dtype).realize()
        b = rt.Tensor(np.ones_like(initial), dtype=dtype).realize()

        def step(a, b):
            p = (a + 1).contiguous()
            pieces = []
            for i in range(n):
                t = p[i]
                moved = t[:, 1:].cat(t[:, :1], dim=1)
                pieces.append(b[i, :, :2].cat(moved[:, 2:-2], b[i, :, -2:], dim=1))
            return a.assign(pieces[0].stack(*pieces[1:], dim=0)).realize()

        fn = rt.jit(step)
        expected = initial.copy()
        try:
            for iteration in range(4):
                expected = np.roll(expected + 1, -1, axis=-1)
                expected[:, :, :2] = expected[:, :, -2:] = 1
                before = rt.GlobalCounters.kernel_count
                fn(a, b)
                np.testing.assert_array_equal(a.numpy(), expected)
                # The dead wrapped segment must not create one copy per slice.
                count = rt.GlobalCounters.kernel_count - before
                # CUDA may batch the two captured kernels into one graph launch.
                assert count in ((1, 2) if device == 'CUDA' and iteration >= 1 else (2,))
        finally:
            fn.reset()


def test_dead_stage_chained_unrealized_setitem_gradient():
    # Tinygrad PR #15053: never substitute Invalid into the comparison inside g1.
    g1 = Tensor.zeros(4).contiguous()
    g1[2] = Tensor(1.)
    g2 = Tensor.zeros(5, 4).contiguous()
    g2[0] = g1
    x = Tensor.arange(16).reshape(4, 4).cast(dtypes.float32)
    np.testing.assert_array_equal(
        x.pad(((1, 0), (0, 0))).gradient(x, gradient=g2)[0].numpy(), np.zeros((4, 4)))


@pytest.mark.parametrize('operation,dtype,expected', [
    ('ifloordiv', 'int32', [4, 8]), ('ipow', 'float32', [64, 256]),
    ('iand', 'int32', [0, 0]), ('ior', 'int32', [10, 18]),
    ('ixor', 'int32', [10, 18]), ('ilshift', 'int32', [32, 64]),
    ('irshift', 'int32', [2, 4]), ('imatmul', 'float32', [[4, 0], [0, 4]]),
])
def test_inplace_operator_preserves_alias_and_store_shape(operation, dtype, expected):
    import operator
    from polygrad.tensor import _shape_from_uop
    matrix = operation == 'imatmul'
    x = Tensor([[2, 0], [0, 2]] if matrix else [8, 16], dtype=dtype).realize()
    alias, parameters = x, [x]
    view = x.reshape(-1)
    rhs = Tensor([[2, 0], [0, 2]], dtype=dtype) if matrix else 2
    result = getattr(operator, operation)(x, rhs)
    assert result is alias is parameters[0]
    store = result.uop.src[1]
    assert store.op_name == 'STORE'
    assert _shape_from_uop(x._ctx, store.src[0].raw) == _shape_from_uop(x._ctx, store.src[1].raw)
    np.testing.assert_array_equal(result.numpy(), expected)
    np.testing.assert_array_equal(alias.numpy(), expected)
    np.testing.assert_array_equal(view.numpy(), np.array(expected).reshape(-1))


def test_split_chunk_admission_empty_and_view_contract():
    x = Tensor([1, 2, 3, 4])
    for sizes, expected in [(8, [[1, 2, 3, 4]]), (3, [[1, 2, 3], [4]]),
                            ([0, 1, 3], [[], [1], [2, 3, 4]])]:
        parts = x.split(sizes, dim=-1)
        assert isinstance(parts, tuple)
        assert [p.numpy().tolist() for p in parts] == expected
    for sizes in (0, -1, [1, 1], [3, 3], []):
        with pytest.raises((AssertionError, ValueError)):
            x.split(sizes)
    for dim in (-2, 1):
        with pytest.raises(IndexError):
            x.split(2, dim)
    empty = Tensor.zeros(0)
    assert [p.shape for p in empty.split(8)] == [(0,)]
    assert [p.shape for p in empty.split(0)] == [(0,)]
    assert [p.shape for p in empty.chunk(chunks=3)] == [(0,)] * 3
    assert [p.numpy().tolist() for p in x.chunk(chunks=3)] == [[1, 2], [3, 4]]
    for chunks in (0, -1):
        with pytest.raises(AssertionError):
            x.chunk(chunks)
    # A split is a view operation, with the original storage and gradient path.
    x = Tensor([1., 2., 3., 4.]).realize()
    left, right = x.split(2)
    right.assign(Tensor([9., 10.])).realize()
    np.testing.assert_array_equal(x.numpy(), [1., 2., 9., 10.])
    left.sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [1., 1., 0., 0.])


@pytest.mark.parametrize('device', ['CPU', 'INTERP'])
@pytest.mark.parametrize('noopt', [0, 1])
def test_floating_rounding_at_cast_alu_and_storage(device, noopt):
    with Context(NOOPT=noopt), Runtime(device=device) as rt:
        x = rt.Tensor([1.005859375, 1.00390625, 1.01171875, -1.005859375]).realize()
        expected = [1.0078125, 1., 1.015625, -1.0078125]
        np.testing.assert_array_equal(x.cast(dtypes.bfloat16).cast(dtypes.float32).numpy(), expected)
        stored = x.cast(dtypes.bfloat16).contiguous().realize()
        np.testing.assert_array_equal(stored.cast(dtypes.float32).numpy(), expected)
        a = rt.Tensor([1., 1.], dtype=dtypes.bfloat16).realize()
        b = rt.Tensor([.005859375, .01171875], dtype=dtypes.bfloat16).realize()
        np.testing.assert_array_equal((a + b).cast(dtypes.float32).numpy(), [1.0078125, 1.015625])
        wide = rt.Tensor([16777217.], dtype=dtypes.float64).realize()
        np.testing.assert_array_equal(wide.cast(dtypes.float32).cast(dtypes.float64).numpy(), [16777216.])


@pytest.mark.parametrize('noopt', [0, 1])
@pytest.mark.parametrize('size', [1, 4, 17])
def test_cpu_bfloat16_rounds_between_operations(size, noopt):
    # ClangRenderer rounds each BF16 ALU result, not just stores. Keep sources
    # realized so constant folding cannot supply the expected rounding.
    with Context(NOOPT=noopt), Runtime(device='CPU') as rt:
        a = rt.Tensor([1.] * size, dtype=dtypes.bfloat16).realize()
        b = rt.Tensor([1 / 256] * size, dtype=dtypes.bfloat16).realize()
        c = rt.Tensor([1 / 256] * size, dtype=dtypes.bfloat16).realize()
        # Both compilers simplify (a+b)+b into a+2*b; distinct buffers keep
        # this a two-addition regression rather than testing reassociation.
        np.testing.assert_array_equal(((a + b) + c).float().numpy(), [1.] * size)
        np.testing.assert_array_equal(((a + b) > a).numpy(), [False] * size)
        np.testing.assert_array_equal((a + b).bitcast(dtypes.uint16).numpy(), [0x3f80] * size)


@pytest.mark.parametrize('noopt', [0, 1])
def test_cpu_bfloat16_constants_specials_and_reductions(noopt):
    with Context(NOOPT=noopt), Runtime(device='CPU') as rt:
        raw = np.array([0, 0x8000, 1, 0x8001, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1], dtype=np.uint16)
        x = rt.Tensor(raw).realize().bitcast(dtypes.bfloat16).realize()
        np.testing.assert_array_equal(x.bitcast(dtypes.uint16).numpy(), raw)
        expected = (raw.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_equal(x.float().numpy(), expected)
        # Constants and masked values must carry raw BF16 bits, including -0.
        gate = rt.Tensor([True, False] * 4 + [True]).realize()
        for value in (1., -2., -0., np.inf, -np.inf, np.nan):
            constant = rt.Tensor.full((9,), float(value), dtype=dtypes.bfloat16)
            out = gate.where(constant, x).float().numpy()
            np.testing.assert_equal(out, np.where([True, False] * 4 + [True], value, expected))
        y = rt.Tensor([[1., -2., 3., -4.], [5., -6., 7., -8.]], dtype=dtypes.bfloat16).realize()
        np.testing.assert_array_equal(y.max(axis=1).float().numpy(), [3., 7.])
        np.testing.assert_array_equal(y.min(axis=1).float().numpy(), [-4., -8.])
        np.testing.assert_array_equal(y.sum(axis=1).float().numpy(), [-2., -2.])


@pytest.mark.parametrize('noopt', [0, 1])
def test_cpu_bfloat16_math_casts_matmul_softmax(noopt):
    # Exact v0.15 Clang CPU results, including intermediate BF16 rounding.
    with Context(NOOPT=noopt), Runtime(device='CPU') as rt:
        x = rt.Tensor([.125, .5, 1., 1.5, 3.], dtype=dtypes.bfloat16).realize()
        expected = {
            'exp': [1.1328125, 1.6484375, 2.71875, 4.46875, 20.125],
            'log': [-2.078125, -.69140625, 0., .404296875, 1.09375],
            'sqrt': [.353515625, .70703125, 1., 1.2265625, 1.734375],
            'sin': [.12451171875, .478515625, .83984375, .99609375, .1416015625],
        }
        for name, values in expected.items():
            np.testing.assert_array_equal(getattr(x, name)().float().numpy(), values)
        for dtype in (dtypes.int32, dtypes.float16, dtypes.float64):
            values = [257, -259, 1027] if dtype == dtypes.int32 else [1.005859375, -1.01171875, .125]
            expected_cast = [256., -260., 1024.] if dtype == dtypes.int32 else [1.0078125, -1.015625, .125]
            source = rt.Tensor(values, dtype=dtype).realize()
            np.testing.assert_array_equal(source.cast(dtypes.bfloat16).float().numpy(), expected_cast)
        a = rt.Tensor(np.arange(15, dtype=np.float32).reshape(3, 5) / 16, dtype=dtypes.bfloat16).realize()
        b = rt.Tensor(np.arange(20, dtype=np.float32).reshape(5, 4) / 32, dtype=dtypes.bfloat16).realize()
        np.testing.assert_array_equal((a @ b).float().numpy(), [
            [.234375, .25390625, .2734375, .29296875],
            [.625, .6953125, .76171875, .828125],
            [1.015625, 1.1328125, 1.25, 1.3671875],
        ])
        np.testing.assert_array_equal(a.softmax().float().numpy(),
                                      [[.17578125, .1865234375, .19921875, .2119140625, .2255859375]] * 3)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_log_ndtr_tails_and_derivatives(dtype):
    with Runtime(device='CPU') as rt:
        values = np.array([-100, -40, -10, -2, 0, 2, 8, 10], dtype=dtype)
        expected = [-5005.524208694205, -804.6084420137539, -53.23128515051248,
                    -3.7831843336820317, -0.6931471805599453, -0.023012909328963486,
                    -6.220960574271743e-16, -7.619853024160473e-24]
        x = rt.Tensor(values).realize()
        y = x.log_ndtr()
        np.testing.assert_allclose(y.numpy(), expected, rtol=5e-6 if dtype == 'float32' else 2e-13, atol=0)
        center = rt.Tensor(np.array([0], dtype=dtype)).realize()
        d1, = center.log_ndtr().sum().gradient(center)
        d2, = d1.sum().gradient(center)
        tol = 5e-6 if dtype == 'float32' else 2e-13
        np.testing.assert_allclose(d1.numpy(), [math.sqrt(2 / math.pi)], rtol=tol)
        np.testing.assert_allclose(d2.numpy(), [-2 / math.pi], rtol=tol)
        special = rt.Tensor(np.array([-np.inf, np.inf, np.nan], dtype=dtype)).log_ndtr().numpy()
        assert special[0] == -np.inf and special[1] == 0 and np.isnan(special[2])


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_core_probability_special_functions(dtype):
    # Public methods must use the same composition as direct C graph callers.
    with Runtime(device='CPU') as rt:
        cases = {
            'erf': ([0, 0.1, -1, 3], [0, 0.1124629160182849, -0.8427007929497149, 0.9999779095030014]),
            'erfc': ([0, 3, 8], [1, 2.209049699858544e-5, 1.1224297172982928e-29]),
            'erfinv': ([0, 1e-8, -0.5, 0.99], [0, 8.86226925452758e-9, -0.4769362762044699, 1.8213863677184495]),
            'ndtri': ([0.5, 1e-8, 1e-4], [0, -5.612001244174789, -3.7190164854556804]),
            'digamma': ([-6.5, 1, 6], [1.9467574842460869, -0.5772156649015329, 1.7061176684318005]),
            'lgamma': ([-6.5, 0.5, 3.2], [-6.389634350909334, 0.5723649429247001, 0.8854048271549091]),
        }
        for name, (values, expected) in cases.items():
            x = rt.Tensor(np.array(values, dtype=dtype)).realize()
            raw = getattr(_ffi._lib, 'poly_uop_' + name)(x._ctx, x.uop.raw)
            y = getattr(x, name)()
            assert y.uop.raw == raw
            np.testing.assert_allclose(y.numpy(), expected, rtol=4e-6 if dtype == 'float32' else 3e-13, atol=0)
        for name, value, first, second in [
            ('lgamma', 3.2, 0.9988388912865996, 0.3663211907314008),
            ('lgamma', -6.5, 1.9467574842460869, 9.726988504392654),
            ('erfinv', 0, 0.8862269254527580, 0),
            ('ndtri', 0.5, 2.5066282746310005, 0),
        ]:
            x = rt.Tensor(np.array([value], dtype=dtype)).realize()
            y = getattr(x, name)()
            d1, = y.sum().gradient(x)
            d2, = d1.sum().gradient(x)
            tol = 4e-6 if dtype == 'float32' else 3e-12
            np.testing.assert_allclose(d1.numpy(), [first], rtol=tol, atol=tol)
            np.testing.assert_allclose(d2.numpy(), [second], rtol=tol, atol=tol)


@pytest.mark.parametrize('dtype', ['int32', 'float32'])
@pytest.mark.parametrize('correction', [0, 1, 3, 4])
def test_core_variance_matches_tensor_graph(dtype, correction):
    with Runtime(device='CPU') as rt:
        x = rt.Tensor(np.array([[1, 2, 3], [2, 4, 7]], dtype=dtype)).realize()
        raw = _ffi._lib.poly_uop_var_reduce(x._ctx, x.uop.raw, 1, 0, correction)
        expected = x.var(axis=1, correction=correction)
        assert raw == expected.uop.raw
        values = expected.numpy()
        if correction >= 3:
            assert np.isinf(values).all()
        else:
            data = x.numpy().astype(np.float32)
            squares = (data - data.mean(axis=1, keepdims=True)) ** 2
            # Upstream #18150 retains fractional squared deviations for integer input.
            numerator = squares.sum(axis=1)
            np.testing.assert_allclose(values, numerator / (3 - correction), rtol=1e-6)


@pytest.mark.parametrize('count', [1, 2, 3, 4])
def test_variance_uses_bound_extent(count):
    with Runtime(device='INTERP') as rt:
        n = rt.Variable('variance_batch', 1, 4).bind(count)
        data = np.arange(12, dtype=np.float32).reshape(4, 3)
        x = rt.Tensor(data)[:n]
        actual = x.var(axis=0, correction=0).numpy()
        np.testing.assert_allclose(actual, data[:count].var(axis=0), rtol=1e-6)


@pytest.mark.parametrize('dtype', ['int32', 'int64', 'float32', 'float64'])
@pytest.mark.parametrize('name', ['sigmoid', 'abs', 'sign', 'round', 'isinf', 'isnan', 'silu', 'softplus', 'triu', 'tril'])
def test_remaining_core_composites_match_frontend(dtype, name):
    with Runtime(device=os.environ.get('POLY_DEV', 'CPU')) as rt:
        values = [[-3, -1, 0], [1, 3, 16777217]]
        if dtype == 'int64': values[-1][-1] = 2**53 + 1
        if dtype.startswith('float'): values = [[-3.5, -1.5, -.5], [.5, 1.5, 3.5]]
        x = rt.Tensor(np.array(values, dtype=dtype)).realize()
        fn = getattr(_ffi._lib, 'poly_tensor_' + name)
        fn.restype = _ffi._ptr
        params = [1.] if name == 'softplus' else [-1] if name in ('triu', 'tril') else []
        fn.argtypes = [_ffi._ptr, _ffi._ptr] + ([ctypes.c_double if name == 'softplus' else ctypes.c_int] if params else [])
        core = x._make_result_from_core(fn(x._ctx, x._tensor, *params), None)
        expected = getattr(x, name)(*params)
        assert core.dtype == expected.dtype
        assert core.uop.raw == expected.uop.raw
        assert core._core_uop_logical_raw(core._tensor) == expected._core_uop_logical_raw(expected._tensor)
        np.testing.assert_allclose(core.numpy(), expected.numpy(), rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize('dtype', ['int32', 'int64', 'float32', 'float64'])
@pytest.mark.parametrize('name', ['relu', 'floor', 'ceil', 'leaky_relu', 'mish', 'hardswish', 'elu'])
def test_core_composites_match_scalar_program(dtype, name):
    # Exercise the C entrypoints even before a frontend delegates to them.
    def hardswish(x):
        x = x.cast(least_upper_float(x.dtype))
        return x * (x + 3).relu6() * (1 / 6)

    programs = {
        'relu': lambda x: (x > 0).where(x, 0),
        'floor': lambda x: (x < x.trunc()).where(x.trunc() - 1, x.trunc()),
        'ceil': lambda x: (x > x.trunc()).where(x.trunc() + 1, x.trunc()),
        'leaky_relu': lambda x: (x < 0).where(.01 * x, x),
        'mish': lambda x: x * x.softplus().tanh(),
        'hardswish': hardswish,
        'elu': lambda x: (x > 0).where(x, 1.0 * ((x - x.relu()).exp() - 1)),
    }
    with Runtime(device=os.environ.get('POLY_DEV', 'CPU')) as rt:
        values = [-16777217, -3, -1, 0, 1, 3, 16777217]
        if dtype == 'int64': values = [-2**53 - 1, *values, 2**53 + 1]
        if dtype.startswith('float'): values = [-3.5, -1.25, -0., 0., .25, 3.5]
        x = rt.Tensor(np.array(values, dtype=dtype)).realize()
        fn = getattr(_ffi._lib, 'poly_tensor_' + name)
        fn.restype = _ffi._ptr
        params = [.01] if name == 'leaky_relu' else [1.] if name == 'elu' else []
        fn.argtypes = [_ffi._ptr, _ffi._ptr] + ([ctypes.c_double] if params else [])
        core = x._make_result_from_core(fn(x._ctx, x._tensor, *params), x.shape)
        expected = programs[name](x)
        assert core.dtype == expected.dtype
        assert core.uop.raw == expected.uop.raw
        frontend = getattr(x, name)(*params)
        assert frontend.uop.raw == core.uop.raw
        np.testing.assert_allclose(core.numpy(), expected.numpy(), rtol=2e-6, atol=1e-7)
        if name in ('relu', 'floor', 'ceil') and dtype.startswith('int'):
            exact = np.maximum(values, 0) if name == 'relu' else values
            np.testing.assert_array_equal(core.numpy(), np.array(exact, dtype=dtype))


@pytest.mark.parametrize('slope', [0, 1, 0.0, 1.0, .01])
def test_leaky_relu_preserves_slope_dtype(slope):
    with Runtime(device=os.environ.get('POLY_DEV', 'CPU')) as rt:
        x = rt.Tensor(np.array([-16777217, 16777217], dtype=np.int64)).realize()
        expected = (x < 0).where(slope * x, x)
        got = x.leaky_relu(slope)
        assert got.uop.raw == expected.uop.raw
        np.testing.assert_array_equal(got.numpy(), expected.numpy())
        param = rt.Tensor(np.array([[.25], [.5]], dtype=np.float32))
        got = x.leaky_relu(param)
        expected = (x < 0).where(param * x, x)
        assert got.uop.raw == expected.uop.raw
        np.testing.assert_array_equal(got.numpy(), expected.numpy())


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_tanh_accuracy_and_finite_gradients(dtype):
    npdtype = np.dtype(dtype)
    boundary = np.array([.25, 20], dtype=npdtype)
    positive = np.concatenate([np.geomspace(1e-30, .25, 150), np.linspace(.25, 20, 150),
                               np.nextafter(boundary, npdtype.type(0)), boundary,
                               np.nextafter(boundary, npdtype.type(np.inf))])
    data = np.concatenate([-positive, positive, [-0., 0., -1000., 1000.]]).astype(npdtype)
    device = os.environ.get('POLY_DEV', 'CPU')
    with Runtime(device=device) as rt:
        x = rt.Tensor(data, dtype=dtype)
        y = x.tanh()
        y.sum().backward()
        expected = np.tanh(data.astype(np.float64)).astype(npdtype)
        tolerance = 3e-7 if dtype == 'float32' else 3e-15
        np.testing.assert_allclose(y.numpy(), expected, atol=0, rtol=tolerance)
        np.testing.assert_array_equal(np.signbit(y.numpy()[-4:-2]), [True, False])
        grad = x.grad.numpy()
        assert np.isfinite(grad).all()
        np.testing.assert_allclose(grad, 1-np.tanh(data.astype(np.float64))**2,
                                   atol=tolerance*4, rtol=tolerance*4)
        special = rt.Tensor(np.array([-np.inf, np.inf, np.nan], npdtype), dtype=dtype).tanh().numpy()
        np.testing.assert_array_equal(special[:2], [-1, 1])
        assert np.isnan(special[2])


@pytest.mark.parametrize('diagonal', [2**32, 2**31-2, 2**31-1, -2**32, 2**63-2, 2**63-1, -2**63])
def test_shared_triangular_diagonal_is_not_narrowed(diagonal):
    x = Tensor.ones(2, 2)
    # NumPy's own tri() overflows its arange at INT64_MIN. Coordinate
    # differences give an independent exact-integer oracle for all offsets.
    lower = [[float(c - r <= diagonal) for c in range(2)] for r in range(2)]
    upper = [[float(c - r >= diagonal) for c in range(2)] for r in range(2)]
    np.testing.assert_array_equal(x.tril(diagonal).numpy(), lower)
    np.testing.assert_array_equal(x.triu(diagonal).numpy(), upper)


@pytest.mark.parametrize('dtype', ['int32', 'int64', 'uint32', 'uint64', 'float32', 'float64', 'bool'])
@pytest.mark.parametrize('operation', ['triu', 'tril'])
def test_shared_triangular_tensor_diagonal_preserves_index_offsets(dtype, operation):
    if np.issubdtype(np.dtype(dtype), np.integer):
        info = np.iinfo(dtype)
        diagonals = [0, 1, info.max, [[info.min, 0, info.max]]]
        if dtype == 'uint64': diagonals += [2**63, [[1, 2**63, info.max]]]
    elif dtype == 'bool':
        diagonals = [False, True, [[False, True, False]]]
    else:
        diagonals = [.5, [[-.5, 0., .5]]]
    with Runtime(device=os.environ.get('POLY_DEV', 'CPU')) as rt:
        data = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
        row = np.arange(3, dtype=object).reshape(3, 1)
        col = np.arange(3, dtype=object)
        for diagonal in diagonals:
            # A one-element array keeps scalar offsets as runtime inputs;
            # a zero-dimensional NumPy value can become a typed constant.
            storage = np.atleast_1d(np.array(diagonal, dtype=dtype))
            offset = rt.Tensor(storage).realize()
            exact = np.array(diagonal, dtype=object)
            mask = row + exact <= col if operation == 'triu' else ~(row + exact + 1 <= col)
            actual = getattr(rt.Tensor(data), operation)(offset).numpy()
            np.testing.assert_array_equal(actual, np.where(mask, data, 0))


@pytest.mark.parametrize('diagonal', [-2**80, 2**80])
def test_shared_triangular_weak_diagonal_beyond_int64(diagonal):
    # Tensor.const is the existing arbitrary-width UOp adapter. Plain Tensor
    # scalar construction still has its separate int64 admission contract.
    x, offset = Tensor.ones(2, 2), Tensor.const(diagonal)
    np.testing.assert_array_equal(x.triu(offset).numpy(), np.full((2, 2), diagonal < 0))
    np.testing.assert_array_equal(x.tril(offset).numpy(), np.full((2, 2), diagonal > 0))


def test_shared_repeat_preserves_shape_errors_and_unit_axes():
    with pytest.raises(ValueError): Tensor.ones(4, 6, 3).repeat(2, 4)
    np.testing.assert_array_equal(Tensor.ones(2, 1).repeat(3).numpy(), np.ones(6))


def test_shared_composites_preserve_wide_integer_bounds_and_parameters():
    with Runtime(device=os.environ.get('POLY_DEV', 'CPU')) as rt:
        values = np.array([-2**53-1, -16777217, -1, 0, 1, 16777217, 2**53+1], dtype=np.int64)
        x = rt.Tensor(values).realize()
        np.testing.assert_array_equal(x.abs().numpy(), np.abs(values))
        np.testing.assert_array_equal(x.sign().numpy(), np.sign(values))
        np.testing.assert_array_equal(x.clamp(-2**53-1, 2**53+1).numpy(), values)
        bound = rt.Tensor(np.array([2**53+1], dtype=np.int64))
        np.testing.assert_array_equal(x.clamp(min_=bound).numpy(), np.full_like(values, 2**53+1))
        np.testing.assert_array_equal((x == bound).numpy(), values == 2**53+1)
        np.testing.assert_array_equal((x >= bound).numpy(), values >= 2**53+1)
        np.testing.assert_array_equal(x.logical_not().numpy(), values == 0)
        for dtype in ('float32', 'float64'):
            y = rt.Tensor(np.array([[-3, -1, 0], [1, 3, 5]], dtype=dtype))
            beta = rt.Tensor(np.array([[.25], [.5]], dtype=dtype))
            actual = y.softplus(beta)
            z, zero = (y * beta)._broadcasted(0.0)
            positive = z > zero
            expected = (1 / beta) * (positive.where(z, zero) + positive.where(-z, z).exp().log1p())
            assert actual.uop.raw == expected.uop.raw
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=2e-6)


@pytest.mark.parametrize('assignment', [False, True])
def test_failed_compilation_restores_roots_and_aliases(monkeypatch, assignment):
    with Runtime(device='cpu') as rt:
        x = rt.Tensor([1., 2., 3., 4.]).realize()
        y = rt.Tensor([5., 6., 7., 8.]).realize() if assignment else x * 7 + 3
        alias = y.reshape(2, 2)
        if assignment:
            y.assign(x * 7 + 3)
        roots = (y.uop.raw, alias.uop.raw)
        with monkeypatch.context() as patch:
            patch.setenv('CC', '/bin/false')
            patch.setenv('POLY_CACHE', '0')
            with pytest.raises(RuntimeError):
                y.realize()
        assert (y.uop.raw, alias.uop.raw) == roots
        np.testing.assert_array_equal(y.numpy(), [10., 17., 24., 31.])
        np.testing.assert_array_equal(alias.numpy().reshape(-1), [10., 17., 24., 31.])
        np.testing.assert_array_equal(y.to('interp').numpy(), [10., 17., 24., 31.])
        np.testing.assert_array_equal((x * 7 + 3).numpy(), [10., 17., 24., 31.])


@pytest.mark.parametrize('device', ['cpu', 'interp'])
@pytest.mark.parametrize('logical', ['never', 'always', 'until_realize'])
@pytest.mark.parametrize('kind', ['plain', 'causal', 'bool', 'bias', 'gqa', 'dropout'])
@pytest.mark.parametrize('dtype', ['float32', 'float16'])
def test_shared_sdpa_owner(device, logical, kind, dtype):
    with Runtime(device=device, logical=logical) as rt:
        q = rt.Tensor(np.arange(24, dtype=np.float32).reshape(1, 4, 2, 3) / 19, dtype=dtype)
        heads = 2 if kind == 'gqa' else 4
        k = rt.Tensor(np.arange(heads * 9, dtype=np.float32).reshape(1, heads, 3, 3) / 13, dtype=dtype)
        v = rt.Tensor(np.arange(heads * 6, dtype=np.float32).reshape(1, heads, 3, 2) / 17, dtype=dtype)
        mask = (rt.Tensor([[True, False, True], [True, True, False]]) if kind == 'bool' else
                rt.Tensor([[0., -1., 1.], [1., 0., -1.]]) if kind == 'bias' else None)
        p = 0.25 if kind == 'dropout' else 0
        rt.Tensor.manual_seed(11)
        with Context(TRAINING=1):
            actual = q.scaled_dot_product_attention(k, v, mask, p, kind == 'causal', kind == 'gqa')
        next_actual = rt.Tensor.rand(4)
        rt.Tensor.manual_seed(11)
        rk = k.repeat_interleave(2, -3) if kind == 'gqa' else k
        rv = v.repeat_interleave(2, -3) if kind == 'gqa' else v
        scores = q.matmul(rk.transpose(-2, -1), dtype=dtypes.float32) / math.sqrt(3)
        if kind == 'causal':
            mask = scores.cast(dtypes.bool).const_like(True).tril()
        if mask is not None:
            scores = scores + (mask.where(0, -float('inf')) if mask.dtype == dtypes.bool else mask)
        weights = scores.cast(q.dtype).softmax(-1)
        if p:
            weights = (rt.Tensor.rand_like(weights, dtype=dtypes.default_float, contiguous=False) >= p).contiguous().where(weights, 0) / (1-p)
        expected = weights @ rv
        if not p:
            assert actual.uop.raw == expected.uop.raw
        next_expected = rt.Tensor.rand(4)
        # Compute gradients before materialization can discard producers.
        grads = actual.sum().gradient(q, k, v)
        expected_grads = expected.sum().gradient(q, k, v)
        for a, b in zip(grads, expected_grads):
            np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(next_actual.numpy(), next_expected.numpy())


@pytest.mark.parametrize('kind', ['causal', 'gqa', 'dropout'])
@pytest.mark.parametrize('dtype', ['float32', 'float16'])
def test_shared_sdpa_cuda(kind, dtype):
    if not Device.cuda_available():
        pytest.skip('CUDA execution unavailable')
    test_shared_sdpa_owner('cuda', 'always', kind, dtype)


@pytest.mark.parametrize('device', ['cpu', 'interp'])
def test_sdpa_empty_feature_dimension(device):
    with Runtime(device=device) as rt:
        result = rt.Tensor.zeros(2, 0).scaled_dot_product_attention(
            rt.Tensor.zeros(3, 0), rt.Tensor.ones(3, 4))
        assert result.shape == (2, 4)
        assert np.isnan(result.numpy()).all()


def test_construction_const_uop_and_bound_variable():
    source = UOp.const(1.0).cast(dtypes.float32)
    out = Tensor.const(source, dtypes.int8)
    assert out.dtype == dtypes.int8
    assert out.item() == 1
    direct = Tensor(source, dtype=dtypes.int8)
    assert direct.uop.dtype == dtypes.int8
    assert direct.item() == 1
    bound = Variable('construction_bound', 1, 10).bind(5)
    tensor = Tensor(bound)
    assert tensor.uop.raw == bound.uop.raw
    assert not tensor.realize().uop.is_realized
    assert tensor.item() == 5
    assert Tensor.const(bound, dtypes.int32).item() == 5
    with Runtime(device='interp') as runtime:
        local = runtime.Tensor.const(7, dtypes.int32)
        assert local._ctx == runtime._ctx
        assert local.item() == 7
        with pytest.raises(ValueError, match='context mismatch'):
            runtime.Tensor.const(source)


@pytest.mark.parametrize('explicit_context', [False, True])
def test_construction_rejects_failed_uop_cast(monkeypatch, explicit_context):
    source = UOp.const(1.5, dtypes.float32)
    monkeypatch.setattr(UOp, 'cast', lambda self, dtype: None)
    with pytest.raises(ValueError, match='UOp cast failed'):
        Tensor(source, dtype=dtypes.int8, _ctx=source.ctx if explicit_context else None)


def test_construction_empty_disk_is_lazy_and_preserves_path(tmp_path):
    path = tmp_path / 'CaseSensitive.bin'
    path.write_bytes(np.array([1, 2, 3, 4], dtype=np.float32).tobytes())
    t = Tensor.empty(4, dtype=dtypes.float32, device=f'disk:{path}')
    assert t.device == f'DISK:{path}'
    assert not t.realize().uop.is_realized
    np.testing.assert_array_equal(t.to('CPU').numpy(), [1, 2, 3, 4])
    np.testing.assert_array_equal(np.frombuffer(path.read_bytes(), dtype=np.float32), [1, 2, 3, 4])


@pytest.mark.parametrize('device', ['cpu', 'interp', 'cuda'])
@pytest.mark.parametrize('clear', ['clear_schedule_cache', 'clear_caches'])
def test_schedule_cache_clear_preserves_live_model_and_jit(device, clear):
    if device == 'cuda' and not Device.cuda_available():
        pytest.skip('CUDA device unavailable')
    with Runtime(device=device) as runtime:
        T = runtime.Tensor
        x = T.empty(3)
        model = runtime.Model.from_tensors(inputs={'x': x}, outputs={'prediction': x + 2})
        data = np.array([1, 2, 3], dtype=np.float32)
        np.testing.assert_array_equal(model.forward(x=data)['prediction'], data + 2)
        x.copy_from(data)
        f = runtime.jit(lambda a: (a + 1).realize())
        for _ in range(3):
            np.testing.assert_array_equal(f(x).numpy(), data + 1)
        getattr(runtime, clear)()
        runtime.collect()
        for _ in range(3):
            np.testing.assert_array_equal(f(x).numpy(), data + 1)
            np.testing.assert_array_equal(model.forward(x=data)['prediction'], data + 2)
            getattr(runtime, clear)()
            runtime.collect()
        f.reset()
    with pytest.raises(RuntimeError, match='disposed'):
        getattr(runtime, clear)()


def test_clear_caches_releases_distinct_programs_and_keeps_source():
    with Runtime(device='interp') as rt:
        x = rt.Tensor(np.arange(64, dtype=np.float32)).realize()
        for start in range(16):
            expected = 8 * start + 28
            assert x[start:start + 8].sum().item() == expected
        rt.clear_schedule_cache()
        rt.collect()
        before = rt.stats()
        assert before['runtime_cache_entries'] > 1
        assert before['to_program_cache_entries'] > 1
        rt.clear_caches()
        rt.clear_caches()
        rt.collect()
        after = rt.stats()
        assert after['runtime_cache_entries'] == after['to_program_cache_entries'] == 0
        assert after['compiled_artifact_bytes'] == 0
        assert after['cse_entries'] < before['cse_entries']
        assert x[5:13].sum().item() == 68


def test_schedule_cache_clear_default_context():
    import polygrad as pg
    x = (pg.Tensor([1., 2.]) + 1).realize()
    pg.clear_schedule_cache()
    pg.clear_caches()
    pg.collect()
    np.testing.assert_array_equal(x.numpy(), [2, 3])


@pytest.mark.parametrize('logical', ['never', 'always', 'until_realize'])
def test_schedule_cache_reconstruction_binds_current_buffers(logical):
    import gc
    with Runtime(device='cpu', logical=logical) as runtime:
        for i in range(12):
            data = np.arange(32, dtype=np.float32) + (100 if i % 2 else -100)
            x = runtime.Tensor(data)
            out = (x.sin() + 2).sum()
            np.testing.assert_allclose(out.numpy(), np.sum(np.sin(data) + 2), rtol=1e-6)
            out.dispose()
            x.dispose()
            del out, x
            gc.collect()
            runtime.collect()
        runtime.clear_schedule_cache()


@pytest.mark.parametrize('device', ['cpu', 'interp', 'cuda'])
def test_readback_copy_has_no_retained_host_shadow(device):
    if device == 'cuda' and not Device.cuda_available():
        pytest.skip('CUDA device unavailable')
    with Runtime(device=device) as runtime:
        value = runtime.Tensor.arange(4).float().add(1).contiguous().realize()
        before = runtime.stats()['buffer_owned_source_bytes']
        for _ in range(3):
            output = value.numpy()
            np.testing.assert_array_equal(output, [1, 2, 3, 4])
            output[0] = 99
            assert runtime.stats()['buffer_owned_source_bytes'] == before
        output = value.numpy()
        value.dispose()
        runtime.collect()
    np.testing.assert_array_equal(output, [1, 2, 3, 4])


@pytest.mark.parametrize('beam,tune', [(0, 0), (1, 0), (0, 2)])
def test_cuda_tensor_core_matmul_lane_mapping(beam, tune, monkeypatch, capfd):
    if not Device.cuda_available():
        pytest.skip('CUDA device unavailable')
    # Nonuniform exact integers expose lane/fragment permutations that uniform
    # inputs conceal; FP16 products and FP32 accumulation are exact here.
    a = [[float((i * 3 + j) % 5 - 2) for j in range(32)] for i in range(32)]
    b = [[float((i + j * 2) % 7 - 3) for j in range(32)] for i in range(32)]
    expected = [[sum(a[i][k] * b[k][j] for k in range(32)) for j in range(32)] for i in range(32)]
    monkeypatch.setenv('TC', '1')
    monkeypatch.setenv('BEAM_DEBUG', '2')
    with Context(BEAM=beam, POLY_TUNE=tune, IGNORE_BEAM_CACHE=1):
        x = Tensor(a, dtype=dtypes.float16, device='CUDA').realize()
        y = Tensor(b, dtype=dtypes.float16, device='CUDA').realize()
        assert x.tolist() == a
        assert y.tolist() == b
        result = x.matmul(y, dtype=dtypes.float32).realize()
        assert str(result.device).upper() == 'CUDA'
        assert result.tolist() == expected
        if tune:
            diagnostics = capfd.readouterr().err
            assert 'TUNE_SEARCH:' in diagnostics and 'run opts=[Opt(TC,' in diagnostics, diagnostics


def test_cuda_tensor_core_padding_with_fully_invalid_fragment_lanes(monkeypatch):
    if not Device.cuda_available():
        pytest.skip("poly_cuda_available() returned false")
    monkeypatch.setenv("TC", "1")
    monkeypatch.setenv("TC_OPT", "2")
    # Pad all three axes. An entire lane in the final fragment can be Invalid.
    a, b = [np.indices(shape).sum(axis=0).astype(np.float16) % 7 - 3 for shape in ((17, 31), (31, 23))]
    with Runtime(device="CUDA", kernels=False) as rt, Context(BEAM=0, NOOPT=0, POLY_TUNE=0):
        x, y = rt.Tensor(a).realize(), rt.Tensor(b).realize()
        np.testing.assert_array_equal(x.matmul(y, dtype=dtypes.float32).numpy(), a.astype(np.float32) @ b)


def test_uop_device_metadata_and_tensor_repr():
    t = Tensor(UOp.const(2.0).cast(dtypes.float32))
    assert t.uop.device is None
    assert t.device is None
    assert '<UOp None' in repr(t)
    x = Tensor.empty(4, device='CPU')
    assert x.uop.device == 'CPU'
    assert x.device == 'CPU'
    assert (x + 1).uop.device == 'CPU'
    assert x.to('INTERP').uop.device == 'INTERP'


def test_device_metadata_admits_deviceless_index_and_assign_operands():
    target = Tensor.empty(4)
    value = Tensor(1.25, dtype=dtypes.float32, device='INTERP')
    assert value.device is None
    target.assign(value)
    np.testing.assert_equal(target.numpy(), [1.25] * 4)


@pytest.mark.parametrize('operation', ['add', 'gather', 'index', 'scatter'])
def test_device_metadata_composes_different_backend_preferences(operation):
    index = Tensor([1, 0], dtype=dtypes.int32)
    source = Tensor.arange(2, device='INTERP')
    assert source.device is None
    result = {'add': lambda: source + index, 'gather': lambda: source.gather(0, index),
              'index': lambda: source[index],
              'scatter': lambda: Tensor.zeros(2).scatter(0, index, source.float())}[operation]()
    assert result.device == index.device
    np.testing.assert_equal(result.numpy(), [1, 1] if operation == 'add' else [1, 0])


def test_uop_device_metadata_c_tuple_query():
    from polygrad import _default_ctx
    factory = _ffi._lib.poly_device_uop_from_names
    factory.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int]
    factory.restype = ctypes.c_void_p
    for names in [(), ('CPU', 'CPU:1')]:
        values = (ctypes.c_char_p * len(names))(*(name.encode() for name in names))
        node = UOp(_default_ctx, factory(_default_ctx, values, len(names)))
        assert node.device == names
        node._dispose()
        with pytest.raises(RuntimeError, match='disposed'):
            _ = node.device


def test_uop_accessors_preserve_live_wrapper_identity():
    source = UOp.const(2.0).cast(dtypes.float32)
    t = Tensor(source)
    root = t.uop
    assert root is source
    assert t.uop is root
    t.realize()
    assert t.uop is root
    assert t.uop_physical is root


def test_uop_accessors_refresh_disposed_and_replaced_roots():
    t = Tensor.empty(4, logical='always')
    root = t.uop
    root._dispose()
    replacement = t.uop
    assert replacement is not root and replacement.raw
    t.copy_from(np.ones(4, dtype=np.float32))
    t = (t + 1).contiguous()
    t.preserve_logical()
    before = t.uop
    logical = t.uop_logical
    t.realize()
    after = t.uop
    assert after is not before and after.raw != before.raw
    assert t.uop is after
    assert t.uop_logical is logical
    assert before.raw  # The caller still owns the old graph.


def test_uop_accessors_do_not_retain_wrappers():
    t = Tensor.empty(4)
    root = t.uop
    ref = weakref.ref(root)
    del root
    gc.collect()
    assert ref() is None
    assert t.uop.raw


def test_raw_seed_factory_configured_defaults():
    from polygrad import _default_ctx

    shape = (ctypes.c_int64 * 1)(3)
    with Context(DEFAULT_FLOAT='float64'):
        for name in ('poly_uop_rand', 'poly_uop_randn'):
            factory = getattr(_ffi._lib, name)
            factory.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_uint64]
            factory.restype = ctypes.c_void_p
            raw = factory(_default_ctx, shape, 1, 42)
            assert raw
            assert UOp(_default_ctx, raw).dtype == dtypes.float64


def test_raw_seed_randn_integer_output():
    from polygrad import _default_ctx

    shape = (ctypes.c_int64 * 1)(3)
    raw = _ffi._lib.poly_uop_randn_by_id(_default_ctx, shape, 1, 42, _ffi._lib.poly_dtype_id_by_name(b'int32'))
    assert raw
    assert UOp(_default_ctx, raw).dtype == dtypes.int32


@pytest.mark.parametrize('float_dtype,int_dtype', [('float16', 'int16'), ('float64', 'int64')])
def test_default_dtype_context_reaches_core_and_restores(float_dtype, int_dtype):
    from polygrad.dtype import strong_dtype, least_upper_float
    from polygrad.tensor import _sum_acc_dtype
    before = dtypes.default_float, dtypes.default_int
    f, i = getattr(dtypes, float_dtype), getattr(dtypes, int_dtype)
    with Context(DEFAULT_FLOAT=float_dtype, DEFAULT_INT=int_dtype):
        assert strong_dtype(dtypes.weakfloat) == f
        assert strong_dtype(dtypes.weakint) == i
        assert least_upper_float(dtypes.int32) == f
        assert _sum_acc_dtype(dtypes.float16) == dtypes.float32
        assert Tensor([1.25]).dtype == f
        assert Tensor([1]).dtype == i
        for x in [Tensor.ones(2), Tensor.empty(2), Tensor.rand(2), Tensor.randn(2),
                  Tensor.eye(2), Tensor.linspace(0, 1, 3)]:
            assert x.dtype == f
        assert Tensor.arange(3).dtype == i
        x = Tensor([1], dtype=dtypes.int32).exp()
        assert x.dtype == f
        np.testing.assert_allclose(x.numpy(), [math.e], rtol=0.002)
        np.testing.assert_equal(Tensor([1.25]).clone().numpy(), [1.25])
    assert (dtypes.default_float, dtypes.default_int) == before


@pytest.mark.parametrize('fn,error', [
    (lambda: Tensor.arange(129, dtype=dtypes.int8), OverflowError),
    (lambda: Tensor([1.5]).lshift(1), RuntimeError),
    (lambda: Tensor([1.5]).rshift(1), RuntimeError),
    (lambda: Tensor.eye(-1), ValueError),
    (lambda: Tensor([1]).one_hot(-1), ValueError),
    (lambda: Tensor.empty((2, 2), 2), ValueError),
    (lambda: Tensor.rand(2, generator='x'), TypeError),
    (lambda: Tensor([1], dtype=(dtypes.int32,)), AttributeError),
])
def test_dtype_admission_errors(fn, error):
    with pytest.raises(error): fn()


def test_dtype_admission_large_arange():
    x = Tensor.arange(2**31, 2**31 + 3)
    assert x.dtype == dtypes.int64
    np.testing.assert_equal(x.numpy(), [2**31, 2**31+1, 2**31+2])


@pytest.mark.parametrize('start,stop,step', [(129, 0, 1), (-129, 0, -1), (-128, 128, 1), (127, -129, -1)])
def test_dtype_admission_range_direction(start, stop, step):
    np.testing.assert_equal(Tensor.arange(start, stop, step, dtype=dtypes.int8).numpy(),
                            np.arange(start, stop, step).astype(np.int8))


def test_default_dtype_context_rolls_back_invalid_names():
    before = dtypes.default_float, dtypes.default_int
    with pytest.raises(AttributeError):
        with Context(DEFAULT_FLOAT='float64', DEFAULT_INT='not_a_dtype'): pass
    assert (dtypes.default_float, dtypes.default_int) == before


@pytest.mark.parametrize('float_name,int_name', [('half', 'short'), ('double', 'ulong'), ('float32', 'uint8')])
def test_default_dtype_context_aliases_restore(float_name, int_name):
    from polygrad.dtype import to_dtype
    before = dtypes.default_float, dtypes.default_int
    with Context(DEFAULT_FLOAT=float_name, DEFAULT_INT=int_name):
        assert dtypes.default_float == to_dtype(float_name)
        assert dtypes.default_int == to_dtype(int_name)
        with Context(DEFAULT_FLOAT='float32', DEFAULT_INT='int32'): pass
        assert dtypes.default_float == to_dtype(float_name)
        assert dtypes.default_int == to_dtype(int_name)
    assert (dtypes.default_float, dtypes.default_int) == before


@pytest.mark.parametrize('dtype', [dtypes.bool, dtypes.int8, dtypes.int64])
def test_dtype_admission_randn_converts_result(dtype):
    Tensor.manual_seed(42)
    expected = Tensor.randn(3).cast(dtype).numpy()
    Tensor.manual_seed(42)
    x = Tensor.randn(3, dtype=dtype)
    assert x.dtype == dtype
    np.testing.assert_equal(x.numpy(), expected)


@pytest.mark.parametrize('method,expected', [('sum', 2.0), ('softmax', 1.0), ('log_softmax', 0.0)])
@pytest.mark.parametrize('axis', [0, -1])
def test_execution_scalar_reduction_axes(method, expected, axis):
    x = Tensor(2.0)
    out = getattr(x, method)(axis)
    assert out.shape == ()
    assert out.item() == pytest.approx(expected)
    with pytest.raises(IndexError):
        getattr(x, method)(1)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'fp8e4m3', 'fp8e5m2',
                                  'fp8e4m3fnuz', 'fp8e5m2fnuz'])
def test_emulated_dtype_looped_max(dtype):
    # tinygrad #18278: NOOPT retains the accumulator instead of unrolling it.
    with Context(NOOPT=1):
        x = Tensor(list(range(8))).cast(dtype).reshape(2, 4).contiguous().realize()
        np.testing.assert_array_equal(x.max(axis=1).float().numpy(), [3, 7])


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'fp8e5m2'])
def test_emulated_dtype_looped_min(dtype):
    with Context(NOOPT=1):
        x = Tensor(list(range(8))).cast(dtype).reshape(2, 4).contiguous().realize()
        np.testing.assert_array_equal(x.min(axis=1).float().numpy(), [0, 4])


def test_masked_int64_gather_preserves_low_word_with_emulation():
    with Context(EMULATED_DTYPES='int64'):
        table = Tensor(np.arange(1024, dtype='float32'))
        codes = np.array([2**36+23, -(2**40)+31, 1024, -1], dtype='int64')
        indices = (Tensor(codes) & 1023).cast('int32')
        np.testing.assert_array_equal(table.gather(0, indices).numpy(), codes & 1023)


def test_emulated_bfloat16_symbolic_attention_prefix():
    with Runtime(device='CPU') as rt:
        q_data = np.arange(16, dtype=np.float32).reshape(1, 1, 2, 8) / 16
        kv_data = np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8) / 16
        q = rt.Tensor(q_data).bfloat16().realize()
        kv = rt.Tensor(kv_data).bfloat16().realize()
        for length in (2, 5, 8):
            n = rt.Variable('attention_prefix', 2, 8).bind(length)
            actual = q.scaled_dot_product_attention(kv[:, :, :n], kv[:, :, :n]).float().numpy()
            scores = q_data @ kv_data[:, :, :length].swapaxes(-1, -2) / np.sqrt(8)
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected = (weights / weights.sum(axis=-1, keepdims=True)) @ kv_data[:, :, :length]
            # Loop and unrolled reductions need not round at the same points.
            np.testing.assert_allclose(actual, expected, atol=.02, rtol=.01)


def test_execution_noopt_context_restores_after_error():
    from polygrad.helpers import NOOPT
    before = NOOPT.value
    with pytest.raises(RuntimeError, match='scope sentinel'):
        with Context(NOOPT=1):
            assert _ffi._lib.poly_get_noopt() == 1
            assert Tensor([1., 2., 3.]).prod().item() == 6
            with Context(NOOPT=0):
                assert _ffi._lib.poly_get_noopt() == 0
            assert _ffi._lib.poly_get_noopt() == 1
            raise RuntimeError('scope sentinel')
    assert NOOPT.value == before
    assert _ffi._lib.poly_get_noopt() == before


def test_execution_beam_context_reaches_core_and_restores():
    from polygrad.helpers import BEAM
    before = BEAM.value
    with pytest.raises(RuntimeError, match='beam scope sentinel'):
        with Context(BEAM=2):
            assert _ffi._lib.poly_get_beam() == 2
            assert (Tensor([1., 2., 3.]) * 2 + 1).tolist() == [3., 5., 7.]
            with Context(BEAM=0):
                assert _ffi._lib.poly_get_beam() == 0
            assert _ffi._lib.poly_get_beam() == 2
            raise RuntimeError('beam scope sentinel')
    assert BEAM.value == before
    assert _ffi._lib.poly_get_beam() == before


def test_execution_virtual_one_hot_realize_preserves_roots():
    x = Tensor([1, 2, 4]).one_hot(6)
    before = x.uop.raw
    assert x.realize() is x
    assert x.uop.raw == before
    np.testing.assert_equal(x.numpy(), [[0, 1, 0, 0, 0, 0],
                                      [0, 0, 1, 0, 0, 0],
                                      [0, 0, 0, 0, 1, 0]])


@pytest.mark.parametrize('formula,shapes', [
    ('->', [()]), (',i->i', [(), (3,)]), ('i,->i', [(3,), ()]),
    ('...ij,...jk->...ik', [(2, 3, 4), (2, 4, 5)]),
    ('...ij,...jk', [(2, 3, 4), (2, 4, 5)]),
    ('i...j,ji...->...', [(2, 3, 4, 5), (5, 2, 4)]),
    ('...ii->...i', [(2, 3, 3)]), ('...ii->...', [(2, 3, 3)]),
    ('IJ,JK->IK', [(2, 3), (3, 4)]),
    ('ab,bc->ca', [(2, 3), (3, 4)]),
    ('iijj->ji', [(2, 2, 3, 3)]), ('iii->', [(3, 3, 3)]),
])
def test_execution_einsum_shapes_and_gradients(formula, shapes):
    arrays = [(np.arange(math.prod(s), dtype=np.float32) + 1).reshape(s) for s in shapes]
    # Use stored leaves for gradient checks, including rank-zero operands.
    xs = [Tensor(a.reshape(-1)).reshape(a.shape) for a in arrays]
    out = Tensor.einsum(formula, *xs)
    out.sum().backward()
    np.testing.assert_allclose(out.numpy(), np.einsum(formula, *arrays), rtol=1e-5)
    for i, x in enumerate(xs):
        expected = np.zeros_like(arrays[i])
        for index in np.ndindex(expected.shape):
            basis = np.zeros_like(expected)
            basis[index] = 1
            operands = arrays[:i] + [basis] + arrays[i + 1:]
            expected[index] = np.einsum(formula, *operands).sum()
        np.testing.assert_allclose(x.grad.numpy(), expected, rtol=1e-5)


@pytest.mark.parametrize('shapes', [[(), (3, 3)], [(2, 4), (1, 3)], [(4,), (1, 2)]])
def test_execution_dot_shape_errors(shapes):
    with pytest.raises(RuntimeError):
        Tensor.ones(shapes[0]).dot(Tensor.ones(shapes[1]))


def test_execution_python_copy_has_independent_handle():
    # Isolate the incoming destructor double-release: a copied ctypes address
    # is not another C handle owner, even if the immutable UOp can be shared.
    code = '''
import copy, gc
from polygrad import Tensor
x = Tensor.ones(3, 3)
for copier in (copy.copy, copy.deepcopy):
    y = copier(x)
    assert y._tensor != x._tensor, 'copy aliased a mutable C Tensor handle'
    assert (y.uop.raw == x.uop.raw) == (copier is copy.copy)
    x.dispose()
    gc.collect()
    assert y.tolist() == [[1., 1., 1.]] * 3
    x = y
print('copy ownership passed')
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('mode', ['assign', 'view', 'indirect', 'pending-chain'])
def test_repeated_writes_bound_logical_lifetime(mode):
    with Runtime(device='cpu', logical='until_realize') as rt:
        x = rt.Tensor([1., 2., 3., 4.]).realize()
        baseline = None
        for step in range(32):
            target = x[:2] if mode == 'view' else x
            target.assign(target + 1)
            assert target.logical_state == 'available'
            if mode == 'pending-chain':
                target.assign(target + 1)
            # Rewriting this dependent's input must not retire its unevaluated sum.
            future = x + 7
            out = x + 1 if mode == 'indirect' else target
            out.realize()
            assert x.logical_state == 'retired'
            assert x.uop_logical.op_name == 'BUFFER'
            assert future.logical_state == 'available'
            assert future.uop_logical.op_name != 'BUFFER'
            future.dispose()
            if out is not target:
                out.dispose()
            if target is not x:
                target.dispose()
            gc.collect()
            rt.collect()
            stats = rt.stats()
            if step == 7:
                baseline = stats
            if step > 7:
                assert stats['arena_bytes'] == baseline['arena_bytes']
                assert stats['cse_entries'] == baseline['cse_entries']
        np.testing.assert_array_equal(x.numpy(),
            [33, 34, 3, 4] if mode == 'view' else
            [65, 66, 67, 68] if mode == 'pending-chain' else [33, 34, 35, 36])


@pytest.mark.parametrize('shape', [(1, 1), (1, 5), (3, 1), (4, 5), (7, 8)])
def test_batched_view_gradients_follow_storage_indices(shape):
    # Apply the same views to integer indices. Scatter-add is the adjoint
    # even when expansion repeats a source or a slice is empty.
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 8
    indices = np.arange(values.size).reshape(shape)
    with Runtime(device='INTERP') as rt:
        for i in range(4):
            x = rt.Tensor(values)
            if i == 0:
                z, ids = x[:, 1::2], indices[:, 1::2]
            elif i == 1:
                z, ids = x.transpose(0, 1).flip((0,))[:, ::2], indices.T[::-1, ::2]
            elif i == 2:
                z, ids = x.transpose(0, 1).reshape((-1,))[::3], indices.T.reshape(-1)[::3]
            else:
                z = x[:1, :].expand((3, shape[1])).reshape((-1,))[1::3]
                ids = np.broadcast_to(indices[:1], (3, shape[1])).reshape(-1)[1::3]
            expected = values.ravel()[ids]
            grad = np.zeros_like(values)
            np.add.at(grad.ravel(), ids, 2 * expected + .125)
            loss = (z * (z + .125)).sum()
            loss.backward()
            loss.realize(z, x.grad)
            rt.collect()
            np.testing.assert_array_equal(z.numpy(), expected)
            np.testing.assert_array_equal(x.grad.numpy(), grad)
            assert loss.item() == np.sum(expected * (expected + .125))


def test_repeated_training_bounds_parameter_and_gradient_graphs():
    from polygrad.nn.optim import Adam
    with Runtime(device='cpu', logical='until_realize') as rt, Context(TRAINING=1):
        p = rt.Tensor([1., 2.]).realize()
        opt = Adam([p], lr=.01)
        counts = []
        def nodes(root):
            seen, stack = set(), [root]
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                stack.extend(node.src)
            return len(seen)
        for step in range(40):
            opt.zero_grad()
            square = p.square()
            loss = square.sum()
            loss.backward()
            counts.append(nodes(p.grad.uop_logical))
            opt.step()
            loss.dispose()
            square.dispose()
            assert nodes(p.uop_logical) <= 6
            gc.collect()
            rt.collect()
            current = rt.stats()
            if step == 7:
                baseline = current
            if step > 7:
                assert current['arena_bytes'] == baseline['arena_bytes']
                assert current['runtime_cache_entries'] == baseline['runtime_cache_entries']
        assert len(set(counts[1:])) == 1
        assert np.all(p.numpy() < [1, 2])


class TestCreation:
    def test_invalid_logical_environment_fails_import(self):
        env = os.environ.copy()
        env['POLY_LOGICAL'] = 'sometimes'
        proc = subprocess.run(
            [sys.executable, '-c', 'import polygrad'],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        assert proc.returncode != 0
        assert 'invalid POLY_LOGICAL' in proc.stderr

    def test_logical_policy_scopes_and_tensor_override(self):
        baseline = Tensor([1.0])
        baseline_policy = baseline.logical_policy
        with Context(LOGICAL='never'):
            physical_only = Tensor([2.0])
            assert physical_only.logical_policy == 'never'
            assert physical_only.logical_state == 'never_constructed'
            assert physical_only.uop_logical is None
        assert Tensor([3.0]).logical_policy == baseline_policy

        with Runtime(device='interp', logical='until_realize') as runtime:
            current = runtime.Tensor([1.0, 2.0]) + 1
            assert current.logical_policy == 'until_realize'
            assert current.logical_state == 'available'
            current.realize()
            assert current.logical_state == 'retired'

            with runtime.logical('always'):
                retained = runtime.Tensor([4.0]) + 1
            retained.realize()
            assert retained.logical_policy == 'always'
            assert retained.logical_state == 'available'

            dropped = runtime.Tensor([5.0], logical=False)
            assert dropped.logical_policy == 'never'
            assert dropped.uop_logical is None
            assert dropped.set_logical_policy('always') is False
            descendant = dropped + 1
            assert descendant.logical_policy == 'never'
            assert descendant.logical_state == 'never_constructed'
            assert descendant.tolist() == [6.0]
            cloned = dropped.clone()
            assert cloned.logical_policy == 'never'
            assert cloned.logical_state == 'never_constructed'
            assert cloned.uop_logical is None
            assert cloned.tolist() == [5.0]
            grad_source = runtime.Tensor([2.0], logical=False)
            (grad_source * grad_source).sum().backward()
            assert grad_source.grad.logical_policy == 'never'
            assert grad_source.grad.logical_state == 'never_constructed'
            assert grad_source.grad.uop_logical is None
            assert grad_source.grad.tolist() == [4.0]

            marked = runtime.Tensor([6.0]) + 1
            assert marked.preserve_logical() is marked
            marked.realize()
            assert marked.logical_state == 'available'

    def test_runtime_dispose_invalidates_borrowed_instance_and_bound_wrappers(self):
        # Polygrad's C arena is an approved ownership divergence from Tinygrad's
        # live Python UOps; disposal must invalidate every borrowed wrapper.
        code = r'''
from polygrad import Runtime

rt = Runtime(device='cpu')
Tensor = rt.Tensor
Variable = rt.Variable
x = Tensor([1.0, 2.0]).realize()
uop = x.uop
inst = rt.Model.from_tensors(inputs={'x': x}, outputs={'output': x + 1})
rt.dispose()
assert inst._ptr is None
inst.free()
for call in (lambda: Tensor.empty(2), lambda: Variable('n', 1, 2), lambda: x.shape,
             lambda: uop.op):
    try:
        call()
    except RuntimeError as exc:
        assert 'disposed' in str(exc)
    else:
        raise AssertionError('stale runtime wrapper remained usable')
print('teardown_ok')
'''
        proc = subprocess.run(
            [sys.executable, '-c', code], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout.strip() == 'teardown_ok'
        assert proc.stderr == ''

    def test_default_context_exit_frees_live_borrowed_instance_first(self):
        code = r'''
from polygrad import Model, Tensor

x = Tensor([1.0, 2.0]).realize()
inst = Model.from_tensors(inputs={'x': x}, outputs={'output': x + 1})
assert inst._ptr
print('leaving_live_instance')
'''
        proc = subprocess.run(
            [sys.executable, '-c', code], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout.strip() == 'leaving_live_instance'

    def test_runtime_dispose_retires_every_wrapper_for_the_same_uop(self):
        runtime = Runtime(device='cpu')
        tensor = runtime.Tensor.empty(4)
        first = tensor.uop
        # Explicit low-level owners remain independent even when Tensor
        # accessors reuse a live wrapper for an unchanged root.
        second = UOp(runtime._ctx, first.raw)
        assert first is not second and first.raw == second.raw
        try:
            _dispose_uops_for_ctx(runtime._ctx)
            assert first.raw is None
            assert second.raw is None
        finally:
            # Keep the failing pre-fix regression from releasing through a
            # context that Runtime.dispose() is about to destroy.
            first._dispose()
            second._dispose()
            runtime.dispose()

    def test_runtime_tensor_gc_retires_core_handle_and_residency(self):
        runtime = Runtime(device='cpu')
        try:
            tensor = runtime.Tensor.empty(1024)
            tensor.copy_from(np.zeros(1024, dtype=np.float32))
            assert runtime.stats()['tensor_records'] == 1
            assert runtime.stats()['mem_used'] == 4096
            del tensor
            gc.collect()
            runtime.collect()
            assert runtime.stats()['tensor_records'] == 0
            assert runtime.stats()['mem_used'] == 0
        finally:
            runtime.dispose()

    def test_custom_kernel_gradient_metadata_does_not_own_residency(self):
        runtime = Runtime(device='cpu')
        Tensor = runtime.Tensor

        def copy_kernel(out, src):
            out, src = out.flatten(), src.flatten()
            i = UOp.range(out.ctx, out.numel(), 0)
            return out[i].store(src[i]).end(i).sink(
                arg=KernelInfo(name='gc_custom_copy')
            )

        try:
            before = runtime.stats()['mem_used']
            out = Tensor.empty(1 << 20)
            src = Tensor(np.zeros(1 << 20, dtype=np.float32))
            result = out.custom_kernel(src, fxn=copy_kernel, grad_fxn=lambda grad, call: (None, grad))[0]
            result.realize()
            assert runtime.stats()['mem_used'] >= before + (2 << 22)
            del result, out, src
            gc.collect()
            runtime.collect()
            assert runtime.stats()['mem_used'] == before
        finally:
            runtime.dispose()

    def test_from_list(self):
        t = Tensor([1.0, 2.0, 3.0])
        assert t.shape == (3,)
        np.testing.assert_allclose(t.numpy(), [1, 2, 3])

    def test_list_dtype_inference_matches_tinygrad(self):
        assert Tensor([1, 2, 3]).dtype is dtypes.int32
        assert Tensor([[1, 2], [3, 4]]).dtype is dtypes.int32
        assert Tensor([True, False]).dtype is dtypes.bool
        assert Tensor([1, 2.5]).dtype is dtypes.float32
        assert Tensor([]).dtype is dtypes.float32

    @pytest.mark.parametrize('payload,dtype,raw_dtype,expected', [
        (b'\x00\x7f\x80\xff', None, 'uint8', [0, 127, 128, 255]),
        (b'', None, 'uint8', []),
        (np.array([1, 65000], dtype=np.uint16).tobytes(), 'uint16', 'uint16', [1, 65000]),
        (np.array([1.25, -2.5], dtype=np.float32).tobytes(), 'float32', 'uint32', [0x3fa00000, 0xc0200000]),
        (np.array([0x3f80, 0xc020], dtype=np.uint16).tobytes(), 'bfloat16', 'uint16', [0x3f80, 0xc020]),
        (b'\x38\xc0', 'fp8e4m3', 'uint8', [0x38, 0xc0]),
    ])
    def test_bytes_are_raw_typed_storage_with_exact_upload_graph(self, payload, dtype, raw_dtype, expected):
        # Pinned Tensor.__init__ -> UOp._frompy(bytes): allocate writable raw
        # storage, then COPY. BF16/FP8 bytes must not stage through float32 CAST.
        tensor = Tensor(payload, dtype=dtype)
        root = tensor.uop_physical
        assert root.op_name == 'COPY' and len(root.src) == 1
        source = root.src[0]
        assert source.op_name == 'BUFFER' and len(source.src) == 1
        assert source.src[0].op_name == 'CONST' and len(source.src[0].src) == 0
        assert source.dtype is root.dtype is getattr(dtypes, dtype or 'uint8')
        assert tensor.shape == (len(expected),)
        readout = tensor if (dtype or 'uint8') == raw_dtype else tensor.bitcast(raw_dtype)
        np.testing.assert_array_equal(readout.numpy(), expected)

    def test_bytes_reject_partial_elements_and_weak_storage(self):
        with pytest.raises(ValueError):
            Tensor(b'\x01\x00\xff', dtype=dtypes.uint16)
        for dtype in dtypes.weaks:
            with pytest.raises(RuntimeError, match='cannot create storage for weak dtype'):
                Tensor(b'\x01', dtype=dtype)

    def test_bytes_storage_is_owned_and_can_be_updated(self):
        payload = b'\x01\x02\x03'
        tensor = Tensor(payload)
        tensor.assign(Tensor([4, 5, 6], dtype='uint8'))
        assert payload == b'\x01\x02\x03'
        del payload
        gc.collect()
        np.testing.assert_array_equal(tensor.numpy(), [4, 5, 6])

    @pytest.mark.parametrize('dtype', [None, 'float64', 'int32', 'uint8', 'bool'])
    def test_none_constructs_scalar_zero_with_exact_const_graph(self, dtype):
        # Pinned Tensor(None) is UOp.const(0.0), not empty storage. Comparing
        # scalar values with an empty NumPy array can pass without checking it.
        tensor = Tensor(None, dtype=dtype)
        expected = Tensor(0.0, dtype=dtype)
        assert tensor.shape == expected.shape == ()
        assert tensor.uop_physical == expected.uop_physical
        assert tensor.uop_physical.op_name == ('CONST' if dtype in (None, 'bool') else 'CAST')
        assert tensor.uop_physical.val == tensor.item() == 0

    @pytest.mark.parametrize('dtype', dtypes.ints)
    def test_list_storage_truncates_python_integers_before_numpy_admission(self, dtype):
        bits = dtype.bitsize
        values = [[-(1 << 100) - 3, -3.5, -1, 0],
                  [1 << (bits - 1), (1 << bits) - 1, 1 << bits, (1 << 100) + 5]]
        modulus = 1 << bits
        def truncate(value):
            value = int(value) % modulus
            return value - modulus if not dtypes.is_unsigned(dtype) and value >= modulus // 2 else value
        expected = [[truncate(value) for value in row] for row in values]
        tensor = Tensor(values, dtype=dtype)
        source = tensor.uop_physical
        assert source.op_name == 'COPY' and len(source.src) == 1
        assert source.dtype is dtype
        assert source.src[0].op_name == 'RESHAPE'
        assert source.src[0].src[0].op_name == 'BUFFER'
        assert source.src[0].src[0].dtype is dtype
        assert tensor.shape == (2, 4)
        np.testing.assert_array_equal(tensor.numpy(), np.asarray(expected, dtype=dtype.fmt))

    @pytest.mark.parametrize('dtype', dtypes.weaks)
    @pytest.mark.parametrize('data', [[1], (1,), np.array([1])])
    def test_non_scalar_storage_rejects_weak_dtype(self, data, dtype):
        with pytest.raises(RuntimeError, match='cannot create storage for weak dtype'):
            Tensor(data, dtype=dtype)

    @pytest.mark.parametrize('data', [[[1], []], [[], [[]]], [[[1, 1, 1], [1, 1]]]])
    def test_integer_list_storage_preserves_ragged_rejection(self, data):
        with pytest.raises(ValueError):
            Tensor(data, dtype='int32')

    def test_from_scalar(self):
        cases = [
            (Tensor(True), (), "bool", True),
            (Tensor(42), (), "weakint", 42),
            (Tensor(42.0), (), "weakfloat", 42.0),
            (Tensor(7, device="CUDA"), (), "weakint", 7),
            (Tensor(1.5, device="CUDA"), (), "weakfloat", 1.5),
        ]
        for tensor, shape, dtype, value in cases:
            assert tensor.shape == shape
            assert tensor.dtype is getattr(dtypes, dtype)
            assert tensor.uop.op_name == "CONST"
            assert tensor.uop_logical.raw == tensor.uop.raw
            if tensor.device == "CPU":
                np.testing.assert_allclose(tensor.numpy(), value)

    def test_internal_scalar_stores_typed_current_root(self):
        cases = [
            (Tensor.empty(2, dtype="bool"), True, "bool"),
            (Tensor.empty(2, dtype="int32"), 7, "weakint"),
            (Tensor.empty(2, dtype="float32"), 1, "weakint"),
        ]
        for source, value, dtype in cases:
            scalar = source.ufix(value)
            assert scalar.dtype is getattr(dtypes, dtype)
            assert scalar.uop_logical.op_name == "CONST"
            assert scalar.uop_physical.op_name == "CONST"
            assert scalar.uop_logical.raw == scalar.uop_physical.raw

    def test_from_2d(self):
        t = Tensor([[1, 2, 3], [4, 5, 6]])
        assert t.shape == (2, 3)
        np.testing.assert_allclose(t.numpy(), [[1, 2, 3], [4, 5, 6]])

    def test_triu_tril_batched_last_two_dims(self):
        arr = np.arange(1, 19, dtype=np.float32).reshape(2, 3, 3)
        np.testing.assert_allclose(
            Tensor(arr).triu().numpy(),
            np.triu(arr),
        )
        np.testing.assert_allclose(
            Tensor(arr).tril(1).numpy(),
            np.tril(arr, k=1),
        )

        z = Tensor.zeros(5, 0, 3)
        assert z.triu().shape == (5, 0, 3)
        assert z.tril().shape == (5, 0, 3)
        np.testing.assert_allclose(z.triu().numpy(), np.zeros((5, 0, 3), dtype=np.float32))

    def test_empty_creates_unrealized_buffer_placeholder(self):
        t = Tensor.empty((2, 3))
        assert t.shape == (2, 3)
        assert t.uop.has_buffer_identity()
        assert not t.uop.is_realized
        assert t.uop_physical is not None
        assert t.uop_logical.buffer.src[0].op_name == 'UNIQUE'
        assert t.uop_logical.buffer.src[1:] == ()
        assert t.uop_physical.buffer.src[0].op_name == 'CONST'

    def test_movement_is_realized_through_recursive_base(self):
        source = Tensor([1.0, 2.0, 3.0, 4.0]).realize()
        reshaped = source.reshape(2, 2)
        view = reshaped.flatten().shrink(((1, 3),))

        assert view.uop.op_name == 'SHRINK'
        assert view.uop.base == source.uop.base
        assert reshaped.uop.realized is None
        assert reshaped.uop.is_realized
        assert view.uop.realized is None
        assert view.uop.is_realized

    def test_flatten_resolves_negative_dimensions_like_tinygrad(self):
        flattened = Tensor.arange(32).reshape(1, 2, 16).flatten(-2)
        assert flattened.shape == (1, 32)
        assert flattened.uop.op_name == "RESHAPE"
        np.testing.assert_array_equal(flattened.numpy(), np.arange(32).reshape(1, 32))
        with pytest.raises(IndexError, match=r"dim=-4 out of range \[-3, 2\]"):
            Tensor.empty(1, 2, 16).flatten(-4)
        with pytest.raises(IndexError, match=r"dim=3 out of range \[-3, 2\]"):
            Tensor.empty(1, 2, 16).flatten(0, 3)

    def test_clone_is_lazy_separate_and_preserves_state(self):
        source = Tensor.empty((4,), dtype='float32').is_param_(False)
        source.copy_from(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        source.sum().backward()

        cloned = source.clone()
        assert cloned.uop_logical.op_name == 'AFTER'
        assert [u.op_name for u in cloned.uop_logical.src] == ['BUFFER', 'STORE']
        assert cloned.uop_logical.src[0].buffer.raw != source.uop.buffer.raw
        assert cloned.is_param is False
        assert cloned.grad is not None
        assert cloned.grad.uop_logical.op_name == 'AFTER'
        assert cloned.grad.uop_physical.src[0].buffer.raw != source.grad.uop_physical.src[0].buffer.raw
        np.testing.assert_allclose(cloned.numpy(), [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(cloned.grad.numpy(), np.ones(4, dtype=np.float32))

    def test_detach_is_a_lazy_graph_boundary(self):
        source = Tensor([[1.0, 2.0], [3.0, 4.0]])
        detached = source.detach()

        assert detached.shape == source.shape
        assert detached.dtype == source.dtype
        assert detached.device == source.device
        assert detached.uop_logical.op_name == 'DETACH'
        assert detached.uop_logical.src[0].raw == source.uop_logical.raw
        if detached.uop_physical is not None:
            assert detached.uop_physical.op_name == 'DETACH'
            assert detached.uop_physical.src[0].raw == source.uop.raw

        detached.sum().backward()
        np.testing.assert_allclose(source.grad.numpy(), np.zeros((2, 2), dtype=np.float32))

    def test_contiguous_stages_once(self):
        for x in (Tensor.empty(2), Tensor.arange(3), Tensor([1., 2.]).realize()):
            assert x.contiguous() is x
        x = Tensor([2., 3., 5., 7.]).realize()
        y = x[2:].contiguous()
        assert y.uop.op_name == 'STAGE'
        from polygrad.uop.ops import StageOpts
        assert y.uop.arg == StageOpts(x.device)
        assert y.contiguous() is y
        assert y.tolist() == [5., 7.]

    def test_contiguous_backward_has_exact_gradient_barrier(self):
        source = Tensor([1.0, -2.0, 3.0])
        result = (source * 2.0).contiguous_backward()

        assert result.uop_logical.op_name == 'CONTIGUOUS_BACKWARD'
        assert result.uop.op_name == 'CONTIGUOUS_BACKWARD'
        assert result.uop_logical.src[0].op_name == 'MUL'
        result.square().sum().backward()
        stack, seen, ops = [source.grad.uop], set(), set()
        while stack:
            uop = stack.pop()
            if uop.raw in seen:
                continue
            seen.add(uop.raw)
            ops.add(uop.op_name)
            stack.extend(uop.src)
        assert 'STAGE' in ops
        np.testing.assert_allclose(source.grad.numpy(), [8.0, -16.0, 24.0])

    def test_clone_preserves_scalar_shape_and_accepts_device(self):
        source = Tensor.full((), 3.0)
        cloned = source.clone(device='INTERP')
        assert cloned.shape == ()
        assert cloned.device == 'INTERP'
        assert cloned.uop_logical.op_name == 'AFTER'
        assert cloned.item() == pytest.approx(3.0)

    def test_backward_clones_deviceless_grad_and_accumulates_in_place(self):
        x = Tensor.empty((4,), dtype='float32')
        loss = x.sum()
        loss.backward()
        first_grad = x.grad
        # Storage belongs to the executable graph, not portable provenance.
        first_root = first_grad.uop_physical
        first_buffer = first_root.src[0].buffer.raw
        assert first_root.op_name == 'AFTER'
        assert int(_ffi._lib.poly_uop_device(first_grad.uop_logical.raw)) == int(
            _ffi._lib.poly_device_by_name(b'auto')
        )
        assert first_grad.uop_physical is not None
        assert int(_ffi._lib.poly_uop_device(first_grad.uop_physical.raw)) == int(
            _ffi._lib.poly_device_by_name(first_grad.device.lower().encode('utf-8'))
        )

        loss.backward()
        assert x.grad is first_grad
        second_root = x.grad.uop_physical
        assert second_root.src[0].raw == first_root.raw
        assert second_root.src[0].src[0].buffer.raw == first_buffer
        np.testing.assert_allclose(x.grad.numpy(), np.full(4, 2.0, dtype=np.float32))

    def test_backward_through_clone_reaches_source(self):
        source = Tensor.empty((4,), dtype='float32')
        source.copy_from(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        cloned = source.clone()
        cloned.sum().backward()
        np.testing.assert_allclose(source.grad.numpy(), np.ones(4, dtype=np.float32))
        np.testing.assert_allclose(cloned.grad.numpy(), np.ones(4, dtype=np.float32))

    def test_backward_retains_distinct_wrappers_sharing_one_uop(self):
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        # Pinned Tensor.__init__ wraps an existing current Tensor.uop directly
        # (tensor.py:92-121); retained logical provenance is not executable.
        y = Tensor(x.uop)
        assert x is not y
        assert x.uop.raw == y.uop.raw

        x.sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), np.ones(4, dtype=np.float32))
        np.testing.assert_allclose(y.grad.numpy(), np.ones(4, dtype=np.float32))

    def test_default_context_stats_track_core_work(self):
        before = pg_stats()
        x = Tensor.empty((3,), dtype='float32')
        x.copy_from(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        y = (x + 1).realize()
        np.testing.assert_allclose(y.numpy(), [2.0, 3.0, 4.0])
        after = pg_stats()
        assert after['buffer_write_bytes'] >= before['buffer_write_bytes'] + 12
        assert after['buffer_read_bytes'] >= before['buffer_read_bytes'] + 12
        assert after['launch_count'] >= before['launch_count'] + 1
        assert after['runtime_cache_misses'] >= before['runtime_cache_misses']

    def test_can_run_probes_core_op_shape_support(self):
        assert can_run('add', dtype='float32', shape=(4,))
        assert can_run('add', dtype=dtypes.float16, shape=(4,))
        with pytest.raises(RuntimeError, match='cannot prove'):
            can_run('qr', dtype='float32', shape=(17, 17))
        assert can_run('matmul', dtype='float32', shapes=((2, 3), (3, 4)))
        assert can_run('gather', dtype='float32', shape=(2, 3))
        assert can_run('sort', dtype='float32', shape=(2, 3))
        assert can_run('argsort', dtype='float32', shape=(2, 3))
        assert can_run('topk', dtype='float32', shape=(2, 3))
        with pytest.raises(ValueError, match='shape is required'):
            can_run('add', dtype='float32')
        with pytest.raises(ValueError, match='shape queries require an op'):
            can_run(shape=(4,), dtype='float32')

    def test_custom_kernel_uop_call(self):
        def add_kernel(c, a, b):
            c, a, b = c.flatten(), a.flatten(), b.flatten()
            i = UOp.range(c.ctx, c.numel(), 0)
            return c[i].store(a[i] + b[i]).end(i).sink(
                arg=KernelInfo(name='custom_add_4')
            )

        a = Tensor([1.0, 2.0, 3.0, 4.0])
        b = Tensor([10.0, 20.0, 30.0, 40.0])
        c = Tensor.empty((4,), dtype='float32')
        out = c.custom_kernel(a, b, fxn=add_kernel)[0]
        np.testing.assert_allclose(out.numpy(), [11.0, 22.0, 33.0, 44.0])

    def test_custom_kernel_explicit_store_cast_supports_mixed_dtypes(self):
        def kernel(out, value):
            i = UOp.range(out.ctx, 4, 0)
            return out[i].store(value[i].cast(dtypes.float32)).end(i).sink(
                arg=KernelInfo(name='mixed_store_cast')
            )

        result = Tensor.empty(4).custom_kernel(
            Tensor([11, 22, 33, 44]), fxn=kernel
        )[0]
        np.testing.assert_array_equal(result.numpy(), [11, 22, 33, 44])

    @pytest.mark.parametrize('device,axis', [
        ('CPU', AxisType.WEAK), ('X86', AxisType.WEAK), ('X86', AxisType.LOOP),
    ])
    def test_custom_kernel_rejects_store_dtype_mismatch(self, device, axis):
        def kernel(out, value):
            i = UOp.range(out.ctx, 4, 0, axis)
            return out[i].store(value[i]).end(i).sink(arg=KernelInfo(name='invalid_store'))

        with Runtime(device=device) as runtime:
            result = runtime.Tensor.empty(4).custom_kernel(
                runtime.Tensor([11, 22, 33, 44]), fxn=kernel
            )[0]
            with pytest.raises(RuntimeError, match='X86 STORE dtype mismatch' if device == 'X86' else None):
                result.numpy()

    def test_custom_kernel_interp_converts_store_to_float_storage(self):
        import polygrad

        def kernel(out, value):
            i = UOp.range(out.ctx, 4, 0)
            return out[i].store(value[i]).end(i).sink(arg=KernelInfo(name='numeric_store'))

        with polygrad.create(device='interp') as runtime:
            result = runtime.Tensor.empty(4).custom_kernel(
                runtime.Tensor([11, 22, 33, 44]), fxn=kernel
            )[0]
            np.testing.assert_array_equal(result.numpy(), [11, 22, 33, 44])

    def test_custom_kernel_range_numeric_scalar_preserves_weakint(self):
        ctx = Tensor.empty((1,))._ctx
        index = UOp.range(ctx, 64, 0)
        offset = index * 64

        assert index.dtype is dtypes.weakint
        assert index.src[0].dtype is dtypes.weakint
        assert offset.dtype is dtypes.weakint
        assert tuple(src.dtype for src in offset.src) == (dtypes.weakint, dtypes.weakint)

    def test_custom_kernel_multi_output_backward_like_tinygrad(self):
        callback = {}

        def addmul_kernel(c, d, a, b):
            c, d, a, b = c.flatten(), d.flatten(), a.flatten(), b.flatten()
            i = UOp.range(c.ctx, c.numel(), 0)
            store_c = c[i].store(a[i] + b[i])
            store_d = d[i].store(a[i] * b[i])
            return store_c.group(store_d).end(i).sink(arg=KernelInfo(name='addmul'))

        def backward_addmul(grad_c, grad_d, call):
            callback['call'] = call
            _c, _d, a, b = call.src[1:]
            grad_a = (Tensor(grad_c) + Tensor(grad_d) * Tensor(b)).uop
            grad_b = (Tensor(grad_c) + Tensor(grad_d) * Tensor(a)).uop
            return (None, None, grad_a, grad_b)

        rng = np.random.default_rng(7)
        a_np = rng.standard_normal((4, 4), dtype=np.float32)
        b_np = rng.standard_normal((4, 4), dtype=np.float32)

        a_ref = Tensor(a_np)
        b_ref = Tensor(b_np)
        ((a_ref + b_ref).sum() + (a_ref * b_ref).sum()).backward()

        a = Tensor(a_np)
        b = Tensor(b_np)
        a.realize(b)
        a_physical, b_physical = a.uop_physical, b.uop_physical
        c, d, _, _ = Tensor.empty((4, 4)).custom_kernel(
            Tensor.empty((4, 4)), a, b, fxn=addmul_kernel, grad_fxn=backward_addmul
        )
        (c.sum() + d.sum()).backward()
        assert callback['call'].src[3] == a_physical
        assert callback['call'].src[4] == b_physical
        np.testing.assert_allclose(a.grad.numpy(), a_ref.grad.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(b.grad.numpy(), b_ref.grad.numpy(), rtol=1e-5, atol=1e-6)

    def test_custom_kernel_keeps_gradient_callback_while_call_graph_is_live(self):
        runtime = Runtime(device='cpu')
        Tensor = runtime.Tensor

        def build():
            def identity_kernel(out, src):
                out, src = out.flatten(), src.flatten()
                i = UOp.range(out.ctx, out.numel(), 0)
                return out[i].store(src[i]).end(i).sink(
                    arg=KernelInfo(name='callback_lifetime')
                )

            def backward_identity(grad, call):
                return (None, grad)

            src = Tensor([1.0, 2.0, 3.0, 4.0])
            out = Tensor.empty((4,), dtype='float32')
            result = out.custom_kernel(
                src, fxn=identity_kernel, grad_fxn=backward_identity
            )[0]
            return src, out, result, weakref.ref(backward_identity)

        try:
            src, out, result, callback_ref = build()
            gc.collect()
            assert callback_ref() is not None
            result.sum().backward()
            np.testing.assert_allclose(src.grad.numpy(), np.ones(4, dtype=np.float32))
        finally:
            runtime.dispose()
        del src, out, result
        gc.collect()
        assert callback_ref() is None

    def test_custom_kernel_physical_after_preserves_data_gradient(self):
        def identity_kernel(x):
            x = x.flatten()
            i = UOp.range(x.ctx, x.numel(), 0)
            return x[i].store(x[i]).end(i).sink(arg=KernelInfo(name='identity'))

        def backward_identity(grad, call):
            assert call.op_name == 'CALL'
            return (None,)

        x = Tensor.empty((4,), dtype='float32')
        x.copy_from(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        y = x.custom_kernel(fxn=identity_kernel, grad_fxn=backward_identity)[0]
        assert y.uop_logical.op_name == 'AFTER'
        assert y.uop_physical.op_name == 'AFTER'
        y.sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), np.ones(4, dtype=np.float32))
        np.testing.assert_allclose(y.grad.numpy(), np.ones(4, dtype=np.float32))

    def test_custom_kernel_separates_output_and_input_gradient_edges(self):
        def identity_kernel(out, x):
            out, x = out.flatten(), x.flatten()
            i = UOp.range(out.ctx, out.numel(), 0)
            return out[i].store(x[i]).end(i).sink(arg=KernelInfo(name='identity_grad_edges'))

        def backward_identity(grad, call):
            assert call.op_name == 'CALL'
            return (None, grad)

        out = Tensor.empty((4,), dtype='float32')
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        y = out.custom_kernel(x, fxn=identity_kernel, grad_fxn=backward_identity)[0]
        y.sum().backward()

        np.testing.assert_allclose(out.grad.numpy(), np.ones(4, dtype=np.float32))
        np.testing.assert_allclose(x.grad.numpy(), np.ones(4, dtype=np.float32))
        np.testing.assert_allclose(y.grad.numpy(), np.ones(4, dtype=np.float32))

    def test_custom_kernel_duplicate_output_alias_passes_one_accumulated_upstream(self):
        def identity_kernel(out0, out1, x):
            out0, out1, x = out0.flatten(), out1.flatten(), x.flatten()
            i = UOp.range(out0.ctx, out0.numel(), 0)
            return out0[i].store(x[i]).end(i).sink(arg=KernelInfo(name='duplicate_output_grad'))

        callback_counts = []

        def backward_identity(*args, **kwargs):
            call = kwargs.get('call')
            grads = args
            if call is None:
                *grads, call = args
            callback_counts.append(len(grads))
            return (None, None, grads[0])

        out = Tensor.empty((4,), dtype='float32')
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        y0, y1, _ = out.custom_kernel(
            out, x, fxn=identity_kernel, grad_fxn=backward_identity
        )
        assert y0.uop.raw == y1.uop.raw
        (y0.sum() + y1.sum()).backward()

        assert callback_counts == [1]
        np.testing.assert_allclose(x.grad.numpy(), np.full(4, 2.0, dtype=np.float32))

    def test_custom_kernel_without_grad_fxn_rejects_needed_input_gradient(self):
        def identity_kernel(out, x):
            out, x = out.flatten(), x.flatten()
            i = UOp.range(out.ctx, out.numel(), 0)
            return out[i].store(x[i]).end(i).sink(arg=KernelInfo(name='missing_grad_fxn'))

        out = Tensor.empty((4,), dtype='float32')
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        y = out.custom_kernel(x, fxn=identity_kernel)[0]
        with pytest.raises(
            AssertionError, match='expected TUPLE body for gradient, got Ops.SINK'
        ):
            y.sum().backward()
        assert x.grad is None
        assert y.grad is None

    def test_custom_kernel_callback_is_inactive_behind_stop_gradient_ops(self):
        def identity_kernel(out, x):
            out, x = out.flatten(), x.flatten()
            i = UOp.range(out.ctx, out.numel(), 0)
            return out[i].store(x[i]).end(i).sink(arg=KernelInfo(name='stopped_custom_grad'))

        out = Tensor.empty((4,), dtype='float32')
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        y = out.custom_kernel(x, fxn=identity_kernel)[0]
        y.detach().sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), np.zeros(4, dtype=np.float32))
        np.testing.assert_allclose(y.grad.numpy(), np.zeros(4, dtype=np.float32))

        calls = []

        def backward_identity(grad, call):
            calls.append(grad.op_name)
            return (None, (Tensor(grad) + 7).uop)

        out = Tensor.empty((4,), dtype='float32')
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        y = out.custom_kernel(x, fxn=identity_kernel, grad_fxn=backward_identity)[0]
        (y < 0).float().sum().backward()
        assert calls == []
        np.testing.assert_allclose(x.grad.numpy(), np.zeros(4, dtype=np.float32))
        np.testing.assert_allclose(y.grad.numpy(), np.zeros(4, dtype=np.float32))

    def test_custom_kernel_reuses_buffers_after_input_update(self):
        def add_kernel(c, a, b):
            c, a, b = c.flatten(), a.flatten(), b.flatten()
            i = UOp.range(c.ctx, c.numel(), 0)
            return c[i].store(a[i] + b[i]).end(i).sink(
                arg=KernelInfo(name='custom_add_reuse_4')
            )

        a = Tensor.empty((4,), dtype='float32')
        b = Tensor([10.0, 20.0, 30.0, 40.0])
        c = Tensor.empty((4,), dtype='float32')
        for vals, expected in (
            ([1.0, 2.0, 3.0, 4.0], [11.0, 22.0, 33.0, 44.0]),
            ([5.0, 6.0, 7.0, 8.0], [15.0, 26.0, 37.0, 48.0]),
        ):
            a.copy_from(np.array(vals, dtype=np.float32))
            out = c.custom_kernel(a, b, fxn=add_kernel)[0]
            assert out.uop_logical.op_name == 'AFTER'
            out.realize()
            assert out.uop_physical.has_buffer_identity()
            np.testing.assert_allclose(out.numpy(), expected)

    def test_empty_rejects_name_like_tinygrad(self):
        with pytest.raises(TypeError, match='Tensor.empty does not accept name'):
            Tensor.empty((2, 3), name='z')

    def test_indexing_owner_bound_prefix_reduction_and_flip(self):
        n = Variable('indexing_extent', 2, 8)
        for size in (2, 4, 7):
            prefix = Tensor([1., 2., 3., 4., 5., 6., 7., 8.]).shrink(((0, n.bind(size)),))
            assert prefix.sum().item() == size * (size + 1) / 2
            assert prefix.flip(0).shrink(((0, 1),)).sum().item() == size

    def test_empty_symbolic_shape_survives_realize_and_add(self):
        n = Variable('N', 1, 8)
        x = Tensor.empty(n.bind(4))
        assert not isinstance(x.shape[0], int)

        x.realize()
        assert not isinstance(x.shape[0], int)

        y = x + 1
        assert not isinstance(y.shape[0], int)
        y.realize()
        assert not isinstance(y.shape[0], int)

        with pytest.raises(AssertionError, match='no data if shape is symbolic'):
            y.numpy()

    def test_empty_accepts_symbolic_dimensions_and_expressions_in_any_axis(self):
        n = Variable('N_any_axis', 1, 8)
        m = Variable('M_expression', 1, 6)
        x = Tensor.empty(2, n.bind(3), m.bind(2) * 2)

        assert x.shape[0] == 2
        assert not isinstance(x.shape[1], int)
        assert not isinstance(x.shape[2], int)
        assert x.uop_logical.base.op_name == 'BUFFER'
        assert x.uop_logical.base.src[0].op_name == 'UNIQUE'

        physical = UOp(x._ctx, _ffi._lib.poly_tensor_uop_physical(x._tensor))
        assert physical.base.op_name == 'ALLOC'
        assert physical.base.arg.bind_on_realize
        assert physical.base.src[0].op_name == 'CONST'
        alloc = ctypes.c_int64()
        assert _ffi._lib.poly_uop_const_i64(physical.base.src[0].raw, ctypes.byref(alloc)) == 0
        assert alloc.value == 2 * 8 * (6 * 2)

    def test_bound_variable_slice_matches_tinygrad_hlb_batcher(self):
        x = Tensor.arange(20).reshape(10, 2)
        vi = Variable('i', 0, 8)

        for start in (0, 4, 8):
            vib = vi.bind(start)
            y = x[vib:vib + 2]
            assert y.shape == (2, 2)
            np.testing.assert_allclose(
                y.numpy(),
                np.arange(20).reshape(10, 2)[start:start + 2],
            )

        vib = vi.bind(4)
        y = x[vib:vib + 2].realize()
        assert y.shape == (2, 2)
        np.testing.assert_allclose((y + 1).numpy(), [[9, 10], [11, 12]])

    def test_symbolic_prefix_slice_keeps_shape_and_rejects_static_broadcast(self):
        x = Tensor.empty(10, 2)
        n = Variable('n', 1, 4).bind(3)

        y = x[:n]
        assert not isinstance(y.shape[0], int)
        assert y.shape[0] != 3
        assert x[:n, :].shape == y.shape
        with pytest.raises(IndexError, match='shape mismatch'):
            y * Tensor.empty(3, 2)

        i = Variable('i', 0, 6).bind(4)
        assert x[i:i + 2].shape == (2, 2)

    def test_symbolic_expand_broadcast_into_slice_matches_tinygrad(self):
        x = Tensor.empty(10, 2)
        n = Variable('n', 1, 4).bind(3)
        y = x[:n]

        prod = y * Tensor.empty(1, 2)
        assert prod.uop.op_name == 'MUL'
        assert prod.shape == y.shape
        assert not isinstance(prod.shape[0], int)

        summed = y + Tensor.empty(2)
        assert summed.uop.op_name == 'ADD'
        assert summed.shape == y.shape
        assert not isinstance(summed.shape[0], int)

        expanded = Tensor.empty(1, 2).expand(y.shape)
        assert expanded.uop.op_name == 'EXPAND'
        assert expanded.shape == y.shape
        assert not isinstance(expanded.shape[0], int)

    def test_symbolic_numel_repeat_and_reshape_match_llama_repeat_kv(self):
        n = Variable('n', 1, 7).bind(3)
        cache = Tensor.arange(32, dtype='float32').reshape(1, 8, 1, 4).contiguous().realize()
        view = cache[:, :n, :, :]

        numel = view.numel()
        assert isinstance(numel, UOp)
        assert numel.op_name == 'MUL'
        with pytest.raises(AssertionError, match='no data if shape is symbolic'):
            view.numpy()

        repeated = view.repeat((1, 1, 1, 2))
        assert repeated.shape[0] == 1
        assert repeated.shape[1] == view.shape[1]
        assert repeated.shape[2:] == (1, 8)
        assert repeated.uop.op_name == 'RESHAPE'
        permuted = repeated.uop.src[0]
        assert permuted.op_name == 'PERMUTE'
        expanded = permuted.src[0]
        assert expanded.op_name == 'EXPAND'
        assert repeated.uop.src[1].op_name == 'STACK'
        assert len(repeated.uop.src[1].src) == 4

        reshaped = repeated.reshape(1, n, 2, 4)
        assert reshaped.shape[1] == view.shape[1]
        assert reshaped.shape[2:] == (2, 4)
        assert reshaped.uop.op_name == 'RESHAPE'
        assert reshaped.uop.src[1].op_name == 'STACK'
        assert len(reshaped.uop.src[1].src) == 4
        with pytest.raises(ValueError, match='size mismatch'):
            view.reshape(1, n, 3, 4)

        query = Tensor.arange(8, dtype='float32').reshape(1, 2, 1, 4)
        weight = reshaped.transpose(1, 2).transpose(-2, -1)
        scores = query.dot(weight, dtype='float32')
        assert scores.shape[:3] == (1, 2, 1)
        assert scores.shape[3] == view.shape[1]
        assert scores.uop.op_name == 'REDUCE'
        assert scores.uop.src[0].op_name == 'PERMUTE'

        maximum = scores.max(axis=-1, keepdim=True)
        exponential = (scores - maximum.detach()).exp()
        summed = exponential.sum(axis=-1, keepdim=True)
        expected_softmax = exponential * summed.reciprocal()
        softmax = scores.softmax(-1)
        assert softmax.uop.op_name == expected_softmax.uop.op_name == 'MUL'
        assert softmax.shape[3] == view.shape[1]
        assert _ffi._lib.poly_uop_shape_dim(
            softmax._ctx, Tensor._core_uop_raw(softmax._tensor), 3
        ) == view.shape[1].raw

        expected_log_softmax = (scores - maximum.detach()) - summed.log()
        log_softmax = scores.log_softmax(-1)
        assert log_softmax.uop.op_name == expected_log_softmax.uop.op_name == 'ADD'
        assert _ffi._lib.poly_uop_shape_dim(
            log_softmax._ctx, Tensor._core_uop_raw(log_softmax._tensor), 3
        ) == view.shape[1].raw

        max_other_axis = scores.max(axis=1)
        assert max_other_axis.shape == (1, 1, view.shape[1])
        assert _ffi._lib.poly_uop_shape_dim(
            max_other_axis._ctx, Tensor._core_uop_raw(max_other_axis._tensor), 2
        ) == view.shape[1].raw
        values = reshaped.transpose(1, 2)
        attended = softmax.dot(values, dtype='float32')
        assert attended.shape == (1, 2, 1, 4)

        static = Tensor.arange(12, dtype='float32').reshape(1, 3, 1, 4)
        actual = static.repeat((1, 1, 1, 2)).reshape(1, 3, 2, 4).numpy()
        expected = np.arange(12, dtype=np.float32).reshape(1, 3, 1, 4)
        expected = np.tile(expected, (1, 1, 1, 2)).reshape(1, 3, 2, 4)
        np.testing.assert_array_equal(actual, expected)

    def test_symbolic_empty_broadcast_alu_has_valid_c_shape_and_realizes(self):
        n = Variable('n', 1, 4).bind(3)
        empty = Tensor.empty(n, 10)
        assert empty.uop.op_name == 'SHRINK'
        assert empty.uop.src[0].op_name == 'RESHAPE'
        physical = UOp(
            empty._ctx, _ffi._lib.poly_tensor_uop_physical(empty._tensor)
        )
        assert physical.op_name == 'SHRINK'
        assert physical.src[0].op_name == 'RESHAPE'
        cases = (
            (empty * Tensor.empty(1, 10), 'MUL'),
            (Tensor.empty(n, 10) + Tensor.empty(10), 'ADD'),
        )
        for z, op_name in cases:
            assert z.uop.op_name == op_name
            assert z.shape[1] == 10
            assert not isinstance(z.shape[0], int)
            assert _ffi._lib.poly_uop_ndim(z._ctx, z.uop.raw) == 2
            z.realize()

    def test_symbolic_slicing_static_input_preserves_uop_dims(self):
        x = Tensor.empty(10, 8)
        n = Variable('n', 1, 4).bind(3)
        m = Variable('m', 1, 5).bind(4)
        i = Variable('i', 0, 6).bind(2)

        prefix_prefix = x[:n, :m]
        assert not isinstance(prefix_prefix.shape[0], int)
        assert not isinstance(prefix_prefix.shape[1], int)

        prefix_fixed = x[:n, i:i + 2]
        assert not isinstance(prefix_fixed.shape[0], int)
        assert prefix_fixed.shape[1] == 2

        first = Variable('first', 0, 1).bind(0)
        assert x[:n][first:first + 1].shape == (1, 8)

    def test_static_slice_after_symbolic_prefix_uses_vmax_extent(self):
        x = Tensor.empty(10, 8)
        n = Variable('n', 1, 4).bind(3)
        prefix = x[:n]

        assert not isinstance(prefix.shape[0], int)
        assert prefix[:3].shape == (3, 8)
        assert prefix[:4].shape == (4, 8)
        assert prefix[:5].shape == (4, 8)
        assert prefix[:5].uop.op_name == 'SHRINK'

        later = prefix[:, :4]
        assert not isinstance(later.shape[0], int)
        assert later.shape[1] == 4
        assert later.uop.op_name == 'SHRINK'

        reverse_later = prefix[:, 5:1:-1]
        assert not isinstance(reverse_later.shape[0], int)
        assert reverse_later.shape[1] == 4
        assert reverse_later.uop.op_name == 'FLIP'

        tail = prefix[1:]
        assert not isinstance(tail.shape[0], int)
        assert tail.shape[1] == 8
        assert tail.uop.op_name == 'SHRINK'

        with pytest.raises(RuntimeError, match='symbolic shape not supported'):
            prefix[:, 1:5:2]
        with pytest.raises(TypeError, match='not supported for symbolic shape'):
            prefix[::2]
        with pytest.raises(TypeError, match='not supported for symbolic shape'):
            prefix[::-1]
        # Pinned MovementMixin._parse_view_index resolves negative integers
        # against symbolic size before constructing the shrink.
        assert prefix[-2:].shape == (2, 8)

        assert prefix[0:4:2].shape == (2, 8)
        assert prefix[3:0:-1].shape == (3, 8)

    @pytest.mark.parametrize('dim', [-1, 0, 1])
    def test_scalar_cat_reports_index_error(self, dim):
        x = Tensor(3.14)
        try:
            inputs = (_ffi._ptr * 2)(x._tensor, x._tensor)
            assert not _ffi._lib.poly_tensor_cat(x._ctx, inputs, 2, dim)
            with pytest.raises(IndexError):
                x.cat(x, dim=dim)
        finally:
            x.dispose()

    def test_instance_cat_and_stack_match_tinygrad_binding(self):
        x = Tensor.arange(6).reshape(2, 3)
        a = Tensor.arange(6, 12).reshape(2, 3)
        b = Tensor.arange(12, 18).reshape(2, 3)

        c = x.cat(a, b, dim=0)
        assert c.shape == (6, 3)
        np.testing.assert_allclose(c.numpy(), np.arange(18).reshape(6, 3))

        s = Tensor([1, 2]).stack(Tensor([3, 4]), dim=0)
        assert s.shape == (2, 2)
        np.testing.assert_allclose(s.numpy(), [[1, 2], [3, 4]])

    def test_hlb_pad_reflect_slice_cat_pattern(self):
        def pad_reflect(x, size=1):
            x = x[..., :, 1:size + 1].flip(-1).cat(
                x,
                x[..., :, -(size + 1):-1].flip(-1),
                dim=-1,
            )
            x = x[..., 1:size + 1, :].flip(-2).cat(
                x,
                x[..., -(size + 1):-1, :].flip(-2),
                dim=-2,
            )
            return x

        x = Tensor.arange(2 * 3 * 4 * 4).reshape(2, 3, 4, 4)
        y = pad_reflect(x, 1)
        expected = np.array([
            [5, 4, 5, 6, 7, 6],
            [1, 0, 1, 2, 3, 2],
            [5, 4, 5, 6, 7, 6],
            [9, 8, 9, 10, 11, 10],
            [13, 12, 13, 14, 15, 14],
            [9, 8, 9, 10, 11, 10],
        ], dtype=np.float32)
        assert y.shape == (2, 3, 6, 6)
        np.testing.assert_allclose(y.numpy().reshape(2, 3, 6, 6)[0, 0], expected)

    def test_int_tensor_python_float_scalar_promotes_like_tinygrad(self):
        x = Tensor([0, 1, 0], dtype='int32')
        assert (x * 0.25).dtype is dtypes.weakfloat
        assert (0.25 * x).dtype is dtypes.weakfloat
        assert (x + 0.25).dtype is dtypes.weakfloat
        np.testing.assert_allclose((x * 0.25).numpy(), [0.0, 0.25, 0.0])
        np.testing.assert_allclose((x + 0.25).numpy(), [0.25, 1.25, 0.25])

    def test_boolean_storage_and_value_bitcasts(self):
        from polygrad.uop import Ops
        raw = bytes(range(256))
        mask = Tensor(raw, dtype=dtypes.bool).realize()
        np.testing.assert_array_equal(mask.int().numpy(), [0] + [1]*255)
        np.testing.assert_array_equal(mask.logical_not().bitcast(dtypes.uint8).numpy(), [1] + [0]*255)
        np.testing.assert_array_equal(mask.alu(Ops.NEG).bitcast(dtypes.uint8).numpy(), [0] + [1]*255)
        assert mask.bitcast(dtypes.uint8).numpy().tobytes() == raw
        assert Tensor(2, dtype=dtypes.uint8).bitcast(dtypes.bool).bitcast(dtypes.uint8).item() == 1
        for dtype in (dtypes.int8, dtypes.uint8):
            x = Tensor(raw, dtype=dtypes.uint8).bitcast(dtype)
            np.testing.assert_array_equal(x.bitcast(dtypes.bool).where(1, 0).numpy(), [0] + [1]*255)

    def test_cast_and_bitcast_store_exact_physical_roots(self):
        source = Tensor.arange(4, dtype='uint32')
        casted = source.cast('uint64')
        bitcasted = source.bitcast('float32')

        assert casted.uop_logical.op_name == 'CAST'
        assert casted.uop_physical.op_name == 'CAST'
        assert casted.uop_logical.src[0] == source.uop_logical
        assert casted.uop_physical.src[0] == source.uop_physical
        assert bitcasted.uop_logical.op_name == 'BITCAST'
        assert bitcasted.uop_physical.op_name == 'BITCAST'
        assert bitcasted.uop_logical.src[0] == source.uop_logical
        assert bitcasted.uop_physical.src[0] == source.uop_physical

    def test_unequal_width_bitcast_matches_pinned_lane_order(self):
        wide = Tensor.full((8,), 1, dtype='uint8').bitcast('uint32')
        narrow = Tensor.full((2,), 1, dtype='uint32').bitcast('uint8')
        assert wide.shape == (2,)
        assert narrow.shape == (8,)
        np.testing.assert_array_equal(wide.numpy(), [0x01010101, 0x01010101])
        np.testing.assert_array_equal(narrow.numpy(), [1, 0, 0, 0, 1, 0, 0, 0])

    @pytest.mark.parametrize('mode', ['plain', 'reshape', 'shrink', 'aligned-shrink', 'detach', 'nested', 'repeated'])
    def test_bitcast_view_assign_matches_current_tinygrad(self, mode):
        initial = [1.0] * 64 + [2.0, 3.0, 4.0] if mode == 'aligned-shrink' else [1.0, 2.0, 3.0, 4.0]
        a = Tensor(initial, dtype='float32').realize()
        view = a.bitcast('uint32')
        values = np.array([0x40800000, 0x40400000, 0x40000000, 0x3f800000], dtype=np.uint32)
        expected = [4.0, 3.0, 2.0, 1.0]
        if mode == 'reshape':
            view, values = view.reshape(2, 2), values.reshape(2, 2)
        elif mode == 'shrink':
            view, values, expected = a[1:3].bitcast('uint32'), values[1:3], [1.0, 3.0, 2.0, 4.0]
        elif mode == 'aligned-shrink':
            view, values = a[64:66].bitcast('uint32'), values[1:3]
            expected = [1.0] * 64 + [3.0, 2.0, 4.0]
        elif mode == 'detach':
            view = view.detach()
        elif mode == 'nested':
            view, values = view.bitcast('int32'), values.view(np.int32)
        view.assign(Tensor(values)).realize()
        np.testing.assert_array_equal(a.numpy(), expected)
        if mode == 'repeated':
            view = a.bitcast('uint32')
            view.assign(Tensor(np.full(4, 0x40000000, dtype=np.uint32))).realize()
            np.testing.assert_array_equal(a.numpy(), [2.0] * 4)

    def test_unequal_width_bitcast_preserves_symbolic_last_axis(self):
        n = Variable('n_bitcast', 4, 8).bind(4)
        wide = Tensor.empty(n, dtype='uint8').bitcast('uint32')
        assert wide.uop_physical.op_name == 'BITCAST'
        assert wide.shape[0].op_name == 'DIV'
        last_source = wide.shape[0].src[0]
        assert last_source.is_bound_var
        assert last_source == n.uop
        assert wide.shape[0].src[1].op_name == 'CONST'

        with pytest.raises(RuntimeError, match='unsupported size in bitcast'):
            Tensor.empty(3, dtype='uint8').bitcast('uint32')
        with pytest.raises(RuntimeError, match='bitcast requires concrete dtypes'):
            Tensor.full((1,), 1.0, buffer=False).bitcast('uint32')

    def test_zeros(self):
        t = Tensor.zeros(3, 4)
        assert t.shape == (3, 4)
        np.testing.assert_allclose(t.numpy(), np.zeros((3, 4)))

    def test_full_defaults_to_writable_buffer_and_supports_buffer_false(self):
        t = Tensor.full((2,), 3.0)
        assert t.dtype is dtypes.float32
        assert t.uop.op_name == 'AFTER'
        assert t.uop.src[0].op_name == 'ALLOC'
        assert t.uop.src[0].arg.bind_on_realize
        assert t.uop.src[0].dtype == dtypes.float32
        assert t.uop.src[1].op_name == 'STORE'
        assert t.uop.src[1].src[0] == t.uop.src[0]
        assert t.uop.src[1].src[1].op_name == 'EXPAND'
        assert t.uop.src[1].src[1].dtype == dtypes.weakfloat
        t.realize()
        assert t.uop.op_name == 'BUFFER'
        t.assign(Tensor([4.0, 5.0], dtype=t.dtype)).realize()
        np.testing.assert_allclose(t.numpy(), [4.0, 5.0])

        broadcast = Tensor.full((2,), 3.0, buffer=False)
        assert broadcast.uop_logical.op_name == 'EXPAND'
        assert broadcast.uop_physical == broadcast.uop_logical
        assert broadcast.dtype is dtypes.weakfloat
        np.testing.assert_allclose(broadcast.numpy(), [3.0, 3.0])

        weak = Tensor.full((2,), 3.0, dtype=dtypes.weakfloat)
        assert weak.dtype == dtypes.default_float and weak.tolist() == [3., 3.]
        with pytest.raises(RuntimeError, match='poly_tensor_empty'):
            Tensor.empty(2, dtype=dtypes.weakfloat)

    def test_ones(self):
        t = Tensor.ones(2, 3)
        assert t.shape == (2, 3)
        np.testing.assert_allclose(t.numpy(), np.ones((2, 3)))

    def test_full(self):
        t = Tensor.full((2, 2), 7.0)
        np.testing.assert_allclose(t.numpy(), np.full((2, 2), 7.0))

    def test_bfloat16_numpy_widens_to_float32(self):
        t = Tensor([1.0, 2.0, 3.0, 4.0], dtype='bfloat16')
        y = (t + t).realize()
        out = y.numpy()
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, [2.0, 4.0, 6.0, 8.0])

    def test_fp8_host_values_match_current_tinygrad(self):
        values = [-np.inf, -1.5, -0.0, 0.0, 0.1, 1.0, 1.5, 448.0, np.inf, np.nan]
        expected = {
            'fp8e4m3': [np.nan, -1.5, -0.0, 0.0, 0.1015625, 1.0, 1.5, 448.0, np.nan, np.nan],
            'fp8e5m2': [-np.inf, -1.5, -0.0, 0.0, 0.09375, 1.0, 1.5, 448.0, np.inf, np.nan],
            'fp8e4m3fnuz': [np.nan, -1.5, 0.0, 0.0, 0.1015625, 1.0, 1.5, 240.0, np.nan, np.nan],
            'fp8e5m2fnuz': [np.nan, -1.5, 0.0, 0.0, 0.09375, 1.0, 1.5, 448.0, np.nan, np.nan],
        }
        for dtype, wanted in expected.items():
            tensor = Tensor(values, dtype=dtype)
            assert tensor.dtype is getattr(dtypes, dtype)
            actual = tensor.cast('float32').numpy()
            np.testing.assert_equal(actual, np.asarray(wanted, dtype=np.float32))

    def test_numpy_zero_dim_constructs_scalar_const(self):
        cases = [
            (np.array(7, dtype=np.int32), None, 'int32', 7.0),
            (np.array(1.5, dtype=np.float64), None, 'float64', 1.5),
            (np.array(2.0, dtype=np.float64), 'bfloat16', 'bfloat16', 2.0),
        ]
        for data, dtype, expected_dtype, expected in cases:
            t = Tensor(data, dtype=dtype)
            assert t.shape == ()
            assert t.dtype is getattr(dtypes, expected_dtype)
            assert t.uop.op_name == 'CAST' and t.uop.src[0].op_name == 'CONST'
            assert t.uop.val == expected
            np.testing.assert_allclose(t.cast('float32').numpy(), expected)

    def test_numpy_many_batches_realize_and_readback(self):
        t = Tensor([1.0, 2.0, 3.0])
        add, mul = Tensor.numpy_many(t + 1, t * 2)
        assert isinstance(add, np.ndarray)
        assert isinstance(mul, np.ndarray)
        np.testing.assert_allclose(add, [2.0, 3.0, 4.0])
        np.testing.assert_allclose(mul, [2.0, 4.0, 6.0])

        i32 = Tensor(np.array([1, 2, 3], dtype=np.int32)) + Tensor(np.array([10, 20, 30], dtype=np.int32))
        f64 = Tensor(np.array([1.0, 2.0], dtype=np.float64)) + 0.5
        empty = Tensor.zeros(0)
        out_i32, out_f64, out_empty = Tensor.numpy_many([i32, f64, empty])
        assert out_i32.dtype == np.int32
        assert out_f64.dtype == np.float64
        assert out_empty.shape == (0,)
        np.testing.assert_array_equal(out_i32, [11, 22, 33])
        np.testing.assert_allclose(out_f64, [1.5, 2.5])

    def test_arange(self):
        t = Tensor.arange(5)
        assert t.uop_physical == t.uop_logical
        assert t.to('cuda').uop.raw == t.uop.raw
        np.testing.assert_allclose(t.numpy(), np.arange(5, dtype=np.float32))

    def test_random_bits_explicit_counter(self):
        key = Tensor([2, 4], dtype=dtypes.uint32).realize()
        counter = Tensor([2**32-1, 8], dtype=dtypes.uint32).realize()
        assert Tensor.random_bits(key, counter, 0).shape == (0,)
        bits = Tensor.random_bits(key, counter, 5)
        assert bits.dtype == dtypes.uint32
        assert bits.tolist() == [3773166357, 1213101594, 4135231663, 2095416054, 2523366721]
        assert counter.tolist() == [2**32-1, 8]

    def test_rand_manual_seed_deterministic(self):
        Tensor.manual_seed(42)
        a = Tensor.rand(5).numpy()
        b = Tensor.rand(5).numpy()
        Tensor.manual_seed(42)
        c = Tensor.rand(5).numpy()
        d = Tensor.rand(5).numpy()
        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(b, d)
        assert not np.allclose(a, b)

        Tensor.manual_seed(1337)
        pinned = Tensor.rand(8).numpy()
        expected_bits = np.array([
            0x3EFA31A0, 0x3EB22B7C, 0x3F28C97E, 0x3F22EFFE,
            0x3EF13C94, 0x3E10DD30, 0x3E8E61EC, 0x3D4C9DC0,
        ], dtype=np.uint32)
        np.testing.assert_array_equal(pinned.view(np.uint32), expected_bits)

    def test_runtime_random_creators_and_seed_are_context_local(self):
        with Runtime(device='interp') as runtime:
            runtime.Tensor.manual_seed(123)
            runtime_a = runtime.Tensor.rand(8).numpy()
            runtime.Tensor.manual_seed(123)
            runtime_b = runtime.Tensor.rand(8).numpy()
            np.testing.assert_array_equal(runtime_a, runtime_b)

            creators = (
                ('rand', (4,)),
                ('uniform', (4,)),
                ('scaled_uniform', (2, 2)),
                ('glorot_uniform', (2, 2)),
                ('kaiming_uniform', (2, 2)),
                ('randint', (4,)),
                ('randperm', (4,)),
            )
            for name, shape in creators:
                value = getattr(runtime.Tensor, name)(*shape)
                assert value._ctx == runtime._ctx, name

            with pytest.raises(ValueError, match='same Polygrad context'):
                runtime.Tensor.ones(2) + Tensor.uniform(2)

        Tensor.manual_seed(999)
        expected_first = Tensor.rand(4).numpy()
        expected_second = Tensor.rand(4).numpy()
        Tensor.manual_seed(999)
        actual_first = Tensor.rand(4).numpy()
        with Runtime(device='interp') as runtime:
            runtime.Tensor.manual_seed(123)
        actual_second = Tensor.rand(4).numpy()
        np.testing.assert_array_equal(actual_first, expected_first)
        np.testing.assert_array_equal(actual_second, expected_second)

    def test_runtime_can_run_uses_runtime_preferred_device(self):
        with Runtime(device='host') as runtime:
            assert runtime.can_run('add', dtype='float32', shape=(2,))

    @pytest.mark.parametrize('device', ['cpu', 'interp', 'cuda'])
    def test_rand_like_preserves_derived_tensor_runtime(self, device):
        if device == 'cuda' and (not hasattr(_ffi._lib, 'poly_cuda_available') or not _ffi._lib.poly_cuda_available()):
            pytest.skip('poly_cuda_available() is false in the selected library')
        Tensor.manual_seed(123)
        expected_default = Tensor.rand(16).numpy()
        Tensor.manual_seed(123)
        with Runtime(device=device) as runtime:
            x = runtime.Tensor.ones(16)*2
            runtime.Tensor.manual_seed(77)
            expected = runtime.Tensor.rand(16).numpy()
            runtime.Tensor.manual_seed(77)
            random = x.rand_like()
            assert random._ctx == x._ctx == runtime._ctx
            assert random.shape == x.shape and random.device == x.device
            np.testing.assert_array_equal(random.numpy(), expected)
            runtime.Tensor.manual_seed(77)
            with Context(TRAINING=1):
                dropped = x.dropout(0.5)
            assert dropped._ctx == runtime._ctx
            np.testing.assert_array_equal(dropped.numpy(), np.where(expected >= 0.5, 4, 0))
        np.testing.assert_array_equal(Tensor.rand(16).numpy(), expected_default)

    def test_uniform_bounds_determinism_and_validation(self):
        Tensor.manual_seed(42)
        a = Tensor.uniform(64, low=-2, high=3).numpy()
        Tensor.manual_seed(42)
        b = Tensor.uniform(64, low=-2, high=3).numpy()
        np.testing.assert_array_equal(a, b)
        assert np.all(a >= -2)
        assert np.all(a < 3)
        with pytest.raises(ValueError, match='low < high'):
            Tensor.uniform(2, low=1, high=1)

    def test_scaled_uniform_matches_pinned_expression(self):
        Tensor.manual_seed(42)
        actual = Tensor.scaled_uniform(2, 3)
        Tensor.manual_seed(42)
        expected = Tensor.uniform(2, 3, low=-1.0, high=1.0).mul(6 ** -0.5)
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    def test_randn_manual_seed_deterministic(self):
        Tensor.manual_seed(42)
        a = Tensor.randn(5).numpy()
        b = Tensor.randn(5).numpy()
        Tensor.manual_seed(42)
        c = Tensor.randn(5).numpy()
        d = Tensor.randn(5).numpy()
        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(b, d)
        assert not np.allclose(a, b)

    def test_randint_range_and_manual_seed(self):
        Tensor.manual_seed(42)
        a = Tensor.randint(5, 10, shape=(64,), dtype='int32').numpy()
        Tensor.manual_seed(42)
        b = Tensor.randint(5, 10, shape=(64,), dtype='int32').numpy()
        np.testing.assert_array_equal(a, b)
        assert np.all(a >= 5)
        assert np.all(a < 10)

    def test_rand_rejects_int_dtype(self):
        with pytest.raises(ValueError, match='rand only supports float dtypes'):
            Tensor.rand(4, dtype='int32')

    def test_item(self):
        t = Tensor([42.0])
        assert t.item() == pytest.approx(42.0)

    @pytest.mark.parametrize('dtype,value', [
        ('bool', True), ('int8', -128), ('uint8', 255), ('int16', -32768),
        ('uint16', 65535), ('int32', -(2**31)), ('uint32', 2**32-1),
        ('int64', -(2**63)), ('uint64', 2**64-1), ('float16', 2**-24),
        ('float32', -0.0), ('float64', 1 + 2**-40), ('float32', float('inf')),
        ('float64', float('nan')), ('bfloat16', 1.5), ('fp8e4m3', 1.5),
    ])
    def test_item_storage_types_and_views(self, dtype, value):
        with Runtime(device='CPU') as rt:
            x = rt.Tensor([value, value], dtype=dtype).realize()[1:].reshape(1, 1)
            expected = x.numpy().item()
            actual = x.item()
            assert type(actual) is type(expected)
            if isinstance(expected, float) and math.isnan(expected):
                assert math.isnan(actual)
            else:
                assert actual == expected
                if actual == 0:
                    assert math.copysign(1, actual) == math.copysign(1, expected)

    def test_item_lazy_mutation_and_invalid_sizes(self):
        with Runtime(device='CPU') as rt:
            x = rt.Tensor([2.0]).realize()
            assert (x * 3).item() == 6.0
            x.assign(x + 5)
            assert x.item() == 7.0
            x.copy_from([11.0])
            assert x.item() == 11.0
            for shape in [(0,), (2,), (1, 2)]:
                with pytest.raises(ValueError, match='requires scalar tensor'):
                    rt.Tensor.empty(*shape).item()
            with pytest.raises(AssertionError, match='shape is symbolic'):
                rt.Tensor.empty(Variable('item_size', 1, 4, _ctx=rt._ctx).bind(1)).item()
            x.dispose()
            with pytest.raises((RuntimeError, ValueError)):
                x.item()

    @pytest.mark.parametrize('logical', ['never', 'always', 'until_realize'])
    @pytest.mark.parametrize('realized', [False, True])
    def test_copy_from_host_input_uses_current_storage_and_logical_policy(self, logical, realized):
        x = Tensor(np.array([1, 2, 3], dtype=np.float32), logical=logical)
        retained = x.uop_logical
        if realized:
            x.realize()
        before = x.uop_physical
        x.copy_from([4, 5, 6])
        current = x.uop_physical
        assert current.op_name == 'BUFFER'
        assert len(current.src) == 1 and current.src[0].op_name == 'CONST'
        if realized:
            assert current == before
        if logical == 'never':
            assert x.uop_logical is None
        elif logical == 'always':
            assert x.uop_logical == retained
        else:
            assert x.logical_state == 'retired'
        x.copy_from([7, 8, 9])
        assert x.uop_physical == current
        gc.collect()
        np.testing.assert_array_equal(x.numpy(), [7, 8, 9])

    def test_copy_from_validates_before_materialization_and_runs_pending_assign(self):
        x = Tensor(np.array([1, 2, 3], dtype=np.float32), logical='always')
        before = x.uop_physical
        with pytest.raises(ValueError, match='size mismatch'):
            x.copy_from([9])
        assert x.uop_physical == before
        np.testing.assert_array_equal(x.numpy(), [1, 2, 3])
        x.assign(Tensor([10, 20, 30], dtype='float32'))
        x.copy_from([4, 5, 6])
        np.testing.assert_array_equal(x.numpy(), [4, 5, 6])

    def test_copy_from_preserves_buffer_identity_and_updates_jit_input(self):
        x = Tensor.empty((3,), dtype='float32')
        buf = x.uop.buffer
        x.copy_from(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        assert x.uop.buffer == buf
        np.testing.assert_allclose(x.numpy(), [1.0, 2.0, 3.0])

        @Jit
        def f(a):
            return (a + 1).realize()

        np.testing.assert_allclose(f(x).numpy(), [2.0, 3.0, 4.0])
        np.testing.assert_allclose(f(x).numpy(), [2.0, 3.0, 4.0])
        assert f.captured

        x.update_from(np.array([10.0, 20.0, 30.0], dtype=np.float32))
        np.testing.assert_allclose(f(x).numpy(), [11.0, 21.0, 31.0])
        assert x.uop.buffer == buf


class TestJit:
    @pytest.mark.parametrize('operation, expected', [
        ('__iadd__', [10, 18]), ('__isub__', [6, 14]),
        ('__imul__', [16, 32]), ('__itruediv__', [4, 8]),
    ])
    def test_jit_correctness_inplace_operator_identity(self, operation, expected):
        x = Tensor([8.0, 16.0]).realize()
        assert getattr(x, operation)(2) is x
        np.testing.assert_equal(x.numpy(), expected)

    def test_jit_correctness_inplace_keeps_caller_tensor(self):
        @Jit
        def f(x):
            x += 1
            return x.realize()
        x = Tensor([0]).contiguous().realize()
        for _ in range(5):
            f(x)
        assert x.item() == 5

    @pytest.mark.parametrize('read', ['item', 'tolist', 'numpy', 'data'])
    def test_jit_correctness_host_reads_reject_capture_and_recover(self, read):
        @Jit
        def f(x):
            getattr(x, read)()
            return x + 1
        x = Tensor([1.0]).realize()
        f(x)
        with pytest.raises(JitError, match='cannot access tensor data during JIT capture'):
            f(x)
        other = Jit(lambda value: value + 2)
        for _ in range(3):
            np.testing.assert_equal(other(x).numpy(), [3])

    def test_jit_correctness_protects_output_fed_back_as_input(self):
        @Jit
        def f(buf, frame):
            joined = buf[1:].cat(frame)
            return joined.contiguous(), joined[:1].contiguous()
        buf = Tensor([0, 1, 2]).contiguous().realize()
        for i in range(6):
            expected = buf.numpy()[1:].tolist() + [10 + i]
            buf, first = f(buf, Tensor([10 + i]).contiguous().realize())
            np.testing.assert_equal(buf.numpy(), expected)
            np.testing.assert_equal(first.numpy(), expected[:1])

    def test_runtime_dispose_releases_its_retained_jits_first(self):
        runtime = Runtime(device='interp')
        other_runtime = Runtime(device='interp')

        @Jit
        def add_one(value):
            return (value + 1).realize()

        @Jit
        def double(value):
            return (value * 2).realize()

        add_one(runtime.Tensor([1.0, 2.0]))
        add_one(runtime.Tensor([3.0, 4.0]))
        double(other_runtime.Tensor([1.0, 2.0]))
        double(other_runtime.Tensor([3.0, 4.0]))
        assert add_one.captured
        assert double.captured
        assert add_one._jit
        assert add_one._ctx == runtime._ctx
        assert double._jit

        runtime.dispose()
        assert add_one._jit is None
        assert add_one._ctx is None
        assert double._jit
        np.testing.assert_allclose(
            double(other_runtime.Tensor([5.0, 6.0])).numpy(), [10.0, 12.0]
        )
        other_runtime.dispose()
        assert double._jit is None

    def test_jit_replays_raw_tensor_realize(self):
        @Jit
        def f(x):
            return (x + 1).realize()

        x0 = Tensor([1.0, 2.0, 3.0]).realize()
        y0 = f(x0)
        np.testing.assert_allclose(y0.numpy(), [2.0, 3.0, 4.0])
        assert not f.captured

        x1 = Tensor([10.0, 20.0, 30.0]).realize()
        y1 = f(x1)
        np.testing.assert_allclose(y1.numpy(), [11.0, 21.0, 31.0])
        assert f.captured
        assert f.schedule_count == 1
        stats = f.stats()
        assert stats['captured']
        assert stats['call_count'] == 2
        assert stats['replay_count'] == 0
        assert stats['schedule_count'] == 1
        assert stats['last_call_ms'] >= 0

        x2 = Tensor([100.0, 200.0, 300.0]).realize()
        y2 = f(x2)
        assert y2 is y1
        np.testing.assert_allclose(y2.numpy(), [101.0, 201.0, 301.0])
        np.testing.assert_allclose(x1.numpy(), [10.0, 20.0, 30.0])
        np.testing.assert_allclose(x2.numpy(), [100.0, 200.0, 300.0])
        assert f.stats()['replay_count'] == 1

    def test_jit_replays_assign_with_current_input(self):
        @Jit
        def f(x):
            return x.assign(x + 1).realize()

        x0 = Tensor([1.0, 2.0, 3.0]).realize()
        y0 = f(x0)
        np.testing.assert_allclose(y0.numpy(), [2.0, 3.0, 4.0])
        np.testing.assert_allclose(x0.numpy(), [2.0, 3.0, 4.0])
        assert not f.captured

        x1 = Tensor([10.0, 20.0, 30.0]).realize()
        y1 = f(x1)
        np.testing.assert_allclose(y1.numpy(), [11.0, 21.0, 31.0])
        np.testing.assert_allclose(x1.numpy(), [11.0, 21.0, 31.0])
        assert f.captured

        x2 = Tensor([100.0, 200.0, 300.0]).realize()
        y2 = f(x2)
        assert y2 is x2
        np.testing.assert_allclose(y2.numpy(), [101.0, 201.0, 301.0])
        np.testing.assert_allclose(x1.numpy(), [11.0, 21.0, 31.0])
        np.testing.assert_allclose(x2.numpy(), [101.0, 201.0, 301.0])

    def test_jit_replays_write_only_assign_with_current_input(self):
        @Jit
        def f(x):
            return x.assign(Tensor([7.0, 8.0, 9.0]).realize()).realize()

        x0 = Tensor([1.0, 2.0, 3.0]).realize()
        y0 = f(x0)
        np.testing.assert_allclose(y0.numpy(), [7.0, 8.0, 9.0])
        np.testing.assert_allclose(x0.numpy(), [7.0, 8.0, 9.0])
        assert not f.captured

        x1 = Tensor([10.0, 20.0, 30.0]).realize()
        y1 = f(x1)
        np.testing.assert_allclose(y1.numpy(), [7.0, 8.0, 9.0])
        np.testing.assert_allclose(x1.numpy(), [7.0, 8.0, 9.0])
        assert f.captured

        x2 = Tensor([100.0, 200.0, 300.0]).realize()
        y2 = f(x2)
        assert y2 is x2
        np.testing.assert_allclose(y2.numpy(), [7.0, 8.0, 9.0])
        np.testing.assert_allclose(x1.numpy(), [7.0, 8.0, 9.0])
        np.testing.assert_allclose(x2.numpy(), [7.0, 8.0, 9.0])

    def test_jit_replays_multiple_realizes(self):
        @Jit
        def f(x):
            y = (x + 1).realize()
            z = (x * 2).realize()
            return y, z

        x0 = Tensor([1.0, 2.0, 3.0]).realize()
        y0, z0 = f(x0)
        np.testing.assert_allclose(y0.numpy(), [2.0, 3.0, 4.0])
        np.testing.assert_allclose(z0.numpy(), [2.0, 4.0, 6.0])
        assert not f.captured

        x1 = Tensor([10.0, 20.0, 30.0]).realize()
        ret1 = f(x1)
        y1, z1 = ret1
        np.testing.assert_allclose(y1.numpy(), [11.0, 21.0, 31.0])
        np.testing.assert_allclose(z1.numpy(), [20.0, 40.0, 60.0])
        assert f.captured
        assert f.schedule_count == 2

        x2 = Tensor([100.0, 200.0, 300.0]).realize()
        ret2 = f(x2)
        assert ret2 is ret1
        np.testing.assert_allclose(y1.numpy(), [101.0, 201.0, 301.0])
        np.testing.assert_allclose(z1.numpy(), [200.0, 400.0, 600.0])
        np.testing.assert_allclose(x2.numpy(), [100.0, 200.0, 300.0])

    def test_jit_preserves_list_and_dict_returns_like_tinygrad(self):
        @Jit
        def as_list(x):
            return [(x + 1).realize()]

        @Jit
        def as_dict(x):
            return {'out': (x * 2).realize()}

        np.testing.assert_allclose(as_list(Tensor([1.0, 2.0]).realize())[0].numpy(), [2.0, 3.0])
        list_ret = as_list(Tensor([10.0, 20.0]).realize())
        assert as_list.captured
        np.testing.assert_allclose(list_ret[0].numpy(), [11.0, 21.0])
        replayed_list = as_list(Tensor([100.0, 200.0]).realize())
        assert replayed_list is list_ret
        np.testing.assert_allclose(list_ret[0].numpy(), [101.0, 201.0])

        np.testing.assert_allclose(as_dict(Tensor([1.0, 2.0]).realize())['out'].numpy(), [2.0, 4.0])
        dict_ret = as_dict(Tensor([10.0, 20.0]).realize())
        assert as_dict.captured
        np.testing.assert_allclose(dict_ret['out'].numpy(), [20.0, 40.0])
        replayed_dict = as_dict(Tensor([100.0, 200.0]).realize())
        assert replayed_dict is dict_ret
        np.testing.assert_allclose(dict_ret['out'].numpy(), [200.0, 400.0])

    def test_jit_rejects_duplicate_input_buffers(self):
        @Jit
        def f(x, y):
            return (x + y).realize()

        x = Tensor([1.0, 2.0, 3.0]).realize()
        with pytest.raises(JitError, match='duplicate inputs'):
            f(x, x)

    def test_jit_core_replay_rejects_duplicate_buffers_before_writes(self):
        with Runtime(device='CPU') as rt:
            x, y = rt.Tensor([1., 2.]).realize(), rt.Tensor([10., 20.]).realize()
            f = rt.jit(lambda a, b: (a + b).realize())
            try:
                f(x, y)
                out = f(x, y)
                before = out.numpy().copy()
                inputs = (_ffi._ptr * 2)(x._tensor, x._tensor)
                assert _ffi._lib.poly_jit_run_with_vars(f._jit, inputs, 2, None, 0) != 0
                np.testing.assert_array_equal(out.numpy(), before)
                np.testing.assert_array_equal(f(x, y).numpy(), [11., 22.])
            finally:
                f.reset()

    def test_jit_capture_ignores_disposed_wrappers_but_rejects_disposed_inputs(self):
        with Runtime(device='CPU') as rt:
            dead = rt.Tensor([99.]).realize()
            dead.dispose()  # Still strongly referenced while capture scans the weak registry.
            x = rt.Tensor([2.]).realize()
            f = rt.jit(lambda value: value + 1)
            try:
                f(x)
                assert f(x).item() == 3
                with pytest.raises(JitError, match='disposed'):
                    f(dead)
                assert f(x).item() == 3
            finally:
                f.reset()

    @pytest.mark.parametrize('count', [2, 17])
    def test_jit_prepares_lazy_inputs_and_preserves_mutation_order(self, count):
        with Runtime(device='CPU') as rt:
            source = rt.Tensor([1., 2.]).realize()
            before_write = source + 10
            source.assign(source + 1)
            after_write = source + 20
            inputs = [before_write, after_write] + [source + i for i in range(count - 2)]
            pointers = (_ffi._ptr * count)(*(x._tensor for x in inputs))
            assert _ffi._lib.poly_jit_prepare_inputs(rt._ctx, pointers, count, False) == 1
            assert _ffi._lib.poly_jit_prepare_inputs(rt._ctx, pointers, count, True) == 0
            assert _ffi._lib.poly_jit_prepare_inputs(rt._ctx, pointers, count, False) == 0
            np.testing.assert_array_equal(inputs[0].numpy(), [11., 12.])
            np.testing.assert_array_equal(inputs[1].numpy(), [22., 23.])
            for i, x in enumerate(inputs[2:]):
                np.testing.assert_array_equal(x.numpy(), [2. + i, 3. + i])
            source.assign(source + 1)
            aliases = (_ffi._ptr * 2)(source._tensor, source._tensor)
            assert _ffi._lib.poly_jit_prepare_inputs(rt._ctx, aliases, 2, True) == -2
            np.testing.assert_array_equal(source.numpy(), [3., 4.])

    @pytest.mark.parametrize("count", [2, 17])
    def test_jit_rebind_checks_all_views_and_aliases_before_replay(self, count):
        with Runtime(device='CPU') as rt:
            data = np.arange(16, dtype=np.float32).reshape(4, 4)
            f = rt.jit(lambda *args: sum(args))
            try:
                for step in range(6):
                    xs = [rt.Tensor(data + step + i).realize().T for i in range(count)]
                    if step >= 2:
                        with pytest.raises(JitError, match='args mismatch'):
                            f(*xs[:-1], rt.Tensor(data).realize())
                        with pytest.raises(JitError, match='duplicate inputs'):
                            f(*xs[:-1], xs[0])
                    result = f(*xs).numpy()
                    np.testing.assert_array_equal(result, count * (data.T + step) + count * (count - 1) // 2)
                    rt.collect()
                assert f.replay_count == 4
            finally:
                f.reset()

    def test_jit_mismatch_details_are_built_only_on_failure(self, monkeypatch):
        import importlib
        jit_module = importlib.import_module('polygrad.jit')
        with Runtime(device='CPU') as rt:
            x = rt.Tensor([1., 2., 3.]).realize()
            wrong = rt.Tensor([1., 2., 3., 4.]).realize()
            f = rt.jit(lambda x: x + 1)
            try:
                f(x)
                out = f(x)
                calls = []
                original = jit_module._input_info
                def observed(*args):
                    calls.append(args)
                    return original(*args)
                monkeypatch.setattr(jit_module, '_input_info', observed)
                monkeypatch.setattr(jit_module, '_var_binding_array',
                                    lambda _: pytest.fail('tensor-only replay built a binding array'))
                with monkeypatch.context() as m:
                    m.setattr(jit_module, '_bound_var_items',
                              lambda *_: pytest.fail('positional tensor replay scanned for explicit variables'))
                    f(x)
                assert not calls
                for args, kwargs in [((wrong,), {}), ((), {'x': x})]:
                    with pytest.raises(JitError, match='args mismatch.*expected.*got'):
                        f(*args, **kwargs)
                assert len(calls) == 2
                np.testing.assert_array_equal(out.numpy(), [2., 3., 4.])
                f(x)
                assert len(calls) == 2
            finally:
                f.reset()

    def test_jit_rejects_shape_mismatch_after_capture(self):
        @Jit
        def f(x):
            return (x + 1).realize()

        f(Tensor([1.0, 2.0, 3.0]).realize())
        f(Tensor([10.0, 20.0, 30.0]).realize())
        assert f.captured

        with pytest.raises(JitError, match='args mismatch.*expected.*got'):
            f(Tensor([100.0, 200.0, 300.0, 400.0]).realize())

    def test_jit_rejects_dtype_mismatch_after_capture(self):
        @Jit
        def f(x):
            return (x + 1).realize()

        f(Tensor([1.0, 2.0, 3.0], dtype='float32').realize())
        f(Tensor([10.0, 20.0, 30.0], dtype='float32').realize())
        assert f.captured

        with pytest.raises(JitError, match='args mismatch.*expected.*got'):
            f(Tensor([100, 200, 300], dtype='int32').realize())

    def test_compile_realizes_lazy_return_like_tinygrad(self):
        compiled = pg_compile(lambda x: x * 3 - 1, Tensor([1.0, 2.0, 3.0]))
        out = compiled(Tensor([4.0, 5.0, 6.0]))
        np.testing.assert_allclose(out.numpy(), [11.0, 14.0, 17.0])
        assert compiled.schedule_count == 1

    def test_jit_prune_skips_onetime_side_realize_on_replay(self):
        side = Tensor([-1.0, -1.0, -1.0]).realize()
        seed = Tensor([7.0, 8.0, 9.0]).realize()

        def raw(x):
            side.assign(seed).realize()
            return (x + 1).realize()

        f = Jit(raw, prune=True)
        np.testing.assert_allclose(f(Tensor([1.0, 2.0, 3.0]).realize()).numpy(), [2.0, 3.0, 4.0])
        np.testing.assert_allclose(side.numpy(), [7.0, 8.0, 9.0])
        np.testing.assert_allclose(f(Tensor([10.0, 20.0, 30.0]).realize()).numpy(), [11.0, 21.0, 31.0])
        assert f.captured
        assert f.schedule_count == 2

        side.assign(Tensor([-9.0, -9.0, -9.0])).realize()
        y = f(Tensor([100.0, 200.0, 300.0]).realize())
        np.testing.assert_allclose(y.numpy(), [101.0, 201.0, 301.0])
        np.testing.assert_allclose(side.numpy(), [-9.0, -9.0, -9.0])

    def test_jit_prune_decorator_form(self):
        @jit(prune=True)
        def f(x):
            return (x * 2).realize()

        np.testing.assert_allclose(f(Tensor([1.0, 2.0]).realize()).numpy(), [2.0, 4.0])
        np.testing.assert_allclose(f(Tensor([3.0, 4.0]).realize()).numpy(), [6.0, 8.0])
        assert f.captured

    @pytest.mark.parametrize("pos", [1, 2, 4])
    def test_signed_symbolic_padding(self, pos):
        n = Variable('n', 1, 4).bind(pos)
        x = Tensor([1., 2., 3., 4.])
        for fill in (0., -2.5):
            expected = np.pad([1., 2., 3., 4.], (pos, 5 - pos), constant_values=fill)
            np.testing.assert_array_equal(x.pad((n, 5 - n), value=fill).numpy(), expected)
            assert x.pad((-n, 1), value=fill).sum().item() == sum(range(pos + 1, 5)) + fill

    def test_jit_append_to_symbolic_cache(self):
        cache = Tensor.zeros(2, 8).contiguous().realize()
        pos = Variable("pos", 1, 8)
        with pytest.raises(ValueError, match="single number"):
            bool(pos.bind(3) > 2)

        @Jit
        def append(x, start):
            keys = cache.shrink((None, (0, start))).cat(x, dim=1) if start > 0 else x
            cache.assign(keys.pad((None, (0, 8 - start - x.shape[1]))).contiguous()).realize()

        append(Tensor([[1., 2.], [3., 4.]]), 0)
        expected = np.array([[1., 2., 0, 0, 0, 0, 0, 0], [3., 4., 0, 0, 0, 0, 0, 0]])
        for i in range(2, 8):
            append(Tensor([[float(i)], [-float(i)]]), pos.bind(i))
            expected[:, i] = i, -i
            np.testing.assert_array_equal(cache.numpy(), expected)

    def test_jit_symbolic_empty_shape_replays_with_runtime_var(self):
        n = Variable('N', 1, 8)

        @Jit
        def f(x):
            return (x + 1).realize()

        y0 = f(Tensor.empty(n.bind(4)))
        assert not f.captured
        assert not isinstance(y0.shape[0], int)

        y1 = f(Tensor.empty(n.bind(4)))
        assert f.captured
        # Pinned TinyJit captures two linears for this exact expression:
        # the explicit realize and its returned symbolic SHRINK view
        # (engine/jit.py:267-293; paired tinygrad symbolic-realize probe).
        assert f.schedule_count == 2
        assert not isinstance(y1.shape[0], int)

        y2 = f(Tensor.empty(n.bind(6)))
        assert y2 is y1
        assert not isinstance(y2.shape[0], int)

    def test_jit_binding_array_preserves_signed64(self):
        from polygrad.jit import _var_binding_array
        for value in (-(1 << 63), -(1 << 40)-1, (1 << 32)+7, (1 << 53)+1, (1 << 63)-1):
            variable = UOp.variable('wide_binding', -(1 << 63), (1 << 63)-1, dtype=dtypes.int64)
            bound = variable.bind(value)
            assert bound is not None
            assert bound.op_name == 'PARAM' and bound.arg.val == value
            assert bound.src == variable.src and bound.unbind() == (variable, value)
            stored = ctypes.c_int64()
            assert _ffi._lib.poly_uop_bind_value(bound.raw, ctypes.byref(stored)) == 0
            assert stored.value == value
            bindings, count = _var_binding_array([(variable.raw, value)])
            assert count == 1 and bindings[0].value == value
        for value in (-(1 << 63)-1, 1 << 63, 1 << 100):
            with pytest.raises(OverflowError, match='signed64'):
                variable.bind(value)
            with pytest.raises(JitError, match='signed64'):
                _var_binding_array([(variable.raw, value)])

    def test_jit_wide_scalar_capture_and_replay(self):
        variable = Variable('wide_jit_binding', -(1 << 63), (1 << 63)-1)

        @Jit
        def f(x, value):
            return (x + Tensor(value.uop).cast(dtypes.int64)).realize()

        for value in ((1 << 32)+7, (1 << 53)+1, -(1 << 40)-1, (1 << 63)-2):
            x = Tensor([1], dtype=dtypes.int64).realize()
            assert f(x, variable.bind(value)).numpy().tolist() == [value+1]
        assert f.captured
        f.reset()

    def test_compile_warms_capture_and_replays(self):
        def f(x):
            return (x + 1).realize()

        sample = Tensor([1.0, 2.0, 3.0]).realize()
        compiled = pg_compile(f, [sample])
        assert compiled.schedule_count == 1
        stats = compiled.stats()
        assert stats['capture_runs'] == 2
        assert stats['compile_ms'] >= 0
        assert stats['input_count'] == 1

        out = compiled.run([Tensor([10.0, 20.0, 30.0]).realize()])
        np.testing.assert_allclose(out.numpy(), [11.0, 21.0, 31.0])
        stats = compiled.stats()
        assert stats['run_count'] == 1
        assert stats['last_run_ms'] >= 0
        assert stats['schedule_count'] == 1

        with pytest.raises(JitError, match='args mismatch'):
            compiled.run([Tensor([1.0, 2.0, 3.0, 4.0]).realize()])

        compiled.dispose()
        with pytest.raises(JitError, match='disposed'):
            compiled.run([sample])

    def test_jit_captures_custom_kernel_and_replays_after_input_update(self):
        def add_kernel(c, a, b):
            c, a, b = c.flatten(), a.flatten(), b.flatten()
            i = UOp.range(c.ctx, c.numel(), 0)
            return c[i].store(a[i] + b[i]).end(i).sink(
                arg=KernelInfo(name='jit_custom_add_4')
            )

        @Jit
        def f(a, b):
            c = Tensor.empty((4,), dtype='float32')
            return c.custom_kernel(a, b, fxn=add_kernel)[0]

        a = Tensor.empty((4,), dtype='float32')
        b = Tensor([10.0, 20.0, 30.0, 40.0])
        a.copy_from(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        np.testing.assert_allclose(f(a, b).numpy(), [11.0, 22.0, 33.0, 44.0])
        np.testing.assert_allclose(f(a, b).numpy(), [11.0, 22.0, 33.0, 44.0])
        assert f.captured
        assert f.schedule_count == 1

        a.copy_from(np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32))
        np.testing.assert_allclose(f(a, b).numpy(), [15.0, 26.0, 37.0, 48.0])
        assert f.replay_count == 1

    def test_compile_captures_custom_kernel_and_replays_after_input_update(self):
        def add_kernel(c, a, b):
            c, a, b = c.flatten(), a.flatten(), b.flatten()
            i = UOp.range(c.ctx, c.numel(), 0)
            return c[i].store(a[i] + b[i]).end(i).sink(
                arg=KernelInfo(name='compile_custom_add_4')
            )

        def f(a, b):
            c = Tensor.empty((4,), dtype='float32')
            return c.custom_kernel(a, b, fxn=add_kernel)[0]

        a = Tensor.empty((4,), dtype='float32')
        b = Tensor([10.0, 20.0, 30.0, 40.0])
        a.copy_from(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        compiled = pg_compile(f, [a, b])
        assert compiled.schedule_count == 1

        a.copy_from(np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32))
        out = compiled.run([a, b])
        np.testing.assert_allclose(out.numpy(), [15.0, 26.0, 37.0, 48.0])
        assert compiled.stats()['run_count'] == 1

    def test_compile_captures_current_custom_sum_and_replays_after_input_update(self):
        def sum_kernel(out, a):
            out, a = out.flatten(), a.flatten()
            r = UOp.range(out.ctx, 8, 0, AxisType.REDUCE)
            acc = out[0].set(0.0)
            acc = acc[0].set(acc.after(r)[0] + a[r], end=r)
            return acc.sink(arg=KernelInfo(name='custom_sum_8', opts_to_apply=()))

        def f(a):
            out = Tensor.empty((1,), dtype='float32')
            return out.custom_kernel(a, fxn=sum_kernel)[0]

        a = Tensor.empty((8,), dtype='float32')
        a.copy_from(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32))
        compiled = pg_compile(f, [a])
        assert compiled.schedule_count == 1
        np.testing.assert_allclose(compiled.run([a]).numpy(), [36.0])

        a.copy_from(np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float32))
        np.testing.assert_allclose(compiled.run([a]).numpy(), [44.0])
        assert compiled.stats()['run_count'] == 2

    def test_compile_captures_current_custom_kernel_multi_output_addmul(self):
        def addmul_kernel(out0, out1, a, b):
            out0, out1, a, b = out0.flatten(), out1.flatten(), a.flatten(), b.flatten()
            i = UOp.range(out0.ctx, 4, 0)
            st0 = out0[i].store(a[i] + b[i])
            st1 = out1[i].store(a[i] * b[i])
            return st0.group(st1).end(i).sink(
                arg=KernelInfo(name='custom_addmul_4')
            )

        def f(a, b):
            out0 = Tensor.empty((4,), dtype='float32')
            out1 = Tensor.empty((4,), dtype='float32')
            outs = out0.custom_kernel(out1, a, b, fxn=addmul_kernel)
            return [outs[0], outs[1]]

        a = Tensor.empty((4,), dtype='float32')
        b = Tensor([1.0, 2.0, 3.0, 4.0])
        a.copy_from(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        compiled = pg_compile(f, [a, b])
        out0, out1 = compiled.run([a, b])
        np.testing.assert_allclose(out0.numpy(), [2.0, 4.0, 6.0, 8.0])
        np.testing.assert_allclose(out1.numpy(), [1.0, 4.0, 9.0, 16.0])

        a.copy_from(np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32))
        out0, out1 = compiled.run([a, b])
        np.testing.assert_allclose(out0.numpy(), [3.0, 5.0, 7.0, 9.0])
        np.testing.assert_allclose(out1.numpy(), [2.0, 6.0, 12.0, 20.0])
        assert compiled.stats()['run_count'] == 2

    def test_compile_captures_custom_kernel_tinygrad_style_set_accumulator_reduction(self):
        def sum_kernel(out, x):
            out, x = out.flatten(), x.flatten()
            candidates = 4
            rows = 64
            c = UOp.range(out.ctx, candidates, 0)
            r = UOp.range(out.ctx, rows, 1, AxisType.REDUCE)
            acc = out[c].set(0.0)
            acc = acc[c].set(acc.after(r)[c] + x[c * rows + r], end=r)
            return acc.end(c).sink(arg=KernelInfo(name='custom_sum_4_64', opts_to_apply=()))

        def f(x):
            out = Tensor.empty((4,), dtype='float32')
            return out.custom_kernel(x, fxn=sum_kernel)[0]

        x_data = np.arange(1, 257, dtype=np.float32)
        x = Tensor(x_data)
        compiled = pg_compile(f, [x])
        expected = x_data.reshape(4, 64).sum(axis=1)
        np.testing.assert_allclose(compiled.run([x]).numpy(), expected, rtol=1e-5, atol=1e-5)

    def test_compiled_custom_kernel_consumer_reads_producer_output_after_readback(self):
        n = 1024

        def producer_kernel(out, x):
            out, x = out.flatten(), x.flatten()
            i = UOp.range(out.ctx, out.numel(), 0)
            return out[i].store(x[i] * 2 + 1).end(i).sink(
                arg=KernelInfo(name='custom_producer_readback_rebind', opts_to_apply=())
            )

        def consumer_kernel(out, y):
            out, y = out.flatten(), y.flatten()
            r = UOp.range(out.ctx, n, 0, AxisType.REDUCE)
            acc = out[0].set(0.0)
            acc = acc[0].set(acc.after(r)[0] + y[r], end=r)
            return acc.sink(arg=KernelInfo(
                name='custom_consumer_readback_rebind', opts_to_apply=()
            ))

        x0 = np.arange(n, dtype=np.float32) / 17
        x = Tensor(x0)
        producer = pg_compile(
            lambda tx: Tensor.empty((n,), dtype='float32').custom_kernel(tx, fxn=producer_kernel)[0],
            [x],
        )

        first_y = producer.run([x])
        first_y.realize()
        consumer = pg_compile(
            lambda ty: Tensor.empty((1,), dtype='float32').custom_kernel(ty, fxn=consumer_kernel)[0],
            [first_y],
        )

        first = consumer.run([first_y])
        np.testing.assert_allclose(first.numpy(), [(x0 * 2 + 1).sum()], rtol=1e-5, atol=1e-2)

        x1 = 10 + np.arange(n, dtype=np.float32) / 11
        x.copy_from(x1)
        second_y = producer.run([x])
        second = consumer.run([second_y])
        np.testing.assert_allclose(second.numpy(), [(x1 * 2 + 1).sum()], rtol=1e-5, atol=1e-2)

    def test_custom_kernel_exposes_uop_compare_where_and_unary_methods(self):
        def select_kernel(out, a, b):
            out, a, b = out.flatten(), a.flatten(), b.flatten()
            i = UOp.range(out.ctx, out.numel(), 0)
            av = a[i]
            bv = b[i]
            selected = av.lt(0).where(-av, av.max(bv))
            return out[i].store(selected).end(i).sink(
                arg=KernelInfo(name='custom_select')
            )

        out = Tensor.empty((4,), dtype='float32')
        a = Tensor([-3.0, 2.0, 5.0, -1.0])
        b = Tensor([1.0, 4.0, 3.0, 9.0])
        np.testing.assert_allclose(
            out.custom_kernel(a, b, fxn=select_kernel)[0].numpy(),
            [3.0, 4.0, 5.0, 1.0],
        )

    def test_custom_kernel_rejects_bool_index_coordinate_before_codegen(self, capfd):
        # Pinned codegen/__init__.py verifies spec_tensor before preprocess:
        # UOp.index(bool) constructs, but executing that body is invalid.
        def invalid_index_kernel(out):
            out = out.flatten()
            zero = UOp.const(0, ctx=out.ctx)
            gate = zero.lt(1)
            bad = out.index(gate)
            assert bad is not None
            return bad.store(out.index(zero)).sink(
                arg=KernelInfo(name='invalid_bool_index')
            )

        out = Tensor.empty((1,), dtype='float32')
        invalid = out.custom_kernel(fxn=invalid_index_kernel)[0]
        capfd.readouterr()
        with pytest.raises(RuntimeError, match=r'Tensor\.numpy: tensor readback failed'):
            invalid.numpy()
        diagnostic = capfd.readouterr().err
        assert 'UOp verification failed' in diagnostic
        assert 'on INDEX float' in diagnostic
        assert 'src[1]=CMPLT bool' in diagnostic

    def test_custom_kernel_exposes_uop_floor_div_and_mod(self):
        from polygrad.dtype import dtypes

        def index_kernel(out):
            out = out.flatten()
            i = UOp.range(out.ctx, out.numel(), 0)
            row = i.floormod(4)
            col = i.floordiv(4)
            return out[i].store((col * 10 + row).cast(dtypes.float32)).end(i).sink(
                arg=KernelInfo(name='custom_floor_div_mod')
            )

        out = Tensor.empty((12,), dtype='float32')
        np.testing.assert_allclose(
            out.custom_kernel(fxn=index_kernel)[0].numpy(),
            [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23],
        )

        def signed_kernel(out, x, y):
            out, x, y = out.flatten(), x.flatten(), y.flatten()
            i = UOp.range(out.ctx, x.numel(), 0)
            q = x[i].floordiv(y[i])
            r = x[i].floormod(y[i])
            return out[i].store(q).group(out[i + x.numel()].store(r)).end(i).sink(
                arg=KernelInfo(name='custom_signed_div_mod'),
            )

        x = Tensor(np.array([-7, -7, 7, 7, -1, 1, 0], dtype=np.int32))
        y = Tensor(np.array([3, -3, -3, 3, 4, -4, 3], dtype=np.int32))
        out = Tensor.empty((14,), dtype='int32')
        np.testing.assert_array_equal(
            out.custom_kernel(x, y, fxn=signed_kernel)[0].numpy(),
            np.array([-3, 2, -3, 2, -1, -1, 0, 2, -1, -2, 1, 3, -3, 0], dtype=np.int32),
        )

    def test_custom_kernel_numeric_literals_follow_float_operand_dtype(self):
        def literal_kernel(out, x):
            out, x = out.flatten(), x.flatten()
            i = UOp.range(out.ctx, x.numel(), 0)
            same_add = (x[i] - 1) / (x[i] + 1)
            same_mul = (x[i] * 2) / (x[i] * 3)
            s0 = out[i].store(same_add)
            s1 = out[i + x.numel()].store(same_mul)
            return s0.group(s1).end(i).sink(arg=KernelInfo(name='custom_numeric_literals'))

        x_np = (np.arange(16, dtype=np.float32) / 10.0) + 1.0
        out = Tensor.empty((32,), dtype='float32')
        got = out.custom_kernel(Tensor(x_np), fxn=literal_kernel)[0].numpy()
        expected = np.concatenate([
            (x_np - 1.0) / (x_np + 1.0),
            (x_np * 2.0) / (x_np * 3.0),
        ])
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


class TestElementwise:
    def test_add(self):
        a = Tensor([1, 2, 3])
        b = Tensor([4, 5, 6])
        c = a + b
        np.testing.assert_allclose(c.numpy(), [5, 7, 9])

    def test_sub(self):
        a = Tensor([10, 20, 30])
        b = Tensor([1, 2, 3])
        np.testing.assert_allclose((a - b).numpy(), [9, 18, 27])

    def test_mul(self):
        a = Tensor([2, 3, 4])
        b = Tensor([5, 6, 7])
        np.testing.assert_allclose((a * b).numpy(), [10, 18, 28])

    def test_div(self):
        a = Tensor([10, 20, 30])
        b = Tensor([2, 4, 5])
        np.testing.assert_allclose((a / b).numpy(), [5, 5, 6])

    def test_div_rounding_modes_match_tinygrad_topology(self):
        ints = Tensor([-7, -4, 4, 7], dtype=dtypes.int32)
        int_divisors = Tensor([3, -3, 3, -3], dtype=dtypes.int32)
        trunc_int = ints.div(int_divisors, rounding_mode='trunc')
        floor_int = ints.div(int_divisors, rounding_mode='floor')
        assert trunc_int.uop.op_name == 'TRUNCDIV'
        assert floor_int.uop.op_name == 'DIV'
        np.testing.assert_array_equal(trunc_int.numpy(), [-2, 1, 1, -2])
        np.testing.assert_array_equal(floor_int.numpy(), [-3, 1, 1, -3])

        floats = Tensor([-7.5, -4.5, 4.5, 7.5], dtype=dtypes.float32)
        float_divisors = Tensor([2.0, -2.0, 2.0, -2.0], dtype=dtypes.float32)
        trunc_float = floats.div(float_divisors, rounding_mode='trunc')
        floor_float = floats.div(float_divisors, rounding_mode='floor')
        assert trunc_float.uop.op_name == 'TRUNC'
        assert floor_float.uop.op_name == 'WHERE'
        np.testing.assert_array_equal(trunc_float.numpy(), [-3.0, 2.0, 2.0, -3.0])
        np.testing.assert_array_equal(floor_float.numpy(), [-4.0, 2.0, 2.0, -4.0])

        with pytest.raises(RuntimeError, match="rounding_mode='nearest' is not supported"):
            ints.div(int_divisors, rounding_mode='nearest')

    def test_neg(self):
        a = Tensor([1, -2, 3])
        np.testing.assert_allclose((-a).numpy(), [-1, 2, -3])

    def test_named_elementwise_methods_match_operator_forms(self):
        a = Tensor([2.0, 4.0, 8.0])
        b = Tensor([1.0, 2.0, 3.0])
        cases = [
            (a.add(b), a + b),
            (a.sub(b), a - b),
            (a.mul(b), a * b),
            (a.div(b), a / b),
            (a.pow(b), a ** b),
            (a.neg(), -a),
        ]
        for got, expected in cases:
            np.testing.assert_allclose(got.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6)

    def test_named_elementwise_reverse_matches_tinygrad(self):
        x = Tensor([2.0, 4.0])
        np.testing.assert_allclose(x.add(10.0, reverse=True).numpy(), (10.0 + x).numpy())
        np.testing.assert_allclose(x.sub(10.0, reverse=True).numpy(), [8.0, 6.0])
        np.testing.assert_allclose(x.mul(10.0, reverse=True).numpy(), (10.0 * x).numpy())
        np.testing.assert_allclose(x.div(10.0, reverse=True).numpy(), [5.0, 2.5])
        np.testing.assert_allclose(x.div(2.0, rounding_mode=None).numpy(), [1.0, 2.0])
        np.testing.assert_allclose(x.pow(3.0, reverse=True).numpy(), [9.0, 81.0])

        moved = Tensor.empty(2, 2, device='cpu').realize().to('cuda').to('cpu')
        for out in (
            3.0 + moved,
            moved.add(3.0, reverse=True),
            3.0 * moved,
            moved.mul(3.0, reverse=True),
        ):
            assert out.uop.src[0].op_name == 'CONST'
            assert out.uop.src[1].raw == moved.uop.raw

        class Override(Tensor):
            def add(self, other, reverse=False):
                return ('add', reverse)

            def mul(self, other, reverse=False):
                return ('mul', reverse)

        override = Override([1.0])
        assert 3.0 + override == ('add', True)
        assert 3.0 * override == ('mul', True)

    def test_named_elementwise_bool_scalar_matches_tinygrad(self):
        x = Tensor([True, False], dtype='bool')

        add_int = x.add(2)
        assert add_int.dtype is dtypes.weakint
        np.testing.assert_allclose(add_int.numpy(), [3, 2])

        sub_bool = x.sub(True)
        assert sub_bool.dtype is dtypes.bool
        assert sub_bool.uop.op_name == 'ADD'
        assert any(src.op_name == 'CMPEQ' for src in sub_bool.uop.src)
        np.testing.assert_array_equal(sub_bool.numpy(), [True, False])

        mul_int = x.mul(2)
        assert mul_int.dtype is dtypes.weakint
        np.testing.assert_allclose(mul_int.numpy(), [2, 0])

        pow_int = x.pow(2)
        assert pow_int.dtype is dtypes.weakint
        np.testing.assert_allclose(pow_int.numpy(), [1, 0])

        neg = x.neg()
        assert neg.dtype is dtypes.bool
        assert neg.uop.op_name == 'CMPEQ'
        assert [src.op_name for src in neg.uop.src] == ['BUFFER', 'CONST']
        np.testing.assert_array_equal(neg.numpy(), [False, True])

        logical_not = x.logical_not()
        assert logical_not.dtype is dtypes.bool
        assert logical_not.uop.op_name == 'CMPEQ'
        assert [src.op_name for src in logical_not.uop.src] == ['BUFFER', 'CONST']
        np.testing.assert_array_equal(logical_not.numpy(), [False, True])

    def test_where_scalar_branch_shapes_before_promotion(self):
        cond = Tensor([[True, False], [False, True]], dtype='bool')
        out = cond.where(0, -float('inf'))

        # tinygrad@2026-08-22/a9069c177a9d mixin/elementwise.py:422-435:
        # scalar branches remain weak CONSTs; shape broadcasting is implicit.
        zero_branch = out.uop.src[1]
        assert zero_branch.op_name == 'CONST'
        assert zero_branch.dtype == dtypes.weakfloat
        np.testing.assert_array_equal(
            out.numpy(),
            np.array([[0.0, -np.inf], [-np.inf, 0.0]], dtype=np.float32),
        )

    def test_logaddexp_softplus_mish_match_stable_graph(self):
        assert not hasattr(Tensor, '_physicalize_result_for')
        x = Tensor([
            [-20.0, -3.0, -0.0, 2.0, 20.0],
            [1.0, -1.0, 4.0, -4.0, 0.5],
        ])
        other = Tensor([[-2.0], [3.0]])

        def stable_logaddexp(a, b):
            a, b = a._broadcasted(b)
            choose = a > b
            hi, lo = choose.where(a, b), choose.where(b, a)
            finite = hi.isfinite()
            tail = (lo - hi).exp().log1p()
            return a.isnan().where(a, b.isnan().where(b, hi + finite.where(tail, 0)))

        def stable_softplus(value, beta=1.0):
            z, zero = (value * beta)._broadcasted(0.0)
            positive = z > zero
            return (1 / beta) * (positive.where(z, zero) + positive.where(-z, z).exp().log1p())

        pairs = [
            (x.logaddexp(0.0), stable_logaddexp(x, 0.0)),
            (x.logaddexp(other), stable_logaddexp(x, other)),
            (x.softplus(), stable_softplus(x)),
            (x.softplus(beta=2.0), stable_softplus(x, 2.0)),
            (x.mish(), x * stable_softplus(x).tanh()),
        ]
        for actual, expected in pairs:
            assert actual.uop.raw == expected.uop.raw
            assert actual.uop_logical.raw == expected.uop_logical.raw
            np.testing.assert_allclose(
                actual.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6
            )

    def test_log1p_expm1_use_core_tensor_roots(self):
        from polygrad.tensor import _uop_wrap

        assert not hasattr(Tensor, '_physicalize_result_for')
        x = Tensor([-1e-6, 0.0, 1e-6, 0.25], device='cpu')
        for name, expected_values in (
            ('log1p', np.log1p(np.asarray([-1e-6, 0.0, 1e-6, 0.25]))),
            ('expm1', np.expm1(np.asarray([-1e-6, 0.0, 1e-6, 0.25]))),
        ):
            actual = getattr(x, name)()
            raw_fn = getattr(_ffi._lib, f'poly_uop_{name}')
            expected_logical = _uop_wrap(
                x._ctx, raw_fn(x._ctx, x.uop_logical.raw)
            )
            expected_physical = _uop_wrap(x._ctx, raw_fn(x._ctx, x.uop.raw))
            assert actual.uop_logical.raw == expected_logical.raw
            assert actual.uop.raw == expected_physical.raw
            np.testing.assert_allclose(
                actual.numpy(), expected_values, rtol=1e-6, atol=1e-7
            )

        moved = Tensor.empty((4,), device='cpu').realize().to('cuda').to('cpu')
        for name in ('log1p', 'expm1'):
            actual = getattr(moved, name)()
            raw_fn = getattr(_ffi._lib, f'poly_uop_{name}')
            expected_physical = _uop_wrap(
                moved._ctx, raw_fn(moved._ctx, moved.uop.raw)
            )
            assert actual.uop.raw == expected_physical.raw

    def test_mixed_dtype_comparison_where_promotes_like_tinygrad(self):
        x = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4))
        out = (Tensor.full((4, 4), 7, dtype='int32') > x).where(
            x, Tensor.full((4, 4), -2, dtype='int32')
        ).sum(axis=0)
        np.testing.assert_allclose(out.numpy(), [0, 2, 4, -3])

    def test_named_integer_true_division_matches_tinygrad(self):
        x = Tensor([3, 4], dtype='int32')

        named = x.div(2)
        assert named.dtype is dtypes.float32
        np.testing.assert_allclose(named.numpy(), [1.5, 2.0], rtol=1e-6, atol=1e-6)

        operator = x / 2
        assert operator.dtype is dtypes.float32
        np.testing.assert_allclose(operator.numpy(), [1.5, 2.0], rtol=1e-6, atol=1e-6)

        reverse = x.div(2, reverse=True)
        assert reverse.dtype is dtypes.float32
        np.testing.assert_allclose(reverse.numpy(), [0.6666667, 0.5], rtol=1e-6, atol=1e-6)

        reverse_operator = 2 / x
        assert reverse_operator.dtype is dtypes.float32
        np.testing.assert_allclose(reverse_operator.numpy(), [0.6666667, 0.5], rtol=1e-6, atol=1e-6)

        tensor_divisor = x.div(Tensor([2, 2], dtype='int32'))
        assert tensor_divisor.dtype is dtypes.float32
        np.testing.assert_allclose(tensor_divisor.numpy(), [1.5, 2.0], rtol=1e-6, atol=1e-6)

    def test_named_pow_int_base_float_exponent_matches_tinygrad(self):
        x = Tensor([2, 3], dtype='int32')

        named = x.pow(2.0)
        assert named.dtype is dtypes.weakfloat
        np.testing.assert_allclose(named.numpy(), [4, 9])

        operator = x ** 2.0
        assert operator.dtype is dtypes.weakfloat
        np.testing.assert_allclose(operator.numpy(), [4, 9])

        reverse = x.pow(2.0, reverse=True)
        assert reverse.dtype is dtypes.weakfloat
        np.testing.assert_allclose(reverse.numpy(), [4.0, 8.0])

    def test_named_pow_negative_scalar_int_validation_matches_tinygrad(self):
        x = Tensor([2, 3], dtype='int32')

        with pytest.raises(RuntimeError, match='base needs to be float'):
            x.pow(-1)
        with pytest.raises(RuntimeError, match='base needs to be float'):
            x ** -1

        tensor_exponent = x.pow(Tensor([-1, -2], dtype='int32'))
        assert tensor_exponent.dtype is dtypes.int32
        assert tensor_exponent.uop_physical.op_name == 'POW'

    def test_scalar_add(self):
        a = Tensor([1, 2, 3])
        c = a + 2.0
        np.testing.assert_allclose(c.numpy(), [3, 4, 5])

    def test_scalar_mul(self):
        a = Tensor([1, 2, 3])
        c = a * 3.0
        np.testing.assert_allclose(c.numpy(), [3, 6, 9])

    def test_exp2(self):
        a = Tensor([0, 1, 2, 3])
        np.testing.assert_allclose(a.exp2().numpy(), [1, 2, 4, 8])

    def test_sqrt(self):
        a = Tensor([1, 4, 9, 16])
        np.testing.assert_allclose(a.sqrt().numpy(), [1, 2, 3, 4])

    def test_chain(self):
        a = Tensor([1, 2, 3, 4])
        b = Tensor([0.5, 0.5, 0.5, 0.5])
        c = (a + Tensor([2, 2, 2, 2])) * b
        np.testing.assert_allclose(c.numpy(), [1.5, 2, 2.5, 3])


class TestMovement:
    def test_reshape(self):
        a = Tensor([1, 2, 3, 4, 5, 6])
        b = a.reshape(2, 3)
        assert b.shape == (2, 3)
        np.testing.assert_allclose(b.numpy(), [[1, 2, 3], [4, 5, 6]])

    def test_reshape_keyword_and_argfix_match_tinygrad(self):
        a = Tensor([1, 2])
        b = a.reshape(shape=[2, 1, -1])
        assert b.shape == (2, 1, 1)
        np.testing.assert_allclose(b.numpy(), [[[1]], [[2]]])
        assert Tensor.empty(2, 1, 1).reshape((2, 1, 1)).shape == (2, 1, 1)
        assert Tensor.empty(2, 1, 1).reshape(None, 1, 1).shape == (2, 1, 1)
        with pytest.raises(ValueError, match="bad arg"):
            Tensor.empty(2, 1, 1).reshape([2, 1], 1)

    def test_reshape_inference_validation_matches_tinygrad(self):
        assert Tensor.empty(6).reshape(2, -1).shape == (2, 3)
        assert Tensor.empty(0).reshape(-1, 3).shape == (0, 3)
        assert Tensor.empty(0).reshape(1, 0).shape == (1, 0)
        assert Tensor.empty(2, 3).reshape(None, 3).shape == (2, 3)

        with pytest.raises(ValueError, match="size mismatch"):
            Tensor.empty(3072, dtype='uint8').reshape(-1, 3073)
        with pytest.raises(ValueError, match="size mismatch"):
            Tensor.empty(5).reshape(2, -1)
        with pytest.raises(RuntimeError, match="only one dimension can be inferred"):
            Tensor.empty(6).reshape(-1, -1)
        with pytest.raises(ZeroDivisionError):
            Tensor.empty(0).reshape(0, -1)

    def test_squeeze_and_integer_index_preserve_scalar_rank(self):
        scalar = Tensor(7)
        assert scalar.squeeze() is scalar
        assert Tensor.empty(1).squeeze(0).shape == ()
        assert Tensor.empty(1, 1).squeeze().shape == ()
        assert Tensor.empty(2, 1).squeeze(1).shape == (2,)

        indexed = Tensor.arange(2, dtype="int32")[0]
        assert indexed.shape == ()
        assert indexed.uop.op_name == "RESHAPE"
        np.testing.assert_allclose(indexed.numpy(), 0)

    @pytest.mark.parametrize('bounds,dtype', [
        ((0.25, 0.75), 'float32'),
        ((-float('inf'), float('inf')), 'float32'),
        ((2**63, 2**64-1), 'uint64'),
        ((2**130, 2**131), 'weakint'),
        ((0, 10**600-1), 'weakint'),
        ((False, True), 'bool'),
    ])
    def test_uop_variable_preserves_typed_param_bounds(self, bounds, dtype):
        from polygrad.uop.ops import UOp
        value = UOp.variable('typed_bound', *bounds, dtype=dtype, param=True)
        assert value is not None and value.raw
        _ffi._lib.poly_uop_str.argtypes = [ctypes.c_void_p]
        _ffi._lib.poly_uop_str.restype = ctypes.c_void_p
        free = _ffi._lib.poly_free
        free.argtypes = [ctypes.c_void_p]
        free.restype = None
        pointer = _ffi._lib.poly_uop_str(value.raw)
        try:
            text = ctypes.string_at(pointer).decode()
        finally:
            free(pointer)
        assert 'typed_bound' in text
        for endpoint in bounds:
            assert str(endpoint) in text

    def test_movement_max_shape_preserves_symbolic_dimensions(self):
        t = Tensor.empty(2, UOp.variable('max_extent', 1, 8), 3)
        before = t.uop_physical.raw
        assert t.max_shape == (2, 8, 3)
        assert t.max_numel() == 48
        assert not isinstance(t.shape[1], int)
        assert t.uop_physical.raw == before
        assert Tensor(3).max_shape == ()
        assert Tensor(3).max_numel() == 1
        assert Tensor.empty(0, 3).max_numel() == 0

    def test_movement_optional_shrink_and_zero_extent(self):
        t = Tensor([[0, 1, 2], [3, 4, 5]])
        y = t.shrink((None, (1, 3)))
        expected = _ffi._lib.poly_uop_shrink(t._ctx, t.uop_physical, (ctypes.c_int64 * 4)(0, 2, 1, 3), 2)
        assert y.uop_physical.raw == expected
        assert len(y.uop_physical.src) == 3
        assert y.tolist() == [[1, 2], [4, 5]]
        empty = t.shrink(((1, 1), None))
        assert empty.shape == (0, 3)
        assert empty.numpy().shape == (0, 3)

    def test_movement_symbolic_shrink_keeps_exact_sources(self):
        extent = UOp.variable('shrink_extent', 1, 8)
        t = Tensor.empty(2, extent, 3)
        y = t.shrink(((0, 1), None, (1, 3)))
        start_nodes = [UOp.const(v) for v in (0, 0, 1)]
        size_nodes = [UOp.const(1), extent, UOp.const(2)]
        starts = (ctypes.c_void_p * 3)(*(v.raw for v in start_nodes))
        sizes = (ctypes.c_void_p * 3)(*(v.raw for v in size_nodes))
        expected = _ffi._lib.poly_uop_shrink_symbolic(t._ctx, t.uop_physical, starts, sizes, 3)
        assert y.uop_physical.raw == expected
        assert y.shape[1] == extent
        assert y.shrink((None, None, None)) is y

    @pytest.mark.parametrize('operation', [
        lambda t: t.shrink(((0, 2), (0, 3))),
        lambda t: t.shrink((None, None)),
        lambda t: t.shrink_to(None, 3),
        lambda t: t.pad_to(None, 3, value=5),
        lambda t: t.flip(()),
        lambda t: t[()], lambda t: t[...], lambda t: t[:],
    ])
    def test_movement_noops_preserve_tensor_identity(self, operation):
        t = Tensor([[0, 1, 2], [3, 4, 5]])
        assert operation(t) is t
        assert t.tolist() == [[0, 1, 2], [3, 4, 5]]

    @pytest.mark.parametrize("size", [0, 1])
    def test_flip_noop_preserves_tensor_identity(self, size):
        t = Tensor.empty(3, size)
        assert t.flip(-1) is t
        with pytest.raises(RuntimeError):
            t.flip(1, -1)

    def test_flip_view_write_and_gradient(self):
        x = Tensor([1., 2., 3.]).realize()
        y = x.flip(0)
        grad, = (y * Tensor([2., 5., 7.])).sum().gradient(x)
        assert grad.tolist() == [7., 5., 2.]
        y.assign(Tensor([9., 7., 4.])).realize()
        assert x.tolist() == [4., 7., 9.]

    def test_movement_pad_shrink_to_values_and_graphs(self):
        t = Tensor([[0, 1, 2], [3, 4, 5]])
        for value in (0, -1, True, 1.5):
            y = t.pad_to((3, 5), value=value)
            expected = t.pad(((0, 1), (0, 2)), value=value)
            assert y.uop_physical.raw == expected.uop_physical.raw
            np.testing.assert_array_equal(y.numpy(), expected.numpy())
        y = t.shrink_to(None, 2)
        assert y.shape == (2, 2)
        assert y.tolist() == [[0, 1], [3, 4]]
        assert t.shrink_to((1, 2)).tolist() == [[0, 1]]
        scalar = Tensor(1)
        assert scalar.pad_to(()) is scalar
        assert Tensor.empty(0, 3).pad_to(2, 3, value=7).tolist() == [[7]*3]*2

    @pytest.mark.parametrize('operation', [
        lambda t: t.shrink((None,)), lambda t: t.shrink((None, None, None)),
        lambda t: t.shrink_to(1), lambda t: t.shrink_to(1, 2, 3),
        lambda t: t.pad_to(3), lambda t: t.pad_to(3, 4, 5),
        lambda t: t.pad_to(1, 3),
    ])
    def test_movement_helpers_validate_dimensions(self, operation):
        with pytest.raises(ValueError):
            operation(Tensor.empty(2, 3))

    def test_basic_indices_apply_one_shrink_before_dimension_collapse(self):
        base = Tensor.zeros(2, 1, 8, 1, 4).contiguous().realize()
        indexed = base[0, :, 0:3, :, :]
        assert indexed.shape == (1, 3, 1, 4)
        assert indexed.uop.op_name == 'RESHAPE'
        assert indexed.uop.src[0].op_name == 'SHRINK'
        seen, stack, shrink_count = set(), [indexed.uop], 0
        while stack:
            node = stack.pop()
            if node.raw in seen:
                continue
            seen.add(node.raw)
            shrink_count += node.op_name == 'SHRINK'
            stack.extend(node.src)
        assert shrink_count == 1
        np.testing.assert_allclose(indexed.numpy(), np.zeros((1, 3, 1, 4), dtype=np.float32))

        injected = base[0, None, :, 1:4, :, :]
        assert injected.shape == (1, 1, 3, 1, 4)
        assert injected.uop.op_name == 'SHRINK'

    def test_permute(self):
        a = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4).tolist())
        b = a.permute(1, 0)
        assert b.shape == (4, 3)
        expected = np.arange(12, dtype=np.float32).reshape(3, 4).T
        np.testing.assert_allclose(b.numpy(), expected)

    def test_expand_negative_and_none_keep_original_dim_like_tinygrad(self):
        x = Tensor.arange(2, dtype='int32').reshape(2, 1, 1, 1)
        y = x.expand(-1, 3, 4, None)
        assert y.shape == (2, 3, 4, 1)
        np.testing.assert_allclose(
            y.numpy().reshape(2, -1)[:, :4],
            np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int32),
        )

        img = Tensor.arange(2 * 3 * 34 * 34).reshape(2, 3, 34, 34).float()
        low_x = Tensor.randint(2, low=0, high=2).reshape(2, 1, 1, 1)
        idx_x = Tensor.arange(32, dtype='int32').reshape((1, 1, 1, 32))
        crop_idx = (low_x + idx_x).expand(-1, 3, img.shape[2], -1)
        assert crop_idx.shape == (2, 3, 34, 32)
        assert img.gather(-1, crop_idx).shape == (2, 3, 34, 32)

    def test_flip(self):
        a = Tensor([1, 2, 3, 4, 5])
        b = a.flip(0)
        np.testing.assert_allclose(b.numpy(), [5, 4, 3, 2, 1])

    def test_pad(self):
        a = Tensor([1, 2, 3])
        b = a.pad(((1, 1),))
        assert b.shape == (5,)
        np.testing.assert_allclose(b.numpy(), [0, 1, 2, 3, 0])

        x = Tensor(np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3))
        y = x.pad((1, 0, 0, 1))
        assert y.shape == (1, 1, 4, 4)
        np.testing.assert_allclose(
            y.numpy(),
            [[[[0, 0, 1, 2], [0, 3, 4, 5], [0, 6, 7, 8], [0, 0, 0, 0]]]],
        )

        moved = Tensor.arange(12).reshape(3, 4).pad(((-1, 2), (1, -1)))
        assert moved.shape == (4, 4)
        np.testing.assert_allclose(
            moved.numpy(),
            [[0, 4, 5, 6], [0, 8, 9, 10], [0, 0, 0, 0], [0, 0, 0, 0]],
        )

        # Current Tinygrad keeps the Python scalar kind through
        # _pad_constant; a float fill promotes an integer source.
        promoted = Tensor([1, 2], dtype=dtypes.int32).pad(((1, 1),), value=5.5)
        assert promoted.dtype is dtypes.weakfloat
        np.testing.assert_allclose(promoted.numpy(), [5.5, 1.0, 2.0, 5.5])
        bool_fill = Tensor([1, 2], dtype=dtypes.int32).pad(((1, 1),), value=True)
        assert bool_fill.dtype is dtypes.int32
        np.testing.assert_array_equal(bool_fill.numpy(), [1, 1, 2, 1])

    @pytest.mark.parametrize('value', [2**63, 2**64 - 1, -2**63 - 1])
    def test_float_padding_with_wide_integer(self, value):
        x = Tensor([1., 2.], dtype=dtypes.float32)
        expected = np.array([1., 2., float(value)], dtype=np.float32)
        for padded in (x.pad(((0, 1),), value=value), x.pad_to((3,), value=value)):
            assert padded.dtype == dtypes.float32
            np.testing.assert_array_equal(padded.numpy(), expected)

    def test_multiple_squeeze_axes_and_accumulated_roll(self):
        data = np.arange(8).reshape(1, 2, 4, 1)
        x = Tensor(data)
        assert x.squeeze(()) is x
        assert x.squeeze((0, -1, 2, 0)).shape == (2, 4)
        for shifts in ((1, 2), (-5, 1), (2**62, 2**62), (0, 0)):
            np.testing.assert_array_equal(x.roll(shifts, (2, -2)).numpy(), np.roll(data, sum(shifts) % 4, axis=2))

    def test_roll_1d(self):
        a = Tensor.arange(5)
        np.testing.assert_allclose(a.roll(2, 0).numpy(), np.roll(np.arange(5, dtype=np.float32), 2))
        np.testing.assert_allclose(a.roll(-1, 0).numpy(), np.roll(np.arange(5, dtype=np.float32), -1))
        np.testing.assert_allclose(a.roll(7, 0).numpy(), np.roll(np.arange(5, dtype=np.float32), 7))

    def test_roll_dims_none_flattens(self):
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        a = Tensor(arr.tolist())
        b = a.roll(2)
        assert b.shape == (3, 4)
        np.testing.assert_allclose(b.numpy(), np.roll(arr.reshape(-1), 2).reshape(3, 4))

    def test_roll_2d_single_and_tuple_dims(self):
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        a = Tensor(arr.tolist())
        np.testing.assert_allclose(a.roll(1, 0).numpy(), np.roll(arr, 1, axis=0))
        np.testing.assert_allclose(a.roll(-2, -1).numpy(), np.roll(arr, -2, axis=-1))
        np.testing.assert_allclose(a.roll((1, -2), (0, 1)).numpy(), np.roll(arr, (1, -2), axis=(0, 1)))

    def test_roll_rejects_shift_dim_length_mismatch(self):
        with pytest.raises(RuntimeError, match=r"len\(dims\)=2 != len\(shifts\)=1"):
            Tensor.arange(12).reshape(3, 4).roll(1, (0, 1))

    def test_gather_matches_tinygrad_probe(self):
        t = Tensor([[1.0, 2.0], [3.0, 4.0]])
        idx = Tensor(np.array([[0, 0], [1, 0]], dtype=np.int32), dtype='int32')
        out = t.gather(1, idx)
        assert out.shape == (2, 2)
        np.testing.assert_allclose(out.numpy(), [[1.0, 1.0], [4.0, 3.0]])
        x3 = Tensor.arange(24).reshape(2, 3, 4)
        idx3 = Tensor(np.array([[[0, 2], [1, 0]], [[2, 1], [0, 2]]], dtype=np.int32), dtype='int32')
        out3 = x3.gather(1, idx3)
        assert out3.shape == (2, 2, 2)
        np.testing.assert_allclose(out3.numpy(), [[[0, 9], [4, 1]], [[20, 17], [12, 21]]])

    @pytest.mark.parametrize('n', [32767, 32768, 60000, 150000])
    def test_large_index_select_split_reduce(self, n):
        # Above REDUCEOP_SPLIT_THRESHOLD the gather must still collapse to loads.
        data = (np.arange(n, dtype=np.float32) % 113) - 57
        indices = (np.arange(4096, dtype=np.int32) * 37) % n
        indices[:4] = [0, n - 1, n // 2, n - 1]
        source, index = Tensor(data), Tensor(indices)
        np.testing.assert_array_equal(source[index].numpy(), data[indices])

    def test_one_hot_matches_tinygrad_probe(self):
        out = Tensor(np.array([0, 2, 1], dtype=np.int32), dtype='int32').one_hot(4)
        assert out.shape == (3, 4)
        assert out.dtype is dtypes.weakint
        np.testing.assert_array_equal(
            out.numpy(),
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]],
        )

    def test_tensor_index_rows_matches_tinygrad_probe(self):
        idx = Tensor(np.array([-1, 0, 2], dtype=np.int32), dtype='int32')
        out = Tensor.arange(12).reshape(3, 4)[idx]
        assert out.shape == (3, 4)
        np.testing.assert_allclose(out.numpy(), [[8, 9, 10, 11], [0, 1, 2, 3], [8, 9, 10, 11]])

    def test_scatter_matches_tinygrad_probe(self):
        idx0 = Tensor(np.array([[0, 1, 2, 0]], dtype=np.int32), dtype='int32')
        src = Tensor.arange(1, 11).reshape(2, 5)
        base0 = Tensor.zeros(3, 5, dtype=src.dtype)
        np.testing.assert_allclose(base0.scatter(0, idx0, src).numpy(), [[1, 0, 0, 4, 0], [0, 2, 0, 0, 0], [0, 0, 3, 0, 0]])

        base = Tensor(np.zeros((3, 5), dtype=np.float32))
        idx1 = Tensor(np.array([[0, 1, 2], [0, 1, 4], [2, 3, 4]], dtype=np.int32), dtype='int32')
        src1 = Tensor(np.array([[1, 2, 3], [6, 7, 8], [9, 10, 11]], dtype=np.float32))
        np.testing.assert_allclose(base.scatter(1, idx1, src1).numpy(), [[1, 2, 3, 0, 0], [6, 7, 0, 0, 8], [0, 0, 9, 10, 11]])

        dup_idx = Tensor(np.array([[1, 1, 2]], dtype=np.int32), dtype='int32')
        dup_src = Tensor(np.array([[7, 9, 8]], dtype=np.float32))
        np.testing.assert_allclose(Tensor([[0.0, 0.0, 0.0, 0.0]]).scatter(1, dup_idx, dup_src).numpy(), [[0, 9, 8, 0]])

        scalar_idx = Tensor(np.array([[2], [3]], dtype=np.int32), dtype='int32')
        np.testing.assert_allclose(Tensor.full((2, 4), 2.0).scatter(1, scalar_idx, 1.23, reduce='add').numpy(), [[2, 2, 3.23, 2], [2, 2, 2, 3.23]], rtol=1e-6)
        np.testing.assert_allclose(Tensor.full((2, 4), 2.0).scatter(1, scalar_idx, 1.23, reduce='multiply').numpy(), [[2, 2, 2.46, 2], [2, 2, 2, 2.46]], rtol=1e-6)

        with pytest.raises(TypeError, match="must be one of"):
            base.scatter(1, idx1, src1, reduce='sum')
        with pytest.raises(TypeError, match="non-scalar src"):
            base.scatter(1, idx1, src1, reduce='add')

    def test_scatter_reduce_matches_tinygrad_probe(self):
        base = Tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        idx = Tensor(np.array([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]], dtype=np.int32), dtype='int32')
        src = Tensor([[1.0, 6.0, 2.0, 7.0, 3.0, 8.0, 4.0, 9.0, 5.0, 10.0]])
        np.testing.assert_allclose(base.scatter_reduce(1, idx, src, 'sum').numpy(), [[8, 11, 14, 17, 20]])
        np.testing.assert_allclose(base.scatter_reduce(1, idx, src, 'prod').numpy(), [[6, 28, 72, 144, 250]])
        np.testing.assert_allclose(base.scatter_reduce(1, idx, src, 'mean', include_self=False).numpy(), [[3.5, 4.5, 5.5, 6.5, 7.5]])
        extreme_base = Tensor([[-10.0, 20.0, 0.0, 5.0, 10.0]])
        np.testing.assert_allclose(extreme_base.scatter_reduce(1, idx, src, 'amax').numpy(), [[6, 20, 8, 9, 10]])
        np.testing.assert_allclose(extreme_base.scatter_reduce(1, idx, src, 'amin').numpy(), [[-10, 2, 0, 4, 5]])
        with pytest.raises(RuntimeError, match="must be one of"):
            base.scatter_reduce(1, idx, src, 'max')

    def test_scatter_construction_bypasses_frontend_substitution(self):
        assert not hasattr(Tensor, '_physicalize_result_for')
        base = Tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        idx = Tensor(np.array([[0, 1, 1, 3, 4]], dtype=np.int32), dtype='int32')
        src = Tensor([[6.0, 7.0, 8.0, 9.0, 10.0]])
        np.testing.assert_allclose(
            base.scatter(1, idx, src).numpy(), [[6, 8, 3, 9, 10]]
        )
        np.testing.assert_allclose(
            base.scatter_reduce(1, idx, src, 'sum').numpy(),
            [[7, 17, 3, 13, 15]],
        )


class TestStepSlicing:
    def test_step2_1d(self):
        a = Tensor([1, 2, 3, 4, 5, 6, 7, 8])
        b = a[::2]
        assert b.shape == (4,)
        np.testing.assert_allclose(b.numpy(), [1, 3, 5, 7])

    def test_step3_1d(self):
        a = Tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        b = a[::3]
        assert b.shape == (3,)
        np.testing.assert_allclose(b.numpy(), [1, 4, 7])

    def test_step2_with_start_stop(self):
        a = Tensor([0, 1, 2, 3, 4, 5, 6, 7])
        b = a[1:7:2]
        assert b.shape == (3,)
        np.testing.assert_allclose(b.numpy(), [1, 3, 5])

    def test_step_non_divisible(self):
        # 7 elements, step 3 -> ceildiv(7,3)=3 elements
        a = Tensor([0, 1, 2, 3, 4, 5, 6])
        b = a[::3]
        assert b.shape == (3,)
        np.testing.assert_allclose(b.numpy(), [0, 3, 6])

    def test_negative_step(self):
        a = Tensor([1, 2, 3, 4, 5, 6])
        b = a[::-1]
        np.testing.assert_allclose(b.numpy(), [6, 5, 4, 3, 2, 1])

    def test_negative_step2(self):
        a = Tensor([1, 2, 3, 4, 5, 6])
        b = a[::-2]
        assert b.shape == (3,)
        np.testing.assert_allclose(b.numpy(), [6, 4, 2])

    def test_step_2d_axis0(self):
        a = Tensor(np.arange(12, dtype=np.float32).reshape(4, 3).tolist())
        b = a[::2]
        assert b.shape == (2, 3)
        np.testing.assert_allclose(b.numpy(), [[0, 1, 2], [6, 7, 8]])

    def test_step_2d_axis1(self):
        a = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4).tolist())
        b = a[:, ::2]
        assert b.shape == (3, 2)
        np.testing.assert_allclose(b.numpy(), [[0, 2], [4, 6], [8, 10]])

    def test_step_2d_both(self):
        a = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4).tolist())
        b = a[::2, ::2]
        assert b.shape == (2, 2)
        np.testing.assert_allclose(b.numpy(), [[0, 2], [8, 10]])

    def test_step_backward(self):
        a = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        b = a[::2]  # [1, 3, 5, 7]
        c = b.sum()
        c.backward()
        # grad should be [1,0,1,0,1,0,1,0]
        np.testing.assert_allclose(a.grad.numpy(), [1, 0, 1, 0, 1, 0, 1, 0])


class TestReduce:
    @pytest.mark.parametrize('op', ['all', 'any', 'cumsum', 'cumprod', 'cummax', 'cummin'])
    def test_scan_owners_surface_and_values(self, op):
        x = Tensor([-3, -1, -2, -1], dtype='int8')
        out = getattr(x, op)(0)
        expected = {'all': True, 'any': True, 'cumsum': [-3,-4,-6,-7],
                    'cumprod': [-3,3,-6,6], 'cummax': [-3,-1,-1,-1], 'cummin': [-3,-3,-3,-3]}
        if op in ('cummax', 'cummin'):
            values, indices = out
            np.testing.assert_array_equal(indices.numpy(), [0,1,1,3] if op == 'cummax' else [0,0,0,0])
            assert indices.dtype == dtypes.int32
        else:
            values = out
        np.testing.assert_array_equal(values.numpy(), expected[op])
        assert values.dtype == (dtypes.bool if op in ('all','any') else dtypes.int32 if op == 'cumsum' else dtypes.int8)

    @pytest.mark.parametrize('op', ['all', 'any'])
    def test_scan_owners_boolean_axes(self, op):
        data = np.array([[0, np.nan, -2], [1, 0, 3]], dtype=np.float32)
        x = Tensor(data)
        for axis in (None, 0, -1, (0, 1), ()):
            for keepdim in (False, True):
                out = getattr(x, op)(axis, keepdim)
                expected = getattr(np, op)(data, axis=axis, keepdims=keepdim)
                assert out.shape == expected.shape
                np.testing.assert_array_equal(out.numpy(), expected)
        for shape in ((), (0,), (2, 0), (0, 2)):
            data = np.ones(shape, dtype=np.int8)
            x = Tensor(data)
            for axis in (0, -1):
                expected = getattr(np, op)(data, axis=axis)
                np.testing.assert_array_equal(getattr(x, op)(axis).numpy(), expected)

    @pytest.mark.parametrize('op', ['cumsum', 'cumprod', 'cummax', 'cummin'])
    def test_scan_owners_empty_scalar_and_axes(self, op):
        for shape in ((), (0,), (2, 0), (0, 2)):
            x = Tensor(np.ones(shape, dtype=np.int8))
            for axis in (0, -1):
                result = getattr(x, op)(axis)
                pair = isinstance(result, tuple)
                values = result[0] if pair else result
                assert values.shape == shape
                assert values.dtype == (dtypes.int32 if op == 'cumsum' else dtypes.int8)
                np.testing.assert_array_equal(values.numpy(), np.ones(shape))
                if pair:
                    assert result[1].shape == shape
                    np.testing.assert_array_equal(result[1].numpy(), np.zeros(shape))
            for axis in (max(1, len(shape)), -max(1, len(shape))-1):
                with pytest.raises(IndexError): getattr(x, op)(axis)

    @pytest.mark.parametrize('dtype', ['bool', 'uint8', 'int8', 'uint64', 'int64', 'float16', 'float32'])
    def test_scan_owners_dtypes_and_prefix_indices(self, dtype):
        raw = [[1, 0, 1, 1], [0, 1, 0, 1]] if dtype == 'bool' else [[3, 1, 2, 1], [0, 3, 0, 3]]
        if dtype == 'uint64': raw = [[2**64-1, 0, 2**64-2, 0], [5, 7, 5, 7]]
        if dtype == 'int64': raw = [[-2**63, 0, -2**63+1, 0], [5, 7, 5, 7]]
        data = np.array(raw, dtype=dtype)
        x = Tensor(data)
        for axis in (0, -1):
            for op in ('cummax', 'cummin'):
                values, indices = getattr(x, op)(axis)
                expected = (np.maximum if op == 'cummax' else np.minimum).accumulate(data, axis=axis)
                moved = np.moveaxis(data, axis, -1)
                arg = np.argmax if op == 'cummax' else np.argmin
                expected_idx = np.stack([i - arg(moved[..., i::-1], axis=-1) for i in range(moved.shape[-1])], axis=-1)
                np.testing.assert_array_equal(values.numpy(), expected)
                np.testing.assert_array_equal(indices.numpy(), np.moveaxis(expected_idx, -1, axis))
            # Pinned sum promotes small integers; prod retains storage dtype.
            for op in ('cumsum', 'cumprod'):
                out = getattr(x, op)(axis)
                result_dtype = 'int32' if op == 'cumsum' and dtype in ('bool', 'int8') else 'uint32' if op == 'cumsum' and dtype == 'uint8' else dtype
                assert out.dtype == getattr(dtypes, result_dtype)
                expected = getattr(np, op)(data, axis=axis, dtype=result_dtype)
                np.testing.assert_array_equal(out.numpy(), expected)

    @pytest.mark.parametrize('length', [512, 513, 1025])
    def test_scan_owners_split_boundary_and_gradients(self, length):
        data = np.ones((length, 2), dtype=np.float32)
        data[0] = [2, 3]
        x = Tensor(data)
        for op in ('cumsum', 'cumprod'):
            np.testing.assert_array_equal(getattr(x, op)(0).numpy(), getattr(np, op)(data, axis=0))
        x.cumsum(0).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), np.broadcast_to(np.arange(length, 0, -1)[:, None], data.shape))

    @pytest.mark.parametrize('data,expected', [
        ([2.,3.,4.], [16.,10.,6.]), ([2.,0.,4.], [1.,10.,0.]),
        ([0.,3.,0.], [4.,0.,0.]),
    ])
    def test_scan_owners_product_gradients(self, data, expected):
        x = Tensor(data)
        x.cumprod(0).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), expected)

    @pytest.mark.parametrize('dtype,values', [
        ('uint8', [[0, 1, 255], [7, 3, 2]]),
        ('int8', [[-128, -1, 127], [7, 3, 2]]),
        ('uint16', [[0, 1, 65535], [7, 3, 2]]),
        ('int16', [[-32768, -1, 32767], [7, 3, 2]]),
        ('uint32', [[0, 1, 2**32-1], [7, 3, 2]]),
        ('int32', [[-2**31, -1, 2**31-1], [7, 3, 2]]),
        ('uint64', [[0, 1, 2**64-1], [7, 3, 2]]),
        ('int64', [[-2**63, -1, 2**63-1], [7, 3, 2]]),
        ('bool', [[False, True, True], [True, True, True]]),
        ('float32', [[-3, -1, 127], [7, 3, 2]]),
    ])
    def test_min_inverse_matches_pinned(self, dtype, values):
        data = np.asarray(values, dtype=dtype)
        x = Tensor(data)
        for axis, keepdim in [(None, False), (0, False), (-1, True), ((0, 1), True), ((), False)]:
            out = x.min(axis, keepdim)
            inverse_op = 'MUL' if dtype == 'float32' else 'CMPEQ' if dtype == 'bool' else 'XOR'
            assert out.uop_physical.op_name == inverse_op
            if axis is None:
                reduced = out.uop_physical.src[0]
                assert reduced.op_name == 'REDUCE'
                assert reduced.src[0].op_name == inverse_op
            assert out.dtype == x.dtype
            np.testing.assert_array_equal(out.numpy(), data.min(axis=axis, keepdims=keepdim))

    def test_pow_nonfinite_and_wide_exponents(self):
        np.testing.assert_array_equal((1.0 ** Tensor([np.nan, np.inf, -np.inf])).numpy(), [1., 1., 1.])
        for e in (np.nan, np.inf, -np.inf):
            assert (Tensor([1.]) ** e).item() == 1
        for e in (2.**52, 2.**52 + 2):
            np.testing.assert_array_equal((Tensor([0.5, 1., 2.]) ** e).numpy(), [0., 1., np.inf])
        x = Tensor([-1., -1., 1., 1.])
        np.testing.assert_array_equal((x ** Tensor([2.**31, np.inf, -np.inf, np.nan])).numpy(), np.ones(4))

    @pytest.mark.parametrize('power', [0.2, 1.2, -0.2])
    def test_pow_negative_fraction_constant_matches_buffer(self, power):
        for value in [-28.0, [-28.0]]:
            result = Tensor(value, dtype='float32').pow(power)
            assert result.uop_physical.op_name == 'POW'
            assert np.isnan(result.numpy()).all()

    def test_sum_all(self):
        a = Tensor([1, 2, 3, 4])
        s = a.sum()
        assert s.item() == pytest.approx(10.0)

    def test_sum_axis(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        s = a.reshape(2, 3).sum(axis=1)
        np.testing.assert_allclose(s.numpy(), [6, 15])

    def test_sum_explicit_accumulation_dtype_matches_pinned(self):
        x = Tensor(np.asarray([[1.25, -2.0, 0.5], [3.0, 0.25, -1.5]], dtype=np.float16))
        default = x.sum(axis=1)
        explicit = x.sum(axis=1, dtype=dtypes.float32)
        assert default.dtype is dtypes.float16
        assert explicit.dtype is dtypes.float32
        np.testing.assert_array_equal(default.numpy(), [-0.25, 1.75])
        np.testing.assert_array_equal(explicit.numpy(), [-0.25, 1.75])

    def test_var_matches_pinned_expression_without_substitution(self):
        assert not hasattr(Tensor, '_physicalize_result_for')
        x = Tensor([[1.0, 2.0, 4.0], [3.0, 5.0, 9.0]])

        def pinned_expression(axis, keepdim=False, correction=1):
            squares = (x - x.mean(axis=axis, keepdim=True)).square()
            reduced_shape = squares.sum(axis=axis, keepdim=True).shape
            n = np.prod([
                si for si, so in zip(x.shape, reduced_shape) if si != so
            ], dtype=np.int64).item()
            reduced = squares.sum(axis=axis, keepdim=keepdim)
            return reduced.div(max(n - correction, 0))

        for axis, keepdim, correction in [
            (1, False, 1),
            (0, True, 0),
            (None, False, 1),
            ((0, 1), False, 1),
            (1, False, 3),
        ]:
            actual = x.var(axis=axis, keepdim=keepdim, correction=correction)
            expected = pinned_expression(axis, keepdim, correction)
            assert actual.uop.raw == expected.uop.raw
            assert actual.uop_logical.raw == expected.uop_logical.raw
            np.testing.assert_allclose(actual.numpy(), expected.numpy())

    def test_argmax_matches_tinygrad_probe(self):
        a = Tensor([[1.2, 0.5, 1.2], [2.2, 1.9, 0.0]])
        np.testing.assert_allclose(a.argmax(axis=1).numpy(), [0, 0])
        np.testing.assert_allclose(a.argmax(axis=1, keepdim=True).numpy(), [[0], [0]])
        assert a.argmax().item() == 3
        singleton = Tensor(np.arange(6, dtype=np.float32).reshape(2, 1, 3))
        np.testing.assert_array_equal(singleton.argmax(axis=1).numpy(), np.zeros((2, 3)))
        empty = Tensor.empty(2, 0, 3, device="CPU")
        np.testing.assert_array_equal(
            empty.argmax(axis=1).numpy(),
            np.full((2, 3), np.iinfo(np.int32).min, dtype=np.int32),
        )

    @pytest.mark.parametrize('n', [32769, 150000])
    def test_sort_large_vector_values(self, n):
        data = ((np.arange(n, dtype=np.int32) * 97) % 1009) - 504
        x = Tensor(data)
        values, indices = x.sort()
        try:
            # Indices have the pin's quadratic construction; only realize values.
            assert values.shape == indices.shape == (n,)
            np.testing.assert_array_equal(values.numpy(), np.sort(data))
        finally:
            indices.dispose()
            values.dispose()
            x.dispose()

    def test_uint64_sort_padding(self):
        hi = (1 << 64) - 1
        data = np.array([[3, hi], [1, hi - 1], [2, hi]], dtype=np.uint64)
        expected = np.argsort(data, axis=0, kind='stable')
        ordered = np.take_along_axis(data, expected, axis=0)
        x = Tensor(data)
        values, indices = x.sort(dim=0)
        np.testing.assert_array_equal(values.numpy(), ordered)
        np.testing.assert_array_equal(indices.numpy(), expected)
        np.testing.assert_array_equal(x.argsort(dim=0).numpy(), expected)
        values, indices = x.topk(2, dim=0, largest=False)
        np.testing.assert_array_equal(values.numpy(), ordered[:2])
        np.testing.assert_array_equal(indices.numpy(), expected[:2])

    def test_sort_argsort_topk_match_tinygrad_probe(self):
        x = Tensor([[0.1, 0.5, 1.2, 3.4, 2.1], [2.2, 1.9, 0.3, 4.5, 0.8]])
        vals, idx = x.sort(1, False)
        np.testing.assert_allclose(vals.numpy(), [[0.1, 0.5, 1.2, 2.1, 3.4],
                                                  [0.3, 0.8, 1.9, 2.2, 4.5]], rtol=1e-6)
        np.testing.assert_array_equal(idx.numpy(), [[0, 1, 2, 4, 3], [2, 4, 1, 0, 3]])

        vals, idx = x.topk(2, dim=1)
        np.testing.assert_allclose(vals.numpy(), [[3.4, 2.1], [4.5, 2.2]], rtol=1e-6)
        np.testing.assert_array_equal(idx.numpy(), [[3, 4], [3, 0]])

        vals, idx = x.topk(2, dim=1, largest=False)
        np.testing.assert_allclose(vals.numpy(), [[0.1, 0.5], [0.3, 0.8]], rtol=1e-6)
        np.testing.assert_array_equal(idx.numpy(), [[0, 1], [2, 4]])

        t = Tensor([[2, 3, 4, 1], [1, 4, 3, 2]])
        np.testing.assert_array_equal(t.argsort().numpy(), [[3, 0, 1, 2], [0, 3, 2, 1]])

    def test_topk_tie_order_and_errors_match_tinygrad_probe(self):
        tie = Tensor([[1.0, 1.0, 0.0, 1.0]])
        vals, idx = tie.topk(3, dim=1)
        np.testing.assert_allclose(vals.numpy(), [[1.0, 1.0, 1.0]])
        np.testing.assert_array_equal(idx.numpy(), [[0, 1, 3]])
        with pytest.raises(ValueError, match='selected index k=6 is out of range'):
            Tensor([[0.1, 0.2]]).topk(6, dim=1)
        with pytest.raises(NotImplementedError, match='sorted_=False'):
            Tensor([[0.1, 0.2]]).topk(1, dim=1, sorted_=False)



class TestSurfaceOwners:
    def test_weak_value_conversion_and_promotion(self):
        x = Tensor([2.5, -3.5])
        ints = x.cast(dtypes.weakint)
        assert ints.float().tolist() == [2., -3.]
        assert (ints * x).tolist() == [5., 10.5]
        for dt in dtypes.uints:
            assert Tensor(1).minimum(Tensor([2], dtype=dt)).tolist() == [1]
            assert Tensor([dt.max], dtype=dt).minimum(1).tolist() == [1]
        x, y = Tensor(5).reshape(1).pad((1, 1))._broadcasted(0.5)
        assert x._uop.base.dtype is y.dtype is dtypes.weakfloat
        assert x._uop.src[1].dtype is dtypes.weakint
        assert (x + y).tolist() == [0.5, 5.5, 0.5]

    def test_weak_storage_width_and_movement(self):
        x = Tensor(5).reshape(1).expand(2).pad((1, 1)).detach().contiguous_backward()
        assert (x.uop.vmin, x.uop.vmax, x.uop.stage().vmax) == (0, 5, 5)
        assert x.uop.is_virtual and x.numpy().dtype == np.int32
        wide = Tensor(2**40)
        for t in (wide, wide.sum(), wide.clone(), wide.full_like(2**40), Tensor([2**40])):
            assert t.item() == 2**40 and t.commit_dtype() == dtypes.int64
        assert Tensor(2**63+3).item() == 2**63+3
        assert Tensor([1, 0]).sum(keepdim=True).bool().where(2**33, 0).expand(2).tolist() == [2**33]*2
        with pytest.raises(OverflowError): Tensor(2**64).item()
        with pytest.raises(OverflowError): Tensor([2**64])
        with pytest.raises(OverflowError): Tensor.full((2,), -2**63-1)

    @pytest.mark.parametrize('value', [3, 3.5])
    def test_weak_computation_clone_storage(self, value):
        result = (Tensor(value) + value).clone()
        assert result.dtype == (dtypes.int32 if isinstance(value, int) else dtypes.float32)
        assert result.item() == 2 * value

    def test_stack_gradient_order_and_alias_accumulation(self):
        x, y = Tensor([1., 2.]), Tensor([3., 4.])
        stacked = Tensor.stack(x, y, x)
        loss = (stacked * Tensor([[1., 1.], [2., 2.], [3., 3.]])).sum()
        loss.backward()
        np.testing.assert_array_equal(x.grad.numpy(), [4, 4])
        np.testing.assert_array_equal(y.grad.numpy(), [2, 2])

    def test_mixed_division_and_remainders(self):
        x, y = Tensor([-4, 7, 5]), Tensor([2., -3., 8.])
        np.testing.assert_array_equal(x.div(y, rounding_mode='trunc').numpy(), [-2, -2, 0])
        np.testing.assert_array_equal(x.fmod(y).numpy(), [0, 1, 5])
        np.testing.assert_array_equal(x.mod(y).numpy(), [0, -2, 5])

    def test_scalar_logsumexp_axis(self):
        x = Tensor([3.]).reshape(())
        y = x.logsumexp(0)
        y.backward()
        assert y.item() == 3. and x.grad.item() == 1.

    @pytest.mark.parametrize('factory', ['zeros', 'ones', 'full', 'normal', 'kaiming_normal'])
    def test_negative_factory_shape(self, factory):
        with pytest.raises(ValueError):
            if factory == 'full': Tensor.full((-3, 2), 4)
            else: getattr(Tensor, factory)(-3, 2)

    def test_nested_factory_shape_rejects(self):
        with pytest.raises(ValueError):
            Tensor.kaiming_normal((-3, 3), 3)

    def test_uint64_scalar_preserves_all_bits(self):
        x = Tensor(2**64-1, dtype='uint64').div(1, rounding_mode='trunc')
        assert x.item() == 2**64-1
        assert x.full_like(2**64-1).item() == 2**64-1

    @pytest.mark.parametrize('logical', ['never', 'always', 'until_realize'])
    def test_explicit_runtime_and_gradients(self, logical):
        import polygrad as pg
        with pg.Runtime(logical=logical) as rt:
            x = rt.Tensor([[1., 2., 3.], [4., 5., 6.]])
            for result in (x.full_like(2), x.prod(1), x.logsumexp(1), x.logcumsumexp(1),
                           x.normalize(), x.diagonal(), x.unfold(1, 2, 1), x.gelu('none')):
                assert result._ctx == x._ctx
                assert np.isfinite(result.numpy()).all()
            y = x.logsumexp(1).sum()
            y.backward()
            np.testing.assert_allclose(x.grad.numpy(), x.softmax(1).numpy(), rtol=1e-5)

    @pytest.mark.parametrize('dtype', ['int16', 'uint8', 'float16', 'float32'])
    def test_product_empty_and_dtype(self, dtype):
        x = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
        assert x.prod(1).dtype == x.dtype
        np.testing.assert_allclose(x.prod(1).numpy(), [6, 120])
        np.testing.assert_array_equal(Tensor.empty(2, 0, dtype=dtype).prod(1).numpy(), [1, 1])

    def test_shape_and_scan_edges(self):
        np.testing.assert_allclose(Tensor([1000., 1001., 1002.]).logcumsumexp().numpy(), [1000, 1001.313262, 1002.407606], atol=1e-3)
        assert Tensor(7.).logcumsumexp().item() == 7
        assert Tensor.empty(0).diag().shape == (0, 0)
        assert Tensor.empty(2, 0).diagonal().shape == (0,)
        assert Tensor([1., 2.]).unfold(0, 0, 1).shape == (3, 0)
        np.testing.assert_array_equal(Tensor([1., 2., 3., 4.]).pad((-1, 2), mode='circular').numpy(), [2, 3, 4, 2, 3])
        for mode in ('reflect', 'circular'):
            with pytest.raises(ValueError):
                Tensor([1., 2.]).pad((3, 0), mode=mode)

    @pytest.mark.parametrize('name,value', [('zeros_like', 0), ('ones_like', 1), ('full_like', 7)])
    def test_like_factories(self, name, value):
        x = Tensor([[1, 2], [3, 4]], dtype='int16')
        y = getattr(x, name)(value) if name == 'full_like' else getattr(x, name)()
        assert y.dtype == x.dtype and y.shape == x.shape
        np.testing.assert_array_equal(y.numpy(), np.full((2, 2), value))
        assert x.full_like(2, dtype='float32', buffer=False).dtype == dtypes.float32

    def test_normal_factories(self):
        for factory in (lambda: Tensor.normal(4, 3, mean=2, std=0.5),
                        lambda: Tensor.kaiming_normal(4, 3, a=0.2)):
            Tensor.manual_seed(17)
            first = factory().numpy()
            Tensor.manual_seed(17)
            np.testing.assert_array_equal(first, factory().numpy())
        with pytest.raises(ValueError):
            Tensor.normal(2, std=-1)
        assert Tensor.normal(0, 3).shape == (0, 3)

    def test_integer_operations(self):
        x = Tensor([-7, -1, 1, 7])
        np.testing.assert_array_equal((~x).numpy(), [6, 0, -2, -8])
        np.testing.assert_array_equal((x // 3).numpy(), [-3, -1, 0, 2])
        np.testing.assert_array_equal(x.mod(3).numpy(), [2, 2, 1, 1])
        np.testing.assert_array_equal(x.fmod(3).numpy(), [-1, -1, 1, 1])
        np.testing.assert_array_equal(Tensor([0, 255], dtype='uint8').bitwise_not().numpy(), [255, 0])
        np.testing.assert_array_equal(Tensor([True, False]).bitwise_not().numpy(), [False, True])

    def test_reductions(self):
        x = Tensor([[1., 2., 3.], [4., 5., 6.]])
        np.testing.assert_allclose(x.prod(1).numpy(), [6, 120])
        np.testing.assert_array_equal(x.argmin(1).numpy(), [0, 0])
        np.testing.assert_allclose(x.logsumexp(1).numpy(), np.log(np.exp([[1, 2, 3], [4, 5, 6]]).sum(1)), rtol=1e-5)
        np.testing.assert_allclose(x.logcumsumexp(1).numpy(), np.log(np.exp([[1, 2, 3], [4, 5, 6]]).cumsum(1)), rtol=1e-5)
        np.testing.assert_allclose(x.normalize(dim=1).numpy(), np.array([[1, 2, 3], [4, 5, 6]]) / np.sqrt([[14], [77]]), rtol=1e-5)
        np.testing.assert_allclose(x.softmin(1).numpy(), (-x).softmax(1).numpy(), rtol=1e-5)
        std, mean = x.std_mean(1, correction=0)
        np.testing.assert_allclose(std.numpy(), [np.sqrt(2/3)]*2, rtol=1e-5)
        np.testing.assert_allclose(mean.numpy(), [2, 5])
        assert Tensor([], dtype='int16').prod().item() == 1

    @pytest.mark.parametrize('approximate', ['none', 'tanh'])
    def test_gelu_options(self, approximate):
        x = Tensor([-1., 0., 1.])
        y = x.gelu(approximate=approximate)
        y.sum().backward()
        np.testing.assert_allclose(y.numpy(), [-0.158655, 0, 0.841345] if approximate == 'none' else [-0.158808, 0, 0.841192], atol=1e-5)
        assert np.isfinite(x.grad.numpy()).all()
        with pytest.raises(RuntimeError):
            x.gelu(approximate='invalid')

    @pytest.mark.parametrize("smooth", [0.0, 0.2])
    def test_sparse_loss_ignores_negative_one(self, smooth):
        expected = np.log(1 + np.exp(-1) + np.exp(-2)) + smooth
        x = Tensor([[1., 2., 3.], [3., 2., 1.]])
        y = Tensor([2, -1])
        loss = x.sparse_categorical_crossentropy(y, label_smoothing=smooth)
        np.testing.assert_allclose(loss.item(), expected, rtol=1e-5)
        (grad,) = loss.gradient(x)
        row = np.exp([-2., -1., 0.])
        row = row / row.sum() - [smooth / 3, smooth / 3, 1 - 2 * smooth / 3]
        np.testing.assert_allclose(grad.numpy(), [row, [0., 0., 0.]], atol=1e-6)
        bad = Tensor([[1., 2., 3.], [float('nan'), 0., 0.]])
        np.testing.assert_allclose(
            bad.sparse_categorical_crossentropy(y, label_smoothing=smooth, reduction='none').numpy(),
            [expected, 0.], rtol=1e-5,
        )

    def test_sparse_loss_options(self):
        x = Tensor([[1., 2., 3.], [3., 2., 1.]])
        y = Tensor([2, 99])
        loss = x.sparse_categorical_crossentropy(y, ignore_index=99, label_smoothing=0.2, reduction='none')
        np.testing.assert_allclose(loss.numpy(), [0.60760596, 0], rtol=1e-5)
        assert abs(x.sparse_categorical_crossentropy(y, ignore_index=99, label_smoothing=0.2).item() - 0.60760596) < 1e-5
        with pytest.raises(AssertionError):
            x.sparse_categorical_crossentropy(y, label_smoothing=2)

    def test_shape_helpers(self):
        x = Tensor([1., 2., 3.])
        np.testing.assert_array_equal(x.diag().numpy(), np.diag([1, 2, 3]))
        np.testing.assert_array_equal(Tensor([[1, 2, 3], [4, 5, 6]]).diagonal(offset=1).numpy(), [2, 6])
        np.testing.assert_array_equal(x.unfold(0, 2, 1).numpy(), [[1, 2], [2, 3]])
        np.testing.assert_array_equal(x.masked_fill(x > 1, -4).numpy(), [1, -4, -4])
        a, b = Tensor.meshgrid(Tensor([1, 2]), Tensor([3, 4, 5]), indexing='xy')
        np.testing.assert_array_equal(a.numpy(), [[1, 2]]*3)
        np.testing.assert_array_equal(b.numpy(), [[3, 3], [4, 4], [5, 5]])
        with pytest.raises(RuntimeError):
            x.unfold(0, 2, 0)

    def test_movement_admission(self):
        x = Tensor.empty(0, 3)
        assert x.roll(1, 0) is x
        assert Tensor(1).squeeze(0).shape == ()
        a = Tensor([1, 2])
        np.testing.assert_array_equal(Tensor.stack((a, a), dim=1).numpy(), [[1, 1], [2, 2]])

    def test_wide_movement_arguments(self):
        x = Tensor([1., 2., 3.])
        np.testing.assert_array_equal(x.unfold(0, 2, 2**32).numpy(), [[1, 2]])
        for offset in (2**32, -2**32):
            with pytest.raises((ValueError, RuntimeError)):
                x.reshape(1, 3).diagonal(offset=offset)

    @pytest.mark.parametrize('mode,expected', [('circular', [3, 1, 2, 3, 1]), ('reflect', [2, 1, 2, 3, 2]), ('replicate', [1, 1, 2, 3, 3])])
    def test_pad_modes(self, mode, expected):
        x = Tensor([1., 2., 3.])
        np.testing.assert_array_equal(x.pad(padding=(1, 1), mode=mode).numpy(), expected)
        x.pad((1, 1), mode=mode).sum().backward()
        assert x.grad.sum().item() == 5

    def test_circular_crop_before_wrap_core(self):
        from polygrad import _ffi
        import ctypes
        lib = _ffi._lib
        lib.poly_uop_pad_circular.restype = ctypes.c_void_p
        lib.poly_uop_pad_circular.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        x = Tensor([1., 2., 3., 4.])
        pairs = (ctypes.c_int64 * 2)(-1, 2)
        assert lib.poly_uop_pad_circular(x._ctx, x.uop.raw, pairs, 1)


class TestSpatialOwners:
    @pytest.mark.parametrize('logical', ['never', 'always'])
    def test_spatial_explicit_runtime_ownership(self, logical):
        runtime = Runtime(logical=logical)
        try:
            T = runtime.Tensor
            x = T([[[[1., 2.], [3., 4.]]]])
            state = T.invalids(4, dtype='float32')
            assert state._ctx == x._ctx == runtime._ctx
            results = [x.avg_pool2d(), x.interpolate((3, 3)),
                       x.conv_transpose2d(T([[[[1.]]]]))]
            maximum, index = x.max_pool2d(return_indices=True)
            results.extend([maximum, index, maximum.max_unpool2d(index)])
            for result in results:
                assert result._ctx == runtime._ctx
                assert (result.uop_logical is not None) == (logical == 'always')
            state[:] = 2
            np.testing.assert_array_equal(state.numpy(), [2] * 4)
        finally:
            runtime.dispose()

    def test_interpolate_empty_and_aligned_singleton(self):
        # Upstream #17790 clamps the aligned denominator; zero output stays empty.
        x = Tensor([1., 3., 7.])
        assert x.interpolate((1,), align_corners=True).item() == 1.
        for align in (False, True):
            out = x.interpolate((0,), align_corners=align)
            assert out.shape == (0,)
            assert out.tolist() == []

    def test_pool_zero_stride_rejects_without_process_signal(self):
        probe = 'from polygrad import Tensor\ntry: Tensor.empty(3)._pool((2,), stride=0)\nexcept (RuntimeError, ZeroDivisionError): pass\nelse: raise AssertionError("zero stride accepted")'
        result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True)
        assert result.returncode == 0, (result.returncode, result.stderr)

    @pytest.mark.parametrize('ceil', [False, True])
    @pytest.mark.parametrize('include', [False, True])
    def test_average_pool_padding_and_gradient(self, ceil, include):
        x = Tensor(np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3))
        y = x.avg_pool2d((2, 2), stride=2, padding=(1, 0, 0, 1),
                         ceil_mode=ceil, count_include_pad=include)
        y.sum().backward()
        expected = [1.25, 4, 1.75, 4.25] if include else [2.5, 4, 7, 8.5]
        grad = [0.25] * 9 if include else [0.5, 0.25, 0.25, 0.5, 0.25, 0.25, 1, 0.5, 0.5]
        np.testing.assert_allclose(y.numpy().ravel(), expected)
        np.testing.assert_allclose(x.grad.numpy().ravel(), grad)

    def test_pool_ceil_window_and_indices(self):
        x = Tensor(np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3))
        np.testing.assert_allclose(x.avg_pool2d(ceil_mode=True).numpy().ravel(), [3, 4.5, 7.5, 9])
        values, indices = x.max_pool2d(ceil_mode=True, return_indices=True)
        np.testing.assert_array_equal(values.numpy().ravel(), [5, 6, 8, 9])
        np.testing.assert_array_equal(indices.numpy().ravel(), [4, 5, 7, 8])
        tied = Tensor([[[[2., 2.], [2., 2.]]]])
        values, indices = tied.max_pool2d(return_indices=True)
        assert indices.item() == 0
        values.sum().backward()
        np.testing.assert_array_equal(tied.grad.numpy().ravel(), [0.25] * 4)

    @pytest.mark.parametrize('mode,align,expected,grad', [
        ('linear', False, [1, 1.8, 3, 5.4, 7], [1.6, 1.8, 1.6]),
        ('linear', True, [1, 2, 3, 5, 7], [1.5, 2, 1.5]),
        ('nearest', False, [1, 1, 3, 3, 7], [2, 2, 1]),
        ('nearest-exact', False, [1, 1, 3, 7, 7], [2, 1, 2]),
    ])
    def test_interpolation_values_and_gradients(self, mode, align, expected, grad):
        x = Tensor([[[1., 3., 7.]]])
        y = x.interpolate((5,), mode=mode, align_corners=align)
        y.sum().backward()
        np.testing.assert_allclose(y.numpy().ravel(), expected, rtol=1e-6)
        np.testing.assert_allclose(x.grad.numpy().ravel(), grad, rtol=1e-6)

    def test_transpose_convolution_groups_stride_dilation_and_gradient(self):
        x = Tensor([[[1., 2., 3.], [4., 5., 6.]]])
        w = Tensor([[[1., 2.]], [[3., 4.]]])
        y = x.conv_transpose2d(w, groups=2, stride=2, dilation=2, padding=1, output_padding=1)
        y.sum().backward()
        np.testing.assert_allclose(y.numpy(), [[[0, 4, 0, 7, 0, 6], [0, 31, 0, 38, 0, 24]]])
        np.testing.assert_allclose(x.grad.numpy(), [[[2, 3, 3], [4, 7, 7]]])

    def test_invalid_storage_disjoint_writes(self):
        x = Tensor.invalids(6, dtype='int32').realize()
        x[1:3], x[4:5] = 7, 9
        np.testing.assert_array_equal(x[1:3].numpy(), [7, 7])
        np.testing.assert_array_equal(x[4:5].numpy(), [9])
        # Unwritten anonymous bytes have no defined value and must not be read.

    def test_max_unpool_preserves_negative_infinity(self):
        x = Tensor([[[[-float('inf'), 2.], [3., 4.]]]])
        indices = Tensor([[[[0, 1], [2, 3]]]], dtype='int32')
        y = x.max_unpool2d(indices, kernel_size=(1, 1))
        np.testing.assert_array_equal(y.numpy(), x.numpy())
        pooled, idx = Tensor([[[[1., 2.], [3., 4.]]]]).max_pool2d(return_indices=True)
        np.testing.assert_array_equal(pooled.max_unpool2d(idx).numpy().ravel(), [0, 0, 0, 4])
        assert pooled.max_unpool2d(idx, output_size=(1, 1, 3, 3)).shape == (1, 1, 3, 3)

    def test_spatial_argument_admission(self):
        x = Tensor.ones(1, 1, 3, 3)
        with pytest.raises((ValueError, RuntimeError)):
            x.avg_pool2d(padding=(1, 1, 1))
        with pytest.raises(AssertionError):
            x.interpolate((2, 2), mode='cubic')
        with pytest.raises(AssertionError):
            x.interpolate((2, 2), mode='nearest', align_corners=True)
        with pytest.raises(AssertionError, match='stride/dilation mismatch'):
            x.avg_pool2d(stride=(1,))
        with pytest.raises(AssertionError, match='stride/dilation mismatch'):
            x.max_pool2d(dilation=(1,))

    def test_transpose_convolution_dimension_array_admission(self):
        x, w = Tensor.ones(1, 1, 3, 3), Tensor.ones(1, 1, 2, 2)
        with pytest.raises(AssertionError, match='stride/dilation mismatch'):
            x.conv_transpose2d(w, dilation=(1,))
        with pytest.raises(ValueError, match='stride'):
            x.conv_transpose2d(w, stride=(2,))
        with pytest.raises(ValueError, match='output_padding'):
            x.conv_transpose2d(w, output_padding=())
        # The pin ignores non-inserting stride lengths and extra output padding;
        # a short output-padding tuple still follows resolve_pool_pads.
        assert x.conv_transpose2d(w, stride=()).shape == (1, 1, 4, 4)
        assert x.conv_transpose2d(w, output_padding=(1,)).shape == (1, 1, 4, 6)
        assert x.conv_transpose2d(w, output_padding=(1, 1, 1)).shape == (1, 1, 5, 5)


class TestIndexedOwners:
    @pytest.mark.parametrize('device', ['cpu', 'interp'])
    @pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
    @pytest.mark.parametrize('dtype', [dtypes.float32, dtypes.int32])
    @pytest.mark.parametrize('order', ['wvz', 'wzv', 'vwz', 'vzw', 'zwv', 'zvw'])
    def test_chained_assignment_read_order(self, device, logical, dtype, order):
        expected = {"w": [16], "v": [16, 22], "z": [16, 22, 3, 4]}
        with Runtime(device=device, logical=logical) as rt:
            z, x = rt.Tensor([1, 2, 3, 4], dtype=dtype), rt.Tensor([10, 20], dtype=dtype)
            v = z[:2]
            v += x
            w = v[:1]
            w += 5
            tensors = {'z': z, 'v': v, 'w': w}
            # Snapshot each read immediately: later writes may change shared storage.
            actual = {name: tensors[name].numpy().tolist() for name in order}
            assert actual == expected

    @pytest.mark.parametrize('device', ['cpu', 'interp'])
    @pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
    @pytest.mark.parametrize('explicit', [False, True])
    @pytest.mark.parametrize('op', ['add', 'sub', 'mul', 'div'])
    def test_slice_inplace_preserves_assignment_and_gradients(self, device, logical, explicit, op):
        rt = Runtime(device=device, logical=logical) if explicit else None
        try:
            cls = rt.Tensor if rt else Tensor
            z = cls([1., 2., 3., 4.], device=device, logical=logical)
            x = cls([10., 20.], device=device, logical=logical)
            if op == 'add': z[:2] += x
            elif op == 'sub': z[:2] -= x
            elif op == 'mul': z[:2] *= x
            else: z[:2] /= x
            z.sum().backward()
            expected = {'add': [11, 22], 'sub': [-9, -18], 'mul': [10, 40], 'div': [.1, .1]}
            grads = {'add': [1, 1], 'sub': [-1, -1], 'mul': [1, 2], 'div': [-.01, -.005]}
            np.testing.assert_allclose(z.numpy(), expected[op] + [3, 4], rtol=1e-6)
            np.testing.assert_array_equal(z.grad.numpy(), np.ones(4))
            np.testing.assert_allclose(x.grad.numpy(), grads[op], rtol=1e-6)
        finally:
            if rt: rt.dispose()

    @pytest.mark.parametrize('device', ['cpu', 'interp'])
    @pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
    @pytest.mark.parametrize('forward_first', [False, True])
    def test_slice_inplace_realized_backward_ordering(self, device, logical, forward_first):
        with Runtime(device=device, logical=logical) as rt:
            z, x = rt.Tensor([1., 2., 3., 4.]).realize(), rt.Tensor([10., 20.])
            z[:2] += x
            # Upstream partial-store gradients preserve the pending write.
            # Once realized, z is a leaf and x is no longer reachable.
            if forward_first:
                np.testing.assert_array_equal(z.numpy(), [11, 22, 3, 4])
            z.sum().backward()
            np.testing.assert_array_equal(z.grad.numpy(), np.ones(4))
            if forward_first:
                assert x.grad is None
            else:
                np.testing.assert_array_equal(x.grad.numpy(), [1, 1])
                np.testing.assert_array_equal(z.numpy(), [11, 22, 3, 4])

    @pytest.mark.parametrize('mode', ['plain', 'nested', 'reshape'])
    def test_realize_typed_storage_view_keeps_original_root(self, mode):
        with Runtime(device='cpu') as rt:
            source = rt.Tensor(list(range(100)), dtype='uint8').realize()
            if mode == 'nested':
                view = source[20:40][6:10].bitcast('uint16')
                expected = [6938, 7452]
            elif mode == 'reshape':
                view = source.reshape(10, 10)[2:3, 2:6].bitcast('uint16')
                expected = [[5910, 6424]]
            else:
                view = source[26:30].bitcast('uint16')
                expected = [6938, 7452]
            root = view.uop_physical.raw
            view.realize()
            assert root == view.uop_physical.raw
            np.testing.assert_array_equal(view.numpy(), expected)

    def test_realize_rejects_foreign_runtime_before_mutation(self):
        with Runtime(device='interp') as rt, Runtime(device='interp') as other:
            x, y = rt.Tensor([1., 2.]), other.Tensor([3., 4.])
            with pytest.raises(ValueError, match='another Runtime'):
                x.realize(y)
            np.testing.assert_array_equal(x.numpy(), [1., 2.])
            np.testing.assert_array_equal(y.numpy(), [3., 4.])

    @pytest.mark.parametrize('device', ['cpu', 'interp'])
    @pytest.mark.parametrize('operation', ['assign', 'triu', 'tril', 'gather', 'scatter', 'scatter_reduce', 'cross_entropy'])
    def test_runtime_temporaries_preserve_owner(self, device, operation):
        with Runtime(device=device) as rt:
            if operation == 'assign':
                result = rt.Tensor([1., 2.]).realize().assign([3., 4.])
                expected = [3., 4.]
            elif operation in ('triu', 'tril'):
                values = np.arange(6, dtype=np.float32).reshape(2, 3)
                result = getattr(rt.Tensor(values), operation)()
                expected = getattr(np, operation)(values)
            elif operation == 'gather':
                result = rt.Tensor([1., 2., 3.]).gather(0, [2, 0])
                expected = [3., 1.]
            elif operation == 'scatter':
                result = rt.Tensor([1., 2., 3.]).scatter(0, [0, 2], 5.)
                expected = [5., 2., 5.]
            elif operation == 'scatter_reduce':
                result = rt.Tensor([1., 2., 3.]).scatter_reduce(0, [0, 2], [5., 7.], 'sum')
                expected = [6., 2., 10.]
            else:
                result = rt.Tensor([[0., 0.], [0., 0.]]).cross_entropy([0, 1])
                expected = np.log(2.)
            assert result._ctx == rt._ctx
            np.testing.assert_allclose(result.numpy(), expected, rtol=1e-6)

    @pytest.mark.parametrize('device', ['cpu', 'interp'])
    @pytest.mark.parametrize('realized', [False, True])
    def test_assign_rejects_foreign_runtime_without_mutation(self, device, realized):
        with Runtime(device=device) as left, Runtime(device=device) as right:
            target, source = left.Tensor([1., 2.]), right.Tensor([3., 4.])
            if realized:
                target.realize()
            root = target.uop_physical.raw
            with pytest.raises(ValueError, match='another Runtime'):
                target.assign(source)
            assert target.uop_physical.raw == root
            np.testing.assert_array_equal(target.numpy(), [1., 2.])
            np.testing.assert_array_equal(source.numpy(), [3., 4.])
            target.assign([5., 6.])
            np.testing.assert_array_equal(target.numpy(), [5., 6.])

    @pytest.mark.parametrize('logical', ['never', 'always'])
    def test_index_temporaries_use_explicit_runtime(self, logical):
        with Runtime(device='interp', logical=logical) as runtime:
            x = runtime.Tensor([0., 1., 2.])
            np.testing.assert_array_equal(x[[2, 0]].numpy(), [2, 0])
            x[1] = 5.
            x[[0, 2]] = [7., 9.]
            np.testing.assert_array_equal(x.numpy(), [7, 5, 9])

    def test_mixed_boolean_integer_list_indices(self):
        x = Tensor.arange(6).reshape(3, 2)
        np.testing.assert_array_equal(x[[True, False, 2]].numpy(), [[2, 3], [0, 1], [4, 5]])
        with pytest.raises(IndexError, match='non-int'):
            x[[True, False]]

    def test_detached_write_updates_base(self):
        x = Tensor.zeros(4).realize()
        x.detach()[1] = 5.
        np.testing.assert_array_equal(x.numpy(), [0, 5, 0, 0])

    def test_noop_index_preserves_object(self):
        x = Tensor.arange(4)
        assert x[()] is x
        assert x[:] is x

    def test_index_broadcast_error_is_not_value_error(self):
        x = Tensor.zeros(3, 4)
        with pytest.raises(IndexError):
            x[[0, 1], [0, 1, 2]] = 1.
        np.testing.assert_array_equal(x.numpy(), np.zeros((3, 4)))

    def test_paired_advanced_indices(self):
        x = Tensor.arange(12).reshape(3, 4)
        np.testing.assert_array_equal(x[Tensor([0, 2]), Tensor([1, 3])].numpy(), [1, 11])

    def test_separated_broadcast_indices(self):
        x = Tensor.arange(24).reshape(2, 3, 4)
        a, b = Tensor([[0], [1]]), Tensor([[0, 2]])
        out = x[a, :, b]
        assert out.shape == (2, 2, 3)
        np.testing.assert_array_equal(out.numpy(), [[[0, 4, 8], [2, 6, 10]], [[12, 16, 20], [14, 18, 22]]])

    def test_scalar_tensor_and_list_indices(self):
        x = Tensor.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(x[Tensor(1)].numpy(), [3, 4, 5])
        np.testing.assert_array_equal(x[[1, -2]].numpy(), [[3, 4, 5], [0, 1, 2]])

    @pytest.mark.parametrize('realized', [False, True])
    def test_strided_setitem(self, realized):
        x = Tensor.arange(8).cast('float32')
        if realized:
            x.realize()
        x[1:7:2] = Tensor([10., 20., 30.])
        np.testing.assert_array_equal(x.numpy(), [0, 10, 2, 20, 4, 30, 6, 7])

    @pytest.mark.parametrize('logical', ['always', 'until_realize', 'never'])
    @pytest.mark.parametrize('row_first', [False, True])
    def test_setitem_uses_pending_random_draw(self, logical, row_first):
        with Runtime(device='CPU', logical=logical) as rt:
            z, row = rt.Tensor.rand(8, 8), rt.Tensor.rand(8)
            z[:3] = row
            (row if row_first else z).realize()
            rt.Tensor.rand(8).realize()
            np.testing.assert_array_equal(z.numpy()[:3], np.broadcast_to(row.numpy(), (3, 8)))

    @pytest.mark.parametrize('partial', [False, True])
    def test_setitem_consumes_written_row_once(self, partial):
        row, z = Tensor([1., 2., 3., 4.]).realize(), Tensor.ones(3, 4)
        if partial:
            row[1:3] = Tensor([5., 6.])
        else:
            row.assign(row + 1)
        z[:2] = row
        row.realize()
        expected = [1., 5., 6., 4.] if partial else [2., 3., 4., 5.]
        np.testing.assert_array_equal(z.numpy(), [expected, expected, [1.] * 4])
        np.testing.assert_array_equal(row.numpy(), expected)

    def test_setitem_preserves_pending_row_gradient(self):
        data = Tensor([1., 2., 3., 4.]).realize()
        z, row = Tensor.ones(3, 4), data * 2
        row.assign(row + 1)
        z[:2] = row
        dr, dx = z.sum().gradient(row, data)
        np.testing.assert_array_equal(dr.numpy(), [2.] * 4)
        np.testing.assert_array_equal(dx.numpy(), [4.] * 4)
        np.testing.assert_array_equal(z.numpy(), [[3., 5., 7., 9.]] * 2 + [[1.] * 4])

    def test_setitem_fuses_unstored_row(self):
        with Runtime(device='CPU') as rt:
            data = rt.Tensor([1., 2., 3., 4.]).realize()
            z = rt.Tensor(np.ones((3, 4), np.float32)).realize() * 2
            z[:2] = data * 2 + 1
            before = rt.GlobalCounters.kernel_count
            z.realize()
            assert rt.GlobalCounters.kernel_count - before == 1
            np.testing.assert_array_equal(z.numpy(), [[3., 5., 7., 9.]] * 2 + [[2.] * 4])

    def test_advanced_setitem_last_duplicate_wins(self):
        x = Tensor([0., 1., 2., 3.])
        x[Tensor([1, 1, 3])] = Tensor([7., 8., 9.])
        np.testing.assert_array_equal(x.numpy(), [0, 8, 2, 9])

    def test_setitem_preserves_other_users_of_pending_storage(self):
        x = Tensor.empty(4) + 1
        other = x * 2
        before = x.uop
        with pytest.raises(RuntimeError, match='other uses'):
            x[0] = 5.
        assert x.uop == before and before in other.uop.toposort()

    def test_setitem_rejects_other_live_uses(self):
        x = Tensor([1., 2.])
        other = x + 1
        with pytest.raises(RuntimeError, match='other uses'):
            x[0] = 4.
        np.testing.assert_array_equal(other.numpy(), [2, 3])

    def test_grad_assignment_accumulation_and_reset(self):
        x = Tensor([1., 2.])
        g = Tensor([10., 20.])
        x.grad = g
        assert x.grad is g
        (x * x).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), [12, 24])
        x.grad = None
        (x * 3).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), [3, 3])

    @pytest.mark.parametrize('reduction', ['none', 'sum', 'mean'])
    def test_binary_crossentropy_reduction(self, reduction):
        x, y = Tensor([.2, .7]), Tensor([0., 1.])
        out = x.binary_crossentropy(y, reduction=reduction)
        expected = -np.log(np.array([.8, .7], dtype=np.float32))
        np.testing.assert_allclose(out.numpy(), expected if reduction == 'none' else getattr(expected, reduction)(), rtol=1e-6)
        out.sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), np.array([1/.8, -1/.7])/(2 if reduction == 'mean' else 1), rtol=1e-6)


class TestPointwiseOwners:
    @pytest.mark.parametrize('op', [
        'log10', 'atanh', 'asinh', 'acosh', 'asin', 'acos', 'atan',
        'celu', 'selu', 'logsigmoid', 'sinh', 'cosh', 'erf', 'softsign',
    ])
    def test_pointwise_owners_values_and_gradients(self, op):
        data = np.array([1.2, 1.5, 2.0] if op == 'acosh' else [0.15, 0.4, 0.7], dtype=np.float32)
        reference = {
            'log10': (np.log10, lambda x: 1 / (x * np.log(10))),
            'atanh': (np.arctanh, lambda x: 1 / (1-x*x)),
            'asinh': (np.arcsinh, lambda x: 1 / np.sqrt(1+x*x)),
            'acosh': (np.arccosh, lambda x: 1 / np.sqrt(x*x-1)),
            'asin': (np.arcsin, lambda x: 1 / np.sqrt(1-x*x)),
            'acos': (np.arccos, lambda x: -1 / np.sqrt(1-x*x)),
            'atan': (np.arctan, lambda x: 1 / (1+x*x)),
            'celu': (lambda x: x, lambda x: np.ones_like(x)),
            'selu': (lambda x: 1.0507*x, lambda x: np.full_like(x, 1.0507)),
            'logsigmoid': (lambda x: -np.logaddexp(0, -x), lambda x: 1 / (1+np.exp(x))),
            'sinh': (np.sinh, np.cosh), 'cosh': (np.cosh, np.sinh),
            'erf': (np.vectorize(math.erf), lambda x: 2/np.sqrt(np.pi)*np.exp(-x*x)),
            'softsign': (lambda x: x/(1+abs(x)), lambda x: 1/(1+abs(x))**2),
        }
        x = Tensor(data)
        out = getattr(x, op)()
        assert out.shape == x.shape and out.dtype is dtypes.float32
        expected, derivative = reference[op]
        np.testing.assert_allclose(out.numpy(), expected(data), atol=3e-6, rtol=3e-6)
        # Compare away from cusps; asin/erf use the pinned polynomial approximations.
        out.sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), derivative(data), atol=3e-5, rtol=3e-5)

    def test_pointwise_owners_parameterized_activations(self):
        x = Tensor([-2., -0.5, 0., 2.])
        data = x.numpy()
        np.testing.assert_allclose(x.celu(2).numpy(), np.maximum(data, 0)+np.minimum(2*np.expm1(data/2), 0), atol=2e-6)
        np.testing.assert_allclose(x.selu(2, 3).numpy(), 3*np.where(data >= 0, data, 2*np.expm1(data)), atol=2e-6)

    def test_pointwise_owners_finite_and_close(self):
        a = Tensor([1., 2., float('inf'), -float('inf'), float('nan')])
        b = Tensor([1.000005, 2.1, float('inf'), float('inf'), float('nan')])
        np.testing.assert_array_equal(a.isfinite().numpy(), [1, 1, 0, 0, 0])
        for equal_nan in (False, True):
            np.testing.assert_array_equal(a.isclose(b, equal_nan=equal_nan).numpy(), [1, 0, 1, 0, equal_nan])
        np.testing.assert_array_equal(Tensor([[1., 2.], [3., 4.]]).isclose(2, atol=1, rtol=0).numpy(), [[1, 1], [1, 0]])

    def test_pointwise_owners_copysign_and_lerp(self):
        x = Tensor([2., -3., 4., -5.])
        y = Tensor([-0., 0., -1., 1.])
        np.testing.assert_array_equal(x.copysign(y).numpy(), [-2., 3., -4., 5.])
        np.testing.assert_allclose(x.lerp(y, 0.25).numpy(), [1.5, -2.25, 2.75, -3.5])
        start = Tensor([250, 10], dtype='uint8')
        end = Tensor([10, 250], dtype='uint8')
        # Tensor weight takes the pin's int8-difference fixed-point path.
        np.testing.assert_array_equal(start.lerp(end, Tensor([0.5, 0.5])).numpy(), [2, 2])
        # Upstream unsigned arithmetic wraps the uint8 difference before casting.
        expected = [258, 130]
        np.testing.assert_array_equal(start.lerp(end, 0.5).numpy(), expected)

    @pytest.mark.parametrize('reduction', ['none', 'sum', 'mean'])
    def test_pointwise_owners_losses(self, reduction):
        data = np.array([[-2., 0., 2.], [1., -1., 0.5]], dtype=np.float32)
        labels = np.array([[0., 1., 1.], [1., 0., 1.]], dtype=np.float32)
        pw = np.array([2., 3., 4.], dtype=np.float32)
        x, y, w = Tensor(data), Tensor(labels), Tensor(pw)
        element = pw*labels*np.logaddexp(0, -data)+(1-labels)*np.logaddexp(0, data)
        wanted = element if reduction == 'none' else getattr(element, reduction)()
        out = x.binary_crossentropy_logits(y, reduction=reduction, pos_weight=w)
        np.testing.assert_allclose(out.numpy(), wanted, atol=2e-6, rtol=2e-6)
        out.sum().backward()
        grad = (1-labels)/(1+np.exp(-data))-pw*labels/(1+np.exp(data))
        np.testing.assert_allclose(x.grad.numpy(), grad/(data.size if reduction == 'mean' else 1), atol=3e-6)
        scores, target, weights = Tensor(data), Tensor([2, 1], dtype='int32'), Tensor([1., 2., 3.])
        loss = scores.nll_loss(target, weight=weights, ignore_index=1, reduction=reduction)
        np.testing.assert_allclose(loss.numpy(), [-6, 0] if reduction == 'none' else -2 if reduction == 'mean' else -6, atol=2e-6)
        loss.sum().backward()
        np.testing.assert_allclose(scores.grad.numpy(), [[0, 0, -1 if reduction == 'mean' else -3], [0, 0, 0]], atol=2e-6)

    def test_pointwise_owners_loss_admission(self):
        x, y = Tensor([[1., 2.]]), Tensor([0], dtype='int32')
        for op, target in [('nll_loss', y), ('binary_crossentropy_logits', x)]:
            with pytest.raises(ValueError, match='reduction'):
                getattr(x, op)(target, reduction='typo')
        np.testing.assert_allclose(x.nll_loss(y).numpy(), -1)
        with pytest.raises((ValueError, RuntimeError)):
            x.nll_loss(Tensor([[0]], dtype='int32'))

    def test_pointwise_owners_nll_spatial_and_empty(self):
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
        target = np.array([[[0, 1], [2, 0]], [[2, 1], [0, 2]]], dtype=np.int32)
        expected = -np.take_along_axis(data, target[:, None], axis=1).squeeze(1)
        x, y = Tensor(data), Tensor(target)
        np.testing.assert_array_equal(x.nll_loss(y, reduction='none').numpy(), expected)
        np.testing.assert_allclose(x.nll_loss(y).numpy(), expected.mean())
        empty = Tensor.empty(0, 3).nll_loss(Tensor.empty(0, dtype='int32'), reduction='none')
        assert empty.shape == (0,)

class TestMatmulAndLoss:
    def test_linear_vector_and_matrix_match_pinned_semantics(self):
        x = Tensor(np.arange(16, dtype=np.float32).reshape(2, 2, 4) / 7)
        vector = x.linear(
            Tensor([1.0, 2.0, 3.0, 4.0]),
            Tensor([0.5, 1.0, 1.5, 2.0]),
        )
        matrix_weight = Tensor(np.arange(12, dtype=np.float32).reshape(4, 3) / 11)
        matrix = x.linear(matrix_weight, Tensor([0.25, -0.5, 0.75]))

        # Pinned mixin/__init__.py:1335-1350: vector weights multiply;
        # matrix weights are already (in,out) and pass directly to dot.
        assert vector.shape == (2, 2, 4)
        assert matrix.shape == (2, 2, 3)
        np.testing.assert_allclose(
            vector.numpy(),
            np.arange(16, dtype=np.float32).reshape(2, 2, 4) / 7 *
            np.array([1, 2, 3, 4], dtype=np.float32) +
            np.array([0.5, 1, 1.5, 2], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            matrix.numpy(),
            np.matmul(
                np.arange(16, dtype=np.float32).reshape(2, 2, 4) / 7,
                np.arange(12, dtype=np.float32).reshape(4, 3) / 11,
            ) + np.array([0.25, -0.5, 0.75], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_attention_primitives_match_pinned_compositions(self):
        x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        repeated = x.repeat_interleave(2, dim=1)
        expected_repeat = x.reshape(2, 2, 1).expand(2, 2, 2).reshape(2, 4)
        assert repeated.uop.raw == expected_repeat.uop.raw
        np.testing.assert_array_equal(repeated.numpy(), [[1, 1, 2, 2], [3, 3, 4, 4]])

        assert x.dropout(0.25) is x
        with pytest.raises(ValueError, match='out of range'):
            x.dropout(1.1)
        Tensor.manual_seed(11)
        with Context(TRAINING=1):
            dropped = x.dropout(0.25)
        Tensor.manual_seed(11)
        with Context(TRAINING=1):
            expected_dropout = (
                (Tensor.rand_like(x, dtype=dtypes.default_float, contiguous=False) >= 0.25)
                .contiguous().where(x, 0) / 0.75
            )

        def op_counts(root):
            seen, stack, counts = set(), [root], {}
            while stack:
                node = stack.pop()
                if node.raw in seen:
                    continue
                seen.add(node.raw)
                counts[node.op_name] = counts.get(node.op_name, 0) + 1
                stack.extend(node.src)
            return counts

        assert op_counts(dropped.uop) == op_counts(expected_dropout.uop)
        np.testing.assert_array_equal(dropped.numpy(), expected_dropout.numpy())

        q = Tensor(np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3) / 13)
        k = Tensor((np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3) - 4) / 11)
        v = Tensor((np.arange(16, dtype=np.float32).reshape(1, 2, 2, 4) + 1) / 17)
        causal = q.scaled_dot_product_attention(k, v, is_causal=True)
        qk = q.matmul(k.transpose(-2, -1), dtype=dtypes.float32) / math.sqrt(3)
        # Typed const_like, not a CAST of an expanded float constant.
        mask = qk.cast(dtypes.bool).const_like(True).tril().where(0, -float('inf'))
        expected_causal = (qk + mask).cast(q.dtype).softmax(-1) @ v
        assert causal.uop.raw == expected_causal.uop.raw
        np.testing.assert_allclose(causal.numpy(), expected_causal.numpy(), rtol=1e-6, atol=1e-6)

        qg = Tensor(np.arange(24, dtype=np.float32).reshape(1, 4, 2, 3) / 19)
        gqa = qg.scaled_dot_product_attention(k, v, enable_gqa=True)
        repeated_k = k.repeat_interleave(2, dim=-3)
        repeated_v = v.repeat_interleave(2, dim=-3)
        expected_gqa = (
            qg.matmul(repeated_k.transpose(-2, -1), dtype=dtypes.float32) /
            math.sqrt(3)
        ).cast(qg.dtype).softmax(-1) @ repeated_v
        assert gqa.shape == (1, 4, 2, 4)
        assert gqa.uop.raw == expected_gqa.uop.raw
        np.testing.assert_allclose(gqa.numpy(), expected_gqa.numpy(), rtol=1e-6, atol=1e-6)

    def test_permute_keyword_negative_validation_and_identity(self):
        x = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        keyword = x.permute(order=(0, 2, 1))
        negative = x.permute(0, -1, 1)
        assert keyword.uop.raw == negative.uop.raw
        assert keyword.uop.arg is None
        assert keyword.uop.src[1].as_shape == keyword.uop.marg == (0, 2, 1)
        assert x.reshape(2, 12).uop.marg == (2, 12)
        assert x[:, 1:, :].uop.marg == ((0, 2), (1, 2), (0, 4))
        with pytest.raises(RuntimeError, match='not a MovementOp'):
            _ = (x + 1).uop.marg
        assert keyword.shape == (2, 4, 3)
        assert x.permute(0, 1, 2) is x
        with pytest.raises(RuntimeError, match='not a valid permutation'):
            x.permute(0, 0, 1)

    def test_conv2d_stride_padding_matches_reference(self):
        x = np.arange(1 * 2 * 4 * 5, dtype=np.float32).reshape(1, 2, 4, 5) / 7
        w = (np.arange(3 * 2 * 2 * 3, dtype=np.float32).reshape(3, 2, 2, 3) - 5) / 11
        b = np.array([0.5, -1.0, 2.0], dtype=np.float32)

        out = np.zeros((1, 3, 6, 2), dtype=np.float32)
        for oc in range(3):
            for oy in range(6):
                for ox in range(2):
                    acc = b[oc]
                    for ic in range(2):
                        for ky in range(2):
                            for kx in range(3):
                                iy = oy + ky - 2
                                ix = ox * 2 + kx - 1
                                if 0 <= iy < 4 and 0 <= ix < 5:
                                    acc += x[0, ic, iy, ix] * w[oc, ic, ky, kx]
                    out[0, oc, oy, ox] = acc
        np.testing.assert_allclose(
            Tensor(x).conv2d(Tensor(w), Tensor(b), stride=(1, 2), padding=(1, 0, 2, 1)).numpy(),
            out,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_conv2d_dtype_promotion_and_accumulation_match_pinned(self):
        x = Tensor(np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3) / 7).cast(dtypes.float16).realize()
        weights = np.asarray([[[[0.25, -0.5], [0.75, 0.125]]]], dtype=np.float32)
        w_half = Tensor(weights.astype(np.float16)).realize()
        w_float = Tensor(weights).realize()
        b_half = Tensor(np.asarray([0.0625], dtype=np.float16)).realize()
        b_float = Tensor(np.asarray([0.0625], dtype=np.float32)).realize()

        mixed = x.conv2d(w_float, b_float)
        half_default = x.conv2d(w_half, b_half)
        half_explicit = x.conv2d(w_half, b_half, dtype=dtypes.float32)
        half_float_bias = x.conv2d(w_half, b_float)
        assert [mixed.dtype, half_default.dtype, half_explicit.dtype, half_float_bias.dtype] == [
            dtypes.float32, dtypes.float16, dtypes.float32, dtypes.float32,
        ]
        expected_float = [[[[0.38385009765625, 0.47314453125],
                            [0.65167236328125, 0.740966796875]]]]
        expected_half = [[[[0.3837890625, 0.47314453125],
                           [0.65185546875, 0.7412109375]]]]
        expected_half_float = expected_float
        if x.device in ('X86', 'CUDA'):
            # Both round the half products before float32 accumulation.
            expected_half = [[[[0.3837890625, 0.47314453125],
                               [0.6513671875, 0.7412109375]]]]
            expected_half_float = [[[[0.3837890625, 0.47314453125],
                                     [0.65155029296875, 0.740966796875]]]]
        np.testing.assert_array_equal(mixed.numpy(), expected_float)
        np.testing.assert_array_equal(half_default.numpy(), expected_half)
        np.testing.assert_array_equal(half_explicit.numpy(), expected_half_float)
        # Upstream #18294 preserves the half result before float-bias promotion.
        # The bias is exactly representable, so these values match half + half.
        np.testing.assert_array_equal(half_float_bias.numpy(), expected_half)

        for case_index, (result, expected_casts) in enumerate((
            (mixed, 1), (half_default, 2), (half_explicit, 2), (half_float_bias, 3),
        )):
            topo, seen = [], set()
            def visit(uop):
                if uop.raw in seen:
                    return
                seen.add(uop.raw)
                for child in uop.src:
                    visit(child)
                topo.append(uop)
            visit(result.uop)
            assert sum(u.op_name == 'CAST' for u in topo) == expected_casts
            assert sum(u.op_name == 'MUL' for u in topo) == 1
            assert sum(u.op_name == 'REDUCE' for u in topo) == 1
            assert sum(u.op_name == 'ADD' for u in topo) == 1
            assert all(u.dtype == dtypes.float32 for u in topo if u.op_name == 'REDUCE')
            assert all(
                u.dtype == (dtypes.float32 if case_index == 0 else dtypes.float16)
                for u in topo if u.op_name == 'MUL'
            )

    def test_conv2d_padded_3x3_4x4_devectorize_regression(self):
        # tinygrad: arange(16).reshape(1,1,4,4).conv2d(ones(1,1,3,3), padding=1)
        # This crosses the 128-lane late-devectorize threshold.
        padded = Tensor(np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)).conv2d(
            Tensor(np.ones((1, 1, 3, 3), dtype=np.float32)),
            padding=1,
        )
        np.testing.assert_allclose(
            padded.numpy(),
            [[[[10, 18, 24, 18], [27, 45, 54, 39], [51, 81, 90, 63], [42, 66, 72, 50]]]],
            rtol=1e-5,
            atol=1e-5,
        )

    def test_max_pool2d_padding_matches_reference(self):
        pool_x = np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3)
        np.testing.assert_allclose(
            Tensor(pool_x).max_pool2d(2, stride=1, padding=1).numpy(),
            [[[[0, 1, 2, 2], [3, 4, 5, 5], [6, 7, 8, 8], [6, 7, 8, 8]]]],
        )

    def test_batchnorm_multi_axis_matches_reference(self):
        bn_x = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5) / 10
        mean = np.arange(8, dtype=np.float32).reshape(2, 4) / 20
        inv = np.ones((2, 4), dtype=np.float32) * 0.25
        weight = np.linspace(0.5, 1.2, 8, dtype=np.float32).reshape(2, 4)
        bias = np.linspace(-0.3, 0.4, 8, dtype=np.float32).reshape(2, 4)
        expected = (((bn_x - mean[:, None, :, None]) * weight[:, None, :, None]) *
                    inv[:, None, :, None] + bias[:, None, :, None])
        np.testing.assert_allclose(
            Tensor(bn_x).batchnorm(Tensor(weight), Tensor(bias), Tensor(mean), Tensor(inv), axis=(0, 2)).numpy(),
            expected,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_einsum_c_api_wrapper(self):
        assert not hasattr(Tensor, '_physicalize_result_for')
        a = Tensor([[1.0, 2.0], [3.0, 4.0]])
        b = Tensor([[5.0, 6.0], [7.0, 8.0]])
        logical_inputs = (_ffi._ptr * 2)(
            a.uop_logical.raw, b.uop_logical.raw
        )
        physical_inputs = (_ffi._ptr * 2)(a.uop.raw, b.uop.raw)
        expected_logical = _ffi._lib.poly_uop_einsum(
            a._ctx, b'ij,jk->ik', logical_inputs, 2
        )
        expected_physical = _ffi._lib.poly_uop_einsum(
            a._ctx, b'ij,jk->ik', physical_inputs, 2
        )
        out = Tensor.einsum('ij,jk->ik', a, b)
        assert out.shape == (2, 2)
        assert out.uop_logical.raw == expected_logical
        assert out.uop.raw == expected_physical
        np.testing.assert_allclose(out.numpy(), np.array([[19.0, 22.0], [43.0, 50.0]], dtype=np.float32))

        with pytest.raises(RuntimeError, match='poly_uop_einsum failed'):
            Tensor.einsum('a->' + ('a' * 80), Tensor([1.0]))

        with Runtime(device='cpu') as runtime_a, Runtime(device='cpu') as runtime_b:
            with pytest.raises(ValueError, match='same Polygrad context'):
                runtime_a.Tensor.einsum(
                    'i,i->',
                    runtime_a.Tensor([1.0, 2.0, 3.0]),
                    runtime_b.Tensor([4.0, 5.0, 6.0]),
                )

    def test_rearrange_uses_core_tensor_roots(self):
        from polygrad.tensor import _uop_wrap

        assert not hasattr(Tensor, '_physicalize_result_for')
        source = Tensor.arange(6).reshape(2, 3)
        out = source.rearrange('h w -> w h')
        expected_logical = _uop_wrap(
            source._ctx,
            _ffi._lib.poly_uop_rearrange(
                source._ctx, b'h w -> w h', source.uop_logical.raw,
                None, None, 0,
            ),
        )
        expected_physical = _uop_wrap(
            source._ctx,
            _ffi._lib.poly_uop_rearrange(
                source._ctx, b'h w -> w h', source.uop.raw,
                None, None, 0,
            ),
        )
        assert out.uop_logical.raw == expected_logical.raw
        assert out.uop.raw == expected_physical.raw
        np.testing.assert_array_equal(out.numpy(), [[0, 3], [1, 4], [2, 5]])

        moved = Tensor.empty((6,), device='cpu').realize().to('cuda').to('cpu')
        moved = moved.reshape(2, 3)
        moved_out = moved.rearrange('h w -> w h')
        expected_moved = _uop_wrap(
            moved._ctx,
            _ffi._lib.poly_uop_rearrange(
                moved._ctx, b'h w -> w h', moved.uop.raw,
                None, None, 0,
            ),
        )
        assert moved_out.uop.raw == expected_moved.raw

    def test_rearrange_rejects_malformed_formula(self):
        x = Tensor([1.0, 2.0, 3.0])
        for formula in ('invalid', 'a' * 300 + '->a', 'a->a->a', '((a))->a'):
            with pytest.raises(ValueError, match='poly_uop_rearrange failed'):
                x.rearrange(formula)

    def test_matmul_bias_reads_extents_only_on_demand(self, monkeypatch):
        x, w, b = Tensor([[1., 2.], [3., 4.]]), Tensor([[2.], [3.]]), Tensor([1., 2.])
        with monkeypatch.context() as patch:
            patch.setattr('polygrad.tensor._shape_from_uop', lambda *_: pytest.fail('eager shape read'))
            y = x @ w + b
        with monkeypatch.context() as patch:
            patch.setattr(_ffi._lib, 'poly_uop_max_shape_dims', lambda *_: pytest.fail('redundant max_shape'))
            assert y.shape == (2, 2)
        np.testing.assert_array_equal(y.numpy(), [[9., 10.], [19., 20.]])

    @pytest.mark.parametrize('device', ['CPU', 'INTERP'])
    def test_binop_reports_shape_mismatch_before_device_error(self, device):
        with pytest.raises(IndexError, match='shape mismatch'):
            Tensor.ones(2, device='CPU') + Tensor.ones(3, device=device)

    def test_matmul_shape_mismatch_raises(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]])
        b = Tensor([[1.0, 2.0, 3.0]])
        with pytest.raises(RuntimeError, match='cannot dot'):
            a @ b

    def test_matmul_broadcast_batch_values(self):
        a_np = np.array([
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ], dtype=np.float32)
        b_np = np.array([
            [[1.0, 10.0], [100.0, 1000.0]],
        ], dtype=np.float32)
        out = Tensor(a_np) @ Tensor(b_np)
        assert out.shape == (2, 2, 2)
        np.testing.assert_allclose(out.numpy(), np.matmul(a_np, b_np), rtol=1e-6)

    def test_dot_explicit_accumulation_dtype_and_scalar_shape_match_pinned(self):
        a = Tensor(np.asarray([[1.25, -2.0, 0.5], [3.0, 0.25, -1.5]], dtype=np.float16))
        b = Tensor(np.asarray([[0.5, -1.0], [2.0, 0.25], [-0.75, 3.0]], dtype=np.float16))
        default = a.dot(b)
        explicit = a.dot(b, dtype=dtypes.float32)
        assert default.dtype is dtypes.float16
        assert explicit.dtype is dtypes.float32
        np.testing.assert_array_equal(default.numpy(), [[-3.75, -0.25], [3.125, -7.4375]])
        np.testing.assert_array_equal(explicit.numpy(), [[-3.75, -0.25], [3.125, -7.4375]])
        assert Tensor([1.0, 2.0, 3.0]).dot(Tensor([4.0, 5.0, 6.0])).shape == ()

        mixed = a.dot(Tensor(np.asarray(
            [[0.5, -1.0], [2.0, 0.25], [-0.75, 3.0]], dtype=np.float32,
        )))
        assert mixed.dtype is dtypes.float32
        assert mixed.uop.op_name == 'REDUCE'
        assert mixed.uop.src[0].op_name == 'PERMUTE'
        mixed_mul = mixed.uop.src[0].src[0]
        assert mixed_mul.op_name == 'MUL'
        assert mixed_mul.dtype == dtypes.float32
        assert mixed_mul.src[0].op_name == 'CAST'
        np.testing.assert_allclose(
            mixed.numpy(), [[-3.75, -0.25], [3.125, -7.4375]], rtol=1e-6, atol=1e-6,
        )

    @pytest.mark.parametrize('dtype', [dtypes.int8, dtypes.uint8, dtypes.int16, dtypes.uint16])
    def test_integer_dot_restores_output_dtype_after_wide_accumulation(self, dtype):
        a = Tensor([[100, 100, 100]], dtype=dtype)
        b = Tensor([[1], [1], [1]], dtype=dtype)
        result = a.dot(b)
        assert result.dtype == dtype
        assert result.uop.op_name == 'CAST'
        assert result.uop.src[0].op_name == 'REDUCE'
        assert result.uop.src[0].dtype == (dtypes.uint32 if dtype in (dtypes.uint8, dtypes.uint16) else dtypes.int32)
        np.testing.assert_array_equal(result.numpy(), [[44 if dtype in (dtypes.int8, dtypes.uint8) else 300]])
        wide = a.dot(b, dtype=dtypes.int32)
        assert wide.dtype == dtypes.int32
        np.testing.assert_array_equal(wide.numpy(), [[300]])

    def test_matmul_broadcast_mismatch_raises(self):
        a = Tensor(np.zeros((2, 3, 4), dtype=np.float32))
        b = Tensor(np.zeros((5, 4, 6), dtype=np.float32))
        with pytest.raises(IndexError, match='broadcast'):
            a @ b

    def test_linalg_construction_bypasses_frontend_substitution(self):
        assert not hasattr(Tensor, '_physicalize_result_for')
        a = Tensor([[4.0, 2.0], [2.0, 5.0]])
        b = Tensor([1.0, 3.0])
        lower = Tensor([[2.0, 0.0], [1.0, 3.0]])
        q, r = a.qr()
        assert q.shape == r.shape == (2, 2)
        assert lower.triangular_solve(b).shape == (2,)
        chol = a.cholesky()
        assert chol.shape == (2, 2)
        assert chol.cholesky_solve(b).shape == (2,)
        assert a.solve(b).shape == (2,)
        assert Tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]).lstsq(
            Tensor([1.0, 2.0, 3.0])
        ).shape == (2,)

    def test_qr_matches_tinygrad_probe(self):
        cases = [
            np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
            np.array([
                [[1.0, 2.0], [3.0, 4.0]],
                [[2.0, 0.0], [0.0, 2.0]],
            ], dtype=np.float32),
            np.array([
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                [[2.0, 1.0], [0.0, 3.0], [4.0, 5.0]],
            ], dtype=np.float32),
            np.array([
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[2.0, 1.0, 0.0], [0.0, 3.0, 4.0]],
            ], dtype=np.float32),
        ]
        for arr in cases:
            q, r = Tensor(arr).qr()
            assert q.shape == arr.shape[:-2] + (arr.shape[-2], arr.shape[-2])
            assert r.shape == arr.shape
            q_np, r_np = q.numpy(), r.numpy()
            assert not np.isnan(q_np).any()
            assert not np.isnan(r_np).any()
            np.testing.assert_allclose(np.matmul(q_np, r_np), arr, rtol=1e-4, atol=1e-4)

    def test_qr_zero_column_and_int_promote_match_tinygrad_probe(self):
        arr = np.array([[0.0, 1.0], [0.0, 2.0]], dtype=np.float32)
        q, r = Tensor(arr).qr()
        np.testing.assert_allclose(q.numpy() @ r.numpy(), arr, rtol=1e-4, atol=1e-4)
        assert not np.isnan(q.numpy()).any()
        assert not np.isnan(r.numpy()).any()

        qi, ri = Tensor(np.array([[1, 2], [3, 4]], dtype=np.int32)).qr()
        assert qi.dtype is dtypes.float32
        assert ri.dtype is dtypes.float32
        np.testing.assert_allclose(qi.numpy() @ ri.numpy(), [[1, 2], [3, 4]], rtol=1e-4, atol=1e-4)

    def test_qr_reduced_and_r_modes_match_numpy_shapes(self):
        cases = [
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
            np.array([
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                [[2.0, 1.0], [0.0, 3.0], [4.0, 5.0]],
            ], dtype=np.float32),
        ]
        for arr in cases:
            q, r = Tensor(arr).qr(mode='reduced')
            nq, nr = np.linalg.qr(arr, mode='reduced')
            assert q.shape == nq.shape
            assert r.shape == nr.shape
            np.testing.assert_allclose(np.matmul(q.numpy(), r.numpy()), arr, rtol=1e-4, atol=1e-4)

            r_only = Tensor(arr).qr(mode='r')
            assert r_only.shape == nr.shape

        with pytest.raises(ValueError, match='qr mode'):
            Tensor(cases[0]).qr(mode='raw')

    def test_triangular_solve_matches_numpy_torch_probe(self):
        torch = pytest.importorskip('torch')
        lower = np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-2.0, 0.5, 4.0]], dtype=np.float32)
        upper = np.array([[2.0, -1.0, 0.5], [0.0, 3.0, 2.0], [0.0, 0.0, 4.0]], dtype=np.float32)
        b_vec = np.array([2.0, 7.0, 9.0], dtype=np.float32)
        b_mat = np.array([[2.0, 1.0], [7.0, 2.0], [9.0, 3.0]], dtype=np.float32)
        lower_batched = np.stack([lower, lower + np.eye(3, dtype=np.float32)], axis=0)
        b_batched = np.stack([b_mat, b_mat + 1.0], axis=0)
        b_broadcast_vec = np.array([2.0, 7.0, 9.0], dtype=np.float32)
        cases = [
            (lower, b_vec, False, False, False),
            (lower, b_mat, False, False, False),
            (upper, b_mat, True, False, False),
            (lower, b_mat, False, True, False),
            (upper, b_mat, True, True, False),
            (lower + np.diag([3.0, 4.0, 5.0]).astype(np.float32), b_mat, False, False, True),
            (lower_batched, b_batched, False, False, False),
            (lower_batched, b_broadcast_vec, False, False, False),
        ]
        for a, b, upper_flag, transpose_a, unit_diagonal in cases:
            eff_a = np.swapaxes(a, -1, -2) if transpose_a else a
            eff_upper = (not upper_flag) if transpose_a else upper_flag
            np_a = eff_a.copy()
            if unit_diagonal:
                diag = np.arange(np_a.shape[-1])
                np_a[..., diag, diag] = 1.0
            expected = (
                np.stack([np.linalg.solve(batch, b) for batch in np_a])
                if np_a.ndim > 2 and b.ndim == 1
                else np.linalg.solve(np_a, b)
            )

            got = Tensor(a).triangular_solve(
                Tensor(b),
                upper=upper_flag,
                transpose_a=transpose_a,
                unit_diagonal=unit_diagonal,
            )
            assert got.shape == expected.shape
            np.testing.assert_allclose(got.numpy(), expected, rtol=1e-5, atol=1e-5)

            if b.ndim >= 2:
                torch_expected = torch.linalg.solve_triangular(
                    torch.tensor(eff_a),
                    torch.tensor(b),
                    upper=eff_upper,
                    left=True,
                    unitriangular=unit_diagonal,
                ).numpy()
                np.testing.assert_allclose(got.numpy(), torch_expected, rtol=1e-5, atol=1e-5)

    def test_triangular_solve_edge_cases(self):
        a1 = np.array([[4.0]], dtype=np.float32)
        b1 = np.array([8.0], dtype=np.float32)
        np.testing.assert_allclose(Tensor(a1).triangular_solve(Tensor(b1)).numpy(), [2.0], rtol=1e-6)

        a_int = np.array([[2, 0], [4, 2]], dtype=np.int32)
        b_int = np.array([2, 8], dtype=np.int32)
        x_int = Tensor(a_int).triangular_solve(Tensor(b_int))
        assert x_int.dtype is dtypes.float32
        np.testing.assert_allclose(x_int.numpy(), np.linalg.solve(a_int.astype(np.float32), b_int), rtol=1e-6)

        a64 = np.array([[2.0, 0.0], [1.0, 4.0]], dtype=np.float64)
        b64 = np.array([[2.0], [9.0]], dtype=np.float64)
        x64 = Tensor(a64, dtype='float64').triangular_solve(Tensor(b64, dtype='float64'))
        assert x64.dtype is dtypes.float64
        np.testing.assert_allclose(x64.numpy(), np.linalg.solve(a64, b64), rtol=1e-12, atol=1e-12)

        with pytest.raises(ValueError, match='cannot triangular_solve'):
            Tensor(np.eye(2, dtype=np.float32)).triangular_solve(Tensor(np.ones((3,), dtype=np.float32)))

        singular = Tensor(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        out = singular.triangular_solve(Tensor(np.array([1.0, 2.0], dtype=np.float32))).numpy()
        assert np.isinf(out).any() or np.isnan(out).any()

    def test_cholesky_matches_numpy_torch_probe(self):
        torch = pytest.importorskip('torch')
        cases = [
            np.array([[4.0]], dtype=np.float32),
            np.array([[4.0, 2.0], [2.0, 5.0]], dtype=np.float32),
            np.array([[6.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 4.0]], dtype=np.float32),
            np.eye(4, dtype=np.float32) * 4.0,
            np.array([
                [[4.0, 2.0], [2.0, 5.0]],
                [[9.0, 3.0], [3.0, 2.0]],
            ], dtype=np.float32),
        ]
        for a in cases:
            l = Tensor(a).cholesky()
            expected = np.linalg.cholesky(a)
            torch_expected = torch.linalg.cholesky(torch.tensor(a)).numpy()
            np.testing.assert_allclose(l.numpy(), expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(l.numpy(), torch_expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(l.numpy() @ np.swapaxes(l.numpy(), -1, -2), a, rtol=1e-5, atol=1e-5)

        a = np.array([[4.0, 2.0], [2.0, 5.0]], dtype=np.float32)
        u = Tensor(a).cholesky(upper=True)
        np.testing.assert_allclose(u.numpy(), np.swapaxes(np.linalg.cholesky(a), -1, -2), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.swapaxes(u.numpy(), -1, -2) @ u.numpy(), a, rtol=1e-5, atol=1e-5)

    def test_cholesky_edge_cases(self):
        a_int = np.array([[4, 2], [2, 5]], dtype=np.int32)
        l_int = Tensor(a_int).cholesky()
        assert l_int.dtype is dtypes.float32
        np.testing.assert_allclose(l_int.numpy(), np.linalg.cholesky(a_int.astype(np.float32)), rtol=1e-5)

        a64 = np.array([[4.0, 2.0], [2.0, 5.0]], dtype=np.float64)
        l64 = Tensor(a64, dtype='float64').cholesky()
        assert l64.dtype is dtypes.float64
        np.testing.assert_allclose(l64.numpy(), np.linalg.cholesky(a64), rtol=1e-12, atol=1e-12)

        with pytest.raises(ValueError, match='cannot cholesky'):
            Tensor(np.ones((2, 3), dtype=np.float32)).cholesky()

        bad = Tensor(np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float32)).cholesky().numpy()
        assert np.isnan(bad).any()

    def test_cholesky_solve_matches_torch_probe(self):
        torch = pytest.importorskip('torch')
        a = np.array([[4.0, 2.0], [2.0, 5.0]], dtype=np.float32)
        b = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        b_vec = np.array([1.0, 4.0], dtype=np.float32)
        for upper in [False, True]:
            factor = Tensor(a).cholesky(upper=upper)
            got = factor.cholesky_solve(Tensor(b), upper=upper)
            torch_expected = torch.cholesky_solve(
                torch.tensor(b),
                torch.linalg.cholesky(torch.tensor(a), upper=upper),
                upper=upper,
            ).numpy()
            np.testing.assert_allclose(got.numpy(), torch_expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(a @ got.numpy(), b, rtol=1e-5, atol=1e-5)

        ab = np.stack([a, np.array([[9.0, 3.0], [3.0, 2.0]], dtype=np.float32)], axis=0)
        bb_vec = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
        for upper in [False, True]:
            factor = Tensor(ab).cholesky(upper=upper)
            got = factor.cholesky_solve(Tensor(bb_vec), upper=upper)
            torch_expected = torch.cholesky_solve(
                torch.tensor(bb_vec).unsqueeze(-1),
                torch.linalg.cholesky(torch.tensor(ab), upper=upper),
                upper=upper,
            ).squeeze(-1).numpy()
            np.testing.assert_allclose(got.numpy(), torch_expected, rtol=1e-5, atol=1e-5)

            got_broadcast = factor.cholesky_solve(Tensor(b_vec), upper=upper)
            torch_broadcast = torch.cholesky_solve(
                torch.tensor(b_vec).reshape(1, 2, 1).expand(2, 2, 1),
                torch.linalg.cholesky(torch.tensor(ab), upper=upper),
                upper=upper,
            ).squeeze(-1).numpy()
            np.testing.assert_allclose(got_broadcast.numpy(), torch_broadcast, rtol=1e-5, atol=1e-5)

    def test_solve_matches_numpy_torch_probe(self):
        torch = pytest.importorskip('torch')
        a = np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.float32)
        b_vec = np.array([1.0, 4.0], dtype=np.float32)
        b_mat = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

        got_vec = Tensor(a).solve(Tensor(b_vec))
        np.testing.assert_allclose(got_vec.numpy(), np.linalg.solve(a, b_vec), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            got_vec.numpy(),
            torch.linalg.solve(torch.tensor(a), torch.tensor(b_vec)).numpy(),
            rtol=1e-5,
            atol=1e-5,
        )

        got_mat = Tensor(a).solve(Tensor(b_mat))
        np.testing.assert_allclose(got_mat.numpy(), np.linalg.solve(a, b_mat), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            got_mat.numpy(),
            torch.linalg.solve(torch.tensor(a), torch.tensor(b_mat)).numpy(),
            rtol=1e-5,
            atol=1e-5,
        )

        pivot_a = np.array([[0.0, 2.0], [1.0, 3.0]], dtype=np.float32)
        pivot_b_vec = np.array([4.0, 5.0], dtype=np.float32)
        pivot_b_mat = np.array([[4.0, 1.0], [5.0, 2.0]], dtype=np.float32)
        got_pivot_vec = Tensor(pivot_a).solve(Tensor(pivot_b_vec))
        np.testing.assert_allclose(got_pivot_vec.numpy(), np.linalg.solve(pivot_a, pivot_b_vec), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            got_pivot_vec.numpy(),
            torch.linalg.solve(torch.tensor(pivot_a), torch.tensor(pivot_b_vec)).numpy(),
            rtol=1e-5,
            atol=1e-5,
        )
        got_pivot_mat = Tensor(pivot_a).solve(Tensor(pivot_b_mat))
        np.testing.assert_allclose(got_pivot_mat.numpy(), np.linalg.solve(pivot_a, pivot_b_mat), rtol=1e-5, atol=1e-5)

        pivot3 = np.array([[0.0, 2.0, 1.0], [1.0, 0.0, 3.0], [4.0, 1.0, 8.0]], dtype=np.float32)
        pivot3_b = np.array([3.0, 4.0, 13.0], dtype=np.float32)
        got_pivot3 = Tensor(pivot3).solve(Tensor(pivot3_b))
        np.testing.assert_allclose(got_pivot3.numpy(), np.linalg.solve(pivot3, pivot3_b), rtol=1e-5, atol=1e-5)

        ab = np.stack([a, a + np.eye(2, dtype=np.float32)], axis=0)
        bb = np.stack([b_mat, b_mat + 1.0], axis=0)
        got_batch = Tensor(ab).solve(Tensor(bb))
        expected_batch = np.stack([np.linalg.solve(ab[i], bb[i]) for i in range(2)])
        np.testing.assert_allclose(got_batch.numpy(), expected_batch, rtol=1e-5, atol=1e-5)

        bb_vec = np.stack([b_vec, np.array([2.0, 5.0], dtype=np.float32)], axis=0)
        got_batch_vec = Tensor(ab).solve(Tensor(bb_vec))
        expected_batch_vec = np.stack([np.linalg.solve(ab[i], bb_vec[i]) for i in range(2)])
        np.testing.assert_allclose(got_batch_vec.numpy(), expected_batch_vec, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            got_batch_vec.numpy(),
            torch.linalg.solve(torch.tensor(ab), torch.tensor(bb_vec)).numpy(),
            rtol=1e-5,
            atol=1e-5,
        )

        pivot_ab = np.stack([pivot_a, np.array([[3.0, 1.0], [0.0, 2.0]], dtype=np.float32)], axis=0)
        pivot_bb_vec = np.stack([pivot_b_vec, np.array([7.0, 4.0], dtype=np.float32)], axis=0)
        got_pivot_batch = Tensor(pivot_ab).solve(Tensor(pivot_bb_vec))
        expected_pivot_batch = np.stack([np.linalg.solve(pivot_ab[i], pivot_bb_vec[i]) for i in range(2)])
        np.testing.assert_allclose(got_pivot_batch.numpy(), expected_pivot_batch, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            got_pivot_batch.numpy(),
            torch.linalg.solve(torch.tensor(pivot_ab), torch.tensor(pivot_bb_vec)).numpy(),
            rtol=1e-5,
            atol=1e-5,
        )

        got_broadcast_vec = Tensor(ab).solve(Tensor(b_vec))
        expected_broadcast_vec = np.stack([np.linalg.solve(ab[i], b_vec) for i in range(2)])
        np.testing.assert_allclose(got_broadcast_vec.numpy(), expected_broadcast_vec, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            got_broadcast_vec.numpy(),
            torch.linalg.solve(torch.tensor(ab), torch.tensor(b_vec)).numpy(),
            rtol=1e-5,
            atol=1e-5,
        )

        got_singleton_matrix = Tensor(ab).solve(Tensor(b_mat.reshape(1, 2, 2)))
        expected_singleton_matrix = np.stack([np.linalg.solve(ab[i], b_mat) for i in range(2)])
        np.testing.assert_allclose(got_singleton_matrix.numpy(), expected_singleton_matrix, rtol=1e-5, atol=1e-5)

        a64 = np.array([[3.0, 1.0], [1.0, 2.0]], dtype=np.float64)
        b64 = np.array([[4.0], [5.0]], dtype=np.float64)
        got64 = Tensor(a64).solve(Tensor(b64))
        assert got64.dtype is dtypes.float64
        np.testing.assert_allclose(got64.numpy(), np.linalg.solve(a64, b64), rtol=1e-10, atol=1e-10)

        with pytest.raises(ValueError, match='cannot solve'):
            Tensor(np.ones((2, 3), dtype=np.float32)).solve(Tensor(np.ones((2,), dtype=np.float32)))

    def test_lstsq_matches_numpy_torch_probe(self):
        torch = pytest.importorskip('torch')
        def torch_lstsq(a, b):
            # Use the SVD-based driver so rank-deficient cases check the same
            # minimum-norm policy as numpy.linalg.lstsq instead of a QR-driver
            # default that can vary across LAPACK builds.
            return torch.linalg.lstsq(torch.tensor(a), torch.tensor(b), driver='gelsd').solution.numpy()

        a = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float32)
        b_vec = np.array([1.0, 2.0, 2.5], dtype=np.float32)
        b_mat = np.array([[1.0, 0.5], [2.0, 1.0], [2.5, 1.5]], dtype=np.float32)

        got_vec = Tensor(a).lstsq(Tensor(b_vec))
        np.testing.assert_allclose(got_vec.numpy(), np.linalg.lstsq(a, b_vec, rcond=None)[0], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(
            got_vec.numpy(),
            torch_lstsq(a, b_vec),
            rtol=2e-5,
            atol=2e-5,
        )

        got_mat = Tensor(a).lstsq(Tensor(b_mat))
        np.testing.assert_allclose(got_mat.numpy(), np.linalg.lstsq(a, b_mat, rcond=None)[0], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(
            got_mat.numpy(),
            torch_lstsq(a, b_mat),
            rtol=2e-5,
            atol=2e-5,
        )

        ab = np.stack([a, np.array([[1.0, 0.0], [1.0, 1.5], [1.0, 3.0]], dtype=np.float32)], axis=0)
        bb = np.stack([b_mat, b_mat + 0.25], axis=0)
        got_batch = Tensor(ab).lstsq(Tensor(bb))
        expected_batch = np.stack([np.linalg.lstsq(ab[i], bb[i], rcond=None)[0] for i in range(2)])
        np.testing.assert_allclose(got_batch.numpy(), expected_batch, rtol=2e-5, atol=2e-5)

        bb_vec = np.stack([b_vec, np.array([1.25, 2.25, 2.75], dtype=np.float32)], axis=0)
        got_batch_vec = Tensor(ab).lstsq(Tensor(bb_vec))
        expected_batch_vec = np.stack([np.linalg.lstsq(ab[i], bb_vec[i], rcond=None)[0] for i in range(2)])
        np.testing.assert_allclose(got_batch_vec.numpy(), expected_batch_vec, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(
            got_batch_vec.numpy(),
            torch_lstsq(ab, bb_vec),
            rtol=2e-5,
            atol=2e-5,
        )

        got_broadcast_vec = Tensor(ab).lstsq(Tensor(b_vec))
        expected_broadcast_vec = np.stack([np.linalg.lstsq(ab[i], b_vec, rcond=None)[0] for i in range(2)])
        np.testing.assert_allclose(got_broadcast_vec.numpy(), expected_broadcast_vec, rtol=2e-5, atol=2e-5)

        a64 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], dtype=np.float64)
        b64 = np.array([1.0, 2.0, 4.0], dtype=np.float64)
        got64 = Tensor(a64).lstsq(Tensor(b64))
        assert got64.dtype is dtypes.float64
        np.testing.assert_allclose(got64.numpy(), np.linalg.lstsq(a64, b64, rcond=None)[0], rtol=1e-10, atol=1e-10)

        wide = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float32)
        wide_b_vec = np.array([1.0, 2.0], dtype=np.float32)
        wide_b_mat = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
        got_wide_vec = Tensor(wide).lstsq(Tensor(wide_b_vec))
        np.testing.assert_allclose(
            got_wide_vec.numpy(),
            np.linalg.lstsq(wide, wide_b_vec, rcond=None)[0],
            rtol=3e-5,
            atol=3e-5,
        )
        np.testing.assert_allclose(
            got_wide_vec.numpy(),
            torch_lstsq(wide, wide_b_vec),
            rtol=3e-5,
            atol=3e-5,
        )
        got_wide_mat = Tensor(wide).lstsq(Tensor(wide_b_mat))
        np.testing.assert_allclose(
            got_wide_mat.numpy(),
            np.linalg.lstsq(wide, wide_b_mat, rcond=None)[0],
            rtol=4e-5,
            atol=4e-5,
        )
        np.testing.assert_allclose(
            got_wide_mat.numpy(),
            torch_lstsq(wide, wide_b_mat),
            rtol=4e-5,
            atol=4e-5,
        )

        rankdef_cases = [
            (
                np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
                np.array([3.0, 6.0], dtype=np.float32),
            ),
            (
                np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
                np.array([1.0, 2.0, 3.0], dtype=np.float32),
            ),
            (
                np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]], dtype=np.float32),
                np.array([3.0, 6.0], dtype=np.float32),
            ),
            (
                np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
                np.array([[3.0, 1.0], [6.0, 2.0]], dtype=np.float32),
            ),
        ]
        for rd_a, rd_b in rankdef_cases:
            got = Tensor(rd_a).lstsq(Tensor(rd_b)).numpy()
            np.testing.assert_allclose(
                got,
                np.linalg.lstsq(rd_a, rd_b, rcond=None)[0],
                rtol=2e-4,
                atol=2e-4,
            )
            np.testing.assert_allclose(
                got,
                torch_lstsq(rd_a, rd_b),
                rtol=2e-4,
                atol=2e-4,
            )

        with pytest.raises(ValueError, match='cannot lstsq'):
            Tensor(np.ones((2, 3), dtype=np.float32)).lstsq(Tensor(np.ones((3,), dtype=np.float32)))

    def test_cross_entropy_sparse_targets(self):
        logits = Tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        target = Tensor([0, 2], dtype='int32')
        loss = logits.cross_entropy(target)
        assert loss.shape == ()
        np.testing.assert_allclose(loss.numpy(), np.log(3.0), rtol=1e-6)

    def test_cross_entropy_dense_targets(self):
        logits = Tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        target = Tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        loss = logits.cross_entropy(target)
        assert loss.shape == ()
        np.testing.assert_allclose(loss.numpy(), np.log(3.0), rtol=1e-6)

    def test_cross_entropy_matches_pinned_expression_without_substitution(self):
        assert not hasattr(Tensor, '_physicalize_result_for')
        logits = Tensor([[-1.0, 2.0, -3.0], [1.0, -2.0, 3.0]])
        sparse = Tensor([1, 2], dtype='int32')
        dense = Tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

        def pinned_expression(target, reduction='mean', label_smoothing=0.0):
            classes_dim = 1
            if logits.shape != target.shape:
                target = target.unsqueeze(classes_dim)._one_hot_along_dim(
                    logits.shape[classes_dim], classes_dim
                )
            if label_smoothing > 0:
                target = (1 - label_smoothing) * target + label_smoothing / int(target.shape[classes_dim])
            reduced = logits.log_softmax(classes_dim).mul(target).sum(classes_dim)
            if reduction == 'none':
                return -reduced
            if reduction == 'sum':
                return -reduced.sum()
            if reduction == 'mean':
                return -reduced.mean()
            raise ValueError(reduction)

        pairs = []
        for target, reduction, label_smoothing in [
            (sparse, 'mean', 0.0),
            (dense, 'mean', 0.0),
            (dense, 'none', 0.0),
            (dense, 'sum', 0.0),
            (dense, 'mean', 0.2),
        ]:
            actual = logits.cross_entropy(
                target, reduction=reduction, label_smoothing=label_smoothing
            )
            expected = pinned_expression(target, reduction, label_smoothing)
            assert actual.uop.raw == expected.uop.raw
            assert actual.uop_logical.raw == expected.uop_logical.raw
            pairs.append((actual, expected))
        for actual, expected in pairs:
            np.testing.assert_allclose(actual.numpy(), expected.numpy())

    def test_cross_entropy_realized_variable_bound_dense_targets(self):
        logits_all = Tensor((np.arange(80, dtype=np.float32).reshape(8, 10) / 10.0)).realize()
        labels_all = Tensor(np.eye(10, dtype=np.float32)[np.arange(8) % 10]).realize()
        i = Variable('i', 0, 4).bind(0)

        loss = -(labels_all[i:i + 4] * logits_all[i:i + 4].log_softmax(axis=1)).sum(axis=1).mean()

        assert loss.shape == ()
        np.testing.assert_allclose(loss.numpy(), np.array(2.6434937, dtype=np.float32), rtol=1e-6, atol=1e-6)

    def test_hlb_smoothed_bound_slice_multiplies_static_batch_shape(self):
        labels_all = Tensor(np.eye(10, dtype=np.float32)[np.arange(4) % 10]).realize()
        i = Variable('i', 0, 2).bind(0)

        labels = labels_all[i:i + 2]
        smoothed = labels * 0.9 + 0.01
        static = Tensor(np.ones((2, 10), dtype=np.float32))
        loss_rows = (smoothed * static).sum(axis=1).reshape((2,)).realize()

        assert labels.shape == (2, 10)
        assert smoothed.shape == (2, 10)
        assert loss_rows.shape == (2,)
        np.testing.assert_allclose(loss_rows.numpy(), np.ones((2,), dtype=np.float32), rtol=1e-6, atol=1e-6)

    def test_cross_entropy_sparse_targets_non_last_axis(self):
        logits = Tensor(np.zeros((2, 3, 2), dtype=np.float32))
        target = Tensor(np.array([[0, 2], [1, 0]], dtype=np.int32))
        loss = logits.cross_entropy(target, axis=-2)
        assert loss.shape == ()
        np.testing.assert_allclose(loss.numpy(), np.log(3.0), rtol=1e-6)

    def test_cross_entropy_default_matches_tinygrad_class_axis(self):
        logits = Tensor(np.zeros((2, 3, 2), dtype=np.float32))
        target = Tensor(np.array([[0, 2], [1, 0]], dtype=np.int32))
        loss = logits.cross_entropy(target)
        assert loss.shape == ()
        np.testing.assert_allclose(loss.numpy(), np.log(3.0), rtol=1e-6)

    def test_cross_entropy_dense_targets_non_last_axis(self):
        logits = Tensor(np.zeros((2, 3, 2), dtype=np.float32))
        target = Tensor(np.array([
            [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        ], dtype=np.float32))
        loss = logits.cross_entropy(target, axis=1)
        assert loss.shape == ()
        np.testing.assert_allclose(loss.numpy(), np.log(3.0), rtol=1e-6)

    def test_cross_entropy_shape_mismatch_raises(self):
        logits = Tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        target = Tensor([[1.0, 0.0], [0.0, 1.0]])
        with pytest.raises(RuntimeError, match='shape mismatch'):
            logits.cross_entropy(target)


class TestAutograd:
    def test_grad_mul_sum(self):
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        loss = (x * x).sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.uop_physical is not None
        assert x.grad.uop_physical.op_name == 'ADD'
        assert x.grad.uop == x.grad.uop_physical
        np.testing.assert_allclose(x.grad.numpy(), [2, 4, 6, 8])

    def test_grad_neg_sum(self):
        x = Tensor([1.0, 2.0, 3.0])
        loss = (-x).sum()
        loss.backward()
        np.testing.assert_allclose(x.grad.numpy(), [-1, -1, -1])

    def test_grad_max_reduce(self):
        x = Tensor([[1.0, 3.0, 2.0], [4.0, 5.0, 6.0]])
        loss = x.max(axis=1).sum()
        loss.backward()
        assert x.grad is not None
        np.testing.assert_allclose(x.grad.numpy(), [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def test_gradient_is_targeted_and_does_not_mutate_grad_fields(self):
        a = Tensor([2.0, 3.0]).is_param_(False)
        b = Tensor([4.0, 5.0])
        intermediate = a * b
        loss = intermediate.sum()

        (grad_a,) = loss.gradient(a)
        np.testing.assert_array_equal(grad_a.numpy(), [4.0, 5.0])
        assert a.grad is None
        assert b.grad is None
        assert intermediate.grad is None
        assert loss.grad is None

        loss.backward()
        np.testing.assert_array_equal(a.grad.numpy(), [4.0, 5.0])
        np.testing.assert_array_equal(b.grad.numpy(), [2.0, 3.0])
        np.testing.assert_array_equal(intermediate.grad.numpy(), [1.0, 1.0])
        assert loss.grad.item() == 1.0

    def test_gradient_of_unreachable_target_is_zero(self):
        loss = Tensor([1.0, 2.0]).sum()
        unreachable = Tensor([3.0, 4.0])
        np.testing.assert_array_equal(
            loss.gradient(unreachable)[0].numpy(), [0.0, 0.0]
        )

    def test_gradient_owner_detached_self_preserves_seed(self):
        source = Tensor([2.0, 3.0])
        detached = source.detach()
        seed = Tensor([3.0, 4.0])
        (grad,) = detached.gradient(detached, gradient=seed)
        np.testing.assert_array_equal(grad.numpy(), [3.0, 4.0])
        (blocked,) = detached.gradient(source, gradient=seed)
        np.testing.assert_array_equal(blocked.numpy(), [0.0, 0.0])

    def test_gradient_owner_copy_returns_to_source_device(self):
        source = Tensor([2.0, 3.0], device='CPU')
        loss = source.to('INTERP').square().sum()
        (grad,) = loss.gradient(source)
        assert grad.device == source.device
        np.testing.assert_array_equal(grad.numpy(), [4.0, 6.0])

    def test_backward_type_shape_and_explicit_gradient_admission(self):
        with pytest.raises(RuntimeError, match='only float Tensors have gradient'):
            Tensor([1, 2, 3]).sum().backward()
        with pytest.raises(
            AssertionError,
            match='when no gradient is provided, backward must be called on a scalar tensor',
        ):
            Tensor([1.0, 2.0]).backward()
        vector = Tensor([1.0, 2.0])
        vector.backward(Tensor([3.0, 4.0]))
        np.testing.assert_array_equal(vector.grad.numpy(), [3.0, 4.0])


class TestDevice:
    def test_device_lookup(self):
        assert Device['cpu'].device == 'CPU'
        assert Device['CUDA'].device == 'CUDA'
        assert Device['CUDA:0'].device == 'CUDA'
        assert Device['interp'].device == 'INTERP'
        assert Device['cpu:x86'].device == 'X86'
        assert Device['hip'].device == 'HIP'
        assert Device['wasm'].device == 'WASM'
        assert Device['webgpu'].device == 'WEBGPU'
        assert Device['host'].device == 'HOST'
        with pytest.raises(ValueError, match='Unsupported device'):
            Device['not-a-device']

        opened = Device[Device.DEFAULT]
        supported = opened.renderer.supported_dtypes()
        assert opened.device == Device.DEFAULT
        assert dtypes.float16 in supported
        assert dtypes.float32 in supported
        assert dtypes.weakint not in supported

    def test_default_device_tracks_dev_context(self):
        original = Device.DEFAULT
        with Context(DEV='INTERP'):
            assert Device.DEFAULT == 'INTERP'
            assert Device.canonicalize(None) == 'INTERP'
            assert Tensor.empty(1).device == 'INTERP'
        assert Device.DEFAULT == original

    def test_requires_grad_api_is_removed(self):
        with pytest.raises(TypeError, match="unexpected keyword argument 'requires_grad'"):
            Tensor([1.0], requires_grad=True)
        a = Tensor([1.0])
        assert not hasattr(a, 'requires_grad')
        assert not hasattr(a, 'requires_grad_')

    @pytest.mark.parametrize("already_moved", [False, True])
    def test_transfer_gradient_identity(self, already_moved, tmp_path):
        x = Tensor([1., 2.], device="CPU").realize().is_param_(False)
        g = Tensor([3., 4.], device="CPU:1" if already_moved else "CPU").realize().is_param_(False)
        x.grad = g
        y = x.to("CPU:1")
        assert (y.grad is g) == already_moved
        assert not y.is_param and not y.grad.is_param
        assert y.device == y.grad.device == "CPU:1"
        assert y.grad.tolist() == [3., 4.]
        with pytest.raises(RuntimeError, match="separate DISK destinations"):
            x.to(f"DISK:{tmp_path}/weight")
        assert x.to_("CPU:1") is x and x.grad is g
        assert x.device == g.device == "CPU:1"
        assert g.tolist() == [3., 4.]

    def test_to_device_roundtrip(self):
        a = Tensor([1.0, 2.0, 3.0], dtype='float64')
        b = (a + 1).to('cuda')
        assert b.device == 'CUDA'

        c = b.to('cpu')
        assert c.device == 'CPU'
        if Device.cuda_available():
            np.testing.assert_allclose(c.numpy(), [2.0, 3.0, 4.0])
        else:
            with pytest.raises(RuntimeError, match='poly_realize_tensors'):
                c.numpy()

    def test_to_cuda_runtime_behavior(self):
        a = Tensor([1.0, 2.0, 3.0])
        b = (a * 2).to('cuda')
        if Device.cuda_available():
            np.testing.assert_allclose(b.numpy(), [2.0, 4.0, 6.0])
        else:
            with pytest.raises(RuntimeError, match='CUDA'):
                b.numpy()

    @pytest.mark.parametrize("device", ["CPU:1", "CUDA"])
    def test_assign_moves_value_to_exact_destination(self, device):
        a = Tensor([1.0], device='cpu')
        v = Tensor([5.0], device='cpu').to(device)
        a.assign(v)
        copy = a.uop.src[1].src[1]
        assert (copy.op_name, copy.device, copy.src[0].device) == ('COPY', 'CPU', device)
        if device == 'CPU:1' or Device.cuda_available():
            np.testing.assert_array_equal(a.numpy(), [5.0])
            np.testing.assert_array_equal(v.numpy(), [5.0])

    @pytest.mark.parametrize("reverse", [False, True])
    def test_joint_realization_copies_before_source_overwrite(self, reverse):
        x = Tensor([1, 2, 3, 4], device='CPU').realize()
        v = x[:-1]
        assert v.uop.storage_base == x.uop.buf_uop
        _ = v.uop.buffer  # Cache the view before the write.
        old = v.to('CPU:1')
        x.assign(x + 10)
        assert x.uop.storage_base == v.uop.storage_base
        Tensor.realize(*([old, x] if reverse else [x, old]))
        assert old.tolist() == [1, 2, 3]
        assert x.tolist() == [11, 12, 13, 14]

    @pytest.mark.parametrize("shape", [(), (6,), (2, 3)])
    def test_as_param_restores_shape_over_flat_storage(self, shape):
        x = Tensor.empty(shape, device="CPU:1")
        p = x.as_param(3)
        assert p.device == x.device and p.shape == shape and p.dtype == x.dtype
        assert p.uop.base.op_name == 'PARAM' and p.uop.base.arg.slot == 3
        assert p.uop.base.shape == ((6,) if shape else ())
        assert x.uop.param_like(1, name='data').base.arg.name == 'data'
        with pytest.raises(RuntimeError, match='parameter'):
            Tensor(2).as_param(3)

    def test_creation_clone_and_force_preserve_cpu_ordinal(self):
        a = Tensor([1., 2.], device='cpu:1').realize()
        b = a.clone()
        c = Tensor.empty(2, device='CPU:1')
        d = Tensor.ones(2, device='CPU:1')
        assert [x.device for x in (a, b, c, d)] == ['CPU:1'] * 4
        np.testing.assert_array_equal(c.assign(b + d).numpy(), [2., 3.])
        scalar = Tensor(4, dtype=dtypes.int)
        assert scalar.to('CPU:1') is scalar
        moved = scalar.to('CPU:1', force=True)
        assert (moved.device, moved.item()) == ('CPU:1', 4)
        with pytest.raises(RuntimeError, match='storage'):
            Tensor(4).to('CPU:1', force=True)
        with pytest.raises(ValueError, match='Unsupported device'):
            Tensor.ones(1, device='CUDA:1')

    def test_assign_broadcasts_rhs_in_core(self):
        target = Tensor.zeros(2, 3)
        target.assign(Tensor([4.0, 5.0, 6.0])).realize()
        np.testing.assert_allclose(target.numpy(), [[4.0, 5.0, 6.0]] * 2)

    def test_assign_realized_contiguous_cache_view_retargets_both_roots(self):
        cache = Tensor.zeros(2, 1, 8, 1, 4).contiguous().preserve_logical().realize()
        logical_value = cache.uop_logical
        physical_identity = cache.uop_physical
        assert logical_value.op_name == 'CONTIGUOUS'
        assert logical_value.src[0].op_name == 'AFTER'
        assert physical_identity.has_buffer_identity()

        xk = Tensor.arange(12).float().reshape(1, 3, 1, 4)
        xv = (Tensor.arange(12).float() + 100).reshape(1, 3, 1, 4)
        view = cache[:, :, :3, :, :]
        view.assign(Tensor.stack(xk, xv))

        # Pinned tensor.py:246-252 retargets the nearest current buffer
        # identity. Polygrad applies the same physical rewrite while retaining
        # the independent device-free logical effect graph.
        assert cache.uop_logical.op_name == 'AFTER'
        assert cache.uop_logical.src[0] == logical_value
        assert cache.uop_physical.op_name == 'AFTER'
        assert cache.uop_physical.src[0] == physical_identity
        assert view.uop_logical.op_name == 'SHRINK'
        assert view.uop_logical.src[0] == cache.uop_logical
        assert view.uop_physical.op_name == 'SHRINK'
        assert view.uop_physical.src[0] == cache.uop_physical

        view.realize()
        expected = np.zeros((2, 1, 8, 1, 4), dtype=np.float32)
        expected[0, 0, :3, 0, :] = np.arange(12, dtype=np.float32).reshape(3, 4)
        expected[1, 0, :3, 0, :] = 100 + np.arange(12, dtype=np.float32).reshape(3, 4)
        np.testing.assert_array_equal(cache.numpy(), expected)

    def test_assign_rejects_dtype_mismatch_like_tinygrad(self):
        a = Tensor([1.0], dtype='float32')
        v = Tensor([5.0], dtype='float64')
        with pytest.raises(RuntimeError, match=r'assign dtype mismatch dtypes\.f32 != dtypes\.f64'):
            a.assign(v)

    def test_assign_to_same_device_place_keeps_place_target(self):
        a = Tensor([1.0], device='cpu').to('cuda')
        v = Tensor([5.0], device='cpu').to('cuda')
        assert a.assign(v) is a
        assert a.device == 'CUDA'
        assert not a.uop.has_buffer_identity()

    def test_shared_storage_to_copies_and_preserves_source_across_assign(self):
        source = Tensor([1.0, 2.0, 3.0], device='cpu').realize()
        source_buffer = source.uop.buffer
        target = source.to('interp').realize()
        target_buffer = target.uop.buffer

        assert target_buffer != source_buffer
        np.testing.assert_allclose(source.numpy(), [1.0, 2.0, 3.0])
        np.testing.assert_allclose(target.numpy(), [1.0, 2.0, 3.0])

        for values in ([9.0, 8.0, 7.0], [4.0, 5.0, 6.0]):
            target.assign(Tensor(values, device='interp')).realize()
            assert target.uop.buffer == target_buffer
            np.testing.assert_allclose(source.numpy(), [1.0, 2.0, 3.0])
            np.testing.assert_allclose(target.numpy(), values)


class TestRepr:
    def test_repr(self):
        t = Tensor([1, 2, 3])
        assert 'shape=(3,)' in repr(t)
        assert 'dtypes.i32' in repr(t)

    def test_bool_raises_like_tinygrad(self):
        with pytest.raises(TypeError, match="__bool__ on Tensor is not defined"):
            bool(Tensor([1.0]))

    def test_repr_f64(self):
        t = Tensor([1, 2, 3], dtype='float64')
        assert 'dtypes.f64' in repr(t)


class TestFloat64:
    """Tests for float64 dtype support."""

    def test_cpu_sine_full_range_reduction(self):
        values = np.array([0., -0., 29.999999, 30., 30.000001, 31.2, 1000.1,
                           -1780566.693, 1e15, -1e25, 1e30, -1e100,
                           np.finfo(np.float64).max, np.inf, -np.inf, np.nan])
        x = Tensor(values, device='CPU')
        with np.errstate(invalid='ignore'):
            np.testing.assert_allclose(x.sin().numpy(), np.sin(values), atol=2e-15, rtol=0)
        phases = values[5:8]
        np.testing.assert_allclose(Tensor(phases, device='CPU').cos().numpy(),
                                   np.cos(phases), atol=2e-10, rtol=0)

    def test_cpu_sine_exponents_and_quadrant_boundaries(self):
        rng = np.random.default_rng(1328)
        # Cover every normal exponent, all table-word transitions, subnormals,
        # and both neighbors of representable multiples of pi/2.
        exponents = np.arange(-1022, 1024)
        powers = np.ldexp(np.ones(exponents.size), exponents)
        random = np.ldexp(rng.uniform(1., 2., exponents.size), exponents)
        quadrants = np.arange(1, 257) * (np.pi / 2)
        centers = np.concatenate((powers, random, quadrants, [30., np.nextafter(0., 1.)]))
        values = np.concatenate((centers, np.nextafter(centers, 0.),
                                 np.nextafter(centers, np.inf)))
        values = np.concatenate((values, -values))
        got = Tensor(values, device='CPU').sin().numpy()
        expected = np.sin(values)
        np.testing.assert_allclose(got, expected, atol=0, rtol=2e-14)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))

    def test_numpy_dtype_is_preserved_like_tinygrad(self):
        f64 = Tensor(np.array([1.0, 2.0], dtype=np.float64))
        assert f64.dtype is dtypes.float64
        assert f64.numpy().dtype == np.float64

        i64 = Tensor(np.array([1, 2], dtype=np.int64))
        assert i64.dtype is dtypes.int64
        assert i64.numpy().dtype == np.int64

        default_list = Tensor([1.0, 2.0])
        assert default_list.dtype is dtypes.float32

    def test_creation_from_list(self):
        t = Tensor([1.0, 2.0, 3.0], dtype='float64')
        assert t.dtype is dtypes.float64
        assert t.shape == (3,)
        assert t.numpy().dtype == np.float64
        np.testing.assert_allclose(t.numpy(), [1, 2, 3])

    def test_creation_2d(self):
        t = Tensor([[1, 2], [3, 4]], dtype='float64')
        assert t.dtype is dtypes.float64
        assert t.shape == (2, 2)
        assert t.numpy().dtype == np.float64
        np.testing.assert_allclose(t.numpy(), [[1, 2], [3, 4]])

    def test_zeros_f64(self):
        t = Tensor.zeros(4, dtype='float64')
        assert t.dtype is dtypes.float64
        assert t.numpy().dtype == np.float64
        np.testing.assert_allclose(t.numpy(), [0, 0, 0, 0])

    def test_ones_f64(self):
        t = Tensor.ones(3, dtype='float64')
        assert t.dtype is dtypes.float64
        np.testing.assert_allclose(t.numpy(), [1, 1, 1])

    def test_full_f64(self):
        t = Tensor.full((2, 3), 7.0, dtype='float64')
        assert t.dtype is dtypes.float64
        np.testing.assert_allclose(t.numpy(), np.full((2, 3), 7.0))

    def test_eye_f64(self):
        t = Tensor.eye(3, dtype='float64')
        assert t.dtype is dtypes.float64
        np.testing.assert_allclose(t.numpy(), np.eye(3))

    def test_arange_f64(self):
        t = Tensor.arange(5, dtype='float64')
        assert t.dtype is dtypes.float64
        np.testing.assert_allclose(t.numpy(), [0, 1, 2, 3, 4])

    def test_add_f64(self):
        a = Tensor([1.0, 2.0, 3.0], dtype='float64')
        b = Tensor([4.0, 5.0, 6.0], dtype='float64')
        c = (a + b).numpy()
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, [5, 7, 9])

    def test_mul_f64(self):
        a = Tensor([1.0, 2.0, 3.0], dtype='float64')
        b = Tensor([4.0, 5.0, 6.0], dtype='float64')
        c = (a * b).numpy()
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, [4, 10, 18])

    def test_neg_f64(self):
        a = Tensor([1.0, -2.0, 3.0], dtype='float64')
        c = (-a).numpy()
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, [-1, 2, -3])

    def test_scalar_add_f64(self):
        a = Tensor([1.0, 2.0, 3.0], dtype='float64')
        c = (a + 10.0).numpy()
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, [11, 12, 13])

    def test_sum_f64(self):
        a = Tensor([1.0, 2.0, 3.0, 4.0], dtype='float64')
        s = a.sum().item()
        np.testing.assert_allclose(s, 10.0)

    def test_exp_f64(self):
        a = Tensor([0.0, 1.0, 2.0], dtype='float64')
        c = a.exp().numpy()
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, np.exp([0, 1, 2]), rtol=1e-10)

    def test_sqrt_f64(self):
        a = Tensor([1.0, 4.0, 9.0], dtype='float64')
        c = a.sqrt().numpy()
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, [1, 2, 3], rtol=1e-14)

    def test_chain_f64(self):
        a = Tensor([1.0, 2.0, 3.0], dtype='float64')
        b = Tensor([4.0, 5.0, 6.0], dtype='float64')
        c = ((a + b) * a - b).numpy()
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, [(1+4)*1-4, (2+5)*2-5, (3+6)*3-6])

    def test_reshape_f64(self):
        a = Tensor([1, 2, 3, 4, 5, 6], dtype='float64')
        b = a.reshape(2, 3).numpy()
        assert b.dtype == np.float64
        np.testing.assert_allclose(b, [[1, 2, 3], [4, 5, 6]])

    def test_backward_f64(self):
        a = Tensor([1.0, 2.0, 3.0], dtype='float64')
        b = Tensor([4.0, 5.0, 6.0], dtype='float64')
        loss = (a * b).sum()
        loss.backward()
        assert a.grad is not None
        np.testing.assert_allclose(a.grad.numpy(), [4, 5, 6], rtol=1e-14)

    def test_dtype_propagation(self):
        """Ensure dtype propagates through ops."""
        a = Tensor([1.0, 2.0], dtype='float64')
        b = a + 1.0
        assert b.dtype is dtypes.float64
        c = b * 2.0
        assert c.dtype is dtypes.float64
        d = c.exp()
        assert d.dtype is dtypes.float64

    def test_default_is_f32(self):
        """Ensure default dtype is still float32."""
        a = Tensor([1.0, 2.0])
        assert a.dtype is dtypes.float32
        assert a.numpy().dtype == np.float32


class TestMaterializationParity:
    def test_realize_retargets_live_tensors_sharing_lazy_uop(self):
        a = Tensor([1.0]).realize()
        x1 = a + 1
        x2 = a + 1
        assert x1.uop == x2.uop

        x1.realize()

        assert x1.uop != x2.uop
        assert x1.uop.buffer != x2.uop.buffer
        x1.assign(x1 + 10).realize()
        np.testing.assert_allclose(x1.numpy(), [12.0])
        np.testing.assert_allclose(x2.numpy(), [2.0])

    def test_realize_rewrites_downstream_live_graph_to_snapshot(self):
        a = Tensor([1.0]).realize()
        x = a + 1
        y = x + 2

        x.realize()
        a.assign(Tensor([10.0])).realize()

        np.testing.assert_allclose(x.numpy(), [2.0])
        np.testing.assert_allclose(y.numpy(), [4.0])

    def test_separate_realizes_do_not_alias_assign(self):
        a = Tensor([1.0]).realize()
        y1 = (a + 1).realize()
        y2 = (a + 1).realize()

        assert y1.uop.buffer != y2.uop.buffer

        y2.assign(Tensor([5.0])).realize()
        np.testing.assert_allclose(y1.numpy(), [2.0])
        np.testing.assert_allclose(y2.numpy(), [5.0])

    @pytest.mark.parametrize('view', [False, True])
    def test_assign_realized_source_to_unrealized_target(self, view):
        source = Tensor([3., 4., 5., 6.]).realize()
        rhs = source[1:3] if view else source
        target = Tensor.zeros(*rhs.shape) + 1
        alias = target.reshape(1, -1)
        target.assign(rhs).realize()
        np.testing.assert_array_equal(target.numpy(), [4., 5.] if view else [3., 4., 5., 6.])
        np.testing.assert_array_equal(alias.numpy(), np.ones((1, rhs.numel())))
        # Assignment creates destination storage, not an alias of its source.
        target.assign(target + 10).realize()
        np.testing.assert_array_equal(source.numpy(), [3., 4., 5., 6.])
        source.assign(source * 0).realize()
        np.testing.assert_array_equal(target.numpy(), [14., 15.] if view else [13., 14., 15., 16.])

    def test_assign_realized_array_to_unrealized_parameter(self):
        # A multidimensional resident RHS retains movement wrappers; this is
        # the parameter-initialization case that also loses publication in the pin.
        values = np.arange(36, dtype=np.float32).reshape(2, 2, 3, 3)
        source = Tensor(values).realize()
        parameter = Tensor.zeros(*values.shape) + 1
        parameter.assign(source).realize()
        np.testing.assert_array_equal(parameter.numpy(), values)
        parameter.assign(parameter + 1).realize()
        np.testing.assert_array_equal(source.numpy(), values)
        np.testing.assert_array_equal(parameter.numpy(), values + 1)

    def test_assign_realized_targets_reuse_current_buffer(self):
        a = Tensor([1.0]).realize()
        a_buf = a.uop.buffer

        # assign() follows tinygrad by creating an effect graph first; realizing
        # that effect writes the existing target storage and returns to the same
        # current buffer root.
        a.assign(Tensor([5.0]))
        assert not a.uop.has_buffer_identity()
        a.realize()
        assert a.uop.buffer == a_buf
        np.testing.assert_allclose(a.numpy(), [5.0])

        x = (Tensor([1.0]) + 1).realize()
        x_buf = x.uop.buffer
        x.assign(Tensor([9.0])).realize()
        assert x.uop.buffer == x_buf
        np.testing.assert_allclose(x.numpy(), [9.0])

    def test_to_keeps_separate_realized_same_logical_occurrences(self):
        a = Tensor([1.0], device='cpu').realize()
        x1 = (a + 1).realize()
        x2 = (a + 1).realize()
        assert x1.uop.buffer != x2.uop.buffer

        # x1/x2 preserve the same exportable logical expression, but .to()
        # must carry the occurrence-specific realized source into placement.
        x1_cuda = x1.to('cuda')
        x2_cuda = x2.to('cuda')
        assert x1_cuda.uop.op_name == 'COPY'
        assert x2_cuda.uop.op_name == 'COPY'
        assert x1_cuda.uop.buffer is None
        assert x2_cuda.uop.buffer is None
        assert x1_cuda.uop.src[0].buffer == x1.uop.buffer
        assert x2_cuda.uop.src[0].buffer == x2.uop.buffer
        assert x1_cuda.uop.src[0].buffer != x2_cuda.uop.src[0].buffer

        y1 = x1_cuda + 1
        y2 = x2_cuda + 1
        assert y1.uop != y2.uop

    def test_nested_to_keeps_realized_current_and_export_logical_separate(self):
        x = (Tensor([1.0], device='cpu') + 1).realize()
        x_cuda = x.to('cuda')
        x_cpu = x_cuda.to('cpu')

        # Pinned Tensor.to (tensor.py:327-335) keeps both device moves as exact
        # current COPY occurrences. Polygrad additionally preserves the
        # approved portable logical twin.
        assert x_cuda.uop.op_name == 'COPY'
        assert x_cuda.uop.src[0].raw == x.uop.raw
        assert x_cpu.uop.op_name == 'COPY'
        assert x_cpu.uop.src[0].raw == x_cuda.uop.raw
        assert x_cpu.uop != x.uop
        assert x_cpu.uop_physical == x_cpu.uop
        assert x_cpu.uop_logical == x.uop_logical

        y = x_cpu + 1
        assert y.device == 'CPU'
        assert y.uop != x_cpu.uop

        # Pinned Tensor.alu consumes ordered current roots (tensor.py:128-140).
        # Both operands share the same portable logical X, but the second
        # physical occurrence must remain the exact CUDA->CPU COPY chain.
        mixed = x + x_cpu
        assert mixed.uop.op_name == 'ADD'
        assert mixed.uop.src[0].raw == x.uop.raw
        assert mixed.uop.src[1].raw == x_cpu.uop.raw
        assert mixed.uop.src[1].src[0].raw == x_cuda.uop.raw
        assert mixed.uop.src[1].src[0].src[0].raw == x.uop.raw
        assert mixed.uop_logical.op_name == 'ADD'
        assert mixed.uop_logical.src[0].raw == x.uop_logical.raw
        assert mixed.uop_logical.src[1].raw == x.uop_logical.raw

    def test_movement_bounds_reject_shrink_past_end(self):
        x = Tensor([1., 2., 3., 4.])
        for bounds in [(2, 5), (0, 5), (5, 5), (-1, 3), (2, 1)]:
            with pytest.raises(ValueError, match='invalid shrink'):
                x.shrink((bounds,))
        np.testing.assert_array_equal(x.shrink(((1, 3),)).numpy(), [2., 3.])
        assert x.shrink(((4, 4),)).shape == (0,)
        np.testing.assert_array_equal(x.pad(((2, 1),)).numpy(), [0., 0., 1., 2., 3., 4., 0.])

    def test_minimum_bool_xor_differs_from_unary_min(self):
        x = Tensor([False, False, True, True], dtype='bool')
        y = Tensor([False, True, False, True], dtype='bool')
        out = x.minimum(y)
        for root in [out.uop_logical, out.uop_physical]:
            assert root.op_name == 'XOR'
            maximum = root.src[0]
            assert maximum.op_name == 'MAX'
            assert [s.op_name for s in maximum.src] == ['XOR', 'XOR']
        np.testing.assert_array_equal(out.numpy(), [False, False, False, True])
        assert x.min().uop_physical.op_name == 'CMPEQ'
        np.testing.assert_array_equal(x.minimum(True).numpy(), x.numpy())

    def test_minimum_keeps_ordered_roundtrip_occurrence(self):
        x = Tensor([1.0], device='cpu').realize()
        x_cuda = x.to('cuda')
        x_cpu = x_cuda.to('cpu')
        out = x.minimum(x_cpu)

        # Pinned minimum consumes ordered current Tensor.uop operands through
        # inverse -> maximum -> inverse (mixin/elementwise.py:366-393).
        assert out.uop.op_name == 'MUL'
        maximum = out.uop.src[0]
        assert maximum.op_name == 'MAX'
        assert maximum.src[0].op_name == 'MUL'
        assert maximum.src[1].op_name == 'MUL'
        assert maximum.src[0].src[0].raw == x.uop.raw
        assert maximum.src[1].src[0].raw == x_cpu.uop.raw
        assert maximum.src[1].src[0].op_name == 'COPY'
        assert maximum.src[1].src[0].src[0].raw == x_cuda.uop.raw

    def test_clamp_matches_pinned_optional_bounds_and_occurrence(self):
        values = Tensor([-float('inf'), -2.0, 2.0, float('inf')], device='cpu')
        np.testing.assert_equal(
            values.clamp(min_=-1.0).numpy(),
            np.array([-1.0, -1.0, 2.0, np.inf], dtype=np.float32),
        )
        np.testing.assert_equal(
            values.clamp(max_=1.0).numpy(),
            np.array([-np.inf, -2.0, 1.0, 1.0], dtype=np.float32),
        )

        clipped = Tensor([-3.0, -0.5, 2.0]).clip(-1.0, 1.0)
        assert clipped.uop.op_name == 'WHERE'
        assert [src.op_name for src in clipped.uop.src] == ['CMPLT', 'CONST', 'WHERE']
        np.testing.assert_array_equal(clipped.numpy(), [-1.0, -0.5, 1.0])

        x = Tensor([1.0], device='cpu').realize()
        x_cuda = x.to('cuda')
        x_cpu = x_cuda.to('cpu')
        out = x_cpu.clamp(-1.0, 1.0)

        def count_op(root, name):
            seen, stack, count = set(), [root], 0
            while stack:
                node = stack.pop()
                if node.raw in seen:
                    continue
                seen.add(node.raw)
                count += node.op_name == name
                stack.extend(node.src)
            return count

        # Pinned clamp is the conditional comparison/WHERE program over the
        # exact current Tensor.uop (mixin/elementwise.py:569-580).
        assert out.uop.op_name == 'WHERE'
        assert count_op(out.uop, 'WHERE') == 2
        assert count_op(out.uop, 'COPY') == 2

    def test_trig_matches_pinned_promotion_and_occurrence(self):
        integer = Tensor([0, 1, 2], dtype='int32', device='cpu')
        expected_integer = np.array([0, 1, 2], dtype=np.float32)
        for actual, expected in (
            (integer.sin(), np.sin(expected_integer)),
            (integer.cos(), np.cos(expected_integer)),
            (integer.tan(), np.tan(expected_integer)),
        ):
            assert actual.dtype is dtypes.float32
            np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6, atol=1e-6)
        assert integer.sin().uop.src[0].op_name != 'CAST'
        np.testing.assert_allclose(
            Tensor([False, True], dtype='bool').sin().numpy(),
            np.sin(np.array([0, 1], dtype=np.float32)),
            rtol=1e-6,
            atol=1e-6,
        )

        half = Tensor([0.0, 1.0], dtype='float16')
        assert half.cos().dtype is dtypes.float16
        np.testing.assert_allclose(
            half.cos().float().numpy(),
            np.cos(np.array([0.0, 1.0], dtype=np.float32)),
            rtol=2e-3,
            atol=2e-3,
        )

        angles32 = Tensor([0.0, 0.25, 0.5], dtype='float32')
        angles64 = Tensor([0.0, 0.25, 0.5], dtype='float64')
        for angles, expected_dtype, numpy_dtype, tolerance in (
            (angles32, 'float32', np.float32, 1e-6),
            (angles64, 'float64', np.float64, 1e-12),
        ):
            expected = np.array([0.0, 0.25, 0.5], dtype=numpy_dtype)
            assert angles.cos().dtype is getattr(dtypes, expected_dtype)
            assert angles.tan().dtype is getattr(dtypes, expected_dtype)
            np.testing.assert_allclose(
                angles.cos().numpy(), np.cos(expected),
                rtol=tolerance, atol=tolerance,
            )
            np.testing.assert_allclose(
                angles.tan().numpy(), np.tan(expected),
                rtol=tolerance, atol=tolerance,
            )

        x = Tensor([0.25], device='cpu').realize()
        moved = x.to('cuda').to('cpu')

        def count_op(root, name):
            seen, stack, count = set(), [root], 0
            while stack:
                node = stack.pop()
                if node.raw in seen:
                    continue
                seen.add(node.raw)
                count += node.op_name == name
                stack.extend(node.src)
            return count

        assert count_op(moved.cos().uop, 'COPY') == 2
        assert count_op(moved.tan().uop, 'COPY') == 2

    def test_literal_elementwise_composites_match_pinned(self):
        values = np.array([-2.5, -1.0, 0.0, 0.5, 2.5], dtype=np.float32)
        x = Tensor(values)
        sigmoid = 1 / (1 + np.exp(-values))
        gelu = 0.5 * values * (
            1
            + np.tanh(
                np.sqrt(2 / np.pi) * (values + 0.044715 * values**3)
            )
        )
        expected = {
            'square': values * values,
            'ceil': np.ceil(values),
            'floor': np.floor(values),
            'sigmoid': sigmoid,
            'tanh': np.tanh(values),
            'gelu': gelu,
            'quick_gelu': values / (1 + np.exp(-(1.702 * values))),
            'relu6': np.minimum(np.maximum(values, 0), 6),
            'leaky_relu': np.where(values < 0, 0.01 * values, values),
            'hardswish': values * np.minimum(np.maximum(values + 3, 0), 6) / 6,
            'hardsigmoid': np.minimum(np.maximum(values / 6 + 0.5, 0), 1),
            'hardtanh': np.minimum(np.maximum(values, -1), 1),
            'silu': values * sigmoid,
            'elu': np.where(values > 0, values, np.exp(values) - 1),
            'sign': np.sign(values),
            'abs': np.abs(values),
            'isnan': np.isnan(values),
        }
        for method, wanted in expected.items():
            got = getattr(x, method)().numpy()
            np.testing.assert_allclose(got, wanted, rtol=2e-6, atol=2e-6)

        custom = x.hardsigmoid(alpha=0.2, beta=0.3)
        np.testing.assert_allclose(
            custom.numpy(),
            np.minimum(np.maximum(0.2 * values + 0.3, 0), 1),
            rtol=2e-6,
            atol=2e-6,
        )

        half = Tensor(values, dtype='float16')
        assert half.sigmoid().dtype is dtypes.float16
        assert half.tanh().dtype is dtypes.float16
        assert half.gelu().dtype is dtypes.float16
        assert half.quick_gelu().dtype is dtypes.float16
        np.testing.assert_allclose(
            half.tanh().float().numpy(), np.tanh(values), rtol=2e-3, atol=2e-3
        )
        np.testing.assert_allclose(
            half.gelu().float().numpy(), gelu, rtol=2e-3, atol=2e-3
        )
        np.testing.assert_allclose(
            half.quick_gelu().float().numpy(),
            expected['quick_gelu'],
            rtol=2e-3,
            atol=2e-3,
        )

        ints = Tensor([-2, 0, 3], dtype='int32')
        np.testing.assert_array_equal(ints.sign().numpy(), [-1, 0, 1])
        np.testing.assert_array_equal(ints.abs().numpy(), [2, 0, 3])
        assert ints.gelu().dtype is dtypes.weakfloat
        np.testing.assert_array_equal(
            Tensor([-50000, -2000, 2000, 50000], dtype='int32').gelu().numpy(), [0., 0., 2000., 50000.])
        assert ints.quick_gelu().dtype is dtypes.weakfloat
        int_values = np.array([-2, 0, 3], dtype=np.float32)
        np.testing.assert_allclose(
            ints.quick_gelu().numpy(),
            int_values / (1 + np.exp(-(1.702 * int_values))),
            rtol=2e-6,
            atol=2e-6,
        )
        boolean = Tensor([False, True], dtype='bool')
        np.testing.assert_array_equal(boolean.sign().numpy(), [False, True])
        np.testing.assert_array_equal(boolean.abs().numpy(), [False, True])
        assert boolean.gelu().dtype is dtypes.weakfloat
        assert boolean.quick_gelu().dtype is dtypes.weakfloat
        bool_values = np.array([0, 1], dtype=np.float32)
        np.testing.assert_allclose(
            boolean.quick_gelu().numpy(),
            bool_values / (1 + np.exp(-(1.702 * bool_values))),
            rtol=2e-6,
            atol=2e-6,
        )

        const = x.const_like(1)
        assert const.dtype == x.dtype
        assert const.shape == x.shape
        assert const.uop.op_name == 'EXPAND'
        np.testing.assert_array_equal(const.numpy(), np.ones_like(values))

        for method in ('ceil', 'floor'):
            grad_input = Tensor(values)
            getattr(grad_input, method)().sum().backward()
            np.testing.assert_array_equal(grad_input.grad.numpy(), np.zeros_like(values))

    def test_saturated_float16_gelu_family_backward(self):
        # PG-DIV-018. Compare final binary16 bits including the sign of underflow.
        inputs = [-10.0, -8.0, -7.0, -6.0, -5.0]
        expected_bits = {
            'gelu': np.array([0x8000, 0x8000, 0x8000, 0x8000, 0x801A], dtype=np.uint16),
            'quick_gelu': np.array(
                [0x0000, 0x0000, 0x0000, 0x8D8A, 0x9636], dtype=np.uint16
            ),
        }
        expected_lists = {
            'gelu': [-0.0, -0.0, -0.0, -0.0, -4 * 2**-24],
            'quick_gelu': [
                -0.0,
                -0.0,
                -0.0,
                -0.00022019156313035637,
                -0.0010094891767948866,
            ],
        }
        for method, wanted in expected_bits.items():
            x = Tensor(inputs, dtype='float16')
            wanted_list = expected_lists[method]
            if x.device == 'X86' and method == 'quick_gelu':
                # Pinned X86 legalizes half ALUs separately from cstyle rendering.
                wanted = np.array([0, 0, 0, 0x8D89, 0x9637], dtype=np.uint16)
                wanted_list = [-0.0, -0.0, -0.0, -0.0002200603485107422, -0.0010099411010742188]
            elif x.device == 'CUDA' and method == 'quick_gelu':
                # PG-DIV-084 preserves the nested product at -5 (test_f16.c).
                wanted = np.array([0, 0, 0, 0x8D88, 0x9637], dtype=np.uint16)
                wanted_list = [-0., -0., -0., -0.0002199411392211914, -0.0010099411010742188]
            elif x.device == 'INTERP' and method == 'quick_gelu':
                wanted = np.array([0x800B, 0x8103, 0x84CC, 0x8D8D, 0x9634], dtype=np.uint16)
                wanted_list = [-4.068913028731913e-07, -9.787509043235332e-06, -4.696020914707333e-05,
                               -0.00022071014973334968, -0.0010083739180117846]
            activated = getattr(x, method)()
            activated.sum().backward()
            gradient = np.asarray(x.grad.numpy(), dtype=np.float16)
            assert np.isfinite(gradient).all()
            np.testing.assert_array_equal(gradient.view(np.uint16), wanted)
            assert activated.tolist() == wanted_list

    def test_unbatched_nll_and_normalize_infinite_orders(self):
        x = Tensor([-4., -2.])
        for weight, scale in ((None, 1), (Tensor([1., 3.]), 3)):
            for mode in ('none', 'sum', 'mean'):
                loss = x.nll_loss(Tensor(1), weight, reduction=mode)
                assert loss.shape == ()
                factor = 1 if mode == 'mean' else scale
                assert loss.item() == 2 * factor
                np.testing.assert_array_equal(loss.gradient(x)[0].numpy(), [0., -factor])
        assert x.nll_loss(Tensor(1), ignore_index=1, reduction='sum').item() == 0.
        for p, denom in ((np.inf, 4), (-np.inf, 2)):
            np.testing.assert_array_equal(x.normalize(p, dim=0).numpy(), x.numpy() / denom)

    def test_padding_and_mask_values_keep_the_selected_dtype(self):
        x = Tensor([2**25+1])
        np.testing.assert_array_equal(x.round().numpy(), [2**25+1])
        np.testing.assert_array_equal(x.masked_select(x > 0, size=2, fill_value=0.).numpy(), [2**25+1, 0])
        for v in (1.5, 3e9, -np.inf, np.nan):
            padded = Tensor([1, 2, 3, 4, 5]).float().pad((0, 3), value=v)
            np.testing.assert_array_equal(padded.numpy(), [1, 2, 3, 4, 5, v, v, v])

    def test_round_and_isinf_match_pinned_compositions(self):
        # Pinned mixin/elementwise.py:872-880 is round-half-to-even.
        values = np.array(
            [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float32
        )
        expected_round = np.array([-2, -2, 0, 0, 2, 2], dtype=np.float32)
        for dtype, expected_dtype in (
            ('float16', 'float16'),
            ('float32', 'float32'),
            ('float64', 'float64'),
        ):
            rounded = Tensor(values, dtype=dtype).round()
            assert rounded.dtype is getattr(dtypes, expected_dtype)
            np.testing.assert_array_equal(rounded.numpy(), expected_round)

        rounded_int = Tensor([-2, -1, 0, 1, 2], dtype='int32').round()
        assert rounded_int.dtype is dtypes.int32
        np.testing.assert_array_equal(rounded_int.numpy(), [-2, -1, 0, 1, 2])

        rounded_bool = Tensor([False, True], dtype='bool').round()
        assert rounded_bool.dtype is dtypes.bool
        np.testing.assert_array_equal(rounded_bool.numpy(), [0, 1])

        # Pinned mixin/elementwise.py:596-604 independently gates each sign.
        infinity_values = Tensor(
            [-float('inf'), -1.0, -0.0, 0.0, 1.0, float('inf'), float('nan')]
        )
        for detect_positive, detect_negative, expected in (
            (False, False, [False, False, False, False, False, False, False]),
            (False, True, [True, False, False, False, False, False, False]),
            (True, False, [False, False, False, False, False, True, False]),
            (True, True, [True, False, False, False, False, True, False]),
        ):
            result = infinity_values.isinf(
                detect_positive=detect_positive,
                detect_negative=detect_negative,
            )
            assert result.dtype is dtypes.bool
            np.testing.assert_array_equal(result.numpy(), expected)

        for dtype in ('float16', 'float32', 'float64', 'int32', 'bool'):
            result = Tensor([0, 1], dtype=dtype).isinf()
            assert result.dtype is dtypes.bool
            np.testing.assert_array_equal(result.numpy(), [False, False])

        def count_op(root, name):
            seen, stack, count = set(), [root], 0
            while stack:
                node = stack.pop()
                if node.raw in seen:
                    continue
                seen.add(node.raw)
                count += node.op_name == name
                stack.extend(node.src)
            return count

        moved = Tensor.empty(2, device='cpu').realize().to('cuda').to('cpu')
        assert count_op(moved.round().uop, 'COPY') == 2
        for detect_positive, detect_negative in (
            (False, False), (False, True), (True, False), (True, True)
        ):
            result = moved.isinf(
                detect_positive=detect_positive,
                detect_negative=detect_negative,
            )
            assert count_op(result.uop, 'COPY') == 2
@pytest.mark.parametrize('shape', [(3,), (2, 3)])
def test_kaiming_uniform_matches_pinned_uniform_formula(shape):
    import math
    import polygrad as pg
    with pg.Runtime(device='cpu') as rt:
        bound = math.sqrt(6 / (1 + 0.2**2) / math.prod(shape[1:]))
        rt.Tensor.manual_seed(17)
        actual = rt.Tensor.kaiming_uniform(shape, a=0.2).numpy()
        rt.Tensor.manual_seed(17)
        expected = rt.Tensor.uniform(shape, low=-bound, high=bound).numpy()
        np.testing.assert_array_equal(actual, expected)


def test_tensor_registry_releases_dead_wrappers_without_a_sweep():
    import copy
    from polygrad.tensor import all_tensors

    gc.collect()
    # Retain earlier tests' live owners while measuring changes to the registry.
    initial = [obj for ref in list(all_tensors) if (obj := ref()) is not None]
    with Runtime(device='CPU') as rt:
        a = rt.Tensor([1., 2.]).realize()
        foreign = Tensor([2., 1.]).realize()
        for _ in range(64):
            (a + 1).numpy()
            (foreign + 1) * 2
        b = copy.copy(a)
        b.cycle = b
        observed = weakref.ref(b)
        del b
        gc.collect()
        assert observed() is None
        registered = {id(ref()) for ref in list(all_tensors)}
        assert registered == {id(t) for t in [*initial, a, foreign]}


def test_assign_and_optimizers_share_leading_singleton_normalization():
    from polygrad import Context, GlobalCounters, Runtime, _ffi
    from polygrad.tensor import _shape_from_uop

    def collect_stores(tensor):
        stores, seen, stack = [], set(), [tensor.uop]
        while stack:
            u = stack.pop()
            if u.raw in seen:
                continue
            seen.add(u.raw)
            if u.op == _ffi.OPS['STORE']:
                dst_shape = _shape_from_uop(tensor._ctx, u.src[0].raw)
                val_shape = _shape_from_uop(tensor._ctx, u.src[1].raw)
                stores.append((len(dst_shape), len(val_shape), dst_shape == val_shape))
            stack.extend(u.src)
        return stores

    with Runtime(device='CPU') as rt:
        # 1. Assign accepts removable leading size-1 dims and emits matching STORE shapes.
        s = rt.Tensor([3.0]).reshape(()).realize()
        s.assign(rt.Tensor([7.5]))
        stores = collect_stores(s)
        assert stores and all(nd == nv == 0 and eq for nd, nv, eq in stores)
        assert float(s.realize().numpy()) == pytest.approx(7.5)

        v3 = rt.Tensor([0.0, 0.0, 0.0]).realize()
        v3.assign(rt.Tensor([[[1.0, 2.0, 3.0]]]))
        stores = collect_stores(v3)
        assert stores and all(nd == nv == 1 and eq for nd, nv, eq in stores)
        np.testing.assert_allclose(v3.realize().numpy(), [1.0, 2.0, 3.0])

        v4 = rt.Tensor([0.0, 0.0, 0.0, 0.0]).realize()
        v4.assign(rt.Tensor([[5.0]]))
        stores = collect_stores(v4)
        assert stores and all(nd == nv == 1 and eq for nd, nv, eq in stores)
        np.testing.assert_allclose(v4.realize().numpy(), [5.0, 5.0, 5.0, 5.0])

        # Non-singleton excess dims and trailing singletons must still reject.
        with pytest.raises(ValueError, match='assign shape mismatch'):
            s.assign(rt.Tensor([1.0, 2.0]))
        with pytest.raises(ValueError, match='assign shape mismatch'):
            v3.assign(rt.Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        with pytest.raises(ValueError, match='assign shape mismatch'):
            v3.assign(rt.Tensor([[1.0], [2.0], [3.0]]))
        assert float(s.numpy()) == pytest.approx(7.5)
        np.testing.assert_allclose(v3.numpy(), [1.0, 2.0, 3.0])

        # 2. Public expand() preserves left-padding and does NOT squeeze leading 1s.
        assert rt.Tensor.zeros(1, 3).expand(3).shape == (1, 3)
        assert rt.Tensor.zeros(1, 1).expand(4).shape == (1, 4)
        with pytest.raises(ValueError, match='cannot broadcast'):
            rt.Tensor.zeros(2, 3).expand(3)

        # 3. All 6 optimizers work on scalar () params with default (1,) lr,
        # emit shape-matched STORE nodes, and reject multi-param shape errors transactionally.
        factories = [
            lambda ps: rt.nn.optim.SGD(ps, lr=0.1, momentum=0.5, classic=True),
            lambda ps: rt.nn.optim.Adam(ps, lr=0.1),
            lambda ps: rt.nn.optim.AdamW(ps, lr=0.1),
            lambda ps: rt.nn.optim.RMSprop(ps, lr=0.1, momentum=0.5),
            lambda ps: rt.nn.optim.LARS(ps, lr=0.1, momentum=0.5),
            lambda ps: rt.nn.optim.LAMB(ps, lr=0.1),
        ]
        with Context(TRAINING=1):
            for make_opt in factories:
                p = rt.Tensor([3.0]).reshape(()).realize()
                opt = make_opt([p])
                assert opt.lr.shape == (1,)
                (p ** 2).backward()
                scheduled = opt.schedule_step()
                for t in scheduled:
                    st = collect_stores(t)
                    assert st and all(nd == nv and eq for nd, nv, eq in st)
                scheduled[0].realize(*scheduled[1:])
                val = float(p.numpy())
                assert np.isfinite(val) and val < 3.0
                opt.dispose()

                # Multi-param transactional rollback: p0 valid, p1 has (3,) vs grad (3, 1).
                p0 = rt.Tensor([3.0]).reshape(()).realize()
                p1 = rt.Tensor([1.0, 2.0, 3.0]).realize()
                opt2 = make_opt([p0, p1])
                p0._grad = rt.Tensor([6.0]).reshape(()).realize()
                p1._grad = rt.Tensor([[0.5], [0.5], [0.5]]).realize()
                p0_raw = p0.uop.raw
                state_raws = [t.uop.raw for t in opt2._state_args()[4]]
                with pytest.raises(RuntimeError) as caught:
                    opt2.schedule_step()
                assert caught.value.diagnostic['code'] == 'OPTIMIZER_GRAPH_INVALID'
                assert caught.value.diagnostic['operation'] == 'poly_optim_build_step'
                assert p0.uop.raw == p0_raw
                assert [t.uop.raw for t in opt2._state_args()[4]] == state_raws
                assert float(p0.numpy()) == pytest.approx(3.0)
                opt2.dispose()

        # 4. Scalar SGD square example runs with exact counter deltas:
        # graph/backward=0, numpy reads=2, optimizer step=2 (no extra copy kernel).
        x = rt.Tensor([3.0]).reshape(()).realize()
        opt = rt.nn.optim.SGD([x], lr=0.1)
        with Context(TRAINING=1):
            opt.zero_grad()
            before = rt.GlobalCounters.kernel_count
            y = x ** 2
            y.backward()
            built = rt.GlobalCounters.kernel_count
            _ = x.numpy(), y.numpy(), x.grad.numpy()
            read = rt.GlobalCounters.kernel_count
            opt.step()
            updated = rt.GlobalCounters.kernel_count
        assert built - before == 0
        assert read - built == 2
        assert updated - read == 2
        assert float(x.numpy()) == pytest.approx(2.4, rel=1e-5)
        opt.dispose()
