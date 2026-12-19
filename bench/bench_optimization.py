#!/usr/bin/env python3
"""Measure warm JIT replay and first capture separately, with NumPy checks."""

import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

import polygrad as pg
from polygrad._ffi import get_lib


def host_info(device):
    def query(*cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).splitlines()
        except (OSError, subprocess.SubprocessError):
            return []

    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((s.partition(":")[2].strip() for s in f if s.startswith("model name")), cpu)
    except OSError:
        pass
    info = dict(machine=platform.machine(), cpu=cpu, libc=platform.libc_ver(), python=platform.python_version())
    if hasattr(os, "sched_getaffinity"):
        info["affinity"] = sorted(os.sched_getaffinity(0))
    if device == "CPU":
        info["requested_compiler"] = query(os.getenv("CC", "clang"), "--version")[:1]
    else:
        # Inventory only. CUDA_VISIBLE_DEVICES can remap device ordinals.
        info["gpu_inventory"] = query(
            "nvidia-smi", "--query-gpu=index,name,compute_cap,driver_version,memory.total", "--format=csv"
        )
    return info


def mlp(x, u, v):
    return (x @ u).relu() @ v


def mlp_grad(x, u, v, y):
    return (mlp(x, u, v) - y).square().mean().gradient(u, v)


def mlp_grad_reference(x, u, v, y):
    z = x @ u
    h = np.maximum(0, z)
    d = 2 * (h @ v - y) / y.size
    return x.T @ ((d @ v.T) * (z > 0)), h.T @ d


def normalized(x):
    z = x - x.mean(-1, keepdims=True)
    return z / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-5)


def softmax(x):
    z = np.exp(x - x.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def rk4(x, rates):
    def dx(v):
        return rates * v * (1 - v)

    for _ in range(3):
        a = dx(x)
        b = dx(x + a * 0.05)
        c = dx(x + b * 0.05)
        d = dx(x + c * 0.1)
        x = x + (a + 2 * (b + c) + d) * (0.1 / 6)
    return x


def workloads():
    # Keep both orientations. One has contiguous reduction loads, the other
    # trades strided reads for easier reuse across adjacent output lanes.
    yield (
        "tiny",
        "f8",
        [(32,), (32, 2)],
        lambda x, w: (x.exp().reshape(32, 1) * w).sum(0),
        lambda x, w: np.exp(x) @ w,
    )
    yield "linear", "f8", [(4096,), (16, 4096)], lambda x, w: (w * (x * 2)).sum(1), lambda x, w: w @ (x * 2)
    yield (
        "quadrature",
        "f8",
        [(2048,), (2048, 24)],
        lambda x, w: (x.sin().reshape(2048, 1) * w).sum(0),
        lambda x, w: np.sin(x) @ w,
    )
    yield (
        "radial",
        "f4",
        [(4096,), (32, 4096)],
        lambda x, w: (w * (-x.square()).exp()).sum(1),
        lambda x, w: w @ np.exp(-x * x),
    )
    yield (
        "batched",
        "f8",
        [(6, 768), (6, 768, 12)],
        lambda x, w: (x.tanh().unsqueeze(2) * w).sum(1),
        lambda x, w: np.einsum("bi,bij->bj", np.tanh(x), w),
    )
    yield "large", "f8", [(32768,), (8, 32768)], lambda x, w: (x.exp() * w).sum(1), lambda x, w: w @ np.exp(x)
    yield (
        "gradient",
        "f8",
        [(3072, 12), (12,)],
        lambda x, w: (x @ w).exp().sum().gradient(w),
        lambda x, w: (x.T @ np.exp(x @ w),),
    )
    yield "gram", "f8", [(512, 32)], lambda x: x.T @ x, lambda x: x.T @ x
    yield "ode", "f8", [(4096,), (4096,)], rk4, rk4
    yield (
        "stencil",
        "f4",
        [(128, 130)],
        lambda x: x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2],
        lambda x: np.diff(x, n=2, axis=1),
    )
    yield "layernorm", "f4", [(128, 256)], lambda x: x.layernorm(), normalized
    yield (
        "attention",
        "f4",
        [(4, 64, 32)] * 3,
        lambda q, k, v: ((q @ k.transpose(-2, -1)) * (32**-0.5)).softmax() @ v,
        lambda q, k, v: softmax((q @ k.swapaxes(-2, -1)) * (32**-0.5)) @ v,
    )
    yield (
        "conv",
        "f4",
        [(2, 4, 18, 18), (8, 4, 3, 3)],
        lambda x, w: x.conv2d(w).relu(),
        lambda x, w: np.maximum(
            0, np.einsum("bcxyij,ocij->boxy", np.lib.stride_tricks.sliding_window_view(x, (3, 3), (2, 3)), w)
        ),
    )
    yield "inference", "f4", [(32, 256), (256, 512), (512, 128)], mlp, lambda x, u, v: np.maximum(0, x @ u) @ v
    yield "training", "f4", [(32, 32), (32, 64), (64, 16), (32, 16)], mlp_grad, mlp_grad_reference
    yield (
        "affine",
        "f4",
        [(128, 128), (128, 128), (128,)],
        lambda x, w, b: (x @ w + b).relu(),
        lambda x, w, b: np.maximum(x @ w + b, 0),
    )
    yield (
        "residual",
        "f8",
        [(64, 128), (128, 80), (64, 80)],
        lambda x, w, y: (x @ w) * 0.125 + y,
        lambda x, w, y: (x @ w) * 0.125 + y,
    )
    yield "outer", "f8", [(2048,), (16, 2048)], lambda x, w: x.sin() * w, lambda x, w: np.sin(x) * w
    yield (
        "inner",
        "f8",
        [(2048,), (2048, 16)],
        lambda x, w: x.sin().unsqueeze(1) * w,
        lambda x, w: np.sin(x)[:, None] * w,
    )
    yield "square", "f4", [(32768,), (8, 32768)], lambda x, w: x.square() * w, lambda x, w: x**2 * w
    yield "energy", "f8", [(4, 8192)], lambda x: x.square().sum(-1), lambda x: (x * x).sum(-1)
    yield "integral", "f8", [(8, 4096)], lambda x: x.exp().sum(-1), lambda x: np.exp(x).sum(-1)
    yield "wide_norm", "f4", [(16, 8192)], lambda x: x.layernorm(), normalized
    yield "long_norm", "f8", [(5, 65537)], lambda x: x.square().sum(-1), lambda x: (x * x).sum(-1)
    yield "log_sum", "f8", [(7, 4099)], lambda x: (x + 1.5).log().sum(-1), lambda x: np.log(x + 1.5).sum(-1)
    yield (
        "reciprocal",
        "f4",
        [(512, 4099)],
        lambda x: (x + 1.5).reciprocal().sum(-1),
        lambda x: np.reciprocal(x + 1.5).sum(-1),
    )
    yield (
        "bias_sum",
        "f4",
        [(257, 3079), (3079,)],
        lambda x, b: (x - b).exp().sum(-1),
        lambda x, b: np.exp(x - b).sum(-1),
    )
    # Each threshold selects a different subset of a shared, irregular row.
    # The partitioner can split the sum and independently store the transform.
    yield (
        "thresholds",
        "f8",
        [(4, 1, 3001), (3001,), (1, 11, 1)],
        lambda x, tags, limits: (tags < limits).where((x + 1.5).log(), 0.0).sum(-1),
        lambda x, tags, limits: np.where(tags < limits, np.log(x + 1.5), 0.0).sum(-1),
    )
    # Explicit padding is part of the mathematical result. A scheduling
    # extension of the loop must not introduce more exp(0) terms.
    yield (
        "masked_sum",
        "f4",
        [(129, 1031)],
        lambda x: x.pad(((0, 0), (0, 7))).exp().sum(-1),
        lambda x: np.exp(np.pad(x, ((0, 0), (0, 7)))).sum(-1),
    )


def samples(case):
    _, dtype, shapes, _, reference = case
    rng = np.random.default_rng(4137)
    for _ in range(2):
        args = tuple(rng.uniform(-0.25, 0.25, shape).astype(dtype) for shape in shapes)
        yield args, reference(*(a.astype(np.float64) for a in args))


def as_tuple(out):
    return tuple(out) if isinstance(out, (list, tuple)) else (out,)


def prepare(stack, case, data, device, policy):
    _, dtype, _, fn, _ = case
    options = {} if policy == "env" else {"partition": policy}
    rt = stack.enter_context(pg.create(device=device, **options))
    inputs = [tuple(rt.Tensor(a).realize() for a in args) for args, _ in data]
    assert all(t.device == device for args in inputs for t in args)
    run = rt.jit(fn)
    stack.callback(run.reset)
    # Count the warm-up kernels. A replayed CUDA graph counts as a single call.
    before = rt.GlobalCounters.kernel_count
    start = time.perf_counter_ns()
    run(*inputs[0])
    kernels = rt.GlobalCounters.kernel_count - before
    run(*inputs[0])
    capture_ms = (time.perf_counter_ns() - start) / 1e6
    if not run.captured or run.schedule_count <= 0:
        raise RuntimeError(f"{case[0]} failed to capture")
    error = 0.0
    tol = 1e-4 if dtype == "f4" else 1e-9
    for args, (_, expected) in zip(inputs, data):
        out = run(*args)
        if len(as_tuple(out)) != len(as_tuple(expected)):
            raise ValueError(f"{case[0]} returned the wrong number of outputs")
        for t, ref in zip(as_tuple(out), as_tuple(expected)):
            actual = t.numpy()
            if actual.shape != np.shape(ref) or actual.dtype != np.dtype(dtype) or not np.isfinite(actual).all():
                raise ValueError(f"{case[0]} expected finite {dtype} {np.shape(ref)}, got {actual.dtype} {actual.shape}")
            np.testing.assert_allclose(actual, ref, rtol=tol, atol=tol)
            error = max(error, float(abs(actual - ref).max()))

    def block(n, *, split_readback=False):
        start = time.perf_counter_ns()
        for i in range(n):
            result = run(*inputs[i % 2])
        # CPU workers have joined here. CUDA may still be executing the block.
        if split_readback:
            replay = time.perf_counter_ns()
        # Include one full readback per timed block on every backend.
        for t in as_tuple(result):
            t.numpy()
        wall_us = (time.perf_counter_ns() - start) / n / 1000
        return (wall_us, (replay - start) / n / 1000) if split_readback else wall_us

    return block, dict(capture_ms=capture_ms, kernels=kernels, max_abs_error=error)


def optimizer(name):
    if name == "env":
        return contextlib.nullcontext()
    if name in ("static", "heuristic"):
        return pg.Context(BEAM=0, NOOPT=0, POLY_TUNE=name)
    kind, _, size = name.partition("=")
    if kind not in ("beam", "tune") or not size.isdecimal() or not 1 <= int(size) < 2**31:
        raise ValueError("use env, heuristic, static, beam=N or tune=N with a positive integer N")
    if kind == "tune" and int(size) > 8:
        raise ValueError("tune=N supports at most eight alternatives")
    return pg.Context(BEAM=int(size) if kind == "beam" else 0, NOOPT=0, POLY_TUNE=int(size) if kind == "tune" else 0)


def measure(case, args, index):
    data = list(samples(case))
    partitions, methods = args.partition.split(","), args.optimizer
    count = max(len(partitions), len(methods))
    settings = {}
    for i in range(count):
        partition, method = partitions[i % len(partitions)], methods[i % len(methods)]
        label = partition if method == "env" else f"{partition}/{method}"
        settings[label] = partition, method
    arms = list(settings)
    with contextlib.ExitStack() as stack:
        runners, details = {}, {}
        for arm in arms[:: (-1) ** (index + args.offset)]:
            partition, method = settings[arm]
            with optimizer(method):
                runners[arm], details[arm] = prepare(stack, case, data, args.device, partition)
        rows, replay_rows = [], []
        cpu = args.device == "CPU"
        gc.collect()
        gc.disable()
        try:
            for i in range(args.pairs + 2):
                row, replay = {}, {}
                for arm in arms[:: (-1) ** (i + index + args.offset)]:
                    with optimizer(settings[arm][1]):
                        if cpu:
                            row[arm], replay[arm] = runners[arm](args.batch, split_readback=True)
                        else:
                            row[arm] = runners[arm](args.batch)
                if i >= 2:
                    rows.append([row[arm] for arm in arms])
                    if cpu:
                        replay_rows.append([replay[arm] for arm in arms])
        finally:
            gc.enable()
    t = np.array(rows)
    print(
        f"{case[0]:12s}",
        " ".join(
            f"{a} {np.median(t[:, i]):9.2f} µs ({details[a]['kernels']} kernels, "
            f"{details[a]['capture_ms']:.1f} ms capture)" for i, a in enumerate(arms)
        ),
        end="",
    )
    if len(arms) == 2:
        print(f" {100 * np.median(t[:, 1] / t[:, 0] - 1):+7.2f}%", end="")
    if cpu:
        print("  CPU replay (µs)", *(f"{v:.2f}" for v in np.median(replay_rows, axis=0)), end="")
    print(flush=True)
    # Capture order alternates. Keep the sample column order explicit in JSON.
    result = dict(name=case[0], dtype=case[1], shapes=case[2], arms=arms, details=details, samples_us=rows)
    if cpu:
        result["replay_us"] = replay_rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["CPU", "CUDA"], default="CPU")
    parser.add_argument("--partition", choices=["base,cost", "base", "cost", "env"], default="base,cost")
    parser.add_argument(
        "--optimizer",
        nargs="+",
        default=["env"],
        help="One method for both runs or a pair in partition order. Choose env, heuristic, static, beam=N or tune=N.",
    )
    parser.add_argument("--cases", nargs="+", choices=[case[0] for case in workloads()])
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--offset", type=int, default=0, help="Reverse the first trial on odd offsets.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch < 1 or args.pairs < 1:
        parser.error("batch and pairs must be positive")
    if len(args.optimizer) > 2 or len(set(args.optimizer)) != len(args.optimizer):
        parser.error("provide one optimizer or two distinct optimizers")
    for method in args.optimizer:
        try:
            optimizer(method)
        except ValueError as exc:
            parser.error(str(exc))
    lib = Path(get_lib()._name).resolve()
    env = {
        k: os.getenv(k)
        for k in ("POLY_PARTITION", "POLY_PARTITION_MAX_BYTES", "BEAM", "BEAM_COMPARE", "POLY_TUNE",
                  "NOOPT", "POLY_KERNELS", "CC", "NUM_CPU_THREADS", "POLY_CPU_ORDERED_REDUCTIONS",
                  "POLY_CACHE", "CACHELEVEL", "IGNORE_BEAM_CACHE", "THREADS", "POLY_CPU_ARCH",
                  "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
    }
    report = dict(
        args=vars(args),
        library=str(lib),
        sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        env=env,
        host=host_info(args.device),
        results=[],
    )
    print(args.device, lib, report["sha256"], env, report["host"], flush=True)
    for i, case in enumerate(workloads()):
        if args.cases is None or case[0] in args.cases:
            report["results"].append(measure(case, args, i))
            if args.output:
                args.output.write_text(json.dumps(report, default=str, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
