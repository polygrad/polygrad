"""Measure resident FP32 workloads in isolated processes. See bench/README.md."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "build/libpolygrad.so"
WASM = ROOT / "js/wasm/core.sync.js"
DISTINCT = "tg-wasm-distinct"
BACKENDS = ("pg-clang", "tg-clang", "pg-x86", "tg-x86", "pg-wasm", DISTINCT, "pg-wasm-generic")
WASM_APIS = ("pg-wasm-api", "jax-wasm", "tfjs-wasm")
SHAPES = {
    "muladd": [(65536,)] * 3,
    "custom": [(65536,)] * 3,
    "rmsnorm": [(64, 512), (512,)],
    "rms_custom": [(64, 512), (512,)],
    "dot127": [(1024, 127)] * 2,
    "dot128": [(1024, 128)] * 2,
    "softmax": [(64, 511)],
    "swiglu": [(32, 1024)] * 2,
    "gemm": [(96, 128), (128, 128)],
    "tail": [(13, 127), (127, 61)],
    "projection": [(2, 4, 128), (256, 128), (256,)],
    "attention": [(2, 4, 32, 32), (2, 4, 48, 32), (2, 4, 48, 32)],
    "strided": [(9, 127, 11), (1, 127, 1)],
    "softmax_shift": [(8, 257)],
    "rms_small": [(17, 63), (63,)],
    "batched": [(3, 5, 17), (1, 7, 17)],
    "ffn": [(5, 64), (97, 64), (97, 64), (64, 97)],
}
ATOL, RTOL = 2e-5, 2e-5


def workload(name, lib):
    # The same expression builds the two native graphs and the Tinygrad export.
    # None selects an independent, higher-precision NumPy reference.
    def softmax(x):
        if lib is not None:
            return x.softmax(-1)
        ex = np.exp(x - x.max(axis=-1, keepdims=True))
        return ex / ex.sum(axis=-1, keepdims=True)

    def norm(x, w):
        if lib is None:
            return x / np.sqrt((x*x).mean(axis=-1, keepdims=True) + 1e-5) * w
        if name == "rms_custom":
            # Store a single inverse RMS per row before the broadcast.
            ops = importlib.import_module(lib.__name__ + ".uop.ops")
            rows, width = x.shape

            def inverse(out, a):
                i = ops.UOp.range(rows, 0, ops.AxisType.WEAK)
                k = ops.UOp.range(width, 1, ops.AxisType.WEAK)
                sq = a[i, k] * a[i, k]
                total = sq.reduce(k, arg=ops.Ops.ADD)
                scale = (total * (1.0 / width) + 1e-5).sqrt().reciprocal()
                return out[i].store(scale).end(i).sink(arg=ops.KernelInfo(name="bench_inv_rms"))

            inv = lib.Tensor.empty(rows, dtype=x.dtype).custom_kernel(x, fxn=inverse)[0]
            return x * inv.reshape(rows, 1) * w
        return x * ((x*x).mean(-1, keepdim=True) + 1e-5).rsqrt() * w

    def custom(x, y, z):
        if lib is None:
            return x*y + z
        ops = importlib.import_module(lib.__name__ + ".uop.ops")

        def kernel(out, a, b, c):
            # Tinygrad HEAD changed the default axis type. All lanes here are independent.
            i = ops.UOp.range(out.numel(), 0, ops.AxisType.WEAK)
            return out[i].store(a[i]*b[i] + c[i]).end(i).sink(arg=ops.KernelInfo(name="bench_muladd"))

        return lib.Tensor.empty(*x.shape, dtype=x.dtype).custom_kernel(x, y, z, fxn=kernel)[0]

    def silu(x):
        return x / (1 + np.exp(-x)) if lib is None else x.silu()

    def transpose(x):
        return x.swapaxes(-1, -2) if lib is None else x.transpose(-1, -2)

    return {
        "muladd": lambda x, y, z: x*y + z,
        "custom": custom,
        "rmsnorm": norm,
        "rms_custom": norm,
        "dot127": lambda x, y: (x*y).sum(-1),
        "dot128": lambda x, y: (x*y).sum(-1),
        "softmax": softmax,
        "swiglu": lambda x, y: silu(x) * y,
        "gemm": lambda x, w: x @ w,
        "tail": lambda x, w: x @ w,
        "projection": lambda x, w, b: (np.maximum(x.reshape(-1, x.shape[-1]) @ w.T + b, 0) if lib is None
                                       else (x.reshape(-1, x.shape[-1]) @ w.transpose(0, 1) + b).relu()),
        "attention": lambda q, k, v: softmax((q @ transpose(k)) * (q.shape[-1] ** -0.5)) @ v,
        "strided": lambda x, w: (x*w).sum(1),
        "softmax_shift": softmax,
        "rms_small": norm,
        "batched": lambda x, w: x @ transpose(w),
        "ffn": lambda x, g, u, d: (silu(x @ transpose(g)) * (x @ transpose(u))) @ transpose(d),
    }[name]


def fixtures(name, seed=42):
    rng = np.random.default_rng(seed)
    for _ in range(2):
        data = [rng.uniform(-1, 1, shape).astype(np.float32) for shape in SHAPES[name]]
        if name == "softmax_shift":
            # A naive exponentiation overflows. Include ties and a uniform row.
            x = data[0]
            x *= 32
            x[0] = 0
            x[1, ::2] = 32
            x += np.where(np.arange(len(x))[:, None] % 2, 10000, -10000).astype(np.float32)
        if name == "rms_small":
            x = data[0]
            x *= np.geomspace(1e-8, 1, len(x), dtype=np.float32)[:, None]
            x[0] = 0
        if name == "ffn":
            for w in data[1:]:
                w *= w.shape[-1] ** -0.5
        yield data, workload(name, None)(*(x.astype(np.float64) for x in data))


def check(actual, expected):
    if actual.shape != expected.shape or actual.dtype != np.float32:
        raise ValueError(f"got {actual.shape} {actual.dtype}, expected {expected.shape} float32")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("nonfinite workload output")
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False)
    return float(np.max(np.abs(actual - expected)))


def input_hashes(data):
    return [hashlib.sha256(b"".join(x.tobytes() for x in xs)).hexdigest() for xs, _ in data]


def validate_run(row, samples, fingerprints):
    name, case = row["backend"], row["case"]
    scope = ("wasm_api_readback" if name in WASM_APIS else
             "wasm_launches" if "wasm" in name else "python_jit")
    if row["scope"] != scope:
        raise ValueError(f"{name} must report {scope}")
    for key in ("samples_us", "kernel_samples_us") if scope == "python_jit" else ("samples_us",):
        values = row[key]
        if len(values) != samples or not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"invalid {key} for {name}")
    hashes = row["inputs_sha256"]
    if len(hashes) != 2 or hashes[0] == hashes[1] or hashes != fingerprints.setdefault(case, hashes):
        raise ValueError(f"inconsistent input banks for {case}")


def tinygrad_code(fn, target, folder):
    from tinygrad.uop.ops import Ops, UOp
    # Captured programs carry the rendered source and the actual executable.
    # 0.14 wraps LINEAR in CapturedJit. Recent Tinygrad returns a UOp.
    graph = fn.captured if isinstance(fn.captured, UOp) else fn.captured.linear
    for i, program in enumerate(u for u in graph.toposort(enter_calls=True) if u.op is Ops.PROGRAM):
        if target == "x86":
            (folder / f"kernel{i}.bin").write_bytes(program.src[3].arg)
        else:
            (folder / f"kernel{i}.c").write_text(program.src[2].arg)


def native(lib, case, target, data, config, folder):
    inputs = [tuple(lib.Tensor(x).realize() for x in xs) for xs, _ in data]
    fn = lib.TinyJit(workload(case, lib))
    samples, errors = [], []
    counters = lib.GlobalCounters
    device = "X86" if lib.__name__ == "polygrad" and target == "x86" else "CPU"
    for i in range(2 + config["warmup"] + config["samples"]):
        idx = i % 2
        before = counters.kernel_count
        start = time.perf_counter_ns()
        out = fn(*inputs[idx])
        elapsed = (time.perf_counter_ns() - start) / 1000
        count = counters.kernel_count - before
        if out.device != device:
            raise RuntimeError(f"requested {device}, got {out.device}")
        errors.append(check(out.numpy(), data[idx][1]))
        if i == 2:
            kernels = count
        if i >= 2 + config["warmup"]:
            if count != kernels or count < 1:
                raise RuntimeError(f"unstable replay kernel count {count}, expected {kernels}")
            samples.append(elapsed)
    if fn.captured is None or fn.captured is False:
        raise RuntimeError("JIT did not capture")
    # Measure runtime-reported kernel time in a separate pass. DEBUG=2
    # requests synchronous backend timings and can print on every call.
    kernel_samples = []
    with lib.Context(DEBUG=2):
        for i in range(config["warmup"] + config["samples"]):
            before, start = counters.kernel_count, counters.time_sum_s
            out = fn(*inputs[i % 2])
            us = (counters.time_sum_s - start) * 1e6
            if counters.kernel_count - before != kernels or us <= 0:
                raise RuntimeError("missing backend timing or changed kernel count")
            errors.append(check(out.numpy(), data[i % 2][1]))
            if i >= config["warmup"]:
                kernel_samples.append(us)
    if lib.__name__ == "tinygrad":
        tinygrad_code(fn, target, folder)
    return dict(samples_us=samples, kernel_us=statistics.median(kernel_samples), kernel_samples_us=kernel_samples,
                max_abs_err=max(errors), kernels=kernels, scope="python_jit")


def wasm(lib, case, data, config, folder):
    collisions = {}
    if lib is not None:
        from tinygrad_wasm import export_wasm
        xs = [lib.Tensor(x).realize() for x in data[0][0]]
        fn = workload(case, lib)

        def checked(*inputs):
            out = fn(*inputs)
            if out.shape != data[0][1].shape or out.dtype != lib.dtypes.float32:
                raise ValueError(f"unexpected Wasm export {out.shape} {out.dtype}")
            return out

        source, collisions = export_wasm(checked, xs, folder, distinct=config["backend"] == DISTINCT)
        (folder / "net.c").write_text(source)
        subprocess.run([os.environ.get("EMCC", "emcc"), "net.c", "-o", "net.cjs", "-O3", "-msimd128",
                        "-sMODULARIZE=1", "-sEXPORTED_FUNCTIONS=_net,_malloc", "-sEXPORTED_RUNTIME_METHODS=HEAPF32",
                        "-sENVIRONMENT=node"], cwd=folder, check=True)
    for i, (xs, ref) in enumerate(data):
        for j, x in enumerate(xs):
            x.tofile(folder / f"{i}-{j}.f32")
        ref.tofile(folder / f"{i}.f64")
    request = dict(config, shapes=SHAPES[case], output=list(data[0][1].shape), atol=ATOL, rtol=RTOL)
    proc = subprocess.run([os.environ.get("NODE", "node"), Path(__file__).with_suffix(".mjs")], cwd=folder,
                          input=json.dumps(request), text=True, stdout=subprocess.PIPE, check=True)
    return dict(json.loads(proc.stdout), renamed_symbols=collisions)


def worker(folder):
    config = json.loads((folder / "config.json").read_text())
    name, case = config["backend"], config["case"]
    framework, target = name.split("-")[:2]
    if framework == "tg":
        import tinygrad as lib
        actual = type(lib.Device[lib.Device.DEFAULT].renderer).__name__
        want = "X86Renderer" if target == "x86" else "ClangRenderer"
        if actual != want:
            raise RuntimeError(f"requested {want}, got {actual}")
    elif target == "wasm":
        lib = None
    else:
        import polygrad as lib
        if Path(lib._ffi._lib._name).resolve() != Path(config["polygrad_lib"]):
            raise RuntimeError("unexpected Polygrad library")
    if lib and Path(lib.__file__).resolve().parents[1] != Path(os.environ["PYTHONPATH"]).resolve():
        raise RuntimeError(f"unexpected import {lib.__file__}")
    data = list(fixtures(case, config["seed"]))
    hashes = input_hashes(data)
    result = (wasm(lib, case, data, config, folder) if target == "wasm"
              else native(lib, case, target, data, config, folder))
    if input_hashes(data) != hashes:
        raise RuntimeError("workload modified host inputs")
    result["inputs_sha256"] = hashes
    (folder / "result.json").write_text(json.dumps(result, allow_nan=False))


def run_one(args, name, case, folder):
    folder.mkdir(parents=True)
    config = dict(backend=name, case=case, warmup=args.warmup, samples=args.samples, seed=args.seed)
    if name in WASM_APIS:
        config["js_deps"] = str(args.js_deps)
    if name in ("pg-clang", "pg-x86"):
        config["polygrad_lib"] = str(args.polygrad_lib)
    (folder / "config.json").write_text(json.dumps(config))
    if name.startswith("pg-"):
        device = "X86" if name == "pg-x86" else "CPU"
    else:
        device = "CPU:X86" if name == "tg-x86" else "CPU:CLANG"
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLY_")}
    env.update(PYTHONPATH=str(args.tinygrad if name.startswith("tg-") else ROOT / "py"),
               TMPDIR=str(folder), POLY_TMPDIR=str(folder), XDG_CACHE_HOME=str(folder), CACHEDB=str(folder / "cache.db"),
               CC="clang", DEV=device, NUM_CPU_THREADS="1", THREADS="0", JIT="1", DEBUG="0",
               BEAM="0", NOOPT="0", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if name.startswith("pg-"):
        env.update(POLY_LIB=str(args.polygrad_lib), POLY_CACHE="0", POLY_DEBUG_KERNELS="1")
        if name not in ("pg-wasm", "pg-wasm-api"):
            env["POLY_KERNELS"] = "0"
        if name == "pg-x86":
            env["POLY_X86_DUMP_DIR"] = str(folder)
        if name == "pg-clang":
            env["POLY_DUMP_KERNELS"] = "1"
    log = folder / "worker.log"
    with log.open("w") as stream:
        job = subprocess.run([sys.executable, Path(__file__).resolve(), "--worker", folder], env=env, cwd=ROOT,
                             stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout)
    if job.returncode:
        if (folder / "collisions.json").exists():
            names = json.loads((folder / "collisions.json").read_text())
            if name == "tg-wasm":
                raise RuntimeError(f"Tinygrad export symbol collision {names}, see {log}")
        raise RuntimeError(f"worker exit {job.returncode}, see {log}")
    log_text = log.read_text(errors="replace")
    if name == "pg-clang":
        for i, code in enumerate(re.findall(r"^=== KERNEL [^\n]+ ===\n(.*?)^=== END ===", log_text, re.M | re.S)):
            (folder / f"kernel{i}.c").write_text(code)
    row = json.loads((folder / "result.json").read_text())
    if name.startswith("pg-"):
        row["providers"] = sorted(set(re.findall(r"^polygrad: kernel (.+): selected$", log_text, re.M)))
        if row["providers"] and name not in ("pg-wasm", "pg-wasm-api"):
            raise RuntimeError(f"unexpected kernel provider in {log}")
    if name in WASM_APIS:
        return dict(row, median_us=statistics.median(row["samples_us"]))
    suffix = {"wasm": "wasm", "clang": "c", "x86": "bin"}[name.split("-")[1]]
    artifacts = {p.name: p.stat().st_size for p in sorted(folder.glob("*." + suffix))}
    if not artifacts or min(artifacts.values()) < 1:
        raise RuntimeError(f"missing generated .{suffix} in {folder}")
    if suffix == "bin" and shutil.which("objdump"):
        for binary in artifacts:
            with (folder / binary).with_suffix(".asm").open("w") as out:
                subprocess.run(["objdump", "-D", "-b", "binary", "-mi386:x86-64", "-Mintel", "--no-show-raw-insn",
                                binary], cwd=folder, stdout=out, check=True)
    return dict(row, artifacts=artifacts, median_us=statistics.median(row["samples_us"]))


def revision(path):
    if not (path / ".git").exists():
        return None  # Do not attribute an unpacked reference to the parent repository.
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tinygrad", type=Path, default=ROOT / "references/tinygrad_head")
    parser.add_argument("--polygrad-lib", type=Path, default=LIB, help="override native Polygrad library for A/B runs")
    parser.add_argument("--backend", choices=(*BACKENDS, "tg-wasm", *WASM_APIS), action="append",
                        help="repeat to select backends. Default tg-wasm-distinct audits and separates colliding "
                             "export symbols. Use tg-wasm to reject upstream collisions.")
    parser.add_argument("--case", choices=SHAPES, action="append")
    parser.add_argument("--js-deps", type=Path, default=ROOT / "temp/renderer-deps",
                        help="npm install prefix for optional jax-wasm and tfjs-wasm workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=41)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if min(args.samples, args.warmup, args.pairs, args.timeout) < 1 or args.seed < 0:
        parser.error("counts must be positive and seed nonnegative")
    if not args.output or args.output.exists():
        parser.error("supply a new --output directory")
    args.output, args.tinygrad = args.output.resolve(), args.tinygrad.resolve()
    args.polygrad_lib = args.polygrad_lib.resolve()
    args.js_deps = args.js_deps.resolve()
    backends, cases = list(dict.fromkeys(args.backend or BACKENDS)), list(dict.fromkeys(args.case or SHAPES))
    if any(b.startswith("tg-") for b in backends) and not (args.tinygrad / "tinygrad/__init__.py").is_file():
        parser.error("--tinygrad must point to a Tinygrad source checkout")
    args.output.mkdir(parents=True)
    rows = []
    sources = (args.polygrad_lib, WASM, Path(__file__), Path(__file__).with_suffix(".mjs"),
               Path(__file__).with_name("tinygrad_wasm.py"), ROOT / "py/polygrad/uop/ops.py",
               ROOT / "src/renderer/isa/x86.c", ROOT / "src/renderer/cstyle.c",
               Path(__file__).with_name("wasm_frameworks.mjs"))
    if any(b in ("jax-wasm", "tfjs-wasm") for b in backends):
        sources += (args.js_deps / "package-lock.json",)
    tools = ["clang", os.environ.get("NODE", "node"), os.environ.get("EMCC", "emcc")]
    versions = {tool: subprocess.check_output([tool, "--version"], text=True).splitlines()[0]
                for tool in tools if shutil.which(tool)}
    report = dict(polygrad=revision(ROOT), tinygrad=revision(args.tinygrad) if any(b.startswith("tg-") for b in backends) else None,
                  args=vars(args), shapes=SHAPES, atol=ATOL, rtol=RTOL, python=sys.version, host=platform.platform(),
                  affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  rows=rows, versions=versions, numpy=np.__version__,
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()})
    fingerprints = {}
    for i in range(args.pairs):
        for case in cases:
            for name in (backends[::-1] if i % 2 else backends):
                row = dict(pair=i, case=case, backend=name)
                folder = args.output / str(i) / case / name
                try:
                    row.update(run_one(args, name, case, folder))
                    validate_run(row, args.samples, fingerprints)
                    msg = f"{row['median_us']:9.2f} us {row['scope']}  {row['max_abs_err']:.2e} max error"
                    if "kernel_us" in row:
                        msg += f"  {row['kernel_us']:.2f} us native kernels"
                    if row.get("renamed_symbols"):
                        msg += f"  export symbols {row['renamed_symbols']}"
                except (RuntimeError, subprocess.SubprocessError, OSError, ValueError, KeyError) as exc:
                    row["error"] = str(exc)
                    msg = "FAIL " + str(exc)
                rows.append(row)
                print(f"{i} {case:12} {name:16} {msg}", flush=True)
                (args.output / "report.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    sys.exit(main())
