"""Check native and Wasm renderers against independent PyTorch CPU expressions and gradients."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

import bench_renderers as bench


def reference(name, x, *args):
    if name in ("muladd", "custom"):
        return torch.addcmul(args[1], x, args[0])
    if name in ("rmsnorm", "rms_custom", "rms_small"):
        return F.rms_norm(x, (x.shape[-1],), args[0], eps=1e-5)
    if name in ("dot127", "dot128"):
        return torch.einsum("ij,ij->i", x, args[0])
    if name in ("softmax", "softmax_shift"):
        return F.softmax(x, dim=-1)
    if name == "swiglu":
        return F.silu(x) * args[0]
    if name in ("gemm", "tail"):
        return torch.mm(x, args[0])
    if name == "projection":
        return F.relu(F.linear(x.flatten(0, -2), *args))
    if name == "attention":
        return F.scaled_dot_product_attention(x, *args)
    if name == "strided":
        return torch.einsum("ijk,j->ik", x, args[0].flatten())
    if name == "batched":
        return torch.einsum("bij,mj->bim", x, args[0].squeeze(0))
    if name == "ffn":
        g, u, d = args
        return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)
    raise ValueError(name)


def wasm(name, xs, shape, cotangent, kernels):
    worker = Path(__file__).with_name("check_wasm_gradients.mjs").resolve()
    request = dict(name=name, shapes=[x.shape for x in xs], output=shape,
                   kernels=kernels, backward=cotangent is not None)
    with tempfile.TemporaryDirectory(dir=bench.ROOT / "temp") as tmp:
        folder = Path(tmp)
        shapes = [shape]
        for i, x in enumerate(xs):
            x.tofile(folder / f"input{i}")
        if cotangent is not None:
            cotangent.tofile(folder / "seed")
            shapes.extend(request["shapes"])
        subprocess.run([os.environ.get("NODE", "node"), worker], cwd=folder,
                       input=json.dumps(request), text=True, check=True, timeout=120)
        return [np.fromfile(folder / f"output{i}", np.float32).reshape(s) for i, s in enumerate(shapes)]


def run(lib, name, seed, backend):
    rng = np.random.default_rng(seed + 1)
    errors = []
    for xs, oracle in bench.fixtures(name, seed):
        tx = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
        y = reference(name, *tx)
        np.testing.assert_allclose(y.detach().numpy(), oracle, rtol=1e-11, atol=1e-11)
        cotangent, refs = None, []
        # Both custom kernels are forward-only. The algebraic controls cover gradients.
        if name not in ("custom", "rms_custom"):
            cotangent = rng.uniform(-1, 1, oracle.shape).astype(np.float32)
            refs = torch.autograd.grad(y, tx, torch.from_numpy(cotangent).double())
        if lib is None:
            results = wasm(name, xs, oracle.shape, cotangent, backend == "pg-wasm")
        else:
            inputs = [lib.Tensor(x) for x in xs]
            out = bench.workload(name, lib)(*inputs)
            grads = [] if cotangent is None else out.gradient(*inputs, gradient=lib.Tensor(cotangent))
            results = [t.numpy() for t in (out, *grads)]
        for actual, ref in zip(results, [oracle, *(g.numpy() for g in refs)], strict=True):
            errors.append(bench.check(actual, ref))
    return errors


def native(backend, root):
    pg = backend.startswith("pg-")
    x86 = backend.endswith("-x86")
    sys.path.insert(0, str(root))
    device = "X86" if pg and x86 else "CPU"
    os.environ.update(DEV=device if pg else "CPU:X86" if x86 else "CPU:CLANG",
                      NUM_CPU_THREADS="1", THREADS="0", BEAM="0", NOOPT="0")
    if pg:
        os.environ.update(POLY_DEV=device, POLY_LIB=str(bench.LIB), POLY_KERNELS="0")
    lib = importlib.import_module("polygrad" if pg else "tinygrad")
    if Path(lib.__file__).resolve().parents[1] != root or lib.Device.DEFAULT != device:
        raise RuntimeError(f"unexpected backend {lib.__file__} {lib.Device.DEFAULT}")
    if pg:
        if Path(lib._ffi._lib._name).resolve() != bench.LIB.resolve():
            raise RuntimeError("unexpected Polygrad library")
    else:
        renderer = type(lib.Device[device].renderer).__name__
        if renderer != ("X86Renderer" if x86 else "ClangRenderer"):
            raise RuntimeError(f"unexpected renderer {renderer}")
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backends = ("pg-clang", "pg-x86", "tg-clang", "tg-x86", "pg-wasm", "pg-wasm-generic")
    parser.add_argument("--backend", choices=backends, required=True)
    parser.add_argument("--tinygrad", type=Path, default=bench.ROOT / "references/tinygrad_head")
    parser.add_argument("--case", choices=bench.SHAPES, action="append")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    torch.set_num_threads(1)
    pg = args.backend.startswith("pg-")
    root = bench.ROOT / "py" if pg else args.tinygrad.resolve()
    lib = None if args.backend.startswith("pg-wasm") else native(args.backend, root)
    print(f"{args.backend} {bench.revision(bench.ROOT if pg else root)} torch {torch.__version__} seed {args.seed}")
    total = 0
    for name in args.case or bench.SHAPES:
        errors = run(lib, name, args.seed, args.backend)
        total += len(errors)
        print(f"{name:14} {len(errors):2} arrays  {max(errors):.3g} max absolute error", flush=True)
    print(f"{total} arrays passed")


if __name__ == "__main__":
    main()
