"""Small independent execution oracles. Run each cache phase in a new process."""
import argparse
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def compare(outputs, references):
    assert len(outputs) == len(references)
    for position, (tensor, reference) in enumerate(zip(outputs, references)):
        actual, expected = tensor.numpy(), np.asarray(reference)
        assert tuple(tensor.shape) == actual.shape == expected.shape, (position, actual.shape, expected.shape)
        assert actual.dtype == expected.dtype, (position, actual.dtype, expected.dtype)
        if expected.dtype.kind in 'biu':
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5, equal_nan=True)
        if expected.size == 1:
            np.testing.assert_equal(tensor.item(), actual.item())


def check_gradient_callback(runtime):
    """Allocation inside one derivative must preserve the other branch's saved values."""
    from polygrad.uop.ops import KernelInfo, UOp

    def identity(out, src):
        i = UOp.range(out.ctx, out.numel(), 0)
        return out[i].store(src[i]).end(i).sink(arg=KernelInfo(name='saved_input'))

    t = runtime.Tensor
    trigger = t([1., 2.]) + 4

    def backward(g, call):
        trigger.realize()
        return None, g

    w, y = t([10., 20.]), t([3., 4.])
    a, b = t([1., 2., 3., 4.]).realize(), t([5., 6., 7., 8.]).realize()
    x = t.empty((2,), dtype='float32').custom_kernel(w, fxn=identity, grad_fxn=backward)[0]
    a[:2] *= x
    b[:2] *= y
    loss = a.square().sum() + b.square().sum()
    dw, dy = loss.gradient(w, y)
    compare((loss, dw, dy), (np.float32(2639), np.array([20, 160], np.float32),
                             np.array([150, 288], np.float32)))


def check_symbolic_replay(runtime):
    n = runtime.Variable('n_replay', 1, 8)

    @runtime.jit
    def prefix(batch):
        x = batch['values'][0]
        y = (x.shrink(((0, batch['length']),)) + 1).realize()
        return x, y, y.sum().realize()

    for k in (3, 4, 7, 2):
        values = np.arange(8, dtype=np.float32) + k
        x = runtime.Tensor(values).realize()
        batch = {'values': [x], 'length': n.bind(k)}
        alias, y, total = prefix(batch if k in (3, 4) else dict(reversed(list(batch.items()))))
        runtime.collect()
        assert alias is x
        # A stale extent can leave the captured sum correct but break the downstream reduction.
        assert y.sum().item() == total.item() == (values[:k] + 1).sum()
    prefix.reset()


def check_storage(runtime, seed):
    rng = np.random.default_rng(seed)
    for n in (3, 5, 6, 9):
        old = rng.integers(1, 8, size=n).astype(np.float32)
        scale = rng.integers(-4, 5, size=(n+1)//2).astype(np.float32)
        source = runtime.Tensor(old.copy())
        z, x = source.clone(), runtime.Tensor(scale.copy()).realize()
        z[::2] *= x
        loss = z.square().sum()
        grad, = loss.gradient(x)
        runtime.collect()
        expected = old.copy()
        expected[::2] *= scale
        compare((loss, grad, source), (np.square(expected).sum(), 2*old[::2]**2*scale, old))

        # Equal parameter expressions need distinct derivatives before their
        # first write. Equal gradients can share work until one accumulator changes.
        data = runtime.Tensor(old.copy()).realize()
        a, b = data * .5, data * .5
        if n % 2:
            a.realize(b)
        a.is_param_(True)
        b.is_param_(True)
        (a + 3*b).sum().backward()
        compare((a.grad, b.grad), (np.ones_like(old), np.full_like(old, 3)))
        a.grad = b.grad = None
        ((a + b) * data.square()).sum().backward()
        if n % 2:
            a.grad.realize(b.grad)
        (a * data.square()).sum().backward()
        a.grad.realize(b.grad)
        runtime.collect()
        compare((a.grad, b.grad), (2*old**2, old**2))

    offset = runtime.Variable('offset_replay', 0, 8)

    @runtime.jit
    def views(x):
        return x[:1], x.bitcast('int32'), x+1

    for j in (0, 2, 4, 8):
        data = rng.integers(-32, 32, size=(12, 2)).astype(np.float32)
        start = offset.bind(j)
        results = views(runtime.Tensor(data.copy()).realize().shrink(((start,start+4),(0,2))))
        runtime.collect()
        window = data[j:j+4]
        compare(results, (window[:1], window.view(np.int32), window+1))
    views.reset()


def check_write(runtime, rng, n, stride, ready, clone, op, square, grad_first):
    old = rng.integers(-5, 6, n).astype(np.float32)
    source = runtime.Tensor(old.copy())
    if ready:
        source.realize()
    z = source.clone() if clone else source
    idx = slice(None, None, stride)
    a = rng.integers(-5, 6, old[idx].size).astype(np.float32)
    x = runtime.Tensor(a.copy()).realize()
    expected = old.copy()
    if op == 'mul':
        z[idx] *= x
        expected[idx] *= a
        derivative = old[idx]
    elif op == 'add':
        z[idx] += x
        expected[idx] += a
        derivative = np.ones_like(a)
    else:
        z[idx] = x*x
        expected[idx] = a*a
        derivative = 2*a
    loss = z.square().sum() if square else z.sum()
    grad, = loss.gradient(x)
    runtime.collect()
    if square:
        derivative = derivative * 2 * expected[idx]
    if grad_first:
        grad.realize()
    # Small integers keep both evaluation orders exact, including the reduction.
    assert loss.item() == (np.square(expected).sum() if square else expected.sum())
    np.testing.assert_array_equal(grad.numpy(), derivative)
    np.testing.assert_array_equal(z.numpy(), expected)
    if clone:
        np.testing.assert_array_equal(source.numpy(), old)


def check_seed(runtime, rng, n, view, second, ready, read, reset, dtype, op):
    ref = rng.integers(1, 8, n).astype(dtype)
    src = runtime.Tensor(ref.copy() if view == 'plain' else np.concatenate((ref, ref)))
    if ready:
        src.realize()
    g = src if view == 'plain' else src[:n]
    if view == 'contiguous':
        g = g.contiguous()
    x = runtime.Tensor(np.full(n, 2, dtype)).realize()
    y = runtime.Tensor(np.full(n, 3, dtype)).realize() if second else 2.
    z = x+y if op == 'add' else x*y
    targets = [(x, 1 if op == 'add' else (3 if second else 2))]
    if second:
        targets.append((y, 1 if op == 'add' else 2))
    runs = 0
    for i in range(3):
        if reset and i == 1:
            for t, _ in targets:
                t.grad = None
            runs = 0
        z.backward(g)
        runs += 1
        if read == 'first':
            x.grad.realize()
        elif read == 'last':
            t, scale = targets[-1]
            np.testing.assert_array_equal(t.grad.numpy(), ref*runs*scale)
    runtime.collect()
    for t, scale in targets:
        np.testing.assert_array_equal(t.grad.numpy(), ref*runs*scale)
    np.testing.assert_array_equal(g.numpy(), ref)


def check_write_matrix(runtime, device, seed):
    rng = np.random.default_rng(seed)
    flag = (False, True)
    writes = product((3, 4, 5, 6, 7, 9), (2, 3), flag, flag, ('mul', 'add', 'set'), flag, flag)
    seeds = product((1, 2, 7), ('plain', 'slice', 'contiguous'), flag, flag,
                    ('none', 'first', 'last'), flag, (np.float32, np.float64), ('add', 'mul'))
    for fn, cases in ((check_write, writes), (check_seed, seeds)):
        for index, case in enumerate(cases, 1):
            try:
                fn(runtime, rng, *case)
            except Exception as error:
                raise AssertionError((device, seed, fn.__name__, index, case)) from error
        print(device, seed, fn.__name__, index, 'passed', flush=True)


def check_graphs(runtime, seed, count):
    """Compare random graphs and gradients with NumPy forward differentiation."""
    rng = np.random.default_rng(seed)
    for i in range(count):
        shape = (int(rng.integers(2, 6)), int(rng.integers(2, 8)))
        a = rng.integers(-8, 9, shape).astype(np.float32) / 8
        x = z = runtime.Tensor(a.copy())
        # Propagate every input basis direction forward. The final row sums
        # give the exact reverse derivative, including duplicated indices.
        jac = np.eye(a.size, dtype=a.dtype).reshape((-1, *shape))
        ops = rng.choice(['transpose', 'square', 'affine', 'flip', 'slice', 'repeat', 'center'],
                         size=int(rng.integers(3, 7))).tolist()
        print('graph', seed, i, shape, ops, flush=True)
        for op in ops:
            if op == 'transpose':
                z, a, jac = z.transpose(0, 1), a.T, jac.swapaxes(1, 2)
            elif op == 'square':
                z, a, jac = z.square(), a*a, jac*(2*a)
            elif op == 'affine':
                z, a, jac = z*0.5+0.25, a*0.5+0.25, jac*0.5
            elif op == 'flip':
                z, a, jac = z.flip(1), a[:, ::-1], jac[:, :, ::-1]
            elif op == 'slice':
                z, a, jac = z[::2], a[::2], jac[:, ::2]
            elif op == 'repeat':
                z, a, jac = z.repeat(2, 1), np.tile(a, (2, 1)), np.tile(jac, (1, 2, 1))
            else:
                z = (z - z.mean(0, keepdim=True))*0.5
                a = (a - a.mean(0, keepdims=True))*0.5
                jac = (jac - jac.mean(1, keepdims=True))*0.5
        loss = z.sum()
        grad, = loss.gradient(x)
        compare((loss, grad, z), (a.sum(), jac.sum((1, 2)).reshape(shape), a))

    # The polynomial can contract differently in a reduction and its mask.
    # Both functions preserve column order on [-1, 1]. Jitter breaks exact
    # binary products while leaving a gap of at least 1/n between ranks.
    rng = np.random.default_rng(seed)
    for n in (16, 127):
        rank = rng.random((n, 48)).argsort(0)
        for dtype in (np.float32, np.float64):
            a = ((rank + rng.random(rank.shape)*0.5)*(2/n) - 1).astype(dtype)
            for op in ('min', 'max'):
                x, d = runtime.Tensor(a.copy()), runtime.Tensor(np.zeros_like(a))
                for h in (x*1.1 + x*x*0.3, x + x.var(0, keepdim=True)):
                    grad, = getattr(h+d, op)(0).sum().gradient(d)
                    compare((grad,), ((a == getattr(a, op)(0)).astype(dtype),))


def check(device, seed, examples, graphs_only):
    from polygrad import Context, Runtime

    with Runtime(device=device) as runtime:
        check_graphs(runtime, seed, 8*examples)
        if graphs_only:
            return
        check_gradient_callback(runtime)
        check_storage(runtime, seed)

    policies = [(1, 0, 0), (0, 0, 0), (0, 'static', 0), (0, 2, 0), (0, 0, 1)]
    if device == 'INTERP':
        policies = policies[:1]
    for noopt, tune, beam in policies:
        with Context(NOOPT=noopt, BEAM=beam, POLY_TUNE=tune):
            # Repeat identical input programs across policies.
            rng = np.random.default_rng(seed)
            with Runtime(device=device, kernels=False) as runtime:
                t = runtime.Tensor
                check_symbolic_replay(runtime)
                for index in range(examples if not beam else min(examples, 2)):
                    n = int(rng.choice([31, 33, 63, 65, 127, 129, 1025]))
                    shape = (int(rng.integers(1, 5)), n)
                    print(device, seed, index, shape, noopt, tune, beam, flush=True)
                    a = rng.integers(-8, 9, shape, dtype=np.int32)
                    b = rng.integers(1, 5, shape, dtype=np.int32)
                    x, y = t(a).realize(), t(b).realize()
                    if index == 0:
                        bad = b.copy()
                        bad.flat[-1] = 0
                        try:
                            (x // t(bad).realize()).numpy()
                        except RuntimeError as error:
                            assert 'division' in str(error) or 'zero' in str(error), error
                        else:
                            raise AssertionError('active zero divisor did not fail')
                        runtime.collect()
                    compare((x // y, x % y, x < y, (x * y).sum(-1)),
                            (a // b, a % b, a < b, (a * b).sum(-1, dtype=np.int32)))

                    @runtime.jit
                    def f(batch):
                        left, right = batch['x'], batch['y']
                        z = (left-right)*right
                        return left, z.sum(-1).realize(), z.max(-1).realize()

                    for i in range(3):
                        u = rng.normal(size=shape).astype(np.float32)
                        v = rng.normal(size=shape).astype(np.float32)
                        batch = dict(x=t(u), y=t(v))
                        z = (u-v)*v
                        out = f(batch if i != 2 else dict(reversed(list(batch.items()))))
                        assert out[0] is batch['x']
                        compare(out, (u, z.sum(-1), z.max(-1)))
                    f.reset()
                    if not beam or index == 0:
                        z, w = t(u).realize(), t(v[:, :2].copy())
                        z[:, :2] *= w
                        loss = z.square().sum()
                        loss.backward()
                        runtime.collect()
                        expected = u.copy()
                        expected[:, :2] *= v[:, :2]
                        grad = 2 * expected[:, :2] * u[:, :2]
                        if index % 2:
                            compare((w.grad, loss), (grad, np.square(expected).sum()))
                        else:
                            compare((loss, w.grad), (np.square(expected).sum(), grad))

                # Avoid losing output boundaries, int64 low bits, or infinities in a float32 comparison.
                wide = np.array([2**44+1, 2**44+3], dtype=np.int64)
                special = np.array([np.nan, -np.inf, np.inf, 0.], dtype=np.float32)
                compare((t(wide)+1, t(special).realize()), (wide+1, special))
                if beam:
                    assert t(np.ones(8191, np.float32)).sum().item() == 8191


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=20261221)
    parser.add_argument('--examples', type=int, default=4)
    parser.add_argument('--devices', nargs='+', default=['CPU', 'INTERP'])
    parser.add_argument('--worker')
    parser.add_argument('--graphs-only', action='store_true')
    parser.add_argument('--write-matrix', action='store_true')
    parser.add_argument('--cpu-cc', nargs='*', default=os.environ.get('INVARIANT_CC', '').split())
    args = parser.parse_args()
    if args.worker:
        check(args.worker, args.seed, args.examples, args.graphs_only)
        if args.write_matrix:
            from polygrad import Runtime
            with Runtime(device=args.worker) as runtime:
                check_write_matrix(runtime, args.worker, args.seed)
    else:
        with tempfile.TemporaryDirectory() as directory:
            for device in args.devices:
                if device == 'CPU':
                    for i, compiler in enumerate(args.cpu_cc):
                        root = Path(directory) / f'cpu-{i}'
                        root.mkdir()
                        env = dict(os.environ, HOME=str(root), XDG_CACHE_HOME=str(root), CC=compiler, DEV=device)
                        subprocess.run([compiler, '--version'], check=True)
                        subprocess.run([sys.executable, __file__, '--worker', device, '--graphs-only',
                                        '--seed', str(args.seed), '--examples', str(args.examples)], env=env, check=True)
                for i, phase in enumerate(['1'] if device == 'INTERP' else ['1', '1', '0']):
                    root = Path(directory) / device
                    root.mkdir(exist_ok=True)
                    env = dict(os.environ, HOME=str(root), XDG_CACHE_HOME=str(root), CACHELEVEL='2',
                               BEAM_PADTO=phase, IGNORE_BEAM_CACHE='0', DEV=device)
                    command = [sys.executable, __file__, '--worker', device, '--seed',
                               str(args.seed), '--examples', str(args.examples)]
                    if i == 0 and device in ('CPU', 'INTERP'):
                        command.append('--write-matrix')
                    subprocess.run(command, env=env, check=True)
