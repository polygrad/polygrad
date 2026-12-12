#!/usr/bin/env python3
"""Compare CPU SVD, QR, symmetric eigh and pinv on fresh NumPy inputs.

Run one engine per process, e.g. PYTHONPATH=py python bench/bench_linalg.py polygrad
or PYTHONPATH=references/tinygrad_latest python bench/bench_linalg.py tinygrad.
Pin the process to one CPU for timing. Only the requested engine is imported.
Timing includes input conversion, computation and synchronous NumPy readback of
all factors. Verification, import time and sample generation are excluded.
The timed suite reports every failing sample and exits with status 3 after
all shapes if any error exceeds 5e-5. Stress and derivative probes report
discrepancies separately from timed cases. The spectral section uses the same
relative pinv cutoff across engines and omits unavailable Tinygrad extensions.
Use --section functional to compare det, inv, eigvalsh and svdvals in both
float32 and float64. This opt-in section reports input hashes and scaled error
against float64 NumPy, with failure thresholds of 1e-5 and 1e-12 respectively.
Use polygrad --section eager to isolate graph construction and joint realization
on resident inputs. This separate diagnostic excludes transfers and readback.
"""
import argparse
from contextlib import ExitStack
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import os
from statistics import median
import time

for var in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
    os.environ[var] = '1'
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', DEV='CPU', POLY_DEV='cpu')

import numpy as np

ENGINES = ('numpy', 'scipy', 'torch', 'jax', 'tensorflow', 'tinygrad', 'polygrad', 'polygrad-model')
CASES = {'svd': [(4, 4), (48, 3), (3, 48), (4, 8, 8), (16, 16)], 'qr': [(5, 3), (8, 8)]}
SPECTRAL = {'eigh': [(2, 2), (4, 8, 8), (16, 16)], 'pinv': [(3, 2), (3, 48), (4, 8, 6), (16, 16)]}
FUNCTIONAL = {'det': [(4, 4)], 'inv': [(4, 4)], 'eigvalsh': [(4, 4)], 'svdvals': [(24, 4), (4, 24)]}
RCOND = 1e-5


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def tensor_factors(op, x):
    if op == 'pinv':
        return (x.pinv(rcond=RCOND),)
    if op == 'eigh':
        return x.eigh()
    if op == 'svd':
        return x.svd(full_matrices=False)
    return x.qr(stable=True) if op == 'stable_qr' else x.qr()


def make_runner(engine, op, stack):
    """Return one synchronous NumPy -> NumPy callable per operation and shape."""
    svd = op == 'svd'
    if engine == 'numpy':
        if op in FUNCTIONAL:
            return lambda a: (numpy_value(op, a),)
        if op == 'eigh':
            return np.linalg.eigh
        if op == 'pinv':
            return lambda a: (np.linalg.pinv(a, rcond=RCOND),)
        return (lambda a: np.linalg.svd(a, full_matrices=False)) if svd else (
            lambda a: np.linalg.qr(a, mode='complete'))
    if engine == 'scipy':
        from scipy import linalg
        if op in FUNCTIONAL:
            return lambda a: (np.asarray(getattr(linalg, op)(a)),)
        if op == 'eigh':
            return linalg.eigh
        if op == 'pinv':
            return lambda a: (linalg.pinv(a, rtol=RCOND),)
        return (lambda a: linalg.svd(a, full_matrices=False)) if svd else (
            lambda a: linalg.qr(a, mode='full'))
    if engine == 'torch':
        import torch
        def run(a):
            x = torch.from_numpy(a)
            if op in FUNCTIONAL:
                return (getattr(torch.linalg, op)(x).numpy(),)
            if op == 'pinv':
                return (torch.linalg.pinv(x, rtol=RCOND).numpy(),)
            if op == 'eigh':
                return tuple(t.numpy() for t in torch.linalg.eigh(x))
            out = torch.linalg.svd(x, full_matrices=False) if svd else torch.linalg.qr(x, mode='complete')
            return tuple(t.numpy() for t in out)
        return run
    if engine == 'jax':
        import jax
        import jax.numpy as jnp
        def run(a):
            x = jnp.asarray(a)
            if op in FUNCTIONAL:
                y = jnp.linalg.svd(x, compute_uv=False) if op == 'svdvals' else getattr(jnp.linalg, op)(x)
                return (np.asarray(y),)
            if op == 'pinv':
                return (np.asarray(jnp.linalg.pinv(x, rtol=RCOND)),)
            if op == 'eigh':
                out = jnp.linalg.eigh(x, symmetrize_input=False)
                return tuple(map(np.asarray, jax.block_until_ready(out)))
            out = jnp.linalg.svd(x, full_matrices=False) if svd else jnp.linalg.qr(x, mode='complete')
            return tuple(map(np.asarray, jax.block_until_ready(out)))
        return run
    if engine == 'tensorflow':
        import tensorflow as tf
        def run(a):
            x = tf.convert_to_tensor(a)
            if op in FUNCTIONAL:
                y = tf.linalg.svd(x, compute_uv=False) if op == 'svdvals' else getattr(tf.linalg, op)(x)
                return (y.numpy(),)
            if op == 'pinv':
                return (tf.linalg.pinv(x, rcond=RCOND).numpy(),)
            if op == 'eigh':
                return tuple(t.numpy() for t in tf.linalg.eigh(x))
            if svd:
                s, u, v = tf.linalg.svd(x, full_matrices=False)
                return u.numpy(), s.numpy(), v.numpy().swapaxes(-1, -2)
            return tuple(t.numpy() for t in tf.linalg.qr(x, full_matrices=True))
        return run

    if engine == 'polygrad-model':
        from polygrad import Runtime
        rt = stack.enter_context(Runtime(logical='always'))
        names = ('result',) if op in FUNCTIONAL else {
            'svd': ('u', 's', 'vh'), 'qr': ('q', 'r'), 'eigh': ('w', 'v'), 'pinv': ('p',)
        }[op]
        def decompose(x):
            if op in FUNCTIONAL:
                return {'result': getattr(rt.linalg, op)(x)}
            return dict(zip(names, tensor_factors(op, x)))
        model = None
        def replay(a):
            nonlocal model
            if model is None:
                model = rt.Model(decompose, inputs={'x': rt.Tensor.empty(*a.shape, dtype=a.dtype.name)})
                stack.callback(model.dispose)
            out = model.forward(x=a)
            return tuple(out[k] for k in names)
        return replay

    module = import_module(engine)
    Tensor = module.Tensor
    if op in FUNCTIONAL:
        if engine == 'tinygrad':
            return lambda a: (getattr(Tensor(a), op)().numpy(),)
        return lambda a: (getattr(module.linalg, op)(Tensor(a)).numpy(),)
    def eager(a):
        out = tensor_factors(op, Tensor(a))
        Tensor.realize(*out)
        return tuple(t.numpy() for t in out)
    return eager


def numpy_value(op, a):
    return np.linalg.svd(a, compute_uv=False) if op == 'svdvals' else getattr(np.linalg, op)(a)


def errors(a, factors, op=None, b=None):
    """Check signs and degenerate subspaces only through invariant quantities."""
    if op in FUNCTIONAL:
        value, = factors
        ref = numpy_value(op, a.astype(np.float64))
        if value.shape != ref.shape:
            raise ValueError(f'expected shape {ref.shape}, got {value.shape}')
        if not np.isfinite(value).all():
            return {'nonfinite': True}
        scale = np.max(abs(ref))
        return {'scaled_error': float(np.max(abs(value - ref)) / (scale if scale else 1.))}
    *batch, m, n = a.shape
    k = min(m, n)
    svd = len(factors) == 3
    shapes = [(*batch, m, k), (*batch, k), (*batch, k, n)] if svd else [(*batch, m, m), (*batch, m, n)]
    if op == 'eigh':
        shapes = [(*batch, m), (*batch, m, m)]
    if op == 'pinv':
        shapes = [(*batch, n, m)]
    if op == 'lstsq':
        shapes = [(*batch, n, b.shape[-1])]
    if [v.shape for v in factors] != shapes or any(v.dtype != a.dtype for v in factors):
        raise ValueError(f'expected {shapes}, {a.dtype}, got {[(v.shape, v.dtype) for v in factors]}')
    if not all(np.isfinite(v).all() for v in factors):
        return {'nonfinite': True}
    a = a.astype(np.float64)
    factors = [v.astype(np.float64) for v in factors]
    if op == 'lstsq':
        ref = np.linalg.pinv(a, rcond=RCOND) @ b
        norm = np.max(abs(ref), axis=(-2, -1), keepdims=True)
        return dict(solution=float(np.max(abs(factors[0] - ref) / np.where(norm == 0, 1., norm))))
    scale = np.max(abs(a), axis=(-2, -1), keepdims=True)
    scale[scale == 0] = 1
    if op == 'eigh':
        w, v = factors
        return dict(values=float(np.max(abs(w - np.linalg.eigvalsh(a)) / scale[..., 0])),
                    unordered=float((np.diff(w, axis=-1) < 0).any()),
                    gram=float(np.max(abs(v.swapaxes(-1, -2) @ v - np.eye(n)))),
                    equation=float(np.max(abs(a @ v - v * w[..., None, :]) / scale)))
    if op == 'pinv':
        p, = factors
        ref = np.linalg.pinv(a, rcond=RCOND)
        norm = np.max(abs(ref), axis=(-2, -1), keepdims=True)
        norm[norm == 0] = 1
        left, right = a @ p, p @ a
        return dict(inverse=float(np.max(abs(p - ref) / norm)),
                    reconstruction=float(np.max(abs(left @ a - a) / scale)),
                    reflexive=float(np.max(abs(right @ p - p) / norm)),
                    symmetry=float(max(np.max(abs(x - x.swapaxes(-1, -2))) for x in (left, right))))
    left, *middle, right = factors
    gram = np.max(abs(left.swapaxes(-1, -2) @ left - np.eye(left.shape[-1])))
    result = {}
    if svd:
        s, = middle
        gram = max(gram, np.max(abs(right @ right.swapaxes(-1, -2) - np.eye(k))))
        ref = np.linalg.svd(a, compute_uv=False)
        result['values'] = float(np.max(abs(s - ref) / scale[..., 0]))
        result['unordered'] = float((s < 0).any() or (np.diff(s, axis=-1) > 0).any())
        left = left * s[..., None, :]
    else:
        result['lower'] = float(np.max(abs(np.tril(right, -1)) / scale))
    return dict(result, gram=float(gram), reconstruction=float(np.max(abs(left @ right - a) / scale)))


def sample_inputs(op, shape, count, dtype=np.float32):
    if op in FUNCTIONAL:
        rng = np.random.default_rng(20261212)
        inputs = rng.standard_normal((count, *shape))
        if op in ('inv', 'det'):
            n = shape[-1]
            inputs = np.roll(inputs + n * np.eye(n), 1, axis=-2)
        if op == 'eigvalsh':
            inputs = (inputs + inputs.swapaxes(-1, -2)) * .5
        return inputs.astype(dtype)
    rng = np.random.default_rng(42)
    inputs = [rng.standard_normal(shape).astype(np.float32) for _ in range(count)]
    if op == 'eigh':
        inputs = [(x + x.swapaxes(-1, -2)) * .5 for x in inputs]
    if op in ('pinv', 'lstsq'):
        # Use prescribed spectra so the same threshold is meaningful in
        # float32. Include exact rank loss as well as full-rank problems.
        k = min(shape[-2:])
        for i, x in enumerate(inputs):
            u, _, vh = np.linalg.svd(x, full_matrices=False)
            sigma = np.linspace(1., .1, k, dtype=np.float32)
            if i % 2:
                sigma[-1] = 0
            inputs[i] = (u * sigma) @ vh
    return inputs


def timed(engine, op, shape, warmup, iters, dtype=np.float32):
    inputs = sample_inputs(op, shape, 1 + warmup + iters, dtype)
    tol = 5e-5
    if op in FUNCTIONAL:
        tol = 1e-12 if dtype == np.float64 else 1e-5
        # scipy.linalg.det promotes float32 to float64.
        out_dtype = np.float64 if engine == 'scipy' and op == 'det' else dtype
    ms, worst, failed = [], {}, []
    with ExitStack() as stack:
        run = make_runner(engine, op, stack)
        for i, a in enumerate(inputs):
            start = time.perf_counter_ns()
            factors = run(a)
            ms.append((time.perf_counter_ns() - start) / 1e6)
            if op in FUNCTIONAL and factors[0].dtype != out_dtype:
                raise ValueError(f'expected {out_dtype}, got {factors[0].dtype}')
            metrics = errors(a, factors, op)
            if max(metrics.values()) > tol:
                failed.append(i)
            for key, value in metrics.items():
                worst[key] = max(worst.get(key, 0), value)
    options = {'rcond': RCOND} if op == 'pinv' else {}
    if op in FUNCTIONAL:
        options.update(dtype=inputs.dtype.name, out_dtype=factors[0].dtype.name,
                       sha256=hashlib.sha256(inputs.tobytes()).hexdigest())
    emit(op=op, shape=shape, **options, first_ms=ms[0], median_ms=median(ms[-iters:]), samples_ms=ms,
         worst=worst, failed_samples=failed)
    return len(failed)


def eager_phases(op, shape, warmup, iters):
    """Keep inputs resident and time all results together, including on the first call."""
    from polygrad import Tensor, stats
    rng = np.random.default_rng(108)
    samples, failed, worst = [], [], {}
    digest = hashlib.sha256()
    b = None
    for i, a in enumerate(sample_inputs(op, shape, 1 + warmup + iters)):
        x = Tensor(a).realize()
        if op == 'lstsq':
            b = rng.standard_normal((*a.shape[:-1], 2)).astype(a.dtype)
            y = Tensor(b).realize()
        launches = stats()['launch_count']
        start = time.perf_counter_ns()
        out = (x.lstsq(y, rcond=RCOND),) if op == 'lstsq' else tensor_factors(op, x)
        built = time.perf_counter_ns()
        Tensor.realize(*out)
        end = time.perf_counter_ns()
        samples.append(dict(build_ms=(built - start)/1e6, realize_ms=(end - built)/1e6,
                            total_ms=(end - start)/1e6, launches=stats()['launch_count'] - launches))
        factors = tuple(t.numpy() for t in out)
        del out
        for value in factors:
            digest.update(value.tobytes())
        metrics = errors(a, factors, op, b)
        if max(metrics.values()) > 5e-5:
            failed.append(i)
        for key, value in metrics.items():
            worst[key] = max(worst.get(key, 0), value)
    options = {'rcond': RCOND} if op in ('pinv', 'lstsq') else {}
    emit(op=op, shape=shape, **options, samples=samples, worst=worst, failed_samples=failed,
         output_sha256=digest.hexdigest(), median={key: median(s[key] for s in samples[-iters:])
                                                  for key in samples[0]})
    return len(failed)


def stress(engine):
    eye = np.eye(3, dtype=np.float32)
    rank1 = np.outer([1., -2., 3.], [1., 2., -1.]).astype(np.float32)
    dense = np.random.default_rng(32).standard_normal((3, 3)).astype(np.float32)
    for op in ['svd', 'qr'] + (['stable_qr'] if engine.startswith('polygrad') else []):
        with ExitStack() as stack:
            run = make_runner(engine, op, stack)
            for name, a in [('mixed_rank', np.stack((eye * 0, rank1, eye))),
                            ('large', dense * 1e20), ('tiny', dense * 1e-25)]:
                emit(op=op, probe=name, errors=errors(a, run(a)))


def matrix_gradient(engine, a, w, op, rcond=None):
    """Gradient of the sum of an elementwise weighted matrix result."""
    if engine == 'torch':
        import torch
        x = torch.tensor(a, requires_grad=True)
        if op == 'pinv':
            y = torch.linalg.pinv(x, rtol=rcond)
        else:
            u, _, vh = torch.linalg.svd(x, full_matrices=False)
            y = u @ vh
        return torch.autograd.grad((y * torch.from_numpy(w)).sum(), x)[0].numpy()
    if engine == 'jax':
        import jax
        import jax.numpy as jnp
        jax.config.update('jax_enable_x64', True)
        def loss(x):
            if op == 'pinv':
                return (jnp.linalg.pinv(x, rtol=rcond) * w).sum()
            u, _, vh = jnp.linalg.svd(x, full_matrices=False)
            return ((u @ vh) * w).sum()
        return np.asarray(jax.grad(loss)(jnp.asarray(a)))
    if engine == 'tensorflow':
        import tensorflow as tf
        x = tf.constant(a)
        with tf.GradientTape() as tape:
            tape.watch(x)
            if op == 'pinv':
                y = tf.linalg.pinv(x, rcond=rcond)
            else:
                _, u, v = tf.linalg.svd(x, full_matrices=False)
                y = tf.matmul(u, v, transpose_b=True)
            loss = tf.reduce_sum(y * w)
        return tape.gradient(loss, x).numpy()
    Tensor = import_module(engine).Tensor
    x = Tensor(a).realize()
    if op == 'pinv':
        y = x.pinv(rcond)
    else:
        u, _, vh = x.svd(full_matrices=False)
        y = u @ vh
    return (y * Tensor(w)).sum().gradient(x)[0].numpy()


def gradient_error(engine, op, name, a, w, loss, rcond=None):
    ref = np.empty_like(a)
    for idx in np.ndindex(a.shape):
        d = np.zeros_like(a)
        d[idx] = 1e-5
        ref[idx] = (loss(a + d) - loss(a - d)) / 2e-5
    grad = matrix_gradient(engine, a, w, op, rcond)
    if grad.shape != a.shape or grad.dtype != a.dtype:
        raise ValueError((grad.shape, grad.dtype))
    err = float(np.max(abs(grad - ref))) if np.isfinite(grad).all() else None
    emit(op=op + '_gradient', probe=name, max_abs_error=err, rcond=rcond)


def gradients(engine):
    def loss(x):
        u, _, vh = np.linalg.svd(x, full_matrices=False)
        return ((u @ vh) * w).sum()
    rng = np.random.default_rng(7)
    for name, a in [('orthogonal', np.diag([2., 1.])), ('wide', rng.standard_normal((3, 4)))]:
        w = rng.standard_normal(a.shape)
        gradient_error(engine, 'polar', name, a, w, loss)

    if engine == 'tinygrad' and not hasattr(import_module(engine).Tensor, 'pinv'):
        emit(op='pinv_gradient', unavailable=True)
        return
    # Compare each implementation to the derivative of the same truncated
    # value function. Cutoff crossings would make central differences invalid.
    left, right = [np.linalg.qr(rng.standard_normal((3, 3)))[0] for _ in range(2)]
    w = rng.standard_normal((3, 3))
    for name, a in [('identity', np.eye(3)), ('rotated', left @ right.T),
                    ('rank_loss', (left * [1., .55, 0.]) @ right.T),
                    ('truncated', (left * [1., .55, .18]) @ right.T)]:
        gradient_error(engine, 'pinv', name, a, w,
                       lambda z: (np.linalg.pinv(z, rcond=.2) * w).sum(), .2)
    pinv_directions(engine)


def pinv_directions(engine):
    """Directional derivatives for random bases and fixed retained ranks."""
    rng = np.random.default_rng(116)
    spectra = {'full': [1., .55, .3], 'repeated': [1., 1., 1.],
               'rank_loss': [1., .55, 0.], 'truncated': [1., .55, .18]}
    for m, n in [(3, 3), (5, 3), (3, 5)]:
        batch = (len(spectra), 8)
        l, r = [np.linalg.qr(rng.standard_normal((*batch, size, 3)))[0] for size in (m, n)]
        a = (l * np.array(list(spectra.values()))[:, None, None, :]) @ r.swapaxes(-1, -2)
        w, h = rng.standard_normal((*batch, n, m)), rng.standard_normal(a.shape)
        for t in (w, h):
            t /= np.linalg.norm(t, axis=(-1, -2), keepdims=True)
        grad = matrix_gradient(engine, a, w, 'pinv', .2)
        if grad.shape != a.shape or grad.dtype != a.dtype:
            raise ValueError((grad.shape, grad.dtype))

        def loss(z):
            return np.sum(np.linalg.pinv(z, rcond=.2) * w, axis=(-1, -2))

        def central(step):
            return (loss(a + step * h) - loss(a - step * h)) / (2 * step)

        # Richardson extrapolation removes the leading quadratic error.
        coarse, fine = central(1e-5), central(5e-6)
        reference = (4 * fine - coarse) / 3
        actual = np.sum(grad * h, axis=(-1, -2))
        for i, name in enumerate(spectra):
            errors = abs(actual[i] - reference[i])
            finite = np.isfinite(errors)
            emit(op='pinv_direction', probe=name, shape=(m, n), rcond=.2, samples=len(errors),
                 nonfinite=int((~finite).sum()), above_1e_7=int(((errors > 1e-7) | ~finite).sum()),
                 max_abs_error=float(errors.max()) if finite.all() else None,
                 step_change=float(abs(coarse[i] - fine[i]).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', choices=ENGINES)
    parser.add_argument('--section', choices=['timed', 'spectral', 'functional', 'stress', 'gradients', 'eager', 'all'],
                        default='all')
    parser.add_argument('--iters', type=int, default=11)
    parser.add_argument('--warmup', type=int, default=2)
    args = parser.parse_args()
    if args.iters < 1 or args.warmup < 0:
        parser.error('expected positive iterations and nonnegative warmup')
    engine = args.engine
    if args.section == 'eager' and engine != 'polygrad':
        parser.error('the eager diagnostic requires the polygrad engine')
    if args.section == 'functional' and engine == 'jax':
        os.environ['JAX_ENABLE_X64'] = '1'
    module = import_module(engine.split('-')[0])
    if engine == 'jax':
        import jaxlib
        emit(jaxlib=jaxlib.__version__)
    if engine == 'scipy':
        import scipy.linalg
    if engine == 'torch':
        module.set_num_threads(1)
    emit(engine=engine, version=getattr(module, '__version__', None), source=module.__file__,
         numpy=version('numpy'), warmup=args.warmup, iters=args.iters)
    failures = 0
    if args.section == 'functional':
        for op, shapes in FUNCTIONAL.items():
            if engine == 'tinygrad' and not hasattr(module.Tensor, op):
                emit(op=op, unavailable=True)
                continue
            for shape in shapes:
                for dtype in (np.float32, np.float64):
                    failures += timed(engine, op, shape, args.warmup, args.iters, dtype)
    if args.section == 'eager':
        for op, shapes in {**CASES, **SPECTRAL, 'lstsq': [(2, 2), (4, 4), *SPECTRAL['pinv']]}.items():
            for shape in shapes:
                failures += eager_phases(op, shape, args.warmup, args.iters)
    if args.section in ('all', 'timed'):
        for op, shapes in CASES.items():
            for shape in shapes:
                failures += timed(engine, op, shape, args.warmup, args.iters)
    if args.section in ('all', 'spectral'):
        for op, shapes in SPECTRAL.items():
            if engine == 'tinygrad' and not hasattr(module.Tensor, op):
                emit(op=op, unavailable=True)
                continue
            for shape in shapes:
                failures += timed(engine, op, shape, args.warmup, args.iters)
    if args.section in ('all', 'stress') and engine != 'polygrad-model':
        stress(engine)
    if args.section in ('all', 'gradients') and engine in ('torch', 'jax', 'tensorflow', 'tinygrad', 'polygrad'):
        gradients(engine)
    if failures:
        emit(failed_samples_total=failures)
        raise SystemExit(3)


if __name__ == '__main__':
    main()
