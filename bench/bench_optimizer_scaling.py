"""Measure eager training and optimizer steps as the number of independently written tensors grows."""

import argparse
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench_c_paired import file_hash, prepare
from bench.bench_python_eager import summarize
from scripts.test_release import machine_conditions


BASELINE = '908b9176e84311c6b06fa16737c9e4f7cc885c96'  # 0.8.3
OPTIMIZERS = ('SGD', 'Adam')
WORKLOADS = ('plain', 'clip', 'accumulate')
PAIRS = 6

# Keep tensor arithmetic small. Many separately written parameters share the
# backward graph, exposing work repeated per write in the realization path.
PROBE = """
import hashlib, json, resource, statistics, sys, time
from pathlib import Path
import numpy as np
import polygrad
from polygrad import Tensor, Context, nn, _ffi

if (Path(polygrad.__file__).resolve() != Path('py/polygrad/__init__.py').resolve()
        or Path(_ffi._lib._name).resolve() != Path('build/libpolygrad.so').resolve()):
    raise RuntimeError('optimizer probe loaded the wrong package or library')
mode, count, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rng = np.random.RandomState(0)
x, y = [Tensor(rng.randn(16, 8).astype(np.float32)).realize() for _ in range(2)]
params = []
for _ in range(count // 2):
    params.extend([Tensor((rng.randn(8, 8) * .3).astype(np.float32)).realize(),
                   Tensor(np.zeros(8, np.float32)).realize()])
optimizer = getattr(nn.optim, name)(params, lr=.01)
backward, clipping, steps, training = [], [], [], []
kernels = polygrad.GlobalCounters.kernel_count
with Context(TRAINING=1):
    for _ in range(6):
        begin = time.perf_counter_ns()
        optimizer.zero_grad()
        h = x
        for i in range(0, count, 2):
            h = (h @ params[i] + params[i + 1]).tanh() + h
        loss = ((h - y) ** 2).mean()
        start = time.perf_counter_ns()
        loss.backward()
        if mode == 'accumulate':
            loss.backward()
        backward_end = mid = time.perf_counter_ns()
        if mode == 'clip':
            norm = sum((p.grad.square().sum() for p in params), Tensor(0.)).sqrt()
            scale = (1 / (norm + 1e-6)).minimum(1.)
            for p in params:
                p.grad.assign(p.grad * scale)
            clipped = time.perf_counter_ns()
            clipping.append((clipped - mid) / 1000)
            mid = clipped
        optimizer.step()
        end = time.perf_counter_ns()
        backward.append((backward_end - start) / 1000)
        steps.append((end - mid) / 1000)
        training.append((end - begin) / 1000)
kernels = polygrad.GlobalCounters.kernel_count - kernels
peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
values = np.concatenate([p.numpy().reshape(-1) for p in params])
if not np.isfinite(values).all() or not np.any(params[1].numpy()):
    raise RuntimeError('nonfinite parameters or no bias update')
# Small enough for an independent backward and optimizer reference. Do
# not realize any gradient for checking inside the measured iterations.
if count == 16:
    rng = np.random.RandomState(0)
    x, y = [rng.randn(16, 8).astype(np.float32).astype(np.float64) for _ in range(2)]
    weights = []
    for _ in range(count // 2):
        weights.extend([(rng.randn(8, 8) * .3).astype(np.float32).astype(np.float64), np.zeros(8)])
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    active = 0
    for step in range(1, 7):
        h, saved = x, []
        for i in range(0, count, 2):
            f = np.tanh(h @ weights[i] + weights[i + 1])
            saved.append((h, f))
            h = h + f
        dh = (h - y) * ((4 if mode == 'accumulate' else 2) / h.size)
        grads = [None] * count
        for i in range(count - 2, -1, -2):
            inp, f = saved[i // 2]
            dz = dh * (1 - f * f)
            grads[i], grads[i + 1] = inp.T @ dz, dz.sum(axis=0)
            dh = dh + dz @ weights[i].T
        if mode == 'clip':
            norm = np.sqrt(sum(np.square(g).sum() for g in grads))
            scale = min(1., 1. / (norm + 1e-6))
            active += scale < 1.
            grads = [scale * g for g in grads]
        for i, g in enumerate(grads):
            if name == 'Adam':
                m[i] = .9 * m[i] + .1 * g
                v[i] = .999 * v[i] + .001 * g * g
                g = (m[i] / (1 - .9**step)) / (np.sqrt(v[i] / (1 - .999**step)) + 1e-8)
            weights[i] -= .01 * g
    if mode == 'clip' and not active:
        raise RuntimeError('reference never clips a gradient')
    np.testing.assert_allclose(values, np.concatenate([w.ravel() for w in weights]), atol=3e-6, rtol=1e-5)
print(json.dumps(dict(clipping_us=clipping, kernels=kernels, peak_rss=peak_rss,
                      median_us=statistics.median(steps[3:]), steps_us=steps, backward_us=backward, training_us=training,
                      parameters_sha256=hashlib.sha256(values.tobytes()).hexdigest())))
"""


def evaluate(rows, mode='plain'):
    result = summarize(rows, 1.05)
    hashes = {r['parameters_sha256'] for r in rows}
    if len(rows) != 2 * PAIRS or len(hashes) != 1 or len(rows[0]['parameters_sha256']) != 64:
        raise ValueError('incomplete measurements or different final parameters')
    # Report setup and whole-step drift separately. The first call can reuse
    # compiled kernels on disk, so it isn't a cold-compiler measurement.
    result['phase_ratios'] = {}
    phases = [('first_step', 'steps_us'), ('backward', 'backward_us'), ('training', 'training_us')]
    if mode == 'clip':
        phases.append(('clipping', 'clipping_us'))
    for name, field in phases:
        samples = []
        for row in rows:
            if len(row[field]) != 6:
                raise ValueError('expected three warmup and three measured steps')
            value = row[field][0] if name == 'first_step' else statistics.median(row[field][3:])
            samples.append(dict(round=row['round'], label=row['label'], median_us=value))
        result['phase_ratios'][name] = summarize(samples, result['max_ratio'])['ratio']
    # A change can move work between backward, clipping and step. Preserve
    # the step budget and enforce the same limit on complete iterations.
    result['step_passed'] = result['passed']
    result['training_passed'] = result['phase_ratios']['training'] <= result['max_ratio']
    result['passed'] = result['step_passed'] and result['training_passed']
    return result


def compare(builds, env, count, optimizer, mode, rows):
    for i in range(PAIRS):
        for label in (('baseline', 'candidate') if i % 2 == 0 else ('candidate', 'baseline')):
            lib = Path(builds[label]['executable'])
            tree = lib.parents[1]
            child = dict(env, PYTHONPATH=str(tree / 'py'), POLY_LIB=str(lib), XDG_CACHE_HOME=str(tree / 'cache'))
            conditions = machine_conditions()
            output = subprocess.check_output([sys.executable, '-c', PROBE, mode, str(count), optimizer],
                                             cwd=tree, env=child, timeout=600, text=True)
            rows.append(dict(json.loads(output), round=i, label=label, machine_conditions=conditions))
    return evaluate(rows, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cc', default='clang')
    parser.add_argument('--baseline', default=BASELINE)
    parser.add_argument('--params', nargs='+', type=int, default=[16, 96])
    args = parser.parse_args()
    if any(n <= 0 or n % 2 for n in args.params) or len(set(args.params)) != len(args.params):
        parser.error('expected distinct positive even parameter counts')
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', '--verify', args.baseline + '^{commit}'], text=True).strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith('POLY') and
           k not in ('PYTHONPATH', 'MAKEFLAGS', 'MFLAGS', 'MAKEOVERRIDES', 'NOOPT', 'BEAM', 'DEBUG', 'JIT')}
    env.update(CC=args.cc, DEV='CPU', POLY_DEV='CPU', NUM_CPU_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    if 'POLY_TMPDIR' in os.environ:
        env['POLY_TMPDIR'] = os.environ['POLY_TMPDIR']
    report = dict(status='running', baseline=dict(commit=commit), params=args.params, workloads={}, modes=WORKLOADS,
                  driver_sha256=file_hash(Path(__file__)), python=sys.executable,
                  compiler=subprocess.check_output(shlex.split(args.cc) + ['--version'], text=True))
    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            work = Path(tmp) / 'builds'
            try:
                builds = prepare(work, report['baseline'], args.cc, env, target='build/libpolygrad.so')
            except subprocess.CalledProcessError:
                for log in work.glob('*-build.log'):
                    print(log.read_text(), file=sys.stderr)
                raise
            report['builds'] = builds
            for count in args.params:
                for optimizer in OPTIMIZERS:
                    base = f'{optimizer}-{count}'
                    for mode in WORKLOADS:
                        name = base if mode == 'plain' else f'{base}-{mode}'
                        entry = report['workloads'][name] = dict(rows=[])
                        entry.update(compare(builds, env, count, optimizer, mode, entry['rows']))
                        if mode == 'clip' and (entry['rows'][0]['parameters_sha256'] ==
                                               report['workloads'][base]['rows'][0]['parameters_sha256']):
                            raise ValueError(f'{name} produced identical parameters to unclipped training')
                        save()
                        for phase, ratio in dict(step=entry['ratio'], **entry['phase_ratios']).items():
                            verdict = f" passed={entry[phase + '_passed']}" if phase in ('step', 'training') else ''
                            alarm = ' SLOWER' if ratio > 1 else ''
                            print(f"{name} {phase} {ratio - 1:+.2%}{verdict}{alarm}", flush=True)
        report['passed'] = all(r['passed'] for r in report['workloads'].values())
        report['status'] = 'passed' if report['passed'] else 'failed'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        save()
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
