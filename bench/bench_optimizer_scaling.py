"""Measure eager optimizer steps as the number of independently written tensors grows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench_c_paired import file_hash, prepare
from bench.bench_python_eager import summarize
from scripts.test_release import machine_conditions


BASELINE = '4a00bcd52b6182047083c8b63b3c6fbe250b24cf'  # 0.8.2
OPTIMIZERS = ('SGD', 'Adam')
PAIRS = 6

# Keep tensor arithmetic small. Many separately written parameters share the
# backward graph, exposing work repeated per write in the realization path.
PROBE = """
import hashlib, json, statistics, sys, time
from pathlib import Path
import numpy as np
import polygrad
from polygrad import Tensor, Context, nn, _ffi

if (Path(polygrad.__file__).resolve() != Path('py/polygrad/__init__.py').resolve()
        or Path(_ffi._lib._name).resolve() != Path('build/libpolygrad.so').resolve()):
    raise RuntimeError('optimizer probe loaded the wrong package or library')
count, name = int(sys.argv[1]), sys.argv[2]
rng = np.random.RandomState(0)
x, y = [Tensor(rng.randn(16, 8).astype(np.float32)).realize() for _ in range(2)]
params = []
for _ in range(count // 2):
    params.extend([Tensor((rng.randn(8, 8) * .3).astype(np.float32)).realize(),
                   Tensor(np.zeros(8, np.float32)).realize()])
optimizer = getattr(nn.optim, name)(params, lr=.01)
backward, steps, training = [], [], []
def snapshot():
    return np.concatenate([p.numpy().reshape(-1) for p in params])
check = len(sys.argv) > 3
if check:
    history = [snapshot()]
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
        mid = time.perf_counter_ns()
        optimizer.step()
        end = time.perf_counter_ns()
        backward.append((mid - start) / 1000)
        steps.append((end - mid) / 1000)
        training.append((end - begin) / 1000)
        if check:
            history.append(snapshot())
values = snapshot()
if check:
    np.savez(sys.argv[3], x=x.numpy(), y=y.numpy(), history=history)
if not np.isfinite(values).all() or not np.any(params[1].numpy()):
    raise RuntimeError('nonfinite parameters or no bias update')
print(json.dumps(dict(median_us=statistics.median(steps[3:]), steps_us=steps, backward_us=backward, training_us=training,
                      parameters_sha256=hashlib.sha256(values.tobytes()).hexdigest())))
"""


def verify_updates(x, y, history, optimizer):
    # Deep residual stacks amplify rounding between steps. Differentiate at
    # each observed input, keeping independent FP64 moments across all steps.
    x, y = x.astype(np.float64), y.astype(np.float64)
    m = v = 0.
    peak = relative = 0.
    for step, (before, after) in enumerate(zip(history, history[1:]), 1):
        layers = before.astype(np.float64)
        h, cache = x, []
        for layer in layers:
            a = np.tanh(h @ layer[:-1] + layer[-1])
            cache.append((h, a))
            h = h + a
        g = 2 * (h - y) / h.size
        update = np.empty_like(layers)
        for layer, grad, (h, a) in zip(layers[::-1], update[::-1], reversed(cache)):
            dz = g * (1 - a*a)
            grad[:-1], grad[-1] = h.T @ dz, dz.sum(axis=0)
            g = g + dz @ layer[:-1].T
        if optimizer == 'Adam':
            m, v = .9*m + .1*update, .999*v + .001*update**2
            update = (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        update *= .01
        error = after - layers + update
        # Bound both an isolated bad coordinate and drift across the layer stack.
        worst = np.max(np.abs(error))
        ratio = np.linalg.norm(error) / np.linalg.norm(update)
        if not (worst <= 1e-4 and ratio <= 2e-4):
            raise ValueError(f'{optimizer} step {step}: max absolute error {worst:g}, relative L2 error {ratio:g}')
        peak, relative = max(peak, worst), max(relative, ratio)
    return dict(max_abs=peak, relative_l2=relative, parameters_sha256=hashlib.sha256(history[-1].tobytes()).hexdigest())


def evaluate(rows, checked):
    result = summarize(rows, 1.05)
    if len(rows) != 2 * PAIRS or any(len(r['parameters_sha256']) != 64 or
            r['parameters_sha256'] != checked[r['label']]['parameters_sha256'] for r in rows):
        raise ValueError('incomplete measurements or different final parameters')
    result['verified_updates'] = checked
    # Report setup and whole-step drift separately. The first call can reuse
    # compiled kernels on disk, so it isn't a cold-compiler measurement.
    result['phase_ratios'] = {}
    for name, field in [('first_step', 'steps_us'), ('backward', 'backward_us'), ('training', 'training_us')]:
        samples = []
        for row in rows:
            if len(row[field]) != 6:
                raise ValueError('expected three warmup and three measured steps')
            value = row[field][0] if name == 'first_step' else statistics.median(row[field][3:])
            samples.append(dict(round=row['round'], label=row['label'], median_us=value))
        result['phase_ratios'][name] = summarize(samples, result['max_ratio'])['ratio']
    return result


def compare(builds, env, count, optimizer, rows):
    def run(label, *extra):
        lib = Path(builds[label]['executable'])
        tree = lib.parents[1]
        child = dict(env, PYTHONPATH=str(tree / 'py'), POLY_LIB=str(lib), XDG_CACHE_HOME=str(tree / 'cache'))
        return subprocess.check_output([sys.executable, '-c', PROBE, str(count), optimizer, *extra],
                                       cwd=tree, env=child, timeout=600, text=True)

    for i in range(PAIRS):
        for label in (('baseline', 'candidate') if i % 2 == 0 else ('candidate', 'baseline')):
            conditions = machine_conditions()
            rows.append(dict(json.loads(run(label)), round=i, label=label, machine_conditions=conditions))
    # Never read intermediate weights in the timed processes. All six final
    # results must match that build's independently checked run byte for byte.
    checked = {}
    inputs = None
    for label in builds:
        path = Path(builds[label]['executable']).parent / f'{optimizer}-{count}.npz'
        run(label, str(path))
        with np.load(path) as trace:
            x, y = trace['x'], trace['y']
            history = trace['history'].reshape(7, count // 2, 9, 8)
            start = x.tobytes(), y.tobytes(), history[0].tobytes()
            if inputs is not None and start != inputs:
                raise ValueError('different inputs or initial parameters')
            inputs = start
            checked[label] = verify_updates(x, y, history, optimizer)
    return evaluate(rows, checked)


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
    report = dict(status='running', baseline=dict(commit=commit), params=args.params, workloads={},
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
                    name = f'{optimizer}-{count}'
                    entry = report['workloads'][name] = dict(rows=[])
                    entry.update(compare(builds, env, count, optimizer, entry['rows']))
                    save()
                    for phase, ratio in dict(step=entry['ratio'], **entry['phase_ratios']).items():
                        verdict = f" passed={entry['passed']}" if phase == 'step' else ''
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
