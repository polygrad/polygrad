"""Matched CPU provider admission measurements, including tiny fallback controls.

Each library runs in a separate process with the same bindings and inputs. Public
JIT replay is timed; output checking/readback is outside each timed block. These
are diagnostics, not automatic authorization to change a selection threshold.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


SHAPES = [(1, 7, 8), (2, 31, 16), (4, 7, 24)] + [
    (m, k, n) for k in (32, 64, 128, 256) for m, n in ((1, 8), (2, 16), (4, 32))
] + [(1, 64, 24), (2, 64, 24), (4, 64, 48), (1, 64, 64), (2, 64, 64),
     (4, 64, 64), (1, 128, 32), (2, 128, 32), (4, 128, 64), (1, 128, 256),
     (32, 128, 256), (64, 256, 1024), (1, 512, 512), (16, 512, 512),
     (16, 512, 384), (1, 4096, 8), (8, 8, 512), (5, 64, 40), (1, 72, 128),
     (1, 1016, 256), (1, 1023, 256), (1, 1024, 256)]


def probe(args):
    import numpy as np
    import polygrad as pg
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    library = Path(pg._ffi.get_lib()._name).resolve()
    assert library == Path(os.environ['POLY_LIB']).resolve()
    rows = []
    for m, k, n in args.shapes:
        rng = np.random.default_rng(m * 7919 + k * 31 + n)
        aa = [rng.normal(0, .1, (m, k)).astype('f4') for _ in range(2)]
        b = rng.normal(0, .1, (k, n)).astype('f4')
        ref = [a.astype('f8') @ b.astype('f8') for a in aa]
        with pg.Runtime(device='CPU', kernels=True) as rt:
            xs = [rt.Tensor(a).realize() for a in aa]
            w = rt.Tensor(b if args.layout == 'kn' else b.T.copy()).realize()
            if args.layout == 'nk':
                w = w.transpose()
            fn = pg.Jit(lambda x, weight: (x @ weight).realize())
            try:
                for i in range(8):
                    np.testing.assert_allclose(fn(xs[i % 2], w).numpy(), ref[i % 2], atol=2e-5, rtol=2e-4)
                samples = []
                for _ in range(args.samples):
                    start = time.perf_counter_ns()
                    for i in range(args.calls):
                        y = fn(xs[i % 2], w)
                    samples.append((time.perf_counter_ns() - start) / (1000 * args.calls))
                    np.testing.assert_allclose(y.numpy(), ref[(args.calls - 1) % 2], atol=2e-5, rtol=2e-4)
                rows.append(dict(shape=[m, k, n], median_us=statistics.median(samples), samples_us=samples))
            finally:
                fn.reset()
    return dict(library=str(library), sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                package=pg.__file__, affinity=sorted(os.sched_getaffinity(0)),
                threads=args.threads, layout=args.layout, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--pythonpath', type=Path, default=Path(__file__).resolve().parents[1] / 'py')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=5)
    parser.add_argument('--samples', type=int, default=11)
    parser.add_argument('--calls', type=int, default=20)
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--layout', choices=['kn', 'nk'], default='kn')
    parser.add_argument('--shapes', nargs='+')
    parser.add_argument('--probe', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.shapes = [tuple(map(int, x.split(','))) for x in args.shapes] if args.shapes else SHAPES
    if min(args.pairs, args.samples, args.calls, args.threads) < 1 or any(
        len(s) != 3 or min(s) < 1 for s in args.shapes
    ):
        parser.error('counts and M,K,N dimensions must be positive')
    if args.output.exists():
        parser.error('refusing to overwrite ' + str(args.output))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.probe:
        args.output.write_text(json.dumps(probe(args), indent=2) + '\n')
        return
    if not args.baseline or not args.candidate:
        parser.error('--baseline and --candidate libraries are required')
    env = dict(os.environ, POLY_DEV='CPU', DEV='CPU', POLY_KERNELS='1', BEAM='0',
               THREADS='1', NUM_CPU_THREADS=str(args.threads), OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONPATH=str(args.pythonpath.resolve()))
    report = dict(args=vars(args), rounds=[], load_before=os.getloadavg())
    def save():
        args.output.write_text(json.dumps(report, indent=2, default=str) + '\n')
    save()
    for pair in range(args.pairs):
        for lane in (('baseline', 'candidate') if pair % 2 == 0 else ('candidate', 'baseline')):
            stem = args.output.with_name(f'{args.output.stem}-{pair}-{lane}')
            command = [sys.executable, str(Path(__file__).resolve()), '--probe', '--output', str(stem) + '.json',
                       '--threads', str(args.threads), '--samples', str(args.samples), '--calls', str(args.calls),
                       '--layout', args.layout, '--shapes', *[','.join(map(str, s)) for s in args.shapes]]
            if args.cpu is not None:
                command += ['--cpu', str(args.cpu)]
            with Path(str(stem) + '.log').open('x') as log:
                result = subprocess.run(command, env=dict(env, POLY_LIB=str(getattr(args, lane).resolve())),
                                        stdout=log, stderr=subprocess.STDOUT)
            report['rounds'].append(dict(pair=pair, lane=lane, command=command, exit=result.returncode,
                                         report=str(stem) + '.json', log=str(stem) + '.log'))
            save()
            if result.returncode:
                raise RuntimeError(f'{lane} pair {pair} failed: {stem}.log')
            print(f'{lane} pair {pair} complete', flush=True)
    results = [json.loads(Path(r['report']).read_text()) for r in report['rounds']]
    report['comparison'] = []
    for index, shape in enumerate(args.shapes):
        paired = {}
        for run, result in zip(report['rounds'], results):
            paired.setdefault(run['pair'], {})[run['lane']] = result['rows'][index]['median_us']
        ratios = [r['candidate'] / r['baseline'] for r in paired.values()]
        report['comparison'].append(dict(shape=shape, paired_us=list(paired.values()),
                                         ratio=statistics.median(ratios), pair_ratios=ratios))
    report['load_after'] = os.getloadavg()
    save()


if __name__ == '__main__':
    main()
