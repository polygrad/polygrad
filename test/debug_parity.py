#!/usr/bin/env python3
"""Compare CPU compiler debug events and square/SGD graphs with locked Tinygrad.

This checks compiler emission at DEBUG=0/2/3/4/5/6, not textual equality of runtime
timing, allocation or scheduler messages. Raw logs retain those differences.
Graph identity/edges, constants, dtypes and KernelInfo metadata are compared at
scheduled SINK, rewritten SINK and LINEAR boundaries, not at every rewrite pass.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from compare_tensor_graphs import compare_graph, validate_register

ROOT = Path(__file__).resolve().parents[1]
PHASES = ('forward', 'backward', 'update')
STAGES = ('scheduled', 'rewritten', 'linear')
ANSI = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')


def parse_trace(raw, engine):
    text = ANSI.sub('', raw)
    events, active, result = {}, None, None
    for line in text.splitlines():
        if line.startswith('DEBUG_PARITY_BEGIN '):
            name = line.split()[-1]
            assert active is None and name in PHASES and name not in events, 'invalid phase start'
            events[name], active = [], name
        elif line.startswith('DEBUG_PARITY_END '):
            assert active == line.split()[-1], 'invalid phase end'
            active = None
        elif line.startswith('DEBUG_PARITY_RESULT '):
            assert active is None and result is None, 'duplicate or misplaced result'
            result = json.loads(line.removeprefix('DEBUG_PARITY_RESULT '))
        elif active is not None:
            if engine == 'polygrad':
                if line.startswith('=== GRAPH '):
                    tag = line.removeprefix('=== GRAPH ').removesuffix(' ===')
                    events[active].append('graph' if tag == 'input' else f'graph:{tag}')
                if line.startswith('=== KERNEL '): events[active].append('kernel')
                if line.startswith('=== LOWER KERNEL '): events[active].append('duplicate-lowering')
                if '[polygrad:codegen_stage]' in line or '[polygrad:codegen_node]' in line:
                    events[active].append('pass-diagnostic')
                if line.startswith('[lin]') or '[polygrad:cpu_lower]' in line:
                    events[active].append('linear-diagnostic')
            else:
                # v0.15 prints each input graph as UIR ending in its SINK.
                if re.match(r'^%\d+ = sink\b', line): events[active].append('graph')
                if re.match(r'^void \w+\(', line): events[active].append('kernel')
    assert active is None and tuple(events) == PHASES and result is not None, 'incomplete trace'
    return {'events': events, **result}


def check_values(report):
    assert report['counters'] == dict(build=0, forward=1, backward=1, update=2), report['counters']
    expected = (9.0, 6.0, 2.4)
    assert len(report['values']) == len(expected)
    assert all(abs(a-b) < 1e-6 for a, b in zip(report['values'], expected)), report['values']


def compare_events(tinygrad, polygrad, level):
    expected = (['graph', 'kernel'] if level >= 5 else ['kernel'] if level >= 4 else [])
    for phase in PHASES:
        assert tinygrad['events'][phase] == expected, f'Tinygrad DEBUG={level} {phase}: {tinygrad["events"][phase]}'
        assert polygrad['events'][phase] == tinygrad['events'][phase], (
            f'DEBUG={level} {phase}: Polygrad {polygrad["events"][phase]} != Tinygrad {tinygrad["events"][phase]}')


def compare_stages(tinygrad, polygrad):
    assert set(tinygrad['graphs']) == set(polygrad['graphs']) == set(PHASES), 'graph phase set differs'
    checked = 0
    for phase in PHASES:
        tg, pg = tinygrad['graphs'][phase], polygrad['graphs'][phase]
        assert set(tg) == set(pg) == set(STAGES), f'{phase}: graph stage set differs'
        for stage in STAGES:
            findings = compare_graph(phase, tg[stage], pg[stage])
            assert not findings, f'{phase}/{stage}: {findings[0]}'
            assert len(tg[stage]['nodes']) == len(pg[stage]['nodes']), f'{phase}/{stage}: graph node count differs'
            checked += 1
    return checked


def check_linear_output(raw, report):
    text = ANSI.sub('', raw)
    for phase in PHASES:
        body = text.split(f'LINEARIZE_BEGIN {phase}\n')[1].split(f'LINEARIZE_END {phase}\n')[0]
        rows = [(int(i), op) for i, op in re.findall(r'^\s*(\d+) Ops\.(\w+)', body, re.M)]
        expected = list(enumerate(report['graphs'][phase]['linearized']))
        assert rows == expected, f'{phase}: printed order differs from returned order: {rows} != {expected}'
        assert '[lin]' not in body and '[polygrad:cpu_lower]' not in body, 'internal tracing leaked'


def run_case(engine, mode, level, output, dump=False, linearize=False):
    # Ambient tuning/tracing must not silently change the reference contract.
    env = {k: v for k, v in os.environ.items() if not k.startswith(('POLY_', 'DEBUG', 'CPU_', 'DEV', 'BEAM', 'VIZ', 'PROFILE'))}
    env.update(ENGINE=engine, DEV='CPU', CPU_LLVM='0', CACHELEVEL='0', NOOPT='0', BEAM='0',
               DEBUG=str(level), POLY_DEBUG=str(level), POLY_CACHE='0', PYTHONUNBUFFERED='1',
               POLY_LIB=str((ROOT / 'build/libpolygrad.so').resolve()),
               PYTHONPATH=str(ROOT / ('py' if engine == 'polygrad' else 'references/tinygrad_latest')))
    env.update(THREADS='0', NUM_CPU_THREADS='1', TUPLE_ORDER='1', TRANSCENDENTAL='1', MAX_KERNEL_BUFFERS='0')
    if dump: env.update(DEBUG='0', POLY_DEBUG='0', POLY_DUMP_KERNELS='1')
    if linearize: env.update(DEBUG_LINEARIZE='1', DEBUG_PARITY_LINEARIZE='1')
    label = f'{engine}-{mode}-' + ('dump' if dump else f'debug{level}')
    if linearize: label += '-linearize'
    command = [sys.executable, '-u', str(ROOT / 'test/debug_parity_case.py'), '--mode', mode]
    proc = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=90)
    (output / f'{label}.log').write_text(proc.stdout)
    assert proc.returncode == 0, f'{label}: exit {proc.returncode}; see {output / (label + ".log")}'
    report = parse_trace(proc.stdout, engine)
    check_values(report)
    if linearize: check_linear_output(proc.stdout, report)
    (output / f'{label}.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'temp/debug_parity')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # A failed prerequisite must not leave the previous run's passing verdict.
    (output / 'report.json').write_text(json.dumps({'status': 'running'}) + '\n')
    register = json.loads((ROOT / 'test/fixtures/parity_divergences.json').read_text())
    reference = (ROOT / 'references/tinygrad_latest').resolve()
    validate_register(register, str(reference))
    assert not subprocess.check_output(['git', '-C', str(reference), 'status', '--porcelain', '--untracked-files=no']), 'dirty Tinygrad pin'
    report = {'reference_commit': register['reference']['commit'],
              'polygrad_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'library_sha256': hashlib.sha256((ROOT / 'build/libpolygrad.so').read_bytes()).hexdigest(),
              'scope': __doc__, 'checks': [], 'failures': []}
    report['source_sha256'] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in [Path(__file__).resolve(), ROOT / 'test/debug_parity_case.py',
                                            ROOT / 'test/debug_parity_bridge.c', ROOT / 'test/tensor_graph_cases.py',
                                            ROOT / 'test/compare_tensor_graphs.py', ROOT / 'src/codegen/codegen.c']}
    try:
        tg = run_case('tinygrad', 'graphs', 0, output)
        pg = run_case('polygrad', 'graphs', 0, output)
        report['graphs_compared'] = compare_stages(tg, pg)
        report['checks'].append('nine compiler-stage graphs')
        tg_linear = run_case('tinygrad', 'graphs', 0, output, linearize=True)
        pg_linear = run_case('polygrad', 'graphs', 0, output, linearize=True)
        for phase in PHASES:
            assert tg_linear['graphs'][phase]['linearized'] == pg_linear['graphs'][phase]['linearized'], phase
        report['checks'].append('DEBUG_LINEARIZE printed and returned order in both engines')
        for level in (0, 2, 3, 4, 5, 6):
            tg = run_case('tinygrad', 'trace', level, output)
            pg = run_case('polygrad', 'trace', level, output)
            compare_events(tg, pg, level)
            report['checks'].append(f'DEBUG={level} compiler events')
            if level == 4:
                dump = run_case('polygrad', 'trace', 0, output, dump=True)
                compare_events(tg, dump, level)
                report['checks'].append('POLY_DUMP_KERNELS compiler events')
    except (AssertionError, ValueError, RuntimeError) as error:
        report['failures'].append(str(error))
    report['status'] = 'failed' if report['failures'] else 'passed'
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Debug parity: {len(report["checks"])} checks passed, {len(report["failures"])} failed; {output / "report.json"}')
    for error in report['failures']: print(error)
    return bool(report['failures'])


if __name__ == '__main__':
    sys.exit(main())
