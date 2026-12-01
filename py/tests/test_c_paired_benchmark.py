"""Paired C acceptance must retain failures and reject incomplete evidence."""

import copy
import os
from pathlib import Path
import runpy
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def bench():
    return runpy.run_path(str(ROOT / 'bench/bench_c_paired.py'))


def rows(baseline, candidate):
    return [dict(round=i, label=label, benchmarks={
        name: dict(median_us=value, threshold_pct=pct, threshold_abs_us=absolute)
        for name, pct, absolute in [('sum_1024', .1, 5), ('movement_1024', .1, 5),
                                    ('chain_1024', .1, 5), ('matmul_16', .12, 8)]})
        for i, pair in enumerate(zip(baseline, candidate))
        for label, value in zip(('baseline', 'candidate'), pair)]


def test_paired_drift_cannot_hide_regression(bench):
    data = rows([10, 100, 100, 10, 100], [20, 101, 200, 20, 101])
    before = copy.deepcopy(data)
    report = bench['summarize'](data)
    assert not report['passed']
    assert report['workloads']['chain_1024']['ratio'] == 2
    assert data == before


def test_preserves_small_absolute_noise_budget(bench):
    report = bench['summarize'](rows([10] * 5, [14] * 5))
    assert report['passed']


def test_one_regressing_workload_fails_gate(bench):
    data = rows([100] * 5, [70] * 5)
    for row in data:
        if row['label'] == 'candidate':
            row['benchmarks']['chain_1024']['median_us'] = 125
    assert not bench['summarize'](data)['passed']


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'few', 'workload', 'nan', 'zero', 'budget'])
def test_invalid_evidence_fails_closed(bench, mutation):
    data = rows([100] * 5, [100] * 5)
    if mutation == 'missing': data.pop()
    elif mutation == 'duplicate': data.append(copy.deepcopy(data[0]))
    elif mutation == 'few': data = data[:6]
    elif mutation == 'workload': data[0]['benchmarks'].pop('matmul_16')
    elif mutation == 'nan': data[0]['benchmarks']['matmul_16']['median_us'] = float('nan')
    elif mutation == 'zero': data[0]['benchmarks']['matmul_16']['median_us'] = 0
    else: data[0]['benchmarks']['matmul_16']['threshold_pct'] = 999
    with pytest.raises(ValueError):
        bench['summarize'](data)


def test_prepare_uses_each_revisions_build_dependencies_and_one_driver(bench, tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()

    git('init', '-q')
    for name in ('bench', 'src', 'vendor', 'scripts', 'config'):
        (repo / name).mkdir()
    (repo / 'src/example.c').write_text('/* kernel */')
    (repo / 'vendor/example.h').write_text('/* header */')
    (repo / 'scripts/wasm_exports.py').write_text('')
    # The included Makefile is outside the runtime directories. Working-tree
    # changes and newly authored kernels must remain visible to the candidate.
    (repo / 'Makefile').write_text(
        'include config/smoke.mk\nbuild/bench_smoke: bench/bench_smoke.c\n'
        '\tmkdir -p build\n\tcat $(INPUTS) $< > $@\n')
    (repo / 'config/smoke.mk').write_text('INPUTS := src/example.c\n')
    (repo / 'bench/bench_smoke.c').write_text('old driver')
    git('add', '--', 'Makefile', 'src', 'vendor', 'scripts', 'config', 'bench')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
        'commit', '-qm', 'baseline')
    rev = git('rev-parse', 'HEAD')
    (repo / 'config/smoke.mk').write_text('INPUTS := src/new.c\n')
    (repo / 'src/new.c').write_text('/* new kernel */')
    (repo / 'bench/bench_smoke.c').write_text('current driver')
    prepare = bench['prepare']
    monkeypatch.setitem(prepare.__globals__, 'ROOT', repo)
    builds = prepare(tmp_path / 'builds', {'commit': rev}, 'cc', os.environ.copy())
    assert Path(builds['baseline']['executable']).read_text() == '/* kernel */current driver'
    assert Path(builds['candidate']['executable']).read_text() == '/* new kernel */current driver'
    assert builds['baseline']['sources']['config/smoke.mk'] != builds['candidate']['sources']['config/smoke.mk']
