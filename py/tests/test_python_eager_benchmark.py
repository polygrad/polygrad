"""Performance acceptance contracts, without timing-dependent unit assertions."""

import copy
from pathlib import Path
import runpy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def bench():
    return runpy.run_path(str(ROOT / 'bench/bench_python_eager.py'))


def rows(baseline, candidate):
    return [dict(round=i, label=label, median_us=value)
            for i, pair in enumerate(zip(baseline, candidate))
            for label, value in zip(('baseline', 'candidate'), pair)]


def test_budget_uses_paired_ratios_not_ratio_of_medians(bench):
    # Drift makes ratio-of-medians 1.01, hiding three 2x slower pairs.
    result = bench['summarize'](rows([1, 100, 100, 1, 100], [2, 101, 200, 2, 101]), 1.02)
    assert result['ratio'] == 2
    assert not result['passed']


def test_command_rejects_regression_hidden_by_drift(bench, tmp_path, monkeypatch):
    values = {'baseline': iter([1, 100, 100, 1, 100]), 'candidate': iter([2, 101, 200, 2, 101])}
    def fake_run(command, **kwargs):
        label = 'candidate' if command[0] == sys.executable else 'baseline'
        prefix = ROOT if label == 'candidate' else Path('/baseline')
        value = next(values[label])
        row = dict(median_us=value, samples_us=[value] * 9, python=sys.version, numpy_version='2.4.6',
                   prefix=str(prefix), version='0.5.1', package=str(prefix / 'py/polygrad/__init__.py'),
                   library=str(prefix / 'build/libpolygrad.so'))
        return SimpleNamespace(returncode=0, stdout=json.dumps(row), stderr='')
    monkeypatch.setattr(bench['subprocess'], 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['bench', '--baseline-python', '/baseline/bin/python',
                                     '--workload', 'eager', '--rounds', '5',
                                     '--output', str(tmp_path / 'report.json')])
    assert bench['main']() == 1


def test_budget_keeps_every_pair_and_does_not_retry_for_a_pass(bench):
    data = rows([100] * 5, [90, 95, 96, 110, 100])
    before = copy.deepcopy(data)
    result = bench['summarize'](data, 1.02)
    assert result['ratio'] == .96
    assert result['pair_ratios'] == [.9, .95, .96, 1.1, 1.0]
    assert result['passed'] and data == before


def test_training_regression_cannot_hide_behind_fast_eager_calls(bench):
    data = [dict(row, workload=name)
            for name, times in [('eager', [70] * 5), ('training', [110] * 5)]
            for row in rows([100] * 5, times)]
    report = bench['summarize_workloads'](data, 1.02)
    assert report['workloads']['eager']['passed']
    assert not report['workloads']['training']['passed']
    assert not report['passed']


def test_default_gate_measures_training_eager_jit_and_numpy(bench, tmp_path, monkeypatch):
    calls = []
    def fake_run(command, **kwargs):
        label = 'candidate' if command[0] == sys.executable else 'baseline'
        workload = ('jit_readback' if 'TinyJit' in command[-1] else 'training' if 'Adam' in command[-1]
                    else 'numpy' if 'values = np.linspace' in command[-1] else 'eager')
        calls.append((label, workload))
        prefix = ROOT if label == 'candidate' else Path('/baseline')
        value = 110 if label == 'candidate' and workload == 'training' else 100
        row = dict(median_us=value, samples_us=[value] * 9, python=sys.version, numpy_version='2.4.6',
                   prefix=str(prefix), version='0.5.1', package=str(prefix / 'py/polygrad/__init__.py'),
                   library=str(prefix / 'build/libpolygrad.so'))
        return SimpleNamespace(returncode=0, stdout=json.dumps(row), stderr='')
    monkeypatch.setattr(bench['subprocess'], 'run', fake_run)
    output = tmp_path / 'report.json'
    monkeypatch.setattr(sys, 'argv', ['bench', '--baseline-python', '/baseline/bin/python',
                                     '--rounds', '5', '--output', str(output)])
    assert bench['main']() == 1
    assert len(calls) == 40
    for name in ('eager', 'training', 'jit_readback', 'numpy'):
        assert sum(workload == name for _, workload in calls) == 10
    assert not json.loads(output.read_text())['workloads']['training']['passed']


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf')])
def test_invalid_timings_fail_closed(bench, bad):
    data = rows([100] * 5, [100] * 5)
    data[0]['median_us'] = bad
    with pytest.raises(ValueError):
        bench['summarize'](data, 1.02)


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'few'])
def test_incomplete_pairs_fail_closed(bench, mutation):
    data = rows([100] * 5, [100] * 5)
    if mutation == 'missing': data.pop()
    elif mutation == 'duplicate': data.append(dict(data[0]))
    else: data = data[:6]
    with pytest.raises(ValueError):
        bench['summarize'](data, 1.02)


def pair_metadata():
    return [dict(label=label, package=str(prefix / 'py/polygrad/__init__.py'),
                 library=str(prefix / 'build/libpolygrad.so'), prefix=str(prefix),
                 python=sys.version, numpy_version='2.4.6')
            for label, prefix in [('baseline', Path('/baseline')), ('candidate', ROOT)]]


@pytest.mark.parametrize('mutation', ['package', 'library', 'python', 'numpy', 'outside', 'candidate'])
def test_contaminated_pair_fails_closed(bench, mutation):
    pair = pair_metadata()
    bench['validate_pair'](pair)
    if mutation in ('package', 'library'):
        pair[0][mutation] = pair[1][mutation]
    elif mutation == 'outside': pair[0]['library'] = '/another/lib.so'
    elif mutation == 'candidate': pair[1]['library'] = str(ROOT / 'stale/lib.so')
    else: pair[0]['python' if mutation == 'python' else 'numpy_version'] = 'different'
    with pytest.raises(ValueError):
        bench['validate_pair'](pair)


def test_tampered_archive_is_rejected_before_install(bench, tmp_path, monkeypatch):
    artifact = tmp_path / 'wrong.tar.gz'
    artifact.write_bytes(b'not the published package')
    def no_subprocess(*args, **kwargs):
        pytest.fail('unverified archive reached installation')
    monkeypatch.setattr(bench['subprocess'], 'run', no_subprocess)
    with pytest.raises(ValueError, match='pinned published artifact'):
        bench['prepare_baseline'](tmp_path / 'baseline', artifact)
    assert not (tmp_path / 'baseline/venv').exists()


@pytest.mark.parametrize('outside', [False, True])
def test_candidate_versioned_library_identity(bench, tmp_path, monkeypatch, outside):
    checkout = tmp_path / 'checkout'
    package = checkout / 'py/polygrad/__init__.py'
    package.parent.mkdir(parents=True)
    package.touch()
    build = checkout / 'build'
    build.mkdir()
    target = (tmp_path if outside else build) / 'libpolygrad.so.108'
    target.touch()
    (build / 'libpolygrad.so').symlink_to(target)
    monkeypatch.setitem(bench['validate_pair'].__globals__, 'ROOT', checkout)
    pair = pair_metadata()
    pair[1].update(package=str(package), library=str(target))
    if outside:
        with pytest.raises(ValueError, match='candidate loaded outside checkout'):
            bench['validate_pair'](pair)
    else:
        # The loader reports the real SONAME file; the Makefile exposes its
        # unversioned symlink. Both must identify this checkout's exact build.
        bench['validate_pair'](pair)


def test_existing_baseline_directory_is_not_reused(bench, tmp_path):
    with pytest.raises(FileExistsError):
        bench['prepare_baseline'](tmp_path)


def test_preparation_uses_isolated_pinned_install(bench, tmp_path, monkeypatch):
    import hashlib
    import numpy
    from test import test_package_install

    artifact = tmp_path / 'package.tar.gz'
    artifact.write_bytes(b'fixture package')
    spec = dict(version='fixture', filename=artifact.name,
                sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    read_text = Path.read_text
    def fixture_text(path, *args, **kwargs):
        return json.dumps(spec) if path.name == 'python_performance_baseline.json' else read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', fixture_text)
    calls = []
    monkeypatch.setattr(test_package_install, 'run', lambda command, cwd, env, log: calls.append((command, env)))
    for name in ('PIP_TARGET', 'PIP_PREFIX', 'PIP_USER', 'PYTHONPATH', 'PYTHONHOME', 'POLY_LIB'):
        monkeypatch.setenv(name, '/unrelated')
    work = tmp_path / 'baseline'
    python, version = bench['prepare_baseline'](work, artifact)
    assert python == work / 'venv/bin/python' and version == 'fixture'
    install, env = calls[1]
    assert install[:7] == [str(python), '-I', '-m', 'pip', '--isolated', 'install', '--no-cache-dir']
    assert f'numpy=={numpy.__version__}' in install
    assert install[-1] == str(work / artifact.name)
    assert not set(('PIP_TARGET', 'PIP_PREFIX', 'PIP_USER', 'PYTHONPATH', 'PYTHONHOME', 'POLY_LIB')) & env.keys()
    assert json.loads((work / 'provenance.json').read_text())['sha256'] == spec['sha256']


def test_optimizer_scaling_fails_one_large_step_despite_faster_small_steps(tmp_path, monkeypatch):
    bench = runpy.run_path(str(ROOT / 'bench/bench_optimizer_scaling.py'))
    builds = {key: {'executable': str(tmp_path / key / 'build/libpolygrad.so')}
              for key in ('baseline', 'candidate')}
    monkeypatch.setitem(bench['main'].__globals__, 'prepare', lambda *args, **kwargs: builds)
    monkeypatch.setitem(bench['main'].__globals__, 'verify_updates',
                        lambda *args: dict(parameters_sha256='a' * 64))

    def fake_output(command, **kwargs):
        if command[0] == 'git':
            return bench['BASELINE']
        if command[-1] == '--version':
            return 'test compiler'
        if command[-1].endswith('.npz'):
            path = Path(command[-1])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, x=[], y=[], history=np.zeros((7, int(command[-3]) // 2, 9, 8)))
            return ''
        candidate = kwargs['cwd'].name == 'candidate'
        slow = command[-2:] == ['96', 'Adam']
        value = (106 if slow else 60) if candidate else 100
        return json.dumps(dict(median_us=value, parameters_sha256='a' * 64,
                               steps_us=[200 if candidate else 100] + [value] * 5,
                               backward_us=[10] * 6, training_us=[300] * 6))

    output = tmp_path / 'scaling.json'
    monkeypatch.setattr(bench['subprocess'], 'check_output', fake_output)
    monkeypatch.setattr(sys, 'argv', ['bench', '--output', str(output)])
    assert bench['main']() == 1
    workloads = json.loads(output.read_text())['workloads']
    assert set(workloads) == {'SGD-16', 'Adam-16', 'SGD-96', 'Adam-96'}
    assert [name for name, result in workloads.items() if not result['passed']] == ['Adam-96']
    for result in workloads.values():
        assert result['phase_ratios'] == dict(first_step=2, backward=1, training=1)
        assert [row['label'] for row in result['rows']] == ['baseline', 'candidate', 'candidate', 'baseline'] * 3


def test_optimizer_scaling_requires_matching_parameters_and_all_six_pairs():
    bench = runpy.run_path(str(ROOT / 'bench/bench_optimizer_scaling.py'))
    checked = {label: dict(parameters_sha256='a' * 64) for label in ('baseline', 'candidate')}
    data = [dict(row, parameters_sha256='a' * 64, steps_us=[row['median_us']] * 6,
                 backward_us=[20] * 6, training_us=[150] * 6) for row in rows([100] * 6, [105] * 6)]
    assert bench['evaluate'](data, checked)['passed']
    with pytest.raises(ValueError):
        bench['evaluate'](data[:-2], checked)
    data[-1]['parameters_sha256'] = 'b' * 64
    with pytest.raises(ValueError):
        bench['evaluate'](data, checked)
    # Even six identical timed runs must match the independent check.
    for row in data:
        if row['label'] == 'candidate':
            row['parameters_sha256'] = 'b' * 64
    with pytest.raises(ValueError):
        bench['evaluate'](data, checked)
    checked['candidate']['parameters_sha256'] = 'b' * 64
    assert bench['evaluate'](data, checked)['passed']


@pytest.mark.parametrize('optimizer', ['SGD', 'Adam'])
def test_optimizer_scaling_checks_each_update_even_when_final_weights_match(optimizer):
    bench = runpy.run_path(str(ROOT / 'bench/bench_optimizer_scaling.py'))
    x = np.zeros((16, 8))
    y = np.full_like(x, 4.)
    # One zero linear layer. Only the eight equal biases have a gradient.
    history = np.zeros((7, 1, 9, 8), dtype=np.float32)
    m = v = 0.
    for i in range(1, 7):
        bias = float(history[i-1, 0, 8, 0])
        a = np.tanh(bias)
        g = (a - 4.) * (1 - a*a) / 4
        if optimizer == 'Adam':
            m, v = .9*m + .1*g, .999*v + .001*g*g
            g = m / (1 - .9**i) / (np.sqrt(v / (1 - .999**i)) + 1e-8)
        history[i, 0, 8] = bias - .01*g
    verify = bench['verify_updates']
    assert verify(x, y, history, optimizer)['max_abs'] < 1e-7
    for error in (1e-3, 5e-5, np.nan):
        bad = history.copy()
        bad[3, 0, 0, 0] = error
        with pytest.raises(ValueError, match='step 3'):
            verify(x, y, bad, optimizer)
