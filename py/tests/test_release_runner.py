"""Release orchestration controls use tiny Make fixtures, not the real matrix."""

import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def runner():
    return runpy.run_path(str(ROOT / 'scripts/test_release.py'))


def test_release_build_syncs_both_mirrors_and_preflight_checks_them():
    def commands(target):
        return subprocess.check_output(['make', '-n', target], cwd=ROOT, text=True)

    build = commands('build-js-prebuild')
    for script in ('py/scripts/sync-csrc.py', 'js/scripts/sync-csrc.js'):
        assert build.index('scripts/extension_bindings.py --core') < build.index(script)
        assert build.index(script) < build.index('scripts/build_js_prebuild.sh')
    preflight = commands('test-release-preflight')
    assert preflight.index('scripts/verify-source-mirrors.py') < preflight.index('scripts/test_release.py --preflight')
    assert 'sync-csrc' not in preflight


def test_mirror_check_covers_conditional_and_common_addon_sources():
    gyp = (ROOT / 'js/binding.gyp').read_text()
    required = set(re.findall(r'["\']csrc/([^"\']+\.c)["\']', gyp))
    verify = runpy.run_path(str(ROOT / 'scripts/verify-source-mirrors.py'))
    checked = {p.as_posix() for p in verify['js_manifest']()}
    assert required
    missing = required - checked
    assert not missing, sorted(missing)


def test_release_manifest_covers_required_lanes_once(runner):
    targets = [gate['target'] for gate in runner['release_gates']()]
    assert targets[0] == 'test-release-preflight'
    assert len(targets) == len(set(targets))
    semantic = next(g for g in runner['release_gates']() if g['target'] == 'test-semantic-invariants')
    assert semantic['variables']['INVARIANT_CC'] == 'gcc'
    assert {'test', 'test-x86', 'test-interp', 'test-cuda', 'test-py',
            'test-py-x86', 'test-hf-e2e', 'test-qwen3', 'test-js-browser', 'test-browser-env',
            'test-wasm-performance-structure',
            'test-js-native-cpu', 'test-js-native-x86', 'test-js-native-interp',
            'test-js-native-cuda', 'test-js-native-gc', 'test-js-wasm',
            'test-py-sdist-install', 'test-py-min-install', 'test-js-package-install',
            'test-parity', 'test-parity-graph', 'test-parity-cuda',
            'test-compat-tinygrad-upstream-ratchet', 'test-compat-tinygrad-ops',
            'test-compat-tinygrad-nn', 'test-compat-tinygrad-policy', 'test-nn-wasm',
            'test-reference-parity', 'test-analyze-reviewed', 'test-release-op-census', 'format-check',
            'verify-source-mirrors', 'test-semantic-invariants', 'fuzz-smoke', 'fuzz-imports', 'test-release-c-performance',
            'bench-hlb-cuda-semantic', 'bench-hlb-cuda-timing'} <= set(targets)
    assert not {'test-all', 'verify', 'test-parity-opt', 'test-release-packages',
                'reference-migration-check', 'test-parity-op-census', 'analyze',
                'test-hip', 'test-browser', 'publish-py', 'publish-js'} & set(targets)
    assert targets.index('test-js-browser') < targets.index('test-wasm-performance-structure')
    assert targets.index('test-analyze-reviewed') < targets.index('bench-hlb-cuda-semantic')
    assert 'test-symbolic-z3-supported' in targets
    assert 'test-release-py-performance' in targets
    integer = next(g for g in runner['release_gates']() if g['target'] == 'test-py-integer-safety')
    assert integer['variables']['INTEGER_TEST_DEVICES'] == 'CPU INTERP X86 CUDA'
    assert 'test-native-install' in targets
    assert {'test-cli', 'test-cli-cuda'} <= set(targets)
    assert {'test-model-workloads', 'test-generative-soak'} <= set(targets)
    assert {'test-special-math', 'test-tokenizer-parity', 'test-extension-sdk', 'test-qwen35', 'test-gated-delta'} <= set(targets)
    assert {'test-kernels', 'test-extension', 'test-examples', 'test-llama-pretrained', 'test-onnx-encoder'} <= set(targets)
    assert targets.index('test-release-py-performance') < targets.index('test')
    perf = next(g for g in runner['release_gates']() if g['target'] == 'test-release-py-performance')
    assert perf['variables']['PY_PERF_OUTPUT'] == '{output}/python-performance/report.json'
    c_perf = next(g for g in runner['release_gates']() if g['target'] == 'test-release-c-performance')
    assert c_perf['variables']['C_PERF_OUTPUT'] == '{output}/c-performance/report.json'
    for target in ('bench-hlb-cuda-semantic', 'bench-hlb-cuda-timing'):
        gate = next(g for g in runner['release_gates']() if g['target'] == target)
        assert gate['variables']['HLB_BENCH_DIR'] == '{output}/hlb'
    assert 'bench-smoke-regression' not in targets
    assert 'test-symbolic-z3' not in targets and 'test-symbolic-z3-fixed' not in targets
    assert targets[-1] == 'bench-hlb-cuda-timing'
    ops = next(g for g in runner['release_gates']() if g['target'] == 'test-compat-tinygrad-ops')
    assert '--baseline scripts/tinygrad_upstream.json' in ops['variables']['UPSTREAM_COMPAT_ARGS']
    assert '--timeout 3600' in ops['variables']['UPSTREAM_COMPAT_ARGS']
    nn = next(g for g in runner['release_gates']() if g['target'] == 'test-compat-tinygrad-nn')
    assert nn['variables']['UPSTREAM_COMPAT_DIR'] == '{output}/upstream-nn'
    assert 'UPSTREAM_COMPAT_ARGS' not in nn['variables']  # Makefile supplies the reviewed baseline once.
    policy = next(g for g in runner['release_gates']() if g['target'] == 'test-compat-tinygrad-policy')
    assert policy['variables']['UPSTREAM_POLICY_TESTS'].split() == [
        'test/runtime/test_setitem.py', 'test/runtime/test_tensor.py', 'test/null/test_indexing.py']
    assert policy['variables']['UPSTREAM_COMPAT_DIR'] == '{output}/upstream-policy'


@pytest.mark.parametrize('ctype_locale', [None, 'C'])
def test_c_gate_has_no_browser_build_and_browser_snapshot_runs_serially(ctype_locale):
    import locale
    previous = locale.setlocale(locale.LC_CTYPE)
    try:
        if ctype_locale is not None:
            locale.setlocale(locale.LC_CTYPE, ctype_locale)
        makefile = (ROOT / 'Makefile').read_text(encoding='utf-8')
    finally:
        locale.setlocale(locale.LC_CTYPE, previous)
    assert re.search(r'^test: (.*)$', makefile, re.M).group(1).split() == [
        'build/polygrad_test', 'test-alloc-failures', 'test-hip-diagnostics',
        'test-settings', 'test-model-diagnostics']
    assert re.search(r'^test-alloc-failures: (.*)$', makefile, re.M).group(1).split() == [
        '$(ALLOC_FAILURE_TESTS)', 'build/test_gather_query']
    # A recipe, not a sibling prerequisite: both browser steps write js/dist.
    assert 'test-browser: test-js-browser\n\t$(MAKE) test-wasm-performance-structure\n' in makefile
    assert 'test-wasm-performance-structure update-wasm-performance-structure: test-bench-wasm wasm-pkg' in makefile
    assert '--no-kernels --warmup 0 --iters 1 --snapshot test/fixtures/wasm_performance_generic.json' in makefile


def test_release_times_eager_optimizer_scaling_after_installed_baseline():
    makefile = (ROOT / 'Makefile').read_text(encoding='utf-8')
    recipe = re.search(r'^test-release-py-performance:.*\n((?:\t.*\n)+)', makefile, re.M).group(1)
    assert recipe.index('bench_python_eager.py') < recipe.index('bench_optimizer_scaling.py')
    assert '$(dir $(PY_PERF_OUTPUT))optimizer-scaling.json' in recipe
    assert '--params 16 96 256' in recipe
    assert 'OPTIMIZER_BASELINE' not in recipe


def test_onnx_encoder_uses_its_browser_fixture_without_unrelated_performance_gate():
    makefile = (ROOT / 'Makefile').read_text(encoding='utf-8')
    recipe = re.search(r'^test-onnx-encoder:.*\n((?:\t.*\n)+)', makefile, re.M).group(1)
    assert "POLY_ONNX_ENCODER_DIR='$(abspath $(ONNX_ENCODER_DIR))'" in recipe
    assert 'POLY_BROWSER_DEVICES=auto,webgpu $(MAKE) test-js-browser' in recipe
    assert '$(MAKE) test-browser\n' not in recipe


@pytest.mark.parametrize('mismatch', [False, True])
def test_candidate_versions_must_agree(runner, tmp_path, mismatch):
    (tmp_path / 'py').mkdir()
    (tmp_path / 'js').mkdir()
    (tmp_path / 'py/pyproject.toml').write_text('[project]\nversion = "0.5.2"\n')
    (tmp_path / 'js/package.json').write_text(json.dumps(dict(version='0.5.2')))
    (tmp_path / 'js/package-lock.json').write_text(json.dumps(dict(
        version='0.5.2', packages={'': dict(version='0.5.1' if mismatch else '0.5.2')})))
    if mismatch:
        with pytest.raises(ValueError, match='version mismatch'):
            runner['candidate_version'](tmp_path)
    else:
        assert runner['candidate_version'](tmp_path) == '0.5.2'


def test_release_stops_before_matrix_when_preflight_fails(runner, tmp_path):
    (tmp_path / 'Makefile').write_text(
        'test-release-preflight:\n\t@exit 3\n'
        'next:\n\t@touch should-not-run\n')
    gates = [dict(target=t, variables={}) for t in ('test-release-preflight', 'next')]
    output = tmp_path / 'results'
    assert runner['run_release'](tmp_path, output, ['make'], gates, {}) == 1
    assert not (tmp_path / 'should-not-run').exists()
    report = json.loads((output / 'summary.json').read_text())
    assert [g['status'] for g in report['gates']] == ['failed', 'not_run']


def test_release_preflight_checks_actual_compiler_and_python(runner, tmp_path, monkeypatch):
    # The real 3.9 execution belongs to test-py-min-install. A configured
    # probe double keeps orchestration tests independent of a local 3.9 path.
    floor_python = tmp_path / 'python39'
    floor_python.write_text('#!/bin/sh\necho "CPython 3.9"\nexit 0\n')
    floor_python.chmod(0o700)
    # Fixture contents and audit-tool identity have separate tests. This case
    # executes the actual kernel compiler and Python version probes only.
    monkeypatch.setitem(runner['preflight'].__globals__, 'fixture_errors', lambda _: [])
    review = json.loads((ROOT / 'test/fixtures/analyzer_reviews.json').read_text())
    tools = {}
    for name, version in [('CLANG_FORMAT', 'clang-format version 14.0.6'),
                          ('ANALYZER_CC', review['context']['clang'].rstrip('\n'))]:
        tool = tmp_path / name
        tool.write_text(f'#!{sys.executable}\nprint({version!r})\n')
        tool.chmod(0o700)
        tools[name] = str(tool)
    variables = dict(CC='clang', PYTHON=sys.executable, PARITY_PY=sys.executable,
                     PYTHON_MIN=str(floor_python), HF_PYTHON=str(floor_python),
                     SPECIAL_PYTHON=str(floor_python), **tools)
    assert runner['preflight'](variables) == 0
    # GCC accepts the C11 core, but not the CPU renderer's __fp16 storage type.
    assert runner['preflight'](dict(variables, CC='gcc')) == 1
    wrong_python = tmp_path / 'python'
    wrong_python.write_text('#!/bin/sh\necho "CPython 3.12"\nexit 1\n')
    wrong_python.chmod(0o700)
    assert runner['preflight'](dict(variables, PYTHON=str(wrong_python))) == 1
    assert runner['preflight'](dict(variables, PYTHON_MIN=str(wrong_python))) == 1
    # The audit interpreter cannot stand in for the floor interpreter.
    assert runner['preflight'](dict(variables, PYTHON_MIN=sys.executable)) == 1


def test_release_preflight_decodes_diagnostics_under_ascii_locale(tmp_path):
    compiler = tmp_path / 'compiler'
    compiler.write_bytes(b'#!/bin/sh\nprintf "\\342\\200\\230bad type\\342\\200\\231\\n" >&2\nexit 1\n')
    compiler.chmod(0o700)
    code = (f"import runpy; r=runpy.run_path({str(ROOT / 'scripts/test_release.py')!r}); "
            f"assert r['preflight']({dict(CC=str(compiler), PYTHON=sys.executable, PARITY_PY=sys.executable)!r}) == 1")
    result = subprocess.run([sys.executable, '-c', code],
                            env=dict(os.environ, LC_ALL='C', PYTHONUTF8='0', PYTHONCOERCECLOCALE='0'),
                            capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('missing,tsc,expected', [
    ('scipy', 'Version 5.2.2', 1), ('mpmath', 'Version 5.2.2', 1),
    (None, None, 1), (None, 'Version 5.1.6', 1), (None, 'Version 5.2.2', 0),
])
def test_release_preflight_checks_numerical_references_and_typescript(runner, monkeypatch, missing, tsc, expected):
    monkeypatch.setitem(runner['preflight'].__globals__, 'fixture_errors', lambda _: [])
    review = json.loads((ROOT / 'test/fixtures/analyzer_reviews.json').read_text())

    def run(command, **kwargs):
        output = 'clang-format version 14.0.6\n'
        if command[0] == 'analyzer':
            output = review['context']['clang']
        if Path(command[0]).name == 'tsc':
            assert command[1:] == ['--version']
            if tsc is None:
                raise FileNotFoundError(command[0])
            output = tsc
        failed = missing is not None and command[0] == 'test-python' and missing in command[-1]
        return subprocess.CompletedProcess(command, int(failed), output,
                                           f'No module named {missing}' if failed else '')

    monkeypatch.setattr(subprocess, 'run', run)
    assert runner['preflight'](dict(PYTHON='test-python', SPECIAL_PYTHON='special-python',
                                    ANALYZER_CC='analyzer')) == expected


@pytest.mark.parametrize('tool,version', [('CLANG_FORMAT', 'clang-format version 18.0.0'),
                                         ('ANALYZER_CC', 'unreviewed clang')])
def test_release_preflight_rejects_unreviewed_tools(runner, tmp_path, tool, version):
    executable = tmp_path / 'tool'
    executable.write_text(f'#!/bin/sh\necho "{version}"\n', encoding='utf-8')
    executable.chmod(0o700)
    assert runner['preflight'](dict(CC='clang', PYTHON=sys.executable, PARITY_PY=sys.executable,
                                   **{tool:str(executable)})) == 1


def test_release_subprocesses_use_utf8(runner, tmp_path, monkeypatch):
    assert runner['release_environment'](tmp_path)['PYTHONUTF8'] == '1'
    monkeypatch.setenv('EMULATED_DTYPES', 'bfloat16')
    assert runner['release_environment'](tmp_path)['EMULATED_DTYPES'] == ''


@pytest.mark.parametrize('inherited', [None, '0', '1'])
def test_release_uses_device_default_kernel_policy(runner, tmp_path, monkeypatch, inherited):
    monkeypatch.delenv('POLY_KERNELS', raising=False)
    if inherited is not None:
        monkeypatch.setenv('POLY_KERNELS', inherited)
    assert 'POLY_KERNELS' not in runner['release_environment'](tmp_path)


def test_release_fixture_preflight_checks_missing_and_changed_bytes(runner, tmp_path):
    import hashlib
    data = b'pinned checkpoint'
    fixture = dict(variable='CHECKPOINT', default='default', fetch_target='fetch-model',
                   files={'weights': hashlib.sha256(data).hexdigest()})
    directory = tmp_path / 'chosen'
    directory.mkdir()
    variables = {'CHECKPOINT': str(directory)}
    check = lambda: runner['fixture_errors'](variables, tmp_path, [fixture])
    assert 'fetch-model' in check()[0]
    (directory / 'weights').write_bytes(data)
    assert check() == []
    (directory / 'weights').write_bytes(b'changed')
    assert 'hash mismatch' in check()[0]


def test_release_fixture_inventory_covers_pretrained_gates(runner):
    fixtures = {f['variable']: f for f in runner['SCOPE']['required_fixtures']}
    assert set(fixtures) == {'LLAMA_CHECKPOINT', 'ONNX_ENCODER_DIR'}
    assert set(fixtures['LLAMA_CHECKPOINT']['files']) == {'config.json', 'model.safetensors'}
    assert set(fixtures['ONNX_ENCODER_DIR']['files']) == {'onnx/model.onnx'}


def test_release_make_defaults_do_not_export_builtin_cc_or_ambient_python():
    env = {key: value for key, value in os.environ.items()
           if key not in ('CC', 'PYTHON', 'PYTHON_MIN', 'MAKEFLAGS', 'MAKEOVERRIDES', 'MFLAGS')}
    command = ['make', '-n', 'test-release', 'PARITY_PY=reviewed-python']
    defaults = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=True)
    assert "--make-var 'CC=clang'" in defaults.stdout
    assert "--make-var 'PYTHON=reviewed-python'" in defaults.stdout
    assert "--make-var 'PYTHON_MIN=python3.9'" in defaults.stdout
    explicit = subprocess.run(command + ['CC=gcc', 'PYTHON=other-python'],
                              cwd=ROOT, env=env, text=True, capture_output=True, check=True)
    assert "--make-var 'CC=gcc'" in explicit.stdout
    assert "--make-var 'PYTHON=other-python'" in explicit.stdout


def test_release_continues_after_failure_and_preserves_logs(runner, tmp_path):
    (tmp_path / 'Makefile').write_text(
        'first:\n\t@echo first\n\t@exit 7\n'
        'second:\n\t@test "$(TOKEN)" = "two words"\n\t@echo second\n')
    gates = [dict(target=t, variables={}) for t in ('first', 'second')]
    output = tmp_path / 'results'
    status = runner['run_release'](tmp_path, output, ['make'], gates, {'TOKEN': 'two words'})
    assert status == 1
    report = json.loads((output / 'summary.json').read_text())
    assert report['status'] == 'failed'
    assert report['acceptance_scope'] == f"polygrad-{report['candidate_version']}-supported"
    assert [g['status'] for g in report['gates']] == ['failed', 'passed']
    assert report['gates'][0]['exit_code'] != 0
    assert all(g['duration_seconds'] >= 0 for g in report['gates'])
    assert 'first' in (output / report['gates'][0]['log']).read_text()
    assert 'second' in (output / report['gates'][1]['log']).read_text()
    with pytest.raises(FileExistsError):
        runner['run_release'](tmp_path, output, ['make'], gates, {})


@pytest.mark.parametrize('target,variable,directory', [
    ('test-release-py-performance', 'PY_PERF_OUTPUT', 'python-performance'),
    ('test-release-c-performance', 'C_PERF_OUTPUT', 'c-performance'),
])
def test_performance_failure_blocks_release_and_keeps_private_report_path(runner, tmp_path, target, variable, directory):
    (tmp_path / 'Makefile').write_text(
        f'{target}:\n\t@test "$({variable})" != override.json\n\t@exit 1\n'
        'next:\n\t@echo next\n')
    gate = next(g for g in runner['release_gates']() if g['target'] == target)
    output = tmp_path / 'results'
    assert runner['run_release'](tmp_path, output, ['make'], [gate, dict(target='next', variables={})],
                                 {variable: 'override.json'}) == 1
    report = json.loads((output / 'summary.json').read_text())
    assert report['status'] == 'failed'
    assert [g['status'] for g in report['gates']] == ['failed', 'passed']
    assert f'{variable}={output}/{directory}/report.json' in report['gates'][0]['command']
    assert 'before' in report['gates'][0]['machine_conditions']
    assert 'after' in report['gates'][0]['machine_conditions']


def test_release_serializes_recursive_make_and_clears_filters(runner, tmp_path, monkeypatch):
    monkeypatch.setenv('MAKEFLAGS', 'ij8')
    monkeypatch.setenv('MAKEOVERRIDES', 'TOKEN=wrong')
    monkeypatch.setenv('POLY_TEST_FILTER', 'one-test')
    monkeypatch.setenv('DEV', 'X86')
    monkeypatch.setenv('POLY_BROWSER_SKIP_UNAVAILABLE', '1')
    (tmp_path / 'Makefile').write_text(
        'first: a b\n\t@test "$$DEV" = CPU\n'
        '\t@test -z "$$POLY_TEST_FILTER"\n'
        '\t@test "$$POLY_BROWSER_SKIP_UNAVAILABLE" = 0\n'
        '\t@test "$$POLY_BROWSER_DEVICES" = auto,interp,webgpu\n'
        '\t@test "$(HAS_CUDA)" = 1\n\t@test "$(HAS_HIP)" = 0\n'
        'a:\n\t@mkdir active\n\t@sleep 0.1\n\t@rmdir active\n'
        'b:\n\t@mkdir active\n\t@sleep 0.1\n\t@rmdir active\n')
    assert runner['run_release'](tmp_path, tmp_path / 'results', ['make'],
                                 [dict(target='first', variables={})], {}) == 0


def test_release_missing_executable_is_a_failure(runner, tmp_path):
    output = tmp_path / 'results'
    assert runner['run_release'](tmp_path, output, [str(tmp_path / 'missing')],
                                 [dict(target='first', variables={})], {}) == 1
    row = json.loads((output / 'summary.json').read_text())['gates'][0]
    assert row['status'] == 'failed'
    assert row['exit_code'] == 127


@pytest.mark.parametrize('path', [
    'src/new.c', 'src/model_metadata.h', 'scripts/extension_bindings.py',
    'vendor/cjson/cJSON.c', 'vendor/cjson/cJSON.h',
    'scripts/binding_rules.json', 'js/src/extension_api.json',
    'py/polygrad/extension_api.json', 'test/extension_methods_fixture.json', 'js/package-lock.json',
    'README.md', 'py/README.md', 'js/README.md', 'examples/config_mlp_fit.c',
    'py/examples/nn_linear_model_fit.py', 'js/examples/nn_linear_model_fit.js',
    'py/polygrad/nn/state.py', 'scripts/native-sdk.mk', 'scripts/polygrad.pc.in', 'cli/main.c', 'cli/io.h',
])
@pytest.mark.parametrize('existing', [False, True], ids=['new-file', 'edited-file'])
def test_release_rejects_source_changes_during_execution(runner, tmp_path, path, existing):
    from pathlib import PurePosixPath
    parent = PurePosixPath(path).parent
    if existing:
        (tmp_path / parent).mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text('original\n')
    (tmp_path / 'Makefile').write_text(f'first:\n\t@mkdir -p {parent}\n\t@echo changed > {path}\n')
    output = tmp_path / 'results'
    assert runner['run_release'](tmp_path, output, ['make'],
                                 [dict(target='first', variables={})], {}) == 1
    report = json.loads((output / 'summary.json').read_text())
    assert report['source_unchanged'] is False
    assert (path in report['source_inputs']) == existing
    assert report['gates'][0]['status'] == 'passed'
    assert report['gates'][0]['log_sha256']


@pytest.mark.parametrize('path', [
    'js/test/browser/tests.js', 'py/polygrad/_sdk/include/model_metadata.h',
    'py/polygrad/_sdk/extension_bindings.py', 'py/polygrad/_sdk/extension_api.json',
])
def test_generated_outputs_do_not_invalidate_source_evidence(runner, tmp_path, path):
    parent = Path(path).parent
    (tmp_path / 'Makefile').write_text(f'first:\n\t@mkdir -p {parent}\n\t@echo generated > {path}\n')
    output = tmp_path / 'results'
    assert runner['run_release'](tmp_path, output, ['make'],
                                 [dict(target='first', variables={})], {}) == 0
    report = json.loads((output / 'summary.json').read_text())
    assert report['source_unchanged'] is True
    assert path not in report['source_inputs']
    assert 'Makefile' in report['source_inputs']


@pytest.mark.parametrize('changed', [None, 'py/polygrad/nn/state.py'])
def test_readme_model_fixture_is_regenerated(tmp_path, changed):
    # An existing, newer fixture must still be rebuilt. Use the real Makefile
    # with a dry run and a stand-in library so this test never compiles the core.
    for directory in ('src', 'test', 'bench', 'vendor', 'py/polygrad/nn', 'build/readme', 'scripts', 'js/src', 'cli', 'examples/c'):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    for name in ('scripts/native-sdk.mk', 'py/pyproject.toml', 'src/core.h'):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    for name in ('README.md', 'test/export_readme_model.py', 'py/polygrad/nn/state.py', 'build/libpolygrad.so'):
        source = tmp_path / name
        source.write_text('input\n')
        os.utime(source, (1, 1))
    (tmp_path / 'build/readme/linear.pgb').write_bytes(b'old fixture')
    command = ['make', '-f', str(ROOT / 'Makefile'), '-n', '-o', 'build/libpolygrad.so']
    if changed:
        command += ['-W', changed]
    env = {k: v for k, v in os.environ.items() if k not in ('MAKEFLAGS', 'MFLAGS', 'MAKEOVERRIDES')}
    result = subprocess.run(command + ['build/readme/linear.pgb'], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'test/export_readme_model.py' in result.stdout, result.stdout


def test_release_interrupt_stops_children_and_marks_remaining_not_run(runner, tmp_path, monkeypatch):
    class Process:
        pid = 12345
        waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt
            return 0

    signals = []
    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kwargs: Process())
    monkeypatch.setattr(runner['os'], 'killpg', lambda pid, sig: signals.append((pid, sig)))
    output = tmp_path / 'results'
    gates = [dict(target=t, variables={}) for t in ('first', 'second')]
    assert runner['run_release'](tmp_path, output, ['make'], gates, {}) == 130
    report = json.loads((output / 'summary.json').read_text())
    assert report['status'] == 'interrupted'
    assert [g['status'] for g in report['gates']] == ['interrupted', 'not_run']
    assert signals == [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]


def test_release_lock_rejects_a_second_runner(runner, tmp_path, monkeypatch, capsys):
    # Use a private lock: this test itself also runs inside the real release.
    monkeypatch.setitem(runner['main'].__globals__, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['test_release.py', '--output', str(tmp_path / 'results')])
    (tmp_path / 'temp').mkdir()
    with (tmp_path / 'temp/test-release.lock').open('a') as lock:
        runner['fcntl'].flock(lock, runner['fcntl'].LOCK_EX | runner['fcntl'].LOCK_NB)
        with pytest.raises(SystemExit) as rejected:
            runner['main']()
    assert rejected.value.code == 2
    assert 'another test-release run' in capsys.readouterr().err
    assert not (tmp_path / 'results').exists()


def test_release_make_dry_run_does_not_execute_matrix(tmp_path):
    output = tmp_path / 'never-created'
    marker = tmp_path / 'interpreter-started'
    interpreter = tmp_path / 'interpreter.py'
    interpreter.write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n')
    command = ['make', '-n', 'test-release', f'RELEASE_DIR={output}',
               f'PARITY_PY={sys.executable} {interpreter}']
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert 'scripts/test_release.py' in run.stdout
    assert not marker.exists()
    assert not output.exists()
