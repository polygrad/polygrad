"""Synthetic runner evidence must never be confused with upstream acceptance."""

import copy
import json
import subprocess
import sys
import io
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('adapter', ['cpu-tensor', 'cpu-ops', 'cpu-nn'])
def test_baseline_runner_fingerprint_is_current(adapter):
    import hashlib
    root = Path(__file__).resolve().parents[2]
    baseline = json.loads((root / 'scripts/tinygrad_upstream.json').read_text())[adapter]
    assert baseline['contract']['runner_sha256'] == hashlib.sha256(
        (root / 'scripts/tinygrad_upstream.py').read_bytes()).hexdigest()


from scripts import tinygrad_upstream as upstream


@pytest.mark.parametrize("linked_child", [False, True])
def test_failure_paths_follow_shared_reference_directory(tmp_path, monkeypatch, linked_child):
    checkout = tmp_path / 'checkout'
    shared = tmp_path / 'shared'
    checkout.mkdir()
    shared.mkdir()
    if linked_child:
        (checkout / 'references').mkdir()
        (shared / '.uv-python').mkdir()
        (checkout / 'references/.uv-python').symlink_to(shared / '.uv-python', target_is_directory=True)
    else:
        (checkout / 'references').symlink_to(shared, target_is_directory=True)
    monkeypatch.setattr(upstream, 'ROOT', checkout)
    plugin = upstream.Results(io.StringIO(), shared / 'tinygrad')
    report = SimpleNamespace(outcome='failed', nodeid='example', when='call',
        longrepr=SimpleNamespace(reprcrash=SimpleNamespace(
            path=str(shared / '.uv-python/lib/unittest/case.py'), lineno=703,
            message='AssertionError: 51 not less than or equal to 0')))
    plugin.pytest_runtest_logreport(report)
    assert plugin.tests['example']['call']['detail'] == (
        '<polygrad>/references/.uv-python/lib/unittest/case.py:703: '
        'AssertionError: 51 not less than or equal to 0')


def test_xfail_signature_keeps_the_pytest_source_inside_any_environment(tmp_path, monkeypatch):
    packages = tmp_path / 'release-env/lib/python3.11/site-packages'
    monkeypatch.setattr(upstream.sysconfig, 'get_path', lambda key: str(packages))
    plugin = upstream.Results(io.StringIO(), tmp_path / 'tinygrad')
    crash = SimpleNamespace(path=str(packages / '_pytest/unittest.py'), lineno=295,
                            message='_pytest.outcomes.XFailed')
    plugin.pytest_runtest_logreport(SimpleNamespace(outcome='skipped', nodeid='example', when='call',
        wasxfail='reason: ', longrepr=SimpleNamespace(reprcrash=crash)))
    assert plugin.tests['example']['call'] == dict(outcome='skipped', xfail='reason: ',
        detail='<site-packages>/_pytest/unittest.py:295: _pytest.outcomes.XFailed')


@pytest.mark.parametrize('seed', [None, 0])
def test_nn_seed_resets_all_rngs_before_each_test(monkeypatch, tmp_path, seed):
    import random
    import numpy as np
    calls = []
    def recorder(name):
        return lambda value: calls.append((name, value))
    monkeypatch.setattr(random, 'seed', recorder('random'))
    monkeypatch.setattr(np.random, 'seed', recorder('numpy'))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(manual_seed=recorder('torch')))
    monkeypatch.setitem(sys.modules, 'tinygrad', SimpleNamespace(
        Tensor=SimpleNamespace(manual_seed=recorder('tensor'))))
    plugin = upstream.Results(io.StringIO(), tmp_path, seed=seed)
    for name in ('test_a', 'test_b'):
        plugin.pytest_runtest_setup(SimpleNamespace(nodeid=name))
    expected = [(name, 0) for name in ('random', 'numpy', 'torch', 'tensor')] * 2
    assert calls == ([] if seed is None else expected)


def test_aliases_preserve_module_identity_and_block_reference_fallback(tmp_path):
    provider = tmp_path / "fakeprovider"
    provider.mkdir()
    (provider / "__init__.py").write_text("class Tensor: pass\n")
    (provider / "ops.py").write_text("from . import Tensor\n")
    reference = tmp_path / "tinygrad"
    reference.mkdir()
    (reference / "__init__.py").write_text("raise AssertionError('reference loaded')\n")
    (reference / "missing.py").write_text("raise AssertionError('fallback loaded')\n")
    code = f"""
import importlib, sys
sys.path[:0] = [{str(upstream.ROOT)!r}, {str(tmp_path)!r}]
from scripts.tinygrad_upstream import ProviderAliases
sys.meta_path.insert(0, ProviderAliases('fakeprovider'))
import tinygrad, tinygrad.ops, fakeprovider, fakeprovider.ops
assert tinygrad is fakeprovider
assert tinygrad.ops is fakeprovider.ops
assert tinygrad.Tensor is tinygrad.ops.Tensor
assert tinygrad.ops.__spec__.name == 'fakeprovider.ops'
assert importlib.reload(fakeprovider.ops) is tinygrad.ops
try: import tinygrad.missing
except ModuleNotFoundError as exc: assert exc.name == 'fakeprovider.missing'
else: raise AssertionError('missing provider did not fail closed')
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("engine", ["polygrad", "tinygrad"])
def test_provider_evidence_rejects_foreign_module(tmp_path, monkeypatch, engine):
    from types import ModuleType
    module = ModuleType("tinygrad")
    path = tmp_path / "foreign.py"
    path.write_text("")
    module.__file__ = str(path)
    monkeypatch.setitem(sys.modules, "tinygrad", module)
    _, errors = upstream.provider_evidence(engine, tmp_path / "reference", tmp_path)
    assert any("foreign provider" in err for err in errors)
    if engine == "polygrad":
        assert any("duplicate provider object" in err for err in errors)


@pytest.mark.parametrize("engine", ["polygrad", "tinygrad"])
def test_provider_root_does_not_shadow_upstream_namespace_helpers(tmp_path, engine):
    root, reference = tmp_path / "pg", tmp_path / "tg"
    for path, content in (
        (root / "py/polygrad/__init__.py", "class Tensor: pass\n"),
        (root / "py/extra/__init__.py", "raise AssertionError('foreign extra package loaded')\n"),
        (reference / "tinygrad/__init__.py", "class Tensor: pass\n"),
        (reference / "extra/gradcheck.py", "from tinygrad import Tensor\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(upstream.ROOT)!r})
from scripts.tinygrad_upstream import configure_imports
configure_imports({engine!r}, Path({str(reference)!r}), Path({str(root)!r}))
import tinygrad, extra.gradcheck
assert Path(extra.gradcheck.__file__).resolve() == Path({str(reference / 'extra/gradcheck.py')!r})
assert extra.gradcheck.Tensor is tinygrad.Tensor
assert tinygrad.Tensor.__module__ == {engine!r}
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True)


def phases(status="passed", detail="AssertionError: expected 2"):
    return {
        "setup": {"outcome": "passed"},
        "call": {"outcome": status, **({"detail": detail} if status != "passed" else {})},
        "teardown": {"outcome": "passed"},
    }


def policy_evidence():
    contract = dict(reference_commit='pin', upstream_sha256='source',
                    test_sha256={'test/a.py': 'a'})
    tests = {f'{engine}:test/a.py::test_ok': dict(status='passed', phases=phases())
             for engine in ('tinygrad', 'polygrad')}
    tests['polygrad:test/a.py::test_gap'] = dict(status='failed', phases=phases('failed'))
    row = dict(contract=contract, tests=tests, errors=[], source_inputs={'lib': 'hash'})
    baseline = upstream.baseline_candidate(row)
    baseline['tests']['polygrad:test/a.py::test_gap']['reason'] = 'Reviewed unsupported capability'
    reports = [copy.deepcopy(row) for _ in range(6)]
    for i, report in enumerate(reports):
        report['contract']['polygrad_environment'] = upstream.worker_environment(None, engine='polygrad',
            poly_device=('cpu', 'interp')[i // 3], logical_policy=('always', 'until_realize', 'never')[i % 3])
    return reports, baseline


def test_policy_matrix_accepts_only_reviewed_identical_outcomes():
    reports, baseline = policy_evidence()
    assert upstream.policy_matrix_errors(reports, baseline) == []


def test_policy_matrix_requires_the_cross_device_case_to_run():
    reports, _ = policy_evidence()
    key = 'polygrad:test/a.py::test_gap'
    skipped = dict(status='skipped', phases=phases('skipped', 'needs another device'))
    passed = dict(status='passed', phases=phases())
    for i, report in enumerate(reports):
        report['tests'][key] = skipped if i < 3 else passed
    baseline = upstream.baseline_candidate(reports[0])
    baseline['tests'][key].update(reason='destination on CPU', pass_on='interp')
    assert upstream.policy_matrix_errors(reports, baseline) == []
    for i in range(6):
        changed = copy.deepcopy(reports)
        changed[i]['tests'][key] = passed if i < 3 else skipped
        assert upstream.policy_matrix_errors(changed, baseline)
    for report in reports[3:]:
        report['tests'][key] = skipped
    assert upstream.policy_matrix_errors(reports, baseline)


@pytest.mark.parametrize('change', ['missing', 'changed', 'unreviewed', 'source', 'pin', 'test_hash', 'execution', 'lanes', 'policy'])
def test_policy_matrix_rejects_incomplete_or_changed_evidence(change):
    reports, baseline = policy_evidence()
    if change == 'missing': del reports[2]['tests']['polygrad:test/a.py::test_ok']
    if change == 'changed': reports[2]['tests']['polygrad:test/a.py::test_ok']['status'] = 'failed'
    if change == 'unreviewed': baseline['tests']['polygrad:test/a.py::test_gap']['reason'] = 'UNREVIEWED'
    if change == 'source': reports[2]['source_inputs']['lib'] = 'changed'
    if change == 'pin': reports[0]['contract']['reference_commit'] = 'new'
    if change == 'test_hash': reports[0]['contract']['test_sha256']['test/a.py'] = 'changed'
    if change == 'execution': reports[2]['errors'] = ['provider mismatch']
    if change == 'lanes': reports.pop()
    if change == 'policy': reports[2]['contract']['polygrad_environment']['POLY_LOGICAL'] = '1'
    assert upstream.policy_matrix_errors(reports, baseline)


def test_policy_matrix_runs_six_pg_lanes_and_reuses_original_reference(tmp_path, monkeypatch):
    from types import SimpleNamespace
    reports, baseline = policy_evidence()
    calls = []
    def run(argv):
        i = len(calls)
        calls.append(argv)
        lane = upstream.Path(argv[argv.index('--output') + 1])
        lane.mkdir()
        reports[i]['summary_by_engine'] = {'polygrad': {'passed': 1, 'failed': 1}}
        upstream.write_json(lane / 'report.json', reports[i])
        return 1  # Reviewed nonpasses are not accepted until matrix validation.
    monkeypatch.setattr(upstream, 'main', run)
    args = SimpleNamespace(reference=tmp_path, library=tmp_path / 'lib.so', timeout=10, adapter='cpu-tensor')
    assert upstream.run_policy_matrix(args, ['test/a.py'], baseline, tmp_path) == 0
    assert len(calls) == 6 and '--record-reference-lock' in calls[0]
    assert all(call[call.index('--adapter') + 1] == 'cpu-tensor' for call in calls)
    original = tmp_path / 'cpu-always/report.json'
    for argv in calls[1:]:
        assert '--record-reference-lock' not in argv
        assert argv[argv.index('--reuse-reference') + 1] == str(original)
        assert argv[argv.index('--reference-sha256') + 1] == upstream.digest(original)


@pytest.mark.parametrize("status", ["passed", "failed", "skipped"])
def test_phase_outcomes(status):
    assert upstream.outcome(phases(status)) == status


def test_setup_skip_error_teardown_error_and_xfail_are_not_passes():
    assert upstream.outcome({}) == "incomplete"
    assert upstream.outcome({"call": {"outcome": "passed"}}) == "incomplete"
    for phase in ("setup", "teardown"):
        rows = phases()
        rows[phase] = {"outcome": "failed"}
        assert upstream.outcome(rows) == "failed"
    assert upstream.outcome({"setup": {"outcome": "skipped"}, "teardown": {"outcome": "passed"}}) == "skipped"
    rows = phases("skipped")
    rows["call"]["xfail"] = "upstream expected failure"
    assert upstream.outcome(rows) == "xfailed"
    rows["call"]["outcome"] = "passed"
    assert upstream.outcome(rows) == "xpassed"


@pytest.fixture
def report():
    return {"contract": {"pin": "pinned", "tests": "hash", "environment": {"DEV": "CPU"}}, "errors": [],
            "tests": {"polygrad:test/a.py::test_ok": {"status": "passed", "phases": phases()},
                      "polygrad:test/a.py::test_bad": {"status": "failed", "phases": phases("failed")}}}


def test_only_exceptions_need_review_and_membership_is_locked(report):
    baseline = upstream.baseline_candidate(report)
    assert list(baseline["tests"]) == ["polygrad:test/a.py::test_bad"]
    baseline["tests"]["polygrad:test/a.py::test_bad"]["reason"] = "Known failure"
    assert baseline["inventory"]["test/a.py"]["count"] == 2
    tests = report["tests"]
    report["tests"] = dict(reversed(list(tests.items())))
    assert upstream.ratchet_errors(report, baseline) == []
    report["tests"]["polygrad:test/a.py::test_other"] = report["tests"].pop("polygrad:test/a.py::test_ok")
    assert upstream.ratchet_errors(report, baseline)


def test_policy_selection_uses_only_the_selected_inventory():
    reports, _ = policy_evidence()
    full = copy.deepcopy(reports[0])
    full["contract"]["test_sha256"]["test/b.py"] = "b"
    full["tests"]["polygrad:test/b.py::test_skip"] = dict(status="skipped", phases=phases("skipped"))
    baseline = upstream.baseline_candidate(full)
    for info in baseline["tests"].values():
        info["reason"] = "Reviewed"
    assert upstream.policy_matrix_errors(reports, baseline) == []
    baseline["inventory"]["test/a.py"]["sha256"] = "stale"
    assert upstream.policy_matrix_errors(reports, baseline)


def test_candidate_requires_manual_nonpass_review(report):
    baseline = upstream.baseline_candidate(report)
    assert upstream.ratchet_errors(report, baseline) == ["unreviewed nonpass: polygrad:test/a.py::test_bad"]
    baseline["tests"]["polygrad:test/a.py::test_bad"]["reason"] = "Synthetic fixture only"
    assert upstream.ratchet_errors(report, baseline) == []


def test_reference_reuse_is_hash_locked_and_never_reuses_polygrad(tmp_path):
    log = tmp_path / 'control.log'
    log.write_text('synthetic control, not acceptance')
    lock = {'reference': 'pin', 'dependencies': 'content hashes', 'environment': 'CPU'}
    run = {'engine': 'tinygrad', 'selection': 'test/a.py', 'exit_code': 0,
           'errors': [], 'collection': [], 'collected': ['test/a.py::test_ok'],
           'tests': {'test/a.py::test_ok': {'status': 'passed', 'phases': phases()}},
           'artifacts': {str(log): upstream.digest(log)}}
    data = {'reference_lock': lock, 'errors': [], 'runs': [run, dict(run, engine='polygrad')]}
    path = tmp_path / 'report.json'
    upstream.write_json(path, data)
    sha = upstream.digest(path)
    reused = upstream.reuse_reference_runs(path, sha, lock, ['test/a.py'])
    assert list(reused) == ['test/a.py']
    assert reused['test/a.py']['engine'] == 'tinygrad'
    assert reused['test/a.py']['reused_from']['sha256'] == sha
    with pytest.raises(ValueError, match='lock'):
        upstream.reuse_reference_runs(path, sha, dict(lock, reference='other'), ['test/a.py'])
    with pytest.raises(ValueError, match='selection'):
        upstream.reuse_reference_runs(path, sha, lock, ['test/missing.py'])
    log.write_text('changed')
    with pytest.raises(ValueError, match='artifact'):
        upstream.reuse_reference_runs(path, sha, lock, ['test/a.py'])
    path.write_text('{}')
    with pytest.raises(ValueError, match='report hash'):
        upstream.reuse_reference_runs(path, sha, lock, ['test/a.py'])


@pytest.mark.parametrize('env_key', ['PATH', 'LD_LIBRARY_PATH'])
def test_reference_lock_tracks_dependency_tool_and_environment_inputs(tmp_path, monkeypatch, env_key):
    from types import SimpleNamespace
    dependency = tmp_path / 'dependency.py'
    dependency.write_text('original')
    executable = tmp_path / 'python'
    executable.write_text('interpreter')
    compiler = tmp_path / 'clang'
    compiler.write_text('compiler')
    monkeypatch.setattr(upstream.sysconfig, 'get_path', lambda key: str(tmp_path))
    monkeypatch.setattr(upstream.sys, 'executable', str(executable))
    monkeypatch.setattr(upstream.shutil, 'which', lambda name: str(compiler))
    monkeypatch.setattr(upstream.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=''))
    reference = tmp_path / 'reference'
    inputs = {str(reference / 'test.py'): 'upstream', str(tmp_path / 'polygrad.c'): 'pg'}
    get_lock = lambda: upstream.reference_lock(reference, ['test.py'], None, inputs)
    original = get_lock()
    inputs[str(tmp_path / 'polygrad.c')] = 'changed'
    assert get_lock() == original  # only the reference may be reused
    for path in (dependency, compiler):
        content = path.read_text()
        path.write_text('changed')
        assert get_lock() != original
        path.write_text(content)
    monkeypatch.setenv(env_key, '/changed')
    assert get_lock() != original


def test_worker_preserves_explicit_toolchain_path_not_ambient_cc(tmp_path, monkeypatch):
    # Select clang through PATH, which the reference lock records. Ambient CC
    # is intentionally excluded from the isolated worker environment.
    selected_path = '/explicit/toolchain/bin:/usr/bin'
    monkeypatch.setenv('PATH', selected_path)
    monkeypatch.setenv('CC', '/unrecorded/compiler')
    environments = []

    def launch(command, **kwargs):
        environments.append(kwargs['env'])
        request = json.loads(Path(command[-1]).read_text())
        Path(request['result']).write_text(json.dumps({'exit_code': 0, 'tests': {}}))
        Path(request['events']).write_text('')
        return SimpleNamespace(wait=lambda timeout: 0)

    monkeypatch.setattr(upstream.subprocess, 'Popen', launch)
    for engine in ('tinygrad', 'polygrad'):
        result = upstream.run_one(tmp_path, engine, 'test/runtime/test_dtype.py',
                                  tmp_path, tmp_path / 'libpolygrad.so', 10)
        assert result['exit_code'] == 0
    assert len(environments) == 2
    for env in environments:
        assert env['PATH'] == selected_path
        assert 'CC' not in env


@pytest.mark.parametrize('error', ['crash', 'collection', 'missing_lock', 'transitive'])
def test_reference_reuse_rejects_incomplete_or_transitive_evidence(tmp_path, error):
    run = {'engine': 'tinygrad', 'selection': 'test/a.py', 'exit_code': 0,
           'errors': [], 'collection': [], 'collected': ['test/a.py::test_ok'],
           'tests': {'test/a.py::test_ok': {'status': 'passed', 'phases': phases()}},
           'artifacts': {str(tmp_path / 'log'): 'hash'}}
    data = {'reference_lock': {'pin': 'pinned'}, 'errors': [], 'runs': [run]}
    if error == 'crash': run['exit_code'] = 124
    elif error == 'collection': run['collection'] = [{'outcome': 'failed'}]
    elif error == 'missing_lock': del data['reference_lock']
    else: run['reused_from'] = {'report': 'other'}
    path = tmp_path / 'report.json'
    upstream.write_json(path, data)
    with pytest.raises(ValueError):
        upstream.reuse_reference_runs(path, upstream.digest(path), {'pin': 'pinned'}, ['test/a.py'])


@pytest.mark.parametrize("change", ["pin", "missing", "new", "regression", "skip", "failure_change", "improvement", "collection"])
def test_ratchet_detects_contract_and_outcome_changes(report, change):
    baseline = upstream.baseline_candidate(report)
    baseline["tests"]["polygrad:test/a.py::test_bad"]["reason"] = "Synthetic fixture only"
    if change == "pin":
        report["contract"] = {"pin": "another"}
    elif change == "missing":
        del report["tests"]["polygrad:test/a.py::test_ok"]
    elif change == "new":
        report["tests"]["polygrad:test/a.py::test_new"] = {"status": "passed", "phases": phases()}
    elif change in ("regression", "skip"):
        status = "failed" if change == "regression" else "skipped"
        report["tests"]["polygrad:test/a.py::test_ok"] = {"status": status, "phases": phases(status)}
    elif change == "failure_change":
        report["tests"]["polygrad:test/a.py::test_bad"]["phases"] = phases("failed", "RuntimeError: unrelated defect")
    elif change == "improvement":
        report["tests"]["polygrad:test/a.py::test_bad"] = {"status": "passed", "phases": phases()}
    else:
        report["errors"] = ["collection failed"]
    assert upstream.ratchet_errors(report, baseline)


def test_candidate_cannot_bless_collection_or_crash(report):
    report["errors"] = ["process exit -11"]
    with pytest.raises(ValueError, match="cannot baseline"):
        upstream.baseline_candidate(report)


@pytest.mark.parametrize("change", ["exit", "collection", "lost_test", "empty", "duplicate", "incomplete", "provider"])
def test_execution_admission_rejects_incomplete_evidence(change):
    run = {"exit_code": 0, "collected": ["test_ok"], "tests": {"test_ok": {"status": "passed"}}}
    assert upstream.execution_errors(run) == []
    if change == "exit":
        run["exit_code"] = -11
    elif change == "collection":
        run["collection"] = [{"outcome": "skipped"}]
    elif change == "lost_test":
        run["tests"] = {}
    elif change == "empty":
        run["collected"], run["tests"] = [], {}
    elif change == "duplicate":
        run["collected"] *= 2
    elif change == "incomplete":
        run["tests"]["test_ok"]["status"] = "incomplete"
    else:
        run["errors"] = ["foreign provider"]
    assert upstream.execution_errors(run)


def test_events_preserve_crash_progress(tmp_path):
    from types import SimpleNamespace
    path = tmp_path / "events.jsonl"
    with path.open("w") as events:
        results = upstream.Results(events, tmp_path)
        results.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid="test_ok")]))
        results.pytest_runtest_logstart("test_ok", None)
        results.pytest_runtest_logreport(SimpleNamespace(nodeid="test_ok", when="call", outcome="passed"))
        assert [json.loads(row)["event"] for row in path.read_text().splitlines()] == ["collected", "start", "phase"]
    assert upstream.outcome(results.tests["test_ok"]) == "incomplete"


def test_signature_ignores_only_source_line_numbers():
    a = {'status':'failed', 'phases':phases('failed', '<polygrad>/py/tensor.py:12: AssertionError: expected 12')}
    b = copy.deepcopy(a)
    b['phases']['call']['detail'] = '<polygrad>/py/tensor.py:24: AssertionError: expected 12'
    assert upstream.signature(a) == upstream.signature(b)
    assert ':12:' in a['phases']['call']['detail']  # raw evidence must remain intact
    b['phases']['call']['detail'] = '<polygrad>/py/tensor.py:24: AssertionError: expected 24'
    assert upstream.signature(a) != upstream.signature(b)


@pytest.mark.parametrize("path,count", [
    ("test/runtime/test_ops.py", 364), ("test/null/test_ops.py", 12),
    ("test/runtime/test_nn.py", 9), ("test/runtime/test_optim.py", 10), ("test/null/test_nn.py", 5),
    ("test/runtime/test_setitem.py", 46), ("test/null/test_setitem.py", 10),
    ("test/null/test_tensor.py", 48), ("test/runtime/test_dtype.py", 71),
])
def test_cpu_adapter_preserves_bodies_and_pinned_helpers(path, count):
    import ast
    source = (upstream.REFERENCE / path).read_text()
    helpers = (upstream.REFERENCE / 'test/helpers.py').read_text()
    adapted = upstream.adapt_cpu_test(source, path, helpers)
    def bodies(text):
        return [(n.name, ast.dump(ast.Module(body=n.body, type_ignores=[])))
                for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef)]
    # _assert also checks the renderer. The CPU branch retains both
    # index assertions even when the private renderer modules are absent.
    original = source.replace('isinstance(Device[Device.DEFAULT].renderer, (PTXRenderer, NIRRenderer))', 'False')
    before, after = bodies(original), bodies(adapted)
    assert sum(name.startswith('test_') for name, _ in before) == count
    for method in set(before):
        assert after.count(method) == before.count(method)
    originals = dict(bodies(helpers))
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.module == 'test.helpers':
            for alias in node.names:
                name = 'helper_test_exception' if alias.name == 'TensorTestCase' else alias.name
                assert (name, originals[name]) in after
    assert 'PTXRenderer' not in adapted and 'NIRRenderer' not in adapted
    for changed_source, changed_helpers in ((source + '\n', helpers), (source, helpers + '\n')):
        with pytest.raises(ValueError, match='source lock'):
            upstream.adapt_cpu_test(changed_source, path, changed_helpers)


def test_cpu_dtype_adapter_preserves_forced_emulation():
    path = 'test/runtime/test_dtype.py'
    source = (upstream.REFERENCE / path).read_text()
    helpers = (upstream.REFERENCE / 'test/helpers.py').read_text()
    adapted = upstream.adapt_cpu_test(source, path, helpers)
    assert adapted.count('Context(EMULATED_DTYPES=') == source.count('Context(EMULATED_DTYPES=') == 8
    assert adapted.count('supported_dtypes = Device[Device.DEFAULT].renderer.supported_dtypes()') == 1
    assert 'from polygrad' not in adapted


def test_cpu_ops_environment_uses_numeric_disabled_modes():
    # test_ops reads TINY_BACKEND with getenv's integer default, not a string.
    assert int(upstream.ENVIRONMENT['TINY_BACKEND']) == 0
    assert int(upstream.ENVIRONMENT['IMAGE']) == 0


def test_nn_baseline_runs_all_three_files_with_per_test_seed():
    root = Path(__file__).resolve().parents[2]
    baseline = json.loads((root / 'scripts/tinygrad_upstream.json').read_text())['cpu-nn']
    assert baseline['contract']['random_seed']['scope'] == 'test'
    assert upstream.worker_environment('cpu-nn')['RUN_SLOW'] == '1'
    assert 'RUN_SLOW' not in upstream.worker_environment(None)
    assert baseline["contract"]["engines"] == "both"
    for file, count in (('null/test_nn', 5), ('runtime/test_nn', 9), ('runtime/test_optim', 10)):
        # The runner separately checks identical provider collection.
        assert baseline['inventory'][f'test/{file}.py']['count'] == 2 * count


def test_worker_policy_and_backend_overrides_are_polygrad_only():
    original = dict(upstream.ENVIRONMENT)
    pg = upstream.worker_environment(None, engine='polygrad', logical_policy='never', poly_device='interp')
    tg = upstream.worker_environment(None, engine='tinygrad', logical_policy='never', poly_device='interp')
    assert pg['POLY_LOGICAL'] == '0' and pg['POLY_DEV'] == 'interp'
    for policy, value in [('always', '1'), ('until_realize', '2')]:
        assert upstream.worker_environment(None, engine='polygrad', logical_policy=policy)['POLY_LOGICAL'] == value
    assert tg == original
    assert upstream.worker_environment(None) == original
    assert upstream.ENVIRONMENT == original


@pytest.mark.parametrize('pg_status,tg_status,same_reason,accepted', [
    ('passed', 'passed', True, True),
    ('skipped', 'skipped', True, True),
    ('skipped', 'skipped', False, False),
    ('skipped', 'passed', True, False),
    ('passed', 'skipped', True, False),
    ('failed', 'failed', True, False),
    ('skipped', None, True, False),
])
def test_reference_skip_allowance_requires_identical_skip(pg_status, tg_status, same_reason, accepted):
    tests = {'polygrad:case': {'status': pg_status, 'phases': phases(pg_status, 'upstream skip')}}
    if tg_status is not None:
        tests['tinygrad:case'] = {'status': tg_status, 'phases': phases(tg_status, 'upstream skip' if same_reason else 'other')}
    assert (not upstream.unaccepted_outcomes(tests, allow_reference_skips=True)) == accepted
    assert bool(upstream.unaccepted_outcomes(tests)) == any(t['status'] != 'passed' for t in tests.values())


@pytest.mark.parametrize('device,renderer,interface,image', [
    ('CUDA', '', '', 0), ('CPU', 'LLVM', '', 0), ('CPU', '', 'MOCK', 0), ('CPU', '', '', 1),
])
def test_cpu_ops_adapter_rejects_other_execution_modes(device, renderer, interface, image):
    with pytest.raises(ValueError, match='CPU ops adapter'):
        upstream.check_cpu_ops_mode(device, renderer, interface, image)


def test_tensor_policy_checks_the_requested_interpreter():
    upstream.check_cpu_ops_mode("INTERP", "", "", 0, expected="INTERP")
    with pytest.raises(ValueError, match="INTERP"):
        upstream.check_cpu_ops_mode("CPU", "", "", 0, expected="INTERP")
    with pytest.raises(ValueError, match="CPU"):
        upstream.check_cpu_ops_mode("INTERP", "", "", 0)


def test_candidate_delta_does_not_require_same_pin_or_hide_missing_tests(report):
    report["contract"]["reference_commit"] = "old"
    after = copy.deepcopy(report)
    after["contract"]["reference_commit"] = "new"
    del after["tests"]["polygrad:test/a.py::test_ok"]
    after["tests"]["polygrad:test/a.py::test_bad"] = {"status": "passed", "phases": phases()}
    delta = upstream.compare_reports(report, after)
    assert delta["removed"] == ["polygrad:test/a.py::test_ok"]
    assert list(delta["changed"]) == ["polygrad:test/a.py::test_bad"]
    assert not delta["incomplete_evidence"]
    after["errors"] = ["collection failed"]
    assert upstream.compare_reports(report, after)["incomplete_evidence"]


def test_pytest_worker_records_real_setup_errors_skips_and_failures(tmp_path):
    reference = tmp_path / "reference"
    package = reference / "tinygrad"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("class Device: DEFAULT = 'CPU'\n")
    tests = reference / "test"
    tests.mkdir()
    (tests / "test_synthetic.py").write_text(
        "import pytest\n"
        "def test_pass(): assert 1 == 1\n"
        "def test_fail(): assert 1 == 2\n"
        "@pytest.mark.skip(reason='synthetic skip')\ndef test_skip(): pass\n"
        "@pytest.fixture\ndef bad_setup(): raise RuntimeError('synthetic setup failure')\n"
        "def test_error(bad_setup): pass\n"
        "@pytest.mark.xfail(reason='synthetic xfail')\ndef test_xfail(): assert False\n"
    )
    request = {"reference": str(reference), "engine": "tinygrad", "test": "test/test_synthetic.py",
               "result": str(tmp_path / "result.json"), "events": str(tmp_path / "events.jsonl")}
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    process = subprocess.run([sys.executable, "-I", str(upstream.ROOT / "scripts/tinygrad_upstream.py"), "--child", str(path)],
                             cwd=reference, capture_output=True, text=True,
                             env={**__import__('os').environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    assert process.returncode == 1, process.stdout + process.stderr
    result = json.loads((tmp_path / "result.json").read_text())
    assert upstream.execution_errors(result) == []
    assert sorted(t["status"] for t in result["tests"].values()) == ["failed", "failed", "passed", "skipped", "xfailed"]
