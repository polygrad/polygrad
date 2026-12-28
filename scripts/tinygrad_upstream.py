#!/usr/bin/env python3
"""Run upstream tests with isolated, identity-preserving providers.

This is a compatibility diagnostic/ratchet, not a graph-parity allowance. Each
file runs in its own process; collection failures and crashes cannot be baselined.
No upstream implementation may fill a missing Polygrad module or API.
CPU adapters use locked upstream test helpers and preserve test bodies.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
import os
import platform
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "references/tinygrad_latest"
CPU_SOURCES = {
    'test/helpers.py': 'ed8d12463fe3832309e007f53187a4ed8514f78b2a7608c48424fbef77fcc071',
    'test/runtime/test_ops.py': 'fea239faa0814d8654a4652c074d5a6e8e7c58a642287dbbdf5e4057e9860459',
    'test/null/test_ops.py': 'db4aa7127d9898d7e9b350eef6c22dfc14835f66880597234800362baf8d862a',
    'test/runtime/test_nn.py': '18ee60e2b09406caa181ada18a4f81a955f4358cc43aee99955e039029a584bf',
    'test/runtime/test_optim.py': '3c472970375c931f896c4efba63d901bd3170046ed64de70d314a7e5b3e2c089',
    'test/null/test_nn.py': '219c18d67b338b91b8fd76b2f1940e0f40b24f3b78d2f818a148d0173fc2bbed',
    'test/runtime/test_setitem.py': '979e8c33671a88970f6d3bc6e350ae772a369a1b780376c057f521c4d8075553',
    'test/null/test_setitem.py': '9f39531543f51a123883d0b383c352eaa0b7817999651dd9b5333397ef4ef3e0',
    'test/null/test_tensor.py': '3f45afbce815855159c76f3d6b3484c669232a51286a69d852ba93229baeb820',
    'test/runtime/test_dtype.py': 'e470d508d6a00194384674984fb4cbbf367458c19cf992599a06334f52724ea2',
}
DTYPE_SOURCES = {
    'test/runtime/test_dtype_spec.py': '7c45e83ce9c302e31d2ebdfe1317c7da86a6142c367de7c8d026a3c3e2be2c45',
    'tinygrad/dtype.py': '71f2e08c748ef64750ed7ecea6bb782f936caa6405fc673e769711146ed0cb49',
}
ENVIRONMENT = {
    "DEV": "CPU", "CACHELEVEL": "0", "DEBUG": "0",
    "FORWARD_ONLY": "0", "TINY_BACKEND": "0", "SKIP_SLOW_TEST": "0", "IMAGE": "0",
    "DERANDOMIZE_CI": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONHASHSEED": "0",
}


def worker_environment(adapter, *, engine=None, logical_policy=None, poly_device=None):
    env = dict(ENVIRONMENT, **({'RUN_SLOW': '1'} if adapter == 'cpu-nn' else {}))
    # The reference remains the pinned CPU oracle; these are explicit Polygrad
    # execution lanes, not ambient settings or edits to upstream test bodies.
    if engine == 'polygrad':
        if logical_policy is not None:
            env['POLY_LOGICAL'] = {'never': '0', 'always': '1', 'until_realize': '2'}[logical_policy]
        if poly_device is not None: env['POLY_DEV'] = poly_device
    return env


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def reference_lock(reference, tests, adapter, inputs):
    """Opt-in Linux CPU control reuse: lock code, dependencies and toolchain.

    Polygrad source/library changes deliberately do not invalidate the oracle.
    This does not cache Polygrad execution or replace a final fresh matrix.
    """
    if sys.platform != 'linux' or not shutil.which('ldd'):
        raise ValueError('reference reuse requires Linux and ldd dependency inspection')
    paths = {Path(__file__).resolve(), Path(sys.executable).resolve()}
    for key in ('stdlib', 'platstdlib', 'purelib', 'platlib'):
        directory = Path(sysconfig.get_path(key))
        paths.update(p.resolve() for p in directory.rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and '.git' not in p.parts)
    tools = {}
    for name in ('clang', 'clang++', 'cc', 'ld', 'ld.lld', 'ar'):
        executable = shutil.which(name)
        tools[name] = str(Path(executable).resolve()) if executable else None
        if executable: paths.add(Path(executable).resolve())
    # Native libraries outside the venv can change while wheel metadata stays
    # unchanged. Include the interpreter/compiler's resolved ELF dependencies.
    for executable in [sys.executable, *filter(None, tools.values())]:
        result = subprocess.run(['ldd', executable], capture_output=True, text=True)
        for match in re.findall(r'(/[^\s()]+)', result.stdout):
            if Path(match).is_file(): paths.add(Path(match).resolve())
    cpu = Path('/proc/cpuinfo').read_text().split('\n\n')[0]
    cpu = '\n'.join(line for line in cpu.splitlines() if line.split(':')[0].strip()
                    in {'vendor_id', 'cpu family', 'model', 'model name', 'stepping', 'microcode', 'flags'})
    return {'schema_version': 1, 'reference': str(reference), 'tests': tests, 'adapter': adapter,
            'upstream_inputs': {p: h for p, h in inputs.items() if Path(p).is_relative_to(reference)},
            'files': {str(p): digest(p) for p in sorted(paths)}, 'tools': tools,
            'environment': {k: os.environ.get(k) for k in ('PATH', 'HOME', 'LANG', 'LD_LIBRARY_PATH')},
            'worker_environment': worker_environment(adapter), 'python': sys.version,
            'platform': platform.platform(), 'cpu': cpu}


def reuse_reference_runs(path, sha256, lock, selections):
    """Accept only original complete reference runs and unchanged raw artifacts."""
    path = Path(path).resolve()
    if digest(path) != sha256: raise ValueError('reference report hash mismatch')
    report = json.loads(path.read_text())
    if report.get('reference_lock') != lock: raise ValueError('reference lock mismatch')
    if report.get('errors'): raise ValueError('reference report has execution errors')
    reused = {}
    for run in report.get('runs', []):
        if run['engine'] != 'tinygrad': continue
        if run.get('reused_from'): raise ValueError('reference reuse must name the original execution')
        if execution_errors(run): raise ValueError('reference execution is incomplete')
        if not run.get('artifacts'): raise ValueError('reference has no locked artifacts')
        for artifact, expected in run['artifacts'].items():
            if not Path(artifact).is_file() or digest(artifact) != expected:
                raise ValueError(f'reference artifact changed: {artifact}')
        if run['selection'] in reused: raise ValueError('duplicate reference selection')
        reused[run['selection']] = dict(run, reused_from={'report': str(path), 'sha256': sha256})
    if set(reused) != set(selections): raise ValueError('reference selection mismatch')
    return reused


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def extract(source, names):
    found = {}
    for node in ast.parse(source).body:
        keys = ([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                [n.id for n in node.targets if isinstance(n, ast.Name)] if isinstance(node, ast.Assign) else
                [node.target.id] if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) else [])
        for name in keys:
            if name in names: found[name] = ast.get_source_segment(source, node)
    if set(found) != set(names): raise ValueError('missing upstream helper definitions')
    return '\n\n'.join(found.values())

def adapt_cpu_test(source, path, helpers, reference=REFERENCE):
    """Import only the helpers these suites use. test.helpers also imports private drivers."""
    if (hashlib.sha256(source.encode()).hexdigest() != CPU_SOURCES[path] or
            hashlib.sha256(helpers.encode()).hexdigest() != CPU_SOURCES['test/helpers.py']):
        raise ValueError('CPU adapter source lock mismatch; review the upstream change')
    if path == 'test/runtime/test_dtype.py':
        return adapt_cpu_dtype(source, helpers, reference)
    if path.endswith('/test_ops.py'):
        prelude = ('import sys\nfrom tinygrad import Device\nfrom tinygrad.helpers import DEV\n'
                   'from tinygrad.tensor import _to_np_dtype\n')
        prelude += extract(helpers, {'prepare_test_op', 'TensorTestCase'})
    elif path.endswith('/test_setitem.py'):
        prelude = extract(helpers, {'KernelCountException', 'assert_kernel_count'})
    elif path == 'test/null/test_tensor.py':
        # Defer the two private codegen imports to their sole caller. Missing
        # compiler APIs still fail the affected tests, without blocking collection.
        for name in ('tinygrad.codegen import full_rewrite_to_sink', 'tinygrad.codegen.late.linearizer import linearize'):
            source = source.replace(f'from {name}\n', f'def {name.split()[-1]}(*args):\n'
                                    f'  from {name}\n  return {name.split()[-1]}(*args)\n')
        prelude = ''
    else:
        prelude = extract(helpers, {'needs_devices'})
    source = re.sub(r'^from test\.helpers import .+$', lambda _: prelude, source, flags=re.M)
    # Both providers run the CPU adapter without PTX or NIR.
    source = re.sub(r'^from tinygrad\.renderer\.(ptx|nir) import .+$', '', source, flags=re.M)
    for cls in ('NIRRenderer', '(PTXRenderer, NIRRenderer)'):
        source = source.replace(f'isinstance(Device[Device.DEFAULT].renderer, {cls})', 'False')
    return source


def check_cpu_ops_mode(device, renderer, interface, image, *, expected='CPU'):
    if (device, renderer, interface, image) != (expected, '', '', 0):
        raise ValueError(f'CPU ops adapter requires DEV={expected}, no renderer/interface override, IMAGE=0')


def adapt_cpu_dtype(source, helpers, reference):
    """Extract locked scalar oracles, not runtime code; keep every test body.

    PTX/NIR isinstance predicates are false in this explicit Clang CPU lane.
    Polygrad queries native C capabilities, not can_run (which includes emulation).
    EMULATED_DTYPES remains the real provider's compiler setting.
    """
    sources = {path: (reference / path).read_text(encoding='utf-8') for path in DTYPE_SOURCES}
    if any(hashlib.sha256(text.encode()).hexdigest() != DTYPE_SOURCES[path] for path, text in sources.items()):
        raise ValueError('CPU dtype adapter source lock mismatch; review the upstream change')

    prelude = '\nimport ctypes, struct\nfrom typing import Callable\n'
    prelude += extract(sources['tinygrad/dtype.py'], {'float_to_fp16', 'float_to_bf16', '_fp8_cfg',
                                          'float_to_fp8', 'fp8_to_float', 'truncate'}) + '\n'
    prelude += extract(helpers, {'min_normal', 'rand_for_dtype'}) + '\n'
    prelude += extract(sources['test/runtime/test_dtype_spec.py'], {'core_dtypes', 'dtype_ints', 'dtype_floats',
                          'FP8E4M3_MAX', 'FP8E5M2_MAX', 'FP8E4M3FNUZ_MAX', 'FP8E5M2FNUZ_MAX', '_assert_eq'}) + '\n'
    source = source.replace('from tinygrad.dtype import DType, DTYPES_DICT, least_upper_dtype, fp8_to_float, float_to_fp8, _to_np_dtype, _to_torch_dtype, truncate',
                            'from tinygrad.dtype import DType, DTYPES_DICT, least_upper_dtype, strong_dtype, _to_np_dtype, _to_torch_dtype')
    source = '\n'.join('' if line.startswith(('from tinygrad.renderer.', 'from test.helpers import',
                                              'from test.runtime.test_dtype_spec import')) else line for line in source.split('\n'))
    caps = 'supported_dtypes = Device[Device.DEFAULT].renderer.supported_dtypes()'
    source = source.replace(caps, caps + prelude)
    for predicate in ('isinstance(Device[Device.DEFAULT].renderer, (PTXRenderer, NIRRenderer))',
                      'isinstance(Device[Device.DEFAULT].renderer, PTXRenderer)'):
        source = source.replace(predicate, 'False')
    return source


class ProviderAliases(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Alias real modules, including lazy imports, without duplicate FFI owners."""

    def __init__(self, provider="polygrad"):
        self.provider, self.specs = provider, {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "tinygrad" and not fullname.startswith("tinygrad."):
            return None
        name = self.provider + fullname[len("tinygrad"):]
        # Raising here is intentional: returning None lets PathFinder execute
        # another copy of a provider file under tinygrad.*, or load upstream.
        module = importlib.import_module(name)
        self.specs[fullname] = module.__spec__
        return importlib.util.spec_from_loader(fullname, self, is_package=hasattr(module, "__path__"))

    def create_module(self, spec):
        return sys.modules[self.provider + spec.name[len("tinygrad"):]]

    def exec_module(self, module):
        # importlib installs the alias spec even when create_module returns an
        # existing module. Keep the provider's reload/relative-import identity.
        alias = module.__spec__.name
        module.__spec__ = self.specs[alias]


def provider_evidence(engine, reference, root=ROOT):
    modules, errors = {}, []
    prefix = root / "py/polygrad" if engine == "polygrad" else reference / "tinygrad"
    for name, module in sorted(sys.modules.items()):
        if name != "tinygrad" and not name.startswith("tinygrad."):
            continue
        origin = getattr(module, "__file__", None)
        actual = "polygrad" + name[len("tinygrad"):]
        if not origin or not Path(origin).resolve().is_relative_to(prefix.resolve()):
            errors.append(f"foreign provider for {name}: {origin}")
        if engine == "polygrad" and module is not sys.modules.get(actual):
            errors.append(f"duplicate provider object for {name}")
        modules[name] = {"path": origin, "sha256": digest(origin) if origin else None}
    if "tinygrad" not in modules:
        errors.append("provider was not imported")
    if engine == "tinygrad" and "polygrad" in sys.modules:
        errors.append("Polygrad imported in reference process")
    return modules, errors


def outcome(phases):
    if not phases or "teardown" not in phases:
        return "incomplete"
    if any(p["outcome"] == "failed" for p in phases.values()):
        return "failed"
    if any(p.get("xfail") for p in phases.values()):
        return "xpassed" if phases.get("call", {}).get("outcome") == "passed" else "xfailed"
    if any(p["outcome"] == "skipped" for p in phases.values()):
        return "skipped"
    return "passed" if phases.get("call", {}).get("outcome") == "passed" else "incomplete"


class Results:
    def __init__(self, events, reference, adapted=None, seed=None):
        self.events, self.reference = events, reference
        self.adapted = adapted
        self.seed = seed
        self.tests, self.collection, self.collected = {}, [], []

    def emit(self, event, **data):
        self.events.write(json.dumps({"event": event, **data}) + "\n")
        self.events.flush()

    def pytest_collectreport(self, report):
        if report.outcome != "passed":
            row = {"nodeid": report.nodeid, "outcome": report.outcome, "detail": str(report.longrepr)}
            self.collection.append(row)
            self.emit("collection", **row)

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]
        self.emit("collected", nodeids=self.collected)

    def pytest_runtest_setup(self, item):
        if self.seed is None:
            return
        # The NN suite uses Tensor.randn and Torch initialization, not just
        # NumPy. Reset per test so skipped/failed predecessors cannot change
        # the input stream, and both providers see the same reviewed seed.
        import random
        import numpy as np
        import torch
        from tinygrad import Tensor
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        Tensor.manual_seed(self.seed)
        self.emit('seed', nodeid=item.nodeid, value=self.seed)

    def pytest_runtest_logstart(self, nodeid, location):
        self.emit("start", nodeid=nodeid)

    def pytest_runtest_logreport(self, report):
        row = {"outcome": report.outcome}
        if hasattr(report, "wasxfail"):
            row["xfail"] = str(report.wasxfail)
        if report.outcome != "passed":
            crash = getattr(report.longrepr, "reprcrash", None)
            text = f"{crash.path}:{crash.lineno}: {crash.message}" if crash else str(report.longrepr)
            if self.adapted:
                text = text.replace(str(self.adapted), '<adapted>')
            # Worktrees may share the reference interpreter through a symlink.
            # Normalize its actual location too, without changing error content.
            for path, label in ((self.reference, "<reference>"),
                                *((p.resolve(), f'<polygrad>/references/{p.name}')
                                  for p in (ROOT / 'references' / '.uv-python', ROOT / 'references' / '.venv-tinygrad-py311')),
                                ((ROOT / 'references').resolve(), '<polygrad>/references'),
                                (ROOT, "<polygrad>")):
                text = text.replace(str(path), label)
            row["detail"] = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", text)
        self.tests.setdefault(report.nodeid, {})[report.when] = row
        self.emit("phase", nodeid=report.nodeid, when=report.when, **row)


def configure_imports(engine, reference, root=ROOT):
    # -P/-s and the sanitized environment exclude cwd/PYTHONPATH/user site.
    sys.path.insert(0, str(reference))
    if engine == "polygrad":
        if any(n == "tinygrad" or n.startswith("tinygrad.") for n in sys.modules):
            raise RuntimeError("upstream provider already loaded before alias installation")
        sys.meta_path.insert(0, ProviderAliases())
        # Load only the provider package. Adding its parent to sys.path lets
        # py/extra shadow upstream's namespace-package test helpers, even in
        # the reference control. Submodules resolve through this package path.
        spec = importlib.util.spec_from_file_location("polygrad", root / "py/polygrad/__init__.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["polygrad"] = module
        spec.loader.exec_module(module)


def child(request):
    reference = Path(request["reference"]).resolve()
    result = {"collection": [], "tests": {}, "errors": [], "collected": []}
    try:
        import pytest
        import random
        import numpy as np
        random.seed(0)
        np.random.seed(0)
        configure_imports(request["engine"], reference)
        import tinygrad
        result["device"] = tinygrad.Device.DEFAULT
        result["versions"] = {name: importlib.metadata.version(name) for name in ("pytest", "numpy")}
        for name in ("torch", "hypothesis"):
            try:
                result["versions"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                result["versions"][name] = None
        if request["engine"] == "polygrad":
            from polygrad import _ffi
            loaded = Path(_ffi._lib._name).resolve()
            if loaded != Path(request["library"]).resolve():
                raise RuntimeError(f"wrong Polygrad library: {loaded}")
            result["library"] = {"path": str(loaded), "sha256": digest(loaded)}
        test, pytest_root, adapted = request['test'], reference, None
        original, *node = test.split('::')
        if request.get('adapter'):
            from tinygrad.helpers import DEV, IMAGE
            # Only Tensor policy runs select INTERP. The reference stays on CPU.
            policy = request['adapter'] == 'cpu-tensor' and request['engine'] == 'polygrad'
            expected = os.environ.get('POLY_DEV', 'CPU').upper() if policy else 'CPU'
            check_cpu_ops_mode(result['device'], DEV.renderer, DEV.interface, IMAGE.value, expected=expected)
        if request.get('adapter') and original in CPU_SOURCES:
            if request['engine'] == 'tinygrad':
                from tinygrad.renderer.cstyle import ClangRenderer
                if type(tinygrad.Device["CPU"].renderer) is not ClangRenderer:
                    raise ValueError('CPU adapter requires the default Clang renderer')
            adapted = Path(request['result']).parent / ('adapted-' + request['engine'])
            dest = adapted / original
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = (reference / original).read_text(encoding='utf-8')
            helpers = (reference / 'test/helpers.py').read_text(encoding='utf-8')
            modified = adapt_cpu_test(source, original, helpers, reference)
            dest.write_text(modified, encoding='utf-8')
            result['adaptation'] = {'id':request['adapter'], 'original_sha256':digest(reference / original),
                                    'path':str(dest), 'sha256':digest(dest),
                                    'renderer_type':type(tinygrad.Device[result['device']].renderer).__name__}
            test, pytest_root = str(dest) + ''.join('::' + n for n in node), adapted
        with Path(request["events"]).open("w") as events:
            plugin = Results(events, reference, adapted, seed=0 if request.get('adapter') == 'cpu-nn' else None)
            code = pytest.main([
                "-c", os.devnull, "--rootdir", str(pytest_root), "--noconftest",
                "--import-mode=importlib", "-q", "-ra", "--tb=short", "-p", "no:cacheprovider",
                test,
            ], plugins=[plugin])
        if adapted and digest(dest) != result['adaptation']['sha256']:
            result['errors'].append('adapted test source changed during execution')
        result.update(exit_code=int(code), collection=plugin.collection, collected=plugin.collected)
        result["tests"] = {node: {"status": outcome(phases), "phases": phases}
                           for node, phases in plugin.tests.items()}
    except Exception:
        result["errors"].append(traceback.format_exc())
        result["exit_code"] = 3
    result["modules"], errors = provider_evidence(request["engine"], reference)
    result["errors"].extend(errors)
    write_json(request["result"], result)
    return result["exit_code"]


def execution_errors(run):
    errors = list(run.get("errors", []))
    if run.get("collection"):
        errors.append("collection failed or skipped")
    if run.get("exit_code") not in (0, 1):
        errors.append(f"incomplete process: exit {run.get('exit_code')}")
    nodes = run.get("collected", [])
    if not nodes or len(nodes) != len(set(nodes)):
        errors.append("empty or duplicate collection")
    tests = run.get("tests", {})
    if set(nodes) != set(tests):
        errors.append("collected/executed tests differ")
    if any(t["status"] == "incomplete" for t in tests.values()):
        errors.append("incomplete test phases")
    if run.get("exit_code") == 1 and not any(t["status"] == "failed" for t in tests.values()):
        errors.append("pytest failure without failed tests")
    if run.get("exit_code") == 0 and any(t["status"] == "failed" for t in tests.values()):
        errors.append("pytest success with failed tests")
    return errors


def signature(test):
    return {"status": test["status"], "nonpassing_phases": {
        k: {**v, **({'detail':re.sub(r'(?m)^([^\n]+\.py):\d+:', r'\1:LINE:', v['detail'])}
                    if 'detail' in v else {})}
        for k, v in test["phases"].items() if v["outcome"] != "passed" or v.get("xfail")
    }}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inventory(tests):
    # Per-file membership also locks policy runs that select only part of a suite.
    files = {}
    for key in tests:
        files.setdefault(key.partition(':')[2].split('::')[0], []).append(key)
    return {path: {"count": len(keys), "sha256": fingerprint(sorted(keys))} for path, keys in files.items()}


def baseline_candidate(report):
    if report["errors"]:
        raise ValueError("cannot baseline collection, provider, freshness, or execution errors")
    return {"schema_version": 2, "contract": report["contract"], "inventory": inventory(report["tests"]), "tests": {
        key: {"status": test["status"], "sha256": fingerprint(signature(test)), "reason": "UNREVIEWED"}
        for key, test in report["tests"].items() if test["status"] != "passed"
    }}


def ratchet_errors(report, baseline):
    errors = list(report["errors"])
    if baseline.get("schema_version") != 2 or baseline.get("contract") != report["contract"]:
        errors.append("baseline contract changed: review pin, suite, provider, environment and dependencies")
    old, new = baseline.get("tests", {}), report["tests"]
    expected, actual = baseline.get("inventory", {}), inventory(new)
    for path in sorted(expected.keys() | actual.keys()):
        if expected.get(path) != actual.get(path):
            errors.append(f"changed test membership: {path}")
    for key in sorted(old.keys() | new.keys()):
        if key not in old:
            if new[key]["status"] != "passed" or signature(new[key])["nonpassing_phases"]:
                errors.append(f"unexpected nonpass: {key}")
        elif old[key].get("reason", "").strip() in ("", "UNREVIEWED"):
            errors.append(f"unreviewed nonpass: {key}")
        elif (key not in new or old[key]["status"] != new[key]["status"] or
              old[key]["sha256"] != fingerprint(signature(new[key]))):
            # Improvements require promotion too, so old failures cannot silently return.
            errors.append(f"changed outcome (review and promote improvements): {key}")
    return errors


def policy_matrix_errors(reports, baseline):
    """Selected outcome/policy gate; the full baseline contract gate stays separate."""
    if len(reports) != 6:
        return ['policy matrix requires CPU/INTERP x three logical policies']
    first = reports[0]
    selected = first['contract']['test_sha256']
    expected = {key: value for key, value in baseline['tests'].items()
                if key.partition(':')[2].split('::')[0] in selected}
    errors = []
    for i, report in enumerate(reports):
        contract = report['contract']
        device = ('cpu', 'interp')[i // 3]
        environment = worker_environment(None, engine='polygrad', poly_device=device,
                                         logical_policy=('always', 'until_realize', 'never')[i % 3])
        if contract.get('polygrad_environment') != environment:
            errors.append(f'lane {i}: wrong backend/logical policy')
        for field in ('reference_commit', 'upstream_sha256'):
            if contract.get(field) != baseline['contract'].get(field):
                errors.append(f'lane {i}: changed {field}')
        if (contract['test_sha256'] != selected or
                any(baseline['contract']['test_sha256'].get(p) != h for p, h in selected.items())):
            errors.append(f'lane {i}: changed selected tests')
        if report['source_inputs'] != first['source_inputs']:
            errors.append(f'lane {i}: source/artifact inputs changed')
        # A CPU-only skip can become mandatory on another device. Removing
        # it from the nonpass list requires a clean pass in every policy.
        nonpasses = {k: v for k, v in expected.items() if v.get('pass_on') != device}
        errors.extend(f'lane {i}: {e}' for e in ratchet_errors(report, {
            **baseline, 'contract': contract, 'tests': nonpasses,
            'inventory': {k: v for k, v in baseline['inventory'].items() if k in selected}}))
    return errors


def run_policy_matrix(args, tests, baseline, output):
    reports, paths = [], []
    for device in ('cpu', 'interp'):
        for policy in ('always', 'until_realize', 'never'):
            lane = output / f'{device}-{policy}'
            argv = ['--reference', str(args.reference), '--library', str(args.library),
                    '--output', str(lane), '--timeout', str(args.timeout),
                    '--poly-device', device, '--logical-policy', policy]
            if args.adapter: argv.extend(['--adapter', args.adapter])
            for test in tests: argv.extend(['--test', test])
            if paths:
                argv.extend(['--reuse-reference', str(paths[0]), '--reference-sha256', digest(paths[0])])
            else:
                argv.append('--record-reference-lock')
            # Ordinary diagnostic runs can return nonzero for reviewed gaps;
            # acceptance below requires complete evidence and baseline matches.
            main(argv)
            paths.append(lane / 'report.json')
            reports.append(json.loads(paths[-1].read_text()))
    errors = policy_matrix_errors(reports, baseline)
    result = {'errors': errors, 'lanes': [
        {'report': str(path), 'sha256': digest(path), 'summary': report['summary_by_engine']}
        for path, report in zip(paths, reports)]}
    write_json(output / 'matrix.json', result)
    print(json.dumps(result, indent=2))
    return int(bool(errors))


def compare_reports(before, after):
    """Candidate-ref triage only; never change the accepted pin or baseline."""
    old, new = before["tests"], after["tests"]
    return {
        "before_commit": before["contract"]["reference_commit"],
        "after_commit": after["contract"]["reference_commit"],
        "incomplete_evidence": bool(before["errors"] or after["errors"]),
        "added": sorted(set(new) - set(old)), "removed": sorted(set(old) - set(new)),
        "changed": {k: {"before": signature(old[k]), "after": signature(new[k])}
                    for k in sorted(set(old) & set(new)) if signature(old[k]) != signature(new[k])},
    }


def unaccepted_outcomes(tests, *, allow_reference_skips=False):
    rejected = []
    for key, test in tests.items():
        if test['status'] == 'passed': continue
        engine, _, node = key.partition(':')
        other = tests.get(('tinygrad' if engine == 'polygrad' else 'polygrad') + ':' + node)
        # This permits an unchanged upstream skip, never two matching failures
        # or a provider-specific skip that hides a missing implementation.
        if (allow_reference_skips and engine in ('tinygrad', 'polygrad') and test['status'] == 'skipped'
                and other is not None and signature(test) == signature(other)):
            continue
        rejected.append(key)
    return rejected


def source_inputs(reference, tests, library):
    paths = {Path(__file__).resolve(), ROOT / "Makefile", library}
    for directory, suffixes in ((ROOT / "src", (".c", ".h")), (ROOT / "py/polygrad", (".py",)),
                                (reference / "tinygrad", (".py",)), (reference / "test", (".py",)),
                                (reference / "extra", (".py",))):
        paths.update(p for p in directory.rglob("*") if p.suffix in suffixes and p.is_file())
    paths.update(reference / test.split("::")[0] for test in tests)
    return {str(p.resolve()): digest(p) for p in sorted(paths)}


def run_one(output, engine, test, reference, library, timeout, adapter=None, logical_policy=None, poly_device=None):
    key = hashlib.sha256(test.encode()).hexdigest()[:12]
    stem = output / f"{engine}-{key}"
    request = {"engine": engine, "test": test, "reference": str(reference), "library": str(library),
               "result": str(stem.with_suffix(".json")), "events": str(stem.with_suffix(".jsonl")), 'adapter':adapter}
    write_json(stem.with_suffix(".request.json"), request)
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH") if k in os.environ}
    env.update(worker_environment(adapter, engine=engine, logical_policy=logical_policy, poly_device=poly_device),
               POLY_LIB=str(library), POLY_TMPDIR=str(output / "cc_tmp"),
               TMPDIR=str(output / "cc_tmp"), XDG_CACHE_HOME=str(output / "cache"))
    command = [sys.executable, "-P", "-s", str(Path(__file__).resolve()), "--child", str(stem.with_suffix(".request.json"))]
    started = time.monotonic()
    with stem.with_suffix(".log").open("w") as log:
        process = subprocess.Popen(command, cwd=reference, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Include compiler children; do not leave a timed-out JIT competing
            # with the next file for temporary shared-library paths.
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = 124
    path = Path(request["result"])
    result = json.loads(path.read_text()) if path.exists() else {"errors": ["worker produced no final report"]}
    if result.get("exit_code", code) != code:
        result.setdefault("errors", []).append("worker and process exit codes differ")
    result.update(engine=engine, selection=test, exit_code=code, command=command,
                  duration_seconds=time.monotonic() - started, log=str(stem.with_suffix(".log")),
                  events=request["events"])
    artifacts = [path, Path(request['events']), stem.with_suffix('.log'), stem.with_suffix('.request.json')]
    if result.get('adaptation'): artifacts.append(Path(result['adaptation']['path']))
    result['artifacts'] = {str(p): digest(p) for p in artifacts if p.is_file()}
    print(f"{engine} {test}: {dict(Counter(t['status'] for t in result.get('tests', {}).values()))} "
          f"exit={code} collection={len(result.get('collection', []))}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="append", help="reference-relative file or exact pytest nodeid; repeatable")
    parser.add_argument("--engine", choices=("polygrad", "tinygrad", "both"), default="both")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--library", type=Path, default=ROOT / "build/libpolygrad.so")
    parser.add_argument("--output", type=Path, default=ROOT / "temp/tinygrad_upstream")
    parser.add_argument("--timeout", type=float, default=1800, help="per-file process-tree limit in seconds")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--compare-with", type=Path, help="attach outcome delta against a previous run; not acceptance")
    parser.add_argument("--write-baseline", type=Path, help="write new candidate only; nonpasses require reviewed reasons")
    parser.add_argument('--adapter', choices=['cpu-ops', 'cpu-nn', 'cpu-dtype', 'cpu-tensor'], help='source-locked test helper adaptation; default tests are unchanged')
    parser.add_argument('--logical-policy', choices=['always', 'until_realize', 'never'], help='explicit Polygrad logical-retention lane')
    parser.add_argument('--poly-device', choices=['cpu', 'interp'], help='Polygrad backend; Tinygrad control stays on CPU')
    parser.add_argument('--policy-matrix', action='store_true', help='six policy/backend lanes against reviewed outcomes, one locked reference')
    parser.add_argument('--allow-reference-skips', action='store_true', help='accept only identical skips in both engines; failures remain errors')
    parser.add_argument('--record-reference-lock', action='store_true', help='content-lock this CPU reference execution for later reuse')
    parser.add_argument('--reuse-reference', type=Path, help='reuse only the original locked Tinygrad report; Polygrad always executes')
    parser.add_argument('--reference-sha256', help='required digest of --reuse-reference')
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        return child(json.loads(args.child.read_text()))
    if args.policy_matrix and (not args.baseline or args.engine != 'both' or args.adapter not in (None, 'cpu-tensor') or
                              args.logical_policy or args.poly_device or args.reuse_reference or
                              args.write_baseline or args.compare_with):
        parser.error('--policy-matrix requires --baseline and the tensor lane with --engine both, without single-lane options')
    if bool(args.reuse_reference) != bool(args.reference_sha256):
        parser.error('--reuse-reference and --reference-sha256 must be provided together')
    if args.reuse_reference and args.engine != 'both':
        parser.error('reference reuse requires --engine both; Polygrad must execute')
    reference, library, output = args.reference.resolve(), args.library.resolve(), args.output.resolve()
    lane = args.adapter or 'raw'
    baseline = json.loads(args.baseline.read_text())[lane] if args.baseline else None
    tests = args.test or (list(baseline["contract"]["test_sha256"]) if baseline else ["test/runtime/test_ops.py"])
    if len(tests) != len(set(tests)) or args.timeout <= 0:
        parser.error("duplicate selections or invalid timeout")
    for test in tests:
        if args.policy_matrix and '::' in test:
            parser.error('--policy-matrix requires whole upstream files')
        path = (reference / test.split("::")[0]).resolve()
        if not path.is_relative_to(reference / "test") or not path.is_file():
            parser.error(f"not an upstream test: {test}")
        if args.adapter and args.adapter != 'cpu-tensor' and test.split('::')[0] not in {
            'cpu-ops': ('test/runtime/test_ops.py', 'test/null/test_ops.py'),
            'cpu-nn': ('test/runtime/test_nn.py', 'test/runtime/test_optim.py', 'test/null/test_nn.py'),
            'cpu-dtype': ('test/runtime/test_dtype.py',),
        }[args.adapter]:
            parser.error(f'{args.adapter} does not cover {test}')
    if args.write_baseline and args.write_baseline.exists():
        parser.error("refusing to overwrite a baseline; write a separate review candidate")
    output.mkdir(parents=True, exist_ok=True)
    # A run directory is an evidence unit, never a blend of old/new workers.
    if any(output.iterdir()):
        parser.error("output directory must be empty; use a fresh evidence directory")
    if args.policy_matrix:
        return run_policy_matrix(args, tests, baseline, output)
    (output / "cc_tmp").mkdir()
    (output / "cache").mkdir()
    inputs = source_inputs(reference, tests, library)
    commit = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(reference), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty:
        parser.error("reference has tracked edits; choose a clean pinned/candidate checkout")
    try:
        lock = reference_lock(reference, tests, args.adapter, inputs) if args.record_reference_lock or args.reuse_reference else None
        reused = reuse_reference_runs(args.reuse_reference, args.reference_sha256, lock, tests) if args.reuse_reference else {}
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    runs = []
    for test in tests:
        for engine in (("tinygrad", "polygrad") if args.engine == "both" else (args.engine,)):
            if engine == 'tinygrad' and test in reused:
                print(f'tinygrad {test}: reused original control {args.reuse_reference}', flush=True)
                runs.append(reused[test])
            else:
                runs.append(run_one(output, engine, test, reference, library, args.timeout, args.adapter,
                                    args.logical_policy, args.poly_device))
    errors = [f"{r['engine']} {r['selection']}: {err}" for r in runs for err in execution_errors(r)]
    if inputs != source_inputs(reference, tests, library):
        errors.append("source/artifact inputs changed during execution")
    if lock is not None and lock != reference_lock(reference, tests, args.adapter, inputs):
        errors.append('reference environment changed during execution')
    versions = runs[0].get("versions") if runs else None
    if any(r.get("versions") != versions for r in runs):
        errors.append("dependency versions differ between workers")
    contract = {"reference_commit": commit, "test_sha256": {t: digest(reference / t.split('::')[0]) for t in tests},
                "upstream_sha256": hashlib.sha256(json.dumps({p.replace(str(reference), '<reference>'): h for p, h in inputs.items()
                    if Path(p).is_relative_to(reference)}, sort_keys=True).encode()).hexdigest(),
                "engines": args.engine, "environment": worker_environment(args.adapter), "python": sys.version,
                "runner_sha256": digest(__file__), "versions": versions,
                "devices": [r.get("device") for r in runs], 'adapter':args.adapter,
                'failure_signature':'source-path-and-message-v2'}
    if args.adapter == 'cpu-nn':
        contract['random_seed'] = {'scope': 'test', 'value': 0, 'providers': ['random', 'numpy', 'torch', 'tensor']}
    if args.logical_policy is not None or args.poly_device is not None:
        contract['polygrad_environment'] = worker_environment(args.adapter, engine='polygrad',
            logical_policy=args.logical_policy, poly_device=args.poly_device)
    if args.allow_reference_skips: contract['allow_reference_skips'] = True
    cases = {}
    for run in runs:
        for node, test in run.get("tests", {}).items():
            key = run["engine"] + ":" + node
            if key in cases:
                errors.append(f"overlapping selection: {key}")
            cases[key] = test
    if args.engine == "both":
        for tg, pg in zip(runs[::2], runs[1::2]):
            if tg.get("collected") != pg.get("collected"):
                errors.append(f"provider collection mismatch: {tg['selection']}")
    report = {"schema_version": 1, "contract": contract, "source_inputs": inputs, "runs": runs,
              "tests": cases, "errors": errors, "summary": dict(Counter(t['status'] for t in cases.values()))}
    if lock is not None: report['reference_lock'] = lock
    report["summary_by_engine"] = {engine: dict(Counter(t["status"] for key, t in cases.items() if key.startswith(engine + ":")))
                                   for engine in sorted({r["engine"] for r in runs})}
    if args.compare_with:
        report["delta"] = compare_reports(json.loads(args.compare_with.read_text()), report)
    if args.baseline:
        report["ratchet_errors"] = ratchet_errors(report, baseline)
    write_json(output / "report.json", report)
    if args.write_baseline:
        try:
            candidate = baseline_candidate(report)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        write_json(args.write_baseline, {lane: candidate})
    print(json.dumps({"summary": report["summary_by_engine"], "errors": errors, "ratchet_errors": report.get("ratchet_errors", []),
                      "report": str(output / "report.json")}, indent=2))
    if args.baseline:
        return int(bool(report["ratchet_errors"]))
    return int(bool(errors) or bool(unaccepted_outcomes(cases, allow_reference_skips=args.allow_reference_skips)))


if __name__ == "__main__":
    raise SystemExit(main())
