"""Execute README examples verbatim, with explicit setup/exclusions beside fences."""
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import subprocess
import sys

import pytest

from polygrad import _ffi


ROOT = Path(__file__).resolve().parents[2]
READMES = ('README.md', 'py/README.md', 'js/README.md')


def blocks():
    for path in READMES:
        text = (ROOT / path).read_text(encoding='utf-8')
        for i, match in enumerate(re.finditer(r'```(\w+)\n(.*?)```', text, re.S)):
            annotation = re.search(r'<!-- readme-test: ([\w-]+) -->\s*$', text[:match.start()])
            yield path, i, match[1], match[2], annotation[1] if annotation else 'run'


BLOCKS = list(blocks())
PREDICTIONS = [11, 14, 17, 20, 23]
# Check the printed values in both languages, including the saved copy before JIT replay.
EXPECTED = {
    'fit-line': PREDICTIONS, 'load-line': PREDICTIONS, 'export': PREDICTIONS,
    'weights': [3, 2, *PREDICTIONS], 'vary-batch': PREDICTIONS[:3],
    'resume-line': [3, 2.2], 'capture-line': [5, 8, 11, 14], 'reuse-buffer': [14, 77],
    'tabm': [1, 3, 2, 6, 2, 4],
    'gradients': [22, -12, -4], 'least-squares': [3, 2, -4, -1, 2, 5, 8],
    'indexing': [27, 39, 0, 2, 5, 7, 8, 9], 'replay': [2, 3, 4, 5, 6, 7, 8, 9, 10],
}


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64'])
def test_readme_normalize_constant_input(tmp_path, dtype):
    code = next(code for path, _, lang, code, _ in BLOCKS
                if path == 'py/README.md' and lang == 'python' and 'normalize(x: Tensor)' in code)
    run_example('python', code + f'\nassert normalize(Tensor([2., 2., 2.], dtype="{dtype}")).numpy().tolist() == [0., 0., 0.]\n', tmp_path)


def run_example(lang, code, work, *, tinygrad=False):
    env = dict(os.environ, POLY_LIB=str(Path(_ffi._lib._name).resolve()), PYTHONPATH=str(ROOT / 'py'),
               POLY_DEV='CPU', DEV='CPU', POLY_DEBUG='0')
    if tinygrad:
        assert lang == 'python' and code.startswith('import polygrad\n')
        ref = json.loads((ROOT / 'test/fixtures/parity_divergences.json').read_text())['reference']
        pin = (ROOT / ref['root']).resolve()
        runpy.run_path(str(ROOT / 'test/ir_backport.py'))['require_pin'](pin, ref['commit'])
        env.update(PYTHONPATH=str(pin), DEBUG='0')
        # A local alias must work without the submodule adapters used by upstream model tests.
        code = code.replace('import polygrad\n', 'import tinygrad as polygrad\n', 1)
        code += f'\nfrom pathlib import Path\nassert Path(polygrad.__file__).resolve().parent == Path({str(pin / "tinygrad")!r})\n'
        default = ROOT / 'references/.venv-tinygrad-py311/bin/python'
        python = shlex.split(os.environ.get('PARITY_PY', str(default) if default.exists() else sys.executable))
        # Examples run outside the checkout. Preserve the virtualenv's interpreter symlink.
        if os.path.dirname(python[0]):
            python[0] = str(ROOT / python[0])
        command = [*python, '-c', code]
    elif lang == 'python':
        command = [sys.executable, '-c', code]
    else:
        node = shutil.which('node')
        assert node, 'Node is required for README example checks'
        # Resolve the checkout from the isolated example directory, including /async.
        code = code.replace("require('polygrad')", f'require({json.dumps(str(ROOT / "js"))})')
        code = code.replace("require('polygrad/async')", f'require({json.dumps(str(ROOT / "js/src/index.async.js"))})')
        command = [node, '-e', code]
    result = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope='module')
def model_bundle(tmp_path_factory):
    work = tmp_path_factory.mktemp('readme-model')
    code, = (code for path, _, _, code, mode in BLOCKS if path == 'py/README.md' and mode == 'fit-line')
    run_example('python', code, work)
    return (work / 'linear.pgb').read_bytes()


@pytest.mark.parametrize('path,index,lang,code,mode', BLOCKS,
                         ids=[f'{p}:{i}:{lang}' for p, i, lang, _, _ in BLOCKS])
def test_readme_block(path, index, lang, code, mode, tmp_path, request):
    assert mode in EXPECTED or mode in {
        'run', 'device-map', 'browser', 'browser-model', 'browser-jit', 'network', 'config', 'package', 'extension', 'tinygrad',
        'training-loop', 'inspect-graph',
    }, mode
    if mode in {'browser-model', 'browser-jit'}:
        pytest.skip('Executed on browser CPU/interpreter/WebGPU by make test-readme-browser')
    if mode == 'browser':
        pytest.skip('Browser-only example: requires bundling/HTML and a browser; not certified by Node')
    if mode == 'network' and os.environ.get('README_NETWORK') != '1':
        pytest.skip('HF download example: opt in with README_NETWORK=1')
    if lang == 'text':
        return  # Diagrams, not executable examples.
    if lang == 'bash':
        result = subprocess.run(['bash', '-n'], input=code, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        return  # Validate syntax without installing packages or starting release gates.
    if lang == 'json':
        json.loads(code)
        return
    assert lang in {'python', 'js', 'javascript'}, f'Unclassified example: {path}:{index} ({lang})'

    if mode == 'extension':
        artifact = 'author.so' if lang == 'python' else 'native.node'
        source = ROOT / 'build/extension' / artifact
        assert source.is_file(), f'run make build/extension/{artifact}'
        target = tmp_path / 'build/extension'
        target.mkdir(parents=True)
        shutil.copy2(source, target / artifact)

    if mode in {'load-line', 'weights', 'export', 'resume-line'}:
        (tmp_path / 'linear.pgb').write_bytes(request.getfixturevalue('model_bundle'))
    if mode == 'config':
        config, = (c for _, _, language, c, m in BLOCKS if language == 'json' and m == 'config')
        (tmp_path / 'network.json').write_text(config, encoding='utf-8')

    if lang == 'python' and 'normalize(x: Tensor)' in code:
        code += '\nassert abs(float(normalize(Tensor([1., 2., 3.])).mean().item())) < 1e-5\n'
    if 'custom_add_4' in code:
        code += ('\nassert y.numpy().tolist() == [11., 22., 33., 44.]\n' if lang == 'python' else
                 "\nif (JSON.stringify(Array.from(y.toArray())) !== '[11,22,33,44]') throw Error('kernel values');\n")
    output = run_example(lang, code, tmp_path)
    if mode == 'tinygrad':
        assert run_example(lang, code, tmp_path, tinygrad=True) == output
    if mode == 'fit-line':
        assert (tmp_path / 'linear.pgb').stat().st_size > 0
    if mode == 'replay':
        assert output.strip().splitlines()[-1].lower() == 'true', output
    if mode == 'training-loop':
        first, last = map(float, output.split())
        assert 0 <= last < first, output
    if mode == 'inspect-graph':
        ops = output.split()
        assert ops.index('MUL') < ops.index('ADD'), output
    if mode in EXPECTED:
        values = [float(v) for v in re.findall(r'-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?', output)]
        assert values == pytest.approx(EXPECTED[mode], abs=1e-4), output
