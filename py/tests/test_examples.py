"""Run the repository training scripts, checking learning rather than exit codes."""

import math
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from polygrad import _ffi


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ('config_mlp_fit', 'nn_linear_model_fit', 'tinygrad_style_custom_loop_export')


def numbers(output, label):
    line = next(line for line in output.splitlines() if line.startswith(label + ' '))
    values = [float(value) for value in re.findall(r'-?\d+(?:\.\d*)?(?:e[+-]?\d+)?', line[len(label):], re.I)]
    assert values and all(math.isfinite(value) for value in values), line
    assert not re.search(r'nan|inf', line, re.I), line
    return values


@pytest.mark.parametrize('engine', ('python', 'native', 'wasm'))
@pytest.mark.parametrize('example', EXAMPLES)
def test_training_example(example, engine, tmp_path):
    env = dict(os.environ, POLY_LIB=str(Path(_ffi._lib._name).resolve()),
               PYTHONPATH=str(ROOT / 'py'), POLY_DEV='cpu', DEV='CPU', POLY_DEBUG='0')
    if engine == 'python':
        command = [sys.executable, str(ROOT / 'py/examples' / (example + '.py'))]
    else:
        env['POLY_CORE'] = engine
        command = [os.environ.get('NODE', 'node'), str(ROOT / 'js/examples' / (example + '.js'))]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)
    prediction = numbers(result.stdout, 'output' if example == 'config_mlp_fit' else 'forward')
    assert len(prediction) == 1
    initial, final = numbers(result.stdout, 'loss')
    assert 0 <= final < initial * 0.2, result.stdout
    if example == 'nn_linear_model_fit':
        assert prediction == pytest.approx([4], abs=0.05)
    elif example == 'tinygrad_style_custom_loop_export':
        assert prediction == pytest.approx([4], abs=0.2)
        assert numbers(result.stdout, 'bundle bytes')[0] > 0
        assert numbers(result.stdout, 'reloaded') == pytest.approx(prediction, abs=1e-6)


def test_hlb_cifar_learning_rate_schedule(tmp_path):
    import io
    import tarfile
    import numpy as np

    archive = tmp_path / 'cifar.tar.gz'
    rng = np.random.default_rng(42)
    with tarfile.open(archive, 'w:gz') as tf:
        for name in [f'data_batch_{i}' for i in range(1, 6)] + ['test_batch']:
            records = rng.integers(0, 256, (8, 3073), dtype=np.uint8)
            records[:, 0] = np.arange(8)
            data = records.tobytes()
            member = tarfile.TarInfo(f'cifar-10-batches-bin/{name}.bin')
            member.size = len(data)
            tf.addfile(member, io.BytesIO(data))

    env = dict(os.environ, POLY_LIB=str(Path(_ffi._lib._name).resolve()), PYTHONPATH=str(ROOT / 'py'),
               DEV='CPU', POLY_DEV='cpu', MODEL='mlp', STEPS='2', BS='4', EVAL_BS='4', EVAL_LIMIT='8',
               HIDDEN='8', LR='0.02', FINAL_LR_RATIO='0.025', TRAIN_EVAL='1', CIFAR10_BINARY=str(archive))
    run = subprocess.run([sys.executable, str(ROOT / 'py/examples/hlb_cifar10_polygrad.py')],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    steps = re.findall(r'(\S+) loss, (\S+) LR', run.stdout)
    assert [float(rate) for _, rate in steps] == [0.02, 0.0005], run.stdout
    assert all(math.isfinite(float(loss)) for loss, _ in steps)
    evaluation = re.search(r'eval\s+\d+/8\s+\S+%,\s+(\S+) val_loss STEPS=2', run.stdout)
    assert evaluation and math.isfinite(float(evaluation[1])), run.stdout
