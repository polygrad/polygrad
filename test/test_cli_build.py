"""Config construction uses the existing Model registry and checkpoint contract."""
import json
import os
import subprocess

import numpy as np
import pytest
from polygrad import create
from test_cli import CLI, ROOT, DEVICES, invoke, tensors, load_tensors


CONFIGS = [
    ('MLP', 'mlp', {'layers':[2,3,2], 'activation':'tanh', 'batch_size':2, 'seed':42}),
    ('Sequential', 'sequential', {'input':{'name':'x','shape':[2,2],'dtype':'float32'},
        'layers':[{'name':'head','type':'linear','out_features':2}], 'output':'y', 'seed':42}),
    ('Graph', 'graph', {'inputs':{'x':{'shape':[2,2],'dtype':'float32'}},
        'nodes':[{'name':'square','type':'mul','inputs':['x','x']}], 'outputs':{'y':'square'}}),
]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('family,tag,config', CONFIGS, ids=[c[0] for c in CONFIGS])
def test_build_from_config_matches_registry(tmp_path, device, family, tag, config):
    values = np.array([[1,2],[3,4]], np.float32)
    tagged = dict(config, format='poly.modeldef@1', type=tag)
    with create(device='INTERP', logical='always') as rt:
        reference = rt.Model(tagged)
        try:
            expected = reference.forward(x=values)
            bounds = {reference.buf_name(i): reference.buf_shape_bounds(i)
                      for i in range(reference.buf_count)}
        finally: reference.dispose()
    inputs = tensors(tmp_path/'inputs.st', {'x':('F32', values.shape, values.tobytes())})
    for explicit in (False, True):
        source = tmp_path/f'config{explicit}.json'; source.write_text(json.dumps(config if explicit else tagged))
        output = tmp_path/f'model{explicit}.pgb'
        invoke('build', source, '--device', device, '--output', output,
               *(['--type', family] if explicit else []))
        info = json.loads(invoke('inspect', output, '--json').stdout)
        assert any(e['name'] == 'forward' for e in info['entrypoints'])
        for name, data in expected.items():
            row = next(r for r in info['buffers'] if r['name'] == name)
            assert row['capacity'] == list(data.shape)
            assert row['bounds'] == [list(pair) for pair in bounds[name]]
        result = tmp_path/f'result{explicit}.st'
        invoke('run', output, '--device', device, '--inputs', inputs, '--outputs', result)
        actual = load_tensors(result)
        assert actual.keys() == expected.keys()
        for name, data in expected.items():
            wire, shape, raw = actual[name]
            assert wire == 'F32' and shape == list(data.shape)
            np.testing.assert_allclose(np.frombuffer(raw, '<f4').reshape(shape), data, rtol=1e-6, atol=1e-6)
        with create(device='INTERP', logical='always') as rt:
            loaded = rt.Model.load(output)
            try:
                for name, data in loaded.forward(x=values).items():
                    np.testing.assert_allclose(data, expected[name], rtol=1e-6, atol=1e-6)
            finally: loaded.dispose()


def test_build_weights_and_frontend_interchange(tmp_path):
    config = {'format':'poly.modeldef@1', 'type':'mlp', 'layers':[2,1], 'batch_size':1, 'seed':42}
    source = tmp_path/'config.json'; source.write_text(json.dumps(config))
    weights = tmp_path/'weights.st'
    with create(device='INTERP', logical='always') as rt:
        model = rt.Model(config)
        try:
            for i in range(model.param_count):
                model.write_buffer(model.param_name(i), np.full(model.param_shape(i), i+1, np.float32))
            weights.write_bytes(model.export_weights())
            expected = model.forward(x=np.array([[1,2]], np.float32))['output'].reshape(-1).tolist()
        finally: model.dispose()
    output = tmp_path/'weighted.pgb'
    invoke('build', source, '--weights', weights, '--device', 'INTERP', '--output', output)
    script = '''const pg=require(process.argv[1]), fs=require('fs');
      (async()=>{const rt=await pg.create({core:process.argv[3],device:'cpu'});
        try {const m=rt.Model.load(fs.readFileSync(process.argv[2]));
          try {console.log(JSON.stringify(Array.from((await m.forwardAsync({x:new Float32Array([1,2])})).output)));}
          finally{await m.dispose();}}finally{await rt.dispose();}
      })().catch(e=>{console.error(e);process.exitCode=1;});'''
    for core in ('native', 'wasm'):
        result = subprocess.run([os.environ.get('NODE','node'), '-e', script, str(ROOT/'js'), str(output), core],
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip()) == pytest.approx(expected)
    weights.write_bytes(b'invalid')
    bad = tmp_path/'bad.pgb'
    invoke('build', source, '--weights', weights, '--output', bad, '--device', 'INTERP', expected=1)
    assert not bad.exists()
    tensors(weights, {'wrong':('F32', [1], np.zeros(1,np.float32).tobytes())})
    invoke('build', source, '--weights', weights, '--output', bad, '--device', 'INTERP', expected=1)
    assert not bad.exists()


@pytest.mark.parametrize('invalid,message', [
    ({'bias':('F32', [1], [3])}, "missing required tensor 'offset'"),
    ({'offset':('F32', [1], [7]), 'bias':('F32', [1], [3]), 'unknown':('F32', [1], [9])}, "unknown"),
    ({'offset':('F64', [1], [7]), 'bias':('F32', [1], [3])}, "offset"),
    ({'offset':('F32', [2], [7,8]), 'bias':('F32', [1], [3])}, "offset"),
])
def test_build_requires_complete_persistent_state_before_replacing_output(tmp_path, invalid, message):
    config = {'format':'poly.modeldef@1', 'type':'graph',
              'inputs':{'x':{'shape':[1], 'dtype':'float32'}},
              'state':{name:{'shape':[1], 'dtype':'float32'} for name in ('offset','bias')},
              'nodes':[{'name':'shifted','type':'add','inputs':['x','offset']},
                       {'name':'result','type':'add','inputs':['shifted','bias']}],
              'outputs':{'y':'result'}}
    source = tmp_path/'config.json'; source.write_text(json.dumps(config))
    weights = tmp_path/'weights.st'
    tensors(weights, {name:('F32', [1], np.array([value],'<f4').tobytes())
                      for name,value in {'offset':7, 'bias':3}.items()})
    output = tmp_path/'model.pgb'
    invoke('build', source, '--weights', weights, '--output', output, '--device', 'INTERP')
    inputs = tensors(tmp_path/'inputs.st', {'x':('F32', [1], np.array([1],'<f4').tobytes())})
    result = tmp_path/'result.st'
    invoke('run', output, '--inputs', inputs, '--outputs', result, '--device', 'INTERP')
    assert load_tensors(result) == {'y':('F32', [1], np.array([11],'<f4').tobytes())}
    before = output.read_bytes()
    tensors(weights, {name:(dtype, shape, np.array(values, '<f8' if dtype=='F64' else '<f4').tobytes())
                      for name,(dtype,shape,values) in invalid.items()})
    for destination in (output, tmp_path/'absent.pgb'):
        rejected = invoke('build', source, '--weights', weights, '--output', destination,
                          '--device', 'INTERP', '--force', expected=1)
        assert message in rejected.stderr, rejected.stderr
        assert output.read_bytes() == before and not (tmp_path/'absent.pgb').exists()


def test_build_checkpoint_required_family(tmp_path):
    config = {'format':'poly.modeldef@1','type':'gpt2','n_embd':4,'n_head':1,
              'n_layer':1,'vocab_size':8,'n_positions':2}
    source = tmp_path/'config.json'; source.write_text(json.dumps(config))
    weights = tmp_path/'weights.st'
    values = {'x':np.array([[1,2]],np.int32), 'positions':np.array([[0,1]],np.int32)}
    with create(device='INTERP', logical='always') as rt:
        model = rt.Model(config)
        try:
            for i in range(model.param_count):
                model.write_buffer(model.param_name(i), np.full(model.param_shape(i), .01*(i+1), np.float32))
            weights.write_bytes(model.export_weights())
            expected = model.forward(**values)['output']
        finally: model.dispose()
    output = tmp_path/'model.pgb'
    invoke('build', source, '--weights', weights, '--device', 'INTERP', '--output', output)
    inputs = tensors(tmp_path/'input.st', {name:('I32', v.shape, v.tobytes()) for name,v in values.items()})
    result = tmp_path/'result.st'
    invoke('run', output, '--inputs', inputs, '--outputs', result, '--device', 'INTERP')
    wire, shape, raw = load_tensors(result)['output']
    assert wire == 'F32' and shape == list(expected.shape)
    np.testing.assert_array_equal(np.frombuffer(raw,'<f4').reshape(shape), expected)
    before = weights.read_bytes()
    invoke('build', source, '--weights', weights, '--output', weights, '--force', expected=1)
    assert weights.read_bytes() == before


@pytest.mark.parametrize('config,message', [
    ('{}', 'poly.modeldef@1'),
    ('{"format":"poly.modeldef@1","type":"unknown"}', 'unknown model type'),
    ('{"format":"poly.modeldef@1","type":"qwen3"}', 'import only'),
    ('{"format":"poly.modeldef@1","type":"mlp","layers":[0,1]}', 'positive'),
    ('{"format":"poly.modeldef@1","type":"mlp","layers":[2,1],"layers":[2,2]}', 'duplicate key'),
    ('{"format":"poly.modeldef@1","type":"mlp","layers":[2,1]} trailing', 'trailing'),
    ('{"format":"poly.modeldef@1","type":"gpt2","n_embd":4,"n_head":1,"n_layer":1,"vocab_size":8,"n_positions":2}', 'weights'),
])
def test_build_reports_factory_or_readiness_error(tmp_path, config, message):
    source = tmp_path/'config.json'; source.write_text(config)
    output = tmp_path/'model.pgb'
    result = invoke('build', source, '--output', output, '--device', 'INTERP', expected=1)
    assert message in result.stderr, result.stderr
    assert not output.exists()


def test_build_file_admission_and_option_errors(tmp_path):
    config = dict(CONFIGS[1][2], format='poly.modeldef@1', type='sequential')
    source = tmp_path/'config.json'; source.write_text(json.dumps(config))
    output = tmp_path/'model.pgb'; output.write_bytes(b'keep')
    args = ('build', source, '--device', 'INTERP', '--output')
    invoke(*args, output, expected=1); assert output.read_bytes() == b'keep'
    invoke(*args, output, '--force')
    assert invoke('inspect', output).returncode == 0
    before = source.read_bytes()
    invoke(*args, source, '--force', expected=1); assert source.read_bytes() == before
    invoke(*args, tmp_path/'absent'/'model.pgb', expected=1)
    invoke(*args, output, '--type', 'MLP', '--force', expected=1)
    for options in ([], ['--outputs', output], ['--output', output, '--inputs', source],
                    ['--output', output, '--entry', 'forward'], ['--output', output, '--control', 'x=1'],
                    ['--output', output, '--output', output], ['--json']):
        invoke('build', source, *options, expected=2)
    pipe = tmp_path/'pipe'; os.mkfifo(pipe)
    for args in (['build', pipe, '--output', tmp_path/'blocked.pgb'],
                 ['build', source, '--weights', pipe, '--output', tmp_path/'blocked.pgb']):
        result = subprocess.run([CLI, *map(str,args)], capture_output=True, text=True, timeout=3)
        assert result.returncode == 1 and 'regular file' in result.stderr
    assert not list(tmp_path.glob('*.tmp.*'))


@pytest.mark.parametrize('mask,expected_mode', [(0o002, 0o664), (0o022, 0o644), (0o077, 0o600)])
def test_cli_output_permissions_follow_umask(tmp_path, mask, expected_mode):
    config = dict(CONFIGS[1][2], format='poly.modeldef@1', type='sequential')
    source = tmp_path / 'config.json'
    source.write_text(json.dumps(config))
    values = np.array([[1, 2], [3, 4]], np.float32)
    inputs = tensors(tmp_path / 'inputs.st', {'x': ('F32', values.shape, values.tobytes())})
    bundle = tmp_path / f'model_{mask:03o}.pgb'
    result_file = tmp_path / f'out_{mask:03o}.st'

    def run_with_umask(*args):
        proc = subprocess.run(
            [CLI, *map(str, args)],
            capture_output=True,
            text=True,
            timeout=60,
            umask=mask,
        )
        assert proc.returncode == 0, proc.stderr

    # New bundle and run output follow 0666 & ~umask.
    run_with_umask('build', source, '--device', 'INTERP', '--output', bundle)
    assert (bundle.stat().st_mode & 0o777) == expected_mode
    run_with_umask('run', bundle, '--device', 'INTERP', '--inputs', inputs, '--outputs', result_file)
    assert (result_file.stat().st_mode & 0o777) == expected_mode

    # --force replacement of a prior 0600 file also publishes with 0666 & ~umask.
    bundle.chmod(0o600)
    run_with_umask('build', source, '--device', 'INTERP', '--output', bundle, '--force')
    assert (bundle.stat().st_mode & 0o777) == expected_mode
    assert not list(tmp_path.glob('*.tmp.*'))
