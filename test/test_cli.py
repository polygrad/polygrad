"""Public native CLI contracts. Fixtures use the same Model APIs as applications."""
import json
import os
from pathlib import Path
import struct
import subprocess
import resource
import signal

import numpy as np
import pytest
from polygrad import create, dtypes

ROOT = Path(__file__).resolve().parents[1]
CLI = os.environ.get('POLY_CLI', str(ROOT / 'build/polygrad'))
DEVICES = [os.environ['POLY_CLI_DEVICE']] if 'POLY_CLI_DEVICE' in os.environ else ['CPU', 'X86', 'INTERP']


def invoke(*args, expected=0, env=None):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True,
                            env=dict(os.environ, **(env or {})), timeout=60)
    assert result.returncode == expected, (result.returncode, result.stdout, result.stderr)
    assert 'Sanitizer' not in result.stderr, result.stderr
    return result


def tensors(path, values):
    """Independent wire fixture, including BF16 bit patterns and scalar shapes."""
    header, data = {}, bytearray()
    for name, (dtype, shape, raw) in values.items():
        header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [len(data), len(data) + len(raw)]}
        data.extend(raw)
    text = json.dumps(header, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 8)
    path.write_bytes(struct.pack('<Q', len(text)) + text + data)
    return path


def load_tensors(path):
    raw = path.read_bytes()
    length, = struct.unpack('<Q', raw[:8])
    header = json.loads(raw[8:8+length])
    data = raw[8+length:]
    return {name: (row['dtype'], row['shape'], data[slice(*row['data_offsets'])])
            for name, row in header.items() if name != '__metadata__'}


def save(model, path):
    try:
        path.write_bytes(model.save())
    finally:
        model.dispose()
    return path


@pytest.fixture
def simple(tmp_path):
    with create(device='INTERP', logical='always') as rt:
        model = rt.Model(lambda x: x * 2, inputs={'x': rt.Tensor.empty(2)})
        return save(model, tmp_path / 'model.bundle')


DTYPES = [
    ('float32', 'F32', np.array([0., -0., 1., np.inf, -np.inf, np.nan], '<f4')),
    ('float64', 'F64', np.array([0., -0., 1., np.inf, -np.inf, np.nan], '<f8')),
    ('float16', 'F16', np.array([0., -0., 1., np.inf, -np.inf, np.nan], '<f2')),
    ('bfloat16', 'BF16', np.array([0, 0x8000, 0x3f80, 0x7f80, 0xff80, 0x7fc0], '<u2')),
    ('int64', 'I64', np.array([-(2**53+1), 2**53+1, -2**63, 2**63-1], '<i8')),
    ('uint64', 'U64', np.array([0, 2**53+1, 2**64-1], '<u8')),
    ('int32', 'I32', np.array([-2**31, 2**31-1], '<i4')),
    ('uint32', 'U32', np.array([0, 2**32-1], '<u4')),
    ('int16', 'I16', np.array([-32768, 32767], '<i2')),
    ('uint16', 'U16', np.array([0, 65535], '<u2')),
    ('int8', 'I8', np.array([-128, 127], 'i1')),
    ('uint8', 'U8', np.array([0, 255], 'u1')),
    ('bool', 'BOOL', np.array([False, True], '?')),
]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name,wire,values', DTYPES, ids=[x[0] for x in DTYPES])
def test_typed_storage(tmp_path, device, name, wire, values):
    with create(device='INTERP', logical='always') as rt:
        x = rt.Tensor.empty(len(values), dtype=getattr(dtypes, name))
        model = rt.Model.from_tensors(inputs={'x': x}, outputs={'result': x})
        path = save(model, tmp_path / 'typed.pgb')
    source = tensors(tmp_path / 'input.st', {'x': (wire, values.shape, values.tobytes())})
    output = tmp_path / 'output.st'
    invoke('run', path, '--device', device, '--inputs', source, '--outputs', output)
    assert load_tensors(output) == {'result': (wire, list(values.shape), values.tobytes())}


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('shape', [(), (0,), (2,), (2, 3)])
def test_shapes(tmp_path, device, shape):
    values = np.arange(np.prod(shape, dtype=int), dtype=np.float32).reshape(shape)
    with create(device='INTERP', logical='always') as rt:
        x = rt.Tensor.empty(*shape)
        path = save(rt.Model.from_tensors(inputs={'x': x}, outputs={'out': x * 2}), tmp_path / 'shapes.pgb')
    source = tensors(tmp_path / 'input.st', {'x': ('F32', shape, values.tobytes())})
    output = tmp_path / 'output.st'
    if not values.size:
        # Model deliberately rejects empty bindings before mutation. File support
        # for empty tensors does not confer an execution capability on the CLI.
        result = invoke('run', path, '--device', device, '--inputs', source, '--outputs', output, expected=1)
        assert 'requires nonempty storage' in result.stderr and not output.exists()
        return
    invoke('run', path, '--device', device, '--inputs', source, '--outputs', output)
    assert load_tensors(output) == {'out': ('F32', list(shape), (values * 2).tobytes())}


@pytest.mark.parametrize('device', DEVICES)
def test_bounded_multi_output(tmp_path, device):
    with create(device='INTERP', logical='always') as rt:
        n = rt.Variable('batch', 1, 8).bind(3)
        x = rt.Tensor.empty(n, 2)
        path = save(rt.Model.from_tensors(inputs={'x': x}, outputs={'double': x * 2, 'mask': x > 2},
            entrypoints=[{'name': 'both', 'inputs': ['x'], 'outputs': ['double', 'mask']}]), tmp_path / 'bounded.pgb')
    info = json.loads(invoke('inspect', path, '--json', env={'PATH': '', 'POLY_DEV': 'invalid'}).stdout)
    for name in ('x', 'double', 'mask'):
        row = next(r for r in info['buffers'] if r['name'] == name)
        assert row['bounds'] == [[1, 8], [2, 2]]
    for count in (1, 3, 8):
        values = np.arange(count * 2, dtype=np.float32).reshape(count, 2)
        source = tensors(tmp_path / 'input.st', {'x': ('F32', values.shape, values.tobytes())})
        output = tmp_path / f'out{count}.st'
        invoke('run', path, '--device', device, '--inputs', source, '--outputs', output)
        assert load_tensors(output) == {'double': ('F32', [count, 2], (values * 2).tobytes()),
                                        'mask': ('BOOL', [count, 2], (values > 2).tobytes())}


def test_state_only_controls_and_single_invocation(tmp_path):
    with create(device='INTERP', logical='always') as rt:
        spec = {'inputs': {}, 'state': {'a': {'shape': [1], 'dtype': 'float32'}},
                'controls': {'step': {'min': 1, 'max': 3}},
                'nodes': [{'name': 'inc', 'type': 'cast', 'dtype': 'float32', 'inputs': ['step']},
                          {'name': 'next', 'type': 'add', 'inputs': ['a', 'inc']}],
                'outputs': {'result': 'next'},
                'entrypoints': [{'name': 'advance', 'inputs': [], 'outputs': ['result'],
                                 'controls': ['step'], 'writes': {'a': 'next'}}]}
        model = rt.models.Graph(spec)
        model.write_buffer('a', np.array([5.], np.float32))
        path = save(model, tmp_path / 'state.pgb')
    original = path.read_bytes()
    info = json.loads(invoke('inspect', path, '--json').stdout)
    assert info['controls'] == [{'entrypoint': 'advance', 'name': 'step', 'min': 1, 'max': 3}]
    for i in range(2):
        output = tmp_path / f'out{i}.st'
        invoke('run', path, '--device', 'INTERP', '--control', 'step=2', '--outputs', output)
        assert load_tensors(output)['result'][2] == np.array([7.], np.float32).tobytes()
    assert path.read_bytes() == original
    invoke('run', path, '--device', 'INTERP', '--control', 'step=4', '--outputs', tmp_path/'bad.st', expected=1)
    assert not (tmp_path/'bad.st').exists()


@pytest.mark.parametrize('problem', ['dtype', 'rank', 'missing', 'extra', 'name'])
def test_binding_errors(simple, tmp_path, problem):
    rows = {'x': ('F32', [2], np.ones(2, np.float32).tobytes())}
    if problem == 'dtype': rows['x'] = ('I32', [2], np.ones(2, np.int32).tobytes())
    if problem == 'rank': rows['x'] = ('F32', [1, 2], np.ones(2, np.float32).tobytes())
    if problem == 'missing': rows = {}
    if problem == 'extra': rows['extra'] = rows['x']
    if problem == 'name': rows['typo'] = rows.pop('x')
    source = tensors(tmp_path/'input.st', rows)
    output = tmp_path/'output.st'
    invoke('run', simple, '--inputs', source, '--outputs', output, '--device', 'INTERP', expected=1)
    assert not output.exists()


@pytest.mark.parametrize('option', [('entry', 'missing'), ('device', 'CUDA:1'), ('device', 'nonsense')])
def test_admission_errors(simple, tmp_path, option):
    invoke('run', simple, '--'+option[0], option[1], '--outputs', tmp_path/'out.st', expected=1)
    assert not (tmp_path/'out.st').exists()


def test_output_publication(simple, tmp_path):
    source = tensors(tmp_path/'input.st', {'x': ('F32', [2], np.array([1, 2], np.float32).tobytes())})
    out = tmp_path/'out.st'
    out.write_bytes(b'keep')
    args = ('run', simple, '--device', 'INTERP', '--inputs', source, '--outputs')
    invoke(*args, out, expected=1)
    assert out.read_bytes() == b'keep'
    invoke(*args, out, '--force')
    assert load_tensors(out)['output'][2] == np.array([2, 4], np.float32).tobytes()
    for target in (source, simple):
        before = target.read_bytes()
        invoke(*args, target, '--force', expected=1)
        assert target.read_bytes() == before
    alias = tmp_path/'alias.st'
    alias.hardlink_to(source)
    invoke(*args, alias, '--force', expected=1)
    invoke(*args, tmp_path/'missing-directory'/'out.st', expected=1)
    assert not list(tmp_path.glob('*.tmp.*'))
    failed = tmp_path/'short-write.st'
    def file_limit():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (32, 32))
    result = subprocess.run([CLI, *map(str, args), str(failed)], capture_output=True, text=True,
                            preexec_fn=file_limit, timeout=60)
    assert result.returncode == 1, result.stderr
    assert not failed.exists() and not list(tmp_path.glob('*.tmp.*'))


def test_invalid_files_and_cli_arguments(simple, tmp_path):
    invoke('--help')
    assert invoke('--version').stdout.strip()
    invoke('run', simple, expected=2)
    invoke('inspect', simple, '--json', '--json', expected=2)
    invoke('run', simple, '--outputs', tmp_path/'out', '--control', 'x=999999999999999999999999', expected=2)
    bad = tmp_path/'broken.pgb'; bad.write_bytes(simple.read_bytes()[:30])
    invoke('inspect', bad, '--json', expected=1)
    invoke('inspect', tmp_path/'absent', expected=1)
    with (tmp_path/'huge').open('wb') as stream: stream.truncate(2**31)
    invoke('inspect', tmp_path/'huge', expected=1)
    bad.write_bytes(b'invalid tensor data')
    invoke('run', simple, '--inputs', bad, '--outputs', tmp_path/'out.st', expected=1)
    assert not (tmp_path/'out.st').exists()


@pytest.mark.parametrize('path_kind', ['inspect-model', 'run-model', 'run-input'])
def test_named_pipes_reject_without_waiting_for_writer(simple, tmp_path, path_kind):
    pipe = tmp_path/'pipe'; os.mkfifo(pipe)
    output = tmp_path/'out.st'
    args = (['inspect', pipe] if path_kind == 'inspect-model' else
            ['run', pipe if path_kind == 'run-model' else simple,
             '--device', 'INTERP', '--outputs', output])
    if path_kind == 'run-input': args += ['--inputs', pipe]
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True, timeout=3)
    assert result.returncode == 1 and 'regular file' in result.stderr, result.stderr
    assert not output.exists()


def test_duplicate_outputs_reject_before_execution(tmp_path):
    with create(device='INTERP', logical='always') as rt:
        x = rt.Tensor.empty(2)
        model = rt.Model.from_tensors(inputs={'x': x}, outputs={'y': x * 2},
            entrypoints=[{'name':'forward', 'inputs':['x'], 'outputs':['y','y']}])
        path = save(model, tmp_path/'duplicates.pgb')
    source = tensors(tmp_path/'input.st', {'x':('F32', [2], np.array([1,2],np.float32).tobytes())})
    output = tmp_path/'output.st'
    for inputs in (['--inputs', source], []):
        # The missing-input case proves output admission precedes call_read's
        # binding validation and therefore any entrypoint execution.
        result = invoke('run', path, '--device', 'INTERP', '--outputs', output, *inputs, expected=1)
        assert "duplicate output name 'y'" in result.stderr, result.stderr
        assert not output.exists()


def test_old_ir_signature_is_not_invented(tmp_path):
    ir = (ROOT/'test/fixtures/pgir19-main.bin').read_bytes()
    path = tmp_path/'legacy.pgb'
    path.write_bytes(b'POLYBNDL' + struct.pack('<III', 1, 0, 1) + struct.pack('<II', 1, len(ir)) + ir)
    info = json.loads(invoke('inspect', path, '--json', env={'PATH': ''}).stdout)
    assert info['ir_version'] == 19
    assert info['entrypoints'][0]['signature'] == 'empty_or_legacy'
    assert info['entrypoints'][0]['inputs'] == []


def test_inspection_names_and_explicit_entry(tmp_path):
    name = 'x"\\'
    with create(device='INTERP', logical='always') as rt:
        x = rt.Tensor.empty(2)
        path = save(rt.Model.from_tensors(inputs={name: x}, outputs={'first': x, 'second': x * 2},
            entrypoints=[{'name':'one', 'inputs':[name], 'outputs':['first']},
                         {'name':'two', 'inputs':[name], 'outputs':['second']}]), tmp_path/'named.pgb')
    info = json.loads(invoke('inspect', path, '--json').stdout)
    assert info['entrypoints'][0]['inputs'] == [name]
    source = tensors(tmp_path/'input.st', {name: ('F32', [2], np.array([1,2],np.float32).tobytes())})
    out = tmp_path/'out.st'
    args = ('run', path, '--inputs', source, '--outputs', out, '--device', 'INTERP')
    invoke(*args, expected=1)
    invoke(*args, '--entry', 'two')
    assert load_tensors(out)['second'][2] == np.array([2,4],np.float32).tobytes()


def test_inspect_does_not_execute_computed_state(tmp_path):
    with create(device='INTERP', logical='always') as rt:
        state = (rt.Tensor.arange(4).float() + 1).sin()
        model = rt.Model.from_bindings([('state','param',state), ('result','output',state*2)],
                                      [{'name':'forward','inputs':[],'outputs':['result']}])
        try: raw = model.save()
        finally: model.dispose()
    # An IR-only artifact initializes this closed graph when loaded as a Model.
    count, = struct.unpack_from('<I', raw, 16)
    parts, pos = [], 20
    for _ in range(count):
        kind, length = struct.unpack_from('<II', raw, pos)
        piece = raw[pos:pos+8+length]
        pos += 8+length
        if kind != 2: parts.append(piece)
    raw = raw[:16] + struct.pack('<I', len(parts)) + b''.join(parts)
    with create(device='INTERP', logical='always') as rt:
        model = rt.Model.load(raw)
        try: assert rt.stats()['kernel_count'] > 0
        finally: model.dispose()
    path = tmp_path/'computed.pgb'; path.write_bytes(raw)
    # inspect enforces zero kernel executions and zero device-buffer bytes.
    info = json.loads(invoke('inspect', path, '--json', env={'PATH':'', 'POLY_DEV':'invalid'}).stdout)
    assert any(b['name'] == 'state' for b in info['buffers'])


def test_c_and_js_exports(tmp_path):
    c_model = tmp_path/'from-c.pgb'
    subprocess.run([str(ROOT/'build/examples/c/create_model'), str(c_model)], check=True)
    js_model = tmp_path/'from-js.pgb'
    source = '''const pg=require(process.argv[1]); const fs=require('fs');
      (async()=>{const rt=await pg.create({core:'native',device:'interp'});
        try {const x=rt.Tensor.empty([2]);
          const model=await rt.Model.fromCallableAsync(({x})=>x.mul(2),{inputs:{x}});
          try {fs.writeFileSync(process.argv[2],await model.saveAsync());} finally{await model.dispose();}
        } finally{await rt.dispose();}})().catch(e=>{console.error(e);process.exitCode=1;});'''
    subprocess.run([os.environ.get('NODE','node'), '-e', source, str(ROOT/'js'), str(js_model)], check=True, timeout=60)
    inp = tensors(tmp_path/'input.st', {'x': ('F32', [2], np.array([1,2],np.float32).tobytes())})
    for index, path in enumerate((c_model, js_model)):
        info = json.loads(invoke('inspect', path, '--json').stdout)
        assert info['entrypoints'][0]['name'] == 'forward'
        out = tmp_path/f'out{index}.st'
        invoke('run', path, '--device', 'X86', '--inputs', inp, '--outputs', out, env={'PATH': ''})
        values = next(iter(load_tensors(out).values()))
        assert values == ('F32', [2], np.array([2,4],np.float32).tobytes())
