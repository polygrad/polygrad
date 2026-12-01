"""C ONNX import, ordinary Model execution and portable round trips."""
import base64
import json
from pathlib import Path

import numpy as np
import pytest
import polygrad as pg

CASES = json.loads((Path(__file__).resolve().parents[2] / 'test/fixtures/onnx.json').read_text())['cases']


@pytest.mark.parametrize('case', CASES, ids=lambda c: c['name'])
def test_onnx_model_and_bundle(case):
    with pg.Runtime(device='CPU') as rt:
        data = bytearray(base64.b64decode(case['onnx']))
        external = {k: bytearray(base64.b64decode(v)) for k, v in case['external'].items()}
        model = rt.Model.from_onnx(data, dimensions=case['dimensions'], external_data=external)
        assert type(model) is pg.Model
        data[:] = bytes(len(data))
        for v in external.values():
            v[:] = bytes(len(v))
        try:
            restored = rt.Model.load(model.save())
            try:
                inputs = {k: np.array(v['values'], np.float32).reshape(v['shape']) for k, v in case['inputs'].items()}
                for current in (model, restored):
                    actual = current.call('forward', inputs)
                    for name, ref in case['outputs'].items():
                        np.testing.assert_allclose(actual[name], np.array(ref['values']).reshape(ref['shape']), atol=2e-5, rtol=2e-5)
                    if case['name'].startswith('if_'):
                        opposite = -inputs['x']
                        expected = opposite + 2 if opposite.sum() > 0 else opposite * 3
                        np.testing.assert_array_equal(current.call('forward', {'x': opposite})['y'], expected)
                    if case['name'] == 'scalar_constants':
                        assert {r['name'] for r in current.bindings() if r['role'] == 0} == {'w'}
                        current.write_buffer('w', np.array(3., np.float32))
                        np.testing.assert_array_equal(current.call('forward', inputs)['weighted'], inputs['x']**2 * 3)
                    if case['name'] == 'loop_while':
                        # Static control freezes the iteration count, while the
                        # portable carried expression still reads named state.
                        current.write_buffer('counter0', np.array(10, np.int32))
                        changed = current.call('forward', inputs)
                        np.testing.assert_array_equal(changed['steps'], np.array(13., np.float32))
                        np.testing.assert_array_equal(changed['y'], actual['y'])
            finally:
                restored.dispose()
        finally:
            model.dispose()


@pytest.mark.parametrize('case', [c for c in CASES if c['name'].startswith('scatter_grid_')
                               and c['name'] != 'scatter_grid_large'], ids=lambda c: c['name'])
def test_scatter_grid_matches_constant_map(case):
    onnx = pytest.importorskip('onnx')
    raw = base64.b64decode(case['onnx'])
    proto = onnx.load_from_string(raw)
    scatter = next(n for n in proto.graph.node if n.op_type == 'ScatterND')
    original = scatter.input[1]
    scatter.input[1] = 'unproved_indices'
    # Identity arithmetic deliberately drops the narrow grid proof. Small
    # closed indices then take the independently tested source-map lowering.
    proto.graph.initializer.append(onnx.numpy_helper.from_array(np.array(0, np.int64), 'index_zero'))
    where = list(proto.graph.node).index(scatter)
    proto.graph.node.insert(where, onnx.helper.make_node('Add', [original, 'index_zero'], ['unproved_indices']))
    inputs = {k: np.array(v['values'], np.float32).reshape(v['shape']) for k, v in case['inputs'].items()}
    with pg.Runtime(device='CPU') as rt:
        grid = rt.Model.from_onnx(raw)
        mapped = rt.Model.from_onnx(proto.SerializeToString())
        try:
            assert not any(b['name'].startswith('%onnx_scatter_') for b in grid.bindings())
            assert sum(b['name'].startswith('%onnx_scatter_') for b in mapped.bindings()) == 1
            for scale in (1., -2.):
                feed = {k: v*scale for k, v in inputs.items()}
                np.testing.assert_array_equal(grid.call('forward', feed)['y'], mapped.call('forward', feed)['y'])
            # Padding must select, not multiply: untouched NaNs survive.
            inputs['x'].fill(np.nan)
            np.testing.assert_array_equal(grid.call('forward', inputs)['y'], mapped.call('forward', inputs)['y'])
        finally:
            mapped.dispose()
            grid.dispose()


@pytest.mark.parametrize('device', ['CPU', 'INTERP'])
def test_scatter_dilated_convolution_work(device):
    case = next(c for c in CASES if c['name'] == 'scatter_dilated_conv')
    inputs = {k: np.array(v['values'], np.float32).reshape(v['shape']) for k, v in case['inputs'].items()}
    with pg.Runtime(device=device) as rt:
        model = rt.Model.from_onnx(base64.b64decode(case['onnx']))
        try:
            model.call('forward', inputs)
            before = rt.stats()
            result = model.call('forward', inputs)['y']
            after = rt.stats()
            # One staged strided write and one convolution, not a convolution
            # that recomputes the activation for each tap and output channel.
            assert after['launch_count'] - before['launch_count'] == 2
            ref = case['outputs']['y']
            np.testing.assert_allclose(result, np.array(ref['values']).reshape(ref['shape']), atol=2e-5, rtol=2e-5)
        finally:
            model.dispose()


def test_onnx_scatter_preserves_caller_tensor():
    case = next(c for c in CASES if c['name'] == 'scatter_nd_add')
    original = np.array(case['inputs']['x']['values'], np.float32).reshape(3, 4)
    with pg.Runtime(device='CPU') as rt:
        model = rt.Model.from_onnx(base64.b64decode(case['onnx']))
        try:
            x = rt.Tensor(original).realize()
            for _ in range(2):
                out = model.call('forward', {'x': x})['y']
                np.testing.assert_array_equal(out.numpy(), np.array(case['outputs']['y']['values']).reshape(3, 4))
                np.testing.assert_array_equal(x.numpy(), original)
        finally:
            model.dispose()


@pytest.mark.parametrize('constant', [c for c in CASES if c['name'].startswith('scatter_pair_')
                                    and c['name'].endswith('_constant')], ids=lambda c: c['name'])
def test_scatter_constant_map_matches_dynamic_lowering(constant):
    dynamic = next(c for c in CASES if c['name'] == constant['name'].replace('_constant', '_dynamic'))
    inputs = {k: np.array(v['values'], np.float32).reshape(v['shape'])
              for k, v in dynamic['inputs'].items()}
    with pg.Runtime(device='CPU') as rt:
        mapped = rt.Model.from_onnx(base64.b64decode(constant['onnx']))
        fallback = rt.Model.from_onnx(base64.b64decode(dynamic['onnx']))
        restored = rt.Model.load(mapped.save())
        try:
            maps = [b for b in mapped.bindings() if b['name'].startswith('%onnx_scatter_')]
            assert len(maps) == 1
            for scale in (1., -2.):
                feed = {k: v if k == 'index_input' else v*scale for k, v in inputs.items()}
                expected = fallback.call('forward', feed)['y']
                for model in (mapped, restored):
                    np.testing.assert_array_equal(model.call('forward',
                        {k:v for k,v in feed.items() if k != 'index_input'})['y'], expected)
            # Dynamic indices are not frozen to their first values.
            changed_index = (np.zeros_like(inputs['index_input']) if np.any(inputs['index_input'])
                             else np.ones_like(inputs['index_input']))
            changed = dict(inputs, index_input=changed_index)
            assert not np.array_equal(fallback.call('forward', changed)['y'],
                                      fallback.call('forward', inputs)['y'])
        finally:
            restored.dispose()
            fallback.dispose()
            mapped.dispose()


@pytest.mark.parametrize('device', ['CPU', 'INTERP'])
def test_wide_dynamic_scatter_recomputes_last_update_rows(device):
    onnx = pytest.importorskip('onnx')
    h, typ = onnx.helper, onnx.TensorProto
    shapes = {'base': (3, 5, 2), 'indices': (2, 3, 21, 2), 'updates': (2, 3, 21, 2)}
    inputs = [h.make_tensor_value_info(k, typ.FLOAT, list(v)) for k, v in shapes.items()]
    output = h.make_tensor_value_info('y', typ.FLOAT, list(shapes['base']))
    nodes = [h.make_node('Cast', ['indices'], ['i'], to=typ.INT64),
             h.make_node('ScatterND', ['base', 'i', 'updates'], ['y'])]
    graph = h.make_graph(nodes, 'wide_dynamic', inputs, [output])
    raw = h.make_model(graph, opset_imports=[h.make_opsetid('', 18)], ir_version=9).SerializeToString()
    update = np.arange(252, dtype=np.float32).reshape(shapes['updates'])
    update.reshape(-1, 2)[-1] = np.array([0xffc00123, 0x80000000], np.uint32).view(np.float32)
    base = np.full(shapes['base'], -0., np.float32)
    with pg.Runtime(device=device) as rt:
        model = rt.Model.from_onnx(raw)
        try:
            for shift in (0, 3):
                n = np.arange(126) + shift
                indices = np.stack((n % 2 - 1, n % 5 - 2), axis=-1).astype(np.float32)
                # Out-of-range runtime indices must not alias valid slots after an
                # int32 cast or by carrying into the neighboring coordinate.
                indices[-4:-1] = [[2**40, 0], [1, -6], [-2**40, 0]]
                expected = base.copy()
                for (i, j), val in zip(indices.astype(np.int64), update.reshape(-1, 2)):
                    if -3 <= i < 3 and -5 <= j < 5:
                        expected[i, j] = val
                actual = model.call('forward', {'base': base, 'indices': indices.reshape(shapes['indices']),
                                                'updates': update})['y']
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        finally:
            model.dispose()

def test_onnx_inferred_outputs_still_validate_explicit_dimensions():
    case = next(c for c in CASES if c['name'] == 'inferred_output_dimension')
    raw = base64.b64decode(case['onnx'])
    with pg.Runtime(device='CPU') as rt:
        model = rt.Model.from_onnx(raw, dimensions={'output_rows': 3, 'output_columns': 2})
        model.dispose()
        for dims in ({'output_rows': 2}, {'output_columns': 3}):
            with pytest.raises(ValueError, match='disagrees with declared shape'):
                rt.Model.from_onnx(raw, dimensions=dims)
        # A repeated symbol is one dimension, not a separate wildcard per axis.
        dim = _field(1, _field(2, b'same_extent'))
        output = _field(1, b'y') + _field(2, _field(1, b'\x08\x01' + _field(2, dim + dim)))
        graph = b''.join(_field(tag, output if tag == 12 else value) for tag, value in _fields(_graph(raw)))
        with pytest.raises(ValueError, match='disagrees with declared shape'):
            rt.Model.from_onnx(_replace_graph(raw, graph))


def _varint(n):
    out = bytearray()
    while n > 127:
        out.append((n & 127) | 128)
        n >>= 7
    return bytes(out) + bytes([n])


def _field(tag, value):
    return _varint(tag * 8 + 2) + _varint(len(value)) + value


def _fields(data):
    pos = 0
    def integer():
        nonlocal pos
        result, shift = 0, 0
        while True:
            b = data[pos]
            pos += 1
            result |= (b & 127) << shift
            if b < 128:
                return result
            shift += 7
    while pos < len(data):
        key = integer()
        if key & 7 == 0:
            yield key >> 3, integer()
        else:
            n = integer() if key & 7 == 2 else 4 if key & 7 == 5 else 8
            value = data[pos:pos+n]
            pos += n
            yield key >> 3, value


def _graph(data):
    return next(value for tag, value in _fields(data) if tag == 7)


def _replace_graph(data, graph):
    return b'\x08\x08' + _field(7, graph) + _field(8, b'\x0a\x00\x10\x11')


@pytest.mark.parametrize('version', [10, 11, 12, 13])
def test_onnx_new_ir_with_existing_tensor_semantics(version):
    raw = base64.b64decode(CASES[0]['onnx'])
    data = bytes([8, version]) + _replace_graph(raw, _graph(raw))[2:]
    with pg.Runtime(device='INTERP') as rt:
        model = rt.Model.from_onnx(data, dimensions={'batch': 2})
        model.dispose()


def test_onnx_long_names_preserve_identity_and_roundtrip():
    # Distinct identifiers with the same long prefix must never alias/truncate.
    names = [('shared/' * 600 + suffix).encode() for suffix in ('x', 'y')]
    def info(name):
        shape = _field(1, b'\x08\x02')
        return _field(1, name) + _field(2, _field(1, b'\x08\x01' + _field(2, shape)))
    node = _field(1, names[0]) + _field(2, names[1]) + _field(4, b'Neg')
    graph = _field(1, node) + _field(11, info(names[0])) + _field(12, info(names[1]))
    with pg.Runtime(device='INTERP') as rt:
        model = rt.Model.from_onnx(_replace_graph(b'', graph))
        restored = rt.Model.load(model.save())
        try:
            for current in (model, restored):
                actual = current.call('forward', {names[0].decode(): np.array([2., -3.], np.float32)})
                np.testing.assert_array_equal(actual[names[1].decode()], [-2., 3.])
        finally:
            restored.dispose()
            model.dispose()


def test_onnx_new_ir_rejects_unsupported_execution_metadata():
    raw = base64.b64decode(CASES[0]['onnx'])
    graph = _graph(raw)
    node = next(value for tag, value in _fields(graph) if tag == 1)
    base = b'\x08\x0d' + _replace_graph(raw, graph)[2:]
    with pg.Runtime(device='INTERP') as rt:
        for data in (base + _field(26, b''),
                     _replace_graph(raw, graph.replace(_field(1, node),
                                    _field(1, node + _field(10, b'')), 1)),
                     _replace_graph(raw, graph.replace(_field(1, node),
                                    _field(1, node + _field(8, b'custom')), 1))):
            with pytest.raises(ValueError, match='configurations|overloads'):
                rt.Model.from_onnx(data, dimensions={'batch': 2})
        with pytest.raises(ValueError, match='IR versions'):
            rt.Model.from_onnx(b'\x08\x7f' + base[2:])


def _message(fields):
    return b''.join(_varint(tag * 8) + _varint(value) if isinstance(value, int)
                    else _field(tag, value) for tag, value in fields)


def _loop_counter(shape, *, literal=False, stop=3):
    """Closed carries without the optional onnx package, including virtual arrays."""
    def info(name, dtype, dims):
        sizes = _message([(1, _message([(1, n)])) for n in dims])
        return _message([(1, name.encode()), (2, _message([(1, _message([(1, dtype), (2, sizes)]))]))])
    def tensor(name, dtype, dims, data):
        return _message([(1, n) for n in dims] + [(2, dtype), (8, name.encode()), (9, data)])
    def node(op, inputs, output, attrs=()):
        return _message([(1, n.encode()) for n in inputs] + [(2, output.encode()), (4, op.encode())]
                        + [(5, a) for a in attrs])
    def constant(name, dtype, dims, data):
        return node('Constant', [], name, [_message([(1, b'value'),
                    (5, tensor('', dtype, dims, data)), (20, 4)])])
    size = int(np.prod(shape))
    i32 = lambda n: int(n).to_bytes(4, 'little', signed=True)
    i64 = lambda n: int(n).to_bytes(8, 'little', signed=True)
    nodes, weights = [], []
    for name, dtype, data in [('one', 6, i32(1)), ('stop', 6, i32(stop)), ('initial', 9, b'\x01')]:
        if literal:
            nodes.append(constant(name, dtype, [], data))
        else:
            weights.append(tensor(name, dtype, [], data))
    if literal:
        nodes.append(constant('zero', 6, [], i32(0)))
        if shape:
            nodes.append(constant('dims', 7, [len(shape)], b''.join(map(i64, shape))))
        nodes.append(node('Expand' if shape else 'Identity', ['zero', 'dims'] if shape else ['zero'], 'counter0'))
    else:
        weights.append(tensor('counter0', 6, shape, bytes(4 * size)))
    body_nodes = [node('Add', ['counter', 'one'], 'next')]
    if shape:
        nodes.append(constant('flat_dims', 7, [1], i64(size)))
        nodes.append(constant('index', 7, [], i64(0)))
        body_nodes.extend([node('Reshape', ['next', 'flat_dims'], 'flat'),
                           node('Gather', ['flat', 'index'], 'item')])
    body_nodes.append(node('Less', ['item' if shape else 'next', 'stop'], 'keep'))
    body = _message([(1, n) for n in body_nodes] + [(2, b'body'),
        (11, info('iter', 7, [])), (11, info('cond', 9, [])), (11, info('counter', 6, shape)),
        (12, info('keep', 9, [])), (12, info('next', 6, shape))])
    nodes.append(node('Loop', ['', 'initial', 'counter0'], 'y', [_message([(1, b'body'), (6, body), (20, 5)])]))
    graph = _message([(1, n) for n in nodes] + [(2, b'counter')] + [(5, w) for w in weights]
                     + [(12, info('y', 6, shape))])
    return _replace_graph(b'', graph)


@pytest.mark.parametrize('shape', [(), (1,), (2,), (2, 2), (16385,)])
@pytest.mark.parametrize('literal', [False, True])
def test_onnx_loop_carry_shapes_preserve_values_and_state(shape, literal):
    with pg.Runtime(device='INTERP') as rt:
        model = rt.Model.from_onnx(_loop_counter(shape, literal=literal))
        try:
            restored = rt.Model.load(model.save())
            try:
                for current in (model, restored):
                    np.testing.assert_array_equal(current.call('forward', {})['y'], np.full(shape, 3, np.int32))
                    if not literal:
                        # Import fixes control at three iterations, but both
                        # carried state and the increment remain named reads.
                        current.write_buffer('counter0', np.full(shape, 10, np.int32))
                        current.write_buffer('one', np.array(2, np.int32))
                        np.testing.assert_array_equal(current.call('forward', {})['y'], np.full(shape, 16, np.int32))
            finally:
                restored.dispose()
        finally:
            model.dispose()


def test_onnx_static_loop_rejects_dynamic_control_and_scans():
    raw = base64.b64decode(next(c for c in CASES if c['name'] == 'loop_early')['onnx'])
    graph = _graph(raw)
    loop = next(value for tag, value in _fields(graph) if tag == 1)
    def replace_loop(node):
        return _replace_graph(raw, graph.replace(_field(1, loop), _field(1, node), 1))
    def node(op, inputs, output, extra=b''):
        return b''.join(_field(1, x.encode()) for x in inputs) + _field(2, output.encode()) + _field(4, op.encode()) + extra
    keepdims = _field(5, _field(1, b'keepdims') + b'\x18\x00\xa0\x01\x02')
    dynamic = []
    for tag, value in _fields(loop):
        if tag == 5:
            attrs = []
            for atag, avalue in _fields(value):
                if atag == 6:
                    body = []
                    for btag, bvalue in _fields(avalue):
                        if btag == 1 and (4, b'Less') in list(_fields(bvalue)):
                            body.extend((1, n) for n in (
                                node('ReduceSum', ['carry'], 'sum_carry', keepdims),
                                node('ReduceSum', ['increment'], 'sum_increment', keepdims),
                                node('Less', ['sum_carry', 'sum_increment'], 'keep_going')))
                        else:
                            body.append((btag, bvalue))
                    avalue = _message(body)
                attrs.append((atag, avalue))
            value = _message(attrs)
        dynamic.append((tag, value))
    with pg.Runtime(device='INTERP') as rt:
        for data, message in ((replace_loop(_message(dynamic)), 'constant scalar bool'),
                              (replace_loop(loop + _field(2, b'scan')), 'without scan outputs')):
            with pytest.raises(ValueError, match=message):
                rt.Model.from_onnx(data)
        # Failed imports must release scopes and leave the same runtime usable.
        model = rt.Model.from_onnx(raw)
        try:
            np.testing.assert_array_equal(model.call('forward', {'x': np.array([2., -3.], np.float32)})['y'], [3.5, 0.])
        finally:
            model.dispose()


def test_onnx_static_loop_expansion_is_bounded():
    raw = base64.b64decode(next(c for c in CASES if c['name'] == 'loop_early')['onnx'])
    fields = []
    for tag, value in _fields(_graph(raw)):
        if tag == 5:
            tensor = list(_fields(value))
            name = next(v for t, v in tensor if t == 8)
            if name in (b'trips', b'stop'):
                width = 8 if name == b'trips' else 4
                value = _message([(t, (100000).to_bytes(width, 'little') if t == 9 else v)
                                  for t, v in tensor])
        fields.append((tag, value))
    with pg.Runtime(device='INTERP') as rt:
        with pytest.raises(ValueError, match='value limit exceeded|iteration budget exceeded'):
            rt.Model.from_onnx(_replace_graph(raw, _message(fields)))
        # Exceeding a resource limit must not leave the capture scope active.
        model = rt.Model.from_onnx(raw)
        model.dispose()


def test_onnx_large_graph_stays_bounded():
    raw = base64.b64decode(CASES[0]['onnx'])
    def graph(count):
        nodes = []
        for i in range(count):
            node = _field(1, b'x' if i == 0 else f'identity{i-1}'.encode())
            node += _field(2, f'identity{i}'.encode()) + _field(4, b'Identity')
            nodes.append(_field(1, node))
        return _replace_graph(raw, _graph(raw) + b''.join(nodes))
    with pg.Runtime(device='INTERP') as rt:
        model = rt.Model.from_onnx(graph(2050), dimensions={'batch': 2})
        model.dispose()
        with pytest.raises(ValueError, match='limit|unsupported graph'):
            rt.Model.from_onnx(graph(4100), dimensions={'batch': 2})


def test_onnx_import_rejections_leave_runtime_usable():
    raw = base64.b64decode(CASES[0]['onnx'])
    graph = _graph(raw)
    initializer = next(value for tag, value in _fields(graph) if tag == 5)
    node = next(value for tag, value in _fields(graph) if tag == 1)
    # Repeated fields, unsupported operators/attributes and invalid integer
    # encodings are tested without making ONNX a package/test dependency.
    invalid = [
        (raw.replace(b'Gemm', b'Nope'), 'Nope'),
        (raw + _field(7, graph), 'duplicate field 7'),
        (_replace_graph(raw, graph + _field(5, initializer)), 'duplicate'),
        (_replace_graph(raw, graph.replace(_field(1, node), _field(1, node + _field(5,
            _field(1, b'unknown') + b'\x18\x01\xa0\x01\x02')), 1)), 'unsupported attribute'),
        (raw[:-1], 'malformed'),
        (raw + b'\x80' * 10 + b'\x01', 'malformed'),
        (raw.replace(b'\x10\x11', b'\x10\x63'), 'opset'),
    ]
    with pg.Runtime(device='INTERP') as rt:
        live = rt.Tensor([2.0]).realize()
        for data, message in invalid:
            with pytest.raises(ValueError, match=message):
                rt.Model.from_onnx(data, dimensions={'batch': 2})
            assert (live + 1).item() == 3
        with pytest.raises(ValueError, match="supply dimension 'batch'"):
            rt.Model.from_onnx(raw)
        for value in (0, -1, 1.5, '2', True):
            with pytest.raises(ValueError, match='positive integer'):
                rt.Model.from_onnx(raw, dimensions={'batch': value})


def test_onnx_external_files_are_explicit_and_range_checked():
    case = next(c for c in CASES if c['name'] == 'external')
    raw = base64.b64decode(case['onnx'])
    payload = base64.b64decode(case['external']['weights.bin'])
    with pg.Runtime(device='INTERP') as rt:
        with pytest.raises(ValueError, match='was not supplied'):
            rt.Model.from_onnx(raw)
        with pytest.raises(ValueError, match='external byte range'):
            rt.Model.from_onnx(raw, external_data={'weights.bin': payload[:-1]})
        for name in ('unrelated.bin', '../weights.bin'):
            with pytest.raises(ValueError, match='was not supplied'):
                rt.Model.from_onnx(raw, external_data={name: payload})


def test_onnx_rejects_duplicate_raw_initializer_storage():
    raw = base64.b64decode(CASES[0]['onnx'])
    graph = _graph(raw)
    weight = next(value for tag, value in _fields(graph) if tag == 5)
    duplicated = weight + _field(9, b'bad')
    graph = graph.replace(_field(5, weight), _field(5, duplicated), 1)
    with pytest.raises(ValueError, match='duplicate field 9'):
        pg.Model.from_onnx(_replace_graph(raw, graph), dimensions={'batch': 2}, device='INTERP')


def test_onnx_imports_have_independent_mutable_weight_storage():
    case = CASES[0]
    raw = base64.b64decode(case['onnx'])
    with pg.Runtime(device='CPU') as rt:
        first = rt.Model.from_onnx(raw, dimensions=case['dimensions'])
        second = rt.Model.from_onnx(raw, dimensions=case['dimensions'])
        try:
            before = second.read_buffer('w').copy()
            assert not any(row['trainable'] for row in first.bindings())
            first.write_buffer('w', np.zeros_like(before))
            np.testing.assert_array_equal(second.read_buffer('w'), before)
            assert not hasattr(first, 'generate')
        finally:
            first.dispose()
            second.dispose()


def _int_field(tag, value):
    return _varint(tag * 8) + _varint(value)


def _info(name, dims, dtype=1):
    shape = b''.join(_field(1, _int_field(1, dim)) for dim in dims)
    return _field(1, name.encode()) + _field(2, _field(1, _int_field(1, dtype) + _field(2, shape)))


def _small_graph(op, inputs, outputs, opset=17, attributes=None):
    node = b''.join(_field(1, name.encode()) for name, _, _ in inputs)
    node += _field(2, outputs[0][0].encode()) + _field(4, op.encode())
    node += b''.join(_field(5, _field(1, key.encode()) + _int_field(3, value) + _int_field(20, 2))
                     for key, value in (attributes or {}).items())
    graph = _field(1, node)
    graph += b''.join(_field(11, _info(*row)) for row in inputs)
    graph += b''.join(_field(12, _info(*row)) for row in outputs)
    return _int_field(1, 8) + _field(7, graph) + _field(8, _int_field(2, opset))


def test_onnx_range_rejects_runtime_lengths_and_invalid_constants():
    with pg.Runtime(device='INTERP') as rt:
        runtime = _small_graph('Range', [(k, [], 1) for k in ('start', 'end', 'step')], [('y', [3], 1)])
        with pytest.raises(ValueError, match='runtime data'):
            rt.Model.from_onnx(runtime)
        for end, step in [(3., 0.), (3., np.nan), (np.inf, 1.), (1e30, 1.)]:
            graph = b''
            for name, value in [('start', 0.), ('end', end), ('step', step)]:
                tensor = _int_field(2, 1) + _field(9, np.array(value, np.float32).tobytes())
                attr = _field(1, b'value') + _field(5, tensor) + _int_field(20, 4)
                graph += _field(1, _field(2, name.encode()) + _field(4, b'Constant') + _field(5, attr))
            node = b''.join(_field(1, k.encode()) for k in ('start', 'end', 'step'))
            node += _field(2, b'y') + _field(4, b'Range')
            raw = _replace_graph(b'', graph + _field(1, node) + _field(12, _info('y', [3], 1)))
            with pytest.raises(ValueError, match='Range'):
                rt.Model.from_onnx(raw)


@pytest.mark.parametrize('index', [-4, 3, -(2**63), 2**63-1])
def test_scatter_constant_indices_reject_out_of_bounds(index):
    node = b''.join(_field(1, k.encode()) for k in ('x', 'indices', 'updates'))
    node += _field(2, b'y') + _field(4, b'ScatterND')
    indices = (_int_field(1, 2) + _int_field(1, 1) + _int_field(2, 7) + _field(8, b'indices')
               + _field(9, np.array([[index], [0]], np.int64).tobytes()))
    graph = (_field(1, node) + _field(5, indices) + _field(11, _info('x', [3,4]))
             + _field(11, _info('updates', [2,4])) + _field(12, _info('y', [3,4])))
    with pg.Runtime(device='INTERP') as rt:
        for _ in range(2):
            with pytest.raises(ValueError, match='ScatterND constant index out of bounds'):
                rt.Model.from_onnx(_replace_graph(b'', graph))


@pytest.mark.parametrize('dtype,code,value', [
    ('float32', 1, -0.), ('float32', 1, np.inf), ('float32', 1, np.nan),
    ('float64', 11, 1.0000000000000002), ('float16', 10, 2**-24),
    ('int8', 3, -128), ('uint8', 2, 255), ('int16', 5, -32768),
    ('uint16', 4, 65535), ('int32', 6, -2**31), ('uint32', 12, 2**32-1),
    ('int64', 7, -2**63+1), ('uint64', 13, 2**64-1), ('bool', 9, True),
    ('uint16', 16, 0x4010),  # bfloat16 2.25, read back through Cast(float32).
])
def test_onnx_scalar_literal_dtype_and_bundle(dtype, code, value):
    expected = np.array(value, dtype=dtype)
    tensor = _int_field(2, code) + _field(9, expected.tobytes())
    attr = _field(1, b'value') + _field(5, tensor) + _int_field(20, 4)
    node = _field(2, b'y') + _field(4, b'Constant') + _field(5, attr)
    graph = _field(1, node)
    output = 'y'
    if code == 16:
        cast = _field(1, b'y') + _field(2, b'z') + _field(4, b'Cast')
        cast += _field(5, _field(1, b'to') + _int_field(3, 1) + _int_field(20, 2))
        graph += _field(1, cast)
        output, code, expected = 'z', 1, np.array(2.25, np.float32)
    raw = _replace_graph(b'', graph + _field(12, _info(output, [], code)))
    with pg.Runtime(device='CPU') as rt:
        model = rt.Model.from_onnx(raw)
        restored = rt.Model.load(model.save())
        try:
            for current in (model, restored):
                actual = current.call('forward')[output]
                assert actual.shape == expected.shape and actual.dtype == expected.dtype
                if np.isnan(expected) and np.issubdtype(expected.dtype, np.floating):
                    assert np.isnan(actual)
                else:
                    assert actual.tobytes() == expected.tobytes()
        finally:
            restored.dispose()
            model.dispose()


def test_onnx_attention_rejects_reference_disagreement_and_invalid_signatures():
    with pg.Runtime(device='INTERP') as rt:
        for shapes, version, error in [
            ([[1,4,2,4],[1,2,3,4],[1,2,3,4]], 23, 'multi-KV-head GQA'),
            ([[1,2,2,4],[1,2,3,4],[1,2,3,4]], 21, 'shape/attribute'),
            ([[1,2,2,4],[],[1,2,3,4]], 23, 'shape/attribute'),
            ([[1,2,2,4],[1,2,3,5],[1,2,3,4]], 23, 'shape/attribute'),
        ]:
            raw = _small_graph('Attention', [(key, dims, 1) for key,dims in zip(['q','k','v'],shapes)],
                               [('y',[1,2,2,4],1)], opset=version)
            with pytest.raises(ValueError, match=error):
                rt.Model.from_onnx(raw)
        inputs = [(key, [1,2,2,4], 1) for key in ['q','k','v']]
        inputs += [('mask',[2,5],1),('pk',[1,2,3,4],1),('pv',[1,2,3,4],1)]
        raw = _small_graph('Attention', inputs, [('y',[1,2,2,4],1)], opset=23, attributes={'is_causal':1})
        with pytest.raises(ValueError, match='causal Attention with past'):
            rt.Model.from_onnx(raw)


def test_onnx_rejects_implicit_dtype_promotion_and_reverse_norm_broadcast():
    with pg.Runtime(device='INTERP') as rt:
        # An integer Exp would silently become float under Tensor promotion.
        bad_exp = _small_graph('Exp', [('x', [2], 6)], [('y', [2], 1)])
        with pytest.raises(ValueError, match='dtype'):
            rt.Model.from_onnx(bad_exp)
        bad_norm = _small_graph('LayerNormalization', [('x', [1, 4], 1), ('scale', [2, 4], 1)], [('y', [2, 4], 1)])
        with pytest.raises(ValueError, match='shape/attribute'):
            rt.Model.from_onnx(bad_norm)
        bad_broadcast = _small_graph('Add', [('x', [2, 3], 1), ('b', [2], 1)], [('y', [2, 3], 1)])
        with pytest.raises(ValueError, match='broadcast'):
            rt.Model.from_onnx(bad_broadcast)


@pytest.mark.parametrize('device', ['CPU', 'INTERP'])
@pytest.mark.parametrize('op', ['Clip', 'HardSigmoid'])
def test_onnx_clipping_preserves_infinities_and_nan(device, op):
    x = np.array([-np.inf, -2., 0., 2., np.inf, np.nan], np.float32)
    inputs = [('x', [6], 1)]
    feed = {'x': x}
    if op == 'Clip':
        inputs += [('lo', [], 1), ('hi', [], 1)]
        feed.update(lo=np.array(0., np.float32), hi=np.array(1., np.float32))
    raw = _small_graph(op, inputs, [('y', [6], 1)])
    # ONNX HardSigmoid clips alpha*x+beta; replacing it with the Tensor
    # relu-difference formula turns +infinity into NaN.
    expected = np.clip(x if op == 'Clip' else np.float32(.2)*x + np.float32(.5), 0, 1)
    with pg.Runtime(device=device) as rt:
        model = rt.Model.from_onnx(raw)
        try:
            np.testing.assert_array_equal(model.call('forward', feed)['y'], expected)
        finally:
            model.dispose()


def test_onnx_integer_division_truncates_and_preserves_dtype():
    raw = _small_graph('Div', [('x', [4], 6), ('d', [4], 6)], [('y', [4], 6)])
    with pg.Runtime(device='INTERP') as rt:
        model = rt.Model.from_onnx(raw)
        try:
            out = model.call('forward', {'x': np.array([-7, 7, -7, 7], np.int32),
                                         'd': np.array([3, -3, -3, 3], np.int32)})['y']
            np.testing.assert_array_equal(out, [-2, -2, 2, 2])
            assert out.dtype == np.int32
        finally:
            model.dispose()


def test_onnx_path_loading(tmp_path):
    path = tmp_path / 'model.onnx'
    path.write_bytes(base64.b64decode(CASES[0]['onnx']))
    model = pg.Model.from_onnx(path, dimensions=CASES[0]['dimensions'], device='INTERP')
    model.dispose()
