"""Imported and Tensor-authored children compose through ordinary Model calls."""
import numpy as np
import pytest

from polygrad import create


def test_late_embedding_composition_preserves_query_and_document_masks():
    from pathlib import Path
    import runpy
    compose = runpy.run_path(str(Path(__file__).parents[1] / 'examples/late_embeddings.py'))['compose_token_embeddings']
    with create(device='CPU') as rt:
        T, M = rt.Tensor, rt.Model
        inputs = {k:T.empty(1,4,dtype='int32') for k in ('input_ids','attention_mask','position_ids')}
        table = T(np.array([[0,0],[1,2],[3,4],[5,6]],'float32')).realize()
        child = M(lambda input_ids,attention_mask,position_ids: {'last_hidden_state': table[input_ids]},
                  inputs=inputs,params={'table':table})
        matrix = np.array([[1,0],[0,1],[1,1]],'float32')
        projection = T(matrix).realize()
        parent = compose(rt,child,projection,inputs,[2])
        child.dispose()
        data = dict(input_ids=np.array([[1,2,3,0]],'int32'),attention_mask=np.array([[1,1,1,0]],'int32'),
                    position_ids=np.arange(4,dtype='int32')[None,:])
        try:
            query = parent.forward(**data,exclude_tokens=np.array([0],'int32'))
            document = parent.forward(**data,exclude_tokens=np.array([1],'int32'))
            np.testing.assert_array_equal(query['token_mask'],[[True,True,True,False]])
            np.testing.assert_array_equal(document['token_mask'],[[True,False,True,False]])
            np.testing.assert_array_equal(query['token_embeddings'],document['token_embeddings'])
            expected = np.array([[[1,2],[3,4],[5,6],[0,0]]],'float32')
            expected = expected @ matrix.T
            expected /= np.maximum(np.linalg.norm(expected,axis=-1,keepdims=True),1e-12)
            np.testing.assert_allclose(query['token_embeddings'],expected,atol=1e-6)
        finally: parent.dispose()


@pytest.fixture(params=['until_realize', 'always'])
def rt(request):
    with create(device='CPU', logical=request.param) as runtime:
        yield runtime


@pytest.mark.parametrize('saved', [False, True])
@pytest.mark.parametrize('route', ['serve', 'both', 'discard', 'neither'])
def test_capture_only_keeps_state_used_by_selected_entrypoint(rt, saved, route):
    T, M = rt.Tensor, rt.Model
    x = T.empty(1)
    observations = np.arange(19, dtype=np.float32)
    data = T(observations).is_param_(False)
    scale = T(np.array([2.], np.float32)).is_param_(False)
    child = M.from_callable(
        lambda x: {'fit': x + data, 'serve': x * scale}, inputs={'x': x},
        params={'data': data, 'scale': scale},
        entrypoints=[dict(name=k, inputs=['x'], outputs=[k]) for k in ('fit', 'serve')] +
                    [dict(name='both', inputs=['x'], outputs=['fit', 'serve'])])
    if saved:
        # The complete child checkpoint still owns both entrypoints and their state.
        binary = child.save()
        assert observations.tobytes() in binary
        child.dispose()
        child = M.load(binary)
        np.testing.assert_array_equal(child.read_buffer('data'), observations)

    def predict(x):
        if route in ('discard', 'neither'):
            child.call('fit', {'x': x})
        if route == 'neither':
            return {'y': x * 2}
        return {'y': child.call('both' if route == 'both' else 'serve', {'x': x})['serve']}

    try:
        parent = M.from_callable(predict, inputs={'x': x}, params={})
    finally:
        child.dispose()
        x.dispose()
        scale.dispose()
        data.dispose()
    try:
        binary = parent.save()
        assert observations.tobytes() not in binary
        restored = M.load(binary)
    finally:
        parent.dispose()
    try:
        np.testing.assert_array_equal(restored.forward(x=np.array([3.], np.float32))['y'], [6.])
        names = {b['name'] for b in restored.bindings()}
        assert names == ({'x', 'y'} if route == 'neither' else {'x', 'y', '__model.0'})
        if route != 'neither':
            np.testing.assert_array_equal(restored.read_buffer('__model.0'), [2.])
    finally:
        restored.dispose()


@pytest.mark.parametrize('return_both', [False, True])
def test_parent_entrypoint_limits_calls_but_capture_follows_returned_outputs(rt, return_both):
    T, M = rt.Tensor, rt.Model
    observations = np.arange(19, dtype=np.float32)
    x, data, scale = T.empty(1), T(observations), T([2.])
    child = M(lambda x: {'fit': x + data, 'serve': x * scale},
              inputs={'x': x}, params={'data': data, 'scale': scale})

    def predict(x):
        outputs = child.forward(x=x)
        return outputs if return_both else {'serve': outputs['serve']}

    parent = M(predict, inputs={'x': x},
               entrypoints=[dict(name='forward', inputs=['x'], outputs=['serve'])])
    child.dispose()
    binary = parent.save()
    parent.dispose()
    assert (observations.tobytes() in binary) == return_both
    restored = M.load(binary)
    try:
        result = restored.forward(x=np.array([3.], np.float32))
        assert set(result) == {'serve'}
        np.testing.assert_array_equal(result['serve'], [6.])
        assert ('fit' in {b['name'] for b in restored.bindings()}) == return_both
    finally:
        restored.dispose()


def test_capture_keeps_child_state_used_only_by_aux_assignment(rt):
    T, M = rt.Tensor, rt.Model
    x, data, scale = T.empty(1), T([7.]), T([2.])
    running = T([1.]).realize().is_param_(False)
    child = M(lambda x: {'fit': x + data, 'serve': x * scale},
              inputs={'x': x}, params={'data': data, 'scale': scale})

    def predict(x):
        out = child.forward(x=x)
        running.assign(running + out['fit'])
        return out['serve']

    parent = M(predict, inputs={'x': x}, params={'running': running})
    child.dispose()
    restored = M.load(parent.save())
    parent.dispose()
    try:
        np.testing.assert_array_equal(restored.read_buffer('__model.0'), [7.])
        np.testing.assert_array_equal(restored.read_buffer('__model.1'), [2.])
        for expected in (11., 21.):
            np.testing.assert_array_equal(restored.forward(x=np.array([3.], np.float32))['output'], [6.])
            np.testing.assert_array_equal(restored.read_buffer('running'), [expected])
    finally:
        restored.dispose()


def test_capture_keeps_flattened_tied_child_storage(rt):
    T, M = rt.Tensor, rt.Model
    x = T.empty(1)
    matrix = T(np.arange(6, dtype=np.float32).reshape(2, 3))
    child = M(lambda x: {'matrix': matrix, 'discard': x + 1}, inputs={'x': x},
              params={'matrix_weight': matrix, 'alias': matrix})
    parent = M(lambda x: child.forward(x=x)['matrix'].reshape(6) + x, inputs={'x': x})
    child.dispose()
    restored = M.load(parent.save())
    parent.dispose()
    try:
        assert {b['name'] for b in restored.bindings()} == {'x', 'output', '__model.0'}
        np.testing.assert_array_equal(restored.forward(x=np.array([3.], np.float32))['output'],
                                      np.arange(6) + 3)
    finally:
        restored.dispose()


def test_capture_unions_eval_and_loss_dependencies(rt):
    from polygrad.helpers import TRAINING
    T, M = rt.Tensor, rt.Model
    x, data, train, evaluate = T.empty(1), T([17.]), T([3.]), T([2.])
    outer, unused = T([1.]), T([41.]).is_param_(False)
    child = M(lambda x: {'fit': x + data, 'train': x * train, 'eval': x * evaluate},
              inputs={'x': x}, params={'data': data, 'train_scale': train, 'eval_scale': evaluate})

    def forward(x):
        return child.forward(x=x * outer)['train' if TRAINING.value else 'eval']

    parent = M(forward, inputs={'x': x}, params={'outer': outer, 'unused': unused},
               loss=lambda out: out.square().sum())
    child.dispose()
    restored = M.load(parent.save())
    parent.dispose()
    try:
        bindings = {b['name']: b for b in restored.bindings()}
        assert {name for name in bindings if name.startswith('__model.')} == {'__model.0', '__model.1'}
        for name, value in [('__model.0', 3.), ('__model.1', 2.), ('unused', 41.)]:
            assert not bindings[name]['trainable']
            np.testing.assert_array_equal(restored.read_buffer(name), [value])
        inputs = {'x': np.array([3.], np.float32)}
        np.testing.assert_array_equal(restored.forward(**inputs)['output'], [6.])
        restored.set_optimizer('sgd', lr=.001)
        assert restored.train_step(**inputs) == 81.
        np.testing.assert_allclose(restored.read_buffer('outer'), [.838], atol=1e-6)
    finally:
        restored.dispose()


def test_training_through_frozen_child_state(rt):
    T, M = rt.Tensor, rt.Model
    x, label = T.empty(1), T.empty(1)
    child_weight, outer_weight = T([3.]), T([.2])
    child = M.from_tensors(inputs={'x': x}, params={'weight': child_weight},
                           outputs={'y': x * child_weight})

    def forward(x):
        a = child.forward(x=x * outer_weight)['y']
        b = child.forward(x=x * outer_weight * 2)['y']
        return {'y': a + b}

    parent = M.from_callable(forward, inputs={'x': x}, targets={'label': label},
                             params={'outer': outer_weight},
                             loss=lambda out, label: (out['y'] - label).square().sum())
    restored = None
    try:
        bindings = {b['name']: b for b in parent.bindings()}
        assert bindings['outer']['trainable']
        assert not bindings['__model.0']['trainable']
        assert sum(name.startswith('__model.') for name in bindings) == 1
        # Sealing snapshots child state. Training must survive mutation/disposal
        # of the source, and update only the explicitly supplied outer weights.
        child.write_buffer('weight', np.array([7.], np.float32))
        child.dispose()
        rt.collect()
        parent.set_optimizer('sgd', lr=.001)
        expected = float(np.float32(.2))
        data = dict(x=np.array([2.], np.float32), label=np.array([2.], np.float32))
        for _ in range(5):
            loss = (18 * expected - 2) ** 2
            expected -= .001 * 36 * (18 * expected - 2)
            np.testing.assert_allclose(parent.train_step(**data), loss, rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(parent.read_buffer('outer'), [expected], atol=2e-7)
            np.testing.assert_array_equal(parent.read_buffer('__model.0'), [3.])
        restored = M.load(parent.save())
        restored.set_optimizer('sgd', lr=.001)
        assert not next(b for b in restored.bindings() if b['name'] == '__model.0')['trainable']
        np.testing.assert_allclose(restored.train_step(**data), parent.train_step(**data), atol=1e-7)
        np.testing.assert_array_equal(restored.read_buffer('__model.0'), [3.])
        np.testing.assert_array_equal(outer_weight.numpy(), np.array([.2], np.float32))
    finally:
        if restored is not None:
            restored.dispose()
        parent.dispose()
        child.dispose()


@pytest.mark.parametrize('computed', [False, True])
@pytest.mark.parametrize('saved', [False, True])
def test_composed_matrix_state_preserves_shapes_and_gradients(tmp_path, rt, computed, saved):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(3)
    state = Tensor(np.arange(1, 7, dtype=np.float32).reshape(2, 3))
    if computed:
        state = state * 2
    child = Model.from_tensors(inputs={'x': x}, params={'state': state}, outputs={'y': state @ x})
    data = np.array([1, 2, 3], np.float32)
    expected = np.array([14, 32], np.float32) * (2 if computed else 1)
    np.testing.assert_array_equal(child.forward(x=data)['y'], expected)
    if saved:
        path = tmp_path / 'child.bundle'
        child.save(path)
        child.dispose()
        child = Model.load(path)
    # Compose the current stored state, not the initializer expression.
    scale = 3 * (2 if computed else 1)
    child.write_buffer('state', np.arange(1, 7, dtype=np.float32) * scale)
    expected *= 3

    def forward(x):
        a = child.forward(x=x)['y']
        b = child.forward(x=x * 2)['y']
        assert a.shape == b.shape == (2,)
        return {'y': a + b, 'grad': (a + b).sum().gradient(x)[0]}

    parent = Model(forward, inputs={'x': x})
    assert parent.param_count == 1
    child.write_buffer('state', np.zeros(6, np.float32))
    child.dispose()
    state.dispose()
    rt.collect()
    path = tmp_path / 'parent.bundle'
    parent.save(path)
    restored = Model.load(path)
    try:
        for model in (parent, restored):
            result = model.forward(x=data)
            np.testing.assert_array_equal(result['y'], expected * 3)
            np.testing.assert_array_equal(result['grad'], np.array([15, 21, 27]) * scale)
    finally:
        restored.dispose()
        parent.dispose()
        x.dispose()


def test_composed_model_reuses_weights_and_survives_child_disposal(tmp_path, rt):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(1, 4)
    w = Tensor(np.eye(4, dtype=np.float32) * 2).realize()
    child = Model(lambda x: x @ w, inputs={'x': x}, params={'w': w})
    # The same path must work for a loaded model, not just a retained callable.
    path = tmp_path / 'child.bundle'
    child.save(path)
    child.dispose()
    child = Model.load(path)

    def forward(x):
        for _ in range(3):
            x = child.forward(x=x)['output']
        return x[:, :2]

    parent = Model(forward, inputs={'x': x})
    assert parent.param_count == 1
    child.dispose()
    np.testing.assert_array_equal(parent.forward(x=np.ones((1, 4), np.float32))['output'], [[8, 8]])
    parent.dispose()


def test_composed_onnx_explicit_state_and_sampling(tmp_path, rt):
    Tensor, Model = rt.Tensor, rt.Model
    onnx = pytest.importorskip('onnx')
    from onnx import helper as h, TensorProto as T
    graph = h.make_graph([h.make_node('Add', ['x', 'past'], ['present'])], 'step',
                        [h.make_tensor_value_info(n, T.FLOAT, [1, 4]) for n in ('x', 'past')],
                        [h.make_tensor_value_info('present', T.FLOAT, [1, 4])])
    source = tmp_path / 'step.onnx'
    # Opset 18 needs only IR 8. New ONNX releases can default to a newer IR than the importer.
    source.write_bytes(h.make_model(graph, opset_imports=[h.make_opsetid('', 18)], ir_version=8).SerializeToString())
    child = Model.from_onnx(source)
    x, past = Tensor.empty(1, 4), Tensor.empty(1, 4)

    def forward(x, past):
        for _ in range(3):
            past = child.forward(x=x, past=past)['present']
        return {'present': past, 'token': past.sample_logits(top_k=1)}

    parent = Model(forward, inputs={'x': x, 'past': past})
    child.dispose()
    result = parent.forward(x=np.array([[0, 1, 2, 3]], np.float32), past=np.zeros((1, 4), np.float32))
    np.testing.assert_array_equal(result['present'], [[0, 3, 6, 9]])
    np.testing.assert_array_equal(result['token'], [3])
    parent.dispose()


def test_composed_model_rejects_internal_effects_and_invalid_inputs(rt):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(2)
    state = Tensor.zeros(2).realize().is_param_(False)

    def update(x):
        state.assign(state + x)
        return state

    child = Model(update, inputs={'x': x}, params={'state': state})
    with pytest.raises(RuntimeError, match='internal writes'):
        Model(lambda x: child.forward(x=x), inputs={'x': x})
    child.dispose()
    child = Model(lambda x: x + 1, inputs={'x': x})
    with pytest.raises(RuntimeError, match='shape'):
        Model(lambda x: child.forward(x=x), inputs={'x': Tensor.empty(3)})
    with pytest.raises(RuntimeError, match='every declared input'):
        Model(lambda x: child.forward(x=x, extra=x), inputs={'x': x})
    n = rt.Variable('composed_extent', 1, 2)
    with pytest.raises(RuntimeError, match='symbolic shape'):
        Model(lambda x: child.forward(x=x), inputs={'x': Tensor.empty(n.bind(2))})
    child.dispose()


def test_composed_model_failure_does_not_execute_child(rt):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(2)
    child = Model(lambda x: x + 1, inputs={'x': x})

    def bad(x):
        child.forward(x=x)
        raise ValueError('abort construction')

    with pytest.raises(ValueError, match='abort construction'):
        Model(bad, inputs={'x': x})
    parent = Model(lambda x: child.forward(x=x), inputs={'x': x})
    np.testing.assert_array_equal(parent.forward(x=np.array([2, 3], np.float32))['output'], [3, 4])
    parent.dispose()
    child.dispose()


def test_composed_model_rejects_unplaced_device_inputs(rt):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(2, device='CPU')
    child = Model(lambda x: x + 1, inputs={'x': x})
    foreign = Tensor.empty(2, device='INTERP')
    with pytest.raises(RuntimeError, match='device'):
        Model(lambda x: child.forward(x=x), inputs={'x': foreign})
    child.dispose()


def test_composed_weights_are_independent_after_sealing(rt):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(2)
    w = Tensor([2., 3.]).realize()
    child = Model(lambda x: x * w, inputs={'x': x}, params={'w': w})
    data = np.ones(2, np.float32)
    # A previously executed child must still contribute its graph, not its last output.
    child.forward(x=data * 7)
    parent = Model(lambda x: child.forward(x=x), inputs={'x': x})
    child.write_buffer('w', np.array([4., 5.], np.float32))
    np.testing.assert_array_equal(parent.forward(x=data)['output'], [2, 3])
    parent.write_buffer('__model.0', np.array([6., 7.], np.float32))
    np.testing.assert_array_equal(child.forward(x=data)['output'], [4, 5])
    np.testing.assert_array_equal(parent.forward(x=data)['output'], [6, 7])
    parent.dispose()
    child.dispose()


def test_composed_model_accepts_device_free_constants(rt):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(2)
    child = Model(lambda x: x + 1, inputs={'x': x})
    parent = Model(lambda x: child.forward(x=Tensor.zeros(2, dtype='float32', buffer=False))['output'] + x,
                   inputs={'x': x})
    np.testing.assert_array_equal(parent.forward(x=np.array([2, 3], np.float32))['output'], [3, 4])
    parent.dispose()
    child.dispose()


def test_composed_child_uses_placed_device_not_runtime_default(rt):
    Tensor, Model = rt.Tensor, rt.Model
    x = Tensor.empty(2)
    w = Tensor([2., 3.]).realize()
    child = Model(lambda x: x * w, inputs={'x': x}, params={'w': w}).place('INTERP')
    # Placing a sibling changes the context preference without moving the child.
    sibling = Model(lambda x: x + 1, inputs={'x': x}).place('CPU')
    placed_x = Tensor.empty(2, device='INTERP')

    def forward(x):
        y = child.forward(x=x)['output']
        return {'value': y, 'token': y.sample_logits(top_k=2)}

    parent = Model(forward, inputs={'x': placed_x})
    assert '__rng.interp.seed' in [binding['name'] for binding in parent.bindings()]
    child.dispose()
    sibling.dispose()
    result = parent.forward(x=np.ones(2, np.float32))
    np.testing.assert_array_equal(result['value'], [2, 3])
    assert np.asarray(result['token']).item() in (0, 1)
    parent.dispose()


def test_composed_slice_does_not_materialize_full_head(rt):
    Tensor, Model, GlobalCounters = rt.Tensor, rt.Model, rt.GlobalCounters
    x = Tensor.empty(1, 32)
    w = Tensor(np.ones((32, 1024), np.float32)).realize()
    child = Model(lambda x: x @ w, inputs={'x': x}, params={'w': w})
    parent = Model(lambda x: child.forward(x=x)['output'][:, :16], inputs={'x': x})
    data = np.ones((1, 32), np.float32)
    GlobalCounters.reset()
    child.forward(x=data)
    full_ops = GlobalCounters.global_ops
    GlobalCounters.reset()
    result = parent.forward(x=data)['output']
    assert GlobalCounters.global_ops < full_ops / 8, 'composition materialized the unused head'
    np.testing.assert_array_equal(result, np.full((1, 16), 32, np.float32))
    parent.dispose()
    child.dispose()


def test_composed_dynamic_model_training_reload(rt):
    """A pure bounded output is an output write, not hidden model state."""
    n = rt.Variable('child_rows', 1, 8).bind(1)
    x = rt.Tensor.empty(n, 2)
    child = rt.Model(lambda x: x.square(), inputs={'x': x})
    rows = rt.Variable('parent_rows', 1, 8).bind(1)
    y = rt.Tensor.empty(rows, 2)
    weight = rt.Tensor(np.array([2., 3.], 'float32'))
    parent = rt.Model(lambda y: child.forward(x=y * weight)['output'],
                      inputs={'y': y}, params={'weight': weight}, loss=lambda out: out.sum())
    child.dispose()
    try:
        for size in [1, 8, 3]:
            value = np.arange(size*2, dtype='float32').reshape(size,2)/10
            np.testing.assert_allclose(parent.forward(y=value)['output'], (value*[2,3])**2, atol=1e-5)
        loaded = rt.Model.load(parent.save())
        try:
            value = np.ones((5,2), 'float32')
            np.testing.assert_allclose(loaded.forward(y=value)['output'], np.tile([4,9],(5,1)), atol=1e-5)
            loaded.set_optimizer('sgd', lr=.01)
            loaded.train_step(y=value)
            np.testing.assert_allclose(loaded.read_buffer('weight'), [1.8,2.7], atol=1e-5)
        finally:
            loaded.dispose()
    finally:
        parent.dispose()


@pytest.mark.parametrize('axis', [0, 1])
def test_composed_dynamic_shared_dimension_admission(rt, axis):
    n = rt.Variable('shared_child', 1, 8).bind(1)
    shape = [2, 2]
    shape[axis] = n
    x, z = rt.Tensor.empty(*shape), rt.Tensor.empty(*shape)
    authored = rt.Model(lambda x, z: x + z, inputs={'x': x, 'z': z})
    child = rt.Model.load(authored.save())
    authored.dispose()
    row = rt.Variable('shared_parent', 1, 8).bind(1)
    other = rt.Variable('independent_parent', 1, 8).bind(1)
    bounds = rt.Variable('wrong_bounds', 1, 9).bind(1)
    def tensor(dim):
        dims = [2, 2]
        dims[axis] = dim
        return rt.Tensor.empty(*dims)
    a, b, wrong = tensor(row), tensor(other), tensor(bounds)
    try:
        with pytest.raises(RuntimeError, match='symbolic'):
            rt.Model(lambda a, b: child.forward(x=a, z=b), inputs={'a': a, 'b': b})
        with pytest.raises(RuntimeError, match='symbolic'):
            rt.Model(lambda a: child.forward(x=a, z=a), inputs={'a': wrong})
        parent = rt.Model(lambda a: child.forward(x=a, z=a.square()), inputs={'a': a})
        try:
            for count in [1, 8, 3]:
                dims = [2, 2]
                dims[axis] = count
                value = np.arange(count*2, dtype='float32').reshape(dims)
                np.testing.assert_array_equal(parent.forward(a=value)['output'], value+value**2)
        finally:
            parent.dispose()
    finally:
        child.dispose()
