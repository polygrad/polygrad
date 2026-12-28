"""Small standard ONNX graphs, checked by ONNX Runtime and pinned Tinygrad."""
import base64
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'references/tinygrad_latest'))
from tinygrad.nn.onnx import OnnxRunner


def case(name, nodes, inputs, outputs, weights, *, dims=None, external=False, opset=17, domains=None, pinned=True,
         reference_note='approved static Loop extension'):
    graph = h.make_graph(nodes, name,
        [h.make_tensor_value_info(k, T.FLOAT, (['batch'] + list(v.shape[1:])) if dims else v.shape)
         for k, v in inputs.items()],
        [h.make_tensor_value_info(k, T.FLOAT, shape) for k, shape in outputs.items()],
        [nh.from_array(v, k) for k, v in weights.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', opset)] +
                         [h.make_opsetid(k,v) for k,v in (domains or {}).items()], ir_version=8)
    onnx.checker.check_model(model)
    raw = model.SerializeToString()
    expected = ort.InferenceSession(raw, providers=['CPUExecutionProvider']).run(list(outputs), inputs)
    if pinned:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.onnx'
            path.write_bytes(raw)
            actual = OnnxRunner(path)(inputs)
            for key, ref in zip(outputs, expected):
                np.testing.assert_allclose(actual[key].numpy(), ref, atol=2e-5, rtol=2e-5)
    external_data = {}
    if external:
        payload = bytearray(b'offset-prefix')
        for tensor in model.graph.initializer:
            data = tensor.raw_data
            onnx.external_data_helper.set_external_data(tensor, 'weights.bin', offset=len(payload), length=len(data))
            tensor.ClearField('raw_data')
            payload.extend(data)
        raw = model.SerializeToString()
        external_data['weights.bin'] = base64.b64encode(payload).decode()
    return dict(name=name, onnx=base64.b64encode(raw).decode(), dimensions=dims or {}, external=external_data,
                reference='onnxruntime+tinygrad' if pinned else f'onnxruntime ({reference_note})',
                inputs={k: dict(shape=list(v.shape), values=v.reshape(-1).tolist()) for k, v in inputs.items()},
                outputs={k: dict(shape=list(v.shape), values=v.reshape(-1).tolist()) for k, v in zip(outputs, expected)})


def fixtures():
    rng = np.random.default_rng(24)
    f = lambda shape: rng.normal(size=shape).astype(np.float32) * .2
    yield case('mlp', [h.make_node('Gemm', ['x', 'w', 'b'], ['hidden']),
                        h.make_node('Relu', ['hidden'], ['relu']),
                        h.make_node('Gemm', ['relu', 'out'], ['y'], transB=1, alpha=.7)],
               {'x': f((2, 4))}, {'y': (2, 2)}, {'w': f((4, 6)), 'b': f((6,)), 'out': f((2, 6))}, dims={'batch': 2})
    prefix = 'exported/layer/' * 40
    x, w, y = (prefix + suffix for suffix in ('input', 'weight', 'output'))
    yield case('long_identifiers', [h.make_node('Add', [x, w], [y])],
               {x: np.array([2., -3.], np.float32)}, {y: (2,)},
               {w: np.array([1., 4.], np.float32)})
    yield case('initializer_scope_names', [h.make_node('Add', ['x', '...a'], ['tmp']),
               h.make_node('Add', ['tmp', '%2E%2E%2Ea'], ['y'])],
               {'x': np.array([1., 2.], np.float32)}, {'y': (2,)},
               {'...a': np.array([3., 4.], np.float32), '%2E%2E%2Ea': np.array([5., 6.], np.float32)})
    for label, trips, initial, stop in [('early', 10, True, 3), ('trip', 2, True, 8),
                                       ('zero', 0, True, 3), ('false', 5, False, 3),
                                       ('while', None, True, 3), ('no_cond', 2, None, 8)]:
        body = h.make_graph([
            h.make_node('Add', ['carry', 'increment'], ['updated']),
            h.make_node('Add', ['counter', 'one'], ['next_counter']),
            h.make_node('Less', ['next_counter', 'stop'], ['keep_going'])], 'body',
            [h.make_tensor_value_info('iter', T.INT64, []), h.make_tensor_value_info('cond', T.BOOL, []),
             h.make_tensor_value_info('carry', T.FLOAT, [2]), h.make_tensor_value_info('counter', T.INT32, [])],
            [h.make_tensor_value_info('keep_going', T.BOOL, []),
             h.make_tensor_value_info('updated', T.FLOAT, [2]), h.make_tensor_value_info('next_counter', T.INT32, [])])
        weights = {'increment': np.array([.5, 1.], np.float32), 'counter0': np.array(0, np.int32),
                   'one': np.array(1, np.int32), 'stop': np.array(stop, np.int32)}
        if trips is not None: weights['trips'] = np.array(trips, np.int64)
        if initial is not None: weights['initial'] = np.array(initial, np.bool_)
        yield case('loop_'+label, [h.make_node('Loop',
                   ['trips' if trips is not None else '', 'initial' if initial is not None else '', 'x', 'counter0'],
                   ['y', 'count'], body=body), h.make_node('Cast', ['count'], ['steps'], to=T.FLOAT)],
                   {'x': np.array([2., -3.], np.float32)}, {'y': (2,), 'steps': ()}, weights, pinned=False)
    yield case('integer_pow_shape', [h.make_node('Shape', ['x'], ['shape']),
               h.make_node('Gather', ['shape', 'axis'], ['rows']),
               h.make_node('Pow', ['rows', 'exponent'], ['squared']),
               h.make_node('Unsqueeze', ['squared', 'axes'], ['target']),
               h.make_node('Reshape', ['x', 'target'], ['y'])],
               {'x': np.arange(9, dtype=np.float32).reshape(3, 3)}, {'y': (9,)},
               {'axis': np.array(0, np.int64), 'exponent': np.array(2, np.int64),
                'axes': np.array([0], np.int64)})
    yield case('inferred_output_dimension', [h.make_node('Transpose', ['x'], ['y'], perm=[1, 0])],
               {'x': np.arange(6, dtype=np.float32).reshape(2, 3)},
               {'y': ('output_rows', 'output_columns')}, {})
    # Torch MultiheadAttention exports a Slice past the end of Shape before
    # concatenating the remaining dimensions. Empty intermediates are valid.
    yield case('empty_shape_slice', [h.make_node('Shape', ['x'], ['dims']),
               h.make_node('Slice', ['dims', 'start', 'end'], ['empty']),
               h.make_node('Concat', ['dims', 'empty'], ['target'], axis=0),
               h.make_node('Reshape', ['x', 'target'], ['y'])],
               {'x': np.arange(6, dtype=np.float32).reshape(2, 3)}, {'y': (2, 3)},
               {'start': np.array([2], np.int64), 'end': np.array([np.iinfo(np.int64).max], np.int64)})
    for step in (1, -1):
        yield case('empty_slice_concat_'+str(step), [
            h.make_node('Slice', ['x','start','end','axis','step'], ['empty']),
            h.make_node('Concat', ['empty','x'], ['y'], axis=1)],
            {'x': np.arange(6,dtype=np.float32).reshape(2,3)}, {'y':(2,3)},
            {'start':np.array([2 if step==1 else 0],np.int64),
             'end':np.array([0 if step==1 else 2],np.int64),
             'axis':np.array([1],np.int64),'step':np.array([step],np.int64)})
    for dtype in (np.int16, np.int32, np.int64, np.float32, np.float64):
        for step in (2, -2):
            start, end = (1, 8) if step>0 else (8, 1)
            yield case('range_'+np.dtype(dtype).name+'_'+str(step), [
                h.make_node('Range',['start','end','step'],['range']),
                h.make_node('Cast',['range'],['y'],to=T.FLOAT)], {}, {'y':(4,)},
                {k:np.array(v,dtype) for k,v in [('start',start),('end',end),('step',step)]})
    yield case('scalar_constants', [
        h.make_node('Constant', [], ['raw'], value=nh.from_array(np.array(2., np.float32))),
        h.make_node('Constant', [], ['typed'], value=h.make_tensor('', T.FLOAT, [], [2.])),
        h.make_node('Constant', [], ['attr'], value_float=2.),
        *[h.make_node('Pow', ['x', name], [name+'_pow']) for name in ['raw', 'typed', 'attr']],
        h.make_node('Mul', ['raw_pow', 'w'], ['weighted'])],
        {'x': np.array([-3., -.5, 0., 2.], np.float32)},
        {name: (4,) for name in ['raw_pow', 'typed_pow', 'attr_pow', 'weighted']},
        {'w': np.array(1.5, np.float32)})
    yield case('conv', [h.make_node('Conv', ['x', 'w', 'b'], ['c'], pads=[1, 0, 0, 1]),
                         h.make_node('Relu', ['c'], ['r']),
                         h.make_node('GlobalAveragePool', ['r'], ['p']),
                         h.make_node('Flatten', ['p'], ['y'])],
               {'x': f((1, 2, 5, 5))}, {'y': (1, 3)}, {'w': f((3, 2, 3, 3)), 'b': f((3,))})
    yield case('encoder', [h.make_node('MatMul', ['x', 'q'], ['a']),
                            h.make_node('MatMul', ['x', 'k'], ['b']),
                            h.make_node('Transpose', ['b'], ['bt'], perm=[0, 2, 1]),
                            h.make_node('MatMul', ['a', 'bt'], ['scores']),
                            h.make_node('Mul', ['scores', 'scale'], ['scaled']),
                            h.make_node('Softmax', ['scaled'], ['prob'], axis=-1),
                            h.make_node('MatMul', ['x', 'v'], ['values']),
                            h.make_node('MatMul', ['prob', 'values'], ['attn']),
                            h.make_node('Add', ['attn', 'x'], ['res']),
                            h.make_node('LayerNormalization', ['res', 'norm', 'bias'], ['y'], epsilon=1e-5)],
               {'x': f((1, 3, 4))}, {'y': (1, 3, 4)},
               {'q': f((4, 4)), 'k': f((4, 4)), 'v': f((4, 4)), 'scale': np.array(.5, np.float32),
                'norm': np.ones(4, np.float32), 'bias': f((4,))})
    previous_rng, rng = rng, np.random.default_rng(25)
    for mode in range(4):
        yield case('attention_mode_'+str(mode),
                   [h.make_node('Attention', ['q','k','v','mask','pk','pv'], ['y','key','value','scores'],
                                qk_matmul_output_mode=mode, softcap=.7, scale=.4)],
                   {'q':f((1,2,2,4)), 'k':f((1,2,2,4)), 'v':f((1,2,2,3))},
                   {'y':(1,2,2,3),'key':(1,2,3,4),'value':(1,2,3,3),'scores':(1,2,2,3)},
                   {'mask':f((2,3)), 'pk':f((1,2,1,4)), 'pv':f((1,2,1,3))}, opset=23)
    yield case('attention_3d_causal',
               [h.make_node('Attention',['q','k','v'],['y'],q_num_heads=2,kv_num_heads=2,is_causal=1)],
               {'q':f((1,3,8)),'k':f((1,3,8)),'v':f((1,3,6))}, {'y':(1,3,6)}, {}, opset=23)
    yield case('attention_mqa_mask', [h.make_node('Attention',['q','k','v','mask'],['y'])],
               {'q':f((1,2,2,4)),'k':f((1,1,3,4)),'v':f((1,1,3,4))}, {'y':(1,2,2,4)},
               {'mask':np.array([[True,False,True],[False,True,True]])}, opset=23)
    for interleaved in (0,1):
        for packed in (False,True):
            dims = (2,3,8) if packed else (2,2,3,4)
            rotary = 2 if packed else 4
            yield case('rotary_'+str(interleaved)+'_'+str(int(packed)),
                       [h.make_node('RotaryEmbedding',['x','cos','sin','positions'],['y'],
                                    interleaved=interleaved,rotary_embedding_dim=rotary,num_heads=2)],
                       {'x':f(dims)}, {'y':dims},
                       {'cos':np.cos(f((8,rotary//2))), 'sin':np.sin(f((8,rotary//2))),
                        'positions':np.array([[0,2,4],[1,3,5]],np.int64)}, opset=23)
    for axis in (-1,1):
        yield case('rms_'+str(axis), [h.make_node('RMSNormalization',['x','scale'],['y'],axis=axis)],
                   {'x':f((2,3,4))}, {'y':(2,3,4)}, {'scale':f((4,))}, opset=23)
    yield case('rotary_preselected_cache',
               [h.make_node('RotaryEmbedding',['x','cos','sin'],['y'])],
               {'x':f((1,2,3,4))}, {'y':(1,2,3,4)},
               {'cos':np.cos(f((1,3,2))),'sin':np.sin(f((1,3,2)))}, opset=23)
    rng = previous_rng
    yield case('external', [h.make_node('MatMul', ['x', 'w'], ['y'])],
               {'x': f((2, 3))}, {'y': (2, 4)}, {'w': f((3, 4))}, external=True)
    # Non-raw typed INT64 storage exercises shape operands without NumPy/ONNX
    # dependencies in the import/runtime tests themselves.
    value = h.make_tensor('shape', T.INT64, [2], [3, 2])
    yield case('reshape', [h.make_node('Constant', [], ['shape'], value=value),
                           h.make_node('Reshape', ['x', 'shape'], ['y'])],
               {'x': f((2, 3))}, {'y': (3, 2)}, {})
    yield case('identity', [h.make_node('Identity', ['x'], ['y'])],
               {'x': f((2, 3))}, {'y': (2, 3)}, {})
    # Both branches capture x and deliberately reuse local names. Neither
    # the condition nor the selected output may be frozen at import time.
    branches = {name: h.make_graph([h.make_node(op, ['x', 'bias'], ['local'])], name, [],
                [h.make_tensor_value_info('local', T.FLOAT, [2, 3])],
                [nh.from_array(np.full((2, 3), value, np.float32), 'bias')])
                for name, op, value in [('then_branch', 'Add', 2), ('else_branch', 'Mul', 3)]}
    for sign in (1, -1):
        yield case('if_positive' if sign == 1 else 'if_negative',
                   [h.make_node('ReduceSum', ['x'], ['sum'], keepdims=0),
                    h.make_node('Greater', ['sum', 'zero'], ['condition']),
                    h.make_node('If', ['condition'], ['y'], **branches)],
                   {'x': np.full((2, 3), sign, np.float32)}, {'y': (2, 3)},
                   {'zero': np.array(0, np.float32)})
    yield case('elementwise', [h.make_node('Sigmoid', ['x'], ['s']),
                              h.make_node('Tanh', ['s'], ['t']),
                              h.make_node('Exp', ['t'], ['e']),
                              h.make_node('Log', ['e'], ['l']),
                              h.make_node('Sqrt', ['l'], ['r']),
                              h.make_node('Neg', ['r'], ['n']),
                              h.make_node('Sub', ['n', 'x'], ['d']),
                              h.make_node('Div', ['d', 'divisor'], ['y'])],
               {'x': f((2, 3))}, {'y': (2, 3)}, {'divisor': np.array([1., 2., 3.], np.float32)})
    unary = ['Abs', 'Sign', 'Floor', 'Ceil', 'Round', 'Reciprocal', 'Cos', 'Sin', 'Tan',
             'Asin', 'Acos', 'Atan', 'Asinh', 'Atanh', 'Sinh', 'Cosh', 'Erf', 'Softsign',
             'HardSwish', 'Mish', 'LeakyRelu', 'ThresholdedRelu', 'HardSigmoid', 'Celu', 'Selu', 'Elu', 'Softplus']
    nodes = [h.make_node(op, ['x'], [op]) for op in unary]
    nodes += [h.make_node('Acosh', ['positive'], ['Acosh'])]
    yield case('unary_catalogue', nodes,
               {'x': np.array([[-.75, -.25, .25, .75]], np.float32),
                'positive': np.array([[1.1, 1.5, 2., 3.]], np.float32)},
               {op: (1,4) for op in unary + ['Acosh']}, {}, opset=18)
    nodes, outputs = [], {}
    for op in ['Less', 'LessOrEqual', 'Equal', 'Greater', 'GreaterOrEqual', 'IsNaN', 'IsInf']:
        nodes += [h.make_node(op, ['x'] if op.startswith('Is') else ['x','z'], [op+'b']),
                  h.make_node('Cast', [op+'b'], [op], to=T.FLOAT)]
        outputs[op] = (2,3)
    nodes += [h.make_node('Where', ['Lessb', 'x', 'z'], ['selected']),
              h.make_node('Not', ['Equalb'], ['not']),
              h.make_node('And', ['Lessb','not'], ['and']),
              h.make_node('Or', ['Greaterb','Equalb'], ['or']),
              h.make_node('Xor', ['and','or'], ['xor']),
              h.make_node('Cast', ['xor'], ['logical'], to=T.FLOAT)]
    outputs.update(selected=(2,3), logical=(2,3))
    yield case('comparisons', nodes, {'x': f((2,3)), 'z': f((2,3))}, outputs, {})
    nodes, outputs = [], {}
    for kind in ['Max','Min','Mean','Prod','Sum','L1','L2','SumSquare','LogSum','LogSumExp']:
        op = 'Reduce'+kind
        nodes += [h.make_node(op, ['x','axes'] if kind == 'Sum' else ['x'], [op],
                              **({'keepdims':0} if kind == 'Sum' else {'axes':[1], 'keepdims':0}))]
        outputs[op] = (2,)
    for op in ['ArgMax','ArgMin']:
        nodes += [h.make_node(op, ['x'], [op+'i'], axis=1, keepdims=0, select_last_index=1),
                  h.make_node('Cast', [op+'i'], [op], to=T.FLOAT)]
        outputs[op] = (2,)
    yield case('reductions', nodes, {'x': np.array([[1.,2.,3.],[3.,2.,3.]],np.float32)}, outputs,
               {'axes': np.array([1],np.int64)})
    yield case('shape_program', [h.make_node('Shape',['x'],['dims']),
               h.make_node('Gather',['dims','axis'],['batch']),
               h.make_node('Unsqueeze',['batch','axis_vector'],['batch_vector']),
               h.make_node('Concat',['batch_vector','tail'],['target'],axis=0),
               h.make_node('Reshape',['x','target'],['y'])],
               {'x': f((2,3,4))}, {'y': (2,12)},
               {'axis': np.array(0,np.int64), 'axis_vector':np.array([0],np.int64), 'tail':np.array([12],np.int64)})
    yield case('movement', [h.make_node('Slice',['x','start','end','axis','step'],['sliced']),
               h.make_node('Split',['x','lengths'],['left','right'],axis=1),
               h.make_node('Pad',['x','pads'],['padded'],mode='reflect'),
               h.make_node('TopK',['x','k'],['top','index'],axis=1),
               h.make_node('Cast',['index'],['indices'],to=T.FLOAT),
               h.make_node('CumSum',['x','cum_axis'],['cumulative'],exclusive=1,reverse=1)],
               {'x': f((2,6))}, {'sliced':(2,3),'left':(2,2),'right':(2,4),'padded':(2,8),'top':(2,2),'indices':(2,2),'cumulative':(2,6)},
               {k:np.array(v,np.int64) for k,v in dict(start=[5],end=[-9223372036854775808],axis=[1],step=[-2],lengths=[2,4],pads=[0,1,0,1],k=[2],cum_axis=1).items()})
    yield case('layernorm_outputs', [h.make_node('LayerNormalization',['x','scale','bias'],['y','mean','inv'],axis=-1)],
               {'x': f((2,3,4))}, {'y':(2,3,4),'mean':(2,3,1),'inv':(2,3,1)}, {'scale':f((4,)), 'bias':f((4,))})
    yield case('arithmetic', [h.make_node('Pow',['x','exponent'],['pow']),
               h.make_node('Mod',['x','divisor'],['mod'],fmod=1),
               h.make_node('Shrink',['x'],['shrink'],bias=.2,lambd=.5),
               h.make_node('Hardmax',['x'],['hardmax'],axis=1),
               h.make_node('LpNormalization',['x'],['norm'],axis=1,p=2),
               h.make_node('Dropout',['x'],['y','mask']),
               h.make_node('Cast',['mask'],['dropout_mask'],to=T.FLOAT),
               h.make_node('Softplus',['large'],['stable_softplus']),
               h.make_node('LeakyRelu',['x'],['leaky'],alpha=.1),
               h.make_node('Elu',['x'],['elu'],alpha=.7)],
               {'x':np.array([[-2.,-.3,.3,2.],[1.,1.5,2.,3.]],np.float32),'large':np.array([-100.,100.],np.float32)},
               {**{k:(2,4) for k in ['pow','mod','shrink','hardmax','norm','y','dropout_mask','leaky','elu']},'stable_softplus':(2,)},
               {'exponent':np.array(2.,np.float32),'divisor':np.array(1.3,np.float32)})
    yield case('loss', [h.make_node('SoftmaxCrossEntropyLoss',['x','labels','weights'],['loss','logp'],ignore_index=-1),
               h.make_node('NegativeLogLikelihoodLoss',['logp','labels','weights'],['nll'],ignore_index=-1,reduction='none')],
               {'x':f((3,4))}, {'loss':(),'logp':(3,4),'nll':(3,)},
               {'labels':np.array([1,-1,3],np.int64),'weights':np.array([1.,2.,3.,4.],np.float32)})
    yield case('groupnorm_gelu', [h.make_node('GroupNormalization',['x','scale','bias'],['group'],num_groups=2),
               h.make_node('Gelu',['group'],['exact']), h.make_node('Gelu',['group'],['tanh'],approximate='tanh'),
               h.make_node('MeanVarianceNormalization',['x'],['mvn'])],
               {'x':f((1,4,2,2))}, {k:(1,4,2,2) for k in ['group','exact','tanh','mvn']},
               {'scale':f((4,)), 'bias':f((4,))},opset=21)
    for mode in ['nearest','linear','cubic']:
        yield case('resize_'+mode, [h.make_node('Resize',['x','','','sizes'],['y'],mode=mode)],
                   {'x':f((1,2,3,4))}, {'y':(1,2,5,6)}, {'sizes':np.array([1,2,5,6],np.int64)})
    for transform, outside, size in [('half_pixel',1,(1,2,7,9)),
                                     ('align_corners',0,(1,2,1,1)),
                                     ('asymmetric',0,(1,2,5,6))]:
        yield case('resize_cubic_'+transform,
                   [h.make_node('Resize',['x','','','sizes'],['y'],mode='cubic',
                                cubic_coeff_a=-.5, exclude_outside=outside,
                                coordinate_transformation_mode=transform)],
                   {'x':np.linspace(-1,1,24,dtype=np.float32).reshape(1,2,3,4)},
                   {'y':size}, {'sizes':np.array(size,np.int64)})
    yield case('resize_axes', [h.make_node('Resize',['x','','scales'],['y'],mode='nearest',
                   axes=[2,3],coordinate_transformation_mode='asymmetric',nearest_mode='ceil')],
                   {'x':f((1,1,3,4))}, {'y':(1,1,6,6)}, {'scales':np.array([2.,1.5],np.float32)},opset=18)
    yield case('indexed', [h.make_node('ScatterElements',['x','indices','updates'],['scatter'],axis=1,reduction='add'),
               h.make_node('GatherElements',['scatter','indices'],['gather'],axis=1),
               h.make_node('GatherND',['x','nd'],['nd_out']),
               h.make_node('GatherND',['x','batch_nd'],['batched'],batch_dims=1),
               h.make_node('Trilu',['x','diagonal'],['triangle']),
               h.make_node('OneHot',['indices','depth','hotvalues'],['onehot'],axis=0)],
               {'x':f((2,3)),'updates':f((2,2))}, {'scatter':(2,3),'gather':(2,2),'nd_out':(2,), 'batched':(2,2),'triangle':(2,3),'onehot':(3,2,2)},
               {'indices':np.array([[0,-1],[1,0]],np.int64),'nd':np.array([[0,1],[1,2]],np.int64),
                'batch_nd':np.array([[[0],[2]],[[1],[0]]],np.int64),'diagonal':np.array(1,np.int64),
                'depth':np.array(3,np.int64),'hotvalues':np.array([-1.,2.],np.float32)},opset=18)
    yield case('quantization', [h.make_node('QuantizeLinear',['x','scale','zero'],['q'],axis=1),
               h.make_node('DequantizeLinear',['q','scale','zero'],['dq'],axis=1),
               h.make_node('Cast',['q'],['q_float'],to=T.FLOAT),
               h.make_node('DynamicQuantizeLinear',['x'],['dynamic','ds','dz']),
               h.make_node('DequantizeLinear',['dynamic','ds','dz'],['dynamic_dq'])],
               {'x':np.array([[-2.5,0.5,2.5],[20.2,-1.7,1.1]],np.float32)},
               {'dq':(2,3),'q_float':(2,3),'dynamic_dq':(2,3)},
               {'scale':np.array([1.,.5,1.],np.float32),'zero':np.array([0,0,0],np.int8)})
    yield case('quantized_matmul', [h.make_node('MatMulInteger',['a','b','az','bz'],['integer']),
               h.make_node('Cast',['integer'],['i'],to=T.FLOAT),
               h.make_node('QLinearMatMul',['a','as','az','b','bs','bz','ys','yz'],['quantized']),
               h.make_node('Cast',['quantized'],['q'],to=T.FLOAT),
               h.make_node('Add',['q','x'],['y'])],
               {'x':f((2,2))}, {'i':(2,2),'y':(2,2)},
               {'a':np.array([[2,3,5],[1,4,7]],np.uint8),'b':np.array([[3,1],[4,5],[2,6]],np.uint8),
                'az':np.array(1,np.uint8),'bz':np.array(2,np.uint8),'yz':np.array(2,np.uint8),
                'as':np.array(.3,np.float32),'bs':np.array(.7,np.float32),'ys':np.array(.8,np.float32)})
    yield case('creation', [h.make_node('ConstantOfShape',['shape'],['filled'],value=nh.from_array(np.array([2.5],np.float32))),
               h.make_node('Add',['filled','x'],['y']),
               *[h.make_node(op,['size'],[op],periodic=0) for op in ['HannWindow','HammingWindow','BlackmanWindow']]],
               {'x':f((2,3))}, {'y':(2,3),**{op:(8,) for op in ['HannWindow','HammingWindow','BlackmanWindow']}},
               {'shape':np.array([2,3],np.int64),'size':np.array(8,np.int64)},opset=18)
    yield case('contrib', [h.make_node('BiasGelu',['x','bias'],['gelu'],domain='com.microsoft'),
               h.make_node('FastGelu',['x'],['fast'],domain='com.microsoft'),
               h.make_node('SkipLayerNormalization',['x','skip','scale','bias'],['normalized','','','added'],domain='com.microsoft'),
               h.make_node('Binarizer',['x'],['binary'],domain='ai.onnx.ml',threshold=.1),
               h.make_node('ArrayFeatureExtractor',['x','indices'],['selected'],domain='ai.onnx.ml')],
               {'x':f((2,3)),'skip':f((2,3))}, {'gelu':(2,3),'fast':(2,3),'normalized':(2,3),'added':(2,3),'binary':(2,3),'selected':(2,2)},
               {'bias':f((3,)),'scale':f((3,)),'indices':np.array([0,2],np.int64)},domains={'com.microsoft':1,'ai.onnx.ml':1})
    yield case('lrn_crop', [h.make_node('LRN',['x'],['normalized'],size=3,alpha=.2,beta=.75,bias=1.2),
               h.make_node('CenterCropPad',['x','size'],['cropped'],axes=[2,3])],
               {'x':f((2,5,4,2))}, {'normalized':(2,5,4,2),'cropped':(2,5,2,4)},
               {'size':np.array([2,4],np.int64)},opset=18)
    yield case('conv_integer', [h.make_node('Cast',['x'],['q'],to=T.UINT8),
               h.make_node('ConvInteger',['q','w','xz','wz'],['acc'],pads=[1,0,0,1]),
               h.make_node('Cast',['acc'],['y'],to=T.FLOAT)],
               {'x':np.arange(32,dtype=np.float32).reshape(1,2,4,4)}, {'y':(1,3,4,4)},
               {'w':np.arange(24,dtype=np.uint8).reshape(3,2,2,2),
                'xz':np.array(12,np.uint8),'wz':np.array(10,np.uint8)})
    yield case('round_ties', [h.make_node('Round',['x'],['y'])],
               {'x':np.array([-9.5,-8.5,-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5,8.5,9.5],np.float32)},
               {'y':(12,)}, {})
    yield case('qlinear_conv', [h.make_node('Cast',['x'],['q'],to=T.UINT8),
               h.make_node('QLinearConv',['q','xs','xz','w','ws','wz','ys','yz','bias'],['quantized'],group=2),
               h.make_node('Cast',['quantized'],['y'],to=T.FLOAT)],
               {'x':np.arange(32,dtype=np.float32).reshape(1,2,4,4)}, {'y':(1,4,3,3)},
               {'w':(np.arange(16,dtype=np.int8)-8).reshape(4,1,2,2),
                'xs':np.array(.25,np.float32),'xz':np.array(12,np.uint8),
                'ws':np.array([.125,.25,.5,1],np.float32),'wz':np.zeros(4,np.int8),
                'ys':np.array(1,np.float32),'yz':np.array(113,np.uint8),'bias':np.array([1,3,-2,5],np.int32)})
    for reduction in ['none','add','mul','min','max']:
        yield case('scatter_nd_'+reduction,
                   [h.make_node('ScatterND',['x','indices','updates'],['y'],reduction=reduction)],
                   {'x':np.arange(12,dtype=np.float32).reshape(3,4)}, {'y':(3,4)},
                   {'indices':np.array([[0],[-1]],np.int64),
                    'updates':np.array([[5,4,3,2],[-2,-3,-4,-5]],np.float32)},opset=18)
    yield case('scatter_nd_batched_indices',
               [h.make_node('Cast',['x'],['integers'],to=T.INT32),
                h.make_node('ScatterND',['integers','indices','updates'],['updated'],reduction='add'),
                h.make_node('Cast',['updated'],['y'],to=T.FLOAT)],
               {'x':np.arange(12,dtype=np.float32).reshape(3,4)}, {'y':(3,4)},
               {'indices':np.array([[[0,1],[2,3]],[[0,1],[-1,-1]]],np.int64),
                'updates':np.array([[4,8],[2,3]],np.int32)},opset=18)
    grid = np.stack(np.meshgrid(np.arange(2), np.arange(4), np.arange(0,16,2),
                                indexing='ij'), axis=-1).astype(np.int64)
    yield case('scatter_nd_constant_grid',
               [h.make_node('Add',['grid','zero'],['indices']),
                h.make_node('ScatterND',['x','indices','updates'],['y'])],
               {'x':f((2,4,16)), 'updates':f((2,4,8))}, {'y':(2,4,16)},
               {'grid':grid, 'zero':np.array(0,np.int64)})
    yield case('scatter_nd_map_budget',
               [h.make_node('Add',['grid','zero'],['indices0']),
                h.make_node('ScatterND',['x','indices0','updates'],['mid']),
                h.make_node('Add',['grid','zero'],['indices1']),
                h.make_node('ScatterND',['mid','indices1','updates'],['y'])],
               {'x':f((2,4,16)), 'updates':f((2,4,8))}, {'y':(2,4,16)},
               {'grid':grid, 'zero':np.array(0,np.int64)})
    # Paired constant/dynamic models run the same indices through both
    # lowerings. Include tuples addressing slices, negative indices and batches.
    for nr in range(1,5):
        shape = tuple(range(2,nr+2))
        for depth in sorted({1,nr}):
            coords = np.array(list(np.ndindex(shape[:depth])), np.int64)[::2]
            if len(coords) > 1: coords[-1] -= np.array(shape[:depth])
            if nr % 2 == 0: coords = coords[None]
            x, updates = f(shape), f(coords.shape[:-1]+shape[depth:])
            for dynamic in (False,True):
                nodes = [h.make_node('Cast',['index_input'],['indices'],to=T.INT64)] if dynamic else []
                nodes.append(h.make_node('ScatterND',['x','indices','updates'],['y']))
                inputs = {'x':x,'updates':updates}
                if dynamic: inputs['index_input'] = coords.astype(np.float32)
                yield case(f'scatter_pair_{nr}_{depth}_{"dynamic" if dynamic else "constant"}',
                           nodes, inputs, {'y':shape}, {} if dynamic else {'indices':coords})
    yield case('scatter_nd_constant_range',
               [h.make_node('Range',['start','end','step'],['r']),
                h.make_node('Unsqueeze',['r','axis'],['indices']),
                h.make_node('ScatterND',['x','indices','updates'],['y'])],
               {'x':f((16,)), 'updates':f((8,))}, {'y':(16,)},
               {'start':np.array(0,np.int64), 'end':np.array(16,np.int64),
                'step':np.array(2,np.int64), 'axis':np.array([1],np.int64)})
    # Structured index expressions, not stored grids: permuted source axes,
    # singleton coordinates, reversed writes, negative indices and slice updates.
    for nr in (2, 3):
        for reverse in (False, True):
            for negative in (False, True):
                lengths = tuple(range(1, nr + 1))
                dest = tuple(2 * k + 1 for k in lengths)
                order = tuple(reversed(range(nr)))
                grid_shape = tuple(lengths[i] for i in order)
                weights = {'grid_shape': np.array(grid_shape, np.int64),
                           'last_axis': np.array([-1], np.int64)}
                nodes, parts = [], []
                for axis, length in enumerate(lengths):
                    start, step = (2 * (length - 1), -2) if reverse else (0, 2)
                    if negative: start -= dest[axis]
                    for key, value in [('start', start), ('end', start + length * step), ('step', step)]:
                        weights[f'{key}{axis}'] = np.array(value, np.int64)
                    dims = [1] * nr
                    dims[order.index(axis)] = length
                    weights[f'shape{axis}'] = np.array(dims, np.int64)
                    nodes.extend([h.make_node('Range', [f'start{axis}', f'end{axis}', f'step{axis}'], [f'r{axis}']),
                                  h.make_node('Reshape', [f'r{axis}', f'shape{axis}'], [f'v{axis}']),
                                  h.make_node('Expand', [f'v{axis}', 'grid_shape'], [f'e{axis}']),
                                  h.make_node('Unsqueeze', [f'e{axis}', 'last_axis'], [f'i{axis}'])])
                    parts.append(f'i{axis}')
                nodes.extend([h.make_node('Concat', parts, ['indices'], axis=-1),
                              h.make_node('ScatterND', ['x', 'indices', 'updates'], ['y'])])
                yield case(f'scatter_grid_{nr}_{int(reverse)}_{int(negative)}', nodes,
                           {'x': f(dest + (2,)), 'updates': f(grid_shape + (2,))},
                           {'y': dest + (2,)}, weights)
    for budget in (False, True):
        # A large virtual index graph, but a tiny serialized fixture. The Add
        # deliberately drops the narrow grid proof to exercise the map budget.
        dims = (1, 1025) if budget else (2, 4097)
        target = (1,)*8 + (1025,) if budget else dims
        weights = {'shape':np.array(dims,np.int64), 'target':np.array(target,np.int64), 'zero':np.array(0,np.int64),
                   'one':np.array(1,np.int64), 'last':np.array([-1],np.int64)}
        nodes = [h.make_node('Expand',['base','target'],['x']),
                 h.make_node('Expand',['update','shape'],['updates'])]
        for axis in range(len(target)):
            weights[f'end{axis}'] = np.array(target[axis],np.int64)
            weights[f'shape{axis}'] = np.array([dims[0],1] if axis < len(target)-1 else [1,dims[1]],np.int64)
            nodes += [h.make_node('Range',['zero',f'end{axis}','one'],[f'r{axis}']),
                      h.make_node('Reshape',[f'r{axis}',f'shape{axis}'],[f'v{axis}']),
                      h.make_node('Expand',[f'v{axis}','shape'],[f'e{axis}']),
                      h.make_node('Unsqueeze',[f'e{axis}','last'],[f'i{axis}'])]
        nodes.append(h.make_node('Concat',[f'i{a}' for a in range(len(target))],['grid'],axis=-1))
        if budget: nodes.append(h.make_node('Add',['grid','zero'],['indices']))
        nodes += [h.make_node('ScatterND',['x','indices' if budget else 'grid','updates'],['result']),
                  h.make_node('ReduceSum',['result'],['y'],keepdims=0)]
        yield case('scatter_computed_budget' if budget else 'scatter_grid_large', nodes,
                   {'base':np.array([7.],np.float32), 'update':np.array([2.],np.float32)}, {'y':()}, weights,
                   pinned=False, reference_note='large importer budget regression; small grids also checked against tinygrad')
    yield case('scatter_grid_slice',
               [h.make_node('Range',['zero','end','one'],['r']),
                h.make_node('Slice',['r','lo','hi','axis','step'],['s']),
                h.make_node('Unsqueeze',['s','last'],['indices']),
                h.make_node('ScatterND',['x','indices','updates'],['y'])],
               {'x':f((9,2)), 'updates':f((3,2))}, {'y':(9,2)},
               {'zero':np.array(0,np.int64), 'one':np.array(1,np.int64), 'end':np.array(9,np.int64),
                'lo':np.array([7],np.int64), 'hi':np.array([1],np.int64), 'axis':np.array([0],np.int64),
                'step':np.array([-2],np.int64), 'last':np.array([-1],np.int64)})
    yield case('scatter_nd_duplicate_overwrite',
               [h.make_node('ScatterND',['x','indices','updates'],['y'])],
               {'x':f((3,4)), 'updates':f((2,4))}, {'y':(3,4)},
               {'indices':np.array([[1],[1]],np.int64)})
    yield case('spatial', [h.make_node('MaxPool',['x'],['max','idx'],kernel_shape=[2,2],strides=[2,2]),
               h.make_node('Cast',['idx'],['indices'],to=T.FLOAT),
               h.make_node('AveragePool',['x'],['avg'],kernel_shape=[3,3],strides=[2,2],auto_pad='SAME_UPPER'),
               h.make_node('Conv',['x','w'],['conv'],strides=[2,2],auto_pad='SAME_LOWER'),
               h.make_node('ConvTranspose',['max','tw'],['transpose'],strides=[2,2],output_shape=[4,4]),
               h.make_node('InstanceNormalization',['x','scale','bias'],['normalized']),
               h.make_node('SpaceToDepth',['x'],['packed'],blocksize=2),
               h.make_node('DepthToSpace',['packed'],['unpacked'],blocksize=2)],
               {'x':f((1,1,4,4))}, {'max':(1,1,2,2),'indices':(1,1,2,2),'avg':(1,1,2,2),
               'conv':(1,3,2,2),'transpose':(1,3,4,4),'normalized':(1,1,4,4),'packed':(1,4,2,2),'unpacked':(1,1,4,4)},
               {'w':f((3,1,3,3)), 'tw':f((1,3,3,3)), 'scale':f((1,)), 'bias':f((1,))})
    # Exported zero-insertion upsampling: an activation feeds a strided write,
    # followed by a convolution. Values alone miss repeated activation work.
    yield case('scatter_dilated_conv',
               [h.make_node('Add', ['x', 'residual'], ['sum']),
                h.make_node('Elu', ['sum'], ['updates']),
                h.make_node('Range', ['start', 'end', 'step'], ['positions']),
                h.make_node('Unsqueeze', ['positions', 'last'], ['indices']),
                h.make_node('ConstantOfShape', ['base_shape'], ['base']),
                h.make_node('ScatterND', ['base', 'indices', 'updates'], ['dilated']),
                h.make_node('Transpose', ['dilated'], ['channels'], perm=[1, 0]),
                h.make_node('Unsqueeze', ['channels', 'first'], ['batched']),
                h.make_node('Conv', ['batched', 'weights'], ['y'])],
               {'x': f((8, 4)), 'residual': f((8, 4))}, {'y': (1, 3, 17)},
               {'start': np.array(0, np.int64), 'end': np.array(24, np.int64),
                'step': np.array(3, np.int64), 'last': np.array([1], np.int64),
                'first': np.array([0], np.int64), 'base_shape': np.array([22, 4], np.int64),
                'weights': f((3, 4, 6))})


if __name__ == '__main__':
    # Regeneration is explicit; ordinary tests require neither ONNX package.
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps({'cases': list(fixtures()), 'onnx': onnx.__version__,
                                     'onnxruntime': ort.__version__}, separators=(',', ':')) + '\n')
