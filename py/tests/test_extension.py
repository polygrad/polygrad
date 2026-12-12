"""Real separately built C author, portable gradients and ownership."""

from pathlib import Path
import numpy as np
import pytest
from polygrad import create

LIB = Path(__file__).resolve().parents[2] / "build/extension/author.so"
METHOD_LIB = LIB.parent.parent / 'extension-methods/author.so'


def test_extension_typed_spans():
    rt = create(device='CPU')
    author = rt.load_extension(METHOD_LIB)
    m = author.methods
    try:
        source = np.array([99, 1, -2, 3, 99], dtype=np.float32)
        output = np.full(5, -9, dtype=np.float32)
        m.example_span_copy(source[1:4], output[1:4], 3, .5, 0)
        np.testing.assert_array_equal(output, [-9, 1.5, -1.5, 3.5, -9])
        np.testing.assert_array_equal(source, [99, 1, -2, 3, 99])
        source.flags.writeable = False
        m.example_span_copy(source[1:4], output[1:4], 3, 1., 0)
        np.testing.assert_array_equal(output[1:4], [2, -1, 4])
        output.fill(-9)
        with pytest.raises(RuntimeError, match='failed.*-2'):
            m.example_span_copy(source[1:4], output[1:4], 3, .5, 1)
        np.testing.assert_array_equal(output, [-9, 1.5, -9, -9, -9])
        indices = np.array([2**53+1, -2**53-1, 0], dtype=np.int64)
        m.example_span_indices(indices, 3)
        np.testing.assert_array_equal(indices, [2**53+2, -2**53, 1])
        bytes_ = bytearray([1, 2, 255])
        m.example_span_bytes(bytes_, 3)
        assert bytes_ == bytearray([241, 242, 15])
        assert m.example_span_sum(np.array([1., 2**-40], dtype=np.float64), 2) == 1 + 2**-40
        m.example_span_copy(np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), 0, 0., 0)
        for bad in (np.ones(3, dtype=np.float64), np.ones(3, dtype=np.int32),
                    np.ones(6, dtype=np.float32)[::2], np.ones(3, dtype='>f4')):
            with pytest.raises(ValueError, match='span'):
                m.example_span_copy(bad, output[1:4], 3, 0., 0)
        with pytest.raises(ValueError, match='span'):
            m.example_span_copy(output[:3], source[1:4], 3, 0., 0)
        for count in (0, 2, 4, -1):
            with pytest.raises(ValueError, match='span length'):
                m.example_span_copy(source[1:4], output[1:4], count, 0., 0)
        with pytest.raises(ValueError, match='overlap'):
            m.example_span_copy(output[:3], output[1:4], 3, 0., 0)
        misaligned = np.ndarray((3,), dtype=np.float32, buffer=bytearray(13), offset=1)
        with pytest.raises(ValueError, match='aligned'):
            m.example_span_copy(misaligned, output[1:4], 3, 0., 0)
        m.example_span_copy(output[:2], output[3:], 2, 0., 0)
    finally:
        author.dispose(); rt.dispose()


def test_author_static_shape_query():
    import polygrad as pg
    rt = pg.create()
    author = rt.load_extension(METHOD_LIB)
    try:
        x = rt.Tensor.empty(2, 3)
        scalar = rt.Tensor(1.)
        assert author.methods.example_static_dim(x, 0) == 2
        assert author.methods.example_static_dim(x, 1) == 3
        assert author.methods.example_static_dim(x, 2) == -1
        assert author.methods.example_static_dim(x, -1) == -1
        assert author.methods.example_static_dim(scalar, 0) == -1
        large = rt.Tensor.empty(1 << 34)
        empty = rt.Tensor.empty(0, 3)
        dynamic = rt.Tensor.empty(rt.Variable('author_shape', 1, 8).bind(3), 2)
        assert author.methods.example_static_dim(large, 0) == 1 << 34
        assert author.methods.example_static_dim(empty, 0) == 0
        assert author.methods.example_static_dim(dynamic, 0) == -1
        assert author.methods.example_static_dim(dynamic, 1) == 2
        for t in (x, scalar, large, empty, dynamic): t.dispose()
    finally:
        author.dispose(); rt.dispose()


def test_extension_methods_ownership_and_runtime_teardown():
    import gc
    rt = create(device='CPU', logical='always')
    other = create(device='CPU', logical='always')
    author = rt.load_extension(METHOD_LIB)
    observer = other.load_extension(METHOD_LIB)
    methods = author.methods
    methods.example_reset()
    x = rt.Tensor([1.0])
    stale = methods.example_new(x, 'old generation')
    stale.dispose()
    next_object = methods.example_new(x, 'new generation')
    with pytest.raises(ValueError, match='live object'):
        methods.example_name(stale)
    next_object.dispose(); methods.example_reset()
    a = methods.example_new(x, 'μ')
    b = methods.example_new(x, 'second')
    assert methods.example_name(a) == methods.example_name_copy(a) == 'μ'
    with pytest.raises(ValueError, match='extension instance'):
        observer.methods.example_finish(a)
    with pytest.raises(ValueError, match='extension instance'):
        methods.example_finish(1)
    with pytest.raises(ValueError, match='NUL'):
        methods.example_new(x, 'bad\0name')
    foreign = other.Tensor([1.])
    with pytest.raises(ValueError, match='runtime'):
        methods.example_add(a, foreign, 'foreign')
    with pytest.raises(RuntimeError, match='failed'):
        methods.example_add(a, x, 'fail')
    methods.example_add(a, x, 'ok')
    x.dispose(); rt.collect()
    y = methods.example_finish(a)
    parameter = methods.example_input(a)
    model = rt.Model.from_tensors(params={'x': parameter}, outputs={'y': y})
    y.dispose(); parameter.dispose()
    assert methods.example_model_buffers(model) == model.buf_count
    with pytest.raises(ValueError, match='live Model'):
        observer.methods.example_model_buffers(model)
    with pytest.raises(ValueError, match='live Model'):
        methods.example_model_buffers(x)
    model.set_metadata('example', {'name': 'μ', 'schema': 1})
    author.dispose()
    assert observer.methods.example_order() == 21
    assert observer.methods.example_live() == 0
    a.dispose(); b.dispose()
    np.testing.assert_allclose(model.call('forward', {})['y'], [np.exp(2)], rtol=1e-6)
    model.dispose()
    with pytest.raises(ValueError, match='live Model'):
        observer.methods.example_model_buffers(model)
    with pytest.raises(RuntimeError, match='disposed'):
        methods.example_finish(a)
    # Runtime owns consumers and closes them before their retained Tensor roots.
    author2 = rt.load_extension(METHOD_LIB)
    observer.methods.example_reset()
    x = rt.Tensor([0.])
    c = author2.methods.example_new(x, 'gc')
    del c; gc.collect()
    assert observer.methods.example_live() == 0
    observer.methods.example_reset()
    a = author2.methods.example_new(x, 'first')
    b = author2.methods.example_new(x, 'second')
    rt.dispose()
    assert observer.methods.example_live() == 0
    assert observer.methods.example_order() == 21
    with pytest.raises(RuntimeError, match='disposed'):
        author2.methods.example_finish(a)
    a.dispose(); b.dispose()
    foreign.dispose(); other.dispose()


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('kind,x,value,gradient', [
    (5, 8., 1.1224297172982928e-29, -1.8097067968559843e-28),
    (6, 0., 0., .886226925452758),
    (7, .5, 0., 2.5066282746310005),
    (8, 6., 1.7061176684318005, .1813229557371153),
    (9, 3.2, .8854048271549091, .9988388912865996),
    (10, -12., -75.4106730015688, 12.0822141752545),
    (12, 0., 0., -1.1283791670955126),
    (11, -800., -39.88469483825668, 0.025056542789192948),
])
def test_extension_probability_model(kind, x, value, gradient, dtype):
    with create(device='CPU', logical='always') as rt:
        author = rt.load_extension(LIB)
        input = rt.Tensor.empty(1, dtype=dtype).copy_from(np.array([x], dtype=dtype))
        outputs = []
        model = restored = None
        try:
            outputs = author.build([input, input, input], [kind])
            names = {'value': outputs[0], 'gradient': outputs[1]}
            if kind == 9:
                second, = outputs[1].sum().gradient(input)
                outputs.append(second)
                names['second'] = second
            model = rt.Model.from_tensors(inputs={'x': input}, outputs=names)
            restored = rt.Model.load(model.save())
            author.dispose()
            for m in (model, restored):
                result = m.call('forward', {'x': np.array([x], dtype=dtype)})
                tolerance = 4e-5 if dtype == 'float32' else 2e-10
                for name, expected in [('value', value), ('gradient', gradient)]:
                    np.testing.assert_allclose(result[name], [expected], rtol=tolerance,
                                               atol=0 if expected else tolerance)
                if kind == 9:
                    np.testing.assert_allclose(result['second'], [.3663211907314008],
                                               rtol=tolerance, atol=0)
        finally:
            if restored: restored.dispose()
            if model: model.dispose()
            for output in outputs: output.dispose()
            input.dispose()
            author.dispose()


def test_extension_bind_checks_contract_and_every_import():
    import ctypes as c
    from polygrad import _ffi
    author = c.CDLL(str(LIB))
    author.poly_extension_bind.argtypes = [c.c_void_p]
    author.poly_extension_bind.restype = c.c_int
    core = _ffi.get_lib()
    version = c.CFUNCTYPE(c.c_int)(lambda: 2)
    resolver_type = c.CFUNCTYPE(c.c_void_p, c.c_char_p)
    core_resolve = resolver_type(c.cast(core.poly_get_proc_address, c.c_void_p).value)
    seen = []
    def resolve(name):
        seen.append(name)
        if name == b'poly_extension_abi_version':
            return c.cast(version, c.c_void_p).value
        return core_resolve(name)
    resolver = resolver_type(resolve)
    assert author.poly_extension_bind(resolver) == 0
    assert seen == [b'poly_extension_abi_version']
    missing = resolver_type(lambda name: None if name == b'poly_tensor_release'
                            else core_resolve(name))
    assert author.poly_extension_bind(missing) == 0
    compatible = resolver_type(lambda name: None if name == b'poly_abi_version'
                               else core_resolve(name))
    assert author.poly_extension_bind(compatible) == 1


def test_extension_model_gradient_and_lifetime():
    assert LIB.is_file(), "run make extension-fixture"
    with create(device="CPU", logical="always") as rt, create(device="CPU") as other:
        extension = rt.load_extension(LIB)
        theta = rt.Tensor.empty(3).copy_from(np.array([1, 2, 3], np.float32))
        X = rt.Tensor.empty(6, 3).copy_from(np.zeros((6, 3), np.float32))
        y = rt.Tensor.empty(6).copy_from(np.zeros(6, np.float32))
        foreign = other.Tensor([1.0])
        try:
            with pytest.raises(ValueError, match="runtime"):
                extension.build([foreign, X, y], [0])
            with pytest.raises(ValueError, match="scalar"):
                extension.build([theta, X, y], [float("nan")])
            with pytest.raises(RuntimeError, match="construction failed"):
                extension.build([theta, X, y], [2])
            np.testing.assert_array_equal(theta.numpy(), [1, 2, 3])
            cropped, pooled = extension.build([theta, X, y], [4])
            try:
                np.testing.assert_array_equal(cropped.numpy(), [2, 3])
                np.testing.assert_array_equal(pooled.numpy(), [[1], [2], [3]])
            finally:
                cropped.dispose(); pooled.dispose()
            unsorted = rt.Tensor(np.array([2, -1, 2, 0], np.float32))
            values, indices = extension.build([unsorted, X, y], [3])
            try:
                np.testing.assert_array_equal(values.numpy(), [-1, 0, 2, 2])
                np.testing.assert_array_equal(indices.numpy(), [1, 3, 0, 2])
            finally:
                values.dispose(); indices.dispose(); unsorted.dispose()
            logp, gradient = extension.build([theta, X, y], [0])
            model = rt.Model.from_tensors(
                inputs={"theta": theta}, outputs={"logp": logp, "gradient": gradient}
            )
            extension.dispose()
            with pytest.raises(RuntimeError, match="disposed"):
                extension.build([theta, X, y], [0])
            logp.dispose()
            gradient.dispose()
            restored = rt.Model.load(model.save())
            try:
                for m in (model, restored):
                    got = m.call("forward", {"theta": np.array([-4, 0, 7], np.float32)})
                    np.testing.assert_array_equal(got["gradient"], [4, 0, -7])
                    assert float(got["logp"]) == -32.5
            finally:
                restored.dispose()
                model.dispose()
        finally:
            for t in (theta, X, y, foreign):
                t.dispose()
            extension.dispose()
        rt.clear_schedule_cache()
        rt.collect()
        assert rt.stats()["buffer_owned_bytes"] == 0
        assert rt.stats()["tensor_records"] == 0
    with pytest.raises(RuntimeError, match="disposed"):
        extension.build([], [])


def test_extension_spectral_pairs():
    with create(device='CPU', logical='always') as rt:
        author = rt.load_extension(LIB)
        x = rt.Tensor([[4., 0.], [0., -1.]])
        w, v = author.build([x, x, x], [19])
        p, sol = author.build([x, x, x], [20])
        author.dispose()
        try:
            np.testing.assert_allclose(w.numpy(), [-1., 4.])
            np.testing.assert_allclose(abs(v.numpy()), [[0., 1.], [1., 0.]])
            np.testing.assert_allclose(p.numpy(), [[.25, 0.], [0., 0.]])
            np.testing.assert_allclose(sol.numpy(), [[1., 0.], [0., 0.]])
        finally:
            for t in (w, v, p, sol, x):
                t.dispose()


def test_extension_linalg_coefficients_and_singular_values():
    with create(device='CPU', logical='always') as rt:
        author = rt.load_extension(LIB)
        x = rt.Tensor([[0., 3., 0.], [4., 0., 0.]])
        ns, s = author.build([x, x, x], [18])
        author.dispose()
        try:
            np.testing.assert_allclose(ns.numpy(), [[0., .792, 0.], [.944, 0., 0.]], atol=1e-6)
            np.testing.assert_allclose(s.numpy(), [4., 3.], atol=1e-6)
        finally:
            ns.dispose()
            s.dispose()
            x.dispose()


@pytest.mark.parametrize('kind', [13, 14])
def test_extension_qr_bounded_rows_and_nullable_output(kind):
    with create(device='CPU', logical='always') as rt:
        author = rt.load_extension(LIB)
        x = rt.Tensor.empty(rt.Variable('rows', 2, 5).bind(2), 2)
        r, borrowed = author.build([x, x, x], [kind])
        model = rt.Model.from_tensors(inputs={'x': x}, outputs={'r': r})
        r.dispose(); borrowed.dispose(); author.dispose()
        try:
            for count in [2, 5, 3]:
                a = np.random.default_rng(count).normal(size=(count, 2)).astype('float32')
                actual = model.forward(x=a)['r']
                np.testing.assert_allclose(actual.T @ actual, a.T @ a, rtol=3e-5, atol=3e-5)
                if count == 5:
                    saved = model.save(); model.dispose(); model = rt.Model.load(saved)
        finally:
            model.dispose(); x.dispose()
