from pathlib import Path
import ast
import inspect
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from extra.lr_scheduler import OneCycleLR
from polygrad import _ffi
from polygrad import Context, GlobalCounters, Jit, Tensor, TinyJit, UOp, Variable, dtypes, fetch, getenv, nn
from polygrad.helpers import Context as HelperContext, TRAINING, fetch as helper_fetch, getenv as helper_getenv
from polygrad.nn.optim import SGD
from polygrad.uop.ops import UOp as OpsUOp, resolve


@pytest.mark.parametrize('failure', ['frontend', 'shutdown_registration'])
def test_default_context_import_failure_and_retry(failure):
    code = r'''
import atexit, ctypes, importlib, os, sys
live = set()
original_cdll = ctypes.CDLL
original_register = atexit.register
class Call:
    def __init__(self, fn, name):
        object.__setattr__(self, 'fn', fn)
        object.__setattr__(self, 'name', name)
    def __getattr__(self, key): return getattr(self.fn, key)
    def __setattr__(self, key, value): setattr(self.fn, key, value)
    def __call__(self, *args):
        result = self.fn(*args)
        if self.name == 'poly_ctx_new_checked' and result: live.add(result)
        if self.name == 'poly_ctx_destroy': live.remove(args[0])
        return result
class Library(original_cdll):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if args and os.path.realpath(str(args[0])) == os.path.realpath(os.environ['POLY_LIB']):
            for name in ('poly_ctx_new_checked', 'poly_ctx_destroy'):
                setattr(self, name, Call(getattr(self, name), name))
ctypes.CDLL = Library
failure = sys.argv[1]
def register(fn, *args, **kwargs):
    if fn.__name__ == '_dispose_default_ctx': raise RuntimeError('shutdown registration failed')
    return original_register(fn, *args, **kwargs)
if failure == 'frontend': os.environ['DEBUG'] = 'bad'
else: atexit.register = register
for _ in range(2):
    try: importlib.import_module('polygrad')
    except (ValueError, RuntimeError) as error:
        assert ('invalid literal' if failure == 'frontend' else 'shutdown registration failed') in str(error)
    else: raise AssertionError('failed initialization was accepted')
    assert not live, ('failed import leaked contexts', live)
os.environ['DEBUG'] = '0'
atexit.register = original_register
import polygrad
from polygrad import Tensor, GlobalCounters
from polygrad.helpers import GlobalCounters as HelperCounters
assert len(live) == 1 and polygrad._default_ctx in live
assert GlobalCounters is HelperCounters
x = Tensor([2., 3.], device='CPU')
assert x._ctx == polygrad._default_ctx
assert (x * x).numpy().tolist() == [4., 9.]
assert GlobalCounters.kernel_count > 0
with polygrad.create(device='cpu') as rt:
    assert len(live) == 2 and rt._ctx != x._ctx
assert len(live) == 1
polygrad._dispose_default_ctx()
polygrad._dispose_default_ctx()
assert not live
'''
    env = {**os.environ, 'POLY_LIB': str(Path(_ffi._lib._name).resolve()), 'POLY_DEBUG': '0'}
    # POLY_DEBUG overrides DEBUG in helpers; leave DEBUG available to fail the import.
    env.pop('POLY_DEBUG')
    result = subprocess.run([sys.executable, '-c', code, failure], env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('python_name,js_name,core_name', [
    ('sigmoid', 'sigmoid', 'sigmoid'), ('abs', 'abs', 'abs'), ('sign', 'sign', 'sign'),
    ('round', 'round', 'round'), ('relu', 'relu', 'relu'), ('ceil', 'ceil', 'ceil'),
    ('floor', 'floor', 'floor'), ('mish', 'mish', 'mish'), ('hardswish', 'hardswish', 'hardswish'),
    ('isnan', 'isnan', 'isnan'), ('isinf', 'isinf', 'isinf_flags'), ('silu', 'silu', 'silu'),
    ('elu', 'elu', 'elu_tensor'), ('softplus', 'softplus', 'softplus_tensor'),
    ('leaky_relu', 'leakyRelu', 'leaky_relu_tensor'), ('hardsigmoid', 'hardsigmoid', 'hardsigmoid'),
    ('clamp', 'clamp', 'clamp'), ('logaddexp', 'logaddexp', 'logaddexp'),
    ('square', 'square', 'square'), ('rsqrt', 'rsqrt', 'rsqrt'), ('relu6', 'relu6', 'relu6'),
    ('logical_not', 'logicalNot', 'logical_not'), ('__eq__', 'eq', 'eq'),
    ('__ge__', 'ge', 'ge'), ('__le__', 'le', 'le'), ('__neg__', 'neg', 'neg'),
    ('triu', 'triu', 'triu_tensor'), ('tril', 'tril', 'tril_tensor'), ('repeat', 'repeat', 'repeat'),
    ('repeat_interleave', 'repeatInterleave', 'repeat_interleave'),
    ('layernorm', 'layernorm', 'layernorm_axes_apply'),
    ('var', 'var', 'var_axes'),
    ('erf', 'erf', 'erf'), ('erfc', 'erfc', 'erfc'), ('erfinv', 'erfinv', 'erfinv'),
    ('ndtri', 'ndtri', 'ndtri'), ('digamma', 'digamma', 'digamma'), ('lgamma', 'lgamma', 'lgamma'),
    ('log_ndtr', 'logNdtr', 'log_ndtr'),
    ('newton_schulz', 'newtonSchulz', 'newton_schulz'), ('svd', 'svd', 'svd'),
    ('eigh', 'eigh', 'eigh'), ('pinv', 'pinv', 'pinv'), ('pinv', 'pinv', 'pinv_rcond'),
    ('lstsq', 'lstsq', 'lstsq_rcond'),
    ('svdvals', 'svdvals', 'svdvals'), ('eigvalsh', 'eigvalsh', 'eigvalsh'),
    ('lu', 'lu', 'lu'), ('det', 'det', 'det'), ('slogdet', 'slogdet', 'slogdet'),
    ('inv', 'inv', 'inv'), ('matrix_rank', 'matrixRank', 'matrix_rank'), ('cond', 'cond', 'cond'),
    ('vector_norm', 'vectorNorm', 'vector_norm'), ('matrix_norm', 'matrixNorm', 'matrix_norm'),
])
def test_composite_frontends_delegate_to_core(python_name, js_name, core_name):
    # Reviewed ownership inventory, not a ban on host argument normalization.
    import textwrap
    source = textwrap.dedent(inspect.getsource(getattr(Tensor, python_name)))
    calls = [n.func for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    assert any(isinstance(n, ast.Attribute) and n.attr == 'poly_tensor_' + core_name for n in calls)
    forbidden = {'add', 'sub', 'mul', 'div', 'where', 'exp', 'log', 'relu', 'mean', 'expand'}
    assert not any(isinstance(n, ast.Attribute) and n.attr in forbidden for n in calls)
    js = Path(__file__).resolve().parents[2] / 'js/src/tensor.js'
    if not js.exists(): pytest.skip('source ownership check requires repository JS sources')
    body = re.search(r'^    ' + re.escape(js_name) + r'\([^\n]*\) \{\n(.*?)^    \}', js.read_text(), re.M | re.S)
    assert body and 'poly_tensor_' + core_name in body.group(1)
    assert not re.search(r'\.(?:' + '|'.join(forbidden) + r')\(', body.group(1))


def test_generated_abi_covers_arrays_and_owned_tensor_pairs():
    from polygrad import _generated_ffi
    names = set(re.findall(r'lib\.(poly_\w+)\.argtypes', inspect.getsource(_generated_ffi)))
    expected = {
        'shrink', 'pad_mode', 'pad_value_bool', 'pad_value_int', 'pad_value_float',
        'pool', 'avg_pool2d', 'max_pool2d', 'batchnorm', 'layernorm_axes_apply',
        'sort', 'topk', 'cummax', 'cummin', 'qr_ex', 'lstm_cell', 'batchnorm_stats',
        'newton_schulz', 'svd', 'qr_stable', 'eigh', 'pinv', 'pinv_rcond', 'lstsq_rcond',
        'lu', 'slogdet', 'vector_norm',
    }
    assert {'poly_tensor_' + name for name in expected} <= names


def test_generated_abi_has_no_handwritten_signature_duplicates():
    from polygrad import _generated_ffi
    generated = inspect.getsource(_generated_ffi)
    names = set(re.findall(r'lib\.(poly_\w+)\.argtypes', generated))
    manual = inspect.getsource(_ffi)
    assert not names.intersection(re.findall(r'lib\.(poly_\w+)\.(?:argtypes|restype)', manual))
    # Exercise declaration loops too: textual checks miss getattr-based copies.
    writes = set()

    class Function:
        def __init__(self, name):
            self.name = name

        def __setattr__(self, field, value):
            if field in ('argtypes', 'restype') and self.name in names:
                key = (self.name, field)
                assert key not in writes, f'duplicate generated declaration: {key}'
                writes.add(key)
            object.__setattr__(self, field, value)

    class Library:
        def __getattr__(self, name):
            value = Function(name)
            setattr(self, name, value)
            return value

    _ffi._declare_signatures(Library())
    for name in names:
        assert getattr(_ffi._lib, name).argtypes is not None
    root = Path(__file__).resolve().parents[2]
    if (root / 'js/napi_api.c').exists():
        native = (root / 'js/napi_api.c').read_text(encoding='utf-8')
        wasm = (root / 'js/src/core/wasm_common.js').read_text(encoding='utf-8')
        assert not names.intersection(re.findall(r'napi_(poly_\w+)\s*\(', native))
        assert not names.intersection(re.findall(r'^    (poly_\w+):', wasm, re.M))


def test_header_changes_invalidate_native_artifacts():
    root = Path(__file__).resolve().parents[2]
    if not (root / 'Makefile').exists():
        pytest.skip('build dependency check requires repository sources')
    result = subprocess.run(
        ['make', '-n', '-W', 'src/tensor.h', 'build/libpolygrad.so', 'build/polygrad_test'],
        cwd=root, capture_output=True, text=True, encoding='utf-8', check=True)
    soname = f'libpolygrad.so.{_ffi.POLYGRAD_ABI_VERSION}'
    for target in (f'build/{soname}', 'build/polygrad_test'):
        assert '-o ' + target + ' ' in result.stdout
    assert f'ln -sf {soname} build/libpolygrad.so' in result.stdout.splitlines()


def test_c_graph_diagnostic_includes_dependencies_once():
    import ctypes
    from polygrad import Runtime
    lib = _ffi._lib
    lib.poly_uop_graph_str.argtypes = [ctypes.c_void_p]
    lib.poly_uop_graph_str.restype = ctypes.c_void_p
    free = ctypes.CDLL(None).free
    free.argtypes = [ctypes.c_void_p]
    with Runtime(device='INTERP') as rt:
        x = rt.Tensor([1.0, 2.0])
        result = x + x
        ptr = lib.poly_uop_graph_str(result.uop.raw)
        assert ptr
        try:
            text = ctypes.string_at(ptr).decode('utf-8')
            assert len(text.splitlines()) > 1
            assert text.count('UOp(ADD,') == 1
            assert 'UOp(BUFFER,' in text
        finally:
            free(ptr)


def test_autograd_discovery_is_core_owned():
    targets = inspect.getsource(Tensor._live_grad_targets)
    custom = inspect.getsource(Tensor._custom_grad_records_for)
    assert 'poly_tensor_gradient_target' in targets and 'poly_uop_reachable' not in targets
    assert 'poly_uop_custom_gradient_outputs' in custom and 'while stack' not in custom


def test_gguf_annotations_are_deferred_for_python39():
    from polygrad.llm.gguf import gguf_load
    assert isinstance(gguf_load.__annotations__['fn'], str)


@pytest.mark.parametrize('env,code,expected', [
    ({'DEV': 'iNtErP'}, 'print(Tensor([1.]).device)', 'INTERP'),
    ({'DEV': 'INTERP', 'POLY_DEV': 'CPU'}, 'print(Tensor([1.]).device)', 'CPU'),
    ({'DEV': 'CPU', 'POLY_DEV': 'INTERP'}, 'print(Tensor([1.]).device)', 'INTERP'),
    ({'POLY_DEV': 'CPU:X86'}, 'print(Tensor([1.]).device)', 'X86'),
    ({'DEV': 'INTERP', 'POLY_DEV': 'CPU'},
     "from polygrad.helpers import DEV\nwith Context(DEV='INTERP'): print(Tensor([1.]).device)\nprint(Tensor([1.]).device)", 'INTERP\nCPU'),
    ({'POLY_DEV': 'INTERP'}, "with Runtime(device='CPU') as rt: print(rt.Tensor.ones(1).device)", 'CPU'),
    ({'POLY_DEV': 'INTERP'}, "with Runtime(device='CPU') as rt: print(rt.Tensor([1.], device=None).device)", 'CPU'),
    ({'POLY_DEV': 'CPU;CUDA'}, "print(Tensor([1.], device='CPU').device)", 'CPU'),
    ({'DEBUG': '4', 'POLY_DEBUG': '0'}, 'from polygrad.helpers import DEBUG\nprint(int(DEBUG.value))', '0'),
])
def test_environment_precedence(env, code, expected):
    result = _environment_probe(env, code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def _environment_probe(env, code):
    child_env = dict(os.environ)
    for key in ('DEV', 'POLY_DEV', 'DEBUG', 'POLY_DEBUG'):
        child_env.pop(key, None)
    child_env.update(POLY_LIB=str(_ffi._lib._name), PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    child_env.update(env)
    return subprocess.run([sys.executable, '-c', 'from polygrad import Tensor, Context, Runtime\n' + code],
                          env=child_env, text=True, capture_output=True, timeout=30)


@pytest.mark.parametrize('target', ['CUDA:0', 'CUDA:1', 'CPU;CUDA', 'CPU:CUDA', 'CPU:X86:arch', 'NV+CUDA'])
def test_environment_rejects_unsupported_target(target):
    result = _environment_probe({'POLY_DEV': target}, 'print(Tensor([1.]).device)')
    assert result.returncode != 0
    assert 'Unsupported' in result.stderr and target in result.stderr


def test_environment_invalid_library_does_not_fall_back(tmp_path):
    missing = str(tmp_path / 'missing.so')
    result = _environment_probe({'POLY_LIB': missing}, 'print(Tensor([1.]).device)')
    assert result.returncode != 0
    assert 'POLY_LIB' in result.stderr and missing in result.stderr


@pytest.mark.parametrize('device', ['INTERP', 'CPU', 'X86'])
@pytest.mark.parametrize('separate', [
    pytest.param(False, marks=pytest.mark.xfail(
        run=False, strict=True, reason='Concurrent use of one runtime is unresolved; --runxfail executes the isolated crash probe')),
    True,
])
def test_python_thread_contexts(device, separate):
    result = _environment_probe({'POLY_DEV': device, 'SEPARATE': str(int(separate))}, '''
import concurrent.futures
import resource
import threading
import os
import polygrad
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
barrier = threading.Barrier(8)
def compute(i):
    runtime = polygrad.create(device=os.environ['POLY_DEV']) if os.environ['SEPARATE'] == '1' else None
    constructor = runtime.Tensor if runtime else Tensor
    try:
        barrier.wait()
        for j in range(20):
            values = [float(i + j)] * (j + 1)
            x = constructor(values)
            assert (x * 2 + 1).numpy().tolist() == [v * 2 + 1 for v in values]
    finally:
        if runtime: runtime.dispose()
    return i
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    assert list(pool.map(compute, range(8))) == list(range(8))
print('shared context survived')
''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'shared context survived' in result.stdout


def test_native_calls_do_not_use_python_dispatch():
    import ctypes
    for name in ('poly_tensor_uop', 'poly_tensor_release', 'poly_tensor_alu2', 'poly_model_call'):
        assert isinstance(getattr(_ffi._lib, name), ctypes._CFuncPtr)


@pytest.mark.parametrize('dim', [2.0, 2.5, np.float32(2.5)])
def test_shape_dimensions_are_integers(dim):
    for factory in (Tensor.ones, Tensor.empty):
        with pytest.raises(RuntimeError, match='shape must be int'):
            factory(2, dim)


@pytest.mark.parametrize('sequence', [tuple, list])
def test_single_device_sequence(sequence):
    from polygrad.device import Device
    x = Tensor([1.0], device=sequence([Device.DEFAULT]))
    assert x.shard(sequence([x.device]), axis=0) is x
    assert x.shard_like(x) is x
    assert x.shard_(sequence([x.device]), axis=0) is x
    with pytest.raises(NotImplementedError, match='multi-device'):
        x.shard(sequence([x.device, x.device]))
    np.testing.assert_array_equal((x + Tensor([2.0])).numpy(), [3.0])


def test_cpu_supported_dtypes_follow_native_capabilities():
    from polygrad.device import Device
    renderer = Device['CPU'].renderer
    native = renderer.supported_dtypes()
    assert dtypes.float32 in native and dtypes.float64 in native
    assert native.isdisjoint(dtypes.fp8s)
    with Context(EMULATED_DTYPES='long'):
        assert dtypes.float64 not in renderer.supported_dtypes()
    assert renderer.supported_dtypes() == native


def test_device_cache_does_not_cache_default_or_strip_disk_path():
    from polygrad.device import Device
    for name in ['CPU', 'INTERP', 'CPU', 'INTERP']:
        with Context(DEV=name):
            assert Device.canonicalize(None) == name
    assert Device.canonicalize('DISK:/tmp/a:0') == 'DISK:/tmp/a:0'
    assert Device.canonicalize('DISK:/tmp/b') == 'DISK:/tmp/b'
    with pytest.raises(ValueError, match='Unsupported'):
        Device.canonicalize('CUDA:2')


def test_environment_model_auto_uses_target_validation():
    result = _environment_probe({'POLY_DEV': 'CPU'}, '''
import os
from polygrad import Model, _ffi
x = Tensor.empty(1)
model = Model.from_tensors(inputs={'x': x}, outputs={'copy': x})
os.environ['POLY_DEV'] = 'CPU:0'
_ffi._lib.poly_ctx_set_preferred_device(x._ctx, 0)
try:
    assert _ffi._lib.poly_model_set_device(model._ptr, 0) == -1
finally:
    model.free()
''')
    assert result.returncode == 0, result.stderr


def test_release015_alu_and_movement_order():
    # The ordering is independent of the C ABI and PGIR enum.
    import ctypes
    op_value = _ffi._lib.poly_op_value
    op_value.argtypes = [ctypes.c_int]
    op_value.restype = ctypes.c_int
    actual = {name: op_value(op) for name, op in _ffi.OPS.items()}
    assert len(set(actual.values())) == len(actual)
    assert {name: actual[name] for name in ('TRUNCDIV', 'TRUNCMOD', 'DIV', 'MOD', 'RECIP')} == {
        'TRUNCDIV': 36, 'TRUNCMOD': 38, 'DIV': 49, 'MOD': 50, 'RECIP': 29}
    for start, names in [(59, 'CONST CONTIGUOUS_BACKWARD DETACH STAGE COPY MSELECT MSTACK'),
                         (67, 'RESHAPE PERMUTE EXPAND PAD MAP REDUCE ALLREDUCE')]:
        assert all(actual[name] == i for i, name in enumerate(names.split(), start))
    assert 'UNSHARD' not in actual
    assert all(actual[name] > 74 for name in 'CUSTOM CUSTOMI INS CONTIGUOUS CUSTOM_FUNCTION FLIP UNIQUE DEVICE'.split())


def test_dtype_has_no_pointer_or_image_subclasses():
    # Tinygrad 2026-07-07 removed PtrDType and 2026-07-08 removed ImageDType;
    # ParamArg and UOp shape carry storage metadata.
    assert not hasattr(dtypes.float, "ptr")
    assert not hasattr(dtypes, "imagef")


@pytest.mark.parametrize('name', ['bool', 'short', 'int', 'long', 'half', 'bfloat16', 'float', 'double'])
def test_tensor_dtype_object_matches_current_uop(name):
    tensor = getattr(Tensor([1, 2]), name)()
    assert tensor.dtype is getattr(dtypes, name)
    assert tensor.dtype is tensor.uop_physical.dtype
    assert tensor.dtype.itemsize == getattr(dtypes, name).itemsize
    assert {tensor.dtype: 'typed'}[getattr(dtypes, name)] == 'typed'
    tensor.realize()
    assert tensor.dtype is tensor.uop_physical.dtype
    np.testing.assert_array_equal(tensor.numpy(), [1, 1] if name == 'bool' else [1, 2])


def test_uop_default_context_factories_match_tensor_owner():
    value = UOp.const(2.0)
    typed = UOp.const(2.0, dtypes.float32)
    variable = UOp.variable('api_extent', 1, 8)
    bound = variable.bind(3)
    assert value.ctx == Tensor(2.0)._ctx
    assert value.dtype is dtypes.weakfloat
    assert typed.dtype is dtypes.float32
    assert value.op_name == 'CONST' and typed.op_name == 'CAST' and typed.src == (value,)
    assert variable.op_name == bound.op_name == 'PARAM'
    assert tuple(s.op_name for s in bound.src) == ('STACK',)
    assert bound.src == variable.src and bound.unbind() == (variable, 3)
    np.testing.assert_equal(Tensor(typed).numpy(), 2.0)


def test_uop_explicit_context_factories_keep_runtime_ownership():
    from polygrad import Runtime
    runtime = Runtime(device='cpu')
    try:
        value = UOp.const(2.0, dtypes.float32, ctx=runtime._ctx)
        variable = UOp.variable('api_runtime_extent', 1, 8, ctx=runtime._ctx)
        tensor = runtime.Tensor(value)
        assert value.ctx == variable.ctx == tensor._ctx == runtime._ctx
        np.testing.assert_equal(tensor.numpy(), 2.0)
    finally:
        runtime.dispose()
    assert value.raw is None and variable.raw is None


def test_uop_const_rejects_a_foreign_explicit_owner():
    from polygrad import Runtime
    runtime = Runtime(device='cpu')
    try:
        value = UOp.const(2.0, dtypes.float32)
        with pytest.raises(ValueError, match='context mismatch'):
            UOp.const(value, dtypes.float32, ctx=runtime._ctx)
        assert UOp.const(value, dtypes.float32, ctx=value.ctx) == value
    finally:
        runtime.dispose()


@pytest.mark.parametrize('dtype', dtypes.all + dtypes.weaks)
def test_tensor_dtype_queries_match_pinned_metadata(dtype):
    tensor = Tensor(0, dtype=dtype)
    assert tensor.is_floating_point() is dtypes.is_float(dtype)
    if dtype in dtypes.weaks:
        with pytest.raises(RuntimeError, match='element_size requires a concrete dtype'):
            tensor.element_size()
    else:
        assert tensor.element_size() == dtype.itemsize


def test_dtype_is_scalar_only_like_current_tinygrad():
    # Tinygrad 2026-07-12 removed dtype.vec; UOp shape carries lane width.
    assert not hasattr(dtypes.float, "vec")


def test_top_level_public_exports_are_defining_module_objects():
    # Pinned tinygrad/__init__.py re-exports these exact objects rather than
    # defining wrappers or alternate compatibility implementations.
    assert Context is HelperContext
    assert UOp is OpsUOp
    assert fetch is helper_fetch
    assert getenv is helper_getenv
    assert getenv("POLYGRAD_MISSING_EXPORT_TEST", 17) == 17


def test_temp_path_matches_pinned_helper_without_creating_files(tmp_path, monkeypatch):
    import getpass
    import tempfile
    from polygrad.helpers import temp

    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    assert temp('nested/artifact.bin') == (tmp_path / 'nested/artifact.bin').as_posix()
    assert temp('artifact.bin', append_user=True) == (tmp_path / f'artifact.bin.{getpass.getuser()}').as_posix()
    assert temp('/absolute/artifact.bin') == '/absolute/artifact.bin'
    assert list(tmp_path.iterdir()) == []


def test_mv_address_matches_writable_view_offsets_and_rejections():
    import ctypes
    from polygrad.helpers import mv_address, to_mv

    storage = bytearray(range(16))
    view = memoryview(storage)
    address = mv_address(view)
    assert address == ctypes.addressof(ctypes.c_char.from_buffer(storage))
    assert mv_address(view[4:]) == address + 4
    assert mv_address(view.cast('I')[1:]) == address + 4
    to_mv(address + 4, 1)[0] = 99
    assert storage[4] == 99
    for invalid in (memoryview(b'abc'), view[::2]):
        with pytest.raises(TypeError):
            mv_address(invalid)
    with pytest.raises(ValueError):
        mv_address(view[:0])


def test_ffi_dtype_layout_is_the_current_scalar_c_abi():
    # src/polygrad.h:PolyDType has no vector/pointer fields. Passing the old
    # larger structure by value would use a different libffi calling layout.
    import ctypes
    assert _ffi.PolyDType._fields_ == [
        ('priority', ctypes.c_int8), ('bitsize', ctypes.c_uint16),
        ('name', ctypes.c_char_p), ('fmt', ctypes.c_char),
    ]


def test_symbolic_proof_harness_layout_matches_c(tmp_path):
    import ctypes
    import runpy
    import shlex

    root = Path(__file__).resolve().parents[2]
    harness = runpy.run_path(str(root / 'test/external/fuzz_symbolic_z3.py'))
    expected, statements = {}, []
    layouts = {name: harness[name] for name in ('PolyDType', 'PolyArg', 'PolyParamArg', 'PolyUOp', 'PolyBigInt')}
    layouts['PolyCtxStats'] = _ffi.PolyCtxStats
    for name, layout in layouts.items():
        expected[name] = ctypes.sizeof(layout)
        statements.append(f'printf("{name} %zu\\n", sizeof({name}));')
        for field, _ in layout._fields_:
            c_field = 'i' if name == 'PolyArg' and field == 'value' else field
            key = f'{name}.{field}'
            expected[key] = getattr(layout, field).offset
            statements.append(f'printf("{key} %zu\\n", offsetof({name}, {c_field}));')
    source = tmp_path / 'layout.c'
    source.write_text('#include <stddef.h>\n#include <stdio.h>\n#include "polygrad.h"\nint main(void) {\n' +
                      '\n'.join(statements) + '\n}\n', encoding='utf-8')
    binary = tmp_path / 'layout'
    subprocess.run([*shlex.split(os.environ.get('CC', 'cc')), '-std=c11', '-Isrc',
                    str(source), '-o', str(binary)], cwd=root, check=True, capture_output=True)
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert dict((key, int(value)) for key, value in (line.split() for line in result.stdout.splitlines())) == expected
    assert harness['load_lib']().poly_abi_version() == _ffi._lib.poly_abi_version()


def test_tinygrad_dtype_aliases():
    import polygrad as tinygrad
    dt = tinygrad.dtypes
    for series, widths in (('int', (8, 16, 32, 64)), ('uint', (8, 16, 32, 64)),
                           ('float', (16, 32, 64)), ('bfloat', (16,))):
        for bits in widths:
            name = ('bf' if series == 'bfloat' else series[0]) + str(bits)
            dtype = getattr(dt, name)
            assert dtype is getattr(dt, series + str(bits))
            assert dtype.name == name and repr(dtype) == f'dtypes.{name}'
            t = tinygrad.Tensor([1, 2], dtype=name)
            assert t.dtype is t.uop.dtype is dtype
            assert t.numpy().tolist() == [1, 2]
    assert dt.wints == dt.ints + (dt.weakint,)


def test_tinygrad_scalar_storage():
    from polygrad.dtype import bitcast, truncate
    for dtype in dtypes.fp8s:
        for i in range(256):
            value = bitcast(i, dtypes.u8, dtype)
            if np.isfinite(value):
                assert bitcast(value, dtype, dtypes.u8) == i
                assert truncate[dtype](value) == value
    assert bitcast(1., dtypes.bf16, dtypes.u16) == 0x3f80
    assert bitcast(0x8000, dtypes.u16, dtypes.bf16).hex() == (-0.).hex()
    assert truncate[dtypes.f16](1.0004882812500002) == 1.0009765625
    assert truncate[dtypes.i8](127 + 1) == -128


def test_can_lossless_cast_exposes_existing_core_dtype_rules():
    from polygrad.dtype import can_lossless_cast

    for source, dest, expected in (
        (dtypes.int8, dtypes.uint64, False), (dtypes.int32, dtypes.uint32, False),
        (dtypes.uint8, dtypes.int16, True), (dtypes.uint32, dtypes.int64, True),
        (dtypes.int32, dtypes.float, False), (dtypes.int64, dtypes.double, False),
        (dtypes.int8, dtypes.half, True), (dtypes.int8, dtypes.bfloat16, True),
        (dtypes.int64, dtypes.weakint, True), (dtypes.weakfloat, dtypes.float, False),
        (dtypes.bool, dtypes.int8, True), (dtypes.float, dtypes.float, True),
    ):
        assert can_lossless_cast(source, dest) is expected


def test_uop_resolve_simplifies_before_using_bounds():
    # Pinned tinygrad/uop/ops.py:50-54 rewrites first, then returns a proven
    # boolean only when simplified vmin/vmax agree.
    v = Variable('resolve_v', 0, 5).uop
    self_equal = v.eq(v)
    assert self_equal.op_name == 'CMPEQ'
    assert tuple(src.raw for src in self_equal.src) == (v.raw, v.raw)
    assert v.ne(v).raw == self_equal.logical_not().raw
    assert resolve(True, False) is True
    assert resolve(v.lt(10), False) is True
    assert resolve(v.lt(0), True) is False
    assert resolve(v.lt(3), True) is True
    assert resolve(v.lt(3), False) is False
    assert resolve(self_equal, False) is True
    assert resolve((v * 0).eq(0), False) is True
    with pytest.raises(AssertionError, match='must be bool'):
        resolve(v)


def test_uop_literals_and_binary_promotion_match_current_tinygrad():
    ctx = Variable('literal_ctx', 0, 4)._ctx
    integer = UOp.const(1, ctx=ctx)
    floating = UOp.const(1.0, ctx=ctx)
    value = UOp.variable('literal_float', 0, 4, dtype=dtypes.float32, param=True, ctx=ctx)
    out = value + 1

    assert integer.dtype is dtypes.weakint
    assert floating.dtype is dtypes.weakfloat
    assert out.dtype is dtypes.float32
    assert out.src[1].dtype is dtypes.weakfloat
    assert UOp.const(True, ctx=ctx).dtype is dtypes.bool
    assert UOp.const(1, dtypes.float32, ctx=ctx).dtype is dtypes.float32
    assert UOp.const(1.75, dtypes.int32, ctx=ctx).dtype is dtypes.int32
    assert UOp.const(2, dtypes.bool, ctx=ctx).dtype is dtypes.bool


@pytest.mark.parametrize('value', [2.0**63, -2.0**64, 2.0**100, sys.float_info.max])
def test_uop_float_to_integer_preserves_wide_constant(value):
    # Both routes must intern the same exact Python-int value, not wrap to int64.
    actual = UOp.const(value, dtypes.weakint)
    expected = UOp.const(int(value))
    assert actual == expected
    assert actual.op_name == 'CONST' and actual.src == ()


def test_uop_contiguous_folds_device_free_value_like_current_tinygrad():
    # Tinygrad 2026-08-22/a9069c177a9d mixin/elementwise.py:55-61 returns a
    # device-free UOp unchanged because it has no storage to materialize.
    ctx = Variable('contiguous_uop_ctx', 0, 1)._ctx
    value = UOp.const(1.0, dtypes.float32, ctx=ctx)
    assert value.contiguous().raw == value.raw


def test_tensor_module_cast_is_typing_cast_identity():
    # Pinned tinygrad/tensor.py:5 imports this public name from typing; it is
    # not a Tensor CAST operation.
    from polygrad.tensor import cast

    value = [1, 2]
    assert cast(list[int], value) is value


def test_training_is_shared_context_var_and_restores_state():
    from polygrad import TRAINING as exported_training
    assert exported_training is TRAINING
    events = []

    @Context(TRAINING=1)
    def decorated(value):
        events.append(("decorated", TRAINING.value))
        return value + 1

    assert decorated(4) == 5
    assert TRAINING.value == 0
    with Context(TRAINING=0) as entered:
        assert entered is None
        events.append(("outer", TRAINING.value))
        with Context(TRAINING=1):
            events.append(("inner", TRAINING.value))
        events.append(("restored_outer", TRAINING.value))
    assert TRAINING.value == 0
    with pytest.raises(RuntimeError, match="probe"):
        with Context(TRAINING=1):
            raise RuntimeError("probe")
    assert TRAINING.value == 0
    assert events == [
        ("decorated", 1),
        ("outer", 0),
        ("inner", 1),
        ("restored_outer", 0),
    ]


def test_top_level_tinyjit_alias_uses_existing_jit():
    assert TinyJit is Jit
    assert TinyJit.__name__ == "TinyJit"

    from polygrad.engine.jit import JitError as EngineJitError
    from polygrad.engine.jit import TinyJit as EngineTinyJit

    assert EngineTinyJit is TinyJit
    assert EngineJitError.__name__ == "JitError"

    @TinyJit
    def add_one(x):
        return (x + 1).realize()

    x = Tensor([1.0]).realize()
    assert add_one(x).item() == 2.0
    x.copy_from([2.0])
    assert add_one(x).item() == 3.0
    x.copy_from([3.0])
    assert add_one(x).item() == 4.0
    assert add_one.cnt == 3


def test_tinyjit_rejects_nested_capture_and_recovers_context():
    x = Tensor([1.0, 2.0, 3.0]).realize()
    recurse = False

    @TinyJit
    def nested(value):
        nonlocal recurse
        if recurse:
            recurse = False
            return nested(value)
        return (value + 1).realize()

    nested(x)
    recurse = True
    with pytest.raises(RuntimeError, match='having TinyJit inside another TinyJit'):
        nested(x)

    @TinyJit
    def other(value):
        return (value * 2).realize()

    other(x)
    np.testing.assert_array_equal(other(x).numpy(), [2.0, 4.0, 6.0])


def test_top_level_nn_and_global_counters_match_tinygrad_surface():
    assert not hasattr(nn, "SGD")
    assert nn.optim.SGD is SGD
    # Pinned Tensor.arange is device-free and realize() is a no-op. Use the
    # host-backed path to exercise one real CPU call and its counters.
    x = Tensor(np.arange(8, dtype=np.float32)).realize(do_update_stats=False)
    before_mem = GlobalCounters.mem_used
    GlobalCounters.reset()
    assert GlobalCounters.global_ops == 0
    assert GlobalCounters.global_mem == 0
    assert GlobalCounters.time_sum_s == 0.0
    assert GlobalCounters.kernel_count == 0
    assert GlobalCounters.mem_used == before_mem

    (x + 1).realize()
    assert GlobalCounters.global_ops == 8
    assert GlobalCounters.global_mem == 64
    assert GlobalCounters.kernel_count == 1
    assert GlobalCounters.time_sum_s >= 0.0
    assert sum(GlobalCounters.mem_used_per_device.values()) == GlobalCounters.mem_used


def test_global_counters_count_tinyjit_capture_and_replay_once():
    # TinyJit rejects pinned device-free arange inputs as non-buffer values.
    x = Tensor(np.arange(8, dtype=np.float32)).realize(do_update_stats=False)

    @TinyJit
    def add_one(value):
        return (value + 1).realize()

    add_one(x)  # warmup
    GlobalCounters.reset()
    add_one(x)  # capture execution
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        8, 64, 1,
    )

    GlobalCounters.reset()
    add_one(x)  # compiled replay
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        8, 64, 1,
    )


def test_tinyjit_symbolic_input_view_replays_current_binding():
    # tinygrad engine/jit.py:_prepare_jit_inputs unbinds the complete input
    # view, not only its shape. HLB fetch_batches changes this slice offset.
    source = Tensor.arange(12, dtype=dtypes.float32).reshape(6, 2).clone().realize()
    batch_index = Variable('i', 0, 4)

    @TinyJit
    def add_hundred(batch):
        return (batch + 100).contiguous()

    values = []
    for start in (0, 2, 4, 2):
        batch = source[batch_index.bind(start):batch_index.bind(start)+2]
        seen, stack, bind_count = set(), [batch.uop_logical], 0
        while stack:
            uop = stack.pop()
            if uop is None or uop in seen:
                continue
            seen.add(uop)
            bind_count += uop.is_bound_var
            stack.extend(uop.src)
        assert batch.uop_logical.op_name == 'SHRINK'
        assert bind_count == 1
        values.append(add_hundred(batch).numpy().copy())

    np.testing.assert_array_equal(values[0], [[100, 101], [102, 103]])
    np.testing.assert_array_equal(values[1], [[104, 105], [106, 107]])
    np.testing.assert_array_equal(values[2], [[108, 109], [110, 111]])
    np.testing.assert_array_equal(values[3], values[1])
    assert add_hundred.cnt == 4
    assert add_hundred.captured


def test_tinyjit_contiguous_symbolic_slice_materializes_current_binding():
    # A bound sample is not the constant offset required by UOp.contiguous_view.
    source = Tensor([[1, 4, 7, 0, 0, 0, 0, 0]], dtype=dtypes.int32).realize()
    position = Variable('jit_contiguous_position', 0, 7)

    @TinyJit
    def add_one(value, pos):
        return (value + 1).realize()

    for start, expected in ((0, 2), (1, 5), (2, 8), (3, 1)):
        pos = position.bind(start)
        value = source[:, pos:pos + 1].contiguous().realize()
        assert value.uop_physical.op_name == 'RESHAPE'
        assert value.uop_physical.src[0].op_name == 'BUFFER'
        assert add_one(value, pos).item() == expected


def test_only_c_backed_transformer_is_packaged():
    from polygrad import Model, models
    from polygrad.llm.model import Transformer

    assert issubclass(models.Transformer, Model)
    assert models.Transformer.__module__ == 'polygrad.models.transformer'
    assert Transformer is models.Transformer


@pytest.mark.parametrize('chunk', [1, 3])
def test_c_transformer_cached_generation_matches_pinned(chunk, tmp_path):
    import json
    import shlex
    from polygrad import Runtime
    from polygrad.llm.model import Transformer

    config = dict(num_blocks=1, dim=8, hidden_dim=12, n_heads=2,
        n_kv_heads=1, norm_eps=1e-5, vocab_size=11, head_dim=4, rope_theta=10000,
        rope_dim=4, v_head_dim=4, max_context=8)
    root = Path(__file__).resolve().parents[2]
    weights_path = tmp_path / 'weights.npz'
    # Run the unmodified reference, not another Polygrad decoder. Its cache is
    # FP16 while the C builder uses FP32; this fixture compares greedy tokens,
    # not bitwise logits or stochastic draws across different RNG owners.
    script = '''
import json, sys
from itertools import islice
import numpy as np
from tinygrad import Tensor
from tinygrad.llm.model import Transformer, TransformerConfig
from tinygrad.nn.state import get_state_dict
model = Transformer(TransformerConfig(**json.loads(sys.argv[1])))
weights = {}
for name, tensor in get_state_dict(model).items():
    values = ((np.arange(np.prod(tensor.shape)) * 7 + sum(name.encode())) % 23 - 11) * .017
    weights[name] = (values + (tensor.ndim == 1)).astype(np.float32).reshape(tensor.shape)
    tensor.assign(Tensor(weights[name])).realize()
np.savez(sys.argv[2], **weights)
print(json.dumps(list(islice(model.generate([1, 4, 7], chunk_size=int(sys.argv[3])), 3))))
'''
    python = shlex.split(os.environ.get('PARITY_PY', str(root / 'references/.venv-tinygrad-py311/bin/python')))
    env = {k: v for k, v in os.environ.items() if k not in ('DEV', 'POLY_DEV', 'DEBUG', 'POLY_DEBUG')}
    env.update(PYTHONPATH=str(root / 'references/tinygrad_latest'), DEV='CPU', DEBUG='0')
    result = subprocess.run([*python, '-c', script, json.dumps(config), str(weights_path), str(chunk)],
                            env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    expected = json.loads(result.stdout)
    names = {'token_embd': 'model.embed_tokens', 'output_norm': 'model.norm', 'output': 'lm_head'}
    names.update({'blk.0.' + key: 'model.layers.0.' + value for key, value in {
        'attn_norm': 'input_layernorm', 'ffn_norm': 'post_attention_layernorm',
        'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj',
        'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj',
        'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj',
    }.items()})
    with Runtime(device='CPU') as rt:
        model = Transformer(dict(hidden_size=config['dim'], intermediate_size=config['hidden_dim'],
            num_attention_heads=config['n_heads'], num_key_value_heads=config['n_kv_heads'],
            num_hidden_layers=config['num_blocks'], rms_norm_eps=config['norm_eps'],
            vocab_size=config['vocab_size'], rope_theta=config['rope_theta'],
            cache_capacity=config['max_context'], prefill_chunk_size=chunk), runtime=rt)
        try:
            with np.load(weights_path) as weights:
                assert set(weights.files) == {name + '.weight' for name in names}
                for name, destination in names.items():
                    model.write_buffer(destination + '.weight', weights[name + '.weight'])
            assert list(model.generate(np.array([1, 4, 7], np.int32), max_tokens=3)) == expected
            assert expected == [6, 5, 4]
        finally:
            model.dispose()


def test_tinyjit_movement_view_replays_against_new_base():
    # tinygrad engine/jit.py:_prepare_jit_inputs keeps the movement UOp in the
    # input signature/function graph while parameterizing its recursive base.
    @TinyJit
    def add_one(value):
        return (value + 1).realize()

    first = Tensor([1, 2, 3, 4], dtype=dtypes.float32).shrink(((1, 3),))
    np.testing.assert_array_equal(add_one(first).numpy(), [3, 4])
    assert first.uop_physical.op_name == 'SHRINK'
    np.testing.assert_array_equal(add_one(first).numpy(), [3, 4])
    assert first.uop_physical.op_name == 'SHRINK'

    second = Tensor([10, 20, 30, 40], dtype=dtypes.float32).shrink(((1, 3),))
    np.testing.assert_array_equal(add_one(second).numpy(), [21, 31])


def test_bound_view_executes_and_counts_runtime_extent():
    # A host-backed input is deviceful; pinned pure arange remains lazy and
    # executes no bound-view kernel.
    x = Tensor(np.arange(8, dtype=np.float32)).realize(do_update_stats=False)
    n = Variable('n', 1, 8)
    out = x[:n.bind(4)] + 1

    GlobalCounters.reset()
    out.realize()
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        4, 32, 1,
    )


def test_pure_view_realize_is_zero_call():
    x = Tensor.arange(8, dtype='float32').realize(do_update_stats=False)
    source_root = x.uop.raw
    out = x.reshape(2, 4).permute(1, 0)

    GlobalCounters.reset()
    out.realize()
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        0, 0, 0,
    )
    np.testing.assert_array_equal(
        out.numpy(),
        np.array([[0, 4], [1, 5], [2, 6], [3, 7]], dtype=np.float32),
    )
    assert x.uop.raw == source_root


@pytest.mark.parametrize('device', ['CPU', 'INTERP', 'CUDA'])
def test_tinyjit_repeated_scalar_readback_preserves_replay(device):
    from polygrad import Runtime
    from polygrad.device import Device

    if device == 'CUDA':
        assert Device.cuda_available(), 'required CUDA backend is unavailable in the selected library'
    with Runtime(device=device) as rt:
        x = rt.Tensor([1.0, 2.0, 3.0]).realize()
        step = TinyJit(lambda value: (value * 2 + 1).sum().realize())
        try:
            for i in range(32):
                x.copy_from(np.array([i, i + 1, i + 2], dtype=np.float32))
                out = step(x)
                root = out.uop.raw
                assert out.item() == 6 * i + 9
                assert out.item() == 6 * i + 9
                assert out.uop.raw == root
        finally:
            step.reset()


@pytest.mark.parametrize('device', ['CPU', 'INTERP', 'CUDA'])
@pytest.mark.parametrize('last_view', [False, True])
def test_tinyjit_readback_reclaims_dropped_storage(device, last_view):
    from polygrad import Runtime
    from polygrad.device import Device

    if device == 'CUDA':
        assert Device.cuda_available(), 'required CUDA backend is unavailable in the selected library'
    with Runtime(device=device) as rt:
        x = rt.Tensor([3.0]).realize()
        step = TinyJit(lambda value: (value + 1).realize())
        try:
            for _ in range(5):
                assert step(x).item() == 4
            rt.collect()
            baseline = rt.stats()['mem_used']
            large = rt.Tensor.ones(1 << 20).contiguous().realize()
            assert rt.stats()['mem_used'] >= baseline + (1 << 22)
            if last_view:
                view = large[:1].realize()
            large.dispose()
            if last_view:
                rt.collect()
                assert rt.stats()['mem_used'] >= baseline + (1 << 22)
                view.dispose()
            assert step(x).item() == 4
            assert rt.stats()['mem_used'] <= baseline
        finally:
            step.reset()


def test_realized_contiguous_and_readback_reuse_current_buffer_identity():
    # Host-backed input makes the ADD deviceful in pinned tinygrad. A pure
    # arange+1 root is device-free and realize() is intentionally a no-op.
    source = (Tensor(np.arange(8, dtype=np.float32)) + 1).preserve_logical().realize()
    source_current = source.uop.raw
    source_logical = source.uop_logical.raw
    assert source.uop_logical.op_name == 'ADD'
    assert source.uop.has_buffer_identity()

    out = source.contiguous()
    assert out is source
    assert out.uop_logical.raw == source_logical
    assert out.uop_physical is not None
    assert out.uop.raw == source_current
    assert out.uop_physical.raw == source_current
    assert source.uop_logical.raw == source_logical

    GlobalCounters.reset()
    out.realize()
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        0, 0, 0,
    )
    GlobalCounters.reset()
    np.testing.assert_array_equal(out.numpy(), np.arange(1, 9, dtype=np.float32))
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        0, 0, 0,
    )

    reshaped = source.reshape(2, 4)
    assert reshaped.uop.has_buffer_identity()
    GlobalCounters.reset()
    np.testing.assert_array_equal(
        reshaped.numpy(), np.arange(1, 9, dtype=np.float32).reshape(2, 4),
    )
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        0, 0, 0,
    )

    sliced = source[2:6]
    sliced_current = sliced.uop.raw
    assert sliced.uop.op_name == 'SHRINK'
    assert not sliced.uop.has_buffer_identity()
    sliced.realize()
    # Pinned Tensor.realize keeps a pure SHRINK(BUFFER) view unchanged:
    # tensor.py:214-219 filters only roots without buffer identity, while
    # callify.py:169-181 maps a realized movement view back to that view.
    assert sliced.uop.raw == sliced_current
    assert sliced.uop.op_name == 'SHRINK'
    assert not sliced.uop.has_buffer_identity()
    GlobalCounters.reset()
    np.testing.assert_array_equal(sliced.numpy(), np.arange(3, 7, dtype=np.float32))
    assert (GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.kernel_count) == (
        0, 0, 0,
    )

    permuted = source.reshape(2, 4).permute(1, 0)
    GlobalCounters.reset()
    np.testing.assert_array_equal(
        permuted.numpy(),
        np.array([[1, 5], [2, 6], [3, 7], [4, 8]], dtype=np.float32),
    )
    assert GlobalCounters.kernel_count == 1

    casted = source.cast('int32')
    GlobalCounters.reset()
    np.testing.assert_array_equal(casted.numpy(), np.arange(1, 9, dtype=np.int32))
    assert GlobalCounters.kernel_count == 1


def test_random_counter_and_tinyjit_replay_match_pinned_tinygrad():
    expected = np.array([
        [0.8125981092453003, 0.6181309223175049, 0.9865618944168091,
         0.998869776725769, 0.8691444396972656, 0.20871984958648682,
         0.7909691333770752, 0.2107449769973755],
        [0.49933385848999023, 0.7912073135375977, 0.8326060771942139,
         0.27198243141174316, 0.6909018754959106, 0.5686440467834473,
         0.09911370277404785, 0.7808284759521484],
        [0.8395031690597534, 0.14842653274536133, 0.9003503322601318,
         0.525137186050415, 0.6625624895095825, 0.6041145324707031,
         0.9730466604232788, 0.7700762748718262],
        [0.5011155605316162, 0.1397721767425537, 0.24960505962371826,
         0.023981213569641113, 0.4844532012939453, 0.8480784893035889,
         0.19490158557891846, 0.5924421548843384],
    ], dtype=np.float32)

    try:
        Tensor.manual_seed(201)
        first, second = Tensor.rand(8), Tensor.rand(8)
        pair = first.cat(second)
        pair_ops, pair_stack = set(), [pair.uop]
        while pair_stack:
            uop = pair_stack.pop()
            if uop in pair_ops:
                continue
            pair_ops.add(uop)
            pair_stack.extend(uop.src)
        # v0.15 advances one uint64 counter and clones each draw into its own storage.
        for op in ('AFTER', 'STORE'):
            targets = [u.src[0] for u in pair_ops if u.op_name == op]
            assert len(targets) == 4
            assert sum(t.dtype == dtypes.uint64 and t.shape == (1,) for t in targets) == 2
            assert sum(t.dtype == dtypes.float32 and t.shape == (8,) for t in targets) == 2
        np.testing.assert_array_equal(pair.numpy(), expected[:2].reshape(-1))

        Tensor.manual_seed(201)
        jit_input = Tensor.zeros(8).contiguous().realize()

        @TinyJit
        def random_jit(value):
            return (Tensor.rand(*value.shape) + value).contiguous().preserve_logical()

        actual = np.stack([random_jit(jit_input).numpy().copy() for _ in range(4)])
        np.testing.assert_array_equal(actual, expected)

        seen, stack, ops = set(), [random_jit.ret.uop_logical], set()
        while stack:
            uop = stack.pop()
            if uop in seen:
                continue
            seen.add(uop)
            ops.add(uop.op_name)
            stack.extend(uop.src)
        assert {'THREEFRY', 'STORE', 'AFTER'} <= ops
    finally:
        Tensor.manual_seed(0)


def test_backward_uses_realized_random_parameter_version():
    """Backward must differentiate the values used by the physical forward."""
    try:
        Tensor.manual_seed(42)
        weight = (Tensor.rand(2, 2) * 0.5 - 0.25).realize()
        x = Tensor([[0.2, -0.4], [0.7, 0.3]], dtype='float32')
        target = Tensor([[0.1, -0.2], [0.3, 0.4]], dtype='float32')

        loss = (x.dot(weight) - target).square().sum()
        loss.backward()

        np.testing.assert_allclose(
            weight.grad.numpy(),
            [
                [-0.40808677673339844, -0.39865055680274963],
                [-0.029885588213801384, -0.394866019487381],
            ],
            rtol=1e-6,
            atol=1e-6,
        )
    finally:
        Tensor.manual_seed(0)


def test_random_crop_indices_remain_consistent_after_readback():
    """Pinned HLB builds the crop before its two RNG dependencies may realize."""
    try:
        batch, channels, height, width, crop_size = 4, 3, 6, 6, 4
        source_np = np.arange(
            batch * channels * height * width, dtype=np.float32,
        ).reshape(batch, channels, height, width)
        source = Tensor(source_np).contiguous().realize()
        Tensor.manual_seed(201)
        low_x = Tensor.randint(batch, low=0, high=width-crop_size).reshape(batch, 1, 1, 1)
        low_y = Tensor.randint(batch, low=0, high=height-crop_size).reshape(batch, 1, 1, 1)
        idx_x = Tensor.arange(crop_size, dtype=dtypes.int32).reshape(1, 1, 1, crop_size)
        idx_y = Tensor.arange(crop_size, dtype=dtypes.int32).reshape(1, 1, crop_size, 1)
        crop = source.gather(
            -1, (low_x + idx_x).expand(-1, channels, height, -1),
        ).gather(
            -2, (low_y + idx_y).expand(-1, channels, crop_size, crop_size),
        )

        starts_x = low_x.numpy().reshape(-1)
        starts_y = low_y.numpy().reshape(-1)
        actual = crop.numpy()
        for i, (start_x, start_y) in enumerate(zip(starts_x, starts_y)):
            np.testing.assert_array_equal(
                actual[i],
                source_np[i, :, start_y:start_y+crop_size, start_x:start_x+crop_size],
            )
    finally:
        Tensor.manual_seed(0)


def test_python_loader_checks_current_abi_before_use():
    header = (Path(__file__).resolve().parents[2] / 'src/core.h').read_text(encoding='utf-8')
    match = re.search(r'^#define POLYGRAD_ABI_VERSION (\d+)$', header, re.M)
    assert match is not None
    assert _ffi.get_lib().poly_abi_version() == _ffi.POLYGRAD_ABI_VERSION == int(match.group(1))


def test_python_source_manifest_contains_makefile_sources():
    import runpy
    root = Path(__file__).resolve().parents[2]
    shipped = set(runpy.run_path(str(root / 'py/scripts/sync-csrc.py'))['SOURCES'])
    required = set()
    for line in (root / 'Makefile').read_text(encoding='utf-8').splitlines():
        if re.match(r'\s*(SRC|CODEC_SRC|LOADER_SRC)\s*[+:]?=', line):
            required.update(re.findall(r'(?:src|vendor)/[\w/.-]+\.c\b', line))
    assert required
    assert not required - shipped


def test_readme_javascript_package_example():
    import json
    import shutil
    import subprocess
    import re

    node = shutil.which('node')
    assert node is not None, 'Node is required to execute the JavaScript README example'
    root = Path(__file__).resolve().parents[2]
    text = (root / 'js/README.md').read_text(encoding='utf-8')
    script, = re.findall(r'<!-- readme-test: package -->\s*```js\n(.*?)\n```', text, re.S)
    script = script.replace("require('polygrad')", "require('./')")
    result = subprocess.run([node, '-e', script], cwd=root / 'js', capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == [[3, 7]]


def test_readme_device_map_example():
    text = (Path(__file__).resolve().parents[2] / 'README.md').read_text(encoding='utf-8')
    code, = re.findall(r'<!-- readme-test: device-map -->\s*```python\n(.*?)\n```', text, re.S)
    exec(code, {})


@pytest.mark.parametrize('readme', ['README.md', 'py/README.md', 'js/README.md'])
def test_readme_local_links(readme):
    from urllib.parse import unquote, urlsplit

    root = Path(__file__).resolve().parents[2]
    source = root / readme
    # Ignore example strings and shell comments: they are not document links/headings.
    def prose(path):
        text = path.read_text(encoding='utf-8')
        assert text.count('```') % 2 == 0, path
        return re.sub(r'```[^\n]*\n.*?```', '', text, flags=re.S)

    for link in re.findall(r'\[[^\]\n]+\]\(([^\s)]+)\)', prose(source)):
        url = urlsplit(link)
        if url.scheme or url.netloc:
            if url.netloc != 'github.com':
                continue
            if url.path.rstrip('/') == '/polygrad/polygrad':
                target = root / 'README.md'
            elif url.path.startswith('/polygrad/polygrad/blob/main/'):
                target = root / unquote(url.path.removeprefix('/polygrad/polygrad/blob/main/'))
            elif url.path.startswith('/polygrad/polygrad/tree/main/'):
                target = root / unquote(url.path.removeprefix('/polygrad/polygrad/tree/main/'))
            else:
                continue
        else:
            target = source.parent / unquote(url.path) if url.path else source
        assert target.exists(), f'{readme}: missing link target {link}'
        if not url.fragment or target.suffix != '.md' or url.fragment == 'readme':
            continue
        text = prose(target)
        anchors = set(re.findall(r'<a\s+id="([^"]+)"', text))
        counts = {}
        for heading in re.findall(r'^#{1,6} (.+)$', text, re.M):
            slug = re.sub(r'[^\w -]', '', heading.lower()).replace(' ', '-')
            count = counts.get(slug, 0)
            anchors.add(f'{slug}-{count}' if count else slug)
            counts[slug] = count + 1
        assert unquote(url.fragment) in anchors, f'{readme}: missing anchor {link}'


@pytest.mark.parametrize('device', ['CPU', 'INTERP', 'X86'])
def test_padded_integer_scan(device):
    result = _environment_probe({'POLY_DEV': device}, '''
import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
for n in (3, 5, 7, 10):
    a, b = list(range(-n, 0)), [2 + i % 3 for i in range(n)]
    x, y = Tensor(a), Tensor(b)
    for out, terms in ((x % y, [v % d for v, d in zip(a, b)]),
                       (x.div(y, rounding_mode='trunc'), [int(v / d) for v, d in zip(a, b)])):
        expected = [sum(terms[:i + 1]) for i in range(n)]
        assert out.cumsum().numpy().tolist() == expected
print('padded integer scan passed')
''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'padded integer scan passed' in result.stdout


@pytest.mark.parametrize('device', ['CPU', 'INTERP'])
def test_clip_nan_and_rng_policy_transition(device):
    result = _environment_probe({'POLY_DEV': device}, '''
import math
import numpy as np
from polygrad import Context
assert math.isnan(Tensor([float('nan')]).clip(0, 1).item())
for method in ('rand', 'randn'):
    for initial in ('always', 'until_realize'):
        Tensor.manual_seed(42)
        with Context(LOGICAL=initial):
            expected = [getattr(Tensor, method)(4).numpy() for _ in range(3)]
        Tensor.manual_seed(42)
        with Context(LOGICAL=initial): np.testing.assert_array_equal(getattr(Tensor, method)(4).numpy(), expected[0])
        with Context(LOGICAL='never'):
            for values in expected[1:]:
                out = getattr(Tensor, method)(4)
                assert out.uop_logical is None
                np.testing.assert_array_equal(out.numpy(), values)
print('clip and RNG passed')
''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'clip and RNG passed' in result.stdout


def test_python_source_manifest_contains_quoted_dependencies():
    import runpy
    root = Path(__file__).resolve().parents[2]
    manifest = runpy.run_path(str(root / 'py/scripts/sync-csrc.py'))
    shipped = {(root / rel).resolve() for rel in manifest['SOURCES'] + manifest['HEADERS']}
    missing = []
    # Match setup.py's include paths as well as each source's local directory.
    # Mirror equality alone cannot detect a dependency omitted from the manifest.
    for source in sorted(shipped):
        for include in re.findall(r'^\s*#\s*include\s*"([^"]+)"', source.read_text(encoding='utf-8'), re.M):
            candidates = [source.parent / include, root / 'src' / include,
                          root / 'vendor/cjson' / include]
            resolved = next((p.resolve() for p in candidates if p.is_file()), None)
            if resolved not in shipped:
                missing.append(f'{source.relative_to(root)}: {include}')
    assert not missing, '\n'.join(missing)


@pytest.mark.parametrize('relative', [
    'js/src/core/native.js',
    'js/src/core/wasm_common.js',
])
def test_javascript_loaders_expect_the_current_frontend_abi(relative):
    source = (Path(__file__).resolve().parents[2] / relative).read_text(encoding='utf-8')
    match = re.search(r'const EXPECTED_ABI = (\d+)', source)
    assert match is not None
    assert int(match.group(1)) == _ffi.POLYGRAD_ABI_VERSION


def test_python_loader_rejects_mismatched_abi_before_declaring_signatures(monkeypatch):
    class FakeAbiFunction:
        restype = None
        argtypes = None

        def __call__(self):
            return 20

    class FakeLibrary:
        poly_abi_version = FakeAbiFunction()

    monkeypatch.setattr(_ffi, '_lib', None)
    monkeypatch.setattr(_ffi, '_find_lib', lambda: 'fake-libpolygrad.so')
    monkeypatch.setattr(_ffi.ctypes, 'CDLL', lambda _path: FakeLibrary())
    with pytest.raises(
        RuntimeError,
        match=rf'expected version {_ffi.POLYGRAD_ABI_VERSION}, got 20',
    ):
        _ffi.get_lib()
    assert _ffi._lib is None


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize("columns, kernels", [(slice(None), 1), (slice(1, 4), 2)])
def test_private_slice_keeps_stage_until_scheduling(export, columns, kernels):
    data = np.arange(256, dtype=np.float32).reshape(16, 16)
    view = Tensor(data).realize()[2:10, columns]
    before = GlobalCounters.kernel_count
    result = view.contiguous() + 1
    if export:
        body, args = result.export()
        assert sum(u.op_name == "STAGE" for u in body.toposort()) == 1
        linear = Tensor.compile(body)
        assert len(linear.src) == kernels
        assert GlobalCounters.kernel_count == before
        Tensor.run(linear, args)
    else:
        result.realize()
    assert GlobalCounters.kernel_count - before == kernels
    np.testing.assert_array_equal(result.numpy(), data[2:10, columns] + 1)


def test_export_compile_reuses_one_graph_across_storage_and_scalar_bindings():
    import polygrad as tinygrad
    T = tinygrad.Tensor
    linear = fn = None
    for i, size in enumerate((3, 1, 4)):
        x = T([1., 2., 3., 4.]).realize()
        length = Variable(f"length{i}", 1, 4).bind(size)
        y = x[:length] + 1
        GlobalCounters.reset()
        body, args = y.export()
        assert body.op_name == "SINK"
        assert not any(u.op_name == "BUFFER" or u.is_bound_var for u in body.toposort())
        slots = [u.arg.slot for u in body.toposort() if u.op_name == "EXTERN"]
        assert slots == [0, 1, 2]
        assert args[1].unbind()[1] == size
        if fn is None:
            fn, linear = body, T.compile(body)
        assert fn == body and linear.op_name == "LINEAR"
        assert not any(u.op_name == "BUFFER" for u in linear.toposort())
        tinygrad.collect()
        with pytest.raises(RuntimeError, match="got nothing"):
            T.run(linear, args[:-1])
        with pytest.raises(RuntimeError):
            T.link(linear, (args[0], args[2], args[1]))
        linked = T.link(linear, args)
        assert not any(u.op_name == "EXTERN" for u in linked.toposort())
        assert GlobalCounters.kernel_count == 0
        T.run(linear, args, do_update_stats=False)
        assert GlobalCounters.kernel_count == 0
        assert y.sum().item() == sum(range(2, size+2))


def test_export_requires_concrete_dtype_for_device_storage():
    x = Tensor([2, 4, 8]).realize().cast(dtypes.weakint)
    with pytest.raises(RuntimeError, match="cannot realize a weak dtype"):
        x.export()
    assert x.cast(dtypes.int32).tolist() == [2, 4, 8]


def test_export_schedule_rejects_wrong_buffers_before_any_write():
    x = Tensor([2., 3.]).realize()
    small = Tensor([7.]).realize()
    x.assign(x * 2)
    y = x + 1
    linear, args = x.linear_with_externs(y)
    assert linear.op_name == "LINEAR"
    assert len(args) == 2
    with pytest.raises(RuntimeError, match="must match its EXTERN"):
        Tensor.run(linear, (*args[:-1], small.uop))
    np.testing.assert_array_equal(x.numpy(), [2., 3.])
    Tensor.run(linear, args)
    np.testing.assert_array_equal(x.numpy(), [4., 6.])
    np.testing.assert_array_equal(y.numpy(), [5., 7.])
    assert not x.schedule_linear().src


@Context(TRAINING=1)
def test_optimizer_lr_is_assignable_tensor_and_feeds_c_graph():
    p = Tensor([1.0]).realize()
    opt = SGD([p], lr=0.1)

    assert isinstance(opt.lr, Tensor)
    opt.lr.assign(Tensor([0.2], dtype=opt.lr.dtype)).realize()
    p._grad = Tensor([1.0])
    opt.step()

    np.testing.assert_allclose(p.numpy(), [0.8], rtol=1e-6, atol=1e-6)


def test_optimizer_schedule_requires_shared_training_context():
    p = Tensor([1.0]).realize()
    p._grad = Tensor([1.0])
    opt = SGD([p], lr=0.1, fused=False)

    with pytest.raises(RuntimeError, match="TRAINING=0, TRAINING must be enabled"):
        opt.schedule_step()
    with Context(TRAINING=1):
        scheduled = opt.schedule_step()
    assert [tensor.uop.op_name for tensor in scheduled] == ["AFTER"]


@Context(TRAINING=1)
def test_sgd_momentum_commits_lazy_backward_gradient_before_view_state_assign():
    p = Tensor([1.0]).realize()
    x = Tensor([1.0]).realize()
    opt = SGD(
        [p], lr=0.02, momentum=0.85, nesterov=True,
        weight_decay=0.0, fused=False,
    )

    loss = (p * x).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()

    np.testing.assert_allclose(opt.b[0].numpy(), [1.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(p.numpy(), [0.963], rtol=1e-6, atol=1e-6)


def test_sgd_vector_momentum_state_is_writable_and_elementwise():
    p = Tensor([1.0, 2.0]).realize()
    p._grad = Tensor([0.25, -0.5], dtype=p.dtype)
    opt = SGD(
        [p], lr=0.1, momentum=0.9, nesterov=True,
        weight_decay=0.1, fused=False,
    )

    with Context(TRAINING=1):
        scheduled = opt.schedule_step()
        assert len(scheduled) == 2
        assert scheduled[0] is opt.b[0]
        assert scheduled[1] is p
        scheduled[0].realize(*scheduled[1:])

    np.testing.assert_allclose(opt.b[0].numpy(), [0.35, -0.3], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(p.numpy(), [0.9335, 2.057], rtol=1e-6, atol=1e-6)


@Context(TRAINING=1)
def test_optimizer_mixed_device_failure_does_not_mutate_earlier_param():
    p0 = Tensor([1.0], device='CPU').realize()
    p1 = Tensor([2.0], device='CUDA')
    p0._grad = Tensor([1.0], device='CPU')
    p1._grad = Tensor([1.0], device='CUDA')
    opt = SGD([p0, p1], lr=0.1)
    p0_root = p0.uop.raw
    p1_root = p1.uop.raw

    with pytest.raises(RuntimeError) as caught:
        opt.schedule_step()
    assert caught.value.diagnostic['code'] == 'OPTIMIZER_GRAPH_INVALID'
    assert caught.value.diagnostic['operation'] == 'poly_optim_build_step'

    assert p0.uop.raw == p0_root
    assert p1.uop.raw == p1_root
    np.testing.assert_allclose(p0.numpy(), [1.0], rtol=0, atol=0)


def test_onecyclelr_initial_and_step_values_match_tinygrad_probe():
    p = Tensor([1.0]).realize()
    opt = SGD([p], lr=0.001)
    scheduler = OneCycleLR(
        opt,
        max_lr=0.1,
        div_factor=10.0,
        final_div_factor=100.0,
        total_steps=4,
        pct_start=0.5,
    )

    values = [opt.lr.item()]
    for _ in range(5):
        scheduler.step()
        values.append(opt.lr.item())

    np.testing.assert_allclose(
        values,
        [0.01, 0.055, 0.1, 0.05005, 0.0001, -0.04985],
        rtol=1e-5,
        atol=1e-6,
    )


@Context(TRAINING=1)
def test_tinyjit_optimizer_replay_uses_current_onecyclelr_tensor():
    p = Tensor([1.0]).realize()
    p._grad = Tensor([1.0]).realize()
    opt = SGD([p], lr=0.01, momentum=0.0, fused=False)
    scheduler = OneCycleLR(
        opt,
        max_lr=0.4,
        div_factor=4.0,
        final_div_factor=100.0,
        total_steps=4,
        pct_start=1.0,
    )
    x = Tensor([0.0]).realize()

    @TinyJit
    def step(inp):
        opt.step()
        scheduler.step()
        return (inp + 1).realize()

    params, lrs = [], []
    for _ in range(3):
        step(x)
        params.append(p.item())
        lrs.append(opt.lr.item())

    assert step.cnt == 3
    np.testing.assert_allclose(params, [0.9, 0.725, 0.475], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(lrs, [0.175, 0.25, 0.325], rtol=1e-6, atol=1e-6)


def test_runtime_factory_forwards_kernel_policy():
    import polygrad as pg
    for enabled in (False, True):
        with pg.create(device='cpu', kernels=enabled) as rt:
            assert rt.Tensor([1]).add(2).tolist() == [3]
    with pytest.raises(TypeError, match='bool'):
        pg.create(kernels='true')


def test_compiler_debug_logging_contract():
    script = (
        'from polygrad import Context, Tensor\n'
        'from polygrad.nn.optim import SGD\n'
        'x = Tensor([3.0], dtype="float32", device="CPU").reshape(()).realize()\n'
        'opt = SGD([x], lr=0.1)\n'
        'with Context(TRAINING=1):\n'
        '    opt.zero_grad()\n'
        '    y = x ** 2\n'
        '    y.backward()\n'
        '    y0 = float(y.numpy())\n'
        '    g0 = float(x.grad.numpy())\n'
        '    opt.step()\n'
        'print(f"{y0:.6f} {g0:.6f} {float(x.numpy()):.6f}")\n'
    )
    scrub = {
        'DEV', 'POLY_DEV', 'DEBUG', 'POLY_DEBUG', 'POLY_CACHE',
        'POLY_DUMP_KERNELS', 'POLY_DUMP_GRAPHS', 'POLY_DUMP_LINEAR',
        'POLY_TRACE_CODEGEN_KERNEL', 'DEBUG_LINEARIZE',
    }
    kernel_re = re.compile(r'^=== KERNEL (\S+) ===\n(.*?)\n=== END ===$', re.M | re.S)

    def run_case(extra_env):
        env = {k: v for k, v in os.environ.items() if k not in scrub}
        env.update(DEV='CPU', POLY_DEV='CPU', POLY_CACHE='0')
        env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, '-c', script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == '9.000000 6.000000 2.400000'
        return proc.stderr

    for mode_env in ({'POLY_DEBUG': '4'}, {'POLY_DEBUG': '0', 'POLY_DUMP_KERNELS': '1'}):
        stderr = run_case(mode_env)
        kernels = kernel_re.findall(stderr)
        assert len(kernels) == 3, (mode_env, len(kernels), [name for name, _ in kernels])
        assert len({name for name, _ in kernels}) == 3
        assert '=== LOWER KERNEL' not in stderr
        assert '=== GRAPH' not in stderr
        assert '=== LINEAR' not in stderr
        assert '[polygrad:codegen_stage]' not in stderr
        assert '[polygrad:get_kernel_graph]' not in stderr
        assert '[polygrad:cpu_lower]' not in stderr

    graphs_only = run_case({'POLY_DEBUG': '0', 'POLY_DUMP_GRAPHS': '1'})
    assert '=== GRAPH' in graphs_only
    assert '=== KERNEL ' not in graphs_only
    assert '=== LINEAR' not in graphs_only

    for level in ('5', '6'):
        debug = run_case({'POLY_DEBUG': level})
        assert len(kernel_re.findall(debug)) == 3
        assert re.findall(r'^=== GRAPH (.*?) ===$', debug, re.M) == ['input'] * 3
        assert '[polygrad:codegen_stage]' not in debug
        assert '[polygrad:codegen_node]' not in debug
        assert '[polygrad:cpu_lower]' not in debug
        assert '[lin]' not in debug
    assert '=== GRAPH rewritten ===' in graphs_only

    for flag in ('DEBUG_LINEARIZE', 'POLY_DUMP_LINEAR'):
        linear = run_case({'POLY_DEBUG': '0', flag: '1'})
        if flag == 'DEBUG_LINEARIZE':
            assert re.search(r'^\s*0 Ops\.', linear, re.M)
            assert '[lin]' not in linear and '[polygrad:cpu_lower]' not in linear
        else:
            assert '[lin] topo[' in linear
        assert '=== GRAPH' not in linear
        assert '=== KERNEL' not in linear

    traced = run_case({'POLY_DEBUG': '0', 'POLY_TRACE_CODEGEN_KERNEL': '1'})
    assert '[polygrad:codegen_stage]' in traced
    assert '[polygrad:codegen_node]' in traced
