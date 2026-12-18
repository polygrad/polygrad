"""Operation diagnostics survive native ownership and frontend boundaries."""
import json
import ctypes
import warnings
from pathlib import Path

import pytest
import numpy as np

from polygrad import Runtime, Tokenizer
from polygrad.helpers import Context
from polygrad import _ffi
from polygrad.uop.ops import UOp


def test_model_constructor_preserves_owned_diagnostic():
    from polygrad.models import MLP
    with Runtime(device='CPU') as rt:
        with pytest.raises(ValueError) as caught:
            MLP(layers=[0, 2], runtime=rt)
        error = caught.value
        assert error.diagnostic['severity'] == 2
        assert error.diagnostic['phase'] == 'model.config'
        assert error.diagnostic['operation'] == 'poly_model_from_config'
        snapshot = dict(error.diagnostic)
        model = MLP(layers=[2, 1], runtime=rt)
        model.dispose()
    assert error.diagnostic == snapshot


def test_model_execution_preserves_cause_and_owner(monkeypatch, tmp_path):
    from polygrad.models import MLP
    with Runtime(device='CPU') as rt:
        model = MLP(layers=[2, 1], runtime=rt)
        peer = MLP(layers=[2, 1], runtime=rt)
        with monkeypatch.context() as failed:
            failed.setenv('CC', str(tmp_path / 'missing-compiler'))
            failed.setenv('POLY_CACHE', '0')
            with pytest.raises(RuntimeError) as caught:
                model.call('forward', {'x': np.array([[1, 2]], dtype=np.float32)})
        error = caught.value
        assert error.diagnostic['code'] == 'COMPILER_LAUNCH_FAILED'
        assert error.diagnostic['native_domain'] == 'errno'
        assert error.diagnostic['native_code'] == 2
        assert error.diagnostic['operation'].startswith('poly_model_call')
        snapshot = dict(error.diagnostic)
        assert _ffi.model_diagnostic(peer._ptr).severity == 0
        model.call('forward', {'x': np.array([[1, 2]], dtype=np.float32)})
        assert _ffi.model_diagnostic(model._ptr).severity == 0
        assert error.diagnostic == snapshot
        model.dispose()
        peer.dispose()
    assert error.diagnostic == snapshot


def test_model_last_error_after_extension_call():
    from polygrad.models import MLP
    with Runtime(device='CPU') as rt:
        model = MLP(layers=[2, 1], runtime=rt)
        assert model.last_error() is None
        # A native extension can return just a status, bypassing Model.call.
        assert _ffi.get_lib().poly_model_call(model._ptr, b'missing', None, 0) != 0
        cause = model.last_error()
        assert isinstance(cause, RuntimeError) and 'missing' in str(cause)
        assert cause.code and cause.phase and cause.diagnostic['operation_id']
        snapshot = dict(cause.diagnostic)
        cause.diagnostic.clear()
        fresh = model.last_error()
        assert fresh.diagnostic == snapshot
        model.forward(x=np.ones((1, 2), np.float32))
        assert model.last_error() is None
        model.dispose()
        with pytest.raises(RuntimeError, match='disposed'):
            model.last_error()
    assert fresh.diagnostic == snapshot


@pytest.mark.parametrize('format,exception', [('onnx', ValueError), ('gguf', RuntimeError)])
def test_import_constructor_preserves_owned_diagnostic(format, exception):
    from polygrad import Model
    with Runtime(device='CPU') as rt:
        with pytest.raises(exception) as caught:
            getattr(Model, 'from_' + format)(b'invalid', runtime=rt)
        error = caught.value
        assert error.diagnostic['severity'] == 2
        assert error.diagnostic['code'] == 'IMPORT_PARSE'
        assert error.diagnostic['phase'].startswith('import.')
        snapshot = dict(error.diagnostic)
        assert (rt.Tensor([2]) + 3).numpy().tolist() == [5]
    assert error.diagnostic == snapshot


def test_jit_replay_preserves_runtime_cause():
    from polygrad.jit import JitError
    with Runtime(device='CPU') as rt:
        fn = rt.jit(lambda x, y: (x // y).realize())
        x = rt.Tensor(np.array([8, 12], dtype=np.int32)).realize()
        divisor = rt.Tensor(np.array([2, 3], dtype=np.int32)).realize()
        fn(x, divisor)
        fn(x, divisor)
        zero = rt.Tensor(np.array([0, 0], dtype=np.int32)).realize()
        with pytest.raises(JitError) as caught:
            fn(x, zero)
        assert caught.value.diagnostic['code'] == 'ARITHMETIC_DOMAIN'
        assert caught.value.diagnostic['operation'] == 'poly_jit_run_with_vars'
        snapshot = dict(caught.value.diagnostic)
        # Failed replay poisons retained output storage, as before diagnostics.
        # The transport must neither retry the captured writes nor repair them.
        with pytest.raises(JitError):
            fn(x, divisor)
        assert (rt.Tensor([3]) + 1).numpy().tolist() == [4]
        assert caught.value.diagnostic == snapshot
        fn.reset()


@pytest.mark.parametrize('format,phase', [('ir', 'model.import.ir'),
                                       ('program', 'model.import.program'),
                                       ('bundle', 'model.import.bundle')])
def test_serialized_model_failure_survives_constructor_cleanup(format, phase):
    from polygrad import Model
    with Runtime(device='CPU') as rt:
        kwargs = {} if format == 'program' else {'runtime': rt}
        with pytest.raises(RuntimeError) as caught:
            getattr(Model, 'from_' + format)(b'invalid', **kwargs)
        error = caught.value
        assert error.diagnostic['code'] == 'MODEL_LOAD_FAILED'
        assert error.diagnostic['phase'] == phase
        snapshot = dict(error.diagnostic)
        assert (rt.Tensor([2]) + 3).numpy().tolist() == [5]
    assert error.diagnostic == snapshot


def test_synthetic_verifier_snapshot_is_independent_of_reservoir():
    with Runtime(device='CPU') as rt:
        invalid = UOp.range(rt._ctx, 2, 77)
        assert _ffi._lib.poly_type_verify_kernel_graph.restype is ctypes.c_bool
        assert not _ffi._lib.poly_type_verify_kernel_graph(rt._ctx, invalid.raw)
        error = _ffi.context_exception(rt._ctx, 'verification failed')
        assert error.code == 'COMPILER_GRAPH_INVALID'
        assert error.diagnostic['range_id'] == 77
        assert error.diagnostic['range_bound'] == 2
        assert 'kind=WEAK' in str(error)
        assert error.diagnostic['native_domain'] == ''
        assert error.diagnostic['device'] == ''
        snapshot = dict(error.diagnostic)
        valid = UOp.const(2, ctx=rt._ctx)
        assert _ffi._lib.poly_type_verify_kernel_graph(rt._ctx, valid.raw)
        clean = _ffi.PolyDiagnostic()
        assert _ffi._lib.poly_ctx_error_copy(rt._ctx, ctypes.byref(clean), ctypes.sizeof(clean)) == 0
        assert clean.message == b'' and clean.node_index == -1 and clean.range_kind == -1
    assert error.diagnostic == snapshot


@pytest.mark.parametrize('read', [False, True])
def test_verifier_error_survives_realize_and_readback(read):
    # An unbound RANGE is deliberately invalid, independent of scheduler bugs.
    with Context(DEBUG=0), Runtime(device='CPU') as rt:
        unbound = UOp.range(rt._ctx, 2, 77).cast('float32')
        value = rt.Tensor([1., 2.]).realize() + rt.Tensor(unbound)
        with pytest.raises(RuntimeError) as caught:
            value.numpy() if read else value.realize()
        error = caught.value
        assert error.code == 'COMPILER_GRAPH_INVALID'
        assert error.diagnostic['phase'] == 'schedule.verify_kernel_graph'
        assert error.diagnostic['node_op'] == 'RANGE'
        assert error.diagnostic['dtype'] == 'weakint'
        assert error.diagnostic['source_count'] == 1
        assert error.diagnostic['range_bound'] == 2
        assert 'RANGE' in str(error) and 'CONST' in error.diagnostic['details']
        snapshot = dict(error.diagnostic)
        assert (rt.Tensor([2]) + 3).numpy().tolist() == [5]
        assert error.diagnostic == snapshot
    assert error.diagnostic == snapshot


@pytest.mark.parametrize('debug', [0, 4])
def test_tokenizer_warning_has_owned_diagnostic(debug):
    config = json.loads((Path(__file__).parents[2] / 'test/fixtures/tokenizer_byte_bpe.json').read_text(encoding='utf-8'))
    config['normalizer'] = {'type': 'NFC'}
    with Context(DEBUG=debug):
        with pytest.warns(UserWarning) as caught:
            with Tokenizer.from_json(json.dumps(config), strict=False):
                pass
        assert len(caught) == 1
        warning = caught[0].message
        assert warning.code == 'TOKENIZER_NORMALIZATION_SKIPPED'
        assert warning.diagnostic['operation'] == 'poly_tokenizer_from_json'
        with pytest.raises(ValueError) as failed:
            Tokenizer.from_json(json.dumps(config))
        assert failed.value.code == 'TOKENIZER_IMPORT'
        assert warning.code == 'TOKENIZER_NORMALIZATION_SKIPPED'


def test_tokenizer_warning_promotion_frees_unpublished_handle(monkeypatch):
    config = json.loads((Path(__file__).parents[2] / 'test/fixtures/tokenizer_byte_bpe.json').read_text(encoding='utf-8'))
    config['normalizer'] = {'type': 'NFC'}
    freed, original = [], _ffi._lib.poly_tokenizer_free
    def release(handle):
        freed.append(handle)
        original(handle)
    monkeypatch.setattr(_ffi._lib, 'poly_tokenizer_free', release)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(UserWarning) as caught:
            Tokenizer.from_json(json.dumps(config), strict=False)
    assert caught.value.code == 'TOKENIZER_NORMALIZATION_SKIPPED'
    assert len(freed) == 1


def test_checked_context_configuration_failure_is_owned(monkeypatch):
    monkeypatch.setenv('POLY_LOGICAL', 'invalid')
    with pytest.raises(RuntimeError) as caught:
        Runtime(device='CPU')
    assert caught.value.code == 'INVALID_CONFIGURATION'
    assert caught.value.diagnostic['phase'] == 'context.create'
    monkeypatch.setenv('POLY_LOGICAL', '2')
    with Runtime(device='CPU') as rt:
        clean = _ffi.PolyDiagnostic()
        assert _ffi._lib.poly_ctx_error_copy(rt._ctx, ctypes.byref(clean), ctypes.sizeof(clean)) == 0
    assert caught.value.code == 'INVALID_CONFIGURATION'


@pytest.mark.parametrize('mode,code,domain,native', [
    ('missing', 'COMPILER_LAUNCH_FAILED', 'errno', 2),
    ('exit', 'COMPILER_FAILED', 'compiler.exit', 127),
    ('signal', 'COMPILER_TERMINATED', 'compiler.signal', 15),
    ('output', 'COMPILER_FAILED', 'compiler.exit', 42),
    ('no_library', 'PROGRAM_LOAD_FAILED', 'dlerror', None),
    ('no_symbol', 'PROGRAM_SYMBOL_MISSING', 'dlerror', None),
])
def test_cpu_tool_failure_preserves_cause_and_recovery(monkeypatch, tmp_path, mode, code, domain, native):
    import os
    import shlex
    import shutil
    compiler = os.environ.get('CC') or shutil.which('clang')
    assert compiler
    tool = tmp_path / 'compiler with spaces'
    scripts = {
        'exit': 'echo intentional-exit-127 >&2\nexit 127\n',
        'signal': 'kill -TERM $$\n',
        # Exceeds a pipe capacity: retaining only a bounded prefix must still drain it.
        'output': 'i=0; while [ "$i" -lt 4096 ]; do echo intentional-compiler-diagnostic >&2; i=$((i+1)); done\nexit 42\n',
        'no_library': 'exit 0\n',
        'no_symbol': "printf 'void unrelated_symbol(void) {}\\n' | " + shlex.quote(compiler) + ' "$@"\n',
    }
    if mode != 'missing':
        tool.write_text('#!/bin/sh\n' + scripts[mode])
        tool.chmod(0o700)
    with Context(DEBUG=0), Runtime(device='CPU') as rt:
        x = rt.Tensor(np.array([1., 2.], dtype=np.float32)).realize()
        monkeypatch.setenv('POLY_CACHE', '0')
        monkeypatch.setenv('CC', str(tool))
        value = x + 3
        with pytest.raises(RuntimeError) as caught:
            value.numpy()
        d = caught.value.diagnostic
        assert d['code'] == code
        assert d['native_domain'] == domain
        assert d['device'] == 'cpu'
        assert d['outcome'] == 1  # Compilation/loading failed before application execution.
        assert d['operation'] == 'poly_tensor_read'
        if native is not None:
            assert d['flags'] & 2 and d['native_code'] == native
        if mode == 'output':
            assert 'intentional-compiler-diagnostic' in d['details']
            assert d['truncated'] == 1 and len(d['details'].encode()) <= 383
        if mode == 'exit':
            assert 'intentional-exit-127' in d['details']
        if mode == 'missing':
            assert str(tool) in d['message']
        snapshot = dict(d)
        monkeypatch.setenv('CC', compiler)
        assert (x + 4).numpy().tolist() == [5., 6.]
        clean = _ffi.PolyDiagnostic()
        assert _ffi._lib.poly_ctx_error_copy(rt._ctx, ctypes.byref(clean), ctypes.sizeof(clean)) == 0
        assert not clean.code and not clean.native_domain
        assert caught.value.diagnostic == snapshot


@pytest.mark.parametrize('device', ['CPU', 'INTERP', 'X86', 'CUDA'])
@pytest.mark.parametrize('a,b', [(7, 0), (-(2**31), -1)])
def test_arithmetic_diagnostic_and_poisoned_mutation(device, a, b):
    if device == 'CUDA' and (not hasattr(_ffi.get_lib(), 'poly_cuda_available') or
                             not _ffi.get_lib().poly_cuda_available()):
        pytest.skip('CUDA driver/runtime initialization did not succeed')
    if device == 'X86' and not _ffi.get_lib().poly_device_by_name(b'x86'):
        pytest.skip('core has no X86 execution backend')
    with Context(DEBUG=0), Runtime(device=device) as rt:
        x = rt.Tensor(np.array([a], dtype=np.int32)).realize()
        divisor = rt.Tensor(np.array([b], dtype=np.int32)).realize()
        x.assign(x // divisor)
        with pytest.raises(RuntimeError) as caught:
            x.realize()
        d = caught.value.diagnostic
        assert d['code'] == 'ARITHMETIC_DOMAIN'
        assert d['phase'] == 'execute.arithmetic'
        assert d['device'] == device.lower()
        assert d['outcome'] == 2
        assert 'division or remainder' in d['message']
        # Error reporting does not make partially written mutation storage readable.
        with pytest.raises(RuntimeError):
            x.numpy()
        assert rt.Tensor([2]).add(3).numpy().tolist() == [5]


@pytest.mark.parametrize('fallback', [False, True])
def test_successful_compiler_warning_or_fallback_has_no_error(monkeypatch, tmp_path, fallback):
    import os
    import shlex
    import shutil
    compiler = os.environ.get('CC') or shutil.which('clang')
    assert compiler
    tool = tmp_path / ('gcc' if fallback else 'warning-compiler')
    tool.write_text('#!/bin/sh\nexport PATH=' + shlex.quote(os.environ['PATH']) + '\n' +
                    'echo successful-compiler-warning >&2\nexec ' + shlex.quote(compiler) + ' "$@"\n')
    tool.chmod(0o700)
    with Context(DEBUG=0), Runtime(device='CPU') as rt:
        x = rt.Tensor(np.array([1., 2.], dtype=np.float32)).realize()
        monkeypatch.setenv('POLY_CACHE', '0')
        if fallback:
            monkeypatch.delenv('CC', raising=False)
            monkeypatch.setenv('PATH', str(tmp_path))  # clang absent; gcc script restores tool PATH.
        else:
            monkeypatch.setenv('CC', str(tool))
        assert (x + 3).numpy().tolist() == [4., 5.]
        clean = _ffi.PolyDiagnostic()
        assert _ffi._lib.poly_ctx_error_copy(rt._ctx, ctypes.byref(clean), ctypes.sizeof(clean)) == 0
        assert not clean.code and not clean.details and not clean.native_domain
