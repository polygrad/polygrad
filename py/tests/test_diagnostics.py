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


def reservoir(T):
    a = T(np.arange(16, dtype=np.float32).reshape(2, 1, 8)).realize()
    b = T.ones(2, 1, 8).realize()
    p = (a + 1).contiguous()
    pieces = []
    for i in range(2):
        t = p[i]
        moved = t[:, 1:].cat(t[:, :1], dim=1)
        pieces.append(b[i, :, :2].cat(moved[:, 2:-2], b[i, :, -2:], dim=1))
    # Keep the same live intermediate Tensor owners as the original program.
    return a.assign(pieces[0].stack(*pieces[1:], dim=0)), (b, p, t, moved, pieces)


@pytest.mark.parametrize('read', [False, True])
def test_verifier_error_survives_realize_and_readback(read):
    # This inherited compiler defect is intentionally not repaired here.
    # The C suite also tests a synthetic invalid graph independent of it.
    with Context(DEBUG=0), Runtime(device='CPU') as rt:
        value, owners = reservoir(rt.Tensor)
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
    config = json.loads((Path(__file__).parents[2] / 'test/fixtures/tokenizer_byte_bpe.json').read_text())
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
    config = json.loads((Path(__file__).parents[2] / 'test/fixtures/tokenizer_byte_bpe.json').read_text())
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
