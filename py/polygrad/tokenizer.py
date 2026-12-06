"""C-backed tokenization, independent of a Tensor runtime or device."""

import ctypes as C
import operator
import warnings
import weakref

from . import _ffi

from .errors import PolygradWarning


class Tokenizer:
    def __init__(self, handle):
        if not handle:
            raise ValueError('null tokenizer handle')
        self._handle = handle
        self._lib = _ffi.get_lib()
        self._finalizer = weakref.finalize(self, self._lib.poly_tokenizer_free, handle)

    @classmethod
    def from_json(cls, data, *, strict=True):
        """Load supported byte-level BPE; strict=False may skip NFC with a warning."""
        if not isinstance(strict, bool):
            raise TypeError('strict must be a bool')
        if isinstance(data, str):
            data = data.encode('utf-8')
        raw = data if isinstance(data, bytes) else memoryview(data).tobytes()
        if len(raw) > 2**31 - 1:
            raise ValueError('tokenizer JSON exceeds int32 length')
        diagnostic = _ffi.PolyDiagnostic()
        handle = _ffi.get_lib().poly_tokenizer_from_json_checked(
            raw, len(raw), strict, C.byref(diagnostic), C.sizeof(diagnostic))
        if not handle:
            raise _ffi.diagnostic_exception(diagnostic, 'tokenizer JSON import failed', ValueError)
        tok = None
        try:
            tok = cls(handle)
            if diagnostic.severity == 1:
                warnings.warn(PolygradWarning(_ffi.diagnostic_dict(diagnostic)), stacklevel=2)
            return tok
        except BaseException:
            if tok is not None:
                tok.free()
            else:
                _ffi.get_lib().poly_tokenizer_free(handle)
            raise

    @classmethod
    def from_gguf(cls, data):
        """Load tokenizer metadata from GGUF bytes, without loading model weights."""
        # GGUF can contain gigabytes of weights. Keep immutable bytes borrowed
        # for the decode call; only mutable buffers need a private snapshot.
        raw = data if isinstance(data, bytes) else memoryview(data).tobytes()
        lib, decoded = _ffi.get_lib(), _ffi._ptr()
        diagnostic = _ffi.PolyDiagnostic()
        try:
            if lib.poly_gguf_decode(raw, len(raw), C.byref(decoded), C.byref(diagnostic)) != 0 or not decoded:
                raise _ffi.diagnostic_exception(diagnostic, 'invalid GGUF tokenizer data', ValueError)
            handle = lib.poly_tokenizer_from_gguf(decoded)
            if not handle:
                raise ValueError('GGUF tokenizer metadata missing or unsupported')
            return cls(handle)
        finally:
            if decoded:
                lib.poly_gguf_decoded_free(decoded)

    def _live(self):
        if not self._finalizer.alive:
            raise RuntimeError('tokenizer has been freed')
        return self._handle

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError('text must be a string')
        handle, raw = self._live(), text.encode('utf-8')
        count = self._lib.poly_tokenize_utf8(handle, raw, len(raw), None, 2**31 - 1)
        if count < 0:
            raise ValueError('tokenization failed')
        ids = (C.c_int * count)()
        if self._lib.poly_tokenize_utf8(handle, raw, len(raw), ids, count) != count:
            raise RuntimeError('tokenization failed')
        return list(ids)

    def decode(self, ids):
        values = [operator.index(value) for value in ids]
        if len(values) > 2**31 - 1 or any(not -2**31 <= value < 2**31 for value in values):
            raise ValueError('token IDs and count must fit int32')
        handle = self._live()
        array = (C.c_int * len(values))(*values)
        size = self._lib.poly_detokenize(handle, array, len(values), None, 0)
        if size < 0 or size >= 2**31 - 1:
            raise ValueError('detokenization failed or output too large')
        output = C.create_string_buffer(size + 1)
        if self._lib.poly_detokenize(handle, array, len(values), output, len(output)) != size:
            raise RuntimeError('detokenization failed')
        return output.raw[:size].decode('utf-8', errors='replace')

    @property
    def vocab_size(self):
        return self._lib.poly_tokenizer_vocab_size(self._live())

    @property
    def bos_id(self):
        return self._lib.poly_tokenizer_bos_id(self._live())

    @property
    def eos_id(self):
        return self._lib.poly_tokenizer_eos_id(self._live())

    def free(self):
        self._finalizer()

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *_):
        self.free()
