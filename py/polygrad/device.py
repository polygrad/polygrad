"""Device -- tinygrad-compatible device."""

import ctypes
import functools
import struct
import numpy as np

from . import _ffi
from .dtype import _to_np_dtype, dtypes, to_dtype


class Buffer:
    """Lightweight Python wrapper around a realized PolyBuffer. Mirrors
    tinygrad's Buffer surface at the minimum needed for Tensor.numpy():
    exposes a .numpy() method that copies the buffer bytes into a fresh
    NumPy array of the requested dtype and size."""

    __slots__ = ('ctx', 'uop', 'dtype_name', 'numel')

    def __init__(self, ctx, uop, dtype_name, numel):
        # ctx: PolyCtx*, uop: UOp (terminal BUFFER/PARAM),
        # dtype_name: polygrad dtype string, numel: int element count.
        self.ctx = ctx
        self.uop = uop
        self.dtype_name = dtype_name
        self.numel = numel

    def numpy(self):
        """Read the buffer bytes as a flat numpy array (copy)."""
        np_dt = _to_np_dtype(self.dtype_name)
        return np.frombuffer(self.as_memoryview(), dtype=np_dt)

    def as_memoryview(self):
        """Copy realized bytes into a fresh memoryview, matching tinygrad."""
        itemsize = np.dtype(_to_np_dtype(self.dtype_name)).itemsize
        nbytes = self.numel * itemsize
        out = bytearray(nbytes)
        if nbytes:
            raw = (ctypes.c_uint8 * nbytes).from_buffer(out)
            rc = _ffi._lib.poly_buffer_read(self.ctx, self.uop.raw, raw, nbytes)
            if rc != 0:
                raise RuntimeError('Buffer.as_memoryview: buffer readback failed')
        return memoryview(out)

    def item(self):
        """Copy one stored scalar without constructing an array."""
        dtype = to_dtype(self.dtype_name)
        if self.numel != 1 or dtype.fmt is None:
            raise ValueError('Buffer.item requires one scalar with a storage format')
        raw = (ctypes.c_uint8 * dtype.itemsize)()
        if _ffi._lib.poly_buffer_read(self.ctx, self.uop.raw, raw, dtype.itemsize) != 0:
            raise RuntimeError('Buffer.item: buffer readback failed')
        # Native byte order and fixed storage widths, including float16 on
        # Python versions whose memoryview cannot decode the half format.
        return struct.unpack('=' + dtype.fmt, raw)[0]


class Renderer:
    """Selected backend renderer capability surface."""

    def __init__(self, device):
        self.device = device

    @functools.cached_property
    def _supported_dtypes(self):
        from . import can_run
        return frozenset(
            dtype for dtype in dtypes.all
            if dtype is not dtypes.weakint and
            can_run('add', dtype=dtype, shape=(1,), device=self.device)
        )

    def supported_dtypes(self):
        # The CPU renderer reports native support. The mask changes with EMULATED_DTYPES.
        if self.device == 'CPU':
            from .dtype import _DTYPE_NAMES
            mask = _ffi.get_lib().poly_c_native_dtype_mask()
            return {getattr(dtypes, name) for i, name in _DTYPE_NAMES.items() if mask & (1 << i)}
        return set(self._supported_dtypes)


class Compiled:
    """Opened executable device, matching tinygrad's selected-device shape."""

    def __init__(self, device):
        self.device = device
        self.renderer = Renderer(device)

    def __repr__(self):
        return f"<Compiled device:{self.device}>"

    def __str__(self):
        return self.device


class _Device:
    def __init__(self):
        self._default = 'CPU'

    @property
    def DEFAULT(self):
        from .helpers import DEV
        targets = DEV.value
        target = repr(targets[0])
        value = targets[0]
        if (len(targets) != 1 or value.interface or value.indices or value.arch or
                (value.renderer and (value.device, value.renderer) != ('CPU', 'X86'))):
            raise ValueError(f'Unsupported Polygrad device target: {DEV!r}')
        # Do not discard an unsupported renderer/interface request and execute
        # on another backend. The core still validates the complete target.
        return self.canonicalize(target) if target and target.upper() != 'AUTO' else self._default

    @property
    def default(self):
        return self[self.DEFAULT]

    def get_available_devices(self):
        """Yield executable devices that the current build can open."""
        lib = _ffi.get_lib()
        # PolyDevice IDs are contiguous. Unknown IDs map back to AUTO.
        device_id = 1
        while (name := lib.poly_device_name(device_id)) != b'auto':
            if lib.poly_device_can_execute(device_id) and lib.poly_backend_ensure_open(device_id) == 0:
                yield name.decode().upper()
            device_id += 1

    @functools.cache
    def __getitem__(self, key):
        return Compiled(self.canonicalize(key))

    def canonicalize(self, device):
        if device is None:
            return self.DEFAULT
        if isinstance(device, (tuple, list)) and len(device) == 1:
            device, = device
        if isinstance(device, Compiled):
            return device.device
        return self._canonicalize(str(device))

    @functools.lru_cache(maxsize=128)
    def _canonicalize(self, value):
        # Like pinned Device._canonicalize, cache explicit names only. DEFAULT
        # remains dynamic; the bounded cache also accepts path-bearing DISK names.
        lib = _ffi.get_lib()
        if not value.upper().startswith('DISK:') and value.endswith(':0'):
            value = value[:-2]
        device_id = int(lib.poly_device_by_name(value.encode('utf-8')))
        canonical = lib.poly_device_name(device_id).decode('utf-8').upper()
        if canonical == 'DISK':
            if ':' not in value or not value.split(':', 1)[1]:
                raise ValueError(f'Unsupported device: {value!r}')
            return f"DISK:{value.split(':', 1)[1]}"
        if not device_id and lib.poly_device_identity_backend(value.upper().encode()):
            return value.upper()
        if not lib.poly_device_can_execute(device_id):
            raise ValueError(f'Unsupported device: {value!r}')
        return canonical

    def set_default(self, device):
        from .helpers import DEV
        DEV.value = self.canonicalize(device)

    def cuda_available(self):
        """Check if CUDA is available."""
        return _ffi._has_cuda_ffi and _ffi.get_lib().poly_cuda_available()


Device = _Device()


def _device_id(device=None):
    canonical = Device.canonicalize(device)
    return int(_ffi.get_lib().poly_device_by_name(canonical.lower().encode('utf-8')))
