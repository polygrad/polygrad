"""polygrad -- Python frontend for the polygrad C11 tensor compiler."""

import atexit
import ctypes
import functools
from types import SimpleNamespace
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version as _pkg_version

from . import _ffi

# Frontend modules use the bound ABI during import. Allocate their default
# context only after imports succeed, so an import exception cannot orphan it.
_ffi.get_lib()
_default_ctx = None

from .tensor import Tensor, Variable, BoundVariable, _dispose_tensors_for_ctx
from .dtype import DType, INVERSE_DTYPES_DICT, dtypes
from .device import Device
from .model import Model, _dispose_models_for_ctx, _model_capture_active
from .jit import CompiledCallable, Jit, JitError, TinyJit, _dispose_jits_for_ctx, compile, jit
from .function import function
from .tokenizer import Tokenizer
from .errors import PolygradWarning
from .uop.ops import UOp, _dispose_uops_for_ctx
from .helpers import Context, LOGICAL, TRAINING, _normalize_logical_policy, fetch, getenv
from . import linalg, nn
from .nn import optim

def _dispose_default_ctx():
    global _default_ctx
    if _default_ctx:
        _dispose_models_for_ctx(_default_ctx)
        _dispose_jits_for_ctx(_default_ctx)
        _dispose_tensors_for_ctx(_default_ctx)
        _dispose_uops_for_ctx(_default_ctx)
        _ffi.get_lib().poly_ctx_destroy(_default_ctx)
        _default_ctx = None


class _GlobalCountersMeta(type):
    @property
    def global_ops(cls):
        return _stats_for_ctx(cls._ctx)['global_ops']

    @property
    def global_mem(cls):
        return _stats_for_ctx(cls._ctx)['global_mem']

    @property
    def time_sum_s(cls):
        return _stats_for_ctx(cls._ctx)['time_sum_s']

    @property
    def kernel_count(cls):
        return _stats_for_ctx(cls._ctx)['kernel_count']

    @property
    def mem_used(cls):
        return _stats_for_ctx(cls._ctx)['mem_used']

    @property
    def mem_used_per_device(cls):
        out = defaultdict(int)
        lib = _ffi.get_lib()
        for device_id in range(1, 9):
            used = int(lib.poly_ctx_mem_used_for_device(cls._ctx, device_id))
            if used:
                name = lib.poly_device_name(device_id).decode('utf-8').upper()
                out[name] = used
        return out


def _global_counters_class(ctx):
    class BoundGlobalCounters(metaclass=_GlobalCountersMeta):
        _ctx = ctx

        @classmethod
        def reset(cls):
            _ffi.get_lib().poly_ctx_reset_counters(cls._ctx)

    BoundGlobalCounters.__name__ = 'GlobalCounters'
    BoundGlobalCounters.__qualname__ = 'GlobalCounters'
    return BoundGlobalCounters


def _stats_for_ctx(ctx):
    s = _ffi.PolyCtxStats()
    rc = _ffi.get_lib().poly_ctx_stats(ctx, s)
    if rc != 0:
        raise RuntimeError('poly_ctx_stats failed')
    return {name: getattr(s, name) for name, _ in s._fields_}


def stats():
    """Return monotonically accumulated counters for the module default context."""
    return _stats_for_ctx(_default_ctx)


def collect():
    """Collect C graph storage retired by frontend finalizers."""
    if _ffi.get_lib().poly_ctx_collect(_default_ctx) != 0:
        raise RuntimeError('poly_ctx_collect failed')


def clear_schedule_cache():
    """Release schedule-cache ownership; collect() reclaims unowned graphs.

    Live Models/JITs keep their executions. New schedules may need rebuilding.
    Call only with no concurrent execution or unfinished device work.
    """
    if _ffi.get_lib().poly_schedule_cache_clear(_default_ctx) != 0:
        raise RuntimeError('schedule cache clear requires an idle runtime')


def _clear_caches(ctx):
    if _ffi.get_lib().poly_ctx_clear_caches(ctx) != 0:
        raise RuntimeError('cache clear requires an idle runtime')


def clear_caches():
    """Release cached schedules and compiled kernels on the idle default runtime."""
    _clear_caches(_default_ctx)


def _can_run_dtype(dtype):
    if dtype is None:
        return 'float32'
    if isinstance(dtype, DType):
        name = INVERSE_DTYPES_DICT.get(dtype.name, dtype.name)
    else:
        name = str(dtype).lower()
    return {
        'half': 'float16', 'float': 'float32', 'double': 'float64',
        'char': 'int8', 'uchar': 'uint8', 'short': 'int16', 'ushort': 'uint16',
        'int': 'int32', 'uint': 'uint32', 'long': 'int64', 'ulong': 'uint64',
    }.get(name, name)


def _can_run_op(op):
    s = str(op)
    out = []
    for ch in s:
        if ch.isupper():
            out.extend(['_', ch.lower()])
        elif ch == '-':
            out.append('_')
        else:
            out.append(ch)
    return ''.join(out).lower()


def _shape_array(shape, label):
    if shape is None:
        raise ValueError(f'can_run {label} is required')
    vals = [int(x) for x in shape]
    if any(x < 0 for x in vals):
        raise ValueError(f'can_run {label} contains a negative dimension')
    return vals


def _can_run_shape(op, shape, shapes):
    if shapes is not None:
        ss = [_shape_array(s, f'shapes[{i}]') for i, s in enumerate(shapes)]
        if not ss:
            raise ValueError('can_run shapes must be non-empty')
        if op in ('matmul', 'dot'):
            if len(ss) < 2 or len(ss[0]) < 2 or len(ss[1]) < 2:
                raise ValueError('can_run matmul shapes must be [[m,k],[k,n]]')
            return [ss[0][-2], ss[0][-1], ss[1][-1]]
        if op in ('triangular_solve', 'solve', 'lstsq'):
            if len(ss) < 2 or len(ss[0]) < 2 or len(ss[1]) < 1:
                raise ValueError(f'can_run {op} shapes must be [matrix_shape, rhs_shape]')
            if len(ss[1]) >= 2:
                return [ss[0][-2], ss[0][-1], ss[1][-1]]
            return [ss[0][-2], ss[0][-1]]
        return ss[0]
    return _shape_array(shape, 'shape')


def can_run(op=None, *, dtype='float32', shape=None, shapes=None, device='auto'):
    """Return whether the default context can lower a representative op/shape."""
    return _can_run_ctx(_default_ctx, op, dtype=dtype, shape=shape, shapes=shapes, device=device)


def _can_run_ctx(ctx, op=None, *, dtype='float32', shape=None, shapes=None, device='auto'):
    if op is None and (shape is not None or shapes is not None):
        raise ValueError('can_run shape queries require an op')
    lib = _ffi.get_lib()
    dtype_name = _can_run_dtype(dtype)
    dtype_id = lib.poly_dtype_id_by_name(dtype_name.encode('utf-8'))
    if dtype_id < 0:
        return False
    dev_id = lib.poly_device_by_name(str(device).encode('utf-8'))
    op_name = _can_run_op(op) if op is not None else 'add'
    dims = _can_run_shape(op_name, shape, shapes) if op is not None else [1]
    arr_t = ctypes.c_int64 * len(dims)
    arr = arr_t(*dims) if dims else None
    rc = lib.poly_can_run_op(ctx, dev_id, op_name.encode('utf-8'), dtype_id, arr, len(dims))
    if rc < 0:
        raise RuntimeError('can_run cannot prove this op/shape query')
    return rc == 1


def _bound_tensor_class(ctx, runtime):
    def live_ctx():
        runtime._check_live()
        return ctx

    def bind_defaults(kwargs):
        kwargs.setdefault('_ctx', live_ctx())
        if kwargs.get('device') is None:
            kwargs['device'] = runtime._device

    class RuntimeTensor(Tensor):
        def __init__(self, data=None, device=None, dtype=None, **kwargs):
            kwargs.setdefault('_ctx', live_ctx())
            super().__init__(data, runtime._device if device is None else device, dtype, **kwargs)

        @staticmethod
        def const(b=..., dtype=None, *, value=...):
            return Tensor.const(b, dtype, value=value, _ctx=live_ctx())

        @staticmethod
        def from_url(url, gunzip=False, **kwargs):
            bind_defaults(kwargs)
            return Tensor.from_url(url, gunzip=gunzip, **kwargs)

        @staticmethod
        def zeros(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.zeros(*shape, **kwargs)

        @staticmethod
        def ones(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.ones(*shape, **kwargs)

        @staticmethod
        def full(shape, fill_value, dtype=None, device=None, buffer=True, **kwargs):
            kwargs['device'] = device
            bind_defaults(kwargs)
            return Tensor.full(shape, fill_value, dtype, buffer=buffer, **kwargs)

        @staticmethod
        def invalids(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.invalids(*shape, **kwargs)

        @staticmethod
        def arange(start, stop=None, step=1, dtype=None, **kwargs):
            bind_defaults(kwargs)
            return Tensor.arange(start, stop, step, dtype, **kwargs)

        @staticmethod
        def rand(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.rand(*shape, **kwargs)

        @staticmethod
        def randn(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.randn(*shape, **kwargs)

        @staticmethod
        def kaiming_uniform(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.kaiming_uniform(*shape, **kwargs)

        @staticmethod
        def randint(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.randint(*shape, **kwargs)

        @staticmethod
        def randperm(n, **kwargs):
            bind_defaults(kwargs)
            return Tensor.randperm(n, **kwargs)

        @staticmethod
        def linspace(start, stop, steps, dtype=None, **kwargs):
            bind_defaults(kwargs)
            return Tensor.linspace(start, stop, steps, dtype, **kwargs)

        @staticmethod
        def eye(n, m=None, dtype=None, **kwargs):
            bind_defaults(kwargs)
            return Tensor.eye(n, m, dtype, **kwargs)

        @staticmethod
        def from_blob(ptr, shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.from_blob(ptr, shape, **kwargs)

        @staticmethod
        def empty(*shape, **kwargs):
            bind_defaults(kwargs)
            return Tensor.empty(*shape, **kwargs)

        @staticmethod
        def manual_seed(seed=0):
            _ffi.get_lib().poly_tensor_manual_seed(live_ctx(), int(seed))

    RuntimeTensor.__name__ = 'Tensor'
    RuntimeTensor.__qualname__ = 'Tensor'
    return RuntimeTensor


def _bound_runtime_call(runtime, function):
    @functools.wraps(function)
    def call(*args, **kwargs):
        runtime._check_live()
        selected = kwargs.get('runtime')
        if selected is not None and selected is not runtime:
            raise ValueError('constructor belongs to another Runtime')
        kwargs['runtime'] = runtime
        return function(*args, **kwargs)
    return call


def _bound_model_class(runtime):
    # Bind construction/import ownership, not the executable Python class.
    # from_program deliberately retains its private, device-bound context.
    class RuntimeModel(Model):
        __init__ = _bound_runtime_call(runtime, Model.__init__)

    for name in ('from_callable', 'from_tensors', 'from_bindings', 'load', 'from_bundle',
                 'from_ir', 'from_hf', 'from_gguf', 'from_onnx'):
        setattr(RuntimeModel, name, staticmethod(_bound_runtime_call(runtime, getattr(Model, name))))
    RuntimeModel.__name__ = 'Model'
    RuntimeModel.__qualname__ = 'Model'
    return RuntimeModel


class Runtime:
    """Explicit PolyCtx owner for device/context-scoped Python code."""

    def __init__(self, *, device='auto', logical=None, kernels=None, partition=None):
      lib = _ffi.get_lib()
      self._device = Device.canonicalize(None if str(device).lower() == 'auto' else device)
      self._ctx = _ffi.new_context()
      self._disposed = False
      try:
          policy = _normalize_logical_policy(logical)
          if partition is not None:
              if not isinstance(partition, str) or partition not in ('base', 'cost'):
                  raise ValueError("partition must be 'base' or 'cost'")
              if lib.poly_ctx_set_partition_policy(self._ctx, int(partition == 'cost')) != 0:
                  raise RuntimeError('failed to set partition policy')
          if kernels is not None:
              if not isinstance(kernels, bool):
                  raise TypeError('kernels must be a bool')
              if lib.poly_ctx_set_kernel_policy(self._ctx, int(kernels)) != 0:
                  raise RuntimeError('failed to set kernel policy')
          if policy is not None and lib.poly_ctx_set_logical_policy(self._ctx, policy) != 0:
              raise ValueError(f'invalid logical policy {logical!r}')
          dev_id = lib.poly_device_by_name(self._device.encode('utf-8'))
          if dev_id >= 0 and hasattr(lib, 'poly_ctx_set_preferred_device'):
              lib.poly_ctx_set_preferred_device(self._ctx, dev_id)
          self.Tensor = _bound_tensor_class(self._ctx, self)
          def runtime_variable(name, min_val, max_val):
              self._check_live()
              return Variable(name, min_val, max_val, _ctx=self._ctx)
          self.Variable = runtime_variable
          self.Model = _bound_model_class(self)
          self.Tokenizer = Tokenizer
          self.nn = nn._bind_runtime(self)
          self.optim = self.nn.optim
          self.linalg = linalg._bind_runtime(self)
          from . import models
          self.models = SimpleNamespace(**{
              name: _bound_runtime_call(self, getattr(models, name)) for name in models.__all__
          })
          class RuntimeTransformer(models.Transformer):
              __init__ = _bound_runtime_call(self, models.Transformer.__init__)
          for name in ('load', 'from_bundle', 'from_gguf'):
              setattr(RuntimeTransformer, name, staticmethod(
                  _bound_runtime_call(self, getattr(models.Transformer, name))))
          self.models.Transformer = RuntimeTransformer
          self.GlobalCounters = _global_counters_class(self._ctx)
          self.jit = functools.partial(jit, _runtime=self)
          self.compile = functools.partial(compile, _runtime=self)
      except BaseException:
          # Namespace construction can fail after the C context is allocated.
          self.dispose()
          raise

    def context(self, **kwargs):
      if set(kwargs) != {'LOGICAL'}:
          raise KeyError(next(iter(set(kwargs) - {'LOGICAL'}), 'LOGICAL'))
      runtime = self
      policy = _normalize_logical_policy(kwargs['LOGICAL'])

      class RuntimeContext:
          def __enter__(self):
              runtime._check_live()
              lib = _ffi.get_lib()
              self.old_policy = int(lib.poly_ctx_get_logical_policy(runtime._ctx))
              if policy is not None and lib.poly_ctx_set_logical_policy(runtime._ctx, policy) != 0:
                  raise ValueError(f"invalid logical policy {kwargs['LOGICAL']!r}")

          def __exit__(self, *_):
              if _ffi.get_lib().poly_ctx_set_logical_policy(runtime._ctx, self.old_policy) != 0:
                  raise RuntimeError('failed to restore logical policy')

      return RuntimeContext()

    def logical(self, mode):
      return self.context(LOGICAL=mode)

    def stats(self):
      self._check_live()
      return _stats_for_ctx(self._ctx)

    def collect(self):
      self._check_live()
      if _ffi.get_lib().poly_ctx_collect(self._ctx) != 0:
          raise RuntimeError('poly_ctx_collect failed')

    def load_extension(self, path):
      from .extension import Extension
      return Extension(self, path)

    def clear_caches(self):
      """Release cached schedules and kernels after device work finishes.

      Call collect() to reclaim unowned graphs. Future calls may recompile.
      """
      self._check_live()
      _clear_caches(self._ctx)

    def clear_schedule_cache(self):
      """Release this idle runtime's schedule-cache owners, without collecting."""
      self._check_live()
      if _ffi.get_lib().poly_schedule_cache_clear(self._ctx) != 0:
          raise RuntimeError('schedule cache clear requires an idle runtime')

    def can_run(self, op=None, *, dtype='float32', shape=None, shapes=None, device='auto'):
      self._check_live()
      return _can_run_ctx(self._ctx, op, dtype=dtype, shape=shape, shapes=shapes, device=device)

    def dispose(self):
      if _model_capture_active(self._ctx):
          raise RuntimeError('Runtime disposal is not allowed during Model capture')
      if not self._disposed:
          for extension in reversed(list(getattr(self, '_extensions', ()))):
              extension.dispose()
          _dispose_models_for_ctx(self._ctx)
          _dispose_jits_for_ctx(self._ctx)
          _dispose_tensors_for_ctx(self._ctx)
          _dispose_uops_for_ctx(self._ctx)
          _ffi.get_lib().poly_ctx_destroy(self._ctx)
          self._disposed = True
          self._ctx = None

    def _check_live(self):
      if self._disposed:
          raise RuntimeError('polygrad runtime has been disposed')

    def __enter__(self):
      self._check_live()
      return self

    def __exit__(self, exc_type, exc, tb):
      self.dispose()
      return False


def create(*, device='auto', logical=None, kernels=None, partition=None):
    """Create an explicit Polygrad runtime/context."""
    return Runtime(device=device, logical=logical, kernels=kernels, partition=partition)


__all__ = [
    'Tensor', 'Variable', 'BoundVariable', 'UOp', 'dtypes', 'Device', 'Model', 'nn', 'optim', 'linalg',
    'GlobalCounters', 'Context', 'LOGICAL', 'TRAINING', 'fetch', 'getenv', 'function',
    'CompiledCallable', 'Jit', 'TinyJit', 'JitError', 'Runtime', 'create',
    'compile', 'jit', 'stats', 'collect', 'clear_schedule_cache', 'clear_caches', 'can_run', 'Tokenizer', 'PolygradWarning',
]

try:
    __version__ = _pkg_version('polygrad')
except PackageNotFoundError:
    __version__ = '0+unknown'


def _initialize_default_ctx():
    global _default_ctx, GlobalCounters
    from . import helpers
    lib = _ffi.get_lib()
    ctx = _ffi.new_context()
    try:
        counters = _global_counters_class(ctx)
        atexit.register(_dispose_default_ctx)
    except BaseException:
        lib.poly_ctx_destroy(ctx)
        raise
    # Publish one owner and the same counter class on both public import paths.
    _default_ctx = ctx
    GlobalCounters = helpers.GlobalCounters = counters


_initialize_default_ctx()
