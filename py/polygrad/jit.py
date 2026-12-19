"""JIT capture/replay for raw Tensor functions."""

import functools
import ctypes
import time

from . import _ffi
from .runtime.owners import ContextOwners
from .tensor import BoundVariable, Tensor, Variable, all_tensors, _jit_author as _author
from polygrad.uop.ops import UOp


def _active_capture():
    return getattr(_author, 'jit', None)


_live_jits = ContextOwners()


class JitError(RuntimeError):
    pass


def _ret_tensors(ret):
    if ret is None:
        return []
    if isinstance(ret, Tensor):
        return [ret]
    if isinstance(ret, (tuple, list)):
        out = []
        for item in ret:
            out.extend(_ret_tensors(item))
        return out
    if isinstance(ret, dict):
        out = []
        for item in ret.values():
            out.extend(_ret_tensors(item))
        return out
    raise JitError(f'JIT return contains non-Tensor value of type {type(ret).__name__}')


def _realize_return(ret, ctx=None):
    tensors = _ret_tensors(ret)
    if ctx is not None and any(t._ctx != ctx for t in tensors):
        raise JitError('JIT outputs must share the bound Runtime')
    if tensors:
        tensors[0].realize(*tensors[1:])
    return tensors


def _input_tensors(args, kwargs):
    inputs = []
    names = []

    def add(name, value, dedup):
        if isinstance(value, Tensor) and (not dedup or not any(value is x for x in inputs)):
            names.append(name)
            inputs.append(value)

    for i, arg in enumerate(args):
        add(i, arg, False)
    for name in sorted(kwargs):
        add(name, kwargs[name], False)

    for value in list(args) + [kwargs[k] for k in sorted(kwargs)]:
        if isinstance(value, dict):
            iterable = value.values()
        elif isinstance(value, (tuple, list)):
            iterable = value
        else:
            iterable = ()
        for item in iterable:
            add(f'container:{len(inputs)}', item, True)

    return names, inputs


def _bound_var_items(args, kwargs, ctx):
    values = list(args) + [kwargs[k] for k in sorted(kwargs)]
    for value in list(values):
        if isinstance(value, dict):
            values.extend(value.values())
        elif isinstance(value, (tuple, list)):
            values.extend(value)

    out = []
    seen = {}
    for value in values:
        if isinstance(value, Variable):
            raise JitError('JIT variables must be bound')
        if not isinstance(value, BoundVariable):
            continue
        if value._ctx != ctx:
            raise JitError('JIT variables must share the bound Runtime')
        raw = int(value.variable.uop.raw)
        val = int(value.value)
        if raw in seen:
            if seen[raw] != val:
                raise JitError('conflicting JIT variable bindings')
            continue
        seen[raw] = val
        out.append((value.variable.uop.raw, val))
    return out


def _raw_int(raw):
    return 0 if raw is None else int(raw)


def _dispose_jits_for_ctx(ctx):
    """Drop retained C captures before their owning PolyCtx is destroyed."""
    _live_jits.dispose(ctx, lambda jit: jit.reset())


def _merge_var_bindings(*binding_lists):
    out = []
    seen = {}
    for bindings in binding_lists:
        for raw, value in bindings:
            key = _raw_int(raw)
            val = int(value)
            if key in seen:
                if seen[key] != val:
                    raise JitError('conflicting JIT variable bindings')
                continue
            seen[key] = val
            out.append((raw, val))
    return out


def _var_binding_array(bindings):
    n = len(bindings)
    arr = (_ffi.PolyVarBinding * max(1, n))()
    for i, (raw, value) in enumerate(bindings):
        if not isinstance(value, int) or not -(1 << 63) <= value < (1 << 63):
            raise JitError('binding value exceeds the signed64 C runtime domain')
        arr[i].var = raw
        arr[i].value = value
    return arr, n


def _check_input_status(status, ctx=None):
    if status == -2:
        raise JitError('duplicate inputs to JIT')
    if status == -3:
        raise JitError('args mismatch in JIT')
    if status != 0:
        raise _ffi.context_exception(ctx, 'JIT input preparation or replay failed', JitError)


def _shape_key_and_bindings(shape):
    key = []
    bindings = []
    lib = _ffi._lib
    for dim in shape:
        if isinstance(dim, int):
            key.append(('i', int(dim)))
            continue
        if not isinstance(dim, UOp) or not dim.raw:
            raise JitError(f'unsupported symbolic shape dimension {dim!r}')
        var = lib.poly_uop_unbind_var(dim.raw)
        if var:
            key.append(('v', _raw_int(var)))
            value = ctypes.c_int64()
            if lib.poly_uop_bind_value(dim.raw, ctypes.byref(value)) == 0:
                bindings.append((var, int(value.value)))
        else:
            key.append(('u', _raw_int(dim.raw)))
    return tuple(key), bindings


def _input_shape(t):
    # Pinned TinyJit keys inputs from the current Tensor.uop. Polygrad's
    # current/parity root is physical; logical is export/re-placement only.
    raw = _ffi._lib.poly_tensor_uop(t._tensor)
    from .tensor import _shape_from_uop
    return _shape_from_uop(t._ctx, raw)


def _input_info(names, inputs, explicit_var_bindings):
    tensor_info = []
    shape_bindings = []
    for t in inputs:
        shape_key, binds = _shape_key_and_bindings(_input_shape(t))
        shape_bindings.extend(binds)
        tensor_info.append((shape_key, t.dtype, t.device))
    var_bindings = _merge_var_bindings(explicit_var_bindings, shape_bindings)
    signature = (
        tuple(names),
        tuple(tensor_info),
        tuple(_raw_int(raw) for raw, _ in var_bindings),
    )
    return signature, tuple(_raw_int(raw) for raw, _ in _merge_var_bindings(shape_bindings))


def _tensor_array(inputs):
    n = len(inputs)
    arr = (_ffi._ptr * max(1, n))()
    for i, t in enumerate(inputs):
        if not t._tensor:
            raise JitError('JIT input Tensor has been disposed')
        arr[i] = t._tensor
    return arr, n


def _live_tensor_array(ctx):
    live, stale = [], []
    ctx_key = _raw_int(ctx)
    for tref in list(all_tensors):
        tensor = tref()
        if tensor is None:
            stale.append(tref)
        elif tensor._tensor and _raw_int(tensor._ctx) == ctx_key:
            live.append(tensor)
    for tref in stale:
        all_tensors.pop(tref, None)
    return _tensor_array(live)


class TinyJit:
    """Tinygrad-style capture/replay wrapper for Tensor functions.

    First call runs normally, second call captures returned tensor realization,
    and later calls replay the captured schedules with current input BUFFERs.
    """

    def __init__(self, fxn, *, prune=False, _runtime=None):
        if fxn is None:
            raise TypeError('TinyJit requires a function')
        functools.update_wrapper(self, fxn)
        self.fxn = fxn
        self._runtime = _runtime
        self.prune = bool(prune)
        self.cnt = 0
        self.captured = False
        self.ret = None
        self.signature = None
        self._shape_binding_keys = ()
        self._jit = None
        self._ctx = None
        self.call_count = 0
        self.replay_count = 0
        self.last_call_ms = 0.0

    def reset(self):
        if self._jit:
            _ffi._lib.poly_jit_free(self._jit)
        self._jit = None
        self._ctx = None
        self.cnt = 0
        self.captured = False
        self.ret = None
        self.signature = None
        self._shape_binding_keys = ()
        self.call_count = 0
        self.replay_count = 0
        self.last_call_ms = 0.0

    @property
    def schedule_count(self):
        if not self._jit:
            return 0
        return int(_ffi._lib.poly_jit_schedule_count(self._jit))

    def stats(self):
        return {
            'captured': self.captured,
            'prune': self.prune,
            'call_count': self.call_count,
            'replay_count': self.replay_count,
            'last_call_ms': self.last_call_ms,
            'schedule_count': self.schedule_count,
        }

    def __del__(self):
        try:
            if self._jit:
                _ffi._lib.poly_jit_free(self._jit)
        except Exception:
            pass

    def __get__(self, obj, objtype):
        return functools.partial(self.__call__, obj)

    def _raise_args_mismatch(self, names, inputs, explicit_var_bindings):
        # Current metadata is only needed for diagnostics after rejection.
        signature, _ = _input_info(names, inputs, explicit_var_bindings)
        raise JitError(f'args mismatch in JIT: expected {self.signature}, got {signature}')

    def __call__(self, *args, **kwargs):
        if self._runtime is not None:
            self._runtime._check_live()
        start = time.perf_counter()
        replayed = False
        # A positional Tensor list already has the required order, including
        # duplicate inputs. Native admission checks their current buffers.
        positional = not kwargs and all(isinstance(t, Tensor) for t in args)
        names, inputs = (range(len(args)), args) if positional else _input_tensors(args, kwargs)
        if self._runtime is not None and any(t._ctx != self._runtime._ctx for t in inputs):
            raise JitError('JIT inputs must share the bound Runtime')
        # Zero-input programs use the ordinary Tensor factory's context.
        # An isolated context must own the JIT explicitly via Runtime.jit.
        if self._runtime is not None:
            ctx = self._runtime._ctx
        elif inputs:
            ctx = inputs[0]._ctx
        else:
            from . import _default_ctx
            ctx = _default_ctx
        explicit_var_bindings = () if positional else _bound_var_items(args, kwargs, ctx)
        arr, n = _tensor_array(inputs)
        if self.cnt < 2 and inputs:
            _check_input_status(_ffi._lib.poly_jit_prepare_inputs(inputs[0]._ctx, arr, n, True), inputs[0]._ctx)

        if self.cnt == 0:
            # Preserve explicit/shape Variable conflict rejection before the
            # first user callback, before a C capture owns its input signature.
            _input_info(names, inputs, explicit_var_bindings)
            ret = self.fxn(*args, **kwargs)
            _realize_return(ret, ctx)
        elif self.cnt == 1:
            sig, shape_binding_keys = _input_info(names, inputs, explicit_var_bindings)
            # Match tinygrad/engine/jit.py:278-284: reject nested capture
            # before allocating or replacing this wrapper's private C JIT.
            if _active_capture() is not None:
                raise RuntimeError('having TinyJit inside another TinyJit is not supported')
            if any(t._ctx != ctx for t in inputs):
                raise JitError('JIT inputs must share one PolyCtx')

            try:
                self._jit = _ffi._lib.poly_jit_new(ctx)
                if not self._jit:
                    raise _ffi.context_exception(ctx, 'poly_jit_new failed', JitError)
                self._ctx = ctx
                _live_jits.add(ctx, self)
                if _ffi._lib.poly_jit_set_prune(self._jit, self.prune) != 0:
                    raise _ffi.context_exception(ctx, 'poly_jit_set_prune failed', JitError)
                if _ffi._lib.poly_jit_set_strict_shapes(self._jit, True) != 0:
                    raise _ffi.context_exception(ctx, 'poly_jit_set_strict_shapes failed', JitError)
                if _ffi._lib.poly_jit_begin_capture(self._jit, arr, n) != 0:
                    raise _ffi.context_exception(ctx, 'poly_jit_begin_capture failed', JitError)
                _author.jit = self
                ret = self.fxn(*args, **kwargs)
                _realize_return(ret, ctx)
                live_arr, n_live = _live_tensor_array(ctx)
                if _ffi._lib.poly_jit_end_capture(self._jit, live_arr, n_live) != 0:
                    raise _ffi.context_exception(ctx, "didn't JIT anything", JitError)
                self.ret = ret
                self.signature = sig
                self._shape_binding_keys = shape_binding_keys
                self.captured = True
            except BaseException:
                # free also detaches this handle if native capture is still active.
                # Preserve cnt=1 so an interrupted call can retry capture.
                _ffi._lib.poly_jit_free(self._jit)
                self._jit = self._ctx = None
                raise
            finally:
                _author.jit = None
        else:
            if not self.captured or not self._jit:
                raise JitError('JIT has not captured')
            # Python owns argument names and explicit Variable arguments. C
            # validates the current Tensor views (including their variables)
            # and extracts current shape bindings. The captured keys here only
            # preserve the language-level explicit/implicit binding signature.
            # Capture already deduplicated shape bindings. Only explicit
            # arguments can add keys or require a binding array at replay.
            keys = self._shape_binding_keys
            if explicit_var_bindings:
                keys = tuple(dict.fromkeys(tuple(_raw_int(raw) for raw, _ in explicit_var_bindings) + keys))
            if tuple(names) != self.signature[0] or keys != self.signature[2]:
                self._raise_args_mismatch(names, inputs, explicit_var_bindings)
            if explicit_var_bindings:
                var_arr, n_vars = _var_binding_array(explicit_var_bindings)
                status = _ffi._lib.poly_jit_run_with_vars(self._jit, arr, n, var_arr, n_vars)
            else:
                status = _ffi._lib.poly_jit_run(self._jit, arr, n)
            if status != 0:
                if status == -3:
                    self._raise_args_mismatch(names, inputs, explicit_var_bindings)
                _check_input_status(status, self._ctx)
            ret = self.ret
            replayed = True

        self.cnt += 1
        self.call_count += 1
        if replayed:
            self.replay_count += 1
        self.last_call_ms = (time.perf_counter() - start) * 1000.0
        return ret


# Compatibility name retained for Polygrad's existing Python surface. Pinned
# tinygrad/engine/jit.py:246 names the shared capture/replay concept TinyJit.
Jit = TinyJit


def jit(fxn=None, *, prune=False, _runtime=None):
    if fxn is None:
        return lambda f: TinyJit(f, prune=prune, _runtime=_runtime)
    return TinyJit(fxn, prune=prune, _runtime=_runtime)


class CompiledCallable:
    """Explicit wrapper around the same tinygrad-style JIT capture/replay path.

    Construction performs the normal first run and second capture run. Later
    calls replay the captured schedules through the wrapped TinyJit object.
    """

    def __init__(self, jit_obj, compile_ms, input_count):
        self._jit = jit_obj
        self.compile_ms = float(compile_ms)
        self.input_count = int(input_count)
        self.last_run_ms = 0.0
        self.run_count = 0
        self.disposed = False

    @property
    def schedule_count(self):
        return 0 if self.disposed else self._jit.schedule_count

    def stats(self):
        return {
            'captured': not self.disposed and self._jit.captured,
            'capture_runs': 2,
            'compile_ms': self.compile_ms,
            'last_run_ms': self.last_run_ms,
            'run_count': self.run_count,
            'call_count': self.run_count,
            'schedule_count': self.schedule_count,
            'input_count': self.input_count,
        }

    def run(self, inputs):
        if self.disposed:
            raise JitError('compiled callable has been disposed')
        if isinstance(inputs, Tensor):
            args = (inputs,)
        elif isinstance(inputs, (tuple, list)):
            args = tuple(inputs)
        else:
            raise TypeError('CompiledCallable.run requires a Tensor or sequence of Tensors')

        start = time.perf_counter()
        ret = self._jit(*args)
        self.last_run_ms = (time.perf_counter() - start) * 1000.0
        self.run_count += 1
        return ret

    def __call__(self, *inputs):
        return self.run(inputs)

    def dispose(self):
        if self.disposed:
            return
        self._jit.reset()
        self.disposed = True


def compile(fxn, sample_inputs, *, prune=False, _runtime=None):
    """Warm and capture a Jit function, returning an explicit replay wrapper."""
    if not callable(fxn):
        raise TypeError('compile requires a function')
    if isinstance(sample_inputs, Tensor):
        args = (sample_inputs,)
    elif isinstance(sample_inputs, (tuple, list)):
        args = tuple(sample_inputs)
    else:
        raise TypeError('compile requires a Tensor or sequence of Tensors')

    j = TinyJit(fxn, prune=prune, _runtime=_runtime)
    start = time.perf_counter()
    j(*args)
    j(*args)
    compile_ms = (time.perf_counter() - start) * 1000.0
    if not j.captured or j.schedule_count <= 0:
        j.reset()
        raise JitError("didn't JIT anything")
    return CompiledCallable(j, compile_ms, len(args))
