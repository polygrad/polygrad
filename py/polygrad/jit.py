"""JIT capture/replay for raw Tensor functions."""

import copy
import inspect
import struct
import types
import weakref

import numpy as np
import functools
import dataclasses
import ctypes
import time

from . import _ffi
from .helpers import JIT, TRAINING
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


def _input_tensors(args, kwargs, orders=None, capture=False):
    inputs, variables, names = [], [], []
    active = set()

    def visit(path, obj):
        if isinstance(obj, Tensor):
            names.append(path)
            inputs.append(obj)
        elif isinstance(obj, (Variable, BoundVariable)):
            names.append((path, 'var'))
            variables.append(obj)
        elif isinstance(obj, np.generic):
            names.append((path, type(obj), obj.dtype, obj.tobytes()))
        elif isinstance(obj, np.ndarray) and JIT.value:
            raise JitError('mutable NumPy inputs must be passed as Tensors')
        elif type(obj) in (str, bytes, int, float, bool, type(None)):
            value = struct.pack('d', obj) if type(obj) is float else obj
            names.append((path, type(obj), value))
        else:
            if id(obj) in active:
                raise JitError('cyclic JIT input')
            active.add(id(obj))
            if isinstance(obj, dict):
                # Replay by captured keys. A valid dict may contain mutually
                # incomparable keys, and insertion order can change per call.
                # Python dictionary equality conflates True, 1 and 1.0.
                names.append((path, type(obj), frozenset((type(k), k) for k in obj)))
                if orders is None:
                    keys = obj
                elif capture:
                    keys = orders[path] = tuple(obj)
                else:
                    keys = orders.get(path)
                    if keys is None or len(keys) != len(obj):
                        raise JitError('args mismatch in JIT dictionary keys')
                for k in keys:
                    if k not in obj:
                        raise JitError('args mismatch in JIT dictionary keys')
                    visit((path, type(obj), k), obj[k])
            elif isinstance(obj, (tuple, list)):
                names.append((path, type(obj), len(obj)))
                for k, item in enumerate(obj):
                    visit((path, type(obj), k), item)
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for f in dataclasses.fields(obj):
                    visit((path, type(obj), f.name), getattr(obj, f.name))
            active.remove(id(obj))

    for i, arg in enumerate(args):
        visit(i, arg)
    for name in sorted(kwargs):
        visit(name, kwargs[name])
    return names, inputs, variables


def _output_aliases(jit, outputs, inputs):
    lib = _ffi._lib
    def base(t):
        return lib.poly_tensor_jit_view_base(t._tensor)
    slots = {base(t): i for i, t in enumerate(inputs)}
    aliases = {}
    for t in outputs:
        slot = slots.get(base(t))
        if slot is None:
            if lib.poly_jit_register_output(jit, t._tensor, -1) < 0:
                raise JitError('cannot register JIT result')
            continue
        if id(t) in aliases:
            continue
        # A child library may return a retained argument in a distinct wrapper.
        # The caller owns that reference and may release it between replays.
        source = inputs[slot]
        owner = t is not source and t._tensor == source._tensor
        view = lib.poly_jit_register_output(jit, t._tensor, slot) if t._tensor != source._tensor else None
        if view is not None and view <= 0:
            raise JitError('cannot register JIT input view')
        aliases[id(t)] = (slot, owner, view)
    return aliases


def _replay_return(value, aliases):
    if isinstance(value, Tensor):
        return aliases.get(id(value), value)
    if isinstance(value, dict):
        return type(value)((k, _replay_return(v, aliases)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        items = [_replay_return(v, aliases) for v in value]
        return type(value)(*items) if hasattr(value, '_fields') else type(value)(items)
    return value


def _bound_var_items(values, ctx):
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
    for dim in shape:
        if isinstance(dim, int):
            key.append(('i', int(dim)))
            continue
        if not isinstance(dim, UOp) or not dim.raw:
            raise JitError(f'unsupported symbolic shape dimension {dim!r}')
        # A dimension such as 2*n carries the binding below its root.
        unbound = {}
        for node in dim.toposort():
            if node.is_bound_var:
                var, value = node.unbind()
                bindings.append((var.raw, value))
                unbound[node] = var
        expr = dim.substitute(unbound) if unbound else dim
        key.append(('v' if expr.is_variable else 'u', _raw_int(expr.raw)))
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
    # ctypes only stores addresses. Keep cyclic Tensor owners alive through
    # end_capture even if Python collects between the two calls.
    handles, count = _tensor_array(live)
    handles._owners = live
    return handles, count


class _ReceiverCapture:
    # A model owns its capture. Never keep the receiver alive via a bound
    # callable, or let state traversal and checkpoint copies see native state.
    __slots__ = ('owner', 'jit')

    def __init__(self, owner, jit):
        self.owner = weakref.ref(owner)
        self.jit = jit

    def __reduce__(self):
        return type(None), ()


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
        self._aliases = {}
        self._dict_orders = {}
        self._warmup = {}
        self._grad_bindings = []
        self._fields = ()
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
        self._aliases = {}
        self._dict_orders = {}
        self._warmup = {}
        self._grad_bindings = []
        self._fields = ()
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

    def __copy__(self):
        return TinyJit(self.fxn, prune=self.prune, _runtime=self._runtime)

    def __deepcopy__(self, memo):
        # The callable can be a bound method on the object being copied.
        new = memo[id(self)] = TinyJit.__new__(TinyJit)
        new.__init__(copy.deepcopy(self.fxn, memo), prune=self.prune, _runtime=self._runtime)
        return new

    def __reduce__(self):
        raise TypeError('cannot pickle a JIT capture')

    def __get__(self, obj, objtype):
        if obj is None:
            return self
        # Keep the receiver in the arguments for dataclass Tensor binding.
        attrs = getattr(obj, '__dict__', None)
        if attrs is not None:
            key = f'_polygrad_jit_{id(self)}'
            held = attrs.get(key)
            if held is None or held.owner() is not obj:
                try:
                    held = _ReceiverCapture(obj, self.__copy__())
                    held.jit._method = not dataclasses.is_dataclass(obj)
                except TypeError:
                    return functools.partial(self.__copy__(), obj)
                attrs[key] = held
            return functools.partial(held.jit, obj)

        # Slotted receivers may be unhashable or compare equal. Verify
        # identity even when Python has recycled an earlier object's id.
        table = self.__dict__.setdefault('_slot_jits', {})
        key = id(obj)
        entry = table.get(key)
        if entry is None or entry[0]() is not obj:
            def drop(ref):
                if table.get(key, (None,))[0] is ref:
                    del table[key]
            try:
                owner = weakref.ref(obj, drop)
            except TypeError:
                # No safe place to persist a capture without retaining obj.
                return functools.partial(self.__copy__(), obj)
            entry = table[key] = (owner, self.__copy__())
            entry[1]._method = not dataclasses.is_dataclass(obj)
        return functools.partial(entry[1], obj)

    _method = False

    def _prepare_writes(self, ctx):
        # Warmup values must not become initializers that run on every replay.
        # Keep only weak references until capture, so dead temporaries disappear.
        live = [t for ref in self._warmup.values()
                if (t := ref()) is not None and t._tensor and t._ctx == ctx]
        if not live:
            return
        live[0].realize(*live[1:])
        split = []
        for t in live:
            status = _ffi._lib.poly_tensor_prepare_host_write(ctx, t._tensor)
            if status < 0:
                raise JitError('could not isolate JIT state')
            if status:
                split.append(t)
        if split:
            split[0].realize(*split[1:])

    def _bind_accumulator(self, target):
        self._grad_bindings.append((weakref.ref(target), weakref.ref(target._grad)))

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
        values = args[1:] if self._method else args
        for key, ref in self._fields:
            expected = ref()
            if expected is None or getattr(args[0], key, None) is not expected:
                self.reset()
                break
        positional = not kwargs and all(isinstance(t, Tensor) for t in values)
        names, inputs, variables = (range(len(values)), values, ()) if positional else _input_tensors(
            values, kwargs, self._dict_orders if JIT.value and self.cnt else None, self.cnt == 1)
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
        if not JIT.value:
            ret = self.fxn(*args, **kwargs)
            _realize_return(ret, ctx)
            return ret
        if self.captured and self._training != bool(TRAINING):
            raise JitError('JIT training mode changed since capture; reset or use separate JITs')
        explicit_var_bindings = _bound_var_items(variables, ctx) if variables else ()
        arr, n = _tensor_array(inputs) if inputs else (None, 0)
        if self.cnt < 2 and inputs:
            _check_input_status(_ffi._lib.poly_jit_prepare_inputs(inputs[0]._ctx, arr, n, True), inputs[0]._ctx)

        if self.cnt == 0:
            # Preserve explicit/shape Variable conflict rejection before the
            # first user callback, before a C capture owns its input signature.
            _input_info(names, inputs, explicit_var_bindings)
            previous = getattr(_author, 'warmup', None)
            _author.warmup = self._warmup
            try:
                ret = self.fxn(*args, **kwargs)
                _realize_return(ret, ctx)
            finally:
                _author.warmup = previous
        elif self.cnt == 1:
            sig, shape_binding_keys = _input_info(names, inputs, explicit_var_bindings)
            # Match tinygrad/engine/jit.py:278-284: reject nested capture
            # before allocating or replacing this wrapper's private C JIT.
            if _active_capture() is not None:
                raise RuntimeError('having TinyJit inside another TinyJit is not supported')
            if any(t._ctx != ctx for t in inputs):
                raise JitError('JIT inputs must share one PolyCtx')

            try:
                self._grad_bindings.clear()
                self._prepare_writes(ctx)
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
                self._training = bool(TRAINING)
                _author.jit = self
                ret = self.fxn(*args, **kwargs)
                outputs = _realize_return(ret, ctx)
                aliases = _output_aliases(self._jit, outputs, inputs)
                live_arr, n_live = _live_tensor_array(ctx)
                if _ffi._lib.poly_jit_end_capture(self._jit, live_arr, n_live) != 0:
                    raise _ffi.context_exception(ctx, 'JIT capture failed', JitError)
                if self._method:
                    # co_names also includes attributes of other operands. Do
                    # not invoke unrelated receiver properties during capture.
                    fields = []
                    for key in self.fxn.__code__.co_names:
                        value = inspect.getattr_static(args[0], key, None)
                        if isinstance(value, types.MemberDescriptorType):
                            value = getattr(args[0], key, None)
                        if isinstance(value, Tensor):
                            fields.append((key, weakref.ref(value)))
                    self._fields = tuple(fields)
                slots = {id(t): i for i, t in enumerate(inputs)}
                self._grad_bindings = [(owner, ref, slots.get(id(ref())))
                                       for owner, ref in self._grad_bindings if ref() is not None]
                self._warmup.clear()
                self._aliases = aliases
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
            for owner, ref, slot in self._grad_bindings:
                target = owner()
                expected = ref() if slot is None else inputs[slot]
                if target is not None and (expected is None or not expected._tensor or target._grad is not expected):
                    raise JitError('captured gradient changed since capture; reset the JIT')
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
            if self._aliases:
                aliases = {}
                for key, (slot, owner, view) in self._aliases.items():
                    source = inputs[slot]
                    if owner:
                        # A retained extension result transfers one reference per call.
                        aliases[key] = source._make_result_from_core(_ffi._lib.poly_tensor_retain(source._tensor), None)
                        continue
                    if view is None:
                        aliases[key] = source
                        continue
                    core = _ffi._lib.poly_jit_take_output(self._jit, view)
                    if not core:
                        raise JitError('cannot rebind JIT input view')
                    aliases[key] = source._make_result_from_core(core, None)
                ret = _replay_return(ret, aliases)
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
