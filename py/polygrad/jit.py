"""JIT capture/replay for raw Tensor functions."""

import copy
import functools
import dataclasses
import ctypes
import time
import weakref
from types import MethodType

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


_SCALARS = frozenset((int, float, bool, complex, str, bytes, type(None)))


def _input_tensors(args, kwargs):
    inputs, variables, names = [], [], []
    active = set()

    def visit(path, obj, static=True):
        if isinstance(obj, Tensor):
            names.append(path)
            inputs.append(obj)
        elif isinstance(obj, (Variable, BoundVariable)):
            names.append((path, 'var'))
            variables.append(obj)
        elif static and (type(obj) in _SCALARS or
                         (type(obj).__module__ == 'numpy' and getattr(obj, 'ndim', None) == 0)):
            # Scalars are baked into the trace. Include the type and the sign of zero.
            names.append((path, type(obj), repr(obj)))
        else:
            if isinstance(obj, dict):
                children = sorted(obj.items(), key=lambda kv: (type(kv[0]).__name__, repr(kv[0])))
            elif isinstance(obj, (tuple, list)):
                children = enumerate(obj)
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                # Mutable receiver metadata (such as call counters) isn't an argument.
                static = False
                children = ((f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj))
            else:
                return
            if id(obj) in active:
                raise JitError('cyclic JIT input')
            active.add(id(obj))
            for key, value in children:
                visit((path, type(obj), key), value, static)
            active.remove(id(obj))

    for i, arg in enumerate(args):
        visit(i, arg)
    for name in sorted(kwargs) if kwargs else ():
        visit(name, kwargs[name])
    return names, inputs, variables


def _output_aliases(outputs, inputs):
    lib = _ffi._lib
    def base(t):
        return lib.poly_tensor_jit_view_base(t._tensor)
    slots = {base(t): i for i, t in enumerate(inputs)}
    aliases = {}
    for t in outputs:
        slot = slots.get(base(t))
        if slot is None or id(t) in aliases:
            continue
        # A child library may return a retained argument in a distinct wrapper.
        # The caller owns that reference and may release it between replays.
        source = inputs[slot]
        owner = t is not source and t._tensor == source._tensor
        view = copy.copy(t) if t._tensor != source._tensor else None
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


def _rebind_outputs(outputs, inputs, explicit):
    # Captured storage is reused, but the views exposed to subsequent operations
    # must refer to the current invocation's dimensions in both root domains.
    bindings = dict(_merge_var_bindings(explicit, *(_shape_key_and_bindings(_input_shape(t))[1] for t in inputs)))
    for tensor in outputs:
        roots = (tensor.uop_logical, tensor.uop_physical)
        replacements = {}
        for root in roots:
            if root is None:
                continue
            for node in root.toposort(enter_calls=False):
                if node.is_bound_var:
                    var, old = node.unbind()
                    if var.raw in bindings and bindings[var.raw] != old:
                        replacements[node] = var.bind(bindings[var.raw])
        if replacements:
            from .tensor import _device_id, _POLY_TENSOR_VALUE
            logical, physical = (r.substitute(replacements).raw if r is not None else None for r in roots)
            if _ffi._lib.poly_tensor_replace_roots(tensor._ctx, tensor._tensor, logical, physical,
                                                   _POLY_TENSOR_VALUE, _device_id(tensor._device)):
                raise JitError('cannot rebind symbolic JIT output')
            tensor._shape_override = None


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
        bool(TRAINING.value),
    )
    return signature, tuple(_raw_int(raw) for raw, _ in _merge_var_bindings(shape_bindings))


def _tensor_array(inputs):
    n = len(inputs)
    arr = (_ffi._ptr * n)()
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
        self._jit = None
        self.reset()

    def _invoke(self, inputs, args, kwargs):
        if not self.call_count:
            self._grad_inputs = {}
        _author.effects = self
        try:
            ret = self.fxn(*args, **kwargs)
            if not self.call_count:
                # A batch may be passed or closed over. Only arguments need
                # position-based rebinding as the caller rotates batches.
                positions = {id(t): i for i, t in enumerate(inputs)}
                slots, frozen = [], []
                for k, ref in self._grads.items():
                    t = ref()
                    if t is None or not t._tensor:
                        continue
                    clear = self._grad_inputs.get(k, False)
                    if clear is None:
                        t._grad = None
                        if k in positions:
                            slots.append((positions[k], None))
                        else:
                            frozen.append(ref)
                        continue
                    if t._grad is not None:
                        self._record_effect(t)
                    if k in positions:
                        slots.append((positions[k], (clear, t._grad is not None)))
                self._grad_inputs = slots, frozen
                self._grads.clear()
            else:
                offset = -1
                for i, slot in reversed(self._grad_inputs[0]):
                    if slot is None:
                        continue
                    x = inputs[i]
                    self._grads.pop(id(x), None)
                    clear, keep = slot
                    if clear and keep and x._grad is not None:
                        x._grad = inputs[offset].assign(x._grad)
                    if x._grad is not (inputs[offset] if keep else None):
                        raise JitError('input gradient changed during capture')
                    offset -= 1
                # A slot cleared before its first read is an output. Publish
                # its final value (possibly clipped) only after replay succeeds.
                for k in tuple(self._grad_outputs):
                    entry = self._grads.pop(k, None)
                    if entry and (t := entry[0]()) is not None:
                        self._grad_outputs[k] = (entry[0], t._grad)
                    else:
                        del self._grad_outputs[k]
                self._grads = {k: v for k, v in self._grads.items() if v is not None}
                for k, (ref, _) in self._grads.items():
                    if (t := ref()) is not None and t._grad is None:
                        self._grads[k] = (ref, None)
            return ret
        finally:
            _author.effects = None

    def _record_effect(self, t):
        status = _ffi._lib.poly_jit_record_effect(t._ctx, t._tensor, t._grad._tensor)
        if status < 0:
            raise JitError('failed to record gradient')
        return status

    def _record_grad(self, t, fresh):
        k = id(t)
        if not self.call_count:
            if not fresh and k not in self._grads:
                self._grad_inputs.setdefault(k, False)
            # Bind a requested reduction before clipping can replace the
            # slot. Its layout must match capture on the first step too.
            if self._grad_inputs.get(k) is not None:
                self._record_effect(t)
            self._grads[k] = weakref.ref(t)
        elif self._record_effect(t) and k not in self._grads:
            self._grads[k] = (weakref.ref(t), weakref.ref(t._grad))

    def _training_step(self, ctx, targets=()):
        # Warmup builds lazy derivatives. None marks a candidate to drop,
        # False a requested accumulator, True a reset before backward.
        # Reading the slot later in the callback can still request it.
        if not self.call_count:
            from .nn.optim import _parameter_ids
            keep = _parameter_ids(ctx)
            keep.update(map(id, targets))
            for k in self._grads:
                if self._grad_inputs.get(k) is None:
                    self._grad_inputs[k] = False if k in keep else None

    def __copy__(self):
        return type(self)(self.fxn, prune=self.prune, _runtime=self._runtime)

    def __deepcopy__(self, memo):
        # A capture owns native state bound to the original callable.
        ret = memo[id(self)] = type(self).__new__(type(self))
        ret.__init__(copy.deepcopy(self.fxn, memo), prune=self.prune, _runtime=self._runtime)
        return ret

    def reset(self):
        if self._jit:
            _ffi._lib.poly_jit_free(self._jit)
        self._jit = None
        self._ctx = None
        self._receivers = {}
        self._retired_calls = 0
        self.captured = False
        self.ret = None
        self._grads = {}
        self._grad_inputs = {}
        self._grad_outputs = {}
        self._aliases = {}
        self._symbolic_outputs = ()
        self.signature = None
        self._shape_binding_keys = ()
        self.call_count = 0
        self.replay_count = 0
        self.last_call_ms = 0.0

    @property
    def cnt(self):
        # The class descriptor counts calls across receivers. Each
        # capture advances from its own call_count, including after reset.
        return self.call_count + self._retired_calls + sum(j.call_count for _, j in self._receivers.values())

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
        if obj is None:
            return self
        # Identity, not equality, selects the weights. Keep the receiver out
        # of its cached callable so deleting a layer releases its capture.
        cache, key = self._receivers, id(obj)
        if key in cache:
            return MethodType(cache[key][1], obj)
        jit = self.__copy__()

        def forget(_):
            self._retired_calls += self._receivers.pop(key)[1].call_count

        try:
            cache[key] = weakref.ref(obj, forget), jit
        except TypeError:  # no weak-reference slot, cannot track id reuse
            pass
        return MethodType(jit, obj)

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
        positional = not kwargs
        if positional:
            for t in args:
                if not isinstance(t, Tensor):
                    positional = False
                    break
        names, inputs, variables = (range(len(args)), args, ()) if positional else _input_tensors(args, kwargs)
        # Zero-input programs use the ordinary Tensor factory's context.
        # An isolated context must own the JIT explicitly via Runtime.jit.
        if self._runtime is not None:
            ctx = self._runtime._ctx
            for t in inputs:
                if t._ctx != ctx:
                    raise JitError('JIT inputs must share the bound Runtime')
        elif inputs:
            ctx = inputs[0]._ctx
        else:
            from . import _default_ctx
            ctx = _default_ctx
        if not JIT.value:
            ret = self.fxn(*args, **kwargs)
            _realize_return(ret, ctx)
            return ret
        explicit_var_bindings = _bound_var_items(variables, ctx) if variables else ()
        publish = []
        if not self.captured:
            self._grads.clear()
            self._grad_outputs.clear()
        if self.call_count:
            bindings, frozen = self._grad_inputs
            for ref in frozen:
                if (x := ref()) is not None:
                    if x._grad is not None:
                        raise JitError('supply the input gradient before warmup')
                    if not self.captured:
                        self._grads[id(x)] = None
        if self.call_count and bindings:
            slots = []
            for index, binding in bindings:
                if index >= len(inputs):
                    raise JitError('args mismatch in jit')
                x = inputs[index]
                if binding is None:
                    if x._grad is not None:
                        raise JitError('supply the input gradient before warmup')
                    if not self.captured:
                        self._grads[id(x)] = None
                    continue
                clear, keep = binding
                g = x.zeros_like() if clear or x._grad is None else x._grad
                if self.call_count == 1 and not clear:
                    x._grad = g
                elif self.captured and (not keep or g is not x._grad):
                    publish.append((x, g if keep else None))
                slots.append(g)
            if slots:
                inputs = [*inputs, *slots]
        arr, n = _tensor_array(inputs)
        if self.call_count < 2 and inputs:
            _check_input_status(_ffi._lib.poly_jit_prepare_inputs(inputs[0]._ctx, arr, n, True), inputs[0]._ctx)

        if self.call_count == 0:
            # Preserve explicit/shape Variable conflict rejection before the
            # first user callback, before a C capture owns its input signature.
            _input_info(names, inputs, explicit_var_bindings)
            warmup = _ffi._lib.poly_jit_new(ctx)
            try:
                if not warmup or _ffi._lib.poly_jit_set_author(warmup, True):
                    raise JitError('having TinyJit inside another TinyJit is not supported')
                ret = self._invoke(inputs, args, kwargs)
                _realize_return(ret, ctx)
                if _ffi._lib.poly_jit_end_capture(warmup, None, 0):
                    raise _ffi.context_exception(ctx, 'JIT warmup failed', JitError)
            finally:
                _ffi._lib.poly_jit_free(warmup)
        elif self.call_count == 1:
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
                ret = self._invoke(inputs, args, kwargs)
                outputs = _realize_return(ret, ctx)
                live_arr, n_live = _live_tensor_array(ctx)
                if _ffi._lib.poly_jit_end_capture(self._jit, live_arr, n_live) != 0:
                    raise _ffi.context_exception(ctx, 'JIT capture failed', JitError)
                self._aliases = _output_aliases(outputs, inputs)
                if sig[2]:
                    self._symbolic_outputs = tuple(t for t in outputs if id(t) not in self._aliases)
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
            if bool(TRAINING.value) != self.signature[3]:
                raise JitError('training mode changed since capture')
            for ref, grad in self._grads.values():
                t = ref()
                if t is None:
                    continue
                if (t._grad is None) != (grad is None) or (grad is not None and t._grad is not grad()):
                    raise JitError('captured gradient changed since capture')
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
            # Publish fresh destinations only after the replay checks passed.
            for ref, grad in self._grad_outputs.values():
                if (t := ref()) is not None:
                    t._grad = grad
            if publish:
                for x, slot in publish:
                    x._grad = slot
            if self._symbolic_outputs:
                _rebind_outputs(self._symbolic_outputs, inputs, explicit_var_bindings)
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
                    core = _ffi._lib.poly_tensor_rebind_jit_view(ctx, view._tensor, source._tensor)
                    if not core:
                        raise JitError('cannot rebind JIT input view')
                    aliases[key] = source._make_result_from_core(core, None)
                    if keys:
                        _rebind_outputs((aliases[key],), inputs, explicit_var_bindings)
                ret = _replay_return(ret, aliases)
            replayed = True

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
