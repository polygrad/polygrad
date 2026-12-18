"""PolyModel -- Python wrapper for the C PolyModel runtime.

Provides forward pass, training, and weight I/O for runnable/exportable
models created from IR bytes, bundles, or frontend tensor graphs. Named
architecture factories live in ``polygrad.models``.
"""

import ctypes
import json
import ctypes.util
import math
import operator
import pathlib
import inspect
import numpy as np
from . import _ffi
from .runtime.owners import ContextOwners
from .device import _device_id

_get_lib = _ffi.get_lib
_live_models = ContextOwners()
_capture_contexts = set()


def _model_capture_active(ctx):
    from .tensor import _ptr_value
    return _ptr_value(ctx) in _capture_contexts


def _gguf_cache_int(value):
    value = operator.index(value)
    if not 0 <= value <= 2**31 - 1:
        raise ValueError('GGUF cache options must fit a nonnegative int32')
    return value


def _import_context(runtime):
    from . import Runtime, _default_ctx
    if runtime is not None:
        if not isinstance(runtime, Runtime):
            raise TypeError('runtime must be a Polygrad Runtime')
        runtime._check_live()
    ctx = runtime._ctx if runtime is not None else _default_ctx
    if not ctx:
        raise RuntimeError('polygrad runtime has been disposed')
    return ctx


def _dispose_models_for_ctx(ctx):
    """Free borrowed-context Models before their PolyCtx is destroyed."""
    _live_models.dispose(ctx, lambda model: model.free())


_MODEL_DTYPE_NAMES = (
    'bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32',
    'int64', 'uint64', 'float16', 'bfloat16', 'float32', 'float64',
)


def _model_dtype_name(dtype_id):
    lib = _get_lib()
    for name in _MODEL_DTYPE_NAMES:
        if lib.poly_dtype_id_by_name(name.encode('utf-8')) == dtype_id:
            return name
    raise RuntimeError(f'unsupported Model storage dtype id {dtype_id}')


def _storage_dtype(dtype_name):
    # NumPy has no native BF16; preserve the existing raw uint16 contract.
    return np.dtype('uint16' if dtype_name == 'bfloat16' else dtype_name)

# libc free for caller-frees byte arrays
_libc = ctypes.CDLL(ctypes.util.find_library('c'))
_libc.free.restype = None
_libc.free.argtypes = [ctypes.c_void_p]

# Role constants
ROLE_PARAM = 0
ROLE_INPUT = 1
ROLE_TARGET = 2
ROLE_OUTPUT = 3
ROLE_AUX = 4

_ROLE_IDS = {
    'param': ROLE_PARAM,
    'state': ROLE_PARAM,
    'input': ROLE_INPUT,
    'target': ROLE_TARGET,
    'output': ROLE_OUTPUT,
    'aux': ROLE_AUX,
}

# Optimizer constants
OPTIM_NONE = 0
OPTIM_SGD = 1
OPTIM_ADAM = 2
OPTIM_ADAMW = 3

EXPORT_WEIGHTS_PARAMS = 1
EXPORT_WEIGHTS_OPTIMIZER = 2
EXPORT_WEIGHTS_DEFAULT = EXPORT_WEIGHTS_PARAMS | EXPORT_WEIGHTS_OPTIMIZER
_BIND_F_FROZEN = 1 << 2
_BIND_F_SNAPSHOT = 1 << 4


def _optimizer_kind(kind):
    if isinstance(kind, str):
        k = kind.lower()
        if k == 'sgd':
            return OPTIM_SGD
        if k == 'adam':
            return OPTIM_ADAM
        if k == 'adamw':
            return OPTIM_ADAMW
    return int(kind)


def _normalize_named_tensors(value, default_name):
    if value is None:
        return {}
    from .tensor import Tensor
    if isinstance(value, Tensor):
        return {default_name: value}
    return dict(value)


def _param_items(params):
    if params is None:
        return []
    if isinstance(params, dict):
        return list(params.items())
    if isinstance(params, (list, tuple)):
        return [(f'param_{i}', p) for i, p in enumerate(params)]
    from .nn.state import get_state_dict
    return list(get_state_dict(params).items())

def _synchronous_result(value):
    if inspect.isawaitable(value) or inspect.isasyncgen(value):
        if inspect.iscoroutine(value):
            value.close()  # An unstarted coroutine owns no captured computation.
        raise TypeError('Model author and loss must be synchronous')
    return value


def _name_bytes(name):
    text = str(name)
    if not text:
        raise ValueError('Model binding names must be non-empty')
    if '\x00' in text:
        raise ValueError(f'Model binding name contains NUL: {text!r}')
    return text.encode('utf-8')


def _require_tensor(name, tensor):
    from .tensor import Tensor

    if not isinstance(tensor, Tensor):
        raise TypeError(f'{name!r} is not a Tensor')
    if not tensor._tensor:
        raise RuntimeError(f'{name!r} has no core PolyTensor')
    return tensor


def _role_id(role):
    if isinstance(role, str):
        key = role.lower()
        if key not in _ROLE_IDS:
            raise ValueError(f'unknown Model binding role: {role!r}')
        return _ROLE_IDS[key]
    return int(role)


def _binding_fields(binding):
    if isinstance(binding, dict):
        return (
            binding.get('name'),
            binding.get('role'),
            binding.get('tensor'),
            binding.get('flags', 0),
            binding.get('trainable'),
        )
    if len(binding) == 3:
        name, role, tensor = binding
        return name, role, tensor, 0, None
    if len(binding) == 4:
        name, role, tensor, flags = binding
        return name, role, tensor, flags, None
    raise TypeError('Model bindings must be dicts or (name, role, tensor[, flags]) tuples')


def _entry_fields(entry):
    if isinstance(entry, dict):
        return (
            entry.get('name'),
            entry.get('inputs', ()),
            entry.get('outputs', ()),
            entry.get('objective'),
            entry.get('flags', 0),
        )
    if len(entry) == 3:
        name, inputs, outputs = entry
        return name, inputs, outputs, None, 0
    if len(entry) == 4:
        name, inputs, outputs, objective = entry
        return name, inputs, outputs, objective, 0
    if len(entry) == 5:
        return entry
    raise TypeError(
        'Model entrypoints must be dicts or '
        '(name, inputs, outputs[, objective[, flags]]) tuples'
    )


def _module_fields(module):
    if isinstance(module, dict):
        return module.get('name'), module.get('inputs', ()), module.get('output')
    if len(module) == 3:
        return module
    raise TypeError(
        'Model modules must be dicts or (name, inputs, output) tuples'
    )


def _module_inputs(inputs):
    from .tensor import Tensor

    if inputs is None:
        return []
    if isinstance(inputs, Tensor):
        return [inputs]
    return list(inputs)


def _entry_name_list(names):
    if names is None:
        return []
    if isinstance(names, str):
        return [names]
    return list(names)


def _check_ctx(name, tensor, ctx, ctx_key):
    from .tensor import _ptr_value

    if _ptr_value(tensor._ctx) != ctx_key:
        raise ValueError(f'{name!r} belongs to another PolyCtx')
    return ctx


def _entrypoint_spec(name, inputs, outputs, objective=None, flags=0, keepalive=None):
    keepalive = keepalive if keepalive is not None else []
    name_b = _name_bytes(name)
    keepalive.append(name_b)

    input_bs = [_name_bytes(n) for n in inputs]
    output_bs = [_name_bytes(n) for n in outputs]
    keepalive.extend(input_bs)
    keepalive.extend(output_bs)

    input_arr = None
    output_arr = None
    if input_bs:
        input_arr = (ctypes.c_char_p * len(input_bs))(*input_bs)
        keepalive.append(input_arr)
    if output_bs:
        output_arr = (ctypes.c_char_p * len(output_bs))(*output_bs)
        keepalive.append(output_arr)

    objective_b = _name_bytes(objective) if objective is not None else None
    if objective_b is not None:
        keepalive.append(objective_b)

    return _ffi.PolyEntrypointSpec(
        name_b,
        input_arr,
        len(input_bs),
        output_arr,
        len(output_bs),
        objective_b,
        int(flags),
    )


def _model_from_binding_specs(ctx, binding_rows, entry_rows, keepalive, control_rows=()):
    declarations = dict(control_rows)
    for entry in entry_rows:
        if entry.objective and declarations.get(entry.name.decode()):
            raise ValueError('Model training does not support integer controls')
    bindings = (_ffi.PolyBindingSpec * len(binding_rows))(*binding_rows)
    entries = (_ffi.PolyEntrypointSpec * len(entry_rows))(*entry_rows)
    keepalive.extend([bindings, entries])
    err = _ffi.PolyDiagnostic()
    ptr = _ffi._lib.poly_model_from_bindings(
        ctx,
        bindings,
        len(binding_rows),
        entries,
        len(entry_rows),
        None,
        ctypes.byref(err),
    )
    if not ptr:
        raise _ffi.diagnostic_exception(err, 'poly_model_from_bindings failed')
    inst = Model._from_handle(ptr, ctx)
    try:
        for entrypoint, controls in control_rows:
            for name, variable in controls.items():
                uop = variable.uop if hasattr(variable, 'uop') else variable
                if _ffi._lib.poly_model_control(ptr, _name_bytes(entrypoint), _name_bytes(name), uop.raw) != 0:
                    raise ValueError(str(inst._error(f'invalid Model control {name!r} on {entrypoint!r}')))
    except Exception:
        inst.dispose()
        raise
    return inst


class Model:
    """C-owned state and callables with sealed topology and optional training.

    Author with ordinary Tensor code or ``from_callable``; overriding a Python method
    does not change the captured executable or synchronize authoring attributes.
    """

    def __init__(self, source=None, *, inputs=None, targets=None,
                 outputs=None, entrypoints=None, params=None, losses=None,
                 loss=None, modules=None, runtime=None, controls=None):
        self._ptr = self._ctx = None
        if inspect.isclass(source):
            raise TypeError('Model expects an object, not a class; instantiate it first')
        if isinstance(source, dict):
            if any(v is not None for v in (inputs, targets, outputs, entrypoints, params, losses, loss, modules, controls)):
                raise TypeError('Model configuration cannot be combined with Tensor bindings or a callable loss')
            from .models import _build
            self._adopt(_build(None, source, runtime, specialize=False))
            return
        if callable(source):
            if outputs is not None or losses is not None or modules is not None:
                raise TypeError('Callable Model cannot be combined with prebuilt outputs, losses or modules')
            built = Model.from_callable(source, inputs=inputs, targets=targets, loss=loss,
                                        params=params, entrypoints=entrypoints, runtime=runtime, controls=controls)
            self._adopt(built)
            return
        if loss is not None:
            raise TypeError('loss requires a callable Model source; use losses for prebuilt tensors')
        spec_args = (inputs, targets, outputs, entrypoints, params, losses, modules, controls)
        has_spec = any(v is not None for v in spec_args)
        if has_spec:
            if source is not None:
                raise TypeError('Model source cannot be combined with tensor bindings')
            built = Model.from_tensors(
                inputs=inputs,
                targets=targets,
                outputs=outputs,
                losses=losses,
                params=params,
                entrypoints=entrypoints,
                modules=modules,
                runtime=runtime,
                controls=controls,
            )
            self._adopt(built)
            return

        raise TypeError('Model expects a callable, tagged configuration or Tensor bindings; use Model.load for bytes')

    @staticmethod
    def _from_handle(ptr, ctx=None):
        if not ptr:
            raise RuntimeError('Failed to create PolyModel (NULL pointer)')
        model = Model.__new__(Model)
        model._ptr, model._ctx = ptr, ctx
        model._output_specs = {}
        if ctx:
            _live_models.add(ctx, model)
        return model

    def _adopt(self, built):
        self._ptr, self._ctx = built._ptr, built._ctx
        self._output_specs = built._output_specs
        built._output_specs = {}
        built._ptr = built._ctx = None
        if self._ctx:
            _live_models.add(self._ctx, self)

    def dispose(self):
        """Release this Model's C ownership; safe to call repeatedly."""
        self.free()

    def save(self, path=None, *, include_optimizer=True):
        """Return a portable bundle, optionally writing it to a local path."""
        data = self.save_bundle(include_optimizer=include_optimizer)
        if path is not None:
            pathlib.Path(path).write_bytes(data)
        return data

    @staticmethod
    def load(source, *, runtime=None):
        """Load bundle bytes or a local path, without the authoring object."""
        if isinstance(source, (str, pathlib.Path)):
            source = pathlib.Path(source).read_bytes()
        return Model.from_bundle(source, runtime=runtime)

    def free(self):
        if self._ptr:
            _get_lib().poly_model_free(self._ptr)
            self._ptr = None
            self._ctx = None
            self._output_specs.clear()

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            self.free()

    # ── Lifecycle ────────────────────────────────────────────────────

    @staticmethod
    def from_ir(ir_bytes, weights_bytes=None, *, runtime=None):
        """Create from IR binary + optional safetensors weights."""
        ctx = _import_context(runtime)
        ir_buf = (ctypes.c_uint8 * len(ir_bytes)).from_buffer_copy(ir_bytes)
        w_buf = None
        w_len = 0
        if weights_bytes:
            w_buf = (ctypes.c_uint8 * len(weights_bytes)).from_buffer_copy(weights_bytes)
            w_len = len(weights_bytes)
        diagnostic = _ffi.PolyDiagnostic()
        ptr = _get_lib().poly_model_from_ir_into(ctx, ir_buf, len(ir_bytes), w_buf, w_len, 0, ctypes.byref(diagnostic))
        if not ptr:
            raise _ffi.diagnostic_exception(diagnostic, 'IR import failed')
        return Model._from_handle(ptr, ctx)

    @staticmethod
    def from_program(program_bytes, weights_bytes=None):
        """Load an ABI/device-bound compiled program plus separate weights.

        Unlike :meth:`from_ir`, this does not retain portable logical IR and
        cannot be re-placed onto another device.
        """
        program_buf = (ctypes.c_uint8 * len(program_bytes)).from_buffer_copy(program_bytes)
        w_buf = None
        w_len = 0
        if weights_bytes:
            w_buf = (ctypes.c_uint8 * len(weights_bytes)).from_buffer_copy(weights_bytes)
            w_len = len(weights_bytes)
        diagnostic = _ffi.PolyDiagnostic()
        ptr = _get_lib().poly_model_from_program(
            program_buf, len(program_bytes), w_buf, w_len, ctypes.byref(diagnostic))
        if not ptr:
            raise _ffi.diagnostic_exception(diagnostic, 'program import failed')
        return Model._from_handle(ptr)

    @staticmethod
    def from_bindings(bindings, entrypoints, *, modules=None, runtime=None):
        """Create an Model from explicit binding and entrypoint records.

        Bindings may be dicts with ``name``, ``role``, ``tensor``, and optional
        ``flags`` fields, or ``(name, role, tensor[, flags])`` tuples. Roles
        accept the C role ids or strings: ``input``, ``target``, ``state``/
        ``param``, ``output``, and ``aux``. Entrypoints may be dicts with
        ``name``, ``inputs``, ``outputs``, optional ``objective``/``flags``, or
        matching tuples.
        """
        from .tensor import _ptr_value

        bindings = list(bindings or ())
        entrypoints = list(entrypoints or ())
        if not bindings:
            raise ValueError('Model.from_bindings requires at least one binding')
        if not entrypoints:
            raise ValueError('Model.from_bindings requires at least one entrypoint')

        parsed = []
        for binding in bindings:
            name, role, tensor, flags, trainable = _binding_fields(binding)
            if name is None:
                raise ValueError('Model binding is missing a name')
            if role is None:
                raise ValueError(f'Model binding {name!r} is missing a role')
            tensor = _require_tensor(name, tensor)
            role = _role_id(role)
            if role == ROLE_PARAM and not (tensor.is_param if trainable is None else trainable):
                flags = int(flags) | _BIND_F_FROZEN
            parsed.append((name, role, tensor, int(flags)))

        ctx = _import_context(runtime) if runtime is not None else parsed[0][2]._ctx
        ctx_key = _ptr_value(ctx)
        for name, role, tensor, _ in parsed:
            _check_ctx(name, tensor, ctx, ctx_key)

        keepalive = []
        binding_rows = []
        for name, role, tensor, flags in parsed:
            name_b = _name_bytes(name)
            keepalive.append(name_b)
            binding_rows.append(_ffi.PolyBindingSpec(name_b, role, tensor._tensor, flags))

        entry_rows, control_rows = [], []
        for entry in entrypoints:
            name, inputs, outputs, objective, flags = _entry_fields(entry)
            if name is None:
                raise ValueError('Model entrypoint is missing a name')
            control_rows.append((name, entry.get('controls', {}) if isinstance(entry, dict) else {}))
            entry_rows.append(_entrypoint_spec(
                name,
                _entry_name_list(inputs),
                _entry_name_list(outputs),
                objective=objective,
                flags=flags,
                keepalive=keepalive,
            ))

        inst = _model_from_binding_specs(ctx, binding_rows, entry_rows, keepalive, control_rows)
        if modules is not None:
            try:
                inst.define_modules(modules)
            except Exception:
                inst.free()
                raise
        return inst

    @staticmethod
    def from_callable(fn, *, inputs, targets=None, loss=None, params=None,
                      entrypoints=None, runtime=None, controls=None):
        """Capture ``fn(**inputs)`` and seal its Tensor outputs.

        ``loss(result, **targets)`` returns a Tensor or a named loss dictionary.
        Callable objects supply named state unless ``params`` overrides it.
        With a loss, capture evaluation and training forwards against shared
        state. Without a loss, capture once using the current TRAINING setting.
        Child Model state is frozen when capturing training. Gradients through
        child inputs still reach explicitly supplied outer parameters.
        Preserve logical roots; do not trace arbitrary host control flow.
        """
        if not callable(fn) or inspect.isclass(fn):
            raise TypeError('Model.from_callable requires a callable instance, not a class')
        for callback in (fn, loss):
            if callback is None:
                continue
            if not callable(callback):
                raise TypeError('Model author and loss must be callable')
            call = callback if inspect.isroutine(callback) else callback.__call__
            if inspect.iscoroutinefunction(call) or inspect.isasyncgenfunction(call):
                raise TypeError('Model author and loss must be synchronous')
        from .tensor import _ptr_value
        inputs = dict(inputs or {})
        controls = dict(controls or {})
        if loss is not None and controls:
            raise ValueError('Model training does not support integer controls')
        controls = {name: value.uop if hasattr(value, 'uop') else value
                    for name, value in controls.items()}
        if inputs.keys() & controls.keys():
            raise ValueError('Model input and control names overlap')
        targets = dict(targets or {})
        collect_object = params is None and not inspect.isroutine(fn)
        if params is None:
            params = {} if inspect.isroutine(fn) else dict(_param_items(fn))
        params = dict(_param_items(params))
        named = list(inputs.items()) + list(targets.items()) + list(params.items())
        if not named:
            raise ValueError('Model capture requires an input or named state Tensor to select its Runtime')
        ctx = _import_context(runtime) if runtime is not None else _require_tensor(*named[0])._ctx
        for name, tensor in named:
            _check_ctx(name, _require_tensor(name, tensor), ctx, _ptr_value(ctx))
            if tensor.uop_logical is None:
                raise ValueError(f'{name!r} has no logical source; construct it with logical retention enabled')
        for name, tensor in params.items():
            if any(tensor is t for t in (*inputs.values(), *targets.values())):
                raise ValueError(f'{name!r} is both input/target and model state; supply a params override')
        from .tensor import Tensor
        from .helpers import TRAINING
        lib = _get_lib()
        policy = lib.poly_ctx_get_logical_policy(ctx)
        lib.poly_ctx_set_logical_policy(ctx, 1)  # ALWAYS applies only to new Tensor wrappers.
        mode = TRAINING.value
        capture = lib.poly_tensor_capture_begin(ctx)
        if not capture:
            lib.poly_ctx_set_logical_policy(ctx, policy)
            raise RuntimeError('Model capture requires an idle Runtime outside another capture')
        owned, rng, children = [], {}, {}
        _capture_contexts.add(_ptr_value(ctx))
        try:
            result, losses, initial_params = None, None, None
            for training in ([False, True] if loss is not None else [bool(mode)]):
                with TRAINING.author_mode(training):
                    produced = _synchronous_result(fn(**inputs, **controls))
                    values = _normalize_named_tensors(
                        _synchronous_result(loss(produced, **targets)) if training and loss is not None else produced,
                        'loss' if training and loss is not None else 'output')
                    if collect_object: params = dict(_param_items(fn))
                for name, tensor in params.items():
                    if any(tensor is t for t in (*inputs.values(), *targets.values())):
                        raise ValueError(f'{name!r} is both input/target and model state; supply a params override')
                if initial_params is not None and (params.keys() != initial_params.keys() or
                        any(params[k] is not v for k, v in initial_params.items())):
                    raise ValueError('Model train/eval capture must share the same named state Tensors')
                initial_params = params.copy()
                index = 0
                while True:
                    seed, counter = _ffi._ptr(), _ffi._ptr()
                    device = lib.poly_tensor_capture_rng(capture, index, ctypes.byref(seed), ctypes.byref(counter))
                    if device < 0: break
                    device_name = lib.poly_device_name(device).decode()
                    handles = [seed.value, counter.value]
                    try:
                        for i, suffix in enumerate(('seed', 'counter')):
                            name = f'__rng.{device_name}.{suffix}'
                            if name in params: raise ValueError(f'{name!r} is reserved for Model RNG state')
                            if name not in rng:
                                rng[name] = Tensor(_ctx=ctx, _tensor=handles[i], _device=device_name).is_param_(False)
                                handles[i] = None
                                owned.append(rng[name])
                    finally:
                        for handle in handles:
                            if handle: lib.poly_tensor_release(handle)
                    index += 1
                states = list(params.values()) + list(rng.values())
                handles = (_ffi._ptr * len(states))(*(t._tensor for t in states))
                mutable = (ctypes.c_int * len(states))(*(not t.is_param for t in states))
                tensors = [_require_tensor(name,t) for name,t in values.items()]
                source = (_ffi._ptr * len(tensors))(*(t._tensor for t in tensors))
                wrapped = (_ffi._ptr * len(tensors))()
                if lib.poly_tensor_capture_wrap(capture,handles,mutable,len(states),source,len(tensors),wrapped) != 0:
                    raise ValueError('Model capture requires declared AUX effects and prohibits effectful materialization')
                completed = {}
                try:
                    for i, (name,tensor) in enumerate(values.items()):
                        completed[name] = Tensor(_ctx=ctx,_tensor=wrapped[i],_device=tensor._device)
                        wrapped[i] = None
                        owned.append(completed[name])
                finally:
                    for handle in wrapped:
                        if handle: lib.poly_tensor_release(handle)
                if training and loss is not None: losses = completed
                else: result = completed
            # Wrap attaches AUX writes and accumulates dependencies across both passes.
            while True:
                index = len(children)
                handle = lib.poly_tensor_capture_binding(capture, index)
                if not handle: break
                name = f'__model.{index}'
                if name in params or name in rng:
                    lib.poly_tensor_release(handle)
                    raise ValueError(f'{name!r} is reserved for composed Model state')
                # Freeze child snapshots during training, preserving gradients through inputs.
                children[name] = Tensor(_ctx=ctx, _tensor=handle).is_param_(loss is None)
                owned.append(children[name])
        except BaseException:
            for tensor in owned: tensor.dispose()
            raise
        finally:
            lib.poly_tensor_capture_end(capture)
            _capture_contexts.discard(_ptr_value(ctx))
            lib.poly_ctx_set_logical_policy(ctx, policy)
        try:
            return Model.from_tensors(inputs=inputs, targets=targets, outputs=result,
                                      losses=losses, params={**params, **rng, **children}, entrypoints=entrypoints,
                                      controls=controls)
        finally:
            for tensor in owned: tensor.dispose()

    @staticmethod
    def from_tensors(
        inputs=None,
        outputs=None,
        *,
        targets=None,
        losses=None,
        params=None,
        entrypoints=None,
        modules=None,
        runtime=None,
        controls=None,
    ):
        """Package named Tensor roots as a runnable/exportable Model."""
        from .tensor import _ptr_value

        inputs = _normalize_named_tensors(inputs, 'input')
        targets = _normalize_named_tensors(targets, 'target')
        outputs = _normalize_named_tensors(outputs, 'output')
        losses = _normalize_named_tensors(losses, 'loss')
        param_items = list(_param_items(params))

        named_tensors = []
        for group in (inputs, targets, outputs, losses):
            for name, tensor in group.items():
                named_tensors.append((name, _require_tensor(name, tensor)))
        for name, tensor in param_items:
            named_tensors.append((name, _require_tensor(name, tensor)))
        if not named_tensors:
            raise ValueError('Model.from_tensors requires at least one tensor')
        if not outputs and not losses:
            raise ValueError('Model.from_tensors requires outputs or losses')

        ctx = _import_context(runtime) if runtime is not None else named_tensors[0][1]._ctx
        ctx_key = _ptr_value(ctx)
        for name, tensor in named_tensors:
            _check_ctx(name, tensor, ctx, ctx_key)

        keepalive = []
        binding_rows = []

        def add_binding(name, role, tensor):
            name_b = _name_bytes(name)
            keepalive.append(name_b)
            flags = _BIND_F_SNAPSHOT if role in (ROLE_PARAM, ROLE_AUX) else 0
            binding_rows.append(_ffi.PolyBindingSpec(name_b, int(role), tensor._tensor, flags))

        for name, tensor in inputs.items():
            add_binding(name, ROLE_INPUT, tensor)
        for name, tensor in targets.items():
            add_binding(name, ROLE_TARGET, tensor)
        for name, tensor in param_items:
            add_binding(name, ROLE_PARAM if tensor.is_param else ROLE_AUX, tensor)
        for name, tensor in outputs.items():
            add_binding(name, ROLE_OUTPUT, tensor)
        for name, tensor in losses.items():
            add_binding(name, ROLE_OUTPUT, tensor)

        entry_rows, control_rows = [], []
        if entrypoints is not None:
            for entry in entrypoints:
                name, entry_inputs, entry_outputs, objective, flags = _entry_fields(entry)
                if name is None:
                    raise ValueError('Model entrypoint is missing a name')
                control_rows.append((name, entry.get('controls', controls or {})
                                     if isinstance(entry, dict) else controls or {}))
                entry_rows.append(_entrypoint_spec(
                    name,
                    _entry_name_list(entry_inputs),
                    _entry_name_list(entry_outputs),
                    objective=objective,
                    flags=flags,
                    keepalive=keepalive,
                ))
        else:
            if outputs:
                entry_rows.append(_entrypoint_spec(
                    'forward', list(inputs.keys()), list(outputs.keys()), keepalive=keepalive
                ))
            if losses:
                objective = next(iter(losses)) if len(losses) == 1 else None
                entry_rows.append(_entrypoint_spec(
                    'loss', list(inputs.keys()) + list(targets.keys()), list(losses.keys()),
                    objective=objective, keepalive=keepalive
                ))

        if entrypoints is None:
            control_rows = [(row.name.decode(), controls or {}) for row in entry_rows]
        inst = _model_from_binding_specs(ctx, binding_rows, entry_rows, keepalive, control_rows)
        if modules is not None:
            try:
                inst.define_modules(modules)
            except Exception:
                inst.free()
                raise
        return inst

    def define_modules(self, modules):
        """Retain exact logical module cuts for explicit device-map placement.

        Each row is ``{'name', 'inputs', 'output'}`` or
        ``(name, inputs, output)``. Inputs and output are Tensor objects from
        this Model's construction context. This records product metadata;
        it does not alter the current physical graph.
        """
        rows = list(modules or ())
        if not rows:
            raise ValueError('define_modules requires at least one module')

        names = []
        counts = []
        flat_inputs = []
        outputs = []
        for row in rows:
            name, inputs, output = _module_fields(row)
            if name is None:
                raise ValueError('Model module is missing a name')
            inputs = [_require_tensor(f'{name}.input', tensor)
                      for tensor in _module_inputs(inputs)]
            output = _require_tensor(f'{name}.output', output)
            names.append(_name_bytes(name))
            counts.append(len(inputs))
            flat_inputs.extend(tensor._tensor for tensor in inputs)
            outputs.append(output._tensor)

        name_arr = (ctypes.c_char_p * len(names))(*names)
        count_arr = (ctypes.c_int * len(counts))(*counts)
        input_arr = ((ctypes.c_void_p * len(flat_inputs))(*flat_inputs)
                     if flat_inputs else None)
        output_arr = (ctypes.c_void_p * len(outputs))(*outputs)
        rc = _get_lib().poly_model_define_module_arrays(
            self._ptr, name_arr, input_arr, count_arr, output_arr, len(rows)
        )
        if rc != 0:
            raise ValueError('invalid or ambiguous Model module cuts')
        return self

    def set_device_map(self, device_map):
        """Place retained modules on exact devices and publish atomically."""
        rows = list(device_map.items()) if isinstance(device_map, dict) else list(device_map or ())
        if not rows:
            raise ValueError('set_device_map requires at least one module mapping')
        modules = [_name_bytes(name) for name, _ in rows]
        devices = [_name_bytes(device) for _, device in rows]
        module_arr = (ctypes.c_char_p * len(modules))(*modules)
        device_arr = (ctypes.c_char_p * len(devices))(*devices)
        rc = _get_lib().poly_model_set_device_map_arrays(
            self._ptr, module_arr, device_arr, len(rows)
        )
        if rc != 0:
            raise ValueError('invalid, incomplete, or unsupported Model device map')
        return self

    def place(self, device):
        """Explicitly place retained logical roots on a device or module map."""
        if not self._ptr:
            raise RuntimeError('Model is disposed')
        if not isinstance(device, str):
            return self.set_device_map(device)
        if _get_lib().poly_model_set_device_name(self._ptr, _name_bytes(device)) != 0:
            raise RuntimeError(f'Model placement failed for {device!r}')
        return self

    @staticmethod
    def from_hf(model_path=None, *, config_json=None, weight_bytes_list=None,
                max_batch=1, max_seq_len=0, device=None, runtime=None):
        """Load a HuggingFace-format model as an Model."""
        from .hf import load_hf, load_hf_bytes

        if config_json is not None or weight_bytes_list is not None:
            if config_json is None or weight_bytes_list is None:
                raise ValueError('config_json and weight_bytes_list must be provided together')
            return load_hf_bytes(
                config_json, weight_bytes_list, max_batch, max_seq_len, device=device, runtime=runtime
            )
        if model_path is None:
            raise ValueError('model_path is required')
        return load_hf(
            model_path, max_batch=max_batch, max_seq_len=max_seq_len, device=device, runtime=runtime
        )

    @staticmethod
    def from_gguf(data, *, max_batch=1, max_seq_len=0, cache_capacity=0,
                  prefill_chunk_size=0, device=None, runtime=None):
        """Load a GGUF byte buffer or file path as an Model."""
        if isinstance(data, (str, pathlib.Path)):
            data = pathlib.Path(data).read_bytes()
        data = bytes(data)
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        ctx = _import_context(runtime)
        diagnostic = _ffi.PolyDiagnostic()
        ptr = _get_lib().poly_gguf_load_into(
            ctx, buf, len(data), int(max_batch), int(max_seq_len),
            _gguf_cache_int(cache_capacity), _gguf_cache_int(prefill_chunk_size),
            _device_id(device) if device is not None else 0, ctypes.byref(diagnostic)
        )
        if not ptr:
            raise _ffi.diagnostic_exception(diagnostic, 'poly_gguf_load returned NULL')
        return Model._from_handle(ptr, ctx)

    @staticmethod
    def from_onnx(data, *, dimensions=None, external_data=None, device=None, runtime=None):
        """Import fixed/specialized ONNX inference graphs through the C loader.

        dimensions maps symbolic dimension names to positive integers.
        external_data maps exact ONNX locations to bytes; no files are fetched.
        Initializers are copied into frozen Model state. Returns a generic Model.
        """
        if isinstance(data, (str, pathlib.Path)):
            data = pathlib.Path(data).read_bytes()
        data = bytes(data)
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        entries = list((external_data or {}).items())
        names = (ctypes.c_char_p * len(entries))(*[_name_bytes(k) for k, _ in entries])
        buffers = [(ctypes.c_uint8 * len(v)).from_buffer_copy(v) for _, v in entries]
        pointers = (ctypes.POINTER(ctypes.c_uint8) * len(entries))(*buffers)
        sizes = (ctypes.c_int64 * len(entries))(*[len(v) for _, v in entries])
        opts = _ffi.PolyOnnxOptions(json.dumps(dimensions or {}, allow_nan=False).encode(), names,
                                    pointers, sizes, len(entries))
        ctx = _import_context(runtime)
        diagnostic = _ffi.PolyDiagnostic()
        ptr = _get_lib().poly_onnx_load_into(ctx, buf, len(data), ctypes.byref(opts),
                                           _device_id(device) if device is not None else 0, ctypes.byref(diagnostic))
        if not ptr:
            raise _ffi.diagnostic_exception(diagnostic, 'ONNX import failed', ValueError)
        return Model._from_handle(ptr, ctx)

    # ── Param Enumeration ────────────────────────────────────────────

    @property
    def param_count(self):
        return _get_lib().poly_model_param_count(self._ptr)

    def param_name(self, i):
        name = _get_lib().poly_model_param_name(self._ptr, i)
        return name.decode('utf-8') if name else None

    def param_shape(self, i):
        shape_buf = (ctypes.c_int64 * 8)()
        ndim = _get_lib().poly_model_param_shape(self._ptr, i, shape_buf, 8)
        return [shape_buf[d] for d in range(ndim)]

    def param_data(self, i):
        """Return an independent, flat copy in the parameter storage dtype."""
        name = self.param_name(i)
        if name is None:
            return None
        return self.read_buffer(name)

    def param_dtype(self, i):
        return _model_dtype_name(_get_lib().poly_model_param_dtype_id(self._ptr, i))

    def param_trainable(self, i):
        """Whether this parameter participates in convenience optimizer steps."""
        return bool(_get_lib().poly_model_param_trainable(self._ptr, i))

    def set_param_trainable(self, i, trainable):
        """Enable or freeze one parameter for Model.train_step()."""
        ret = _get_lib().poly_model_set_param_trainable(
            self._ptr, i, bool(trainable))
        if ret != 0:
            raise self._error(f'set_param_trainable failed (ret={ret})')
        return self

    def params(self):
        """Iterate (name, shape, data) for all params."""
        for i in range(self.param_count):
            yield self.param_name(i), self.param_shape(i), self.param_data(i)

    # ── Buffer Enumeration ───────────────────────────────────────────

    @property
    def buf_count(self):
        return _get_lib().poly_model_buf_count(self._ptr)

    def buf_name(self, i):
        name = _get_lib().poly_model_buf_name(self._ptr, i)
        return name.decode('utf-8') if name else None

    def buf_role(self, i):
        return _get_lib().poly_model_buf_role(self._ptr, i)

    def buf_trainable(self, i):
        """Whether this named buffer is marked trainable."""
        return bool(_get_lib().poly_model_buf_trainable(self._ptr, i))

    def set_buf_trainable(self, i, trainable):
        """Enable or freeze a named buffer for Model.train_step()."""
        ret = _get_lib().poly_model_set_buf_trainable(
            self._ptr, i, bool(trainable))
        if ret != 0:
            raise self._error(f'set_buf_trainable failed (ret={ret})')
        return self

    def buf_shape(self, i):
        shape_buf = (ctypes.c_int64 * 8)()
        ndim = _get_lib().poly_model_buf_shape(self._ptr, i, shape_buf, 8)
        return tuple(shape_buf[d] for d in range(ndim))

    def buf_current_shape(self, i):
        """Concrete extents of the last successful call; capacity before first use."""
        shape = (ctypes.c_int64 * 8)()
        ndim = _get_lib().poly_model_buf_current_shape(self._ptr, i, shape, 8)
        if ndim < 0:
            raise ValueError('invalid buffer index')
        return tuple(shape[:ndim])

    def buf_shape_bounds(self, i):
        lower, upper = (ctypes.c_int64 * 8)(), (ctypes.c_int64 * 8)()
        ndim = _get_lib().poly_model_buf_shape_bounds(self._ptr, i, lower, upper, 8)
        if ndim < 0:
            raise ValueError('invalid buffer index')
        return tuple(zip(lower[:ndim], upper[:ndim]))

    def buf_data(self, i):
        """Return an independent, flat copy in the buffer storage dtype."""
        if not self._ptr:
            raise RuntimeError('Model is disposed')
        if i < 0 or i >= self.buf_count:
            return None
        shape = self.buf_current_shape(i)
        return self._read_buf_data(i, shape, _storage_dtype(self.buf_dtype(i)))

    def _read_buf_data(self, i, shape, dtype):
        out = np.empty(math.prod(shape), dtype=dtype)
        ret = _get_lib().poly_model_read_buf(self._ptr, i, out.ctypes.data, out.nbytes)
        if ret != 0:
            raise self._error(f'buffer read failed (ret={ret})')
        return out

    def read_buffer(self, name):
        """Copy named storage to a flat host array; never borrows C memory."""
        if not self._ptr:
            raise RuntimeError('Model is disposed')
        i = self.find_buf(name)
        if i < 0:
            raise KeyError(name)
        return self.buf_data(i)

    def write_buffer(self, name, data):
        """Write exact storage dtype and extent, flat or in the declared shape."""
        if not self._ptr:
            raise RuntimeError('Model is disposed')
        i = self.find_buf(name)
        if i < 0:
            raise KeyError(name)
        shape = self.buf_shape(i)
        array = np.asarray(data)
        if array.dtype != _storage_dtype(self.buf_dtype(i)):
            raise TypeError(f'{name!r}: expected {self.buf_dtype(i)} storage')
        if array.shape not in (shape, (math.prod(shape),)):
            raise ValueError(f'{name!r}: expected shape {shape} or flat storage')
        array = np.ascontiguousarray(array)
        ret = _get_lib().poly_model_write_buf(self._ptr, i, array.ctypes.data, array.nbytes)
        if ret != 0:
            raise self._error(f'buffer write failed (ret={ret})')
        return self

    def buf_dtype(self, i):
        return _model_dtype_name(_get_lib().poly_model_buf_dtype_id(self._ptr, i))

    def find_buf(self, name):
        """Find buffer index by name, or -1."""
        # C strings must not turn an embedded NUL into a valid prefix match.
        if not isinstance(name, str) or '\0' in name:
            return -1
        try:
            encoded = name.encode('utf-8')
        except UnicodeEncodeError:
            return -1
        return _get_lib().poly_model_find_buf(self._ptr, encoded)

    def bindings(self):
        """Return value-only interface metadata, never raw UOp/storage pointers."""
        if not self._ptr:
            raise RuntimeError('Model has been disposed')
        return [{'name': self.buf_name(i), 'role': self.buf_role(i),
                 'dtype': self.buf_dtype(i), 'shape': self.buf_shape(i),
                 'shape_bounds': self.buf_shape_bounds(i),
                 'trainable': self.buf_trainable(i)} for i in range(self.buf_count)]

    def set_metadata(self, key, value):
        """Set application JSON under an owner key; None removes that key.

        Polygrad keys are reserved. Finite binary64 numbers round-trip exactly;
        encode integers outside its exact range as strings. NULs are rejected.
        """
        if not self._ptr:
            raise RuntimeError('Model has been disposed')
        if not isinstance(key, str) or not key or '\0' in key:
            raise ValueError('metadata key must be a nonempty string without NUL')
        lib = _get_lib()
        rc = (lib.poly_model_delete_metadata_key(self._ptr, key.encode()) if value is None else
              lib.poly_model_set_metadata_key(self._ptr, key.encode(),
                  json.dumps(value, allow_nan=False).encode()))
        if rc != 0:
            raise self._error('metadata update rejected: reserved key, invalid JSON/NUL, or busy Model', ValueError)

    def get_metadata(self, key):
        """Return a detached JSON value, or None when absent."""
        if not self._ptr:
            raise RuntimeError('Model has been disposed')
        if not isinstance(key, str) or not key or '\0' in key:
            raise ValueError('metadata key must be a nonempty string without NUL')
        ptr = _get_lib().poly_model_get_metadata_key(self._ptr, key.encode())
        try:
            return json.loads(ctypes.string_at(ptr)) if ptr else None
        finally:
            if ptr: _libc.free(ptr)

    def entrypoints(self):
        """Return the sealed callable signatures and their declared objectives."""
        if not self._ptr:
            raise RuntimeError('Model has been disposed')
        lib = _get_lib()
        rows = []
        for i in range(lib.poly_model_entrypoint_count(self._ptr)):
            name = lib.poly_model_entrypoint_name(self._ptr, i)
            objective = lib.poly_model_entrypoint_objective(self._ptr, name)
            rows.append({'name': name.decode(), 'objective': objective.decode() if objective else None,
                         'inputs': [lib.poly_model_entrypoint_input_name(self._ptr, name, j).decode()
                                    for j in range(lib.poly_model_entrypoint_input_count(self._ptr, name))],
                         'outputs': [lib.poly_model_entrypoint_output_name(self._ptr, name, j).decode()
                                     for j in range(lib.poly_model_entrypoint_output_count(self._ptr, name))]})
        return rows

    def set_trainable(self, name, trainable):
        i = self.find_buf(name)
        if i < 0:
            raise KeyError(name)
        return self.set_buf_trainable(i, trainable)

    def summary(self):
        """Describe the interface without executing graphs or reading state bytes."""
        roles = ('PARAM', 'INPUT', 'TARGET', 'OUTPUT', 'AUX')
        bindings = [f"  {b['name']}: {roles[b['role']]} {b['dtype']}[{','.join(map(str, b['shape']))}]" +
                    ((' trainable' if b['trainable'] else ' frozen') if b['role'] == ROLE_PARAM else '')
                    for b in self.bindings()]
        entries = [f"  {e['name']}({', '.join(e['inputs'])}) -> {', '.join(e['outputs'])}" +
                   (f"; objective={e['objective']}" if e['objective'] is not None else '')
                   for e in self.entrypoints()]
        return '\n'.join(['Model', 'Bindings:', *bindings, 'Entrypoints:', *entries])

    # ── Weight I/O ───────────────────────────────────────────────────

    def export_weights(self, *, include_optimizer=True):
        """Export model weights as safetensors bytes.

        Optimizer state is included by default because a PolyModel packages
        model and optimizer state together. Pass include_optimizer=False for a
        model-only checkpoint, matching tinygrad's separate model/optimizer
        state_dict calls.
        """
        flags = EXPORT_WEIGHTS_PARAMS
        if include_optimizer:
            flags |= EXPORT_WEIGHTS_OPTIMIZER
        out_len = ctypes.c_int(0)
        ptr = _get_lib().poly_model_export_weights_ex(self._ptr, ctypes.byref(out_len), flags)
        if not ptr:
            error = _ffi.model_diagnostic(self._ptr)
            if error.severity == 2:
                raise self._error('Model export failed')
            return None
        data = bytes(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8 * out_len.value)).contents)
        _libc.free(ptr)
        return data

    def import_weights(self, data):
        """Replace the complete persistent model/optimizer state from safetensors."""
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        ret = _get_lib().poly_model_import_weights(self._ptr, buf, len(data))
        if ret != 0:
            raise self._error(f'import_weights failed (ret={ret})')

    def export_ir(self):
        """Export IR graph as binary bytes."""
        out_len = ctypes.c_int(0)
        ptr = _get_lib().poly_model_export_ir(self._ptr, ctypes.byref(out_len))
        if not ptr:
            error = _ffi.model_diagnostic(self._ptr)
            if error.severity == 2:
                raise self._error('Model export failed')
            return None
        data = bytes(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8 * out_len.value)).contents)
        _libc.free(ptr)
        return data

    def export_program(self):
        """Export the current placed compiled entrypoints as bound bytes."""
        out_len = ctypes.c_int(0)
        ptr = _get_lib().poly_model_export_program(self._ptr, ctypes.byref(out_len))
        if not ptr:
            error = _ffi.model_diagnostic(self._ptr)
            if error.severity == 2:
                raise self._error('Model export failed')
            return None
        data = bytes(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8 * out_len.value)).contents)
        _libc.free(ptr)
        return data

    # ── Bundle I/O ───────────────────────────────────────────────────

    def save_bundle(self, *, include_optimizer=True):
        """Save as a poly.bundle@1 byte array (IR + weights + metadata)."""
        if not self._ptr:
            raise RuntimeError('Model has been disposed')
        flags = EXPORT_WEIGHTS_PARAMS
        if include_optimizer:
            flags |= EXPORT_WEIGHTS_OPTIMIZER
        out_len = ctypes.c_int(0)
        ptr = _get_lib().poly_model_save_bundle_ex(self._ptr, ctypes.byref(out_len), flags)
        if not ptr:
            error = _ffi.model_diagnostic(self._ptr)
            if error.severity == 2:
                raise self._error('Model export failed')
            return None
        data = bytes(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8 * out_len.value)).contents)
        _libc.free(ptr)
        return data

    @staticmethod
    def from_bundle(data, *, runtime=None):
        """Load from a poly.bundle@1 byte array."""
        ctx = _import_context(runtime)
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        diagnostic = _ffi.PolyDiagnostic()
        ptr = _get_lib().poly_model_from_bundle_into(ctx, buf, len(data), 0, ctypes.byref(diagnostic))
        if not ptr:
            raise _ffi.diagnostic_exception(diagnostic, 'bundle import failed')
        return Model._from_handle(ptr, ctx)

    # ── Execution ────────────────────────────────────────────────────

    def set_optimizer(self, kind, lr=0.01, beta1=0.9, beta2=0.999,
                      eps=1e-8, weight_decay=0.0, momentum=0.0,
                      nesterov=False, classic=False):
        """Configure optimizer before first train_step."""
        ret = _get_lib().poly_model_set_optimizer_ex(
            self._ptr, _optimizer_kind(kind),
            ctypes.c_float(lr), ctypes.c_float(beta1), ctypes.c_float(beta2),
            ctypes.c_float(eps), ctypes.c_float(weight_decay),
            ctypes.c_float(momentum), bool(nesterov), bool(classic))
        if ret != 0:
            raise self._error(f'set_optimizer failed (ret={ret})')

    def set_learning_rate(self, lr):
        """Update a configured optimizer's rate without resetting state or graphs."""
        if _get_lib().poly_model_set_learning_rate(self._ptr, float(lr)) != 0:
            raise self._error('learning rate requires a configured optimizer and a finite nonnegative value', ValueError)
        return self

    def set_optimizer_groups(self, groups):
        """Assign named parameters to LR/decay groups before training.

        Repeating updates rates/decay for the named groups without resetting
        moments or compiled graphs. Reapply groups after loading a checkpoint.
        """
        if _get_lib().poly_model_set_optimizer_groups(self._ptr, json.dumps(groups).encode()) != 0:
            raise self._error('invalid optimizer groups', ValueError)
        return self

    def reset_transient(self):
        """Zero declared transient state without changing parameters or ordinary AUX."""
        if _get_lib().poly_model_reset_transient(self._ptr) != 0:
            raise self._error('reset of transient Model state failed')

    def forward(self, **inputs):
        """Run forward pass. Pass input arrays as keyword args (name=array).

        Returns named arrays, or owned Tensor results when any input is a Tensor.
        """
        return self.call('forward', inputs)

    def _error(self, fallback, kind=RuntimeError):
        error = _ffi.model_diagnostic(self._ptr)
        return _ffi.diagnostic_exception(error, fallback, kind)

    def last_error(self):
        """Return an owned snapshot of the current native Model error, or None."""
        if not self._ptr:
            raise RuntimeError('Model has been disposed')
        error = _ffi.model_diagnostic(self._ptr)
        return _ffi.diagnostic_exception(error, 'Model operation failed') if error.severity == 2 else None

    def call(self, entrypoint, inputs=None, *, controls=None, **kwargs):
        """Run an entrypoint. Tensor inputs select owned, device-resident Tensor outputs.

        Outside authoring capture, results are eager snapshots, not differentiable
        calls through the Model. During capture, Tensor calls inline value graphs.
        Their Runtime must remain alive; subsequent calls and Model disposal do
        not change them. Array-only inputs retain the NumPy output contract.
        With readback=False, return {} without collecting outputs; state and
        named output buffers remain available through read_buffer.
        A declared keyword input named readback takes precedence. Use an explicit
        input mapping to select the readback option for such an entrypoint.
        """
        readback = True
        if 'readback' in kwargs:
            lib = _get_lib()
            ep = str(entrypoint).encode('utf-8')
            named_input = inputs is None and any(
                lib.poly_model_entrypoint_input_name(self._ptr, ep, i) == b'readback'
                for i in range(lib.poly_model_entrypoint_input_count(self._ptr, ep)))
            if not named_input:
                readback = kwargs.pop('readback')
                if not isinstance(readback, bool):
                    raise TypeError('readback option must be boolean')
        if inputs is not None and kwargs:
            raise TypeError('Model.call accepts either an input mapping or keyword inputs')
        io = dict(inputs or kwargs)
        if _model_capture_active(self._ctx):
            from .tensor import Tensor
            if not readback or not io or not all(isinstance(value, Tensor) for value in io.values()):
                raise ValueError('Model composition requires Tensor inputs and returned outputs')
        bindings, n = self._make_bindings(io)
        control_rows = []
        for name, value in (controls or {}).items():
            value = operator.index(value)
            if not -(1 << 63) <= value < (1 << 63):
                raise OverflowError(f'control {name!r} is not representable as int64')
            control_rows.append(_ffi.PolyControlBinding(_name_bytes(name), value))
        control_array = (_ffi.PolyControlBinding * len(control_rows))(*control_rows)
        from .tensor import Tensor
        if readback and any(isinstance(value, Tensor) for value in io.values()):
            lib = _get_lib()
            ep = str(entrypoint).encode('utf-8')
            count = lib.poly_model_entrypoint_output_count(self._ptr, ep)
            if count < 0: raise ValueError(f"unknown entrypoint: {entrypoint}")
            handles = (_ffi._ptr * count)()
            if lib.poly_model_call_tensors_with_controls(self._ptr, ep, bindings, n,
                    control_array, len(control_rows), handles, count) != 0:
                raise self._error(f"Tensor call('{entrypoint}') failed")
            result = {}
            try:
                for i in range(count):
                    name = lib.poly_model_entrypoint_output_name(self._ptr, ep, i).decode()
                    result[name] = Tensor(_ctx=self._ctx, _tensor=handles[i],
                                          _device=lib.poly_device_name(lib.poly_tensor_device(handles[i])).decode()).is_param_(False)
                    handles[i] = None
            finally:
                for handle in handles:
                    if handle: lib.poly_tensor_release(handle)
            return result
        ret = _get_lib().poly_model_call_with_controls(
            self._ptr, str(entrypoint).encode('utf-8'), bindings, n, control_array, len(control_rows))
        if ret != 0:
            raise self._error(f"call('{entrypoint}') failed")
        return self._collect_outputs(str(entrypoint)) if readback else {}

    def train_step(self, inputs=None, *, entrypoint=None, **io):
        """Run one training step with a named mapping or input+target kwargs.

        Returns the loss value (float).
        """
        if inputs is not None and io:
            raise TypeError('Model.train_step accepts either an input mapping or keyword inputs')
        bindings, n = self._make_bindings(dict(inputs if inputs is not None else io))
        loss = ctypes.c_float(0.0)
        ret = _get_lib().poly_model_train_step(
            self._ptr, _name_bytes(entrypoint) if entrypoint is not None else None,
            bindings, n, ctypes.byref(loss))
        if ret != 0:
            raise self._error('train_step failed')
        return float(loss.value)

    def fit(self, data=None, *, epochs=1, optimizer=None, lr=0.01,
            beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
            momentum=0.0, nesterov=False, classic=False,
            on_step=None, entrypoint=None, batch_size=None, remainder='error', **io):
        """Train in input order; return one loss per optimizer step.

        With batch_size=None, repeat the supplied batch once per epoch. With
        batch_size, traverse arrays or device Tensors along axis zero each epoch.
        Batch extents must satisfy the sealed signature. Incomplete batches
        require remainder='drop', or 'keep' when the smaller extent is supported.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 0:
            raise ValueError('epochs must be a nonnegative integer')
        if data is not None and io:
            raise TypeError('Model.fit accepts either a data mapping or keyword inputs')
        bindings = dict(data if data is not None else io)
        if remainder not in ('error', 'drop', 'keep'):
            raise ValueError("remainder must be 'error', 'drop' or 'keep'")
        batches = 1
        if batch_size is not None:
            bindings, batches = self._fit_dataset(bindings, batch_size, remainder, entrypoint)
        if optimizer is not None:
            self.set_optimizer(
                _optimizer_kind(optimizer), lr=lr, beta1=beta1, beta2=beta2,
                eps=eps, weight_decay=weight_decay, momentum=momentum,
                nesterov=nesterov, classic=classic,
            )
        losses = []
        from .tensor import Tensor
        for _ in range(epochs):
            for batch in range(batches):
                current, owned = bindings, []
                try:
                    if batch_size is not None:
                        current = {}
                        for name, value in bindings.items():
                            start, stop = batch*batch_size, min((batch+1)*batch_size, value.shape[0])
                            if isinstance(value, Tensor):
                                sliced = value.shrink(((start, stop),) + (None,)*(value.ndim-1))
                                # Identity SHRINK may return the caller's Tensor.
                                if sliced is not value: owned.append(sliced)
                                current[name] = sliced
                            else:
                                current[name] = value[start:stop]
                    loss = self.train_step(current, entrypoint=entrypoint)
                finally:
                    for sliced in owned: sliced.dispose()
                losses.append(loss)
                if on_step is not None:
                    on_step(len(losses)-1, loss)
        return losses

    def _fit_dataset(self, data, batch_size, remainder, entrypoint):
        """Preflight the whole dataset before optimizer configuration or writes."""
        from .tensor import Tensor
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        entries = self.entrypoints()
        selected = [e for e in entries if e['name'] == entrypoint] if entrypoint is not None else [
            e for e in entries if e['objective']]
        if not selected and entrypoint is None:
            selected = [e for e in entries if e['name'] == 'loss']
        if len(selected) != 1:
            raise ValueError('fit requires one selected objective entrypoint')
        schema = {b['name']: b for b in self.bindings()}
        required = selected[0]['inputs'] or [n for n, b in schema.items() if b['role'] in (ROLE_INPUT, ROLE_TARGET)]
        if set(data) != set(required):
            raise ValueError('fit data must match the selected entrypoint inputs')
        normalized, count, bounds = {}, None, []
        for name, value in data.items():
            declared = schema[name]['shape']
            limits = schema[name]['shape_bounds']
            if not declared or not limits[0][0] <= batch_size <= limits[0][1]:
                raise ValueError(f"batch_size is outside the declared first-axis bounds of '{name}'")
            bounds.append(limits[0])
            if isinstance(value, Tensor):
                if value._ctx != self._ctx or not value._tensor:
                    raise ValueError(f"fit input '{name}' must be a live Tensor in its Runtime")
                native = True
                dtype = value._dtype_str
            else:
                value = np.asarray(value) if isinstance(value, np.ndarray) else np.asarray(value, dtype=np.float32)
                native = value.dtype.isnative
                dtype = value.dtype.name
            if not native or dtype != schema[name]['dtype']:
                raise TypeError(f"fit input '{name}' has the wrong storage dtype")
            width = math.prod(declared[1:])
            if not isinstance(value, Tensor) and value.ndim == 1 and width > 0 and value.size % width == 0:
                value = value.reshape((-1, *declared[1:]))
            if (value.ndim != len(declared) or value.shape[1:] != declared[1:] or
                    any(not isinstance(d, (int, np.integer)) or d < 0 for d in value.shape)):
                raise ValueError(f"fit input '{name}' has incompatible sample shape")
            if count is not None and count != value.shape[0]:
                raise ValueError('fit inputs must have the same sample count')
            count = value.shape[0]
            normalized[name] = value
        if count is None or count == 0 or (count < batch_size and remainder != 'keep'):
            raise ValueError('fit requires at least one complete batch')
        tail = count % batch_size
        if tail and (remainder == 'error' or (remainder == 'keep' and
                     any(not lower <= tail <= upper for lower, upper in bounds))):
            raise ValueError('unsupported incomplete batch remainder; use remainder="drop" or a permitted "keep" extent')
        return normalized, count // batch_size + int(bool(tail) and remainder == 'keep')

    # ── Internals ────────────────────────────────────────────────────

    def _make_bindings(self, io_dict):
        """Pack host arrays or borrowed Tensor handles for C admission."""
        from .tensor import Tensor
        n = len(io_dict)
        arr = (_ffi.PolyIOBinding * n)()
        owners = []
        lib = _get_lib()
        for i, (name, data) in enumerate(io_dict.items()):
            arr[i].name = name.encode('utf-8')
            if isinstance(data, Tensor):
                if data._ctx != self._ctx or not data._tensor:
                    raise ValueError(f"Model input '{name}' must be a live Tensor in its Runtime")
                arr[i].tensor = data._tensor
                owners.append(data)
                continue
            if isinstance(data, np.ndarray):
                data_shape = data.shape
                data = np.ascontiguousarray(data)
            else:
                # Preserve boolean storage; ordinary numeric lists/scalars
                # retain the documented float32 convenience conversion.
                data = np.asarray(data)
                if data.dtype.kind != 'b':
                    data = np.asarray(data, dtype=np.float32)
                # A plain number, like JS number input, is flat one-element
                # storage. A zero-dimensional ndarray above is explicitly scalar.
                data_shape = data.shape if data.ndim else (1,)
                data = np.ascontiguousarray(data)
            dtype_id = lib.poly_dtype_id_by_name(data.dtype.name.encode('utf-8'))
            if not data.dtype.isnative:
                raise TypeError('Model input arrays require native byte order')
            if dtype_id < 0:
                raise TypeError(f"unsupported Model input dtype: {data.dtype}")
            owners.append(data)
            arr[i].data = ctypes.c_void_p(data.ctypes.data)
            arr[i].nbytes = data.nbytes
            arr[i].dtype_id = dtype_id
            # Rank-one arrays retain the flat-storage contract. Higher ranks
            # and scalars carry concrete shape, not just an equal byte count.
            if len(data_shape) != 1:
                shape = (ctypes.c_int64 * max(1, len(data_shape)))(*data_shape)
                owners.append(shape)
                arr[i].shape = shape
                arr[i].ndim = len(data_shape)
        # Converted Python lists/scalars are not otherwise owned after this
        # method returns. Keep every contiguous array alive through the C call.
        arr._owners = owners
        return arr, n

    def _collect_outputs(self, entrypoint='forward'):
        """Read only outputs declared by the selected entrypoint."""
        if not self._ptr:
            raise RuntimeError('Model is disposed')
        result = {}
        specs = self._output_specs.get(entrypoint)
        if specs is None:
            lib = _get_lib()
            encoded = str(entrypoint).encode('utf-8')
            n_outputs = lib.poly_model_entrypoint_output_count(self._ptr, encoded)
            if n_outputs < 0:
                raise RuntimeError(f"unknown Model entrypoint '{entrypoint}'")
            specs = []
            for output_index in range(n_outputs):
                raw_name = lib.poly_model_entrypoint_output_name(self._ptr, encoded, output_index)
                if not raw_name:
                    raise RuntimeError(f"invalid output {output_index} for entrypoint '{entrypoint}'")
                name = raw_name.decode('utf-8')
                i = self.find_buf(name)
                if i < 0:
                    raise RuntimeError(f"entrypoint '{entrypoint}' references missing output '{name}'")
                specs.append((name, i, _storage_dtype(self.buf_dtype(i))))
            # Sealed signatures and declared dtypes are immutable. Never cache
            # current extents, host results, or placement-dependent storage.
            self._output_specs[entrypoint] = specs = tuple(specs)
        arrays = []
        for name, i, dtype in specs:
            shape = self.buf_current_shape(i)
            out = np.empty(shape, dtype=dtype)
            arrays.append(out)
            result[name] = out
        n = len(specs)
        if n:
            # Keep destinations alive through the device wait; publish nothing
            # if any buffer fails. Shapes remain live, never wrapper-cached.
            indices = (ctypes.c_int * n)(*(s[1] for s in specs))
            dsts = (ctypes.c_void_p * n)(*(a.ctypes.data for a in arrays))
            sizes = (ctypes.c_size_t * n)(*(a.nbytes for a in arrays))
            rc = _get_lib().poly_model_read_bufs(self._ptr, indices, dsts, sizes, n)
            if rc != 0:
                raise self._error(f'output read failed (ret={rc})')
        return result
