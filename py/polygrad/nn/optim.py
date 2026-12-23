"""nn.optim -- thin frontend wrappers over the C optimizer graph builders."""

from .. import _ffi
import ctypes
import math
from ..dtype import dtypes, least_upper_dtype, to_dtype
from ..helpers import TRAINING
from ..tensor import Tensor, _ptr_value


OPTIM_SGD = 1
OPTIM_ADAM = 2
OPTIM_ADAMW = 3
OPTIM_LARS = 4
OPTIM_LAMB = 5
OPTIM_RMSPROP = 6


def _dedup(items):
    out = []
    seen = set()
    for x in items:
        k = id(x)
        if k in seen:
            continue
        seen.add(k)
        out.append(x)
    return out


def _ptr_array(items):
    if not items:
        return None
    return (_ffi._ptr * len(items))(*[x._tensor for x in items])


def _bind_runtime(runtime):
    import functools
    from types import SimpleNamespace

    def bind(constructor):
        @functools.wraps(constructor)
        def create(params, *args, **kwargs):
            runtime._check_live()
            params = list(params)
            if any(p._ctx != runtime._ctx for p in params):
                raise ValueError('optimizer parameter belongs to another Runtime')
            return constructor(params, *args, **kwargs)
        return create

    def group(*optimizers):
        runtime._check_live()
        if any(p._ctx != runtime._ctx for opt in optimizers for p in opt.params):
            raise ValueError('optimizer belongs to another Runtime')
        return OptimizerGroup(*optimizers)

    return SimpleNamespace(**{name: bind(globals()[name]) for name in
        ('Optimizer', 'SGD', 'Adam', 'AdamW', 'LARS', 'LAMB', 'Muon', 'RMSprop')}, OptimizerGroup=group)


def _run_step(optimizers, realize):
    if not optimizers:
        return []
    ctx = optimizers[0]._ctx
    if any(opt._ctx != ctx for opt in optimizers):
        raise ValueError('optimizer group must share one Runtime')
    # Validate the whole group before attaching the first update. Keep old
    # roots alive until the combined schedule has actually been admitted.
    prepared = [opt._prepare_step() for opt in optimizers]
    if _ffi._lib.poly_optim_begin_step(ctx) != 0:
        raise RuntimeError('cannot begin optimizer step')
    success = False
    try:
        scheduled = [t for opt, args in zip(optimizers, prepared) for t in opt._build_step(*args)]
        if realize and scheduled:
            scheduled[0].realize(*scheduled[1:])
        success = True
        return scheduled
    finally:
        _ffi._lib.poly_optim_end_step(ctx, success)


class Optimizer:
    """Base optimizer class.

    Python owns the parameter/state Tensor handles. The update math is built by
    src/nn/optim.c so Model training and standalone frontend optimizers share
    one optimizer implementation.
    """

    def __init__(self, params, lr=0.001, device=None, fused=False):
        self.fused = bool(fused)
        lr_tensor = lr if isinstance(lr, Tensor) else None
        self._disposed = False
        lr_value = None if lr_tensor is not None else float(lr)
        if lr_value is not None and lr_value < 0:
            raise ValueError(f"Invalid learning rate: {lr_value}")
        params = list(params)
        self.params = _dedup([p for p in params if p.is_param])
        if not self.params:
            raise AssertionError("optimizer must have at least one param")
        if self.fused:
            self.pos_params = [0]
            for p in self.params:
                self.pos_params.append(self.pos_params[-1] + p.numel())
        self.buffers = _dedup([p for p in params if not p.is_param])
        self.device = device or self.params[0].device
        self._ctx = self.params[0]._ctx
        if lr_tensor is not None:
            lr_dtype = to_dtype(lr_tensor.dtype)
            if lr_tensor._ctx != self._ctx:
                raise ValueError("learning rate Tensor must share the optimizer context")
            if lr_tensor.device != str(self.device).upper():
                raise ValueError("learning rate Tensor must share the optimizer device")
            if lr_tensor.shape not in ((), (1,)):
                raise ValueError("learning rate Tensor must be scalar or have shape (1,)")
            if not dtypes.is_float(lr_dtype) or lr_dtype.bitsize < 32:
                raise TypeError("learning rate Tensor must have at least float32 precision")
            self.lr = lr_tensor
        else:
            self.lr = Tensor(
                [lr_value],
                dtype=least_upper_dtype(dtypes.default_float, dtypes.float32),
                device=self.device,
                _ctx=self._ctx,
            )
        # lr is replaceable; ownership stays with the Tensor we allocated.
        self._owned_lr = self.lr if lr_tensor is None else None
        if _ffi._lib.poly_tensor_prepare_parameters(self._ctx, _ptr_array(self.params), len(self.params)):
            raise RuntimeError("cannot prepare optimizer parameters")

    def _new_optim_param(self):
        shapes = [(self.pos_params[-1],)] if self.fused else [p.shape for p in self.params]
        return [Tensor.zeros(shape, dtype="float32", device=self.device, _ctx=self._ctx)
                for shape in shapes]

    def zero_grad(self):
        for p in self.params:
            p._grad = None

    def _config(self):
        raise NotImplementedError

    def _state_args(self):
        return None, None, None, None, []

    def _prepare_step(self):
        if self._disposed:
            raise RuntimeError('optimizer has been disposed')
        # Current tinygrad/nn/optim.py:41-47. Optimizer effects are only valid
        # inside the shared training context used by dropout and BatchNorm.
        if not TRAINING:
            raise RuntimeError(
                f"TRAINING={TRAINING.value}, TRAINING must be enabled to use the optimizer.\n"
                "                - help: Consider using Context(TRAINING=1) before calling Optimizer.step()."
            )
        grads = []
        for p in self.params:
            if p.grad is None:
                raise RuntimeError("optimizer parameter has no gradient")
            grads.append(p.grad)

        m_state, v_state, bc1, bc2, state_tensors = self._state_args()
        cfg = self._config()
        if not isinstance(self.lr, Tensor) or self.lr._ctx != self._ctx:
            raise ValueError("learning rate Tensor must share the optimizer context")
        if self.lr.device != str(self.device).upper() or self.lr.shape not in ((), (1,)):
            raise ValueError("learning rate Tensor must be scalar or shape (1,) on the optimizer device")
        lr_dtype = to_dtype(self.lr.dtype)
        if not dtypes.is_float(lr_dtype) or lr_dtype.bitsize < 32:
            raise TypeError("learning rate Tensor must have at least float32 precision")
        params_arr = _ptr_array(self.params)
        grads_arr = _ptr_array(grads)
        count = 1 if self.fused else len(self.params)
        if any(state and len(state) != count for state in (m_state, v_state)):
            raise ValueError('optimizer state count does not match parameters')
        m_arr = _ptr_array(m_state)
        v_arr = _ptr_array(v_state)

        return cfg, params_arr, grads_arr, m_arr, v_arr, bc1, bc2, state_tensors

    def _build_step(self, cfg, params_arr, grads_arr, m_arr, v_arr, bc1, bc2, state_tensors):
        needed = _ffi._lib.poly_optim_build_step_ex(
            self._ctx, self.fused, cfg, self.lr._tensor, params_arr, grads_arr, len(self.params),
            m_arr, v_arr, bc1._tensor if bc1 is not None else None,
            bc2._tensor if bc2 is not None else None, None, 0,
        )
        if needed < 0:
            raise _ffi.context_exception(self._ctx, "optimizer step graph build failed")

        out_arr = (_ffi._ptr * needed)()
        rc = _ffi._lib.poly_optim_build_step_ex(
            self._ctx, self.fused, cfg, self.lr._tensor, params_arr, grads_arr, len(self.params),
            m_arr, v_arr, bc1._tensor if bc1 is not None else None,
            bc2._tensor if bc2 is not None else None, out_arr, needed,
        )
        if rc < 0:
            raise _ffi.context_exception(self._ctx, "optimizer step graph build failed")

        by_ptr = {_ptr_value(t._tensor): t for t in self.params + state_tensors}
        scheduled = []
        for i in range(rc):
            t = by_ptr.get(_ptr_value(out_arr[i]))
            if t is None:
                raise RuntimeError("optimizer step graph returned an unknown tensor")
            scheduled.append(t)
        return scheduled + self.buffers

    def schedule_step(self):
        return _run_step([self], False)

    def step(self):
        _run_step([self], True)

    def dispose(self):
        """Release owned state, preserving parameters, gradients and supplied LRs."""
        if self._disposed:
            return
        self._disposed = True
        for tensor in self._state_args()[4]:
            tensor.dispose()
        if self._owned_lr is not None:
            self._owned_lr.dispose()


class OptimizerGroup:
    """Combine multiple optimizers behind tinygrad's OptimizerGroup API."""

    def __init__(self, *optimizers):
        self.optimizers = optimizers
        self._disposed = False
        self.params = [p for o in optimizers for p in o.params]
        self.buffers = [b for o in optimizers for b in o.buffers]

    def __getitem__(self, i):
        return self.optimizers[i]

    def zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad()

    def _members(self):
        if self._disposed:
            raise RuntimeError('optimizer group has been disposed')
        return [o for opt in self.optimizers for o in (opt._members() if isinstance(opt, OptimizerGroup) else [opt])]

    def schedule_step(self):
        return _run_step(self._members(), False)

    def step(self):
        _run_step(self._members(), True)

    def dispose(self):
        """Close each contained optimizer without changing parameter gradients."""
        if self._disposed:
            return
        self._disposed = True
        error = None
        for opt in _dedup(self.optimizers):
            try:
                opt.dispose()
            except Exception as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error


class SGD(Optimizer):
    """Stochastic gradient descent with tinygrad-compatible momentum options."""

    def __init__(
        self,
        params,
        lr=0.001,
        momentum=0.0,
        weight_decay=0.0,
        nesterov=False,
        classic=False,
        device=None,
        fused=False,
    ):
        if momentum < 0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        super().__init__(params, lr, device=device, fused=fused)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.nesterov = bool(nesterov)
        self.classic = bool(classic)
        self.b = self._new_optim_param() if self.momentum else []
        self.velocities = self.b

    def _config(self):
        return _ffi.PolyOptimConfig(
            OPTIM_SGD, 0.0, 0.0, 0.0, self.weight_decay, self.momentum,
            self.nesterov, self.classic,
        )

    def _state_args(self):
        return (self.b if self.momentum else None), None, None, None, self.b


class RMSprop(Optimizer):
    """Uncentered RMSprop, with zero square averages and epsilon outside sqrt.

    Supports momentum and coupled weight decay. State uses at least float32.
    Centered RMSprop and TensorFlow's different initialization/epsilon convention
    are separate variants and are not selected implicitly.
    """

    def __init__(self, params, lr=.01, alpha=.99, eps=1e-8, momentum=0., weight_decay=0., device=None):
        for name, value in [('alpha', alpha), ('eps', eps), ('momentum', momentum), ('weight_decay', weight_decay)]:
            if not math.isfinite(value) or value < 0:
                raise ValueError(name+' must be finite and nonnegative')
        if alpha > 1:
            raise ValueError('alpha must not exceed one')
        if not isinstance(lr, Tensor) and (not math.isfinite(lr) or lr < 0):
            raise ValueError('learning rate must be finite and nonnegative')
        super().__init__(params, lr, device=device)
        self.alpha, self.eps, self.momentum, self.weight_decay = float(alpha), float(eps), float(momentum), float(weight_decay)
        self.square_avg = [Tensor.zeros(p.shape, dtype=least_upper_dtype(to_dtype(p.dtype), dtypes.float32),
            device=self.device, _ctx=self._ctx).is_param_(False) for p in self.params]
        self.momentum_buffer = [Tensor.zeros(p.shape, dtype=least_upper_dtype(to_dtype(p.dtype), dtypes.float32),
            device=self.device, _ctx=self._ctx).is_param_(False) for p in self.params] if momentum else []

    def _config(self):
        return _ffi.PolyOptimConfig(OPTIM_RMSPROP, 0., self.alpha, self.eps, self.weight_decay, self.momentum, False, False)

    def _state_args(self):
        return self.momentum_buffer or None, self.square_avg, None, None, self.momentum_buffer+self.square_avg


class Adam(Optimizer):
    """Adam optimizer using core-built beta-power and moment update graphs."""

    def __init__(
        self,
        params,
        lr=0.001,
        betas=None,
        eps=1e-8,
        weight_decay=0.0,
        b1=0.9,
        b2=0.999,
        device=None,
        fused=False,
    ):
        if weight_decay:
            raise ValueError("Adam weight_decay is not tinygrad-compatible; use AdamW")
        if betas is not None:
            b1, b2 = betas
        super().__init__(params, lr, device=device, fused=fused)
        self.b1, self.b2 = float(b1), float(b2)
        self.eps = float(eps)
        self.weight_decay = 0.0
        self.m = self._new_optim_param()
        self.v = self._new_optim_param()
        self.b1_t = Tensor.ones(
            1, dtype="float32", device=self.device, _ctx=self._ctx,
        ).is_param_(False)
        self.b2_t = Tensor.ones(
            1, dtype="float32", device=self.device, _ctx=self._ctx,
        ).is_param_(False)
        self._bc1 = self.b1_t
        self._bc2 = self.b2_t

    def _kind(self):
        return OPTIM_ADAM

    def _config(self):
        return _ffi.PolyOptimConfig(
            self._kind(), self.b1, self.b2, self.eps, self.weight_decay, 0.0,
            False, False,
        )

    def _state_args(self):
        return self.m, self.v, self.b1_t, self.b2_t, self.m + self.v + [self.b1_t, self.b2_t]


class AdamW(Adam):
    """AdamW optimizer with decoupled weight decay, built in the C core."""

    def __init__(
        self,
        params,
        lr=0.001,
        betas=None,
        eps=1e-8,
        weight_decay=0.01,
        b1=0.9,
        b2=0.999,
        device=None,
        fused=False,
    ):
        super().__init__(
            params, lr=lr, betas=betas, eps=eps, weight_decay=0.0,
            b1=b1, b2=b2, device=device, fused=fused,
        )
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        self.weight_decay = float(weight_decay)

    def _kind(self):
        return OPTIM_ADAMW


class LARS(SGD):
    """Shared C LARS update, including Muon's optional Newton-Schulz transform."""

    def __init__(self, params, lr=.001, momentum=.9, weight_decay=1e-4, ns_steps=0, ns_coefficients=None,
                 nesterov=False, classic=True, pre_wd=True, tcoef=.001, device=None, fused=False):
        super().__init__(params, lr, momentum, weight_decay, nesterov, classic, device, fused)
        self.ns_steps, self.ns_coefficients = int(ns_steps), tuple(ns_coefficients or ())
        self.pre_wd, self.tcoef = bool(pre_wd), float(tcoef)
        self._ns_coefficients = (ctypes.c_double * len(self.ns_coefficients))(*self.ns_coefficients)

    def _config(self):
        cfg = super()._config()
        cfg.kind, cfg.tcoef, cfg.pre_wd = OPTIM_LARS, self.tcoef, self.pre_wd
        cfg.ns_steps, cfg.n_ns_coefficients = self.ns_steps, len(self.ns_coefficients)
        cfg.ns_coefficients = self._ns_coefficients
        return cfg


def Muon(params, lr=.001, momentum=.95, weight_decay=.1, ns_steps=5, ns_coefficients=(3.4445, -4.775, 2.0315),
         nesterov=True, device=None, fused=False):
    if fused:
        raise AssertionError("FUSE_OPTIM not allowed for Muon optimizer")
    return LARS(params, lr, momentum, weight_decay, ns_steps, ns_coefficients, nesterov,
                classic=False, pre_wd=False, tcoef=0., device=device, fused=fused)


class LAMB(AdamW):
    """Adam moments and guarded trust-ratio scaling from the shared C builder."""

    def __init__(self, params, lr=.001, b1=.9, b2=.999, eps=1e-6, weight_decay=0., adam=False, device=None, fused=False):
        super().__init__(params, lr=lr, b1=b1, b2=b2, eps=eps, weight_decay=weight_decay, device=device, fused=fused)
        self.adam = bool(adam)

    def _kind(self):
        return OPTIM_ADAMW if self.adam else OPTIM_LAMB
