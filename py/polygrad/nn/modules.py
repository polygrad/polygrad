"""nn.modules — Stateful neural network layers (tinygrad-compatible)."""

import math
import ctypes
from .. import _ffi
from ..dtype import dtypes
from ..helpers import TRAINING
from ..tensor import Tensor


class Linear:
    """y = x @ weight.T + bias"""
    _Tensor = Tensor
    def __init__(self, in_features, out_features, bias=True):
        bound = 1 / math.sqrt(in_features)
        self.weight = self._Tensor.uniform(out_features, in_features, low=-bound, high=bound)
        self.bias = None
        if bias:
            self.bias = self._Tensor.uniform(out_features, low=-bound, high=bound)

    def __call__(self, x):
        x._check_runtime(self.weight, self.bias)
        core = _ffi._lib.poly_tensor_linear_apply(x._ctx, x._tensor, self.weight._tensor,
                                                  self.bias._tensor if self.bias is not None else None)
        return x._make_result_from_core(core, None)


class LayerNorm:
    """Layer normalization."""
    _Tensor = Tensor
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.axis = tuple(-1 - i for i in range(len(self.normalized_shape)))
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = None
        self.bias = None
        if elementwise_affine:
            self.weight = self._Tensor.ones(*normalized_shape)
            self.bias = self._Tensor.zeros(*normalized_shape)

    def __call__(self, x):
        x._check_runtime(self.weight, self.bias)
        # Pinned nn.LayerNorm normalizes the entire declared trailing shape.
        if x.shape[-len(self.normalized_shape):] != self.normalized_shape:
            raise ValueError(f"last dimensions of {x.shape} must match {self.normalized_shape}")
        axes = (ctypes.c_int64 * len(self.axis))(*self.axis)
        core = _ffi._lib.poly_tensor_layernorm_axes_apply(x._ctx, x._tensor,
            self.weight._tensor if self.weight is not None else None,
            self.bias._tensor if self.bias is not None else None, axes, len(self.axis), self.eps)
        return x._make_result_from_core(core, x.shape)


class LayerNorm2d(LayerNorm):
    """Channel-first 2D LayerNorm through the pinned NHWC composition."""

    def __call__(self, x):
        # Pinned tinygrad/nn/__init__.py:263-278.
        return super().__call__(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GroupNorm:
    """Group normalization."""
    _Tensor = Tensor
    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True):
        if num_channels % num_groups != 0:
            raise ValueError('num_channels must be divisible by num_groups')
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = None
        self.bias = None
        if affine:
            self.weight = self._Tensor.ones(num_channels)
            self.bias = self._Tensor.zeros(num_channels)

    def __call__(self, x):
        x._check_runtime(self.weight, self.bias)
        shape = x.shape
        if len(shape) < 2:
            raise ValueError('GroupNorm expects input with at least 2 dimensions')
        if shape[1] != self.num_channels:
            raise ValueError(f'GroupNorm expected C={self.num_channels}, got C={shape[1]}')
        core = _ffi._lib.poly_tensor_groupnorm_apply(x._ctx, x._tensor,
            self.weight._tensor if self.weight is not None else None,
            self.bias._tensor if self.bias is not None else None, self.num_groups, self.eps)
        return x._make_result_from_core(core, x.shape)


class RMSNorm:
    """Root Mean Square Layer Normalization."""
    _Tensor = Tensor
    def __init__(self, dim, eps=1e-6, elementwise_affine=True):
        self.eps = eps
        self.weight = self._Tensor.ones(dim) if elementwise_affine else None

    def __call__(self, x):
        x._check_runtime(self.weight)
        core = _ffi._lib.poly_tensor_rmsnorm_apply(x._ctx, x._tensor,
            self.weight._tensor if self.weight is not None else None, self.eps)
        return x._make_result_from_core(core, x.shape)


class Embedding:
    """Lookup table embedding (pure tensor ops, autograd-compatible).

    Port of tinygrad's Tensor._embedding_fwd:
      arange(vocab) == idx.unsqueeze(-1) → selector mask
      mask.unsqueeze(-1).where(weight, 0).sum(-2) → gathered rows
    """
    _Tensor = Tensor

    def __init__(self, vocab_size, embed_dim):
        # Pinned nn.Embedding uses this exact initializer
        # (tinygrad/nn/__init__.py:384-385; mixin/rand.py:191-204).
        self.weight = self._Tensor.glorot_uniform(vocab_size, embed_dim)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def __call__(self, idx):
        idx._check_runtime(self.weight)
        # Pinned nn.Embedding rejects non-integer indices before building the
        # selector graph (nn/__init__.py:388-392).
        if not dtypes.is_int(idx.dtype):
            raise TypeError(f'Expected integer dtype for index in embedding, got {idx.dtype}')
        arange = Tensor.arange(self.vocab_size, _ctx=idx._ctx)
        # Preserve pinned ordered CMPNE topology: arange == idx.unsqueeze(-1)
        # (tinygrad/nn/__init__.py:368-369).
        mask = arange.eq(idx.unsqueeze(-1))
        return mask.unsqueeze(-1).where(self.weight, 0).sum(
            axis=-2, dtype=self.weight.dtype
        )


class Dropout:
    """Dropout layer (training only)."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, x):
        # Polygrad's module convenience delegates the pinned Tensor contract,
        # including probability admission, p=1 and the shared training mode.
        return x.dropout(self.p)


class Conv2d:
    """2D convolution."""
    _Tensor = Tensor
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_size = tuple(kernel_size)
        if isinstance(padding, str):
            if padding.lower() != 'same':
                raise ValueError(f"Invalid padding string {padding!r}, only 'same' is supported")
            if stride != 1:
                raise ValueError("padding='same' is not supported for strided convolutions")
            dilation_tuple = (dilation,) * len(kernel_size) if isinstance(dilation, int) else tuple(dilation)
            padding = tuple(v for d, k in zip(dilation_tuple[::-1], kernel_size[::-1])
                            for v in (d * (k - 1) // 2, d * (k - 1) - d * (k - 1) // 2))
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.padding = padding
        bound = 1 / math.sqrt(in_channels * math.prod(kernel_size))
        self.weight = self._Tensor.uniform(
            out_channels, in_channels // groups, *kernel_size, low=-bound, high=bound
        )
        self.bias = None
        if bias:
            self.bias = self._Tensor.uniform(out_channels, low=-bound, high=bound)

    def __call__(self, x):
        x._check_runtime(self.weight, self.bias)
        return x.conv2d(self.weight, self.bias, self.groups, self.stride, self.dilation, self.padding)


def Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True,
           *, _factory=Conv2d):
    return _factory(in_channels, out_channels, (kernel_size,), stride, padding, dilation, groups, bias)


class ConvTranspose2d(Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0,
                 dilation=1, groups=1, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        # nn.ConvTranspose2d reverses the channel layout, not the bias layout.
        bound = 1 / math.sqrt(in_channels * math.prod(self.kernel_size))
        self.weight = self._Tensor.uniform(in_channels, out_channels // groups, *self.kernel_size, low=-bound, high=bound)
        self.output_padding = output_padding

    def __call__(self, x):
        x._check_runtime(self.weight, self.bias)
        return x.conv_transpose2d(self.weight, self.bias, self.groups, self.stride, self.dilation,
                                  self.padding, self.output_padding)


def ConvTranspose1d(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0,
                    dilation=1, groups=1, bias=True, *, _factory=ConvTranspose2d):
    return _factory(in_channels, out_channels, (kernel_size,), stride, padding, output_padding, dilation, groups, bias)


class InstanceNorm:
    _Tensor = Tensor
    def __init__(self, num_features, eps=1e-5, affine=True):
        self.num_features, self.eps = num_features, eps
        self.weight = self._Tensor.ones(num_features) if affine else None
        self.bias = self._Tensor.zeros(num_features) if affine else None

    def __call__(self, x):
        x._check_runtime(self.weight, self.bias)
        core = _ffi._lib.poly_tensor_instancenorm_apply(x._ctx, x._tensor,
            self.weight._tensor if self.weight is not None else None,
            self.bias._tensor if self.bias is not None else None, self.num_features, self.eps)
        return x._make_result_from_core(core, x.shape)


def gated_delta_rule(q, k, v, log_decay, beta, state=None, *, chunk_size=64, normalize_qk=True):
    """Causal delta attention; return (output, final_state), without mutating state.

    q/k: [batch, time, heads, key_width]; v: [batch, time, heads, value_width].
    log_decay/beta: [batch, time, heads], with log_decay <= 0 and beta in [0,1].
    Optional state: [batch, heads, key_width, value_width], initially zero.
    Shapes must be concrete. chunk_size is a power of two in [1,64]. Computation
    and final_state use float32; output uses q's dtype. normalize_qk divides by
    sqrt(sum(x*x)+1e-6). All graph construction is shared C logic.
    """
    inputs = (q,k,v,log_decay,beta,state)
    q._check_runtime(*inputs)
    if not isinstance(chunk_size, int) or not 1 <= chunk_size <= 64:
        raise ValueError('chunk_size must be an integer in [1,64]')
    out, final = _ffi._ptr(), _ffi._ptr()
    if _ffi._lib.poly_tensor_gated_delta_rule(q._ctx, *(t._tensor if t is not None else None for t in inputs),
            chunk_size, normalize_qk, ctypes.byref(out), ctypes.byref(final)):
        raise ValueError('gated_delta_rule requires compatible concrete floating shapes and a power-of-two chunk_size in [1,64]')
    return (q._make_result_from_core(out, v.shape),
            q._make_result_from_core(final, (q.shape[0],q.shape[2],q.shape[3],v.shape[3])))


class LSTMCell:
    _Tensor = Tensor
    def __init__(self, input_size, hidden_size, bias=True):
        bound = 1 / math.sqrt(hidden_size)
        self.weight_ih = self._Tensor.uniform(hidden_size * 4, input_size, low=-bound, high=bound)
        self.weight_hh = self._Tensor.uniform(hidden_size * 4, hidden_size, low=-bound, high=bound)
        self.bias_ih = self._Tensor.zeros(hidden_size * 4) if bias else None
        self.bias_hh = self._Tensor.zeros(hidden_size * 4) if bias else None

    def __call__(self, x, hc=None):
        h, c = (None, None) if hc is None else hc
        inputs = (x, h, c, self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh)
        x._check_runtime(*inputs)
        new_h, new_c = _ffi._ptr(), _ffi._ptr()
        if _ffi._lib.poly_tensor_lstm_cell(x._ctx, *(t._tensor if t is not None else None for t in inputs),
                                          ctypes.byref(new_h), ctypes.byref(new_c)) != 0:
            raise RuntimeError("poly_tensor_lstm_cell failed")
        shape = (x.shape[0], self.weight_hh.shape[1])
        return x._make_result_from_core(new_h, shape), x._make_result_from_core(new_c, shape)


class BatchNorm:
    """Batch normalization."""
    _Tensor = Tensor
    # Pinned tinygrad/nn/__init__.py:35-60.
    def __init__(self, sz, eps=1e-5, affine=True, track_running_stats=True, momentum=0.1):
        self.eps, self.track_running_stats, self.momentum = eps, track_running_stats, momentum
        self.weight = self._Tensor.ones(sz) if affine else None
        self.bias = self._Tensor.zeros(sz) if affine else None
        self.num_batches_tracked = self._Tensor.zeros(dtype='long').is_param_(False)
        if track_running_stats:
            self.running_mean = self._Tensor.zeros(sz).is_param_(False)
            self.running_var = self._Tensor.ones(sz).is_param_(False)

    def calc_stats(self, x):
        x._check_runtime(self.running_mean if self.track_running_stats else None,
                         self.running_var if self.track_running_stats else None)
        mean, var = _ffi._ptr(), _ffi._ptr()
        if _ffi._lib.poly_tensor_batchnorm_stats(x._ctx, x._tensor,
                self.running_mean._tensor if self.track_running_stats else None,
                self.running_var._tensor if self.track_running_stats else None,
                bool(TRAINING), ctypes.byref(mean), ctypes.byref(var)) != 0:
            raise RuntimeError('poly_tensor_batchnorm_stats failed')
        return x._make_result_from_core(mean, None), x._make_result_from_core(var, None)

    def __call__(self, x):
        x._check_runtime(self.weight, self.bias, self.num_batches_tracked,
                         self.running_mean if self.track_running_stats else None,
                         self.running_var if self.track_running_stats else None)
        core = _ffi._lib.poly_tensor_batchnorm_apply(x._ctx, x._tensor,
            self.weight._tensor if self.weight is not None else None,
            self.bias._tensor if self.bias is not None else None,
            self.running_mean._tensor if self.track_running_stats else None,
            self.running_var._tensor if self.track_running_stats else None,
            self.num_batches_tracked._tensor, bool(TRAINING), self.eps, self.momentum)
        return x._make_result_from_core(core, x.shape)


class BatchRenorm:
    """Feature-wise FP32 batch renormalization with explicitly admitted state updates.

    Calling the layer uses frozen running statistics. prepare(x) returns a training
    output and detached [mean, sample variance] rows. Realize both before committing
    the accepted moments or reusing the inputs. commit returns the three state tensors.
    """
    _Tensor = Tensor

    def __init__(self, num_features, eps=0.001, momentum=0.01, affine=True, warmup_steps=100_000):
        if type(num_features) is not int or num_features < 1:
            raise ValueError('num_features must be a positive integer')
        if type(warmup_steps) is not int or not 0 <= warmup_steps <= 2**31 - 1:
            raise ValueError('warmup_steps must be a nonnegative int32')
        if not math.isfinite(eps) or eps <= 0 or not 0 <= momentum <= 1:
            raise ValueError('eps must be finite and positive and momentum must be in [0, 1]')
        self.eps, self.momentum, self.warmup_steps = eps, momentum, warmup_steps
        self.ra_mean = self._Tensor.zeros(num_features, dtype='float32').is_param_(False)
        self.ra_var = self._Tensor.ones(num_features, dtype='float32').is_param_(False)
        self.steps = self._Tensor.zeros(dtype='int64').is_param_(False)
        self.scale = self._Tensor.ones(num_features, dtype='float32') if affine else None
        self.bias = self._Tensor.zeros(num_features, dtype='float32') if affine else None

    def _check_input(self, x):
        x._check_runtime(self.ra_mean, self.ra_var, self.steps, self.scale, self.bias)
        if x.dtype != dtypes.float32 or x.ndim != 2 or x.shape[1:] != self.ra_mean.shape:
            raise ValueError('BatchRenorm expects float32 [batch, num_features]')

    def __call__(self, x):
        self._check_input(x)
        core = _ffi._lib.poly_tensor_batchnorm_apply(x._ctx, x._tensor,
            self.scale._tensor if self.scale is not None else None, self.bias._tensor if self.bias is not None else None,
            self.ra_mean._tensor, self.ra_var._tensor, self.steps._tensor, False, self.eps, self.momentum)
        return x._make_result_from_core(core, x.shape)

    def prepare(self, x):
        self._check_input(x)
        if x.shape[0] < 2:
            raise ValueError('BatchRenorm training needs at least two samples')
        out, stats = _ffi._ptr(), _ffi._ptr()
        if _ffi._lib.poly_tensor_batchrenorm_prepare(x._ctx, x._tensor,
                self.scale._tensor if self.scale is not None else None, self.bias._tensor if self.bias is not None else None,
                self.ra_mean._tensor, self.ra_var._tensor, self.steps._tensor, self.warmup_steps, self.eps,
                ctypes.byref(out), ctypes.byref(stats)) != 0:
            raise RuntimeError('poly_tensor_batchrenorm_prepare failed')
        return x._make_result_from_core(out, x.shape), x._make_result_from_core(stats, (2, x.shape[1]))

    def commit(self, stats):
        stats._check_runtime(self.ra_mean, self.ra_var, self.steps)
        if _ffi._lib.poly_tensor_batchrenorm_commit(stats._ctx, self.ra_mean._tensor, self.ra_var._tensor,
                self.steps._tensor, stats._tensor, self.momentum) != 0:
            raise ValueError('BatchRenorm commit requires float32 [2, num_features] moments in the same runtime')
        # A separately captured forward reads these buffers directly on its next replay.
        self.ra_mean.realize(self.ra_var, self.steps)
        return self.ra_mean, self.ra_var, self.steps
