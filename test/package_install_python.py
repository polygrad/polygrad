"""Executed with -I inside a fresh installed-package environment."""

from pathlib import Path
import hashlib
import sys

import numpy as np
import polygrad
from polygrad import Model, Tensor, _ffi
from polygrad.models import Sequential
from polygrad.helpers import Context, TRAINING
from polygrad.nn import LSTMCell, optim
from polygrad.uop.ops import AxisType, KernelInfo, UOp
from polygrad.dtype import dtypes
from polygrad.llm.gguf import ggml_data_to_tensor


prefix = Path(sys.prefix).resolve()
assert Path(polygrad.__file__).resolve().is_relative_to(prefix), polygrad.__file__
library = Path(_ffi.get_lib()._name).resolve()
assert library.is_relative_to(prefix), library
assert Path(np.__file__).resolve().is_relative_to(prefix), np.__file__
print({'python': sys.version, 'numpy': np.__version__}, flush=True)
assert polygrad.optim is optim
assert polygrad.TRAINING is TRAINING
assert polygrad.linalg.det(Tensor([[0., 3.], [2., 1.]])).item() == -6
np.testing.assert_allclose(polygrad.linalg.svdvals(Tensor([[3., 0.], [0., 4.]])).numpy(), [4, 3])
# Same IQ3_XXS block and pinned-output digest as test_gguf.py. Execute it on
# the minimum interpreter: parsing/importing alone misses newer int methods.
block = ((np.arange(98, dtype=np.uint16) * 37 + 11) & 0xFF).astype(np.uint8)
block[:2] = np.asarray([1.0], dtype=np.float16).view(np.uint8)
decoded = ggml_data_to_tensor(Tensor(block, dtype=dtypes.uint8, device='INTERP').realize(), 256, 18)
assert hashlib.sha256(decoded.numpy().tobytes()).hexdigest() == (
    '35aa99c61a8a85f22c5fc116e83dcc80299c6f20d820774a00f0cda44d08cdbb')
np.testing.assert_array_equal(Tensor([1, 2, 3]).mul(2).numpy(), [2, 4, 6])


def check_replay_and_gradients():
    # Exercise the installed Python wrapper and its shared library together.
    n = polygrad.Variable('installed_length', 1, 8)

    @polygrad.Jit
    def step(state):
        x = state['x']
        return x, (x + state['bias']).realize()

    for k in (3, 4, 6, 2):
        x = Tensor(np.arange(16, dtype=np.float32)).realize().shrink(((0, n.bind(k)*2),))
        bias = Tensor([1.]).realize()
        original, output = step(dict(x=x, bias=bias) if k <= 4 else dict(bias=bias, x=x))
        assert original is x and output.sum().item() == k*(2*k+1)
    step.reset()

    z, x = Tensor([1., 2., 3., 4.]).realize(), Tensor([10., 20.])
    z[:2] *= x
    loss = z.square().sum()
    loss.backward()
    assert loss.item() == 1725
    np.testing.assert_array_equal(x.grad.numpy(), [20, 160])
    seed = Tensor([1, 2], dtype='int32')
    grad, = (x + 1).gradient(x, gradient=seed)
    assert grad.dtype == seed.dtype and grad[0].item() == grad.numpy()[0] == 1


check_replay_and_gradients()

import platform
if platform.machine().lower() in ('x86_64', 'amd64'):
    with polygrad.create(device='X86') as runtime:
        np.testing.assert_array_equal((runtime.Tensor([1., 2., 3.]) * 2).numpy(), [2, 4, 6])

def store_kernel(out, value, *, axis, convert):
    i = UOp.range(out.ctx, 4, 0, axis)
    value = value[i]
    if convert:
        value = value.cast('float32')
    return out[i].store(value).end(i).sink(arg=KernelInfo(name='package_store'))

# LOOP preserves scalar conversion. WEAK allows the four stores to vectorize.
for axis, convert in ((AxisType.LOOP, False), (AxisType.LOOP, True),
                      (AxisType.WEAK, False), (AxisType.WEAK, True)):
    reject = axis == AxisType.WEAK and not convert
    result = Tensor.empty(4).custom_kernel(
        Tensor([11, 22, 33, 44]), fxn=lambda out, value: store_kernel(out, value, axis=axis, convert=convert)
    )[0]
    try:
        values = result.numpy()
    except RuntimeError:
        if not reject:
            raise
    else:
        assert not reject, 'CPU vector STORE silently accepted mismatched dtypes'
        np.testing.assert_array_equal(values, [11, 22, 33, 44])

model = Sequential({'input': {'name': 'x', 'shape': [1], 'dtype': 'float32'},
                    'layers': [{'name': 'copy', 'type': 'identity'}], 'output': 'prediction'})
data = model.save_bundle(include_optimizer=False)
model.free()
restored = Model.from_bundle(data)
polygrad.clear_schedule_cache()
polygrad.collect()
np.testing.assert_array_equal(restored.forward(x=np.array([7], np.float32))['prediction'], [7])
restored.free()

# Correct predictions alone do not prove a composed export excluded training data.
samples = np.arange(19, dtype=np.float32)
x, history, scale = Tensor.empty(1), Tensor(samples), Tensor([2.])
child = Model.from_callable(lambda x: {'fit': x + history, 'serve': x * scale},
                            inputs={'x': x}, params={'history': history, 'scale': scale})
parent = Model.from_callable(lambda x: child.forward(x=x)['serve'], inputs={'x': x})
child.dispose()
payload = parent.save()
parent.dispose()
assert samples.tobytes() not in payload
predictor = Model.load(payload)
np.testing.assert_array_equal(predictor.forward(x=np.array([3], np.float32))['output'], [6])
assert {b['name'] for b in predictor.bindings()} == {'x', 'output', '__model.0'}
assert _ffi.get_lib().poly_model_call(predictor._ptr, b'missing', None, 0) != 0
cause = predictor.last_error()
predictor.dispose()
assert cause.code and 'missing' in str(cause)
scale.square().sum().backward()
assert scale.grad.item() == 4

cell = LSTMCell(2, 2, bias=False)
cell.weight_ih = Tensor.zeros(8, 2)
cell.weight_hh = Tensor.zeros(8, 2)
h, c = cell(Tensor.ones(1, 2), (Tensor.zeros(1, 2), Tensor.ones(1, 2)))
np.testing.assert_allclose(c.numpy(), [[.5, .5]])
np.testing.assert_allclose(h.numpy(), [[.23105858, .23105858]], atol=1e-6)
p = Tensor([[1., 2.], [3., 4.]])
optimizer = optim.Muon([p], lr=.1, ns_steps=2)
with Context(TRAINING=1):
    assert polygrad.TRAINING.value == 1
    for _ in range(2):
        p.grad = Tensor([[.1, -.2], [.3, -.4]])
        optimizer.step()
assert polygrad.TRAINING.value == 0
np.testing.assert_allclose(p.numpy(), [[1.03743243, 2.11009645], [2.77558279, 4.05183554]],
                           atol=2e-5, rtol=2e-5)
print({'package': polygrad.__file__, 'library': str(library),
       'sha256': hashlib.sha256(library.read_bytes()).hexdigest(), 'capture': True, 'backward': True,
       'tensor': True, 'model_bundle': True, 'lstm': True, 'muon': True, 'cache_clear': True,
       'gguf_iq3_xxs': True})
