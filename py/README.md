# Polygrad Python

Polygrad is a tensor library and JIT compiler built around a C11 port of
tinygrad. It provides automatic differentiation, neural-network
layers, optimizers and NumPy data exchange. Models saved in Python can load in
JavaScript without their original Python classes.

[Project overview and shared C/runtime reference](https://github.com/polygrad/polygrad#readme) | [JavaScript guide](https://github.com/polygrad/polygrad/blob/main/js/README.md)

## Contents

- **Start here** · [Install](#install) · [Calculate with tensors](#quickstart-tensors) · [Fit and export a line](#quickstart-models)
- **Write a program** · [Tensors and NumPy](#working-with-tensors) · [Training](#training) · [Models and batches](#models)
- **Run it repeatedly** · [Devices and runtimes](#devices-and-runtimes) · [JIT and compile](#jit-and-compile)
- **Solve a problem** · [Linear algebra](#linear-algebra) · [Tabular models](#tabular-models) · [Import a checkpoint](#pretrained-models)
- **Extend Polygrad** · [Package integration](#package-integration) · [Custom kernels](#custom-kernels) · [C-authored graphs](#c-authored-graphs)
- **Look up a detail** · [API overview](#api-overview) · [Troubleshooting](#troubleshooting)

## Install

```bash
pip install polygrad
```

### Requirements

- Linux
- Python 3.9 or newer (installed wheels tested on CPython 3.9-3.13)
- NumPy
- Clang or GCC on `PATH` for CPU execution. Prefer Clang, which provides
  the `__fp16` support needed by generated float16 kernels.

### Wheels and source builds

CPython 3.9-3.13 on x86_64 Linux with glibc 2.27+ can install a prebuilt wheel.
Other Linux configurations build from source and require a C compiler and Python
development headers. You also need a compiler to run CPU kernels after
installing a wheel. To run without one, set `DEV=X86` on x86_64 or
`DEV=INTERP` on any supported machine.

Install this optional dependency to download Hugging Face checkpoints.
Local files work without it.

```bash
pip install huggingface_hub
```

For a source checkout, see [building from source](https://github.com/polygrad/polygrad#building-from-source).

## Quickstart: Tensors

Suppose each of three samples has four features. Each column of `b`
contains four weights for one possible class. The matrix product gives five
scores per sample. `softmax(-1)` converts the scores along the last axis
into probabilities.

```python
from polygrad import Tensor

a = Tensor.rand(3, 4)
b = Tensor.rand(4, 5)
c = (a @ b).softmax(-1)
probabilities = c.numpy()
print(probabilities)
print(probabilities.sum(axis=1))  # approximately [1. 1. 1.]
```

The random values vary. Look for an array of shape `(3, 5)` with each row
summing to one. The expression describes the calculation. Calling `numpy()`
runs any pending work and brings the result into NumPy.

### Differentiate a calculation

To train a model we need to know how a change in each input affects a
single number, the loss. Start with the sum of three squares.

```python
from polygrad import Tensor

x = Tensor([1.0, 2.0, 3.0])

loss = (x * x).sum()
loss.backward()

print(x.grad.numpy())  # [2. 4. 6.]
```

`backward()` computes the derivatives of the loss. The derivative of each
square is twice its input, which explains the three values in `x.grad`.

## Quickstart: Models

The five pairs below lie on the line `y = 3x + 2`. Start the slope `a` and
intercept `b` at zero and let the optimizer find them. A `Model` captures
the computation with names for the input, target and prediction. It can
then train, predict and save the result.

<!-- readme-test: fit-line -->
```python
from polygrad import Model, Tensor

class Linear:
    def __init__(self):
        self.a = Tensor([0.0])
        self.b = Tensor([0.0])
    def __call__(self, x):
        return {"prediction": self.a * x + self.b}

model = Model(
    Linear(), inputs={"x": Tensor.empty(5)}, targets={"y": Tensor.empty(5)},
    loss=lambda outputs, y: (outputs["prediction"] - y).square().mean(),
)
try:
    model.fit({"x": [-2, -1, 0, 1, 2], "y": [-4, -1, 2, 5, 8]},
              epochs=100, optimizer="sgd", lr=0.1)
    print(model.forward(x=[3., 4., 5., 6., 7.])["prediction"])
    model.save("linear.pgb", include_optimizer=False)
finally:
    model.dispose()
```

Expect about `[11, 14, 17, 20, 23]` for these five new inputs. The file
`linear.pgb` contains the computation and fitted parameters. The
[Models chapter](#models) uses it to inspect the weights and reload the model.

To check the same file in Node, install `polygrad` with npm and run this
in the directory containing `linear.pgb`. Node needs no Python class.

<!-- readme-test: load-line -->
```javascript
const { Model } = require('polygrad')
const model = Model.load('linear.pgb')
try {
  const { prediction } = model.forward({x: new Float32Array([3, 4, 5, 6, 7])})
  console.log(Array.from(prediction)) // approximately [11, 14, 17, 20, 23]
} finally {
  model.dispose()
}
```

## Working with tensors

A Tensor has a shape, a data type and a device. Operations build an
expression. Asking for a value triggers any pending computation.

### Creation

```python
from polygrad import Tensor

x = Tensor([1, 2, 3])
a = Tensor.zeros(2, 3)
b = Tensor.ones(2, 3)
c = Tensor.randn(2, 3)
d = Tensor.arange(0, 6).reshape(2, 3)
```

### Exchange data with NumPy

```python
import numpy as np
from polygrad import Tensor

arr = np.array([1, 2, 3, 4], dtype=np.float32)
x = Tensor(arr).reshape(2, 2)
print((x * 2 + 1).numpy())
```

The array has four values. Reshaping it into two rows gives
`[[1, 2], [3, 4]]`, so the result is `[[3, 5], [7, 9]]`. Use `realize()`
to compute a Tensor on its device without requesting a NumPy array.
A later `numpy()` can read those values without repeating the calculation.

### Math and indexing

<!-- readme-test: indexing -->
```python
from polygrad import Tensor

x = Tensor.arange(0, 12).reshape(3, 4)
y = x.permute(1, 0).reshape(2, 6)
z = y.relu().sum(axis=1)
picked = x.gather(1, Tensor([[0, 2], [1, 3], [0, 1]], dtype="int32"))
print(z.numpy())       # [27 39]
print(picked.numpy())  # [[0 2], [5 7], [8 9]]
```

`permute` exchanges the axes. `reshape` then groups the values into two
rows of six. In the last expression, each row of indices selects two
columns from the corresponding row of `x`.

`x.masked_select(mask)` returns values in row-major order. `x.nonzero()`
returns an int32 row of coordinates for each nonzero value. Both read the
output length back to the host. Pass `size=N` to avoid that read during JIT
capture. This truncates excess rows and pads short results with `fill_value`
(default zero).

### Update an input buffer

Use a fixed buffer when a compiled calculation reads a new batch each
time. This example fills it twice and prints `[2, 5, 8, 11]` followed
by `[6, 7, 8, 9]`.

```python
import numpy as np
from polygrad import Tensor

x = Tensor.empty((4,), dtype="float32")
x.copy_from(np.array([1, 2, 3, 4], dtype=np.float32))

y = (x * 3 - 1).realize()
print(y.numpy())

x.update_from(np.array([5, 6, 7, 8], dtype=np.float32))
print((x + 1).realize().numpy())
```

Both updates keep the same input buffer. In a [compiled loop](#reusing-input-buffers)
you can write the next batch into that buffer and run the same calculation again.

### Compile a tensor calculation

`export()` separates a pending calculation from its buffers and bound
scalars. Compile the function once. Use `run()` to write the result before
reading the output tensor.

```python
from polygrad import Tensor

x = Tensor([1., 2.]).realize()
y = x * 2
fn, externs = y.export()
linear = Tensor.compile(fn)
Tensor.run(linear, externs)
print(y.tolist())  # [2.0, 4.0]
```

A second export of the same function can supply a fresh tuple of bindings.
Keep the program and bindings in one Runtime and use these calls outside
JIT and Model capture. For a portable graph, use [Model export](https://github.com/polygrad/polygrad#export-products).

### Borrow a CPU allocation

`Tensor.from_blob` borrows aligned, writable, C-contiguous CPU storage.

```python
from polygrad import Tensor, dtypes
import numpy as np

array = np.arange(6, dtype=np.float32).reshape(2, 3)
view = Tensor.from_blob(array.ctypes.data, array.shape, dtype=dtypes.float32, device="CPU")
```

Match the dtype and shape to the allocation. Writes through either view are
visible to the other. The caller must keep the allocation alive through
the last use by views, lazy computations and JIT captures. Polygrad cannot
check the size or lifetime of an arbitrary address.

## Training

### One step toward the fitted line

The [model quickstart](#quickstart-models) used `fit`. Here is the first
calculation it asks the optimizer to improve. With both parameters at
zero the five predictions are zero. The squared errors are 16, 1, 4, 25
and 64. Their mean is 22.

<!-- readme-test: gradients -->
```python
from polygrad import Tensor

x = Tensor([-2., -1., 0., 1., 2.])
y = Tensor([-4., -1., 2., 5., 8.])
a, b = Tensor([0.]), Tensor([0.])
prediction = a * x + b
loss = (prediction - y).square().mean()
loss.backward()
print(loss.item(), a.grad.item(), b.grad.item())
```

The output is `22.0 -12.0 -4.0`. Both derivatives are negative. Increasing
either parameter a little lowers the loss here. Plain stochastic gradient
descent (SGD) subtracts each gradient times the learning rate. With a rate
of 0.1, the first update moves the slope to 1.2 and the intercept to 0.4.

When two weights start from the same calculation, register them before
building the loss. For example, after `a, b = base * .5, base * .5`, pass
both to an optimizer or call `is_param_()` on each. Then `(a + 3*b).sum()`
gives gradients 1 and 3. Once the loss uses a shared graph node, registering
the weights cannot separate those contributions. To tie weights, reuse the
same Tensor.

To differentiate through an in-place write, call
`backward()` before reading the written tensor or the loss. Reading first
can silently drop the dependency and produce a missing or zero gradient.
For example, after `b.assign(batch)`, a read can leave `batch.grad` unset
even when the weight gradients are correct. Use `b.assign(batch.detach())`
if the batch is data that needs no gradient.

Avoid calling `p.assign(p - lr * p.grad).realize()` in a loop over parameters.
Later gradients can read weights that the loop already changed. Use
`optimizer.step()` or realize all gradients together with
`Tensor.realize(*(p.grad for p in params))` before the first manual update.

If two gradients read each other's parameters, as in `(a * b).sum()`,
the optimizer can report a cycle in the assignment graph. After backward,
call `Tensor.realize(a.grad, b.grad)` before the first update attempt.
A rejected step cancels pending updates across the group. You can retry
after fixing a validation or scheduling error. If execution fails after
writes begin, restore parameters and optimizer state from a checkpoint.
Cancellation cannot undo writes already sent to a device.

For logging, save `saved = w.grad.numpy().copy()` before `optimizer.step()`.
Reading `w.grad` again after the step can recompute it using the updated
weights, even if you read it earlier. To keep the gradient on the device,
call `w.grad.realize()` before the step.

After backward, [choose when to read the loss](#when-to-read-the-loss).
A pending expression can see later parameter updates.
Use `x.clone().realize()` before modifying `x` to save a snapshot.

For binary classification, use `z.binary_crossentropy_logits(y)` when you have
logits. A sigmoid can round a prediction to exactly 0 or 1 and lose the
gradient for a confident mistake. If you already have probabilities,
`p.binary_crossentropy(y)` floors each log at −100. A correct endpoint
has zero loss and an impossible event costs 100 before reduction.
The probability derivative includes loss scaling and sums over broadcast
dimensions. If it overflows float16, this loss contributes zero at that
input. Float32 overflow saturates at the largest finite magnitude.
Explicit casts and sums across separate losses can still overflow.

### When to read the loss

For the **loss that produced the gradients**, call `backward()` first,
then realize the loss and the scheduled updates together. This lets the
scheduler reuse the forward calculation. Calling `opt.step()` as well
would apply a second update.

To **score the updated weights** in this two-layer example, call
`opt.step()` first. The hidden activation `h`, prediction `p` and loss
are still pending. Requesting all three together lets the scheduler
store both matrix products instead of repeating them inside the scalar
loss reduction.

```python
from polygrad import Context, Tensor
from polygrad.nn.optim import SGD

def example(score_after):
    a, b = Tensor([[1.0]]), Tensor([[1.0]])
    opt = SGD([a, b], lr=0.25)
    x, y = Tensor([[1.0]]), Tensor([[0.0]])
    opt.zero_grad()
    h = (x @ a).relu()
    p = h @ b
    loss = (p - y).square().mean()
    loss.backward()
    if score_after:
        opt.step()
        return loss.realize(h, p)
    return loss.realize(*opt.schedule_step())

with Context(TRAINING=1):
    assert example(False).item() == 1.0
    assert example(True).item() == 0.0625
```

Each call starts with fresh weights. A prediction realized before the
update keeps its old value. In that case run the forward pass again to
evaluate the updated model. For JIT, choose the logging mode before
capture.

### Write a training loop

With two input features, the prediction becomes `w1*x1 + w2*x2 + b`.
`Linear(2, 1)` creates the two weights and the bias. Each row of `x`
holds a pair of features, and the matching row of `y` holds one target.

The loop below shows the work that `fit` handles for you. Enable training
for the optimizer step and clear the gradients each time through the loop
because `backward()` adds to any gradients already stored.

<!-- readme-test: training-loop -->
```python
from polygrad import Context, Tensor
from polygrad.nn import Linear, get_parameters
from polygrad.nn.optim import SGD

Tensor.manual_seed(42)
model = Linear(2, 1)
opt = SGD(get_parameters(model), lr=0.01)
x = Tensor([[1.0, 2.0], [3.0, 4.0]])
y = Tensor([[5.0], [11.0]])

with Context(TRAINING=1):
    for step in range(100):
        opt.zero_grad()
        loss = (model(x) - y).square().mean()
        loss.backward()
        if step in (0, 99):
            print(loss.item())
        opt.step()
```

Compare the two losses. The second should be smaller. With only two
observations and three parameters, several combinations of weights and
bias can fit the data, so a low loss doesn't identify a unique solution.

`Context` restores the previous mode on exit, including when a step raises
an exception. To inspect the mode, use `from polygrad import TRAINING`
and read `TRAINING.value`. For code shared with Tinygrad, import the same
flag from `polygrad.helpers` or `tinygrad.helpers`.

### Layers and optimizers

```python
from polygrad.nn import Linear, LayerNorm, RMSNorm, Embedding
from polygrad.nn import get_parameters
from polygrad.nn.optim import SGD, Adam, AdamW, RMSprop
```

Layers include `Linear`, `LayerNorm`, `LayerNorm2d`, `RMSNorm`, `Embedding`,
`Dropout`, `GroupNorm`, `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d`,
`InstanceNorm`, `LSTMCell` and `BatchNorm`.

The optimizers are `SGD`, `Adam`, `AdamW`, `LARS`, `LAMB`, `Muon` and
`RMSprop`. Each provides `step()` and `zero_grad()`. Import them through
`polygrad.optim`, `polygrad.nn.optim` or the corresponding runtime namespace.

Standalone `RMSprop` implements the uncentered update with zero
square averages and epsilon outside the square root. Options are `lr`, `alpha`,
`eps`, `momentum` and coupled `weight_decay`. State uses at least float32.

For `SGD`, `Adam`, `AdamW`, `LARS` and `LAMB`, `fused=True` concatenates the
parameters and gradients for one update, then applies each slice back to
its parameter. Each moment uses one flat buffer. LARS and LAMB compute a
single trust ratio across parameters, which changes training. The default
keeps separate updates. For JIT steps without Tensor arguments, use
`runtime.jit` when state belongs to an isolated runtime.

`optimizer.dispose()` releases owned state and rejects later steps. It preserves
parameters, their gradients, nonparameter buffers and supplied learning-rate
Tensors. Replacing `optimizer.lr` does not transfer ownership to the optimizer.
`OptimizerGroup.dispose()` closes every contained optimizer and is safe to repeat.

## Models

A training loop gives you control over each update. A Model is useful
when you want to call the same computation by name, save its state, or
run it in another language. The following example reads `linear.pgb`
from the [quickstart](#quickstart-models).

<!-- readme-test: weights -->
```python
from polygrad import Model

model = Model.load("linear.pgb")
try:
    print(model.read_buffer("a"), model.read_buffer("b"))
    print(model.forward(x=[3., 4., 5., 6., 7.])["prediction"])
finally:
    model.dispose()
```

The parameters should be close to 3 and 2. Compare the predictions with
the ones you printed before saving.

### Capture and input rules

| In the line example | Role | When it changes |
| --- | --- | --- |
| `x` | Named input | Supply five float32 values on each call |
| `y` | Training target | Supply it during fitting |
| `a` and `b` | Model parameters | The optimizer updates them |
| `prediction` | Named output | Read it from the dictionary returned by `forward` |

`Tensor.empty(5)` declares a fixed input length. If you send three
float32 values, the error says `input 'x' has 12 bytes, expected 20`.
Each value occupies four bytes. Supply five values for this model or
declare a variable dimension when building a new one.

Capture copies parameters and auxiliary state. If you kept the original
`Linear` instance from the quickstart, its `a` and `b` would still be zero after training.
Names that refer to the same storage share a copy within the Model.
You can dispose the original tensors after capture.

By default, the Model finds parameters in the object's named Tensor
attributes. If you pass a function that closes over Tensors, list them
explicitly in `params`. Use `model.summary()` to inspect the resulting
signature without running the Model or reading its weights.

#### When does my Python code run?

With a `loss`, the constructor calls your function twice to record evaluation
and training on the same state. Subsequent `forward` and `fit` calls run the
recorded operations. Without a loss, the constructor records only the current
`TRAINING` mode. Changing that setting later leaves the recorded graph intact.

Set the seed before construction. The Model keeps its own random state
and BatchNorm updates. During capture, training mode changes only on the
calling thread. Even if capture fails, Polygrad restores the original
Tensor expressions and training mode.

Keep file writes and other Python side effects outside the function.
They can happen twice and Polygrad cannot undo them. Capture rejects
assignments to parameters or inputs and reads that would trigger side effects.

#### When should two parameters share a value?

Reuse one Tensor for tied parameters. For independent parameters, two
identical lazy constants such as `a = Tensor(2.0)` and `r = Tensor(2.0)` can
merge into a single graph node. If capture reports `ambiguous state occurrence`,
give one of them separate storage with `Tensor(np.array(2.0, dtype=np.float32))`.
Calling `.realize()` on the scalar constant alone won't separate them.

### Vary the number of inputs

The saved line expects five values. To use the same formula with shorter
or longer batches, build a new Model with a variable input length. Here
`bind(5)` supplies a size for construction and the bounds allow one to
eight values at execution.

<!-- readme-test: vary-batch -->
```python
from polygrad import Model, Tensor, Variable

n = Variable("batch", 1, 8).bind(5)
model = Model(lambda x: {"prediction": 3 * x + 2}, inputs={"x": Tensor.empty(n)})
try:
    print(model.forward(x=[3., 4., 5.])["prediction"])  # [11. 14. 17.]
finally:
    model.dispose()
```

Polygrad can infer one variable axis from a flat array. For several variable
axes, pass a shaped array. In `[N, N]` the two dimensions must match, while
`[N, M]` lets each vary independently. NumPy arrays with multiple dimensions
must match the declared shape even when the element count matches.

Saving the Model preserves the bounds. Polygrad reserves space for the
maximum size and keeps state shapes fixed. Each Tensor result keeps its
original values and shape, even after another call or Model disposal,
as long as its runtime is alive.

### Minibatches

`model.fit(data, epochs=2, batch_size=32)` takes 32 rows at a time in input
order, makes two passes over the data and returns one loss per step.
Every input and target must allow a leading dimension of 32. Omit
`batch_size` to use the whole dataset for each step.

For example, 70 samples give two batches of 32 with six rows left over.

| Option | What happens to the six rows |
| --- | --- |
| Default | `fit` rejects the dataset before training starts. |
| `remainder="drop"` | Each epoch stops after 64 samples. |
| `remainder="keep"` | Each epoch includes a third step with six samples. Every input and target must allow that size. |

Polygrad never pads or shuffles batches automatically. You can mix host
arrays and Tensors in a dataset. Tensor batches are sliced on the device.

### Saving and loading

`model.save()` returns the bundle as bytes. Pass a path to write those
bytes to a file as well. Load either form with `Model.load(bytes_or_path)`
or choose a runtime with `Model.load(bytes_or_path, runtime=rt)`.

Each load creates an independent copy of the state, including auxiliary
buffers and random state. Weights tied within one Model stay tied.
Disposing a Model leaves its runtime available for other work.

#### Continue training after loading

The bundle saves optimizer buffers by default. To use them again, configure
the same optimizer after loading. Calling `fit` without configuring one
first raises `no optimizer configured`. If you used
[parameter groups](#learning-rates-and-parameter-groups), restore those too.

The quickstart used `include_optimizer=False`. It kept the training
computation and fitted weights, so you can start a fresh optimizer.
Try moving all five targets up by one and taking a single SGD step.

<!-- readme-test: resume-line -->
```python
from polygrad import Model

model = Model.load("linear.pgb")
try:
    data = {"x": [-2, -1, 0, 1, 2], "y": [-3, 0, 3, 6, 9]}
    model.fit(data, epochs=1, optimizer="sgd", lr=0.1)
    print(model.read_buffer("a"), model.read_buffer("b"))
finally:
    model.dispose()
```

The slope stays near 3 because the inputs sum to zero. The gradient
for the intercept is about −2, so the step increases it from 2 to 2.2.
The saved file still contains the original line.

#### Replace weights

`model.import_weights(data)` requires every persistent parameter, auxiliary buffer
and existing optimizer buffer selected by the default export, with matching
names, shapes and dtypes. Transient state is excluded. Errors name
the missing or mismatched tensor before any writes. Use `write_buffer`
for partial updates.

Newer releases read older portable bundles. A newer writer may use features
that require an updated reader. See [versioning](https://github.com/polygrad/polygrad#versioning)
and [export formats](https://github.com/polygrad/polygrad#export-products).

### Application metadata

Use `model.set_metadata('owner', value)` to store a copy of a JSON value
and `model.get_metadata('owner')` to read it back. Pass `None` to remove
the key. Model bundles include metadata, while raw graph exports omit it.
Editing metadata leaves the execution cache intact.

- Use a nonempty key. Polygrad reserves `transformer`, `polygrad` and
  keys starting with `polygrad.`.
- Keys and values containing NUL characters raise an error.
- Finite binary64 numbers round-trip exactly. Store larger integer IDs
  as strings if converting them to `float` would lose precision.

### Learning rates and parameter groups

After configuring an optimizer, `model.set_learning_rate(lr)` changes its rate
without rebuilding the training graph or resetting moments.

To set separate rates and weight decay, call
`model.set_optimizer_groups([{'params': ['weight'], 'lr': 0.001, 'weight_decay': 0.01}, {'params': ['bias'], 'lr': 0.01}])`
after `set_optimizer` and before the first training step. Cover every
parameter once. List one name for tied parameters. Omitted rates inherit
the optimizer's defaults.

Call `set_optimizer_groups` again to change rates or regroup parameters
while keeping their moments. This replaces `set_learning_rate` for grouped
training. Reapply the optimizer and groups before resuming a grouped
checkpoint. The saved moments and random state carry over.

### Compose models

Call `child.forward(x=x)` with Tensor inputs while capturing the parent
to include a child Model. Import the child first on the same runtime and
device. Repeated calls in one capture share a snapshot of its weights.
Slicing and sampling stay in the combined graph.

The parent owns a copy of the weights. Updating or disposing the child
leaves the parent unchanged. Both copies occupy memory until you dispose
the child.

For a prediction-only export, return only the prediction from the parent
callable, for example `return child.forward(x=x)['serve']`. Returning both
`fit` and `serve` keeps state for both even if the only entrypoint exposes
just `serve`. The checkpoint also keeps explicitly named parent state and
state used by the loss or updates.

**Review existing exports before sharing them.** In versions 0.7.2, 0.8.0
and 0.8.1, a parent could also save unused child state, including training
observations. Inspect `model.bindings()` and check each `__model.*` buffer
locally with `model.read_buffer(name)`. If you find unexpected data,
rebuild the parent from its original callable with 0.8.2 or later and verify the
new bundle. Resaving the old bundle preserves its named state.

Use static shapes or bounded inputs with matching bounds and shared
dimension identities. Named state has fixed shapes. Pass state explicitly
as inputs and outputs. Child graphs with internal writes, integer
controls or input checks cannot be embedded.

### Stateful calls and controls

An inference step can take a named integer control, such as the current
iteration, alongside its Tensor inputs. Declare each control as a `Variable`
in the Model's `controls` mapping and supply its value when you call the step.

- An entrypoint inherits the shared controls unless you give it its own
  mapping. Use `controls={}` to inherit none.
- Each entrypoint must use every control it declares or inherits in its graph.
- Pass training data as Tensor inputs. Model construction rejects an
  entrypoint that combines controls with a loss.

For a `step` that updates state without Tensor inputs, use
`model.call('step', {}, controls={'iteration': i}, readback=False)`.
The call returns `{}` so the loop can advance without copying outputs back
on every iteration. Use `model.read_buffer(name)` when you need a snapshot.
See the [Graph schema](https://github.com/polygrad/polygrad#connect-nodes-and-state)
for declaring fixed-shape state and writes in `models.Graph`.

More [Python examples](https://github.com/polygrad/polygrad/tree/main/py/examples) cover training and deployment.

## Devices and runtimes

A device selects where the calculation runs. A runtime owns the tensors,
models and caches used by a program. All examples above use the default
runtime.

```python
from polygrad import Device, Tensor

device = "cuda" if Device.cuda_available() else "cpu"
x = Tensor.rand(4, device=device)
y = x * 2

print(y.numpy())
```

Device selection uses an explicit `device=`, then `POLY_DEV`, then `DEV`.
Names are case-insensitive. Available native backends include CPU, CUDA, X86
and INTERP. Unsupported device ordinals and multi-device targets are rejected.

```bash
DEV=CPU python app.py
POLY_DUMP_KERNELS=1 python app.py
BEAM=4 python app.py
```

For CUDA, use **NVRTC 12.8 or newer**. Versions 12.0, 12.2 and 12.5 can
produce incorrect results when comparing a sum near the signed int32 or
int64 limits. Versions 12.6 and 12.7 are untested.

To check the loaded compiler version and path, set `POLY_DEBUG=1` before
starting Python and look at the CUDA startup messages. To select a different
version, put the directory containing NVRTC and its matching `libnvrtc-builtins`
first in `LD_LIBRARY_PATH` before restarting Python. `CUDA_PATH` selects headers only.

### Isolate a program

```python
import polygrad

rt = polygrad.create(device="cpu")
try:
    layer = rt.nn.Linear(2, 1)
    x = rt.Tensor([[1.0, 2.0]])
    print(layer(x).numpy())
finally:
    rt.dispose()
```

Use explicit runtimes for isolation, device-specific package wiring, or tests
that need independent compiler caches.

For an experimental partitioning policy, use
`polygrad.create(device="cpu", partition="cost")`. The default is
`"base"` unless `POLY_PARTITION` selects another policy. The runtime keeps
this setting. Choose loop optimization separately with
`polygrad.Context(POLY_TUNE="static")` for prediction without search,
`POLY_TUNE="heuristic"` for the default, or an integer budget from 1 to 8
for timed alternatives. Set `CC=clang` for static CPU predictions.
Positive `BEAM` takes precedence. Tuning is shared across native runtimes.
Enter the scope before compilation and coordinate overlapping scopes.
Changing reduction order can change rounding. See
[compiler tuning](https://github.com/polygrad/polygrad#compiler-tuning).

Use `rt.nn` for layers, optimizers and state loaders, `rt.models` for C-backed
model types, and `rt.Model` for capture/import on that runtime. For example,
`rt.Model.load("model.pgb")` is equivalent to
`polygrad.Model.load("model.pgb", runtime=rt)`.
Create tensors and layers on the same runtime, even when two runtimes use
the same device. Package-level constructors use the default runtime.

`model.place('CPU:1')` and `set_device_map(...)` accept the same exact native
CPU identities. Unsupported accelerator ordinals reject without changing the Model.

### Threads

Use one runtime per thread or serialize all access, including cleanup.
Native calls release the GIL. Overlapping changes to the same runtime
can crash the process. The default runtime is shared across threads.

For parallel work, create each runtime inside its thread. Construct
objects through `rt.Tensor` and `rt.Model`, then dispose them in that
thread. Coordinate any changes to global settings. Separate runtimes
can run concurrently on CPU, INTERP, X86 and CUDA.

Call `collect()` and `dispose()` only when the runtime is idle.

### Runtime inspection

```python
import polygrad

print(polygrad.stats())
print(polygrad.can_run("add", shape=[1024]))
```

`polygrad.can_run(op, dtype="float32", shape=..., shapes=..., device="auto")`
checks backend support. For some combinations of operations and shapes,
it raises an exception if it cannot determine support in advance.

### Compiler settings

`create(device='cpu', kernels=True)` and the equivalent `Runtime`
option enable CPU kernels for supported
operations. Set `kernels=False` or `POLY_KERNELS=0` to disable selection.
See the [runtime settings](https://github.com/polygrad/polygrad#settings)
for selection rules and rounding differences.

Compiler settings use the process environment, shared by native runtimes.
Set them before running the program, for example
`REDUCEOP_SPLIT_THRESHOLD=1024 python train.py`. Lowering the threshold
from its default of `32768` can shorten accumulation chains by adding
kernels. Check the resulting accuracy on your data.
Integer settings read by the shared C environment helper diagnose malformed or
out-of-range values and use their defaults. They do not raise Python exceptions.

## JIT and compile

A loop that keeps the same operations and input shapes can reuse the
work of scheduling those operations. `@jit` runs the first call normally,
records the work during the second call and replays it on later calls.

<!-- readme-test: replay -->
```python
from polygrad import Tensor, jit

@jit
def step(x):
    return (x + 1).realize()
print(step(Tensor([1, 2, 3])).numpy())  # [2 3 4]
second = step(Tensor([4, 5, 6]))
saved = second.numpy().copy()
third = step(Tensor([7, 8, 9]))
print(saved, third.numpy())             # [5 6 7] [8 9 10]
print(second is third)                 # True
```

Replay rejects a change in training mode or scalar arguments before
running captured writes. Use separate JIT functions for training and
evaluation. Pass values that change between calls as Tensor inputs.

State updates such as BatchNorm statistics run on each call even when
the function returns only the loss. When a step clears a weight
gradient before reading it, replay publishes the final gradient, including
any clipping. Separate JIT functions can train the same weights this way.

A reset at the start of a step discards pending gradients from earlier
calls. With `zero_grad()` at the end, a `backward()` between calls
contributes to the next update. Replay accumulates into the current
gradient buffer. A different slice or transpose can require a temporary
copy. A direct read of a missing gradient still fails.

If a JIT function calls `backward()` without reading any resulting gradients,
it accumulates them all. Reading a result, including through an optimizer,
selects the gradients the function needs. It skips unread gradients unless
you supplied them before capture. A previous `backward()` or membership in
another optimizer does not request a gradient.

To use `x.grad` outside the step, read or return it inside the step, or
supply an initial gradient before warmup. Realize it **before** the update
if you need the derivative at the old weights. Reading a gradient with
a skipped contribution raises an error, including when a second optimizer
reads it. Set `x.grad = None` to start a new accumulation. Use `reset()`
to recapture a step that needs different gradients.

`Tensor.replace` and `load_state_dict` invalidate captures that use the
replaced storage. If the previous weight is still a lazy expression,
the runtime resets all its captures because the compiler can fuse
the weight into a kernel. Assigning a new object to `model.weight`
bypasses this check. Reset the JIT after such a change or pass the
weight as an explicit input.

Replay writes into the Tensor returned by capture. Keep it alive while
using the function. To keep a history, copy the values before the next
call as shown above. A Python variable holding the Tensor still refers to
the same output on the third call. If the function returns an input Tensor
directly, replay returns the current argument. A returned view of an input
refers to the current input's storage. If an extension returns a separate
retained handle to an input, each replay gives the caller its own handle.
Disposing that result leaves the input and earlier handles usable.
Tensor arguments inside lists,
tuples, dictionaries and dataclasses are bound by path. Keep the structure
stable across replays. Use `Context(JIT=0)` to run the original function
without advancing capture or replay.

When a gradient needs the old contents of a realized tensor, build the
gradient before realizing the write. Eager differentiation saves those
contents. JIT and Model capture reject gradients that require this copy.
Use an out-of-place expression in the captured function.

Use `compile(...)` when you have sample inputs and want to finish warmup
and capture before the first request. The sample values below are
`[1, 2, 3]`. Calling `run` with `[7, 8, 9]` gives `[8, 9, 10]`.

```python
from polygrad import Tensor, compile

def step(x):
    return (x + 1).realize()

compiled = compile(step, [Tensor([1, 2, 3]).realize()])
out = compiled.run([Tensor([7, 8, 9]).realize()])

print(out.numpy())
print(compiled.stats())
compiled.dispose()
```

### Capture rules

Keep host reads outside the captured function. Reading a scalar during
capture would freeze its value into every replay. The callback cannot
read Tensor data from any runtime. A different thread can use its own
runtime during capture.

`jit`, `TinyJit` and `compile` infer the runtime from the Tensor arguments.
With no Tensor arguments, they use the default runtime. If a function
updates parameters on a runtime you created, bind it with `rt.jit` or
`rt.compile`. All inputs and outputs must belong to that runtime.

For example, `rt.compile(update, [])` captures a function that works on
parameters it already holds. If `update` returns `None`, realize its writes
inside the function so capture records the work.

#### Check what ran

`polygrad.stats()` exposes shared C runtime counters. The tinygrad-compatible
top-level `GlobalCounters` provides `global_ops`, `global_mem`, `time_sum_s`,
`kernel_count`, `mem_used`, `mem_used_per_device`, and `reset()`. Reset keeps
live allocation bytes. `Jit.stats()` and `CompiledCallable.stats()` expose
capture and replay counts. To experiment with `BEAM` and `NOOPT`, see the
[compiler settings](https://github.com/polygrad/polygrad#compiler-tuning).

### Reusing input buffers

The first call sums the squares of 1, 2 and 3 to get 14. After `copy_from`
writes three new values into the same buffer, the next call computes
`16 + 25 + 36 = 77`.

<!-- readme-test: reuse-buffer -->
```python
import numpy as np
from polygrad import Tensor, compile

x = Tensor(np.array([1, 2, 3], dtype=np.float32)).realize()
f = compile(lambda x: x.square().sum().realize(), [x])

print(f.run([x]).item())
x.copy_from(np.array([4, 5, 6], dtype=np.float32))
print(f.run([x]).item())
f.dispose()
```

### Inspect the computation

To see how a Tensor was built, inspect `tensor.uop` before running the
calculation. This is the last operation in the graph for the chosen
device. Each operation, or UOp, refers to its inputs through `src`.

<!-- readme-test: inspect-graph -->
```python
from polygrad import Tensor

x = Tensor([1., 2., 3.])
y = x * 2 + 1
print(" ".join(node.op.name for node in y.uop.toposort()))
```

Look for `MUL` before `ADD`. The traversal visits each input before the
operation that uses it. You may also see operations that allocate or copy
data. The compiler can combine several operations into one kernel.

Inspect `shape`, `dtype`, `op`, `arg` and `key` on individual nodes.
`replace(src=...)`, `substitute({old: new})` and `simplify()` return
immutable graphs. Use nodes from the same runtime. Polygrad exposes a
subset of tinygrad's low-level API, excluding opaque compiler metadata
and custom rewrite matchers.

## Linear algebra

### Fit the same line by least squares

Each row below holds `[x, 1]`. Multiplying it by the slope and intercept
gives `a*x + b`. For a linear fit, `lstsq` solves for both coefficients
directly.

<!-- readme-test: least-squares -->
```python
from polygrad import Tensor

A = Tensor([[-2., 1.], [-1., 1.], [0., 1.], [1., 1.], [2., 1.]])
y = Tensor([-4., -1., 2., 5., 8.])
coefficients = A.lstsq(y)
print(coefficients.numpy())
print((A @ coefficients).numpy())
```

The coefficients are approximately `[3, 2]`. Multiplying back recovers
the five targets. Change the middle target from 2 to 3 and try again.
The slope stays at 3 and the intercept moves to 2.2. The line can no
longer pass through all five points, so the solver minimizes the sum of
squared errors.

### Solve a square system

For a nonsingular square matrix, `solve` finds the vector `x` satisfying
`A @ x = b`.

```python
import polygrad as pg

A = pg.Tensor([[4.0, 2.0], [2.0, 5.0]])
b = pg.Tensor([1.0, 3.0])
x = pg.linalg.solve(A, b)

print(x.numpy())
```

The answer is `[-0.0625, 0.625]`. Multiplying by `A` gives `[1, 3]`.

Every function in `pg.linalg` calls the corresponding Tensor method.
For example, `pg.linalg.svd(A)` and `A.svd()` both return `u, s, vh`.
`rt.linalg` checks that the inputs belong to that runtime. Polygrad
implements these operations with Tensor expressions. Use small fixed
matrices for decompositions. No LAPACK installation is required.

| Function | Behavior |
| --- | --- |
| `svdvals(A)`, `eigvalsh(A, UPLO='L')` | Descending singular values or ascending symmetric eigenvalues |
| `lu(A)` | Partial pivoting with `A = P @ L @ U`. For an m by n matrix, L has min(m,n) columns and U has min(m,n) rows |
| `det(A)`, `slogdet(A)` | Determinant or a pair containing its sign and log absolute value. A zero pivot gives `(0, -inf)` |
| `solve(A, b)`, `inv(A)` | Solve a nonsingular system or compute its inverse. Singular systems can produce nonfinite results |
| `norm(A)`, `vector_norm(A, ord=2, dim=None, keepdim=False)` | Flattened Euclidean norm by default. Use `vector_norm` for a p-norm over any selected axes |
| `matrix_norm(A, ord='fro', dim=(-2, -1), keepdim=False)` | Frobenius, nuclear (`'nuc'`), ±1, ±2 or ±infinity norm |
| `cond(A, p=None)` | Ratio of extreme singular values for order 2, its reciprocal for −2. Other matrix orders require square inputs |

### Rank, conditioning and cutoffs

If all five inputs in the line example were identical, many combinations
of slope and intercept would give the same predictions. The columns of
`A` would be dependent and its rank would fall from two to one.

`pg.linalg.matrix_rank(A, atol=None, rtol=None, hermitian=False)` counts
singular values strictly above `max(atol, rtol * largest)`. Set
`hermitian=True` to use absolute eigenvalues of a symmetric matrix's
lower triangle. By default `atol=0` and `rtol=max(m,n) * eps` in the
working precision. A positive `atol` changes the default `rtol` to zero.
The result has dtype int64. For gradients through LU keep the pivot choices locally constant.

`x.pinv()` computes the Moore–Penrose inverse of each matrix. For a
minimum-norm least-squares solution, `x.lstsq(b)` applies the same
one-sided Jacobi factors directly. Both support tall, square and wide
inputs. The optional relative cutoff in `x.pinv(rcond=1e-4)` and
`x.lstsq(b, rcond=1e-4)` must be finite and nonnegative. The solver drops
singular values at or below this fraction of the largest. The default
is `1e-5` for float32 and `1e-12` for float64.

For consistent rank diagnostics use `x.matrix_rank(rtol=t, atol=0)`
and pass the same relative cutoff to both solvers. Their defaults differ.

Avoid rank changes when differentiating. Only the first derivative of the
retained subspace has been checked for these two methods.

### QR and triangular systems

Use `q, r = x.qr()` for both factors or `r = x.qr(mode='r')` for R alone.

For matrices with large or tiny entries, `q, r = x.qr('reduced', stable=True)`
scales each column before computing QR and restores its scale in R. This
option also works with `'complete'` and `'r'`. Working precision is at
least float32. Floating outputs retain the input dtype. For subnormal
float16 values use float32 inputs on INTERP, which flushes emulated
float16 subnormals to zero. The default `stable=False` keeps the
unscaled Tinygrad graph.

`tensor.qr(mode='r')` also accepts bounded row counts when every allowed row
count is at least the fixed column count. It returns a fixed square R. Leading
batch dimensions must be fixed. Dynamic Q and variable columns are unsupported.

Triangular solves support symbolic batch sizes and right-hand-side column
counts. The triangular matrix order must remain static.

### Singular values and eigenvectors

`u, s, vh = x.svd(full_matrices=False)` returns reduced factors. The last
two axes are matrix dimensions, and `(u * s.unsqueeze(-2)) @ vh` reconstructs
each input. The default `x.svd()` returns full bases. Use small fixed shapes.
Eager execution and Models reuse compiled Householder and Jacobi steps,
with a separate call for each iteration.

Use distinct, well-separated singular values when differentiating individual
singular vectors. At a repeated positive singular value the vectors can
rotate together. The polar factor `u @ vh` of a nonsingular matrix
still has a unique first derivative. Use `svdvals` when you only need
singular values to skip basis completion and its gradient calculations.

`x.newton_schulz(steps=5, params=(2, -1.5, 0.5))` divides each matrix by
its Frobenius norm plus `eps` (default `1e-7`) and applies an odd polynomial
five times. Coefficients are ordered by increasing odd degree.

`w, v = x.eigh()` returns ascending eigenvalues and eigenvector
columns of a real symmetric matrix or batch with fixed shapes. The lower
triangle is used by default. Choose `x.eigh('U')` for the upper triangle.
The unused triangle has zero gradient. Eigenvectors can flip sign and
their gradients require distinct, well-separated eigenvalues. These
operations compute in float64 for float64 inputs and float32 otherwise.

## Models for specific tasks

| Task | Start with |
| --- | --- |
| Train on rows of numerical features | [MLP, NAM and TabM](#tabular-models) |
| Use a network exported by another tool | [ONNX import](#onnx-import) |
| Read configuration and weights | [Hugging Face checkpoints](#hugging-face-checkpoints) |
| Turn audio into tokens | [Whisper](#whisper-speech-recognition) |
| Process text or an image prompt | [Qwen3.5 text](#qwen35-text) or [image inputs](#qwen35-image-inputs) |
| Generate tokens with a cache | [Qwen3](#qwen3-and-gguf-weights) or [Llama](#llama-and-cached-generation) |
| Extract features | [Vision models](#vision-models) or [EmbeddingGemma 2](#embeddinggemma-2) |

### Tabular models

For rows of numerical features, `models.MLP`, `models.NAM` and `models.TabM`
use `batch_size` as an upper bound. A model built for 32 rows can also
process the six rows left over in the [minibatch example](#minibatches).

#### Inspect a TabM prediction

TabM trains several predictors, called members, on the same inputs.
For regression it returns their mean. To see the averaging directly,
set one member to predict `x` and the other to predict `3*x`.

<!-- readme-test: tabm -->
```python
import numpy as np
from polygrad import models

model = models.TabM({"layers": [1, 1], "n_ensemble": 2, "batch_size": 32, "loss": "mse"})
try:
    model.write_buffer("output.weight", np.array([1., 3.], dtype=np.float32))
    model.write_buffer("output.bias", np.zeros(2, dtype=np.float32))
    x = np.array([[1.], [2.]], dtype=np.float32)
    print(model.call("members", x=x)["members"])
    print(model.forward(x=x)["output"])
finally:
    model.dispose()
```

The members predict 1 and 3 for the first row, then 2 and 6 for the
second. The raw array has shape `[batch, members, outputs]`. Averaging
across members gives `[[2.], [4.]]`.

For `loss='cross_entropy'`, supply one-hot rows or class probabilities.
Convert integer class IDs before training. TabM averages the members'
probabilities and returns their logarithms in `output`. Apply softmax to
recover the probabilities.

#### Configure TabM

`dropout` defaults to zero and applies only during training. Each batch
advances the seeded random state, which the Model saves in its bundle.
For numerical embeddings, keep `layers[0]` equal to the raw feature
count and choose a `num_embeddings` configuration.

| Configuration | How it transforms a feature |
| --- | --- |
| `{'type': 'linear_relu', 'd_embedding': 16}` | Learn 16 linear projections and apply ReLU. |
| `{'type': 'piecewise_linear', 'd_embedding': 16, 'bins': edges}` | Add a learned projection of the bin encoding to a linear term (version B). Set `activation=True` to apply ReLU to the bin term before addition. The default is `False`. |

Encode categorical features separately. For piecewise embeddings, fit
strictly increasing bin edges for each numerical feature on the training data.

#### Predict quantiles

For quantile regression, set `loss='pinball'`, `quantiles=[0.1, 0.5, 0.9]`
and three output units (`layers[-1]`, or NAM's `n_outputs`). Targets have shape
`[batch, 1]`. Levels must be strictly increasing and between zero and one.
The loss averages samples, levels and (for TabM) members. It does not constrain
quantile crossing or perform calibration.

### ONNX import

`Model.from_onnx(path_or_bytes, dimensions={'batch': 2})` imports a supported
ONNX graph as an ordinary inference Model. Omit `dimensions` for fixed shapes.
Use `model.call('forward', inputs)` with the graph's input names. Outputs retain
their ONNX names. The imported Model supports placement and bundle save/load.

For external weights, pass `external_data={'weights.bin': weight_bytes}`.
The loader looks up each location by its exact key in that mapping. Initializers are
copied into frozen state. This import does not create a training objective or
Transformer generation methods. Unsupported operators and shapes raise an
import error. See [ONNX import](https://github.com/polygrad/polygrad#onnx-import).
Constant-terminated loops with fixed-shape carried values are unrolled during
import. Runtime-dependent loops and scan outputs are rejected.

### Pretrained models

For a first generation test, install `huggingface_hub` and run the
example below. It downloads a tiny GPT-2 checkpoint with random weights.
Look for two new token IDs. The generated text has no useful meaning.

<!-- readme-test: network -->
```python
from polygrad.hf import download_hf, load_hf, generate
import numpy as np

model_path = download_hf("hf-internal-testing/tiny-random-gpt2")
model = load_hf(model_path, max_batch=1, max_seq_len=16)
try:
    tokens = np.array([[1, 2, 3, 4]], dtype=np.int32)
    result = generate(model, tokens, max_new_tokens=2, temperature=1.0, top_k=10)
    print(result)
finally:
    model.dispose()
```

Local safetensors imports read and upload one tensor at a time. For other
seekable binary sources, use `polygrad.hf.load_hf_sources(config_json, sources,
max_seq_len=16)`. Sources remain caller-owned and must not change during import.
Staging is bounded by the largest tensor, with additional conversion or
tied-weight scratch. PyTorch ZIP imports still read whole files.

`load_hf` uses the same checkpoint importer as `Model.from_hf`, including the
vision and embedding models below, with F32/F16/BF16 safetensors or supported
PyTorch ZIP state dictionaries.
The `generate` helper above expects GPT-2 input/output names.
For Llama generation, use the [cached decoder](#llama-and-cached-generation). Qwen loading uses the shared C/GGUF path.

### Tokenization

`Tokenizer.from_gguf(bytes)` and `Tokenizer.from_json(bytes_or_text)` use the
shared C tokenizer. Instances expose `encode(text)`, `decode(ids)`, `vocab_size`,
`bos_id`, `eos_id`, and `free()`, and support `with` for cleanup. They own their
vocabulary independently of Tensor runtimes. `runtime.Tokenizer` is the same
class.

The JSON loader accepts byte-level BPE and raises `ValueError` for unsupported
pipelines. With `strict=False` the tokenizer can skip NFC
normalization and issue a `PolygradWarning`. The warning derives from
`UserWarning`. Both errors and warnings carry `code` and a `diagnostic`
dictionary even with debugging disabled. If a warning filter turns this
warning into an exception, Polygrad frees the tokenizer before returning.
Use a Hugging Face tokenizer for other pipelines.

### Hugging Face checkpoints

Local loading selects `model.safetensors`, then `pytorch_model.bin`. Each
format's single file takes precedence over its `.index.json`. Other filenames
are not collected automatically. Missing shards and malformed files raise errors. A broken
safetensors checkpoint is never silently replaced with `.bin`. Pass
`revision="<commit>"` to `download_hf` for a pinned download. Only one weight
format is downloaded, without downloading unrelated precision variants.

`polygrad.hf.plan_hf(filenames, index=None)` exposes the same C selection used
by JavaScript and returns `format`, `index` and sorted unique `files`. If it
selects an index with no files yet, read the index and call again with its JSON.
Planning does not validate weight contents. For arbitrary `.pt` filenames, pass the file contents
through `Model.from_hf(config_json=..., weight_bytes_list=[...])`.

The C reader accepts uncompressed ZIP/ZIP64 archives containing a flat mapping
of names to ordinary tensors (pickle protocols 2-5). It never executes Python
code. Supported storage types are float32/16, bfloat16, float64, signed integers
8/16/32/64, uint8 and bool. Individual model builders may accept fewer types.
Storage offsets and nonnegative strides are checked. Non-contiguous views are
packed. Shared checkpoint storage does not impose shared trainable Model state.

Pickled model objects, custom classes, nested training checkpoints, compressed
ZIP entries and pre-ZIP serialization are rejected. Limits include eight tensor
axes, 100,000 ZIP entries/tensors, a 64 MiB pickle index, a 64 MiB parser metadata
budget and 256 MiB of packed-view data per archive. Referenced entries must have
valid ZIP checksums. Downloads and tokenization remain outside the C loader.

`models.GPT2(config)` and `models.Llama(config)` build topology without pretrained
weights. They reject execution and saving until every required parameter has been
written. Use a checkpoint loader for a ready-to-run model. Explicit zero weights
are valid. Pass the declared input dtype. A mismatch raises an error.

`models.list()` (also `rt.models.list()`) reports construction and checkpoint
capabilities. See [supported models](https://github.com/polygrad/polygrad#supported-models).
Calling `models.Qwen3(...)` reports that it is import-only and points to
`Model.from_gguf(...)`. It does not construct an uninitialized model.

For C-built model types and JSON-based `models.Sequential` / `models.Graph`, see
[shared JSON reference](https://github.com/polygrad/polygrad#configuration-driven-models).
These return the same Model type and use the same training and export APIs.
Sequential/Graph configurations support typed inputs, one bounded leading batch
dimension, and shared embedding, normalization, RoPE and attention components.
For example, `{"dtype":"int32","shape":[{"name":"batch","min":1,"max":32},16]}`
declares token batches of 1 to 32 rows without rebuilding the model.

### Whisper speech recognition

Whisper HF imports expose `encode(input_features)` followed by `prefill(tokens_prefill)`
or `decode(tokens_decode)`, called through `Model.call`. They accept batch-one
FP32 log-mel features `[1, num_mel_bins, 2*max_source_positions]` and int32 token
IDs. Decoder calls require `controls={'start_pos': position}`. `max_seq_len`
sets the maximum prefill chunk. `decode_sample` takes `tokens_decode` and
`sampling.temperature` and returns `sampling.decode_token`, sampling on-device.
Call `reset_transient()` and encode again for a new recording. Saved models load
with empty caches. Audio preprocessing, tokenization and transcription policy
(language, task tokens, suppression and timestamps) belong to the application.

### Qwen3.5 text

`Qwen35Text` imports a `qwen3_5_text` configuration and text-backbone weights
through `Model.from_hf`. Its `forward` takes int32 `input_ids`, `attention_mask`
and `position_ids`, all shaped `[max_batch, max_seq_len]`, and returns float32
`last_hidden_state`. F32/F16/BF16 weight storage is preserved.

Only full attention obeys `is_causal`. Linear attention stays causal. With `cache_capacity` in a causal
configuration, use `model.call('prefill', {'tokens_prefill': ids},
controls={'start_pos': offset})` or `decode` with `tokens_decode` for one token.
These return `hidden_prefill` or `hidden_decode`. Prefill takes `max_seq_len`
tokens. Supply consecutive offsets. `reset_transient()` clears the caches, and
saved models load with empty caches. For logits, select the language model
configuration below.

Composite `qwen3_5` support uses the same importer with `modalities: ['text']`
in the configuration. `Qwen3_5Model` returns hidden states.
`Qwen3_5ForConditionalGeneration` returns `logits`, `logits_prefill` and
`logits_decode` (the latter shaped `[batch, vocabulary]`). A cached single-batch
generator also exposes `decode_sample` with the same inputs as Whisper above.
Tied heads share embedding storage.

### Qwen3.5 image inputs

For images, select `modalities: ['text', 'image']` and set `image_grid_thw` in the
configuration to the processor's grid array. This specializes the graph to those
grids. A different grid requires another import. `forward_image` takes int32
`input_ids`, `attention_mask`, `image_position_ids` (`[3, batch, sequence]`) and
`image_grid_thw`, plus float32 packed `pixel_values` from the checkpoint's image
processor. It returns `logits_image` or `hidden_image`. Incorrect image-slot counts
and grids are rejected before execution.

With caches, `prefill_image` takes the same inputs except `attention_mask`,
requires an unpadded prompt, and returns
`logits_prefill_image` (`[batch, vocabulary]`) or `hidden_prefill_image`.
Follow it with `decode`/`decode_sample` at `start_pos=max_seq_len`. Rotary offsets
are retained internally. Reset caches before a new prompt. Tokenization, image
processing and multimodal position IDs remain the caller's responsibility.
Use the checkpoint's `generation_config.json` for stopping tokens. Nested text
configuration defaults can differ.

[Late token embeddings](https://github.com/polygrad/polygrad/blob/main/py/examples/late_embeddings.py) composes a backbone, a
checkpoint projection and normalization through the public Model API, with a
document-only token mask. The same recipe supports Perplexity's late-embedding
checkpoint. Use its original tokenizer, prompts and skip-token IDs. The importer
does not automatically interpret Sentence Transformers pipeline metadata.

### Qwen3 and GGUF weights

For cached Qwen3 generation, use `models.Transformer.from_gguf(data,
cache_capacity=4096, prefill_chunk_size=64)`, or the runtime-bound
`rt.models.Transformer.from_gguf(...)`. The loader validates the generation
contract. `Model.from_gguf` accepts the same cache options but stays generic.

Qwen3 GGUF imports accept only int32 token input `x` and return a mapping.
Read the result with `model.forward(x=token_ids)['output']`. Rotary tables are Model-owned state,
included in saved bundles. Older bundles retain their original signatures.
Use `model.entrypoints()` to inspect them.

The C Model GGUF loader converts F32/F16/BF16, I8/I16/I32 and complete
Q4_0/Q4_1/Q8_0/Q6_K blocks. Q4_K/Q5_K metadata is readable but weight conversion
is unsupported. This is narrower than Python's Tensor-level GGUF decoder.
Decoding a file does not imply support for its model architecture.

### Llama and cached generation

Llama supports dense Llama 2/base 3 and text-only 3.x `llama3` RoPE scaling.
Set `cache_capacity` and `prefill_chunk_size` in its configuration to enable
batch-one FP32 cached decoding and return a `models.Transformer` subclass.
After loading weights, `model.append_tokens(ids)`
accepts int32 `[N]` or `[1,N]` tokens and returns last-token logits `[1,vocab]`.
C handles variable-width chunks up to `prefill_chunk_size` and checks capacity
before writing the cache. `model.decode_position` reports the committed
count. `reset()` starts a new conversation without changing weights or rewinding
the sampling RNG. Saved bundles preserve RNG state but load with empty KV caches.

Use `models.Transformer.load(bundle)` to restore generation methods.
`Model.load(bundle)` stays generic. `model.generate(ids, temperature=0, max_tokens=32)`
yields token IDs sampled in C. `prefill_tokens(ids)` reuses a matching prompt
prefix. `rewind(position)` discards a suffix without clearing cache storage.
Load or adopt only trusted Transformer bundles. Bounds checks cannot verify
the causal, append-only cache semantics required by prefix reuse and rewind.
`polygrad.llm.model.Transformer` aliases `models.Transformer`. It does not
provide Tinygrad constructor or method compatibility.

After a failed append, cache-writing direct call, weight write or placement during
a conversation, reset before appending again. Read-only calls and rejected inputs
preserve the conversation. Borrowed C storage pointers must not mutate an active decoder.
Uncached `forward(tokens=...)` remains available. MoE, arbitrary RoPE schemes,
tokenizers and chat templates are not supplied by this loader.

### Vision models

`models.CLIP`, `models.ViT`, `models.DINOv2` and `models.DINOv3` use shared C
components. Construct from a configuration, write all required weights, or load
a Hugging Face directory with `Model.from_hf(path)`. Unloaded models reject
execution and saving. Their bundles load in JavaScript with `pg.Model.load(bytes)`.

| Model | Inputs | Forward outputs |
| --- | --- | --- |
| CLIP | `pixel_values`, `input_ids` | `image_embeds`, `text_embeds`, `logits_per_image`, `logits_per_text` |
| ViT | `pixel_values` | `last_hidden_state`, `pooler_output` (tanh pooler) |
| DINOv2 / DINOv3 | `pixel_values` | `last_hidden_state`, `pooler_output` (CLS token) |

Inputs are already normalized float32 images in `[batch, channels, height, width]`
layout. Use the checkpoint's image processor. The Model does not decode, resize
or normalize images. CLIP additionally takes int32, right-padded token IDs with
an EOS token. Its `encode_image` and `encode_text` entrypoints accept one modality
and return normalized embeddings. Both modalities use the configured batch size.
Normalization clamps the L2 norm to at least `1e-12`. Zero projections return
zero embeddings rather than NaNs.

This implementation is fixed-square-resolution, unmasked inference. It supports
HF `CLIPModel`, `ViTModel`, `Dinov2Model` and `DINOv3ViTModel` weights, not
classification heads, DINOv2-with-registers, DINOv3 ConvNeXt, training augmentations
or dynamic input resolutions. DINOv2's optional `input_image_size` config selects
a fixed input resolution and bicubically interpolates the original checkpoint's
positions. `image_size` must retain the checkpoint resolution. DINOv3 includes register tokens
and patch-only 2D RoPE. `last_hidden_state` retains those prefix tokens. DINOv2
SwiGLU and DINOv3 gated MLP configurations are supported. JSON type tags are
`clip`, `vit`, `dinov2` and `dinov3_vit`.

### EmbeddingGemma 2

Use `sentence_embedding` for one normalized vector per input and
`last_hidden_state` for token representations.

`models.EmbeddingGemma2Text` constructs the text backbone from a resolved HF
text config. For a full `embedding_gemma2` checkpoint, set
`"modalities": ["text"]` in its parsed configuration for text-only inference.
Keep the image and audio configuration. Pass the serialized
config and a list of safetensors file contents together as
`Model.from_hf(config_json=config_text, weight_bytes_list=weight_files)`.
Use `Model.from_hf(directory)` when the
checkpoint config needs no changes.
Omitting `modalities` includes every configured tower.
Computation and imported parameters use float32.

Pass fixed-shape int32 `input_ids` and int32 `attention_mask` (1 for tokens,
0 for padding) to `forward`.
Outputs are projected `last_hidden_state` and normalized `sentence_embedding`.
Both left and right padding are supported. Masked tokens are excluded from
pooling. Tokenization and task prompts use the official HF tokenizer outside
Polygrad. Shortening an embedding requires L2 normalization after slicing.

#### Images

For image inference, select `"modalities": ["text", "image"]`.
Set `image_num_patches` to the HF processor's patch capacity, then
pass its float32 `pixel_values` `[batch, patches, 3*patch_size*patch_size]`
and int32 `image_position_ids` `[batch, patches, 2]` alongside tokens and mask.

Use one nonempty image per batch item and processor-generated matching image
token slots. Mismatches are rejected before inference, including after Model
save/load. Pass host arrays for token IDs and patch positions. This model
expects flattened, unnormalized patches with `(x,y)` positions. The vision
models above use normalized NCHW images. Padding positions are
`(-1,-1)`. Outputs also include padded `image_hidden_states` and their boolean
`image_attention_mask`.

#### Audio

For audio, select `"modalities": ["text", "audio"]`, set `audio_seq_len` to the processor's feature
frame count, and pass float32 `input_features` `[batch, frames, features]` plus
an int32 0/1 `input_features_mask` `[batch, frames]`. Supply matching audio-token
slots in `input_ids`. Mismatches are rejected before inference. Token IDs and
feature masks must be host arrays.

Outputs include padded `audio_hidden_states` and `audio_attention_mask`.
Handle tokenization and preprocessing in the application. Polygrad runs
without Hugging Face packages. Video and clipped vision projections are unsupported.
Set `output_hidden_states` to `true` in the config to expose per-layer
text, image and audio hidden states.

## Package integration

Python packages should accept caller-created Polygrad tensors and return
Polygrad tensors.

```python
from polygrad import Tensor

def normalize(x: Tensor) -> Tensor:
    mean = x.mean(axis=-1, keepdim=True)
    scale = (x - mean).square().mean(axis=-1, keepdim=True).sqrt()
    return (x - mean) / scale.maximum(1e-6)
```

This keeps execution in the caller's Polygrad context and avoids unnecessary
NumPy readback. The denominator guard returns zeros for constant inputs.

## Custom kernels

`Tensor.custom_kernel(...)` mirrors tinygrad's alpha custom-kernel shape. The
kernel function receives placeholder UOps and returns a `SINK` body. Polygrad
wraps the body in `CALL`, returns `AFTER(...)` tensors, and keeps execution in
the normal schedule and runtime caches.

```python
from polygrad import Tensor
from polygrad.uop.ops import KernelInfo, UOp

def add_kernel(out, a, b):
    out, a, b = out.flatten(), a.flatten(), b.flatten()
    i = UOp.range(out.ctx, out.numel(), 0)
    return out[i].store(a[i] + b[i]).end(i).sink(
        arg=KernelInfo(name="custom_add_4")
    )

out = Tensor.empty((4,), dtype="float32")
y = out.custom_kernel(
    Tensor([1.0, 2.0, 3.0, 4.0]),
    Tensor([10.0, 20.0, 30.0, 40.0]),
    fxn=add_kernel,
)[0]
print(y.numpy())  # [11. 22. 33. 44.]
```

`KernelInfo` is required to mark the executable kernel boundary. Without it,
the body can leave the output unchanged, as in pinned tinygrad. Match each
stored value's dtype to its destination, using an explicit UOp `cast` when
needed. Current C and Wasm renderers reject mismatched vector stores with
`vector STORE dtype mismatch; cast the value to the destination dtype`.
Scalar C stores can convert numerically, but that is not a portable kernel
contract. INTERP follows Tinygrad's Python memoryview conversion rules. Cast
explicitly on every backend.

Inside a custom kernel, use `value.reduce(k, arg=Ops.ADD)` to sum over an
explicit reduction range `k`. Import `Ops` from `polygrad.uop.ops`.
The [Tinygrad operation form](https://github.com/tinygrad/tinygrad/blob/c93099d08dd844e304a6aceeaf74ef57faa5d2ed/tinygrad/uop/ops.py#L638-L641)
and `arg=(Ops.ADD, 0)` build the same reduction as `op="ADD"`.
Use `ADD`, `MUL` or `MAX` for executable reductions, matching
[Tinygrad's reduction group](https://github.com/tinygrad/tinygrad/blob/c93099d08dd844e304a6aceeaf74ef57faa5d2ed/tinygrad/uop/__init__.py#L133).
The tuple's second element must be zero because this API takes explicit ranges.

An empty option list (`opts_to_apply=()`) disables automatic scheduling choices while
keeping compiler simplification enabled. Bound scalar arguments can supply loop
limits through `UOp.range`. Buffer arguments keep their own storage slots.

Folding a value such as `x * 0` or `x % 1` can discard
writes reachable only through that value's `AFTER` dependencies. Keep required
writes in the returned kernel body, for example
`result_store.sink(write, arg=KernelInfo())`. This preserves the write when the
value disappears. Sibling `SINK` dependencies do not specify ordering. Keep
`AFTER` dependencies on reads that must follow a write. Tinygrad's attempted
general fix was [removed upstream](https://github.com/tinygrad/tinygrad/pull/19321).

## C-authored graphs

Load extensions only from sources you trust. Native code runs in your
process. Native integration has been tested on Linux.

Use `rt.load_extension(path)` to attach a separately compiled C extension.
The extension calls `poly_tensor_*` functions from the runtime that loaded
it. Build it with the author SDK included in the installed package, Python,
Clang and a C compiler.

```bash
python -m polygrad.sdk --source author.c --entry build_graph --inputs 1 --outputs 1 --output build/author
cc -std=c11 -O2 -shared -fPIC -I"$(python -m polygrad.sdk --include)" author.c build/author/extension.c -lm -o author.so
```

Clang reads the packaged public declarations. The generator rejects
unsupported pointer signatures. New authors declare required imports
through the extension ABI, so adding a core function keeps them compatible. Legacy authors still use the
original exact core-ABI check. An incompatible contract or missing import fails
at load time. Ordinary package installation does not require SDK build tools.

For a runnable example from the checkout root, first run
`make build/extension/author.so`. The supplied `test/extension_fixture.c`
constructs a Gaussian log density and its gradient in mode `0`.

<!-- readme-test: extension -->
```python
import polygrad

with polygrad.create(device='CPU', logical='always') as rt:
    x = rt.Tensor([1., 2., 3.])
    author = rt.load_extension('./build/extension/author.so')
    try:
        logp, gradient = author.build([x, x, x], [0])
        author.dispose()  # Returned Tensors remain valid.
        try:
            assert logp.item() == -7.0
            assert gradient.numpy().tolist() == [-1., -2., -3.]
        finally:
            logp.dispose()
            gradient.dispose()
    finally:
        author.dispose()
        x.dispose()
```

The C entry returns `int` and takes `PolyCtx*`, a borrowed `PolyTensor**` input
array, optional `int`/`double` values, and an owned `PolyTensor**` output array.
Limit the entry to graph construction. Executing a graph, retaining host
callbacks and accessing private structs are unsupported. It must release intermediate references and unwind captures on failure.
Seal results with `rt.Model.from_tensors` when persistence is needed. ABI
mismatches and inputs from another context cause an error.

### Extension method arguments

Stateful authors can add `--methods methods.json`. Method names select C
declarations and import roots. The generator reads signatures from those
declarations and ownership rules from the JSON.
The installed `_sdk/examples/` directory contains a complete example. Compile generated
`methods.c` **instead of** the original author source, alongside `extension.c`.
Call `author.methods.<name>(...)`. Context arguments are supplied automatically.

Call `dispose()` on each returned object when you finish using it. Borrowed
strings last only for the call. Returned strings are copied. Authors retain any
Tensor they keep and clean up temporary allocations on failure. Method authors require
construction contract 2. Stateless authors use contract 1. Extension disposal closes objects in reverse creation
order, and runtime disposal closes extensions before Models and Tensors.

Numeric pointer arguments can use a borrowed span contract. For
`int copy(const float *source, float *destination, int count)`, annotate `source`
with `{"span": {"length": "count", "direction": "in"}}` and `destination` with
the same length and direction `"out"`. Use `"inout"` for mutable inputs. The
length names an ordinary C `int` argument and must equal the buffer's element
count. Supported elements are `float`, `double`, and fixed-width signed/unsigned
8/16/32/64-bit integers. Signatures determine the dtype without conversion.

Pass contiguous native-endian NumPy arrays or typed buffer objects. Output
buffers must be writable and element-aligned. Writable spans cannot overlap any
other span. Each span is limited to 2,147,483,647 bytes. A native invocation
borrows writable storage and copies read-only inputs. The author must not retain
either pointer. Buffer mutations made before an author error remain visible.
The caller owns these arrays independently of the extension and runtime.

A `PolyModel *` method argument annotated `{"model": "borrowed"}` accepts a live
Model from this runtime. The method may use the Model only during the call.
The caller retains ownership. Native authors can import public Model call/read and
signature queries through the same resolver, keeping evaluation loops in C.

The native pointer and record imports above are unavailable in Wasm.
Callers must serialize access to a context. Record layouts, signatures
and ownership rules form part of the extension ABI.

Graph authors can query `poly_tensor_static_dim(ctx, tensor, axis)` without
realizing data. It returns an int64 extent (including zero), or -1 for an invalid
axis, invalid shape or varying extent. Axes start at zero. This scalar
result works across independent Wasm heaps. `poly_uop_dtype_id` is also
a scalar query. The string-name query is native-only.

The `stack` import borrows an array of Tensor handles and returns one
owned Tensor, following the same rules as `cat`.
The author SDK exposes `poly_tensor_qr_ex`. R-only authors may pass `NULL` for Q.

## API overview

Use the [Tensor examples](#working-with-tensors) for array shapes and
indexing, [linear algebra](#linear-algebra) for return values and
gradient limits, and [JIT](#jit-and-compile) for buffer lifetimes.

| Area | Main APIs |
|---|---|
| [Runtime](#devices-and-runtimes) | `polygrad.create`, `polygrad.stats`, `polygrad.can_run`, `Device` |
| [Models](#models) | `Model`, `from_callable`, `from_tensors`, `fit`, `forward`, `save`, `load`, `summary`, `dispose` and `polygrad.models` factories |
| [Tensor creation](#working-with-tensors) | `Tensor(data)`, `zeros`, `ones`, `full`, `rand`, `randn`, `randint`, `arange`, `linspace`, `eye`, `empty` |
| [Tensor math](#math-and-indexing) | `+`, `-`, `*`, `/`, `**`, `exp`, `log`, `sqrt`, `abs`, `sin`, `cos`, `tanh`, `sigmoid`, `relu`, `gelu`, `silu`, `softmax` |
| Reductions | `sum`, `mean`, `max`, `min`, `argmax`, `sort`, `argsort`, `topk`, `var`, `std` |
| Sampling | `logits.sample_logits(temperature=1, top_k=0, keepdim=False)` returns int32 indices along the last axis. Supply finite logits. Sampling uses the captured runtime RNG. All ties at the top-k threshold remain eligible (`0` keeps all). |
| [Movement/indexing](#math-and-indexing) | `reshape`, `view`, `permute`, `transpose`, `expand`, `squeeze`, `unsqueeze`, `flatten`, `shrink`, `pad`, `flip`, `repeat`, `gather`, `take_along_axis`, `cat`, `stack`, `split`, `chunk` |
| [Linear algebra](#linear-algebra) | `matmul`, `dot`, `linear`, `qr`, `svd`, `svdvals`, `eigh`, `eigvalsh`, `pinv`, `newton_schulz`, `triangular_solve`, `solve_triangular`, `cholesky`, `cholesky_solve`, `solve`, `lstsq`, `lu`, `inv`, `det`, `slogdet`, `matrix_rank`, `cond`, `norm`, `vector_norm`, `matrix_norm` |
| [Data/readback](#exchange-data-with-numpy) | `realize`, `numpy`, `item`, `tolist`, `copy_from`, `update_from`, `to`, `cpu`, `cuda`, `detach`, `clone` |
| [Compilation](#jit-and-compile) | `function`, `jit`, `compile`, `Tensor.custom_kernel` |
| [Tokenization](#tokenization) | `Tokenizer.from_json`, `Tokenizer.from_gguf`, `encode`, `decode` |
| [Neural nets](#training) | `polygrad.nn` layers, `SGD`, `Adam`, `AdamW`, `get_parameters`, `get_state_dict` |

### Probability and sampling

`weights.multinomial(3)` draws three indices per row without replacement.
Set `replacement=True` to allow repeats.

The C core implements `x.erf()`, `x.erfc()`,
`x.erfinv()`, `x.ndtri()` (standard Normal quantile), `x.digamma()` and
`x.lgamma()` (log absolute Gamma). These support autograd and Model capture.
Derivatives at domain endpoints and poles are not defined.

Use `x.log_ndtr()` for the standard Normal log-CDF and `(-x).log_ndtr()`
for its log survival probability. Taking `log()` of a CDF can lose the tails.
`x.ndtri_exp()` inverts the log-CDF directly from log probabilities at most zero,
without exponentiating them. `x.log_erfcx()` computes the log scaled complementary
error function without forming its exponential factor.

### Recurrent state

`nn.gated_delta_rule(q, k, v, log_decay, beta, state=None)` returns the causal
attention output and final state without mutating the supplied state. It supports
concrete shapes and chunked prefill. Accumulation and state use float32.

## Troubleshooting

### Integer division and failed writes

A zero divisor gives an integer quotient of zero and the original
numerator as remainder. The smallest signed integer divided by `-1`
wraps to itself with remainder zero. Check for these inputs explicitly
if they are invalid in your application.

If execution fails for another reason, writes may already have reached
the device. Recreate failed outputs and any views sharing their storage,
including affected Model or JIT state.
You can keep using untouched inputs and the same runtime.

### Other common problems

- **`unknown type name '__fp16'`:** float16 CPU kernels require Clang.
  Install Clang and set `CC=clang`.
- **`args mismatch in jit`:** the call must match the traced input shapes,
  dtypes and devices. An `int32` input cannot replace a `float32` sample.
- **Model format mismatch:** upgrade the reader to the version that saved the
  model or a newer release.
  See [bundle compatibility](https://github.com/polygrad/polygrad#export-products).
  Do not edit artifact version fields to bypass validation.
- **CPU compilation cannot find a compiler:** install clang (recommended) or GCC,
  or try `DEV=X86`
  on a supported x86 machine or `DEV=INTERP` for interpreted execution.
- **"TRAINING must be enabled":** wrap optimizer steps in
  `with Context(TRAINING=1):`, as in [Training](#training).
- **Operands belong to different runtimes:** create layers and Tensors through
  the same runtime (`rt.nn`, `rt.Tensor`), or use the default API consistently.
- **Memory grows across many different graphs.** Finish pending device work.
  Use `rt.clear_schedule_cache()` to release schedules or `rt.clear_caches()`
  to release compiled kernels too. Then call `rt.collect()`. Live objects
  keep their resources. Later calls may recompile kernels.

For contributor checks, see [tests](https://github.com/polygrad/polygrad#tests).

## License

MIT
