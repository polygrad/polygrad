# Polygrad JavaScript

Use Polygrad to calculate with tensors, differentiate expressions and train
neural networks in Node.js or a browser. You can also load a model trained
in Python and run it entirely in the browser. The JavaScript API uses a
C11 port of tinygrad's compiler core.

[Project overview and shared C/runtime reference](https://github.com/polygrad/polygrad#readme) | [Python guide](https://github.com/polygrad/polygrad/blob/main/py/README.md)

## Contents

- **Start here** · [Install](#install) · [Node](#quickstart-tensors) · [Browser and WebGPU](#browser) · [Fit and save a line](#quickstart-models)
- **Write a program** · [Tensors and typed arrays](#working-with-tensors) · [Training](#training) · [Models and batches](#models)
- **Run it repeatedly** · [Devices and runtimes](#devices-and-runtimes) · [Browser bundles](#browser-bundles) · [JIT and compile](#jit-and-compile)
- **Solve a problem** · [Linear algebra](#linear-algebra) · [Tabular models](#tabular-models) · [Pretrained models](#pretrained-and-configured-models)
- **Extend Polygrad** · [Package integration](#package-integration) · [Custom kernels](#custom-kernels) · [C-authored graphs](#c-authored-graphs)
- **Look up a detail** · [API overview](#api-overview) · [Troubleshooting](#troubleshooting)

## Install

```bash
npm install polygrad
```

Use Node.js 18 or newer. The native CPU backend compiles kernels at
runtime. It looks for Clang, then GCC. Generated float16 kernels need
Clang's `__fp16` support. The Wasm core needs no local compiler.

### Native installation

The npm release includes a native addon for Linux x64 with glibc 2.28 or
newer. The installer checks that Node can load it. The same addon supports
CPU, X86 and CUDA. CUDA execution also needs the NVIDIA driver and NVRTC.
Browser imports use the JavaScript and Wasm bundles.

If the addon is missing or incompatible, the installer tries to build it
with Python, a C/C++ compiler and `node-gyp`. To see compiler output, run

```bash
npm install --foreground-scripts polygrad
```

The installer chooses up to eight parallel jobs based on available CPUs
and memory. To set the job count yourself, use `JOBS=4 npm install polygrad`.

Set `npm_config_build_from_source=true` to force a source build. If the
build fails or npm skips install scripts, a fresh install uses Wasm.
The installer also selects Wasm when npm targets a different operating
system, architecture or C library. For a Wasm-only install, run

```bash
POLYGRAD_SKIP_NATIVE=1 npm install polygrad
```

To check which core Node selected, run

```bash
node -p "require('polygrad').create().core"
```

Under npm 12, the default script policy can leave the Wasm backend selected
even when the native addon is compatible. You can continue using Wasm.
To enable native execution in a project where you trust this package,
approve the installer, rebuild the existing installation and check again.

```bash
npm install-scripts approve polygrad
npm rebuild --foreground-scripts polygrad
node -p "require('polygrad').create().core"
```

For a source checkout, see [building from source](https://github.com/polygrad/polygrad#building-from-source).

### TypeScript

The package includes TypeScript declarations for CommonJS, ESM and browser
imports. Use TypeScript 5.2 or newer with `moduleResolution` set to `NodeNext`
for Node. With `bundler` resolution, add `"browser"` to `customConditions`
to select the browser declarations. Import `createAsync` from
`polygrad/async` for asynchronous startup.

## Quickstart: Tensors

Try this in Node. Each row of `a` has four features. Each column of `b`
combines them into one score. `softmax(-1)` converts the five scores in
each row into probabilities.

```js
const { Tensor } = require('polygrad')

const a = Tensor.rand(3, 4)
const b = Tensor.rand(4, 5)
const c = a.dot(b).softmax(-1)

console.log(c.toArray())  // 15 values: three rows of five probabilities
console.log(c.sum(1).toArray())  // approximately [1, 1, 1]
```

`toArray()` computes any pending values and returns a flat typed array.
Use `tolist()` to see the rows as nested JavaScript arrays.

### Calculate a gradient

The gradient of the sum of squares is twice the input. Specify float32
here because a JavaScript array containing only integers infers int32.

```js
const { Tensor } = require('polygrad')

const x = new Tensor([1, 2, 3], { dtype: 'float32' }) // gradients need floats
const loss = x.mul(x).sum()

loss.backward()
console.log(x.grad.toArray())  // [2, 4, 6]
```

## Browser

With the npm package and a browser bundler, import the same Tensor class.
This example runs on the CPU through WebAssembly and prints `[3, 5, 7]`.

<!-- readme-test: browser -->
```js
import { Tensor } from 'polygrad'

const y = new Tensor([1, 2, 3]).mul(2).add(1)
console.log(y.toArray())
```

For WebGPU, serve the app over HTTPS or localhost. This example starts a
runtime synchronously. Reading GPU results is asynchronous, so await the
read before releasing the runtime.

<!-- readme-test: browser -->
```js
import { create } from 'polygrad'

const pg = create({ core: 'wasm', device: 'webgpu' })
try {
  const y = new pg.Tensor([1, 2, 3]).mul(2)
  console.log(await y.toArrayAsync())  // [2, 4, 6]
} finally {
  await pg.dispose()
}
```

An explicit WebGPU request fails if the browser supplies no adapter.
When CPU execution is acceptable, choose the device before creating the
runtime. This example reports the actual choice.

<!-- readme-test: browser -->
```js
import { createAsync } from 'polygrad/async'

const adapter = await navigator.gpu?.requestAdapter()
const pg = await createAsync({ core: 'wasm', device: adapter ? 'webgpu' : 'cpu' })
try {
  console.log(pg.device)
} finally {
  await pg.dispose()
}
```

Use [asynchronous startup](#devices-and-runtimes) if the host requires it.
For a script tag or a local build, see [browser bundles](#browser-bundles).

## Quickstart: Models

The five training points lie on the line `y = 3x + 2`. Start the slope
and intercept at zero. Train them in Node, make predictions on five new
inputs, then save the computation and fitted values together.

<!-- readme-test: fit-line -->
```js
const { Model, Tensor } = require('polygrad')

const net = {
  a: new Tensor([0], { dtype: 'float32' }),
  b: new Tensor([0], { dtype: 'float32' }),
  forward({ x }) { return { prediction: x.mul(this.a).add(this.b) } }
}
const model = new Model(net, {
  inputs: { x: Tensor.empty(5) },
  targets: { y: Tensor.empty(5) },
  loss: (outputs, { y }) => outputs.prediction.sub(y).square().mean()
})
try {
  model.fit({ x: new Float32Array([-2, -1, 0, 1, 2]), y: new Float32Array([-4, -1, 2, 5, 8]) },
    { epochs: 100, optimizer: 'sgd', lr: 0.1 })
  console.log(Array.from(model.forward({ x: new Float32Array([3, 4, 5, 6, 7]) }).prediction))
  model.save('linear.pgb', { includeOptimizer: false })
} finally {
  model.dispose()
}
```

The predictions should be close to `[11, 14, 17, 20, 23]`. Try reading
the file in a fresh Node process.

### Load a model trained in Node or Python

Use the file you just saved or copy `linear.pgb` from the
[Python example](https://github.com/polygrad/polygrad/blob/main/py/README.md#quickstart-models)
into the working directory.

<!-- readme-test: load-line -->
```js
const { Model } = require('polygrad')

const model = Model.load('linear.pgb')
try {
  const { prediction } = model.forward({ x: new Float32Array([3, 4, 5, 6, 7]) })
  console.log([...prediction])  // approximately [11, 14, 17, 20, 23]
} finally {
  model.dispose()
}
```

### Run the same file on WebGPU

Serve `linear.pgb` beside your page. In the browser, load the bytes
from the response. The output should match the Node example up to
floating-point rounding.

<!-- readme-test: browser-model -->
```js
import { createAsync } from 'polygrad/async'

const pg = await createAsync({ core: 'wasm', device: 'webgpu' })
try {
  const response = await fetch('./linear.pgb')
  if (!response.ok) throw new Error(`Model download failed: ${response.status}`)
  const model = pg.Model.load(new Uint8Array(await response.arrayBuffer()))
  const { prediction } = await model.forwardAsync({x: new Float32Array([3, 4, 5, 6, 7])})
  console.log([...prediction])
} finally {
  await pg.dispose()
}
```

## Working with tensors

### Creation and dtypes

Shape constructors accept either `Tensor.zeros(2, 3)` or `Tensor.zeros([2, 3])`.

```js
const { Tensor } = require('polygrad')

const a = Tensor.zeros([2, 3])
const b = Tensor.ones([2, 3])
const c = Tensor.randn([2, 3])
const d = Tensor.arange(6).reshape(2, 3)
const e = new Tensor(new Float32Array([1, 2, 3, 4])).reshape(2, 2)
```

JavaScript arrays containing only integer-valued numbers infer `int32`, even
when written as `1.0`. Use `{ dtype: 'float32' }` or a `Float32Array` for
floating-point work such as gradients. Typed arrays preserve their dtype.
Set the shape with `.reshape(...)` after construction. The constructor's
public options are `dtype`, `device`, `logical`, and `isParam` (`is_param`).
Unknown constructor options are rejected.

### Reading and updating data

Polygrad tensors are lazy. Build expressions freely, then call `realize()` or
read data back.

```js
const { Tensor } = require('polygrad')

const x = new Tensor(new Float32Array([1, 2, 3, 4]))
const y = x.mul(3).sub(1).realize()

console.log(y.toTypedArray())  // Float32Array
```

`realize()` runs the pending work on the device. Here `toTypedArray()`
reads back `[2, 5, 8, 11]`. If all you need is the array, the read
itself also triggers pending work.

Choose a typed array for numeric buffers, a nested array for inspection or
`item()` for a scalar.

```js
const { Tensor } = require('polygrad')

const y = new Tensor([1, 2, 3]).mul(2)
console.log(y.toArray())              // typed array on sync runtimes
console.log(y.tolist())               // nested JS arrays
console.log(y.sum().item())          // item() requires a scalar

const [a, b] = Tensor.toTypedArrays(y, y.add(1))
```

### Reuse storage

In a loop, update the source buffer on each iteration.

```js
const { Tensor } = require('polygrad')

const x = new Tensor(new Float32Array([1, 2, 3, 4]))
x.realize()
x.copyFrom(new Float32Array([5, 6, 7, 8]))
```

Use `toTypedArrays()` when reading several outputs together.

```js
const { Tensor } = require('polygrad')

const x = new Tensor([1, 2, 3])
const a = x.add(1)
const b = x.mul(2)
const [aData, bData] = Tensor.toTypedArrays(a, b)
```

### Math and indexing

<!-- readme-test: indexing -->
```js
const { Tensor } = require('polygrad')

const x = Tensor.arange(12).reshape(3, 4)
const y = x.permute(1, 0).reshape(2, 6)
const z = y.relu().sum(1)
const picked = x.gather(1, new Tensor([[0, 2], [1, 3], [0, 1]], { dtype: 'int32' }))
console.log(z.tolist())       // [27, 39]
console.log(picked.tolist())  // [[0, 2], [5, 7], [8, 9]]
```

`permute` exchanges the axes. `reshape` groups the result into two rows
of six. Each row of the index Tensor in `gather` selects two columns
from the corresponding row of `x`.

`x.maskedSelect(mask, size, fillValue)` selects values in row-major order.
`x.nonzero(size, fillValue)` returns int32 coordinates. Specify a size for
JIT capture. Excess rows are truncated and missing rows are filled with
zero by default. Without a size, the length requires a host read. Use
`await x.maskedSelectAsync(mask)` and `await x.nonzeroAsync()` on WebGPU.
`weights.multinomial(3)` draws three indices per row without replacement.
The second argument enables replacement.

## Training

### What the optimizer sees

In the [line example](#quickstart-models), the first five predictions
are zero. Their mean squared error is 22. We can calculate the gradient
for each parameter before taking a step.

<!-- readme-test: gradients -->
```js
const { Tensor } = require('polygrad')

const x = new Tensor(new Float32Array([-2, -1, 0, 1, 2]))
const y = new Tensor(new Float32Array([-4, -1, 2, 5, 8]))
const a = new Tensor([0], { dtype: 'float32' })
const b = new Tensor([0], { dtype: 'float32' })
const loss = x.mul(a).add(b).sub(y).square().mean()
loss.backward()
console.log(loss.item(), a.grad.item(), b.grad.item())  // 22 -12 -4
```

Both gradients are negative. Plain SGD subtracts each gradient times
the learning rate. With a rate of 0.1, the first update moves the slope
to 1.2 and the intercept to 0.4. The quickstart's `fit` repeats the
calculation with the updated parameters.

When two weights start from the same calculation, register them before
building the loss. For example, after `const a = base.mul(.5), b = base.mul(.5)`, pass
both to an optimizer or call `is_param_()` on each. Then `a.add(b.mul(3)).sum()`
gives gradients 1 and 3. Once the loss uses a shared graph node, registering
the weights cannot separate those contributions. To tie weights, reuse the
same Tensor.

To differentiate through an in-place write, call
`backward()` before reading the written tensor or the loss. Reading first
can silently drop the dependency and produce a missing or zero gradient.
For example, after `b.assign(batch)`, a read can leave `batch.grad` unset
even when the weight gradients are correct. Use `b.assign(batch.detach())`
if the batch is data that needs no gradient.

When updating parameters manually, realize all gradients before the first
update. Realizing each parameter update separately can make a later gradient
use a weight that already changed. Use `optimizer.step()` on CPU or
`await optimizer.stepAsync()` on WebGPU to update the parameters together.

If two gradients read each other's parameters, as in `a.mul(b).sum()`,
the optimizer can report a cycle in the assignment graph. After backward,
realize the two gradients together with `await da.realizeAsync(db)`
before the first update attempt.
A rejected step cancels pending updates across the group. You can retry
after fixing a validation or scheduling error. If execution fails after
writes begin, restore parameters and optimizer state from a checkpoint.
Cancellation cannot undo writes already sent to a device.

For logging, keep `const grad = w.grad` after backward and save the values
before the update with `const saved = grad ? [...await grad.toArrayAsync()] : null`.
Reading the same lazy gradient after the step can recompute it using the
updated weights. Dispose the gradient when you and the optimizer are done
with it.

Read the loss before calling `optimizer.step()` to log the value for this
step. A pending expression can see later updates. To save a snapshot,
realize `x.clone()` before changing `x` and await completion on WebGPU.

### Write a training step

Fit a linear model to two observations with two features each. The model
learns two weights and a bias. Create it once. Give each training step its
own `Tensor.tidy` scope so that the prediction, residual, square and loss
are released before the next step.

<!-- readme-test: training-loop -->
```js
const { Context, Tensor, nn } = require('polygrad')

Tensor.manualSeed(42)
const model = new nn.Linear(2, 1)
const opt = new nn.SGD(nn.getParameters(model), { lr: 0.01 })
const x = new Tensor([[1, 2], [3, 4]], { dtype: 'float32' })
const y = new Tensor([[5], [11]], { dtype: 'float32' })

Context({ TRAINING: 1 }, () => {
  for (let step = 0; step < 100; step++) {
    Tensor.tidy(() => {
      opt.zeroGrad()
      x.grad = y.grad = null
      const loss = model.call(x).sub(y).square().mean()
      loss.backward()
      if (step === 0 || step === 99) console.log(loss.item())
      opt.step()
    })
  }
})
```

The second loss should be smaller. Each call to `backward()` adds to the
gradients of live tensors in the graph. `opt.zeroGrad()` clears the model
parameters’ gradients. The two inputs also survive between steps, so we
clear their gradients separately.

`Context` enables training for the loop, including optimizer steps,
dropout and BatchNorm updates. It returns the callback's result and
restores the previous mode even on error. You can compute gradients in
either mode. Synchronous scopes can nest.

For WebGPU, wrap the loop in `await pg.ContextAsync({ TRAINING: 1 }, async () => { … })`.
Load each batch before entering `await pg.Tensor.tidyAsync(async () => { … })`.
Inside the callback, build the loss and call `backward()` before the first
`await`. Then read the loss with `await loss.itemAsync()` and update the
parameters with `await opt.stepAsync()`.
Use one runtime for all of these operations. Finish the loop before using
that runtime for other work. Independent runtimes can train concurrently.

To inspect the default runtime's mode, import `TRAINING` from `polygrad`
and read `TRAINING.value`. It starts at `false`. Assigning `true`, `false`,
`1` or `0` changes the mode until you set it again. `Tensor.training` reads
and writes the same boolean. On an explicit runtime use `pg.TRAINING.value`.

`output.backward(seed)` accumulates input gradients and returns `output`.
Omit the seed for a scalar output to use a gradient of one.
`output.gradient(x, y, { gradient: seed })` returns gradients for selected targets
without accumulating them. The seed and targets must belong to the same runtime.

For binary classification, use `z.binaryCrossEntropyLogits(y)` when you have
logits. A sigmoid can round a prediction to exactly 0 or 1 and lose the
gradient for a confident mistake. If you already have probabilities,
`p.binaryCrossEntropy(y)` floors each log at −100. A correct endpoint
has zero loss and an impossible event costs 100 before reduction.
The probability derivative includes loss scaling and sums over broadcast
dimensions. If it overflows float16, this loss contributes zero at that
input. Float32 overflow saturates at the largest finite magnitude.
Explicit casts and sums across separate losses can still overflow.

### Optimizers and gradient lifetime

Use `rt.nn.optim` or its alias `rt.optim` on an explicit runtime.

`pg.nn.optim.RMSprop(params, {lr, alpha, eps, momentum, weightDecay})` provides
uncentered RMSprop with zero square averages and epsilon outside the square
root. State uses at least float32. It shares the C optimizer builder with Python.

For SGD, Adam, AdamW, LARS and LAMB, pass `{fused: true}` to update all
parameters as one flat vector. LARS and LAMB then share one trust ratio
across parameters, which changes training. Separate updates remain the default.

`await optimizer.dispose()` releases optimizer-owned state and rejects later
steps. It preserves parameters, their gradients, buffers and supplied learning-rate
Tensors. Replacing `optimizer.lr` does not transfer ownership to the
optimizer. `await optimizerGroup.dispose()` closes every contained optimizer,
waits for pending cleanup, and is safe to repeat.

### Tensor lifetimes

A synchronous loop can keep every intermediate alive until JavaScript
returns to the event loop. Each subsequent `backward()` may then compute
gradients for earlier intermediates. Use `Tensor.tidy` around one step.
Wrapping the entire loop delays cleanup until the last iteration.

The scope releases tensors created inside it, even on error. Inputs you
created earlier and their attached gradients survive. Return a tensor
to keep it, or return several in arrays or plain objects. For example,
`const scores = Tensor.tidy(() => model.call(x).softmax())` keeps the
scores and releases the temporary model output. Call `scores.dispose()`
when finished. To save a tensor outside the return value, use the
callback's `keep(tensor)` argument. In nested scopes the outer scope
takes ownership of the values that the inner scope keeps.

`Tensor.tidyAsync` tracks tensors created before the callback's first
`await`. It waits for the callback to finish before releasing them.
Tensors created after suspension belong to the caller. Async scopes
on one runtime cannot overlap. Create persistent layers and optimizers
outside the scope.

Who frees a gradient depends on whether you use it directly.

- If the optimizer is the only consumer, `zeroGrad()` or disposing the
  parent Tensor releases the gradient.
- Once you read `tensor.grad`, you own the returned Tensor. It survives
  `zeroGrad()` and disposal of its parent. Dispose it yourself when done.
  The same applies to gradients you supply.
- If you also differentiate with respect to the inputs, clear their
  gradients between steps unless you want to accumulate them.

## Models

### Capture and input rules

The line example gives names to values with different lifetimes.

| Name | Where it comes from | When it changes |
| --- | --- | --- |
| `x` | A float32 input of length five | Each call |
| `y` | Training targets | Each training batch |
| `a`, `b` | Tensor properties of `net` copied into the Model | Each optimizer step |
| `prediction` | The return value of `forward` | Each new input |

Training changes the Model's copy of the parameters. The original
`net.a` and `net.b` stay at zero. Inspect the fitted values with
`readBuffer`. Run this in the directory containing `linear.pgb`.

<!-- readme-test: weights -->
```js
const { Model } = require('polygrad')

const model = Model.load('linear.pgb')
try {
  console.log(model.readBuffer('a')[0], model.readBuffer('b')[0])  // about 3 and 2
  const x = new Float32Array([3, 4, 5, 6, 7])
  console.log(Array.from(model.forward({ x }).prediction))
} finally {
  model.dispose()
}
```

`Tensor.empty(5)` fixes the length. Passing three float32 values gives
`input 'x' has 12 bytes, expected 20`. Each value takes four bytes.
To accept batches of different lengths, declare bounds during capture.

### Vary the number of inputs

The file you loaded expects five values. To use the same formula with
different batch sizes, declare a variable input length in a new Model.
Here `bind(5)` gives the constructor a size to work with. The call below
uses only three of the eight allowed slots.

<!-- readme-test: vary-batch -->
```js
const pg = require('polygrad').create({ core: 'wasm' })
try {
  const n = pg.uop.variable('batch', 1, 8).bind(5)
  const model = new pg.Model(({ x }) => ({ prediction: x.mul(3).add(2) }),
    { inputs: { x: pg.Tensor.empty([n]) } })
  const { prediction } = model.forward({ x: new Float32Array([3, 4, 5]) })
  console.log([...prediction])  // [11, 14, 17]
} finally {
  pg.dispose()
}
```

Polygrad reserves space for the largest batch and requires at least one
sample. State shapes stay fixed. In a shape such as `[N, N]`, both axes
use the same size. In `[N, M]`, they can vary independently.

A flat typed array lets Polygrad infer one variable axis. For multiple
variable axes, pass a Tensor or supply the shape with the data, as in
`{data: typedArray, shape: [rows, columns]}`.

| What you pass to `forward` | What you get back |
| --- | --- |
| Only arrays, as above | Host arrays you can read directly in JavaScript |
| At least one Tensor | Device Tensors you own. All Tensor inputs must share the Model's runtime and device. |

Device results are copies. They keep their shape and values across later
calls and Model disposal. Dispose them before releasing the runtime.
To differentiate through another Model, [capture it inside the parent](#compose-models).

### Minibatches

For a training Model that accepts batches of 32, pass
`{ batchSize: 32, epochs: 2, optimizer: 'sgd', lr: 0.1 }` to `fit`.
Each epoch visits the samples in order, without shuffling or padding.
On WebGPU, use `await model.fitAsync(data, options)`.

With 70 samples, six rows are left after two full batches. By default
`fit` rejects that dataset before training. Set `remainder: 'drop'` to skip
the six rows or `remainder: 'keep'` to train on them as a smaller batch.
For the latter, every input and target must also accept six rows.

### Saving and loading

`model.save()` returns the bundle as bytes. In Node, `model.save(path)`
also writes those bytes to a file. On WebGPU, use `await model.saveAsync()`
to read back the weights.

| Where the bundle comes from | How to load it |
| --- | --- |
| Local file in Node | `Model.load('linear.pgb')` |
| Memory or a browser download | `Model.load(bytes)` or `Model.fromBundle(bytes)` |
| Either source on an explicit runtime | `pg.Model.load(source)`, using bytes in the browser |

Loading is synchronous even on WebGPU, where execution uses
`await model.forwardAsync(inputs)` or `await model.callAsync(name, inputs)`.
Each load creates an independent copy of the state. Tied weights within
that copy still share storage. Disposing the Model leaves the runtime open.

Newer releases read older portable bundles. A newer writer may use features
that require an updated reader. See [versioning](https://github.com/polygrad/polygrad#versioning)
and [export formats](https://github.com/polygrad/polygrad#export-products).

#### Continue training after loading

The bundle includes optimizer buffers by default. To continue from those
buffers, configure the same optimizer after loading and restore any
[parameter groups](#learning-rates-and-parameter-groups). Without an
optimizer, `fit` reports `no optimizer configured`.

The quickstart saved `linear.pgb` with `includeOptimizer: false`. You can
still train the fitted line with a fresh optimizer. In Node, shift all
the targets up by one and take a single SGD step.

<!-- readme-test: resume-line -->
```js
const { Model } = require('polygrad')

const model = Model.load('linear.pgb')
try {
  const data = {
    x: new Float32Array([-2, -1, 0, 1, 2]),
    y: new Float32Array([-3, 0, 3, 6, 9])
  }
  model.fit(data, { epochs: 1, optimizer: 'sgd', lr: 0.1 })
  console.log(model.readBuffer('a')[0], model.readBuffer('b')[0])
} finally {
  model.dispose()
}
```

The inputs sum to zero, so shifting all targets equally leaves the slope
near 3. The intercept moves from 2 to about 2.2. The file stays unchanged
until you save again.

### Replace weights

Saved bundles preserve auxiliary/RNG and optional optimizer state. To replace
weights, use `model.importWeights(bytes)` on synchronous backends or
`await model.importWeightsAsync(bytes)` on WebGPU. The latter snapshots the
supplied bytes and reads current device state for rollback.
Weight imports require every persistent parameter, auxiliary buffer and existing
optimizer buffer selected by the default export, with matching names, shapes and
dtypes. Transient state is excluded. Errors name the missing or
mismatched tensor before any writes. Use `writeBuffer` for partial updates.

### Application metadata

Use `model.setMetadata('owner', value)` to store a copy of a JSON value
and `model.getMetadata('owner')` to read it back. Pass `null` to remove
the key. Model bundles include metadata, while raw graph exports omit it.
Editing metadata leaves the execution cache intact.

- Use a nonempty key. Polygrad reserves `transformer`, `polygrad` and
  keys starting with `polygrad.`.
- Keys and values containing NUL characters throw an error.
- Finite JavaScript numbers round-trip exactly. Store integer IDs outside
  the safe integer range as strings to preserve every digit.

### Learning rates and parameter groups

Use `model.setLearningRate(lr)` to change the rate while preserving
the graph and optimizer moments. On WebGPU, call
`await model.setLearningRateAsync(lr)`.

For separate rates and weight decay, call
`await model.setOptimizerGroupsAsync([{params: ['weight'], lr: 0.001, weight_decay: 0.01}, {params: ['bias'], lr: 0.01}])`
after `setOptimizer` and before the first step. The synchronous method
is `setOptimizerGroups`. Cover each parameter once. Use one name for tied
parameters. Omitted rates inherit the optimizer defaults.

Call the group method again to change rates or regroup parameters
without losing moments. Use this method for grouped training in place
of `setLearningRate`. Reapply the optimizer and groups before resuming
a grouped checkpoint. Training picks up the saved moments and random state.

### Capture state

Callable capture copies parameter and auxiliary state into the Model. Later writes
to the authoring Tensors, or their disposal, do not change the captured state.
Names referring to the same storage share one copy within each Model.

- Object authors expose `forward(inputs)`. Their Tensor attributes supply state
  unless `params` overrides it. With a loss, construction captures evaluation
  and training forwards against the same state. The author runs twice during
  construction, never during `forward` or `fit`.
- Set the seed before construction. BatchNorm/RNG updates belong to Model-owned
  state. Authoring Tensor roots and the training mode are restored even on
  failure, but arbitrary JavaScript side effects are not rolled back.
- Two independently named lazy constants, such as `a = new Tensor(2)` and
  `r = new Tensor(2)`, can merge into one logical node and cause
  `ambiguous state occurrence` during capture. Reuse one Tensor if the names
  should share state. For independent state, construct one from host data, e.g.
  `a = new Tensor(new Float32Array([2])).reshape([])`. Calling `.realize()` on
  the scalar constant alone is not sufficient.
- Authored assignments require auxiliary state (`is_param_(false)`). The
  optimizer updates parameters. Without a loss, capture uses the current
  `TRAINING.value`. Later changes leave the captured graph intact.
- On WebGPU, construct with `await pg.Model.fromCallableAsync(author, options)`.

### Compose models

Calling `child.forward({x})` with Tensor inputs inside the author
embeds the child graph in the parent. Import the child first on the
same runtime and device. On WebGPU call `await child.placeAsync('WEBGPU')`
before capture. The author itself must be synchronous and must avoid
starting asynchronous reads or execution.

Repeated calls in one capture share a snapshot of the child's weights.
Later slicing and sampling stay in the combined graph. The parent keeps
its own weights even if the child changes or is disposed. Both copies
occupy memory until you dispose the child.

For a prediction-only export, return only the prediction from the parent
callable, for example `return child.forward({x}).serve`. Returning both
`fit` and `serve` keeps state for both even if the only entrypoint exposes
just `serve`. The checkpoint also keeps explicitly named parent state and
state used by the loss or updates.

**Review existing exports before sharing them.** In versions 0.7.2, 0.8.0
and 0.8.1, a parent could also save unused child state, including training
observations. Inspect `model.bindings()` and check each `__model.*` buffer
locally with `await model.readBufferAsync(name)`. If you find unexpected
data, rebuild the parent from its original callable with 0.8.2 or later and verify
the new bundle. Resaving the old bundle preserves its named state.

Use static shapes or bounded inputs with matching bounds and shared
dimension identities. Named state has fixed shapes. Pass state explicitly
as inputs and outputs. Child graphs with internal writes, integer
controls or input checks cannot be embedded.

### Stateful calls and controls

An inference step can take a named integer control, such as the current
iteration, alongside its Tensor inputs. Declare the integer variables in
the Model's `controls` object and pass their values in the call options,
as in `model.call(name, inputs, {controls: {iteration: i}})`.

- An entrypoint inherits the shared controls unless you give it its own
  `controls` object. Use `controls: {}` to inherit none.
- Each entrypoint must use every control it declares or inherits in its graph.
- Pass training data as Tensor inputs. Model construction rejects an
  entrypoint that combines controls with a loss.

For a `step` that updates state without Tensor inputs, use
`await model.callAsync('step', {}, {controls: {iteration: i}, readback: false})`.
The call returns `{}` so the loop can advance without copying outputs back
on every iteration. Use `await model.readBufferAsync(name)` when you need a snapshot.
See the [Graph schema](https://github.com/polygrad/polygrad#connect-nodes-and-state)
for declaring fixed-shape state and writes in `models.GraphAsync`.

More runnable scripts are in [JavaScript examples](https://github.com/polygrad/polygrad/tree/main/js/examples).

## Devices and runtimes

The **core** runs Polygrad itself. Node can load a native addon or Wasm.
The browser uses Wasm. The **device** runs the tensor calculations. A
browser can run them on the CPU or send them to WebGPU.

The examples so far either use the default runtime or create one for a
specific task. To choose a core explicitly in Node, create a runtime and
use its constructors.

```js
const polygrad = require('polygrad')

const pg = polygrad.create({ core: 'wasm' })
const y = new pg.Tensor([1, 2, 3]).mul(2).add(1)
console.log(y.toArray())
pg.dispose()
```

### Startup and execution

The default JavaScript API is sync-first. `polygrad.create(...)` returns a
`PolyRuntime` immediately or throws. Tensor construction and graph construction
are synchronous too.

In Node, importing `polygrad` as an ES module initializes the default runtime
for named exports such as `Tensor`. This can load the native addon before you
choose a core. To run Wasm without loading the addon, import `createAsync`
from `polygrad/async` and pass `{ core: 'wasm' }`. In Node this entry
also exports `TRAINING`, `Context` and `ContextAsync` without initializing
the default runtime at import. Use the controls on `pg` for a runtime
you created yourself.

Choose the async entry when your browser limits synchronous Wasm
initialization or you load the module over the network. Await startup
before using the runtime's Tensor constructor.

```js
const { createAsync } = require('polygrad/async')

async function main() {
  const pg = await createAsync({ core: 'wasm' })
  try {
    console.log(new pg.Tensor([1, 2, 3]).mul(2).toArray())
  } finally {
    await pg.dispose()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

#### Which calls need await?

| Work | Sync API | Async API |
|---|---|---|
| Create normal Node/browser runtime | `polygrad.create(opts)` | not needed |
| Create through async WASM loader | throws with guidance | `createAsync(opts)` from `polygrad/async` |
| Construct tensors and graph ops | `new Tensor(...)`, `x.mul(2)` | not needed |
| CPU/native/WASM realize/readback | `x.realize()`, `x.toArray()` | `realizeAsync()` / `toArrayAsync()` also work |
| WebGPU realize/readback | throws `PolyAsyncRequired` | `await x.realizeAsync()`, `await x.toArrayAsync()` |

```js
const polygrad = require('polygrad')

const pg = polygrad.create({ core: 'wasm' })
console.log(pg.core, pg.device)
pg.dispose()
```

#### Which core will load?

| Environment | `core: "auto"` | `core: "native"` | `core: "wasm"` |
|---|---|---|---|
| Node with native addon and CPU compiler | native | native | wasm |
| Linux with native addon and no CPU compiler | wasm for the default CPU device | native | wasm |
| Node without native addon | wasm | error | wasm |
| Browser | wasm | error | wasm |

On Linux, automatic CPU selection checks for the executable named by `CC`
or searches for Clang and GCC on `PATH`. Node remembers a matching absolute
path while the compiler settings stay the same. If compilation later fails,
the operation reports the error.
You can select `device: 'x86'` or `device: 'interp'` with the native addon
without a C compiler.

### Lifetime and workers

Call `await pg.dispose()` when an application or long-running script is done with
an explicit runtime. Disposal waits for pending asynchronous work, including
checkpoint reads on CPU. If disposal begins during a program or checkpoint
import, the import rejects and releases any unpublished Model. An idle CPU
runtime still disposes synchronously.

Wasm runtimes made with `create()` share a module. Asyncify can suspend only
one C stack in that module at a time. You can start WebGPU reads on two
runtimes together with `Promise.all()`. Their device calls run in turn.
While a peer has a pending Wasm device call, synchronous operations that
require an idle runtime, including `stats()`, `collect()`, `clearCaches()`,
`clearScheduleCache()` and `model.lastError()`, throw. Await the pending
work before calling them. Disposing one runtime leaves its peers usable.
Use `createAsync()` for independent Wasm instances and queues.

`tensor.dispose()` rejects new Tensor operations immediately. Use
`await tensor.dispose()` to wait for already-started async calls and cleanup.
Repeated disposal waits for the same completion.

Native `model.place('CPU:1')` and `setDeviceMap(...)` accept the same exact CPU
identities. Wasm maps plain `CPU` to `WASM`, but rejects CPU
ordinals. Unsupported accelerator ordinals also raise an error. On WebGPU use
`await model.placeAsync(device)`.

Node workers can each create their own CPU/INTERP/CUDA runtime (or Wasm
instance). Dispose it before the worker exits, and do not transfer native
handles between workers. Concurrent CUDA worker startup and teardown are
covered by the native CUDA worker check (`test-js-native-cuda`). The Linux
native addon remains loaded until process exit so
worker teardown cannot unload code still needed by compiler thread-local cleanup.

### Runtime inspection

```js
const polygrad = require('polygrad')

console.log(polygrad.stats())
polygrad.getDefaultRuntime().resetCounters()
console.log(polygrad.canRun({ op: 'add', shape: [1024] }))
```

`stats().coreStats` includes `globalOps`, `globalMem`, `timeSumS`,
`kernelCount`, and live `memUsed`. `resetCounters()` clears execution totals
without clearing live allocation accounting.

`canRun(...)` is conservative. For some compound op/shape queries it throws
when support cannot be proven statically.

### Kernel selection

Wasm matmuls use strict no-pack UOp kernels by default for supported fixed FP32
shapes. `create({ kernels: false })` disables selection. Generic optimization and
rendering handle all other operations. CPU and WebGPU providers remain opt-in
with `kernels: true`. `POLY_KERNELS=0` disables selection through the environment.
Wasm rounds each multiply and add separately. Its striped reduction order
can change rounding when terms nearly cancel.

### WebGPU memory and submission

`runtime.caps.limits` reports the active WebGPU device's `maxBufferSize` and
`maxStorageBufferBindingSize` in bytes, or `null` when unavailable. Each read
returns a snapshot. These per-buffer limits do not report available GPU memory.
Applications still need their own total allocation budget.

### Runtime options

| Option | Accepted values |
| --- | --- |
| `core` | `auto`, `native` or `wasm` |
| `device` | `auto`, `cpu`, `cuda`, `hip`, `x86`, `interp`, `wasm` or `webgpu`, depending on the core and local device support |
| `webgpuSubmissionPolicy` | `batched-reuse` (default) or `separate-fresh` on WebGPU |

The default WebGPU policy batches dispatches and reuses small readback
buffers. With `separate-fresh`, WebGPU submits each dispatch separately
and allocates and destroys staging storage for each readback. Both
policies have the same validation, error handling and async disposal rules.

```js
const { createAsync } = require('polygrad/async')

createAsync({
  core: 'wasm', device: 'webgpu', webgpuSubmissionPolicy: 'separate-fresh'
}).then(async pg => {
  try { console.log(pg.caps.webgpuSubmissionPolicy) }
  finally { await pg.dispose() }
}).catch(error => {
  console.error(error)
  process.exitCode = 1
})
```

Choose this policy when measurements of your workload and browser favor it.
Earlier Chrome measurements favored separate submissions with fresh staging for
batched MLP readback, but favored batching and reuse for Qwen FFNs. Neither policy
guarantees lower latency across workloads or browsers. The option does not change
shaders or remove browser synchronization waits.

The policy is fixed at construction. Synchronous runtimes share a Wasm module
and must use the same policy. Conflicting policies throw before context creation.
Use `createAsync()` for independent runtimes with different policies.

### Environment variables

```bash
POLY_CORE=wasm node app.js
POLY_DEV=cuda node app.js
```

In Node, an explicit `device` option takes precedence over `POLY_DEV`,
then `DEV`, then the platform default. `POLY_DEVICE` has no effect.
In browsers, pass the device in the runtime options.

Device names are case-insensitive. The native core supports `cpu`, `cuda`,
`hip`, `x86` and `interp`. The Wasm core supports `wasm`, `interp` and, in
compatible browsers, `webgpu`. Requesting multiple devices or an unsupported
device number raises an error.

For native CUDA, use **NVRTC 12.8 or newer**. Versions 12.0, 12.2 and 12.5
can produce incorrect results when comparing a sum near the signed int32
or int64 limits. Versions 12.6 and 12.7 are untested.

To check the loaded compiler version and path, set `POLY_DEBUG=1` before
starting Node and look at the CUDA startup messages. To select a different
version, put the directory containing NVRTC and its matching `libnvrtc-builtins`
first in `LD_LIBRARY_PATH` before restarting Node. `CUDA_PATH` selects headers only.

Wasm copies Node's `process.env` before C initialization. In browsers, provide
compiler settings explicitly. Node Wasm accepts the same map as overrides.

```js
const { createAsync } = require('polygrad/async')

async function main() {
  const pg = await createAsync({
    core: 'wasm', device: 'cpu',
    env: { REDUCEOP_SPLIT_THRESHOLD: '1024' }
  })
  await pg.dispose()
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

`env` maps C environment variable names to strings. Settings apply to
the entire Wasm module. Configure the synchronous bundle on the first
`create()` call. Later calls may only repeat keys and values supplied
at that point. A new key throws even if its value matches an inherited
setting.

Each `createAsync()` initializes a separate module. Changing `process.env`
after a module starts does not update it. In Node, explicit `env` requires
`core: 'wasm'`. Native runtimes use the process environment directly. Existing
explicit compiler controls such as `pg.beam` still override their environment
defaults. Unset settings retain their defaults.

Integer settings read by the shared C environment helper diagnose malformed or
out-of-range values and use their defaults. They do not throw. Existing Node
validation for `BEAM`, `NOOPT` and `BEAM_COMPARE` still rejects invalid values.

Choose kernel boundaries at runtime creation with `partition: 'base'`
(the default) or `partition: 'cost'` (experimental). Omitting the option
uses `POLY_PARTITION` when configured. For individual kernels, set
`pg.tune = 'heuristic'` for the default, `pg.tune = 'static'` for prediction
without search, or assign a budget from 1 to 8 to time alternatives.
Reads return 0, -1 or the budget. A positive `pg.beam` takes precedence.
Change `pg.tune` while idle, before compilation, and restore its previous
value when done. It is shared by runtimes using the same library or Wasm
module. Existing JIT captures keep their schedules.

Static prediction supports native Clang CPU kernels, CUDA and large WebGPU
row sums. Wasm supports timed tuning. On WebGPU timing requires
`timestamp-query` and a large reduction or matrix product. Measure startup
and replay separately, and check floating-point results when changing
reduction order. See [compiler tuning](https://github.com/polygrad/polygrad#compiler-tuning).

## Browser bundles

Bundlers should resolve the bare `polygrad` import to the browser bundle
through the package `browser` export condition. Node `require('polygrad')`
still resolves to the Node entry.

If a bundler or CDN resolver picks the Node entry by mistake, force the browser
entry with this browser-only import.

<!-- readme-test: browser -->
```js
import { create } from 'polygrad/browser'
```

For a local checkout or manual browser bundle, see
[building from source](https://github.com/polygrad/polygrad#building-from-source).

The build produces four files.

- `dist/polygrad.sync.js` for a sync browser global.
- `dist/polygrad.sync.mjs` for sync browser ESM.
- `dist/polygrad.async.js` for an explicit async-startup browser global.
- `dist/polygrad.async.mjs` for explicit async-startup browser ESM.

### Browser global

<!-- readme-test: browser -->
```html
<script src="./dist/polygrad.sync.js"></script>
<script>
  const y = new polygrad.Tensor([1, 2, 3]).mul(2)
  console.log(y.toArray())
  polygrad.disposeDefault()
</script>
```

### Local ESM with WebGPU

<!-- readme-test: browser -->
```html
<script type="module">
  import { create } from './dist/polygrad.sync.mjs'

  const pg = create({ core: 'wasm', device: 'webgpu' })
  const y = new pg.Tensor([1, 2, 3]).mul(2)
  console.log(await y.toArrayAsync())
  await pg.dispose()
</script>
```

### Asynchronous startup

<!-- readme-test: browser -->
```html
<script type="module">
  import { createAsync } from './dist/polygrad.async.mjs'

  const pg = await createAsync({ core: 'wasm' })
  const y = new pg.Tensor([1, 2, 3]).mul(2)
  console.log(y.toArray())
  pg.dispose()
</script>
```

## JIT and compile

Use `jit(fn)` for repeated work with changing values and the same input
shape, dtype and device. The wrapper executes the first call normally. The second call
captures the operations that produce the result. The third replays them.

<!-- readme-test: replay -->
```js
const { Tensor, jit } = require('polygrad')

const step = jit(x => x.add(1).realize())
try {
  console.log(Array.from(step(new Tensor([1, 2, 3])).toArray()))
  const second = step(new Tensor([4, 5, 6]))
  const saved = Array.from(second.toArray())
  const third = step(new Tensor([7, 8, 9]))
  console.log(saved, Array.from(third.toArray()))  // [5, 6, 7] [8, 9, 10]
  console.log(second === third)                    // true
} finally {
  step.dispose()
}
```

Replay rejects a change in training mode or scalar arguments before
running captured writes. Use separate JIT functions for training and
evaluation. Pass values that change between calls as Tensor inputs.

State updates such as BatchNorm statistics run on each call even when
the function returns only the loss. When a step clears a weight
gradient before reading it, replay publishes the final gradient, including
any clipping. Separate JIT functions can train the same weights this way.

A reset at the start of a step discards pending gradients from earlier
calls. With `zeroGrad()` at the end, a `backward()` between calls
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
reads it. Set `x.grad = null` to start a new accumulation. Use `reset()`
to recapture a step that needs different gradients.

`Tensor.replace` and `loadStateDict` invalidate captures that use the
replaced storage. If the previous weight is still a lazy expression,
the runtime resets all its captures because the compiler can fuse
the weight into a kernel. Assigning a new object to `model.weight`
bypasses this check. Reset the JIT after such a change or pass the
weight as an explicit input.

Replay writes into the Tensor returned by capture. Keep it alive while
you use the function. If you need a history, copy the values before
the next call. Here `saved` still holds the second result after replay.

`compile(fn, sampleInputs)` warms and captures immediately.

```js
const { Tensor, compile } = require('polygrad')

const compiled = compile(
  (x) => x.add(1).realize(),
  [new Tensor([1, 2, 3])]
)

const out = compiled.run([new Tensor([7, 8, 9])])
console.log(out.toArray())
console.log(compiled.stats())
compiled.dispose()
```

### Replay a state update on WebGPU

In a browser project, use `jitAsync` or `compileAsync`. The following
function adds its input to a running total and returns twice that total.
Read the values after the function finishes.

<!-- readme-test: browser-jit -->
```js
import { createAsync } from 'polygrad/async'

const pg = await createAsync({ core: 'wasm', device: 'webgpu' })
try {
  const cache = new pg.Tensor([0, 0, 0])
  await cache.realizeAsync()
  const step = pg.jitAsync(async x => {
    await cache.assign(cache.add(x)).realizeAsync()
    return cache.mul(2)
  })
  try {
    for (let i = 0; i < 3; i++) {
      const result = await step(new pg.Tensor([1, 2, 3]))
      const values = Array.from(await result.toArrayAsync())
      console.log(values, step.stats().captured, step.stats().replayCount)
    }
  } finally {
    await step.dispose()
  }
} finally {
  await pg.dispose()
}
```

| Call | Values | Captured | Replays |
| --- | --- | --- | ---: |
| First | `[2, 4, 6]` | false | 0 |
| Second | `[4, 8, 12]` | true | 0 |
| Third | `[6, 12, 18]` | true | 1 |

The increase on the third call shows that replay also updates the cache.
Keep the captured output alive through replay. Disposing it on the
second iteration makes the third read fail.

If a function returns an input or a view of it, replay uses the current
argument's storage. If an extension returns a separate retained handle to
an input, each replay gives the caller its own handle. Disposing that result
leaves the input and earlier handles usable.
Keep the keys and array structure of Tensor arguments
stable. Each Tensor must belong to the same runtime as the JIT function.
For gradients that need a tensor's contents before an in-place write, use an
out-of-place expression during JIT or Model capture.

### Capture rules

Runtime-bound JIT functions may take no Tensor arguments and update retained
state. Realize writes inside the function when it returns no Tensors. The same
contract applies to `jitAsync` and to `compile(update, [])` / `compileAsync`.

For asynchronous capture, keep the following order.

1. Wait for pending operations on the runtime, including readbacks and disposal.
2. Start intermediate realizations before the callback's first `await`,
   or return lazy Tensors. A realization started after yielding is rejected.
3. Read the result after the JIT call finishes. Keep other execution,
   Model calls and readback on that runtime outside the JIT call.

During the synchronous part of capture, Tensor reads from any runtime
are forbidden, including starting an asynchronous read. After an
`await`, independent runtimes can make progress. Keep values from their
host reads out of the computation. A captured JavaScript number stays
fixed on replay. Pass changing values as Tensor inputs instead.

Calls to the same JIT must run one at a time. `reset()` and `dispose()`
wait for a call in progress and preserve its result. Repeated disposal
returns the same completion.

### Reusing input buffers

The same compiled function can read new data from an existing buffer.
Here the first sum of squares is 14. After `copyFrom` writes the next three
values, the same call gives `16 + 25 + 36 = 77`.

<!-- readme-test: reuse-buffer -->
```js
const { Tensor, compile } = require('polygrad')

const x = new Tensor(new Float32Array([1, 2, 3])).realize()
const f = compile((x) => x.square().sum().realize(), [x])

console.log(f.run([x]).item())
x.copyFrom(new Float32Array([4, 5, 6]))
console.log(f.run([x]).item())
f.dispose()
```

### Reuse a function inside a graph

Use `pg.function(fn, options)` to make a Tensor calculation callable from
another graph. Like Python's `@function`, it records a `FUNCTION` node.
Keep `fn` synchronous and return a Tensor or a nonempty array of Tensors.
Read the values after the call, using async methods on WebGPU.

Polygrad captures the inputs before running `fn`. Arguments can include
nested Tensors and UOps. For a method, capture also includes the object's
Tensor state. If the function closes over a buffer, pass `allowImplicit: true`.
That option, `precompile` and `precompileBackward` default to false.
Custom `gradFxn` callbacks are unsupported.

## Linear algebra

### Fit the same line by least squares

Each row holds `[x, 1]`. Multiplying it by the slope and intercept gives
`a*x + b`. For a linear fit, `lstsq` solves for both coefficients directly.

<!-- readme-test: least-squares -->
```js
const { Tensor } = require('polygrad')
const A = new Tensor([[-2, 1], [-1, 1], [0, 1], [1, 1], [2, 1]], {dtype: 'float32'})
const y = new Tensor([-4, -1, 2, 5, 8], {dtype: 'float32'})
const coefficients = A.lstsq(y)
console.log(Array.from(coefficients.toArray()))
console.log(Array.from(A.dot(coefficients).toArray()))
```

Look for coefficients close to `[3, 2]` and the five original targets.
Try changing the middle target from 2 to 3. The slope stays at 3 and the
intercept increases to 2.2. The solver minimizes the sum of squared
errors when a line cannot pass through all the points.

### Solve a square system

```js
const { Tensor, linalg } = require('polygrad')

const A = new Tensor([[4.0, 2.0], [2.0, 5.0]], { dtype: 'float32' })
const b = new Tensor([1.0, 3.0], { dtype: 'float32' })
const x = linalg.solve(A, b)

console.log(x.toArray())
```

The solution is `[-0.0625, 0.625]`. Multiplying by `A` gives `[1, 3]`.

The functions in `linalg` call the corresponding Tensor methods.
`linalg.svd(A, false)` and `A.svd(false)` both return reduced factors.
`rt.linalg` accepts tensors from the same runtime.

`const [p, l, u] = linalg.lu(A)` uses partial pivoting and reconstructs
square or rectangular inputs with `p.matmul(l).matmul(u)`. For square
matrices, `det` returns the determinant and `slogdet` returns its sign and
log absolute value. Use `solve` and `inv` on nonsingular matrices. Singular
systems can produce nonfinite results. Avoid pivot ties for LU gradients.

### Rank, norms and cutoffs

If all five inputs were identical, many combinations of slope and
intercept would give the same predictions. The two columns would be
dependent, reducing the rank from two to one.

Use `svdvals` for descending singular values and `eigvalsh` for ascending
eigenvalues of real symmetric matrices. `matrixRank(A, {atol, rtol, hermitian})`
counts values strictly above `Math.max(atol, rtol * largest)` in int64.
The default relative cutoff is the larger matrix dimension times the
working precision's epsilon, or zero when a positive absolute cutoff is
given. Use `hermitian: true` for absolute eigenvalues from the lower triangle.

`vectorNorm(A, ord, dim, keepdim)` accepts one axis or a list of axes.
`norm(A)` computes one Euclidean norm over all elements.
`matrixNorm(A, 'fro', [-2, -1], false)` also accepts `'nuc'`, ±1, ±2 and
±Infinity. `cond(A)` defaults to the ratio of extreme singular values.
Orders other than ±2 require square inputs.

`x.pinv()` computes the Moore–Penrose inverse of each matrix. For a
minimum-norm least-squares solution, `x.lstsq(b)` applies the same
one-sided Jacobi factors directly. Both support tall, square and wide
inputs. The optional relative cutoff in `x.pinv(1e-4)` and
`x.lstsq(b, 1e-4)` must be a finite nonnegative number. Singular
values at or below the cutoff times the largest are discarded. The
default is `1e-5` for float32 and `1e-12` for float64. Avoid rank
changes when differentiating. Only the first derivative of the retained
subspace has been checked for these two methods.

For consistent rank diagnostics use `x.matrixRank({rtol: t, atol: 0})`
and pass the same relative cutoff to both solvers. Their defaults differ.

On WebGPU, [WGSL floating-point rules](https://www.w3.org/TR/WGSL/#floating-point-evaluation)
allow arithmetic to treat subnormal inputs as zero. For example, a system
scaled by 2^-149 can lose a nonzero float32 direction before the solver
can rescale it. If those values matter, rescale the matrix and right-hand
side together before uploading them or use the CPU backend.

### QR and triangular systems

Use `const [q, r] = x.qr()` for both factors or `const r = x.qr('r')` for R alone.

For matrices with large or tiny entries, use
`const [q, r] = x.qr({mode: 'reduced', stable: true})`. QR scales each
column before factorization and restores its scale in R. This option also
works with `'complete'` and `'r'`. Working precision is at least float32.
Floating outputs retain the input dtype. Use float32 inputs for values
below the normal float16 range on backends that emulate float16.
By default QR uses the unscaled Tinygrad graph.

`tensor.qr('r')` also accepts bounded row counts when every allowed row count
is at least the fixed column count. It returns a fixed square R. Leading batch
dimensions must be fixed. Dynamic Q and variable columns are unsupported.

Triangular solves support symbolic batch sizes and right-hand-side column
counts. The triangular matrix order must remain static.

### Singular values and eigenvectors

`const [u, s, vh] = x.svd(false)` returns reduced factors. The last two
axes are matrix dimensions, and `u.mul(s.unsqueeze(-2)).matmul(vh)`
reconstructs each input. The default `x.svd()` returns full bases.
Use small fixed shapes. Eager execution and Models reuse compiled
Householder and Jacobi steps, with a separate call for each iteration.

Use distinct, well-separated singular values when differentiating individual
singular vectors. At a repeated positive singular value the vectors can
rotate together. The polar factor `u.matmul(vh)` of a nonsingular matrix
still has a unique first derivative. Use `svdvals` when you only need
singular values to skip basis completion and its gradient calculations.

`x.newtonSchulz(5, [2, -1.5, 0.5])` divides each matrix by its Frobenius
norm plus `eps` (default `1e-7`) and applies an odd polynomial five times.
Coefficients are ordered by increasing odd degree. The alias
`x.newton_schulz` takes the same arguments.

`const [w, v] = x.eigh()` returns ascending eigenvalues and eigenvector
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

For numerical inputs, `pg.models.MLP`, `pg.models.NAM` and `pg.models.TabM`
accept `batch_size` in the model configuration. This sets the maximum
number of rows. The `batchSize` option in [`fit`](#minibatches) sets how
many rows to use for each training step.

#### Inspect a TabM prediction

TabM trains several predictors, called members. For regression it averages
their predictions. In this Node example, one member returns the input and
the other multiplies it by three.

<!-- readme-test: tabm -->
```js
const pg = require('polygrad')

const model = pg.models.TabM({ layers: [1, 1], n_ensemble: 2, batch_size: 32, loss: 'mse' })
try {
  model.writeBuffer('output.weight', new Float32Array([1, 3]))
  model.writeBuffer('output.bias', new Float32Array(2))
  const x = new Float32Array([1, 2])
  console.log(Array.from(model.call('members', {x}).members))  // [1, 3, 2, 6]
  console.log(Array.from(model.forward({x}).output))           // [2, 4]
} finally {
  model.dispose()
}
```

The raw predictions have shape `[batch, members, outputs]`. In the flat
array, the first pair belongs to the first row and averages to 2. The
second pair averages to 4.

On WebGPU, use the `Async` constructors and methods. For example,
`(await model.callAsync('members', {x})).members` reads the member predictions.

For `loss: 'cross_entropy'`, supply one-hot rows or class probabilities.
Convert integer class IDs before training. TabM returns the logarithm of
the mean class probabilities in `output`. Apply softmax to get probabilities.

#### Configure TabM

`dropout` defaults to zero and applies only during training. Each batch
advances the seeded random state, which the Model saves in its bundle.

For numerical embeddings, `layers[0]` counts the raw features. Set
`num_embeddings` to one of the following objects.

- `{type: 'linear_relu', d_embedding: 16}` learns 16 projections per
  feature and applies ReLU.
- `{type: 'piecewise_linear', d_embedding: 16, bins: edges}` adds a learned
  projection of the bin encoding to a linear term (version B). Set
  `activation: true` to apply ReLU to the bin term before addition.
  The default is `false`.

Fit strictly increasing bin edges for each numerical feature on the
training data. Encode categorical features before passing them to TabM.

#### Predict quantiles

For quantile regression, set `loss: 'pinball'`, `quantiles: [0.1, 0.5, 0.9]`
and three output units (the last `layers` entry, or NAM's `n_outputs`). Targets
have shape `[batch, 1]`. Levels must be strictly increasing and between zero
and one. The loss averages samples, levels and (for TabM) members. It does not
constrain quantile crossing or perform calibration.

### ONNX import

`pg.Model.fromONNX(modelBytes, { dimensions: { batch: 2 } })` imports a supported
ONNX graph as an ordinary inference Model. Omit `dimensions` for fixed shapes.
Pass inputs by their ONNX names to `model.forward(inputs)` or, on WebGPU,
`await model.forwardAsync(inputs)`. Outputs retain their ONNX names.

For external weights, pass `externalData: { 'weights.bin': weightBytes }`.
The loader does not fetch files. Initializers are copied into frozen state.
Placement and bundle save/load work as for other Models. Training objectives
and Transformer generation methods are not inferred. See the
[ONNX import reference](https://github.com/polygrad/polygrad#onnx-import).
Constant-terminated loops with fixed-shape carried values are unrolled during
import. Runtime-dependent loops and scan outputs are rejected.

### Pretrained and configured models

Choose an importer by the checkpoint format. A Hugging Face model
usually has a configuration file and one or more weight files. A GGUF
file carries the model metadata and weights together.

`pg.models.list()` reports construction and checkpoint capabilities. See
[supported models](https://github.com/polygrad/polygrad#supported-models).
Calling `pg.models.Qwen3(...)` reports that it is import-only and points to
`pg.Model.fromGGUF(...)`. It does not construct an uninitialized model.

For C-built model types and `models.Sequential` / `models.Graph`, see
[shared JSON reference](https://github.com/polygrad/polygrad#configuration-driven-models).
Their configurations support typed inputs, one bounded leading batch dimension,
and shared embedding, normalization, RoPE and attention components. For example,
`{dtype:'int32',shape:[{name:'batch',min:1,max:32},16]}` declares token batches of
1 to 32 rows. Pass `Int32Array` token data. The signature determines its batch size.

`models.GPT2` and `models.Llama` construct checkpoint-required models. Load
weights or explicitly write every parameter before calling or exporting them.
Partial writes do not initialize a parameter. Explicitly written zeros do.

### Hugging Face checkpoints

Load HF config and weight bytes with `pg.Model.fromHF(configBytes, weightFiles)`.

`weightFiles` accepts safetensors or restricted PyTorch ZIP state dictionaries
(`.bin`/`.pt`), through the same C reader on Node and Wasm. The reader never
executes Python code. It supports ordinary tensor dictionaries, storage offsets
and nonnegative strides. It rejects pickled model objects, custom classes,
compressed entries and legacy non-ZIP files. See the
[checkpoint limits](https://github.com/polygrad/polygrad/blob/main/py/README.md#hugging-face-checkpoints).
`fromHF` takes complete file bytes. Use `fromHFAsync` below for range loading.
Neither method adds model architectures or tokenizers.

#### Select files before downloading

Use `pg.Model.planHF(filenames)` to select files before fetching weights.
`filenames` is the repository's list of relative paths. The result contains
`format`, `index` and `files`. When `index` is non-null and `files` is empty,
fetch that index and call `pg.Model.planHF(filenames, indexJSON)` again.

Use one pinned repository revision for the listing and all downloads.
The shared C planner prefers `model.safetensors` over `pytorch_model.bin`, with
each format's single file taking precedence over its `.index.json`. It rejects
missing shards and unsafe paths. It never collects arbitrary `.safetensors`
variants. Planning does not validate the weight contents. Import does that.

#### Stream safetensors

For safetensors, fetch `config.json` and pass the selected file URLs to
`await pg.Model.fromHFAsync(configBytes, urls, {maxBatch, maxSeqLen})`.
This uploads one tensor at a time instead of allocating the entire checkpoint.

URLs must support HTTP ranges with a CORS-exposed `Content-Range`. Use a pinned
revision. Sources may also be `Blob`s or immutable `{size, read(offset, length)}`
readers returning bytes. Pass an `AbortSignal` as `signal` to cancel an import.
If the runtime is disposed during a read, disposal waits for import cleanup and
the import rejects. Abort the read first if you need to cancel pending I/O.

Staging is bounded by the largest tensor, with additional scratch for conversion
or tied-weight checks. It does not remove device-memory limits.
For PyTorch ZIP files, fetch the selected files and pass their bytes to `fromHF`.

### Tokenization

`Tokenizer.fromGGUF` reads supported vocabulary-ranked BPE metadata.
`pg.Tokenizer.fromJSON(jsonBytes)` loads validated byte-level BPE with explicit
merge rules, GPT-2 ByteLevel or the recognized Qwen/Llama split patterns, and
literal added tokens using one matching phase (a common `normalized` flag,
without `single_word`, `lstrip` or `rstrip`). Unsupported pipeline stages fail
with a specific error.
JSON does not infer BOS/EOS roles, insert special tokens, pad or truncate.
Decode retains special tokens.
Encoding accepts embedded NUL, and decoding preserves both NUL and leading U+FEFF.

`pg.Tokenizer.fromJSON(jsonBytes, {strict:false})` additionally permits a
declared NFC normalizer to be skipped, with a console warning at load time.
This can change token IDs for decomposed text, including Qwen inputs.

Pass `{strict:false, onWarning(diagnostic) { /* inspect or report */ }}` to
receive the owned warning record instead. Its `code` is
`TOKENIZER_NORMALIZATION_SKIPPED`. Strict failures throw an Error with `code`
and `diagnostic`. A throwing warning handler frees the unpublished tokenizer
and preserves the handler's exception. Warning delivery is independent of debug
verbosity.
No other unsupported stage is ignored. CLIP pipelines, WordPiece and Unigram
still require an external tokenizer, such as Hugging Face tokenizers.
It is not a Polygrad dependency.

### Whisper speech recognition

Whisper HF imports expose `encode(input_features)` followed by `prefill(tokens_prefill)`
or `decode(tokens_decode)`, called through `await model.callAsync(...)`. Features
are batch-one FP32 log-mels `[1, num_mel_bins, 2*max_source_positions]`. Tokens
are `Int32Array`. Pass `{controls:{start_pos: position}}` to decoder calls.
`maxSeqLen` sets the maximum prefill chunk. `decode_sample` takes `tokens_decode`
and `sampling.temperature` and returns `sampling.decode_token`, sampling on-device.
Use `await model.resetTransientAsync()` and encode again for a new recording.
Saved models load with empty caches. Audio preprocessing, tokenization and
transcription policy (language/task tokens, suppression and timestamp rules)
belong to the application.

### Qwen3.5 text

`Qwen35Text` imports a `qwen3_5_text` configuration and text-backbone weights
through `pg.Model.fromHF`. Call `forwardAsync` with `Int32Array` inputs
`input_ids`, `attention_mask` and `position_ids`, each containing
`maxBatch * maxSeqLen` values. It returns float32 `last_hidden_state`.
F32/F16/BF16 weight storage is preserved, including BF16 emulation on WebGPU.

Only full attention obeys `is_causal`. Linear attention stays causal. With
`cache_capacity` in a causal configuration, use
`await model.callAsync('prefill', {tokens_prefill: ids}, {controls: {start_pos: offset}})`
or `decode` with `tokens_decode` for one token. These return `hidden_prefill` or
`hidden_decode`. Prefill takes `maxSeqLen` tokens. Supply consecutive offsets.
`resetTransientAsync()` clears the caches, and saved models load with empty
caches. Use the language model configuration below for logits.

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

With caches, `prefill_image` takes the
same inputs except `attention_mask`, requires an unpadded prompt, and returns
`logits_prefill_image` (`[batch, vocabulary]`) or `hidden_prefill_image`.
Follow it with `decode`/`decode_sample` at `start_pos=maxSeqLen`. Rotary offsets
are retained internally. Reset caches before a new prompt. Tokenization, image
processing and multimodal position IDs remain the caller's responsibility.
Use the checkpoint's `generation_config.json` for stopping tokens. Nested text
configuration defaults can differ.

[Late token embeddings](https://github.com/polygrad/polygrad/blob/main/js/examples/late_embeddings.js) composes a backbone, a
checkpoint projection and normalization through the public Model API, with a
document-only token mask. The same recipe supports Perplexity's late-embedding
checkpoint. Use its original tokenizer, prompts and skip-token IDs. The importer
does not automatically interpret Sentence Transformers pipeline metadata.
Use `Model.fromHFAsync` with safetensors URLs to avoid whole-file allocations.
Available device memory and the largest individual tensor still limit model size.

### Qwen3 and GGUF weights

For cached Qwen3 generation, use `pg.models.Transformer.fromGGUF(bytes,
{cacheCapacity:4096, prefillChunkSize:64})`. The loader validates the generation
contract. `pg.Model.fromGGUF` accepts the same cache options but stays generic.

Qwen3 GGUF imports take only `x` (`Int32Array`) and return a mapping.
Read the result with `(await model.forwardAsync({ x: tokenIds })).output`. Rotary tables are
Model-owned state, included in saved bundles. Older bundles retain their
original signatures. Inspect them with `model.entrypoints()`.

### Llama and cached generation

For batch-one FP32 Llama decoding, set `cache_capacity` and `prefill_chunk_size`
in the configuration. The factory returns a `pg.models.Transformer` subclass.
After loading weights, `appendTokens(new Int32Array(ids))`
returns last-token logits. Use `await appendTokensAsync(...)` on WebGPU.
C handles variable-width chunks up to `prefill_chunk_size` and checks capacity
before writing the cache.

`decodePosition` reports the committed count. `reset()` (or awaited `resetAsync()`)
starts a new conversation without changing weights or rewinding sampling.
Bundles preserve RNG state but load with empty KV caches. Reset after execution
failure, cache-writing direct calls, weight writes or placement during a conversation.
Read-only calls and rejected inputs preserve the conversation. Read `decodePosition` only
after pending operations finish.

Use `pg.models.Transformer.load(bundle)` to restore generation methods.
`pg.Model.load(bundle)` stays generic. Iterate tokens with
`for await (const token of model.generate(ids, {temperature:0, maxTokens:32}))`.
Sampling runs in C. `ids` is an `Int32Array`. `prefillTokensAsync(ids)` reuses a
matching prompt prefix. `rewind(position)` discards a suffix without clearing storage.
Load or adopt only trusted Transformer bundles. Bounds checks cannot verify
the causal, append-only cache semantics required by prefix reuse and rewind.

### Vision models

`pg.models.CLIP`, `ViT`, `DINOv2` and `DINOv3` use the same C builders as Python.
Load HF weights with `pg.Model.fromHF`, or a Python-saved bundle with
`pg.Model.load(bytes)`. Configuration-only models require weights before
execution or saving. WebGPU construction uses the `Async` factory variants.

| Model | Inputs | Forward outputs |
| --- | --- | --- |
| CLIP | `pixel_values`, `input_ids` | `image_embeds`, `text_embeds`, `logits_per_image`, `logits_per_text` |
| ViT | `pixel_values` | `last_hidden_state`, `pooler_output` (tanh pooler) |
| DINOv2 / DINOv3 | `pixel_values` | `last_hidden_state`, `pooler_output` (CLS token) |

Use `await model.forwardAsync(inputs)` on WebGPU. Images are preprocessed
`Float32Array` values in NCHW order at the checkpoint's fixed square resolution.
Decoding, resizing and normalization are not part of the Model. CLIP tokens are
right-padded `Int32Array` values containing EOS. Its `encode_image`/`encode_text`
entrypoints return normalized embeddings from one modality. Both use the same
configured batch size.
Normalization clamps the L2 norm to at least `1e-12`. Zero projections return
zero embeddings rather than NaNs.

Use HF `CLIPModel`, `ViTModel`, `Dinov2Model` or `DINOv3ViTModel` checkpoints
for unmasked inference at a fixed resolution. The loader excludes classification
heads, DINOv2-with-registers and DINOv3 ConvNeXt. Apply training augmentations
outside the Model.

DINOv2's optional `input_image_size` config selects a fixed input
resolution and bicubically interpolates checkpoint positions. Keep `image_size`
at the checkpoint resolution. DINOv3 includes register tokens and patch-only 2D RoPE.
The full hidden-state output includes prefix tokens. DINOv2 SwiGLU and DINOv3
gated MLP are supported. Use the JSON tags `clip`, `vit`, `dinov2` and `dinov3_vit`.

### EmbeddingGemma 2

Use `sentence_embedding` for one normalized vector per input and
`last_hidden_state` for token representations.

`pg.models.EmbeddingGemma2Text` accepts a resolved HF text config. Use the
`EmbeddingGemma2TextAsync` constructor on WebGPU. Import weights through
`pg.Model.fromHF(configBytes, weightFiles, {maxBatch, maxSeqLen})`, where
`weightFiles` contains the bytes of each safetensors file. Loading is
synchronous, including on WebGPU. Execution and readback require async calls.
For the full `embedding_gemma2` checkpoint, set `modalities: ['text']` before encoding the
config for text-only inference. Tower configs can stay intact. Omitting
`modalities` includes every configured tower.

`await model.forwardAsync({input_ids, attention_mask})` takes fixed-shape
`Int32Array` values (mask 1 for tokens, 0 for padding). It returns projected
`last_hidden_state` and normalized `sentence_embedding`, both float32. Left and
right padding work. Use the official HF tokenizer separately. Polygrad's
byte-BPE tokenizer does not implement this tokenizer. After truncating an
embedding, L2-normalize it again. Python-saved bundles use the same model graph.

#### Images

For image inference, select `modalities: ['text', 'image']` and set
`image_num_patches` to the HF processor's patch capacity.
Pass its flattened `pixel_values` (`Float32Array`, shape
`[batch, patches, 3*patch_size*patch_size]`) and `image_position_ids`
(`Int32Array`, shape `[batch, patches, 2]`) to `forwardAsync` as well.

Use one nonempty image per batch item, `(-1,-1)` for padded patch positions,
and matching image-token slots generated by the processor. Mismatches are rejected
before inference, including after Model save/load. Token IDs and patch positions
must be host typed arrays. Additional outputs are padded `image_hidden_states` and
`image_attention_mask`.
This model takes unnormalized patches with `(x,y)` positions. The vision
models above use normalized NCHW images.

#### Audio

For audio, select `modalities: ['text', 'audio']` and set `audio_seq_len` to the processor's
feature-frame count. Pass `input_features` (`Float32Array`, shape
`[batch, frames, features]`) and a 0/1 `input_features_mask` (`Int32Array`, shape
`[batch, frames]`), with matching audio-token slots in `input_ids`. Mismatches are
rejected before inference. Token IDs and feature masks must be host typed arrays,
not Tensors. Outputs include padded `audio_hidden_states` and
`audio_attention_mask`. Video and clipped vision projections are not supported.
Preprocessing/tokenization stays in the application, using the official HF
processor and tokenizer.
Set `output_hidden_states: true` to expose per-layer text/image/audio hidden states.

## Package integration

If you're writing a library, accept the caller's runtime so your code can
use Tensors the caller already owns. The function below builds a small
layer that adds adjacent pairs. Each column of its weight matrix selects
the two numbers to add.

<!-- readme-test: package -->
```js
const polygrad = require('polygrad')

function createPairSums(pg) {
  const w = new pg.Tensor([[1, 0], [1, 0], [0, 1], [0, 1]], { dtype: 'float32' }).realize()
  const sample = pg.Tensor.empty([1, 4])
  const predict = pg.compile((x) => x.dot(w).realize(), [sample])
  sample.dispose()

  return {
    predict: (x) => predict.run([x]),
    dispose: () => { predict.dispose(); w.dispose() }
  }
}

const pg = polygrad.create({ core: 'wasm' })
try {
  const model = createPairSums(pg)
  const x = new pg.Tensor([[1, 2, 3, 4]], { dtype: 'float32' })
  const y = model.predict(x)
  console.log(y.tolist())  // [[3, 7]]
  model.dispose()
  y.dispose()
  x.dispose()
} finally {
  pg.dispose()
}
```

The library releases its weights and compiled function in `model.dispose()`.
The caller releases the input, prediction and runtime. If you call
`predict` repeatedly, [copy any result you need to keep](#jit-and-compile)
before the next call.

## Custom kernels

`Tensor.customKernel(...)` mirrors tinygrad's alpha custom-kernel shape. The
kernel function receives placeholder UOps and returns a `SINK` body. Polygrad
wraps the body in `CALL`, returns `AFTER(...)` tensors, and keeps execution in
the normal schedule and runtime caches.

```js
const { Tensor, uop } = require('polygrad')

function addKernel(out, a, b) {
  out = out.flatten(); a = a.flatten(); b = b.flatten()
  const i = uop.range(out.numel(), 0)
  return out.index(i).store(a.index(i).add(b.index(i))).end(i).sink(
    new uop.KernelInfo('custom_add_4')
  )
}

const out = Tensor.empty([4], { dtype: 'float32' })
const y = out.customKernel(
  new Tensor([1, 2, 3, 4], { dtype: 'float32' }),
  new Tensor([10, 20, 30, 40], { dtype: 'float32' }),
  addKernel
)[0]
console.log(y.toArray()) // [11, 22, 33, 44]
```

`KernelInfo` is required to mark the executable kernel boundary. Without it,
the body can leave the output unchanged, as in pinned tinygrad. Match each
stored value's dtype to its destination, using an explicit UOp `cast` when
needed. Current C and Wasm renderers reject mismatched vector stores with
`vector STORE dtype mismatch; cast the value to the destination dtype`.
Scalar C stores can convert numerically, but that is not a portable kernel
contract. INTERP follows Tinygrad's Python memoryview conversion rules. Cast
explicitly on every backend.

An empty option list (`opts_to_apply: []`) disables automatic scheduling choices while
keeping compiler simplification enabled. Bound scalar arguments can supply loop
limits through `UOp.range`. Buffer arguments keep their own storage slots.

Folding a value such as `x.mul(0)` or `x.mod(1)` can
discard writes reachable only through that value's `AFTER` dependencies. Keep
required writes in the returned kernel body, for example
`resultStore.sink(write, new uop.KernelInfo())`. This preserves the write when the
value disappears. Sibling `SINK` dependencies do not specify ordering. Keep
`AFTER` dependencies on reads that must follow a write. Tinygrad's attempted
general fix was [removed upstream](https://github.com/tinygrad/tinygrad/pull/19321).

## C-authored graphs

Load extensions only from sources you trust. Native code runs in your
process. Check that the SDK supports the C signatures you need. Native
integration has been tested on Linux and Wasm and WebGPU in Chromium.

`pg.loadExtension(source)` attaches a C author to the current
runtime. Pass a generated Node addon in native mode. Pass Wasm bytes or a compiled
`WebAssembly.Module` in Wasm mode. The author calls existing `poly_tensor_*`
functions. Polygrad owns symbol resolution, array copying and Tensor adoption.
No second Polygrad core or execution path is involved.

From the checkout root, run `make build/extension/native.node` to build the
supplied Gaussian-density author. Its mode `0` returns a log density and gradient.

<!-- readme-test: extension -->
```js
const polygrad = require('polygrad')
const path = require('node:path')

;(async () => {
  const pg = await polygrad.create({core: 'native', device: 'cpu', logical: 'always'})
  try {
    const x = new pg.Tensor(new Float32Array([1, 2, 3]))
    const author = await pg.loadExtension(require(path.resolve('build/extension/native.node')))
    try {
      const [logp, gradient] = author.build([x, x, x], [0])
      author.dispose() // Returned Tensors remain valid.
      try {
        if (logp.item() !== -7 || String(gradient.toArray()) !== '-1,-2,-3')
          throw new Error('Unexpected density or gradient')
      } finally { logp.dispose(); gradient.dispose() }
    } finally { author.dispose(); x.dispose() }
  } finally { await pg.dispose() }
})().catch(error => { console.error(error); process.exitCode = 1 })
```

The npm package includes `sdk/`, with public headers, generator and native
adapter. Authoring requires Python, Clang and a C compiler (Emscripten for Wasm).
Ordinary package installation does not require these SDK tools. No checkout is
needed. This command generates an adapter for one input and one output.

```bash
SDK="$(node -p "require('path').join(require('path').dirname(require.resolve('polygrad/package.json')), 'sdk')")"
python "$SDK/extension_bindings.py" --source author.c --entry build_graph --inputs 1 --outputs 1 --output build/author
```

Compile `author.c` and `build/author/extension.c` with `-O2 -I"$SDK/include"`.
Native Node builds also need Node headers and `-DPOLY_EXTENSION_NAPI`.
For Wasm, export `poly_extension_build`, `poly_extension_manifest`,
`poly_extension_abi`, `malloc` and `free`. Leave the `poly_*` imports unresolved
for the runtime to bind. New authors use an independent construction ABI plus
required-import checks. Legacy authors retain exact core-ABI matching.

The public headers and pointer annotations determine signatures and Wasm copies.
Unsupported imports and ABI mismatches cause an error. Construction requires an idle
runtime. The author borrows inputs, returns owned references and cleans up its
intermediates/capture scopes on failure. Wasm handles refer to Polygrad memory. Treat them
as opaque and let Polygrad manage that memory.

Use `await pg.Model.fromTensors(spec)` to turn the returned Tensors into a
Model for execution, training and saving. This call is asynchronous on
every backend. The SDK exposes `poly_tensor_qr_ex`.
R-only authors may pass `NULL` for Q.

### Extension method arguments

Stateful authors add `--methods methods.json`. The method declarations determine
imports and signatures, while JSON specifies pointer ownership. The example
in the installed `sdk/examples/` directory covers objects, strings and Tensors.
Compile generated `methods.c` instead of the original source, with `extension.c`.
Wasm also exports `poly_extension_invoke` and `poly_extension_release`.
Call `author.methods.<name>(...)`. Context arguments are supplied automatically.

Call `dispose()` on consumer objects. Borrowed strings last
for the call and returned strings are copied. Authors retain saved Tensor roots
and clean up partial failures.

Method manifests require construction contract 2. Stateless authors use 1.
Await disposal on WebGPU. Objects close in reverse creation order, and runtime
disposal closes extensions before Models/Tensors. GC cleanup uses the same
deferred queue but is not a substitute for explicit disposal.

Numeric pointers support borrowed typed spans. For
`int copy(const float *source, float *destination, int count)`, annotate `source`
with `{"span": {"length": "count", "direction": "in"}}` and `destination` with
the same length and direction `"out"`. Use `"inout"` for mutable inputs. Pass
matching typed arrays and an element count. Supported C types are `float`,
`double` and fixed-width signed/unsigned 8/16/32/64-bit integers. Int64/uint64
use BigInt typed arrays without conversion through JavaScript numbers.

Buffers must be attached, fixed ArrayBuffers. Shared/resizable buffers and
runtime heap views are unsupported. Writable spans cannot overlap any other
span, and each span is limited to 2,147,483,647 bytes. Native calls borrow array
storage. Wasm copies through the author's heap and refreshes views after growth.
Pointers last only for the synchronous call. Mutations made before an author
error remain visible in both transports. The caller retains array ownership.

Extension construction and method calls may run on the initial synchronous stack
of an async JIT callback. During capture, calls after `await` remain rejected.

A `PolyModel *` argument annotated `{"model": "borrowed"}` accepts a live Model
from this runtime for one synchronous invocation. The author must not retain or
free it. Native authors can use the public Model call/read and signature queries
through the resolver, without frontend callbacks in their evaluation loop.
Native-only pointer/record imports reject on Wasm before instantiation. Browser
execution still uses its asynchronous frontend contract. Public record layouts
and ownership are part of the extension ABI. Callers serialize the context.

## API overview

Use the [Tensor examples](#working-with-tensors) for array shapes,
[linear algebra](#linear-algebra) for return values and gradient limits,
and [JIT](#jit-and-compile) for buffer lifetimes.

| Area | Main APIs |
|---|---|
| [Runtime](#devices-and-runtimes) | `create`, `createAsync`, `disposeDefault`, `stats`, `canRun` |
| [Models](#models) | `Model`, `fromCallable`, `fromTensors`, `fit`, `forward`, `save`, `load`, `summary`, `dispose` and `models` factories |
| [Tensor creation](#working-with-tensors) | `new Tensor(data)`, `zeros`, `ones`, `full`, `rand`, `randn`, `eye`, `arange`, `empty` |
| [Tensor math](#math-and-indexing) | `add`, `sub`, `mul`, `div`, `exp`, `log`, `sqrt`, `relu`, `gelu`, `silu`, `softmax` |
| Reductions | `sum`, `mean`, `max`, `argmax`, `sort`, `argsort`, `topk`, `var`, `std` |
| Sampling | `logits.sampleLogits({temperature: 1, topK: 0, keepdim: false})` returns int32 last-axis indices. Supply finite logits. Sampling uses the captured runtime RNG. All top-k threshold ties remain eligible (`0` keeps all). |
| [Movement/indexing](#math-and-indexing) | `reshape`, `expand`, `permute`, `shrink`, `flip`, `pad`, `cat`, `stack`, `gather`, `takeAlongAxis`, `scatter`, `scatterReduce` |
| [Linear algebra](#linear-algebra) | `dot`, `qr`, `svd`, `svdvals`, `eigh`, `eigvalsh`, `pinv`, `newtonSchulz`, `triangularSolve`, `solveTriangular`, `cholesky`, `choleskySolve`, `solve`, `lstsq`, `lu`, `inv`, `det`, `slogdet`, `matrixRank`, `cond`, `norm`, `vectorNorm`, `matrixNorm` |
| [Data/readback](#reading-and-updating-data) | `realize`, `realizeAsync`, `toArray`, `toArrayAsync`, `toTypedArray`, `toTypedArrayAsync`, `toTypedArrays`, `toTypedArraysAsync`, `copyFrom`, `updateFrom` |
| [Compilation](#jit-and-compile) | `jit`, `jitAsync`, `compile`, `compileAsync`, `Tensor.customKernel` |
| [Training](#training) | `Context`, `ContextAsync`, `TRAINING.value`, `backward`, `zeroGrad`, `step`, `stepAsync` |
| [Neural nets](#training) | `nn.Linear`, `nn.SGD`, `nn.Adam`, `nn.AdamW`, `nn.getParameters`, `nn.getStateDict` |
| Delta attention | `nn.gatedDeltaRule(q, k, v, logDecay, beta, state)` returns `[output, finalState]` for causal chunked prefill with concrete shapes. Accumulation and state use float32. Input state stays unchanged. |
| [Tokenization](#tokenization) | `Tokenizer.fromGGUF`, `Tokenizer.fromJSON`, `encode`, `decode` |
| [WebGPU](#browser) | `createAsync`, `realizeAsync`, `toArrayAsync`, `forwardAsync`, `callAsync`, `saveAsync` |

### Operators and initialization

Tensor integer helpers include `bitwiseAnd`, `bitwiseOr`, `bitwiseXor`, `lshift`,
`rshift`, `logicalNot` and `threefry`. `Tensor.kaimingUniform(shape, {a: 0.01})`
matches the pinned initializer. `sub(other, reverse)` and `mod(other, reverse)`
support reversed operands. In `div(other, roundingMode = null, reverse = false)`,
the rounding mode comes before the reverse flag.

### Probability functions

The C core implements `x.erf()`, `x.erfc()`,
`x.erfinv()`, `x.ndtri()` (standard Normal quantile), `x.digamma()` and
`x.lgamma()` (log absolute Gamma). These support autograd and Model capture.
Derivatives at domain endpoints and poles are not defined.

Use `x.logNdtr()` for the standard Normal log-CDF and `x.neg().logNdtr()`
for its log survival probability. Taking `log()` of a CDF can lose the tails.
`x.ndtriExp()` inverts the log-CDF directly from log probabilities at most zero,
without exponentiating them. `x.logErfcx()` computes the log scaled complementary
error function without forming its exponential factor. Snake-case aliases
`log_ndtr`, `ndtri_exp` and `log_erfcx` are also available.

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
- **"No leaf tensors require grad":** check input dtypes first. Integer-valued
  JavaScript arrays infer `int32`, including `[1.0, 2.0]`. For gradients, use
  `new Tensor([1, 2], { dtype: 'float32' })` or a `Float32Array`, and keep the
  floating-point input Tensors alive until `backward()`.
- **CPU compilation cannot find a compiler:** install clang (recommended) or GCC,
  or use `DEV=X86`
  with the native addon on a supported x86 machine, or `DEV=INTERP`.
- **Native installation fell back to Wasm:** inspect `pg.core`. Install the
  native build prerequisites and rebuild if native execution is needed.
  `create({ core: 'native' })` reports failure instead of falling back.
- **`PolyAsyncRequired`:** WebGPU execution/readback must use the async methods,
  such as `await tensor.toArrayAsync()` and `await model.forwardAsync(inputs)`.
- **"TRAINING must be enabled":** wrap the training loop in
  `Context({ TRAINING: 1 }, fn)` or `await ContextAsync({ TRAINING: 1 }, fn)`.
  See [Training](#training).
- **Memory grows across many different graphs.** Finish pending device work.
  On the runtime returned by `create()` or `createAsync()`, use
  `rt.clearScheduleCache()` to release schedules or `rt.clearCaches()`
  to release compiled kernels too. Then call `rt.collect()`. Live objects
  keep their resources. Later calls may recompile kernels.

For contributor checks, see [tests](https://github.com/polygrad/polygrad#tests).

## License

MIT
